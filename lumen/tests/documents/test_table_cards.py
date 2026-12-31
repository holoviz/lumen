"""Unit and integration tests for TableCard, TableCardIndex, reranker and DX33 document cards."""

from __future__ import annotations

import os
import signal
import subprocess
import sys

from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest

from lumen.documents import embeddings
from lumen.documents.chunking import Section
from lumen.documents.coords import quad
from lumen.documents.embeddings import LocalReranker, Profile, SemanticIndex
from lumen.documents.index import PassageIndex
from lumen.documents.jobs import PDFTables
from lumen.documents.models import LayoutSpan, Page, PageGeometry
from lumen.documents.policy import Access, Policy
from lumen.documents.store import SQLiteStore
from lumen.documents.table_cards import (
    ColumnCard, TableCard, TableCardIndex, TableOrigin,
    build_document_table_card, extract_unit, format_table_card, make_card_id,
    sanitize_url,
)
from lumen.documents.tables import annotate


class FakeEncoder:
    """Fast in-process encoder mimicking DX47 LocalEncoder tiers."""

    def __init__(self, tier: str = 'static', revision: str = 'v1'):
        self.profile = Profile(tier, f'fake-{tier}/{revision}', 4)
        self.fingerprint = f'{tier}-{revision}-' + '0' * (64 - len(f'{tier}-{revision}-'))
        self.batches: list[list[str]] = []

    def start(self):
        return None

    def close(self):
        return None

    def encode(self, texts, fingerprint, timeout):
        assert fingerprint == self.fingerprint
        self.batches.append(list(texts))
        vectors = np.zeros((len(texts), 4), dtype='<f4')
        for i, raw in enumerate(texts):
            low = raw.lower()
            if any(w in low for w in ('blackout', 'outage', 'electricity', 'substation')):
                vectors[i, 0] = 1.0
            if any(w in low for w in ('churn', 'attrition', 'cancel', 'subscriber')):
                vectors[i, 1] = 1.0
            if any(w in low for w in ('hospital', 'triage', 'patient', 'emergency')):
                vectors[i, 2] = 1.0
            if any(w in low for w in ('river', 'stream', 'water')):
                vectors[i, 3] = 1.0
        return vectors


class FakeReranker:
    """Fast cross-encoder reranker favoring exact concept cues."""

    def __init__(self, *, fail: bool = False):
        self.fingerprint = 'r' * 64
        self.fail = fail
        self.calls: list[tuple[str, list[str]]] = []

    def start(self):
        return None

    def close(self):
        return None

    def score(self, query, texts, fingerprint=None, timeout=2.0):
        if self.fail:
            raise TimeoutError('reranker timed out')
        self.calls.append((query, list(texts)))
        q = query.lower()
        scores = []
        for text in texts:
            low = text.lower()
            s = 0.0
            if 'restoration' in low and 'blackout' in q:
                s += 10.0
            if 'cobalt' in low and 'battery' in q:
                s += 10.0
            if 'river' in low and 'stream' in q:
                s += 10.0
            scores.append(s)
        return np.asarray(scores, dtype='<f4')


@pytest.mark.parametrize(('name', 'desc', 'meta', 'expected'), [
    ('revenue_usd', '', None, 'USD'),
    ('capacity_mw', '', None, 'MW'),
    ('Net amount ($)', '', None, '$'),
    ('Latency [ms]', '', None, 'ms'),
    ('temp', 'Measured in Celsius', None, 'Celsius'),
    ('custom_col', 'Share of total', {'unit': 'tCO2e'}, 'tCO2e'),
    ('customer_name', 'Full legal name', None, ''),
])
def test_extract_unit(name, desc, meta, expected):
    assert extract_unit(name, desc, meta) == expected


def test_sanitize_url_strips_credentials_and_query():
    assert sanitize_url('https://alice:secret@example.com:8443/data/tables.html?token=abc#sec') == (
        'https://example.com:8443/data/tables.html'
    )
    assert sanitize_url('not a url') == ''


def test_table_card_index_fields_refresh_and_scoped_access():
    index = TableCardIndex()
    try:
        card_a = TableCard(
            make_card_id('wh', 'grid_outage_events'),
            'wh', 'grid_outage_events',
            caption='Power substation interruptions and restoration times',
            origin=TableOrigin('warehouse', 'warehouse: snowflake/ops', 'wh', connection='snowflake/ops'),
            columns=(
                ColumnCard('utility_name', 'VARCHAR', '', 'Electric provider', ('ConEd', 'PGE')),
                ColumnCard('duration_min', 'DOUBLE', 'min', 'Outage length', ('42.5',), '1..720'),
            ),
            row_count=1200, stats_summary='1,200 rows', dialect='snowflake',
        )
        card_b = TableCard(
            make_card_id('secret', 'exec_outage_secret'),
            'secret', 'exec_outage_secret',
            caption='Power substation interruptions and restoration times exact match',
            origin=TableOrigin('warehouse', 'warehouse: snowflake/secret', 'secret', connection='snowflake/secret'),
            columns=(ColumnCard('duration_min', 'DOUBLE', 'min', 'Outage length'),),
            row_count=10, dialect='snowflake',
        )
        assert index.upsert([card_a, card_b]) == (2, 0)
        # Re-upserting identical cards is a no-op.
        assert index.upsert([card_a, card_b]) == (0, 0)

        # User allowed only card_a never sees card_b.
        res = index.search('power substation restoration', allowed_cards=[card_a.card_id])
        assert res.status == 'ok'
        assert [h.card.card_id for h in res.hits] == [card_a.card_id]

        # Empty scope returns not_found without leaking anything.
        empty = index.search('power substation', allowed_cards=[])
        assert empty.status == 'not_found' and not empty.hits and empty.total_scoped == 0

        # Schema change: update column unit & caption, remove old table via sync_source.
        updated_a = TableCard(
            card_a.card_id, 'wh', 'grid_outage_events',
            caption='Grid reliability and transformer voltage drops',
            origin=card_a.origin,
            columns=(ColumnCard('voltage_kv', 'DOUBLE', 'kV', 'Substation voltage'),),
            row_count=1250, dialect='snowflake',
        )
        assert index.sync_source('wh', [updated_a]) == (0, 1, 0)
        assert index.search('transformer voltage', allowed_cards=[card_a.card_id]).hits[0].card.name == 'grid_outage_events'
        assert not index.search('restoration', allowed_cards=[card_a.card_id]).hits

        # Removing table from source deletes it from index.
        assert index.sync_source('wh', []) == (0, 0, 1)
        assert index.count('wh') == 0
    finally:
        index.close()


def test_scoped_bm25_scores_are_unaffected_by_denied_tables():
    """Adding 50 denied tables sharing the query terms must not alter authorized BM25 scores."""
    index = TableCardIndex()
    try:
        allowed_1 = TableCard(make_card_id('s', 't1'), 's', 't1', caption='lithium mining reserves', dialect='duckdb')
        allowed_2 = TableCard(make_card_id('s', 't2'), 's', 't2', caption='copper smelting output', dialect='duckdb')
        index.upsert([allowed_1, allowed_2])
        before = index.search('lithium reserves', allowed_cards=[allowed_1.card_id, allowed_2.card_id])
        decoys = [
            TableCard(make_card_id('private', f'd{i}'), 'private', f'd{i}', caption='lithium reserves mining')
            for i in range(50)
        ]
        index.upsert(decoys)
        after = index.search('lithium reserves', allowed_cards=[allowed_1.card_id, allowed_2.card_id])
        assert [(h.card.card_id, round(h.score, 6)) for h in after.hits] == [
            (h.card.card_id, round(h.score, 6)) for h in before.hits
        ]
    finally:
        index.close()


@pytest.mark.parametrize('tier', ['static', 'bge'])
def test_shared_sqlite_wal_index_with_passages_embeddings_and_reranker(tmp_path, tier, monkeypatch):
    if os.name != 'posix':
        pytest.skip('Local storage requires POSIX')
    store = SQLiteStore(tmp_path / 'private', 'proj', lambda *_: Access('alice', write=True, admin=True))
    collection = store.create_collection(Policy(frozenset({'alice'}), assistant=True))
    encoder = FakeEncoder(tier=tier)
    reranker = FakeReranker()
    semantic = SemanticIndex(encoder, batch_size=2, reranker=reranker)
    passages = PassageIndex(store, semantic=semantic)
    cards = TableCardIndex(store, semantic=semantic)

    # Publish one document passage AND two table cards into the SAME SQLite WAL store.
    passages.publish(
        store.prepare(collection, 'notes'),
        BytesIO(b'River gauge reading 4.2m'),
        title='Field Notes',
        parser_profile='text',
        extract=lambda stream, v: [Section('s1', stream.read().decode())],
    )
    c_target = TableCard(
        make_card_id('wh', 'ops_01'), 'wh', 'ops_01',
        caption='Substation outage restoration log',
        origin=TableOrigin('warehouse', 'warehouse: snowflake/ops', 'wh'),
        columns=(ColumnCard('minutes', 'DOUBLE', 'min', 'Outage length'),),
    )
    c_other = TableCard(
        make_card_id('wh', 'ops_02'), 'wh', 'ops_02',
        caption='Monthly subscriber cancellation churn',
        origin=TableOrigin('warehouse', 'warehouse: snowflake/billing', 'wh'),
    )
    c_denied = TableCard(
        make_card_id('vault', 'ops_secret'), 'vault', 'ops_secret',
        caption='Substation outage electricity blackout restoration',
        origin=TableOrigin('warehouse', 'warehouse: snowflake/vault', 'vault'),
    )
    cards.upsert([c_target, c_other, c_denied])

    # One backfill call embeds BOTH passage chunks and table cards under the same profile/fingerprint.
    assert semantic.backfill(store) == 'ready'
    assert passages.search('stream').strategy == 'hybrid+rerank'
    assert [h.quote for h in passages.search('stream').hits] == ['River gauge reading 4.2m']

    # Verify exact cosine only scans scoped vectors (never reads denied card's vector).
    seen_vectors = []
    orig_frombuffer = embeddings.np.frombuffer

    def track(buf, dtype):
        arr = orig_frombuffer(buf, dtype=dtype)
        if dtype == '<f4':
            seen_vectors.append(arr.size // encoder.profile.dimensions)
        return arr

    monkeypatch.setattr(embeddings.np, 'frombuffer', track)
    res = cards.search('electricity blackout', allowed_cards=[c_target.card_id, c_other.card_id])
    assert res.strategy == 'hybrid+rerank'
    assert res.hits[0].card.card_id == c_target.card_id
    assert all(h.card.card_id != c_denied.card_id for h in res.hits)
    assert seen_vectors == [2]  # Only the 2 authorized cards, never the 3rd denied card.

    # Reranker failure falls back cleanly to hybrid without breaking search.
    reranker.fail = True
    fallback = cards.search('electricity blackout', allowed_cards=[c_target.card_id, c_other.card_id])
    assert fallback.strategy == 'hybrid'
    assert fallback.hits[0].card.card_id == c_target.card_id

    # Updating only one card invalidates only its vector and re-embeds just that card.
    prev_batches = len(encoder.batches)
    cards.upsert([TableCard(c_other.card_id, 'wh', 'ops_02', caption='Hospital emergency patient triage')])
    assert semantic.backfill(store) == 'ready'
    assert len(encoder.batches) == prev_batches + 1
    assert len(encoder.batches[-1]) == 1


def test_local_reranker_configuration_defaults_off(tmp_path, monkeypatch):
    monkeypatch.delenv('LUMEN_DOCUMENT_RERANKER', raising=False)
    monkeypatch.delenv('LUMEN_DOCUMENT_MODEL', raising=False)
    assert LocalReranker.configured() is None
    monkeypatch.setenv('LUMEN_DOCUMENT_RERANKER', 'relative/path')
    assert LocalReranker.configured() is None
    monkeypatch.setenv('LUMEN_DOCUMENT_RERANKER', str(tmp_path))
    if os.name == 'posix':
        reranker = LocalReranker.configured()
        assert reranker is not None and reranker.directory == tmp_path
    monkeypatch.setattr(embeddings, 'os', SimpleNamespace(name='nt', environ=os.environ))
    assert LocalReranker.configured() is None


def test_build_document_table_card_extracts_page_heading_text_units_and_stats(tmp_path):
    if os.name != 'posix':
        pytest.skip('Local storage requires POSIX')
    pytest.importorskip('duckdb')
    from lumen.documents.publications import Publications

    store = SQLiteStore(tmp_path / 'private', 'proj', lambda *_: Access('alice', write=True, admin=True))
    collection = store.create_collection(Policy(frozenset({'bob'}), assistant=True))
    index = PassageIndex(store)
    profile = PDFTables().profile

    def extract_pdf(stream, version):
        geometry = PageGeometry((0, 0, 400, 300), (0, 0, 400, 300), 0, 1)
        heading_line = 'Regional Wind Capacity Overview\r\n'
        intro_line = 'Installed onshore wind output rose sharply in Q4.\r\n'
        caption_line = 'Table 1: Quarterly Wind Output\r\n'
        footer_line = 'Confidential Page 1\r\n'
        rows = (('Site', 'Output (MW)', 'Units'), ('North', '28.4', '12'), ('South', '14.1', '7'))
        text = heading_line + intro_line + caption_line
        glyphs = [quad((10 + i, 280, 11 + i, 290)) for i in range(len(heading_line))]
        glyphs += [quad((10 + i, 260, 11 + i, 270)) for i in range(len(intro_line))]
        glyphs += [quad((10 + i, 240, 11 + i, 250)) for i in range(len(caption_line))]
        grid = []
        for r_idx, row in enumerate(rows):
            for c_idx, val in enumerate(row):
                x, y = 100 * c_idx, 100 + 30 * r_idx
                grid.append([x, y, x + 100, y + 30])
                text += val + ' '
                glyphs.extend(quad((x + k, 290 - y, x + k + 1, 295 - y)) for k in range(len(val)))
                glyphs.append(None)
        after_line = '\r\nFurther grid expansion is scheduled for next year.\r\n'
        text += after_line
        glyphs.extend(quad((10 + i, 40, 11 + i, 50)) for i in range(len(after_line)))
        footer_start = len(text)
        text += footer_line
        glyphs.extend(quad((10 + i, 10, 11 + i, 20)) for i in range(len(footer_line)))
        layout = (
            LayoutSpan(footer_start, len(text), 'footer'),
        )
        page = Page(
            version.document_id, version.version, version.extraction_id,
            1, 1, geometry, 'ok', text, tuple(glyphs), layout=layout,
        )
        yield annotate(page, {'method': 'ruled', 'grids': [grid]})

    version = index.publish(
        store.prepare(collection, 'wind.pdf'),
        BytesIO(b'%PDF-fake'),
        title='Wind-Report-2025.pdf',
        parser_profile=profile,
        extract=extract_pdf,
    )
    with store.transaction(write=True) as db:
        Publications.initialize(db)
    pubs = Publications(store, profile.split(':tables-v1')[0])
    review, = pubs.candidates(version.document_id)
    pub = pubs.publish(review, 'Wind Output 2025', (('Site', 'text'), ('Output (MW)', 'decimal'), ('Units', 'integer')))

    card = build_document_table_card(store, pub, publications=pubs)
    assert card.name == 'wind_output_2025'
    assert card.origin.kind == 'document'
    assert card.origin.file == 'Wind-Report-2025.pdf'
    assert card.origin.page == 1 and card.origin.pages == (1,)
    assert card.row_count == 2
    assert 'Regional Wind Capacity Overview' in card.surrounding_heading
    assert 'Installed onshore wind output rose sharply' in card.surrounding_text
    assert 'Further grid expansion' in card.surrounding_text
    assert 'Confidential Page 1' not in card.surrounding_text
    output_col = next(c for c in card.columns if c.name == 'output_mw')
    assert output_col.unit == 'MW'
    assert '28.4' in output_col.samples and '14.1' in output_col.samples
    assert '14.1..28.4' in output_col.stats

    # Index into the same store and verify search finds it by heading/prose/unit!
    card_index = TableCardIndex(store)
    card_index.upsert([card])
    hit = card_index.search('onshore wind expansion MW', allowed_cards=[card.card_id]).hits[0]
    assert hit.card.card_id == card.card_id
    formatted = format_table_card(hit.card)
    assert 'Wind-Report-2025.pdf' in formatted and 'unit=MW' in formatted and 'Regional Wind Capacity Overview' in formatted

    # Deleting the document withdraws the publication and cleans up its card.
    store.delete(version.document_id)
    assert card_index.count(pub.ref) == 0


def test_build_document_table_card_for_structural_html_section(tmp_path):
    if os.name != 'posix':
        pytest.skip('Local storage requires POSIX')
    pytest.importorskip('duckdb')
    import json

    from lumen.documents.extractors.base import profile_for, sections
    from lumen.documents.publications import Publications

    store = SQLiteStore(tmp_path / 'private', 'proj', lambda *_: Access('alice', write=True, admin=True))
    collection = store.create_collection(Policy(frozenset({'alice'}), assistant=True))
    index = PassageIndex(store)
    base_profile = 'podman-v1:' + 'a' * 64
    html_profile = profile_for(base_profile, 'text/html')
    payload = json.dumps({'sections': [
        ['heading', 1, 1, 1, 'body/h1[1]', 'Energy Transition', [], []],
        ['heading', 2, 2, 2, 'body/h2[1]', 'Grid Storage Economics', [], []],
        ['paragraph', 0, 3, 4, 'body/p[1]', 'Lithium-iron-phosphate pack costs dropped sharply across utility projects.', [], []],
        ['caption', 0, 5, 5, 'body/table[1]/caption', 'Table 3: Utility Battery Cost', [], []],
        ['table', 1, 6, 9, 'body/table[1]', '', [[['Chemistry', 1, 1], ['Cost ($/kWh)', 1, 1]], [['LFP', 1, 1], ['118', 1, 1]]], []],
        ['paragraph', 0, 10, 11, 'body/p[2]', 'Four-hour duration systems dominate new installations.', [], []],
    ]})
    version = index.publish(
        store.prepare(collection, 'storage.html'),
        BytesIO(payload.encode()),
        title='Storage-Brief.html',
        parser_profile=html_profile,
        extract=lambda stream, v: sections(stream.read().decode(), v),
    )
    with store.transaction(write=True) as db:
        Publications.initialize(db)
    pubs = Publications(store, base_profile)
    review, = pubs.candidates(version.document_id)
    pub = pubs.publish(review, 'Battery Costs', (('Chemistry', 'text'), ('Cost ($/kWh)', 'integer')))

    card = build_document_table_card(store, pub, publications=pubs)
    assert card.origin.kind == 'document'
    assert card.origin.file == 'Storage-Brief.html'
    assert card.origin.locator == 'html:5'
    assert card.caption == 'Table 3: Utility Battery Cost'
    assert 'Grid Storage Economics' in card.surrounding_heading
    assert 'Lithium-iron-phosphate pack costs dropped sharply' in card.surrounding_text
    assert 'Four-hour duration systems' in card.surrounding_text
    assert card.columns[1].unit == '$/kWh'


def test_local_reranker_subprocess_worker_and_timeout_recovery(tmp_path):
    """Real POSIX LocalReranker subprocess worker using a tiny ONNX model if onnx is available."""
    if os.name != 'posix':
        pytest.skip('Local reranker requires POSIX')
    pytest.importorskip('onnxruntime')
    onnx = pytest.importorskip('onnx')
    from onnx import TensorProto, helper
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {'[UNK]': 0, 'blackout': 1, 'outage': 2, 'other': 3}
    tok = Tokenizer(models.WordLevel(vocab, unk_token='[UNK]'))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(tmp_path / 'tokenizer.json'))

    # Tiny ONNX graph: score = mean(cast(input_ids, float32), axis=1) -> shape (N, 1)
    inp = helper.make_tensor_value_info('input_ids', TensorProto.INT64, ['N', 'L'])
    out = helper.make_tensor_value_info('logits', TensorProto.FLOAT, ['N', 1])
    cast_node = helper.make_node('Cast', ['input_ids'], ['f_ids'], to=TensorProto.FLOAT)
    axes_init = helper.make_tensor('axes', TensorProto.INT64, [1], [1])
    mean_node = helper.make_node('ReduceMean', ['f_ids', 'axes'], ['logits'], keepdims=1)
    graph = helper.make_graph([cast_node, mean_node], 'tiny_rerank', [inp], [out], [axes_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 18)])
    onnx.save(model, str(tmp_path / 'model.onnx'))

    reranker = LocalReranker(tmp_path)
    try:
        reranker.start()
        assert len(reranker.fingerprint) == 64
        scores = reranker.score('blackout', ['outage', 'other'])
        assert scores.shape == (2,) and np.isfinite(scores).all()

        # Simulate hung worker -> timeout kills worker and clears fingerprint.
        proc = reranker._process
        proc.send_signal(signal.SIGSTOP)
        os.waitpid(proc.pid, os.WUNTRACED)
        with pytest.raises(TimeoutError):
            reranker.score('blackout', ['outage'], timeout=0.1)
        assert proc.poll() is not None
        assert reranker.fingerprint is None
    finally:
        reranker.close()


def test_format_table_card_omits_masked_and_unshared_stats():
    card = TableCard(
        make_card_id('db', 'customers'),
        'db',
        'customers',
        caption='Customer directory',
        columns=(
            ColumnCard(
                'customer_email', 'VARCHAR', '', 'Contact email',
                samples=('alice@example.com', 'zoe@example.com'),
                stats='alice@example.com..zoe@example.com',
            ),
            ColumnCard(
                'amount_usd', 'DOUBLE', 'USD', 'Order total',
                samples=('10.0', '500.0'),
                stats='10.0..500.0',
            ),
        ),
    )

    masked = format_table_card(card, include_samples=True, masked_columns=frozenset({'customer_email'}))
    assert 'alice@example.com' not in masked
    assert 'zoe@example.com' not in masked
    assert '10.0..500.0' in masked

    unshared = format_table_card(card, include_samples=False)
    assert 'alice@example.com' not in unshared
    assert 'zoe@example.com' not in unshared
    assert '10.0..500.0' not in unshared
    assert 'e.g.' not in unshared


def test_backfill_table_cards_rejects_stale_vectors_on_concurrent_upsert():
    """Updating a card mid-encode must not persist stale vectors permanently."""
    index = TableCardIndex()
    card_id = make_card_id('wh', 'events')
    initial = TableCard(card_id, 'wh', 'events', caption='Substation blackout events')
    updated = TableCard(card_id, 'wh', 'events', caption='Hospital emergency patient triage')
    index.upsert([initial])

    mutated = False

    class RacingEncoder(FakeEncoder):
        def encode(self, texts, fingerprint, timeout):
            nonlocal mutated
            vecs = super().encode(texts, fingerprint, timeout)
            if not mutated:
                mutated = True
                index.upsert([updated])
            return vecs

    encoder = RacingEncoder()
    semantic = SemanticIndex(encoder, batch_size=2)
    index.semantic = semantic
    try:
        # First backfill observes the in-flight fingerprint change and must NOT mark ready or store stale vector.
        assert index.backfill_vectors() == 'superseded'
        with index._db.transaction() as db:
            assert db.execute('SELECT count(*) FROM table_card_vectors').fetchone()[0] == 0

        # Second backfill embeds the updated card and writes the fresh vector ([0, 0, 1, 0]).
        assert index.backfill_vectors() == 'ready'
        with index._db.transaction() as db:
            blob = db.execute('SELECT vector FROM table_card_vectors').fetchone()[0]
        vec = np.frombuffer(blob, dtype='<f4')
        assert np.allclose(vec, np.array([0.0, 0.0, 1.0, 0.0], dtype='<f4'))
        res = index.search('hospital patient triage', allowed_cards=[card_id])
        assert res.strategy == 'hybrid'
        assert res.hits and res.hits[0].card.card_id == card_id
    finally:
        index.close()


def test_hybrid_and_reranked_scores_are_monotonic_with_rank():
    index = TableCardIndex()
    cards = [
        TableCard(make_card_id('s', 'a'), 's', 'a', caption='electricity blackout restoration'),
        TableCard(make_card_id('s', 'b'), 's', 'b', caption='electricity substation grid'),
        TableCard(make_card_id('s', 'c'), 's', 'c', caption='outage duration log'),
    ]
    allowed = [c.card_id for c in cards]
    index.upsert(cards)
    semantic = SemanticIndex(FakeEncoder(), batch_size=4)
    index.semantic = semantic
    try:
        assert index.backfill_vectors() == 'ready'
        hybrid = index.search('blackout', allowed_cards=allowed, limit=10)
        assert hybrid.strategy == 'hybrid'
        assert len(hybrid.hits) >= 2
        hybrid_scores = [h.score for h in hybrid.hits]
        assert hybrid_scores == sorted(hybrid_scores, reverse=True)

        semantic.reranker = FakeReranker()
        reranked = index.search('blackout', allowed_cards=allowed, limit=10)
        assert reranked.strategy == 'hybrid+rerank'
        rerank_scores = [h.score for h in reranked.hits]
        assert rerank_scores == sorted(rerank_scores, reverse=True)
    finally:
        index.close()


def test_local_reranker_ipc_timeout_restart_and_close(tmp_path, monkeypatch):
    """Exercise LocalReranker subprocess socketpair IPC, timeout kill, restart, and closed short-circuit without ONNX."""
    if os.name != 'posix':
        pytest.skip('Local reranker requires POSIX')

    stub_script = tmp_path / 'stub_rerank_worker.py'
    stub_script.write_text(
        'import json, socket, struct, sys\n'
        'fd = int(sys.argv[1])\n'
        'with socket.socket(fileno=fd) as ch, ch.makefile("rb") as req:\n'
        '    ch.sendall(b"a" * 64)\n'
        '    for line in req:\n'
        '        p = json.loads(line)\n'
        '        q = p["query"].lower()\n'
        '        vals = [10.0 if q in t.lower() else 1.0 for t in p["texts"]]\n'
        '        ch.sendall(struct.pack(f"<{len(vals)}f", *vals))\n',
        encoding='utf-8',
    )
    real_popen = subprocess.Popen

    def fake_popen(cmd, **kwargs):
        # cmd is [sys.executable, '-I', __file__, 'rerank', str(fd), root, max_length]
        return real_popen([sys.executable, '-I', str(stub_script), cmd[4]], **kwargs)

    monkeypatch.setattr(embeddings.subprocess, 'Popen', fake_popen)

    reranker = LocalReranker(tmp_path)
    semantic = SemanticIndex(FakeEncoder(), reranker=reranker)
    try:
        scores = semantic.rerank('blackout', ['substation blackout', 'billing churn'])
        assert scores == [10.0, 1.0]
        assert reranker.fingerprint == 'a' * 64

        # Hung worker is killed on timeout and fingerprint cleared.
        proc = reranker._process
        proc.send_signal(signal.SIGSTOP)
        os.waitpid(proc.pid, os.WUNTRACED)
        with pytest.raises(TimeoutError):
            reranker.score('blackout', ['substation blackout'], timeout=0.1)
        assert proc.poll() is not None
        assert reranker.fingerprint is None

        # Subsequent semantic.rerank restarts the worker cleanly (without cooldown since direct score raised).
        scores_after = semantic.rerank('blackout', ['billing churn', 'substation blackout'])
        assert scores_after == [1.0, 10.0]
        assert reranker.fingerprint == 'a' * 64

        # Closing SemanticIndex stops reranker and short-circuits rerank() to None.
        semantic.close()
        assert semantic.rerank('blackout', ['substation blackout']) is None
    finally:
        semantic.close()
