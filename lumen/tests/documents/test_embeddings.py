import asyncio
import os
import signal
import sys
import threading

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from lumen.documents import DocumentError, embeddings, index
from lumen.documents.chunking import Section
from lumen.documents.embeddings import LocalEncoder, Profile, SemanticIndex
from lumen.documents.index import PassageIndex
from lumen.documents.models import LayoutSpan, TableCandidate, TableCell
from lumen.documents.policy import Policy
from lumen.documents.retrieval import IndexedLibrary, Search
from lumen.tests.documents.test_index import (
    collection, page, passages, publish, store,
)

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')


@pytest.fixture
def semantic(passages):
    passages.semantic = SemanticIndex(Encoder(), batch_size=3)
    return passages.semantic


def test_configuration_is_off_by_default_and_static_is_local(tmp_path, monkeypatch):
    monkeypatch.delenv('LUMEN_DOCUMENT_MODEL', raising=False)
    monkeypatch.delenv('LUMEN_DOCUMENT_ENCODER', raising=False)
    assert SemanticIndex.configured() is None
    monkeypatch.setenv('LUMEN_DOCUMENT_MODEL', str(tmp_path))
    assert SemanticIndex.configured().encoder.profile.tier == 'static'
    monkeypatch.setenv('LUMEN_DOCUMENT_ENCODER', 'bge')
    assert SemanticIndex.configured().encoder.profile.tier == 'bge'
    monkeypatch.setenv('LUMEN_DOCUMENT_MODEL', 'organization/remote-model')
    assert SemanticIndex.configured() is None


def test_configured_encoder_requires_posix(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv('LUMEN_DOCUMENT_MODEL', str(tmp_path))
    monkeypatch.setattr(embeddings, 'os', SimpleNamespace(name='nt', environ=os.environ))
    assert SemanticIndex.configured() is None
    assert 'POSIX' in caplog.text


@pytest.fixture
def model_dir(tmp_path):
    pytest.importorskip('model2vec')
    from safetensors.numpy import save_file
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {'[UNK]': 0, 'river': 1, 'stream': 2, 'desert': 3}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token='[UNK]'))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(tmp_path / 'tokenizer.json'))
    weights = np.zeros((len(vocab), 256), dtype=np.float32)
    weights[1:3, 0] = 1
    weights[3, 1] = 1
    save_file({'embeddings': weights}, tmp_path / 'model.safetensors')
    return tmp_path


def test_local_worker_restarts_after_a_query_timeout(passages, collection, model_dir):
    publish(passages, collection, 'River|Desert')
    encoder = LocalEncoder(model_dir)
    semantic = passages.semantic = SemanticIndex(encoder)
    try:
        assert semantic.backfill(passages.store) == 'ready'
        fingerprint = encoder.fingerprint
        assert len(fingerprint) == 64
        result = passages.search('stream')
        assert [hit.quote for hit in result.hits] == ['River']
        process = encoder._process
        process.send_signal(signal.SIGSTOP)
        os.waitpid(process.pid, os.WUNTRACED)
        semantic.timeout = 0.1
        fallback = passages.search('desert')
        assert fallback.strategy == 'lexical: TimeoutError'
        assert [hit.quote for hit in fallback.hits] == ['Desert']
        assert process.poll() is not None
        assert encoder.fingerprint is None
        semantic.timeout = 2
        assert semantic.backfill(passages.store) == 'ready'
        assert encoder.fingerprint == fingerprint
        assert passages.search('stream') == result
    finally:
        semantic.close()


@pytest.mark.skipif(sys.platform != 'linux', reason='Linux carries the parent peak RSS across exec')
def test_local_worker_ignores_the_parent_peak_memory(passages, collection, model_dir):
    publish(passages, collection, 'River')
    blob = bytearray(embeddings._WORKER_MEMORY + 256 * embeddings._MIB)
    blob[::4096] = bytes(len(blob[::4096]))
    del blob
    semantic = passages.semantic = SemanticIndex(LocalEncoder(model_dir))
    try:
        assert semantic.backfill(passages.store) == 'ready'
    finally:
        semantic.close()


@pytest.mark.parametrize(('failure', 'cause'), [('missing', 'model.safetensors'), ('shape', 'Expected Potion')])
def test_failed_start_reports_cause_once_and_backs_off(
    passages, collection, model_dir, monkeypatch, caplog, failure, cause,
):
    from safetensors.numpy import save_file

    model = model_dir / 'model.safetensors'
    weights = model.read_bytes()
    if failure == 'missing':
        model.unlink()
    else:
        save_file({'embeddings': np.zeros((4, 2), dtype=np.float32)}, model)
    publish(passages, collection, 'River')
    semantic = passages.semantic = SemanticIndex(LocalEncoder(model_dir))
    clock = Mock(wraps=embeddings.time)
    monkeypatch.setattr(embeddings, 'time', clock)
    try:
        assert semantic.backfill(passages.store) == 'OSError'
        assert cause in caplog.text
        assert passages.search('river').strategy == 'lexical: OSError'
        model.write_bytes(weights)
        assert semantic.backfill(passages.store) == 'OSError'
        assert len(caplog.records) == 1
        clock.monotonic.return_value = embeddings.time.monotonic() + 601
        assert semantic.backfill(passages.store) == 'ready'
    finally:
        semantic.close()


def test_spawn_failure_closes_both_sockets(passages, collection, tmp_path, monkeypatch):
    publish(passages, collection, 'River')
    pair = embeddings.socket.socketpair()
    monkeypatch.setattr(embeddings.socket, 'socketpair', lambda: pair)
    monkeypatch.setattr(embeddings.subprocess, 'Popen', Mock(side_effect=AssertionError))
    semantic = passages.semantic = SemanticIndex(LocalEncoder(tmp_path))
    try:
        assert semantic.backfill(passages.store) != 'ready'
        assert all(sock.fileno() == -1 for sock in pair)
        assert passages.search('river').hits[0].quote == 'River'
    finally:
        semantic.close()


@pytest.mark.parametrize('change', [
    {'tier': 'bge'}, {'revision': 'v2'}, {'dimensions': 3}, {'normalization': 'none'},
    {'passage_prefix': 'doc:'}, {'query_prefix': 'query:'},
])
def test_profile_covers_encoding_and_artifacts(change):
    encoder = Encoder()
    modified = replace(encoder.profile, **change)
    assert modified.fingerprint(b'weights', b'tokenizer') != encoder.fingerprint
    assert encoder.profile.fingerprint(b'new', b'tokenizer') != encoder.fingerprint
    assert encoder.profile.fingerprint(b'weights', b'new') != encoder.fingerprint


def test_cosine_and_fusion_preserve_lexical_and_verbatim_evidence(passages, collection, semantic):
    publish(passages, collection, 'depth only|River gauge|Water meter')
    assert semantic.backfill(passages.store) == 'ready'
    result = passages.search('water depth')
    assert result.strategy == 'hybrid'
    # Water ranks in both lists. River has cosine one despite its smaller norm.
    assert [h.quote for h in result.hits] == ['Water meter', 'depth only', 'River gauge']
    assert result.offsets == (((0, 5),), ((0, 5),), ())
    assert passages.search('paraphrase').hits[0].quote == 'River gauge'
    narrow = passages.search('paraphrase', budget=6)
    assert sum(len(h.quote) for h in narrow.hits) <= 6
    assert semantic.encoder.batches[0] == ['p:depth only', 'p:river gauge', 'p:water meter']
    assert semantic.encoder.batches[1] == ['q:water depth']


def test_semantic_only_quote_covers_the_scored_chunk(passages, store, collection, semantic):
    text = 'sample ' * 450 + 'river gauge reading ' + 'sample ' * 250
    publish(passages, collection, text)
    with store.transaction() as db:
        (start, end), = db.execute("SELECT start, end FROM passage_chunks WHERE literal LIKE '%river%'")
    assert 0 < start < end < len(text)
    assert semantic.backfill(store) == 'ready'
    result = passages.search('paraphrase')
    hit, = result.hits
    assert start <= hit.start < hit.end <= end
    assert hit.quote == text[hit.start:hit.end]
    assert 'river gauge reading' in hit.quote
    assert result.offsets == ((),)


def test_semantic_table_hits_stay_in_cells_and_headings_do_not_match_data(passages, collection, semantic):
    def extract(stream, version):
        source = page(version, 'Site River Gauge')
        header = TableCell(0, 0, 'Site', ((0, 4),), page=1, quad=source.quads[0])
        first = TableCell(1, 0, 'River', ((5, 10),), page=1, quad=source.quads[5])
        second = TableCell(2, 0, 'Gauge', ((11, 16),), page=1, quad=source.quads[11])
        table = TableCandidate('a', version.document_id, version.version, version.extraction_id,
                               'ruled', '', ('Site',), ((header,), (first,), (second,)), 1.0, ())
        yield replace(source, tables=(table,))

    publish(passages, collection, 'file', extract=extract)
    assert semantic.backfill(passages.store) == 'ready'
    assert [h.quote for h in passages.search('paraphrase').hits] == ['River']
    assert [h.quote for h in passages.search('gauge').hits] == ['Gauge']
    assert [h.quote for h in passages.search('site').hits] == ['Site']


@pytest.mark.parametrize('width', [2, 12])
def test_semantic_table_group_leaves_room_for_other_hits(passages, collection, semantic, width):
    """One scored row group should cost one hit, regardless of its column count."""
    values = [f'river{i:02}' for i in range(width)]

    def extract(stream, version):
        source = page(version, ' '.join(values))
        cells = []
        start = 0
        for column, value in enumerate(values):
            end = start + len(value)
            cells.append(TableCell(0, column, value, ((start, end),), page=1, quad=source.quads[start]))
            start = end + 1
        table = TableCandidate('a', version.document_id, version.version, version.extraction_id,
                               'ruled', '', (), (tuple(cells),), 1.0, (), header_rows=0)
        yield replace(source, tables=(table,))

    publish(passages, collection, 'table', extract=extract)
    publish(passages, collection, '|'.join(f'alpha {i}' for i in range(6)), 'pages')
    publish(passages, collection, 'Water meter', 'other')
    lexical = PassageIndex(passages.store).search('alpha')
    assert len(lexical.hits) == 6
    assert semantic.backfill(passages.store) == 'ready'
    hybrid = passages.search('alpha')
    assert hybrid.strategy == 'hybrid'
    assert [hit for hit in hybrid.hits if hit in lexical.hits] == list(lexical.hits)
    assert [hit.quote for hit in hybrid.hits if hit not in lexical.hits] == [values[0], 'Water meter']


def test_overlapping_windows_return_one_copy_of_a_match(passages, collection, semantic):
    text = '文' * 380 + ' river ' + '字' * 600
    publish(passages, collection, text)
    semantic.backfill(passages.store)
    hit, = passages.search('river').hits
    assert hit.quote == text[hit.start:hit.end]
    assert hit.quote.count('river') == 1


def test_adjacent_caption_and_prose_keep_distinct_evidence(passages, collection, semantic):
    def extract(stream, version):
        yield replace(page(version, 'River report.River caption.'), layout=(LayoutSpan(13, 27, 'caption'),))

    publish(passages, collection, 'file', extract=extract)
    semantic.backfill(passages.store)
    result = passages.search('paraphrase')
    assert [h.quote for h in result.hits] == ['River report.', 'River caption.']
    assert result.hits[1].figure is not None


def test_batches_and_incremental_backfill_do_not_reopen_blobs(passages, store, collection, semantic, monkeypatch):
    publish(passages, collection, '|'.join(['river'] * 8))
    monkeypatch.setattr(store, '_read_blob', Mock(side_effect=AssertionError))
    assert semantic.backfill(store) == 'ready'
    assert list(map(len, semantic.encoder.batches)) == [3, 3, 2]
    assert semantic.backfill(store) == 'ready'
    assert len(semantic.encoder.batches) == 3
    publish(passages, collection, 'water', 'new')
    assert passages.search('river').strategy.startswith('lexical:')
    assert semantic.backfill(store) == 'ready'
    assert semantic.encoder.batches[-1] == ['p:water']
    assert passages.search('river').strategy == 'hybrid'


def test_exact_cosine_uses_only_scoped_rows_before_top_k(passages, collection, semantic, store, monkeypatch):
    allowed = publish(passages, collection, 'Water')
    private = publish(passages, collection, '|'.join(['River'] * 80), 'decoys')
    semantic.backfill(store)
    seen = []
    frombuffer = np.frombuffer

    def track(data, dtype):
        values = frombuffer(data, dtype=dtype)
        if dtype == '<f4':
            seen.append(values.size)
        return values

    monkeypatch.setattr(embeddings.np, 'frombuffer', track)
    scoped = passages.search('paraphrase', (allowed.document_id,))
    assert [hit.document_id for hit in scoped.hits] == [allowed.document_id]
    assert seen == [2]
    store.set_policy(collection, Policy(), document_id=private.document_id)
    assert passages.search('paraphrase') == scoped
    assert seen == [2, 2]
    store.set_policy(collection, Policy())
    assert not passages.search('paraphrase').hits
    assert seen == [2, 2]


def test_denial_between_dense_scoring_and_delivery_fails_closed(passages, collection, semantic, store, monkeypatch):
    publish(passages, collection, 'River')
    semantic.backfill(store)
    read = index._read

    def revoke(*args):
        store.set_policy(collection, Policy())
        return read(*args)

    monkeypatch.setattr(index, '_read', revoke)
    with pytest.raises(DocumentError, match='unavailable'):
        passages.search('paraphrase')


@pytest.mark.parametrize('race', ['replace', 'delete', 'new_profile'])
def test_late_backfill_cannot_publish_over_a_new_generation(passages, collection, store, semantic, race):
    old = publish(passages, collection, 'River')
    semantic.backfill(store)
    late = SemanticIndex(Encoder('late'))
    started, resume = threading.Event(), threading.Event()
    encode = late.encoder.encode

    def pause(*args):
        started.set()
        assert resume.wait(10)
        return encode(*args)

    late.encoder.encode = pause
    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(late.backfill, store)
        try:
            assert started.wait(10)
            assert passages.search('paraphrase').strategy == 'hybrid'
            if race == 'replace':
                publish(passages, collection, 'unrelated')
            elif race == 'delete':
                store.delete(old.document_id)
            else:
                current = SemanticIndex(Encoder('current'))
                assert current.backfill(store) == 'ready'
        finally:
            resume.set()
        assert job.result() == 'superseded'
    assert not passages.search('paraphrase').hits
    if race == 'new_profile':
        assert PassageIndex(store, semantic=current).search('paraphrase').strategy == 'hybrid'
    else:
        with store.transaction() as db:
            assert not db.execute('SELECT 1 FROM passage_vectors').fetchone()


@pytest.mark.parametrize('failure', ['missing', 'quota', 'timeout', 'bad_shape', 'nan', 'failed_batch', 'unexpected'])
def test_failed_backfill_never_publishes_partial_vectors(tmp_path, passages, store, collection, semantic, failure):
    publish(passages, collection, 'River|Water|River|River')
    expected = PassageIndex(store).search('water')
    assert semantic.backfill(store) == 'ready'
    broken = SemanticIndex(Encoder('v2'), batch_size=2)
    if failure == 'missing':
        broken.encoder = LocalEncoder(tmp_path / 'missing')
    elif failure == 'quota':
        broken.max_bytes = 1
    else:
        error = {'timeout': TimeoutError(), 'bad_shape': [[1]], 'nan': [[1, np.nan]] * 2,
                 'failed_batch': RuntimeError('private error'), 'unexpected': KeyError('unknown output')}[failure]
        broken.encoder.encode = Mock(side_effect=[np.ones((2, 2)), error])
    try:
        assert broken.backfill(store) != 'ready'
        result = PassageIndex(store, semantic=broken).search('water')
        assert result.strategy.startswith('lexical:')
        assert replace(result, strategy='lexical') == expected
        assert passages.search('paraphrase').strategy == 'hybrid'
    finally:
        if failure == 'missing':
            broken.close()


async def test_query_timeout_reaches_assistant_without_losing_fts(passages, store, collection, semantic):
    version = publish(passages, collection, 'River')
    assert await asyncio.to_thread(semantic.backfill, store) == 'ready'
    loop_thread = threading.get_ident()

    def timeout(*args):
        assert threading.get_ident() != loop_thread
        raise TimeoutError

    semantic.encoder.encode = timeout
    search = Search('River', (version.document_id,))
    with IndexedLibrary(passages) as library:
        hit, = await search.scan(library)
    assert hit.quote == 'River'
    assert search.strategy == 'lexical: TimeoutError'
    assert not search.errors


def test_chunk_map_spans_multiple_blocks_without_losing_last_row(passages, collection, semantic):
    sections = [Section(str(i), 'other') for i in range(1024)] + [Section('last', 'river')]
    passages.publish(passages.store.prepare(collection, 'sheet'), BytesIO(b'sheet'), title='Sheet',
                     parser_profile='text', extract=lambda *_: sections)
    assert semantic.backfill(passages.store) == 'ready'
    hit, = passages.search('paraphrase').hits
    assert hit.locator == 'last'


class Encoder:
    def __init__(self, revision='v1'):
        self.profile = Profile('test', revision, 2, 'q:', 'p:')
        self.fingerprint = self.profile.fingerprint(b'weights', b'tokenizer')
        self.batches = []

    def start(self):
        pass

    def encode(self, texts, fingerprint, timeout):
        assert self.fingerprint == fingerprint
        self.batches.append(texts)
        return np.array([self.vector(text) for text in texts])

    def vector(self, text):
        if text.startswith('q:') or 'river' in text:
            return [1, 0]
        if 'water' in text:
            return [5, 5]
        return [0, 1]


class SignallingLock:
    """The encoder's lock, signalling when a caller starts waiting for it."""

    def __init__(self):
        self.lock = threading.Lock()
        self.waiting = threading.Event()

    def acquire(self, blocking=True, timeout=-1):
        if blocking:
            self.waiting.set()
        return self.lock.acquire(blocking, timeout)

    def release(self):
        self.lock.release()


@pytest.mark.parametrize(('held_for', 'timeout', 'stopped'), [
    (None, 0.05, True),
    (1.0, 2.0, True),
    (1.99, 2.0, False),
], ids=['free worker, short deadline', 'waited, then the query hung', 'waited out the deadline'])
def test_only_a_query_that_times_out_in_the_worker_stops_it(monkeypatch, held_for, timeout, stopped):
    # The worker is shared by every session: a hung query must stop it, but a
    # caller that used up its deadline waiting for another session's query
    # must give up without touching it.
    now = [100.0]
    monkeypatch.setattr(embeddings.time, 'monotonic', lambda: now[0])
    encoder = LocalEncoder.__new__(LocalEncoder)
    encoder._lock = lock = SignallingLock()
    encoder.fingerprint = 'model'
    encoder.profile = SimpleNamespace(dimensions=2)
    encoder._channel = Mock()
    # What the socket raises when the worker does not answer in time.
    encoder._channel.recv.side_effect = TimeoutError
    encoder._stop = Mock()
    errors = []

    def search():
        try:
            encoder.encode(['text'], 'model', timeout)
        except BaseException as e:
            errors.append(e)

    if held_for is None:
        search()
    else:
        lock.lock.acquire()
        caller = threading.Thread(target=search)
        caller.start()
        assert lock.waiting.wait(5)
        now[0] += held_for
        lock.lock.release()
        caller.join(5)
        assert not caller.is_alive()

    assert [type(e) for e in errors] == [TimeoutError]
    assert encoder._channel.sendall.called is stopped
    assert encoder._stop.called is stopped
    assert not lock.lock.locked()
