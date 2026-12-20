import asyncio
import json
import os
import sqlite3
import zlib

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from io import BytesIO
from threading import Barrier
from unittest.mock import Mock

import pytest

from lumen.documents import DocumentError, DocumentLibrary, index
from lumen.documents.chunking import Section
from lumen.documents.coords import PageGeometry, quad
from lumen.documents.index import PassageIndex
from lumen.documents.models import Page
from lumen.documents.policy import Access, Policy
from lumen.documents.retrieval import IndexedLibrary, Search, cuts_number
from lumen.documents.store import SQLiteStore

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')


@pytest.fixture
def store(tmp_path):
    return SQLiteStore(tmp_path, 'reports', lambda *args: Access('Alice', write=True))


@pytest.fixture
def collection(store):
    return store.create_collection(Policy(assistant=True))


@pytest.fixture
def passages(store):
    result = PassageIndex(store)
    if not result.available:
        pytest.skip('SQLite lacks FTS5')
    return result


def page(version, text, number=1, count=1):
    geometry = PageGeometry((-5, 0, 800, 900), (0, 0, 790, 820), 90, 2.5)
    glyphs = tuple(None if c.isspace() else quad((i, 1, i + 1, 2)) for i, c in enumerate(text))
    return Page(version.document_id, version.version, version.extraction_id, number, count, geometry,
                'ok' if text else 'empty', text, glyphs)


def pages(stream, version):
    texts = stream.read().decode().split('|')
    for number, text in enumerate(texts, 1):
        yield page(version, text, number, len(texts))


def publish(passages, collection, text, key='file', *, extract=pages, **kwargs):
    return passages.publish(
        passages.store.prepare(collection, key), BytesIO(text.encode()), title='Report',
        parser_profile='pdf-1', extract=extract, **kwargs,
    )


def test_replace_and_delete_exclude_stale_postings_before_cleanup(passages, store, collection):
    first = publish(passages, collection, 'alpha|beta')
    assert passages.search('beta').hits[0].page == 2
    second = publish(passages, collection, 'alpha|gamma')
    assert second.document_id == first.document_id
    assert passages.search('beta').status == 'not_found'
    assert passages.search('gamma').hits[0].version == second.version
    assert passages.search('alpha').hits[0].extraction_id == second.extraction_id
    with store.transaction() as db:
        # Replacing a version removes its text at once, as deleting does.
        assert not db.execute("SELECT 1 FROM passage_fts WHERE passage_fts MATCH 'beta'").fetchone()
        assert [r[0] for r in db.execute('SELECT extraction_id FROM passage_builds')] == [second.extraction_id]
    store.cleanup()
    with store.transaction() as db:
        assert db.execute('SELECT count(*) FROM passage_sources').fetchone()[0] == 2
        assert not db.execute("SELECT 1 FROM passage_fts WHERE passage_fts MATCH 'beta'").fetchone()
    store.delete(second.document_id)
    assert not passages.search('gamma').hits
    with pytest.raises(DocumentError):
        passages.read(second.document_id)
    store.cleanup()
    with store.transaction() as db:
        for table in ('passage_builds', 'passage_sources', 'passage_chunks'):
            assert not db.execute(f'SELECT 1 FROM {table}').fetchone()


def test_retry_with_original_target_skips_extraction(passages, store, collection):
    target = store.prepare(collection, 'file')
    first = publish(passages, collection, 'alpha')
    retry = passages.publish(target, BytesIO(b'alpha'), title='Report', parser_profile='pdf-1',
                             extract=Mock(side_effect=AssertionError))
    assert retry == first
    assert passages.search('alpha').hits[0].version == first.version


def test_stage_hidden_and_cancelled_final_transaction_keeps_old_hits(passages, store, collection):
    old = publish(passages, collection, 'old')

    def cancel(db):
        if db.execute('SELECT count(*) FROM passage_chunks').fetchone()[0] == 34:
            raise asyncio.CancelledError

    def extract(stream, version):
        for i in range(33):
            yield Section(str(i), 'pending')
        assert passages.search('old').hits[0].version == old.version
        assert passages.search('pending').status == 'not_found'
        store.cleanup()

    with pytest.raises(asyncio.CancelledError):
        publish(passages, collection, 'new', extract=extract, check=cancel)
    assert store.snapshot(old.document_id).data == b'old'
    assert passages.search('old').hits[0].version == old.version
    with store.transaction() as db:
        assert db.execute('SELECT count(*) FROM passage_chunks').fetchone()[0] == 1


@pytest.mark.parametrize('failure', ['missing', 'wrong_version', 'short_map', 'duplicate', 'empty', 'parser'])
def test_incomplete_or_failed_extraction_cannot_replace_index(passages, collection, failure):
    old = publish(passages, collection, 'old')

    def fail(stream, version):
        first = page(version, 'new', count=2)
        if failure == 'empty':
            return
        if failure == 'wrong_version':
            yield replace(first, extraction_id=old.extraction_id)
        elif failure == 'short_map':
            yield replace(first, quads=())
        elif failure == 'duplicate':
            yield first
            yield first
        elif failure == 'parser':
            raise DocumentError('corrupt', 'Corrupt PDF.')
        else:
            yield first

    with pytest.raises(DocumentError):
        publish(passages, collection, 'new', extract=fail)
    assert passages.search('old').hits[0].version == old.version
    assert passages.search('new').status == 'not_found'


def test_duplicate_section_locator_is_rejected(passages, collection):
    sections = [Section('slide:1', 'first'), Section('slide:1', 'second')]
    with pytest.raises(ValueError, match='locator'):
        publish(passages, collection, 'slides', extract=lambda *_: sections)


def test_stage_expires_between_batches(passages, store, collection):
    def extract(stream, version):
        for i in range(32):
            yield Section(str(i), 'pending')
        with store.transaction(write=True) as db:
            db.execute('UPDATE passage_builds SET touched = 0 WHERE extraction_id IS NULL')
        store.cleanup()
        yield Section('last', 'pending')

    with pytest.raises(DocumentError) as exc:
        publish(passages, collection, 'slides', extract=extract)
    assert exc.value.code == 'changed'
    assert not passages.search('pending').hits


@pytest.mark.parametrize('field', ['version', 'parser_profile'])
def test_add_rejects_mismatched_version_before_staging(passages, store, collection, field):
    current = store.publish(store.prepare(collection, 'file'), BytesIO(b'alpha'), title='Report', parser_profile='pdf-1')
    check = Mock()
    with pytest.raises(DocumentError, match='unavailable'):
        passages.add(replace(current, **{field: 'stale'}), [Section('one', 'alpha')], check=check)
    check.assert_not_called()


def test_sql_failure_rolls_back_activation(passages, store, collection):
    first = publish(passages, collection, 'old')
    with store.transaction(write=True) as db:
        db.execute('''CREATE TRIGGER fail BEFORE UPDATE OF extraction_id ON passage_builds
                      BEGIN SELECT RAISE(ABORT, 'activation'); END''')
    with pytest.raises(sqlite3.IntegrityError, match='activation'):
        publish(passages, collection, 'replacement')
    assert store.snapshot(first.document_id).version == first
    assert passages.search('old').hits[0].version == first.version


def test_concurrent_publication_cannot_mix_versions(passages, collection):
    publish(passages, collection, 'old')
    ready = Barrier(2, timeout=10)

    def extract(stream, version):
        yield from pages(stream, version)
        ready.wait()

    def update(text):
        try:
            return publish(passages, collection, text, extract=extract)
        except DocumentError as exc:
            return exc.code

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(update, ['left', 'right']))
    assert results.count('changed') == 1
    loser = results.index('changed')
    assert not passages.search(('left', 'right')[loser]).hits
    hit, = passages.search(('right', 'left')[loser]).hits
    assert hit.version == results[1 - loser].version
    assert passages.read(hit.document_id).text == hit.quote


def test_authorization_and_chat_scope_precede_ranking(passages, store, collection):
    allowed = publish(passages, collection, 'large report about the needle')
    expected = passages.search('needle')
    decoys = '|'.join(['needle ' * 20] * 80)
    restricted = publish(passages, collection, decoys, 'restricted')
    store.set_policy(collection, Policy(), document_id=restricted.document_id)
    bob = store.with_access(lambda *args: Access('Bob', write=True))
    other = PassageIndex(bob)
    private = publish(other, bob.create_collection(Policy(assistant=True)), decoys)
    alice_doc, = store.list(assistant=True)
    bob_doc, = bob.list(assistant=True)
    assert alice_doc.title == bob_doc.title == 'Report'
    assert alice_doc.document_id == allowed.document_id
    assert bob_doc.document_id == private.document_id
    assert alice_doc.document_id != bob_doc.document_id
    assert {h.document_id for h in expected.hits} == {alice_doc.document_id}
    assert passages.search('needle') == expected
    assert {h.document_id for h in other.search('needle').hits} == {bob_doc.document_id}
    assert not other.search('needle', (allowed.document_id,)).hits
    with pytest.raises(DocumentError, match='unavailable'):
        other.read(allowed.document_id)
    extra = publish(passages, collection, decoys, 'in-project')
    assert passages.search('needle', (allowed.document_id,)) == expected
    assert passages.search('needle', ()).status == 'not_found'
    session = PassageIndex(store.with_access(lambda p, c, d: None if d == extra.document_id else Access('Alice')))
    assert session.search('needle') == expected
    store.set_policy(collection, Policy())
    assert session.search('needle').status == 'not_found'


def test_denied_documents_do_not_change_term_weights(passages, store, collection):
    publish(passages, collection, 'rare|common|common|common')
    before = passages.search('common rare')
    assert before.hits[0].quote == 'rare'
    private = store.create_collection(Policy())
    publish(passages, private, '|'.join(['rare'] * 80))
    assert passages.search('common rare') == before


def test_revocation_before_delivery_stops_search(passages, store, collection, monkeypatch):
    publish(passages, collection, 'private')
    read = index._read

    def revoke(*args):
        source = read(*args)
        store.set_policy(collection, Policy())
        return source

    monkeypatch.setattr(index, '_read', revoke)
    with pytest.raises(DocumentError, match='unavailable'):
        passages.search('private')


def test_revocation_during_staging_fences_publication(passages, store, collection):
    old = publish(passages, collection, 'before')

    def revoke(stream, version):
        yield from pages(stream, version)
        store.set_policy(collection, Policy())

    with pytest.raises(DocumentError):
        publish(passages, collection, 'after', extract=revoke)
    assert not passages.search('before').hits
    store.set_policy(collection, Policy(assistant=True))
    assert passages.search('before').hits[0].version == old.version


def test_repeated_numbers_ligatures_and_rebuild(passages, collection, store):
    text = '28.4 in the abstract\r\nThe oﬃce recorded 28.4 here.'
    version = publish(passages, collection, text)
    source = passages.read(version.document_id)
    assert source == page(version, text)
    assert source.blocks[1].start == text.index('The')
    result = passages.search('28.4')
    hit, = result.hits
    second = text.rindex('28.4')
    assert result.offsets == (((0, 4), (second, second + 4)),)
    assert hit == source.resolve(text, start=0)
    assert source.resolve('28.4', start=second).quads == source.quads[second:second + 4]
    assert passages.search('OFFICE').offsets == (((text.index('oﬃce'), text.index('oﬃce') + 4),),)
    with store.transaction(write=True) as db:
        db.execute("INSERT INTO passage_fts(passage_fts) VALUES ('delete-all')")
    assert not passages.search('28.4').hits
    with store.transaction(write=True) as db:
        db.execute('DROP TABLE passage_fts')
    assert passages.search('28.4').status == 'index_unavailable'
    passages.rebuild()
    assert passages.search('28.4') == result
    assert publish(passages, collection, text, extract=Mock(side_effect=AssertionError)) == version


def test_distant_numbers_in_one_chunk_have_distinct_offsets(passages, collection):
    text = '28.4 ' + 'abc ' * 200 + ' -28.4%'
    publish(passages, collection, text)
    result = passages.search('28.4')
    assert result.offsets == (((0, 4),), ((text.index('-'), len(text)),))
    first, second = result.hits
    assert first.end <= second.start
    assert second.quote.endswith('-28.4%')


def test_clamped_context_does_not_turn_a_range_into_a_negative_number(passages, collection):
    # The first context ends just before the hyphen. The union exceeds the anchor limit.
    text = 'abc ' * 64 + 'find' + ' abc' * 63 + '  10-20' + ' abc' * 62 + ' find' + ' abc' * 64
    version = publish(passages, collection, text)
    source = passages.read(version.document_id)
    first, second = passages.search('find').hits
    assert first.quote.endswith('10')
    assert second.quote.startswith('20')
    assert all(not cuts_number(source, hit) for hit in (first, second))


@pytest.mark.parametrize(('query', 'text', 'match'), [
    ('28.4', '128.45 in abstract, and 28.4 in body.', '28.4'),
    ('28.4', '128.45 in abstract, and -28.4% in body.', '-28.4%'),
    ('cat', 'The catalog has a cat.', 'cat'),
    ('cafe', 'The cafe\u0301 is open.', 'cafe\u0301'),
])
def test_match_offsets_cover_only_whole_source_tokens(passages, collection, query, text, match):
    publish(passages, collection, text)
    start = text.rindex(match)
    assert passages.search(query).offsets == (((start, start + len(match)),),)


@pytest.mark.parametrize('separator', ['-', '/', '_'])
def test_bare_separators_do_not_boost_identifiers(passages, collection, separator):
    publish(passages, collection, f'revenue foo{separator}bar|revenue revenue revenue')
    assert passages.search(f'revenue {separator} missing2024').hits[0].page == 2


def test_repeated_query_identifier_counts_once(passages, collection):
    publish(passages, collection, 'Q1|Q2 Q2 Q2')
    assert passages.search('Q1 Q1 Q2').hits[0].page == 2


def test_literal_phrase_and_identifier_boost(passages, collection):
    publish(passages, collection, 'a b 123 ' * 50 + '|The latest A-B/123 report|latest report A-B/123')
    assert passages.search('latest A-B/123').hits[0].page == 2
    assert passages.search('missing A-B/123').hits[0].page != 1
    assert passages.search('" OR (something) NEAR * : ^').status == 'not_found'
    assert passages.search('"\'()!@#*%^:').status == 'not_found'
    assert passages.search('A-B/123').hits[0].page != 1
    assert passages.search(' '.join(str(i) for i in range(33))).status == 'partial'


def test_structure_headings_do_not_enter_quotes(passages, collection):
    sections = [Section('sheet:Q2!A3', '28.4', ('Quarterly', 'Revenue')), Section('slide:6', 'Costs')]
    version = publish(passages, collection, 'workbook', extract=lambda *_: sections)
    result = passages.search('Revenue')
    hit, = result.hits
    assert hit.locator == 'sheet:Q2!A3'
    assert not hasattr(hit, 'page')
    assert hit.quote == '28.4'
    assert result.offsets == ((),)
    assert passages.read(version.document_id, hit.locator) == sections[0]


def test_overlap_neighbor_context_and_budget(passages, collection):
    text = '文' * 380 + ' target ' + '字' * 600
    publish(passages, collection, text)
    result = passages.search('target')
    hit, = result.hits
    assert hit.start < 360 and hit.end > 400
    assert result.offsets == (((381, 387),),)
    assert hit.quote == text[hit.start:hit.end]
    narrow, = passages.search('target', budget=6).hits
    assert narrow.quote == 'target'
    assert passages.search('target', budget=2).status == 'partial'
    publish(passages, collection, '|'.join(['target'] * 12))
    assert len(passages.search('target').hits) == 8
    assert len(passages.search('target', budget=12).hits) == 2


@pytest.mark.parametrize('documents', ['abc', b'abc'])
def test_search_rejects_a_bare_document_id(passages, documents):
    with pytest.raises(TypeError, match='documents'):
        passages.search('alpha', documents)


@pytest.mark.parametrize(('query', 'budget'), [(None, 1), (b'alpha', 1), ('alpha', True), ('alpha', 1.5), ('alpha', 0)])
def test_search_requires_text_and_a_positive_integer_budget(passages, query, budget):
    with pytest.raises(ValueError):
        passages.search(query, budget=budget)


def test_read_rejects_boolean_page(passages, collection):
    version = publish(passages, collection, 'alpha')
    with pytest.raises(DocumentError) as exc:
        passages.read(version.document_id, True)
    assert exc.value.code == 'invalid_page'


async def test_indexed_pdf_search_rejects_section_hits(passages, collection):
    version = publish(passages, collection, 'slides', extract=lambda *_: [Section('slide:1', 'alpha')])
    with IndexedLibrary(passages) as library:
        search = Search('alpha', (version.document_id,))
        with pytest.raises(DocumentError) as exc:
            await search.scan(library)
        assert exc.value.code == 'unsupported'
        assert not search.more


async def test_empty_partial_ocr_and_promotion(passages, store, collection):
    assert passages.search('alpha').status == 'not_found'
    first = store.publish(store.prepare(collection, 'file'), BytesIO(b'alpha'), title='Report', parser_profile='pdf-1')
    assert passages.search('alpha').status == 'partial'
    pending = passages.search('alpha', (first.document_id,))
    assert pending.status == 'partial' and pending.not_indexed and not pending.hits
    passages.add(first, [page(first, 'alpha')])
    assert not passages.search('alpha', (first.document_id,)).not_indexed
    assert passages.search('alpha').status == 'ok'
    assert passages.search('missing').status == 'not_found'
    publish(passages, collection, 'image', key='scan', extract=lambda _, v: [replace(page(v, ''), status='needs_ocr')])
    with IndexedLibrary(passages) as library:
        docs = await library.list()
        search = Search('alpha', tuple(doc.document_id for doc in docs))
        hit, = await search.scan(library)
        assert hit == (await library.read(first.document_id)).resolve('alpha')
        assert not search.more and search.matched
        assert search.errors == {'partial'}
        assert search.versions == {first.document_id: first.version}
        assert await search.scan(library) == []
    with pytest.raises(DocumentError, match='closed'):
        await library.read(first.document_id)


async def test_missing_fts5_does_not_break_direct_reads(store, collection, monkeypatch):
    monkeypatch.setattr(index, '_fts5', lambda db: False)
    passages = PassageIndex(store)
    assert passages.search('alpha').status == 'index_unavailable'
    with pytest.raises(DocumentError, match='FTS5'):
        publish(passages, collection, 'alpha')
    from lumen.tests.documents.test_pdf import line, make_pdf

    version = store.publish(store.prepare(collection, 'file'), BytesIO(make_pdf(line('alpha'))),
                            title='Report', parser_profile=DocumentLibrary.parser_profile())
    with IndexedLibrary(passages) as library:
        search = Search('alpha', (version.document_id,))
        assert await search.scan(library) == []
        assert search.errors == {'index_unavailable'}
        assert not search.more and not search.matched
    with DocumentLibrary(store) as library:
        assert (await library.read(version.document_id)).text == 'alpha'


def test_search_without_a_readable_document_never_ranks_shared_postings(passages, store, collection, monkeypatch):
    publish(passages, collection, 'needle')
    bob = PassageIndex(store.with_access(lambda *args: None))
    monkeypatch.setattr(index, '_rank', Mock(side_effect=AssertionError('ranked without scope')))
    assert bob.search('needle').status == 'not_found'
    assert passages.search('needle', ()).status == 'not_found'


def test_delete_removes_searchable_text_before_retention_ends(passages, store, collection):
    deleted = publish(passages, collection, 'alpha|gamma')
    kept = publish(passages, collection, 'beta', 'kept')
    store.delete(deleted.document_id)
    with store.transaction() as db:
        assert db.execute('PRAGMA secure_delete').fetchone()[0] == 1
        assert not db.execute("SELECT 1 FROM passage_fts WHERE passage_fts MATCH 'gamma'").fetchone()
        assert [r[0] for r in db.execute('SELECT extraction_id FROM passage_builds')] == [kept.extraction_id]
        # The blob stays for the retention period.
        assert db.execute('SELECT count(*) FROM versions').fetchone()[0] == 2
    assert passages.search('beta').hits[0].document_id == kept.document_id


def test_glyphs_are_stored_compactly_and_decoded_on_access(passages, store, collection):
    text = 'needle ' * 5000
    version = publish(passages, collection, text)
    with store.transaction() as db:
        stored = db.execute('SELECT glyphs FROM passage_sources').fetchone()[0]
    assert isinstance(stored, bytes)
    assert len(stored) * 4 < len(json.dumps(page(version, text).quads, separators=(',', ':')))
    result = passages.read(version.document_id)
    assert isinstance(result.quads, index.Glyphs) and result.quads._values is None
    assert result == page(version, text)
    assert result.quads[6] is None and result.quads[-2] == quad((len(text) - 2, 1, len(text) - 1, 2))
    assert result.quads[:2] == page(version, text).quads[:2]
    hit = passages.search('needle').hits[0]
    assert hit.quads == tuple(q for q in page(version, text).quads[hit.start:hit.end] if q)


@pytest.mark.parametrize('data', [b'G1', b'G1\x01\x00\x00\x00not zlib', b'G1\x01\x00\x00\x00' + zlib.compress(b'odd')])
def test_corrupt_glyph_data_is_reported_as_corrupt(data):
    with pytest.raises(DocumentError) as error:
        index.Glyphs(data)[0]
    assert error.value.code == 'corrupt'


def test_glyphs_compare_like_a_tuple():
    quads = (quad((0, 1, 1, 2)), None)
    glyphs = index.Glyphs(index.Glyphs.pack(quads))
    assert glyphs == quads and hash(glyphs) == hash(quads)
    assert glyphs != list(quads)


def test_json_glyphs_from_an_earlier_index_still_read(passages, store, collection):
    version = publish(passages, collection, 'a b')
    with store.transaction(write=True) as db:
        db.execute('UPDATE passage_sources SET glyphs = ?', ('[[[0,2],[1,2],[1,1],[0,1]],null,[[2,2],[3,2],[3,1],[2,1]]]',))
    assert passages.read(version.document_id) == page(version, 'a b')


def test_document_text_beyond_the_index_limit_is_refused(store, collection):
    limited = PassageIndex(store, max_chars=12)
    if not limited.available:
        pytest.skip('SQLite lacks FTS5')
    publish(limited, collection, 'alpha|beta', 'small')
    with pytest.raises(DocumentError) as error:
        publish(limited, collection, 'alpha|beta|gamma', 'large')
    assert error.value.code == 'output_limit'
    assert [d.title for d in store.list()] == ['Report']
    with pytest.raises(ValueError):
        PassageIndex(store, max_chars=0)


def test_search_loads_a_bounded_number_of_pages(passages, collection, monkeypatch):
    from lumen.documents import retrieval

    publish(passages, collection, '|'.join(['needle'] * 12))
    reads = []
    read = index._read
    monkeypatch.setattr(index, '_read', lambda *args: reads.append(args[2]) or read(*args))
    monkeypatch.setattr(retrieval, '_MAX_SOURCES', 3)
    result = passages.search('needle')
    assert len(reads) == 3 and len(result.hits) == 3 and result.status == 'partial'


def test_titles_drop_characters_that_hide_or_reorder_text(passages, store, collection):
    passages.publish(
        store.prepare(collection, 'file'), BytesIO(b'alpha'), title='invoice\u202etxt.exe\U000e0041',
        parser_profile='pdf-1', extract=pages,
    )
    assert [d.title for d in store.list()] == ['invoicetxt.exe']
    with pytest.raises(ValueError):
        passages.publish(
            store.prepare(collection, 'other'), BytesIO(b'beta'), title='\u2066\u2069',
            parser_profile='pdf-1', extract=pages,
        )
