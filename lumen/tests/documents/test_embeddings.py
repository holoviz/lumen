import asyncio
import os
import threading

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from io import BytesIO
from unittest.mock import Mock

import numpy as np
import pytest

from lumen.documents import DocumentError, embeddings, index
from lumen.documents.chunking import Section
from lumen.documents.embeddings import LocalEncoder, Profile, SemanticIndex
from lumen.documents.index import PassageIndex
from lumen.documents.models import LayoutSpan
from lumen.documents.policy import Access, Policy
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


@pytest.mark.parametrize('failure', ['missing', 'quota', 'timeout', 'bad_shape', 'nan', 'failed_batch'])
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
                 'failed_batch': RuntimeError('private error')}[failure]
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
