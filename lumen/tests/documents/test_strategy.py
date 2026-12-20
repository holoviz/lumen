import os

from io import BytesIO
from unittest.mock import AsyncMock

import pytest

from lumen.documents import (
    DocumentError, DocumentLibrary, library, worker,
)
from lumen.documents.index import PassageIndex
from lumen.documents.models import Version
from lumen.documents.policy import Access, Policy
from lumen.documents.store import SQLiteStore
from lumen.documents.strategy import ReadPolicy, Tier
from lumen.tests.documents.test_index import page


@pytest.mark.parametrize(('counts', 'tier'), [
    ({}, Tier.DIRECT),
    ({'origin': 'upload'}, Tier.DIRECT),
    ({'files': 11}, Tier.INDEX),
    ({'size': 10 * 1024**2 + 1}, Tier.INDEX),
    ({'tokens': 32_001, 'remaining': 200_000}, Tier.INDEX),
    ({'remaining': 127_999}, Tier.INDEX),
    ({'tokens': None}, Tier.INDEX),
    ({'remaining': None}, Tier.INDEX),
    ({'files': 200, 'size': 500 * 1024**2, 'pages': 5000}, Tier.INDEX),
    ({'files': 201}, Tier.BACKGROUND),
    ({'size': 500 * 1024**2 + 1}, Tier.BACKGROUND),
    ({'pages': 5001}, Tier.BACKGROUND),
    ({'files': None}, Tier.BACKGROUND),
    ({'size': None}, Tier.BACKGROUND),
    ({'pages': None, 'tokens': None}, Tier.BACKGROUND),
    ({'origin': 'remote'}, Tier.BACKGROUND),
])
def test_read_limits_are_inclusive_and_conjunctive(counts, tier):
    bounds = dict(files=10, size=10 * 1024**2, tokens=32_000, remaining=128_000, pages=10)
    assert ReadPolicy().choose(**(bounds | counts)) == tier


def test_configurable_context_and_unknown_counts():
    policy = ReadPolicy(context_fraction=0.1, direct_tokens=100)
    assert policy.choose(1, 10, remaining=100, tokens=10) == Tier.DIRECT
    assert policy.choose(1, 10, remaining=100, tokens=11) == Tier.BACKGROUND
    with pytest.raises(ValueError):
        policy.choose(1, 10, remaining=100, tokens=-1)
    with pytest.raises(ValueError):
        ReadPolicy(context_fraction=1.1)
    with pytest.raises(ValueError):
        ReadPolicy(context_fraction=True)


@pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')
async def test_growth_promotes_cached_evidence_without_reparsing(tmp_path, monkeypatch):
    store = SQLiteStore(tmp_path, 'reports', lambda *_: Access('Ada', write=True))
    index = PassageIndex(store)
    if not index.available:
        pytest.skip('SQLite lacks FTS5')
    collection = store.create_collection(Policy(assistant=True))
    monkeypatch.setattr(library, '_profile', lambda: 'pdf')

    def add(key):
        return store.publish(store.prepare(collection, key), BytesIO(key.encode()), title=key, parser_profile='pdf')

    def parse(data, doc, version, extraction, number):
        return page(Version(doc, version, extraction, 'pdf'), data.decode(), number, 2 if data == b'alpha' else 1)

    read = AsyncMock(side_effect=parse)
    monkeypatch.setattr(worker, 'read_page', read)
    first = add('alpha')
    with DocumentLibrary(store) as direct:
        policy = ReadPolicy(direct_files=1)
        tier, reader = await direct.prepare_search(index, policy=policy, tokens=5, remaining=100, pages=2)
        assert tier == Tier.DIRECT and reader is direct
        original = await reader.read(first.document_id)
        add('beta')
        tier, reader = await direct.prepare_search(index, policy=policy, tokens=10, remaining=100, pages=3)
        assert tier == Tier.INDEX
        with reader:
            assert await reader.read(first.document_id) == original
            assert (await reader.read(first.document_id, 2)).page == 2
            assert (await reader.search('beta', None)).status == 'ok'
        tier, reader = await direct.prepare_search(index, origin='remote')
        assert tier == Tier.BACKGROUND
        with reader:
            assert (await reader.search('alpha', None)).hits[0].version == first.version
    assert [(c.args[0], c.args[-1]) for c in read.await_args_list] == [(b'alpha', 1), (b'alpha', 2), (b'beta', 1)]


@pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')
async def test_index_promotion_requires_same_owner_store(tmp_path, monkeypatch):
    owner = SQLiteStore(tmp_path, 'reports', lambda *_: Access('Ada', write=True))
    collection = owner.create_collection(Policy(frozenset({'Bob'}), assistant=True))
    owner.publish(owner.prepare(collection, 'a'), BytesIO(b'alpha'), title='a', parser_profile='pdf')
    reader = owner.with_access(lambda *_: Access('Bob'))
    monkeypatch.setattr(library, '_profile', lambda: 'pdf')
    with DocumentLibrary(reader) as direct:
        with pytest.raises(DocumentError, match='unavailable'):
            await direct.prepare_search(PassageIndex(reader), pages=1)
        with pytest.raises(ValueError, match='same session'):
            await direct.prepare_search(PassageIndex(owner), pages=1)
    with DocumentLibrary.from_folder(tmp_path) as local, pytest.raises(ValueError, match='same session'):
        await local.prepare_search(PassageIndex(owner), pages=1)
