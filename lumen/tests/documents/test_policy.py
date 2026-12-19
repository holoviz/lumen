import os

from io import BytesIO

import pytest

from lumen.documents import DocumentError
from lumen.documents.policy import Access, Policy
from lumen.documents.store import SQLiteStore

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')


def publish(store, collection, key='file'):
    return store.publish(
        store.prepare(collection, key), BytesIO(b'private'), title='Private.pdf', parser_profile='pdf-1',
    )


@pytest.mark.parametrize('denied', [None, Access('', True), Access('  ', True), Access('admin', True)])
def test_missing_principal_or_host_admin_cannot_read_private_documents(tmp_path, denied):
    grant = Access('Alice', True)
    store = SQLiteStore(tmp_path, 'reports', lambda *args: grant)
    collection = store.create_collection(Policy(assistant=True))
    doc = publish(store, collection).document_id
    grant = denied
    assert store.list() == ()
    assert store.list(assistant=True) == ()
    for lookup in (store.resolve, store.snapshot, store.delete):
        with pytest.raises(DocumentError, match='Unknown or unavailable') as exc:
            lookup(doc)
        assert exc.value.code == 'unavailable'
    with pytest.raises(DocumentError):
        store.set_policy(collection, Policy())
    with pytest.raises(DocumentError):
        store.prepare(collection, 'file')
    if not denied or not denied.principal.strip():
        with pytest.raises(DocumentError):
            store.create_collection()


@pytest.mark.parametrize('write', [False, 1])
def test_owner_needs_explicit_host_write_permission(tmp_path, write):
    grant = Access('Alice', True)
    store = SQLiteStore(tmp_path, 'reports', lambda *args: grant)
    collection = store.create_collection()
    doc = publish(store, collection).document_id
    target = store.prepare(collection, 'file')
    grant = Access('Alice', write=write)
    assert store.snapshot(doc).data == b'private'
    with pytest.raises(DocumentError):
        store.create_collection()
    with pytest.raises(DocumentError):
        store.prepare(collection, 'file')
    with pytest.raises(DocumentError):
        store.publish(target, BytesIO(b'new'), title='New', parser_profile='pdf-1')
    with pytest.raises(DocumentError):
        store.set_policy(collection, Policy(assistant=True))
    with pytest.raises(DocumentError):
        store.delete(doc)
    assert store.snapshot(doc).data == b'private'


def test_document_can_disable_assistant_for_owner(tmp_path):
    owner = SQLiteStore(tmp_path, 'reports', lambda *args: Access('Alice', True))
    collection = owner.create_collection(Policy(assistant=True))
    doc = publish(owner, collection).document_id
    assert owner.snapshot(doc, assistant=True).data == b'private'
    owner.set_policy(collection, Policy(), document_id=doc)
    assert owner.list(assistant=True) == ()
    with pytest.raises(DocumentError):
        owner.snapshot(doc, assistant=True)
    assert owner.snapshot(doc).data == b'private'


def test_overrides_only_restrict_and_do_not_grant_write_access(tmp_path):
    owner = SQLiteStore(tmp_path, 'reports', lambda *args: Access('Alice', True))
    collection = owner.create_collection(Policy(frozenset({'Bob'}), assistant=True))
    shared = publish(owner, collection, 'shared').document_id
    restricted = publish(owner, collection, 'restricted').document_id
    owner.set_policy(collection, Policy(frozenset({'Eve'}), assistant=True), document_id=restricted)
    owner.set_policy(collection, Policy(frozenset({'Bob'})), document_id=shared)
    bob = owner.with_access(lambda *args: Access('Bob', True))
    eve = owner.with_access(lambda *args: Access('Eve', True))
    assert eve.list() == ()
    assert [doc.document_id for doc in bob.list()] == [shared]
    assert bob.list(assistant=True) == ()
    assert bob.snapshot(shared).data == b'private'
    with pytest.raises(DocumentError):
        bob.snapshot(restricted)
    with pytest.raises(DocumentError):
        bob.snapshot(shared, assistant=True)
    with pytest.raises(DocumentError):
        bob.delete(shared)
    pending = owner.prepare(collection, 'shared')
    owner.set_policy(collection, Policy())
    assert bob.list() == ()
    with pytest.raises(DocumentError):
        bob.snapshot(shared)
    with pytest.raises(DocumentError):
        owner.publish(pending, BytesIO(b'late'), title='Report', parser_profile='pdf-1')
    assert owner.snapshot(shared).data == b'private'


def test_live_document_denial_during_publication(tmp_path):
    denied = set()

    def access(project, collection_id, document_id):
        assert project == 'reports'
        if document_id not in denied:
            return Access('Alice', True)
        return None

    store = SQLiteStore(tmp_path, 'reports', access)
    collection = store.create_collection()
    doc = publish(store, collection).document_id
    target = store.prepare(collection, 'file')
    with pytest.raises(DocumentError):
        store.publish(
            target, BytesIO(b'replacement'), title='New', parser_profile='pdf-1', validate=lambda _: denied.add(doc),
        )
    assert store.list() == ()
    with pytest.raises(DocumentError):
        store.snapshot(doc)
    denied.clear()
    assert store.snapshot(doc).data == b'private'


def test_equal_bytes_across_owners_have_independent_blobs(tmp_path):
    alice = SQLiteStore(tmp_path, 'reports', lambda *args: Access('Alice', True), retention_days=0)
    bob = SQLiteStore(tmp_path, 'reports', lambda *args: Access('Bob', True))
    first = publish(alice, alice.create_collection())
    second = publish(bob, bob.create_collection())
    assert first.version != second.version
    assert len(list(tmp_path.glob('*/blobs/*'))) == 2
    alice.delete(first.document_id)
    assert len(list(tmp_path.glob('*/blobs/*'))) == 1
    assert bob.snapshot(second.document_id).data == b'private'
