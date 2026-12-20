"""Document management across independent sessions, workers and restarts."""

import os

from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from lumen.documents import DocumentError, store
from lumen.documents.index import PassageIndex
from lumen.documents.isolation import PodmanLauncher
from lumen.documents.jobs import JobQueue
from lumen.documents.models import Version
from lumen.documents.policy import Access, Policy
from lumen.documents.store import SQLiteStore
from lumen.flowdash.documents import Folder, ProjectDocuments
from lumen.tests.documents.test_index import page, publish
from lumen.tests.flowdash.test_documents import (
    app, project, service, spec,
)

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')


def admin(*_):
    return Access('alice', write=True, admin=True)


@pytest.fixture
def repository(tmp_path):
    return SQLiteStore(tmp_path, 'reports', admin)


def test_delegated_cannot_share_even_one_file(repository):
    shared = Policy(frozenset({'bob'}))
    with pytest.raises(DocumentError):
        repository.create_collection(shared, delegated=True)
    collection = repository.create_collection(delegated=True)
    doc = publish(PassageIndex(repository), collection, 'secret').document_id
    for key in (None, doc):
        with pytest.raises(DocumentError):
            repository.set_policy(collection, shared, document_id=key)
    repository.set_policy(collection, Policy(assistant=True))
    assert repository.snapshot(doc, assistant=True).data == b'secret'
    assert not repository.with_access(lambda *_: Access('bob', True, admin=True)).list()


def test_delete_during_parse_and_private_recovery(tmp_path, repository):
    collection = repository.create_collection(Policy(frozenset({'bob'}), assistant=True))
    index = PassageIndex(repository)
    original = publish(index, collection, 'glacier')
    doc = original.document_id
    reader = repository.with_access(lambda *_: Access('bob', True))
    assert reader.snapshot(doc, assistant=True).data == b'glacier'
    queue = JobQueue(repository)
    queue.enqueue(repository.prepare(collection, 'file'), BytesIO(b'next'), title='File', profile='pdf', trusted=True)
    lease = queue.claim()

    def extract(stream, version):
        yield page(version, 'late text')
        repository.delete(doc)

    with pytest.raises(DocumentError):
        publish(index, collection, 'late text', extract=extract)
    assert queue.progress(lease.id).state == 'cancelled'
    with pytest.raises(DocumentError):
        queue.complete(lease)
    assert not reader.trash()
    for action in (reader.restore, reader.purge, reader.snapshot):
        with pytest.raises(DocumentError):
            action(doc)
    assert not index.search('glacier').hits
    with repository.transaction() as db:
        assert db.execute('SELECT count(*) FROM passage_sources').fetchone()[0] == 0
    reopened = SQLiteStore(tmp_path, 'reports', admin)
    deleted, = reopened.trash()
    assert deleted.document_id == doc
    restored = reopened.restore(doc)
    assert restored.document_id == doc and restored.version != original.version
    assert reopened.snapshot(doc).data == b'glacier'
    assert not reopened.list(assistant=True) and not reader.list()
    assert not reopened.trash()
    reopened.delete(doc)
    for action in (reopened.restore, reopened.purge):
        with pytest.raises(DocumentError):
            action(doc, version=deleted.version)
    assert reopened.restore(doc).version != restored.version
    with pytest.raises(DocumentError):
        reopened.resolve(doc, version=original.version, extraction_id=original.extraction_id)
    with pytest.raises(DocumentError):
        reopened.restore(doc)


@pytest.mark.parametrize('expire', [True, False])
def test_purge_preserves_live_references(tmp_path, repository, monkeypatch, expire):
    now = Mock(return_value=100)
    monkeypatch.setattr(store, 'time', SimpleNamespace(time=now))
    collection = repository.create_collection()
    index = PassageIndex(repository)
    first, other = (publish(index, collection, 'same', key=key) for key in ('one', 'two'))
    # Model two valid references to one inode without changing the store's deduplication domain.
    with repository.transaction(write=True) as db:
        db.execute('UPDATE versions SET blob_key=(SELECT blob_key FROM versions WHERE version=?)', (first.version,))
    repository.delete(first.document_id)
    if expire:
        now.return_value += 30 * 86400
        assert not repository.trash()
        with pytest.raises(DocumentError):
            repository.restore(first.document_id)
        repository = SQLiteStore(tmp_path, 'reports', admin)
    else:
        repository.purge(first.document_id)
    repository.purge(first.document_id)
    assert repository.snapshot(other.document_id).data == b'same'
    assert len(list(repository._directory.iterdir())) == 1
    repository.delete(other.document_id)
    repository.purge(other.document_id)
    assert not list(repository._directory.iterdir())


def test_live_owner_cannot_recover_without_admin(service):
    owner = service.session(app())
    key = owner.create_collection()
    doc = publish(PassageIndex(owner._store), key, 'secret').document_id
    session = service.session(app(admin=False))
    session.set_policy(key, Policy(assistant=True))
    session.delete(doc)
    assert not session.trash()
    for action in (session.restore, session.purge):
        with pytest.raises(DocumentError):
            action(doc)
    assert owner.restore(doc).document_id == doc


def test_cleanup_skips_live_blobs_and_search_rechecks_once(repository, monkeypatch):
    collection = repository.create_collection(Policy(assistant=True))
    index = PassageIndex(repository)
    for key in ('one', 'two', 'three'):
        publish(index, collection, 'glacier', key=key)
    connect = Mock(wraps=store.sqlite3.connect)
    monkeypatch.setattr(store.sqlite3, 'connect', connect)
    assert len(index.search('glacier').hits) == 3
    assert connect.call_count == 2  # Ranking snapshot, then a fresh authorization snapshot.
    lock = Mock(wraps=store.blobs.fcntl.flock)
    monkeypatch.setattr(store.blobs.fcntl, 'flock', lock)
    repository.cleanup()
    lock.assert_not_called()


def test_immediate_expiry_in_hosted_project(project):
    project.set('documents', {**project.raw('documents'), 'retention_days': 0})
    owner = ProjectDocuments(project).session(app())
    key = owner.create_collection()
    doc = publish(PassageIndex(owner._store), key, 'secret').document_id
    owner.delete(doc)
    assert not owner.trash() and not list(owner._store._directory.iterdir())


def test_shared_admin_needs_live_owner_policy_for_recovery(service, project):
    owner = service.session(app())
    key = owner.create_collection()
    doc = publish(PassageIndex(owner._store), key, 'secret').document_id
    owner.set_policy(key, Policy(frozenset({'bob'})))
    other = service.session(app('bob'))
    other.delete(doc)
    assert other.trash()[0].document_id == doc
    project.set('documents', {**project.raw('documents'), 'collections': {key: {'deny_users': ['alice']}}})
    other = service.session(app('bob'))
    assert not other.trash()
    with pytest.raises(DocumentError):
        other.restore(doc)


def test_revision_and_lockout_checks(service):
    owner = service.session(app())
    key = owner.create_collection()
    other = service.session(app('bob'))
    grant = Policy(frozenset({'bob'}))
    with pytest.raises(DocumentError):
        other.set_policy(key, grant)
    owner.set_policy(key, grant)
    stale = other.access(key)
    with pytest.raises(DocumentError):
        other.set_policy(key, Policy())
    owner.set_policy(key, Policy(assistant=True))
    with pytest.raises(DocumentError):
        owner.set_policy(key, grant, revision=stale.revision)
    assert owner.access(key).collection == Policy(assistant=True)
    with pytest.raises(DocumentError):
        other.set_policy(key, grant)


@pytest.mark.parametrize('level', ['collections', 'documents'])
def test_denied_admin_cannot_see_trash_or_restore(service, project, level):
    owner = service.session(app())
    key = owner.create_collection()
    doc = publish(PassageIndex(owner._store), key, 'secret').document_id
    owner.delete(doc)
    project.set('documents', {**project.raw('documents'), level: {key if level == 'collections' else doc: {
        'deny_users': ['alice'],
    }}})
    current = service.session(app())
    assert not current.trash()
    for session in (owner, current):
        for action in (session.restore, session.purge):
            with pytest.raises(DocumentError):
                action(doc)


@pytest.mark.parametrize('change', ['missing', 'changed', 'restore', 'purge'])
async def test_connected_exclusion_survives_rescan_and_restart(service, project, monkeypatch, change):
    async def read(self, data, doc, version, extraction, number):
        return page(Version(doc, version, extraction, self.profile), 'original')

    monkeypatch.setattr(PodmanLauncher, 'check', AsyncMock())
    monkeypatch.setattr(PodmanLauncher, 'validate', AsyncMock(return_value=1))
    monkeypatch.setattr(PodmanLauncher, 'read_page', read)
    path = service._config.roots['annual'] / 'File.pdf'
    path.write_bytes(b'original')
    session = service.session(app())
    key = session.add_folder(Folder('annual'))
    job, _ = session._job(key)
    assert (await job.run()).ready == 1
    doc = session.list()[0].document_id
    session.delete(doc)
    if change == 'purge':
        session.purge(doc)
    restarted = ProjectDocuments(project).session(app())
    job, _ = restarted._job(key)
    assert (await job.run()).discovered == 0
    assert not restarted.library().files
    if change == 'restore':
        restarted.restore(doc)
        assert restarted.list()[0].document_id == doc
        job, _ = restarted._job(key)
        assert (await job.run()).ready == 1
        assert restarted.library(selected=doc).page.text == 'original'
    else:
        if change == 'missing':
            path.unlink()
        elif change == 'changed':
            path.write_bytes(b'conflict')
        with pytest.raises(DocumentError):
            restarted.restore(doc)
        assert not restarted.list()
