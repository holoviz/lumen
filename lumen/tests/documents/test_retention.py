"""Document management across independent sessions, workers and restarts."""

import asyncio
import os
import subprocess
import sys

from contextlib import suppress
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

# lumen.flowdash.access imports duckdb, which the minimal test-core environment omits.
pytest.importorskip("duckdb")

from lumen.documents import DocumentError, store
from lumen.documents.connectors.base import ConnectionDenied
from lumen.documents.connectors.local import LocalConnector
from lumen.documents.index import PassageIndex
from lumen.documents.isolation import PodmanLauncher
from lumen.documents.jobs import JobQueue, TransientError
from lumen.documents.models import Version
from lumen.documents.policy import Access, Policy
from lumen.documents.store import SQLiteStore
from lumen.documents.strategy import ReadPolicy
from lumen.flowdash.documents import Folder, ProjectDocuments
from lumen.tests.documents._helpers import page, publish
from lumen.tests.flowdash._documents import (  # noqa: F401 (pytest fixtures)
    app, document_project, document_service, document_spec,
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
        assert repository.cleanup() == 1
        repository = SQLiteStore(tmp_path, 'reports', admin)
    else:
        repository.purge(first.document_id)
    repository.purge(first.document_id)
    assert repository.snapshot(other.document_id).data == b'same'
    assert len(list(repository._directory.iterdir())) == 1
    repository.delete(other.document_id)
    repository.purge(other.document_id)
    assert not list(repository._directory.iterdir())


def test_demoted_owner_can_read_but_not_manage(service):
    actor = app()
    owner = service.session(actor)
    key = owner.create_collection()
    doc = publish(PassageIndex(owner._store), key, 'secret').document_id
    actor.still_admin = lambda: False
    session = service.session(actor)
    assert session.library(selected=doc).sharing is None
    assert session.list()[0].document_id == doc
    for handle in (owner, session):
        for policy in (Policy(frozenset({'bob'})), Policy(assistant=True)):
            with pytest.raises(DocumentError):
                handle.set_policy(key, policy)
        with pytest.raises(DocumentError):
            handle.delete(doc)
    assert not service.session(app('bob')).list()
    owner = service.session(app())
    owner.delete(doc)
    assert not session.trash()
    for action in (session.restore, session.purge):
        with pytest.raises(DocumentError):
            action(doc)
    assert owner.restore(doc).document_id == doc


def test_only_documents_can_inherit_policy(service):
    session = service.session(app())
    key = session.create_collection()
    with pytest.raises(ValueError, match='collection needs a policy'):
        session.set_policy(key, None)
    doc = publish(PassageIndex(session._store), key, 'secret').document_id
    session.set_policy(key, Policy(), document_id=doc)
    session.set_policy(key, None, document_id=doc)
    assert session.access(key, doc).restriction is None


def test_cleanup_skips_live_blobs_and_search_rechecks_once(repository, monkeypatch):
    collection = repository.create_collection(Policy(assistant=True))
    index = PassageIndex(repository)
    for key in ('one', 'two', 'three'):
        publish(index, collection, 'glacier', key=key)
    acquire = Mock(wraps=repository._pool.acquire)
    monkeypatch.setattr(repository._pool, 'acquire', acquire)
    assert len(index.search('glacier').hits) == 3
    assert acquire.call_count == 2  # Ranking snapshot, then a fresh authorization snapshot.
    lock = Mock(wraps=store.blobs.fcntl.flock)
    monkeypatch.setattr(store.blobs.fcntl, 'flock', lock)
    assert repository.cleanup() == 0
    lock.assert_not_called()


def test_retention_change_applies_only_to_future_removals(service, project):
    owner = service.session(app())
    key = owner.create_collection()
    index = PassageIndex(owner._store)
    first, second = (publish(index, key, name, key=name).document_id for name in ('one', 'two'))
    owner.delete(first)
    original = owner.trash()
    project.set('documents', {**project.raw('documents'), 'retention_days': 0})
    reopened = service.session(app())
    assert reopened.list()[0].document_id == second
    reopened.delete(second)
    assert reopened.trash() == original
    assert len(list(reopened._store._directory.iterdir())) == 1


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


@pytest.mark.parametrize('action', ['restore', 'purge'])
def test_other_admin_changes_refresh_trash_without_revoking_session(service, project, action):
    alice = service.session(app())
    project.set('general', {'admins': ['auth:alice', 'auth:carol']})
    assert alice.library().roots == ('annual',)
    carol = service.session(app('carol'))
    key = carol.create_collection()
    carol.set_policy(key, Policy(frozenset({'alice'})))
    doc = publish(PassageIndex(carol._store), key, 'forecast').document_id
    carol.delete(doc)
    assert alice.trash()[0].document_id == doc

    project.set('general', {'admins': ['auth:alice']})
    assert not alice.trash()
    with pytest.raises(DocumentError):
        getattr(alice, action)(doc)
    assert alice.library().roots == ('annual',)


def test_purge_rechecks_the_owner_before_commit(service, project, monkeypatch):
    owner = service.session(app())
    key = owner.create_collection()
    owner.set_policy(key, Policy(frozenset({'bob'})))
    doc = publish(PassageIndex(owner._store), key, 'forecast').document_id
    owner.delete(doc)
    other = service.session(app('bob'))
    current = service._current

    def demote_owner():
        snapshot = current()
        project.set('general', {'admins': []})
        return snapshot

    monkeypatch.setattr(service, '_current', demote_owner)
    with pytest.raises(DocumentError):
        other.purge(doc)
    monkeypatch.setattr(service, '_current', current)
    project.set('general', {'admins': ['auth:alice']})
    assert other.trash()[0].document_id == doc


def test_trash_checks_other_owners_once_per_snapshot(service, monkeypatch):
    owner = service.session(app())
    key = owner.create_collection()
    owner.set_policy(key, Policy(frozenset({'bob'})))
    other = service.session(app('bob'))
    index = PassageIndex(owner._store)
    for name in ('one', 'two', 'three'):
        owner.delete(publish(index, key, name, key=name).document_id)
    current = Mock(wraps=service._current)
    monkeypatch.setattr(service, '_current', current)
    assert len(other.trash()) == 3
    assert current.call_count == 2  # Check the session before and after the read.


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


@pytest.fixture
def parser(monkeypatch):
    async def read(self, data, doc, version, extraction, number):
        return page(Version(doc, version, extraction, self.profile), data.decode())

    monkeypatch.setattr(PodmanLauncher, 'check', AsyncMock())
    monkeypatch.setattr(PodmanLauncher, 'validate', AsyncMock(return_value=1))
    monkeypatch.setattr(PodmanLauncher, 'read_page', read)


@pytest.fixture
async def synced_file(service, parser):
    path = service._config.roots['annual'] / 'File.pdf'
    path.write_bytes(b'original')
    session = service.session(app())
    key = session.add_folder(Folder('annual'))
    job, _ = session._job(key)
    assert (await job.run()).ready == 1
    return session, key, session.list()[0].document_id, path


@pytest.mark.parametrize('change', ['missing', 'changed', 'restore', 'purge'])
async def test_connected_exclusion_survives_rescan_and_restart(project, synced_file, change):
    session, key, doc, path = synced_file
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


@pytest.mark.parametrize('case', ['file_cap', 'byte_cap', 'unreadable', 'oversized'])
async def test_removed_files_do_not_count_toward_sync(synced_file, case, monkeypatch):
    session, key, doc, path = synced_file
    session.delete(doc)
    os.utime(path, (1, 1))  # Force a content check even with a cached validator.
    job, _ = session._job(key)
    expected = (0, 0)
    if case == 'unreadable':
        monkeypatch.setattr(job.connector, 'stat', AsyncMock(side_effect=PermissionError))
    elif case == 'oversized':
        job.limit = path.stat().st_size - 1
    else:
        expected = (1, 4)
        path.with_name('Keep.pdf').write_bytes(b'keep')
        job.policy = ReadPolicy(confirm_files=1) if case == 'file_cap' else ReadPolicy(confirm_bytes=4)

    progress = await job.run()
    assert progress.state == 'complete'
    assert progress.failed == 0
    assert (progress.discovered, progress.size) == expected
    with session._store.transaction() as db:
        assert db.execute('SELECT count(*) FROM sync_work').fetchone()[0] == expected[0]
    scan, = session.library().scans
    assert (scan.files, scan.size) == expected
    assert not scan.queued and not scan.errors


@pytest.mark.parametrize('error', [ConnectionDenied, TransientError])
async def test_exclusion_check_preserves_provider_failures(synced_file, monkeypatch, error):
    session, key, doc, path = synced_file
    session.delete(doc)
    os.utime(path, (1, 1))
    job, _ = session._job(key)
    monkeypatch.setattr(job.connector, 'stat', AsyncMock(side_effect=error))
    now = 0
    job.queue.clock = lambda: now
    if error is TransientError:
        for _ in range(3):
            progress = await job.run()
            assert progress.state == 'retrying' and progress.queued == 0
            now = progress.retry_at
    progress = await job.run()
    assert progress.state == 'failed'
    assert progress.discovered == progress.failed == 0


async def test_removed_file_is_read_only_when_its_validator_changes(synced_file, monkeypatch):
    session, key, doc, path = synced_file
    path.write_bytes(b'changed before removal')
    session.delete(doc)
    job, _ = session._job(key)
    read = Mock(wraps=job.connector._read)
    monkeypatch.setattr(job.connector, '_read', read)
    assert (await job.run()).discovered == 0
    read.assert_not_called()
    os.utime(path, (1, 1))
    assert (await job.run()).discovered == 0
    assert read.called
    read.reset_mock()
    assert (await job.run()).discovered == 0
    read.assert_not_called()


@pytest.mark.parametrize('change', ['edit_before', 'rename', 'chmod', 'utime', 'xattr', 'rewrite', 'edit_after'])
async def test_only_new_content_republishes_a_removed_file(synced_file, change):
    session, key, doc, path = synced_file
    if change == 'edit_before':
        path.write_bytes(b'unsynced')
    session.delete(doc)
    if change == 'rename':
        path.rename(path.with_name('Renamed.pdf'))
    elif change == 'chmod':
        path.chmod(0o600)
    elif change == 'utime':
        os.utime(path, (1, 1))
    elif change == 'xattr':
        if sys.platform == 'darwin':
            subprocess.run(['xattr', '-w', 'user.test', 'tag', path], check=True)
        elif hasattr(os, 'setxattr'):
            try:
                os.setxattr(path, 'user.test', b'tag')
            except OSError as exc:
                pytest.skip(f'Cannot set extended attributes: {exc}')
        else:
            pytest.skip('Extended attributes unavailable')
    elif change == 'rewrite':
        path.write_bytes(b'original')
    elif change == 'edit_after':
        path.write_bytes(b'modified')
    job, _ = session._job(key)
    progress = await job.run()
    assert progress.state == 'complete'
    if change == 'edit_after':
        assert progress.ready == 1
        new, = session.list()
        assert new.document_id != doc
    else:
        assert progress.discovered == 0
        assert not session.list()


@pytest.mark.parametrize('state', ['in_trash', 'purged', 'upgraded', 'no_validator', 'future_mtime'])
async def test_reused_provider_id_gets_a_new_document(project, synced_file, state):
    """Only a change after removal can replace the file, even if the last sync was stale."""
    session, key, doc, path = synced_file
    path.write_bytes(b'edited before removal')
    if state == 'future_mtime':
        future = path.stat().st_mtime + 86400
        os.utime(path, (future, future))
    session.delete(doc)
    if state == 'purged':
        session.purge(doc)
    elif state in ('upgraded', 'no_validator'):
        with session._store.transaction(write=True) as db:
            db.execute('ALTER TABLE sync_exclusions DROP COLUMN validator')
            if state == 'upgraded':
                db.execute('ALTER TABLE sync_exclusions DROP COLUMN content_digest')
                db.execute('ALTER TABLE sync_manifest DROP COLUMN content_digest')
                db.execute('ALTER TABLE documents DROP COLUMN displaced')
    restarted = ProjectDocuments(project).session(app())
    job, _ = restarted._job(key)
    assert (await job.run()).discovered == 0
    assert not restarted.list()
    # Writing in place simulates inode reuse: a new validator with the same provider ID.
    path.write_bytes(b'replacement')
    assert (await job.run()).ready == 1
    new, = restarted.list()
    assert new.document_id != doc
    assert restarted.library(selected=new.document_id).page.text == 'replacement'
    with pytest.raises(DocumentError):
        restarted.restore(doc)
    if state != 'purged':
        deleted, = restarted.trash()
        assert deleted.document_id == doc and deleted.displaced
        restarted.purge(doc)
    assert (await job.run()).unchanged == 1


@pytest.mark.parametrize('seconds', [0, 3600])
async def test_removal_mid_index_restarts_the_other_files(service, parser, monkeypatch, seconds):
    owner = service.session(app())
    key = owner.add_folder(Folder('annual', seconds=seconds))
    job, _ = owner._job(key)
    assert (await job.run()).state == 'complete'
    for name in ('first', 'second', 'third'):
        (service._config.roots['annual'] / f'{name}.pdf').write_bytes(name.encode())
    started = asyncio.Event()
    stream = LocalConnector.stream

    async def block_second(self, item, limit):
        if not started.is_set() and owner.list():
            started.set()
            await asyncio.Future()
        async for part in stream(self, item, limit):
            yield part

    monkeypatch.setattr(LocalConnector, 'stream', block_second)
    monkeypatch.setattr(service, '_tick', asyncio.Event().wait)
    await service.start()
    try:
        owner.sync(key)
        task = service._tasks[key]
        await asyncio.wait_for(started.wait(), 10)
        removed, = owner.list()
        owner.delete(removed.document_id)
        with suppress(asyncio.CancelledError):
            await task
        config, due = service._due()
        assert key in due
        service._start_sync(key, config)
        await service._tasks[key]
        assert owner.progress(key).ready == 2
        assert {file.status for file in owner.library().files} == {'Ready'}
        assert removed not in owner.list()
    finally:
        await service.close()
