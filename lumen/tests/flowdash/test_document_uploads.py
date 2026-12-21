"""Private uploads through the hosted document store, with a local test parser."""

import asyncio
import os
import threading

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
import yaml

pytest.importorskip('pypdfium2')
pytest.importorskip('pypdf')
pytest.importorskip('duckdb')

from lumen.documents import DocumentError
from lumen.documents.connectors.upload import MAX_BATCH, MAX_FILE, MAX_FILES
from lumen.documents.isolation import PodmanLauncher
from lumen.documents.models import Version
from lumen.documents.policy import Policy
from lumen.flowdash.documents import Folder, ProjectDocuments
from lumen.flowdash.project import ProjectError, load_project
from lumen.tests.documents._helpers import page
from lumen.tests.documents.pdfs import line, make_pdf
from lumen.tests.flowdash._documents import app

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='Document storage requires POSIX')
PDF = make_pdf(line('Private revenue'))
NEW = make_pdf(line('Revised revenue'))
LOCKED = make_pdf(line('Private revenue'), password='private')
FILES = [('Report.pdf', PDF)]


@pytest.fixture
def project(tmp_path):
    root = tmp_path / 'reports'
    root.mkdir()

    def load(uploads=True):
        path = tmp_path / 'flowdash.yaml'
        path.write_text(yaml.safe_dump({
            'general': {'admins': ['auth:alice']},
            'documents': {
                'project_id': 'reports', 'storage': str(tmp_path / 'private'), 'image': 'b' * 64,
                'access': {'allow_users': ['alice', 'bob']}, 'roots': {'reports': str(root)}, 'uploads': uploads,
            },
        }))
        return ProjectDocuments(load_project(path))

    return load


@pytest.fixture
def parser(monkeypatch):
    async def validate(self, data):
        if data == LOCKED:
            raise DocumentError('encrypted', 'sensitive parser text')
        return 1

    async def read_page(self, data, doc, version, extraction, number):
        if data not in (PDF, NEW):
            raise RuntimeError('sensitive parser text')
        return page(Version(doc, version, extraction, self.profile), 'Original' if data == PDF else 'Updated')

    monkeypatch.setattr(PodmanLauncher, 'check', AsyncMock())
    monkeypatch.setattr(PodmanLauncher, 'validate', validate)
    monkeypatch.setattr(PodmanLauncher, 'read_page', read_page)


@pytest.fixture
async def service(project, parser):
    service = project()
    await service.start()
    try:
        yield service
    finally:
        await service.close()


@pytest.mark.parametrize('bad', [
    {}, {'groups': []}, {'groups': 'staff'}, {'groups': ['']}, {'groups': ['staff'], 'max_bytes': False},
    {'groups': ['staff'], 'max_bytes': MAX_FILE + 1}, {'groups': None},
    {'groups': ['staff'], 'quota_bytes': -1}, {'groups': ['staff'], 'enabled': True},
])
def test_invalid_upload_policy(project, bad):
    with pytest.raises(ProjectError):
        project(bad)


def test_custom_admin_limits(project):
    service = project({'max_bytes': len(PDF), 'quota_bytes': len(PDF)})
    assert service.session(app()).library().upload_limit == len(PDF)
    assert not service.session(app('bob', admin=False, groups=['staff'])).uploads_enabled


@pytest.mark.parametrize('name', ['Invoice #12.pdf', 'Q&A?.pdf', 'Profit & loss.pdf', '10%.pdf', '[draft].PDF'])
def test_punctuation_in_pdf_names(project, name):
    queue = project().session(app())._store.upload_queue()
    receipt, = queue.submit(uuid4().hex, [(name, PDF)])
    assert receipt.job and receipt.title.endswith('.pdf')
    assert not set('#?&%[]').intersection(receipt.title)


async def test_uploads_off_and_group_gate(project, parser):
    for policy in (False, {'groups': ['finance']}):
        service = project(policy)
        await service.start()
        try:
            session = service.session(app())
            assert not session.uploads_enabled and not session.library().upload_limit
            with pytest.raises(DocumentError):
                await session.upload(uuid4().hex, FILES)
        finally:
            await service.close()


async def test_group_upload_does_not_grant_admin_and_rechecks_at_publication(project, parser, monkeypatch):
    service = project({'groups': ['finance']})
    actor = app('bob', admin=False, groups=['finance'])
    session = service.session(actor)
    assert session.uploads_enabled
    with pytest.raises(DocumentError):
        session.create_collection()
    read_page = PodmanLauncher.read_page

    async def revoke(*args):
        actor.identity = app('bob', admin=False).identity
        return await read_page(*args)

    monkeypatch.setattr(PodmanLauncher, 'read_page', revoke)
    await service.start()
    try:
        with pytest.raises(DocumentError):
            await session.upload(uuid4().hex, FILES, new_assistant=True)
        await session.upload(uuid4().hex, FILES)
        await service._uploads['bob']
        assert not service.session(actor).list()
        with pytest.raises(DocumentError):
            await session.upload(uuid4().hex, FILES)
    finally:
        await service.close()


async def test_folder_sync_is_outside_upload_quota_and_owner_removal(project, parser, tmp_path):
    service = project({'groups': ['staff'], 'quota_bytes': len(PDF)})
    for name in ('one.pdf', 'two.pdf'):
        (tmp_path / 'reports' / name).write_bytes(PDF)
    await service.start()
    try:
        admin = service.session(app(groups=['staff']))
        folder = admin.add_folder(Folder('reports'))
        admin.sync(folder)
        await service._tasks[folder]
        first, second = admin.list()
        assert (await admin.upload(uuid4().hex, FILES))[0].job
        await service._uploads['alice']
        owner = service.session(app(admin=False, groups=['staff']))
        with pytest.raises(DocumentError):
            owner.delete(first.document_id)
        admin.delete(second.document_id)
        assert not owner.trash()
        with pytest.raises(DocumentError):
            owner.purge(second.document_id)
        with pytest.raises(DocumentError):
            owner.sync(folder)
    finally:
        await service.close()


async def test_group_upload_only_reserves_the_owners_quota(project, parser):
    service = project({'groups': ['finance'], 'quota_bytes': len(PDF)})
    bob = service.session(app('bob', admin=False, groups=['finance']))
    await service.start()
    try:
        await bob.upload(uuid4().hex, FILES)
        await service._uploads['bob']
        assert bob.library().counts == {'Ready': 1}
        assert not service.session(app()).list()
        assert (await bob.upload(uuid4().hex, FILES))[0].error == 'quota'
        item, = bob.library().files
        assert bob.library(selected=item.key).sharing is None
        with pytest.raises(DocumentError):
            bob.set_policy(item.collection, Policy(assistant=True))
        with pytest.raises(DocumentError):
            bob.add_folder(Folder('reports'))
        bob.delete(item.key, version=item.version)
        assert bob.trash()[0].document_id == item.key
        with pytest.raises(DocumentError):
            bob.restore(item.key)
        assert (await bob.upload(uuid4().hex, FILES))[0].error == 'quota'
        bob.purge(item.key, version=item.version)
        assert not bob.trash()
        assert (await bob.upload(uuid4().hex, FILES))[0].job
        await service._uploads['bob']
    finally:
        await service.close()


async def test_group_upload_does_not_grant_removal_of_shared_files(project, parser):
    service = project({'groups': ['staff']})
    await service.start()
    try:
        alice = service.session(app(groups=['staff']))
        bob = service.session(app('bob', admin=False, groups=['staff']))
        await alice.upload(uuid4().hex, FILES)
        await service._uploads['alice']
        item, = alice.library().files
        alice.set_policy(item.collection, Policy(readers=frozenset({'bob'})))
        assert bob.list()
        with pytest.raises(DocumentError):
            bob.delete(item.key)
        alice.delete(item.key)
        assert not bob.trash()
        with pytest.raises(DocumentError):
            bob.purge(item.key)
        assert alice.trash()
    finally:
        await service.close()


@pytest.mark.parametrize('field', ['trusted', 'profile'])
async def test_upload_requires_current_sandbox_profile(project, parser, field):
    queue = project().session(app())._store.upload_queue()
    receipt, = queue.submit(uuid4().hex, FILES)
    with queue.store.transaction(write=True) as db:
        db.execute(f'UPDATE jobs SET {field}=?', (1 if field == 'trusted' else 'old-profile',))
    assert await queue.process()
    assert queue.progress(receipt.job).error == 'containment_required'
    assert not queue.store.list()


async def test_duplicate_names_retry_and_two_users(service):
    owner = service.session(app())
    other = service.session(app('bob'))
    request = uuid4().hex
    files = FILES * 2
    async with service._slots, service._slots:
        receipts = await owner.upload(request, files)
        assert owner.library().counts == {'Queued': 2}
        assert len({r.job for r in receipts}) == 2
        assert not owner.list() and not other.library().files
        assert receipts == await owner.upload(request, files)
        assert (await owner.upload(request, [('Report.pdf', NEW)]))[0].error == 'unavailable'
        assert other.library(upload_ids=[r.job for r in receipts]).upload_progress == {}
    await service._uploads['alice']
    snapshot = owner.library()
    assert snapshot.counts == {'Ready': 2}
    assert len({f.key for f in snapshot.files}) == 2
    destination, = snapshot.destinations.values()
    assert not destination.shared and not destination.assistant
    assert not other.list()
    assert receipts == await owner.upload(request, files)
    assert len(owner.list()) == 2
    assert (await other.upload(request, FILES, destination))[0].error == 'unavailable'
    assert (await other.upload(request, FILES))[0].job != receipts[0].job
    await service._uploads['bob']
    assert len(other.list()) == 1 and len(owner.list()) == 2


async def test_chat_receipt_identifies_one_publication_not_a_name_or_replacement(service, monkeypatch):
    trail = Mock()
    monkeypatch.setattr('lumen.flowdash.audit.trail_for', lambda _: trail)
    owner = service.session(app())
    request = uuid4().hex
    failed, = await owner.upload(uuid4().hex, [('Bad.pdf', b'bad')], new_assistant=True)
    assert failed.error and not owner.library().destinations
    first, = await owner.upload(request, FILES, new_assistant=True)
    await service._uploads['alice']
    snapshot = owner.library(upload_ids=[first.job])
    item = snapshot.uploaded[first.job]
    destination = snapshot.destinations[item.collection]
    assert destination.assistant and not destination.shared
    assert await owner.upload(request, FILES, new_assistant=True) == [first]
    second, = await owner.upload(uuid4().hex, FILES, destination)
    await service._uploads['alice']
    assert [(event.kwargs['action'], event.kwargs['resource_id']) for event in trail.record.call_args_list] == [
        ('create', item.collection), ('policy', item.collection),
    ]
    jobs = [first.job, second.job]
    same_name = owner.library(upload_ids=jobs).uploaded[second.job]
    assert same_name.key != item.key and same_name.title == item.title
    await owner.upload(uuid4().hex, [(item.title, NEW)], destination, replace=(item.key, item.version))
    await service._uploads['alice']
    assert owner.library(upload_ids=jobs).uploaded == {second.job: same_name}
    owner.set_policy(item.collection, Policy())
    assert not owner.library(upload_ids=jobs).uploaded


async def test_mixed_batch_rejects_bad_items_and_redacts_errors(service, caplog):
    owner = service.session(app())
    files = [
        ('../../secret-dir\\<bad>\u202e report\x00.PDF', PDF), ('fake.pdf', b'not PDF'),
        ('real.pdf.exe', PDF), ('huge.pdf', PDF + b'x' * MAX_FILE), ('Locked.pdf', LOCKED),
        ('https://me:password@host/secret.pdf?token=private', PDF), ('crash.pdf', b'%PDF-sensitive input'),
        ('pdf', PDF),
    ]
    results = await owner.upload(uuid4().hex, files)
    assert [r.error for r in results] == ['', 'format', 'format', 'limit', '', 'format', '', 'format']
    assert results[0].title == 'bad report.pdf'
    await service._uploads['alice']
    snapshot = owner.library(upload_ids=[r.job for r in results if r.job])
    assert snapshot.counts == {'Ready': 1}
    assert snapshot.upload_progress[results[4].job] == 'encrypted'
    assert snapshot.upload_progress[results[6].job] == 'failed'
    assert results[5].title == 'Document'
    with owner._store.transaction() as db:
        jobs = [tuple(row) for row in db.execute('SELECT title, error FROM jobs')]
    assert jobs == [('bad report.pdf', None), ('Locked.pdf', 'encrypted'), ('crash.pdf', 'failed')]
    for secret in ('secret-dir', '<bad>', 'password', 'token=private', 'sensitive parser text', 'sensitive input'):
        assert secret not in caplog.text + repr(jobs)
    with pytest.raises(DocumentError):
        await owner.upload(uuid4().hex, FILES * (MAX_FILES + 1))


def test_service_enforces_aggregate_byte_cap(project):
    owner = project().session(app())
    queue = owner._store.upload_queue()
    full = PDF.ljust(MAX_FILE)
    files = [('full.pdf', full)] * (MAX_BATCH // MAX_FILE) + FILES
    *accepted, rejected = queue.submit(uuid4().hex, files)
    assert all(r.job for r in accepted) and rejected.error == 'limit'
    assert len(owner.library().files) == len(accepted)


async def test_replace_is_explicit_atomic_and_retryable(service):
    owner = service.session(app())
    key = owner.create_collection()
    folder = owner.add_folder(Folder('reports'))
    delegated = owner.create_collection(delegated=True)
    targets = owner.library().destinations
    assert folder not in targets and delegated not in targets
    target = targets[key]
    await owner.upload(uuid4().hex, FILES, target)
    await service._uploads['alice']
    first, = owner.library().files
    replace = first.key, first.version
    await owner.upload(uuid4().hex, [('bad.pdf', b'%PDF-broken')], target, replace=replace)
    await service._uploads['alice']
    snapshot = owner.library(selected=first.key)
    assert snapshot.selected.status == 'Failed' and snapshot.page.text == 'Original'
    assert snapshot.selected.version == first.version and snapshot.selected.title == 'Report.pdf'
    request = uuid4().hex
    files = [('Update.pdf', NEW)]
    result = await owner.upload(request, files, target, replace=replace)
    await service._uploads['alice']
    assert result == await owner.upload(request, files, target, replace=replace)
    assert (await owner.upload(uuid4().hex, FILES, target, replace=replace))[0].error
    snapshot = owner.library(selected=first.key)
    assert snapshot.selected.version != first.version and snapshot.page.text == 'Updated'
    assert len(owner.list()) == 1
    owner.set_policy(key, Policy(assistant=True))
    assert (await owner.upload(uuid4().hex, FILES, target))[0].error


def test_per_user_quota_serializes_concurrent_requests(project):
    service = project({'groups': ['staff'], 'quota_bytes': len(PDF), 'max_bytes': len(PDF)})
    queue = service.session(app(groups=['staff']))._store.upload_queue()
    barrier = threading.Barrier(2)

    def submit(_):
        barrier.wait(timeout=10)
        return queue.submit(uuid4().hex, FILES)[0].error

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(submit, range(2))) == ['', 'quota']
    bob = service.session(app('bob', admin=False, groups=['staff']))._store.upload_queue()
    assert bob.submit(uuid4().hex, FILES)[0].job
    assert bob.submit(uuid4().hex, [('x.pdf', PDF + b' ')])[0].error == 'limit'


@pytest.mark.parametrize('running', [False, True])
def test_library_refresh_resumes_only_due_uploads(project, running, monkeypatch):
    service = project()
    session = service.session(app())
    queue = session._store.upload_queue()
    queue.submit(uuid4().hex, FILES)
    if running:
        assert queue.claim('upload')
    column = 'expires' if running else 'ready'
    loop = Mock()
    monkeypatch.setattr(service, '_loop', loop)
    with queue.store.transaction(write=True) as db:
        db.execute(f'UPDATE jobs SET {column}=?', (queue.clock() + 60,))
    assert session.library().uploads_pending
    loop.call_soon_threadsafe.assert_not_called()
    with queue.store.transaction(write=True) as db:
        db.execute(f'UPDATE jobs SET {column}=0')
    assert session.library().uploads_pending
    loop.call_soon_threadsafe.assert_called_once()


async def test_resume_after_lost_connection_and_restart(project, parser):
    first = project()
    session = first.session(app())
    request = uuid4().hex
    queue = session._store.upload_queue()
    receipts = queue.submit(request, FILES)
    session.close()
    await first.close()
    service = project()
    await service.start()
    try:
        fresh = service.session(app())
        assert fresh.library().counts == {'Queued': 1}
        await asyncio.sleep(0)  # let the library callback schedule the worker
        await service._uploads['alice']
        assert receipts == await fresh.upload(request, FILES)
        assert fresh.library().counts == {'Ready': 1}
    finally:
        await service.close()
