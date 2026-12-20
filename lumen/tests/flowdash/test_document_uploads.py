"""Private uploads through the hosted document store, with a local test parser."""

import asyncio
import os
import threading

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
import yaml

pytest.importorskip('duckdb')
pytest.importorskip('panel_flowdash')

from lumen.documents import DocumentError
from lumen.documents.connectors.upload import MAX_BATCH, MAX_FILE, MAX_FILES
from lumen.documents.isolation import PodmanLauncher
from lumen.documents.models import Version
from lumen.documents.policy import Policy
from lumen.flowdash.documents import Folder, ProjectDocuments
from lumen.flowdash.project import ProjectError, load_project
from lumen.tests.documents.test_index import page
from lumen.tests.documents.test_pdf import line, make_pdf
from lumen.tests.flowdash.test_documents import app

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
    {'groups': ['staff'], 'quota_bytes': -1}, {'groups': ['staff'], 'enabled': True},
])
def test_invalid_upload_policy(project, bad):
    with pytest.raises(ProjectError):
        project(bad)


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
        await session.upload(uuid4().hex, FILES)
        await service._uploads['bob']
        assert not service.session(actor).list()
        with pytest.raises(DocumentError):
            await session.upload(uuid4().hex, FILES)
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
        assert len(bob.library().destinations) == 1
    finally:
        await service.close()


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
    assert owner.library().counts == {'Failed': 2, 'Ready': 1}
    with owner._store.transaction() as db:
        jobs = [tuple(row) for row in db.execute('SELECT title, error FROM jobs')]
    assert jobs == [('bad report.pdf', None), ('Locked.pdf', 'encrypted'), ('crash.pdf', 'failed')]
    for secret in ('secret-dir', '<bad>', 'password', 'token=private', 'sensitive parser text', 'sensitive input'):
        assert secret not in caplog.text + repr(jobs)
    with pytest.raises(DocumentError):
        await owner.upload(uuid4().hex, FILES * (MAX_FILES + 1))


def test_service_enforces_aggregate_byte_cap(project):
    owner = project().session(app())
    queue = owner._upload_queue()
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
    queue = service.session(app(groups=['staff']))._upload_queue()
    barrier = threading.Barrier(2)

    def submit(_):
        barrier.wait(timeout=10)
        return queue.submit(uuid4().hex, FILES)[0].error

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(submit, range(2))) == ['', 'quota']
    bob = service.session(app('bob', admin=False, groups=['staff']))._upload_queue()
    assert bob.submit(uuid4().hex, FILES)[0].job
    assert bob.submit(uuid4().hex, [('x.pdf', PDF + b' ')])[0].error == 'limit'


async def test_resume_after_lost_connection_and_restart(project, parser):
    first = project()
    session = first.session(app())
    request = uuid4().hex
    queue = session._upload_queue()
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
