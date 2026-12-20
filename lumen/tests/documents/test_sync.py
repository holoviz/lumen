import asyncio
import os

from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from lumen.documents import (
    DocumentError, DocumentLibrary, library, worker,
)
from lumen.documents.connectors.base import Listing, RemoteItem
from lumen.documents.connectors.local import LocalConnector
from lumen.documents.jobs import JobQueue, TransientError
from lumen.documents.models import Version
from lumen.documents.policy import Access, Policy
from lumen.documents.store import SQLiteStore
from lumen.documents.strategy import ReadPolicy
from lumen.documents.sync import SyncJob
from lumen.tests.documents.test_index import page

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')


@pytest.fixture
def queue(tmp_path):
    store = SQLiteStore(tmp_path / 'state', 'project', lambda *_: Access('Ada', write=True))
    with store.transaction() as db:
        if not db.execute("SELECT 1 FROM pragma_module_list WHERE name='fts5'").fetchone():
            pytest.skip('SQLite lacks FTS5')
    return JobQueue(store)


@pytest.fixture
def folder():
    return Folder()


@pytest.fixture
def job(queue, folder, monkeypatch):
    def read(data, doc, version, extraction, number):
        if data == b'broken':
            raise DocumentError('corrupt', 'parser detail')
        source = page(Version(doc, version, extraction, 'test'), data.decode())
        return replace(source, status='needs_ocr') if not data.strip() else source

    monkeypatch.setattr(library, '_profile', lambda: 'test')
    monkeypatch.setattr(worker, '_parse', AsyncMock(return_value=b'{"pages":1}'))
    monkeypatch.setattr(worker, 'read_page', AsyncMock(side_effect=read))
    return SyncJob(queue, queue.store.create_collection(Policy(assistant=True)), folder, trusted=True, page_size=2)


async def test_incremental_rename_digest_and_corrupt_replacement(job, folder):
    folder.put('a', b'glacier')
    assert (await job.run()).ready == 1
    hit, = job.index.search('glacier').hits
    folder.items['a'] = replace(folder.items['a'], label='path/renamed\n.pdf')
    assert (await job.run()).unchanged == 1
    assert folder.downloads == ['a']
    assert job.store.list()[0].title == 'renamed.pdf'
    folder.put('a', b'glacier', 'metadata only')
    await job.run()
    assert worker.read_page.await_count == 1
    folder.put('a', b'broken', 'corrupt')
    result = await job.run()
    assert result.failed == 1 and result.partial
    assert job.index.search('glacier').hits == (hit,)
    folder.put('a', b'ocean', 'repaired')
    assert (await job.run()).ready == 1
    new, = job.index.search('ocean').hits
    assert new.document_id == hit.document_id and new.version != hit.version
    assert not job.index.search('glacier').hits
    folder.items.clear()
    assert (await job.run()).state == 'complete'
    assert not job.store.list()
    assert not job.index.search('ocean').hits


@pytest.mark.parametrize('fault', ['truncated', 'duplicate', 'lost', 'corrupt'])
async def test_incomplete_scans_never_infer_removal(job, folder, fault):
    folder.put('a', b'keep')
    await job.run()
    folder.items.clear()
    if fault == 'corrupt':
        folder.put('b', b'broken')
    elif fault == 'lost':
        folder.list_page = AsyncMock(side_effect=OSError('mount lost'))
    else:
        folder.list_page = AsyncMock(return_value=Listing((), 'cursor' if fault == 'duplicate' else None))
    result = await job.run()
    assert result.state == 'failed' and result.partial
    assert job.index.search('keep').hits


@pytest.mark.parametrize('where', ['listing', 'stat', 'stream'])
async def test_denial_blocks_cached_and_indexed_reads_until_reauthorized(job, folder, where):
    folder.put('a', b'private')
    await job.run()
    doc, = job.store.list()
    listing = folder.list_page
    with DocumentLibrary(job.store) as reader:
        await reader.read(doc.document_id)
        if where == 'listing':
            folder.list_page = AsyncMock(side_effect=PermissionError('403'))
        elif where == 'stat':
            folder.denied.add('a')
        else:
            folder.put('a', b'revised', 'v2')
            folder.failures['a'] = PermissionError('403')
        assert (await job.run()).partial
        assert not job.store.list() and not job.index.search('private').hits
        with pytest.raises(DocumentError):
            await reader.read(doc.document_id)
        folder.list_page = listing
        folder.denied.clear()
        assert (await job.run()).ready == 1
        assert (await reader.read(doc.document_id)).text == folder.files['a'].decode()


@pytest.mark.parametrize('change', ['short', 'long', 'validator'])
async def test_conditional_download_and_retry(job, folder, change):
    folder.put('a', b'water')
    if change == 'validator':
        folder.stat = AsyncMock(side_effect=[folder.items['a'], replace(folder.items['a'], validator='v2')])
    else:
        folder.files['a'] = b'ice' if change == 'short' else b'overflow'
    assert (await job.run()).failed == 1
    assert not job.store.list()
    if change == 'validator':
        del folder.stat
    folder.put('a', b'water', 'v2')
    assert (await job.run()).ready == 1
    assert job.index.search('water').hits


async def test_transient_retry_respects_provider_delay_across_restart(job, folder, queue):
    now = 100
    queue.clock = lambda: now
    folder.put('a', b'water')
    folder.failures['a'] = TransientError(60)
    progress = await job.run()
    assert progress.state == 'retrying' and progress.retry_at == 160
    restarted = SyncJob(queue, job.collection, folder, trusted=True)
    now += 59
    assert await restarted.run() is None
    now += 1
    assert (await restarted.run()).ready == 1
    assert folder.cursors == [None]


async def test_cancel_during_discovery_resumes_only_after_durable_page(job, folder, queue):
    for key in ('one', 'two', 'three'):
        folder.put(key, key.encode())
    listing = folder.list_page

    async def interrupt(cursor, limit):
        if cursor:
            raise asyncio.CancelledError
        return await listing(cursor, limit)

    folder.list_page = interrupt
    with pytest.raises(asyncio.CancelledError):
        await job.run()
    assert job.progress().queued == 2 and not folder.downloads
    folder.list_page = listing
    restarted = SyncJob(queue, job.collection, folder, trusted=True)
    assert (await restarted.run()).ready == 3
    assert folder.cursors == [None, '2']


async def test_untrusted_requires_launcher_and_cannot_fall_back_to_local_parser(job, folder, queue):
    with pytest.raises(DocumentError, match='contained'):
        SyncJob(queue, job.collection, folder)
    folder.put('a', b'private')
    launcher = AsyncMock(profile='podman-v1:example', limits=worker.Limits())
    launcher.validate.side_effect = DocumentError('corrupt', 'bad input')
    hosted = SyncJob(queue, job.collection, folder, launcher=launcher)
    assert (await hosted.run()).failed == 1
    launcher.check.assert_awaited_once()
    launcher.validate.assert_awaited_once_with(b'private')
    worker.read_page.assert_not_awaited()


@pytest.mark.parametrize(('count', 'limits'), [(3, {'confirm_files': 2}), (5, {'confirm_bytes': 3})])
async def test_cap_pauses_before_download_and_confirmation_resumes(job, folder, count, limits):
    job.policy = ReadPolicy(**limits)
    for i in range(count):
        folder.put(str(i), b'x')
    progress = await job.run()
    assert progress.state == 'paused' and not folder.downloads
    assert progress.queued == progress.discovered == min(4, count)
    assert await job.run(interval=10) is None
    assert (await job.run(confirm=True)).ready == count
    assert folder.cursors.count(None) == 1


async def test_exact_cap_and_local_parser_permission_failure(job, folder):
    job.policy = ReadPolicy(confirm_files=1, confirm_bytes=5)
    folder.put('a', b'water')
    assert (await job.run()).ready == 1
    worker.read_page.side_effect = PermissionError('cannot start parser')
    folder.put('a', b'ice', 'v2')
    assert (await job.run()).failed == 1
    assert job.index.search('water').hits


async def test_partial_visibility_boost_cancel_and_restart(job, folder, queue):
    for key in ('one', 'two', 'three', 'four'):
        folder.put(key, key.encode())
    folder.block = 'two'
    running = asyncio.create_task(job.run())
    await folder.started.wait()
    assert job.index.search('one').hits and not job.index.search('two').hits
    assert job.index.search('two').status == 'partial'
    assert job.index.search('two', ()).status == 'not_found'
    before = job.index.search('one').hits
    assert job.progress().queued == 3 and job.progress().partial
    job.boost('four')
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    folder.resume.set()
    restarted = SyncJob(queue, job.collection, folder, trusted=True)
    progress = await restarted.run()
    assert progress.ready == 4 and not progress.partial
    assert folder.downloads == ['one', 'two', 'four', 'two', 'three']
    assert job.index.search('one').hits == before
    assert folder.cursors == [None, '2']


async def test_scheduler_lease_expiry_and_stale_writer(job, folder, queue):
    now = 100
    queue.clock = lambda: now
    folder.put('a', b'old')
    folder.block = 'a'
    first = asyncio.create_task(job.run(interval=100))
    await folder.started.wait()
    other = SyncJob(queue, job.collection, folder, trusted=True)
    assert await other.run(interval=100) is None
    now += 31
    folder.block = None
    assert (await other.run(interval=100)).ready == 1
    folder.resume.set()
    with pytest.raises(DocumentError, match='leased'):
        await first
    assert await job.run(interval=100) is None
    now += 100
    assert (await job.run(interval=100)).unchanged == 1
    assert worker.read_page.await_count == 1


@pytest.mark.parametrize('action', ['cancel', 'revoke'])
async def test_task_control_fences_inflight_work(job, folder, action):
    folder.put('a', b'water')
    folder.block = 'a'
    running = asyncio.create_task(job.run())
    await folder.started.wait()
    if action == 'cancel':
        job.cancel()
    else:
        job.store.set_policy(job.collection, Policy())
    folder.resume.set()
    with pytest.raises(DocumentError):
        await running
    assert not job.store.list()


async def test_scan_needs_ocr_counts_as_partial(job, folder):
    folder.put('a', b' ')
    result = await job.run()
    assert result.ready == 1 and result.partial
    assert (await job.run()).partial


async def test_mounted_folder_with_real_pdf_and_replaced_mount(tmp_path, queue):
    pytest.importorskip('pypdfium2')
    pytest.importorskip('pypdf')
    from lumen.tests.documents.test_pdf import line, make_pdf

    root = tmp_path / 'reports'
    root.mkdir()
    path = root / 'first.pdf'
    path.write_bytes(make_pdf(line('glacier'), line('ocean')))
    (root / 'link.pdf').symlink_to(path)
    (root / 'other.txt').touch()
    collection = queue.store.create_collection(Policy(assistant=True))
    connector = LocalConnector(root)
    job = SyncJob(queue, collection, connector, trusted=True, page_size=1)
    assert (await job.run()).discovered == 1
    before, = job.index.search('ocean').hits
    assert before.page == 2
    path.rename(root / 'second.pdf')
    await job.run()
    assert job.index.search('ocean').hits == (before,)
    assert queue.store.list()[0].title == 'second.pdf'
    (root / 'second.pdf').write_bytes(b'broken')
    assert (await job.run()).failed == 1
    assert job.index.search('ocean').hits == (before,)
    root.rename(tmp_path / 'offline')
    root.mkdir()
    assert (await job.run()).partial
    assert job.index.search('ocean').hits == (before,)
    with pytest.raises(DocumentError):
        SyncJob(queue, collection, LocalConnector(root), trusted=True)


async def test_local_checkpoint_and_conditional_confined_read(tmp_path):
    for name in ('one', 'two', 'three'):
        (tmp_path / f'{name}.pdf').write_bytes(b'data')
    connector = LocalConnector(tmp_path)
    first = await connector.list_page(None, 2)
    connector.close()
    resumed = LocalConnector(tmp_path)
    last = await resumed.list_page(first.cursor, 2)
    assert last.complete and len(last.items) == 1
    item, = last.items
    (tmp_path / item.label).write_bytes(b'new data')
    with pytest.raises(DocumentError, match='changed'):
        await anext(resumed.stream(item, 10))
    with pytest.raises(DocumentError, match='limit'):
        await anext(resumed.stream(item, 1))
    with pytest.raises(DocumentError, match='Invalid'):
        await resumed.stat(replace(item, locator=b'../outside.pdf'.hex()))


class Folder:
    source_id = 'mount'

    def __init__(self):
        self.files = {}
        self.items = {}
        self.downloads = []
        self.cursors = []
        self.denied = set()
        self.failures = {}
        self.block = None
        self.started = asyncio.Event()
        self.resume = asyncio.Event()

    def put(self, key, data, validator='v1'):
        self.files[key] = data
        self.items[key] = RemoteItem(key, f'{key}.pdf', len(data), 'application/pdf', validator)

    async def list_page(self, cursor, limit):
        self.cursors.append(cursor)
        start = int(cursor or 0)
        batch = tuple(self.items.values())[start:start + limit]
        if start + limit < len(self.items):
            return Listing(batch, str(start + limit))
        return Listing(batch, complete=True)

    async def stat(self, item):
        if item.external_id in self.denied:
            raise PermissionError('provider detail')
        return self.items[item.external_id]

    async def stream(self, item, max_bytes):
        key = item.external_id
        self.downloads.append(key)
        if key == self.block:
            self.started.set()
            await self.resume.wait()
        if key in self.failures:
            raise self.failures.pop(key)
        data = self.files[key]
        yield data[:1]
        yield data[1:]
