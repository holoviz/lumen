import asyncio
import os

from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from lumen.documents import (
    DocumentError, DocumentLibrary, library, worker,
)
from lumen.documents.connectors.base import (
    ConnectionDenied, Listing, RemoteItem,
)
from lumen.documents.connectors.local import LocalConnector
from lumen.documents.index import PassageIndex
from lumen.documents.jobs import HOSTED_PROFILE, TransientError
from lumen.documents.models import Version
from lumen.documents.policy import Access, Policy
from lumen.documents.strategy import ReadPolicy
from lumen.documents.sync import SyncJob
from lumen.tests.documents._helpers import Folder, page

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')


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

    async def read_pages(data, doc, version, extraction, numbers=None):
        return [read(data, doc, version, extraction, n) for n in (numbers or [1])]

    monkeypatch.setattr(library, '_profile', lambda: 'test')
    monkeypatch.setattr(worker, '_parse', AsyncMock(return_value=b'{"pages":1}'))
    monkeypatch.setattr(worker, 'read_page', AsyncMock(side_effect=read))
    monkeypatch.setattr(worker, 'read_pages', AsyncMock(side_effect=read_pages))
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
    progress = await job.run()
    assert progress.unchanged == 1 and progress.ready == 0
    assert worker.read_pages.await_count == 1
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


async def test_connection_denial_during_download_suspends_whole_collection(job, folder):
    folder.put('a', b'first')
    folder.put('b', b'second')
    assert (await job.run()).ready == 2
    folder.put('b', b'revised', 'v2')
    folder.failures['b'] = ConnectionDenied()
    assert (await job.run()).state == 'failed'
    assert not job.store.list()
    assert not job.index.search('first').hits
    assert (await job.run()).ready == 2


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
        assert not job.store.list() and job.index.search('private').status == 'partial'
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


@pytest.mark.parametrize('stage', ['discovering', 'indexing'])
async def test_resume_overrides_a_pending_retry(job, folder, queue, stage):
    queue.clock = lambda: 100
    folder.put('a', b'water')
    if stage == 'discovering':
        folder.list_page = AsyncMock(side_effect=TransientError(300))
    else:
        folder.failures['a'] = TransientError(300)
    assert (await job.run()).state == 'retrying'
    if stage == 'discovering':
        del folder.list_page
    job.pause()
    assert job.progress().state == f'held_{stage}'
    assert job.progress().retry_at is None and await job.run() is None
    job.resume()
    assert (await job.run()).ready == 1


@pytest.mark.parametrize('reason', ['partial', 'revision'])
async def test_retry_requires_a_complete_listing_and_current_policy(job, folder, reason):
    folder.put('a', b'broken')
    if reason == 'partial':
        folder.list_page = AsyncMock(side_effect=[Listing(tuple(folder.items.values()), 'next'), OSError()])
    assert (await job.run()).state == 'failed'
    if reason == 'revision':
        job.store.set_policy(job.collection, Policy())
    with pytest.raises(DocumentError):
        job.retry_failed()
    assert job.progress().state == 'failed'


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
    assert job.index.search('x').status == 'partial'
    assert progress.queued == progress.discovered == min(4, count)
    assert await job.run(interval=10) is None
    assert (await job.run(confirm=True)).ready == count
    assert folder.cursors.count(None) == 1


async def test_exact_cap_and_local_parser_permission_failure(job, folder):
    job.policy = ReadPolicy(confirm_files=1, confirm_bytes=5)
    folder.put('a', b'water')
    assert (await job.run()).ready == 1
    worker.read_pages.side_effect = PermissionError('cannot start parser')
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
    assert worker.read_pages.await_count == 1


@pytest.mark.parametrize('action', ['cancel', 'revoke'])
async def test_task_control_fences_inflight_work(job, folder, action):
    folder.put('a', b'water')
    folder.block = 'a'
    running = asyncio.create_task(job.run())
    await folder.started.wait()
    if action == 'cancel':
        job.cancel()
        assert await job.run() is None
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


async def test_mounted_folder_with_real_pdf_and_replaced_mount(tmp_path, queue, monkeypatch):
    pytest.importorskip('pypdfium2')
    pytest.importorskip('pypdf')
    from lumen.tests.documents.pdfs import line, make_pdf

    root = tmp_path / 'reports'
    root.mkdir()
    path = root / 'first.pdf'
    path.write_bytes(make_pdf(line('glacier'), line('ocean')))
    (root / 'link.pdf').symlink_to(path)
    (root / 'other.bin').touch()
    collection = queue.store.create_collection(Policy(assistant=True))
    connector = LocalConnector(root)
    job = SyncJob(queue, collection, connector, trusted=True, page_size=1)
    batch = AsyncMock(wraps=worker.read_pages)
    monkeypatch.setattr(worker, 'read_pages', batch)
    assert (await job.run()).discovered == 1
    assert batch.await_count == 1 and batch.await_args.args[-1] is None
    before, = job.index.search('ocean').hits
    assert before.page == 2
    path.rename(root / 'second.pdf')
    assert (await job.run()).unchanged == 1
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
    for locator in (b'../outside.pdf'.hex(), 'not-hex', b'a\x00.pdf'.hex()):
        with pytest.raises(DocumentError, match='Invalid'):
            await resumed.stat(replace(item, locator=locator))


async def test_empty_sync_coverage_is_scoped_to_authorized_collections(job, folder):
    other = PassageIndex(job.store.with_access(lambda *_: Access('Bob')))
    listing = folder.list_page

    def check_coverage():
        assert job.index.search('snow').status == 'partial'
        assert job.index.search('snow', ()).status == 'not_found'
        assert other.search('snow').status == 'not_found'

    async def discover(cursor, limit):
        check_coverage()
        return await listing(cursor, limit)

    folder.list_page = discover
    folder.put('a', b'snow')
    folder.block = 'a'
    running = asyncio.create_task(job.run())
    try:
        await asyncio.wait_for(folder.started.wait(), 5)
        check_coverage()
    finally:
        folder.resume.set()
        await running
    assert job.index.search('snow').status == 'ok'
    assert other.search('snow').status == 'not_found'


async def test_cancel_reaps_parser_before_releasing_lease(tmp_path, queue, folder, monkeypatch):
    helper = tmp_path / 'blocking.py'
    helper.write_text('import time; time.sleep(10)')
    monkeypatch.setattr(library, '_profile', lambda: 'test')
    monkeypatch.setattr(worker, '_HELPER', helper)
    folder.put('a', b'water')
    job = SyncJob(queue, queue.store.create_collection(), folder, trusted=True)
    loop = asyncio.get_running_loop()
    spawned = loop.create_future()
    create = asyncio.create_subprocess_exec

    async def record(*args, **kwargs):
        process = await create(*args, **kwargs)
        if str(helper) in args:
            loop.call_soon_threadsafe(spawned.set_result, process)
        return process

    monkeypatch.setattr(asyncio, 'create_subprocess_exec', record)
    released = []
    release = job._release

    def record_release(token):
        released.append(process.returncode)
        release(token)

    monkeypatch.setattr(job, '_release', record_release)
    task = asyncio.create_task(job.run())
    process = await asyncio.wait_for(spawned, 5)
    task.cancel()
    loop.call_soon(task.cancel)
    with pytest.raises(asyncio.CancelledError):
        await task
    assert released == [process.returncode] and process.returncode is not None
    assert job.progress().queued == 1


async def test_hosted_sync_and_failed_probe_preserve_publications(job, folder, queue):
    folder.put('a', b'water')
    launcher = AsyncMock(profile=HOSTED_PROFILE + 'example', limits=worker.Limits())
    launcher.read_page.side_effect = worker.read_page.side_effect
    hosted = SyncJob(queue, job.collection, folder, launcher=launcher)
    progress = await hosted.run()
    assert progress.ready == 1 and hosted.index.search('water').hits
    launcher.read_page.assert_awaited_once()
    worker.read_page.assert_not_awaited()
    doc, = job.store.list()
    with DocumentLibrary(job.store) as local, pytest.raises(DocumentError, match='sandbox'):
        await local.read(doc.document_id)
    launcher.check.side_effect = DocumentError('containment_required', 'offline')
    with pytest.raises(DocumentError, match='offline'):
        await hosted.run()
    assert hosted.progress() == progress


async def test_reject_invalid_settings(job, queue, folder):
    with pytest.raises(ValueError):
        await job.run(interval=True)
    for profile in ('test', None):
        with pytest.raises(DocumentError, match='contained'):
            SyncJob(queue, job.collection, folder, launcher=AsyncMock(profile=profile, limits=worker.Limits()))
    for source in ('  ', 1):
        folder.source_id = source
        with pytest.raises(ValueError):
            SyncJob(queue, job.collection, folder, trusted=True)


@pytest.mark.parametrize(('original', 'current', 'replaced'), [
    (dict(content_hash='a'), dict(content_hash='a', changed_at=2), False),
    (dict(content_hash='a'), dict(content_hash='b'), True),
    (dict(content_hash='a'), dict(changed_at=2), False),
    (dict(changed_at=1), dict(changed_at=1), False),
    (dict(changed_at=1), dict(changed_at=2), True),
    ({}, {}, False),
])
async def test_sync_compares_provider_content_not_validators(job, folder, original, current, replaced):
    folder.put('a', b'original')
    folder.items['a'] = replace(folder.items['a'], **original)
    assert (await job.run()).ready == 1
    old, = job.store.list()
    job.store.delete(old.document_id)
    folder.put('a', b'modified' if replaced else b'original', 'v2')
    folder.items['a'] = replace(folder.items['a'], **current)
    progress = await job.run()
    assert progress.state == 'complete'
    if replaced:
        assert progress.ready == 1
        new, = job.store.list()
        assert new.document_id != old.document_id
    else:
        assert progress.discovered == 0
        assert not job.store.list()
        assert folder.downloads == ['a']


@pytest.mark.parametrize('metadata', [
    dict(external_id=1), dict(validator=1), dict(validator=' '), dict(label=1), dict(mime=1),
    dict(content_hash=1), dict(content_hash=' '), dict(changed_at='unknown'), dict(changed_at=float('inf')), dict(changed_at=float('nan')),
])
def test_invalid_provider_metadata(metadata):
    item = RemoteItem('a', 'a', 1, 'application/pdf', 'v1')
    with pytest.raises(ValueError):
        replace(item, **metadata)


async def test_transient_failure_exhausts_four_attempts(job, queue, folder):
    now = 0
    queue.clock = lambda: now
    folder.put('a', b'water')
    for _ in range(4):
        folder.failures['a'] = TransientError(60)
        progress = await job.run()
        now += 60
    assert progress.state == 'failed' and progress.failed == 1 and progress.retry_at is None
    assert folder.downloads == ['a'] * 4


async def test_oversized_download_closes_stream_immediately(job, folder):
    closed = asyncio.Event()

    async def stream():
        try:
            yield b'overflow'
        finally:
            closed.set()

    folder.put('a', b'x')
    chunks = stream()  # Keep a reference so garbage collection cannot close it for us.
    folder.stream = lambda *_: chunks
    assert (await job.run()).failed == 1
    assert closed.is_set()


async def test_zero_retention_removes_denied_files_even_on_listing_failure(job, folder):
    job.store._retention = 0
    folder.put('a', b'water')
    await job.run()
    folder.list_page = AsyncMock(side_effect=PermissionError())
    assert (await job.run()).state == 'failed'
    with job.store.transaction() as db:
        assert not db.execute('SELECT 1 FROM versions').fetchall()


async def test_resume_uses_sorted_pdf_prefix_not_raw_directory_offsets(tmp_path):
    (tmp_path / 'b').mkdir()
    for name in ('z.pdf', 'a.bin', 'b/c.pdf', 'b/b.pdf', 'b/a.bin', 'd.pdf', '0.bin'):
        (tmp_path / name).write_bytes(b'data')
    with LocalConnector(tmp_path) as connector:
        first = await connector.list_page(None, 2)
        assert [i.label for i in first.items] == ['b.pdf', 'c.pdf']
    with LocalConnector(tmp_path) as connector:
        second = await connector.list_page(first.cursor, 3)
        assert second.complete and [i.label for i in second.items] == ['d.pdf', 'z.pdf']
    (tmp_path / 'b/b.pdf').write_bytes(b'changed')
    with LocalConnector(tmp_path) as connector, pytest.raises(DocumentError, match='changed'):
        await connector.list_page(first.cursor, 3)


async def test_directory_mutation_prevents_complete_scan(tmp_path):
    for name in ('a.pdf', 'b.pdf'):
        (tmp_path / name).touch()
    with LocalConnector(tmp_path) as connector:
        first = await connector.list_page(None, 1)
        (tmp_path / 'c.pdf').touch()
        os.utime(tmp_path, (1, 1))
        with pytest.raises(DocumentError, match='changed'):
            await connector.list_page(first.cursor, 1)


@pytest.mark.skipif(hasattr(os, 'geteuid') and os.geteuid() == 0, reason='Root can read mode 000')
async def test_local_denial_and_restoration(tmp_path, job, queue):
    path = tmp_path / 'report.pdf'
    path.write_bytes(b'glacier')
    with LocalConnector(tmp_path) as connector:
        sync = SyncJob(queue, job.store.create_collection(Policy(assistant=True)), connector, trusted=True)
        assert (await sync.run()).ready == 1
        path.chmod(0)
        assert (await sync.run()).failed == 1
        assert not sync.index.search('glacier').hits
        path.chmod(0o600)
        assert (await sync.run()).ready == 1
        assert sync.index.search('glacier').hits


def test_ocr_window_keeps_page_order_and_bounds_concurrency(monkeypatch):
    from lumen.documents import sync

    monkeypatch.setattr(sync.os, 'cpu_count', lambda: 8)
    version = Version('doc', 'v', 'e', 'test')
    statuses = ['ok', 'needs_ocr', 'ok', 'needs_ocr', 'needs_ocr', *['ok'] * 20, 'needs_ocr', 'needs_ocr', 'needs_ocr']
    pages = [replace(page(version, f'p{n}', n), status=status) for n, status in enumerate(statuses, 1)]
    active = peak = 0
    consumed = []

    class Parser:
        async def call(self, operation, data, source, language, launcher):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0)
            active -= 1
            return replace(source, text=source.text.upper(), status='ok')

    def produce():
        for source in pages:
            consumed.append(source.page)
            yield source

    progress = []
    out = []
    for source in sync._recognize(Parser(), produce(), b'', 'eng', None, progress.append):
        # Pages held back behind a pending scan stay bounded by the window.
        assert len(consumed) - len(out) <= 16
        out.append(source)
    assert [p.page for p in out] == list(range(1, len(statuses) + 1))
    assert [p.text for p in out] == [f'P{n}' if s == 'needs_ocr' else f'p{n}' for n, s in enumerate(statuses, 1)]
    assert progress == list(range(1, statuses.count('needs_ocr') + 1))
    assert 1 < peak <= 4


def test_ocr_progress_reports_each_page_while_a_window_peer_still_runs(monkeypatch):
    from lumen.documents import sync

    monkeypatch.setattr(sync.os, 'cpu_count', lambda: 4)
    version = Version('doc', 'v', 'e', 'test')
    pages = [replace(page(version, f'p{n}', n, 2), status='needs_ocr') for n in (1, 2)]
    progress = []
    seen = []

    class Parser:
        async def call(self, operation, data, source, language, launcher):
            if source.page == 2:
                while not progress:
                    await asyncio.sleep(0)
                seen.append(list(progress))
            return replace(source, status='ok')

    list(sync._recognize(Parser(), iter(pages), b'', 'eng', None, progress.append))
    assert seen == [[1]]
    assert progress == [1, 2]
