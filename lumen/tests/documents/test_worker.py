import asyncio
import os
import signal
import subprocess
import sys
import threading
import time

from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import pytest

from lumen.documents import DocumentError, DocumentLibrary, worker
from lumen.documents.extractors.pdf import _extract
from lumen.documents.jobs import JobQueue
from lumen.documents.policy import Access, Policy
from lumen.documents.progress import Failure
from lumen.documents.store import SQLiteStore
from lumen.documents.worker import DocumentWorker, Limits

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')


@pytest.fixture
def queue(tmp_path):
    return JobQueue(SQLiteStore(tmp_path, 'reports', lambda *_: Access('owner', write=True)))


def stage(queue, data=b'input', *, trusted=True, profile='test'):
    target = queue.store.prepare(queue.store.create_collection(), 'item')
    return queue.enqueue(target, BytesIO(data), title='Report', profile=profile, trusted=trusted)


@pytest.fixture
def helper(tmp_path, monkeypatch):
    path = tmp_path / 'validator.py'
    monkeypatch.setattr(worker, '_VALIDATOR', path)
    monkeypatch.setattr(DocumentLibrary, 'parser_profile', lambda: 'test')
    return path


def pdf(pages=2, *, encrypted=False, padding=0):
    pytest.importorskip('pypdfium2')
    writer = pytest.importorskip('pypdf').PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(600, 800)
    if encrypted:
        writer.encrypt('test')
    if padding:
        writer.add_metadata({'/Subject': 'a' * padding})
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


@pytest.mark.parametrize(('limits', 'error'), [
    (Limits(), None), (Limits(pages=1), Failure.PAGES), (Limits(pixels=479999), Failure.PIXELS),
])
async def test_real_pdf_validation(queue, limits, error):
    data = pdf()
    job = stage(queue, data, profile=DocumentLibrary.parser_profile())
    await DocumentWorker(queue, limits=limits).drain()
    progress = queue.progress(job)
    assert progress.error is error
    if error:
        assert progress.state == 'failed' and not queue.store.list()
        assert not list(queue.store._directory.iterdir())
    else:
        assert (progress.state, progress.completed, progress.total) == ('succeeded', 2, 2)
        document, = queue.store.list()
        assert queue.store.snapshot(document.document_id).data == data


@pytest.mark.parametrize(('data', 'error'), [
    (lambda: pdf(encrypted=True), Failure.ENCRYPTED),
    (lambda: pdf(0), Failure.EMPTY),
    (lambda: pdf()[:-20], Failure.CORRUPT),
    (lambda: pdf().replace(b'/Count 2', b'/Count 0'), Failure.CORRUPT),
])
async def test_refused_pdf(queue, data, error):
    job = stage(queue, data(), profile=DocumentLibrary.parser_profile())
    await DocumentWorker(queue).drain()
    assert queue.progress(job).error is error
    assert not queue.store.list()


@pytest.mark.parametrize('cause', ['dependency', 'password', 'security'])
def test_parser_encryption_errors(monkeypatch, cause):
    data = pdf()
    import pypdf
    import pypdfium2 as pdfium

    if cause == 'dependency':
        monkeypatch.setattr(pypdf, 'PdfReader', Mock(side_effect=pypdf.errors.DependencyError))
    else:
        code = pdfium.raw.FPDF_ERR_PASSWORD if cause == 'password' else pdfium.raw.FPDF_ERR_SECURITY
        monkeypatch.setattr(pdfium, 'PdfDocument', Mock(side_effect=pdfium.PdfiumError('encrypted', code)))
    assert _extract(data, None) == {'error': 'encrypted'}


async def test_read_respects_larger_store_byte_limit(tmp_path):
    data = pdf(1, padding=worker.MAX_BYTES)
    store = SQLiteStore(tmp_path, 'reports', lambda *_: Access('owner', write=True), max_bytes=len(data))
    target = store.prepare(store.create_collection(Policy(assistant=True)), 'item')
    version = store.publish(target, BytesIO(data), title='Report', parser_profile=DocumentLibrary.parser_profile())
    with DocumentLibrary(store) as library:
        assert (await library.read(version.document_id)).page_count == 1


def test_boolean_time_limits_are_invalid(queue):
    with pytest.raises(ValueError):
        Limits(seconds=True)
    with pytest.raises(ValueError):
        DocumentWorker(queue, poll=True)


async def test_worker_must_be_constructed_after_fork(queue):
    runner = DocumentWorker(queue)
    runner._pid = os.getpid() + 1
    with pytest.raises(RuntimeError, match='after fork'):
        await runner.drain()


async def test_revocation_during_validation_prevents_publication(queue, monkeypatch):
    job = stage(queue)
    access = queue.store._access

    async def revoke(*args):
        # Withdraw the collection, not the queue owner's write access: a queue whose owner
        # lost write access refuses to claim at all (test_jobs covers that).
        queue.store._access = lambda project, collection, document: None if collection else access(
            project, collection, document,
        )
        return b'{"pages":1}'

    monkeypatch.setattr(DocumentLibrary, 'parser_profile', lambda: 'test')
    monkeypatch.setattr(worker, '_parse', revoke)
    await DocumentWorker(queue).drain()
    queue.store._access = access
    assert queue.progress(job).error is Failure.UNAVAILABLE
    assert not queue.store.list()


async def test_enforce_byte_limit_while_staging(queue):
    runner = DocumentWorker(queue, limits=Limits(max_bytes=3))
    source = BytesIO(b'large file')
    target = queue.store.prepare(queue.store.create_collection(), 'file')
    with pytest.raises(DocumentError, match='byte limit'):
        await runner.enqueue(target, source, title='Report', profile='test', trusted=True)
    assert source.tell() == 4
    assert queue.claim() is None
    assert not list(queue.store._directory.iterdir())


async def test_staging_and_parser_limits_are_independent(queue, monkeypatch):
    runner = DocumentWorker(queue, io=1, parsers=2)
    loop = asyncio.get_running_loop()
    transfers = []
    active = set()
    full = asyncio.Event()
    release = asyncio.Event()

    class Source(BytesIO):
        def read(self, n):
            assert threading.get_ident() != loop_thread
            transfers.append(self)
            return super().read(n)

    async def parse(data, *_):
        active.add(data)
        if len(active) == 2:
            full.set()
        await release.wait()
        active.remove(data)
        return b'{"pages":1}'

    monkeypatch.setattr(DocumentLibrary, 'parser_profile', lambda: 'test')
    monkeypatch.setattr(worker, '_parse', parse)
    loop_thread = threading.get_ident()
    sources = [Source(bytes([i])) for i in range(4)]
    jobs = await asyncio.gather(*(
        runner.enqueue(queue.store.prepare(queue.store.create_collection(), 'file'), stream,
                       title='Report', profile='test', trusted=True)
        for stream in sources
    ))
    assert transfers == [source for source in sources for _ in range(2)]
    task = loop.create_task(runner.drain())
    try:
        await asyncio.wait_for(full.wait(), timeout=5)
        assert len(active) == 2
        assert sum(queue.progress(job).state == 'queued' for job in jobs) == 2
    finally:
        release.set()
        await task
    assert len(queue.store.list()) == 4


async def test_refuse_untrusted_or_oversized_input_before_parser(queue, monkeypatch):
    untrusted = stage(queue, trusted=False)
    oversized = stage(queue)
    monkeypatch.setattr(DocumentLibrary, 'parser_profile', lambda: 'test')
    parse = Mock(side_effect=AssertionError('unexpected parse'))
    monkeypatch.setattr(worker, '_parse', parse)
    await DocumentWorker(queue, limits=Limits(max_bytes=4)).drain()
    parse.assert_not_called()
    assert queue.progress(untrusted).error is Failure.CONTAINMENT
    assert queue.progress(oversized).error is Failure.LIMIT
    assert not list(queue.store._directory.iterdir())


@pytest.mark.parametrize(('script', 'limits', 'failure'), [
    ('import os; os._exit(7)', Limits(), Failure.PARSER),
    ('import time; time.sleep(20)', Limits(seconds=0.25), Failure.TIMEOUT),
    ('print("x" * 1000000)', Limits(output=512), Failure.OUTPUT),
    ('import time; time.sleep(20)', Limits(rss=1, seconds=4), Failure.MEMORY),
    ('print("not JSON")', Limits(), Failure.CORRUPT),
])
async def test_bounded_children_and_recovery(queue, helper, script, limits, failure, monkeypatch):
    helper.write_text(script)
    queue.clock = Mock(return_value=100)
    job = stage(queue)
    await DocumentWorker(queue, limits=limits).drain()
    result = queue.progress(job)
    assert result.error is failure
    assert not queue.store.list()
    if failure is Failure.PARSER:
        assert result.state == 'queued'
        monkeypatch.setenv('LUMEN_PRIVATE', 'sentinel')
        scratch = helper.parent / 'scratch'
        helper.write_text(
            'import os, sys, pathlib\n'
            'assert sys.flags.isolated and "LUMEN_PRIVATE" not in os.environ\n'
            'assert sys.stdin.buffer.read() == b"input"\n'
            f'pathlib.Path({str(scratch)!r}).write_text(os.getcwd())\n'
            'pathlib.Path("temporary").touch()\n'
            'print(\'{"pages":1}\')\n'
        )
        queue.clock.return_value = result.ready
        await DocumentWorker(queue).drain()
        assert queue.progress(job).attempt == 2
        assert queue.progress(job).state == 'succeeded'
        assert not Path(scratch.read_text()).exists()
    else:
        assert result.state == 'failed'
        assert not list(queue.store._directory.iterdir())


@pytest.mark.parametrize('error', [FileNotFoundError(), subprocess.TimeoutExpired('ps', 2), ValueError()])
def test_monitor_errors_are_scrubbed(monkeypatch, error):
    monkeypatch.setattr(worker.sys, 'platform', 'darwin')
    monkeypatch.setattr(subprocess, 'run', Mock(side_effect=error))
    with pytest.raises(DocumentError) as exc:
        worker._rss(123)
    assert exc.value.code == 'parser_failed'


@pytest.mark.skipif(sys.platform != 'linux', reason='Linux /proc RSS monitoring')
def test_linux_proc_rss_reads_process_and_falls_back_on_error(monkeypatch):
    assert worker._rss(os.getpid()) > 0
    monkeypatch.setattr('builtins.open', Mock(side_effect=PermissionError('denied')))
    monkeypatch.setattr(subprocess, 'run', Mock(side_effect=FileNotFoundError()))
    with pytest.raises(DocumentError) as exc:
        worker._rss(os.getpid())
    assert exc.value.code == 'parser_failed'


@pytest.mark.skipif(sys.platform != 'linux', reason='Linux /proc RSS monitoring')
def test_linux_proc_rss_counts_children_and_dead_groups():
    child = subprocess.Popen([sys.executable, '-c', 'import time; b = bytes(range(256)) * 2**18; time.sleep(30)'],
                             stdout=subprocess.PIPE, start_new_session=True)
    try:
        deadline = time.monotonic() + 10
        while (held := worker._rss(child.pid)) < 64 * 2**20 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert held >= 64 * 2**20
        assert worker._rss(os.getpid()) > held
    finally:
        child.kill()
        child.wait()
    assert worker._rss(child.pid) == 0


@pytest.mark.skipif(sys.platform != 'linux', reason='Linux /proc RSS monitoring')
def test_linux_proc_rss_falls_back_to_ps_without_children_files(monkeypatch):
    real_open = open

    def hide_children(path, *args, **kwargs):
        if str(path).endswith('/children'):
            raise FileNotFoundError(path)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr('builtins.open', hide_children)
    monkeypatch.setattr(worker, '_rss_ps', Mock(return_value=42))
    assert worker._rss(os.getpid()) == 42


async def test_normal_exit_does_not_signal_reaped_group(queue, helper, monkeypatch):
    helper.write_text('print(\'{"pages":1}\')')
    kill = Mock()
    monkeypatch.setattr(os, 'killpg', kill)
    job = stage(queue)
    await DocumentWorker(queue).drain()
    assert queue.progress(job).state == 'succeeded'
    kill.assert_not_called()


@pytest.mark.parametrize(('size', 'failure'), [(0, Failure.TIMEOUT), (513, Failure.OUTPUT)])
async def test_limits_kill_descendants_after_parent_exit(queue, helper, monkeypatch, size, failure):
    marker = helper.parent / 'child'
    helper.write_text(
        'import os, subprocess, sys, pathlib\n'
        'child = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(5)"])\n'
        f'pathlib.Path({str(marker)!r}).write_text(str(child.pid))\n'
        f'os.write(1, b"x" * {size})\n'
    )
    collect = worker._collect

    async def collect_after_exit(process, limit):
        # Force the leader to be reaped before the output limit trips, with stdout still open.
        while process.returncode is None:
            await asyncio.sleep(0.01)
        return await collect(process, limit)

    monkeypatch.setattr(worker, '_collect', collect_after_exit)
    job = stage(queue)
    await DocumentWorker(queue, limits=Limits(output=512, seconds=1)).drain()
    assert queue.progress(job).error is failure
    child = int(marker.read_text())
    try:
        async with asyncio.timeout(3):
            while True:
                try:
                    os.kill(child, 0)
                except ProcessLookupError:
                    break
                if sys.platform == 'linux':
                    try:
                        if ') Z' in Path(f'/proc/{child}/stat').read_text():
                            break
                    except FileNotFoundError:
                        break
                await asyncio.sleep(0.01)
    except TimeoutError:
        os.kill(child, signal.SIGKILL)
        raise


async def test_cancel_during_completion_and_loop_responsiveness(queue, helper, monkeypatch):
    helper.write_text('print(\'{"pages":1}\')')
    job = stage(queue)
    waiting = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    complete = queue.complete

    def blocked(lease):
        loop.call_soon_threadsafe(waiting.set)
        if not release.wait(5):
            raise TimeoutError('event loop stalled')
        return complete(lease)

    monkeypatch.setattr(queue, 'complete', blocked)
    task = asyncio.create_task(DocumentWorker(queue).drain())
    try:
        await asyncio.wait_for(waiting.wait(), timeout=5)
        await asyncio.to_thread(queue.cancel, job)
    finally:
        release.set()
        await task
    assert queue.progress(job).state == 'cancelled'
    assert not queue.store.list()


async def test_start_heartbeat_stop_and_restart(queue, monkeypatch):
    queue.clock = Mock(return_value=100)
    queue.lease_seconds = 0.3
    job = stage(queue)
    active = asyncio.Event()
    stopped = asyncio.Event()
    heartbeat = asyncio.Event()
    loop = asyncio.get_running_loop()
    renew = queue.heartbeat

    def record(*args, **kwargs):
        renew(*args, **kwargs)
        loop.call_soon_threadsafe(heartbeat.set)

    async def hang(*args):
        active.set()
        try:
            await asyncio.Future()
        finally:
            stopped.set()

    monkeypatch.setattr(queue, 'heartbeat', record)
    monkeypatch.setattr(DocumentLibrary, 'parser_profile', lambda: 'test')
    monkeypatch.setattr(worker, '_parse', hang)
    runner = DocumentWorker(queue)
    runner.start()
    try:
        with pytest.raises(RuntimeError):
            runner.start()
        await asyncio.wait_for(active.wait(), timeout=5)
        queue.clock.return_value += 0.2
        await asyncio.wait_for(heartbeat.wait(), timeout=5)
        assert queue.progress(job).expires == pytest.approx(100.5)
    finally:
        await runner.stop()
    assert stopped.is_set()
    queue.clock.return_value += 1
    assert queue.claim().attempt == 2
