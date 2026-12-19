import asyncio
import os
import signal
import sys
import threading

from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import pytest

from lumen.documents import DocumentError, DocumentLibrary, worker
from lumen.documents.jobs import JobQueue
from lumen.documents.policy import Access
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


def pdf(pages=2):
    pytest.importorskip('pypdfium2')
    writer = pytest.importorskip('pypdf').PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(600, 800)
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


async def test_timeout_kills_descendants_even_if_parent_exited(queue, helper):
    marker = helper.parent / 'child'
    helper.write_text(
        'import subprocess, sys, pathlib\n'
        'child = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(20)"])\n'
        f'pathlib.Path({str(marker)!r}).write_text(str(child.pid))\n'
    )
    job = stage(queue)
    await DocumentWorker(queue, limits=Limits(seconds=1)).drain()
    assert queue.progress(job).error is Failure.TIMEOUT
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
