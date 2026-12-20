import asyncio
import json
import os
import shutil
import subprocess
import sys

from dataclasses import replace
from io import BytesIO
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from lumen.documents import (
    DocumentError, DocumentLibrary, isolation, worker,
)
from lumen.documents.isolation import PodmanLauncher
from lumen.documents.jobs import JobQueue
from lumen.documents.policy import Access, Policy
from lumen.documents.store import SQLiteStore
from lumen.documents.worker import DocumentWorker, Limits

_PAGE = {
    'media_box': [0, 0, 600, 800], 'crop_box': [0, 0, 600, 800], 'rotation': 0, 'user_unit': 1,
    'page_count': 1, 'text': 'A', 'status': 'ok', 'boxes': [[0, 0, 1, 1]],
}


@pytest.mark.parametrize('payload', [
    b'{"pages":1,"other":0}', b'{"pages":2,"pages":1}', b'{"pages":true}', b'{"pages":501}',
    b'{"pages":1,"error":"encrypted"}', b'[' * 5000,
])
def test_refuse_invalid_validation_result(payload):
    with pytest.raises(DocumentError) as error:
        worker._page_count(payload, Limits())
    assert error.value.code == 'corrupt'


@pytest.mark.parametrize('fields', [
    {'page_count': True}, {'page_count': 0}, {'page_count': 501}, {'status': 'empty'},
    {'user_unit': True}, {'rotation': False}, {'text': ['A']}, {'text': '\ud800'},
    {'boxes': [[False, 0, 1, 1]]}, {'media_box': [0, 0, float('inf'), 2]}, {'unexpected': 1},
    {'text': 'A' * 50_001, 'boxes': [None] * 50_001},
])
def test_refuse_invalid_page_result(fields):
    with pytest.raises(DocumentError) as error:
        worker._decode(json.dumps(_PAGE | fields).encode(), 'doc', 'version', 'extraction', 1)
    assert error.value.code == 'corrupt'


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Use a real subprocess and disposable mounts, without Podman or Linux."""
    fake = tmp_path / 'podman.py'
    fake.write_text('''
import json, os, sys, time
from pathlib import Path

assert "LUMEN_PRIVATE" not in os.environ
args = sys.argv[1:]
with open("commands", "a") as log:
    print(json.dumps(args), file=log)
if args[0] == "create":
    name = args[1].split("=")[1]
    path, = [a.removeprefix("--volume=").removesuffix(":/input:ro,Z") for a in args if a.startswith("--volume=")]
    source = Path(path)
    assert source.is_file() and list(source.parent.iterdir()) == [source]
    if os.name == 'posix':
        assert source.stat().st_mode & 0o777 == 0o444
        assert source.parent.stat().st_mode & 0o777 == 0o700
    Path(name).write_text(json.dumps([path, args]))
elif args[0] == "start":
    path, create = json.loads(Path(args[-1]).read_text())
    data = Path(path).read_bytes()
    if create[-1] == "check":
        if Path("incomplete").exists():
            sys.exit(125)
        sys.stdout.buffer.write(data)
    else:
        assert data == b"pdf"
        if Path("hang").exists():
            Path("active").touch()
            time.sleep(20)
        sys.stdout.buffer.write(Path("reply").read_bytes())
else:
    assert args[:4] == ["rm", "--force", "--ignore", "--time=0"]
    Path(args[-1]).unlink(missing_ok=True)
''')
    monkeypatch.setenv('LUMEN_PRIVATE', 'sentinel')
    env = {'SystemRoot': os.environ['SystemRoot']} if os.name == 'nt' else {}
    monkeypatch.setattr(isolation, '_host', lambda _: ([sys.executable, '-I', fake], env, tmp_path, 42))
    (tmp_path / 'reply').write_bytes(b'{"pages":1}')
    return PodmanLauncher('a' * 64)


def commands(root):
    return [json.loads(line) for line in (root / 'commands').read_text().splitlines()]


async def test_profile_and_staging(sandbox, tmp_path):
    await sandbox.check()
    assert await sandbox.validate(b'pdf') == 1
    check, _, _, create, start, remove = commands(tmp_path)
    assert check[-1] == 'check'
    assert set(create) >= {
        '--pull=never', '--network=none', '--pid=private', '--ipc=none', '--cap-drop=ALL',
        '--security-opt=no-new-privileges', '--unsetenv-all', '--http-proxy=false', '--user=65534:65534',
        '--read-only', '--read-only-tmpfs=false', '--image-volume=ignore', '--log-driver=none',
        '--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=67108864,mode=1777', '--cgroupns=private',
        '--cpus=1', '--pids-limit=16', '--memory=536870912', '--memory-swap=536870912',
        '--timeout=60', '--ulimit=nofile=64:64', '--ulimit=cpu=60:60', '--ulimit=fsize=67108864:67108864',
    }
    assert create[-4:] == ['validate', '500', '40000000', '536870912']
    assert create[1] == f'--name={start[-1]}' and start[-1] == remove[-1]
    assert not list(tmp_path.glob('lumen-parser-*'))


async def test_missing_configuration_disables_hosted_jobs(tmp_path):
    with pytest.raises(DocumentError, match='image ID'):
        PodmanLauncher('latest')
    with pytest.raises(DocumentError, match='Podman'):
        await PodmanLauncher('a' * 64, executable=tmp_path / 'missing').check()
    source = BytesIO(b'pdf')
    with pytest.raises(DocumentError, match='sandbox launcher'):
        await DocumentWorker(Mock()).enqueue(None, source, title='Private', profile='whatever')
    assert not source.tell()


async def test_startup_refuses_incomplete_profile_before_claim(sandbox, tmp_path):
    (tmp_path / 'incomplete').touch()
    queue = Mock()
    with pytest.raises(DocumentError, match='cgroup'):
        await DocumentWorker(queue, launcher=sandbox).drain()
    queue.claim.assert_not_called()
    assert not list(tmp_path.glob('lumen-parser-*'))


async def test_hosted_worker_rejects_trust_override_and_stale_profile(sandbox):
    runner = DocumentWorker(Mock(), launcher=sandbox)
    for trusted, profile in [(True, sandbox.profile), (False, 'local')]:
        with pytest.raises(DocumentError, match='hosted'):
            await runner.enqueue(None, BytesIO(), title='Test', trusted=trusted, profile=profile)
    runner.queue.enqueue.assert_not_called()


async def test_hosted_byte_limits(sandbox, tmp_path):
    launcher = replace(sandbox, limits=Limits(output=64, max_bytes=3))
    with pytest.raises(DocumentError, match='byte limit'):
        await launcher.validate(b'long')
    assert not (tmp_path / 'commands').exists()
    (tmp_path / 'reply').write_bytes(b'x' * 1_000_000)
    with pytest.raises(DocumentError, match='output limit'):
        await launcher.read_page(b'pdf', 'doc', 'version', 'extraction', 1)
    assert not list(tmp_path.glob('lumen-parser-*'))


@pytest.mark.parametrize('cancel', [True, False])
async def test_stop_removes_container_and_staging(sandbox, tmp_path, cancel):
    (tmp_path / 'hang').touch()
    launcher = replace(sandbox, limits=Limits(seconds=10 if cancel else 1))
    task = asyncio.create_task(launcher.validate(b'pdf'))
    if cancel:
        async with asyncio.timeout(5):
            while not (tmp_path / 'active').exists():
                await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        with pytest.raises(DocumentError, match='timed out'):
            await task
    assert commands(tmp_path)[-1][0] == 'rm'
    assert not list(tmp_path.glob('lumen-parser-*'))


@pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')
async def test_profile_alone_cannot_publish(sandbox, tmp_path):
    store = SQLiteStore(tmp_path / 'state', 'reports', lambda *_: Access('owner', write=True))
    target = store.prepare(store.create_collection(), 'report')
    queue = JobQueue(store)
    queue.enqueue(target, BytesIO(b'pdf'), title='Report', profile=sandbox.profile)
    lease = queue.claim()
    with pytest.raises(DocumentError, match='sandbox'):
        queue.complete(lease)
    with pytest.raises(DocumentError, match='sandbox'):
        queue._complete(lease, contained_profile=replace(sandbox, image='b' * 64).profile)
    queue.cancel(lease.id)
    (tmp_path / 'reply').write_bytes(b'{"pages":1,"other":0}')
    job = queue.enqueue(target, BytesIO(b'pdf'), title='Report', profile=sandbox.profile)
    await DocumentWorker(queue, launcher=sandbox).drain()
    assert queue.progress(job).error == 'corrupt'
    assert not store.list()


@pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')
async def test_publication_and_reopened_page_stay_contained(sandbox, tmp_path, monkeypatch):
    def forbidden(*args):
        pytest.fail('must not launch a trusted parser')

    monkeypatch.setattr(worker, '_parse', forbidden)
    store = SQLiteStore(tmp_path / 'state', 'reports', lambda *_: Access('owner', write=True))
    target = store.prepare(store.create_collection(Policy(assistant=True)), 'report')
    queue = JobQueue(store)
    runner = DocumentWorker(queue, launcher=sandbox)
    job = await runner.enqueue(target, BytesIO(b'pdf'), title='Report', profile=sandbox.profile)
    await runner.drain()
    assert queue.progress(job).state == 'succeeded'
    doc, = store.list()
    assert store.resolve(doc.document_id).parser_profile == sandbox.profile
    with DocumentLibrary(store) as library, pytest.raises(DocumentError, match='sandbox'):
        await library.read(doc.document_id)
    with DocumentLibrary(store, launcher=replace(sandbox, image='b' * 64)) as library, pytest.raises(DocumentError):
        await library.read(doc.document_id)
    (tmp_path / 'reply').write_text(json.dumps(_PAGE))
    with DocumentLibrary(store, launcher=sandbox) as library:
        assert (await library.read(doc.document_id)).text == 'A'
    assert commands(tmp_path)[-3][-2:] == ['page', '1']


@pytest.mark.skipif(os.name != 'posix', reason='Local folders require POSIX')
async def test_trusted_folder_does_not_require_launcher(tmp_path, monkeypatch):
    (tmp_path / 'report.pdf').write_bytes(b'pdf')
    local = AsyncMock(return_value=json.dumps(_PAGE).encode())
    monkeypatch.setattr(DocumentLibrary, 'parser_profile', staticmethod(lambda: 'local'))
    monkeypatch.setattr(worker, '_run', local)
    with DocumentLibrary.from_folder(tmp_path) as library:
        doc, = await library.list()
        assert (await library.read(doc.document_id)).text == 'A'
    local.assert_awaited_once_with(b'pdf', 1)


@pytest.fixture
def podman():
    if sys.platform != 'linux' or not shutil.which('podman') or not os.getenv('LUMEN_TEST_PARSER_IMAGE'):
        pytest.skip('Requires the installed rootless Linux parser profile (see FlowDash configuration)')
    return PodmanLauncher(os.environ['LUMEN_TEST_PARSER_IMAGE'], Path(shutil.which('podman')))


async def test_linux_profile(podman, tmp_path):
    with pytest.raises(DocumentError, match='Podman'):
        await replace(podman, executable=tmp_path / 'missing').check()
    await podman.check()
    writer = pytest.importorskip('pypdf').PdfWriter()
    writer.add_blank_page(600, 800)
    source = BytesIO()
    writer.write(source)
    assert await podman.validate(source.getvalue()) == 1
    page = await podman.read_page(source.getvalue(), 'doc', 'version', 'extraction', 1)
    assert page.status == 'empty'


@pytest.mark.parametrize('operation', ['visibility', 'output', 'timeout', 'cancel'])
async def test_linux_enforcement(podman, tmp_path, monkeypatch, operation):
    marker = tmp_path / 'host-only'
    marker.touch()
    monkeypatch.setenv('LUMEN_PRIVATE', 'sentinel')
    script = f'''
import os, socket, subprocess, sys, time
from pathlib import Path
assert 'LUMEN_PRIVATE' not in os.environ
assert not Path({str(marker)!r}).exists()
assert os.statvfs('/opt/parser').f_flag & os.ST_RDONLY
assert Path('/input').read_bytes() == b'pdf'
assert os.statvfs('/input').f_flag & os.ST_RDONLY
assert not list(Path('/tmp').iterdir())
Path('/tmp/private').touch()
assert not any(name != 'lo' for _, name in socket.if_nameindex())
if {operation!r} == 'visibility':
    print('ok')
elif {operation!r} == 'output':
    print('x' * 1000000)
else:
    subprocess.Popen([sys.executable, '-I', '-c', 'import time; time.sleep(120)'], start_new_session=True)
    print('running', flush=True)
    time.sleep(120)
'''
    create = PodmanLauncher._create
    collect = isolation._collect
    started = asyncio.Event()
    containers = []
    pids = []

    def diagnostic(self, name, path, *args):
        containers.append((name, path))
        command = create(self, name, path, *args)
        return [*command[:command.index('/opt/parser/isolation.py')], '-c', script]

    async def connected(process, limit):
        if operation in ('cancel', 'timeout'):
            assert await process.stdout.readline() == b'running\n'
            name, _ = containers[0]
            output = await asyncio.to_thread(
                subprocess.check_output, [podman.executable, 'top', name, 'hpid'], text=True, timeout=5,
            )
            pids.extend(int(pid) for pid in output.splitlines()[1:])
            assert len(pids) >= 2
            started.set()
        return await collect(process, limit)

    monkeypatch.setattr(PodmanLauncher, '_create', diagnostic)
    monkeypatch.setattr(isolation, '_collect', connected)
    launcher = replace(podman, limits=Limits(seconds=4 if operation == 'timeout' else 30, output=128))
    task = asyncio.create_task(launcher._run(b'pdf', 'page', 1))
    if operation == 'visibility':
        assert await task == b'ok\n'
    elif operation == 'cancel':
        try:
            await asyncio.wait_for(started.wait(), timeout=10)
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    else:
        with pytest.raises(DocumentError) as error:
            await task
        assert error.value.code == ('output_limit' if operation == 'output' else 'timeout')
        if operation == 'timeout':
            assert started.is_set()
    (name, path), = containers
    assert not path.parent.exists()
    for pid in pids:
        assert not Path(f'/proc/{pid}').exists()
    assert subprocess.run([launcher.executable, 'container', 'exists', name], timeout=10).returncode == 1
