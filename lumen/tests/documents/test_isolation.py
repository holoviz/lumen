import asyncio
import json
import os
import runpy
import shutil
import subprocess
import sys

from dataclasses import replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, mock_open

import pytest

from lumen.documents import (
    DocumentError, DocumentLibrary, isolation, worker,
)
from lumen.documents.connectors.local import LocalFolder
from lumen.documents.extractors import ocr
from lumen.documents.isolation import PodmanLauncher
from lumen.documents.jobs import JobQueue, PDFTables
from lumen.documents.policy import Access, Policy
from lumen.documents.progress import Failure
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


@pytest.mark.parametrize(('text', 'start', 'end'), [
    ('a\nb\rc', 2, 3), ('a\nb', 2, 3), ('a\rb', 0, 1), ('a\r\nb', 0, 4), ('\nb', 1, 2),
])
def test_layout_span_must_cover_one_complete_line(text, start, end):
    payload = _PAGE | dict(text=text, boxes=[[0, 0, 1, 1]] * len(text), layout=[[start, end, 'header', None]])
    with pytest.raises(DocumentError) as error:
        worker._decode(json.dumps(payload).encode(), 'doc', 'version', 'extraction', 1)
    assert error.value.code == 'corrupt'


@pytest.mark.parametrize(('missing', 'expected'), [
    ('pdfplumber', b'missing_extra'), ('pdf_tables.py', b'missing_extra'),
    ('text.py', b'missing_text'), ('limits.py', b'missing_text'), ('markdown_it', b'missing_text'), ('lxml', b'missing_text'),
    (None, b'lumen-podman-v1:text'),
])
def test_probe_checks_helpers_and_dependencies(monkeypatch, missing, expected):
    def load(path):
        if path == f'/opt/parser/{missing}':
            raise FileNotFoundError
        if path == '/opt/parser/text.py':
            runpy.run_path(str(Path(isolation.__file__).parent / 'extractors' / 'text.py'))

    if missing in ('lxml', 'markdown_it'):
        monkeypatch.setitem(sys.modules, missing, None)
    monkeypatch.setattr(isolation, '_check_profile', Mock())
    monkeypatch.setattr(isolation, 'os', Mock())
    monkeypatch.setattr(isolation, 'open', mock_open(), raising=False)
    for module in ('pypdf', 'pypdfium2', 'pdfplumber'):
        monkeypatch.setitem(sys.modules, module, None if module == missing else Mock())
    monkeypatch.setattr(isolation, 'runpy', Mock(run_path=load))
    output = BytesIO()
    monkeypatch.setattr(isolation, 'sys', SimpleNamespace(
        argv=['parser', '1024', '60', '42', 'check', 'tables'],
        stdin=SimpleNamespace(buffer=BytesIO(isolation._PROBE)), stdout=SimpleNamespace(buffer=output),
    ))
    isolation._inside()
    assert output.getvalue() == expected


@pytest.mark.parametrize(('missing', 'expected'), [
    ('pdfplumber', b'missing_tables'), ('openpyxl', b'missing_office'),
    ('office.py', b'missing_office'), (None, b'lumen-podman-v1:text'),
])
def test_probe_checks_both_tables_and_office(monkeypatch, missing, expected):
    def load(path):
        if path == f'/opt/parser/{missing}':
            raise FileNotFoundError

    monkeypatch.setattr(isolation, '_check_profile', Mock())
    monkeypatch.setattr(isolation, 'os', Mock())
    monkeypatch.setattr(isolation, 'open', mock_open(), raising=False)
    for module in ('pypdf', 'pypdfium2', 'pdfplumber', 'docx', 'pptx', 'openpyxl'):
        monkeypatch.setitem(sys.modules, module, None if module == missing else Mock())
    monkeypatch.setattr(isolation, 'runpy', Mock(run_path=load))
    output = BytesIO()
    monkeypatch.setattr(isolation, 'sys', SimpleNamespace(
        argv=['parser', '1024', '60', '42', 'check', 'tables', 'office'],
        stdin=SimpleNamespace(buffer=BytesIO(isolation._PROBE)), stdout=SimpleNamespace(buffer=output),
    ))
    isolation._inside()
    assert output.getvalue() == expected


@pytest.mark.parametrize(('helper', 'args'), [
    ('pdf.py', ['validate', '500', '40000000', '536870912']), ('pdf.py', ['page', '1']),
    ('ocr.py', ['ocr', '1', 'eng', '/usr/bin/tesseract', '1', '12000000', '536870912', '60']),
    ('pdf_tables.py', ['tables', '1', '536870912', '60']),
    ('text.py', ['text', 'markdown', '536870912', '60']),
    ('office.py', ['office', 'docx', '536870912', '60']),
])
def test_inside_dispatches_to_parser_helper(monkeypatch, helper, args):
    monkeypatch.setattr(isolation, '_check_profile', Mock())
    monkeypatch.setattr(isolation, 'os', Mock())
    monkeypatch.setattr(isolation, 'open', mock_open(), raising=False)
    monkeypatch.setattr(isolation, 'sys', SimpleNamespace(argv=['parser', '1024', '60', '42', *args]))
    monkeypatch.setattr(isolation, 'runpy', Mock())
    isolation._inside()
    assert isolation.sys.argv == [f'/opt/parser/{helper}', *args]
    isolation.runpy.run_path.assert_called_once_with(f'/opt/parser/{helper}', run_name='__main__')


def test_refuse_excess_page_elements_before_decoding(monkeypatch):
    monkeypatch.setattr(json, 'loads', lambda *_args, **_kwargs: pytest.fail('must not decode oversized array'))
    payload = b'[' + b'0,' * 250_033 + b'0]'
    with pytest.raises(DocumentError) as error:
        worker._decode(payload, 'doc', 'version', 'extraction', 1)
    assert error.value.code == 'corrupt'


def test_refuse_zero_page_number_in_result():
    with pytest.raises(DocumentError) as error:
        worker._decode(json.dumps(_PAGE).encode(), 'doc', 'version', 'extraction', 0)
    assert error.value.code == 'corrupt'


@pytest.mark.parametrize('fault', [
    None, 'cpu.max', 'memory.max', 'memory.swap.max', 'pids.max', 'missing', 'privileges',
    'mount', 'shm', 'noexec', 'nosuid', 'nodev', 'fd', 'network', 'rlimit', 'probe',
])
def test_inside_checks_effective_profile(tmp_path, monkeypatch, fault):
    """Only a fully restricted container can echo the staged probe."""
    def path(name):
        return tmp_path / name.lstrip('/')

    monkeypatch.setattr(isolation, 'Path', path)
    cgroup = path('/sys/fs/cgroup')
    cgroup.mkdir(parents=True)
    for name, value in [('cpu.max', '100 100'), ('memory.max', '1024'), ('memory.swap.max', '0'), ('pids.max', '16')]:
        if fault == 'missing' and name == 'memory.max':
            continue
        (cgroup / name).write_text('max' if fault == name else value)
    path('/proc/self').mkdir(parents=True)
    path('/proc/self/status').write_text(f'NoNewPrivs: {int(fault != "privileges")}\nCapEff: 0\nSeccomp: 2')
    path('/proc/net').mkdir()
    path('/proc/net/dev').write_text('header\nheader\nlo: 0\n' + ('eth0: 0\n' if fault == 'network' else ''))
    mounts = ['/tmp', '/input']
    if fault in ('mount', 'shm'):
        mounts.append('/dev/shm' if fault == 'shm' else '/extra')
    path('/proc/self/mountinfo').write_text(''.join(f'1 2 0:1 / {mount} rw - tmpfs tmpfs rw\n' for mount in mounts))

    system = Mock(ST_RDONLY=1, ST_NOSUID=2, ST_NODEV=4, ST_NOEXEC=8)
    system.geteuid.return_value = 65534
    system.getpid.return_value = 1
    system.stat.return_value.st_ino = 43
    flags = system.ST_NOEXEC | system.ST_NOSUID | system.ST_NODEV
    if fault in ('noexec', 'nosuid', 'nodev'):
        flags &= ~getattr(system, f'ST_{fault.upper()}')
    scratch = SimpleNamespace(f_flag=flags, f_blocks=1, f_frsize=4096)
    system.statvfs.side_effect = lambda name: scratch if name == '/tmp' else SimpleNamespace(f_flag=1)
    system.listdir.return_value = ['0', '1', '2', '3']
    system.path.islink.return_value = fault == 'fd'
    monkeypatch.setattr(isolation, 'os', system)
    resource = Mock()
    resource.getrlimit.return_value = (1, 1000 if fault == 'rlimit' else 1)
    monkeypatch.setattr(isolation, 'resource', resource, raising=False)
    monkeypatch.setattr(isolation, 'open', mock_open(), raising=False)
    monkeypatch.setitem(sys.modules, 'pypdf', Mock())
    monkeypatch.setitem(sys.modules, 'pypdfium2', Mock())
    stdin = SimpleNamespace(buffer=BytesIO(b'wrong' if fault == 'probe' else isolation._PROBE))
    stdout = SimpleNamespace(buffer=BytesIO())
    monkeypatch.setattr(isolation, 'sys', SimpleNamespace(
        argv=['parser', '1024', '60', '42', 'check'], stdin=stdin, stdout=stdout, exit=sys.exit,
    ))
    if fault is None:
        monkeypatch.setattr(isolation, 'runpy', Mock())
        isolation._inside()
        assert [c.args for c in isolation.runpy.run_path.call_args_list] == [
            ('/opt/parser/limits.py',), ('/opt/parser/text.py',),
        ]
        assert stdout.buffer.getvalue() == b'lumen-podman-v1:text'
    else:
        with pytest.raises(SystemExit) as error:
            isolation._inside()
        assert error.value.code == 125
        assert not stdout.buffer.getvalue()
        if fault != 'probe':
            system.dup2.assert_not_called()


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
        sys.stdout.buffer.write(data + b":text" + (b" " * 1024 if Path("oversize").exists() else b""))
    else:
        assert data == b"pdf"
        if Path("exit").exists():
            sys.exit(int(Path("exit").read_text()))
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


@pytest.mark.parametrize('image', [None, 'latest'])
def test_missing_or_unpinned_image(image):
    with pytest.raises(DocumentError, match='image ID') as error:
        PodmanLauncher(image)
    assert error.value.code == 'containment_required'


def test_launcher_configuration(tmp_path):
    executable = tmp_path / 'podman'
    assert PodmanLauncher('a' * 64, executable=str(executable)).executable == executable
    with pytest.raises(DocumentError, match='Podman') as error:
        PodmanLauncher('a' * 64, executable=None)
    assert error.value.code == 'containment_required'
    with pytest.raises(TypeError, match='Limits'):
        PodmanLauncher('a' * 64, limits=None)


async def test_missing_configuration_disables_hosted_jobs(tmp_path):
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
    for trusted, profile in [(True, sandbox.profile), (False, 'local'), (False, PDFTables(launcher=sandbox).profile)]:
        with pytest.raises(DocumentError, match='hosted'):
            await runner.enqueue(None, BytesIO(), title='Test', trusted=trusted, profile=profile)
    runner.queue.enqueue.assert_not_called()


def test_hosted_configuration_rejects_mixed_profiles(sandbox):
    with pytest.raises(ValueError, match='limits on the launcher'):
        DocumentWorker(Mock(), limits=Limits(pages=2), launcher=sandbox)
    with pytest.raises(ValueError, match='project repository'):
        DocumentLibrary(Mock(spec=LocalFolder), launcher=sandbox)


@pytest.mark.parametrize('number', [0, 501, True])
async def test_invalid_page_never_starts_container(sandbox, tmp_path, number):
    with pytest.raises(DocumentError) as error:
        await sandbox.read_page(b'pdf', 'doc', 'version', 'extraction', number)
    assert error.value.code == 'invalid_page'
    with pytest.raises(DocumentError) as error:
        await sandbox.detect_tables(b'pdf', [number])
    assert error.value.code == 'invalid_page'
    assert not (tmp_path / 'commands').exists()


@pytest.mark.parametrize('reply', [b'lumen-podman-v1', b'missing_text'])
async def test_old_or_incomplete_image_needs_text_reader(sandbox, monkeypatch, reply):
    monkeypatch.setattr(PodmanLauncher, '_run', AsyncMock(return_value=reply))
    with pytest.raises(DocumentError, match='Rebuild the parser image with the text reader') as error:
        await sandbox.check()
    assert error.value.code == 'missing_extra'


async def test_table_probe_reports_missing_extra_before_parsing(sandbox, monkeypatch):
    check = AsyncMock(return_value=b'missing_extra')
    monkeypatch.setattr(PodmanLauncher, '_run', check)
    with pytest.raises(DocumentError, match='docs-tables') as error:
        await sandbox.check(tables=True)
    assert error.value.code == 'missing_extra'
    check.assert_awaited_once_with(isolation._PROBE, 'check', 'tables')


async def test_office_probe_reports_missing_extra_before_parsing(sandbox, monkeypatch):
    check = AsyncMock(return_value=b'missing_extra')
    monkeypatch.setattr(PodmanLauncher, '_run', check)
    with pytest.raises(DocumentError, match='docs-office') as error:
        await sandbox.check(office=True)
    assert error.value.code == 'missing_extra'
    check.assert_awaited_once_with(isolation._PROBE, 'check', 'office')


@pytest.mark.parametrize(('reply', 'match'), [
    (b'missing_tables', 'docs-tables'), (b'missing_office', 'docs-office'),
])
async def test_combined_tables_and_office_probe_checks_both(sandbox, monkeypatch, reply, match):
    check = AsyncMock(return_value=reply)
    monkeypatch.setattr(PodmanLauncher, '_run', check)
    with pytest.raises(DocumentError, match=match) as error:
        await sandbox.check(tables=True, office=True)
    assert error.value.code == 'missing_extra'
    check.assert_awaited_once_with(isolation._PROBE, 'check', 'tables', 'office')


async def test_table_detector_runs_in_the_pinned_image(sandbox, tmp_path):
    payload = b'{"method":"ruled","grids":[]}\n' * 2
    (tmp_path / 'reply').write_bytes(payload)
    assert await sandbox.detect_tables(b'pdf', [1, 3]) == payload
    create, start, remove = commands(tmp_path)
    assert create[-4:] == ['tables', '[1, 3]', '536870912', '60']
    assert create[1] == f'--name={start[-1]}' and start[-1] == remove[-1]


@pytest.mark.parametrize(('status', 'code'), [(125, 'containment_required'), (1, 'parser_failed')])
async def test_hosted_exit_status(sandbox, tmp_path, status, code):
    (tmp_path / 'exit').write_text(str(status))
    with pytest.raises(DocumentError) as validation:
        await sandbox.validate(b'pdf')
    assert validation.value.code == code
    with pytest.raises(DocumentError) as read:
        await sandbox.read_page(b'pdf', 'doc', 'version', 'extraction', 1)
    assert read.value.code == code


@pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')
async def test_failed_sandbox_check_is_not_retried(sandbox, tmp_path):
    store = SQLiteStore(tmp_path / 'state', 'reports', lambda *_: Access('owner', write=True))
    target = store.prepare(store.create_collection(), 'report')
    queue = JobQueue(store)
    job = queue.enqueue(target, BytesIO(b'pdf'), title='Report', profile=sandbox.profile)
    (tmp_path / 'exit').write_text('125')
    await DocumentWorker(queue, launcher=sandbox).drain()
    progress = queue.progress(job)
    assert (progress.state, progress.attempt, progress.error) == ('failed', 1, Failure.CONTAINMENT)
    assert not store.list()


async def test_probe_and_validation_output_caps(sandbox, tmp_path):
    (tmp_path / 'reply').write_bytes(b'{"pages":1}'.ljust(1024))
    assert await sandbox.validate(b'pdf') == 1
    (tmp_path / 'reply').write_bytes(b'{"pages":1}'.ljust(1025))
    with pytest.raises(DocumentError, match='output limit'):
        await sandbox.validate(b'pdf')
    (tmp_path / 'oversize').touch()
    with pytest.raises(DocumentError, match='output limit'):
        await sandbox._run(isolation._PROBE, 'check')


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
async def test_stop_removes_container_and_staging(sandbox, tmp_path, cancel, monkeypatch):
    reaping = asyncio.Event()
    resume = asyncio.Event()
    reaped = asyncio.Event()

    async def reap(process):
        reaping.set()
        await resume.wait()
        await worker._reap(process)
        reaped.set()

    if cancel:
        monkeypatch.setattr(isolation, '_reap', reap)
    (tmp_path / 'hang').touch()
    launcher = replace(sandbox, limits=Limits(seconds=10 if cancel else 1))
    task = asyncio.create_task(launcher.validate(b'pdf'))
    if cancel:
        async with asyncio.timeout(5):
            while not (tmp_path / 'active').exists():
                await asyncio.sleep(0.01)
        task.cancel()
        await asyncio.wait_for(reaping.wait(), timeout=5)
        task.cancel()
        resume.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert reaped.is_set()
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
    with pytest.raises(DocumentError) as trusted:
        queue.complete(lease)
    assert trusted.value.code == Failure.CONTAINMENT
    with pytest.raises(DocumentError) as other_image:
        queue._complete(lease, contained_profile=replace(sandbox, image='b' * 64).profile)
    assert other_image.value.code == Failure.CONTAINMENT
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


@pytest.mark.skipif(not os.getenv('LUMEN_TEST_TESSERACT'), reason='Requires English Tesseract in the parser image')
async def test_linux_ocr(podman, english_scan):
    page = await podman.read_page(english_scan, 'doc', 'version', 'extraction', 1)
    assert page.status == 'needs_ocr'
    result = await ocr.recognize(english_scan, page, 'eng', podman)
    assert result.resolve('Glacier').ocr_confidence > 0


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
    assert subprocess.run([launcher.executable, 'container', 'exists', name], check=False, timeout=10).returncode == 1
