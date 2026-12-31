"""One rootless Podman container per hosted parser invocation."""

from __future__ import annotations

import asyncio
import math
import os
import re
import runpy
import subprocess
import sys
import tempfile

from asyncio.subprocess import DEVNULL, PIPE
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

if __name__ == '__main__':
    import resource
else:
    from .extractors.base import OFFICE_HINT
    from .jobs import HOSTED_PROFILE, TABLES_HINT
    from .models import DocumentError, Page
    from .worker import (
        PARSER_SLOTS, Limits, _collect, _decode, _finish_cleanup, _page_count,
        _reap, _table_args,
    )

_SANDBOX_ERROR = 125  # Podman's exit status for a runtime failure.
_PROBE = b'lumen-podman-v1'
_READY = _PROBE + b':text'  # Older images echo the probe without checking the text reader.
_PROCESSES = 16
_FILES = 64
_SCRATCH = 64 * 1024**2


def _check_profile(memory, seconds, host_net):
    cgroup = Path('/sys/fs/cgroup')
    quota, period = map(int, (cgroup / 'cpu.max').read_text().split())
    scratch = os.statvfs('/tmp')
    required = os.ST_NOEXEC | os.ST_NOSUID | os.ST_NODEV
    status = dict(line.split(':', 1) for line in Path('/proc/self/status').read_text().splitlines())
    if not (
        os.geteuid() != 0 and os.getpid() == 1 and
        int(status['NoNewPrivs']) == 1 and int(status['CapEff'], 16) == 0 and int(status['Seccomp']) == 2 and
        os.stat('/proc/self/ns/net').st_ino != host_net and
        all(line.split(':')[0].strip() == 'lo' for line in Path('/proc/net/dev').read_text().splitlines()[2:]) and
        os.statvfs('/').f_flag & os.ST_RDONLY and os.statvfs('/input').f_flag & os.ST_RDONLY and
        scratch.f_flag & required == required and not scratch.f_flag & os.ST_RDONLY and
        0 < scratch.f_blocks * scratch.f_frsize <= _SCRATCH and
        0 < int((cgroup / 'memory.max').read_text()) <= memory and
        int((cgroup / 'memory.swap.max').read_text()) == 0 and
        0 < int((cgroup / 'pids.max').read_text()) <= _PROCESSES and 0 < quota <= period and
        0 < resource.getrlimit(resource.RLIMIT_NOFILE)[1] <= _FILES and
        0 < resource.getrlimit(resource.RLIMIT_CPU)[1] <= seconds and
        0 < resource.getrlimit(resource.RLIMIT_FSIZE)[1] <= _SCRATCH
    ):
        sys.exit(_SANDBOX_ERROR)
    mounts = {}
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        mount = line.split()[4]
        mounts[mount] = line.split(' - ')[1].split()[0]
        if mount in ('/', '/input', '/tmp', '/run/.containerenv'):
            continue
        if mount.split('/')[1] not in ('proc', 'sys', 'dev'):
            sys.exit(_SANDBOX_ERROR)
    if mounts.get('/tmp') != 'tmpfs' or '/input' not in mounts or '/dev/shm' in mounts:
        sys.exit(_SANDBOX_ERROR)
    for fd in os.listdir('/proc/self/fd'):
        if int(fd) > 2 and os.path.islink(f'/proc/self/fd/{fd}'):
            sys.exit(_SANDBOX_ERROR)


def _inside():
    """Check effective restrictions in the image before handing stdin to the parser."""
    try:
        memory, seconds, host_net = map(int, sys.argv[1:4])
        operation = sys.argv[4]
        _check_profile(memory, seconds, host_net)
        os.environ.clear()
        with open('/input', 'rb') as source:
            os.dup2(source.fileno(), 0)
    except (OSError, ValueError, KeyError, IndexError):
        sys.exit(_SANDBOX_ERROR)
    if operation == 'check':
        import pypdf
        import pypdfium2

        if not (pypdf.PdfReader and pypdfium2.PdfDocument and sys.stdin.buffer.read() == _PROBE):
            sys.exit(_SANDBOX_ERROR)
        checks = set(sys.argv[5:])
        if not checks <= {'tables', 'office'}:
            sys.exit(_SANDBOX_ERROR)
        if 'tables' in checks:
            try:
                import pdfplumber

                if not callable(pdfplumber.open):
                    sys.exit(_SANDBOX_ERROR)
                runpy.run_path('/opt/parser/pdf_tables.py')
            except (ImportError, OSError):
                sys.stdout.buffer.write(b'missing_tables' if len(checks) > 1 else b'missing_extra')
                return
        if 'office' in checks:
            try:
                import docx
                import openpyxl
                import pptx

                if not (callable(docx.Document) and callable(pptx.Presentation) and callable(openpyxl.load_workbook)):
                    sys.exit(_SANDBOX_ERROR)
                runpy.run_path('/opt/parser/archives.py')
                runpy.run_path('/opt/parser/office.py')
            except (ImportError, OSError):
                sys.stdout.buffer.write(b'missing_office' if len(checks) > 1 else b'missing_extra')
                return
        try:
            runpy.run_path('/opt/parser/limits.py')
            runpy.run_path('/opt/parser/text.py')
        except (ImportError, OSError):
            sys.stdout.buffer.write(b'missing_text')
            return
        sys.stdout.buffer.write(_READY)
        return
    if operation not in ('validate', 'page', 'ocr', 'tables', 'text', 'office'):
        sys.exit(_SANDBOX_ERROR)
    script = {'tables': 'pdf_tables', 'ocr': 'ocr', 'text': 'text', 'office': 'office'}.get(operation, 'pdf')
    helper = f'/opt/parser/{script}.py'
    sys.argv = [helper, *sys.argv[4:]]
    runpy.run_path(helper, run_name='__main__')


if __name__ == '__main__':
    _inside()
    sys.exit()


def _host(executable):
    if (
        sys.platform != 'linux' or os.geteuid() == 0 or
        not executable.is_absolute() or not executable.is_file() or not os.access(executable, os.X_OK)
    ):
        raise DocumentError('containment_required', 'Configure an absolute path to rootless Podman on Linux.')
    env = {
        'PATH': '/usr/bin:/bin', 'HOME': str(Path.home()),
        'XDG_RUNTIME_DIR': f'/run/user/{os.geteuid()}',
    }
    return [executable, '--remote=false'], env, Path('/tmp'), os.stat('/proc/self/ns/net').st_ino


@dataclass(frozen=True, slots=True)
class PodmanLauncher:
    """Pin a locally installed parser image by its full Podman image ID."""

    image: str
    executable: str | os.PathLike[str] = Path('/usr/bin/podman')
    limits: Limits = field(default_factory=Limits)

    def __post_init__(self):
        if not isinstance(self.image, str) or not re.fullmatch('[a-f0-9]{64}', self.image):
            raise DocumentError('containment_required', 'Specify a full local parser image ID, not a tag.')
        try:
            executable = Path(self.executable)
        except TypeError as exc:
            raise DocumentError('containment_required', 'Specify a path to the Podman executable.') from exc
        object.__setattr__(self, 'executable', executable)
        if not isinstance(self.limits, Limits):
            raise TypeError('Specify a Limits instance.')

    @property
    def profile(self) -> str:
        return f'{HOSTED_PROFILE}{self.image}'

    def _create(self, name, path, network, operation, args):
        limits = self.limits
        seconds = math.ceil(limits.seconds)
        return [
            'create', f'--name={name}', '--pull=never', '--network=none', '--pid=private', '--ipc=none',
            '--no-hosts', '--no-hostname', '--dns=none', '--http-proxy=false', '--unsetenv-all',
            '--cap-drop=ALL', '--security-opt=no-new-privileges', '--user=65534:65534',
            '--read-only', '--read-only-tmpfs=false', '--image-volume=ignore', '--log-driver=none',
            f'--volume={path}:/input:ro,Z', f'--tmpfs=/tmp:rw,noexec,nosuid,nodev,size={_SCRATCH},mode=1777',
            '--workdir=/tmp', '--cgroupns=private', '--cpus=1', f'--pids-limit={_PROCESSES}',
            f'--memory={limits.rss}', f'--memory-swap={limits.rss}', f'--timeout={seconds}',
            f'--ulimit=nofile={_FILES}:{_FILES}', f'--ulimit=cpu={seconds}:{seconds}',
            f'--ulimit=fsize={_SCRATCH}:{_SCRATCH}', '--ulimit=core=0:0',
            '--entrypoint=/usr/local/bin/python', self.image, '-I', '-B', '/opt/parser/isolation.py',
            str(limits.rss), str(seconds), str(network), operation, *map(str, args),
        ]

    async def _run(self, data, operation, *args):
        limits = self.limits
        if operation != 'check' and len(data) > limits.max_bytes:
            raise DocumentError('limit', 'Input exceeds the worker byte limit.')
        try:
            command, env, root, network = _host(self.executable)
        except OSError as exc:
            raise DocumentError('containment_required', 'Cannot inspect the Linux parser host.') from exc
        name = f'lumen-parser-{uuid4().hex}'
        options = dict(stdin=DEVNULL, stderr=DEVNULL, close_fds=True, env=env, cwd=root)

        def control(*arguments):
            subprocess.run([*command, *arguments], **options, stdout=DEVNULL, check=True, timeout=15)

        def prepare():
            path = Path(directory.name) / 'input'
            path.write_bytes(data)
            path.chmod(0o444)  # Only the file is mounted, inside a private 0700 host directory.
            control(*self._create(name, path, network, operation, args))

        async def remove():
            # Never race rm against a still-running create, even if the caller cancelled twice.
            await asyncio.gather(create, return_exceptions=True)
            process = None
            try:
                if spawn is not None:
                    process = await spawn
                    if process.returncode is None:
                        with suppress(ProcessLookupError):
                            process.kill()
            finally:
                # Stop the whole container before waiting for EOF on the attach pipe.
                try:
                    await asyncio.to_thread(control, 'rm', '--force', '--ignore', '--time=0', name)
                finally:
                    if process is not None:
                        await _reap(process)

        async def cleanup():
            try:
                await remove()
            finally:
                await asyncio.to_thread(directory.cleanup)

        try:
            directory = tempfile.TemporaryDirectory(prefix='lumen-parser-', dir=root)
            spawn = None
            create = asyncio.create_task(asyncio.to_thread(prepare))
            try:
                async with asyncio.timeout(limits.seconds):
                    await asyncio.shield(create)
                    spawn = asyncio.create_task(asyncio.create_subprocess_exec(
                        *command, 'start', '--attach', name, **options, stdout=PIPE,
                    ))
                    process = await asyncio.shield(spawn)
                    bound = limits.output if operation in ('page', 'ocr', 'tables', 'text', 'office') else min(limits.output, 1024)
                    try:
                        return await _collect(process, bound)
                    except DocumentError as exc:
                        if exc.code == 'parser_failed' and process.returncode == _SANDBOX_ERROR:
                            raise DocumentError(
                                'containment_required', 'Contained parser failed its sandbox checks.',
                            ) from exc
                        raise
            finally:
                await _finish_cleanup(cleanup())
        except TimeoutError:
            raise DocumentError('timeout', 'Contained parser timed out.') from None
        except (OSError, subprocess.SubprocessError):
            raise DocumentError('containment_required', 'Cannot run or remove the rootless Podman parser.') from None

    async def check(self, *, tables: bool = False, office: bool = False) -> None:
        """Exercise the complete profile without exposing any document bytes."""
        message = 'Hosted ingestion disabled. Check rootless Podman, the parser image, mounts and cgroup v2 limits.'
        checks = [name for name, enabled in (('tables', tables), ('office', office)) if enabled]
        try:
            result = await self._run(_PROBE, 'check', *checks)
        except DocumentError as exc:
            raise DocumentError('containment_required', message) from exc
        if result == b'missing_tables' or (tables and not office and result == b'missing_extra'):
            raise DocumentError('missing_extra', f'{TABLES_HINT} Include pdf_tables.py in the parser image.')
        if result == b'missing_office' or (office and not tables and result == b'missing_extra'):
            raise DocumentError('missing_extra', f'{OFFICE_HINT} Include archives.py and office.py in the parser image.')
        if (tables or office) and result == b'missing_extra':
            raise DocumentError('missing_extra', f'{TABLES_HINT} {OFFICE_HINT}')
        if result in (_PROBE, b'missing_text'):
            raise DocumentError('missing_extra', 'Rebuild the parser image with the text reader, lxml and markdown-it-py.')
        if result != _READY:
            raise DocumentError('containment_required', message)

    async def validate(self, data: bytes) -> int:
        limits = self.limits
        payload = await self._run(data, 'validate', limits.pages, limits.pixels, limits.rss)
        return _page_count(payload, limits)

    async def read_text(self, data: bytes, reader: str) -> bytes:
        async with PARSER_SLOTS.acquire(self.limits.seconds):
            return await self._run(data, 'text', reader, self.limits.rss, math.ceil(self.limits.seconds))

    async def read_office(self, data: bytes, reader: str) -> bytes:
        async with PARSER_SLOTS.acquire(self.limits.seconds):
            return await self._run(data, 'office', reader, self.limits.rss, math.ceil(self.limits.seconds))

    async def detect_tables(self, data: bytes, numbers: list[int]) -> bytes:
        args = _table_args(numbers, self.limits)
        async with PARSER_SLOTS.acquire(self.limits.seconds):
            return await self._run(data, *args, math.ceil(self.limits.seconds))

    async def read_page(
        self, data: bytes, document_id: str, version: str, extraction_id: str, number: int,
    ) -> Page:
        if type(number) is not int or not 1 <= number <= self.limits.pages:
            raise DocumentError('invalid_page', 'Page number outside document.')
        payload = await self._run(data, 'page', number)
        return await asyncio.to_thread(_decode, payload, document_id, version, extraction_id, number, self.limits)
