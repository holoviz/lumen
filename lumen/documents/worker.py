"""Run document jobs and validate parser output before importing it."""

from __future__ import annotations

import asyncio
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

from asyncio.subprocess import DEVNULL, PIPE
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .isolation import PodmanLauncher

if __name__ != '__main__':
    from .connectors.local import MAX_BYTES
    from .coords import PageGeometry, box, quad
    from .extractors.pdf import MAX_CHARS
    from .jobs import JobQueue, Lease
    from .models import DocumentError, Page

_HELPER = Path(__file__).parent / 'extractors' / 'pdf.py'
_VALIDATOR = Path(__file__).resolve()
_TIMEOUT = 60
_MAX_OUTPUT = 8 * 1024 * 1024
_ERRORS = {
    'missing_extra': 'Install lumen[docs] to read PDF pages.',
    'encrypted': 'Encrypted PDFs are not supported.',
    'empty': 'PDF has no pages.',
    'corrupt': 'Cannot read this PDF. It may be damaged or incomplete.',
    'page_limit': 'PDF exceeds the configured page limit.',
    'pixel_limit': 'Page exceeds the configured pixel limit.',
    'output_limit': 'Page exceeds the extraction output limit.',
    'memory_limit': 'PDF extraction exceeded the available memory.',
    'invalid_page': 'Page number outside document.',
    'unmappable': 'Page contains glyphs without a reliable Unicode mapping.',
}


def _validate_pdf(max_pages, max_pixels):
    """Child only. Check the claimed count before walking the page tree or opening pages."""
    try:
        import pypdfium2 as pdfium

        from pypdf import PdfReader
        from pypdf.errors import DependencyError, PyPdfError
        from pypdfium2 import raw
    except ImportError:
        return {'error': 'missing_extra'}

    data = sys.stdin.buffer.read()
    if b'%%EOF' not in data[-1024:]:
        return {'error': 'corrupt'}
    try:
        reader = PdfReader(BytesIO(data), strict=False)
        if reader.is_encrypted:
            return {'error': 'encrypted'}
        pages = reader.root_object['/Pages']
        count = pages['/Count']
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            return {'error': 'corrupt'}
        if not count:
            return {'error': 'corrupt' if pages['/Kids'] else 'empty'}
        if count > max_pages:
            return {'error': 'page_limit'}
        with pdfium.PdfDocument(data) as document:
            if len(document) != count or len(reader.pages) != count:
                return {'error': 'corrupt'}
            for i, page in enumerate(reader.pages):
                unit = float(page.user_unit)
                width, height = document.get_page_size(i)
                if not all(math.isfinite(v) and v > 0 for v in (unit, width, height)):
                    return {'error': 'corrupt'}
                if math.ceil(width * unit) * math.ceil(height * unit) > max_pixels:
                    return {'error': 'pixel_limit'}
        return {'pages': count}
    except DependencyError:
        return {'error': 'encrypted'}
    except pdfium.PdfiumError as exc:
        if exc.err_code in (raw.FPDF_ERR_PASSWORD, raw.FPDF_ERR_SECURITY):
            return {'error': 'encrypted'}
        return {'error': 'corrupt'}
    except (PyPdfError, ValueError, OverflowError, TypeError, IndexError, KeyError, RecursionError):
        return {'error': 'corrupt'}


if __name__ == '__main__':
    import importlib.util
    import resource

    # The validator runs isolated from the package, so load the page reader's limits by path.
    # A parser image may install both helpers side by side.
    here = Path(__file__).parent
    path = next(p for p in (here / 'extractors' / 'pdf.py', here / 'pdf.py') if p.exists())
    spec = importlib.util.spec_from_file_location('_lumen_pdf', path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    pages, pixels, memory, *seconds = map(int, sys.argv[1:])
    try:
        helper.limit_resources(resource, memory, *seconds)
        result = _validate_pdf(pages, pixels)
        if helper.peak_memory(resource) > memory:
            result = {'error': 'memory_limit'}
        sys.stdout.write(json.dumps(result))
    except MemoryError:
        sys.stdout.write('{"error":"memory_limit"}')
    sys.exit()


@dataclass(frozen=True, slots=True)
class Limits:
    max_bytes: int = MAX_BYTES
    pages: int = 500
    pixels: int = 40_000_000
    rss: int = 512 * 1024**2
    output: int = _MAX_OUTPUT
    seconds: float = _TIMEOUT

    def __post_init__(self):
        sizes = (self.max_bytes, self.pages, self.pixels, self.rss, self.output)
        if (
            any(type(n) is not int or n <= 0 for n in sizes) or
            isinstance(self.seconds, bool) or not math.isfinite(self.seconds) or self.seconds <= 0
        ):
            raise ValueError('Specify positive parser limits.')
        if self.pages > 500:
            raise ValueError('The page reader supports at most 500 pages.')


async def _finish_cleanup(cleanup):
    # A second cancellation must not release a slot before its parser exits.
    task = asyncio.create_task(cleanup)
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
    task.result()
    if cancelled:
        raise asyncio.CancelledError


def _rss(pid):
    # The new session and process group both have the child's PID. ps reports KiB.
    try:
        ps = shutil.which('ps') or '/bin/ps'
        result = subprocess.run(
            [ps, '-g', str(pid), '-o', 'rss='], stdout=PIPE, stderr=DEVNULL, env={}, timeout=2, check=False,
        )
        if result.returncode != 1:  # ps returns 1 when the group has exited.
            result.check_returncode()
        return sum(map(int, result.stdout.split())) * 1024
    except (OSError, subprocess.SubprocessError, ValueError):
        raise DocumentError('parser_failed', 'Cannot monitor parser memory.') from None


async def _reap(process):
    # The transport may pause reading a full pipe, which also stalls wait().
    while await process.stdout.read(65536):
        pass
    await process.wait()


class ParserSlots:
    """Bound concurrent helper processes across every event loop and session in this process."""

    def __init__(self, slots: int):
        if type(slots) is not int or slots < 1:
            raise ValueError('Specify a positive number of parser slots.')
        self._free = threading.BoundedSemaphore(slots)

    @asynccontextmanager
    async def acquire(self, seconds: float):
        # Poll rather than block a thread, so a cancelled wait never takes a slot later.
        deadline = time.monotonic() + seconds
        while not self._free.acquire(blocking=False):
            if time.monotonic() >= deadline:
                raise DocumentError('transient', 'Too many PDFs are being read. Try again shortly.')
            await asyncio.sleep(0.05)
        try:
            yield
        finally:
            self._free.release()


PARSER_SLOTS = ParserSlots(min(4, os.cpu_count() or 1))


async def _collect(process, limit):
    try:
        await process.stdout.readexactly(limit + 1)
    except asyncio.IncompleteReadError as exc:
        if await process.wait():
            raise DocumentError('parser_failed', 'PDF helper exited unexpectedly.') from None
        return exc.partial
    raise DocumentError('output_limit', _ERRORS['output_limit'])


async def _execute(data, helper, args, limits, scratch):
    spawn = asyncio.create_task(asyncio.create_subprocess_exec(
        sys.executable, '-I', str(helper), *map(str, args), stdin=PIPE, stdout=PIPE,
        stderr=DEVNULL, env={'TMPDIR': scratch}, cwd=scratch, start_new_session=True,
    ))
    output = None
    try:
        process = await asyncio.shield(spawn)
        process.stdin.write(data)
        process.stdin.close()
        output = asyncio.create_task(_collect(process, limits.output))
        await asyncio.wait([output], timeout=0.05)
        while not output.done():
            if await asyncio.to_thread(_rss, process.pid) > limits.rss:
                raise DocumentError('memory_limit', _ERRORS['memory_limit'])
            await asyncio.wait([output], timeout=0.1)
        return output.result()
    finally:
        async def cleanup():
            process = await spawn
            if output is not None:
                output.cancel()
                await asyncio.gather(output, return_exceptions=True)
            # A descendant can hold stdout open after both the leader and collector exit.
            if process.returncode is None or not process.stdout.at_eof():
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                await _reap(process)

        await _finish_cleanup(cleanup())


async def _parse(data, helper, args, limits):
    # The repository snapshot or queue read enforces its own byte limit before parsing.
    async with PARSER_SLOTS.acquire(limits.seconds):
        scratch = tempfile.TemporaryDirectory(prefix='lumen-parser-')
        try:
            async with asyncio.timeout(limits.seconds):
                return await _execute(data, helper, (*args, math.ceil(limits.seconds)), limits, scratch.name)
        except TimeoutError:
            raise DocumentError('timeout', 'PDF extraction timed out.') from None
        finally:
            await asyncio.to_thread(scratch.cleanup)


async def _run(data: bytes, number: int) -> bytes:
    limits = Limits(output=_MAX_OUTPUT, seconds=_TIMEOUT)
    return await _parse(data, _HELPER, (number, limits.pixels, limits.rss), limits)


def _result(payload, fields):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError('Duplicate field.')
        return obj

    result = json.loads(payload.decode('utf-8'), object_pairs_hook=unique)
    if not isinstance(result, dict):
        raise ValueError('Expected an object.')
    if result.keys() == {'error'}:
        code = result['error']
        raise DocumentError(code, _ERRORS[code])
    if result.keys() != fields:
        raise ValueError('Unexpected fields.')
    return result


def _bounds(values):
    if not isinstance(values, list) or not all(type(v) in (float, int) for v in values):
        raise ValueError('Invalid rectangle.')
    return box(values)


def _decode(payload, document_id, version, extraction_id, number, limits=None):
    if limits is None:
        limits = Limits()
    try:
        # Bound JSON object allocation too. Each glyph has at most four coordinates and a text character.
        if payload.count(b',') > 5 * MAX_CHARS + 32:
            raise ValueError('Too many page elements.')
        result = _result(payload, {
            'media_box', 'crop_box', 'rotation', 'user_unit', 'text', 'boxes', 'status', 'page_count',
        })
        rotation, unit, count = result['rotation'], result['user_unit'], result['page_count']
        if (
            type(count) is not int or not 1 <= number <= count <= limits.pages or
            type(rotation) is not int or type(unit) not in (int, float)
        ):
            raise ValueError('Invalid page metadata.')
        geometry = PageGeometry(_bounds(result['media_box']), _bounds(result['crop_box']), rotation, unit)
        text, boxes, status = result['text'], result['boxes'], result['status']
        if (
            not isinstance(text, str) or not isinstance(boxes, list) or
            len(text) != len(boxes) or len(text) > MAX_CHARS or
            status not in ('ok', 'empty', 'needs_ocr') or
            (not text.strip() if status == 'ok' else bool(text))
        ):
            raise ValueError('Invalid glyph data.')
        text.encode('utf-8')  # Reject unpaired surrogates before caching or indexing.
        return Page(
            document_id, version, extraction_id, number, count, geometry,
            status, text, tuple(None if b is None else quad(_bounds(b)) for b in boxes),
        )
    except (ValueError, KeyError, TypeError, OverflowError, RecursionError) as exc:
        raise DocumentError('corrupt', _ERRORS['corrupt']) from exc


async def read_page(data: bytes, document_id: str, version: str, extraction_id: str, number: int) -> Page:
    payload = await _run(data, number)
    return await asyncio.to_thread(_decode, payload, document_id, version, extraction_id, number)


def _page_count(payload, limits):
    try:
        count = _result(payload, {'pages'})['pages']
        if type(count) is int and 0 < count <= limits.pages:
            return count
        raise ValueError('Invalid page count.')
    except (TypeError, ValueError, KeyError, RecursionError) as exc:
        raise DocumentError('corrupt', _ERRORS['corrupt']) from exc


class DocumentWorker:
    """Start once per owner after fork. No browser, UI document or session owns this loop."""

    def __init__(
        self, queue: JobQueue, *, parsers=2, io=4, limits: Limits | None = None, poll=0.5,
        launcher: PodmanLauncher | None = None,
    ):
        if (
            any(type(n) is not int or n < 1 for n in (parsers, io)) or
            isinstance(poll, bool) or not math.isfinite(poll) or poll <= 0
        ):
            raise ValueError('Specify positive worker limits.')
        if launcher is not None:
            if limits is not None and limits != launcher.limits:
                raise ValueError('Set hosted parser limits on the launcher.')
            limits = launcher.limits
        self.launcher = launcher
        self.queue = queue
        self.limits = limits if limits is not None else Limits()
        self.poll = poll
        self.parsers = parsers
        self._io = asyncio.Semaphore(io)
        self._stop = asyncio.Event()
        self._task = None
        self._pid = os.getpid()

    async def _transfer(self, func, *args, **kwargs):
        # A cancelled await doesn't stop a thread. Keep its I/O permit until it finishes.
        async with self._io:
            task = asyncio.create_task(asyncio.to_thread(func, *args, **kwargs))
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                await asyncio.gather(task, return_exceptions=True)
                raise

    async def enqueue(self, target, source, *, title, profile, trusted=False, priority=0) -> str:
        """Refuse a mismatched trust profile before staging any bytes."""
        self._check_profile(trusted, profile)
        return await self._transfer(
            self.queue.enqueue, target, source, title=title, profile=profile, trusted=trusted,
            priority=priority, max_bytes=self.limits.max_bytes,
        )

    def _check_profile(self, trusted, profile):
        if self.launcher is None:
            if not trusted:
                raise DocumentError('containment_required', 'Untrusted PDFs require a supported sandbox launcher.')
        elif trusted or profile != self.launcher.profile:
            raise DocumentError('containment_required', 'Use the hosted parser profile without trusted=True.')

    async def _validate(self, lease: Lease):
        from .library import \
            DocumentLibrary  # library uses this module for on-demand reads

        self._check_profile(lease.trusted, lease.profile)
        if self.launcher is None and await asyncio.to_thread(DocumentLibrary.parser_profile) != lease.profile:
            raise DocumentError('changed', 'The installed parser profile changed.')
        limits = self.limits
        data = await self._transfer(self.queue.read, lease, limits.max_bytes)
        if self.launcher is not None:
            return await self.launcher.validate(data)
        payload = await _parse(data, _VALIDATOR, (limits.pages, limits.pixels, limits.rss), limits)
        return await asyncio.to_thread(_page_count, payload, limits)

    async def _process(self, lease):
        queue = self.queue
        parser = asyncio.create_task(self._validate(lease))
        stop = asyncio.create_task(self._stop.wait())
        try:
            while not parser.done():
                await asyncio.wait([parser, stop], timeout=queue.lease_seconds / 3, return_when=asyncio.FIRST_COMPLETED)
                if self._stop.is_set():
                    return
                if not parser.done():
                    await asyncio.to_thread(queue.heartbeat, lease)
            pages = parser.result()
            await asyncio.to_thread(queue.heartbeat, lease, counts=(pages, pages))
            if lease.trusted:
                await asyncio.to_thread(queue.complete, lease)
            else:
                await asyncio.to_thread(queue._complete, lease, contained_profile=self.launcher.profile)
        except Exception as exc:
            # Keep failures local to the job and never persist arbitrary exception text.
            try:
                await asyncio.to_thread(queue.fail, lease, exc)
            except DocumentError as lost:
                if lost.code != 'lease_expired':
                    raise
        finally:
            parser.cancel()
            stop.cancel()
            await asyncio.gather(parser, stop, return_exceptions=True)

    async def _slot(self, drain):
        while not self._stop.is_set():
            lease = await asyncio.to_thread(self.queue.claim)
            if lease is not None:
                await self._process(lease)
            elif drain:
                return
            else:
                with suppress(TimeoutError):
                    await asyncio.wait_for(self._stop.wait(), self.poll)

    async def _serve(self, drain):
        if self.launcher is not None:
            await self.launcher.check()
        async with asyncio.TaskGroup() as group:
            for _ in range(self.parsers):
                group.create_task(self._slot(drain))

    def _start(self, drain):
        if os.getpid() != self._pid or self._task is not None:
            raise RuntimeError('Construct after fork and stop the running worker first.')
        self._stop.clear()
        self._task = asyncio.create_task(self._serve(drain))
        return self._task

    def start(self) -> asyncio.Task:
        """Start polling in the current event loop. Supervise the returned task."""
        return self._start(False)

    async def stop(self) -> None:
        """Stop claiming, kill active parsers and leave unfinished leases for recovery."""
        self._stop.set()
        if self._task is not None:
            try:
                await self._task
            finally:
                self._task = None

    async def drain(self) -> None:
        """Run eligible jobs, without waiting for delayed retries or other workers."""
        task = self._start(True)
        try:
            await task
        finally:
            self._task = None
