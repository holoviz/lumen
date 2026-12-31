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
from pathlib import Path
from typing import TYPE_CHECKING

from .connectors.local import MAX_BYTES
from .coords import PageGeometry, box
from .extractors.base import parser_result
from .extractors.pdf import (
    MAX_BATCH, MAX_CHARS, MAX_LAYOUT, TABLE_BATCH,
)
from .jobs import JobQueue, Lease
from .models import DocumentError, LayoutSpan, Page

if TYPE_CHECKING:
    from .isolation import PodmanLauncher

_HELPER = Path(__file__).parent / 'extractors' / 'pdf.py'
_VALIDATOR = _HELPER
_TIMEOUT = 60
_MAX_OUTPUT = 8 * 1024 * 1024
_ERRORS = {
    'missing_extra': 'Install lumen[docs] to read PDF pages.',
    'limit': 'Too many page elements for table detection.',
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


_PAGE_SIZE = os.sysconf('SC_PAGE_SIZE') if sys.platform == 'linux' else 0


def _rss_ps(pid):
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


def _rss(pid):
    if sys.platform != 'linux':
        return _rss_ps(pid)
    try:
        seen = set()
        stack = [pid]
        total = 0
        alive = False
        while stack:
            p = stack.pop()
            if p in seen:
                continue
            seen.add(p)
            try:
                with open(f'/proc/{p}/statm', 'rb') as stream:
                    total += int(stream.read().split()[1]) * _PAGE_SIZE
                alive = True
            except FileNotFoundError:
                continue
            try:
                with os.scandir(f'/proc/{p}/task') as tasks:
                    for entry in tasks:
                        try:
                            with open(f'{entry.path}/children', 'rb') as children:
                                for tok in children.read().split():
                                    stack.append(int(tok))
                        except FileNotFoundError:
                            if os.path.exists(f'{entry.path}/stat'):
                                # The thread is alive but this kernel or mount hides children.
                                return _rss_ps(pid)
                            continue
            except FileNotFoundError:
                continue
        if alive:
            return total
        try:
            os.killpg(pid, 0)
        except ProcessLookupError:
            return 0
        except OSError:
            return _rss_ps(pid)
        return _rss_ps(pid)
    except (OSError, ValueError, IndexError):
        return _rss_ps(pid)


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


async def _run(data: bytes, number: int | str, *regions: str) -> bytes:
    limits = Limits(output=_MAX_OUTPUT, seconds=_TIMEOUT)
    return await _parse(data, _HELPER, ('page', number, *regions, limits.pixels, limits.rss), limits)


def _result(payload, fields, optional=frozenset()):
    result = parser_result(payload.decode('utf-8'))
    if result.keys() == {'error'}:
        code = result['error']
        raise DocumentError(code, _ERRORS[code])
    if result.keys() - optional != fields:
        raise ValueError('Unexpected fields.')
    return result


def _bounds(values):
    if not isinstance(values, list) or not all(type(v) in (float, int) for v in values):
        raise ValueError('Invalid rectangle.')
    return box(values)


def _layout(spans, text):
    if not isinstance(spans, list) or len(spans) > MAX_LAYOUT:
        raise ValueError('Invalid page layout.')
    last = 0
    for start, end, kind, region in spans:
        if (
            type(start) is not int or type(end) is not int or not last <= start < end <= len(text) or
            kind not in ('header', 'footer', 'table', 'caption') or
            (kind in ('header', 'footer') and region is not None) or (kind == 'table' and region is None) or
            (start and not text.endswith('\r\n', 0, start)) or (end < len(text) and not text.startswith('\r\n', end)) or
            '\r' in text[start:end] or '\n' in text[start:end]
        ):
            raise ValueError('Invalid page layout span.')
        yield LayoutSpan(start, end, kind, None if region is None else _bounds(region))
        last = end


def _decode(payload, document_id, version, extraction_id, number, limits=None):
    if limits is None:
        limits = Limits()
    try:
        # Bound JSON object allocation too. Each glyph has at most four coordinates and a text character.
        if payload.count(b',') > 5 * MAX_CHARS + 32:
            raise ValueError('Too many page elements.')
        result = _result(payload, {
            'media_box', 'crop_box', 'rotation', 'user_unit', 'text', 'boxes', 'status', 'page_count',
        }, optional={'layout', 'ocr_reason'})
        rotation, unit, count = result['rotation'], result['user_unit'], result['page_count']
        if (
            type(count) is not int or not 1 <= number <= count <= limits.pages or
            type(rotation) is not int or type(unit) not in (int, float)
        ):
            raise ValueError('Invalid page metadata.')
        geometry = PageGeometry(_bounds(result['media_box']), _bounds(result['crop_box']), rotation, unit)
        text, boxes, status = result['text'], result['boxes'], result['status']
        reason = result.get('ocr_reason')
        if (
            not isinstance(text, str) or not isinstance(boxes, list) or
            len(text) != len(boxes) or len(text) > MAX_CHARS or
            status not in ('ok', 'empty', 'needs_ocr') or
            (status == 'ok' and not text.strip()) or (status == 'empty' and text) or
            (reason is not None and (status != 'needs_ocr' or reason not in ('image', 'encoding'))) or
            (status == 'needs_ocr' and text and (reason != 'image' or len(text.strip()) > 64))
        ):
            raise ValueError('Invalid glyph data.')
        text.encode('utf-8')  # Reject unpaired surrogates before caching or indexing.
        isfinite = math.isfinite
        quads = []
        append = quads.append
        for b in boxes:
            if b is None:
                append(None)
                continue
            if type(b) is not list or len(b) != 4:
                raise ValueError('Invalid rectangle.')
            l, bot, r, t = b
            if (
                (type(l) is not float and type(l) is not int) or
                (type(bot) is not float and type(bot) is not int) or
                (type(r) is not float and type(r) is not int) or
                (type(t) is not float and type(t) is not int) or
                not (isfinite(l) and isfinite(bot) and isfinite(r) and isfinite(t)) or
                l > r or bot > t
            ):
                raise ValueError('Invalid rectangle.')
            append(((l, t), (r, t), (r, bot), (l, bot)))
        return Page(
            document_id, version, extraction_id, number, count, geometry,
            status, text, tuple(quads),
            tuple(_layout(result.get('layout', []), text)), ocr_reason=reason,
        )
    except (ValueError, KeyError, TypeError, OverflowError, RecursionError) as exc:
        raise DocumentError('corrupt', _ERRORS['corrupt']) from exc


async def read_page(
    data: bytes, document_id: str, version: str, extraction_id: str, number: int, *, table_regions=(),
) -> Page:
    """Use unrotated PDF boxes for table boundaries supplied by a trusted extractor."""
    if type(number) is not int or number < 1:
        raise ValueError('Provide a positive page number.')
    if table_regions:
        if len(table_regions) > MAX_LAYOUT:
            raise ValueError('Too many table regions.')
        tables = json.dumps([_bounds(list(region)) for region in table_regions], allow_nan=False)
        payload = await _run(data, number, '--tables', tables)
    else:
        payload = await _run(data, number)
    return await asyncio.to_thread(_decode, payload, document_id, version, extraction_id, number)


def _decode_batch(lines, document_id, version, extraction_id, numbers):
    return [_decode(line, document_id, version, extraction_id, n) for n, line in zip(numbers, lines, strict=True)]


async def _read_first_batch(data, document_id, version, extraction_id, limit):
    limits = Limits(output=_MAX_OUTPUT, seconds=_TIMEOUT)
    try:
        payload = await _parse(
            data, _HELPER, ('pages', 1, limit, limits.pages, limits.pixels, limits.rss), limits,
        )
    except DocumentError as exc:
        if exc.code != 'output_limit' or limit == 1:
            raise
        return await _read_first_batch(data, document_id, version, extraction_id, max(1, limit // 2))
    lines = payload.splitlines()
    if not lines or len(lines) > limit:
        raise DocumentError('corrupt', _ERRORS['corrupt'])
    if len(lines) == 1:
        page = await asyncio.to_thread(_decode, lines[0], document_id, version, extraction_id, 1)
        if limit > 1 and page.page_count > 1:
            raise DocumentError('corrupt', _ERRORS['corrupt'])
        return [page]
    numbers = list(range(1, len(lines) + 1))
    pages = await asyncio.to_thread(_decode_batch, lines, document_id, version, extraction_id, numbers)
    expected = min(pages[0].page_count, limit)
    if len(pages) != expected:
        raise DocumentError('corrupt', _ERRORS['corrupt'])
    return pages


async def read_pages(data, document_id, version, extraction_id, numbers=None):
    """Share an isolated open, but never increase a parser's output allowance."""
    if numbers is None:
        return await _read_first_batch(data, document_id, version, extraction_id, MAX_BATCH)
    if not 1 <= len(numbers) <= MAX_BATCH or any(type(n) is not int or n < 1 for n in numbers):
        raise ValueError('Invalid PDF page batch.')
    try:
        payload = await _run(data, json.dumps(numbers))
    except DocumentError as exc:
        if exc.code != 'output_limit' or len(numbers) == 1:
            raise
        pages = []
        for half in (numbers[:len(numbers) // 2], numbers[len(numbers) // 2:]):
            if len(half) == 1:
                pages.append(await read_page(data, document_id, version, extraction_id, half[0]))
            else:
                pages.extend(await read_pages(data, document_id, version, extraction_id, half))
        return pages
    lines = payload.splitlines()
    if len(lines) == 1 and len(numbers) > 1:
        # A document-level refusal precedes the individual page responses.
        await asyncio.to_thread(_decode, lines[0], document_id, version, extraction_id, numbers[0])
    if len(lines) != len(numbers):
        raise DocumentError('corrupt', _ERRORS['corrupt'])
    return await asyncio.to_thread(_decode_batch, lines, document_id, version, extraction_id, numbers)


def _table_args(numbers, limits):
    if not 1 <= len(numbers) <= TABLE_BATCH or any(type(n) is not int or not 1 <= n <= limits.pages for n in numbers):
        raise DocumentError('invalid_page', _ERRORS['invalid_page'])
    return 'tables', json.dumps(numbers), limits.rss


async def read_text(data: bytes, reader: str) -> bytes:
    limits = Limits()
    return await _parse(data, _HELPER.with_name('text.py'), ('text', reader, limits.rss), limits)


async def read_office(data: bytes, reader: str) -> bytes:
    limits = Limits()
    return await _parse(data, _HELPER.with_name('office.py'), ('office', reader, limits.rss), limits)


async def detect_tables(data: bytes, numbers: list[int], limits: Limits) -> bytes:
    helper = _HELPER.with_name('pdf_tables.py')
    return await _parse(data, helper, _table_args(numbers, limits), limits)


def table_result(payload):
    try:
        if len(payload) > 1024 * 1024 or payload.count(b',') > 65536:
            raise ValueError('Too many table elements.')
        return _result(payload, {'method', 'grids'})
    except (ValueError, KeyError, TypeError, RecursionError, OverflowError) as exc:
        raise DocumentError('invalid_grid', 'Invalid table result.') from exc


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
        payload = await _parse(data, _VALIDATOR, ('validate', limits.pages, limits.pixels, limits.rss), limits)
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
