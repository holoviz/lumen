"""Bound the lifetime and output of a fresh PDFium process per uncached page."""

import asyncio
import json
import sys

from asyncio.subprocess import DEVNULL, PIPE
from contextlib import suppress
from pathlib import Path

from .coords import PageGeometry, box, quad
from .models import DocumentError, Page

_HELPER = Path(__file__).parent / 'extractors' / 'pdf.py'
_TIMEOUT = 60
_MAX_OUTPUT = 8 * 1024 * 1024
_ERRORS = {
    'missing_extra': 'Install lumen[docs] to read PDF pages.',
    'encrypted': 'Encrypted PDFs are not supported.',
    'empty': 'PDF has no pages.',
    'corrupt': 'Cannot read this PDF. It may be damaged or incomplete.',
    'page_limit': 'PDF exceeds 500 pages.',
    'output_limit': 'Page exceeds the extraction output limit.',
    'memory_limit': 'PDF extraction exceeded the available memory.',
    'invalid_page': 'Page number outside document.',
    'unmappable': 'Page contains glyphs without a reliable Unicode mapping.',
}


async def _reap(process):
    # The transport may pause reading a full pipe, which also stalls wait().
    while await process.stdout.read(65536):
        pass
    await process.wait()


async def _run(data: bytes, number: int) -> bytes:
    # -I also keeps the app, its startup script and PYTHONPATH out of the helper.
    process = await asyncio.create_subprocess_exec(
        sys.executable, '-I', str(_HELPER), str(number), stdin=PIPE, stdout=PIPE,
        stderr=DEVNULL, env={}, cwd=_HELPER.parent,
    )
    try:
        async with asyncio.timeout(_TIMEOUT):
            process.stdin.write(data)
            process.stdin.close()
            try:
                await process.stdout.readexactly(_MAX_OUTPUT + 1)
            except asyncio.IncompleteReadError as exc:
                if await process.wait():
                    raise DocumentError('parser_failed', 'PDF helper exited unexpectedly.') from None
                return exc.partial
            raise DocumentError('output_limit', _ERRORS['output_limit'])
    except TimeoutError:
        raise DocumentError('timeout', 'PDF extraction timed out.') from None
    finally:
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.kill()
            # A second cancellation must not release the library lock before the helper exits.
            cleanup = asyncio.create_task(_reap(process))
            cancelled = False
            while not cleanup.done():
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    cancelled = True
            if cancelled:
                raise asyncio.CancelledError


def _decode(payload, document_id, version, extraction_id, number):
    try:
        result = json.loads(payload)
        if 'error' in result:
            code = result['error']
            raise DocumentError(code, _ERRORS[code])
        geometry = PageGeometry(
            box(result['media_box']), box(result['crop_box']), result['rotation'], result['user_unit'],
        )
        text, boxes = result['text'], result['boxes']
        if len(text) != len(boxes) or result['status'] not in ('ok', 'empty', 'needs_ocr'):
            raise ValueError('Invalid glyph data.')
        return Page(
            document_id, version, extraction_id, number, result['page_count'], geometry,
            result['status'], text, tuple(None if b is None else quad(b) for b in boxes),
        )
    except (ValueError, KeyError, TypeError, OverflowError) as exc:
        raise DocumentError('corrupt', _ERRORS['corrupt']) from exc


async def read_page(data: bytes, document_id: str, version: str, extraction_id: str, number: int) -> Page:
    payload = await _run(data, number)
    return await asyncio.to_thread(_decode, payload, document_id, version, extraction_id, number)
