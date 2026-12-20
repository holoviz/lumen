"""Local Tesseract TSV. Only the isolated helper opens a PDF or runs an executable."""

import asyncio
import math
import os
import re
import runpy
import shutil
import sys
import tempfile

from dataclasses import replace
from pathlib import Path

if __name__ == '__main__':
    import resource
else:
    from .. import worker
    from ..models import (
        DocumentError, OCRWord, Page, strip_hidden,
    )
    from .pdf import MAX_CHARS

MAX_PAGES = 25
MAX_PIXELS = 12_000_000
DPI = 216
_PROFILE = f':tesseract-tsv-v1-{DPI}:'
_LANGUAGE = re.compile('[a-z]{3}(?:_[a-z]{3,8})?')


def _main():
    _, _, number, language, executable, unit, pixels, memory, seconds = sys.argv
    pdf = runpy.run_path(str(Path(__file__).with_name('pdf.py')))
    pdf['limit_resources'](resource, int(memory), int(seconds), file_size=MAX_PIXELS + 128)
    if not _LANGUAGE.fullmatch(language) or not os.access(executable, os.X_OK):
        sys.stdout.write('ocr_missing')
        return

    import pypdfium2 as pdfium

    # Replace the helper rather than spawning children. Keep its process group,
    # resource limits and stdout budget. Only the page raster reaches Tesseract.
    with pdfium.PdfDocument(sys.stdin.buffer.read()) as doc, tempfile.TemporaryFile() as raster:
        page = doc[int(number) - 1]
        scale = DPI / 72 * float(unit)
        w, h = (math.ceil(n * scale) for n in page.get_size())
        if min(w, h) <= 0 or w * h > min(int(pixels), MAX_PIXELS):
            sys.stdout.write('pixel_limit')
            return
        bitmap = page.render(scale=scale, grayscale=True)
        raster.write(f'P5\n{w} {h}\n255\n'.encode())
        buffer = memoryview(bitmap.buffer).cast('B')
        for row in range(h):
            start = row * bitmap.stride
            raster.write(buffer[start:start + w])
        raster.seek(0)
        os.dup2(raster.fileno(), 0)
    os.execve(executable, [executable, 'stdin', 'stdout', '-l', language, '--dpi', str(DPI),
                           '-c', 'tessedit_create_tsv=1'], {'OMP_THREAD_LIMIT': '1'})


if __name__ == '__main__':
    _main()
    sys.exit()


def profile(base: str, language: str) -> str:
    if not isinstance(language, str) or not _LANGUAGE.fullmatch(language):
        raise ValueError('Specify one local Tesseract language code, e.g. eng.')
    return base + _PROFILE + language


def native_profile(current: str) -> str:
    native, sep, language = current.partition(_PROFILE)
    return native if sep and _LANGUAGE.fullmatch(language) else current


def matches(current, base):
    """A normal sync preserves manually recognized, otherwise unchanged documents."""
    return current == base or native_profile(current) == base


def _overlaps_native(quad, native):
    xs, ys = zip(*quad, strict=True)
    l, b, r, t = min(xs), min(ys), max(xs), max(ys)
    return any(x < r and y < t and right > l and top > b for (x, top), _, (right, y), _ in native)


def _decode(page: Page, payload: bytes, pixels: int) -> Page:
    if payload.strip() == b'ocr_missing':
        raise DocumentError('ocr_missing', 'Install Tesseract and the selected language pack locally.')
    if payload.strip() == b'pixel_limit':
        raise DocumentError('pixel_limit', 'Reduce the page dimensions and retry OCR.')
    if payload.count(b'\n') > MAX_CHARS:
        raise DocumentError('output_limit', 'Too many OCR rows.')
    lines = iter(payload.decode('utf-8').splitlines())
    if next(lines, '') != 'level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext':
        raise ValueError('Invalid TSV header.')
    header = next(lines, '').split('\t')
    if len(header) != 12 or header[:8] != ['1', '1', '0', '0', '0', '0', '0', '0']:
        raise ValueError('Expected one raster.')
    width, height = map(int, header[8:10])
    if min(width, height) <= 0 or width * height > pixels:
        raise ValueError('Invalid raster size.')
    if not page.geometry.matches_raster(width, height, DPI):
        raise ValueError('Raster does not match the page crop.')
    native = [q for c, q in zip(page.text, page.quads, strict=True) if q and not c.isspace()]
    text, quads, words = [page.text], list(page.quads), []
    previous = None
    for line in lines:
        fields = line.split('\t', 11)
        if len(fields) != 12 or fields[0] not in ('2', '3', '4', '5') or fields[1] != '1':
            raise ValueError('Invalid TSV row.')
        if fields[0] != '5':
            continue
        word = strip_hidden(fields[11]).strip()
        if not word:
            continue
        left, top, w, h = map(int, fields[6:10])
        confidence = float(fields[10])
        if not (0 <= confidence <= 100 and 0 <= left < left + w <= width and 0 <= top < top + h <= height
                and word.isprintable()):
            raise ValueError('Invalid OCR word.')
        # Tesseract returns TSV boxes in input pixels, undoing its internal deskew.
        quad = page.geometry.raster_quad(width, height, (left, top, left + w, top + h))
        if _overlaps_native(quad, native):
            continue
        group = fields[2:5]
        if quads:
            separator = ' ' if group == previous else '\r\n'
            text.append(separator)
            quads.extend([None] * len(separator))
        previous = group
        end = len(quads) + len(word)
        if end > MAX_CHARS:
            raise DocumentError('output_limit', 'OCR exceeded the page text limit.')
        words.append(OCRWord(len(quads), end, confidence))
        text.append(word)
        quads.extend([quad] * len(word))
    if not words:
        raise DocumentError('ocr_empty', 'No new text recognized. Check the language or use a clearer scan.')
    return replace(page, text=''.join(text), quads=tuple(quads), status='ok', ocr_reason=None, ocr_words=tuple(words))


async def recognize(data: bytes, page: Page, language: str, launcher) -> Page:
    limits = launcher.limits if launcher is not None else worker.Limits()
    if len(data) > limits.max_bytes or not 1 <= page.page <= page.page_count <= limits.pages:
        raise DocumentError('limit', 'Reduce the file size or page count and retry OCR.')
    pixels = min(limits.pixels, MAX_PIXELS)
    binary = '/usr/bin/tesseract' if launcher is not None else shutil.which('tesseract')
    if not binary:
        raise DocumentError('ocr_missing', 'Install Tesseract on PATH and retry OCR.')
    args = ('ocr', page.page, language, binary, page.geometry.user_unit, pixels, limits.rss)
    try:
        if launcher is None:
            payload = await worker._parse(data, Path(__file__), args, limits)
        else:
            async with worker.PARSER_SLOTS.acquire(limits.seconds):
                payload = await launcher._run(data, *args, math.ceil(limits.seconds))
        return await asyncio.to_thread(_decode, page, payload, pixels)
    except DocumentError as exc:
        if exc.code != 'parser_failed':
            raise
    except (ValueError, OverflowError) as exc:
        raise DocumentError('ocr_failed', 'Invalid Tesseract output. Check the local installation.') from exc
    raise DocumentError('ocr_failed', 'Check Tesseract and install the selected language pack locally.')
