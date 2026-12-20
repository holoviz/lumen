"""Standalone PDF validator and page reader. Only the isolated process opens PDFs."""

import ctypes
import json
import math
import re
import sys

from collections import Counter
from dataclasses import dataclass
from io import BytesIO
from itertools import pairwise
from statistics import median

MAX_CHARS = 50_000
MAX_LAYOUT = 256
MAX_BATCH = 5
_PAGE_NUMBER = re.compile(r'(?:page\s*)?\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?', re.I)
_CAPTION = re.compile(
    r'^(?i:(?:fig(?:ure)?\.?|chart|diagram)\s+[A-Z]?\d+(?:[.-]\d+)*[a-z]?)(?:[.:)-]|\s+[A-Z]|$)'
)


def _limit_memory(resource, limit=512 * 1024**2):
    # Limit allocations without charging all of PDFium's mapped address space.
    for bound in resource.getrlimit(resource.RLIMIT_DATA):
        if bound != resource.RLIM_INFINITY:
            limit = min(limit, bound)
    resource.setrlimit(resource.RLIMIT_DATA, (limit, limit))


def _rectangle(rect):
    # PDF rectangles can specify either diagonal in either direction.
    x0, y0, x1, y1 = map(float, rect)
    return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]


@dataclass
class _Line:
    bounds: tuple
    start: int
    end: int
    kind: str = 'body'
    region: tuple | None = None

    @property
    def y(self):
        return (self.bounds[1] + self.bounds[3]) / 2


def _glyphs(textpage, raw):
    count = textpage.count_chars()
    if count < 0:
        return {'error': 'corrupt'}
    if count > MAX_CHARS:
        return {'error': 'output_limit'}
    chars, boxes, runs = [], [], []
    i = 0
    previous = None
    while i < count:
        code = raw.FPDFText_GetUnicode(textpage, i)
        if not code or raw.FPDFText_HasUnicodeMapError(textpage, i):
            return {'error': 'unmappable'}
        generated = raw.FPDFText_IsGenerated(textpage, i)
        bounds = None if generated else textpage.get_charbox(i)
        # One text object can contain many words. Keep both PDFium and Python
        # offsets: a surrogate pair advances only the former by two.
        obj = None if generated else ctypes.cast(raw.FPDFText_GetTextObject(textpage, i), ctypes.c_void_p).value
        if obj != previous:
            runs.append((i, len(chars), obj))
            previous = obj
        i += 1
        if 0xD800 <= code <= 0xDBFF and i < count:
            low = raw.FPDFText_GetUnicode(textpage, i)
            if 0xDC00 <= low <= 0xDFFF and not raw.FPDFText_HasUnicodeMapError(textpage, i):
                code = 0x10000 + ((code - 0xD800) << 10) + low - 0xDC00
                i += 1
        if 0xD800 <= code <= 0xDFFF or code > 0x10FFFF:
            return {'error': 'unmappable'}
        chars.append(chr(code))
        boxes.append(bounds)
    runs.append((count, len(chars), None))
    return {'text': ''.join(chars), 'boxes': boxes, 'runs': runs}


def _lines(textpage, runs, text, tables):
    """Use PDFium text rectangles for layout, never individual glyph positions."""
    fragments = []
    for (i, start, obj), (j, end, _) in pairwise(runs):
        if not text[start:end].strip():
            continue
        if not obj or textpage.count_rects(i, j - i) != 1:
            return []  # Keep PDFium order if we cannot account for every fragment.
        bounds = textpage.get_rect(0)
        line = _Line(bounds, start, end)
        for left, bottom, right, top in tables:
            if left <= (bounds[0] + bounds[2]) / 2 <= right and bottom <= line.y <= top:
                line.kind, line.region = 'table', (left, bottom, right, top)
                break
        fragments.append(line)
    if not fragments:
        return []
    height = max(1, median(f.bounds[3] - f.bounds[1] for f in fragments))
    lines = []
    for fragment in fragments:
        if lines:
            prev = lines[-1]
            l, b, r, t = prev.bounds
            x, y, x1, y1 = fragment.bounds
            # Rejoin font changes without turning a gutter into a space.
            if (abs(prev.y - fragment.y) < height * .6 and -height < x - r < 1.8 * height and
                    prev.region == fragment.region and '\n' not in text[prev.end:fragment.start]):
                prev.bounds = min(l, x), min(b, y), max(r, x1), max(t, y1)
                prev.end = fragment.end
                continue
        lines.append(fragment)
    return lines


def _order(lines, crop):
    """Find a persistent vertical gutter. A crossing line starts a new band."""
    # Baseline-aligned runs can have slightly different ascenders and descenders.
    lines.sort(key=lambda line: -line.y)
    i = 0
    while i < len(lines):
        j = i + 1
        while j < len(lines) and lines[i].y - lines[j].y < 3:
            j += 1
        lines[i:j] = sorted(lines[i:j], key=lambda line: line.bounds[0])
        i = j
    left, _, right, _ = crop
    width = right - left
    if width <= 0 or len(lines) < 4:
        return lines
    # Probe the middle half, allowing a few spanning titles in the cut.
    best = None
    for step in range(10, 31):
        cut = left + width * step / 40
        sides = []
        for line in lines:
            if line.kind in ('header', 'footer'):
                sides.append(0)
                continue
            x, _, x1, _ = line.region if line.kind == 'table' else line.bounds
            sides.append(-1 if x1 < cut - width * .01 else 1 if x > cut + width * .01 else 0)
        support = min(sides.count(-1), sides.count(1))
        if support < 2:
            continue
        score = (2 * sides.count(0) + abs(step - 20), -support, abs(step - 20))
        if best is None or score < best[0]:
            best = score, sides
    if not best:
        return lines
    ordered, column = [], []
    for line, side in zip(lines, best[1], strict=True):
        if not side:
            ordered.extend(column)
            column.clear()
        (column if side == 1 else ordered).append(line)
    return ordered + column


def _band_key(value):
    return re.sub(r'\bpage\s*\d+\b', 'page #', value.strip(), flags=re.I)


def _margins(document, number, crop, lines, text):
    """Compare only the outer bands of an adjacent page, even on a direct read."""
    left, bottom, right, top = crop
    margin = (top - bottom) * .09
    bands = [('header', top - margin, top), ('footer', bottom, bottom + margin)]
    neighbor = None
    try:
        for kind, low, high in bands:
            candidates = [line for line in lines if line.kind == 'body' and low <= line.y <= high]
            if not candidates:
                continue
            repeated = set()
            if len(document) > 1:
                if neighbor is None:
                    neighbor = document[number if number < len(document) else number - 2]
                    other = neighbor.get_textpage()
                if 0 <= other.count_chars() <= MAX_CHARS:
                    band = other.get_text_bounded(left, low, right, high)
                    repeated = {_band_key(s) for s in band.splitlines()}
            for line in candidates:
                value = text[line.start:line.end].strip()
                if _band_key(value) in repeated or _PAGE_NUMBER.fullmatch(value):
                    line.kind = kind
    finally:
        if neighbor is not None:
            neighbor.close()


def _figures(page, raw, lines, text, tables):
    captions = [line for line in lines if line.kind == 'body' and _CAPTION.match(text[line.start:line.end].strip())]
    if not captions:
        return
    # Bounds inside nested forms are not necessarily in page space. A path
    # must cover an area (not a rule), and a page background is not a chart.
    objects = page.get_objects(filter=[raw.FPDF_PAGEOBJ_IMAGE, raw.FPDF_PAGEOBJ_PATH], max_depth=1)
    regions = []
    for i, obj in enumerate(objects):
        if i == MAX_LAYOUT:
            # Unexamined objects could be equally good candidates.
            regions.clear()
            break
        l, b, r, t = obj.get_bounds()
        if min(r - l, t - b) < 18 or (r - l) * (t - b) > .85 * page.get_width() * page.get_height():
            continue
        if not any(x < r and l < x1 and y < t and b < y1 for x, y, x1, y1 in tables):
            regions.append((l, b, r, t))
    assignments = Counter()
    for line in captions:
        line.kind = 'caption'
        x, y, x1, y1 = line.bounds
        nearby = [
            (l, b, r, t) for l, b, r, t in regions
            if 0 <= max(y - t, b - y1) <= 36 and min(x1, r) - max(x, l) >= .5 * min(r - l, x1 - x)
        ]
        assignments.update(nearby)
        if len(nearby) == 1:
            line.region = nearby[0]
    for line in captions:
        if assignments[line.region] > 1:
            line.region = None


def _layout(document, page, number, crop, raw, tables):
    textpage = page.get_textpage()
    result = _glyphs(textpage, raw)
    if 'error' in result:
        return result
    text, boxes = result['text'], result['boxes']
    lines = _lines(textpage, result.pop('runs'), text, tables)
    if not lines:
        return result
    _margins(document, number, crop, lines, text)
    _figures(page, raw, lines, text, tables)
    output, glyphs, layout = [], [], []
    for line in _order(lines, crop):
        if output:
            output.append('\r\n')
            glyphs.extend((None, None))
        start = len(glyphs)
        output.append(text[line.start:line.end])
        glyphs.extend(boxes[line.start:line.end])
        if line.kind != 'body':
            layout.append((start, len(glyphs), line.kind, line.region))
    if len(glyphs) > MAX_CHARS or len(layout) > MAX_LAYOUT:
        return {'error': 'output_limit'}
    return {'text': ''.join(output), 'boxes': glyphs, 'layout': layout}


def _page(document, reader, number, raw, tables):
    metadata = reader.pages[number - 1]
    crop = _rectangle(metadata.cropbox)
    page = document[number - 1]
    try:
        result = _layout(document, page, number, crop, raw, tables)
        if 'error' in result:
            return result
        status = 'ok'
        if not result['text'].strip():
            result = {'text': '', 'boxes': []}
            images = page.get_objects(filter=[raw.FPDF_PAGEOBJ_IMAGE])
            status = 'needs_ocr' if next(images, None) is not None else 'empty'
        result.update(
            status=status, page_count=len(document), rotation=page.get_rotation(),
            media_box=_rectangle(metadata.mediabox), crop_box=crop, user_unit=float(metadata.user_unit),
        )
        return result
    finally:
        page.close()


def _extract(data, number, *, max_pages=500, max_pixels=40_000_000, tables=()):
    try:
        import pypdfium2 as pdfium

        from pypdf import PdfReader
        from pypdf.errors import DependencyError, PyPdfError
        from pypdfium2 import raw
    except ImportError:
        return {'error': 'missing_extra'}

    if b'%%EOF' not in data[-1024:]:
        return {'error': 'corrupt'}
    try:
        # PDFium rejects zero-page files, has no UserUnit accessor and can miss
        # inherited boxes. Check the page tree before asking either parser to walk it.
        reader = PdfReader(BytesIO(data), strict=False)
        if reader.is_encrypted:
            return {'error': 'encrypted'}
        pages = reader.root_object['/Pages']
        count = pages['/Count']
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            return {'error': 'corrupt'}
        if count == 0:
            return {'error': 'corrupt' if pages['/Kids'] else 'empty'}
        if count > max_pages:
            return {'error': 'page_limit'}
        with pdfium.PdfDocument(data) as document:
            if len(document) != count or len(reader.pages) != count:
                return {'error': 'corrupt'}
            if number is None:
                numbers = range(1, count + 1)
            elif isinstance(number, list):
                if not 1 <= len(number) <= MAX_BATCH:
                    return {'error': 'page_limit'}
                numbers = number
            else:
                numbers = [number]
            for n in numbers:
                if type(n) is not int or not 1 <= n <= count:
                    return {'error': 'invalid_page'}
                unit = float(reader.pages[n - 1].user_unit)
                width, height = document.get_page_size(n - 1)
                if not all(math.isfinite(v) and v > 0 for v in (unit, width, height)):
                    return {'error': 'corrupt'}
                if math.ceil(width * unit) * math.ceil(height * unit) > max_pixels:
                    return {'error': 'pixel_limit'}
            if number is None:
                return {'pages': count}
            if isinstance(number, list):
                return [_page(document, reader, n, raw, tables) for n in numbers]
            return _page(document, reader, number, raw, tables)
    except MemoryError:
        return {'error': 'memory_limit'}
    except DependencyError:
        return {'error': 'encrypted'}
    except pdfium.PdfiumError as exc:
        if exc.err_code in (raw.FPDF_ERR_PASSWORD, raw.FPDF_ERR_SECURITY):
            return {'error': 'encrypted'}
        return {'error': 'corrupt'}
    except (PyPdfError, ValueError, OverflowError, IndexError, KeyError, TypeError, RecursionError):
        return {'error': 'corrupt'}


if __name__ == '__main__':
    import resource

    validate = len(sys.argv) == 4
    pages, pixels, memory = map(int, sys.argv[1:]) if validate else (500, 40_000_000, 512 * 1024**2)
    try:
        if sys.platform == 'linux':
            _limit_memory(resource, memory)
        number = None if validate else json.loads(sys.argv[1])
        tables = json.loads(sys.argv[2]) if len(sys.argv) == 3 else ()
        result = _extract(sys.stdin.buffer.read(), number, max_pages=pages, max_pixels=pixels, tables=tables)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if peak * (1 if sys.platform == 'darwin' else 1024) > memory:
            result = {'error': 'memory_limit'}
        for item in result if isinstance(result, list) else [result]:
            sys.stdout.write(json.dumps(item, allow_nan=False, separators=(',', ':')) + '\n')
    except MemoryError:
        sys.stdout.write('{"error":"memory_limit"}')
