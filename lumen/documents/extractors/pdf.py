"""Standalone helper. Read one snapshot on stdin and return one page as JSON."""

import json
import math
import sys
import unicodedata

from io import BytesIO

MAX_CHARS = 50_000
MAX_PIXELS = 40_000_000
MAX_MEMORY = 512 * 1024**2
MAX_SECONDS = 60
# Characters a reader never sees: bidirectional embeddings, overrides and isolates, and Unicode tags.
# Keep in sync with lumen.documents.models.HIDDEN; this helper runs without the package.
HIDDEN = frozenset([*range(0x202A, 0x202F), *range(0x2066, 0x206A), *range(0xE0000, 0xE0080)])
# A font box shorter or narrower than this, in PDF units, is too small to read at any normal zoom.
MIN_HEIGHT = 1.0
MIN_WIDTH = 0.5


def _lower(resource, kind, value):
    bounds = [b for b in resource.getrlimit(kind) if b != resource.RLIM_INFINITY]
    limit = min([value, *bounds])
    resource.setrlimit(kind, (limit, limit))


def limit_resources(resource, memory=MAX_MEMORY, seconds=MAX_SECONDS):
    """Bound CPU time and file writes everywhere, and memory and new processes on Linux."""
    import signal

    _lower(resource, resource.RLIMIT_CPU, math.ceil(seconds))
    # Fail writes with EFBIG rather than killing the helper, e.g. when caching bytecode.
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    _lower(resource, resource.RLIMIT_FSIZE, 1024**2)
    if sys.platform == 'linux':
        # Limit allocations without charging all of PDFium's mapped address space.
        _lower(resource, resource.RLIMIT_DATA, memory)
        _lower(resource, resource.RLIMIT_NPROC, 0)


def peak_memory(resource):
    """Peak resident memory in bytes. macOS reports bytes and Linux KiB."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak * (1 if sys.platform == 'darwin' else 1024)


def _rectangle(rect):
    # PDF rectangles can specify either diagonal in either direction.
    x0, y0, x1, y1 = map(float, rect)
    return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]


def _visible(media, crop):
    """The area a viewer renders: the crop box clipped to the media box."""
    return [max(media[0], crop[0]), max(media[1], crop[1]), min(media[2], crop[2]), min(media[3], crop[3])]


def _hidden(textpage, index, char, bounds, visible):
    """Whether a placed glyph lies outside the visible area or is too small to read."""
    left, bottom, right, top = bounds
    if right <= visible[0] or left >= visible[2] or top <= visible[1] or bottom >= visible[3]:
        return True
    l_left, low, l_right, high = textpage.get_charbox(index, loose=True)
    # Combining marks can legitimately have no advance width of their own.
    return high - low < MIN_HEIGHT or (l_right - l_left < MIN_WIDTH and not unicodedata.combining(char))


def _glyphs(textpage, raw, visible):
    """Text and boxes of the glyphs a reader can see, dropping hidden characters and placements."""
    count = textpage.count_chars()
    if count < 0:
        return {'error': 'corrupt'}
    if count > MAX_CHARS:
        return {'error': 'output_limit'}
    chars, boxes = [], []
    i = 0
    while i < count:
        index = i
        code = raw.FPDFText_GetUnicode(textpage, i)
        if not code or raw.FPDFText_HasUnicodeMapError(textpage, i):
            return {'error': 'unmappable'}
        generated = raw.FPDFText_IsGenerated(textpage, i)
        bounds = None if generated else textpage.get_charbox(i)
        i += 1
        # PDFium can expose a surrogate pair as two character indices.
        if 0xD800 <= code <= 0xDBFF and i < count:
            low = raw.FPDFText_GetUnicode(textpage, i)
            if 0xDC00 <= low <= 0xDFFF:
                code = 0x10000 + ((code - 0xD800) << 10) + low - 0xDC00
                i += 1
        if 0xD800 <= code <= 0xDFFF:
            return {'error': 'unmappable'}
        char = chr(code)
        if code in HIDDEN or (bounds is not None and not char.isspace() and _hidden(textpage, index, char, bounds, visible)):
            continue
        chars.append(char)
        boxes.append(bounds)
    return {'text': ''.join(chars), 'boxes': boxes}


def _extract(data, number, pixels=MAX_PIXELS):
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
        if not isinstance(count, int) or count < 0:
            return {'error': 'corrupt'}
        if count == 0:
            return {'error': 'corrupt' if pages['/Kids'] else 'empty'}
        if count > 500:
            return {'error': 'page_limit'}
        if not 1 <= number <= count:
            return {'error': 'invalid_page'}
        with pdfium.PdfDocument(data) as document:
            if len(document) != count or len(reader.pages) != count:
                return {'error': 'corrupt'}
            metadata = reader.pages[number - 1]
            page = document[number - 1]
            unit = float(metadata.user_unit)
            width, height = page.get_size()
            if not all(math.isfinite(v) and v > 0 for v in (unit, width, height)):
                return {'error': 'corrupt'}
            if math.ceil(width * unit) * math.ceil(height * unit) > pixels:
                return {'error': 'pixel_limit'}
            media, crop = _rectangle(metadata.mediabox), _rectangle(metadata.cropbox)
            result = _glyphs(page.get_textpage(), raw, _visible(media, crop))
            if 'error' in result:
                return result
            status = 'ok'
            if not result['text'].strip():
                result = {'text': '', 'boxes': []}
                images = page.get_objects(filter=[raw.FPDF_PAGEOBJ_IMAGE])
                status = 'needs_ocr' if next(images, None) is not None else 'empty'
            result.update(
                status=status, page_count=count, rotation=page.get_rotation(),
                media_box=media, crop_box=crop, user_unit=unit,
            )
            return result
    except MemoryError:
        return {'error': 'memory_limit'}
    except DependencyError:
        # pypdf needs an additional crypto backend to open some encrypted files.
        return {'error': 'encrypted'}
    except pdfium.PdfiumError as exc:
        if exc.err_code in (raw.FPDF_ERR_PASSWORD, raw.FPDF_ERR_SECURITY):
            return {'error': 'encrypted'}
        return {'error': 'corrupt'}
    except (PyPdfError, ValueError, OverflowError, IndexError, KeyError, TypeError, RecursionError):
        return {'error': 'corrupt'}


def _arguments(argv):
    """Page number, then optional pixel, memory and CPU-second limits, each defaulting on its own."""
    number, *rest = map(int, argv)
    defaults = (MAX_PIXELS, MAX_MEMORY, MAX_SECONDS)
    if len(rest) > len(defaults):
        raise SystemExit('usage: pdf.py PAGE [PIXELS [MEMORY [SECONDS]]]')
    return (number, *rest, *defaults[len(rest):])


if __name__ == '__main__':
    import resource

    number, pixels, memory, seconds = _arguments(sys.argv[1:])
    try:
        limit_resources(resource, memory, seconds)
        result = _extract(sys.stdin.buffer.read(), number, pixels)
        if peak_memory(resource) > memory:
            result = {'error': 'memory_limit'}
        sys.stdout.write(json.dumps(result, allow_nan=False, separators=(',', ':')))
    except MemoryError:
        sys.stdout.write('{"error":"memory_limit"}')
