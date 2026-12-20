"""Standalone PDF validator and page reader. Only the isolated process opens PDFs."""

import ctypes
import json
import math
import os
import re
import signal
import sys
import unicodedata

from collections import Counter
from dataclasses import dataclass
from io import BytesIO
from itertools import pairwise
from statistics import median

MAX_CHARS = 50_000
MAX_LAYOUT = 256
MAX_BATCH = 5
_MAX_DRAWING_OBJECTS = 8192
_MAX_CAPTION_LINES = 3
_PAGE_NUMBER = re.compile(r'(?:page\s*)?\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?', re.I)
CAPTION = re.compile(
    r'^(?i:(?:fig(?:ure)?\.?|chart|diagram)\s+[A-Z]?\d+(?:[.-]\d+)*[a-z]?)'
    r'(?:[.,:)-]|\s+(?:[A-Z-]|\([^)]+\):)|$)'
)
MAX_PIXELS = 40_000_000
MAX_MEMORY = 512 * 1024**2
MAX_SECONDS = 60
# Characters a reader never sees: bidirectional embeddings, overrides and isolates, and Unicode tags.
# Keep in sync with lumen.documents.models.HIDDEN; this helper runs without the package.
HIDDEN = frozenset([*range(0x202A, 0x202F), *range(0x2066, 0x206A), *range(0xE0000, 0xE0080)])
# A font box shorter or narrower than this, in PDF units, is too small to read at any normal zoom.
MIN_HEIGHT = 1.0
MIN_WIDTH = 0.5
# PDFium's marker for a hyphen it found at the end of a line, e.g. one pdfTeX added to break a word.
SOFT_HYPHEN = '\x02'
_SOFT_HYPHEN = re.compile(SOFT_HYPHEN + r'(?:[ \t]*(?:\r?\n|\Z))?')
_HYPHENATED = re.compile(SOFT_HYPHEN + r'\s*\Z')
# Control characters that can be part of page text; others are dropped.
CONTROLS = frozenset('\t\n\r' + SOFT_HYPHEN)
# Text render modes that fill or stroke glyphs. Mode 3 paints nothing and mode 7 only clips what follows.
_FILL_MODES = frozenset({0, 2, 4, 6})
_STROKE_MODES = frozenset({1, 2, 5, 6})
_CLIP_MODE = 7
# A colour whose RGB channels are all at least this light cannot be read on a white page.
_WHITE = 240
# Light glyphs count as readable when the page under them is at least this dark somewhere.
_BACKDROP = 200
# Bound the bitmap used to look under light text.
_BACKDROP_PIXELS = 4_000_000


def _lower(resource, kind, value):
    bounds = [b for b in resource.getrlimit(kind) if b != resource.RLIM_INFINITY]
    limit = min([value, *bounds])
    resource.setrlimit(kind, (limit, limit))


def limit_resources(resource, memory=MAX_MEMORY, seconds=MAX_SECONDS, *, file_size=1024**2):
    """Bound CPU time and file writes everywhere, and memory and new processes on Linux."""
    _lower(resource, resource.RLIMIT_CPU, math.ceil(seconds))
    # Fail writes with EFBIG rather than killing the helper, e.g. when caching bytecode.
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    _lower(resource, resource.RLIMIT_FSIZE, file_size)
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


def _rotate(bounds, degrees):
    """Rotate clockwise around the PDF origin. Layout needs no translation."""
    l, b, r, t = bounds
    if degrees == 90:
        return b, -r, t, -l
    if degrees == 180:
        return -r, -t, -l, -b
    if degrees == 270:
        return -t, l, -b, r
    return bounds


@dataclass(slots=True)
class _Run:
    index: int
    start: int
    obj: int | None
    font_box: tuple | None = None
    ink: str = 'dark'


@dataclass
class _Line:
    bounds: tuple
    start: int
    end: int
    font_y: float
    font_height: float
    kind: str = 'body'
    region: tuple | None = None

    @property
    def y(self):
        return (self.bounds[1] + self.bounds[3]) / 2


def _visible(media, crop):
    """The area a viewer renders: the crop box clipped to the media box."""
    return [max(media[0], crop[0]), max(media[1], crop[1]), min(media[2], crop[2]), min(media[3], crop[3])]


def _visible_font_box(textpage, index, char, bounds, visible):
    """Return the font box only for visible, readable glyphs."""
    left, bottom, right, top = bounds
    if right <= visible[0] or left >= visible[2] or top <= visible[1] or bottom >= visible[3]:
        return None
    l_left, low, l_right, high = font_box = textpage.get_charbox(index, loose=True)
    # Combining marks can legitimately have no advance width of their own.
    if high - low < MIN_HEIGHT or (l_right - l_left < MIN_WIDTH and not unicodedata.combining(char)):
        return None
    return font_box


def _color(getter, obj):
    r, g, b, a = (ctypes.c_uint() for _ in range(4))
    if not getter(obj, r, g, b, a):
        return None
    return r.value, g.value, b.value, a.value


def _ink(raw, obj):
    """'none' when a text object paints nothing, 'light' when it may not stand out from the page, else 'dark'."""
    obj = ctypes.cast(obj, raw.FPDF_PAGEOBJECT)
    mode = raw.FPDFTextObj_GetTextRenderMode(obj)
    if mode < 0:
        return 'dark'
    if mode == _CLIP_MODE:
        # Glyphs show only where something is painted through them, like an image.
        return 'light'
    colors = []
    if mode in _FILL_MODES:
        colors.append(_color(raw.FPDFPageObj_GetFillColor, obj))
    if mode in _STROKE_MODES:
        colors.append(_color(raw.FPDFPageObj_GetStrokeColor, obj))
    # Colours PDFium cannot report as RGB, like patterns, are treated as readable.
    colors = [c for c in colors if c is None or c[3]]
    if not colors:
        return 'none'
    if all(c is not None and min(c[:3]) >= _WHITE for c in colors):
        return 'light'
    return 'dark'


class _Backdrop:
    """Decide whether glyphs that paint nothing, or may not stand out, can be seen on their page."""

    def __init__(self, page, raw, visible):
        self.page, self.raw, self.visible = page, raw, visible
        self._scan = self._bitmap = None

    def shows(self, ink, bounds):
        if ink == 'none':
            # OCR tools put the recognised text over the scan in render mode 3.
            if self._scan is None:
                self._scan = _covered(self.page, self.raw, self.visible, .5)
            return self._scan
        return self._dark_under(bounds)

    def _dark_under(self, bounds):
        if self._bitmap is None:
            width, height = self.page.get_width(), self.page.get_height()
            scale = min(1, math.sqrt(_BACKDROP_PIXELS / max(1, width * height)))
            self._bitmap = self.page.render(scale=scale, grayscale=True)
        bitmap, raw = self._bitmap, self.raw
        x, y = ctypes.c_int(), ctypes.c_int()
        left, bottom, right, top = bounds
        # Sample inside the glyph box so neighbouring glyphs' antialiasing does not count.
        for fx in (.25, .5, .75):
            for fy in (.25, .5, .75):
                raw.FPDF_PageToDevice(
                    self.page, 0, 0, bitmap.width, bitmap.height, 0,
                    left + (right - left) * fx, bottom + (top - bottom) * fy, x, y,
                )
                if 0 <= x.value < bitmap.width and 0 <= y.value < bitmap.height:
                    if bitmap.buffer[y.value * bitmap.stride + x.value] < _BACKDROP:
                        return True
        return False

    def close(self):
        if self._bitmap is not None:
            self._bitmap.close()


def _glyphs(textpage, raw, visible, backdrop=None):
    """Text and boxes of the glyphs a reader can see, dropping hidden characters, placements and ink."""
    count = textpage.count_chars()
    if count < 0:
        return {'error': 'corrupt'}
    if count > MAX_CHARS:
        return {'error': 'output_limit'}
    chars, boxes, runs = [], [], []
    i = 0
    while i < count:
        index = i
        code = raw.FPDFText_GetUnicode(textpage, i)
        if not code or raw.FPDFText_HasUnicodeMapError(textpage, i):
            return {'error': 'unmappable'}
        generated = raw.FPDFText_IsGenerated(textpage, i)
        bounds = None if generated else textpage.get_charbox(i)
        # One text object can contain many words. Keep both PDFium and Python
        # offsets: a surrogate pair advances only the former by two.
        obj = None if generated else ctypes.cast(raw.FPDFText_GetTextObject(textpage, i), ctypes.c_void_p).value
        if not runs or obj != runs[-1].obj:
            ink = _ink(raw, obj) if obj and backdrop else 'dark'
            runs.append(_Run(i, len(chars), obj, ink=ink))
        i += 1
        if 0xD800 <= code <= 0xDBFF and i < count:
            low = raw.FPDFText_GetUnicode(textpage, i)
            if 0xDC00 <= low <= 0xDFFF and not raw.FPDFText_HasUnicodeMapError(textpage, i):
                code = 0x10000 + ((code - 0xD800) << 10) + low - 0xDC00
                i += 1
        if 0xD800 <= code <= 0xDFFF or code > 0x10FFFF:
            return {'error': 'unmappable'}
        char = chr(code)
        if code in HIDDEN or (char not in CONTROLS and unicodedata.category(char) == 'Cc'):
            continue
        ink = runs[-1].ink
        if ink == 'none' and not backdrop.shows(ink, bounds):
            continue
        if bounds is not None and not char.isspace():
            font_box = _visible_font_box(textpage, index, char, bounds, visible)
            if font_box is None or (ink == 'light' and not backdrop.shows(ink, bounds)):
                continue
            if runs[-1].font_box is None:
                runs[-1].font_box = font_box
        chars.append(char)
        boxes.append(bounds)
    runs.append(_Run(count, len(chars), None))
    return {'text': ''.join(chars), 'boxes': boxes, 'runs': runs}


def _lines(textpage, runs, text, tables, rotation):
    """Group PDFium text rectangles, keeping font metrics for caption spacing."""
    fragments = []
    for run, following in pairwise(runs):
        if not text[run.start:following.start].strip():
            continue
        if not run.obj or textpage.count_rects(run.index, following.index - run.index) != 1:
            return []  # Keep PDFium order if we cannot account for every fragment.
        bounds = _rotate(textpage.get_rect(0), rotation)
        # Ink height depends on the letters, even when the font and leading are constant.
        _, low, _, high = _rotate(run.font_box, rotation) if run.font_box else bounds
        line = _Line(bounds, run.start, following.start, (low + high) / 2, high - low)
        for region, (left, bottom, right, top) in tables.items():
            if left <= (bounds[0] + bounds[2]) / 2 <= right and bottom <= line.y <= top:
                line.kind, line.region = 'table', region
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


def _order(lines, crop, tables):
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
            x, _, x1, _ = tables.get(line.region, line.bounds)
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
    # Keep numbered headings distinct unless the number looks like pagination.
    return re.sub(
        r'(\bpage\s*|[|-]\s*)\d{1,4}\b'
        r'|^\d{1,4}(?=\s*[|-])'
        r'|\b\d{1,4}(?=\s*(?:of|/)\s*\d{1,4}\b)',
        r'\1#', value.strip(), flags=re.I,
    )


def _margins(document, number, crop, lines, text):
    """Compare each header or footer fragment with up to two nearby pages."""
    left, bottom, _, top = crop
    margin = (top - bottom) * .09
    candidates = []
    for kind, low, high in [('header', top - margin, top), ('footer', bottom, bottom + margin)]:
        for line in lines:
            if line.kind != 'body' or not low <= line.y <= high:
                continue
            value = text[line.start:line.end].strip()
            if _PAGE_NUMBER.fullmatch(value) and (not value.isdecimal() or int(value) <= len(document)):
                line.kind = kind
            else:
                candidates.append((line, kind, _band_key(value)))
    if not candidates or len(candidates) > MAX_LAYOUT:
        return
    # The second page away can share a running title on alternating spreads.
    neighbors = [n for n in (number + 1, number + 2, number - 2, number - 1) if 1 <= n <= len(document)]
    for n in neighbors[:2]:
        if not any(line.kind == 'body' for line, _, _ in candidates):
            break
        neighbor = document[n - 1]
        try:
            other = neighbor.get_textpage()
            if not 0 <= other.count_chars() <= MAX_CHARS:
                continue
            rotation = neighbor.get_rotation()
            x, y, _, y1 = _rotate(neighbor.get_bbox(), rotation)
            for line, kind, key in candidates:
                if line.kind != 'body':
                    continue
                l, _, r, _ = line.bounds
                low, high = (y1 - margin, y1) if kind == 'header' else (y, y + margin)
                band = (x + l - left - 4, low, x + r - left + 4, high)
                value = other.get_text_bounded(*_rotate(band, -rotation % 360))
                if any(_band_key(s) == key for s in value.splitlines()):
                    line.kind = kind
        finally:
            neighbor.close()


def _regions(page, raw, tables, rotation):
    # Bounds inside nested forms are not necessarily in page space.
    images, paths = {}, {}
    max_area = .85 * page.get_width() * page.get_height()
    objects = page.get_objects(filter=[raw.FPDF_PAGEOBJ_IMAGE, raw.FPDF_PAGEOBJ_PATH], max_depth=1)
    for i, obj in enumerate(objects):
        if i == _MAX_DRAWING_OBJECTS:
            return {}  # Unexamined objects could be equally good candidates.
        region = obj.get_bounds()
        l, b, r, t = bounds = _rotate(region, rotation)
        if min(r - l, t - b) < 18 or (r - l) * (t - b) > max_area:
            continue
        if any(x < r and l < x1 and y < t and b < y1 for x, y, x1, y1 in tables.values()):
            continue
        candidates = images if obj.type == raw.FPDF_PAGEOBJ_IMAGE else paths
        candidates[region] = bounds
        if len(images) + len(paths) > MAX_LAYOUT:
            return {}
    # Bars inside a plot frame do not compete with the frame for its caption.
    for region, (l, b, r, t) in paths.items():
        if not any(key != region and x <= l and y <= b and r <= x1 and t <= y1
                   for key, (x, y, x1, y1) in paths.items()):
            images[region] = (l, b, r, t)
    return images


def _figures(page, raw, lines, text, tables, rotation):
    captions = [
        i for i, line in enumerate(lines) if line.kind == 'body' and CAPTION.match(text[line.start:line.end].strip())
    ]
    if not captions:
        return
    regions = _regions(page, raw, tables, rotation)
    assignments = Counter()
    for i in captions:
        line = lines[i]
        line.kind = 'caption'
        x, y, x1, y1 = line.bounds
        nearby = [
            region for region, (l, b, r, t) in regions.items()
            if 0 <= max(y - t, b - y1) <= 36 and min(x1, r) - max(x, l) >= .5 * min(r - l, x1 - x)
        ]
        assignments.update(nearby)
        if len(nearby) == 1:
            line.region = nearby[0]
    for i in captions:
        caption = lines[i]
        if assignments[caption.region] > 1:
            caption.region = None
        # Body paragraphs can share the caption's font and line spacing.
        for previous, line in pairwise(lines[i:i + _MAX_CAPTION_LINES]):
            if line.kind != 'body' or text[previous.start:previous.end].rstrip().endswith(('.', '!', '?')):
                break
            height = previous.font_height
            if (abs(previous.bounds[0] - line.bounds[0]) > height or
                    not 0 < previous.font_y - line.font_y <= 1.5 * height or
                    not .85 * height <= line.font_height <= 1.15 * height or text[line.start:line.end].isupper()):
                break
            line.kind, line.region = 'caption', caption.region


def _layout(document, page, number, visible, raw, tables):
    textpage = page.get_textpage()
    backdrop = _Backdrop(page, raw, visible)
    try:
        result = _glyphs(textpage, raw, visible, backdrop)
    finally:
        backdrop.close()
    if 'error' in result:
        return result
    text, boxes = result['text'], result['boxes']
    rotation = page.get_rotation()
    crop = _rotate(visible, rotation)
    tables = {tuple(region): _rotate(region, rotation) for region in tables}
    lines = _lines(textpage, result.pop('runs'), text, tables, rotation)
    if not lines:
        result['text'], result['boxes'] = _soft_hyphens(text, boxes)
        return result
    _margins(document, number, crop, lines, text)
    lines = _order(lines, crop, tables)
    _figures(page, raw, lines, text, tables, rotation)
    output, glyphs, layout = [], [], []
    previous = None
    for line in lines:
        # A word hyphenated at the end of a line continues on the next line of the same kind.
        joined = previous is not None and _HYPHENATED.search(text, previous.start, previous.end) and (
            (previous.kind, previous.region) == (line.kind, line.region)
        )
        if output and not joined:
            output.append('\r\n')
            glyphs.extend((None, None))
        start = len(glyphs)
        segment, segment_boxes = _soft_hyphens(text[line.start:line.end], boxes[line.start:line.end])
        output.append(segment)
        glyphs.extend(segment_boxes)
        previous = line
        if line.kind != 'body':
            layout.append((start, len(glyphs), line.kind, line.region))
    if len(glyphs) > MAX_CHARS or len(layout) > MAX_LAYOUT:
        return {'error': 'output_limit'}
    return {'text': ''.join(output), 'boxes': glyphs, 'layout': layout}


def _soft_hyphens(text, boxes):
    """Drop soft hyphen markers, and the line break or trailing space after one, keeping boxes aligned."""
    if SOFT_HYPHEN not in text:
        return text, boxes
    drop = set()
    for match in _SOFT_HYPHEN.finditer(text):
        drop.update(range(*match.span()))
    kept = [i for i in range(len(text)) if i not in drop]
    return ''.join(text[i] for i in kept), [boxes[i] for i in kept]


def _scan_reason(page, raw, visible, text):
    # A single private-use bullet in otherwise legible text isn't a broken font.
    errors = sum(c == '\ufffd' or unicodedata.category(c) == 'Co' for c in text)
    if errors and errors * 4 >= len(text.strip()):
        return 'encoding'
    if len(text.strip()) > 64:
        return None
    # A small logo beside a short native title isn't a scan.
    return 'image' if _covered(page, raw, visible, .5 if text.strip() else .05) else None


def _covered(page, raw, visible, fraction):
    """Whether images, including tiled scans, cover this fraction of the visible area."""
    l, b, r, t = visible
    area = (r - l) * (t - b)
    if area <= 0:
        return False
    coverage = 0
    for i, image in enumerate(page.get_objects(filter=[raw.FPDF_PAGEOBJ_IMAGE])):
        if i >= _MAX_DRAWING_OBJECTS:
            break
        x, y, x1, y1 = _visible(visible, image.get_bounds())
        coverage += max(0, x1 - x) * max(0, y1 - y)
        if coverage >= area * fraction:
            return True
    return False


def _page(document, reader, number, raw, tables):
    metadata = reader.pages[number - 1]
    media, crop = _rectangle(metadata.mediabox), _rectangle(metadata.cropbox)
    page = document[number - 1]
    try:
        visible = _visible(media, crop)
        result = _layout(document, page, number, visible, raw, tables)
        if result.get('error') == 'unmappable':
            reason = 'encoding'
        elif 'error' in result:
            return result
        else:
            reason = _scan_reason(page, raw, visible, result['text'])
        if reason == 'encoding' or not result['text'].strip():
            result = {'text': '', 'boxes': []}
        status = 'ok' if result['text'] else 'empty'
        if reason:
            result['ocr_reason'] = reason
            status = 'needs_ocr'
        result.update(
            status=status, page_count=len(document), rotation=page.get_rotation(),
            media_box=media, crop_box=crop, user_unit=float(metadata.user_unit),
        )
        return result
    finally:
        page.close()


def _extract(data, number, pixels=MAX_PIXELS, *, max_pages=500, tables=()):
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
                if math.ceil(width * unit) * math.ceil(height * unit) > pixels:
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


def _arguments(argv):
    """Read a page count, number or batch followed by optional pixel, memory and CPU limits."""
    number = json.loads(argv[0])
    rest = list(map(int, argv[1:]))
    defaults = (MAX_PIXELS, MAX_MEMORY, MAX_SECONDS)
    if len(rest) > len(defaults):
        raise SystemExit('usage: pdf.py page PAGE [PIXELS [MEMORY [SECONDS]]]')
    return (number, *rest, *defaults[len(rest):])


if __name__ == '__main__':
    if os.name == 'posix':
        import resource

    tables = ()
    match sys.argv[1:]:
        case ['validate', value, *limits]:
            pages, pixels, memory, seconds = _arguments([value, *limits])
            number = None
        case ['page', value, *limits]:
            if limits[:1] == ['--tables']:
                tables = json.loads(limits[1])
                limits = limits[2:]
            number, pixels, memory, seconds = _arguments([value, *limits])
            pages = 500
        case _:
            sys.exit(2)
    try:
        if os.name == 'posix':
            limit_resources(resource, memory, seconds)
        result = _extract(sys.stdin.buffer.read(), number, pixels, max_pages=pages, tables=tables)
        if os.name == 'posix' and peak_memory(resource) > memory:
            result = {'error': 'memory_limit'}
        for item in result if isinstance(result, list) else [result]:
            sys.stdout.write(json.dumps(item, allow_nan=False, separators=(',', ':')))
            if isinstance(result, list):
                sys.stdout.write('\n')
    except MemoryError:
        sys.stdout.write('{"error":"memory_limit"}')
