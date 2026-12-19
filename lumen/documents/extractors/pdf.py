"""Standalone helper. Read one snapshot on stdin and return one page as JSON."""

import json
import sys

from io import BytesIO

MAX_CHARS = 50_000


def _limit_memory(resource):
    # Limit allocations without charging all of PDFium's mapped address space.
    limit = 512 * 1024**2
    for bound in resource.getrlimit(resource.RLIMIT_DATA):
        if bound != resource.RLIM_INFINITY:
            limit = min(limit, bound)
    resource.setrlimit(resource.RLIMIT_DATA, (limit, limit))


def _rectangle(rect):
    # PDF rectangles can specify either diagonal in either direction.
    x0, y0, x1, y1 = map(float, rect)
    return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]


def _glyphs(textpage, raw):
    count = textpage.count_chars()
    if count < 0:
        return {'error': 'corrupt'}
    if count > MAX_CHARS:
        return {'error': 'output_limit'}
    chars, boxes = [], []
    i = 0
    while i < count:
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
        chars.append(chr(code))
        boxes.append(bounds)
    return {'text': ''.join(chars), 'boxes': boxes}


def _extract(data, number):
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
            result = _glyphs(page.get_textpage(), raw)
            if 'error' in result:
                return result
            status = 'ok'
            if not result['text'].strip():
                result = {'text': '', 'boxes': []}
                images = page.get_objects(filter=[raw.FPDF_PAGEOBJ_IMAGE])
                status = 'needs_ocr' if next(images, None) is not None else 'empty'
            result.update(
                status=status, page_count=count, rotation=page.get_rotation(),
                media_box=_rectangle(metadata.mediabox), crop_box=_rectangle(metadata.cropbox),
                user_unit=float(metadata.user_unit),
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
    except (PyPdfError, ValueError, IndexError, KeyError, TypeError, RecursionError):
        return {'error': 'corrupt'}


if __name__ == '__main__':
    if sys.platform == 'linux':
        import resource

        _limit_memory(resource)
    try:
        result = _extract(sys.stdin.buffer.read(), int(sys.argv[1]))
        sys.stdout.write(json.dumps(result, allow_nan=False, separators=(',', ':')))
    except MemoryError:
        sys.stdout.write('{"error":"memory_limit"}')
