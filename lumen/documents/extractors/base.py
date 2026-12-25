"""Supported document formats and validation of structural parser results."""

import json
import re

from uuid import NAMESPACE_URL, uuid5

from ..chunking import Section
from ..models import (
    DocumentError, TableCandidate, TableCell, strip_hidden,
)
from ..tables import _suggest

FORMATS = {
    '.pdf': 'application/pdf', '.txt': 'text/plain', '.md': 'text/markdown', '.markdown': 'text/markdown',
    '.html': 'text/html', '.htm': 'text/html',
    '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
    '.pptx': 'application/vnd.openxmlformats-officedocument.presentationml.presentation',
    '.xlsx': 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
}
READERS = {
    'application/pdf': 'pdf', 'text/markdown': 'markdown', 'text/html': 'html', 'text/plain': 'text',
    'application/vnd.openxmlformats-officedocument.wordprocessingml.document': 'docx',
    'application/vnd.openxmlformats-officedocument.presentationml.presentation': 'pptx',
    'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet': 'xlsx',
}
TEXT_READERS = frozenset(('markdown', 'html', 'text'))
OFFICE_PACKAGES = {'docx': 'python-docx', 'pptx': 'python-pptx', 'xlsx': 'openpyxl'}
OFFICE_READERS = frozenset(OFFICE_PACKAGES)
OFFICE_MIMES = frozenset(mime for mime, reader in READERS.items() if reader in OFFICE_READERS)
OFFICE_HINT = 'Install lumen[docs-office] to read Office documents.'
HOSTED_PROFILE = 'podman-v1:'
_TEXT_PROFILE = ':sections-v1:'
_OFFICE_PROFILE = ':office-v1:'
_ALLOWED_CELL_FLAGS = frozenset(('uncached_formula', 'merged_cells'))
_OFFICE_LOCATORS = {
    'docx': re.compile(r'^docx:s[1-9]\d*/[pt][1-9]\d*$'),
    'pptx': re.compile(r'^pptx:slide-[1-9]\d*/(?:shape-[1-9]\d*|table-[1-9]\d*|notes(?:-[1-9]\d*)?)$'),
    'xlsx': re.compile(
        r"^xlsx:(?:'(?:[^'\x00-\x1f]|''){1,64}'|[A-Za-z0-9_.\-]{1,64})![A-Z]{1,3}[1-9]\d*(?::[A-Z]{1,3}[1-9]\d*)?$"
    ),
}


def mime_type(name, mime=''):
    suffix = '.' + name.rpartition('.')[2].lower() if '.' in name else ''
    mime = mime.partition(';')[0].strip().lower()
    return FORMATS.get(suffix) or (mime if mime in READERS else None)


def profile_for(base, mime):
    if mime not in READERS:
        raise DocumentError('format', 'Unsupported document format.')
    reader = READERS[mime]
    if reader == 'pdf':
        return base
    if reader in OFFICE_READERS:
        return base + _OFFICE_PROFILE + reader
    return base + _TEXT_PROFILE + reader


def text_reader(profile):
    return profile.partition(_TEXT_PROFILE)[2]


def office_reader(profile):
    return profile.partition(_OFFICE_PROFILE)[2]


def office_matches(current: str, base: str) -> bool:
    """Match hosted Office profiles exactly and local per-package Office profiles to a local base."""
    if not base:
        return False
    prefix, sep, reader = current.partition(_OFFICE_PROFILE)
    if not sep or reader not in OFFICE_READERS:
        return False
    if base.startswith(HOSTED_PROFILE):
        return current == f'{base}{_OFFICE_PROFILE}{reader}'
    if prefix == base:
        return True
    local_prefix = f'local:{OFFICE_PACKAGES[reader]}-'
    ver = prefix.removeprefix(local_prefix)
    return prefix.startswith(local_prefix) and bool(ver) and ':' not in ver


def structural_reader(profile):
    return text_reader(profile) or office_reader(profile)


def parser_result(payload):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError('Duplicate field.')
        return obj

    result = json.loads(payload, object_pairs_hook=unique)
    if not isinstance(result, dict):
        raise ValueError('Expected an object.')
    return result


def _normalize(raw):
    return strip_hidden(raw.replace('\r\n', '\n').replace('\r', '\n'))


def _table(version, method, locator, rows, header_count, caption):
    if not 0 <= header_count <= len(rows) or not all(isinstance(row, list) and row for row in rows):
        raise ValueError('Invalid table rows.')
    if sum(map(len, rows)) > 4096:
        raise ValueError('Invalid table size.')
    parts, cells, occupied, warnings = [], [], set(), set()
    offset = width = 0
    for i, row in enumerate(rows):
        column = 0
        physical = []
        for entry in row:
            if not isinstance(entry, list) or len(entry) not in (3, 4):
                raise ValueError('Invalid table cell.')
            raw, height, span = entry[:3]
            extra_flags = ()
            if len(entry) == 4:
                if (not isinstance(entry[3], list) or
                        any(not isinstance(flag, str) or flag not in _ALLOWED_CELL_FLAGS for flag in entry[3])):
                    raise ValueError('Invalid cell flags.')
                extra_flags = tuple(dict.fromkeys(entry[3]))
            while (i, column) in occupied:
                column += 1
            if (type(height) is not int or type(span) is not int or not 1 <= height <= len(rows) - i or
                    not 1 <= span <= 256 - column or len(occupied) + height * span > 4096):
                raise ValueError('Invalid cell span.')
            for r in range(i, i + height):
                for c in range(column, column + span):
                    if (r, c) in occupied:
                        raise ValueError('Overlapping cells.')
                    occupied.add((r, c))
            if height > 1 or span > 1:
                warnings.add('merged_cells')
            # A trailing CR would combine with the cell separator and shift later offsets.
            if not isinstance(raw, str) or raw.endswith('\r'):
                raise ValueError('Invalid cell text.')
            value = _normalize(raw)
            end = offset + len(value)
            if end > 50_000 or (i < header_count and len(value) * span > 4096):
                raise DocumentError('output_limit', 'Split large tables or shorten their headings.')
            ranges = ((offset, end),) if value.strip() else ()
            kind, suggestion, issues = _suggest(value) if i >= header_count else ('text', None, ())
            if extra_flags:
                issues = tuple(dict.fromkeys((*issues, *extra_flags)))
            warnings.update(issues)
            physical.append(TableCell(i, column, value, ranges, locator=locator, rowspan=height, colspan=span,
                                      suggested_type=kind, suggested_value=suggestion, warnings=issues))
            parts.append(raw)
            offset = end + 1
            column += span
        cells.append(tuple(physical))
        width = max(width, column)
    headers = tuple(' / '.join(c.raw for row in cells[:header_count] for c in row
                               if c.column <= j < c.column + c.colspan) for j in range(width))
    if not header_count or not all(headers) or len(set(headers)) != width:
        warnings.add('uncertain_header')
    if len(occupied) != width * len(rows):
        warnings.add('incomplete_grid')
    key = uuid5(NAMESPACE_URL, f'{version.extraction_id}:{locator}').hex
    candidate = TableCandidate(
        key, version.document_id, version.version, version.extraction_id, method,
        caption.text if caption else '', headers, tuple(cells), .7 if warnings else 1., tuple(sorted(warnings)),
        header_count, caption_locator=caption.locator if caption else None,
    )
    return '\n'.join(parts), (candidate,)


def _sections(blocks, version, reader):
    if not isinstance(blocks, list) or not 1 <= len(blocks) <= 10_000:
        raise ValueError('Invalid section count.')
    headings = []
    previous = None
    for position, block in enumerate(blocks, 1):
        kind, level, first, last, path, raw, rows, span = block
        if span:
            start, end = span
            if type(start) is not int or type(end) is not int or not 0 <= start <= end <= 4 * 1024**2:
                raise ValueError('Invalid section source range.')
        if (kind not in ('heading', 'paragraph', 'caption', 'table', 'code') or
                not all(type(n) is int for n in (level, first, last)) or not 1 <= first <= last <= 10_000_000 or
                not isinstance(path, str) or len(path) > 4096 or not isinstance(raw, str) or
                not isinstance(span, list) or not isinstance(rows, list) or bool(rows) != (kind == 'table')):
            raise ValueError('Invalid structural block.')
        locator = f'{reader}:{position}'
        tables = ()
        if rows:
            caption = previous if previous and previous.path == path + '/caption' else None
            raw, tables = _table(version, reader, locator, rows, level, caption)
        text = _normalize(raw)
        if not text.strip():
            raise ValueError('No visible text in section.')
        if len(text) > 50_000:
            raise DocumentError('output_limit', 'Split long sections into smaller paragraphs.')
        if kind == 'heading':
            if not 1 <= level <= 6 or len(text) > 512:
                raise ValueError('Invalid heading.')
            while headings and headings[-1][0] >= level:
                headings.pop()
            headings.append((level, text))
        previous = Section(
            locator, text, tuple(h for _, h in headings), kind=kind, lines=(first, last), path=strip_hidden(path),
            source_range=tuple(span), raw_text=raw if text != raw else None, tables=tables, position=position,
            count=len(blocks),
        )
        yield previous


def _office_sections(blocks, version, reader):
    if not isinstance(blocks, list) or not 1 <= len(blocks) <= 10_000:
        raise ValueError('Invalid section count.')
    pattern = _OFFICE_LOCATORS[reader]
    seen_locators = set()
    previous = None
    for position, block in enumerate(blocks, 1):
        locator, kind, level, raw_headings, path, raw, rows = block
        if (not isinstance(locator, str) or len(locator) > 256 or not pattern.fullmatch(locator) or
                locator in seen_locators or
                kind not in ('heading', 'paragraph', 'caption', 'table', 'notes') or
                type(level) is not int or not isinstance(raw_headings, list) or len(raw_headings) > 8 or
                any(not isinstance(h, str) or len(h) > 512 for h in raw_headings) or
                not isinstance(path, str) or len(path) > 4096 or not isinstance(raw, str) or
                not isinstance(rows, list) or bool(rows) != (kind == 'table')):
            raise ValueError('Invalid Office structural block.')
        seen_locators.add(locator)
        headings = tuple(_normalize(h) for h in raw_headings if h.strip())
        tables = ()
        if rows:
            caption = previous if previous and previous.kind == 'caption' and previous.headings == headings else None
            raw, tables = _table(version, reader, locator, rows, level, caption)
        text = _normalize(raw)
        if not text.strip():
            raise ValueError('No visible text in section.')
        if len(text) > 50_000:
            raise DocumentError('output_limit', 'Split long sections into smaller paragraphs.')
        if kind == 'heading' and (not 1 <= level <= 6 or len(text) > 512):
            raise ValueError('Invalid heading.')
        previous = Section(
            locator, text, headings, kind=kind, path=strip_hidden(path),
            raw_text=raw if text != raw else None, tables=tables, position=position, count=len(blocks),
        )
        yield previous


def sections(payload, version):
    """Keep parser-supplied values out of IDs and derive every cell offset on the host."""
    try:
        result = parser_result(payload)
        office = office_reader(version.parser_profile)
        if result.keys() == {'error'}:
            code = result['error']
            if code == 'missing_extra' and office:
                raise DocumentError('missing_extra', OFFICE_HINT)
            if code in ('encoding', 'empty', 'limit', 'output_limit', 'corrupt', 'encrypted', 'format', 'timeout'):
                kind = 'Office' if office else 'text'
                raise DocumentError(code, f'Cannot read this {kind} document.')
        if office:
            if result.keys() != {'sections'} or office not in OFFICE_READERS:
                raise ValueError('Invalid Office section result or parser profile.')
            yield from _office_sections(result['sections'], version, office)
            return
        reader = text_reader(version.parser_profile)
        if result.keys() != {'sections'} or reader not in TEXT_READERS:
            raise ValueError('Invalid section result or parser profile.')
        yield from _sections(result['sections'], version, reader)
    except (ValueError, TypeError, RecursionError) as exc:
        raise DocumentError('corrupt', 'Invalid document structure.') from exc
