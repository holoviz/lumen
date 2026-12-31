"""Map grid detections to visible PDFium glyphs and convert explicitly reviewed cells."""

import json
import re

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import replace
from datetime import date
from decimal import Decimal
from itertools import product
from uuid import NAMESPACE_URL, uuid5

from .coords import box, quad
from .extractors.pdf import _rotate
from .models import Page, TableCandidate, TableCell

_AMBIGUOUS_DATE = re.compile(r'\d{1,2}[-./]\d{1,2}[-./]\d{2,4}')
_ISO_DATE = re.compile(r'\d{4}([-./])\d\d\1\d\d')
_PLAIN_NUMBER = re.compile(r'[-+]?(?:0|[1-9]\d*)(?:\.\d+)?')
_THOUSANDS_DOT = re.compile(r'[-+]?\d{1,3}\.\d{3}')
_AMBIGUOUS_NUMBER = re.compile(r'[-+()\d.,%\s]+')
_NUMERIC_START = frozenset('0123456789+-().%,')


def _suggest(raw):
    value = raw.strip()
    if not value or (value[0].isascii() and value[0] not in _NUMERIC_START):
        return 'text', None, ()
    # Printable ASCII without spaces has nothing str.split() would remove.
    compact = value if value.isascii() and value.isprintable() and ' ' not in value else ''.join(value.split())
    if _AMBIGUOUS_DATE.fullmatch(compact):
        return 'text', None, ('spaced_date', 'ambiguous_date') if compact != value else ('ambiguous_date',)
    if _ISO_DATE.fullmatch(compact):
        try:
            day = date.fromisoformat(compact.replace('/', '-').replace('.', '-'))
        except ValueError:
            return 'text', None, ('invalid_date',)
        return 'date', day.isoformat(), ('spaced_date',) if compact != value else ()
    if _PLAIN_NUMBER.fullmatch(value) and not _THOUSANDS_DOT.fullmatch(value):
        return ('decimal' if '.' in value else 'integer'), value, ()
    if _AMBIGUOUS_NUMBER.fullmatch(value) and any(c.isdigit() for c in value):
        return 'text', None, ('ambiguous_number',)
    return 'text', None, ()


def _grid(cells):
    if not isinstance(cells, list) or not 1 <= len(cells) <= 4096:
        raise ValueError('Invalid grid size.')
    boxes = []
    for cell in cells:
        if not isinstance(cell, list) or any(type(n) not in (int, float) for n in cell):
            raise ValueError('Invalid cell bounds.')
        boxes.append(box(cell))
    xs = sorted({x for bounds in boxes for x in bounds[::2]})
    ys = sorted({y for bounds in boxes for y in bounds[1::2]})
    if not 3 <= len(xs) <= 65 or len(ys) < 3 or (len(xs) - 1) * (len(ys) - 1) > 4096:
        raise ValueError('Invalid table dimensions.')
    columns = {x: j for j, x in enumerate(xs)}
    rows = {y: i for i, y in enumerate(ys)}
    slots = {}
    spans = {}
    for l, t, r, b in boxes:
        i, j, bottom, right = rows[t], columns[l], rows[b], columns[r]
        if i >= bottom or j >= right:
            raise ValueError('Empty cell.')
        for slot in product(range(i, bottom), range(j, right)):
            if slot in slots:
                raise ValueError('Overlapping cells.')
            slots[slot] = (i, j)
        spans[i, j] = bottom - i, right - j
    return xs, ys, slots, spans


def _bounds(page, xs, ys, row, column, height, width):
    """Undo the displayed media translation, top origin and clockwise rotation, in that order."""
    rotation = page.geometry.rotation
    x, _, _, top = _rotate(page.geometry.media_box, rotation)
    rotated = x + xs[column], top - ys[row + height], x + xs[column + width], top - ys[row]
    return quad(_rotate(rotated, -rotation % 360))


def _positions(page):
    rotation = page.geometry.rotation
    left, _, _, top = _rotate(page.geometry.media_box, rotation)
    for i, glyph in enumerate(page.quads):
        if not glyph or page.text[i].isspace():
            continue
        (x, y), _, (r, b), _ = glyph
        l, low, right, high = _rotate((x, b, r, y), rotation)
        yield i, (l + right) / 2 - left, top - (low + high) / 2


def _evidence(page, offsets):
    ranges = []
    for offset in offsets:
        if ranges and not page.text[ranges[-1][1]:offset].strip():
            ranges[-1] = ranges[-1][0], offset + 1
        else:
            ranges.append((offset, offset + 1))
    return '\n'.join(page.text[a:b] for a, b in ranges), tuple(ranges)


def _candidate(page, method, grid, positions):
    xs, ys, slots, spans = _grid(grid)
    left, bottom, right, top = _rotate(page.geometry.media_box, page.geometry.rotation)
    # Allow sub-point rounding at the sheet edges, but never trust arbitrary helper coordinates.
    if xs[0] < -1 or ys[0] < -1 or xs[-1] > right - left + 1 or ys[-1] > top - bottom + 1:
        raise ValueError('Grid outside the media box.')
    offsets = defaultdict(list)
    above = []
    for offset, x, y in positions:
        slot = bisect_right(ys, y) - 1, bisect_right(xs, x) - 1
        if slot in slots:
            offsets[slots[slot]].append(offset)
        elif xs[0] <= x <= xs[-1] and ys[0] - 30 <= y < ys[0]:
            above.append(offset)
    caption = _evidence(page, above)[0].splitlines()
    caption = next((s for s in reversed(caption) if re.match(r'(?i)table\s+\w', s)), '')
    warnings = set()
    if method == 'horizontal':
        warnings.add('inferred_columns')
    header_rows = 1
    if any(w > 1 or h > 1 for (i, _), (h, w) in spans.items() if not i):
        header_rows = 2
        warnings.add('merged_header')
    if len(ys) <= header_rows + 1:
        return None
    if any(w > 1 or h > 1 for (i, _), (h, w) in spans.items() if i >= header_rows):
        warnings.add('merged_cells')
    rows = [[] for _ in ys[1:]]
    for (i, j), (height, width) in sorted(spans.items()):
        raw, ranges = _evidence(page, offsets[i, j])
        kind, suggestion, issues = _suggest(raw) if i >= header_rows else ('text', None, ())
        if i >= header_rows and (width > 1 or re.search(r'\S[ \t]{3,}\S', raw)):
            issues += ('collapsed_columns',)
        warnings.update(issues)
        rows[i].append(TableCell(
            i, j, raw, ranges, page.page, _bounds(page, xs, ys, i, j, height, width),
            rowspan=height, colspan=width, suggested_type=kind, suggested_value=suggestion, warnings=issues,
        ))
    headers = tuple(' / '.join(dict.fromkeys(
        cell.raw for row in rows[:header_rows] for cell in row
        if cell.column <= j < cell.column + cell.colspan and cell.raw
    )) for j in range(len(xs) - 1))
    populated = [cell for row in rows[header_rows:] for cell in row if cell.raw]
    if not populated or not any(headers):
        return None
    if not any(c.isalpha() for label in headers for c in label):
        warnings.add('uncertain_header')
    if len(set(headers)) != len(headers) or not all(headers) or len({c.column for c in populated}) < len(headers):
        warnings.add('collapsed_columns')
    if (len(populated) < .6 * (len(rows) - header_rows) * len(headers) or
            not any(re.fullmatch(r'[-+()\d.,%\s]+', c.raw) for c in populated)):
        warnings.add('possible_diagram')
    if len(slots) != len(rows) * len(headers):
        warnings.add('incomplete_grid')
    uncertain = {'collapsed_columns', 'possible_diagram', 'incomplete_grid', 'merged_cells', 'uncertain_header'} & warnings
    confidence = .25 if uncertain else .65 if warnings else .9
    key = json.dumps([page.document_id, page.version, page.extraction_id, page.page, method, xs, ys])
    return TableCandidate(
        uuid5(NAMESPACE_URL, key).hex, page.document_id, page.version, page.extraction_id, method,
        caption, headers, tuple(map(tuple, rows)), confidence, tuple(sorted(warnings)), header_rows,
        (page.page,), tuple(xs),
    )


def annotate(page: Page, result: dict) -> Page:
    method, grids = result['method'], result['grids']
    if method not in ('ruled', 'horizontal') or not isinstance(grids, list) or len(grids) > 16:
        raise ValueError('Invalid detector output.')
    if not grids:
        return page
    positions = list(_positions(page))
    tables = []
    seen = set()
    for grid in grids:
        table = _candidate(page, method, grid, positions)
        if not table:
            continue
        for row in table.rows:
            for cell in row:
                for a, b in cell.ranges:
                    if not seen.isdisjoint(range(a, b)):
                        raise ValueError('Conflicting table evidence.')
                    seen.update(range(a, b))
        tables.append(table)
    return replace(page, tables=tuple(tables))


def _continues(first, second):
    return (
        first.pages and second.pages and first.pages[-1] + 1 == second.pages[0] and
        first.document_id == second.document_id and first.version == second.version and
        first.extraction_id == second.extraction_id and first.method == second.method and
        first.confidence >= .5 and second.confidence >= .5 and first.headers == second.headers and
        first.header_rows == second.header_rows and len(first.columns) == len(second.columns) and
        all(abs(a - b) <= 1 for a, b in zip(first.columns, second.columns, strict=True)) and
        (not second.caption or first.caption == second.caption)
    )


def stitch(tables: Iterable[TableCandidate]) -> Iterator[TableCandidate]:
    """Join adjacent continuations for review. Keep the first ID and all physical headers."""
    current = None
    for table in tables:
        if current and _continues(current, table):
            current = replace(current, rows=current.rows + table.rows, pages=current.pages + table.pages,
                              warnings=tuple(sorted(set(current.warnings + table.warnings))),
                              confidence=min(current.confidence, table.confidence))
        else:
            if current:
                yield current
            current = table
    if current:
        yield current


def _convert(raw, kind):
    if kind == 'text':
        return raw
    value = raw.strip()
    if not value:
        return None
    if kind == 'integer' and re.fullmatch(r'[+-]?[0-9]+', value):
        number = int(value)
        if -(2**63) <= number < 2**63:
            return number
    if kind == 'decimal' and re.fullmatch(r'[+-]?[0-9]+(?:\.[0-9]+)?', value):
        return Decimal(value)
    if kind == 'date' and re.fullmatch(r'[0-9]{4}-[0-9]{2}-[0-9]{2}', value):
        return date.fromisoformat(value)
    raise ValueError('Invalid cell.')


def reviewed_table(candidate: TableCandidate, columns: tuple[tuple[str, str], ...]):
    """Convert each physical column without guessing a locale, rounding or dropping rows."""
    import pyarrow as pa

    if len(columns) != len(candidate.headers) or not columns:
        raise ValueError('Review every column.')
    rows = candidate.data_rows
    if not rows or any(not row for row in candidate.rows) or any(
        len(row) != len(columns) or any(
            cell.column != j or cell.rowspan != 1 or cell.colspan != 1 for j, cell in enumerate(row)
        ) for row in rows
    ):
        raise ValueError('Only complete, unmerged data rows can be published.')
    types = {'text': pa.string(), 'integer': pa.int64(), 'date': pa.date32()}
    arrays = {}
    for j, (name, kind) in enumerate(columns):
        if kind not in (*types, 'decimal') or name in arrays:
            raise ValueError('Specify unique names and a supported column type.')
        values = []
        for i, row in enumerate(rows, 1):
            try:
                values.append(_convert(row[j].raw, kind))
            except ValueError as exc:
                raise ValueError(f'Cannot convert row {i}, column {name} to {kind}.') from exc
        if kind == 'decimal':
            numbers = [v for v in values if v is not None]
            scale = max((-v.as_tuple().exponent for v in numbers), default=0)
            if scale > 38 or any(not v.is_zero() and v.adjusted() + 1 + scale > 38 for v in numbers):
                raise ValueError(f'Column {name} exceeds decimal precision.')
            dtype = pa.decimal128(38, scale)
        else:
            dtype = types[kind]
        arrays[name] = pa.array(values, type=dtype)
    return pa.table(arrays)
