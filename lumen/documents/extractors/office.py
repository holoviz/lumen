"""Standalone Office (DOCX, PPTX, XLSX) reader for the local subprocess and hosted parser image."""

from __future__ import annotations

import importlib.util
import io
import json
import posixpath
import re
import runpy
import sys
import time
import xml.etree.ElementTree as ET
import zipfile

from datetime import date, datetime, time as dt_time
from pathlib import Path

if __package__:
    from . import archives
else:
    _spec = importlib.util.spec_from_file_location('_lumen_archives', Path(__file__).with_name('archives.py'))
    assert _spec is not None and _spec.loader is not None
    archives = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = archives
    _spec.loader.exec_module(archives)

MAX_BYTES = 10 * 1024**2
MAX_SECTIONS = 10_000
MAX_CELLS = 4096
MAX_COLS = 256
MAX_SHEETS = 64
MAX_SHEET_ROWS = 10_000
MAX_SHEET_COLS = 256
MAX_WORKBOOK_CELLS = 100_000
MAX_GROUP_DEPTH = 16

_W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
_P = '{http://schemas.openxmlformats.org/presentationml/2006/main}'
_R = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'
_S = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
_REL = '{http://schemas.openxmlformats.org/package/2006/relationships}'
_CELL_REF = re.compile(r'^([A-Z]{1,3})([1-9]\d*)$')
_SIMPLE_SHEET = re.compile(r'^[A-Za-z0-9_.\-]+$')


def _check_time(deadline: float) -> None:
    if time.monotonic() > deadline:
        raise archives.ArchiveError('timeout', 'Office extraction timed out.')


def _bool_attr(elem, attr: str) -> bool:
    if elem is None:
        return False
    val = elem.get(attr)
    return val is None or val.strip().lower() not in ('0', 'false', 'off', 'none')


def _col_index(letters: str) -> int:
    value = 0
    for ch in letters:
        value = value * 26 + (ord(ch) - 64)
    return value


def _col_letters(index: int) -> str:
    chars = []
    while index > 0:
        index, rem = divmod(index - 1, 26)
        chars.append(chr(65 + rem))
    return ''.join(reversed(chars))


def _sheet_ref(name: str) -> str:
    clean = name[:64]
    return clean if _SIMPLE_SHEET.fullmatch(clean) else f"'{clean.replace(chr(39), chr(39) * 2)}'"


def _add_cell_flag(entry: list, flag: str) -> None:
    if len(entry) == 3:
        entry.append([flag])
    elif flag not in entry[3]:
        entry[3].append(flag)


def _parse_cell_ref(ref: str) -> tuple[int, int] | None:
    match = _CELL_REF.fullmatch(ref.strip().upper())
    if not match:
        return None
    row_str = match.group(2)
    row = MAX_SHEET_ROWS + 1 if len(row_str) > 9 else int(row_str)
    return row, _col_index(match.group(1))


def _parse_range(ref: str) -> tuple[int, int, int, int] | None:
    parts = ref.strip().split(':')
    start = _parse_cell_ref(parts[0])
    end = _parse_cell_ref(parts[-1]) if len(parts) <= 2 else None
    if not start or not end:
        return None
    return min(start[0], end[0]), min(start[1], end[1]), max(start[0], end[0]), max(start[1], end[1])


def _docx_visible_text(p_elem) -> str:
    parts: list[str] = []

    def walk(node):
        for child in node:
            tag = child.tag
            if tag in (f'{_W}del', f'{_W}moveFrom', f'{_W}pPr', f'{_W}rPr', f'{_W}fldData'):
                continue
            if tag == f'{_W}r':
                rpr = child.find(f'{_W}rPr')
                if rpr is not None and (_bool_attr(rpr.find(f'{_W}vanish'), f'{_W}val') or
                                        _bool_attr(rpr.find(f'{_W}webHidden'), f'{_W}val')):
                    continue
                for leaf in child:
                    if leaf.tag == f'{_W}t' and leaf.text:
                        parts.append(leaf.text)
                    elif leaf.tag == f'{_W}tab':
                        parts.append('\t')
                    elif leaf.tag in (f'{_W}br', f'{_W}cr'):
                        parts.append('\n')
            elif tag in (f'{_W}hyperlink', f'{_W}ins', f'{_W}sdt', f'{_W}sdtContent', f'{_W}smartTag'):
                walk(child)

    walk(p_elem)
    return ''.join(parts)


def _docx_heading_level(paragraph) -> int:
    name = (getattr(paragraph.style, 'name', '') or '').strip()
    if name == 'Title':
        return 1
    if match := re.fullmatch(r'Heading\s+([1-6])', name, re.IGNORECASE):
        return int(match.group(1))
    ppr = paragraph._p.find(f'{_W}pPr')
    outline = ppr.find(f'{_W}outlineLvl') if ppr is not None else None
    raw = outline.get(f'{_W}val') if outline is not None else None
    return int(raw) + 1 if raw is not None and raw.isdigit() and int(raw) <= 5 else 0


def _docx_table_rows(tbl_elem, deadline: float):
    raw_rows, header_count, leading_header, active_vmerge = [], 0, True, {}
    for tr in tbl_elem.findall(f'{_W}tr'):
        _check_time(deadline)
        trpr = tr.find(f'{_W}trPr')
        is_header = trpr is not None and trpr.find(f'{_W}tblHeader') is not None
        row_entries, col, next_vmerge, extended = [], 0, {}, {}
        for tc in tr.findall(f'{_W}tc'):
            tcpr = tc.find(f'{_W}tcPr')
            gs = tcpr.find(f'{_W}gridSpan') if tcpr is not None else None
            span = max(1, min(int(gs.get(f'{_W}val')), MAX_COLS - col)) if gs is not None and gs.get(f'{_W}val', '').isdigit() else 1
            vm = tcpr.find(f'{_W}vMerge') if tcpr is not None else None
            vmerge_val = (vm.get(f'{_W}val') or 'continue').lower() if vm is not None else None
            if vmerge_val == 'continue' and col in active_vmerge:
                origin = active_vmerge[col]
                extended[id(origin)] = origin
                for c in range(col, col + span):
                    next_vmerge[c] = origin
                col += span
                continue
            text = '\n'.join(line for p in tc.iter(f'{_W}p') if (line := _docx_visible_text(p).strip()))
            entry = [text, 1, span]
            row_entries.append(entry)
            if vmerge_val == 'restart':
                for c in range(col, col + span):
                    next_vmerge[c] = entry
            col += span
            if col > MAX_COLS:
                raise archives.ArchiveError('output_limit', 'Table exceeds maximum column count.')
        active_vmerge = next_vmerge
        if row_entries:
            for origin in extended.values():
                origin[1] += 1
            if leading_header and is_header:
                header_count += 1
            else:
                leading_header = False
            raw_rows.append(row_entries)
        elif extended:
            for origin in extended.values():
                _add_cell_flag(origin, 'merged_cells')
    return (header_count or (1 if len(raw_rows) >= 2 else 0)), raw_rows


def _extract_docx(data: bytes, deadline: float):
    try:
        from docx import Document
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError as exc:
        raise archives.ArchiveError('missing_extra', 'python-docx is not installed.') from exc

    doc = Document(io.BytesIO(data))
    headings: list[tuple[int, str]] = []
    section_num, para_num, table_num, sections = 1, 0, 0, []
    for item in doc.iter_inner_content():
        _check_time(deadline)
        if isinstance(item, Paragraph):
            para_num += 1
            text = _docx_visible_text(item._p)
            ppr = item._p.find(f'{_W}pPr')
            if text.strip():
                level = _docx_heading_level(item)
                style = (getattr(item.style, 'name', '') or '').strip().lower()
                if level:
                    while headings and headings[-1][0] >= level:
                        headings.pop()
                    headings.append((level, text.strip()[:512]))
                    kind = 'heading'
                else:
                    kind = 'caption' if style.startswith('caption') else 'paragraph'
                sections.append([
                    f'docx:s{section_num}/p{para_num}', kind, level, [h for _, h in headings],
                    f'section-{section_num}/paragraph-{para_num}', text, [],
                ])
            if ppr is not None and ppr.find(f'{_W}sectPr') is not None:
                section_num += 1
        elif isinstance(item, Table):
            table_num += 1
            header_count, rows = _docx_table_rows(item._tbl, deadline)
            if rows and any(cell[0].strip() for row in rows for cell in row):
                if sum(map(len, rows)) > MAX_CELLS:
                    raise archives.ArchiveError('output_limit', 'DOCX table exceeds cell limit.')
                sections.append([
                    f'docx:s{section_num}/t{table_num}', 'table', header_count, [h for _, h in headings],
                    f'section-{section_num}/table-{table_num}', '', rows,
                ])
        if len(sections) > MAX_SECTIONS:
            raise archives.ArchiveError('output_limit', 'Document exceeds section limit.')
    return sections


def _pptx_shape_hidden(shape) -> bool:
    for tag in (f'{_P}nvSpPr', f'{_P}nvGraphicFramePr', f'{_P}nvGrpSpPr', f'{_P}nvPicPr', f'{_P}nvCxnSpPr'):
        nv = shape._element.find(tag)
        cnv = nv.find(f'{_P}cNvPr') if nv is not None else None
        if cnv is not None and (cnv.get('hidden') or '').strip().lower() in ('1', 'true'):
            return True
    return False


def _pptx_table_rows(table, deadline: float):
    raw_rows, covering, n_rows = [], {}, len(table.rows)
    for r_idx, row in enumerate(table.rows):
        _check_time(deadline)
        row_entries = []
        for cell in row.cells:
            tc = cell._tc
            if ((tc.get('hMerge') or '').strip().lower() in ('1', 'true') or
                    (tc.get('vMerge') or '').strip().lower() in ('1', 'true')):
                continue
            text = '\n'.join(line for p in cell.text_frame.paragraphs if (line := p.text.strip())) if cell.text_frame else ''
            rspan, cspan = max(1, int(tc.get('rowSpan') or 1)), max(1, int(tc.get('gridSpan') or 1))
            entry = [text, rspan, cspan]
            row_entries.append(entry)
            if rspan > 1:
                for rr in range(r_idx + 1, min(r_idx + rspan, n_rows)):
                    covering.setdefault(rr, []).append(entry)
        if row_entries:
            raw_rows.append(row_entries)
        else:
            for origin in covering.get(r_idx, ()):
                if origin[1] > 1:
                    origin[1] -= 1
                    _add_cell_flag(origin, 'merged_cells')
    return (1 if getattr(table, 'first_row', True) and len(raw_rows) >= 2 else 0), raw_rows


def _extract_pptx(data: bytes, deadline: float):
    try:
        from pptx import Presentation
        from pptx.enum.shapes import MSO_SHAPE_TYPE
    except ImportError as exc:
        raise archives.ArchiveError('missing_extra', 'python-pptx is not installed.') from exc

    prs = Presentation(io.BytesIO(data))
    sections = []
    for slide_idx, slide in enumerate(prs.slides, 1):
        _check_time(deadline)
        if (slide._element.get('show') or '').strip().lower() in ('0', 'false'):
            continue
        title_shape = slide.shapes.title
        title_text = (' '.join(title_shape.text_frame.text.split())[:200]
                      if title_shape is not None and not _pptx_shape_hidden(title_shape) and title_shape.has_text_frame else '')
        slide_label = f'Slide {slide_idx}: {title_text}' if title_text else f'Slide {slide_idx}'
        shape_num = table_num = 0

        def walk_shapes(shapes, depth: int, s_idx=slide_idx, s_label=slide_label, t_shape=title_shape):
            nonlocal shape_num, table_num
            if depth > MAX_GROUP_DEPTH:
                raise archives.ArchiveError('limit', 'Slide shape grouping exceeds nesting limit.')
            for shape in shapes:
                _check_time(deadline)
                if _pptx_shape_hidden(shape):
                    continue
                if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
                    walk_shapes(shape.shapes, depth + 1, s_idx, s_label, t_shape)
                elif shape.has_table:
                    table_num += 1
                    header_count, rows = _pptx_table_rows(shape.table, deadline)
                    if rows and any(cell[0].strip() for row in rows for cell in row):
                        if sum(map(len, rows)) > MAX_CELLS:
                            raise archives.ArchiveError('output_limit', 'Slide table exceeds cell limit.')
                        sections.append([
                            f'pptx:slide-{s_idx}/table-{table_num}', 'table', header_count, [s_label],
                            f'slide-{s_idx}/table-{table_num}', '', rows,
                        ])
                elif shape.has_text_frame:
                    text = '\n'.join(p.text for p in shape.text_frame.paragraphs if p.text.strip())
                    if text.strip():
                        shape_num += 1
                        is_title = t_shape is not None and shape._element is t_shape._element
                        sections.append([
                            f'pptx:slide-{s_idx}/shape-{shape_num}', 'heading' if is_title else 'paragraph',
                            1 if is_title else 0, [s_label], f'slide-{s_idx}/shape-{shape_num}', text, [],
                        ])
                if len(sections) > MAX_SECTIONS:
                    raise archives.ArchiveError('output_limit', 'Presentation exceeds section limit.')

        walk_shapes(slide.shapes, 0)
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
            notes = '\n'.join(p.text for p in slide.notes_slide.notes_text_frame.paragraphs if p.text.strip())
            if notes.strip():
                sections.append([
                    f'pptx:slide-{slide_idx}/notes', 'notes', 0, [slide_label, 'Speaker notes'],
                    f'slide-{slide_idx}/notes', notes, [],
                ])
                if len(sections) > MAX_SECTIONS:
                    raise archives.ArchiveError('output_limit', 'Presentation exceeds section limit.')
    return sections


def _xlsx_sheet_paths(zf: zipfile.ZipFile) -> list[tuple[str, str, str]]:
    wb_path = 'xl/workbook.xml'
    if '_rels/.rels' in zf.namelist():
        for rel in ET.fromstring(zf.read('_rels/.rels')).findall(f'{_REL}Relationship'):
            if (rel.get('Type') or '').strip().rsplit('/', 1)[-1].lower() == 'officedocument' and (target := (rel.get('Target') or '').strip()):
                wb_path = archives._resolve_rel_target('_rels/.rels', target)
                break
    wb_dir = posixpath.dirname(wb_path)
    rels_path = posixpath.join(wb_dir, '_rels', f'{posixpath.basename(wb_path)}.rels') if wb_dir else f'_rels/{wb_path}.rels'
    rels = {}
    if rels_path in zf.namelist():
        for rel in ET.fromstring(zf.read(rels_path)).findall(f'{_REL}Relationship'):
            rid, target = rel.get('Id', ''), rel.get('Target', '')
            if rid and target:
                rels[rid] = archives._resolve_rel_target(rels_path, target)
    sheets_elem = ET.fromstring(zf.read(wb_path)).find(f'{_S}sheets')
    if sheets_elem is None:
        return []
    return [(s.get('name', ''), (s.get('state') or 'visible').lower(), rels.get(s.get(f'{_R}id', ''), ''))
            for s in sheets_elem.findall(f'{_S}sheet')]


def _xlsx_sheet_metadata(zf: zipfile.ZipFile, path: str, deadline: float):
    hidden_rows, hidden_cols, merges, uncached_by_row = set(), set(), {}, {}
    current_cell, has_formula, has_value = None, False, False
    last_row = last_col = 0
    with zf.open(path, 'r') as stream:
        for idx, (event, elem) in enumerate(ET.iterparse(stream, events=('start', 'end'))):
            if idx & 2047 == 0:
                _check_time(deadline)
            tag = elem.tag
            if event == 'start':
                if tag == f'{_S}dimension':
                    bounds = _parse_range(elem.get('ref', ''))
                    if bounds and (bounds[2] > MAX_SHEET_ROWS or bounds[3] > MAX_SHEET_COLS):
                        raise archives.ArchiveError('limit', 'Worksheet exceeds row or column limit.')
                elif tag == f'{_S}col' and (elem.get('hidden') or '').strip().lower() in ('1', 'true'):
                    lo, hi = int(elem.get('min') or 0), min(int(elem.get('max') or 0), MAX_SHEET_COLS)
                    if 1 <= lo <= hi:
                        hidden_cols.update(range(lo, hi + 1))
                elif tag == f'{_S}row':
                    r_attr = elem.get('r')
                    if r_attr:
                        if not r_attr.isdigit():
                            raise archives.ArchiveError('corrupt', 'Invalid worksheet row index.')
                        if len(r_attr) > 9:
                            raise archives.ArchiveError('limit', 'Worksheet exceeds row limit.')
                        r_num = int(r_attr)
                        if r_num < 1:
                            raise archives.ArchiveError('corrupt', 'Invalid worksheet row index.')
                    else:
                        r_num = last_row + 1
                    if r_num > MAX_SHEET_ROWS:
                        raise archives.ArchiveError('limit', 'Worksheet exceeds row limit.')
                    last_row, last_col = r_num, 0
                    if (elem.get('hidden') or '').strip().lower() in ('1', 'true'):
                        hidden_rows.add(r_num)
                elif tag == f'{_S}c':
                    c_attr = elem.get('r')
                    if c_attr:
                        current_cell = _parse_cell_ref(c_attr)
                        if current_cell is None:
                            raise archives.ArchiveError('corrupt', 'Invalid worksheet cell reference.')
                        last_col = current_cell[1]
                    elif last_row >= 1:
                        last_col += 1
                        current_cell = (last_row, last_col)
                    else:
                        current_cell = None
                    if current_cell is not None and (current_cell[0] > MAX_SHEET_ROWS or current_cell[1] > MAX_SHEET_COLS):
                        raise archives.ArchiveError('limit', 'Worksheet exceeds row or column limit.')
                    has_formula, has_value = False, False
                elif tag == f'{_S}f' and current_cell is not None:
                    has_formula = True
                elif tag == f'{_S}mergeCell' and (bounds := _parse_range(elem.get('ref', ''))):
                    if bounds[2] > MAX_SHEET_ROWS or bounds[3] > MAX_SHEET_COLS:
                        raise archives.ArchiveError('limit', 'Worksheet merge exceeds row or column limit.')
                    if len(merges) >= MAX_WORKBOOK_CELLS:
                        raise archives.ArchiveError('limit', 'Worksheet exceeds merged cell limit.')
                    merges[(bounds[0], bounds[1])] = (bounds[2], bounds[3])
            elif tag == f'{_S}v' and current_cell is not None and elem.text not in (None, ''):
                has_value = True
            elif tag == f'{_S}c':
                if current_cell is not None and has_formula and not has_value:
                    uncached_by_row.setdefault(current_cell[0], set()).add(current_cell[1])
                current_cell = None
                elem.clear()
            elif tag in (f'{_S}row', f'{_S}col', f'{_S}mergeCell', f'{_S}dimension'):
                elem.clear()
    return hidden_rows, hidden_cols, merges, uncached_by_row


def _format_cell(value) -> str:
    if value is None:
        return ''
    if isinstance(value, bool):
        return 'TRUE' if value else 'FALSE'
    if isinstance(value, datetime):
        return value.date().isoformat() if (value.hour, value.minute, value.second, value.microsecond) == (0, 0, 0, 0) else value.isoformat(sep=' ')
    if isinstance(value, (date, dt_time)):
        return value.isoformat()
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    return str(value)


def _xlsx_emit_band(sheet_name: str, band, merges, uncached_by_row, hidden_cols):
    visible_rows = [r for r, _ in band]
    row_set = set(visible_rows)
    band_r1, band_r2 = visible_rows[0], visible_rows[-1]
    band_merges = [
        (vr, mc1, mc2) for (mr1, mc1), (mr2, mc2) in merges.items()
        if mr1 <= band_r2 and mr2 >= band_r1 and (vr := [r for r in range(mr1, mr2 + 1) if r in row_set])
    ]
    used_cols = {c for _, cells in band for c in cells}
    for _, mc1, mc2 in band_merges:
        used_cols.update(c for c in range(mc1, mc2 + 1) if c not in hidden_cols)
    if not used_cols:
        return None
    vis_cols = [c for c in range(min(used_cols), max(used_cols) + 1) if c not in hidden_cols]
    if not vis_cols:
        return None
    col_set = set(vis_cols)
    start_a1, end_a1 = f'{_col_letters(vis_cols[0])}{visible_rows[0]}', f'{_col_letters(vis_cols[-1])}{visible_rows[-1]}'
    a1_range = start_a1 if start_a1 == end_a1 else f'{start_a1}:{end_a1}'
    locator, path = f'xlsx:{_sheet_ref(sheet_name)}!{a1_range}', f'{sheet_name}!{a1_range}'

    if len(visible_rows) >= 2 and len(vis_cols) >= 2:
        if len(visible_rows) * len(vis_cols) > MAX_CELLS:
            raise archives.ArchiveError('output_limit', 'Worksheet table range exceeds cell limit.')
        covered, merge_spans = set(), []
        for vr, mc1, mc2 in band_merges:
            vc = [c for c in range(mc1, mc2 + 1) if c in col_set]
            if vc:
                merge_spans.append((vr, vc))
                covered.update((r, c) for r in vr for c in vc if (r, c) != (vr[0], vc[0]))
        kept_band = [(r, cells) for r, cells in band if any((r, c) not in covered for c in vis_cols)]
        if kept_band:
            kept_row_set = {r for r, _ in kept_band}
            spans, collapsed_merges = {}, set()
            for vr, vc in merge_spans:
                kept_vr = [r for r in vr if r in kept_row_set]
                if kept_vr:
                    origin = (kept_vr[0], vc[0])
                    spans[origin] = (len(kept_vr), len(vc))
                    if len(kept_vr) < len(vr):
                        collapsed_merges.add(origin)
            rows, has_text = [], False
            for r, cells in kept_band:
                row_entries = []
                row_uncached = uncached_by_row.get(r, ())
                for c in vis_cols:
                    if (r, c) in covered:
                        continue
                    val = cells.get(c, '')
                    has_text = has_text or bool(val.strip())
                    h, w = spans.get((r, c), (1, 1))
                    entry = [val, h, w]
                    if c in row_uncached:
                        _add_cell_flag(entry, 'uncached_formula')
                    if (r, c) in collapsed_merges:
                        _add_cell_flag(entry, 'merged_cells')
                    row_entries.append(entry)
                rows.append(row_entries)
            return [locator, 'table', 1, [sheet_name], path, '', rows] if has_text else None

    text = '\n'.join(line for _, cells in band if (line := ' '.join(cells[c].strip() for c in vis_cols if cells.get(c, '').strip())))
    if not text.strip():
        return None
    return [locator, 'caption' if len(visible_rows) == 1 and len(vis_cols) == 1 else 'paragraph', 0, [sheet_name], path, text, []]


def _extract_xlsx(data: bytes, deadline: float):
    try:
        import openpyxl
    except ImportError as exc:
        raise archives.ArchiveError('missing_extra', 'openpyxl is not installed.') from exc

    with zipfile.ZipFile(io.BytesIO(data), 'r') as zf:
        sheet_specs = _xlsx_sheet_paths(zf)
        if len(sheet_specs) > MAX_SHEETS:
            raise archives.ArchiveError('limit', 'Workbook exceeds sheet count limit.')
        meta_by_name = {
            name: _xlsx_sheet_metadata(zf, path, deadline)
            for name, state, path in sheet_specs
            if state == 'visible' and path and path in zf.namelist()
        }

    wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    sections, total_cells = [], 0
    try:
        for ws in wb.worksheets:
            _check_time(deadline)
            if getattr(ws, 'sheet_state', 'visible') != 'visible':
                continue
            if (ws.max_row and ws.max_row > MAX_SHEET_ROWS) or (ws.max_column and ws.max_column > MAX_SHEET_COLS):
                raise archives.ArchiveError('limit', 'Worksheet exceeds row or column limit.')
            hidden_rows, hidden_cols, merges, uncached_by_row = meta_by_name.get(ws.title, (set(), set(), {}, {}))
            merge_rows = set()
            if merges:
                intervals = sorted((mr1, mr2) for (mr1, _), (mr2, _) in merges.items())
                cur_lo, cur_hi = intervals[0]
                for lo, hi in intervals[1:]:
                    if lo <= cur_hi + 1:
                        cur_hi = max(cur_hi, hi)
                    else:
                        merge_rows.update(range(cur_lo, cur_hi + 1))
                        cur_lo, cur_hi = lo, hi
                merge_rows.update(range(cur_lo, cur_hi + 1))
            bands, current = [], []
            for r_idx, row in enumerate(ws.iter_rows(values_only=True), 1):
                if r_idx & 255 == 0:
                    _check_time(deadline)
                if r_idx > MAX_SHEET_ROWS or len(row) > MAX_SHEET_COLS:
                    raise archives.ArchiveError('limit', 'Worksheet exceeds row or column limit.')
                if r_idx in hidden_rows:
                    continue
                row_uncached = uncached_by_row.get(r_idx, ())
                cells = {}
                for c_idx, raw_val in enumerate(row, 1):
                    if c_idx in hidden_cols:
                        continue
                    formatted = _format_cell(raw_val)
                    if formatted.strip():
                        cells[c_idx] = formatted
                        total_cells += 1
                    elif c_idx in row_uncached:
                        cells[c_idx] = ''
                        total_cells += 1
                for uc in row_uncached:
                    if uc not in hidden_cols and uc not in cells:
                        cells[uc] = ''
                        total_cells += 1
                if total_cells > MAX_WORKBOOK_CELLS:
                    raise archives.ArchiveError('output_limit', 'Workbook exceeds cell budget.')
                if cells or (current and r_idx in merge_rows):
                    current.append((r_idx, cells))
                elif current:
                    bands.append(current)
                    current = []
            if current:
                bands.append(current)
            for band in bands:
                _check_time(deadline)
                if block := _xlsx_emit_band(ws.title, band, merges, uncached_by_row, hidden_cols):
                    sections.append(block)
                    if len(sections) > MAX_SECTIONS:
                        raise archives.ArchiveError('output_limit', 'Workbook exceeds section limit.')
    finally:
        wb.close()
    return sections


def extract(data: bytes, kind: str, limits: archives.ArchiveLimits | None = None) -> dict:
    """Validate an OOXML archive and extract native structural blocks."""
    limits = limits or archives.ArchiveLimits()
    deadline = time.monotonic() + limits.max_seconds
    try:
        archives.validate_ooxml(data, kind, limits)
        reader = {'docx': _extract_docx, 'pptx': _extract_pptx, 'xlsx': _extract_xlsx}[kind]
        sections = reader(data, deadline)
    except archives.ArchiveError as exc:
        return {'error': exc.code}
    except (ValueError, KeyError, TypeError, zipfile.BadZipFile, ET.ParseError, RecursionError):
        return {'error': 'corrupt'}
    return {'sections': sections} if sections else {'error': 'empty'}


if __name__ == '__main__':
    import resource

    # Prevent optional numerical imports (openpyxl -> numpy -> OpenBLAS) from
    # spawning threads inside the isolated helper where Linux sets RLIMIT_NPROC=0.
    sys.modules.setdefault('numpy', None)
    sys.modules.setdefault('pandas', None)
    pdf = runpy.run_path(str(Path(__file__).with_name('pdf.py')))
    rss, seconds = int(sys.argv[3]), int(sys.argv[4])
    pdf['limit_resources'](resource, rss, seconds)
    limits = archives.ArchiveLimits(max_compressed_bytes=MAX_BYTES, max_seconds=max(1.0, float(seconds) - 1.0))
    result = extract(sys.stdin.buffer.read(MAX_BYTES + 1), sys.argv[2], limits=limits)
    sys.stdout.buffer.write(json.dumps(result, ensure_ascii=False).encode())
