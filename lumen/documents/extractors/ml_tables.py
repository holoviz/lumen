"""Optional local ML table second pass (Docling adapter), mapper and evaluator.

Only the isolated helper process imports ``docling`` or model runtimes. Host code
stays dependency-free, maps returned boxes back to unrotated PDF user space, flags
uncertain cells and conflicting numbers, cites regions when cell boxes are missing,
and preserves original candidates whenever weights are missing or inference fails.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import math
import os
import re
import runpy
import stat
import sys
import time
import tracemalloc

from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from io import BytesIO
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

MAX_ML_PAGES = 25
MAX_ML_PIXELS = 12_000_000
DEFAULT_ML_DPI = 144
ML_TABLES_SUFFIX = ':ml-v1:'
_WEIGHT_SUFFIXES = frozenset(('.safetensors', '.bin', '.onnx', '.pt', '.pth'))
_MAX_WEIGHT_FILES = 512
_MAX_TABLES_PER_PAGE = 16
_MAX_COLUMNS = 64
_MAX_POSITIONS = 4096
_MAX_PAYLOAD_BYTES = 2 * 1024 * 1024
_NUMBER_RE = re.compile(r'[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?')
# Keep in sync with lumen.documents.extractors.base.COPYLEFT_MODULES; this helper runs without the package.
_COPYLEFT_ROOTS = frozenset(('camelot', 'fitz', 'marker', 'nougat', 'pymupdf', 'pymupdf4llm', 'surya'))

ML_ERROR_EXPLANATIONS: Mapping[str, str] = {
    'ml_missing_extra': 'Optional ML table dependencies (lumen[docs-ml]) are not installed; preserved original candidates.',
    'ml_missing_weights': 'Preprovisioned local model weights are missing or incomplete; preserved original candidates.',
    'ml_extractor_disabled': 'The requested ML table extractor is not approved and enabled; preserved original candidates.',
    'ml_copyleft_blocked': 'A forbidden copyleft dependency was detected; refused ML extraction and preserved original candidates.',
    'ml_timeout': 'ML table extraction exceeded the configured time budget; preserved original candidates.',
    'ml_memory_limit': 'ML table extraction exceeded the configured memory budget; preserved original candidates.',
    'ml_pixel_limit': 'Page raster exceeded the configured pixel budget; preserved original candidates.',
    'ml_output_limit': 'ML table output exceeded the configured output budget; preserved original candidates.',
    'ml_invalid_output': 'ML table extractor returned malformed or out-of-bounds geometry; preserved original candidates.',
    'ml_failed': 'ML table extractor failed during inference; preserved original candidates.',
    'ml_containment_required': 'Hosted ML table extraction requires a matching contained parser image; preserved original candidates.',
}


class _CopyleftBlockedError(ImportError):
    """Raised by the helper import hook when a forbidden copyleft module is imported."""


class _CopyleftBlocker:
    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> None:
        root = fullname.partition('.')[0].lower().replace('-', '_')
        if root in _COPYLEFT_ROOTS:
            raise _CopyleftBlockedError(f'Forbidden copyleft module {root!r} is blocked.')


def _has_copyleft_module() -> bool:
    return any(m.partition('.')[0].lower().replace('-', '_') in _COPYLEFT_ROOTS for m in list(sys.modules))


def _check_weights_dir(root: Path, required_files: Sequence[str] = ()) -> tuple[list[Path], int]:
    if not root.is_absolute() or not root.is_dir():
        raise FileNotFoundError('Preprovisioned weights directory is missing or not absolute.')
    resolved_root = root.resolve()
    files, total_bytes, has_weights = [], 0, False
    for dirpath, dirnames, filenames in os.walk(resolved_root, followlinks=False):
        current = Path(dirpath)
        dirnames.sort()
        for name in (*dirnames, *sorted(filenames)):
            entry = current / name
            info = entry.lstat()
            if stat.S_ISLNK(info.st_mode):
                raise ValueError('Weights directory must not contain symlinks.')
            resolved = entry.resolve()
            if not resolved.is_relative_to(resolved_root):
                raise ValueError('Weights directory contains an entry escaping its root.')
            if not stat.S_ISREG(info.st_mode):
                continue
            files.append(resolved)
            if len(files) > _MAX_WEIGHT_FILES:
                raise ValueError('Weights directory exceeds file count limit.')
            total_bytes += info.st_size
            if info.st_size > 0 and resolved.suffix.lower() in _WEIGHT_SUFFIXES:
                has_weights = True
    files.sort(key=lambda path: path.relative_to(resolved_root).as_posix())
    verified = set(files)
    for rel in required_files:
        cand = (resolved_root / rel).resolve()
        if cand not in verified or cand.stat().st_size <= 0:
            raise FileNotFoundError(f'Missing required weight artifact: {rel}')
    if not has_weights:
        raise FileNotFoundError('No non-empty model weight files found in weights directory.')
    return files, total_bytes


def _docling_page(data: bytes, number: int, weights_dir: Path, dpi: int, unit: float, pixels: int) -> dict[str, Any]:
    os.environ.update({
        'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1',
        'DOCLING_ARTIFACTS_PATH': str(weights_dir),
        'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
        'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1',
        'TOKENIZERS_PARALLELISM': 'false',
    })
    try:
        _check_weights_dir(weights_dir)
    except (OSError, ValueError):
        return {'error': 'ml_missing_weights'}
    try:
        import pypdfium2 as pdfium
    except ImportError:
        return {'error': 'ml_missing_extra'}

    with pdfium.PdfDocument(data) as doc:
        if not 1 <= number <= len(doc):
            return {'error': 'invalid_page'}
        page = doc[number - 1]
        try:
            scale = dpi / 72.0 * unit
            w, h = (math.ceil(n * scale) for n in page.get_size())
            if min(w, h) <= 0 or w * h > min(pixels, MAX_ML_PIXELS):
                return {'error': 'ml_pixel_limit'}
        finally:
            page.close()

    if _has_copyleft_module():
        return {'error': 'ml_copyleft_blocked'}
    blocker = _CopyleftBlocker()
    sys.meta_path.insert(0, blocker)
    try:
        try:
            from docling.backend.pypdfium2_backend import (
                PyPdfiumDocumentBackend,
            )
            from docling.datamodel.base_models import (
                DocumentStream, InputFormat,
            )
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            from docling.document_converter import (
                DocumentConverter, PdfFormatOption,
            )
        except _CopyleftBlockedError:
            return {'error': 'ml_copyleft_blocked'}
        except ImportError:
            return {'error': 'ml_missing_extra'}

        if _has_copyleft_module():
            return {'error': 'ml_copyleft_blocked'}

        options = PdfPipelineOptions(
            artifacts_path=weights_dir, do_ocr=False, do_table_structure=True,
            generate_page_images=False, images_scale=dpi / 72.0,
        )
        for flag in ('enable_remote_services', 'do_picture_classification', 'do_picture_description',
                     'do_code_enrichment', 'do_formula_enrichment'):
            if hasattr(options, flag):
                setattr(options, flag, False)

        try:
            converter = DocumentConverter(format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=options, backend=PyPdfiumDocumentBackend),
            })
            document = converter.convert(DocumentStream(name='input.pdf', stream=BytesIO(data)), page_range=(number, number)).document
        except _CopyleftBlockedError:
            return {'error': 'ml_copyleft_blocked'}
        if _has_copyleft_module():
            return {'error': 'ml_copyleft_blocked'}
    finally:
        if blocker in sys.meta_path:
            sys.meta_path.remove(blocker)
    page_info = document.pages.get(number)
    page_w = float(page_info.size.width) if page_info is not None else 0.0
    page_h = float(page_info.size.height) if page_info is not None else 0.0
    tables = []
    for item in getattr(document, 'tables', ()) or ():
        prov = next((p for p in (getattr(item, 'prov', None) or ()) if getattr(p, 'page_no', None) == number), None)
        if prov is None:
            continue
        bbox = getattr(prov, 'bbox', None)
        origin = 'bottomleft'
        region = None
        if bbox is not None:
            raw_origin = getattr(bbox, 'coord_origin', 'BOTTOMLEFT')
            origin = str(getattr(raw_origin, 'value', raw_origin)).rsplit('.', 1)[-1].lower()
            region = [float(bbox.l), float(bbox.t), float(bbox.r), float(bbox.b)]
        try:
            caption = str(item.caption_text(document) or '')
        except Exception:  # cleanup: ignore[blind-except] Caption lookup is optional metadata.
            caption = ''
        cells = []
        for cell in getattr(getattr(item, 'data', None), 'table_cells', ()) or ():
            row = int(getattr(cell, 'start_row_offset_idx', 0))
            col = int(getattr(cell, 'start_col_offset_idx', 0))
            end_row = int(getattr(cell, 'end_row_offset_idx', row + 1))
            end_col = int(getattr(cell, 'end_col_offset_idx', col + 1))
            cb = getattr(cell, 'bbox', None)
            c_orig = getattr(cb, 'coord_origin', origin) if cb is not None else origin
            cells.append({
                'row': row, 'col': col, 'rowspan': max(1, end_row - row), 'colspan': max(1, end_col - col),
                'is_header': bool(getattr(cell, 'column_header', False)),
                'bbox': None if cb is None else [float(cb.l), float(cb.t), float(cb.r), float(cb.b)],
                'origin': str(getattr(c_orig, 'value', c_orig)).rsplit('.', 1)[-1].lower(),
                'text': str(getattr(cell, 'text', '') or ''),
            })
        tables.append({
            'bbox': region, 'origin': origin, 'coord_space': 'crop',
            'page_size': [page_w, page_h] if page_w > 0 and page_h > 0 else None,
            'caption': caption, 'cells': cells,
        })
    return {'tables': tables}


def _main() -> None:
    import resource

    _, _, page_arg, weights_arg, dpi_arg, unit_arg, pixels_arg, memory_arg, seconds_arg = sys.argv
    pdf_limits = runpy.run_path(str(Path(__file__).with_name('pdf.py')))
    memory, seconds = int(memory_arg), int(seconds_arg)
    pdf_limits['limit_resources'](resource, memory, seconds)
    try:
        result = _docling_page(sys.stdin.buffer.read(), int(page_arg), Path(weights_arg),
                               int(dpi_arg), float(unit_arg), int(pixels_arg))
        peak = pdf_limits['peak_memory'](resource)
        if peak > memory:
            result = {'error': 'ml_memory_limit'}
        elif 'error' not in result:
            result['peak_rss'] = int(peak)
    except MemoryError:
        result = {'error': 'ml_memory_limit'}
    except Exception:  # cleanup: ignore[blind-except] Helper returns bounded error codes only.
        result = {'error': 'ml_failed'}
    sys.stdout.write(json.dumps(result, allow_nan=False, separators=(',', ':')) + '\n')


if __name__ == '__main__':
    _main()
    sys.exit()


from .. import worker
from ..coords import (
    Box, Quad, box, quad,
)
from ..models import (
    DocumentError, Page, TableCandidate, TableCell, strip_hidden,
)
from ..tables import _evidence, _suggest
from .base import (
    ExtractorRegistry, TableExtractorPlugin, assert_no_copyleft_imports,
    parser_result,
)
from .pdf import _rotate


def explain_ml_error(code: str | None) -> str | None:
    """Return a clear operator explanation for an ML second-pass error code."""
    return None if code is None else ML_ERROR_EXPLANATIONS.get(code)


@dataclass(frozen=True, slots=True)
class WeightsManifest:
    directory: Path
    fingerprint: str
    files: tuple[str, ...]
    total_bytes: int


def verify_weights(directory: str | os.PathLike[str], *, required_files: Sequence[str] = ()) -> WeightsManifest:
    """Verify local preprovisioned weights and compute a content fingerprint. Never downloads."""
    root = Path(directory)
    try:
        files, total_bytes = _check_weights_dir(root, required_files)
    except (OSError, ValueError) as exc:
        raise DocumentError('ml_missing_weights', str(exc)) from exc
    resolved_root, digest, rels = root.resolve(), hashlib.sha256(), []
    for path in files:
        rel = path.relative_to(resolved_root).as_posix()
        rels.append(rel)
        digest.update(rel.encode('utf-8') + b'\0')
        with path.open('rb') as stream:
            while chunk := stream.read(65536):
                digest.update(chunk)
    return WeightsManifest(resolved_root, digest.hexdigest(), tuple(rels), total_bytes)


def _numeric_signature(text: str) -> Counter[tuple[Decimal, bool]]:
    counts: Counter[tuple[Decimal, bool]] = Counter()
    for match in _NUMBER_RE.finditer(text):
        token = match.group(0)
        cleaned = token.strip().rstrip('%').replace(',', '')
        if cleaned:
            try:
                counts[(Decimal(cleaned).normalize(), token.endswith('%'))] += 1
            except InvalidOperation:
                pass
    return counts


def _norm_text(text: str) -> str:
    return ' '.join(strip_hidden(text).split()).casefold()


def _displayed_to_pdf_box(
    page: Page, raw_box: Sequence[float], *, origin: str, coord_space: str, page_size: Sequence[float] | None,
) -> Box:
    if (not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4 or
            any(type(v) not in (int, float) or not math.isfinite(v) for v in raw_box)):
        raise ValueError('Invalid bounding box.')
    origin = origin.lower()
    if origin not in ('topleft', 'bottomleft') or coord_space not in ('crop', 'media', 'raster'):
        raise ValueError('Unsupported coordinate origin or space.')

    l, t, r, b = map(float, raw_box)
    if coord_space == 'raster':
        if not isinstance(page_size, (list, tuple)) or len(page_size) != 2:
            raise ValueError('Raster coordinates require page_size [width, height].')
        width, height = page_size
        if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
            raise ValueError('Invalid raster dimensions.')
        if width * height > MAX_ML_PIXELS:
            raise DocumentError('ml_pixel_limit', ML_ERROR_EXPLANATIONS['ml_pixel_limit'])
        x0, x1 = min(l, r), max(l, r)
        y0, y1 = (height - max(t, b), height - min(t, b)) if origin == 'bottomleft' else (min(t, b), max(t, b))
        if x0 < -1 or y0 < -1 or x1 > width + 1 or y1 > height + 1 or x0 >= x1 or y0 >= y1:
            raise ValueError('Raster box out of bounds.')
        q = page.geometry.raster_quad(width, height, (max(0.0, x0), max(0.0, y0), min(float(width), x1), min(float(height), y1)))
        return box((min(p[0] for p in q), min(p[1] for p in q), max(p[0] for p in q), max(p[1] for p in q)))

    rotation = page.geometry.rotation
    vl, vb, vr, vt = _rotate(page.geometry.visible if coord_space == 'crop' else page.geometry.media_box, rotation)
    disp_w, disp_h = vr - vl, vt - vb
    if disp_w <= 0 or disp_h <= 0:
        raise ValueError('Degenerate page geometry.')
    if page_size is not None:
        if (not isinstance(page_size, (list, tuple)) or len(page_size) != 2 or
                any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in page_size) or
                abs(page_size[0] - disp_w) > 2.0 or abs(page_size[1] - disp_h) > 2.0):
            raise ValueError('Reported page_size does not match page geometry.')

    x0, x1 = min(l, r), max(l, r)
    top, bottom = (disp_h - max(t, b), disp_h - min(t, b)) if origin == 'bottomleft' else (min(t, b), max(t, b))
    if x0 < -1 or top < -1 or x1 > disp_w + 1 or bottom > disp_h + 1 or x0 >= x1 or top >= bottom:
        raise ValueError('Bounding box outside page bounds.')
    u = _rotate((vl + x0, vt - bottom, vl + x1, vt - top), -rotation % 360)
    return box((min(u[0], u[2]), min(u[1], u[3]), max(u[0], u[2]), max(u[1], u[3])))


def _box_overlap_ratio(a: Box, b: Box) -> float:
    ix0, iy0, ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    denom = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return (ix1 - ix0) * (iy1 - iy0) / denom if denom > 0 else 0.0


def _quad_box(q: Quad) -> Box:
    return min(p[0] for p in q), min(p[1] for p in q), max(p[0] for p in q), max(p[1] for p in q)


def _page_glyphs(page: Page) -> list[tuple[int, float, float]]:
    return [
        (i, (q[0][0] + q[2][0]) / 2.0, (q[2][1] + q[0][1]) / 2.0)
        for i, q in enumerate(page.quads) if q and not page.text[i].isspace()
    ]


def _caption_above(page: Page, region: Box, glyphs: Sequence[tuple[int, float, float]]) -> str:
    rotation = page.geometry.rotation
    rl, _rb, rr, rt = _rotate(region, rotation)
    above = [offset for offset, gx, gy in glyphs
             if rl <= (pt := _rotate((gx, gy, gx, gy), rotation))[0] <= rr and rt < pt[1] <= rt + 30]
    if not above:
        return ''
    return next((s for s in reversed(_evidence(page, above)[0].splitlines()) if re.match(r'(?i)table\s+\w', s)), '')


def _check_baseline_conflicts(
    candidate_cells: Sequence[tuple[int, int, Box | None, str]], region: Box, originals: Sequence[TableCandidate],
) -> set[tuple[int, int]]:
    conflicts: set[tuple[int, int]] = set()
    boxed_ml = [(r, c, b, _numeric_signature(raw)) for r, c, b, raw in candidate_cells if b is not None]
    unboxed_ml = [(r, c, _numeric_signature(raw)) for r, c, b, raw in candidate_cells if b is None]
    for orig in originals:
        orig_cells = [(c, _quad_box(c.quad)) for row in orig.rows for c in row if c.quad is not None and c.raw.strip()]
        if not orig_cells:
            continue
        orig_region = (min(b[0] for _, b in orig_cells), min(b[1] for _, b in orig_cells),
                       max(b[2] for _, b in orig_cells), max(b[3] for _, b in orig_cells))
        if _box_overlap_ratio(region, orig_region) < 0.25:
            continue
        orig_nums_list = [_numeric_signature(cell.raw) for cell, _ in orig_cells]
        orig_all: Counter[tuple[Decimal, bool]] = Counter()
        for nums in orig_nums_list:
            orig_all.update(nums)
        ml_to_orig: dict[tuple[int, int], list[int]] = {}
        orig_to_ml: dict[int, list[tuple[int, int, Counter[tuple[Decimal, bool]]]]] = defaultdict(list)
        for row_idx, col_idx, cell_box, ml_nums in boxed_ml:
            matched = [idx for idx, (_, ob) in enumerate(orig_cells) if _box_overlap_ratio(cell_box, ob) >= 0.3]
            ml_to_orig[(row_idx, col_idx)] = matched
            for idx in matched:
                orig_to_ml[idx].append((row_idx, col_idx, ml_nums))
            if ml_nums and matched:
                orig_nums: Counter[tuple[Decimal, bool]] = Counter()
                for idx in matched:
                    orig_nums.update(orig_nums_list[idx])
                if orig_nums and not all(orig_nums[k] >= v for k, v in ml_nums.items()):
                    conflicts.add((row_idx, col_idx))
        for idx, o_nums in enumerate(orig_nums_list):
            if not o_nums or idx not in orig_to_ml:
                continue
            overlapping_ml = orig_to_ml[idx]
            combined_ml: Counter[tuple[Decimal, bool]] = Counter()
            for _, _, ml_nums in overlapping_ml:
                combined_ml.update(ml_nums)
            exclusive = all(len(ml_to_orig[(r, c)]) == 1 for r, c, _ in overlapping_ml)
            ok = combined_ml == o_nums if exclusive else all(combined_ml[k] >= v for k, v in o_nums.items())
            if not ok:
                for r, c, _ in overlapping_ml:
                    conflicts.add((r, c))
        for row_idx, col_idx, ml_nums in unboxed_ml:
            if ml_nums and orig_all and not all(orig_all[k] >= v for k, v in ml_nums.items()):
                conflicts.add((row_idx, col_idx))
    return conflicts


def _map_table(
    page: Page, raw_table: Mapping[str, Any], *, extractor_name: str, table_index: int,
    glyphs: Sequence[tuple[int, float, float]], claimed_offsets: set[int], originals: Sequence[TableCandidate],
) -> TableCandidate | None:
    if not isinstance(raw_table, Mapping):
        raise ValueError('Table entry must be an object.')
    origin, coord_space, page_size = str(raw_table.get('origin', 'topleft')), str(raw_table.get('coord_space', 'crop')), raw_table.get('page_size')
    raw_cells = raw_table.get('cells')
    if not isinstance(raw_cells, list) or not 1 <= len(raw_cells) <= _MAX_POSITIONS:
        raise ValueError('Invalid ML table cell list.')

    region_box = (
        _displayed_to_pdf_box(page, raw_table['bbox'], origin=origin, coord_space=coord_space, page_size=page_size)
        if raw_table.get('bbox') is not None else None
    )
    parsed_cells, occupied, cell_boxes, max_row, max_col = [], set(), {}, 0, 0
    for entry in raw_cells:
        if not isinstance(entry, Mapping):
            raise ValueError('Invalid ML cell entry.')
        r, c, rs, cs = entry.get('row'), entry.get('col'), entry.get('rowspan', 1), entry.get('colspan', 1)
        if any(type(v) is not int for v in (r, c, rs, cs)) or r < 0 or c < 0 or rs < 1 or cs < 1:
            raise ValueError('Invalid ML cell coordinates or spans.')
        if r + rs > _MAX_POSITIONS or c + cs > _MAX_COLUMNS or len(occupied) + rs * cs > _MAX_POSITIONS:
            raise ValueError('ML table exceeds grid limits.')
        for rr in range(r, r + rs):
            for cc in range(c, c + cs):
                if (rr, cc) in occupied:
                    raise ValueError('Overlapping logical ML cells.')
                occupied.add((rr, cc))
        max_row, max_col = max(max_row, r + rs), max(max_col, c + cs)
        if max_row * max_col > _MAX_POSITIONS:
            raise ValueError('ML table exceeds grid limits.')
        c_box = None
        if entry.get('bbox') is not None:
            c_box = _displayed_to_pdf_box(
                page, entry['bbox'], origin=str(entry.get('origin', origin)),
                coord_space=str(entry.get('coord_space', coord_space)), page_size=page_size,
            )
            cell_boxes[(r, c)] = c_box
        conf = entry.get('confidence')
        if conf is not None:
            if type(conf) not in (int, float) or not math.isfinite(conf) or not 0.0 <= conf <= 1.0:
                raise ValueError('Invalid cell confidence.')
            conf = float(conf)
        text = '' if entry.get('text') is None else entry['text']
        if not isinstance(text, str):
            raise ValueError('Invalid cell text.')
        parsed_cells.append((r, c, rs, cs, bool(entry.get('is_header', r == 0)), c_box, strip_hidden(text).strip(), conf))

    if max_row < 2 or max_col < 2:
        return None
    if {rr for rr, _ in occupied} != set(range(max_row)):
        raise ValueError('ML table contains empty rows.')
    if region_box is None:
        if not cell_boxes:
            raise ValueError('ML table lacks both table region and cell coordinates.')
        region_box = (min(b[0] for b in cell_boxes.values()), min(b[1] for b in cell_boxes.values()),
                      max(b[2] for b in cell_boxes.values()), max(b[3] for b in cell_boxes.values()))
    region_quad = quad(region_box)

    box_items = list(cell_boxes.items())
    overlapping_keys = {
        k for idx, (k1, b1) in enumerate(box_items) for k2, b2 in box_items[idx + 1:]
        if _box_overlap_ratio(b1, b2) > 0.25 for k in (k1, k2)
    }
    cell_offsets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for offset, gx, gy in glyphs:
        matches = [
            (key, (gx - (b[0] + b[2]) / 2.0) ** 2 + (gy - (b[1] + b[3]) / 2.0) ** 2)
            for key, b in cell_boxes.items() if b[0] <= gx <= b[2] and b[1] <= gy <= b[3]
        ]
        if matches:
            cell_offsets[min(matches, key=lambda item: item[1])[0]].append(offset)

    header_rows = 0
    for row_idx in range(max_row):
        flags = [is_hdr for r, _, _, _, is_hdr, _, _, _ in parsed_cells if r == row_idx]
        if flags and all(flags):
            header_rows += 1
        else:
            break
    header_rows = header_rows or 1
    if header_rows >= max_row:
        return None

    resolved_preview, per_cell = [], {}
    for r, c, _rs, _cs, _is_hdr, c_box, model_text, conf in parsed_cells:
        issues: set[str] = set()
        if c_box is None:
            raw, ranges = model_text, ()
            issues.update(('region_citation', 'uncertain_cell'))
            if raw:
                issues.add('unverified_text')
        else:
            pdf_raw, ranges = _evidence(page, cell_offsets[(r, c)])
            if pdf_raw:
                raw = pdf_raw
                if model_text:
                    pdf_nums, ml_nums = _numeric_signature(pdf_raw), _numeric_signature(model_text)
                    if (pdf_nums or ml_nums) and pdf_nums != ml_nums:
                        issues.update(('conflicting_numbers', 'uncertain_cell'))
                    elif _norm_text(pdf_raw) != _norm_text(model_text):
                        issues.update(('text_disagreement', 'uncertain_cell'))
            elif model_text:
                raw, ranges = model_text, ()
                issues.update(('unverified_text', 'uncertain_cell'))
            else:
                raw, ranges = '', ()
        if (r, c) in overlapping_keys or (conf is not None and conf < 0.7):
            issues.add('uncertain_cell')
        per_cell[(r, c)] = (raw, ranges, issues)
        resolved_preview.append((r, c, c_box, raw))

    baseline_conflicts = _check_baseline_conflicts(resolved_preview, region_box, originals)
    warnings: set[str] = {'ml_second_pass'}
    if any(rs > 1 or cs > 1 for r, _, rs, cs, _, _, _, _ in parsed_cells if r < header_rows):
        warnings.add('merged_header')
    if any(
        (rs > 1 or cs > 1) and (r >= header_rows or r + rs > header_rows)
        for r, _, rs, cs, _, _, _, _ in parsed_cells
    ):
        warnings.add('merged_cells')

    rows: list[list[TableCell]] = [[] for _ in range(max_row)]
    for r, c, rs, cs, _is_hdr, c_box, _txt, _conf in sorted(parsed_cells, key=lambda item: (item[0], item[1])):
        raw, ranges, issues = per_cell[(r, c)]
        if (r, c) in baseline_conflicts:
            issues.update(('conflicting_numbers', 'uncertain_cell'))
        for a, b in ranges:
            if not claimed_offsets.isdisjoint(range(a, b)):
                raise ValueError('Conflicting table evidence across tables on page.')
        if r >= header_rows:
            kind, suggestion, suggest_issues = ('text', None, ()) if ({'conflicting_numbers', 'unverified_text'} & issues) else _suggest(raw)
            issues.update(suggest_issues)
            if cs > 1 or re.search(r'\S[ \t]{3,}\S', raw):
                issues.add('collapsed_columns')
        else:
            kind, suggestion = 'text', None
        warnings.update(issues)
        rows[r].append(TableCell(
            r, c, raw, ranges, page.page, quad(c_box) if c_box is not None else region_quad,
            rowspan=rs, colspan=cs, suggested_type=kind, suggested_value=suggestion, warnings=tuple(sorted(issues)),
        ))

    for row in rows:
        for cell in row:
            for a, b in cell.ranges:
                claimed_offsets.update(range(a, b))

    headers = tuple(' / '.join(dict.fromkeys(
        cell.raw for row in rows[:header_rows] for cell in row
        if cell.column <= j < cell.column + cell.colspan and cell.raw
    )) for j in range(max_col))
    populated = [cell for row in rows[header_rows:] for cell in row if cell.raw]
    if not populated or not any(headers):
        return None
    if not any(ch.isalpha() for label in headers for ch in label):
        warnings.add('uncertain_header')
    if len(set(headers)) != len(headers) or not all(headers) or len({c.column for c in populated}) < len(headers):
        warnings.add('collapsed_columns')
    if len(populated) < 0.6 * (max_row - header_rows) * max_col or not any(re.fullmatch(r'[-+()\d.,%\s]+', c.raw) for c in populated):
        warnings.add('possible_diagram')
    if len(occupied) != max_row * max_col:
        warnings.add('incomplete_grid')

    model_conf = raw_table.get('confidence')
    if model_conf is not None:
        if type(model_conf) not in (int, float) or not math.isfinite(model_conf) or not 0.0 <= model_conf <= 1.0:
            raise ValueError('Invalid table confidence.')
        model_conf = float(model_conf)
    severe = {
        'collapsed_columns', 'conflicting_numbers', 'incomplete_grid', 'merged_cells',
        'possible_diagram', 'region_citation', 'uncertain_cell', 'uncertain_header', 'unverified_text',
    } & warnings
    base_conf = 0.25 if severe else (0.6 if (warnings - {'ml_second_pass'}) else 0.8)
    confidence = min(base_conf, model_conf) if model_conf is not None else base_conf
    caption = strip_hidden(str(raw_table.get('caption') or '')).strip() or _caption_above(page, region_box, glyphs)
    method = f'ml:{extractor_name}'

    columns: tuple[float, ...] = ()
    if len(cell_boxes) == len(parsed_cells):
        left_edge = _rotate(page.geometry.media_box, page.geometry.rotation)[0]
        xs = {round(edge - left_edge, 2) for b in cell_boxes.values()
              for edge in (_rotate(b, page.geometry.rotation)[0], _rotate(b, page.geometry.rotation)[2])}
        if len(xs) == max_col + 1:
            columns = tuple(sorted(xs))

    key = json.dumps([page.document_id, page.version, page.extraction_id, page.page, method, table_index, list(region_box)])
    return TableCandidate(
        uuid5(NAMESPACE_URL, key).hex, page.document_id, page.version, page.extraction_id, method, caption,
        headers, tuple(map(tuple, rows)), confidence, tuple(sorted(warnings)), header_rows, (page.page,), columns,
    )


def _decode_ml_payload(payload: Mapping[str, Any] | bytes | bytearray | str) -> dict[str, Any]:
    if isinstance(payload, (bytes, bytearray, str)):
        raw_bytes = payload.encode('utf-8') if isinstance(payload, str) else bytes(payload)
        if len(raw_bytes) > _MAX_PAYLOAD_BYTES:
            raise DocumentError('ml_output_limit', ML_ERROR_EXPLANATIONS['ml_output_limit'])
        try:
            return parser_result(raw_bytes.decode('utf-8'))
        except (UnicodeDecodeError, ValueError, TypeError, RecursionError) as exc:
            raise DocumentError('ml_invalid_output', ML_ERROR_EXPLANATIONS['ml_invalid_output']) from exc
    if isinstance(payload, Mapping):
        return dict(payload)
    raise DocumentError('ml_invalid_output', ML_ERROR_EXPLANATIONS['ml_invalid_output'])


def map_ml_tables(
    page: Page, payload: Mapping[str, Any] | bytes | str, *, extractor_name: str, originals: Sequence[TableCandidate] = (),
) -> tuple[TableCandidate, ...]:
    """Validate untrusted ML detector output and map it to common TableCandidate records."""
    parsed = _decode_ml_payload(payload)

    if 'error' in parsed:
        code = str(parsed['error'])
        mapped = code if code in ML_ERROR_EXPLANATIONS else (f'ml_{code}' if f'ml_{code}' in ML_ERROR_EXPLANATIONS else 'ml_failed')
        raise DocumentError(mapped, ML_ERROR_EXPLANATIONS.get(mapped, ML_ERROR_EXPLANATIONS['ml_failed']))

    raw_tables = parsed.get('tables')
    if not isinstance(raw_tables, list) or len(raw_tables) > _MAX_TABLES_PER_PAGE:
        raise DocumentError('ml_invalid_output', ML_ERROR_EXPLANATIONS['ml_invalid_output'])

    glyphs, claimed, candidates = _page_glyphs(page), set(), []
    try:
        for idx, entry in enumerate(raw_tables):
            cand = _map_table(page, entry, extractor_name=extractor_name, table_index=idx,
                              glyphs=glyphs, claimed_offsets=claimed, originals=originals)
            if cand is not None:
                candidates.append(cand)
    except DocumentError:
        raise
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError) as exc:
        raise DocumentError('ml_invalid_output', ML_ERROR_EXPLANATIONS['ml_invalid_output']) from exc
    return tuple(candidates)


@dataclass(frozen=True, slots=True)
class MLPageOutcome:
    """Structured telemetry for one page evaluated by the optional ML second pass."""

    page: int
    extractor: str
    status: str
    reason_code: str | None = None
    explanation: str | None = None
    runtime_seconds: float = 0.0
    peak_memory_bytes: int = 0
    replaced: bool = False
    preserved_candidates: int = 0


def _map_exception_code(exc: Exception) -> str:
    if isinstance(exc, DocumentError):
        if exc.code in ML_ERROR_EXPLANATIONS:
            return exc.code
        return {
            'timeout': 'ml_timeout', 'memory_limit': 'ml_memory_limit', 'pixel_limit': 'ml_pixel_limit',
            'output_limit': 'ml_output_limit', 'missing_extra': 'ml_missing_extra',
            'containment_required': 'ml_containment_required',
        }.get(exc.code, 'ml_failed')
    if isinstance(exc, TimeoutError):
        return 'ml_timeout'
    if isinstance(exc, MemoryError):
        return 'ml_memory_limit'
    if isinstance(exc, FileNotFoundError):
        return 'ml_missing_weights'
    if isinstance(exc, ImportError):
        return 'ml_missing_extra'
    return 'ml_failed'


@dataclass(frozen=True, slots=True, kw_only=True)
class DoclingTableAdapter:
    """Local offline Docling adapter using preprovisioned weights and isolated worker budgets."""

    weights_dir: Path
    dpi: int = DEFAULT_ML_DPI
    max_pixels: int = MAX_ML_PIXELS
    required_weights: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, 'weights_dir', Path(self.weights_dir))
        if type(self.dpi) is not int or not 72 <= self.dpi <= 300:
            raise ValueError('Specify dpi between 72 and 300.')
        if type(self.max_pixels) is not int or not 1 <= self.max_pixels <= MAX_ML_PIXELS:
            raise ValueError(f'Specify max_pixels between 1 and {MAX_ML_PIXELS}.')

    def weights_fingerprint(self) -> str | None:
        try:
            return verify_weights(self.weights_dir, required_files=self.required_weights).fingerprint[:12]
        except DocumentError:
            return None

    def profile_tag(self, name: str = 'docling') -> str:
        fp = self.weights_fingerprint()
        return f'{name}-{fp}' if fp else f'{name}-unavailable'

    def plugin(self, *, name: str = 'docling') -> TableExtractorPlugin:
        """Build an administrator-approvable plugin descriptor for Docling."""
        return TableExtractorPlugin(
            name=name, extractor=self, code_license='MIT',
            weights_license='CDLA-Permissive-2.0 AND Apache-2.0',
            packages=('docling-slim', 'docling-core', 'docling-ibm-models'),
            local_only=True, no_downloads=True, profile_tag=lambda: self.profile_tag(name),
        )

    async def detect_page(self, data: bytes, page: Page, limits: worker.Limits) -> bytes:
        assert_no_copyleft_imports()
        verify_weights(self.weights_dir, required_files=self.required_weights)
        if len(data) > limits.max_bytes or not 1 <= page.page <= page.page_count <= limits.pages:
            raise DocumentError('ml_failed', 'Input exceeds configured document limits.')
        l, b, r, t = page.geometry.visible
        scale = self.dpi / 72.0 * page.geometry.user_unit
        pixels = min(limits.pixels, self.max_pixels)
        if math.ceil((r - l) * scale) * math.ceil((t - b) * scale) > pixels:
            raise DocumentError('ml_pixel_limit', ML_ERROR_EXPLANATIONS['ml_pixel_limit'])
        args = ('ml_tables', page.page, str(self.weights_dir), self.dpi, page.geometry.user_unit, pixels, limits.rss)
        return await worker._parse(data, Path(__file__), args, limits)


def create_default_registry(
    docling_weights: str | os.PathLike[str] | None = None, *, enable_docling: bool = False,
    metadata_lookup: Callable[[str], Mapping[str, Any]] | None = None,
) -> ExtractorRegistry:
    """Create an extractor registry with ML extractors disabled unless explicitly enabled."""
    registry = ExtractorRegistry(metadata_lookup=metadata_lookup)
    if docling_weights is not None:
        registry.register(DoclingTableAdapter(weights_dir=Path(docling_weights)).plugin(), enabled=enable_docling)
    return registry


def _needs_second_pass(page: Page, requested: frozenset[int], threshold: float) -> tuple[bool, str]:
    if page.page not in requested:
        return False, 'skipped_unrequested'
    if page.status == 'empty':
        return False, 'skipped_empty'
    if page.status == 'ok' and page.tables and page.table_error is None and all(t.confidence >= threshold for t in page.tables):
        return False, 'skipped_high_confidence'
    return True, 'eligible'


async def _invoke_plugin(plugin: TableExtractorPlugin, data: bytes, page: Page, limits: worker.Limits) -> Any:
    fn = getattr(plugin.extractor, 'detect_page', None)
    result = fn(data, page, limits) if callable(fn) else plugin.extractor(data, page, limits)
    return await asyncio.wait_for(result, timeout=limits.seconds) if inspect.isawaitable(result) else result


async def run_second_pass(
    pages: Sequence[Page], data: bytes, *, registry: ExtractorRegistry, extractor_name: str,
    requested_pages: frozenset[int], limits: worker.Limits, confidence_threshold: float = 0.5,
    prior_fatal: str | None = None,
) -> tuple[list[Page], list[MLPageOutcome]]:
    """Run an approved, enabled ML extractor on requested low-confidence pages only."""
    plugin = registry.resolve(extractor_name)
    assert_no_copyleft_imports()
    if len(requested_pages) > MAX_ML_PAGES:
        raise DocumentError('limit', f'Request at most {MAX_ML_PAGES} pages for ML table extraction.')

    updated, outcomes, fatal_code = [], [], prior_fatal
    for page in pages:
        eligible, skip_status = _needs_second_pass(page, requested_pages, confidence_threshold)
        if not eligible:
            updated.append(page)
            outcomes.append(MLPageOutcome(page.page, plugin.name, skip_status, preserved_candidates=len(page.tables)))
            continue
        if fatal_code is not None:
            updated.append(replace(page, table_error=fatal_code))
            outcomes.append(MLPageOutcome(
                page.page, plugin.name, 'failed', reason_code=fatal_code,
                explanation=explain_ml_error(fatal_code), preserved_candidates=len(page.tables),
            ))
            continue

        start, peak_rss = time.perf_counter(), 0
        try:
            raw_payload = await _invoke_plugin(plugin, data, page, limits)
            parsed = _decode_ml_payload(raw_payload)
            raw_rss = parsed.get('peak_rss')
            if type(raw_rss) is int and raw_rss >= 0:
                peak_rss = raw_rss
            candidates = map_ml_tables(page, parsed, extractor_name=plugin.name, originals=page.tables)
            elapsed = time.perf_counter() - start
            if candidates:
                updated.append(replace(page, tables=candidates, table_error=None))
                outcomes.append(MLPageOutcome(page.page, plugin.name, 'applied', runtime_seconds=elapsed,
                                              peak_memory_bytes=peak_rss, replaced=True))
            else:
                updated.append(page)
                outcomes.append(MLPageOutcome(page.page, plugin.name, 'preserved_no_tables', runtime_seconds=elapsed,
                                              peak_memory_bytes=peak_rss, preserved_candidates=len(page.tables)))
        except Exception as exc:  # cleanup: ignore[blind-except] Any plugin failure preserves pass-1 evidence.
            elapsed = time.perf_counter() - start
            code = _map_exception_code(exc)
            if code in ('ml_missing_weights', 'ml_missing_extra', 'ml_copyleft_blocked'):
                fatal_code = code
            updated.append(replace(page, table_error=code))
            outcomes.append(MLPageOutcome(
                page.page, plugin.name, 'failed', reason_code=code, explanation=explain_ml_error(code),
                runtime_seconds=elapsed, peak_memory_bytes=peak_rss, preserved_candidates=len(page.tables),
            ))
    return updated, outcomes


def cell_f1(tables: Sequence[TableCandidate], expected_rows: Sequence[Sequence[str]], *, include_headers: bool = False) -> float:
    """Exact (row, column, text) cell F1 against ground-truth rows."""
    expected = {(r, c, ' '.join(t.split())) for r, row in enumerate(expected_rows) for c, t in enumerate(row) if t.strip()}
    actual = {
        (r, cell.column, ' '.join(cell.raw.split()))
        for table in tables for r, row in enumerate(table.rows if include_headers else table.data_rows)
        for cell in row if cell.raw.strip()
    }
    if not expected and not actual:
        return 1.0
    return 0.0 if (not expected or not actual) else 2.0 * len(actual & expected) / (len(actual) + len(expected))


@dataclass(frozen=True, slots=True)
class FixtureSpec:
    name: str
    category: str
    pdf_bytes: bytes
    expected_rows: tuple[tuple[str, ...], ...] = ()
    target_pages: frozenset[int] = frozenset({1})


@dataclass(frozen=True, slots=True)
class FixtureComparison:
    name: str
    category: str
    baseline_f1: float
    ml_f1: float
    f1_delta: float
    baseline_tables: int
    ml_tables: int
    high_conf_false_positives: int
    baseline_runtime_s: float
    ml_runtime_s: float
    baseline_peak_bytes: int
    ml_peak_bytes: int
    ml_child_peak_rss_bytes: int
    ml_outcomes: tuple[MLPageOutcome, ...]


@contextmanager
def _measure_heap():
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    else:
        tracemalloc.reset_peak()
    metrics = [0.0, 0]
    start = time.perf_counter()
    try:
        yield metrics
    finally:
        metrics[0] = time.perf_counter() - start
        metrics[1] = tracemalloc.get_traced_memory()[1]
        if not was_tracing:
            tracemalloc.stop()


def compare_table_fixtures(
    fixtures: Sequence[FixtureSpec], *, registry: ExtractorRegistry, extractor_name: str, confidence_threshold: float = 0.5,
) -> tuple[FixtureComparison, ...]:
    """Compare pass-1 ruled extraction against the optional ML second pass locally."""
    from ..jobs import PDFTables
    from ..models import Version

    reports = []
    for fixture in fixtures:
        baseline = PDFTables()
        b_ver = Version(fixture.name, 'v1', f'{fixture.name}-base', baseline.profile)
        with _measure_heap() as b_metrics:
            b_pages = tuple(baseline(BytesIO(fixture.pdf_bytes), b_ver))
        b_runtime, b_peak = b_metrics

        ml_ext = PDFTables(ml_registry=registry, ml_extractor=extractor_name,
                           ml_pages=fixture.target_pages, ml_confidence_threshold=confidence_threshold)
        m_ver = Version(fixture.name, 'v1', f'{fixture.name}-ml', ml_ext.profile)
        with _measure_heap() as m_metrics:
            m_pages, outcomes = ml_ext.extract_with_outcomes(BytesIO(fixture.pdf_bytes), m_ver)
        m_runtime, m_peak = m_metrics

        child_rss = max((o.peak_memory_bytes for o in outcomes), default=0)
        b_tables = [t for p in b_pages for t in p.tables]
        m_tables = [t for p in m_pages for t in p.tables]
        if fixture.category == 'diagram':
            false_pos = sum(1 for t in m_tables if t.confidence >= confidence_threshold)
            b_f1, m_f1 = (1.0 if not b_tables else 0.0), (1.0 if not false_pos else 0.0)
        else:
            b_f1, m_f1, false_pos = cell_f1(b_tables, fixture.expected_rows), cell_f1(m_tables, fixture.expected_rows), 0

        reports.append(FixtureComparison(
            fixture.name, fixture.category, b_f1, m_f1, m_f1 - b_f1, len(b_tables), len(m_tables),
            false_pos, b_runtime, m_runtime, b_peak, m_peak, child_rss, tuple(outcomes),
        ))
    return tuple(reports)


def meets_enablement_gate(reports: Sequence[FixtureComparison], *, min_borderless_gain: float = 0.2) -> tuple[bool, tuple[str, ...]]:
    """Require measured cell F1 gains on held-out borderless fixtures and clean diagram controls."""
    reasons = []
    borderless = [r for r in reports if r.category in ('borderless', 'booktabs')]
    if not borderless:
        reasons.append('No held-out borderless/booktabs fixtures evaluated.')
    else:
        mean_gain = sum(r.f1_delta for r in borderless) / len(borderless)
        if mean_gain < min_borderless_gain:
            reasons.append(f'Mean borderless/booktabs F1 gain {mean_gain:.3f} is below {min_borderless_gain:.3f}.')
        if any(r.ml_f1 < r.baseline_f1 for r in borderless):
            reasons.append('ML second pass regressed on at least one borderless/booktabs fixture.')
    if any(r.high_conf_false_positives > 0 for r in reports if r.category == 'diagram'):
        reasons.append('ML second pass emitted a high-confidence table on a diagram control.')
    return (not reasons), tuple(reasons)
