"""Tests for optional local ML table second pass, registry, mapping, budgets and quality checks."""

from __future__ import annotations

import json
import math
import os
import sys
import tomllib
import tracemalloc
import types
import zipfile

from importlib.util import find_spec
from io import BytesIO
from pathlib import Path

import pytest

from lumen.documents import DocumentError, DocumentLibrary, worker
from lumen.documents.coords import PageGeometry, quad
from lumen.documents.extractors.base import (
    COPYLEFT_MODULES, ExtractorRegistry, TableExtractorPlugin,
    assert_no_copyleft_imports, audit_packages, is_permissive_license,
)
from lumen.documents.extractors.ml_tables import (
    MAX_ML_PAGES, DoclingTableAdapter, FixtureSpec, _docling_page, cell_f1,
    compare_table_fixtures, create_default_registry, explain_ml_error,
    map_ml_tables, meets_enablement_gate, run_second_pass, verify_weights,
)
from lumen.documents.extractors.pdf import _rotate
from lumen.documents.jobs import PDFTables
from lumen.documents.library import compatible_profile
from lumen.documents.models import (
    Page, TableCandidate, TableCell, Version,
)
from lumen.documents.tables import reviewed_table

_HAS_PDF_TABLES = os.name == 'posix' and all(find_spec(pkg) for pkg in ('pypdfium2', 'pypdf', 'pdfplumber'))
requires_pdf_tables = pytest.mark.skipif(not _HAS_PDF_TABLES, reason='Requires docs-tables on POSIX')
if _HAS_PDF_TABLES:
    from lumen.documents.index import PassageIndex
    from lumen.documents.policy import Access, Policy
    from lumen.documents.publications import Publications
    from lumen.documents.store import SQLiteStore
    from lumen.tests.documents._helpers import at
    from lumen.tests.documents.pdfs import _serialize, make_pdf, pypdf
    from lumen.tests.documents.test_pdf_tables import HEADERS, ROWS, sheet
else:
    HEADERS, ROWS = ('Item', 'Status', 'Date', 'Amount'), ()
REPO_ROOT = Path(__file__).parents[3]


def _make_fake_plugin(callback, *, name: str = 'fake', tag: str | None = None):
    return TableExtractorPlugin(
        name=name, extractor=callback, code_license='MIT', weights_license='Apache-2.0',
        packages=(), local_only=True, no_downloads=True, profile_tag=f'{name}-0123456789ab' if tag is None else tag,
    )


def _table_payload_from_sheet(
    rows, *, headers=HEADERS, origin='topleft', coord_space='crop', page=None, merged=False,
    omit_cell_bbox_at=(), text_override=None, confidence_override=None, cell_spans=None,
):
    lines = (('Invoices',), headers, *rows) if merged else (headers, *rows)
    top_y, bottom_y = 650.0, 650.0 - len(lines) * 30.0
    media = (0.0, 0.0, 600.0, 800.0) if page is None else page.geometry.media_box
    visible = media if page is None else page.geometry.visible
    rotation = 0 if page is None else page.geometry.rotation
    vl, vb, vr, vt = _rotate(visible if coord_space == 'crop' else media, rotation)
    disp_w, disp_h = vr - vl, vt - vb

    def to_box(pdf_box):
        rl, rb, rr, rt = _rotate(pdf_box, rotation)
        x0, x1, tl_top, tl_bottom = rl - vl, rr - vl, vt - rt, vt - rb
        if coord_space == 'raster':
            rw, rh = math.ceil(disp_w * 2.0), math.ceil(disp_h * 2.0)
            sx, sy = rw / disp_w, rh / disp_h
            return ([x0 * sx, rh - tl_top * sy, x1 * sx, rh - tl_bottom * sy]
                    if origin == 'bottomleft' else [x0 * sx, tl_top * sy, x1 * sx, tl_bottom * sy])
        return [x0, disp_h - tl_top, x1, disp_h - tl_bottom] if origin == 'bottomleft' else [x0, tl_top, x1, tl_bottom]

    cells, o_txt, o_conf, spans = [], text_override or {}, confidence_override or {}, cell_spans or {}
    for r_idx, row in enumerate(lines):
        if merged and r_idx == 0:
            cells.append({
                'row': 0, 'col': 0, 'rowspan': 1, 'colspan': 4, 'is_header': True,
                'bbox': None if (0, 0) in omit_cell_bbox_at else to_box((40.0, top_y - 30.0, 520.0, top_y)),
                'text': o_txt.get((0, 0), row[0]),
            })
            continue
        is_hdr = r_idx == (1 if merged else 0)
        for c_idx, val in enumerate(row):
            rs, cs = spans.get((r_idx, c_idx), (1, 1))
            if (rs, cs) == (0, 0):
                continue
            x0, y1 = 40.0 + c_idx * 120.0, top_y - r_idx * 30.0
            entry = {
                'row': r_idx, 'col': c_idx, 'rowspan': rs, 'colspan': cs, 'is_header': is_hdr,
                'bbox': None if (r_idx, c_idx) in omit_cell_bbox_at else to_box((x0, y1 - 30.0 * rs, x0 + 120.0 * cs, y1)),
                'text': o_txt.get((r_idx, c_idx), val),
            }
            if (r_idx, c_idx) in o_conf:
                entry['confidence'] = o_conf[(r_idx, c_idx)]
            cells.append(entry)

    page_size = [math.ceil(disp_w * 2.0), math.ceil(disp_h * 2.0)] if coord_space == 'raster' else [disp_w, disp_h]
    return {'tables': [{'bbox': to_box((40.0, bottom_y, 520.0, top_y)), 'origin': origin, 'coord_space': coord_space,
                        'page_size': page_size, 'caption': 'Table 1: Orders', 'cells': cells}]}


def _make_scanned_pdf() -> bytes:
    writer = pypdf.PdfWriter()
    page = writer.add_blank_page(600, 800)
    image_stream = pypdf.generic.DecodedStreamObject()
    image_stream.set_data(b'\xee\xee\xee' * 100)
    image_stream.update({
        pypdf.generic.NameObject('/Type'): pypdf.generic.NameObject('/XObject'),
        pypdf.generic.NameObject('/Subtype'): pypdf.generic.NameObject('/Image'),
        pypdf.generic.NameObject('/Width'): pypdf.generic.NumberObject(10),
        pypdf.generic.NameObject('/Height'): pypdf.generic.NumberObject(10),
        pypdf.generic.NameObject('/ColorSpace'): pypdf.generic.NameObject('/DeviceRGB'),
        pypdf.generic.NameObject('/BitsPerComponent'): pypdf.generic.NumberObject(8),
    })
    page[pypdf.generic.NameObject('/Resources')] = pypdf.generic.DictionaryObject({
        pypdf.generic.NameObject('/XObject'): pypdf.generic.DictionaryObject({
            pypdf.generic.NameObject('/Im0'): writer._add_object(image_stream),
        }),
    })
    content = pypdf.generic.DecodedStreamObject()
    content.set_data(b'q 560 0 0 760 20 20 cm /Im0 Do Q\n')
    page.replace_contents(content)
    return _serialize(writer)


def _booktabs_content(rows):
    content, lines = at(45, 670, 'Table 1: Metrics'), (HEADERS, *rows)
    bottom, xs = 650 - len(lines) * 28, (45, 78, 128, 186)
    for i, row in enumerate(lines):
        for j, text in enumerate(row):
            content += at(xs[j], 630 - i * 28, text, 10)
    for y in (650, 622, bottom):
        content += f'40 {y} m 240 {y} l S\n'.encode()
    return content


def _extract_ml(data, *, registry, extractor='fake', ml_pages=(1,), threshold=0.5):
    runner = PDFTables(ml_registry=registry, ml_extractor=extractor, ml_pages=ml_pages, ml_confidence_threshold=threshold)
    return runner.extract_with_outcomes(BytesIO(data), Version('doc', 'v1', 'e1', runner.profile))


@pytest.mark.parametrize(('expr', 'expected'), [
    ('MIT', True), ('Apache-2.0', True), ('BSD-3-Clause', True),
    ('CDLA-Permissive-2.0 AND Apache-2.0', True), ('FTL OR GPL-2.0-only', True),
    ('Apache-2.0 WITH LLVM-exception', True), ('MIT WITH fmt-exception', True),
    ('(MIT OR BSD-2-Clause) AND Zlib', True),
    ('MIT WITH Copyleft-Rider', False), ('Apache-2.0 WITH Classpath-exception-2.0', False),
    ('GPL-3.0-only', False), ('LGPL-2.1-only', False), ('AGPL-3.0-only', False),
    ('MPL-2.0', False), ('GPL-2.0-only WITH Classpath-exception-2.0', False),
    ('MIT AND GPL-3.0-only', False), ('GPL-3.0-only OR LGPL-2.1-only', False),
    ('CC-BY-NC-4.0', False), ('Proprietary', False), ('', False),
])
def test_spdx_permissive_license_allowlist(expr, expected):
    assert is_permissive_license(expr) is expected


@pytest.mark.parametrize(('meta', 'allowed'), [
    ({'License-Expression': 'MIT', 'License': 'GPL-3.0-only'}, True),
    ({'License-Expression': 'MIT WITH Copyleft-Rider'}, False),
    ({'License': 'MIT\nAND GPL-3.0-only'}, False),
    ({'License': 'GPL-3.0-only', 'Classifiers': ['License :: OSI Approved :: MIT License']}, False),
    ({'License': 'UNKNOWN', 'Classifiers': ['License :: OSI Approved :: MIT License', 'License :: OSI Approved :: BSD License']}, True),
    ({'Classifiers': ['License :: OSI Approved', 'License :: OSI Approved :: MIT License']}, True),
    ({'Classifiers': ['License :: OSI Approved']}, False),
    ({'Classifiers': ['License :: OSI Approved :: MIT License', 'License :: OSI Approved :: GNU General Public License v3 (GPLv3)']}, False),
    ({'Classifiers': ['License :: OSI Approved :: MIT License', 'License :: Other/Proprietary License']}, False),
])
def test_audit_packages_metadata_license_edge_cases(meta, allowed):
    issues = audit_packages(('sample-pkg',), metadata_lookup=lambda _pkg: meta)
    assert (issues == ()) is allowed


def test_registry_is_disabled_by_default_and_rejects_unapproved_or_unsafe_plugins(tmp_path):
    empty = create_default_registry()
    assert empty.approved_names() == () and empty.enabled_names() == ()
    with pytest.raises(DocumentError) as exc:
        empty.resolve('docling')
    assert exc.value.code == 'extractor_unapproved'

    disabled_reg = create_default_registry(tmp_path)
    assert disabled_reg.approved_names() == ('docling',) and disabled_reg.enabled_names() == ()
    with pytest.raises(DocumentError) as exc:
        disabled_reg.resolve('docling')
    assert exc.value.code == 'extractor_disabled'
    disabled_reg.enable('docling')
    assert disabled_reg.is_enabled('docling')
    disabled_reg.disable('docling')
    assert not disabled_reg.is_enabled('docling')

    for bad_kwargs in (
        dict(name='../evil'), dict(name='BadName'), dict(extractor='lumen.documents:Docling'),
        dict(local_only=False), dict(no_downloads=False), dict(code_license='AGPL-3.0-only'),
        dict(weights_license='CC-BY-NC-4.0'), dict(packages=('pymupdf',)),
    ):
        kwargs = dict(name='safe', extractor=lambda *_: {'tables': []}, code_license='MIT',
                      weights_license='Apache-2.0', profile_tag='safe-0123456789ab')
        kwargs.update(bad_kwargs)
        with pytest.raises(ValueError):
            TableExtractorPlugin(**kwargs)


def test_registry_audits_package_licenses_and_blocks_copyleft_imports(monkeypatch):
    fake_meta = lambda pkg: {'License-Expression': 'AGPL-3.0-only' if pkg == 'bad-pkg' else 'MIT'}
    reg = ExtractorRegistry(metadata_lookup=fake_meta)
    bad = TableExtractorPlugin(name='bad', extractor=lambda *_: {'tables': []}, code_license='MIT',
                               weights_license='MIT', packages=('bad-pkg',), profile_tag='bad-0123456789ab')
    with pytest.raises(DocumentError) as exc:
        reg.register(bad, enabled=True)
    assert exc.value.code == 'ml_copyleft_blocked'
    assert audit_packages(('good-pkg',), metadata_lookup=fake_meta) == ()
    assert audit_packages(('fitz',), metadata_lookup=fake_meta)

    monkeypatch.setitem(sys.modules, 'fitz', object())
    with pytest.raises(DocumentError) as blocked:
        assert_no_copyleft_imports()
    assert blocked.value.code == 'ml_copyleft_blocked'


def test_hosted_profile_rejects_ml_suffix_and_resolved_tag_matches_profile(tmp_path):
    hosted_base = 'podman-v1:' + '0' * 64
    assert PDFTables.matches(f'{hosted_base}:tables-v1', hosted_base) is True
    for bogus in (
        f'{hosted_base}:tables-v1:ml-v1:evil-1234',
        f'{hosted_base}:tables-v1:ml-v1:docling-0123456789ab',
    ):
        assert PDFTables.matches(bogus, hosted_base) is False
        assert compatible_profile(bogus, hosted_base) is False

    local_base = 'layout-v3:pypdfium2-5:pypdf-6:scan-v1'
    for name, tag in (('custom1', 'custom1-v1.0'), ('my-plugin', 'my-plugin-abc_123')):
        plugin = _make_fake_plugin(lambda *_: {'tables': []}, name=name, tag=tag)
        resolved = plugin.resolved_tag()
        assert resolved == tag
        assert PDFTables.matches(f'{local_base}:tables-v1:pdfplumber-0.11.7:ml-v1:{resolved}', local_base) is True

    alt_plugin = DoclingTableAdapter(weights_dir=tmp_path / 'missing').plugin(name='alt_docling')
    assert alt_plugin.resolved_tag() == 'alt_docling-unavailable'
    assert PDFTables.matches(f'{local_base}:tables-v1:pdfplumber-0.11.7:ml-v1:{alt_plugin.resolved_tag()}', local_base) is True

    for bad_tag in ('custom1', 'other-1234', 'custom1-', 'custom1-bad:colon', ''):
        plugin = _make_fake_plugin(lambda *_: {'tables': []}, name='custom1', tag=bad_tag)
        with pytest.raises(ValueError, match='profile tag'):
            plugin.resolved_tag()

    reg = create_default_registry(tmp_path, enable_docling=True)
    with pytest.raises(DocumentError) as exc:
        PDFTables(ml_extractor='docling', ml_pages={1})
    assert exc.value.code == 'extractor_disabled'
    with pytest.raises(ValueError, match='ml_pages'):
        PDFTables(ml_registry=reg, ml_extractor='docling')
    for empty_pages in ((), set()):
        with pytest.raises(ValueError, match='at least one'):
            PDFTables(ml_registry=reg, ml_extractor='docling', ml_pages=empty_pages)
    with pytest.raises(DocumentError) as exc:
        PDFTables(ml_registry=reg, ml_extractor='docling', ml_pages=range(1, MAX_ML_PAGES + 2))
    assert exc.value.code == 'limit'
    fake_launcher = type('L', (), {'profile': hosted_base, 'limits': worker.Limits()})()
    with pytest.raises(DocumentError) as exc:
        PDFTables(launcher=fake_launcher, ml_registry=reg, ml_extractor='docling', ml_pages={1})
    assert exc.value.code == 'containment_required'


def test_weights_verification_rejects_symlinks_and_computes_manifest(tmp_path):
    weights = tmp_path / 'weights'
    weights.mkdir()
    (weights / 'model.safetensors').write_bytes(b'fake-weights-payload')
    manifest = verify_weights(weights)
    assert manifest.files == ('model.safetensors',) and len(manifest.fingerprint) == 64

    with pytest.raises(DocumentError) as rel_err:
        verify_weights(Path('relative/weights'))
    assert rel_err.value.code == 'ml_missing_weights'

    if os.name == 'posix':
        outside_file = tmp_path / 'outside.safetensors'
        outside_file.write_bytes(b'outside')
        file_sym = tmp_path / 'sym_file'
        file_sym.mkdir()
        (file_sym / 'model.safetensors').write_bytes(b'ok')
        (file_sym / 'escape.safetensors').symlink_to(outside_file)
        with pytest.raises(DocumentError) as exc:
            verify_weights(file_sym)
        assert exc.value.code == 'ml_missing_weights'

        outside_dir = tmp_path / 'outside_dir'
        outside_dir.mkdir()
        (outside_dir / 'secret.bin').write_bytes(b'secret')
        dir_sym = tmp_path / 'sym_dir'
        dir_sym.mkdir()
        (dir_sym / 'model.safetensors').write_bytes(b'ok')
        (dir_sym / 'escaped_dir').symlink_to(outside_dir, target_is_directory=True)
        with pytest.raises(DocumentError) as exc:
            verify_weights(dir_sym)
        assert exc.value.code == 'ml_missing_weights'

        dangling_sym = tmp_path / 'sym_dangling'
        dangling_sym.mkdir()
        (dangling_sym / 'model.safetensors').write_bytes(b'ok')
        (dangling_sym / 'broken_dir').symlink_to(tmp_path / 'nonexistent_dir', target_is_directory=True)
        with pytest.raises(DocumentError) as exc:
            verify_weights(dangling_sym)
        assert exc.value.code == 'ml_missing_weights'


def _synthetic_page(tokens: tuple[tuple[str, tuple[float, float, float, float]], ...], *, tables=()) -> Page:
    text_parts, quads = [], []
    for idx, (word, bounds) in enumerate(tokens):
        if idx:
            text_parts.append(' ')
            quads.append(None)
        x0, y0, x1, y1 = bounds
        step = (x1 - x0) / max(len(word), 1)
        for ci, ch in enumerate(word):
            text_parts.append(ch)
            quads.append(quad((x0 + ci * step, y0, x0 + (ci + 1) * step, y1)))
    geom = PageGeometry((0.0, 0.0, 600.0, 800.0), (0.0, 0.0, 600.0, 800.0), 0, 1.0)
    return Page(
        document_id='doc', version='v1', extraction_id='e1', page=1, page_count=1,
        text=''.join(text_parts), quads=tuple(quads), geometry=geom, status='ok', tables=tables,
    )


async def test_map_ml_tables_bounds_sparse_rows_oversized_payload_header_span_and_rss():
    page = _synthetic_page((('A', (40, 700, 100, 720)), ('B', (140, 700, 200, 720)),
                            ('1', (40, 660, 100, 680)), ('2', (140, 660, 200, 680))))
    for bad_cells in (
        [{'row': 0, 'col': 0, 'text': 'A', 'bbox': [40, 80, 100, 100]},
         {'row': 500_000, 'col': 1, 'text': '1', 'bbox': [140, 120, 200, 140]}],
        [{'row': 0, 'col': 0, 'text': 'A', 'bbox': [40, 80, 100, 100]},
         {'row': 0, 'col': 1, 'text': 'B', 'bbox': [140, 80, 200, 100]},
         {'row': 2, 'col': 0, 'text': '1', 'bbox': [40, 120, 100, 140]},
         {'row': 2, 'col': 1, 'text': '2', 'bbox': [140, 120, 200, 140]}],
    ):
        with pytest.raises(DocumentError) as exc:
            map_ml_tables(page, {'tables': [{'bbox': [40, 80, 200, 140], 'cells': bad_cells}]}, extractor_name='fake')
        assert exc.value.code == 'ml_invalid_output'

    # Header cell spanning into data row must add merged_cells and cap confidence at 0.25.
    hdr_span_cells = [
        {'row': 0, 'col': 0, 'rowspan': 2, 'colspan': 1, 'is_header': True, 'text': 'A', 'bbox': [40, 80, 100, 140]},
        {'row': 0, 'col': 1, 'is_header': True, 'text': 'B', 'bbox': [140, 80, 200, 100]},
        {'row': 1, 'col': 1, 'is_header': False, 'text': '2', 'bbox': [140, 120, 200, 140]},
    ]
    cand, = map_ml_tables(page, {'tables': [{'bbox': [40, 80, 200, 140], 'cells': hdr_span_cells}]}, extractor_name='fake')
    assert {'merged_header', 'merged_cells'} <= set(cand.warnings) and cand.confidence <= 0.25

    valid_table = {
        'bbox': [40, 80, 200, 140],
        'cells': [
            {'row': 0, 'col': 0, 'is_header': True, 'text': 'A', 'bbox': [40, 80, 100, 100]},
            {'row': 0, 'col': 1, 'is_header': True, 'text': 'B', 'bbox': [140, 80, 200, 100]},
            {'row': 1, 'col': 0, 'is_header': False, 'text': '1', 'bbox': [40, 120, 100, 140]},
            {'row': 1, 'col': 1, 'is_header': False, 'text': '2', 'bbox': [140, 120, 200, 140]},
        ],
    }
    for payload, expected_status, expected_code, expected_rss in (
        (b'{"tables":[]}' + b' ' * (2 * 1024 * 1024), 'failed', 'ml_output_limit', 0),
        (b'{"tables":[],"tables":[]}', 'failed', 'ml_invalid_output', 0),
        (json.dumps({'tables': [valid_table], 'peak_rss': True}).encode('utf-8'), 'applied', None, 0),
        (json.dumps({'tables': [valid_table], 'peak_rss': -5}).encode('utf-8'), 'applied', None, 0),
        (json.dumps({'tables': [valid_table], 'peak_rss': 4096}).encode('utf-8'), 'applied', None, 4096),
    ):
        reg = ExtractorRegistry()
        reg.register(_make_fake_plugin(lambda *_, p=payload: p), enabled=True)
        _, outcomes = await run_second_pass(
            [page], b'%PDF-1.4', registry=reg, extractor_name='fake', requested_pages=frozenset({1}), limits=worker.Limits(),
        )
        assert outcomes[0].status == expected_status
        assert outcomes[0].reason_code == expected_code
        assert outcomes[0].peak_memory_bytes == expected_rss


def test_split_collapsed_pass1_numeric_cell_does_not_flag_conflict():
    page = _synthetic_page((
        ('Item', (40, 700, 120, 720)), ('Q1', (160, 700, 240, 720)), ('Q2', (280, 700, 360, 720)),
        ('Alpha', (40, 660, 120, 680)), ('10', (160, 660, 240, 680)), ('20', (280, 660, 360, 680)),
    ))
    collapsed_orig = TableCandidate(
        'orig-1', 'doc', 'v1', 'e1', 'ruled', '', ('Item', 'Q1 Q2'),
        (
            (TableCell(0, 0, 'Item', (), 1, quad((40, 700, 120, 720))),
             TableCell(0, 1, 'Q1 Q2', (), 1, quad((160, 700, 360, 720)))),
            (TableCell(1, 0, 'Alpha', (), 1, quad((40, 660, 120, 680))),
             TableCell(1, 1, '10 20', (), 1, quad((160, 660, 360, 680)), warnings=('collapsed_columns',))),
        ),
        0.25, ('collapsed_columns',), 1, (1,),
    )
    split_payload = {
        'tables': [{
            'bbox': [40, 80, 360, 140], 'origin': 'topleft', 'coord_space': 'crop',
            'cells': [
                {'row': 0, 'col': 0, 'is_header': True, 'text': 'Item', 'bbox': [40, 80, 120, 100]},
                {'row': 0, 'col': 1, 'is_header': True, 'text': 'Q1', 'bbox': [160, 80, 240, 100]},
                {'row': 0, 'col': 2, 'is_header': True, 'text': 'Q2', 'bbox': [280, 80, 360, 100]},
                {'row': 1, 'col': 0, 'is_header': False, 'text': 'Alpha', 'bbox': [40, 120, 120, 140]},
                {'row': 1, 'col': 1, 'is_header': False, 'text': '10', 'bbox': [160, 120, 240, 140]},
                {'row': 1, 'col': 2, 'is_header': False, 'text': '20', 'bbox': [280, 120, 360, 140]},
            ],
        }],
    }
    cand, = map_ml_tables(page, split_payload, extractor_name='fake', originals=(collapsed_orig,))
    assert 'conflicting_numbers' not in cand.warnings and 'uncertain_cell' not in cand.warnings
    assert cand.confidence == 0.8
    assert cand.data_rows[0][1].suggested_type == 'integer' and cand.data_rows[0][2].suggested_type == 'integer'

    # Dropping one of the split numbers from the collapsed cell must still flag a conflict.
    dropped_payload = {
        'tables': [{
            'bbox': [40, 80, 360, 140], 'origin': 'topleft', 'coord_space': 'crop',
            'cells': [
                {'row': 0, 'col': 0, 'is_header': True, 'text': 'Item', 'bbox': [40, 80, 120, 100]},
                {'row': 0, 'col': 1, 'is_header': True, 'text': 'Q1', 'bbox': [160, 80, 240, 100]},
                {'row': 1, 'col': 0, 'is_header': False, 'text': 'Alpha', 'bbox': [40, 120, 120, 140]},
                {'row': 1, 'col': 1, 'is_header': False, 'text': '10', 'bbox': [160, 120, 240, 140]},
            ],
        }],
    }
    dropped, = map_ml_tables(page, dropped_payload, extractor_name='fake', originals=(collapsed_orig,))
    assert 'conflicting_numbers' in dropped.warnings
    assert 'conflicting_numbers' in dropped.data_rows[0][1].warnings


def test_docling_page_stubbed_extraction_env_and_lazy_copyleft_blocking(tmp_path, monkeypatch):
    weights = tmp_path / 'weights'
    weights.mkdir()
    (weights / 'model.safetensors').write_bytes(b'weights')

    class _FakePdfPage:
        def get_size(self):
            return (600.0, 800.0)

        def close(self):
            pass

    class _FakePdfDoc:
        def __init__(self, _data):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def __len__(self):
            return 1

        def __getitem__(self, _idx):
            return _FakePdfPage()

    fake_pdfium = types.ModuleType('pypdfium2')
    fake_pdfium.PdfDocument = _FakePdfDoc
    monkeypatch.setitem(sys.modules, 'pypdfium2', fake_pdfium)

    convert_hook = {'action': None}
    seen_env = {}

    class _Origin:
        value = 'BOTTOMLEFT'

    class _BBox:
        def __init__(self, l, t, r, b):
            self.l, self.t, self.r, self.b, self.coord_origin = l, t, r, b, _Origin()

    class _Cell:
        def __init__(self, r0, c0, r1, c1, text, hdr, bbox):
            self.start_row_offset_idx, self.start_col_offset_idx = r0, c0
            self.end_row_offset_idx, self.end_col_offset_idx = r1, c1
            self.text, self.column_header, self.bbox = text, hdr, bbox

    class _Table:
        def __init__(self):
            self.prov = [types.SimpleNamespace(page_no=1, bbox=_BBox(40, 650, 240, 590))]
            self.data = types.SimpleNamespace(table_cells=[
                _Cell(0, 0, 1, 1, 'Item', True, _BBox(40, 650, 140, 620)),
                _Cell(0, 1, 1, 2, 'Amount', True, _BBox(140, 650, 240, 620)),
                _Cell(1, 0, 2, 1, 'A1', False, _BBox(40, 620, 140, 590)),
                _Cell(1, 1, 2, 2, '28.40', False, _BBox(140, 620, 240, 590)),
            ])

        def caption_text(self, _doc):
            return 'Table 1: Stubbed'

    class _Converter:
        def __init__(self, format_options):
            self.format_options = format_options

        def convert(self, _stream, page_range):
            assert page_range == (1, 1)
            for key in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_DATASETS_OFFLINE',
                        'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                        'NUMEXPR_NUM_THREADS', 'TOKENIZERS_PARALLELISM'):
                seen_env[key] = os.environ.get(key)
            if convert_hook['action'] == 'import_fitz':
                import fitz  # noqa: F401
            elif convert_hook['action'] == 'inject_surya':
                monkeypatch.setitem(sys.modules, 'surya', object())
            doc = types.SimpleNamespace(
                pages={1: types.SimpleNamespace(size=types.SimpleNamespace(width=600.0, height=800.0))},
                tables=[_Table()],
            )
            return types.SimpleNamespace(document=doc)

    mod_docling = types.ModuleType('docling')
    mod_backend = types.ModuleType('docling.backend.pypdfium2_backend')
    mod_backend.PyPdfiumDocumentBackend = object
    mod_base = types.ModuleType('docling.datamodel.base_models')
    mod_base.DocumentStream = lambda name, stream: (name, stream)
    mod_base.InputFormat = types.SimpleNamespace(PDF='pdf')
    mod_opts = types.ModuleType('docling.datamodel.pipeline_options')
    mod_opts.PdfPipelineOptions = lambda **kw: types.SimpleNamespace(**kw, enable_remote_services=True)
    mod_conv = types.ModuleType('docling.document_converter')
    mod_conv.DocumentConverter = _Converter
    mod_conv.PdfFormatOption = lambda **kw: kw
    for name, mod in (
        ('docling', mod_docling), ('docling.backend', types.ModuleType('docling.backend')),
        ('docling.backend.pypdfium2_backend', mod_backend),
        ('docling.datamodel', types.ModuleType('docling.datamodel')),
        ('docling.datamodel.base_models', mod_base),
        ('docling.datamodel.pipeline_options', mod_opts),
        ('docling.document_converter', mod_conv),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    meta_len_before = len(sys.meta_path)
    out = _docling_page(b'%PDF-1.4', 1, weights, 144, 1.0, 12_000_000)
    assert len(sys.meta_path) == meta_len_before
    assert seen_env == {
        'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1',
        'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
        'NUMEXPR_NUM_THREADS': '1', 'TOKENIZERS_PARALLELISM': 'false',
    }
    assert len(out['tables']) == 1 and out['tables'][0]['origin'] == 'bottomleft'
    assert out['tables'][0]['caption'] == 'Table 1: Stubbed' and len(out['tables'][0]['cells']) == 4

    convert_hook['action'] = 'import_fitz'
    assert _docling_page(b'%PDF-1.4', 1, weights, 144, 1.0, 12_000_000) == {'error': 'ml_copyleft_blocked'}
    assert len(sys.meta_path) == meta_len_before

    convert_hook['action'] = 'inject_surya'
    assert _docling_page(b'%PDF-1.4', 1, weights, 144, 1.0, 12_000_000) == {'error': 'ml_copyleft_blocked'}
    assert len(sys.meta_path) == meta_len_before


@requires_pdf_tables
def test_plugin_selection_stays_in_python_api(tmp_path):
    base_runner = PDFTables()
    page, = tuple(base_runner(BytesIO(make_pdf(at(40, 710, 'extractor: docling plugin: custom_ml'))),
                              Version('d', 'v1', 'e1', base_runner.profile)))
    assert not page.tables and page.table_error is None


@requires_pdf_tables
@pytest.mark.parametrize('origin', ['topleft', 'bottomleft'])
@pytest.mark.parametrize('coord_space', ['crop', 'media', 'raster'])
@pytest.mark.parametrize(('angle', 'matrix', 'amount_box'), [
    (0, '1 0 0 1 0 0', (400, 590, 520, 620)),
    (90, '0 1 -1 0 700 0', (80, 400, 110, 520)),
    (180, '-1 0 0 -1 600 800', (80, 180, 200, 210)),
    (270, '0 -1 1 0 -100 620', (490, 100, 520, 220)),
])
def test_rotated_shifted_crop_coordinates_map_to_unrotated_quads(angle, matrix, amount_box, origin, coord_space):
    content = f'q {matrix} cm\n'.encode() + sheet(ROWS[:2], style='borderless') + b'Q'
    writer = pypdf.PdfWriter(clone_from=BytesIO(make_pdf(content)))
    pdf_page = writer.pages[0]
    pdf_page.mediabox = pypdf.generic.RectangleObject([-20, -40, 580, 760])
    pdf_page.cropbox = pypdf.generic.RectangleObject([10, 10, 565, 720])
    pdf_page.rotate(angle)
    data = _serialize(writer)

    def detect(_data, page, _limits):
        rot = page.geometry.rotation
        vl, vb, vr, vt = _rotate(page.geometry.visible if coord_space != 'media' else page.geometry.media_box, rot)
        disp_w, disp_h = vr - vl, vt - vb
        a, b, c, d, e, f = map(float, matrix.split())

        def xform(x0, y0, x1, y1):
            pts = [(a * x + c * y + e, b * x + d * y + f) for x in (x0, x1) for y in (y0, y1)]
            return min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)

        def to_disp(pdf_box):
            rl, rb, rr, rt = _rotate(pdf_box, rot)
            x0, x1, tl_t, tl_b = rl - vl, rr - vl, vt - rt, vt - rb
            if coord_space == 'raster':
                rw, rh = math.ceil(disp_w * 2.0), math.ceil(disp_h * 2.0)
                sx, sy = rw / disp_w, rh / disp_h
                return [x0 * sx, rh - tl_t * sy, x1 * sx, rh - tl_b * sy] if origin == 'bottomleft' else [x0 * sx, tl_t * sy, x1 * sx, tl_b * sy]
            return [x0, disp_h - tl_t, x1, disp_h - tl_b] if origin == 'bottomleft' else [x0, tl_t, x1, tl_b]

        lines = (HEADERS, *ROWS[:2])
        cells = [{
            'row': r_idx, 'col': c_idx, 'is_header': r_idx == 0, 'text': val,
            'bbox': to_disp(xform(40 + c_idx * 120, 650 - (r_idx + 1) * 30, 40 + (c_idx + 1) * 120, 650 - r_idx * 30)),
        } for r_idx, row in enumerate(lines) for c_idx, val in enumerate(row)]
        region = to_disp(xform(40, 650 - len(lines) * 30, 520, 650))
        psize = [math.ceil(disp_w * 2.0), math.ceil(disp_h * 2.0)] if coord_space == 'raster' else [disp_w, disp_h]
        return {'tables': [{'bbox': region, 'origin': origin, 'coord_space': coord_space, 'page_size': psize, 'cells': cells}]}

    reg = ExtractorRegistry()
    reg.register(_make_fake_plugin(detect), enabled=True)
    (page,), outcomes = _extract_ml(data, registry=reg)
    assert outcomes[0].status == 'applied'
    table, = page.tables
    cell = table.data_rows[0][-1]
    assert table.method == 'ml:fake' and cell.raw == '28.40'
    for got_pt, exp_pt in zip(cell.quad, quad(amount_box), strict=True):
        assert math.isclose(got_pt[0], exp_pt[0], abs_tol=1.0) and math.isclose(got_pt[1], exp_pt[1], abs_tol=1.0)
    assert page.resolve(cell.raw).cell == cell


@requires_pdf_tables
def test_disagreements_conflicting_numbers_region_citations_and_no_autopublish(tmp_path):
    data = make_pdf(sheet(ROWS[:2], style='borderless'))
    detect = lambda _d, page, _l: _table_payload_from_sheet(
        ROWS[:2], page=page, omit_cell_bbox_at={(2, 0)},
        text_override={(1, 3): '28.90', (1, 1): 'Settled'}, confidence_override={(2, 3): 0.4},
    )
    reg = ExtractorRegistry()
    reg.register(_make_fake_plugin(detect), enabled=True)
    (page,), outcomes = _extract_ml(data, registry=reg)
    assert outcomes[0].status == 'applied'
    table, = page.tables
    assert {'ml_second_pass', 'conflicting_numbers', 'text_disagreement', 'region_citation', 'uncertain_cell'} <= set(table.warnings)
    assert table.method == 'ml:fake' and table.confidence <= 0.25

    conflict = table.data_rows[0][3]
    assert conflict.raw == '28.40' and conflict.suggested_type == 'text' and conflict.suggested_value is None
    assert {'conflicting_numbers', 'uncertain_cell'} <= set(conflict.warnings)
    assert table.data_rows[0][1].raw == 'Paid' and 'text_disagreement' in table.data_rows[0][1].warnings
    region_cell = table.data_rows[1][0]
    assert region_cell.ranges == () and region_cell.quad == quad((40.0, 560.0, 520.0, 650.0))
    assert {'region_citation', 'uncertain_cell', 'unverified_text'} <= set(region_cell.warnings)
    assert 'uncertain_cell' in table.data_rows[1][3].warnings

    store = SQLiteStore(tmp_path, 'reports', lambda *_: Access('Alice', write=True))
    index = PassageIndex(store)
    if index.available:
        collection = store.create_collection(Policy(assistant=True))
        runner = PDFTables(ml_registry=reg, ml_extractor='fake', ml_pages={1})
        version = index.publish(store.prepare(collection, 'borderless'), BytesIO(data), title='Borderless',
                                parser_profile=runner.profile, extract=runner)
        with store.transaction(write=True) as db:
            Publications.initialize(db)
        pubs = Publications(store, DocumentLibrary.parser_profile())
        assert pubs.available(version.document_id) == ()
        reviews = pubs.candidates(version.document_id)
        assert len(reviews) == 1 and reviews[0].candidate.method == 'ml:fake'


@requires_pdf_tables
def test_pass2_flags_conflicting_numbers_against_overlapping_pass1_candidate():
    sparse = (('Node', '100.00', '', ''), ('', '200.00', '', ''))
    detect = lambda _d, page, _l: _table_payload_from_sheet(
        sparse, page=page, omit_cell_bbox_at={(1, 1)}, text_override={(1, 1): '999.00'},
    )
    reg = ExtractorRegistry()
    reg.register(_make_fake_plugin(detect), enabled=True)
    pages, outcomes = _extract_ml(make_pdf(sheet(sparse, style='ruled')), registry=reg)
    assert outcomes[0].status == 'applied'
    assert 'conflicting_numbers' in pages[0].tables[0].warnings
    assert 'conflicting_numbers' in pages[0].tables[0].data_rows[0][1].warnings


@requires_pdf_tables
def test_confined_to_requested_low_confidence_pages_only():
    data = make_pdf(sheet(ROWS[:2], style='ruled'), sheet(ROWS[:2], style='borderless'), sheet(ROWS[2:4], style='borderless'))
    called = []

    def detect(_data, page, _limits):
        called.append(page.page)
        return _table_payload_from_sheet(ROWS[2:4], page=page)

    reg = ExtractorRegistry()
    reg.register(_make_fake_plugin(detect), enabled=True)
    pages, outcomes = _extract_ml(data, registry=reg, ml_pages={1, 3})
    assert called == [3]
    assert [o.status for o in outcomes] == ['skipped_high_confidence', 'skipped_unrequested', 'applied']
    assert pages[0].tables[0].method == 'ruled' and not pages[1].tables
    assert pages[2].tables[0].method == 'ml:fake' and pages[2].tables[0].data_rows[0][0].raw == 'A103'


@requires_pdf_tables
def test_missing_weights_preserves_original_candidate_and_explains_why(tmp_path):
    sparse = (('Node', '10.00', '', ''), ('', '20.00', '', ''))
    missing_dir = tmp_path / 'no-weights'
    reg = create_default_registry(missing_dir, enable_docling=True)
    runner = PDFTables(ml_registry=reg, ml_extractor='docling', ml_pages={1})
    assert ':ml-v1:docling-unavailable' in runner.profile
    assert compatible_profile(runner.profile, DocumentLibrary.parser_profile())
    assert not compatible_profile(runner.profile + ':bogus', DocumentLibrary.parser_profile())

    (page,), outcomes = runner.extract_with_outcomes(BytesIO(make_pdf(sheet(sparse, style='ruled'))),
                                                     Version('sparse', 'v1', 'e1', runner.profile))
    assert len(page.tables) == 1 and page.tables[0].method == 'ruled'
    assert page.table_error == 'ml_missing_weights' and outcomes[0].preserved_candidates == 1
    assert 'weights' in (explain_ml_error(page.table_error) or '').lower()

    missing_dir.mkdir()
    (missing_dir / 'model.safetensors').write_bytes(b'fake-weights-payload')
    manifest = verify_weights(missing_dir)
    assert runner.profile.endswith(f':ml-v1:docling-{manifest.fingerprint[:12]}')


@requires_pdf_tables
@pytest.mark.parametrize(('failure', 'expected_code'), [
    (RuntimeError('boom'), 'ml_failed'),
    (TimeoutError('slow'), 'ml_timeout'),
    (MemoryError('oom'), 'ml_memory_limit'),
    (DocumentError('ml_pixel_limit', 'too big'), 'ml_pixel_limit'),
    ({'tables': [{'bbox': [0, 0, 99999, 99999], 'cells': [{'row': 0, 'col': 0, 'text': 'x'}]}]}, 'ml_invalid_output'),
    ({'error': 'ml_missing_extra'}, 'ml_missing_extra'),
])
def test_partial_failure_preserves_original_and_continues_other_pages(failure, expected_code):
    sparse = (('Node', '10.00', '', ''), ('', '20.00', '', ''))
    data = make_pdf(sheet(ROWS[:2], style='borderless'), sheet(sparse, style='ruled'), sheet(ROWS[2:4], style='borderless'))

    def detect(_data, page, _limits):
        if page.page == 2:
            if isinstance(failure, Exception):
                raise failure
            return failure
        return _table_payload_from_sheet(ROWS[:2] if page.page == 1 else ROWS[2:4], page=page)

    reg = ExtractorRegistry()
    reg.register(_make_fake_plugin(detect), enabled=True)
    pages, outcomes = _extract_ml(data, registry=reg, ml_pages={1, 2, 3})
    assert pages[0].tables[0].method == 'ml:fake' and pages[0].table_error is None
    assert len(pages[1].tables) == 1 and pages[1].tables[0].method == 'ruled'
    assert pages[1].table_error == expected_code and explain_ml_error(pages[1].table_error)
    assert outcomes[1].preserved_candidates == 1
    if expected_code == 'ml_missing_extra':
        assert pages[2].table_error == 'ml_missing_extra'
    else:
        assert pages[2].tables[0].method == 'ml:fake' and pages[2].table_error is None


@requires_pdf_tables
async def test_docling_adapter_enforces_pixel_budget_before_spawn(tmp_path, monkeypatch):
    weights = tmp_path / 'weights'
    weights.mkdir()
    (weights / 'model.safetensors').write_bytes(b'weights')
    adapter = DoclingTableAdapter(weights_dir=weights, dpi=144, max_pixels=1000)
    data = make_pdf(sheet(ROWS[:2], style='borderless'))
    page = await worker.read_page(data, 'd', 'v', 'e', 1)
    monkeypatch.setattr(worker, '_parse', lambda *_, **__: (_ for _ in ()).throw(AssertionError('must not spawn')))
    with pytest.raises(DocumentError) as exc:
        await adapter.detect_page(data, page, worker.Limits())
    assert exc.value.code == 'ml_pixel_limit'


@requires_pdf_tables
@pytest.mark.skipif(find_spec('docling') is not None, reason='Requires environment without docling installed')
async def test_docling_adapter_subprocess_reports_missing_extra(tmp_path):
    weights = tmp_path / 'weights'
    weights.mkdir()
    (weights / 'model.safetensors').write_bytes(b'weights')
    adapter = DoclingTableAdapter(weights_dir=weights)
    data = make_pdf(sheet(ROWS[:2], style='borderless'))
    page = await worker.read_page(data, 'd', 'v', 'e', 1)
    raw = await adapter.detect_page(data, page, worker.Limits())
    assert json.loads(raw.decode('utf-8')) == {'error': 'ml_missing_extra'}
    with pytest.raises(DocumentError) as exc:
        map_ml_tables(page, raw, extractor_name='docling')
    assert exc.value.code == 'ml_missing_extra'


def test_dependency_isolation_and_light_packaging_metadata():
    loaded = {m.partition('.')[0] for m in sys.modules}
    assert loaded.isdisjoint({'docling', 'docling_core', 'docling_ibm_models', 'docling_parse',
                              'torch', 'torchvision', 'transformers', *COPYLEFT_MODULES})

    pyproject = tomllib.loads((REPO_ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
    assert is_permissive_license(pyproject['project']['license']['text'])
    extras = pyproject['project']['optional-dependencies']
    for light in (' '.join(pyproject['project']['dependencies']).lower(),
                  ' '.join(extras['docs']).lower(), ' '.join(extras['docs-tables']).lower()):
        assert all(bad not in light for bad in ('docling', 'torch', 'transformers', 'pymupdf', 'rapidocr', 'easyocr'))

    ml_extra = ' '.join(extras['docs-ml']).lower()
    assert 'lumen[docs-tables]' in ml_extra and 'docling-slim[convert-core,format-pdf-pypdfium2,models-local]' in ml_extra
    assert all(bad not in ml_extra for bad in ('pymupdf', 'rapidocr', 'easyocr', 'mlx-vlm', 'tritonclient'))

    pixi = tomllib.loads((REPO_ROOT / 'pixi.toml').read_text(encoding='utf-8'))
    for env_name in ('test-312', 'test-313', 'test-314', 'test-ui', 'test-core', 'docs'):
        assert 'docs-ml' not in pixi['environments'][env_name]
    assert 'docs-ml' in pixi['environments'] and 'docling-slim' in pixi['feature']['docs-ml']['pypi-dependencies']

    plugin = DoclingTableAdapter(weights_dir=Path('/nonexistent')).plugin()
    assert is_permissive_license(plugin.code_license) and is_permissive_license(plugin.weights_license)


def test_built_wheel_metadata_if_build_available(tmp_path):
    if not find_spec('hatchling'):
        pytest.skip('hatchling not installed in this test environment')
    from hatchling.builders.wheel import WheelBuilder

    whl = Path(next(WheelBuilder(str(REPO_ROOT)).build(str(tmp_path), versions=['standard'])))
    with zipfile.ZipFile(whl) as archive:
        meta = archive.read(next(n for n in archive.namelist() if n.endswith('.dist-info/METADATA'))).decode('utf-8')
    assert 'Provides-Extra: docs-ml' in meta
    assert "extra == 'docs-ml'" in meta or 'extra == "docs-ml"' in meta
    for line in meta.splitlines():
        if line.startswith('Requires-Dist:') and 'extra ==' not in line:
            assert 'docling' not in line.lower() and 'torch' not in line.lower()


def _build_quality_fixtures() -> tuple[FixtureSpec, ...]:
    merged_rows = (('A101', 'Paid', '2025-01-02', '28.40'), ('A102', 'Paid', '2025-01-03', '90.00'))
    diagram = (b'40 500 100 30 re S 300 500 100 30 re S 140 515 m 300 515 l S\n'
               + at(60, 510, 'Input') + at(310, 510, 'Output'))
    return (
        FixtureSpec('borderless_orders', 'borderless', make_pdf(sheet(ROWS[:3], style='borderless')), ROWS[:3]),
        FixtureSpec('booktabs_metrics', 'booktabs', make_pdf(_booktabs_content(ROWS[:3])), ROWS[:3]),
        FixtureSpec('merged_orders', 'merged', make_pdf(sheet(merged_rows, style='borderless', merged=True)), merged_rows),
        FixtureSpec('scanned_orders', 'scanned', _make_scanned_pdf(), ROWS[:2]),
        FixtureSpec('flowchart_diagram', 'diagram', make_pdf(diagram), ()),
    )


@requires_pdf_tables
def test_local_quality_comparison_gate_and_metrics():
    fixtures = _build_quality_fixtures()

    def simulated_docling(_data, page, _limits):
        if page.status == 'needs_ocr':
            out = _table_payload_from_sheet(ROWS[:2], page=page)
        elif 'Input' in page.text and 'Output' in page.text:
            out = {'tables': []}
        elif 'Invoices' in page.text:
            out = _table_payload_from_sheet(ROWS[:2], page=page, merged=True, text_override={(2, 1): 'Paid'})
        elif 'Metrics' in page.text:
            xs, lines = (40.0, 76.0, 126.0, 184.0, 240.0), (HEADERS, *ROWS[:3])
            cells = [{'row': r, 'col': c, 'is_header': r == 0, 'text': val,
                      'bbox': [xs[c], 800.0 - (650.0 - r * 28.0), xs[c + 1], 800.0 - (622.0 - r * 28.0)]}
                     for r, row in enumerate(lines) for c, val in enumerate(row)]
            out = {'tables': [{'bbox': [40.0, 150.0, 240.0, 262.0], 'origin': 'topleft',
                               'coord_space': 'crop', 'page_size': [600.0, 800.0], 'cells': cells}]}
        else:
            out = _table_payload_from_sheet(ROWS[:3], page=page)
        out['peak_rss'] = 50_000_000
        return out

    reg = ExtractorRegistry()
    reg.register(_make_fake_plugin(simulated_docling, name='docling'), enabled=True)
    reports = compare_table_fixtures(fixtures, registry=reg, extractor_name='docling')
    by_name = {r.name: r for r in reports}
    assert by_name['borderless_orders'].baseline_f1 == 0.0 and by_name['borderless_orders'].ml_f1 == 1.0
    assert by_name['booktabs_metrics'].baseline_f1 == 0.0 and by_name['booktabs_metrics'].ml_f1 == 1.0
    assert by_name['merged_orders'].ml_f1 > by_name['merged_orders'].baseline_f1
    assert by_name['scanned_orders'].baseline_f1 == 0.0 and by_name['scanned_orders'].ml_f1 == 1.0
    assert by_name['flowchart_diagram'].high_conf_false_positives == 0
    assert all(r.baseline_runtime_s > 0 and r.ml_runtime_s > 0 and r.baseline_peak_bytes > 0 and r.ml_peak_bytes > 0 for r in reports)
    assert all(r.ml_child_peak_rss_bytes == 50_000_000 and r.ml_peak_bytes < 50_000_000 for r in reports)
    assert meets_enablement_gate(reports) == (True, ())

    # Error mid-comparison must not leak global tracemalloc state.
    assert not tracemalloc.is_tracing()
    with pytest.raises(DocumentError):
        compare_table_fixtures((FixtureSpec('bad', 'borderless', b'not-a-pdf'),), registry=reg, extractor_name='docling')
    assert not tracemalloc.is_tracing()

    merged_data = make_pdf(sheet(ROWS[:2], style='borderless'))
    page, = tuple(PDFTables()(BytesIO(merged_data), Version('m', 'v', 'e', PDFTables().profile)))
    cand, = map_ml_tables(page, _table_payload_from_sheet(ROWS[:2], cell_spans={(1, 0): (2, 1), (2, 0): (0, 0)}), extractor_name='docling')
    assert 'merged_cells' in cand.warnings
    with pytest.raises(ValueError, match='unmerged'):
        reviewed_table(cand, tuple((h, 'text') for h in cand.headers))


@requires_pdf_tables
@pytest.mark.skipif(not os.environ.get('LUMEN_TEST_DOCLING_WEIGHTS'),
                    reason='Opt-in live Docling comparison; set LUMEN_TEST_DOCLING_WEIGHTS=/abs/path/to/weights')
def test_opt_in_live_docling_quality_comparison():
    reg = create_default_registry(Path(os.environ['LUMEN_TEST_DOCLING_WEIGHTS']), enable_docling=True)
    reports = compare_table_fixtures(_build_quality_fixtures(), registry=reg, extractor_name='docling')
    assert all(r.ml_runtime_s > 0 for r in reports) and cell_f1([], []) == 1.0
