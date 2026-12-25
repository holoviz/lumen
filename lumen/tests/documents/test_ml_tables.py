"""Tests for optional local ML table second pass, registry, mapping, budgets and quality checks."""

from __future__ import annotations

import math
import os
import sys
import tomllib
import zipfile

from importlib.util import find_spec
from io import BytesIO
from pathlib import Path

import pytest

pytest.importorskip('pypdfium2')
pytest.importorskip('pypdf')

from lumen.documents import DocumentError, DocumentLibrary, worker
from lumen.documents.coords import quad
from lumen.documents.extractors.base import (
    COPYLEFT_MODULES, ExtractorRegistry, TableExtractorPlugin,
    assert_no_copyleft_imports, audit_packages, is_permissive_license,
)
from lumen.documents.extractors.ml_tables import (
    MAX_ML_PAGES, DoclingTableAdapter, FixtureSpec, cell_f1,
    compare_table_fixtures, create_default_registry, explain_ml_error,
    map_ml_tables, meets_enablement_gate, verify_weights,
)
from lumen.documents.extractors.pdf import _rotate
from lumen.documents.index import PassageIndex
from lumen.documents.jobs import PDFTables
from lumen.documents.library import compatible_profile
from lumen.documents.models import Version
from lumen.documents.policy import Access, Policy
from lumen.documents.publications import Publications
from lumen.documents.store import SQLiteStore
from lumen.documents.tables import reviewed_table
from lumen.tests.documents._helpers import at
from lumen.tests.documents.pdfs import _serialize, make_pdf, pypdf
from lumen.tests.documents.test_pdf_tables import HEADERS, ROWS, sheet

pytestmark = pytest.mark.skipif(os.name != 'posix' or not find_spec('pdfplumber'), reason='Requires docs-tables on POSIX')
REPO_ROOT = Path(__file__).parents[3]


def _make_fake_plugin(callback, *, name: str = 'fake', tag: str = 'fake-0123456789ab'):
    return TableExtractorPlugin(
        name=name, extractor=callback, code_license='MIT', weights_license='Apache-2.0',
        packages=(), local_only=True, no_downloads=True, profile_tag=tag,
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
    ('Apache-2.0 WITH LLVM-exception', True), ('(MIT OR BSD-2-Clause) AND Zlib', True),
    ('GPL-3.0-only', False), ('LGPL-2.1-only', False), ('AGPL-3.0-only', False),
    ('MPL-2.0', False), ('GPL-2.0-only WITH Classpath-exception-2.0', False),
    ('MIT AND GPL-3.0-only', False), ('GPL-3.0-only OR LGPL-2.1-only', False),
    ('CC-BY-NC-4.0', False), ('Proprietary', False), ('', False),
])
def test_spdx_permissive_license_allowlist(expr, expected):
    assert is_permissive_license(expr) is expected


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


def test_plugin_selection_stays_in_python_api_and_rejects_hosted_fallback(tmp_path):
    base_runner = PDFTables()
    page, = tuple(base_runner(BytesIO(make_pdf(at(40, 710, 'extractor: docling plugin: custom_ml'))),
                              Version('d', 'v1', 'e1', base_runner.profile)))
    assert not page.tables and page.table_error is None

    reg = create_default_registry(tmp_path, enable_docling=True)
    with pytest.raises(DocumentError) as exc:
        PDFTables(ml_extractor='docling', ml_pages={1})
    assert exc.value.code == 'extractor_disabled'
    with pytest.raises(ValueError, match='ml_pages'):
        PDFTables(ml_registry=reg, ml_extractor='docling')
    with pytest.raises(DocumentError) as exc:
        PDFTables(ml_registry=reg, ml_extractor='docling', ml_pages=range(1, MAX_ML_PAGES + 2))
    assert exc.value.code == 'limit'
    fake_launcher = type('L', (), {'profile': 'podman-v1:' + '0' * 64, 'limits': worker.Limits()})()
    with pytest.raises(DocumentError) as exc:
        PDFTables(launcher=fake_launcher, ml_registry=reg, ml_extractor='docling', ml_pages={1})
    assert exc.value.code == 'containment_required'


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

    with pytest.raises(DocumentError) as rel_err:
        verify_weights(Path('relative/weights'))
    assert rel_err.value.code == 'ml_missing_weights'
    outside = tmp_path / 'outside.safetensors'
    outside.write_bytes(b'outside')
    sym_dir = tmp_path / 'sym'
    sym_dir.mkdir()
    (sym_dir / 'escape.safetensors').symlink_to(outside)
    with pytest.raises(DocumentError) as sym_err:
        verify_weights(sym_dir)
    assert sym_err.value.code == 'ml_missing_weights'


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


def test_local_quality_comparison_gate_and_metrics():
    fixtures = _build_quality_fixtures()

    def simulated_docling(_data, page, _limits):
        if page.status == 'needs_ocr':
            return _table_payload_from_sheet(ROWS[:2], page=page)
        if 'Input' in page.text and 'Output' in page.text:
            return {'tables': []}
        if 'Invoices' in page.text:
            return _table_payload_from_sheet(ROWS[:2], page=page, merged=True, text_override={(2, 1): 'Paid'})
        if 'Metrics' in page.text:
            xs, lines = (40.0, 76.0, 126.0, 184.0, 240.0), (HEADERS, *ROWS[:3])
            cells = [{'row': r, 'col': c, 'is_header': r == 0, 'text': val,
                      'bbox': [xs[c], 800.0 - (650.0 - r * 28.0), xs[c + 1], 800.0 - (622.0 - r * 28.0)]}
                     for r, row in enumerate(lines) for c, val in enumerate(row)]
            return {'tables': [{'bbox': [40.0, 150.0, 240.0, 262.0], 'origin': 'topleft',
                                'coord_space': 'crop', 'page_size': [600.0, 800.0], 'cells': cells}]}
        return _table_payload_from_sheet(ROWS[:3], page=page)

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
    assert meets_enablement_gate(reports) == (True, ())

    merged_data = make_pdf(sheet(ROWS[:2], style='borderless'))
    page, = tuple(PDFTables()(BytesIO(merged_data), Version('m', 'v', 'e', PDFTables().profile)))
    cand, = map_ml_tables(page, _table_payload_from_sheet(ROWS[:2], cell_spans={(1, 0): (2, 1), (2, 0): (0, 0)}), extractor_name='docling')
    assert 'merged_cells' in cand.warnings
    with pytest.raises(ValueError, match='unmerged'):
        reviewed_table(cand, tuple((h, 'text') for h in cand.headers))


@pytest.mark.skipif(not os.environ.get('LUMEN_TEST_DOCLING_WEIGHTS'),
                    reason='Opt-in live Docling comparison; set LUMEN_TEST_DOCLING_WEIGHTS=/abs/path/to/weights')
def test_opt_in_live_docling_quality_comparison():
    reg = create_default_registry(Path(os.environ['LUMEN_TEST_DOCLING_WEIGHTS']), enable_docling=True)
    reports = compare_table_fixtures(_build_quality_fixtures(), registry=reg, extractor_name='docling')
    assert all(r.ml_runtime_s > 0 for r in reports) and cell_f1([], []) == 1.0
