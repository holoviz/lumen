"""Unit tests for compact citation inspector metadata and SourcePreview layout."""

from types import SimpleNamespace

import param
import pytest

pytest.importorskip('duckdb')
pytest.importorskip('panel_flowdash')

from panel.custom import JSComponent

from lumen.agent.citations import Citation
from lumen.documents.models import LayoutSpan, TableCell
from lumen.documents.text import TextEvidence
from lumen.flowdash.answers import _inspector_meta, _inspector_tooltip
from lumen.flowdash.doc_viewer_pane import SourcePreview

_QUAD = ((10.0, 20.0), (50.0, 20.0), (50.0, 30.0), (10.0, 30.0))


def _doc(title='Orders report.pdf', alias=None):
    return SimpleNamespace(
        document_id='doc1234567890abcdef',
        title=title,
        collection='fb77be5a99887766554433221100aabb',
        version='ver9876543210fedcba',
        alias=alias,
    )


def _pdf_citation(**overrides):
    defaults = dict(
        document_id='doc1234567890abcdef',
        version='ver9876543210fedcba',
        extraction_id='ext1',
        page=1,
        start=0,
        end=5,
        quote='28.40',
        quads=(_QUAD,),
        title='Orders report.pdf',
    )
    defaults.update(overrides)
    return Citation(**defaults)


def test_inspector_meta_hides_hashes_and_ids_for_unnamed_collection_and_table_cell():
    doc = _doc(alias=None)
    candidate_id = '51d1b037844d546dad127200c80f283e'
    cell = TableCell(row=1, column=3, raw='28.40', ranges=((0, 5),))
    citation = _pdf_citation(cell=cell, candidate_id=candidate_id)

    meta = _inspector_meta(citation, doc)
    assert meta == 'Orders report.pdf · p. 1 · table cell, row 2, column 4'
    for forbidden in ('Collection', doc.collection[:8], candidate_id[:8], 'r2:c4', doc.document_id[:8], doc.version[:8]):
        assert forbidden not in meta

    tooltip = _inspector_tooltip(citation, doc)
    assert 'Orders report.pdf' in tooltip
    assert doc.collection in tooltip
    assert f'{candidate_id}:r2:c4' in tooltip
    assert doc.document_id in tooltip
    assert doc.version in tooltip


def test_inspector_meta_shows_named_collection_and_provenance_variants():
    named = _doc(title='Survey.pdf', alias='Field reports')
    assert _inspector_meta(_pdf_citation(page=4, title='Survey.pdf'), named) == 'Survey.pdf · Field reports · p. 4'
    assert named.collection[:8] not in _inspector_meta(_pdf_citation(page=4, title='Survey.pdf'), named)

    fig = _pdf_citation(page=3, figure=LayoutSpan(0, 5, 'caption'))
    assert _inspector_meta(fig, _doc('Report.pdf')) == 'Report.pdf · p. 3 · figure'

    ocr_cit = _pdf_citation(page=2, ocr_confidence=63.0)
    assert _inspector_meta(ocr_cit, _doc('Scan.pdf')) == 'Scan.pdf · p. 2 · OCR, check the original'
    assert 'lowest word confidence 63/100' in _inspector_tooltip(ocr_cit, _doc('Scan.pdf'))

    ocr_cell = _pdf_citation(page=2, cell=TableCell(row=0, column=1, raw='10', ranges=((0, 2),)), ocr_confidence=78.0)
    assert _inspector_meta(ocr_cell, _doc('Scan.pdf')) == 'Scan.pdf · p. 2 · table cell, row 1, column 2 · OCR, check the original'


def test_inspector_meta_for_text_evidence_prefers_headings_and_keeps_locator_in_tooltip():
    doc = _doc(title='Review.pptx')
    slide = TextEvidence(
        doc.document_id, doc.version, 'ext1', 'pptx:slide-2/shape-2', 0, 10, 'Revenue 8%',
        doc.title, headings=('Slide 2: Annual Review',), position=2,
    )
    meta = _inspector_meta(slide, doc)
    assert meta == 'Review.pptx · Slide 2: Annual Review'
    assert 'pptx:slide-2/shape-2' not in meta
    assert 'pptx:slide-2/shape-2' in _inspector_tooltip(slide, doc)

    sheet_cell = TextEvidence(
        doc.document_id, doc.version, 'ext1', 'xlsx:Revenue!A1:D5', 0, 5, '28.40',
        'Model.xlsx', headings=('Revenue',), cell=TableCell(row=1, column=3, raw='28.40', ranges=((0, 5),)),
        candidate_id='abcd1234', position=1,
    )
    assert _inspector_meta(sheet_cell, _doc('Model.xlsx')) == 'Model.xlsx · Revenue · table cell, row 2, column 4'
    assert 'abcd1234' not in _inspector_meta(sheet_cell, _doc('Model.xlsx'))

    unheaded = TextEvidence(
        doc.document_id, doc.version, 'ext1', 'html:4', 0, 5, 'Text.', 'Notes.html', position=4,
    )
    assert _inspector_meta(unheaded, _doc('Notes.html')) == 'Notes.html · section 4'
    assert 'html:4' not in _inspector_meta(unheaded, _doc('Notes.html'))


def test_source_preview_compact_mode_hides_quote_with_pdf_and_fills_height():
    class FakeHighlight:
        def __init__(self, id, page, quads=None, label=''):
            self.id = id
            self.page = page
            self.quads = quads
            self.label = label

    class FakeViewer(JSComponent):
        object = param.Parameter(default=None)
        page = param.Integer(default=1)
        highlights = param.List(default=[])
        active_highlight = param.String(default=None, allow_None=True)

        _esm = 'export function render() {}'

        def on_load_error(self, cb):
            pass

    preview = SourcePreview(lambda *_: None, fill_height=True, hide_quote_with_pdf=True)
    citation = _pdf_citation()

    # Text-only shows the quote and stays stretch_width.
    preview.show('Literal excerpt', None, None)
    assert not preview.showing_pdf
    assert list(preview.layout) == [preview.text]
    assert preview.text.object == 'Literal excerpt'
    assert preview.layout.sizing_mode == 'stretch_width'

    # PDF with highlight drops the separate quote line and fills remaining height.
    preview.show('28.40', ('/orders.pdf', FakeViewer, FakeHighlight), 1, citation=citation, number=1, extraction_id='ext1')
    assert preview.showing_pdf
    assert preview.text not in preview.layout
    assert list(preview.layout) == [preview._reader]
    assert preview.layout.sizing_mode == 'stretch_both'
    assert preview._reader.sizing_mode == 'stretch_both'
    assert preview._reader.height is None

    # Fallback restores the quote text and stretch_width layout.
    preview.fallback()
    assert not preview.showing_pdf
    assert preview.text in preview.layout
    assert preview.text.object == '28.40'
    assert preview.text.styles == {}
    assert preview.layout.sizing_mode == 'stretch_width'

    # Default SourcePreview (Data > Documents) keeps fixed height and quote text.
    default_preview = SourcePreview(lambda *_: None)
    default_preview.show('28.40', ('/orders.pdf', FakeViewer, FakeHighlight), 1, citation=citation, number=1, extraction_id='ext1')
    assert default_preview.text in default_preview.layout
    assert default_preview._reader.height == 480
    assert default_preview.layout.sizing_mode == 'stretch_width'
