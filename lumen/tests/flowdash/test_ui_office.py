"""Exercise Office citations, speaker notes and sheet-range candidates in FlowDash."""

import json
import os
import re

from io import BytesIO

import pytest
import yaml

pytest.importorskip('pytest_playwright')
pytest.importorskip('pptx')
pytest.importorskip('openpyxl')

from panel.tests.util import serve_component
from panel_flowdash import AssetStore
from playwright.sync_api import expect

from lumen.documents.extractors.base import mime_type, profile_for, sections
from lumen.documents.extractors.office import extract
from lumen.documents.index import PassageIndex
from lumen.documents.isolation import PodmanLauncher
from lumen.tests.documents.test_office import _minimal_ooxml, make_xlsx
from lumen.tests.flowdash import test_ui_document_scope
from lumen.tests.flowdash._documents import FIRST_QUESTION_TIMEOUT
from lumen.tests.flowdash.test_documents import app
from lumen.tests.flowdash.test_ui_document_scope import _shot

reports_chat = test_ui_document_scope.reports_chat

pytestmark = [
    pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX'),
    pytest.mark.filterwarnings('ignore:reference already known'),
]


def test_pptx_slide_citation_opens_in_chat_and_data_inspector(page, reports_chat):
    import pptx

    from pptx.util import Inches

    routes, calls, owner, key = reports_chat
    prs = pptx.Presentation()
    s1 = prs.slides.add_slide(prs.slide_layouts[1])
    s1.shapes.title.text = 'Annual Review'
    s1.placeholders[1].text = 'Preliminary guidance: 2%.'
    s2 = prs.slides.add_slide(prs.slide_layouts[1])
    s2.shapes.title.text = 'Annual Review'
    s2.placeholders[1].text = 'Final revenue increased by 8%.'
    tbl_shape = s2.shapes.add_table(2, 2, Inches(1), Inches(3), Inches(5), Inches(1.5))
    tbl_shape.table.cell(0, 0).text = 'Segment'
    tbl_shape.table.cell(0, 1).text = 'Share'
    tbl_shape.table.cell(1, 0).text = 'Cloud'
    tbl_shape.table.cell(1, 1).text = '62%'
    s2.notes_slide.notes_text_frame.text = 'Speaker note on slide 2: highlight cloud mix.'
    buf = BytesIO()
    prs.save(buf)

    PassageIndex(owner._store).publish(
        owner._store.prepare(key, 'deck'), BytesIO(buf.getvalue()), title='Review.pptx',
        parser_profile=profile_for('local', mime_type('Review.pptx')),
        extract=lambda stream, version: sections(json.dumps(extract(stream.read(), 'pptx')), version),
    )
    page.set_viewport_size({'width': 1420, 'height': 850})
    serve_component(page, routes, subpaths=True)
    page.locator('.flowdash-home-chips').get_by_text('Review.pptx', exact=False).click(timeout=20000)
    composer = page.locator('.flowdash-home-ask textarea').first
    composer.fill('How did revenue change?')
    composer.press('Enter')
    page.get_by_role('button', name='Allow this question').click(timeout=FIRST_QUESTION_TIMEOUT)
    answer = page.locator('.fd-private-answer:visible')
    expect(answer).to_contain_text('Revenue increased by 8%', timeout=15000)
    assert calls

    answer.get_by_role('button', name='Inspect source 1').click()
    quote = page.get_by_text('Final revenue increased by 8%.', exact=True)
    expect(quote).to_be_visible()
    meta = page.locator('.lumen-citation-meta-line').first
    expect(meta).to_contain_text('Review.pptx · Slide 2: Annual Review')
    expect(meta).not_to_contain_text('pptx:slide-2/shape-2')
    _shot(page, 'office-slide-citation')
    meta.hover()
    expect(page.get_by_role('tooltip')).to_contain_text('pptx:slide-2/shape-2')

    page.get_by_role('button', name='Open in Data').click()
    expect(page).to_have_url(re.compile('/data/documents/[a-f0-9]{32}/[a-f0-9]{32}$'))
    expect(page.get_by_text('Section pptx:slide-2/shape-2', exact=False)).to_be_visible(timeout=15000)
    expect(quote).to_be_visible()
    expect(page.locator('.pdf-reader')).to_have_count(0)

    # Step forward past the slide table to verify speaker notes are labeled separately.
    page.get_by_role('button', name='Next section').click()
    expect(page.get_by_text('Section pptx:slide-2/table-1', exact=False)).to_be_visible()
    page.get_by_role('button', name='Next section').click()
    expect(page.get_by_text('Section pptx:slide-2/notes', exact=False)).to_be_visible()
    expect(page.get_by_text('Speaker notes', exact=False).first).to_be_visible()
    expect(page.get_by_text('Speaker note on slide 2: highlight cloud mix.', exact=True)).to_be_visible()


def test_upload_xlsx_inspect_sheet_range_and_publish_reviewed_table(page, reports, tmp_path, monkeypatch):
    routes, _, service = reports
    path = tmp_path / 'flowdash.yaml'
    spec = yaml.safe_load(path.read_text())
    spec['documents']['uploads'] = True
    path.write_text(yaml.safe_dump(spec))

    async def read_office(self, data, reader):
        return json.dumps(extract(data, reader)).encode()

    monkeypatch.setattr(PodmanLauncher, 'read_office', read_office)
    page.set_viewport_size({'width': 1420, 'height': 850})
    serve_component(page, routes, suffix='/data/documents', subpaths=True)
    page.get_by_role('button', name='Upload documents').click(timeout=15000)
    dialog = page.get_by_role('dialog')
    picker = dialog.locator('input[type=file]')
    expect(picker).to_have_attribute('accept', re.compile(r'\.docx.*\.pptx.*\.xlsx'))

    xlsx_bytes = make_xlsx()
    bad_docx = _minimal_ooxml('docx', extra={'word/vbaProject.bin': b'macro'})
    picker.set_input_files([
        {'name': 'Forecast.xlsx', 'mimeType': mime_type('Forecast.xlsx'), 'buffer': xlsx_bytes},
        {'name': 'Macro.docx', 'mimeType': mime_type('Macro.docx'), 'buffer': bad_docx},
    ])
    expect(dialog.get_by_text('Ready', exact=True)).to_be_visible(timeout=15000)
    expect(dialog.get_by_text('Failed', exact=True)).to_be_visible(timeout=15000)
    page.keyboard.press('Escape')

    # Rejected macro file left no active document artifact.
    expect(page.get_by_role('button', name='Macro.docx')).to_have_count(0)
    page.get_by_role('button', name='Forecast.xlsx').click()
    expect(page.get_by_text('Section xlsx:Summary!A1:C3', exact=False)).to_be_visible(timeout=15000)
    expect(page.get_by_text('Table candidate · xlsx:Summary!A1:C3', exact=False)).to_be_visible()
    expect(page.get_by_text('uncached_formula', exact=False)).to_be_visible()
    expect(page.get_by_text('48.5', exact=False).first).to_be_visible()
    expect(page.locator('body')).not_to_contain_text('HIDDEN_COL_VALUE')
    expect(page.locator('body')).not_to_contain_text('HIDDEN_ROW_LABEL')
    _shot(page, 'office-sheet-range')

    # Publish a clean reviewed XLSX sheet-range candidate to FlowDash via the shared TableCandidate contract.
    manager = service.session(app())
    clean_bytes = make_xlsx(include_merged=False, include_uncached_formula=False)
    col = manager.create_collection()
    launcher = service._config.launcher
    version = PassageIndex(manager._store).publish(
        manager._store.prepare(col, 'clean-xlsx'), BytesIO(clean_bytes), title='Clean.xlsx',
        parser_profile=profile_for(launcher.profile, mime_type('Clean.xlsx')),
        extract=lambda stream, ver: sections(json.dumps(extract(stream.read(), 'xlsx')), ver),
    )
    reviews = manager.tables.candidates(version.document_id)
    summary_review = next(r for r in reviews if r.candidate.headers == ('Region', 'Units', 'Revenue'))
    publication = manager.tables.publish(
        summary_review, 'Forecast 2026', (('Region', 'text'), ('Units', 'integer'), ('Revenue', 'decimal')),
    )
    store = AssetStore(str(tmp_path / 'dashboards.db'))
    try:
        asset = store.create_asset('alice', 'Forecast')
    finally:
        store.close()
    serve_component(page, routes, suffix=f'/asset/{asset.asset_id}?edit=true', subpaths=True)
    page.get_by_role('button', name='Dataflow', exact=True).click(timeout=20000)
    expect(page.get_by_text(f'forecast_2026 ({publication.ref})', exact=True)).to_be_visible(timeout=20000)
