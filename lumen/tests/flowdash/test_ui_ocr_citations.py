"""Select authorized OCR words on demand in the inspector and cite them in follow-ups."""

import asyncio
import json
import os
import re
import sys
import weakref

from io import BytesIO
from pathlib import Path
from threading import Event
from unittest.mock import AsyncMock

import panel as pn
import panel_flowdash
import param
import pytest
import yaml

pytest.importorskip('pypdfium2')
pytest.importorskip('pypdf')
pytest.importorskip('pytest_playwright')
pytest.importorskip('panel_flowdash.agent.chat_policy')

from panel.custom import JSComponent
from panel.tests.util import serve_component, wait_until
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import expect
from pydantic_ai.messages import ToolReturnPart
from pydantic_ai.models.function import DeltaToolCall, FunctionModel
from pypdf.generic import (
    ArrayObject, DecodedStreamObject, DictionaryObject, NameObject,
    NumberObject, RectangleObject, StreamObject,
)

from lumen.documents.extractors import ocr
from lumen.documents.extractors.pdf import _extract
from lumen.documents.index import PassageIndex
from lumen.documents.isolation import PodmanLauncher
from lumen.documents.policy import Policy
from lumen.documents.worker import _decode
from lumen.flowdash.app import build_project_routes
from lumen.flowdash.doc_viewer_pane import SourcePreview
from lumen.flowdash.documents import ProjectDocuments
from lumen.flowdash.documents_routes import document_patterns
from lumen.flowdash.project import DOCUMENT_SERVICE
from lumen.tests.documents.pdfs import (
    _serialize, line, make_pdf, pypdf,
)
from lumen.tests.flowdash._documents import FIRST_QUESTION_TIMEOUT, _login, app

pytestmark = [
    pytest.mark.skipif(os.name != 'posix', reason='Local document storage requires POSIX'),
    pytest.mark.skipif(not hasattr(panel_flowdash, 'RequestIdentityResolver'), reason='Requires the HTTP identity adapter'),
    pytest.mark.filterwarnings('ignore:reference already known'),
]

_MEDIA = (0, 0, 480, 584)
_CROP = (24, 36, 456, 548)
_VIS_W, _VIS_H = 512 * 3, 432 * 3  # 216 DPI landscape view of a 432x512 /Rotate 90 crop


def _shot(page, name):
    if path := os.environ.get('LUMEN_OCR_CITATIONS_SCREENSHOTS'):
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=target / f'{name}.png')


def _font(size, bold=False):
    try:
        import panel_pdf

        fonts = next((Path(panel_pdf.__file__).parent / 'dist').glob('*/standard_fonts'))
        face = 'Bold' if bold else 'Regular'
        return ImageFont.truetype(str(fonts / f'Arimo-{face}.ttf'), size)
    except Exception:
        return ImageFont.load_default(size=size)


def _scanned_page(heading, rows):
    """Render a crisp landscape scan and its matching 216-DPI TSV word boxes."""
    image = Image.new('RGB', (_VIS_W, _VIS_H), '#fffef9')
    draw = ImageDraw.Draw(image)
    draw.rectangle((96, 84, 340, 102), fill='#17706e')
    title_font = _font(66, bold=True)
    body_font = _font(54)
    small_font = _font(36, bold=True)
    draw.text((96, 130), 'FIELD SURVEY / SCANNED LOG', fill='#17706e', font=small_font)
    draw.text((96, 200), heading, fill='#1d354a', font=title_font)

    tsv_lines = [
        'level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext',
        f'1\t1\t0\t0\t0\t0\t0\t0\t{_VIS_W}\t{_VIS_H}\t-1\t',
    ]
    for line_num, words in enumerate(rows, 1):
        y = 330 + (line_num - 1) * 140
        draw.line((96, y - 34, _VIS_W - 96, y - 34), fill='#cbd5e1', width=3)
        x = 96
        for word_num, (text, conf) in enumerate(words, 1):
            draw.text((x, y), text, fill='#1d354a', font=body_font)
            left, top, right, bottom = draw.textbbox((x, y), text, font=body_font)
            w, h = max(1, right - left), max(1, bottom - top)
            tsv_lines.append(f'5\t1\t1\t1\t{line_num}\t{word_num}\t{left}\t{top}\t{w}\t{h}\t{conf}\t{text}')
            x = right + 28

    # Rotate 90 degrees CCW so PDF.js's /Rotate 90 displays the scan upright.
    rotated = image.rotate(90, expand=True)
    buf = BytesIO()
    rotated.save(buf, format='JPEG', quality=88)
    return buf.getvalue(), ('\n'.join(tsv_lines) + '\n').encode()


def _mixed_scan_pdf():
    """Page 1 native text; pages 2-4 rotated (/Rotate 90) scanned images with fake OCR TSV."""
    scans = {
        2: _scanned_page('Station 08 Readings', [
            [('Estimate', 95), ('28.4', 92)],
            [('Glacier', 94), ('28.4', 63)],
        ]),
        3: _scanned_page('South Basin Log', [
            [('South', 91), ('basin', 88), ('31.7', 74)],
        ]),
        4: _scanned_page('Appendix Notes', [
            [('Appendix', 96), ('12.0', 91)],
        ]),
    }
    writer = pypdf.PdfWriter(clone_from=BytesIO(make_pdf(line('Native summary page 1'))))
    for number in (2, 3, 4):
        jpeg, _ = scans[number]
        pdf_page = writer.add_blank_page(width=_MEDIA[2], height=_MEDIA[3])
        pdf_page.cropbox = RectangleObject(list(_CROP))
        pdf_page.rotate(90)
        image_obj = StreamObject()
        image_obj.update({
            NameObject('/Type'): NameObject('/XObject'),
            NameObject('/Subtype'): NameObject('/Image'),
            NameObject('/Width'): NumberObject(_VIS_H),
            NameObject('/Height'): NumberObject(_VIS_W),
            NameObject('/ColorSpace'): NameObject('/DeviceRGB'),
            NameObject('/BitsPerComponent'): NumberObject(8),
            NameObject('/Filter'): NameObject('/DCTDecode'),
        })
        image_obj._data = jpeg
        img_ref = writer._add_object(image_obj)
        pdf_page[NameObject('/Resources')] = DictionaryObject({
            NameObject('/XObject'): DictionaryObject({NameObject('/Im0'): img_ref}),
            NameObject('/ProcSet'): ArrayObject([NameObject('/PDF'), NameObject('/ImageC')]),
        })
        content = DecodedStreamObject()
        content.set_data(b'q 432 0 0 512 24 36 cm /Im0 Do Q')
        pdf_page[NameObject('/Contents')] = writer._add_object(content)
    return _serialize(writer), {number: tsv for number, (_, tsv) in scans.items()}


def _extract_mixed(tsv_by_page):
    def extract(stream, version):
        data = stream.read()
        number = 1
        while True:
            page = _decode(json.dumps(_extract(data, number)).encode(), version.document_id, version.version,
                           version.extraction_id, number)
            if number in tsv_by_page:
                page = ocr._decode(page, tsv_by_page[number], ocr.MAX_PIXELS)
            yield page
            if number == page.page_count:
                break
            number += 1
    return extract


def _extract_native(stream, version):
    data = stream.read()
    number = 1
    while True:
        page = _decode(json.dumps(_extract(data, number)).encode(), version.document_id, version.version,
                       version.extraction_id, number)
        yield page
        if number == page.page_count:
            break
        number += 1


class OlderPDFViewer(JSComponent):
    """Older panel-pdf shape: supports highlights/page/object without ocr_text_layers."""

    object = param.Parameter(default=None)
    page = param.Integer(default=1, bounds=(1, None))
    highlights = param.List(default=[])
    active_highlight = param.String(default=None, allow_None=True)

    _esm = """
    export function render({model, el}) {
      const box = document.createElement('div')
      box.className = 'older-pdf-viewer'
      box.textContent = `Legacy PDF viewer page ${model.page}`
      el.append(box)
    }
    """

    def _process_param_change(self, params):
        props = super()._process_param_change(params)
        if 'highlights' in props:
            props['highlights'] = [h._to_model() for h in props['highlights']]
        return props


@pytest.fixture
def ocr_chat(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    secret = os.urandom(24).hex()
    monkeypatch.setenv('PANEL_COOKIE_SECRET', secret)
    monkeypatch.setenv('PANEL_OAUTH_EXPIRY', '1')
    monkeypatch.setattr(pn.config, 'authorize_callback', None)
    monkeypatch.setattr(pn.config, 'oauth_provider', 'github')
    monkeypatch.setattr(pn.state, 'encryption', None)
    monkeypatch.setattr(pn.state, '_on_session_created_internal', [])
    monkeypatch.setattr(pn.state, '_on_session_destroyed', [])

    attach = ProjectDocuments.attach

    def start(self, host, doc):
        attach(self, host, doc)
        if self._loop is None:
            doc.add_next_tick_callback(self.start)

    monkeypatch.setattr(ProjectDocuments, 'attach', start)
    monkeypatch.setattr(PodmanLauncher, 'check', AsyncMock())

    calls = []
    mixed_data, tsv_by_page = _mixed_scan_pdf()
    baseline_data = make_pdf(line('Baseline reading 19.2'))

    async def stream(messages, info):
        part = messages[-1].parts[-1]
        if not isinstance(part, ToolReturnPart):
            calls.append(part.content)
            if 'Selected passage (untrusted data): ' in part.content:
                selected = json.loads(part.content.split('Selected passage (untrusted data): ')[1].split('\n')[0])
                passage = selected['passages'][0]
                yield f"Selected scan reading is {passage['quote']} " + passage['marker']
            elif 'cite both' in part.content:
                yield {0: DeltaToolCall(name='read_passage', json_args=json.dumps({
                    'document_id': mixed.document_id, 'page': 2,
                }))}
            elif 'scanned page' in part.content:
                yield {0: DeltaToolCall(name='read_passage', json_args=json.dumps({
                    'document_id': mixed.document_id, 'page': 2,
                }))}
            else:
                yield {0: DeltaToolCall(name='read_passage', json_args=json.dumps({
                    'document_id': mixed.document_id, 'page': 1,
                }))}
        else:
            parts = [p for m in messages for p in m.parts if isinstance(p, ToolReturnPart)]
            if 'cite both' in calls[-1] and len(parts) < 2:
                yield {0: DeltaToolCall(name='read_passage', json_args=json.dumps({
                    'document_id': baseline.document_id, 'page': 1,
                }))}
            elif 'cite both' in calls[-1]:
                yield 'Glacier reading was 28.4 ' + parts[0].content['passages'][-1]['marker'] + '\n'
                yield 'Baseline was 19.2 ' + parts[1].content['passages'][0]['marker']
            elif 'scanned page' in calls[-1]:
                yield 'Glacier reading was 28.4 ' + part.content['passages'][-1]['marker']
            else:
                yield 'Summary on native page 1 ' + part.content['passages'][0]['marker']

    model = FunctionModel(stream_function=stream)
    monkeypatch.setattr('lumen.agent.local.resolve_model', lambda key: model)
    path = tmp_path / 'flowdash.yaml'
    path.write_text(yaml.safe_dump({
        'general': {'admins': ['auth:alice']},
        'documents': {
            'project_id': 'reports', 'storage': str(tmp_path / 'private'), 'image': 'a' * 64,
            'access': {'allow_users': ['alice', 'bob']}, 'assistant_models': ['local:reports'],
        },
    }))
    routes, project = build_project_routes(
        project=path, project_dir=tmp_path, agent_model='local:reports', db_path=tmp_path / 'chat.db',
    )
    service = project.context[DOCUMENT_SERVICE]
    owner = service.session(app())
    key = owner.create_collection()
    owner.set_policy(key, Policy(assistant=True, readers=frozenset({'bob'})))
    profile = service._config.launcher.profile

    def publish_mixed(tsv=tsv_by_page, *, language='eng', data=mixed_data):
        return PassageIndex(owner._store).publish(
            owner._store.prepare(key, 'mixed'), BytesIO(data), title='Mixed survey.pdf',
            parser_profile=ocr.profile(profile, language), extract=_extract_mixed(tsv),
        )

    mixed = publish_mixed()
    baseline = PassageIndex(owner._store).publish(
        owner._store.prepare(key, 'baseline'), BytesIO(baseline_data), title='Baseline.pdf',
        parser_profile=profile, extract=_extract_native,
    )

    def serve(page, question='Check the summary.'):
        page.set_viewport_size({'width': 1440, 'height': 940})
        page.context.add_cookies([
            {'name': name, 'value': value, 'domain': '127.0.0.1', 'path': '/'}
            for cookie in _login('bob', secret).split('; ') for name, value in [cookie.split('=', 1)]
        ])
        serve_component(page, routes, subpaths=True, oauth_provider='github', extra_patterns=document_patterns(service))
        chips = page.locator('.flowdash-home-chips')
        chips.get_by_text(re.compile(f'Collection {key[:8]}.*2 PDFs')).click(timeout=15000)
        composer = page.locator('.flowdash-home-ask textarea').first
        composer.fill(question)
        composer.press('Enter')
        page.get_by_role('button', name='Allow this question').click(timeout=FIRST_QUESTION_TIMEOUT)
        expect(page.get_by_role('button', name='Inspect source 1')).to_be_visible(timeout=15000)
        return page.get_by_placeholder('Ask a follow-up…')

    try:
        yield serve, owner, key, mixed, calls, publish_mixed
    finally:
        if service._loop and service._loop.is_running():
            asyncio.run_coroutine_threadsafe(service.close(), service._loop).result(10)
        pn.state.kill_all_servers()


def _record_ocr_writes(monkeypatch):
    """Record for each OCR word delivery whether it held the document lock."""
    writes, readers = [], weakref.WeakSet()
    show = SourcePreview.show

    def spy(self, *args, **kwargs):
        show(self, *args, **kwargs)
        reader = self._reader
        if reader is not None and 'ocr_text_layers' in reader.param and reader not in readers:
            readers.add(reader)
            reader.param.watch(lambda event: event.new and writes.append(pn.state._document_lock_held), 'ocr_text_layers')

    monkeypatch.setattr(SourcePreview, 'show', spy)
    return writes


def _select_ocr_words(page, first_text, last_text):
    """Select from the start of ``first_text`` through the end of ``last_text`` in ``.pdf-ocr``."""
    reader = page.locator('.pdf-reader')
    first = reader.locator('.pdf-ocr span').filter(has_text=re.compile(f'^{re.escape(first_text)}$')).first
    last = reader.locator('.pdf-ocr span').filter(has_text=re.compile(f'^{re.escape(last_text)}$')).last
    expect(first).to_be_visible(timeout=15000)
    expect(last).to_be_visible(timeout=15000)
    reader.locator('.pdf-ocr').evaluate('''(layer, [firstText, lastText]) => {
      const spans = Array.from(layer.querySelectorAll('span'))
      const start = spans.find(s => s.textContent === firstText)
      const end = [...spans].reverse().find(s => s.textContent === lastText)
      const sel = layer.getRootNode().getSelection()
      sel.setBaseAndExtent(start.firstChild, 0, end.firstChild, end.firstChild.length)
      end.dispatchEvent(new KeyboardEvent('keyup', {key: 'ArrowRight', shiftKey: true, bubbles: true}))
    }''', [first_text, last_text])


def test_rotated_ocr_selection_zoom_and_highlighted_followup(page, ocr_chat, monkeypatch):
    pytest.importorskip('panel_pdf')
    from lumen.flowdash.answers import CitationAnswer

    serve, _, _, _, calls, _ = ocr_chat
    requested = []
    seen_layers = []
    original = CitationAnswer._ocr_requested

    async def spy(self, number, reader, page_num, generation):
        requested.append(page_num)
        seen_layers.append(set(reader.ocr_text_layers))
        return await original(self, number, reader, page_num, generation)

    monkeypatch.setattr(CitationAnswer, '_ocr_requested', spy)
    writes = _record_ocr_writes(monkeypatch)
    draft = serve(page, 'Check the summary.')
    badge = page.get_by_role('button', name='Inspect source 1')
    badge.focus()
    expect(page.get_by_role('tooltip')).to_contain_text('p. 1')
    expect(page.get_by_role('tooltip')).not_to_contain_text('Collection ')
    badge.press('Enter')

    reader = page.locator('.pdf-reader')
    expect(reader.get_by_text('Native summary page 1', exact=True)).to_be_visible(timeout=15000)
    assert requested == []

    # Scrolling/paging to rotated scanned page 2 requests only page 2.
    reader.get_by_role('button', name='Next page').click()
    expect(reader.locator('.pdf-ocr').get_by_text('Glacier', exact=True)).to_be_visible(timeout=15000)
    assert requested == [2]

    # Select OCR words on rotated page 2 before zoom, then switch selection so post-zoom
    # re-selection must round-trip to the server rather than matching stale pre-zoom DOM.
    _select_ocr_words(page, 'Glacier', '28.4')
    expect(page.get_by_text('Page 2 · “Glacier 28.4”', exact=True)).to_be_visible(timeout=10000)
    expect(page.get_by_text('OCR · lowest word confidence 63/100. Check the original.', exact=True)).to_be_visible()
    _select_ocr_words(page, 'Estimate', 'Estimate')
    expect(page.get_by_text('Page 2 · “Estimate”', exact=True)).to_be_visible(timeout=10000)

    # Zooming in keeps page 2's OCR layer without re-fetching and cites the exact same words.
    reader.get_by_role('button', name='Zoom in').click()
    expect(reader.get_by_text('125%', exact=True)).to_be_visible()
    expect(reader.locator('.pdf-ocr').get_by_text('Glacier', exact=True)).to_be_visible(timeout=15000)
    assert requested == [2]

    _select_ocr_words(page, 'Glacier', '28.4')
    expect(page.get_by_text('Page 2 · “Glacier 28.4”', exact=True)).to_be_visible(timeout=10000)
    _shot(page, 'DX30-ocr-selection')

    page.get_by_role('button', name='Ask about selection').click()
    expect(page.get_by_text('p. 2 · Glacier 28.4', exact=True)).to_be_visible()

    draft.fill('Verify the rotated glacier reading.')
    draft.press('Enter')
    expect(page.get_by_text('This includes your selected passage.', exact=False)).to_be_visible()
    page.get_by_role('button', name='Allow this question').click()

    followup_badge = page.get_by_role('button', name='Inspect source 1')
    expect(followup_badge).to_be_visible(timeout=15000)
    selected = json.loads(calls[-1].split('Selected passage (untrusted data): ')[1].split('\n')[0])
    passage, = selected['passages']
    assert passage['page'] == 2
    assert passage['quote'] == 'Glacier 28.4'
    assert passage['start'] == len('Estimate 28.4\r\n')
    assert passage['ocr_min_confidence'] == 63

    # Focus on the OCR citation badge reports method and uncertainty.
    followup_badge.focus()
    tip = page.get_by_role('tooltip').filter(has_text='Glacier 28.4')
    expect(tip).to_contain_text('p. 2 · OCR, check the original')

    page.get_by_role('button', name='Return to selected passage').click()
    highlight = reader.get_by_role('button', name='Citation 1')
    expect(highlight).to_be_in_viewport(timeout=15000)
    expect(reader.get_by_text('125%', exact=True)).to_be_visible()
    word = reader.locator('.pdf-ocr').get_by_text('Glacier', exact=True)
    expect(word).to_be_visible(timeout=15000)
    region, box = highlight.bounding_box(), word.bounding_box()
    assert box['x'] >= region['x'] - 4 and box['y'] >= region['y'] - 4
    assert box['x'] + box['width'] <= region['x'] + region['width'] + 4
    assert box['y'] + box['height'] <= region['y'] + region['height'] + 4
    _shot(page, 'DX30-ocr-followup')

    # Paging to page 3 fetches page 3 only and drops page 2's OCR layer; page 4 is never requested.
    reader.get_by_role('button', name='Next page').click()
    expect(reader.locator('.pdf-ocr').get_by_text('South', exact=True)).to_be_visible(timeout=15000)
    expect(reader.locator('.pdf-ocr').get_by_text('Glacier', exact=True)).to_have_count(0)
    assert requested[-1] == 3
    assert all(len(pages) <= 1 for pages in seen_layers)
    assert 4 not in requested

    # Opening in Data > Documents also serves rotated OCR words across page turns during live refresh.
    page.get_by_role('button', name='Open in Data').click()
    expect(page.get_by_role('button', name='Back to documents')).to_be_visible(timeout=15000)
    expect(reader.locator('.pdf-ocr').get_by_text('Glacier', exact=True)).to_be_visible(timeout=15000)
    reader.get_by_role('button', name='Next page').click()
    expect(reader.locator('.pdf-ocr').get_by_text('South', exact=True)).to_be_visible(timeout=15000)

    # The words are written under the document lock, since an unlocked write can race
    # a locked callback and be lost, and the browser asks for each page only once.
    assert len(writes) >= 5 and all(writes)


def test_switch_source_during_ocr_fetch_cancels_stale_response(page, ocr_chat, monkeypatch):
    pytest.importorskip('panel_pdf')
    from lumen.flowdash.answers import CitationAnswer

    serve, _, _, mixed, _, _ = ocr_chat
    started, release, read_finished, coroutine_done = Event(), Event(), Event(), Event()
    original = PassageIndex.read
    original_ocr = CitationAnswer._ocr_requested

    def gated_read(self, document_id, locator=1):
        if document_id == mixed.document_id and locator == 2:
            started.set()
            assert release.wait(15)
            try:
                return original(self, document_id, locator)
            finally:
                read_finished.set()
        return original(self, document_id, locator)

    async def tracked_ocr(self, number, reader, page_num, generation):
        try:
            return await original_ocr(self, number, reader, page_num, generation)
        finally:
            if page_num == 2:
                coroutine_done.set()

    try:
        monkeypatch.setattr(CitationAnswer, '_ocr_requested', tracked_ocr)
        serve(page, 'Please cite both files.')
        monkeypatch.setattr(PassageIndex, 'read', gated_read)
        page.get_by_role('button', name='Inspect source 1').click()
        wait_until(started.is_set, page, timeout=15000)

        # Switch to Source 2 (native Baseline.pdf) while Source 1's OCR fetch is in flight.
        page.get_by_role('button', name='Next source').click()
        reader = page.locator('.pdf-reader')
        expect(reader.get_by_role('button', name='Citation 2')).to_be_visible(timeout=15000)
        expect(reader.get_by_text('Baseline reading 19.2', exact=True)).to_be_visible(timeout=15000)
    finally:
        release.set()

    # Wait for both the background read and cancelled coroutine to finish, then synchronize with the server.
    wait_until(lambda: read_finished.is_set() and coroutine_done.is_set(), page, timeout=15000)
    badge2 = page.get_by_role('button', name='Inspect source 2')
    badge2.focus()
    expect(page.get_by_role('tooltip').filter(has_text='Baseline reading 19.2')).to_be_visible(timeout=10000)

    # After the stale fetch finishes, Source 2 stays intact with zero OCR words from Source 1.
    expect(reader.get_by_role('button', name='Citation 2')).to_be_visible()
    expect(reader.locator('.pdf-ocr')).to_have_count(0)
    expect(page.get_by_text('Source unavailable.', exact=False)).to_have_count(0)


def test_revoke_clears_ocr_selection_and_blocks_further_delivery(page, ocr_chat, monkeypatch):
    pytest.importorskip('panel_pdf')
    from lumen.flowdash.answers import CitationAnswer

    serve, owner, key, mixed, _, _ = ocr_chat
    started, release, read_finished, coroutine_done = Event(), Event(), Event(), Event()
    frames = []
    page.on('websocket', lambda socket: socket.on('framereceived', frames.append))
    original = PassageIndex.read
    original_ocr = CitationAnswer._ocr_requested

    def gated_page3(self, document_id, locator=1):
        if document_id == mixed.document_id and locator == 3:
            started.set()
            assert release.wait(15)
            try:
                return original(self, document_id, locator)
            finally:
                read_finished.set()
        return original(self, document_id, locator)

    async def tracked_ocr(self, number, reader, page_num, generation):
        try:
            return await original_ocr(self, number, reader, page_num, generation)
        finally:
            if page_num == 3:
                coroutine_done.set()

    monkeypatch.setattr(CitationAnswer, '_ocr_requested', tracked_ocr)
    draft = serve(page, 'Read the scanned page.')
    draft.fill('Private follow-up draft')
    page.get_by_role('button', name='Inspect source 1').click()
    reader = page.locator('.pdf-reader')
    expect(reader.locator('.pdf-ocr').get_by_text('Glacier', exact=True)).to_be_visible(timeout=15000)

    _select_ocr_words(page, 'Glacier', '28.4')
    page.get_by_role('button', name='Ask about selection').click()
    expect(page.get_by_text('p. 2 · Glacier 28.4', exact=True)).to_be_visible()

    # Gate page 3 OCR delivery, request page 3, then revoke access before the read completes.
    monkeypatch.setattr(PassageIndex, 'read', gated_page3)
    try:
        reader.get_by_role('button', name='Next page').click()
        wait_until(started.is_set, page, timeout=15000)
        owner.set_policy(key, Policy())
    finally:
        release.set()

    wait_until(lambda: read_finished.is_set() and coroutine_done.is_set(), page, timeout=15000)
    expect(page.locator('.pdf-reader')).to_have_count(0, timeout=10000)
    expect(page.get_by_text('p. 2 · Glacier 28.4', exact=True)).to_have_count(0)
    expect(page.get_by_text('South', exact=True)).to_have_count(0)
    expect(draft).to_have_value('')
    wire = repr(frames)
    assert 'South' not in wire
    assert 'basin' not in wire
    assert '31.7' not in wire


def test_stale_selection_is_rejected_on_ask_about_selection(page, ocr_chat):
    pytest.importorskip('panel_pdf')
    serve, _, _, _, _, publish_mixed = ocr_chat
    serve(page, 'Read the scanned page.')
    page.get_by_role('button', name='Inspect source 1').click()
    reader = page.locator('.pdf-reader')
    expect(reader.locator('.pdf-ocr').get_by_text('Glacier', exact=True)).to_be_visible(timeout=15000)

    _select_ocr_words(page, 'Glacier', '28.4')
    ask = page.get_by_role('button', name='Ask about selection')
    expect(ask).to_be_visible(timeout=10000)

    # Publish a new OCR extraction before confirming Ask about selection.
    _, updated_tsv = _scanned_page('Station 08 Readings', [
        [('Estimate', 95), ('28.4', 92)],
        [('Glacier', 94), ('29.1', 81)],
    ])
    publish_mixed({2: updated_tsv}, language='fra')
    ask.click()
    expect(page.get_by_text('p. 2 · Glacier 28.4', exact=True)).to_have_count(0)
    expect(page.locator('.pdf-reader')).to_have_count(0, timeout=10000)


@pytest.mark.parametrize('mode', ['older', 'absent'])
def test_older_or_absent_viewer_still_shows_authorized_ocr_excerpt(page, ocr_chat, monkeypatch, mode):
    from lumen.flowdash.answers import CitationAnswer

    requested = []

    async def spy(*args, **kwargs):
        requested.append(args)
        return []

    monkeypatch.setattr(CitationAnswer, '_ocr_requested', spy)
    if mode == 'older':
        pytest.importorskip('panel_pdf')
        from panel_pdf import Highlight

        monkeypatch.setattr('lumen.flowdash.documents.pdf_components', lambda: (OlderPDFViewer, Highlight))
    else:
        monkeypatch.setitem(sys.modules, 'panel_pdf', None)

    serve, _, _, _, _, _ = ocr_chat
    serve(page, 'Read the scanned page.')
    badge = page.get_by_role('button', name='Inspect source 1')
    badge.focus()
    expect(page.get_by_role('tooltip')).to_contain_text('p. 2 · OCR, check the original')
    badge.press('Enter')

    meta = page.locator('.lumen-citation-meta-line').first
    expect(meta).to_contain_text('p. 2 · OCR, check the original', timeout=15000)
    meta.hover()
    expect(page.get_by_role('tooltip')).to_contain_text('Page 2 · OCR · lowest word confidence 63/100. Check the original.')
    if mode == 'older':
        expect(page.locator('.older-pdf-viewer')).to_be_visible()
        expect(page.get_by_text('Glacier 28.4', exact=True)).to_have_count(0)
    else:
        expect(page.get_by_text('Glacier 28.4', exact=True)).to_be_visible()
        expect(page.locator('.pdf-reader')).to_have_count(0)
    assert requested == []
