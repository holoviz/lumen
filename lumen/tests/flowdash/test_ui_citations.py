"""A signed-in private turn and the PDF requests made by its browser."""

import itertools
import json
import os
import re
import sys

from io import BytesIO
from pathlib import Path

import panel as pn
import panel_flowdash
import pytest
import yaml

pytest.importorskip('pypdfium2')
pytest.importorskip('pypdf')
pytest.importorskip('pytest_playwright')
pytest.importorskip('panel_flowdash.agent.chat_policy')

from panel.tests.util import serve_component
from playwright.sync_api import expect
from pydantic_ai.messages import ToolReturnPart
from pydantic_ai.models.function import DeltaToolCall, FunctionModel

from lumen.documents.chunking import Section
from lumen.documents.extractors.pdf import _extract
from lumen.documents.index import PassageIndex
from lumen.documents.policy import Policy
from lumen.documents.tables import annotate
from lumen.documents.worker import _decode
from lumen.flowdash.app import build_project_routes
from lumen.flowdash.documents_routes import document_patterns
from lumen.flowdash.project import DOCUMENT_SERVICE
from lumen.tests.documents._helpers import at
from lumen.tests.documents.pdfs import line, make_pdf
from lumen.tests.flowdash._documents import FIRST_QUESTION_TIMEOUT, _login, app

pytestmark = [
    pytest.mark.skipif(os.name != 'posix', reason='Local document storage requires POSIX'),
    pytest.mark.skipif(not hasattr(panel_flowdash, 'RequestIdentityResolver'), reason='Requires the HTTP identity adapter'),
    pytest.mark.filterwarnings('ignore:reference already known'),
]
_PREFIX = '/team/reports'


def _shot(page, name):
    if path := os.environ.get('LUMEN_SCREENSHOTS'):
        page.screenshot(path=Path(path) / f'{name}.png')


def _pages(stream, version):
    data = stream.read()
    number = 1
    while True:
        page = _decode(json.dumps(_extract(data, number)).encode(), version.document_id, version.version,
                       version.extraction_id, number)
        yield page
        if number == page.page_count:
            break
        number += 1


@pytest.fixture
def reports_server(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    secret = os.urandom(24).hex()
    monkeypatch.setenv('PANEL_COOKIE_SECRET', secret)
    monkeypatch.setenv('PANEL_OAUTH_EXPIRY', '1')
    monkeypatch.setattr(pn.config, 'authorize_callback', None)
    monkeypatch.setattr(pn.config, 'oauth_provider', 'github')
    monkeypatch.setattr(pn.state, 'encryption', None)
    monkeypatch.setattr(pn.state, '_on_session_created_internal', [])
    monkeypatch.setattr(pn.state, '_on_session_destroyed', [])
    path = tmp_path / 'flowdash.yaml'
    path.write_text(yaml.safe_dump({
        'general': {'admins': ['auth:alice']},
        'documents': {
            'project_id': 'reports', 'storage': str(tmp_path / 'private'), 'image': 'a' * 64,
            'access': {'allow_users': ['alice', 'bob']}, 'assistant_models': ['local:reports'],
        },
    }))

    forged = False

    async def stream(messages, info):
        nonlocal forged
        parts = [p for message in messages for p in message.parts if isinstance(p, ToolReturnPart)]
        if len(parts) < 2:
            doc, page = (first, 8) if not parts else (second, 1)
            yield {0: DeltaToolCall(name='read_passage', json_args=json.dumps({
                'document_id': doc.document_id, 'page': page,
            }))}
            return
        marker = parts[0].content['passages'][-1]['marker']
        if 'literal' in messages[0].parts[-1].content:
            if not forged:
                forged = True
                yield 'Forged badge [1] ' + marker
                return
            yield '<img src=https://invalid.example onerror=alert()> https://invalid.example '
        yield 'The final measurement was 28.4 ' + marker[:9]
        yield marker[9:] + '\n'
        yield 'The baseline was 19.2 ' + parts[1].content['passages'][0]['marker']

    model = FunctionModel(stream_function=stream)
    monkeypatch.setattr('lumen.agent.local.resolve_model', lambda key: model)
    routes, project = build_project_routes(
        project=path, project_dir=tmp_path, agent_model='local:reports', db_path=tmp_path / 'chat.db', url_prefix=_PREFIX,
    )
    service = project.context[DOCUMENT_SERVICE]
    owner = service.session(app())
    key = owner.create_collection()
    owner.set_policy(key, Policy(assistant=True, readers=frozenset({'bob'})))

    def publish(name, data):
        return PassageIndex(owner._store).publish(
            owner._store.prepare(key, name), BytesIO(data), title=name,
            parser_profile=service._config.launcher.profile, extract=_pages,
        )

    first = publish('Field notes.pdf', make_pdf(
        line('Initial 28.4'), *([b''] * 6),
        line('Estimate 28.4') + b' BT /F 12 Tf 210 430 Td (Final measurement 28.4) Tj ET',
    ))
    second = publish('Baseline.pdf', make_pdf(line('Baseline <b>19.2</b>')))

    def serve(page, question='Compare the final measurement with the baseline.'):
        page.context.add_cookies([
            {'name': name, 'value': value, 'domain': '127.0.0.1', 'path': '/'}
            for cookie in _login('bob', secret).split('; ') for name, value in [cookie.split('=', 1)]
        ])
        serve_component(page, routes, subpaths=True, prefix=_PREFIX, suffix=_PREFIX + '/',
                        oauth_provider='github', extra_patterns=document_patterns(service))
        chips = page.locator('.flowdash-home-chips')
        chips.get_by_text(re.compile('Collection .*2 PDFs')).click(timeout=15000)
        composer = page.locator('.flowdash-home-ask textarea').first
        composer.fill(question)
        composer.press('Enter')
        page.get_by_role('button', name='Allow this question').click(timeout=FIRST_QUESTION_TIMEOUT)
        badge = page.get_by_role('button', name='Inspect source 1')
        expect(badge).to_be_visible(timeout=15000)
        return badge

    try:
        yield serve, owner, key, publish
    finally:
        pn.state.kill_all_servers()


def test_data_previews_a_structural_block_as_literal_text(page, reports):
    routes, _, service = reports
    owner = service.session(app())
    key = owner.create_collection()
    text = '<img src="https://invalid.example"> & [link](https://invalid.example)'
    PassageIndex(owner._store).publish(
        owner._store.prepare(key, 'notes'), BytesIO(text.encode()), title='Notes.md', parser_profile='text',
        extract=lambda stream, version: [Section('Introduction', text)],
    )
    serve_component(page, routes, suffix='/data/documents', subpaths=True)
    page.get_by_role('button', name='Notes.md').click(timeout=15000)
    expect(page.get_by_text('Section Introduction', exact=False)).to_be_visible()
    expect(page.get_by_text(text, exact=True)).to_be_visible()
    expect(page.locator('.pdf-reader, img[src*="invalid.example"], a[href*="invalid.example"]')).to_have_count(0)


def test_keyboard_inspection_uses_the_cited_occurrence(page, reports_server, browser):
    pytest.importorskip('panel_pdf')
    serve, owner, key, _ = reports_server
    page.set_viewport_size({'width': 1440, 'height': 900})
    badge = serve(page)
    badge.focus()
    tip = page.get_by_role('tooltip').filter(has_text='Final measurement 28.4')
    expect(tip).to_contain_text('Field notes.pdf · p. 8')
    expect(tip).not_to_contain_text('Collection ')
    expect(tip).not_to_contain_text(key[:8])
    _shot(page, 'passage')
    with page.expect_response(re.compile(_PREFIX + '/lumen/documents/.*/versions/.*/content$'), timeout=15000) as opened:
        badge.press('Enter')
    assert opened.value.status == 206
    expect(tip).to_be_hidden()
    reader = page.locator('.pdf-reader')
    highlight = reader.get_by_role('button', name='Citation 1')
    expect(highlight).to_be_in_viewport(timeout=15000)
    final = reader.get_by_text('Final measurement 28.4', exact=True)
    expect(final).to_be_visible()
    region, text = highlight.bounding_box(), final.bounding_box()
    assert text['y'] <= region['y'] + region['height'] / 2 <= text['y'] + text['height']
    for _ in range(3):
        reader.get_by_role('button', name='Rotate clockwise').click()
    expect(highlight).to_be_in_viewport(timeout=15000)
    _shot(page, 'split')
    other = browser.new_context()
    try:
        assert other.request.get(opened.value.url, headers={'Range': 'bytes=0-4'}).status == 404
    finally:
        other.close()
    page.get_by_role('button', name='Next source').click()
    expect(reader.get_by_role('button', name='Citation 2')).to_be_visible(timeout=15000)
    expect(highlight).to_have_count(0)
    page.get_by_role('button', name='Previous source').click()
    expect(highlight).to_be_in_viewport(timeout=15000)
    page.get_by_role('button', name='Open in Data').click()
    expect(page).to_have_url(re.compile('/data/documents/[a-f0-9]{32}/[a-f0-9]{32}$'))
    expect(page.get_by_role('button', name='Back to documents')).to_be_visible()
    expect(highlight).to_be_in_viewport(timeout=15000)
    original = reader.element_handle()
    reader.get_by_role('button', name='Previous page').click()
    expect(page.get_by_text('Page 7 of 8 · Characters', exact=False)).to_be_visible()
    expect(page.get_by_text('No text on this page.')).to_be_visible()
    # Turn back with Data's text pager, not the viewer toolbar.
    page.get_by_role('button', name='Next page').last.click()
    expect(page.get_by_text('Page 8 of 8 · Characters', exact=False)).to_be_visible()
    expect(highlight).to_be_in_viewport(timeout=15000)
    assert original.evaluate('el => el.isConnected')
    owner.set_policy(key, Policy())
    expect(reader).to_have_count(0, timeout=10000)


def test_text_fallback_and_replacement(page, reports_server, monkeypatch):
    monkeypatch.setitem(sys.modules, 'panel_pdf', None)
    serve, _, _, publish = reports_server
    frames = []
    page.on('websocket', lambda socket: socket.on('framereceived', frames.append))
    badge = serve(page, 'Keep the literal example.')
    assert 'Forged badge' not in repr(frames)
    answer = page.locator('.fd-private-answer:visible')
    expect(answer).to_contain_text('<img src=https://invalid.example onerror=alert()>')
    expect(answer.locator('a, img, [onerror]')).to_have_count(0)
    draft = page.get_by_placeholder('Ask a follow-up…')
    draft.fill('An unfinished follow-up')
    badge.hover()
    expect(page.get_by_role('tooltip').filter(has_text='Final measurement')).to_be_visible()
    badge.click()
    expect(page.get_by_text('Final measurement 28.4', exact=True)).to_be_visible()
    page.get_by_role('button', name='Next source').click()
    expect(page.get_by_text('Baseline <b>19.2</b>', exact=True)).to_be_visible()
    expect(page.locator('.pdf-reader')).to_have_count(0)
    page.keyboard.press('Escape')
    expect(badge).to_be_focused()
    expect(draft).to_have_value('An unfinished follow-up')
    badge.press('Enter')
    expect(page.get_by_text('Final measurement 28.4', exact=True)).to_be_visible()
    publish('Field notes.pdf', make_pdf(line('Revised value')))
    expect(badge).to_have_count(0, timeout=10000)
    expect(draft).to_have_value('')
    expect(page.get_by_text('Final measurement 28.4', exact=True)).to_have_count(0)
    expect(page.get_by_text('Baseline <b>19.2</b>', exact=True)).to_have_count(0)
    expect(page.get_by_text('Revised value')).to_have_count(0)


def test_aborted_range_preserves_the_passage_and_draft(page, reports_server):
    pytest.importorskip('panel_pdf')
    serve, _, _, _ = reports_server
    badge = serve(page)
    draft = page.get_by_placeholder('Ask a follow-up…')
    draft.fill('An unfinished follow-up')
    page.route('**/content', lambda route: route.abort())
    badge.click()
    notice = page.get_by_text("Couldn't display the PDF.", exact=True)
    passage = page.get_by_text('Final measurement 28.4', exact=True)
    expect(notice).to_be_visible(timeout=15000)
    expect(passage).to_be_visible()
    expect(badge).to_be_visible()
    expect(draft).to_have_value('An unfinished follow-up')
    page.get_by_role('button', name='Open in Data').click()
    expect(page.get_by_role('button', name='Back to documents')).to_be_visible()
    expect(notice).to_be_visible(timeout=15000)
    expect(passage).to_be_visible()
    page.get_by_role('button', name='Previous page').click()
    expect(page.get_by_text('Page 7 of 8', exact=False)).to_be_visible()


def test_failed_chip_retries_the_page_on_click(page, reports_server):
    pytest.importorskip('panel_pdf')
    serve, _, _, _ = reports_server
    badge = serve(page)
    pill = page.get_by_role('button', name='Open source 1: Field notes.pdf · p. 8')
    page.route('**/content', lambda route: route.abort())
    badge.click()
    expect(page.get_by_text("Couldn't display the PDF.", exact=True)).to_be_visible(timeout=15000)
    expect(badge).to_have_class(re.compile(r'\bfailed\b'))
    expect(pill).to_have_class(re.compile(r'\bfailed\b'))
    badge.hover()
    expect(page.get_by_role('tooltip')).to_contain_text("Couldn't load the page. Click to try again.")
    page.unroute('**/content')
    badge.click()
    expect(page.get_by_role('button', name='Citation 1')).to_be_visible(timeout=15000)
    expect(page.get_by_text("Couldn't display the PDF.", exact=True)).to_have_count(0)
    expect(badge).not_to_have_class(re.compile(r'\b(failed|pending)\b'))
    expect(pill).not_to_have_class(re.compile(r'\bfailed\b'))


def test_a_late_failure_cannot_clear_a_different_source(page, reports_server):
    pytest.importorskip('panel_pdf')
    serve, _, _, _ = reports_server
    badge = serve(page)
    pending = []
    page.route('**/content', pending.append, times=1)
    with page.expect_request('**/content'):
        badge.click()
    page.get_by_role('button', name='Next source').click()
    highlight = page.get_by_role('button', name='Citation 2')
    expect(highlight).to_be_visible(timeout=15000)
    pending[0].fulfill(status=403)
    page.get_by_role('button', name='Close inspector').click()
    expect(badge).to_be_focused()
    expect(highlight).to_have_count(0)
    expect(page.get_by_text('Source unavailable.', exact=False)).to_have_count(0)


def test_chips_sit_in_the_sentence_and_mark_the_open_source(page, reports_server):
    pytest.importorskip('panel_pdf')
    serve, _, _, _ = reports_server
    first = serve(page)
    second = page.get_by_role('button', name='Inspect source 2')
    pill = page.get_by_role('button', name='Open source 1: Field notes.pdf · p. 8')
    sentence = page.locator('p').filter(has_text='The final measurement was 28.4')
    chip, line = first.bounding_box(), sentence.bounding_box()
    assert line['y'] <= chip['y'] + chip['height'] / 2 <= line['y'] + line['height']
    assert chip['height'] <= 22
    expect(pill).to_be_visible()
    first.click()
    expect(page.get_by_role('button', name='Citation 1')).to_be_visible(timeout=15000)
    expect(first).to_have_attribute('aria-current', 'true')
    expect(pill).to_have_attribute('aria-current', 'true')
    page.get_by_role('button', name='Next source').click()
    expect(second).to_have_attribute('aria-current', 'true')
    expect(first).not_to_have_attribute('aria-current', 'true')
    expect(pill).not_to_have_attribute('aria-current', 'true')
    page.get_by_role('button', name='Close inspector').click()
    expect(second).not_to_have_attribute('aria-current', 'true')


@pytest.mark.browser_context_args(has_touch=True)
def test_touch_and_denied_range_remove_the_open_preview(page, reports_server):
    pytest.importorskip('panel_pdf')
    serve, _, _, _ = reports_server
    page.set_viewport_size({'width': 390, 'height': 844})
    badge = serve(page)
    badge.tap()
    expect(page.get_by_role('button', name='Citation 1')).to_be_visible(timeout=15000)
    page.get_by_role('button', name='Close inspector').tap()
    expect(badge).to_be_visible()
    page.route('**/content', lambda route: route.fulfill(status=403))
    badge.tap()
    expect(page.get_by_text('Source unavailable.', exact=False)).to_be_visible(timeout=15000)
    expect(page.get_by_role('tooltip').filter(has_text='Final measurement')).to_have_count(0)
    expect(page.locator('.pdf-reader')).to_have_count(0)
    expect(page.get_by_text('Final measurement 28.4', exact=True)).to_have_count(0)
    _shot(page, 'unavailable')


def _orders_table_pdf():
    headers = ('Order', 'Status', 'Date', 'Amount')
    rows = (
        ('A101', 'Paid', '2025-01-02', '28.40'),
        ('A102', 'Cancelled', '2025-01-03', '90.00'),
        ('A103', 'Paid', '2025-01-04', '14.10'),
    )
    content = at(45, 700, 'Abstract 28.40') + at(45, 670, 'Table 1: Orders')
    lines = (headers, *rows)
    bottom = 650 - len(lines) * 30
    for i, row in enumerate(lines):
        for j, text in enumerate(row):
            content += at(45 + j * 120, 630 - i * 30, text, 10)
    for j in range(5):
        x = 40 + j * 120
        content += f'{x} {bottom} m {x} 650 l S\n'.encode()
    for y in range(bottom, 651, 30):
        content += f'40 {y} m 520 {y} l S\n'.encode()
    return make_pdf(content, at(45, 700, 'Page 2 appendix'))


def _extract_orders_table(stream, version):
    data = stream.read()
    boxes = [
        [40 + j * 120, 792 - (650 - i * 30), 160 + j * 120, 792 - (620 - i * 30)]
        for i in range(4) for j in range(4)
    ]
    number = 1
    while True:
        page = _decode(json.dumps(_extract(data, number)).encode(), version.document_id, version.version,
                       version.extraction_id, number)
        yield annotate(page, {'method': 'ruled', 'grids': [boxes]}) if number == 1 else page
        if number == page.page_count:
            break
        number += 1


_ACTION_METRICS = """buttons => buttons.map(button => {
  const rect = button.getBoundingClientRect()
  const span = button.querySelector('.material-icons')
  const icon = getComputedStyle(span || button)
  return {
    x: rect.x, y: rect.y, width: rect.width, height: rect.height, disabled: button.disabled,
    material: !!span, size: icon.fontSize, family: icon.fontFamily, color: icon.color,
    after: getComputedStyle(button, '::after').content, text: button.textContent.trim(),
  }
})"""


def _assert_header_actions(header, actions, meta, *, size=28, gap=4, native_close=False):
    """The header's icon buttons share one target size and gap, centred on the meta line.

    Lumen's own buttons also share one icon size and colour. With
    *native_close* the last button is FlowDash's own inspector close
    button, which keeps its own icon and target.
    """
    handles = [action.element_handle() for action in actions]
    metrics = header.page.evaluate(_ACTION_METRICS, handles)
    meta_box = meta.bounding_box()
    centre = meta_box['y'] + meta_box['height'] / 2
    own = metrics[:-1] if native_close else metrics
    for item in metrics:
        assert (item['width'], item['height']) == (size, size), metrics
        assert abs(item['y'] + item['height'] / 2 - centre) <= 1, (metrics, meta_box)
    for item in own:
        assert item['material'] and 'Material Icons' in item['family'], metrics
        assert item['size'] == '18px', metrics
        assert item['disabled'] or item['color'] == own[-1]['color'], metrics
    if native_close:
        close = metrics[-1]
        assert not close['material'], metrics
        assert close['after'] in ('none', 'normal'), metrics
    gaps = [b['x'] - (a['x'] + a['width']) for a, b in itertools.pairwise(metrics)]
    assert all(abs(g - gap) <= 1 for g in gaps), gaps


def _orders_server(tmp_path, monkeypatch, *, multi_source=False):
    monkeypatch.chdir(tmp_path)
    secret = os.urandom(24).hex()
    monkeypatch.setenv('PANEL_COOKIE_SECRET', secret)
    monkeypatch.setenv('PANEL_OAUTH_EXPIRY', '1')
    monkeypatch.setattr(pn.config, 'authorize_callback', None)
    monkeypatch.setattr(pn.config, 'oauth_provider', 'github')
    monkeypatch.setattr(pn.state, 'encryption', None)
    monkeypatch.setattr(pn.state, '_on_session_created_internal', [])
    monkeypatch.setattr(pn.state, '_on_session_destroyed', [])
    path = tmp_path / 'flowdash.yaml'
    path.write_text(yaml.safe_dump({
        'general': {'admins': ['auth:alice']},
        'documents': {
            'project_id': 'orders', 'storage': str(tmp_path / 'private'), 'image': 'a' * 64,
            'access': {'allow_users': ['alice', 'bob']}, 'assistant_models': ['local:orders'],
        },
    }))

    async def stream(messages, info):
        parts = [p for message in messages for p in message.parts if isinstance(p, ToolReturnPart)]
        if multi_source:
            if len(parts) == 0:
                yield {0: DeltaToolCall(name='read_passage', json_args=json.dumps({
                    'document_id': notes.document_id, 'page': 8,
                }))}
                return
            if len(parts) == 1:
                yield {0: DeltaToolCall(name='read_passage', json_args=json.dumps({
                    'document_id': orders.document_id, 'page': 1,
                }))}
                return
            cell_marker = next(
                p['marker'] for p in parts[1].content['passages'] if p['start'] == cell_start
            )
            yield 'Field reading was 28.4 ' + parts[0].content['passages'][-1]['marker'] + '\n'
            yield 'Order amount was 28.40 ' + cell_marker
            return
        if len(parts) == 0:
            yield {0: DeltaToolCall(name='read_passage', json_args=json.dumps({
                'document_id': orders.document_id, 'page': 1,
            }))}
            return
        cell_marker = next(
            p['marker'] for p in parts[0].content['passages'] if p['start'] == cell_start
        )
        yield 'Order amount is 28.40 ' + cell_marker

    model = FunctionModel(stream_function=stream)
    monkeypatch.setattr('lumen.agent.local.resolve_model', lambda key: model)
    routes, project = build_project_routes(
        project=path, project_dir=tmp_path, agent_model='local:orders', db_path=tmp_path / 'chat.db', url_prefix=_PREFIX,
    )
    service = project.context[DOCUMENT_SERVICE]
    owner = service.session(app())
    key = owner.create_collection()
    owner.set_policy(key, Policy(assistant=True, readers=frozenset({'bob'})))
    idx = PassageIndex(owner._store)
    orders = idx.publish(
        owner._store.prepare(key, 'orders'), BytesIO(_orders_table_pdf()), title='Orders report.pdf',
        parser_profile=service._config.launcher.profile, extract=_extract_orders_table,
    )
    page1 = idx.read(orders.document_id, 1)
    cell_start = next(a for a, _, _, cell in page1.cell_ranges() if cell.row == 1 and cell.column == 3)
    candidate_id = page1.tables[0].candidate_id
    notes = None
    if multi_source:
        notes = idx.publish(
            owner._store.prepare(key, 'notes'), BytesIO(make_pdf(
                line('Initial 28.4'), *([b''] * 6),
                line('Estimate 28.4') + b' BT /F 12 Tf 210 430 Td (Final measurement 28.4) Tj ET',
            )),
            title='Field notes.pdf', parser_profile=service._config.launcher.profile, extract=_pages,
        )
    cookies = [
        {'name': name, 'value': value, 'domain': '127.0.0.1', 'path': '/'}
        for cookie in _login('bob', secret).split('; ') for name, value in [cookie.split('=', 1)]
    ]
    return routes, service, key, orders, candidate_id, cookies


def test_compact_inspector_hides_ids_fills_height_and_works_narrow_and_dark(page, tmp_path, monkeypatch):
    pytest.importorskip('panel_pdf')
    routes, service, key, orders, candidate_id, cookies = _orders_server(tmp_path, monkeypatch)
    try:
        page.set_viewport_size({'width': 1440, 'height': 900})
        page.context.add_cookies(cookies)
        serve_component(page, routes, subpaths=True, prefix=_PREFIX, suffix=_PREFIX + '/',
                        oauth_provider='github', extra_patterns=document_patterns(service))
        page.locator('.flowdash-home-chips').get_by_text('Orders report.pdf', exact=False).click(timeout=15000)
        composer = page.locator('.flowdash-home-ask textarea').first
        composer.fill('What does row A101 say?')
        composer.press('Enter')
        page.get_by_role('button', name='Allow this question').click(timeout=FIRST_QUESTION_TIMEOUT)
        badge = page.get_by_role('button', name='Inspect source 1')
        expect(badge).to_be_visible(timeout=15000)

        # Popover hides collection hash and internal table-cell IDs too.
        badge.focus()
        popover = page.get_by_role('tooltip').filter(has_text='28.40')
        expect(popover).to_contain_text('Orders report.pdf · p. 1 · table cell, row 2, column 4')
        popover_text = popover.inner_text()
        for forbidden in ('Collection', key[:8], candidate_id[:8], 'r2:c4', orders.document_id[:8]):
            assert forbidden not in popover_text
        badge.click()

        reader = page.locator('.pdf-reader')
        expect(reader.get_by_role('button', name='Citation 1')).to_be_in_viewport(timeout=15000)

        # Single source: no Previous/Next buttons; Open in Data is an icon button with tooltip/name.
        expect(page.get_by_role('button', name='Previous source')).to_have_count(0)
        expect(page.get_by_role('button', name='Next source')).to_have_count(0)
        open_data = page.get_by_role('button', name='Open in Data')
        expect(open_data).to_be_visible()

        # Compact meta line: human-readable table cell, no hashes or internal IDs; full details in tooltip.
        meta = page.locator('.lumen-citation-meta-line').first
        expect(meta).to_have_text('Orders report.pdf · p. 1 · table cell, row 2, column 4')
        inspector = page.locator('dialog[aria-label="Orders report.pdf · p. 1 · table cell, row 2, column 4"]')
        inspector_text = inspector.inner_text()
        assert 'Source 1 of 1' not in inspector_text and '1 of 1' not in inspector_text
        expect(page.locator('.lumen-citation-position')).to_have_count(0)

        # One header row: meta, Open in Data and the inspector's close button share a line.
        close = inspector.get_by_role('button', name='Close inspector')
        meta_box, data_box, close_box = meta.bounding_box(), open_data.bounding_box(), close.bounding_box()
        assert meta_box and data_box and close_box
        assert data_box['x'] + data_box['width'] <= close_box['x'] + 1
        header = inspector.locator('.lumen-citation-header')
        _assert_header_actions(header, [open_data, close], meta, size=44, gap=0, native_close=True)
        header_box = header.bounding_box()
        assert header_box and header_box['y'] + header_box['height'] <= reader.bounding_box()['y'] + 1
        assert header_box['y'] - inspector.bounding_box()['y'] <= 16
        for forbidden in ('Collection', key[:8], candidate_id[:8], 'r2:c4', orders.document_id[:8]):
            assert forbidden not in inspector_text

        # Separate quote line is dropped while the PDF viewer shows the highlight.
        expect(inspector.locator('pre').filter(has_text='28.40')).to_have_count(0)

        # PDF viewer fills remaining height with no empty band below and no outer inspector scrollbar.
        body_el = inspector.locator('.body')
        pdf_box = reader.bounding_box()
        body_box = body_el.bounding_box()
        outer_scroll = body_el.evaluate('el => el.scrollHeight - el.clientHeight')
        assert pdf_box and body_box
        assert pdf_box['height'] > 550
        assert body_box['y'] + body_box['height'] - (pdf_box['y'] + pdf_box['height']) <= 24
        assert outer_scroll <= 2
        _shot(page, 'lci-explore-light')

        # Hovering the meta line shows full collection and cell IDs in the MUI tooltip.
        meta.hover()
        meta_tip = page.get_by_role('tooltip').filter(has_text='Orders report.pdf')
        expect(meta_tip).to_be_visible(timeout=5000)
        expect(meta_tip).to_contain_text(key)
        expect(meta_tip).to_contain_text(f'{candidate_id}:r2:c4')
        page.mouse.move(0, 0)
        expect(meta_tip).to_be_hidden(timeout=5000)

        # Dark theme renders cleanly.
        page.get_by_role('button', name='Toggle theme').click()
        page.mouse.move(0, 0)
        expect(page.locator('.mui-dark').first).to_be_visible(timeout=10000)
        expect(meta).to_be_visible()
        expect(reader.get_by_role('button', name='Citation 1')).to_be_visible()
        _assert_header_actions(header, [open_data, close], meta, size=44, gap=0, native_close=True)
        _shot(page, 'lci-explore-dark')
        page.get_by_role('button', name='Toggle theme').click()
        page.mouse.move(0, 0)
        expect(page.locator('.mui-light').first).to_be_visible(timeout=10000)
        expect(page.locator('.mui-dark')).to_have_count(0)

        # Narrow desktop window (the inspector overlays the chat, about 460px wide):
        # single-line meta, icons inside bounds, no outer scroll.
        page.set_viewport_size({'width': 1000, 'height': 800})
        page.wait_for_function(
            'el => el.getBoundingClientRect().width <= 470',
            arg=inspector.element_handle(),
        )
        dlg_box = inspector.bounding_box()
        meta_box = meta.bounding_box()
        btn_box = open_data.bounding_box()
        narrow_scroll = body_el.evaluate('el => el.scrollHeight - el.clientHeight')
        assert dlg_box and meta_box and btn_box
        assert 300 <= dlg_box['width'] <= 470
        assert meta_box['height'] <= 30
        assert btn_box['x'] + btn_box['width'] <= dlg_box['x'] + dlg_box['width'] + 1
        close_box = close.bounding_box()
        assert close_box and btn_box['x'] + btn_box['width'] <= close_box['x'] + 1
        assert narrow_scroll <= 2
        _shot(page, 'lci-explore-narrow')
    finally:
        pn.state.kill_all_servers()


@pytest.mark.parametrize('close_first', [False, True], ids=['replace', 'close-then-open'])
def test_other_inspector_content_keeps_its_title(page, tmp_path, monkeypatch, close_first):
    from panel.io.state import set_curdoc
    from panel_flowdash.explore import ExploreFeed

    feeds = []
    configure = ExploreFeed.configure_chat

    def record(self, *args, **kwargs):
        feeds.append((self, pn.state.curdoc))
        return configure(self, *args, **kwargs)

    monkeypatch.setattr(ExploreFeed, 'configure_chat', record)
    routes, service, _, _, _, cookies = _orders_server(tmp_path, monkeypatch)
    try:
        page.set_viewport_size({'width': 1440, 'height': 900})
        page.context.add_cookies(cookies)
        serve_component(page, routes, subpaths=True, prefix=_PREFIX, suffix=_PREFIX + '/',
                        oauth_provider='github', extra_patterns=document_patterns(service))
        page.locator('.flowdash-home-chips').get_by_text('Orders report.pdf', exact=False).click(timeout=15000)
        composer = page.locator('.flowdash-home-ask textarea').first
        composer.fill('What does row A101 say?')
        composer.press('Enter')
        page.get_by_role('button', name='Allow this question').click(timeout=FIRST_QUESTION_TIMEOUT)
        page.get_by_role('button', name='Inspect source 1').click(timeout=15000)
        expect(page.locator('.lumen-citation-meta-line')).to_be_visible(timeout=15000)
        if close_first:
            page.get_by_role('button', name='Close inspector').click()
            expect(page.locator('.lumen-citation-meta-line')).to_have_count(0)
        feed, doc = feeds[-1]

        def show():
            with set_curdoc(doc):
                feed.open_inspector(pn.ui.Typography('Unrelated content'), title='Details for this answer')

        doc.add_next_tick_callback(show)
        heading = page.get_by_role('heading', name='Details for this answer')
        expect(heading).to_be_visible(timeout=10000)
        expect(page.get_by_text('Unrelated content')).to_be_visible()
        box = heading.bounding_box()
        assert box and box['width'] > 40 and box['height'] > 10
    finally:
        pn.state.kill_all_servers()


def test_dashboard_drawer_dialog_compact_pdf_inspector(page, tmp_path, monkeypatch):
    pytest.importorskip('panel_pdf')
    from panel_flowdash import AssetStore

    routes, service, key, orders, candidate_id, cookies = _orders_server(tmp_path, monkeypatch, multi_source=True)
    store = AssetStore(str(tmp_path / 'chat.db'))
    try:
        asset = store.create_asset('bob', 'Orders dashboard')
    finally:
        store.close()
    try:
        page.set_viewport_size({'width': 1440, 'height': 900})
        page.context.add_cookies(cookies)
        serve_component(page, routes, subpaths=True, prefix=_PREFIX, suffix=f'{_PREFIX}/asset/{asset.asset_id}',
                        oauth_provider='github', extra_patterns=document_patterns(service))
        edit = page.locator('header.MuiAppBar-root').get_by_role('button', name='Edit', exact=True).filter(visible=True)
        done = page.get_by_role('button', name='Done', exact=True).filter(visible=True)
        expect(edit.or_(done).first).to_be_visible(timeout=20000)
        if edit.count():
            edit.click()
        ask = page.get_by_role('button', name='Ask about this dashboard').filter(visible=True)
        if ask.get_attribute('aria-pressed') != 'true':
            ask.click()
        picker = page.get_by_role('combobox', name='Documents for this chat')
        expect(picker).to_be_visible(timeout=15000)
        picker.click()
        page.get_by_role('option', name=re.compile(r'Collection .*2 PDFs')).click(timeout=5000)
        page.keyboard.press('Escape')
        composer = page.get_by_placeholder(re.compile('^Ask the agent')).filter(visible=True)
        composer.fill('Compare field reading and order A101.')
        composer.press('Enter')
        page.get_by_role('button', name='Allow this question').click(timeout=FIRST_QUESTION_TIMEOUT)
        answer = page.locator('.fd-private-answer:visible')
        answer.get_by_role('button', name='Inspect source 1').click(timeout=15000)

        dialog = page.get_by_role('dialog', name='Field notes.pdf · p. 8')
        expect(dialog).to_be_visible(timeout=15000)
        chip = answer.get_by_role('button', name='Inspect source 1')
        expect(chip).to_have_attribute('aria-current', 'true')
        expect(answer.get_by_role('button', name=re.compile('^Open source 1: '))).to_have_attribute('aria-current', 'true')
        reader = dialog.locator('.pdf-reader')
        expect(reader.get_by_role('button', name='Citation 1')).to_be_in_viewport(timeout=15000)

        # One header row: meta, "1 of 2", prev/next, Open in Data and Close.
        prev_btn = dialog.get_by_role('button', name='Previous source')
        next_btn = dialog.get_by_role('button', name='Next source')
        data_btn = dialog.get_by_role('button', name='Open in Data')
        close_btn = dialog.get_by_role('button', name='Close')
        expect(prev_btn).to_be_disabled()
        expect(next_btn).to_be_enabled()
        expect(data_btn).to_be_visible()
        expect(close_btn).to_be_visible()
        header_box = dialog.locator('.lumen-citation-header').bounding_box()
        close_box = close_btn.bounding_box()
        assert header_box and close_box and header_box['height'] <= 44
        assert (header_box['x'] + header_box['width']) - (close_box['x'] + close_box['width']) <= 8
        expect(dialog.locator('.lumen-citation-position')).to_have_text('1 of 2')
        expect(dialog.get_by_text('Source 1 of 2')).to_have_count(0)

        meta = dialog.locator('.lumen-citation-meta-line').first
        expect(meta).to_have_text('Field notes.pdf · p. 8')
        dialog_header = dialog.locator('.lumen-citation-header')
        _assert_header_actions(dialog_header, [prev_btn, next_btn, data_btn, close_btn], meta)
        meta_box = meta.bounding_box()
        assert meta_box and meta_box['y'] >= header_box['y'] and (
            meta_box['y'] + meta_box['height'] <= header_box['y'] + header_box['height'] + 1)
        expect(dialog.locator('pre').filter(has_text='Final measurement')).to_have_count(0)

        # PDF viewer fills the dialog height with no outer scroll bar.
        pdf_box = reader.bounding_box()
        assert pdf_box and pdf_box['height'] > 450
        outer_scroll = dialog.locator('.MuiDialogContent-root').evaluate('el => el.scrollHeight - el.clientHeight')
        assert outer_scroll <= 2
        _shot(page, 'lci-dialog-light')

        # Switch to source 2 (table cell) and check no hashes/IDs leak into visible text.
        next_btn.click()
        dialog2 = page.get_by_role('dialog', name='Orders report.pdf · p. 1 · table cell, row 2, column 4')
        expect(dialog2).to_be_visible(timeout=15000)
        reader2 = dialog2.locator('.pdf-reader')
        expect(reader2.get_by_role('button', name='Citation 2')).to_be_in_viewport(timeout=15000)
        expect(dialog2.locator('.lumen-citation-position')).to_have_text('2 of 2')
        meta2 = dialog2.locator('.lumen-citation-meta-line').first
        expect(meta2).to_have_text('Orders report.pdf · p. 1 · table cell, row 2, column 4')
        dialog_text = dialog2.inner_text()
        for forbidden in ('Collection', key[:8], candidate_id[:8], 'r2:c4', orders.document_id[:8]):
            assert forbidden not in dialog_text
        _shot(page, 'lci-dialog-source2-light')
        meta2.hover()
        expect(page.get_by_role('tooltip').filter(has_text=f'{candidate_id}:r2:c4')).to_be_visible(timeout=5000)
        page.mouse.move(0, 0)

        # The modal dialog blocks the header's theme toggle, so reopen it in dark mode.
        dialog2.get_by_role('button', name='Close').click()
        expect(dialog2).to_be_hidden()
        expect(answer.get_by_role('button', name='Inspect source 2')).not_to_have_attribute('aria-current', 'true')
        page.get_by_role('button', name='Toggle theme').click()
        page.mouse.move(0, 0)
        expect(page.locator('.mui-dark').first).to_be_visible(timeout=10000)
        answer.get_by_role('button', name='Inspect source 1').click(timeout=15000)
        expect(dialog).to_be_visible(timeout=15000)
        expect(reader.get_by_role('button', name='Citation 1')).to_be_in_viewport(timeout=15000)
        _assert_header_actions(dialog_header, [prev_btn, next_btn, data_btn, close_btn], meta)
        _shot(page, 'lci-dialog-dark')

        close_btn.click()
        expect(dialog).to_be_hidden()
    finally:
        pn.state.kill_all_servers()
