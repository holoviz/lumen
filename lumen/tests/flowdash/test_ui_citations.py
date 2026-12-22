"""A signed-in private turn and the PDF requests made by its browser."""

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

from playwright.sync_api import expect
from pydantic_ai.messages import ToolReturnPart
from pydantic_ai.models.function import DeltaToolCall, FunctionModel

from lumen.documents.chunking import Section
from lumen.documents.extractors.pdf import _extract
from lumen.documents.index import PassageIndex
from lumen.documents.policy import Policy
from lumen.documents.worker import _decode
from lumen.flowdash.app import build_project_routes
from lumen.flowdash.documents_routes import document_patterns
from lumen.flowdash.project import DOCUMENT_SERVICE
from lumen.tests.documents.pdfs import line, make_pdf
from lumen.tests.flowdash._documents import _login, app
from lumen.tests.flowdash._ui import serve_component, stop_test_servers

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
        page.get_by_role('button', name='Allow this question').click(timeout=15000)
        badge = page.get_by_role('button', name='Inspect source 1')
        expect(badge).to_be_visible(timeout=15000)
        return badge

    try:
        yield serve, owner, key, publish
    finally:
        stop_test_servers()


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
    expect(tip).to_contain_text('Field notes.pdf')
    expect(tip).to_contain_text('Collection ' + key[:8])
    expect(tip).to_contain_text('Page 8 · PDF text')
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
