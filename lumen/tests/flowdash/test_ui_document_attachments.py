"""One signed-in Explore chat, with a local parser and scripted model."""

import asyncio
import base64
import json
import os
import re

from io import BytesIO
from threading import Event
from unittest.mock import AsyncMock

import panel as pn
import panel_flowdash
import pytest
import yaml

pytest.importorskip('pytest_playwright')
pytest.importorskip('panel_flowdash.agent.chat_policy')

from panel.tests.util import serve_component, wait_until
from playwright.sync_api import expect
from pydantic_ai.messages import ToolReturnPart
from pydantic_ai.models.function import DeltaToolCall, FunctionModel

from lumen.documents.extractors.pdf import _extract
from lumen.documents.index import PassageIndex
from lumen.documents.isolation import PodmanLauncher
from lumen.documents.policy import Policy
from lumen.documents.worker import _decode
from lumen.flowdash.app import build_project_routes
from lumen.flowdash.documents import ProjectDocuments
from lumen.flowdash.documents_routes import document_patterns
from lumen.flowdash.project import DOCUMENT_SERVICE
from lumen.tests.documents.test_pdf import line, make_pdf
from lumen.tests.flowdash._documents import FIRST_QUESTION_TIMEOUT
from lumen.tests.flowdash.test_document_routes import _login
from lumen.tests.flowdash.test_documents import app
from lumen.tests.flowdash.test_ui_citations import _pages, _shot

pytestmark = [
    pytest.mark.skipif(os.name != 'posix', reason='Local document storage requires POSIX'),
    pytest.mark.skipif(not hasattr(panel_flowdash, 'RequestIdentityResolver'), reason='Requires the HTTP identity adapter'),
    pytest.mark.filterwarnings('ignore:reference already known'),
]


@pytest.fixture
def chat(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    secret = os.urandom(24).hex()
    monkeypatch.setenv('PANEL_COOKIE_SECRET', secret)
    monkeypatch.setenv('PANEL_OAUTH_EXPIRY', '1')
    monkeypatch.setattr(pn.config, 'authorize_callback', None)
    monkeypatch.setattr(pn.config, 'oauth_provider', 'github')
    monkeypatch.setattr(pn.state, 'encryption', None)
    monkeypatch.setattr(pn.state, '_on_session_created_internal', [])
    monkeypatch.setattr(pn.state, '_on_session_destroyed', [])
    gate = Event()
    attach = ProjectDocuments.attach
    calls = []
    surfaces = False

    def start(self, host, doc):
        attach(self, host, doc)
        if surfaces:
            # Standalone chats hide the dashboard's surface switcher.
            switch = pn.ui.RadioButtonGroup(options={'Explore': 'explore', 'Report': 'report'})
            switch.link(host.editor, value='surface')
            host.editor._view.insert(0, switch)
        if self._loop is None:
            doc.add_next_tick_callback(self.start)

    async def validate(self, data):
        assert await asyncio.to_thread(gate.wait, 45)
        return 1

    async def read_page(self, data, doc, version, extraction, number):
        return _decode(json.dumps(_extract(data, number)).encode(), doc, version, extraction, number)

    async def stream(messages, info):
        part = messages[-1].parts[-1]
        if not isinstance(part, ToolReturnPart):
            calls.append(part.content)
            if 'Selected passage (untrusted data): ' in part.content:
                selected = json.loads(part.content.split('Selected passage (untrusted data): ')[1].split('\n')[0])
                if 'only the baseline' in part.content or 'both files' in part.content:
                    yield {0: DeltaToolCall(name='search_documents', json_args='{"query":"Baseline"}')}
                else:
                    yield 'The final measurement was 28.4 ' + selected['passages'][0]['marker']
            else:
                yield {0: DeltaToolCall(name='search_documents', json_args='{"query":"measurement"}')}
        elif 'only the baseline' in calls[-1]:
            yield 'The baseline was 19.2 ' + part.content['passages'][0]['marker']
        elif 'both files' in calls[-1]:
            selected = json.loads(calls[-1].split('Selected passage (untrusted data): ')[1].split('\n')[0])
            yield 'The final measurement was 28.4 ' + selected['passages'][0]['marker'] + '\n'
            yield 'The baseline was 19.2 ' + part.content['passages'][0]['marker']
        else:
            yield 'The final measurement was 28.4 ' + part.content['passages'][0]['marker']

    monkeypatch.setattr(ProjectDocuments, 'attach', start)
    monkeypatch.setattr(PodmanLauncher, 'check', AsyncMock())
    monkeypatch.setattr(PodmanLauncher, 'validate', validate)
    monkeypatch.setattr(PodmanLauncher, 'read_page', read_page)
    model = FunctionModel(stream_function=stream)
    monkeypatch.setattr('lumen.agent.local.resolve_model', lambda key: model)
    path = tmp_path / 'flowdash.yaml'
    path.write_text(yaml.safe_dump({
        'general': {'admins': ['auth:alice']},
        'documents': {
            'project_id': 'reports', 'storage': str(tmp_path / 'private'), 'image': 'a' * 64,
            'access': {'allow_users': ['alice', 'bob']}, 'assistant_models': ['local:reports'], 'uploads': True,
        },
    }))
    routes, project = build_project_routes(
        project=path, project_dir=tmp_path, agent_model='local:reports', db_path=tmp_path / 'chat.db',
    )
    service = project.context[DOCUMENT_SERVICE]
    owner = service.session(app())
    key = owner.create_collection()
    owner.set_policy(key, Policy(assistant=True, readers=frozenset({'bob'})))
    data = make_pdf(line('Estimate 28.4') + b' BT /F 12 Tf 210 430 Td (Final measurement 28.4) Tj ET')
    PassageIndex(owner._store).publish(
        owner._store.prepare(key, 'report'), BytesIO(data), title='Field notes.pdf',
        parser_profile=service._config.launcher.profile, extract=_pages,
    )

    def serve(page, user='alice', *, collection=False, switcher=False):
        nonlocal surfaces
        surfaces = switcher
        page.set_viewport_size({'width': 1440, 'height': 940})
        page.context.add_cookies([
            {'name': name, 'value': value, 'domain': '127.0.0.1', 'path': '/'}
            for cookie in _login(user, secret).split('; ') for name, value in [cookie.split('=', 1)]
        ])
        serve_component(page, routes, subpaths=True, oauth_provider='github', extra_patterns=document_patterns(service))
        pick = f'Collection {key[:8]} · 2 PDFs' if collection else 'Field notes.pdf'
        page.locator('.flowdash-home-chips').get_by_text(pick).click(timeout=15000)
        composer = page.locator('.flowdash-home-ask textarea').first
        composer.fill('What was the final measurement?')
        composer.press('Enter')
        page.get_by_role('button', name='Allow this question').click(timeout=FIRST_QUESTION_TIMEOUT)
        expect(page.get_by_role('button', name='Inspect source 1')).to_be_visible(timeout=15000)
        return page.get_by_placeholder('Ask a follow-up…')

    try:
        yield serve, owner, key, gate, calls
    finally:
        gate.set()
        if service._loop and service._loop.is_running():
            asyncio.run_coroutine_threadsafe(service.close(), service._loop).result(10)
        pn.state.kill_all_servers()


def _open(page, label='Attach PDF'):
    page.get_by_role('button', name=label, exact=True).press('Enter')
    dialog = page.get_by_role('dialog').filter(has_text='Attach a PDF to this chat')
    expect(dialog.get_by_text('New private collection', exact=True)).to_be_visible()
    dialog.get_by_role('checkbox').check()
    return dialog.get_by_role('button', name='Drop a PDF here or choose a file')


def _pick(page, data, label='Attach PDF', filename='Baseline.pdf'):
    drop = _open(page, label)
    with page.expect_file_chooser() as picker:
        drop.press('Enter')
    picker.value.set_files({'name': filename, 'mimeType': 'application/pdf', 'buffer': data})
    expect(page.get_by_role('dialog').filter(has_text='Attach a PDF to this chat')).to_have_count(0)


def _drop(zone, name, mime, data):
    zone.evaluate('''(zone, [name, mime, data]) => {
      const files = new DataTransfer()
      const bytes = Uint8Array.from(atob(data), c => c.charCodeAt(0))
      files.items.add(new File([bytes], name, {type: mime}))
      zone.dispatchEvent(new DragEvent('drop', {dataTransfer: files, bubbles: true}))
    }''', [name, mime, base64.b64encode(data).decode()])


def test_refused_non_pdf_leaves_a_usable_drop_zone(page, chat):
    serve, _, _, gate, _ = chat
    draft = serve(page)
    draft.fill('Compare the two reports.')
    dialog = page.get_by_role('dialog').filter(has_text='Attach a PDF to this chat')
    _drop(_open(page), 'notes.md', 'text/markdown', b'# notes')
    expect(page.get_by_text('Choose a PDF file.')).to_be_visible()
    _drop(dialog.get_by_role('button', name='Drop a PDF here or choose a file'), 'Baseline.pdf',
          'application/pdf', make_pdf(line('Baseline 19.2')))
    expect(page.get_by_text('Baseline.pdf · Queued')).to_be_visible()
    gate.set()


def test_drop_waits_for_publication_and_removal_keeps_the_file(page, chat):
    serve, owner, _, gate, calls = chat
    draft = serve(page)
    draft.fill('Compare the two reports.')
    drop = _open(page)
    drop.evaluate('''(zone, data) => {
      const files = new DataTransfer()
      const bytes = Uint8Array.from(atob(data), c => c.charCodeAt(0))
      files.items.add(new File([bytes], 'Baseline.pdf', {type: 'application/pdf'}))
      zone.dispatchEvent(new DragEvent('drop', {dataTransfer: files, bubbles: true}))
    }''', base64.b64encode(make_pdf(line('Baseline 19.2'))).decode())
    expect(page.get_by_text('Baseline.pdf · Queued')).to_be_visible()
    expect(page.get_by_role('dialog')).to_have_count(0)
    _shot(page, 'DX23-pending')
    gate.set()
    ready = page.get_by_text('Baseline.pdf · Ready')
    expect(ready).to_be_visible(timeout=15000)
    expect(draft).to_have_value('Compare the two reports.')
    _shot(page, 'DX23-ready')
    assert len(calls) == 1
    draft.press('Enter')
    consent = page.locator('.fd-private-answer:visible')
    expect(consent).to_contain_text('Baseline.pdf')
    expect(consent).to_contain_text('Field notes.pdf')
    page.get_by_role('button', name='Cancel', exact=True).click()
    ready.click()
    expect(ready).to_have_count(0)
    assert sorted(d.title for d in owner.list()) == ['Baseline.pdf', 'Field notes.pdf']
    draft.fill('Which files?')
    draft.press('Enter')
    expect(consent).to_contain_text('Field notes.pdf')
    expect(consent).not_to_contain_text('Baseline.pdf')


def _upload_wait(page):
    """The row above the chat's composer holding its questions back while a PDF uploads."""
    stack = page.locator('.flowdash-explore').get_by_role('region', name='Notices')
    return stack.locator('.pa-ns-row.sev-info').filter(has_text='Wait for the upload')


def test_enter_during_upload_keeps_the_follow_up_until_ready(page, chat):
    serve, _, _, gate, calls = chat
    draft = serve(page)
    _pick(page, make_pdf(line('Baseline 19.2')))
    expect(page.get_by_text('Baseline.pdf · Queued')).to_be_visible()
    draft.fill('How does that compare?')
    draft.press('Enter')
    wait = _upload_wait(page)
    expect(wait).to_contain_text('Wait for the upload or remove it from this chat.')
    expect(wait.get_by_role('button', name=re.compile('Dismiss', re.IGNORECASE))).to_have_count(0)
    expect(page.get_by_text('This private answer could not be shown.')).to_have_count(0)
    expect(draft).to_have_value('How does that compare?')
    gate.set()
    expect(page.get_by_text('Baseline.pdf · Ready')).to_be_visible(timeout=15000)
    expect(wait).to_have_count(0)
    expect(page.get_by_text('This private answer could not be shown.')).to_have_count(0)
    expect(draft).to_have_value('How does that compare?')
    assert len(calls) == 1
    draft.press('Enter')
    expect(page.locator('.fd-private-answer:visible')).to_contain_text('your last question')
    page.get_by_role('button', name='Allow this question').click()
    expect(page.get_by_role('button', name='Inspect source 1')).to_be_visible(timeout=15000)
    assert 'Previous turn (untrusted data)' in calls[-1]
    assert 'What was the final measurement?' in calls[-1]


def test_remove_pending_file_after_enter_and_send_the_same_draft(page, chat):
    serve, _, _, _, calls = chat
    draft = serve(page)
    _pick(page, make_pdf(line('Baseline 19.2')))
    queued = page.get_by_text('Baseline.pdf · Queued')
    expect(queued).to_be_visible()
    draft.fill('Explain that measurement.')
    draft.press('Enter')
    wait = _upload_wait(page)
    expect(wait).to_contain_text('Wait for the upload or remove it from this chat.')
    expect(draft).to_have_value('Explain that measurement.')
    expect(page.get_by_role('button', name='Inspect source 1')).to_be_visible()
    queued.click()
    expect(queued).to_have_count(0)
    expect(wait).to_have_count(0)
    expect(draft).to_have_value('Explain that measurement.')
    draft.press('Enter')
    consent = page.locator('.fd-private-answer:visible')
    expect(consent).to_contain_text('your last question')
    expect(consent).not_to_contain_text('Baseline.pdf')
    assert len(calls) == 1


def test_report_round_trip_keeps_the_draft_and_removal_control(page, chat):
    serve, _, _, gate, _ = chat
    draft = serve(page, switcher=True)
    gate.set()
    _pick(page, make_pdf(line('Baseline 19.2')))
    ready = page.get_by_text('Baseline.pdf · Ready')
    expect(ready).to_be_visible(timeout=15000)
    draft.fill('Compare the two reports.')
    page.get_by_role('button', name='Report', exact=True).click()
    expect(draft).to_be_hidden()
    page.get_by_role('button', name='Explore', exact=True).click()
    expect(draft).to_have_value('Compare the two reports.')
    ready.click(timeout=5000)
    expect(ready).to_have_count(0)


@pytest.mark.parametrize('collection', [False, True])
def test_shared_destination_adds_only_the_file_to_the_previous_selection(page, chat, collection):
    serve, owner, key, gate, _ = chat
    PassageIndex(owner._store).publish(
        owner._store.prepare(key, 'other'), BytesIO(make_pdf(line('Confidential'))),
        title='Other.pdf', parser_profile=owner._rights.settings.launcher.profile, extract=_pages,
    )
    draft = serve(page, collection=collection)
    page.get_by_role('button', name='Attach PDF').click()
    dialog = page.get_by_role('dialog').filter(has_text='Attach a PDF to this chat')
    dialog.get_by_role('combobox', name='Destination').click()
    page.get_by_role('option', name=f'Collection {key[:8]}', exact=True).click()
    expect(dialog.get_by_text('Shared with collection readers.', exact=False)).to_be_visible()
    dialog.get_by_role('checkbox', name='Add the uploaded PDF to this chat').check()
    gate.set()
    dialog.locator('input[type=file]').set_input_files({
        'name': 'New.pdf', 'mimeType': 'application/pdf', 'buffer': make_pdf(line('New report')),
    })
    expect(page.get_by_text('New.pdf · Ready')).to_be_visible(timeout=15000)
    draft.fill('Which files?')
    draft.press('Enter')
    consent = page.locator('.fd-private-answer:visible')
    expect(consent).to_contain_text('New.pdf')
    expect(consent).to_contain_text('Field notes.pdf')
    if collection:
        expect(consent).to_contain_text('Other.pdf')
        page.get_by_role('button', name='Cancel', exact=True).click()
        page.get_by_text('New.pdf · Ready').click()
        draft.fill('Which files are left?')
        draft.press('Enter')
        expect(consent).to_contain_text('Other.pdf')
        expect(consent).not_to_contain_text('New.pdf')
    else:
        expect(consent).not_to_contain_text('Other.pdf')


def test_keyboard_cancel_failure_retry_and_leave_during_indexing(page, chat):
    serve, owner, _, gate, calls = chat
    draft = serve(page)
    draft.fill('Unsent private draft')
    expect(_open(page)).to_be_visible()
    page.keyboard.press('Escape')
    expect(page.get_by_role('dialog')).to_have_count(0)
    expect(draft).to_have_value('Unsent private draft')
    _pick(page, b'not a PDF')
    expect(page.get_by_text('Baseline.pdf · Failed')).to_be_visible()
    _pick(page, make_pdf(line('Baseline 19.2')), 'Try again')
    expect(page.get_by_text('Baseline.pdf · Queued')).to_be_visible()
    page.get_by_role('button', name='Home', exact=True).filter(visible=True).click()
    # Ask remembers the last document choice when returning to Home.
    expect(page.locator('.flowdash-home-chips')).to_contain_text('Field notes.pdf')
    composer = page.locator('.flowdash-home-ask textarea').first
    composer.fill('New chat')
    composer.press('Enter')
    page.get_by_role('button', name='Allow this question').click(timeout=FIRST_QUESTION_TIMEOUT)
    expect(page.get_by_role('button', name='Inspect source 1')).to_be_visible(timeout=15000)
    gate.set()
    wait_until(lambda: len(owner.list()) == 2, page, timeout=15000)
    expect(draft).to_have_value('')
    expect(page.get_by_text(re.compile('Baseline.pdf ·'))).to_have_count(0)
    draft.fill('Which files?')
    draft.press('Enter')
    expect(page.get_by_role('button', name='Allow this question')).to_be_visible()
    expect(page.locator('.fd-private-answer:visible')).not_to_contain_text('Baseline.pdf')
    assert len(calls) == 2


def _select_second(page):
    page.get_by_role('button', name='Inspect source 1').click()
    reader = page.locator('.pdf-reader')
    expect(reader.get_by_role('button', name='Citation 1')).to_be_in_viewport(timeout=15000)
    reader.get_by_role('button', name='Zoom in').click()
    expect(reader.get_by_text('125%', exact=True)).to_be_visible()
    final = reader.get_by_text('Final measurement 28.4', exact=True)
    final.evaluate('''span => {
      const text = span.firstChild
      const selection = span.getRootNode().getSelection()
      selection.setBaseAndExtent(text, text.length - 4, text, text.length)
      span.dispatchEvent(new KeyboardEvent('keyup', {key: 'ArrowRight', shiftKey: true, bubbles: true}))
    }''')
    expect(page.get_by_text('Page 1 · “28.4”', exact=True)).to_be_visible()
    _shot(page, 'DX23-selection')
    page.get_by_role('button', name='Ask about selection').click()
    expect(page.get_by_text('p. 1 · 28.4', exact=True)).to_be_visible()


def test_selection_uses_the_second_quote_without_pasting_or_submitting(page, chat):
    pytest.importorskip('panel_pdf')
    serve, _, _, _, calls = chat
    draft = serve(page, user='bob')
    expect(page.get_by_role('button', name='Attach PDF')).to_have_count(0)
    draft.fill('Compare this to the estimate.')
    _select_second(page)
    expect(draft).to_have_value('Compare this to the estimate.')
    assert len(calls) == 1
    draft.press('Enter')
    expect(page.get_by_text('This includes your selected passage.', exact=False)).to_be_visible()
    assert len(calls) == 1
    page.get_by_role('button', name='Allow this question').click()
    back = page.get_by_role('button', name='Return to selected passage')
    expect(back).to_be_visible(timeout=15000)
    selected = json.loads(calls[-1].split('Selected passage (untrusted data): ')[1].split('\n')[0])
    assert 'Previous turn (untrusted data)' in calls[-1]
    assert calls[-1].endswith('\nCurrent question: Compare this to the estimate.')
    passage, = selected['passages']
    assert passage['quote'] == '28.4'
    assert passage['start'] == len('Estimate 28.4\r\nFinal measurement ')
    back.click()
    expect(page.locator('.pdf-reader').get_by_role('button', name='Citation 1')).to_be_in_viewport(timeout=15000)
    expect(page.locator('.pdf-reader').get_by_text('125%', exact=True)).to_be_visible()
    _shot(page, 'DX23-evidence')


def test_compare_the_selection_with_a_new_attachment(page, chat):
    pytest.importorskip('panel_pdf')
    serve, owner, _, gate, calls = chat
    draft = serve(page)
    draft.fill('Compare the values in both files.')
    _select_second(page)
    page.get_by_role('button', name='Close inspector').click()
    _pick(page, make_pdf(line('Baseline 19.2')))
    expect(page.get_by_text('Baseline.pdf · Queued')).to_be_visible()
    _shot(page, 'DX23-compare-pending')
    gate.set()
    expect(page.get_by_text('Baseline.pdf · Ready')).to_be_visible(timeout=15000)
    expect(page.get_by_text('p. 1 · 28.4', exact=True)).to_be_visible()
    expect(draft).to_have_value('Compare the values in both files.')
    draft.press('Enter')
    expect(page.get_by_text('This includes your selected passage.', exact=False)).to_be_visible()
    assert len(calls) == 1
    page.get_by_role('button', name='Allow this question').click()
    expect(page.get_by_role('button', name='Inspect source 2')).to_be_visible(timeout=15000)
    page.get_by_role('button', name='Return to selected passage').click()
    expect(page.locator('.pdf-reader').get_by_role('button', name='Citation 1')).to_be_in_viewport(timeout=15000)
    _shot(page, 'DX23-compare')
    page.get_by_role('button', name='Close inspector').click()
    gate.clear()
    _pick(page, make_pdf(line('Revised baseline 20.5')), filename='Update.pdf')
    pending = page.get_by_text('Update.pdf · Queued')
    expect(pending).to_be_visible()
    _shot(page, 'DX23-attachments')
    pending.click()
    expect(pending).to_have_count(0)
    gate.set()
    wait_until(lambda: len(owner.list()) == 3, page, timeout=15000)
    draft.fill('Which files are selected?')
    draft.press('Enter')
    expect(page.locator('.fd-private-answer:visible')).to_contain_text('2 of 2 PDFs indexed')


def test_uncited_selection_is_listed_in_sources(page, chat):
    pytest.importorskip('panel_pdf')
    serve, _, _, gate, _ = chat
    draft = serve(page)
    _select_second(page)
    page.get_by_role('button', name='Close inspector').click()
    gate.set()
    _pick(page, make_pdf(line('Baseline 19.2')))
    expect(page.get_by_text('Baseline.pdf · Ready')).to_be_visible(timeout=15000)
    draft.fill('Describe only the baseline.')
    draft.press('Enter')
    page.get_by_role('button', name='Allow this question').click()
    page.get_by_text('Sources', exact=True).click(timeout=15000)
    page.get_by_role('button', name='[2] Field notes.pdf, page 1').click(timeout=5000)
    expect(page.locator('.lumen-citation-position')).to_have_text('2 of 2')
    expect(page.locator('.lumen-citation-meta-line').first).to_have_text('Field notes.pdf · p. 1')


def test_revocation_before_send_discards_the_mention_and_draft(page, chat):
    pytest.importorskip('panel_pdf')
    serve, owner, key, _, calls = chat
    draft = serve(page, user='bob')
    draft.fill('Private draft')
    _select_second(page)
    owner.set_policy(key, Policy())
    expect(page.get_by_text('p. 1 · 28.4', exact=True)).to_have_count(0, timeout=10000)
    expect(page.locator('.pdf-reader')).to_have_count(0)
    expect(draft).to_have_value('')
    assert len(calls) == 1
