"""Private document consent and answers on the signed-in Ask page."""

import json
import os
import re

from io import BytesIO
from pathlib import Path

import panel as pn
import pytest
import yaml

pytest.importorskip('pytest_playwright')

from panel.tests.util import serve_component
from panel_flowdash.auth import Identity
from playwright.sync_api import expect
from pydantic_ai.messages import ToolReturnPart
from pydantic_ai.models.function import DeltaToolCall, FunctionModel

from lumen.documents.index import PassageIndex
from lumen.documents.policy import Policy
from lumen.flowdash.app import build_project_routes
from lumen.flowdash.project import DOCUMENT_SERVICE, load_project
from lumen.tests.documents._helpers import pages
from lumen.tests.flowdash._dialogs import assert_close_at_top_right
from lumen.tests.flowdash._documents import (
    FIRST_QUESTION_TIMEOUT, app, publish,
)

pytestmark = [
    pytest.mark.skipif(os.name != 'posix', reason='Local folders require descriptor-relative opens'),
    pytest.mark.filterwarnings('ignore:reference already known'),
]


def _shot(page, name):
    if path := os.environ.get('LUMEN_SCREENSHOTS'):
        page.screenshot(path=Path(path) / f'{name}.png')


@pytest.fixture
def reports_chat(tmp_path, monkeypatch, require_document_chat):
    calls = []

    async def stream(messages, info):
        calls.append(messages.copy())
        part = messages[-1].parts[-1]
        if isinstance(part, ToolReturnPart):
            yield 'Revenue increased by 8%. ' + part.content['passages'][0]['marker']
        else:
            yield {0: DeltaToolCall(name='search_documents', json_args=json.dumps({'query': 'revenue'}))}

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pn.config, 'authorize_callback', None)
    monkeypatch.setattr('panel_flowdash.app.resolve_identity', lambda *a, **kw: Identity('bob', oauth_user='bob'))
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
        project=load_project(path), project_dir=tmp_path, agent_model='local:reports', db_path=tmp_path / 'chat.db',
    )
    service = project.context[DOCUMENT_SERVICE]
    owner = service.session(app())
    key = owner.create_collection()
    owner.set_policy(key, Policy(assistant=True, readers=frozenset({'bob'})))
    PassageIndex(owner._store).publish(
        owner._store.prepare(key, 'report'), BytesIO(b'Annual revenue increased by 8%.'),
        title='Annual report.pdf', parser_profile='pdf-1', extract=pages,
    )
    publish(service, key, 'Forecast.pdf')
    try:
        yield routes, calls, owner, key
    finally:
        pn.state.kill_all_servers()


def test_ask_confirms_model_and_clears_the_answer_when_access_ends(page, reports_chat):
    from panel_flowdash.agent import chat_policy

    routes, calls, owner, key = reports_chat
    page.set_viewport_size({'width': 1360, 'height': 850})
    serve_component(page, routes, subpaths=True)
    chips = page.locator('.flowdash-home-chips')
    folder = chips.get_by_text(re.compile('Collection .*2 PDFs'))
    expect(folder).to_be_visible(timeout=20000)
    folder.click()
    composer = page.locator('.flowdash-home-ask textarea').first
    composer.fill('How did revenue change?')
    expect(page.get_by_text('Pick a document or collection above.', exact=False)).to_be_visible()
    notice = ('Cited answers are saved privately' if hasattr(chat_policy, 'ProtectedTurns')
              else 'Private answers are not saved.')
    expect(page.get_by_text(notice, exact=False)).to_be_visible()
    _shot(page, 'ask')
    composer.press('Enter')
    expect(page.get_by_text('Send your question', exact=False)).to_contain_text('local:reports', timeout=FIRST_QUESTION_TIMEOUT)
    assert not calls
    page.get_by_role('button', name='Allow this question').click()
    answer = page.locator('.fd-private-answer:visible')
    expect(answer).to_contain_text('Sources', timeout=15000)
    answer.get_by_role('button', name='Sources').click()
    expect(answer).to_contain_text('Annual report.pdf, page 1')
    expect(answer).to_contain_text('1 of 2 PDFs indexed')
    expect(answer).to_contain_text('Partial coverage')
    _shot(page, 'partial')
    owner.set_policy(key, Policy())
    expect(answer).to_have_count(0, timeout=10000)
    stack = page.locator('.flowdash-explore').get_by_role('region', name='Notices')
    row = stack.locator('.pa-ns-row.sev-info').filter(has_text='Select your documents again')
    expect(row).to_contain_text('Document access or contents changed.')
    expect(page.get_by_text('Annual report.pdf', exact=False)).to_have_count(0)
    _shot(page, 'revoked')
    owner.set_policy(key, Policy(assistant=True, readers=frozenset({'bob'})))
    composer = page.locator('.flowdash-explore textarea').first
    composer.fill('How did revenue change?')
    composer.press('Enter')
    # Asking without documents replaces the row rather than adding one.
    expect(stack.locator('.pa-ns-row')).to_have_count(1)
    expect(stack.locator('.pa-ns-row')).to_contain_text('Pick a document, collection or table')


def test_index_completion_updates_coverage_without_removing_the_answer(page, reports_chat):
    from lumen.tests.documents._helpers import page as indexed_page

    routes, _, owner, _ = reports_chat
    serve_component(page, routes, subpaths=True)
    chips = page.locator('.flowdash-home-chips')
    chips.get_by_text(re.compile('Collection .*2 PDFs')).click(timeout=20000)
    composer = page.locator('.flowdash-home-ask textarea').first
    composer.fill('How did revenue change?')
    composer.press('Enter')
    page.get_by_role('button', name='Allow this question').click(timeout=FIRST_QUESTION_TIMEOUT)
    answer = page.locator('.fd-private-answer:visible')
    expect(answer).to_contain_text('Sources', timeout=15000)
    expect(answer).to_contain_text('1 of 2 PDFs indexed')
    forecast = next(d for d in owner.list() if d.title == 'Forecast.pdf')
    version = owner._store.resolve(forecast.document_id)
    PassageIndex(owner._store).add(version, [indexed_page(version, 'Forecast')])
    expect(answer).to_contain_text('2 of 2 PDFs indexed', timeout=10000)
    answer.get_by_role('button', name='Sources').click()
    expect(answer).to_contain_text('Annual report.pdf, page 1')


def test_choose_a_document_in_the_dashboard_drawer(page, reports_chat, tmp_path):
    from panel_flowdash import AssetStore

    routes, calls, owner, key = reports_chat
    store = AssetStore(str(tmp_path / 'chat.db'))
    try:
        asset = store.create_asset('bob', 'Revenue')
    finally:
        store.close()
    serve_component(page, routes, suffix=f'/asset/{asset.asset_id}', subpaths=True)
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
    page.get_by_role('option', name=re.compile('Annual report')).click(timeout=5000)
    page.keyboard.press('Escape')
    composer = page.get_by_placeholder(re.compile('^Ask the agent')).filter(visible=True)
    composer.fill('How did revenue change?')
    composer.press('Enter')
    approve = page.get_by_role('button', name='Allow this question')
    expect(approve).to_be_visible(timeout=FIRST_QUESTION_TIMEOUT)
    expect(page.locator('.fd-private-answer:visible')).to_contain_text('Annual report.pdf')
    assert not calls
    approve.click()
    answer = page.locator('.fd-private-answer:visible')
    answer.get_by_role('button', name='Inspect source 1').click(timeout=15000)
    dialog = page.get_by_role('dialog', name='Annual report.pdf · p. 1')
    expect(dialog).to_contain_text('Annual report.pdf')
    expect(dialog).to_contain_text('Annual revenue increased by 8%.')
    assert_close_at_top_right(dialog)
    page.keyboard.press('Escape')
    expect(dialog).to_be_hidden()
    expect(answer).to_contain_text('1 of 1 PDF indexed')

    owner.set_policy(key, Policy())
    expect(answer).to_have_count(0, timeout=10000)
    stack = page.get_by_role('region', name='Notices').filter(visible=True)
    row = stack.locator('.pa-ns-row.sev-info').filter(has_text='Select your documents again')
    expect(row).to_contain_text('Document access or contents changed.')
    expect(page.locator('.flowdash-explore').get_by_text('Select your documents again')).to_have_count(0)
    owner.set_policy(key, Policy(assistant=True, readers=frozenset({'bob'})))
    picker.click()
    page.get_by_role('option', name=re.compile('Annual report')).click(timeout=10000)
    page.keyboard.press('Escape')
    expect(row).to_have_count(0)
