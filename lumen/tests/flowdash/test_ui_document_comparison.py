"""Exercise the matrix inside a signed-in private Explore answer."""

import json
import os
import re

from io import BytesIO

import panel as pn
import pytest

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
from lumen.tests.agent import test_documents
from lumen.tests.documents.test_index import pages
from lumen.tests.flowdash._documents import FIRST_QUESTION_TIMEOUT
from lumen.tests.flowdash.test_documents import app
from lumen.tests.flowdash.test_ui_document_scope import _shot

hosted_project = test_documents.hosted_project

pytestmark = [
    pytest.mark.skipif(os.name != 'posix', reason='Local document storage requires POSIX'),
    pytest.mark.filterwarnings('ignore:reference already known'),
]


@pytest.fixture
def comparison(hosted_project, monkeypatch, require_document_chat):
    ids = []

    async def stream(messages, info):
        part = messages[-1].parts[-1]
        if not isinstance(part, ToolReturnPart):
            yield {0: DeltaToolCall(name='compare_documents', json_args=json.dumps({
                'document_ids': ids, 'topics': ['Guidance', 'Capex'],
            }))}
            return
        yield json.dumps([
            {'cell': cell['cell'], 'value': passage['quote'].split()[-1], 'marker': passage['marker']}
            for row in part.content['rows'] for cell in row['cells'] for passage in cell.get('passages', [])
        ])

    monkeypatch.setattr('panel_flowdash.app.resolve_identity', lambda *a, **kw: Identity('bob', oauth_user='bob'))
    model = FunctionModel(stream_function=stream)
    monkeypatch.setattr('lumen.agent.local.resolve_model', lambda key: model)
    routes, project = build_project_routes(
        project=load_project(hosted_project), project_dir=hosted_project.parent, agent_model='test',
    )
    owner = project.context[DOCUMENT_SERVICE].session(app())
    key = owner.create_collection()
    owner.set_policy(key, Policy(assistant=True, readers=frozenset({'bob'})))
    index = PassageIndex(owner._store)
    for name, text in [('Q1', 'Guidance 8%|Capex $12M'), ('Q2', 'Guidance 10%|Capex $14M'), ('Q3', 'Guidance 11%')]:
        ids.append(index.publish(
            owner._store.prepare(key, name), BytesIO(text.encode()), title=f'{name} report.pdf',
            parser_profile='pdf-1', extract=pages,
        ).document_id)
    try:
        yield routes, owner, key
    finally:
        pn.state.kill_all_servers()


def test_keyboard_inspection_and_narrow_comparison(page, comparison):
    routes, owner, key = comparison
    errors = []
    page.on('pageerror', lambda error: errors.append(error))
    page.set_viewport_size({'width': 1360, 'height': 850})
    serve_component(page, routes, subpaths=True)
    page.locator('.flowdash-home-chips').get_by_text(re.compile('Collection .*3 PDFs')).click(timeout=20000)
    composer = page.locator('.flowdash-home-ask textarea').first
    composer.fill('Compare guidance and capex across the three quarterly reports.')
    composer.press('Enter')
    page.get_by_role('button', name='Allow this question').click(timeout=FIRST_QUESTION_TIMEOUT)
    matrix = page.get_by_role('table', name='Document comparison')
    expect(matrix).to_be_visible(timeout=15000)
    expect(matrix.get_by_role('columnheader')).to_have_text(['Report', 'Guidance', 'Capex'])
    expect(matrix.get_by_role('rowheader')).to_have_text(['Q1 report.pdf', 'Q2 report.pdf', 'Q3 report.pdf'])
    expect(matrix.get_by_role('button')).to_have_count(5)
    missing = matrix.get_by_role('cell', name='Not found')
    expect(missing).to_be_visible()
    expect(missing.get_by_role('button')).to_have_count(0)
    _shot(page, 'comparison')
    cell = matrix.get_by_role('row').filter(has_text='Q2 report.pdf').get_by_role('cell').last
    expect(cell).to_contain_text('$14M')
    badge = cell.get_by_role('button', name='Inspect source 4')
    badge.focus()
    expect(page.get_by_role('tooltip')).to_contain_text('Q2 report.pdf')
    badge.press('Enter')
    expect(page.get_by_text('Capex $14M', exact=True)).to_be_visible()
    expect(page.locator('.lumen-citation-meta-line').first).to_have_text('Q2 report.pdf · p. 2')
    _shot(page, 'inspector')
    page.get_by_role('button', name='Close inspector').click()
    page.set_viewport_size({'width': 390, 'height': 844})
    region = page.get_by_role('region', name='Compare reports')
    expect(region).to_be_in_viewport()
    assert region.evaluate('el => el.getBoundingClientRect().right <= innerWidth')
    region.focus()
    page.keyboard.press('Tab')
    expect(matrix.get_by_role('button', name='Inspect source 1')).to_be_focused()
    page.keyboard.press('Tab')
    expect(matrix.get_by_role('button', name='Inspect source 2')).to_be_in_viewport()
    page.keyboard.press('Escape')
    _shot(page, 'narrow')
    owner.set_policy(key, Policy())
    expect(matrix).to_have_count(0, timeout=10000)
    assert not errors
