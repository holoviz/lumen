"""Reopen an authorized private chat, then withdraw an uncited file."""

import os
import re

import pytest

pytest.importorskip('pytest_playwright')
policy = pytest.importorskip('panel_flowdash.agent.chat_policy')

from panel.tests.util import serve_component
from panel_flowdash import AssetStore
from playwright.sync_api import expect

from lumen.tests.flowdash import test_ui_document_scope as scope
from lumen.tests.flowdash._documents import FIRST_QUESTION_TIMEOUT

reports_chat = scope.reports_chat

pytestmark = [
    pytest.mark.skipif(os.name != 'posix', reason='Local document storage requires POSIX'),
    pytest.mark.skipif(not hasattr(policy, 'ProtectedTurns'), reason='Requires protected chat references'),
    pytest.mark.filterwarnings('ignore:reference already known'),
]


def _ask(page, routes):
    page.set_viewport_size({'width': 1440, 'height': 900})
    serve_component(page, routes, subpaths=True)
    page.locator('.flowdash-home-chips').get_by_text(re.compile('Collection .*2 PDFs')).click(timeout=20000)
    composer = page.locator('.flowdash-home-ask textarea').first
    composer.fill('How did revenue change?')
    composer.press('Enter')
    approve = page.get_by_role('button', name='Allow this question')
    approve.click(timeout=FIRST_QUESTION_TIMEOUT)
    live = page.locator('.fd-private-answer:visible')
    expect(live).to_contain_text('Revenue increased', timeout=15000)
    return live


def _privacy(page):
    """The privacy badge on the chat bar, which says whether the chat's private answers are saved."""
    return page.locator('.fd-chat-bar .fd-chat-privacy .MuiChip-label').filter(visible=True)


def test_failed_chat_write_keeps_the_citation_usable(page, reports_chat, monkeypatch):
    routes, _, _, _ = reports_chat
    save = AssetStore.save_asset

    def fail_protected_write(store, asset):
        if asset.protected_turns():
            raise OSError('Chat write failed')
        save(store, asset)

    monkeypatch.setattr(AssetStore, 'save_asset', fail_protected_write)
    live = _ask(page, routes)
    expect(_privacy(page)).to_have_text('Private · Not saved')
    live.get_by_role('button', name='Inspect source 1').click()
    expect(page.get_by_text('Annual revenue increased by 8%.', exact=True)).to_be_visible()


def test_disposing_a_live_answer_keeps_the_open_inspector_header(page, reports_chat):
    routes, _, _, _ = reports_chat
    live = _ask(page, routes)
    page.reload()
    saved = page.locator('.fd-protected-turns:visible')
    expect(saved).to_contain_text('How did revenue change?', timeout=20000)
    saved.get_by_role('button', name='Follow up').click()
    prompt = page.get_by_placeholder(re.compile('Ask a follow-up')).filter(visible=True)
    prompt.fill('What was the increase?')
    prompt.press('Enter')
    page.get_by_role('button', name='Allow this question').click()
    expect(live).to_contain_text('Revenue increased', timeout=15000)
    saved.get_by_role('button', name='Inspect source 1').first.click()
    meta = page.locator('.lumen-citation-meta-line')
    expect(meta).to_have_count(1)
    close = page.get_by_role('button', name='Close').filter(visible=True).first
    expect(close).to_be_visible()
    open_data = page.get_by_role('button', name='Open in Data').filter(visible=True).first

    def row_tops():
        return [round(loc.bounding_box()['y']) for loc in (meta, open_data, close)]

    before = row_tops()
    prompt = page.get_by_placeholder(re.compile('Ask a follow-up')).filter(visible=True)
    prompt.fill('And the margin?')
    prompt.press('Enter')
    expect(page.get_by_role('button', name='Allow this question')).to_be_visible(timeout=10000)
    expect(meta).to_have_count(1)
    assert row_tops() == before


def test_reload_inspect_follow_up_and_revoke(page, reports_chat):
    routes, calls, owner, _ = reports_chat
    live = _ask(page, routes)
    expect(_privacy(page)).to_have_text('Private')
    page.reload()
    saved = page.locator('.fd-protected-turns:visible')
    expect(saved).to_contain_text('How did revenue change?', timeout=20000)
    saved.get_by_role('button', name='Inspect source 1').click()
    expect(page.locator('.lumen-citation-meta-line').first).to_have_text('Annual report.pdf · p. 1')
    expect(page.get_by_text('Annual revenue increased by 8%.', exact=True)).to_be_visible()
    scope._shot(page, 'history')
    assert len(calls) == 2
    saved.get_by_role('button', name='Follow up').click()
    prompt = page.get_by_placeholder(re.compile('Ask a follow-up')).filter(visible=True)
    prompt.fill('What was the increase?')
    prompt.press('Enter')
    expect(live).to_contain_text('selected question', timeout=10000)
    expect(saved).to_contain_text('How did revenue change?')
    assert len(calls) == 2
    page.get_by_role('button', name='Allow this question').click()
    expect(live).to_contain_text('Revenue increased', timeout=15000)
    assert 'Previous turn' in repr(calls[2])
    page.reload()
    expect(saved.get_by_role('button', name='Inspect source 1')).to_have_count(2, timeout=20000)
    saved.get_by_role('button', name='Inspect source 1').last.click()
    expect(page.locator('.lumen-citation-meta-line').first).to_have_text('Annual report.pdf · p. 1')
    owner.delete(next(d.document_id for d in owner.list() if d.title == 'Forecast.pdf'))
    unavailable = saved.get_by_text('Private answer unavailable')
    expect(unavailable).to_have_count(2, timeout=10000)
    expect(page.locator('.lumen-citation-meta-line')).to_have_count(0)
    page.reload()
    expect(unavailable).to_have_count(2, timeout=20000)
    expect(page.get_by_text(re.compile('How did revenue|What was the increase|Revenue increased'))).to_have_count(0)
    scope._shot(page, 'history-revoked')
