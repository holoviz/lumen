"""Exercise the signed-in chat and Data views without a network parser or model."""

import json
import os
import re

from io import BytesIO

import pytest
import yaml

pytest.importorskip('pytest_playwright')

from panel.tests.util import serve_component
from playwright.sync_api import expect

from lumen.documents.extractors.base import profile_for, sections
from lumen.documents.extractors.text import extract
from lumen.documents.index import PassageIndex
from lumen.documents.isolation import PodmanLauncher
from lumen.tests.flowdash import test_ui_document_scope
from lumen.tests.flowdash._documents import FIRST_QUESTION_TIMEOUT
from lumen.tests.flowdash.test_ui_document_scope import _shot

reports_chat = test_ui_document_scope.reports_chat

pytestmark = [
    pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX'),
    pytest.mark.filterwarnings('ignore:reference already known'),
]


def test_ask_opens_the_second_identically_named_section(page, reports_chat):
    routes, calls, owner, key = reports_chat
    source = b'''<h2>Annual results</h2><p>Preliminary estimate: 2%.</p>
        <h2>Annual results</h2><p>Revenue increased by 8%. &lt;b&gt;Verified&lt;/b&gt;</p>
        <script>private()</script><img src="https://invalid.example/graphic">'''
    PassageIndex(owner._store).publish(
        owner._store.prepare(key, 'notes'), BytesIO(source), title='Survey.html',
        parser_profile=profile_for('local', 'text/html'),
        extract=lambda stream, version: sections(json.dumps(extract(stream.read(), 'html')), version),
    )
    page.set_viewport_size({'width': 1420, 'height': 850})
    serve_component(page, routes, subpaths=True)
    page.locator('.flowdash-home-chips').get_by_text('Survey.html', exact=False).click(timeout=20000)
    composer = page.locator('.flowdash-home-ask textarea').first
    composer.fill('How did revenue change?')
    composer.press('Enter')
    page.get_by_role('button', name='Allow this question').click(timeout=FIRST_QUESTION_TIMEOUT)
    answer = page.locator('.fd-private-answer:visible')
    expect(answer).to_contain_text('Revenue increased by 8%', timeout=15000)
    assert calls
    badge = answer.get_by_role('button', name='Inspect source 1')
    badge.click()
    quote = page.get_by_text('Revenue increased by 8%. <b>Verified</b>', exact=True)
    expect(quote).to_be_visible()
    meta = page.locator('.lumen-citation-meta-line').first
    expect(meta).to_contain_text('Survey.html · Annual results')
    expect(meta).not_to_contain_text('html:4')
    pill = answer.get_by_role('button', name='Open source 1: Survey.html · Annual results')
    expect(pill).to_be_visible()
    expect(pill).not_to_contain_text('html:4')
    _shot(page, 'DX37-chat-section')
    meta.hover()
    expect(page.get_by_role('tooltip')).to_contain_text('section html:4')
    page.get_by_role('button', name='Open in Data').click()
    expect(page).to_have_url(re.compile('/data/documents/[a-f0-9]{32}/[a-f0-9]{32}$'))
    expect(page.get_by_text('Section html:4 · Characters 0:', exact=False)).to_be_visible(timeout=15000)
    expect(quote).to_be_visible()
    expect(page.locator('.pdf-reader, img[src*="invalid.example"], a[href*="invalid.example"]')).to_have_count(0)
    _shot(page, 'DX37-data-jump')
    previous = page.get_by_role('button', name='Previous section')
    previous.click()
    expect(page.get_by_text('Section html:3 · Characters', exact=False)).to_be_visible()
    previous.click()
    expect(page.get_by_text('Preliminary estimate: 2%.', exact=True)).to_be_visible()
    expect(quote).to_be_hidden()


def test_drop_markdown_and_browse_literal_code(page, reports, tmp_path, monkeypatch):
    routes, _, _ = reports
    path = tmp_path / 'flowdash.yaml'
    spec = yaml.safe_load(path.read_text())
    spec['documents']['uploads'] = True
    path.write_text(yaml.safe_dump(spec))

    async def read_text(self, data, reader):
        return json.dumps(extract(data, reader)).encode()

    monkeypatch.setattr(PodmanLauncher, 'read_text', read_text)
    serve_component(page, routes, suffix='/data/documents', subpaths=True)
    page.get_by_role('button', name='Upload documents').click(timeout=15000)
    dialog = page.get_by_role('dialog')
    picker = dialog.locator('input[type=file]')
    expect(picker).to_have_attribute('accept', re.compile(r'\.txt.*\.md.*\.html'))
    picker.set_input_files({
        'name': 'Method.md', 'mimeType': 'text/markdown',
        'buffer': b'# Method\n\n```html\n<a href="https://invalid.example">Data</a>\n```',
    })
    expect(dialog.get_by_text('Ready', exact=True)).to_be_visible(timeout=15000)
    page.keyboard.press('Escape')
    page.get_by_role('button', name='Method.md').click()
    page.get_by_role('button', name='Next section').click()
    expect(page.get_by_text('<a href="https://invalid.example">Data</a>', exact=True)).to_be_visible()
    expect(page.locator('a[href*="invalid.example"]')).to_have_count(0)
