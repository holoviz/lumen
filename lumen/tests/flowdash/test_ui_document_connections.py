"""Remote setup on the signed-in Data route, with fake DNS, sockets and parser."""

import os

from functools import partial

import pytest

pytest.importorskip('pytest_playwright')

from panel.tests.util import serve_component, wait_until
from panel_flowdash import secret_store
from panel_flowdash.auth import Identity
from playwright.sync_api import expect

from lumen.documents.connectors.transport import OutboundPolicy
from lumen.flowdash import document_connections
from lumen.tests.documents.test_transport import ORIGIN, Wire
from lumen.tests.flowdash.test_documents import app

pytestmark = [
    pytest.mark.skipif(os.name != 'posix', reason='Document storage requires POSIX'),
    pytest.mark.filterwarnings('ignore:reference already known'),
]
DATA = b'%PDF-test'.ljust(123456, b' ')
PDF = f'Content-Type: application/pdf\r\nContent-Length: {len(DATA)}\r\nETag: "report"\r\n'


@pytest.fixture
def operator(monkeypatch):
    if not secret_store.encryption_available():
        pytest.skip('Requires cryptography')
    monkeypatch.setenv(secret_store.KEY_ENV, secret_store.fernet_key())
    monkeypatch.setenv('LUMEN_DOCUMENT_HTTPS_ORIGINS', ORIGIN)
    wire = Wire()
    monkeypatch.setattr(document_connections, 'OutboundPolicy', partial(
        OutboundPolicy, resolve=wire.resolve, connect=wire.connect,
    ))
    return wire


def test_admin_tests_saves_and_edits_without_echoing_credentials(page, operator, reports, tmp_path):
    routes, _, service = reports
    page.set_viewport_size({'width': 1440, 'height': 950})
    serve_component(page, routes, suffix='/data/documents', subpaths=True)
    page.get_by_role('button', name='Connect remote').click(timeout=15000)
    url = page.get_by_label('Document URL', exact=True)
    token = page.get_by_label('Bearer token (optional)', exact=True)
    test = page.get_by_role('button', name='Test connection')
    save = page.get_by_role('button', name='Save and sync')
    expect(save).to_be_disabled()
    expect(url).to_have_attribute('type', 'password')
    expect(token).to_have_attribute('type', 'password')
    url.fill('https://blocked.example.org/?signature=hidden-query')
    token.fill('hidden-token')
    test.click()
    expect(page.get_by_text('Connection blocked.', exact=False)).to_be_visible()
    expect(page.locator('body')).not_to_contain_text('hidden-')
    expect(save).to_be_disabled()
    operator.connect.assert_not_called()
    page.screenshot(path=tmp_path / 'DX40-blocked.png', animations='disabled')
    operator.reply(headers=PDF)
    url.fill(ORIGIN + '/report?signature=hidden-query')
    test.click()
    expect(page.get_by_text('Estimated transfer:', exact=False)).to_contain_text('123,456 bytes')
    expect(save).to_be_enabled()
    assert operator.request().startswith(b'HEAD ')
    assert not service.session(app()).library().collections
    page.screenshot(path=tmp_path / 'DX40-estimate.png', animations='disabled')
    operator.reply(headers=PDF, body=DATA)
    save.click()
    expect(page.get_by_text('1 ready', exact=False)).to_be_visible(timeout=15000)
    expect(page.get_by_role('button', name='Remote document.pdf')).to_be_visible()
    expect(page.locator('body')).not_to_contain_text('hidden-')
    page.screenshot(path=tmp_path / 'DX40-sync.png', animations='disabled')
    owner = service.session(app())
    scan, = owner.library().scans
    policy = owner.access(scan.collection).collection
    assert not policy.readers and not policy.assistant
    assert not scan.remote.seconds
    page.get_by_role('button', name='Edit connection').click()
    expect(url).to_be_disabled()
    expect(url).to_have_value('')
    expect(token).to_have_value('')
    expect(page.get_by_text('Leave credentials blank', exact=False)).to_be_visible()
    page.get_by_role('combobox', name='Sync schedule').click()
    page.get_by_role('option', name='Daily').click()
    operator.reply(headers=PDF)
    test.click()
    expect(save).to_be_enabled()
    assert b'Authorization: Bearer hidden-token' in operator.request(2)
    operator.reply(headers=PDF, body=DATA)
    save.click()
    expect(save).to_be_hidden()
    # The first scan's Sync now button can still be visible as the second job starts.
    wait_until(lambda: len(operator.writers) == 4 and scan.collection not in service._tasks, page, timeout=15000)
    expect(page.get_by_role('button', name='Sync now')).to_be_enabled(timeout=10000)
    current, = owner.library().scans
    assert current.state == 'complete' and current.remote.seconds == 86400
    assert not service._due()[1]


def test_reader_cannot_open_remote_setup(page, operator, reports, monkeypatch):
    routes, _, _ = reports
    monkeypatch.setattr('panel_flowdash.app.resolve_identity', lambda *a, **kw: Identity('bob', oauth_user='bob'))
    serve_component(page, routes, suffix='/data/documents', subpaths=True)
    expect(page.get_by_role('textbox', name='Find by name')).to_be_visible(timeout=15000)
    expect(page.get_by_role('button', name='Connect remote')).to_be_hidden()
    expect(page.get_by_role('button', name='Edit connection')).to_be_hidden()
    expect(page.get_by_label('Document URL', exact=True)).to_have_count(0)
    operator.resolve.assert_not_called()
