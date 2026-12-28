"""Playwright tests for Azure Blob/ADLS Gen2 and GCS forms on Data > Documents."""

from __future__ import annotations

import asyncio
import json
import os
import threading

from pathlib import Path

import pytest

pytest.importorskip('pytest_playwright')
pytest.importorskip('obstore')

from panel.tests.util import serve_component, wait_until
from panel_flowdash import secret_store
from playwright.sync_api import expect

from lumen.flowdash import document_connections
from lumen.tests.documents.test_azure import (
    ACCOUNT, ADLS_ORIGIN, CONTAINER, SAS_TOKEN, FakeADLSServer,
)
from lumen.tests.documents.test_gcs import (
    ACCESS_TOKEN, BUCKET as GCS_BUCKET, GCS_ORIGIN, PROJECT, FakeGCSServer,
)
from lumen.tests.flowdash.test_documents import app

pytestmark = [
    pytest.mark.skipif(os.name != 'posix', reason='Document storage requires POSIX'),
    pytest.mark.filterwarnings('ignore:reference already known'),
]


class _ThreadedServer:
    """Run an async fake cloud server on its own event loop thread for sync Playwright."""

    def __init__(self, server):
        self.server = server
        self._ready = threading.Event()
        self._stop = None
        self._loop = None
        self._thread = None

    def start(self):
        def run():
            loop = asyncio.new_event_loop()
            self._loop = loop
            self._stop = asyncio.Event()

            async def main():
                async with self.server:
                    self._ready.set()
                    await self._stop.wait()

            loop.run_until_complete(main())
            loop.close()

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()
        assert self._ready.wait(10)
        return self.server

    def stop(self):
        if self._loop and self._stop:
            self._loop.call_soon_threadsafe(self._stop.set)
        if self._thread:
            self._thread.join(10)


@pytest.fixture
def cloud_operators(monkeypatch):
    if not secret_store.encryption_available():
        pytest.skip('Requires cryptography')
    monkeypatch.setenv(secret_store.KEY_ENV, secret_store.fernet_key())
    monkeypatch.delenv('LUMEN_DOCUMENT_HTTPS_ORIGINS', raising=False)
    monkeypatch.delenv('LUMEN_DOCUMENT_PUBLIC_HTTP_ORIGINS', raising=False)
    monkeypatch.delenv('LUMEN_DOCUMENT_S3_PROFILES', raising=False)
    monkeypatch.setenv('LUMEN_DOCUMENT_AZURE_PROFILES', json.dumps({
        'corp-adls': {'label': 'ADLS Gen2 (contoso)', 'endpoint': ADLS_ORIGIN, 'namespace': 'adls'},
    }))
    monkeypatch.setenv('LUMEN_DOCUMENT_GCS_PROFILES', json.dumps({
        'corp-gcs': {'label': 'Google Cloud Storage', 'endpoint': GCS_ORIGIN},
    }))
    adls_runner = _ThreadedServer(FakeADLSServer(CONTAINER, page_limit=2))
    gcs_runner = _ThreadedServer(FakeGCSServer(GCS_BUCKET, page_limit=2))
    adls_srv = adls_runner.start()
    gcs_srv = gcs_runner.start()
    monkeypatch.setattr(document_connections, 'azure_egress', lambda _profile: adls_srv.egress())
    monkeypatch.setattr(document_connections, 'gcs_egress', lambda _profile: gcs_srv.egress())
    try:
        yield adls_srv, gcs_srv
    finally:
        adls_runner.stop()
        gcs_runner.stop()


def test_azure_directory_and_gcs_collection_forms_with_masked_fields(page, cloud_operators, reports):
    adls_srv, gcs_srv = cloud_operators
    adls_srv.put('reports', b'', etag='0x8D00', is_directory=True)
    adls_srv.put('reports/q1', b'', etag='0x8D01', is_directory=True)
    adls_srv.put('reports/q1/azure-q1.pdf', b'Azure ADLS Q1 report', etag='0x8D11', version='v1')
    adls_srv.put('reports/q2/azure-q2.pdf', b'Azure ADLS Q2 report', etag='0x8D22', version='v1')
    adls_srv.put('reports-archive/outside.pdf', b'Outside sibling', etag='0x8D99')

    gcs_srv.put('briefs/', b'', etag='"dir0"', generation='10')
    gcs_srv.put('briefs/gcs-annual.pdf', b'GCS annual brief', etag='"g1"', generation='1001')
    gcs_srv.put('briefs/gcs-outlook.pdf', b'GCS outlook brief', etag='"g2"', generation='1002')
    gcs_srv.put('briefs-old/outside.pdf', b'Outside GCS sibling', etag='"g9"', generation='1009')

    routes, _, service = reports
    shots = os.getenv('LUMEN_CAPTURE_CLOUD_SHOTS')
    page.set_viewport_size({'width': 1440, 'height': 950})
    serve_component(page, routes, suffix='/data/documents', subpaths=True)

    # 1. Configure an Azure ADLS Gen2 directory with masked SAS token.
    page.get_by_role('button', name='Connect remote').click(timeout=15000)
    account = page.get_by_label('Storage account', exact=True)
    container = page.get_by_label('Container or filesystem', exact=True)
    directory = page.get_by_label('Directory or prefix (optional)', exact=True)
    filters = page.get_by_label('Filename globs (optional)', exact=True)
    bearer = page.get_by_label('Bearer token (optional)', exact=True)
    sas = page.get_by_label('SAS token (optional)', exact=True)
    acct_key = page.get_by_label('Account key (optional)', exact=True)
    test_btn = page.get_by_role('button', name='Test connection')
    save_btn = page.get_by_role('button', name='Save and sync')

    expect(save_btn).to_be_disabled()
    expect(bearer).to_have_attribute('type', 'password')
    expect(sas).to_have_attribute('type', 'password')
    expect(acct_key).to_have_attribute('type', 'password')

    account.fill(ACCOUNT)
    container.fill(CONTAINER)
    directory.fill('reports/')
    filters.fill('*.pdf')

    # Missing credentials fail closed on preflight.
    test_btn.click()
    expect(page.get_by_text('Connection blocked.', exact=False)).to_be_visible(timeout=10000)
    expect(save_btn).to_be_disabled()

    # Supplying SAS token estimates matching files without downloading bodies.
    sas.fill(SAS_TOKEN)
    page.get_by_role('combobox', name='Sync schedule').click()
    page.get_by_role('option', name='Daily').click()
    test_btn.click()
    expect(page.get_by_text('Estimated transfer: 2 files', exact=False)).to_be_visible(timeout=10000)
    expect(save_btn).to_be_enabled()
    assert adls_srv.get_calls == 0
    expect(page.locator('body')).not_to_contain_text('canarySasSig123456')

    if shots:
        out = Path(shots)
        out.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(out / 'azure-directory-config.png'), animations='disabled')

    save_btn.click()
    expect(save_btn).to_be_hidden(timeout=10000)
    expect(page.get_by_role('button', name='azure-q1.pdf')).to_be_visible(timeout=15000)
    expect(page.get_by_role('button', name='azure-q2.pdf')).to_be_visible(timeout=15000)
    expect(page.get_by_text('Azure Blob / ADLS Gen2', exact=False)).to_be_visible()
    expect(page.locator('body')).not_to_contain_text('canarySasSig123456')
    expect(page.locator('body')).not_to_contain_text(ACCOUNT)

    # 2. Configure a GCS collection with masked OAuth access token.
    page.get_by_role('button', name='Connect remote').click(timeout=15000)
    page.get_by_role('combobox', name='Provider').click()
    page.get_by_role('option', name='Google Cloud Storage').click()

    project_input = page.get_by_label('Project ID', exact=True)
    bucket_input = page.get_by_label('Bucket', exact=True)
    prefix_input = page.get_by_label('Prefix (optional)', exact=True)
    gcs_filters = page.get_by_label('Filename globs (optional)', exact=True)
    token_input = page.get_by_label('Access token (optional)', exact=True)
    sa_input = page.get_by_label('Service account key JSON (optional)', exact=True)

    expect(token_input).to_have_attribute('type', 'password')
    expect(sa_input).to_have_attribute('type', 'password')

    project_input.fill(PROJECT)
    bucket_input.fill(GCS_BUCKET)
    prefix_input.fill('briefs/')
    gcs_filters.fill('*.pdf')
    token_input.fill(ACCESS_TOKEN)
    page.get_by_role('combobox', name='Sync schedule').click()
    page.get_by_role('option', name='Hourly').click()

    test_btn.click()
    expect(page.get_by_text('Estimated transfer: 2 files', exact=False)).to_be_visible(timeout=10000)
    expect(save_btn).to_be_enabled()
    assert gcs_srv.get_calls == 0

    save_btn.click()
    expect(save_btn).to_be_hidden(timeout=10000)
    expect(page.get_by_role('button', name='gcs-annual.pdf')).to_be_visible(timeout=15000)
    expect(page.get_by_role('button', name='gcs-outlook.pdf')).to_be_visible(timeout=15000)
    expect(page.get_by_text('Google Cloud Storage', exact=False)).to_be_visible()

    owner = service.session(app())
    wait_until(
        lambda: len(owner.library().scans) == 2 and all(s.state == 'complete' and not s.running for s in owner.library().scans),
        page, timeout=15000,
    )
    expect(page.locator('body')).not_to_contain_text(ACCESS_TOKEN)
    expect(page.locator('body')).not_to_contain_text(PROJECT)
    expect(page.locator('body')).not_to_contain_text(GCS_BUCKET)

    # Verify Edit connection keeps destination locked & secrets masked for GCS, and capture status screenshot.
    edit_buttons = page.get_by_role('button', name='Edit connection')
    expect(edit_buttons).to_have_count(2)
    edit_buttons.nth(1).click()
    expect(project_input).to_be_disabled()
    expect(bucket_input).to_be_disabled()
    expect(prefix_input).to_be_disabled()
    expect(project_input).to_have_value('')
    expect(bucket_input).to_have_value('')
    expect(token_input).to_have_value('')
    expect(sa_input).to_have_value('')
    expect(page.get_by_text('Leave credentials blank', exact=False)).to_be_visible()

    if shots:
        page.screenshot(path=str(Path(shots) / 'gcs-collection-status.png'), animations='disabled')

    # Schedule-only edit via masked form keeps saved GCS credentials and does not re-download unchanged files.
    gcs_gets_before = gcs_srv.get_calls
    page.get_by_role('combobox', name='Sync schedule').click()
    page.get_by_role('option', name='Weekly').click()
    test_btn.click()
    expect(page.get_by_text('Estimated transfer: 2 files', exact=False)).to_be_visible(timeout=10000)
    save_btn.click()
    expect(save_btn).to_be_hidden(timeout=10000)

    wait_until(
        lambda: any(s.remote and s.remote.kind == 'gcs' and s.remote.seconds == 604800 and not s.running
                    for s in owner.library().scans),
        page, timeout=15000,
    )
    assert gcs_srv.get_calls == gcs_gets_before
