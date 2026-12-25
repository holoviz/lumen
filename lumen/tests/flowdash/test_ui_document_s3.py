"""Playwright S3 preflight, confirmation, partial indexing and retry on Data > Documents."""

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

from lumen.documents import strategy, sync
from lumen.documents.strategy import ReadPolicy
from lumen.flowdash import document_connections
from lumen.tests.documents.test_s3 import (
    BUCKET, COMPAT_ORIGIN, CREDS, FakeS3Server,
)
from lumen.tests.flowdash.test_documents import app

pytestmark = [
    pytest.mark.skipif(os.name != 'posix', reason='Document storage requires POSIX'),
    pytest.mark.filterwarnings('ignore:reference already known'),
]


class _ThreadedS3:
    """Run FakeS3Server on its own event loop thread for sync Playwright tests."""

    def __init__(self, *, page_limit: int = 2):
        self.server = FakeS3Server(BUCKET, page_limit=page_limit)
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
def s3_operator(monkeypatch):
    if not secret_store.encryption_available():
        pytest.skip('Requires cryptography')
    monkeypatch.setenv(secret_store.KEY_ENV, secret_store.fernet_key())
    monkeypatch.delenv('LUMEN_DOCUMENT_HTTPS_ORIGINS', raising=False)
    monkeypatch.delenv('LUMEN_DOCUMENT_PUBLIC_HTTP_ORIGINS', raising=False)
    monkeypatch.setenv('LUMEN_DOCUMENT_S3_PROFILES', json.dumps({
        'corp-s3': {'label': 'Corp Object Store', 'endpoint': COMPAT_ORIGIN, 'region': 'us-east-1'},
    }))
    runner = _ThreadedS3(page_limit=2)
    srv = runner.start()
    monkeypatch.setattr(document_connections, 's3_egress', lambda _profile: srv.egress())
    try:
        yield srv
    finally:
        runner.stop()


def test_s3_preflight_confirmation_partial_indexing_and_retry(page, s3_operator, reports, monkeypatch):
    srv = s3_operator
    srv.put('reports/01-annual.pdf', b'Annual report', etag='"d41d8cd98f00b204e9800998ecf8427e-2"', version='v1')
    srv.put('reports/02-budget.pdf', b'Budget', etag='"budget-v1"', version='v1')
    srv.put('reports/03-forecast.pdf', b'Forecast', etag='"forecast-v1"', version='v1')
    srv.put('reports/04-summary.pdf', b'Summary', etag='"summary-v1"', version='v1')
    srv.put('reports/ignore.txt', b'Filtered out', etag='"txt-1"')
    srv.put('outside/secret.pdf', b'Outside prefix', etag='"out-1"')

    monkeypatch.setattr(strategy, 'ReadPolicy', lambda: ReadPolicy(confirm_files=2))
    monkeypatch.setattr(sync, 'ReadPolicy', lambda: ReadPolicy(confirm_files=2))

    routes, _, service = reports
    shots = os.getenv('LUMEN_CAPTURE_S3_SHOTS')
    page.set_viewport_size({'width': 1440, 'height': 950})
    serve_component(page, routes, suffix='/data/documents', subpaths=True)

    page.get_by_role('button', name='Connect remote').click(timeout=15000)
    bucket = page.get_by_label('Bucket', exact=True)
    prefix = page.get_by_label('Prefix (optional)', exact=True)
    filters = page.get_by_label('Filename globs (optional)', exact=True)
    access_key = page.get_by_label('Access key ID', exact=True)
    secret_key = page.get_by_label('Secret access key', exact=True)
    test_btn = page.get_by_role('button', name='Test connection')
    save_btn = page.get_by_role('button', name='Save and sync')

    expect(save_btn).to_be_disabled()
    expect(access_key).to_have_attribute('type', 'password')
    expect(secret_key).to_have_attribute('type', 'password')

    bucket.fill(BUCKET)
    prefix.fill('reports/')
    filters.fill('*.pdf')
    access_key.fill(CREDS['access_key_id'])
    secret_key.fill(CREDS['secret_access_key'])
    page.get_by_role('combobox', name='Sync schedule').click()
    page.get_by_role('option', name='Daily').click()

    # Forbidden credentials fail preflight without echoing secrets.
    srv.forbidden = True
    test_btn.click()
    expect(page.get_by_text('Connection blocked.', exact=False)).to_be_visible(timeout=10000)
    expect(save_btn).to_be_disabled()
    expect(page.locator('body')).not_to_contain_text(CREDS['secret_access_key'])

    # Valid preflight estimates matching prefix objects and warns that sync will pause for confirmation.
    srv.forbidden = False
    test_btn.click()
    expect(page.get_by_text('Estimated transfer:', exact=False)).to_contain_text('Sync will pause for confirmation.', timeout=10000)
    expect(save_btn).to_be_enabled()
    assert srv.get_calls == 0

    if shots:
        out = Path(shots)
        out.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(out / 's3-prefix-estimate.png'), animations='disabled')

    # Saving starts background discovery which pauses at confirmation limit.
    save_btn.click()
    expect(save_btn).to_be_hidden(timeout=10000)
    confirm_btn = page.get_by_role('button', name='Confirm large sync')
    expect(confirm_btn).to_be_visible(timeout=15000)
    expect(page.get_by_text('Awaiting confirmation', exact=False)).to_be_visible()
    expect(page.get_by_text('This prefix exceeds the discovery limit.', exact=False)).to_be_visible()

    # Confirming indexes 01-annual, 03-forecast and 04-summary immediately while 02-budget hits a retryable failure.
    confirm_btn.click()
    retry_btn = page.get_by_role('button', name='Retry failed')
    expect(retry_btn).to_be_visible(timeout=15000)
    expect(page.get_by_role('button', name='01-annual.pdf')).to_be_visible()
    expect(page.get_by_role('button', name='03-forecast.pdf')).to_be_visible()
    expect(page.get_by_role('button', name='04-summary.pdf')).to_be_visible()
    expect(page.get_by_text('1 failed:', exact=False)).to_be_visible()
    expect(page.locator('body')).not_to_contain_text(CREDS['secret_access_key'])
    expect(page.locator('body')).not_to_contain_text(CREDS['access_key_id'])

    if shots:
        page.screenshot(path=str(Path(shots) / 's3-partial-retry.png'))

    # Retrying failed files finishes 02-budget.pdf without re-downloading ready files.
    gets_before_retry = srv.get_calls
    retry_btn.click()
    expect(retry_btn).to_be_hidden(timeout=15000)
    expect(page.get_by_role('button', name='02-budget.pdf')).to_be_visible(timeout=15000)
    expect(page.get_by_text('4 of 4 processed', exact=False)).to_be_visible(timeout=15000)
    assert srv.get_calls == gets_before_retry + 1

    owner = service.session(app())
    scan, = owner.library().scans
    wait_until(lambda: scan.collection not in service._tasks, page, timeout=15000)
    assert scan.remote.kind == 's3' and scan.remote.seconds == 86400

    # Edit connection keeps destination fields locked without echoing bucket, prefix or secrets,
    # and completing an edit updates the schedule and rotates credentials without re-downloading unchanged files.
    page.get_by_role('button', name='Edit connection').click()
    expect(bucket).to_be_disabled()
    expect(prefix).to_be_disabled()
    expect(filters).to_be_disabled()
    expect(bucket).to_have_value('')
    expect(prefix).to_have_value('')
    expect(access_key).to_have_value('')
    expect(secret_key).to_have_value('')
    expect(page.get_by_text('Leave credentials blank', exact=False)).to_be_visible()

    gets_before_edit = srv.get_calls
    srv.requests.clear()
    access_key.fill('AKIAUIROTATED123')
    secret_key.fill('ui-rotated-secret-value')
    page.get_by_role('combobox', name='Sync schedule').click()
    page.get_by_role('option', name='Hourly').click()
    test_btn.click()
    expect(page.get_by_text('Estimated transfer:', exact=False)).to_be_visible(timeout=10000)
    expect(save_btn).to_be_enabled()
    save_btn.click()
    expect(save_btn).to_be_hidden(timeout=10000)

    wait_until(
        lambda: (scans := owner.library().scans) and scans[0].remote.seconds == 3600 and scans[0].collection not in service._tasks,
        page, timeout=15000,
    )
    assert srv.get_calls == gets_before_edit
    assert any('AKIAUIROTATED123' in h.get('authorization', '') for _, _, h in srv.requests)
    expect(page.locator('body')).not_to_contain_text('ui-rotated-secret-value')
    expect(page.locator('body')).not_to_contain_text('AKIAUIROTATED123')
