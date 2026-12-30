"""Run OCR from Data against a local, gated TSV response."""

import asyncio
import os
import threading

from dataclasses import replace
from io import BytesIO
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

pytest.importorskip('pytest_playwright')

from panel.tests.util import serve_component
from playwright.sync_api import expect

from lumen.documents import DocumentError, PageGeometry, sync
from lumen.documents.extractors import ocr
from lumen.documents.index import PassageIndex
from lumen.documents.isolation import PodmanLauncher
from lumen.documents.models import Version
from lumen.tests.documents._helpers import page as pdf_page
from lumen.tests.flowdash._documents import app

pytestmark = [
    pytest.mark.skipif(os.name != 'posix', reason='Document storage requires POSIX'),
    pytest.mark.filterwarnings('ignore:reference already known'),
]


_TSV = (
    b'level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n'
    b'1\t1\t0\t0\t0\t0\t0\t0\t900\t600\t-1\t\n'
    b'5\t1\t1\t1\t1\t1\t30\t24\t340\t60\t95\tRevenue\n'
    b'5\t1\t1\t1\t1\t2\t380\t24\t170\t60\t63\t28.4%\n'
)


def _scan(version, number=1, count=1):
    geometry = PageGeometry((0, 0, 300, 200), (0, 0, 300, 200), 0, 1)
    return replace(pdf_page(version, '', number, count), status='needs_ocr', ocr_reason='image', geometry=geometry)


def test_ocr_progress_and_provenance(page, reports, monkeypatch):
    routes, _, service = reports
    owner = service.session(app())
    index = PassageIndex(owner._store)
    collection = owner.create_collection()
    gate = threading.Event()
    # The gated page two must not start before page one reports its diagnostic, so recognise one page at a time.
    monkeypatch.setattr(sync.os, 'cpu_count', lambda: 1)

    def extract(stream, version):
        for number in (1, 2):
            yield _scan(version, number, 2)

    attempts = []

    async def tsv(self, data, operation, number, language, *args):
        assert (operation, language, data) == ('ocr', 'eng', b'scan')
        if number == 1:
            attempts.append(language)
            if len(attempts) == 1:
                raise DocumentError('ocr_missing', 'Untrusted diagnostic')
        if number == 2:
            if len(attempts) == 2:
                await asyncio.Event().wait()
            assert await asyncio.to_thread(gate.wait, 30)
        return _TSV

    monkeypatch.setattr(PodmanLauncher, '_run', tsv)
    index.publish(owner._store.prepare(collection, 'scan'), BytesIO(b'scan'), title='Quarterly report.pdf',
                  parser_profile=service._config.launcher.profile, extract=extract)
    page.set_viewport_size({'width': 1400, 'height': 850})
    serve_component(page, routes, suffix='/data/documents', subpaths=True)
    page.get_by_role('button', name='Quarterly report.pdf').click(timeout=15000)
    run = page.get_by_role('button', name='Run OCR')
    expect(page.get_by_text('Scanned image · Needs OCR')).to_be_visible()
    expect(page.get_by_text('2 pages · Local Tesseract')).to_be_visible()
    if screenshots := os.getenv('LUMEN_OCR_SCREENSHOTS'):
        page.screenshot(path=Path(screenshots) / 'DX28-needs-ocr.png')
    try:
        run.click()
        expect(page.get_by_text('Install Tesseract', exact=False)).to_be_visible()
        expect(page.get_by_text('Untrusted diagnostic')).to_have_count(0)
        run.click()
        progress = page.get_by_text('Running OCR · 1 of 2 pages')
        expect(progress).to_be_visible(timeout=10000)
        page.get_by_role('button', name='Cancel OCR').click()
        expect(page.get_by_text('OCR cancelled.', exact=False)).to_be_visible()
        expect(page.get_by_text('Scanned image · Needs OCR')).to_be_visible()
        run.click()
        expect(progress).to_be_visible(timeout=10000)
    finally:
        gate.set()
    expect(page.get_by_text('Revenue 28.4%', exact=True)).to_be_visible(timeout=10000)
    expect(page.get_by_text('OCR · Lowest word confidence 63/100', exact=False)).to_be_visible()
    expect(run).to_be_hidden()
    if screenshots:
        page.screenshot(path=Path(screenshots) / 'DX28-preview.png')
    page.get_by_role('button', name='Back to documents').click()
    expect(page.get_by_text('1 ready', exact=False)).to_be_visible()


@pytest.mark.parametrize('automatic', [False, True])
def test_oversized_scan_shows_split_instead_of_running_ocr(page, reports, monkeypatch, automatic):
    routes, _, _ = reports
    monkeypatch.setattr(ocr, 'MAX_PAGES', 1)

    async def scan(self, data, doc, version, extraction, number):
        return _scan(Version(doc, version, extraction, self.profile), number, 2)

    async def recognize(self, data, operation, number, language, *args):
        assert number == 1
        return _TSV

    monkeypatch.setattr(PodmanLauncher, 'validate', AsyncMock(return_value=2))
    monkeypatch.setattr(PodmanLauncher, 'read_page', scan)
    monkeypatch.setattr(PodmanLauncher, '_run', recognize)
    serve_component(page, routes, suffix='/data/documents', subpaths=True)
    page.get_by_role('button', name='Connect folder').click(timeout=15000)
    page.get_by_role('textbox', name='Filename globs').fill('Annual*.pdf')
    if automatic:
        page.get_by_role('checkbox', name='Run local OCR on scans during sync').check()
    page.get_by_role('button', name='Start sync').click()
    expect(page.get_by_text('1 need OCR', exact=False)).to_be_visible(timeout=10000)
    page.get_by_role('button', name='Annual report.pdf').click()
    expect(page.get_by_role('button', name='Run OCR')).to_be_disabled()
    expect(page.get_by_text('Split the PDF', exact=False)).to_be_visible()
    if automatic:
        expect(page.get_by_text('Revenue 28.4%', exact=True)).to_be_visible()


def test_opt_in_is_per_folder(page, reports, monkeypatch):
    routes, _, _ = reports
    languages = []

    async def scan(self, data, doc, version, extraction, number):
        return _scan(Version(doc, version, extraction, self.profile))

    async def recognize(self, data, operation, number, language, *args):
        languages.append(language)
        return _TSV

    monkeypatch.setattr(PodmanLauncher, 'read_page', scan)
    monkeypatch.setattr(PodmanLauncher, '_run', recognize)
    serve_component(page, routes, suffix='/data/documents', subpaths=True)
    connect = page.get_by_role('button', name='Connect folder')
    connect.click(timeout=15000)
    page.get_by_role('textbox', name='Filename globs').fill('Annual*.pdf')
    opt_in = page.get_by_role('checkbox', name='Run local OCR on scans during sync')
    expect(opt_in).not_to_be_checked()
    opt_in.check()
    page.get_by_role('combobox', name='OCR language').click()
    page.get_by_role('option', name='French').click()
    page.get_by_role('button', name='Start sync').click()
    expect(page.get_by_text('1 ready', exact=False)).to_be_visible(timeout=10000)
    expect(page.get_by_text('Local OCR (fra)', exact=False)).to_be_visible()
    assert languages == ['fra']
    connect.click()
    expect(opt_in).not_to_be_checked()
