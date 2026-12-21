"""Exercise the isolated rasterizer with a local TSV executable, no language downloads."""

import asyncio
import math
import os
import shutil
import sys

from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

pytest.importorskip('pypdfium2')
pytest.importorskip('pypdf')

from lumen.documents import (
    DocumentError, DocumentLibrary, PageGeometry, worker,
)
from lumen.documents.extractors import ocr
from lumen.documents.isolation import PodmanLauncher
from lumen.documents.policy import Policy
from lumen.documents.retrieval import IndexedLibrary
from lumen.documents.sync import SyncJob, run_ocr
from lumen.tests.documents._helpers import Folder, bounds, iou
from lumen.tests.documents.pdfs import (
    RectangleObject, _serialize, line, make_pdf, pypdf,
)

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='Requires POSIX parser helpers')

_IMAGE = b'q 600 0 0 800 0 0 cm BI /W 1 /H 1 /BPC 8 /CS /RGB ID \xff\x00\x00 EI Q'
_TSV = (
    'level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n'
    '1\t1\t0\t0\t0\t0\t0\t0\t2100\t1500\t-1\t\n'
    '5\t1\t1\t1\t1\t1\t300\t240\t300\t120\t94.5\tGlacier\n'
    '5\t1\t1\t1\t1\t2\t610\t240\t80\t120\t43\t28.4\n'
    '5\t1\t1\t1\t2\t1\t1380\t200\t100\t180\t95\tCover\n'
)


def mixed_pdf(*scans):
    pdf = pypdf.PdfWriter(clone_from=BytesIO(make_pdf(line('Native report'), b'', *scans)))
    for page in list(pdf.pages)[2:]:
        page.cropbox = RectangleObject([10, 30, 510, 730])
        page.rotate(90)
    return _serialize(pdf)


@pytest.fixture
def fake(tmp_path, monkeypatch):
    binary = tmp_path / 'tesseract'
    binary.write_text(
        f'#!{sys.executable} -I\nimport sys\n'
        'assert sys.argv[1:5] == ["stdin", "stdout", "-l", "eng"]\n'
        'assert sys.stdin.buffer.readline() == b"P5\\n"\n'
        'assert sys.stdin.buffer.readline() == b"2100 1500\\n"\n'
        'assert len(sys.stdin.buffer.read()) == 2100 * 1500 + 4\n'
        f'print({_TSV!r}, end="")\n'
    )
    binary.chmod(0o700)
    monkeypatch.setenv('PATH', f'{tmp_path}{os.pathsep}{os.environ["PATH"]}')
    return binary


@pytest.fixture
def sync(queue):
    folder = Folder()
    folder.put('report', mixed_pdf(_IMAGE + b' ' + line('Cover'), _IMAGE))
    return SyncJob(queue, queue.store.create_collection(Policy(assistant=True)), folder, trusted=True)


async def test_mixed_scan_is_searchable_and_citable_after_opt_in(sync, fake):
    from lumen.agent.documents import DocumentTurn

    assert (await sync.run()).partial
    doc, = sync.store.list()
    key = doc.document_id
    old = sync.store.resolve(key)
    assert [sync.index.read(key, n).status for n in range(1, 5)] == ['ok', 'empty', 'needs_ocr', 'needs_ocr']
    assert not sync.index.search('Glacier').hits
    assert sync.index.search('Cover').hits
    done = []
    current = await run_ocr(sync.index, key, old.version, 'eng', trusted=True, progress=done.append)
    assert done == [1, 2]
    assert old.extraction_id != current.extraction_id and 'eng' in current.parser_profile
    assert not sync.progress().partial
    assert (await sync.run()).unchanged == 1
    assert sync.store.resolve(key) == current
    assert sync.index.read(key, 1).text == 'Native report'
    assert sync.index.read(key, 2).status == 'empty'
    page = sync.index.read(key, 3)
    assert page.text == 'Cover\r\nGlacier 28.4'
    assert page.resolve('Cover').ocr_confidence is None
    assert page.resolve('28.4').ocr_confidence == 43
    assert page.resolve('Glacier').ocr_confidence == 94.5
    assert iou(bounds(page.resolve('Glacier')), (90, 130, 130, 230)) >= .85
    assert [page.text[w.start:w.end] for w in page.ocr_words] == ['Glacier', '28.4']
    hit = sync.index.search('Glacier').hits[0]
    library = IndexedLibrary(sync.index)
    access = SimpleNamespace(library=library, permits=lambda model: True, selection=None)
    turn = DocumentTurn(access, SimpleNamespace(context_window=16384), 'Glacier')
    await turn.listing()
    row, = turn.deliver([hit])['passages']
    assert row['ocr_min_confidence'] == 43 and 'OCR' in row['warning']
    citation = turn.evidence[row['marker']]
    assert citation.ocr_confidence == 43
    assert await citation.verify(library)
    assert not await replace(citation, ocr_confidence=100).verify(library)
    assert await DocumentLibrary(sync.store).read(key, 3) == page
    sync.connector.files.clear()
    sync.connector.items.clear()
    await sync.run()
    assert not sync.store.list()


@pytest.mark.parametrize('manual', [True, False], ids=['run_ocr', 'folder'])
@pytest.mark.parametrize('kind', ['blank', 'photo', 'native_title'])
async def test_no_new_words_on_one_page_preserves_the_rest(sync, fake, monkeypatch, manual, kind):
    scan = _IMAGE
    rows = _TSV.splitlines(keepends=True)
    empty = ''.join(rows[:2])
    if kind == 'blank':
        scan = scan.replace(b'\xff\x00\x00', b'\xff\xff\xff')
    elif kind == 'native_title':
        scan += b' ' + line('Cover')
        empty += rows[-1]
    sync.connector.put('report', mixed_pdf(_IMAGE, scan))

    recognize = ocr.recognize

    async def recognize_scan(data, page, language, launcher):
        if page.page == 4:
            return ocr._decode(page, empty.encode(), ocr.MAX_PIXELS)
        return await recognize(data, page, language, launcher)

    monkeypatch.setattr(ocr, 'recognize', recognize_scan)
    if manual:
        assert (await sync.run()).partial
        doc, = sync.store.list()
        old = sync.store.resolve(doc.document_id)
        await run_ocr(sync.index, doc.document_id, old.version, 'eng', trusted=True)
    else:
        sync = SyncJob(sync.queue, sync.collection, sync.connector, trusted=True, ocr_language='eng')
        assert (await sync.run()).ready == 1
    assert not sync.progress().partial
    hit, = sync.index.search('Glacier').hits
    assert hit.page == 3
    page = sync.index.read(hit.document_id, 4)
    assert page.ocr_reason is None and not page.ocr_words
    assert (page.status, page.text) == (('ok', 'Cover') if kind == 'native_title' else ('empty', ''))


async def test_manual_ocr_with_no_words_allows_retry(sync, monkeypatch):
    await sync.run()
    doc, = sync.store.list()
    old = sync.store.resolve(doc.document_id)

    async def empty(data, page, language, launcher):
        return ocr._decode(page, ''.join(_TSV.splitlines(keepends=True)[:2]).encode(), ocr.MAX_PIXELS)

    monkeypatch.setattr(ocr, 'recognize', empty)
    with pytest.raises(DocumentError, match='No new text'):
        await run_ocr(sync.index, doc.document_id, old.version, 'eng', trusted=True)
    assert sync.store.resolve(doc.document_id) == old


async def test_folder_stops_ocr_at_page_limit_but_publishes_all_pages(sync, fake, monkeypatch):
    monkeypatch.setattr(ocr, 'MAX_PAGES', 1)
    job = SyncJob(sync.queue, sync.collection, sync.connector, trusted=True, ocr_language='eng')
    progress = await job.run()
    assert progress.ready == 1 and progress.partial
    hit, = job.index.search('Glacier').hits
    assert hit.page == 3
    assert job.index.read(hit.document_id, 4).status == 'needs_ocr'
    assert job.index.search('Native').hits
    assert (await job.run()).unchanged == 1


async def test_collection_language_and_replacement_failure(sync, fake, monkeypatch):
    job = SyncJob(sync.queue, sync.collection, sync.connector, trusted=True, ocr_language='eng')
    assert (await job.run()).ready == 1
    assert (await job.run()).unchanged == 1
    old = job.index.search('Glacier').hits[0]
    sync.connector.put('report', mixed_pdf(_IMAGE), validator='changed')
    monkeypatch.setenv('PATH', '')
    assert (await job.run()).failed == 1
    assert job.index.search('Glacier').hits[0] == old


async def test_missing_language_and_quota_preserve_previous_index_for_retry(sync, fake, monkeypatch):
    await sync.run()
    old = sync.index.search('Native').hits[0]
    args = sync.index, old.document_id, old.version
    for language, code in [('fra', 'ocr_failed'), ('eng', 'page_limit'), ('eng', 'ocr_missing')]:
        with monkeypatch.context() as patch:
            if code == 'page_limit':
                patch.setattr(ocr, 'MAX_PAGES', 1)
            if code == 'ocr_missing':
                patch.setenv('PATH', '')
            with pytest.raises(DocumentError) as error:
                await run_ocr(*args, language, trusted=True)
            assert error.value.code == code
            assert sync.index.search('Native').hits[0] == old
    await run_ocr(*args, 'eng', trusted=True)
    assert sync.index.search('Glacier').hits


async def test_pixel_limit_is_checked_before_rendering(sync, fake, monkeypatch):
    await sync.run()
    old = sync.index.search('Native').hits[0]
    monkeypatch.setattr(ocr, 'MAX_PIXELS', 1_000_000)
    with pytest.raises(DocumentError) as error:
        await run_ocr(sync.index, old.document_id, old.version, 'eng', trusted=True)
    assert error.value.code == 'pixel_limit'
    assert sync.store.resolve(old.document_id).version == old.version


async def test_cancel_or_timeout_after_first_page_never_publishes(sync, monkeypatch):
    await sync.run()
    old = sync.index.search('Native').hits[0]
    args = sync.index, old.document_id, old.version, 'eng'
    started = asyncio.Event()
    loop = asyncio.get_running_loop()

    async def stalled(data, page, language, launcher):
        if page.page == 3:
            return ocr._decode(page, _TSV.encode(), ocr.MAX_PIXELS)
        loop.call_soon_threadsafe(started.set)
        await asyncio.Event().wait()

    monkeypatch.setattr(ocr, 'recognize', stalled)
    task = asyncio.create_task(run_ocr(*args, trusted=True))
    await asyncio.wait_for(started.wait(), 10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    monkeypatch.setattr(ocr, 'recognize', AsyncMock(side_effect=DocumentError('timeout', 'Timed out')))
    with pytest.raises(DocumentError, match='Timed out'):
        await run_ocr(*args, trusted=True)
    assert sync.index.search('Native').hits[0] == old
    assert not sync.index.search('Glacier').hits


async def test_revocation_fences_manual_publication(sync, fake):
    await sync.run()
    doc, = sync.store.list()
    old = sync.store.resolve(doc.document_id)

    def revoke(done):
        if done == 2:
            sync.store.set_policy(sync.collection, Policy())

    with pytest.raises(DocumentError):
        await run_ocr(sync.index, doc.document_id, old.version, 'eng', trusted=True, progress=revoke)
    assert sync.store.resolve(doc.document_id) == old
    sync.store.set_policy(sync.collection, Policy(assistant=True))
    assert not sync.index.search('Glacier').hits


@pytest.mark.parametrize('language', ['eng+fra', '-l', '../eng', 'eng\n', '', 'eng --help'])
def test_language_is_a_single_local_pack(sync, language):
    with pytest.raises(ValueError, match='language code'):
        SyncJob(sync.queue, sync.collection, sync.connector, trusted=True, ocr_language=language)


@pytest.mark.parametrize('replacement', [False, True])
async def test_broken_encoding_is_distinct_from_blank(sync, replacement):
    if replacement:
        assert (await sync.run()).ready == 1
    sync.connector.put('report', make_pdf(line('AB'), b'', line('B'), unicode_a=b'0000'), validator='changed')
    progress = await sync.run()
    assert progress.ready == 1 and progress.partial
    assert sync.index.search('B').hits
    doc, = sync.store.list()
    assert sync.index.read(doc.document_id).ocr_reason == 'encoding'
    assert sync.index.read(doc.document_id, 2).status == 'empty'


async def test_small_logo_does_not_trigger_ocr():
    logo = _IMAGE.replace(b'600 0 0 800', b'60 0 0 80')
    page = await worker.read_page(make_pdf(logo + b' ' + line('Summary')), 'doc', 'version', 'extract', 1)
    assert page.status == 'ok' and page.text == 'Summary'


@pytest.mark.parametrize('bad', ['nan', 'inf', '-1', '101', 'private error'])
async def test_hosted_worker_checks_untrusted_confidence_and_never_falls_back(bad, monkeypatch):
    data = mixed_pdf(_IMAGE)
    page = await worker.read_page(data, 'doc', 'version', 'extract', 3)
    handler = AsyncMock(return_value=_TSV.replace('94.5', bad).encode())
    monkeypatch.setattr(PodmanLauncher, '_run', handler)
    monkeypatch.setattr(worker, '_parse', AsyncMock(side_effect=AssertionError))
    with pytest.raises(DocumentError) as error:
        await ocr.recognize(data, page, 'eng', PodmanLauncher('a' * 64))
    assert error.value.code == 'ocr_failed'
    assert handler.await_args.args[1] == 'ocr'


@pytest.mark.parametrize('rotation', [0, 90, 180, 270])
def test_inverse_rotation_and_crop(rotation):
    geometry = PageGeometry((-25, -10, 800, 900), (10, 30, 510, 730), rotation, 1)
    w, h = (1500, 2100) if rotation % 180 == 0 else (2100, 1500)
    quad = geometry.raster_quad(w, h, (w/2-150, h/2-60, w/2+150, h/2+60))
    angle = math.radians(rotation)
    assert quad[0] == pytest.approx((260 - 50 * math.cos(angle) - 20 * math.sin(angle),
                                     380 - 50 * math.sin(angle) + 20 * math.cos(angle)))
    assert math.dist(quad[0], quad[1]) == pytest.approx(100)
    assert math.dist(quad[1], quad[2]) == pytest.approx(40)
    assert tuple((a + b)/2 for a, b in zip(quad[0], quad[2], strict=True)) == pytest.approx((260, 380))


@pytest.mark.skipif(not os.getenv('LUMEN_TEST_TESSERACT'), reason='Opt in with a local English Tesseract installation')
async def test_real_local_tesseract(sync, english_scan):
    assert shutil.which('tesseract')
    sync.connector.put('report', english_scan)
    job = SyncJob(sync.queue, sync.collection, sync.connector, trusted=True, ocr_language='eng')
    assert (await job.run()).ready == 1
    hit, = job.index.search('Glacier').hits
    assert hit.ocr_confidence > 0
