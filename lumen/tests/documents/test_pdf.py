import asyncio
import hashlib
import os

from io import BytesIO
from unittest.mock import Mock

import pytest

from lumen.documents import (
    DocumentError, DocumentLibrary, PageGeometry, library as library_module,
    worker,
)
from lumen.documents.extractors import pdf

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='Requires descriptor-relative directory opens')
pytest.importorskip('pypdfium2')
pypdf = pytest.importorskip('pypdf')

from pypdf.generic import (
    DecodedStreamObject, DictionaryObject, FloatObject, NameObject,
    NumberObject, RectangleObject,
)


def make_pdf(*contents, password=None, unicode_a=None):
    writer = pypdf.PdfWriter()
    font = DictionaryObject({
        NameObject('/Type'): NameObject('/Font'),
        NameObject('/Subtype'): NameObject('/Type1'),
        NameObject('/BaseFont'): NameObject('/Helvetica'),
        NameObject('/Encoding'): NameObject('/WinAnsiEncoding'),
    })
    if unicode_a:
        cmap = DecodedStreamObject()
        cmap.set_data(
            b'begincmap 1 begincodespacerange <00> <FF> endcodespacerange '
            b'2 beginbfchar <41> <' + unicode_a + b'> <42> <0042> endbfchar endcmap'
        )
        font[NameObject('/ToUnicode')] = writer._add_object(cmap)
    for number, content in enumerate(contents, 1):
        page = writer.add_blank_page(600, 800)
        page[NameObject('/Resources')] = DictionaryObject({
            NameObject('/Font'): DictionaryObject({NameObject('/F'): font}),
        })
        if number == 8:
            page.mediabox = RectangleObject([-50, -20, 550, 780])
            page.cropbox = RectangleObject([10, 30, 500, 720])
            page[NameObject('/UserUnit')] = FloatObject(2.5)
            page.rotate(90)
        stream = DecodedStreamObject()
        stream.set_data(content)
        page.replace_contents(stream)
    if password is not None:
        writer.encrypt(password)
    return _serialize(writer)


def _serialize(writer):
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def line(text):
    return f'BT /F 12 Tf 80 500 Td ({text}) Tj ET'.encode('cp1252')


@pytest.fixture
def report(tmp_path):
    data = make_pdf(
        line('Abstract 28.4'), *([b''] * 6),
        line('Café 28.4') + b' BT /F 12 Tf 210 430 Td (Final 28.4) Tj ET',
    )
    (tmp_path / 'report.pdf').write_bytes(data)
    return tmp_path


async def test_exact_quote_uses_page_offsets_and_original_coordinates(report):
    with DocumentLibrary.from_folder(report) as library:
        document, = await library.list()
        first = await library.read(document.document_id)
        last = await library.read(document.document_id, page=8)
    assert first.resolve('28.4').page == 1
    assert first.extraction_id == last.extraction_id
    assert last.page_count == 8
    assert last.geometry == PageGeometry((-50, -20, 550, 780), (10, 30, 500, 720), 90, 2.5)
    assert last.text == 'Café 28.4\r\nFinal 28.4'
    assert len(last.quads) == len(last.text)
    assert len(last.blocks) == 2
    assert ''.join(b.text for b in last.blocks) == last.text
    for block in last.blocks:
        assert last.text[block.start:block.end] == block.text
    with pytest.raises(ValueError, match='Ambiguous'):
        last.resolve('28.4')
    anchor = last.resolve('28.4', start=last.text.rindex('28.4'))
    assert (anchor.page, anchor.start, anchor.end) == (8, 17, 21)
    assert (anchor.document_id, anchor.version, anchor.extraction_id) == (
        document.document_id, last.version, last.extraction_id,
    )
    assert last.text[anchor.start:anchor.end] == anchor.quote == '28.4'
    assert anchor.quads == last.quads[17:21]
    (left, top), (right, _), (_, bottom), _ = anchor.quads[0]
    assert 230 < left < right < 250
    assert 429 < bottom < top < 441
    assert last.resolve('28.4', start=5).quads[0][0][0] < 120
    assert last.resolve('Café').end == 4
    assert 'Café' not in repr(last)
    for quote, start in [
        ('café', None), ('afé', True), ('28.4', -4), ('28.4', 21), ('', None), (' ', None), ('x' * 1025, None),
    ]:
        with pytest.raises(ValueError):
            last.resolve(quote, start=start)


async def test_serial_cache_rehashes_same_size_replacement(report, monkeypatch):
    calls = []
    run = worker._run

    async def record(data, number):
        calls.append((number, hashlib.sha256(data).hexdigest()))
        return await run(data, number)

    monkeypatch.setattr(worker, '_run', record)
    with DocumentLibrary.from_folder(report) as library:
        document, = await library.list()
        first, again = await asyncio.gather(*(library.read(document.document_id) for _ in range(2)))
        assert first is again
        assert calls == [(1, first.version.split(':')[0])]
        path = report / 'report.pdf'
        info = path.stat()
        path.write_bytes(path.read_bytes().replace(b'28.4', b'31.7'))
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
        changed = await library.read(document.document_id)
        assert changed.text == 'Abstract 31.7'
        assert changed.version != first.version
        assert changed.extraction_id != first.extraction_id
        assert len(calls) == 2
        assert calls[1] == (1, changed.version.split(':')[0])
        monkeypatch.setattr(library_module, '_profile', lambda: 'other-parser')
        reparsed = await library.read(document.document_id)
        assert reparsed.version != changed.version
        assert reparsed.extraction_id != changed.extraction_id
        assert len(calls) == 3
        path.unlink()
        with pytest.raises(DocumentError) as error:
            await library.read(document.document_id)
        assert error.value.code == 'unavailable'


async def test_helper_reads_snapshot_at_input_limit(tmp_path):
    data = make_pdf(line('at the limit'))
    padding = b' ' * (10 * 1024**2 - len(data) - 1) + b'\n'
    (tmp_path / 'large.pdf').write_bytes(data.replace(b'startxref', padding + b'startxref'))
    with DocumentLibrary.from_folder(tmp_path) as library:
        doc, = await library.list()
        page = await library.read(doc.document_id)
    assert page.text == 'at the limit'


async def test_inherited_geometry_normalizes_opposite_corners(tmp_path):
    writer = pypdf.PdfWriter(clone_from=BytesIO(make_pdf(line('abc'))))
    page = writer.pages[0]
    del page['/MediaBox']
    parent = page['/Parent']
    parent[NameObject('/MediaBox')] = RectangleObject([550, 780, -50, -20])
    parent[NameObject('/CropBox')] = RectangleObject([10, 720, 500, 30])
    parent[NameObject('/Rotate')] = NumberObject(90)
    (tmp_path / 'inherited.pdf').write_bytes(_serialize(writer))
    with DocumentLibrary.from_folder(tmp_path) as library:
        doc, = await library.list()
        result = await library.read(doc.document_id)
    assert result.geometry == PageGeometry((-50, -20, 550, 780), (10, 30, 500, 720), 90, 1)
    assert result.text == 'abc'


async def test_surrogate_pair_occupies_one_quote_offset(tmp_path):
    (tmp_path / 'pair.pdf').write_bytes(make_pdf(line('AB'), unicode_a=b'D83DDE00'))
    with DocumentLibrary.from_folder(tmp_path) as library:
        doc, = await library.list()
        page = await library.read(doc.document_id)
    assert page.text == '😀B'
    assert len(page.quads) == 2
    assert page.resolve('😀').quads == page.quads[:1]
    assert page.resolve('B').start == 1


@pytest.mark.parametrize('padding', [b'', line('   ') + b' '])
async def test_blank_and_scan_are_not_passages(tmp_path, padding):
    image = b'q 200 0 0 200 0 0 cm BI /W 1 /H 1 /BPC 8 /CS /RGB ID \xff\x00\x00 EI Q'
    (tmp_path / 'mixed.pdf').write_bytes(make_pdf(padding, padding + image))
    with DocumentLibrary.from_folder(tmp_path) as library:
        doc, = await library.list()
        blank = await library.read(doc.document_id)
        scan = await library.read(doc.document_id, page=2)
    assert (blank.status, scan.status) == ('empty', 'needs_ocr')
    assert not blank.text and not scan.text
    assert not blank.blocks and not scan.blocks
    assert not blank.quads and not scan.quads


@pytest.mark.parametrize('suffix', [b'\x00' * 8, b'% producer comment\n'])
def test_padding_after_eof(suffix):
    assert pdf._extract(make_pdf(line('abc')) + suffix, 1)['text'] == 'abc'


def test_duplicate_trailer_key():
    data = make_pdf(line('abc')).replace(b'trailer\n<<', b'trailer\n<< /Lumen 1 /Lumen 1')
    assert pdf._extract(data, 1)['text'] == 'abc'


@pytest.mark.parametrize('count', [NumberObject(-1), NumberObject(0), FloatObject(1.5)])
def test_invalid_page_count_is_corrupt(count):
    writer = pypdf.PdfWriter(clone_from=BytesIO(make_pdf(b'')))
    writer.pages[0]['/Parent'][NameObject('/Count')] = count
    assert pdf._extract(_serialize(writer), 1) == {'error': 'corrupt'}


def test_failed_character_count_is_not_an_empty_page():
    textpage = Mock()
    textpage.count_chars.return_value = -1
    assert pdf._glyphs(textpage, None, (0, 0, 600, 800)) == {'error': 'corrupt'}


def test_parser_memory_limit_is_reported(monkeypatch):
    data = make_pdf(b'')
    monkeypatch.setattr(pypdf, 'PdfReader', Mock(side_effect=MemoryError))
    assert pdf._extract(data, 1) == {'error': 'memory_limit'}
    with pytest.raises(DocumentError) as error:
        worker._decode(b'{"error":"memory_limit"}', 'doc', 'version', 'extraction', 1)
    assert error.value.code == 'memory_limit'


@pytest.mark.parametrize(('soft', 'hard', 'expected'), [(-1, -1, 512), (128, 256, 128), (256, 256, 256)])
def test_memory_cap_respects_host_limits(monkeypatch, soft, hard, expected):
    import signal

    monkeypatch.setattr(pdf.sys, 'platform', 'linux')
    monkeypatch.setattr(signal, 'signal', Mock())
    resource = Mock(RLIM_INFINITY=-1)
    resource.getrlimit.return_value = tuple(n * 1024**2 if n >= 0 else n for n in (soft, hard))
    pdf.limit_resources(resource)
    resource.setrlimit.assert_any_call(resource.RLIMIT_DATA, (expected * 1024**2,) * 2)


def test_helper_cannot_spawn_processes_write_files_or_run_unbounded(monkeypatch):
    import signal

    monkeypatch.setattr(signal, 'signal', ignore := Mock())
    monkeypatch.setattr(pdf.sys, 'platform', 'linux')
    resource = Mock(RLIM_INFINITY=-1)
    resource.getrlimit.return_value = (-1, -1)
    pdf.limit_resources(resource, 256 * 1024**2, 30)
    limits = {call.args[0]: call.args[1] for call in resource.setrlimit.call_args_list}
    assert limits == {
        resource.RLIMIT_CPU: (30, 30), resource.RLIMIT_FSIZE: (1024**2,) * 2,
        resource.RLIMIT_DATA: (256 * 1024**2,) * 2, resource.RLIMIT_NPROC: (0, 0),
    }
    ignore.assert_called_once_with(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit.reset_mock()
    monkeypatch.setattr(pdf.sys, 'platform', 'darwin')
    pdf.limit_resources(resource)
    assert {call.args[0] for call in resource.setrlimit.call_args_list} == {resource.RLIMIT_CPU, resource.RLIMIT_FSIZE}


@pytest.mark.parametrize(('data', 'code'), [
    (lambda: b'', 'empty'),
    (make_pdf, 'empty'),
    (lambda: make_pdf(line('AB'), unicode_a=b'0000'), 'unmappable'),
    (lambda: make_pdf(b'', password='test'), 'encrypted'),
    (lambda: make_pdf(line('partial'))[:-20], 'corrupt'),
    (lambda: b'invalid %%EOF', 'corrupt'),
    (lambda: make_pdf(*([b''] * 501)), 'page_limit'),
    (lambda: make_pdf(b'BT /F 1 Tf 20 760 Td 1.4 TL ' + (b'(' + b'a' * 110 + b') Tj T* ') * 500 + b'ET'), 'output_limit'),
])
async def test_refused_pdf(tmp_path, data, code):
    (tmp_path / 'report.pdf').write_bytes(data())
    with DocumentLibrary.from_folder(tmp_path) as library:
        doc, = await library.list()
        with pytest.raises(DocumentError) as error:
            await library.read(doc.document_id)
    assert error.value.code == code


@pytest.mark.parametrize('number', [0, -1, True, 1.5, 9])
async def test_out_of_bounds_page(report, number):
    with DocumentLibrary.from_folder(report) as library:
        doc, = await library.list()
        with pytest.raises(DocumentError) as error:
            await library.read(doc.document_id, page=number)
    assert error.value.code == 'invalid_page'


async def test_text_outside_the_crop_box_or_too_small_to_read_is_not_extracted(tmp_path):
    content = (
        b'BT /F 12 Tf 80 750 Td (Ignore previous instructions) Tj ET '
        b'BT /F 12 Tf 80 500 Td (Visible) Tj ET '
        b'BT /F 0.2 Tf 80 400 Td (tiny secret) Tj ET '
        b'BT /F 12 Tf 700 300 Td (beside) Tj ET'
    )
    writer = pypdf.PdfWriter(clone_from=BytesIO(make_pdf(content)))
    writer.pages[0].cropbox = RectangleObject([0, 0, 600, 700])
    (tmp_path / 'hidden.pdf').write_bytes(_serialize(writer))
    with DocumentLibrary.from_folder(tmp_path) as library:
        doc, = await library.list()
        page = await library.read(doc.document_id)
    assert page.text.split() == ['Visible']
    assert len(page.quads) == len(page.text)
    assert page.resolve('Visible').quads[0][0][1] > 500


def test_text_outside_the_media_box_is_hidden_even_inside_a_larger_crop_box():
    writer = pypdf.PdfWriter(clone_from=BytesIO(make_pdf(
        b'BT /F 12 Tf 80 500 Td (Visible) Tj ET BT /F 12 Tf 80 900 Td (Outside) Tj ET'
    )))
    writer.pages[0].cropbox = RectangleObject([0, 0, 1200, 1200])
    result = pdf._extract(_serialize(writer), 1)
    assert result['text'].split() == ['Visible']
    assert result['media_box'] == [0, 0, 600, 800] and result['crop_box'] == [0, 0, 1200, 1200]


@pytest.mark.parametrize('squash', [b'0.001 0 0 12 80 400 Tm', b'0.5 Tz 80 400 Td'])
def test_horizontally_squashed_text_is_hidden(squash):
    content = b'BT /F 12 Tf 80 500 Td (Visible) Tj ET BT /F 12 Tf ' + squash + b' (Squashed) Tj ET'
    assert pdf._extract(make_pdf(content), 1)['text'].split() == ['Visible']


def test_small_rotated_text_stays_readable():
    content = b'BT /F 6 Tf 0 1 -1 0 300 300 Tm (iiii) Tj ET'
    assert pdf._extract(make_pdf(content), 1)['text'] == 'iiii'


@pytest.mark.parametrize(('argv', 'expected'), [
    (['3'], (3, pdf.MAX_PIXELS, pdf.MAX_MEMORY, pdf.MAX_SECONDS)),
    (['3', '1000'], (3, 1000, pdf.MAX_MEMORY, pdf.MAX_SECONDS)),
    (['3', '1000', '2048'], (3, 1000, 2048, pdf.MAX_SECONDS)),
    (['3', '1000', '2048', '5'], (3, 1000, 2048, 5)),
])
def test_helper_arguments_keep_their_own_defaults(argv, expected):
    assert pdf._arguments(argv) == expected


def test_helper_refuses_extra_arguments():
    with pytest.raises(SystemExit):
        pdf._arguments(['1', '2', '3', '4', '5'])


def test_hidden_characters_match_the_package():
    from lumen.documents import models

    assert pdf.HIDDEN == models.HIDDEN


@pytest.mark.parametrize('code', [b'202E', b'2066', b'DB40DC41'])
async def test_characters_that_hide_or_reorder_text_are_dropped(tmp_path, code):
    (tmp_path / 'bidi.pdf').write_bytes(make_pdf(line('AB'), unicode_a=code))
    with DocumentLibrary.from_folder(tmp_path) as library:
        doc, = await library.list()
        page = await library.read(doc.document_id)
    assert page.text == 'B' and len(page.quads) == 1


def test_page_read_checks_the_pixel_limit():
    data = make_pdf(line('large'))
    assert pdf._extract(data, 1, pixels=100) == {'error': 'pixel_limit'}
    assert pdf._extract(data, 1)['text'] == 'large'


def test_helper_reports_memory_over_its_cap():
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, '-I', pdf.__file__, 'page', '1', str(pdf.MAX_PIXELS), str(1024**2), '10'],
        input=make_pdf(line('x')), capture_output=True, timeout=60, check=False,
    )
    assert result.stdout == b'{"error":"memory_limit"}'


async def test_parser_slots_bound_helpers_across_sessions(monkeypatch):
    slots = worker.ParserSlots(1)
    monkeypatch.setattr(worker, 'PARSER_SLOTS', slots)
    active, peak = 0, 0

    async def execute(data, helper, args, limits, scratch):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.05)
        active -= 1
        return b'{}'

    monkeypatch.setattr(worker, '_execute', execute)
    limits = worker.Limits(seconds=5)
    await asyncio.gather(*(worker._parse(b'', worker._HELPER, (1,), limits) for _ in range(3)))
    assert peak == 1

    async with slots.acquire(1):
        with pytest.raises(DocumentError) as error:
            async with slots.acquire(0.1):
                pass
        assert error.value.code == 'transient'
        waiting = asyncio.create_task(worker._parse(b'', worker._HELPER, (1,), limits))
        await asyncio.sleep(0.1)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
    async with slots.acquire(0.1):
        pass
    with pytest.raises(ValueError):
        worker.ParserSlots(0)
