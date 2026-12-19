import asyncio
import hashlib
import os

from io import BytesIO

import pytest

from lumen.documents import (
    DocumentError, DocumentLibrary, PageGeometry, library as library_module,
    worker,
)

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='Requires descriptor-relative directory opens')
pytest.importorskip('pypdfium2')
pypdf = pytest.importorskip('pypdf')

from pypdf.generic import (
    DecodedStreamObject, DictionaryObject, FloatObject, NameObject,
    RectangleObject,
)


def make_pdf(*contents, password=None):
    writer = pypdf.PdfWriter()
    font = DictionaryObject({
        NameObject('/Type'): NameObject('/Font'),
        NameObject('/Subtype'): NameObject('/Type1'),
        NameObject('/BaseFont'): NameObject('/Helvetica'),
        NameObject('/Encoding'): NameObject('/WinAnsiEncoding'),
    })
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
    for quote, start in [('café', None), ('28.4', -4), ('28.4', 21), ('', None), (' ', None), ('x' * 1025, None)]:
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


async def test_blank_and_scan_are_not_passages(tmp_path):
    image = b'q 200 0 0 200 0 0 cm BI /W 1 /H 1 /BPC 8 /CS /RGB ID \xff\x00\x00 EI Q'
    (tmp_path / 'mixed.pdf').write_bytes(make_pdf(b'', image))
    with DocumentLibrary.from_folder(tmp_path) as library:
        doc, = await library.list()
        blank = await library.read(doc.document_id)
        scan = await library.read(doc.document_id, page=2)
    assert (blank.status, scan.status) == ('empty', 'needs_ocr')
    assert not blank.text and not scan.text
    assert not blank.blocks and not scan.blocks


@pytest.mark.parametrize(('data', 'code'), [
    (lambda: b'', 'empty'),
    (lambda: make_pdf(), 'empty'),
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
