"""Build small PDFs in memory for document tests and offline evals."""

from io import BytesIO

import pypdf

from pypdf.generic import (
    DecodedStreamObject, DictionaryObject, FloatObject, NameObject,
    RectangleObject,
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
