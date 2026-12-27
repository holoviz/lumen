"""Text evidence must survive staging, publication and later verification."""

import json
import os
import socket

from dataclasses import replace
from io import BytesIO
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from lumen.documents import DocumentError
from lumen.documents.connectors.local import LocalConnector
from lumen.documents.connectors.upload import UploadPolicy, UploadQueue
from lumen.documents.extractors.base import mime_type, profile_for, sections
from lumen.documents.extractors.text import MAX_BYTES, extract
from lumen.documents.index import PassageIndex
from lumen.documents.isolation import PodmanLauncher
from lumen.documents.models import Version
from lumen.documents.policy import Policy
from lumen.documents.retrieval import IndexedLibrary, Search
from lumen.documents.sync import SyncJob
from lumen.documents.text import TextEvidence
from lumen.tests.documents.test_sync import Folder

posix = pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')
MD = '''# Weekly report

## North

A [label](https://invalid.example) ![photo](https://invalid.example/img) <script>unseen()</script>

```html
<b>literal</b>
```

## North

Oﬃce: Café 28.4

| Area | Total |
| --- | ---: |
| West | 31.7 |
| East | 31.7 |
'''
HTML = '''<!doctype html><html><head><title>unseen</title></head><body>
<h1>Weekly report</h1><h2>North</h2><p>A <a href="https://invalid.example">label</a></p>
<script src="https://invalid.example">unseen()</script><p hidden>unseen</p>
<img src="https://invalid.example/img"><pre>&lt;b&gt;literal&lt;/b&gt;</pre>
<h2>North</h2><p>Oﬃce: Café 28.4</p>
<table><caption>Survey</caption><tr><th>Area</th><th>Total</th></tr>
<tr><td>West</td><td>31.7</td></tr><tr><td>East</td><td>31.7</td></tr></table></body></html>'''


def _read(name, data):
    profile = profile_for('local', mime_type(name))
    version = Version('document', 'version', 'extraction', profile)
    payload = extract(data, profile.rsplit(':', 1)[1])
    return list(sections(json.dumps(payload), version))


@pytest.mark.parametrize(('name', 'source'), [('a.MD', MD), ('a.HTML', HTML)])
def test_literal_structure_and_no_embedded_requests(name, source, monkeypatch):
    connect = Mock(side_effect=AssertionError('unexpected network request'))
    monkeypatch.setattr(socket.socket, 'connect', connect)
    blocks = _read(name, source.encode())
    connect.assert_not_called()
    text = ' '.join(s.text for s in blocks)
    assert 'label' in text and 'invalid.example' not in text and 'unseen' not in text
    headings = [s for s in blocks if s.text == 'North']
    assert len({s.locator for s in headings}) == 2
    assert all(s.headings == ('Weekly report', 'North') for s in headings)
    code, = [s for s in blocks if s.kind == 'code']
    assert code.text.strip() == '<b>literal</b>'
    if name == 'a.HTML':
        assert code.path == '/html/body/pre'
        assert blocks[-1].tables[0].caption_locator == blocks[-2].locator
        assert blocks[-2].text == 'Survey'
    else:
        assert code.lines == (7, 9)
        start, end = code.source_range
        assert source[start:end] == '```html\n<b>literal</b>\n```'


@pytest.mark.parametrize(('name', 'data', 'code'), [
    ('a.txt', b'\xff\xfe', 'encoding'), ('a.txt', b'\x00', 'corrupt'), ('a.md', b'  ', 'empty'),
    ('a.htm', b'<!ENTITY secret SYSTEM "file:///example"><p>&secret;</p>', 'corrupt'),
    ('a.htm', b'<table><tr><td><table></table></td></tr></table>', 'corrupt'),
    ('a.htm', b'<p>Intro</p>' + b'<div>' * 300 + b'truncated', 'corrupt'),
    ('a.markdown', b'x' * (MAX_BYTES + 1), 'limit'), ('a.txt', b'x' * 50_001, 'output_limit'),
])
def test_refusal_is_typed(name, data, code):
    with pytest.raises(DocumentError) as exc:
        _read(name, data)
    assert exc.value.code == code


@pytest.mark.parametrize('markup', [
    '<p><i><b>Revenue</i></b></p>', '<p>Revenue<div>Growth</div></p>', '</span><p>Revenue</p>',
    '<!DOCTYPE html SYSTEM "https://invalid.example"><p>Revenue</p>',
    '<!DOCTYPE HTML PUBLIC "-//W3C//DTD HTML 4.01//EN" "http://www.w3.org/TR/html4/strict.dtd"><p>Revenue</p>',
])
def test_html_recovers_visible_text(markup):
    assert _read('report.htm', markup.encode())[0].text == 'Revenue'


@pytest.mark.parametrize(('span', 'height', 'width'), [
    ('bad', 1, 1), ('-1', 1, 1), ('0', 1, 1), ('9999', 2, 256), ('9' * 5000, 2, 256),
])
def test_html_spans_are_bounded(span, height, width):
    html = f'<table><tr><td rowspan="{span}">A</td></tr><tr><td>B</td></tr></table>'
    block, = _read('report.htm', html.encode())
    assert block.tables[0].rows[0][0].rowspan == height
    html = f'<table><tr><td colspan="{span}">A</td></tr></table>'
    block, = _read('report.htm', html.encode())
    assert block.tables[0].rows[0][0].colspan == width


@pytest.mark.parametrize('payload', [
    b'{"sections":[],"sections":[["paragraph",0,1,1,"","ok",[],[]]]}',
    b'{"sections":[["table",0,1,1,"","",[[["A\\r",1,1],["B",1,1]]],[]]]}',
])
def test_host_rejects_ambiguous_parser_results(payload):
    version = Version('document', 'version', 'extraction', profile_for('local', 'text/html'))
    with pytest.raises(DocumentError) as exc:
        list(sections(payload, version))
    assert exc.value.code == 'corrupt'


def test_merged_cells_retain_native_columns():
    block, = _read('notes.html', b'''<table><tr><th colspan="2">Region</th></tr>
        <tr><td rowspan="2">North</td><td>23</td></tr><tr><td>42</td></tr></table>''')
    table, = block.tables
    assert table.rows[0][0].colspan == table.rows[1][0].rowspan == 2
    assert table.rows[2][0].column == 1
    assert 'merged_cells' in table.warnings


@posix
async def test_mime_only_sync_reparses_after_a_format_change(queue, monkeypatch):
    def no_pdf():
        raise DocumentError('missing_extra', 'No PDF dependencies')

    monkeypatch.setattr('lumen.documents.library._profile', no_pdf)
    folder = Folder()
    folder.put('report', b'# Results\n\nRevenue')
    item = folder.items['report'] = replace(folder.items['report'], label='Report', mime='text/markdown')
    job = SyncJob(queue, queue.store.create_collection(Policy(assistant=True)), folder, trusted=True)
    assert (await job.run()).ready == 1
    before, = job.index.search('revenue').hits
    assert before.headings == ('Results',)
    folder.items['report'] = replace(item, mime='text/plain')
    assert (await job.run()).ready == 1
    after, = job.index.search('revenue').hits
    assert not after.headings and before.extraction_id != after.extraction_id


def test_mime_only_connector_and_extension_aliases():
    assert mime_type('report', 'TEXT/HTML; charset=utf-8') == mime_type('report.HTM') == 'text/html'
    assert mime_type('notes.markdown', 'text/plain') == mime_type('notes.md') == 'text/markdown'
    assert mime_type('unknown.zip', 'application/octet-stream') is None


@posix
@pytest.mark.parametrize(('name', 'source'), [
    ('report.md', MD), ('report.html', HTML),
    ('export.htm', HTML.replace('<!doctype html>', '<?xml version="1.0" encoding="UTF-8"?>'
                                '<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.0 Strict//EN" '
                                '"http://www.w3.org/TR/xhtml1/DTD/xhtml1-strict.dtd">')),
])
async def test_sync_search_and_verify_native_cells(tmp_path, queue, name, source):
    root = tmp_path / 'reports'
    root.mkdir()
    path = root / name
    path.write_text(source, encoding='utf-8')
    collection = queue.store.create_collection(Policy(assistant=True))
    with LocalConnector(root) as folder:
        job = SyncJob(queue, collection, folder, trusted=True)
        assert (await job.run()).ready == 1
        assert (await job.run()).unchanged == 1
        doc, = queue.store.list()
        with IndexedLibrary(job.index) as library:
            result = await library.search('office cafe', (doc.document_id,))
            hit, = result.hits
            assert hit.quote == 'Oﬃce: Café 28.4'
            assert result.offsets == (((0, 4), (6, 10)),)
            assert not hasattr(hit, 'page')
            cells = await Search('31.7', (doc.document_id,)).scan(library)
            assert len(cells) == 2
            section = job.index.read(doc.document_id, cells[0].locator)
            table, = section.tables
            assert table.headers == ('Area', 'Total') and not table.pages
            for i, cell in enumerate(cells, 1):
                assert cell.cell == table.rows[i][1] and cell.candidate_id == table.candidate_id
                assert cell.cell.locator == section.locator and cell.cell.page is None
                assert section.text[cell.start:cell.end] == cell.quote == '31.7'
            citation = TextEvidence.from_anchor(cells[1], name)
            assert await citation.verify(library)
            assert not await replace(citation, start=cells[0].start, end=cells[0].end).verify(library)
            assert not await replace(citation, locator=hit.locator).verify(library)
            path.write_text('Replacement', encoding='utf-8')
            assert (await job.run()).ready == 1
            assert not await citation.verify(library)


@posix
def test_text_offsets(queue):
    raw = 'Café\r\n\u202eTotal: 42'
    data = ('Intro\r\n\r\n' + raw).encode()
    collection = queue.store.create_collection(Policy(assistant=True))
    index = PassageIndex(queue.store)
    index.publish(queue.store.prepare(collection, 'item'), BytesIO(data), title='Survey.txt',
                  parser_profile=profile_for('local', 'text/plain'),
                  extract=lambda stream, version: _read('Survey.txt', stream.read()))
    result = index.search('total')
    hit, = result.hits
    assert hit.locator == 'text:2' and hit.quote == 'Café\nTotal: 42'
    assert result.offsets == (((5, 10),),)
    block = index.read(hit.document_id, hit.locator)
    assert block.lines == (3, 4) and block.raw_text == raw
    start, end = block.source_range
    assert data.decode()[start:end] == raw
    a, b = block.raw_range(5, 10)
    assert raw[a:b] == 'Total'


@posix
@pytest.mark.parametrize(('name', 'source'), [('a.txt', 'Report'), ('a.md', MD), ('a.html', HTML)])
async def test_upload_uses_contained_text_reader(queue, name, source, monkeypatch):
    launcher = PodmanLauncher('a' * 64)
    parser = AsyncMock(side_effect=lambda data, operation, kind, *_: json.dumps(extract(data, kind)).encode())
    monkeypatch.setattr(PodmanLauncher, '_run', parser)
    uploads = UploadQueue(queue.store, launcher, UploadPolicy(), ())
    with queue.store.transaction(write=True) as db:
        uploads.initialize(db)
    receipt, = uploads.submit(uuid4().hex, [(name, source.encode())])
    assert receipt.job and await uploads.process()
    assert parser.await_args.args[1] == 'text'
    doc, = queue.store.list()
    assert doc.title == name
    assert queue.store.resolve(doc.document_id).parser_profile.startswith(launcher.profile + ':sections-')
