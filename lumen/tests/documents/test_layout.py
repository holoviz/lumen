"""Layout fixtures use text matrices and drawing commands as independent references."""

import asyncio
import json
import os

from difflib import SequenceMatcher
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lumen.documents import DocumentError, DocumentLibrary, worker
from lumen.documents.index import PassageIndex
from lumen.documents.library import pdf_pages
from lumen.documents.policy import Access, Policy
from lumen.documents.retrieval import IndexedLibrary, Search
from lumen.documents.store import SQLiteStore
from lumen.tests.documents.test_pdf import make_pdf

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='Requires POSIX PDF workers')


def at(x, y, value):
    return f'BT /F 12 Tf {x} {y} Td ({value}) Tj ET\n'.encode('cp1252')


def iou(actual, reference):
    x, y, x1, y1 = actual
    l, b, r, t = reference
    intersection = max(0, min(x1, r) - max(x, l)) * max(0, min(y1, t) - max(y, b))
    return intersection / ((x1 - x) * (y1 - y) + (r - l) * (t - b) - intersection)


def bounds(anchor):
    xs, ys = zip(*(point for quad in anchor.quads for point in quad))
    return min(xs), min(ys), max(xs), max(ys)


@pytest.fixture
def index(tmp_path):
    store = SQLiteStore(tmp_path, 'reports', lambda *_: Access('Alice', write=True))
    passages = PassageIndex(store)
    if not passages.available:
        pytest.skip('SQLite lacks FTS5')
    return passages


def publish(index, data, collection=None):
    def extract(stream, version):
        return pdf_pages(version, stream.read, worker.read_page, {}, lambda: None, worker.read_pages)

    return index.publish(
        index.store.prepare(collection or index.store.create_collection(Policy(assistant=True)), 'report'),
        BytesIO(data), title='Report', parser_profile=DocumentLibrary.parser_profile(), extract=extract,
    )


@pytest.mark.parametrize('right', [325, 360])
async def test_two_columns_restart_after_a_spanning_heading(right):
    content, expected = [], []
    for first, top in [(0, 700), (12, 380)]:
        title = f'Results for both regions in period {first}'
        content.append(at(205, top + 32, title))
        expected.extend(title.split())
        # Paint in row order, including a small baseline shift every other row.
        for i in range(12):
            content.extend((at(45, top - 20 * i, f'West{i + first}'),
                            at(right, top - 20 * i - i % 2, f'East{i + first}')))
        for column in ('West', 'East'):
            expected.extend(f'{column}{first + i}' for i in range(12))
    page = await worker.read_page(make_pdf(b''.join(content)), 'doc', 'v', 'e', 1)
    assert SequenceMatcher(None, expected, page.text.split()).ratio() >= .98
    assert len(page.quads) == len(page.text)
    assert page.resolve('East15').quads[0][0][0] == pytest.approx(right, abs=1.5)


def test_rotated_shifted_page_indexes_each_occurrence_in_original_space(index):
    content = b''.join(at(x, y, word) for x, y, word in [
        (50, 580, 'West'), (300, 580, 'East'), (50, 550, '28.4'), (300, 550, '28.4'),
    ])
    version = publish(index, make_pdf(*([b''] * 7), content))
    page = index.read(version.document_id, 8)
    assert page.geometry.rotation == 90 and page.geometry.crop_box == (10, 30, 500, 720)
    assert page.text.split() == ['West', '28.4', 'East', '28.4']
    result = index.search('28.4')
    assert result.hits[0].page == 8
    matches, = result.offsets
    assert len(matches) == 2
    for (start, end), x in zip(matches, (50, 300)):
        assert page.text[start:end] == '28.4'
        anchor = page.resolve('28.4', start=start)
        # Helvetica at 12 pt: 3 digits at .556 em plus the .278 em decimal point.
        assert iou(bounds(anchor), (x, 550, x + 23.35, 558.6)) >= .85
    assert version.parser_profile.startswith('layout-v2:')


def test_running_bands_do_not_enter_matches_or_context(index, monkeypatch):
    data = make_pdf(*[
        at(40, 765, 'Quarterly Results') + at(40, 510, f'Sales {100 + n}') + at(285, 30, f'Internal | Page {n} of 6')
        for n in range(1, 7)
    ])
    parse = AsyncMock(wraps=worker._parse)
    monkeypatch.setattr(worker, '_parse', parse)
    version = publish(index, data)
    assert parse.await_count == 2  # Discover the page count, then read the next five in one worker.
    page = index.read(version.document_id, 2)
    assert [b.layout.kind if b.layout else None for b in page.blocks] == ['header', None, 'footer']
    assert page.resolve('Page 2 of 6').page == 2
    for query in ('Quarterly', '6', 'Page', 'Internal'):
        assert index.search(query).status == 'not_found'
    hit, = index.search('102').hits
    assert hit.quote.strip() == 'Sales 102'
    assert hit.start == page.text.index('Sales')


async def test_direct_search_folds_ligatures_but_returns_verbatim_offsets(tmp_path):
    # The PDF has both a page number and a body number. The glyph A maps to the ffi ligature.
    data = make_pdf(at(30, 500, 'oAce 83') + at(270, 20, 'Page 7'), unicode_a=b'FB03')
    (tmp_path / 'ligature.pdf').write_bytes(data)
    with DocumentLibrary.from_folder(tmp_path) as library:
        doc, = await library.list()
        page = await library.read(doc.document_id)
        assert not await Search('7', (doc.document_id,)).scan(library)
        hit, = await Search('OFFICE', (doc.document_id,)).scan(library)
        assert hit.quote == page.text[hit.start:hit.end]
        assert hit.quote.strip().casefold() == 'office 83'
        assert hit == page.resolve(hit.quote, start=hit.start)


@pytest.mark.parametrize('drawing', [
    b'q 200 0 0 130 45 510 cm BI /W 1 /H 1 /BPC 8 /CS /RGB ID \xff\x00\x00 EI Q\n',
    b'45 510 200 130 re S\n',
])
async def test_caption_locator_survives_indexing_and_citation(index, drawing):
    from lumen.agent.documents import DocumentTurn

    caption = 'Figure 2. Seasonal rainfall'
    data = make_pdf(at(50, 600, 'Abstract'), drawing + b'330 510 160 110 re S\n' +
                    at(45, 490, caption) + at(45, 440, 'Other evidence 81'))
    version = await asyncio.to_thread(publish, index, data)
    with IndexedLibrary(index) as library:
        hit, = await Search('rainfall', (version.document_id,)).scan(library)
        assert (hit.page, hit.quote) == (2, caption)
        assert iou(hit.figure.region, (45, 510, 245, 640)) >= .85
        assert hit.figure.kind == 'caption'
        assert bounds(hit)[3] < 510  # Quote quads still point at the caption.
        turn = DocumentTurn(SimpleNamespace(library=library), SimpleNamespace(context_window=16384), 'rainfall')
        await turn.listing()
        row, = turn.deliver([hit])['passages']
        assert row['evidence'] == 'caption_only' and row['figure_region'] == hit.figure.region
        citation = turn.evidence[row['marker']]
        assert citation.figure == hit.figure and await citation.verify(library)
        body, = await Search('81', (version.document_id,)).scan(library)
        assert body.figure is None and 'rainfall' not in body.quote


@pytest.mark.parametrize('drawing', [b'', b'55 680 180 80 re S\n', b'55 510 180 90 re S 55 370 180 100 re S\n'])
async def test_unpaired_caption_never_claims_a_region(drawing):
    data = make_pdf(drawing + at(55, 490, 'Fig. 3: Forecast'))
    page = await worker.read_page(data, 'doc', 'v', 'e', 1)
    caption = page.resolve('Forecast')
    assert caption.figure.kind == 'caption' and caption.figure.region is None


@pytest.mark.parametrize('prose', ['As Figure 2 illustrates, sales rose.', 'Figure 2 shows sales growth.'])
async def test_diagram_without_caption_does_not_promote_prose(prose):
    data = make_pdf(b'45 510 200 130 re S\n' + at(45, 490, prose))
    page = await worker.read_page(data, 'doc', 'v', 'e', 1)
    assert not page.layout and page.resolve('sales').figure is None


async def test_supplied_table_boundary_keeps_rows_between_column_groups():
    words = 'a b c d first second third fourth e f g h'.split()
    data = make_pdf(b''.join(at(45 if i % 2 == 0 else 340, 650 - i // 2 * 30, word)
                             for i, word in enumerate(words)))
    table = (30, 550, 500, 610)
    page = await worker.read_page(data, 'doc', 'v', 'e', 1, table_regions=[table])
    assert page.text.split() == 'a c b d first second third fourth e g f h'.split()
    assert [b.text.strip() for b in page.blocks if b.layout and b.layout.region == table] == words[4:8]


async def test_batch_keeps_the_single_worker_output_limit(monkeypatch):
    data = make_pdf(at(50, 500, 'First'), at(50, 500, 'Second'))
    payload = await worker._run(data, 2)
    monkeypatch.setattr(worker, '_MAX_OUTPUT', len(payload))
    pages = await worker.read_pages(data, 'doc', 'v', 'e', [1, 2])
    assert [p.text for p in pages] == ['First', 'Second']
    monkeypatch.setattr(worker, '_MAX_OUTPUT', 10)
    with pytest.raises(DocumentError) as error:
        await worker.read_pages(data, 'doc', 'v', 'e', [1, 2])
    assert error.value.code == 'output_limit'


def test_bad_unicode_in_a_batch_never_replaces_active_evidence(index):
    collection = index.store.create_collection(Policy(assistant=True))
    old = publish(index, make_pdf(at(30, 600, 'previous')), collection)
    replacement = make_pdf(at(30, 600, 'B'), at(30, 600, 'B'), at(30, 600, 'AB'), unicode_a=b'0000')
    with pytest.raises(DocumentError) as error:
        publish(index, replacement, collection)
    assert error.value.code == 'unmappable'
    assert index.search('previous').hits[0].version == old.version
    assert not index.search('B').hits


@pytest.mark.parametrize('layout', [
    [[True, 1, 'caption', None]], [[0, 3, 'header', None]], [[0, 1, 'unknown', None]],
    [[0, 1, 'caption', [5, 0, 2, 4]]], [[0, 1, 'header', None], [0, 1, 'footer', None]],
])
def test_untrusted_layout_requires_ordered_offsets_and_valid_boxes(layout):
    def decode(spans):
        payload = json.dumps(dict(text='a', boxes=[[0, 0, 1, 1]], status='ok', page_count=1, rotation=0,
                                  user_unit=1, media_box=[0, 0, 100, 100], crop_box=[0, 0, 100, 100], layout=spans))
        return worker._decode(payload.encode(), 'doc', 'v', 'e', 1)

    assert decode([[0, 1, 'caption', None]]).resolve('a').figure.kind == 'caption'
    with pytest.raises(DocumentError) as error:
        decode(layout)
    assert error.value.code == 'corrupt'
