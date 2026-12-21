"""Layout fixtures use text matrices and drawing commands as independent references."""

import asyncio
import json
import os

from dataclasses import replace
from difflib import SequenceMatcher
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from lumen.documents import DocumentError, DocumentLibrary, worker
from lumen.documents.extractors import pdf
from lumen.documents.index import PassageIndex
from lumen.documents.library import pdf_pages
from lumen.documents.policy import Access, Policy
from lumen.documents.retrieval import IndexedLibrary, Search, ranked_passages
from lumen.documents.store import SQLiteStore
from lumen.tests.documents.test_pdf import _serialize, make_pdf, pypdf

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='Requires POSIX PDF workers')


def at(x, y, value, size=12):
    return f'BT /F {size} Tf {x} {y} Td ({value}) Tj ET\n'.encode('cp1252')


def iou(actual, reference):
    x, y, x1, y1 = actual
    l, b, r, t = reference
    intersection = max(0, min(x1, r) - max(x, l)) * max(0, min(y1, t) - max(y, b))
    return intersection / ((x1 - x) * (y1 - y) + (r - l) * (t - b) - intersection)


def bounds(anchor):
    xs, ys = zip(*(point for quad in anchor.quads for point in quad), strict=True)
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


def test_leading_generated_text_prevents_partial_reordering():
    textpage, raw = Mock(), Mock()
    textpage.count_chars.return_value = 2
    raw.FPDFText_GetUnicode.side_effect = map(ord, 'AB')
    raw.FPDFText_HasUnicodeMapError.return_value = False
    raw.FPDFText_IsGenerated.side_effect = [True, False]
    raw.FPDFText_GetTextObject.return_value = 1
    textpage.get_charbox.return_value = (1, 1, 2, 2)
    textpage.count_rects.return_value = 1
    textpage.get_rect.return_value = (1, 1, 2, 2)
    result = pdf._glyphs(textpage, raw, (0, 0, 600, 800))
    assert result['text'] == 'AB'
    assert not pdf._lines(textpage, result['runs'], result['text'], {}, 0)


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


@pytest.mark.parametrize(('angle', 'matrix', 'metric', 'figure', 'table'), [
    (90, '0 1 -1 0 600 0', (291.4, 45, 300, 68.35), (375, 45, 465, 245), (310, 40, 340, 545)),
    (180, '-1 0 0 -1 600 800', (531.65, 491.4, 555, 500), (355, 575, 555, 665), (55, 510, 560, 540)),
    (270, '0 -1 1 0 0 800', (300, 731.65, 308.6, 755), (135, 555, 225, 755), (260, 255, 290, 760)),
], ids=['90', '180', '270'])
async def test_rotated_columns_and_margins_keep_original_locators(angle, matrix, metric, figure, table):
    content = f'q {matrix} cm\n'.encode()
    for i, word in enumerate(('West', 'Rainfall', '28.4')):
        content += at(45, 360 - 30 * i, word) + at(480, 360 - 30 * i, f'East{i}')
    content += at(45, 270, 'Row') + at(480, 270, 'Value')
    content += b'45 135 200 90 re S\n' + at(45, 115, 'Figure 1 - Rainfall')
    content += at(45, 100, 'across our core areas.') + at(255, 20, 'Internal - 1') + b'Q'
    writer = pypdf.PdfWriter(clone_from=BytesIO(make_pdf(content, content.replace(b'Internal - 1', b'Internal - 2'))))
    for sheet in writer.pages:
        sheet.rotate(angle)
    page = await worker.read_page(_serialize(writer), 'doc', 'v', 'e', 1, table_regions=[table])
    assert page.text.splitlines() == [
        'West', 'Rainfall', '28.4', 'East0', 'East1', 'East2', 'Row', 'Value',
        'Figure 1 - Rainfall', 'across our core areas.', 'Internal - 1',
    ]
    assert [span.region for span in page.layout if span.kind == 'table'] == [table, table]
    assert iou(bounds(page.resolve('28.4')), metric) >= .85
    assert iou(page.resolve('Figure 1').figure.region, figure) >= .85
    assert page.resolve('core areas').figure == page.resolve('Figure 1').figure
    assert page.blocks[-1].layout.kind == 'footer'


def test_rotated_shifted_page_indexes_each_occurrence_in_original_space(index):
    content = b''.join(f'BT /F 12 Tf 0 1 -1 0 {x} {y} Tm ({word}) Tj ET\n'.encode() for x, y, word in [
        (50, 80, 'West'), (50, 490, 'East'), (80, 80, '28.4'), (80, 490, '28.4'),
    ])
    version = publish(index, make_pdf(*([b''] * 7), content))
    page = index.read(version.document_id, 8)
    assert page.geometry.rotation == 90 and page.geometry.crop_box == (10, 30, 500, 720)
    assert page.text.split() == ['West', '28.4', 'East', '28.4']
    result = index.search('28.4')
    assert result.hits[0].page == 8
    matches, = result.offsets
    assert len(matches) == 2
    for (start, end), y in zip(matches, (80, 490), strict=True):
        assert page.text[start:end] == '28.4'
        anchor = page.resolve('28.4', start=start)
        # Helvetica at 12 pt: 3 digits at .556 em plus the .278 em decimal point.
        assert iou(bounds(anchor), (71.4, y, 80, y + 23.35)) >= .85
    assert version.parser_profile.startswith('layout-v2:')


@pytest.mark.parametrize('title', ['Figure 1 - Sales', 'Figure 2 (left): Rainfall', 'Figure 2, Rainfall'])
async def test_adjacent_captions_are_separate_from_each_other_and_prose(title):
    data = make_pdf(at(40, 510, title) + at(40, 496, 'Figure 3. Forecast') + at(40, 456, 'Prose'))
    page = await worker.read_page(data, 'doc', 'v', 'e', 1)
    assert page.resolve(title).figure.kind == 'caption'
    assert [page.text[a:b] for a, b in page.search_ranges()] == [title, 'Figure 3. Forecast', 'Prose']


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


async def test_split_alternating_headers_and_numbered_footers_after_blank_cover():
    data = make_pdf(b'', *[
        at(40, 765, title) + at(500, 765, f'Page {n}') + at(40, 450, f'Body {n}') + at(40, 20, f'Internal | {n} of 5')
        for n, title in enumerate(['Profit', 'Loss'] * 2, 2)
    ])
    for page in await worker.read_pages(data, 'doc', 'v', 'e', [2, 3, 4, 5]):
        assert [page.text[a:b] for a, b in page.search_ranges()] == [f'Body {page.page}']
        assert [span.kind for span in page.layout] == ['header', 'header', 'footer']


@pytest.mark.parametrize('footer', ['Internal - {}', '{} | Internal', 'Internal {}/3', 'Internal Page {}'])
async def test_numbered_headings_remain_searchable_above_running_footers(footer):
    data = make_pdf(*[
        at(40, 740, f'Chapter {n}') + at(40, 20, footer.format(n)) for n in range(1, 4)
    ])
    for page in await worker.read_pages(data, 'doc', 'v', 'e', [1, 2, 3]):
        assert [page.text[a:b] for a, b in page.search_ranges()] == [f'Chapter {page.page}']


async def test_running_bands_before_a_blank_last_page():
    content = at(40, 765, 'Quarterly Report') + at(40, 500, 'Sales') + at(40, 30, 'Internal')
    data = make_pdf(content, content, b'')
    for page in await worker.read_pages(data, 'doc', 'v', 'e', [1, 2]):
        assert [span.kind for span in page.layout] == ['header', 'footer']
        assert [page.text[a:b] for a, b in page.search_ranges()] == ['Sales']


async def test_stale_chunk_cannot_reintroduce_a_footer():
    page = await worker.read_page(make_pdf(at(40, 20, 'Page 1')), 'doc', 'v', 'e', 1)
    row = dict(build='old', locator=1, start=0, end=len(page.text))
    result = ranked_passages([row], 'page', {'page'}, 1024, False, lambda row: page)
    assert not result.hits and result.status == 'partial'


async def test_standalone_year_is_searchable():
    page = await worker.read_page(make_pdf(at(40, 765, '2024')), 'doc', 'v', 'e', 1)
    assert list(page.search_ranges()) == [(0, 4)]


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
    b'10 30 1 5 re S\n' * 260 + b'q 200 0 0 130 45 510 cm BI /W 1 /H 1 /BPC 8 /CS /RGB ID \xff\x00\x00 EI Q\n',
    b'45 510 200 130 re S 65 520 30 70 re f 110 520 30 60 re f\n',
], ids=['raster-with-ticks', 'framed-bars'])
async def test_caption_locator_survives_indexing_and_citation(index, drawing):
    from lumen.agent.documents import (
        DOCUMENTS_KEY, DocumentTurn, quote_passage,
    )

    title, detail = 'Figure 2. Seasonal rainfall', 'in the northern basin: 81 mm'
    data = make_pdf(at(50, 600, 'Abstract'), drawing + b'330 510 160 110 re S\n' +
                    at(45, 490, title) + at(45, 476, detail) + at(45, 440, 'Other evidence 92'))
    version = await asyncio.to_thread(publish, index, data)
    with IndexedLibrary(index) as library:
        hit, = await Search('rainfall in', (version.document_id,)).scan(library)
        assert (hit.page, hit.quote) == (2, f'{title}\r\n{detail}')
        with DocumentLibrary(index.store) as unindexed:
            direct, = await Search('rainfall in', (version.document_id,), page=2).scan(unindexed)
        assert direct == hit
        assert iou(hit.figure.region, (45, 510, 245, 640)) >= .85
        assert hit.figure.kind == 'caption'
        assert bounds(hit)[3] < 510  # Quote quads still point at the caption.
        access = SimpleNamespace(library=library, permits=lambda model: True, selection=None)
        model = SimpleNamespace(context_window=16384)
        turn = DocumentTurn(access, model, 'rainfall')
        await turn.listing()
        row, = turn.deliver([hit])['passages']
        assert row['evidence'] == 'caption_only' and row['figure_region'] == hit.figure.region
        citation = turn.evidence[row['marker']]
        assert citation.figure == hit.figure and await citation.verify(library)
        followup = DocumentTurn(access, model, 'how much?')
        reissued, = (await followup.reissue([citation], 'rainfall'))['passages']
        ctx = Mock(run_id=followup.run_id, model=model)
        ctx.deps.document_turn = None
        ctx.deps.ops.editor.context = {DOCUMENTS_KEY: followup}
        narrowed, = (await quote_passage(ctx, reissued['marker'], '81 mm'))['passages']
        for item in (reissued, narrowed):
            assert item['evidence'] == 'caption_only' and item['figure_region'] == hit.figure.region
        body, = await Search('92', (version.document_id,)).scan(library)
        assert body.figure is None and 'rainfall' not in body.quote


@pytest.mark.parametrize(('lines', 'leading', 'size'), [
    (['Chart 2. Annual revenue', 'by region and quarter: 81 mm'], 14, 12),
    (['Figure 2. Seasonal rainfall', 'across our core areas.'], 14, 12),
    (['Figure 2. Seasonal rainfall', 'in the northern basin: 81 mm', 'recorded across stations'], 15, 12),
    (['Figure 2. Seasonal rainfall'], 12, 9),
], ids=['descenders', 'x-height', 'three-lines', 'larger-body-font'])
async def test_wrapped_caption_uses_font_size_not_ink_height(lines, leading, size):
    content = b'45 510 200 130 re S\n'
    y = 490
    for line in lines:
        content += at(45, y, line, size)
        y -= leading
    body = 'Sales rose in the east.'
    content += at(45, y if size == 9 else y - leading, body)
    page = await worker.read_page(make_pdf(content), 'doc', 'v', 'e', 1)
    caption = page.resolve(lines[0]).figure
    assert caption.kind == 'caption' and caption.region is not None
    assert page.resolve(lines[-1]).figure == caption
    assert page.resolve(body).figure is None
    assert [page.text[a:b] for a, b in page.search_ranges()] == ['\r\n'.join(lines), body]


@pytest.mark.parametrize(('caption', 'max_lines'), [
    (['Figure 1. Revenue by region in 2024.'], 1),
    (['Figure 1. How did revenue', 'vary by region?'], 2),
    (['Figure 1. Revenue doubled!'], 1),
    (['Figure 1. Revenue by region'], 3),
], ids=['period', 'wrapped-question', 'exclamation', 'unpunctuated'])
async def test_caption_does_not_absorb_a_column_of_same_style_prose(caption, max_lines):
    body = [f'Reported revenue was {100 + i}' for i in range(10)]
    content = b'45 510 200 130 re S\n' + b''.join(
        at(45, 490 - 14.5 * i, line, 11) for i, line in enumerate(caption + body)
    )
    page = await worker.read_page(make_pdf(content), 'doc', 'v', 'e', 1)
    figure = page.resolve(caption[0]).figure
    assert figure.region is not None and page.resolve(caption[-1]).figure == figure
    for line in body[max_lines - len(caption):]:
        assert page.resolve(line).figure is None
    title, prose = [page.text[a:b].splitlines() for a, b in page.search_ranges()]
    assert len(title) <= max_lines
    assert title + prose == caption + body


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


async def test_supplied_table_boundary_keeps_rows_between_column_groups(index):
    words = 'a b c d first second third fourth e f g h'.split()
    data = make_pdf(b''.join(at(45 if i % 2 == 0 else 340, 650 - i // 2 * 30, word)
                             for i, word in enumerate(words)))
    table = (30, 550, 500, 610)
    page = await worker.read_page(data, 'doc', 'v', 'e', 1, table_regions=[table])
    assert page.text.split() == 'a c b d first second third fourth e g f h'.split()
    assert [b.text.strip() for b in page.blocks if b.layout and b.layout.region == table] == words[4:8]
    direct, = await Search('first second', ('doc',)).scan(SimpleNamespace(read=AsyncMock(return_value=page)))
    assert direct.quote.split() == words[4:8]
    index.publish(
        index.store.prepare(index.store.create_collection(Policy(assistant=True)), 'report'), BytesIO(data),
        title='Report', parser_profile=DocumentLibrary.parser_profile(),
        extract=lambda stream, v: [replace(page, document_id=v.document_id, version=v.version, extraction_id=v.extraction_id)],
    )
    result = index.search('first second')
    indexed, = result.hits
    assert indexed.quote == direct.quote
    ((start, end),), = result.offsets
    assert page.text[start:end] == 'first\r\nsecond'


@pytest.mark.parametrize(('number', 'tables'), [(True, ()), (0, ()), (1, [(False, 0, 100, 100)])])
async def test_invalid_page_arguments_do_not_start_parser(monkeypatch, number, tables):
    parse = AsyncMock()
    monkeypatch.setattr(worker, '_parse', parse)
    with pytest.raises(ValueError):
        await worker.read_page(b'', 'doc', 'v', 'e', number, table_regions=tables)
    parse.assert_not_awaited()


async def test_table_reads_respect_output_limit(monkeypatch):
    monkeypatch.setattr(worker, '_MAX_OUTPUT', 10)
    with pytest.raises(DocumentError) as error:
        await worker.read_page(make_pdf(at(50, 500, 'First')), 'doc', 'v', 'e', 1, table_regions=[(0, 0, 100, 600)])
    assert error.value.code == 'output_limit'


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


def test_bad_unicode_in_a_batch_only_excludes_the_unreadable_page(index):
    collection = index.store.create_collection(Policy(assistant=True))
    old = publish(index, make_pdf(at(30, 600, 'previous')), collection)
    replacement = make_pdf(at(30, 600, 'B'), at(30, 600, 'B'), at(30, 600, 'AB'), unicode_a=b'0000')
    current = publish(index, replacement, collection)
    assert current.document_id == old.document_id and current.version != old.version
    assert not index.search('previous').hits
    assert {hit.page for hit in index.search('B').hits} == {1, 2}
    assert index.read(current.document_id, 3).ocr_reason == 'encoding'


@pytest.mark.parametrize('layout', [
    [[True, 1, 'caption', None]], [[0, 3, 'header', None]], [[0, 1, 'unknown', None]],
    [[0, 1, 'caption', [5, 0, 2, 4]]], [[0, 1, 'header', None], [0, 1, 'footer', None]],
    [[0, 1, 'table', None]], [[0, 1, 'header', [0, 0, 1, 1]]], [[0, 1, 'footer', [0, 0, 1, 1]]],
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
