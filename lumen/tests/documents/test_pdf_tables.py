"""Generated PDF tables with drawing coordinates independent of the reader."""

import json
import os
import sys

from dataclasses import FrozenInstanceError, replace
from decimal import Decimal
from importlib.metadata import PackageNotFoundError
from importlib.util import find_spec
from io import BytesIO
from unittest.mock import AsyncMock

import pytest

from lumen.documents import DocumentError, worker
from lumen.documents.chunking import _TOKEN, row_groups
from lumen.documents.coords import quad
from lumen.documents.index import PassageIndex
from lumen.documents.jobs import PDFTables
from lumen.documents.models import Version
from lumen.documents.policy import Access, Policy
from lumen.documents.retrieval import IndexedLibrary
from lumen.documents.store import SQLiteStore
from lumen.documents.tables import stitch
from lumen.tests.documents.test_layout import at
from lumen.tests.documents.test_pdf import _serialize, make_pdf, pypdf

pytestmark = pytest.mark.skipif(os.name != 'posix' or not find_spec('pdfplumber'), reason='Requires docs-tables on POSIX')

HEADERS = ('Order', 'Status', 'Date', 'Amount')
ROWS = (
    ('A101', 'Paid', '2025-01-02', '28.40'),
    ('A102', 'Cancelled', '2025-01-03', '90.00'),
    ('A103', 'Paid', '2025-01-04', '14.10'),
    ('A104', 'Paid', '2025-01-05', '28.40'),
    ('A105', 'Paid', '2025-01-06', '12.30'),
    ('A106', 'Paid', '2025-01-07', '10.00'),
)


def sheet(rows, *, headers=HEADERS, style='ruled', merged=False):
    content = at(45, 670, 'Table 1: Orders')
    lines = (headers, *rows)
    if merged:
        lines = (('Invoices',), *lines)
    bottom = 650 - len(lines) * 30
    for i, row in enumerate(lines):
        for j, text in enumerate(row):
            content += at(45 + j * 120, 630 - i * 30, text, 10)
    if style == 'ruled':
        for j in range(5):
            x = 40 + j * 120
            top = 620 if merged and 0 < j < 4 else 650
            content += f'{x} {bottom} m {x} {top} l S\n'.encode()
    if style != 'borderless':
        for y in range(bottom, 651, 30):
            content += f'40 {y} m 520 {y} l S\n'.encode()
    return content


def extract(data, **kwargs):
    extractor = PDFTables(**kwargs)
    version = Version('orders', 'v', 'e', extractor.profile)
    return tuple(extractor(BytesIO(data), version))


@pytest.fixture
def indexed(tmp_path):
    store = SQLiteStore(tmp_path, 'reports', lambda *_: Access('Alice', write=True))
    index = PassageIndex(store)
    if not index.available:
        pytest.skip('SQLite lacks FTS5')
    collection = store.create_collection(Policy(assistant=True))
    data = make_pdf(at(40, 710, 'Abstract 28.40') + sheet(ROWS[:3]), sheet(ROWS[3:]))
    extractor = PDFTables()
    version = index.publish(store.prepare(collection, 'orders'), BytesIO(data), title='Orders',
                            parser_profile=extractor.profile, extract=extractor)
    return index, version


def test_cell_f1_totals_and_page_lineage(indexed):
    index, version = indexed
    pages = [index.read(version.document_id, n) for n in (1, 2)]
    table, = stitch(t for page in pages for t in page.tables)
    assert table.pages == (1, 2)
    assert table.caption == 'Table 1: Orders'
    assert table.headers == HEADERS
    assert table.method == 'ruled' and not table.warnings
    assert (table.document_id, table.version, table.extraction_id) == (
        version.document_id, version.version, version.extraction_id,
    )
    expected = {(i // 3 + 1, i % 3 + 1, j, text) for i, row in enumerate(ROWS) for j, text in enumerate(row)}
    actual = {(cell.page, cell.row, cell.column, cell.raw) for row in table.data_rows for cell in row}
    assert 2 * len(actual & expected) / (len(actual) + len(expected)) >= .95
    assert sum(Decimal(row[-1].suggested_value) for row in table.data_rows) == Decimal('183.20')
    assert sum(Decimal(row[-1].suggested_value) for row in table.data_rows if row[1].raw != 'Cancelled') == Decimal('93.20')
    for row in table.rows:
        for cell in row:
            page = pages[cell.page - 1]
            (start, end), = cell.ranges
            assert page.text[start:end] == cell.raw
            assert page.resolve(cell.raw, start=start).cell == cell
            x, y = 40 + 120 * cell.column, 650 - 30 * cell.row
            assert cell.quad == quad((x, y - 30, x + 120, y))
    with pytest.raises(FrozenInstanceError):
        table.candidate_id = 'another'


def test_search_anchors_repeated_values_without_quoting_headers(indexed):
    index, version = indexed
    result = index.search('28.40')
    assert result.status == 'ok'
    assert len(result.hits) == 3
    cells = [hit for hit in result.hits if hit.cell]
    assert {hit.page for hit in cells} == {1, 2}
    for hit in cells:
        page = index.read(version.document_id, hit.page)
        assert hit.candidate_id == page.tables[0].candidate_id
        assert hit.cell == page.tables[0].rows[1][3]
        assert hit.quote == page.text[hit.start:hit.end] == '28.40'
    with index.store.transaction() as db:
        chunks = db.execute("SELECT literal, heading FROM passage_chunks WHERE literal LIKE '%a104%'").fetchall()
    (body, heading), = chunks
    assert 'amount' in heading and 'amount' not in body
    assert 'a104 paid 2025-01-05 28.40' in body
    assert not any(hit.cell and hit.cell.row for hit in index.search('Amount').hits)


async def test_citation_rechecks_the_specific_cell(indexed):
    pytest.importorskip('pydantic_ai')
    from lumen.agent.citations import Citation

    index, _ = indexed
    hit = next(hit for hit in index.search('28.40').hits if hit.page == 2)
    citation = Citation.from_anchor(hit, 'Orders')
    assert citation.cell == hit.cell and citation.candidate_id == hit.candidate_id
    with IndexedLibrary(index) as library:
        assert await citation.verify(library)
        other = replace(citation, cell=replace(hit.cell, row=2))
        assert not await other.verify(library)


def test_no_stitch_across_different_extractions_signatures_or_page_gaps(indexed):
    index, version = indexed
    first, second = [index.read(version.document_id, n).tables[0] for n in (1, 2)]
    for mismatch in [dict(extraction_id='e2'), dict(document_id='other'), dict(version='v2'), dict(pages=(3,)),
                     dict(headers=HEADERS[::-1]), dict(caption='Table 2: Sales'), dict(columns=(12, 45, 98))]:
        other = replace(second, **mismatch)
        assert list(stitch([first, other])) == [first, other]


def test_merged_headers_and_ambiguous_values_remain_reviewable(monkeypatch):
    monkeypatch.setitem(sys.modules, 'pdfplumber', None)  # Only the isolated interpreter may import it.
    raw = ('A107', 'Paid', '2 0 2 5 - 0 1 - 0 8', '1,234')
    page, = extract(make_pdf(sheet([raw, *ROWS[:2]], merged=True)))
    table, = page.tables
    assert table.rows[0][0].colspan == 4
    assert table.headers == tuple(f'Invoices / {s}' for s in HEADERS)
    assert set(table.warnings) == {'merged_header', 'spaced_date', 'ambiguous_number'}
    assert table.confidence < .9
    row = table.data_rows[0]
    assert tuple(cell.raw for cell in row) == raw
    assert row[2].suggested_type == 'date' and row[2].suggested_value == '2025-01-08'
    assert row[3].suggested_value is None
    assert '2025-01-08' not in page.text


@pytest.mark.parametrize(('angle', 'matrix', 'amount'), [
    (90, '0 1 -1 0 700 0', (80, 400, 110, 520)),
    (180, '-1 0 0 -1 600 800', (80, 180, 200, 210)),
    (270, '0 -1 1 0 -100 620', (490, 100, 520, 220)),
])
def test_rotated_shifted_crop(angle, matrix, amount):
    content = f'q {matrix} cm\n'.encode() + sheet(ROWS[:2]) + b'Q'
    writer = pypdf.PdfWriter(clone_from=BytesIO(make_pdf(content)))
    pdf_page = writer.pages[0]
    pdf_page.mediabox = pypdf.generic.RectangleObject([-20, -40, 580, 760])
    pdf_page.cropbox = pypdf.generic.RectangleObject([10, 10, 565, 720])
    pdf_page.rotate(angle)
    page, = extract(_serialize(writer))
    table, = page.tables
    cell = table.data_rows[0][-1]
    assert cell.raw == '28.40'
    assert cell.quad == quad(amount)
    assert page.resolve(cell.raw).cell == cell


def test_spaced_day_first_date_is_not_guessed():
    page, = extract(make_pdf(sheet([('B', 'Paid', '0 1 / 0 2 / 2 0 2 6', '123.45')])))
    cell = page.tables[0].data_rows[0][2]
    assert 'spaced_date' in cell.warnings and 'ambiguous_date' in cell.warnings
    assert cell.suggested_value is None


def test_only_horizontal_rules_and_persistent_gaps_qualify():
    paper = sheet(ROWS[:3], style='borderless')
    diagram = b'40 500 100 30 re S 300 500 100 30 re S 140 515 m 300 515 l S\n' + at(60, 510, 'Input') + at(310, 510, 'Output')
    horizontal, prose, drawing = extract(make_pdf(sheet(ROWS[:3], style='horizontal'), paper, diagram))
    table, = horizontal.tables
    assert table.method == 'horizontal' and table.warnings == ('inferred_columns',)
    assert [tuple(c.raw for c in row) for row in table.data_rows] == list(ROWS[:3])
    assert not prose.tables and not drawing.tables
    assert all(not p.table_error for p in (horizontal, prose, drawing))


def test_sparse_diagram_and_empty_column_are_uncertain():
    page, = extract(make_pdf(sheet([('Node', '', '', ''), ('', 'Leaf', '', '')])))
    table, = page.tables
    assert table.confidence < .5
    assert {'collapsed_columns', 'possible_diagram'} <= set(table.warnings)


def test_bounded_row_groups_keep_every_cell_and_every_character():
    page, = extract(make_pdf(sheet(ROWS)))
    table, = page.tables
    for cap in (1, 7, 24, 55, 600):
        groups = list(row_groups(page, table, cap=cap))
        if cap <= 7:
            assert all(group.oversized for group in groups)
        if cap >= 55:
            assert all(group.heading == ' '.join(HEADERS) for group in groups)
        parts = []
        for group in groups:
            text = ' '.join(page.text[r.start:r.end] for r in group.refs)
            assert len(_TOKEN.findall((group.heading + ' ' if group.heading else '') + text)) <= cap
            parts.extend((ref.cell, offset) for ref in group.refs for offset in range(ref.start, ref.end))
        assert parts == [(cell, i) for row in table.rows for cell in row for a, b in cell.ranges for i in range(a, b)]


def test_oversized_cell_is_searchable_through_the_last_reference(indexed):
    index, version = indexed
    original = index.read(version.document_id)
    table, = original.tables
    text = 'word ' * 600 + 'needle'
    cell = replace(table.rows[1][0], raw=text, ranges=((0, len(text)),))
    table = replace(table, rows=((cell,),))
    page = replace(original, text=text, quads=[cell.quad] * len(text), tables=(table,), page_count=1)
    groups = list(row_groups(page, table))
    assert len(groups) > 1 and all(g.oversized for g in groups)
    assert groups[-1].refs[0].end == len(text)
    with pytest.raises(ValueError, match='extraction'):
        list(row_groups(replace(page, version='other'), table))

    def pages(stream, current):
        values = dict(version=current.version, document_id=current.document_id, extraction_id=current.extraction_id)
        yield replace(page, tables=(replace(table, **values),), **values)

    collection = index.store.create_collection(Policy(assistant=True))
    index.publish(index.store.prepare(collection, 'long'), BytesIO(b'long'), title='Long',
                  parser_profile='fixture', extract=pages)
    hit, = index.search('needle').hits
    assert hit.cell == cell and hit.end == len(text)
    assert hit.quote.endswith('needle') and len(hit.quote) <= 1024


@pytest.mark.parametrize('bad', [
    None, [], [[0, 0, 1, 1]], [[True, 1, 2, 3]], [[0, 1, float('nan'), 3]],
    [[0, 0, 100, 100], [100, 100, 6010, 200]], [[0, 0, 100, 100], [50, 50, 100, 100]],
])
def test_detector_failure_does_not_hide_prose(monkeypatch, bad):
    original = worker._parse

    async def parse(data, helper, args, limits):
        if args[0] != 'tables':
            return await original(data, helper, args, limits)
        if bad is None:
            raise DocumentError('timeout', 'Timed out')
        return json.dumps({'method': 'ruled', 'grids': [bad]}).encode()

    monkeypatch.setattr(worker, '_parse', parse)
    page, = extract(make_pdf(at(40, 710, 'Readable prose')))
    assert page.table_error and not page.tables
    assert page.resolve('Readable prose').quote == 'Readable prose'


def test_missing_optional_extra_has_an_install_hint(monkeypatch):
    def missing(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr('lumen.documents.jobs.package_version', missing)
    with pytest.raises(DocumentError, match='docs-tables'):
        _ = PDFTables().profile


def test_hosted_detector_never_falls_back_to_local(monkeypatch):
    data = make_pdf(at(40, 710, 'Hosted'))
    page, = extract(data)
    local = AsyncMock(side_effect=AssertionError('unexpected local parser'))
    monkeypatch.setattr(worker, '_parse', local)
    launcher = AsyncMock(profile='podman-v1:image', limits=worker.Limits())
    launcher.read_page.return_value = page
    launcher._run.side_effect = DocumentError('containment_required', 'Image failed')
    with pytest.raises(DocumentError, match='Image failed'):
        extract(data, launcher=launcher)
    assert launcher._run.await_args.args[:3] == (data, 'tables', 1)
    local.assert_not_called()
