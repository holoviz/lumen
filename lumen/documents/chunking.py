"""Page- or section-local windows. All offsets refer to the unmodified source."""

import re
import unicodedata

from collections.abc import Iterator
from dataclasses import dataclass, field

from .models import (
    HIDDEN, Block, Page, TableCandidate, TableCell, line_blocks,
)

# Offline estimate: up to three ASCII letters or two digits per token. Count
# punctuation, whitespace and non-ASCII characters individually, keeping CRLF together.
_TOKEN = re.compile(r'[a-zA-Z]{1,3}|[0-9]{1,2}|\r\n|.', re.DOTALL)
WORD = re.compile(r'[^\W_]+')


def fold(text: str) -> str:
    """Use the same expansion for the FTS text, literal boosts and hit offsets."""
    if text.isascii():
        return text.lower()
    return ''.join(c for c in unicodedata.normalize('NFKD', text.casefold()) if not unicodedata.combining(c))


def windows(text: str, *, target: int = 400, overlap: int = 40, cap: int = 600) -> Iterator[tuple[int, int]]:
    """Prefer the next line end, then a word boundary. Never cross the hard cap."""
    if not 0 <= overlap < target <= cap:
        raise ValueError('Require 0 <= overlap < target <= cap.')
    offsets = [0, *(m.end() for m in _TOKEN.finditer(text))]
    first, total = 0, len(offsets) - 1
    while first < total:
        end = min(first + target, total)
        limit = min(first + cap, total)
        for i in range(end, limit + 1):
            if i == total or text[offsets[i] - 1] in '\r\n':
                end = i
                break
        else:
            while end < limit and text[offsets[end] - 1].isalnum() and text[offsets[end]].isalnum():
                end += 1
        yield offsets[first], offsets[end]
        if end == total:
            break
        first = end - overlap


@dataclass(frozen=True, slots=True)
class Section:
    """A structural source, e.g. a slide or cell range, with section-local offsets."""

    locator: str
    text: str = field(repr=False)
    headings: tuple[str, ...] = ()
    kind: str = 'paragraph'
    lines: tuple[int, ...] = ()
    source_range: tuple[int, ...] = ()
    path: str = ''
    raw_text: str | None = field(default=None, repr=False)
    tables: tuple[TableCandidate, ...] = ()
    position: int = 1
    count: int = 1

    def raw_range(self, start: int, end: int) -> tuple[int, int]:
        """Map a quote back to the extracted block before newline and visibility normalization."""
        if not 0 <= start < end <= len(self.text):
            raise ValueError('Invalid quote range.')
        if self.raw_text is None:
            return start, end
        offsets = [m.span() for m in re.finditer(r'\r\n|.', self.raw_text, re.S) if ord(m[0][0]) not in HIDDEN]
        return offsets[start][0], offsets[end - 1][1]

    def search_ranges(self):
        for table in self.tables:
            for row in table.rows:
                for cell in row:
                    yield from cell.ranges

    def anchor(self, document_id, version, extraction_id, start, end):
        if not 0 <= start < end <= len(self.text):
            raise ValueError('Invalid section offsets.')
        table_id = cell = None
        if self.tables:
            table_id, cell = next(((t.candidate_id, c) for t in self.tables for row in t.rows for c in row
                                   if any(a <= start and end <= b for a, b in c.ranges)), (None, None))
            if cell is None:
                raise ValueError('Quote must stay within one cell.')
        return SectionAnchor(document_id, version, extraction_id, self.locator, start, end, self.text[start:end],
                             headings=self.headings, cell=cell, candidate_id=table_id, position=self.position)

    @property
    def blocks(self) -> tuple[Block, ...]:
        return line_blocks(self.text)


type Source = Page | Section


@dataclass(frozen=True, slots=True)
class CellRef:
    cell: TableCell
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class RowGroup:
    """The heading is ranking context only. Each reference addresses original page text."""

    heading: str
    refs: tuple[CellRef, ...]
    oversized: bool = False


def row_groups(page: Source, table: TableCandidate, *, cap: int = 600) -> Iterator[RowGroup]:
    if type(cap) is not int or cap < 1:
        raise ValueError('Specify a positive token budget.')
    if isinstance(page, Page) and (page.document_id, page.version, page.extraction_id) != (
        table.document_id, table.version, table.extraction_id
    ):
        raise ValueError('Table does not belong to this extraction.')
    heading = ' '.join(table.headers)
    cost = len(_TOKEN.findall(heading)) + 1
    if cost > cap // 2:
        # Long headers have their own evidence windows, like other oversized rows.
        heading, cost = '', 0
    group = []
    remaining = limit = cap - cost
    number = page.page if isinstance(page, Page) else None
    for row in table.rows:
        refs = [CellRef(cell, a, b) for cell in row if cell.page == number for a, b in cell.ranges]
        if not refs:
            continue
        size = sum(len(_TOKEN.findall(page.text[r.start:r.end])) + 1 for r in refs) - 1
        if group and (size + 1 > remaining or row[0].row == table.header_rows):
            yield RowGroup(heading, tuple(group))
            group = []
            remaining = limit
        if size > limit:
            for ref in refs:
                for a, b in windows(page.text[ref.start:ref.end], target=limit, cap=limit, overlap=0):
                    yield RowGroup(heading, (CellRef(ref.cell, ref.start + a, ref.start + b),), oversized=True)
            continue
        remaining -= size + bool(group)
        group.extend(refs)
    if group:
        yield RowGroup(heading, tuple(group))


def table_windows(page: Source):
    """A group's bounding offsets identify it even on a column-major page."""
    for table in page.tables:
        for group in row_groups(page, table):
            yield (min(r.start for r in group.refs), max(r.end for r in group.refs)), group


def source_windows(source: Source):
    if isinstance(source, Page):
        ranges = source.search_ranges(include_cells=False)
        headings = ()
    else:
        ranges = [] if source.tables else [(0, len(source.text))]
        headings = source.headings
    for first, last in ranges:
        text = source.text[first:last]
        if text.strip():
            for start, end in windows(text):
                yield first + start, first + end, text[start:end], headings
    for (start, end), group in table_windows(source):
        literal = ' '.join(source.text[r.start:r.end] for r in group.refs)
        yield start, end, literal, (*headings, group.heading)


@dataclass(frozen=True, slots=True)
class SectionAnchor:
    document_id: str
    version: str
    extraction_id: str
    locator: str
    start: int
    end: int
    quote: str = field(repr=False)
    position: int = field(default=1, kw_only=True)
    headings: tuple[str, ...] = field(default=(), kw_only=True)
    cell: TableCell | None = field(default=None, kw_only=True)
    candidate_id: str | None = field(default=None, kw_only=True)
