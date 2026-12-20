"""Immutable document records. Offsets count Python Unicode code points."""

from dataclasses import dataclass, field
from typing import Literal

from .coords import Box, PageGeometry, Quad
from .extractors.pdf import CAPTION


def line_blocks(text, layout=()) -> tuple['Block', ...]:
    annotations = {span.start: span for span in layout}
    blocks = []
    start = 0
    for line in text.splitlines(keepends=True):
        end = start + len(line)
        blocks.append(Block(start, end, line, annotations.get(start)))
        start = end
    return tuple(blocks)


class DocumentError(Exception):
    """A refused read. ``code`` distinguishes unavailable evidence from a blank page."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class Document:
    document_id: str
    title: str
    size: int


@dataclass(frozen=True, slots=True)
class Version:
    """One publication. A parser change also invalidates existing anchors."""

    document_id: str
    version: str
    extraction_id: str
    parser_profile: str


@dataclass(frozen=True, slots=True)
class Snapshot:
    version: Version
    data: bytes = field(repr=False)


@dataclass(frozen=True, slots=True)
class LayoutSpan:
    """Exceptional page range. Region coordinates stay in unrotated PDF space."""

    start: int
    end: int
    kind: Literal['header', 'footer', 'caption', 'table']
    region: Box | None = None


@dataclass(frozen=True, slots=True)
class Block:
    """A verbatim line, including its terminator, at page offsets [start, end)."""

    start: int
    end: int
    text: str = field(repr=False)
    layout: LayoutSpan | None = None


@dataclass(frozen=True, slots=True)
class Anchor:
    document_id: str
    version: str
    extraction_id: str
    page: int
    start: int
    end: int
    quote: str = field(repr=False)
    quads: tuple[Quad, ...] = field(repr=False)
    # A region locates the illustration, never evidence of its unseen values.
    figure: LayoutSpan | None = field(default=None, kw_only=True)


@dataclass(frozen=True, slots=True)
class Page:
    """One-based page. ``quads[i]`` locates ``text[i]`` or is None for generated spacing."""

    document_id: str
    version: str
    extraction_id: str
    page: int
    page_count: int
    geometry: PageGeometry
    status: Literal['ok', 'empty', 'needs_ocr']
    text: str = field(repr=False)
    quads: tuple[Quad | None, ...] = field(repr=False)
    layout: tuple[LayoutSpan, ...] = ()

    @property
    def blocks(self) -> tuple[Block, ...]:
        return line_blocks(self.text, self.layout)

    def _groups(self):
        """Group related lines without joining adjacent, independently labelled captions."""
        group = None
        for span in self.layout:
            continuation = span.kind == 'caption' and not CAPTION.match(self.text[span.start:span.end].strip())
            if ((span.kind == 'table' or continuation) and group and span.kind == group.kind and
                    span.region == group.region and self.text[group.end:span.start] == '\r\n'):
                group = LayoutSpan(group.start, span.end, group.kind, group.region)
                continue
            if group:
                yield group
            group = span
        if group:
            yield group

    def search_ranges(self):
        """Keep running bands readable but out of search, and captions separate."""
        start = 0
        for span in self._groups():
            end = span.start
            if self.text.endswith('\r\n', start, end):
                end -= 2
            if start < end:
                yield start, end
            if span.kind in ('caption', 'table'):
                yield span.start, span.end
            start = span.end
            if self.text.startswith('\r\n', start):
                start += 2
        if start < len(self.text):
            yield start, len(self.text)

    def resolve(self, quote: str, *, start: int | None = None) -> Anchor:
        """Anchor an exact quote. Repeated matches require an explicit page offset."""
        if not 1 <= len(quote) <= 1024 or not quote.strip():
            raise ValueError('Provide a nonblank quote of at most 1024 characters.')
        if start is not None and type(start) is not int:
            raise ValueError('Start offset must be an integer.')
        if start is None:
            start = self.text.find(quote)
            if start >= 0 and self.text.find(quote, start + 1) >= 0:
                raise ValueError('Ambiguous quote. Supply its start offset.')
        if start < 0 or not self.text.startswith(quote, start):
            raise ValueError('No exact match for quote.')
        end = start + len(quote)
        quads = tuple(q for q in self.quads[start:end] if q is not None)
        if not quads:
            raise ValueError('Quote has no glyphs.')
        figure = next((
            span for span in self._groups() if span.kind == 'caption' and span.start <= start and end <= span.end
        ), None)
        return Anchor(self.document_id, self.version, self.extraction_id, self.page, start, end, quote, quads, figure=figure)
