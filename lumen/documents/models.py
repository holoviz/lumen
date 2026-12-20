"""Immutable document records. Offsets count Python Unicode code points."""

from dataclasses import dataclass, field
from typing import Literal

from .coords import PageGeometry, Quad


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
class Block:
    """A verbatim line, including its terminator, at page offsets [start, end)."""

    start: int
    end: int
    text: str = field(repr=False)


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

    @property
    def blocks(self) -> tuple[Block, ...]:
        blocks = []
        start = 0
        for line in self.text.splitlines(keepends=True):
            end = start + len(line)
            blocks.append(Block(start, end, line))
            start = end
        return tuple(blocks)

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
        return Anchor(self.document_id, self.version, self.extraction_id, self.page, start, end, quote, quads)
