"""Page- or section-local windows. All offsets refer to the unmodified source."""

import re
import unicodedata

from collections.abc import Iterator
from dataclasses import dataclass, field

from .models import Block, Page, line_blocks

# Offline estimate: up to three ASCII letters or two digits per token. Count
# punctuation, whitespace and non-ASCII characters individually, keeping CRLF together.
_TOKEN = re.compile(r'[a-zA-Z]{1,3}|[0-9]{1,2}|\r\n|.', re.DOTALL)
WORD = re.compile(r'[^\W_]+')


def fold(text: str) -> str:
    """Use the same expansion for the FTS text, literal boosts and hit offsets."""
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

    @property
    def blocks(self) -> tuple[Block, ...]:
        return line_blocks(self.text)


type Source = Page | Section


def source_windows(source: Source):
    ranges = source.search_ranges() if isinstance(source, Page) else [(0, len(source.text))]
    for first, last in ranges:
        text = source.text[first:last]
        if text.strip():
            for start, end in windows(text):
                yield first + start, first + end


@dataclass(frozen=True, slots=True)
class SectionAnchor:
    document_id: str
    version: str
    extraction_id: str
    locator: str
    start: int
    end: int
    quote: str = field(repr=False)
