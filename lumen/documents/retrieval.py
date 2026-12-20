"""One evidence contract for direct reads and indexed assistant search."""

import asyncio
import re
import unicodedata

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from .chunking import (
    WORD, SectionAnchor, fold, table_windows,
)
from .library import DocumentLibrary
from .models import (
    Anchor, Document, DocumentError, Page,
)

if TYPE_CHECKING:
    from .index import PassageIndex

_MAX_HITS = 24
# Distinct pages or sections one indexed search may load. Each can hold 50,000 characters.
_MAX_SOURCES = 16
_SIGNS = '+\u2212-'
NUMBER = re.compile(rf'(?:(?<![\w.,])[{_SIGNS}])?(?:\d+(?:[.,]\d+)*|[.,]\d+)(?:[eE][+-]?\d+)?%?')


def _number_cuts(text: str):
    """Map unsafe cuts to the nearest end on the left and start on the right."""
    cuts = {}
    for number in NUMBER.finditer(text):
        start, end = span = number.span()
        for offset in range(start + 1, end):
            cuts[offset] = span
        # Starting at the separator in 10-20 would turn the second value into -20.
        if start and text[start - 1] in _SIGNS and text[start] not in _SIGNS:
            cuts[start - 1] = (start - 1, start)
    return cuts


def _trim(cuts, start, end):
    while start in cuts:
        start = cuts[start][1]
    return start, cuts[end][0] if end in cuts else end


def cuts_number(page: Page, anchor: Anchor) -> bool:
    return _trim(_number_cuts(page.text), anchor.start, anchor.end) != (anchor.start, anchor.end)


def _visible(page: Page, start: int, end: int):
    quote = page.text[start:end]
    if quote.strip() and any(page.quads[start:end]):
        yield page.resolve(quote, start=start)


def passages(page: Page, start: int = 0):
    """Split long lines at the anchor limit without normalizing the source text."""
    cuts = _number_cuts(page.text)
    for block in page.blocks:
        end = block.start + len(block.text.rstrip('\r\n'))
        offset = max(start, block.start)
        while offset < end:
            limit = min(end, offset + 1024)
            left, right = _trim(cuts, offset, limit)
            if right <= offset:
                # The remaining number alone exceeds the anchor limit.
                offset = cuts[limit][1]
                continue
            yield from _visible(page, left, right)
            offset = right


def _phrase_pattern(phrase):
    # Match a cell or line break without shortening the offsets into the source.
    return r'(?: |\r\n)'.join(map(re.escape, phrase.split(' ')))


def _matches(page: Page, query: str):
    cuts = _number_cuts(page.text)
    phrase = fold(query)
    if not phrase:
        return
    pattern = re.compile(_phrase_pattern(phrase))
    for a, b in page.search_ranges():
        end = a
        text = page.text[a:b]
        literal = fold(text)
        matches = (m.span() for m in pattern.finditer(literal))
        for left, right in _original_ranges(text, a, matches, cuts):
            if right <= end:
                continue
            start, end = _trim(cuts, max(a, left - 256), min(b, right + 256))
            if start > left or end < right:
                start, end = left, right
                if start > a and start in cuts:
                    # Include the number preceding a matched range separator.
                    start = cuts[start - 1][0] if start - 1 in cuts else start - 1
            if end - start <= 1024:
                yield from _visible(page, start, end)


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Verbatim context and the exact source ranges of the matches in each span.

    Heading-only hits have no match ranges. A partial result can contain useful
    evidence but cannot establish absence.
    """

    status: Literal['ok', 'not_found', 'partial', 'index_unavailable']
    hits: tuple[Anchor | SectionAnchor, ...] = ()
    offsets: tuple[tuple[tuple[int, int], ...], ...] = ()


def _ranges(text, start, phrase, terms, cuts):
    literal = fold(text)
    prefix = r'(?<![^\W_])' if phrase[0].isalnum() else ''
    suffix = r'(?![^\W_])' if phrase[-1].isalnum() else ''
    matches = [m.span() for m in re.finditer(prefix + _phrase_pattern(phrase) + suffix, literal)]
    if not matches:
        matches = [m.span() for m in WORD.finditer(literal) if m[0] in terms]
    return _original_ranges(text, start, matches, cuts)


def _original_ranges(text, start, matches, cuts):
    # One glyph can produce several searchable characters (e.g. the ffi ligature).
    original = range(start, start + len(text)) if text.isascii() else [
        start + i for i, char in enumerate(text) for _ in fold(char)
    ]
    ranges = []
    for a, b in matches:
        left, right = original[a], original[b - 1] + 1
        while right < start + len(text) and unicodedata.combining(text[right - start]):
            right += 1
        if left in cuts:
            left = cuts[left][0]
        if right in cuts:
            right = cuts[right][1]
        if not ranges or ranges[-1] != (left, right):
            ranges.append((left, right))
    return tuple(ranges)


def _candidates(rows, read, sources, phrase, terms):
    """Yield match ranges in rank order, then None if the source limit cut the ranking short."""
    groups = {}
    for row in rows:
        key = row['build'], row['locator']
        if key not in sources:
            if len(sources) == _MAX_SOURCES:
                yield None
                return
            source = read(row)
            sources[key] = source, _number_cuts(source.text), {}
            groups[key] = dict(table_windows(source)) if isinstance(source, Page) else {}
        source, cuts, ranges = sources[key]
        a, b = row['start'], row['end']
        if group := groups[key].get((a, b)):
            # A header boosts the row group but cannot stand in for a matched cell.
            for ref in group.refs:
                for left, right in _ranges(source.text[ref.start:ref.end], ref.start, phrase, terms, cuts):
                    yield row, key, left, right
            continue
        matches = ranges[a, b] = _ranges(source.text[a:b], a, phrase, terms, cuts)
        for left, right in matches or ((a, a + 1),):
            yield row, key, left, right


def _merge(spans, key, start, end, left, right):
    """Coalesce adjacent context without dropping a higher-ranked match."""
    merged = []
    for i, (other, lo, hi, _) in enumerate(spans):
        if key != other or start >= hi or end <= lo:
            continue
        if max(end, hi) - min(start, lo) <= 1024:
            start, end = min(start, lo), max(end, hi)
            merged.append(i)
        elif left >= hi:
            start = hi
        elif right <= lo:
            end = lo
        else:
            return None
    return start, end, merged


def ranked_passages(rows, phrase, terms, budget, partial, read) -> SearchResult:
    """Expand matches into neighboring source text, within a single page or section."""
    sources, spans = {}, []
    for candidate in _candidates(rows, read, sources, phrase, terms):
        if candidate is None:
            partial = True
            break
        row, key, left, right = candidate
        if any(other == key and lo <= left and right <= hi for other, lo, hi, _ in spans):
            continue
        source, cuts, _ = sources[key]
        text = source.text
        size = min(budget, 1024, right - left + 512)
        lo, hi = 0, len(text)
        if isinstance(source, Page) and (source.layout or source.tables):
            bounds = next(((a, b) for a, b in source.search_ranges() if a <= left < b), None)
            if bounds is None:
                partial = True
                continue
            lo, hi = bounds
        start = max(lo, left - (size - (right - left)) // 2)
        end = min(hi, start + size)
        start, end = _trim(cuts, start, end)
        if start > left or end < right:
            partial = True
            continue
        combined = _merge(spans, key, start, end, left, right)
        if not combined:
            continue
        start, end, merged = combined
        # Clamping to a previous span's end can put the start on a range separator.
        start, end = _trim(cuts, start, end)
        if start > left or end < right:
            partial = True
            continue
        quote = text[start:end]
        if not quote.strip() or (isinstance(source, Page) and not any(source.quads[start:end])):
            continue
        for i in reversed(merged):
            _, lo, hi, _ = spans.pop(i)
            budget += hi - lo
        spans.insert(merged[0] if merged else len(spans), (key, start, end, row))
        budget -= end - start
        if len(spans) == 8 or not budget:
            break

    hits, offsets = [], []
    for key, start, end, row in spans:
        source, cuts, ranges = sources[key]
        quote = source.text[start:end]
        if isinstance(source, Page):
            hit = source.resolve(quote, start=start)
        else:
            hit = SectionAnchor(row['document_id'], row['version'], row['extraction_id'], source.locator, start, end, quote)
        hits.append(hit)
        matches = ranges.get((start, end))
        offsets.append(matches if matches is not None else _ranges(quote, start, phrase, terms, cuts))
    status = 'partial' if partial else 'ok' if hits else 'not_found'
    return SearchResult(status, tuple(hits), tuple(offsets))


class IndexedLibrary(DocumentLibrary):
    """Async adapter for a PDF project. Use a session-bound PassageIndex."""

    def __init__(self, index: 'PassageIndex'):
        super().__init__(index.store)
        self.index = index

    async def read(self, document_id: str, page: int = 1) -> Page:
        self._check_open()
        if type(page) is not int or page < 1:
            raise DocumentError('invalid_page', 'Pages start at 1.')
        source = await asyncio.to_thread(self.index.read, document_id, page)
        self._check_open()
        return source

    async def search(self, query, documents):
        self._check_open()
        result = await asyncio.to_thread(self.index.search, query, documents)
        self._check_open()
        return result


@dataclass(frozen=True, slots=True)
class TextEvidence(SectionAnchor):
    """A complete text chunk, with no PDF page or glyph coordinates."""

    title: str

    async def verify(self, library) -> bool:
        return isinstance(library, TextLibrary) and library.sections.get(self.locator) == self


class TextLibrary:
    """A private, in-memory collection of already extracted (title, text) pairs."""

    def __init__(self, chunks: Iterable[tuple[str, str]]):
        self.sections: dict[str, TextEvidence] = {}
        ids, sizes = {}, {}
        revision = uuid4().hex
        for number, (title, text) in enumerate(chunks):
            if not title.strip() or not text.strip():
                raise ValueError('Text evidence needs a title and nonblank content.')
            key = ids.setdefault(title, uuid4().hex)
            sizes[key] = sizes.get(key, 0) + len(text.encode())
            locator = str(number)
            self.sections[locator] = TextEvidence(key, revision, f'{key}:{revision}', locator, 0, len(text), text, title)
        self.documents = tuple(Document(key, title, sizes[key]) for title, key in ids.items())

    async def list(self):
        return self.documents

    async def read(self, document_id, page=1):
        raise DocumentError('text_only', 'Text chunks have no PDF pages.')

    def close(self):
        self.sections.clear()
        self.documents = ()


@dataclass
class Search:
    """Read at most five pages per call, distinguishing a partial scan from a miss."""

    query: str
    documents: tuple[str, ...]
    index: int = 0
    page: int = 1
    errors: set[str] = field(default_factory=set)
    versions: dict[str, str] = field(default_factory=dict)
    matched: bool = False

    @property
    def more(self):
        return self.index < len(self.documents)

    async def scan(self, library: DocumentLibrary | TextLibrary) -> list[Anchor | TextEvidence]:
        if isinstance(library, TextLibrary):
            if not self.more:
                return []
            phrase = fold(self.query)
            hits = [s for s in library.sections.values() if s.document_id in self.documents and phrase and phrase in fold(s.quote)]
            self.index = len(self.documents)
            self.matched = bool(hits)
            if len(hits) > _MAX_HITS:
                self.errors.add('truncated')
            return hits[:_MAX_HITS]
        if isinstance(library, IndexedLibrary):
            if not self.more:
                return []
            try:
                result = await library.search(self.query, self.documents)
            except DocumentError as exc:
                self.errors.add(exc.code)
                self.index = len(self.documents)
                return []
            self.index = len(self.documents)
            if result.status in ('partial', 'index_unavailable'):
                self.errors.add(result.status)
            if any(not isinstance(hit, Anchor) for hit in result.hits):
                raise DocumentError('unsupported', 'This library requires PDF pages.')
            self.versions.update((hit.document_id, hit.version) for hit in result.hits)
            self.matched = bool(result.hits)
            return list(result.hits)
        hits = []
        for _ in range(5):
            if not self.more or len(hits) >= _MAX_HITS:
                break
            key = self.documents[self.index]
            try:
                page = await library.read(key, self.page)
                if self.versions.setdefault(key, page.version) != page.version:
                    raise DocumentError('changed', 'PDF changed during search.')
                if page.status == 'needs_ocr':
                    self.errors.add('needs_ocr')
                for anchor in _matches(page, self.query):
                    if len(hits) >= _MAX_HITS:
                        self.errors.add('truncated')
                        break
                    hits.append(anchor)
                    self.matched = True
                if self.page < page.page_count:
                    self.page += 1
                    continue
            except DocumentError as exc:
                self.errors.add(exc.code)
            self.index += 1
            self.page = 1
        return hits
