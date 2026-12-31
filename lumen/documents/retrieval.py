"""One evidence contract for direct reads and indexed assistant search."""

import asyncio
import re
import sqlite3
import unicodedata

from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Literal

from .chunking import (
    WORD, Section, SectionAnchor, fold, table_windows,
)
from .library import DocumentLibrary
from .models import Anchor, DocumentError, Page
from .text import TextEvidence, TextLibrary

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


def cuts_number(page: Page | Section, anchor: Anchor | SectionAnchor) -> bool:
    return _trim(_number_cuts(page.text), anchor.start, anchor.end) != (anchor.start, anchor.end)


def exact_extract(quote: str, value: str) -> bool:
    """An extract may not cut the sign, exponent or digits off a number."""
    if not value.strip() or value not in quote:
        return False
    cuts = _number_cuts(quote)
    return any(_trim(cuts, *match.span()) == match.span() for match in re.finditer(re.escape(value), quote))


def _has_quads(page: Page, start: int, end: int) -> bool:
    quads = page.quads
    if hasattr(quads, 'has_any'):
        return quads.has_any(start, end)
    return any(quads[start:end])


def _visible(page: Page, start: int, end: int):
    quote = page.text[start:end]
    if quote.strip() and _has_quads(page, start, end):
        yield page.resolve(quote, start=start)


def _block_box(page: Page, start: int, end: int) -> tuple[float, float, float, float, bool] | None:
    """Bounding box and stacking axis (True for y, False for x) of visible glyphs in [start, end)."""
    quads = [q for q in page.quads[start:end] if q is not None]
    if not quads:
        return None
    xs = [point[0] for q in quads for point in q]
    ys = [point[1] for q in quads for point in q]
    # A character quad's p0 -> p3 vector follows the line-stacking axis (y on unrotated text, x on 90-deg OCR).
    first = quads[0]
    stack_y = abs(first[3][1] - first[0][1]) >= abs(first[3][0] - first[0][0])
    return min(xs), min(ys), max(xs), max(ys), stack_y


def _separated(prev: tuple[float, float, float, float, bool] | None,
               curr: tuple[float, float, float, float, bool] | None) -> bool:
    if prev is None or curr is None or prev[4] != curr[4]:
        return True
    if prev[4]:
        thickness = max(prev[3] - prev[1], curr[3] - curr[1], 1.0)
        gap = max(prev[1] - curr[3], curr[1] - prev[3])
    else:
        thickness = max(prev[2] - prev[0], curr[2] - curr[0], 1.0)
        gap = max(prev[0] - curr[2], curr[0] - prev[2])
    return gap > thickness


def _layout_group(groups, start: int, end: int):
    for group in groups:
        if group.start <= start and end <= group.end:
            return group
    return None


def _in_table(group, cells, start: int, end: int) -> bool:
    if group is not None and group.kind == 'table':
        return True
    return any(a < end and start < b for a, b, _, _ in cells)


def _emit_span(page: Page, cuts: dict, start: int, end: int):
    offset = start
    while offset < end:
        limit = min(end, offset + 1024)
        left, right = _trim(cuts, offset, limit)
        if right <= offset:
            # The remaining number alone exceeds the anchor limit.
            offset = cuts[limit][1]
            continue
        yield from _visible(page, left, right)
        offset = right


def passages(page: Page, start: int = 0):
    """Group adjacent compatible lines up to the anchor limit without normalizing the source text."""
    cuts = _number_cuts(page.text)
    groups = tuple(page.groups())
    cells = page.cell_ranges()
    run_start = run_end = None
    run_group = None
    prev_box = None
    for block in page.blocks:
        end = block.start + len(block.text.rstrip('\r\n'))
        offset = max(start, block.start)
        if offset >= end:
            if run_start is not None:
                yield from _emit_span(page, cuts, run_start, run_end)
                run_start = run_end = None
                prev_box = None
            continue
        box = _block_box(page, offset, end) if page.text[offset:end].strip() else None
        if box is None:
            if run_start is not None:
                yield from _emit_span(page, cuts, run_start, run_end)
                run_start = run_end = None
                prev_box = None
            continue
        group = _layout_group(groups, offset, end)
        if _in_table(group, cells, offset, end):
            if run_start is not None:
                yield from _emit_span(page, cuts, run_start, run_end)
                run_start = run_end = None
                prev_box = None
            yield from _emit_span(page, cuts, offset, end)
            continue
        if (run_start is not None and (
            end - run_start > 1024 or group != run_group or _separated(prev_box, box)
        )):
            yield from _emit_span(page, cuts, run_start, run_end)
            run_start = run_end = None
        if run_start is None:
            run_start = offset
            run_group = group
        run_end = end
        prev_box = box
    if run_start is not None:
        yield from _emit_span(page, cuts, run_start, run_end)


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

    Heading-only and semantic-only hits have no match ranges. The strategy
    records hybrid retrieval or the reason for lexical fallback.
    Partial results can contain useful evidence but cannot establish absence.
    """

    status: Literal['ok', 'not_found', 'partial', 'index_unavailable']
    hits: tuple[Anchor | SectionAnchor, ...] = ()
    offsets: tuple[tuple[tuple[int, int], ...], ...] = ()
    strategy: str = 'lexical'
    not_indexed: bool = False


@lru_cache(maxsize=256)
def _compiled_phrase(phrase: str) -> re.Pattern:
    prefix = r'(?<![^\W_])' if phrase[0].isalnum() else ''
    suffix = r'(?![^\W_])' if phrase[-1].isalnum() else ''
    return re.compile(prefix + _phrase_pattern(phrase) + suffix)


@lru_cache(maxsize=4096)
def _fold_len(char: str) -> int:
    return len(fold(char))


def _ranges(text, start, phrase, terms, cuts):
    literal = fold(text)
    matches = [m.span() for m in _compiled_phrase(phrase).finditer(literal)]
    if not matches:
        matches = [m.span() for m in WORD.finditer(literal) if m[0] in terms]
    return _original_ranges(text, start, matches, cuts)


def _original_ranges(text, start, matches, cuts):
    matches = list(matches)
    if not matches:
        return ()
    # One glyph can produce several searchable characters (e.g. the ffi ligature).
    if text.isascii():
        original = range(start, start + len(text))
    else:
        original = []
        append = original.append
        extend = original.extend
        for i, char in enumerate(text):
            pos = start + i
            if char.isascii():
                append(pos)
            else:
                n = _fold_len(char)
                if n == 1:
                    append(pos)
                elif n > 1:
                    extend((pos,) * n)
    ranges = []
    end_limit = start + len(text)
    for a, b in matches:
        left, right = original[a], original[b - 1] + 1
        while right < end_limit and unicodedata.combining(text[right - start]):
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
            groups[key] = dict(table_windows(source))
        source, cuts, ranges = sources[key]
        a, b = row['start'], row['end']
        group = groups[key].get((a, b))
        if group:
            # A header boosts the row group but cannot stand in for a matched cell.
            matches = [
                match for ref in group.refs
                for match in _ranges(source.text[ref.start:ref.end], ref.start, phrase, terms, cuts)
            ]
        else:
            matches = ranges[a, b] = _ranges(source.text[a:b], a, phrase, terms, cuts)
        if matches:
            for left, right in matches:
                yield row, key, left, right, False
        elif row['semantic_only']:
            # A dense score locates a chunk, not a particular word within it.
            if group:
                # Cite one cell so a wide group cannot consume the entire hit budget.
                ref = group.refs[0]
                a, b = ref.start, ref.end
            yield row, key, a, b, True
        elif not group:
            yield row, key, a, a + 1, False


def _merge(spans, key, start, end, left, right, lower, upper):
    """Coalesce adjacent context without dropping a higher-ranked match."""
    merged = []
    for i, (other, lo, hi, _) in enumerate(spans):
        if key != other or start > hi or end < lo or hi <= lower or lo >= upper:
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
        row, key, left, right, semantic_only = candidate
        source, cuts, _ = sources[key]
        text = source.text
        if semantic_only:
            left, right = _trim(cuts, left, min(right, left + min(budget, 1024)))
            if right <= left:
                continue
            size = right - left
        else:
            size = min(budget, 1024, right - left + 512)
        if any(other == key and lo <= left and right <= hi for other, lo, hi, _ in spans):
            continue
        lo, hi = 0, len(text)
        if source.tables or (isinstance(source, Page) and source.layout):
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
        combined = _merge(spans, key, start, end, left, right, lo, hi)
        if not combined:
            continue
        start, end, merged = combined
        # Clamping to a previous span's end can put the start on a range separator.
        start, end = _trim(cuts, start, end)
        if start > left or end < right:
            partial = True
            continue
        quote = text[start:end]
        if not quote.strip() or (isinstance(source, Page) and not _has_quads(source, start, end)):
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
            hit = source.anchor(row['document_id'], row['version'], row['extraction_id'], start, end)
        hits.append(hit)
        matches = ranges.get((start, end))
        offsets.append(matches if matches is not None else _ranges(quote, start, phrase, terms, cuts))
    status = 'partial' if partial else 'ok' if hits else 'not_found'
    return SearchResult(status, tuple(hits), tuple(offsets))


class IndexedLibrary(DocumentLibrary):
    """Async adapter for a document project. Use a session-bound PassageIndex."""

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

    async def verify_section(self, evidence: TextEvidence) -> bool:
        self._check_open()
        source = await asyncio.to_thread(self.index.read, evidence.document_id, evidence.locator)
        if not isinstance(source, Section):
            return False
        current = await asyncio.to_thread(self.index.store.resolve, evidence.document_id, assistant=True)
        self._check_open()
        anchor = source.anchor(current.document_id, current.version, current.extraction_id, evidence.start, evidence.end)
        return TextEvidence.from_anchor(anchor, evidence.title) == evidence and not cuts_number(source, anchor)

    async def search(self, query, documents):
        self._check_open()
        result = await asyncio.to_thread(self.index.search, query, documents)
        self._check_open()
        return result


@dataclass
class CellSearch:
    status: str = 'incomplete'
    hits: list[Anchor | TextEvidence] = field(default_factory=list)


async def _lookup(library, key, topic, exact):
    try:
        if isinstance(library, IndexedLibrary):
            result = await library.search(topic, (key,))
            if result.not_indexed:
                return CellSearch('not_indexed')
            if result.status == 'index_unavailable':
                return CellSearch('failed')
            hits = result.hits
            partial = result.status == 'partial'
        else:
            search = Search(topic, (key,))
            hits = await search.scan(library)
            partial = bool(search.errors)
    except (DocumentError, sqlite3.Error, OSError):
        return CellSearch('failed')
    if any(not isinstance(hit, (Anchor, TextEvidence)) or hit.document_id != key for hit in hits):
        return CellSearch('failed')
    # The index also ranks individual terms and heading matches. Those alone
    # cannot support a literal, or prove that it is absent from a long file.
    matches = [hit for hit in hits if (
        topic in hit.quote if exact else fold(topic) in fold(hit.quote).replace('\r\n', ' ')
    )]
    if partial or (hits and not matches):
        return CellSearch('incomplete', matches[:3])
    return CellSearch('ok' if matches else 'absent', matches[:3])


async def comparison_hits(library, documents, topics, *, exact=(), timeout=30):
    """Give every report its own ranking. Scan direct PDFs once for all topics.

    Limit individual reads, not whole files: the fifth file shouldn't have
    to wait for a long scan to finish. Cancellation stops the async tasks,
    but an index search already running in a worker thread may finish later.
    """
    slots = asyncio.Semaphore(4)
    results = {key: [CellSearch() for _ in topics] for key in documents}
    versions = {}

    async def lookup(key, column, topic):
        async with slots:
            results[key][column] = await _lookup(library, key, topic, topic in exact)

    async def scan(key, cells):
        number = 1
        incomplete = False
        while True:
            try:
                async with slots:
                    page = await library.read(key, number)
            except (DocumentError, sqlite3.Error, OSError):
                results[key] = [CellSearch('failed') for _ in topics]
                return
            if page.document_id != key or versions.setdefault(key, page.version) != page.version:
                raise DocumentError('comparison_changed', 'PDF changed during comparison.')
            incomplete |= page.status == 'needs_ocr'
            for topic, cell in zip(topics, cells, strict=True):
                if len(cell.hits) == 3:
                    continue
                for hit in _matches(page, topic):
                    if topic in exact and topic not in hit.quote:
                        continue
                    cell.hits.append(hit)
                    if len(cell.hits) == 3:
                        break
            if number == page.page_count or all(len(cell.hits) == 3 for cell in cells):
                break
            number += 1
            await asyncio.sleep(0)
        for cell in cells:
            cell.status = 'incomplete' if incomplete else 'ok' if cell.hits else 'absent'

    # Schedule the first topic for every report before the second topic.
    try:
        async with asyncio.timeout(timeout), asyncio.TaskGroup() as group:
            if isinstance(library, (IndexedLibrary, TextLibrary)):
                for column, topic in enumerate(topics):
                    for key in documents:
                        group.create_task(lookup(key, column, topic))
            else:
                for key, cells in results.items():
                    group.create_task(scan(key, cells))
    except* DocumentError as errors:
        raise errors.exceptions[0] from None
    except* TimeoutError:
        # Unfinished cells stay incomplete, never an assertion of absence.
        pass
    return results, versions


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
    strategy: str = 'lexical'

    @property
    def more(self):
        return self.index < len(self.documents)

    async def scan(self, library: DocumentLibrary | TextLibrary) -> list[Anchor | SectionAnchor]:
        if not self.more:
            return []
        if isinstance(library, TextLibrary):
            return library.scan(self, _MAX_HITS)
        if isinstance(library, IndexedLibrary):
            try:
                result = await library.search(self.query, self.documents)
            except DocumentError as exc:
                self.errors.add(exc.code)
                self.index = len(self.documents)
                return []
            self.index = len(self.documents)
            self.strategy = result.strategy
            if result.status in ('partial', 'index_unavailable'):
                self.errors.add(result.status)
            self.versions.update((hit.document_id, hit.version) for hit in result.hits if isinstance(hit, Anchor))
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
