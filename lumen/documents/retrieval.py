"""Direct reads of small collections. A search cursor belongs to one query and folder listing."""

import re

from dataclasses import dataclass, field

from .library import DocumentLibrary
from .models import Anchor, DocumentError, Page

_MAX_HITS = 24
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


def _matches(page: Page, query: str):
    cuts = _number_cuts(page.text)
    end = 0
    for match in re.finditer(re.escape(query), page.text, re.IGNORECASE):
        if match.end() <= end:
            continue
        left, right = match.span()
        start, end = _trim(cuts, max(0, left - 256), min(len(page.text), right + 256))
        if start > left or end < right:
            # Keep the entire matched number, even when it extends beyond the context window.
            start = cuts[left][0] if left in cuts else left
            end = cuts[right][1] if right in cuts else right
            if start > 0 and start in cuts:
                # Include the number preceding a matched range separator.
                start = cuts[start - 1][0] if start - 1 in cuts else start - 1
        if end - start <= 1024:
            yield from _visible(page, start, end)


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

    async def scan(self, library: DocumentLibrary) -> list[Anchor]:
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
