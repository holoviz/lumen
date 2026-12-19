"""Direct reads of small collections. A search cursor belongs to one query and folder listing."""

import re

from dataclasses import dataclass, field

from .library import DocumentLibrary
from .models import Anchor, DocumentError, Page


def passages(page: Page, start: int = 0):
    """Split long lines at the anchor limit without normalizing the source text."""
    for block in page.blocks:
        end = block.start + len(block.text.rstrip('\r\n'))
        for offset in range(max(start, block.start), end, 1024):
            quote = page.text[offset:min(end, offset + 1024)]
            if quote.strip():
                yield page.resolve(quote, start=offset)


def _matches(page: Page, query: str):
    end = 0
    for match in re.finditer(re.escape(query), page.text, re.IGNORECASE):
        if match.end() <= end:
            continue
        start = max(0, match.start() - 256)
        end = match.end() + 256
        yield page.resolve(page.text[start:end], start=start)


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
            if not self.more:
                break
            key = self.documents[self.index]
            try:
                page = await library.read(key, self.page)
                if self.versions.setdefault(key, page.version) != page.version:
                    raise DocumentError('changed', 'PDF changed during search.')
                if page.status == 'needs_ocr':
                    self.errors.add('needs_ocr')
                for anchor in _matches(page, self.query):
                    if len(hits) >= 24:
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
