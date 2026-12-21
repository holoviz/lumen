"""Text-only evidence for offline document fixtures."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING
from uuid import uuid4

from .chunking import SectionAnchor, fold
from .models import Document, DocumentError

if TYPE_CHECKING:
    from .retrieval import Search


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

    def scan(self, search: Search, limit: int) -> list[TextEvidence]:
        phrase = fold(search.query)
        hits = []
        for section in self.sections.values():
            if section.document_id not in search.documents or not phrase or phrase not in fold(section.quote):
                continue
            if len(hits) == limit:
                search.errors.add('truncated')
                break
            hits.append(section)
        search.index = len(search.documents)
        search.matched = bool(hits)
        return hits

    def close(self):
        self.sections.clear()
        self.documents = ()
