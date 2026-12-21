"""Private offline fixtures and metrics for direct and indexed document search."""

import asyncio

from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from . import worker
from .index import PassageIndex
from .library import DocumentLibrary, pdf_pages
from .models import Anchor
from .policy import Access, Policy
from .retrieval import IndexedLibrary, Search
from .store import SQLiteStore
from .text import TextEvidence


@dataclass(frozen=True)
class PDF:
    title: str
    data: bytes = field(repr=False)
    allowed: bool = True


def _publish(root, files, indexed):
    owner = SQLiteStore(root, 'eval', lambda *_: Access('owner', write=True))
    shared = owner.create_collection(Policy(readers=frozenset({'reader'}), assistant=True))
    private = owner.create_collection(Policy(assistant=True))
    index = PassageIndex(owner) if indexed else None
    profile = DocumentLibrary.parser_profile()

    def extract(stream, version):
        return pdf_pages(version, stream.read, worker.read_page, {}, lambda: None, worker.read_pages)

    for number, pdf in enumerate(files):
        target = owner.prepare(shared if pdf.allowed else private, str(number))
        with BytesIO(pdf.data) as stream:
            if index is None:
                owner.publish(target, stream, title=pdf.title, parser_profile=profile)
            else:
                index.publish(target, stream, title=pdf.title, parser_profile=profile, extract=extract)
    return owner.with_access(lambda *_: Access('reader'))


@asynccontextmanager
async def fixture_library(files: list[PDF], *, indexed: bool = False):
    """Publish even denied files, but search as a different, read-only principal."""
    with TemporaryDirectory() as root:
        store = await asyncio.to_thread(_publish, Path(root), files, indexed)
        library = IndexedLibrary(PassageIndex(store)) if indexed else DocumentLibrary(store)
        with library:
            yield library


@dataclass(frozen=True)
class Reference:
    """Ordinal within the visible documents and exact range, without text, titles or private IDs."""

    document: int
    page: int | None
    start: int
    end: int
    section: str | None = None


async def references(library, documents, citations) -> list[Reference]:
    """Reject any accepted citation outside the case or no longer backed by its source."""
    visible = {doc.document_id: (i, doc.title) for i, doc in enumerate(documents)}
    result = []
    for citation in citations:
        key = citation.document_id
        if key not in visible or visible[key][1] != citation.title or not await citation.verify(library):
            raise ValueError('Unverified document citation.')
        text = isinstance(citation, TextEvidence)
        result.append(Reference(visible[key][0], None if text else citation.page, citation.start,
                                citation.end, citation.locator if text else None))
    return result


@dataclass(frozen=True)
class Target:
    title: str
    page: int
    start: int
    quote: str

    def covers(self, ref: Reference | Anchor, title: str) -> bool:
        return (title == self.title and ref.page == self.page and ref.start <= self.start and
                ref.end >= self.start + len(self.quote))

    def matches(self, hit: Anchor, title: str) -> bool:
        return self.covers(hit, title) and hit.quote.startswith(self.quote, self.start - hit.start)


@dataclass(frozen=True)
class Ranking:
    rank: int | None
    complete: bool
    hits: int


async def rank(library, query: str, target: Target | None, allowed: set[str]) -> Ranking:
    """Consume every batch, including hits below the scoring cutoff, to check scope."""
    titles = {doc.document_id: doc.title for doc in await library.list()}
    if set(titles.values()) != allowed or len(titles) != len(allowed):
        raise ValueError('Unexpected document scope.')
    search = Search(query, tuple(titles))
    position, first = 0, None
    while search.more:
        for hit in await search.scan(library):
            position += 1
            if hit.document_id not in titles:
                raise ValueError('Forbidden document hit.')
            page = await library.read(hit.document_id, hit.page)
            if page.resolve(hit.quote, start=hit.start) != hit:
                raise ValueError('Stale or fabricated search hit.')
            if target and first is None and target.matches(hit, titles[hit.document_id]):
                first = position
    return Ranking(first, not search.errors, position)


def retrieval_metrics(rankings: list[Ranking]) -> dict[str, float]:
    """One relevant span per question. Missing ranks contribute zero to both metrics."""
    return {
        'recall@5': mean(r.rank is not None and r.rank <= 5 for r in rankings),
        'MRR@10': mean(1 / r.rank if r.rank and r.rank <= 10 else 0 for r in rankings),
        'coverage': mean(r.complete for r in rankings),
    }
