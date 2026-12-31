"""On-demand PDF reads from a trusted folder or an authorized project store."""

import asyncio
import os

from collections import OrderedDict
from importlib.metadata import PackageNotFoundError, version
from typing import Protocol
from uuid import UUID, uuid5

from . import worker
from .connectors.local import LocalFolder
from .extractors import ocr
from .extractors.pdf import LAYOUT
from .isolation import PodmanLauncher
from .jobs import HOSTED_PROFILE, PDFTables
from .models import (
    Document, DocumentError, Page, Snapshot, Version,
)
from .strategy import ReadPolicy, Tier


def _profile():
    try:
        return f"layout-v{LAYOUT}:pypdfium2-{version('pypdfium2')}:pypdf-{version('pypdf')}:scan-v1"
    except PackageNotFoundError as exc:
        raise DocumentError('missing_extra', 'Install lumen[docs] to read PDF pages.') from exc


def compatible_profile(current: str, base: str) -> bool:
    """An OCR or table publication still matches its underlying text parser."""
    return ocr.matches(current, base) or PDFTables.matches(current, base)


def _check_encoding(page):
    if getattr(page, 'ocr_reason', None) == 'encoding':
        raise DocumentError('unmappable', 'Page needs OCR. Sync with local OCR enabled.')


def first_error(group: BaseExceptionGroup) -> BaseException:
    """The first leaf of a TaskGroup failure, so callers see the original error."""
    exc: BaseException = group
    while isinstance(exc, BaseExceptionGroup):
        exc = exc.exceptions[0]
    return exc


async def _read_batches_concurrent(batch_reader, args, batches):
    slots = asyncio.Semaphore(min(4, os.cpu_count() or 1))

    async def one(numbers):
        async with slots:
            return numbers, await batch_reader(*args, numbers)

    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(one(numbers)) for numbers in batches]
    except* BaseException as errors:
        raise first_error(errors) from None
    return [task.result() for task in tasks]


def pdf_pages(version, load, reader, cached, check, batch_reader=None, *, count=None, validate=False):
    """Feed the synchronous index one page at a time on a worker thread."""
    data = None
    batch = {}
    with asyncio.Runner() as runner:
        number = 1
        while True:
            check()
            page = cached.get((version.extraction_id, number)) or batch.pop(number, None)
            if page is None:
                if data is None:
                    data = load()
                args = data, version.document_id, version.version, version.extraction_id
                if batch_reader and validate and count is None and number == 1:
                    pages = runner.run(batch_reader(*args, None))
                    for item in pages:
                        batch[item.page] = item
                    page = batch.pop(number)
                elif batch_reader and count and number < count:
                    # Fetch up to 4 batches concurrently while preserving page order.
                    remaining = [n for n in range(number, count + 1) if (version.extraction_id, n) not in cached]
                    chunks = [remaining[i:i + worker.MAX_BATCH] for i in range(0, min(len(remaining), 4 * worker.MAX_BATCH), worker.MAX_BATCH)]
                    if len(chunks) == 1:
                        batch.update(zip(chunks[0], runner.run(batch_reader(*args, chunks[0])), strict=True))
                    else:
                        for nums, pages in runner.run(_read_batches_concurrent(batch_reader, args, chunks)):
                            batch.update(zip(nums, pages, strict=True))
                    page = batch.pop(number)
                else:
                    page = runner.run(reader(*args, number))
            count = page.page_count
            yield page
            if number >= page.page_count:
                return
            number += 1


class Repository(Protocol):
    """Each read checks live permissions, including the assistant grant."""

    def list(self, *, assistant: bool) -> tuple[Document, ...]: ...

    def snapshot(self, document_id: str, *, assistant: bool) -> Snapshot: ...

    def resolve(
        self, document_id: str, *, version: str | None = None, extraction_id: str | None = None,
        assistant: bool,
    ) -> Version: ...


class DocumentLibrary:
    """Use one handle per session and event loop.

    Pass a session-bound repository for project assistant reads. The host still
    checks model consent and chat scope. Closing drops the cache and releases
    a local folder, but does not close the project's store.
    """

    def __init__(self, folder: LocalFolder | Repository, *, launcher: PodmanLauncher | None = None):
        if isinstance(folder, LocalFolder) and launcher is not None:
            raise ValueError('Hosted reads require a project repository.')
        self._launcher = launcher
        self._folder = folder
        self._lock = asyncio.Lock()
        self._closed = False
        self._cache: OrderedDict[tuple[str, int], Page] = OrderedDict()
        self._active: asyncio.Task | None = None

    @staticmethod
    def parser_profile() -> str:
        """Use this profile when publishing PDFs for the installed page reader."""
        return _profile()

    @classmethod
    def from_folder(cls, root: str | os.PathLike) -> 'DocumentLibrary':
        """Pin a trusted POSIX directory without following links. No PDFs are opened yet."""
        return cls(LocalFolder(root))

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self) -> None:
        self._closed = True
        if self._active is not None:
            self._active.cancel()
        if isinstance(self._folder, LocalFolder):
            self._folder.close()
        self._cache.clear()

    def _check_open(self):
        if self._closed:
            raise DocumentError('closed', 'Document library is closed.')

    async def list(self) -> tuple[Document, ...]:
        """Discover PDF metadata without reading contents or loading the optional parsers."""
        self._check_open()
        if isinstance(self._folder, LocalFolder):
            documents = await asyncio.to_thread(self._folder.list)
        else:
            documents = await asyncio.to_thread(self._folder.list, assistant=True)
        self._check_open()
        return documents

    def _lookup(self, document_id: str) -> tuple[Version, bytes | None]:
        """Only a local folder needs the bytes to identify the current version."""
        if isinstance(self._folder, LocalFolder):
            data, digest = self._folder.snapshot(document_id)
            profile = self.parser_profile()
            version_id = f'{digest}:{profile}'
            extraction_id = uuid5(UUID(document_id), version_id).hex
            return Version(document_id, version_id, extraction_id, profile), data
        current = self._folder.resolve(document_id, assistant=True)
        if current.parser_profile.startswith(HOSTED_PROFILE) and self._launcher is None:
            raise DocumentError('containment_required', 'Hosted documents require the matching sandbox launcher.')
        profile = self.parser_profile() if self._launcher is None else self._launcher.profile
        if not compatible_profile(current.parser_profile, profile):
            raise DocumentError('changed', 'Reprocess this document with the installed parser before reading it.')
        return current, None

    async def prepare_search(
        self, index, *, pages=None, tokens=None, remaining=None, origin='local', policy: ReadPolicy | None = None,
    ):
        """Choose a session reader for the current project selection.

        Re-evaluate after additions or a change in context. Index-on-add needs
        owner access. For background collections the host runs SyncJob and the
        reader searches only committed extractions.
        """
        # The retrieval adapters subclass DocumentLibrary.
        from .retrieval import IndexedLibrary

        if index.store is not self._folder:
            raise ValueError('Use the same session store for reads and indexing.')
        docs = await self.list()
        tier = (policy or ReadPolicy()).choose(
            len(docs), sum(d.size for d in docs), pages=pages, tokens=tokens, remaining=remaining, origin=origin,
        )
        if tier == Tier.DIRECT:
            return tier, self
        if tier == Tier.INDEX:
            for doc in docs:
                current, _ = await asyncio.to_thread(self._lookup, doc.document_id)
                cached = dict(self._cache)
                await asyncio.to_thread(self._promote, index, current, cached)
                self._check_open()
        return tier, IndexedLibrary(index)

    def _promote(self, index, current, cached):
        def load():
            return index.store.snapshot(current.document_id, version=current.version, assistant=True).data

        reader = self._launcher.read_page if self._launcher is not None else worker.read_page
        batch_reader = None if self._launcher is not None else worker.read_pages
        sources = pdf_pages(current, load, reader, cached, self._check_open, batch_reader)
        index.add(current, sources)

    async def read(self, document_id: str, page: int = 1) -> Page:
        """Recheck access and version even on cache hits."""
        async with self._lock:
            self._check_open()
            if type(page) is not int or page < 1:
                raise DocumentError('invalid_page', 'Pages start at 1.')
            current, data = await asyncio.to_thread(self._lookup, document_id)
            self._check_open()
            key = current.extraction_id, page
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]

            if data is None and ocr.native_profile(current.parser_profile) != current.parser_profile:
                # OCR evidence is immutable. Never rerun it on a cache miss.
                from .index import PassageIndex

                def indexed():
                    return PassageIndex(self._folder).read(document_id, page)

                result = await asyncio.to_thread(indexed)
                self._check_open()
                if result.extraction_id != current.extraction_id:
                    raise DocumentError('changed', 'The document changed. Retry the read.')
                return result
            if data is None:
                assert not isinstance(self._folder, LocalFolder)
                snapshot = await asyncio.to_thread(self._folder.snapshot, document_id, assistant=True)
                self._check_open()
                if snapshot.version != current:
                    raise DocumentError('changed', 'The document changed. Retry the read.')
                data = snapshot.data
            read_page = worker.read_page if self._launcher is None else self._launcher.read_page
            self._active = asyncio.create_task(read_page(
                data, document_id, current.version, current.extraction_id, page,
            ))
            try:
                result = await self._active
                _check_encoding(result)
            finally:
                self._active = None
            if not isinstance(self._folder, LocalFolder):
                await asyncio.to_thread(
                    self._folder.resolve, document_id, version=current.version,
                    extraction_id=current.extraction_id, assistant=True,
                )
            self._check_open()
            self._cache[key] = result
            while len(self._cache) > 16 or sum(len(p.text) for p in self._cache.values()) > 100_000:
                self._cache.popitem(last=False)
            return result
