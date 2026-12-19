"""Private, on-demand access to small local PDF collections."""

import asyncio
import os

from collections import OrderedDict
from importlib.metadata import PackageNotFoundError, version
from uuid import UUID, uuid5

from . import worker
from .connectors.local import LocalFolder
from .models import Document, DocumentError, Page


def _profile():
    try:
        return f"glyphs-v1:pypdfium2-{version('pypdfium2')}:pypdf-{version('pypdf')}"
    except PackageNotFoundError as exc:
        raise DocumentError('missing_extra', 'Install lumen[docs] to read PDF pages.') from exc


class DocumentLibrary:
    """Use one handle per session and event loop. Closing it releases the root and page cache."""

    def __init__(self, folder: LocalFolder):
        self._folder = folder
        self._lock = asyncio.Lock()
        self._closed = False
        self._cache: OrderedDict[tuple[str, int], Page] = OrderedDict()
        self._active: asyncio.Task | None = None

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
        self._folder.close()
        self._cache.clear()

    def _check_open(self):
        if self._closed:
            raise DocumentError('closed', 'Document library is closed.')

    async def list(self) -> tuple[Document, ...]:
        """Discover PDF metadata without reading contents or loading the optional parsers."""
        self._check_open()
        documents = await asyncio.to_thread(self._folder.list)
        self._check_open()
        return documents

    async def read(self, document_id: str, page: int = 1) -> Page:
        """Read one page by opaque ID. Recheck the file and folder limits even on cache hits."""
        async with self._lock:
            self._check_open()
            if type(page) is not int or page < 1:
                raise DocumentError('invalid_page', 'Pages start at 1.')
            data, digest = await asyncio.to_thread(self._folder.snapshot, document_id)
            profile = await asyncio.to_thread(_profile)
            self._check_open()
            version_id = f'{digest}:{profile}'
            extraction_id = uuid5(UUID(document_id), version_id).hex
            key = extraction_id, page
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]

            self._active = asyncio.create_task(worker.read_page(data, document_id, version_id, extraction_id, page))
            try:
                result = await self._active
            finally:
                self._active = None
            self._check_open()
            self._cache[key] = result
            while len(self._cache) > 16 or sum(len(p.text) for p in self._cache.values()) > 100_000:
                self._cache.popitem(last=False)
            return result
