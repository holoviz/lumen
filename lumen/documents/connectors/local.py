"""Metadata discovery and bounded reads relative to a pinned directory."""

import asyncio
import hashlib
import os
import stat
import threading
import weakref

from contextlib import ExitStack, closing, contextmanager
from fnmatch import fnmatchcase
from pathlib import Path
from uuid import uuid4, uuid5

from ..extractors.base import mime_type
from ..models import Document, DocumentError
from .base import Listing, RemoteItem

MAX_BYTES = 10 * 1024 * 1024
MAX_FILES = 10


@contextmanager
def _directory(parent, name):
    fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


def _open_root(root):
    if os.name != 'posix':
        raise NotImplementedError('Local PDF folders require POSIX descriptor-relative opens.')
    path = Path(root)
    if not os.fspath(root) or '..' in path.parts:
        raise ValueError('Specify a trusted directory without parent traversal.')
    with ExitStack() as stack:
        fd = stack.enter_context(_directory(None, path.anchor or '.'))
        for part in path.relative_to(path.anchor or '.').parts:
            fd = stack.enter_context(_directory(fd, part))
        return os.dup(fd)


def _entries(directory, ordered):
    with os.scandir(directory) as entries:
        if not ordered:
            # Direct reads stop at the entry cap without materializing the tree.
            yield from entries
            return
        ordered_entries = sorted(entries, key=lambda entry: entry.name)
    yield from ordered_entries


def _walk(directory, prefix=(), *, ordered=False):
    if len(prefix) > 32:
        raise DocumentError('limit', 'Folder nesting exceeds 32 levels.')
    before = os.fstat(directory)
    for entry in _entries(directory, ordered):
        parts = (*prefix, entry.name)
        info = entry.stat(follow_symlinks=False)
        yield parts, info
        if stat.S_ISDIR(info.st_mode):
            with _directory(directory, entry.name) as child:
                yield from _walk(child, parts, ordered=ordered)
    if os.fstat(directory).st_mtime_ns != before.st_mtime_ns:
        raise DocumentError('changed', 'Directory changed during discovery.')


def _check_file(info, expected):
    if not (
        stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and
        os.path.samestat(info, expected) and info.st_size == expected.st_size and
        info.st_mtime_ns == expected.st_mtime_ns and info.st_ctime_ns == expected.st_ctime_ns
    ):
        raise DocumentError('changed', 'PDF changed during read. Retry the request.')


def _snapshot(directory, parts, expected):
    name, *tail = parts
    if tail:
        with _directory(directory, name) as child:
            result = _snapshot(child, tail, expected)
            if not os.path.samestat(os.fstat(child), os.stat(name, dir_fd=directory, follow_symlinks=False)):
                raise DocumentError('changed', 'PDF directory changed during read.')
            return result
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOCTTY
    _check_file(os.stat(name, dir_fd=directory, follow_symlinks=False), expected)
    with os.fdopen(os.open(name, flags, dir_fd=directory), 'rb') as stream:
        _check_file(os.fstat(stream.fileno()), expected)
        data = bytearray()
        while chunk := stream.read(min(65536, expected.st_size + 1 - len(data))):
            data.extend(chunk)
            if len(data) > expected.st_size:
                raise DocumentError('changed', 'PDF grew during read.')
        _check_file(os.fstat(stream.fileno()), expected)
        _check_file(os.stat(name, dir_fd=directory, follow_symlinks=False), expected)
    if len(data) != expected.st_size:
        raise DocumentError('changed', 'Incomplete PDF snapshot.')
    if not data:
        raise DocumentError('empty', 'PDF contains no bytes.')
    return bytes(data)


def _remote(parts, info):
    key = f'{info.st_dev}:{info.st_ino}'
    if hasattr(info, 'st_birthtime_ns'):
        key += f':{info.st_birthtime_ns}'
    validator = f'{key}:{info.st_mtime_ns}:{info.st_ctime_ns}:{info.st_size}'
    return RemoteItem(key, parts[-1], info.st_size, mime_type(parts[-1]), validator,
                      locator=os.fsencode('/'.join(parts)).hex())


class LocalFolder:
    def __init__(self, root):
        self._namespace = uuid4()
        self._lock = threading.Lock()
        self._fd = _open_root(root)
        self._close = weakref.finalize(self, os.close, self._fd)

    def close(self):
        with self._lock:
            self._close()

    @contextmanager
    def _scan(self):
        # A cancelled to_thread call can outlive close(). Give each scan its own fd.
        with self._lock:
            if not self._close.alive:
                raise DocumentError('closed', 'Document library is closed.')
            root = os.dup(self._fd)
        try:
            # Reopen '.' so concurrent scans don't share the directory offset of the duplicated fd.
            with _directory(root, '.') as directory:
                files = {}
                total = 0
                for count, (parts, info) in enumerate(_walk(directory), 1):
                    if count > 10000:
                        raise DocumentError('limit', 'Folder exceeds 10,000 entries.')
                    if not (stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and parts[-1].lower().endswith('.pdf')):
                        continue
                    total += info.st_size
                    if total > MAX_BYTES or len(files) >= MAX_FILES:
                        raise DocumentError('limit', 'Direct reads support at most 10 PDFs and 10 MiB total.')
                    key = uuid5(self._namespace, os.fsencode('/'.join(parts)).hex()).hex
                    files[key] = (parts, info)
                yield directory, files
        except OSError as exc:
            raise DocumentError('unavailable', 'Cannot safely access the local PDF folder.') from exc
        finally:
            os.close(root)

    def list(self) -> tuple[Document, ...]:
        with self._scan() as (_, files):
            return tuple(
                Document(key, parts[-1], info.st_size)
                for key, (parts, info) in sorted(files.items(), key=lambda item: item[1][0])
            )

    def snapshot(self, document_id: str) -> tuple[bytes, str]:
        with self._scan() as (directory, files):
            if document_id not in files:
                raise DocumentError('unavailable', 'Unknown or unavailable document.')
            data = _snapshot(directory, *files[document_id])
            return data, hashlib.sha256(data).hexdigest()


class LocalConnector:
    """One operator-approved POSIX root, including a mounted network share.

    Never treat an empty replacement directory under a lost mount as a
    successful scan. Reopening also catches a changed root after a restart.
    """

    def __init__(self, root, *, subfolder='', globs=()):
        self._root = Path(root).absolute()
        self._globs = globs
        if subfolder and any(p in ('', '.', '..') for p in subfolder.split('/')):
            raise ValueError('Specify a relative subfolder.')
        self._parts = subfolder.split('/') if subfolder else ()
        fd = _open_root(root)
        try:
            info = os.fstat(fd)
        finally:
            os.close(fd)
        self.root_id = self.source_id = f'local:{info.st_dev}:{info.st_ino}'
        if self._parts:
            with self._open() as folder:
                self.source_id = f'{self.root_id}:{os.fstat(folder).st_ino}'
        self._lock = threading.Lock()
        self._pages = None
        self._cursor = None
        self._limit = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @contextmanager
    def _open(self):
        fd = _open_root(self._root)
        try:
            info = os.fstat(fd)
            if self.root_id != f'local:{info.st_dev}:{info.st_ino}':
                raise DocumentError('unavailable', 'The approved mount changed.')
            with ExitStack() as stack:
                folder = fd
                for part in self._parts:
                    folder = stack.enter_context(_directory(folder, part))
                    if os.fstat(folder).st_dev != info.st_dev:
                        raise DocumentError('unavailable', 'Configure nested mounts separately.')
                if self.source_id != self.root_id and self.source_id != f'{self.root_id}:{os.fstat(folder).st_ino}':
                    raise DocumentError('unavailable', 'The selected folder changed.')
                yield folder
        finally:
            os.close(fd)

    def check_mount(self):
        with self._open():
            pass

    @staticmethod
    def _discover(directory, cursor, limit, globs=()):
        # Own a separate descriptor across pages without retaining the connector.
        with _directory(directory, '.') as root:
            device = os.fstat(root).st_dev
            batch = []
            digest = hashlib.sha256()
            for parts, info in _walk(root, ordered=True):
                if info.st_dev != device:
                    raise DocumentError('unavailable', 'Configure nested mounts separately.')
                if not (stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and mime_type(parts[-1])):
                    continue
                if globs and not any(fnmatchcase(parts[-1], pattern) for pattern in globs):
                    continue
                if len(batch) == limit:
                    yield Listing(tuple(batch), digest.hexdigest())
                    batch.clear()
                item = _remote(parts, info)
                digest.update(f'{item.locator}:{item.validator};'.encode())
                if cursor is None:
                    batch.append(item)
                elif digest.hexdigest() == cursor:
                    # Replay the exact file prefix, independent of the old page size.
                    cursor = None
            if cursor is not None:
                raise DocumentError('changed', 'Folder changed since the checkpoint.')
            yield Listing(tuple(batch), complete=True)

    def _reset(self):
        if self._pages is not None:
            self._close()
            self._pages = None

    def close(self):
        with self._lock:
            self._reset()

    def _page(self, cursor, limit):
        with self._lock, self._open() as root:
            if self._pages is None or cursor is None or cursor != self._cursor or limit != self._limit:
                self._reset()
                self._pages = self._discover(root, cursor, limit, self._globs)
                self._close = weakref.finalize(self, self._pages.close)
                self._limit = limit
            try:
                page = next(self._pages)
            except (OSError, DocumentError):
                self._reset()
                raise
            self._cursor = page.cursor
            if page.complete:
                self._reset()
            return page

    async def list_page(self, cursor: str | None, limit: int) -> Listing:
        return await asyncio.to_thread(self._page, cursor, limit)

    def content_fingerprint(self, external_id, max_bytes) -> tuple[str, str]:
        """Find the live file by ID even if it moved since discovery."""
        with self._open() as root, closing(self._discover(root, None, 256, self._globs)) as pages:
            for page in pages:
                for item in page.items:
                    if item.external_id == external_id:
                        if item.size > max_bytes:
                            raise DocumentError('limit', 'PDF exceeds the transfer limit.')
                        return hashlib.sha256(self._read(item, True)).hexdigest(), item.validator
        raise DocumentError('unavailable', 'Unknown or unavailable document.')

    def _read(self, item, download):
        try:
            parts = os.fsdecode(bytes.fromhex(item.locator)).split('/')
        except ValueError as exc:
            raise DocumentError('unavailable', 'Invalid folder item.') from exc
        if any(part in ('', '.', '..') or '\x00' in part for part in parts) or not mime_type(parts[-1]):
            raise DocumentError('unavailable', 'Invalid folder item.')
        with self._open() as root, ExitStack() as stack:
            directory = root
            for name in parts[:-1]:
                directory = stack.enter_context(_directory(directory, name))
            info = os.stat(parts[-1], dir_fd=directory, follow_symlinks=False)
            _check_file(info, info)
            actual = _remote(parts, info)
            if actual != item or info.st_dev != os.fstat(root).st_dev:
                raise DocumentError('changed', 'File changed after discovery.')
            if download:
                return _snapshot(root, parts, info)
            # Metadata access alone does not establish read permission.
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOCTTY
            fd = os.open(parts[-1], flags, dir_fd=directory)
            stack.callback(os.close, fd)
            _check_file(os.fstat(fd), info)
            return actual

    async def stat(self, item: RemoteItem) -> RemoteItem:
        return await asyncio.to_thread(self._read, item, False)

    async def stream(self, item: RemoteItem, max_bytes: int):
        if item.size > max_bytes:
            raise DocumentError('limit', 'PDF exceeds the transfer limit.')
        data = await asyncio.to_thread(self._read, item, True)
        for start in range(0, len(data), 65536):
            yield data[start:start + 65536]
