"""Metadata discovery and bounded reads relative to a pinned directory."""

import hashlib
import os
import stat
import threading
import weakref

from contextlib import ExitStack, contextmanager
from pathlib import Path
from uuid import uuid4, uuid5

from ..models import Document, DocumentError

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


def _walk(directory, prefix=()):
    if len(prefix) > 32:
        raise DocumentError('limit', 'Folder nesting exceeds 32 levels.')
    with os.scandir(directory) as entries:
        for entry in entries:
            parts = (*prefix, entry.name)
            info = entry.stat(follow_symlinks=False)
            yield parts, info
            if stat.S_ISDIR(info.st_mode):
                with _directory(directory, entry.name) as child:
                    yield from _walk(child, parts)


def _check_file(info, expected):
    if not (
        stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and
        os.path.samestat(info, expected) and info.st_size == expected.st_size and
        info.st_mtime_ns == expected.st_mtime_ns and info.st_ctime_ns == expected.st_ctime_ns
    ):
        raise DocumentError('changed', 'PDF changed during read. Retry the request.')


def _snapshot(directory, parts, expected):
    # Only names obtained from scandir reach open(), never a caller's ID or path.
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
        digest = hashlib.sha256()
        data = bytearray()
        while chunk := stream.read(min(65536, expected.st_size + 1 - len(data))):
            data.extend(chunk)
            if len(data) > expected.st_size:
                raise DocumentError('changed', 'PDF grew during read.')
            digest.update(chunk)
        _check_file(os.fstat(stream.fileno()), expected)
        _check_file(os.stat(name, dir_fd=directory, follow_symlinks=False), expected)
    if len(data) != expected.st_size:
        raise DocumentError('changed', 'Incomplete PDF snapshot.')
    if not data:
        raise DocumentError('empty', 'PDF contains no bytes.')
    return bytes(data), digest.hexdigest()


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
            return _snapshot(directory, *files[document_id])
