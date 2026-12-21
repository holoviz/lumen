"""Private local files. Neither external IDs nor filenames enter storage paths."""

import hashlib
import os
import re
import stat

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4

if os.name == 'posix':
    import fcntl

from .models import DocumentError


def project_directory(root: Path, project: str, static_roots: tuple[Path, ...]) -> Path:
    if os.name != 'posix':
        raise NotImplementedError('The document store requires a local POSIX filesystem.')
    if isinstance(static_roots, (str, bytes, os.PathLike)):
        raise TypeError('Pass a collection of paths for static_roots, not a single path.')
    if not isinstance(project, str) or not project.strip() or not root.is_absolute() or str(root).startswith('//'):
        raise ValueError('Specify a project and an absolute local state directory.')
    directory = root.resolve() / hashlib.sha256(project.encode()).hexdigest()
    for static in static_roots:
        served = Path(static).resolve()
        if directory.is_relative_to(served) or served.is_relative_to(directory):
            raise ValueError('Document state must be outside static roots.')
    for path in (directory, directory / 'blobs'):
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = path.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise ValueError('Document state requires a private directory.')
    return directory


@contextmanager
def initializing(directory: Path) -> Iterator[None]:
    # Concurrent transitions to WAL can fail immediately, ignoring SQLite's busy timeout.
    with os.fdopen(os.open(directory / 'initialize.lock', os.O_WRONLY | os.O_CREAT, 0o600), 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@dataclass(frozen=True, slots=True)
class StagedBlob:
    path: Path
    digest: str
    size: int

    def install(self) -> str:
        key = uuid4().hex
        self.path.replace(self.path.with_name(key))
        directory = os.open(self.path.parent, os.O_DIRECTORY | os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        return key


@contextmanager
def stage(directory: Path, source: BinaryIO, limit: int) -> Iterator[StagedBlob]:
    """Keep the inode locked across rename and the caller's pointer commit."""
    path = directory / f'{uuid4().hex}.part'
    with os.fdopen(os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600), 'wb') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX)
            if not path.exists():  # A sweep won the race between creation and flock.
                raise DocumentError('changed', 'Retry staging the document.')
            digest = hashlib.sha256()
            size = 0
            while True:
                chunk = source.read(min(65536, limit + 1 - size))
                if chunk == b'':
                    break
                if chunk is None:
                    raise BlockingIOError('Document source is not ready.')
                size += len(chunk)
                if size > limit:
                    raise DocumentError('limit', 'Document exceeds the configured byte limit.')
                digest.update(chunk)
                stream.write(chunk)
            if not size:
                raise DocumentError('empty', 'Document contains no bytes.')
            stream.flush()
            os.fsync(stream)
            yield StagedBlob(path, digest.hexdigest(), size)
        finally:
            path.unlink(missing_ok=True)


def sweep(directory: Path, live: set[str], referenced: Callable[[str], bool]) -> None:
    """Recheck references after locking: another writer may just have committed."""
    for path in directory.iterdir():
        if path.name in live or not re.fullmatch(r'[0-9a-f]{32}(?:\.part)?', path.name):
            continue
        try:
            with path.open('rb') as stream:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if not referenced(path.name):
                    path.unlink()
        except (FileNotFoundError, BlockingIOError):
            continue
