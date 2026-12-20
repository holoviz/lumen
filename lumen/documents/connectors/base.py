"""Provider metadata is private. Only the label is suitable for display as plain text."""

from __future__ import annotations

import math

from collections.abc import (
    AsyncGenerator, AsyncIterator, Callable, Mapping,
)
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from .transport import Transport


class ConnectionDenied(PermissionError):
    """Suspend all publications from this connection, even during an item read."""

    def __init__(self):
        super().__init__('Document connection unavailable. Check access and destination policy.')


@dataclass(frozen=True, slots=True, repr=False)
class RemoteConnection:
    """Worker-only inputs to a remote StorageConnector factory.

    Resolve credentials at use time. Never fall back to a default provider
    chain. Only source_id belongs in a job or a public configuration.
    """

    source_id: str
    location: Mapping[str, str]
    credentials: Callable[[], Mapping[str, str]]
    transport: Callable[[], Transport]


@dataclass(frozen=True, slots=True)
class RemoteItem:
    external_id: str = field(repr=False)
    label: str
    size: int
    mime: str
    validator: str = field(repr=False)
    version: str | None = field(default=None, repr=False)
    locator: str = field(default='', repr=False)
    # Provider mtime (Unix seconds) is a fallback only for providers without a content hash.
    changed_at: float | None = field(default=None, repr=False)
    content_hash: str | None = field(default=None, repr=False)

    @property
    def fingerprint(self) -> str | None:
        if self.content_hash is not None:
            return f'hash:{self.content_hash}'
        if self.changed_at is not None:
            return f'stat:{self.size}:{float(self.changed_at)}'
        return None

    def __post_init__(self):
        if not all(isinstance(s, str) for s in (self.external_id, self.label, self.mime, self.validator, self.locator)):
            raise ValueError('Provide text metadata for each item.')
        if not self.external_id.strip() or not self.validator.strip() or type(self.size) is not int or self.size < 0:
            raise ValueError('Provide a stable ID, validator and nonnegative byte count.')
        if self.content_hash is not None and (not isinstance(self.content_hash, str) or not self.content_hash.strip()):
            raise ValueError('Provide a nonblank content hash.')
        if self.changed_at is not None and (
            type(self.changed_at) not in (int, float) or not math.isfinite(self.changed_at)
        ):
            raise ValueError('Provide a finite change time in Unix seconds.')
        name = self.label.replace('\\', '/').rsplit('/', 1)[-1]
        if any(marker in self.label for marker in ('://', '?', '#')):
            name = 'Document'
        label = ''.join(c for c in name if c.isprintable()).strip()[:255]
        object.__setattr__(self, 'label', label or 'Document')


@dataclass(frozen=True, slots=True)
class Listing:
    """Only an explicit complete terminal page certifies an exhaustive scan."""

    items: tuple[RemoteItem, ...]
    cursor: str | None = field(default=None, repr=False)
    complete: bool = False


class StorageConnector(Protocol):
    """Bind one approved location to a stable, non-secret source_id.

    Raise ConnectionDenied for revoked credentials, PermissionError for
    a single inaccessible item, TransientError for retryable
    failures and DocumentError('changed', ...) on conditional read failure.
    Never put credentials or signed links in locators, IDs or cursors.
    """

    source_id: str

    async def list_page(self, cursor: str | None, limit: int) -> Listing: ...

    async def stat(self, item: RemoteItem) -> RemoteItem: ...

    def stream(self, item: RemoteItem, max_bytes: int) -> AsyncGenerator[bytes, None]: ...


class RangeConnector(StorageConnector, Protocol):
    """Conditional byte interval [start, stop)."""

    def read_range(self, item: RemoteItem, start: int, stop: int) -> AsyncIterator[bytes]: ...


class ChangeFeed(StorageConnector, Protocol):
    """Delta pages carry explicit removals. Absence from a delta means nothing."""

    async def changes(self, cursor: str | None, limit: int) -> tuple[Listing, tuple[str, ...]]: ...
