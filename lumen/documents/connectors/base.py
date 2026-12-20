"""Provider metadata is private. Only the label is suitable for display as plain text."""

from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True, slots=True)
class RemoteItem:
    external_id: str = field(repr=False)
    label: str
    size: int
    mime: str
    validator: str = field(repr=False)
    version: str | None = field(default=None, repr=False)
    locator: str = field(default='', repr=False)

    def __post_init__(self):
        if not all(isinstance(s, str) for s in (self.external_id, self.label, self.mime, self.validator, self.locator)):
            raise ValueError('Provide text metadata for each item.')
        if not self.external_id.strip() or not self.validator.strip() or type(self.size) is not int or self.size < 0:
            raise ValueError('Provide a stable ID, validator and nonnegative byte count.')
        name = self.label.replace('\\', '/').rsplit('/', 1)[-1]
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

    Raise PermissionError on explicit denial, TransientError for retryable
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
