"""Read strategy for a selected set, independent of the per-file parser limits."""

from dataclasses import dataclass
from enum import StrEnum

from .connectors.local import MAX_BYTES, MAX_FILES


class Tier(StrEnum):
    DIRECT = 'direct'
    INDEX = 'index'
    BACKGROUND = 'background'


@dataclass(frozen=True, slots=True)
class ReadPolicy:
    direct_files: int = MAX_FILES
    direct_bytes: int = MAX_BYTES
    direct_tokens: int = 32_000
    context_fraction: float = 0.25
    index_files: int = 200
    index_bytes: int = 500 * 1024**2
    index_pages: int = 5000
    confirm_files: int = 10_000
    confirm_bytes: int = 25 * 1024**3

    def __post_init__(self):
        limits = (self.direct_files, self.direct_bytes, self.direct_tokens, self.index_files,
                  self.index_bytes, self.index_pages, self.confirm_files, self.confirm_bytes)
        if (
            type(self.context_fraction) not in (int, float) or not 0 <= self.context_fraction <= 1 or
            any(type(n) is not int or n < 0 for n in limits)
        ):
            raise ValueError('Specify nonnegative limits and a context fraction between zero and one.')

    def choose(self, files, size, *, pages=None, tokens=None, remaining=None, origin='local') -> Tier:
        """Use measured upper bounds. Unknown page totals defer indexing to a worker."""
        if any(n is not None and (type(n) is not int or n < 0) for n in (files, size, pages, tokens, remaining)):
            raise ValueError('Counts must be nonnegative integers or unknown.')
        if origin not in ('local', 'upload') or files is None or size is None:
            return Tier.BACKGROUND
        if files > self.index_files or size > self.index_bytes or (pages is not None and pages > self.index_pages):
            return Tier.BACKGROUND
        if (
            files <= self.direct_files and size <= self.direct_bytes and
            tokens is not None and remaining is not None and
            tokens <= min(self.direct_tokens, remaining * self.context_fraction)
        ):
            return Tier.DIRECT
        return Tier.INDEX if pages is not None else Tier.BACKGROUND
