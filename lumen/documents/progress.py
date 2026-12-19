"""Persist only counts and known error codes, never parser or provider messages."""

from dataclasses import dataclass
from enum import StrEnum


class Failure(StrEnum):
    CHANGED = 'changed'
    UNAVAILABLE = 'unavailable'
    CONTAINMENT = 'containment_required'
    LIMIT = 'limit'
    PAGES = 'page_limit'
    PIXELS = 'pixel_limit'
    MEMORY = 'memory_limit'
    OUTPUT = 'output_limit'
    TIMEOUT = 'timeout'
    MISSING_EXTRA = 'missing_extra'
    ENCRYPTED = 'encrypted'
    CORRUPT = 'corrupt'
    EMPTY = 'empty'
    PARSER = 'parser_failed'
    EXPIRED = 'lease_expired'
    TRANSIENT = 'transient'
    FAILED = 'failed'


@dataclass(frozen=True, slots=True)
class Progress:
    id: str
    stage: str
    state: str
    attempt: int
    completed: int
    total: int
    error: Failure | None
    ready: float
    expires: float | None

    @classmethod
    def from_row(cls, row):
        return cls(
            row['id'], row['stage'], row['state'], row['attempt'], row['completed'], row['total'],
            Failure(row['error']) if row['error'] else None, row['ready'], row['expires'],
        )
