"""
Sharing DuckDB connections between threads.

A DuckDB connection object runs one call at a time: duckdb 2 refuses a second
concurrent call on it ("connection is busy with another call"), and the
Python objects registered on it (``register``, ``from_df``, ``from_arrow``)
live in maps it changes without a lock. So Lumen never uses the default
connection behind the module-level ``duckdb.sql``, ``duckdb.execute`` and
the like, runs each statement on a cursor of its own that only its thread
uses, and calls a connection other threads share (``cursor``, ``close``,
exposing a frame, ``query``) only under ``lock(connection)``.

With the GIL off that is not enough: the released duckdb binding keeps
process-wide state without locks of its own (nanobind's object registry, its
import cache), so any two calls into it can corrupt it, even on separate
databases. panel-flowdash's ``duckdb_guard`` serialises every call into the
binding with one process-wide lock when the GIL is off; Lumen enables it and
takes its per-connection locks from it, so FlowDash and Lumen hold the same
lock for a connection they share.

duckdb 1 waits for a concurrent call instead of refusing it and is not
guarded by panel-flowdash, so there ``lock`` is a no-op and connections are
shared as before.
"""
from __future__ import annotations

import threading
import weakref

from contextlib import nullcontext
from typing import Any

import duckdb
import pandas as pd

_SERIALIZE = int(duckdb.__version__.partition('.')[0]) >= 2

try:
    from panel_flowdash import duckdb_guard as _guard
except ImportError:
    # panel-flowdash releases before the guard
    _guard = None
else:
    _guard.enable()

_locks: weakref.WeakKeyDictionary[Any, threading.RLock] = weakref.WeakKeyDictionary()
_locks_lock = threading.Lock()


def lock(connection):
    """The lock to hold for a call on ``connection`` while other threads may use it too."""
    if not _SERIALIZE:
        return nullcontext()
    if _guard is not None:
        return _guard.connection_lock(connection)
    with _locks_lock:
        if (held := _locks.get(connection)) is None:
            held = _locks[connection] = threading.RLock()
        return held


def cursor(connection):
    """A new cursor of ``connection``, for one thread to run statements on."""
    with lock(connection):
        return connection.cursor()


def close(connection) -> None:
    with lock(connection):
        connection.close()


def _copy_on_write() -> bool:
    return int(pd.__version__.partition('.')[0]) >= 3 or pd.options.mode.copy_on_write is True


def own(data: Any) -> Any:
    """
    ``data`` as DuckDB may keep reading it: a pandas frame is copied, so
    the caller changing its frame later, even in place, never changes what
    DuckDB reads. With copy-on-write (always on from pandas 3) a shallow copy
    is enough, since a write then copies the written column; without it the
    copy has to be deep. Arrow and polars data is immutable already.
    """
    if isinstance(data, pd.DataFrame):
        return data.copy(deep=not _copy_on_write())
    return data


def expose(connection, name: str, data: Any) -> None:
    """Make ``data``, a frame or Arrow object, readable as the view ``name`` on ``connection``."""
    with lock(connection):
        relation = connection.from_df(own(data)) if isinstance(data, pd.DataFrame) else connection.from_arrow(data)
        relation.to_view(name)
        # Its source handle unregisters itself from the connection when freed, so that happens under the lock too
        del relation
