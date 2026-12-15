"""
Bounds the native threads a test process holds, and collects garbage
reliably while other threads run.

Each in-memory DuckDB connection runs its own thread pool, one thread per
core, and the sources holding them sit in reference cycles (param watchers,
editors, pipelines), so the threads only go when a full garbage collection
runs. Between full collections one process running ``tests/evals`` reached
2,000 threads on an 18-core machine, and on macOS runners a worker that
reaches the limit fails with ``RuntimeError: can't start new thread``.
"""
import gc
import threading
import time

from collections.abc import Callable

import pytest

try:
    import psutil
except ImportError:
    psutil = None

# Collect once the process holds this many more threads than after the last collection
THREAD_GROWTH = 500

_process = psutil.Process() if psutil else None
_baseline = [0]


# Full collections started per thread, counted by one callback registered at
# import so that no thread adds to or removes from gc.callbacks while another
# thread's collection iterates it.
_full_collections: dict[int, int] = {}


def _count_full_collection(phase, info):
    if phase == "start" and info["generation"] == 2:
        me = threading.get_ident()
        _full_collections[me] = _full_collections.get(me, 0) + 1


gc.callbacks.append(_count_full_collection)


def _collect_here() -> bool:
    """Run gc.collect() and report whether this thread really ran a full collection."""
    me = threading.get_ident()
    before = _full_collections.get(me, 0)
    gc.collect()
    return _full_collections.get(me, 0) > before


def collect(until: Callable[[], bool] | None = None, timeout: float = 5, collections: int = 20) -> bool:
    """
    Collect garbage until ``until()`` holds or, without it, until this thread
    has really run a full collection. Returns whether that happened in time.

    ``gc.collect()`` returns at once without collecting anything while another
    thread is mid-collection, and Lumen's executor and event loop threads run
    Python code that triggers automatic collections at any moment, so a single
    call does not guarantee that earlier garbage is gone. Objects freed by
    another thread's collection run their finalizers on that thread, so a
    test waiting on a finalizer passes ``until`` rather than asserting right
    after one collection.

    ``timeout`` bounds the time spent waiting on other threads and
    finalizers, not the collections this thread runs: late in a test run one
    full collection of the worker's heap takes a second or more, so a wall
    clock budget fails a test whose objects were never kept alive. Giving up
    after ``collections`` full collections here still fails a real leak.
    """
    start = time.monotonic()
    own = 0.0
    runs = 0
    while True:
        before = time.monotonic()
        collected = _collect_here()
        if collected:
            own += time.monotonic() - before
            runs += 1
        done = until() if until is not None else collected
        if done:
            return True
        if runs >= collections or time.monotonic() - start - own > timeout:
            return False
        time.sleep(0.01)


@pytest.fixture(autouse=True)
def collect_unreachable_threads():
    yield
    if _process is None:
        return
    if _process.num_threads() - _baseline[0] >= THREAD_GROWTH:
        collect()
        _baseline[0] = _process.num_threads()
