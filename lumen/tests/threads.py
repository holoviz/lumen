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


def _collect_here() -> bool:
    """Run gc.collect() and report whether this thread really ran a full collection."""
    me = threading.get_ident()
    ran = []

    def started(phase, info):
        if phase == "start" and info["generation"] == 2 and threading.get_ident() == me:
            ran.append(True)

    gc.callbacks.append(started)
    try:
        gc.collect()
    finally:
        gc.callbacks.remove(started)
    return bool(ran)


def collect(until: Callable[[], bool] | None = None, timeout: float = 5) -> bool:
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
    """
    deadline = time.monotonic() + timeout
    while True:
        collected = _collect_here()
        if until() if until is not None else collected:
            return True
        if time.monotonic() > deadline:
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
