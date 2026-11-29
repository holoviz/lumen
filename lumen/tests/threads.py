"""
Bounds the native threads a test process holds.

Each in-memory DuckDB connection runs its own thread pool, one thread per
core, and the sources holding them sit in reference cycles (param watchers,
editors, pipelines), so the threads only go when a full garbage collection
runs. Between full collections one process running ``tests/evals`` reached
2,000 threads on an 18-core machine, and on macOS runners a worker that
reaches the limit fails with ``RuntimeError: can't start new thread``.
"""
import gc

import pytest

try:
    import psutil
except ImportError:
    psutil = None

# Collect once the process holds this many more threads than after the last collection
THREAD_GROWTH = 100

_process = psutil.Process() if psutil else None
_baseline = [0]


@pytest.fixture(autouse=True)
def collect_unreachable_threads():
    yield
    if _process is None:
        return
    if _process.num_threads() - _baseline[0] >= THREAD_GROWTH:
        gc.collect()
        _baseline[0] = _process.num_threads()
