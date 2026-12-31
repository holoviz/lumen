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
import inspect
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

# Full collections after which collect() gives up, once its timeout has also passed
DEFAULT_COLLECTIONS = 20

_process = psutil.Process() if psutil else None
_baseline = [0]

# Module-local so that tests can drive collect()'s retry policy deterministically
_clock = time.monotonic
_sleep = time.sleep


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


def referrer_chains(*objs, depth: int = 6, width: int = 3) -> str:
    """
    Describe what keeps each of ``objs`` alive as chains of type names, from
    the object towards its referrers, following up to ``width`` referrers per
    step to ``depth`` steps. Only types are reported, so the result is safe
    to put in a failure message. This function's own frames are not followed.
    """
    lines = []
    own_code = {referrer_chains.__code__}
    own_ids = {id(objs)}

    def step(obj, seen, level):
        label = type(obj).__name__
        if inspect.isframe(obj):
            label = f"frame:{obj.f_code.co_name}"
        if level >= depth:
            return [label + " <- ..."]
        seen = seen | {id(obj)}
        found = gc.get_referrers(obj)
        own_ids.add(id(found))
        referrers = [
            r for r in found
            if id(r) not in seen and id(r) not in own_ids
            and not (inspect.isframe(r) and r.f_code in own_code)
        ]
        own_ids.add(id(referrers))
        del found
        if not referrers:
            return [label]
        chains = []
        followed = referrers[:width]
        own_ids.add(id(followed))
        for r in followed:
            chains.extend(f"{label} <- {c}" for c in step(r, seen, level + 1))
        return chains

    own_code.add(step.__code__)
    for obj in objs:
        if obj is None:
            continue
        lines.extend(step(obj, set(), 0))
    return "; ".join(lines) or "nothing"


def collect(
    until: Callable[[], bool] | None = None,
    timeout: float = 5,
    collections: int | None = None,
    report: dict[str, float] | None = None,
) -> bool:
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

    ``timeout`` bounds the time spent outside this thread's full collections,
    waiting for other threads and finalizers. Late in a test run one full
    collection of the worker's heap can take a second or more, and an object
    that only becomes garbage during one collection (a finalizer drops the
    last reference to it) needs another, which a wall clock budget could cut
    off. So the retries are also capped: by default at 20 full collections,
    but not before ``timeout`` seconds have passed, so that a release by
    another thread shortly after a run of fast collections is still seen. An
    explicit ``collections`` is a hard cap and must be at least 1. Giving up
    after the cap still fails a real leak. ``report`` is updated after every
    attempt with ``attempts``, ``full`` (full collections run here),
    ``collecting`` (seconds in them) and ``outside_gc`` (all other elapsed
    seconds, including retry sleeps; the quantity ``timeout`` bounds), for
    failure messages.
    """
    if collections is not None and collections < 1:
        raise ValueError(f"collections must be at least 1, got {collections}")
    start = _clock()
    own = 0.0
    runs = 0
    attempts = 0
    while True:
        before = _clock()
        collected = _collect_here()
        took = _clock() - before
        attempts += 1
        if collected:
            own += took
            runs += 1
        elapsed = _clock() - start
        outside_gc = elapsed - own
        if report is not None:
            report.update(attempts=attempts, full=runs, collecting=own, outside_gc=outside_gc)
        done = until() if until is not None else collected
        if done:
            return True
        if outside_gc > timeout:
            return False
        if collections is not None:
            if runs >= collections:
                return False
        elif runs >= DEFAULT_COLLECTIONS and elapsed > timeout:
            return False
        _sleep(0.01)


@pytest.fixture(autouse=True)
def collect_unreachable_threads():
    yield
    if _process is None:
        return
    if _process.num_threads() - _baseline[0] >= THREAD_GROWTH:
        collect()
        _baseline[0] = _process.num_threads()


def hammer(
    fn: Callable[[int, int], object], *, threads: int = 8, rounds: int = 200,
    before_round: Callable[[], object] | None = None,
) -> None:
    """
    Calls ``fn(thread, round)`` from ``threads`` threads for ``rounds`` rounds,
    lining the threads up on a barrier before each round so they collide, and
    raises the first error a call raised. ``before_round`` runs once before
    each round, while every thread waits.
    """
    barrier = threading.Barrier(threads, action=before_round)
    errors: list[BaseException] = []

    def run(index: int) -> None:
        for round_ in range(rounds):
            try:
                barrier.wait()
            except threading.BrokenBarrierError:
                return
            try:
                fn(index, round_)
            except BaseException as e:
                errors.append(e)
                barrier.abort()
                return

    workers = [threading.Thread(target=run, args=(index,), daemon=True) for index in range(threads)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(60)
    if errors:
        raise errors[0]
    assert not any(worker.is_alive() for worker in workers), "hammer threads did not finish"
