import asyncio
import threading
import time

from concurrent.futures import ThreadPoolExecutor

import pytest

from lumen.tests.flowdash import _stall
from lumen.tests.flowdash._stall import (
    LoopWatch, diagnostics, enabled, executor_counts, thread_stacks,
)


@pytest.fixture
def running_loop():
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    yield loop
    if loop.is_running():
        loop.call_soon_threadsafe(loop.stop)
    thread.join(5)
    if not loop.is_closed():
        loop.close()


def _wait(condition, timeout=5):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.01)


@pytest.mark.parametrize(("value", "expected"), [
    ("", False), ("0", False), ("false", False), (" No ", False), ("1", True), ("true", True),
])
def test_enabled_reads_the_environment(monkeypatch, value, expected):
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.setenv("LUMEN_UI_DIAGNOSTICS", value)
    assert enabled() is expected


def test_a_live_loop_answers_its_probes(running_loop):
    watch, since = LoopWatch(), time.time()
    watch._probe("server a", running_loop)
    _wait(lambda: watch._loops[running_loop][2] is None)
    report = watch.report(since)
    assert report.startswith("server a: 1 probes, worst lag")
    assert "BLOCKED NOW" not in report
    assert "last probe answered at" in report


def test_a_blocked_loop_is_reported_with_its_wait(running_loop):
    watch, since, release = LoopWatch(), time.time(), threading.Event()
    running_loop.call_soon_threadsafe(release.wait, 5)
    watch._probe("server a", running_loop)
    time.sleep(_stall.SLOW + 0.1)
    assert "BLOCKED NOW: a probe sent at" in watch.report(since)
    release.set()
    _wait(lambda: watch._loops[running_loop][2] is None)
    report = watch.report(since)
    assert "BLOCKED NOW" not in report
    assert " lag 0." in report or " lag 1." in report


@pytest.mark.parametrize("state", ["stopped", "closed"])
def test_a_loop_that_ended_is_not_reported_as_blocked(running_loop, state):
    watch, since = LoopWatch(), time.time()
    running_loop.call_soon_threadsafe(running_loop.stop)
    _wait(lambda: not running_loop.is_running())
    if state == "closed":
        running_loop.close()
    # A probe sent to a stopped loop is never answered.
    watch._loops[running_loop] = ["server a", [], time.time() - 30]
    report = watch.report(since)
    assert "BLOCKED NOW" not in report
    assert report.splitlines()[1] == f"  {state}"


def test_executor_counts_busy_and_queued_work():
    release = threading.Event()
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stall-test")
    try:
        futures = [executor.submit(release.wait, 5) for _ in range(3)]
        _wait(lambda: futures[0].running())
        assert "stall-test: max 1, threads 1, busy 1, queued 2" in executor_counts()
    finally:
        release.set()
        executor.shutdown(wait=True)


def test_thread_stacks_name_the_threads():
    release = threading.Event()
    thread = threading.Thread(target=release.wait, name="stall-test-waiter", daemon=True)
    thread.start()
    try:
        stacks = thread_stacks()
        assert "stall-test-waiter" in stacks
        assert "in wait" in stacks
    finally:
        release.set()
        thread.join(5)


def test_a_broken_dump_keeps_the_other_sections(monkeypatch):
    def broken():
        raise RuntimeError("Set changed size during iteration")

    monkeypatch.setattr(_stall, "executor_counts", broken)
    report = diagnostics(time.time())
    assert "== Event loop lag\n" in report
    assert "== Thread pools\nCould not dump:" in report
    assert "RuntimeError: Set changed size during iteration" in report
    assert "== Threads\n" in report
