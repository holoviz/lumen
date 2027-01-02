"""
Says where a failing UI test stalled: the served event loops, the worker
threads or the browser.

While a UI test runs, a daemon thread posts a no-op to the event loop of
every Panel server four times a second and records how late it runs. When
the test fails, its report gets a section with the loops' worst recent
lag (and how long a loop has been blocked right now), the stack of every
thread, grouped where identical, and the running and queued work of every
thread pool. A loop that kept up while the page waited points at the
browser or at work queued behind busy workers, not at the server.

Active where ``CI`` or ``LUMEN_UI_DIAGNOSTICS`` is set.
"""
from __future__ import annotations

import collections
import gc
import os
import sys
import threading
import time
import traceback

from concurrent.futures import ThreadPoolExecutor

INTERVAL = 0.25

# Lags at or above this many seconds are listed one by one
SLOW = 0.5

# A stalled test waits 20-30 s per step; keep a few minutes of samples per loop
SAMPLES = 1200


def enabled() -> bool:
    return any(
        os.environ.get(name, "").strip().lower() not in ("", "0", "false", "no")
        for name in ("CI", "LUMEN_UI_DIAGNOSTICS")
    )


def _clock(stamp: float) -> str:
    return time.strftime("%H:%M:%S", time.localtime(stamp)) + f".{int(stamp % 1 * 1000):03d}"


def thread_stacks() -> str:
    names = {thread.ident: thread.name for thread in threading.enumerate()}
    groups: dict[str, list[str]] = {}
    for ident, frame in sys._current_frames().items():
        stack = "".join(traceback.format_stack(frame))
        groups.setdefault(stack, []).append(names.get(ident, f"<unknown {ident}>"))
    lines = [f"{len(names)} threads"]
    for stack, threads in sorted(groups.items(), key=lambda item: -len(item[1])):
        lines.append(f"--- {len(threads)} thread(s): {', '.join(sorted(threads))}")
        lines.append(stack.rstrip())
    return "\n".join(lines)


def executor_counts() -> str:
    lines = []
    for executor in gc.get_objects():
        if not isinstance(executor, ThreadPoolExecutor):
            continue
        name = f"{executor._thread_name_prefix}: max {executor._max_workers}"
        if executor._shutdown:
            # Its queue holds the wake-up sentinel, not work
            if alive := sum(thread.is_alive() for thread in _snapshot(executor._threads)):
                lines.append(f"{name}, shut down, {alive} thread(s) still running")
            continue
        threads = len(_snapshot(executor._threads))
        idle = getattr(getattr(executor, "_idle_semaphore", None), "_value", 0)
        lines.append(
            f"{name}, threads {threads}, busy {max(threads - idle, 0)}, queued {executor._work_queue.qsize()}"
        )
    return "\n".join(sorted(lines)) or "No thread pool."


def _snapshot(threads) -> list:
    # Worker threads start while we read the set.
    for _ in range(5):
        try:
            return list(threads)
        except RuntimeError:
            continue
    return []


def _section(title, dump) -> str:
    try:
        body = dump()
    except Exception:  # cleanup: ignore[blind-except] A broken dump must not hide the test's own failure.
        body = "Could not dump:\n" + traceback.format_exc().rstrip()
    return f"== {title}\n{body}"


class LoopWatch:

    def __init__(self):
        self._lock = threading.Lock()
        # loop -> (label, samples of (sent, lag), sent time of the probe not yet run)
        self._loops: dict = {}
        self._thread: threading.Thread | None = None

    def start(self):
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name="lumen-ui-loop-watch", daemon=True)
                self._thread.start()

    def reset(self):
        with self._lock:
            self._loops.clear()

    def _servers(self):
        import panel as pn

        for server_id, entry in list(pn.state._servers.items()):
            loop = getattr(getattr(entry[0], "io_loop", None), "asyncio_loop", None)
            if loop is not None and not loop.is_closed() and loop.is_running():
                port = getattr(entry[0], "port", None)
                yield f"server {str(server_id)[:8]} (port {port})", loop

    def _probe(self, label, loop):
        with self._lock:
            watched = self._loops.get(loop)
            if watched is None:
                watched = self._loops[loop] = [label, collections.deque(maxlen=SAMPLES), None]
            if watched[2] is not None:
                return
            sent = watched[2] = time.time()

        def ack():
            with self._lock:
                watched[1].append((sent, time.time() - sent))
                watched[2] = None

        try:
            loop.call_soon_threadsafe(ack)
        except RuntimeError:
            with self._lock:
                watched[2] = None

    def _run(self):
        while True:
            try:
                for label, loop in self._servers():
                    self._probe(label, loop)
            except Exception:  # cleanup: ignore[blind-except,silent-except] The watch must never fail a test.
                pass
            time.sleep(INTERVAL)

    def report(self, since: float) -> str:
        now = time.time()
        lines = []
        with self._lock:
            loops = [(loop, label, list(samples), pending) for loop, (label, samples, pending) in self._loops.items()]
        if not loops:
            return "No Panel server loop was watched."
        for loop, label, samples, pending in loops:
            samples = [(sent, lag) for sent, lag in samples if sent >= since]
            worst = max((lag for _, lag in samples), default=0.0)
            lines.append(f"{label}: {len(samples)} probes, worst lag {worst:.2f}s")
            if loop.is_closed():
                lines.append("  closed")
            elif not loop.is_running():
                lines.append("  stopped")
            elif pending is not None:
                lines.append(f"  BLOCKED NOW: a probe sent at {_clock(pending)} has waited {now - pending:.1f}s")
            slow = [(sent, lag) for sent, lag in samples if lag >= SLOW]
            for sent, lag in slow[-20:]:
                lines.append(f"  {_clock(sent)} lag {lag:.2f}s")
            if samples:
                lines.append(f"  last probe answered at {_clock(samples[-1][0] + samples[-1][1])}")
        return "\n".join(lines)


WATCH = LoopWatch()


def diagnostics(since: float) -> str:
    return "\n\n".join([
        f"Dumped at {_clock(time.time())}; the test started at {_clock(since)}",
        _section("Event loop lag", lambda: WATCH.report(since)),
        _section("Thread pools", executor_counts),
        _section("Threads", thread_stacks),
    ])
