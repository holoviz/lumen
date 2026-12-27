"""
The event-loop bridge: every notebook question runs on one background loop,
which the cached model clients are bound to, whether it was asked with ask
from sync code or awaited with aask.
"""
from __future__ import annotations

import asyncio
import os
import threading
import time

from collections.abc import Callable
from concurrent.futures import wait as wait_for_futures
from contextvars import ContextVar
from functools import cache

from ..util import in_kernel as _in_kernel

step_title_callback: ContextVar[Callable[[str], None] | None] = ContextVar("step_title_callback", default=None)


_LOOP_LOCK = threading.Lock()
_LOOP_THREAD = "lumen-ask"


@cache
def _new_loop() -> asyncio.AbstractEventLoop:
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, name=_LOOP_THREAD, daemon=True).start()
    return loop


def _loop() -> asyncio.AbstractEventLoop:
    """
    The event loop every question runs on, ask's and aask's alike. The
    cached model clients hold connections and asyncio objects
    bound to the loop they first ran on, so one loop has to serve them all.
    """
    # Locked so two threads asking at once do not each start a loop
    with _LOOP_LOCK:
        return _new_loop()


#: Called in a forked child to drop what holds objects bound to the parent's loop
_fork_resets: list[Callable[[], None]] = []


def reset_after_fork(reset: Callable[[], None]) -> Callable[[], None]:
    """Register reset to run in a forked child, which starts over with a new loop."""
    _fork_resets.append(reset)
    return reset


def _after_fork() -> None:
    # The loop's thread does not survive a fork, and everything cached
    # holds objects bound to that loop, so the child starts over
    try:
        _new_loop.cache_clear()
        for reset in _fork_resets:
            reset()
    finally:
        _LOOP_LOCK.release()


if os.name == "posix":  # Windows cannot fork
    # Held across the fork, so the child never inherits it locked
    os.register_at_fork(
        before=_LOOP_LOCK.acquire, after_in_parent=_LOOP_LOCK.release, after_in_child=_after_fork,
    )


class _StatusLine:
    """One output line, updated in place with the step a question is on."""

    def __init__(self, first: str):
        self._first = first
        self._handle = None
        self._shown = None
        self._start = time.monotonic()

    def __enter__(self) -> _StatusLine:
        if _in_kernel():
            # IPython is present, since this runs in a kernel
            from IPython.display import display
            self._handle = display({"text/plain": self._first}, raw=True, display_id=True)
        return self

    def show(self, title: str) -> None:
        text = f"{title.rstrip('.')} ({time.monotonic() - self._start:.0f}s)"
        if self._handle is not None and text != self._shown:
            self._handle.update({"text/plain": text}, raw=True)
            self._shown = text

    def __exit__(self, *exc) -> None:
        if self._handle is not None:
            self._handle.update({"text/plain": ""}, raw=True)


def _run(coro, first_step: str = "Asking"):
    """
    Run a coroutine to completion from sync code, inside Jupyter or not. It
    runs on Lumen's own background loop, an interrupt cancels it, and in
    Jupyter a status line shows first_step until a step reports itself.
    """
    if threading.current_thread().name == _LOOP_THREAD:
        coro.close()
        raise RuntimeError(
            "ask would wait on the loop it runs on and never return; use await aask instead."
        )
    titles: list[str] = []

    async def tracked():
        # Set inside the task, so the steps it runs inherit it
        step_title_callback.set(titles.append)
        return await coro

    future = asyncio.run_coroutine_threadsafe(tracked(), _loop())
    with _StatusLine(first_step) as status:
        try:
            # Waits for the question to end, never reading its result: a question
            # that raised TimeoutError would read like one still running
            while not wait_for_futures([future], timeout=0.25).done:
                status.show(titles[-1] if titles else first_step)
        except KeyboardInterrupt:
            # Cancels the task on the loop, as the report stop button does
            future.cancel()
            raise
    return future.result()


async def _on_loop(coro):
    """
    Await a coroutine on Lumen's loop, which the cached model clients
    are bound to. Cancelling this await cancels it there too.
    """
    loop = _loop()
    if asyncio.get_running_loop() is loop:
        return await coro
    return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(coro, loop))
