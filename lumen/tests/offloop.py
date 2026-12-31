"""
Proof that work runs off the event loop by the order of events, not by
timing it.

A :class:`Gate` holds a slow synchronous call, on whatever thread runs
it, until the test releases it, and tells the loop when the call began.
The loop can only hear that while the call is held if the call runs on
another thread; one made on the loop's own thread holds the loop itself,
until :data:`HOLD` runs out, which the gate records as a failure.
"""
import asyncio
import contextlib
import threading

# Far longer than any deadline under test, so work that waits for a held call cannot return in time
HOLD = 10
WAIT = HOLD / 2


class Gate:

    def __init__(self):
        self.loop = asyncio.get_running_loop()
        self.entered = self.loop.create_future()
        self.released = threading.Event()
        self.threads = []
        self.overheld = False

    def hold(self):
        """Called by the slow synchronous code in place of its delay."""
        self.threads.append(threading.get_ident())
        try:
            self.loop.call_soon_threadsafe(self._enter)
        except RuntimeError:
            # The test already finished and closed its loop
            pass
        if not self.released.wait(HOLD):
            self.overheld = True

    def _enter(self):
        if not self.entered.done():
            self.entered.set_result(None)

    def release(self):
        self.released.set()

    def check(self):
        loop_thread = threading.get_ident()
        assert not self.overheld, "a held call blocked the event loop"
        assert loop_thread not in self.threads, "a held call ran on the event loop's thread"


async def runs_off_the_loop(work, gate):
    """
    The result of ``work``, a coroutine whose slow call ``gate`` holds,
    after asserting that the loop kept running while the call was held.
    """
    task = asyncio.ensure_future(work)
    try:
        done, _ = await asyncio.wait(
            {task, gate.entered}, timeout=WAIT, return_when=asyncio.FIRST_COMPLETED
        )
        if task in done and not gate.entered.done():
            task.result()
            raise AssertionError("work finished without reaching the gate")
        assert done, "work never reached the gate"
        gate.release()
        return await asyncio.wait_for(task, WAIT)
    finally:
        gate.release()
        if not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.wait_for(task, 1)
        gate.check()


async def returns_while_held(work, gate, *, entered=True):
    """
    The result of ``work``, a coroutine with a short deadline, which must
    return while ``gate`` still holds its slow call. With ``entered``
    false, ``work`` is expected to never make the slow call.
    """
    try:
        result = await asyncio.wait_for(work, WAIT)
    finally:
        gate.release()
        gate.check()
    if entered:
        assert gate.threads, "the held call was never reached"
    return result
