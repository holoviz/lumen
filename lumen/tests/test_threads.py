import gc
import threading
import time
import weakref

import pytest

from lumen.tests import threads
from lumen.tests.threads import (
    DEFAULT_COLLECTIONS, _collect_here, _full_collections, collect,
    referrer_chains,
)


class Plain:
    pass


class Cycle:
    def __init__(self):
        self.me = self


def test_collect_waits_out_a_collection_on_another_thread():
    started, release = threading.Event(), threading.Event()

    class Slow(Cycle):
        def __del__(self):
            started.set()
            release.wait(5)

    def collect_slowly():
        Slow()
        gc.collect()

    thread = threading.Thread(target=collect_slowly)
    thread.start()
    try:
        assert started.wait(5)
        obj = Cycle()
        ref = weakref.ref(obj)
        del obj
        assert not _collect_here()
        report = {}
        assert not collect(timeout=0.2, report=report)
        assert report["full"] == 0
        assert report["collecting"] == 0
        assert report["outside_gc"] >= 0.2
        assert ref() is not None
        threading.Timer(0.05, release.set).start()
        assert collect(until=lambda: ref() is None)
    finally:
        release.set()
        thread.join(5)


def test_collect_runs_a_full_collection_when_no_other_thread_is_collecting():
    obj = Cycle()
    ref = weakref.ref(obj)
    del obj
    assert _collect_here()
    assert ref() is None
    assert collect()


def test_collect_runs_another_collection_after_a_slow_one_frees_a_retainer():
    # The retainer's slow finalizer drops the last reference to the cycle
    # during the first collection, so only a second one can free it, and
    # the first already took longer than the timeout.
    retained = [Cycle()]
    ref = weakref.ref(retained[0])

    class Retainer(Cycle):
        def __del__(self):
            time.sleep(0.3)
            retained.clear()

    enabled = gc.isenabled()
    gc.disable()
    try:
        Retainer()
        report = {}
        assert collect(until=lambda: ref() is None, timeout=0.1, report=report)
        assert report["full"] == 2
        assert report["collecting"] >= 0.3
    finally:
        if enabled:
            gc.enable()


def test_collect_gives_up_after_the_given_number_of_collections():
    obj = Cycle()
    ref = weakref.ref(obj)
    me = threading.get_ident()
    enabled = gc.isenabled()
    gc.disable()
    try:
        before = _full_collections.get(me, 0)
        assert not collect(until=lambda: ref() is None, timeout=600, collections=3)
        assert _full_collections.get(me, 0) - before == 3
    finally:
        if enabled:
            gc.enable()


class FakeClock:
    """Stands in for collect()'s clock and sleep, so its retry policy runs without real time passing."""

    def __init__(self, monkeypatch, sleep=0.01):
        self.now = 0.0
        self.sleep = sleep
        monkeypatch.setattr(threads, "_clock", lambda: self.now)
        monkeypatch.setattr(threads, "_sleep", self.advance_by_sleep)

    def advance_by_sleep(self, seconds):
        self.now += self.sleep


def stub_collections(monkeypatch, clock, duration, on_run=None, limit=None):
    """Make every _collect_here() call a full collection taking ``duration`` on ``clock``."""
    calls = [0]

    def collect_here():
        calls[0] += 1
        if limit is not None and calls[0] > limit:
            raise AssertionError(f"collect() ran more than {limit} collections")
        clock.now += duration
        if on_run is not None:
            on_run(calls[0])
        return True

    monkeypatch.setattr(threads, "_collect_here", collect_here)
    return calls


def test_collect_keeps_waiting_for_a_release_after_the_default_collections(monkeypatch):
    # Fast collections use up the default cap before the timeout has passed,
    # and another thread releases the object on the next attempt.
    clock = FakeClock(monkeypatch)
    retained = [Plain()]
    ref = weakref.ref(retained[0])

    def release(call):
        if call == DEFAULT_COLLECTIONS + 1:
            retained.clear()

    calls = stub_collections(monkeypatch, clock, 0.001, on_run=release, limit=DEFAULT_COLLECTIONS + 1)
    report = {}
    assert collect(until=lambda: ref() is None, timeout=5, report=report)
    assert calls[0] == report["full"] == DEFAULT_COLLECTIONS + 1
    assert report["outside_gc"] < 5


def test_collect_stops_after_the_default_collections_once_the_timeout_has_passed(monkeypatch):
    # Slow full collections pass the timeout long before the time outside
    # them does, so only the default cap ends a real leak's retries.
    clock = FakeClock(monkeypatch)
    calls = stub_collections(monkeypatch, clock, 1, limit=DEFAULT_COLLECTIONS)
    report = {}
    assert not collect(until=lambda: False, timeout=5, report=report)
    assert calls[0] == report["full"] == DEFAULT_COLLECTIONS
    assert report["outside_gc"] < 5


@pytest.mark.parametrize("collections", [0, -1])
def test_collect_rejects_a_nonpositive_number_of_collections(monkeypatch, collections):
    stub_collections(monkeypatch, FakeClock(monkeypatch), 0, limit=0)
    with pytest.raises(ValueError, match="collections must be at least 1"):
        collect(collections=collections)


def test_referrer_chains_names_the_types_holding_an_object():
    class Holder:
        pass

    holder = Holder()
    holder.items = [Cycle()]
    chains = referrer_chains(holder.items[0])
    assert "Cycle <- list <- Holder" in chains
    assert "referrer_chains" not in chains


def test_referrer_chains_shows_the_owner_of_a_cycle_not_its_own_containers():
    class Victim:
        pass

    class Holder:
        pass

    class Link:
        pass

    holder = Holder()
    victim, other = Victim(), Victim()
    holder.item = victim
    link = Link()
    link.item = other
    other.link = link
    # Same call shape as the copy test's failure message.
    chains = referrer_chains(victim, other)
    assert "Victim <- Holder" in chains
    assert "Victim <- Link" in chains
    assert "tuple_iterator" not in chains
    assert "tuple" not in chains
