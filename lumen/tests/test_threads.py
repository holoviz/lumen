import gc
import threading
import time
import weakref

from lumen.tests.threads import _collect_here, _full_collections, collect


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
        assert report["waited"] >= 0.2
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
