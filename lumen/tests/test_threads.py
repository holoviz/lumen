import gc
import threading
import weakref

from lumen.tests.threads import _collect_here, collect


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
        assert not collect(timeout=0.2)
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
