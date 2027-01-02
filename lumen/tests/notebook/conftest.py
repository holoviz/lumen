import pytest

from lumen.data.stats import TableStatsStore, set_stats_store


@pytest.fixture(autouse=True)
def table_stats_store():
    """A fresh statistics store per test that never touches the user cache."""
    store = TableStatsStore(cache_dir=None)
    set_stats_store(store)
    yield store
    set_stats_store(None)


@pytest.fixture(autouse=True)
def shared_turns_unchanged():
    """Fail the test that changes a scripted turn every later test on the worker replays."""
    try:
        from lumen.tests.notebook import _scripted
    except ImportError:
        yield
        return
    shared = {name: getattr(_scripted, name) for name in ("TABLES", "DESCRIBE", "BY_REGION", "SPEC", "CHART_TURN")}
    before = repr(shared)
    yield
    assert repr(shared) == before, "The test changed a shared scripted turn in lumen/tests/notebook/_scripted.py"


@pytest.fixture
def llm():
    """A Lumen Llm that has no pydantic-ai equivalent."""
    import param

    from lumen.ai.llm import Llm

    class MockLLM(Llm):

        model_kwargs = param.Dict({"default": {"model": "foo"}})

        async def initialize(self, log_level: str):
            self._ready = True

    return MockLLM()
