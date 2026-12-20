import pytest

from lumen.data.stats import TableStatsStore, set_stats_store


@pytest.fixture(autouse=True)
def table_stats_store():
    """A fresh statistics store per test that never touches the user cache."""
    store = TableStatsStore(cache_dir=None)
    set_stats_store(store)
    yield store
    set_stats_store(None)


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
