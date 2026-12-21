import pytest

from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel

# lumen.flowdash.access imports duckdb, which the minimal test-core environment omits.
pytest.importorskip("duckdb")

from lumen.agent.assistant import create_agent, create_explore_agent


@pytest.fixture
def instrument_all():
    Agent.instrument_all(True)
    yield
    Agent.instrument_all(False)


@pytest.mark.parametrize("factory", [create_agent, create_explore_agent])
def test_agents_do_not_inherit_process_wide_instrumentation(instrument_all, factory):
    assert factory(TestModel()).instrument is False


def test_instrumentation_can_be_turned_on_per_agent():
    assert create_agent(TestModel(), instrument=True).instrument is True
