from types import SimpleNamespace

import pytest

# Define TABLES to share a connection within the module. Never write to that connection.
from lumen.tests.data._fixtures import (  # noqa: F401
    duckdb_source, read_only_source, table_stats_store,
)


@pytest.fixture
def session(source):
    from pydantic_ai.messages import ModelResponse, TextPart
    from pydantic_ai.models.function import FunctionModel

    from lumen.agent import AgentSession

    session = AgentSession(source, FunctionModel(lambda m, i: ModelResponse([TextPart("")])))
    yield session
    session.close()


@pytest.fixture
def ctx(session):
    return SimpleNamespace(deps=session.deps)
