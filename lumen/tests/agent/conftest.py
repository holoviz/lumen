from types import SimpleNamespace

import pytest

# Table statistics are cached by connection, including for derived sources.
from lumen.tests.data._fixtures import table_stats_store  # noqa: F401


@pytest.fixture(scope="module")
def read_only_source(request):
    """Share immutable SQL tables, never the session that reads them."""
    duckdb = pytest.importorskip("lumen.sources.duckdb")
    source = duckdb.DuckDBSource(uri=":memory:", tables=request.module.TABLES.copy())
    yield source
    source.close()


@pytest.fixture
def source(read_only_source):
    # Reuse the connection and views, not the schemas learned by another test.
    source = read_only_source.create_sql_expr_source({}, materialize=False)
    yield source
    source.close()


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
