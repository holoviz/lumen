from types import SimpleNamespace

import pytest

pytest.importorskip("duckdb")

from pydantic_ai import ModelRetry
from pydantic_ai.messages import (
    ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import FunctionModel

from lumen.agent import AgentSession, data
from lumen.agent.authoring import add_sql
from lumen.agent.data import (
    describe_table, list_tables, looked_at, run_sql,
)
from lumen.sources.duckdb import DuckDBSource

from .test_agent import BY_REGION, TABLES


@pytest.fixture
def session():
    session = AgentSession(
        DuckDBSource(uri=":memory:", tables=TABLES), FunctionModel(lambda m, i: ModelResponse([TextPart("")]))
    )
    yield session
    session.close()


@pytest.fixture
def ctx(session):
    return SimpleNamespace(deps=session.deps)


@pytest.fixture
def require_looking(monkeypatch):
    monkeypatch.setattr(data, "REQUIRE_LOOKING", True)


def listed(*returns: tuple[str, str]):
    return [ModelRequest(parts=[ToolReturnPart(tool, text) for tool, text in returns])]


async def test_run_sql_suggests_the_nearest_table(ctx):
    text = await run_sql(ctx, "SELECT * FROM ordrs")
    assert "Did you mean 'orders'? Its tables are: customers, orders." in text


async def test_run_sql_suggests_the_nearest_column_once_the_columns_are_known(ctx):
    sql = "SELECT o.amont, regon FROM orders o JOIN customers USING (customer_id)"
    assert "Binder Error" in await run_sql(ctx, sql)
    await list_tables(ctx)
    assert await run_sql(ctx, sql) == (
        "The query has names that need fixing:\n"
        "- orders has no column 'amont'. Did you mean 'amount'?\n"
        "- No table the query reads has a column 'regon'. Did you mean 'region'?"
    )


async def test_add_sql_refuses_a_misspelt_column_before_running(ctx, session):
    await describe_table(ctx, "orders")
    with pytest.raises(ModelRetry, match="orders has no column 'amont'. Did you mean 'amount'?"):
        await add_sql(ctx, "data", "result", "SELECT amont FROM orders")
    assert [node["name"] for node in session.ops.nodes()] == ["data"]


async def test_valid_queries_still_run(ctx):
    await list_tables(ctx)
    text = await add_sql(ctx, "data", "paid_by_region", BY_REGION)
    assert text.startswith("Placed SQL node 'paid_by_region'")


def test_looked_at_reads_the_conversation(session, require_looking):
    source = session.source
    assert looked_at(SimpleNamespace(deps=session.deps), source) is None
    ctx = SimpleNamespace(deps=session.deps, messages=listed(("describe_table", "orders: one row per order")))
    assert looked_at(ctx, source) == {"orders"}
    ctx.messages = listed(("run_sql", "customers"), ("list_tables", "Tables: Customers_v2"))
    assert looked_at(ctx, source) == set()
    refused = ToolReturnPart("describe_table", "No table 'x'. Tables: customers, orders.", outcome="retried")
    ctx.messages = [ModelRequest(parts=[refused])]
    assert looked_at(ctx, source) == set()


def test_looked_at_reads_the_instructions_and_the_dashboard_state(session, require_looking):
    state = UserPromptPart("[Dashboard now] ...\n- totals (SQL: SELECT region FROM customers)")
    ctx = SimpleNamespace(deps=session.deps, messages=[ModelRequest(parts=[state])])
    assert looked_at(ctx, session.source) == {"customers"}
    ctx.messages = [ModelRequest(parts=[UserPromptPart("Use orders")], instructions="Tables: orders")]
    assert looked_at(ctx, session.source) == {"orders"}


def test_looked_at_is_on_by_default(session):
    ctx = SimpleNamespace(deps=session.deps, messages=listed(("list_tables", "orders")))
    assert looked_at(ctx, session.source) == {"orders"}


async def test_run_sql_refuses_a_table_not_looked_at(session, require_looking):
    ctx = SimpleNamespace(deps=session.deps, messages=listed(("describe_table", "orders")))
    text = await run_sql(ctx, BY_REGION)
    assert text == (
        "The query reads 'customers', which has not been looked at in this conversation.\n"
        "Call describe_table for 'customers' first and write the query from its columns."
    )
    assert "2 rows" in await run_sql(ctx, "SELECT status, COUNT(*) AS n FROM orders GROUP BY status")


async def test_an_earlier_result_counts_as_looked_at(session, require_looking):
    ctx = SimpleNamespace(deps=session.deps, messages=listed(("list_tables", "customers, orders")))
    await add_sql(ctx, "data", "paid_by_region", BY_REGION)
    ctx.messages = listed(("describe_table", "nothing relevant"))
    text = await add_sql(ctx, "paid_by_region", "top_region", "SELECT region FROM paid_by_region ORDER BY total DESC")
    assert text.startswith("Placed SQL node 'top_region'")


async def test_a_table_a_sql_node_on_the_dashboard_reads_counts_as_looked_at(session, require_looking):
    session.add_sql("paid", "SELECT SUM(amount) AS total FROM orders")
    ctx = SimpleNamespace(deps=session.deps, messages=listed(("describe_table", "nothing relevant")))
    assert looked_at(ctx, session.source) == {"orders"}
    text = await add_sql(ctx, "data", "paid", "SELECT SUM(amount) / 100.0 AS total FROM orders")
    assert text.startswith("Changed SQL node 'paid'")


async def test_a_model_that_skips_looking_is_sent_to_describe_the_table(require_looking):
    requests = []

    def respond(messages, info):
        requests.append(messages[-1])
        calls = [
            ToolCallPart("add_sql", {"source": "data", "name": "paid", "sql": "SELECT SUM(amount) AS total FROM orders"}),
            ToolCallPart("describe_table", {"table": "orders"}),
            ToolCallPart("add_sql", {"source": "data", "name": "paid", "sql": "SELECT SUM(amount) AS total FROM orders"}),
        ]
        step = len(requests) - 1
        return ModelResponse(parts=[calls[step]] if step < len(calls) else [TextPart("Done.")])

    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), FunctionModel(respond))
    try:
        await session.ask("Total paid")
        refusal = requests[1].parts[0]
        assert refusal.tool_name == "add_sql"
        assert "Call describe_table for 'orders' first" in refusal.model_response_str()
        assert "paid" in [node["name"] for node in session.ops.nodes()]
    finally:
        session.close()


@pytest.mark.parametrize("error", [OSError("cache unreadable"), ValueError("broken")])
async def test_a_failing_name_check_lets_the_query_run(ctx, session, monkeypatch, require_looking, error):
    await list_tables(ctx)

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(type(session.source), "_get_schema_cache", fail)
    ctx.messages = listed(("list_tables", "customers, orders"))
    text = await run_sql(ctx, "SELECT status, COUNT(*) AS n FROM orders GROUP BY status")
    assert "2 rows" in text and "SQL parse/clean error" not in text
    text = await add_sql(ctx, "data", "paid_by_region", BY_REGION)
    assert text.startswith("Placed SQL node 'paid_by_region'")


async def test_a_failing_looked_at_refuses_nothing(ctx, session, monkeypatch, require_looking):
    monkeypatch.setattr(data, "_looked_at", lambda *args: 1 / 0)
    ctx.messages = listed(("describe_table", "orders"))
    assert looked_at(ctx, session.source) is None
    assert "1 rows" in await run_sql(ctx, BY_REGION)
