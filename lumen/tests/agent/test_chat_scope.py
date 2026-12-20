"""What Lumen's agent may use in a chat whose data chips scope it to some tables."""
from types import SimpleNamespace

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("panel_flowdash.home")

from panel_flowdash import AssetModel
from panel_flowdash.home import DataChip, set_chat_scope
from pydantic_ai import ModelRetry
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from lumen.agent import AgentSession, _graph
from lumen.agent.authoring import CheckedConfig, add_sql
from lumen.agent.data import (
    describe_table, distinct_values, list_tables, run_sql,
)
from lumen.flowdash import METRICS_KEY
from lumen.flowdash.home import Scope, chip_id
from lumen.flowdash.nodes import bind_source
from lumen.flowdash.project import PROJECT_FILE, parse_project
from lumen.sources.duckdb import DuckDBSource

TABLES = {
    "orders": "SELECT * FROM (VALUES (101, 1, 30, 'paid'), (102, 2, 40, 'open')) AS t(order_id, customer_id, amount, status)",
    "customers": "SELECT * FROM (VALUES (1, 'Ada', 'east'), (2, 'Bo', 'west')) AS t(customer_id, customer, region)",
    "salaries": "SELECT * FROM (VALUES (1, 100000)) AS t(customer_id, salary)",
}


@pytest.fixture
def session():
    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), FunctionModel(lambda m, i: ModelResponse([TextPart("")])))
    session.editor.dashboard = AssetModel(asset_id="chat", user_id="me", title="Orders", kind="chat")
    yield session
    session.close()


@pytest.fixture
def ctx(session):
    return SimpleNamespace(deps=session.deps)


def scope(session, *ids):
    set_chat_scope(session.editor.dashboard, [DataChip(id=i, label=i) for i in ids])


@pytest.mark.parametrize('value', ['::document:' + '0' * 32, '::collection:gone', '::unknown', '::document:data::orders'])
async def test_unresolved_document_chips_never_grant_a_table(ctx, session, value):
    scope(session, value)
    selected = Scope.of(session.deps.scope, session.editor.context)
    assert selected.documents == ()
    with pytest.raises(ModelRetry, match='The sources are: none'):
        await list_tables(ctx)
    mixed = Scope.of([value, chip_id('data', 'orders')], session.editor.context)
    assert mixed.documents == ()
    assert mixed.describe().startswith('data.orders')
    assert value not in mixed.describe()


async def test_without_chips_the_agent_uses_all_the_data(ctx, session):
    assert session.deps.scope == []
    text = await list_tables(ctx)
    assert text.startswith("3 table(s) in source 'data'")
    assert "limited to" not in text


async def test_list_tables_shows_only_the_tables_in_scope(ctx, session):
    scope(session, chip_id("data", "orders"), chip_id("data", "customers"))
    text = await list_tables(ctx)
    assert "This chat is limited to this data: data.orders, data.customers." in text
    assert "2 table(s) in source 'data'" in text
    assert "salar" not in text.split("limited to")[1].split("\n", 1)[1]
    assert "turned off" not in text


async def test_describing_a_table_outside_the_scope_is_refused(ctx, session):
    scope(session, chip_id("data", "orders"))
    for text in (await describe_table(ctx, "salaries"), await distinct_values(ctx, "customers", "region")):
        assert "is outside this chat's data (data.orders)" in text
        assert "100000" not in text and "east" not in text
    assert "amount" in await describe_table(ctx, "orders")


async def test_queries_reading_a_table_outside_the_scope_are_refused(ctx, session):
    scope(session, chip_id("data", "orders"))
    joined = "SELECT o.amount, s.salary FROM orders o JOIN salaries s USING (customer_id)"
    assert "Table 'salaries' is outside this chat's data" in await run_sql(ctx, joined)
    assert "2 rows" in await run_sql(ctx, "SELECT * FROM orders")
    with pytest.raises(ModelRetry, match="outside this chat's data"):
        await add_sql(ctx, "data", "pay", joined)
    assert "pay" not in session.ops.nodes()
    await add_sql(ctx, "data", "paid", "SELECT * FROM orders WHERE status = 'paid'")
    with pytest.raises(ModelRetry, match="outside this chat's data"):
        await add_sql(ctx, "paid", "who", "SELECT p.amount, c.customer FROM paid p JOIN customers c USING (customer_id)")


async def test_a_chip_for_a_whole_source_scopes_to_all_its_tables(ctx, session):
    scope(session, chip_id("data"))
    assert "3 table(s) in source 'data'" in await list_tables(ctx)
    assert "1 rows" in await run_sql(ctx, "SELECT AVG(salary) FROM salaries")


async def test_a_source_outside_the_scope_is_hidden_and_refused(ctx, session):
    other = DuckDBSource(uri=":memory:", tables={"plants": "SELECT 1 AS mw"})
    bind_source(session.editor, other, "energy")
    assert "2 sources" in await list_tables(ctx)
    scope(session, chip_id("data", "orders"))
    text = await list_tables(ctx)
    assert "energy" not in text and "plants" not in text
    with pytest.raises(ModelRetry, match="Source 'energy' is outside this chat's data"):
        await run_sql(ctx, "SELECT * FROM plants", source="energy")


async def test_a_metric_over_a_table_outside_the_scope_is_left_out(ctx, session):
    text = (
        "metrics:\n"
        "  revenue:\n    source: data\n    table: orders\n    measures: {total: SUM(amount)}\n"
        "  payroll:\n    source: data\n    sql: SELECT SUM(salary) AS total FROM salaries\n"
    )
    project = parse_project(text, PROJECT_FILE, dict(session.editor.context))
    session.editor.context[METRICS_KEY] = project.get("metrics")
    assert list(_graph.metrics(session.ops)) == ["revenue", "payroll"]
    scope(session, chip_id("data", "orders"))
    assert list(_graph.metrics(session.ops)) == ["revenue"]


async def test_changing_a_placed_sql_nodes_query_to_read_outside_the_scope_is_refused(ctx, session):
    await add_sql(ctx, "data", "paid", "SELECT * FROM orders WHERE status = 'paid'")
    scope(session, chip_id("data", "orders"))
    async def handler(args):
        pytest.fail("the change was applied")

    with pytest.raises(ModelRetry, match="Table 'salaries' is outside this chat's data"):
        await CheckedConfig().wrap_tool_execute(
            ctx, call=None, tool_def=SimpleNamespace(name="set_config"),
            args={"name": "paid", "config": {"sql": "SELECT * FROM salaries"}}, handler=handler,
        )


async def test_a_chip_that_no_longer_resolves_allows_nothing(ctx, session):
    scope(session, chip_id("gone", "orders"))
    with pytest.raises(ModelRetry, match="The sources are: none"):
        await list_tables(ctx)
    with pytest.raises(ModelRetry, match="The sources are: none"):
        await run_sql(ctx, "SELECT * FROM orders")


async def test_a_query_is_refused_when_the_scope_cannot_be_checked(ctx, session, monkeypatch):
    scope(session, chip_id("data", "orders"))
    def broken(self, source):
        raise RuntimeError("connection lost")

    monkeypatch.setattr(Scope, "outside", broken)
    assert "Could not check this query against this chat's data" in await run_sql(ctx, "SELECT * FROM orders")
    with pytest.raises(ModelRetry, match="Could not check this query"):
        await add_sql(ctx, "data", "all", "SELECT * FROM orders")
