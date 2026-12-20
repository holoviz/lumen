"""Table authorization, assistant: false and chat scope on the agent's indirect read paths."""

from __future__ import annotations

import inspect

from types import SimpleNamespace

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("panel_flowdash")

from panel_flowdash import AssetModel
from panel_flowdash.auth import Identity
from panel_flowdash.home import DataChip, set_chat_scope
from pydantic_ai import ModelRetry
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from lumen.agent import AgentSession, _graph
from lumen.agent.authoring import (
    CheckedConfig, add_chart, add_sql, add_table, update_chart,
)
from lumen.agent.controls import add_filter_control, add_kpi
from lumen.agent.data import check_data, distinct_values, run_sql
from lumen.flowdash import (
    CATALOG_KEY, METRIC_ID, SQL_ID, TABLE_ID, Catalog,
)
from lumen.flowdash.home import chip_id
from lumen.sources.duckdb import DuckDBSource

from .test_access_agent import _session

FINANCE = Identity("bob", groups=frozenset({"finance"}))


@pytest.mark.parametrize("table", [
    "hr/salaries", "any/salaries", "'salaries'", "`salaries`", "hr.salaries", "hr :: salaries",
])
async def test_distinct_values_refuses_restricted_table_under_any_spelling(table):
    session, ctx = _session(FINANCE)
    try:
        text = await distinct_values(ctx, table, "salary", source="hr")
        assert "120000" not in text and "95000" not in text
    finally:
        session.close()


@pytest.mark.parametrize("table", ["hr/notes", "'notes'", "`NOTES`"])
async def test_distinct_values_refuses_turned_off_table_under_any_spelling(table):
    session, ctx = _session(FINANCE)
    try:
        text = await distinct_values(ctx, table, "note", source="hr")
        assert "'ok'" not in text
    finally:
        session.close()


async def test_distinct_values_on_unknown_table_lists_only_readable_tables():
    session, ctx = _session(FINANCE)
    try:
        text = await distinct_values(ctx, "nope", "x", source="hr")
        assert "employees" in text
        assert "salaries" not in text and "notes" not in text
    finally:
        session.close()


@pytest.mark.parametrize("table", ["employees", "hr/employees", "'employees'", "EMPLOYEES"])
async def test_distinct_values_resolves_readable_table_spellings(table):
    session, ctx = _session(FINANCE)
    try:
        text = await distinct_values(ctx, table, "dept", source="hr")
        assert "'eng'" in text and "'sales'" in text
    finally:
        session.close()


TABLES = {
    "orders": "SELECT * FROM (VALUES (101, 30), (102, 40)) AS t(order_id, amount)",
    "salaries": "SELECT * FROM (VALUES (1, 100000), (2, 98765)) AS t(customer_id, salary)",
}


@pytest.fixture
def agent():
    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), FunctionModel(lambda m, i: ModelResponse([TextPart("")])))
    session.editor.dashboard = AssetModel(asset_id="chat", user_id="me", title="Pay", kind="chat")
    # A person placed a query over salaries before the assistant was kept from it
    session.ops.add_node(SQL_ID, {"sql": "SELECT * FROM salaries", "table": "pay"}, name="pay")
    session.ops.connect("data.source", "pay.source")
    yield session, SimpleNamespace(deps=session.deps)
    session.close()


def turn_off(session):
    session.editor.context[CATALOG_KEY] = Catalog({"data": frozenset({"salaries"})})


def scope_to_orders(session):
    set_chat_scope(session.editor.dashboard, [DataChip(id=chip_id("data", "orders"), label="orders")])


LIMITS = [turn_off, scope_to_orders]


def leaks(text) -> bool:
    return "100000" in str(text) or "98765" in str(text)


@pytest.mark.parametrize("limit", LIMITS)
async def test_reading_an_earlier_result_over_a_forbidden_table_is_refused(agent, limit):
    session, ctx = agent
    limit(session)
    text = await run_sql(ctx, "SELECT * FROM pay", source="pay")
    assert not leaks(text) and "2 rows" not in text
    with pytest.raises(ModelRetry) as info:
        await add_sql(ctx, "pay", "pay_copy", "SELECT * FROM pay")
    assert not leaks(info.value)
    assert "pay_copy" not in _graph.nodes(session.ops)


@pytest.mark.parametrize("limit", LIMITS)
async def test_tools_reading_a_placed_node_over_a_forbidden_table_are_refused(agent, limit):
    session, ctx = agent
    limit(session)
    for call in (
        lambda: check_data(ctx, "pay"),
        lambda: add_kpi(ctx, "pay", "top_pay", column="salary", aggregate="max"),
        lambda: add_filter_control(ctx, "pay", "salary", "pay_range", control="range"),
        lambda: add_table(ctx, "pay", "pay_table"),
    ):
        try:
            text = call()
            if inspect.isawaitable(text):
                text = await text
        except ModelRetry as exc:
            text = str(exc)
        assert not leaks(text)
        assert "refused" in text.lower() or "outside this chat" in text or "turned off" in text, text
    assert not {"top_pay", "pay_range", "pay_table"} & set(_graph.nodes(session.ops))


@pytest.mark.parametrize("limit", LIMITS)
async def test_wiring_an_unwired_query_over_a_forbidden_table_is_refused(agent, limit):
    session, ctx = agent
    limit(session)
    session.ops.add_node(SQL_ID, {"sql": "SELECT * FROM salaries", "table": "loose"}, name="loose")

    async def handler(args):
        pytest.fail("the edge was connected")

    with pytest.raises(ModelRetry):
        await CheckedConfig().wrap_tool_execute(
            ctx, call=None, tool_def=SimpleNamespace(name="connect"),
            args={"source": "data.source", "target": "loose.source"}, handler=handler,
        )


async def test_wiring_an_allowed_query_still_connects(agent):
    session, ctx = agent
    scope_to_orders(session)
    session.ops.add_node(SQL_ID, {"sql": "SELECT * FROM orders", "table": "loose"}, name="loose")
    calls = []

    async def handler(args):
        calls.append(args)
        return "Connected"

    args = {"source": "data.source", "target": "loose.source"}
    assert await CheckedConfig().wrap_tool_execute(
        ctx, call=None, tool_def=SimpleNamespace(name="connect"), args=args, handler=handler,
    ) == "Connected"
    assert calls == [args]


@pytest.mark.parametrize("limit", LIMITS)
async def test_file_reads_are_refused_when_tables_are_kept_from_the_assistant(agent, limit, tmp_path):
    session, ctx = agent
    csv = tmp_path / "pay.csv"
    csv.write_text("salary\n100000\n")
    limit(session)
    sql = f"SELECT * FROM read_csv('{csv}')"
    text = await run_sql(ctx, sql)
    assert not leaks(text)
    with pytest.raises(ModelRetry):
        await add_sql(ctx, "data", "file_pay", sql)


async def test_queries_over_allowed_tables_and_results_still_run(agent):
    session, ctx = agent
    scope_to_orders(session)
    await add_sql(ctx, "data", "big", "SELECT * FROM orders WHERE amount > 35")
    assert "1 rows" in await run_sql(ctx, "SELECT * FROM big", source="big")
    assert "Placed" in await add_sql(ctx, "big", "big_ids", "SELECT order_id FROM big")
    assert "No data-quality problems" in check_data(ctx, "big") or "big" in check_data(ctx, "big")


@pytest.fixture
def file_agent(tmp_path):
    csv = tmp_path / "pay.csv"
    csv.write_text("salary\n100000\n")
    tables = {
        "orders": TABLES["orders"],
        "salaries": f"read_csv('{csv}')",
        "bonuses": "SELECT * FROM raw_bonuses",
    }
    source = DuckDBSource(
        uri=":memory:", tables=tables, initializers=["CREATE TABLE raw_bonuses AS SELECT 98765 AS bonus"],
    )
    session = AgentSession(source, FunctionModel(lambda m, i: ModelResponse([TextPart("")])))
    session.editor.dashboard = AssetModel(asset_id="chat", user_id="me", title="Pay", kind="chat")
    session.editor.context[CATALOG_KEY] = Catalog({"data": frozenset({"salaries", "bonuses"})})
    yield session, SimpleNamespace(deps=session.deps), csv
    session.close()


async def test_a_turned_off_table_cannot_be_read_through_its_definition(file_agent):
    _session, ctx, csv = file_agent
    for sql in (f"SELECT * FROM read_csv('{csv}')", "SELECT * FROM raw_bonuses"):
        text = await run_sql(ctx, sql)
        assert not leaks(text), sql
        with pytest.raises(ModelRetry):
            await add_sql(ctx, "data", "kept", sql)
    assert "2 rows" in await run_sql(ctx, "SELECT * FROM orders")


async def test_a_table_outside_the_scope_cannot_be_read_through_its_definition(file_agent):
    session, ctx, csv = file_agent
    session.editor.context.pop(CATALOG_KEY)
    scope_to_orders(session)
    for sql in (f"SELECT * FROM read_csv('{csv}')", "SELECT * FROM raw_bonuses"):
        assert not leaks(await run_sql(ctx, sql)), sql
    assert "2 rows" in await run_sql(ctx, "SELECT * FROM orders")


BAR = {"mark": "bar", "encoding": {"x": {"field": "customer_id", "type": "nominal"}, "y": {"field": "salary", "type": "quantitative"}}}


async def _checked(ctx, tool, args):
    calls = []

    async def handler(args):
        calls.append(args)
        return "Done"

    try:
        result = await CheckedConfig().wrap_tool_execute(
            ctx, call=None, tool_def=SimpleNamespace(name=tool), args=args, handler=handler,
        )
    except ModelRetry as exc:
        return str(exc), calls
    return result, calls


@pytest.mark.parametrize("limit", LIMITS)
async def test_changing_a_chart_over_a_forbidden_table_is_refused(agent, limit):
    session, ctx = agent
    add_chart(ctx, "pay", "pay_chart", BAR)
    limit(session)
    with pytest.raises(ModelRetry) as info:
        update_chart(ctx, "pay_chart", changes={"encoding": {"y": {"field": "nope"}}})
    assert not leaks(info.value) and "customer_id" not in str(info.value)
    text, calls = await _checked(ctx, "set_config", {"name": "pay_chart", "config": {"spec": {**BAR, "mark": "line"}}})
    assert not calls and "customer_id" not in text


@pytest.mark.parametrize("limit", LIMITS)
async def test_pointing_a_table_node_at_a_forbidden_table_is_refused(agent, limit):
    session, ctx = agent
    session.ops.add_node(TABLE_ID, {"ref": "data", "table": "orders"}, name="rows")
    loose = session.ops.add_node(TABLE_ID, {"table": "salaries"}, name="loose_rows")
    limit(session)
    _, calls = await _checked(ctx, "set_config", {"name": "rows", "config": {"table": "salaries"}})
    assert not calls
    _, calls = await _checked(ctx, "connect", {"source": "data.source", "target": f"{loose or 'loose_rows'}.source"})
    assert not calls
    _, calls = await _checked(ctx, "set_config", {"name": "rows", "config": {"table": "orders"}})
    assert calls


async def test_a_metric_node_only_takes_a_metric_the_assistant_has(agent):
    session, ctx = agent
    session.ops.add_node(METRIC_ID, {}, name="kpi")
    text, calls = await _checked(ctx, "set_config", {"name": "kpi", "config": {"metric": "payroll"}})
    assert not calls and "No metric 'payroll'" in text
