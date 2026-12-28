"""What Lumen gives the answers of a FlowDash chat: its steps in plain words, column labels and notices."""
from types import SimpleNamespace

import pytest

pytest.importorskip("duckdb")

from panel_agents.context import _scope
from panel_agents.state import ToolCallState
from panel_flowdash import AssetModel
from panel_flowdash.agent.step_text import describe, notice_for, summary_parts
from panel_flowdash.home import DataChip, set_chat_scope
from pydantic_ai import ModelRetry

from lumen.agent import data as agent_data
from lumen.agent.authoring import add_sql
from lumen.agent.data import (
    describe_table, distinct_values, list_tables, run_sql,
)
from lumen.agent.notices import open_table
from lumen.flowdash import CATALOG_KEY, Catalog, access
from lumen.flowdash.answers import attach_answers, column_label
from lumen.flowdash.home import chip_id
from lumen.flowdash.nodes import bind_source
from lumen.sources.duckdb import DuckDBSource

TABLES = {
    "orders": "SELECT * FROM (VALUES (101, 1, 30, 'paid'), (102, 2, 40, 'open')) AS t(order_id, customer_id, amount, status)",
    "customers": "SELECT * FROM (VALUES (1, 'Ada', 'east'), (2, 'Bo', 'west')) AS t(customer_id, customer, region)",
    "salaries": "SELECT * FROM (VALUES (1, 100000)) AS t(customer_id, salary)",
}

_ids = iter(range(10**6))

# The id of the tool call ``ran`` last ran a tool in, which the next ``call`` takes
_last = SimpleNamespace(call=None)


@pytest.fixture(autouse=True)
def _fresh_call():
    _last.call = None


async def ran(coro, call_id=None, run_id=None):
    """A tool's result, run inside a tool call of its own as the agent runs it; the next ``call`` takes its id."""
    _last.call = call_id or f"c{next(_ids)}"
    with _scope(run_id=run_id, tool_call_id=_last.call):
        return await coro


def call(tool, args, result=None, status="success", tool_call_id=None):
    return ToolCallState(
        tool_call_id=tool_call_id or _last.call or f"c{next(_ids)}", tool_name=tool, args=args, result=result,
        status=status,
    )


async def retried(coro):
    """What a tool's call holds when the tool raised ``ModelRetry``: its message, failed."""
    with pytest.raises(ModelRetry) as info:
        await ran(coro)
    return str(info.value.message)


@pytest.fixture
def session(session):
    session.editor.dashboard = AssetModel(asset_id="chat", user_id="me", title="Orders", kind="chat")
    return session


def scope(session, *ids):
    set_chat_scope(session.editor.dashboard, [DataChip(id=i, label=i) for i in ids])


# ---------------------------------------------------------------------------
# Steps in plain words


async def test_the_steps_of_an_answer_read_in_plain_words(ctx):
    sql = "SELECT status, SUM(amount) AS total FROM orders GROUP BY status"
    placed = await add_sql(ctx, "data", "total_by_status", sql)
    spec = {"mark": {"type": "line"}, "encoding": {"x": {"field": "status"}, "y": {"field": "total"}}}
    calls = [
        call("list_tables", {}, await list_tables(ctx)),
        call("describe_table", {"table": "orders", "columns": ["status", "amount"]}),
        call("add_sql", {"source": "data", "name": "total_by_status", "sql": sql}, placed),
        call("add_chart", {"data": "total_by_status", "name": "total_chart", "spec": spec}),
    ]
    steps = [describe(c) for c in calls]
    assert [s.title for s in steps] == [
        "Looked at the tables", "Read 2 columns of orders", "Ran a query", "Drew a line chart",
    ]
    assert steps[1].detail == "status, amount"
    assert steps[2].detail == "total_by_status: 2 rows × 2 columns"
    assert steps[2].sql == sql
    assert steps[3].detail == "total by status"
    assert summary_parts(calls) == ["looked at the tables", "looked at orders", "drew a chart", "ran 1 query"]


def test_a_running_step_says_what_it_is_doing():
    step = describe(call("add_sql", {"source": "data", "name": "paid", "sql": "SELECT 1"}, status="running"))
    assert (step.title, step.running, step.detail) == ("Ran a query", "Running a query", "paid")
    assert step.sql == "SELECT 1"


_TOOL_WORDS = [
    ("describe_table", {"table": "orders"}, "Read orders"),
    ("describe_table", {"table": "orders", "columns": ["amount"]}, "Read amount of orders"),
    ("distinct_values", {"table": "orders", "column": "status"}, "Looked up the values of status in orders"),
    ("list_tables", {"node": "paid"}, "Looked at paid"),
    ("add_chart", {"spec": {"mark": "bar"}}, "Drew a bar chart"),
    ("add_chart", {"spec": {"layer": [{"mark": "point"}, {"mark": "circle"}]}}, "Drew a scatter plot"),
    ("add_chart", {"spec": {"layer": [{"mark": "bar"}, {"mark": "rule"}]}}, "Drew a bar chart"),
    ("add_chart", {"spec": "not a spec"}, "Drew a chart"),
    ("add_table", {"data": "paid", "name": "paid_table"}, "Showed a table"),
    ("add_map", {"data": "plants", "name": "plants_map", "spec": {}}, "Drew a map"),
    ("add_row_map", {"data": "plants", "name": "plants_row_map"}, "Mapped rows"),
    ("add_text", {"kind": "heading", "name": "h", "text": "Orders"}, "Wrote a heading"),
    ("add_text", {"kind": "divider", "name": "d"}, "Added a divider"),
    ("update_chart", {"name": "total_chart"}, "Changed total_chart"),
    ("add_metric", {"metric": "revenue", "name": "rev", "dimensions": ["region"]}, "Used the metric revenue"),
    ("add_analysis", {"data": "paid", "analysis": "Trend", "name": "t"}, "Ran Trend"),
    ("add_kpi", {"data": "paid", "name": "k", "label": "Revenue"}, "Added the KPI Revenue"),
    ("add_kpi", {"data": "paid", "node_id": "revenue"}, "Added the KPI revenue"),
    ("add_kpi", {"data": "paid", "node_id": None, "name": "revenue"}, "Added the KPI revenue"),
    ("add_filter_control", {"data": "paid", "column": "status", "name": "f"}, "Added a filter on status"),
    ("add_filter_control", {"data": "paid", "column": "status", "name": "f", "chart": "c"}, "Made c filter by clicking"),
    ("check_data", {"node": "paid"}, "Checked paid for problems"),
    ("add_sql", {"source": "data", "name": "paid", "sql": "SELECT 1"}, "Ran a query"),
    ("run_sql", {"sql": "SELECT 1"}, "Ran a query to check the data"),
    ("list_tables", {}, "Looked at the tables"),
]


@pytest.mark.parametrize(("tool", "args", "title"), _TOOL_WORDS)
def test_each_lumen_tool_has_its_own_words(tool, args, title):
    assert describe(call(tool, args)).title == title


@pytest.mark.parametrize(("tool", "args", "title"), _TOOL_WORDS)
def test_a_lumen_step_that_failed_says_what_it_could_not_do(tool, args, title):
    failed = describe(call(tool, args, status="failed")).failed
    first, verb, *_ = failed.split()
    assert first == "Couldn't" and verb == verb.lower() and not verb.endswith("ing"), failed


@pytest.mark.parametrize(("tool", "args", "failed"), [
    ("add_metric", {"metric": "transactions", "name": "rates"}, "Couldn't read the metric transactions"),
    ("add_text", {"kind": "divider", "name": "d"}, "Couldn't add a divider"),
    ("add_text", {"kind": "heading", "name": "h", "text": "Orders"}, "Couldn't write a heading"),
])
def test_a_failed_step_names_what_it_could_not_do(tool, args, failed):
    assert describe(call(tool, args, status="failed")).failed == failed


async def test_a_check_query_says_its_rows_and_links_to_no_card(ctx):
    result = await run_sql(ctx, "SELECT * FROM orders")
    step = describe(call("run_sql", {"sql": "SELECT * FROM orders"}, result))
    assert (step.title, step.detail, step.sql) == ("Ran a query to check the data", "2 rows", "")
    assert summary_parts([call("run_sql", {"sql": "SELECT 1"}, result)]) == ["checked the data"]


# ---------------------------------------------------------------------------
# Notices


async def test_a_table_outside_the_chats_data_raises_a_scope_notice(ctx, session):
    scope(session, chip_id("data", "orders"))
    notice = notice_for(call("describe_table", {"table": "salaries"}, await ran(describe_table(ctx, "salaries"))))
    assert notice.severity == "info"
    assert notice.title == "Needs data › salaries, outside this chat"
    assert notice.highlight_scope
    add, new = notice.actions
    assert (add.label, add.action, add.primary) == ("Add salaries to this chat", "add_to_scope", True)
    assert add.arguments["chip"] == {"id": chip_id("data", "salaries"), "label": "salaries", "group": "data"}
    assert (new.label, new.action, new.arguments) == ("Ask in a new chat", "new_chat", {"chips": [add.arguments["chip"]]})
    assert notice_for(call("distinct_values", {}, await ran(distinct_values(ctx, "customers", "region")))).title == (
        "Needs data › customers, outside this chat"
    )


async def test_a_query_reading_outside_the_chats_data_raises_a_scope_notice(ctx, session):
    scope(session, chip_id("data", "orders"))
    joined = "SELECT o.amount, s.salary FROM orders o JOIN salaries s USING (customer_id)"
    assert notice_for(call("run_sql", {"sql": joined}, await ran(run_sql(ctx, joined)))).title == (
        "Needs data › salaries, outside this chat"
    )
    message = await retried(add_sql(ctx, "data", "pay", joined))
    failed = call("add_sql", {"sql": joined}, f"{message}\n\nFix the errors and try again.", status="failed")
    assert notice_for(failed).actions[0].arguments["chip"]["id"] == chip_id("data", "salaries")


async def test_a_query_reading_several_tables_outside_the_chat_offers_each_table(ctx, session):
    scope(session, chip_id("data", "orders"))
    joined = "SELECT c.region, s.salary FROM customers c JOIN salaries s USING (customer_id)"
    notice = notice_for(call("run_sql", {"sql": joined}, await ran(run_sql(ctx, joined))))
    *adds, new = notice.actions
    assert sorted(add.label for add in adds) == ["Add customers to this chat", "Add salaries to this chat"]
    assert [add.primary for add in adds] == [True, False]
    assert sorted(chip["id"] for chip in new.arguments["chips"]) == [
        chip_id("data", "customers"), chip_id("data", "salaries"),
    ]


async def test_a_source_outside_the_chats_data_offers_the_whole_source(ctx, session):
    bind_source(session.editor, DuckDBSource(uri=":memory:", tables={"plants": "SELECT 1 AS mw"}), "energy")
    scope(session, chip_id("data", "orders"))
    message = await retried(run_sql(ctx, "SELECT * FROM plants", source="energy"))
    notice = notice_for(call("run_sql", {}, message, status="failed"))
    assert notice.title == "Needs energy, outside this chat"
    assert notice.actions[0].label == "Add energy to this chat"
    assert notice.actions[0].arguments["chip"]["id"] == chip_id("energy")


#: The Explore feed can navigate to the Data section; the dashboard drawer's chat gets no feed.
EXPLORE_FEED = SimpleNamespace(page_actions={"navigate": lambda url: None})


@pytest.mark.parametrize(("feed", "opens"), [(EXPLORE_FEED, True), (None, False)], ids=["explore", "drawer"])
async def test_a_table_turned_off_raises_a_warning_with_open_in_data(ctx, session, feed, opens):
    session.editor.context[CATALOG_KEY] = Catalog({"data": frozenset({"salaries"})})
    for tool in (
        lambda: ran(describe_table(ctx, "salaries")),
        lambda: ran(run_sql(ctx, "SELECT AVG(salary) FROM salaries")),
        lambda: retried(add_sql(ctx, "data", "pay", "SELECT * FROM salaries")),
    ):
        notice = notice_for(call("describe_table", {"table": "salaries"}, await tool()), feed=feed)
        assert notice.severity == "warning"
        assert notice.title == "salaries is switched off for the assistant"
        assert not notice.highlight_scope
        *open_it, why = notice.actions
        if opens:
            (open_it,) = open_it
            assert (open_it.label, open_it.action) == ("Open salaries in Data", "lumen.open_table")
            assert open_it.arguments == {"ref": "data", "table": "salaries"}
        else:
            assert open_it == []
        assert (why.label, why.action, why.quiet) == ("Why is it off?", "details", True)
        assert "An admin switched salaries off for the assistant in the Data section's catalog" in notice.details


async def test_a_table_the_person_may_not_access_raises_a_warning(ctx, monkeypatch):
    monkeypatch.setattr(agent_data, "can_access_table", lambda *args: False)
    notice = notice_for(call("describe_table", {"table": "orders"}, await ran(describe_table(ctx, "orders"))))
    assert (notice.severity, notice.title, notice.actions) == ("warning", "You don't have access to data › orders", ())


@pytest.fixture
def salaries_denied(monkeypatch):
    """Access rules on the source that keep the person from reading salaries."""
    monkeypatch.setattr(access, "has_access_rules", lambda *args, **kwargs: True)
    monkeypatch.setattr(access, "restricted_tables", lambda *args, **kwargs: frozenset({"salaries"}))


async def test_a_query_reading_a_table_the_person_may_not_access_raises_a_warning(ctx, salaries_denied):
    joined = "SELECT o.amount, s.salary FROM orders o JOIN salaries s USING (customer_id)"
    for tool, run in (
        ("run_sql", lambda: ran(run_sql(ctx, joined))),
        ("add_sql", lambda: retried(add_sql(ctx, "data", "pay", joined))),
    ):
        result = await run()
        notice = notice_for(call(tool, {"sql": joined}, result, status="failed" if tool == "add_sql" else "success"))
        assert (notice.severity, notice.title) == ("warning", "You don't have access to data › salaries")


async def test_answers_and_other_results_raise_no_notice(ctx):
    assert notice_for(call("describe_table", {"table": "orders"}, await ran(describe_table(ctx, "orders")))) is None
    assert notice_for(call("run_sql", {}, None, status="running")) is None
    assert notice_for(call("run_sql", {}, {"not": "text"})) is None


async def test_a_refusal_raises_a_notice_only_for_the_call_that_made_it(ctx, monkeypatch):
    monkeypatch.setattr(agent_data, "can_access_table", lambda *args: False)
    message = await ran(describe_table(ctx, "orders"), call_id="theirs")
    assert notice_for(call("describe_table", {}, message, tool_call_id="theirs")).title == (
        "You don't have access to data › orders"
    )
    # Another call, e.g. in another person's session, returning the same text raises none
    assert notice_for(call("describe_table", {}, message, tool_call_id="mine")) is None


async def test_a_call_id_another_run_reused_raises_no_notice(ctx, monkeypatch):
    monkeypatch.setattr(agent_data, "can_access_table", lambda *args: False)
    # Providers that number their calls give every run a "call_1"
    message = await ran(describe_table(ctx, "orders"), call_id="call_1", run_id="run-a")
    theirs = call("describe_table", {}, message, tool_call_id="call_1")
    assert notice_for(theirs, run_id="run-a").title == "You don't have access to data › orders"
    assert notice_for(theirs, run_id="run-b") is None


async def test_data_quoting_a_refusal_raises_no_notice(ctx, session):
    scope(session, chip_id("data", "orders"))
    message = await ran(describe_table(ctx, "salaries"))
    assert notice_for(call("describe_table", {}, message)) is not None
    # A successful call's result holding a refusal's text, e.g. from a table cell, is no refusal
    quoted = await ran(run_sql(ctx, "SELECT status FROM orders"))
    assert notice_for(call("run_sql", {}, f"{quoted}\n{message}")) is None


async def test_a_refusal_outside_a_tool_call_is_not_recorded(ctx, monkeypatch):
    from collections import OrderedDict

    from lumen.agent import notices

    monkeypatch.setattr(agent_data, "can_access_table", lambda *args: False)
    monkeypatch.setattr(notices, "_REFUSALS", OrderedDict())
    await describe_table(ctx, "orders")
    assert not notices._REFUSALS


def test_open_in_data_uses_the_session_of_the_feed():
    went = []
    arguments = {"ref": "data", "table": "salaries"}
    open_table(arguments, feed=SimpleNamespace(page_actions={"navigate": went.append}))
    assert went == ["/data?table=data.salaries"]
    open_table(arguments, feed=SimpleNamespace(page_actions={}))


# ---------------------------------------------------------------------------
# Column labels


def test_columns_are_labelled_from_short_catalog_descriptions(session, source):
    source.describe("orders", columns={
        "amount": "Order value (EUR)",
        "status": "Whether the order was paid. Open orders are still due.",
        "order_id": {"description": "The order's id in the shop's database, unique per order", "label": "Order"},
    })
    context = session.editor.context
    assert column_label(context, "amount") == "Order value (EUR)"
    assert column_label(context, "order_id") == "Order"
    assert column_label(context, "status") is None
    assert column_label(context, "customer_id") is None


def test_a_column_described_differently_in_two_tables_gets_no_label(session, source):
    source.describe("orders", columns={"customer_id": "Buyer"})
    source.describe("customers", columns={"customer_id": "Customer"})
    assert column_label(session.editor.context, "customer_id") is None
    source.describe("customers", columns={"customer_id": "Buyer"})
    assert column_label(session.editor.context, "customer_id") == "Buyer"


def test_a_column_description_set_replaces_the_one_in_the_sources_metadata(session, source):
    source.metadata = {"orders": {"columns": {"amount": "Gross revenue", "status": "Order status"}}}
    source.describe("orders", columns={"amount": "Net revenue"})
    context = session.editor.context
    assert column_label(context, "amount") == "Net revenue"
    assert column_label(context, "status") == "Order status"


def test_columns_take_no_label_from_tables_the_person_may_not_read(session, source, salaries_denied):
    source.describe("salaries", columns={"salary": "Yearly salary (EUR)", "customer_id": "Employee"})
    source.describe("orders", columns={"amount": "Order value (EUR)"})
    context = session.editor.context
    assert column_label(context, "salary") is None
    assert column_label(context, "customer_id") is None
    assert column_label(context, "amount") == "Order value (EUR)"


def test_columns_take_no_label_from_tables_turned_off(session, source):
    source.describe("salaries", columns={"salary": "Yearly salary (EUR)"})
    session.editor.context[CATALOG_KEY] = Catalog({"data": frozenset({"salaries"})})
    assert column_label(session.editor.context, "salary") is None


def test_a_sessions_chats_get_the_labels_and_navigation(session, source):
    source.describe("orders", columns={"amount": "Order value (EUR)"})
    went = []
    app = SimpleNamespace(editor=session.editor, navigate=went.append)
    attach_answers(app)
    labels = session.editor.column_labels
    assert labels("amount") == "Order value (EUR)"
    assert labels("status") is None
    feed = session.editor.explore_feed
    feed.page_actions["navigate"]("/data")
    assert went == ["/data"]
