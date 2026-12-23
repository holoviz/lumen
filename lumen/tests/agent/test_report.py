
import pytest

pytest.importorskip("duckdb")

from panel_flowdash.agent import TOOLS, OperationError
from panel_flowdash.agent.assistant import Offer
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from lumen.agent import AgentSession, _graph, assistant
from lumen.agent.authoring import (
    add_chart, add_metric, add_sql, add_table, add_text,
)
from lumen.agent.data import list_tables
from lumen.agent.report import MAX_CONTEXT, REPORT_INSTRUCTIONS, report_context
from lumen.flowdash.metrics import read_metrics
from lumen.flowdash.project import parse_project
from lumen.sources.duckdb import DuckDBSource

TABLES = {
    "orders": (
        "SELECT * FROM (VALUES (101, 'east', 30, 'paid'), (102, 'east', 20, 'paid'), "
        "(103, 'west', 40, 'paid'), (104, 'west', 15, 'cancelled')) AS t(order_id, region, amount, status)"
    ),
}
BY_REGION = "SELECT region, SUM(amount) AS total FROM orders WHERE status = 'paid' GROUP BY region ORDER BY total DESC"
BAR = {
    "mark": "bar",
    "encoding": {"x": {"field": "region", "type": "nominal"}, "y": {"field": "total", "type": "quantitative"}},
}
METRICS_YAML = """\
metrics:
  revenue:
    source: data
    table: orders
    description: Paid and cancelled order amounts
    measures:
      total_amount: "SUM(amount)"
    dimensions:
      status: status
"""


@pytest.fixture
def session(source):
    model = FunctionModel(lambda m, i: ModelResponse([TextPart("")]))
    sess = AgentSession(
        source, model, metrics=read_metrics(parse_project(METRICS_YAML, {})),
    )
    yield sess
    sess.close()


async def test_add_metric_waits_for_the_metric_node_to_settle_before_reading_it(ctx, session, monkeypatch):
    waited = []

    async def settled(names=None, downstream=False, timeout=None):
        waited.append((list(names), names[0] in _graph.nodes(session.ops)))
        return True

    monkeypatch.setattr(session.ops, "settled", settled)
    await add_metric(ctx, "revenue", "rev_by_status", measures=["total_amount"], dimensions=["status"])
    await add_metric(ctx, "revenue", "rev_by_status", measures=["total_amount"])
    assert waited == [(["rev_by_status"], True), (["rev_by_status"], True)]


async def test_add_metric_under_a_query_nodes_name_places_it_under_a_free_one(ctx, session):
    await add_sql(ctx, "data", "rev_by_status", "SELECT status, SUM(amount) AS total FROM orders GROUP BY status")
    result = await add_metric(ctx, "revenue", "rev_by_status", measures=["total_amount"], dimensions=["status"])
    assert result.startswith("Placed metric node 'rev_by_status_2'")
    assert "'rev_by_status' is the Lumen SQL node of that name, so the metric went in as 'rev_by_status_2'" in result
    assert _graph.component_of(session.ops, "rev_by_status") == "Lumen/sql"
    assert _graph.component_of(session.ops, "rev_by_status_2") == "Lumen/metric"


async def test_add_metric_beside_a_query_with_the_longest_name_cuts_the_free_name(ctx, session):
    taken = "r" * 64
    await add_sql(ctx, "data", taken, "SELECT status, SUM(amount) AS total FROM orders GROUP BY status")
    result = await add_metric(ctx, "revenue", taken, measures=["total_amount"], dimensions=["status"])
    assert result.startswith(f"Placed metric node '{'r' * 62}_2'")
    assert _graph.component_of(session.ops, f"{'r' * 62}_2") == "Lumen/metric"


async def test_add_metric_beside_a_name_ending_in_an_underscore_takes_no_double_underscore(ctx, session):
    taken, free = "sales_", "sales_2"
    add_text(ctx, "heading", taken, "Sales")
    result = await add_metric(ctx, "revenue", taken, measures=["total_amount"], dimensions=["status"])
    assert result.startswith(f"Placed metric node '{free}'")
    assert _graph.component_of(session.ops, free) == "Lumen/metric"


async def test_list_tables_says_when_a_charts_input_is_not_connected(ctx, session):
    await add_sql(ctx, "data", "paid_by_region", BY_REGION)
    add_chart(ctx, "paid_by_region", "paid_chart", BAR)
    connected = await list_tables(ctx, node="paid_chart")
    assert connected.startswith("- paid_chart (chart of paid_by_region;") and "[" not in connected

    session.ops.disconnect("paid_by_region.result", "paid_chart.data")

    assert await list_tables(ctx, node="paid_chart") == (
        "- paid_chart (chart of nothing; bar; x=region, y=total) "
        "[input data is not connected, so it shows nothing]"
    )


async def test_list_tables_says_when_an_input_waits_for_a_node_without_a_value(ctx, session):
    await add_sql(ctx, "data", "paid_by_region", BY_REGION)
    add_chart(ctx, "paid_by_region", "paid_chart", BAR)

    session.ops.disconnect("data.source", "paid_by_region.source")

    listed = await list_tables(ctx)
    assert "- paid_chart (chart of paid_by_region; bar; x=region, y=total) " \
        "[input data waits for paid_by_region.result, which has no value yet]" in listed
    assert "[input source is not connected, so it shows nothing]" in listed


async def test_list_tables_says_a_disconnected_table_view_shows_nothing(ctx, session):
    await add_sql(ctx, "data", "paid_by_region", BY_REGION)
    add_table(ctx, "paid_by_region", "paid_table")

    session.ops.disconnect("paid_by_region.result", "paid_table.data")

    assert await list_tables(ctx, node="paid_table") == (
        "- paid_table (table view of nothing; spec {}) [input data is not connected, so it shows nothing]"
    )


async def test_report_context_says_what_views_show_and_what_metrics_mean(ctx, session):
    await add_sql(ctx, "data", "paid_by_region", BY_REGION)
    add_chart(ctx, "paid_by_region", "paid_chart", BAR)
    add_table(ctx, "paid_by_region", "paid_table")
    await add_metric(ctx, "revenue", "rev_by_status", measures=["total_amount"], dimensions=["status"])

    text = report_context(session.ops)

    assert "- paid_chart (chart): bar x=region, y=total" in text
    assert "- paid_table (table): " in text
    assert (
        "- rev_by_status: metric 'revenue'. Paid and cancelled order amounts. total_amount = SUM(amount). by status"
    ) in text
    assert "paid_by_region" not in text


def test_report_context_adds_nothing_to_an_empty_dashboard(session):
    assert report_context(session.ops) is None


async def test_report_context_is_bounded(ctx, session):
    await add_sql(ctx, "data", "paid_by_region", BY_REGION)
    for i in range(40):
        add_chart(ctx, "paid_by_region", f"chart_{i}", BAR)

    text = report_context(session.ops)

    assert len(text) <= MAX_CONTEXT + 30
    assert text.endswith("more.")


async def test_view_hint_points_report_text_at_the_sql_node(ctx, session):
    await add_sql(ctx, "data", "paid_by_region", BY_REGION)
    add_chart(ctx, "paid_by_region", "paid_chart", BAR)

    hint = session.ops.node_placeholder_hint("paid_chart")

    assert hint.upstream == "data"
    assert "feeding this view" in hint.note
    with pytest.raises(OperationError, match=r"paid_by_region\.result"):
        session.ops.edit_report([{"op": "insert", "block": {"text": "Top: {{ paid_chart.data }}"}}])


async def test_get_report_appends_lumens_context(ctx, session):
    await add_sql(ctx, "data", "paid_by_region", BY_REGION)
    add_chart(ctx, "paid_by_region", "paid_chart", BAR)
    session.ops.report_context = report_context

    catalogue = session.ops.report_catalogue()

    assert "- paid_chart (chart): bar x=region, y=total" in catalogue


TOOL_NAMES = frozenset(tool.__name__ for tool in TOOLS)


def _offered(kwargs):
    """The instructions of a run offered every FlowDash tool the agent is created with."""
    tools = kwargs["tools"]
    return kwargs["instructions"](Offer(frozenset(TOOL_NAMES if tools is None else tools)))


def test_only_agents_with_report_tools_get_report_instructions(monkeypatch):
    given = []
    monkeypatch.setattr(
        assistant, "create_flowdash_agent",
        lambda *args, **kwargs: given.append(_offered(kwargs)) or assistant.Agent("test"),
    )
    assistant.create_agent("test")
    assistant.create_agent("test", dashboard_tools="layout")
    assistant.create_agent("test", dashboard_tools=["set_config", "place_tile"])
    data, layout, custom = given
    assert REPORT_INSTRUCTIONS in layout
    assert REPORT_INSTRUCTIONS not in data and REPORT_INSTRUCTIONS not in custom


def test_layout_agent_gets_run_pending_wording(monkeypatch):
    given = []
    monkeypatch.setattr(
        assistant, "create_flowdash_agent",
        lambda *args, **kwargs: given.append(_offered(kwargs)) or assistant.Agent("test"),
    )
    assistant.create_agent("test")
    assistant.create_explore_agent("test")
    assistant.create_agent("test", dashboard_tools="layout")
    assistant.create_agent("test", dashboard_tools=None)
    assistant.create_agent("test", dashboard_tools=["edit_report"])
    data, explore, layout, full, custom = given
    wording = assistant.RUN_PENDING_INSTRUCTIONS
    assert "add_sql" in wording and "add_chart" in wording
    assert wording not in data and wording not in explore and wording not in custom
    assert wording in layout and wording in full


async def test_report_guidance_follows_the_report_tools_a_run_is_offered():
    seen = []

    def capture(messages, info):
        seen.append(info)
        return ModelResponse(parts=[TextPart("ok")])

    model = FunctionModel(capture)
    agent = assistant.create_agent(model, dashboard_tools="layout")
    sess = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), model, agent=agent)
    try:
        # A dashboard without a report of its own is offered no report tools
        await agent.run("Hi", deps=sess.deps)
        sess.ops.ask_in_report("What is paid revenue by region?")
        await agent.run("Hi", deps=sess.deps)
    finally:
        sess.close()
    without, with_report = seen
    for info, has_report in ((without, False), (with_report, True)):
        offered = {tool.name for tool in info.function_tools}
        assert ("run_pending" in offered) is ("edit_report" in offered) is has_report
        assert (assistant.RUN_PENDING_INSTRUCTIONS.strip() in info.instructions) is has_report
        assert (REPORT_INSTRUCTIONS.strip() in info.instructions) is has_report


async def test_layout_agent_answers_pending_report_question_with_lumen_tools():
    from panel_flowdash.report import turn_outputs
    from pydantic_ai.messages import ToolCallPart

    seen_instructions: list[str] = []

    def step(messages, info):
        if messages and getattr(messages[0], "instructions", None):
            seen_instructions.append(messages[0].instructions)
        return ModelResponse(next(calls))

    model = FunctionModel(step)
    agent = assistant.create_agent(model, dashboard_tools="layout")
    sess = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), model, agent=agent)
    try:
        turn_id = sess.ops.ask_in_report("What is paid revenue by region?")
        calls = iter([
            [ToolCallPart("run_pending", {"turn": turn_id})],
            [ToolCallPart("list_tables", {})],
            [ToolCallPart("add_sql", {"source": "data", "name": "paid_by_region", "sql": BY_REGION})],
            [ToolCallPart("add_chart", {"data": "paid_by_region", "name": "paid_chart", "spec": BAR})],
            [TextPart("Paid revenue is highest in the east region.")],
        ])
        result = await sess.ask(f"Answer pending question {turn_id}")
        assert result.error is None
        assert any(assistant.RUN_PENDING_INSTRUCTIONS.strip() in text for text in seen_instructions)
        assert "paid_by_region" in result.nodes and "paid_chart" in result.nodes
        pending = [t for t in sess.editor.turns if t.id == turn_id]
        assert pending and pending[0].status != "pending"
        assert turn_outputs(sess.editor, turn_id)
    finally:
        sess.close()
