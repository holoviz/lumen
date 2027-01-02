from types import SimpleNamespace

import pytest

pytest.importorskip("duckdb")

from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from lumen.agent import AgentSession, assistant, honesty
from lumen.agent.honesty import (
    LOW_ON_REQUESTS, OUT_OF_REQUESTS, REPEATED, REVIEW_MARK, graph_changes,
)
from lumen.agent.labels import TOOL_LABELS, register_tool_labels
from lumen.sources.duckdb import DuckDBSource

from ._helpers import BAR, BY_REGION, TABLES

LIST = [ToolCallPart("list_tables", {})]


@pytest.fixture
def review(monkeypatch):
    monkeypatch.setattr(assistant, "REVIEW_TURNS", True)


def script(*responses):
    """A model answering each request with the next response, recording the messages and tools of each."""
    requests = []

    def respond(messages, info):
        requests.append((messages[-1], info))
        return ModelResponse(parts=list(responses[min(len(requests), len(responses)) - 1]))

    return FunctionModel(respond, model_name="scripted"), requests


async def ask(model, *prompts):
    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), model)
    try:
        return [await session.ask(prompt) for prompt in prompts]
    finally:
        session.close()


def text_of(request) -> str:
    return "\n".join(str(getattr(part, "content", "")) for part in request.parts)


def doc(nodes, tiles=(), title="Untitled", edges=()):
    return {"title": title, "nodes": nodes, "edges": list(edges), "layout": {"tiles": list(tiles)}}


def test_graph_changes_names_what_was_added_changed_moved_and_removed():
    sql = {"component": "Lumen/sql", "config": {"sql": "SELECT 1"}}
    chart = {"component": "Views/VegaLite", "config": {"spec": {"mark": "bar"}}}
    before = doc({"a": sql, "b": chart, "gone": sql}, [{"node": "b", "width": 100}])
    after = doc(
        {"a": {**sql, "config": {"sql": "SELECT 2"}}, "b": chart, "c": chart, "d": sql},
        [{"node": "b", "width": 50}, {"node": "c", "width": 50}, {"node": "d", "visible": False}],
        title="Sales",
    )
    changes = graph_changes(before, after)
    assert changes[0].startswith("added c (") and "on the grid" in changes[0] and "d (" in changes[0]
    assert "hidden" in changes[0]
    assert changes[1].startswith("changed a (")
    assert changes[2].startswith("moved or resized b (")
    assert changes[3:] == ["removed gone", "titled the dashboard 'Sales'"]
    assert graph_changes(after, after) == []


def test_graph_changes_counts_a_rewired_node_as_changed():
    nodes = {"a": {"component": "Lumen/sql"}, "b": {"component": "Lumen/sql"}, "chart": {"component": "Views/VegaLite"}}
    before = doc(nodes, edges=[{"from": "a.pipeline", "to": "chart.data"}])
    after = doc(nodes, edges=[{"from": "b.pipeline", "to": "chart.data"}])
    [changed] = graph_changes(before, after)
    assert changed.startswith("changed a (") and "b (" in changed and "chart (" in changed


def test_graph_changes_leaves_a_node_read_by_a_new_node_unchanged():
    sql = {"component": "Lumen/sql", "config": {"sql": "SELECT 1"}}
    chart = {"component": "Views/VegaLite", "config": {"spec": {"mark": "bar"}}}
    before = doc({"source": sql, "old_chart": chart}, edges=[{"from": "source.pipeline", "to": "old_chart.data"}])
    after = doc({"source": sql, "old_chart": chart, "new_chart": chart},
                edges=[{"from": "source.pipeline", "to": "old_chart.data"},
                       {"from": "source.pipeline", "to": "new_chart.data"}])
    [added] = graph_changes(before, after)
    assert added.startswith("added new_chart (")


async def test_a_turn_that_changed_the_dashboard_is_reviewed_once_with_its_changes(review):
    model, requests = script(
        LIST,
        [ToolCallPart("add_sql", {"source": "data", "name": "paid_by_region", "sql": BY_REGION})],
        [ToolCallPart("add_chart", {"data": "paid_by_region", "name": "paid_chart", "spec": BAR})],
        [TextPart("Done.")],
        [TextPart("East has 50 in paid orders.")],
    )
    [turn] = await ask(model, "Paid totals by region as a chart")
    assert turn.error is None and turn.output == "East has 50 in paid orders."
    assert len(requests) == 5
    review_text = text_of(requests[4][0])
    assert REVIEW_MARK in review_text
    assert "added paid_by_region (SQL" in review_text and "paid_chart (" in review_text
    assert not any(REVIEW_MARK in text_of(request) for request, _ in requests[:4])


async def test_a_turn_that_changed_nothing_is_not_reviewed(review):
    model, requests = script(LIST, [TextPart("There are two tables.")])
    [turn] = await ask(model, "What tables are there?")
    assert turn.output == "There are two tables." and len(requests) == 2


async def test_the_review_is_off_without_review_turns(monkeypatch):
    monkeypatch.setattr(assistant, "REVIEW_TURNS", False)
    model, requests = script(
        LIST, [ToolCallPart("add_sql", {"source": "data", "name": "paid_by_region", "sql": BY_REGION})], [TextPart("Done.")],
    )
    [turn] = await ask(model, "Paid totals by region")
    assert turn.output == "Done." and len(requests) == 3


@pytest.mark.parametrize("reviews", [True, False])
async def test_a_run_keeps_the_dashboard_only_to_review_it_and_until_it_ends(monkeypatch, reviews):
    monkeypatch.setattr(assistant, "REVIEW_TURNS", reviews)
    reads, guards = [], []
    read = honesty._doc
    monkeypatch.setattr(honesty, "_doc", lambda ops: reads.append(ops) or read(ops))
    init = honesty.TurnGuard.__init__
    monkeypatch.setattr(honesty.TurnGuard, "__init__", lambda self, *a, **k: guards.append(self) or init(self, *a, **k))
    model, requests = script(
        [ToolCallPart("add_sql", {"source": "data", "name": "paid_by_region", "sql": BY_REGION})],
        [TextPart("Done.")], [TextPart("Paid totals by region are on the dashboard.")],
    )
    [turn] = await ask(model, "Paid totals by region")
    assert turn.error is None
    # Read at the start of the run and again for its review
    assert len(reads) == (2 if reviews else 0)
    assert [guard.reviews for guard in guards] == [reviews] and not guards[0]._runs


async def test_a_repeated_error_is_named_and_the_same_call_refused_after_two_failures():
    bad = {"source": "data", "name": "x", "sql": "SELECT nope FROM orders"}
    model, requests = script(
        LIST,
        [ToolCallPart("add_sql", bad)],
        [ToolCallPart("add_sql", {**bad, "sql": "SELECT nope  FROM orders"})],
        [ToolCallPart("add_sql", {**bad, "sql": "SELECT nope  FROM orders"})],
        [ToolCallPart("add_sql", {**bad, "sql": "SELECT nope  FROM orders"})],
        [TextPart("I could not query it.")],
    )
    [turn] = await ask(model, "Anything")
    assert turn.error is None and turn.output == "I could not query it."
    first, second, third, fourth = (text_of(requests[i][0]) for i in range(2, 6))
    assert REPEATED.strip() not in first
    assert REPEATED.strip() in second and REPEATED.strip() in third
    assert fourth.startswith("Refused: this call failed the same way 2 times")


async def test_a_call_with_its_arguments_in_another_order_is_the_same_call():
    bad = {"source": "data", "name": "x", "sql": "SELECT nope FROM orders"}
    model, requests = script(
        LIST,
        [ToolCallPart("add_sql", bad)],
        [ToolCallPart("add_sql", dict(reversed(bad.items())))],
        [ToolCallPart("add_sql", {"sql": bad["sql"], "source": "data", "name": "x"})],
        [TextPart("I could not query it.")],
    )
    [turn] = await ask(model, "Anything")
    assert turn.output == "I could not query it."
    assert REPEATED.strip() in text_of(requests[3][0])
    assert text_of(requests[4][0]).startswith("Refused: this call failed the same way 2 times")


async def test_a_failed_call_runs_again_once_an_edit_has_succeeded():
    chart = ToolCallPart("add_chart", {"data": "paid_by_region", "name": "paid_chart", "spec": BAR})
    model, requests = script(
        LIST,
        [chart],
        [chart],
        [ToolCallPart("add_sql", {"source": "data", "name": "paid_by_region", "sql": BY_REGION})],
        [chart],
        [TextPart("Done.")],
    )
    [turn] = await ask(model, "Paid totals by region as a chart")
    assert turn.error is None and turn.output == "Done."
    assert REPEATED.strip() in text_of(requests[3][0])
    assert "Refused: this call failed" not in text_of(requests[5][0])
    assert "paid_chart" in turn.nodes


def test_a_partial_output_is_not_reviewed():
    guard = honesty.TurnGuard()
    guard._runs["run"] = honesty._Run({"nodes": {}})
    after = SimpleNamespace(document={"nodes": {"a": {"component": "Lumen/sql"}}})
    ops = SimpleNamespace(has_open_dashboard=True, snapshot=lambda: after)
    ctx = SimpleNamespace(run_id="run", partial_output=True, usage=SimpleNamespace(requests=1), deps=SimpleNamespace(ops=ops))
    assert guard.review(ctx) is None
    assert not guard._runs["run"].reviewed
    assert REVIEW_MARK in guard.review(SimpleNamespace(**{**vars(ctx), "partial_output": False}))


async def test_a_changed_call_with_the_same_error_still_runs():
    calls = [ToolCallPart("add_sql", {"source": "data", "name": "x", "sql": f"SELECT nope{i} FROM orders"}) for i in range(3)]
    model, requests = script(LIST, *([c] for c in calls), [TextPart("Done.")])
    [turn] = await ask(model, "Anything")
    assert turn.output == "Done."
    assert not any("Refused: this call failed" in text_of(requests[i][0]) for i in range(2, 5))


async def test_a_turn_stops_calling_tools_at_its_request_budget(monkeypatch):
    monkeypatch.setattr(honesty, "REQUEST_BUDGET", 4)

    def tool_choice(info):
        return (info.model_settings or {}).get("tool_choice")

    def respond(messages, info):
        seen.append(info)
        if tool_choice(info) == "none":
            return ModelResponse(parts=[TextPart("Out of steps.")])
        return ModelResponse(parts=[ToolCallPart("describe_table", {"table": "orders", "columns": [f"c{len(seen)}"]})])

    seen = []
    [turn] = await ask(FunctionModel(respond), "Keep looking")
    assert turn.error is None and turn.output == "Out of steps."
    assert len(seen) == 4
    # The last request keeps its tools: a request whose history holds tool calls but which
    # offers no tools is rejected by Bedrock.
    assert all(info.function_tools for info in seen)
    assert [tool_choice(info) for info in seen] == [None, None, None, "none"]
    assert OUT_OF_REQUESTS in (seen[3].instructions or "")
    assert OUT_OF_REQUESTS not in (seen[0].instructions or "")


async def test_a_turn_near_its_request_budget_is_told_to_make_its_calls_together(monkeypatch):
    monkeypatch.setattr(honesty, "REQUEST_BUDGET", 6)

    def respond(messages, info):
        seen.append(info.instructions or "")
        if (info.model_settings or {}).get("tool_choice") == "none":
            return ModelResponse(parts=[TextPart("Out of steps.")])
        return ModelResponse(parts=[ToolCallPart("describe_table", {"table": "orders", "columns": [f"c{len(seen)}"]})])

    seen = []
    await ask(FunctionModel(respond), "Keep looking")
    assert len(seen) == 6
    told = [next((left for left in (1, 2, 3) if LOW_ON_REQUESTS.format(left=left) in text), None) for text in seen]
    assert told == [None, None, 3, 2, 1, None]
    assert OUT_OF_REQUESTS in seen[5]


def test_the_instructions_explain_the_mentions_the_chat_writes():
    from panel_agents.components.chat import Mention

    assert Mention("sales_chart").written == "@sales_chart"
    assert Mention("Sales by region").written == '@"Sales by region"'
    for text in (assistant.INSTRUCTIONS, assistant.EXPLORE_INSTRUCTIONS):
        assert 'A message that starts with @name or @"name" is about that node' in text


def test_the_instructions_ask_for_scopes_and_limitations_in_the_answer():
    assert "Meet every scope the request names" in assistant.INSTRUCTIONS
    assert "never in a text node, title or caption" in assistant.INSTRUCTIONS


def test_reading_a_document_does_not_count_as_placing_a_query():
    messages = [ModelResponse([
        ToolCallPart("run_sql", {"sql": "SELECT 1"}), ToolCallPart("read_passage", {}),
    ])]
    assert assistant.answered_from_run_sql(messages)
    assert {"list_documents", "search_documents", "read_passage", "quote_passage"} <= honesty.READING_TOOLS


def test_lumen_tools_have_step_labels():
    from lumen.agent.authoring import authoring_toolset
    from lumen.agent.controls import controls_toolset, kpi_toolset
    from lumen.agent.data import data_toolset

    names = {*data_toolset().tools, *authoring_toolset().tools, *kpi_toolset().tools, *controls_toolset().tools}
    assert names | {"load_tools"} == set(TOOL_LABELS)
    for name, label in TOOL_LABELS.items():
        for args in ({}, {"name": "sales", "table": "orders", "column": "region", "metric": "revenue",
                          "analysis": "Shares", "label": "Revenue", "node": "sales"}):
            text = label(args) if callable(label) else label
            assert text and text[0].isupper() and "None" not in text, (name, text)
    assert TOOL_LABELS["add_sql"]({"name": "sales"}) == "Query sales"
    assert TOOL_LABELS["add_kpi"]({"name": "kpi_revenue", "label": "Revenue"}) == "Add the KPI Revenue"
    assert TOOL_LABELS["add_kpi"]({"node_id": "revenue", "name": None}) == "Add the KPI revenue"


def test_lumen_step_labels_are_registered_with_flowdash():
    from panel_flowdash.agent import TOOL_LABELS as flowdash_labels

    register_tool_labels()
    assert all(flowdash_labels[name] is label for name, label in TOOL_LABELS.items())
    assert flowdash_labels["add_node"] is not None
