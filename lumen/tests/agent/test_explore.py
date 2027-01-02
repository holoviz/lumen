import pytest

pytest.importorskip("duckdb")

from pydantic_ai.messages import (
    ModelResponse, RetryPromptPart, TextPart, ToolCallPart, ToolReturnPart,
)
from pydantic_ai.models.function import FunctionModel

from lumen.agent import create_agent, create_explore_agent
from lumen.agent.assistant import (
    EXPLORE_FOLLOW_UPS, EXPLORE_INSTRUCTIONS, FOLLOW_UPS, INSTRUCTIONS,
)
from lumen.agent.headless import streamable
from lumen.flowdash import (
    METRIC_ID, SOURCE_ID, SQL_ID, bound_sources,
)
from lumen.flowdash.app import build_routes
from lumen.tests.agent._helpers import with_loads

TOTALS = 'SELECT category, SUM(amount) AS total FROM "{table}" GROUP BY category'


def tools(agent):
    return {tool for toolset in agent.toolsets for tool in getattr(toolset, "tools", {})}


def test_the_explore_agent_has_lumens_tools_but_cannot_remove_nodes():
    agent = create_explore_agent("test")

    assert {"list_tables", "add_sql", "add_chart", "run_sql", "set_config"} <= tools(agent)
    assert "remove_node" not in tools(agent)
    assert agent.name == "Explore"


def test_explore_builds_follow_ups_on_earlier_answers_and_the_drawer_edits_them():
    assert FOLLOW_UPS in INSTRUCTIONS and EXPLORE_FOLLOW_UPS not in INSTRUCTIONS
    assert EXPLORE_FOLLOW_UPS in EXPLORE_INSTRUCTIONS and FOLLOW_UPS not in EXPLORE_INSTRUCTIONS
    assert "but never change them" in EXPLORE_INSTRUCTIONS and "remove_node" not in EXPLORE_INSTRUCTIONS
    assert "use set_config only to fix a node you placed for the current question" in EXPLORE_INSTRUCTIONS.replace("\n  ", " ")
    assert "edit that\n  answer's nodes in place" in INSTRUCTIONS
    assert "remove_node" in tools(create_agent("test"))


@pytest.mark.parametrize("models", [["test"], ["test=Test", "openai:gpt-6-luna=Luna"]])
def test_lumen_serve_gives_explore_lumens_explore_agent(tmp_path, models):
    csv = tmp_path / "sales.csv"
    csv.write_text("category,amount\nA,10\nB,20\n")
    app = build_routes([str(csv)], db_path=tmp_path / "dash.db", agent_model=models)["/"]()

    agent, explore = app.agent_session.runner.agent, app.agent_session.explore_runner.agent

    assert explore.name == "Explore"
    assert "add_sql" in tools(explore)
    assert "add_sql" in tools(agent) and agent is not explore


def scripted(*steps, before=None):
    """
    A streaming model making one step per request: a tool call as
    ``(tool, args)``, or a final text; it records the requests it got.
    ``before(n)``, if given, runs before the n-th request is answered.
    """
    requests = []

    def respond(messages, info):
        requests.append(messages[-1])
        if before is not None:
            before(len(requests))
        step = steps[len(requests) - 1]
        if isinstance(step, str):
            return ModelResponse(parts=[TextPart(step)])
        tool, args = step
        return ModelResponse(parts=[ToolCallPart(tool, args, tool_call_id=f"call-{len(requests)}")])

    return streamable(FunctionModel(respond, model_name="scripted")), requests


def results(requests):
    """What each tool call returned, or the retry it asked for, by tool call id."""
    return {
        part.tool_call_id: str(part.content) for request in requests for part in request.parts
        if isinstance(part, (ToolReturnPart, RetryPromptPart))
    }


def exploring(tmp_path, **routes):
    """
    ``lumen serve`` on a CSV of sales with Lumen's Explore agent
    on a fresh dashboard, ``routes`` passed to ``build_routes``.
    ``script(*steps)`` scripts the agent's next run, which ``ask`` runs, as
    FlowDash's Explore view does.
    """
    csv = tmp_path / "sales.csv"
    csv.write_text("category,amount\nA,10\nB,20\nB,5\n")
    app = build_routes([str(csv)], db_path=tmp_path / "dash.db", agent_model=["test"], **routes)["/"]()
    app.editor.new_dashboard("Sales")
    session = app.agent_session
    source = next(iter(bound_sources(session.ops.editor).values()))

    class Explore:
        table = source.get_tables()[0]
        totals = TOTALS.format(table=table)
        ops = session.ops
        explorations = session.explorations
        runner = session.explore_runner
        requests: list = []
        model = None

        def script(self, *steps, before=None):
            self.model, self.requests = scripted(*steps, before=before)
            self.runner.messages = []

        async def ask(self, question):
            # Runs only go to an offered model, so the agent Lumen's factory builds
            # on the app's model answers with the script.
            agent = session.factory_agent("explore", "test", None)
            with agent.override(model=self.model):
                await self.runner.run(question)
            return self.runner.run_id

        def close(self):
            session.explorations.dispose()

    return Explore()


@pytest.fixture
def explore_app(tmp_path):
    explore = exploring(tmp_path)
    yield explore
    explore.close()


def _source(explore_app):
    return next(iter(bound_sources(explore_app.ops.editor)))


async def test_explore_runs_lumens_tools_as_its_own_on_the_exploration(explore_app):
    ref = _source(explore_app)
    explore_app.ops.add_node(SOURCE_ID, {"ref": ref}, name="data")
    explore_app.script(("add_sql", {"source": "data", "name": "totals", "sql": explore_app.totals}), "Done.")
    run = await explore_app.ask("Total by category")

    exploration = explore_app.explorations.exploration()
    assert results(explore_app.requests)["call-1"].startswith("Placed SQL node 'totals'")
    assert exploration.leaves(run) == ["totals"]
    assert [node["name"] for node in explore_app.ops.nodes()] == ["data"]


async def test_explore_previews_the_copy_it_makes_of_an_earlier_answer(explore_app):
    explore_app.ops.add_node(SOURCE_ID, {"ref": _source(explore_app)}, name="data")
    explore_app.script(("add_sql", {"source": "data", "name": "totals", "sql": explore_app.totals}), "Done.")
    first = await explore_app.ask("Total by category")
    explore_app.script(
        ("set_config", {"name": "totals", "config": {"sql": f'SELECT category, COUNT(*) AS n FROM "{explore_app.table}" GROUP BY category'}}),
        "Done.",
    )
    await explore_app.ask("Count them instead")

    result = results(explore_app.requests)["call-1"]
    ex = explore_app.explorations
    assert "'totals' as 'totals_2'" in result and "Use 'totals_2' from now on." in result
    assert "n" in result.split("Result")[1] and "total" not in result.split("Result")[1].split("Data checks")[0]
    assert "COUNT(*)" in ex.node_config("totals_2")["sql"]
    assert "SUM(amount)" in ex.node_config("totals")["sql"] and ex.exploration().leaves(first) == ["totals"]


async def test_explore_previews_the_copy_again_when_a_request_edits_the_original_twice(explore_app):
    explore_app.ops.add_node(SOURCE_ID, {"ref": _source(explore_app)}, name="data")
    explore_app.script(("add_sql", {"source": "data", "name": "totals", "sql": explore_app.totals}), "Done.")
    await explore_app.ask("Total by category")
    count = f'SELECT category, COUNT(*) AS n FROM "{explore_app.table}" GROUP BY category'
    biggest = f'SELECT category, MAX(amount) AS biggest FROM "{explore_app.table}" GROUP BY category'
    explore_app.script(
        ("set_config", {"name": "totals", "config": {"sql": count}}),
        ("set_config", {"name": "totals", "config": {"sql": biggest}}),
        "Done.",
    )
    await explore_app.ask("Count them, no, the largest amount instead")

    second = results(explore_app.requests)["call-2"]
    ex = explore_app.explorations
    assert "biggest" in second.split("Result")[1] and "totals_3" not in [n["name"] for n in ex.nodes()]
    assert "MAX(amount)" in ex.node_config("totals_2")["sql"] and "SUM(amount)" in ex.node_config("totals")["sql"]


async def test_explore_reports_a_refused_change_of_a_dashboard_node_without_a_preview(explore_app):
    explore_app.ops.add_node(SOURCE_ID, {"ref": _source(explore_app)}, name="data")
    explore_app.ops.add_node(SQL_ID, {"sql": explore_app.totals, "table": "totals"}, name="totals")
    explore_app.ops.connect("data.source", "totals.source")
    explore_app.script(("set_config", {"name": "totals", "config": {"sql": f'SELECT 1 AS x FROM "{explore_app.table}"'}}), "Done.")
    await explore_app.ask("Change the totals")

    result = results(explore_app.requests)["call-1"]
    assert result.startswith("Refused:") and "Result" not in result
    assert explore_app.ops.node_config("totals")["sql"] == explore_app.totals


async def test_explore_reports_refusals_of_lumens_tools_without_using_up_retries(explore_app):
    explore_app.ops.add_node(SOURCE_ID, {"ref": _source(explore_app)}, name="data")
    explore_app.ops.editor.read_only = True
    call = ("add_sql", {"source": "data", "name": "totals", "sql": explore_app.totals})
    explore_app.script(*[call] * 5, "I can't.")
    await explore_app.ask("Total by category")

    refusals = [part for request in explore_app.requests[1:6] for part in request.parts]
    assert len(refusals) == 5
    assert all(part.outcome != "retried" and str(part.content).startswith("Refused: ") for part in refusals)
    assert explore_app.runner.error is None


async def test_explore_stops_lumens_tools_once_the_user_opens_another_dashboard(explore_app):
    explore_app.ops.add_node(SOURCE_ID, {"ref": _source(explore_app)}, name="data")
    def switch(n):
        if n == 2:
            explore_app.ops.editor.new_dashboard("Other")

    explore_app.script(
        ("list_tables", {}), ("add_sql", {"source": "data", "name": "totals", "sql": explore_app.totals}), "Stopped.",
        before=switch,
    )
    await explore_app.ask("Total by category")

    assert results(explore_app.requests)["call-2"].startswith("Refused: the user switched to another dashboard")


BAR = {"mark": "bar", "encoding": {"x": {"field": "category", "type": "nominal"}, "y": {"field": "total", "type": "quantitative"}}}


async def test_explore_can_show_a_kpi_without_editing_the_dashboard(explore_app):
    explore_app.script(*with_loads(
        ("add_sql", {"source": _source(explore_app), "name": "totals", "sql": explore_app.totals}),
        ("add_kpi", {"data": "totals", "name": "categories", "aggregate": "count"}),
        "Done.",
    ))
    run = await explore_app.ask("Show the number of categories as a KPI")
    assert "= 2." in results(explore_app.requests)["call-3"]
    assert explore_app.explorations.exploration().leaves(run) == ["categories"]
    assert explore_app.ops.nodes() == []


async def test_explore_answers_on_a_fresh_dashboard_from_the_apps_sources(explore_app):
    ref = _source(explore_app)
    explore_app.script(
        ("add_sql", {"source": ref, "name": "totals", "sql": explore_app.totals}),
        ("add_chart", {"data": "totals", "name": "totals_chart", "spec": BAR}),
        "Done.",
    )
    run = await explore_app.ask("Chart the totals by category")

    found = results(explore_app.requests)
    ex = explore_app.explorations
    assert found["call-1"].startswith("Placed SQL node 'totals'") and found["call-2"].startswith("Placed chart")
    assert ex.node_config(ref) == {"ref": ref}
    assert ex.exploration().leaves(run) == ["totals_chart"]
    assert explore_app.ops.nodes() == []


@pytest.fixture
def metric_app(tmp_path):
    project = tmp_path / "flowdash.yaml"
    project.write_text(
        "metrics:\n  revenue:\n    source: sales\n    table: sales\n"
        "    measures:\n      total: SUM(amount)\n      orders: COUNT(*)\n    dimensions:\n      category: category\n"
    )
    explore = exploring(tmp_path, project=project)
    explore.ops.add_node(METRIC_ID, {"metric": "revenue", "measures": ["total"], "dimensions": ["category"]}, name="by_category")
    yield explore
    explore.close()


async def test_explore_builds_on_a_dashboard_metric_and_copies_an_earlier_one(metric_app):
    metric_app.script(*with_loads(
        ("add_metric", {"metric": "revenue", "name": "by_category", "measures": ["orders"]}),
        ("add_metric", {"metric": "revenue", "name": "orders", "measures": ["orders"], "dimensions": ["category"]}),
        "Done.",
    ))
    first = await metric_app.ask("Count the orders per category")
    refused, placed = (results(metric_app.requests)[f"call-{n}"] for n in (2, 3))
    metric_app.script(*with_loads(("add_metric", {"metric": "revenue", "name": "orders", "measures": ["orders"]}), "Done."))
    await metric_app.ask("Only the total count")
    changed = results(metric_app.requests)["call-2"]

    ex = metric_app.explorations
    assert refused.startswith("Refused: 'by_category' is a node of the dashboard") and "under another name" in refused
    assert placed.startswith("Placed metric node 'orders'")
    assert changed.startswith("Changed metric node 'orders_2'") and "Use 'orders_2' from now on." in changed
    assert ex.node_config("orders")["dimensions"] == ["category"] and ex.node_config("orders_2")["dimensions"] == []
    assert ex.exploration().leaves(first) == ["orders"]
    assert metric_app.ops.node_config("by_category")["measures"] == ["total"]
    assert [node["name"] for node in metric_app.ops.nodes()] == ["by_category"]



async def test_explore_places_text_in_the_feed_without_a_layout(explore_app):
    explore_app.script(*with_loads(
        ("add_text", {"kind": "heading", "name": "title", "text": "Sales", "size": "Title", "position": "top"}),
        ("add_text", {"kind": "markdown", "name": "note", "text": "Paid only.", "before": "nowhere"}),
        ("add_text", {"kind": "markdown", "name": "plain", "text": "No layout."}),
        "Done.",
    ))
    await explore_app.ask("Title it")
    shown = results(explore_app.requests)
    skipped = " Explore shows it in the feed, so position, before and after do not apply."
    assert shown["call-2"] == "Placed heading 'title'." + skipped
    assert shown["call-3"] == "Placed markdown 'note'." + skipped
    assert shown["call-4"] == "Placed markdown 'plain'."
