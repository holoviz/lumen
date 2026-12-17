"""
A follow-up in a chat that changes an earlier answer's query changes a copy
of it, which keeps the earlier answer's result table name: the assistant is
told that name and reads the copy's rows by it. A table read without a
source still finds the source when the copy added a second node showing it.
"""
import re

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pydantic_ai")

from panel_flowdash import AssetStore
from panel_flowdash.agent import DashboardOps, FlowDashDeps
from panel_flowdash.app import FlowDashApp
from panel_flowdash.asset_store import CHAT_KIND
from panel_flowdash.auth import AuthConfig, Identity
from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from lumen.agent import _graph
from lumen.flowdash import SOURCES_KEY
from lumen.flowdash.nodes import result_table
from lumen.sources.duckdb import DuckDBSource

TABLES = {
    "turbines": "SELECT * FROM (VALUES (1, 1.51), (2, 1.52), (3, 1.53), (4, 2.0), (5, 2.0)) AS t(case_id, p_cap)",
}
DISTRIBUTION = "SELECT p_cap, COUNT(*) AS n FROM turbines GROUP BY p_cap ORDER BY p_cap"
FINER = "SELECT ROUND(p_cap, 1) AS p_cap, COUNT(*) AS n FROM turbines GROUP BY 1 ORDER BY 1"
PEAK = "SELECT p_cap FROM p_cap_distribution ORDER BY n DESC LIMIT 1"


@pytest.fixture
def store(tmp_path):
    return AssetStore(tmp_path / "dashboards.db")


def _scripted(*turns):
    """A model making the calls of each turn in turn, one per request, then answering the turn."""
    pending = [list(calls) for calls in turns]
    made = []

    def respond(messages, info):
        calls = pending[0]
        if not calls:
            pending.pop(0)
            return ModelResponse([TextPart("Done.")])
        name, args = calls.pop(0)
        made.append(name)
        return ModelResponse([ToolCallPart(name, args, tool_call_id=f"call-{len(made)}")])

    import lumen.agent

    from lumen.agent.headless import streamable

    return lumen.agent.create_explore_agent(streamable(FunctionModel(respond))), pending


def _app(store, monkeypatch, explore, **extra):
    identity = Identity(user="alice", oauth_user="alice")
    monkeypatch.setattr("panel_flowdash.app.resolve_identity", lambda _config: identity)
    source = DuckDBSource(uri=":memory:", tables=TABLES)
    agent = Agent(FunctionModel(lambda m, i: ModelResponse([TextPart("")])), deps_type=FlowDashDeps)
    return FlowDashApp(
        registry={},
        component_libraries=["lumen.flowdash"],
        store=store,
        auth_config=AuthConfig(),
        notifications=False,
        include_builtin_components=False,
        editor_options={"context": {SOURCES_KEY: {"turbines": source, **extra}}},
        agent=agent,
        explore_agent=explore,
        chats=True,
    )


def _result(runner, n):
    """What the ``n``-th call the model made returned."""
    return str(runner.state.tool_calls[f"call-{n}"].result)


async def test_a_follow_up_reads_its_copy_of_an_earlier_query_by_its_table(store, monkeypatch):
    explore, pending = _scripted(
        [
            ("describe_table", {"table": "turbines"}),
            ("add_sql", {"source": "turbines", "name": "p_cap_distribution", "sql": DISTRIBUTION}),
        ],
        [
            ("add_sql", {"source": "turbines", "name": "p_cap_distribution", "sql": FINER}),
            ("describe_table", {"table": "turbines"}),
            ("run_sql", {"source": "p_cap_distribution_2", "sql": "SELECT MAX(n) AS top FROM p_cap_distribution"}),
            ("add_sql", {"source": "p_cap_distribution_2", "name": "p_cap_peak", "sql": PEAK}),
        ],
    )
    chat = store.create_asset("alice", "How is p_cap distributed?", kind=CHAT_KIND)
    app = _app(store, monkeypatch, explore)
    app._load_dashboard_sync(chat.asset_id)
    runner = app._agent_session.explore_runner
    await runner.run("How is p_cap distributed?")
    await runner.run("Where does it peak, rounded to one decimal?")
    assert not pending

    exploration = app._agent_session.explorations.exploration()
    editor = exploration.editor
    nodes = {item["instance_id"]: item for item in editor._tile_items}
    # FlowDash before panel-extensions/panel-flowdash#538 copies the source node too, as turbines_2.
    assert {"p_cap_distribution", "p_cap_distribution_2", "p_cap_peak", "turbines"} <= set(nodes)
    assert set(nodes) - {"turbines_2"} == {"p_cap_distribution", "p_cap_distribution_2", "p_cap_peak", "turbines"}
    assert nodes["p_cap_distribution"]["config"]["table"] == "p_cap_distribution"
    assert nodes["p_cap_distribution_2"]["config"]["table"] == "p_cap_distribution"
    edges = {(e["source"], e["target"]) for e in editor.graph.edges}
    copy_source = "turbines_2" if "turbines_2" in nodes else "turbines"
    assert {(copy_source, "p_cap_distribution_2"), ("p_cap_distribution_2", "p_cap_peak")} <= edges

    changed = _result(runner, 3)
    assert changed.startswith("Changed SQL node 'p_cap_distribution_2'"), changed
    assert (
        "'p_cap_distribution_2' is a copy of 'p_cap_distribution' and keeps its result table: a query passing "
        "'p_cap_distribution_2' as source reads it as table 'p_cap_distribution', not 'p_cap_distribution_2'."
    ) in changed, changed
    assert changed.count("is a copy of") == 1, changed
    described = _result(runner, 4)
    assert "No source" not in described and "p_cap" in described, described
    # The original's largest count is 2, the copy's 3.
    top = _result(runner, 5)
    assert re.search(r"^\|\s*top\s*\|$", top, re.M) and re.search(r"^\|\s*3\s*\|$", top, re.M), top
    assert _result(runner, 6).startswith("Placed SQL node 'p_cap_peak'"), _result(runner, 6)

    def rows(name):
        return editor.graph.get_state(name).result.data.to_dict("list")

    assert rows("p_cap_distribution") == {"p_cap": [1.51, 1.52, 1.53, 2.0], "n": [1, 1, 1, 2]}
    assert rows("p_cap_distribution_2") == {"p_cap": [1.5, 2.0], "n": [3, 2]}
    assert rows("p_cap_peak") == {"p_cap": [1.5]}


@pytest.mark.parametrize("disconnected", [False, True], ids=["ready", "disconnected"])
@pytest.mark.parametrize("table", [None, "p_cap_distribution_2", ""], ids=["own-table", "copy-name", "default"])
async def test_a_copy_named_like_a_host_source_is_refused_as_a_source(store, monkeypatch, table, disconnected):
    host = "SELECT 88 AS p_cap, 123 AS n"
    other = DuckDBSource(uri=":memory:", tables=dict.fromkeys(("p_cap_distribution", "p_cap_distribution_2"), host))
    read = ("run_sql", {"source": "p_cap_distribution_2", "sql": "SELECT MAX(n) AS top FROM p_cap_distribution"})
    follow = ("add_sql", {"source": "p_cap_distribution_2", "name": "p_cap_peak", "sql": PEAK})
    explore, pending = _scripted(
        [
            ("describe_table", {"table": "turbines"}),
            ("add_sql", {"source": "turbines", "name": "p_cap_distribution", "sql": DISTRIBUTION}),
        ],
        [("add_sql", {"source": "turbines", "name": "p_cap_distribution", "sql": FINER}), read, follow],
        [
            read,
            follow,
            ("list_tables", {}),
            ("run_sql", {"source": "app:p_cap_distribution_2", "sql": "SELECT n FROM p_cap_distribution"}),
        ],
    )
    chat = store.create_asset("alice", "How is p_cap distributed?", kind=CHAT_KIND)
    app = _app(store, monkeypatch, explore, p_cap_distribution_2=other)
    app._load_dashboard_sync(chat.asset_id)
    runner = app._agent_session.explore_runner
    await runner.run("How is p_cap distributed?")
    editor = app._agent_session.explorations.exploration().editor
    ops = DashboardOps(editor)
    if table is not None:
        ops.set_config("p_cap_distribution", {"table": table})
        await _graph.settled(ops, "p_cap_distribution")
    await runner.run("Where does it peak, rounded to one decimal?")
    editor = app._agent_session.explorations.exploration().editor
    ops = DashboardOps(editor)
    # The host also has a table under the name the copy's result is read by.
    resolved = result_table(_graph.output(ops, "p_cap_distribution_2", "pipeline"))
    other.tables = {**other.tables, resolved: host}
    assert resolved in other.get_tables()
    changed = _result(runner, 3)
    assert "is a copy of" in changed and "ambiguous as a source; pass 'app:p_cap_distribution_2'" in changed, changed
    for n in (4, 5):
        result = _result(runner, n)
        assert "ambiguous" in result and "123" not in result and "88" not in result, result

    # On a later turn the copy is still refused, with a result or without its input.
    if disconnected:
        feeding = next(e["source"] for e in editor.graph.edges if e["target"] == "p_cap_distribution_2")
        ops.disconnect(f"{feeding}.source", "p_cap_distribution_2.source")
        await _graph.settled(ops, "p_cap_distribution_2")
    await runner.run("And the peak now?")
    assert not pending
    for n in (6, 7):
        result = _result(runner, n)
        assert "ambiguous" in result and "app:p_cap_distribution_2" in result, result
        assert "123" not in result and "88" not in result, result
    assert "p_cap_peak" not in {item["instance_id"] for item in editor._tile_items}
    assert "- app:p_cap_distribution_2 (duckdb SQL): " in _result(runner, 8), _result(runner, 8)
    assert "123" in _result(runner, 9), _result(runner, 9)
