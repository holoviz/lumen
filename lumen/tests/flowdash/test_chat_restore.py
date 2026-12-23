"""
A chat whose answer is a chart on a SQL node opens again with the chart on
its query's result, whether the chat was saved by this build or, as in the
fixture below, by an earlier one, once ``lumen serve`` has rewritten its
former Lumen view to FlowDash's.
"""
import panel as pn
import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pydantic_ai")

from panel_flowdash import AssetStore
from panel_flowdash.agent import FlowDashDeps
from panel_flowdash.app import FlowDashApp
from panel_flowdash.asset_store import CHAT_KIND, AssetEdge, AssetItem
from panel_flowdash.auth import AuthConfig, Identity
from panel_flowdash.turns import AssetTurn
from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from lumen.flowdash import SOURCES_KEY, migrate_former_views
from lumen.sources.duckdb import DuckDBSource

TABLES = {
    "transactions": (
        "SELECT * FROM (VALUES ('Acme', true), ('Acme', false), ('Globex', false), ('Globex', false)) "
        "AS t(merchant_name, is_fraud)"
    ),
}
SQL = (
    "SELECT merchant_name, 10000.0 * SUM(CASE WHEN is_fraud THEN 1 ELSE 0 END) / COUNT(*) AS fraud_rate_bps "
    "FROM transactions GROUP BY merchant_name ORDER BY fraud_rate_bps DESC"
)
SPEC = {
    "title": "Fraud rate by merchant",
    "mark": {"type": "bar"},
    "encoding": {
        "y": {"field": "merchant_name", "type": "nominal", "sort": "-x"},
        "x": {"field": "fraud_rate_bps", "type": "quantitative"},
    },
}
RUN = "explore-a1655b24aef741a7"
QUESTION = "Which merchants have the highest fraud rate this quarter?"


def _app(store, monkeypatch, explore_agent=None):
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
        editor_options={"context": {SOURCES_KEY: {"fraud": source}}},
        agent=agent,
        explore_agent=explore_agent or agent,
        chats=True,
    )


def _open(store, monkeypatch, chat_id):
    app = _app(store, monkeypatch)
    app._load_dashboard_sync(chat_id)
    feed = app._editor.explore_feed
    feed.shown = True
    feed.sync()
    return app, feed


def _old_chat(store):
    """The chat as the build of 12 December saved it: its answer's nodes, edges and turn, no uids."""
    chat = store.create_asset("alice", QUESTION, kind=CHAT_KIND)
    chat.replace_nodes(
        [
            AssetItem("fraud", "Lumen/source", 0, 11, {"ref": "fraud"}, origin="tb4f72fef"),
            AssetItem("merchant_rates", "Lumen/sql", 380, 0, {"sql": SQL, "table": "merchant_rates"},
                      origin="tb4f72fef"),
            AssetItem("merchant_rates_chart", "Lumen/view", 760, 0, {"spec": SPEC}, origin="tb4f72fef"),
        ],
        [
            AssetEdge("fraud", "source", "merchant_rates", "source"),
            AssetEdge("merchant_rates", "result", "merchant_rates_chart", "pipeline"),
        ],
    )
    chat.turns = [AssetTurn(id="tb4f72fef", actor="agent", at="2026-12-12T10:40:52Z", run=RUN, question=QUESTION)]
    store.save_asset(chat)
    return chat.asset_id


def _shows_chart(feed, run, node):
    from panel_flowdash.ui.waiting import WaitingPlaceholder

    card = feed._render_answer(run, node)
    waiting = [p for p in card.select(WaitingPlaceholder) if p.visible]
    return not waiting and "no longer live" not in str(card) and bool(card.select(pn.ui.Vega))


@pytest.fixture
def store(tmp_path):
    return AssetStore(tmp_path / "dashboards.db")


def test_a_chat_saved_by_an_earlier_build_opens_with_its_chart_on_its_query(store, monkeypatch):
    chat_id = _old_chat(store)
    assert migrate_former_views(store) == 1

    app, feed = _open(store, monkeypatch, chat_id)

    exploration = app._agent_session.explorations.exploration()
    editor = exploration.editor
    assert ("merchant_rates", "result", "merchant_rates_chart", "data") in {
        (e["source"], e["source_port"], e["target"], e["target_port"]) for e in editor.graph.edges
    }
    chart = editor.node_component("merchant_rates_chart")
    assert chart._last_frame is not None and chart._last_frame["merchant_name"].to_list() == ["Acme", "Globex"]
    assert _shows_chart(feed, RUN, "merchant_rates_chart")


async def test_a_chart_answer_asked_in_a_chat_opens_again_with_its_chart(store, monkeypatch):
    calls = iter([
        ("describe_table", {"table": "transactions"}),
        ("add_sql", {"source": "fraud", "name": "merchant_rates", "sql": SQL}),
        ("add_chart", {"data": "merchant_rates", "name": "merchant_rates_chart", "spec": SPEC}),
    ])

    def respond(messages, info):
        step = next(calls, None)
        if step is None:
            return ModelResponse([TextPart("Acme has the highest fraud rate.")])
        return ModelResponse([ToolCallPart(*step, tool_call_id=step[0])])

    import lumen.agent

    from lumen.agent.headless import streamable

    explore = lumen.agent.create_explore_agent(streamable(FunctionModel(respond)))
    chat = store.create_asset("alice", QUESTION, kind=CHAT_KIND)
    app = _app(store, monkeypatch, explore)
    app._load_dashboard_sync(chat.asset_id)
    runner = app._agent_session.explore_runner
    await runner.run(QUESTION)
    stored = store._load_any(chat.asset_id)
    assert sorted(item.instance_id for item in stored.items) == ["fraud", "merchant_rates", "merchant_rates_chart"]

    _, feed = _open(AssetStore(store._db_path), monkeypatch, chat.asset_id)

    assert _shows_chart(feed, runner.run_id, "merchant_rates_chart")
