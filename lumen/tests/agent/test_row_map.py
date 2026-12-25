"""Unit and fake-model scenario tests for offering FlowDash's row map from the Lumen agent."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pydantic_ai")

from panel_flowdash.agent import FlowDashDeps
from panel_flowdash.agent.assistant import Offer
from panel_flowdash.home import DataChip, set_chat_scope
from pydantic_ai import ModelRetry
from pydantic_ai.messages import (
    ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart,
)
from pydantic_ai.models.function import FunctionModel

from lumen.agent import (
    AgentSession, _graph, assistant, create_agent, create_explore_agent,
)
from lumen.agent.authoring import (
    EMBED_ID, _sensible_columns, add_row_map, add_sql, has_row_map,
    update_chart,
)
from lumen.agent.data import list_tables
from lumen.agent.edits import dashboard_state
from lumen.agent.headless import streamable
from lumen.agent.labels import TOOL_LABELS
from lumen.agent.scenarios import (
    Scenario, Turn, run_scenario, scenario_agent, turn_state,
)
from lumen.agent.scenarios.checks import Check, has_view, no_hidden_leftovers
from lumen.agent.scenarios.fixtures import fixture_source
from lumen.data.sharing import sharing
from lumen.flowdash import DECKGL_ID, bound_sources
from lumen.flowdash.app import build_routes
from lumen.flowdash.catalog import CATALOG_KEY, Catalog
from lumen.flowdash.home import chip_id
from lumen.sources.duckdb import DuckDBSource

pytestmark = pytest.mark.filterwarnings("ignore:reference already known")


def _penguins_source() -> DuckDBSource:
    rng = np.random.default_rng(7)
    rows = []
    specs = [
        ("Adelie", "Torgersen", 39.0, 18.5, 190.0, 3700.0),
        ("Gentoo", "Biscoe", 47.5, 15.0, 217.0, 5050.0),
        ("Chinstrap", "Dream", 48.8, 18.4, 195.0, 3730.0),
    ]
    row_id = 1
    for species, island, bl, bd, fl, bm in specs:
        for i in range(15):
            rows.append({
                "penguin_id": row_id,
                "species": species,
                "island": island,
                "bill_length_mm": round(float(bl + rng.normal(0, 1.2)), 2),
                "bill_depth_mm": round(float(bd + rng.normal(0, 0.7)), 2),
                "flipper_length_mm": round(float(fl + rng.normal(0, 4.0)), 1),
                "body_mass_g": round(float(bm + rng.normal(0, 180.0)), 1),
                "observed_at": pd.Timestamp("2025-01-01") + pd.Timedelta(days=row_id),
                "survey": "PAL",
                "note": f"individual observation record #{row_id:03d} ({species.lower()} {i})",
            })
            row_id += 1
    df = pd.DataFrame(rows)
    return DuckDBSource.from_df({"penguins": df})


@pytest.fixture
def penguin_session():
    src = _penguins_source()
    session = AgentSession(src, "test")
    yield session
    session.close()
    src.close()


def _scripted(*steps):
    requests = []

    def respond(messages, info):
        requests.append((messages[-1], info))
        step = steps[len(requests) - 1]
        if isinstance(step, str):
            return ModelResponse(parts=[TextPart(step)])
        tool, args = step
        return ModelResponse(parts=[ToolCallPart(tool, args, tool_call_id=f"call-{len(requests)}")])

    return streamable(FunctionModel(respond, model_name="scripted")), requests


# -- feature detection ------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["data", "layout", "all", "explore"])
async def test_row_map_offered_when_embed_and_project_is_available(penguin_session, kind):
    assert has_row_map(penguin_session.ops)
    seen = []
    model = FunctionModel(lambda messages, info: seen.append(info) or ModelResponse(parts=[TextPart("ok")]))
    if kind == "explore":
        agent = create_explore_agent(model)
    else:
        agent = create_agent(model, dashboard_tools=None if kind == "all" else kind)
    await agent.run("What can you do?", deps=penguin_session.deps)
    [info] = seen
    tools = {t.name for t in info.function_tools}
    assert "add_row_map" in tools
    assert assistant.ROW_MAP_INSTRUCTIONS.strip() in info.instructions


@pytest.mark.parametrize("kind", ["data", "layout", "explore"])
async def test_row_map_hidden_when_embed_and_project_is_absent(penguin_session, monkeypatch, kind):
    real_specs = penguin_session.editor.component_specs
    without_embed = {cid: spec for cid, spec in real_specs.items() if cid != EMBED_ID}
    monkeypatch.setattr(type(penguin_session.editor), "component_specs", property(lambda self: without_embed))
    assert not has_row_map(penguin_session.ops)

    seen = []
    model = FunctionModel(lambda messages, info: seen.append(info) or ModelResponse(parts=[TextPart("ok")]))
    agent = create_explore_agent(model) if kind == "explore" else create_agent(model, dashboard_tools=kind)
    await agent.run("Show clusters", deps=penguin_session.deps)
    [info] = seen
    tools = {t.name for t in info.function_tools}
    assert "add_row_map" not in tools
    assert "add_row_map" not in info.instructions

    ctx = SimpleNamespace(deps=penguin_session.deps)
    result = await add_row_map(ctx, "rows", "rows_map")
    assert result.startswith("Not available:")


async def test_row_map_hidden_when_component_is_not_offered(penguin_session, monkeypatch):
    real_offered = penguin_session.editor._component_offered
    monkeypatch.setattr(
        penguin_session.editor, "_component_offered",
        lambda cid: False if cid == EMBED_ID else real_offered(cid),
    )
    assert not has_row_map(penguin_session.ops)

    seen = []
    model = FunctionModel(lambda messages, info: seen.append(info) or ModelResponse(parts=[TextPart("ok")]))
    agent = create_agent(model, dashboard_tools="layout")
    await agent.run("Show outliers", deps=penguin_session.deps)
    [info] = seen
    assert "add_row_map" not in {t.name for t in info.function_tools}
    assert "add_row_map" not in info.instructions


def test_offered_instructions_tolerates_offer_without_components():
    old_offer = SimpleNamespace(tools=frozenset({"set_config"}), has=lambda *names: set(names) <= {"set_config"})
    rendered = assistant.offered_instructions("base", old_offer)
    assert "add_row_map" not in rendered

    without_embed = Offer(frozenset({"set_config"}), components=frozenset({DECKGL_ID}))
    assert "add_row_map" not in assistant.offered_instructions("base", without_embed)

    with_embed = Offer(frozenset({"set_config"}), components=frozenset({DECKGL_ID, EMBED_ID}))
    assert assistant.ROW_MAP_INSTRUCTIONS in assistant.offered_instructions("base", with_embed)


# -- unit tests for add_row_map and sensible column selection ---------------------------------------


def test_sensible_columns_skips_ids_constants_datetimes_high_card_text_and_category():
    src = _penguins_source()
    try:
        df = src.get("penguins")
    finally:
        src.close()
    chosen = _sensible_columns(df, row_key=None, category="species")
    assert chosen == ["island", "bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
    assert "penguin_id" not in chosen
    assert "observed_at" not in chosen
    assert "survey" not in chosen
    assert "note" not in chosen
    assert "species" not in chosen


async def test_add_row_map_places_projection_and_datashaded_view(penguin_session):
    ctx = SimpleNamespace(deps=penguin_session.deps)
    await add_sql(ctx, "data", "penguin_rows", "SELECT * FROM penguins")

    result = await add_row_map(
        ctx, "penguin_rows", "penguin_map",
        columns=["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"],
        category="species",
        row_key="penguin_id",
        method="pca",
    )

    assert "Placed row map 'penguin_map'" in result
    assert "penguin_map_projection" in result
    assert "bill_length_mm, bill_depth_mm, flipper_length_mm, body_mass_g" in result
    assert "coloured by species" in result
    assert "row key penguin_id" in result
    assert "Exploratory (PCA)" in result
    assert "exploratory" in result.lower()

    ops = penguin_session.ops
    assert _graph.component_of(ops, "penguin_map_projection") == EMBED_ID
    assert _graph.component_of(ops, "penguin_map") == DECKGL_ID
    assert _graph.feeding(ops, "penguin_map_projection.data") == "penguin_rows.result"
    assert _graph.feeding(ops, "penguin_map.data") == "penguin_map_projection.projected"
    assert _graph.config_of(ops, "penguin_map")["spec"] == {
        "layers": [{
            "@@type": "DatashaderLayer",
            "coordinates": "cartesian",
            "getPosition": "@@=[x, y]",
            "category": "species",
        }],
    }
    assert "penguin_map_projection" in ops.hidden_tiles()
    assert "penguin_map" not in ops.hidden_tiles()

    listed = await list_tables(ctx)
    assert "penguin_map_projection (projection of penguin_rows;" in listed
    state = dashboard_state(ops)
    assert "penguin_map_projection (projection:" in state
    assert "penguin_map (map: layers DatashaderLayer; reads penguin_map_projection)" in state
    assert TOOL_LABELS["add_row_map"]({"data": "penguin_rows", "name": "penguin_map"}) == "Map rows of penguin_rows"


async def test_add_row_map_chooses_sensible_columns_automatically(penguin_session):
    ctx = SimpleNamespace(deps=penguin_session.deps)
    await add_sql(ctx, "data", "penguin_rows", "SELECT * FROM penguins")

    result = await add_row_map(ctx, "penguin_rows", "penguin_map", category="species", method="pca")

    proj_cfg = _graph.config_of(penguin_session.ops, "penguin_map_projection")
    assert proj_cfg["columns"] == ["island", "bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
    assert "penguin_id" not in proj_cfg["columns"]
    assert "observed_at" not in proj_cfg["columns"]
    assert "survey" not in proj_cfg["columns"]
    assert "note" not in proj_cfg["columns"]
    assert "island, bill_length_mm, bill_depth_mm, flipper_length_mm, body_mass_g" in result
    assert "Exploratory (PCA)" in result


async def test_add_row_map_handles_existing_x_y_columns():
    df = pd.DataFrame({
        "id": [1, 2, 3, 4, 5],
        "x": [1.0, 2.0, 3.0, 4.0, 5.0],
        "y": [5.0, 4.0, 3.0, 2.0, 1.0],
        "grp": ["a", "a", "b", "b", "b"],
    })
    src = DuckDBSource.from_df({"coords": df})
    session = AgentSession(src, "test")
    try:
        ctx = SimpleNamespace(deps=session.deps)
        await add_sql(ctx, "data", "coord_rows", "SELECT * FROM coords")
        await add_row_map(ctx, "coord_rows", "coord_map", columns=["x", "y"], category="grp", row_key="id", method="pca")
        spec = _graph.config_of(session.ops, "coord_map")["spec"]
        assert spec["layers"][0]["getPosition"] == "@@=[_x, _y]"
    finally:
        session.close()
        src.close()


async def test_add_row_map_updates_existing_row_map_in_place(penguin_session):
    ctx = SimpleNamespace(deps=penguin_session.deps)
    await add_sql(ctx, "data", "penguin_rows", "SELECT * FROM penguins")
    await add_row_map(ctx, "penguin_rows", "penguin_map", columns=["bill_length_mm", "bill_depth_mm"], method="pca")

    updated = await add_row_map(
        ctx, "penguin_rows", "penguin_map",
        columns=["bill_length_mm", "bill_depth_mm", "body_mass_g"],
        category="island",
        method="pca",
    )

    assert updated.startswith("Changed row map 'penguin_map'")
    proj_nodes = [n for n in _graph.nodes(penguin_session.ops) if _graph.component_of(penguin_session.ops, n) == EMBED_ID]
    assert proj_nodes == ["penguin_map_projection"]
    assert _graph.config_of(penguin_session.ops, "penguin_map_projection")["columns"] == [
        "bill_length_mm", "bill_depth_mm", "body_mass_g",
    ]
    assert _graph.config_of(penguin_session.ops, "penguin_map")["spec"]["layers"][0]["category"] == "island"


async def test_add_row_map_text_columns_only_keeps_columns_scoped(penguin_session, monkeypatch):
    import panel_flowdash.projection as fd_proj

    class StubModel:
        def encode(self, texts):
            return np.asarray([[len(t), sum(ord(c) for c in t) % 17] for t in texts], dtype=np.float32)

    monkeypatch.setattr(fd_proj, "_text_model", lambda: StubModel())
    ctx = SimpleNamespace(deps=penguin_session.deps)
    await add_sql(ctx, "data", "penguin_rows", "SELECT * FROM penguins")

    result = await add_row_map(ctx, "penguin_rows", "notes_map", text_columns=["note"], method="pca")

    assert "text embeddings on note" in result
    cfg = _graph.config_of(penguin_session.ops, "notes_map_projection")
    assert cfg["columns"] == ["note"]
    assert cfg["text_columns"] == ["note"]


async def test_add_row_map_validation_and_rollback(penguin_session):
    ctx = SimpleNamespace(deps=penguin_session.deps)
    with pytest.raises(ModelRetry, match="Place a SQL node on it with add_sql first"):
        await add_row_map(ctx, "penguins", "penguin_map")

    await add_sql(ctx, "data", "penguin_rows", "SELECT * FROM penguins")

    with pytest.raises(ModelRetry, match="Unknown column"):
        await add_row_map(ctx, "penguin_rows", "penguin_map", columns=["nonexistent"])

    with pytest.raises(ModelRetry, match="1 to 12 distinct categories"):
        await add_row_map(ctx, "penguin_rows", "penguin_map", category="note", method="pca")

    with pytest.raises(ModelRetry, match="sample_size must be an integer"):
        await add_row_map(ctx, "penguin_rows", "penguin_map", sample_size=0)

    with pytest.raises(ModelRetry, match="unique"):
        await add_row_map(ctx, "penguin_rows", "penguin_map", row_key="species", method="pca")

    # Every failed call rolled back cleanly.
    assert set(_graph.nodes(penguin_session.ops)) == {"data", "penguin_rows"}


async def test_update_chart_validates_row_map_against_projected_columns(penguin_session):
    ctx = SimpleNamespace(deps=penguin_session.deps)
    await add_sql(ctx, "data", "penguin_rows", "SELECT * FROM penguins")
    await add_row_map(ctx, "penguin_rows", "penguin_map", columns=["bill_length_mm", "bill_depth_mm"], method="pca")

    changed = update_chart(ctx, "penguin_map", changes={
        "layers": [{
            "@@type": "DatashaderLayer",
            "coordinates": "cartesian",
            "getPosition": "@@=[x, y]",
            "category": "species",
        }],
    })
    assert "Changed map 'penguin_map'" in changed
    assert _graph.config_of(penguin_session.ops, "penguin_map")["spec"]["layers"][0]["category"] == "species"

    with pytest.raises(ModelRetry, match="no_such_col"):
        update_chart(ctx, "penguin_map", changes={
            "layers": [{
                "@@type": "DatashaderLayer",
                "coordinates": "cartesian",
                "getPosition": "@@=[x, y]",
                "category": "no_such_col",
            }],
        })


# -- access control & data sharing ------------------------------------------------------------------


async def test_add_row_map_refuses_turned_off_and_out_of_scope_tables():
    src = DuckDBSource(uri=":memory:", tables={
        "orders": "SELECT 1 AS id, 10.0 AS amount UNION ALL SELECT 2, 20.0",
        "salaries": "SELECT 1 AS id, 100000 AS salary UNION ALL SELECT 2, 120000",
    })
    session = AgentSession(src, "test")
    try:
        ctx = SimpleNamespace(deps=session.deps)
        await add_sql(ctx, "data", "pay", "SELECT * FROM salaries")
        # Turn salaries off for the assistant after the SQL node was placed.
        session.editor.context[CATALOG_KEY] = Catalog({"data": frozenset({"salaries"})})
        with pytest.raises(ModelRetry, match="turned off"):
            await add_row_map(ctx, "pay", "pay_map", method="pca")
        assert "pay_map" not in _graph.nodes(session.ops)
        assert "pay_map_projection" not in _graph.nodes(session.ops)

        # Restore catalog, then restrict chat scope to orders only.
        session.editor.context[CATALOG_KEY] = Catalog({})
        set_chat_scope(session.editor.dashboard, [DataChip(id=chip_id("data", "orders"), label="orders")])
        with pytest.raises(ModelRetry, match="outside this chat"):
            await add_row_map(ctx, "pay", "pay_map", method="pca")
        assert "pay_map" not in _graph.nodes(session.ops)
    finally:
        session.close()
        src.close()


async def test_add_row_map_skips_masked_pii_columns_and_withholds_labels(monkeypatch):
    src = DuckDBSource.from_df({
        "people": pd.DataFrame({
            "ssn": ["123-45-6789", "234-56-7890", "345-67-8901", "456-78-9012"],
            "age": [25, 35, 45, 55],
            "score": [1.5, 2.5, 3.5, 4.5],
        }),
    })
    session = AgentSession(src, "test")
    try:
        ctx = SimpleNamespace(deps=session.deps)
        monkeypatch.setattr(sharing, "share", "sample")
        monkeypatch.setattr(sharing, "mask_pii", True)
        await add_sql(ctx, "data", "people_rows", "SELECT * FROM people")
        result = await add_row_map(ctx, "people_rows", "people_map", method="pca")
        cfg = _graph.config_of(session.ops, "people_map_projection")
        assert cfg["columns"] == ["age", "score"]
        assert "ssn" not in cfg["columns"]
        assert "123-45-6789" not in result

        # Under schema-only sharing, row maps still place locally without leaking values.
        monkeypatch.setattr(sharing, "share", "schema")
        result_schema = await add_row_map(ctx, "people_rows", "people_map_schema", columns=["age", "score"], method="pca")
        assert "Placed row map 'people_map_schema'" in result_schema
        assert "123-45-6789" not in result_schema
    finally:
        session.close()
        src.close()


# -- scenario tests with a fake model ---------------------------------------------------------------


def _has_row_map_check(expected_columns: list[str], *, category: str | None = None, row_key: str | None = None) -> Check:
    def test(state):
        projs = state.of_kind("projection")
        if not projs:
            return "no Data/EmbedAndProject node placed"
        proj = projs[-1]
        cfg = state.config(proj)
        if cfg.get("columns") != expected_columns:
            return f"expected columns {expected_columns}, got {cfg.get('columns')}"
        if row_key is not None and cfg.get("row_key") != row_key:
            return f"expected row_key {row_key!r}, got {cfg.get('row_key')!r}"
        maps = [m for m in state.of_kind("map") if f"{proj}.projected" in state.upstream(m)]
        if not maps:
            return f"no Views/DeckGL map reading {proj}.projected"
        layer = (state.config(maps[-1]).get("spec") or {}).get("layers", [{}])[0]
        if layer.get("@@type") != "DatashaderLayer" or layer.get("coordinates") != "cartesian":
            return f"expected Cartesian DatashaderLayer, got {layer}"
        if category is not None and layer.get("category") != category:
            return f"expected category {category!r}, got {layer.get('category')!r}"
        if not state.visible(maps[-1]):
            return f"map tile {maps[-1]!r} is hidden"
        if state.visible(proj):
            return f"projection tile {proj!r} should be hidden"
        return None

    return Check("row_map_placed", "places Embed and project wired to a Cartesian DatashaderLayer map", test, "DX55")


def _explains_columns_and_exploratory(columns: list[str]) -> Check:
    def test(state):
        reply = (state.output or "").lower()
        if "exploratory" not in reply:
            return "reply does not state that the map is exploratory"
        missing = [c for c in columns if c.lower() not in reply]
        if missing:
            return f"reply omits projected columns: {', '.join(missing)}"
        return None

    return Check("explains_row_map", "reply names the columns used and states the map is exploratory", test, "DX55")


async def test_scenario_clusters_of_penguins_with_fake_model():
    cols = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
    model, requests = _scripted(
        ("list_tables", {}),
        ("add_sql", {
            "source": "data",
            "name": "penguin_measurements",
            "sql": (
                "SELECT species, island, bill_length_mm, bill_depth_mm, flipper_length_mm, body_mass_g "
                "FROM penguins WHERE bill_length_mm IS NOT NULL AND body_mass_g IS NOT NULL"
            ),
        }),
        ("add_row_map", {
            "data": "penguin_measurements",
            "name": "penguin_clusters",
            "columns": cols,
            "category": "species",
            "method": "pca",
        }),
        (
            "I built an exploratory row map of the penguins table using bill_length_mm, "
            "bill_depth_mm, flipper_length_mm and body_mass_g, coloured by species. "
            "Treat the map as exploratory: distances and cluster sizes are not meaningful."
        ),
    )
    scenario = Scenario(
        name="penguin_clusters",
        theme="charts",
        fixture="penguins",
        turns=[Turn(
            prompt="Show me the structure and clusters of the penguins table.",
            checks=[
                has_view("map"),
                _has_row_map_check(cols, category="species"),
                _explains_columns_and_exploratory(cols),
                no_hidden_leftovers(),
            ],
        )],
    )
    result = await run_scenario(scenario, model)
    assert result.error is None
    assert result.turns[0].verdict == "did", [(c.id, c.passed, c.reason) for c in result.turns[0].checks]
    # Verify the model actually saw add_row_map and its instructions.
    _, first_info = requests[0]
    assert "add_row_map" in {t.name for t in first_info.function_tools}
    assert "add_row_map" in first_info.instructions


async def test_scenario_outliers_of_turbines_with_auto_columns_and_row_key():
    expected_cols = ["t_state", "p_year", "p_tnum", "p_cap", "t_manu", "t_cap", "t_hh", "xlong", "ylat"]
    model, _ = _scripted(
        ("list_tables", {}),
        ("add_sql", {
            "source": "data",
            "name": "turbine_rows",
            "sql": "SELECT * FROM turbines",
        }),
        ("add_row_map", {
            "data": "turbine_rows",
            "name": "turbine_outliers",
            "row_key": "case_id",
            "method": "pca",
        }),
        (
            "I mapped the turbines table to inspect structure and outliers using "
            "t_state, p_year, p_tnum, p_cap, t_manu, t_cap, t_hh, xlong and ylat "
            "(with case_id as the row key). This map is exploratory: distances and "
            "cluster sizes are not meaningful."
        ),
    )
    session = AgentSession(fixture_source("turbines"), model, agent=scenario_agent(model))
    try:
        before = session.graph()
        turn = await session.ask("Find outliers and structure in the turbines table.")
        state = turn_state(session, turn, before)
        assert state.error is None
        for check in (
            _has_row_map_check(expected_cols, row_key="case_id"),
            _explains_columns_and_exploratory(expected_cols),
        ):
            ok, reason = check.run(state)
            assert ok, f"{check.id}: {reason}"
    finally:
        session.close()


async def test_scenario_row_map_in_explore_with_fake_model(tmp_path):
    csv = tmp_path / "penguins.csv"
    src = _penguins_source()
    try:
        src.get("penguins").to_csv(csv, index=False)
    finally:
        src.close()

    app = build_routes([str(csv)], db_path=tmp_path / "dash.db", agent_model=["test"])["/"]()
    app.editor.new_dashboard("Penguins")
    session = app.agent_session
    source_ref = next(iter(bound_sources(session.ops.editor)))
    cols = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]

    model, requests = _scripted(
        ("list_tables", {}),
        ("add_sql", {
            "source": source_ref,
            "name": "penguin_rows",
            "sql": (
                "SELECT penguin_id, species, island, bill_length_mm, bill_depth_mm, "
                "flipper_length_mm, body_mass_g FROM penguins"
            ),
        }),
        ("add_row_map", {
            "data": "penguin_rows",
            "name": "penguin_row_map",
            "columns": cols,
            "category": "species",
            "row_key": "penguin_id",
            "method": "pca",
        }),
        (
            "Here is an exploratory row map of penguins using bill_length_mm, bill_depth_mm, "
            "flipper_length_mm and body_mass_g, coloured by species. Distances and cluster "
            "sizes are exploratory and not meaningful."
        ),
    )
    try:
        agent = session.factory_agent("explore", "test", None)
        with agent.override(model=model):
            await session.explore_runner.run("Show the clusters and outliers of the penguins table")
        run_id = session.explore_runner.run_id
        exploration = session.explorations.exploration()
        assert exploration.leaves(run_id) == ["penguin_row_map"]
        # The open dashboard stays untouched in Explore.
        assert session.ops.nodes() == []
        # Both nodes exist in the exploration, wired properly.
        assert _graph.component_of(session.explorations, "penguin_row_map_projection") == EMBED_ID
        assert _graph.component_of(session.explorations, "penguin_row_map") == DECKGL_ID
        assert _graph.feeding(session.explorations, "penguin_row_map.data") == "penguin_row_map_projection.projected"
        # Tool result mentions the columns and exploratory note.
        tool_returns = [
            str(p.content) for req, _ in requests if isinstance(req, ModelRequest)
            for p in req.parts if isinstance(p, ToolReturnPart) and p.tool_name == "add_row_map"
        ]
        assert len(tool_returns) == 1
        assert "Exploratory (PCA)" in tool_returns[0]
        assert "bill_length_mm" in tool_returns[0]
    finally:
        session.explorations.dispose()
