"""Unit and fake-model scenario tests for offering FlowDash's row map from the Lumen agent."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pydantic_ai")

from panel_flowdash.agent import OperationError
from panel_flowdash.agent.assistant import Offer
from panel_flowdash.home import DataChip, set_chat_scope
from pydantic_ai import ModelRetry
from pydantic_ai.messages import (
    ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart,
)
from pydantic_ai.models.function import FunctionModel

from lumen.agent import (
    AgentSession, _graph, assistant, authoring, create_agent,
    create_explore_agent,
)
from lumen.agent.authoring import (
    EMBED_ID, CheckedConfig, _sensible_columns, add_row_map, add_sql,
    has_row_map, update_chart,
)
from lumen.agent.data import WITHHELD, list_tables
from lumen.agent.edits import dashboard_state
from lumen.agent.headless import streamable
from lumen.agent.labels import TOOL_LABELS
from lumen.agent.scenarios import (
    Scenario, Turn, run_scenario, scenario_agent, turn_state,
)
from lumen.agent.scenarios.checks import Check, has_view, no_hidden_leftovers
from lumen.agent.scenarios.fixtures import fixture_source
from lumen.data.sharing import sharing
from lumen.flowdash import (
    DECKGL_ID, FILTER_ID, METRIC_ID, TABLE_ID, bound_sources,
)
from lumen.flowdash.app import build_routes
from lumen.flowdash.catalog import CATALOG_KEY, Catalog
from lumen.flowdash.home import chip_id
from lumen.flowdash.metrics import (
    METRICS_KEY, Dimension, Measure, Metric,
)
from lumen.sources.duckdb import DuckDBSource
from lumen.tests.agent._helpers import reachable, with_loads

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
    assert "add_row_map" in reachable(info)
    assert assistant.ROW_MAP_DESCRIPTION in info.instructions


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

    monkeypatch.setattr(fd_proj, "_text_model", StubModel)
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

        # Under share="none", column labels and config are withheld cleanly without character-by-character explosion.
        monkeypatch.setattr(sharing, "share", "none")
        result_none = await add_row_map(ctx, "people_rows", "people_map_none", columns=["age", "score"], method="pca")
        assert "Placed row map 'people_map_none'" in result_none
        assert "age" not in result_none
        assert "score" not in result_none

        with pytest.raises(ModelRetry) as exc_unknown:
            await add_row_map(ctx, "people_rows", "people_map_bad", columns=["missing_col"], method="pca")
        assert "Available columns" not in str(exc_unknown.value)

        await add_sql(ctx, "data", "dup_rows", "SELECT 1 AS k, age FROM people")
        with pytest.raises(ModelRetry, match="Could not build the row map with these settings"):
            await add_row_map(
                ctx, "dup_rows", "people_map_bad2", columns=["age"], row_key="k", method="pca",
            )

        listed = await list_tables(ctx)
        assert f"people_map_none_projection (projection of people_rows; config {WITHHELD})" in listed
        state = dashboard_state(session.ops)
        assert state is not None
        assert "<, w, i" not in state
        assert f"people_map_none_projection (projection: {WITHHELD}; reads people_rows)" in state
        assert "age" not in state.split("people_map_none_projection")[1].splitlines()[0]
    finally:
        session.close()
        src.close()


async def test_checked_config_guards_embed_and_downstream_deckgl():
    src = DuckDBSource(uri=":memory:", tables={
        "orders": "SELECT 1 AS id, 10.0 AS amount, 'east' AS region UNION ALL SELECT 2, 20.0, 'west'",
        "salaries": "SELECT 1 AS id, 100000 AS salary, 'eng' AS dept UNION ALL SELECT 2, 120000, 'sales'",
    })
    session = AgentSession(src, "test")
    cap = CheckedConfig()

    async def invoke(tool_name: str, args: dict):
        called = []

        async def handler(a):
            called.append(a)
            return "ok"

        res = await cap.wrap_tool_execute(
            SimpleNamespace(deps=session.deps),
            call=None,
            tool_def=SimpleNamespace(name=tool_name),
            args=args,
            handler=handler,
        )
        return res, called

    try:
        ctx = SimpleNamespace(deps=session.deps)
        await add_sql(ctx, "data", "pay", "SELECT * FROM salaries")
        await add_row_map(ctx, "pay", "pay_map", columns=["salary"], category="dept", method="pca")

        # Valid set_config on EmbedAndProject and on downstream Views/DeckGL pass.
        _, called = await invoke("set_config", {"name": "pay_map_projection", "config": {"columns": ["salary"], "sample_size": 500}})
        assert len(called) == 1
        _, called = await invoke("set_config", {
            "name": "pay_map",
            "config": {"spec": {"layers": [{"@@type": "DatashaderLayer", "coordinates": "cartesian", "getPosition": "@@=[x, y]", "category": "dept"}]}},
        })
        assert len(called) == 1

        # Validation on EmbedAndProject: sample_size bounds, method, types, unknown columns.
        for bad_size in (0, 50_001, True, "100", None):
            with pytest.raises(ModelRetry, match="sample_size must be an integer"):
                await invoke("set_config", {"name": "pay_map_projection", "config": {"sample_size": bad_size}})
        with pytest.raises(ModelRetry, match="method must be one of"):
            await invoke("set_config", {"name": "pay_map_projection", "config": {"method": "tsne"}})
        with pytest.raises(ModelRetry, match="columns must be a list"):
            await invoke("set_config", {"name": "pay_map_projection", "config": {"columns": "salary"}})
        with pytest.raises(ModelRetry, match="Unknown column"):
            await invoke("set_config", {"name": "pay_map_projection", "config": {"columns": ["nope"]}})
        with pytest.raises(ModelRetry, match="Unknown column"):
            await invoke("set_config", {"name": "pay_map_projection", "config": {"text_columns": ["nope"]}})
        with pytest.raises(ModelRetry, match="Unknown column"):
            await invoke("set_config", {"name": "pay_map_projection", "config": {"row_key": "nope"}})

        # Validation on downstream Views/DeckGL rejects unknown projected columns.
        with pytest.raises(ModelRetry, match="nope"):
            await invoke("set_config", {
                "name": "pay_map",
                "config": {"spec": {"layers": [{"@@type": "DatashaderLayer", "coordinates": "cartesian", "getPosition": "@@=[x, y]", "category": "nope"}]}},
            })

        # Turning off salaries blocks set_config on both EmbedAndProject and its DeckGL view, and connect into EmbedAndProject.
        session.editor.context[CATALOG_KEY] = Catalog({"data": frozenset({"salaries"})})
        with pytest.raises(ModelRetry, match="turned off"):
            await invoke("set_config", {"name": "pay_map_projection", "config": {"columns": ["salary"], "row_key": "dept"}})
        with pytest.raises(ModelRetry, match="turned off"):
            await invoke("set_config", {
                "name": "pay_map",
                "config": {"spec": {"layers": [{"@@type": "DatashaderLayer", "coordinates": "cartesian", "getPosition": "@@=[x, y]"}]}},
            })
        with pytest.raises(ModelRetry, match="turned off"):
            await invoke("connect", {"source": "pay.result", "target": "pay_map_projection.data"})

        # Out-of-scope table also blocks set_config on EmbedAndProject.
        session.editor.context[CATALOG_KEY] = Catalog({})
        set_chat_scope(session.editor.dashboard, [DataChip(id=chip_id("data", "orders"), label="orders")])
        with pytest.raises(ModelRetry, match="outside this chat"):
            await invoke("set_config", {"name": "pay_map_projection", "config": {"sample_size": 100}})
    finally:
        session.close()
        src.close()


async def test_checked_config_embed_respects_withheld_labels(penguin_session, monkeypatch):
    ctx = SimpleNamespace(deps=penguin_session.deps)
    await add_sql(ctx, "data", "penguin_rows", "SELECT * FROM penguins")
    await add_row_map(ctx, "penguin_rows", "penguin_map", columns=["bill_length_mm"], method="pca")
    monkeypatch.setattr(sharing, "share", "none")

    cap = CheckedConfig()
    with pytest.raises(ModelRetry) as exc:
        await cap.wrap_tool_execute(
            SimpleNamespace(deps=penguin_session.deps),
            call=None,
            tool_def=SimpleNamespace(name="set_config"),
            args={"name": "penguin_map_projection", "config": {"columns": ["does_not_exist"]}},
            handler=lambda a: None,
        )
    assert "does_not_exist" in str(exc.value)
    assert "Available columns" not in str(exc.value)


async def test_add_row_map_handles_empty_optional_strings_unhashable_and_wide_fallback():
    # 1. Empty string category="" / row_key="" treated as omitted; DuckDB LIST/STRUCT columns skipped.
    src = DuckDBSource(uri=":memory:", tables={
        "nested": (
            "SELECT 1 AS a, 2.0 AS b, [1, 2] AS tags, {'k': 1} AS meta "
            "UNION ALL SELECT 2, 4.0, [3, 4], {'k': 2} "
            "UNION ALL SELECT 3, 6.0, [5, 6], {'k': 3}"
        ),
        "only_nested": (
            "SELECT [1, 2] AS tags, {'k': 1} AS meta "
            "UNION ALL SELECT [3, 4], {'k': 2}"
        ),
    })
    session = AgentSession(src, "test")
    try:
        ctx = SimpleNamespace(deps=session.deps)
        await add_sql(ctx, "data", "nested_rows", "SELECT * FROM nested")
        res = await add_row_map(ctx, "nested_rows", "nested_map", category="", row_key="", method="pca")
        assert "Placed row map 'nested_map'" in res
        assert _graph.config_of(session.ops, "nested_map_projection")["columns"] == ["a", "b"]
        assert "category" not in _graph.config_of(session.ops, "nested_map")["spec"]["layers"][0]

        with pytest.raises(ModelRetry, match="unhashable"):
            await add_row_map(ctx, "nested_rows", "bad_cat_map", columns=["a", "b"], category="tags", method="pca")

        await add_sql(ctx, "data", "only_nested_rows", "SELECT * FROM only_nested")
        with pytest.raises(ModelRetry, match="no suitable feature columns"):
            await add_row_map(ctx, "only_nested_rows", "empty_map", method="pca")
    finally:
        session.close()
        src.close()

    # 2. >20 high-cardinality fallback string columns (no numeric or low-card categoricals) still selects 20.
    wide = pd.DataFrame({f"text_{c:02d}": [f"v{c}_{r}" for r in range(40)] for c in range(25)})
    chosen = _sensible_columns(wide)
    assert len(chosen) == 20
    assert chosen == [f"text_{c:02d}" for c in range(20)]


async def test_add_row_map_rollback_on_failed_in_place_updates(monkeypatch):
    src = DuckDBSource(uri=":memory:", tables={
        "t1": "SELECT 1 AS id, 1.0 AS a, 2.0 AS b UNION ALL SELECT 2, 3.0, 4.0 UNION ALL SELECT 3, 5.0, 6.0",
        "t2": "SELECT 1 AS dup, 10.0 AS c, 20.0 AS d UNION ALL SELECT 1, 30.0, 40.0 UNION ALL SELECT 2, 50.0, 60.0",
    })
    session = AgentSession(src, "test")
    try:
        ctx = SimpleNamespace(deps=session.deps)
        ops = session.ops
        await add_sql(ctx, "data", "rows1", "SELECT * FROM t1")
        await add_sql(ctx, "data", "rows2", "SELECT * FROM t2")
        await add_row_map(ctx, "rows1", "rmap", columns=["a", "b"], row_key="id", sample_size=500, method="pca")

        # 1. set_config on existing_proj fails after rewiring -> wiring restored to rows1.result.
        real_set_config = ops.set_config

        def fail_proj_config(name, config, *args, **kwargs):
            if name == "rmap_projection" and config.get("columns") == ["c", "d"]:
                raise OperationError("boom proj config")
            return real_set_config(name, config, *args, **kwargs)

        monkeypatch.setattr(ops, "set_config", fail_proj_config)
        with pytest.raises(ModelRetry, match="boom proj config"):
            await add_row_map(ctx, "rows2", "rmap", columns=["c", "d"], method="pca")
        assert _graph.feeding(ops, "rmap_projection.data") == "rows1.result"
        assert _graph.config_of(ops, "rmap_projection")["columns"] == ["a", "b"]
        assert _graph.config_of(ops, "rmap_projection")["sample_size"] == 500
        monkeypatch.setattr(ops, "set_config", real_set_config)

        # 2. Projection fails after rewire + set_config (non-unique row_key on rows2 with disjoint columns)
        # -> wiring restored BEFORE config, original columns and sample_size=500 intact.
        with pytest.raises(ModelRetry, match="unique"):
            await add_row_map(ctx, "rows2", "rmap", columns=["c", "d"], row_key="dup", sample_size=250, method="pca")
        assert _graph.feeding(ops, "rmap_projection.data") == "rows1.result"
        assert _graph.config_of(ops, "rmap_projection")["columns"] == ["a", "b"]
        assert _graph.config_of(ops, "rmap_projection")["row_key"] == "id"
        assert _graph.config_of(ops, "rmap_projection")["sample_size"] == 500

        # 3. Updating in place with sample_size=None resets prior custom sample_size back to default 10,000.
        await add_row_map(ctx, "rows1", "rmap", columns=["a", "b"], row_key="id", method="pca")
        assert _graph.config_of(ops, "rmap_projection")["sample_size"] == 10_000

        # 4. When a second map shares rmap_projection, updating rmap creates a new projection node;
        # if set_config(rmap) fails, the new projection is removed and rmap.data stays wired to rmap_projection.
        ops.add_node(DECKGL_ID, {"spec": _graph.config_of(ops, "rmap")["spec"]}, name="rmap_peer")
        ops.connect("rmap_projection.projected", "rmap_peer.data")
        before_nodes = set(_graph.nodes(ops))

        def fail_map_config(name, config, *args, **kwargs):
            if name == "rmap" and "spec" in config:
                raise OperationError("boom map config")
            return real_set_config(name, config, *args, **kwargs)

        monkeypatch.setattr(ops, "set_config", fail_map_config)
        with pytest.raises(ModelRetry, match="boom map config"):
            await add_row_map(ctx, "rows2", "rmap", columns=["c", "d"], method="pca")
        monkeypatch.setattr(ops, "set_config", real_set_config)
        assert set(_graph.nodes(ops)) == before_nodes
        assert _graph.feeding(ops, "rmap.data") == "rmap_projection.projected"
    finally:
        session.close()
        src.close()


async def test_add_row_map_rollback_removes_orphan_copy_in_explore(monkeypatch):
    import panel_agents

    from panel_flowdash import agent_edits
    from panel_flowdash.agent import ExplorationOps, FlowDashDeps

    src = DuckDBSource.from_df({
        "t": pd.DataFrame({"id": [1, 2, 3], "dup": [1, 1, 2], "a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]}),
    })
    session = AgentSession(src, "test")
    await add_sql(SimpleNamespace(deps=session.deps), "data", "rows", "SELECT * FROM t")
    expl_ops = ExplorationOps(session.ops)
    ctx = SimpleNamespace(deps=FlowDashDeps(expl_ops))
    run = {"id": "run-1"}
    monkeypatch.setattr(panel_agents, "current_run_id", lambda: run["id"])
    try:
        with agent_edits("run-1", "initial"):
            await add_row_map(ctx, "rows", "rmap", columns=["a", "b"], row_key="id", method="pca")
        nodes_after_run1 = set(_graph.nodes(expl_ops))

        # New run freezes run-1 nodes; failed in-place update must remove any copy created
        # and allow a subsequent valid retry in the same run.
        run["id"] = "run-2"
        with agent_edits("run-2", "broken follow-up"):
            with pytest.raises(ModelRetry, match="unique"):
                await add_row_map(ctx, "rows", "rmap", columns=["a", "b"], row_key="dup", method="pca")
            assert set(_graph.nodes(expl_ops)) == nodes_after_run1
            assert _graph.config_of(expl_ops, "rmap_projection")["row_key"] == "id"
            retried = await add_row_map(ctx, "rows", "rmap", columns=["a"], row_key="id", method="pca")
            assert retried.startswith("Changed row map 'rmap_2'")
    finally:
        expl_ops.dispose()
        session.close()
        src.close()


async def test_add_row_map_skips_fetch_when_columns_explicit_and_no_category(penguin_session, monkeypatch):
    ctx = SimpleNamespace(deps=penguin_session.deps)
    await add_sql(ctx, "data", "penguin_rows", "SELECT * FROM penguins")

    def boom(*args, **kwargs):
        raise AssertionError("fetch should not be called when columns are given and category is omitted")

    monkeypatch.setattr(authoring, "fetch", boom)
    res = await add_row_map(
        ctx, "penguin_rows", "fast_map",
        columns=["bill_length_mm", "bill_depth_mm"],
        method="pca",
    )
    assert "Placed row map 'fast_map'" in res


async def test_add_row_map_missing_umap_hint(penguin_session, monkeypatch):
    import panel_flowdash.projection as fd_proj

    def no_umap(*args, **kwargs):
        raise ImportError("UMAP projection requires panel-flowdash[umap].")

    monkeypatch.setattr(fd_proj, "_project", no_umap)
    ctx = SimpleNamespace(deps=penguin_session.deps)
    await add_sql(ctx, "data", "penguin_rows", "SELECT * FROM penguins")

    with pytest.raises(ModelRetry, match="Retry with method='pca' or method='auto'"):
        await add_row_map(
            ctx, "penguin_rows", "umap_map",
            columns=["bill_length_mm", "bill_depth_mm"],
            method="umap",
        )
    assert "umap_map" not in _graph.nodes(penguin_session.ops)
    assert "umap_map_projection" not in _graph.nodes(penguin_session.ops)


async def test_add_row_map_accepts_table_filter_and_metric_inputs(penguin_session):
    ctx = SimpleNamespace(deps=penguin_session.deps)
    ops = penguin_session.ops

    # 1. Lumen/table input
    ops.add_node(TABLE_ID, {"ref": "data", "table": "penguins"}, name="peng_table")
    await _graph.settled(ops, "peng_table")
    res_tbl = await add_row_map(
        ctx, "peng_table", "table_map",
        columns=["bill_length_mm", "bill_depth_mm"], category="species", method="pca",
    )
    assert "Placed row map 'table_map'" in res_tbl
    assert _graph.feeding(ops, "table_map_projection.data") == "peng_table.pipeline"

    # 2. Lumen/filter input
    ops.add_node(FILTER_ID, {"field": "species"}, name="peng_filter")
    ops.connect("peng_table.pipeline", "peng_filter.pipeline")
    await _graph.settled(ops, "peng_filter")
    res_flt = await add_row_map(
        ctx, "peng_filter", "filter_map",
        columns=["bill_length_mm", "bill_depth_mm"], method="pca",
    )
    assert "Placed row map 'filter_map'" in res_flt
    assert _graph.feeding(ops, "filter_map_projection.data") == "peng_filter.filtered"

    # 3. Lumen/metric input
    ops.editor.context[METRICS_KEY] = {
        "penguin_stats": Metric(
            name="penguin_stats",
            source="data",
            table="penguins",
            measures={"avg_mass": Measure("avg_mass", "AVG(body_mass_g)"), "avg_bill": Measure("avg_bill", "AVG(bill_length_mm)")},
            dimensions={
                "species": Dimension("species", "species", column="species"),
                "island": Dimension("island", "island", column="island"),
            },
        ),
    }
    ops.add_node(
        METRIC_ID,
        {"metric": "penguin_stats", "measures": ["avg_mass", "avg_bill"], "dimensions": ["species", "island"]},
        name="peng_metric",
    )
    await _graph.settled(ops, "peng_metric")
    res_met = await add_row_map(
        ctx, "peng_metric", "metric_map",
        columns=["avg_mass", "avg_bill"], category="species", method="pca",
    )
    assert "Placed row map 'metric_map'" in res_met
    assert _graph.feeding(ops, "metric_map_projection.data") == "peng_metric.result"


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
    model, requests = _scripted(*with_loads(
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
    ))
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
    # Verify the model could load add_row_map and then saw it and its instructions.
    first, loaded = requests[0][1], requests[3]
    assert "add_row_map" in reachable(first)
    assert "add_row_map" in {t.name for t in loaded[1].function_tools}
    assert assistant.ROW_MAP_INSTRUCTIONS.strip()[:80] in str(loaded[0])


async def test_scenario_outliers_of_turbines_with_auto_columns_and_row_key():
    expected_cols = ["t_state", "p_year", "p_tnum", "p_cap", "t_manu", "t_cap", "t_hh", "xlong", "ylat"]
    model, _ = _scripted(*with_loads(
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
    ))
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

    model, requests = _scripted(*with_loads(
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
    ))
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
