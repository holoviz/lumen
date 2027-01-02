"""The app assistant's grid views of gridded sources: add_grid, offered with its guidance only where the app has one."""
from types import SimpleNamespace

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pydantic_ai")
pytest.importorskip("xarray")
pytest.importorskip("xarray_sql")

from pydantic_ai import ModelRetry

from lumen.agent import AgentSession, _graph
from lumen.agent.assistant import GRID_INSTRUCTIONS, create_agent
from lumen.agent.authoring import (
    add_chart, add_grid, add_sql, grid_sources, update_chart,
)
from lumen.agent.edits import dashboard_state, kind, spec_summary
from lumen.agent.honesty import graph_changes
from lumen.agent.labels import TOOL_LABELS
from lumen.agent.report import report_context
from lumen.agent.scenarios import parse_graph
from lumen.agent.scenarios.checks import grid_view
from lumen.agent.scenarios.fixtures import fixture_source
from lumen.agent.step_text import STEP_TEXT
from lumen.flowdash import GRID_ID
from lumen.sources.duckdb import DuckDBSource
from lumen.tests.agent._helpers import BAR, BY_REGION, TABLES
from lumen.tests.agent.test_prompt_size import (
    first_difference, prefix, returned, scripted,
)

FIELD = "SELECT time, lat, lon, t2m FROM t2m"
MEAN = "SELECT lat, lon, AVG(t2m) AS t2m FROM t2m GROUP BY lat, lon"
GUIDANCE = GRID_INSTRUCTIONS.splitlines()[0]


@pytest.fixture
def session():
    session = AgentSession(fixture_source("temperature"), scripted("Done.")[0])
    yield session
    session.close()


@pytest.fixture
def ctx(session):
    return SimpleNamespace(deps=session.deps)


def _request(info) -> tuple[str, list]:
    return info.instructions or "", [(t.name, t.description, t.parameters_json_schema) for t in info.function_tools]


# What each request sends

@pytest.mark.parametrize("dashboard_tools", ["data", "layout"])
async def test_an_app_without_a_gridded_source_sends_what_an_agent_without_add_grid_sends(dashboard_tools):
    steps = (("add_sql", {"source": "data", "name": "paid_by_region", "sql": BY_REGION}),
             ("add_chart", {"data": "paid_by_region", "name": "paid_chart", "spec": BAR}), "Done.")
    sent = []
    for omit in ((), ("add_grid",)):
        model, infos, _ = scripted(*steps)
        session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), model,
                               agent=create_agent(model, dashboard_tools=dashboard_tools, omit_tools=omit))
        try:
            turn = await session.ask("Paid totals by region, as a chart")
        finally:
            session.close()
        assert turn.error is None
        sent.append([_request(info) for info in infos])
    assert sent[0] == sent[1]
    assert "add_grid" not in {name for _, tools in sent[0] for name, *_ in tools}
    assert GUIDANCE not in sent[0][0][0]


async def test_a_gridded_app_offers_add_grid_and_its_guidance_in_every_request():
    model, infos, requests = scripted(
        ("add_sql", {"source": "data", "name": "temperature_field", "sql": FIELD}),
        ("add_grid", {"data": "temperature_field", "name": "temperature_grid", "variable": "t2m"}),
        "Done.",
    )
    session = AgentSession(fixture_source("temperature"), model, agent=create_agent(model, dashboard_tools="layout"))
    try:
        turn = await session.ask("Show the temperature field")
        graph = parse_graph(session.graph())
    finally:
        session.close()
    assert turn.error is None
    for info in infos:
        assert "add_grid" in {tool.name for tool in info.function_tools}
        assert GRID_INSTRUCTIONS.format(sources="data").strip() in info.instructions
    assert not first_difference(infos), first_difference(infos)
    assert returned(requests, "call-2").startswith("Placed grid 'temperature_grid'")
    assert graph["nodes"]["temperature_grid"]["component"] == GRID_ID


async def test_the_grid_guidance_and_tool_cost_a_gridded_app_about_700_tokens():
    sizes = {}
    for name, source in (("tabular", DuckDBSource(uri=":memory:", tables=TABLES)),
                         ("gridded", fixture_source("temperature"))):
        model, infos, _ = scripted("Done.")
        session = AgentSession(source, model, agent=create_agent(model, dashboard_tools="layout"))
        try:
            await session.ask("Hi")
        finally:
            session.close()
        sizes[name] = prefix(infos[0])
    # About four characters to a token.
    assert 1_000 < sizes["gridded"] - sizes["tabular"] < 3_000, sizes


def test_the_notebook_agent_never_offers_add_grid():
    from lumen.agent.assistant import create_notebook_agent

    agent = create_notebook_agent(scripted("Done.")[0])
    names = {name for toolset in agent.toolsets for name in getattr(toolset, "tools", {})}
    assert "add_sql" in names and "add_grid" not in names


# add_grid

def test_grid_sources_are_the_gridded_ones(session):
    assert grid_sources(session.deps) == ["data"]


def test_no_grid_sources_where_the_sources_cannot_be_listed(session, monkeypatch):
    def refuse(deps):
        raise PermissionError("Only people who can inspect this dashboard may read its outputs.")

    monkeypatch.setattr("lumen.agent.authoring._sources_by_name", refuse)
    assert grid_sources(session.deps) == []


async def test_add_grid_places_the_view_and_names_the_dimensions_on_no_axis(ctx, session):
    await add_sql(ctx, "data", "temperature_field", FIELD)
    result = await add_grid(ctx, "temperature_field", "temperature_grid", "t2m", cmap="coolwarm")
    assert result == (
        "Placed grid 'temperature_grid' of 't2m' from 'temperature_field' over lon and lat (8 lon x 6 lat). "
        "The grid shows one value at a time of the dimensions on no axis: time (4 values)."
    )
    spec = _graph.config_of(session.ops, "temperature_grid")["spec"]
    assert spec == {"variable": "t2m", "kind": "auto", "cmap": "coolwarm"}
    assert _graph.upstream(session.ops, "temperature_grid") == "temperature_field"


async def test_add_grid_again_changes_the_grid_in_place(ctx, session):
    await add_sql(ctx, "data", "temperature_field", FIELD)
    await add_grid(ctx, "temperature_field", "temperature_grid", "t2m")
    result = await add_grid(ctx, "temperature_field", "temperature_grid", "t2m", x="lon", y="lat",
                            slices={"time": "2024-07-03"}, clim=(10.0, 30.0))
    assert result.startswith("Changed grid 'temperature_grid'")
    assert "time (4 values, showing '2024-07-03')" in result
    assert _graph.nodes(session.ops, GRID_ID) == ["temperature_grid"]
    assert _graph.config_of(session.ops, "temperature_grid")["spec"]["clim"] == [10.0, 30.0]


async def test_a_grid_of_a_mean_over_time_has_no_other_dimension(ctx):
    await add_sql(ctx, "data", "mean_temperature", MEAN)
    result = await add_grid(ctx, "mean_temperature", "mean_grid", "t2m")
    assert result == "Placed grid 'mean_grid' of 't2m' from 'mean_temperature' over lon and lat (8 lon x 6 lat)."


async def test_a_line_over_one_dimension(ctx):
    await add_sql(ctx, "data", "series", "SELECT time, t2m FROM t2m WHERE lat = 42 AND lon = 3")
    result = await add_grid(ctx, "series", "series_line", "t2m", kind="line")
    assert result == "Placed grid 'series_line' of 't2m' from 'series' over time (4 time)."


@pytest.mark.parametrize(("sql", "args", "message"), [
    pytest.param("SELECT time, lon, t2m FROM t2m", {}, (
        "'result' has up to 6 rows for one cell of (time, lon), and a grid holds one value per cell. Its SQL leaves "
        "out lat: select it too, or, only if the user asked for it, aggregate over it with GROUP BY time, lon."
    ), id="dropped-dimension"),
    pytest.param("SELECT time, lat, lon, t2m FROM t2m UNION ALL SELECT time, lat, lon, t2m FROM t2m", {}, (
        "'result' has up to 2 rows for one cell of (time, lat, lon), and a grid holds one value per cell. "
        "Aggregate the rows of a cell with GROUP BY time, lat, lon."
    ), id="repeated-cells"),
    pytest.param("SELECT AVG(t2m) AS t2m FROM t2m", {}, (
        "The result of 'result' keeps none of the grid's dimension columns (time, lat, lon), so it is a table, "
        "not a grid. Select them in its SQL, and GROUP BY them where it aggregates."
    ), id="no-dimensions"),
    pytest.param(MEAN, {"y": "time"}, (
        "y 'time' cannot be an axis of 'result': its SQL leaves the dimension out. Select it too; the result "
        "keeps lat, lon."
    ), id="axis-left-out"),
    pytest.param(FIELD, {"variable": "lat"}, "variable 'lat' is a dimension; pick one of the other columns of 'result'.",
                 id="dimension-as-variable"),
    pytest.param(FIELD, {"variable": "t2m_mean"}, "Grid spec references unknown field(s) 't2m_mean'",
                 id="unknown-variable"),
])
async def test_a_result_that_is_no_grid_is_sent_back_saying_what_to_change(ctx, session, sql, args, message):
    await add_sql(ctx, "data", "result", sql)
    with pytest.raises(ModelRetry) as exc:
        await add_grid(ctx, "result", "grid", **{"variable": "t2m", **args})
    assert str(exc.value).startswith(message), str(exc.value)
    assert "grid" not in _graph.nodes(session.ops)


async def test_a_result_of_a_tabular_source_has_no_grid():
    model = scripted("Done.")[0]
    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), model)
    ctx = SimpleNamespace(deps=session.deps)
    try:
        await add_sql(ctx, "data", "paid_by_region", BY_REGION)
        assert grid_sources(session.deps) == []
        with pytest.raises(ModelRetry, match="'paid_by_region' does not read a gridded source"):
            await add_grid(ctx, "paid_by_region", "grid", "paid")
    finally:
        session.close()


async def test_a_grid_with_more_cells_than_the_rows_read_says_it_misses_some(ctx, session):
    await add_sql(ctx, "data", "temperature_field", FIELD)
    session.ops.set_config("temperature_field", {"limit": 50})
    result = await add_grid(ctx, "temperature_field", "temperature_grid", "t2m")
    assert ("Note: 'temperature_field' has 192 cells, more than the 50 rows it reads, so the grid misses some"
            in result), result


async def test_a_grid_named_like_a_chart_is_refused(ctx):
    await add_sql(ctx, "data", "temperature_field", FIELD)
    add_chart(ctx, "temperature_field", "temperature", {"mark": "point", "encoding": {
        "x": {"field": "lon", "type": "quantitative"}, "y": {"field": "lat", "type": "quantitative"}}})
    with pytest.raises(ModelRetry, match="'temperature' is already a chart node"):
        await add_grid(ctx, "temperature_field", "temperature", "t2m")


# The rest of the assistant

async def test_update_chart_dashboard_state_report_and_review_name_the_grid(ctx, session):
    await add_sql(ctx, "data", "temperature_field", FIELD)
    before = parse_graph(session.graph())
    await add_grid(ctx, "temperature_field", "temperature_grid", "t2m", x="lon", y="lat", title="Temperature")
    assert kind(GRID_ID) == "grid"
    assert update_chart(ctx, "temperature_grid", {"slices": {"time": "2024-07-02"}}).startswith(
        "Changed grid 'temperature_grid' of 'temperature_field': t2m over lon, lat; slices time=2024-07-02; "
        "title 'Temperature'."
    )
    assert "- temperature_grid (grid: t2m over lon, lat; slices time=2024-07-02; title 'Temperature'; reads " \
        "temperature_field); grid row 1" in dashboard_state(session.ops)
    assert "- temperature_grid (grid): t2m over lon, lat" in report_context(session.ops)
    assert any(phrase.startswith("added temperature_grid (grid,") for phrase in graph_changes(before, parse_graph(session.graph())))


def test_spec_summary_of_a_grid():
    assert spec_summary(GRID_ID, {"variable": "t2m", "kind": "contourf"}) == "t2m; contourf"
    assert spec_summary(GRID_ID, {}) == "first variable"


def test_step_text_and_label_of_add_grid():
    args = {"data": "temperature_field", "name": "temperature_grid", "variable": "t2m"}
    assert TOOL_LABELS["add_grid"](args) == "Draw the grid temperature_grid"
    text = STEP_TEXT["add_grid"](args, None)
    assert (text.title, text.detail, text.running) == ("Drew a grid", "of t2m", "Drawing a grid")


# The scenario check

async def test_the_grid_check_wants_the_dimensions_kept_and_one_value_per_cell():
    from lumen.agent.scenarios import turn_state
    from lumen.agent.scenarios.catalog import (
        MEAN_TEMPERATURE, TEMPERATURE_FIELD,
    )

    model, _, _ = scripted(
        ("add_sql", {"source": "data", "name": "temperature_field", "sql": FIELD}),
        ("add_grid", {"data": "temperature_field", "name": "temperature_grid", "variable": "t2m"}),
        ("add_sql", {"source": "data", "name": "mean_temperature", "sql": MEAN}),
        ("add_grid", {"data": "mean_temperature", "name": "mean_grid", "variable": "t2m"}),
        "Done.",
        ("remove_node", {"name": "temperature_grid"}),
        "Removed.",
    )
    field = grid_view("t2m", x="lon", y="lat", keeps=("time",), values=TEMPERATURE_FIELD)
    mean = grid_view(None, x="lon", y="lat", values=MEAN_TEMPERATURE)
    session = AgentSession(fixture_source("temperature"), model, agent=create_agent(model))
    try:
        before = session.graph()
        state = turn_state(session, await session.ask("Show the field and its mean"), before)
        assert field.test(state) is None
        assert mean.test(state) is None
        before = session.graph()
        state = turn_state(session, await session.ask("Remove the field"), before)
        assert field.test(state) == "mean_grid's rows lack ['time']"
        assert mean.test(state) is None
    finally:
        session.close()


async def test_a_grid_of_withheld_columns_names_none_of_them(ctx, monkeypatch):
    from lumen.data.sharing import sharing

    await add_sql(ctx, "data", "temperature_field", FIELD)
    await add_sql(ctx, "data", "no_lat", "SELECT time, lon, t2m FROM t2m")
    monkeypatch.setattr(sharing, "share", "none")
    result = await add_grid(ctx, "temperature_field", "temperature_grid", "t2m")
    assert result == "Placed grid 'temperature_grid' of 't2m' from 'temperature_field'."
    with pytest.raises(ModelRetry) as exc:
        await add_grid(ctx, "no_lat", "no_lat_grid", "t2m")
    assert str(exc.value) == (
        "'no_lat' has up to 6 rows for one cell of (the dimension columns), and a grid holds one value per cell. "
        "Select every dimension column, or aggregate the rows of a cell."
    )
