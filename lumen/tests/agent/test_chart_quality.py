import json

from types import SimpleNamespace

import pytest

pytest.importorskip("duckdb")

from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from lumen.agent import AgentSession, _graph
from lumen.agent.assistant import INSTRUCTIONS
from lumen.agent.authoring import add_chart, add_sql, update_chart
from lumen.flowdash.chart_design import OTHER
from lumen.sources.duckdb import DuckDBSource

STATES = ", ".join(f"('S{i:02d}', {i}.5, DATE '2024-01-{i + 1:02d}', {2000 + i})" for i in range(22))
TABLES = {"capacity": f"SELECT * FROM (VALUES {STATES}) AS t(state, capacity_mw, day, p_year)"}
BY_STATE = {"mark": "bar", "encoding": {"x": {"field": "state", "type": "nominal", "sort": "-y"},
                                        "y": {"field": "capacity_mw", "type": "quantitative"}}}


@pytest.fixture
def session():
    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), FunctionModel(lambda m, i: ModelResponse([TextPart("")])))
    yield session
    session.close()


@pytest.fixture
def ctx(session):
    return SimpleNamespace(deps=session.deps)


def spec_of(session, name):
    return _graph.config_of(session.ops, name)["spec"]


async def test_a_chart_without_a_title_gets_one_from_its_fields(ctx, session):
    await add_sql(ctx, "data", "by_state", "SELECT state, capacity_mw FROM capacity")
    text = add_chart(ctx, "by_state", "capacity_by_state_chart", BY_STATE)
    assert spec_of(session, "capacity_by_state_chart")["title"] == "Capacity MW by state"
    assert "Note: The spec had no title, so the chart is titled 'Capacity MW by state' after its fields." in text
    titled = add_chart(ctx, "by_state", "capacity_by_state_chart", {**BY_STATE, "title": "Installed capacity (MW)"})
    assert spec_of(session, "capacity_by_state_chart")["title"] == "Installed capacity (MW)"
    assert "no title" not in titled


# FlowDash's bar folding casts inside its group-by, which narwhals warns about on pandas.
@pytest.mark.filterwarnings("ignore:Found complex group-by expression")
async def test_too_many_bars_are_named_in_the_result_and_drawn_with_other(ctx, session):
    await add_sql(ctx, "data", "by_state", "SELECT state, capacity_mw FROM capacity")
    text = add_chart(ctx, "by_state", "capacity_by_state_chart", {**BY_STATE, "title": "Capacity by state"})
    assert f"'state' has 22 values, so the chart draws the 19 largest and one '{OTHER}' bar summing the other 3." in text
    node = session.ops.editor.node_component(session.ops.instance_id("capacity_by_state_chart"))
    assert node._export_spec["encoding"]["x"]["sort"][-1] == OTHER
    assert len(node._export_spec["data"]["values"]) == 20
    assert spec_of(session, "capacity_by_state_chart")["encoding"]["x"]["sort"] == "-y"


async def test_too_many_averaged_bars_are_named_and_drawn_without_other(ctx, session):
    await add_sql(ctx, "data", "by_state", "SELECT state, capacity_mw FROM capacity")
    mean = {"mark": "bar", "title": "Average capacity by state", "encoding": {
        "x": {"field": "state", "type": "nominal", "sort": "-y"},
        "y": {"field": "capacity_mw", "aggregate": "mean", "type": "quantitative"}}}
    text = add_chart(ctx, "by_state", "capacity_by_state_chart", mean)
    assert ("'state' has 22 values, so the chart draws the first 20 in its sort order and says '2 more not shown': "
            f"its values don't add up to one '{OTHER}' bar.") in text
    node = session.ops.editor.node_component(session.ops.instance_id("capacity_by_state_chart"))
    drawn = node._export_spec["data"]["values"]
    assert OTHER not in {row["state"] for row in drawn} and len(drawn) == 20
    assert node._export_spec["title"] == {"text": "Average capacity by state", "subtitle": "2 more not shown"}
    assert spec_of(session, "capacity_by_state_chart")["title"] == "Average capacity by state"


async def test_dates_typed_as_numbers_are_named(ctx, session):
    await add_sql(ctx, "data", "by_day", "SELECT day, capacity_mw FROM capacity")
    spec = {"mark": "line", "title": "Capacity by day", "encoding": {
        "x": {"field": "day", "type": "quantitative"}, "y": {"field": "capacity_mw", "type": "quantitative"}}}
    text = add_chart(ctx, "by_day", "capacity_by_day_chart", spec)
    assert "Note: 'day' holds dates but x types it quantitative; type it temporal." in text


async def test_update_chart_names_a_missing_title_and_too_many_bars(ctx, session):
    await add_sql(ctx, "data", "by_state", "SELECT state, capacity_mw FROM capacity")
    add_chart(ctx, "by_state", "capacity_by_state_chart", {**BY_STATE, "title": "Capacity by state"})
    text = update_chart(ctx, "capacity_by_state_chart", {"title": None})
    assert f"The chart has no title; give it one saying what it shows, e.g. {json.dumps({'title': 'Capacity MW by state'})}." in text
    assert "'state' has 22 values" in text
    text = update_chart(ctx, "capacity_by_state_chart", {"title": "Capacity by state"})
    assert "no title" not in text


def test_the_instructions_have_a_short_chart_design_section():
    section = INSTRUCTIONS[INSTRUCTIONS.index("## Designing charts"):INSTRUCTIONS.index("## Writing SQL")]
    assert len(section.split()) < 220
    assert "never\n  quantitative" in section or "never quantitative" in section
