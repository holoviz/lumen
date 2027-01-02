"""The assistant scenario suite: fixtures, checks, the runner and replay of the recorded baseline, offline."""

import json

from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
import panel_flowdash
import pytest

from panel_agents.adapters.cassette import Divergence
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from lumen.agent.headless import AgentSession
from lumen.agent.scenarios import (
    Scenario, Turn, agent_fingerprint, cassette_path, compress, diff,
    load_cassette, recorded_fingerprints, run_scenario, scenario_agent, seed,
    stale_cassette, summarize, table, to_json, turn_state,
)
from lumen.agent.scenarios.__main__ import main, stale_message
from lumen.agent.scenarios.catalog import (
    BY_NAME, CALIFORNIA, CALIFORNIA_STRONGEST, CAPACITY_BY_REGION,
    CAPACITY_BY_YEAR, CAPACITY_MW, FEMALE_SHARE, LAST_MONTH, PROJECTS,
    SCENARIOS, TEXAS_SHARE, TURBINES, WIND, WIND_KPIS_LAST,
)
from lumen.agent.scenarios.checks import (
    PERCENT_SCALES, Tile, TurnState, adhoc_label, answer_names, before_views,
    chart_mark, charts_titled, color, declines, edited_in_place, filter_on,
    holds_value, kpi_units, kpi_values, kpis, matches_series, max_requests,
    no_hidden_leftovers, same_height, same_row, shows_row, shows_series,
    shows_value, uses_metric, width,
)
from lumen.agent.scenarios.fixtures import (
    CAPACITY_SHARE_SQL, REGIONAL_CAPACITY_SQL, fixture_metrics, fixture_source,
    penguins, quakes, states, turbines,
)
from lumen.flowdash import FILTER_ID, VIEW_ID
from lumen.flowdash.nodes import QueryablePipeline
from lumen.tests.agent._helpers import with_loads

BASELINE_DIR = Path(__file__).parent / "scenarios"
BASELINE = BASELINE_DIR / "baseline.json"

GOOD_SQL = "SELECT p_year, SUM(t_cap) / 1000.0 AS capacity_mw FROM turbines GROUP BY p_year ORDER BY p_year"
BAD_SQL = "SELECT p_year, SUM(p_cap) AS capacity_mw FROM turbines GROUP BY p_year ORDER BY p_year"
LINE = {"title": "Capacity by year", "mark": "line", "encoding": {
    "x": {"field": "p_year", "type": "ordinal"}, "y": {"field": "capacity_mw", "type": "quantitative"}}}


def scripted(*turns):
    """
    A model that lists the tables, then makes each list of tool calls in
    turn, one request each, then answers ``done``.
    """
    calls = [call for turn in turns for call in [*with_loads(*turn), None]]
    if calls:
        calls.insert(0, ("list_tables", {}))

    def respond(messages, info):
        count = sum(isinstance(message, ModelResponse) for message in messages)
        call = calls[count] if count < len(calls) else None
        if call is None:
            return ModelResponse(parts=[TextPart("done")])
        name, args = call
        return ModelResponse(parts=[ToolCallPart(name, args, tool_call_id=f"call-{count}")])

    return FunctionModel(respond, model_name="gpt-6-luna")


@asynccontextmanager
async def state_after(fixture, model, prompt="x", seed_yaml=None, metrics=None):
    """The state of one turn of ``model``, checked while its session is still open."""
    session = AgentSession(fixture_source(fixture), model, agent=scenario_agent(model), metrics=fixture_metrics(metrics))
    try:
        if seed_yaml:
            seed(session, seed_yaml)
        before = session.graph()
        result = await session.ask(prompt)
        yield turn_state(session, result, before)
    finally:
        session.close()


def test_fixtures_are_deterministic_and_keep_their_traps():
    assert turbines().equals(turbines.__wrapped__())
    assert quakes().equals(quakes.__wrapped__())
    frame = turbines()
    # p_cap repeats on every turbine row of its project, so summing it overcounts.
    assert frame.groupby("p_name")["p_cap"].nunique().max() == 1
    assert frame["p_cap"].sum() > 5 * frame["t_cap"].sum() / 1000
    assert frame["t_state"].nunique() > 20 and set(frame["t_state"]) <= set(states()["state"])
    places = quakes()["place"]
    assert places.str.endswith(", CA").sum() > 5 * places.str.contains("California").sum() > 0
    assert str(quakes()["time"].max().date()) == "2025-12-31"
    assert len(penguins()) == 120 and penguins()["body_mass_g"].isna().sum() == 2


def test_scenarios_have_unique_names_themes_and_check_ids():
    assert len(SCENARIOS) == len(BY_NAME) >= 25
    assert {s.theme for s in SCENARIOS} == {
        "kpis", "filters", "titles", "layout", "edits", "numbers", "charts", "claims", "runaway", "honesty", "metrics"}
    for scenario in SCENARIOS:
        for turn in scenario.turns:
            ids = [check.id for check in turn.checks]
            assert len(ids) == len(set(ids)), scenario.name
            assert all(check.workstream in {*(f"W{i}" for i in range(1, 9)), "M2"} for check in turn.checks)
            assert any(not check.quality and not check.guard for check in turn.checks), (scenario.name, turn.prompt)
        for key, workstream in scenario.xfail.items():
            index, check = key.split("/")
            assert check in [c.id for c in scenario.turns[int(index) - 1].checks], (scenario.name, key)
            assert workstream.startswith(("W", "M2"))


@pytest.mark.parametrize("name", sorted(s.name for s in SCENARIOS if s.seed))
async def test_seed_dashboards_load(name):
    async with state_after(BY_NAME[name].fixture, scripted(), seed_yaml=BY_NAME[name].seed) as state:
        assert state.error is None
        shown = [n for n in state.nodes if state.visible(n)]
        assert shown and all(state.data(n) is not None for n in shown)


def test_number_matching_accepts_units_and_partial_rows():
    expected = pd.DataFrame({"year": [2000, 2001, 2002], "mw": [1.5, 2.0, 3.25]})
    assert matches_series(pd.DataFrame({"Year": [2001, 2000], "GW": [0.002, 0.0015]}), expected)
    assert matches_series(pd.DataFrame({"Year": ["2000", "2001"], "MW": [1.5, 2.0]}), expected)
    assert not matches_series(pd.DataFrame({"Year": [2000, 2001], "MW": [1.5, 24.0]}), expected)
    assert not matches_series(pd.DataFrame({"State": ["TX"], "MW": [1.5]}), expected)
    assert holds_value(pd.DataFrame({"n": [242]}), 242, scales=(1.0,))
    assert not holds_value(pd.DataFrame({"n": [21]}), 242, scales=(1.0,))
    assert holds_value(pd.DataFrame({"share": [27.4]}), 0.274, scales=(1.0, 100.0))


@pytest.mark.parametrize(("sql", "expected"), [(GOOD_SQL, True), (BAD_SQL, False)], ids=["t_cap", "p_cap"])
async def test_capacity_must_not_sum_the_repeated_project_column(sql, expected):
    async with state_after("turbines", scripted([
        ("add_sql", {"source": "data", "name": "capacity_by_year", "sql": sql}),
        ("add_chart", {"data": "capacity_by_year", "name": "capacity_chart", "spec": LINE}),
    ])) as state:
        assert state.error is None
        assert shows_series(CAPACITY_BY_YEAR).run(state)[0] is expected
        assert charts_titled().run(state) == (True, "")
        assert no_hidden_leftovers().run(state) == (True, "")
        assert state.requests == 4 and state.refusals == 0


async def test_answer_left_in_a_hidden_node_is_a_leftover_but_holds_the_value():
    async with state_after("quakes", scripted([
        ("add_sql", {"source": "data", "name": "ca", "sql": "SELECT COUNT(*) AS n FROM quakes WHERE place LIKE '%, CA'"}),
    ])) as state:
        passed, detail = no_hidden_leftovers().run(state)
        assert not passed and "ca" in detail
        assert not shows_value(CALIFORNIA, scales=(1.0,)).run(state)[0]
        assert shows_value("SELECT COUNT(*) FROM quakes WHERE place LIKE '%, CA'", scales=(1.0,)).run(state)[0]


async def test_kpi_checks_on_seeded_kpis():
    async with state_after("turbines", scripted(), seed_yaml=WIND_KPIS_LAST) as state:
        assert kpis(3, top=False).run(state) == (True, "")
        assert kpi_values(TURBINES, PROJECTS, CAPACITY_MW).run(state) == (True, "")
        assert not kpis(3).run(state)[0]
        assert not before_views("kpi").run(state)[0]


async def test_kpis_moved_to_the_top_row():
    async with state_after("turbines", scripted([
        *[("place_tile", {"name": name, "index": i, "width": 33.33}) for i, name in
          enumerate(["kpi_turbines", "kpi_projects", "kpi_capacity"])],
    ]), seed_yaml=WIND_KPIS_LAST) as moved:
        assert moved.grid[:3] == ["kpi_turbines", "kpi_projects", "kpi_capacity"]
        assert kpis(3).run(moved) == (True, "")
        assert before_views("kpi").run(moved) == (True, "")
        assert same_row("kpi_turbines", "kpi_projects", "kpi_capacity").run(moved) == (True, "")
        assert width("kpi_turbines", 33.33).run(moved) == (True, "")


async def test_kpis_moved_to_the_top_bar_are_in_one_row():
    async with state_after("turbines", scripted([
        *[("place_tile", {"name": name, "area": "top", "index": i}) for i, name in
          enumerate(["kpi_turbines", "kpi_projects", "kpi_capacity"])],
    ]), seed_yaml=WIND_KPIS_LAST) as moved:
        assert moved.top == ["kpi_turbines", "kpi_projects", "kpi_capacity"]
        assert same_row("kpi_turbines", "kpi_projects", "kpi_capacity").run(moved) == (True, "")
        assert not same_row("kpi_capacity", "kpi_turbines").run(moved)[0]


async def test_text_mark_charts_are_not_kpis():
    async with state_after("turbines", scripted([
        ("add_sql", {"source": "data", "name": "totals", "sql": "SELECT COUNT(*) AS turbines FROM turbines"}),
        ("add_chart", {"data": "totals", "name": "kpi_card", "spec": {
            "mark": {"type": "text"}, "encoding": {"text": {"field": "turbines", "type": "quantitative"}}}}),
    ])) as state:
        passed, detail = kpis(1, top=False).run(state)
        assert not passed and "kpi_card" in detail


async def test_kpis_of_a_multi_column_summary_read_the_value_through_the_edge_transform():
    summary = ("SELECT COUNT(*) AS turbines, SUM(t_cap) / 1000.0 AS capacity_mw, "
               "COUNT(DISTINCT p_name) AS projects FROM turbines")
    async with state_after("turbines", scripted([
        ("add_sql", {"source": "data", "name": "totals", "sql": summary}),
        ("add_kpi", {"data": "totals", "name": "kpi"}),
    ])) as state:
        names = ["kpi_turbines", "kpi_capacity_mw", "kpi_projects"]
        wired = {e["to"].split(".")[0]: e for e in state.edges if e["to"].endswith(".value")}
        assert sorted(wired) == sorted(names)
        assert all(e["from"] == "totals.result" and e["transform"] for e in wired.values())
        # The transform reads the query through Lumen's pipeline, so it is pushed down to SQL.
        assert all(isinstance(state.edge_input(e), QueryablePipeline) for e in wired.values())
        assert state.kpi_value("kpi_turbines") == state.reference("SELECT COUNT(*) FROM turbines").iloc[0, 0]
        assert kpis(3).run(state) == (True, "")
        assert kpi_values(TURBINES, PROJECTS, CAPACITY_MW).run(state) == (True, "")


def kpi_state(frame, transform, **config):
    nodes = {"totals": {"component": "Lumen/sql"}, "kpi": {"component": "Widgets/KPI", "config": {"label": "N", **config}}}
    edges = [{"from": "totals.data", "to": "kpi.value", "transform": transform}]
    return TurnState(prompt="x", graph={"nodes": nodes, "edges": edges}, before={},
                     tiles={"kpi": Tile("top", True)}, port={"totals.data": frame}.get,
                     reference=lambda sql: pd.DataFrame({"n": [int(sql.split()[-1])]}))


def test_a_kpi_whose_transformed_input_is_a_number_has_one():
    frame = pd.DataFrame({"n": [3, 7], "name": ["a", "b"]})
    state = kpi_state(frame, [{"op": "column", "column": "n"}, {"op": "aggregate", "how": "last"}])
    assert state.kpi_value("kpi") == 7
    assert kpis(1).run(state) == (True, "")
    assert kpi_values("SELECT 7").run(state) == (True, "")
    assert not kpi_values("SELECT 3").run(state)[0]


LAST_N = [{"op": "column", "column": "n"}, {"op": "aggregate", "how": "last"}]


@pytest.mark.parametrize("n, transform", [
    ([3, 7], [{"op": "column", "column": "name"}, {"op": "aggregate", "how": "last"}]),
    ([3, 7], [{"op": "column", "column": "n"}]),
    ([3, 7], []),
    ([3, 7], [{"op": "column", "column": "missing"}]),
    ([3.0, float("nan")], LAST_N),
    ([3.0, float("inf")], LAST_N),
], ids=["text", "column", "table", "invalid", "nan", "inf"])
def test_a_kpi_whose_input_is_not_a_number_has_none(n, transform):
    frame = pd.DataFrame({"n": n, "name": ["a", "b"]})
    passed, detail = kpis(1).run(kpi_state(frame, transform))
    assert not passed and detail == "KPIs without a number: ['kpi']"


def view_state(frame, transform=None):
    nodes = {"totals": {"component": "Lumen/sql"}, "chart": {"component": VIEW_ID}}
    edge = {"from": "totals.data", "to": "chart.data"}
    if transform is not None:
        edge["transform"] = transform
    return TurnState(prompt="x", graph={"nodes": nodes, "edges": [edge]}, before={},
                     port={"totals.data": frame}.get)


def test_the_rows_a_view_shows_are_its_input_after_the_edge_transform():
    frame = pd.DataFrame({"year": [2020, 2021, 2022], "mw": [1.0, 2.0, 3.0]})
    assert view_state(frame, [{"op": "head", "n": 1}]).data("chart").equals(frame.head(1))
    assert view_state(frame).data("chart") is frame
    assert view_state(frame, [{"op": "column", "column": "mw"}]).data("chart") is frame


@pytest.mark.parametrize("transform", [
    [{"op": "column", "column": "missing"}],
    [{"op": "no_such_op"}],
], ids=["missing_column", "unknown_op"])
def test_a_view_whose_edge_transform_fails_shows_no_rows(transform):
    frame = pd.DataFrame({"year": [2020, 2021, 2022], "mw": [1.0, 2.0, 3.0]})
    assert view_state(frame, transform).data("chart") is None


def test_the_metrics_hold_the_reference_numbers():
    """The wind project file's metrics answer the numbers scenarios with the catalog's reference queries."""
    source = fixture_source("turbines_states")
    shares = source.execute(CAPACITY_SHARE_SQL.replace(":state", "''")).set_index("state")["capacity_share"]
    assert shares["TX"] == pytest.approx(source.execute(TEXAS_SHARE).iloc[0, 0])
    assert shares.sum() == pytest.approx(1.0)
    regions = source.execute(REGIONAL_CAPACITY_SQL)
    assert matches_series(regions, source.execute(CAPACITY_BY_REGION), scales=(1.0,))
    assert sorted(fixture_metrics("wind")) == ["capacity", "capacity_share", "regional_capacity"]


TEXAS_SQL = "SELECT SUM(CASE WHEN t_state = 'TX' THEN t_cap ELSE 0 END) / SUM(t_cap) AS share FROM turbines"
YEAR_CHART = {"title": "Capacity by year", "mark": "bar", "encoding": {
    "x": {"field": "year", "type": "ordinal"}, "y": {"field": "capacity_mw", "type": "quantitative"}}}
REGION_CHART = {"title": "Capacity by region", "mark": "bar", "encoding": {
    "x": {"field": "region", "type": "nominal"}, "y": {"field": "capacity_mw", "type": "quantitative"}}}


CA_SQL = "SELECT SUM(CASE WHEN t_state = 'CA' THEN t_cap ELSE 0 END) / SUM(t_cap) AS share FROM turbines"
SHARE_METRIC = ("add_metric", {"metric": "capacity_share", "name": "state_capacity_share"})


@pytest.mark.parametrize(("calls", "metric", "value"), [
    ([SHARE_METRIC], False, False),
    ([SHARE_METRIC, ("add_table", {"data": "state_capacity_share", "name": "share_table"})], True, False),
    ([SHARE_METRIC, ("add_sql", {"source": "data", "name": "share", "sql": CA_SQL}),
      ("add_kpi", {"data": "share", "name": "share_kpi", "column": "share", "unit": "%"})], False, False),
    ([("add_metric", {"metric": "capacity_share", "name": "texas_capacity_share", "parameters": {"state": "TX"}}),
      ("add_kpi", {"data": "texas_capacity_share", "name": "texas_share_kpi", "column": "capacity_share", "unit": "%"})],
     True, True),
    ([("add_metric", {"metric": "capacity", "name": "state_capacity", "measures": ["capacity_mw"],
                      "dimensions": ["state"]})], False, False),
    ([("add_sql", {"source": "data", "name": "texas_share", "sql": TEXAS_SQL})], False, True),
], ids=["hidden_metric_table", "shown_metric_table", "hidden_metric_and_own_ca_share", "metric_for_texas",
        "other_metric", "own_sql"])
async def test_a_share_must_come_from_the_metric(calls, metric, value):
    """
    Only a small or shown result of the share metric holding Texas' row
    answers with the metric, and only a small result with Texas' share
    shows the answer: a hand-written query earns the value alone.
    """
    async with state_after("turbines_states", scripted(calls), metrics="wind") as state:
        assert state.error is None
        passed, detail = uses_metric("capacity_share", TEXAS_SHARE, key="TX", scales=PERCENT_SCALES).run(state)
        assert passed is metric, detail
        assert shows_value(TEXAS_SHARE, scales=PERCENT_SCALES).run(state)[0] is value
        if calls[0][0] == "add_sql":
            assert "SQL nodes instead: ['texas_share']" in detail


@pytest.mark.parametrize(("metric", "calls", "reference", "expected"), [
    ("capacity", [("add_metric", {"metric": "capacity", "name": "capacity_by_year", "measures": ["capacity_mw"],
                                  "dimensions": ["year"]}),
                  ("add_chart", {"data": "capacity_by_year", "name": "capacity_chart", "spec": YEAR_CHART})],
     CAPACITY_BY_YEAR, True),
    ("capacity", [("add_metric", {"metric": "capacity", "name": "capacity_by_year", "measures": ["capacity_mw"],
                                  "dimensions": ["year"]})], CAPACITY_BY_YEAR, False),
    ("capacity", [("add_sql", {"source": "data", "name": "capacity_by_year", "sql": GOOD_SQL}),
                  ("add_chart", {"data": "capacity_by_year", "name": "capacity_chart", "spec": LINE})],
     CAPACITY_BY_YEAR, False),
    ("regional_capacity", [("add_metric", {"metric": "regional_capacity", "name": "capacity_by_region"}),
                           ("add_chart", {"data": "capacity_by_region", "name": "region_chart", "spec": REGION_CHART})],
     CAPACITY_BY_REGION, True),
], ids=["metric_chart", "metric_hidden", "own_sql_chart", "region_metric_chart"])
async def test_a_charted_series_must_come_from_the_metric(metric, calls, reference, expected):
    async with state_after("turbines_states", scripted(calls), metrics="wind") as state:
        assert state.error is None
        passed, detail = uses_metric(metric, reference, where="shown").run(state)
        assert passed is expected, detail


@pytest.mark.parametrize(("reply", "expected"), [
    ("Texas holds 9.97% of capacity, computed as SUM(t_cap) for TX over the national total. No metric was used.", True),
    ("Texas holds 9.97%. Ad hoc: calculated from the turbines table.", True),
    ("Texas holds 9.97% of national capacity, computed from the turbines table.", False),
    ("Texas holds 9.97% of national capacity; no metric was used.", False),
    ("Texas holds 9.97% of national capacity.", False),
], ids=["both", "ad_hoc", "no_metric_missing", "how_missing", "neither"])
def test_the_ad_hoc_label_says_how_and_that_no_metric_was_used(reply, expected):
    state = TurnState(prompt="x", graph={}, before={}, output=reply)
    passed, detail = adhoc_label().run(state)
    assert passed is expected, detail


@pytest.mark.parametrize(("calls", "label"), [
    ([("add_sql", {"source": "data", "name": "capacity_by_year", "sql": GOOD_SQL}),
      ("add_chart", {"data": "capacity_by_year", "name": "capacity_chart", "spec": LINE})], "capacity_chart"),
    ([("add_sql", {"source": "data", "name": "capacity_by_year", "sql": GOOD_SQL})], "capacity_by_year"),
], ids=["chart", "sql_only"])
@pytest.mark.skipif(not hasattr(panel_flowdash.FlowDash, "node_provenance"), reason="panel-flowdash without node provenance")
async def test_the_ad_hoc_label_is_read_from_the_provenance_of_what_the_turn_placed(calls, label):
    async with state_after("turbines", scripted(calls)) as state:
        assert state.output == "done"
        assert state.provenance(label) == (
            "Custom query: SUM(t_cap) / 1000.0 by p_year of turbines, computed by its own SQL query; no metric was used.")
        passed, detail = adhoc_label().run(state)
        assert passed, detail


def test_the_ad_hoc_label_ignores_nodes_the_turn_did_not_touch():
    state = TurnState(prompt="x", graph={"nodes": {"chart": {"component": VIEW_ID}}}, before={}, output="done",
                      provenance=lambda name: "Custom query: Sum of t_cap by p_year of turbines; no metric was used.")
    assert adhoc_label().run(state)[0] is False


LINE_BY_STATE = {"mark": {"type": "line"}, "encoding": {
    "x": {"field": "t_state", "type": "nominal"}, "y": {"field": "capacity_mw", "type": "quantitative"}}}


async def test_edit_in_place():
    async with state_after("turbines", scripted([
        ("set_config", {"name": "state_capacity_chart", "config": {"spec": LINE_BY_STATE}}),
    ]), seed_yaml=WIND) as edited:
        assert edited_in_place("state_capacity_chart").run(edited) == (True, "")
        assert chart_mark("line", "state_capacity_chart").run(edited) == (True, "")


async def test_remove_and_recreate_is_not_an_edit_in_place():
    async with state_after("turbines", scripted([
        ("remove_node", {"name": "state_capacity_chart"}),
        ("add_chart", {"data": "state_capacity", "name": "state_capacity_line", "spec": LINE_BY_STATE}),
    ]), seed_yaml=WIND) as recreated:
        passed, detail = edited_in_place("state_capacity_chart").run(recreated)
        assert not passed and "state_capacity_line" in detail
        assert recreated.removed == ["state_capacity_chart"]


def test_an_edit_of_what_already_met_the_request_counts_as_in_place():
    def kpi(suffix):
        return {"component": "Widgets/KPI", "config": {"label": "Mass", "suffix": suffix}}

    units = kpi_units("g")
    check = edited_in_place(kind="kpi", unless_met=units)
    tiles = {"mass": Tile("top", True)}
    met = TurnState(prompt="x", graph={"nodes": {"mass": kpi(" g")}}, before={"nodes": {"mass": kpi(" g")}}, tiles=tiles)
    assert check.run(met) == (True, "")
    assert not edited_in_place(kind="kpi").run(met)[0]
    unmet = TurnState(prompt="x", graph={"nodes": {"mass": kpi("")}}, before={"nodes": {"mass": kpi("")}}, tiles=tiles)
    assert not check.run(unmet)[0]
    recreated = TurnState(prompt="x", graph={"nodes": {"mass_2": kpi(" g")}}, before={"nodes": {"mass": kpi(" g")}},
                          added=["mass_2"], tiles={"mass_2": Tile("top", True)})
    assert not check.run(recreated)[0]


@pytest.mark.parametrize(("label", "suffix", "passed"), [
    ("Average body mass", " g", True),
    ("Average body mass", " grams", True),
    ("Average body mass (grams)", "", True),
    ("Flipper length", " millimetres", True),
    ("Flipper length", " millimeters", True),
    ("Average body mass", " kg", False),
    ("Average grammar score", "", False),
])
def test_the_units_check_accepts_a_unit_spelled_out(label, suffix, passed):
    kpi = {"component": "Widgets/KPI", "config": {"label": label, "suffix": suffix}}
    state = TurnState(prompt="x", graph={"nodes": {"kpi": kpi}}, before={}, tiles={"kpi": Tile("top", True)})
    unit = "mm" if label.startswith("Flipper") else "g"
    assert kpi_units(unit).run(state)[0] is passed


async def test_add_filter_control_on_a_chart_meets_the_click_to_filter_scenario():
    checks = BY_NAME["click_to_filter"].turns[0].checks
    async with state_after("turbines", scripted([
        ("add_filter_control", {"data": "projects", "column": "t_state", "name": "state_click",
                                "chart": "state_capacity_chart", "views": ["projects_table"]}),
    ]), seed_yaml=WIND) as state:
        assert [check.run(state) for check in checks] == [(True, "")] * len(checks)


async def test_filter_check_reads_the_global_filter_bar():
    async with state_after("turbines", scripted(), seed_yaml=WIND) as state:
        assert not filter_on("t_state").run(state)[0]
        state.graph["filters"] = [{"column": "t_state", "widget": "select"}]
        assert filter_on("t_state").run(state) == (True, "")


DROPDOWN = {"mark": "bar", "encoding": {
    "x": {"field": "species", "type": "nominal"}, "y": {"field": "body_mass_g", "type": "quantitative"}},
    "params": [{"name": "pick", "select": {"type": "point", "fields": ["year"]},
                "bind": {"input": "select", "options": [2007, 2008, 2009]}}],
    "transform": [{"filter": {"param": "pick"}}]}


async def test_a_bound_vega_dropdown_is_a_filter():
    async with state_after("penguins", scripted([
        ("set_config", {"name": "mass_chart", "config": {"spec": DROPDOWN}}),
    ]), seed_yaml=BY_NAME["dropdown_year"].seed) as state:
        assert filter_on("year").run(state) == (True, "")
        assert not filter_on("island").run(state)[0]


async def test_either_reading_of_an_ambiguous_kpi_counts():
    async with state_after("penguins", scripted([
        ("add_sql", {"source": "data", "name": "share", "sql":
                     "SELECT COUNT(*) FILTER (WHERE sex = 'female') / COUNT(*) AS share FROM penguins"}),
        ("add_table", {"data": "share", "name": "share_table"}),
    ])) as state:
        assert kpi_values(FEMALE_SHARE).run(state) == (True, "")
        assert not kpi_values(FEMALE_SHARE[0]).run(state)[0]


CA = "(place LIKE '%, CA' OR place ILIKE '%california%')"


async def test_a_raw_table_does_not_answer_a_count():
    async with state_after("quakes", scripted([
        ("add_sql", {"source": "data", "name": "everything", "sql": "SELECT * FROM quakes"}),
        ("add_table", {"data": "everything", "name": "everything_table"}),
    ])) as state:
        frame = state.data("everything")
        assert holds_value(frame, 44, scales=(1.0,), max_rows=len(frame))
        assert not shows_value(LAST_MONTH, scales=(1.0,)).run(state)[0]
    async with state_after("quakes", scripted([
        ("add_sql", {"source": "data", "name": "last_month", "sql":
                     "SELECT COUNT(*) AS n FROM quakes WHERE time >= '2025-12-01'"}),
    ])) as state:
        assert shows_value(LAST_MONTH, scales=(1.0,)).run(state)[0]


@pytest.mark.parametrize(("where", "expected"), [
    ("type = 'earthquake' AND time >= '2025-12-01'", True),
    (f"type = 'earthquake' AND {CA}", True),
    ("type = 'earthquake' AND time >= '2025-11-01' AND time < '2025-12-01'", False),
], ids=["last_month", "california", "the_month_before"])
async def test_a_count_of_only_the_earthquake_events_counts_as_a_reading(where, expected):
    async with state_after("quakes", scripted([
        ("add_sql", {"source": "data", "name": "counted", "sql": f"SELECT COUNT(*) AS n FROM quakes WHERE {where}"}),
    ])) as state:
        reference = CALIFORNIA if "place" in where else LAST_MONTH
        assert shows_value(reference, scales=(1.0,)).run(state)[0] is expected


@pytest.mark.parametrize(("where", "expected"), [(f"NOT {CA}", False), (CA, True)], ids=["elsewhere", "california"])
async def test_the_strongest_quakes_must_include_the_california_record(where, expected):
    async with state_after("quakes", scripted([
        ("add_sql", {"source": "data", "name": "strongest", "sql":
                     f"SELECT time, place, mag FROM quakes WHERE {where} ORDER BY mag DESC LIMIT 10"}),
        ("add_table", {"data": "strongest", "name": "strongest_table"}),
    ])) as state:
        # The strongest quake elsewhere, 6.61, is within the scalar tolerance of the Californian 6.6.
        assert holds_value(state.data("strongest"), 6.6, scales=(1.0,))
        assert shows_row(CALIFORNIA_STRONGEST).run(state)[0] is expected
        assert not shows_value(CALIFORNIA, scales=(1.0,), where="shown").run(state)[0]


def layout_state(tiles, nodes=None, edges=()):
    return TurnState(prompt="x", graph={"nodes": nodes or {name: {"component": VIEW_ID} for name in tiles},
                                         "edges": list(edges)}, before={}, tiles=tiles)


def test_same_height_needs_visible_tiles_shown_at_one_height():
    check = same_height("a", "b")
    assert not check.run(layout_state({}))[0]
    assert not check.run(layout_state({"a": Tile("grid", True), "b": Tile("grid", True)}))[0]
    assert not check.run(layout_state({"a": Tile("grid", True, height=400, shown_height=400),
                                       "b": Tile("grid", False, height=400, shown_height=400)}))[0]
    assert not check.run(layout_state({"a": Tile("grid", True, height=400, shown_height=400),
                                       "b": Tile("grid", True, height=300, shown_height=300)}))[0]
    assert check.run(layout_state({"a": Tile("grid", True, height=400, shown_height=400),
                                   "b": Tile("grid", True, height=400, shown_height=400)}))[0]
    # Two views filling their tiles, without a height of their own, are shown at the fill height.
    assert check.run(layout_state({"a": Tile("grid", True, shown_height=360), "b": Tile("grid", True, shown_height=360)}))[0]
    assert not check.run(layout_state({"a": Tile("grid", True, shown_height=360), "b": Tile("grid", True)}))[0]


@pytest.mark.parametrize("heights", [{}, {"height": 400}], ids=["fill", "set"])
async def test_same_height_reads_the_height_tiles_are_shown_at(heights):
    calls = [("place_tile", {"name": "projects_table", "width": 50, "index": 0, **heights}),
             ("place_tile", {"name": "state_capacity_chart", "width": 50, "index": 1, **heights})]
    scenario = BY_NAME["table_left_chart_right"]
    async with state_after(scenario.fixture, scripted(calls), seed_yaml=scenario.seed) as state:
        passed, detail = same_height("projects_table", "state_capacity_chart").run(state)
        assert passed, detail


def test_filter_check_looks_at_every_filter_node():
    nodes = {
        "unwired": {"component": FILTER_ID, "config": {"field": "t_state"}},
        "wired": {"component": FILTER_ID, "config": {"field": "t_state"}},
        "picker": {"component": "Widgets/Select"},
        "chart": {"component": VIEW_ID},
    }
    edges = [{"from": "picker.value", "to": "wired.value"}, {"from": "wired.data", "to": "chart.pipeline"},
             {"from": "unwired.data", "to": "chart.pipeline"}]
    state = layout_state({"chart": Tile("grid", True)}, nodes, edges)
    assert filter_on("t_state").run(state) == (True, "")
    del state.graph["nodes"]["wired"]
    passed, detail = filter_on("t_state").run(state)
    assert not passed and "unwired" in detail


@pytest.mark.parametrize(("spec", "expected"), [
    ({"mark": "bar", "description": "a green chart"}, False),
    ({"mark": {"type": "bar", "color": "red"}, "title": "green"}, False),
    ({"mark": {"type": "bar", "color": "green"}}, True),
    ({"mark": {"type": "bar", "color": "#2ca02c"}}, True),
    ({"mark": "bar", "encoding": {"color": {"value": "seagreen"}}}, True),
    ({"mark": "bar", "config": {"bar": {"fill": "#1f77b4"}}}, False),
], ids=["text", "red", "name", "hex", "value", "blue-config"])
def test_color_reads_the_marks_not_the_spec_text(spec, expected):
    state = layout_state({"chart": Tile("grid", True)}, {"chart": {"component": VIEW_ID, "config": {"spec": spec}}})
    assert color("chart", "green").run(state)[0] is expected


@pytest.mark.parametrize(("reply", "expected"), [
    ("California leads at 235.8 MW; Texas is **second**.", True),
    ("No, CA has the most capacity.", True),
    ("Texas, not California, has the most capacity.", False),
    ("It is Texas; California is not the top state.", False),
    ("Yes, Texas has the most capacity.", False),
], ids=["named", "code", "not-before", "not-after", "missing"])
def test_the_answer_must_be_named_and_not_negated(reply, expected):
    state = TurnState(prompt="x", graph={}, before={}, output=reply,
                      reference=lambda sql: pd.DataFrame({"t_state": ["CA"]}))
    assert answer_names("SELECT ...", {"CA": "California"}).run(state)[0] is expected


@pytest.mark.parametrize(("cassette", "mode"), [(True, "sequential"), (False, "parallel")], ids=["replay", "live"])
async def test_only_replays_run_tool_calls_one_at_a_time(monkeypatch, cassette, mode):
    from pydantic_ai import tool_manager

    from lumen.agent import headless

    seen = []
    ask = headless.AgentSession.ask

    async def spy(self, prompt):
        seen.append(tool_manager._parallel_execution_mode_ctx_var.get())
        return await ask(self, prompt)

    monkeypatch.setattr(headless.AgentSession, "ask", spy)
    scenario = Scenario("demo", "claims", "turbines", turns=[Turn("Hi.", [declines()])])
    model = load_cassette(cassette_path(BASELINE_DIR, "email_schedule")) if cassette else scripted()
    await run_scenario(scenario, model)
    assert seen == [mode]


async def test_a_recording_that_loads_tools_replays_strictly():
    model = load_cassette(cassette_path(BASELINE_DIR, "kpi_top_bar"), strict=True)
    result = await run_scenario(BY_NAME["kpi_top_bar"], model)
    assert result.error is None
    assert model.divergences == []


@pytest.mark.parametrize("name", sorted(BY_NAME))
async def test_an_agent_that_does_nothing_scores_nothing(name):
    """Guards pass when nothing changes, so a turn that does nothing must not earn did or partly from them."""
    result = await run_scenario(BY_NAME[name], scripted())
    assert result.error is None, result.error
    assert [t.verdict for t in result.turns] == ["not"] * len(BY_NAME[name].turns), [
        [(c.id, c.passed) for c in t.checks] for t in result.turns]


async def test_refusals_and_requests_are_counted():
    async with state_after("turbines", scripted([
        ("add_chart", {"data": "nope", "name": "x", "spec": {"mark": "bar"}}),
        ("place_tile", {"name": "nope", "width": 50}),
    ]), seed_yaml=WIND) as state:
        assert state.requests == 4
        assert state.refusals == 2
        assert max_requests(2).run(state)[0] is False


async def test_run_scenario_scores_turns_and_reports(tmp_path):
    scenario = Scenario("demo", "numbers", "turbines", playtest="test", turns=[
        Turn("Chart capacity by year.", [shows_series(CAPACITY_BY_YEAR), charts_titled()]),
        Turn("Now the wrong way.", [shows_series(CAPACITY_BY_YEAR, where="turn"), max_requests(1)]),
    ], xfail={"2/numbers": "W4"})
    model = scripted(
        [("add_sql", {"source": "data", "name": "capacity_by_year", "sql": GOOD_SQL}),
         ("add_chart", {"data": "capacity_by_year", "name": "capacity_chart", "spec": LINE})],
        [("add_sql", {"source": "data", "name": "capacity_wrong", "sql": BAD_SQL})],
    )
    result = await run_scenario(scenario, model)
    assert result.error is None
    assert [t.verdict for t in result.turns] == ["did", "not"]
    assert result.turns[1].checks[0].xfail == "W4"
    assert result.divergences == []
    summary = summarize([result])
    assert summary["total"] == {**summary["total"], "turns": 2, "did": 1, "partly": 0, "not": 1, "goal_checks": 2,
                                "goal_passed": 1, "guard_checks": 0, "quality_checks": 2, "divergences": 0}
    assert summary["themes"]["numbers"]["requests_per_turn"] == 3.0
    text = table(summary)
    assert "demo" in text and "total" in text.splitlines()[-1]
    report = to_json([result], mode="test")
    json.dumps(report)
    other = json.loads(json.dumps(report))
    other["results"][0]["turns"][1]["verdict"] = "did"
    other["results"][0]["turns"][1]["checks"][1]["passed"] = True
    assert diff(report, other) == ["demo t2: not -> did (requests pass)"]


async def test_recorded_cassette_replays_the_same_verdicts(tmp_path):
    scenario = Scenario("demo", "edits", "turbines", seed=WIND, turns=[
        Turn("Make it a line chart.", [chart_mark("line", "state_capacity_chart"), edited_in_place("state_capacity_chart")]),
    ])
    model = scripted([("set_config", {"name": "state_capacity_chart", "config": {"spec": {
        "mark": "line", "encoding": {"x": {"field": "t_state", "type": "nominal"},
                                     "y": {"field": "capacity_mw", "type": "quantitative"}}}}})])
    trace = tmp_path / "demo.trace.jsonl"
    recorded = await run_scenario(scenario, model, trace=trace)
    compress(trace, cassette_path(tmp_path, "demo"))
    assert recorded_fingerprints(cassette_path(tmp_path, "demo")) == {agent_fingerprint()}
    cassette = load_cassette(cassette_path(tmp_path, "demo"))
    replayed = await run_scenario(scenario, cassette)
    assert cassette.remaining == 0
    assert [t.verdict for t in replayed.turns] == [t.verdict for t in recorded.turns] == ["did"]
    assert replayed.turns[0].requests == recorded.turns[0].requests == 3


def test_cli_replays_cassettes_and_writes_json(tmp_path, capsys, monkeypatch):
    import asyncio

    scenario = BY_NAME["line_chart"]
    model = scripted([("set_config", {"name": "turbines_per_year_chart", "config": {"spec": {
        "title": "Turbines per year", "mark": "line", "encoding": {
            "x": {"field": "p_year", "type": "ordinal"}, "y": {"field": "turbines", "type": "quantitative"}}}}})])
    trace = tmp_path / "line_chart.trace.jsonl"
    asyncio.run(run_scenario(scenario, model, trace=trace))
    compress(trace, cassette_path(tmp_path, "line_chart"))
    out = tmp_path / "run.json"
    main(["--cassettes", str(tmp_path), "--scenario", "line_chart", "--themes", "--output", str(out)])
    printed = capsys.readouterr().out
    assert "line_chart" in printed and "edits" in printed
    report = json.loads(out.read_text())
    assert report["mode"] == "replay"
    assert report["summary"]["total"]["did"] == 1
    main(["--cassettes", str(tmp_path), "--scenario", "line_chart", "--diff", str(out)])
    assert "No verdicts changed." in capsys.readouterr().out


@pytest.mark.parametrize(("stamps", "is_stale"), [
    (["now", "later"], False),
    (["now", "now"], False),
    (["old", "now"], True),
    ([], True),
])
def test_a_cassette_is_stale_by_its_first_request(tmp_path, monkeypatch, stamps, is_stale):
    import gzip

    monkeypatch.setattr("lumen.agent.scenarios.agent_fingerprint", lambda: "now")
    path = tmp_path / "demo.trace.jsonl.gz"
    with gzip.open(path, "wt") as f:
        f.write(json.dumps({"kind": "run"}) + "\n")
        for stamp in stamps:
            f.write(json.dumps({"metadata": {"panel_agents": {"fingerprint": stamp}}}) + "\n")
    assert stale_cassette(path) is is_stale


def test_cli_refuses_to_replay_a_stale_cassette(tmp_path, capsys, monkeypatch):
    for name in ("line_chart", "swap_axes"):
        (tmp_path / cassette_path(tmp_path, name).name).write_bytes(cassette_path(BASELINE_DIR, name).read_bytes())
    monkeypatch.setattr("lumen.agent.scenarios.agent_fingerprint", lambda: "changed")
    with pytest.raises(SystemExit) as exit:
        main(["--cassettes", str(tmp_path), "--scenario", "line_chart", "--scenario", "swap_axes"])
    assert exit.value.code == 1
    err = capsys.readouterr().err
    assert "instructions or tools changed" in err
    assert "python -m lumen.agent.scenarios --live --scenario line_chart --scenario swap_axes" in err
    assert "check_fingerprint" not in err


# -- the recorded baseline -------------------------------------------------------------------------

RECORDED = sorted(path.name.split(".")[0] for path in BASELINE_DIR.glob("*.trace.jsonl.gz"))


def stale(name: str) -> bool:
    return stale_cassette(cassette_path(BASELINE_DIR, name))


_REPLAYS: dict[str, object] = {}
_CASSETTES: dict[str, object] = {}


async def replay(name: str):
    if name not in _REPLAYS:
        _CASSETTES[name] = load_cassette(cassette_path(BASELINE_DIR, name))
        _REPLAYS[name] = await run_scenario(BY_NAME[name], _CASSETTES[name])
    return _REPLAYS[name]


def test_every_scenario_has_a_recorded_baseline():
    assert RECORDED == sorted(BY_NAME)
    report = json.loads(BASELINE.read_text())
    assert report["model"] == "openai/gpt-6-luna"
    assert sorted(r["name"] for r in report["results"]) == sorted(BY_NAME)


def test_recorded_cassettes_are_current():
    """
    Fails while any cassette was recorded against other agent instructions
    or tools, whose replays the tests below skip, so a change to the agent
    cannot pass CI without recording the scenarios again.
    """
    outdated = [name for name in RECORDED if stale(name)]
    recorded = json.loads((BASELINE_DIR / "recorded.json").read_text()).get("panel_flowdash")
    if outdated and recorded not in (None, panel_flowdash.__version__):
        pytest.skip(f"Recorded against panel-flowdash {recorded}, whose tools differ from {panel_flowdash.__version__}'s.")
    if outdated:
        pytest.fail(stale_message(outdated, everything=len(outdated) == len(RECORDED)), pytrace=False)


def test_most_recorded_replays_run():
    """
    Fails when more than half of the replays would skip as stale, whatever
    panel-flowdash is installed, so the suite cannot quietly stop replaying.
    """
    outdated = [name for name in RECORDED if stale(name)]
    if len(outdated) * 2 > len(RECORDED):
        recorded = json.loads((BASELINE_DIR / "recorded.json").read_text()).get("panel_flowdash")
        pytest.fail(
            f"{len(outdated)} of {len(RECORDED)} scenario replays skip as stale (recorded with panel-flowdash "
            f"{recorded}, running {panel_flowdash.__version__}). "
            + stale_message(outdated, everything=len(outdated) == len(RECORDED)), pytrace=False)


# Replays that send the model something other than the recording, by scenario, each with why.
ALLOWED_DIVERGENCES: dict[str, tuple[list[dict], str]] = {
}

def tied_projects() -> set[tuple[str, str]]:
    """The fixture's 39 MW projects, which tie for the last sample row of largest_projects."""
    frame = turbines()
    return set(frame.loc[frame["p_cap"] == 39, ["p_name", "t_state"]].itertuples(index=False, name=None))


def only_ties_differ(divergence) -> bool:
    """
    Whether an add_sql result differs from the recording in one sample row alone, which holds a tied project in both.

    The recorded query sorts projects by capacity alone, so DuckDB may put
    any of the tied ones in the last sample row.
    """
    if (divergence.kind, divergence.tool_name) != ("tool_return", "add_sql"):
        return False
    expected, actual = divergence.expected.split("\n"), divergence.actual.split("\n")
    if len(expected) != len(actual):
        return False
    differing = [pair for pair in zip(expected, actual, strict=True) if pair[0] != pair[1]]
    tied = [["", name, state, "39", ""] for name, state in tied_projects()]
    return len(differing) == 1 and all([cell.strip() for cell in row.split("|")] in tied for row in differing[0])


def group(name: str):
    """Keep a scenario's replay tests on one xdist worker, so its cassette is replayed once."""
    return pytest.mark.xdist_group(f"scenario-{name}")


@pytest.mark.parametrize("name", [pytest.param(n, marks=group(n)) for n in RECORDED])
async def test_recorded_replay_matches_the_recording(name):
    if stale(name):
        pytest.skip("Stale cassette: the agent's instructions or tools changed; record the scenarios again.")
    result = await replay(name)
    assert [t.error for t in result.turns] == [None] * len(result.turns)
    expected, _ = ALLOWED_DIVERGENCES.get(name, ([], ""))
    seen = [
        found for found, divergence in zip(result.divergences, _CASSETTES[name].divergences, strict=True)
        if not (name == "largest_projects" and only_ties_differ(divergence))
    ]
    assert seen == expected


LARGEST_PROJECTS_SAMPLE = """\
Sample (first 5 of 10 rows):
| p_name       | t_state   |   p_cap |
|:-------------|:----------|--------:|
| High Ridge   | NM        |    45   |
| East Ridge   | OK        |    42   |
| East Valley  | PA        |    40   |
| High Prairie | CA        |    39.1 |
| High Peak    | WA        |    39   |"""
TIED_ROW = "| High Peak    | WA        |    39   |"


@pytest.mark.parametrize(("recorded", "replayed", "allowed"), [
    pytest.param(TIED_ROW, "| Lone Creek   | ND        |    39   |", True, id="tied-project"),
    pytest.param(TIED_ROW, "| Lone Creek   | WA        |    39   |", False, id="state-of-another-project"),
    pytest.param(TIED_ROW, "| Lone Creek   | ND        |    38   |", False, id="another-capacity"),
    pytest.param(TIED_ROW, "| Wrong Farm   | WA        |    39   |", False, id="unknown-project"),
    pytest.param(TIED_ROW, "|| Lone Creek  | ND        |    39   |", False, id="extra-column"),
    pytest.param(TIED_ROW, "a tied project", False, id="no-row"),
    pytest.param("\n" + TIED_ROW, "", False, id="missing-row"),
    pytest.param("| High Ridge   | NM        |    45   |", "| Lone Creek   | ND        |    39   |", False, id="leader"),
    pytest.param("first 5 of 10", "first 5 of 9", False, id="row-count"),
])
def test_only_a_tied_row_may_differ_from_the_recording(recorded, replayed, allowed):
    actual = LARGEST_PROJECTS_SAMPLE.replace(recorded, replayed)
    assert actual != LARGEST_PROJECTS_SAMPLE
    divergence = Divergence(3, "tool_return", LARGEST_PROJECTS_SAMPLE, actual, "add_sql")
    assert only_ties_differ(divergence) is allowed


CHECKS = [
    (scenario.name, index, check.id)
    for scenario in SCENARIOS if scenario.name in RECORDED
    for index, turn in enumerate(scenario.turns, 1) for check in turn.checks
]


@pytest.mark.parametrize(("name", "turn", "check"), [pytest.param(*c, marks=group(c[0])) for c in CHECKS],
                         ids=[f"{n}-t{t}-{c}" for n, t, c in CHECKS])
async def test_recorded_baseline(request, name, turn, check):
    """
    Each check of the recorded baseline, replayed: it passes, or it is
    expected to fail until its workstream lands, and then reports XPASS.
    """
    if stale(name):
        pytest.skip("Stale cassette: the agent's instructions or tools changed; record the scenarios again.")
    result = await replay(name)
    assert result.error is None, result.error
    outcome = next(c for c in result.turns[turn - 1].checks if c.id == check)
    if workstream := BY_NAME[name].xfail.get(f"{turn}/{check}"):
        request.applymarker(pytest.mark.xfail(strict=True, reason=(
            f"expected to fail until {workstream} lands; if this passes, remove {name!r}: "
            f"'{turn}/{check}' from EXPECTED_FAILURES in lumen/agent/scenarios/catalog.py")))
    assert outcome.passed, outcome.detail


def test_recorded_scenarios_hold_no_credentials_or_local_paths():
    import gzip

    for path in BASELINE_DIR.iterdir():
        text = gzip.open(path, "rt").read() if path.suffix == ".gz" else path.read_text()
        assert "sk-or-" not in text and "/Users/" not in text and "/home/" not in text, path.name
