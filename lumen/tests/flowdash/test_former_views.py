"""
Dashboards saved with Lumen's former view nodes (``Lumen/view``,
``Lumen/table_view``, ``Lumen/deckgl``) load with FlowDash's built-in views
and keep every edge and config.

The fixtures are real stored examples: the LUAD demo's dashboards, report
and chats from its asset store, and the fraud demo's dashboards and report.
The examples under ``tests/evals/sessions`` are loaded too.
"""
import json

from pathlib import Path

import pytest
import yaml

pytest.importorskip("duckdb")

from panel_flowdash import FlowDash
from panel_flowdash.agent import (
    DashboardOps, dashboard_from_yaml, dashboard_to_yaml,
)
from panel_flowdash.port_types import conversion
from panel_flowdash.views import DeckGL, Table, VegaLite

from lumen.flowdash import (
    COMPONENTS, DECKGL_ID, FORMER_VIEW_IDS, PIPELINE_TYPE, SOURCE_ID, SQL_ID,
    TABLE_VIEW_ID, VIEW_ID, bind_source, views_read_pipelines,
)

FIXTURES = Path(__file__).parent / "fixtures"
SESSIONS = Path(__file__).parents[3] / "tests" / "evals" / "sessions"
CLASSES = {VIEW_ID: VegaLite, TABLE_VIEW_ID: Table, DECKGL_ID: DeckGL}


def _luad():
    for asset in json.loads((FIXTURES / "luad_dashboards.json").read_text()):
        yield f"luad:{asset['asset_id']}", {"version": 4, "title": asset["title"], "items": asset["items"], "edges": asset["edges"]}


def _fraud():
    for name, doc in json.loads((FIXTURES / "fraud_dashboards.json").read_text()).items():
        yield f"fraud:{name}", dashboard_from_yaml(yaml.safe_dump(doc))


def _sessions():
    for path in sorted(SESSIONS.glob("*.yaml")):
        for i, turn in enumerate(yaml.safe_load(path.read_text())["turns"]):
            if any(former in turn["dashboard"] for former in FORMER_VIEW_IDS):
                yield f"session:{path.stem}:{i}", dashboard_from_yaml(turn["dashboard"])


EXAMPLES = dict([*_luad(), *_fraud(), *_sessions()])


def _former_views(model):
    return {item["instance_id"]: item for item in model["items"] if item["component_id"] in FORMER_VIEW_IDS}


def test_the_examples_name_every_former_view():
    named = {item["component_id"] for model in EXAMPLES.values() for item in _former_views(model).values()}
    assert {"Lumen/view", "Lumen/table_view"} <= named
    assert any(key.startswith("luad:") for key in EXAMPLES) and any(key.startswith("fraud:") for key in EXAMPLES)


def _without_widgets(model):
    """
    ``model`` without its widgets, which are given the rows of nodes that
    fail here, as the examples' sources are not served.
    """
    widgets = {item["instance_id"] for item in model["items"] if item["component_id"].startswith("Widgets/")}
    return {
        **model,
        "items": [item for item in model["items"] if item["instance_id"] not in widgets],
        "edges": [e for e in model["edges"] if e["source"] not in widgets and e["target"] not in widgets],
    }


@pytest.mark.parametrize("key", sorted(key for key, model in EXAMPLES.items() if _former_views(model)))
def test_a_stored_example_loads_its_views_as_flowdash_views(key):
    model = _without_widgets(json.loads(json.dumps(EXAMPLES[key])))
    former = _former_views(model)
    editor = FlowDash(components=COMPONENTS, notifications=False)
    try:
        editor.import_dashboard(model)
        exported = editor.export_dashboard()
        items = {item["instance_id"]: item for item in exported["items"]}
        for name, item in former.items():
            current = FORMER_VIEW_IDS[item["component_id"]]
            assert items[name]["component_id"] == current
            assert items[name]["config"] == item["config"]
            assert isinstance(editor.node_component(name), CLASSES[current])
        # Every input of a former view is kept, under the views' input name.
        saved = sorted((e["source"], e["target"]) for e in model["edges"] if e["target"] in former)
        loaded = [(e["source"], e["target"]) for e in exported["edges"] if e["target"] in former]
        assert sorted(loaded) == saved
        assert {e["target_port"] for e in exported["edges"] if e["target"] in former} <= {"data", "filter_selection"}
    finally:
        editor.dispose()


def test_a_former_chart_draws_its_query_and_saves_as_a_flowdash_chart(source):
    spec = {"mark": "bar", "encoding": {"x": {"field": "category", "type": "nominal"},
                                       "y": {"field": "total", "type": "quantitative"}}}
    text = yaml.safe_dump({"flowdash": 1, "title": "Old", "nodes": {
        "data": {"component": SOURCE_ID, "config": {"ref": "data"}},
        "totals": {"component": SQL_ID, "config": {"sql": "SELECT category, SUM(amount) AS total FROM sales GROUP BY category"}},
        "chart": {"component": "Lumen/view", "config": {"spec": spec}},
        "rows": {"component": "Lumen/table_view", "config": {"spec": {"page_size": 5}}},
    }, "edges": [
        {"from": "data.source", "to": "totals.source"},
        {"from": "totals.pipeline", "to": "chart.pipeline"},
        {"from": "totals.pipeline", "to": "rows.pipeline"},
    ]})
    editor = FlowDash(components=COMPONENTS, notifications=False)
    bind_source(editor, source)
    editor.import_dashboard(dashboard_from_yaml(text))
    ops = DashboardOps(editor)
    try:
        chart, rows = (editor.node_component(ops.instance_id(name)) for name in ("chart", "rows"))
        assert not chart._error and not rows._error
        assert sorted(chart._last_frame.rows()) == [("A", 15), ("B", 20)]
        assert len(rows._last_frame) == 2
        values = sorted((r["category"], r["total"]) for r in chart._export_spec["data"]["values"])
        assert values == [("A", 15), ("B", 20)]
        saved = yaml.safe_load(dashboard_to_yaml(editor))
        assert {name: node["component"] for name, node in saved["nodes"].items()} == {
            "data": SOURCE_ID, "totals": SQL_ID, "chart": VIEW_ID, "rows": TABLE_VIEW_ID}
        assert {"from": "totals.result", "to": "chart.data"} in saved["edges"]
    finally:
        editor.dispose()


def test_a_pipeline_reaches_a_view_as_a_queryable():
    chain = conversion(PIPELINE_TYPE, "Queryable")
    assert chain is not None
    assert views_read_pipelines() == (chain[0].target == "queryable")


@pytest.mark.xfail(
    not views_read_pipelines(), strict=True,
    reason="panel-flowdash hands a view the pipeline's first rows and filters them, rather than the pipeline",
)
def test_a_filtered_view_of_a_pipeline_past_the_row_ceiling_shows_the_matching_rows():
    from panel_flowdash.selection import Predicate

    from lumen.flowdash import TABLE_ID, set_row_ceiling
    from lumen.sources.duckdb import DuckDBSource

    values = ",".join(f"('{state}', {i})" for i, state in enumerate(["CA"] * 10 + ["TX"] * 3))
    source = DuckDBSource(uri=":memory:", ephemeral=True, tables={"sales": f"SELECT * FROM (VALUES {values}) t(state, amount)"})
    editor = FlowDash(components=COMPONENTS, notifications=False)
    bind_source(editor, source)
    set_row_ceiling(editor, 5)
    ops = DashboardOps(editor)
    try:
        ops.add_node(SOURCE_ID, {"ref": "data"}, name="data")
        ops.add_node(TABLE_ID, {"table": "sales"}, name="sales")
        ops.connect("data.source", "sales.source")
        ops.add_node(TABLE_VIEW_ID, {}, name="rows")
        ops.connect("sales.pipeline", "rows.data")
        rows = editor.node_component(ops.instance_id("rows"))
        rows.__flowdash_apply_filters__({"state": Predicate("state", "in", ("TX",))})
        assert not rows._error
        assert len(rows._last_frame) == 3
    finally:
        editor.dispose()
