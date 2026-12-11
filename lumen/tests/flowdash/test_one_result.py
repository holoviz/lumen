"""
A SQL or metric node has one output, ``result``, which FlowDash converts to
what each input takes, and dashboards saved when the node had ``pipeline``,
``data``, ``value`` and ``result`` outputs still load with the same values.
"""
import pandas as pd
import pytest
import yaml

pytest.importorskip("duckdb")

from panel_flowdash import FlowDash
from panel_flowdash.agent import (
    DashboardOps, dashboard_from_yaml, dashboard_to_yaml,
)

from lumen.flowdash import COMPONENTS, bind_source
from lumen.pipeline import Pipeline

# Saved with the four outputs: the KPI and the text read `value`, the text's
# table `data`, a follow-up query `result`, as the source plus the result.
SAVED = """
flowdash: 1
title: Four outputs
nodes:
  data: {component: Lumen/source, config: {ref: data}}
  totals:
    component: Lumen/sql
    config: {sql: "SELECT SUM(amount) AS total FROM sales", table: totals}
  by_category:
    component: Lumen/sql
    config: {sql: "SELECT category, SUM(amount) AS total FROM sales GROUP BY category", table: by_category}
  top:
    component: Lumen/sql
    config: {sql: "SELECT category FROM by_category WHERE total > 16", table: top}
  kpi: {component: Widgets/KPI, config: {label: Total}}
  note: {component: Text/Markdown, config: {text: "Total {{ value }}"}}
edges:
  - {from: data.source, to: totals.source}
  - {from: data.source, to: by_category.source}
  - {from: totals.value, to: kpi.value}
  - {from: totals.value, to: note.value}
  - {from: by_category.data, to: note.table}
  - {from: by_category.result, to: top.source}
"""


def _loaded(source, dashboard):
    editor = FlowDash(components=COMPONENTS)
    bind_source(editor, source)
    editor.import_dashboard(dashboard)
    return DashboardOps(editor)


def _input(ops, node, port):
    return getattr(ops.editor.graph.get_state(ops.instance_id(node)), port)


def _check_values(ops):
    assert _input(ops, "kpi", "value") == 35
    assert _input(ops, "note", "value") == 35
    table = _input(ops, "note", "table")
    assert isinstance(table, pd.DataFrame)
    assert sorted(table["category"]) == ["A", "B"]
    assert list(ops.node_output("top.result").data["category"]) == ["B"]


def _edges(doc):
    return {(edge["from"], edge["to"]): edge.get("transform") for edge in doc["edges"]}


def test_sql_node_has_one_output(source):
    ops = _loaded(source, dashboard_from_yaml(SAVED))
    spec = ops.editor.component_specs["Lumen/sql"]
    assert [port.name for port in spec.outputs] == ["result"]
    assert isinstance(ops.node_output("totals.result"), Pipeline)


def test_saved_yaml_with_four_outputs_keeps_its_values(source):
    ops = _loaded(source, dashboard_from_yaml(SAVED))

    _check_values(ops)
    assert not ops.editor._unresolved_edges


def test_saved_yaml_with_four_outputs_saves_with_one(source):
    ops = _loaded(source, dashboard_from_yaml(SAVED))

    edges = _edges(yaml.safe_load(dashboard_to_yaml(ops.editor)))
    assert edges[("totals.result", "kpi.value")] is None
    assert edges[("by_category.result", "note.table")] is None
    assert edges[("by_category.result", "top.source")] is None
    # The text's value input takes anything, so the edge says it takes the number.
    assert edges[("totals.result", "note.value")] == [{"op": "as", "type": "Number"}]
    _check_values(_loaded(source, dashboard_from_yaml(dashboard_to_yaml(ops.editor))))


def test_saved_model_with_four_outputs_keeps_its_values(source):
    doc = yaml.safe_load(SAVED)
    model = {
        "version": 4,
        "title": doc["title"],
        "items": [
            {"instance_id": name, "component_id": node["component"], "config": node.get("config", {}),
             "x": 0.0, "y": 0.0}
            for name, node in doc["nodes"].items()
        ],
        "edges": [
            {"source": edge["from"].split(".")[0], "source_port": edge["from"].split(".")[1],
             "target": edge["to"].split(".")[0], "target_port": edge["to"].split(".")[1]}
            for edge in doc["edges"]
        ],
        "tile_layout": [],
    }
    ops = _loaded(source, model)

    _check_values(ops)


def test_former_forms_read_as_they_did(source):
    ops = _loaded(source, dashboard_from_yaml(SAVED))

    assert ops.node_output("totals.value") == 35
    assert isinstance(ops.node_output("by_category.data"), pd.DataFrame)
    assert isinstance(ops.node_output("by_category.pipeline"), Pipeline)


def test_a_result_of_many_rows_refuses_a_kpi(source):
    ops = _loaded(source, dashboard_from_yaml(SAVED))
    ops.disconnect("totals.result", "kpi.value")

    with pytest.raises(Exception, match="one row and one column"):
        ops.connect("by_category.result", "kpi.value")
