"""
Dashboards saved before the view nodes shared a base load and save unchanged,
but for the SQL nodes' ``pipeline`` edges, saved under its current name ``result``.

The fixtures were saved by ``lumen.flowdash`` at the Lumen FlowDash stack
top before ``LumenViewNode`` existed: a YAML export (``flowdash: 1``) and the
stored model (version 4) of the same dashboard of source, SQL, table, filter
and Vega-Lite view nodes.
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
from panel_flowdash.settings import DashboardSettings

from lumen.flowdash import COMPONENTS, ViewNode, bind_source
from lumen.views.base import VegaLiteView

FIXTURES = Path(__file__).parent / "fixtures"


def _loaded(source, dashboard):
    editor = FlowDash(components=COMPONENTS)
    bind_source(editor, source)
    editor.import_dashboard(dashboard)
    return DashboardOps(editor)


def _view(ops, name):
    return ops.editor.node_component(ops.instance_id(name))


def _as_saved(saved, exported):
    """
    ``exported`` without the turn loading ``saved`` adds after the turns it
    kept, and without settings newer FlowDash releases added at their defaults.
    """
    turns = exported["turns"]
    assert turns[:-1] == saved["turns"]
    assert turns[-1]["summary"] == "Loaded a dashboard file."
    settings = dict(exported["settings"])
    for name in set(settings) - set(saved["settings"]):
        assert settings.pop(name) == DashboardSettings.param[name].default
    return {**exported, "turns": turns[:-1], "settings": settings}


def _renamed(saved):
    """
    ``saved`` with its SQL nodes' ``pipeline`` edges under the port's
    current name, ``result``, which is what the dashboard saves as now.
    """
    saved = json.loads(json.dumps(saved))
    if "nodes" in saved:
        sql = {name for name, node in saved["nodes"].items() if node["component"] == "Lumen/sql"}
        for edge in saved["edges"]:
            node, port = edge["from"].split(".")
            if node in sql and port == "pipeline":
                edge["from"] = f"{node}.result"
    else:
        sql = {item["instance_id"] for item in saved["items"] if item["component_id"] == "Lumen/sql"}
        for edge in saved["edges"]:
            if edge["source"] in sql and edge["source_port"] == "pipeline":
                edge["source_port"] = "result"
    return saved


def _check_views(ops):
    for name in ("chart", "points"):
        node = _view(ops, name)
        assert isinstance(node, ViewNode)
        assert node._error is None
        assert isinstance(node._object, VegaLiteView)
    assert _view(ops, "chart").debounce == 250
    assert _view(ops, "points")._object.spec["width"] == 300
    assert not [issue for issue in ops.validate() if issue.severity == "error"]


def test_saved_yaml_dashboard_loads_and_saves_unchanged(source):
    text = (FIXTURES / "saved_dashboard.yaml").read_text()
    ops = _loaded(source, dashboard_from_yaml(text))

    _check_views(ops)
    saved = yaml.safe_load(text)
    assert _as_saved(saved, yaml.safe_load(dashboard_to_yaml(ops.editor))) == _renamed(saved)
    assert saved["flowdash"] == 1


def test_saved_dashboard_model_loads_and_saves_unchanged(source):
    model = json.loads((FIXTURES / "saved_dashboard.json").read_text())
    ops = _loaded(source, model)

    _check_views(ops)
    exported = json.loads(json.dumps(ops.editor.export_dashboard(), default=str))
    assert _as_saved(model, exported) == _renamed(model)
    assert model["version"] == 4
