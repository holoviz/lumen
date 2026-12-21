"""
Dashboards saved before the view nodes shared a base load and save unchanged,
but for the SQL nodes' ``pipeline`` edges, saved under its current name
``result``, and the Lumen view nodes, saved as FlowDash's built-in views
with their ``pipeline`` input under its current name ``data``.

The fixtures were saved by ``lumen.flowdash`` at the Lumen FlowDash stack
top before ``LumenViewNode`` existed: a YAML export (``flowdash: 1``) and the
stored model (version 4) of the same dashboard of source, SQL, table, filter
and Vega-Lite view nodes.
"""
import json
import uuid

from pathlib import Path

import panel as pn
import pytest
import yaml

pytest.importorskip("duckdb")

from panel_flowdash import FlowDash
from panel_flowdash.agent import (
    DashboardOps, dashboard_from_yaml, dashboard_to_yaml,
)
from panel_flowdash.settings import DashboardSettings
from panel_flowdash.views import VegaLite

from lumen.flowdash import COMPONENTS, FORMER_VIEW_IDS, bind_source

FIXTURES = Path(__file__).parent / "fixtures"


def _loaded(source, dashboard):
    editor = FlowDash(components=COMPONENTS)
    bind_source(editor, source)
    editor.import_dashboard(dashboard)
    return DashboardOps(editor)


def _view(ops, name):
    return ops.editor.node_component(ops.instance_id(name))


def _pop_minted_uid(saved_node, node, minted):
    copy = dict(node)
    if "uid" not in (saved_node or {}) and "uid" in copy:
        uid = copy.pop("uid")
        assert isinstance(uid, str) and uuid.UUID(uid).version == 4
        minted.append(uid)
    return copy


def _without_minted_uids(saved, exported):
    """
    Drop UUIDv4 ``uid``s FlowDash adds on load for saved fixtures that predate
    stable node uids (panel-flowdash#505), asserting that if any uid is minted,
    every node lacking a saved uid gets a valid, unique UUIDv4.
    """
    minted = []
    if "nodes" in exported:
        saved_nodes = saved.get("nodes") or {}
        expected_without_uid = sum("uid" not in (saved_nodes.get(name) or {}) for name in exported["nodes"])
        nodes = {
            name: _pop_minted_uid(saved_nodes.get(name), node, minted)
            for name, node in exported["nodes"].items()
        }
        result = {**exported, "nodes": nodes}
    else:
        saved_items = {item["instance_id"]: item for item in saved.get("items") or ()}
        expected_without_uid = sum(
            "uid" not in (saved_items.get(item["instance_id"]) or {}) for item in exported["items"]
        )
        items = [
            _pop_minted_uid(saved_items.get(item["instance_id"]), item, minted)
            for item in exported["items"]
        ]
        result = {**exported, "items": items}
    if minted:
        assert len(minted) == expected_without_uid
        assert len(set(minted)) == len(minted)
    return result


def _without_default_breakpoints(saved, exported):
    """
    ``exported`` with the grid's default breakpoints dropped where ``saved``
    has none, which means the defaults: FlowDash writes them out once the
    grid has applied them, depending on whether it was shown.
    """
    if "layout" in exported:
        saved_layout, layout = saved.get("layout") or {}, dict(exported["layout"])
    else:
        saved_layout, layout = saved, dict(exported)
    if not saved_layout.get("breakpoints") and layout.get("breakpoints") == FlowDash.param.breakpoints.default:
        if "breakpoints" in saved_layout:
            layout["breakpoints"] = saved_layout["breakpoints"]
        else:
            del layout["breakpoints"]
    return {**exported, "layout": layout} if "layout" in exported else layout


def _as_saved(saved, exported):
    """
    ``exported`` without the turn loading ``saved`` adds after the turns it
    kept, without settings newer FlowDash releases added at their defaults,
    without per-node ``uid``s minted on load for pre-uid fixtures, and with
    the default breakpoints only where ``saved`` has them.
    """
    turns = exported["turns"]
    assert turns[:-1] == saved["turns"]
    assert turns[-1]["summary"] == "Loaded a dashboard file."
    settings = dict(exported["settings"])
    for name in set(settings) - set(saved["settings"]):
        assert settings.pop(name) == DashboardSettings.param[name].default
    exported = _without_default_breakpoints(saved, exported)
    return _without_minted_uids(saved, {**exported, "turns": turns[:-1], "settings": settings})


def _renamed(saved):
    """
    ``saved`` with its SQL nodes' ``pipeline`` edges under the port's
    current name, ``result``, and its Lumen view nodes under the ids of
    FlowDash's built-in views, their ``pipeline`` input named ``data``,
    which is what the dashboard saves as now.
    """
    saved = json.loads(json.dumps(saved))
    if "nodes" in saved:
        sql = {name for name, node in saved["nodes"].items() if node["component"] == "Lumen/sql"}
        views = {name for name, node in saved["nodes"].items() if node["component"] in FORMER_VIEW_IDS}
        for node in saved["nodes"].values():
            node["component"] = FORMER_VIEW_IDS.get(node["component"], node["component"])
        for edge in saved["edges"]:
            node, port = edge["from"].split(".")
            if node in sql and port == "pipeline":
                edge["from"] = f"{node}.result"
            node, port = edge["to"].split(".")
            if node in views and port == "pipeline":
                edge["to"] = f"{node}.data"
    else:
        sql = {item["instance_id"] for item in saved["items"] if item["component_id"] == "Lumen/sql"}
        views = {item["instance_id"] for item in saved["items"] if item["component_id"] in FORMER_VIEW_IDS}
        for item in saved["items"]:
            item["component_id"] = FORMER_VIEW_IDS.get(item["component_id"], item["component_id"])
        for edge in saved["edges"]:
            if edge["source"] in sql and edge["source_port"] == "pipeline":
                edge["source_port"] = "result"
            if edge["target"] in views and edge["target_port"] == "pipeline":
                edge["target_port"] = "data"
    return saved


def _check_views(ops):
    for name in ("chart", "points"):
        node = _view(ops, name)
        assert isinstance(node, VegaLite)
        assert not node._error
        assert isinstance(node._rendered, pn.ui.Vega)
    assert _view(ops, "chart").debounce == 250
    assert _view(ops, "points")._export_spec["width"] == 300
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
