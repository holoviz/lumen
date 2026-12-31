"""
Dashboards saved before the view nodes shared a base load and save unchanged,
but for the SQL nodes' ``pipeline`` edges, saved under its current name
``result``, and the Lumen view nodes, which Lumen rewrites to FlowDash's
built-in views with their ``pipeline`` input under its current name
``data`` when it loads them.

The fixtures were saved by ``lumen.flowdash`` at the Lumen FlowDash stack
top before ``LumenViewNode`` existed: a YAML export (``flowdash: 1``) and the
stored model (version 4) of the same dashboard of source, SQL, table, filter
and Vega-Lite view nodes.
"""
import json
import sqlite3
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
from panel_flowdash.asset_store import AssetModel, AssetStore
from panel_flowdash.json_store import JSONFolderAssetStore
from panel_flowdash.settings import DashboardSettings
from panel_flowdash.views import Table, VegaLite

from lumen.flowdash import (
    COMPONENTS, TABLE_VIEW_ID, VIEW_ID, bind_source, current_views,
    migrate_former_views,
)
from lumen.flowdash.views import FORMER_VIEW_IDS, _current_model

FIXTURES = Path(__file__).parent / "fixtures"


def _loaded(source, dashboard):
    editor = FlowDash(components=COMPONENTS)
    bind_source(editor, source)
    editor.import_dashboard(current_views(dashboard))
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


def _stored(store):
    """The LUAD demo's dashboards, report and chats and the fraud demo's dashboards, saved in ``store``."""
    for asset in json.loads((FIXTURES / "luad_dashboards.json").read_text()):
        store.save_asset(AssetModel.from_dict({"version": 4, **asset, "user_id": "luad"}))
    for name, doc in json.loads((FIXTURES / "fraud_dashboards.json").read_text()).items():
        store.save_asset(AssetModel.from_dict({**dashboard_from_yaml(yaml.safe_dump(doc)), "asset_id": name, "user_id": "fraud"}))
    return {model.asset_id: model.to_dict() for model in store.all_assets()}


def _former(model):
    return {item["instance_id"] for item in model["items"] if item["component_id"] in FORMER_VIEW_IDS}


def _dated(path):
    """``path``'s SQLite store, with its assets last updated on different days."""
    store = AssetStore(str(path))
    asset_ids = [model.asset_id for model in store.all_assets()]
    with sqlite3.connect(path) as conn:
        conn.executemany(
            "UPDATE assets SET updated_at = ? WHERE asset_id = ?",
            [(f"2026-11-{day:02d} 12:00:00", asset_id) for day, asset_id in enumerate(asset_ids, start=1)],
        )
    return AssetStore(str(path))


def test_a_store_saves_its_former_views_as_flowdash_views(tmp_path):
    _stored(AssetStore(str(tmp_path / "dashboards.db")))
    store = _dated(tmp_path / "dashboards.db")
    before = {model.asset_id: model.to_dict() for model in store.all_assets()}
    dates = {model.asset_id: (model.created_at, model.updated_at) for model in store.all_assets()}
    former = {asset_id: views for asset_id, model in before.items() if (views := _former(model))}
    assert len(former) > 1 and any(model.get("kind") == "chat" for model in before.values())

    assert migrate_former_views(store) == len(former)

    after = {model.asset_id: model.to_dict() for model in store.all_assets()}
    assert list(after) == list(before)
    assert {model.asset_id: (model.created_at, model.updated_at) for model in store.all_assets()} == dates
    for asset_id, model in before.items():
        views = former.get(asset_id, set())
        saved = {item["instance_id"]: item for item in after[asset_id]["items"]}
        for item in model["items"]:
            current = FORMER_VIEW_IDS[item["component_id"]] if item["instance_id"] in views else item["component_id"]
            assert saved[item["instance_id"]] == {**item, "component_id": current}
        assert after[asset_id]["edges"] == [
            {**edge, "target_port": "data"} if edge["target"] in views and edge["target_port"] == "pipeline" else edge
            for edge in model["edges"]
        ]
    assert migrate_former_views(store) == 0


def test_a_stored_luad_dashboard_loads_its_former_views_as_flowdash_views(tmp_path):
    store = AssetStore(str(tmp_path / "dashboards.db"))
    # Named rather than taken from the store's recency order: ``updated_at``
    # has one-second resolution, so which asset comes first depends on how
    # long saving the fixtures took.
    asset_id = "cell-atlas"
    model = _stored(store)[asset_id]
    assert model.get("kind", "dashboard") == "dashboard" and _former(model)
    views = {item["instance_id"]: item["component_id"] for item in model["items"] if item["instance_id"] in _former(model)}
    migrate_former_views(store)

    editor = FlowDash(components=COMPONENTS, notifications=False)
    try:
        editor.import_dashboard(store.get_asset(asset_id).to_dict())
        for name, former in views.items():
            assert isinstance(editor.node_component(name), {VIEW_ID: VegaLite, TABLE_VIEW_ID: Table}[FORMER_VIEW_IDS[former]])
        assert sorted((e["source"], e["target"]) for e in editor.export_dashboard()["edges"] if e["target"] in views) == sorted(
            (e["source"], e["target"]) for e in model["edges"] if e["target"] in views
        )
    finally:
        editor.dispose()


def _former_dashboard(asset_id):
    return AssetModel.from_dict({**dashboard_from_yaml(yaml.safe_dump({"flowdash": 1, "nodes": {
        "totals": {"component": "Lumen/sql", "config": {"sql": "SELECT 1 AS x"}},
        "chart": {"component": "Lumen/view", "config": {"spec": {"mark": "bar"}}},
    }, "edges": [{"from": "totals.result", "to": "chart.pipeline"}]})), "asset_id": asset_id, "user_id": "luad"})


def test_a_read_only_store_keeps_its_former_views(tmp_path):
    JSONFolderAssetStore(tmp_path).save_asset(_former_dashboard("sales"))
    text = (tmp_path / "sales.json").read_text()

    assert migrate_former_views(JSONFolderAssetStore(tmp_path, read_only=True)) == 0
    assert (tmp_path / "sales.json").read_text() == text


def _version(revision, nodes):
    doc = {"flowdash": 1, "nodes": {
        "totals": {"component": "Lumen/sql", "config": {"sql": "SELECT 1 AS x"}},
        **{name: {"component": component, "config": {}} for name, component in nodes.items()},
    }, "edges": [{"from": "totals.result", "to": f"{name}.pipeline"} for name in nodes]}
    return {"type": "ARTIFACT_PUBLISHED", "artifact_id": "dashboard:sales", "value": f"# revision: {revision}\n{yaml.safe_dump(doc, sort_keys=False)}", "metadata": {"version_id": revision, "revision": revision}}


@pytest.mark.parametrize("current", [False, True], ids=["former", "current"])
def test_a_store_rewrites_the_former_views_in_its_edit_history(tmp_path, current):
    store = AssetStore(str(tmp_path / "dashboards.db"))
    model = _former_dashboard("sales")
    store.save_asset(_current_model(model) if current else model)
    other = {"type": "ARTIFACT_PUBLISHED", "artifact_id": "dashboard:sales", "value": "# revision: 0a\nnot: [yaml", "metadata": {}}
    records = [{"flowdash_history": 1}, _version("1a", {"chart": "Lumen/view"}), other, _version("2b", {"chart": "Lumen/view", "rows": "Lumen/table_view"})]
    for record in records:
        store.append_history("sales", record)

    migrate_former_views(store)

    history = store.load_history("sales")
    assert history[:1] == records[:1] and history[2] == other
    for record, expected in zip(history[1::2], [{"chart": VIEW_ID}, {"chart": VIEW_ID, "rows": TABLE_VIEW_ID}], strict=True):
        header, _, text = record["value"].partition("\n")
        assert header == f"# revision: {record['metadata']['revision']}"
        doc = dashboard_from_yaml(text)
        assert {item["instance_id"]: item["component_id"] for item in doc["items"]} == {"totals": "Lumen/sql", **expected}
        assert {(edge["target"], edge["target_port"]) for edge in doc["edges"]} == {(name, "data") for name in expected}
    assert migrate_former_views(store) == 0
    assert store.load_history("sales") == history


def test_a_yaml_dashboard_names_flowdash_views_once_loaded():
    doc = {"flowdash": 1, "nodes": {
        "totals": {"component": "Lumen/sql", "config": {"sql": "SELECT 1 AS x"}},
        "chart": {"component": "Lumen/view", "config": {"spec": {"mark": "bar"}}},
        "map": {"component": "Lumen/deckgl", "config": {}},
    }, "edges": [
        {"from": "totals.pipeline", "to": "chart.pipeline"},
        {"from": "totals.pipeline", "to": "map.pipeline"},
        {"from": "chart.selection", "to": "map.filter_selection"},
    ]}

    current = current_views(doc)

    assert {name: node["component"] for name, node in current["nodes"].items()} == {
        "totals": "Lumen/sql", "chart": VIEW_ID, "map": FORMER_VIEW_IDS["Lumen/deckgl"]}
    assert current["edges"] == [
        {"from": "totals.pipeline", "to": "chart.data"},
        {"from": "totals.pipeline", "to": "map.data"},
        {"from": "chart.selection", "to": "map.filter_selection"},
    ]
    assert doc["nodes"]["chart"]["component"] == "Lumen/view"
    unchanged = {"flowdash": 1, "nodes": {"totals": {"component": "Lumen/sql"}}, "edges": []}
    assert current_views(unchanged) is unchanged
