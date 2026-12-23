"""
Lumen's dashboards draw charts, tables, maps and grids with panel-flowdash's
built-in spec views (``Views/VegaLite``, ``Views/Table``, ``Views/DeckGL``
and ``Views/Grid``). A Lumen ``Pipeline`` is a ``Queryable``, so a view
pushes the dashboard's global filters and its row limit into the pipeline's
query and fetches only the columns its spec reads.

Dashboards saved while Lumen drew these with view nodes of its own name them
``Lumen/view``, ``Lumen/table_view`` and ``Lumen/deckgl``, with the input
``pipeline``. ``current_views`` rewrites such a dashboard, and
``migrate_former_views`` the dashboards, reports and chats of a store, to the
built-in views and their ``data`` input; the configs are the same.
"""
from __future__ import annotations

import logging

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from panel_flowdash.views import (
    DECKGL_ID, GRID_ID, TABLE_ID as TABLE_VIEW_ID, VEGALITE_ID as VIEW_ID,
    DeckGL, Grid, SpecView, Table, VegaLite, check_deckgl, check_grid,
    check_table, deckgl_fields, grid_fields, register_chart_design_hook,
    table_fields,
)

logger = logging.getLogger(__name__)

# The ids Lumen's own view nodes had, and the built-in views that replaced them.
FORMER_VIEW_IDS = {
    "Lumen/view": VIEW_ID,
    "Lumen/table_view": TABLE_VIEW_ID,
    "Lumen/deckgl": DECKGL_ID,
}

# The former name of the views' data input, and its current name.
FORMER_INPUT = "pipeline"
VIEW_INPUT = "data"


def _check_chart(spec: dict[str, Any], columns: list[str]) -> dict[str, Any]:
    from .checks import check_chart

    return check_chart(spec, columns)


def _chart_fields(spec: Any) -> set[str]:
    from .contracts import spec_fields

    return spec_fields(spec)


@dataclass
class ViewKind:
    """
    What Lumen's checks and the agent know of a built-in view: its class,
    the kind of view it draws, how its spec is checked against a pipeline's
    columns before it is placed (``ValueError`` saying what to fix) and the
    columns its spec reads. A chart is checked against the Vega-Lite schema
    too, and its fields include those a selection projects.
    """

    cls: type[SpecView]
    view_type: str
    check_spec: Callable[[dict[str, Any], list[str]], dict[str, Any]]
    spec_fields: Callable[[Any], set[str]]


VIEW_KINDS = {
    VIEW_ID: ViewKind(VegaLite, "vegalite", _check_chart, _chart_fields),
    TABLE_VIEW_ID: ViewKind(Table, "table", check_table, table_fields),
    DECKGL_ID: ViewKind(DeckGL, "deckgl", check_deckgl, deckgl_fields),
    GRID_ID: ViewKind(Grid, "grid", check_grid, grid_fields),
}


def view_kind(component: Any) -> ViewKind | None:
    """The built-in view of ``component``, or None for any other component."""
    return VIEW_KINDS.get(component) if isinstance(component, str) else None


def view_fields(component: Any) -> Callable[[Any], set[str]] | None:
    """How the view ``component`` reads columns from its spec, or None if it is no view."""
    kind = view_kind(component)
    return None if kind is None else kind.spec_fields


def capped_bars(spec: dict[str, Any], frame: Any) -> tuple[dict[str, Any], Any]:
    """
    A chart design hook drawing at most ``TOP_CATEGORIES`` bars of a measure
    that does not add up, e.g. a mean: the first ones in the chart's sort
    order, saying how many more are not shown. FlowDash already folds a count
    or sum into one bar of the rest, leaving few enough bars for this to keep.
    """
    import narwhals as nw

    from .chart_design import may_cap_bars, top_categories

    if not may_cap_bars(spec):
        return spec, frame
    rows = frame.to_pandas()
    capped, kept = top_categories(spec, rows)
    if capped is spec:
        return spec, frame
    return capped, nw.from_native(kept.reset_index(drop=True))


def register_chart_hooks() -> None:
    """Add Lumen's chart design to FlowDash's charts. Running it again changes nothing."""
    register_chart_design_hook(capped_bars)


def current_views(doc: Any) -> Any:
    """
    The dashboard ``doc``, in FlowDash's model (``items``) or YAML
    (``nodes``) form, with its former Lumen view nodes under the ids of the
    built-in views and their ``pipeline`` edges on the views' ``data``
    input. ``doc`` itself when it names no former view; anything that is
    not such a dashboard is returned as it is.
    """
    if not isinstance(doc, dict) or not isinstance(edges := doc.get("edges", []), list):
        return doc
    if isinstance(items := doc.get("items"), list):
        views = {
            item.get("instance_id") for item in items
            if isinstance(item, dict) and item.get("component_id") in FORMER_VIEW_IDS
        }
        if not views:
            return doc
        items = [
            {**item, "component_id": FORMER_VIEW_IDS[item["component_id"]]}
            if isinstance(item, dict) and item.get("instance_id") in views else item
            for item in items
        ]
        edges = [
            {**edge, "target_port": VIEW_INPUT}
            if isinstance(edge, dict) and edge.get("target") in views and edge.get("target_port") == FORMER_INPUT
            else edge
            for edge in edges
        ]
        return {**doc, "items": items, "edges": edges}
    if isinstance(nodes := doc.get("nodes"), dict):
        views = {
            name for name, node in nodes.items()
            if isinstance(node, dict) and node.get("component") in FORMER_VIEW_IDS
        }
        if not views:
            return doc
        nodes = {
            name: {**node, "component": FORMER_VIEW_IDS[node["component"]]} if name in views else node
            for name, node in nodes.items()
        }
        former = {f"{name}.{FORMER_INPUT}": f"{name}.{VIEW_INPUT}" for name in views}
        edges = [
            {**edge, "to": former[edge["to"]]}
            if isinstance(edge, dict) and isinstance(edge.get("to"), str) and edge["to"] in former else edge
            for edge in edges
        ]
        return {**doc, "nodes": nodes, "edges": edges}
    return doc


def _current_model(model: Any) -> Any:
    """The stored ``model`` with its former view nodes rewritten, or ``model`` itself if it has none."""
    nodes = model.nodes()
    views = {item.instance_id for item in nodes if item.component_id in FORMER_VIEW_IDS}
    if not views:
        return model
    items = [
        replace(item, component_id=FORMER_VIEW_IDS[item.component_id]) if item.instance_id in views else item
        for item in nodes
    ]
    edges = [
        replace(edge, target_port=VIEW_INPUT)
        if edge.target in views and edge.target_port == FORMER_INPUT else edge
        for edge in model.all_edges()
    ]
    # Store listings may share their models, so the rewrite goes on a copy.
    updated = replace(model)
    updated.replace_nodes(items, edges)
    return updated


def migrate_former_views(store: Any) -> int:
    """
    Save every dashboard, report and chat of ``store`` that names a former
    Lumen view with the built-in views instead, and return how many it
    saved. The saved format stays the same. A read-only store is left as it
    is, and so is an asset another writer saved since it was read.
    """
    from panel_flowdash.asset_store import AssetConflictError

    if store is None or getattr(store, "read_only", False):
        return 0
    try:
        models = store.all_assets()
    except Exception:
        logger.exception("Could not list the assets to rewrite former Lumen views in")
        return 0
    count = 0
    # Oldest first, so assets saved at once keep their order.
    for model in reversed(models):
        updated = _current_model(model)
        if updated is model:
            continue
        try:
            store.save_asset(updated)
        except (AssetConflictError, PermissionError):
            continue
        except Exception:
            logger.exception("Could not rewrite the former Lumen views of asset %r", model.asset_id)
            continue
        count += 1
    if count:
        logger.info("Rewrote former Lumen views in %d assets", count)
    return count


__all__ = [
    "DECKGL_ID",
    "FORMER_VIEW_IDS",
    "GRID_ID",
    "TABLE_VIEW_ID",
    "VIEW_ID",
    "VIEW_KINDS",
    "ViewKind",
    "capped_bars",
    "current_views",
    "migrate_former_views",
    "register_chart_hooks",
    "view_fields",
    "view_kind",
]
