"""
Lumen's dashboards draw charts, tables, maps and grids with panel-flowdash's
built-in spec views (``Views/VegaLite``, ``Views/Table``, ``Views/DeckGL``
and ``Views/Grid``). A Lumen ``Pipeline`` is a ``Queryable``, so a view
pushes the dashboard's global filters and its row limit into the pipeline's
query and fetches only the columns its spec reads.

Dashboards saved while Lumen drew these with view nodes of its own name them
``Lumen/view``, ``Lumen/table_view`` and ``Lumen/deckgl``, with the input
``pipeline``. ``alias_former_views`` declares those as former names of the
built-in views, so such a dashboard loads with the built-in views and saves
under their ids; the configs are the same.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from panel_flowdash.views import (
    DECKGL_ID, DEFAULT_ROW_LIMIT, GRID_ID, TABLE_ID as TABLE_VIEW_ID,
    VEGALITE_ID as VIEW_ID, DeckGL, Grid, SpecView, Table, VegaLite,
    check_deckgl, check_grid, check_table, deckgl_fields, grid_fields,
    register_chart_design_hook, table_fields,
)

# The ids Lumen's own view nodes had, and the built-in views that replaced them.
FORMER_VIEW_IDS = {
    "Lumen/view": VIEW_ID,
    "Lumen/table_view": TABLE_VIEW_ID,
    "Lumen/deckgl": DECKGL_ID,
}

# The former name of the views' data input.
FORMER_INPUT = "pipeline"

# How many rows a view draws at most, the row ceiling of Lumen's queries.
VIEW_ROW_LIMIT = DEFAULT_ROW_LIMIT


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


def current_view_id(component: Any) -> Any:
    """The current id of a view ``component`` a saved dashboard may name by its former Lumen id."""
    return FORMER_VIEW_IDS.get(component, component) if isinstance(component, str) else component


def view_kind(component: Any) -> ViewKind | None:
    """The built-in view of ``component``, by its current or former id, or None for any other component."""
    return VIEW_KINDS.get(current_view_id(component))


def view_fields(component: Any) -> Callable[[Any], set[str]] | None:
    """How the view ``component`` reads columns from its spec, or None if it is no view."""
    kind = view_kind(component)
    return None if kind is None else kind.spec_fields


def views_read_pipelines() -> bool:
    """
    Whether FlowDash hands a view connected to a Lumen pipeline the pipeline
    itself, so the view's filters, columns and row limit become part of the
    query. A panel-flowdash whose converters take the first one that reaches
    a supertype of an input's type gives it the pipeline's rows instead,
    fetched up to the row ceiling and filtered after the fetch.
    """
    from panel_flowdash.port_types import conversion

    from .nodes import PIPELINE_TYPE

    chain = conversion(PIPELINE_TYPE, "Queryable")
    return chain == [] or (chain is not None and len(chain) == 1 and chain[0].target == "queryable")


def capped_bars(spec: dict[str, Any], frame: Any) -> tuple[dict[str, Any], Any]:
    """
    A chart design hook drawing at most ``TOP_CATEGORIES`` bars of a measure
    that does not add up, e.g. a mean: the first ones in the chart's sort
    order, saying how many more are not shown. FlowDash already folds a count
    or sum into one bar of the rest, leaving few enough bars for this to keep.
    """
    import narwhals as nw

    from .chart_design import top_categories

    rows = frame.to_pandas()
    capped, kept = top_categories(spec, rows)
    if capped is spec:
        return spec, frame
    return capped, nw.from_native(kept.reset_index(drop=True))


def register_chart_hooks() -> None:
    """Add Lumen's chart design to FlowDash's charts. Running it again changes nothing."""
    register_chart_design_hook(capped_bars)


def alias_former_views() -> None:
    """
    Declare Lumen's former view ids and their ``pipeline`` input as aliases
    of the built-in views, so dashboards saved with them load and save under
    the built-in ids. Running it again changes nothing.
    """
    for former, current in FORMER_VIEW_IDS.items():
        metadata = VIEW_KINDS[current].cls.__panel_app_metadata__
        if former not in metadata.aliases:
            metadata.aliases.append(former)
        metadata.port_aliases.setdefault(FORMER_INPUT, "data")


__all__ = [
    "DECKGL_ID",
    "FORMER_INPUT",
    "FORMER_VIEW_IDS",
    "GRID_ID",
    "TABLE_VIEW_ID",
    "VIEW_ID",
    "VIEW_KINDS",
    "VIEW_ROW_LIMIT",
    "ViewKind",
    "alias_former_views",
    "capped_bars",
    "current_view_id",
    "register_chart_hooks",
    "view_fields",
    "view_kind",
    "views_read_pipelines",
]
