"""Lightweight Vega-Lite spec helpers shared without importing lumen.ai."""
from __future__ import annotations

import logging

from typing import Any

VIEW_COMPOSITION_KEYS = ("concat", "hconcat", "vconcat", "facet", "repeat")

FACET_CHANNELS = ("row", "column", "facet")

VEGALITE_SCHEMA = "https://vega.github.io/schema/vega-lite/v5.json"

# vl-convert logs Vega-Lite's spec warnings, e.g. on charts rendered to an
# image for the LLM. Without any logging set up Python prints them, so in a
# notebook they land in the cell; a configured logger still receives them.
logging.getLogger("vl_convert").addHandler(logging.NullHandler())


def is_compound_vegalite(spec: dict[str, Any]) -> bool:
    """
    Whether a Vega-Lite spec lays out several views, by view composition or
    by a row, column or facet encoding channel (on the spec or one of its
    layers). Vega-Lite cannot size such a chart to its container: a
    ``"container"`` width or height applies to each cell.
    """
    if any(key in spec for key in VIEW_COMPOSITION_KEYS):
        return True
    views = [spec, *(layer for layer in spec.get("layer") or [] if isinstance(layer, dict))]
    return any(
        isinstance(view.get("encoding"), dict) and any(channel in view["encoding"] for channel in FACET_CHANNELS)
        for view in views
    )


def prepare_vegalite_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """
    Make ``spec`` a Vega-Lite spec Lumen renders, in place: drop the view
    wrapper's keys, add ``$schema`` and size it to its container, except a
    compound chart, whose top-level width and height would size each cell.
    """
    for key in ("sizing_mode", "min_height", "type"):
        spec.pop(key, None)
    spec.setdefault("$schema", VEGALITE_SCHEMA)
    if is_compound_vegalite(spec):
        spec.pop("width", None)
        spec.pop("height", None)
    else:
        spec.setdefault("width", "container")
        spec.setdefault("height", "container")
    return spec


def vegalite_field_references(spec: Any) -> set[str]:
    """Return column references in a Vega-Lite spec, excluding inline data."""
    refs: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, val in node.items():
                # Inline records can have a literal column named "field".
                if key in ("data", "datasets"):
                    continue
                if key == "field" and isinstance(val, str):
                    refs.add(val)
                else:
                    walk(val)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(spec)
    return refs


def extract_transform_as_keys(transforms: list[dict[str, Any]]) -> list[str]:
    """Return deduplicated ``as`` field names introduced by Vega-Lite transforms."""
    as_fields: list[str] = []
    for transform in transforms:
        if not isinstance(transform, dict):
            continue
        if "as" in transform:
            if isinstance(transform["as"], list):
                as_fields.extend(transform["as"])
            elif isinstance(transform["as"], str):
                as_fields.append(transform["as"])
        for key in ("aggregate", "joinaggregate", "window"):
            entries = transform.get(key)
            if isinstance(entries, list):
                for entry in entries:
                    if isinstance(entry, dict) and "as" in entry:
                        as_fields.append(entry["as"])
    return list(dict.fromkeys(as_fields))


def supplies_geometry(data: dict[str, Any]) -> bool:
    """Whether a data definition yields features a geoshape can draw."""
    fmt = data.get("format") or {}
    return fmt.get("type") in ("topojson", "geojson") or fmt.get("property") == "features"


def check_geoshape_data(node: Any, inherited: dict[str, Any] | None = None) -> None:
    """Raise if any geoshape mark resolves to data that carries no geometry."""
    if isinstance(node, list):
        for item in node:
            check_geoshape_data(item, inherited)
        return
    if not isinstance(node, dict):
        return

    data = node.get("data", inherited)
    mark = node.get("mark")
    mark_type = mark.get("type") if isinstance(mark, dict) else mark
    if mark_type == "geoshape" and isinstance(data, dict) and not supplies_geometry(data):
        raise RuntimeError(
            "A geoshape mark draws the geometry found in `data`, but `data` here is the "
            "table, which carries no geometry, so the map renders empty. Either set `data` "
            "to the boundary topojson/geojson and pull the table's columns in with a "
            "`transform.lookup` whose `from.data` names the table, or omit `data` entirely "
            "when the table has its own geometry column."
        )

    for key, value in node.items():
        if key != "data":
            check_geoshape_data(value, data)


def validate_vegalite_spec(spec: dict[str, Any]) -> None:
    """Validate a Vega-Lite spec with vl-convert and check geoshape data bindings."""
    import vl_convert as vlc

    try:
        vlc.vegalite_to_vega(spec)
    except ValueError as exc:
        msg = str(exc)
        if "\n    at Nc." in msg:
            msg = msg[: msg.index("\n    at Nc.")]
        raise RuntimeError(msg) from exc

    check_geoshape_data(spec)
