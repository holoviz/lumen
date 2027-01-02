"""Lightweight Vega-Lite spec helpers shared without importing lumen.ai."""
from __future__ import annotations

import logging
import re

from collections.abc import Iterable
from typing import Any

VIEW_COMPOSITION_KEYS = ("concat", "hconcat", "vconcat", "facet", "repeat")

FACET_CHANNELS = ("row", "column", "facet")

VEGALITE_SCHEMA = "https://vega.github.io/schema/vega-lite/v5.json"

# vl-convert logs Vega-Lite's spec warnings, e.g. on charts rendered to an
# image for the LLM. Without any logging set up Python prints them, so in a
# notebook they land in the cell; a configured logger still receives them.
logging.getLogger("vl_convert").addHandler(logging.NullHandler())

# A string, skipped as it is no code, or a column an expression reads: datum.name or datum['name'].
_DATUM_COLUMN = re.compile(r"""'[^']*'|"[^"]*"|(?<![\w$.])datum(?:\.([\w$]++)(?![^\x00-\x7f\s])|\[\s*(['"])([^'"]+)\2\s*\])""")

# An escape, or a slash with no value before it to divide, which starts a regular expression.
_UNREAD = re.compile(r"""\\|(?:^|[^\s\w$)\]'"])\s*/""")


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
    return list(dict.fromkeys(name for name in as_fields if isinstance(name, str)))


def miscased_columns(spec: Any, columns: Iterable[str]) -> dict[str, str]:
    """
    The names ``filter`` and ``calculate`` expressions of a Vega-Lite spec
    read that match a column only when case is ignored, with that column. None
    where another transform may have made the name, e.g. fold's ``value``.
    """
    steps: list[dict[str, Any]] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if isinstance(node.get("transform"), list):
                steps.extend(step for step in node["transform"] if isinstance(step, dict))
            node = list(node.values())
        if isinstance(node, list):
            for item in node:
                walk(item)

    def names_its_outputs(step: dict[str, Any]) -> bool:
        if step.keys() & {"filter", "calculate"}:
            return True
        entries = step.get("aggregate") or step.get("joinaggregate") or step.get("window")
        # Vega names an output without ``as`` itself, e.g. rank or mean_co2.
        return isinstance(entries, list) and all(isinstance(e, dict) and e.get("as") and isinstance(e["as"], str) for e in entries)

    walk(spec)
    if not all(map(names_its_outputs, steps)):
        return {}
    columns = set(columns)
    # The rows of a map are GeoJSON features, which have these keys. Not every
    # map can be told from its spec, so they are never taken for a column.
    known = columns | {"id", "type", "geometry", "properties", *extract_transform_as_keys(steps)}
    miscased = {}
    texts = [step.get(key) for step in steps for key in ("filter", "calculate")]
    # The list grows as it is read: a filter can nest others under and, or and not.
    for text in texts:
        if isinstance(text, dict):
            texts.extend(text.get(key) for key in ("and", "or", "not"))
        elif isinstance(text, list):
            texts.extend(text)
        elif isinstance(text, str) and not _UNREAD.search(text):
            read = {name or quoted for name, _, quoted in _DATUM_COLUMN.findall(text)} - {""}
            for name in read - known:
                found = [column for column in known if str(column).lower() == name.lower()]
                # An expression reading both names allows for either.
                if len(found) == 1 and found[0] in columns - read:
                    miscased[name] = found[0]
    return miscased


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
