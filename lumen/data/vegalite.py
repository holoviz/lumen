"""
Vega-Lite spec helpers shared by FlowDash and Lumen AI: field references,
compound-chart detection, validation and normalization. They need no LLM and
no UI.
"""
from __future__ import annotations

import logging
import re

from typing import Any, Literal

from ..config import dump_yaml

# vl-convert logs Vega-Lite's spec warnings; without any logging set up Python
# would print them, so in a notebook they land in the cell.
logging.getLogger("vl_convert").addHandler(logging.NullHandler())


def extract_as_keys(transforms: list[dict]) -> list[str]:
    """
    Extracts all 'as' field names from a list of Vega-Lite transform definitions.

    Parameters
    ----------
    transforms : list[dict]
        A list of Vega-Lite transform objects.

    Returns
    -------
    list[str]
        A list of field names from 'as' keys (flattened, deduplicated).
    """
    as_fields = []
    for t in transforms:
        # Top-level 'as'
        if "as" in t:
            if isinstance(t["as"], list):
                as_fields.extend(t["as"])
            elif isinstance(t["as"], str):
                as_fields.append(t["as"])
        for key in ("aggregate", "joinaggregate", "window"):
            if key in t and isinstance(t[key], list):
                for entry in t[key]:
                    if "as" in entry:
                        as_fields.append(entry["as"])

    return list(dict.fromkeys(as_fields))


def _supplies_geometry(data: dict) -> bool:
    """Whether a data definition yields features a geoshape can draw."""
    fmt = data.get("format") or {}
    return fmt.get("type") in ("topojson", "geojson") or fmt.get("property") == "features"

def check_geoshape_data(node: Any, inherited: dict | None = None) -> None:
    """Raise if any geoshape mark resolves to data that carries no geometry.

    Such a spec compiles cleanly and then draws nothing at all, so the only
    symptom is an empty canvas; raising turns that silence into an error the
    agent can retry against. Layers inherit their parent's ``data`` when they
    declare none, so the check follows the same scoping rather than looking
    only at the top level. A spec with no ``data`` anywhere is the valid case
    where the table's own geometry is injected at render time.
    """
    if isinstance(node, list):
        for item in node:
            check_geoshape_data(item, inherited)
        return
    if not isinstance(node, dict):
        return

    data = node.get("data", inherited)
    mark = node.get("mark")
    mark_type = mark.get("type") if isinstance(mark, dict) else mark
    if mark_type == "geoshape" and isinstance(data, dict) and not _supplies_geometry(data):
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


def validate_vegalite_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """
    Compile ``spec`` (or the ``spec`` it wraps) with vl-convert and check its
    geoshape marks, raising ``RuntimeError`` with the reason when it is invalid.
    """
    import vl_convert as vlc

    if "spec" in spec:
        spec = spec["spec"]
    try:
        vlc.vegalite_to_vega(spec)
    except ValueError as e:
        msg = str(e)
        if '\n    at Nc.' in msg:
            msg = msg[:msg.index('\n    at Nc.')]
        raise RuntimeError(msg) from e

    check_geoshape_data(spec)
    return spec


def _spec_field_references(
    spec: Any, kind: Literal['vega-lite', 'deckgl']
) -> set[str]:
    """Column names a generated view ``spec`` references, so the gridded subset
    can keep the dims a spec actually plots (an axis, color, ...) and collapse
    the rest. The two grammars reference columns differently, so the caller
    states which it is: a Vega-Lite spec names columns in encoding ``field``
    values, a deck.gl spec in ``@@=`` accessor expressions.
    """
    refs: set[str] = set()

    def walk(node):
        if isinstance(node, dict):
            for key, val in node.items():
                if kind == 'vega-lite' and key == 'field' and isinstance(val, str):
                    refs.add(val)
                elif kind == 'deckgl' and isinstance(val, str) and val.startswith('@@='):
                    refs.update(re.findall(r'[A-Za-z_]\w*', val))
                else:
                    walk(val)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(spec)
    return refs


# Vega-lite zoomable map configuration
VEGA_ZOOMABLE_MAP_ITEMS = {
    "params": [
        {"name": "tx", "update": "width / 2"},
        {"name": "ty", "update": "height / 2"},
        {
            "name": "scale",
            "value": 300,
            "on": [{"events": {"type": "wheel", "consume": True}, "update": "clamp(scale * pow(1.003, -event.deltaY * pow(16, event.deltaMode)), 150, 50000)"}],
        },
        {"name": "angles", "value": [0, 0], "on": [{"events": "pointerdown", "update": "[rotateX, centerY]"}]},
        {"name": "cloned", "value": None, "on": [{"events": "pointerdown", "update": "copy('projection')"}]},
        {"name": "start", "value": None, "on": [{"events": "pointerdown", "update": "invert(cloned, xy())"}]},
        {"name": "drag", "value": None, "on": [{"events": "[pointerdown, window:pointerup] > window:pointermove", "update": "invert(cloned, xy())"}]},
        {"name": "delta", "value": None, "on": [{"events": {"signal": "drag"}, "update": "[drag[0] - start[0], start[1] - drag[1]]"}]},
        {"name": "rotateX", "value": -240, "on": [{"events": {"signal": "delta"}, "update": "angles[0] + delta[0]"}]},
        {"name": "centerY", "value": 40, "on": [{"events": {"signal": "delta"}, "update": "clamp(angles[1] + delta[1], -60, 60)"}]},
    ],
    "projection": {
        "scale": {"signal": "scale"},
        "rotate": [{"signal": "rotateX"}, 0, 0],
        "center": [0, {"signal": "centerY"}],
        "translate": [{"signal": "tx"}, {"signal": "ty"}]
    }
}

# Map outline layer configurations
VEGA_MAP_LAYER = {
    "world": {
        "data": {
            "url": "https://vega.github.io/vega-datasets/data/world-110m.json",
            "format": {"type": "topojson", "feature": "countries"}
        },
        "mark": {"type": "geoshape", "fill": None, "stroke": "black"}
    },
    "usa": {
        "data": {
            "url": "https://vega.github.io/vega-datasets/data/us-10m.json",
            "format": {"type": "topojson", "feature": "states"}
        },
        "mark": {"type": "geoshape", "fill": None, "stroke": "black"}
    }
}


VIEW_COMPOSITION_KEYS = ("concat", "hconcat", "vconcat", "facet", "repeat")

FACET_CHANNELS = ("row", "column", "facet")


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


def normalize_vegalite_spec(
    vega_spec: dict[str, Any], *, editor_type: type | None = None
) -> dict[str, Any]:
    """Normalize and validate a parsed Vega-Lite spec without an agent instance.

    Injects ``$schema``, defaults ``width``/``height`` to ``"container"``
    (skipping compound charts such as ``hconcat``/``vconcat``/``concat``/
    ``facet``/``repeat`` and charts faceted by a ``row``, ``column`` or
    ``facet`` channel), validates the spec via ``editor_type.validate_spec``
    and adds geographic pan/zoom interactivity for maps. The spec dict is
    mutated in place and returned wrapped in the view metadata Lumen expects.

    Pure helper: no LLM, no UI and no agent instance are required. Without an
    ``editor_type`` the spec is checked by :func:`validate_vegalite_spec`.
    """
    validate = validate_vegalite_spec if editor_type is None else editor_type.validate_spec

    # Remove wrapper properties that aren't part of Vega-Lite spec
    for key in ['sizing_mode', 'min_height', 'type']:
        vega_spec.pop(key, None)

    if "$schema" not in vega_spec:
        vega_spec["$schema"] = "https://vega.github.io/schema/vega-lite/v5.json"

    if is_compound_vegalite(vega_spec):
        # A top-level width/height is invalid on a composition and sizes each
        # cell of a faceted chart, which the pane's stretch_both would turn
        # into "container"; config.view.continuousWidth/Height sizes the cells.
        vega_spec.pop('width', None)
        vega_spec.pop('height', None)
    else:
        if "width" not in vega_spec:
            vega_spec["width"] = "container"
        if "height" not in vega_spec:
            vega_spec["height"] = "container"

    validate(vega_spec)
    _thin_band_labels(vega_spec)
    _fix_comma_number_formats(vega_spec)

    # using string comparison because these keys could be in different nested levels
    vega_spec_str = dump_yaml(vega_spec)
    # Handle different types of interactive controls based on chart type
    if "latitude:" in vega_spec_str or "longitude:" in vega_spec_str:
        vega_spec = _add_geographic_items(vega_spec, vega_spec_str)
    # elif ("point: true" not in vega_spec_str or "params" not in vega_spec) and vega_spec_str.count("encoding:") == 1:
    #     # add pan/zoom controls to all plots except geographic ones and points overlaid on line plots
    #     # because those result in an blank plot without error
    #     vega_spec["params"] = [{"bind": "scales", "name": "grid", "select": "interval"}]
    return {"spec": vega_spec, "sizing_mode": "stretch_both", "min_height": 200}


def _fix_comma_number_formats(spec: Any) -> None:
    """Rewrite a bare ``,`` number format to ``,~r`` wherever the spec has one.

    Vega pairs ``,`` with a precision of its own and prints 6000 as 6e+3, while
    ``,~r`` rounds to significant digits and trims zeros. The model writes the
    bare form on axes, legends, tooltips and config however deep they sit, so
    every nesting is walked. Only the exact string is touched, so time formats
    and a ``data.format`` object are left alone.
    """
    if isinstance(spec, list):
        for item in spec:
            _fix_comma_number_formats(item)
    elif isinstance(spec, dict):
        for key, value in spec.items():
            if key in ("format", "numberFormat") and value == ",":
                spec[key] = ",~r"
            else:
                _fix_comma_number_formats(value)


def _thin_band_labels(spec: Any) -> None:
    """Let heatmap axes drop overlapping labels.

    Vega-Lite prints one label per band on discrete axes, so a rect heatmap of
    a gridded dataset with 50 longitudes gets 50 labels rotated into an
    unreadable strip. Parity thinning drops every other label until they fit.
    Only rect marks are touched: on a bar chart each label names a bar.
    """
    if isinstance(spec, list):
        for item in spec:
            _thin_band_labels(item)
        return
    if not isinstance(spec, dict):
        return
    mark = spec.get("mark")
    if (mark.get("type") if isinstance(mark, dict) else mark) == "rect":
        _thin_rect_axes(spec.get("encoding", {}))
    for value in spec.values():
        _thin_band_labels(value)


def _thin_rect_axes(encodings: dict) -> None:
    """Set parity label thinning on the discrete x/y axes of a rect mark."""
    for channel in ("x", "y"):
        encoding = encodings.get(channel)
        if not isinstance(encoding, dict) or encoding.get("type") not in ("ordinal", "nominal"):
            continue
        if "axis" in encoding and not isinstance(encoding["axis"], dict):
            continue  # axis: null hides the axis entirely
        axis = encoding.setdefault("axis", {})
        axis.setdefault("labelOverlap", "parity")
        if channel == "x":
            axis.setdefault("labelAngle", 0)


def _add_zoom_params(vega_spec: dict) -> None:
    """Add zoom parameters to vega spec."""
    if "params" not in vega_spec:
        vega_spec["params"] = []

    existing_param_names = {
        p.get("name") for p in vega_spec["params"]
        if isinstance(p, dict) and "name" in p
    }

    for p in VEGA_ZOOMABLE_MAP_ITEMS["params"]:
        if p.get("name") not in existing_param_names:
            vega_spec["params"].append(p)


def _setup_projection(vega_spec: dict) -> None:
    """Setup map projection settings."""
    if "projection" not in vega_spec:
        vega_spec["projection"] = {"type": "mercator"}
    vega_spec["projection"].update(VEGA_ZOOMABLE_MAP_ITEMS["projection"])


def _handle_map_compatibility(vega_spec: dict, vega_spec_str: str) -> None:
    """Handle map projection compatibility and add geographic outlines."""
    has_world_map = "world-110m.json" in vega_spec_str
    uses_albers_usa = vega_spec["projection"]["type"] == "albersUsa"

    if has_world_map and uses_albers_usa:
        # albersUsa incompatible with world map
        vega_spec["projection"] = "mercator"
    elif not has_world_map and not uses_albers_usa:
        # Add world map outlines if needed
        if "layer" not in vega_spec:
            vega_spec["layer"] = [{
                "mark": vega_spec.pop("mark", {})
            }]
        vega_spec["layer"].insert(0, VEGA_MAP_LAYER["world"])


def _add_geographic_items(vega_spec: dict, vega_spec_str: str) -> dict:
    """Add geographic visualization items to vega spec."""
    _add_zoom_params(vega_spec)
    _setup_projection(vega_spec)

    # Remove projection from individual layers to prevent conflicts
    # All layers must inherit the top-level projection for zoom/pan to work correctly
    if "layer" in vega_spec:
        for layer in vega_spec["layer"]:
            if isinstance(layer, dict) and "projection" in layer:
                del layer["projection"]

    _handle_map_compatibility(vega_spec, vega_spec_str)
    return vega_spec
