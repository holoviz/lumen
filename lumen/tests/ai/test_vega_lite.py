import pytest

try:
    import lumen.ai  # noqa
except ModuleNotFoundError:
    pytest.skip(
        "lumen.ai could not be imported, skipping tests.",
        allow_module_level=True,
    )

import vl_convert

from lumen.ai.editors import VegaLiteEditor
from lumen.ai.utils import (
    category_palette, is_compound_vegalite, normalize_vegalite_spec,
)


def test_normalize_vegalite_spec_adds_schema_and_container_sizing():
    """A bare spec gains $schema and container sizing and stays valid."""
    raw = {
        "mark": "bar",
        "encoding": {
            "x": {"field": "A", "type": "quantitative"},
            "y": {"field": "B", "type": "quantitative"},
        },
    }

    result = normalize_vegalite_spec(raw)

    spec = result["spec"]
    assert spec["$schema"] == "https://vega.github.io/schema/vega-lite/v5.json"
    assert spec["width"] == "container"
    assert spec["height"] == "container"
    assert result["sizing_mode"] == "stretch_both"
    assert result["min_height"] == 200
    # Normalized spec must pass the editor's own validation.
    VegaLiteEditor.validate_spec(spec)


def test_normalize_vegalite_spec_strips_sizing_for_compound_charts():
    """Compound charts drop top-level width/height (sub-charts size themselves)."""
    raw = {
        "hconcat": [
            {
                "data": {"values": [{"A": 1, "B": 2}]},
                "mark": "bar",
                "encoding": {
                    "x": {"field": "A", "type": "quantitative"},
                    "y": {"field": "B", "type": "quantitative"},
                },
            }
        ],
        "width": 400,
        "height": 300,
    }

    spec = normalize_vegalite_spec(raw)["spec"]

    assert "width" not in spec
    assert "height" not in spec
    assert spec["$schema"] == "https://vega.github.io/schema/vega-lite/v5.json"


BAR = {
    "mark": "bar",
    "encoding": {
        "x": {"field": "A", "type": "nominal"},
        "y": {"field": "B", "type": "quantitative"},
    },
}


@pytest.mark.parametrize("channel", ["row", "column", "facet"])
def test_normalize_vegalite_spec_strips_sizing_for_charts_faceted_by_encoding(channel):
    """A container size would apply to each cell of a chart faceted by an encoding channel."""
    raw = {**BAR, "encoding": {**BAR["encoding"], channel: {"field": "C", "type": "nominal"}}, "width": 400}

    spec = normalize_vegalite_spec(raw)["spec"]

    assert "width" not in spec
    assert "height" not in spec


@pytest.mark.parametrize("spec, compound", [
    (BAR, False),
    ({"layer": [BAR, BAR]}, False),
    ({"hconcat": [BAR, BAR]}, True),
    ({"facet": {"field": "C"}, "spec": BAR}, True),
    ({"repeat": ["B"], "spec": BAR}, True),
    ({**BAR, "encoding": {**BAR["encoding"], "column": {"field": "C"}}}, True),
    ({"layer": [{**BAR, "encoding": {**BAR["encoding"], "row": {"field": "C"}}}]}, True),
])
def test_is_compound_vegalite(spec, compound):
    assert is_compound_vegalite(spec) is compound


def test_normalize_vegalite_spec_thins_band_labels_on_heatmaps():
    """Ordinal rect axes drop overlapping labels instead of printing one per band."""
    raw = {
        "layer": [{
            "mark": {"type": "rect"},
            "encoding": {
                "x": {"field": "lon", "type": "ordinal"},
                "y": {"field": "lat", "type": "ordinal", "axis": {"labelOverlap": False}},
                "color": {"field": "air", "type": "quantitative"},
            },
        }],
    }

    encoding = normalize_vegalite_spec(raw)["spec"]["layer"][0]["encoding"]

    assert encoding["x"]["axis"] == {"labelOverlap": "parity", "labelAngle": 0}
    assert encoding["y"]["axis"] == {"labelOverlap": False}
    assert "axis" not in encoding["color"]


def test_normalize_vegalite_spec_keeps_bar_labels():
    """Every category label stays on a bar chart, where each one names a bar."""
    raw = {
        "mark": "bar",
        "encoding": {
            "x": {"field": "island", "type": "nominal"},
            "y": {"field": "count", "type": "quantitative"},
        },
    }

    encoding = normalize_vegalite_spec(raw)["spec"]["encoding"]

    assert "axis" not in encoding["x"]


def test_normalize_vegalite_spec_adds_geographic_interactivity():
    """Specs with lat/long encodings gain a projection, zoom params and map layer."""
    raw = {
        "mark": "circle",
        "encoding": {
            "latitude": {"field": "lat", "type": "quantitative"},
            "longitude": {"field": "lon", "type": "quantitative"},
        },
    }

    spec = normalize_vegalite_spec(raw)["spec"]

    assert spec["projection"]["type"] == "mercator"
    assert "scale" in {p.get("name") for p in spec["params"]}
    assert "layer" in spec


CATEGORICAL_SPEC = {
    "mark": "bar",
    "encoding": {
        "x": {"field": "c", "type": "nominal"},
        "y": {"field": "v", "type": "quantitative"},
        "color": {"field": "c", "type": "nominal"},
    },
}


def test_palette_reaches_the_compiled_vega_scale():
    """The palette is only useful if Vega resolves it, which it does through the
    named 'category' range rather than by inlining the colors in the scale."""
    spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "data": {"values": [{"c": "a", "v": 1}, {"c": "b", "v": 2}]},
        "mark": "bar",
        "encoding": {
            "x": {"field": "c", "type": "nominal"},
            "y": {"field": "v", "type": "quantitative"},
            "color": {"field": "c", "type": "nominal"},
        },
        "config": {"range": {"category": category_palette()}},
    }

    compiled = vl_convert.vegalite_to_vega(spec)

    assert compiled["config"]["range"]["category"] == category_palette()


class TestGeoshapeGeometryValidation:
    """A geoshape over a table with no geometry compiles cleanly and draws nothing,
    so validation has to reject it or the only symptom is an empty canvas."""

    BOUNDARIES = "https://cdn.jsdelivr.net/npm/us-atlas@3/states-10m.json"

    def test_rejects_geoshape_bound_to_the_table(self):
        spec = {
            "data": {"name": "avg_pm25_by_state"},
            "projection": {"type": "albersUsa"},
            "layer": [{
                "mark": {"type": "geoshape", "stroke": "white"},
                "encoding": {"color": {"field": "avg_pm25", "type": "quantitative"}},
            }],
            "transform": [{
                "lookup": "properties.name",
                "from": {
                    "data": {"url": self.BOUNDARIES, "format": {"type": "topojson", "feature": "states"}},
                    "key": "properties.name",
                    "fields": ["state"],
                },
            }],
        }
        with pytest.raises(RuntimeError, match="carries no geometry"):
            VegaLiteEditor.validate_spec(spec)

    def test_accepts_boundaries_as_primary_data(self):
        spec = {
            "data": {"url": self.BOUNDARIES, "format": {"type": "topojson", "feature": "states"}},
            "transform": [{
                "lookup": "properties.name",
                "from": {"data": {"name": "t"}, "key": "state", "fields": ["avg_pm25"]},
            }],
            "mark": "geoshape",
            "projection": {"type": "albersUsa"},
            "encoding": {"color": {"field": "avg_pm25", "type": "quantitative"}},
        }
        VegaLiteEditor.validate_spec(spec)

    def test_accepts_omitted_data_for_own_geometry(self):
        """The table's own geometry is injected at render time, so the spec has no data."""
        spec = {
            "mark": "geoshape",
            "projection": {"type": "naturalEarth1"},
            "encoding": {"color": {"field": "properties.avg_pm25", "type": "quantitative"}},
        }
        VegaLiteEditor.validate_spec(spec)

    def test_accepts_the_two_layer_base_plus_join_pattern(self):
        """The base layer keeps regions the table does not cover on the map."""
        boundaries = {"url": self.BOUNDARIES, "format": {"type": "topojson", "feature": "states"}}
        spec = {
            "projection": {"type": "albersUsa"},
            "layer": [
                {"data": boundaries, "mark": {"type": "geoshape", "fill": "#eeeeee"}},
                {
                    "data": boundaries,
                    "transform": [{
                        "lookup": "properties.name",
                        "from": {"data": {"name": "t"}, "key": "state", "fields": ["avg_pm25"]},
                    }],
                    "mark": "geoshape",
                    "encoding": {"color": {"field": "avg_pm25", "type": "quantitative"}},
                },
            ],
        }
        VegaLiteEditor.validate_spec(spec)

    def test_rejects_a_layer_bound_to_the_table(self):
        spec = {
            "projection": {"type": "albersUsa"},
            "layer": [{
                "data": {"name": "t"},
                "mark": "geoshape",
                "encoding": {"color": {"field": "avg_pm25", "type": "quantitative"}},
            }],
        }
        with pytest.raises(RuntimeError, match="carries no geometry"):
            VegaLiteEditor.validate_spec(spec)

    def test_rejects_a_layer_inheriting_table_bound_data(self):
        """A layer with no data of its own uses its parent's, so the check follows it."""
        spec = {
            "data": {"name": "t"},
            "layer": [{
                "mark": "geoshape",
                "encoding": {"color": {"field": "avg_pm25", "type": "quantitative"}},
            }],
        }
        with pytest.raises(RuntimeError, match="carries no geometry"):
            VegaLiteEditor.validate_spec(spec)

    def test_leaves_non_geographic_charts_alone(self):
        spec = {
            "data": {"name": "t"},
            "mark": "bar",
            "encoding": {
                "x": {"field": "state", "type": "nominal"},
                "y": {"field": "avg_pm25", "type": "quantitative"},
            },
        }
        VegaLiteEditor.validate_spec(spec)


def test_normalize_vegalite_spec_rewrites_the_comma_number_format():
    """A bare ',' format makes Vega print 6000 as 6e+3, however deep in the spec the model wrote it."""
    raw = {
        "config": {"numberFormat": ","},
        "data": {"values": [{"c": "a", "v": 4000}, {"c": "b", "v": 6000}], "format": {"type": "json"}},
        "layer": [{
            "mark": "bar",
            "encoding": {
                "x": {"field": "c", "type": "nominal"},
                "y": {"field": "v", "type": "quantitative", "axis": {"format": ","}},
                "tooltip": [{"field": "v", "type": "quantitative", "format": ","}],
                "color": {"field": "c", "type": "nominal", "legend": {"format": "%Y"}},
            },
        }],
    }

    spec = normalize_vegalite_spec(raw)["spec"]
    layer = spec["layer"][0]["encoding"]

    assert spec["config"]["numberFormat"] == ",~r"
    assert layer["y"]["axis"]["format"] == ",~r"
    assert layer["tooltip"][0]["format"] == ",~r"
    # Other formats, and a data format that is not a number format, are left alone.
    assert layer["color"]["legend"]["format"] == "%Y"
    assert spec["data"]["format"] == {"type": "json"}
    assert "e+" not in vl_convert.vegalite_to_svg(dict(spec, width=200, height=150))


HEATMAP_XY = {
    "x": {"field": "decade", "type": "ordinal"},
    "y": {"field": "continent", "type": "nominal"},
}
