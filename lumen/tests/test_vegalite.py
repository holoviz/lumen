"""Vega-Lite spec helpers shared by FlowDash checks and Lumen's views."""

import pytest

from lumen._vegalite import (
    is_compound_vegalite, validate_vegalite_spec, vegalite_field_references,
)
from lumen.tests.utils import requires_vl_convert

BAR = {
    "mark": "bar",
    "encoding": {
        "x": {"field": "A", "type": "nominal"},
        "y": {"field": "B", "type": "quantitative"},
    },
}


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


def test_field_references_ignore_inline_and_named_records():
    spec = {
        "datasets": {"other": [{"field": "literal"}]},
        "layer": [{**BAR, "data": {"values": [{"field": "text", "A": "x", "B": 1}]}}],
    }
    assert vegalite_field_references(spec) == {"A", "B"}


@requires_vl_convert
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
            validate_vegalite_spec(spec)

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
        validate_vegalite_spec(spec)

    def test_accepts_omitted_data_for_own_geometry(self):
        """The table's own geometry is injected at render time, so the spec has no data."""
        spec = {
            "mark": "geoshape",
            "projection": {"type": "naturalEarth1"},
            "encoding": {"color": {"field": "properties.avg_pm25", "type": "quantitative"}},
        }
        validate_vegalite_spec(spec)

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
        validate_vegalite_spec(spec)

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
            validate_vegalite_spec(spec)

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
            validate_vegalite_spec(spec)

    def test_leaves_non_geographic_charts_alone(self):
        spec = {
            "data": {"name": "t"},
            "mark": "bar",
            "encoding": {
                "x": {"field": "state", "type": "nominal"},
                "y": {"field": "avg_pm25", "type": "quantitative"},
            },
        }
        validate_vegalite_spec(spec)
