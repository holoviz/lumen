"""A new view node starts from a spec its pipeline's columns suggest, or shows an empty state."""
import pytest

pytest.importorskip("duckdb")
spec_settings = pytest.importorskip("panel_flowdash.spec_settings")

from panel_flowdash import FlowDash
from panel_flowdash.agent import DashboardOps
from panel_flowdash.views import VEGA_LITE_SETTINGS

from lumen.flowdash import (
    COMPONENTS, SOURCE_ID, TABLE_ID, bind_source,
)
from lumen.flowdash.checks import check_chart
from lumen.flowdash.contracts import spec_fields
from lumen.flowdash.defaults import (
    TOP_CATEGORIES, schema_kinds, vega_lite_default,
)

DATE = {"type": "string", "format": "datetime"}
TEXT = {"type": "string", "enum": ["a", "b"]}
NUMBER = {"type": "number", "inclusiveMinimum": 0, "inclusiveMaximum": 10}
INTEGER = {"type": "integer"}
NAN = float("nan")

TABLES = {
    "sales": "SELECT * FROM (VALUES ('A', 10), ('B', 20), ('A', 5)) AS t(category, amount)",
    "names": "SELECT * FROM (VALUES ('A', 'x'), ('B', 'y')) AS t(code, label)",
}


@pytest.fixture
def duckdb_source():
    from lumen.sources.duckdb import DuckDBSource

    return DuckDBSource(uri=":memory:", tables=TABLES)


@pytest.fixture
def source(duckdb_source):
    return duckdb_source


def editor_with(source, table="sales", **editor_params):
    editor = FlowDash(components=COMPONENTS, **editor_params)
    bind_source(editor, source)
    ops = DashboardOps(editor)
    ops.add_node(SOURCE_ID, {"ref": "data"}, name="data")
    ops.add_node(TABLE_ID, {"table": table}, name="rows")
    ops.connect("data.source", "rows.source")
    return ops


def instance(ops, name):
    return ops.editor.node_component(ops.instance_id(name))


def config(ops, name):
    return ops.node_config(name)


def test_schema_kinds_sort_columns_and_skip_ids_and_nulls():
    schema = {
        "when": DATE, "day": {"type": "string", "format": "date"}, "region": TEXT,
        "ok": {"type": "boolean"}, "count": INTEGER, "amount": NUMBER, "id": INTEGER, "order_id": INTEGER,
        "empty": {"type": "string", "enum": [None]},
        "blank": {"type": "number", "inclusiveMinimum": NAN, "inclusiveMaximum": NAN},
        "year": {"type": "integer", "inclusiveMinimum": 1990, "inclusiveMaximum": 2024},
        "built": {"type": "integer", "inclusiveMinimum": 1950, "inclusiveMaximum": 2020},
        "__len__": 3,
    }
    assert schema_kinds(schema) == {
        "temporal": ["when", "day"], "year": ["year", "built"],
        "numeric": ["amount", "count"], "categorical": ["region", "ok"],
    }


def test_text_listing_only_dates_is_temporal():
    dates = {"type": "string", "enum": ["2024-01-01", "2024-02-01", None]}
    assert schema_kinds({"month": dates})["temporal"] == ["month"]
    assert schema_kinds({"code": {"type": "string", "enum": ["2024-01-01", "other"]}})["categorical"] == ["code"]
    spec = vega_lite_default({"month": dates, "region": TEXT, "amount": NUMBER})
    assert spec["encoding"]["x"] == {"field": "month", "type": "temporal"}


def test_a_date_and_a_number_make_a_line():
    spec = vega_lite_default({"region": TEXT, "when": DATE, "amount": NUMBER})
    assert spec["mark"] == "line"
    assert spec["encoding"]["x"] == {"field": "when", "type": "temporal"}
    assert spec["encoding"]["y"] == {"field": "amount", "aggregate": "sum", "type": "quantitative"}


def test_a_year_is_the_x_axis_never_the_measure():
    year = {"type": "integer", "inclusiveMinimum": 2001, "inclusiveMaximum": 2020}
    spec = vega_lite_default({"year": year, "region": TEXT, "sales": INTEGER})
    assert spec["mark"] == "line"
    assert spec["encoding"]["x"] == {"field": "year", "type": "ordinal"}
    assert spec["encoding"]["y"]["field"] == "sales"
    assert vega_lite_default({"fiscal_yr": INTEGER, "sales": NUMBER})["encoding"]["x"]["field"] == "fiscal_yr"
    assert vega_lite_default({"year": year}) is None


def test_coordinates_are_not_measured():
    spec = vega_lite_default({"state": TEXT, "xlong": NUMBER, "pickup_lat": NUMBER, "capacity": INTEGER})
    assert spec["encoding"]["y"]["field"] == "capacity"
    assert vega_lite_default({"lon": NUMBER, "lat": NUMBER}) is None


def test_a_fraction_is_measured_before_an_integer():
    spec = vega_lite_default({"region": TEXT, "units": INTEGER, "revenue": NUMBER})
    assert spec["encoding"]["y"]["field"] == "revenue"


def test_columns_of_nulls_are_never_charted():
    spec = vega_lite_default({
        "empty": {"type": "string", "enum": [None]}, "region": TEXT,
        "blank": {"type": "number", "inclusiveMinimum": NAN, "inclusiveMaximum": NAN}, "amount": NUMBER,
    })
    assert spec["encoding"]["x"]["field"] == "region"
    assert spec["encoding"]["y"]["field"] == "amount"
    assert vega_lite_default({"blank": {"type": "number", "inclusiveMinimum": None, "inclusiveMaximum": None}}) is None


def test_a_category_and_a_number_make_bars_largest_first():
    spec = vega_lite_default({"name": {"type": "string"}, "region": TEXT, "amount": NUMBER})
    assert spec == {
        "mark": "bar",
        "encoding": {
            "x": {"field": "region", "type": "nominal", "sort": "-y"},
            "y": {"field": "amount", "aggregate": "sum", "type": "quantitative"},
        },
        "title": "Amount by region",
    }
    assert spec_settings.unknown_paths(spec, VEGA_LITE_SETTINGS) == []


def test_many_categories_keep_the_largest_sums():
    spec = vega_lite_default({"name": {"type": "string"}, "amount": NUMBER})
    aggregate, window, top = spec["transform"]
    assert aggregate == {"aggregate": [{"op": "sum", "field": "amount", "as": "amount"}], "groupby": ["name"]}
    assert window["sort"] == [{"field": "amount", "order": "descending"}]
    assert top == {"filter": f"datum._rank <= {TOP_CATEGORIES}"}
    assert spec["encoding"]["x"]["sort"] == "-y"
    listed = {"type": "string", "enum": [str(i) for i in range(TOP_CATEGORIES + 1)]}
    assert "transform" in vega_lite_default({"name": listed, "amount": NUMBER})


def test_dotted_names_are_escaped_and_still_read_their_columns():
    schema = {"a.b": {"type": "string"}, "v[1]": NUMBER}
    spec = vega_lite_default(schema)
    assert spec["encoding"]["x"]["field"] == "a\\.b"
    assert spec["encoding"]["y"]["field"] == "v\\[1\\]"
    assert check_chart(spec, list(schema)) == spec
    assert spec_fields(spec) == {"a.b", "v[1]"}


def test_two_numbers_make_points_and_one_a_histogram():
    points = vega_lite_default({"x": NUMBER, "y": INTEGER})
    assert points["mark"] == "point"
    assert [points["encoding"][axis]["field"] for axis in ("x", "y")] == ["x", "y"]

    histogram = vega_lite_default({"amount": NUMBER, "id": INTEGER})
    assert histogram["mark"] == "bar"
    assert histogram["encoding"]["x"] == {"field": "amount", "bin": True, "type": "quantitative"}
    assert histogram["encoding"]["y"] == {"aggregate": "count", "type": "quantitative"}


@pytest.mark.parametrize("schema", [{}, None, {"region": TEXT, "when": DATE}, {"id": INTEGER, "__len__": 2}])
def test_no_number_makes_no_default(schema):
    assert vega_lite_default(schema) is None


@pytest.mark.parametrize("schema", [
    {"when": DATE, "amount": NUMBER}, {"region": TEXT, "amount": NUMBER},
    {"x": NUMBER, "y": NUMBER}, {"amount": NUMBER}, {"name": {"type": "string"}, "amount": NUMBER},
    {"year": INTEGER, "amount": NUMBER},
])
def test_every_default_passes_the_chart_check(schema):
    spec = vega_lite_default(schema)
    assert check_chart(spec, list(schema)) == spec
    assert "width" not in spec and "height" not in spec and "config" not in spec





























def test_year_like_values_are_measured_when_nothing_else_is():
    spread = {"type": "integer", "inclusiveMinimum": 1850, "inclusiveMaximum": 1990}
    spec = vega_lite_default({"region": TEXT, "visitors": spread})
    assert spec["mark"] == "bar" and spec["encoding"]["y"]["field"] == "visitors"
    spec = vega_lite_default({"built": spread, "capacity": NUMBER})
    assert spec["encoding"]["x"] == {"field": "built", "type": "ordinal"}


def test_a_true_false_category_takes_no_top_n():
    spec = vega_lite_default({"active": {"type": "boolean"}, "amount": NUMBER})
    assert spec["encoding"]["x"]["field"] == "active" and "transform" not in spec
