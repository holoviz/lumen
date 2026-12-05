import pandas as pd
import pytest

pytest.importorskip("duckdb")

from lumen.flowdash.chart_design import (
    NUMBER_FORMAT, OTHER, bars_drawn, chart_notes, derived_title, drawn,
    not_shown, top_categories,
)
from lumen.flowdash.defaults import TOP_CATEGORIES

STATES = pd.DataFrame({"state": [f"S{i:02d}" for i in range(22)], "capacity_mw": [float(i) for i in range(22)]})


def bar(x, y, **extra):
    return {"mark": "bar", "encoding": {"x": x, "y": y}, **extra}


STATE_BAR = bar({"field": "state", "type": "nominal", "sort": "-y"}, {"field": "capacity_mw", "type": "quantitative"})


def test_marks_get_tooltips_unless_the_spec_sets_them():
    spec, _ = drawn(STATE_BAR, STATES.head(3))
    assert spec["mark"] == {"type": "bar", "tooltip": True}
    off = {**STATE_BAR, "mark": {"type": "bar", "tooltip": False}}
    assert drawn(off, STATES.head(3))[0]["mark"] == {"type": "bar", "tooltip": False}
    explicit = bar({"field": "state", "type": "nominal"}, {"field": "capacity_mw", "type": "quantitative"})
    explicit["encoding"]["tooltip"] = [{"field": "state"}]
    assert drawn(explicit, STATES.head(3))[0]["mark"] == "bar"
    layered = {"layer": [{"mark": "line"}, {"mark": "text"}], "encoding": STATE_BAR["encoding"]}
    assert [layer["mark"] for layer in drawn(layered, STATES.head(3))[0]["layer"]] == [
        {"type": "line", "tooltip": True}, "text"]


def test_the_stored_spec_is_not_changed():
    spec = {"mark": "line", "encoding": {"x": {"field": "p_year", "type": "quantitative"},
                                         "y": {"field": "capacity_mw", "type": "quantitative"}}}
    before = repr(spec)
    drawn(spec, pd.DataFrame({"p_year": [2000, 2001], "capacity_mw": [1.0, 2.0]}))
    assert repr(spec) == before


def test_numbers_get_separators_unless_all_are_small_fractions():
    assert drawn(STATE_BAR, STATES.head(3))[0]["config"]["numberFormat"] == NUMBER_FORMAT
    shares = pd.DataFrame({"state": ["a", "b"], "capacity_mw": [0.004, 0.2]})
    assert "numberFormat" not in drawn(STATE_BAR, shares)[0].get("config", {})
    own = {**STATE_BAR, "config": {"numberFormat": ".1f"}}
    assert drawn(own, STATES.head(3))[0]["config"] == {"numberFormat": ".1f"}


YEARS = pd.DataFrame({"p_year": [1999, 2000, 2001], "capacity_mw": [1.0, 2.0, 3.0]})


def test_years_on_bars_are_categories():
    spec, _ = drawn(bar({"field": "p_year", "type": "quantitative"}, {"field": "capacity_mw", "type": "quantitative"}), YEARS)
    assert spec["encoding"]["x"]["type"] == "ordinal"


def test_years_on_lines_are_dates():
    line = {"mark": "line", "encoding": {"x": {"field": "p_year", "type": "quantitative"},
                                         "y": {"field": "capacity_mw", "type": "quantitative"}}}
    spec, _ = drawn(line, YEARS)
    assert spec["encoding"]["x"] == {"field": "p_year", "type": "temporal", "timeUnit": "year"}
    assert spec["transform"] == [{"calculate": 'datetime(datum["p_year"], 0, 1)', "as": "p_year"}]


def test_years_a_selection_reads_stay_numbers_without_separators():
    line = {"mark": "line", "params": [{"name": "brush", "select": {"type": "interval", "encodings": ["x"]}}],
            "encoding": {"x": {"field": "p_year", "type": "quantitative"}, "y": {"field": "capacity_mw", "type": "quantitative"}}}
    spec, _ = drawn(line, YEARS)
    assert spec["encoding"]["x"] == {"field": "p_year", "type": "quantitative", "axis": {"format": "d"}}
    assert "transform" not in spec


def test_a_column_named_year_holding_other_numbers_is_left_alone():
    line = {"mark": "line", "encoding": {"x": {"field": "year", "type": "quantitative"},
                                         "y": {"field": "capacity_mw", "type": "quantitative"}}}
    spec, _ = drawn(line, pd.DataFrame({"year": [0.5, 1.5], "capacity_mw": [1.0, 2.0]}))
    assert spec["encoding"]["x"]["type"] == "quantitative"


def test_month_numbers_read_as_month_names_and_names_sort_by_the_calendar():
    numbers = pd.DataFrame({"month": [1, 2, 12], "quakes": [3, 4, 5]})
    spec, _ = drawn(bar({"field": "month", "type": "quantitative"}, {"field": "quakes", "type": "quantitative"}), numbers)
    assert spec["encoding"]["x"]["type"] == "ordinal"
    assert spec["encoding"]["x"]["axis"]["labelExpr"].startswith('["Jan", "Feb"')
    names = pd.DataFrame({"month": ["Mar", "Jan", "Feb"], "quakes": [3, 4, 5]})
    spec, _ = drawn(bar({"field": "month", "type": "nominal"}, {"field": "quakes", "type": "quantitative"}), names)
    assert spec["encoding"]["x"]["sort"] == ["Jan", "Feb", "Mar"]


def test_dates_typed_as_numbers_go_on_a_time_axis():
    frame = pd.DataFrame({"day": pd.to_datetime(["2024-01-01", "2024-01-02"]), "quakes": [1, 2]})
    spec, _ = drawn({"mark": "line", "encoding": {"x": {"field": "day", "type": "quantitative"},
                                                  "y": {"field": "quakes", "type": "quantitative"}}}, frame)
    assert spec["encoding"]["x"]["type"] == "temporal"


def test_too_many_bars_keep_the_largest_and_sum_the_rest_as_other():
    spec, rows = drawn(STATE_BAR, STATES)
    assert len(rows) == TOP_CATEGORIES
    other = rows.set_index("state")["capacity_mw"][OTHER]
    assert other == 0.0 + 1.0 + 2.0
    assert spec["encoding"]["x"]["sort"][:2] == ["S21", "S20"] and spec["encoding"]["x"]["sort"][-1] == OTHER
    assert len(spec["encoding"]["x"]["sort"]) == TOP_CATEGORIES
    assert bars_drawn(STATE_BAR, STATES) == TOP_CATEGORIES
    assert len(STATES) == 22


def test_other_sums_rows_a_summing_or_counting_chart_aggregates():
    rows = pd.concat([STATES, STATES])
    summed = bar({"field": "state", "type": "nominal"}, {"field": "capacity_mw", "aggregate": "sum", "type": "quantitative"})
    spec, drawn_rows = top_categories(summed, rows)
    assert drawn_rows["state"].nunique() == TOP_CATEGORIES and len(drawn_rows) == len(rows)
    assert spec["encoding"]["x"]["sort"][-1] == OTHER
    counted = pd.DataFrame({"state": [f"S{i:02d}" for i in range(25) for _ in range(i + 1)]})
    spec, drawn_rows = top_categories(bar({"field": "state", "type": "nominal"}, {"aggregate": "count", "type": "quantitative"}), counted)
    assert (drawn_rows["state"] == OTHER).sum() == sum(range(1, 7))


EFFECTS = pd.DataFrame({
    "gene": [f"G{i:02d}" for i in range(25) for _ in range(2)],
    "effect": [-float(i) - offset for i in range(25) for offset in (0.0, 0.5)],
})


@pytest.mark.parametrize("aggregate", ["mean", "median", "min", "max", "sum", None])
def test_bars_of_values_that_do_not_add_up_keep_the_first_and_say_how_many_are_left_out(aggregate):
    spec = bar({"field": "gene", "type": "nominal", "sort": "y"},
               {"field": "effect", "type": "quantitative", **({"aggregate": aggregate} if aggregate else {})}, title="Gene effect")
    drawn_spec, rows = drawn(spec, EFFECTS)
    assert OTHER not in set(rows["gene"])
    assert set(rows["gene"]) == {f"G{i:02d}" for i in range(5, 25)}
    assert len(rows) == 2 * TOP_CATEGORIES and (rows["effect"] < 0).all()
    assert drawn_spec["title"] == {"text": "Gene effect", "subtitle": "5 more not shown"}
    assert drawn_spec["encoding"]["x"]["sort"] == "y"
    assert bars_drawn(spec, EFFECTS) == TOP_CATEGORIES
    assert spec["title"] == "Gene effect"


def test_an_average_keeps_the_bars_its_sort_puts_first():
    means = pd.DataFrame({"state": [f"S{i:02d}" for i in range(22)], "rate": [float(i) for i in range(22)]})
    rate = {"field": "rate", "aggregate": "mean", "type": "quantitative"}
    _, rows = top_categories(bar({"field": "state", "type": "nominal", "sort": "-y"}, rate), means)
    assert set(rows["state"]) == {f"S{i:02d}" for i in range(2, 22)}
    _, rows = top_categories(bar({"field": "state", "type": "nominal", "sort": "y"}, rate), means)
    assert set(rows["state"]) == {f"S{i:02d}" for i in range(20)}
    spec, rows = top_categories(bar({"field": "state", "type": "nominal"}, rate), means)
    assert set(rows["state"]) == {f"S{i:02d}" for i in range(2, 22)} and spec["title"] == {"text": "2 more not shown", "fontWeight": "normal"}
    listed = [f"S{i:02d}" for i in range(22)]
    _, rows = top_categories(bar({"field": "state", "type": "nominal", "sort": listed}, rate), means)
    assert set(rows["state"]) == set(listed[:TOP_CATEGORIES])
    (note,) = chart_notes(bar({"field": "state", "type": "nominal", "sort": listed}, rate), means)
    assert f"draws the first {TOP_CATEGORIES} in its sort order" in note


def test_a_count_of_valid_values_folds():
    counted = pd.DataFrame({"state": [f"S{i:02d}" for i in range(25) for _ in range(i + 1)], "rate": 1.0})
    _, rows = top_categories(bar({"field": "state", "type": "nominal"}, {"field": "rate", "aggregate": "valid", "type": "quantitative"}), counted)
    assert (rows["state"] == OTHER).sum() == sum(range(1, 7))


def test_a_sum_with_one_negative_value_is_not_folded():
    rows = STATES.assign(capacity_mw=STATES["capacity_mw"] - 1)
    spec, drawn_rows = top_categories(STATE_BAR, rows)
    assert OTHER not in set(drawn_rows["state"]) and len(drawn_rows) == TOP_CATEGORIES
    assert spec["encoding"]["x"]["sort"] == "-y" and spec["title"]["text"] == not_shown(2)


def test_the_caption_goes_under_an_existing_subtitle():
    mean = bar({"field": "state", "type": "nominal"}, {"field": "capacity_mw", "aggregate": "mean", "type": "quantitative"},
               title={"text": "Capacity", "subtitle": "Per turbine", "anchor": "start"})
    spec, _ = top_categories(mean, STATES)
    assert spec["title"] == {"text": "Capacity", "subtitle": ["Per turbine", "2 more not shown"], "anchor": "start"}


def test_the_caption_of_an_untitled_chart_keeps_the_title_style():
    mean = bar({"field": "state", "type": "nominal"}, {"field": "capacity_mw", "aggregate": "mean", "type": "quantitative"},
               title={"text": "", "anchor": "start", "color": "red"})
    spec, _ = top_categories(mean, STATES)
    assert spec["title"] == {"text": "2 more not shown", "anchor": "start", "color": "red", "fontWeight": "normal"}


def test_horizontal_bars_collapse_too():
    horizontal = bar({"field": "capacity_mw", "type": "quantitative"}, {"field": "state", "type": "nominal", "sort": "-x"})
    spec, rows = drawn(horizontal, STATES)
    assert len(rows) == TOP_CATEGORIES and spec["encoding"]["y"]["sort"][-1] == OTHER


@pytest.mark.parametrize("spec", [
    bar({"field": "state", "type": "nominal"}, {"field": "capacity_mw", "aggregate": "q1", "type": "quantitative"}),
    {**STATE_BAR, "params": [{"name": "pick", "select": {"type": "point", "fields": ["state"]}}]},
    {**STATE_BAR, "transform": [{"filter": "datum.capacity_mw > 1"}]},
    {"mark": "line", "encoding": STATE_BAR["encoding"]},
], ids=["quartile", "selection", "transform", "line"])
def test_bars_that_other_cannot_stand_for_are_kept(spec):
    assert top_categories(spec, STATES)[1] is STATES
    assert bars_drawn(spec, STATES) in (None, 22)


@pytest.mark.parametrize("spec, title", [
    (STATE_BAR, "Capacity MW by state"),
    (bar({"field": "capacity_mw", "type": "quantitative", "title": "Capacity (MW)"}, {"field": "state", "type": "nominal"}),
     "Capacity (MW) by state"),
    ({"mark": "line", "encoding": {"x": {"field": "p_year", "type": "quantitative"}, "y": {"field": "t_cap", "type": "quantitative"},
                                   "color": {"field": "t_manu", "type": "nominal"}}}, "T cap by p year and t manu"),
    (bar({"field": "magnitude", "bin": True, "type": "quantitative"}, {"aggregate": "count", "type": "quantitative"}),
     "Distribution of magnitude"),
    ({"mark": "point", "encoding": {"x": {"field": "size", "type": "quantitative"}, "y": {"field": "price", "type": "quantitative"}}},
     "Price vs size"),
    ({"mark": "arc", "encoding": {"theta": {"field": "share", "type": "quantitative"}, "color": {"field": "fuel", "type": "nominal"}}},
     "Share by fuel"),
    ({"hconcat": [STATE_BAR, STATE_BAR]}, None),
], ids=["bar", "axis-title", "colour", "histogram", "scatter", "arc", "concat"])
def test_a_title_is_derived_from_the_fields(spec, title):
    assert derived_title(spec) == title


def test_notes_name_too_many_bars_and_colours():
    (note,) = chart_notes(STATE_BAR, STATES)
    assert "22 values" in note and f"'{OTHER}' bar summing the other 3" in note
    mean = bar({"field": "state", "type": "nominal"}, {"field": "capacity_mw", "aggregate": "mean", "type": "quantitative"})
    (note,) = chart_notes(mean, STATES)
    assert note.startswith("'state' has 22 values, so the chart draws the 20 furthest from zero and says '2 more not shown'")
    assert OTHER in note and "LIMIT" in note and "dot plot" in note
    quartile = bar({"field": "state", "type": "nominal"}, {"field": "capacity_mw", "aggregate": "q1", "type": "quantitative"})
    (note,) = chart_notes(quartile, STATES)
    assert "more bars than can be read" in note
    coloured = {"mark": "line", "encoding": {"x": {"field": "capacity_mw", "type": "quantitative"},
                                             "color": {"field": "state", "type": "nominal"}}}
    (note,) = chart_notes(coloured, STATES)
    assert "too many colours" in note
    assert chart_notes(STATE_BAR, STATES.head(5)) == []


def test_notes_name_dates_typed_as_numbers():
    frame = pd.DataFrame({"day": ["2024-01-01", "2024-01-02"], "quakes": [1, 2]})
    spec = {"mark": "line", "encoding": {"x": {"field": "day", "type": "quantitative"}, "y": {"field": "quakes", "type": "quantitative"}}}
    assert chart_notes(spec, frame) == ["'day' holds dates but x types it quantitative; type it temporal."]


def test_years_other_parts_of_the_spec_read_stay_numbers_without_separators():
    x = {"field": "p_year", "type": "quantitative"}
    y = {"field": "capacity_mw", "type": "quantitative"}
    filtered = {"mark": "line", "transform": [{"filter": "datum.p_year >= 2000"}], "encoding": {"x": x, "y": y}}
    spec, _ = drawn(filtered, YEARS)
    assert spec["encoding"]["x"] == {**x, "axis": {"format": "d"}}
    assert spec["transform"] == filtered["transform"]
    tooltip = {"mark": "line", "encoding": {"x": x, "y": y, "tooltip": [dict(x), dict(y)]}}
    assert drawn(tooltip, YEARS)[0]["encoding"]["x"] == {**x, "axis": {"format": "d"}}
    layered = {"encoding": {"y": y}, "layer": [{"mark": "bar", "encoding": {"x": dict(x)}}, {"mark": "line", "encoding": {"x": dict(x)}}]}
    spec, _ = drawn(layered, YEARS)
    assert [layer["encoding"]["x"] for layer in spec["layer"]] == [{**x, "axis": {"format": "d"}}] * 2
    assert "transform" not in spec
    scaled = bar({**x, "scale": {"domain": [1999, 2001]}}, y)
    assert drawn(scaled, YEARS)[0]["encoding"]["x"]["type"] == "quantitative"


def test_month_numbers_a_selection_reads_stay_quantitative():
    line = {"mark": "line", "params": [{"name": "brush", "select": {"type": "interval", "encodings": ["x"]}}],
            "encoding": {"x": {"field": "month", "type": "quantitative"}, "y": {"field": "quakes", "type": "quantitative"}}}
    spec, _ = drawn(line, pd.DataFrame({"month": [1, 2, 3], "quakes": [3, 4, 5]}))
    assert spec["encoding"]["x"] == {"field": "month", "type": "quantitative"}


def test_other_keeps_an_explicit_category_order():
    order = [f"S{i:02d}" for i in (*range(16, -1, -1), *range(21, 16, -1))]
    spec, _ = top_categories(bar({"field": "state", "type": "nominal", "sort": order}, {"field": "capacity_mw", "type": "quantitative"}), STATES)
    kept = set(STATES.nlargest(TOP_CATEGORIES - 1, "capacity_mw")["state"])
    assert spec["encoding"]["x"]["sort"] == [*(s for s in order if s in kept), OTHER]


def test_layers_sharing_an_encoding_get_the_number_format():
    layered = {"encoding": {"x": {"field": "state", "type": "nominal"}, "y": {"field": "capacity_mw", "type": "quantitative"}},
               "layer": [{"mark": "bar"}, {"mark": "text"}]}
    assert drawn(layered, STATES.head(3))[0]["config"]["numberFormat"] == NUMBER_FORMAT
