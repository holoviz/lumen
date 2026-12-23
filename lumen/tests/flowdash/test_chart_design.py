import pandas as pd
import pytest

pytest.importorskip("duckdb")

from panel_flowdash.views.chart_design import drawn as fd_drawn

from lumen.flowdash.chart_design import (
    OTHER, bars_drawn, chart_notes, top_categories,
)
from lumen.flowdash.defaults import TOP_CATEGORIES
from lumen.flowdash.views import register_chart_hooks
from lumen.tests.flowdash._examples import EFFECTS


def drawn(spec, rows):
    """What a chart is drawn with: FlowDash's design plus Lumen's capping of bars it does not fold."""
    register_chart_hooks()
    return fd_drawn(spec, rows)


STATES = pd.DataFrame({"state": [f"S{i:02d}" for i in range(22)], "capacity_mw": [float(i) for i in range(22)]})


def bar(x, y, **extra):
    return {"mark": "bar", "encoding": {"x": x, "y": y}, **extra}


STATE_BAR = bar({"field": "state", "type": "nominal", "sort": "-y"}, {"field": "capacity_mw", "type": "quantitative"})


@pytest.mark.parametrize("aggregate", ["mean", "median", "min", "max"])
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


def test_a_folded_chart_draws_the_limit_of_bars():
    assert bars_drawn(STATE_BAR, STATES) == TOP_CATEGORIES
    assert top_categories(STATE_BAR, STATES)[1] is STATES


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


@pytest.mark.parametrize("spec", [
    bar({"field": "state", "type": "nominal"}, {"field": "capacity_mw", "aggregate": "q1", "type": "quantitative"}),
    {**STATE_BAR, "params": [{"name": "pick", "select": {"type": "point", "fields": ["state"]}}]},
    {**STATE_BAR, "transform": [{"filter": "datum.capacity_mw > 1"}]},
    {"mark": "line", "encoding": STATE_BAR["encoding"]},
], ids=["quartile", "selection", "transform", "line"])
def test_bars_that_other_cannot_stand_for_are_kept(spec):
    assert top_categories(spec, STATES)[1] is STATES
    assert bars_drawn(spec, STATES) in (None, 22)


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


@pytest.mark.parametrize("aggregate, converted", [(None, False), ("count", False), ("sum", False), ("mean", True)])
def test_capped_bars_reads_the_rows_only_of_a_chart_it_may_cut(aggregate, converted):
    import narwhals as nw

    from lumen.flowdash.views import capped_bars

    class Frame:
        """A frame recording whether it was converted to pandas."""

        def __init__(self):
            self.converted = False

        def to_pandas(self):
            self.converted = True
            return pd.DataFrame({"c": list("ab"), "v": [1.0, 2.0]})

    measure = {"field": "v", "type": "quantitative"}
    if aggregate:
        measure["aggregate"] = aggregate
    spec = {"mark": "bar", "encoding": {"x": {"field": "c", "type": "nominal"}, "y": measure}}
    frame = Frame()
    out_spec, out = capped_bars(spec, frame)
    assert frame.converted is converted and out_spec is spec
    assert out is frame or isinstance(out, nw.DataFrame)
