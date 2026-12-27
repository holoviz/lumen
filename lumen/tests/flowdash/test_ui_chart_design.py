"""
A Lumen chart drawn in the browser gets the design defaults: a bar chart of
too many categories draws the largest and an "Other" bar, or the first ones
and a caption when its values don't add up, and hovering a bar shows its
tooltip. Runs where pytest-playwright is installed.
"""
import pandas as pd
import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pytest_playwright")

from panel.tests.util import serve_component, wait_until
from panel_flowdash import FlowDash
from panel_flowdash.agent import DashboardOps

from lumen.flowdash import (
    COMPONENTS, SOURCE_ID, TABLE_ID, VIEW_ID, bind_source,
)
from lumen.flowdash.chart_design import OTHER
from lumen.sources.duckdb import DuckDBSource

from ._examples import EFFECTS

ROWS = pd.DataFrame({"state": [f"S{i:02d}" for i in range(22)], "capacity_mw": [float(10 * i) for i in range(22)]})

BAR = {
    "width": 600, "height": 300, "title": "Capacity by state",
    "mark": "bar",
    "encoding": {
        "x": {"field": "state", "type": "nominal", "sort": "-y"},
        "y": {"field": "capacity_mw", "type": "quantitative"},
    },
}

# The rows of the chart's tooltip while it is shown, by key.
TOOLTIP = """
() => {
  const tip = document.querySelector("#vg-tooltip-element.visible");
  if (!tip) return null;
  return Object.fromEntries([...tip.querySelectorAll("tr")].map(
    row => [row.querySelector(".key")?.textContent, row.querySelector(".value")?.textContent]));
}
"""


MEAN_BAR = {
    "width": 600, "height": 300, "title": "Gene effect",
    "mark": "bar",
    "encoding": {
        "x": {"field": "gene", "type": "nominal", "sort": "y"},
        "y": {"field": "effect", "aggregate": "mean", "type": "quantitative"},
    },
}


def _serve_chart(page, rows, spec):
    source = DuckDBSource.from_df({"capacity": rows})
    editor = FlowDash(components=COMPONENTS, editable=False, notifications=False)
    bind_source(editor, source)
    ops = DashboardOps(editor)
    ops.add_node(SOURCE_ID, {"ref": "data"}, name="data")
    ops.add_node(TABLE_ID, {"table": "capacity"}, name="capacity")
    ops.connect("data.source", "capacity.source")
    ops.add_node(VIEW_ID, {"spec": spec}, name="chart")
    ops.connect("capacity.pipeline", "chart.data")
    page.set_viewport_size({"width": 1400, "height": 1000})
    serve_component(page, editor)
    chart = page.locator(".vega-embed svg").first
    chart.wait_for(state="visible", timeout=20000)
    return editor, chart


def _hovered(page, chart, key, value=None):
    """
    The tooltip of each bar under the mouse, ``value`` (or the first other
    row) by ``key``. Each bar is pointed at directly: sweeping the mouse over
    the plot took most of a minute on CI. Needs vega's SVG renderer, which
    draws each bar as its own path.
    """
    bars = chart.locator("g.mark-rect.role-mark path")
    bars.first.wait_for()

    def point_at(bar):
        # Off the chart first, so the last tooltip cannot cover the bar.
        page.mouse.move(0, 0)
        # A bar may be drawn in two layers, one covering the other.
        bar.hover(force=True)
        cells = page.evaluate(TOOLTIP)
        assert cells
        return cells

    # The svg shows before vega attaches its tooltips, and only a new mouse
    # move raises one, so point again until it does.
    wait_until(lambda: bool(point_at(bars.first)), page, timeout=10000)
    shown = {}
    for bar in bars.all():
        cells = point_at(bar)
        shown[cells[key]] = cells[value] if value else next(v for k, v in cells.items() if k != key)
    return shown


# FlowDash's bar folding casts inside its group-by, which narwhals warns about on pandas.
@pytest.mark.filterwarnings("ignore:Found complex group-by expression")
def test_too_many_bars_draw_the_largest_and_other_with_tooltips(page):
    _, chart = _serve_chart(page, ROWS, BAR)
    shown = _hovered(page, chart, "state", "capacity_mw")
    assert len(shown) == 20
    assert set(shown) == {f"S{i:02d}" for i in range(3, 22)} | {OTHER}
    # The Other bar sums the three smallest states, 0 + 10 + 20 MW.
    assert shown[OTHER] == "30"


def test_too_many_averages_draw_the_first_bars_and_say_how_many_are_left_out(page):
    editor, chart = _serve_chart(page, EFFECTS, MEAN_BAR)
    shown = _hovered(page, chart, "gene")
    assert set(shown) == {f"G{i:02d}" for i in range(5, 25)}
    assert OTHER not in shown and shown["G24"] == "\u221224.25"
    node = editor.node_component(DashboardOps(editor).instance_id("chart"))
    assert node._export_spec["title"] == {"text": "Gene effect", "subtitle": "5 more not shown"}
