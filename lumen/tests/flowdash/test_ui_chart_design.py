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

from panel.tests.util import serve_component
from panel_flowdash import FlowDash
from panel_flowdash.agent import DashboardOps

from lumen.flowdash import (
    COMPONENTS, SOURCE_ID, TABLE_ID, VIEW_ID, bind_source,
)
from lumen.flowdash.chart_design import OTHER
from lumen.sources.duckdb import DuckDBSource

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


EFFECTS = pd.DataFrame({
    "gene": [f"G{i:02d}" for i in range(25) for _ in range(2)],
    "effect": [-float(i) - offset for i in range(25) for offset in (0.0, 0.5)],
})

MEAN_BAR = {
    "width": 600, "height": 300, "title": "Gene effect",
    "mark": "bar",
    "encoding": {
        "x": {"field": "gene", "type": "nominal", "sort": "y"},
        "y": {"field": "effect", "aggregate": "mean", "type": "quantitative"},
    },
}


@pytest.fixture(autouse=True)
def stop_servers():
    yield
    from panel.io.state import state

    state.kill_all_servers()


def _serve_chart(page, rows, spec):
    source = DuckDBSource.from_df({"capacity": rows})
    editor = FlowDash(components=COMPONENTS, editable=False, notifications=False)
    bind_source(editor, source)
    ops = DashboardOps(editor)
    ops.add_node(SOURCE_ID, {"ref": "data"}, name="data")
    ops.add_node(TABLE_ID, {"table": "capacity"}, name="capacity")
    ops.connect("data.source", "capacity.source")
    ops.add_node(VIEW_ID, {"spec": spec}, name="chart")
    ops.connect("capacity.pipeline", "chart.pipeline")
    page.set_viewport_size({"width": 1400, "height": 1000})
    serve_component(page, editor)
    canvas = page.locator(".vega-embed canvas, .vega-embed svg").first
    canvas.wait_for(state="visible", timeout=20000)
    return editor, canvas


def _hovered(page, canvas, key, value, count=20):
    """The tooltips of the bars under the mouse, ``value`` by ``key``, until ``count`` are found."""
    box = canvas.bounding_box()
    shown = {}
    for y in range(int(box["height"]) - 30, int(box["height"] * 0.3), -12):
        for x in range(0, int(box["width"]), 6):
            page.mouse.move(box["x"] + x, box["y"] + y)
            cells = page.evaluate(TOOLTIP)
            if cells and key in cells:
                shown[cells[key]] = cells[value]
        if len(shown) >= count:
            break
    return shown


def test_too_many_bars_draw_the_largest_and_other_with_tooltips(page):
    _, canvas = _serve_chart(page, ROWS, BAR)
    shown = _hovered(page, canvas, "state", "capacity_mw")
    assert len(shown) == 20
    assert set(shown) == {f"S{i:02d}" for i in range(3, 22)} | {OTHER}
    # The Other bar sums the three smallest states, 0 + 10 + 20 MW.
    assert shown[OTHER] == "30"


def test_too_many_averages_draw_the_first_bars_and_say_how_many_are_left_out(page):
    editor, canvas = _serve_chart(page, EFFECTS, MEAN_BAR)
    # Negative averages draw downwards from the top of the plot.
    box = canvas.bounding_box()
    shown = {}
    for y in range(int(box["height"] * 0.2), int(box["height"]) - 30, 12):
        for x in range(0, int(box["width"]), 6):
            page.mouse.move(box["x"] + x, box["y"] + y)
            cells = page.evaluate(TOOLTIP)
            if cells and "gene" in cells:
                shown[cells["gene"]] = next(value for key, value in cells.items() if key != "gene")
        if len(shown) == 20:
            break
    assert set(shown) == {f"G{i:02d}" for i in range(5, 25)}
    assert OTHER not in shown and shown["G24"] == "\u221224.25"
    node = editor._component_instances[DashboardOps(editor)._instance("chart")]
    assert node._object.spec["title"] == {"text": "Gene effect", "subtitle": "5 more not shown"}
