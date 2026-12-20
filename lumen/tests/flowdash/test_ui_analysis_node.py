"""
Dragging a host analysis in from the component palette places a Lumen
analysis node whose tile shows what the analysis returns once a pipeline
feeds it. Runs where pytest-playwright is installed.
"""
import re

import panel as pn
import pytest

pytest.importorskip("duckdb")
pytest.importorskip("instructor")
pytest.importorskip("pytest_playwright")

from panel.tests.util import serve_component, wait_until
from panel_flowdash import FlowDash
from panel_flowdash.agent import DashboardOps
from playwright.sync_api import expect

from lumen.analysis import Analysis
from lumen.flowdash import (
    ANALYSES_KEY, ANALYSIS_ID, COMPONENTS, SOURCES_KEY, TABLE_ID,
)
from lumen.flowdash.analysis import AnalysisNode, analysis_presets
from lumen.flowdash.choices import palette_presets
from lumen.pipeline import Pipeline
from lumen.sources.duckdb import DuckDBSource
from lumen.tests.flowdash.test_analysis import Cells, LoadCells

pytestmark = pytest.mark.skipif(
    not palette_presets(analysis_presets), reason="panel-flowdash without palette_presets"
)


class TotalCard(Analysis):
    """Show the total amount."""

    columns = ["amount"]

    def __call__(self, pipeline, context):
        return pn.ui.Markdown(f"Total amount: {pipeline.data['amount'].sum()}")


@pytest.fixture(autouse=True)
def stop_servers():
    yield
    from panel.io.state import state

    state.kill_all_servers()


def test_missing_analysis_shows_an_error_alert(page):
    source = DuckDBSource(uri=":memory:", tables={"sales": "SELECT 1 AS amount"})
    node = AnalysisNode(pipeline=Pipeline(source=source, table="sales"), analysis="Missing")
    serve_component(page, node)

    alert = page.get_by_role("alert")
    expect(alert).to_contain_text("The app provides no Lumen analyses", timeout=20000)
    expect(alert).to_have_class(re.compile("MuiAlert-colorError"))


def test_an_analysis_dragged_from_the_palette_shows_its_view(page):
    source = DuckDBSource(uri=":memory:", tables={
        "sales": "SELECT * FROM (VALUES ('A', 10), ('B', 20)) AS t(category, amount)",
    })
    editor = FlowDash(
        components=COMPONENTS, notifications=False,
        context={SOURCES_KEY: {"shop": source}, ANALYSES_KEY: [TotalCard]},
    )
    ops = DashboardOps(editor)
    ops.add_node(TABLE_ID, {"ref": "shop", "table": "sales"}, name="sales")
    page.set_viewport_size({"width": 1400, "height": 900})
    serve_component(page, editor)

    primary = page.locator(".MuiListItemText-primary", has_text=re.compile(r"^TotalCard \(analysis\)$"))
    item = page.locator(".MuiListItemButton-root", has=primary)
    expect(item).to_be_visible(timeout=20000)
    item.drag_to(page.locator(".react-flow__pane"), target_position={"x": 400, "y": 300})
    wait_until(lambda: bool(ops.nodes(ANALYSIS_ID)), page, timeout=10000)

    (placed,) = ops.nodes(ANALYSIS_ID)
    name = placed["name"]
    assert ops.node_config(name)["analysis"] == "TotalCard"
    ops.connect("sales.pipeline", f"{name}.pipeline")
    node = editor.node_component(ops.instance_id(name))
    wait_until(lambda: node._object is not None and node._error is None, page, timeout=10000)
    expect(page.locator(".react-flow__node", has_text="view: Panel Markdown")).to_be_visible(timeout=10000)

    page.get_by_role("button", name="Layout").click()
    expect(page.get_by_text("Total amount: 30")).to_be_visible(timeout=10000)


class Doubled(Analysis):
    """Double the amounts."""

    columns = ["amount"]

    def __call__(self, pipeline, context):
        return pipeline.data.assign(amount=pipeline.data["amount"] * 2)


def test_a_chart_fed_from_a_capped_analysis_shows_the_cap(page):
    from lumen.flowdash import VIEW_ID
    from lumen.flowdash.nodes import set_row_ceiling

    source = DuckDBSource(uri=":memory:", tables={
        "sales": "SELECT * FROM (VALUES ('A', 10), ('B', 20), ('C', 30)) AS t(category, amount)",
    })
    editor = FlowDash(
        components=COMPONENTS, notifications=False,
        context={SOURCES_KEY: {"shop": source}, ANALYSES_KEY: [Doubled]},
    )
    set_row_ceiling(editor, 2)
    ops = DashboardOps(editor)
    ops.add_node(TABLE_ID, {"ref": "shop", "table": "sales"}, name="sales")
    ops.add_node(ANALYSIS_ID, {"analysis": "Doubled"}, name="doubled")
    ops.connect("sales.pipeline", "doubled.pipeline")
    ops.add_node(VIEW_ID, {"spec": {"mark": "bar", "encoding": {
        "x": {"field": "category", "type": "nominal"}, "y": {"field": "amount", "type": "quantitative"}}}},
        name="amounts")
    ops.connect("doubled.result", "amounts.data")
    page.set_viewport_size({"width": 1400, "height": 900})
    serve_component(page, editor)

    node = page.locator(".react-flow__node", has_text="amounts").first
    expect(node).to_be_visible(timeout=20000)
    node.click()
    expect(page.locator(".fd-inspector-provenance")).to_contain_text("First 2 rows", timeout=10000)


def test_a_capped_analysis_tile_shows_only_its_rows(page):
    from lumen.flowdash.nodes import set_row_ceiling

    source = DuckDBSource(uri=":memory:", tables={
        "sales": "SELECT * FROM (VALUES ('A', 10), ('B', 20), ('C', 30)) AS t(category, amount)",
    })
    editor = FlowDash(
        components=COMPONENTS, notifications=False,
        context={SOURCES_KEY: {"shop": source}, ANALYSES_KEY: [Doubled]},
    )
    set_row_ceiling(editor, 2)
    ops = DashboardOps(editor)
    ops.add_node(TABLE_ID, {"ref": "shop", "table": "sales"}, name="sales")
    ops.add_node(ANALYSIS_ID, {"analysis": "Doubled"}, name="doubled")
    ops.connect("sales.pipeline", "doubled.pipeline")
    page.set_viewport_size({"width": 1400, "height": 900})
    serve_component(page, editor)

    page.get_by_role("button", name="Layout").click()
    hidden = page.locator(".MuiPaper-root", has_text="Lumen Analysis").filter(has=page.get_by_role("button", name="Show"))
    hidden.last.get_by_role("button", name="Show").click()
    headers = page.locator(".tabulator-col-title")
    expect(headers.filter(has_text="amount").first).to_be_visible(timeout=20000)
    assert "index" not in headers.all_inner_texts()
    expect(page.get_by_text("First 2 rows").first).to_be_visible()
    expect(page.get_by_text("Ran on the first")).to_have_count(0)


class CountCells(Analysis):
    """Count the cells."""

    def __call__(self, cells: Cells, context):
        return pn.ui.Markdown(f"Cell count: {cells.n_obs}")


def _boxes(page, *locators, samples=5):
    """A few readings of the boxes of ``locators``, to show whether and how they move."""
    readings = []
    for _ in range(samples):
        readings.append([locator.bounding_box() for locator in locators])
        page.wait_for_timeout(200)
    return readings


def _settled_center(locator, page, timeout=30000):
    """The center of ``locator`` once it stops moving, as the canvas fits the nodes while their views render."""
    boxes = []

    def settled():
        boxes.append(locator.bounding_box())
        return len(boxes) >= 3 and boxes[-1] is not None and boxes[-1] == boxes[-2] == boxes[-3]

    wait_until(settled, page, timeout=timeout, interval=200)
    box = boxes[-1]
    return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2


# The id of the handle under the point, looking through the shadow roots the canvas is rendered in.
_HANDLE_AT = """([x, y]) => {
  let element = document.elementFromPoint(x, y)
  while (element?.shadowRoot) {
    const inner = element.shadowRoot.elementFromPoint(x, y)
    if (!inner || inner === element) break
    element = inner
  }
  return element?.closest(".react-flow__handle")?.dataset.handleid ?? null
}"""


def _drag(page, source, target, source_port):
    """
    Drag an edge from handle ``source`` to ``target``, pressing only once the
    pointer is over the handle and moving straight to the target, as a
    pointer near the canvas's edge while connecting pans it.
    """
    x, y = _settled_center(source, page)
    tx, ty = _settled_center(target, page)
    page.mouse.move(x, y)
    if page.evaluate(_HANDLE_AT, [x, y]) != source_port:
        return
    page.mouse.down()
    page.mouse.move(tx, ty, steps=20)
    page.mouse.move(tx, ty)
    page.wait_for_timeout(200)
    page.mouse.up()


def test_a_domain_object_output_is_dragged_into_an_analysis_that_takes_it(page):
    source = DuckDBSource(uri=":memory:", tables={
        "sales": "SELECT * FROM (VALUES ('A', 10), ('B', 20), ('C', 30)) AS t(category, amount)",
    })
    editor = FlowDash(
        components=COMPONENTS, notifications=False,
        context={SOURCES_KEY: {"shop": source}, ANALYSES_KEY: [LoadCells, CountCells]},
    )
    ops = DashboardOps(editor)
    ops.add_node(TABLE_ID, {"ref": "shop", "table": "sales"}, name="sales")
    ops.add_node(ANALYSIS_ID, {"analysis": "LoadCells"}, name="load")
    ops.connect("sales.pipeline", "load.pipeline")
    ops.add_node(ANALYSIS_ID, {"analysis": "CountCells"}, name="count")
    page.set_viewport_size({"width": 1400, "height": 900})
    serve_component(page, editor)

    load, count = ops.instance_id("load"), ops.instance_id("count")
    output = page.locator(f".react-flow__node[data-id='{load}'] .react-flow__handle-right[data-handleid='object']")
    input_handle = page.locator(
        f".react-flow__node[data-id='{count}'] .react-flow__handle-left[data-handleid='pipeline']"
    )

    def wired():
        return [(e.source, e.source_port, e.target_port) for e in editor.to_model().edges
                if e.target == count] == [(load, "object", "pipeline")]

    expect(output).to_be_visible(timeout=20000)
    expect(input_handle).to_be_visible()
    for _ in range(3):
        _drag(page, output, input_handle, "object")
        try:
            wait_until(wired, page, timeout=5000)
            break
        except TimeoutError:
            continue
    assert wired(), _boxes(page, output, input_handle)
    node = editor.node_component(count)
    wait_until(lambda: node._object is not None and node._error is None, page, timeout=10000)
    assert isinstance(node.pipeline, Cells) and node.pipeline.n_obs == 3

    expect(page.locator(f".react-flow__node[data-id='{load}']")).to_contain_text("Object")
    expect(page.locator(f".react-flow__node[data-id='{count}']")).to_contain_text(
        "view: Panel Markdown", timeout=10000
    )
