"""
Dragging a table of the app's data in from the component palette places
one working Lumen Table node. Runs where pytest-playwright is installed.
"""
import re

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pytest_playwright")

from panel.tests.util import serve_component, wait_until
from panel_flowdash import FlowDash
from panel_flowdash.agent import DashboardOps
from playwright.sync_api import expect

from lumen.flowdash import (
    COMPONENTS, SOURCES_KEY, TABLE_ID, TABLE_VIEW_ID,
)
from lumen.flowdash.choices import palette_presets, table_presets
from lumen.sources.duckdb import DuckDBSource

pytestmark = pytest.mark.skipif(
    not palette_presets(table_presets), reason="panel-flowdash without palette_presets"
)


@pytest.fixture(autouse=True)
def stop_servers():
    yield
    from panel.io.state import state

    state.kill_all_servers()


def test_a_table_dragged_from_the_palette_reads_its_source(page):
    source = DuckDBSource(uri=":memory:", tables={
        "sales": "SELECT * FROM (VALUES ('A', 10), ('B', 20)) AS t(category, amount)",
    })
    editor = FlowDash(components=COMPONENTS, notifications=False, context={SOURCES_KEY: {"shop": source}})
    page.set_viewport_size({"width": 1400, "height": 900})
    serve_component(page, editor)

    primary = page.locator(".MuiListItemText-primary", has_text=re.compile(r"^sales \(shop\)$"))
    item = page.locator(".MuiListItemButton-root", has=primary)
    expect(item).to_be_visible(timeout=20000)
    item.drag_to(page.locator(".react-flow__pane"), target_position={"x": 120, "y": 120})
    ops = DashboardOps(editor)
    wait_until(lambda: len(ops.nodes()) == 1, page, timeout=10000)

    (placed,) = ops.nodes()
    assert placed["component"] == TABLE_ID
    assert ops.node_config(placed["name"]) == {"ref": "shop", "table": "sales"}
    node = editor.node_component(ops.instance_id(placed["name"]))
    wait_until(lambda: node._object is not None and node._error is None, page, timeout=10000)
    assert node._object.source is source
    expect(page.locator(".react-flow__node")).to_have_count(1)


def test_table_view_warns_when_the_source_exceeds_the_row_ceiling(page):
    source = DuckDBSource(uri=":memory:", tables={"nums": "SELECT * FROM range(100001) AS t(i)"})
    editor = FlowDash(components=COMPONENTS, notifications=False, context={SOURCES_KEY: {"shop": source}})
    ops = DashboardOps(editor)
    ops.add_node(TABLE_ID, {"ref": "shop", "table": "nums"}, name="numbers")
    ops.add_node(TABLE_VIEW_ID, {}, name="rows")
    ops.connect("numbers.pipeline", "rows.data")
    editor.mode = "dashboard"
    serve_component(page, editor)
    expect(page.get_by_text("Showing the first 100,000 rows")).to_be_visible(timeout=20000)


def serve_hours(page, formatter):
    source = DuckDBSource(uri=":memory:", tables={
        "cases": "SELECT * FROM (VALUES ('open', NULL::DOUBLE), ('closed', 1234.56::DOUBLE), ('new', 0.0::DOUBLE)) AS t(status, hours)",
    })
    editor = FlowDash(components=COMPONENTS, notifications=False, context={SOURCES_KEY: {"shop": source}})
    ops = DashboardOps(editor)
    ops.add_node(TABLE_ID, {"ref": "shop", "table": "cases"}, name="cases")
    ops.add_node(TABLE_VIEW_ID, {"spec": {"formatters": {"hours": formatter}}}, name="rows")
    ops.connect("cases.pipeline", "rows.data")
    editor.mode = "dashboard"
    page.set_viewport_size({"width": 1400, "height": 900})
    serve_component(page, editor)
    cells = page.locator(".tabulator-row .tabulator-cell[tabulator-field='hours']")
    expect(cells).to_have_count(3, timeout=20000)
    return cells


def test_a_number_formatter_leaves_a_null_cell_empty(page):
    cells = serve_hours(page, {"type": "number", "decimals": 1})
    expect(cells).to_have_text(["", "1,234.6", "0.0"])


@pytest.mark.parametrize("formatter, drawn", [("progress", "div"), ("star", "svg"), ("traffic", "span")])
def test_a_drawing_formatter_leaves_a_null_cell_empty(page, formatter, drawn):
    cells = serve_hours(page, formatter)
    expect(cells.nth(1).locator(drawn)).not_to_have_count(0)
    expect(cells.nth(2).locator(drawn)).not_to_have_count(0)
    expect(cells.nth(0).locator(drawn)).to_have_count(0)
