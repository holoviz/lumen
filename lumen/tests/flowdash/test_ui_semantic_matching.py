"""Playwright UI tests for SemanticFilter and FilterNode fuzzy value matching."""

from __future__ import annotations

import pandas as pd
import panel as pn
import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pytest_playwright")

from panel.tests.util import serve_component, wait_until
from panel_flowdash import FlowDash
from panel_flowdash.agent import DashboardOps
from playwright.sync_api import expect

from lumen.filters.base import Filter
from lumen.flowdash import (
    COMPONENTS, FILTER_ID, TABLE_ID, VIEW_ID, bind_source,
)
from lumen.flowdash.choices import _distinct_future
from lumen.sources.duckdb import DuckDBSource

KPI_SPEC = {
    "mark": "text",
    "encoding": {"text": {"aggregate": "sum", "field": "revenue", "type": "quantitative"}},
}


def test_semantic_filter_resolves_aliases_and_typos_across_multiple_views(page):
    schema = {
        "orders": {
            "city": {
                "type": "enum",
                "enum": ["New York, NY", "San Francisco, CA", "Los Angeles, CA", "Boston, MA"],
            }
        }
    }
    sf = Filter.from_spec({"type": "semantic", "field": "city", "label": "City"}, schema)
    view_a = sf.panel
    view_b = sf.panel
    assert view_a[1] is not view_b[1]

    app = pn.ui.Column(view_a, view_b, sizing_mode="stretch_width")
    page.set_viewport_size({"width": 1200, "height": 800})
    serve_component(page, app)

    inputs = page.locator("input")
    expect(inputs.first).to_be_visible(timeout=20000)

    # Type an abbreviation into the first view; both status notes update and query resolves.
    inputs.first.click()
    inputs.first.fill("NYC")
    inputs.first.press("Enter")
    wait_until(lambda: sf.query == "New York, NY", page, timeout=10000)
    expect(page.get_by_text("Matched 'NYC' to 'New York, NY' (alias)")).to_have_count(2, timeout=10000)

    # Type a typo into the second view; both status notes update to the typo match.
    inputs.nth(1).click()
    inputs.nth(1).fill("San Fransisco")
    inputs.nth(1).press("Enter")
    wait_until(lambda: sf.query == "San Francisco, CA", page, timeout=10000)
    expect(page.get_by_text("Matched 'San Fransisco' to 'San Francisco, CA' (typo)")).to_have_count(2, timeout=10000)


def test_filter_node_fuzzy_value_renders_matched_rows_in_flowdash(page):
    df = pd.DataFrame({
        "city": ["New York, NY", "New York, NY", "San Francisco, CA", "Boston, MA"],
        "revenue": [150, 200, 320, 95],
    })
    source = DuckDBSource.from_df({"orders": df})
    editor = FlowDash(components=COMPONENTS, notifications=False)
    bind_source(editor, source, "sales")
    ops = DashboardOps(editor)
    ops.add_node(TABLE_ID, {"ref": "sales", "table": "orders"}, name="orders_tbl")
    ops.add_node(FILTER_ID, {"field": "city"}, name="city_filter")
    ops.add_node(VIEW_ID, {"spec": KPI_SPEC}, name="kpi")
    ops.connect("orders_tbl.pipeline", "city_filter.pipeline")
    ops.connect("city_filter.filtered", "kpi.data")
    filter_node = editor.node_component(ops.instance_id("city_filter"))
    _distinct_future(ops.node_output("orders_tbl.pipeline"), "city").result(timeout=10)
    filter_node.value = "NYC"
    kpi = editor.node_component(ops.instance_id("kpi"))
    editor.mode = "dashboard"

    page.set_viewport_size({"width": 1400, "height": 900})
    serve_component(page, editor)

    wait_until(
        lambda: kpi._last_frame is not None and len(kpi._last_frame) == 2 and int(kpi._last_frame.to_pandas()["revenue"].sum()) == 350,
        page,
        timeout=15000,
    )
    assert filter_node.matched_values == [("NYC", "New York, NY")]
    expect(page.get_by_role("img").filter(has_text="350")).to_be_visible(timeout=10000)
    editor.dispose()
    source.close()
