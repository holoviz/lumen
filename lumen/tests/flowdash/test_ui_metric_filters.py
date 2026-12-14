"""
The filter bar reaches a view of an aggregated Lumen metric: a filter on a
dimension the metric's result lacks lists the dimension's values and
filters the rows the metric aggregates. Runs where pytest-playwright is
installed.
"""
import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pytest_playwright")

from panel.tests.util import serve_component, wait_until
from panel_flowdash import FlowDash
from panel_flowdash.agent import DashboardOps
from playwright.sync_api import expect

from lumen.flowdash import (
    COMPONENTS, METRIC_ID, METRICS_KEY, SOURCES_KEY, VIEW_ID, bind_source,
)
from lumen.flowdash.metrics import read_metrics
from lumen.flowdash.project import PROJECT_FILE, parse_project
from lumen.sources.duckdb import DuckDBSource

FLIGHTS = (
    "SELECT * FROM (VALUES ('AA', 10), ('AA', 20), ('UA', 5), ('DL', 7)) AS t(carrier, delay)"
)

PROJECT = """\
metrics:
  delays:
    source: data
    table: flights
    measures:
      total_delay: "SUM(delay)"
    dimensions:
      carrier: carrier
"""

KPI = {"mark": "text", "encoding": {"text": {"field": "total_delay", "type": "quantitative"}}}


@pytest.fixture(autouse=True)
def stop_servers():
    yield
    from panel.io.state import state

    state.kill_all_servers()


@pytest.mark.xfail(strict=True, reason="FlowDash's views offer only their input's own columns to global filters")
def test_the_filter_bar_lists_and_filters_a_metric_dimension(page):
    source = DuckDBSource(uri=":memory:", tables={"flights": FLIGHTS})
    editor = FlowDash(components=COMPONENTS, notifications=False)
    bind_source(editor, source)
    project = parse_project(PROJECT, PROJECT_FILE, {SOURCES_KEY: {"data": source}})
    editor.context[METRICS_KEY] = read_metrics(project)
    ops = DashboardOps(editor)
    ops.add_node(METRIC_ID, {"metric": "delays", "measures": ["total_delay"]}, name="total")
    ops.add_node(VIEW_ID, {"spec": KPI}, name="kpi")
    ops.connect("total.pipeline", "kpi.data")
    kpi = editor.node_component(ops.instance_id("kpi"))
    editor.set_filters([{"column": "carrier"}])
    editor.mode = "dashboard"

    page.set_viewport_size({"width": 1400, "height": 900})
    serve_component(page, editor)

    widget = page.locator(".fd-filter-bar .fd-filter-widget")
    expect(widget).to_be_visible(timeout=20000)
    widget.get_by_role("combobox").click()
    options = page.get_by_role("option")
    expect(options).to_have_text(["AA", "DL", "UA"], timeout=10000)
    expect(page.get_by_text("No choices")).to_have_count(0)

    options.filter(has_text="AA").click()
    wait_until(lambda: kpi._last_frame is not None and kpi._last_frame.to_pandas().values.tolist() == [[30]], page, timeout=10000)
    assert ops.node_output("total.data").values.tolist() == [[42]]
