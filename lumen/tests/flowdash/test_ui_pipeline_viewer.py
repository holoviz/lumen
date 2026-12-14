"""
The Pipeline inspector in the browser: the header with the pipeline's size
and predicates, FlowDash's Table view as the preview, and the schema and
SQL tabs.
"""
import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pytest_playwright")

from panel.io.state import state
from panel.tests.util import serve_component
from panel_flowdash.queryable import Predicate
from playwright.sync_api import expect

from lumen.pipeline import Pipeline
from lumen.pipeline_viewer import PipelineViewer
from lumen.sources.duckdb import DuckDBSource

ROWS = "SELECT * FROM (VALUES (1, 'East', 2.5), (2, 'West', 4.0), (3, 'East', 1.5)) v(id, region, amount)"


@pytest.fixture(autouse=True)
def stop_servers():
    yield
    state.kill_all_servers()


def _pipeline():
    source = DuckDBSource(
        tables={"sales": ROWS},
        descriptions={"sales": {"description": "Orders by region", "columns": {"amount": "Order value in USD"}}},
    )
    return Pipeline(source=source, table="sales")


def test_inspector_of_a_filtered_pipeline(page):
    filtered, _ = _pipeline().apply_filters([Predicate("region", "eq", "East")])
    serve_component(page, PipelineViewer(pipeline=filtered))

    expect(page.locator(".lumen-pipeline-shape")).to_have_text("2 rows · 3 columns", timeout=20000)
    expect(page.locator(".lumen-pipeline-provenance")).to_have_text("sales from DuckDBSource")
    expect(page.locator(".lumen-pipeline-predicate")).to_contain_text("\"region\" = 'East'")
    cells = page.locator(".lumen-pipeline-preview .tabulator-row .tabulator-cell[tabulator-field='region']")
    expect(cells).to_have_count(2)
    expect(cells.first).to_have_text("East")

    page.get_by_role("tab", name="Schema").click()
    schema = page.locator(".lumen-pipeline-schema .tabulator-row")
    expect(schema).to_have_count(3)
    expect(schema.filter(has_text="amount")).to_contain_text("Order value in USD")

    page.get_by_role("tab", name="SQL").click()
    expect(page.locator(".lumen-pipeline-sql")).to_contain_text("\"region\" = 'East'")


def test_inspector_of_a_pipeline_without_rows(page):
    empty, _ = _pipeline().apply_filters([Predicate("region", "eq", "North")])
    serve_component(page, PipelineViewer(pipeline=empty))

    expect(page.locator(".lumen-pipeline-shape")).to_have_text("0 rows · 3 columns", timeout=20000)
    expect(page.locator(".lumen-pipeline-empty")).to_have_text("No rows")
