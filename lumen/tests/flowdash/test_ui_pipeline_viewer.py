"""
The Pipeline inspector in the browser: the header with the pipeline's size
and predicates, FlowDash's Table view as the preview, and the schema and
SQL tabs.
"""
import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pytest_playwright")

import panel as pn

from panel.io.state import state
from panel.tests.util import serve_component
from panel_flowdash.queryable import Predicate
from playwright.sync_api import expect

from lumen.pipeline import Pipeline
from lumen.pipeline_viewer import PipelineViewer
from lumen.sources.duckdb import DuckDBSource
from lumen.transforms.sql import SQLLimit

ROWS = "SELECT * FROM (VALUES (1, 'East', 2.5), (2, 'West', 4.0), (3, 'East', 1.5)) v(id, region, amount)"


@pytest.fixture(autouse=True)
def stop_servers():
    yield
    state.kill_all_servers()


def _pipeline(**params):
    source = DuckDBSource(
        tables={"sales": ROWS},
        descriptions={"sales": {"description": "Orders by region", "columns": {"amount": "Order value in USD"}}},
    )
    return Pipeline(source=source, table="sales", **params)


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


def test_pipeline_panel_follows_its_controls(page):
    pipeline = _pipeline(sql_transforms=[SQLLimit(limit=3, controls=["limit"])])
    serve_component(page, pn.panel(pipeline))

    expect(page.locator(".lumen-pipeline-shape")).to_have_text("3 rows · 3 columns", timeout=20000)
    limit = page.get_by_role("textbox", name="Limit")
    limit.fill("1")
    limit.press("Enter")
    expect(page.locator(".lumen-pipeline-shape")).to_have_text("1 row · 3 columns")
    cells = page.locator(".lumen-pipeline-preview .tabulator-row .tabulator-cell[tabulator-field='id']")
    expect(cells).to_have_count(1)


def test_failed_apply_keeps_sql_and_clears_preview(page, monkeypatch):
    pipeline = _pipeline(sql_transforms=[SQLLimit(limit=3)], auto_update=False)
    serve_component(page, pn.panel(pipeline))
    preview = page.locator(".lumen-pipeline-preview")
    expect(preview).to_be_visible(timeout=20000)

    def fail(*args, **kwargs):
        raise RuntimeError("fetch failed")

    monkeypatch.setattr(pipeline.source, "get", fail)
    page.get_by_role("button", name="Apply update").click()
    expect(page.get_by_text("Could not compute the data (RuntimeError).")).to_be_visible()
    expect(preview).to_have_count(0)
    page.get_by_role("tab", name="SQL").click()
    expect(page.locator(".lumen-pipeline-sql")).to_contain_text("LIMIT 3")


def test_controls_of_a_filtered_pipeline_follow_its_inspector(page):
    pipeline = _pipeline(sql_transforms=[SQLLimit(limit=3, controls=["limit"])])
    filtered, _ = pipeline.apply_filters([Predicate("id", "ge", 2)])
    serve_component(page, pn.panel(filtered))

    expect(page.locator(".lumen-pipeline-shape")).to_have_text("2 rows · 3 columns", timeout=20000)
    limit = page.get_by_role("textbox", name="Limit")
    limit.fill("1")
    limit.press("Enter")
    expect(page.locator(".lumen-pipeline-shape")).to_have_text("1 row · 3 columns")
    cells = page.locator(".lumen-pipeline-preview .tabulator-row .tabulator-cell[tabulator-field='id']")
    expect(cells).to_have_count(1)
