from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pandas as pd
import panel as pn
import panel_material_ui as pmui
import pytest

from panel_flowdash.queryable import Predicate
from panel_flowdash.views import Table

import lumen.pipeline_viewer as pv

from lumen.pipeline import Pipeline
from lumen.pipeline_viewer import PipelineViewer, mimebundle, summarize
from lumen.sources.base import InMemorySource
from lumen.tests.flowdash.test_import_boundary import (
    ROOT, _forbidden, _imported,
)
from lumen.transforms.base import Columns
from lumen.transforms.sql import SQLLimit

pytest.importorskip("duckdb")

from lumen.sources.duckdb import DuckDBSource  # noqa: E402

ROWS = "SELECT * FROM (VALUES (1, 'East', 2.5), (2, 'West', 4.0), (3, 'East', 1.5)) v(id, region, amount)"


@pytest.fixture
def source():
    return DuckDBSource(
        tables={"sales": ROWS},
        descriptions={"sales": {
            "description": "Orders by region",
            "columns": {"region": "Sales region", "amount": "Order value in USD"},
        }},
    )


@pytest.fixture
def pipeline(source):
    return Pipeline(source=source, table="sales")


def _texts(viewer):
    return [str(o.object) for o in viewer.__panel__().select() if isinstance(getattr(o, "object", None), str)]


def _tabs(viewer):
    return next(iter(viewer.__panel__().select(pmui.Tabs)))


def _css(viewer, cls):
    return [o for o in viewer.__panel__().select() if cls in getattr(o, "css_classes", [])]


def test_summary_of_a_tabular_pipeline(pipeline):
    summary = summarize(pipeline)
    assert (summary.table, summary.source, summary.description) == ("sales", "DuckDBSource", "Orders by region")
    assert summary.rows == 3 and not summary.gridded and summary.errors == ()
    assert [c.name for c in summary.columns] == ["id", "region", "amount"]
    assert {c.name: c.description for c in summary.columns} == {
        "id": None, "region": "Sales region", "amount": "Order value in USD",
    }
    assert summary.sql.startswith("SELECT") and summary.predicates == ()
    assert summary.shape == "3 rows · 3 columns"


def test_viewer_shows_provenance_schema_sql_and_preview(pipeline):
    viewer = PipelineViewer(pipeline=pipeline, preview_rows=2)
    texts = _texts(viewer)
    assert "sales" in texts and "3 rows · 3 columns" in texts
    assert "sales from DuckDBSource" in texts and "Orders by region" in texts
    tabs = _tabs(viewer)
    assert list(tabs._names) == ["Preview", "Schema", "SQL"]

    table = viewer._table
    assert isinstance(table, Table) and table.data is pipeline and table.row_limit == 2
    assert table._last_frame["id"].to_list() == [1, 2]

    schema = _css(viewer, "lumen-pipeline-schema")[0]
    assert list(schema.value.columns) == ["name", "kind", "dtype", "description"]
    assert schema.value.set_index("name").loc["amount", "description"] == "Order value in USD"
    assert _css(viewer, "lumen-pipeline-sql")[0].object.startswith("```sql\nSELECT")


def test_viewer_shows_the_predicates_of_a_filtered_pipeline(pipeline):
    filtered, unapplied = pipeline.apply_filters([Predicate("region", "eq", "East")])
    assert unapplied == []
    viewer = PipelineViewer(pipeline=filtered)
    assert viewer.summary.rows == 2
    assert [chip.label for chip in _css(viewer, "lumen-pipeline-predicate")] == ['"region" = \'East\'']
    assert viewer.summary.sql.endswith("WHERE\n  \"region\" = 'East'")
    table = viewer._table
    assert table._last_frame["region"].to_list() == ["East", "East"]


def test_viewer_of_a_pipeline_filtered_to_no_rows(pipeline):
    empty, _ = pipeline.apply_filters([Predicate("region", "eq", "North")])
    viewer = PipelineViewer(pipeline=empty)
    assert viewer.summary.rows == 0
    assert "0 rows · 3 columns" in _texts(viewer)
    assert [o.object for o in _css(viewer, "lumen-pipeline-empty")] == ["No rows"]
    assert viewer._table is None


def test_viewer_without_a_pipeline_then_with_one(pipeline):
    viewer = PipelineViewer()
    assert viewer.summary is None
    assert [o.object for o in _css(viewer, "lumen-pipeline-empty")] == ["No pipeline"]
    viewer.pipeline = pipeline
    assert viewer.summary.rows == 3
    assert not _css(viewer, "lumen-pipeline-empty")


def test_viewer_follows_the_pipeline_data():
    source = InMemorySource(tables={"t": pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})})
    pipeline = Pipeline(source=source, table="t")
    viewer = PipelineViewer(pipeline=pipeline)
    assert viewer.summary.rows == 3 and viewer.summary.sql is None
    before = viewer.summary
    pipeline.transforms = [Columns(columns=["a"])]
    assert viewer.summary is not before
    assert viewer.summary.steps == ("Columns (Python)",)
    table = viewer._table
    assert table._last_frame.columns == ["a"]


def test_viewer_unwatches_a_replaced_pipeline(pipeline, source):
    viewer = PipelineViewer(pipeline=pipeline)
    other = Pipeline(source=source, table="sales", sql_transforms=[SQLLimit(limit=1)])
    viewer.pipeline = other
    assert viewer.summary.rows == 1 and viewer.summary.steps == ("SQLLimit",)
    with patch.object(PipelineViewer, "_refresh") as refresh:
        pipeline.param.trigger("data")
        refresh.assert_not_called()
        other.param.trigger("data")
    assert refresh.called


def test_a_dropped_viewer_stops_watching_its_pipeline(pipeline):
    import gc

    # Without rendering, so nothing but the pipeline's watcher could keep the viewer alive.
    watchers = len(pipeline.param.watchers.get("data", {}).get("value", []))
    with patch.object(PipelineViewer, "_refresh"):
        viewer = PipelineViewer(pipeline=pipeline)
    assert len(pipeline.param.watchers["data"]["value"]) == watchers + 1
    del viewer
    gc.collect()
    assert len(pipeline.param.watchers["data"]["value"]) == watchers


def test_chained_pipeline_names_its_upstream(pipeline):
    chained = Pipeline(pipeline=pipeline, source=pipeline.source, table="sales", transforms=[Columns(columns=["id"])])
    summary = summarize(chained)
    assert summary.upstream == ("sales from DuckDBSource",)
    assert summary.sql is None and summary.rows == 3


def test_summary_reports_failures_instead_of_raising(pipeline):
    with patch.object(Pipeline, "row_count", side_effect=RuntimeError("boom")):
        summary = summarize(pipeline)
    assert summary.rows is None and summary.errors == ("Could not count the rows: boom",)
    with patch.object(Pipeline, "row_count", side_effect=RuntimeError("boom")):
        viewer = PipelineViewer(pipeline=pipeline)
    assert [a.object for a in viewer.__panel__().select(pmui.Alert)] == ["Could not count the rows: boom"]


def test_row_count_applies_predicates_and_limits(pipeline, source):
    assert pipeline.row_count() == 3
    assert pipeline.apply_filters([Predicate("amount", "gt", 2)])[0].row_count() == 2
    assert Pipeline(source=source, table="sales", sql_transforms=[SQLLimit(limit=2)]).row_count() == 2


def test_gridded_pipeline_shows_its_dimensions():
    xr = pytest.importorskip("xarray")
    pytest.importorskip("xarray_sql")
    from lumen.sources.xarray_sql import XArraySQLSource

    ds = xr.Dataset(
        {"air": (("lat", "lon"), np.arange(6, dtype=float).reshape(2, 3), {"units": "K", "long_name": "Air temperature"})},
        coords={"lat": [10.0, 20.0], "lon": [-100.0, -90.0, -80.0]},
    )
    pipeline = Pipeline(source=XArraySQLSource(_dataset=ds), table="air")
    viewer = PipelineViewer(pipeline=pipeline)
    summary = viewer.summary
    assert summary.gridded and summary.dims == {"lat": 2, "lon": 3} and summary.variables == ("air",)
    assert summary.rows == 6
    assert summary.shape == "lat 2 × lon 3 · 6 rows · 3 columns"
    air = next(c for c in summary.columns if c.name == "air")
    assert (air.label, air.units, air.role) == ("Air temperature", "K", "variable")
    assert list(_tabs(viewer)._names) == ["Preview", "Schema", "SQL", "Dataset"]
    assert "role" in _css(viewer, "lumen-pipeline-schema")[0].value.columns

    filtered, _ = pipeline.apply_filters([Predicate("lat", "eq", 10.0)])
    assert summarize(filtered).dims == {"lat": 1, "lon": 3}


def test_panel_of_a_pipeline_is_its_viewer(pipeline):
    assert isinstance(pipeline.__panel__(), PipelineViewer)
    assert isinstance(pn.panel(pipeline), pmui.Column)


def test_notebook_bundle_outside_a_kernel(pipeline):
    filtered, _ = pipeline.apply_filters([Predicate("region", "eq", "West")])
    bundle = filtered._repr_mimebundle_()
    assert set(bundle) == {"text/plain", "text/html"}
    assert bundle["text/plain"] == "Pipeline('sales', DuckDBSource, 1 row · 3 columns)"
    html = bundle["text/html"]
    assert "<strong>sales</strong> · 1 row · 3 columns" in html
    assert "<li><code>&quot;region&quot; = &#x27;West&#x27;</code></li>" in html
    assert "<td>Order value in USD</td>" in html
    assert "<details open><summary>Preview</summary>" in html and "<td>West</td>" in html
    assert "<td>East</td>" not in html


def test_notebook_bundle_of_an_empty_pipeline(pipeline):
    empty, _ = pipeline.apply_filters([Predicate("region", "eq", "North")])
    assert "<p>No rows.</p>" in empty._repr_mimebundle_()["text/html"]


def test_notebook_bundle_in_a_kernel_renders_the_viewer(pipeline):
    with (
        patch.object(pv, "_in_kernel", return_value=True),
        patch.object(pv.pn, "extension") as extension,
        patch.object(pmui.Column, "_repr_mimebundle_", return_value=({"text/html": "live"}, {})) as render,
    ):
        assert mimebundle(pipeline) == ({"text/html": "live"}, {})
    render.assert_called_once()
    assert extension.call_args_list in ([], [(("tabulator",),)])


def test_notebook_bundle_falls_back_when_panel_cannot_render(pipeline):
    with (
        patch.object(pv, "_in_kernel", return_value=True),
        patch.object(pv.pn, "extension"),
        patch.object(pmui.Column, "_repr_mimebundle_", side_effect=ImportError("jupyter_bokeh")),
    ):
        bundle = mimebundle(pipeline)
    assert bundle["text/plain"] == "Pipeline('sales', DuckDBSource, 3 rows · 3 columns)"


def test_viewer_imports_nothing_of_the_classic_stack():
    imported = _imported(ROOT / "pipeline_viewer.py")
    assert "lumen.data" in imported
    assert not [name for name in imported if _forbidden(name)]
