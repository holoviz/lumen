from __future__ import annotations

import json

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import panel as pn
import pytest

from markdown_it import MarkdownIt
from panel_flowdash.queryable import Predicate
from panel_flowdash.ui.text import escape_markdown
from panel_flowdash.views import Table

import lumen.pipeline_viewer as pv

from lumen.pipeline import Pipeline
from lumen.pipeline_viewer import PipelineViewer, mimebundle, summarize
from lumen.sources.base import InMemorySource
from lumen.state import state
from lumen.tests.flowdash.test_import_boundary import (
    ROOT, _forbidden, _imported,
)
from lumen.tests.threads import collect
from lumen.transforms.base import Columns, Transform
from lumen.transforms.sql import SQLColumns, SQLLimit

DuckDBSource = pytest.importorskip("lumen.sources.duckdb").DuckDBSource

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
    return next(iter(viewer.__panel__().select(pn.ui.Tabs)))


def _css(viewer, cls):
    return _css_in(viewer.__panel__(), cls)


def _css_in(layout, cls):
    return [o for o in layout.select() if cls in getattr(o, "css_classes", [])]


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
    assert isinstance(table, Table) and len(table.data) == 2 and table.row_limit == 2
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
    viewer = PipelineViewer(pipeline=pipeline, preview_rows=1)
    assert viewer.summary.rows == 3 and viewer.summary.sql is None
    before = viewer.summary
    with patch.object(Columns, "apply", autospec=True, side_effect=lambda self, df: df[self.columns]) as apply:
        pipeline.transforms = [Columns(columns=["a"])]
    # One run of the transforms gives the count, the schema and the preview.
    assert apply.call_count == 1
    assert viewer.summary is not before
    assert viewer.summary.steps == ("Columns (Python)",)
    assert viewer.summary.shape == "3 rows · 1 column"
    assert [c.name for c in viewer.summary.columns] == ["a"]
    assert list(_css(viewer, "lumen-pipeline-schema")[0].value["name"]) == ["a"]
    table = viewer._table
    assert table._last_frame.columns == ["a"] and table._last_frame["a"].to_list() == [1]


def test_viewer_unwatches_a_replaced_pipeline(pipeline, source):
    viewer = PipelineViewer(pipeline=pipeline)
    other = Pipeline(source=source, table="sales", sql_transforms=[SQLLimit(limit=1)])
    viewer.pipeline = other
    assert viewer.summary.rows == 1 and viewer.summary.steps == ("SQLLimit",)
    with patch.object(PipelineViewer, "_show") as refresh:
        pipeline.param.trigger("data")
        refresh.assert_not_called()
        other.param.trigger("data")
    assert refresh.called


def test_a_dropped_viewer_stops_watching_its_pipeline(pipeline):
    # Without rendering, so nothing but the pipeline's watcher could keep the viewer alive.
    watchers = len(pipeline.param.watchers.get("data", {}).get("value", []))
    with patch.object(PipelineViewer, "_show"):
        viewer = PipelineViewer(pipeline=pipeline)
    assert len(pipeline.param.watchers["data"]["value"]) == watchers + 1
    assert len(pipeline._error_watchers) == 1
    del viewer
    assert collect(until=lambda: len(pipeline.param.watchers["data"]["value"]) == watchers)
    assert not pipeline._error_watchers


def test_displayed_viewer_follows_its_pipeline_until_released(pipeline):
    watchers = len(pipeline.param.watchers.get("data", {}).get("value", []))
    layout = pn.panel(pipeline)
    assert collect()
    shape = _css_in(layout, "lumen-pipeline-shape")
    assert [o.object for o in shape] == ["3 rows · 3 columns"]
    pipeline.sql_transforms = [SQLLimit(limit=1)]
    assert [o.object for o in _css_in(layout, "lumen-pipeline-shape")] == ["1 row · 3 columns"]
    del layout, shape
    assert collect(until=lambda: len(pipeline.param.watchers["data"]["value"]) == watchers)


def test_chained_pipeline_names_its_upstream(pipeline):
    chained = Pipeline(pipeline=pipeline, source=pipeline.source, table="sales", transforms=[Columns(columns=["amount"])])
    summary = summarize(chained)
    assert summary.upstream == ("sales from DuckDBSource",)
    assert summary.sql is None and summary.rows == 3
    # The output columns, with what the catalog says about them.
    assert [(c.name, c.description) for c in summary.columns] == [("amount", "Order value in USD")]


def test_summary_reports_failures_instead_of_raising(pipeline):
    with patch.object(Pipeline, "_row_count", side_effect=RuntimeError("boom")):
        summary = summarize(pipeline, rows=2)
    assert summary.rows is None and summary.errors == ("Could not count the rows (RuntimeError).",)
    assert len(summary.frame) == 2 and summary.partial
    with patch.object(Pipeline, "_row_count", side_effect=RuntimeError("boom")):
        viewer = PipelineViewer(pipeline=pipeline, preview_rows=2)
    assert [a.object for a in viewer.__panel__().select(pn.ui.Alert)] == ["Could not count the rows (RuntimeError)."]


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
    assert summary.shape == "lat 2 \N{MULTIPLICATION SIGN} lon 3 · 6 rows · 3 columns"
    air = next(c for c in summary.columns if c.name == "air")
    assert (air.label, air.units, air.role) == ("Air temperature", "K", "variable")
    assert list(_tabs(viewer)._names) == ["Preview", "Schema", "SQL", "Dataset"]
    assert "role" in _css(viewer, "lumen-pipeline-schema")[0].value.columns

    filtered, _ = pipeline.apply_filters([Predicate("lat", "eq", 10.0)])
    assert summarize(filtered).dims == {"lat": 1, "lon": 3}


def test_panel_of_a_pipeline_is_its_viewer(pipeline):
    viewer = pipeline.__panel__()
    assert isinstance(viewer, PipelineViewer) and viewer.controls
    layout = pn.panel(pipeline)
    assert isinstance(layout, pn.Row) and not layout[0].visible
    assert isinstance(layout[1], pn.ui.Column)


def test_panel_of_a_pipeline_with_controls_updates_on_request(source):
    limit = SQLLimit(limit=3, controls=["limit"])
    pipeline = Pipeline(source=source, table="sales", sql_transforms=[limit], auto_update=False)
    layout = pn.panel(pipeline)
    assert isinstance(layout, pn.Row)
    assert [list(pane._widgets) for pane in layout.select(pn.Param)] == [["_title", "limit"]]
    assert "Apply update" in [w.name for w in layout.select(pn.widgets.Widget)]
    limit.limit = 1
    assert [o.object for o in _css_in(layout, "lumen-pipeline-shape")] == ["3 rows · 3 columns"]
    pipeline.param.trigger("update")
    assert [o.object for o in _css_in(layout, "lumen-pipeline-shape")] == ["1 row · 3 columns"]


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


def test_notebook_bundle_in_a_kernel_renders_the_pipeline_with_its_controls(source):
    pipeline = Pipeline(source=source, table="sales", sql_transforms=[SQLLimit(limit=2, controls=["limit"])])
    rendered = []

    def render(self, include=None, exclude=None):
        rendered.append(self)
        return {"text/html": "live"}, {}

    with (
        patch.object(pv, "_in_kernel", return_value=True),
        patch.object(pv.pn, "extension") as extension,
        patch.object(pn.layout.base.Panel, "_repr_mimebundle_", render),
    ):
        assert mimebundle(pipeline) == ({"text/html": "live"}, {})
    assert extension.call_args_list in ([], [(("tabulator",),)])
    [layout] = rendered
    assert isinstance(layout, pn.Row)
    assert [pane.parameters for pane in layout.select(pn.Param)] == [["limit"]]
    assert [o.object for o in _css_in(layout, "lumen-pipeline-shape")] == ["2 rows · 3 columns"]


def test_notebook_bundle_falls_back_when_panel_cannot_render(pipeline):
    with (
        patch.object(pv, "_in_kernel", return_value=True),
        patch.object(pv.pn, "extension"),
        patch.object(pn.Row, "_repr_mimebundle_", side_effect=ImportError("jupyter_bokeh")) as render,
    ):
        bundle = mimebundle(pipeline)
    render.assert_called_once()
    assert "<td>Order value in USD</td>" in bundle["text/html"]
    assert bundle["text/plain"] == "Pipeline('sales', DuckDBSource, 3 rows · 3 columns)"


def test_viewer_imports_nothing_of_the_classic_stack():
    imported = _imported(ROOT / "pipeline_viewer.py")
    assert "lumen.data" in imported
    assert not [name for name in imported if _forbidden(name)]


SENTINEL = "s3cr3t-sentinel"


def test_nothing_shows_connection_details_or_error_messages():
    # Connection details on the upstream source, and failures whose
    # messages quote them.
    secret = DuckDBSource(tables={"sales": ROWS})
    secret.url = f"postgresql://user:{SENTINEL}@db.example.com/sales"
    upstream = Pipeline(source=secret, table="sales")
    chained = Pipeline(pipeline=upstream, source=secret, table="sales", transforms=[Columns(columns=["id"])])
    sql = Pipeline(source=secret, table="sales")

    def boom(*args, **kwargs):
        raise RuntimeError(f"connection to {secret.url} failed")

    for p in (chained, sql):
        viewer = PipelineViewer(pipeline=p)
        shown = _texts(viewer) + [c.label for c in _css(viewer, "lumen-pipeline-predicate")]
        assert shown and not [text for text in shown if SENTINEL in text]
        bundle = p._repr_mimebundle_()
        assert SENTINEL not in bundle["text/plain"] and SENTINEL not in bundle["text/html"]
    assert summarize(chained).upstream == ("sales from DuckDBSource",)

    sql = Pipeline(source=secret, table="sales")
    with patch.object(Pipeline, "_row_count", boom), patch.object(Pipeline, "_to_frame", boom):
        viewer = PipelineViewer(pipeline=sql)
        bundle = mimebundle(sql)
    assert [a.object for a in viewer.__panel__().select(pn.ui.Alert)] == ["Could not load a preview (RuntimeError)."]
    assert "Could not load a preview (RuntimeError)." in bundle["text/html"]
    assert SENTINEL not in bundle["text/html"]


def test_catalog_text_and_sql_display_literally():
    markup = "<b>bold</b> *stars* $$x$$ [link](http://example.com)"
    source = DuckDBSource(
        tables={"t": 'SELECT 1 AS "a```\n\nb", 2 AS c'},
        descriptions={"t": {"description": markup}},
    )
    viewer = PipelineViewer(pipeline=Pipeline(source=source, table="t"))
    [description] = _css(viewer, "lumen-pipeline-description")
    assert description.object == escape_markdown(markup) and "<b>" not in description.object
    [sql] = _css(viewer, "lumen-pipeline-sql")
    tokens = MarkdownIt().parse(sql.object)
    assert [(t.type, t.info) for t in tokens] == [("fence", "sql")]
    assert tokens[0].content == viewer.summary.sql + "\n" and "```" in viewer.summary.sql


def _failing_pipeline(calls):
    class Boom(Transform):
        def apply(self, table):
            calls.append(1)
            raise RuntimeError("connection failed: sentinel-xyz")

    return Pipeline(source=InMemorySource(tables={"t": pd.DataFrame({"a": [1, 2]})}), table="t", transforms=[Boom()])


def test_failing_transform_runs_once_and_shows_no_driver_message():
    calls = []
    pipeline = _failing_pipeline(calls)
    calls.clear()
    with pn.config.set(notifications=True):
        viewer = PipelineViewer(pipeline=pipeline)
        bundle = mimebundle(pipeline)
    assert len(calls) == 2  # once for each of the two displays
    from bokeh.document import Document

    doc = Document()
    doc.add_root(viewer.__panel__().get_root(doc))
    live = json.dumps(doc.to_json(), default=str)
    assert "Could not compute the data (RuntimeError)." in live
    assert "sentinel-xyz" not in live and "sentinel-xyz" not in bundle["text/html"]
    assert [a.object for a in viewer.__panel__().select(pn.ui.Alert)] == ["Could not compute the data (RuntimeError)."]


def test_failing_preview_fetch_is_named_by_its_type_in_the_live_view(pipeline):
    def boom(self, sql, limit):
        raise RuntimeError("connection failed: sentinel-xyz")

    with patch.object(Pipeline, "_to_frame", boom):
        viewer = PipelineViewer(pipeline=pipeline)
    alerts = [a.object for a in viewer.__panel__().select(pn.ui.Alert)]
    assert alerts == ["Could not load a preview (RuntimeError)."]
    assert not _css(viewer, "lumen-pipeline-preview")


def test_controls_of_a_filtered_pipeline_update_its_viewer(source):
    limit = SQLLimit(limit=3, controls=["limit"])
    pipeline = Pipeline(source=source, table="sales", sql_transforms=[limit])
    filtered, _ = pipeline.apply_filters([Predicate("id", "ge", 2)])
    viewer = PipelineViewer(pipeline=filtered)
    assert viewer.summary.rows == 2
    limit.limit = 1
    assert viewer.summary.rows == 1 and "1 row" in viewer.summary.shape
    viewer.pipeline = None
    limit.limit = 3
    assert viewer.summary is None


def test_changing_the_projection_updates_schema_and_shape(source):
    columns = SQLColumns(columns=["id", "region"])
    pipeline = Pipeline(source=source, table="sales", sql_transforms=[columns])
    viewer = PipelineViewer(pipeline=pipeline)
    assert [c.name for c in viewer.summary.columns] == ["id", "region"]
    columns.columns = ["id"]
    assert [c.name for c in viewer.summary.columns] == ["id"]
    assert viewer.summary.shape.endswith("1 column")
    pipeline.sql_transforms = [SQLColumns(columns=["id", "amount"])]
    assert [c.name for c in viewer.summary.columns] == ["id", "amount"]


def test_a_failing_upstream_runs_once_and_notifies_nobody():
    calls = []
    parent = _failing_pipeline(calls)
    child = Pipeline(pipeline=parent, source=parent.source, table="t")
    calls.clear()
    with pn.config.set(notifications=True):
        notifications = pn.state.notifications
        before = len(notifications.notifications)
        viewer = PipelineViewer(pipeline=child)
        after = notifications.notifications[before:]
    assert len(calls) == 1 and not after
    assert [a.object for a in viewer.__panel__().select(pn.ui.Alert)] == ["Could not compute the data (RuntimeError)."]


def _counting(calls):
    class Count(Transform):
        def apply(self, table):
            calls.append(1)
            return table

    return Count()


def test_a_chained_pipeline_runs_its_transforms_once_per_display():
    calls = []
    parent = Pipeline(source=InMemorySource(tables={"t": pd.DataFrame({"a": [1, 2]})}), table="t")
    child = Pipeline(pipeline=parent, source=parent.source, table="t", transforms=[_counting(calls)])
    viewer = PipelineViewer(pipeline=child)
    assert len(calls) == 1 and viewer.summary.rows == 2


def test_manual_update_computes_the_data_once():
    calls = []
    source = InMemorySource(tables={"t": pd.DataFrame({"a": [1, 2]})})
    pipeline = Pipeline(source=source, table="t", transforms=[_counting(calls)], auto_update=False)
    viewer = PipelineViewer(pipeline=pipeline)
    pipeline.transforms = [*pipeline.transforms, Columns(columns=["a"])]
    assert pipeline._stale and viewer.summary.steps == ("Count (Python)",)
    calls.clear()
    pipeline.update = True  # as the Apply button does
    assert len(calls) == 1 and viewer.summary.rows == 2 and len(viewer.summary.steps) == 2


def test_controls_of_a_filtered_pipeline_wait_for_apply(source):
    limit = SQLLimit(limit=3, controls=["limit"])
    pipeline = Pipeline(source=source, table="sales", sql_transforms=[limit], auto_update=False)
    filtered, _ = pipeline.apply_filters([Predicate("id", "ge", 2)])
    viewer = PipelineViewer(pipeline=filtered)
    assert viewer.summary.rows == 2
    limit.limit = 1
    assert viewer.summary.rows == 2 and filtered._stale
    filtered.update = True
    assert viewer.summary.rows == 1 and not filtered._stale


def test_projection_narrowed_before_display_shows_in_a_filtered_pipeline(source):
    columns = SQLColumns(columns=["id", "region"])
    pipeline = Pipeline(source=source, table="sales", sql_transforms=[columns])
    filtered, _ = pipeline.apply_filters([Predicate("id", "ge", 2)])
    columns.columns = ["id"]
    viewer = PipelineViewer(pipeline=filtered)
    assert [c.name for c in viewer.summary.columns] == ["id"]
    assert viewer._table._last_frame.columns == ["id"]


def test_editing_a_replacement_projection_updates_the_viewer(source):
    pipeline = Pipeline(source=source, table="sales", sql_transforms=[SQLColumns(columns=["id", "region"])])
    viewer = PipelineViewer(pipeline=pipeline)
    replacement = SQLColumns(columns=["id", "amount"])
    pipeline.sql_transforms = [replacement]
    replacement.columns = ["id"]
    assert list(pipeline.to_frame().columns) == ["id"]
    assert [c.name for c in viewer.summary.columns] == ["id"]
    assert viewer._table._last_frame.columns == ["id"]


def test_static_display_of_a_filtered_pipeline_reads_the_current_projection(source):
    columns = SQLColumns(columns=["id", "region"])
    pipeline = Pipeline(source=source, table="sales", sql_transforms=[columns])
    filtered, _ = pipeline.apply_filters([Predicate("id", "ge", 2)])
    filtered.schema()
    columns.columns = ["id"]
    bundle = mimebundle(filtered)
    assert bundle["text/plain"] == "Pipeline('sales', DuckDBSource, 2 rows · 1 column)"
    assert "<td>region</td>" not in bundle["text/html"]


def test_editing_a_replacement_projection_of_a_filtered_pipeline_updates_the_viewer(source):
    pipeline = Pipeline(source=source, table="sales", sql_transforms=[SQLColumns(columns=["id", "region"])])
    filtered, _ = pipeline.apply_filters([Predicate("id", "ge", 2)])
    viewer = PipelineViewer(pipeline=filtered)
    replacement = SQLColumns(columns=["id"])
    filtered.sql_transforms = [replacement]
    assert [c.name for c in viewer.summary.columns] == ["id"]
    replacement.columns = ["id", "amount"]
    assert list(filtered.to_frame().columns) == ["id", "amount"]
    assert [c.name for c in viewer.summary.columns] == ["id", "amount"]
    assert viewer._table._last_frame.columns == ["id", "amount"]
    assert len(pv._SharedSummary.of(filtered)._component_watchers) == 1


def test_resizing_the_preview_waits_for_apply(source):
    limit = SQLLimit(limit=3, controls=["limit"])
    pipeline = Pipeline(source=source, table="sales", sql_transforms=[limit], auto_update=False)
    filtered, _ = pipeline.apply_filters([Predicate("id", "ge", 2)])
    viewer = PipelineViewer(pipeline=filtered)
    limit.limit = 1
    viewer.preview_rows = 10
    assert viewer.summary.rows == 2 and filtered._stale
    assert len(viewer._table._last_frame) == 2
    filtered.update = True
    assert viewer.summary.rows == 1 and viewer._table.row_limit == 10


def test_notebook_fallback_reuses_the_live_viewers_result():
    calls = []
    source = InMemorySource(tables={"t": pd.DataFrame({"a": [1, 2]})})
    pipeline = Pipeline(source=source, table="t", transforms=[_counting(calls)])
    calls.clear()
    with (
        patch.object(pv, "_in_kernel", return_value=True),
        patch.object(pv.pn, "extension"),
        patch.object(pn.Row, "_repr_mimebundle_", side_effect=ImportError("jupyter_bokeh")) as render,
    ):
        bundle = mimebundle(pipeline)
    render.assert_called_once()
    assert bundle["text/plain"] == "Pipeline('t', InMemorySource, 2 rows · 1 column)"
    assert len(calls) == 1


def _limit_widget(layout):
    return next(pane._widgets["limit"] for pane in layout.select(pn.Param) if "limit" in pane._widgets)


@pytest.mark.parametrize("filtered", [False, True])
def test_replacing_a_controlled_transform_rebuilds_its_widgets(source, filtered):
    pipeline = Pipeline(source=source, table="sales", sql_transforms=[SQLLimit(limit=3, controls=["limit"])])
    if filtered:
        pipeline, _ = pipeline.apply_filters([Predicate("id", "ge", 1)])
    layout = pn.panel(pipeline)
    assert _limit_widget(layout).value == 3
    pipeline.sql_transforms = [SQLLimit(limit=1, controls=["limit"])]
    widget = _limit_widget(layout)
    assert widget.value == 1
    assert [o.object for o in _css_in(layout, "lumen-pipeline-shape")] == ["1 row · 3 columns"]
    widget.value = 2
    assert [o.object for o in _css_in(layout, "lumen-pipeline-shape")] == ["2 rows · 3 columns"]
    assert len(pipeline.to_frame()) == 2


def test_apply_refreshes_the_data_a_filtered_pipeline_holds(source):
    limit = SQLLimit(limit=3, controls=["limit"])
    pipeline = Pipeline(source=source, table="sales", sql_transforms=[limit], auto_update=False)
    filtered, _ = pipeline.apply_filters([Predicate("id", "ge", 2)])
    assert len(filtered.data) == 2
    viewer = PipelineViewer(pipeline=filtered)
    limit.limit = 1
    assert len(filtered.data) == 2 and filtered._stale
    filtered.update = True
    assert not filtered._stale
    assert len(filtered.data) == 1 and len(filtered.to_frame()) == 1
    assert viewer.summary.rows == 1 and len(viewer._table._last_frame) == 1


def test_sql_shows_projections_and_aggregates_beside_inline_rows():
    source = DuckDBSource(tables={
        "sales": ROWS,
        "picked": "SELECT id, amount FROM sales",
        "totals": "SELECT region, SUM(amount) AS total, COUNT(*) FROM sales GROUP BY region",
        "mixed": "SELECT id, region FROM sales UNION ALL SELECT 9, 'North'",
    })
    picked = summarize(Pipeline(source=source, table="picked")).sql
    assert "id," in picked and "amount" in picked
    totals = summarize(Pipeline(source=source, table="totals"))
    assert "SUM(amount) AS total" in totals.sql and "COUNT(*)" in totals.sql
    assert [c.name for c in totals.columns] == ["region", "total", "count_star()"]
    mixed = summarize(Pipeline(source=source, table="mixed")).sql
    assert "id," in mixed and "SELECT\n  9,\n  'North'" in mixed


def test_sql_is_shown_as_written_with_its_inline_literals():
    from bokeh.document import Document

    inline = "SELECT 2 AS id, 'excluded-literal' AS note UNION ALL SELECT 1, 'kept'"
    source = DuckDBSource(tables={"t": inline})
    filtered, _ = Pipeline(source=source, table="t").apply_filters([Predicate("id", "eq", 1)])
    viewer = PipelineViewer(pipeline=filtered)
    [sql] = _css(viewer, "lumen-pipeline-sql")
    page = mimebundle(filtered)["text/html"]
    assert "'excluded-literal'" in sql.object and "&#x27;excluded-literal&#x27;" in page
    assert [c.name for c in viewer.summary.columns] == ["id", "note"]
    assert viewer._table._last_frame["note"].to_list() == ["kept"]
    doc = Document()
    doc.add_root(viewer.__panel__().get_root(doc))
    assert "kept" in json.dumps(doc.to_json(), default=str)
    assert "<td>kept</td>" in page and "<td>excluded-literal</td>" not in page


@pytest.mark.parametrize("held", [False, True])
def test_apply_runs_the_transforms_once_for_every_viewer(held):
    calls = []
    source = InMemorySource(tables={"t": pd.DataFrame({"a": [1, 2, 3]})})
    pipeline = Pipeline(source=source, table="t", transforms=[_counting(calls)], auto_update=False)
    filtered, _ = pipeline.apply_filters([Predicate("a", "ge", 2)])
    if held:
        assert len(filtered.data) == 2
    viewers = [PipelineViewer(pipeline=filtered), PipelineViewer(pipeline=filtered)]
    calls.clear()
    filtered.update = True
    assert len(calls) == 1
    assert [v.summary.rows for v in viewers] == [2, 2]
    assert all(len(v._table._last_frame) == 2 for v in viewers)


@pytest.mark.parametrize("held", [False, True])
def test_apply_runs_a_failing_transform_once(held):
    fail = [False]
    calls = []

    class Flaky(Transform):
        def apply(self, table):
            calls.append(1)
            if fail[0]:
                raise RuntimeError("connection failed: sentinel-xyz")
            return table

    source = InMemorySource(tables={"t": pd.DataFrame({"a": [1, 2, 3]})})
    pipeline = Pipeline(source=source, table="t", transforms=[Flaky()], auto_update=False)
    filtered, _ = pipeline.apply_filters([Predicate("a", "ge", 2)])
    if held:
        assert len(filtered.data) == 2
    viewers = [PipelineViewer(pipeline=filtered), PipelineViewer(pipeline=filtered)]
    fail[0] = True
    calls.clear()
    filtered.update = True
    assert len(calls) == 1
    for viewer in viewers:
        alerts = [a.object for a in viewer.__panel__().select(pn.ui.Alert)]
        assert alerts == ["Could not compute the data (RuntimeError)."]


def _apply_button(layout):
    return next(b for b in layout.select(pn.ui.Button) if b.label == "Apply update")


def _attached(layout):
    from bokeh.document import Document

    doc = Document()
    doc.add_root(layout.get_root(doc))
    return doc


@pytest.mark.parametrize("held", [False, True])
def test_apply_button_runs_the_transforms_once_for_every_displayed_viewer(held):
    calls = []
    source = InMemorySource(tables={"t": pd.DataFrame({"a": [1, 2, 3]})})
    pipeline = Pipeline(source=source, table="t", transforms=[_counting(calls)], auto_update=False)
    filtered, _ = pipeline.apply_filters([Predicate("a", "ge", 2)])
    if held:
        assert len(filtered.data) == 2
    layouts = [pn.panel(filtered), pn.panel(filtered)]
    for layout in layouts:
        _attached(layout)
    calls.clear()
    _apply_button(layouts[0]).clicks += 1
    assert len(calls) == 1
    for layout in layouts:
        assert [o.object for o in _css_in(layout, "lumen-pipeline-shape")] == ["2 rows · 1 column"]


@pytest.mark.parametrize("held", [False, True])
def test_apply_button_shows_a_failing_transform_once_without_notifying(held):
    fail = [False]
    calls = []

    class Flaky(Transform):
        def apply(self, table):
            calls.append(1)
            if fail[0]:
                raise RuntimeError("hidden-sentinel")
            return table

    source = InMemorySource(tables={"t": pd.DataFrame({"a": [1, 2, 3]})})
    pipeline = Pipeline(source=source, table="t", transforms=[Flaky()], auto_update=False)
    filtered, _ = pipeline.apply_filters([Predicate("a", "ge", 2)])
    if held:
        assert len(filtered.data) == 2
    layouts = [pn.panel(filtered), pn.panel(filtered)]
    docs = [_attached(layout) for layout in layouts]
    fail[0] = True
    calls.clear()
    with pn.config.set(notifications=True):
        notifications = pn.state.notifications
        before = len(notifications.notifications)
        _apply_button(layouts[0]).clicks += 1
        after = notifications.notifications[before:]
    assert len(calls) == 1 and not after
    for layout, doc in zip(layouts, docs, strict=True):
        alerts = [a.object for a in layout.select(pn.ui.Alert)]
        assert alerts == ["Could not compute the data (RuntimeError)."]
        assert "hidden-sentinel" not in json.dumps(doc.to_json(), default=str)


UUIDS = "SELECT i AS id, uuid()::VARCHAR AS sample FROM range(3) t(i)"


def _counting_fetches(source, fail_first=False):
    calls = []
    fetch, execute = source.fetch, source.execute

    def counted(method):
        def run(*args, **kwargs):
            calls.append(method.__name__)
            if fail_first and len(calls) == 1:
                raise RuntimeError("connection failed: hidden-sentinel")
            return method(*args, **kwargs)
        return run

    source.fetch, source.execute = counted(fetch), counted(execute)
    return calls


def _samples(viewer):
    return viewer._table._last_frame["sample"].to_list()


@pytest.mark.parametrize("held", [False, True])
def test_sql_viewers_share_one_fetch_without_caching(held):
    source = DuckDBSource(tables={"t": UUIDS}, cache_data=False)
    pipeline = Pipeline(source=source, table="t", auto_update=False)
    filtered, _ = pipeline.apply_filters([Predicate("id", "ge", 1)])
    if held:
        assert len(filtered.data) == 2
    viewers = [PipelineViewer(pipeline=filtered), PipelineViewer(pipeline=filtered)]
    assert _samples(viewers[0]) == _samples(viewers[1])
    calls = _counting_fetches(source)
    filtered.update = True
    assert len(calls) == 1
    samples = _samples(viewers[0])
    assert len(samples) == 2 and _samples(viewers[1]) == samples
    assert [v.summary.rows for v in viewers] == [2, 2]
    if held:
        assert filtered._param__private.values["data"]["sample"].to_list() == samples


@pytest.mark.parametrize("held", [False, True])
def test_sql_viewers_show_a_failed_fetch_without_retrying(held):
    source = DuckDBSource(tables={"t": UUIDS}, cache_data=False)
    pipeline = Pipeline(source=source, table="t", auto_update=False)
    filtered, _ = pipeline.apply_filters([Predicate("id", "ge", 1)])
    if held:
        assert len(filtered.data) == 2
    viewers = [PipelineViewer(pipeline=filtered), PipelineViewer(pipeline=filtered)]
    calls = _counting_fetches(source, fail_first=True)
    filtered.update = True
    assert len(calls) == 1
    expected = "Could not compute the data (RuntimeError)." if held else "Could not load a preview (RuntimeError)."
    for viewer in viewers:
        assert [a.object for a in viewer.__panel__().select(pn.ui.Alert)] == [expected]
        assert viewer.summary.frame is None


def test_a_larger_preview_is_fetched_once_and_shared(source):
    pipeline = Pipeline(source=source, table="sales")
    small = PipelineViewer(pipeline=pipeline, preview_rows=1)
    assert small.summary.partial and small.summary.rows == 3
    large = PipelineViewer(pipeline=pipeline, preview_rows=5)
    assert not large.summary.partial and small.summary is large.summary
    assert len(small._table._last_frame) == 1 and len(large._table._last_frame) == 3


def test_larger_preview_keeps_partial_snapshot_until_apply():
    """Fetching a longer preview before Apply would change even the first UUID."""
    source = DuckDBSource(tables={"t": UUIDS}, cache_data=False)
    limit = SQLLimit(limit=3)
    pipeline = Pipeline(source=source, table="t", sql_transforms=[limit], auto_update=False)
    small = PipelineViewer(pipeline=pipeline, preview_rows=1)
    sample = _samples(small)
    limit.limit = 2
    large = PipelineViewer(pipeline=pipeline, preview_rows=5)
    assert large.summary is small.summary and large.summary.partial
    assert _samples(large) == sample
    pipeline.update = True
    assert len(_samples(large)) == 2 and _samples(small) == _samples(large)[:1]


def test_auto_update_failure_reports_to_viewer_and_dashboard(source, monkeypatch):
    """A viewer doesn't replace normal exceptions, notifications or the dashboard hook."""
    limit = SQLLimit(limit=3)
    pipeline = Pipeline(source=source, table="sales", sql_transforms=[limit])
    previous = pipeline.data
    viewer = PipelineViewer(pipeline=pipeline)
    errors = []
    monkeypatch.setattr(state, "config", SimpleNamespace(on_error=errors.append, raise_with_notifications=False))
    failure = RuntimeError("fetch failed")
    with patch.object(source, "get", side_effect=failure) as fetch:
        with pn.config.set(notifications=False), pytest.raises(RuntimeError, match="fetch failed"):
            limit.limit = 2
        assert errors == [failure]
        assert viewer.summary.frame is None and viewer.summary.errors
        assert viewer.summary.compiled and "LIMIT 2" in viewer.summary.sql
        with pn.config.set(notifications=True):
            before = len(pn.state.notifications.notifications)
            limit.limit = 1
            assert len(pn.state.notifications.notifications) == before + 1
        assert errors == [failure, failure]
        assert pipeline.data is previous
        assert fetch.call_count == 2


def test_held_sql_belongs_to_the_frame(source):
    limit = SQLLimit(limit=3)
    pipeline = Pipeline(source=source, table="sales", sql_transforms=[limit], auto_update=False)
    filtered, _ = pipeline.apply_filters([Predicate("id", "ge", 1)])
    assert len(filtered.data) == 3
    limit.limit = 1
    # A separate, non-SQL materialization must not replace the held statement.
    with filtered.param.update(transforms=[Columns(columns=["id"])]):
        assert len(filtered.to_frame()) == 1
    assert "LIMIT 3" in summarize(filtered).sql
    filtered.data = pd.DataFrame({"id": [1]})
    assert "LIMIT 1" in summarize(filtered).sql


def test_filtered_frame_tracks_edits_after_origin_replaces_transform(source):
    """The copy still uses the original transform after the parent stops watching it."""
    limit = SQLLimit(limit=3)
    pipeline = Pipeline(source=source, table="sales", sql_transforms=[limit])
    filtered, _ = pipeline.apply_filters([Predicate("id", "ge", 1)])
    pipeline.sql_transforms = []
    assert len(filtered.data) == 3
    limit.limit = 1
    assert summarize(filtered).rows == 1


@pytest.mark.parametrize("notifications", [False, True])
def test_unfiltered_apply_failure_warns_all_viewers_and_clears_previews(notifications, monkeypatch):
    fail = [False]
    calls = []

    class Flaky(Transform):
        def apply(self, table):
            calls.append(1)
            if fail[0]:
                raise RuntimeError("connection failed: hidden-sentinel")
            return table

    source = InMemorySource(tables={"t": pd.DataFrame({"a": [1, 2, 3]})})
    pipeline = Pipeline(source=source, table="t", transforms=[Flaky()], auto_update=False)
    layouts = [pn.panel(pipeline), pn.panel(pipeline)]
    docs = [_attached(layout) for layout in layouts]
    for layout in layouts:
        assert _css_in(layout, "lumen-pipeline-preview")

    fail[0] = True
    calls.clear()
    errors = []
    monkeypatch.setattr(state, "config", SimpleNamespace(on_error=errors.append, on_update=None))
    with pn.config.set(notifications=notifications):
        if notifications:
            before = len(pn.state.notifications.notifications)
        _apply_button(layouts[0]).clicks += 1
        if notifications:
            assert len(pn.state.notifications.notifications) == before

    assert len(calls) == 1
    assert len(errors) == 1 and isinstance(errors[0], RuntimeError)
    for layout, doc in zip(layouts, docs, strict=True):
        alerts = [a.object for a in layout.select(pn.ui.Alert)]
        assert alerts == ["Could not compute the data (RuntimeError)."]
        assert not _css_in(layout, "lumen-pipeline-preview")
        assert "hidden-sentinel" not in json.dumps(doc.to_json(), default=str)

    # Recover cleanly on the next Apply.
    fail[0] = False
    calls.clear()
    _apply_button(layouts[0]).clicks += 1
    assert len(calls) == 1
    for layout in layouts:
        assert not layout.select(pn.ui.Alert)
        assert _css_in(layout, "lumen-pipeline-preview")


@pytest.mark.parametrize("held", [False, True])
def test_filtered_apply_compiles_sql_limit_once_and_skips_fetch_on_failure(held):
    compile_calls = []
    fail_first = [False]

    class CountingSQLLimit(SQLLimit):
        def apply(self, sql_expr):
            compile_calls.append(1)
            if fail_first[0] and len(compile_calls) == 1:
                raise RuntimeError("bad limit: hidden-sentinel")
            return super().apply(sql_expr)

    source = DuckDBSource(tables={"sales": ROWS}, cache_data=False)
    limit = CountingSQLLimit(limit=3)
    pipeline = Pipeline(source=source, table="sales", sql_transforms=[limit], auto_update=False)
    filtered, _ = pipeline.apply_filters([Predicate("id", "ge", 1)])
    if held:
        assert len(filtered.data) == 3

    # preview_rows=2 ensures preview, row_count and SQL display all share one compiled statement.
    viewers = [PipelineViewer(pipeline=filtered, preview_rows=2), PipelineViewer(pipeline=filtered, preview_rows=2)]
    compile_calls.clear()
    fetches = _counting_fetches(source)
    filtered.update = True
    assert len(compile_calls) == 1
    assert [v.summary.rows for v in viewers] == [3, 3]
    assert all(v.summary.sql is not None for v in viewers)
    assert len(fetches) == (1 if held else 2)  # 1 preview + 1 count when partial, else 1 full fetch

    # A failure on the first SQLLimit.apply must not retry via _materialize or fetch any rows.
    fail_first[0] = True
    compile_calls.clear()
    fetches.clear()
    filtered.update = True
    assert len(compile_calls) == 1
    assert fetches == []
    for viewer in viewers:
        alerts = [a.object for a in viewer.__panel__().select(pn.ui.Alert)]
        assert alerts == ["Could not compile the SQL (RuntimeError)."]
        assert viewer.summary.frame is None
        assert not _css(viewer, "lumen-pipeline-preview")


@pytest.mark.parametrize("filtered", [False, True])
def test_viewers_reuse_held_data_and_last_applied_rows_until_apply(filtered):
    source = DuckDBSource(tables={"t": UUIDS}, cache_data=False)
    limit = SQLLimit(limit=3, controls=["limit"])
    pipeline = Pipeline(source=source, table="t", sql_transforms=[limit], auto_update=False)
    target = pipeline.apply_filters([Predicate("id", "ge", 1)])[0] if filtered else pipeline
    expected_len = 2 if filtered else 3
    initial = target.data["sample"].to_list()
    assert len(initial) == expected_len

    fetches = _counting_fetches(source)
    first = PipelineViewer(pipeline=target)
    assert fetches == []
    assert _samples(first) == initial

    # Editing a manual limit before Apply must not trigger a separate fetch for new viewers.
    limit.limit = 1
    assert target._stale
    second = PipelineViewer(pipeline=target)
    assert fetches == []
    assert _samples(first) == initial
    assert _samples(second) == initial

    # Apply fetches once and updates every viewer and the held frame together.
    target.update = True
    assert len(fetches) == 1
    updated = _samples(first)
    assert len(updated) == 1 and _samples(second) == updated
    assert target._param__private.values["data"]["sample"].to_list() == updated
