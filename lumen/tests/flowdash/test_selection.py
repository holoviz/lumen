import datetime as dt

from types import SimpleNamespace

import pandas as pd
import pytest

pytest.importorskip("duckdb")
selection_module = pytest.importorskip("panel_flowdash.selection")

from panel_flowdash import FlowDash, Predicate, Selection
from panel_flowdash.agent import DashboardOps, FlowDashDeps

from lumen.data.predicates import Range
from lumen.flowdash import (
    COMPONENTS, DATA_ID, FILTER_ID, SOURCE_ID, SQL_ID, TABLE_ID, TABLE_VIEW_ID,
    VIEW_ID, bind_source, check_view_config, pipeline_sql,
    selection_conditions, selection_warnings,
)
from lumen.flowdash.nodes import set_row_ceiling
from lumen.tests.flowdash.util import read_output

BRUSH = {
    "params": [{"name": "brush", "select": {"type": "interval", "encodings": ["x"]}}],
    "mark": "bar",
    "encoding": {
        "x": {"field": "category", "type": "nominal"},
        "y": {"aggregate": "sum", "field": "amount", "type": "quantitative"},
    },
}


def output(ops, name, port):
    return read_output(ops, name, port)


def instance(ops, name):
    return ops.editor.node_component(ops.instance_id(name))


def data_queries(executed):
    return [q for q in executed if "__count" not in q and not (q.endswith(" LIMIT 1") and "subquery" not in q)]


def brushed_dashboard(source, spec=BRUSH):
    editor = FlowDash(components=COMPONENTS)
    bind_source(editor, source)
    ops = DashboardOps(editor)
    ops.add_node(SOURCE_ID, {"ref": "data"}, name="data")
    ops.add_node(TABLE_ID, {"table": "sales"}, name="sales")
    ops.connect("data.source", "sales.source")
    ops.add_node(VIEW_ID, {"spec": spec}, name="chart")
    ops.connect("sales.pipeline", "chart.pipeline")
    ops.add_node(FILTER_ID, {}, name="brushed")
    ops.connect("sales.pipeline", "brushed.pipeline")
    ops.connect("chart.selection", "brushed.selection")
    ops.add_node(DATA_ID, {}, name="rows")
    ops.connect("brushed.filtered", "rows.pipeline")
    return ops


def brush(ops, value):
    pane = instance(ops, "chart")._pane
    pane.selection.param.update(brush=value)


def rows(ops):
    return sorted(map(tuple, output(ops, "rows", "data").values.tolist()))


def test_selected_kpi_counts_more_than_the_row_ceiling(source, executed):
    """The assistant's filter and aggregate count every match before the preview limit."""
    pytest.importorskip("pydantic_ai")
    from lumen.agent.controls import add_kpi

    editor = FlowDash(components=COMPONENTS)
    bind_source(editor, source)
    set_row_ceiling(editor, 1)
    ops = DashboardOps(editor)
    ops.add_node(TABLE_ID, {"ref": "data", "table": "sales"}, name="sales")
    ops.add_node(VIEW_ID, {"spec": BRUSH}, name="chart")
    ops.connect("sales.pipeline", "chart.data")
    ops.add_node(FILTER_ID, {}, name="matches")
    ops.connect("sales.pipeline", "matches.pipeline")
    ops.connect("chart.selection", "matches.selection")
    add_kpi(SimpleNamespace(deps=FlowDashDeps(ops)), "matches", "orders", aggregate="count")
    orders = instance(ops, "orders")
    assert orders.value == 3
    executed.clear()
    brush(ops, {"category": ["A"]})
    assert orders.value == 2
    assert any("COUNT(" in q and '"category" IN' in q for q in executed)
    brush(ops, {})
    assert orders.value == 3
    editor.dispose()


def test_linked_views_need_no_filter_node(source, executed):
    pytest.importorskip("panel_flowdash.selection_queries")
    editor = FlowDash(components=COMPONENTS)
    bind_source(editor, source)
    ops = DashboardOps(editor)
    ops.add_node(TABLE_ID, {"ref": "data", "table": "sales"}, name="sales")
    for component, config, name in [
        (VIEW_ID, {"spec": BRUSH}, "chart"), (TABLE_VIEW_ID, {}, "table"),
        ("Widgets/KPI", {"column": "amount", "aggregation": "sum"}, "total"),
    ]:
        ops.add_node(component, config, name=name)
        ops.connect("sales.pipeline", f"{name}.data")
    chart, table, total = (instance(ops, n) for n in ("chart", "table", "total"))
    pane = chart._pane
    executed.clear()
    brush(ops, {"category": ["A"]})
    assert total._resolved_value() == 15
    assert sorted(table._last_frame.to_pandas().amount) == [5, 10]
    assert chart._pane is pane
    assert pane.brushes["active"] == [True]
    assert set(chart._last_frame["category"]) == {"A", "B"}
    assert any('"category" IN (\'A\')' in q for q in executed)
    brush(ops, {})
    assert pane.brushes["active"] == [False]
    assert total._resolved_value() == 35
    assert len(table._last_frame) == 3
    editor.dispose()


def test_brushing_the_chart_filters_in_the_source_query(source, executed):
    ops = brushed_dashboard(source)
    assert len(rows(ops)) == 3
    executed.clear()

    brush(ops, {"category": ["A"]})

    selection = output(ops, "chart", "selection")
    assert selection.predicates == (Predicate("category", "in", ("A",)),)
    assert selection.source == ops.instance_id("chart")
    assert rows(ops) == [("A", 5), ("A", 10)]
    statement = pipeline_sql(output(ops, "brushed", "filtered"))
    assert "WHERE \"category\" IN ('A')" in statement
    assert data_queries(executed) == [" ".join(statement.split())]


def test_the_brushed_chart_keeps_every_row(source, executed):
    ops = brushed_dashboard(source)
    brush(ops, {"category": ["A"]})
    assert len(instance(ops, "chart")._last_frame.to_pandas()) == 3


def test_clearing_the_brush_restores_every_row_without_a_query(source, executed):
    ops = brushed_dashboard(source)
    brush(ops, {"category": ["A"]})
    executed.clear()

    brush(ops, {})

    assert output(ops, "chart", "selection").empty
    assert len(rows(ops)) == 3
    assert data_queries(executed) == []


def test_chart_cannot_read_the_filter_its_selection_drives(source):
    ops = brushed_dashboard(source)
    ops.add_node(VIEW_ID, {"spec": BRUSH}, name="loop")
    ops.add_node(FILTER_ID, {}, name="loop_filter")
    ops.connect("sales.pipeline", "loop_filter.pipeline")
    ops.connect("loop_filter.filtered", "loop.pipeline")
    with pytest.raises(Exception, match="cycle"):
        ops.connect("loop.selection", "loop_filter.selection")


def test_chart_with_a_selection_output_is_shown_as_a_tile(source):
    ops = brushed_dashboard(source)
    hidden = {e["instance_id"] for e in ops.editor.layout if e.get("visible") is False}
    assert ops.instance_id("chart") not in hidden
    assert ops.instance_id("sales") in hidden


def test_view_debounce_reaches_the_chart(source):
    ops = brushed_dashboard(source)
    pane = instance(ops, "chart")._pane
    assert pane.debounce == selection_module.DEBOUNCE
    ops.set_config("chart", {"spec": BRUSH, "debounce": 300})
    assert instance(ops, "chart")._pane.debounce == 300


def test_selection_conditions():
    selection = Selection((
        Predicate("category", "in", ("A", "B")),
        Predicate("amount", "range", (1, 5)),
        Predicate("date", "range", (dt.datetime(2025, 2, 1), dt.datetime(2025, 5, 1)), closed="left"),
    ))
    assert selection_conditions(selection) == [
        ("category", ["A", "B"]),
        ("amount", (1, 5)),
        ("date", Range(dt.datetime(2025, 2, 1), dt.datetime(2025, 5, 1), closed="left")),
    ]


def test_chart_lasso_filters_linked_sql_table(source, executed):
    """A chart's lasso reaches a table through the editor, without a filter node."""
    geometry = pytest.importorskip("panel_flowdash.geometry")
    editor = FlowDash(components=COMPONENTS)
    bind_source(editor, source)
    ops = DashboardOps(editor)
    ops.add_node(SOURCE_ID, {"ref": "data"}, name="data")
    ops.add_node(SQL_ID, {"sql": 'SELECT amount AS "a b", amount * 2 AS "select" FROM sales'}, name="points")
    ops.connect("data.source", "points.source")
    ops.add_node(VIEW_ID, {"spec": {"mark": "point", "encoding": {
        "x": {"field": "a b", "type": "quantitative"}, "y": {"field": "select", "type": "quantitative"},
    }}}, name="chart")
    ops.add_node(TABLE_VIEW_ID, {}, name="table")
    ops.connect("points.result", "chart.data")
    ops.connect("points.result", "table.data")
    chart, table = instance(ops, "chart"), instance(ops, "table")
    assert len(table._last_frame) == 3
    executed.clear()
    shape = geometry.Polygon([(6, 12), (16, 12), (16, 28), (6, 28)])
    chart.selection = Selection((Predicate("a b", "within", (shape,), y="select"),), source=ops.instance_id("chart"))
    assert table._last_frame.rows() == [(10, 20)]
    assert any('"a b" BETWEEN' in q and '"select" BETWEEN' in q and ("CASE" in q or "ST_CONTAINS" in q.upper()) for q in executed)
    assert len(chart._last_frame) == 3
    editor.dispose()


def test_filter_combines_shapes_and_ranges_and_reports_all_missing_coordinates(source):
    geometry = pytest.importorskip("panel_flowdash.geometry")
    ops = brushed_dashboard(source)
    shape = geometry.Circle(10, 10, 8)
    node = instance(ops, "brushed")
    node.selection = Selection((
        Predicate("amount", "within", (shape,), y="amount"),
        Predicate("amount", "range", (5, 10), closed="left"),
    ))
    assert rows(ops) == [("A", 5)]
    node.selection = Selection(tuple(Predicate("amount", "within", (shape,), y=y) for y in ("lat", "lon")))
    failure = output(ops, "brushed", "filtered")
    message = str(getattr(failure, "exception", failure))
    assert "no column 'lat'" in message and "no column 'lon'" in message
    ops.editor.dispose()


def test_unselected_metric_dimension_does_not_rename_other_filter_errors(source):
    geometry = pytest.importorskip("panel_flowdash.geometry")
    from lumen.flowdash.metrics import (
        Dimension, Measure, Metric, Query,
    )
    from lumen.flowdash.nodes import metric_pipeline, pipeline_queryable

    metric = Metric(
        "orders", "data", table="sales", measures={"orders": Measure("orders", "COUNT(*)")},
        dimensions={"price": Dimension("price", "amount", column="amount")},
    )
    query = pipeline_queryable(metric_pipeline(metric, source, Query(["orders"])))
    box = geometry.Box(4, 4, 11, 11)
    selected, missed = query.apply_filters([
        Predicate("amount", "within", (box,), y="absent"),
        Predicate("price", "within", (box,), y="price"),
    ])
    assert [error.column for error in missed] == ["amount"]
    assert selected.to_frame().rows() == [(2,)]


def test_left_closed_ranges_are_pushed_down_half_open(source, executed):
    ops = brushed_dashboard(source)
    instance(ops, "brushed").selection = Selection((Predicate("amount", "range", (5, 20), closed="left"),))
    statement = pipeline_sql(output(ops, "brushed", "filtered"))
    assert "\"amount\" >= 5 AND \"amount\" < 20" in statement
    assert rows(ops) == [("A", 5), ("A", 10)]


def test_a_selection_by_position_is_refused(source):
    ops = brushed_dashboard(source)
    instance(ops, "brushed").selection = Selection(index=(0,))
    failure = output(ops, "brushed", "filtered")
    assert "by their position" in str(getattr(failure, "exception", failure))


def test_a_selection_on_a_column_the_data_lacks_is_refused(source):
    ops = brushed_dashboard(source)
    instance(ops, "brushed").selection = Selection((Predicate("region", "in", ("X",)),))
    failure = output(ops, "brushed", "filtered")
    assert "no column 'region'" in str(getattr(failure, "exception", failure))


HISTOGRAM = {
    "params": [{"name": "brush", "select": "interval"}],
    "mark": "bar",
    "encoding": {
        "x": {"field": "amount", "bin": True, "type": "quantitative"},
        "y": {"aggregate": "count", "type": "quantitative"},
    },
}


@pytest.mark.parametrize("spec, warning", [
    (HISTOGRAM, "give the bin a fixed step"),
    (dict(HISTOGRAM, encoding=dict(HISTOGRAM["encoding"], x={"field": "amount", "bin": {"maxbins": 5}, "type": "quantitative"})), "fixed step"),
    ({**BRUSH, "encoding": {"x": {"field": "date", "timeUnit": "month", "type": "temporal"}}}, "repeating time unit"),
    ({**BRUSH, "params": [{"name": "pick", "select": {"type": "point"}}]}, "selects rows by position"),
])
def test_selection_warnings(spec, warning):
    (message,) = selection_warnings(spec)
    assert warning in message


@pytest.mark.parametrize("spec", [
    BRUSH,
    dict(HISTOGRAM, encoding=dict(HISTOGRAM["encoding"], x={"field": "amount", "bin": {"step": 5}, "type": "quantitative"})),
    {**HISTOGRAM, "params": []},
    {**BRUSH, "encoding": {"x": {"field": "date", "timeUnit": "yearmonth", "type": "temporal"}}},
    {**BRUSH, "params": [{"name": "pick", "select": {"type": "point", "fields": ["category"]}}]},
])
def test_no_selection_warnings(spec):
    assert selection_warnings(spec) == []


def test_view_check_warns_about_a_histogram_without_a_bin_step(source):
    ops = brushed_dashboard(source)
    pipeline = output(ops, "sales", "pipeline")
    (warning,) = check_view_config({"spec": HISTOGRAM}, {"pipeline": pipeline})
    assert type(warning).__name__ == "CheckWarning"
    assert check_view_config({"spec": BRUSH}, {"pipeline": pipeline}) is None


def test_agent_that_can_place_filter_nodes_is_told_how_to_link_selections(monkeypatch):
    pytest.importorskip("pydantic_ai")
    from lumen.agent import assistant

    given = []
    monkeypatch.setattr(
        assistant, "create_flowdash_agent",
        lambda *args, **kwargs: given.append(kwargs["instructions"]) or assistant.Agent("test"),
    )
    assistant.create_agent("test")
    assistant.create_agent("test", dashboard_tools="layout")
    assistant.create_agent("test", dashboard_tools=None)
    assert "including their own" in assistant.SELECTION_INSTRUCTIONS
    assert "Do not add filter nodes" in assistant.SELECTION_INSTRUCTIONS
    for instructions in (assistant.SELECTION_INSTRUCTIONS, assistant.EXPLORE_BUILD_ON):
        assert "row ceiling" in instructions and "add_kpi" in instructions
    assert [assistant.SELECTION_INSTRUCTIONS in text for text in given] == [False, False, True]


def test_selection_frame_filter_matches_the_pushed_down_rows(source, executed):
    ops = brushed_dashboard(source)
    selection = Selection((Predicate("amount", "range", (5, 10)),))
    instance(ops, "brushed").selection = selection
    frame = pd.DataFrame(output(ops, "sales", "pipeline").data)
    assert sorted(map(tuple, selection.filter(frame).values.tolist())) == rows(ops)
