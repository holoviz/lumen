import asyncio
import datetime as dt
import time

import numpy as np
import pandas as pd
import pytest
import sqlglot
import yaml

pytest.importorskip("duckdb")

from panel_flowdash import FlowDash
from panel_flowdash.agent import (
    DashboardOps, OperationError, dashboard_from_yaml, dashboard_to_yaml,
)
from panel_flowdash.selection import Predicate

from lumen.data.predicates import Between, In, Range
from lumen.flowdash import (
    COMPONENTS, DATA_ID, FILTER_ID, PREVIEW_ROWS, RESULT_LIMIT, SOURCE_ID,
    SQL_ID, TABLE_ID, VIEW_ID, bind_source, check_chart, check_filter_config,
    check_sql_config, check_table_config, compile_sql, fetch,
    filtered_pipeline, nodes as flowdash_nodes, pipeline_columns, pipeline_sql,
    python_value, set_row_ceiling, table_pipeline,
)
from lumen.flowdash.nodes import conditioned_pipeline, globally_filtered
from lumen.flowdash.transforms import (
    SQLAggregate, aggregate_schema, transformed_pipeline,
)
from lumen.pipeline import Pipeline
from lumen.sources.base import InMemorySource
from lumen.sources.duckdb import DuckDBSource
from lumen.tests.data._fixtures import SALES_TABLES
from lumen.tests.flowdash.util import data_queries, read_output
from lumen.tests.threads import collect

TABLES = SALES_TABLES
SPEC = {"mark": "bar", "encoding": {"x": {"field": "category", "type": "nominal"}, "y": {"field": "amount", "type": "quantitative"}}}


def output(ops, name, port):
    return read_output(ops, name, port)


def failure(ops, name, port):
    value = output(ops, name, port)
    assert not isinstance(value, (Pipeline, pd.DataFrame))
    return str(getattr(value, "exception", value))


def instance(ops, name):
    return ops.editor.node_component(ops.instance_id(name))



def filtered_dashboard(source, widget="Widgets/Select", widget_config=None, limit=None):
    editor = FlowDash(components=COMPONENTS)
    bind_source(editor, source)
    ops = DashboardOps(editor)
    ops.add_node(SOURCE_ID, {"ref": "data"}, name="data")
    ops.add_node(TABLE_ID, {"table": "sales", "limit": limit}, name="sales")
    ops.connect("data.source", "sales.source")
    ops.add_node(widget, widget_config or {"label": "Category", "default_options": ["A", "B"]}, name="pick")
    ops.add_node(FILTER_ID, {"field": "category"}, name="by_category")
    ops.connect("sales.pipeline", "by_category.pipeline")
    ops.connect("pick.selected", "by_category.value")
    ops.add_node(DATA_ID, {}, name="rows")
    ops.connect("by_category.filtered", "rows.pipeline")
    return ops


def rows(ops, name="rows"):
    return sorted(map(tuple, output(ops, name, "data").values.tolist()))


def test_table_and_filter_nodes_fetch_nothing_themselves(source, executed):
    editor = FlowDash(components=COMPONENTS)
    bind_source(editor, source)
    ops = DashboardOps(editor)
    ops.add_node(SOURCE_ID, {"ref": "data"}, name="data")
    ops.add_node(TABLE_ID, {"table": "sales"}, name="sales")
    ops.connect("data.source", "sales.source")
    ops.add_node(FILTER_ID, {"field": "category"}, name="by_category")
    ops.connect("sales.pipeline", "by_category.pipeline")

    assert isinstance(output(ops, "by_category", "filtered"), Pipeline)
    assert data_queries(executed) == []


def test_filter_is_pushed_into_the_source_query(source, executed):
    ops = filtered_dashboard(source)
    instance(ops, "pick")._widget.value = "B"
    executed.clear()
    source.clear_cache()

    instance(ops, "pick")._widget.value = "A"

    assert rows(ops) == [("A", 5), ("A", 10)]
    statement = pipeline_sql(output(ops, "by_category", "filtered"))
    assert data_queries(executed) == [" ".join(statement.split())]
    assert "WHERE \"category\" = 'A'" in statement
    assert f"LIMIT {RESULT_LIMIT}" in statement


def test_list_and_range_values_are_pushed_down(source, executed):
    ops = filtered_dashboard(source, "Widgets/MultiChoice")
    instance(ops, "pick")._widget.value = ["A", "B"]
    assert rows(ops) == [("A", 5), ("A", 10), ("B", 20)]
    assert any("IN ('A', 'B')" in q for q in data_queries(executed))

    ops.set_config("by_category", {"field": "amount"})
    instance(ops, "pick")._widget.value = []
    executed.clear()
    pipeline = output(ops, "sales", "pipeline")
    ranged = filtered_pipeline(pipeline, "amount", (6, 20))
    assert sorted(map(tuple, fetch(ranged).values.tolist())) == [("A", 10), ("B", 20)]
    assert "\"amount\" BETWEEN 6 AND 20" in data_queries(executed)[-1]


def test_empty_value_keeps_every_row(source, executed):
    ops = filtered_dashboard(source, "Widgets/MultiChoice")
    instance(ops, "pick")._widget.value = []

    assert output(ops, "by_category", "filtered") is output(ops, "sales", "pipeline")
    assert len(output(ops, "rows", "data")) == 3
    assert all("WHERE" not in q for q in data_queries(executed))


def test_table_limit_is_pushed_down_after_the_filter(source, executed):
    ops = filtered_dashboard(source, limit=1)
    instance(ops, "pick")._widget.value = "B"
    executed.clear()
    source.clear_cache()
    instance(ops, "pick")._widget.value = "A"

    assert len(output(ops, "rows", "data")) == 1
    (query,) = [q for q in executed if "WHERE" in q]
    assert query.endswith("WHERE \"category\" = 'A' LIMIT 1")


def test_table_limit_cannot_exceed_host_ceiling(executed):
    big = DuckDBSource(uri=":memory:", tables={"big": "SELECT * FROM range(300000) AS t(i)"})
    editor = FlowDash(components=COMPONENTS)
    bind_source(editor, big)
    set_row_ceiling(editor, 1000)
    ops = DashboardOps(editor)
    ops.add_node(SOURCE_ID, {"ref": "data"}, name="data")
    ops.add_node(TABLE_ID, {"table": "big", "limit": 10**9}, name="big")
    ops.connect("data.source", "big.source")
    ops.add_node(DATA_ID, {}, name="rows")
    ops.connect("big.pipeline", "rows.pipeline")

    assert len(output(ops, "rows", "data")) == 1000
    assert data_queries(executed)[-1].endswith("LIMIT 1000")
    ops.set_config("big", {"limit": 7})
    assert len(output(ops, "rows", "data")) == 7


def test_filter_on_a_sql_node_wraps_its_query_and_keeps_the_ceiling(source, executed):
    editor = FlowDash(components=COMPONENTS)
    bind_source(editor, source)
    ops = DashboardOps(editor)
    ops.add_node(SOURCE_ID, {"ref": "data"}, name="data")
    ops.add_node(SQL_ID, {"sql": "SELECT category, SUM(amount) AS total FROM sales GROUP BY category", "table": "totals"}, name="totals")
    ops.connect("data.source", "totals.source")
    ops.add_node("Widgets/Select", {"default_options": ["A", "B"]}, name="pick")
    ops.add_node(FILTER_ID, {"field": "category"}, name="by_category")
    ops.connect("totals.pipeline", "by_category.pipeline")
    ops.connect("pick.selected", "by_category.value")
    ops.add_node(DATA_ID, {}, name="rows")
    ops.connect("by_category.filtered", "rows.pipeline")
    instance(ops, "pick")._widget.value = "B"
    executed.clear()
    output(ops, "totals", "pipeline").source.clear_cache()

    instance(ops, "pick")._widget.value = "A"

    assert rows(ops) == [("A", 15)]
    (query,) = data_queries(executed)
    # The filter on a grouping column goes below the GROUP BY.
    assert query.endswith(f"WHERE category = 'A' GROUP BY category LIMIT {RESULT_LIMIT}")


def test_a_filter_is_a_typed_predicate_of_the_pipeline(source):
    pipeline = table_pipeline(source, "sales")
    filtered = filtered_pipeline(filtered_pipeline(pipeline, "category", ["A", "B"]), "amount", Range(6, 20, "left"))

    assert filtered.sql_transforms == pipeline.sql_transforms
    assert [type(p) for p in filtered.predicates] == [In, Between]
    assert filtered.predicates[1].closed == "left" and filtered.predicates[1].column_type == "integer"
    assert sorted(map(tuple, fetch(filtered).values.tolist())) == [("A", 10)]
    assert pipeline.predicates == ()


def test_filter_on_a_derived_pipeline_filters_its_rows():
    source = InMemorySource(tables={"sales": pd.DataFrame({"category": ["A", "B", "A"], "amount": [10, 20, 5]})})
    parent = table_pipeline(source, "sales")
    child = parent.chain()

    filtered = filtered_pipeline(child, "category", "B")

    assert filtered.pipeline is parent and filtered.transforms == child.transforms
    assert [p.column for p in filtered.predicates] == ["category"]
    assert fetch(filtered).values.tolist() == [["B", 20]]


def test_table_node_on_a_source_without_sql_cuts_rows_after_fetching():
    source = InMemorySource(tables={"sales": pd.DataFrame({"category": ["A", "B", "A"], "amount": [10, 20, 5]})})
    editor = FlowDash(components=COMPONENTS)
    bind_source(editor, source)
    ops = DashboardOps(editor)
    ops.add_node(SOURCE_ID, {"ref": "data"}, name="data")
    ops.add_node(TABLE_ID, {"table": "sales", "limit": 2}, name="sales")
    ops.connect("data.source", "sales.source")
    ops.add_node("Widgets/Select", {"default_options": ["A", "B"]}, name="pick")
    ops.add_node(FILTER_ID, {"field": "category"}, name="by_category")
    ops.connect("sales.pipeline", "by_category.pipeline")
    ops.connect("pick.selected", "by_category.value")
    ops.add_node(DATA_ID, {}, name="rows")
    ops.connect("by_category.filtered", "rows.pipeline")
    instance(ops, "pick")._widget.value = "A"

    assert pipeline_sql(output(ops, "sales", "pipeline")) is None
    assert rows(ops) == [("A", 5), ("A", 10)]


def test_view_node_charts_the_filtered_rows(source, executed):
    ops = filtered_dashboard(source)
    ops.add_node(VIEW_ID, {"spec": SPEC}, name="chart")
    ops.connect("by_category.filtered", "chart.pipeline")
    instance(ops, "pick")._widget.value = "B"

    assert instance(ops, "chart")._last_frame["category"].to_list() == ["B"]
    assert all("WHERE" in q for q in data_queries(executed)[-1:])


@pytest.mark.parametrize("node, config, port, error", [
    (TABLE_ID, {"table": "nope"}, "pipeline", "The source has no table 'nope'. Its tables are: sales."),
    (FILTER_ID, {"field": "nope"}, "filtered", "The data has no column 'nope'. Its columns are: category, amount."),
])
def test_nodes_report_unknown_tables_and_fields(source, node, config, port, error):
    ops = filtered_dashboard(source)
    name = "sales" if node == TABLE_ID else "by_category"
    with pytest.raises(OperationError, match="was not changed") as refused:
        ops.set_config(name, config)
    assert error in str(refused.value)
    assert "failed" not in str(output(ops, "rows", "data"))

    ops.editor._apply_config_patch(ops.instance_id(name), config)
    assert error in failure(ops, name, port)
    assert "failed" in failure(ops, "rows", "data")


def test_yaml_round_trip_keeps_table_and_filter_nodes(source, executed):
    ops = filtered_dashboard(source, limit=2)
    instance(ops, "pick")._widget.value = "A"
    text = dashboard_to_yaml(ops.editor)

    editor = FlowDash(components=COMPONENTS)
    bind_source(editor, source)
    editor.import_dashboard(dashboard_from_yaml(text))
    imported = DashboardOps(editor)
    instance(imported, "pick")._widget.value = "B"

    nodes = yaml.safe_load(text)["nodes"]
    assert (nodes["sales"]["component"], nodes["sales"]["config"]) == (TABLE_ID, {"table": "sales", "limit": 2})
    assert (nodes["by_category"]["component"], nodes["by_category"]["config"]) == (FILTER_ID, {"field": "category"})
    assert rows(imported) == [("B", 20)]


def test_table_node_takes_no_sql(source):
    ops = filtered_dashboard(source)
    with pytest.raises(OperationError, match="no config field 'sql'"):
        ops.set_config("sales", {"sql": "SELECT * FROM sales"})


def test_config_checks_fetch_no_rows(source, executed):
    pipeline = table_pipeline(source, "sales")
    executed.clear()

    assert check_table_config({"table": "sales"}, {"source": source}) is None
    assert "no table 'orders'" in check_table_config({"table": "orders"}, {"source": source})
    assert check_filter_config({"field": "amount"}, {"pipeline": pipeline}) is None
    assert "no column 'price'" in check_filter_config({"field": "price"}, {"pipeline": pipeline})
    assert asyncio.run(check_sql_config({"sql": "SELECT * FROM sales"}, {"source": source})) is None
    assert "read-only" in asyncio.run(check_sql_config({"sql": "DROP TABLE sales"}, {"source": source}))
    assert "nope" in asyncio.run(check_sql_config({"sql": "SELECT nope FROM sales"}, {"source": source}))
    columns = pipeline_columns(pipeline)
    check_chart(SPEC, columns)
    with pytest.raises(ValueError, match="revenue"):
        check_chart({"mark": "bar", "encoding": {"x": {"field": "revenue"}}}, columns)
    assert asyncio.run(check_sql_config({"sql": "SELECT 1"}, {})) is None
    assert data_queries(executed) == ["SELECT * FROM sales LIMIT 0", "SELECT nope FROM sales LIMIT 0"]


def test_preview_fetches_only_when_shown_and_only_a_few_rows(executed):
    big = DuckDBSource(uri=":memory:", tables={"big": "SELECT * FROM range(1000) AS t(i)"})
    editor = FlowDash(components=COMPONENTS)
    bind_source(editor, big)
    ops = DashboardOps(editor)
    ops.add_node(SOURCE_ID, {"ref": "data"}, name="data")
    ops.add_node(TABLE_ID, {"table": "big"}, name="big")
    ops.connect("data.source", "big.source")
    view = instance(ops, "big").__panel__()
    assert data_queries(executed) == []

    view.get_root()

    assert data_queries(executed)[-1].endswith(f"LIMIT {PREVIEW_ROWS}")
    assert len(view._inner_layout[0].value) == PREVIEW_ROWS


MIXED = """SELECT * FROM (VALUES
 ('A', 1, 1.5, TRUE, DATE '2024-01-01'),
 ('a', 2, 2.5, FALSE, DATE '2024-01-02'),
 (NULL, 3, NULL, NULL, NULL),
 ('B', 10, 10.0, TRUE, DATE '2024-02-01')
) AS t(s, i, f, b, d)"""


@pytest.mark.parametrize("filters, expected", [
    ([("s", "A")], [1]),
    ([("i", np.int64(2))], [2]),
    ([("f", 2.5)], [2]),
    ([("b", True)], [1, 10]),
    ([("b", np.bool_(False))], [2]),
    ([("b", [True])], [1, 10]),
    ([("s", ["A", "B"])], [1, 10]),
    ([("s", {"A", "B"})], [1, 10]),
    ([("s", ["A", None])], [1, 3]),
    ([("f", [1.5, 10.0])], [1, 10]),
    ([("i", (2, 10))], [2, 3, 10]),
    ([("i", (2, None))], [2, 3, 10]),
    ([("i", (None, 2))], [1, 2]),
    ([("d", (dt.date(2024, 1, 1), dt.date(2024, 1, 2)))], [1, 2]),
    ([("i", [1, 5])], [1]),
    ([("i", (1, 5)), ("i", (2, 20))], [2, 3]),
    ([("s", ["A", "B"]), ("i", (1, 5))], [1]),
])
def test_filters_keep_the_same_rows_pushed_down_in_memory_and_chained(filters, expected):
    duck = DuckDBSource(uri=":memory:", tables={"t": MIXED})
    memory = InMemorySource(tables={"t": duck.execute(MIXED)})
    pipelines = [table_pipeline(duck, "t"), table_pipeline(memory, "t"), table_pipeline(memory, "t").chain()]
    for pipeline in pipelines:
        for field, value in filters:
            pipeline = filtered_pipeline(pipeline, field, value)
        assert sorted(fetch(pipeline)["i"].tolist()) == expected


@pytest.mark.parametrize("value", [(1, 2, 3), ("1", "9"), (None, None), {"a": 1}, [(1, 2)], (True, False)])
def test_filter_refuses_values_it_cannot_apply(source, value):
    pipeline = table_pipeline(source, "sales")
    with pytest.raises(ValueError, match="Cannot filter on"):
        filtered_pipeline(pipeline, "amount", value)


def test_toggle_filters_a_boolean_column(executed):
    flags = DuckDBSource(uri=":memory:", tables={"t": "SELECT * FROM (VALUES (1, TRUE), (2, FALSE), (3, TRUE)) AS t(i, b)"})
    editor = FlowDash(components=COMPONENTS)
    bind_source(editor, flags)
    ops = DashboardOps(editor)
    ops.add_node(SOURCE_ID, {"ref": "data"}, name="data")
    ops.add_node(TABLE_ID, {"table": "t"}, name="t")
    ops.connect("data.source", "t.source")
    ops.add_node("Widgets/Toggle", {}, name="flag")
    ops.add_node(FILTER_ID, {"field": "b"}, name="by_flag")
    ops.connect("t.pipeline", "by_flag.pipeline")
    ops.connect("flag.checked", "by_flag.value")
    ops.add_node(DATA_ID, {}, name="rows")
    ops.connect("by_flag.filtered", "rows.pipeline")

    instance(ops, "flag")._widget.value = True
    assert sorted(output(ops, "rows", "data")["i"].tolist()) == [1, 3]
    instance(ops, "flag")._widget.value = False
    assert output(ops, "rows", "data")["i"].tolist() == [2]
    assert data_queries(executed)[-1].endswith('WHERE "b" = FALSE LIMIT 100000')


def test_filter_node_reports_a_value_it_cannot_apply(source):
    ops = filtered_dashboard(source)
    instance(ops, "by_category").value = ("A", "B", "C")

    assert "Cannot filter on ('A', 'B', 'C')" in failure(ops, "by_category", "filtered")


def test_filter_on_a_sql_node_reads_its_whole_result_and_keeps_the_node_limit(source):
    pipeline = compile_sql(source, "SELECT * FROM sales ORDER BY amount", "q", limit=1)
    assert pipeline.data.values.tolist() == [["A", 5]]

    assert fetch(filtered_pipeline(pipeline, "category", "A")).values.tolist() == [["A", 5]]
    assert fetch(filtered_pipeline(pipeline, "category", "B")).values.tolist() == [["B", 20]]
    assert fetch(conditioned_pipeline(pipeline, [("category", ["A", "B"])]), 10).values.tolist() == [["A", 5]]


def test_fetch_stops_a_slow_query_after_the_timeout():
    slow = DuckDBSource(uri=":memory:", tables={
        "endless": "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT i FROM n WHERE i < 0",
    })
    pipeline = Pipeline(source=slow, table="endless", schema={"i": {"type": "integer"}})
    with pytest.raises(Exception, match="did not finish within 0.5 seconds"):
        fetch(pipeline, timeout=0.5)


def test_data_node_and_chart_share_one_query(source, executed):
    ops = filtered_dashboard(source)
    ops.add_node(VIEW_ID, {"spec": SPEC}, name="chart")
    ops.connect("by_category.filtered", "chart.pipeline")
    instance(ops, "pick")._widget.value = "B"
    executed.clear()
    source.clear_cache()

    instance(ops, "pick")._widget.value = "A"

    assert rows(ops) == [("A", 5), ("A", 10)]
    assert instance(ops, "chart")._last_frame.to_pandas()["category"].tolist() == ["A", "A"]
    assert len(data_queries(executed)) == 1


def test_datetime64_and_timedelta64_values_become_python_values():
    stamp = np.datetime64("2024-01-02T00:00:00.000000000")
    assert python_value(stamp) == dt.datetime(2024, 1, 2)
    assert python_value((stamp, None)) == (dt.datetime(2024, 1, 2), None)
    assert python_value(np.timedelta64(90, "s")) == dt.timedelta(seconds=90)

    events = DuckDBSource(uri=":memory:", tables={"t": "SELECT * FROM (VALUES (1, TIMESTAMP '2024-01-01 12:00'), (2, TIMESTAMP '2024-01-02 00:00')) AS t(i, ts)"})
    pipeline = filtered_pipeline(table_pipeline(events, "t"), "ts", stamp)
    assert fetch(pipeline)["i"].tolist() == [2]


class TSQLSource(DuckDBSource):
    dialect = "tsql"


def test_filters_parse_and_write_the_source_dialect():
    source = TSQLSource(uri=":memory:", tables={"q": "SELECT TOP 10 * FROM t ORDER BY i"})
    pipeline = Pipeline(source=source, table="q", schema={"i": {"type": "integer"}, "b": {"type": "boolean"}})
    pipeline = filtered_pipeline(filtered_pipeline(pipeline, "i", (2, None)), "b", True)

    assert " ".join(pipeline_sql(pipeline).split()) == (
        "SELECT TOP 100000 * FROM (SELECT TOP 10 * FROM t ORDER BY i) AS _lumen_filtered WHERE [i] >= 2 AND [b] = 1"
    )


def test_steps_over_an_ordered_sql_node_stay_legal_on_sql_server(monkeypatch):
    source = TSQLSource(uri=":memory:", tables={"t": "SELECT 1 AS i, 'A' AS category"})
    frame = pd.DataFrame({"i": [1], "category": ["A"]})
    monkeypatch.setattr(flowdash_nodes, "execute", lambda *args, **kwargs: frame)
    pipeline = compile_sql(source, "SELECT i, category FROM t ORDER BY i", "q")
    steps = {
        "filter": filtered_pipeline(pipeline, "category", "A"),
        "aggregate": transformed_pipeline(
            pipeline, SQLAggregate(columns=["i"], method="sum", write="tsql"),
            aggregate_schema(pipeline.schema, [], ["i"], "sum"), RESULT_LIMIT,
        ),
        "global filter": globally_filtered(pipeline, {"category": Predicate("category", "in", ("A",))}),
    }
    for step, piped in steps.items():
        tree = sqlglot.parse_one(pipeline_sql(piped), read="tsql")
        # SQL Server refuses an ORDER BY in a derived table unless TOP, OFFSET or FETCH depends on it.
        ordered = [select for select in tree.find_all(sqlglot.exp.Select)
                   if select is not tree and select.args.get("order")]
        assert ordered, step
        assert all(select.args.get("limit") or select.args.get("offset") for select in ordered), step


def test_refresh_runs_the_nodes_again_on_new_rows():
    source = DuckDBSource(uri=":memory:", tables=["t"], initializers=["CREATE TABLE t AS SELECT * FROM (VALUES ('A', 1)) AS v(s, i)"])
    editor = FlowDash(components=COMPONENTS)
    bind_source(editor, source)
    ops = DashboardOps(editor)
    ops.add_node(SOURCE_ID, {"ref": "data"}, name="data")
    ops.add_node(TABLE_ID, {"table": "t"}, name="t")
    ops.connect("data.source", "t.source")
    ops.add_node(DATA_ID, {}, name="rows")
    ops.connect("t.pipeline", "rows.pipeline")
    assert len(output(ops, "rows", "data")) == 1

    source._connection.execute("INSERT INTO t VALUES ('B', 2)")
    editor.param.trigger("refresh")

    assert len(output(ops, "rows", "data")) == 2


def test_fetch_without_sql_gives_up_after_the_timeout(monkeypatch):
    source = InMemorySource(tables={"t": pd.DataFrame({"i": [1]})})
    pipeline = table_pipeline(source, "t")
    monkeypatch.setattr(type(pipeline), "_compute_data", lambda self: time.sleep(2) or pd.DataFrame())

    with pytest.raises(TimeoutError, match="did not finish within 0.2 seconds"):
        fetch(pipeline, timeout=0.2)


def test_refresh_runs_each_data_query_once(executed):
    source = DuckDBSource(uri=":memory:", tables=["t"], initializers=["CREATE TABLE t AS SELECT * FROM (VALUES ('A', 1), ('B', 2)) AS v(s, i)"])
    editor = FlowDash(components=COMPONENTS)
    bind_source(editor, source)
    ops = DashboardOps(editor)
    ops.add_node(SOURCE_ID, {"ref": "data"}, name="data")
    ops.add_node(TABLE_ID, {"table": "t"}, name="t")
    ops.connect("data.source", "t.source")
    ops.add_node("Widgets/Select", {"default_options": ["A", "B"]}, name="pick")
    ops.add_node(FILTER_ID, {"field": "s"}, name="by_s")
    ops.connect("t.pipeline", "by_s.pipeline")
    ops.connect("pick.selected", "by_s.value")
    ops.add_node(DATA_ID, {}, name="rows")
    ops.connect("by_s.filtered", "rows.pipeline")
    ops.add_node(VIEW_ID, {"spec": {"mark": "bar", "encoding": {"x": {"field": "s", "type": "nominal"}}}}, name="chart")
    ops.connect("by_s.filtered", "chart.pipeline")
    executed.clear()

    editor.param.trigger("refresh")

    assert len(data_queries(executed)) == 1
    for name in ("rows", "by_s", "t", "chart"):
        ops.remove_node(name)
    assert collect(), "another thread kept collecting for 5 s"
    executed.clear()
    editor.param.trigger("refresh")
    assert executed == []


def parameterized():
    return DuckDBSource(
        uri=":memory:", tables={"t": "SELECT * FROM range(10) r(i) WHERE i >= ?"}, table_params={"t": [0]},
    )


def test_a_filter_on_a_table_that_takes_parameters_keeps_every_match_beyond_the_ceiling():
    pipeline = conditioned_pipeline(table_pipeline(parameterized(), "t", limit=5), [("i", (7, 9))], limit=5)
    assert sorted(fetch(pipeline, 5)["i"].tolist()) == [7, 8, 9]


def test_a_filter_on_a_table_that_takes_parameters_coerces_its_value_in_sql():
    pipeline = conditioned_pipeline(table_pipeline(parameterized(), "t", limit=5), [("i", "8")], limit=5)
    assert '"i" = 8' in " ".join(pipeline_sql(pipeline).split())
    assert fetch(pipeline, 5)["i"].tolist() == [8]
    with pytest.raises(ValueError, match="'i'"):
        conditioned_pipeline(table_pipeline(parameterized(), "t", limit=5), [("i", "abc")], limit=5)


def test_a_date_filter_on_text_dates_in_memory_is_refused():
    source = InMemorySource(tables={"t": pd.DataFrame({"d": ["2024-01-01", "2024-02-01"]})})
    with pytest.raises(ValueError, match="holds text"):
        fetch(conditioned_pipeline(table_pipeline(source, "t"), [("d", (dt.date(2024, 1, 1), dt.date(2024, 1, 15)))]))


def test_a_step_after_a_filter_on_a_table_that_takes_parameters_aggregates_the_matches():
    filtered = conditioned_pipeline(table_pipeline(parameterized(), "t", limit=5), [("i", (7, 9))], limit=5)
    step = SQLAggregate(columns=["i"], method="sum", write="duckdb")
    out = transformed_pipeline(filtered, step, {"i": {"type": "integer"}}, limit=5)
    assert fetch(out, 5).to_dict("records") == [{"i": 24}]


def test_a_filter_value_is_coerced_to_the_column_type_on_a_source_without_sql():
    frame = pd.DataFrame({"v": [1, 6, 10]})
    source = InMemorySource(tables={"t": frame})
    pipeline = conditioned_pipeline(table_pipeline(source, "t"), [("v", "6")])
    assert fetch(pipeline)["v"].tolist() == [6]


def test_a_bucket_predicate_keeps_its_flag_through_a_pipeline_round_trip():
    from lumen.flowdash.nodes import condition_predicate

    predicate = condition_predicate("d", (dt.date(2024, 1, 1), dt.date(2024, 1, 3)), buckets=True)
    assert isinstance(predicate, Between) and predicate.bucket
    plain = condition_predicate("d", (dt.date(2024, 1, 1), dt.date(2024, 1, 3)))
    assert not plain.bucket
    source = DuckDBSource.from_df({"t": pd.DataFrame({"d": pd.to_datetime(["2024-01-01"]), "v": [1]})})
    kept = Pipeline(source=source, table="t")._with_predicates((predicate,))
    assert kept.predicates == (predicate,) and kept.predicates[0].bucket


def test_a_filter_on_a_sql_pipeline_with_transforms_runs_before_the_row_limit():
    from lumen.transforms.base import Columns
    from lumen.transforms.sql import SQLLimit

    source = DuckDBSource.from_df({"t": pd.DataFrame({"i": range(10), "s": list("abcdefghij")})})
    pipeline = Pipeline(source=source, table="t", transforms=[Columns(columns=["i", "s"])], sql_transforms=[SQLLimit(limit=5)])
    filtered = conditioned_pipeline(pipeline, [("i", (7, 9))], limit=5)
    assert sorted(fetch(filtered, 5)["i"].tolist()) == [7, 8, 9]


@pytest.fixture(scope="module")
def large_table():
    rng = np.random.default_rng(0)
    rows = 300_000
    frame = pd.DataFrame({"a": np.arange(rows), "b": rng.random(rows), "g": rng.choice(list("abcde"), rows)})
    return DuckDBSource.from_df({"t": frame}), frame


@pytest.mark.parametrize("queryable", [False, True], ids=["pipeline", "queryable"])
@pytest.mark.parametrize("steps, read, expected", [
    ([{"op": "filter", "column": "a", "comparison": ">", "value": 250000}], len, lambda df: int((df.a > 250000).sum())),
    ([{"op": "sort", "column": "a", "ascending": False}, {"op": "head", "n": 1}],
     lambda out: int(out["a"].iloc[0]), lambda df: int(df.a.max())),
    ([{"op": "sort", "column": "a", "ascending": True}, {"op": "head", "n": 1}],
     lambda out: int(out["a"].iloc[0]), lambda df: int(df.a.min())),
    ([{"op": "group", "by": "g", "column": "b", "how": "sum"}],
     lambda out: dict(zip(out["g"], out["b"].round(6), strict=True)),
     lambda df: df.groupby("g")["b"].sum().round(6).to_dict()),
    ([{"op": "group", "by": "g", "column": "a", "how": "size", "top": 2}],
     lambda out: sorted(out["a"].tolist()), lambda df: sorted(df.g.value_counts().head(2).tolist())),
], ids=["filter", "sort-desc", "sort-asc", "group-sum", "group-size-top"])
def test_edge_steps_on_a_table_past_the_row_ceiling_see_every_row(large_table, queryable, steps, read, expected):
    from panel_flowdash.transforms import apply_transform, parse_transform

    source, frame = large_table
    pipeline = table_pipeline(source, "t")
    value = flowdash_nodes.pipeline_queryable(pipeline) if queryable else pipeline
    out = apply_transform(parse_transform(steps), value)
    if not isinstance(out, pd.DataFrame):
        out = out.to_frame().to_pandas()
    assert read(out) == expected(frame)


def test_a_sorted_queryable_keeps_the_row_ceiling_and_the_filters_before_it(executed):
    source = DuckDBSource.from_df({"t": pd.DataFrame({"a": [3, None, 1, 5, 4], "g": list("xyxyx")})})
    queryable = flowdash_nodes.QueryablePipeline(table_pipeline(source, "t"), ceiling=2)
    filtered, unapplied = queryable.apply_filters([Predicate("g", "eq", "x")])
    assert not unapplied
    out = filtered.sorted([("a", True)])
    assert isinstance(out, flowdash_nodes.QueryablePipeline)
    assert out.to_frame().to_pandas()["a"].tolist() == [4, 3]
    assert executed[-1].count("LIMIT 2") == 1
    assert queryable.sorted([("a", False)]).to_frame().to_pandas()["a"].tolist() == [1, 3]
    assert queryable.sorted([("a", True)]).to_frame(limit=5).to_pandas()["a"].tolist() == [5, 4]


def test_a_selected_queryable_fetches_only_its_columns(executed):
    source = DuckDBSource.from_df({"t": pd.DataFrame({"a": [1, 2], "b": [3, 4], "c": [5, 6]})})
    selected = flowdash_nodes.pipeline_queryable(table_pipeline(source, "t")).select(["c", "a", "missing"])
    assert list(selected.schema()) == ["c", "a"]
    assert selected.to_frame().to_pandas().to_dict("list") == {"c": [5, 6], "a": [1, 2]}
    assert executed[-1].startswith('SELECT "c", "a" FROM')


@pytest.mark.parametrize("how", ["sum", "mean", "min", "max", "count", "size"])
def test_a_grouped_pipeline_matches_flowdash_grouping_in_memory(how):
    from panel_flowdash.queryable import NarwhalsQueryable

    frame = pd.DataFrame({"g": ["x", "y", "x", None, "y", "z", "z"], "v": [1, 2, None, 4, 5, 3, 3]})
    pushed = table_pipeline(DuckDBSource.from_df({"t": frame}), "t").grouped("g", "v", how)
    assert isinstance(pushed, Pipeline)
    expected = NarwhalsQueryable(frame).grouped("g", "v", how).to_frame().to_pandas()
    assert pushed.to_frame().to_pandas().astype({"v": float}).to_dict("list") == expected.astype({"v": float}).to_dict("list")


def test_lazy_steps_on_a_pipeline_without_sql_read_its_rows():
    frame = pd.DataFrame({"a": [2, 1, 3], "g": list("xyx")})
    pipeline = table_pipeline(InMemorySource(tables={"t": frame}), "t")
    assert pipeline.sorted([("a", True)]).to_frame().to_pandas()["a"].tolist() == [3, 2, 1]
    assert pipeline.select(["g"]).to_frame().to_pandas().columns.tolist() == ["g"]
    assert pipeline.grouped("g", "a", "sum").to_frame().to_pandas().to_dict("list") == {"g": ["x", "y"], "a": [5, 1]}
