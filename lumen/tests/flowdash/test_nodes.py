import asyncio
import contextvars
import re
import threading
import time
import uuid

from functools import partial
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import param
import pytest
import yaml

pytest.importorskip("duckdb")

from panel_flowdash import FlowDash
from panel_flowdash.agent import (
    DashboardOps, OperationError, dashboard_from_yaml, dashboard_to_yaml,
)
from panel_flowdash.graph_ops import copy_nodes
from panel_flowdash.port_types import port_type_color
from panel_flowdash.ui.node_preview import hook_preview, summarize_value

from lumen._vegalite import extract_transform_as_keys, miscased_columns
from lumen.flowdash import (
    COMPONENTS, DATA_ID, FILTER_ID, PREVIEW_ROWS, RESULT_LIMIT, SOURCE_ID,
    SOURCES_KEY, SQL_ID, TABLE_ID, TABLE_VIEW_ID, VIEW_ID, SQLNode,
    bind_source, check_chart, check_query, compile_sql,
    nodes as flowdash_nodes, primed_result, result_sql, set_row_ceiling,
    unbind_source,
)
from lumen.flowdash.nodes import (
    PIPELINE_TYPE, SOURCE_TYPE, ParameterNode, SourceNode, default_table,
    fetch, table_pipeline,
)
from lumen.pipeline import Pipeline
from lumen.sources.base import BaseSQLSource, InMemorySource, QueryTimeoutError
from lumen.sources.duckdb import DuckDBSource
from lumen.tests.flowdash.util import (
    MARKUP, assert_math_off, assert_shown_as_text, markdown_html, read_output,
)

QUERY = "SELECT category, SUM(amount) AS total FROM sales GROUP BY category"
SPEC = {"mark": "bar", "encoding": {"x": {"field": "category", "type": "nominal"}, "y": {"field": "total", "type": "quantitative"}}}


def output(ops, name, port):
    return read_output(ops, name, port)


def failure(ops, name, port="data"):
    value = output(ops, name, port)
    assert not isinstance(value, Pipeline)
    return str(getattr(value, "exception", value))


def without_transient_fields(doc):
    """Return a dashboard YAML dict without transient turns or per-node ``uid``s."""
    cleaned = {k: v for k, v in doc.items() if k != "turns"}
    if cleaned.get("nodes") is not None:
        cleaned["nodes"] = {
            name: {k: v for k, v in node.items() if k != "uid"}
            for name, node in cleaned["nodes"].items()
        }
    return cleaned


def view_error(ops, name):
    return ops.editor.node_component(ops.instance_id(name))._error or ""


def place_unchecked(ops, component, config, name):
    """Place a node with a config its check would refuse, as a dashboard saved before the check existed has."""
    ops.add_node(component, {}, name=name)
    ops.editor._apply_config_patch(ops.instance_id(name), config)


def editor_with(source, ref="data"):
    editor = FlowDash(components=COMPONENTS)
    bind_source(editor, source, ref)
    ops = DashboardOps(editor)
    ops.add_node(SOURCE_ID, {"ref": ref}, name=ref)
    return ops


def dashboard(source, sql=QUERY):
    ops = editor_with(source)
    ops.add_node(SQL_ID, {"sql": sql, "table": "by_category"}, name="by_category")
    ops.connect("data.source", "by_category.source")
    ops.add_node(VIEW_ID, {"spec": SPEC}, name="chart")
    ops.connect("by_category.pipeline", "chart.data")
    return ops


@pytest.mark.parametrize("sql", [False, True], ids=["table", "sql"])
@pytest.mark.parametrize("rows", [3, 4])
def test_view_warns_only_when_the_pipeline_has_more_rows_than_the_ceiling(sql, rows, executed):
    source = DuckDBSource(uri=":memory:", tables={"nums": f"SELECT * FROM range({rows}) AS t(i)"})
    ops = editor_with(source)
    set_row_ceiling(ops.editor, 3)
    if sql:
        ops.add_node(SQL_ID, {"sql": "SELECT * FROM nums"}, name="numbers")
    else:
        ops.add_node(TABLE_ID, {"table": "nums"}, name="numbers")
    ops.connect("data.source", "numbers.source")
    ops.add_node(TABLE_VIEW_ID, {"row_limit": 3}, name="view")
    ops.connect("numbers.pipeline", "view.data")
    view = _instance(ops, "view")
    assert len(view._last_frame) == 3
    assert (view.truncation_note is not None) == (rows > 3)
    pipeline = output(ops, "numbers", "pipeline")
    assert len(fetch(pipeline)) == 3
    if sql:
        assert len(pipeline.data) == 3
        assert [q for q in executed if not q.endswith("LIMIT 0")] == ["SELECT * FROM nums LIMIT 4"]
    ops.set_config("numbers", {"limit": 2})
    assert len(view._last_frame) == 2
    assert view.truncation_note is None


def test_view_probe_reuses_rows_without_raising_the_pipeline_limit(executed):
    source = DuckDBSource(uri=":memory:", tables={"nums": "SELECT * FROM range(10) AS t(i)"})
    pipeline = table_pipeline(source, "nums", limit=3)
    query = flowdash_nodes.QueryablePipeline(pipeline, ceiling=3)
    assert len(fetch(pipeline)) == 3
    assert len(query.to_frame(limit=4)) == 4
    executed.clear()
    assert len(query.to_frame(limit=4)) == 4
    assert len(query.to_frame(limit=10)) == 3
    assert len(fetch(pipeline)) == 3
    assert not executed


def test_sql_node_runs_query_once_in_source_engine(source, executed):
    ops = dashboard(source)

    pipeline = output(ops, "by_category", "pipeline")
    data = output(ops, "by_category", "data")

    assert isinstance(pipeline, Pipeline)
    assert sorted(_instance(ops, "chart")._last_frame.rows()) == [("A", 15), ("B", 20)]
    assert sorted(map(tuple, data.values.tolist())) == [("A", 15), ("B", 20)]
    expected = " ".join(result_sql(source, QUERY, RESULT_LIMIT + 1).split())
    assert [q for q in executed if not q.endswith("LIMIT 0")] == [expected]


def test_primed_result_is_not_executed_again(source, executed):
    statement = result_sql(source, QUERY, RESULT_LIMIT + 1)
    frame = source.execute(statement)
    executed.clear()
    with primed_result(source, statement, frame):
        pipeline = compile_sql(source, QUERY, "by_category")
    assert pipeline.data is frame
    assert executed == []


def test_served_sql_node_reuses_a_primed_probe(source, executed, monkeypatch):
    monkeypatch.setattr(flowdash_nodes, "_in_served_session", lambda: True)
    sql = "SELECT * FROM sales"
    statement = result_sql(source, sql, 3)
    rows = source.execute(statement)
    executed.clear()
    with primed_result(source, statement, rows):
        node = SQLNode(source=source, sql=sql, limit=2)
    assert len(node._object.data) == 2
    query = flowdash_nodes.QueryablePipeline(node._object, ceiling=2)
    assert len(query.to_frame(limit=3)) == 3
    assert not executed


def test_a_primed_result_is_not_read_by_another_session(source, executed):
    import threading

    statement = result_sql(source, QUERY, RESULT_LIMIT + 1)
    stand_in = source.execute(statement).head(0)
    executed.clear()
    seen = []
    with primed_result(source, statement, stand_in):
        # Another session's thread running the same query runs it on the source
        other = threading.Thread(target=lambda: seen.append(compile_sql(source, QUERY, "by_category").data))
        other.start()
        other.join()
        assert compile_sql(source, QUERY, "by_category").data is stand_in
    assert seen[0] is not stand_in and len(seen[0])


async def test_a_primed_result_is_not_read_by_another_task_on_the_loop(source, executed):
    import asyncio

    statement = result_sql(source, QUERY, RESULT_LIMIT + 1)
    stand_in = source.execute(statement).head(0)
    executed.clear()
    primed, release = asyncio.Event(), asyncio.Event()

    async def session():
        with primed_result(source, statement, stand_in):
            primed.set()
            await release.wait()
            return compile_sql(source, QUERY, "by_category").data

    async def other():
        await primed.wait()
        try:
            return compile_sql(source, QUERY, "by_category").data
        finally:
            release.set()

    mine, theirs = await asyncio.gather(session(), other())
    assert mine is stand_in
    assert theirs is not stand_in and len(theirs)


def test_a_result_taken_in_a_nested_block_is_gone_after_it(source, executed):
    statement = result_sql(source, QUERY, RESULT_LIMIT + 1)
    stand_in = source.execute(statement).head(0)
    executed.clear()
    with primed_result(source, statement, stand_in):
        with primed_result(source, "SELECT 1", stand_in):
            assert compile_sql(source, QUERY, "by_category").data is stand_in
        assert executed == []
        assert compile_sql(source, QUERY, "by_category").data is not stand_in


def test_sql_node_limit_caps_rows(source):
    ops = dashboard(source, "SELECT * FROM sales")
    ops.set_config("by_category", {"limit": 2})
    assert len(output(ops, "by_category", "data")) == 2


def test_a_sql_node_tile_leaves_out_the_row_numbers_pandas_made_up(source):
    ops = dashboard(source, "SELECT * FROM sales")
    table = ops.editor.node_component(ops.instance_id("by_category"))._body()
    assert table.show_index is False
    assert list(table.value.columns) == list(output(ops, "by_category", "data").columns)


def test_a_tile_keeps_an_index_that_belongs_to_the_data():
    named = pd.DataFrame({"total": [1, 2]}, index=pd.RangeIndex(2, name="row"))
    labelled = pd.DataFrame({"total": [1, 2]}, index=["a", "b"])
    numbered = pd.DataFrame({"total": [1, 2]}).iloc[1:]
    assert flowdash_nodes.data_table(named).show_index
    assert flowdash_nodes.data_table(labelled).show_index
    assert not flowdash_nodes.data_table(numbered).show_index


def test_a_tile_leaves_out_row_numbers_a_sort_or_filter_reordered():
    sorted_rows = pd.DataFrame({"total": [3, 1, 2]}).sort_values("total")
    filtered = pd.DataFrame({"total": [3, 1, 2]}).query("total > 1")
    assert not flowdash_nodes.data_table(sorted_rows).show_index
    assert not flowdash_nodes.data_table(filtered).show_index


def test_sql_node_limit_cannot_exceed_host_ceiling():
    big = DuckDBSource(uri=":memory:", tables={"big": "SELECT * FROM range(300000) AS t(i)"})
    ops = editor_with(big)
    ops.add_node(SQL_ID, {"sql": "SELECT * FROM big", "limit": 10**12}, name="rows")
    ops.connect("data.source", "rows.source")
    assert len(output(ops, "rows", "data")) == RESULT_LIMIT

    set_row_ceiling(ops.editor, 200_000)
    ops.set_config("rows", {"limit": None})
    assert len(output(ops, "rows", "data")) == 200_000
    ops.set_config("rows", {"limit": 50})
    assert len(output(ops, "rows", "data")) == 50


def test_node_path_stops_slow_query_after_node_timeout(source, monkeypatch):
    ops = dashboard(source)
    # compile_sql binds NODE_TIMEOUT at definition time.
    timeout = 0.2
    monkeypatch.setattr(flowdash_nodes, "compile_sql", partial(compile_sql, timeout=timeout))
    endless = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT COUNT(*) FROM n, sales"
    started = time.monotonic()
    ops.set_config("by_category", {"sql": endless})
    assert "did not finish" in failure(ops, "by_category")
    assert time.monotonic() - started < flowdash_nodes.NODE_TIMEOUT


@pytest.mark.parametrize("multiple", [False, True])
def test_sql_node_reports_upstream_failure_before_checking_access(source, multiple, monkeypatch):
    failed = param.ReactiveError(ValueError("Unavailable warehouse"))
    checked = []
    monkeypatch.setattr(flowdash_nodes, "can_access_source", lambda src, ctx: checked.append(src) or True)
    node = SQLNode(source=[source, failed] if multiple else failed, sql=QUERY)
    assert checked == []
    assert node._error == "The source failed: ValueError: Unavailable warehouse"


def test_sql_node_reports_failed_source(source):
    ops = editor_with(source)
    place_unchecked(ops, SOURCE_ID, {"ref": "missing"}, "other")
    ops.add_node(SQL_ID, {"sql": QUERY}, name="q")
    ops.connect("other.source", "q.source")
    assert "The app provides no source `missing`; its sources are: `data`." in failure(ops, "q")


def test_sql_node_times_out(source):
    endless = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT COUNT(*) FROM n, sales"
    with pytest.raises(Exception, match="did not finish within 0.5 seconds"):
        compile_sql(source, endless, "endless", timeout=0.5)


def test_sql_node_table_does_not_shadow_source_table(source):
    ops = editor_with(source)
    ops.add_node(SQL_ID, {"sql": "SELECT * FROM sales WHERE amount > 5", "table": "sales"}, name="sales")
    ops.connect("data.source", "sales.source")

    assert len(output(ops, "sales", "data")) == 2


@pytest.mark.parametrize("sql, error", [
    ("DROP TABLE sales", "read-only"),
    ("SELECT 1; DELETE FROM sales", "read-only"),
    ("CREATE TABLE copy AS SELECT * FROM sales", "read-only"),
    ("INSERT INTO sales VALUES ('C', 1)", "read-only"),
    ("SELECT 42 AS answer", "reads no table"),
    ("SELECT * FROM read_text('/etc/hosts')", "READ_TEXT"),
    ("SELECT * FROM read_blob('/etc/hosts')", "READ_BLOB"),
    ("SELECT * FROM glob('/etc/*')", "GLOB"),
    ("SELECT * FROM read_csv('/etc/hosts')", "READ_CSV"),
    ("SELECT * FROM '/etc/hosts'", "not a table of this source"),
    ("SELECT * FROM 'https://example.invalid/x.parquet'", "not a table of this source"),
    ("SELECT * FROM duckdb_settings()", "duckdb_settings"),
    ("SELECT * FROM information_schema.tables", "information_schema.tables"),
    ("SELECT * FROM other_table", "not a table of this source"),
    ("WITH x AS (SELECT 1 AS x) SELECT * FROM x", "reads no table"),
    ("WITH a AS (SELECT 1 AS x), b AS (SELECT * FROM a) SELECT * FROM b", "reads no table"),
    ("WITH sales AS (SELECT 42 AS total) SELECT * FROM sales", "reads no table"),
    ("WITH unused AS (SELECT * FROM sales) SELECT 42 AS answer FROM (SELECT 1) AS t", "reads no table"),
    ("SELECT current_setting('home_directory') AS h FROM sales", "current_setting"),
    ("SELECT getenv('HOME') AS h FROM sales", "getenv"),
    ("SELECT * FROM other.sales", "not a table of this source"),
])
def test_sql_node_refuses_unsafe_queries_on_every_path(source, executed, sql, error):
    ops = editor_with(source)
    place_unchecked(ops, SQL_ID, {"sql": sql, "table": "by_category"}, "by_category")
    ops.connect("data.source", "by_category.source")
    assert error in failure(ops, "by_category")
    assert ops.preview()["nodes"]["by_category"]["outputs"]["result"]["type"] == "failure"

    ops.set_config("by_category", {"sql": QUERY})
    assert len(output(ops, "by_category", "data")) == 2
    with pytest.raises(OperationError, match="was not changed") as refused:
        ops.set_config("by_category", {"sql": sql})
    assert error in str(refused.value)
    assert ops.tile_item(ops.instance_id("by_category"))["config"]["sql"] == QUERY
    assert len(output(ops, "by_category", "data")) == 2
    ops.editor._apply_config_patch(ops.instance_id("by_category"), {"sql": sql})
    assert error in failure(ops, "by_category")
    assert any(error in issue.message for issue in ops.validate())

    text = dashboard_to_yaml(ops.editor)
    imported = FlowDash(components=COMPONENTS)
    bind_source(imported, source)
    imported.import_dashboard(dashboard_from_yaml(text))
    assert error in failure(DashboardOps(imported), "by_category")
    assert not any(word in query.upper() for query in executed for word in ("DROP", "INSERT", "CREATE", "DELETE", "/ETC/", "HTTPS:", "DUCKDB_SETTINGS", "INFORMATION_SCHEMA"))


@pytest.mark.parametrize("sql", [
    "SELECT * FROM main.sales",
    "SELECT * FROM memory.main.sales",
    "WITH a AS (SELECT * FROM sales), b AS (SELECT * FROM a) SELECT * FROM b",
    "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 3) SELECT * FROM n, sales",
])
def test_check_query_accepts(source, sql):
    check_query(sql, source)


def test_check_query_allows_ctes_and_declared_table_functions():
    fixtures = Path(__file__).parents[3] / "tests" / "evals" / "fixtures"
    orders = f"read_csv('{fixtures / 'orders.csv'}')"
    source = DuckDBSource(uri=":memory:", tables={"orders_csv": orders})

    check_query("WITH paid AS (SELECT * FROM orders_csv WHERE status = 'paid') SELECT COUNT(*) FROM paid", source)
    check_query(f"SELECT COUNT(*) FROM {orders}", source)
    with pytest.raises(ValueError, match="READ_CSV"):
        check_query(f"SELECT * FROM read_csv('{fixtures / 'refunds.json'}')", source)


def test_source_node_has_no_spec_to_build_a_source_from(source):
    ops = editor_with(source)
    with pytest.raises(OperationError, match="no config field 'spec'"):
        ops.add_node(SOURCE_ID, {"spec": {"type": "duckdb", "uri": ":memory:", "initializers": ["COPY (SELECT 1) TO 'x.csv'"]}}, name="evil")
    with pytest.raises(OperationError, match="no config field 'spec'"):
        ops.set_config("data", {"spec": {"type": "duckdb", "uri": ":memory:"}})


def test_source_node_reports_unbound_ref(source):
    ops = editor_with(source)
    with pytest.raises(OperationError, match="no source `missing`; its sources are: `data`"):
        ops.add_node(SOURCE_ID, {"ref": "missing"}, name="other")
    place_unchecked(ops, SOURCE_ID, {"ref": "missing"}, "other")

    assert "The app provides no source `missing`" in failure(ops, "other", "source")


def test_bindings_belong_to_their_editor():
    first = DuckDBSource(uri=":memory:", tables={"a_table": "SELECT 1 AS x"})
    second = DuckDBSource(uri=":memory:", tables={"b_table": "SELECT 2 AS y"})
    a, b = editor_with(first), editor_with(second)

    a.replace_yaml(a.get_dashboard())
    assert output(a, "data", "source") is first
    assert output(b, "data", "source") is second

    b.editor.dispose()
    del b
    a.replace_yaml(a.get_dashboard())
    assert output(a, "data", "source") is first

    unbound = FlowDash(components=COMPONENTS)
    unbound.import_dashboard(dashboard_from_yaml(dashboard_to_yaml(a.editor)))
    assert "provides no Lumen sources" in failure(DashboardOps(unbound), "data", "source")


def test_yaml_round_trip_reruns_pushed_down_query(source, executed):
    text = dashboard_to_yaml(dashboard(source).editor)
    executed.clear()

    editor = FlowDash(components=COMPONENTS)
    bind_source(editor, source)
    editor.import_dashboard(dashboard_from_yaml(text))
    ops = DashboardOps(editor)

    exported = dashboard_to_yaml(editor)
    before_doc = yaml.safe_load(text)
    after_doc = yaml.safe_load(exported)
    assert without_transient_fields(after_doc) == without_transient_fields(before_doc)
    # Importing onto a fresh editor allocates fresh UUIDv4 node uids (panel-flowdash#505).
    before_nodes = before_doc["nodes"]
    after_nodes = after_doc["nodes"]
    if any("uid" in node for node in before_nodes.values()) or any("uid" in node for node in after_nodes.values()):
        before_uids = {name: node.get("uid") for name, node in before_nodes.items()}
        after_uids = {name: node.get("uid") for name, node in after_nodes.items()}
        for uids in (before_uids, after_uids):
            assert all(isinstance(uid, str) and uuid.UUID(uid).version == 4 for uid in uids.values())
            assert len(set(uids.values())) == len(uids)
        assert set(after_uids.values()).isdisjoint(before_uids.values())
    data_node = before_nodes["data"]
    assert (data_node["component"], data_node["config"]) == (SOURCE_ID, {"ref": "data"})
    assert len(_instance(ops, "chart")._last_frame) == len(output(ops, "by_category", "data")) == 2
    assert executed == [" ".join(result_sql(source, QUERY, RESULT_LIMIT + 1).split())]


@pytest.mark.parametrize("spec, error", [
    ({**SPEC, "data": {"url": "https://example.invalid/x.csv"}}, "remove `data`"),
    ({"mark": "image", "encoding": {"url": {"value": "https://example.invalid/i.png"}}}, "URLs"),
    ({**SPEC, "encoding": {**SPEC["encoding"], "href": {"value": "https://example.invalid/"}}}, "URLs"),
    ({"mark": "bar", "encoding": {"x": {"field": "revenue", "type": "nominal"}}}, "revenue"),
])
def test_view_node_checks_spec_on_every_path(source, spec, error):
    ops = dashboard(source)
    with pytest.raises(OperationError, match="was not changed") as refused:
        ops.set_config("chart", {"spec": spec})
    assert error in str(refused.value)
    ops.editor._apply_config_patch(ops.instance_id("chart"), {"spec": spec})
    assert error in view_error(ops, "chart")

    ops.add_node(VIEW_ID, {"spec": spec}, name="other_chart")
    ops.connect("by_category.pipeline", "other_chart.data")
    assert error in view_error(ops, "other_chart")


@pytest.mark.parametrize("spec", [
    {"layer": [SPEC, {"mark": "rule", "data": {"values": [{"total": 1}]}, "encoding": {"y": {"field": "total", "type": "quantitative"}}}]},
    {**SPEC, "data": {"sequence": {"start": 0, "stop": 10}}},
    {**SPEC, "datasets": {"x": [{"total": 1}]}},
    {**SPEC, "transform": [{"lookup": "category", "from": {"data": {"name": "other"}, "key": "category", "fields": ["total"]}}]},
])
def test_check_chart_refuses_data_at_any_depth(spec):
    with pytest.raises(ValueError, match="remove `data` and `datasets`"):
        check_chart(spec, ["category", "total"])


def _case_refusal(*transform, columns=("Kind", "year", "it is", "Value")):
    """What ``check_chart`` refuses a chart with ``transform`` with, or None."""
    try:
        check_chart({"mark": "point", "transform": list(transform), "encoding": {"x": {"field": columns[0]}}}, list(columns))
    except ValueError as exc:
        return str(exc)
    return None


@pytest.mark.parametrize("transform, names", [
    ([{"filter": "datum.Year >= 1990 && datum.Kind == 'a'"}], "'Year' should be 'year'."),
    ([{"calculate": "datum[ 'It Is' ] + datum.year", "as": "sum"}], "'It Is' should be 'it is'."),
    ([{"filter": {"and": [{"not": "datum.Year > 1990"}, {"field": "Kind", "equal": "a"}]}}], "'Year' should be 'year'."),
    ([{"filter": {"or": ["datum.Year / 10 > 199", "datum.Kind == 'a'"]}}], "'Year' should be 'year'."),
    ([{"aggregate": [{"op": "count", "as": "n"}], "groupby": ["year"]}, {"filter": "datum.Year > 1990"}], "'Year' should be 'year'."),
    ([{"joinaggregate": [{"op": "count", "as": "n"}]}, {"filter": "datum.Year > 1990"}], "'Year' should be 'year'."),
    ([{"calculate": "datum.Year + 1", "as": "next"}, {"filter": "datum.next >= 1990"}], "'Year' should be 'year'."),
    ([{"window": [{"op": "rank", "as": "rank"}]}, {"filter": "datum.rank < 5 && datum.kind == 'a'"}], "'kind' should be 'Kind'."),
])
def test_check_chart_names_the_column_an_expression_reads_by_the_wrong_case(transform, names):
    assert (_case_refusal(*transform) or "accepted").endswith(names)


def test_check_chart_checks_the_case_of_names_in_every_view():
    view = {**SPEC, "transform": [{"filter": "datum.Total > 1"}]}
    with pytest.raises(ValueError, match="'Total' should be 'total'"):
        check_chart({"hconcat": [SPEC, {"layer": [SPEC, view]}]}, ["category", "total"])


@pytest.mark.parametrize("transform", [
    [{"filter": "datum.other > 1 || datum.Kind == 'datum.Year' || datum.Kind == \"datum.Year\" || event.datum.Year"}],
    [{"joinaggregate": [{"op": "mean", "field": "year"}]}, {"filter": "datum.value > 1"}],
    [{"window": [{"op": "rank", "as": None}]}, {"filter": "datum.value > 1"}],
    [{"window": [{"op": "rank", "as": ""}]}, {"filter": "datum.value > 1"}],
    [{"calculate": "datum.year + 1", "as": "Next"}, {"filter": "datum.next > 1"}],
    [{"calculate": "datum.year + 1", "as": "Year"}, {"filter": "datum.Year > 1 && datum.YEAR > 1"}],
    [{"fold": ["year"]}, {"filter": "datum.value > 1"}],
    [{"filter": "test(/datum.Year/, datum.Kind) || datum.Kind == 'a'"}],
    [{"calculate": "isDefined(datum.Year) ? datum.Year : datum.year", "as": "y"}],
    [{"filter": "datum.Year == '" + "\\'" * 50_000}],
])
def test_check_chart_accepts_other_names_an_expression_reads(transform):
    assert "wrong case" not in (_case_refusal(*transform) or "")


def test_an_alias_that_is_no_text_is_ignored():
    transform = [{"aggregate": [{"op": "count", "as": {}}]}, {"filter": "datum.Year > 1"}]
    assert miscased_columns({"transform": transform}, ["year"]) == {}
    assert extract_transform_as_keys(transform) == []


def test_check_chart_accepts_a_name_two_columns_or_a_map_feature_may_mean():
    assert _case_refusal({"filter": "datum.YEAR > 1"}, columns=("year", "Year")) is None
    features = "datum.id > 1 && datum.type == 'Feature' && datum.properties.Year > 1 && isValid(datum.geometry)"
    assert _case_refusal({"filter": features}, columns=("ID", "Type", "Properties", "Geometry")) is None


def test_source_node_picks_up_a_binding_made_after_import(source):
    text = dashboard_to_yaml(dashboard(source).editor)
    editor = FlowDash(components=COMPONENTS)
    editor.import_dashboard(dashboard_from_yaml(text))
    ops = DashboardOps(editor)
    assert "editor_options = {\"context\": {\"lumen.sources\"" in failure(ops, "data", "source")

    bind_source(editor, source)
    assert output(ops, "data", "source") is source
    assert len(output(ops, "by_category", "data")) == 2


def test_a_sql_node_refuses_a_pipeline_on_its_source_input(source):
    ops = dashboard(source)
    ops.add_node(TABLE_ID, {"table": "sales"}, name="rows")
    ops.connect("data.source", "rows.source")
    ops.add_node(SQL_ID, {"sql": "SELECT 1 AS x FROM sales"}, name="other")

    with pytest.raises(OperationError, match="Only the result of a SQL or metric node can be queried"):
        ops.connect("rows.pipeline", "other.source")


def _instance(ops, name):
    return ops.editor.node_component(ops.instance_id(name))


def test_source_node_preview_uses_cached_schema_without_querying(source, executed):
    ops = editor_with(source)
    node = _instance(ops, "data")
    executed.clear()

    assert node.__flowdash_preview__() == "1 table: sales"
    assert executed == []

    source.get_schema("sales")
    executed.clear()

    cached = node.__flowdash_preview__(output="source")
    assert list(cached.columns) == ["table", "rows", "columns", "column names"]
    assert cached.to_dict("records") == [
        {"table": "sales", "rows": 3, "columns": 2, "column names": "category, amount"}
    ]
    assert executed == []

    preview = hook_preview(node)
    assert preview is not None and preview.kind == "table"


def test_source_node_preview_in_memory_and_error_states(source):
    mem = InMemorySource(tables={"items": pd.DataFrame({"a": [1, 2, 3, 4], "b": ["x", "y", "z", "w"]})})
    ops = editor_with(mem)
    preview = _instance(ops, "data").__flowdash_preview__()
    assert preview.to_dict("records") == [{"table": "items", "rows": 4, "columns": 2, "column names": "a, b"}]

    ops.add_node(SOURCE_ID, {}, name="empty")
    assert _instance(ops, "empty").__flowdash_preview__() is None

    place_unchecked(ops, SOURCE_ID, {"ref": "missing"}, "broken")
    assert _instance(ops, "broken").__flowdash_preview__() is None


def test_sql_node_preview_returns_dataframe_without_requerying(source, executed):
    ops = dashboard(source)
    node = _instance(ops, "by_category")
    executed.clear()

    for arg in (None, "data", "pipeline"):
        frame = node.__flowdash_preview__() if arg is None else node.__flowdash_preview__(output=arg)
        assert isinstance(frame, pd.DataFrame)
        assert not isinstance(frame, Pipeline)
        assert len(frame) == 2
    assert executed == []

    rendered = hook_preview(node)
    assert rendered is not None and rendered.kind == "table"
    assert "<Pipeline" not in rendered.html

    ops.add_node(SQL_ID, {}, name="empty_sql")
    assert _instance(ops, "empty_sql").__flowdash_preview__() is None

    place_unchecked(ops, SQL_ID, {"sql": "DROP TABLE sales"}, "bad_sql")
    ops.connect("data.source", "bad_sql.source")
    assert _instance(ops, "bad_sql").__flowdash_preview__() is None


def numbers_editor(rows=120):
    big = DuckDBSource(uri=":memory:", tables={
        "nums": f"SELECT i, CASE WHEN i % 2 = 0 THEN 'even' ELSE 'odd' END AS kind FROM range({rows}) AS t(i)"
    })
    ops = editor_with(big)
    ops.add_node(TABLE_ID, {"table": "nums"}, name="nums")
    ops.connect("data.source", "nums.source")
    return big, ops


def slow_queries(monkeypatch, source, delay):
    """Make each query of ``source`` take ``delay`` seconds longer, counting them."""
    calls = []
    original = source.execute_with_timeout

    async def slow(sql, timeout, *args, **kwargs):
        calls.append(sql)
        await asyncio.sleep(delay)
        return await original(sql, timeout, *args, **kwargs)

    monkeypatch.setattr(source, "execute_with_timeout", slow)
    return calls


def refreshes(node):
    revisions = []
    node.param.watch(lambda event: revisions.append(event.new), "_preview_rev")
    return revisions


def test_table_and_filter_node_previews_cap_rows_and_cache(executed):
    _, ops = numbers_editor()
    ops.add_node(FILTER_ID, {"field": "kind"}, name="filtered")
    ops.connect("nums.pipeline", "filtered.pipeline")
    ops.add_node("Widgets/Select", {"default_options": ["even", "odd"]}, name="pick")
    ops.connect("pick.selected", "filtered.value")
    _instance(ops, "pick")._widget.value = "even"

    table_node = _instance(ops, "nums")
    filter_node = _instance(ops, "filtered")
    executed.clear()

    t1 = table_node.__flowdash_preview__()
    assert isinstance(t1, pd.DataFrame) and len(t1) == PREVIEW_ROWS
    after_first = list(executed)
    assert len(after_first) == 1

    t2 = table_node.__flowdash_preview__(output="pipeline")
    assert len(t2) == PREVIEW_ROWS
    assert executed == after_first

    f1 = filter_node.__flowdash_preview__(output="filtered")
    assert isinstance(f1, pd.DataFrame) and len(f1) == PREVIEW_ROWS
    assert set(f1["kind"]) == {"even"}
    after_filter = list(executed)

    f2 = filter_node.__flowdash_preview__()
    assert len(f2) == PREVIEW_ROWS
    assert executed == after_filter

    assert hook_preview(table_node).kind == "table"
    assert hook_preview(filter_node).kind == "table"

    ops.add_node(TABLE_ID, {}, name="empty_table")
    ops.add_node(FILTER_ID, {}, name="empty_filter")
    assert _instance(ops, "empty_table").__flowdash_preview__() is None
    assert _instance(ops, "empty_filter").__flowdash_preview__() is None

    place_unchecked(ops, TABLE_ID, {"table": "missing_tbl"}, "bad_table")
    ops.connect("data.source", "bad_table.source")
    assert _instance(ops, "bad_table").__flowdash_preview__() is None


def test_compiled_query_preview_does_not_claim_a_capped_count_is_exact(source):
    pipeline = compile_sql(source, "SELECT * FROM sales", "subset", limit=2)
    assert summarize_value(flowdash_nodes._fetched_preview(pipeline)) == "2+ rows, 2 columns"


@pytest.mark.parametrize("compiled", [False, True])
def test_fetch_isolates_each_reader_of_one_pipeline(source, compiled):
    pipeline = compile_sql(source, "SELECT * FROM sales", "subset") if compiled else table_pipeline(source, "sales")
    first = fetch(pipeline)
    expected = first.copy()
    first["amount"].array[0] = 999
    fetch(pipeline, 1)["amount"].array[0] = 888
    flowdash_nodes._fetched_preview(pipeline)["amount"].array[0] = 777
    pd.testing.assert_frame_equal(fetch(pipeline), expected)
    if compiled:
        pd.testing.assert_frame_equal(pipeline.data, expected)


def test_isolation_leaves_opaque_results_alone():
    result = threading.Lock()
    assert flowdash_nodes._isolated(result) is result


def test_isolation_clones_polars_frames():
    pl = pytest.importorskip("polars")
    frame = pl.DataFrame({"value": [1]})
    other = flowdash_nodes._isolated(frame)
    other[0, "value"] = 2
    assert frame[0, "value"] == 1


def test_fetch_isolates_nested_values_on_the_same_pipeline():
    source = DuckDBSource(uri=":memory:", tables={"items": "SELECT [1, 2] AS ids"})
    pipeline = table_pipeline(source, "items")
    fetch(pipeline).at[0, "ids"][0] = 999
    assert list(fetch(pipeline).at[0, "ids"]) == [1, 2]


def test_table_preview_caption_counts_rows_not_the_preview_cap():
    _, ops = numbers_editor(rows=120)
    node = _instance(ops, "nums")

    capped = node.__flowdash_preview__()
    assert len(capped) == PREVIEW_ROWS
    assert summarize_value(capped) == f"{PREVIEW_ROWS}+ rows, 2 columns"
    assert f"{PREVIEW_ROWS} rows" not in hook_preview(node).html

    # Once a reader has fetched all the rows, the caption gives their number.
    ops.add_node(DATA_ID, {}, name="rows")
    ops.connect("nums.pipeline", "rows.pipeline")
    full = node.__flowdash_preview__()
    assert len(full) == PREVIEW_ROWS
    assert summarize_value(full) == "120 rows, 2 columns"
    assert type(full.head(2)) is pd.DataFrame

    ops.set_config("nums", {"limit": 10})
    assert summarize_value(_instance(ops, "nums").__flowdash_preview__()) == "10 rows, 2 columns"


def test_table_preview_on_the_event_loop_does_not_wait_for_a_slow_query(monkeypatch):
    big, ops = numbers_editor()
    node = _instance(ops, "nums")
    calls = slow_queries(monkeypatch, big, 1)
    revisions = refreshes(node)

    async def card_refreshes():
        started = time.monotonic()
        first = node.__flowdash_preview__()
        again = node.__flowdash_preview__()
        waited = time.monotonic() - started
        await asyncio.wrap_future(flowdash_nodes._preview_future(node._object))
        for _ in range(3):
            await asyncio.sleep(0)
        return first, again, waited

    first, again, waited = asyncio.run(card_refreshes())

    assert waited < 0.5
    assert first == again == "Fetching rows..."
    assert len(calls) == 1
    # The card refreshes once the rows are there, and then shows them without another query.
    assert revisions == [1]
    rows = node.__flowdash_preview__()
    assert len(rows) == PREVIEW_ROWS
    assert len(calls) == 1


def test_filter_preview_fetches_only_the_latest_value(monkeypatch):
    big, ops = numbers_editor()
    ops.add_node(FILTER_ID, {"field": "kind"}, name="filtered")
    ops.connect("nums.pipeline", "filtered.pipeline")
    node = _instance(ops, "filtered")
    slow_queries(monkeypatch, big, 0.3)
    revisions = refreshes(node)

    async def drag():
        futures = []
        for value in ("even", "odd", "even", "odd"):
            node.value = value
            assert node.__flowdash_preview__() == "Fetching rows..."
            futures.append(flowdash_nodes._preview_future(node._object))
        for future in futures:
            if not future.cancelled():
                await asyncio.wrap_future(future)
        for _ in range(3):
            await asyncio.sleep(0)
        return futures

    futures = asyncio.run(drag())

    assert any(future.cancelled() for future in futures)
    assert revisions == [1]
    assert set(node.__flowdash_preview__()["kind"]) == {"odd"}


def test_failed_preview_is_kept_and_not_queried_again(monkeypatch, caplog):
    big, ops = numbers_editor()
    node = _instance(ops, "nums")
    calls = []

    async def failing(sql, timeout, *args, **kwargs):
        calls.append(sql)
        raise TimeoutError(f"The query did not finish within {timeout} seconds.\nMore detail")

    monkeypatch.setattr(big, "execute_with_timeout", failing)

    with caplog.at_level("ERROR"):
        assert node.__flowdash_preview__() == "No preview: The query did not finish within 5 seconds."
        preview = hook_preview(node)
    assert preview is not None and "No preview" in preview.html
    assert len(calls) == 1
    assert not [r for r in caplog.records if r.levelname == "ERROR"]

    async def card_refresh():
        return node.__flowdash_preview__()

    assert asyncio.run(card_refresh()).startswith("No preview")
    assert len(calls) == 1

    flowdash_nodes.forget(node._object)
    node.__flowdash_preview__()
    assert len(calls) == 2


def test_data_node_preview(source):
    ops = editor_with(source)
    ops.add_node(TABLE_ID, {"table": "sales"}, name="sales")
    ops.connect("data.source", "sales.source")
    ops.add_node(DATA_ID, {}, name="rows")
    ops.connect("sales.pipeline", "rows.pipeline")

    node = _instance(ops, "rows")
    frame = node.__flowdash_preview__(output="data")
    assert isinstance(frame, pd.DataFrame) and len(frame) == 3
    assert hook_preview(node).kind == "table"

    ops.add_node(DATA_ID, {}, name="empty_data")
    assert _instance(ops, "empty_data").__flowdash_preview__() is None


def chart_editor():
    big = DuckDBSource(uri=":memory:", tables={"pts": "SELECT i AS x, i * 2 AS y FROM range(80) AS t(i)"})
    ops = editor_with(big)
    ops.add_node(TABLE_ID, {"table": "pts"}, name="pts")
    ops.connect("data.source", "pts.source")
    spec = {"mark": "line", "encoding": {"x": {"field": "x", "type": "quantitative"}, "y": {"field": "y", "type": "quantitative"}}}
    ops.add_node(VIEW_ID, {"spec": spec}, name="chart")
    ops.connect("pts.pipeline", "chart.data")
    return ops


def test_sql_is_a_code_field_and_the_view_spec_uses_the_spec_editor():
    assert SQLNode.param.sql.metadata == {"flowdash": {"widget": "code", "language": "sql"}}


@pytest.mark.parametrize("port", [SOURCE_TYPE, PIPELINE_TYPE])
def test_lumen_ports_follow_the_theme(port):
    assert port_type_color(port, dark=True) != port_type_color(port, dark=False)


def test_sql_completions_offer_tables_and_columns(source):
    choices = flowdash_nodes.Choices
    words = flowdash_nodes.sql_completions({"sql": ""}, {"source": source})["sql"]
    assert isinstance(words, choices) and not words.restrict
    assert set(words.values()) >= {"sales", "category", "amount"}
    assert words.types["sales"] == "table"
    assert flowdash_nodes.sql_completions({}, {}) is None


def test_sql_preview_shows_the_result_rows(source):
    ops = dashboard(source)
    node = _instance(ops, "by_category")
    assert node.__flowdash_preview__(output="result") is node._object.data
    assert node.__flowdash_preview__() is node._object.data


def test_sql_error_names_line_and_column_and_clears_on_a_fix(source):
    node = SQLNode(source=source, sql="SELECT category,\n  amout FROM sales")
    assert node._error.startswith("Line 2, column 3: ")
    assert "\x1b" not in node._error
    node.sql = QUERY
    assert node._error is None and node._object is not None


@pytest.mark.parametrize("served", [False, True])
async def test_sql_refresh_publishes_one_state_per_result(source, monkeypatch, served):
    node = SQLNode(source=source, sql=QUERY)
    monkeypatch.setattr(flowdash_nodes, "_in_served_session", lambda: served)
    states = []
    updated = asyncio.Event()

    def record(*events):
        states.append((node._object is not None, node._error is not None))
        if node._object is not None or node._error is not None:
            updated.set()

    node.param.watch(record, ["_object", "_error"])
    for sql in ("SELECT nope FROM sales", QUERY):
        updated.clear()
        node.sql = sql
        await asyncio.wait_for(updated.wait(), timeout=5)
    assert states == [(False, True), (True, False)]


async def test_rejected_document_callback_is_not_run_elsewhere():
    class ClosedDocument:
        def add_next_tick_callback(self, callback):
            raise RuntimeError("closed")

    called = []
    closed = asyncio.new_event_loop()
    closed.close()
    for doc, loop in ((ClosedDocument(), None), (ClosedDocument(), asyncio.get_running_loop()), (None, closed)):
        await asyncio.to_thread(flowdash_nodes._schedule, lambda: called.append(True), doc, loop)
    assert not called


async def test_sql_node_runs_the_query_off_the_event_loop(source, monkeypatch):
    loop_thread = threading.get_ident()
    threads = []
    compile_sql_ = flowdash_nodes.compile_sql

    def recording(*args, **kwargs):
        threads.append(threading.get_ident())
        return compile_sql_(*args, **kwargs)

    monkeypatch.setattr(flowdash_nodes, "compile_sql", recording)
    monkeypatch.setattr(flowdash_nodes, "_in_served_session", lambda: True)
    node = SQLNode(source=source, sql=QUERY)
    assert node._object is None
    for _ in range(200):
        if node._object is not None:
            break
        await asyncio.sleep(0.01)
    assert node._object is not None and len(node._object.data) == 2
    assert threads and loop_thread not in threads

    node.sql = "SELECT nope FROM sales"
    node.sql = QUERY
    for _ in range(200):
        await asyncio.sleep(0.01)
        if len(threads) == 3 and node._object is not None:
            break
    await asyncio.sleep(0.05)
    assert node._error is None and len(node._object.data) == 2


async def test_sql_node_outside_a_served_session_resolves_at_once(source):
    node = SQLNode(source=source, sql=QUERY)
    assert node._object is not None and len(node._object.data) == 2


def test_source_preview_without_stored_sizes_names_the_tables(source):
    ops = editor_with(source)
    preview = _instance(ops, "data").__flowdash_preview__()
    assert preview == "1 table: sales"


@pytest.mark.parametrize("sql, value", [
    ("SELECT SUM(amount) FROM sales", 35),
    ("SELECT AVG(amount) AS mean FROM sales", 35 / 3),
    ("SELECT SUM(amount) FROM sales WHERE category = 'Z'", None),
])
def test_sql_node_value_is_the_cell_of_a_one_by_one_result(source, sql, value):
    ops = dashboard(source, sql)
    result = output(ops, "by_category", "value")
    assert result is None if value is None else result == pytest.approx(value)


@pytest.mark.parametrize("sql, reason", [
    (QUERY, "one row and one column, e.g. SELECT SUM(x) FROM t; this query returns 2 rows and 2 columns"),
    ("SELECT MAX(category) FROM sales", "needs a numeric result; the query's 'max(category)' is str 'B'"),
])
def test_sql_node_value_refuses_other_results(source, sql, reason):
    ops = dashboard(source, sql)
    with pytest.raises(ValueError, match=re.escape(reason)):
        output(ops, "by_category", "value")
    assert isinstance(output(ops, "by_category", "result"), Pipeline)
    ops.add_node("Widgets/KPI", {"label": "Total"}, name="kpi")
    with pytest.raises(OperationError, match=re.escape(reason)):
        ops.connect("by_category.result", "kpi.value")


def test_sql_node_value_feeds_a_kpi(source):
    ops = dashboard(source, "SELECT SUM(amount) AS total FROM sales")
    ops.add_node("Widgets/KPI", {"label": "Total"}, name="kpi")
    ops.connect("by_category.result", "kpi.value")
    assert ops.editor.node_component(ops.instance_id("kpi")).value == 35


def test_sql_field_is_labelled_sql():
    assert SQLNode.param.sql.label == "SQL"


def test_binding_a_source_tells_the_editor_its_context_changed():
    editor = FlowDash(components=COMPONENTS, notifications=False)
    changes = []
    editor.param.watch(changes.append, "context")
    source = InMemorySource(tables={"items": pd.DataFrame({"a": [1]})})
    bind_source(editor, source, "extra")
    unbind_source(editor, "extra")
    assert len(changes) == 2 and "extra" not in editor.context.get(flowdash_nodes.SOURCES_KEY, {})


def test_a_table_node_switches_tables_after_the_source_drops_the_old_one():
    source = DuckDBSource(uri=":memory:", tables={
        "t": "SELECT 'A' AS category, 10 AS amount",
        "u": "SELECT 'B' AS category, 20 AS amount UNION ALL SELECT 'C', 30",
    })
    ops = editor_with(source)
    ops.add_node(TABLE_ID, {"table": "t"}, name="table")
    ops.connect("data.source", "table.source")
    ops.add_node(VIEW_ID, {"spec": {"mark": "bar", "encoding": {"x": {"field": "category", "type": "nominal"}}}}, name="chart")
    ops.connect("table.pipeline", "chart.data")
    assert len(flowdash_nodes.fetch(_instance(ops, "table")._object)) == 1

    del source.tables["t"]
    node = _instance(ops, "table")
    # Set on the node, since the editor reports what a change raises rather than raising it.
    node.table = "u"
    assert node._error is None
    assert len(flowdash_nodes.fetch(node._object)) == 2
    ops.editor.dispose()


def test_a_replaced_pipeline_s_late_preview_is_not_shared(monkeypatch):
    from bokeh.document import Document
    from panel.io.state import set_curdoc

    from lumen.flowdash.audit import in_session

    source = DuckDBSource(
        uri=":memory:", initializers=["CREATE TABLE t AS SELECT 1 AS id", "CREATE TABLE u AS SELECT 3 AS id"],
        tables=["t", "u"],
    )
    executing = flowdash_nodes.execute
    returned, resume = threading.Event(), threading.Event()

    def paused(*args, **kwargs):
        result = executing(*args, **kwargs)
        if threading.current_thread() is not threading.main_thread():
            returned.set()
            assert resume.wait(10)
        return result

    with set_curdoc(Document()):
        ops = editor_with(source)
        ops.add_node(TABLE_ID, {"table": "t"}, name="table")
        ops.connect("data.source", "table.source")
        node = _instance(ops, "table")
        monkeypatch.setattr(flowdash_nodes, "execute", paused)
        worker = threading.Thread(target=in_session(node.__flowdash_preview__))
        worker.start()
        assert returned.wait(10)
        source._connection.execute("INSERT INTO t VALUES (2)")
        node.table = "u"
        resume.set()
        worker.join(10)
        assert not worker.is_alive()
        monkeypatch.setattr(flowdash_nodes, "execute", executing)

        node.table = "t"
        assert flowdash_nodes.fetch(node._object)["id"].tolist() == [1, 2]
        ops.editor.dispose()



def test_a_copied_chain_reads_the_rows_its_original_reads():
    source = DuckDBSource(uri=":memory:", tables={
        "t": "SELECT * FROM (VALUES (1)) AS v(x)",
        "dist_2": "SELECT * FROM (VALUES (12)) AS v(x)",
    })
    ops = editor_with(source)
    mid_sql = "SELECT x FROM dist"
    ops.add_node(SQL_ID, {"sql": "SELECT x FROM t", "table": "dist"}, name="dist")
    ops.connect("data.source", "dist.source")
    ops.add_node(SQL_ID, {"sql": mid_sql, "table": ""}, name="mid")
    ops.connect("dist.result", "mid.source")
    ops.add_node(SQL_ID, {"sql": f"SELECT x + 1 AS x FROM {default_table(mid_sql)}", "table": "endq"}, name="endq")
    ops.connect("mid.result", "endq.source")
    model = ops.editor.to_model()
    copied = copy_nodes(model, ["endq"], model, reuse={"data": "data"})
    assert copied.id_map == {"data": "data", "dist": "dist_2", "mid": "mid_2", "endq": "endq_2"}
    ops.editor.load_model(model)
    ops = DashboardOps(ops.editor)
    rows = {
        name: list(ops.node_output(f"{name}.data")["x"])
        for name in ("dist", "mid", "endq", "dist_2", "mid_2", "endq_2")
    }
    assert rows == {"dist": [1], "mid": [1], "endq": [2], "dist_2": [1], "mid_2": [1], "endq_2": [2]}
    ops.editor.dispose()


def test_a_parameter_node_shows_its_name_and_value_as_text():
    assert_shown_as_text(markdown_html(ParameterNode(parameter="since", value=MARKUP)._body()))
    # The parameter's name stays a code span, whatever backticks it holds, and the
    # pane keeps MathJax off so the math inside the span stays as typed.
    pane = ParameterNode(parameter=MARKUP, value=2)._body()
    assert_math_off(pane)
    body = markdown_html(pane)
    assert "<code>&lt;img src=x onerror=alert(1)&gt; $$\\style{color:red}{x}$$ `tick`</code> = 2" in body
    assert "<code>since</code> = 2" in markdown_html(ParameterNode(parameter="since", value=2)._body())


def test_a_source_node_shows_its_ref_and_tables_as_text():
    source = DuckDBSource(uri=":memory:", tables={"orders": "SELECT 1 AS x"}, name="shop")
    node = SourceNode()
    node._context = {SOURCES_KEY: {MARKUP: source}}
    node.ref = MARKUP
    assert node._error is None
    pane = node._body()
    assert_math_off(pane)
    assert_shown_as_text(markdown_html(pane))
    data = InMemorySource(tables={MARKUP: pd.DataFrame({"x": [1]})}, name="mem")
    node = SourceNode()
    node._context = {SOURCES_KEY: {"mem": data}}
    node.ref = "mem"
    assert node._error is None
    pane = node._body()
    assert_math_off(pane)
    assert_shown_as_text(markdown_html(pane))


class _SleepingSQLSource(BaseSQLSource):
    """A source whose driver cannot cancel: each query sleeps ``delay`` seconds in its worker."""

    delay = param.Number(default=0.25)

    def execute(self, sql_query, params=None, *args, **kwargs):
        time.sleep(self.delay)
        return pd.DataFrame({"value": [_QUERY_CONTEXT.get()]})


_QUERY_CONTEXT = contextvars.ContextVar("_QUERY_CONTEXT", default=None)


def test_execute_returns_at_the_deadline_of_a_source_that_cannot_cancel():
    source = _SleepingSQLSource()
    for _ in range(3):
        begin = time.monotonic()
        with pytest.raises(QueryTimeoutError, match=re.escape("0.01 seconds")):
            flowdash_nodes.execute(source, "SELECT 1", 0.01)
        assert time.monotonic() - begin < 0.15


def test_execute_runs_the_query_in_the_callers_context():
    token = _QUERY_CONTEXT.set("caller")
    try:
        assert flowdash_nodes.execute(_SleepingSQLSource(delay=0), "SELECT 1", 5)["value"].tolist() == ["caller"]
    finally:
        _QUERY_CONTEXT.reset(token)


def test_execute_deadline_covers_time_queued_behind_abandoned_queries(monkeypatch):
    from lumen import util
    monkeypatch.setitem(util._LOOPS, "sql", util._LoopThread("lumen-sql-test", 2))
    source = _SleepingSQLSource(delay=1)
    # More abandoned statements than the query workers: each keeps its worker until it returns
    for _ in range(4):
        with pytest.raises(QueryTimeoutError):
            flowdash_nodes.execute(source, "SELECT 1", 0.01)
    begin = time.monotonic()
    with pytest.raises(QueryTimeoutError):
        flowdash_nodes.execute(_SleepingSQLSource(delay=0), "SELECT 1", 0.1)
    assert time.monotonic() - begin < 0.5
    time.sleep(1.2)
    assert flowdash_nodes.execute(_SleepingSQLSource(delay=0), "SELECT 1", 1)["value"].tolist() == [None]


def test_abandoned_computes_leave_sql_queries_their_workers(monkeypatch):
    from types import SimpleNamespace

    from lumen import util
    monkeypatch.setitem(util._LOOPS, "sql", util._LoopThread("lumen-sql-test", 2))
    monkeypatch.setitem(util._LOOPS, "compute", util._LoopThread("lumen-compute-test", 2))
    release = threading.Event()
    stuck = SimpleNamespace(_compute_data=lambda: release.wait(5))
    try:
        # More timed-out computes than workers of either loop, each still holding its thread
        for _ in range(4):
            with pytest.raises(TimeoutError):
                flowdash_nodes._compute(stuck, 0.01)
        assert flowdash_nodes.execute(_SleepingSQLSource(delay=0), "SELECT 1", 1)["value"].tolist() == [None]
    finally:
        release.set()


def test_execute_on_duckdb_starts_no_thread_per_query():
    source = DuckDBSource(uri=":memory:", tables={"t": "SELECT * FROM range(1000) AS r(i)"})
    flowdash_nodes.execute(source, "SELECT COUNT(*) AS n FROM t", 5)
    started = []
    original = threading.Thread.start

    def start(thread, *args, **kwargs):
        started.append(thread.name)
        return original(thread, *args, **kwargs)

    with patch.object(threading.Thread, "start", start):
        for _ in range(10):
            assert flowdash_nodes.execute(source, "SELECT COUNT(*) AS n FROM t", 5)["n"].tolist() == [1000]
    assert started == []
