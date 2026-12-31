import dataclasses
import datetime as dt
import gc
import logging
import re
import sqlite3
import weakref

from contextlib import closing

import pytest
import sqlglot

pytest.importorskip("duckdb")

from panel_flowdash import FlowDash
from panel_flowdash.agent import (
    DashboardOps, OperationError, OutputUnavailable,
)
from panel_flowdash.selection import Predicate, Selection

from lumen.data.predicates import Eq
from lumen.flowdash import (
    COMPONENTS, DATA_ID, FILTER_ID, METRIC_ID, METRICS_KEY, SOURCES_KEY,
    SQL_ID, VIEW_ID, bind_source, compile_sql, fetch, filtered_pipeline,
    metric_pipeline, pipeline_sql,
)
from lumen.flowdash.app import build_routes
from lumen.flowdash.choices import metric_presets
from lumen.flowdash.metrics import (
    MetricCheckError, MetricError, Query, aggregate, bind_sql, check_metric,
    default_limit, prepare, read_metrics, table_sql,
)
from lumen.flowdash.nodes import (
    column_values, globally_filtered, metric_dimensions, pipeline_queryable,
    result_query, result_source, result_table, set_row_ceiling,
)
from lumen.flowdash.project import (
    PROJECT_FILE, ProjectError, load_project, parse_project, project_beside,
)
from lumen.sources.duckdb import DuckDBSource
from lumen.sources.sqlalchemy import SQLAlchemySource
from lumen.tests.flowdash.util import read_output

ROWS = [
    ("Alta", "CA", 1999, "1999-02-01", 3000),
    ("Roscoe", "TX", 2001, "2001-05-17", 1500),
    ("Roscoe", "TX", 2010, "2010-11-02", 2000),
    ("Horse Hollow", "TX", 2010, "2010-03-30", 2500),
    ("Story", "IA", 2015, "2015-08-09", 1000),
]

PROJECT = """\
metrics:
  capacity:
    description: Installed capacity.
    source: data
    table: turbines
    measures:
      capacity_mw: {expr: "SUM(t_cap) / 1000.0", format: ",.1f", description: Rated capacity in MW}
      turbines: "COUNT(*)"
    dimensions:
      state: {column: t_state, description: Two-letter state code}
      year: p_year
      online: {column: online, type: time, grains: [year, quarter, month, week, day]}
    parameters:
      since: {type: integer, default: 2000, column: p_year, op: ">="}
  top_projects:
    description: Projects ranked by capacity.
    source: data
    sql: |
      SELECT p_name, SUM(t_cap) AS capacity_kw FROM turbines
      WHERE t_state IN (:states) GROUP BY p_name ORDER BY capacity_kw DESC, p_name LIMIT :n
    parameters:
      n: {type: integer, default: 2, bounds: [1, 50]}
      states: {type: "list[string]", default: [CA, TX, IA]}
"""


def values_sql():
    rows = ", ".join(f"('{n}', '{s}', {y}, DATE '{d}', {c})" for n, s, y, d, c in ROWS)
    return f"SELECT * FROM (VALUES {rows}) AS t(p_name, t_state, p_year, online, t_cap)"


TABLES = {"turbines": values_sql()}


@pytest.fixture
def duck(source):
    return source


@pytest.fixture
def lite(tmp_path):
    path = tmp_path / "turbines.db"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE turbines (p_name TEXT, t_state TEXT, p_year INTEGER, online TEXT, t_cap INTEGER)")
        conn.executemany("INSERT INTO turbines VALUES (?, ?, ?, ?, ?)", ROWS)
    return SQLAlchemySource(url=f"sqlite:///{path}")


def metrics_for(source, text=PROJECT):
    project = parse_project(text, PROJECT_FILE, {SOURCES_KEY: {"data": source}})
    assert project.warnings == []
    return read_metrics(project)


def problems(text):
    with pytest.raises(ProjectError) as info:
        read_metrics(parse_project(text, PROJECT_FILE))
    return [str(p) for p in info.value.problems]


# Loading

@pytest.mark.parametrize("text, expected", [
    ("metrics:\n  m:\n    source: data\n    table: t\n    measures:\n      x: {expr: \"t_cap +\"}\n",
     "flowdash.yaml:6:17: Measure 'x' does not parse"),
    ("metrics:\n  m:\n    source: data\n    table: t\n    measures:\n      x: t_cap\n",
     "flowdash.yaml:6:10: Measure 'x' must aggregate the rows"),
    ("metrics:\n  m:\n    source: data\n    table: t\n    measures:\n      x: \"(SELECT MAX(a) FROM other)\"\n",
     "flowdash.yaml:6:10: Measure 'x' must be one expression over the table's columns, not a query"),
    ("metrics:\n  m:\n    source: data\n    table: t\n    measures:\n      x: \"SUM(CAST(current_setting('x') AS INT))\"\n",
     "flowdash.yaml:6:10: Measure 'x' calls current_setting()"),
    ("metrics:\n  m:\n    source: data\n    table: t\n    measures: {x: \"COUNT(*)\"}\n    dimensions:\n      d: {expr: \"SUM(a)\"}\n",
     "flowdash.yaml:7:17: Dimension 'd' must not aggregate"),
    ("metrics:\n  m:\n    source: data\n    table: t\n    measures: {x: \"COUNT(*)\"}\n    parameters:\n      n: {type: integr}\n",
     "flowdash.yaml:7:17: Parameter 'n': type must be one of"),
    ("metrics:\n  m:\n    source: data\n    table: t\n    measures: {x: \"COUNT(*)\"}\n    parameters:\n      n: {type: integer, column: a, default: two}\n",
     "flowdash.yaml:7:46: Parameter 'n': the default is wrong: expected an integer, got 'two'"),
    ("metrics:\n  m:\n    source: data\n    table: t\n    measures: {x: \"COUNT(*)\"}\n    parameters:\n      n: {type: integer}\n",
     "flowdash.yaml:7:7: Parameter 'n' needs a `column` to filter by"),
    ("metrics:\n  m:\n    source: data\n    table: t\n    measures: {x: {expr: \"COUNT(*)\", format: \"%Y\"}}\n",
     "flowdash.yaml:5:46: format '%Y' is not a d3-format string"),
    ("metrics:\n  m:\n    source: data\n    table: t\n    measures: {x: \"COUNT(*)\"}\n    dimensions:\n      d: {column: a, grains: [year]}\n",
     "flowdash.yaml:7:22: Dimension 'd' has grains but is not `type: time`"),
    ("metrics:\n  m:\n    source: data\n    sql: SELECT a FROM t LIMIT :n\n",
     "flowdash.yaml:4:10: The query uses :n, which is not a parameter of the metric."),
    ("metrics:\n  m:\n    source: data\n    sql: SELECT a FROM t\n    parameters:\n      n: {type: integer, default: 1}\n",
     "flowdash.yaml:6:7: Parameter 'n' is not used as :n in the query."),
    ("metrics:\n  m:\n    source: data\n    sql: SELECT a FROM t WHERE a = :s\n    parameters:\n      s: {type: \"list[string]\", required: true}\n",
     "flowdash.yaml:4:10: List parameter :s may only be used in IN (:s)."),
    ("metrics:\n  m:\n    source: data\n    tabel: t\n", "flowdash.yaml:4:5: Unknown key 'tabel' in Metric 'm'. Did you mean 'table'?"),
    ("metrics:\n  m:\n    source: data\n    table: t\n    table: u\n", "flowdash.yaml:5:5: 'table' is given twice."),
    ("metrics: [\n", "flowdash.yaml:2:1: Not valid YAML"),
])
def test_load_errors_carry_file_positions(text, expected):
    assert any(problem.startswith(expected) for problem in problems(text)), problems(text)


def test_load_reports_every_problem():
    text = "metrics:\n  a:\n    source: data\n  b:\n    source: data\n    table: t\n"
    assert problems(text) == [
        "flowdash.yaml:2:3: Metric 'a' needs either a `table` with measures and dimensions, or a `sql` query.",
        "flowdash.yaml:4:3: Metric 'b' needs at least one measure.",
    ]


def failures_for(source, text):
    project = parse_project(text, PROJECT_FILE, {SOURCES_KEY: {"data": source}})
    return read_metrics(project), [str(w) for w in project.warnings]


def test_check_against_the_source_points_at_the_column(duck):
    metrics, warnings = failures_for(duck, PROJECT.replace("year: p_year", "year: p_yaer"))
    assert warnings == [
        "flowdash.yaml:11:13: Metric 'capacity' is left out: Unknown column 'p_yaer' in dimension 'year'. "
        "Did you mean 'p_year'?"
    ]
    assert list(metrics) == ["top_projects"] and metrics.failures["capacity"].kind == "column"


def test_check_reports_an_unknown_table_and_engine_errors(duck):
    metrics, warnings = failures_for(duck, PROJECT.replace("table: turbines", "table: turbine"))
    assert warnings[0].startswith(
        "flowdash.yaml:5:12: Metric 'capacity' is left out: The source 'data' has no table 'turbine'. "
        "Did you mean 'turbines'"
    )
    failure = metrics.failures["capacity"]
    assert failure.kind == "table" and failure.message.startswith("The source 'data' has no table 'turbine'.")
    assert list(metrics) == ["top_projects"]
    metrics, warnings = failures_for(duck, PROJECT.replace("FROM turbines\n", "FROM nope\n"))
    assert list(metrics) == ["capacity"] and "'nope'" in metrics.failures["top_projects"].message
    assert re.match(r"flowdash.yaml:\d+:\d+: Metric 'top_projects' is left out: Metric 'top_projects': .*'nope'", warnings[0])


def test_metric_over_a_source_not_served_is_left_out_with_a_warning(duck):
    project = parse_project(
        PROJECT.replace("source: data\n    sql", "source: other\n    sql"), PROJECT_FILE, {SOURCES_KEY: {"data": duck}},
    )
    assert list(read_metrics(project)) == ["capacity"]
    assert [str(w) for w in project.warnings] == [
        "flowdash.yaml:17:13: Metric 'top_projects' is left out: the app serves no source 'other'; its sources are: data."
    ]


def test_unknown_sections_are_ignored_with_a_warning(caplog):
    with caplog.at_level(logging.WARNING, logger="lumen.flowdash.project"):
        project = parse_project("widgets:\n  primary: red\nmetrics: {}\n", PROJECT_FILE)
    assert project.get("widgets") == {"primary": "red"}
    assert read_metrics(project) == {}
    assert "flowdash.yaml:1:1: Ignoring the unknown section 'widgets'" in caplog.text


def test_the_project_file_is_found_next_to_the_data_only(tmp_path, monkeypatch):
    data, cwd = tmp_path / "data", tmp_path / "cwd"
    data.mkdir(), cwd.mkdir()
    monkeypatch.chdir(cwd)
    (data / "turbines.csv").write_text("a\n1\n")
    (cwd / PROJECT_FILE).write_text("metrics: {}\n")
    assert project_beside([str(data / "turbines.csv")]) is None
    (data / PROJECT_FILE).write_text("metrics: {}\n")
    assert project_beside(["https://example.com/x.csv", str(data / "turbines.csv")]) == data / PROJECT_FILE
    assert project_beside([str(data)]) == data / PROJECT_FILE
    with pytest.raises(ProjectError, match="Cannot read the project file"):
        load_project(tmp_path / "missing.yaml")


# Values

@pytest.mark.parametrize("kind, value, rendered", [
    ("string", "TX' OR '1'='1", "'TX'' OR ''1''=''1'"),
    ("string", "x\\'; DROP TABLE turbines; --", "'x\\''; DROP TABLE turbines; --'"),
    ("integer", "7", "7"),
    ("number", 2.5, "2.5"),
    ("boolean", "true", "TRUE"),
    ("date", "2010-01-02", "CAST('2010-01-02' AS DATE)"),
    ("datetime", "2010-01-02T03:04:05", "CAST('2010-01-02 03:04:05' AS TIMESTAMP)"),
])
def test_values_are_bound_as_typed_literals(kind, value, rendered):
    text = (
        "metrics:\n  m:\n    source: data\n    sql: SELECT * FROM turbines WHERE x = :v\n"
        f"    parameters:\n      v: {{type: {kind}, required: true}}\n"
    )
    metric = read_metrics(parse_project(text))["m"]
    sql = bind_sql(metric, metric.values({"v": value}), "duckdb")
    assert sql == f"SELECT * FROM turbines WHERE x = {rendered}"


@pytest.mark.parametrize("kind, value", [
    ("integer", "1; DROP TABLE turbines"), ("integer", True), ("integer", 1.5), ("number", "nan"),
    ("number", float("inf")), ("boolean", "yes"), ("date", "2010-01-02' OR 1=1 --"),
    ("datetime", "now()"), ("string", 1), ("string", ["a"]),
])
def test_values_of_the_wrong_type_are_refused(kind, value):
    text = (
        "metrics:\n  m:\n    source: data\n    sql: SELECT * FROM turbines WHERE x = :v\n"
        f"    parameters:\n      v: {{type: {kind}, required: true}}\n"
    )
    metric = read_metrics(parse_project(text))["m"]
    with pytest.raises(MetricError, match="Parameter 'v' of metric 'm'"):
        metric.values({"v": value})


def test_list_values_bounds_options_and_unknown_names(duck):
    metric = metrics_for(duck)["top_projects"]
    sql = bind_sql(metric, metric.values({"states": ["TX", "x') OR ('1'='1"], "n": 3}), "duckdb")
    assert "t_state IN ('TX', 'x'') OR (''1''=''1')" in sql
    assert sql.endswith("LIMIT 3")
    assert "WHERE TRUE GROUP BY" in " ".join(bind_sql(metric, metric.values({"states": []}), "duckdb").split())
    with pytest.raises(MetricError, match=r"outside the bounds \[1, 50\]"):
        metric.values({"n": 500})
    with pytest.raises(MetricError, match="has no parameter 'm'; its parameters are: n, states"):
        metric.values({"m": 1})
    capacity = metrics_for(duck)["capacity"]
    assert capacity.values({"state": ["TX"]}) == {"since": 2000, "state": ["TX"]}
    with pytest.raises(MetricError, match="takes a value or a list of values"):
        capacity.values({"state": {"$gt": 1}})


def test_structured_metric_binds_filters_as_literals(duck):
    capacity = metrics_for(duck)["capacity"]
    transform = aggregate(capacity, Query(["capacity_mw"], ["state"]), capacity.values({"since": 2005, "state": "T'X"}), "duckdb")
    assert transform.where == ['"p_year" >= 2005', "\"t_state\" = 'T''X'"]


# Pipelines

def run(pipeline, limit=1000):
    return [tuple(row) for row in fetch(pipeline, limit).values.tolist()]


def test_structured_metric_pipeline(duck):
    capacity = metrics_for(duck)["capacity"]
    pipeline = metric_pipeline(capacity, duck, Query(["capacity_mw", "turbines"], ["state"], order_by=["-capacity_mw"]))
    assert list(pipeline.schema) == ["state", "capacity_mw", "turbines"]
    assert pipeline.schema["capacity_mw"]["d3_format"] == ",.1f"
    assert pipeline.schema["state"]["description"] == "Two-letter state code"
    assert run(pipeline) == [("TX", 6.0, 3), ("IA", 1.0, 1)]


def test_a_dropped_metric_pipeline_and_its_source_are_collected():
    # Its result entry refers to the source the pipeline watches; a cache keyed weakly
    # by the pipeline kept both, and every DuckDB connection's threads, alive.
    source = DuckDBSource(uri=":memory:", tables={"turbines": values_sql()})
    capacity = metrics_for(source)["capacity"]
    pipeline = metric_pipeline(capacity, source, Query(["capacity_mw"], ["state"]))
    assert result_query(pipeline)[0] is source
    refs = [weakref.ref(pipeline), weakref.ref(source)]
    del pipeline, source, capacity
    gc.collect()
    assert [ref() for ref in refs] == [None, None]


def test_filter_on_a_column_of_the_rows_is_applied_before_aggregation(duck):
    capacity = metrics_for(duck)["capacity"]
    by_year = metric_pipeline(capacity, duck, Query(["capacity_mw"], ["year"], order_by=["year"]))
    texas = filtered_pipeline(by_year, "t_state", "TX")
    sql = " ".join(pipeline_sql(texas).split())
    assert sql.index("\"t_state\" = 'TX'") < sql.index("GROUP BY")
    assert run(texas) == [(2001, 1.5), (2010, 4.5)]
    by_state = metric_pipeline(capacity, duck, Query(["capacity_mw"], ["state"], order_by=["state"]))
    via_dimension = " ".join(pipeline_sql(filtered_pipeline(by_state, "state", ["IA"])).split())
    assert via_dimension.index("\"t_state\" IN ('IA')") < via_dimension.index("GROUP BY")
    big = " ".join(pipeline_sql(filtered_pipeline(by_state, "capacity_mw", (5, None))).split())
    assert big.index("GROUP BY") < big.index("\"capacity_mw\" >= 5")
    assert run(filtered_pipeline(by_state, "capacity_mw", (5, None))) == [("TX", 6.0)]
    with pytest.raises(ValueError, match="no column 'nope'"):
        filtered_pipeline(by_state, "nope", 1)


def test_dimension_filters_survive_an_output_filter_and_a_selection(duck):
    capacity = metrics_for(duck)["capacity"]
    by_state = metric_pipeline(capacity, duck, Query(["capacity_mw"], ["state"], order_by=["state"]))
    queryable = pipeline_queryable(by_state)
    year = Predicate("year", "range", (2005, 2020))
    assert run(queryable.apply_filters([year])[0]._pipeline) == [("IA", 1.0), ("TX", 4.5)]
    for other in (Predicate("capacity_mw", "range", (0, 100)), Predicate("state", "in", ("TX",))):
        filtered, unapplied = queryable.apply_filters([Predicate("state", "in", ("TX",)), year, other])
        assert run(filtered._pipeline) == [("TX", 4.5)]
        assert not unapplied
    selected = Predicate("capacity_mw", "range", (4, 5))
    filtered, _ = queryable.apply_filters([year, selected])
    assert run(filtered._pipeline) == [("TX", 4.5)]


def test_select_filter_on_a_metric_dimension_lists_its_values(duck):
    capacity = metrics_for(duck)["capacity"]
    by_state = metric_pipeline(capacity, duck, Query(["capacity_mw"], ["state"]))
    class Editor:
        filters = [{"column": "year", "widget": "select"}]
    assert pipeline_queryable(by_state, type("N", (), {"editor": Editor()})()).filter_values("year") == [2001, 2010, 2015]
    assert pipeline_queryable(by_state).filter_values("year") == [2001, 2010, 2015]
    class Ranged:
        filters = [{"column": "year", "widget": "range"}]
    assert pipeline_queryable(by_state, type("N", (), {"editor": Ranged()})()).filter_values("year") == (2001, 2015)


def test_dimension_filters_on_one_dimension_intersect(duck):
    capacity = metrics_for(duck)["capacity"]
    total = metric_pipeline(capacity, duck, Query(["capacity_mw"]))
    assert "state" in metric_dimensions(total)
    filtered, unapplied = pipeline_queryable(total).apply_filters(
        [Predicate("state", "in", ("TX",)), Predicate("state", "in", ("IA", "TX"))])
    assert run(filtered._pipeline) == [(6.0,)]
    assert not unapplied


def test_filter_on_a_sql_metric_filters_the_tables_it_reads(duck):
    top = metrics_for(duck)["top_projects"]
    pipeline = metric_pipeline(top, duck, Query(parameters={"n": 5}))
    assert run(pipeline) == [("Roscoe", 3500), ("Alta", 3000), ("Horse Hollow", 2500), ("Story", 1000)]
    in_2010 = filtered_pipeline(pipeline, "p_year", 2010)
    sql = " ".join(pipeline_sql(in_2010).split())
    assert sql.index('"p_year" = 2010') < sql.index("GROUP BY")
    assert run(in_2010) == [("Horse Hollow", 2500), ("Roscoe", 2000)]
    assert run(filtered_pipeline(pipeline, "capacity_kw", (3000, None))) == [("Roscoe", 3500), ("Alta", 3000)]


def test_a_sql_metric_filter_coerces_values_to_the_column_type_without_schema_queries(duck, executed):
    top = metrics_for(duck)["top_projects"]
    pipeline = metric_pipeline(top, duck, Query(parameters={"n": 5}))
    sql = " ".join(pipeline_sql(filtered_pipeline(pipeline, "p_year", "2010")).split())
    assert '"p_year" = 2010' in sql
    with pytest.raises(ValueError, match="p_year"):
        filtered_pipeline(pipeline, "p_year", "abc")
    again = metric_pipeline(top, duck, Query(parameters={"n": 4}))
    executed.clear()
    filtered_pipeline(again, "p_year", 2010)
    assert executed == []


ORDERS_PROJECT = """\
metrics:
  share:
    description: Orders and all orders.
    source: data
    sql: SELECT count(*) AS n, (SELECT count(*) FROM orders) AS total FROM orders
  peers:
    description: Orders with the amount of order 0.
    source: data
    sql: |
      SELECT o.id AS n, (SELECT count(*) FROM orders i WHERE i.amount = o.amount) AS total
      FROM orders o WHERE o.id = 0
  arms:
    description: Orders by amount.
    source: data
    sql: |
      SELECT count(*) AS n, 0 AS total FROM orders WHERE amount = 0
      UNION ALL SELECT count(*), 1 FROM orders WHERE amount = 1
  pairs:
    description: Orders joined to themselves.
    source: data
    sql: SELECT count(*) AS n FROM orders a JOIN orders b ON a.id = b.id
  quoted:
    description: Orders under a quoted alias.
    source: data
    sql: SELECT "O".id FROM orders AS "O" WHERE "O".id < 3 ORDER BY "O".id
"""


@pytest.fixture
def orders():
    """1000 orders, the first 200 in the west."""
    source = DuckDBSource(uri=":memory:", tables={"orders": "SELECT * FROM orders"})
    source._connection.execute(
        "CREATE TABLE orders AS SELECT i::INTEGER AS id, CASE WHEN i < 200 THEN 'west' ELSE 'east' END AS region, "
        "(i % 7)::INTEGER AS amount FROM range(1000) t(i)"
    )
    return source


@pytest.fixture
def west(tmp_path):
    """A SQLite source listing ``west.sales`` from an attached database and ``orders`` from its own."""
    from sqlalchemy import create_engine, event

    main, attached = tmp_path / "main.db", tmp_path / "west.db"
    with closing(sqlite3.connect(attached)) as conn, conn:
        conn.execute("CREATE TABLE sales AS SELECT 11 AS id, 'a' AS kind UNION ALL SELECT 12, 'b'")
    with closing(sqlite3.connect(main)) as conn, conn:
        conn.execute("CREATE TABLE orders AS SELECT 22 AS id, 'a' AS kind")
    engine = create_engine(f"sqlite:///{main}")
    event.listen(engine, "connect", lambda conn, _: conn.execute(f"ATTACH DATABASE '{attached}' AS west"))
    return SQLAlchemySource(url=f"sqlite:///{main}", engine=engine)


@pytest.mark.parametrize("name, expected", [
    ("share", [(200, 1000)]), ("peers", [(0, 143)]), ("arms", [(29, 0), (29, 1)]),
])
def test_a_sql_metric_filter_keeps_the_totals_its_query_reads_elsewhere(orders, name, expected):
    pipeline = metric_pipeline(metrics_for(orders, ORDERS_PROJECT)[name], orders, Query())
    assert sorted(run(filtered_pipeline(pipeline, "region", "west"))) == expected


@pytest.mark.parametrize("sql", ["SELECT s.id FROM west.sales AS s", "SELECT id FROM WEST.SALES"])
def test_a_sql_metric_filter_keeps_the_schema_of_the_table(west, sql):
    text = f"metrics:\n  west_ids:\n    description: Sales in the west.\n    source: data\n    sql: {sql}\n"
    pipeline = metric_pipeline(metrics_for(west, text)["west_ids"], west, Query())
    filtered = filtered_pipeline(pipeline, "kind", "a")
    assert list(filtered.sql_transforms[0].predicates) == ["west.sales"]
    assert run(filtered) == [(11,)]
    rows = filtered.sql_transforms[0].input_rows("kind", pipeline.source.get_sql_expr(pipeline.table))
    assert pipeline.source.execute(rows)["id"].tolist() == [11]


def test_a_sql_metric_filter_on_a_table_read_twice_is_refused(orders):
    pipeline = metric_pipeline(metrics_for(orders, ORDERS_PROJECT)["pairs"], orders, Query())
    with pytest.raises(ValueError, match="more than one table the query reads has 'region'"):
        filtered_pipeline(pipeline, "region", "west")


def test_a_sql_metric_filter_keeps_a_quoted_alias(orders):
    pipeline = metric_pipeline(metrics_for(orders, ORDERS_PROJECT)["quoted"], orders, Query())
    filtered = filtered_pipeline(pipeline, "region", "west")
    assert run(filtered) == [(0,), (1,), (2,)]
    assert 'AS "O"' in pipeline_sql(filtered)


def sql_metric(source, sql):
    text = f"metrics:\n  m:\n    description: A query.\n    source: data\n    sql: \"{sql}\"\n"
    return metric_pipeline(metrics_for(source, text)["m"], source, Query())


@pytest.mark.parametrize("sql", [
    "SELECT count(*) AS n FROM orders UNION ALL SELECT count(*) AS n FROM orders TABLESAMPLE SYSTEM (100 PERCENT)",
    "SELECT count(*) AS n FROM orders UNION ALL SELECT count(*) AS n FROM (SELECT * FROM orders) AS o",
    "SELECT count(*) AS n FROM (SELECT * REPLACE ('west' AS region) FROM orders) AS o",
    "SELECT count(*) AS n FROM (SELECT * FROM orders WHERE amount = 0) AS o",
], ids=["sampled_arm", "derived_arm", "replace_star", "user_where"])
def test_a_sql_metric_filter_it_cannot_apply_to_every_row_is_refused(orders, sql):
    pipeline = sql_metric(orders, sql)
    with pytest.raises(ValueError, match="region"):
        run(filtered_pipeline(pipeline, "region", "west"))


def test_repeated_sql_metric_filters_narrow_one_subquery_of_the_table(orders):
    pipeline = sql_metric(orders, "SELECT count(*) AS n, (SELECT count(*) FROM orders) AS total FROM orders")
    filtered = filtered_pipeline(filtered_pipeline(pipeline, "region", "west"), "amount", 0)
    assert run(filtered) == [(29, 1000)]
    assert pipeline_sql(filtered).count("SELECT * FROM") == 1


@pytest.mark.parametrize("sql", [
    "SELECT main.orders.id FROM main.orders WHERE main.orders.id < 3 ORDER BY 1",
    "SELECT main.orders.id FROM orders WHERE main.orders.id < 3 ORDER BY 1",
    "SELECT main.orders.id AS n, (SELECT count(*) FROM orders i WHERE i.amount = main.orders.amount) AS total "
    "FROM main.orders WHERE main.orders.id = 0",
    "SELECT main.orders.id AS n, (SELECT count(*) FROM (SELECT 0 AS id, {'id': 0} AS orders) AS d "
    "WHERE d.id = main.orders.id) AS total FROM main.orders WHERE main.orders.id < 3",
], ids=["qualified", "default_schema", "correlated", "struct_in_derived_table"])
def test_a_sql_metric_filter_on_a_table_a_column_names_with_its_schema_is_refused(orders, sql):
    """Wrapped under its bare name, the table no longer binds the column, and stripped it may bind elsewhere."""
    with pytest.raises(ValueError, match="region"):
        run(filtered_pipeline(sql_metric(orders, sql), "region", "west"))


@pytest.mark.parametrize("struct", ["payload", "main"])
def test_a_sql_metric_filter_on_a_table_a_struct_path_names_is_refused(struct):
    source = DuckDBSource(uri=":memory:", tables={"orders": "SELECT * FROM orders"})
    source._connection.execute(
        "CREATE TABLE orders AS SELECT * FROM (VALUES (1, 'west', {'orders': {'id': 42}}), "
        f"(2, 'east', {{'orders': {{'id': 99}}}})) t(id, region, {struct})"
    )
    pipeline = sql_metric(source, f"SELECT SUM({struct}.orders.id) AS n FROM orders")
    with pytest.raises(ValueError, match="region"):
        run(filtered_pipeline(pipeline, "region", "west"))


@pytest.mark.parametrize("struct", [True, False], ids=["colliding_struct", "no_struct"])
def test_a_sql_metric_filter_on_a_query_reading_a_path_of_the_table_name_is_refused(struct):
    """``main.sales.payload.id`` reads table ``main.sales``, but a struct ``main`` once the table is wrapped."""
    source = DuckDBSource(uri=":memory:", tables={"sales": "SELECT * FROM sales"})
    extra = ", {'sales': {'payload': {'id': 11}}} AS main" if struct else ""
    source._connection.execute(
        f"CREATE TABLE sales AS SELECT id, kind, {{'id': id}} AS payload{extra} "
        "FROM (VALUES (22, 'a'), (11, 'b')) t(id, kind)"
    )
    pipeline = sql_metric(source, "WITH sales AS (SELECT count(*) AS total FROM main.sales) "
                                  "SELECT main.sales.payload.id AS n, (SELECT total FROM sales) AS total FROM main.sales")
    assert sorted(run(pipeline)) == [(11, 2), (22, 2)]
    with pytest.raises(ValueError, match="kind"):
        run(filtered_pipeline(pipeline, "kind", "a"))


def test_a_sql_metric_filter_refuses_a_column_it_cannot_bind(orders):
    sql = "SELECT main.orders.id FROM main.orders UNION ALL SELECT main.orders.id FROM main.orders ORDER BY main.orders.id"
    with pytest.raises(ValueError, match="region"):
        run(filtered_pipeline(sql_metric(orders, sql), "region", "west"))


@pytest.fixture
def sales(tmp_path):
    """A SQLite source listing ``sales`` (ids 22, 23) and ``west.sales`` (ids 11, 12) of an attached database."""
    from sqlalchemy import create_engine, event

    main, attached = tmp_path / "main.db", tmp_path / "west.db"
    with closing(sqlite3.connect(attached)) as conn, conn:
        conn.execute("CREATE TABLE sales AS SELECT 11 AS id, 'a' AS kind UNION ALL SELECT 12, 'b'")
    with closing(sqlite3.connect(main)) as conn, conn:
        conn.execute("CREATE TABLE sales AS SELECT 22 AS id, 'a' AS kind UNION ALL SELECT 23, 'b'")
    engine = create_engine(f"sqlite:///{main}")
    event.listen(engine, "connect", lambda conn, _: conn.execute(f"ATTACH DATABASE '{attached}' AS west"))
    source = SQLAlchemySource(url=f"sqlite:///{main}", engine=engine)
    assert sorted(source.get_tables()) == ["sales", "west.sales"]
    return source


def test_a_metric_on_a_schema_table_named_like_a_listed_table_is_refused(sales):
    """``check_query`` refuses ``west.sales`` next to a listed ``sales``; the transform below keeps them apart."""
    text = "metrics:\n  m:\n    description: West.\n    source: data\n    sql: SELECT id FROM west.sales\n"
    assert parse_project(text, PROJECT_FILE, {SOURCES_KEY: {"data": sales}}).warnings


@pytest.mark.parametrize("sql, expected", [
    ("SELECT id FROM west.sales", [11]), ("SELECT s.id FROM West.Sales AS s", [11]),
    ("SELECT id FROM sales", [22]), ("SELECT id FROM main.sales", [22]),
    ("SELECT w.id FROM west.sales AS w WHERE w.id + (SELECT count(*) FROM sales) = 13", [11]),
])
def test_the_metric_prefilter_keeps_a_schema_table_apart_from_a_listed_table_of_its_name(sales, sql, expected):
    from lumen.flowdash.metrics import MetricPreFilter
    from lumen.flowdash.nodes import _read_tables
    from lumen.pipeline import Pipeline

    tables = _read_tables(sql, sales)
    assert len(tables) == 1
    query = sales.create_sql_expr_source({"q": sql})
    pipeline = Pipeline(source=query, table="q", sql_transforms=[MetricPreFilter(tables=tables, write="sqlite")])
    filtered = filtered_pipeline(pipeline, "kind", "a")
    assert list(filtered.sql_transforms[0].predicates) == list(tables)
    assert run(filtered) == [(id_,) for id_ in expected]


@pytest.mark.parametrize("outer, inner, expected", [
    ("main", "west", 22), ("west", "main", 11),
])
def test_the_metric_prefilter_refuses_a_correlated_column_a_nearer_table_would_capture(outer, inner, expected):
    """Stripped to ``sales.id``, the outer column would compare the inner table's ids with themselves."""
    from lumen.flowdash.metrics import MetricPreFilter
    from lumen.pipeline import Pipeline

    source = DuckDBSource(uri=":memory:", tables={"sales": "SELECT * FROM sales", "west.sales": "SELECT * FROM west.sales"})
    source._connection.execute("CREATE SCHEMA west")
    source._connection.execute("CREATE TABLE west.sales AS SELECT 11 AS id, 'a' AS kind")
    source._connection.execute("CREATE TABLE sales AS SELECT 22 AS id, 'a' AS kind")
    sql = (f"SELECT {outer}.sales.id AS n, (SELECT count(*) FROM {inner}.sales "
           f"WHERE {inner}.sales.id = {outer}.sales.id) AS total FROM {outer}.sales")
    tables = {"sales": ["id", "kind"], "west.sales": ["id", "kind"]}
    query = source.create_sql_expr_source({"q": sql}, materialize=False)
    pipeline = Pipeline(source=query, table="q", sql_transforms=[MetricPreFilter(tables=tables, write="duckdb")])
    assert run(pipeline) == [(expected, 0)]
    with pytest.raises(ValueError, match="kind"):
        run(filtered_pipeline(pipeline, "kind", "a"))


DIALECTS = ["duckdb", "postgres", "mysql", "bigquery", "snowflake"]


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_column_dimension_groups_by_its_column_in_every_dialect(duck, dialect):
    capacity = metrics_for(duck)["capacity"]
    query, values = prepare(capacity, Query(["turbines"], ["state"]))
    sql = aggregate(capacity, query, values, dialect).apply(table_sql("turbines", dialect))
    group = sqlglot.parse_one(sql, read=dialect).find(sqlglot.exp.Group)
    assert [(type(e).__name__, e.name) for e in group.expressions] == [("Column", "t_state")]


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_column_dimension_naming_no_column_is_refused_in_every_dialect(duck, dialect, monkeypatch):
    capacity = read_metrics(parse_project(PROJECT.replace("column: t_state", "column: t_stat"), PROJECT_FILE))["capacity"]
    duck.get_schema("turbines")
    monkeypatch.setattr(duck, "dialect", dialect)
    with pytest.raises(MetricCheckError, match="Unknown column 't_stat' in dimension 'state'"):
        check_metric(capacity, duck)


@pytest.mark.parametrize("dialect", DIALECTS)
def test_table_sql_keeps_the_schema_of_a_qualified_table(dialect):
    table = sqlglot.parse_one(table_sql("analytics.orders", dialect), read=dialect).find(sqlglot.exp.Table)
    assert (table.db, table.name) == ("analytics", "orders")


@pytest.mark.parametrize("dialect, sql", [
    ("mysql", "SELECT `p_name`, SUM(`t_cap`) AS capacity_kw FROM `turbines` GROUP BY `p_name`"),
    ("bigquery", "SELECT `p_name`, SUM(`t_cap`) AS capacity_kw FROM `turbines` GROUP BY `p_name`"),
])
def test_a_sql_metric_is_read_in_its_source_dialect(duck, monkeypatch, dialect, sql):
    monkeypatch.setattr(duck, "dialect", dialect)
    text = f"metrics:\n  top:\n    description: Projects.\n    source: data\n    sql: {sql}\n"
    project = parse_project(text, PROJECT_FILE, {SOURCES_KEY: {"data": duck}})
    assert not [w for w in project.warnings if "does not parse" in str(w)]


def test_a_metric_reads_the_rows_holding_a_column_its_result_lacks(duck):
    capacity = metrics_for(duck)["capacity"]
    by_state = metric_pipeline(capacity, duck, Query(["capacity_mw"], ["state"]))
    aggregate = by_state.sql_transforms[0]
    rows = aggregate.input_rows("p_name", duck.get_sql_expr("turbines"))
    # Alta came online before the default `since`, so the metric never aggregates it.
    assert sorted(set(duck.execute(rows)["p_name"])) == ["Horse Hollow", "Roscoe", "Story"]
    assert aggregate.input_rows("capacity_mw", duck.get_sql_expr("turbines")) is None

    top = metric_pipeline(metrics_for(duck)["top_projects"], duck, Query(parameters={"n": 5}))
    prefilter = filtered_pipeline(top, "p_year", 2010).sql_transforms[0]
    assert {table: list(preds) for table, preds in prefilter.predicates.items()} == {"turbines": [Eq("p_year", 2010, column_type="integer")]}
    rows = prefilter.input_rows("p_name", top.source.get_sql_expr(top.table))
    assert sorted(set(top.source.execute(rows)["p_name"])) == ["Horse Hollow", "Roscoe"]
    assert prefilter.input_rows("capacity_kw", "") is None


@pytest.mark.parametrize("grain, expected", [
    ("year", ["1999-01-01", "2001-01-01", "2010-01-01", "2015-01-01"]),
    ("quarter", ["1999-01-01", "2001-04-01", "2010-01-01", "2010-10-01", "2015-07-01"]),
    ("month", ["1999-02-01", "2001-05-01", "2010-03-01", "2010-11-01", "2015-08-01"]),
    ("week", ["1999-02-01", "2001-05-14", "2010-03-29", "2010-11-01", "2015-08-03"]),
    ("day", ["1999-02-01", "2001-05-17", "2010-03-30", "2010-11-02", "2015-08-09"]),
])
@pytest.mark.parametrize("order_by", [["online"], []], ids=["ordered", "default-order"])
@pytest.mark.parametrize("engine", ["duck", "lite"])
def test_time_grains(request, engine, grain, expected, order_by):
    source = request.getfixturevalue(engine)
    capacity = metrics_for(source)["capacity"]
    pipeline = metric_pipeline(
        capacity, source, Query(["turbines"], ["online"], grain=grain, order_by=order_by, parameters={"since": 1990}),
    )
    got = [str(online)[:10] for online, _ in run(pipeline)]
    assert got == expected
    descending = metric_pipeline(
        capacity, source, Query(["turbines"], ["online"], grain=grain, order_by=["-online"], parameters={"since": 1990}),
    )
    assert [str(online)[:10] for online, _ in run(descending)] == expected[::-1]


@pytest.mark.parametrize("grain", ["year", "quarter", "month", "week", "day"])
@pytest.mark.parametrize("engine", ["duck", "lite"])
def test_a_range_over_all_rows_on_a_truncated_time_dimension_keeps_every_bucket(request, engine, grain):
    source = request.getfixturevalue(engine)
    capacity = metrics_for(source)["capacity"]
    pipeline = metric_pipeline(capacity, source, Query(["turbines"], ["online"], grain=grain, parameters={"since": 2001}))
    # The range starts on Roscoe's day, after the start of its year, quarter, month and week.
    everything = filtered_pipeline(pipeline, "online", (dt.date(2001, 5, 17), dt.date(2015, 8, 9)))
    assert run(everything) == run(pipeline)


@pytest.mark.parametrize("engine", ["duck", "lite"])
def test_a_range_on_a_truncated_time_dimension_filters_the_rows_before_aggregation(request, engine):
    source = request.getfixturevalue(engine)
    capacity = metrics_for(source)["capacity"]
    by_week = metric_pipeline(capacity, source, Query(["turbines"], ["online"], grain="week", parameters={"since": 1990}))
    # The week of 2001-05-14 starts before the range but holds Roscoe's row of the 17th; 2010-11-02 is after it.
    ranged = filtered_pipeline(by_week, "online", (dt.date(2001, 5, 15), dt.date(2010, 11, 1)))
    sql = " ".join(pipeline_sql(ranged).split())
    assert sql.index("\"online\" >= ") < sql.index("GROUP BY")
    assert [(str(week)[:10], n) for week, n in run(ranged)] == [("2001-05-14", 1), ("2010-03-29", 1)]


def test_a_range_on_a_time_dimension_defined_by_an_expr_selects_buckets(duck):
    text = PROJECT.replace(
        "      online: {column: online, type: time, grains: [year, quarter, month, week, day]}\n",
        "      online: {expr: \"CAST(online AS DATE)\", type: time, grains: [week]}\n",
    )
    assert text != PROJECT
    capacity = metrics_for(duck, text)["capacity"]
    by_week = metric_pipeline(capacity, duck, Query(["turbines"], ["online"], grain="week", parameters={"since": 1990}))
    ranged = filtered_pipeline(by_week, "online", (dt.date(2001, 5, 15), dt.date(2010, 11, 1)))
    sql = " ".join(pipeline_sql(ranged).split())
    # The week of 2001-05-14 starts before the range and is dropped; that of 2010-11-01 starts inside it.
    assert sql.index("DATE_TRUNC('WEEK', CAST(online AS DATE)) >= ") < sql.index("GROUP BY")
    assert [(str(week)[:10], n) for week, n in run(ranged)] == [("2010-03-29", 1), ("2010-11-01", 1)]


@pytest.mark.parametrize("grain", ["year", "week"])
@pytest.mark.parametrize("name", ["online", "when"])
def test_a_global_range_over_the_span_of_a_truncated_time_dimension_keeps_every_bucket(duck, grain, name):
    text = PROJECT.replace("      online: {column: online,", f"      {name}: {{column: online,")
    assert ("online:" in text) == (name == "online")
    capacity = metrics_for(duck, text)["capacity"]
    pipeline = metric_pipeline(capacity, duck, Query(["turbines"], [name], grain=grain, parameters={"since": 1990}))
    # The span is the column's, not the bucket starts', so the last bucket's rows after its start stay in.
    span = column_values(pipeline, name, span=True)
    assert [str(v)[:10] for v in span] == ["1999-02-01", "2015-08-09"]
    assert column_values(pipeline, name)[-1].startswith("2015-01-01" if grain == "year" else "2015-08-03")
    everything = globally_filtered(pipeline, {name: Predicate(name, "range", span)})
    assert run(everything) == run(pipeline)


def test_a_global_range_over_the_span_of_a_truncated_time_dimension_keeps_every_bucket_of_a_parameterized_table():
    source = DuckDBSource(uri=":memory:", tables={"turbines": values_sql()}, table_params={"turbines": []})
    capacity = metrics_for(source)["capacity"]
    pipeline = metric_pipeline(capacity, source, Query(["turbines"], ["online"], grain="week", parameters={"since": 1990}))
    # Without a statement for the aggregated rows the span is the buckets', and so is the range.
    span = column_values(pipeline, "online", span=True)
    assert [str(v)[:10] for v in span] == ["1999-02-01", "2015-08-03"]
    everything = globally_filtered(pipeline, {"online": Predicate("online", "range", span)})
    assert run(everything) == run(pipeline)


def test_a_global_range_over_the_span_of_a_truncated_nanosecond_time_dimension_keeps_every_bucket():
    sql = values_sql().replace("DATE '", "TIMESTAMP_NS '").replace("', ", " 10:00:00.123456789', ")
    assert "TIMESTAMP_NS '2015-08-09 10:00:00.123456789'" in sql
    source = DuckDBSource(uri=":memory:", tables={"turbines": sql})
    capacity = metrics_for(source)["capacity"]
    pipeline = metric_pipeline(capacity, source, Query(["turbines"], ["online"], grain="week", parameters={"since": 1990}))
    span = column_values(pipeline, "online", span=True)
    # A datetime holds microseconds: the upper bound is rounded up to still hold the last row.
    assert span == (dt.datetime(1999, 2, 1, 10, 0, 0, 123456), dt.datetime(2015, 8, 9, 10, 0, 0, 123457))
    everything = globally_filtered(pipeline, {"online": Predicate("online", "range", span)})
    assert run(everything) == run(pipeline)


def test_a_global_range_filter_on_a_truncated_time_dimension_offers_the_span_of_its_column(dashboard):
    ops = dashboard
    ops.add_node(METRIC_ID, {"metric": "capacity", "measures": ["turbines"], "dimensions": ["online"],
                             "grain": "week"}, name="by_week")
    spec = {"mark": "bar", "encoding": {"x": {"field": "online", "type": "temporal"},
                                        "y": {"field": "turbines", "type": "quantitative"}}}
    ops.add_node(VIEW_ID, {"spec": spec}, name="chart")
    ops.connect("by_week.pipeline", "chart.data")
    chart = instance(ops, "chart")
    everything = chart._last_frame.to_pandas().values.tolist()
    editor = ops.editor
    editor.set_filters([{"column": "online", "widget": "range"}])
    span = editor._global_filters.span("online")
    assert [str(v)[:10] for v in span] == ["2001-05-17", "2015-08-09"]
    editor.set_filter_value("online", [v.isoformat() for v in span])
    assert chart._last_frame.to_pandas().values.tolist() == everything
    assert str(everything[-1][0])[:10] == "2015-08-03"


def test_a_value_on_a_truncated_time_dimension_selects_its_bucket(duck):
    capacity = metrics_for(duck)["capacity"]
    by_week = metric_pipeline(capacity, duck, Query(["turbines"], ["online"], grain="week", parameters={"since": 1990}))
    week = filtered_pipeline(by_week, "online", dt.date(2001, 5, 14))
    sql = " ".join(pipeline_sql(week).split())
    # The bucket's start, not the column's times, is matched below the aggregation.
    assert sql.index("DATE_TRUNC('WEEK', \"online\") >= ") < sql.index("GROUP BY")
    assert [(str(w)[:10], n) for w, n in run(week)] == [("2001-05-14", 1)]


@pytest.mark.parametrize("engine", ["duck", "lite"])
def test_a_time_dimension_orders_the_rows_unless_order_by_is_set(request, engine):
    source = request.getfixturevalue(engine)
    capacity = metrics_for(source)["capacity"]
    by_month = Query(["turbines"], ["online", "state"], grain="month", parameters={"since": 1990})
    transform = aggregate(capacity, by_month, capacity.values(by_month.parameters), source.dialect)
    assert transform.order_by == [["online", False]]
    got = [str(online)[:10] for online, *_ in run(metric_pipeline(capacity, source, by_month))]
    assert got == sorted(got)
    by_count = dataclasses.replace(by_month, order_by=["-turbines"])
    assert aggregate(capacity, by_count, {}, source.dialect).order_by == [["turbines", True]]
    by_state = Query(["turbines"], ["state"])
    assert aggregate(capacity, by_state, {}, source.dialect).order_by == []


def test_query_fields_are_checked(duck):
    capacity = metrics_for(duck)["capacity"]
    with pytest.raises(MetricError, match="has no measure 'power'"):
        metric_pipeline(capacity, duck, Query(["power"]))
    with pytest.raises(MetricError, match="A grain needs a time dimension"):
        metric_pipeline(capacity, duck, Query(["turbines"], ["state"], grain="year"))
    with pytest.raises(MetricError, match="has no grain 'hour'"):
        metric_pipeline(capacity, duck, Query(["turbines"], ["online"], grain="hour"))
    with pytest.raises(MetricError, match="Cannot order by '-year'"):
        metric_pipeline(capacity, duck, Query(["turbines"], ["state"], order_by=["-year"]))


# The node in a dashboard

def output(ops, name, port):
    return read_output(ops, name, port)


def instance(ops, name):
    return ops.editor.node_component(ops.instance_id(name))


@pytest.fixture
def dashboard(duck):
    editor = FlowDash(components=COMPONENTS)
    bind_source(editor, duck)
    editor.context[METRICS_KEY] = metrics_for(duck)
    ops = DashboardOps(editor)
    yield ops
    editor.dispose()


LIMITED = """\
metrics:
  ranked:
    source: data
    table: turbines
    measures: {mw: "SUM(t_cap)"}
    dimensions: {name: p_name}
    parameters:
      limit: {type: integer, default: 2}
  fixed:
    source: data
    sql: SELECT p_name FROM turbines LIMIT 3
  unlimited:
    source: data
    sql: SELECT p_name FROM (SELECT p_name FROM turbines LIMIT 3)
"""


@pytest.mark.parametrize("name, query, expected", [
    ("ranked", Query(["mw"], ["name"]), (2, "limit")),
    ("ranked", Query(["mw"], ["name"], limit=3), None),
    ("ranked", Query(["mw"], ["name"], parameters={"limit": 3}), None),
    ("capacity", Query(["capacity_mw"], ["state"]), None),
    ("top_projects", Query(), (2, "n")),
    ("top_projects", Query(parameters={"n": 5}), None),
    ("fixed", Query(), (3, None)),
    ("unlimited", Query(), None),
])
def test_default_limit_is_the_limit_the_metric_puts_on_its_rows(duck, name, query, expected):
    metrics = metrics_for(duck, PROJECT + LIMITED.removeprefix("metrics:\n"))
    assert default_limit(metrics[name], query) == expected


@pytest.mark.parametrize("sql, dialect, expected", [
    ("SELECT p_name FROM turbines FETCH FIRST 4 ROWS ONLY", None, (4, None)),
    ("SELECT p_name FROM turbines ORDER BY p_name OFFSET 1 ROWS FETCH NEXT 4 ROWS ONLY", None, (4, None)),
    ("SELECT p_name FROM turbines FETCH FIRST ROW ONLY", None, (1, None)),
    ("SELECT p_name FROM turbines FETCH FIRST :n ROWS ONLY", None, (2, "n")),
    ("SELECT p_name FROM turbines FETCH FIRST 10 PERCENT ROWS ONLY", None, None),
    ("SELECT p_name FROM (SELECT p_name FROM turbines FETCH FIRST 4 ROWS ONLY) AS t", None, None),
    ("SELECT TOP 5 p_name FROM turbines", "tsql", (5, None)),
    ("SELECT TOP (:n) p_name FROM turbines", "tsql", (2, "n")),
    ("SELECT p_name FROM (SELECT TOP 5 p_name FROM turbines) AS t", "tsql", None),
])
def test_default_limit_reads_fetch_first_and_top(duck, sql, dialect, expected):
    metric = dataclasses.replace(metrics_for(duck)["top_projects"], sql=sql)
    assert default_limit(metric, Query(), dialect) == expected


def test_metric_provenance_counts_the_largest_fetch_after_a_preview(dashboard):
    dashboard.add_node(METRIC_ID, {"metric": "top_projects"}, name="top")
    top = instance(dashboard, "top")
    assert len(fetch(top.result(), 1)) == 1
    assert len(fetch(top.result())) == 2
    assert top.__flowdash_provenance__()["label"] == "Metric: top_projects, first 2 rows"


def test_a_view_of_a_metric_cut_at_its_own_limit_says_so(dashboard):
    ops = dashboard
    ops.add_node(METRIC_ID, {"metric": "top_projects"}, name="top")
    ops.add_node(VIEW_ID, {"spec": {"mark": "bar", "encoding": {
        "x": {"field": "p_name", "type": "nominal"}, "y": {"field": "capacity_kw", "type": "quantitative"}}}},
        name="chart")
    ops.connect("top.pipeline", "chart.data")
    assert len(output(ops, "top", "data")) == 2
    provenance, _ = ops.editor.node_provenance(ops.instance_id("chart"))
    assert (provenance.label, provenance.icon) == ("Metric: top_projects, first 2 rows", "warning")
    # FlowDash takes it for a warning by its level, or by its icon before it had levels.
    assert getattr(provenance, "level", provenance.icon) == "warning"
    top = ops.editor.node_component(ops.instance_id("top"))
    assert top.__flowdash_provenance__()["level"] == "warning"
    assert provenance.detail == ("Projects ranked by capacity. Its results stop at the metric's limit of 2 rows, "
                                 "so any rows past those are left out.")

    ops.set_inputs("top", {"parameters": {"n": 2}})
    assert len(output(ops, "top", "data")) == 2
    provenance, _ = ops.editor.node_provenance(ops.instance_id("chart"))
    assert (provenance.label, provenance.icon) == ("Metric: top_projects", None)


def test_a_brush_on_a_truncated_time_dimension_keeps_the_buckets_it_highlights(dashboard):
    ops = dashboard
    ops.add_node(METRIC_ID, {"metric": "capacity", "measures": ["turbines"], "dimensions": ["online"],
                             "grain": "month"}, name="monthly")
    ops.set_inputs("monthly", {"parameters": {"since": 1990}})
    ops.add_node(FILTER_ID, {}, name="brushed")
    ops.connect("monthly.pipeline", "brushed.pipeline")
    # A chart highlights the bars whose start is inside the brush: November but not March of 2010.
    instance(ops, "brushed").selection = Selection((
        Predicate("online", "range", (dt.datetime(2010, 3, 15), dt.datetime(2010, 11, 15))),
    ))
    frame = fetch(output(ops, "brushed", "filtered"), 1000)
    assert [(str(month)[:10], n) for month, n in frame.values.tolist()] == [("2010-11-01", 1)]


def test_metric_node_in_a_dashboard(dashboard):
    ops = dashboard
    ops.add_node(METRIC_ID, {"metric": "capacity", "measures": ["capacity_mw"], "dimensions": ["state", "online"],
                             "grain": "year", "order_by": ["state", "online"]}, name="capacity")
    ops.add_node("Widgets/Select", {"label": "State", "default_options": ["TX", "IA"]}, name="pick")
    ops.add_node(FILTER_ID, {"field": "t_state"}, name="by_state")
    ops.connect("capacity.pipeline", "by_state.pipeline")
    ops.connect("pick.selected", "by_state.value")
    ops.add_node(DATA_ID, {}, name="rows")
    ops.connect("by_state.filtered", "rows.pipeline")
    ops.add_node(VIEW_ID, {"spec": {"mark": "bar", "encoding": {
        "x": {"field": "online", "type": "temporal"}, "y": {"field": "capacity_mw", "type": "quantitative"}}}},
        name="chart")
    ops.connect("by_state.filtered", "chart.data")

    frame = output(ops, "rows", "data")
    assert [(s, str(o)[:4], v) for s, o, v in frame.values.tolist()] == [("TX", "2001", 1.5), ("TX", "2010", 4.5)]
    assert output(ops, "capacity", "data")["state"].tolist() == ["IA", "TX", "TX"]

    ops.set_inputs("capacity", {"parameters": {"since": 2005}})
    frame = output(ops, "rows", "data")
    assert [(s, str(o)[:4], v) for s, o, v in frame.values.tolist()] == [("TX", "2010", 4.5)]

    problems = ops.set_inputs("capacity", {"parameters": {"since": "soon"}})
    assert problems == ["Parameter 'since' of metric 'capacity': expected an integer, got 'soon'."]
    with pytest.raises(OutputUnavailable, match="expected an integer, got 'soon'"):
        ops.node_output("capacity.pipeline")
    ops.set_inputs("capacity", {"parameters": {"since": 2005}})
    with pytest.raises(OperationError, match="has no measure 'power'"):
        ops.set_config("capacity", {"measures": ["power"]})
    with pytest.raises(OperationError, match="no metric `nope`; its metrics are: `capacity`, `top_projects`"):
        ops.add_node(METRIC_ID, {"metric": "nope"}, name="nope")


def test_metric_node_takes_parameters_from_a_wired_dict(dashboard):
    ops = dashboard
    ops.add_node(METRIC_ID, {"metric": "top_projects"}, name="top")
    assert len(output(ops, "top", "data")) == 2
    ops.set_inputs("top", {"parameters": {"n": 3, "states": ["TX"]}})
    assert output(ops, "top", "data").values.tolist() == [["Roscoe", 3500], ["Horse Hollow", 2500]]


def test_a_sql_node_reads_a_metric_node_s_whole_result_by_the_node_s_name(dashboard):
    ops = dashboard
    set_row_ceiling(ops.editor, 2)
    ops.add_node(METRIC_ID, {"metric": "capacity", "measures": ["capacity_mw"], "dimensions": ["year"]}, name="cap")
    assert len(output(ops, "cap", "data")) == 2
    ops.add_node(SQL_ID, {"sql": "SELECT COUNT(*) AS years, SUM(capacity_mw) AS mw FROM cap"}, name="total")
    ops.connect("cap.result", "total.source")
    assert output(ops, "total", "data").values.tolist() == [[3, 7.0]]
    ops.set_inputs("cap", {"parameters": {"since": 2005}})
    assert output(ops, "total", "data").values.tolist() == [[2, 5.5]]

    ops.add_node(METRIC_ID, {"metric": "top_projects"}, name="top")
    ops.add_node(SQL_ID, {"sql": "SELECT p_name FROM top WHERE capacity_kw > 3000"}, name="big")
    ops.connect("top.result", "big.source")
    assert output(ops, "big", "data")["p_name"].tolist() == ["Roscoe"]
    ops.set_inputs("top", {"parameters": {"n": 1}})
    assert output(ops, "big", "data")["p_name"].tolist() == ["Roscoe"]
    ops.set_inputs("top", {"parameters": {"states": ["CA"]}})
    assert output(ops, "big", "data")["p_name"].tolist() == []


def test_a_sql_node_joins_two_nodes_of_one_metric(dashboard):
    ops = dashboard
    by_state = {"metric": "capacity", "measures": ["capacity_mw"], "dimensions": ["state"]}
    ops.add_node(METRIC_ID, by_state, name="a")
    ops.add_node(METRIC_ID, by_state, name="b")
    ops.set_inputs("b", {"parameters": {"since": 2005}})
    ops.add_node(SQL_ID, {"sql": "SELECT a.state, a.capacity_mw AS all_mw, b.capacity_mw AS recent_mw "
                                 "FROM a LEFT JOIN b USING (state) ORDER BY a.state"}, name="joined")
    ops.connect("a.result", "joined.source")
    ops.connect("b.result", "joined.source")
    assert output(ops, "joined", "data").values.tolist() == [["IA", 1.0, 1.0], ["TX", 6.0, 4.5]]
    assert sorted(instance(ops, "joined")._input.get_tables()) == ["a", "b", "turbines"]


@pytest.mark.parametrize("name", ["turbines", "Turbines"])
def test_a_metric_result_named_like_a_table_of_its_source_is_renamed(duck, name):
    metric = dataclasses.replace(metrics_for(duck)["top_projects"], name=name)
    pipeline = metric_pipeline(metric, duck, Query())
    assert pipeline.table == result_table(pipeline) == f"{name}_result"
    assert result_source(pipeline).execute("SELECT COUNT(*) AS n FROM turbines_result")["n"].tolist() == [2]


def test_a_metric_result_keeps_the_limit_the_node_asks_for(duck):
    capacity = metrics_for(duck)["capacity"]
    pipeline = metric_pipeline(capacity, duck, Query(["capacity_mw"], ["year"], limit=1), limit=2)
    source = result_source(pipeline)
    assert source.execute("SELECT COUNT(*) AS n FROM capacity")["n"].tolist() == [1]
    top = metric_pipeline(metrics_for(duck)["top_projects"], duck, Query(limit=1, parameters={"n": 5}), limit=3)
    assert result_source(top).execute("SELECT COUNT(*) AS n FROM top_projects")["n"].tolist() == [1]


def test_a_metric_result_reads_every_row_its_limit_asks_for_over_the_row_ceiling(duck):
    capacity = metrics_for(duck)["capacity"]
    pipeline = metric_pipeline(capacity, duck, Query(["capacity_mw"], ["year"], limit=5), limit=2)
    assert len(fetch(pipeline)) == 2
    assert result_source(pipeline).execute("SELECT COUNT(*) AS n FROM capacity")["n"].tolist() == [3]


KPI_SPEC = {"mark": "text", "encoding": {"text": {"field": "capacity_mw", "type": "quantitative"}}}
STATE_SPEC = {
    "mark": "bar",
    "encoding": {
        "x": {"field": "state", "type": "nominal"},
        "y": {"field": "capacity_mw", "type": "quantitative"},
    },
}


def test_a_global_filter_on_a_dimension_reaches_a_view_of_an_aggregated_metric(dashboard, executed):
    ops = dashboard
    ops.add_node(METRIC_ID, {"metric": "capacity", "measures": ["capacity_mw"]}, name="total")
    ops.add_node(VIEW_ID, {"spec": KPI_SPEC}, name="kpi")
    ops.connect("total.pipeline", "kpi.data")
    kpi = instance(ops, "kpi")
    assert list(kpi.__flowdash_columns__()) == ["capacity_mw", "state", "year", "online"]
    # The values the metric aggregates: Alta came online before the default `since`.
    assert kpi.__flowdash_column_values__("state") == ["IA", "TX"]
    assert kpi.__flowdash_column_values__("year") == [2001, 2010, 2015]

    executed.clear()
    assert not kpi.__flowdash_apply_filters__({"state": Predicate("state", "in", ("TX",))})
    assert kpi._last_frame.to_pandas().values.tolist() == [[6.0]]
    assert any("\"t_state\" IN ('TX')" in q for q in executed)
    assert output(ops, "total", "data").values.tolist() == [[7.0]]

    kpi.__flowdash_apply_filters__({"year": Predicate("year", "range", ("2005", "2020"))})
    assert kpi._last_frame.to_pandas().values.tolist() == [[5.5]]
    _, unapplied = pipeline_queryable(output(ops, "total", "pipeline")).apply_filters(
        [Predicate("state", "range", (1, 2))]
    )
    assert [(u.column, u.reason) for u in unapplied] == [("state", "holds text, which have no range")]

    metric = instance(ops, "total")
    metric.__flowdash_apply_filters__({"state": Predicate("state", "in", ("IA",))})
    assert fetch(metric._shown(metric._object)).values.tolist() == [[1.0]]


def test_a_global_filter_on_a_dimension_the_metric_groups_by_filters_before_it_aggregates(dashboard):
    ops = dashboard
    ops.add_node(METRIC_ID, {"metric": "capacity", "measures": ["capacity_mw"], "dimensions": ["state"],
                             "order_by": ["state"]}, name="by_state")
    ops.add_node(VIEW_ID, {"spec": STATE_SPEC}, name="chart")
    ops.connect("by_state.pipeline", "chart.data")
    chart = instance(ops, "chart")
    assert list(chart.__flowdash_columns__()) == ["state", "capacity_mw", "year", "online"]
    chart.__flowdash_apply_filters__({"state": Predicate("state", "in", ("IA",)),
                                      "year": Predicate("year", "in", ("2015",))})
    assert chart._last_frame.to_pandas().values.tolist() == [["IA", 1.0]]


REGIONS = """\
metrics:
  capacity:
    source: data
    table: turbines
    measures: {capacity_mw: "SUM(t_cap) / 1000.0"}
    dimensions:
      state: t_state
      region: state
"""


def test_a_global_filter_on_a_dimension_filters_its_own_column_though_another_dimension_has_its_name():
    regions = f"SELECT *, CASE WHEN t_state = 'TX' THEN 'south' ELSE 'north' END AS state FROM ({values_sql()})"
    source = DuckDBSource(uri=":memory:", tables={"turbines": regions})
    editor = FlowDash(components=COMPONENTS)
    bind_source(editor, source)
    editor.context[METRICS_KEY] = metrics_for(source, REGIONS)
    ops = DashboardOps(editor)
    try:
        ops.add_node(METRIC_ID, {"metric": "capacity", "measures": ["capacity_mw"], "dimensions": ["state"],
                                 "order_by": ["state"]}, name="by_state")
        ops.add_node(VIEW_ID, {"spec": STATE_SPEC}, name="chart")
        ops.connect("by_state.pipeline", "chart.data")
        chart = instance(ops, "chart")
        assert chart.__flowdash_column_values__("region") == ["north", "south"]
        assert not chart.__flowdash_apply_filters__({"region": Predicate("region", "in", ("south",))})
        assert chart._last_frame.to_pandas().values.tolist() == [["TX", 6.0]]
    finally:
        editor.dispose()


def test_a_sql_metric_offers_no_dimensions_to_a_global_filter(dashboard):
    ops = dashboard
    ops.add_node(METRIC_ID, {"metric": "top_projects"}, name="top")
    top = instance(ops, "top")
    assert list(top.__flowdash_columns__()) == ["p_name", "capacity_kw"]
    assert top.__flowdash_column_values__("t_state") is None


async def test_metric_choices_and_presets(dashboard):
    from panel_flowdash.config_choices import node_choices

    ops = dashboard
    presets = metric_presets(ops.editor.context)
    assert [p["title"] for p in presets] == ["capacity (metric)", "top_projects (metric)"]
    assert presets[0]["config"] == {"metric": "capacity", "measures": ["capacity_mw"]}
    ops.add_node(METRIC_ID, {"metric": "capacity", "measures": ["turbines"], "dimensions": ["online"]}, name="m")
    choices = await node_choices(ops.editor, ops.instance_id("m"))
    assert choices["metric"].values() == ["capacity", "top_projects"]
    assert choices["dimensions"].values() == ["state", "year", "online"]
    assert choices["dimensions"].types == {"state": "categorical", "year": "categorical", "online": "datetime"}
    assert choices["measures"].types == dict.fromkeys(choices["measures"].values(), "number")
    assert choices["grain"].values() == ["", "year", "quarter", "month", "week", "day"]
    assert choices["order_by"].labelled()["turbines (descending)"] == "-turbines"
    ops.add_node(FILTER_ID, {}, name="f")
    ops.connect("m.pipeline", "f.pipeline")
    field = (await node_choices(ops.editor, ops.instance_id("f")))["field"].values()
    assert field == ["online", "turbines", "p_name", "t_state", "p_year", "t_cap"]


def test_build_routes_reads_the_project_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "turbines.csv"
    data.write_text("p_name,t_state,p_year,online,t_cap\n" + "".join(f"{n},{s},{y},{d},{c}\n" for n, s, y, d, c in ROWS))
    project = tmp_path / PROJECT_FILE
    project.write_text(PROJECT.replace("source: data", "source: turbines"))
    routes = build_routes([str(data)], project=project)
    assert routes
    # A metric that does not work on its source is left out; the app serves the others.
    project.write_text(PROJECT.replace("source: data", "source: turbines").replace("p_year, op", "p_yeer, op"))
    assert build_routes([str(data)], project=project)
    # A definition the loader cannot read stops startup with where it is written.
    project.write_text(PROJECT.replace("source: data", "source: turbines").replace("COUNT(*)", "COUNT(*"))
    with pytest.raises(ProjectError, match=r"flowdash.yaml:\d+:\d+: "):
        build_routes([str(data)], project=project)


def test_dates_coerce(duck):
    text = "metrics:\n  m:\n    source: data\n    table: turbines\n    measures: {n: \"COUNT(*)\"}\n" \
           "    parameters:\n      after: {type: date, column: online, op: \">=\", default: \"2010-01-01\"}\n" \
           "      span: {type: \"range[date]\", column: online}\n"
    metric = metrics_for(duck, text)["m"]
    assert metric.values({})["after"] == dt.date(2010, 1, 1)
    assert run(metric_pipeline(metric, duck, Query(["n"], parameters={"span": ["2010-01-01", None]}))) == [(3,)]
    assert run(metric_pipeline(metric, duck, Query(["n"], parameters={"span": [None, "2010-06-30"], "after": "1990-01-01"}))) == [(3,)]


# Review follow-ups

def test_null_takes_the_default_and_a_required_parameter_needs_a_value(duck):
    capacity = metrics_for(duck)["capacity"]
    assert capacity.values({"since": None}) == {"since": 2000}
    text = PROJECT.replace("default: 2000, column: p_year", "column: p_year, options: [2000, 2010]")
    optional = metrics_for(duck, text)["capacity"]
    assert optional.values({"since": None}) == {"since": None}
    with pytest.raises(MetricError, match="is not one of 2000, 2010"):
        optional.values({"since": 1990})
    top = metrics_for(duck)["top_projects"]
    assert top.values({"n": None, "states": None}) == {"n": 2, "states": ["CA", "TX", "IA"]}
    required = read_metrics(parse_project(
        "metrics:\n  m:\n    source: data\n    sql: SELECT * FROM turbines LIMIT :n\n"
        "    parameters:\n      n: {type: integer, required: true}\n"))["m"]
    with pytest.raises(MetricError, match="needs a value for 'n'"):
        required.values({"n": None})


def test_sql_parameters_need_a_default_or_required():
    assert problems(
        "metrics:\n  m:\n    source: data\n    sql: SELECT * FROM t LIMIT :n\n    parameters:\n      n: {type: integer}\n"
    ) == ["flowdash.yaml:6:7: Parameter 'n' of a SQL metric needs a `default` or `required: true`."]
    assert problems(
        "metrics:\n  m:\n    source: data\n    sql: SELECT * FROM t LIMIT :n\n    parameters:\n"
        "      n: {type: number, default: 1}\n"
    ) == ["flowdash.yaml:4:10: Parameter :n in LIMIT or OFFSET must be an integer."]


def test_a_negative_row_count_is_refused(duck):
    top = metrics_for(duck, PROJECT.replace("bounds: [1, 50]", "bounds: [null, 50]"))["top_projects"]
    with pytest.raises(MetricError, match="is a row count; it cannot be -1"):
        bind_sql(top, top.values({"n": -1}), "duckdb")


def test_limit_and_order_by_are_parameters_of_a_structured_metric(duck):
    capacity = metrics_for(duck)["capacity"]
    by_state = Query(["capacity_mw"], ["state"], order_by=["state"])
    assert [r[0] for r in run(metric_pipeline(capacity, duck, by_state))] == ["IA", "TX"]
    top = Query(["capacity_mw"], ["state"], order_by=["state"], parameters={"limit": 1, "order_by": ["-capacity_mw"]})
    assert run(metric_pipeline(capacity, duck, top)) == [("TX", 6.0)]
    with pytest.raises(MetricError, match="Parameter 'limit' of metric 'capacity': .*bounds"):
        metric_pipeline(capacity, duck, Query(["turbines"], parameters={"limit": 0}))
    declared = metrics_for(duck, PROJECT.replace(
        "      since:", "      limit: {type: integer, default: 1, bounds: [1, 5]}\n      since:"))["capacity"]
    assert len(run(metric_pipeline(declared, duck, Query(["turbines"], ["state"])))) == 1
    with pytest.raises(MetricError, match=r"outside the bounds \[1, 5\]"):
        metric_pipeline(declared, duck, Query(["turbines"], ["state"], parameters={"limit": 9}))
    assert problems(PROJECT.replace("      since:", "      limit: {type: number}\n      since:"))[0].endswith(
        "Parameter 'limit' sets the metric's limit: it is of type integer and has no column or op.")


def test_order_by_refuses_a_doubled_minus_and_fields_are_deduplicated(duck):
    capacity = metrics_for(duck)["capacity"]
    with pytest.raises(MetricError, match="Cannot order by '--turbines'"):
        metric_pipeline(capacity, duck, Query(["turbines"], ["state"], order_by=["--turbines"]))
    from lumen.flowdash.nodes import metric_query

    query = metric_query({"measures": ["turbines", "turbines"], "dimensions": ["state", "state"]})
    assert list(metric_pipeline(capacity, duck, query).schema) == ["state", "turbines"]


def test_dimension_filters_are_coerced_to_the_column_type(duck):
    capacity = metrics_for(duck)["capacity"]
    assert run(metric_pipeline(capacity, duck, Query(["turbines"], parameters={"year": "2010"}))) == [(2,)]
    with pytest.raises(MetricError, match="Filter 'year' of metric 'capacity': expected an integer, got 'soon'"):
        metric_pipeline(capacity, duck, Query(["turbines"], parameters={"year": "soon"}))
    with pytest.raises(MetricError, match="Filter 'state' of metric 'capacity': expected a string, got 1"):
        metric_pipeline(capacity, duck, Query(["turbines"], parameters={"state": [1]}))


def test_sqlite_grains_are_timestamps(lite, duck):
    for source in (lite, duck):
        capacity = metrics_for(source)["capacity"]
        pipeline = metric_pipeline(capacity, source, Query(["turbines"], ["online"], grain="year", order_by=["online"]))
        frame = fetch(pipeline, 10)
        assert str(frame["online"].dtype).startswith("datetime64"), source
        assert pipeline.schema["online"]["type"] == "string" and pipeline.schema["online"]["format"] == "datetime"


def test_sqlite_runs_queries_with_colons_in_literals_and_comments(lite):
    text = PROJECT.replace(
        "WHERE t_state IN (:states)",
        "WHERE t_state IN (:states) AND p_name != 'a :b' AND p_name != 'c \\\\:d' -- top :n\n     ",
    )
    top = metrics_for(lite, text)["top_projects"]
    assert run(metric_pipeline(top, lite, Query(parameters={"states": ["x :y", "TX"]}))) == [
        ("Roscoe", 3500), ("Horse Hollow", 2500)]


def test_sql_metric_filters_only_the_tables_its_outer_query_reads(duck):
    text = PROJECT + """\
  shares:
    source: data
    sql: |
      SELECT t_state, SUM(t_cap) * 1.0 / (SELECT SUM(t_cap) FROM turbines) AS share
      FROM turbines GROUP BY t_state ORDER BY t_state
  shadowed:
    source: data
    sql: |
      WITH turbines AS (SELECT p_name, t_cap FROM main.turbines WHERE t_cap > 1500)
      SELECT p_name, SUM(t_cap) AS kw FROM turbines GROUP BY p_name ORDER BY p_name
"""
    metrics = metrics_for(duck, text)
    texas = filtered_pipeline(metric_pipeline(metrics["shares"], duck, Query()), "p_year", 2010)
    assert run(texas) == [("TX", 4500 / 10000)]
    shadowed = metric_pipeline(metrics["shadowed"], duck, Query())
    assert run(shadowed) == [("Alta", 3000), ("Horse Hollow", 2500), ("Roscoe", 2000)]
    assert run(filtered_pipeline(shadowed, "kw", (2500, None))) == [("Alta", 3000), ("Horse Hollow", 2500)]
    with pytest.raises(ValueError, match="no column 't_state'"):
        filtered_pipeline(shadowed, "t_state", "TX")


@pytest.mark.parametrize("function", ["fts3_tokenizer", "current_query", "txid_current", "query_to_xml", "pg_read_file", "dblink"])
def test_more_functions_are_denied(function):
    from lumen.flowdash.checks import DENIED_FUNCTIONS

    assert "current_role" in DENIED_FUNCTIONS
    text = f"metrics:\n  m:\n    source: data\n    table: t\n    measures:\n      x: \"COUNT({function}('a'))\"\n"
    assert problems(text)[0].endswith(f"Measure 'x' calls {function}(), which reads the engine's settings, environment, files or other tables.")


def test_parameter_nodes_drive_a_metric_from_widgets(dashboard):
    from lumen.flowdash import PARAMETER_ID

    ops = dashboard
    ops.add_node(METRIC_ID, {"metric": "top_projects"}, name="top")
    ops.add_node("Widgets/Slider", {"label": "N", "default_start": 1, "default_end": 10, "default_value": 1},
                 name="slider")
    ops.add_node(PARAMETER_ID, {"parameter": "n"}, name="n")
    ops.connect("slider.selected", "n.value")
    ops.connect("n.parameters", "top.parameters")
    ops.add_node(PARAMETER_ID, {"parameter": "states"}, name="states")
    ops.set_inputs("states", {"value": ["TX"]})
    ops.connect("states.parameters", "top.parameters")
    assert output(ops, "top", "data").values.tolist() == [["Roscoe", 3500]]
    instance(ops, "slider").value = 3
    assert output(ops, "n", "parameters") == {"n": 3}
    assert output(ops, "top", "data").values.tolist() == [["Roscoe", 3500], ["Horse Hollow", 2500]]
    with pytest.raises(OperationError, match="No metric takes a parameter 'm'"):
        ops.add_node(PARAMETER_ID, {"parameter": "m"}, name="m")


def test_an_empty_list_leaves_the_other_items_of_its_in(duck):
    text = (
        "metrics:\n  m:\n    source: data\n    sql: SELECT p_name FROM turbines WHERE t_state IN (:ex, 'CA')\n"
        "    parameters:\n      ex: {type: \"list[string]\", default: [TX]}\n"
    )
    metric = metrics_for(duck, text)["m"]
    assert run(metric_pipeline(metric, duck, Query(parameters={"ex": []}))) == [("Alta",)]


@pytest.mark.parametrize("op, given, rows", [
    ("IN", ["TX"], 3), ("IN", ["TX", "CA"], 4), ("IN", [], 5), ("NOT IN", ["TX"], 2), ("NOT IN", [], 5),
])
def test_a_list_in_without_parentheses_binds_as_with_them(duck, op, given, rows):
    text = (
        f"metrics:\n  m:\n    source: data\n    sql: SELECT p_name FROM turbines WHERE t_state {op} :ex\n"
        "    parameters:\n      ex: {type: \"list[string]\", default: [TX]}\n"
    )
    metric = metrics_for(duck, text)["m"]
    sql = bind_sql(metric, {"ex": given}, "duckdb")
    assert "'[" not in sql and "NULL" not in sql
    assert len(run(metric_pipeline(metric, duck, Query(parameters={"ex": given})))) == rows


@pytest.mark.parametrize("sql, message", [
    ("SELECT p_name FROM turbines WHERE t_state = :ex", "List parameter 'ex' of metric 'm' may only be used in IN"),
    ("SELECT p_name FROM turbines WHERE t_state IN (:other)", "placeholder :other that is not one of its parameters"),
])
def test_bind_sql_refuses_a_placeholder_it_cannot_bind(duck, sql, message):
    text = (
        "metrics:\n  m:\n    source: data\n    sql: SELECT p_name FROM turbines WHERE t_state IN :ex\n"
        "    parameters:\n      ex: {type: \"list[string]\", default: [TX]}\n"
    )
    metric = dataclasses.replace(metrics_for(duck, text)["m"], sql=sql)
    with pytest.raises(MetricError, match=re.escape(message)):
        bind_sql(metric, {"ex": ["TX"]}, "duckdb")


@pytest.mark.parametrize("sql, rows", [
    ("SELECT p_name FROM turbines WHERE p_year > 2009 AND t_state IN (:ex) "
     "UNION ALL SELECT p_name FROM turbines WHERE t_state NOT IN (:ex)", 8),
    ("SELECT p_name FROM turbines WHERE t_state IN (:ex) EXCEPT SELECT p_name FROM turbines WHERE p_year > 2009", 1),
    ("SELECT t_state, COUNT(*) AS n FROM turbines GROUP BY t_state HAVING t_state IN (:ex) AND COUNT(*) > 0", 3),
])
def test_an_empty_list_drops_its_condition_in_each_select_of_the_result(duck, sql, rows):
    text = (
        f"metrics:\n  m:\n    source: data\n    sql: \"{sql}\"\n"
        "    parameters:\n      ex: {type: \"list[string]\", default: [CA]}\n"
    )
    metric = metrics_for(duck, text)["m"]
    assert len(run(metric_pipeline(metric, duck, Query(parameters={"ex": []})))) == rows


def test_an_empty_list_default_in_a_subquery_leaves_the_metric_out(duck):
    text = (
        "metrics:\n  m:\n    source: data\n    sql: \"SELECT p_name FROM turbines WHERE p_name NOT IN "
        "(SELECT p_name FROM turbines WHERE t_state IN (:ex))\"\n"
        "    parameters:\n      ex: {type: \"list[string]\", default: []}\n"
    )
    metrics, warnings = failures_for(duck, text)
    assert list(metrics) == [] and "'ex' of metric 'm' is an empty list" in metrics.failures["m"].message
    assert len(warnings) == 1


def test_a_sql_metric_filter_never_reaches_the_right_side_of_except(duck):
    text = PROJECT + """\
  newer:
    source: data
    sql: SELECT p_name FROM turbines EXCEPT SELECT p_name FROM turbines WHERE p_year < 2005
"""
    newer = metric_pipeline(metrics_for(duck, text)["newer"], duck, Query())
    assert sorted(run(filtered_pipeline(newer, "t_state", "TX"))) == [("Horse Hollow",)]


@pytest.mark.parametrize("where, rows", [
    ("t_state NOT IN (:ex)", 5),
    ("p_year > 2000 AND t_state NOT IN (:ex)", 4),
    ("(p_year > 2000 AND (t_state IN (:ex)))", 4),
    ("p_year > 2000 AND NOT (t_state IN (:ex))", 4),
])
def test_an_empty_list_drops_the_condition_it_is_anded_into(duck, where, rows):
    text = (
        f"metrics:\n  m:\n    source: data\n    sql: SELECT * FROM turbines WHERE {where}\n"
        "    parameters:\n      ex: {type: \"list[string]\", default: [CA]}\n"
    )
    metric = metrics_for(duck, text)["m"]
    assert len(run(metric_pipeline(metric, duck, Query(parameters={"ex": []})))) == rows


@pytest.mark.parametrize("sql", [
    "SELECT p_name FROM turbines WHERE p_name NOT IN (SELECT p_name FROM turbines WHERE t_state IN (:ex))",
    "SELECT p_name FROM turbines AS o WHERE NOT EXISTS "
    "(SELECT 1 FROM turbines AS i WHERE i.p_name = o.p_name AND i.t_state IN (:ex))",
    "SELECT p_name FROM turbines EXCEPT SELECT p_name FROM turbines WHERE t_state IN (:ex)",
    "SELECT o.p_name FROM turbines AS o LEFT JOIN (SELECT p_name FROM turbines WHERE t_state IN (:ex)) AS x "
    "ON x.p_name = o.p_name WHERE x.p_name IS NULL",
    "WITH sel AS (SELECT p_name FROM turbines WHERE t_state IN (:ex)) "
    "SELECT p_name FROM turbines WHERE p_name NOT IN (SELECT p_name FROM sel)",
    "SELECT a.p_name FROM turbines AS a JOIN turbines AS b ON a.p_name = b.p_name AND b.t_state IN (:ex)",
    "SELECT COUNT(*) FILTER (WHERE t_state IN (:ex)) AS n FROM turbines",
    "SELECT p_name FROM turbines WHERE NOT NOT t_state IN (:ex)",
    "SELECT p_name FROM turbines WHERE NOT (t_state IN (:ex) AND p_year > 0)",
    "SELECT p_name FROM turbines WHERE (t_state IN (:ex)) IS TRUE",
    "SELECT t_state FROM turbines GROUP BY t_state HAVING COUNT(*) > 5 OR t_state IN (:ex)",
    "SELECT * FROM turbines WHERE p_year > 2010 OR t_state IN (:ex)",
    "SELECT * FROM turbines WHERE NOT (p_year > 2010 OR t_state NOT IN (:ex))",
    "SELECT t_state IN (:ex) AS picked FROM turbines",
    "SELECT * FROM turbines WHERE (t_state IN (:ex)) = FALSE",
])
def test_an_empty_list_is_refused_where_dropping_its_condition_changes_the_query(duck, sql):
    text = (
        f"metrics:\n  m:\n    source: data\n    sql: \"{sql}\"\n"
        "    parameters:\n      ex: {type: \"list[string]\", default: [CA]}\n"
    )
    metric = metrics_for(duck, text)["m"]
    with pytest.raises(MetricError, match="'ex' of metric 'm' is an empty list, which only drops a condition ANDed "
                       "into the WHERE or HAVING of the query's outermost SELECT"):
        metric_pipeline(metric, duck, Query(parameters={"ex": []}))


def test_parameter_tiles_start_hidden_and_duplicates_warn(dashboard):
    from lumen.flowdash import PARAMETER_ID

    ops = dashboard
    ops.add_node(METRIC_ID, {"metric": "top_projects"}, name="top")
    for name in ("a", "b"):
        ops.add_node(PARAMETER_ID, {"parameter": "n"}, name=name)
        ops.set_inputs(name, {"value": 1 if name == "a" else 3})
        ops.connect(f"{name}.parameters", "top.parameters")
    hidden = {e["instance_id"] for e in ops.editor.layout if e.get("visible") is False}
    assert {ops.instance_id("a"), ops.instance_id("b"), ops.instance_id("top")} <= hidden
    assert len(output(ops, "top", "data")) == 3
    from panel_flowdash.config_check import check_node_sync

    result = check_node_sync(ops.editor, ops.instance_id("top"))
    assert result.warnings == ["More than one Lumen Parameter node sets 'n'; the one wired last wins."]


def test_check_metric_probes_every_grain_of_a_time_dimension_in_one_statement(duck, executed):
    from lumen.flowdash.metrics import check_metric

    text = PROJECT.replace(
        "online: {column: online, type: time, grains: [year, quarter, month, week, day]}",
        "online: {column: online, type: time, grains: [year, month]}\n"
        "      built: {expr: \"MAKE_DATE(p_year, 1, 1)\", type: time, grains: [quarter, week]}",
    )
    capacity = metrics_for(duck, text)["capacity"]
    times = {d.name: d for d in capacity.dimensions.values() if d.time}
    assert set(times) == {"online", "built"}
    executed.clear()
    check_metric(capacity, duck)
    probes = [q for q in executed if q.endswith("LIMIT 0")]
    assert len(probes) == 1 + len(times)
    marker = {"online": '"online"', "built": "MAKE_DATE"}
    all_grains = {grain for d in times.values() for grain in d.grains}
    for name, d in times.items():
        (probe,) = [q for q in probes if "DATE_TRUNC" in q and marker[name] in q]
        for grain in all_grains:
            assert (f"DATE_TRUNC('{grain.upper()}'" in probe) == (grain in d.grains)

    capacity = metrics_for(duck)["capacity"]
    bad = dataclasses.replace(
        capacity,
        dimensions={
            **capacity.dimensions,
            "online": dataclasses.replace(capacity.dimensions["online"], expr="CAST(online AS VARCHAR)", column=None),
        },
    )
    with pytest.raises(ValueError, match="refused its query"):
        check_metric(bad, duck)


def test_dimension_types_mark_time_dimensions_and_the_rest_as_categories():
    from lumen.flowdash.metrics import Dimension, dimension_types

    assert dimension_types({"online": {"column": "online", "type": "time"}, "state": {"column": "state"}}) == {
        "online": "datetime", "state": "categorical",
    }
    assert dimension_types({"d": Dimension("d", "d", time=True)}) == {"d": "datetime"}
    assert dimension_types({"d": {"column": "d", "time": True}}) == {"d": "categorical"}


async def test_a_served_metric_node_resolves_off_the_event_loop_and_the_assistant_waits_for_it(dashboard, monkeypatch):
    import threading

    from lumen.agent import _graph
    from lumen.flowdash import nodes as flowdash_nodes

    threads = []
    metric_pipeline_ = flowdash_nodes.metric_pipeline

    def recording(*args, **kwargs):
        threads.append(threading.get_ident())
        return metric_pipeline_(*args, **kwargs)

    monkeypatch.setattr(flowdash_nodes, "metric_pipeline", recording)
    monkeypatch.setattr(flowdash_nodes, "_in_served_session", lambda: True)
    ops = dashboard
    ops.add_node(METRIC_ID, {"metric": "capacity", "measures": ["turbines"], "dimensions": ["state"]}, name="by_state")
    node = instance(ops, "by_state")
    assert node._object is None and node._resolving is not None
    await _graph.settled(ops, "by_state")
    assert node._resolving.done() and node._error is None
    assert set(read_output(ops, "by_state", "data")["state"]) == {"IA", "TX"}
    assert threads and threading.get_ident() not in threads

    ops.set_config("by_state", {"dimensions": []})
    ops.set_config("by_state", {"dimensions": ["year"]})
    await _graph.settled(ops, "by_state")
    assert list(read_output(ops, "by_state", "data").columns) == ["year", "turbines"]


def test_a_metric_node_outside_a_served_session_resolves_at_once(dashboard):
    dashboard.add_node(METRIC_ID, {"metric": "capacity", "measures": ["turbines"]}, name="total")
    node = instance(dashboard, "total")
    assert node._resolving is None and node._object is not None


async def test_a_superseded_metric_run_leaves_the_source_of_the_run_applied(dashboard, monkeypatch):
    import asyncio
    import sys
    import threading

    from lumen.agent import _graph
    from lumen.flowdash import nodes as flowdash_nodes

    monkeypatch.setattr(flowdash_nodes, "_in_served_session", lambda: True)
    ops = dashboard
    ops.add_node(METRIC_ID, {"metric": "capacity", "measures": ["turbines"]}, name="total")
    node = instance(ops, "total")
    await _graph.settled(ops, "total")
    source = node.source
    assert source is not None

    # The first run waits until the second run has been applied, then reads a stand-in source.
    stale, entered, release = object(), threading.Event(), threading.Event()
    lookup, metric_pipeline_ = flowdash_nodes.lookup_source, flowdash_nodes.metric_pipeline

    def stalled_lookup(*args):
        # Access and config checks look the source up too; only the node's own lookup stalls.
        if entered.is_set() or sys._getframe(1).f_code.co_name != "_resolve":
            return lookup(*args)
        entered.set()
        release.wait(5)
        return stale

    def stand_in(metric, read, *args, **kwargs):
        return metric_pipeline_(metric, source if read is stale else read, *args, **kwargs)

    monkeypatch.setattr(flowdash_nodes, "lookup_source", stalled_lookup)
    monkeypatch.setattr(flowdash_nodes, "metric_pipeline", stand_in)
    ops.set_config("total", {"dimensions": ["state"]})
    superseded = node._resolving
    assert await asyncio.to_thread(entered.wait, 5)
    ops.set_config("total", {"dimensions": ["year"]})
    await _graph.settled(ops, "total")
    assert node.source is source
    release.set()
    await asyncio.wait_for(asyncio.wrap_future(superseded), 5)
    assert node.source is source
    assert list(read_output(ops, "total", "data").columns) == ["year", "turbines"]


async def test_settling_a_node_does_not_wait_for_an_unrelated_node_still_resolving(dashboard):
    import asyncio

    from concurrent.futures import Future

    from lumen.agent import _graph

    dashboard.add_node(METRIC_ID, {"metric": "capacity", "measures": ["turbines"]}, name="total")
    dashboard.add_node(METRIC_ID, {"metric": "capacity", "measures": ["capacity_mw"]}, name="other")
    instance(dashboard, "other")._resolving = Future()
    await asyncio.wait_for(_graph.settled(dashboard, "total"), 2)


async def test_a_metric_run_that_raises_on_its_worker_is_still_settled(dashboard, monkeypatch):
    import asyncio

    from lumen.flowdash import nodes as flowdash_nodes

    monkeypatch.setattr(flowdash_nodes, "_in_served_session", lambda: True)
    monkeypatch.setattr(flowdash_nodes, "in_session", lambda work: lambda: 1 / 0)
    dashboard.add_node(METRIC_ID, {"metric": "capacity", "measures": ["turbines"]}, name="total")
    node = instance(dashboard, "total")
    await asyncio.wait_for(asyncio.wrap_future(node._resolving), 5)
    assert node._object is None and "division by zero" in node._error


def _top_rows(source, node):
    """A pipeline whose own limit keeps its top 2 rows of ``name`` and ``cap``, from a SQL node or a SQL metric."""
    if node == "sql":
        sql = "SELECT p_name AS name, t_cap AS cap FROM turbines ORDER BY t_cap DESC"
        return compile_sql(source, sql, "top", limit=2), ("name", "cap")
    metric = metrics_for(source)["top_projects"]
    return metric_pipeline(metric, source, Query(limit=2, parameters={"n": 50})), ("p_name", "capacity_kw")


@pytest.mark.parametrize("queryable", [False, True], ids=["pipeline", "queryable"])
@pytest.mark.parametrize("steps", [
    lambda name, cap: [{"op": "sort", "column": cap, "ascending": True}, {"op": "head", "n": 1}],
    lambda name, cap: [{"op": "group", "by": name, "column": cap, "how": "sum"}],
], ids=["sort-head", "group"])
@pytest.mark.parametrize("node", ["sql", "metric"])
def test_edge_steps_read_the_rows_a_node_limits_itself_to(duck, node, steps, queryable):
    from panel_flowdash.transforms import apply_transform, parse_transform

    pipeline, columns = _top_rows(duck, node)
    transform = parse_transform(steps(*columns))
    rows = fetch(pipeline)
    assert len(rows) == 2
    expected = apply_transform(transform, rows).reset_index(drop=True)
    out = apply_transform(transform, pipeline_queryable(pipeline) if queryable else pipeline)
    if not isinstance(out, type(expected)):
        out = out.to_frame().to_pandas()
    assert out.reset_index(drop=True).to_dict("list") == expected.to_dict("list")


def test_metric_schema_cache_reuses_limit0_and_invalidates(duck, monkeypatch):
    from lumen.flowdash import nodes as flowdash_nodes

    metric = metrics_for(duck)["capacity"]
    calls = []
    real_execute = flowdash_nodes.execute

    def counting_execute(source, sql, timeout=flowdash_nodes.QUERY_TIMEOUT):
        calls.append(sql)
        return real_execute(source, sql, timeout)

    monkeypatch.setattr(flowdash_nodes, "execute", counting_execute)

    p1 = metric_pipeline(metric, duck, Query(measures=["turbines"], dimensions=["state"]))
    p2 = metric_pipeline(metric, duck, Query(measures=["turbines"], dimensions=["state"]))
    assert len(calls) == 1
    assert p1.schema == p2.schema

    # Mutating one pipeline's schema must not corrupt the cached entry.
    p1.schema["turbines"]["extra"] = True
    p3 = metric_pipeline(metric, duck, Query(measures=["turbines"], dimensions=["state"]))
    assert len(calls) == 1
    assert "extra" not in p3.schema["turbines"]

    # clear_cache invalidates the cached metric schema.
    duck.clear_cache()
    metric_pipeline(metric, duck, Query(measures=["turbines"], dimensions=["state"]))
    assert len(calls) == 2

    # _forget_source_caches also invalidates it.
    flowdash_nodes._forget_source_caches(duck)
    metric_pipeline(metric, duck, Query(measures=["turbines"], dimensions=["state"]))
    assert len(calls) == 3

    # Sources with cache_data=False never reuse cached metric schemas.
    duck.cache_data = False
    metric_pipeline(metric, duck, Query(measures=["turbines"], dimensions=["state"]))
    metric_pipeline(metric, duck, Query(measures=["turbines"], dimensions=["state"]))
    assert len(calls) == 5


@pytest.mark.parametrize("dialect, offset", [
    ("tsql", True), ("mssql", True), ("fabric", True), ("duckdb", False), ("postgres", False), ("any", False),
])
def test_derived_table_adds_offset_on_every_sql_server_dialect(dialect, offset):
    from lumen.flowdash.nodes import _derived_table

    sql = "SELECT a FROM t ORDER BY a"
    out = _derived_table(sql, dialect)
    assert ("OFFSET" in out.upper()) is offset
    if not offset:
        assert out == sql
