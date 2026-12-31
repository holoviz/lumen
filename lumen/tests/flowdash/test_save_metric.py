import re

import pytest

pytest.importorskip("duckdb")

import yaml

from panel_flowdash import FlowDash
from panel_flowdash.agent import DashboardOps, dashboard_to_yaml
from panel_flowdash.node_actions import NodeActionContext

from lumen.flowdash import (
    AGGREGATE_ID, COMPONENTS, DATA_ID, FILTER_ID, METRIC_ID, METRICS_KEY,
    SQL_ID, TABLE_ID, bind_source,
)
from lumen.flowdash.metrics import MetricSet, ProjectMetrics
from lumen.flowdash.project import ProjectError, load_project
from lumen.flowdash.save_metric import (
    ACTION_KEY, SaveMetricDialog, agree, derive_draft, describe_aggregate,
    describe_query, point_at_metric, preview_metric, save_metric,
    structured_form,
)
from lumen.sources.duckdb import DuckDBSource
from lumen.tests.flowdash._examples import (
    CAPACITY, INFLATED, ad_hoc_kpi, turbines_sql,
)
from lumen.tests.flowdash.util import read_output

CAPACITY_SQL = (
    "SELECT SUM(p_cap) AS capacity FROM (SELECT p_name, MAX(p_cap) AS p_cap FROM turbines GROUP BY p_name) AS p"
)


@pytest.fixture
def duck():
    source = DuckDBSource(uri=":memory:", tables={"turbines": turbines_sql()})
    yield source
    source.close()


@pytest.fixture
def admin():
    return {"value": True}


@pytest.fixture
def project_file(tmp_path):
    path = tmp_path / "flowdash.yaml"
    path.write_text("# The app's project file.\nmetrics: {}\n")
    return path


@pytest.fixture
def ops(duck, project_file, admin):
    editor = FlowDash(components=COMPONENTS, notifications=False, authorize_admin=lambda fresh=False: admin["value"])
    ref = bind_source(editor, duck)
    project = load_project(project_file, editor.context)
    editor.context[METRICS_KEY] = ProjectMetrics(project)
    editor.project = project
    editor.new_dashboard("Wind")
    ops = DashboardOps(editor)
    ops.ref = ref
    yield ops
    editor.dispose()


def ctx_of(ops, name=None):
    """The node action context of node ``name``, or of a source node placed for actions on no node in particular."""
    if name is None:
        name = "any_source"
        if name not in [n["name"] for n in ops.nodes()]:
            ops.add_node("Lumen/source", {"ref": ops.ref}, name=name)
    return NodeActionContext(ops.editor, ops.instance_id(name))


def output(ops, name, port):
    return read_output(ops, name, port)


# Labels

def test_an_ad_hoc_query_says_how_it_computes_its_number():
    assert describe_query("SELECT SUM(p_cap) AS total FROM turbines") == (
        "Sum of p_cap over all rows of turbines, computed by its own SQL query; no metric was used.")
    assert describe_query("SELECT t_state, AVG(t_cap) FROM turbines GROUP BY t_state").startswith(
        "Average of t_cap by t_state of turbines")
    assert "of the rows it filters" in describe_query("SELECT COUNT(*) FROM turbines WHERE t_cap > 1")
    assert describe_query("SELECT * FROM turbines").startswith("Rows of turbines")
    assert describe_query("not sql at all (").startswith("Computed by its own SQL query")
    assert describe_aggregate("sum", ["p_cap"], []) == "Sum of p_cap over all rows of its input; no metric was used."
    assert describe_aggregate("count", [], ["t_state"]).startswith("Count of rows by t_state")


def test_views_read_ad_hoc_or_metric_labels_from_the_nodes_they_read(ops):
    kpi = ad_hoc_kpi(ops)
    provenance, by = ops.editor.node_provenance(kpi)
    assert provenance.label == "Custom query" and provenance.kind == "ad hoc"
    assert provenance.detail.startswith("Sum of p_cap over all rows")
    assert by == ops.instance_id("total_capacity_agg")
    ops.add_node(SQL_ID, {"sql": "SELECT SUM(t_cap) AS turbines_mw FROM turbines"}, name="sql_total")
    ops.add_node("Lumen/source", {"ref": ops.ref}, name="src")
    ops.connect("src.source", "sql_total.source")
    provenance, _ = ops.editor.node_provenance(ops.instance_id("sql_total"))
    assert provenance.detail.startswith("Sum of t_cap over all rows of turbines")


# Deriving a definition

def test_a_plain_aggregate_query_maps_to_measures_and_dimensions():
    shape, why = structured_form("SELECT t_state AS state, SUM(t_cap) AS mw, COUNT(*) AS n FROM turbines GROUP BY t_state")
    assert why is None
    assert shape == {"table": "turbines", "measures": {"mw": "SUM(t_cap)", "n": "COUNT(*)"},
                     "dimensions": {"state": {"column": "t_state"}}}


@pytest.mark.parametrize(("sql", "why"), [
    ("SELECT SUM(t_cap) AS mw FROM turbines WHERE t_state = 'TX'", "filters rows with WHERE"),
    ("SELECT SUM(t_cap) FROM turbines", "has no plain name"),
    ("SELECT SUM(p_cap) AS c FROM (SELECT DISTINCT p_name, p_cap FROM turbines) AS p", "reads a subquery"),
    ("SELECT t_state, SUM(t_cap) AS mw FROM turbines GROUP BY t_state ORDER BY mw", "sorts its rows"),
    ("SELECT a.t_state, SUM(a.t_cap) AS mw FROM turbines a JOIN turbines b ON a.p_name = b.p_name GROUP BY a.t_state",
     "joins tables"),
    ("SELECT p_name, t_cap FROM turbines", "neither a grouped column nor an aggregate"),
])
def test_other_queries_do_not_map_and_say_why(sql, why):
    shape, reason = structured_form(sql)
    assert shape is None and why in reason


DIALECTS = ["duckdb", "postgres", "mysql", "bigquery", "snowflake"]


@pytest.mark.parametrize("dialect", DIALECTS)
@pytest.mark.parametrize(("sql", "why"), [
    ("SELECT t_state, SUM(t_cap) AS mw FROM turbines GROUP BY t_state LIMIT 5 OFFSET 2", "limits its rows"),
    ("SELECT t_state, SUM(t_cap) AS mw FROM turbines GROUP BY ROLLUP (t_state)", "groups by"),
    ("SELECT t_state, SUM(t_cap) AS mw FROM turbines GROUP BY CUBE (t_state)", "groups by"),
    ("SELECT t_state, SUM(t_cap) AS mw FROM turbines GROUP BY GROUPING SETS ((t_state), ())", "groups by"),
])
def test_queries_that_page_or_roll_up_do_not_map(dialect, sql, why):
    shape, reason = structured_form(sql, dialect)
    assert shape is None and why in reason


@pytest.mark.parametrize("sql", [
    "SELECT t_state, SUM(t_cap) AS mw FROM turbines GROUP BY t_state OFFSET 2",
    "SELECT t_state, SUM(t_cap) AS mw FROM turbines GROUP BY t_state "
    "QUALIFY ROW_NUMBER() OVER (ORDER BY SUM(t_cap)) = 1",
])
def test_queries_that_skip_or_qualify_rows_do_not_map(sql):
    shape, reason = structured_form(sql, "snowflake")
    assert shape is None and reason


@pytest.mark.parametrize("dialect", DIALECTS)
def test_a_structured_form_keeps_the_schema_of_its_table(dialect):
    shape, why = structured_form("SELECT t_state, SUM(t_cap) AS mw FROM analytics.turbines GROUP BY t_state", dialect)
    # Snowflake reads an unquoted name in upper case.
    assert why is None and shape["table"] == ("ANALYTICS.TURBINES" if dialect == "snowflake" else "analytics.turbines")


@pytest.mark.parametrize("tables", [["Sales", "sales"], ["sales", "Sales"]])
@pytest.mark.parametrize(("sql", "table", "read"), [
    ('SELECT SUM(id) AS total FROM "Sales"', "Sales", 'SELECT * FROM "Sales"'),
    ("SELECT SUM(id) AS total FROM Sales", "sales", 'SELECT * FROM "sales"'),
    ("SELECT SUM(id) AS total FROM sales", "sales", 'SELECT * FROM "sales"'),
])
def test_a_structured_form_reads_the_listed_table_of_the_same_case(tables, sql, table, read):
    from lumen.flowdash.metrics import table_sql

    shape, why = structured_form(sql, "postgres", tables)
    assert why is None and shape["table"] == table
    assert table_sql(shape["table"], "postgres") == read


@pytest.mark.parametrize(("sql", "tables", "table"), [
    ("SELECT SUM(id) AS total FROM analytics.orders", ["ANALYTICS.ORDERS"], "ANALYTICS.ORDERS"),
    ('SELECT SUM(id) AS total FROM "analytics"."orders"', ["ANALYTICS.ORDERS", "analytics.orders"], "analytics.orders"),
    ("SELECT SUM(id) AS total FROM ANALYTICS..ORDERS", ["ANALYTICS.ORDERS"], None),
    ("SELECT SUM(id) AS total FROM ANALYTICS..ORDERS", None, None),
    ("SELECT SUM(id) AS total FROM ANALYTICS.PUBLIC.ORDERS", None, "ANALYTICS.PUBLIC.ORDERS"),
    ("SELECT SUM(id) AS total FROM ANALYTICS.PUBLIC.ORDERS", ["PUBLIC.ORDERS"], None),
])
def test_a_structured_form_keeps_each_qualifier_in_its_place(sql, tables, table):
    """
    A catalog never becomes a schema; a name that cannot be kept, or that
    the source does not list slot for slot, leaves the query a SQL metric.
    """
    shape, why = structured_form(sql, "snowflake", tables)
    if table is None:
        assert shape is None and "same table" in why
    else:
        assert why is None and shape["table"] == table


@pytest.mark.parametrize("sql", [
    "SELECT SUM(id) AS total FROM main.sales", "SELECT SUM(id) AS total FROM memory.main.sales",
])
def test_a_structured_form_of_a_qualified_name_the_source_does_not_list_does_not_map(sql):
    """A temporary ``sales`` may shadow ``main.sales`` for the bare name, so the listed ``sales`` never stands in."""
    shape, why = structured_form(sql, "duckdb", ["sales"])
    assert shape is None and "lists no table" in why


def test_a_structured_form_keeps_a_snowflake_catalog_without_a_schema_as_sql():
    shape, why = structured_form("SELECT SUM(id) AS total FROM MEMORY..ORDERS", "snowflake", ["ORDERS"])
    assert shape is None and "same table" in why


@pytest.mark.parametrize("sql, table", [
    ("SELECT SUM(id) AS total FROM Sales", "Sales"), ("SELECT SUM(id) AS total FROM sales", "sales"),
    ("SELECT SUM(id) AS total FROM ds.Sales", None),
])
def test_a_structured_form_keeps_the_case_of_a_bigquery_table(sql, table):
    shape, why = structured_form(sql, "bigquery", ["Sales", "sales"])
    if table is None:
        assert shape is None and "lists no table" in why
    else:
        assert why is None and shape["table"] == table


def test_a_structured_form_with_two_matching_listed_tables_does_not_map():
    shape, why = structured_form("SELECT SUM(id) AS total FROM sales", "duckdb", ["Sales", "sales"])
    assert shape is None and "same table" in why


def test_a_structured_form_reads_the_physical_table_its_query_reads():
    """``"west.sales"``, one name, and ``west.sales``, table ``sales`` of schema ``west``, stay apart."""
    from lumen.flowdash.metrics import table_sql

    duck = DuckDBSource(uri=":memory:")
    duck._connection.execute("CREATE SCHEMA west")
    duck._connection.execute("CREATE TABLE west.sales AS SELECT 11 AS id, 'a' AS kind")
    duck._connection.execute('CREATE TABLE "west.sales" AS SELECT 22 AS id, \'a\' AS kind')
    for sql, expected in [("SELECT kind, SUM(id) AS ids FROM west.sales GROUP BY kind", 11),
                          ('SELECT kind, SUM(id) AS ids FROM "west.sales" GROUP BY kind', 22)]:
        assert duck._connection.execute(sql).fetchall() == [("a", expected)]
        shape, why = structured_form(sql, "duckdb", ["west.sales"])
        if shape is None:
            assert "dot" in why
            continue
        assert duck._connection.execute(f"SELECT SUM(id) FROM ({table_sql(shape['table'], 'duckdb')})").fetchall() == [
            (expected,)]


@pytest.mark.parametrize("sql", [
    "SELECT payload.sales.id AS bucket, COUNT(*) AS n FROM sales GROUP BY payload.sales.id",
    "SELECT payload.id AS bucket, COUNT(*) AS n FROM sales GROUP BY payload.id",
    "SELECT payload.id AS bucket, COUNT(*) AS n FROM sales GROUP BY id",
    "SELECT main.sales.id AS bucket, COUNT(*) AS n FROM main.sales GROUP BY main.sales.id",
])
def test_a_query_grouping_by_a_path_into_a_column_does_not_map(sql):
    shape, why = structured_form(sql, "duckdb", ["sales"])
    assert shape is None and why


@pytest.mark.parametrize("sql", [
    "SELECT s.kind, COUNT(*) AS n FROM sales AS s GROUP BY s.kind",
    "SELECT sales.kind, COUNT(*) AS n FROM sales GROUP BY kind",
])
def test_a_query_grouping_by_a_column_of_its_table_maps(sql):
    shape, why = structured_form(sql, "duckdb", ["sales"])
    assert why is None and shape["dimensions"] == {"kind": "kind"}


class TestSalesDrafts:
    """Drafts over ``sales`` (ids 11 and 22), each row with ``payload.sales.id`` 42."""

    @pytest.fixture
    def duck(self):
        source = DuckDBSource(uri=":memory:", tables={"sales": "SELECT * FROM sales"})
        source._connection.execute(
            "CREATE TABLE sales AS SELECT id, {'sales': {'id': 42}} AS payload FROM (VALUES (11), (22)) t(id)"
        )
        return source

    def draft(self, ops, sql):
        ops.add_node("Lumen/source", {"ref": ops.ref}, name="src")
        ops.add_node(SQL_ID, {"sql": sql}, name="query")
        ops.connect("src.source", "query.source")
        return derive_draft(ctx_of(ops, ops.instance_id("query")))

    def preview_rows(self, ops, draft):
        preview = preview_metric(draft.name, draft.definition, ops.editor.context)
        assert preview.ok, preview.problems
        return sorted(tuple(row) for row in preview.data.itertuples(index=False, name=None))

    def test_a_grouped_path_is_kept_as_sql_and_previews_the_original_rows(self, ops):
        sql = "SELECT payload.sales.id AS bucket, COUNT(*) AS n FROM sales GROUP BY payload.sales.id"
        draft = self.draft(ops, sql)
        assert not draft.structured and draft.definition["sql"] == sql
        assert self.preview_rows(ops, draft) == [(42, 2)]

    @pytest.mark.parametrize("shadowed", [False, True])
    def test_an_unlisted_qualified_table_is_kept_as_sql(self, ops, duck, shadowed):
        if shadowed:
            duck._connection.execute("CREATE TEMPORARY TABLE sales AS SELECT 5 AS id")
        sql = "SELECT SUM(id) AS total FROM main.sales"
        draft = self.draft(ops, sql)
        assert not draft.structured and draft.definition["sql"] == sql
        assert "lists no table" in draft.notes[0]
        assert self.preview_rows(ops, draft) == [(33,)]


def test_a_query_renaming_its_table_columns_does_not_map():
    shape, why = structured_form("SELECT SUM(amount) AS total FROM orders AS o(amount, region, id)", "duckdb")
    assert shape is None and "renames the columns" in why


@pytest.mark.parametrize("dialect, sql", [
    *((dialect, "SELECT t_state, t_cap FROM turbines") for dialect in DIALECTS),
    ("mysql", "SELECT `t_state`, `t_cap` FROM `turbines`"), ("bigquery", "SELECT `t_state`, `t_cap` FROM `turbines`"),
])
def test_an_aggregate_over_a_sql_node_is_saved_in_the_source_dialect(ops, duck, monkeypatch, dialect, sql):
    import sqlglot

    from lumen.flowdash import save_metric as save_metric_module

    ops.add_node("Lumen/source", {"ref": ops.ref}, name="src")
    ops.add_node(SQL_ID, {"sql": "SELECT t_state, t_cap FROM turbines"}, name="picked")
    ops.connect("src.source", "picked.source")
    ops.add_node(AGGREGATE_ID, {"columns": ["t_cap"], "method": "sum", "by": ["t_state"]}, name="per_state")
    ops.connect("picked.pipeline", "per_state.pipeline")
    # The canvas runs its queries on DuckDB; the draft is derived as for a source of ``dialect``.
    monkeypatch.setattr(duck, "dialect", dialect)
    statement = save_metric_module._statement
    monkeypatch.setattr(save_metric_module, "_statement", lambda ctx, name: (statement(ctx, name)[0], sql))
    draft = derive_draft(ctx_of(ops, ops.instance_id("per_state")))
    assert not draft.structured
    parsed = sqlglot.parse_one(draft.definition["sql"], read=dialect)
    assert isinstance(parsed.find(sqlglot.exp.Sum).this, sqlglot.exp.Column)
    assert [type(e) for e in parsed.find(sqlglot.exp.Group).expressions] == [sqlglot.exp.Column]


def test_a_kpi_over_an_aggregate_derives_a_structured_metric(ops):
    draft = derive_draft(ctx_of(ops, ad_hoc_kpi(ops)))
    assert draft.name == "total_capacity"
    assert draft.structured and draft.notes == []
    assert draft.definition == {"source": ops.ref, "table": "turbines", "measures": {"p_cap": 'SUM("p_cap")'}}
    assert draft.measure == "p_cap"
    assert draft.node == ops.instance_id("total_capacity_agg")
    assert draft.current == INFLATED


@pytest.mark.parametrize("dialect, measure", [
    ("duckdb", 'SUM("p_cap")'), ("postgres", 'SUM("p_cap")'), ("mysql", "SUM(`p_cap`)"),
    ("bigquery", "SUM(`p_cap`)"), ("snowflake", 'SUM("p_cap")'),
])
def test_a_derived_measure_is_written_in_the_source_dialect(ops, duck, monkeypatch, dialect, measure):
    kpi = ad_hoc_kpi(ops)
    output(ops, "total_capacity_value", "data")
    monkeypatch.setattr(duck, "dialect", dialect)
    draft = derive_draft(ctx_of(ops, kpi))
    assert draft.definition["measures"] == {"p_cap": measure}

def test_a_sql_node_with_a_filter_derives_a_sql_metric_and_says_what_to_adjust(ops):
    ops.add_node("Lumen/source", {"ref": ops.ref}, name="src")
    ops.add_node(SQL_ID, {"sql": "SELECT SUM(t_cap) AS mw FROM turbines WHERE t_state = 'TX'"}, name="texas")
    ops.connect("src.source", "texas.source")
    draft = derive_draft(ctx_of(ops, ops.instance_id("texas")))
    assert not draft.structured
    assert draft.definition == {"source": ops.ref, "sql": "SELECT SUM(t_cap) AS mw FROM turbines WHERE t_state = 'TX'"}
    assert "filters rows with WHERE" in draft.notes[0]
    assert draft.current == 2.0


def test_nothing_is_derived_from_a_node_without_a_query(ops):
    ops.add_node(TABLE_ID, {"ref": ops.ref, "table": "turbines"}, name="turbines")
    with pytest.raises(ValueError, match="do not come from a Lumen SQL or aggregate node"):
        derive_draft(ctx_of(ops, ops.instance_id("turbines")))


# Previewing

@pytest.mark.parametrize("current, metric", [(True, 1), (1, True), (False, 0.0), ("1", 1), (1, None)])
def test_only_two_numbers_are_compared(current, metric):
    assert agree(current, metric) is None


def test_the_preview_of_the_derived_metric_agrees_with_the_node(ops):
    draft = derive_draft(ctx_of(ops, ad_hoc_kpi(ops)))
    preview = preview_metric(draft.name, draft.definition, ops.editor.context, draft.measure)
    assert preview.ok and preview.value == INFLATED and agree(draft.current, preview.value)
    assert 'SUM("p_cap")' in preview.sql and "turbines" in preview.sql


@pytest.mark.parametrize("definition", [
    {"sql": CAPACITY_SQL},
    {"table": "turbines", "measures": {"mw": "SUM(p_cap)"}, "dimensions": {"state": "t_state"}},
], ids=["sql", "structured"])
def test_the_preview_runs_one_query(ops, duck, monkeypatch, definition):
    duck.get_schema("turbines")
    statements = []
    run = duck.execute_with_timeout

    async def counted(sql, *args, **kwargs):
        statements.append(sql)
        return await run(sql, *args, **kwargs)

    monkeypatch.setattr(duck, "execute_with_timeout", counted)
    monkeypatch.setattr(duck, "execute", lambda sql, *args, **kwargs: pytest.fail(f"ran {sql}"))
    preview = preview_metric("capacity", {"source": ops.ref, **definition}, ops.editor.context, None, ["state"])
    assert preview.ok, preview.problems
    assert len(statements) == 1 and "LIMIT" not in preview.sql


def test_the_preview_of_a_corrected_metric_shows_the_right_number(ops):
    preview = preview_metric("capacity", {"source": ops.ref, "sql": CAPACITY_SQL}, ops.editor.context, "p_cap")
    assert preview.ok and preview.column == "capacity" and preview.value == CAPACITY
    assert agree(INFLATED, preview.value) is False


def test_the_preview_reports_problems_without_raising(ops):
    preview = preview_metric("capacity", {"source": ops.ref, "table": "turbines", "measures": {"c": "SUM(nope)"}},
                             ops.editor.context)
    assert not preview.ok and "Unknown column 'nope'" in preview.problems[0]
    preview = preview_metric("drop; table", {"source": ops.ref, "sql": "SELECT 1"}, ops.editor.context)
    assert not preview.ok and "letters, digits and underscores" in preview.problems[0]
    preview = preview_metric("capacity", {"source": ops.ref, "sql": "DROP TABLE turbines"}, ops.editor.context)
    assert not preview.ok


def test_previews_hide_the_credentials_of_a_connection(ops, monkeypatch):
    from lumen.flowdash import nodes

    def fail(*args, **kwargs):
        raise RuntimeError("could not connect to postgresql://admin:hunter2@db/prod?token=abc123")

    monkeypatch.setattr(nodes, "execute", fail)
    preview = preview_metric("capacity", {"source": ops.ref, "sql": CAPACITY_SQL}, ops.editor.context)
    assert not preview.ok
    assert "hunter2" not in preview.problems[0] and "abc123" not in preview.problems[0]
    assert "postgresql://admin:***@db/prod" in preview.problems[0]


# Saving

def test_saving_writes_the_metric_and_every_metric_node_sees_it(ops, project_file):
    shared = ops.editor.context[METRICS_KEY]
    save_metric(ctx_of(ops), "capacity", {"description": "Capacity, one p_cap per project.", "source": ops.ref,
                                         "sql": CAPACITY_SQL})
    written = yaml.safe_load(project_file.read_text())
    assert written["metrics"]["capacity"]["sql"] == CAPACITY_SQL
    assert "capacity" in shared and shared["capacity"].description == "Capacity, one p_cap per project."
    ops.add_node(METRIC_ID, {"metric": "capacity"}, name="cap")
    assert output(ops, "cap", "data")["capacity"].tolist() == [CAPACITY]


def test_saving_refuses_non_admins_and_leaves_the_file_alone(ops, project_file, admin):
    before = project_file.read_text()
    admin["value"] = False
    with pytest.raises(PermissionError, match="Only an admin"):
        save_metric(ctx_of(ops), "capacity", {"source": ops.ref, "sql": CAPACITY_SQL})
    assert project_file.read_text() == before


def test_saving_fails_closed_on_a_bad_definition_or_a_taken_name(ops, project_file):
    before = project_file.read_text()
    with pytest.raises(ProjectError, match="Unknown column"):
        save_metric(ctx_of(ops), "capacity", {"source": ops.ref, "table": "turbines", "measures": {"c": "SUM(x)"}})
    with pytest.raises(ProjectError, match="letters, digits and underscores"):
        save_metric(ctx_of(ops), "<script>", {"source": ops.ref, "sql": CAPACITY_SQL})
    assert project_file.read_text() == before
    save_metric(ctx_of(ops), "capacity", {"source": ops.ref, "sql": CAPACITY_SQL})
    with pytest.raises(ValueError, match="named 'capacity' exists already"):
        save_metric(ctx_of(ops), "capacity", {"source": ops.ref, "sql": "SELECT COUNT(*) AS n FROM turbines"})


def test_the_preview_checks_the_metric_as_the_project_file_would(ops):
    preview = preview_metric("capacity", {"source": "elsewhere", "sql": CAPACITY_SQL}, ops.editor.context)
    assert not preview.ok and "serves no source 'elsewhere'" in preview.problems[0]
    preview = preview_metric("capacity", {"source": ops.ref, "table": "turbines", "measures": {"c": "SUM(p_cap)"},
                                          "colour": "red"}, ops.editor.context)
    assert not preview.ok and "Unknown key 'colour'" in preview.problems[0]


# The action

def test_only_admins_are_offered_the_action_and_only_on_nodes_with_a_query(ops, admin):
    editor = ops.editor
    kpi = ad_hoc_kpi(ops)
    assert ACTION_KEY in [a.key for a in editor.node_actions(kpi)]
    assert ACTION_KEY in [a.key for a in editor.node_actions(ops.instance_id("total_capacity_agg"))]
    assert ACTION_KEY not in [a.key for a in editor.node_actions(ops.instance_id("turbines"))]
    admin["value"] = False
    assert ACTION_KEY not in [a.key for a in editor.node_actions(kpi)]
    with pytest.raises(PermissionError):
        editor.run_node_action(kpi, ACTION_KEY)


def test_the_action_is_not_offered_without_a_project_file(ops):
    kpi = ad_hoc_kpi(ops)
    ops.editor.project = None
    ops.editor.context[METRICS_KEY] = MetricSet()
    assert ACTION_KEY not in [a.key for a in ops.editor.node_actions(kpi)]


# Pointing the node at the metric

def test_pointing_a_kpi_at_the_metric_keeps_its_slot_and_undo_restores_it(ops):
    editor = ops.editor
    kpi = ad_hoc_kpi(ops)
    draft = derive_draft(ctx_of(ops, kpi))
    save_metric(editor, "capacity", {"source": ops.ref, "sql": CAPACITY_SQL})
    assert editor.save()
    before = yaml.safe_load(dashboard_to_yaml(editor))
    name = point_at_metric(ctx_of(ops, draft.target), draft, "capacity", "capacity")
    assert name == "capacity_metric"
    assert output(ops, "total_capacity", "value") == CAPACITY
    names = {n["name"] for n in ops.nodes()}
    assert {"total_capacity_agg", "total_capacity_value"}.isdisjoint(names)
    assert {"turbines", "total_capacity", "capacity_metric"} <= names
    assert [ops.instance_id(n) for n in ops.area_nodes("top")] == [kpi]
    provenance, _ = editor.node_provenance(kpi)
    assert provenance.label == "Metric: capacity"

    assert editor.undo()
    names = {n["name"] for n in ops.nodes()}
    assert {"total_capacity_agg", "total_capacity_value"} <= names and "capacity_metric" not in names
    assert output(ops, "total_capacity", "value") == INFLATED
    assert editor.node_provenance(kpi)[0].label == "Custom query"
    after = yaml.safe_load(dashboard_to_yaml(editor))
    assert after["nodes"] == before["nodes"] and after.get("edges") == before.get("edges")


def test_pointing_a_sql_node_at_the_metric_gives_the_metric_node_its_tile(ops):
    editor = ops.editor
    ops.add_node("Lumen/source", {"ref": ops.ref}, name="src")
    ops.add_node(SQL_ID, {"sql": "SELECT t_state, SUM(t_cap) AS mw FROM turbines GROUP BY t_state"}, name="by_state")
    ops.connect("src.source", "by_state.source")
    ops.add_node("Views/VegaLite", {"spec": {"mark": "bar", "encoding": {
        "x": {"field": "t_state", "type": "nominal"}, "y": {"field": "mw", "type": "quantitative"}}}}, name="chart")
    ops.connect("by_state.pipeline", "chart.data")
    ops.place_tile("by_state", visible=True, index=0, width=50)
    draft = derive_draft(ctx_of(ops, ops.instance_id("by_state")))
    assert draft.structured and draft.dimensions == ["t_state"]
    save_metric(editor, "state_mw", draft.definition)
    assert editor.save()
    slot_before = ops.area_nodes("grid").index("by_state")
    name = point_at_metric(ctx_of(ops, draft.target), draft, "state_mw", draft.measure)
    assert ops.area_nodes("grid").index(name) == slot_before
    assert ops.tile(name).width == 50
    assert "by_state" not in {n["name"] for n in ops.nodes()}
    assert sorted(output(ops, name, "data")["mw"].tolist()) == [1.0, 2.0, 3.0]
    assert editor.node_provenance(ops.instance_id("chart"))[0].label == "Metric: state_mw"
    assert editor.undo()
    assert "by_state" in {n["name"] for n in ops.nodes()} and name not in {n["name"] for n in ops.nodes()}


def test_a_node_reading_the_sql_node_as_a_source_is_not_rewired(ops):
    ops.add_node("Lumen/source", {"ref": ops.ref}, name="src")
    ops.add_node(SQL_ID, {"sql": "SELECT p_name, MAX(p_cap) AS p_cap FROM turbines GROUP BY p_name"}, name="projects")
    ops.connect("src.source", "projects.source")
    ops.add_node(SQL_ID, {"sql": "SELECT SUM(p_cap) AS capacity FROM projects"}, name="later")
    ops.connect("projects.result", "later.source")
    draft = derive_draft(ctx_of(ops, ops.instance_id("projects")))
    save_metric(ctx_of(ops), "projects_cap", draft.definition)
    with pytest.raises(ValueError, match="reads the SQL node as a source"):
        point_at_metric(ctx_of(ops, draft.target), draft, "projects_cap")
    assert "projects" in {n["name"] for n in ops.nodes()}


# The dialog

def test_the_dialog_previews_saves_and_points_the_node(ops, project_file):
    kpi = ad_hoc_kpi(ops)
    dialog = SaveMetricDialog(ctx_of(ops, kpi), derive_draft(ctx_of(ops, kpi)))
    assert dialog.preview.value == INFLATED and dialog._verdict.object == "They agree."
    assert not dialog._save.disabled
    dialog.metric_name = "capacity"
    dialog.description = "Capacity <b>once</b> per project."
    dialog.definition = yaml.safe_dump({"source": ops.ref, "sql": CAPACITY_SQL})
    assert dialog._save.disabled
    preview = dialog.run_preview()
    assert preview.value == CAPACITY and dialog._verdict.object.startswith("They differ")
    assert dialog.save()
    assert yaml.safe_load(project_file.read_text())["metrics"]["capacity"]["description"] == (
        "Capacity <b>once</b> per project.")
    assert dialog._point.visible
    assert dialog.point() == "capacity_metric"
    assert output(ops, "total_capacity", "value") == CAPACITY


def test_enter_twice_during_one_save_writes_the_metric_once(ops, project_file, monkeypatch):
    from lumen.flowdash import nodes, save_metric as save_metric_module

    dialog = SaveMetricDialog(ctx_of(ops, ad_hoc_kpi(ops)), derive_draft(ctx_of(ops, "total_capacity")))
    assert not dialog._save.disabled
    queued, writes = [], []
    monkeypatch.setattr(nodes, "in_background", lambda work, done, pool=None: queued.append((work, done)))
    real = save_metric_module.save_metric
    monkeypatch.setattr(save_metric_module, "save_metric", lambda *args: writes.append(args) or real(*args))
    clicks = dialog._save.clicks
    dialog._name.param.trigger("enter_pressed")
    assert dialog._save.clicks == clicks + 1 and dialog._save.disabled and len(queued) == 1
    dialog._name.param.trigger("enter_pressed")
    assert dialog.save() is None and dialog._save.clicks == clicks + 1 and len(queued) == 1
    work, done = queued.pop()
    work()
    done()
    assert len(writes) == 1 and dialog.saved == dialog.metric_name


def test_the_dialog_previews_only_tables_the_session_may_read(ops, monkeypatch):
    from lumen.flowdash import access

    dialog = SaveMetricDialog(ctx_of(ops, ad_hoc_kpi(ops)), derive_draft(ctx_of(ops, "total_capacity")))
    monkeypatch.setattr(access, "can_access_table", lambda *args, **kwargs: False)
    dialog.definition = yaml.safe_dump({"source": ops.ref, "table": "turbines", "measures": {"c": "SUM(p_cap)"}})
    assert not dialog.run_preview().ok
    assert "You may not read the table 'turbines'." in dialog._message.object


def test_the_dialog_refuses_to_save_for_someone_no_longer_admin(ops, project_file, admin):
    dialog = SaveMetricDialog(ctx_of(ops, ad_hoc_kpi(ops)), derive_draft(ctx_of(ops, "total_capacity")))
    admin["value"] = False
    before = project_file.read_text()
    assert not dialog.save()
    assert "Only an admin" in dialog._message.object
    assert project_file.read_text() == before


def test_the_dialog_shows_a_hostile_name_and_errors_as_text(ops, project_file):
    dialog = SaveMetricDialog(ctx_of(ops, ad_hoc_kpi(ops)), derive_draft(ctx_of(ops, "total_capacity")))
    before = project_file.read_text()
    dialog.metric_name = "<img src=x onerror=alert(1)>"
    assert not dialog.run_preview().ok
    assert "<img" not in dialog._message.object and "letters, digits and underscores" in dialog._message.object
    assert not dialog.save()
    assert project_file.read_text() == before


def test_saves_take_the_project_files_lock_and_keep_other_writers_metrics(ops, project_file):
    import threading

    from lumen.flowdash import metrics_admin

    class Admin:
        identity = None

        def still_admin(self):
            return True

    other = load_project(project_file, ops.editor.context)
    assert metrics_admin.save_metric(other, "turbine_count", {"source": ops.ref, "sql": "SELECT COUNT(*) AS n FROM turbines"},
                                     app=Admin()) == []
    save_metric(ctx_of(ops), "capacity", {"source": ops.ref, "sql": CAPACITY_SQL})
    assert set(yaml.safe_load(project_file.read_text())["metrics"]) == {"turbine_count", "capacity"}

    errors = []

    def save(i):
        try:
            save_metric(ctx_of(ops), f"count_{i}", {"source": ops.ref, "sql": f"SELECT COUNT(*) + {i} AS n FROM turbines"})
        except Exception as exc:
            errors.append(exc)

    ctx_of(ops)
    threads = [threading.Thread(target=save, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    saved = yaml.safe_load(project_file.read_text())["metrics"]
    assert {f"count_{i}" for i in range(8)} | {"turbine_count", "capacity"} == set(saved)


def test_saved_sql_is_written_as_a_block(ops, project_file):
    save_metric(ctx_of(ops), "capacity", {"source": ops.ref, "sql": "SELECT SUM(p_cap) AS capacity\nFROM turbines"})
    text = project_file.read_text()
    assert "sql: |" in text and "\\n" not in text


def test_rows_from_ad_hoc_queries_are_labelled_ad_hoc(ops):
    ops.add_node("Lumen/source", {"ref": ops.ref}, name="src")
    ops.add_node(SQL_ID, {"sql": "SELECT t_state, SUM(t_cap) AS mw FROM turbines GROUP BY t_state"}, name="by_state")
    ops.connect("src.source", "by_state.source")
    ops.add_node("Views/VegaLite", {"spec": {"mark": "bar", "encoding": {
        "x": {"field": "t_state", "type": "nominal"}, "y": {"field": "mw", "type": "quantitative"}}}}, name="chart")
    ops.connect("by_state.pipeline", "chart.data")
    provenance, by = ops.editor.node_provenance(ops.instance_id("chart"))
    assert by == ops.instance_id("by_state") and provenance.kind == "ad hoc"
    assert f"{provenance.label}: {provenance.detail}" == (
        "Custom query: Sum of t_cap by t_state of turbines, computed by its own SQL query; no metric was used.")
    ops.add_node(AGGREGATE_ID, {"columns": ["mw"], "method": "sum", "by": ["t_state"]}, name="regrouped")
    ops.connect("by_state.pipeline", "regrouped.pipeline")
    assert ops.editor.node_provenance(ops.instance_id("regrouped"))[0].detail == (
        "Sum of mw by t_state of by_state (Sum of t_cap by t_state of turbines, computed by its own SQL query); "
        "no metric was used.")
    ops.add_node(TABLE_ID, {"ref": ops.ref, "table": "turbines"}, name="rows")
    ops.add_node(AGGREGATE_ID, {"columns": ["p_cap"], "method": "sum", "by": ["t_state"]}, name="per_state")
    ops.connect("rows.pipeline", "per_state.pipeline")
    provenance, _ = ops.editor.node_provenance(ops.instance_id("per_state"))
    assert (provenance.label, provenance.detail) == ("Custom query", "Sum of p_cap by t_state of rows; no metric was used.")
    assert ops.editor.node_provenance(ops.instance_id("rows")) is None


def test_rows_a_query_only_picks_are_not_labelled(ops):
    ops.add_node("Lumen/source", {"ref": ops.ref}, name="src")
    ops.add_node(SQL_ID, {"sql": "SELECT p_name, t_state, t_cap FROM turbines"}, name="picked")
    ops.connect("src.source", "picked.source")
    ops.add_node("Views/Table", {}, name="table")
    ops.connect("picked.pipeline", "table.data")
    assert ops.editor.node_provenance(ops.instance_id("table")) is None
    ops.add_node("Widgets/KPI", {"label": "Total"}, name="total")
    ops.connect("picked.data", "total.value", [{"op": "column", "column": "t_cap"}, {"op": "aggregate", "how": "sum"}])
    assert ops.editor.node_provenance(ops.instance_id("total"))[0].detail.startswith(
        "Sum of t_cap, taken on the dashboard over the rows of: Rows of turbines picked by its own SQL query")
    ops.add_node(SQL_ID, {"sql": "SELECT t_cap FROM turbines WHERE p_name = 'Story'"}, name="one")
    ops.connect("src.source", "one.source")
    ops.add_node("Widgets/KPI", {"label": "Story"}, name="story")
    ops.connect("one.value", "story.value")
    assert ops.editor.node_provenance(ops.instance_id("story"))[0].label == "Custom query"


# A query of strings has no number to give, so its former `value` is not wired here.
@pytest.mark.parametrize("port", ["data"])
def test_a_query_controlling_a_filter_does_not_label_what_it_passes_on(ops, port):
    ops.add_node("Lumen/source", {"ref": ops.ref}, name="src")
    ops.add_node(SQL_ID, {"sql": "SELECT DISTINCT t_state FROM turbines WHERE t_state = 'CA'"}, name="states")
    ops.connect("src.source", "states.source")
    ops.add_node(FILTER_ID, {"field": "t_state"}, name="pick")
    # Wired first, so the walk meets the query before the metric.
    ops.connect(f"states.{port}", "pick.value")
    metric = state_mw_metric(ops)
    ops.connect(f"{metric}.pipeline", "pick.pipeline")
    ops.add_node("Views/VegaLite", {"spec": {"mark": "bar", "encoding": {
        "x": {"field": "t_state", "type": "nominal"}, "y": {"field": "mw", "type": "quantitative"}}}}, name="chart")
    ops.connect("pick.filtered", "chart.data")
    assert ops.editor.node_provenance(ops.instance_id("chart"))[0].label == "Metric: state_mw"
    ops.add_node(AGGREGATE_ID, {"columns": ["mw"], "method": "mean"}, name="mean_mw")
    ops.connect("pick.filtered", "mean_mw.pipeline")
    provenance, _ = ops.editor.node_provenance(ops.instance_id("mean_mw"))
    assert (provenance.kind, provenance.label) == ("derived", "Derived: average of state_mw")


def test_a_query_that_ran_offers_its_label_anew(ops, monkeypatch):
    refreshed = []
    monkeypatch.setattr(type(ops.editor), "refresh_provenance", lambda self, nodes=None: refreshed.append(nodes),
                        raising=False)
    ops.add_node("Lumen/source", {"ref": ops.ref}, name="src")
    ops.add_node(SQL_ID, {"sql": "SELECT t_state, SUM(t_cap) AS mw FROM turbines GROUP BY t_state"}, name="by_state")
    ops.connect("src.source", "by_state.source")
    refreshed.clear()
    ops.set_config("by_state", {"sql": "SELECT t_state, SUM(p_cap) AS mw FROM turbines GROUP BY t_state"})
    assert [ops.instance_id("by_state")] in refreshed


def test_an_edge_aggregating_ad_hoc_rows_says_so(ops):
    ops.add_node("Lumen/source", {"ref": ops.ref}, name="src")
    ops.add_node(SQL_ID, {"sql": "SELECT t_state, SUM(t_cap) AS mw FROM turbines GROUP BY t_state"}, name="by_state")
    ops.connect("src.source", "by_state.source")
    ops.add_node("Widgets/KPI", {"label": "Mean MW"}, name="mean_mw")
    ops.connect("by_state.data", "mean_mw.value", [{"op": "column", "column": "mw"}, {"op": "aggregate", "how": "mean"}])
    provenance, _ = ops.editor.node_provenance(ops.instance_id("mean_mw"))
    assert provenance.label == "Custom query"
    assert provenance.detail == ("Average of mw, taken on the dashboard over the rows of: Sum of t_cap by t_state of "
                                 "turbines, computed by its own SQL query; no metric was used.")


def test_the_action_is_not_offered_in_view_mode(ops):
    kpi = ad_hoc_kpi(ops)
    ops.editor.editable = False
    assert ACTION_KEY not in [a.key for a in ops.editor.node_actions(kpi)]
    with pytest.raises(PermissionError):
        ops.editor.run_node_action(kpi, ACTION_KEY)


def test_pointing_says_undo_keeps_the_metric(ops):
    kpi = ad_hoc_kpi(ops)
    ctx = ctx_of(ops, kpi)
    notes = []
    ctx.notify = lambda kind, message: notes.append(message)
    dialog = SaveMetricDialog(ctx, derive_draft(ctx))
    dialog.metric_name = "capacity"
    dialog.definition = yaml.safe_dump({"source": ops.ref, "sql": CAPACITY_SQL})
    dialog.run_preview()
    assert dialog.save() and dialog.point() == "capacity_metric"
    assert notes == ["total_capacity now reads the metric capacity. Undo points it back as before; "
                     "the metric capacity stays saved in Admin, Metrics."]
    assert ops.editor.undo()
    assert "capacity" in ops.editor.context[METRICS_KEY]


STATE_MW_SQL = "SELECT t_state, SUM(t_cap) AS mw FROM turbines GROUP BY t_state"


def state_mw_metric(ops):
    """The grouped metric state_mw (CA 3, TX 2, IA 1) and a Lumen metric node reading it."""
    save_metric(ctx_of(ops), "state_mw", {"source": ops.ref, "sql": STATE_MW_SQL})
    ops.add_node(METRIC_ID, {"metric": "state_mw"}, name="state_mw_metric")
    return "state_mw_metric"


def test_an_aggregate_over_a_metric_is_labelled_derived_from_it(ops):
    metric = state_mw_metric(ops)
    ops.add_node(AGGREGATE_ID, {"columns": ["mw"], "method": "sum"}, name="total_mw")
    ops.connect(f"{metric}.pipeline", "total_mw.pipeline")
    ops.add_node(DATA_ID, {}, name="total_mw_value")
    ops.connect("total_mw.result", "total_mw_value.pipeline")
    ops.add_node("Widgets/KPI", {"label": "Total MW"}, name="total")
    ops.connect("total_mw_value.data", "total.value", [{"op": "column", "column": "mw"}, {"op": "aggregate", "how": "last"}])
    provenance, by = ops.editor.node_provenance(ops.instance_id("total"))
    assert by == ops.instance_id("total_mw")
    assert provenance.label == "Derived: sum of state_mw" and provenance.kind == "derived"
    assert provenance.detail.startswith("Sum of mw over metric state_mw")
    assert "no metric was used" not in provenance.detail
    ops.add_node(AGGREGATE_ID, {"columns": ["mw"], "method": "max"}, name="peak")
    ops.connect("total_mw.result", "peak.pipeline")
    assert ops.editor.node_provenance(ops.instance_id("peak"))[0].label == "Derived: highest of state_mw"
    ops.add_node(AGGREGATE_ID, {"columns": ["mw"], "method": "sum", "by": ["t_state"]}, name="regrouped")
    ops.connect(f"{metric}.pipeline", "regrouped.pipeline")
    assert ops.editor.node_provenance(ops.instance_id("regrouped"))[0].kind == "derived"


def test_a_kpi_aggregating_a_grouped_metric_on_its_edge_is_labelled_derived(ops):
    metric = state_mw_metric(ops)
    ops.add_node("Widgets/KPI", {"label": "Mean MW"}, name="mean_mw")
    ops.connect(f"{metric}.data", "mean_mw.value", [{"op": "column", "column": "mw"}, {"op": "aggregate", "how": "mean"}])
    assert output(ops, "mean_mw", "value") == 2.0
    provenance, _ = ops.editor.node_provenance(ops.instance_id("mean_mw"))
    assert provenance.label == "Derived: average of state_mw" and provenance.kind == "derived"
    assert provenance.detail.startswith("Average of mw over the rows of metric state_mw")
    ops.add_node("Widgets/KPI", {"label": "Last MW"}, name="last_mw")
    ops.connect(f"{metric}.data", "last_mw.value", [{"op": "column", "column": "mw"}, {"op": "aggregate", "how": "last"}])
    assert output(ops, "last_mw", "value") in (1.0, 2.0, 3.0)
    provenance, _ = ops.editor.node_provenance(ops.instance_id("last_mw"))
    assert provenance.label == "Derived: last row of state_mw" and provenance.kind == "derived"
    assert "one group's value" in provenance.detail


def test_a_kpi_summing_a_one_row_metric_keeps_the_metric_label(ops):
    save_metric(ctx_of(ops), "total_mw", {"source": ops.ref, "table": "turbines", "measures": {"mw": "SUM(t_cap)"}})
    ops.add_node(METRIC_ID, {"metric": "total_mw", "measures": ["mw"]}, name="total_mw_metric")
    ops.add_node("Widgets/KPI", {"label": "MW"}, name="mw")
    ops.connect("total_mw_metric.data", "mw.value", [{"op": "column", "column": "mw"}, {"op": "aggregate", "how": "sum"}])
    assert ops.editor.node_provenance(ops.instance_id("mw"))[0].label == "Metric: total_mw"
    ops.add_node("Widgets/KPI", {"label": "Last"}, name="last")
    ops.connect("total_mw_metric.data", "last.value", [{"op": "column", "column": "mw"}, {"op": "aggregate", "how": "last"}])
    assert ops.editor.node_provenance(ops.instance_id("last"))[0].label == "Metric: total_mw"
    ops.add_node("Widgets/KPI", {"label": "Rows"}, name="rows")
    ops.connect("total_mw_metric.data", "rows.value", [{"op": "column", "column": "mw"}, {"op": "aggregate", "how": "count"}])
    assert ops.editor.node_provenance(ops.instance_id("rows"))[0].label == "Derived: count of total_mw"


def test_a_deleted_metric_is_labelled_missing(ops):
    from lumen.flowdash import metrics_admin
    from lumen.flowdash.save_metric import _Admin, project_of

    save_metric(ctx_of(ops), "gone", {"source": ops.ref, "sql": STATE_MW_SQL})
    ops.add_node(METRIC_ID, {"metric": "gone"}, name="gone_metric")
    assert ops.editor.node_provenance(ops.instance_id("gone_metric"))[0].label == "Metric: gone"
    assert metrics_admin.delete_metric(project_of(ctx_of(ops)), "gone", app=_Admin(ctx_of(ops))) == []
    provenance, _ = ops.editor.node_provenance(ops.instance_id("gone_metric"))
    assert provenance.label == "Missing metric: gone" and provenance.kind == "missing"
    assert "no longer defines the gone metric" in provenance.detail


def test_a_table_nodes_limit_and_a_sql_nodes_global_filters_are_noted(ops):
    ops.add_node(TABLE_ID, {"ref": ops.ref, "table": "turbines", "limit": 3}, name="some")
    ops.add_node(AGGREGATE_ID, {"columns": ["p_cap"], "method": "sum"}, name="some_sum")
    ops.connect("some.pipeline", "some_sum.pipeline")
    notes = " ".join(derive_draft(ctx_of(ops, ops.instance_id("some_sum"))).notes)
    assert "The table node's limit of 3 rows is left out" in notes
    ops.add_node("Lumen/source", {"ref": ops.ref}, name="src")
    ops.add_node(SQL_ID, {"sql": STATE_MW_SQL}, name="by_state")
    ops.connect("src.source", "by_state.source")
    ops.place_tile("by_state", visible=True)
    output(ops, "by_state", "data")
    ops.add_filter("t_state")
    assert "by_state" in ops.filter_reach("t_state")[0]
    notes = " ".join(derive_draft(ctx_of(ops, ops.instance_id("by_state"))).notes)
    assert "The dashboard's global filter on t_state is left out" in notes


def test_the_preview_checks_the_person_is_still_admin(ops, admin):
    kpi = ad_hoc_kpi(ops)
    dialog = SaveMetricDialog(ctx_of(ops, kpi), derive_draft(ctx_of(ops, kpi)))
    admin["value"] = False
    dialog.definition = yaml.safe_dump({"source": ops.ref, "sql": CAPACITY_SQL})
    preview = dialog.run_preview()
    assert not preview.ok and "Only an admin" in dialog._message.object
    assert dialog._save.disabled


def test_a_failed_point_changes_nothing_without_an_edit_history(duck, project_file, admin):
    editor = FlowDash(components=COMPONENTS, notifications=False, history=False,
                      authorize_admin=lambda fresh=False: admin["value"])
    ref = bind_source(editor, duck)
    project = load_project(project_file, editor.context)
    editor.context[METRICS_KEY] = ProjectMetrics(project)
    editor.project = project
    editor.new_dashboard("No history")
    ops = DashboardOps(editor)
    ops.ref = ref
    kpi = ad_hoc_kpi(ops)
    ctx = ctx_of(ops, kpi)
    draft = derive_draft(ctx)
    save_metric(ctx, "capacity", {"source": ref, "sql": CAPACITY_SQL})
    before = yaml.safe_load(dashboard_to_yaml(editor))
    tile, calls = ctx.tile, []

    def failing_tile(name=None):
        calls.append(name)
        if len(calls) > 1:
            raise RuntimeError("boom")
        return tile(name)

    ctx.tile = failing_tile
    with pytest.raises(RuntimeError, match="boom"):
        point_at_metric(ctx, draft, "capacity", "capacity")
    after = yaml.safe_load(dashboard_to_yaml(editor))
    assert after["nodes"] == before["nodes"] and after.get("edges") == before.get("edges")
    assert output(ops, "total_capacity", "value") == INFLATED
    editor.dispose()


def test_deleting_a_metric_relabels_the_open_dashboards_views(ops):
    from lumen.flowdash import metrics_admin
    from lumen.flowdash.save_metric import _Admin, project_of

    editor = ops.editor
    state_mw_metric(ops)
    ops.add_node("Views/VegaLite", {"spec": {"mark": "bar", "encoding": {
        "x": {"field": "t_state", "type": "nominal"}, "y": {"field": "mw", "type": "quantitative"}}}}, name="chart")
    ops.connect("state_mw_metric.pipeline", "chart.data")
    editor.editable = True
    editor._rebuild_tile_grid()

    def chips(name):
        tile = editor._inspect_tiles[ops.instance_id(name)]
        return [note["label"] for note in tile.notes if note["kind"] == "provenance"]

    assert chips("chart") == ["Metric: state_mw"]
    assert metrics_admin.delete_metric(project_of(ctx_of(ops)), "state_mw", app=_Admin(ctx_of(ops))) == []
    assert chips("chart") == ["Missing metric: state_mw"]


class _Doc:
    """A document that only records the callbacks scheduled on it."""

    def __init__(self):
        self.callbacks = []

    def add_next_tick_callback(self, callback):
        self.callbacks.append(callback)


def test_a_metric_change_is_scheduled_on_each_sessions_document(ops, monkeypatch):
    from lumen.flowdash import metrics_admin, nodes
    from lumen.flowdash.save_metric import _Admin, project_of

    editor = ops.editor
    ran = []
    monkeypatch.setattr(editor, "refresh_provenance", lambda nodes=None: ran.append(editor))
    mine, theirs = _Doc(), _Doc()
    monkeypatch.setattr(nodes, "_METRIC_EDITORS", type(nodes._METRIC_EDITORS)())
    with monkeypatch.context() as m:
        m.setattr(nodes, "_session_doc", lambda: theirs)
        state_mw_metric(ops)
    with monkeypatch.context() as m:
        m.setattr(nodes, "_session_doc", lambda: None)
        # A node made outside any session keeps the editor's document.
        ops.add_node(METRIC_ID, {"metric": "state_mw"}, name="again")
    assert dict(nodes._METRIC_EDITORS) == {editor: theirs}
    with monkeypatch.context() as m:
        m.setattr(nodes, "_session_doc", lambda: mine)
        assert metrics_admin.delete_metric(project_of(ctx_of(ops)), "state_mw", app=_Admin(ctx_of(ops))) == []
    assert ran == [] and len(theirs.callbacks) == 1 and mine.callbacks == []
    theirs.callbacks[0]()
    assert ran == [editor]


def test_an_editor_of_no_known_session_is_refreshed_only_outside_sessions(ops, monkeypatch):
    from lumen.flowdash import nodes

    editor = ops.editor
    ran = []
    monkeypatch.setattr(editor, "refresh_provenance", lambda nodes=None: ran.append(editor))
    monkeypatch.setattr(nodes, "_METRIC_EDITORS", type(nodes._METRIC_EDITORS)())
    with monkeypatch.context() as m:
        m.setattr(nodes, "_session_doc", lambda: None)
        state_mw_metric(ops)
    assert dict(nodes._METRIC_EDITORS) == {editor: None}
    with monkeypatch.context() as m:
        m.setattr(nodes, "_session_doc", _Doc)
        nodes.metrics_changed()
    assert ran == []
    with monkeypatch.context() as m:
        m.setattr(nodes, "_session_doc", lambda: None)
        nodes.metrics_changed()
    assert ran == [editor]


def test_saving_is_attributed_to_the_admin_whose_session_saves(ops, project_file, caplog):
    import logging

    from panel_flowdash.auth import Identity

    from lumen.flowdash.access import bind_identity
    from lumen.flowdash.save_metric import _Admin

    identity = Identity("ana", groups=frozenset({"analysts"}))
    bind_identity(ops.editor, identity, admin=True)
    assert _Admin(ctx_of(ops)).identity == identity
    with caplog.at_level(logging.INFO, logger="lumen.flowdash.metrics_edit"):
        save_metric(ctx_of(ops), "capacity", {"source": ops.ref, "sql": CAPACITY_SQL})
    assert "Admin: ana saved metric 'capacity'" in caplog.text


@pytest.mark.parametrize(("access", "denied"), [
    ({"deny_users": ["ana"]}, "denies your user ('ana')"),
    ({"deny_groups": ["analysts"]}, "denies your group ('analysts')"),
])
def test_an_admin_cannot_save_a_metric_that_locks_them_out(ops, project_file, access, denied):
    from panel_flowdash.auth import Identity

    from lumen.flowdash.access import bind_identity

    bind_identity(ops.editor, Identity("ana", groups=frozenset({"analysts"})), admin=True)
    before = project_file.read_text()
    with pytest.raises(ProjectError, match=re.escape(denied)):
        save_metric(ctx_of(ops), "capacity", {"source": ops.ref, "sql": CAPACITY_SQL, "access": access})
    assert project_file.read_text() == before


@pytest.mark.parametrize(("definition", "refusal"), [
    ("a: &x [1, 2]\nb: *x\n", "Anchors and aliases"),
    ("sql: " + "[" * 200 + "]" * 200 + "\n", "nest"),
    ("sql: '" + "x" * 30_000 + "'\n", "longer than"),
])
def test_the_dialog_refuses_yaml_that_could_expand_or_nest_without_bound(ops, project_file, definition, refusal):
    dialog = SaveMetricDialog(ctx_of(ops, ad_hoc_kpi(ops)), derive_draft(ctx_of(ops, "total_capacity")))
    before = project_file.read_text()
    dialog.metric_name = "capacity"
    dialog.definition = definition
    assert not dialog.run_preview().ok
    assert refusal in dialog._message.object
    assert not dialog.save()
    assert project_file.read_text() == before
