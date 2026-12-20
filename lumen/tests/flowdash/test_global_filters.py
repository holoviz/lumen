import datetime as dt
import threading

from importlib.util import find_spec

import pandas as pd
import pytest
import sqlglot

pytest.importorskip("duckdb")

from bokeh.document import Document
from panel.io.state import set_curdoc
from panel_flowdash import FlowDash
from panel_flowdash.agent import DashboardOps
from panel_flowdash.selection import Predicate

from lumen.data.predicates import compile_predicates
from lumen.flowdash import (
    COMPONENTS, DECKGL_ID, FILTER_OPTIONS, SOURCE_ID, SQL_ID, TABLE_ID,
    TABLE_VIEW_ID, VIEW_ID, FilterMismatch, bind_source, column_values, fetch,
    global_condition, global_conditions, globally_filtered, nodes,
    pipeline_sql, table_pipeline,
)
from lumen.flowdash.nodes import condition_predicate
from lumen.sources.duckdb import DuckDBSource
from lumen.util import geometry_columns

GLOBAL_FILTERS = find_spec("panel_flowdash.global_filters") is not None
needs_global_filters = pytest.mark.skipif(
    not GLOBAL_FILTERS, reason="panel-flowdash without global filters"
)
REPORTS_SKIPPED = GLOBAL_FILTERS and hasattr(
    __import__("panel_flowdash.global_filters").global_filters, "request_filters"
)
needs_reported_filters = pytest.mark.skipif(
    not REPORTS_SKIPPED, reason="panel-flowdash without request_filters"
)
TYPED_COLUMNS = GLOBAL_FILTERS and hasattr(
    __import__("panel_flowdash.ui.global_filters").ui.global_filters.GlobalFilters, "column_types"
)
needs_typed_columns = pytest.mark.skipif(
    not TYPED_COLUMNS, reason="panel-flowdash without typed filter columns"
)

SALES = (
    "SELECT * FROM (VALUES ('A', 10, 'TX'), ('B', 20, 'OK'), ('A', 5, 'TX'), ('C', 7, 'NM')) "
    "AS t(category, amount, state)"
)

SPEC = {
    "mark": "bar",
    "encoding": {
        "x": {"field": "category", "type": "nominal"},
        "y": {"field": "amount", "type": "quantitative"},
    },
}

INJECTION = "x') OR 1=1; DROP TABLE sales; --"


@pytest.fixture
def duckdb_source():
    return DuckDBSource(uri=":memory:", tables={"sales": SALES})


@pytest.fixture
def sqlite_source(tmp_path):
    sqlalchemy = pytest.importorskip("sqlalchemy")
    from lumen.sources.sqlalchemy import SQLAlchemySource

    url = f"sqlite:///{tmp_path / 'sales.db'}"
    engine = sqlalchemy.create_engine(url)
    with engine.begin() as connection:
        connection.execute(sqlalchemy.text(
            "CREATE TABLE sales (category TEXT, amount INTEGER, state TEXT)"
        ))
        connection.execute(sqlalchemy.text(
            "INSERT INTO sales VALUES ('A', 10, 'TX'), ('B', 20, 'OK'), ('A', 5, 'TX'), ('C', 7, 'NM')"
        ))
    engine.dispose()
    source = SQLAlchemySource(url=url)
    yield source
    source.close()


@pytest.fixture
def session():
    """A session's document, current while the test runs."""
    doc = Document()
    with set_curdoc(doc):
        yield doc


def rows(frame):
    return sorted(map(tuple, frame[["category", "amount"]].values.tolist()))


class TestPushdown:

    @pytest.mark.parametrize("fixture", ["duckdb_source", "sqlite_source"])
    def test_predicates_become_part_of_the_query(self, fixture, request):
        source = request.getfixturevalue(fixture)
        pipeline = globally_filtered(table_pipeline(source, "sales"), {
            "category": Predicate("category", "in", ("A", "C")),
            "amount": Predicate("amount", "range", (6, None)),
        })
        sql = " ".join(pipeline_sql(pipeline).split())
        assert "\"category\" IN ('A', 'C')" in sql
        assert '"amount" >= 6' in sql
        assert sql.index("WHERE") < sql.index("LIMIT")
        assert rows(fetch(pipeline)) == [("A", 10), ("C", 7)]

    @pytest.mark.parametrize("fixture", ["duckdb_source", "sqlite_source"])
    def test_a_closed_range_and_numeric_strings(self, fixture, request):
        source = request.getfixturevalue(fixture)
        pipeline = globally_filtered(table_pipeline(source, "sales"), {
            "amount": Predicate("amount", "range", ("5", "10")),
        })
        assert "BETWEEN 5 AND 10" in pipeline_sql(pipeline)
        assert rows(fetch(pipeline)) == [("A", 5), ("A", 10), ("C", 7)]

    @pytest.mark.parametrize("fixture", ["duckdb_source", "sqlite_source"])
    def test_injection_in_values_is_a_quoted_literal(self, fixture, request):
        source = request.getfixturevalue(fixture)
        pipeline = globally_filtered(table_pipeline(source, "sales"), {
            "category": Predicate("category", "in", (INJECTION,)),
        })
        assert "'x'') OR 1=1; DROP TABLE sales; --'" in pipeline_sql(pipeline)
        assert fetch(pipeline).empty
        assert len(fetch(table_pipeline(source, "sales"))) == 4

    @pytest.mark.parametrize("dialect, state, literal", [
        ("postgres", '"state"', "'x'') OR 1=1; DROP TABLE sales; --'"),
        ("bigquery", "`state`", "'x\\') OR 1=1; DROP TABLE sales; --'"),
    ])
    def test_other_dialects_quote_through_sqlglot(self, dialect, state, literal):
        conditions = [
            ("state", global_condition(Predicate("state", "in", ("TX", INJECTION)), "string")),
            ("amount", global_condition(Predicate("amount", "range", (1, 10), closed="left"), "integer")),
        ]
        where = compile_predicates([condition_predicate(field, value) for field, value in conditions], dialect=dialect)
        sql = sqlglot.select("*").from_("sales").where(where).sql(dialect=dialect)
        assert f"WHERE {state} IN ('TX', {literal}) AND" in sql
        statements = sqlglot.parse(sql, read=dialect)
        assert len(statements) == 1
        assert INJECTION in [v.this for v in statements[0].find_all(sqlglot.exp.Literal)]

    def test_a_filter_on_a_column_the_pipeline_lacks_is_left_out(self, duckdb_source):
        pipeline = table_pipeline(duckdb_source, "sales")
        conditions, mismatched = global_conditions(pipeline, {
            'state" = 1; --': Predicate('state" = 1; --', "in", ("TX",)),
        })
        assert conditions == [] and mismatched == {}
        assert globally_filtered(pipeline, {"region": Predicate("region", "in", ("X",))}) is pipeline

    def test_values_a_column_cannot_take_are_not_applied(self, duckdb_source):
        pipeline = table_pipeline(duckdb_source, "sales")
        conditions, mismatched = global_conditions(pipeline, {
            "amount": Predicate("amount", "in", ("n/a",)),
            "state": Predicate("state", "range", (1, 2)),
            "category": Predicate("category", "in", (1.0,)),
        })
        assert conditions == [("category", ["1"])]
        assert set(mismatched) == {"amount", "state"}

    def test_dates_arrive_as_iso_strings_or_datetimes(self):
        assert global_condition(Predicate("day", "in", ("2020-01-01T00:00:00",)), "date") == [
            dt.datetime(2020, 1, 1)
        ]
        assert global_condition(Predicate("day", "range", (dt.datetime(2020, 1, 1), None)), "datetime") == (
            dt.datetime(2020, 1, 1), None
        )
        with pytest.raises(FilterMismatch):
            global_condition(Predicate("day", "in", ("soon",)), "date")


class TestColumnValues:

    def test_distinct_values_are_computed_by_the_source_with_a_limit(self, executed):
        source = DuckDBSource(uri=":memory:", tables={
            "many": "SELECT i % 50 AS n, 'v' || (i % 50) AS label FROM range(1000) t(i)"
        })
        executed.clear()
        values = column_values(table_pipeline(source, "many"), "n", limit=10)
        assert values == list(range(10))
        # Besides the schema queries a pipeline makes once, one query, which fetches no rows.
        fetched = [q for q in executed if "__count" not in q and not q.endswith(" LIMIT 1")]
        assert len(fetched) == 1
        assert 'SELECT DISTINCT "n"' in fetched[0] and fetched[0].endswith("LIMIT 11")

    def test_values_follow_the_pipeline_filters_but_not_its_row_limit(self, duckdb_source):
        pipeline = globally_filtered(table_pipeline(duckdb_source, "sales", limit=1), {
            "state": Predicate("state", "in", ("TX", "NM")),
        })
        assert column_values(pipeline, "category") == ["A", "C"]

    def test_a_span(self, duckdb_source):
        assert column_values(table_pipeline(duckdb_source, "sales"), "amount", span=True) == (5, 20)

    def test_a_span_of_zoned_times_ending_in_a_dst_fall_back_hour(self):
        source = DuckDBSource(uri=":memory:", initializers=["SET TimeZone = 'Europe/Berlin'"], tables={
            "events": "SELECT * FROM (VALUES (TIMESTAMPTZ '2025-10-20 10:00:00+00'), "
                      "(TIMESTAMPTZ '2025-10-26 00:30:00+00')) AS t(ts)"
        })
        low, high = column_values(table_pipeline(source, "events"), "ts", span=True)
        # A wall time the clock passes twice never equals one in another zone: compare in UTC.
        assert low.astimezone(dt.timezone.utc) == dt.datetime(2025, 10, 20, 10, tzinfo=dt.timezone.utc)
        assert high.astimezone(dt.timezone.utc) == dt.datetime(2025, 10, 26, 0, 30, tzinfo=dt.timezone.utc)

    @pytest.mark.parametrize("upper", [False, True])
    def test_a_zoned_bound_with_nanoseconds_in_a_dst_fall_back_hour(self, upper):
        import pandas as pd

        from lumen.flowdash.nodes import _bound

        # The second 02:30 in Berlin, an hour the wall clock passes twice.
        time = pd.Timestamp("2025-10-26 01:30:00.123456789+00:00").tz_convert("Europe/Berlin")
        bound = _bound(time, upper=upper)
        microsecond = 123457 if upper else 123456
        assert bound.astimezone(dt.timezone.utc) == dt.datetime(2025, 10, 26, 1, 30, 0, microsecond, tzinfo=dt.timezone.utc)

    def test_nothing_for_a_column_the_pipeline_lacks(self, duckdb_source):
        assert column_values(table_pipeline(duckdb_source, "sales"), "region") is None

    def test_values_on_sqlite(self, sqlite_source):
        assert column_values(table_pipeline(sqlite_source, "sales"), "state") == ["NM", "OK", "TX"]

    def test_the_limit_is_panel_flowdash_s(self):
        if GLOBAL_FILTERS:
            from panel_flowdash.global_filters import MAX_OPTIONS
            assert FILTER_OPTIONS == MAX_OPTIONS

    def test_column_values_are_shared_within_a_session_and_forgotten(self, duckdb_source, executed, session):
        from lumen.flowdash import forget

        p1 = globally_filtered(table_pipeline(duckdb_source, "sales"), {
            "state": Predicate("state", "in", ("TX", "NM")),
        })
        p2 = globally_filtered(table_pipeline(duckdb_source, "sales"), {
            "state": Predicate("state", "in", ("TX", "NM")),
        })
        assert p1 is not p2
        executed.clear()

        vals1 = column_values(p1, "category")
        vals2 = column_values(p2, "category")
        assert vals1 == ["A", "C"] and vals2 == ["A", "C"]
        # Returning a fresh list prevents callers from mutating the cache.
        vals1.append("MUTATED")
        assert column_values(p2, "category") == ["A", "C"]

        span1 = column_values(p1, "amount", span=True)
        span2 = column_values(p2, "amount", span=True)
        assert span1 == (5, 10) and span2 == (5, 10)

        distinct_queries = [q for q in executed if "SELECT DISTINCT" in q]
        minmax_queries = [q for q in executed if "MIN(" in q]
        assert len(distinct_queries) == 1
        assert len(minmax_queries) == 1

        forget(p1)
        assert column_values(p2, "category") == ["A", "C"]
        assert len([q for q in executed if "SELECT DISTINCT" in q]) == 2

        duckdb_source.clear_cache()
        assert column_values(p2, "amount", span=True) == (5, 10)
        assert len([q for q in executed if "MIN(" in q]) == 2

    def test_fetch_shares_sql_across_cloned_filtered_pipelines_and_forgets(self, duckdb_source, executed, session):
        from lumen.flowdash import forget

        p1 = globally_filtered(table_pipeline(duckdb_source, "sales"), {
            "state": Predicate("state", "in", ("TX",)),
        })
        p2 = globally_filtered(table_pipeline(duckdb_source, "sales"), {
            "state": Predicate("state", "in", ("TX",)),
        })
        assert p1 is not p2
        executed.clear()

        df1 = fetch(p1)
        df2 = fetch(p2)
        assert len([q for q in executed if "FROM" in q and "LIMIT 0" not in q]) == 1
        pd.testing.assert_frame_equal(df1, df2)

        # A smaller preview fetch reuses the larger cached result.
        preview_df = fetch(p2, limit=1)
        assert len(preview_df) == 1
        assert len([q for q in executed if "FROM" in q and "LIMIT 0" not in q]) == 1

        forget(p1)
        p3 = globally_filtered(table_pipeline(duckdb_source, "sales"), {
            "state": Predicate("state", "in", ("TX",)),
        })
        df3 = fetch(p3)
        assert df3 is not df1
        assert len([q for q in executed if "FROM" in q and "LIMIT 0" not in q]) == 2

    def test_a_new_session_reads_rows_and_options_afresh(self, executed):
        source = DuckDBSource(
            uri=":memory:", initializers=["CREATE TABLE sales AS SELECT 'A' AS category, 10 AS amount"],
            tables=["sales"],
        )
        with set_curdoc(Document()):
            assert len(fetch(table_pipeline(source, "sales"))) == 1
            assert column_values(table_pipeline(source, "sales"), "category") == ["A"]
        source._connection.execute("INSERT INTO sales VALUES ('B', 20)")
        with set_curdoc(Document()):
            assert len(fetch(table_pipeline(source, "sales"))) == 2
            assert column_values(table_pipeline(source, "sales"), "category") == ["A", "B"]

    def test_outside_a_session_pipelines_share_no_rows(self, duckdb_source, executed):
        fetch(table_pipeline(duckdb_source, "sales"))
        fetch(table_pipeline(duckdb_source, "sales"))
        assert len([q for q in executed if q.endswith("LIMIT 100000")]) == 2


class TestSharedRows:
    """Rows and filter options the pipelines of one session share."""

    @staticmethod
    def growing():
        return DuckDBSource(
            uri=":memory:", initializers=["CREATE TABLE sales AS SELECT 1 AS id, 'A' AS category, 10 AS amount"],
            tables=["sales"],
        )

    @staticmethod
    def insert(source):
        source._connection.execute("INSERT INTO sales VALUES (2, 'B', 20)")

    def test_a_source_with_cache_data_off_shares_nothing(self, executed, session):
        source = self.growing()
        source.cache_data = False
        assert len(fetch(table_pipeline(source, "sales"))) == 1
        assert column_values(table_pipeline(source, "sales"), "category") == ["A"]
        self.insert(source)
        assert len(fetch(table_pipeline(source, "sales"))) == 2
        assert column_values(table_pipeline(source, "sales"), "category") == ["A", "B"]
        assert not any(nodes._SESSION_CACHES.get(session, {}).get(kind, {}).get(source)
                       for kind in (nodes._FETCHED_SQL, nodes._COLUMN_VALUES))

    def test_a_result_source_of_a_root_with_cache_data_off_shares_nothing(self, executed, session):
        from lumen.flowdash.results import derive

        root = self.growing()
        derived = derive(root, "everything", "SELECT * FROM sales")
        # Turned off after deriving, so only the root says so.
        root.cache_data = False
        assert derived.cache_data
        assert len(fetch(table_pipeline(derived, "everything"))) == 1
        assert column_values(table_pipeline(derived, "everything"), "category") == ["A"]
        self.insert(root)
        assert len(fetch(table_pipeline(derived, "everything"))) == 2
        assert column_values(table_pipeline(derived, "everything"), "category") == ["A", "B"]

    @pytest.mark.parametrize("clear_cache", [True, False], ids=["clear_cache", "forget_only"])
    @pytest.mark.parametrize("read", ["fetch", "column_values"])
    def test_a_read_that_spans_a_refresh_is_not_shared_after_it(self, executed, session, monkeypatch, read, clear_cache):
        from lumen.flowdash import forget
        from lumen.flowdash.audit import in_session

        source = self.growing()
        executing = nodes.execute
        returned, resume = threading.Event(), threading.Event()

        def paused(*args, **kwargs):
            result = executing(*args, **kwargs)
            if threading.current_thread() is not threading.main_thread():
                returned.set()
                assert resume.wait(10)
            return result

        monkeypatch.setattr(nodes, "execute", paused)
        stale = table_pipeline(source, "sales")
        if read == "fetch":
            worker = threading.Thread(target=in_session(lambda: fetch(stale)))
        else:
            worker = threading.Thread(target=in_session(lambda: column_values(stale, "category")))
        worker.start()
        assert returned.wait(10)
        self.insert(source)
        if clear_cache:
            source.clear_cache()
        forget(stale)
        resume.set()
        worker.join(10)
        assert not worker.is_alive()

        if read == "fetch":
            assert len(fetch(table_pipeline(source, "sales"))) == 2
        else:
            assert column_values(table_pipeline(source, "sales"), "category") == ["A", "B"]

    def test_one_result_per_query_the_one_with_the_most_rows(self, duckdb_source, executed, session):
        pipelines = {limit: table_pipeline(duckdb_source, "sales") for limit in range(1, 40)}
        executed.clear()
        for limit, pipeline in pipelines.items():
            assert len(fetch(pipeline, limit)) == min(limit, 4)
        entries = nodes._SESSION_CACHES[session][nodes._FETCHED_SQL][duckdb_source][1]
        assert len(entries) == 1
        (stored_limit, rows, _), = entries.values()
        # Five rows asked for and four came back: that is every row, so larger limits reuse it.
        assert stored_limit == 5 and len(rows) == 4
        assert len(executed) == 5

    def test_shared_rows_are_bounded_by_count_and_bytes(self, duckdb_source, executed, session, monkeypatch):
        def read(amount):
            return fetch(globally_filtered(table_pipeline(duckdb_source, "sales"), {
                "amount": Predicate("amount", "range", (amount, None)),
            }))

        for amount in range(nodes._FETCHED_SQL_CACHE_SIZE + 3):
            read(amount)
        entries = nodes._SESSION_CACHES[session][nodes._FETCHED_SQL][duckdb_source][1]
        assert len(entries) == nodes._FETCHED_SQL_CACHE_SIZE

        size = nodes._frame_bytes(read(0))
        monkeypatch.setattr(nodes, "_FETCHED_SQL_CACHE_BYTES", int(size * 2.5))
        for amount in range(-104, -100):
            read(amount)
        assert sum(entry[2] for entry in entries.values()) <= size * 2.5
        assert len(entries) <= 3

        # A result over the whole budget is not kept.
        monkeypatch.setattr(nodes, "_FETCHED_SQL_CACHE_BYTES", 1)
        executed.clear()
        read(-200), read(-200)
        assert len([q for q in executed if "FROM" in q]) == 2

    @pytest.mark.parametrize("column", [
        "[1, 2] AS nested", "{'amount': 10} AS nested", "{'text': repeat('x', 1000000)} AS nested",
    ], ids=["list", "struct", "large_struct"])
    def test_rows_holding_objects_are_not_shared(self, session, monkeypatch, column):
        # memory_usage counts only the container of a list or dict, and a copy shares it.
        monkeypatch.setattr(nodes, "_FETCHED_SQL_CACHE_BYTES", 2**20)
        source = DuckDBSource(uri=":memory:", tables={"nested": f"SELECT 1 AS id, {column}"})
        first = fetch(table_pipeline(source, "nested"))
        if first["nested"].dtype != object:
            pytest.skip("DuckDB returned the nested column as an Arrow-backed column")
        nested = first.at[0, "nested"]
        if isinstance(nested, dict):
            nested[next(iter(nested))] = 999
        else:
            nested[0] = 999
        second = fetch(table_pipeline(source, "nested"))
        assert second.at[0, "nested"] is not nested
        assert 999 not in (list(second.at[0, "nested"].values()) if isinstance(nested, dict)
                           else list(second.at[0, "nested"]))
        assert not nodes._SESSION_CACHES.get(session, {}).get(nodes._FETCHED_SQL, {}).get(source, (None, {}))[1]

    def test_forgetting_a_pipeline_drops_the_entries_it_recorded(self, duckdb_source, executed, session):
        from lumen.flowdash import forget

        pipeline = table_pipeline(duckdb_source, "sales")
        for _ in range(5):
            fetch(pipeline)
            forget(pipeline)
        assert pipeline not in nodes._SHARED_KEYS

    def test_session_and_pipeline_cache_one_private_copy(self, duckdb_source, session):
        pipeline = table_pipeline(duckdb_source, "sales")
        frame = fetch(pipeline)
        entries = nodes._SESSION_CACHES[session][nodes._FETCHED_SQL][duckdb_source][1]
        (_, cached, _), = entries.values()
        assert cached is not frame
        assert cached is nodes._FETCHED[pipeline].data

    def test_pipelines_sharing_rows_get_frames_of_their_own(self, duckdb_source, executed, session):
        first = fetch(table_pipeline(duckdb_source, "sales"))
        second = fetch(table_pipeline(duckdb_source, "sales"))
        assert len([q for q in executed if q.endswith("LIMIT 100000")]) == 1
        pd.testing.assert_frame_equal(first, second)
        first.loc[0, "amount"] = 999
        assert second.loc[0, "amount"] == 10
        second.loc[1, "amount"] = 999
        third = fetch(table_pipeline(duckdb_source, "sales"))
        assert third["amount"].tolist() == [10, 20, 5, 7]
        preview = fetch(table_pipeline(duckdb_source, "sales"), 2)
        preview.loc[0, "amount"] = 999
        assert fetch(table_pipeline(duckdb_source, "sales"))["amount"].tolist() == [10, 20, 5, 7]

    def test_writing_to_the_backing_array_changes_no_other_reader(self, duckdb_source, executed, session):
        # Series.array hands out the column's storage, which copy-on-write does not guard.
        first = fetch(table_pipeline(duckdb_source, "sales"))
        first["amount"].array[0] = 555
        second = fetch(table_pipeline(duckdb_source, "sales"))
        assert second["amount"].tolist() == [10, 20, 5, 7]
        second["amount"].array[1] = 555
        third = fetch(table_pipeline(duckdb_source, "sales"))
        assert third["amount"].tolist() == [10, 20, 5, 7]
        assert first["amount"].tolist() == [555, 20, 5, 7]
        assert second["amount"].tolist() == [10, 555, 5, 7]
        assert len([q for q in executed if q.endswith("LIMIT 100000")]) == 1

    def test_rows_holding_geometry_are_not_shared(self, executed, session, monkeypatch):
        # memory_usage counts a geometry column as one pointer per row, whatever its shapes hold.
        pytest.importorskip("geopandas")
        monkeypatch.setattr(nodes, "_FETCHED_SQL_CACHE_BYTES", 2**20)
        sql = "SELECT ST_MakeLine(list(ST_Point(i, i))) AS geom FROM range(100000) AS t(i)"
        try:
            source = DuckDBSource(
                uri=":memory:", initializers=["INSTALL spatial;", "LOAD spatial;"], tables={"line": sql},
            )
        except Exception as e:
            pytest.skip(f"duckdb spatial extension unavailable: {e}")
        first = fetch(table_pipeline(source, "line"))
        assert geometry_columns(first) == ["geom"]
        assert first.memory_usage(deep=True).sum() < 2**20 < len(first["geom"].iloc[0].wkb)
        assert nodes._frame_bytes(first) is None
        executed.clear()
        fetch(table_pipeline(source, "line"))
        assert len([q for q in executed if q.endswith("LIMIT 100000")]) == 1
        assert not nodes._SESSION_CACHES.get(session, {}).get(nodes._FETCHED_SQL, {}).get(source, (None, {}))[1]

    def test_rows_with_repeated_column_names_are_read_with_geopandas_loaded(self, tmp_path, session):
        # geometry_columns looked each column up by label, which gives a frame for a repeated one.
        pytest.importorskip("geopandas")
        pytest.importorskip("sqlalchemy")
        from lumen.sources.sqlalchemy import SQLAlchemySource

        source = SQLAlchemySource(
            url=f"sqlite:///{tmp_path / 'dupes.db'}", tables={"t": "SELECT 10 AS amount, 50 AS amount"},
        )
        try:
            first = fetch(table_pipeline(source, "t"))
            second = fetch(table_pipeline(source, "t"))
        finally:
            source.close()
        assert first.values.tolist() == second.values.tolist() == [[10, 50]]
        assert list(first.columns) == ["amount", "amount"]


def dashboard(source):
    editor = FlowDash(components=COMPONENTS, notifications=False)
    bind_source(editor, source)
    ops = DashboardOps(editor)
    ops.add_node(SOURCE_ID, {"ref": "data"}, name="data")
    ops.add_node(TABLE_ID, {"table": "sales"}, name="sales")
    ops.connect("data.source", "sales.source")
    ops.add_node(VIEW_ID, {"spec": SPEC}, name="chart")
    ops.connect("sales.pipeline", "chart.data")
    ops.add_node(VIEW_ID, {"spec": SPEC}, name="reference")
    ops.connect("sales.pipeline", "reference.data")
    ops.add_node(SQL_ID, {"sql": "SELECT category, SUM(amount) AS amount FROM sales GROUP BY category"}, name="totals")
    ops.connect("data.source", "totals.source")
    ops.add_node(VIEW_ID, {"spec": SPEC}, name="by_category")
    ops.connect("totals.pipeline", "by_category.data")
    return ops


def node(ops, name):
    return ops.editor.node_component(ops.instance_id(name))


def chart_rows(ops, name):
    return rows(node(ops, name)._last_frame.to_pandas())


class TestNodes:

    def test_nodes_declare_their_columns(self, duckdb_source):
        ops = dashboard(duckdb_source)
        assert node(ops, "chart").__flowdash_columns__() == ["category", "amount", "state"]
        assert node(ops, "by_category").__flowdash_columns__() == ["category", "amount"]
        assert list(node(ops, "sales").__flowdash_columns__()) == ["category", "amount", "state"]
        assert list(node(ops, "totals").__flowdash_columns__()) == ["category", "amount"]
        assert not hasattr(node(ops, "data"), "__flowdash_apply_filters__")
        ops.editor.dispose()

    def test_nodes_declare_the_types_of_their_columns(self, duckdb_source):
        ops = dashboard(duckdb_source)
        assert node(ops, "sales").__flowdash_columns__() == {"category": "string", "amount": "integer", "state": "string"}
        assert node(ops, "totals").__flowdash_columns__() == {"category": "string", "amount": "number"}
        ops.editor.dispose()

    @needs_typed_columns
    @pytest.mark.parametrize("downstream", [False, True], ids=["sql-tile", "with-view"])
    def test_the_add_filter_menu_shows_the_types_of_a_sql_result(self, duckdb_source, downstream):
        from panel_flowdash.ui.global_filters import FilterBar

        editor = FlowDash(components=COMPONENTS, notifications=False)
        bind_source(editor, duckdb_source)
        ops = DashboardOps(editor)
        ops.add_node(SOURCE_ID, {"ref": "data"}, name="data")
        ops.add_node(
            SQL_ID, {"sql": "SELECT state, SUM(amount) AS total FROM sales GROUP BY state"}, name="totals"
        )
        ops.connect("data.source", "totals.source")
        ops.place_tile("totals", visible=True)
        if downstream:
            ops.add_node(VIEW_ID, {"spec": SPEC}, name="chart")
            ops.connect("totals.pipeline", "chart.data")
        bar = FilterBar(filters=editor._global_filters, editable=True)
        bar.sync()
        labels = {item["column"]: item["label"] for item in bar._add.items}
        assert labels == {
            "state": ":material/text_fields@color=fdmuted: state",
            "total": ":material/numbers@color=fdmuted: total",
        }
        editor.dispose()

    def test_a_view_queries_with_its_filters_and_its_input_is_left_alone(self, duckdb_source, executed):
        ops = dashboard(duckdb_source)
        chart = node(ops, "chart")
        executed.clear()
        chart.__flowdash_apply_filters__({"state": Predicate("state", "in", ("TX",))})
        assert chart_rows(ops, "chart") == [("A", 5), ("A", 10)]
        assert any("\"state\" IN ('TX')" in q for q in executed)
        assert len(fetch(getattr(chart.data, "_pipeline", chart.data))) == 4
        chart.__flowdash_apply_filters__({})
        assert len(node(ops, "chart")._last_frame) == 4
        ops.editor.dispose()

    def test_every_lumen_view_queries_with_its_filters(self, duckdb_source, executed):
        ops = dashboard(duckdb_source)
        ops.add_node(DECKGL_ID, {}, name="map")
        ops.connect("sales.pipeline", "map.data")
        assert node(ops, "map").__flowdash_columns__() == ["category", "amount", "state"]
        ops.add_node(TABLE_VIEW_ID, {}, name="other_view")
        ops.connect("sales.pipeline", "other_view.data")
        view = node(ops, "other_view")
        executed.clear()
        view.__flowdash_apply_filters__({"state": Predicate("state", "in", ("TX",))})
        assert any("\"state\" IN ('TX')" in q for q in executed)
        assert len(fetch(getattr(view.data, "_pipeline", view.data))) == 4
        ops.editor.dispose()

    def test_a_table_node_shows_its_filtered_rows_and_outputs_every_row(self, duckdb_source):
        ops = dashboard(duckdb_source)
        sales = node(ops, "sales")
        sales.__flowdash_apply_filters__({"category": Predicate("category", "in", ("B",))})
        assert sales._body().value["category"].tolist() == ["B"]
        assert len(fetch(sales.pipeline())) == 4
        ops.editor.dispose()

    def test_a_sql_node_filters_its_result_in_the_database(self, duckdb_source, executed):
        ops = dashboard(duckdb_source)
        totals = node(ops, "totals")
        executed.clear()
        totals.__flowdash_apply_filters__({"amount": Predicate("amount", "range", (10, None))})
        assert sorted(totals._body().value["category"]) == ["A", "B"]
        assert any('"amount" >= 10' in q for q in executed)
        ops.editor.dispose()

    def test_column_values_of_a_node(self, duckdb_source):
        ops = dashboard(duckdb_source)
        assert node(ops, "chart").__flowdash_column_values__("state") == ["NM", "OK", "TX"]
        assert node(ops, "by_category").__flowdash_column_values__("state") is None
        ops.editor.dispose()

    @needs_global_filters
    def test_the_filter_bar_reaches_lumen_views(self, duckdb_source):
        ops = dashboard(duckdb_source)
        editor = ops.editor
        editor.set_filters([{"column": "state", "label": "State"}])
        assert "TX" in editor._global_filters.options("state")
        editor.set_filter_value("state", ["TX"])
        assert chart_rows(ops, "chart") == chart_rows(ops, "reference") == [("A", 5), ("A", 10)]
        editor.dispose()

    @needs_global_filters
    def test_a_view_opts_out(self, duckdb_source):
        ops = dashboard(duckdb_source)
        editor = ops.editor
        editor.set_filters([{"column": "state", "value": ["TX"]}])
        editor.exclude_from_filter("state", ops.instance_id("reference"))
        assert chart_rows(ops, "chart") == [("A", 5), ("A", 10)]
        assert len(chart_rows(ops, "reference")) == 4
        _, hint, detail = editor._global_filters.notes(ops.instance_id("reference"))
        assert hint == "Not filtered by state" and "opts out" in detail
        editor.exclude_from_filter("state", ops.instance_id("reference"), excluded=False)
        assert chart_rows(ops, "reference") == [("A", 5), ("A", 10)]
        editor.dispose()

    @needs_global_filters
    def test_a_view_fed_by_an_aggregate_without_the_column_says_so(self, duckdb_source):
        ops = dashboard(duckdb_source)
        editor = ops.editor
        editor.set_filters([{"column": "state", "label": "State", "value": ["TX"]}])
        assert len(chart_rows(ops, "by_category")) == 3
        _, hint, detail = editor._global_filters.notes(ops.instance_id("by_category"))
        assert hint == "Not filtered by State"
        assert "no column 'state'" in detail
        editor.dispose()

    @needs_global_filters
    def test_a_range_filter_offers_the_span(self, duckdb_source):
        ops = dashboard(duckdb_source)
        editor = ops.editor
        editor.set_filters([{"column": "amount", "widget": "range"}])
        assert editor._global_filters.span("amount") == (5, 20)
        editor.set_filter_value("amount", [10, 20])
        assert chart_rows(ops, "chart") == [("A", 10), ("B", 20)]
        editor.dispose()

    @needs_global_filters
    def test_filters_reach_a_view_whose_columns_arrive_later(self, duckdb_source):
        editor = FlowDash(components=COMPONENTS, notifications=False)
        bind_source(editor, duckdb_source)
        ops = DashboardOps(editor)
        ops.add_node(TABLE_ID, {"ref": "data"}, name="sales")
        ops.add_node(VIEW_ID, {"spec": SPEC}, name="chart")
        ops.connect("sales.pipeline", "chart.data")
        editor.set_filters([{"column": "state", "value": ["TX"]}])
        assert node(ops, "chart").__flowdash_columns__() is None
        node(ops, "sales").table = "sales"
        assert chart_rows(ops, "chart") == [("A", 5), ("A", 10)]
        editor.dispose()


class TestRefusedValues:

    def test_a_selection_larger_than_the_options_is_refused(self, duckdb_source):
        pipeline = table_pipeline(duckdb_source, "sales")
        values = tuple(str(i) for i in range(FILTER_OPTIONS + 1))
        conditions, mismatched = global_conditions(pipeline, {
            "state": Predicate("state", "in", values),
            "category": Predicate("category", "in", values[:FILTER_OPTIONS]),
        })
        assert [c for c, _ in conditions] == ["category"]
        assert f"at most {FILTER_OPTIONS} values" in mismatched["state"]
        assert globally_filtered(pipeline, {"state": Predicate("state", "in", values)}) is pipeline

    def test_big_integers_keep_their_precision(self, duckdb_source):
        assert global_condition(Predicate("id", "in", ("9007199254740993",)), "integer") == [9007199254740993]
        assert global_condition(Predicate("id", "range", ("9007199254740993", None)), "number") == (
            9007199254740993, None
        )
        assert global_condition(Predicate("x", "range", ("0.1", "2.5")), "number") == (0.1, 2.5)
        big = DuckDBSource(uri=":memory:", tables={
            "ids": "SELECT * FROM (VALUES (9007199254740992::BIGINT), (9007199254740993::BIGINT)) AS t(id)"
        })
        pipeline = globally_filtered(table_pipeline(big, "ids"), {
            "id": Predicate("id", "in", ("9007199254740993",)),
        })
        assert "IN (9007199254740993)" in pipeline_sql(pipeline)
        assert fetch(pipeline)["id"].tolist() == [9007199254740993]

    def test_a_fraction_on_a_column_of_integers_is_refused(self):
        with pytest.raises(FilterMismatch, match="fractional"):
            global_condition(Predicate("amount", "in", ("1.5",)), "integer")

    @pytest.mark.parametrize("value", ["1e309", "-1e309", "nan", "NaN", "inf", "-Infinity", float("nan"), float("inf")])
    def test_non_finite_numbers_are_refused(self, value):
        with pytest.raises(FilterMismatch, match="finite"):
            global_condition(Predicate("amount", "in", (value,)), "number")
        with pytest.raises(FilterMismatch, match="finite"):
            global_condition(Predicate("amount", "range", (value, None)), "integer")

    @pytest.mark.parametrize("kind", ["string", "integer", "date", "boolean", None])
    def test_nul_bytes_are_refused(self, kind):
        with pytest.raises(FilterMismatch, match="NUL"):
            global_condition(Predicate("state", "in", ("TX\x00",)), kind)

    @pytest.mark.parametrize("value", ["TX\x00", "1e309", "nan"])
    def test_a_view_given_values_it_cannot_take_shows_every_row(self, duckdb_source, value):
        ops = dashboard(duckdb_source)
        chart = node(ops, "chart")
        filters = {"amount": Predicate("amount", "range", (value, None))}
        if "\x00" in value:
            filters["state"] = Predicate("state", "in", (value,))
        chart.__flowdash_apply_filters__(filters)
        assert not chart._error
        assert len(chart_rows(ops, "chart")) == 4
        ops.editor.dispose()


class TestReporting:

    def test_apply_returns_the_filters_it_skips(self, duckdb_source):
        ops = dashboard(duckdb_source)
        chart = node(ops, "chart")
        skipped = node(ops, "sales").__flowdash_apply_filters__({
            "state": Predicate("state", "in", ("TX",)),
            "amount": Predicate("amount", "in", ("n/a",)),
        })
        assert skipped == {"amount": "holds numbers, and 'n/a' is not one"}
        chart.__flowdash_apply_filters__({"state": Predicate("state", "in", ("TX",))})
        assert chart_rows(ops, "chart") == [("A", 5), ("A", 10)]
        ops.editor.dispose()

    def test_columns_changing_later_request_the_filters(self, duckdb_source, monkeypatch):
        from lumen.flowdash import nodes

        requested = []
        monkeypatch.setattr(nodes, "request_filters", requested.append)
        ops = dashboard(duckdb_source)
        sales = node(ops, "sales")
        requested.clear()
        sales.table = ""
        assert sales in requested
        requested.clear()
        sales.param.trigger("_object")
        assert requested == []
        ops.editor.dispose()

    @needs_reported_filters
    def test_the_tile_says_why_a_filter_is_skipped(self, duckdb_source):
        ops = dashboard(duckdb_source)
        editor = ops.editor
        editor.set_filters([{"column": "amount", "label": "Amount", "widget": "select"}])
        editor.set_filter_value("amount", ["n/a"])
        assert len(chart_rows(ops, "chart")) == 4
        _, hint, detail = editor._global_filters.notes(ops.instance_id("chart"))
        assert hint == "Not filtered by Amount"
        assert "'n/a' is not one" in detail
        editor.set_filter_value("amount", ["10"])
        assert chart_rows(ops, "chart") == [("A", 10)]
        assert editor._global_filters.notes(ops.instance_id("chart"))[1] == ""
        editor.dispose()
