"""Unit tests for lumen.data.predicates: typed sqlglot AST predicate engine."""

from __future__ import annotations

import datetime as dt
import sqlite3

from contextlib import closing

import numpy as np
import pandas as pd
import pytest

try:
    import duckdb
except ImportError:
    duckdb = None

from panel_flowdash.queryable import Predicate
from sqlglot import exp

from lumen.data.predicates import (
    And, Between, Compare, Contains, Eq, In, IsNull, Not, Or, PredicateError,
    coerce_predicate, compile_predicate, extract_truncated_column,
    from_flowdash_predicate, from_lumen_condition, normalize_column_type,
    normalize_dialect, push_predicates_into_sql,
)
from lumen.transforms.base import Range


def predicate_to_sql(predicate, *, dialect=None, **kwargs):
    norm_dialect = normalize_dialect(dialect)
    expr = compile_predicate(predicate, dialect=norm_dialect, **kwargs)
    return None if expr is None else expr.sql(dialect=norm_dialect)


def apply_predicates_to_sql(sql, predicates, **kwargs):
    return push_predicates_into_sql(sql, predicates, **kwargs)[0]



class TestPredicateStructsAndDialects:
    def test_validation_errors(self):
        with pytest.raises(ValueError):
            Eq("", 1)
        with pytest.raises(ValueError):
            In("a", "not-a-list")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            Between("a", 1, 2, closed="invalid")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            Compare("a", "~~", 1)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            Contains("a", 123)  # type: ignore[arg-type]

    def test_numpy_and_pandas_scalars_unwrapped(self):
        p_int = Eq("a", np.int64(42))
        assert type(p_int.value) is int and p_int.value == 42

        p_bool = Eq("flag", np.bool_(True))
        assert type(p_bool.value) is bool and p_bool.value is True

        p_ts = Eq("ts", pd.Timestamp("2025-03-04 05:06:07"))
        assert isinstance(p_ts.value, dt.datetime) and p_ts.value == dt.datetime(2025, 3, 4, 5, 6, 7)

        p_nat = Eq("ts", np.datetime64("NaT", "ns"))
        assert p_nat.value is None

        p_in = In("flag", [np.bool_(True), np.bool_(False)])
        assert p_in.values == (True, False)
        assert all(type(v) is bool for v in p_in.values)

    @pytest.mark.parametrize(
        "dialect,expected_true,expected_false",
        [
            ("duckdb", '"active" = TRUE', '"active" = FALSE'),
            ("sqlite", '"active" = TRUE', '"active" = FALSE'),
            ("postgres", '"active" = TRUE', '"active" = FALSE'),
            ("postgresql", '"active" = TRUE', '"active" = FALSE'),
            ("snowflake", '"active" = TRUE', '"active" = FALSE'),
            ("bigquery", "`active` = TRUE", "`active` = FALSE"),
            ("tsql", "[active] = 1", "[active] = 0"),
            ("mssql", "[active] = 1", "[active] = 0"),
            ("oracle", '"active" = 1', '"active" = 0'),
        ],
    )
    def test_boolean_literals_per_dialect(self, dialect, expected_true, expected_false):
        assert predicate_to_sql(Eq("active", True), dialect=dialect) == expected_true
        assert predicate_to_sql(Eq("active", False), dialect=dialect) == expected_false

    def test_numeric_in_keeps_numeric_literals(self):
        sql = predicate_to_sql(In("year", [2020, 2021, 2022]), dialect="duckdb")
        assert sql == '"year" IN (2020, 2021, 2022)'

    def test_in_and_not_in_edge_cases(self):
        assert predicate_to_sql(In("x", ()), dialect="duckdb") == "1 = 0"
        assert predicate_to_sql(In("x", (), negated=True), dialect="duckdb") is None
        assert predicate_to_sql(In("x", (None,)), dialect="duckdb") == '"x" IS NULL'
        assert predicate_to_sql(In("x", (None,), negated=True), dialect="duckdb") == 'NOT "x" IS NULL'
        sql_with_null = predicate_to_sql(In("x", ("A", None)), dialect="duckdb")
        assert '"x" IS NULL' in sql_with_null and "'A'" in sql_with_null
        sql_not_in = predicate_to_sql(In("x", ("A", "B"), negated=True), dialect="duckdb")
        assert "NOT" in sql_not_in and '"x" IS NULL' in sql_not_in

    def test_is_null_and_compare_null(self):
        assert predicate_to_sql(IsNull("x"), dialect="duckdb") == '"x" IS NULL'
        assert predicate_to_sql(IsNull("x", negated=True), dialect="duckdb") == 'NOT "x" IS NULL'
        assert predicate_to_sql(Eq("x", None), dialect="duckdb") == '"x" IS NULL'
        assert predicate_to_sql(Compare("x", "!=", None), dialect="duckdb") == 'NOT "x" IS NULL'
        with pytest.raises(PredicateError, match="non-null"):
            compile_predicate(Compare("x", "<", None), dialect="duckdb")

    def test_boolean_combinators_and_or_not(self):
        assert predicate_to_sql(And(()), dialect="duckdb") is None
        assert predicate_to_sql(Or(()), dialect="duckdb") == "1 = 0"
        assert predicate_to_sql(Not(Between("x", None, None)), dialect="duckdb") == "1 = 0"

        combo = And((
            Or((Eq("state", "TX"), Eq("state", "CA"))),
            Not(Compare("mw", "<", 2.0)),
        ))
        assert combo.columns == frozenset({"state", "mw"})
        sql = predicate_to_sql(combo, dialect="duckdb")
        assert '"state" = \'TX\' OR "state" = \'CA\'' in sql
        assert 'NOT ("mw" < 2.0)' in sql

    def test_contains_escapes_wildcards_and_respects_case_in_duckdb_and_sqlite(self):
        # SQLite execution (LIKE in SQLite is case-insensitive, so INSTR must handle case-sensitivity)
        with closing(sqlite3.connect(":memory:")) as scon:
            scon.execute("CREATE TABLE t (id INT, s TEXT)")
            scon.executemany(
                "INSERT INTO t VALUES (?, ?)",
                [(1, "100% pure"), (2, "1000 pure"), (3, "a_b"), (4, "axb"), (5, "Alpha"), (6, None)],
            )
            for pred, expected in [
                (Contains("s", "100%"), [1]),
                (Contains("s", "a_b"), [3]),
                (Contains("s", "Alpha", case_sensitive=True), [5]),
                (Contains("s", "alpha", case_sensitive=True), []),
                (Contains("s", "alpha", case_sensitive=False), [5]),
            ]:
                sql = apply_predicates_to_sql("SELECT id FROM t", [pred], dialect="sqlite")
                got = [r[0] for r in scon.execute(sql).fetchall()]
                assert got == expected, f"SQLite failed for {pred}: {sql}"

        if duckdb is None:
            return

        # DuckDB execution
        con = duckdb.connect(":memory:")
        con.execute("CREATE TABLE t (id INT, s VARCHAR)")
        con.executemany(
            "INSERT INTO t VALUES (?, ?)",
            [(1, "100% pure"), (2, "1000 pure"), (3, "a_b"), (4, "axb"), (5, "Alpha"), (6, None)],
        )
        for pred, expected in [
            (Contains("s", "100%"), [1]),
            (Contains("s", "a_b"), [3]),
            (Contains("s", "Alpha", case_sensitive=True), [5]),
            (Contains("s", "alpha", case_sensitive=True), []),
            (Contains("s", "alpha", case_sensitive=False), [5]),
        ]:
            sql = apply_predicates_to_sql("SELECT id FROM t", [pred], dialect="duckdb")
            got = [r[0] for r in con.execute(sql).fetchall()]
            assert got == expected, f"DuckDB failed for {pred}: {sql}"

    def test_bigquery_typed_date_and_timestamp_literals(self):
        assert predicate_to_sql(
            Eq("d", dt.date(2025, 1, 2), column_type="date"), dialect="bigquery"
        ) == "`d` = CAST('2025-01-02' AS DATE)"
        assert predicate_to_sql(
            Compare("ts", ">=", dt.datetime(2025, 1, 2, 0, 0), column_type="timestamp"), dialect="bigquery"
        ) == "`ts` >= CAST('2025-01-02 00:00:00' AS DATETIME)"





DATE_ROWS = [
    (1, "2001-05-16 12:00:00"),
    (2, "2001-05-17"),
    (3, "2001-05-17 00:00:00"),
    (4, "2001-05-17 23:59:59.500"),
    (5, "2001-05-18"),
    (6, "2001-05-19 08:00:00"),
]


def _setup_temporal_backends():
    backends = []

    # SQLite TEXT column (stores both bare dates and timestamps as TEXT)
    scon = sqlite3.connect(":memory:")
    scon.execute("CREATE TABLE t (id INT, d TEXT)")
    scon.executemany("INSERT INTO t VALUES (?, ?)", DATE_ROWS)
    backends.append(("sqlite_text", "sqlite", "text_date", scon, "all"))

    # DuckDB VARCHAR, TIMESTAMP, TIMESTAMPTZ, and DATE columns (when duckdb is installed)
    if duckdb is not None:
        dcon = duckdb.connect(":memory:")
        dcon.execute("CREATE TABLE t_varchar (id INT, d VARCHAR)")
        dcon.executemany("INSERT INTO t_varchar VALUES (?, ?)", DATE_ROWS)
        backends.append(("duckdb_varchar", "duckdb", "text_date", dcon, "all"))

        dcon.execute("CREATE TABLE t_timestamp (id INT, d TIMESTAMP)")
        dcon.executemany("INSERT INTO t_timestamp VALUES (?, ?)", DATE_ROWS)
        backends.append(("duckdb_timestamp", "duckdb", "timestamp", dcon, "all"))

        dcon.execute("CREATE TABLE t_timestamptz (id INT, d TIMESTAMPTZ)")
        dcon.executemany("INSERT INTO t_timestamptz VALUES (?, ?)", DATE_ROWS)
        backends.append(("duckdb_timestamptz", "duckdb", "timestamp", dcon, "all"))

        dcon.execute("CREATE TABLE t_date (id INT, d DATE)")
        dcon.executemany(
            "INSERT INTO t_date VALUES (?, ?)",
            [(1, "2001-05-16"), (2, "2001-05-17"), (5, "2001-05-18"), (6, "2001-05-19")],
        )
        backends.append(("duckdb_date", "duckdb", "date", dcon, "date_only"))
    return backends


_TEMPORAL_BACKENDS = _setup_temporal_backends()


def _run_temporal(backend, pred):
    name, dialect, col_type, conn, _ = backend
    table = "t" if name == "sqlite_text" else f"t_{name.split('_', 1)[1]}"
    sql = apply_predicates_to_sql(
        f"SELECT id FROM {table}",
        [pred],
        dialect=dialect,
        column_types={"d": col_type},
    )
    return sorted(r[0] for r in conn.execute(sql).fetchall())


class TestTemporalBoundsAcrossDialects:
    """Fold in lumen#2553 (whole-day date ranges) and lumen#2560 (midnight datetime bounds)."""

    @pytest.mark.parametrize("backend", _TEMPORAL_BACKENDS, ids=lambda b: b[0])
    @pytest.mark.parametrize(
        "pred,expected_all,expected_date",
        [
            # Single date (whole day)
            (Eq("d", dt.date(2001, 5, 17)), [2, 3, 4], [2]),
            # Closed date range: keeps bare '2001-05-17', midnight, fractional last second, and '2001-05-18'
            (Between("d", dt.date(2001, 5, 17), dt.date(2001, 5, 18), closed="both"), [2, 3, 4, 5], [2, 5]),
            # Half-open and open date ranges
            (Between("d", dt.date(2001, 5, 17), dt.date(2001, 5, 18), closed="left"), [2, 3, 4], [2]),
            (Between("d", dt.date(2001, 5, 17), dt.date(2001, 5, 18), closed="right"), [5], [5]),
            (Between("d", dt.date(2001, 5, 17), dt.date(2001, 5, 19), closed="neither"), [5], [5]),
            # Open-ended date ranges
            (Between("d", dt.date(2001, 5, 18), None), [5, 6], [5, 6]),
            (Between("d", None, dt.date(2001, 5, 17)), [1, 2, 3, 4], [1, 2]),
            # Mixed date start and datetime end
            (Between("d", dt.date(2001, 5, 17), dt.datetime(2001, 5, 17, 12, 0, 0)), [2, 3], [2]),
            # date.max overflow safety
            (Between("d", dt.date(2001, 5, 17), dt.date.max, closed="both"), [2, 3, 4, 5, 6], [2, 5, 6]),
            (Between("d", dt.date.max, None, closed="right"), [], []),
            (Compare("d", "<=", dt.date.max), [1, 2, 3, 4, 5, 6], [1, 2, 5, 6]),
            (Compare("d", ">", dt.date.max), [], []),
        ],
    )
    def test_whole_day_date_bounds(self, backend, pred, expected_all, expected_date):
        expected = expected_date if backend[4] == "date_only" else expected_all
        assert _run_temporal(backend, pred) == expected

    @pytest.mark.parametrize("backend", _TEMPORAL_BACKENDS, ids=lambda b: b[0])
    @pytest.mark.parametrize(
        "pred,expected_all,expected_date",
        [
            # Midnight equality and inequality match bare-date AND 00:00:00 rows
            (Eq("d", dt.datetime(2001, 5, 17, 0, 0)), [2, 3], [2]),
            (Compare("d", "!=", dt.datetime(2001, 5, 17, 0, 0)), [1, 4, 5, 6], [1, 5, 6]),
            (In("d", (dt.datetime(2001, 5, 17, 0, 0), dt.datetime(2001, 5, 18, 0, 0))), [2, 3, 5], [2, 5]),
            (In("d", (dt.datetime(2001, 5, 17, 0, 0),), negated=True), [1, 4, 5, 6], [1, 5, 6]),
            # Ordering comparisons with midnight datetime bounds
            (Compare("d", ">=", dt.datetime(2001, 5, 17, 0, 0)), [2, 3, 4, 5, 6], [2, 5, 6]),
            (Compare("d", "<", dt.datetime(2001, 5, 17, 0, 0)), [1], [1]),
            (Compare("d", "<=", dt.datetime(2001, 5, 17, 0, 0)), [1, 2, 3], [1, 2]),
            (Compare("d", ">", dt.datetime(2001, 5, 17, 0, 0)), [4, 5, 6], [5, 6]),
            # Between with midnight datetime bounds under all 4 closed modes
            (Between("d", dt.datetime(2001, 5, 17, 0, 0), dt.datetime(2001, 5, 18, 0, 0), closed="both"), [2, 3, 4, 5], [2, 5]),
            (Between("d", dt.datetime(2001, 5, 17, 0, 0), dt.datetime(2001, 5, 18, 0, 0), closed="left"), [2, 3, 4], [2]),
            (Between("d", dt.datetime(2001, 5, 17, 0, 0), dt.datetime(2001, 5, 18, 0, 0), closed="right"), [4, 5], [5]),
            (Between("d", dt.datetime(2001, 5, 17, 0, 0), dt.datetime(2001, 5, 18, 0, 0), closed="neither"), [4], []),
        ],
    )
    def test_midnight_datetime_bounds(self, backend, pred, expected_all, expected_date):
        expected = expected_date if backend[4] == "date_only" else expected_all
        assert _run_temporal(backend, pred) == expected

    def test_non_midnight_tz_aware_and_sub_microsecond_datetimes_left_alone(self):
        assert (
            predicate_to_sql(Eq("d", dt.datetime(2001, 5, 17, 8, 30, 0)), dialect="sqlite")
            == "\"d\" = '2001-05-17 08:30:00'"
        )
        # Timezone-aware midnight must NOT be rewritten to a bare date
        tz_mid = dt.datetime(2001, 5, 17, 0, 0, tzinfo=dt.UTC)
        assert predicate_to_sql(Eq("d", tz_mid), dialect="postgres") == "\"d\" = '2001-05-17 00:00:00+00:00'"
        assert predicate_to_sql(Compare("d", ">=", tz_mid), dialect="postgres") == "\"d\" >= '2001-05-17 00:00:00+00:00'"

        # Sub-microsecond pandas Timestamp and numpy datetime64 must NOT be rewritten as midnight
        ns_ts = pd.Timestamp("2001-05-17 00:00:00.000000500")
        assert predicate_to_sql(Eq("d", ns_ts), dialect="sqlite") == "\"d\" = '2001-05-17 00:00:00.000000500'"
        ns_np = np.datetime64("2001-05-17T00:00:00.000000500")
        assert predicate_to_sql(Compare("d", ">=", ns_np), dialect="sqlite") == "\"d\" >= '2001-05-17 00:00:00.000000500'"

    @pytest.mark.parametrize("backend", _TEMPORAL_BACKENDS, ids=lambda b: b[0])
    def test_legacy_lumen_conditions_for_dates_and_midnights(self, backend):
        for cond, expected_all, expected_date in [
            (dt.date(2001, 5, 17), [2, 3, 4], [2]),
            ((dt.date(2001, 5, 17), dt.date(2001, 5, 18)), [2, 3, 4, 5], [2, 5]),
            (slice(dt.date(2001, 5, 17), dt.date(2001, 5, 18)), [2, 3, 4, 5], [2, 5]),
            (Range(dt.date(2001, 5, 17), dt.date(2001, 5, 18), closed="left"), [2, 3, 4], [2]),
            ([Range(dt.date(2001, 5, 17), dt.date(2001, 5, 17)), (dt.date(2001, 5, 19), None)], [2, 3, 4, 6], [2, 6]),
            (pd.Timestamp("2001-05-17 00:00:00"), [2, 3], [2]),
            (np.datetime64("2001-05-17T00:00:00"), [2, 3], [2]),
            ([dt.datetime(2001, 5, 17, 0, 0), None], [2, 3], [2]),
        ]:
            pred = from_lumen_condition("d", cond)
            assert pred is not None
            expected = expected_date if backend[4] == "date_only" else expected_all
            assert _run_temporal(backend, pred) == expected




class TestPreAggregationAndGrainPushdown:
    def test_extract_truncated_column_recognizes_all_grains(self):
        import sqlglot
        for dialect, expr_sql, expected in [
            ("duckdb", "DATE_TRUNC('week', online_date)", "online_date"),
            ("duckdb", "DATE_TRUNC('month', CAST(ts AS TIMESTAMP))", "ts"),
            ("postgres", "DATE_TRUNC('quarter', created_at)", "created_at"),
            ("sqlite", "DATE(online_date, 'start of month')", "online_date"),
            ("sqlite", "DATE(online_date, 'weekday 0', '-6 days')", "online_date"),
            ("sqlite", "STRFTIME('%Y-%m-%d %H:00:00', online_date)", "online_date"),
        ]:
            col = extract_truncated_column(sqlglot.parse_one(expr_sql, read=dialect))
            assert col is not None and col.name == expected

    def test_grouping_column_pushes_below_group_by(self):
        sql = "SELECT state, SUM(mw) AS total_mw FROM turbines GROUP BY state"
        rewritten, unapplied = push_predicates_into_sql(sql, [Eq("state", "TX")], dialect="duckdb")
        assert unapplied == []
        # Must sit in WHERE before GROUP BY, not wrapped in an outer subquery
        assert rewritten.upper().index("WHERE") < rewritten.upper().index("GROUP BY")
        assert "_lumen_filtered" not in rewritten

    def test_aggregate_measure_filters_post_aggregation(self):
        sql = "SELECT state, SUM(mw) AS total_mw FROM turbines GROUP BY state"
        rewritten, unapplied = push_predicates_into_sql(sql, [Compare("total_mw", ">", 100)], dialect="duckdb")
        assert unapplied == []
        assert "_lumen_filtered" in rewritten
        assert '"total_mw" > 100' in rewritten

    def test_unprojected_column_blocked_past_aggregation_returns_unapplied(self):
        sql = "SELECT state, SUM(mw) AS total_mw FROM turbines GROUP BY state"
        rewritten, unapplied = push_predicates_into_sql(sql, [Eq("year", 2020)], dialect="duckdb")
        assert len(unapplied) == 1
        assert unapplied[0][0] == Eq("year", 2020)
        assert "aggregation" in unapplied[0][1]
        assert "2020" not in rewritten

    @pytest.mark.parametrize("sql, column, value, ids", [
        ("SELECT o.*, c.region FROM orders o JOIN customers c ON o.customer_id = c.customer_id", "customer_id", 10, [1, 2]),
        ("SELECT o.* FROM orders o, customers c WHERE o.customer_id = c.customer_id", "customer_id", 10, [1, 2]),
        ("FROM orders o JOIN customers c ON o.customer_id = c.customer_id SELECT o.*", "customer_id", 10, [1, 2]),
        ("SELECT o.* FROM (orders o JOIN customers c ON o.customer_id = c.customer_id)", "customer_id", 10, [1, 2]),
        ("SELECT * EXCLUDE (status), TRIM(status) AS status FROM orders", "status", "paid", [1, 2]),
        ("SELECT order_id, TRIM(status) AS status FROM orders", "status", "paid", [1, 2]),
        ("SELECT order_id, TRIM(status) AS Status FROM orders", "status", "paid", [1, 2]),
        ("SELECT *, customer_id AS order_id FROM orders", "order_id", 1, [1]),
        ("SELECT *, order_id % 2 AS customer_id FROM orders", "customer_id", 10, [1, 2]),
        ("SELECT order_id, TRIM(status) AS status FROM orders", "Status", "paid", [1, 2]),
        ("SELECT o.order_id, o.customer_id FROM orders o JOIN customers c ON o.customer_id = c.customer_id", "customer_id", 10, [1, 2]),
        ("SELECT * REPLACE (TRIM(status) AS status) FROM orders", "status", "paid", [1, 2]),
        ("SELECT o.* REPLACE (TRIM(status) AS Status) FROM orders o", "status", "paid", [1, 2]),
        ("SELECT * REPLACE (TRIM(status) AS status) FROM orders", "STATUS", "paid", [1, 2]),
        ("SELECT * RENAME (customer_id AS order_id, order_id AS customer_id) FROM orders", "customer_id", 3, [20]),
    ])
    @pytest.mark.parametrize("dimension", [None, str, exp.column])
    def test_output_column_filters_the_result_not_a_source_column(self, sql, column, value, ids, dimension):
        con = pytest.importorskip("duckdb").connect(":memory:")
        con.execute("CREATE TABLE orders AS FROM (VALUES (1, 10, 'paid'), (2, 10, 'paid '), (3, 20, 'open')) t(order_id, customer_id, status)")
        con.execute("CREATE TABLE customers AS FROM (VALUES (10, 'EU'), (20, 'US')) t(customer_id, region)")
        rewritten, unapplied = push_predicates_into_sql(
            sql, [Eq("dim" if dimension else column, value)], dialect="duckdb",
            pre_aggregation_columns=dimension and {"dim": dimension(column)},
        )
        assert unapplied == []
        assert sorted(con.execute(rewritten).df()["order_id"]) == ids

    @pytest.mark.parametrize("sql", [
        "SELECT * FROM customers",
        "SELECT region FROM customers",
        "SELECT * REPLACE (TRIM(status) AS status) FROM customers",
        "SELECT * FROM (SELECT o.*, c.region FROM orders o JOIN customers c ON o.customer_id = c.customer_id)",
    ])
    @pytest.mark.parametrize("pre", [None, {"dim": "region"}])
    def test_star_still_pushes_a_column_it_leaves_alone(self, sql, pre):
        rewritten, unapplied = push_predicates_into_sql(
            sql, [Eq("dim" if pre else "region", "EU")], dialect="duckdb", pre_aggregation_columns=pre
        )
        assert unapplied == []
        assert "_lumen_filtered" not in rewritten

    @pytest.mark.parametrize("columns", ["o.*", "o.region"])
    def test_dimension_of_a_joined_table_is_pushed_into_the_join(self, columns):
        sql = f"SELECT {columns} FROM orders o JOIN customers c ON o.customer_id = c.customer_id"
        dimensions = {"area": exp.column("region", table="c")}
        rewritten, _ = push_predicates_into_sql(
            sql, [Eq("area", "EU")], dialect="duckdb", pre_aggregation_columns=dimensions
        )
        assert rewritten.endswith("ON o.customer_id = c.customer_id WHERE c.region = 'EU'")

    def test_bucket_beside_the_star_column_it_is_named_like_filters_that_column(self):
        con = pytest.importorskip("duckdb").connect(":memory:")
        sql = (
            "SELECT *, DATE_TRUNC('month', day) AS day "
            "FROM (VALUES (1, DATE '2025-01-05'), (2, DATE '2025-01-20')) t(id, day)"
        )
        rewritten = apply_predicates_to_sql(sql, [Eq("day", dt.date(2025, 1, 5))], dialect="duckdb")
        assert list(con.execute(rewritten).df()["id"]) == [1]

    def test_lateral_view_column_filters_the_result(self):
        sql = "SELECT * FROM t LATERAL VIEW EXPLODE(x) y AS id"
        assert "_lumen_filtered" in apply_predicates_to_sql(sql, [Eq("id", 1)], dialect="spark")

    def test_cte_query_lifts_with_clause_when_wrapping_post_aggregation(self):
        cte_sql = "WITH base AS (SELECT state, mw FROM turbines) SELECT state, SUM(mw) AS total_mw FROM base GROUP BY state"
        rewritten, unapplied = push_predicates_into_sql(
            cte_sql, [Compare("total_mw", ">", 100)], dialect="postgres"
        )
        assert unapplied == []
        # WITH must be lifted to top level (Postgres/Snowflake/T-SQL reject WITH inside derived tables)
        assert rewritten.upper().startswith("WITH ")
        assert "(WITH " not in rewritten.upper()
        assert '"total_mw" > 100' in rewritten

    def test_weekly_bucket_predicates_filter_whole_buckets_below_group_by(self):
        # 2025-01-01 is a Wednesday, so its week starts on Monday 2024-12-30 and
        # the buckets are 2024-12-30 (10 + 20), 2025-01-06 (30) and 2025-01-13 (40).
        rows = [
            ("2025-01-01", 10.0),
            ("2025-01-03", 20.0),
            ("2025-01-08", 30.0),
            ("2025-01-15", 40.0),
        ]
        cases = [
            (Between("online", dt.date(2024, 12, 30), dt.date(2025, 1, 13)), 100.0),
            (Between("online", dt.date(2024, 12, 30), dt.date(2024, 12, 30)), 30.0),
            (Eq("online", dt.date(2024, 12, 30)), 30.0),
            # Bounds inside a bucket keep only the buckets that start within them
            (Between("online", dt.date(2025, 1, 2), dt.date(2025, 1, 10)), 30.0),
            (Compare("online", ">=", dt.date(2025, 1, 6)), 70.0),
        ]

        def check(sql, dialect, execute):
            for pred, expected in cases:
                pushed, unapplied = push_predicates_into_sql(sql, [pred], dialect=dialect)
                assert unapplied == []
                assert "_lumen_filtered" not in pushed
                assert pushed.upper().index("WHERE") < pushed.upper().index("GROUP BY")
                assert execute(pushed) == expected, f"{dialect} {pred}: {pushed}"

        with closing(sqlite3.connect(":memory:")) as scon:
            scon.execute("CREATE TABLE t (online_date TEXT, mw REAL)")
            scon.executemany("INSERT INTO t VALUES (?, ?)", rows)
            check(
                "SELECT DATE(online_date, 'weekday 0', '-6 days') AS online, SUM(mw) AS total FROM t GROUP BY 1",
                "sqlite", lambda q: sum(r[1] for r in scon.execute(q).fetchall()),
            )

        if duckdb is None:
            return
        dcon = duckdb.connect(":memory:")
        dcon.execute("CREATE TABLE t (online_date DATE, mw DOUBLE)")
        dcon.executemany("INSERT INTO t VALUES (?, ?)", rows)
        check(
            "SELECT DATE_TRUNC('week', online_date) AS online, SUM(mw) AS total FROM t GROUP BY 1",
            "duckdb", lambda q: dcon.execute(q).df()["total"].sum(),
        )


class TestConversionsAndCoercion:
    def test_from_flowdash_predicate_all_ops(self):
        assert from_flowdash_predicate(Predicate("x", "eq", 5)) == Eq("x", 5)
        assert from_flowdash_predicate(Predicate("x", "ne", 5)) == Compare("x", "!=", 5)
        assert from_flowdash_predicate(Predicate("x", "lt", 5)) == Compare("x", "<", 5)
        assert from_flowdash_predicate(Predicate("x", "le", 5)) == Compare("x", "<=", 5)
        assert from_flowdash_predicate(Predicate("x", "gt", 5)) == Compare("x", ">", 5)
        assert from_flowdash_predicate(Predicate("x", "ge", 5)) == Compare("x", ">=", 5)
        assert from_flowdash_predicate(Predicate("x", "in", ("A", "B"))) == In("x", ("A", "B"))
        assert from_flowdash_predicate(Predicate("x", "not_in", ("Z",))) == In("x", ("Z",), negated=True)
        assert from_flowdash_predicate(Predicate("x", "range", (1, 10), closed="left")) == Between("x", 1, 10, closed="left")
        assert from_flowdash_predicate(Predicate("x", "is_null")) == IsNull("x", negated=False)
        assert from_flowdash_predicate(Predicate("x", "is_not_null")) == IsNull("x", negated=True)
        assert from_flowdash_predicate(Predicate("x", "contains", "abc")) == Contains("x", "abc")

    def test_coercion_errors(self):
        with pytest.raises(PredicateError, match="not one"):
            coerce_predicate(Eq("year", "not-a-number"), "integer")
        with pytest.raises(PredicateError, match="no range"):
            coerce_predicate(Between("active", False, True), "boolean")
        with pytest.raises(PredicateError, match="cannot compare"):
            coerce_predicate(Between("state", 1, 10), "string")
        with pytest.raises(PredicateError, match="searched as text"):
            coerce_predicate(Contains("year", "20"), "integer")
        with pytest.raises(PredicateError, match="gridded"):
            coerce_predicate(Eq("year", 2020, nearest=True), "integer", allow_nearest=False)
        with pytest.raises(PredicateError, match="NUL"):
            coerce_predicate(Eq("state", "TX\x00"), "string")

    def test_from_lumen_condition_legacy_inputs(self):
        assert from_lumen_condition("a", None) == IsNull("a")
        assert from_lumen_condition("a", np.bool_(True)) == Eq("a", True, column_type="boolean")
        assert from_lumen_condition("d", dt.date(2025, 1, 2)) == Between("d", dt.date(2025, 1, 2), dt.date(2025, 1, 2))
        assert from_lumen_condition("x", (1, 5)) == Between("x", 1, 5, closed="both")
        assert from_lumen_condition("x", slice(1, 5)) == Between("x", 1, 5, closed="both")
        assert from_lumen_condition("x", Range(1, 5, closed="left")) == Between("x", 1, 5, closed="left")
        assert from_lumen_condition("x", (None, None)) is None
        assert from_lumen_condition("x", []) is None
        assert from_lumen_condition("x", [(1, 2), Range(4, 5, closed="right")]) == Or((
            Between("x", 1, 2, closed="both"),
            Between("x", 4, 5, closed="right"),
        ))
        assert from_lumen_condition("ts", np.datetime64("NaT", "ns")) == In("ts", ())

    def test_normalize_column_type_detects_sqlite_iso_text_dates(self):
        schema = {"type": "string", "enum": ["2025-01-01", "2025-01-02 12:00:00"]}
        assert normalize_column_type(schema, dialect="sqlite") == "text_date"
        assert normalize_column_type({"type": "string", "enum": ["TX", "OK"]}, dialect="sqlite") == "string"
        assert normalize_column_type("DECIMAL(10, 2)") == "number"
        assert normalize_column_type("TIMESTAMPTZ", dialect="duckdb") == "timestamp"
