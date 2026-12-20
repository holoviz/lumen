"""Tests for lumen.data.stats: tiered statistics, caching and rendering."""
import asyncio
import contextlib
import json
import math
import operator
import os
import sqlite3
import sys
import threading
import time
import types
import uuid
import warnings

from concurrent.futures import (
    Future, ThreadPoolExecutor, TimeoutError as FutureTimeout,
)
from contextlib import closing
from pathlib import Path
from typing import NamedTuple
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import param
import pytest
import sqlglot

pytest.importorskip("duckdb")

from lumen.config import SOURCE_TABLE_SEPARATOR
from lumen.data import stats as stats_module
from lumen.data.catalog import Metaset, TableCatalogEntry, get_metaset
from lumen.data.stats import (
    ESTIMATED, EXACT, SAMPLED, SCHEMA, TYPES_ONLY, BigQueryStatsAdapter,
    ColumnStats, DuckDBStatsAdapter, SnowflakeStatsAdapter,
    SQLAlchemyStatsAdapter, StatementTimeout, StatsAdapter, TableProfiler,
    TableStats, TableStatsStore, _binding, _format_count, _parse_pg_array,
    _quote_qualified, _run_abandonable, _Unkeyable, column_kind, format_number,
    format_value, render_column, render_stats_header,
)
from lumen.sources.duckdb import DuckDBSource
from lumen.tests.threads import collect
from lumen.transforms.sql import SQLSelectFrom

try:
    from lumen.sources.sqlalchemy import SQLAlchemySource
except ImportError:
    SQLAlchemySource = None

SEP = SOURCE_TABLE_SEPARATOR
needs_sqlalchemy = pytest.mark.skipif(SQLAlchemySource is None, reason="sqlalchemy not installed")


@pytest.fixture
def duckdb_source():
    source = DuckDBSource(uri=":memory:")
    conn = source._connection
    conn.execute("CREATE TABLE customers (id INTEGER PRIMARY KEY, name VARCHAR, region VARCHAR)")
    conn.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(id), amount DOUBLE, status VARCHAR, note VARCHAR)")
    conn.execute("INSERT INTO customers VALUES (1, 'Ada', 'east'), (2, 'Bo', 'east'), (3, 'Cy', 'west')")
    conn.execute("""
        INSERT INTO orders VALUES
        (10, 1, 12.5, 'paid', NULL), (11, 1, 7.25, 'paid', 'gift'),
        (12, 2, 100.0, 'cancelled', NULL), (13, 3, 0.001234, 'paid', 'late')
    """)
    source.tables = {"customers": "SELECT * FROM customers", "orders": "SELECT * FROM orders"}
    yield source
    source.close()


@pytest.fixture
def sqlite_path(tmp_path):
    path = tmp_path / "shop.sqlite"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute('CREATE TABLE "order" (order_id INTEGER PRIMARY KEY, account_id INTEGER REFERENCES account(account_id), k_symbol TEXT, day DATE)')
        conn.execute("CREATE TABLE account (account_id INTEGER PRIMARY KEY, frequency TEXT)")
        conn.executemany('INSERT INTO "order" VALUES (?, ?, ?, ?)', [
            (i, i % 5, ["SIPO", "", "UVER", None][i % 4], f"2020-01-{1 + i % 28:02d}") for i in range(1, 2001)
        ])
        conn.executemany("INSERT INTO account VALUES (?, ?)", [(i, "MONTHLY") for i in range(5)])
    return path


def _sqlite_source(path):
    return SQLAlchemySource(url=f"sqlite:///{path}", tables=["order", "account"])


# ---------------------------------------------------------------
# Profiling tiers
# ---------------------------------------------------------------

class TestExactTier:

    def test_duckdb_types_keys_and_ranges(self, duckdb_source):
        stats = TableProfiler().profile(duckdb_source, "orders")
        assert stats.method == EXACT
        assert (stats.rows, stats.rows_exact) == (4, True)
        by_name = {c.name: c for c in stats.columns}
        assert by_name["id"].type == "INTEGER" and by_name["id"].primary_key
        assert by_name["customer_id"].references == "customers.id"
        assert (by_name["amount"].min, by_name["amount"].max) == (0.001234, 100.0)
        assert by_name["status"].values == [["paid", 3], ["cancelled", 1]]
        assert by_name["status"].values_complete
        assert by_name["note"].nulls == 0.5

    def test_sqlite_reserved_table_name_and_inspector_keys(self, sqlite_path):
        pytest.importorskip("sqlalchemy")
        stats = TableProfiler().profile(_sqlite_source(sqlite_path), "order")
        assert stats.method == EXACT and stats.rows == 2000
        by_name = {c.name: c for c in stats.columns}
        assert by_name["order_id"].primary_key
        assert by_name["account_id"].references == "account.account_id"
        assert by_name["day"].kind == "temporal"
        assert (by_name["day"].min, by_name["day"].max) == ("2020-01-01", "2020-01-28")
        # Empty strings are real values and must survive as such.
        assert ["", 500] in by_name["k_symbol"].values
        assert by_name["k_symbol"].nulls == 0.25

    def test_integer_ranges_stay_integers(self, duckdb_source):
        stats = TableProfiler().profile(duckdb_source, "orders")
        col = stats.column("customer_id")
        assert (col.min, col.max) == (1, 3)
        assert isinstance(col.min, int)


class TestSampledTier:

    @pytest.fixture
    def big_source(self):
        source = DuckDBSource(uri=":memory:")
        source._connection.execute(
            "CREATE TABLE big AS SELECT i AS id, CASE WHEN i % 10 = 0 THEN 'rare' ELSE 'common' END AS kind "
            "FROM range(50000) t(i)"
        )
        source.tables = {"big": "SELECT * FROM big"}
        yield source
        source.close()

    def test_large_table_is_sampled_and_labelled(self, big_source):
        profiler = TableProfiler(exact_row_limit=1000, sample_rows=500)
        stats = profiler.profile(big_source, "big")
        assert stats.method == SAMPLED
        assert (stats.rows, stats.rows_exact) == (50000, True)
        assert 0 < stats.sample_size <= 500
        assert "stats from a" in render_stats_header(stats)
        # Local engines recount low-cardinality columns exactly after sampling.
        assert stats.column("kind").values == [["common", 45000], ["rare", 5000]]

    def test_sample_is_deterministic(self, big_source):
        profiler = TableProfiler(exact_row_limit=1000, sample_rows=500)
        first = profiler.profile(big_source, "big")
        second = profiler.profile(big_source, "big")
        assert first.column("id").min == second.column("id").min
        assert first.sample_size == second.sample_size

    def test_sqlite_hash_sample_is_deterministic(self, sqlite_path):
        pytest.importorskip("sqlalchemy")
        source = _sqlite_source(sqlite_path)
        profiler = TableProfiler(exact_row_limit=100, sample_rows=50)
        first = profiler.profile(source, "order")
        second = profiler.profile(source, "order")
        assert first.method == SAMPLED
        assert first.to_dict() | {"computed_at": 0} == second.to_dict() | {"computed_at": 0}


class TestLimits:

    def test_exhausted_budget_keeps_names_and_types(self, duckdb_source):
        store = TableStatsStore(cache_dir=None, budget_seconds=0)
        stats = store.compute(duckdb_source, "orders")
        assert stats.method == TYPES_ONLY
        assert [c.type for c in stats.columns] == ["INTEGER", "INTEGER", "DOUBLE", "VARCHAR", "VARCHAR"]
        assert stats.column("id").primary_key

    def test_sqlite_statement_timeout_aborts_query(self, sqlite_path):
        pytest.importorskip("sqlalchemy")
        adapter = SQLAlchemyStatsAdapter(_sqlite_source(sqlite_path))
        slow = (
            "WITH RECURSIVE r(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM r) "
            "SELECT COUNT(*) FROM r"
        )
        start = time.monotonic()
        with pytest.raises(StatementTimeout):
            adapter.execute(slow, None, timeout=0.2)
        assert time.monotonic() - start < 5


# ---------------------------------------------------------------
# Engine metadata (mocked engines)
# ---------------------------------------------------------------

def test_parse_pg_array():
    assert _parse_pg_array('{a,"b c",NULL,"NULL"}') == ["a", "b c", "NULL"]
    assert _parse_pg_array('{"x \\"y\\""}') == ['x "y"']
    assert _parse_pg_array(None) == []


class _FakePostgres:
    dialect = "postgresql"
    tables = ["public.events"]
    schema = None
    table_params = {}
    _inspector = None


def test_postgres_pg_stats_fill_estimates():
    adapter = SQLAlchemyStatsAdapter.__new__(SQLAlchemyStatsAdapter)
    adapter.source, adapter.dialect, adapter.local = _FakePostgres(), "postgresql", False
    pg_stats = pd.DataFrame([
        {"attname": "kind", "null_frac": 0.1, "n_distinct": 3.0, "mcv": "{click,view,buy}", "mcf": "{0.6,0.3,0.1}", "hist": None},
        {"attname": "value", "null_frac": 0.0, "n_distinct": -0.5, "mcv": None, "mcf": None, "hist": "{1,5,90}"},
    ])
    columns = [ColumnStats("kind", "text", "string"), ColumnStats("value", "integer", "numeric")]
    with patch.object(SQLAlchemyStatsAdapter, "execute", return_value=pg_stats):
        assert adapter.metadata_stats("public.events", columns, rows=1000, timeout=5)
    kind, value = columns
    assert kind.nulls == 0.1 and kind.values_complete
    assert kind.values == [["click", 0.6], ["view", 0.3], ["buy", 0.1]]
    assert (value.min, value.max, value.distinct) == (1, 90, 500)


class _FakeSnowflake:
    dialect = "snowflake"
    tables = ["EVENTS"]
    table_params = {}
    account = "acct"


def test_snowflake_metadata_served_aggregates():
    adapter = SnowflakeStatsAdapter(_FakeSnowflake())
    result = pd.DataFrame([{"N": 200, "N0": 150, "LO0": 3, "HI0": 9}])
    columns = [ColumnStats("VALUE", "NUMBER", "numeric")]
    with patch.object(SnowflakeStatsAdapter, "execute", return_value=result) as execute:
        assert adapter.metadata_stats("EVENTS", columns, rows=200, timeout=5)
    sql = execute.call_args[0][0]
    # Only aggregates Snowflake answers from micro-partition metadata.
    assert "DISTINCT" not in sql and "GROUP BY" not in sql
    assert (columns[0].nulls, columns[0].min, columns[0].max) == (0.25, 3, 9)
    sample, random = adapter.sample_sql('"EVENTS"', 100, 10_000_000, 42)
    assert "SAMPLE SYSTEM" in sample and "SEED (42)" in sample and random


# ---------------------------------------------------------------
# Store: caching, persistence, background computation
# ---------------------------------------------------------------

class TestStore:

    def test_file_backed_stats_persist_and_invalidate(self, sqlite_path, tmp_path):
        pytest.importorskip("sqlalchemy")
        cache = tmp_path / "cache"
        TableStatsStore(cache_dir=cache).compute(_sqlite_source(sqlite_path), "account")
        [entry] = list(cache.glob("*.json"))
        assert json.loads(entry.read_text())["rows"] == 5

        fresh = TableStatsStore(cache_dir=cache)
        # Disk is only read off the event loop, by compute.
        assert fresh.get(_sqlite_source(sqlite_path), "account") is None
        with patch.object(TableProfiler, "profile", side_effect=AssertionError("recomputed")):
            assert fresh.compute(_sqlite_source(sqlite_path), "account").rows == 5

        with closing(sqlite3.connect(sqlite_path)) as conn, conn:
            conn.execute("INSERT INTO account VALUES (99, 'WEEKLY')")
        assert TableStatsStore(cache_dir=cache).compute(_sqlite_source(sqlite_path), "account").rows == 6
        # The in-memory entry is revalidated too, since SQLite is local.
        assert fresh.get(_sqlite_source(sqlite_path), "account") is None

    def test_persisted_entry_rejected_when_columns_change(self, sqlite_path, tmp_path):
        pytest.importorskip("sqlalchemy")
        cache = tmp_path / "cache"
        TableStatsStore(cache_dir=cache).compute(_sqlite_source(sqlite_path), "account")
        store = TableStatsStore(cache_dir=cache)
        with (
            patch.object(SQLAlchemyStatsAdapter, "modified", return_value="unchanged"),
            patch.object(SQLAlchemyStatsAdapter, "columns", return_value=[("account_id", "INTEGER")]),
            patch.object(TableProfiler, "profile", side_effect=AssertionError("recomputed")),
            pytest.raises(AssertionError, match="recomputed"),
        ):
            store.compute(_sqlite_source(sqlite_path), "account")

    @pytest.mark.skipif(sys.platform == "win32", reason="Windows ignores POSIX mode bits; the profile ACL applies")
    def test_persisted_files_are_private(self, sqlite_path, tmp_path):
        pytest.importorskip("sqlalchemy")
        cache = tmp_path / "cache"
        TableStatsStore(cache_dir=cache).compute(_sqlite_source(sqlite_path), "account")
        [entry] = list(cache.glob("*.json"))
        assert entry.stat().st_mode & 0o077 == 0
        assert cache.stat().st_mode & 0o077 == 0

    def test_in_memory_sources_are_not_persisted(self, duckdb_source, tmp_path):
        TableStatsStore(cache_dir=tmp_path).compute(duckdb_source, "orders")
        assert not list(tmp_path.glob("*.json"))

    def test_derived_sources_share_cached_stats(self, duckdb_source):
        store = TableStatsStore(cache_dir=None)
        stats = store.compute(duckdb_source, "orders")
        derived = duckdb_source.create_sql_expr_source({"paid": "SELECT * FROM orders WHERE status = 'paid'"})
        assert store.get(derived, "orders") is stats

    async def test_ensure_returns_ready_and_keeps_computing(self, duckdb_source, table_stats_store):
        slow = TableProfiler()
        original = slow.profile

        def delayed(*args, **kwargs):
            time.sleep(0.5)
            return original(*args, **kwargs)

        table_stats_store.profiler = slow
        with patch.object(slow, "profile", side_effect=delayed):
            assert await table_stats_store.ensure(duckdb_source, ["orders"], timeout=0.01) == {}
            result = await table_stats_store.ensure(duckdb_source, ["orders"], timeout=5)
        assert result["orders"].rows == 4

    async def test_schedule_without_loop_is_noop(self, duckdb_source):
        assert await asyncio.to_thread(TableStatsStore(cache_dir=None).schedule, duckdb_source, ["orders"]) == []

    def test_a_loop_closed_before_the_task_finishes_raises_nothing(self, duckdb_source):
        """A short-lived loop, e.g. one a script ran while building the UI, leaves
        a started task behind that Python closes later, outside any loop."""
        store = TableStatsStore(cache_dir=None)

        async def start():
            store.schedule(duckdb_source, ["orders"])
            await asyncio.sleep(0)  # the task starts and waits for a slot

        raised = []
        # Garbage from earlier tests, e.g. their SQLite connections, is not this task's
        assert collect(), "another thread kept collecting for 5 s"
        loop = asyncio.new_event_loop()
        with patch("sys.unraisablehook", lambda unraisable: raised.append(unraisable.exc_value)):
            with patch.object(store, "_async_slot", return_value=asyncio.Semaphore(0)):
                loop.run_until_complete(start())
            loop.close()
            store._tasks.clear()
            # Collected once nothing holds the task, outside any loop
            assert collect(), "another thread kept collecting for 5 s"
        assert not raised


# ---------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------

class TestRendering:

    @pytest.mark.parametrize("value, expected", [
        (3, "3"), (3.0, "3"), (0.001234, "0.001234"), (0.00176056338, "0.00176056"),
        (1234567.891, "1234567.891"), (1e-7, "1e-07"), (-124.28481, "-124.28481"),
    ])
    def test_format_number(self, value, expected):
        assert format_number(value) == expected

    @pytest.mark.parametrize("value, expected", [
        ("N", "N"), ("Unified School District", "Unified School District"),
        ("", "''"), ("a,b", "'a,b'"), ("O'Hare", "'O''Hare'"), (" x", "' x'"),
        ("NULL", "'NULL'"), (None, "NULL"),
    ])
    def test_format_value_quotes_only_when_ambiguous(self, value, expected):
        assert format_value(value) == expected

    def test_render_column_variants(self):
        stats = TableStats("t", rows=100, rows_exact=True, method=EXACT)
        enum = ColumnStats("Virtual", "TEXT", "string", nulls=0.39,
                           values=[["N", 50], ["P", 10], ["F", 1]], values_complete=True, distinct=3)
        assert render_column(enum, stats) == "Virtual TEXT {N:50, P:10, F:1} nulls 39%"
        ranged = ColumnStats("Avg Math", "INTEGER", "numeric", nulls=0.0, min=289, max=699, distinct=40)
        assert render_column(ranged, stats) == '"Avg Math" INTEGER 289..699'
        key = ColumnStats("id", "INTEGER", "numeric", nulls=0.0, min=1, max=100, distinct=100, primary_key=True)
        assert render_column(key, stats) == "id INTEGER PK 1..100"
        text = ColumnStats("code", "TEXT", "string", nulls=0.0, distinct=100, examples=["0110017"])
        assert render_column(text, stats, "School code") == "code TEXT unique e.g. '0110017' -- School code"
        empty = ColumnStats("gone", "TEXT", "string", nulls=1.0)
        assert render_column(empty, stats) == "gone TEXT all NULL"
        assert render_column(enum, stats, detail="types") == "Virtual TEXT"

    def test_sampled_values_render_as_shares(self):
        stats = TableStats("t", rows=None, rows_at_least=1_000_000, method=SAMPLED, sample_size=10000)
        col = ColumnStats("type", "TEXT", "string", values=[["VYDAJ", 0.6254], ["VYBER", 0.004]])
        assert render_column(col, stats) == "type TEXT {VYDAJ:63%, VYBER:<1%, ...}"
        assert render_stats_header(stats) == "over 1000000 rows; stats from a 10000-row sample"

    def test_full_sampled_share_renders_as_percent(self):
        assert _format_count(1.0) == ":100%"
        assert _format_count(5) == ":5"

    def test_first_rows_and_lower_bound_headers(self):
        stats = TableStats("t", rows=None, rows_at_least=500, method=SAMPLED, sample_size=50, sample_random=False)
        assert render_stats_header(stats) == "over 500 rows; stats from the first 50 rows"

    def test_estimated_header(self):
        assert render_stats_header(TableStats("t", rows=5_000_000, method=ESTIMATED)) == "~5000000 rows; engine-estimated stats"

    def test_column_kind(self):
        assert [column_kind(t) for t in ("VARCHAR(20)", "DECIMAL(10,2)", "TIMESTAMP WITH TIME ZONE", "BOOLEAN", "BLOB", "INTEGER[]", None)] == [
            "string", "numeric", "temporal", "boolean", "other", "other", "other"
        ]

    def test_legacy_schema_adapter(self):
        stats = TableStats.from_json_schema("t", {
            "__len__": 3, "x": {"type": "integer", "inclusiveMinimum": 1, "inclusiveMaximum": 3},
            "c": {"type": "string", "enum": ["a", "b", "..."]},
        })
        assert stats.method == SCHEMA and stats.rows == 3
        assert render_column(stats.column("c"), stats) == "c VARCHAR {a, b, ...}"


# ---------------------------------------------------------------
# Metaset integration
# ---------------------------------------------------------------

class TestMetasetIntegration:

    async def test_get_metaset_renders_stats_deterministically(self, duckdb_source):
        first = (await get_metaset([duckdb_source], ["customers", "orders"])).compact_context()
        second = (await get_metaset([duckdb_source], ["customers", "orders"])).compact_context()
        assert first == second
        assert "orders (4 rows)\n  id INTEGER PK 10..13\n" in first
        assert "  customer_id INTEGER -> customers.id 1..3" in first
        assert "  status VARCHAR {paid:3, cancelled:1}" in first
        assert ".nan" not in first

    async def test_token_budget_degrades_to_types_then_names(self, duckdb_source):
        metaset = await get_metaset([duckdb_source], ["customers", "orders"])
        full = metaset.compact_context()
        tight = metaset.compact_context(max_tokens=60)
        assert len(tight) < len(full)
        assert "load_table_schemas" in tight
        # Every table still appears in some form.
        assert "customers" in tight and "orders" in tight

    async def test_ensure_stats_fills_catalog_metaset(self, duckdb_source):
        slug = f"{duckdb_source.name}{SEP}orders"
        metaset = Metaset(query=None, catalog={slug: TableCatalogEntry(slug, 1, [], source=duckdb_source)})
        assert metaset.compact_context() == "orders"
        await metaset.ensure_stats()
        assert "status VARCHAR {paid:3, cancelled:1}" in metaset.compact_context()


# ---------------------------------------------------------------
# Review fixes
# ---------------------------------------------------------------

class TestEphemeralIdentity:

    def test_freed_in_memory_sources_never_share_stats(self):
        store = TableStatsStore(cache_dir=None)
        seen = set()
        for i in range(8):
            source = DuckDBSource.from_df(tables={"data": pd.DataFrame({"secret": [f"user{i}"] * 3})})
            values = store.compute(source, "data").column("secret").values
            assert values == [[f"user{i}", 3]]
            seen.add(store._identity(source, store._adapter(source)))
            source.close()
            del source
            assert collect(), "another thread kept collecting for 5 s"
        assert len(seen) == 8
        # Entries of collected connections are dropped with them.
        assert not store._memory and not store._budgets

    def test_replaced_table_is_profiled_again(self, duckdb_source):
        store = TableStatsStore(cache_dir=None)
        assert store.compute(duckdb_source, "orders").rows == 4
        duckdb_source._connection.execute("CREATE OR REPLACE TABLE orders AS SELECT 1 AS id, 'paid' AS status")
        assert store.get(duckdb_source, "orders") is None
        assert store.compute(duckdb_source, "orders").rows == 1

    def test_derived_expression_tracks_parent_table(self, duckdb_source):
        store = TableStatsStore(cache_dir=None)
        derived = duckdb_source.create_sql_expr_source({"paid": "SELECT * FROM orders WHERE status = 'paid'"})
        assert store.compute(derived, "paid").rows == 3
        duckdb_source._connection.execute("INSERT INTO orders VALUES (14, 2, 1.0, 'paid', NULL)")
        assert store.get(derived, "paid") is None


class TestBackgroundScheduling:

    async def test_queued_tables_do_not_hold_default_executor_threads(self):
        source = DuckDBSource(uri=":memory:")
        tables = [f"t{i}" for i in range(40)]
        for t in tables:
            source._connection.execute(f"CREATE TABLE {t} AS SELECT 1 AS x")
        source.tables = tables
        store = TableStatsStore(cache_dir=None, concurrency=2)
        running, peak = 0, 0
        lock = threading.Lock()
        original = store.profiler.profile

        def slow(*args, **kwargs):
            nonlocal running, peak
            with lock:
                running += 1
                peak = max(peak, running)
            time.sleep(0.2)
            with lock:
                running -= 1
            return original(*args, **kwargs)

        with patch.object(store.profiler, "profile", side_effect=slow):
            futures = store.schedule(source, tables)
            start = time.monotonic()
            await asyncio.to_thread(lambda: None)
            assert time.monotonic() - start < 0.5
            await asyncio.wait(futures, timeout=30)
        assert peak <= 2
        source.close()


class TestStatementTimeouts:

    def test_queued_statement_is_cancelled_not_run_late(self):
        ran = threading.Event()
        release = threading.Event()
        pool = ThreadPoolExecutor(max_workers=1)
        pool.submit(release.wait)
        try:
            with patch("lumen.data.stats._executor", return_value=pool), pytest.raises(StatementTimeout):
                _run_abandonable(ran.set, 0.1)
        finally:
            release.set()
            pool.shutdown(wait=True)
        assert not ran.is_set()

    def test_duckdb_statement_is_interrupted(self, duckdb_source):
        adapter = DuckDBStatsAdapter(duckdb_source)
        start = time.monotonic()
        with pytest.raises(StatementTimeout):
            adapter.execute(
                "SELECT COUNT(*) FROM range(100000000) a, range(100000) b WHERE a.range + b.range < 0",
                None, timeout=0.2,
            )
        assert time.monotonic() - start < 5
        # The connection stays usable.
        assert adapter.execute("SELECT 1 AS one", None, 1)["one"].iloc[0] == 1

    def test_postgres_timeout_uses_set_local_and_is_recognised(self):
        executed = []

        class QueryCanceled(Exception):
            pgcode = "57014"

        conn = MagicMock()
        conn.exec_driver_sql.side_effect = executed.append

        def run(stmt, params):
            executed.append(str(stmt))
            error = Exception("canceling statement due to statement timeout")
            error.orig = QueryCanceled()
            raise error

        conn.execute.side_effect = run
        engine = MagicMock()
        engine.connect.return_value.__enter__.return_value = conn
        adapter = SQLAlchemyStatsAdapter.__new__(SQLAlchemyStatsAdapter)
        adapter.source = types.SimpleNamespace(_engine=engine, _driver_is_async=False)
        adapter.dialect, adapter.local = "postgresql", False
        with pytest.raises(StatementTimeout):
            adapter.execute('SELECT COUNT("a:b") AS n FROM t', None, timeout=5)
        assert executed[0] == "SET LOCAL statement_timeout = 5000"
        assert not any("RESET" in sql for sql in executed)
        # The colon in a quoted identifier is not a bind parameter.
        assert executed[1] == 'SELECT COUNT("a:b") AS n FROM t'


class _FakeSnowflakeConn:

    user = "ANALYST"
    role = "REPORTING"

    def __init__(self):
        self.cursors = []

    def cursor(self):
        cursor = MagicMock()
        cursor.fetch_pandas_all.return_value = pd.DataFrame({"N": [1]})
        self.cursors.append(cursor)
        return cursor


def test_snowflake_uses_own_cursor_with_server_timeout():
    source = _FakeSnowflake()
    source._conn = _FakeSnowflakeConn()
    source._cursor = MagicMock()
    adapter = SnowflakeStatsAdapter(source)
    assert adapter.execute("SELECT 1", None, timeout=4.5)["N"].iloc[0] == 1
    [cursor] = source._conn.cursors
    cursor.execute.assert_called_once_with("SELECT 1", timeout=5)
    cursor.close.assert_called_once()
    source._cursor.execute.assert_not_called()


def test_snowflake_identity_includes_user_and_role():
    source = _FakeSnowflake()
    source._conn = _FakeSnowflakeConn()
    identity = SnowflakeStatsAdapter(source).identity()
    assert "ANALYST" in identity and "REPORTING" in identity


class _QueryJobConfig:
    maximum_bytes_billed = None
    job_timeout_ms = None

    def __init__(self, query_parameters=None, **kwargs):
        self.query_parameters = query_parameters
        self.__dict__.update(kwargs)


class _FakeBigQuery:
    dialect = "bigquery"
    project_id = "my-proj"
    table_params = {}

    def __init__(self, tables):
        self.tables = tables
        self.calls = []

    def _build_query_config(self, params):
        return _QueryJobConfig(query_parameters=params)

    def execute(self, sql, params=None, **kwargs):
        self.calls.append((sql, params, kwargs))
        return pd.DataFrame()

    def get_sql_expr(self, table):
        return self.tables[table] if isinstance(self.tables, dict) else f"SELECT * FROM {table}"


@pytest.fixture
def fake_bigquery_module():
    google = types.ModuleType("google")
    cloud = types.ModuleType("google.cloud")
    bigquery = types.ModuleType("google.cloud.bigquery")
    bigquery.QueryJobConfig = _QueryJobConfig
    google.cloud, cloud.bigquery = cloud, bigquery
    with patch.dict(sys.modules, {"google": google, "google.cloud": cloud, "google.cloud.bigquery": bigquery}):
        yield


class TestBigQuery:

    def test_caps_survive_bound_parameters(self, fake_bigquery_module):
        source = _FakeBigQuery(["my-proj.ds.events"])
        adapter = BigQueryStatsAdapter(source, max_bytes_billed=1000)
        adapter.execute("SELECT @x", {"x": 1}, timeout=2)
        _, params, kwargs = source.calls[0]
        config = kwargs["job_config"]
        assert params is None and config.query_parameters == {"x": 1}
        assert (config.maximum_bytes_billed, config.job_timeout_ms) == (1000, 2000)

    def test_hyphenated_project_is_a_bare_table(self):
        adapter = BigQueryStatsAdapter(_FakeBigQuery(["my-proj.ds.events"]))
        assert adapter.bare_name("my-proj.ds.events") == "my-proj.ds.events"
        relation = adapter.relation("my-proj.ds.events")
        assert relation == "`my-proj`.ds.events"
        sql, random = adapter.sample_sql(relation, 100, 10_000_000, 42)
        assert "TABLESAMPLE SYSTEM" in sql and random

    def test_expression_tables_are_never_scanned_for_a_sample(self):
        source = _FakeBigQuery({"recent": "SELECT * FROM `my-proj.ds.events` WHERE day > '2024-01-01'"})
        adapter = BigQueryStatsAdapter(source)
        assert adapter.sample_sql(adapter.relation("recent"), 100, 10_000_000, 42) == (None, False)

    def test_empty_sample_does_not_fall_back_to_first_rows(self, fake_bigquery_module):
        source = _FakeBigQuery(["my-proj.ds.events"])
        adapter = BigQueryStatsAdapter(source)
        stats = TableStats("my-proj.ds.events", columns=[ColumnStats("x", "INT64", "numeric")])
        TableProfiler(sample_rows=100)._sample(
            adapter, stats, adapter.relation("my-proj.ds.events"), None, MagicMock(timeout=lambda t: t), 10_000_000,
        )
        assert [sql for sql, *_ in source.calls] == [
            "SELECT * FROM `my-proj`.ds.events TABLESAMPLE SYSTEM (0.0015 PERCENT) LIMIT 100"
        ]


class TestQuoting:

    @pytest.mark.parametrize("name, dialect, expected", [
        ("mydb.public.orders", "snowflake", "mydb.public.orders"),
        ("Users", "postgresql", "Users"),
        ("order", "postgresql", '"order"'),
        ("Order", "postgresql", '"order"'),
        ("order", "snowflake", '"ORDER"'),
        ("my-proj.ds.order", "bigquery", "`my-proj`.ds.`order`"),
        ('"Mixed Case".t', "duckdb", '"Mixed Case".t'),
    ])
    def test_quotes_only_what_needs_it(self, name, dialect, expected):
        assert _quote_qualified(name, dialect) == expected

    @pytest.mark.parametrize("dialect, expected", [
        ("mssql", "SELECT TOP 5 * FROM t"),
        ("oracle", "SELECT * FROM t FETCH FIRST 5 ROWS ONLY"),
        ("duckdb", "SELECT * FROM t LIMIT 5"),
    ])
    def test_row_limit_per_dialect(self, dialect, expected):
        adapter = StatsAdapter(types.SimpleNamespace(dialect=dialect))
        assert adapter.limit("SELECT * FROM t", 5) == expected


class TestSampleLabels:

    def test_first_rows_of_an_expression_are_labelled(self, sqlite_path):
        pytest.importorskip("sqlalchemy")
        source = SQLAlchemySource(url=f"sqlite:///{sqlite_path}", tables={"o": 'SELECT order_id, k_symbol FROM "order"'})
        stats = TableProfiler(exact_row_limit=100, sample_rows=50).profile(source, "o")
        assert stats.method == SAMPLED and not stats.sample_random
        assert render_stats_header(stats).endswith("stats from the first 50 rows")

    def test_parquet_row_count_is_exact(self, tmp_path):
        path = tmp_path / "data.parquet"
        pd.DataFrame({"x": range(10)}).to_parquet(path)
        source = DuckDBSource(uri=":memory:", tables={"data": f"SELECT * FROM read_parquet('{path}')"})
        stats = TableProfiler().profile(source, "data")
        assert (stats.rows, stats.rows_exact) == (10, True)
        assert render_stats_header(stats) == "10 rows"
        source.close()


class TestStoreLifetime:

    def test_budget_resets_after_window(self, duckdb_source):
        store = TableStatsStore(cache_dir=None, budget_seconds=0, budget_window=0.05)
        assert store.compute(duckdb_source, "orders").method == TYPES_ONLY
        store.budget_seconds = 300
        time.sleep(0.1)
        # Types-only results are retried, and the new window has budget.
        store.retry_after = 0
        assert store.compute(duckdb_source, "orders").method == EXACT

    def test_types_only_results_are_retried(self, duckdb_source):
        store = TableStatsStore(cache_dir=None, budget_seconds=0, retry_after=3600)
        assert store.compute(duckdb_source, "orders").method == TYPES_ONLY
        store.budget_seconds = None
        store._budgets.clear()
        assert store.compute(duckdb_source, "orders").method == TYPES_ONLY
        store.retry_after = 0
        assert store.compute(duckdb_source, "orders").method == EXACT

    def test_memory_is_bounded(self, duckdb_source):
        store = TableStatsStore(cache_dir=None, max_entries=1)
        store.compute(duckdb_source, "orders")
        store.compute(duckdb_source, "customers")
        assert len(store._memory) == 1
        assert store.get(duckdb_source, "customers") is not None


class TestMetasetFixes:

    async def test_get_metaset_wait_is_bounded(self, duckdb_source, table_stats_store):
        original = table_stats_store.profiler.profile
        release, done = threading.Event(), threading.Event()

        def slow(*args, **kwargs):
            release.wait(10)
            try:
                return original(*args, **kwargs)
            finally:
                done.set()

        with patch.object(table_stats_store.profiler, "profile", side_effect=slow):
            start = time.monotonic()
            try:
                metaset = await get_metaset([duckdb_source], ["orders"], stats_timeout=0.05)
                elapsed = time.monotonic() - start
            finally:
                release.set()
                # Let the profile finish before the fixture closes the connection
                done.wait(10)
        # Profiling blocks until released, so only the timeout can return early;
        # the margin leaves room for a slow runner building the catalog
        assert elapsed < 5
        assert not metaset.stats

    async def test_non_sql_sources_get_schema_stats(self):
        from lumen.sources.base import InMemorySource
        source = InMemorySource(tables={"t": pd.DataFrame({"x": [1, 2, 3], "c": ["a", "b", "a"]})})
        slug = f"{source.name}{SEP}t"
        metaset = Metaset(query=None, catalog={slug: TableCatalogEntry(slug, 1, [], source=source)})
        await metaset.ensure_stats()
        context = metaset.compact_context()
        assert "x INTEGER 1..3" in context
        assert "load_table_schemas" not in context

    async def test_legacy_schema_methods_warn(self, duckdb_source):
        slug = f"{duckdb_source.name}{SEP}orders"
        metaset = Metaset(query=None, catalog={slug: TableCatalogEntry(slug, 1, [], source=duckdb_source)})
        # pytest.warns would also catch what earlier tests' garbage warns when collected
        assert collect(), "another thread kept collecting for 5 s"
        with pytest.warns(DeprecationWarning, match="ensure_schemas"):
            await metaset.ensure_schemas()
        assert slug in metaset.stats
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            with pytest.raises(DeprecationWarning, match="get_schema"):
                await metaset.get_schema(slug)

    async def test_less_relevant_tables_never_get_more_detail(self, duckdb_source):
        metaset = await get_metaset([duckdb_source], ["orders", "customers"])
        full_orders = metaset._render_table(
            f"{duckdb_source.name}{SEP}orders", "orders", metaset.catalog[f"{duckdb_source.name}{SEP}orders"],
            "full", True, False, True, True, 0,
        )
        from lumen.data.utils import count_tokens
        tight = metaset.compact_context(max_tokens=count_tokens(full_orders) - 1, schema_tables=[
            f"{duckdb_source.name}{SEP}orders", f"{duckdb_source.name}{SEP}customers",
        ])
        customers = tight.split("customers", 1)[1]
        assert "{" not in customers.split("\n\n", 1)[0]


# ---------------------------------------------------------------
# Second review
# ---------------------------------------------------------------

class TestChangeTokens:

    def test_update_in_file_backed_duckdb_invalidates(self, tmp_path):
        source = DuckDBSource(uri=str(tmp_path / "db.duckdb"), read_only=False)
        source._connection.execute("CREATE TABLE t AS SELECT range AS x FROM range(10)")
        source._connection.execute("CHECKPOINT")
        source.tables = ["t"]
        store = TableStatsStore(cache_dir=tmp_path / "cache")
        assert store.compute(source, "t").column("x").max == 9
        source._connection.execute("UPDATE t SET x = 100 WHERE x = 9")
        assert store.get(source, "t") is None
        assert store.compute(source, "t").column("x").max == 100
        source.close()

    def test_update_in_sqlite_wal_mode_invalidates(self, sqlite_path):
        pytest.importorskip("sqlalchemy")
        with closing(sqlite3.connect(sqlite_path)) as conn, conn:
            conn.execute("PRAGMA journal_mode=WAL")
        # An open connection keeps the WAL from being checkpointed away.
        writer = sqlite3.connect(sqlite_path)
        try:
            store = TableStatsStore(cache_dir=None)
            source = _sqlite_source(sqlite_path)
            assert store.compute(source, "account").column("frequency").values == [["MONTHLY", 5]]
            writer.execute("UPDATE account SET frequency = 'WEEKLY'")
            writer.commit()
            assert store.get(source, "account") is None
        finally:
            writer.close()


def test_parquet_footer_stats_only_for_whole_file(tmp_path):
    path = tmp_path / "data.parquet"
    pd.DataFrame({"x": range(5000)}).to_parquet(path)
    source = DuckDBSource(uri=":memory:", tables={
        "whole": f"SELECT * FROM read_parquet('{path}')",
        "small": f"SELECT * FROM read_parquet('{path}') WHERE x < 100",
    })
    assert DuckDBStatsAdapter(source)._parquet_path("small") is None
    stats = TableProfiler().profile(source, "small")
    assert (stats.rows, stats.column("x").min, stats.column("x").max) == (100, 0, 99)
    assert DuckDBStatsAdapter(source).exact_row_count("whole") == 5000
    source.close()


async def test_in_memory_sqlite_is_profiled_on_its_own_thread():
    pytest.importorskip("sqlalchemy")
    from sqlalchemy import text
    source = SQLAlchemySource(url="sqlite:///:memory:")
    with source._engine.connect() as conn:
        conn.execute(text("CREATE TABLE t (x INTEGER)"))
        conn.execute(text("INSERT INTO t VALUES (1), (2), (3)"))
        conn.commit()
    source.tables = ["t"]
    assert SQLAlchemyStatsAdapter(source).thread_bound
    store = TableStatsStore(cache_dir=None)
    result = await store.ensure(source, ["t"], timeout=5)
    assert (result["t"].rows, result["t"].column("x").max) == (3, 3)


def test_undescribed_tables_are_not_cached(duckdb_source):
    store = TableStatsStore(cache_dir=None)
    with patch.object(DuckDBStatsAdapter, "columns", side_effect=RuntimeError("no such table")):
        assert store.compute(duckdb_source, "orders").columns == []
    assert store.compute(duckdb_source, "orders").rows == 4


class _Column:

    def __init__(self, name, type_code):
        self.name, self.type_code = name, type_code


def test_snowflake_columns_carry_types():
    constants = types.ModuleType("snowflake.connector.constants")
    constants.FIELD_ID_TO_NAME = {0: "FIXED", 2: "TEXT", 8: "TIMESTAMP_NTZ"}
    connector = types.ModuleType("snowflake.connector")
    snowflake = types.ModuleType("snowflake")
    snowflake.connector, connector.constants = connector, constants
    source = _FakeSnowflake()
    source._conn = _FakeSnowflakeConn()
    modules = {"snowflake": snowflake, "snowflake.connector": connector, "snowflake.connector.constants": constants}
    with patch.dict(sys.modules, modules), patch.object(
        _FakeSnowflakeConn, "cursor", lambda self: MagicMock(describe=lambda sql: [_Column("V", 0), _Column("S", 2), _Column("T", 8)])
    ):
        columns = SnowflakeStatsAdapter(source).columns("EVENTS", '"EVENTS"', 5)
    assert columns == [("V", "NUMBER"), ("S", "VARCHAR"), ("T", "TIMESTAMP_NTZ")]
    assert [column_kind(t) for _, t in columns] == ["numeric", "string", "temporal"]


class _UntypedSnowflake(SnowflakeStatsAdapter):
    """Snowflake whose columns came back without types, so metadata supplies no ranges."""

    metadata_count = False

    def metadata_stats(self, table, columns, rows, timeout):
        return True

    def sample_sql(self, relation, rows, total, seed):
        return "sample", True

    def execute(self, sql, params=None, timeout=None):
        if "COUNT" in sql:
            return pd.DataFrame({"n": [10_000_000]})
        return pd.DataFrame({"v": [2175, 8126]})


def test_sample_ranges_are_never_labelled_exact():
    from lumen.data.stats import _Budget
    adapter = _UntypedSnowflake(_FakeSnowflake())
    stats = TableStats("t", columns=[ColumnStats("v")])
    TableProfiler()._compute(adapter, stats, "t", None, _Budget(None))
    assert stats.method == ESTIMATED and stats.column("v").min == 2175
    assert not stats.ranges_exact
    assert "exact ranges" not in render_stats_header(stats)


def test_unaggregatable_column_keeps_the_rest(duckdb_source):
    adapter = DuckDBStatsAdapter(duckdb_source)
    original = DuckDBStatsAdapter.execute

    def execute(self, sql, params=None, timeout=None):
        if 'MIN(amount)' in sql or 'MIN("amount")' in sql:
            raise RuntimeError("cannot aggregate")
        return original(self, sql, params, timeout)

    with patch.object(DuckDBStatsAdapter, "execute", execute):
        stats = TableProfiler().profile(duckdb_source, "orders")
    assert stats.method == EXACT and stats.rows == 4
    assert (stats.column("customer_id").min, stats.column("customer_id").max) == (1, 3)
    amount = stats.column("amount")
    assert amount.min is None and amount.nulls == 0.0
    assert adapter.dialect == duckdb_source.dialect


# ---------------------------------------------------------------
# Third review
# ---------------------------------------------------------------

def _field(name, field_type, mode="NULLABLE"):
    return types.SimpleNamespace(name=name, field_type=field_type, mode=mode)


class TestBigQueryMetadata:

    @pytest.fixture
    def source(self):
        source = _FakeBigQuery({"events": "my-proj.ds.events", "recent": "SELECT * FROM `my-proj.ds.events` WHERE day > '2024-01-01'"})
        table = types.SimpleNamespace(
            modified="2026-10-01 12:00:00", num_rows=2_000_000,
            schema=[_field("day", "DATE"), _field("amount", "NUMERIC"), _field("tags", "STRING", "REPEATED")],
        )
        source._get_table = MagicMock(return_value=table)
        source._sql_client = MagicMock()
        source._sql_client.query.return_value = types.SimpleNamespace(schema=[_field("day", "DATE")])
        return source

    def test_table_object_supplies_token_rows_and_types(self, source, fake_bigquery_module):
        adapter = BigQueryStatsAdapter(source)
        assert adapter.modified("events") == "2026-10-01 12:00:00"
        assert adapter.row_estimate("events") == 2_000_000
        columns = adapter.columns("events", adapter.relation("events"), 5)
        assert columns == [("day", "DATE"), ("amount", "NUMERIC"), ("tags", "ARRAY<STRING>")]
        assert [column_kind(t) for _, t in columns] == ["temporal", "numeric", "other"]
        source._get_table.assert_called_with("my-proj.ds.events")

    def test_expression_types_come_from_a_dry_run(self, source, fake_bigquery_module):
        adapter = BigQueryStatsAdapter(source)
        assert adapter.columns("recent", adapter.relation("recent"), 5) == [("day", "DATE")]
        config = source._sql_client.query.call_args.kwargs["job_config"]
        assert config.dry_run and not source.calls
        assert adapter.modified("recent") is None


def test_untyped_dates_and_decimals_keep_their_ranges():
    import datetime as dt
    import decimal

    from lumen.data.stats import _Budget

    class Untyped(StatsAdapter):
        def sample_sql(self, relation, rows, total, seed):
            return "sample", True

        def execute(self, sql, params=None, timeout=None):
            # Object dtype, as drivers return DATE and DECIMAL.
            return pd.DataFrame({
                "day": [dt.date(2024, 1, 1), dt.date(2024, 2, 1)],
                "amount": [decimal.Decimal("1.5"), decimal.Decimal("9.25")],
            })

    stats = TableStats("t", columns=[ColumnStats("day"), ColumnStats("amount")])
    profiler = TableProfiler()
    sample = profiler._sample(Untyped(types.SimpleNamespace(dialect=None)), stats, "t", None, _Budget(None), 10_000_000)
    profiler._from_sample(stats, sample)
    day, amount = stats.column("day"), stats.column("amount")
    assert (day.type, day.kind, day.min, day.max) == ("DATE", "temporal", "2024-01-01", "2024-02-01")
    assert (amount.type, amount.kind, amount.min, amount.max) == ("DECIMAL", "numeric", 1.5, 9.25)


# ---------------------------------------------------------------
# Fourth review
# ---------------------------------------------------------------

def test_sqlite_hash_sample_survives_large_rowids(tmp_path):
    pytest.importorskip("sqlalchemy")
    path = tmp_path / "events.sqlite"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE events (ts INTEGER PRIMARY KEY, v INTEGER)")
        conn.executemany("INSERT INTO events VALUES (?, ?)", [(1_700_000_000_000 + i * 1000, i) for i in range(10_000)])
    source = SQLAlchemySource(url=f"sqlite:///{path}", tables=["events"])
    stats = TableProfiler(exact_row_limit=1000, sample_rows=500).profile(source, "events")
    assert stats.method == SAMPLED and stats.sample_random
    assert 400 <= stats.sample_size <= 500
    assert stats.column("v").max > 9000


def test_abandoned_statements_only_block_their_own_database():
    release = threading.Event()

    class Slow:
        dialect = None

        def execute(self, sql, params=None):
            release.wait(5)

    class Fast:
        dialect = None

        def execute(self, sql, params=None):
            return pd.DataFrame({"one": [1]})

    slow, fast = StatsAdapter(Slow()), StatsAdapter(Fast())
    try:
        for _ in range(8):
            with pytest.raises(StatementTimeout):
                slow.execute("SELECT 1", None, timeout=0.05)
        assert fast.execute("SELECT 1", None, timeout=1)["one"].iloc[0] == 1
    finally:
        release.set()


def test_disk_entries_are_keyed_by_profiler_settings(sqlite_path, tmp_path):
    pytest.importorskip("sqlalchemy")
    cache = tmp_path / "cache"
    TableStatsStore(cache_dir=cache).compute(_sqlite_source(sqlite_path), "order")
    narrow = TableStatsStore(TableProfiler(top_values=1), cache_dir=cache)
    stats = narrow.compute(_sqlite_source(sqlite_path), "order")
    assert len(stats.column("k_symbol").values) == 1
    assert len(list(cache.glob("*.json"))) == 2


def test_change_during_profile_is_noticed(duckdb_source):
    store = TableStatsStore(cache_dir=None)
    changed = {"done": False}
    original = store.profiler.profile

    def profile(*args, **kwargs):
        result = original(*args, **kwargs)
        changed["done"] = True
        return result

    with (
        patch.object(store.profiler, "profile", side_effect=profile),
        patch.object(DuckDBStatsAdapter, "modified", lambda self, table: "after" if changed["done"] else "before"),
    ):
        store.compute(duckdb_source, "orders")
        assert store.get(duckdb_source, "orders") is None


async def test_due_recheck_does_not_delay_cached_stats(duckdb_source):
    store = TableStatsStore(cache_dir=None)
    stats = store.compute(duckdb_source, "orders")
    hold = _Hold(store._compute_shared, before=True)
    with patch.object(store, "_needs_check", return_value=True), patch.object(store, "_compute_shared", side_effect=hold):
        # Without a timeout, waiting on the held recheck would never return.
        result = await asyncio.wait_for(store.ensure(duckdb_source, ["orders"]), 5)
        assert result["orders"] is stats
        assert await asyncio.to_thread(hold.entered.wait, 10)
        [recheck] = store._tasks.values()
        assert not recheck.done()
        hold.release.set()
        assert await asyncio.wait_for(recheck, 10) is stats
    assert hold.calls == 1


def test_geoparquet_crs_is_shown_as_its_code():
    pyproj = pytest.importorskip("pyproj")
    from lumen.data.stats import ColumnStats, render_column
    projjson = pyproj.CRS.from_epsg(4326).to_json()
    line = render_column(ColumnStats(name="geometry", type=f"GEOMETRY('{projjson}')"), detail="types")
    assert line == "geometry GEOMETRY('EPSG:4326')"


# ---------------------------------------------------------------
# Bound queries, shared in-flight profiles and invalidation fences
# ---------------------------------------------------------------

def _bound(source, sql, params):
    return source.create_sql_expr_source({"q": sql}, materialize=False, params={"q": params})


@pytest.fixture
def base_source():
    source = DuckDBSource(uri=":memory:")
    source._connection.execute("CREATE TABLE base AS SELECT range::INTEGER AS i FROM range(10)")
    source.tables = {"base": "SELECT * FROM base"}
    yield source
    source.close()


@pytest.fixture
def file_base_source(tmp_path):
    """`base_source` in a database file, so its statistics are persisted."""
    source = DuckDBSource(uri=str(tmp_path / "base.duckdb"), read_only=False)
    source._connection.execute("CREATE TABLE base AS SELECT range::INTEGER AS i FROM range(10)")
    source.tables = {"base": "SELECT * FROM base"}
    yield source
    source.close()


class _Hold:
    """
    Wraps `original`, holding its first `first` calls (all when None) until
    released, before or after running it, and counting calls.
    """

    def __init__(self, original, *, before=False, first=None, when=None):
        self.calls = 0
        self.entered = threading.Event()
        self.release = threading.Event()
        self._original = original
        self._before = before
        self._first = first
        self._when = when
        self._lock = threading.Lock()

    def __call__(self, *args, **kwargs):
        with self._lock:
            held = self._when is None or self._when(*args, **kwargs)
            if held:
                self.calls += 1
                held = self._first is None or self.calls <= self._first
        if held and self._before:
            self.entered.set()
            assert self.release.wait(10), "hold never released"
        result = self._original(*args, **kwargs)
        if held and not self._before:
            self.entered.set()
            assert self.release.wait(10), "hold never released"
        return result


@pytest.fixture
def joined():
    """Set once a caller waits on, or chains to, a shared in-flight computation."""
    event = threading.Event()

    class Shared(Future):
        def result(self, timeout=None):
            event.set()
            return super().result(timeout)

        def add_done_callback(self, fn):
            event.set()
            return super().add_done_callback(fn)

    with patch("lumen.data.stats.Future", Shared):
        yield event


def _blind_source(tmp_path, rows):
    """
    A file-backed DuckDB source listing a table `data` whose changes the
    modification token is made blind to (see `blind_tokens`), so only
    invalidation reveals them.
    """
    source = DuckDBSource(uri=str(tmp_path / "data.duckdb"), read_only=False)
    source.tables = {"data": "SELECT * FROM data"}
    _refill(source, rows)
    return source


def _refill(source, rows):
    source._connection.execute(f"CREATE OR REPLACE TABLE data AS SELECT range::INTEGER AS i FROM range({rows})")


def _write_csv(path, rows):
    path.write_text("i\n" + "".join(f"{i}\n" for i in range(rows)))


@pytest.fixture
def blind_tokens():
    """DuckDB modification tokens that never change, e.g. on a coarse-grained file system."""
    with patch.object(stats_module.DuckDBStatsAdapter, "modified", return_value="blind"):
        yield


# The first parameter only tells bindings apart.
_CSV_SQL = "SELECT * FROM data WHERE ? IS NOT NULL AND i < ?"


class TestBoundStatistics:

    @pytest.mark.parametrize("sql, low, high", [
        ("SELECT i FROM base WHERE i < ?", [2], [8]),
        ("SELECT i FROM base WHERE i < $n", {"n": 2}, {"n": 8}),
    ], ids=["positional", "named"])
    def test_bindings_get_their_own_stats(self, base_source, sql, low, high):
        store = TableStatsStore(cache_dir=None)
        assert store.compute(_bound(base_source, sql, low), "q").rows == 2
        assert store.compute(_bound(base_source, sql, high), "q").rows == 8
        assert store.get(_bound(base_source, sql, low), "q").rows == 2

    @pytest.mark.parametrize("rebind", ["replace", "mutate"])
    def test_rebinding_a_source_profiles_again(self, base_source, rebind):
        store = TableStatsStore(cache_dir=None)
        derived = _bound(base_source, "SELECT i FROM base WHERE i < ?", [2])
        assert store.compute(derived, "q").column("i").max == 1
        if rebind == "replace":
            derived.table_params = {"q": [8]}
        else:
            derived.table_params["q"][0] = 8
        assert store.get(derived, "q") is None
        assert store.compute(derived, "q").column("i").max == 7

    def test_binding_keys_are_typed_and_canonical(self, base_source):
        store = TableStatsStore(cache_dir=None)

        def key(params):
            return store._key(_bound(base_source, "SELECT i FROM base WHERE i < $a + $b", params), "q")[0]

        assert key({"a": 1, "b": 2}) == key({"b": 2, "a": 1})
        typed = [
            key({"a": v, "b": 0})
            for v in (1, 1.0, "1", True, None, np.int64(1), np.int32(1), np.float64(1.0), np.bool_(True))
        ]
        assert len(set(typed)) == len(typed)
        assert key({"a": np.int64(1), "b": 0}) == key({"a": np.int64(1), "b": 0})
        assert key([1]) != key({"a": 1})

    def test_numpy_scalars_are_keyed_apart_from_python_values(self, tmp_path):
        pytest.importorskip("sqlalchemy")
        path = tmp_path / "nums.sqlite"
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute("CREATE TABLE nums (i INTEGER)")
            conn.executemany("INSERT INTO nums VALUES (?)", [(i,) for i in range(10)])
        cache = tmp_path / "cache"

        def bound(value):
            source = SQLAlchemySource(url=f"sqlite:///{path}", tables=["nums"])
            return source.create_sql_expr_source(
                {"nums": "SELECT * FROM nums", "q": "SELECT i FROM nums WHERE i < ?"}, params={"q": [value]}
            )

        # SQLite binds a NumPy integer as a blob, which compares greater
        # than every integer, so the two bindings select different rows.
        python, numpy = bound(2), bound(np.int64(2))
        assert len(python.get("q")) == 2 and len(numpy.get("q")) == 10
        store = TableStatsStore(cache_dir=cache)
        assert store.compute(python, "q").rows == 2
        assert store.compute(numpy, "q").rows == 10
        fresh = TableStatsStore(cache_dir=cache)
        with patch.object(TableProfiler, "profile", side_effect=AssertionError("recomputed")):
            assert fresh.compute(numpy, "q").rows == 10
            assert fresh.compute(python, "q").rows == 2

    @pytest.mark.parametrize("rebind", ["replace", "mutate"])
    def test_rebinding_during_a_profile_keeps_its_binding(self, base_source, rebind):
        store = TableStatsStore(cache_dir=None)
        sql = "SELECT i FROM base WHERE i < ?"
        derived = _bound(base_source, sql, [2])
        hold = _Hold(store.profiler.profile, before=True)
        with patch.object(store.profiler, "profile", side_effect=hold), ThreadPoolExecutor(1) as pool:
            running = pool.submit(store.compute, derived, "q")
            assert hold.entered.wait(10)
            if rebind == "replace":
                derived.table_params = {"q": [8]}
            else:
                derived.table_params["q"][0] = 8
            hold.release.set()
            assert running.result(10).rows == 2
        assert store.compute(_bound(base_source, sql, [2]), "q").rows == 2
        assert store.compute(derived, "q").rows == 8

    async def test_rebinding_between_schedules_keeps_bindings_apart(self, base_source):
        store = TableStatsStore(cache_dir=None)
        sql = "SELECT i FROM base WHERE i < ?"
        derived = _bound(base_source, sql, [2])
        count = _Hold(store.profiler.profile, first=0)
        with patch.object(store.profiler, "profile", side_effect=count):
            [first] = store.schedule(derived, ["q"])
            derived.table_params = {"q": [8]}
            [same] = store.schedule(_bound(base_source, sql, [2]), ["q"])
            [rebound] = store.schedule(derived, ["q"])
            assert (await asyncio.wait_for(first, 10)).rows == 2
            assert (await asyncio.wait_for(same, 10)).rows == 2
            assert (await asyncio.wait_for(rebound, 10)).rows == 8
        assert count.calls == 2

    def test_unchanged_parent_tables_are_shared(self, duckdb_source):
        store = TableStatsStore(cache_dir=None)
        stats = store.compute(duckdb_source, "orders")
        derived = duckdb_source.create_sql_expr_source(
            {"cheap": "SELECT * FROM orders WHERE amount < ?"}, materialize=False, params={"cheap": [10]}
        )
        assert store.get(derived, "orders") is stats
        assert store.compute(derived, "cheap").rows == 2

    def test_bound_stats_reopen_from_disk(self, tmp_path):
        db = tmp_path / "data.duckdb"
        source = DuckDBSource(uri=str(db), read_only=False)
        source._connection.execute("CREATE TABLE base AS SELECT range::INTEGER AS i FROM range(10)")
        source.tables = {"base": "SELECT * FROM base"}
        cache = tmp_path / "cache"
        sql = "SELECT i FROM base WHERE i < ?"
        store = TableStatsStore(cache_dir=cache)
        assert store.compute(_bound(source, sql, [2]), "q").rows == 2
        assert store.compute(_bound(source, sql, [8]), "q").rows == 8
        assert len(list(cache.glob("*.json"))) == 2

        fresh = TableStatsStore(cache_dir=cache)
        with patch.object(TableProfiler, "profile", side_effect=AssertionError("recomputed")):
            assert fresh.compute(_bound(source, sql, [8]), "q").rows == 8
            assert fresh.compute(_bound(source, sql, [2]), "q").rows == 2
        source.close()

    def test_unkeyable_bindings_are_isolated_and_not_persisted(self, tmp_path):
        source = DuckDBSource(uri=str(tmp_path / "data.duckdb"), read_only=False)
        source._connection.execute("CREATE TABLE base AS SELECT range::INTEGER AS i FROM range(10)")
        source.tables = {"base": "SELECT * FROM base"}
        cache = tmp_path / "cache"
        store = TableStatsStore(cache_dir=cache)
        # DuckDB binds a UUID, but it has no canonical form in the key.
        sql = "SELECT i FROM base WHERE i < ? AND ? IS NOT NULL"
        first = _bound(source, sql, [2, uuid.uuid4()])
        second = _bound(source, sql, [2, uuid.uuid4()])
        a = store.compute(first, "q")
        assert a.rows == 2
        assert store.get(first, "q") is a
        assert store.get(second, "q") is None
        first.table_params["q"][0] = 8
        assert store.get(first, "q") is None
        assert store.compute(first, "q").rows == 8
        first.table_params = {"q": [8, uuid.uuid4()]}
        assert store.get(first, "q") is None
        assert not list(cache.glob("*.json"))
        source.close()

    def test_definition_changed_while_pinning_is_read_again(self, base_source):
        store = TableStatsStore(cache_dir=None)
        derived = _bound(base_source, "SELECT i FROM base WHERE i < ?", [2])
        hold = _Hold(derived.get_sql_expr, before=True, first=1)
        with patch.object(derived, "get_sql_expr", side_effect=hold), ThreadPoolExecutor(1) as pool:
            running = pool.submit(store.compute, derived, "q")
            assert hold.entered.wait(10)
            derived.tables["q"] = "SELECT i FROM base WHERE i >= ?"
            hold.release.set()
            assert running.result(10).rows == 8
        assert store.compute(_bound(base_source, "SELECT i FROM base WHERE i < ?", [2]), "q").rows == 2

    def test_failed_relation_capture_does_not_read_live_sql(self, base_source):
        derived = _bound(base_source, "SELECT i FROM base WHERE i < ?", [2])
        adapter = TableStatsStore(cache_dir=None)._adapter(derived)
        with patch.object(derived, "get_sql_expr", side_effect=RuntimeError("unavailable")):
            adapter.pin("q", list)
        with pytest.raises(RuntimeError, match="unavailable"):
            adapter.relation("q")

    async def test_uncopyable_containers_are_snapshotted(self, base_source):
        class NoCopy(dict):
            def __deepcopy__(self, memo):
                raise TypeError("cannot copy")

        store = TableStatsStore(cache_dir=None)
        sql = "SELECT i FROM base WHERE i < $n"
        derived = _bound(base_source, sql, {"n": 2})
        derived.table_params = {"q": NoCopy(n=2)}
        count = _Hold(store.profiler.profile, first=0)
        with patch.object(store.profiler, "profile", side_effect=count):
            [first] = store.schedule(derived, ["q"])
            derived.table_params["q"]["n"] = 8
            [peer] = store.schedule(_bound(base_source, sql, {"n": 2}), ["q"])
            assert (await asyncio.wait_for(first, 10)).rows == 2
            assert (await asyncio.wait_for(peer, 10)).rows == 2
        assert count.calls == 1

    async def test_buffers_are_snapshotted(self, base_source):
        store = TableStatsStore(cache_dir=None)
        derived = _bound(base_source, "SELECT i FROM base WHERE i < ? AND ? IS NOT NULL", [2, memoryview(b"x")])
        [first] = store.schedule(derived, ["q"])
        derived.table_params["q"][0] = 8
        assert (await asyncio.wait_for(first, 10)).rows == 2
        assert store.compute(derived, "q").rows == 8

    def test_parameters_that_cannot_be_copied_are_never_shared(self, base_source):
        class NoCopy(int):
            def __deepcopy__(self, memo):
                raise TypeError("cannot copy")

        store = TableStatsStore(cache_dir=None)
        derived = _bound(base_source, "SELECT i FROM base WHERE i < ?", [NoCopy(2)])
        assert store.compute(derived, "q").rows == 2
        assert store.get(derived, "q") is None
        assert store.compute_within(derived, "q", 1) == (None, None)
        assert not store._memory and not store._inflight

    @pytest.mark.parametrize("sql, before, after", [
        ("SELECT i FROM base WHERE i < struct_extract_at(?, 1)", [{"a": 2, "b": 8}], [{"b": 8, "a": 2}]),
        ("SELECT i FROM base WHERE i < CASE WHEN signbit(?) THEN 8 ELSE 2 END AND ? IS NOT NULL",
         [0.0, uuid.UUID(int=1)], [-0.0, uuid.UUID(int=1)]),
        ("SELECT i FROM base WHERE i < CASE WHEN typeof(?) LIKE '%True%' THEN 8 ELSE 2 END",
         [{1: 2}], [{True: 2}]),
    ], ids=["struct-order", "signed-zero", "struct-key-type"])
    def test_isolated_bindings_are_compared_as_bound(self, base_source, sql, before, after):
        store = TableStatsStore(cache_dir=None)
        derived = _bound(base_source, sql, before)
        assert store.compute(derived, "q").rows == 2
        assert store.get(derived, "q") is not None
        derived.table_params = {"q": after}
        assert store.get(derived, "q") is None
        assert store.compute(derived, "q").rows == 8

    @pytest.mark.parametrize("fails", ["unlink", "rename", "marker"])
    def test_failed_removal_is_not_loaded_on_reopen(self, tmp_path, caplog, fails, blind_tokens):
        source = _blind_source(tmp_path, 2)
        cache = tmp_path / "cache"
        store = TableStatsStore(cache_dir=cache)
        assert store.compute(_bound(source, _CSV_SQL, ["data", 10]), "q").rows == 2
        [entry] = cache.glob("*.json")
        _refill(source, 4)
        unlink, rename, os_open = Path.unlink, Path.rename, os.open

        def locked_unlink(path, **kwargs):
            if path == entry:
                raise PermissionError("locked")
            return unlink(path, **kwargs)

        def locked_rename(path, target):
            if fails in ("rename", "marker") and path == entry:
                raise PermissionError("locked")
            return rename(path, target)

        def locked_open(path, *args, **kwargs):
            if fails == "marker" and str(path).endswith(".invalid"):
                raise PermissionError("read-only")
            return os_open(path, *args, **kwargs)

        with patch.object(Path, "unlink", autospec=True, side_effect=locked_unlink), \
             patch.object(Path, "rename", autospec=True, side_effect=locked_rename), \
             patch("os.open", side_effect=locked_open):
            store.invalidate(_bound(source, _CSV_SQL, ["data", 10]), "q")
            # Reopened before anything is recomputed.
            reopened = TableStatsStore(cache_dir=cache).compute(_bound(source, _CSV_SQL, ["data", 10]), "q").rows
        if fails == "marker":
            # Neither renamed nor marked, so the warning says so.
            assert "other processes may still load them" in caplog.text
            assert reopened == 2
            source.close()
            return
        assert "ignored until recomputed" in caplog.text
        assert reopened == 4
        assert store.compute(_bound(source, _CSV_SQL, ["data", 10]), "q").rows == 4
        assert not list(cache.glob("*.invalid"))
        with patch.object(TableProfiler, "profile", side_effect=AssertionError("recomputed")):
            assert TableStatsStore(cache_dir=cache).compute(_bound(source, _CSV_SQL, ["data", 10]), "q").rows == 4
        source.close()

    @pytest.mark.parametrize("reopen", [False, True], ids=["memory", "disk"])
    def test_definition_changed_and_restored_while_its_sql_is_read(self, file_base_source, tmp_path, reopen):
        cache = tmp_path / "cache"
        below, above = "SELECT i FROM base WHERE i < ?", "SELECT i FROM base WHERE i >= ?"
        derived = _bound(file_base_source, below, [2])
        original = derived.get_sql_expr

        def changed_meanwhile(table):
            derived.tables["q"] = above
            try:
                return original(table)
            finally:
                derived.tables["q"] = below

        store = TableStatsStore(cache_dir=cache)
        with patch.object(derived, "get_sql_expr", side_effect=changed_meanwhile):
            store.compute(derived, "q")
        peer = _bound(file_base_source, below, [2])
        assert (TableStatsStore(cache_dir=cache) if reopen else store).compute(peer, "q").rows == 2

    def test_definition_is_read_once_when_pinned(self, base_source):
        class Reads(dict):
            count = 0

            def get(self, *args):
                Reads.count += 1
                return super().get(*args)

            def __getitem__(self, key):
                Reads.count += 1
                return super().__getitem__(key)

        derived = _bound(base_source, "SELECT i FROM base WHERE i < ?", [2])
        rendered = derived.get_sql_expr("q")
        derived.tables = Reads(derived.tables)
        adapter = TableStatsStore(cache_dir=None)._adapter(derived)
        adapter.pin("q", list)
        assert Reads.count == 1
        assert adapter.relation("q") == f"({rendered}) AS lumen_t"
        assert json.loads(adapter.key_definition("q")) == ["SELECT i FROM base WHERE i < ?", rendered]

    @pytest.mark.parametrize("reopen", [False, True], ids=["memory", "disk"])
    def test_nans_of_either_sign_are_keyed_apart(self, file_base_source, tmp_path, reopen):
        cache = tmp_path / "cache"
        sql = "SELECT i FROM base WHERE i < CASE WHEN signbit(?) THEN 8 ELSE 2 END"
        positive, negative = math.copysign(math.nan, 1), math.copysign(math.nan, -1)
        store = TableStatsStore(cache_dir=cache)
        assert store.compute(_bound(file_base_source, sql, [positive]), "q").rows == 2
        if reopen:
            store = TableStatsStore(cache_dir=cache)
        assert store.compute(_bound(file_base_source, sql, [negative]), "q").rows == 8

    @pytest.mark.parametrize("kind", ["bytearray", "namedtuple"])
    def test_parameter_subclasses_keep_their_driver_adapters(self, tmp_path, kind):
        pytest.importorskip("sqlalchemy")
        path = tmp_path / "nums.sqlite"
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute("CREATE TABLE nums (i INTEGER)")
            conn.executemany("INSERT INTO nums VALUES (?)", [(i,) for i in range(10)])
        if kind == "bytearray":
            class Limit(bytearray):
                pass
            value, adapt = Limit(b"2"), int
        else:
            class Limit(NamedTuple):
                value: int
            value, adapt = Limit(2), operator.attrgetter("value")
        sqlite3.register_adapter(Limit, adapt)
        try:
            source = SQLAlchemySource(url=f"sqlite:///{path}", tables=["nums"]).create_sql_expr_source(
                {"q": "SELECT i FROM nums WHERE i < ?"}, params={"q": [value]}
            )
            assert len(source.get("q")) == 2
            store = TableStatsStore(cache_dir=tmp_path / "cache")
            assert store.compute(source, "q").rows == 2
            assert store.compute(source, "q").rows == 2
        finally:
            sqlite3.adapters.pop((Limit, sqlite3.PrepareProtocol), None)

    def test_invalidating_a_table_removes_evicted_variants(self, tmp_path, blind_tokens):
        source = _blind_source(tmp_path, 2)
        cache = tmp_path / "cache"
        store = TableStatsStore(cache_dir=cache, max_entries=1)
        assert store.compute(_bound(source, _CSV_SQL, ["data", 10]), "q").rows == 2
        assert store.compute(_bound(source, _CSV_SQL, ["data", 20]), "q").rows == 2
        _refill(source, 4)
        store.invalidate(_bound(source, _CSV_SQL, ["data", 20]), "q")
        assert not list(cache.glob("*.json"))
        assert store.compute(_bound(source, _CSV_SQL, ["data", 10]), "q").rows == 4
        reopened = TableStatsStore(cache_dir=cache)
        assert reopened.compute(_bound(source, _CSV_SQL, ["data", 20]), "q").rows == 4
        source.close()


    def test_csv_file_sources_keep_their_schema_stats(self, tmp_path):
        from lumen.sources.base import FileSource
        path = tmp_path / "q.csv"
        _write_csv(path, 5)
        source = FileSource(tables={"q": str(path)}, use_dask=False)
        store = TableStatsStore(cache_dir=None)
        stats = store.compute(source, "q")
        assert (stats.table, [c.name for c in stats.columns]) == ("q", ["i"])
        assert store._key(source, "q")[0][2] == str(path)
        ensured = asyncio.run(TableStatsStore(cache_dir=None).ensure(source, ["q"]))
        assert [c.name for c in ensured["q"].columns] == ["i"]

    @pytest.mark.parametrize("reopen", [False, True], ids=["memory", "disk"])
    def test_case_colliding_names_are_keyed_in_order(self, file_base_source, tmp_path, reopen):
        cache = tmp_path / "cache"
        sql = "SELECT i FROM base WHERE i < $n"
        later_wins = _bound(file_base_source, sql, {"n": 2, "N": 8})
        earlier_wins = _bound(file_base_source, sql, {"N": 8, "n": 2})
        expected = len(later_wins.get("q")), len(earlier_wins.get("q"))
        assert expected[0] != expected[1]
        store = TableStatsStore(cache_dir=cache)
        assert (store.compute(later_wins, "q").rows, store.compute(earlier_wins, "q").rows) == expected
        assert store.compute(_bound(file_base_source, sql, {"n": 2}), "q").rows == 2
        if reopen:
            store = TableStatsStore(cache_dir=cache)
            with patch.object(TableProfiler, "profile", side_effect=AssertionError("recomputed")):
                assert (store.compute(earlier_wins, "q").rows, store.compute(later_wins, "q").rows) == expected[::-1]
        assert store.get(later_wins, "q").rows == expected[0]

    @pytest.mark.parametrize("reopen", [False, True], ids=["memory", "disk"])
    def test_sql_templates_are_part_of_the_key(self, file_base_source, tmp_path, reopen):
        cache = tmp_path / "cache"

        def templated(offset):
            return file_base_source.create_sql_expr_source(
                {"q": "base"}, materialize=False, params={"q": [1]},
                sql_expr=f"SELECT * FROM {{table}} WHERE i <= $1 + {offset}",
            )

        low, high = templated(0), templated(6)
        assert (len(low.get("q")), len(high.get("q"))) == (2, 8)
        store = TableStatsStore(cache_dir=cache)
        assert (store.compute(low, "q").rows, store.compute(high, "q").rows) == (2, 8)
        if reopen:
            store = TableStatsStore(cache_dir=cache)
            with patch.object(TableProfiler, "profile", side_effect=AssertionError("recomputed")):
                assert (store.compute(high, "q").rows, store.compute(low, "q").rows) == (8, 2)
        assert store.get(low, "q").rows == 2

    @pytest.mark.parametrize("reopen", [False, True], ids=["memory", "disk"])
    def test_template_is_read_once_per_key(self, file_base_source, tmp_path, reopen):
        cache = tmp_path / "cache"
        source = file_base_source.create_sql_expr_source(
            {"q": "range($1)"}, materialize=False, params={"q": [10]},
            sql_expr="SELECT * FROM {table} LIMIT 2",
        )
        default = source.param["sql_expr"].default
        store = TableStatsStore(cache_dir=cache)
        # Restores the default template right after the custom one rendered.
        hold = _Hold(SQLSelectFrom.apply, first=1, when=lambda transform, sql: transform.sql_expr != default)
        with patch.object(SQLSelectFrom, "apply", autospec=True, side_effect=hold), ThreadPoolExecutor(1) as pool:
            limited = pool.submit(store.compute, source, "q")
            assert hold.entered.wait(10)
            source.sql_expr = default
            hold.release.set()
            assert limited.result(10).rows == 2
        assert len(source.get("q")) == 10
        if reopen:
            store = TableStatsStore(cache_dir=cache)
        assert store.compute(source, "q").rows == 10

    @pytest.mark.parametrize("bound", [True, False], ids=["bound", "literal"])
    @pytest.mark.parametrize("definition, column", [("base", "i"), ("range(10)", "range")], ids=["table", "function"])
    @pytest.mark.parametrize("reopen", [False, True], ids=["memory", "disk"])
    def test_templates_apply_to_bare_tables(self, file_base_source, tmp_path, definition, column, bound, reopen):
        cache = tmp_path / "cache"

        def templated(cutoff):
            limit, params = (f"$1 + {cutoff - 2}", {"params": {"q": [1]}}) if bound else (cutoff - 1, {})
            return file_base_source.create_sql_expr_source(
                {"q": definition}, materialize=False,
                sql_expr=f"SELECT * FROM {{table}} WHERE {column} <= {limit}", **params,
            )

        low, high = templated(2), templated(8)
        assert (len(low.get("q")), len(high.get("q"))) == (2, 8)
        store = TableStatsStore(cache_dir=cache)
        assert (store.compute(low, "q").rows, store.compute(high, "q").rows) == (2, 8)
        adapter = store._adapter(low)
        adapter.pin("q", lambda params: params)
        assert adapter.bare_name("q") is None
        if reopen:
            store = TableStatsStore(cache_dir=cache)
            # Table functions are never cached, so only plain tables reopen unprofiled.
            unprofiled = patch.object(TableProfiler, "profile", side_effect=AssertionError("recomputed"))
            with unprofiled if definition == "base" else contextlib.nullcontext():
                assert (store.compute(high, "q").rows, store.compute(low, "q").rows) == (8, 2)

    def test_templates_apply_to_listed_tables(self, base_source):
        base_source.param.update(tables=["base"], sql_expr="SELECT * FROM {table} LIMIT 2")
        assert len(base_source.get("base")) == 2
        store = TableStatsStore(cache_dir=None)
        assert store.compute(base_source, "base").rows == 2

    def test_default_template_keeps_bare_table_shortcut(self, file_base_source):
        source = file_base_source.create_sql_expr_source({"q": "base"}, materialize=False)
        store = TableStatsStore(cache_dir=None)
        assert store.compute(source, "q").rows == 10
        adapter = store._adapter(source)
        adapter.pin("q", lambda params: params)
        assert adapter.bare_name("q") == "base"

    def test_numpy_scalar_types_sharing_a_dtype_are_keyed_apart(self, tmp_path):
        pytest.importorskip("sqlalchemy")
        if np.longlong is np.int64:
            pytest.skip("np.longlong is np.int64 on this platform")
        path = tmp_path / "nums.sqlite"
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute("CREATE TABLE nums (i INTEGER)")
            conn.executemany("INSERT INTO nums VALUES (?)", [(i,) for i in range(10)])
        cache = tmp_path / "cache"

        def bound(value):
            source = SQLAlchemySource(url=f"sqlite:///{path}", tables=["nums"])
            return source.create_sql_expr_source(
                {"nums": "SELECT * FROM nums", "q": "SELECT i FROM nums WHERE i < ?"}, params={"q": [value]}
            )

        adapters = sqlite3.adapters
        registered = (np.int64, sqlite3.PrepareProtocol)
        previous = adapters.get(registered)
        sqlite3.register_adapter(np.int64, int)
        try:
            # Only np.int64 is adapted; np.longlong still binds as a blob.
            int64, longlong = bound(np.int64(2)), bound(np.longlong(2))
            assert len(int64.get("q")) == 2 and len(longlong.get("q")) == 10
            store = TableStatsStore(cache_dir=cache)
            assert store.compute(int64, "q").rows == 2
            assert store.compute(longlong, "q").rows == 10
            fresh = TableStatsStore(cache_dir=cache)
            with patch.object(TableProfiler, "profile", side_effect=AssertionError("recomputed")):
                assert fresh.compute(longlong, "q").rows == 10
                assert fresh.compute(int64, "q").rows == 2
        finally:
            if previous is None:
                adapters.pop(registered, None)
            else:
                adapters[registered] = previous

    def test_numpy_subclasses_are_not_keyed(self):
        class Tagged(np.int64):
            pass

        with pytest.raises(_Unkeyable):
            _binding([Tagged(1)])

    def test_invalidation_and_clear_release_isolated_snapshots(self, base_source):
        store = TableStatsStore(cache_dir=None)
        sql = "SELECT i FROM base WHERE i < ? AND ? IS NOT NULL"
        first = _bound(base_source, sql, [2, uuid.uuid4()])
        untouched = _bound(base_source, sql, [3, uuid.uuid4()])
        store.invalidate(untouched, "q")
        assert untouched not in store._isolated
        assert store.compute(first, "q").rows == 2
        assert store.compute(untouched, "q").rows == 3
        store.invalidate(first, "q")
        assert store._isolated[first] == {}
        assert store.get(first, "q") is None
        assert store.compute(first, "q").rows == 2
        tokens = store._isolated[first]
        store.clear()
        assert tokens == {} and store._isolated[untouched] == {}
        assert store.compute(first, "q").rows == 2


    @pytest.mark.parametrize("evicted", [False, True], ids=["in-flight", "evicted"])
    def test_invalidation_releases_isolated_snapshots_of_sibling_sources(self, base_source, evicted):
        store = TableStatsStore(cache_dir=None, max_entries=1)
        sql = "SELECT i FROM base WHERE i < ? AND ? IS NOT NULL"
        first = _bound(base_source, sql, [2, uuid.uuid4()])
        sibling = _bound(base_source, sql, [3, 1])
        if evicted:
            assert store.compute(first, "q").rows == 2
            assert store.compute(base_source, "base").rows == 10
            assert "q" in store._isolated[first]
            store.invalidate(sibling, "q")
        else:
            hold = _Hold(store.profiler.profile)
            with patch.object(store.profiler, "profile", side_effect=hold), ThreadPoolExecutor(1) as pool:
                profiling = pool.submit(store.compute, first, "q")
                assert hold.entered.wait(10)
                store.invalidate(sibling, "q")
                hold.release.set()
                assert profiling.result(10).rows == 2
            assert not [key for key in store._memory if key[1] == "q"]
        assert store._isolated[first] == {}
        assert store.compute(first, "q").rows == 2


_LIMIT_2 = "SELECT * FROM {table} LIMIT 2"


class _Limited(DuckDBSource):
    """A DuckDB source whose class default template reads two rows."""

    sql_expr = param.String(default=_LIMIT_2)


def _rendered_template_case(tmp_path, how):
    """
    Two sources on one database file whose only difference is the template
    applied to the table `base`: set on the instance, as the class default
    (in effect inside the returned scope) or in a subclass. Returns the
    plain source, the scope and a factory for each of the two.
    """
    tables, params = {"base": "SELECT * FROM base", "q": "base"}, {}
    uri = str(tmp_path / "templates.duckdb")
    plain = DuckDBSource(uri=uri, read_only=False)
    plain._connection.execute("CREATE TABLE base AS SELECT range::INTEGER AS i FROM range(10)")
    scope = contextlib.nullcontext

    def unrestricted():
        return plain.create_sql_expr_source(tables, materialize=False, params=params)

    if how == "instance":
        def limited():
            return plain.create_sql_expr_source(tables, materialize=False, params=params, sql_expr=_LIMIT_2)
    elif how == "class-default":
        def scope():
            return DuckDBSource.param.update(sql_expr=_LIMIT_2)

        def limited():
            return DuckDBSource(uri=uri, read_only=False, tables=dict(tables), table_params=dict(params))
    else:
        def limited():
            return _Limited(uri=uri, read_only=False, tables=dict(tables), table_params=dict(params))
    return plain, scope, limited, unrestricted


class TestRenderedSQLKey:
    """
    Statistics are keyed by the SQL the source runs, rendered once by the
    source's own template, and stay fresh by the tables that SQL reads.
    """

    @pytest.mark.parametrize("reopen", [False, True], ids=["memory", "disk"])
    @pytest.mark.parametrize("how", ["instance", "class-default", "subclass"])
    def test_templates_key_apart(self, tmp_path, how, reopen):
        cache = tmp_path / "cache"
        plain, scope, limited, unrestricted = _rendered_template_case(tmp_path, how)
        store = TableStatsStore(cache_dir=cache)
        with scope():
            assert len(limited().get("q")) == 2
            assert store.compute(limited(), "q").rows == 2
        assert len(unrestricted().get("q")) == 10
        assert store.compute(unrestricted(), "q").rows == 10
        if reopen:
            store = TableStatsStore(cache_dir=cache)
            with patch.object(TableProfiler, "profile", side_effect=AssertionError("recomputed")):
                assert store.compute(unrestricted(), "q").rows == 10
                with scope():
                    assert store.compute(limited(), "q").rows == 2
        assert store.get(unrestricted(), "q").rows == 10
        plain.close()

    @pytest.mark.parametrize("bound", [False, True], ids=["literal", "bound"])
    @pytest.mark.parametrize("persisted", [False, True], ids=["memory", "file"])
    def test_filtered_bare_tables_see_inserts(self, tmp_path, bound, persisted):
        uri = str(tmp_path / "base.duckdb") if persisted else ":memory:"
        base = DuckDBSource(uri=uri, read_only=False)
        base._connection.execute("CREATE TABLE base AS SELECT range::INTEGER AS i FROM range(2)")
        cutoff, params = ("$1", {"params": {"q": [0]}}) if bound else ("0", {})
        source = base.create_sql_expr_source(
            {"q": "base"}, materialize=False, sql_expr=f"SELECT * FROM {{table}} WHERE i >= {cutoff}", **params,
        )
        store = TableStatsStore(cache_dir=tmp_path / "cache")
        assert store.compute(source, "q").rows == 2
        base._connection.execute("INSERT INTO base VALUES (2)")
        assert len(source.get("q")) == 3
        assert store.compute(source, "q").rows == 3
        base.close()

    def test_invalidation_removes_evicted_template_variants(self, tmp_path, blind_tokens):
        base = _blind_source(tmp_path, 2)

        def variant(limit):
            return base.create_sql_expr_source(
                {"q": "data"}, materialize=False, sql_expr=f"SELECT * FROM {{table}} WHERE i < {limit}",
            )

        cache = tmp_path / "cache"
        store = TableStatsStore(cache_dir=cache, max_entries=1)
        assert (store.compute(variant(10), "q").rows, store.compute(variant(20), "q").rows) == (2, 2)
        assert len(list(cache.glob("*.json"))) == 2
        _refill(base, 4)
        store.invalidate(variant(20), "q")
        assert not list(cache.glob("*.json"))
        reopened = TableStatsStore(cache_dir=cache)
        assert reopened.compute(variant(10), "q").rows == 4
        base.close()

    def test_uncopyable_parameters_render_the_template(self, base_source):
        class NoCopy(int):
            def __deepcopy__(self, memo):
                raise TypeError("cannot copy")

        source = base_source.create_sql_expr_source(
            {"q": "base"}, materialize=False, params={"q": [NoCopy(2)]},
            sql_expr="SELECT * FROM {table} WHERE i < $1",
        )
        assert len(source.get("q")) == 2
        store = TableStatsStore(cache_dir=None)
        stats = store.compute(source, "q")
        assert (stats.rows, [c.name for c in stats.columns]) == (2, ["i"])
        assert not store._memory and not store._inflight


class TestInFlightProfiles:

    def test_concurrent_misses_profile_once(self, duckdb_source, joined):
        store = TableStatsStore(cache_dir=None, concurrency=4)
        hold = _Hold(store.profiler.profile)
        with patch.object(store.profiler, "profile", side_effect=hold), ThreadPoolExecutor(2) as pool:
            first = pool.submit(store.compute, duckdb_source, "orders")
            assert hold.entered.wait(10)
            second = pool.submit(store.compute, duckdb_source, "orders")
            assert joined.wait(10)
            hold.release.set()
            assert first.result(10) is second.result(10)
        assert hold.calls == 1

    async def test_async_callers_join_a_sync_profile(self, duckdb_source, joined):
        store = TableStatsStore(cache_dir=None)
        hold = _Hold(store.profiler.profile)
        with patch.object(store.profiler, "profile", side_effect=hold), ThreadPoolExecutor(1) as pool:
            owner = pool.submit(store.compute, duckdb_source, "orders")
            assert await asyncio.to_thread(hold.entered.wait, 10)
            [task] = store.schedule(duckdb_source, ["orders"])
            assert await asyncio.to_thread(joined.wait, 10)
            hold.release.set()
            assert await asyncio.wait_for(task, 10) is owner.result(10)
        assert hold.calls == 1

    async def test_cancelled_waiter_leaves_the_profile_running(self, duckdb_source):
        store = TableStatsStore(cache_dir=None)
        hold = _Hold(store.profiler.profile)
        with patch.object(store.profiler, "profile", side_effect=hold):
            [first] = store.schedule(duckdb_source, ["orders"])
            assert await asyncio.to_thread(hold.entered.wait, 10)
            [second] = store.schedule(duckdb_source, ["orders"])
            ensured = asyncio.ensure_future(store.ensure(duckdb_source, ["orders"]))
            await asyncio.sleep(0)
            first.cancel()
            await asyncio.sleep(0)
            assert not second.done()
            # A new caller joins the running profile rather than starting another.
            [again] = store.schedule(duckdb_source, ["orders"])
            hold.release.set()
            stats = await asyncio.wait_for(second, 10)
            assert await asyncio.wait_for(again, 10) is stats
            assert (await asyncio.wait_for(ensured, 10))["orders"] is stats
        assert first.cancelled()
        assert stats.rows == 4
        assert store.get(duckdb_source, "orders") is stats
        assert hold.calls == 1


class TestInvalidationFence:

    def _update_during_profile(self, store, source, invalidate):
        hold = _Hold(store.profiler.profile)
        with patch.object(store.profiler, "profile", side_effect=hold), ThreadPoolExecutor(1) as pool:
            running = pool.submit(store.compute, source, "orders")
            assert hold.entered.wait(10)
            source._connection.execute("UPDATE orders SET amount = amount + 1000")
            invalidate()
            hold.release.set()
            assert running.result(10).column("amount").min == 0.001234

    @pytest.mark.parametrize("scope", ["table", "source", "clear"])
    def test_invalidation_during_profile_is_not_overwritten(self, duckdb_source, scope):
        store = TableStatsStore(cache_dir=None)
        invalidate = {
            "table": lambda: store.invalidate(duckdb_source, "orders"),
            "source": lambda: store.invalidate(duckdb_source),
            "clear": store.clear,
        }[scope]
        self._update_during_profile(store, duckdb_source, invalidate)
        assert store.get(duckdb_source, "orders") is None
        assert store.compute(duckdb_source, "orders").column("amount").min == 1000.001234

    def test_invalidation_during_profile_is_not_persisted(self, tmp_path):
        source = _orders_file_source(tmp_path)
        cache = tmp_path / "cache"
        store = TableStatsStore(cache_dir=cache)
        self._update_during_profile(store, source, lambda: store.invalidate(source, "orders"))
        assert not list(cache.glob("*.json"))
        assert store.get(source, "orders") is None
        source.close()

    def test_invalidation_during_persistence_keeps_the_fresh_file(self, tmp_path):
        source = _orders_file_source(tmp_path)
        cache = tmp_path / "cache"
        store = TableStatsStore(cache_dir=cache)
        hold = _Hold(TableStatsStore._write_temporary, first=1)
        with patch.object(store, "_write_temporary", side_effect=hold), ThreadPoolExecutor(1) as pool:
            stale = pool.submit(store.compute, source, "orders")
            # The temporary file is written; the final locked check is next.
            assert hold.entered.wait(10)
            source._connection.execute("UPDATE orders SET amount = amount + 1000")
            store.invalidate(source, "orders")
            fresh = store.compute(source, "orders")
            assert fresh.column("amount").min == 1000.001234
            hold.release.set()
            assert stale.result(10).column("amount").min == 0.001234
        assert store.get(source, "orders") is fresh
        assert not list(cache.glob("*.tmp"))
        assert len(list(cache.glob("*.json"))) == 1
        with patch.object(TableProfiler, "profile", side_effect=AssertionError("recomputed")):
            reopened = TableStatsStore(cache_dir=cache).compute(source, "orders")
        assert reopened.column("amount").min == 1000.001234
        source.close()

    def test_invalidation_starts_a_new_profile(self, duckdb_source):
        store = TableStatsStore(cache_dir=None)
        hold = _Hold(store.profiler.profile, first=1)
        with patch.object(store.profiler, "profile", side_effect=hold), ThreadPoolExecutor(1) as pool:
            stale = pool.submit(store.compute, duckdb_source, "orders")
            assert hold.entered.wait(10)
            duckdb_source._connection.execute("UPDATE orders SET amount = amount + 1000")
            store.invalidate(duckdb_source, "orders")
            # The stale profile stays held until the fresh one has published.
            fresh = store.compute(duckdb_source, "orders")
            assert store.get(duckdb_source, "orders") is fresh
            hold.release.set()
            assert stale.result(10).column("amount").min == 0.001234
        assert fresh.column("amount").min == 1000.001234
        assert store.get(duckdb_source, "orders") is fresh
        assert hold.calls == 2

    def test_reload_during_invalidation_sees_the_new_data(self, tmp_path, blind_tokens):
        source = _blind_source(tmp_path, 2)
        cache = tmp_path / "cache"
        store = TableStatsStore(cache_dir=cache)
        assert store.compute(_bound(source, _CSV_SQL, ["data", 10]), "q").rows == 2
        _refill(source, 4)
        hold = _Hold(Path.unlink, before=True, first=1, when=lambda path, **kw: path.suffix == ".json")
        with patch.object(Path, "unlink", autospec=True, side_effect=hold), ThreadPoolExecutor(2) as pool:
            invalidating = pool.submit(store.invalidate, _bound(source, _CSV_SQL, ["data", 10]), "q")
            # The generation has advanced and the file is about to go.
            assert hold.entered.wait(10)
            reader = pool.submit(store.compute, _bound(source, _CSV_SQL, ["data", 10]), "q")
            with pytest.raises(FutureTimeout):
                reader.result(0.2)
            hold.release.set()
            invalidating.result(10)
            assert reader.result(10).rows == 4
        assert store.compute(_bound(source, _CSV_SQL, ["data", 10]), "q").rows == 4
        source.close()


def _orders_file_source(tmp_path):
    source = DuckDBSource(uri=str(tmp_path / "shop.duckdb"), read_only=False)
    source._connection.execute("CREATE TABLE orders AS SELECT 0.001234::DOUBLE AS amount UNION ALL SELECT 5.0")
    source.tables = {"orders": "SELECT * FROM orders"}
    return source


class TestCacheableShapes:
    """
    Statistics are cached only when the SQL renders, parses and reads
    nothing but plain references to stored tables the source lists, or
    literal VALUES; anything else is profiled afresh and kept nowhere.
    """

    @pytest.mark.parametrize("definition, sql_expr, params, cached", [
        ("base", "WITH base AS (SELECT * FROM main.{table} WHERE i >= 0) SELECT * FROM base", None, True),
        ("base", "SELECT * FROM {table} WHERE i >= 0", None, True),
        ("base", "SELECT * FROM {table} WHERE i >= $1", [0], True),
        ("SELECT * FROM base JOIN (SELECT i AS j FROM base) AS s ON i = j", None, None, True),
        ("unlisted", None, None, False),
        ("SELECT * FROM memory.main.base", None, None, False),
        ("over_base", None, None, False),
        ("over_csv", None, None, False),
        ("read_csv_auto('<csv>')", None, None, False),
        ("SELECT * FROM LATERAL read_csv_auto('<csv>')", None, None, False),
        ("SELECT * FROM LATERAL query_table($1)", None, ["base"], False),
        ("SELECT * FROM base, LATERAL (SELECT * FROM read_csv_auto('<csv>')) AS f", None, None, False),
        ("SELECT * FROM base WHERE i < (SELECT count(*) FROM read_csv_auto('<csv>'))", None, None, False),
        ("SELECT * FROM '<csv>'", None, None, False),
        ("read_csv_auto('<dir>/*.csv')", None, None, False),
        ("read_csv_auto($1)", None, ["<csv>"], False),
        ("query_table($1)", None, ["base"], False),
        ("range(3)", None, None, False),
        ("SELECT * FROM (VALUES (1)) AS v(i)", None, None, True),
        ("SELECT * FROM (VALUES ((SELECT count(*) FROM read_csv_auto('<csv>')))) AS v(i)", None, None, False),
    ], ids=[
        "cte-shadowing-its-table", "filtered", "bound", "join-and-subquery", "unlisted-table", "catalog",
        "view", "view-over-file", "file", "lateral-file", "lateral-table-function", "lateral-subquery",
        "scalar-subquery-file", "replacement-scan", "glob", "bound-file", "bound-table-function", "series",
        "values", "values-reading-a-file",
    ])
    def test_statistics_are_fresh_or_not_cached(self, tmp_path, definition, sql_expr, params, cached):
        csv = tmp_path / "data" / "a.csv"
        csv.parent.mkdir()
        _write_csv(csv, 2)

        def fill(value):
            return value.replace("<csv>", str(csv)).replace("<dir>", str(csv.parent)) if isinstance(value, str) else value

        base = DuckDBSource(uri=":memory:")
        connection = base._connection
        connection.execute("CREATE TABLE base AS SELECT range::INTEGER AS i FROM range(2)")
        connection.execute("CREATE TABLE unlisted AS SELECT * FROM base")
        connection.execute("CREATE VIEW over_base AS SELECT * FROM base")
        connection.execute(f"CREATE VIEW over_csv AS SELECT * FROM read_csv_auto('{csv}')")
        base.tables = {name: f"SELECT * FROM {name}" for name in ("base", "over_base", "over_csv")}
        kwargs = {"sql_expr": sql_expr} if sql_expr else {}
        if params:
            kwargs["params"] = {"q": [fill(p) for p in params]}

        def derive():
            return base.create_sql_expr_source({"q": fill(definition)}, materialize=False, **kwargs)

        source = derive()
        store = TableStatsStore(cache_dir=None)
        assert store.compute(source, "q").rows == len(source.get("q"))
        assert (store.get(source, "q") is not None) == cached
        connection.execute("INSERT INTO base VALUES (2)")
        connection.execute("INSERT INTO unlisted VALUES (2)")
        _write_csv(csv, 3)
        # A fresh source, since `get` caches what it read.
        assert store.compute(source, "q").rows == len(derive().get("q"))
        base.close()

    @pytest.mark.parametrize("name", ["base", "BASE", "main.base", '"Base"', 'main."base"', "db.main.base", " base "])
    def test_table_spellings_are_one_table(self, name):
        assert stats_module._table_id(name) == "base"

    @pytest.mark.parametrize("tables, sql, expected", [
        (["proj.ds.events"], "SELECT * FROM proj.ds.events WHERE x > 0", {"events"}),
        (["proj.ds.events"], "SELECT * FROM `proj.ds.Events`", {"events"}),
        (["proj.ds.events"], "SELECT * FROM proj.ds.other", None),
        (None, "SELECT * FROM proj.ds.events", {"events"}),
        (None, "SELECT * FROM UNNEST([1, 2])", None),
    ], ids=["listed", "quoted", "unlisted", "whole-database", "unnest"])
    def test_remote_engines_track_qualified_tables(self, tables, sql, expected):
        source = types.SimpleNamespace(tables=tables, dialect="bigquery", get_tables=lambda: list(tables or []))
        dependencies = StatsAdapter(source)._dependencies(sql)
        assert dependencies == (None if expected is None else frozenset(expected))

    @pytest.mark.parametrize("reopen", [False, True], ids=["memory", "disk"])
    @pytest.mark.parametrize("name", ["data", "DATA", "main.data", '"data"', "main.DATA"])
    def test_invalidating_a_read_table_drops_its_readers(self, tmp_path, blind_tokens, name, reopen):
        source = _blind_source(tmp_path, 2)
        cache = tmp_path / "cache"
        store = TableStatsStore(cache_dir=cache, max_entries=1)

        def below(limit):
            # Listed qualified, as a derived source would rename it.
            source.tables = {"main.data": "SELECT * FROM main.data", "q": f"SELECT * FROM data WHERE i < {limit}"}
            return source

        assert (store.compute(below(10), "q").rows, store.compute(below(20), "q").rows) == (2, 2)
        assert len(list(cache.glob("*.json"))) == 2
        _refill(source, 4)
        store.invalidate(source, name)
        assert not store._memory
        assert not list(cache.glob("*.json"))
        if reopen:
            store = TableStatsStore(cache_dir=cache)
        assert store.compute(below(10), "q").rows == 4
        assert store.compute(below(20), "q").rows == 4
        source.close()

    @pytest.mark.parametrize("name", ["q", "Q", '"q"', "main.q"])
    def test_invalidating_a_reader_by_any_spelling_drops_it(self, tmp_path, blind_tokens, name):
        source = _blind_source(tmp_path, 2)
        derived = _bound(source, _CSV_SQL, ["data", 10])
        cache = tmp_path / "cache"
        store = TableStatsStore(cache_dir=cache)
        assert store.compute(derived, "q").rows == 2
        _refill(source, 4)
        store.invalidate(derived, name)
        assert not store._memory
        assert not list(cache.glob("*.json"))
        assert TableStatsStore(cache_dir=cache).compute(derived, "q").rows == 4
        source.close()

    @pytest.mark.parametrize("read", ["v", "base"], ids=["view", "table"])
    def test_sqlite_views_are_not_cached(self, tmp_path, read):
        pytest.importorskip("sqlalchemy")
        path = tmp_path / "db.sqlite"
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute("CREATE TABLE base (i INTEGER)")
            conn.executemany("INSERT INTO base VALUES (?)", [(0,), (1,)])
            conn.execute("CREATE VIEW v AS SELECT * FROM base")
        source = SQLAlchemySource(url=f"sqlite:///{path}").create_sql_expr_source({
            "base": "SELECT * FROM base", "v": "SELECT * FROM v", "q": f"SELECT * FROM {read} WHERE i >= 0",
        })
        store = TableStatsStore(cache_dir=tmp_path / "cache")
        assert store.compute(source, "q").rows == 2
        assert (store.get(source, "q") is not None) == (read == "base")
        mtime = path.stat().st_mtime_ns
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute("INSERT INTO base VALUES (2)")
        # Restored, so only invalidation can reveal the insert.
        os.utime(path, ns=(mtime, mtime))
        store.invalidate(source, "base")
        assert store.compute(source, "q").rows == 3
        assert TableStatsStore(cache_dir=tmp_path / "cache").compute(source, "q").rows == 3

    def test_render_failures_cache_nothing(self, tmp_path):
        base = DuckDBSource(uri=str(tmp_path / "base.duckdb"), read_only=False)
        base._connection.execute("CREATE TABLE base AS SELECT range::INTEGER AS i FROM range(2)")
        source = base.create_sql_expr_source({"q": "base"}, materialize=False, sql_expr="SELECT * FROM {table} WHERE (")
        with pytest.raises(sqlglot.errors.ParseError):
            source.get("q")
        cache = tmp_path / "cache"
        store = TableStatsStore(cache_dir=cache)
        with pytest.raises(sqlglot.errors.ParseError):
            store.compute(source, "q")
        assert asyncio.run(store.ensure(source, ["q"])) == {}
        assert store.get(source, "q") is None
        assert not store._memory
        assert not list(cache.glob("*.json"))
        base.close()

    def test_invalidating_a_read_table_during_a_profile_is_not_published(self, base_source):
        store = TableStatsStore(cache_dir=None)
        derived = _bound(base_source, "SELECT i FROM base WHERE i < ?", [2])
        hold = _Hold(store.profiler.profile, first=1)
        with patch.object(store.profiler, "profile", side_effect=hold), ThreadPoolExecutor(1) as pool:
            running = pool.submit(store.compute, derived, "q")
            assert hold.entered.wait(10)
            store.invalidate(base_source, "base")
            hold.release.set()
            assert running.result(10).rows == 2
        assert store.get(derived, "q") is None
