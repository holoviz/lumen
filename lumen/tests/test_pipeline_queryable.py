"""Tests for lean public lumen.Pipeline implementing FlowDash's Queryable protocol."""

from __future__ import annotations

import datetime as dt
import sqlite3

import narwhals as nw
import numpy as np
import pandas as pd
import pytest

from panel_flowdash import (
    ColumnMeta, Predicate, Queryable, Selection, as_queryable, columns_of,
    geometry, is_queryable,
)
from panel_flowdash.global_filters import (
    column_options, column_span, filter_frame_checked,
)
from panel_flowdash.port_types import single_number
from panel_flowdash.queryable import (
    deliver_for_port, queryable_dataset, queryable_span, to_pandas_frame,
)

from lumen.data.predicates import (
    And, Between, Compare, Contains, Eq, In, Not, Or, PredicateError, Within,
    compile_predicate, from_lumen_condition,
)
from lumen.pipeline import Pipeline
from lumen.sources.base import InMemorySource
from lumen.transforms.sql import MetricAggregate, SQLGroupBy, SQLLimit

BASE_ROWS = {
    "state": ["TX", "OK", "TX", "CA", None],
    "year": [2001, 2005, 2010, 2020, 2021],
    "mw": [1.0, 2.5, 3.0, 4.5, 5.0],
    "active": [True, False, True, True, False],
    "day": [
        dt.date(2025, 1, 1),
        dt.date(2025, 1, 2),
        dt.date(2025, 1, 3),
        dt.date(2025, 1, 4),
        dt.date(2025, 1, 5),
    ],
    "ts": [
        dt.datetime(2025, 1, 1, 0, 0),
        dt.datetime(2025, 1, 2, 0, 0),
        dt.datetime(2025, 1, 3, 0, 0),
        dt.datetime(2025, 1, 4, 0, 0),
        dt.datetime(2025, 1, 5, 0, 0),
    ],
}


def _orders_source():
    """1000 orders, the first 200 in the west, and a ``sales`` table in two schemas with different ids."""
    pytest.importorskip("duckdb")
    from lumen.sources.duckdb import DuckDBSource

    src = DuckDBSource(uri=":memory:", tables={
        "orders": "SELECT * FROM orders", "sales": "SELECT * FROM sales", "west.sales": "SELECT * FROM west.sales",
    })
    src._connection.execute(
        "CREATE TABLE orders AS SELECT i::INTEGER AS id, CASE WHEN i < 200 THEN 'west' ELSE 'east' END AS region, "
        "(i % 7)::INTEGER AS amount FROM range(1000) t(i)"
    )
    src._connection.execute("CREATE SCHEMA west")
    src._connection.execute("CREATE TABLE west.sales AS SELECT 11 AS id, 'a' AS kind")
    src._connection.execute("CREATE TABLE sales AS SELECT 22 AS id, 'a' AS kind")
    return src


def _prefiltered_pipeline(sql: str) -> Pipeline:
    # Created first: it skips without DuckDB, which importing the metrics module needs.
    src = _orders_source()
    from lumen.flowdash.metrics import MetricPreFilter

    query = src.create_sql_expr_source({"q": sql}, materialize=False)
    tables = {"orders": ["id", "region", "amount"], "sales": ["id", "kind"], "west.sales": ["id", "kind"]}
    return Pipeline(source=query, table="q", sql_transforms=[MetricPreFilter(tables=tables, write="duckdb")])


def _rows(pipeline: Pipeline) -> list[tuple]:
    return sorted(tuple(row) for row in pipeline.to_frame().to_pandas().itertuples(index=False, name=None))


def _make_duckdb_pipeline() -> Pipeline:
    pytest.importorskip("duckdb")
    from lumen.sources.duckdb import DuckDBSource

    df = pd.DataFrame(BASE_ROWS)
    df["ts"] = pd.to_datetime(df["ts"])
    src = DuckDBSource(uri=":memory:", tables={"fleet": "SELECT * FROM fleet"})
    src._connection.register("_fleet_df", df)
    src._connection.execute(
        "CREATE TABLE fleet AS SELECT "
        "state::VARCHAR AS state, "
        "year::INTEGER AS year, "
        "mw::DOUBLE AS mw, "
        "active::BOOLEAN AS active, "
        "CAST(day AS DATE) AS day, "
        "CAST(ts AS TIMESTAMP) AS ts "
        "FROM _fleet_df"
    )
    src._connection.unregister("_fleet_df")
    src.metadata = {
        "fleet": {
            "columns": {
                "mw": {"label": "Capacity", "units": "MW", "description": "Rated capacity"},
                "state": {"description": "Two-letter state code"},
            }
        }
    }
    return Pipeline(source=src, table="fleet")


def _make_sqlite_pipeline(tmp_path) -> Pipeline:
    sqlalchemy = pytest.importorskip("sqlalchemy")
    assert sqlalchemy is not None
    from lumen.sources.sqlalchemy import SQLAlchemySource

    db_path = tmp_path / "fleet.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE fleet ("
        "state TEXT, year INTEGER, mw REAL, active BOOLEAN, day TEXT, ts TEXT)"
    )
    rows = [
        (
            BASE_ROWS["state"][i],
            BASE_ROWS["year"][i],
            BASE_ROWS["mw"][i],
            int(BASE_ROWS["active"][i]),
            BASE_ROWS["day"][i].isoformat(),
            BASE_ROWS["ts"][i].isoformat(sep=" "),
        )
        for i in range(5)
    ]
    conn.executemany("INSERT INTO fleet VALUES (?, ?, ?, ?, ?, ?)", rows)
    conn.commit()
    conn.close()

    src = SQLAlchemySource(url=f"sqlite:///{db_path}", tables=["fleet"])
    # SQLite stores booleans as 0/1 ints; tag schema so Queryable sees boolean cleanly
    schema = src.get_schema("fleet")
    schema["active"] = {"type": "boolean"}
    return Pipeline(source=src, table="fleet", schema=schema)


def _make_pandas_pipeline() -> Pipeline:
    df = pd.DataFrame(BASE_ROWS)
    df["ts"] = pd.to_datetime(df["ts"])
    src = InMemorySource(tables={"fleet": df})
    return Pipeline(source=src, table="fleet")


@pytest.fixture(params=["duckdb", "sqlite", "pandas"])
def backend_pipeline(request, tmp_path):
    if request.param == "duckdb":
        return request.param, _make_duckdb_pipeline()
    if request.param == "sqlite":
        return request.param, _make_sqlite_pipeline(tmp_path)
    return request.param, _make_pandas_pipeline()




class TestPipelineQueryableConformance:
    def test_selection_ops(self, backend_pipeline):
        backend, pipeline = backend_pipeline
        ops = pipeline.predicate_ops()
        assert {"in", "range"} <= ops
        assert ("within" in ops) == (backend != "pandas")

    @pytest.mark.parametrize("spatial", [False, True])
    def test_lasso_filters_before_limit(self, spatial):
        pipeline = _make_duckdb_pipeline()
        if spatial:
            import duckdb

            try:
                pipeline.source.connection.execute("LOAD spatial")
            except duckdb.Error:
                pytest.skip("DuckDB spatial not installed")
        pipeline.sql_transforms = [SQLLimit(limit=1)]
        polygon = geometry.Polygon([(2005, 2), (2015, 2), (2015, 4), (2005, 4)])
        selected, missed = pipeline.apply_filters([Predicate("year", "within", (polygon,), y="mw")])
        assert not missed
        sql = selected.compiled_sql().upper()
        assert "BETWEEN" in sql and ("ST_CONTAINS" if spatial else "CASE") in sql
        assert selected.to_frame()["year"].to_list() == [2010]

    @pytest.mark.parametrize("grouped", [False, True])
    def test_within_filters_metric_input_not_aggregated_values(self, grouped):
        source = _make_duckdb_pipeline().source
        step = MetricAggregate(
            columns=["year", "mw"], dimensions=[("date_key", "year")] if grouped else [],
            measures=[("capacity", "SUM(mw)")], read="duckdb", write="duckdb",
        )
        pipeline = Pipeline(source=source, table="fleet", sql_transforms=[step])
        brush = Predicate("date_key" if grouped else "year", "within", (geometry.Box(2001, 1, 2010, 3),), y="mw")
        selected, missed = pipeline.apply_filters([brush])
        assert not missed
        assert selected.to_frame()["capacity"].sum() == 6.5

    def test_within_rejects_an_invalid_shape(self):
        with pytest.raises(PredicateError, match="shape"):
            Within("year", "mw", object())

    def test_within_rejects_unknown_sql_placeholders(self, monkeypatch):
        monkeypatch.setattr(geometry, "within_sql", lambda *args, **kwargs: "x > 0 AND other < 1")
        with pytest.raises(PredicateError, match="other"):
            compile_predicate(Within("year", "mw", geometry.Box(0, 0, 1, 1)))

    def test_within_needs_two_numeric_columns_and_a_sql_source(self):
        for pipeline, y in [(_make_duckdb_pipeline(), "absent"), (_make_duckdb_pipeline(), "state"),
                            (_make_pandas_pipeline(), "mw")]:
            predicate = Predicate("year", "within", (geometry.Box(2000, 0, 2019, 3),), y=y)
            selected, missed = pipeline.apply_filters([predicate])
            assert selected is pipeline
            assert len(missed) == 1

    def test_protocol_and_dual_schema_and_metadata(self):
        p = _make_duckdb_pipeline()
        assert isinstance(p, Queryable)
        assert is_queryable(p)
        assert as_queryable(p) is p
        assert p.to_dataset() is None
        assert queryable_dataset(p) is None

        # Legacy dict access still works
        assert "state" in p.schema
        assert isinstance(p.schema, dict)
        assert list(c for c in p.schema if c != "__len__") == [
            "state", "year", "mw", "active", "day", "ts"
        ]

        # Queryable callable schema() returns ColumnMeta with catalog labels/units/descriptions
        meta = p.schema()
        assert list(meta) == ["state", "year", "mw", "active", "day", "ts"]
        assert all(isinstance(v, ColumnMeta) for v in meta.values())
        assert meta["state"].kind == "string"
        assert meta["state"].attrs["description"] == "Two-letter state code"
        assert meta["year"].kind == "integer"
        assert meta["mw"].kind == "number"
        assert meta["mw"].label == "Capacity"
        assert meta["mw"].units == "MW"
        assert meta["mw"].attrs["description"] == "Rated capacity"
        assert meta["active"].kind == "boolean"
        assert meta["day"].kind == "date"
        assert meta["ts"].kind == "datetime"

    def test_distinct_values_and_column_span(self, backend_pipeline):
        _, p = backend_pipeline
        assert p.distinct_values("state") == ["CA", "OK", "TX"]
        assert len(p.distinct_values("year", limit=2)) == 2
        assert p.distinct_values("year", limit=0) == []
        with pytest.raises(KeyError):
            p.distinct_values("missing")

        assert p.column_span("year") == (2001, 2021)
        assert p.column_span("mw") == (1.0, 5.0)
        assert p.column_span("day") == (dt.date(2025, 1, 1), dt.date(2025, 1, 5))
        assert p.column_span("ts") == (dt.datetime(2025, 1, 1), dt.datetime(2025, 1, 5))
        assert p.column_span("state") is None
        assert p.column_span("active") is None
        assert queryable_span(p, "year") == (2001, 2021)

    def test_all_flowdash_predicates_and_immutability(self, backend_pipeline):
        _, p = backend_pipeline

        def years(preds):
            fq, unapplied = p.apply_filters(preds)
            assert unapplied == [], f"Unexpected unapplied: {unapplied}"
            frame = fq.to_frame()
            assert isinstance(frame, nw.DataFrame)
            return sorted(frame["year"].to_list())

        assert years([Predicate("state", "eq", "TX")]) == [2001, 2010]
        assert years([Predicate("state", "ne", "TX")]) == [2005, 2020]
        assert years([Predicate("state", "eq", None)]) == [2021]
        assert years([Predicate("state", "ne", None)]) == [2001, 2005, 2010, 2020]
        assert years([Predicate("state", "in", ("OK", "CA"))]) == [2005, 2020]
        assert years([Predicate("state", "in", ())]) == []
        assert years([Predicate("state", "in", ("TX", None))]) == [2001, 2010, 2021]
        assert years([Predicate("state", "in", (None,))]) == [2021]
        assert years([Predicate("state", "not_in", ())]) == [2001, 2005, 2010, 2020, 2021]
        assert years([Predicate("state", "not_in", ("TX", "OK"))]) == [2020]
        assert years([Predicate("state", "not_in", ("TX", None))]) == [2005, 2020]
        assert years([Predicate("state", "not_in", (None,))]) == [2001, 2005, 2010, 2020]
        assert years([Predicate("state", "is_null")]) == [2021]
        assert years([Predicate("state", "is_not_null")]) == [2001, 2005, 2010, 2020]
        assert years([Predicate("state", "contains", "T")]) == [2001, 2010]
        assert years([Predicate("year", "lt", 2010)]) == [2001, 2005]
        assert years([Predicate("year", "le", 2010)]) == [2001, 2005, 2010]
        assert years([Predicate("year", "gt", 2010)]) == [2020, 2021]
        assert years([Predicate("year", "ge", 2010)]) == [2010, 2020, 2021]
        assert years([Predicate("year", "range", (2005, 2020), closed="both")]) == [2005, 2010, 2020]
        assert years([Predicate("year", "range", (2005, 2020), closed="left")]) == [2005, 2010]
        assert years([Predicate("year", "range", (2005, 2020), closed="right")]) == [2010, 2020]
        assert years([Predicate("year", "range", (2005, 2020), closed="neither")]) == [2010]
        assert years([Predicate("year", "range", (None, 2005))]) == [2001, 2005]
        assert years([Predicate("year", "range", (2020, None))]) == [2020, 2021]
        assert years([Predicate("year", "range", ("2005", "2010"))]) == [2005, 2010]
        assert years([Predicate("active", "eq", True)]) == [2001, 2010, 2020]
        assert years([Predicate("day", "range", ("2025-01-02", "2025-01-04"))]) == [2005, 2010, 2020]
        assert years([Predicate("ts", "range", ("2025-01-02", "2025-01-04"))]) == [2005, 2010, 2020]

        # Typed boolean combinators (And / Or / Not), including SQL 3-valued NULL semantics
        combo = And((Or((Eq("state", "TX"), Eq("state", "CA"))), Not(Compare("year", "<", 2010))))
        assert years([combo]) == [2010, 2020]
        # NULL state row (2021) is excluded by NOT (state = 'TX') on all 3 backends
        assert years([Not(Eq("state", "TX"))]) == [2005, 2020]
        assert years([Not(In("state", ("TX", None)))]) == [2005, 2020]
        assert years([Not(Contains("state", "T"))]) == [2005, 2020]

        # Original pipeline was never mutated; per-view branching is completely independent
        p_tx, _ = p.apply_filters([Predicate("state", "eq", "TX")])
        p_ca, _ = p.apply_filters([Predicate("state", "eq", "CA")])
        assert len(p.to_frame()) == 5
        assert sorted(p_tx.to_frame()["year"].to_list()) == [2001, 2010]
        assert sorted(p_ca.to_frame()["year"].to_list()) == [2020]
        assert p.predicates == ()

        # limit handling (including limit=0)
        limited = p.to_frame(limit=2)
        assert isinstance(limited, nw.DataFrame)
        assert len(limited) == 2
        empty = p.to_frame(limit=0)
        assert isinstance(empty, nw.DataFrame)
        assert len(empty) == 0
        assert list(empty.columns) == ["state", "year", "mw", "active", "day", "ts"]
        with pytest.raises(ValueError, match="non-negative"):
            p.to_frame(limit=-1)

    def test_unapplied_filters_returned_with_reasons(self, backend_pipeline):
        _, p = backend_pipeline
        filtered, unapplied = p.apply_filters(
            [
                Predicate("state", "in", ("TX",)),
                Predicate("missing_col", "eq", 1),
                Predicate("state", "range", (1, 10)),
                Predicate("year", "eq", 2001, nearest=True),
                Predicate("year", "lt", None),
                Predicate("active", "range", (False, True)),
                Predicate("year", "contains", "20"),
            ]
        )
        assert sorted(filtered.to_frame()["year"].to_list()) == [2001, 2010]
        reasons = {u.column: u.reason for u in unapplied}
        assert len(unapplied) == 6
        assert reasons["missing_col"] == "no column 'missing_col'"
        assert "cannot compare" in reasons["state"]
        assert "no range" in reasons["active"]
        assert any("gridded" in u.reason for u in unapplied if u.column == "year")




class TestSQLiteTextDatesOnPipeline:
    def test_sqlite_text_date_range_and_midnight_bounds(self, tmp_path):
        pytest.importorskip("sqlalchemy")
        from lumen.sources.sqlalchemy import SQLAlchemySource

        db_path = tmp_path / "dates.db"
        conn = sqlite3.connect(db_path)
        conn.execute("CREATE TABLE events (id INTEGER, d TEXT)")
        conn.executemany(
            "INSERT INTO events VALUES (?, ?)",
            [
                (1, "2001-05-16 12:00:00"),
                (2, "2001-05-17"),
                (3, "2001-05-17 00:00:00"),
                (4, "2001-05-17 23:59:59.500"),
                (5, "2001-05-18"),
                (6, "2001-05-19 08:00:00"),
            ],
        )
        conn.commit()
        conn.close()

        src = SQLAlchemySource(url=f"sqlite:///{db_path}", tables=["events"])
        p = Pipeline(source=src, table="events")

        # Whole-day date range keeps bare '2001-05-17', midnight, fractional last second, and '2001-05-18'
        p_range, unapplied = p.apply_filters([Predicate("d", "range", (dt.date(2001, 5, 17), dt.date(2001, 5, 18)))])
        assert unapplied == []
        assert sorted(p_range.to_frame()["id"].to_list()) == [2, 3, 4, 5]

        # Midnight datetime equality matches both '2001-05-17' and '2001-05-17 00:00:00'
        p_eq, unapplied = p.apply_filters([Predicate("d", "eq", dt.datetime(2001, 5, 17, 0, 0))])
        assert unapplied == []
        assert sorted(p_eq.to_frame()["id"].to_list()) == [2, 3]

        # Midnight >= includes bare date '2001-05-17'
        p_ge, unapplied = p.apply_filters([Predicate("d", "ge", dt.datetime(2001, 5, 17, 0, 0))])
        assert unapplied == []
        assert sorted(p_ge.to_frame()["id"].to_list()) == [2, 3, 4, 5, 6]

        # Midnight <= includes bare date '2001-05-17' and '2001-05-17 00:00:00'
        p_le, unapplied = p.apply_filters([Predicate("d", "le", dt.datetime(2001, 5, 17, 0, 0))])
        assert unapplied == []
        assert sorted(p_le.to_frame()["id"].to_list()) == [1, 2, 3]




class TestAggregationAndMetricPushdown:
    def test_metric_aggregate_pushes_dimensions_grain_ranges_and_base_columns(self):
        pytest.importorskip("duckdb")
        from lumen.sources.duckdb import DuckDBSource

        df = pd.DataFrame({
            "state": ["TX", "TX", "CA", "CA"],
            "online_date": pd.to_datetime(["2025-01-01", "2025-01-03", "2025-01-08", "2025-01-15"]),
            "mw": [10.0, 20.0, 30.0, 40.0],
        })
        src = DuckDBSource(uri=":memory:", tables={"turbines": "SELECT * FROM turbines"})
        src._connection.register("_t", df)
        src._connection.execute("CREATE TABLE turbines AS SELECT * FROM _t")
        src._connection.unregister("_t")

        metric_agg = MetricAggregate(
            dimensions=[("online", "DATE_TRUNC('week', online_date)")],
            measures=[("total_mw", "SUM(mw)")],
            columns=["state", "online_date", "mw"],
            temporal=["online"],
            read="duckdb",
            write="duckdb",
        )
        # Deliberately omit explicit schema= to verify auto-narrowing from MetricAggregate
        p = Pipeline(
            source=src,
            table="turbines",
            sql_transforms=[metric_agg, SQLLimit(limit=100, write="duckdb")],
        )
        assert list(p.schema()) == ["online", "total_mw"]

        # 1. Unselected base column ("state") pushes BEFORE MetricAggregate
        p_tx, unapplied = p.apply_filters([Predicate("state", "eq", "TX")])
        assert unapplied == []
        sql_tx = p_tx.compiled_sql()
        assert sql_tx is not None
        assert sql_tx.upper().index("WHERE") < sql_tx.upper().index("GROUP BY")
        assert p_tx.to_frame()["total_mw"].sum() == 30.0

        # 2. The span of a grain-truncated column time dimension is the raw
        #    column's own span (matching #2552), while distinct_values offers
        #    bucket starts, and a range over the span keeps every bucket.
        span = p.column_span("online")
        assert span == (dt.datetime(2025, 1, 1), dt.datetime(2025, 1, 15))
        assert p.distinct_values("online") == [
            dt.datetime(2024, 12, 30),
            dt.datetime(2025, 1, 6),
            dt.datetime(2025, 1, 13),
        ]
        p_span, unapplied = p.apply_filters([Predicate("online", "range", span)])
        assert unapplied == []
        assert p_span.to_frame()["total_mw"].sum() == 100.0
        assert p_tx.column_span("online") == (dt.datetime(2025, 1, 1), dt.datetime(2025, 1, 3))

        # 3. Point / IN predicates on a truncated time dimension filter on the
        #    truncation expression (whole buckets), while range predicates filter
        #    the raw column's rows before aggregation.
        first = dt.datetime(2024, 12, 30)
        p_week, unapplied = p.apply_filters([Predicate("online", "eq", first)])
        assert unapplied == []
        sql = p_week.compiled_sql().upper()
        assert sql.index("WHERE") < sql.index("GROUP BY")
        assert p_week.to_frame()["total_mw"].to_list() == [30.0]

        # A point range on the bucket start only matches raw rows at that instant.
        p_bucket_start, unapplied = p.apply_filters([Predicate("online", "range", (first, first))])
        assert unapplied == []
        assert len(p_bucket_start.to_frame()) == 0
        p_day_one, unapplied = p.apply_filters(
            [Predicate("online", "range", (dt.datetime(2025, 1, 1), dt.datetime(2025, 1, 1)))]
        )
        assert unapplied == []
        assert p_day_one.to_frame()["total_mw"].to_list() == [10.0]

        p_mid, unapplied = p.apply_filters(
            [Predicate("online", "range", (dt.date(2025, 1, 2), dt.date(2025, 1, 10)))]
        )
        assert unapplied == []
        sql_mid = p_mid.compiled_sql().upper()
        assert sql_mid.index("WHERE") < sql_mid.index("GROUP BY")
        assert sorted(p_mid.to_frame()["total_mw"].to_list()) == [20.0, 30.0]

        # 4. MetricAggregate.where is respected by column_span on the raw column.
        metric_filtered = MetricAggregate(
            dimensions=[("online", "DATE_TRUNC('week', online_date)")],
            measures=[("total_mw", "SUM(mw)")],
            where=["online_date >= DATE '2025-01-03'"],
            columns=["state", "online_date", "mw"],
            temporal=["online"],
            read="duckdb",
            write="duckdb",
        )
        p_where = Pipeline(source=src, table="turbines", sql_transforms=[metric_filtered])
        assert p_where.column_span("online") == (dt.datetime(2025, 1, 3), dt.datetime(2025, 1, 15))

        # 5. An expression-defined time dimension (e.g. CAST) keeps bucket span and bucket ranges.
        metric_expr = MetricAggregate(
            dimensions=[("online", "DATE_TRUNC('week', CAST(online_date AS DATE))")],
            measures=[("total_mw", "SUM(mw)")],
            columns=["state", "online_date", "mw"],
            temporal=["online"],
            read="duckdb",
            write="duckdb",
        )
        p_expr = Pipeline(source=src, table="turbines", sql_transforms=[metric_expr])
        assert p_expr.column_span("online") == (dt.datetime(2024, 12, 30), dt.datetime(2025, 1, 13))
        p_expr_mid, unapplied = p_expr.apply_filters(
            [Predicate("online", "range", (dt.date(2025, 1, 2), dt.date(2025, 1, 10)))]
        )
        assert unapplied == []
        assert p_expr_mid.to_frame()["total_mw"].to_list() == [30.0]

        # 6. Aggregate measure filters post-aggregation; column_span stays in
        #    raw-column units restricted to the surviving buckets so a range
        #    over the reported span round-trips.
        p_big, unapplied = p.apply_filters([Predicate("total_mw", "ge", 35.0)])
        assert unapplied == []
        assert p_big.to_frame()["total_mw"].to_list() == [40.0]
        big_span = p_big.column_span("online")
        assert big_span == (dt.datetime(2025, 1, 15), dt.datetime(2025, 1, 15))
        p_big_span, unapplied = p_big.apply_filters([Predicate("online", "range", big_span)])
        assert unapplied == []
        assert p_big_span.to_frame()["total_mw"].to_list() == [40.0]

        p_small, unapplied = p.apply_filters([Predicate("total_mw", "le", 30.0)])
        assert unapplied == []
        small_span = p_small.column_span("online")
        assert small_span == (dt.datetime(2025, 1, 1), dt.datetime(2025, 1, 8))
        p_small_span, unapplied = p_small.apply_filters([Predicate("online", "range", small_span)])
        assert unapplied == []
        assert p_small_span.to_frame()["total_mw"].to_list() == [30.0, 30.0]

        p_empty, unapplied = p.apply_filters([Predicate("total_mw", "ge", 100.0)])
        assert unapplied == []
        assert p_empty.column_span("online") is None

    @pytest.mark.parametrize("predicates, expected", [
        ((Eq("state", "TX"), Between("month", dt.datetime(2025, 1, 10), dt.datetime(2025, 3, 1))), [20, 40]),
        ((Compare("month", ">=", dt.datetime(2025, 1, 10)), Compare("month", "<", dt.datetime(2025, 2, 1))), [25]),
        ((Between("month", dt.datetime(2025, 1, 10), dt.datetime(2025, 3, 1)), Compare("total", ">", 20)), [25, 40]),
        ((Between("month", dt.datetime(2025, 1, 1), dt.datetime(2025, 1, 31), bucket=True), Eq("state", "TX")), [30]),
    ], ids=["other-column", "partial-month", "measure", "bucket"])
    def test_and_on_a_metric_filters_like_its_members(self, predicates, expected):
        pytest.importorskip("duckdb")
        from lumen.sources.duckdb import DuckDBSource

        df = pd.DataFrame({
            "ts": pd.to_datetime(["2025-01-05", "2025-01-20", "2025-01-25", "2025-02-10"]),
            "state": ["TX", "TX", "CA", "TX"],
            "v": [10, 20, 5, 40],
        })
        monthly = MetricAggregate(
            dimensions=[("month", "DATE_TRUNC('month', ts)")],
            measures=[("total", "SUM(v)")],
            columns=["ts", "state", "v"],
            temporal=["month"],
            read="duckdb",
            write="duckdb",
        )
        p = Pipeline(source=DuckDBSource.from_df({"t": df}), table="t", sql_transforms=[monthly])
        first, *rest = predicates
        for filters in (predicates, [And(predicates)], [And((first, And(tuple(rest))))]):
            filtered, unapplied = p.apply_filters(filters)
            assert unapplied == []
            assert sorted(filtered.to_frame()["total"].to_list()) == expected

    def _monthly(self, dimension="month", **columns):
        pytest.importorskip("duckdb")
        from lumen.sources.duckdb import DuckDBSource

        df = pd.DataFrame({
            "ts": pd.to_datetime(["2025-01-05", "2025-01-20", "2025-02-10"]),
            "state": ["TX", "TX", "CA"],
            "v": [10, 20, 40],
            **columns,
        })
        monthly = MetricAggregate(
            dimensions=[(dimension, "DATE_TRUNC('month', ts)")],
            measures=[("total", "SUM(v)")],
            columns=list(df.columns),
            temporal=[dimension],
            read="duckdb",
            write="duckdb",
        )
        return Pipeline(source=DuckDBSource.from_df({"t": df}), table="t", sql_transforms=[monthly])

    @staticmethod
    def _totals(pipeline, dimension="month"):
        df = pipeline.to_frame()
        return {month.month: total for month, total in zip(df[dimension], df["total"], strict=True)}

    @pytest.mark.parametrize("dimension", ["month", "ts"])
    @pytest.mark.parametrize("build, expected", [
        (lambda jan, feb, whole_jan: Or((jan, feb)), {1: 20, 2: 40}),
        (lambda jan, feb, whole_jan: Not(jan), {1: 10, 2: 40}),
        (lambda jan, feb, whole_jan: Not(Not(jan)), {1: 20}),
        (lambda jan, feb, whole_jan: Or((Eq("state", "CA"), jan)), {1: 20, 2: 40}),
        (lambda jan, feb, whole_jan: Or((whole_jan, feb)), {1: 30, 2: 40}),
        (lambda jan, feb, whole_jan: Or((whole_jan, Compare("total", ">", 35))), {1: 30, 2: 40}),
        (lambda jan, feb, whole_jan: Or((Compare("total", ">", 35), Compare("total", "<", 5))), {2: 40}),
    ], ids=["ranges", "not", "double-not", "other-column", "bucket", "bucket-or-measure", "measure"])
    def test_or_and_not_on_a_metric_filter_like_their_members(self, dimension, build, expected):
        jan = Between(dimension, dt.datetime(2025, 1, 10), dt.datetime(2025, 1, 31))
        feb = Between(dimension, dt.datetime(2025, 2, 5), dt.datetime(2025, 2, 28))
        whole_jan = Eq(dimension, dt.datetime(2025, 1, 1))
        filtered, unapplied = self._monthly(dimension).apply_filters([build(jan, feb, whole_jan)])
        assert unapplied == []
        assert self._totals(filtered, dimension) == expected

    def test_list_of_ranges_on_a_metric_keeps_each_month(self):
        ranges = [
            (dt.datetime(2025, 1, 10), dt.datetime(2025, 1, 31)),
            (dt.datetime(2025, 2, 5), dt.datetime(2025, 2, 28)),
        ]
        filtered, unapplied = self._monthly().apply_filters([from_lumen_condition("month", ranges)])
        assert unapplied == []
        assert self._totals(filtered) == {1: 20, 2: 40}

    def test_or_on_a_metric_keeps_a_column_with_the_internal_name(self):
        days = pd.to_datetime(["2025-04-01", "2025-04-02", "2025-04-03"])
        jan = Between("month", dt.datetime(2025, 1, 10), dt.datetime(2025, 1, 31))
        filtered, unapplied = self._monthly(__rows_month=days).apply_filters(
            [Or((Eq("__rows_month", dt.datetime(2025, 4, 3)), jan))]
        )
        assert unapplied == []
        assert self._totals(filtered) == {1: 20, 2: 40}

    @pytest.mark.parametrize("member, column", [
        (Eq("state", "CA"), "state"),
        (Between("month", dt.datetime(2025, 1, 10), dt.datetime(2025, 1, 31)), "month"),
    ], ids=["other-column", "range"])
    def test_or_of_rows_and_a_measure_is_reported(self, member, column):
        over = Compare("total", ">", 35)
        for predicate in (Or((member, over)), Not(And((member, over)))):
            filtered, unapplied = self._monthly().apply_filters([predicate])
            assert [u.column for u in unapplied] == [column]
            assert "rows with a filter on an aggregated column" in unapplied[0].reason
            assert self._totals(filtered) == {1: 30, 2: 40}

    @pytest.mark.parametrize("sql", [
        "SELECT ts, month, v FROM base",
        "SELECT ts, month, v FROM base LIMIT 10",
    ], ids=["select", "limit"])
    @pytest.mark.parametrize("build, expected", [
        (lambda jan, feb: jan, {1: 20}),
        (lambda jan, feb: Or((jan, feb)), {1: 20, 2: 40}),
        (lambda jan, feb: Not(jan), {1: 10, 2: 40}),
    ], ids=["range", "ranges", "not"])
    def test_or_and_ranges_on_a_metric_ignore_a_source_column_with_its_name(self, sql, build, expected):
        pytest.importorskip("duckdb")
        from lumen.sources.duckdb import DuckDBSource

        df = pd.DataFrame({
            "ts": pd.to_datetime(["2025-01-05", "2025-01-20", "2025-02-10"]),
            "month": pd.to_datetime(["2025-01-01", "2025-01-01", "2025-02-01"]),
            "v": [10, 20, 40],
        })
        source = DuckDBSource.from_df({"base": df})
        source.tables = {**source.tables, "t": sql}
        monthly = MetricAggregate(
            dimensions=[("month", "DATE_TRUNC('month', ts)")], measures=[("total", "SUM(v)")],
            columns=list(df.columns), temporal=["month"], read="duckdb", write="duckdb",
        )
        jan = Between("month", dt.datetime(2025, 1, 10), dt.datetime(2025, 1, 31))
        feb = Between("month", dt.datetime(2025, 2, 5), dt.datetime(2025, 2, 28))
        filtered, unapplied = Pipeline(source=source, table="t", sql_transforms=[monthly]).apply_filters([build(jan, feb)])
        assert unapplied == []
        assert self._totals(filtered) == expected

    def test_or_on_a_metric_picks_the_column_its_members_pick(self):
        pytest.importorskip("duckdb")
        from lumen.sources.duckdb import DuckDBSource

        df = pd.DataFrame({"state": ["TX", "TX", "CA"], "region": ["a", "b", "b"], "kind": ["x", "y", "z"], "v": [10, 20, 40]})
        source = DuckDBSource.from_df({"base": df})
        source.tables = {**source.tables, "t": "SELECT state, region, kind, v FROM base"}
        metric = MetricAggregate(
            dimensions=[("region", "state")], measures=[("total", "SUM(v)")],
            columns=list(df.columns), read="duckdb", write="duckdb",
        )
        pipeline = Pipeline(source=source, table="t", sql_transforms=[metric])
        for predicate in (Eq("region", "a"), Or((Eq("region", "a"), Eq("kind", "other")))):
            filtered, unapplied = pipeline.apply_filters([predicate])
            assert unapplied == []
            assert filtered.to_frame()["total"].to_list() == [10]

    def _by_state(self):
        pytest.importorskip("duckdb")
        from lumen.sources.duckdb import DuckDBSource

        df = pd.DataFrame({"state": ["TX", "TX", "CA"], "kind": ["a", "b", "a"], "v": [10, 20, 40]})
        grouped = SQLGroupBy(by=["state"], aggregates={"SUM": "v"}, write="duckdb")
        return Pipeline(source=DuckDBSource.from_df({"t": df}), table="t", sql_transforms=[grouped])

    @pytest.mark.parametrize("predicate, expected", [
        (Or((Eq("state", "CA"), Eq("kind", "b"))), [20, 40]),
        (Not(And((Eq("state", "TX"), Eq("kind", "b")))), [10, 40]),
    ], ids=["or", "not"])
    def test_or_and_not_on_grouped_rows_filter_before_the_grouping(self, predicate, expected):
        filtered, unapplied = self._by_state().apply_filters([predicate])
        assert unapplied == []
        assert sorted(filtered.to_frame()["v"].to_list()) == expected

    def test_or_of_grouped_rows_and_an_aggregated_column_is_reported(self):
        filtered, unapplied = self._by_state().apply_filters([Or((Eq("kind", "b"), Compare("v", ">", 35)))])
        assert [u.column for u in unapplied] == ["kind"]
        assert sorted(filtered.to_frame()["v"].to_list()) == [30, 40]

    def test_and_on_grouped_rows_filters_like_its_members(self):
        pytest.importorskip("duckdb")
        from lumen.sources.duckdb import DuckDBSource

        df = pd.DataFrame({"state": ["TX", "TX", "CA"], "kind": ["a", "b", "a"], "v": [10, 20, 40]})
        grouped = SQLGroupBy(by=["state"], aggregates={"SUM": "v"}, write="duckdb")
        p = Pipeline(source=DuckDBSource.from_df({"t": df}), table="t", sql_transforms=[grouped])
        members = (Eq("state", "TX"), Eq("kind", "a"))
        for filters in (members, [And(members)]):
            filtered, unapplied = p.apply_filters(filters)
            assert unapplied == []
            assert filtered.to_frame()["v"].to_list() == [10]

    @pytest.mark.parametrize("sql, filtered_on", [
        ("SELECT * FROM t", "rows"),
        ("SELECT ts, v FROM t", "rows"),
        ("SELECT raw_ts AS ts, v FROM aliased", "rows"),
        ("SELECT ts, SUM(v) AS v FROM t GROUP BY ts", "rows"),
        ("SELECT ts + INTERVAL 0 DAY AS ts, v FROM t", "result"),
        ("SELECT ts, v FROM t LIMIT 10", "result"),
        ("SELECT DATE_TRUNC('day', ts) AS ts, v FROM t", "result"),
    ], ids=["star", "named", "aliased", "grouped", "computed", "limited", "truncated"])
    def test_time_dimension_named_like_its_column_keeps_whole_buckets(self, sql, filtered_on):
        pytest.importorskip("duckdb")
        from lumen.sources.duckdb import DuckDBSource

        df = pd.DataFrame({
            "ts": pd.to_datetime(["2025-01-01", "2025-01-15", "2025-02-03"]),
            "v": [10, 20, 40],
        })
        src = DuckDBSource.from_df({"t": df, "aliased": df.rename(columns={"ts": "raw_ts"})})
        src.tables = {"sales": sql}
        monthly = MetricAggregate(
            dimensions=[("ts", "DATE_TRUNC('month', ts)")],
            measures=[("total", "SUM(v)")],
            columns=["ts", "v"],
            temporal=["ts"],
            read="duckdb",
            write="duckdb",
        )
        p = Pipeline(source=src, table="sales", sql_transforms=[monthly])
        jan, feb = dt.datetime(2025, 1, 1), dt.datetime(2025, 2, 1)

        # A point or a set picks whole months
        for pred, expected in [
            (Eq("ts", jan), [30]),
            (Predicate("ts", "in", (jan, feb)), [30, 40]),
        ]:
            filtered, unapplied = p.apply_filters([pred])
            assert unapplied == []
            assert sorted(filtered.to_frame()["total"].to_list()) == expected
            # The month filter applies to the base rows when it can, else to the base query's result
            sql_out = filtered.compiled_sql()
            assert ("_lumen_filtered" in sql_out) is (filtered_on == "result")
            assert "DATE_TRUNC('MONTH'" in sql_out.upper().split("GROUP BY")[0]

        # A range still filters the rows' own times
        days, unapplied = p.apply_filters([Predicate("ts", "range", (dt.datetime(2025, 1, 10), feb))])
        assert unapplied == []
        assert days.to_frame()["total"].to_list() == [20]

    @pytest.mark.parametrize("limit", ["", " LIMIT 10"], ids=["pushed", "limited"])
    def test_truncated_dimension_shadowing_an_output_column_filters_on_its_truncation(self, limit):
        pytest.importorskip("duckdb")
        from lumen.sources.duckdb import DuckDBSource

        df = pd.DataFrame({
            "order_date": pd.to_datetime(["2025-01-01", "2025-01-15", "2025-02-03"]),
            "ts": pd.to_datetime(["2024-06-01"] * 3),
            "country": ["x", "x", "x"],
            "nation": ["a", "b", "b"],
            "v": [10, 20, 40],
        })
        src = DuckDBSource.from_df({"t": df})
        src.tables = {
            "by_month": f"SELECT order_date, ts, v FROM t{limit}",
            "by_nation": f"SELECT country, nation, v FROM t{limit}",
        }
        monthly = MetricAggregate(
            dimensions=[("ts", "DATE_TRUNC('month', order_date)")],
            measures=[("total", "SUM(v)")],
            columns=["order_date", "ts", "v"],
            temporal=["ts"],
            read="duckdb",
            write="duckdb",
        )
        by_nation = MetricAggregate(
            dimensions=[("country", "nation")],
            measures=[("total", "SUM(v)")],
            columns=["country", "nation", "v"],
            read="duckdb",
            write="duckdb",
        )
        p_month = Pipeline(source=src, table="by_month", sql_transforms=[monthly])
        p_nation = Pipeline(source=src, table="by_nation", sql_transforms=[by_nation])
        jan, feb = dt.datetime(2025, 1, 1), dt.datetime(2025, 2, 1)

        for p, pred, expected in [
            (p_month, Eq("ts", jan), [30]),
            # Any other dimension named like an output column leaves the predicate on that column
            (p_nation, Eq("country", "x"), [10, 60]),
        ]:
            filtered, unapplied = p.apply_filters([pred])
            assert unapplied == []
            assert sorted(filtered.to_frame()["total"].to_list()) == expected

    @pytest.mark.parametrize("dimension", [
        "DATE(ts, 'start of month')",
        "STRFTIME('%Y-%m-01', ts)",
    ], ids=["date", "strftime"])
    def test_sqlite_time_dimension_named_like_its_column_keeps_whole_buckets(self, tmp_path, dimension):
        pytest.importorskip("sqlalchemy")
        from lumen.sources.sqlalchemy import SQLAlchemySource

        db_path = tmp_path / "sales.db"
        conn = sqlite3.connect(db_path)
        conn.execute("CREATE TABLE t (raw_ts TEXT, v REAL)")
        conn.executemany(
            "INSERT INTO t VALUES (?, ?)",
            [("2025-01-01", 10.0), ("2025-01-15", 20.0), ("2025-02-03", 40.0)],
        )
        conn.commit()
        conn.close()

        src = SQLAlchemySource(
            url=f"sqlite:///{db_path}",
            tables={"sales": "SELECT raw_ts AS ts, v FROM t"},
        )
        monthly = MetricAggregate(
            dimensions=[("ts", dimension)],
            measures=[("total", "SUM(v)")],
            columns=["ts", "v"],
            temporal=["ts"],
            read="sqlite",
            write="sqlite",
        )
        p = Pipeline(source=src, table="sales", sql_transforms=[monthly])
        filtered, unapplied = p.apply_filters([Eq("ts", dt.date(2025, 1, 1))])
        assert unapplied == []
        assert filtered.to_frame()["total"].to_list() == [30.0]
        assert "_lumen_filtered" not in filtered.compiled_sql()

    def test_compiled_input_sql_holds_the_predicates_that_filter_before_a_step(self):
        pytest.importorskip("duckdb")
        from lumen.sources.duckdb import DuckDBSource

        src = DuckDBSource(uri=":memory:", tables={
            "t": "SELECT * FROM (VALUES ('TX', 10.0), ('CA', 30.0)) AS v(state, mw)",
        })
        metric_agg = MetricAggregate(
            dimensions=[("state", "state")], measures=[("total_mw", "SUM(mw)")], columns=["state", "mw"],
            read="duckdb", write="duckdb",
        )
        p = Pipeline(source=src, table="t", sql_transforms=[metric_agg, SQLLimit(limit=10, write="duckdb")])
        filtered, unapplied = p.apply_filters([Eq("mw", 10.0), Compare("total_mw", ">", 5)])
        assert unapplied == []
        rows = filtered.compiled_input_sql(0)
        assert '"mw" = 10' in rows and "total_mw" not in rows and "GROUP BY" not in rows
        assert src.execute(rows)["state"].tolist() == ["TX"]
        # A trailing limit is not a step whose input rows can be read.
        assert filtered.compiled_input_sql(1) is None

    def test_metric_aggregate_sqlite_post_agg_span_round_trip(self, tmp_path):
        """SQLite truncated-time column_span stays in raw-column units with measure predicates."""
        pytest.importorskip("sqlalchemy")
        from lumen.sources.sqlalchemy import SQLAlchemySource

        db_path = tmp_path / "turbines.db"
        conn = sqlite3.connect(db_path)
        conn.execute("CREATE TABLE turbines (online_date TEXT, mw REAL)")
        conn.executemany(
            "INSERT INTO turbines VALUES (?, ?)",
            [
                ("2025-01-01", 10.0),
                ("2025-01-15", 20.0),
                ("2025-02-10", 40.0),
            ],
        )
        conn.commit()
        conn.close()

        src = SQLAlchemySource(
            url=f"sqlite:///{db_path}",
            tables={"turbines": "SELECT * FROM turbines"},
        )
        metric_agg = MetricAggregate(
            dimensions=[("online", "STRFTIME('%Y-%m-01', online_date)")],
            measures=[("total_mw", "SUM(mw)")],
            columns=["online_date", "mw"],
            temporal=["online"],
            read="sqlite",
            write="sqlite",
        )
        p = Pipeline(source=src, table="turbines", sql_transforms=[metric_agg])
        p_big, unapplied = p.apply_filters([Predicate("total_mw", "ge", 35.0)])
        assert unapplied == []
        span = p_big.column_span("online")
        assert span == (dt.datetime(2025, 2, 10), dt.datetime(2025, 2, 10))
        p_rt, unapplied = p_big.apply_filters([Predicate("online", "range", span)])
        assert unapplied == []
        assert p_rt.to_frame()["total_mw"].to_list() == [40.0]

    def test_raw_sql_truncated_time_column_span_round_trip(self):
        pytest.importorskip("duckdb")
        from lumen.sources.duckdb import DuckDBSource

        df = pd.DataFrame({
            "online_date": pd.to_datetime(["2025-01-01", "2025-01-03", "2025-01-08", "2025-01-15"]),
            "mw": [10.0, 20.0, 30.0, 40.0],
        })
        src = DuckDBSource(
            uri=":memory:",
            tables={"weekly": "SELECT DATE_TRUNC('week', online_date) AS online, SUM(mw) AS total_mw FROM turbines GROUP BY 1"},
        )
        src._connection.register("_t", df)
        src._connection.execute("CREATE TABLE turbines AS SELECT * FROM _t")
        src._connection.unregister("_t")

        p = Pipeline(source=src, table="weekly")
        span = p.column_span("online")
        expected = (
            (dt.date(2024, 12, 30), dt.date(2025, 1, 13))
            if p.schema()["online"].kind == "date"
            else (dt.datetime(2024, 12, 30), dt.datetime(2025, 1, 13))
        )
        assert span == expected
        p_full, unapplied = p.apply_filters([Predicate("online", "range", span)])
        assert unapplied == []
        assert p_full.to_frame()["total_mw"].sum() == 100.0

    def test_sql_groupby_pushes_grouping_key_and_base_column_without_explicit_schema(self):
        p_raw = _make_duckdb_pipeline()
        gb = SQLGroupBy(by=["state"], aggregates={"SUM": "mw"}, read="duckdb", write="duckdb")
        # Omit explicit schema= to verify SQLGroupBy auto-narrowing and pre-aggregation pushdown
        p = Pipeline(
            source=p_raw.source,
            table="fleet",
            sql_transforms=[gb],
        )
        assert list(p.schema()) == ["state", "mw"]
        # Grouping key pushes below GROUP BY
        p_tx, unapplied = p.apply_filters([Predicate("state", "eq", "TX")])
        assert unapplied == []
        assert p_tx.compiled_sql().upper().index("WHERE") < p_tx.compiled_sql().upper().index("GROUP BY")
        assert p_tx.to_frame()["mw"].to_list() == [4.0]

        # Unselected base column ("year") pushes below GROUP BY
        p_recent, unapplied = p.apply_filters([Predicate("year", "ge", 2010)])
        assert unapplied == []
        df_recent = p_recent.to_frame().to_pandas().set_index("state")["mw"].to_dict()
        assert df_recent["TX"] == 3.0
        assert df_recent["CA"] == 4.5

    def test_cte_query_pipeline_supports_filters_distinct_and_span(self):
        p_raw = _make_duckdb_pipeline()
        cte_src = p_raw.source.create_sql_expr_source(
            {
                "cte_agg": (
                    "WITH valid AS (SELECT state, mw FROM fleet WHERE state IS NOT NULL) "
                    "SELECT state, SUM(mw) AS total_mw FROM valid GROUP BY state"
                )
            }
        )
        p = Pipeline(source=cte_src, table="cte_agg")
        assert p.distinct_values("state") == ["CA", "OK", "TX"]
        assert p.column_span("total_mw") == (2.5, 4.5)
        p_big, unapplied = p.apply_filters([Predicate("total_mw", "ge", 4.0)])
        assert unapplied == []
        assert sorted(p_big.to_frame()["state"].to_list()) == ["CA", "TX"]

    def test_blocked_column_past_raw_sql_aggregation_reports_unapplied(self):
        p_raw = _make_duckdb_pipeline()
        agg_src = p_raw.source.create_sql_expr_source(
            {"by_state": "SELECT state, SUM(mw) AS total_mw FROM fleet GROUP BY state"}, materialize=False
        )
        p = Pipeline(source=agg_src, table="by_state")

        # Grouping key pushes below GROUP BY
        p_tx, unapplied = p.apply_filters([Predicate("state", "eq", "TX")])
        assert unapplied == []
        assert p_tx.compiled_sql().upper().index("WHERE") < p_tx.compiled_sql().upper().index("GROUP BY")
        assert p_tx.to_frame()["total_mw"].to_list() == [4.0]

        # Base-table column "year" not in output is reported as UnappliedFilter past aggregation
        p_same, unapplied = p.apply_filters([Predicate("year", "ge", 2010)])
        assert p_same is p
        assert len(unapplied) == 1
        assert unapplied[0].column == "year"
        assert "aggregation" in unapplied[0].reason




class TestQueryHashCaching:
    def test_shared_upstream_and_identical_filters_execute_sql_once(self, monkeypatch):
        p = _make_duckdb_pipeline()
        p.source.clear_cache()

        calls: list[str] = []
        orig_fetch = p.source.fetch

        def counting_fetch(sql, params=None):
            calls.append(sql)
            return orig_fetch(sql, params)

        monkeypatch.setattr(p.source, "fetch", counting_fetch)

        # Two independent branches with identical filter share one cache entry
        v1, _ = p.apply_filters([Predicate("state", "eq", "TX")])
        v2, _ = p.apply_filters([Predicate("state", "eq", "TX")])
        assert v1.compiled_sql() == v2.compiled_sql()

        f1 = v1.to_frame()
        f2 = v2.to_frame()
        assert len(calls) == 1
        assert f1["year"].to_list() == f2["year"].to_list()

        # Requesting a smaller limit reuses the cached full frame without re-running SQL
        f_head = v1.to_frame(limit=1)
        assert len(f_head) == 1
        assert len(calls) == 1

        # Different filter runs SQL again
        v3, _ = p.apply_filters([Predicate("state", "eq", "CA")])
        assert v3.compiled_sql() != v1.compiled_sql()
        v3.to_frame()
        assert len(calls) == 2

        # Clearing source cache invalidates the pipeline query cache
        p.source.clear_cache()
        v1.to_frame()
        assert len(calls) == 3

        # Disabling source.cache_data bypasses the query cache
        p.source.cache_data = False
        calls.clear()
        v1.to_frame()
        v1.to_frame()
        assert len(calls) == 2

    @pytest.mark.parametrize("materialize", [True, False])
    def test_native_types_of_a_derived_table(self, materialize):
        pytest.importorskip("duckdb")
        from lumen.data.queryable import _source_sql_column_types
        from lumen.sources.duckdb import DuckDBSource

        src = DuckDBSource(
            uri=":memory:", tables={"events": "SELECT * FROM raw"},
            initializers=["CREATE TABLE raw AS SELECT DATE '2025-01-01' AS day, 10.0::DOUBLE AS mw"],
        )
        derived = src.create_sql_expr_source({"daily": "SELECT day, mw FROM events"}, materialize=materialize)
        derived = derived.create_sql_expr_source({"top": "SELECT * FROM daily"}, materialize=materialize)
        assert _source_sql_column_types(derived, "top", "duckdb") == {"day": "DATE", "mw": "DOUBLE"}

    def test_base_column_meta_is_cached_across_sql_compilations(self, monkeypatch):
        """Base-column native type lookup runs at most once until schema invalidation."""
        pytest.importorskip("duckdb")
        from lumen.data import queryable as Q
        from lumen.sources.duckdb import DuckDBSource

        src = DuckDBSource(uri=":memory:", tables={"t": "SELECT * FROM events"})
        src._connection.execute(
            "CREATE TABLE events AS "
            "SELECT DATE '2025-01-01' AS day, 'TX' AS state, 10.0 AS mw "
            "UNION ALL SELECT DATE '2025-01-02', 'CA', 20.0"
        )
        gb = SQLGroupBy(by=["state"], aggregates={"SUM": "mw"}, read="duckdb", write="duckdb")
        p = Pipeline(source=src, table="t", sql_transforms=[gb])

        calls = 0
        orig = Q._source_sql_column_types

        def counting(*args, **kwargs):
            nonlocal calls
            calls += 1
            return orig(*args, **kwargs)

        monkeypatch.setattr(Q, "_source_sql_column_types", counting)

        assert p.compiled_sql() is not None
        assert len(p.to_frame()) == 2
        assert p.distinct_values("state") == ["CA", "TX"]
        assert p.column_span("mw") == (10.0, 20.0)
        p_day, unapplied = p.apply_filters([Predicate("day", "eq", dt.date(2025, 1, 1))])
        assert unapplied == []
        assert p_day.to_frame()["state"].to_list() == ["TX"]
        assert calls == 1

        # Mutating schema invalidates both output and base column meta caches
        p.schema["extra"] = {"type": "string"}
        assert p._base_column_meta_cache is None
        # Without predicates the SQL needs no column types.
        assert p.compiled_sql() is not None
        assert calls == 1
        p_day, unapplied = p.apply_filters([Predicate("day", "eq", dt.date(2025, 1, 1))])
        assert unapplied == [] and p_day.compiled_sql() is not None
        assert calls == 2




class TestXArrayPipelineQueryable:
    @pytest.mark.parametrize("sql_engine", ["duckdb", "datafusion"])
    def test_xarray_pipeline_schema_pruning_nearest_and_to_dataset(self, sql_engine):
        xr = pytest.importorskip("xarray")
        pytest.importorskip("xarray_sql")
        from lumen.sources.xarray_sql import XArraySQLSource

        ds = xr.Dataset(
            {
                "air": (
                    ("time", "lat", "lon"),
                    np.arange(24, dtype=float).reshape(2, 3, 4),
                    {"long_name": "Air Temperature", "units": "K"},
                )
            },
            coords={
                "time": pd.date_range("2025-01-01", periods=2),
                "lat": ("lat", [10.0, 20.0, 30.0], {"long_name": "Latitude", "units": "degN"}),
                "lon": ("lon", [-100.0, -90.0, -80.0, -70.0], {"long_name": "Longitude", "units": "degE"}),
            },
        )
        src = XArraySQLSource.from_dataset(ds, sql_engine=sql_engine)
        p = Pipeline(source=src, table="air")
        assert isinstance(p, Queryable)

        meta = p.schema()
        assert meta["lat"].role == "dimension"
        assert meta["lat"].label == "Latitude"
        assert meta["lat"].units == "degN"
        assert meta["air"].role == "variable"
        assert meta["air"].label == "Air Temperature"
        assert meta["air"].units == "K"

        # Coordinate range pruning -> pruned xr.Dataset via to_dataset()
        pruned, unapplied = p.apply_filters([
            Predicate("lat", "range", (10.0, 20.0)),
            Predicate("lon", "eq", -91.2, nearest=True),
        ])
        assert unapplied == []
        out_ds = pruned.to_dataset()
        assert out_ds is not None
        assert list(out_ds.coords["lat"].values) == [10.0, 20.0]
        assert list(out_ds.coords["lon"].values) == [-90.0]
        assert out_ds.sizes == {"time": 2, "lat": 2, "lon": 1}

        # Original pipeline still returns the full grid
        full_ds = p.to_dataset()
        assert full_ds.sizes == {"time": 2, "lat": 3, "lon": 4}
        assert queryable_dataset(pruned) is not None




class TestFlowDashIntegration:
    def test_pipeline_works_with_flowdash_global_filters_and_delivery(self):
        p = _make_duckdb_pipeline()

        assert columns_of(p) == [
            ("state", "string"),
            ("year", "integer"),
            ("mw", "number"),
            ("active", "boolean"),
            ("day", "date"),
            ("ts", "datetime"),
        ]
        assert column_options([p], "state") == ["CA", "OK", "TX"]
        assert column_span([p], "year") == (2001, 2021)

        filtered, problems = filter_frame_checked(
            p,
            {
                "state": Predicate("state", "in", ("TX",)),
                "mw": Predicate("mw", "range", (2.0, 5.0)),
            },
        )
        assert isinstance(filtered, Pipeline)
        assert problems == {}
        assert filtered.to_frame()["year"].to_list() == [2010]

        # Selection.filter works directly on Pipeline
        sel = Selection((Predicate("state", "eq", "CA"),))
        sel_out = sel.filter(p)
        assert isinstance(sel_out, Pipeline)
        assert sel_out.to_frame()["year"].to_list() == [2020]

        # Port delivery: DataFrame port gets pandas, Queryable port keeps Pipeline lazy
        import param
        assert deliver_for_port(p, parameter=param.Parameter(), port_type="Queryable") is p
        as_pd = deliver_for_port(p, parameter=param.DataFrame())
        assert isinstance(as_pd, pd.DataFrame)
        assert len(as_pd) == 5
        assert isinstance(to_pandas_frame(p), pd.DataFrame)

        # single_number on a 1-row, 1-column SQL Pipeline
        one_src = p.source.create_sql_expr_source({"total": "SELECT SUM(mw) AS total FROM fleet"})
        one_p = Pipeline(source=one_src, table="total")
        assert single_number(one_p) == 16.0


class TestFiltersAreNeverDropped:
    def test_mid_chain_limit_applies_in_place(self):
        p_raw = _make_duckdb_pipeline()
        p = Pipeline(
            source=p_raw.source,
            table="fleet",
            sql_transforms=[
                SQLLimit(limit=2, write="duckdb"),
                SQLGroupBy(by=["state"], aggregates={"SUM": "mw"}, read="duckdb", write="duckdb"),
            ],
        )
        expected = p.data.sort_values("state").to_dict("list")
        assert p.to_frame().to_pandas().sort_values("state").to_dict("list") == expected
        assert p.distinct_values("state") == sorted(expected["state"])

    def test_input_rows_and_choices_keep_a_limit_before_a_later_step(self):
        pytest.importorskip("duckdb")
        from lumen.flowdash.choices import distinct_values
        from lumen.flowdash.nodes import fetch, input_rows_sql
        from lumen.sources.duckdb import DuckDBSource
        from lumen.transforms.sql import SQLFilter

        src = DuckDBSource(uri=":memory:")
        src.connection.execute("CREATE TABLE nums AS SELECT i FROM range(10) r(i)")
        p = Pipeline(source=src, table="nums", _lean=True, sql_transforms=[
            SQLLimit(limit=2, write="duckdb"), SQLFilter(conditions=[("i", 5)], write="duckdb"),
        ])
        assert len(fetch(p, 100)) == 0
        assert "LIMIT 2" in input_rows_sql(p, "i")
        assert distinct_values(p, "i") == []

    def test_choices_and_column_values_leave_null_out_of_their_count(self):
        pytest.importorskip("duckdb")
        from lumen.flowdash.choices import distinct_values
        from lumen.flowdash.nodes import column_values
        from lumen.sources.duckdb import DuckDBSource

        src = DuckDBSource(uri=":memory:")
        src.connection.execute("CREATE TABLE t AS SELECT * FROM (VALUES (NULL), ('a'), ('b'), ('c'), ('d')) v(x)")
        p = Pipeline(source=src, table="t", _lean=True)
        assert distinct_values(p, "x", limit=3) is None
        assert distinct_values(p, "x", limit=4) == ["a", "b", "c", "d"]
        assert column_values(p, "x", limit=2) == ["a", "b"]

    def test_a_filtered_copy_compiles_once_for_its_check_and_its_fetch(self, monkeypatch):
        pytest.importorskip("duckdb")
        from lumen.data import predicates as P
        from lumen.flowdash.nodes import (
            conditioned_pipeline, fetch, table_pipeline,
        )

        base = table_pipeline(_make_duckdb_pipeline().source, "fleet", limit=100)
        compiles = []
        push = P.push_predicates_into_sql

        def counted(sql, *args, **kwargs):
            compiles.append(sql)
            return push(sql, *args, **kwargs)

        monkeypatch.setattr(P, "push_predicates_into_sql", counted)
        filtered = conditioned_pipeline(base, [("state", ["TX"]), ("year", (2005, None))], limit=100)
        assert fetch(filtered, 100)["year"].to_list() == [2010]
        assert len(compiles) == 1

    def test_the_compiled_plan_follows_mutated_steps_and_a_reloaded_source(self):
        source = _make_duckdb_pipeline().source
        limit = SQLLimit(limit=3, write="duckdb")
        p = Pipeline(source=source, table="fleet", sql_transforms=[limit], _lean=True)
        p_tx, _ = p.apply_filters([Predicate("state", "eq", "TX")])
        assert sorted(p_tx.to_frame()["year"].to_list()) == [2001, 2010]
        limit.limit = 1
        assert "LIMIT 1" in p_tx.compiled_sql()
        assert len(p_tx.to_frame()) == 1
        limit.limit = 3
        source.tables = {"fleet": "SELECT * FROM fleet WHERE year > 2005"}
        assert "2005" in p_tx.compiled_sql()
        assert p_tx.to_frame()["year"].to_list() == [2010]

    def test_trailing_limit_applies_after_predicates(self):
        p_raw = _make_duckdb_pipeline()
        p = Pipeline(source=p_raw.source, table="fleet", sql_transforms=[SQLLimit(limit=1, write="duckdb")])
        p_ca, _ = p.apply_filters([Predicate("state", "eq", "CA")])
        assert p_ca.to_frame()["state"].to_list() == ["CA"]
        assert p.distinct_values("state") == ["CA", "OK", "TX"]

    def test_pipeline_filters_apply_when_source_filters_outside_sql(self, tmp_path):
        from lumen.filters.base import ConstantFilter

        p_sql = _make_sqlite_pipeline(tmp_path)
        p_sql.source.filter_in_sql = False
        p = Pipeline(
            source=p_sql.source, table="fleet",
            filters=[ConstantFilter(field="state", value="TX")],
        )
        assert p.to_frame()["year"].to_list() == [2001, 2010]
        assert p.distinct_values("state") == ["TX"]
        assert p.column_span("year") == (2001, 2010)
        p_new, unapplied = p.apply_filters([Predicate("year", "ge", 2005)])
        assert unapplied == []
        assert p_new.to_frame()["year"].to_list() == [2010]

    def test_select_from_in_chain_is_not_treated_as_prefilter(self):
        from lumen.transforms.sql import SQLSelectFrom

        p_raw = _make_duckdb_pipeline()
        p = Pipeline(
            source=p_raw.source, table="fleet",
            sql_transforms=[SQLSelectFrom(tables={"fleet": "fleet"}, write="duckdb")],
        )
        p_tx, unapplied = p.apply_filters([Predicate("state", "eq", "TX")])
        assert unapplied == []
        assert p_tx.to_frame()["year"].to_list() == [2001, 2010]
        # SQLSelectFrom.tables maps names to SQL, not to columns
        p_same, unapplied = p.apply_filters([Predicate("f", "eq", "x")])
        assert p_same is p
        assert [(u.column, u.reason) for u in unapplied] == [("f", "no column 'f'")]

    def test_prefilter_on_table_the_query_does_not_read_is_unapplied(self):
        p_raw = _make_duckdb_pipeline()
        from lumen.flowdash.metrics import MetricPreFilter

        src = p_raw.source.create_sql_expr_source(
            {"by_state": "SELECT state, SUM(mw) AS total_mw FROM fleet GROUP BY state"}
        )
        prefilter = MetricPreFilter(tables={"other": ["year"]}, write="duckdb")
        p = Pipeline(source=src, table="by_state", sql_transforms=[prefilter])
        p_new, unapplied = p.apply_filters([Predicate("year", "ge", 2010)])
        assert p_new is p
        assert [u.column for u in unapplied] == ["year"]
        assert "tables the query reads" in unapplied[0].reason

    @pytest.mark.parametrize("sql, expected", [
        ("SELECT count(*) AS n, (SELECT count(*) FROM orders) AS total FROM orders", [(200, 1000)]),
        ("SELECT o.id AS n, (SELECT count(*) FROM orders i WHERE i.amount = o.amount) AS total "
         "FROM orders o WHERE o.id = 0", [(0, 143)]),
        ("SELECT count(*) AS n, (SELECT count(*) FROM (WITH orders AS (SELECT 1 AS x) SELECT * FROM orders)) AS total "
         "FROM orders", [(200, 1)]),
        ("WITH totals AS (SELECT count(*) AS total FROM orders) SELECT count(*) AS n, max(total) AS total "
         "FROM orders, totals", [(200, 1000)]),
        ("SELECT count(*) AS n, 0 AS total FROM orders WHERE amount = 0 "
         "UNION ALL SELECT count(*), 1 FROM orders WHERE amount = 1", [(29, 0), (29, 1)]),
        ("SELECT amount AS n, 0 AS total FROM orders EXCEPT SELECT amount, 0 FROM orders WHERE id >= 990", []),
        ("SELECT count(*) AS n, (SELECT count(*) FROM main.orders) AS total FROM memory.main.orders", [(200, 1000)]),
    ], ids=[
        "scalar_total", "correlated_total", "nested_cte_shadowing", "cte_total", "union_arms", "except_right",
        "default_schema",
    ])
    def test_prefilter_keeps_totals_the_query_reads_elsewhere(self, sql, expected):
        p = _prefiltered_pipeline(sql)
        p_west, unapplied = p.apply_filters([Predicate("region", "eq", "west")])
        assert unapplied == []
        assert _rows(p_west) == expected

    @pytest.mark.parametrize("sql", [
        "SELECT id FROM west.sales", "SELECT s.id FROM west.sales AS s", "SELECT id FROM West.Sales",
    ])
    def test_prefilter_keeps_the_schema_of_the_table(self, sql):
        p = _prefiltered_pipeline(sql)
        p_a, unapplied = p.apply_filters([Predicate("kind", "eq", "a")])
        assert unapplied == []
        assert _rows(p_a) == [(11,)]

    @pytest.mark.parametrize("sql, column", [
        ("SELECT count(*) AS n FROM orders a JOIN orders b ON a.id = b.id", "region"),
        ("SELECT w.id AS w_id, d.id AS d_id FROM west.sales w CROSS JOIN sales d", "kind"),
    ], ids=["self_join", "schema_collision"])
    def test_prefilter_with_two_owners_is_unapplied(self, sql, column):
        p = _prefiltered_pipeline(sql)
        p_new, unapplied = p.apply_filters([Predicate(column, "eq", "west")])
        assert p_new is p
        assert [u.column for u in unapplied] == [column]
        assert "more than one table" in unapplied[0].reason

    def test_prefilter_narrows_a_table_the_prefilter_already_filters(self):
        from lumen.data.predicates import Eq

        p = _prefiltered_pipeline("SELECT count(*) AS n, (SELECT count(*) FROM orders) AS total FROM orders")
        prefilter = p.sql_transforms[0]
        p.sql_transforms = [type(prefilter)(tables=prefilter.tables, predicates={"orders": [Eq("region", "west")]}, write="duckdb")]
        p_zero, unapplied = p.apply_filters([Predicate("amount", "eq", 0)])
        assert unapplied == []
        assert _rows(p_zero) == [(29, 1000)]

    def test_prefilter_keeps_a_quoted_alias(self):
        p = _prefiltered_pipeline('SELECT "O".id FROM orders AS "O" WHERE "O".id < 3 ORDER BY "O".id')
        p_west, unapplied = p.apply_filters([Predicate("region", "eq", "west")])
        assert unapplied == []
        assert _rows(p_west) == [(0,), (1,), (2,)]
        assert 'AS "O"' in p_west.compiled_sql()

    @pytest.mark.parametrize("sql", [
        "SELECT count(*) AS n FROM orders UNION ALL SELECT count(*) AS n FROM orders TABLESAMPLE SYSTEM (100 PERCENT)",
        "SELECT count(*) AS n FROM orders UNION ALL SELECT count(*) AS n FROM (SELECT * FROM orders) AS o",
        "SELECT count(*) AS n FROM orders UNION ALL SELECT 1000 AS n",
    ], ids=["sampled_arm", "derived_arm", "constant_arm"])
    def test_prefilter_leaving_a_union_arm_unfiltered_is_unapplied(self, sql):
        p = _prefiltered_pipeline(sql)
        p_new, unapplied = p.apply_filters([Predicate("region", "eq", "west")])
        assert p_new is p
        assert [u.column for u in unapplied] == ["region"]
        assert "cannot push filter on 'region'" in unapplied[0].reason

    @pytest.mark.parametrize("sql", [
        "SELECT count(*) AS n FROM (SELECT * REPLACE ('west' AS region) FROM orders) AS o",
        "SELECT count(*) AS n FROM (SELECT * EXCLUDE (amount) FROM orders) AS o",
        "SELECT count(*) AS n FROM (SELECT * FROM orders WHERE amount = 0) AS o",
    ], ids=["replace_star", "exclude_star", "user_where"])
    def test_prefilter_never_reaches_into_a_user_subquery(self, sql):
        p = _prefiltered_pipeline(sql)
        p_new, unapplied = p.apply_filters([Predicate("region", "eq", "west")])
        assert p_new is p
        assert [u.column for u in unapplied] == ["region"]

    def test_prefilter_combines_its_own_and_repeated_filters_in_one_subquery(self):
        from lumen.data.predicates import Eq

        p = _prefiltered_pipeline("SELECT count(*) AS n, (SELECT count(*) FROM orders) AS total FROM orders")
        prefilter = p.sql_transforms[0]
        p.sql_transforms = [type(prefilter)(tables=prefilter.tables, predicates={"orders": [Eq("region", "west")]}, write="duckdb")]
        p_zero, unapplied = p.apply_filters([Predicate("amount", "eq", 0)])
        p_both, unapplied_again = p_zero.apply_filters([Predicate("id", "lt", 100)])
        assert unapplied == unapplied_again == []
        assert _rows(p_both) == [(15, 1000)]
        assert p_both.compiled_sql().count("SELECT * FROM") == 1

    @pytest.mark.parametrize("sql, column", [
        ("SELECT main.orders.id FROM main.orders WHERE main.orders.id < 3", "region"),
        ("SELECT west.sales.id FROM west.sales", "kind"),
        ("SELECT main.orders.id FROM orders WHERE main.orders.id < 3", "region"),
        ("SELECT memory.main.orders.id FROM main.orders WHERE main.orders.id < 3", "region"),
        ("SELECT main.orders.id AS n, (SELECT count(*) FROM orders i WHERE i.amount = main.orders.amount) AS total "
         "FROM main.orders WHERE main.orders.id = 0", "region"),
        ("SELECT count(*) AS n, (SELECT count(*) FROM main.orders WHERE main.orders.amount = 0) AS total "
         "FROM main.orders", "region"),
        ("SELECT main.sales.id AS n, (SELECT count(*) FROM west.sales WHERE west.sales.id = main.sales.id) AS total "
         "FROM main.sales", "kind"),
        ("SELECT west.sales.id AS n, (SELECT count(*) FROM main.sales WHERE main.sales.id = west.sales.id) AS total "
         "FROM west.sales", "kind"),
        ("SELECT main.sales.id AS n, (SELECT count(*) FROM main.sales JOIN west.sales ON main.sales.id = west.sales.id) "
         "AS total FROM main.sales", "kind"),
        ("SELECT main.sales.id AS n, (SELECT count(*) FROM west.sales AS w WHERE w.id = main.sales.id) AS total "
         "FROM main.sales", "kind"),
        ("SELECT main.sales.id AS n, (SELECT count(*) FROM (SELECT 11 AS id, {'id': 11} AS sales) AS d "
         "WHERE d.id = main.sales.id) AS total FROM main.sales", "kind"),
        ("SELECT main.orders.id FROM main.orders UNION ALL SELECT main.orders.id FROM main.orders "
         "ORDER BY main.orders.id", "region"),
    ], ids=[
        "qualified_columns", "schema_table", "default_schema", "default_catalog", "correlated", "shadowed",
        "main_under_west", "west_under_main", "join_of_both", "main_over_aliased_west", "struct_in_derived_table",
        "set_order_by",
    ])
    def test_prefilter_refuses_a_table_a_column_names_with_its_schema(self, sql, column):
        """
        Wrapped under its bare name, the table no longer binds such a column,
        and stripped to ``sales.id`` it may bind to a nearer table or struct.
        """
        p = _prefiltered_pipeline(sql)
        p_new, unapplied = p.apply_filters([Predicate(column, "eq", "a" if column == "kind" else "west")])
        assert p_new is p
        assert [u.column for u in unapplied] == [column]

    @pytest.mark.parametrize("struct, table", [("payload", "orders"), ("payload", "main.orders"), ("main", "orders")])
    def test_prefilter_refuses_a_table_a_struct_path_names(self, struct, table):
        pytest.importorskip("duckdb")
        from lumen.sources.duckdb import DuckDBSource

        src = DuckDBSource(uri=":memory:", tables={"orders": "SELECT * FROM orders"})
        src._connection.execute(
            "CREATE TABLE orders AS SELECT * FROM (VALUES (1, 'west', {'orders': {'id': 42}}), "
            f"(2, 'east', {{'orders': {{'id': 99}}}})) t(id, region, {struct})"
        )
        from lumen.flowdash.metrics import MetricPreFilter

        query = src.create_sql_expr_source({"q": f"SELECT SUM({struct}.orders.id) AS n FROM {table}"}, materialize=False)
        tables = {"orders": ["id", "region", struct]}
        p = Pipeline(source=query, table="q", sql_transforms=[MetricPreFilter(tables=tables, write="duckdb")])
        p_new, unapplied = p.apply_filters([Predicate("region", "eq", "west")])
        assert p_new is p
        assert [u.column for u in unapplied] == ["region"]

    @pytest.mark.parametrize("struct", [True, False], ids=["colliding_struct", "no_struct"])
    def test_prefilter_refuses_a_query_reading_a_path_of_the_table_name(self, struct):
        """
        ``main.sales.payload.id`` reads table ``main.sales``, but a struct
        ``main`` once the table is wrapped under its bare name.
        """
        pytest.importorskip("duckdb")
        from lumen.sources.duckdb import DuckDBSource

        src = DuckDBSource(uri=":memory:", tables={"sales": "SELECT * FROM sales"})
        extra = ", {'sales': {'payload': {'id': 11}}} AS main" if struct else ""
        src._connection.execute(
            f"CREATE TABLE sales AS SELECT id, kind, {{'id': id}} AS payload{extra} "
            "FROM (VALUES (22, 'a'), (11, 'b')) t(id, kind)"
        )
        from lumen.flowdash.metrics import MetricPreFilter

        sql = ("WITH sales AS (SELECT count(*) AS total FROM main.sales) "
               "SELECT main.sales.payload.id AS n, (SELECT total FROM sales) AS total FROM main.sales")
        query = src.create_sql_expr_source({"q": sql}, materialize=False)
        tables = {"sales": ["id", "kind", "payload", *(["main"] if struct else [])]}
        p = Pipeline(source=query, table="q", sql_transforms=[MetricPreFilter(tables=tables, write="duckdb")])
        assert _rows(p) == [(11, 2), (22, 2)]
        p_new, unapplied = p.apply_filters([Predicate("kind", "eq", "a")])
        assert p_new is p
        assert [u.column for u in unapplied] == ["kind"]

    def test_prefilter_keeps_a_correlated_total_over_a_struct_of_the_table_name(self):
        """The reference ``sales.id`` is left as written, so it binds as in the original query."""
        sql = ("SELECT sales.id AS n, (SELECT count(*) FROM (SELECT 11 AS id, {'id': 11} AS sales) AS d "
               "WHERE d.id = sales.id) AS total FROM sales")
        p = _prefiltered_pipeline(sql)
        original = _rows(p)
        p_new, unapplied = p.apply_filters([Predicate("kind", "eq", "a")])
        assert unapplied == []
        assert _rows(p_new) == original
        p_none, _ = p.apply_filters([Predicate("kind", "eq", "b")])
        assert _rows(p_none) == []

    def test_compound_predicates_coerce_each_leaf(self):
        p = _make_duckdb_pipeline()
        p_new, unapplied = p.apply_filters([And((Eq("state", "TX"), Compare("year", ">=", "2005")))])
        assert unapplied == []
        assert p_new.to_frame()["year"].to_list() == [2010]
        p_bad, unapplied = p.apply_filters([And((Eq("state", "TX"), Eq("year", "abc")))])
        assert p_bad is p
        assert [u.column for u in unapplied] == ["state"]

    def test_cached_frames_are_copies(self):
        p = _make_duckdb_pipeline()
        p_tx, _ = p.apply_filters([Predicate("state", "eq", "TX")])
        native = p_tx.to_frame().to_native()
        native.loc[:, "mw"] = -1.0
        again, _ = p.apply_filters([Predicate("state", "eq", "TX")])
        assert again.to_frame()["mw"].to_list() == [1.0, 3.0]
        data = again.data
        data.loc[:, "mw"] = -1.0
        assert again.to_frame()["mw"].to_list() == [1.0, 3.0]

    def test_sqlite_text_date_distinct_values_are_dates(self, tmp_path):
        p = _make_sqlite_pipeline(tmp_path)
        kind = p.schema()["day"].kind
        values = p.distinct_values("day")
        assert kind == "date"
        assert all(type(v) is dt.date for v in values)
        assert values[0] == dt.date(2025, 1, 1)

    @pytest.mark.parametrize("backend", ["duckdb", "sqlite"])
    def test_non_lean_date_column_matches_lean_pipeline(self, backend, tmp_path):
        """Non-lean pipelines on SQL DATE/TEXT-date columns must match lean SQL for eq, in, range."""
        from lumen.transforms.base import Transform

        class _NoopTransform(Transform):
            def apply(self, df):
                return df

        lean = _make_duckdb_pipeline() if backend == "duckdb" else _make_sqlite_pipeline(tmp_path)
        non_lean = Pipeline(
            source=lean.source,
            table=lean.table,
            schema=dict(lean.schema),
            transforms=[_NoopTransform()],
        )

        assert lean.schema()["day"].kind == "date"
        assert non_lean.schema()["day"].kind == "date"
        assert non_lean.compiled_sql() is None

        lean_vals = lean.distinct_values("day")
        non_lean_vals = non_lean.distinct_values("day")
        assert all(type(v) is dt.date for v in lean_vals)
        assert non_lean_vals == lean_vals
        assert non_lean.column_span("day") == lean.column_span("day")

        v = lean_vals[1]
        v_midnight = dt.datetime.combine(v, dt.time())
        pred_cases = [
            [Predicate("day", "eq", v)],
            [Predicate("day", "eq", v_midnight)],
            [Predicate("day", "in", (lean_vals[0], lean_vals[2]))],
            [Predicate("day", "range", (v, v))],
            [Predicate("day", "range", (v_midnight, v_midnight))],
            [Predicate("day", "range", (lean_vals[0], lean_vals[2]))],
        ]
        for preds in pred_cases:
            lean_f, lean_unapplied = lean.apply_filters(preds)
            non_lean_f, non_lean_unapplied = non_lean.apply_filters(preds)
            assert lean_unapplied == []
            assert non_lean_unapplied == []
            expected_years = sorted(lean_f.to_frame()["year"].to_list())
            assert expected_years, f"expected non-empty result for {preds}"
            assert sorted(non_lean_f.to_frame()["year"].to_list()) == expected_years
            assert sorted(non_lean_f.data["year"].tolist()) == expected_years

    def test_filter_frame_empty_schema_does_not_raise(self):
        from lumen.data.predicates import Or
        from lumen.data.queryable import filter_frame

        empty = nw.from_native(pd.DataFrame())
        assert len(filter_frame(empty, [And(())])) == 0
        assert len(filter_frame(empty, [Or(())])) == 0

    def test_base_sql_source_without_execute_falls_back_to_get(self):
        """A BaseSQLSource subclass implementing only get() (like IntakeSQLSource) must not call execute()."""
        from lumen.sources.base import BaseSQLSource

        df = pd.DataFrame({"state": ["TX", "CA", "TX"], "year": [2001, 2020, 2010]})

        class _GetOnlySQLSource(BaseSQLSource):
            source_type = "_test_get_only_sql"

            def get_tables(self):
                return ["fleet"]

            def get_schema(self, table=None, limit=None, shuffle=False):
                from lumen.util import get_dataframe_schema
                schema = get_dataframe_schema(df)["items"]["properties"]
                return {"fleet": schema} if table is None else schema

            def get(self, table, **query):
                return df.copy()

        src = _GetOnlySQLSource()
        p = Pipeline(source=src, table="fleet")
        assert p.compiled_sql() is None
        assert len(p.to_frame()) == 3
        assert p.distinct_values("state") == ["CA", "TX"]
        assert p.column_span("year") == (2001, 2020)

        p_tx, unapplied = p.apply_filters([Predicate("state", "eq", "TX")])
        assert unapplied == []
        assert p_tx.to_frame()["year"].to_list() == [2001, 2010]
        assert p_tx.data["year"].tolist() == [2001, 2010]

    def test_base_sql_widget_filter_handles_sqlite_text_dates(self, tmp_path):
        """Widget filters on SQLite TEXT date columns agree between to_frame() and Pipeline.data."""
        sqlalchemy = pytest.importorskip("sqlalchemy")
        assert sqlalchemy is not None
        from lumen.filters.base import ConstantFilter
        from lumen.sources.sqlalchemy import SQLAlchemySource

        db_path = tmp_path / "text_dates.db"
        conn = sqlite3.connect(db_path)
        conn.execute("CREATE TABLE events (id INTEGER, d TEXT)")
        conn.executemany(
            "INSERT INTO events VALUES (?, ?)",
            [
                (1, "2025-01-01"),
                (2, "2025-01-01 00:00:00"),
                (3, "2025-01-01 14:30:00"),
                (4, "2025-01-02"),
                (5, "2025-01-03"),
            ],
        )
        conn.commit()
        conn.close()

        src = SQLAlchemySource(url=f"sqlite:///{db_path}", tables=["events"])

        cases = [
            ((dt.date(2025, 1, 1), dt.date(2025, 1, 1)), [1, 2, 3]),
            (dt.datetime(2025, 1, 1, 0, 0), [1, 2]),
            (dt.date(2025, 1, 1), [1, 2, 3]),
            ([dt.date(2025, 1, 1), dt.date(2025, 1, 2)], [1, 2, 4]),
            ((dt.datetime(2025, 1, 1, 0, 0), dt.datetime(2025, 1, 2, 0, 0)), [1, 2, 3, 4]),
        ]
        for value, expected in cases:
            p = Pipeline(
                source=src,
                table="events",
                filters=[ConstantFilter(field="d", value=value)],
            )
            frame_ids = sorted(p.to_frame()["id"].to_list())
            data_ids = sorted(p.data["id"].tolist())
            assert frame_ids == expected, f"to_frame mismatch for {value!r}"
            assert data_ids == frame_ids, f"Pipeline.data mismatch for {value!r}"
            assert p.distinct_values("id") == expected
            assert p.column_span("id") == (expected[0], expected[-1])

    def test_unsupported_widget_filter_falls_back_without_dropping_filter(self, tmp_path):
        """A widget filter rejected by from_lumen_condition must disable lean SQL rather than being dropped."""
        sqlalchemy = pytest.importorskip("sqlalchemy")
        assert sqlalchemy is not None
        from lumen.filters.base import ConstantFilter
        from lumen.sources.sqlalchemy import SQLAlchemySource

        db_path = tmp_path / "mixed_filter.db"
        conn = sqlite3.connect(db_path)
        conn.execute("CREATE TABLE nums (id INTEGER, n REAL)")
        conn.executemany(
            "INSERT INTO nums VALUES (?, ?)",
            [(1, 1.0), (2, 2.0), (3, 3.0), (4, 4.0), (5, 5.0)],
        )
        conn.commit()
        conn.close()

        src = SQLAlchemySource(url=f"sqlite:///{db_path}", tables=["nums"])

        # Mixed range and scalar condition is rejected by from_lumen_condition
        p = Pipeline(
            source=src,
            table="nums",
            filters=[ConstantFilter(field="n", value=[1.0, (4.0, 5.0)])],
        )
        assert p.compiled_sql() is None
        data_ids = sorted(p.data["id"].tolist())
        assert data_ids == [1]
        assert sorted(p.to_frame()["id"].to_list()) == data_ids
        assert p.distinct_values("id") == data_ids
        assert p.column_span("id") == (1, 1)

        # Predicates layered on top still apply consistently on both APIs
        p_pred, unapplied = p.apply_filters([Predicate("id", "eq", 1)])
        assert unapplied == []
        assert p_pred.compiled_sql() is None
        assert sorted(p_pred.to_frame()["id"].to_list()) == [1]
        assert sorted(p_pred.data["id"].tolist()) == [1]

    def test_to_dataset_returns_none_when_predicates_cannot_compile(self):
        """to_dataset() must return None rather than silently dropping predicates when SQL cannot compile."""
        xr = pytest.importorskip("xarray")
        pytest.importorskip("xarray_sql")
        pytest.importorskip("duckdb")
        from lumen.filters.base import ConstantFilter
        from lumen.sources.xarray_sql import XArraySQLSource

        ds = xr.Dataset(
            {"air": (("lat", "lon"), np.arange(6, dtype=float).reshape(2, 3))},
            coords={"lat": [10.0, 20.0], "lon": [-100.0, -90.0, -80.0]},
        )

        # Case 1: table in table_params disables lean SQL compilation
        src_params = XArraySQLSource(_dataset=ds, sql_engine="duckdb")
        src_params.table_params = {"air": []}
        p_params = Pipeline(source=src_params, table="air")
        p_filtered, unapplied = p_params.apply_filters([Predicate("lat", "eq", 10.0)])
        assert unapplied == []
        assert p_filtered.compiled_sql(include_limit=False) is None
        assert p_filtered.to_dataset() is None
        assert p_filtered.to_frame()["lat"].to_list() == [10.0, 10.0, 10.0]

        # Case 2: filter_in_sql=False with an active filter disables lean SQL compilation
        src_nofilt = XArraySQLSource(_dataset=ds, sql_engine="duckdb")
        src_nofilt.filter_in_sql = False
        p_nofilt = Pipeline(
            source=src_nofilt,
            table="air",
            filters=[ConstantFilter(field="lon", value=-90.0)],
        )
        p_nofilt_pred, unapplied = p_nofilt.apply_filters([Predicate("lat", "eq", 20.0)])
        assert unapplied == []
        assert p_nofilt_pred.compiled_sql(include_limit=False) is None
        assert p_nofilt_pred.to_dataset() is None

    def test_widget_filter_coerces_values_to_column_type(self):
        """Widget filters on lean SQL pipelines coerce values against the column type (e.g. ints on VARCHAR)."""
        pytest.importorskip("duckdb")
        from lumen.filters.base import ConstantFilter
        from lumen.sources.duckdb import DuckDBSource

        src = DuckDBSource(uri=":memory:", tables={"t": "SELECT * FROM t"})
        src._connection.execute("CREATE TABLE t (fips VARCHAR, v INT)")
        src._connection.execute("INSERT INTO t VALUES ('06', 1), ('48', 2), ('XX', 3)")

        p_list = Pipeline(
            source=src,
            table="t",
            filters=[ConstantFilter(field="fips", value=[6, 48])],
        )
        assert p_list.data["fips"].tolist() == ["48"]
        assert p_list.to_frame()["fips"].to_list() == ["48"]

        p_scalar = Pipeline(
            source=src,
            table="t",
            filters=[ConstantFilter(field="fips", value=48)],
        )
        assert p_scalar.data["fips"].tolist() == ["48"]
        assert p_scalar.to_frame()["fips"].to_list() == ["48"]

        p_str_int = Pipeline(
            source=src,
            table="t",
            filters=[ConstantFilter(field="v", value=["1", "2"])],
        )
        assert sorted(p_str_int.data["v"].tolist()) == [1, 2]
        assert sorted(p_str_int.to_frame()["v"].to_list()) == [1, 2]

        p_bad = Pipeline(
            source=src,
            table="t",
            filters=[ConstantFilter(field="v", value=["not_an_int"])],
        )
        assert p_bad.compiled_sql() is None

    def test_lean_pipeline_compiles_sql_once_per_fetch(self, monkeypatch):
        """Pipeline.data and to_frame(limit=...) should each compile SQL once rather than re-compiling."""
        from lumen.filters.base import ConstantFilter

        p_raw = _make_duckdb_pipeline()
        p = Pipeline(
            source=p_raw.source,
            table="fleet",
            filters=[ConstantFilter(field="state", value="TX")],
        )

        calls = 0
        orig = Pipeline._compile_sql

        def counting_compile(self, *args, **kwargs):
            nonlocal calls
            calls += 1
            return orig(self, *args, **kwargs)

        monkeypatch.setattr(Pipeline, "_compile_sql", counting_compile)

        calls = 0
        df = p.data
        assert sorted(df["year"].tolist()) == [2001, 2010]
        assert calls == 1

        calls = 0
        limited = p.to_frame(limit=1)
        assert len(limited) == 1
        assert calls == 1
