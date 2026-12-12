#!/usr/bin/env python3
"""Reproducible performance and memory benchmark suite for Lumen and FlowDash."""
from __future__ import annotations

import argparse
import asyncio
import cProfile
import ctypes
import dataclasses
import datetime as dt
import gc
import json
import os
import pstats
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# Process RSS & Memory Measurement Helpers
# ---------------------------------------------------------------------------


def _get_current_rss_bytes() -> int:
    """Return current resident set size (RSS) of this process in bytes."""
    if sys.platform == "darwin":
        try:
            class _MachTaskBasicInfo(ctypes.Structure):
                _fields_ = [
                    ("virtual_size", ctypes.c_uint64),
                    ("resident_size", ctypes.c_uint64),
                    ("resident_size_max", ctypes.c_uint64),
                    ("user_time", ctypes.c_uint64),
                    ("system_time", ctypes.c_uint64),
                    ("policy", ctypes.c_int32),
                    ("suspend_count", ctypes.c_int32),
                ]

            libc = ctypes.CDLL(None)
            mach_task_self = libc.mach_task_self
            mach_task_self.restype = ctypes.c_uint32
            task_info = libc.task_info
            task_info.argtypes = [
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            task_info.restype = ctypes.c_int32
            info = _MachTaskBasicInfo()
            count = ctypes.c_uint32(ctypes.sizeof(info) // 4)
            kr = task_info(mach_task_self(), 20, ctypes.byref(info), ctypes.byref(count))
            if kr == 0 and info.resident_size > 0:
                return int(info.resident_size)
        except Exception:
            pass
    elif sys.platform.startswith("linux"):
        try:
            statm = Path("/proc/self/statm").read_text(encoding="utf-8").split()
            if len(statm) >= 2:
                return int(statm[1]) * os.sysconf("SC_PAGE_SIZE")
        except Exception:
            pass

    out = subprocess.check_output(
        ["ps", "-o", "rss=", "-p", str(os.getpid())], text=True, stderr=subprocess.DEVNULL
    ).strip()
    return int(out) * 1024


def _get_peak_rss_bytes() -> int:
    """Return process high-water mark RSS in bytes (OS-unit normalized)."""
    maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports it in KiB.
    return int(maxrss if sys.platform == "darwin" else maxrss * 1024)


def _bytes_to_mb(value: int | float) -> float:
    return round(float(value) / (1024.0 * 1024.0), 3)


def _bytes_to_kb(value: int | float) -> float:
    return round(float(value) / 1024.0, 2)


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = k - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _summarize_times(samples_ms: list[float]) -> dict[str, Any]:
    s = sorted(samples_ms)
    return {
        "min_ms": round(s[0], 3),
        "median_ms": round(statistics.median(s), 3),
        "p95_ms": round(_percentile(s, 95.0), 3),
        "iqr_ms": round(_percentile(s, 75.0) - _percentile(s, 25.0), 3),
        "samples_ms": [round(x, 3) for x in samples_ms],
    }


# ---------------------------------------------------------------------------
# Deterministic Synthetic Dataset
# ---------------------------------------------------------------------------

METRICS_PROJECT_YAML = """\
general:
  admins: ["bench_admin"]
metrics:
  order_metrics:
    description: Revenue and order counts across product categories, regions, and dates.
    source: local
    table: orders
    measures:
      total_amount: {expr: "SUM(amount)", format: ",.2f", description: Total gross order amount}
      order_count: {expr: "COUNT(*)", description: Total order count}
      avg_amount: {expr: "AVG(amount)", format: ",.2f", description: Average order value}
    dimensions:
      category: {column: category, description: Product category}
      region: {column: region, description: Sales region}
      status: {column: status, description: Order fulfillment status}
      order_ts: {column: order_ts, type: time, grains: [year, quarter, month, week, day]}
  express_revenue:
    description: Express fulfillment performance metrics.
    source: local
    table: orders
    measures:
      total_amount: {expr: "SUM(amount)", format: ",.2f"}
      total_qty: {expr: "SUM(COALESCE(quantity, 0))", format: ",.0f"}
    dimensions:
      region: region
      is_express: is_express
  segment_summary:
    description: Order revenue summarized by customer segment and country.
    source: local
    sql: |
      SELECT c.segment, c.country, SUM(o.amount) AS revenue, COUNT(*) AS orders
      FROM orders o
      JOIN customers c ON o.customer_id = c.customer_id
      WHERE o.amount >= :min_amount
      GROUP BY c.segment, c.country
      ORDER BY revenue DESC
    parameters:
      min_amount: {type: number, default: 25.0, bounds: [0, 1000]}
"""


@dataclasses.dataclass
class BenchDataset:
    """Paths and sizing metadata for a deterministic multi-table synthetic dataset."""

    directory: Path
    orders_parquet: Path
    customers_parquet: Path
    project_yaml: Path
    rows: int
    dim_rows: int

    @classmethod
    def create(cls, directory: Path, rows: int = 100_000, dim_rows: int = 2_000) -> BenchDataset:
        import numpy as np
        import pandas as pd

        directory.mkdir(parents=True, exist_ok=True)
        orders_pq = directory / "orders.parquet"
        customers_pq = directory / "customers.parquet"
        project_yaml = directory / "flowdash.yaml"

        if orders_pq.exists() and customers_pq.exists() and project_yaml.exists():
            return cls(directory, orders_pq, customers_pq, project_yaml, rows, dim_rows)

        rng = np.random.default_rng(42)

        # Dimension table: customers
        segments = np.array(["Enterprise", "MidMarket", "SMB", "Consumer"])
        countries = np.array(["US", "CA", "UK", "DE", "FR", "JP", "AU", "NL", "SE", "BR"])
        tier_vals = rng.integers(1, 6, size=dim_rows).astype("float64")
        tier_vals[rng.random(dim_rows) < 0.05] = np.nan
        active_vals = rng.random(dim_rows) > 0.12
        active_null = rng.random(dim_rows) < 0.05
        is_active = pd.array([pd.NA if n else bool(v) for v, n in zip(active_vals, active_null, strict=True)], dtype="boolean")

        base_signup = pd.Timestamp("2022-01-01")
        signup_offsets = pd.to_timedelta(rng.integers(0, 730, size=dim_rows), unit="D")
        customers = pd.DataFrame(
            {
                "customer_id": np.arange(1, dim_rows + 1, dtype=np.int64),
                "segment": segments[rng.integers(0, len(segments), size=dim_rows)],
                "country": countries[rng.integers(0, len(countries), size=dim_rows)],
                "tier": pd.array([pd.NA if np.isnan(x) else int(x) for x in tier_vals], dtype="Int64"),
                "is_active": is_active,
                "signup_date": (base_signup + signup_offsets).astype("datetime64[us]"),
                "ltv": np.round(rng.lognormal(mean=6.5, sigma=0.8, size=dim_rows), 2),
            }
        )
        customers.to_parquet(customers_pq, index=False)

        # Fact table: orders (16 columns covering numeric, nullable int/bool, string, datetime)
        categories = np.array(["Electronics", "Apparel", "Home", "Grocery", "Books", "Sports", "Beauty", "Toys"])
        regions = np.array(["North", "South", "East", "West", "Central"])
        statuses = np.array(["completed", "pending", "cancelled", "returned"])
        channels = np.array(["web", "mobile", "retail"])
        payments = np.array(["card", "ach", "wallet", "invoice"])

        qty_vals = rng.integers(1, 16, size=rows)
        qty_null = rng.random(rows) < 0.04
        quantity = pd.array([pd.NA if n else int(v) for v, n in zip(qty_vals, qty_null, strict=True)], dtype="Int64")

        prio_vals = rng.integers(1, 101, size=rows)
        prio_null = rng.random(rows) < 0.06
        priority_score = pd.array([pd.NA if n else int(v) for v, n in zip(prio_vals, prio_null, strict=True)], dtype="Int32")

        expr_vals = rng.random(rows) < 0.28
        expr_null = rng.random(rows) < 0.05
        is_express = pd.array([pd.NA if n else bool(v) for v, n in zip(expr_vals, expr_null, strict=True)], dtype="boolean")

        shipping = np.round(rng.uniform(0.0, 45.0, size=rows), 2)
        shipping[rng.random(rows) < 0.05] = np.nan

        start_ts = np.datetime64("2024-01-01T00:00:00", "us")
        sec_offsets = rng.integers(0, 730 * 86400, size=rows, dtype=np.int64)
        order_ts = start_ts + sec_offsets.astype("timedelta64[s]").astype("timedelta64[us]")

        note_pool = np.array([f"note_tag_{i:03d}" for i in range(400)])

        orders = pd.DataFrame(
            {
                "order_id": np.arange(1, rows + 1, dtype=np.int64),
                "customer_id": rng.integers(1, dim_rows + 1, size=rows, dtype=np.int64),
                "category": categories[rng.integers(0, len(categories), size=rows)],
                "region": regions[rng.integers(0, len(regions), size=rows)],
                "status": statuses[rng.integers(0, len(statuses), size=rows)],
                "channel": channels[rng.integers(0, len(channels), size=rows)],
                "payment_method": payments[rng.integers(0, len(payments), size=rows)],
                "amount": np.round(rng.uniform(12.0, 1200.0, size=rows), 2),
                "discount": np.round(rng.uniform(0.0, 0.35, size=rows), 3),
                "shipping_cost": shipping,
                "quantity": quantity,
                "priority_score": priority_score,
                "is_express": is_express,
                "is_gift": rng.random(rows) < 0.15,
                "order_ts": pd.Series(order_ts, dtype="datetime64[us]"),
                "notes": note_pool[rng.integers(0, len(note_pool), size=rows)],
            }
        )
        orders.to_parquet(orders_pq, index=False)
        project_yaml.write_text(METRICS_PROJECT_YAML, encoding="utf-8")

        return cls(directory, orders_pq, customers_pq, project_yaml, rows, dim_rows)


def _duckdb_source(dataset: BenchDataset, name: str = "local") -> Any:
    from lumen.sources.duckdb import DuckDBSource

    return DuckDBSource(
        uri=":memory:",
        name=name,
        tables={
            "orders": f"SELECT * FROM read_parquet('{dataset.orders_parquet}')",
            "customers": f"SELECT * FROM read_parquet('{dataset.customers_parquet}')",
        },
    )


def _load_metrics_into_editor(editor: Any, source: Any, dataset: BenchDataset) -> Any:
    from lumen.flowdash import METRICS_KEY, SOURCES_KEY
    from lumen.flowdash.metrics import ProjectMetrics
    from lumen.flowdash.project import load_project

    project = load_project(dataset.project_yaml, {SOURCES_KEY: {source.name: source}})
    metrics = ProjectMetrics(project)
    editor.context[METRICS_KEY] = metrics
    return project


# ---------------------------------------------------------------------------
# Benchmark Implementations
# ---------------------------------------------------------------------------


def bench_duckdb_source_init_and_schema(dataset: BenchDataset) -> dict[str, Any]:
    """Benchmark DuckDBSource init, cold/warm get_schema, and dataframe schemas."""
    import narwhals.stable.v2 as nw
    import pyarrow.parquet as pq

    from lumen.util import _narwhals_dataframe_schema, get_dataframe_schema

    # 1. Source initialization & get_tables()
    t0 = time.perf_counter()
    source = _duckdb_source(dataset)
    tables = source.get_tables()
    init_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Cold get_schema() on fact + dimension tables
    t1 = time.perf_counter()
    orders_schema = source.get_schema("orders")
    customers_schema = source.get_schema("customers")
    cold_schema_ms = (time.perf_counter() - t1) * 1000.0

    # 3. Warm get_schema() repeated lookups
    t2 = time.perf_counter()
    for _ in range(10):
        source.get_schema("orders")
        source.get_schema("customers")
    warm_schema_ms = (time.perf_counter() - t2) * 1000.0

    source.close()

    # 4. DataFrame schema extraction on 100k-row frames across backends
    pa_table = pq.read_table(dataset.orders_parquet)
    pd_df = pa_table.to_pandas()
    import polars as pl

    pl_df = pl.from_arrow(pa_table)

    t3 = time.perf_counter()
    pd_schema = get_dataframe_schema(pd_df)
    df_schema_pandas_ms = (time.perf_counter() - t3) * 1000.0

    t4 = time.perf_counter()
    pa_schema = _narwhals_dataframe_schema(nw.from_native(pa_table))
    df_schema_arrow_ms = (time.perf_counter() - t4) * 1000.0

    t5 = time.perf_counter()
    pl_schema = _narwhals_dataframe_schema(nw.from_native(pl_df))
    df_schema_polars_ms = (time.perf_counter() - t5) * 1000.0

    assert len(tables) == 2
    assert "amount" in orders_schema and "segment" in customers_schema
    assert len(pd_schema["items"]["properties"]) == 16
    assert len(pa_schema["items"]["properties"]) == 16
    assert len(pl_schema["items"]["properties"]) == 16

    return {
        "sub_ms": {
            "init_ms": round(init_ms, 2),
            "cold_schema_ms": round(cold_schema_ms, 2),
            "warm_schema_ms_10x": round(warm_schema_ms, 2),
            "df_schema_pandas_ms": round(df_schema_pandas_ms, 2),
            "df_schema_arrow_ms": round(df_schema_arrow_ms, 2),
            "df_schema_polars_ms": round(df_schema_polars_ms, 2),
        }
    }


def _make_conversion_fixtures(dataset: BenchDataset) -> dict[str, Any]:
    import duckdb
    import polars as pl
    import pyarrow.parquet as pq

    pa_nulls = pq.read_table(dataset.orders_parquet)
    pl_nulls = pl.from_arrow(pa_nulls)
    pd_raw = pa_nulls.to_pandas()

    # Variant without nulls in nullable int/bool columns + categorical column
    pd_nonulls = pd_raw.copy()
    pd_nonulls["quantity"] = pd_nonulls["quantity"].fillna(1).astype("int64")
    pd_nonulls["priority_score"] = pd_nonulls["priority_score"].fillna(50).astype("int32")
    pd_nonulls["is_express"] = pd_nonulls["is_express"].fillna(False).astype("bool")
    pd_nonulls["shipping_cost"] = pd_nonulls["shipping_cost"].fillna(0.0)
    pd_nonulls["category"] = pd_nonulls["category"].astype("category")

    import pyarrow as pa

    pa_nonulls = pa.Table.from_pandas(pd_nonulls, preserve_index=False)
    pl_nonulls = pl.from_arrow(pa_nonulls)

    # Also keep a DuckDB connection fetching Arrow results
    con = duckdb.connect(":memory:")
    duck_pa = con.sql(f"SELECT * FROM read_parquet('{dataset.orders_parquet}')").to_arrow_table()
    con.close()

    import narwhals.stable.v2 as nw

    from lumen.util import _to_pandas

    pd_nullable = _to_pandas(nw.from_native(pa_nulls))

    return {
        "pa_nulls": pa_nulls,
        "pl_nulls": pl_nulls,
        "pa_nonulls": pa_nonulls,
        "pl_nonulls": pl_nonulls,
        "pd_nonulls": pd_nonulls,
        "pd_nullable": pd_nullable,
        "duck_pa": duck_pa,
    }


def bench_dataframe_conversions_100k(dataset: BenchDataset, state: dict[str, Any] | None = None) -> dict[str, Any]:
    """Benchmark as_pandas, _to_pandas, to_backend, and widen_nullable on 100k x 16 frames."""
    import narwhals.stable.v2 as nw

    from lumen.util import (
        _to_pandas, as_pandas, to_backend, widen_nullable,
    )

    fixtures = state if state is not None else _make_conversion_fixtures(dataset)

    t0 = time.perf_counter()
    df_pa = as_pandas(fixtures["pa_nulls"])
    as_pandas_pa_nulls_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    df_pl = as_pandas(fixtures["pl_nulls"])
    as_pandas_pl_nulls_ms = (time.perf_counter() - t1) * 1000.0

    t2 = time.perf_counter()
    df_nonulls = _to_pandas(nw.from_native(fixtures["pa_nonulls"]))
    to_pandas_nonulls_ms = (time.perf_counter() - t2) * 1000.0

    t3 = time.perf_counter()
    df_pl_cat = _to_pandas(nw.from_native(fixtures["pl_nonulls"]))
    to_pandas_pl_cat_ms = (time.perf_counter() - t3) * 1000.0

    t4 = time.perf_counter()
    df_duck = as_pandas(fixtures["duck_pa"])
    duck_arrow_to_pandas_ms = (time.perf_counter() - t4) * 1000.0

    t5 = time.perf_counter()
    widened = widen_nullable(fixtures["pd_nullable"])
    widen_nullable_ms = (time.perf_counter() - t5) * 1000.0

    t6 = time.perf_counter()
    pa_back = to_backend(fixtures["pd_nonulls"], "pyarrow")
    pl_back = to_backend(pa_back, "polars")
    roundtrip_to_backend_ms = (time.perf_counter() - t6) * 1000.0

    assert len(df_pa) == dataset.rows
    assert len(df_pl) == dataset.rows
    assert len(df_nonulls) == dataset.rows
    assert len(df_pl_cat) == dataset.rows
    assert len(df_duck) == dataset.rows
    assert len(widened) == dataset.rows
    assert len(pl_back) == dataset.rows

    return {
        "sub_ms": {
            "as_pandas_pa_nulls_ms": round(as_pandas_pa_nulls_ms, 2),
            "as_pandas_pl_nulls_ms": round(as_pandas_pl_nulls_ms, 2),
            "to_pandas_nonulls_cat_ms": round(to_pandas_nonulls_ms, 2),
            "to_pandas_pl_cat_ms": round(to_pandas_pl_cat_ms, 2),
            "duck_arrow_to_pandas_ms": round(duck_arrow_to_pandas_ms, 2),
            "widen_nullable_ms": round(widen_nullable_ms, 2),
            "roundtrip_pd_pa_pl_ms": round(roundtrip_to_backend_ms, 2),
        }
    }


def bench_flowdash_app_startup_and_data_page(dataset: BenchDataset) -> dict[str, Any]:
    """Benchmark build_routes startup, session creation, and Data catalog + drawer render."""
    from bokeh.document import Document
    from panel.io.state import set_curdoc

    from lumen.flowdash.app import build_routes
    from lumen.flowdash.data_section import DataPage
    from lumen.flowdash.nodes import SOURCES_KEY

    work_dir = Path(tempfile.mkdtemp(prefix="lumen_bench_app_"))
    app = None
    doc = Document()
    try:
        shutil.copy(dataset.project_yaml, work_dir / "flowdash.yaml")
        db_path = work_dir / "dash.db"
        upload_dir = work_dir / "uploads"

        t0 = time.perf_counter()
        routes = build_routes(
            [str(dataset.orders_parquet), str(dataset.customers_parquet)],
            db_path=db_path,
            project=work_dir / "flowdash.yaml",
            upload_dir=upload_dir,
        )
        build_routes_ms = (time.perf_counter() - t0) * 1000.0

        with set_curdoc(doc):
            t1 = time.perf_counter()
            app = routes["/"]( )
            session_init_ms = (time.perf_counter() - t1) * 1000.0

            t2 = time.perf_counter()
            page = DataPage(app, app.project, search="?table=local.orders", admin=True)
            data_page_ms = (time.perf_counter() - t2) * 1000.0

            t3 = time.perf_counter()
            root = page.__panel__().get_root(doc)
            doc.add_root(root)
            data_root_ms = (time.perf_counter() - t3) * 1000.0

        assert page.n_tables == 2
        assert page.catalog is not None

        # Close sources opened by build_routes
        sources = (app.editor.context or {}).get(SOURCES_KEY, {})
        for src in sources.values():
            if hasattr(src, "close"):
                src.close()

        return {
            "bokeh_model_count": len(doc.models._models),
            "sub_ms": {
                "build_routes_ms": round(build_routes_ms, 2),
                "session_init_ms": round(session_init_ms, 2),
                "data_page_ms": round(data_page_ms, 2),
                "data_root_ms": round(data_root_ms, 2),
            },
        }
    finally:
        if app is not None and getattr(app, "editor", None) is not None:
            app.editor.dispose()
        doc.clear()
        shutil.rmtree(work_dir, ignore_errors=True)


def _hydrate_realistic_dashboard(dataset: BenchDataset) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Build and hydrate a 12-node FlowDash dashboard attached to a live Bokeh Document."""
    from bokeh.core.json_encoder import serialize_json
    from bokeh.document import Document
    from bokeh.embed.bundle import bundle_for_objs_and_resources
    from bokeh.resources import Resources
    from panel.io.state import set_curdoc
    from panel_flowdash import FlowDash
    from panel_flowdash.agent import DashboardOps

    from lumen.flowdash import (
        COMPONENTS, FILTER_ID, METRIC_ID, SOURCE_ID, SQL_ID, TABLE_ID,
        TABLE_VIEW_ID, VIEW_ID, bind_source,
    )

    doc = Document()
    source = _duckdb_source(dataset, name="local")

    with set_curdoc(doc):
        editor = FlowDash(components=COMPONENTS, notifications=False)
        bind_source(editor, source, "local")
        _load_metrics_into_editor(editor, source, dataset)
        ops = DashboardOps(editor)

        # 1 Source + 1 Table + 2 Filters
        ops.add_node(SOURCE_ID, {"ref": "local"}, name="local")
        ops.add_node(TABLE_ID, {"table": "orders", "limit": 10_000}, name="orders_tbl")
        ops.connect("local.source", "orders_tbl.source")

        ops.add_node(FILTER_ID, {"field": "category"}, name="cat_filter")
        ops.connect("orders_tbl.pipeline", "cat_filter.pipeline")

        ops.add_node(FILTER_ID, {"field": "region"}, name="region_filter")
        ops.connect("cat_filter.filtered", "region_filter.pipeline")

        # 2 SQL nodes + 1 Metric node
        ops.add_node(
            SQL_ID,
            {
                "sql": (
                    "SELECT o.category, c.segment, SUM(o.amount) AS total_amount, "
                    "COUNT(*) AS order_count FROM orders o "
                    "JOIN customers c ON o.customer_id = c.customer_id "
                    "GROUP BY o.category, c.segment"
                ),
                "table": "by_category",
            },
            name="by_category",
        )
        ops.connect("local.source", "by_category.source")

        ops.add_node(
            SQL_ID,
            {
                "sql": (
                    "SELECT DATE_TRUNC('month', order_ts) AS month, region, "
                    "SUM(amount) AS revenue, SUM(COALESCE(quantity, 0)) AS units "
                    "FROM orders GROUP BY 1, 2 ORDER BY 1"
                ),
                "table": "monthly_trend",
            },
            name="monthly_trend",
        )
        ops.connect("local.source", "monthly_trend.source")

        ops.add_node(
            METRIC_ID,
            {
                "metric": "order_metrics",
                "measures": ["total_amount", "order_count", "avg_amount"],
                "dimensions": ["region"],
                "order_by": ["-total_amount"],
            },
            name="region_metric",
        )

        # 2 Vega-Lite chart nodes + 1 Table view node (with tile placement)
        ops.add_node(
            VIEW_ID,
            {
                "spec": {
                    "mark": "bar",
                    "title": "Revenue by Category & Segment",
                    "encoding": {
                        "x": {"field": "category", "type": "nominal"},
                        "y": {"field": "total_amount", "aggregate": "sum", "type": "quantitative"},
                        "color": {"field": "segment", "type": "nominal"},
                    },
                }
            },
            name="category_chart",
        )
        ops.connect("by_category.result", "category_chart.pipeline")
        ops.place_tile("category_chart", area="grid", width=50, height=340)

        ops.add_node(
            VIEW_ID,
            {
                "spec": {
                    "mark": "line",
                    "title": "Monthly Revenue Trend",
                    "encoding": {
                        "x": {"field": "month", "type": "temporal"},
                        "y": {"field": "revenue", "aggregate": "sum", "type": "quantitative"},
                        "color": {"field": "region", "type": "nominal"},
                    },
                }
            },
            name="trend_chart",
        )
        ops.connect("monthly_trend.result", "trend_chart.pipeline")
        ops.place_tile("trend_chart", area="grid", width=50, height=340)

        ops.add_node(TABLE_VIEW_ID, {"spec": {"page_size": 25}}, name="orders_table")
        ops.connect("region_filter.filtered", "orders_table.pipeline")
        ops.place_tile("orders_table", area="grid", width=100, height=380)

        # 3 KPI nodes in top bar reading Metric / SQL aggregates
        ops.add_node("Widgets/KPI", {"label": "Total Revenue", "format": ",.0f", "prefix": "$"}, name="kpi_revenue")
        ops.connect(
            "region_metric.result",
            "kpi_revenue.value",
            [{"op": "column", "column": "total_amount"}, {"op": "aggregate", "how": "sum"}],
        )
        ops.place_tile("kpi_revenue", area="top")

        ops.add_node("Widgets/KPI", {"label": "Total Orders", "format": ",.0f"}, name="kpi_orders")
        ops.connect(
            "region_metric.result",
            "kpi_orders.value",
            [{"op": "column", "column": "order_count"}, {"op": "aggregate", "how": "sum"}],
        )
        ops.place_tile("kpi_orders", area="top")

        ops.add_node("Widgets/KPI", {"label": "Monthly Units", "format": ",.0f"}, name="kpi_units")
        ops.connect(
            "monthly_trend.result",
            "kpi_units.value",
            [{"op": "column", "column": "units"}, {"op": "aggregate", "how": "sum"}],
        )
        ops.place_tile("kpi_units", area="top")

        # Global filter bar (1 categorical + 1 numeric range)
        editor.set_filters(
            [
                {"column": "category", "label": "Category"},
                {"column": "amount", "label": "Order Amount", "widget": "range"},
            ]
        )

        # Build Bokeh Document root & serialize JSON + bundles
        import panel as pn

        root = editor.__panel__().get_root(doc)
        doc.add_root(root)
        doc_json_bytes = len(serialize_json(doc.to_json()).encode("utf-8"))
        bundle = bundle_for_objs_and_resources(doc.roots, Resources(mode="cdn"))
        loaded_extensions = sorted(pn.extension._loaded_extensions)

    meta = {
        "bokeh_model_count": len(doc.models._models),
        "doc_json_bytes": doc_json_bytes,
        "loaded_extensions": loaded_extensions,
        "js_bundle_count": len(bundle.js_files),
        "css_bundle_count": len(bundle.css_files),
        "js_files": [str(u) for u in bundle.js_files],
        "css_files": [str(u) for u in bundle.css_files],
    }
    return editor, ops, (doc, source), meta


def bench_lumen_flowdash_hydrate_dashboard(dataset: BenchDataset) -> dict[str, Any]:
    """Benchmark hydrating a realistic 12-node FlowDash dashboard + Document serialization."""
    editor, _ops, (doc, source), meta = _hydrate_realistic_dashboard(dataset)
    try:
        assert meta["bokeh_model_count"] > 100
        assert meta["doc_json_bytes"] > 10_000
        return meta
    finally:
        editor.dispose()
        source.close()
        doc.clear()


def _make_propagate_state(dataset: BenchDataset) -> dict[str, Any]:
    editor, ops, (doc, source), _meta = _hydrate_realistic_dashboard(dataset)
    return {"editor": editor, "ops": ops, "doc": doc, "source": source, "step": 0}


def bench_lumen_filter_and_sql_propagate(
    dataset: BenchDataset, state: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Benchmark global + local filter updates propagating through DuckDB to live views."""
    from panel.io.state import set_curdoc

    owned = state is None
    if owned:
        state = _make_propagate_state(dataset)

    editor = state["editor"]
    ops = state["ops"]
    doc = state["doc"]
    source = state["source"]
    step = state["step"]
    state["step"] += 1

    # Alternate filter selections so every repeat performs real re-queries & propagation
    if step % 2 == 0:
        cats = ["Electronics", "Apparel"]
        amt_range = [100.0, 800.0]
        reg = ["North", "East"]
    else:
        cats = ["Home", "Sports", "Books"]
        amt_range = [50.0, 500.0]
        reg = ["South", "West"]

    try:
        with set_curdoc(doc):
            t0 = time.perf_counter()
            editor.set_filter_value("category", cats)
            editor.set_filter_value("amount", amt_range)
            global_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            region_node = editor.node_component(ops.instance_id("region_filter"))
            region_node.value = reg
            local_filter_ms = (time.perf_counter() - t1) * 1000.0

        chart_node = editor.node_component(ops.instance_id("category_chart"))
        table_node = editor.node_component(ops.instance_id("orders_table"))
        chart_df = chart_node._object.pipeline.data
        table_df = table_node._object.pipeline.data
        assert set(chart_df["category"].unique()).issubset(set(cats))
        assert len(table_df) > 0

        return {
            "sub_ms": {
                "global_filter_propagate_ms": round(global_ms, 2),
                "local_filter_propagate_ms": round(local_filter_ms, 2),
            }
        }
    finally:
        if owned:
            editor.dispose()
            source.close()
            doc.clear()


async def _run_agent_tool_sequence(dataset: BenchDataset) -> dict[str, Any]:
    from panel_flowdash.agent.tools import preview_dashboard
    from pydantic_ai.messages import ModelResponse, TextPart
    from pydantic_ai.models.function import FunctionModel

    from lumen.agent.authoring import add_chart, add_sql
    from lumen.agent.controls import add_kpi
    from lumen.agent.data import (
        describe_table, list_tables, name_problems, run_sql,
    )
    from lumen.agent.headless import AgentSession
    from lumen.data.sql import clean_sql, validate_read_only_sql
    from lumen.flowdash.checks import check_query

    source = _duckdb_source(dataset, name="local")
    dummy_model = FunctionModel(lambda _m, _i: ModelResponse([TextPart("")]))
    session = AgentSession(source, dummy_model)
    ctx = SimpleNamespace(deps=session.deps, messages=[], run_id="bench")

    try:
        t0 = time.perf_counter()
        raw_sql = "```sql\nSELECT category, SUM(amount) AS revenue FROM orders WHERE amount > 50 GROUP BY category;\n```"
        cleaned = clean_sql(raw_sql, source.dialect)
        validate_read_only_sql(cleaned, source.dialect)
        check_query(cleaned, source)
        _ = name_problems(cleaned, source)
        sql_check_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        listing = await list_tables(ctx)
        detail = await describe_table(ctx, "orders")
        catalog_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        preview_text = await run_sql(
            ctx,
            "SELECT region, COUNT(*) AS orders, SUM(amount) AS total_amount FROM orders GROUP BY region ORDER BY total_amount DESC",
        )
        run_sql_ms = (time.perf_counter() - t2) * 1000.0

        t3 = time.perf_counter()
        await add_sql(
            ctx,
            "local",
            "category_totals",
            "SELECT category, SUM(amount) AS revenue, COUNT(*) AS orders FROM orders GROUP BY category ORDER BY revenue DESC",
        )
        await add_sql(
            ctx,
            "local",
            "headline_totals",
            "SELECT SUM(amount) AS total_revenue FROM orders",
        )
        chart_res = add_chart(
            ctx,
            "category_totals",
            "category_revenue_chart",
            {
                "mark": "bar",
                "title": "Revenue by Category",
                "encoding": {
                    "x": {"field": "category", "type": "nominal"},
                    "y": {"field": "revenue", "type": "quantitative"},
                },
            },
        )
        kpi_res = add_kpi(ctx, "headline_totals", "total_revenue_kpi", label="Total Revenue", unit="$")
        dash_preview = await preview_dashboard(ctx)
        authoring_ms = (time.perf_counter() - t3) * 1000.0

        assert "orders" in listing and "amount" in detail
        assert "5 rows" in preview_text
        assert "category_revenue_chart" in chart_res
        assert "total_revenue_kpi" in kpi_res
        assert "category_totals" in dash_preview

        return {
            "sub_ms": {
                "sql_check_ms": round(sql_check_ms, 2),
                "catalog_summary_ms": round(catalog_ms, 2),
                "run_sql_ms": round(run_sql_ms, 2),
                "authoring_and_preview_ms": round(authoring_ms, 2),
            }
        }
    finally:
        session.close()
        source.close()


def bench_agent_sql_and_tool_ops(dataset: BenchDataset) -> dict[str, Any]:
    """Benchmark non-LLM agent SQL validation, catalog listing, run_sql, and authoring tools."""
    return asyncio.run(_run_agent_tool_sequence(dataset))


@dataclasses.dataclass(frozen=True)
class BenchmarkSpec:
    name: str
    description: str
    fn: Callable[..., dict[str, Any]]
    make_state: Callable[[BenchDataset], Any] | None = None
    cleanup_state: Callable[[Any], None] | None = None


def _cleanup_conversion_state(state: dict[str, Any]) -> None:
    state.clear()


def _cleanup_propagate_state(state: dict[str, Any]) -> None:
    state["editor"].dispose()
    state["source"].close()
    state["doc"].clear()
    state.clear()


BENCHMARKS: list[BenchmarkSpec] = [
    BenchmarkSpec(
        name="duckdb_source_init_and_schema",
        description="DuckDBSource init over Parquet, cold/warm get_schema, and 100k-row frame schemas.",
        fn=bench_duckdb_source_init_and_schema,
    ),
    BenchmarkSpec(
        name="dataframe_conversions_100k",
        description="as_pandas, _to_pandas, to_backend, and widen_nullable on 100k x 16 frames.",
        fn=bench_dataframe_conversions_100k,
        make_state=_make_conversion_fixtures,
        cleanup_state=_cleanup_conversion_state,
    ),
    BenchmarkSpec(
        name="flowdash_app_startup_and_data_page",
        description="build_routes startup, FlowDash session init, and DataPage catalog/drawer render.",
        fn=bench_flowdash_app_startup_and_data_page,
    ),
    BenchmarkSpec(
        name="lumen_flowdash_hydrate_dashboard",
        description="Hydrate 12-node FlowDash dashboard + Document root, to_json(), and JS/CSS bundles.",
        fn=bench_lumen_flowdash_hydrate_dashboard,
    ),
    BenchmarkSpec(
        name="lumen_filter_and_sql_propagate",
        description="Update global & local filters and propagate through DuckDB to live views.",
        fn=bench_lumen_filter_and_sql_propagate,
        make_state=_make_propagate_state,
        cleanup_state=_cleanup_propagate_state,
    ),
    BenchmarkSpec(
        name="agent_sql_and_tool_ops",
        description="Non-LLM agent SQL checks, list_tables/describe_table, run_sql, add_sql/add_chart/add_kpi/preview.",
        fn=bench_agent_sql_and_tool_ops,
    ),
]

BENCHMARKS_BY_NAME = {spec.name: spec for spec in BENCHMARKS}


# ---------------------------------------------------------------------------
# Subprocess Memory Worker & Profiling Helpers
# ---------------------------------------------------------------------------


def _run_subprocess_memory_worker(spec: BenchmarkSpec, dataset: BenchDataset) -> dict[str, Any]:
    """Measure clean-process OS RSS without tracemalloc overhead, then operation Python heap."""
    # Pass 1: measure true OS RSS high-water mark and retained RSS without tracemalloc active.
    state = spec.make_state(dataset) if spec.make_state else None
    gc.collect()
    gc.collect()
    rss_before = _get_current_rss_bytes()
    try:
        result = spec.fn(dataset, state) if state is not None else spec.fn(dataset)
        meta = dict(result)
        del result
    finally:
        if state is not None and spec.cleanup_state is not None:
            spec.cleanup_state(state)
        state = None
    peak_rss = _get_peak_rss_bytes()
    gc.collect()
    gc.collect()
    rss_after = _get_current_rss_bytes()

    # Pass 2: measure per-operation Python heap peak and post-GC retention via tracemalloc.
    state2 = spec.make_state(dataset) if spec.make_state else None
    gc.collect()
    tracemalloc.start(1)
    try:
        result2 = spec.fn(dataset, state2) if state2 is not None else spec.fn(dataset)
        py_current, py_peak = tracemalloc.get_traced_memory()
        del result2
    finally:
        if state2 is not None and spec.cleanup_state is not None:
            spec.cleanup_state(state2)
        state2 = None
    gc.collect()
    gc.collect()
    py_retained, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "rss_before_mb": _bytes_to_mb(rss_before),
        "rss_after_mb": _bytes_to_mb(rss_after),
        "rss_delta_mb": round(_bytes_to_mb(rss_after - rss_before), 3),
        "peak_rss_mb": _bytes_to_mb(peak_rss),
        "peak_rss_delta_mb": round(_bytes_to_mb(peak_rss - rss_before), 3),
        "py_alloc_kb": _bytes_to_kb(py_current),
        "py_peak_mb": _bytes_to_mb(py_peak),
        "py_retained_kb": _bytes_to_kb(py_retained),
        "metadata": meta,
    }


def _measure_memory_in_subprocess(spec: BenchmarkSpec, dataset: BenchDataset) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--_subprocess-bench",
        spec.name,
        "--_dataset-dir",
        str(dataset.directory),
        "--_rows",
        str(dataset.rows),
        "--_dim-rows",
        str(dataset.dim_rows),
    ]
    env = os.environ.copy()
    env.setdefault("PYTHONPATH", f"{REPO_ROOT}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep))
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True, env=env)
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("__MEM_JSON__"):
            return json.loads(line[len("__MEM_JSON__") :])
    raise RuntimeError(f"Subprocess worker did not emit JSON for {spec.name}:\n{proc.stdout}\n{proc.stderr}")


def _extract_profile(prof: cProfile.Profile, top_n: int = 15) -> dict[str, list[dict[str, Any]]]:
    stats = pstats.Stats(prof)
    entries = []
    for (filename, lineno, funcname), (cc, nc, tt, ct, _callers) in stats.stats.items():
        short_file = filename
        for marker in ("/lumen/", "/panel_flowdash/", "/panel/", "/bokeh/", "/sqlglot/", "/pandas/", "/duckdb/", "/narwhals/", "/pyarrow/"):
            idx = filename.find(marker)
            if idx != -1:
                short_file = filename[idx + 1 :]
                break
        entries.append(
            {
                "file_line": f"{short_file}:{lineno}",
                "func": funcname,
                "prim_calls": int(cc),
                "ncalls": int(nc),
                "tottime_ms": round(tt * 1000.0, 2),
                "cumtime_ms": round(ct * 1000.0, 2),
            }
        )
    by_cum = sorted(entries, key=lambda item: item["cumtime_ms"], reverse=True)[:top_n]
    by_tot = sorted(entries, key=lambda item: item["tottime_ms"], reverse=True)[:top_n]
    return {"top_cumulative": by_cum, "top_self": by_tot}


def _print_profile(name: str, profile_data: dict[str, list[dict[str, Any]]]) -> None:
    print(f"\n--- cProfile: {name} ---")
    for label, key in (("Top by cumulative time", "top_cumulative"), ("Top by self time", "top_self")):
        print(f"  {label}:")
        print(f"  {'Function':<36} {'Calls':>9} {'Self ms':>9} {'Cum ms':>9}  Location")
        for row in profile_data[key]:
            calls = str(row["ncalls"]) if row["ncalls"] == row["prim_calls"] else f"{row['ncalls']}/{row['prim_calls']}"
            print(
                f"  {row['func'][:36]:<36} {calls:>9} {row['tottime_ms']:>9.2f} {row['cumtime_ms']:>9.2f}  {row['file_line']}"
            )


def run_suite(
    *,
    quick: bool = False,
    repeats: int | None = None,
    filter_substr: str | None = None,
    profile: bool = False,
    isolate_rss: bool = True,
) -> dict[str, Any]:
    rows = 5_000 if quick else 100_000
    dim_rows = 200 if quick else 2_000
    n_repeats = repeats if repeats is not None else (2 if quick else 7)

    selected = [
        spec for spec in BENCHMARKS
        if not filter_substr or filter_substr.lower() in spec.name.lower()
    ]
    if not selected:
        raise ValueError(f"No benchmarks matched filter {filter_substr!r}")

    import panel_flowdash

    import lumen

    with tempfile.TemporaryDirectory(prefix="lumen_perf_data_") as tmp_dir:
        dataset = BenchDataset.create(Path(tmp_dir), rows=rows, dim_rows=dim_rows)
        results: dict[str, Any] = {}

        for spec in selected:
            print(f"  -> running {spec.name} ...", file=sys.stderr, flush=True)
            # Run isolated memory measurement first when requested so clean-process RSS
            # and loaded extension lists reflect only this benchmark.
            mem_info = _measure_memory_in_subprocess(spec, dataset) if isolate_rss else {}

            state = spec.make_state(dataset) if spec.make_state else None
            last_meta: dict[str, Any] = {}
            samples_ms: list[float] = []
            try:
                # 1 warm-up iteration excluded from timing statistics
                gc.collect()
                spec.fn(dataset, state) if state is not None else spec.fn(dataset)

                for _ in range(n_repeats):
                    gc.collect()
                    t0 = time.perf_counter()
                    meta = spec.fn(dataset, state) if state is not None else spec.fn(dataset)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    samples_ms.append(elapsed_ms)
                    last_meta = meta

                profile_data = None
                if profile:
                    prof = cProfile.Profile()
                    prof.enable()
                    spec.fn(dataset, state) if state is not None else spec.fn(dataset)
                    prof.disable()
                    profile_data = _extract_profile(prof)
            finally:
                if state is not None and spec.cleanup_state is not None:
                    spec.cleanup_state(state)

            if not mem_info:
                # Fallback single-process tracemalloc + current RSS estimate when --no-isolate-rss
                gc.collect()
                rss_before = _get_current_rss_bytes()
                tracemalloc.start(10)
                st = spec.make_state(dataset) if spec.make_state else None
                try:
                    res = spec.fn(dataset, st) if st is not None else spec.fn(dataset)
                    py_current, py_peak = tracemalloc.get_traced_memory()
                finally:
                    if st is not None and spec.cleanup_state is not None:
                        spec.cleanup_state(st)
                    st = None
                peak_rss = _get_peak_rss_bytes()
                del res
                gc.collect()
                py_retained, _ = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                rss_after = _get_current_rss_bytes()
                mem_info = {
                    "rss_before_mb": _bytes_to_mb(rss_before),
                    "rss_after_mb": _bytes_to_mb(rss_after),
                    "rss_delta_mb": round(_bytes_to_mb(rss_after - rss_before), 3),
                    "peak_rss_mb": _bytes_to_mb(peak_rss),
                    "peak_rss_delta_mb": round(_bytes_to_mb(peak_rss - rss_before), 3),
                    "py_alloc_kb": _bytes_to_kb(py_current),
                    "py_peak_mb": _bytes_to_mb(py_peak),
                    "py_retained_kb": _bytes_to_kb(py_retained),
                    "metadata": last_meta,
                }

            # Prefer isolated clean-process metadata when available for loaded extensions/bundles
            merged_meta = dict(last_meta)
            iso_meta = mem_info.get("metadata") or {}
            for key in ("loaded_extensions", "js_bundle_count", "css_bundle_count", "js_files", "css_files"):
                if key in iso_meta:
                    merged_meta[key] = iso_meta[key]

            stats = _summarize_times(samples_ms)
            entry = {
                "description": spec.description,
                **stats,
                "alloc_kb": mem_info["py_alloc_kb"],
                "py_peak_mb": mem_info["py_peak_mb"],
                "py_retained_kb": mem_info["py_retained_kb"],
                "rss_before_mb": mem_info["rss_before_mb"],
                "rss_after_mb": mem_info["rss_after_mb"],
                "rss_delta_mb": mem_info["rss_delta_mb"],
                "peak_rss_mb": mem_info["peak_rss_mb"],
                "peak_rss_delta_mb": mem_info["peak_rss_delta_mb"],
                "metadata": merged_meta,
            }
            if profile_data is not None:
                entry["profile"] = profile_data
            results[spec.name] = entry

    return {
        "schema_version": 1,
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "environment": {
            "python": sys.version.split()[0],
            "platform": sys.platform,
            "lumen_file": str(Path(lumen.__file__).resolve()),
            "panel_flowdash_file": str(Path(panel_flowdash.__file__).resolve()),
        },
        "config": {
            "quick": quick,
            "rows": rows,
            "dim_rows": dim_rows,
            "repeats": n_repeats,
            "isolate_rss": isolate_rss,
        },
        "benchmarks": results,
    }


def print_summary(report: dict[str, Any], *, show_profile: bool = False) -> None:
    cfg = report["config"]
    env = report["environment"]
    print(
        f"Lumen FlowDash Benchmark Suite | rows={cfg['rows']:,} dim={cfg['dim_rows']:,} "
        f"repeats={cfg['repeats']} quick={cfg['quick']}"
    )
    print(f"  lumen:          {env['lumen_file']}")
    print(f"  panel_flowdash: {env['panel_flowdash_file']}")
    print()
    header = (
        f"{'Benchmark':<36} {'Median':>8} {'p95':>8} {'Min':>8} {'IQR':>7} "
        f"{'PeakRSS':>8} {'RSSd':>7} {'PyPeak':>7} {'PyRet':>8}"
    )
    units = (
        f"{'':<36} {'(ms)':>8} {'(ms)':>8} {'(ms)':>8} {'(ms)':>7} "
        f"{'(MB)':>8} {'(MB)':>7} {'(MB)':>7} {'(KB)':>8}"
    )
    print(header)
    print(units)
    print("-" * len(header))
    for name, b in report["benchmarks"].items():
        print(
            f"{name:<36} {b['median_ms']:>8.1f} {b['p95_ms']:>8.1f} {b['min_ms']:>8.1f} {b['iqr_ms']:>7.1f} "
            f"{b['peak_rss_mb']:>8.1f} {b['rss_delta_mb']:>+7.1f} {b['py_peak_mb']:>7.2f} {b['py_retained_kb']:>8.1f}"
        )

    hydrate = report["benchmarks"].get("lumen_flowdash_hydrate_dashboard")
    if hydrate and "metadata" in hydrate:
        meta = hydrate["metadata"]
        print()
        print(
            "Document metrics (hydrate_dashboard): "
            f"models={meta.get('bokeh_model_count')}, "
            f"json={meta.get('doc_json_bytes', 0):,} bytes, "
            f"extensions={meta.get('loaded_extensions')}, "
            f"js_bundles={meta.get('js_bundle_count')}, "
            f"css_bundles={meta.get('css_bundle_count')}"
        )

    if show_profile:
        for name, b in report["benchmarks"].items():
            if "profile" in b:
                _print_profile(name, b["profile"])


def compare_reports(baseline_path: Path, candidate_path: Path) -> None:
    base = json.loads(baseline_path.read_text(encoding="utf-8"))
    cand = json.loads(candidate_path.read_text(encoding="utf-8"))
    b_map = base.get("benchmarks", {})
    c_map = cand.get("benchmarks", {})
    names = [n for n in b_map if n in c_map]
    if not names:
        print("No overlapping benchmarks to compare.")
        return

    print(f"Baseline:  {baseline_path}")
    print(f"Candidate: {candidate_path}")
    print()
    header = (
        f"{'Benchmark':<34} {'Base med':>9} {'Cand med':>9} {'Delta':>9} {'Speedup':>8} "
        f"{'BaseRSS':>8} {'CandRSS':>8} {'RSSd':>7} {'PyPeakD':>8}"
    )
    print(header)
    print("-" * len(header))
    for name in names:
        b = b_map[name]
        c = c_map[name]
        b_med, c_med = b["median_ms"], c["median_ms"]
        pct = ((c_med - b_med) / b_med * 100.0) if b_med else 0.0
        speedup = (b_med / c_med) if c_med else 0.0
        rss_diff = c["peak_rss_mb"] - b["peak_rss_mb"]
        py_diff = c["py_peak_mb"] - b["py_peak_mb"]
        print(
            f"{name:<34} {b_med:>8.1f}m {c_med:>8.1f}m {pct:>+8.1f}% {speedup:>7.2f}x "
            f"{b['peak_rss_mb']:>7.1f}M {c['peak_rss_mb']:>7.1f}M {rss_diff:>+6.1f}M {py_diff:>+7.2f}M"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run or compare Lumen FlowDash benchmarks.")
    parser.add_argument("--quick", action="store_true", help="Run small/fast configuration for CI smoke checks.")
    parser.add_argument("--repeats", type=int, default=None, help="Timed repeats per benchmark (after 1 warm-up).")
    parser.add_argument("--filter", default=None, help="Only run benchmarks matching this substring.")
    parser.add_argument("--profile", action="store_true", help="Collect and print cProfile top functions.")
    parser.add_argument("--output", type=Path, default=None, help="Write JSON results to this path.")
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("BASELINE_JSON", "CANDIDATE_JSON"),
        type=Path,
        default=None,
        help="Compare two saved benchmark JSON files.",
    )
    parser.add_argument(
        "--no-isolate-rss",
        action="store_true",
        help="Skip spawning a clean subprocess per benchmark for Peak RSS measurement.",
    )
    # Internal worker arguments for isolated RSS measurement
    parser.add_argument("--_subprocess-bench", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_dataset-dir", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_rows", type=int, default=100_000, help=argparse.SUPPRESS)
    parser.add_argument("--_dim-rows", type=int, default=2_000, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args._subprocess_bench is not None:
        spec = BENCHMARKS_BY_NAME[args._subprocess_bench]
        dataset = BenchDataset.create(args._dataset_dir, rows=args._rows, dim_rows=args._dim_rows)
        payload = _run_subprocess_memory_worker(spec, dataset)
        print("__MEM_JSON__" + json.dumps(payload), flush=True)
        return 0

    if args.compare is not None:
        compare_reports(args.compare[0], args.compare[1])
        return 0

    report = run_suite(
        quick=args.quick,
        repeats=args.repeats,
        filter_substr=args.filter,
        profile=args.profile,
        isolate_rss=(not args.quick) and (not args.no_isolate_rss),
    )
    print_summary(report, show_profile=args.profile)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved JSON baseline to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
