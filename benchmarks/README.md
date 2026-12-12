# Lumen FlowDash Performance and Memory Benchmarks

Reproducible latency, CPU profile, and peak memory benchmark suite for Lumen (`--flowdash`) on deterministic synthetic Parquet/DuckDB datasets.

## Scenarios

1. `duckdb_source_init_and_schema`: Initializing `DuckDBSource` over Parquet tables, running `get_tables()`, cold and warm `get_schema()`, and `get_dataframe_schema()` across pandas and Narwhals/Arrow frames.
2. `dataframe_conversions_100k`: Benchmarking `as_pandas`, `_to_pandas`, `to_backend`, and `widen_nullable` on 100k x 16 Arrow, Polars, and DuckDB frames (with and without nullable integer/boolean columns and categoricals).
3. `flowdash_app_startup_and_data_page`: Building a Lumen FlowDash application (registering sources, metrics, component factories, and rendering the Data catalog section and table drawer).
4. `lumen_flowdash_hydrate_dashboard`: Hydrating a multi-node Lumen FlowDash dashboard (Table, Filter, SQL, Metric, Vega-Lite, Table view, and KPI nodes), building the Bokeh `Document` root, serializing `doc.to_json()`, and recording loaded Panel extensions and JS/CSS bundles.
5. `lumen_filter_and_sql_propagate`: Propagating categorical and range filter updates through `DuckDBSource`, SQL, and Metric nodes into downstream views attached to a live Bokeh `Document`.
6. `agent_sql_and_tool_ops`: Running non-LLM agent tool operations (`sqlglot` SQL catalog/syntax checks, `run_sql`, catalog summaries, programmatic `add_sql` / `add_chart` / `add_kpi`, and `preview_dashboard`).

## Usage

```bash
# Fast CI smoke check (5k rows, 2 repeats, single-process memory)
pixi run -e test-314 python benchmarks/run_benchmarks.py --quick

# Full 100k-row baseline with subprocess-isolated Peak RSS and JSON output
pixi run -e test-314 python benchmarks/run_benchmarks.py --repeats 5 --output lumen-baseline.json

# Profile specific benchmarks with cProfile hotspots
pixi run -e test-314 python benchmarks/run_benchmarks.py --filter hydrate --profile

# Compare two JSON runs (latency + Peak RSS + Python heap peak)
pixi run -e test-314 python benchmarks/run_benchmarks.py --compare baseline.json candidate.json
```

## Metrics Recorded

- `median_ms`, `p95_ms`, `min_ms`, `iqr_ms`: Wall-clock latency across timed repeats (after 1 warm-up iteration).
- `peak_rss_mb`, `rss_delta_mb`: Subprocess-isolated native Peak RSS (`ru_maxrss`, normalized across macOS and Linux) and resident delta after `gc.collect()`, capturing DuckDB, PyArrow, Polars, and NumPy native memory.
- `py_peak_mb`, `py_retained_kb`: Python heap peak and retained KiB after `gc.collect()` via `tracemalloc`.
- Document metadata: `bokeh_model_count`, `doc_json_bytes`, `loaded_extensions`, `js_bundle_count`, and `css_bundle_count`.
