# Lumen FlowDash Performance and Memory Benchmarks

Reproducible latency, CPU profile, and peak memory benchmark suite for Lumen (`--flowdash`) on deterministic synthetic Parquet/DuckDB datasets.

## Scenarios

1. `duckdb_source_init_and_schema`: Initializing `DuckDBSource` over Parquet tables, running `get_tables()`, cold and warm `get_schema()`, and `get_dataframe_schema()` across pandas and Narwhals/Arrow frames.
2. `dataframe_conversions_100k`: Benchmarking `as_pandas`, `_to_pandas`, `to_backend`, and `widen_nullable` on 100k x 16 Arrow, Polars, and DuckDB frames (with and without nullable integer/boolean columns and categoricals).
3. `flowdash_app_startup_and_data_page`: Building a Lumen FlowDash application (registering sources, metrics, component factories, and rendering the Data catalog section and table drawer).
4. `lumen_flowdash_hydrate_dashboard`: Hydrating a 13-node Lumen FlowDash dashboard (Source, Table, 2 Filter, 2 SQL, Metric, 2 Vega-Lite, Table view and 3 KPI nodes, plus two global filters), building the Bokeh `Document` root, serializing `doc.to_json()`, and recording loaded Panel extensions and JS/CSS bundles.
5. `lumen_filter_and_sql_propagate`: Propagating categorical and range filter updates through `DuckDBSource`, SQL, and Metric nodes into downstream views attached to a live Bokeh `Document`.
6. `agent_sql_and_tool_ops`: Running non-LLM agent tool operations (`sqlglot` SQL catalog/syntax checks, `run_sql`, catalog summaries, programmatic `add_sql` / `add_chart` / `add_kpi`, and `preview_dashboard`).

## Usage

```bash
# Fast smoke run (5k rows, 2 repeats)
pixi run -e test-314 python benchmarks/run_benchmarks.py --quick

# Full 100k-row baseline with JSON output
pixi run -e test-314 python benchmarks/run_benchmarks.py --repeats 5 --output lumen-baseline.json

# Profile specific benchmarks with cProfile hotspots
pixi run -e test-314 python benchmarks/run_benchmarks.py --filter hydrate --profile

# Compare two JSON runs (latency, peak RSS and Python heap peak)
pixi run -e test-314 python benchmarks/run_benchmarks.py --compare baseline.json candidate.json
```

## Metrics Recorded

- `median_ms`, `p95_ms`, `min_ms`, `iqr_ms`: Wall-clock latency across timed repeats, after one warm-up iteration.
- `peak_rss_mb`: OS peak RSS (`ru_maxrss`, or `peak_wset` on Windows) of a fresh process that imports and runs the scenario once.
- `cold_rss_delta_mb`: RSS after that first run (after `gc.collect()`) minus RSS at process start, so it includes the scenario's imports and setup. This is what the first page or dashboard costs a new server process.
- `rss_delta_mb`: RSS retained by one more warm run of the scenario in the same process, after `gc.collect()`.
- `py_peak_mb`, `py_retained_kb`: Python heap peak and retained KiB after `gc.collect()`, via `tracemalloc`, in a separate run so its overhead does not affect the RSS numbers.
- Document metadata: `bokeh_model_count`, `doc_json_bytes`, `loaded_extensions`, `js_bundle_count`, and `css_bundle_count`.

By default each scenario's memory is measured in its own subprocess. With `--no-isolate-rss` everything runs in one process, where the peak and cold numbers would include every scenario that ran before, so `peak_rss_mb` and `cold_rss_delta_mb` are reported as `null` (`n/a` in the table) and only the warm `rss_delta_mb` is measured.
