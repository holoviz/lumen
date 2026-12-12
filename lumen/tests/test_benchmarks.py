"""Smoke tests for the in-repo Lumen FlowDash performance and memory benchmark suite."""
from __future__ import annotations

import importlib.util
import json
import sys

from pathlib import Path

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("polars")
pytest.importorskip("psutil")
pytest.importorskip("panel_flowdash")

_BENCH_PATH = Path(__file__).resolve().parents[2] / "benchmarks" / "run_benchmarks.py"


def _load_bench_module():
    spec = importlib.util.spec_from_file_location("lumen_run_benchmarks", _BENCH_PATH)
    assert spec is not None and spec.loader is not None
    return spec, importlib.util.module_from_spec(spec)


@pytest.fixture
def bench(monkeypatch):
    spec, module = _load_bench_module()
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def dataset(bench, tmp_path):
    return bench.BenchDataset.create(tmp_path, rows=500, dim_rows=50)


def _scenario_names():
    spec, module = _load_bench_module()
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        return [scenario.name for scenario in module.BENCHMARKS]
    finally:
        del sys.modules[spec.name]


@pytest.mark.parametrize("name", _scenario_names())
def test_benchmark_scenario_runs(bench, dataset, name):
    spec = bench.BENCHMARKS_BY_NAME[name]
    state = spec.make_state(dataset) if spec.make_state else None
    try:
        result = bench._run_spec(spec, dataset, state)
    finally:
        if state is not None and spec.cleanup_state is not None:
            spec.cleanup_state(state)
    assert isinstance(result, dict)


def test_dataset_is_cached_per_size(bench, tmp_path):
    small = bench.BenchDataset.create(tmp_path, rows=100, dim_rows=10)
    large = bench.BenchDataset.create(tmp_path, rows=200, dim_rows=10)
    assert small.orders_parquet != large.orders_parquet
    assert bench.BenchDataset.create(tmp_path, rows=100, dim_rows=10).directory == small.directory


def test_isolated_memory_worker_reports_cold_and_warm_rss(bench, dataset):
    spec = bench.BENCHMARKS_BY_NAME["duckdb_source_init_and_schema"]
    mem = bench._measure_memory_in_subprocess(spec, dataset)
    assert mem["peak_rss_mb"] > 0
    assert mem["peak_rss_mb"] >= mem["rss_start_mb"]
    assert mem["cold_rss_delta_mb"] is not None
    assert mem["rss_delta_mb"] is not None
    assert mem["py_peak_mb"] > 0


def test_benchmark_cli_quick_and_compare(bench, tmp_path, capsys):
    base_json = tmp_path / "base.json"
    cand_json = tmp_path / "cand.json"

    rc = bench.main([
        "--quick",
        "--repeats",
        "1",
        "--no-isolate-rss",
        "--filter",
        "duckdb_source_init_and_schema",
        "--output",
        str(base_json),
    ])
    assert rc == 0
    payload = json.loads(base_json.read_text(encoding="utf-8"))
    entry = payload["benchmarks"]["duckdb_source_init_and_schema"]
    assert entry["median_ms"] > 0
    assert entry["peak_rss_mb"] is None
    assert entry["rss_delta_mb"] is not None
    assert entry["py_peak_mb"] > 0
    assert "n/a" in capsys.readouterr().out

    cand_json.write_text(json.dumps(payload), encoding="utf-8")
    bench.compare_reports(base_json, cand_json)
    out = capsys.readouterr().out
    assert "duckdb_source_init_and_schema" in out
    assert "1.00x" in out
