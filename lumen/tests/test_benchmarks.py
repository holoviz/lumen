"""Smoke tests for the in-repo Lumen FlowDash performance and memory benchmark suite."""
from __future__ import annotations

import importlib.util
import json
import sys

from pathlib import Path

_BENCH_PATH = Path(__file__).resolve().parents[2] / "benchmarks" / "run_benchmarks.py"


def _load_bench_module():
    spec = importlib.util.spec_from_file_location("lumen_run_benchmarks", _BENCH_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["lumen_run_benchmarks"] = module
    spec.loader.exec_module(module)
    return module


def test_lumen_benchmark_suite_quick_and_compare(tmp_path, capsys):
    bench = _load_bench_module()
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
    assert "duckdb_source_init_and_schema" in payload["benchmarks"]
    entry = payload["benchmarks"]["duckdb_source_init_and_schema"]
    assert entry["median_ms"] > 0
    assert entry["peak_rss_mb"] > 0
    assert "py_peak_mb" in entry

    cand_json.write_text(json.dumps(payload), encoding="utf-8")
    capsys.readouterr()
    bench.compare_reports(base_json, cand_json)
    out = capsys.readouterr().out
    assert "duckdb_source_init_and_schema" in out
    assert "1.00x" in out
