"""Caches and short-circuits in the agent loop keep their results."""
from __future__ import annotations

import pandas as pd
import pydantic_ai._function_schema as fn_schema

from lumen.agent import facts
from lumen.agent.assistant import (
    PLACING_TOOLS, create_agent, create_document_agent,
    create_document_sql_agent,
)
from lumen.agent.authoring import authoring_toolset
from lumen.agent.controls import controls_toolset, kpi_toolset
from lumen.agent.data import (
    _stats_of, data_toolset, invalidate_metaset, name_problems,
    run_stats_scope,
)
from lumen.data.quality import lint_data
from lumen.data.sql_review import areview_source_sql, review_source_sql
from lumen.data.stats import get_stats_store
from lumen.sources.duckdb import DuckDBSource


def test_toolset_factories_reuse_cached_tool_schemas(monkeypatch):
    # Warm every cached toolset first.
    first_data = data_toolset()
    first_data_check = data_toolset(check=True)
    first_auth = authoring_toolset()
    first_kpi = kpi_toolset()
    first_ctrl = controls_toolset()
    create_document_agent("test")
    create_document_sql_agent("test")

    calls = 0
    original = fn_schema.function_schema

    def fail_on_rebuild(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(fn_schema, "function_schema", fail_on_rebuild)

    # All Lumen toolsets and create_document_agent rebuild zero tool schemas.
    # (create_document_sql_agent also calls panel_flowdash.agent.dashboard_toolset for set_config.)
    second_data = data_toolset()
    second_data_check = data_toolset(check=True)
    second_auth = authoring_toolset()
    second_kpi = kpi_toolset()
    second_ctrl = controls_toolset()
    create_document_agent("test")
    assert calls == 0

    # And create_document_sql_agent reuses Lumen's cached document + authoring tools.
    doc_sql_agent = create_document_sql_agent("test")
    assert calls <= 1  # at most FlowDash's single set_config dashboard tool
    assert doc_sql_agent is not None

    # Each call still returns an isolated FunctionToolset instance with identical tool schemas.
    for a, b in [
        (first_data, second_data),
        (first_data_check, second_data_check),
        (first_auth, second_auth),
        (first_kpi, second_kpi),
        (first_ctrl, second_ctrl),
    ]:
        assert a is not b
        assert list(a.tools) == list(b.tools)
        for name in a.tools:
            assert a.tools[name].tool_def == b.tools[name].tool_def
            assert a.tools[name].sequential == b.tools[name].sequential
            assert a.tools[name].max_retries == b.tools[name].max_retries

    second_data.tools.pop("list_tables")
    assert "list_tables" in data_toolset().tools

    # FunctionToolset.add_tool sets attributes on the Tool it is given, so no two toolsets share one.
    assert first_auth.tools["add_sql"] is not second_auth.tools["add_sql"]
    second_auth.tools["add_sql"].max_retries = 99
    assert authoring_toolset().tools["add_sql"].max_retries == 3


def test_placing_tools_matches_toolset_union():
    expected = frozenset({
        *authoring_toolset().tools, *kpi_toolset().tools, *controls_toolset().tools,
        "add_node", "set_config",
    })
    assert PLACING_TOOLS == expected


async def test_query_notes_short_circuits_without_stats_or_listing(monkeypatch):
    df = pd.DataFrame({"state": ["CA", "TX"], "mw": [10.0, 20.0]})
    src = DuckDBSource.from_df({"plants": df})

    def fail_tables(*args, **kwargs):
        raise AssertionError("get_tables should not be called when query has no dates, text filters, or empty result")

    def fail_stats(table):
        raise AssertionError(f"stats_of({table!r}) should not be called")

    monkeypatch.setattr(src, "get_tables", fail_tables)
    notes = await facts.query_notes(src, "SELECT state, SUM(mw) AS total FROM plants GROUP BY state", df, fail_stats)
    assert notes == []


async def test_query_notes_skips_equal_abbreviations_when_no_equal_filters(monkeypatch):
    df = pd.DataFrame({
        "place": ["10 km E of Ridgecrest, CA", "Northern California", "2 km W of Bakersfield, CA"],
        "mag": [4.0, 5.0, 3.5],
    })
    src = DuckDBSource.from_df({"quakes": df})
    st = get_stats_store().compute(src, "quakes")

    calls = 0
    orig_pattern = facts._pattern_abbreviations

    def spy_pattern(found, rows):
        nonlocal calls
        calls += 1
        return orig_pattern(found, rows)

    monkeypatch.setattr(facts, "_pattern_abbreviations", spy_pattern)
    res_df = pd.DataFrame({"n": [1]})
    notes = await facts.query_notes(
        src, "SELECT COUNT(*) AS n FROM quakes WHERE place LIKE '%California%'", res_df,
        lambda t: st if t == "quakes" else None,
    )
    assert calls == 1
    assert any("'CA'" in note for note in notes)


def test_run_stats_scope_deduplicates_and_invalidates(monkeypatch):
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    src = DuckDBSource.from_df({"t": df})
    store = get_stats_store()
    st = store.compute(src, "t")
    src._schema_cache.clear()

    calls = 0
    orig_get = store.get

    def spy_get(source, table):
        nonlocal calls
        calls += 1
        return orig_get(source, table)

    monkeypatch.setattr(store, "get", spy_get)
    with run_stats_scope():
        assert name_problems("SELECT a FROM t", src) is None
        assert name_problems("SELECT b FROM t", src) is None
        assert _stats_of(src)("t") is st
        assert calls == 1
        invalidate_metaset(src)
        assert _stats_of(src)("t") is st
        assert calls == 2

    # Outside the run scope, lookups re-validate directly against the store.
    assert _stats_of(src)("t") is st
    assert calls == 3


def test_run_stats_scope_does_not_keep_a_miss():
    df = pd.DataFrame({"a": [1, 2]})
    src = DuckDBSource.from_df({"t": df})
    with run_stats_scope():
        lookup = _stats_of(src)
        assert lookup("t") is None
        st = get_stats_store().compute(src, "t")
        assert lookup("t") is st


async def test_sql_review_short_circuits_equijoins(monkeypatch):
    src = DuckDBSource.from_df({
        "a": pd.DataFrame({"id": [1], "v": [2]}),
        "b": pd.DataFrame({"id": [1], "w": [3]}),
    })

    def fail_tables(*args, **kwargs):
        raise AssertionError("equijoin without spatial funcs or units should not list tables")

    monkeypatch.setattr(src, "get_tables", fail_tables)
    assert review_source_sql("SELECT * FROM a JOIN b ON a.id = b.id", src) == []
    assert await areview_source_sql("SELECT * FROM a JOIN b USING (id)", src) == []


def test_lint_data_short_frames_keep_their_findings():
    # A single row has no duplicates and too few rows for outliers.
    df_small = pd.DataFrame({"a": [1.0], "b": [2], "txt": ["x"]})
    findings = lint_data(df_small)
    assert not any("duplicate" in f.lower() for f in findings)
    assert not any("outlier" in f.lower() for f in findings)
    df_outlier = pd.DataFrame({"v": [1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 100.0]})
    assert any("outlier" in f.lower() for f in lint_data(df_outlier))

    # Whitespace findings count every padded or empty string, whatever the frame size.
    base_rows = [" ok ", "", "   ", "clean", None, 42]
    df_le = pd.DataFrame({"s": pd.Series(base_rows * 10, dtype=object)})
    df_gt = pd.DataFrame({"s": pd.Series(base_rows * 20, dtype=object)})
    assert lint_data(df_le, actionable_only=True) == [
        'Missing values in 1 column(s): "s" (16.7% null).',
        "54 of 60 rows are exact duplicates of an earlier row.",
        'Untrimmed or empty text in "s" (20 padded, 20 empty).',
    ]
    assert lint_data(df_gt, actionable_only=True) == [
        'Missing values in 1 column(s): "s" (16.7% null).',
        "114 of 120 rows are exact duplicates of an earlier row.",
        'Untrimmed or empty text in "s" (40 padded, 40 empty).',
    ]
