"""Caches and short-circuits in the agent loop keep their results."""
from __future__ import annotations

import copy

import pandas as pd
import pytest

pytest.importorskip("duckdb")

import pydantic_ai._function_schema as fn_schema

from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from lumen.agent import AgentSession, assistant, facts
from lumen.agent._tools import clone_tool
from lumen.agent.assistant import (
    PLACING_TOOLS, create_document_agent, create_document_sql_agent,
)
from lumen.agent.authoring import authoring_toolset
from lumen.agent.controls import controls_toolset, kpi_toolset
from lumen.agent.data import (
    _stats_of, data_toolset, metaset, name_problems,
)
from lumen.data.sql_review import areview_source_sql, review_source_sql
from lumen.data.stats import get_stats_store
from lumen.sources.duckdb import DuckDBSource

FACTORIES = {
    "data": data_toolset,
    "data_check": lambda: data_toolset(check=True),
    "authoring": authoring_toolset,
    "kpi": kpi_toolset,
    "controls": controls_toolset,
}


def test_toolset_factories_reuse_cached_tool_schemas(monkeypatch):
    first = {name: factory() for name, factory in FACTORIES.items()}
    create_document_agent("test")
    create_document_sql_agent("test")

    calls = 0
    original = fn_schema.function_schema

    def counting(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(fn_schema, "function_schema", counting)
    second = {name: factory() for name, factory in FACTORIES.items()}
    create_document_agent("test")
    assert calls == 0
    # FlowDash's dashboard toolset still builds its set_config tool.
    create_document_sql_agent("test")
    assert calls <= 1

    for name in FACTORIES:
        a, b = first[name], second[name]
        assert a is not b
        assert list(a.tools) == list(b.tools)
        for tool in a.tools:
            assert a.tools[tool].tool_def == b.tools[tool].tool_def
            assert a.tools[tool].sequential == b.tools[tool].sequential
            assert a.tools[tool].max_retries == b.tools[tool].max_retries


@pytest.mark.parametrize("factory", list(FACTORIES), ids=list(FACTORIES))
def test_editing_one_toolsets_schema_reaches_no_other(factory):
    make = FACTORIES[factory]
    edited, other = make(), make()
    for tool in edited.tools.values():
        schema = tool.tool_def.parameters_json_schema
        schema.setdefault("properties", {}).setdefault("probe", {})["description"] = "edited"
        for prop in schema["properties"].values():
            prop["description"] = "edited"
        if (returns := tool.tool_def.return_schema) is not None:
            returns["description"] = "edited"
        tool.max_retries = 99
    for toolset in (other, make()):
        for name, tool in toolset.tools.items():
            schema = tool.tool_def.parameters_json_schema
            assert "probe" not in schema.get("properties", {}), name
            assert all(prop.get("description") != "edited" for prop in schema.get("properties", {}).values()), name
            assert (tool.tool_def.return_schema or {}).get("description") != "edited", name
            assert tool.max_retries != 99, name


def _add_sql_tool(agent):
    return next(ts.tools["add_sql"] for ts in agent.toolsets if "add_sql" in getattr(ts, "tools", {}))


def test_editing_add_sql_description_reaches_no_document_agent():
    edited = authoring_toolset()
    edited.tools["add_sql"].tool_def.parameters_json_schema["properties"]["sql"]["description"] = "edited"
    fresh = authoring_toolset().tools["add_sql"].tool_def.parameters_json_schema["properties"]["sql"]
    assert fresh.get("description") != "edited"
    agent = create_document_sql_agent("test")
    sql = _add_sql_tool(agent).tool_def.parameters_json_schema["properties"]["sql"]
    assert sql.get("description") != "edited"
    sql["description"] = "edited by agent"
    other = _add_sql_tool(create_document_sql_agent("test")).tool_def.parameters_json_schema["properties"]["sql"]
    assert other.get("description") != "edited by agent"
    assert authoring_toolset().tools["add_sql"].tool_def.parameters_json_schema["properties"]["sql"].get(
        "description"
    ) != "edited by agent"


def test_clone_tool_handles_tools_without_annotations():
    tool = authoring_toolset().tools["add_sql"]
    legacy = copy.copy(tool)
    legacy.__dict__.pop("annotations", None)
    assert not hasattr(legacy, "annotations")
    clone = clone_tool(legacy)
    assert not hasattr(clone, "annotations")
    assert clone.name == tool.name
    assert clone.function_schema.json_schema == tool.function_schema.json_schema
    assert clone.function_schema.json_schema is not tool.function_schema.json_schema


def test_placing_tools_matches_toolset_union():
    expected = frozenset({
        *authoring_toolset().tools, *kpi_toolset().tools, *controls_toolset().tools,
        "add_node", "set_config",
    })
    assert PLACING_TOOLS == expected


def _count_listings(monkeypatch, source) -> list[None]:
    listings: list[None] = []
    get_tables = source.get_tables

    def counting(*args, **kwargs):
        listings.append(None)
        return get_tables(*args, **kwargs)

    monkeypatch.setattr(source, "get_tables", counting)
    return listings


async def test_query_notes_lists_no_tables_when_it_could_note_nothing(monkeypatch):
    df = pd.DataFrame({"state": ["CA", "TX"], "mw": [10.0, 20.0]})
    source = DuckDBSource.from_df({"plants": df})
    store = get_stats_store()
    store.compute(source, "plants")
    listings = _count_listings(monkeypatch, source)

    sql = "SELECT state, SUM(mw) AS total FROM plants GROUP BY state"
    notes = await facts.query_notes(source, sql, source.execute(sql), lambda t: store.get(source, t))
    assert notes == [] and listings == []

    # Positive control: a text filter can note something, so the tables are listed.
    sql = "SELECT SUM(mw) AS total FROM plants WHERE state = 'Texas'"
    await facts.query_notes(source, sql, source.execute(sql), lambda t: store.get(source, t))
    assert len(listings) == 1


async def test_query_notes_skips_equal_abbreviations_when_no_equal_filters(monkeypatch):
    df = pd.DataFrame({
        "place": ["10 km E of Ridgecrest, CA", "Northern California", "2 km W of Bakersfield, CA"],
        "mag": [4.0, 5.0, 3.5],
    })
    source = DuckDBSource.from_df({"quakes": df})
    stats = get_stats_store().compute(source, "quakes")

    calls = 0
    original = facts._pattern_abbreviations

    def spy(found, rows):
        nonlocal calls
        calls += 1
        return original(found, rows)

    monkeypatch.setattr(facts, "_pattern_abbreviations", spy)
    notes = await facts.query_notes(
        source, "SELECT COUNT(*) AS n FROM quakes WHERE place LIKE '%California%'", pd.DataFrame({"n": [1]}),
        lambda t: stats if t == "quakes" else None,
    )
    assert calls == 1
    assert any("'CA'" in note for note in notes)


async def test_sql_review_lists_no_tables_for_equijoins(monkeypatch):
    source = DuckDBSource.from_df({
        "a": pd.DataFrame({"id": [1], "v": [2]}),
        "b": pd.DataFrame({"id": [1], "w": [3]}),
    })
    listings = _count_listings(monkeypatch, source)
    assert review_source_sql("SELECT * FROM a JOIN b ON a.id = b.id", source) == []
    assert await areview_source_sql("SELECT * FROM a JOIN b USING (id)", source) == []
    assert listings == []

    # Positive control: a join without a predicate could pair every row with every row.
    review_source_sql("SELECT * FROM a, b", source)
    assert len(listings) == 1
    await areview_source_sql("SELECT * FROM a CROSS JOIN b", source)
    assert len(listings) == 2


@pytest.fixture
def numbers_source():
    source = DuckDBSource(uri=":memory:")
    source._connection.execute("CREATE TABLE base AS SELECT range AS i FROM range(10)")
    source.tables = {"base": "SELECT * FROM base"}
    yield source
    source.close()


async def _within_a_turn(source, check) -> None:
    """Run ``check`` inside an agent turn, where the agent's per-run state lives."""
    async def model(messages, info):
        await check()
        return ModelResponse([TextPart("Done.")])

    session = AgentSession(source, FunctionModel(model))
    try:
        await session.ask("Check.")
    finally:
        session.close()


async def test_a_rebound_table_reports_no_stale_statistics(numbers_source):
    derived = numbers_source.create_sql_expr_source({"v": "SELECT i FROM base WHERE i < ?"}, params={"v": [2]})
    seen = []

    async def check():
        await metaset(derived, ["v"])
        derived.table_params = {"v": [5]}
        seen.append((get_stats_store().get(derived, "v"), _stats_of(derived)("v")))

    await _within_a_turn(numbers_source, check)
    assert seen == [(None, None)]


async def test_a_replaced_table_is_checked_against_its_new_columns(numbers_source):
    seen = []

    async def check():
        await metaset(numbers_source, ["base"])
        assert _stats_of(numbers_source)("base") is not None
        numbers_source._connection.execute("CREATE OR REPLACE TABLE base AS SELECT 1 AS new_column")
        seen.append((
            _stats_of(numbers_source)("base") is get_stats_store().get(numbers_source, "base"),
            name_problems("SELECT new_column FROM base", numbers_source),
        ))

    await _within_a_turn(numbers_source, check)
    assert seen == [(True, None)]


async def test_invalidated_statistics_are_not_reported(numbers_source):
    seen = []

    async def check():
        await metaset(numbers_source, ["base"])
        lookup = _stats_of(numbers_source)
        assert lookup("base") is not None
        get_stats_store().invalidate(numbers_source, "base")
        seen.append(lookup("base"))

    await _within_a_turn(numbers_source, check)
    assert seen == [None]


def _orders_session(sql: str, answer: str) -> tuple[AgentSession, DuckDBSource]:
    source = DuckDBSource.from_df({"orders": pd.DataFrame({
        "city": ["New York, NY", "New York, NY", "Boston, MA"],
        "revenue": [150.0, 200.0, 95.0],
    })})
    step = {"n": 0}

    def model(messages, info):
        step["n"] += 1
        if step["n"] == 1:
            return ModelResponse([ToolCallPart("list_tables", {})])
        if step["n"] == 2:
            return ModelResponse([ToolCallPart("add_sql", {"source": "data", "name": "q", "sql": sql})])
        return ModelResponse([TextPart(answer)])

    return AgentSession(source, FunctionModel(model)), source


@pytest.mark.parametrize(("sql", "looks"), [
    ("SELECT SUM(revenue) AS total FROM orders WHERE city = 'Boston, MA'", False),
    ("SELECT SUM(revenue) AS total FROM orders WHERE city = 'NYC'", True),
], ids=["answer", "empty-answer"])
async def test_value_mismatch_retry_looks_for_mismatches_only_after_an_empty_answer(monkeypatch, sql, looks):
    lookups = []
    find = assistant.find_value_mismatches

    async def counting(*args, **kwargs):
        lookups.append(args)
        return await find(*args, **kwargs)

    monkeypatch.setattr(assistant, "find_value_mismatches", counting)
    session, source = _orders_session(sql, "Total revenue is 95.")
    try:
        await session.ask("Total revenue?")
    finally:
        session.close()
        source.close()
    assert bool(lookups) is looks
