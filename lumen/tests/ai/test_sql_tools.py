"""Tests for the SQLAgent tool surface, submission flow and retry context."""

import asyncio
import json
import re

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

try:
    from lumen.ai.actor import NullStep
    from lumen.ai.agents.sql import (
        PROMPT_OTHER_TABLES, RequestBudget, SQLAgent, _coerce_filter_value,
        build_distinct_values_sql, catalog_exceeds_prompt,
        execute_distinct_values, execute_exploration_sql, has_geometry,
        is_gridded, make_browse_data_catalog_tool,
        make_load_table_schemas_tool, make_run_exploration_sql_tool,
        make_sql_model, numeric_cast_edit, referenced_columns,
        sql_is_scalar_aggregate, summarize_tool_calls,
    )
    from lumen.ai.config import (
        UNRECOVERABLE_ERRORS, DeterministicError, DeterministicQueryError,
        MissingContextError, QueryError, RequestBudgetExceededError,
    )
    from lumen.ai.llm import OpenAI
    from lumen.ai.schemas import (
        Column, Metaset, TableCatalogEntry, get_metaset, resolve_table_slug,
    )
    from lumen.ai.tool_trace import ModelCall, ToolCall
except ModuleNotFoundError:
    pytest.skip("lumen.ai could not be imported, skipping tests.", allow_module_level=True)

import numpy as np
import sqlglot

from lumen.config import SOURCE_TABLE_SEPARATOR as SEP
from lumen.sources.base import QueryTimeoutError
from lumen.sources.data import read
from lumen.sources.duckdb import DuckDBSource

SLUGS = [f"DuckDBSource00001{SEP}orders", f"DuckDBSource00001{SEP}Customers", f"other{SEP}data.csv"]


@pytest.mark.parametrize("reference, expected", [
    (f"DuckDBSource00001{SEP}orders", SLUGS[0]),
    ("orders", SLUGS[0]),
    ("ORDERS", SLUGS[0]),
    ("customers", SLUGS[1]),
    ("duckdbsource00001/customers", SLUGS[1]),
    ("DuckDBSource00001.orders", SLUGS[0]),
    ("source/orders", SLUGS[0]),
    ("db.main.orders", SLUGS[0]),
    ('"orders"', SLUGS[0]),
    ("data.csv", SLUGS[2]),
    ("other/data.csv", SLUGS[2]),
])
def test_resolve_table_slug(reference, expected):
    assert resolve_table_slug(reference, SLUGS) == expected


def test_resolve_table_slug_lists_closest_matches():
    with pytest.raises(ValueError, match=re.escape("Unknown table 'order'. Closest matches: orders")) as error:
        resolve_table_slug("order", SLUGS)
    assert "Available tables: Customers, data.csv, orders" in str(error.value)


def test_resolve_table_slug_rejects_ambiguous_names():
    slugs = [f"a{SEP}orders", f"b{SEP}orders"]
    with pytest.raises(ValueError, match="Ambiguous table 'source/orders'"):
        resolve_table_slug("source/orders", slugs)
    assert resolve_table_slug("b/orders", slugs) == slugs[1]


@pytest.fixture
def values_source():
    return DuckDBSource(tables={
        "people": """
            SELECT * FROM (VALUES (1, 'Female', 10), (2, 'female ', 20), (3, 'Male', 30),
                                  (4, 'Female', 40), (5, NULL, 50)) AS t(id, "Gender", score)
        """,
    })


@pytest.fixture
def values_sources(values_source):
    return {(values_source.name, "people"): values_source}


async def test_distinct_values_counts_and_formats_values(values_source, values_sources):
    metaset = await get_metaset([values_source], ["people"])
    result = await execute_distinct_values("people", "gender", sources=values_sources, metaset=metaset)
    assert result.splitlines() == [
        "Values of 'Gender' in 'people', most frequent first (value: rows):",
        "- 'Female': 2",
        "- 'Male': 1",
        "- 'female ': 1",
        "- NULL: 1",
    ]


async def test_distinct_values_filters_case_insensitively_and_reports_truncation(values_sources):
    result = await execute_distinct_values("PEOPLE", "Gender", like="fem", sources=values_sources, limit=1)
    assert "- 'Female': 2" in result
    assert "'female '" not in result
    assert "More than 1 values match" in result


async def test_distinct_values_unknown_column_lists_closest(values_source, values_sources):
    metaset = await get_metaset([values_source], ["people"])
    result = await execute_distinct_values("people", "gendr", sources=values_sources, metaset=metaset)
    assert result.startswith("Unknown column 'gendr'. Closest matches: Gender.")


def test_distinct_values_sql_transpiles_ilike():
    sql = build_distinct_values_sql('SELECT * FROM "t"', "name", "sqlite", like="ab")
    assert "ILIKE" not in sql.upper()
    assert "LIKE" in sql.upper()
    sqlglot.parse_one(sql, read="sqlite")


async def test_exploration_sql_needs_no_source_with_one_source(values_sources):
    tool = make_run_exploration_sql_tool(values_sources)
    assert set(tool._model.model_fields) == {"sql_query"}
    result = await tool.function(sql_query="SELECT COUNT(*) AS n FROM people")
    assert "1 rows x 1 columns" in result


async def test_exploration_sql_resolves_source_references(values_source, values_sources):
    other = DuckDBSource(tables={"other": "SELECT 1 AS x"})
    sources = {**values_sources, (other.name, "other"): other}
    tool = make_run_exploration_sql_tool(sources)
    assert tool._model.model_fields["source"].default is None
    for reference in (values_source.name.lower(), "people", "source/people"):
        result = await execute_exploration_sql(reference, "SELECT COUNT(*) AS n FROM people", sources=sources)
        assert "1 rows x 1 columns" in result
    result = await execute_exploration_sql(None, "SELECT 1", sources=sources)
    assert "pass `source`" in result


async def test_load_table_schemas_filters_columns():
    slug = f"src{SEP}orders"
    metaset = Metaset(
        query=None,
        catalog={slug: TableCatalogEntry(slug, 1, [Column("order_id", description="Primary key"), Column("status")])},
        schemas={slug: {"__len__": 3, "order_id": {"type": "integer"}, "status": {"type": "enum", "enum": ["paid"]}}},
    )

    result = await make_load_table_schemas_tool(metaset).function(["Orders"], columns=["ORDER_ID", "missing"])

    assert "order_id INTEGER -- Primary key" in result
    assert "status" not in result
    assert result.endswith("Columns not found in the requested tables: missing.")


def _catalog(n):
    slugs = [f"src{SEP}table_{i:03d}" for i in range(n)]
    return Metaset(
        query=None,
        catalog={slug: TableCatalogEntry(slug, 1 - i / 1000, []) for i, slug in enumerate(slugs)},
    )


def test_browse_catalog_is_only_offered_for_large_catalogs():
    shown = SQLAgent.schema_tables_shown
    assert not catalog_exceeds_prompt(_catalog(shown + PROMPT_OTHER_TABLES), shown)
    assert catalog_exceeds_prompt(_catalog(shown + PROMPT_OTHER_TABLES + 1), shown)
    agent = SQLAgent()
    names = [tool.name for tool in agent._sql_tools({("src", "table_000"): None}, _catalog(3))]
    assert names == ["load_table_schemas", "distinct_values", "run_exploration_sql"]


def test_browse_catalog_pages_by_relevance():
    tool = make_browse_data_catalog_tool(_catalog(50))
    page = tool.function(offset=40, limit=5)
    assert page.startswith("Tables 41-45 of 50")
    assert "table_040" in page and "table_044" in page
    assert "table_039" not in page and "table_045" not in page
    assert "past the end" in tool.function(offset=60)


def test_other_tables_continue_after_the_primary_page():
    listing = _catalog(10).table_list(n=2, offset=4, n_others=2)
    assert "table_004" in listing and "table_005" in listing
    others = listing.split("Others available:")[1]
    assert "table_006" in others and "table_007" in others
    assert "table_000" not in others


@pytest.mark.parametrize("schema, value", [
    ({"type": "integer"}, "many"),
    ({"type": "number"}, [1, "x"]),
    ({"type": "number"}, [5, 1]),
    ({"type": "string", "format": "datetime"}, "not a date"),
    ({"type": "boolean"}, "maybe"),
    ({"type": "string"}, []),
])
def test_filter_values_are_validated(schema, value):
    with pytest.raises(ValueError):
        _coerce_filter_value(schema, value)


def test_filter_values_are_coerced():
    assert _coerce_filter_value({"type": "integer"}, "3") == 3
    assert _coerce_filter_value({"type": "number"}, ["1.5", 2]) == (1.5, 2)
    assert _coerce_filter_value({"type": "boolean"}, "True") is True


@pytest.mark.parametrize("sql, expected", [
    ("SELECT COUNT(*) FROM t", True),
    ("WITH x AS (SELECT * FROM t) SELECT MAX(a) - MIN(a) AS spread FROM x", True),
    ("SELECT a, COUNT(*) FROM t GROUP BY a", False),
    ("SELECT a, SUM(b) OVER () FROM t", False),
    ("SELECT a FROM t", False),
    ("SELECT COUNT(*) FROM a UNION SELECT COUNT(*) FROM b", False),
    ("SELECT (SELECT MAX(b.v) FROM b WHERE b.id = a.id) FROM a", False),
    ("SELECT UNNEST(LIST(x)) FROM t", False),
    ("SELECT 'Total' AS label, SUM(x) FROM t", True),
    ("SELECT COUNT(*) AS n, CURRENT_DATE AS as_of FROM t", True),
    ("SELECT 'Total' AS label, x FROM t", False),
    ("SELECT 'Total' AS label FROM t", False),
    ("SELECT 'Total' AS label, UNNEST(LIST(x)) FROM t", False),
    ("SELECT 'Total' AS label, SUM(x) OVER () FROM t", False),
])
def test_sql_is_scalar_aggregate(sql, expected):
    assert sql_is_scalar_aggregate(sql, "duckdb") is expected


@pytest.mark.parametrize("sql, dialect, expected", [
    # Postgres returns a row per value; DuckDB returns one list in one row
    ("SELECT COUNT(*), generate_series(1, 3) FROM t", "postgres", False),
    ("SELECT COUNT(*), generate_series(1, 3) FROM t", "duckdb", True),
    ("SELECT COUNT(*), regexp_split_to_table('a,b', ',') FROM t", "postgres", False),
])
def test_sql_is_scalar_aggregate_with_series_functions(sql, dialect, expected):
    assert sql_is_scalar_aggregate(sql, dialect) is expected


def test_referenced_columns():
    assert referenced_columns('SELECT "Name", SUM(t.value) FROM t WHERE Region = 1 GROUP BY 1', "duckdb") == {
        "name", "value", "region",
    }
    assert referenced_columns("SELECT COUNT(*) FROM t", "duckdb") == set()
    assert referenced_columns("SELECT * FROM t", "duckdb") is None
    assert referenced_columns("SELECT t.* FROM t", "duckdb") is None


async def test_profile_source_rows_only_lints_referenced_columns():
    source = DuckDBSource(tables={
        "t": "SELECT * FROM (VALUES ('a', 1, -9999), ('b', 2, -9999), ('c', 3, 5)) AS t(name, value, unused)"
    })
    agent = SimpleNamespace(query_timeout=None)
    profile = SQLAgent._profile_source_rows
    assert await profile(agent, source, ["t"], "SELECT name, SUM(value) FROM t GROUP BY name") == []
    findings = await profile(agent, source, ["t"], "SELECT name, SUM(unused) FROM t GROUP BY name")
    assert any("-9999" in finding for finding in findings)


async def test_profile_source_rows_judges_duplicates_on_whole_rows():
    source = DuckDBSource(tables={
        "t": "SELECT * FROM (VALUES (1, 'a', 10), (2, 'a', 10), (3, 'b', 20)) AS t(id, species, mass)"
    })
    agent = SimpleNamespace(query_timeout=None)
    sql = "SELECT species, AVG(mass) FROM t GROUP BY species"
    assert await SQLAgent._profile_source_rows(agent, source, ["t"], sql) == []


def test_numeric_cast_edit_is_dialect_aware():
    assert "TRY_CAST" in numeric_cast_edit("duckdb")
    assert "TRY_CAST" not in numeric_cast_edit("sqlite")
    assert "SAFE_CAST" in numeric_cast_edit("bigquery")


def test_summarize_tool_calls():
    events = [
        ModelCall("m", [], None, 0.1),
        ToolCall("distinct_values", {"table": "t", "column": "c"}, "Values of 'c':\n- 'A': 3"),
    ]
    assert summarize_tool_calls(events) == "- distinct_values(table='t', column='c') -> Values of 'c': - 'A': 3"
    assert summarize_tool_calls([ModelCall("m", [], None, 0.1)]) is None


def test_request_budget():
    events = [ModelCall("m", [], None, 0.1)] * 3
    attempts = [{"error": "ValueError: boom"}]
    RequestBudget(events, 4, attempts).check()
    with pytest.raises(RequestBudgetExceededError, match=re.escape("used 3 LLM calls, the limit is 3. Last error: ValueError: boom")):
        RequestBudget(events, 3, attempts).check()


@pytest.fixture
def test_messages():
    return [{"role": "user", "content": "Show the scores"}]


@pytest.fixture
def sql_context(values_source):
    async def make():
        return {
            "source": values_source,
            "sources": [values_source],
            "metaset": await get_metaset([values_source], ["people"]),
        }
    return make


def _submit(query, call_id="call_1"):
    arguments = json.dumps({"query": query, "table_slug": "people_rows", "tables": ["people"]})
    call = {"id": call_id, "type": "function", "function": {"name": "submit_sql", "arguments": arguments}}
    message = SimpleNamespace(content=None, tool_calls=[call])
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


async def test_sql_agent_fixes_a_failed_submission_inside_the_loop(sql_context, test_messages, monkeypatch):
    llm = OpenAI(model_kwargs={"default": {"model": "gpt-test"}})
    requests = []
    responses = [_submit('SELECT "nope" FROM people'), _submit('SELECT "id", "score" FROM people')]

    async def run_client(model_spec, messages, **kwargs):
        requests.append(messages)
        return responses.pop(0)

    monkeypatch.setattr(llm, "run_client", run_client)
    agent = SQLAgent(llm=llm, clean_data=False)

    with patch.object(SQLAgent, "_validate_sql", new=AsyncMock()) as validate_sql:
        out, _ = await agent.respond(test_messages, await sql_context())

    validate_sql.assert_not_awaited()
    assert len(requests) == 2
    rejection = requests[1][-1]
    assert rejection["role"] == "tool"
    assert "submit_sql rejected" in rejection["content"] and "nope" in rejection["content"]
    assert '"score"' in out[0].spec


async def test_sql_agent_asks_once_before_accepting_an_empty_result(sql_context, test_messages, monkeypatch):
    llm = OpenAI(model_kwargs={"default": {"model": "gpt-test"}})
    empty = "SELECT \"id\" FROM people WHERE \"Gender\" = 'Other'"
    responses = [_submit(empty), _submit(empty)]
    requests = []

    async def run_client(model_spec, messages, **kwargs):
        requests.append(messages)
        return responses.pop(0)

    monkeypatch.setattr(llm, "run_client", run_client)
    out, context = await SQLAgent(llm=llm, clean_data=False).respond(test_messages, await sql_context())

    assert "returned no rows" in requests[1][-1]["content"]
    assert len(context["pipeline"].data) == 0
    assert "Other" in out[0].spec


async def test_sql_agent_retry_receives_the_previous_attempt(sql_context, test_messages, llm):
    agent = SQLAgent(llm=llm)
    seen = []

    async def attempt_query(self, *args, previous_attempt=None, **kwargs):
        seen.append(previous_attempt)
        attempt = args[5]
        attempt["sql"] = "SELECT broken"
        attempt["tools"] = "- distinct_values(...) -> ..."
        if len(seen) == 1:
            raise ValueError("boom")
        return SimpleNamespace(render_context=AsyncMock(return_value={}))

    with patch.object(SQLAgent, "_attempt_query", new=attempt_query), patch("lumen.ai.utils.asyncio.sleep", new=AsyncMock()):
        await agent.respond(test_messages, await sql_context())

    assert seen[0] is None
    assert seen[1] == {"sql": "SELECT broken", "tools": "- distinct_values(...) -> ...", "error": "ValueError: boom"}


async def _respond_after_failing_with(error, sql_context, test_messages, llm):
    async def attempt_query(self, *args, **kwargs):
        args[5]["sql"] = "SELECT nope FROM tiny"
        raise error

    with patch.object(SQLAgent, "_attempt_query", new=attempt_query), patch("lumen.ai.utils.asyncio.sleep", new=AsyncMock()):
        await SQLAgent(llm=llm).respond(test_messages, await sql_context())


async def test_sql_agent_failure_keeps_the_failed_query(sql_context, test_messages, llm):
    with pytest.raises(QueryError, match="Binder Error") as info:
        await _respond_after_failing_with(ValueError("Binder Error: nope"), sql_context, test_messages, llm)
    assert info.value.sql == "SELECT nope FROM tiny"
    assert not isinstance(info.value, UNRECOVERABLE_ERRORS)


async def test_sql_agent_deterministic_failure_stays_unrecoverable(sql_context, test_messages, llm):
    with pytest.raises(DeterministicQueryError) as info:
        await _respond_after_failing_with(DeterministicError("unresolvable"), sql_context, test_messages, llm)
    assert info.value.sql == "SELECT nope FROM tiny"
    assert isinstance(info.value, UNRECOVERABLE_ERRORS)


async def test_sql_agent_missing_context_is_not_wrapped(sql_context, test_messages, llm):
    with pytest.raises(MissingContextError) as info:
        await _respond_after_failing_with(MissingContextError("no pipeline"), sql_context, test_messages, llm)
    assert not isinstance(info.value, QueryError)


async def test_validate_sql_records_the_last_revised_query(tiny_source, test_messages, llm):
    agent = SQLAgent(llm=llm)
    attempt = {"sql": None}
    revise = AsyncMock(return_value="SELECT also_bad FROM tiny")
    with patch.object(SQLAgent, "revise", new=revise), pytest.raises(Exception, match="also_bad"):
        await agent._validate_sql({}, "SELECT nope FROM tiny", "slug", tiny_source, test_messages, NullStep(), attempt=attempt)
    assert "also_bad" in attempt["sql"]


async def test_sql_agent_stops_at_the_request_timeout(sql_context, test_messages, llm):
    agent = SQLAgent(llm=llm, request_timeout=0.05)

    async def attempt_query(self, *args, **kwargs):
        await asyncio.sleep(5)

    with patch.object(SQLAgent, "_attempt_query", new=attempt_query):
        with pytest.raises(RequestBudgetExceededError, match=re.escape("0.05s time limit")):
            await agent.respond(test_messages, await sql_context())


async def test_sql_prompt_renders_previous_attempt_and_tools(sql_context, test_messages, llm):
    agent = SQLAgent(llm=llm)
    context = await sql_context()
    prompt = await agent._render_prompt(
        "main", test_messages, context, dialect="duckdb", is_final_step=True,
        sql_plan_context=None, active_filters=None,
        tool_names=["load_table_schemas", "distinct_values", "run_exploration_sql"], tool_rounds=6,
        previous_attempt={"sql": "SELECT broken", "tools": "- distinct_values(...) -> 'A'"},
        errors=["ValueError: boom"],
    )
    assert "browse_data_catalog" not in prompt
    assert "**distinct_values**" in prompt
    assert "You have 6 tool rounds" in prompt
    assert "SELECT broken" in prompt
    assert "- distinct_values(...) -> 'A'" in prompt


def test_sql_model_resolves_table_references():
    single = make_sql_model([("src", "orders"), ("src", "Customers")])
    output = single(query="SELECT 1", table_slug="x", tables=["ORDERS", "source/customers"])
    assert output.tables == ["orders", "Customers"]
    with pytest.raises(ValueError):
        single(query="SELECT 1", table_slug="x", tables=["missing"])

    multi = make_sql_model([("a", "orders"), ("b", "items")])
    output = multi(query="SELECT 1", table_slug="x", tables=[{"source": "source", "table": "Items"}, "A/orders"])
    assert [(item.source, item.table) for item in output.tables] == [("b", "items"), ("a", "orders")]


async def test_sql_agent_rejects_submissions_that_read_no_table(sql_context, test_messages, monkeypatch):
    llm = OpenAI(model_kwargs={"default": {"model": "gpt-test"}})
    responses = [_submit("SELECT 3 AS n"), _submit('SELECT COUNT(*) AS n FROM people')]
    requests = []

    async def run_client(model_spec, messages, **kwargs):
        requests.append(messages)
        return responses.pop(0)

    monkeypatch.setattr(llm, "run_client", run_client)
    out, _ = await SQLAgent(llm=llm, clean_data=False).respond(test_messages, await sql_context())

    assert "The query reads no table" in requests[1][-1]["content"]
    assert "FROM people" in out[0].spec


async def test_submit_sql_ends_request_on_second_timeout():
    source = DuckDBSource(tables={"t": "SELECT 1 AS n"})
    agent = SQLAgent(llm=OpenAI(model_kwargs={"default": {"model": "gpt-test"}}))
    submit = agent._submit_sql_tool({(source.name, "t"): source}, {})
    output = make_sql_model([(source.name, "t")])(query="SELECT n FROM t", table_slug="x", tables=["t"])

    timeout = AsyncMock(side_effect=QueryTimeoutError("The query did not finish within 60 seconds."))
    with patch.object(DuckDBSource, "execute_with_timeout", timeout):
        with pytest.raises(ValueError, match="did not finish"):
            await submit.validate(output)
        with pytest.raises(DeterministicError, match="timed out as well"):
            await submit.validate(output)


def _metaset_with(data_type, stats_type=None):
    from lumen.ai.table_stats import ColumnStats, TableStats
    entry = TableCatalogEntry(table_slug=f"src{SEP}t", similarity=1.0, columns=[Column(name="g", metadata={"data_type": data_type})])
    stats = {f"src{SEP}t": TableStats(table="t", columns=[ColumnStats(name="g", type=stats_type)])} if stats_type else {}
    return Metaset(query=None, catalog={f"src{SEP}t": entry}, stats=stats)


@pytest.mark.parametrize("data_type, stats_type, expected", [
    ("geometry", None, True),
    ("object", "GEOMETRY('EPSG:4326')", True),
    ("int64", "BIGINT", False),
])
def test_has_geometry_reads_the_column_types(data_type, stats_type, expected):
    assert has_geometry(_metaset_with(data_type, stats_type)) is expected
    assert has_geometry(None) is False


def test_is_gridded_for_xarray_and_grids_joined_into_duckdb():
    xr = pytest.importorskip("xarray")
    pytest.importorskip("xarray_sql")
    import numpy as np

    from lumen.sources.data import read
    grid = xr.Dataset({"t": (("x",), np.arange(3.0))}, coords={"x": [0, 1, 2]})
    alone = read(grid)
    assert is_gridded({(alone.name, "t"): alone})
    joined = read({"grid": grid, "plain": __import__("pandas").DataFrame({"a": [1]})})
    assert is_gridded({(joined.name, "grid"): joined})
    assert not is_gridded({(joined.name, "plain"): joined})


async def _main_prompt(sql_context, test_messages, llm, tool_names=(), **flags):
    agent = SQLAgent(llm=llm)
    return await agent._render_prompt(
        "main", test_messages, await sql_context(), dialect="duckdb", is_final_step=True,
        sql_plan_context=None, active_filters=None, tool_names=list(tool_names), tool_rounds=6, **flags,
    )


async def test_sql_prompt_names_the_gridded_tools_only_when_offered(sql_context, test_messages, llm):
    # A grid joined into DuckDB is gridded, but the tools only work on an xarray source
    joined = await _main_prompt(sql_context, test_messages, llm, gridded=True)
    assert "## Gridded SQL" in joined and "time_slice" not in joined
    offered = await _main_prompt(sql_context, test_messages, llm, gridded=True, tool_names=["time_slice"])
    assert "`time_slice`" in offered


async def test_sql_agent_prompt_names_the_gridded_tools_it_offers(values_source, test_messages, llm):
    xr = pytest.importorskip("xarray")
    pytest.importorskip("xarray_sql")
    grid = read(xr.Dataset({"t": (("x",), np.arange(3.0))}, coords={"x": [0, 1, 2]}))
    systems = {}
    for name, source, table in [("grid", grid, "t"), ("plain", values_source, "people")]:
        invoke = AsyncMock(return_value=None)
        context = {"source": source, "sources": [source], "metaset": None}
        with patch.object(llm, "invoke", invoke), pytest.raises(ValueError, match="No output"):
            await SQLAgent(llm=llm)._attempt_query(
                test_messages, context, {(source.name, table): source}, "Querying", "Done", {},
            )
        systems[name] = invoke.call_args.kwargs["system"]
    assert "`time_slice`" in systems["grid"] and "`area_weighted_mean`" in systems["grid"]
    assert "time_slice" not in systems["plain"]


@pytest.mark.parametrize("flags, spatial, gridded", [
    ({}, False, False),
    ({"has_geometry": True}, True, False),
    ({"gridded": True}, False, True),
])
async def test_sql_prompt_adds_spatial_and_gridded_guidance_only_when_flagged(sql_context, test_messages, llm, flags, spatial, gridded):
    prompt = await _main_prompt(sql_context, test_messages, llm, **flags)
    assert ("## Spatial SQL" in prompt, "ST_FlipCoordinates" in prompt) == (spatial, spatial)
    assert ("## Gridded SQL" in prompt, "COS(RADIANS(lat))" in prompt) == (gridded, gridded)


async def test_sql_prompt_is_unchanged_for_plain_tables(sql_context, test_messages, llm):
    plain = await _main_prompt(sql_context, test_messages, llm)
    off = await _main_prompt(sql_context, test_messages, llm, has_geometry=False, gridded=False)
    assert plain == off


async def test_submit_sql_reviews_a_degree_buffer_once():
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Point

    from lumen.sources.data import read
    source = read({"places": gpd.GeoDataFrame({"n": ["a"]}, geometry=[Point(13.4, 52.5)], crs="EPSG:4326")})
    agent = SQLAgent(llm=OpenAI(model_kwargs={"default": {"model": "gpt-test"}}))
    checked = {}
    submit = agent._submit_sql_tool({(source.name, "places"): source}, checked)
    query = "SELECT ST_Buffer(geometry, 500) AS area FROM places"
    output = make_sql_model([(source.name, "places")])(query=query, table_slug="x", tables=["places"])

    with pytest.raises(ValueError, match=r"(?s)Check this query before it runs: ST_Buffer\(geometry, \.\.\., 500\) works in degrees.*submit it again unchanged"):
        await submit.validate(output)
    # Resubmitted unchanged, it runs: the model may mean degrees
    await submit.validate(output)
    assert checked["sql"].startswith("SELECT")


async def test_submit_sql_reviews_a_kelvin_column_compared_with_celsius():
    xr = pytest.importorskip("xarray")
    from lumen.sources.xarray_sql import XArraySQLSource
    ds = xr.Dataset({"air": (["lat"], [280.0, 300.0], {"units": "K"})}, coords={"lat": [10.0, 20.0]})
    source = XArraySQLSource(_dataset=ds)
    agent = SQLAgent(llm=OpenAI(model_kwargs={"default": {"model": "gpt-test"}}))
    submit = agent._submit_sql_tool({(source.name, "air"): source}, {})
    output = make_sql_model([(source.name, "air")])(query="SELECT lat FROM air WHERE air > 25", table_slug="x", tables=["air"])
    with pytest.raises(ValueError, match=r"air is in k, so 25 looks like degrees Celsius \(298.15 K\)"):
        await submit.validate(output)


def test_has_geometry_counts_only_the_tables_of_the_sources():
    metaset = _metaset_with("geometry")
    here, elsewhere = DuckDBSource(uri=":memory:", name="src"), DuckDBSource(uri=":memory:", name="other")
    assert has_geometry(metaset, {("src", "t"): here}) is True
    assert has_geometry(metaset, {("other", "u"): elsewhere}) is False


async def test_sql_prompt_asks_for_the_geocode_tool_only_when_on(sql_context, test_messages, llm):
    assert "## Place names" not in await _main_prompt(sql_context, test_messages, llm)
    assert "## Place names" in await _main_prompt(sql_context, test_messages, llm, geocode=True)


async def test_sql_prompt_gives_places_looked_up_up_front(sql_context, test_messages, llm):
    prompt = await _main_prompt(sql_context, test_messages, llm, geocoded_places="Delhi, India: lon 77.209000, lat 28.613900")
    assert "looked up for you" in prompt and "lon 77.209000" in prompt and "geocode** tool" not in prompt


@pytest.mark.parametrize("supports_tools", [True, False])
async def test_an_llm_without_tools_gets_the_places_looked_up_first(sql_context, test_messages, monkeypatch, supports_tools):
    from lumen.ai.sharing import sharing
    llm = OpenAI(model_kwargs={"default": {"model": "gpt-test"}})
    llm._supports_tools = supports_tools
    requests, looked_up = [], []

    async def run_client(model_spec, messages, **kwargs):
        requests.append(messages)
        return _submit('SELECT "id", "score" FROM people')

    async def geocode_places(llm, messages):
        looked_up.append(messages)
        return "Delhi, India: lon 77.209000, lat 28.613900"

    monkeypatch.setattr(llm, "run_client", run_client)
    monkeypatch.setattr("lumen.ai.agents.sql.geocode_places", geocode_places)
    monkeypatch.setattr(sharing, "geocode", True)
    await SQLAgent(llm=llm, clean_data=False).respond(test_messages, await sql_context())
    prompt = str(requests[0])
    assert bool(looked_up) is not supports_tools
    assert ("lon 77.209000" in prompt) is not supports_tools
    assert ("geocode** tool" in prompt) is supports_tools
