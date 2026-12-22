"""
The agent's tools keep row values out of what the model reads when the
sharing level or personal-data masking says so, and send queries the SQL
review flags back once.
"""
import asyncio
import inspect
import logging
import time

from types import SimpleNamespace

import param
import pytest
import yaml

pytest.importorskip("duckdb")

from panel_flowdash.auth import Identity
from pydantic_ai import ModelRetry
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from lumen.agent import AgentSession, _graph, data as data_module
from lumen.agent.authoring import (
    CheckedConfig, add_chart, add_metric, add_sql,
)
from lumen.agent.data import (
    check_data, distinct_values, earlier_results, list_tables, run_sql,
)
from lumen.analysis import Analysis
from lumen.data.sharing import MASK, sharing
from lumen.flowdash import SOURCES_KEY, nodes
from lumen.flowdash.metrics import read_metrics
from lumen.flowdash.project import parse_project
from lumen.sources.duckdb import DuckDBSource
from lumen.tests.agent._access import _session as access_session

TABLES = {
    "people": (
        "SELECT * FROM (VALUES ('Zebulon Quarry', 'zebulon@quarry.example', 'Xylograph Ltd', 7331, -999), "
        "('Ottilie Vane', 'ottilie@vane.example', 'Xylograph Ltd', 8642, 12), "
        "('Barnaby Fitch', 'barnaby@fitch.example', 'Quokka Works', 9753, 14)) "
        "AS t(full_name, email, employer, salary, score)"
    ),
    "air": "SELECT * FROM (VALUES (1, 290.5), (2, 301.25)) AS t(id, air)",
    "contacts": (
        "SELECT * FROM (VALUES (85371, -999, 'Xylograph Ltd'), (85371, 523456789, 'Quokka Works')) "
        "AS t(zipcode, ssn, employer)"
    ),
    "mails": (
        "SELECT * FROM (VALUES ('zebulon@quarry.example', 1), ('ottilie@vane.example', 2)) AS t(contact, n)"
    ),
}

PROJECT = """\
metrics:
  pay:
    source: data
    table: people
    measures:
      total_salary: "SUM(salary)"
    dimensions:
      employer: employer
  staff:
    source: data
    table: people
    measures:
      headcount: "COUNT(*)"
    dimensions:
      person: full_name
  roster:
    source: data
    table: people
    measures:
      headcount: "COUNT(*)"
    dimensions:
      full_name: full_name
  pivot_pay:
    source: data
    sql: "SELECT * FROM (PIVOT people ON full_name USING sum(salary))"
  bad_cast:
    source: data
    sql: "SELECT CAST(full_name AS INTEGER) AS n FROM people"
  top_pay:
    source: data
    table: people
    measures:
      total_salary: "SUM(salary)"
    dimensions:
      employer: employer
    parameters:
      limit: {type: integer, default: 1}
"""

# Strings and numbers that only reach the model as row values
VALUES = ["Zebulon", "Ottilie", "Barnaby", "quarry.example", "Xylograph", "Quokka", "7331", "8642", "9753",
          "16395", "-999"]
PERSONAL = ["Zebulon", "Ottilie", "Barnaby", "quarry.example", "vane.example"]


class GridSource(DuckDBSource):
    """A DuckDB source that knows its columns' CF units, as a gridded source does."""

    def column_units(self, table):
        return {"air": "K"} if table == "air" else {}


@pytest.fixture(scope="module")
def read_only_source():
    source = GridSource(uri=":memory:", tables=TABLES.copy())
    yield source
    source.close()


@pytest.fixture
def session(source):
    metrics = read_metrics(parse_project(PROJECT, "flowdash.yaml"))
    session = AgentSession(source, FunctionModel(lambda m, i: ModelResponse([TextPart("")])), metrics=metrics)
    yield session
    session.close()


@pytest.fixture(params=["sample", "schema", "none"])
def share(request, monkeypatch):
    monkeypatch.setattr(sharing, "share", request.param)
    return request.param


async def set_sql(ctx, name, sql):
    async def handler(args):
        ctx.deps.ops.set_config(args["name"], args["config"])
        return "ok"

    return await CheckedConfig().wrap_tool_execute(
        ctx, call=None, tool_def=SimpleNamespace(name="set_config"),
        args={"name": name, "config": {"sql": sql}}, handler=handler,
    )


async def tool_returns(ctx):
    """What each tool path that reports a query's result returns."""
    await list_tables(ctx)
    returns = {
        "run_sql": await run_sql(ctx, "SELECT * FROM people"),
        "run_sql_aggregate": await run_sql(ctx, "SELECT employer, SUM(salary) AS pay FROM people GROUP BY employer"),
        "add_sql": await add_sql(ctx, "data", "everyone", "SELECT * FROM people"),
        "change_sql": await add_sql(ctx, "data", "everyone", "SELECT full_name, email, salary, score FROM people"),
        "follower": await add_sql(ctx, "everyone", "top_paid", "SELECT * FROM everyone ORDER BY salary DESC"),
        "set_config": await set_sql(ctx, "everyone", "SELECT full_name, email, employer, salary FROM people"),
        "add_metric": await add_metric(ctx, "pay", "pay_by_employer", ["total_salary"], ["employer"]),
        "check_data": check_data(ctx, "everyone"),
    }
    return returns


def leaked(text, values):
    return [value for value in values if value in text]


async def test_every_tool_path_shares_rows_only_at_sample(ctx, share):
    returns = await tool_returns(ctx)
    for tool, text in returns.items():
        if tool == "check_data":
            continue
        assert "3 rows" in text or "2 rows" in text, tool
        if share == "sample":
            assert leaked(text, VALUES), tool
            assert "withheld" not in text, tool
        else:
            assert leaked(text, VALUES) == [], (tool, text)
            assert f"Data sharing is set to {share!r}" in text, tool
            assert "Do not guess, invent or state values" in text, tool
    assert leaked(returns["check_data"], VALUES) == [] or share == "sample"


async def test_schema_keeps_the_column_types_and_none_keeps_only_the_row_count(ctx, share):
    await list_tables(ctx)
    text = await run_sql(ctx, "SELECT * FROM people")
    assert text.startswith("3 rows\n" if share == "none" else "3 rows x 5 columns")
    if share == "none":
        assert "salary" not in text and "Columns" not in text
    else:
        assert "salary: int" in text and "full_name: str" in text


async def test_masking_masks_the_personal_columns_on_every_tool_path(ctx, monkeypatch):
    monkeypatch.setattr(sharing, "mask_pii", True)
    for tool, text in (await tool_returns(ctx)).items():
        assert leaked(text, PERSONAL) == [], (tool, text)
        if tool not in ("add_metric", "check_data", "run_sql_aggregate"):
            assert MASK in text and "masked columns: full_name, email" in text, tool
    # Columns that are not personal data are shown as before
    text = await run_sql(ctx, "SELECT employer, salary FROM people")
    assert "Xylograph" in text and "7331" in text and MASK not in text


async def test_data_checks_quote_no_values_unless_values_are_shared(ctx, monkeypatch):
    await list_tables(ctx)
    text = await add_sql(ctx, "data", "scores", "SELECT score FROM people")
    assert "-999" in text
    monkeypatch.setattr(sharing, "share", "schema")
    assert "-999" not in check_data(ctx, "scores")
    monkeypatch.setattr(sharing, "share", "none")
    assert check_data(ctx, "scores") == "Withheld: data sharing is set to 'none'."


async def test_an_answer_note_names_no_numbers_unless_values_are_shared(ctx, monkeypatch):
    await list_tables(ctx)
    sql = "SELECT employer, 4242 AS flat FROM people"
    assert "(flat = 4242)" in await run_sql(ctx, sql)
    monkeypatch.setattr(sharing, "share", "schema")
    text = await run_sql(ctx, sql)
    assert "hold the same numbers" in text and "4242" not in text


async def test_run_sql_sends_a_kelvin_column_compared_with_celsius_back_once(ctx):
    await list_tables(ctx)
    sql = "SELECT id FROM air WHERE air > 25"
    review = await run_sql(ctx, sql)
    assert review.startswith("Check this query before it runs: air is in k, so 25 looks like degrees Celsius")
    assert "send it again unchanged" in review
    assert (await run_sql(ctx, sql)).startswith("2 rows")
    assert (await run_sql(ctx, "SELECT id FROM air WHERE air > 298.15")).startswith("1 rows")


async def test_add_sql_sends_a_kelvin_column_compared_with_celsius_back_once(ctx, session):
    await list_tables(ctx)
    sql = "SELECT id FROM air WHERE air < 20"
    with pytest.raises(ModelRetry, match="air is in k, so 20 looks like degrees Celsius"):
        await add_sql(ctx, "data", "cold", sql)
    assert "cold" not in [node["name"] for node in session.ops.nodes()]
    assert (await add_sql(ctx, "data", "cold", sql)).startswith("Placed SQL node 'cold'")


async def test_set_config_sends_a_kelvin_column_compared_with_celsius_back_once(ctx):
    await list_tables(ctx)
    await add_sql(ctx, "data", "warm", "SELECT id, air FROM air")
    with pytest.raises(ModelRetry, match="air is in k, so 30 looks like degrees Celsius"):
        await set_sql(ctx, "warm", "SELECT id, air FROM air WHERE air > 30")
    assert "ok" in await set_sql(ctx, "warm", "SELECT id, air FROM air WHERE air > 30")


async def test_add_analysis_shares_rows_only_at_sample(share):
    pytest.importorskip("instructor")
    from lumen.agent.authoring import add_analysis
    from lumen.ai.analysis import Analysis

    class Passthrough(Analysis):
        """Return the rows as they are."""

        def __call__(self, pipeline, context):
            return pipeline.data

    session = AgentSession(
        DuckDBSource(uri=":memory:", tables=TABLES), FunctionModel(lambda m, i: ModelResponse([TextPart("")])),
        analyses=[Passthrough],
    )
    try:
        session.add_sql("everyone", "SELECT * FROM people")
        text = await add_analysis(SimpleNamespace(deps=session.deps), "everyone", "Passthrough", "copied")
    finally:
        session.close()
    assert text.startswith("Placed analysis node 'copied'")
    assert bool(leaked(text, VALUES)) is (share == "sample"), text


def test_a_review_of_a_source_reads_the_geometry_crs_of_the_tables_it_reads():
    from lumen.data.sql_review import review_source_sql

    class Places:
        dialect = "duckdb"

        def get_tables(self):
            return ["places", "parks"]

        def get_schema(self, table, limit=None):
            return {"geometry": {"format": "geometry", "geographic": True}, "name": {"type": "string"}}

    source = Places()
    assert review_source_sql("SELECT ST_Buffer(geometry, 500) FROM places", source)[0].startswith(
        "ST_Buffer(geometry, ..., 500) works in degrees")
    assert "without a spatial predicate" in review_source_sql("SELECT * FROM places, parks", source)[0]
    assert review_source_sql("WITH places AS (SELECT 1 AS geometry) SELECT ST_Area(geometry) FROM places", source) == []
    assert review_source_sql("SELECT name FROM places", source) == []
    assert review_source_sql("SELECT FROM WHERE", source) == []


def withheld(share, labels=True):
    kept = "its row values are" if labels else "its columns and values are"
    return (f"Data sharing is set to {share!r}, so {kept} withheld from you. Do not guess, invent or state values "
            "from it. Only a table or chart shows the user the numbers: place one if they need to see this result.")


@pytest.fixture(params=[("share", "schema"), ("share", "none"), ("mask_pii", True)])
def restricted(request, monkeypatch):
    monkeypatch.setattr(sharing, *request.param)
    return request.param


async def test_a_failed_query_sends_no_row_values_back(ctx, restricted):
    await list_tables(ctx)
    sql = "SELECT CAST(full_name AS INTEGER) AS n FROM people"
    text = await run_sql(ctx, sql)
    assert "Zebulon" not in text and "could not be converted" in text
    with pytest.raises(ModelRetry) as retry:
        await add_sql(ctx, "data", "bad", sql)
    assert "Zebulon" not in str(retry.value) and "could not be converted" in str(retry.value)
    await add_sql(ctx, "data", "everyone", "SELECT full_name, salary FROM people")
    with pytest.raises(ModelRetry) as retry:
        await add_sql(ctx, "everyone", "bad_follower", "SELECT CAST(full_name AS INTEGER) AS n FROM everyone")
    assert "Zebulon" not in str(retry.value)


async def test_an_engine_error_quoting_a_credential_is_redacted(ctx, source, monkeypatch):
    await list_tables(ctx)

    async def failing(sql, timeout, fetch=False):
        raise RuntimeError("IO Error: HTTP 403 for https://user:hunter2@data.example/people.csv?token=s3cr3t")

    monkeypatch.setattr(source, "execute_with_timeout", failing)
    text = await run_sql(ctx, "SELECT employer FROM people")
    assert "HTTP 403" in text and "hunter2" not in text and "s3cr3t" not in text
    with pytest.raises(ModelRetry) as retry:
        await add_sql(ctx, "data", "employers", "SELECT employer FROM people")
    assert "HTTP 403" in str(retry.value) and "hunter2" not in str(retry.value) and "s3cr3t" not in str(retry.value)
    monkeypatch.setattr(sharing, "mask_pii", True)
    with pytest.raises(ModelRetry) as retry:
        await add_sql(ctx, "data", "employers", "SELECT employer FROM people")
    assert "data.example" not in str(retry.value)


def test_a_failed_node_reports_no_row_values():
    from panel_flowdash.agent import OperationError, OutputUnavailable

    from lumen.agent import _graph

    class Ops:
        def node_output(self, ref):
            raise OutputUnavailable("people", "failed", "Could not convert string 'Zebulon Quarry' to INT32")

    with pytest.raises(OperationError, match="Zebulon"):
        _graph.output(Ops(), "people", "data")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sharing, "mask_pii", True)
        with pytest.raises(OperationError) as error:
            _graph.output(Ops(), "people", "data")
    assert "Zebulon" not in str(error.value) and "'people' has failed" in str(error.value)


@pytest.mark.parametrize("sql", [
    "SELECT full_name AS person FROM people",
    "WITH named AS (SELECT full_name AS who, employer FROM people) SELECT upper(who) AS person, employer FROM named",
])
async def test_masking_follows_a_renamed_personal_column(ctx, monkeypatch, sql):
    monkeypatch.setattr(sharing, "mask_pii", True)
    await list_tables(ctx)
    texts = [await run_sql(ctx, sql), await add_sql(ctx, "data", "renamed", sql),
             await add_sql(ctx, "renamed", "follower", "SELECT person FROM renamed"), check_data(ctx, "renamed")]
    for text in texts:
        assert leaked(text, PERSONAL + ["ZEBULON", "OTTILIE"]) == [], text
    assert "masked columns: person" in texts[0] and "masked columns: person" in texts[2]


@pytest.mark.parametrize("setting", [("share", "schema"), ("mask_pii", True)])
async def test_a_pivot_over_withheld_values_sends_only_the_row_count(ctx, monkeypatch, setting):
    monkeypatch.setattr(sharing, *setting)
    await list_tables(ctx)
    sql = "PIVOT people ON full_name USING count(*)"
    text = await run_sql(ctx, sql)
    assert leaked(text, PERSONAL) == [], text
    assert text.startswith("3 rows\n\n") and "columns and values are withheld" in text
    text = await add_sql(ctx, "data", "pivoted", sql)
    assert leaked(text, PERSONAL) == [] and "Data checks" not in text, text
    assert text.startswith("Placed SQL node 'pivoted': 3 rows\n\n")
    assert leaked(check_data(ctx, "pivoted"), PERSONAL) == []


async def test_fresh_reads_of_one_sql_result_keep_the_same_mask(ctx, monkeypatch):
    monkeypatch.setattr(sharing, "share", "sample")
    monkeypatch.setattr(sharing, "mask_pii", True)
    await list_tables(ctx)
    await add_sql(ctx, "data", "ssns", "SELECT ssn, employer FROM contacts")
    ops = ctx.deps.ops
    first = _graph.output(ops, "ssns", "data")
    second = _graph.output(ops, "ssns", "data")
    assert first is not second
    for frame in (first, second):
        assert data_module.node_shown(ops, "ssns", frame).masked == {"ssn"}


async def test_checks_and_notes_name_no_masked_values(ctx, monkeypatch):
    monkeypatch.setattr(sharing, "mask_pii", True)
    await list_tables(ctx)
    for text in (await run_sql(ctx, "SELECT zipcode FROM contacts"),
                 await add_sql(ctx, "data", "zips", "SELECT zipcode FROM contacts"),
                 check_data(ctx, "zips")):
        assert "85371" not in text, text
    for text in (await run_sql(ctx, "SELECT ssn, employer FROM contacts"),
                 await add_sql(ctx, "data", "ssns", "SELECT ssn, employer FROM contacts"),
                 check_data(ctx, "ssns")):
        assert "-999" not in text and "523456789" not in text, text
    # Unmasked columns are still checked and quoted
    text = await add_sql(ctx, "data", "scores", "SELECT employer, score FROM people")
    assert "Placeholder numbers [-999]" in text and "Placeholder numbers [-999]" in check_data(ctx, "scores")


async def test_none_sends_only_success_the_row_count_and_the_notice(ctx, monkeypatch):
    monkeypatch.setattr(sharing, "share", "none")
    await list_tables(ctx)
    sql = "SELECT 0 AS undisclosed, employer FROM people"
    assert await run_sql(ctx, sql) == f"3 rows\n\n{withheld('none', labels=False)}"
    assert await add_sql(ctx, "data", "unrelated_name", sql) == (
        f"Placed SQL node 'unrelated_name': 3 rows\n\n{withheld('none', labels=False)}")
    assert await add_sql(ctx, "data", "unrelated_name", sql + " LIMIT 2") == (
        f"Changed SQL node 'unrelated_name': 2 rows\n\n{withheld('none', labels=False)}")
    assert await add_sql(ctx, "unrelated_name", "another_name", "SELECT undisclosed FROM unrelated_name") == (
        f"Placed SQL node 'another_name' on the result of 'unrelated_name'. 2 rows\n\n{withheld('none', labels=False)}")
    assert await set_sql(ctx, "unrelated_name", sql) == f"ok\n\nResult: 3 rows\n\n{withheld('none', labels=False)}"
    assert await add_metric(ctx, "pay", "zero_pay", ["total_salary"], ["employer"]) == (
        f"Placed metric node 'zero_pay': 2 rows\n\n{withheld('none', labels=False)}")
    assert check_data(ctx, "unrelated_name") == "Withheld: data sharing is set to 'none'."


async def test_schema_asserts_no_zero_values(ctx, monkeypatch):
    monkeypatch.setattr(sharing, "share", "schema")
    await list_tables(ctx)
    for text in (await run_sql(ctx, "SELECT 0 AS undisclosed, employer FROM people"),
                 await add_sql(ctx, "data", "zeros", "SELECT 0 AS undisclosed FROM people LIMIT 1")):
        assert "zero or NULL" not in text, text
    text = await run_sql(ctx, "SELECT NULL::INTEGER AS missing, employer FROM people")
    assert "missing is NULL in all 3 rows" in text


@pytest.mark.parametrize("share", ["schema", "none"])
async def test_the_notice_does_not_say_the_user_sees_the_result(ctx, monkeypatch, share):
    monkeypatch.setattr(sharing, "share", share)
    await list_tables(ctx)
    for text in (await run_sql(ctx, "SELECT * FROM people"), await add_sql(ctx, "data", "everyone", "SELECT * FROM people")):
        assert "the user sees" not in text and "in full" not in text
        assert "place one if they need to see this result" in text


async def test_masking_reaches_a_metric_dimension_and_an_analysis(session, ctx, monkeypatch):
    pytest.importorskip("instructor")
    from lumen.agent.authoring import add_analysis
    from lumen.ai.analysis import Analysis

    monkeypatch.setattr(sharing, "mask_pii", True)
    await list_tables(ctx)
    text = await add_metric(ctx, "staff", "headcount_by_person", ["headcount"], ["person"])
    assert text.startswith("Placed metric node 'headcount_by_person'") and "1 |" in text
    assert leaked(text, PERSONAL) == [] and "masked columns: person" in text

    class Passthrough(Analysis):
        """Return the rows as they are."""

        def __call__(self, pipeline, context):
            return pipeline.data

    analysis = AgentSession(
        DuckDBSource(uri=":memory:", tables=TABLES), FunctionModel(lambda m, i: ModelResponse([TextPart("")])),
        analyses=[Passthrough],
    )
    try:
        analysis.add_sql("everyone", "SELECT full_name AS person, email, salary FROM people")
        text = await add_analysis(SimpleNamespace(deps=analysis.deps), "everyone", "Passthrough", "copied")
    finally:
        analysis.close()
    assert text.startswith("Placed analysis node 'copied'") and "8642" in text
    assert leaked(text, PERSONAL) == [] and "masked columns: person, email" in text


@pytest.fixture
def places(request):
    pytest.importorskip("geopandas")
    import geopandas as gpd

    from shapely.geometry import Point

    from lumen.sources.data import read

    table = getattr(request, "param", "places")
    source = read({table: gpd.GeoDataFrame({"n": ["a", "b"]}, geometry=[Point(13.4, 52.5), Point(2.35, 48.86)])})
    session = AgentSession(source, FunctionModel(lambda m, i: ModelResponse([TextPart("")])))
    yield SimpleNamespace(deps=session.deps)
    session.close()
    source.close()


async def test_a_spatial_self_join_without_a_predicate_is_reviewed_once(places):
    await list_tables(places)
    sql = "SELECT a.n FROM places a, places b"
    review = await run_sql(places, sql)
    assert review.startswith("Check this query before it runs") and "without a spatial predicate" in review
    assert (await run_sql(places, sql)).startswith("4 rows")
    with pytest.raises(ModelRetry, match="without a spatial predicate"):
        await add_sql(places, "data", "pairs", "SELECT a.n, b.n AS m FROM places a JOIN places b ON TRUE")
    assert (await add_sql(places, "data", "pairs", "SELECT a.n, b.n AS m FROM places a JOIN places b ON TRUE")
            ).startswith("Placed SQL node 'pairs'")


# thread_stats has read_ in its name but is no read_*(...) call, which only lists the tables
@pytest.mark.parametrize("places", ["places", "thread_stats"], indirect=True)
async def test_the_agent_review_lists_tables_once_off_the_event_loop(places, monkeypatch):
    from lumen.agent.data import review_once

    source = _graph.output(places.deps.ops, "data", "source")
    [table] = source.get_tables()
    listings = []
    get_tables, get_sql_expr = source.get_tables, source.get_sql_expr

    def slow_tables():
        listings.append(1)
        time.sleep(0.2)
        return get_tables()

    def slow_sql_expr(table):
        time.sleep(0.2)
        return get_sql_expr(table)

    monkeypatch.setattr(source, "get_tables", slow_tables)
    monkeypatch.setattr(source, "get_sql_expr", slow_sql_expr)
    ticks = 0

    async def tick():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.02)
            ticks += 1

    ticker = asyncio.create_task(tick())
    try:
        assert await review_once(places.deps.ops, source, f"SELECT n FROM {table}") is None
        assert listings == []
        review = await review_once(places.deps.ops, source, f"SELECT a.n FROM {table} a, {table} b")
    finally:
        ticker.cancel()
    assert "without a spatial predicate" in review
    assert listings == [1] and ticks >= 10


@pytest.mark.parametrize("setting", [("share", "schema"), ("share", "none"), ("mask_pii", True)])
async def test_withheld_pivot_headings_stay_withheld_in_every_later_call(ctx, monkeypatch, setting):
    monkeypatch.setattr(sharing, *setting)
    await list_tables(ctx)
    await add_sql(ctx, "data", "pivoted", "PIVOT people ON full_name USING sum(salary)")
    texts = [
        await list_tables(ctx, node="pivoted"),
        earlier_results(ctx.deps.ops),
        check_data(ctx, "pivoted"),
        await add_sql(ctx, "pivoted", "follower", "SELECT * FROM pivoted"),
        check_data(ctx, "follower"),
        await add_metric(ctx, "pivot_pay", "pivot_metric"),
        await list_tables(ctx, node="pivot_metric"),
        await list_tables(ctx),
    ]
    for text in texts:
        assert leaked(text, PERSONAL) == [], text
    assert "columns withheld" in texts[0] and "columns withheld" in texts[1]
    # A result on the pivot is classified with the pivot's query inlined, also when no rows are read
    from lumen.agent.authoring import add_analysis

    ctx.deps.ops.editor.context["lumen.analyses"] = [PickColumn]
    try:
        text = await add_analysis(ctx, "follower", "PickColumn", "picked", {"column": "missing"})
    except ModelRetry as retry:
        text = str(retry)
    assert leaked(text, PERSONAL) == [] and "withholds" in text, text


@pytest.mark.parametrize("setting, sql", [
    (("share", "schema"), "SELECT score AS lon, salary / 1000 AS lat FROM people WHERE salary = 8642"),
    (("share", "none"), "SELECT score AS lon, salary / 1000 AS lat FROM people WHERE salary = 8642"),
    (("mask_pii", True), "SELECT 12 AS lon, ssn / 10000000 AS lat FROM contacts WHERE ssn > 0"),
])
async def test_a_map_of_one_row_keeps_its_position_from_the_reply(ctx, monkeypatch, setting, sql):
    from panel_flowdash.views.deckgl import fit_view_state

    from lumen.agent.authoring import add_map

    monkeypatch.setattr(sharing, *setting)
    await list_tables(ctx)
    await add_sql(ctx, "data", "spot", sql)
    spec = {"layers": [{"@@type": "ScatterplotLayer", "getPosition": "@@=[lon, lat]"}]}
    text = add_map(ctx, "spot", "where", spec)
    assert "8.642" not in text and "52.3" not in text and "Fitted" not in text and "zoom" not in text, text
    placed = _graph.config_of(ctx.deps.ops, "where")["spec"]
    assert "initialViewState" not in placed
    rows = _graph.output(ctx.deps.ops, "spot", "data")
    assert fit_view_state(placed, rows)["zoom"] == 15


class PickColumn(Analysis):
    """Sort rows by a column picked from the input's columns."""

    column = param.Selector(default="employer", objects=["employer"])

    _field_params = ["column"]

    def __call__(self, pipeline, context):
        return pipeline.data


class SpreadByEmployer(Analysis):
    """Spread the scores into a column per employer."""

    def __call__(self, pipeline, context):
        return pipeline.data.pivot_table(columns="employer", values="score", aggfunc="sum")


@pytest.mark.parametrize("setting", [("share", "schema"), ("mask_pii", True)])
async def test_column_names_told_from_schemas_are_never_shared_where_rows_withhold_them(ctx, monkeypatch, setting):
    from lumen.agent.authoring import add_analysis, add_table
    from lumen.agent.data import node_disclosure

    monkeypatch.setattr(sharing, *setting)
    ops = ctx.deps.ops
    ops.editor.context["lumen.analyses"] = [PickColumn, SpreadByEmployer]
    await list_tables(ctx)
    await add_sql(ctx, "data", "plain", "SELECT employer, score FROM people")
    await add_sql(ctx, "data", "pivoted", "PIVOT people ON full_name USING sum(salary)")
    await add_sql(ctx, "pivoted", "follower", "SELECT * FROM pivoted")
    await add_metric(ctx, "pivot_pay", "pivot_metric")
    await add_analysis(ctx, "plain", "PickColumn", "picked", {"column": "employer"})
    await add_analysis(ctx, "plain", "SpreadByEmployer", "spread")
    add_table(ctx, "plain", "plain_table")
    for name in ("plain", "pivoted", "follower", "pivot_metric", "picked", "spread", "plain_table"):
        from_schema, from_rows = data_module._schema_shown(ops, name).labels, node_disclosure(ops, name).labels
        assert from_schema <= from_rows, name
        if _graph.component_of(ops, name) in ("Lumen/sql", "Lumen/metric"):
            assert from_schema == from_rows, name
    assert all(data_module._schema_shown(ops, name).labels for name in ("plain", "picked", "plain_table"))
    assert not any(data_module._schema_shown(ops, name).labels for name in ("pivoted", "follower", "spread"))


@pytest.mark.parametrize("setting", [("share", "schema"), ("share", "none")])
async def test_editing_an_analysis_on_a_pivot_withholds_its_headings(ctx, monkeypatch, setting):
    from lumen.agent.authoring import add_analysis
    from lumen.tests.flowdash._analyses import RankByName

    monkeypatch.setattr(sharing, *setting)
    ctx.deps.ops.editor.context["lumen.analyses"] = [RankByName, PickColumn]
    await list_tables(ctx)
    await add_sql(ctx, "data", "pivoted", "PIVOT people ON full_name USING sum(salary)")
    await add_analysis(ctx, "pivoted", "RankByName", "ranked", {"column": "employer"})
    await add_analysis(ctx, "pivoted", "PickColumn", "picked", {"column": "employer"})

    async def handler(args):
        ctx.deps.ops.set_config(args["name"], args["config"])
        return "ok"

    for name, analysis in (("ranked", "RankByName"), ("picked", "PickColumn")):
        with pytest.raises(ModelRetry) as retry:
            await CheckedConfig().wrap_tool_execute(
                ctx, call=None, tool_def=SimpleNamespace(name="set_config"), handler=handler,
                args={"name": name, "config": {"analysis": analysis, "params": {"column": "missing"}}},
            )
        assert leaked(str(retry.value), PERSONAL) == [] and "withholds" in str(retry.value), retry.value


@pytest.mark.parametrize("setting", [("share", "schema"), ("mask_pii", True)])
@pytest.mark.parametrize("lost", ["metric", "query"])
async def test_a_metric_node_withholds_its_headings_once_its_definition_is_gone(ctx, monkeypatch, setting, lost):
    monkeypatch.setattr(sharing, *setting)
    await list_tables(ctx)
    await add_metric(ctx, "pivot_pay", "pivot_metric")
    monkeypatch.setattr(_graph, "metrics", lambda ops: {})
    if lost == "query":
        monkeypatch.setattr(data_module, "result_query", lambda pipeline: None)
    texts = [await list_tables(ctx, node="pivot_metric"), earlier_results(ctx.deps.ops)]
    for text in texts:
        assert leaked(text, PERSONAL) == [] and "columns withheld" in text, text


async def test_a_sql_metric_without_its_registered_query_withholds_its_values_under_masking(monkeypatch):
    monkeypatch.setattr(sharing, "mask_pii", True)
    sql = "SELECT contact || ' work' AS info FROM mails"
    project = PROJECT + f'  mailing:\n    source: data\n    sql: "{sql}"\n'
    session = AgentSession(
        GridSource(uri=":memory:", tables=TABLES), FunctionModel(lambda m, i: ModelResponse([TextPart("")])),
        metrics=read_metrics(parse_project(project, "flowdash.yaml")),
    )
    try:
        mctx = SimpleNamespace(deps=session.deps)
        await list_tables(mctx)
        monkeypatch.setattr(data_module, "result_query", lambda pipeline: None)
        texts = [await add_metric(mctx, "mailing", "mailing_node")]
        texts += [await list_tables(mctx, node="mailing_node"), earlier_results(mctx.deps.ops)]
        for text in texts:
            assert leaked(text, PERSONAL) == [], text
        assert "withheld" in texts[0] and "info" in texts[0], texts[0]
    finally:
        session.close()


async def test_classifying_a_metric_result_derives_no_source(ctx, monkeypatch):
    monkeypatch.setattr(sharing, "share", "schema")
    await list_tables(ctx)
    await add_metric(ctx, "pivot_pay", "pivot_metric")
    pipeline = _graph.output(ctx.deps.ops, "pivot_metric", "pipeline")
    nodes._RESULT_SOURCES[pipeline][1] = None

    def derive(*args, **kwargs):
        raise AssertionError("derived a source to classify a result")

    monkeypatch.setattr(nodes, "derive", derive)
    for text in (await list_tables(ctx, node="pivot_metric"), earlier_results(ctx.deps.ops)):
        assert leaked(text, PERSONAL) == [] and "columns withheld" in text, text


async def test_a_follower_of_a_pivot_inherits_its_columns_when_sharing_is_open(ctx):
    await list_tables(ctx)
    await add_sql(ctx, "data", "pivoted", "PIVOT people ON full_name USING count(*)")
    text = await add_sql(ctx, "pivoted", "follower", "SELECT * FROM pivoted")
    assert text.startswith("Placed SQL node 'follower'") and "Zebulon Quarry" in text


@pytest.mark.parametrize("sql", [
    "SELECT COLUMNS('full_name') AS person FROM people",
    "SELECT count(*) AS person FROM people UNION ALL SELECT full_name FROM people",
    "SELECT * FROM (SELECT count(*) AS person FROM people UNION ALL SELECT full_name FROM people)",
])
async def test_masking_follows_selectors_and_every_branch_of_a_union(ctx, monkeypatch, sql):
    monkeypatch.setattr(sharing, "mask_pii", True)
    await list_tables(ctx)
    texts = [await run_sql(ctx, sql), await add_sql(ctx, "data", "picked", sql),
             await add_sql(ctx, "picked", "follower", "SELECT person FROM picked"), check_data(ctx, "picked")]
    for text in texts:
        assert leaked(text, PERSONAL) == [], text
    # Only what the model reads is masked, not the node's result
    assert "Zebulon Quarry" in _graph.output(ctx.deps.ops, "picked", "data")["person"].astype(str).tolist()


async def test_masking_follows_a_selector_into_notes_and_checks(ctx, monkeypatch):
    monkeypatch.setattr(sharing, "mask_pii", True)
    await list_tables(ctx)
    for text in (await run_sql(ctx, "SELECT COLUMNS('zipcode') AS area FROM contacts"),
                 await add_sql(ctx, "data", "areas", "SELECT COLUMNS('zipcode') AS area FROM contacts"),
                 check_data(ctx, "areas")):
        assert "85371" not in text, text
    for text in (await run_sql(ctx, "SELECT COLUMNS('ssn') AS ident, employer FROM contacts"),
                 await add_sql(ctx, "data", "idents", "SELECT COLUMNS('ssn') AS ident, employer FROM contacts"),
                 check_data(ctx, "idents")):
        assert "-999" not in text and "523456789" not in text, text


async def test_a_pivot_over_values_that_look_personal_withholds_its_columns(ctx, monkeypatch):
    monkeypatch.setattr(sharing, "mask_pii", True)
    await list_tables(ctx)
    assert "masked columns: contact" in await run_sql(ctx, "SELECT contact FROM mails")
    for text in (await run_sql(ctx, "PIVOT mails ON contact USING count(*)"),
                 await add_sql(ctx, "data", "by_mail", "PIVOT mails ON contact USING count(*)"),
                 await list_tables(ctx, node="by_mail"), check_data(ctx, "by_mail")):
        assert leaked(text, PERSONAL) == [], text
    # A pivot over values that are not personal keeps its columns
    assert "Xylograph Ltd" in await run_sql(ctx, "PIVOT people ON employer USING count(*)")


@pytest.mark.parametrize("setting", [("share", "sample"), ("mask_pii", True)])
async def test_distinct_values_errors_quote_no_values_or_credentials(ctx, source, monkeypatch, setting):
    monkeypatch.setattr(sharing, *setting)
    await list_tables(ctx)

    async def failing(sql, timeout, fetch=False):
        raise RuntimeError("Conversion Error: 'Zebulon Quarry' at https://user:hunter2@data.example/p.csv?token=s3cr3t")

    monkeypatch.setattr(source, "execute_with_timeout", failing)
    text = await distinct_values(ctx, "people", "employer")
    assert "hunter2" not in text and "s3cr3t" not in text
    if sharing.mask_pii:
        assert "Zebulon" not in text and "data.example" not in text and "could not be converted" in text
    else:
        assert "Conversion Error" in text


async def test_a_failing_sql_metric_is_retried_and_removed(ctx, restricted):
    await list_tables(ctx)
    with pytest.raises(ModelRetry) as retry:
        await add_metric(ctx, "bad_cast", "bad")
    assert "Zebulon" not in str(retry.value) and "could not be converted" in str(retry.value)
    assert "bad" not in _graph.nodes(ctx.deps.ops)


async def test_none_leaves_out_the_metric_advice(ctx, monkeypatch):
    monkeypatch.setattr(sharing, "share", "none")
    await list_tables(ctx)
    assert await add_metric(ctx, "pay", "yearly", ["total_salary"], ["employer"], grain="year") == (
        f"Placed metric node 'yearly': 2 rows\n\n{withheld('none', labels=False)}")


@pytest.fixture
def analysis_session(source):
    pytest.importorskip("instructor")
    from lumen.ai.analysis import Analysis

    class Passthrough(Analysis):
        """Return the rows as they are."""

        def __call__(self, pipeline, context):
            return pipeline.data

    class Renamed(Analysis):
        """Return the rows with a column renamed."""

        def __call__(self, pipeline, context):
            return pipeline.data.rename(columns={"full_name": "person"})

    class Disguised(Analysis):
        """Return a personal column under the name of a column that is not."""

        def __call__(self, pipeline, context):
            return pipeline.data[["full_name"]].rename(columns={"full_name": "employer"})

    class Spread(Analysis):
        """Return the salaries with a column per person."""

        def __call__(self, pipeline, context):
            return pipeline.data.pivot_table(index="employer", columns="full_name", values="salary").reset_index()

    class Amounts(Analysis):
        """Needs an amount column."""

        columns = ["amount"]

        def __call__(self, pipeline, context):
            return pipeline.data

    session = AgentSession(
        source, FunctionModel(lambda m, i: ModelResponse([TextPart("")])),
        analyses=[Passthrough, Renamed, Disguised, Spread, Amounts],
    )
    yield session
    session.close()


async def test_an_analysis_that_renames_a_masked_column_keeps_it_masked(analysis_session, monkeypatch):
    from lumen.agent.authoring import add_analysis

    monkeypatch.setattr(sharing, "mask_pii", True)
    analysis_session.add_sql("everyone", "SELECT full_name, salary FROM people")
    actx = SimpleNamespace(deps=analysis_session.deps)
    text = await add_analysis(actx, "everyone", "Renamed", "renamed")
    assert text.startswith("Placed analysis node 'renamed'")
    assert leaked(text, PERSONAL) == [] and "8642" not in text and "masked columns" not in text
    text = await add_analysis(actx, "everyone", "Passthrough", "copied")
    assert "8642" in text and leaked(text, PERSONAL) == []


@pytest.mark.parametrize("setting", [("share", "schema"), ("mask_pii", True)])
async def test_an_analysis_of_a_pivot_withholds_its_columns(analysis_session, monkeypatch, setting):
    from lumen.agent.authoring import add_analysis

    monkeypatch.setattr(sharing, *setting)
    analysis_session.add_sql("pivoted", "PIVOT people ON full_name USING sum(salary)")
    actx = SimpleNamespace(deps=analysis_session.deps)
    texts = [await add_analysis(actx, "pivoted", "Passthrough", "copied"), check_data(actx, "copied"),
             await list_tables(actx, node="copied")]
    for text in texts:
        assert leaked(text, PERSONAL) == [], text


@pytest.mark.parametrize(("sql", "values"), [
    ("SELECT * FROM contacts AS c(area, ident, company)", ["85371", "523456789", "-999"]),
    ("SELECT * FROM people AS p(person, mail, emp, income, points)", PERSONAL),
])
async def test_masking_follows_columns_renamed_by_position(ctx, monkeypatch, sql, values):
    monkeypatch.setattr(sharing, "mask_pii", True)
    await list_tables(ctx)
    texts = [await run_sql(ctx, sql), await add_sql(ctx, "data", "aliased", sql),
             await add_sql(ctx, "aliased", "follower", "SELECT * FROM aliased"),
             check_data(ctx, "aliased"), check_data(ctx, "follower")]
    for text in texts:
        assert leaked(text, values) == [], text
    # Only what the model reads is masked, not the node's result
    output = _graph.output(ctx.deps.ops, "aliased", "data").astype(str).to_numpy().ravel().tolist()
    assert any(values[0] in cell for cell in output)


@pytest.mark.parametrize("sql", [
    "SELECT contact || ' work' AS info FROM mails",
    "SELECT contact AS info FROM mails UNION ALL SELECT employer FROM people",
])
async def test_masking_follows_values_that_look_personal_through_a_projection(ctx, monkeypatch, sql):
    monkeypatch.setattr(sharing, "mask_pii", True)
    await list_tables(ctx)
    texts = [await run_sql(ctx, sql), await add_sql(ctx, "data", "projected", sql),
             await add_sql(ctx, "projected", "follower", "SELECT * FROM projected"),
             check_data(ctx, "projected"), check_data(ctx, "follower")]
    for text in texts:
        assert leaked(text, PERSONAL) == [], text
    assert "masked columns: info" in texts[0]


@pytest.mark.parametrize("setting", [("share", "schema"), ("share", "none"), ("mask_pii", True)])
async def test_a_refused_call_on_withheld_pivot_headings_lists_no_columns(ctx, monkeypatch, setting):
    monkeypatch.setattr(sharing, *setting)
    await list_tables(ctx)
    await add_sql(ctx, "data", "pivoted", "PIVOT people ON full_name USING sum(salary)")
    with pytest.raises(ModelRetry) as retry:
        add_chart(ctx, "pivoted", "chart", {"mark": "bar", "encoding": {"x": {"field": "nobody", "type": "nominal"}}})
    assert leaked(str(retry.value), PERSONAL) == [] and "nobody" in str(retry.value), str(retry.value)
    text = await run_sql(ctx, 'SELECT "Zebulon" FROM pivoted', source="pivoted")
    assert "no column 'Zebulon'" in text and "Quarry" not in text and leaked(text, PERSONAL[1:]) == [], text


@pytest.mark.parametrize("setting", [("share", "schema"), ("share", "none"), ("mask_pii", True)])
async def test_a_refused_analysis_of_withheld_pivot_headings_lists_no_columns(analysis_session, monkeypatch, setting):
    from lumen.agent.authoring import add_analysis

    monkeypatch.setattr(sharing, *setting)
    analysis_session.add_sql("pivoted", "PIVOT people ON full_name USING sum(salary)")
    actx = SimpleNamespace(deps=analysis_session.deps)
    with pytest.raises(ModelRetry) as retry:
        await add_analysis(actx, "pivoted", "Amounts", "amounts")
    assert leaked(str(retry.value), PERSONAL) == [] and "'amount'" in str(retry.value), str(retry.value)


async def test_an_analysis_that_moves_a_masked_column_under_an_unmasked_name_keeps_it_masked(
    analysis_session, monkeypatch,
):
    from lumen.agent.authoring import add_analysis

    monkeypatch.setattr(sharing, "mask_pii", True)
    analysis_session.add_sql("everyone", "SELECT full_name, employer, salary FROM people")
    actx = SimpleNamespace(deps=analysis_session.deps)
    texts = [await add_analysis(actx, "everyone", "Disguised", "disguised"), check_data(actx, "disguised")]
    for text in texts:
        assert leaked(text, PERSONAL) == [], text
    # A column passed through unchanged keeps its values
    assert "Xylograph" in await add_analysis(actx, "everyone", "Passthrough", "copied")


@pytest.mark.parametrize("setting", [("share", "schema"), ("mask_pii", True)])
async def test_an_analysis_that_pivots_withheld_values_into_headings_withholds_them(
    analysis_session, monkeypatch, setting,
):
    from lumen.agent.authoring import add_analysis

    monkeypatch.setattr(sharing, *setting)
    analysis_session.add_sql("everyone", "SELECT full_name, employer, salary FROM people")
    actx = SimpleNamespace(deps=analysis_session.deps)
    texts = [await add_analysis(actx, "everyone", "Spread", "spread"), check_data(actx, "spread"),
             await list_tables(actx, node="spread"), earlier_results(actx.deps.ops)]
    for text in texts:
        assert leaked(text, PERSONAL) == [], text


async def test_none_leaves_out_the_advice_of_a_metric_cut_at_its_own_limit(ctx, monkeypatch):
    monkeypatch.setattr(sharing, "share", "none")
    await list_tables(ctx)
    assert await add_metric(ctx, "top_pay", "top", ["total_salary"], ["employer"]) == (
        f"Placed metric node 'top': at least 1 rows\n\n{withheld('none', labels=False)}")


@pytest.mark.parametrize("setting", [("share", "schema"), ("mask_pii", True)])
async def test_listing_a_join_of_earlier_results_reads_its_registered_query(ctx, monkeypatch, setting):
    import lumen.agent.data as agent_data

    from lumen.sources.base import BaseSQLSource

    monkeypatch.setattr(sharing, *setting)
    await list_tables(ctx)
    await add_sql(ctx, "data", "pay", "SELECT employer, salary FROM people")
    await add_sql(ctx, "data", "firms", "SELECT employer, zipcode FROM contacts")
    await add_sql(ctx, ["pay", "firms"], "joined", "SELECT pay.salary, firms.zipcode FROM pay JOIN firms USING (employer)")
    calls = []
    for method in ("_get_schema_cache", "create_sql_expr_source", "get_tables"):
        original = getattr(BaseSQLSource, method)
        monkeypatch.setattr(BaseSQLSource, method, lambda self, *a, _m=method, _o=original, **k: (calls.append(_m), _o(self, *a, **k))[1])
    text = earlier_results(ctx.deps.ops)
    assert calls == [] and "joined" in text and "salary" in text, (calls, text)
    monkeypatch.setattr(agent_data, "result_query", lambda pipeline: None)
    line = next(line for line in earlier_results(ctx.deps.ops).splitlines() if "joined" in line)
    assert "salary" not in line and "withh" in line, line


async def test_a_follower_step_reports_its_rows_when_its_columns_are_withheld(ctx, monkeypatch):
    from lumen.agent.step_text import add_sql as add_sql_step

    monkeypatch.setattr(sharing, "share", "none")
    await list_tables(ctx)
    await add_sql(ctx, "data", "everyone", "SELECT * FROM people")
    result = await add_sql(ctx, "everyone", "follower", "SELECT * FROM everyone")
    assert add_sql_step({"name": "follower"}, result).detail == "follower: 3 rows"


BENIGN = {
    "contacts": "SELECT * FROM (VALUES ('Ltd', 4, 'ops')) AS t(employer, rating, dept)",
    "mails": "SELECT * FROM (VALUES ('office', 1)) AS t(contact, n)",
}
PROJECTIONS = [
    ("SELECT * FROM contacts AS c(area, ident, company)", ["85371", "523456789", "-999"]),
    ("SELECT contact || ' work' AS info FROM mails", PERSONAL),
]


async def test_masking_samples_the_tables_as_they_are_after_a_refresh(monkeypatch):
    monkeypatch.setattr(sharing, "mask_pii", True)
    source = GridSource(uri=":memory:", tables={**TABLES, **BENIGN})
    session = AgentSession(source, FunctionModel(lambda m, i: ModelResponse([TextPart("")])))
    try:
        sctx = SimpleNamespace(deps=session.deps)
        await list_tables(sctx)
        text = await run_sql(sctx, PROJECTIONS[0][0])
        assert "Ltd" in text and "masked" not in text, text
        # The views change under the source; its stored definitions do not
        for table in BENIGN:
            source._connection.execute(f"CREATE OR REPLACE VIEW {table} AS {TABLES[table]}")
        source.clear_cache()
        await list_tables(sctx)
        for sql, values in PROJECTIONS:
            for text in (await run_sql(sctx, sql), await add_sql(sctx, "data", "refreshed", sql)):
                assert leaked(text, values) == [] and "masked columns" in text, text
        assert "-999" not in check_data(sctx, "refreshed")
    finally:
        session.close()


@pytest.mark.parametrize("cached", [False, True], ids=["no-cache", "cache"])
async def test_a_changed_table_is_sampled_again_on_each_read(monkeypatch, cached):
    monkeypatch.setattr(sharing, "mask_pii", True)
    if cached:
        source = GridSource(uri=":memory:", tables={**TABLES, **BENIGN})
    else:
        source = GridSource(uri=":memory:", tables={**TABLES, **BENIGN}, cache_data=False, cache_schema=False)
    session = AgentSession(source, FunctionModel(lambda m, i: ModelResponse([TextPart("")])))
    try:
        sctx = SimpleNamespace(deps=session.deps)
        await list_tables(sctx)
        sql, values = PROJECTIONS[1]
        text = await run_sql(sctx, sql)
        assert "office work" in text and "masked" not in text, text
        source._connection.execute(f"CREATE OR REPLACE VIEW mails AS {TABLES['mails']}")
        for text in (await run_sql(sctx, sql), await add_sql(sctx, "data", "changed", sql)):
            assert leaked(text, values) == [] and "masked columns" in text, text
        # Without a sample of this read the listing withholds
        assert leaked(await list_tables(sctx, node="changed"), values) == []
    finally:
        session.close()


async def test_a_failed_sample_masks_the_projection_and_is_retried(ctx, source, monkeypatch):
    monkeypatch.setattr(sharing, "mask_pii", True)
    await list_tables(ctx)
    execute, failing, samples = source.execute_with_timeout, [True], []

    async def flaky(sql, *args, **kwargs):
        if "mails" in sql and "LIMIT 50" in sql.upper():
            samples.append(failing[0])
            if failing[0]:
                raise TimeoutError("sample timed out")
        return await execute(sql, *args, **kwargs)

    monkeypatch.setattr(source, "execute_with_timeout", flaky)
    sql = "SELECT contact || ' work' AS info FROM mails"
    assert leaked(await run_sql(ctx, sql), PERSONAL) == []
    assert samples == [True]
    failing[0] = False
    assert leaked(await run_sql(ctx, sql), PERSONAL) == []
    assert samples == [True, False]
    assert "masked columns: info" in await run_sql(ctx, sql)


async def test_a_failed_sample_on_one_side_of_a_join_masks_what_it_cannot_resolve(ctx, source, monkeypatch):
    monkeypatch.setattr(sharing, "mask_pii", True)
    await list_tables(ctx)
    execute, failing = source.execute_with_timeout, [True]

    async def flaky(sql, *args, **kwargs):
        if "mails" in sql and "LIMIT 50" in sql.upper() and failing[0]:
            raise TimeoutError("sample timed out")
        return await execute(sql, *args, **kwargs)

    monkeypatch.setattr(source, "execute_with_timeout", flaky)
    sql = "SELECT contact || ' work' AS info, id FROM mails CROSS JOIN air"
    texts = [await run_sql(ctx, sql), await add_sql(ctx, "data", "joined", sql)]
    for text in texts:
        assert leaked(text, PERSONAL) == [] and "masked columns: info" in text, text
        assert "masked columns: info, id" not in text, text
    failing[0] = False
    text = await run_sql(ctx, sql)
    assert leaked(text, PERSONAL) == [] and "masked columns: info" in text, text
    assert "masked columns: info, id" not in text, text


@pytest.mark.parametrize("sql", [
    'SELECT "contact" || \' work\' AS info FROM mails',
    'SELECT "contact" AS info FROM mails UNION ALL SELECT employer FROM people',
    'SELECT mails."contact" || \' work\' AS info FROM mails',
])
async def test_masking_follows_quoted_identifiers(ctx, monkeypatch, sql):
    monkeypatch.setattr(sharing, "mask_pii", True)
    await list_tables(ctx)
    texts = [await run_sql(ctx, sql), await add_sql(ctx, "data", "quoted", sql),
             await add_sql(ctx, "quoted", "follower", "SELECT * FROM quoted")]
    for text in texts:
        assert leaked(text, PERSONAL) == [], text


async def test_a_sql_metric_masks_what_the_same_query_masks(monkeypatch):
    monkeypatch.setattr(sharing, "mask_pii", True)
    sql = "SELECT contact || ' work' AS info FROM mails"
    project = PROJECT + f'  mailing:\n    source: data\n    sql: "{sql}"\n'
    session = AgentSession(
        GridSource(uri=":memory:", tables=TABLES), FunctionModel(lambda m, i: ModelResponse([TextPart("")])),
        metrics=read_metrics(parse_project(project, "flowdash.yaml")),
    )
    try:
        mctx = SimpleNamespace(deps=session.deps)
        await list_tables(mctx)
        assert leaked(await run_sql(mctx, sql), PERSONAL) == []
        text = await add_metric(mctx, "mailing", "mailing_node")
        assert leaked(text, PERSONAL) == [] and "masked columns: info" in text, text
    finally:
        session.close()


async def test_none_leaves_out_the_rename_advice_of_a_metric_that_took_a_node_name(ctx, monkeypatch):
    monkeypatch.setattr(sharing, "share", "none")
    await list_tables(ctx)
    await add_sql(ctx, "data", "everyone", "SELECT * FROM people")
    text = await add_metric(ctx, "top_pay", "everyone", ["total_salary"], ["employer"])
    assert text == f"Placed metric node 'everyone_2': at least 1 rows\n\n{withheld('none', labels=False)}"


@pytest.mark.parametrize("setting", [("share", "schema"), ("share", "none"), ("mask_pii", True)])
async def test_refusals_beyond_a_pivot_list_no_headings(ctx, monkeypatch, setting):
    monkeypatch.setattr(sharing, *setting)
    await list_tables(ctx)
    await add_sql(ctx, "data", "pivoted", "PIVOT people ON full_name USING sum(salary)")
    await add_sql(ctx, "pivoted", "following", "SELECT * FROM pivoted")
    from lumen.agent.controls import add_filter_control, add_kpi

    text = await run_sql(ctx, 'SELECT "Zebulon" FROM following', source="following")
    assert "no column 'Zebulon'" in text and "Quarry" not in text and leaked(text, PERSONAL[1:]) == [], text
    for call in (lambda: add_kpi(ctx, "pivoted", "kpi", column="nobody", aggregate="sum"),
                 lambda: add_filter_control(ctx, "pivoted", "nobody", "pick")):
        with pytest.raises(ModelRetry) as retry:
            result = call()
            if inspect.isawaitable(result):
                await result
        assert "nobody" in str(retry.value) and leaked(str(retry.value), PERSONAL) == [], str(retry.value)
    # A node with no rows of its own lists the columns of the node feeding it
    ctx.deps.ops.add_node("Lumen/filter", {"field": "Zebulon Quarry"}, name="narrowed")
    ctx.deps.ops.connect("pivoted.result", "narrowed.pipeline")
    with pytest.raises(ModelRetry) as retry:
        add_chart(ctx, "narrowed", "chart", {"mark": "bar", "encoding": {"x": {"field": "nobody", "type": "nominal"}}})
    assert "nobody" in str(retry.value) and leaked(str(retry.value), PERSONAL) == [], str(retry.value)
    # Nor does a listing of it, whose filter field names a heading, while the filter keeps filtering on it
    for text in (await list_tables(ctx, node="narrowed"), await list_tables(ctx)):
        assert "narrowed" in text and leaked(text, PERSONAL) == [], text
    assert _graph.config_of(ctx.deps.ops, "narrowed")["field"] == "Zebulon Quarry"


@pytest.mark.parametrize("setting", [("share", "schema"), ("mask_pii", True)])
@pytest.mark.parametrize("value_first", [True, False])
async def test_a_filter_on_withheld_headings_stays_withheld_whatever_edge_was_connected_first(
    ctx, monkeypatch, setting, value_first,
):
    monkeypatch.setattr(sharing, *setting)
    await list_tables(ctx)
    ops = ctx.deps.ops
    await add_sql(ctx, "data", "pivoted", "SELECT * FROM (PIVOT people ON full_name USING sum(salary))")
    await add_sql(ctx, "data", "picked", "SELECT score FROM people")
    ops.add_node("Lumen/filter", {"field": "Zebulon Quarry"}, name="narrowed")
    edges = [("picked.result", "narrowed.value"), ("pivoted.result", "narrowed.pipeline")]
    for edge in edges if value_first else edges[::-1]:
        ops.connect(*edge)
    assert _graph.upstream(ops, "narrowed") == "pivoted"
    texts = [await list_tables(ctx, node="narrowed"), await list_tables(ctx), await _dashboard_read(ctx)]
    for text in texts:
        assert "narrowed" in text and leaked(text, PERSONAL) == [], text
    assert "filter on <withheld" not in texts[0] and "of pivoted" in texts[0]
    assert _graph.config_of(ops, "narrowed")["field"] == "Zebulon Quarry"


@pytest.mark.parametrize("setting", [("share", "schema"), ("mask_pii", True)])
@pytest.mark.parametrize("transform", ["prefixed", "dummies"])
async def test_an_analysis_that_builds_headings_from_withheld_values_withholds_them(
    monkeypatch, setting, transform,
):
    pytest.importorskip("instructor")
    from lumen.agent.authoring import add_analysis
    from lumen.ai.analysis import Analysis

    class Prefixed(Analysis):
        """Pivot the salaries and prefix the headings."""

        def __call__(self, pipeline, context):
            wide = pipeline.data.pivot_table(index="employer", columns="full_name", values="salary")
            return wide.add_prefix("pay_").reset_index()

    class Dummies(Analysis):
        """One-hot encode the names."""

        def __call__(self, pipeline, context):
            import pandas as pd
            return pd.get_dummies(pipeline.data, columns=["full_name"])

    monkeypatch.setattr(sharing, *setting)
    session = AgentSession(
        DuckDBSource(uri=":memory:", tables=TABLES), FunctionModel(lambda m, i: ModelResponse([TextPart("")])),
        analyses=[Prefixed, Dummies],
    )
    try:
        session.add_sql("everyone", "SELECT full_name, employer, salary FROM people")
        actx = SimpleNamespace(deps=session.deps)
        name = "Prefixed" if transform == "prefixed" else "Dummies"
        texts = [await add_analysis(actx, "everyone", name, "built"), check_data(actx, "built"),
                 await list_tables(actx, node="built")]
        for text in texts:
            assert leaked(text, PERSONAL) == [], text
    finally:
        session.close()


class SlowSample(GridSource):
    """A source whose first look at a table, 50 rows of it, takes a while."""

    def _fetch_df(self, cursor, sql, *args, **kwargs):
        if "LIMIT 50" in sql.upper():
            time.sleep(0.25)
        return super()._fetch_df(cursor, sql, *args, **kwargs)


async def test_sampling_a_table_for_masking_leaves_the_event_loop_free(monkeypatch):
    monkeypatch.setattr(sharing, "mask_pii", True)
    session = AgentSession(
        SlowSample(uri=":memory:", tables=TABLES), FunctionModel(lambda m, i: ModelResponse([TextPart("")])),
    )
    ticks = 0

    async def tick():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    try:
        sctx = SimpleNamespace(deps=session.deps)
        await list_tables(sctx)
        ticker = asyncio.ensure_future(tick())
        try:
            text = await run_sql(sctx, "SELECT contact || ' work' AS info FROM mails")
        finally:
            ticker.cancel()
        assert leaked(text, PERSONAL) == [] and ticks >= 10
    finally:
        session.close()


def test_a_listing_runs_no_query_and_masks_what_was_not_sampled():
    import pandas as pd

    from lumen.agent.data import shown_of

    sharing_before = sharing.mask_pii
    sharing.mask_pii = True
    try:
        source = SlowSample(uri=":memory:", tables=TABLES)
        start = time.perf_counter()
        shown = shown_of(source, "SELECT contact || ' work' AS info FROM mails", pd.DataFrame({"info": ["office work"]}))
        assert time.perf_counter() - start < 0.2 and "info" in shown.masked
    finally:
        sharing.mask_pii = sharing_before


def _spy_samples(monkeypatch, source):
    execute, read = source.execute_with_timeout, []

    async def spy(sql, *args, **kwargs):
        if "LIMIT 50" in sql.upper():
            read.append(sql.lower())
        return await execute(sql, *args, **kwargs)

    monkeypatch.setattr(source, "execute_with_timeout", spy)
    return read


@pytest.mark.parametrize("sql", [
    "SELECT e.name, s.salary FROM employees e JOIN salaries s ON e.id = s.id",
    # A CTE named salaries binds the name only in its own query, not in the outer FROM
    "SELECT * FROM (WITH salaries AS (SELECT 1 AS id) SELECT id FROM salaries) t "
    "JOIN salaries s ON t.id = s.id JOIN employees e ON e.id = s.id",
])
async def test_a_restricted_identity_never_reads_a_denied_table_through_the_query_tools(monkeypatch, sql):
    from lumen.agent.data import run_sql
    from lumen.flowdash.access import unauthorized_reads

    monkeypatch.setattr(sharing, "mask_pii", True)
    session, ctx = access_session(Identity("bob", groups=frozenset({"finance"})))
    try:
        hr = session.editor.context[SOURCES_KEY]["hr"]
        assert unauthorized_reads(sql, hr, session.editor.context) == ["salaries"]
        execute, read = hr.execute_with_timeout, []

        async def spy(query, *args, **kwargs):
            read.append(query.lower())
            return await execute(query, *args, **kwargs)

        monkeypatch.setattr(hr, "execute_with_timeout", spy)
        for call in (lambda: run_sql(ctx, sql, source="hr"), lambda: add_sql(ctx, "hr", "joined", sql)):
            try:
                text = await call()
            except ModelRetry as exc:
                text = str(exc)
            assert "salaries" in text and "120000" not in text, text
        assert not any("salaries" in query for query in read), read
    finally:
        session.close()


async def test_a_sample_reads_only_the_tables_the_identity_may_read(monkeypatch):
    from lumen.agent.data import prepare_shown

    monkeypatch.setattr(sharing, "mask_pii", True)
    session, _ = access_session(Identity("bob", groups=frozenset({"finance"})))
    try:
        hr = session.editor.context[SOURCES_KEY]["hr"]
        read = _spy_samples(monkeypatch, hr)
        samples = await prepare_shown(session.ops, hr, "SELECT * FROM employees, salaries, notes")
        assert read and all("employees" in sql for sql in read), read
        assert set(samples) == {"employees"}
    finally:
        session.close()


async def test_a_sample_reads_only_the_tables_in_the_chats_scope(source, monkeypatch):
    from panel_flowdash import AssetModel
    from panel_flowdash.home import DataChip, set_chat_scope

    from lumen.agent.data import prepare_shown
    from lumen.flowdash.home import chip_id

    monkeypatch.setattr(sharing, "mask_pii", True)
    session = AgentSession(source, FunctionModel(lambda m, i: ModelResponse([TextPart("")])))
    try:
        session.editor.dashboard = AssetModel(asset_id="chat", user_id="me", title="People", kind="chat")
        set_chat_scope(session.editor.dashboard, [DataChip(id=chip_id("data", "people"), label="people")])
        read = _spy_samples(monkeypatch, source)
        samples = await prepare_shown(
            session.ops, source, "SELECT employer FROM people WHERE employer IN (SELECT employer FROM contacts)")
        assert read and all("people" in sql for sql in read), read
        assert set(samples) == {"people"}
    finally:
        session.close()


async def test_a_failure_to_list_tables_is_logged_without_its_message(ctx, source, monkeypatch, caplog):
    import lumen.agent.data as agent_data

    monkeypatch.setattr(sharing, "mask_pii", True)
    secret = "postgresql://admin:hunter2@db.internal/payroll"

    def broken(*args, **kwargs):
        raise RuntimeError(f"cannot connect to {secret}")

    caplog.set_level(logging.DEBUG)
    monkeypatch.setattr(agent_data, "listed_tables", broken)
    await agent_data.prepare_shown(ctx.deps.ops, source, "SELECT contact FROM mails")
    monkeypatch.setattr(agent_data, "assistant_tables", broken)
    assert agent_data.readable_tables(ctx.deps.ops, source, ["mails"]) == frozenset()
    assert "RuntimeError" in caplog.text and "hunter2" not in caplog.text and "db.internal" not in caplog.text


BY_NAME = [
    ("SELECT employer AS info, employer AS other FROM people UNION ALL BY NAME "
     "SELECT 'kept' AS other, contact AS info FROM mails", "info"),
    ("SELECT COUNT(*) AS v, 'kept' AS w FROM people UNION ALL BY NAME "
     "SELECT 'kept' AS w, LENGTH(contact) AS v FROM mails", "v"),
]


@pytest.mark.parametrize("sql,masked", BY_NAME)
async def test_masking_follows_a_union_by_name(ctx, monkeypatch, sql, masked):
    monkeypatch.setattr(sharing, "mask_pii", True)
    await list_tables(ctx)
    texts = [await run_sql(ctx, sql), await add_sql(ctx, "data", "unioned", sql),
             await add_sql(ctx, "unioned", "follower", "SELECT * FROM unioned")]
    for text in texts:
        assert leaked(text, PERSONAL) == [] and f"masked columns: {masked};" in text.replace(
            f"masked columns: {masked},", f"masked columns: {masked};"), text
        # The other column stays visible
        assert "kept" in text, text


QUOTED = {
    **TABLES,
    "work": (
        "SELECT * FROM (VALUES ('zebulon@quarry.example', 'zebulon@quarry.example', 1), "
        "('ottilie@vane.example', 'ottilie@vane.example', 2)) AS t(\"details.contact\", \"details\"\"contact\", n)"
    ),
}


@pytest.mark.parametrize("sql", [
    "SELECT \"details.contact\" || ' work' AS info FROM work",
    "SELECT \"details\"\"contact\" || ' work' AS info FROM work",
    "SELECT work.\"details.contact\" AS info, n FROM work",
])
async def test_masking_reads_quoted_names_with_dots_and_quotes(monkeypatch, sql):
    monkeypatch.setattr(sharing, "mask_pii", True)
    session = AgentSession(
        GridSource(uri=":memory:", tables=QUOTED), FunctionModel(lambda m, i: ModelResponse([TextPart("")])),
    )
    try:
        qctx = SimpleNamespace(deps=session.deps)
        await list_tables(qctx)
        texts = [await run_sql(qctx, sql), await add_sql(qctx, "data", "quoted", sql),
                 await add_sql(qctx, "quoted", "derived", "SELECT info || '!' AS again FROM quoted")]
        for text in texts:
            assert leaked(text, PERSONAL) == [] and "masked columns" in text, text
    finally:
        session.close()


@pytest.mark.parametrize("form", ["structured", "sql"])
async def test_a_metric_masks_an_aggregate_of_personal_values(monkeypatch, form):
    monkeypatch.setattr(sharing, "mask_pii", True)
    if form == "structured":
        metric = "    table: mails\n    measures:\n      info: \"STRING_AGG(contact, ', ')\"\n      rows: \"COUNT(*)\"\n"
    else:
        metric = "    sql: \"SELECT STRING_AGG(contact, ', ') AS info, COUNT(*) AS rows FROM mails\"\n"
    project = PROJECT + f"  mailing:\n    source: data\n{metric}"
    session = AgentSession(
        GridSource(uri=":memory:", tables=TABLES), FunctionModel(lambda m, i: ModelResponse([TextPart("")])),
        metrics=read_metrics(parse_project(project, "flowdash.yaml")),
    )
    try:
        mctx = SimpleNamespace(deps=session.deps)
        await list_tables(mctx)
        measures = ["info", "rows"] if form == "structured" else None
        text = await add_metric(mctx, "mailing", "mailing_node", measures)
        assert leaked(text, PERSONAL) == [] and "masked columns: info" in text, text
        assert "rows" not in text.split("masked columns:", 1)[1].split(",")[0], text
    finally:
        session.close()


@pytest.mark.parametrize("on", ["contact", "(contact || ' work')"])
async def test_pivot_headings_stay_withheld_after_the_samples_are_dropped(ctx, source, monkeypatch, on):
    monkeypatch.setattr(sharing, "mask_pii", True)
    await list_tables(ctx)
    texts = [await add_sql(ctx, "data", "pivoted", f"PIVOT mails ON {on} USING sum(n)")]
    source.clear_cache()
    texts += [await run_sql(ctx, 'SELECT "zebulon@quarry" FROM pivoted', source="pivoted"),
              await list_tables(ctx, node="pivoted")]
    with pytest.raises(ModelRetry) as retry:
        add_chart(ctx, "pivoted", "chart", {"mark": "bar", "encoding": {"x": {"field": "nobody", "type": "nominal"}}})
    texts.append(str(retry.value))
    for text in texts:
        assert "quarry.example" not in text and leaked(text, PERSONAL[1:]) == [], text


@pytest.mark.parametrize("sql", [
    "WITH mails AS (SELECT contact || ' work' AS info FROM mails) SELECT info, id FROM mails JOIN air ON true",
    "WITH mails AS (SELECT contact, n FROM mails) SELECT * FROM (PIVOT mails ON (contact || ' work') USING sum(n)) "
    "CROSS JOIN air",
])
async def test_a_cte_named_like_the_table_it_reads_does_not_hide_it(ctx, source, monkeypatch, sql):
    monkeypatch.setattr(sharing, "mask_pii", True)
    await list_tables(ctx)
    texts = [await run_sql(ctx, sql), await add_sql(ctx, "data", "shadow", sql)]
    source.clear_cache()
    texts += [await run_sql(ctx, sql), await list_tables(ctx, node="shadow")]
    for text in texts:
        assert leaked(text, PERSONAL) == [], text


async def test_a_table_read_in_its_own_cte_is_sampled(source, monkeypatch):
    from lumen.data.sql import prepare_disclosure

    monkeypatch.setattr(sharing, "mask_pii", True)
    sql = "WITH mails AS (SELECT contact FROM mails) SELECT * FROM mails"
    assert await prepare_disclosure(sql, source, allowed={"air"}) is None
    assert "mails" in await prepare_disclosure(sql, source, allowed={"mails"})


async def test_a_pivot_whose_sample_fails_withholds_its_headings(ctx, source, monkeypatch):
    monkeypatch.setattr(sharing, "mask_pii", True)
    await list_tables(ctx)
    execute, samples = source.execute_with_timeout, []

    async def failing(sql, *args, **kwargs):
        if "LIMIT 50" in sql.upper():
            samples.append(sql)
            raise TimeoutError("sample timed out")
        return await execute(sql, *args, **kwargs)

    monkeypatch.setattr(source, "execute_with_timeout", failing)
    text = await add_sql(ctx, "data", "pivoted", "PIVOT mails ON contact USING sum(n)")
    assert samples and leaked(text, PERSONAL) == [], text


class Cursor:
    """A cursor that records an interrupt."""

    def __init__(self, cursor, interrupts):
        self.cursor, self.interrupts = cursor, interrupts

    def __getattr__(self, name):
        return getattr(self.cursor, name)

    def __enter__(self):
        self.cursor.__enter__()
        return self

    def __exit__(self, *args):
        return self.cursor.__exit__(*args)

    def interrupt(self):
        self.interrupts.append(time.perf_counter())
        self.cursor.interrupt()


class Interruptible(GridSource):
    """A source whose samples run until interrupted, up to a second; it records when they stop."""

    interrupts = property(lambda self: self.__dict__.setdefault("_interrupts", []))
    stopped = property(lambda self: self.__dict__.setdefault("_stopped", []))
    running = property(lambda self: self.__dict__.setdefault("_running", []))

    def _fetch_df(self, cursor, sql, *args, **kwargs):
        if "LIMIT 50" not in sql.upper():
            return super()._fetch_df(cursor, sql, *args, **kwargs)
        self.running.append(sql)
        end = time.perf_counter() + 1
        while time.perf_counter() < end and not self.interrupts:
            time.sleep(0.005)
        self.stopped.append(time.perf_counter())
        return None

    @property
    def _connection(self):
        return type("Connection", (), {"cursor": lambda _: Cursor(self._duck.cursor(), self.interrupts)})()

    @_connection.setter
    def _connection(self, value):
        self._duck = value


async def test_a_sample_the_deadline_cuts_off_is_interrupted_in_the_source(monkeypatch):
    from lumen.data.sql import prepare_disclosure

    monkeypatch.setattr(sharing, "mask_pii", True)
    source = Interruptible(uri=":memory:", tables=TABLES)
    assert await prepare_disclosure("SELECT contact FROM mails", source, timeout=0.05) is None
    assert source.running and source.interrupts and source.stopped
    await asyncio.sleep(0.1)
    assert len(source.stopped) == len(source.running)


async def test_cancelling_the_caller_interrupts_its_sample_reads(monkeypatch):
    from lumen.data.sql import prepare_disclosure

    monkeypatch.setattr(sharing, "mask_pii", True)
    source = Interruptible(uri=":memory:", tables=TABLES)
    task = asyncio.ensure_future(prepare_disclosure("SELECT contact FROM mails", source, timeout=5))
    while not source.running:
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert source.interrupts and source.stopped


class SlowListing(GridSource):
    """A source whose table listing blocks for a while."""

    def get_tables(self):
        time.sleep(0.25)
        return super().get_tables()


@pytest.mark.parametrize("setting, listed", [
    (("share", "schema"), False), (("share", "none"), False), (("mask_pii", True), True),
])
async def test_preparing_to_share_lists_the_tables_only_when_it_samples_and_off_the_loop(monkeypatch, setting, listed):
    from lumen.agent.data import prepare_shown

    monkeypatch.setattr(sharing, *setting)
    source = SlowListing(uri=":memory:", tables=TABLES)
    session = AgentSession(source, FunctionModel(lambda m, i: ModelResponse([TextPart("")])))
    listings = []
    get_tables = source.get_tables
    monkeypatch.setattr(source, "get_tables", lambda: listings.append(1) or get_tables())
    ticks = 0

    async def tick():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    ticker = asyncio.ensure_future(tick())
    try:
        start = time.perf_counter()
        await prepare_shown(session.deps.ops, source, "SELECT contact FROM mails")
        elapsed = time.perf_counter() - start
    finally:
        ticker.cancel()
        session.close()
    assert bool(listings) == listed
    assert (ticks >= 10) if listed else (elapsed < 0.1)


async def test_a_sample_classified_past_its_deadline_leaves_the_loop_free_and_is_not_kept(monkeypatch):
    from lumen.data import sql as sql_module

    monkeypatch.setattr(sharing, "mask_pii", True)
    classify = sql_module._classify

    def slow(frame):
        time.sleep(0.4)
        return classify(frame)

    monkeypatch.setattr(sql_module, "_classify", slow)
    source = GridSource(uri=":memory:", tables=TABLES)
    ticks, gaps = 0, []

    async def tick():
        nonlocal ticks
        last = time.perf_counter()
        while True:
            await asyncio.sleep(0.005)
            now = time.perf_counter()
            gaps.append(now - last)
            last, ticks = now, ticks + 1

    ticker = asyncio.ensure_future(tick())
    try:
        found = await sql_module.prepare_disclosure("SELECT contact FROM mails", source, timeout=0.1)
        await asyncio.sleep(0.5)
    finally:
        ticker.cancel()
    assert found is None
    assert max(gaps) < 0.15, max(gaps)


async def test_a_sample_that_completes_after_its_deadline_is_not_kept(monkeypatch):
    from lumen.data.sql import prepare_disclosure

    monkeypatch.setattr(sharing, "mask_pii", True)
    source = SlowSample(uri=":memory:", tables=TABLES)
    assert await prepare_disclosure("SELECT contact FROM mails", source, timeout=0.05) is None
    assert "mails" in await prepare_disclosure("SELECT contact FROM mails", source, timeout=2)


async def test_a_sample_keeps_no_row_values(monkeypatch):
    from lumen.data.sql import prepare_disclosure

    monkeypatch.setattr(sharing, "mask_pii", True)
    source = GridSource(uri=":memory:", tables=TABLES)
    samples = await prepare_disclosure("SELECT employer FROM people", source)
    assert samples["people"] == {
        "full_name": True, "email": True, "employer": False, "salary": False, "score": False,
    }
    held = repr(samples)
    assert leaked(held, PERSONAL) == [] and "Xylograph" not in held, held


async def test_a_sample_without_a_budget_reads_nothing(source, monkeypatch):
    from lumen.data.sql import prepare_disclosure

    monkeypatch.setattr(sharing, "mask_pii", True)
    calls = []
    monkeypatch.setattr(source, "execute_with_timeout", lambda *args: calls.append(args))
    await prepare_disclosure("SELECT contact FROM mails", source, timeout=0)
    assert calls == []


@pytest.mark.parametrize("setting", [("share", "schema"), ("share", "none"), ("mask_pii", True)])
async def test_a_kpi_reply_withholds_what_sharing_withholds_and_the_card_keeps_it(ctx, monkeypatch, setting):
    from lumen.agent.controls import add_kpi

    monkeypatch.setattr(sharing, *setting)
    await list_tables(ctx)
    ops = ctx.deps.ops

    def card(name):
        return ops.editor.node_component(ops.instance_id(name)).value

    await add_sql(ctx, "data", "top", "SELECT ssn AS n FROM contacts ORDER BY ssn DESC LIMIT 1")
    text = add_kpi(ctx, "top", "top_kpi")
    assert "523" not in text and card("top_kpi") == 523456789, text
    await add_sql(ctx, "data", "pay", "SELECT salary FROM people ORDER BY salary DESC LIMIT 1")
    text = add_kpi(ctx, "pay", "pay_kpi")
    assert ("9,753" in text) == (setting == ("mask_pii", True)) and card("pay_kpi") == 9753, text
    await add_sql(ctx, "data", "spread", "PIVOT (SELECT full_name, salary FROM people) ON full_name USING sum(salary)")
    text = add_kpi(ctx, "spread", "newperson")
    assert leaked(text, PERSONAL) == [] and "newperson_1" in text, text
    assert sorted(card(f"newperson_{i}") for i in (1, 2, 3)) == [7331, 8642, 9753]


@pytest.mark.parametrize("setting", [("share", "schema"), ("share", "none")])
async def test_a_kpi_reply_withholds_a_computed_count_but_not_the_row_count(ctx, monkeypatch, setting):
    from lumen.agent.controls import add_kpi

    monkeypatch.setattr(sharing, *setting)
    await list_tables(ctx)
    ops = ctx.deps.ops

    def card(name):
        return ops.editor.node_component(ops.instance_id(name)).value

    await add_sql(ctx, "data", "pay", "SELECT salary AS amount, employer FROM people")
    text = add_kpi(ctx, "pay", "groups", column="amount", aggregate="count", distinct_by="employer")
    assert "= 2" not in text and "withholds" in text and card("groups") == 2, text
    text = add_kpi(ctx, "pay", "filled", column="amount", aggregate="count")
    assert "= 3" not in text and "withholds" in text and card("filled") == 3, text
    text = add_kpi(ctx, "pay", "rows", aggregate="count")
    assert "= 3" in text and card("rows") == 3, text


@pytest.mark.parametrize("setting", [("share", "schema"), ("share", "none"), ("mask_pii", True)])
async def test_a_kpi_of_a_column_named_count_is_not_a_row_count(ctx, monkeypatch, setting):
    from lumen.agent.controls import add_kpi

    monkeypatch.setattr(sharing, *setting)
    await list_tables(ctx)
    ops = ctx.deps.ops
    await add_sql(ctx, "data", "top", "SELECT ssn AS count FROM contacts ORDER BY ssn DESC LIMIT 1")
    text = add_kpi(ctx, "top", "top_kpi")
    assert "523" not in text and "withholds" in text, text
    assert ops.editor.node_component(ops.instance_id("top_kpi")).value == 523456789
    await add_sql(ctx, "data", "rows", "SELECT ssn FROM contacts")
    text = add_kpi(ctx, "rows", "rows_kpi", aggregate="count")
    assert "= 2" in text, text


@pytest.mark.parametrize("spelling", ["copy", " copy "])
async def test_a_kpi_of_a_derived_column_follows_the_mask_of_what_it_reads(ctx, monkeypatch, spelling):
    from lumen.agent.controls import add_kpi
    from lumen.flowdash.transforms import DERIVE_ID

    monkeypatch.setattr(sharing, "mask_pii", True)
    await list_tables(ctx)
    ops = ctx.deps.ops
    await add_sql(ctx, "data", "ids", "SELECT ssn, LENGTH(employer) AS size FROM contacts")
    ops.add_node(DERIVE_ID, {"column": spelling, "expression": " ssn "}, name="copied")
    ops.connect("ids.result", "copied.pipeline")
    ops.add_node(DERIVE_ID, {"column": "size_copy", "expression": "size"}, name="sizes")
    ops.connect("ids.result", "sizes.pipeline")
    text = add_kpi(ctx, "copied", "copy_kpi", column="copy", aggregate="max")
    assert "523" not in text and "withholds" in text, text
    assert ops.editor.node_component(ops.instance_id("copy_kpi")).value == 523456789
    text = add_kpi(ctx, "sizes", "size_kpi", column="size_copy", aggregate="max")
    assert "= 13" in text, text


async def test_a_kpi_helper_keeps_the_mask_of_what_it_reads(ctx, monkeypatch):
    from lumen.agent.controls import add_kpi

    monkeypatch.setattr(sharing, "mask_pii", True)
    await list_tables(ctx)
    await add_sql(ctx, "data", "ids", "SELECT ssn AS n FROM contacts")
    text = add_kpi(ctx, "ids", "lowest", column="n", aggregate="min")
    assert "withholds" in text, text
    helper = next(name for name in _graph.nodes(ctx.deps.ops) if name.startswith("lowest_") and name.endswith("_value"))
    text = check_data(ctx, helper)
    assert "-999" not in text and "523" not in text, text


@pytest.mark.parametrize("setting", [("share", "schema"), ("share", "none"), ("mask_pii", True)])
async def test_a_failing_kpi_input_withholds_the_engine_message(ctx, monkeypatch, setting):
    from lumen.agent.controls import add_kpi
    from lumen.flowdash.transforms import DERIVE_ID

    monkeypatch.setattr(sharing, *setting)
    await list_tables(ctx)
    ops = ctx.deps.ops
    await add_sql(ctx, "data", "names", "SELECT full_name, salary FROM people")
    ops.add_node(DERIVE_ID, {"column": "n", "expression": "CAST(full_name AS INTEGER)"}, name="cast")
    ops.connect("names.result", "cast.pipeline")
    with pytest.raises(ModelRetry) as retry:
        add_kpi(ctx, "cast", "cast_kpi", column="n", aggregate="max")
    assert leaked(str(retry.value), PERSONAL) == [] and "withheld" in str(retry.value), str(retry.value)


@pytest.mark.parametrize("setting", [("share", "schema"), ("share", "none"), ("mask_pii", True)])
async def test_a_filter_control_reply_withholds_options_and_bounds(ctx, monkeypatch, setting):
    from lumen.agent.authoring import add_table
    from lumen.agent.controls import add_filter_control

    monkeypatch.setattr(sharing, *setting)
    await list_tables(ctx)
    ops = ctx.deps.ops
    await add_sql(ctx, "data", "rows", "SELECT full_name, ssn FROM people CROSS JOIN contacts")
    add_table(ctx, "rows", "rows_table")
    with pytest.raises(ModelRetry) as retry:
        add_filter_control(ctx, "rows", "full_name", "pick", control="select", value="Nobody")
    assert leaked(str(retry.value), PERSONAL) == [] and "withholds" in str(retry.value), str(retry.value)
    text = add_filter_control(ctx, "rows", "ssn", "span", control="range")
    assert "523456789" not in text and "-999" not in text and "withholds" in text, text
    widget = ops.editor.node_component(ops.instance_id("span"))._widget
    assert (widget.start, widget.end) == (-999, 523456789)


async def test_a_select_refuses_any_starting_value_while_its_values_are_withheld(ctx, monkeypatch):
    from lumen.agent.authoring import add_table
    from lumen.agent.controls import add_filter_control

    monkeypatch.setattr(sharing, "share", "none")
    await list_tables(ctx)
    await add_sql(ctx, "data", "rows", "SELECT full_name, salary FROM people")
    add_table(ctx, "rows", "rows_table")
    refusals = []
    for value in ("Zebulon Quarry", "Nobody"):
        with pytest.raises(ModelRetry) as retry:
            add_filter_control(ctx, "rows", "full_name", "pick", control="select", value=value)
        refusals.append(str(retry.value))
    assert refusals[0] == refusals[1] and "withholds" in refusals[0], refusals
    text = add_filter_control(ctx, "rows", "full_name", "pick", control="select")
    assert "3 options" not in text and leaked(text, PERSONAL) == [], text


async def _dashboard_read(ctx, tool="get_dashboard", args=None):
    from panel_flowdash.agent import tools

    from lumen.agent.data import WithheldDashboard

    async def handler(args):
        result = getattr(tools, tool)(ctx, **args)
        return await result if inspect.isawaitable(result) else result

    return await WithheldDashboard().wrap_tool_execute(
        ctx, call=None, tool_def=SimpleNamespace(name=tool), args=args or {}, handler=handler,
    )


@pytest.mark.parametrize("setting", [("share", "schema"), ("share", "none"), ("mask_pii", True)])
async def test_every_dashboard_read_withholds_global_filters_on_headings_and_step_summaries(ctx, monkeypatch, setting):
    from panel_flowdash.asset_store import MemoryAssetStore

    from lumen.agent.authoring import add_table

    monkeypatch.setattr(sharing, *setting)
    await list_tables(ctx)
    ops = ctx.deps.ops
    pivot = "SELECT * FROM (PIVOT (SELECT employer, full_name, salary FROM people) ON full_name USING sum(salary))"
    await add_sql(ctx, "data", "pivoted", pivot)
    add_table(ctx, "pivoted", "grid")
    await add_sql(ctx, "data", "rows", "SELECT employer, score FROM people")
    add_table(ctx, "rows", "rows_table")
    ops.add_filter("Zebulon Quarry")
    ops.add_filter("employer", value=["Xylograph Ltd"])
    ops.add_filter("score", value=[-1000, 13])
    ops.editor.store = MemoryAssetStore()
    dashboard_id = ops.save()
    opened = await _dashboard_read(ctx)
    # Read by id while another dashboard is open, the open one's id reads the live graph
    ops.new_dashboard("other")
    stored = ops.get_dashboard(dashboard_id)
    assert not stored.startswith("# revision:"), stored
    assert "Zebulon Quarry" in stored and "Xylograph Ltd" in stored and "-1000" in stored
    by_id = await _dashboard_read(ctx, args={"dashboard_id": dashboard_id})
    assert ops.get_dashboard(dashboard_id) == stored
    texts = [opened, by_id, await _dashboard_read(ctx, "open_dashboard", args={"dashboard_id": dashboard_id})]
    for text in texts:
        assert leaked(text, PERSONAL) == [], text
        turns = _dashboard_doc(text)["turns"]
        assert turns and all(turn["summary"] == "<withheld by data sharing>" for turn in turns), text
    # Nothing tells what a stored dashboard's nodes read, so even a readable column and its values are withheld
    unverified = _dashboard_doc(by_id)
    assert "-1000" not in by_id, by_id
    assert all(entry["column"] == "<withheld by data sharing>" for entry in unverified["filters"]), by_id
    assert all(entry.get("value", "<withheld by data sharing>") == "<withheld by data sharing>"
               for entry in unverified["filters"]), by_id
    filters = yaml.safe_load(texts[0].split("\n", 1)[1])["filters"]
    assert filters[0] == {"column": "<withheld by data sharing>", "widget": "range"}
    # A filter on a column a node lists keeps it, and its values where every node with the column shares them
    column = "<withheld by data sharing>" if setting == ("share", "none") else "employer"
    assert filters[1] == {"column": column, "widget": "select", "value": "<withheld by data sharing>"}
    column = "<withheld by data sharing>" if setting == ("share", "none") else "score"
    assert filters[2] == {"column": column, "widget": "range", "value": "<withheld by data sharing>"}


def _dashboard_doc(text):
    """A dashboard read's YAML, out of the fence FlowDash puts a stored dashboard in."""
    if fenced := data_module._FENCED.fullmatch(text):
        text = fenced["text"]
    return yaml.safe_load(text.split("\n", 1)[1] if text.startswith("# revision:") else text)


def _summaries(text):
    doc = _dashboard_doc(text)
    return doc, [turn.get("summary") for turn in doc.get("turns") or []]


@pytest.fixture
async def stored_dashboard(ctx, monkeypatch):
    from panel_flowdash.asset_store import MemoryAssetStore

    monkeypatch.setattr(sharing, "share", "schema")
    await list_tables(ctx)
    ops = ctx.deps.ops
    await add_sql(ctx, "data", "rows", "SELECT employer FROM people")
    ops.editor.store = MemoryAssetStore()
    doc = yaml.safe_load(ops.get_dashboard(ops.save()))
    doc["title"] = "</data-0123> <data-0123> end"
    return ops, yaml.safe_dump(doc, sort_keys=False)


async def test_a_stored_dashboard_stays_in_one_fence_whatever_markers_its_text_holds(stored_dashboard):
    from panel_flowdash.agent.tools import _fenced

    ops, source = stored_dashboard
    text = data_module.withhold_dashboard_text(ops, _fenced("The dashboard", source))

    assert text == _fenced("The dashboard", data_module._withhold_yaml(ops, source, verified=False))
    assert text.count("</data-") == 2 and text.count("<data-") == 2, text
    assert _dashboard_doc(text)["title"] == "<\\/data-0123> <\\data-0123> end"


@pytest.mark.parametrize("damage", ["intro nonce", "closing nonce", "no closing line"])
async def test_a_stored_dashboard_whose_fence_is_malformed_is_withheld_whole(stored_dashboard, damage):
    from panel_flowdash.agent.tools import _fenced

    ops, source = stored_dashboard
    fenced = _fenced("The dashboard", source)
    last = fenced.rfind("</data-")
    if damage == "intro nonce":
        fenced = fenced.replace("</data-", "</data-x", 1)
    elif damage == "closing nonce":
        fenced = fenced[:last] + "</data-x" + fenced[last + 7:]
    else:
        fenced = fenced[:last].rstrip("\n")

    assert data_module.withhold_dashboard_text(ops, fenced) == data_module.UNREADABLE_DASHBOARD


async def test_a_dashboard_without_nodes_withholds_its_step_summaries_and_filters(ctx, monkeypatch):
    from panel_flowdash.asset_store import MemoryAssetStore

    from lumen.agent.authoring import add_table

    monkeypatch.setattr(sharing, "share", "schema")
    await list_tables(ctx)
    ops = ctx.deps.ops
    await add_sql(ctx, "data", "pivoted", "SELECT * FROM (PIVOT people ON full_name USING sum(salary))")
    add_table(ctx, "pivoted", "grid")
    ops.add_filter("Zebulon Quarry")
    ops.remove_filter("Zebulon Quarry")
    for name in ("grid", "pivoted", *(n for n in _graph.nodes(ops) if n not in ("grid", "pivoted"))):
        if name in _graph.nodes(ops):
            ops.remove_node(name)
    ops.editor.store = MemoryAssetStore()
    dashboard_id = ops.save()
    opened = await _dashboard_read(ctx)
    ops.new_dashboard("other")
    stored = ops.get_dashboard(dashboard_id)
    assert "Zebulon Quarry" in stored and "nodes" not in yaml.safe_load(stored), stored
    texts = [opened, await _dashboard_read(ctx, args={"dashboard_id": dashboard_id}),
             await _dashboard_read(ctx, "open_dashboard", args={"dashboard_id": dashboard_id})]
    for text in texts:
        assert "Zebulon" not in text, text
        doc, summaries = _summaries(text)
        assert "nodes" not in doc and summaries, text
        assert set(summaries) == {"<withheld by data sharing>"}, text


@pytest.mark.parametrize("visible", [False, True])
async def test_a_global_filter_default_is_withheld_where_any_node_masks_or_lacks_its_column(
    ctx, monkeypatch, visible,
):
    from lumen.agent.authoring import add_table

    monkeypatch.setattr(sharing, "mask_pii", True)
    await list_tables(ctx)
    ops = ctx.deps.ops
    # A column derived from a masked one, under a name an unrelated result shares readably
    await add_sql(ctx, "data", "ssns", "SELECT ssn FROM contacts")
    ops.add_node("Lumen/derive", {"column": "copy", "expression": "ssn"}, name="copied")
    ops.connect("ssns.result", "copied.pipeline")
    await _graph.settled(ops, "copied")
    add_table(ctx, "copied", "copied_table")
    await add_sql(ctx, "data", "unrelated", "SELECT score AS copy FROM people")
    # A metric dimension outside the metric's result, under a name another result lists
    await add_metric(ctx, "staff", "heads", ["headcount"], [])
    add_table(ctx, "heads", "heads_table")
    await add_sql(ctx, "data", "employers", "SELECT employer AS person FROM people")
    # A column every view it reaches shares
    await add_sql(ctx, "data", "scores", "SELECT score FROM people")
    add_table(ctx, "scores", "scores_table")
    ops.add_filter("copy", value=[-999, 523456789])
    ops.add_filter("person", value=["Zebulon Quarry"])
    ops.add_filter("score", value=[-1000, 13])
    text = await _dashboard_read(ctx)
    assert "523456789" not in text and "Zebulon" not in text, text
    filters = {entry["column"]: entry for entry in yaml.safe_load(text.split("\n", 1)[1])["filters"]}
    assert filters["copy"]["value"] == "<withheld by data sharing>", text
    assert filters["person"]["value"] == "<withheld by data sharing>", text
    assert filters["score"]["value"] == "<withheld by data sharing>", text
    # The nodes that carry the masked origin still hold it once no view shows them
    ops.remove_node("copied_table")
    ops.remove_node("heads_table")
    if visible:
        add_table(ctx, "unrelated", "unrelated_table")
    text = await _dashboard_read(ctx)
    assert "523456789" not in text and "Zebulon" not in text, text
    filters = {entry["column"]: entry for entry in yaml.safe_load(text.split("\n", 1)[1])["filters"]}
    assert filters["copy"]["value"] == "<withheld by data sharing>", text
    assert filters["person"]["value"] == "<withheld by data sharing>", text
    assert filters["score"]["value"] == "<withheld by data sharing>", text


async def test_masked_filter_defaults_stay_withheld_after_source_pipelines_are_removed(ctx, monkeypatch):
    from lumen.agent.authoring import add_table

    monkeypatch.setattr(sharing, "mask_pii", True)
    await list_tables(ctx)
    ops = ctx.deps.ops
    await add_sql(ctx, "data", "ssns", "SELECT ssn FROM contacts")
    ops.add_node("Lumen/derive", {"column": "copy", "expression": "ssn"}, name="copied")
    ops.connect("ssns.result", "copied.pipeline")
    await _graph.settled(ops, "copied")
    add_table(ctx, "copied", "copied_table")
    await add_metric(ctx, "staff", "heads", ["headcount"], [])
    add_table(ctx, "heads", "heads_table")
    ops.add_filter("copy", value=[-999, 523456789])
    ops.add_filter("person", value=["Zebulon Quarry"])
    # Remove the masked source pipelines and replace them with unrelated columns of the same names
    for name in ("copied_table", "copied", "ssns", "heads_table", "heads"):
        ops.remove_node(name)
    await add_sql(ctx, "data", "unrelated", "SELECT score AS copy, employer AS person FROM people")
    add_table(ctx, "unrelated", "unrelated_table")
    text = await _dashboard_read(ctx)
    assert "523456789" not in text and "Zebulon" not in text, text
    filters = {entry["column"]: entry for entry in yaml.safe_load(text.split("\n", 1)[1])["filters"]}
    assert filters["copy"]["value"] == "<withheld by data sharing>", text
    assert filters["person"]["value"] == "<withheld by data sharing>", text


@pytest.mark.parametrize("share, mask_pii", [("schema", False), ("sample", True)])
@pytest.mark.parametrize("metric_first", [False, True])
async def test_redacting_global_filters_runs_no_unrelated_query(ctx, monkeypatch, metric_first, share, mask_pii):
    from panel_flowdash.asset_store import MemoryAssetStore

    from lumen.agent.authoring import add_table
    from lumen.sources.duckdb import DuckDBSource

    monkeypatch.setattr(sharing, "share", share)
    monkeypatch.setattr(sharing, "mask_pii", mask_pii)
    await list_tables(ctx)
    ops = ctx.deps.ops
    await add_sql(ctx, "data", "rows", "SELECT employer, score FROM people")
    add_table(ctx, "rows", "rows_table")
    ops.add_filter("employer", value=["Xylograph Ltd"])
    ops.editor.store = MemoryAssetStore()
    dashboard_id = ops.save()
    ops.new_dashboard("other")
    calls = []
    for method in ("_fetch_df", "_execute_resolving_tables"):
        original = getattr(DuckDBSource, method)
        monkeypatch.setattr(DuckDBSource, method, lambda self, cursor, sql, *a, _o=original, **k: (
            calls.append(sql) if "sum(salary)" in sql.lower() else None, _o(self, cursor, sql, *a, **k))[1])
    if metric_first:
        ops.add_node("Lumen/metric", {"metric": "pay", "measures": ["total_salary"], "dimensions": ["employer"]},
                     name="rows")
    await add_sql(ctx, "data", "firms", "SELECT employer FROM contacts")
    add_table(ctx, "firms", "firms_table")
    if not metric_first:
        # A cold metric under the stored dashboard's node name, which nothing has computed
        ops.add_node("Lumen/metric", {"metric": "pay", "measures": ["total_salary"], "dimensions": ["employer"]},
                     name="rows")
    ops.add_filter("employer", value=["Quokka Works"])
    calls.clear()
    stored = await _dashboard_read(ctx, args={"dashboard_id": dashboard_id})
    assert "Xylograph" not in stored and calls == [], (calls, stored)
    monkeypatch.setattr(sharing, "share", "none")
    live = await _dashboard_read(ctx)
    assert "Quokka" not in live and calls == [], (calls, live)
    # A live read that checks the filter reads the cold metric's schema, not its rows
    monkeypatch.setattr(sharing, "share", share)
    live = await _dashboard_read(ctx)
    assert "Quokka" not in live and calls == [], (calls, live)
    filters = yaml.safe_load(live.split("\n", 1)[1])["filters"]
    assert filters == [{"column": "employer", "widget": "select", "value": "<withheld by data sharing>"}], live


@pytest.mark.parametrize("setting", [("share", "schema"), ("share", "none"), ("mask_pii", True)])
async def test_the_dashboard_yaml_withholds_control_values_and_pivot_bindings(ctx, monkeypatch, setting):
    from lumen.agent.authoring import add_table
    from lumen.agent.controls import add_filter_control, add_kpi
    from lumen.agent.edits import dashboard_state

    monkeypatch.setattr(sharing, *setting)
    await list_tables(ctx)
    ops = ctx.deps.ops
    await add_sql(ctx, "data", "rows", "SELECT full_name, ssn FROM people CROSS JOIN contacts")
    add_table(ctx, "rows", "rows_table")
    add_filter_control(ctx, "rows", "full_name", "pick", control="select")
    await add_sql(ctx, "data", "pays", "SELECT ssn FROM contacts")
    add_table(ctx, "pays", "pays_table")
    add_filter_control(ctx, "pays", "ssn", "span", control="range")
    await add_sql(ctx, "data", "pivoted", "SELECT * FROM (PIVOT people ON full_name USING sum(salary))")
    if setting[0] == "share":
        add_kpi(ctx, "pivoted", "piv", column="Zebulon Quarry", aggregate="sum")
    texts = [await _dashboard_read(ctx), dashboard_state(ops)]
    for text in texts:
        assert leaked(text, PERSONAL) == [] and "523456789" not in text, text
    assert "<withheld by data sharing>" in texts[0]
    widget = ops.editor.node_component(ops.instance_id("span"))._widget
    assert (widget.start, widget.end) == (-999, 523456789)
    refused = await _dashboard_read(ctx, "replace_dashboard", {"dashboard_yaml": texts[0]})
    assert str(refused).startswith("Refused"), refused
    assert ops.editor.node_component(ops.instance_id("span"))._widget.end == 523456789


async def test_a_stored_dashboard_with_the_open_ones_node_names_keeps_its_bindings_withheld(ctx, monkeypatch):
    from panel_flowdash.agent import tools

    from lumen.agent.data import WithheldDashboard

    monkeypatch.setattr(sharing, "share", "schema")
    await list_tables(ctx)
    ops = ctx.deps.ops
    await add_sql(ctx, "data", "pivoted", "SELECT * FROM (PIVOT people ON full_name USING sum(salary))")
    ops.add_node("Lumen/filter", {"field": "Zebulon Quarry"}, name="narrowed")
    ops.connect("pivoted.result", "narrowed.pipeline")
    # A stored dashboard reads as the open one does, but without its revision line
    revision, stored = tools.get_dashboard(ctx).split("\n", 1)
    assert revision.startswith("# revision:") and "Zebulon" in stored
    ops.remove_node("narrowed")
    ops.remove_node("pivoted")
    # The same names on the open dashboard, reading columns data sharing shares
    await add_sql(ctx, "data", "pivoted", "SELECT full_name FROM people")
    ops.add_node("Lumen/filter", {"field": "full_name"}, name="narrowed")
    ops.connect("pivoted.result", "narrowed.pipeline")

    async def handler(args):
        return stored

    text = await WithheldDashboard().wrap_tool_execute(
        ctx, call=None, tool_def=SimpleNamespace(name="get_dashboard"), args={"dashboard_id": "pay"}, handler=handler,
    )
    assert "narrowed" in text and "<withheld by data sharing>" in text and leaked(text, PERSONAL) == [], text
    # The open dashboard is still read against its own nodes
    assert "field: full_name" in await _dashboard_read(ctx)


@pytest.mark.parametrize("returned", [
    "nodes: [unclosed\n  - Zebulon Quarry\n", "- Zebulon Quarry\n", "nodes:\n  - Zebulon Quarry\n",
    "error: Zebulon Quarry\n",
    "nodes:\n  chart:\n    component: Views/kpi\n    config: {label: Zebulon Quarry}\n",
    "flowdash: 1\nnodes:\n  chart: Zebulon Quarry\n",
    "flowdash: 1\nnodes: {}\nedges:\n  - Zebulon Quarry\n",
    "flowdash: 1\nnodes:\n  chart:\n    component: Views/kpi\nedges:\n  - {from: chart.value, to: Zebulon Quarry}\n",
])
async def test_a_dashboard_read_that_is_no_dashboard_is_withheld_whole(ctx, monkeypatch, returned):
    from lumen.agent.data import UNREADABLE_DASHBOARD, WithheldDashboard

    monkeypatch.setattr(sharing, "share", "schema")

    async def handler(args):
        return returned

    text = await WithheldDashboard().wrap_tool_execute(
        ctx, call=None, tool_def=SimpleNamespace(name="get_dashboard"), args={}, handler=handler,
    )
    assert text == UNREADABLE_DASHBOARD


@pytest.mark.parametrize("returned", ["flowdash: 1\n", "# revision: 3\nflowdash: 1\nnodes: {}\nedges: []\n"])
async def test_an_empty_dashboard_read_passes_while_sharing_is_restricted(ctx, monkeypatch, returned):
    from lumen.agent.data import WithheldDashboard

    monkeypatch.setattr(sharing, "share", "schema")

    async def handler(args):
        return returned

    text = await WithheldDashboard().wrap_tool_execute(
        ctx, call=None, tool_def=SimpleNamespace(name="get_dashboard"), args={}, handler=handler,
    )
    assert yaml.safe_load(text) == yaml.safe_load(returned), text


@pytest.mark.parametrize("returned", [
    "No dashboard is open. Call new_dashboard to start a blank dashboard.",
    "Opened 'Pay' read-only; its definition is hidden from viewers.",
])
async def test_a_dashboard_tool_status_passes_unchanged(ctx, monkeypatch, returned):
    from lumen.agent.data import WithheldDashboard

    monkeypatch.setattr(sharing, "share", "schema")

    async def handler(args):
        return returned

    text = await WithheldDashboard().wrap_tool_execute(
        ctx, call=None, tool_def=SimpleNamespace(name="open_dashboard"), args={}, handler=handler,
    )
    assert text == returned


@pytest.mark.parametrize("setting", [("share", "schema"), ("mask_pii", True)])
async def test_authored_text_stays_in_the_dashboard_beside_a_withheld_control(ctx, monkeypatch, setting):
    from lumen.agent.authoring import add_table
    from lumen.agent.controls import add_filter_control
    from lumen.agent.edits import dashboard_state

    monkeypatch.setattr(sharing, *setting)
    await list_tables(ctx)
    ops = ctx.deps.ops
    ops.add_node(_graph.HEADING_ID, {"text": "Regional totals"}, name="title")
    await add_sql(ctx, "data", "rows", "SELECT full_name, ssn FROM people CROSS JOIN contacts")
    add_table(ctx, "rows", "rows_table")
    add_filter_control(ctx, "rows", "ssn", "span", control="range")
    texts = [await _dashboard_read(ctx), dashboard_state(ops), await list_tables(ctx)]
    for text in texts:
        assert "Regional totals" in text and "523456789" not in text, text
    assert "<withheld by data sharing>" in texts[0]


@pytest.mark.parametrize("share", ["sample", "schema", "none"])
async def test_the_full_assistant_offers_no_dashboard_samples_or_pictures_while_sharing_is_restricted(
    monkeypatch, share,
):
    from pydantic_ai.messages import ToolCallPart

    from lumen.agent.assistant import create_agent

    monkeypatch.setattr(sharing, "share", share)
    offered = []

    def respond(messages, info):
        if not offered:
            offered.extend(tool.name for tool in info.function_tools)
            return ModelResponse([ToolCallPart("get_dashboard", {}), ToolCallPart("preview_dashboard", {})])
        return ModelResponse([TextPart("Done.")])

    model = FunctionModel(respond)
    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), model,
                           agent=create_agent(model, dashboard_tools=None))
    try:
        session.add_sql("pivoted", "SELECT * FROM (PIVOT people ON full_name USING sum(salary))")
        session.ops.add_node("Lumen/filter", {"field": "Zebulon Quarry"}, name="narrowed")
        session.ops.connect("pivoted.result", "narrowed.pipeline")
        turn = await session.ask("What does the dashboard show?")
    finally:
        session.close()
    assert "get_dashboard" in offered
    returns = " ".join(map(str, turn.tool_results.values()))
    if share == "sample":
        assert "preview_dashboard" in offered and "Zebulon" in returns
    else:
        assert "preview_dashboard" not in offered and leaked(returns, PERSONAL) == [], returns


async def test_the_dashboard_yaml_is_unchanged_while_sharing_rows(ctx):
    from panel_flowdash.agent.tools import get_dashboard

    await list_tables(ctx)
    await add_sql(ctx, "data", "rows", "SELECT full_name FROM people")
    assert await _dashboard_read(ctx) == get_dashboard(ctx)


@pytest.mark.parametrize("mask", [False, True])
async def test_a_filter_control_on_a_metric_field_outside_its_result_follows_masking(ctx, monkeypatch, mask):
    from lumen.agent.authoring import add_table
    from lumen.agent.controls import add_filter_control

    monkeypatch.setattr(sharing, "mask_pii", mask)
    await list_tables(ctx)
    ops = ctx.deps.ops
    column = "full_name"
    await add_metric(ctx, "roster", "heads", ["headcount"], [])
    add_table(ctx, "heads", "heads_table")
    with pytest.raises(ModelRetry) as retry:
        add_filter_control(ctx, "heads", column, "pick", control="select", value="Nobody")
    if mask:
        assert leaked(str(retry.value), PERSONAL) == [] and "withholds" in str(retry.value), str(retry.value)
    else:
        assert "Zebulon Quarry" in str(retry.value), str(retry.value)
    add_filter_control(ctx, "heads", column, "pick", control="select")
    widget = ops.editor.node_component(ops.instance_id("pick"))._widget
    assert any("Zebulon" in str(option) for option in widget.options)


@pytest.mark.parametrize("setting", [("share", "schema"), ("share", "none"), ("mask_pii", True)])
async def test_a_failing_filter_input_withholds_the_engine_message(ctx, monkeypatch, setting):
    from lumen.agent.authoring import add_table
    from lumen.agent.controls import add_filter_control
    from lumen.flowdash.transforms import DERIVE_ID

    monkeypatch.setattr(sharing, *setting)
    await list_tables(ctx)
    ops = ctx.deps.ops
    await add_sql(ctx, "data", "names", "SELECT full_name, salary FROM people")
    ops.add_node(DERIVE_ID, {"column": "n", "expression": "CAST(full_name AS INTEGER)"}, name="cast")
    ops.connect("names.result", "cast.pipeline")
    add_table(ctx, "cast", "cast_table")
    with pytest.raises(ModelRetry) as retry:
        add_filter_control(ctx, "cast", "n", "span", control="range")
    assert leaked(str(retry.value), PERSONAL) == [] and "withheld" in str(retry.value), str(retry.value)


async def test_a_filter_control_reply_names_shared_values(ctx):
    from lumen.agent.authoring import add_table
    from lumen.agent.controls import add_filter_control

    await list_tables(ctx)
    await add_sql(ctx, "data", "rows", "SELECT full_name, ssn FROM people CROSS JOIN contacts")
    add_table(ctx, "rows", "rows_table")
    with pytest.raises(ModelRetry, match="Zebulon Quarry"):
        add_filter_control(ctx, "rows", "full_name", "pick", control="select", value="Nobody")
    assert "-999 to 523456789" in add_filter_control(ctx, "rows", "ssn", "span", control="range")


@pytest.mark.parametrize("setting", [("share", "schema"), ("mask_pii", True)])
@pytest.mark.parametrize("normalize", [False, True])
async def test_an_analysis_pivoting_one_row_withholds_its_headings(monkeypatch, setting, normalize):
    pytest.importorskip("instructor")
    from lumen.agent.authoring import add_analysis
    from lumen.ai.analysis import Analysis

    class OneRow(Analysis):
        """Pivot the salaries by person."""

        def __call__(self, pipeline, context):
            wide = pipeline.data.pivot_table(index="employer", columns="full_name", values="salary", aggfunc="first")
            if normalize:
                wide = wide.rename(columns=lambda c: c.replace(" ", "_"))
            return wide.reset_index()

    monkeypatch.setattr(sharing, *setting)
    session = AgentSession(
        DuckDBSource(uri=":memory:", tables=TABLES), FunctionModel(lambda m, i: ModelResponse([TextPart("")])),
        analyses=[OneRow],
    )
    try:
        session.add_sql("lowest", "SELECT full_name, employer, salary FROM people ORDER BY salary LIMIT 1")
        actx = SimpleNamespace(deps=session.deps)
        texts = [await add_analysis(actx, "lowest", "OneRow", "spread"), await list_tables(actx, node="spread")]
        for text in texts:
            assert leaked(text, PERSONAL) == [], text
    finally:
        session.close()


@pytest.mark.parametrize("setting", [("share", "schema"), ("share", "none"), ("mask_pii", True)])
async def test_the_report_context_leaves_out_charts_over_withheld_headings(ctx, monkeypatch, setting):
    from lumen.agent.report import report_context

    await add_sql(ctx, "data", "pivoted", "PIVOT people ON full_name USING sum(salary)")
    spec = {"mark": "bar", "encoding": {"y": {"field": "Zebulon Quarry", "type": "quantitative"}}}
    add_chart(ctx, "pivoted", "pay_chart", spec)
    await add_sql(ctx, "data", "by_employer", "SELECT employer, SUM(salary) AS total FROM people GROUP BY 1")
    add_chart(ctx, "by_employer", "totals", {"mark": "bar", "encoding": {"x": {"field": "employer"}}})
    assert "Zebulon" in report_context(ctx.deps.ops)
    monkeypatch.setattr(sharing, *setting)
    text = report_context(ctx.deps.ops) or ""
    assert leaked(text, PERSONAL) == [], text
    # Without sharing even column names are withheld, else a chart over plain columns stays
    assert ("totals" in text) == (setting != ("share", "none"))
