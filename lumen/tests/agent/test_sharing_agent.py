"""
The agent's tools keep row values out of what the model reads when the
sharing level or personal-data masking says so, and send queries the SQL
review flags back once.
"""
from types import SimpleNamespace

import pytest

pytest.importorskip("duckdb")

from pydantic_ai import ModelRetry
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from lumen.agent import AgentSession
from lumen.agent.authoring import CheckedConfig, add_metric, add_sql
from lumen.agent.data import check_data, list_tables, run_sql
from lumen.data.sharing import MASK, sharing
from lumen.flowdash.metrics import read_metrics
from lumen.flowdash.project import parse_project
from lumen.sources.duckdb import DuckDBSource

TABLES = {
    "people": (
        "SELECT * FROM (VALUES ('Zebulon Quarry', 'zebulon@quarry.example', 'Xylograph Ltd', 7331, -999), "
        "('Ottilie Vane', 'ottilie@vane.example', 'Xylograph Ltd', 8642, 12), "
        "('Barnaby Fitch', 'barnaby@fitch.example', 'Quokka Works', 9753, 14)) "
        "AS t(full_name, email, employer, salary, score)"
    ),
    "air": "SELECT * FROM (VALUES (1, 290.5), (2, 301.25)) AS t(id, air)",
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
"""

# Strings and numbers that only reach the model as row values
VALUES = ["Zebulon", "Ottilie", "Barnaby", "quarry.example", "Xylograph", "Quokka", "7331", "8642", "9753",
          "16395", "-999"]
PERSONAL = ["Zebulon", "Ottilie", "Barnaby", "quarry.example", "vane.example"]


class GridSource(DuckDBSource):
    """A DuckDB source that knows its columns' CF units, as a gridded source does."""

    def column_units(self, table):
        return {"air": "K"} if table == "air" else {}


@pytest.fixture
def session():
    metrics = read_metrics(parse_project(PROJECT, "flowdash.yaml"))
    session = AgentSession(
        GridSource(uri=":memory:", tables=TABLES), FunctionModel(lambda m, i: ModelResponse([TextPart("")])),
        metrics=metrics,
    )
    yield session
    session.close()


@pytest.fixture
def ctx(session):
    return SimpleNamespace(deps=session.deps)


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
    assert text.startswith("3 rows x 5 columns")
    if share == "none":
        assert "salary" not in text and "Columns" not in text
    else:
        assert "salary: int" in text and "full_name: str" in text


async def test_masking_masks_the_personal_columns_on_every_tool_path(ctx, monkeypatch):
    monkeypatch.setattr(sharing, "mask_pii", True)
    for tool, text in (await tool_returns(ctx)).items():
        assert leaked(text, PERSONAL) == [], (tool, text)
        if tool not in ("add_metric", "check_data", "run_sql_aggregate"):
            assert MASK in text and "look like personal data" in text, tool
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
