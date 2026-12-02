import pytest

pytest.importorskip("duckdb")

from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RequestUsage

from lumen.agent import AgentSession, answer_parts, read_turn
from lumen.agent.evals import snapshot
from lumen.agent.headless import node_pipeline, turn_usage
from lumen.sources.duckdb import DuckDBSource
from lumen.views.base import VegaLiteView

TABLES = {"orders": "SELECT * FROM (VALUES ('north', 10), ('south', 20), ('north', 5)) AS t(region, amount)"}

BY_REGION = "SELECT region, SUM(amount) AS total FROM orders GROUP BY region ORDER BY region"

SPEC = {"mark": "bar", "encoding": {"x": {"field": "region", "type": "nominal"},
                                    "y": {"field": "total", "type": "quantitative"}}}


def scripted(*responses):
    responses = iter(responses)
    return FunctionModel(lambda messages, info: ModelResponse(parts=list(next(responses))), model_name="scripted")


def session_of(*responses):
    return AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), scripted(*responses))


CHART_TURN = (
    [ToolCallPart("describe_table", {"table": "orders"}, tool_call_id="describe")],
    [ToolCallPart("add_sql", {"source": "data", "name": "by_region", "sql": BY_REGION}, tool_call_id="sql")],
    [ToolCallPart("add_chart", {"data": "by_region", "name": "totals", "spec": SPEC}, tool_call_id="chart")],
    [TextPart("North 15, south 20.")],
)


async def test_read_turn_finds_the_answer_node_its_sql_rows_and_chart():
    session = session_of(*CHART_TURN)
    try:
        reading = read_turn(session, await session.ask("Totals by region?"))
    finally:
        session.close()
    assert (reading.data, reading.charts) == ("by_region", ["totals"])
    assert "SUM(amount) AS total FROM orders GROUP BY region" in " ".join(reading.sql.split())
    assert reading.frame.to_dict("records") == [{"region": "north", "total": 15}, {"region": "south", "total": 20}]
    assert reading.specs[0]["mark"] == "bar" and reading.errors == []


async def test_answer_parts_survive_closing_the_session():
    session = session_of(*CHART_TURN)
    try:
        turn = await session.ask("Totals by region?")
        parts = answer_parts(session, turn)
        live = node_pipeline(session.ops, "by_region")
    finally:
        session.close()

    assert (parts.status, parts.error, parts.value) == ("success", "", "North 15, south 20.")
    assert "SUM(amount) AS total FROM orders GROUP BY region" in " ".join(parts.sql.split())
    assert parts.pipeline is not live
    assert parts.pipeline.data.to_dict("records") == [{"region": "north", "total": 15}, {"region": "south", "total": 20}]
    assert parts.spec["mark"] == "bar" and parts.spec["encoding"] == SPEC["encoding"]
    assert isinstance(parts.view, VegaLiteView) and parts.view.pipeline is parts.pipeline
    assert parts.view.spec == parts.spec and parts.view.spec is not parts.spec
    assert parts.view.get_data().to_dict("records") == parts.pipeline.data.to_dict("records")


async def test_answer_parts_give_the_turns_usage_and_tool_calls_as_steps():
    session = session_of(*CHART_TURN)
    try:
        turn = await session.ask("Totals by region?")
        parts = answer_parts(session, turn)
    finally:
        session.close()

    assert len(parts.usage.records) == 4
    assert parts.usage.input_tokens == sum(r.usage.input_tokens for r in turn.responses) > 0
    assert parts.usage.output_tokens == sum(r.usage.output_tokens for r in turn.responses)
    assert {record.model for record in parts.usage.records} == {"scripted"}
    assert parts.usage.cost_usd is None
    assert [(step.tool, step.status) for step in parts.steps] == [
        ("describe_table", "success"), ("add_sql", "success"), ("add_chart", "success"),
    ]
    assert parts.steps[1].arguments["name"] == "by_region"
    assert parts.steps[1].result == turn.tool_results["sql"]


async def test_a_tool_call_the_model_must_retry_is_an_error_step():
    session = session_of(
        [ToolCallPart("no_such_tool", {}, tool_call_id="bad")],
        [TextPart("I could not do that.")],
    )
    try:
        parts = answer_parts(session, await session.ask("Anything?"))
    finally:
        session.close()
    (step,) = parts.steps
    assert (step.tool, step.status) == ("no_such_tool", "error")
    assert "no_such_tool" in step.result


async def test_a_turn_that_only_answers_in_text_has_no_pipeline_or_view():
    session = session_of([TextPart("There are two regions.")])
    try:
        parts = answer_parts(session, await session.ask("How many regions?"))
    finally:
        session.close()
    assert (parts.status, parts.value) == ("success", "There are two regions.")
    assert (parts.sql, parts.pipeline, parts.spec, parts.view, parts.steps) == (None, None, None, None, [])
    assert len(parts.usage.records) == 1


async def test_a_turn_whose_run_fails_is_an_error():
    def fail(messages, info):
        raise RuntimeError("model down")

    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), FunctionModel(fail))
    try:
        parts = answer_parts(session, await session.ask("Totals?"))
    finally:
        session.close()
    assert parts.status == "error" and "model down" in parts.error
    assert parts.pipeline is None and parts.value == ""


async def test_the_eval_snapshot_reads_the_turn_as_read_turn_does():
    session = session_of(*CHART_TURN)
    try:
        turn = await session.ask("Totals by region?")
        reading, snap = read_turn(session, turn), snapshot(session, turn, first=True)
    finally:
        session.close()
    assert snap.sql == reading.sql and snap.rows == [["north", 15], ["south", 20]]
    assert snap.chart_marks == ["bar"] and snap.task_errors == reading.errors == []
    assert [call.name for call in snap.tool_calls] == ["describe_table", "add_sql", "add_chart"]


def test_turn_usage_prices_a_model_genai_prices_knows():
    responses = [ModelResponse(parts=[TextPart("x")], model_name="gpt-4o", provider_name="openai",
                               usage=RequestUsage(input_tokens=1000, output_tokens=100, cache_read_tokens=200))]
    usage = turn_usage(responses)
    (record,) = usage.records
    assert (record.model, record.input_tokens, record.output_tokens, record.cached_tokens) == ("gpt-4o", 1000, 100, 200)
    assert record.cost_usd is not None and record.cost_usd > 0
