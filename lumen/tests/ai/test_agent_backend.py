import gc

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pydantic_ai")

import pydantic

from pydantic_ai.messages import (
    ModelResponse, TextPart, ToolCallPart, UserPromptPart,
)
from pydantic_ai.models.function import FunctionModel

import lumen.ai.answer as answer_module

from lumen.ai._agent_backend import AgentBackend, Conversation
from lumen.ai.answer import aask, chat, configure
from lumen.sources.duckdb import DuckDBSource
from lumen.views.base import VegaLiteView

TABLES = {"orders": "SELECT * FROM (VALUES ('north', 10), ('south', 20), ('north', 5)) AS t(region, amount)"}

BY_REGION = "SELECT region, SUM(amount) AS total FROM orders GROUP BY region ORDER BY region"

TOTAL = "SELECT SUM(amount) AS total FROM orders"

SPEC = {"mark": "bar", "encoding": {"x": {"field": "region", "type": "nominal"},
                                    "y": {"field": "total", "type": "quantitative"}}}

DESCRIBE = [ToolCallPart("describe_table", {"table": "orders"}, tool_call_id="describe")]

CHART_TURN = [
    DESCRIBE,
    [ToolCallPart("add_sql", {"source": "data", "name": "by_region", "sql": BY_REGION}, tool_call_id="sql")],
    [ToolCallPart("add_chart", {"data": "by_region", "name": "totals", "spec": SPEC}, tool_call_id="chart")],
    [TextPart("North 15, south 20.")],
]


@pytest.fixture(autouse=True)
def fresh_settings(monkeypatch):
    monkeypatch.setattr(answer_module, "_settings", {"agents": None, "llm": None, "backend": None, "cache": False})
    monkeypatch.delenv("LUMEN_AI_BACKEND", raising=False)


@pytest.fixture
def source():
    return DuckDBSource(uri=":memory:", tables=TABLES)


class Scripted:
    """A FunctionModel answering with the given responses in turn, keeping the prompts it was sent."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.prompts: list[str] = []
        self.model = FunctionModel(self.respond, model_name="scripted")

    def respond(self, messages, info):
        last = messages[-1]
        # The agent adds the dashboard as it is now to each prompt as a part of its own
        self.prompts += [
            part.content for part in last.parts
            if isinstance(part, UserPromptPart) and not part.content.startswith("[Dashboard now]")
        ]
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        if callable(response):
            response = response(info)
        return ModelResponse(parts=list(response))


async def test_an_agent_answer_has_the_data_chart_usage_and_steps(source):
    model = Scripted(*CHART_TURN)
    configure(llm=model.model)
    answer = await aask(source, "Totals by region?")

    assert (answer.status, answer.error, answer.value) == ("success", "", "North 15, south 20.")
    assert "GROUP BY region" in " ".join(answer.sql.split())
    assert answer.pipeline.data.to_dict("records") == [{"region": "north", "total": 15}, {"region": "south", "total": 20}]
    assert answer.spec["mark"] == "bar" and isinstance(answer.view, VegaLiteView)
    assert answer.plan is None and isinstance(answer._backend, AgentBackend)
    assert len(answer.usage.records) == 4 and answer.usage.input_tokens > 0
    assert [(step.title, step.actor, step.status) for step in answer.trace] == [
        ("describe_table", "Agent", "success"), ("add_sql", "Agent", "success"), ("add_chart", "Agent", "success"),
    ]
    assert answer.trace[1].sql == BY_REGION
    assert "add_sql" in answer._steps_text and "not run" not in answer._steps_text
    assert model.prompts == ["Totals by region?"]


async def test_the_answer_keeps_its_pipeline_and_chart_once_the_session_closes(source):
    configure(llm=Scripted(*CHART_TURN).model)
    answer = await aask(source, "Totals by region?")
    conversation = answer._context
    conversation.close()

    assert answer.pipeline.data.to_dict("records") == [{"region": "north", "total": 15}, {"region": "south", "total": 20}]
    assert answer.view.get_data().to_dict("records") == answer.pipeline.data.to_dict("records")
    assert answer.view.pipeline is answer.pipeline


def test_the_session_closes_once_nothing_holds_its_conversation(source, monkeypatch):
    closed = []
    conversation = Conversation(type("Session", (), {"close": lambda self: closed.append(True)})())
    del conversation
    gc.collect()
    assert closed == [True]


async def test_a_failed_run_is_an_error_answer(source):
    configure(llm=Scripted(RuntimeError("provider down")).model)
    answer = await aask(source, "Totals?")
    assert answer.status == "error" and "provider down" in answer.error
    assert answer.value == "Lumen could not answer 'Totals?'."


async def test_a_chat_keeps_one_session_and_sends_only_the_new_question(source):
    model = Scripted(
        DESCRIBE,
        [ToolCallPart("add_sql", {"source": "data", "name": "total", "sql": TOTAL}, tool_call_id="t")],
        [TextPart("35 in all.")],
        [ToolCallPart("add_sql", {"source": "data", "name": "by_region", "sql": BY_REGION}, tool_call_id="r")],
        [TextPart("North 15, south 20.")],
    )
    conversation = chat(source, llm=model.model)
    first = await conversation.aask("What is the total?")
    second = await conversation.aask("And by region?")

    assert (first.value, second.value) == ("35 in all.", "North 15, south 20.")
    assert first._context is second._context
    assert model.prompts == ["What is the total?", "And by region?"]
    assert second.pipeline.data.to_dict("records")[0] == {"region": "north", "total": 15}
    assert first.pipeline.data.to_dict("records") == [{"total": 35}]


async def test_refine_is_a_follow_up_turn_and_leaves_the_answer_as_it_was(source):
    red = {**SPEC, "mark": {"type": "bar", "color": "red"}}
    model = Scripted(
        *CHART_TURN,
        [ToolCallPart("add_chart", {"data": "by_region", "name": "totals", "spec": red}, tool_call_id="red")],
        [TextPart("Made the bars red.")],
    )
    configure(llm=model.model)
    answer = await aask(source, "Totals by region?")
    refined = await answer.arefine("Make the bars red")

    assert model.prompts == ["Totals by region?", "Make the bars red"]
    assert refined is not answer and refined._context is answer._context
    assert answer.spec["mark"] == "bar"
    assert refined.spec["mark"] == {"type": "bar", "color": "red"} and refined.question == "Totals by region?"
    assert refined.pipeline.data.to_dict("records") == answer.pipeline.data.to_dict("records")


async def test_refining_a_failed_answer_raises(source):
    configure(llm=Scripted(RuntimeError("down")).model)
    answer = await aask(source, "Totals?")
    with pytest.raises(ValueError, match="failed"):
        await answer.arefine("Red")


async def test_returns_reads_a_one_cell_result_without_a_model_call(source):
    model = Scripted(
        DESCRIBE,
        [ToolCallPart("add_sql", {"source": "data", "name": "total", "sql": TOTAL}, tool_call_id="t")],
        [TextPart("35.")],
    )
    configure(llm=model.model)
    answer = await aask(source, "What is the total?", returns=int)
    assert answer.result == 35 and len(answer.usage.records) == 3


class Leader(pydantic.BaseModel):
    region: str
    total: int


async def test_returns_runs_a_structured_agent_when_the_data_is_not_in_shape(source):
    def leader(info):
        (tool,) = info.output_tools
        return [ToolCallPart(tool.name, {"result": {"region": "south", "total": 20}}, tool_call_id="out")]

    model = Scripted(*CHART_TURN, leader)
    configure(llm=model.model)
    answer = await aask(source, "Totals by region?", returns=Leader)

    assert answer.result == Leader(region="south", total=20)
    assert len(answer.usage.records) == 5
    assert "Answer: North 15, south 20." in model.prompts[-1] and "north,15" in model.prompts[-1]


async def test_usage_collects_every_model_call_inside_the_block(source):
    backend = AgentBackend(Scripted(*CHART_TURN).model, source)
    with backend.usage() as usage:
        answer, conversation = await backend.respond("Totals?", [{"role": "user", "content": "Totals?"}])
    conversation.close()
    assert len(usage.records) == 4 and usage.input_tokens == answer.usage.input_tokens


async def test_confirm_is_not_supported_yet(source):
    backend = AgentBackend(Scripted().model, source)
    with pytest.raises(NotImplementedError, match="confirm=True"):
        await backend.respond("Totals?", [{"role": "user", "content": "Totals?"}], confirm=True)


async def test_a_retry_outside_a_chat_starts_a_session_with_the_earlier_turn(source):
    model = Scripted(RuntimeError("down"), [TextPart("Sorry, still 35.")])
    configure(llm=model.model)
    answer = await aask(source, "Total?")
    retried = await answer.aretry("Use SUM")
    assert retried._context is not answer._context
    assert model.prompts[-1].startswith("Earlier in this conversation:")
    assert "User: Total?" in model.prompts[-1] and model.prompts[-1].endswith("Use SUM")


async def test_explore_opens_the_sessions_dashboard_on_explore(source):
    configure(llm=Scripted(*CHART_TURN).model)
    answer = await aask(source, "Totals by region?")
    editor = answer.explore()
    assert editor is answer._context.session.editor
    assert editor.explore and editor.surface == "explore"
    assert "totals" in answer._context.session.graph()


def test_the_fingerprint_follows_the_model_and_the_tables(source):
    from lumen.config import SOURCE_TABLE_SEPARATOR

    a, b = Scripted().model, FunctionModel(lambda m, i: None, model_name="other")
    assert AgentBackend(a, source).fingerprint() == AgentBackend(a, source).fingerprint()
    assert AgentBackend(a, source).fingerprint() != AgentBackend(b, source).fingerprint()
    scoped = AgentBackend(a, source, {f"{source.name}{SOURCE_TABLE_SEPARATOR}orders"})
    assert scoped.fingerprint() != AgentBackend(a, source).fingerprint()
    assert scoped._instructions() == "Answer from the table orders only."
