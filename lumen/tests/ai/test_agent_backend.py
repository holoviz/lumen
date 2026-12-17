import subprocess
import sys

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pydantic_ai")

import pydantic

from pydantic_ai.messages import (
    ModelResponse, TextPart, ToolCallPart, UserPromptPart,
)
from pydantic_ai.models.function import FunctionModel

import lumen.ai.answer as answer_module

from lumen.ai._agent_backend import AgentBackend, AgentState, Conversation
from lumen.ai.answer import aask, chat, configure
from lumen.sources.duckdb import DuckDBSource
from lumen.tests.threads import collect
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
    monkeypatch.setattr(answer_module, "_settings", {"max_rows": 1_000_000, "llm": None, "cache": False})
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
    assert isinstance(answer._backend, AgentBackend)
    assert answer.plan.graph() == [("add_sql", "add_chart", "by_region")]
    assert 's1 -->|"by_region"| s2' in answer.plan.to_mermaid()
    assert list(answer.plan) == answer.trace
    assert all(step.seconds >= 0 and step.result for step in answer.trace)
    assert answer.trace[1].arguments["sql"] == BY_REGION
    assert answer.trace[1].provides == ("by_region",)
    assert "add_chart" in answer.why and BY_REGION in answer.why
    assert len(answer.usage.records) == 4 and answer.usage.input_tokens > 0
    assert [(step.title, step.actor, step.status) for step in answer.trace] == [
        ("describe_table", "Agent", "success"), ("add_sql", "Agent", "success"), ("add_chart", "Agent", "success"),
    ]
    assert answer.trace[1].sql == BY_REGION
    assert "add_sql" in answer._steps_text and "not run" not in answer._steps_text
    assert model.prompts == ["Totals by region?"]


async def test_describing_the_same_table_twice_does_not_create_a_dependency(source):
    model = Scripted(DESCRIBE, [ToolCallPart("describe_table", {"table": "orders"})], [TextPart("Three orders.")])
    answer = await aask(source, "How many orders?", llm=model.model)

    assert [step.requires for step in answer.trace] == [("orders",), ("orders",)]
    assert all(step.status == "success" and not step.provides for step in answer.trace)
    assert answer.plan.graph() == []
    assert "→ orders" not in answer.why


async def test_the_answer_keeps_its_pipeline_and_chart_once_the_session_closes(source):
    configure(llm=Scripted(*CHART_TURN).model)
    answer = await aask(source, "Totals by region?")
    answer._context.conversation.close()

    assert answer.pipeline.data.to_dict("records") == [{"region": "north", "total": 15}, {"region": "south", "total": 20}]
    assert answer.view.get_data().to_dict("records") == answer.pipeline.data.to_dict("records")
    assert answer.view.pipeline is answer.pipeline


def test_the_session_closes_once_nothing_holds_its_conversation(source, monkeypatch):
    closed = []
    conversation = Conversation(type("Session", (), {"close": lambda self: closed.append(True)})())
    del conversation
    assert collect(until=lambda: closed == [True])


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
    assert first._context.conversation is second._context.conversation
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
    assert refined is not answer and refined._context.conversation is answer._context.conversation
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
        answer, state = await backend.respond("Totals?", [{"role": "user", "content": "Totals?"}])
    state.conversation.close()
    assert len(usage.records) == 4 and usage.input_tokens == answer.usage.input_tokens


async def test_confirm_fails_before_the_agent_runs(source):
    model = Scripted()
    with pytest.raises(ValueError, match="confirm=True"):
        await source.aask("Totals?", llm=model.model, confirm=True)
    with pytest.raises(ValueError, match="confirm=True"):
        source.chat(llm=model.model).ask("Totals?", confirm=True)
    assert not model.prompts


def test_notebook_calls_do_not_load_the_classic_stack():
    code = """
import sys
import pandas as pd
from pydantic_ai.models.test import TestModel
import lumen
from lumen.ai import Answer, configure
from lumen.ai.testing import cassette

source = lumen.read({"orders": pd.DataFrame({"amount": [10, 20]})})
configure(llm=TestModel(call_tools=[], custom_output_text="Two rows."))
answer = source.ask("How many?")
assert isinstance(answer, Answer) and answer.value == "Two rows."
assert source.overview(llm=TestModel(custom_output_args={"questions": ["Total?"]})).questions == ["Total?"]
assert source.check("positive", llm=TestModel(custom_output_args={"query": "SELECT * FROM orders WHERE amount < 0"}))
legacy = {"lumen.ai." + name for name in ("_legacy_backend", "agents", "coordinator", "llm", "actor", "ui", "editors")}
assert not legacy.intersection(sys.modules), legacy.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=90)


def test_grid_questions_run_on_the_agent_and_explain_the_chart_limit():
    xr = pytest.importorskip("xarray")
    pytest.importorskip("xarray_sql")
    from lumen import read

    grid = read(xr.Dataset({"temp": ("x", [4., 5.])}, coords={"x": [0, 1]}))
    model = Scripted(
        [ToolCallPart("describe_table", {"table": "temp"})],
        [ToolCallPart("add_sql", {"source": "data", "name": "average", "sql": "SELECT AVG(temp) AS mean FROM temp"})],
        [TextPart("Mean 4.5.")],
    )
    answer = grid.ask("Mean temperature?", llm=model.model)
    assert answer.status == "success" and "Grid charts are not available" in answer.value
    assert answer.pipeline.data.iloc[0, 0] == 4.5


async def test_a_retry_outside_a_chat_starts_a_session_with_the_earlier_turn(source):
    model = Scripted(RuntimeError("down"), [TextPart("Sorry, still 35.")])
    configure(llm=model.model)
    answer = await aask(source, "Total?")
    retried = await answer.aretry("Use SUM")
    assert retried._context.conversation is not answer._context.conversation
    assert model.prompts[-1].startswith("Earlier in this conversation:")
    assert "User: Total?" in model.prompts[-1] and model.prompts[-1].endswith("Use SUM")


async def test_explore_opens_the_sessions_dashboard_on_explore(source):
    configure(llm=Scripted(*CHART_TURN).model)
    answer = await aask(source, "Totals by region?")
    editor = answer.explore()
    session = answer._context.conversation.session
    assert editor is session.editor
    assert editor.explore and editor.surface == "explore"
    assert "totals" in session.graph()


def test_the_fingerprint_follows_the_model_and_the_tables(source):
    from lumen.config import SOURCE_TABLE_SEPARATOR

    a, b = Scripted().model, FunctionModel(lambda m, i: None, model_name="other")
    assert AgentBackend(a, source).fingerprint() == AgentBackend(a, source).fingerprint()
    assert AgentBackend(a, source).fingerprint() != AgentBackend(b, source).fingerprint()
    scoped = AgentBackend(a, source, {f"{source.name}{SOURCE_TABLE_SEPARATOR}orders"})
    assert scoped.fingerprint() != AgentBackend(a, source).fingerprint()
    assert scoped._instructions() == "Answer from the table orders only."


def total_turn(text, call_id):
    return [[ToolCallPart("add_sql", {"source": "data", "name": f"total_{call_id}", "sql": TOTAL}, tool_call_id=call_id)],
            [TextPart(text)]]


async def test_retrying_an_older_chat_answer_starts_a_session_without_the_later_turns(source):
    model = Scripted(
        *total_turn("35.", "a"), *total_turn("Still 35.", "b"), *total_turn("35 again.", "c"),
        *total_turn("35, retried.", "d"),
    )
    conversation = chat(source, llm=model.model)
    first = await conversation.aask("Q1")
    second = await conversation.aask("Q2")
    await conversation.aask("Q3")
    retried = await second.aretry()

    assert retried._context.conversation is not second._context.conversation
    assert model.prompts[-1] == "Earlier in this conversation:\n\nUser: Q1\n\nAssistant: 35.\n\nQ2"
    assert first._context.seen == [{"role": "user", "content": "Q1"}, {"role": "assistant", "content": "35."}]
    # The chat goes on from the retry, in its new session
    assert conversation._context is retried._context


async def test_refining_an_answer_twice_starts_both_from_the_answer(source):
    red = {**SPEC, "mark": {"type": "bar", "color": "red"}}
    blue = {**SPEC, "mark": {"type": "bar", "color": "blue"}}
    model = Scripted(
        *CHART_TURN,
        [ToolCallPart("add_chart", {"data": "by_region", "name": "totals", "spec": red}, tool_call_id="red")],
        [TextPart("Red.")],
        DESCRIBE,
        [ToolCallPart("add_sql", {"source": "data", "name": "by_region", "sql": BY_REGION}, tool_call_id="sql2")],
        [ToolCallPart("add_chart", {"data": "by_region", "name": "totals", "spec": blue}, tool_call_id="blue")],
        [TextPart("Blue.")],
    )
    configure(llm=model.model)
    answer = await aask(source, "Totals by region?")
    red_answer = await answer.arefine("Make it red")
    blue_answer = await answer.arefine("Make it blue")

    # The first refine goes on in the answer's session; the second finds it moved on
    assert model.prompts[1] == "Make it red"
    assert model.prompts[2] == (
        "Earlier in this conversation:\n\nUser: Totals by region?\n\nAssistant: North 15, south 20.\n\nMake it blue"
    )
    assert blue_answer._context.conversation is not red_answer._context.conversation
    assert red_answer.spec["mark"]["color"] == "red" and blue_answer.spec["mark"]["color"] == "blue"


async def test_the_cache_keeps_no_session_and_hits_do_not_share_one(source):
    answer_module._answer_cache.clear()
    answer_module._settings["cache"] = True
    red = {**SPEC, "mark": {"type": "bar", "color": "red"}}
    model = Scripted(
        *CHART_TURN,
        DESCRIBE,
        [ToolCallPart("add_sql", {"source": "data", "name": "by_region", "sql": BY_REGION}, tool_call_id="s")],
        [ToolCallPart("add_chart", {"data": "by_region", "name": "totals", "spec": red}, tool_call_id="red")],
        [TextPart("Red.")],
    )
    configure(llm=model.model)
    try:
        answer = await aask(source, "Totals by region?")
        hit1 = await aask(source, "Totals by region?")
        hit2 = await aask(source, "Totals by region?")
        (entry,) = answer_module._answer_cache.values()

        assert isinstance(answer._context.conversation, Conversation)
        assert entry._context.conversation is None
        assert hit1.cached and hit1._context.conversation is None and hit2._context.conversation is None

        refined = await hit1.arefine("Make it red")
        assert refined.spec["mark"]["color"] == "red"
        assert refined._context.conversation is not answer._context.conversation
        assert model.prompts[-1].startswith("Earlier in this conversation:")
        assert hit2._context.conversation is None and hit2._context.seen == answer._context.seen

        editor = hit2.explore()
        assert editor is not answer._context.conversation.session.editor
        assert "answer" in hit2._context.conversation.session.graph()
    finally:
        answer_module._answer_cache.clear()


async def test_an_answer_reading_a_table_it_was_not_asked_about_is_an_error(source):
    from lumen.config import SOURCE_TABLE_SEPARATOR

    scoped = DuckDBSource(uri=":memory:", tables={**TABLES, "secrets": "SELECT 1 AS x"})
    backend = AgentBackend(
        Scripted(
            [ToolCallPart("add_sql", {"source": "data", "name": "peek", "sql": "SELECT x FROM secrets"}, tool_call_id="p")],
            [TextPart("1.")],
        ).model,
        scoped, {f"{scoped.name}{SOURCE_TABLE_SEPARATOR}orders"},
    )
    answer, state = await backend.respond("Peek?", [{"role": "user", "content": "Peek?"}])
    state.conversation.close()
    assert answer.status == "error" and "secrets" in answer.error


def test_an_answer_state_is_live_only_at_the_tip_of_its_conversation():
    conversation = Conversation(type("Session", (), {"close": lambda self: None})())
    conversation.seen = [{"role": "user", "content": "Q1"}]
    state = AgentState(conversation, conversation.seen)
    assert state.live() is conversation
    conversation.seen = [*conversation.seen, {"role": "assistant", "content": "A1"}]
    assert state.live() is None
    assert state.detached().conversation is None and state.detached().seen == state.seen


async def test_a_chat_starts_a_new_session_when_the_sharing_level_changes(source):
    from lumen.ai.sharing import sharing

    model = Scripted(*total_turn("35.", "a"), *total_turn("Still 35.", "b"))
    conversation = chat(source, llm=model.model)
    first = await conversation.aask("Q1")
    sharing.param.update(mask_pii=True)
    try:
        second = await conversation.aask("Q2")
    finally:
        sharing.param.update(share="sample", mask_pii=False)
    assert second._context.conversation is not first._context.conversation
    assert model.prompts[-1] == "Earlier in this conversation:\n\nUser: Q1\n\nQ2"
