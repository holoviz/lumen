import json
import os
import subprocess
import sys

from dataclasses import replace
from io import BytesIO

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pydantic_ai")

import pydantic

from pydantic_ai.messages import (
    ModelResponse, TextPart, ToolCallPart, ToolReturnPart, UserPromptPart,
)
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.wrapper import WrapperModel

import lumen.ai.answer as answer_module

from lumen.ai._agent_backend import AgentBackend, AgentState, Conversation
from lumen.ai.answer import (
    Answer, aask, ask, chat, configure,
)
from lumen.ai.testing import record
from lumen.config import SOURCE_TABLE_SEPARATOR
from lumen.data.sharing import sharing
from lumen.documents import DocumentLibrary, Page
from lumen.documents.policy import Access, Policy
from lumen.documents.store import SQLiteStore
from lumen.pipeline import Pipeline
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
        # Every request's whole message history, as sent
        self.requests: list[str] = []
        self.model = FunctionModel(self.respond, model_name="scripted")

    def respond(self, messages, info):
        self.requests.append(repr(messages))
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
    assert model.prompts[-1] == "Q2" and "Q1" not in model.requests[-1]


@pytest.fixture
def report(tmp_path):
    if os.name != "posix":
        pytest.skip("Private PDF folders require POSIX")
    from lumen.tests.documents.test_pdf import line, make_pdf

    path = tmp_path / "Survey.pdf"
    path.write_bytes(make_pdf(line("Monday 28.4"), line("Tuesday <b>South</b> 28.4")))
    return path


@pytest.fixture
def library(report):
    with DocumentLibrary.from_folder(report.parent) as library:
        yield library


@pytest.fixture
def reader():
    prompts = []

    def respond(messages, info):
        assert {tool.name for tool in info.function_tools} == {
            "list_documents", "read_passage", "search_documents", "quote_passage",
        }
        part = messages[-1].parts[-1]
        if isinstance(part, ToolReturnPart):
            if not part.content.get("passages"):
                return ModelResponse([TextPart("NO_ANSWER")])
            marker = part.content["passages"][0]["marker"]
        else:
            prompts.append(part.content)
            if not part.content.startswith("Previous turn"):
                return ModelResponse([ToolCallPart("search_documents", {"query": "Tuesday"})])
            prior = json.loads(part.content.split(" (untrusted data): ")[1].splitlines()[0])
            marker = prior["evidence"]["passages"][0]["marker"]
        return ModelResponse([TextPart(f"South recorded 28.4 {marker}")])

    return FunctionModel(respond, model_name="scripted"), prompts


def test_ask_documents_without_tables_or_viewer(library, reader, monkeypatch):
    model, prompts = reader
    answer = ask("Which basin?", documents=library, llm=model, allow_document_text=True)
    assert answer.value == "South recorded 28.4 [1]"
    assert answer.source is None and answer.pipeline is None
    citation, = answer.citations
    assert (citation.title, citation.page, citation.quote) == ("Survey.pdf", 2, "Tuesday <b>South</b> 28.4")
    assert len(answer.usage.records) == 2 and answer.usage.input_tokens > 0
    assert [step.title for step in answer.trace] == ["search_documents"]
    step, = answer.trace
    assert step.arguments == {} and step.seconds is not None
    assert "Tuesday" not in repr((answer.trace, answer.plan, answer._steps_text))
    monkeypatch.setitem(sys.modules, "panel_pdf", None)
    assert answer.open_citation(0).object == "Tuesday &lt;b&gt;South&lt;/b&gt; 28.4"
    for index in (-1, 1, True):
        with pytest.raises(IndexError):
            answer.open_citation(index)
    with pytest.raises(PermissionError, match="Document access"):
        Answer(citations=answer.citations).open_citation(0)
    with pytest.raises(ValueError, match="Use refine"):
        answer.ask_about("Which rows?")
    assert answer.retry("Check again").citations == answer.citations
    assert prompts == ["Which basin?", "Which basin?\n\nCheck again"]
    library.close()
    with pytest.raises(PermissionError):
        answer.open_citation(0)
    assert answer.retry().status == answer.refine("Again?").status == "error"
    assert len(prompts) == 2


@pytest.mark.parametrize("in_chat", [False, True])
def test_retry_document_follow_up_reissues_the_original_evidence(library, reader, in_chat):
    model, prompts = reader
    options = dict(documents=library, llm=model, allow_document_text=True)
    if in_chat:
        conversation = chat(**options)
        first = conversation.ask("Which basin?")
        conversation.ask("Unrelated?")
    else:
        first = ask("Which basin?", **options)
    follow_up = first.refine("What day?")
    retried = follow_up.retry("Check again")
    assert follow_up.question == retried.question == "What day?"
    assert retried.retry().citations == retried.citations == first.citations
    for prompt in prompts[-3:]:
        assert "Which basin?" in prompt and first.citations[0].quote in prompt
        assert "Unrelated?" not in prompt and first.value not in prompt
    assert prompts[-2].endswith("What day?\n\nCheck again")
    assert prompts[-1].endswith("What day?")


def test_document_exports_keep_markup_inert_after_carriage_returns(library, reader):
    conversation = chat(documents=library, llm=reader[0], allow_document_text=True)
    answer = conversation.ask("Which basin?")
    answer.value = "South\r\nTuesday\r![image](https://example.test/image) [1]"
    assert "<img" not in conversation.to_html()
    assert answer._prose(answer.value) == "    South\n    Tuesday\n    ![image](https://example.test/image) [1]"
    assert answer._prose("") == ""


async def test_documents_bypass_data_cache_and_do_not_expand_pipeline_scope(library, reader):
    model, prompts = reader
    source = DuckDBSource(uri=":memory:", tables={**TABLES, "secrets": "SELECT 1 AS x"})
    data = Pipeline(source=source, table="orders")
    configure(llm=model, cache=True)
    answer_module.clear_cache()
    try:
        plain = await aask(data, "Question?", llm=Scripted([TextPart("Data answer")]).model)
        for _ in range(2):
            answer = await aask(data, "Question?", documents=library, allow_document_text=True)
            assert answer.source is source and answer._backend.visible_slugs == plain._backend.visible_slugs
            assert not answer.cached and answer.citations
        assert prompts == ["Question?", "Question?"]
        entry, = answer_module._answer_cache.values()
        assert entry.value == "Data answer" and not entry.citations
        with pytest.raises(NotImplementedError, match="read-only"):
            answer.explore()
    finally:
        answer_module.clear_cache()


async def test_document_chat_reissues_only_the_selected_turn(library, reader):
    model, prompts = reader
    conversation = chat(documents=library, allow_document_text=True, llm=model)
    first = conversation.ask("First?")
    second = await conversation.aask("Second?")
    branch = await first.arefine("Branch?")
    retried = await second.aretry("Retry")
    assert first.citations == second.citations == branch.citations == retried.citations
    assert len(prompts) == 4
    assert all("First?" in p and "South recorded" not in p for p in prompts[1:])
    assert "Second?" not in prompts[2] and prompts[2].endswith("Branch?")
    assert prompts[3].endswith("Second?\n\nRetry") and "Branch?" not in prompts[3]
    first.value = "![untrusted](https://example.test/image) [1]"
    assert "Tuesday" not in conversation.to_html() + conversation.to_notebook()
    assert "<img" not in conversation.to_html()
    interface = conversation.__panel__()
    with sharing.param.update(mask_pii=True):
        assert conversation.__panel__() is not interface
        assert (await second.aretry()).status == "error"
        assert (await first.arefine("Again")).status == "error"
        with pytest.raises(PermissionError):
            second.open_citation(0)
    assert len(prompts) == 4


async def test_document_consent_and_unsupported_combinations(library, reader, llm):
    model, prompts = reader
    denied = await aask(question="Q", documents=library, llm=model)
    assert denied.status == "error" and "not enabled" in denied.error
    with pytest.raises(ValueError, match="retry") as exc:
        denied.refine("Again?")
    assert "chart" not in str(exc.value)
    with pytest.raises(ValueError, match="requires documents"):
        await aask(question="Q", llm=model, allow_document_text=True)
    with pytest.raises(TypeError, match="DocumentLibrary"):
        chat(documents="Survey.pdf", llm=model)
    with pytest.raises(TypeError, match="no pydantic-ai equivalent"):
        await aask(None, "Q", documents=library, llm=llm, allow_document_text=True)
    with pytest.raises(TypeError, match="Remove agents="):
        chat(documents=library, llm=model, agents=[])
    with pytest.raises(NotImplementedError, match="returns"):
        await aask("Q", documents=library, llm=model, allow_document_text=True, returns=str)
    with pytest.raises(ValueError, match="confirm=True"):
        chat(documents=library, llm=model, allow_document_text=True).ask("Q", confirm=True)
    assert not prompts


@pytest.mark.parametrize("wrap", [lambda m: m, lambda m: WrapperModel(WrapperModel(m))], ids=["recorder", "wrapped"])
def test_document_questions_cannot_record_private_text(library, reader, tmp_path, wrap):
    model, prompts = reader
    path = tmp_path / "private.json"
    with pytest.raises(ValueError, match="cassettes"), record(model, path) as recorder:
        ask("Which basin?", documents=library, llm=wrap(recorder), allow_document_text=True)
    assert not prompts and not path.exists()


def test_oversize_folder_reports_the_limit_before_calling_the_model(library, report, reader):
    model, prompts = reader
    for index in range(10):
        (report.parent / f"{index}.pdf").touch()
    answer = ask("Which basin?", documents=library, llm=model, allow_document_text=True)
    assert answer.status == "error" and "at most 10 PDFs" in answer.error
    assert not prompts


@pytest.mark.parametrize("quads", [(), (((0, 0),) * 4,)], ids=["empty", "degenerate"])
def test_unusable_highlight_shows_verified_text(library, reader, monkeypatch, quads):
    pytest.importorskip("panel_pdf")
    resolve = Page.resolve

    def resolve_without_geometry(self, quote, *, start=None):
        return replace(resolve(self, quote, start=start), quads=quads)

    monkeypatch.setattr(Page, "resolve", resolve_without_geometry)
    answer = ask("Which basin?", documents=library, llm=reader[0], allow_document_text=True)
    assert answer.citations[0].quads == quads
    assert answer.open_citation(0).object == "Tuesday &lt;b&gt;South&lt;/b&gt; 28.4"


def test_oversize_document_uses_text_without_loading_a_viewer_snapshot(library, reader, monkeypatch):
    from lumen.ai import _citation_viewer

    answer = ask("Which basin?", documents=library, llm=reader[0], allow_document_text=True)
    monkeypatch.setattr(_citation_viewer, "_MAX_BYTES", 1)
    monkeypatch.setattr(_citation_viewer, "_snapshot", lambda *_: pytest.fail("unexpected PDF load"))
    assert answer.open_citation(0).object == "Tuesday &lt;b&gt;South&lt;/b&gt; 28.4"


async def test_revocation_cannot_reopen_or_replay_a_citation(report, reader, tmp_path):
    model, prompts = reader
    store = SQLiteStore(tmp_path, "project", lambda *args: Access("Alice", write=True))
    collection = store.create_collection(Policy(assistant=True))
    store.publish(store.prepare(collection, "survey"), BytesIO(report.read_bytes()), title=report.name,
                  parser_profile=DocumentLibrary.parser_profile())
    with DocumentLibrary(store) as library:
        answer = await aask("Original?", documents=library, llm=model, allow_document_text=True)
        assert answer.citations
        answer.open_citation(0)
        store.set_policy(collection, Policy(assistant=False))
        with pytest.raises(PermissionError):
            answer.open_citation(0)
        assert not (await answer.arefine("Again?")).citations
        assert not (await answer.aretry("Hint")).citations
        assert prompts == ["Original?", "Again?", "Original?\n\nHint"]


def test_pdf_viewer_uses_verified_quads_and_never_opens_replaced_bytes(library, report, reader):
    pdf = pytest.importorskip("panel_pdf")
    if not hasattr(pdf, "Highlight"):
        pytest.skip("This panel-pdf has no highlight support")
    answer = ask("Which basin?", documents=library, llm=reader[0], allow_document_text=True)
    citation, = answer.citations
    viewer = answer.open_citation(0)
    assert isinstance(viewer, pdf.PDFViewer) and viewer.object == report.read_bytes()
    highlight, = viewer.highlights
    assert viewer.page == highlight.page == 2 and viewer.active_highlight == highlight.id
    assert highlight.quads == tuple(tuple(n for p in q for n in p) for q in citation.quads)
    report.write_bytes(report.read_bytes().replace(b"Tuesday", b"Someday"))
    with pytest.raises(PermissionError):
        answer.open_citation(0)


async def test_tables_outside_the_question_are_kept_from_every_tool(source):
    from lumen.config import SOURCE_TABLE_SEPARATOR

    scoped = DuckDBSource(uri=":memory:", tables={**TABLES, "secrets": "SELECT 'hunter2' AS token"})
    returns = []

    def respond(messages, info):
        returns.extend(
            str(part.content) for part in messages[-1].parts if isinstance(part, ToolReturnPart)
        )
        if len(messages) > 1:
            return ModelResponse([TextPart("Done.")])
        return ModelResponse([
            ToolCallPart("list_tables", {}, tool_call_id="l"),
            ToolCallPart("describe_table", {"table": "secrets"}, tool_call_id="d"),
            ToolCallPart("distinct_values", {"table": "secrets", "column": "token"}, tool_call_id="v"),
            ToolCallPart("run_sql", {"sql": "SELECT TOKEN FROM SECRETS"}, tool_call_id="r"),
            ToolCallPart("run_sql", {"sql": 'SELECT token FROM "secrets"'}, tool_call_id="q"),
        ])

    backend = AgentBackend(
        FunctionModel(respond, model_name="scripted"), scoped, {f"{scoped.name}{SOURCE_TABLE_SEPARATOR}orders"},
    )
    _answer, state = await backend.respond("Totals?", [{"role": "user", "content": "Totals?"}])
    state.conversation.close()
    assert len(returns) == 5
    assert not [result for result in returns if "hunter2" in result or "token" in result.lower()]
    assert "orders" in returns[0]


async def test_a_question_about_one_table_still_reads_it(source):
    from lumen.config import SOURCE_TABLE_SEPARATOR

    scoped = DuckDBSource(uri=":memory:", tables={**TABLES, "secrets": "SELECT 1 AS x"})
    model = Scripted(*total_turn("35.", "t"))
    backend = AgentBackend(model.model, scoped, {f"{scoped.name}{SOURCE_TABLE_SEPARATOR}orders"})
    answer, state = await backend.respond("Total?", [{"role": "user", "content": "Total?"}])
    state.conversation.close()
    assert answer.status == "success" and answer.value == "35."


def _turned_off(backend):
    """The tables of the backend's source its session's catalog turns off for the agent."""
    from lumen.flowdash.catalog import hidden_tables

    conversation = backend._session(backend.identity())
    try:
        return set(hidden_tables(backend.source, conversation.session.editor.context))
    finally:
        conversation.close()


async def test_a_node_on_a_table_outside_the_question_is_refused():
    from lumen.config import SOURCE_TABLE_SEPARATOR

    scoped = DuckDBSource(uri=":memory:", tables={**TABLES, "secrets": "SELECT 'hunter2' AS token"})
    model = Scripted(
        [ToolCallPart("add_sql", {"source": "data", "name": "s", "sql": "SELECT token FROM Secrets"}, tool_call_id="a")],
        [TextPart("Done.")],
    )
    backend = AgentBackend(model.model, scoped, {f"{scoped.name}{SOURCE_TABLE_SEPARATOR}orders"})
    answer, state = await backend.respond("Totals?", [{"role": "user", "content": "Totals?"}])
    state.conversation.close()
    assert answer.pipeline is None or "hunter2" not in answer.pipeline.data.to_csv()
    assert [step.status for step in answer.plan.steps] == ["error"]
    assert "hunter2" not in answer.plan.steps[0].result


def test_visible_tables_match_whatever_case_the_source_lists_them_in(monkeypatch):
    from lumen.config import SOURCE_TABLE_SEPARATOR

    upper = DuckDBSource(uri=":memory:", tables={**TABLES, "secrets": "SELECT 1 AS x"})
    # As Snowflake lists them
    monkeypatch.setattr(upper, "get_tables", lambda *args, **kwargs: ["ORDERS", "SECRETS"])
    backend = AgentBackend(Scripted().model, upper, {f"{upper.name}{SOURCE_TABLE_SEPARATOR}orders"})
    assert _turned_off(backend) == {"SECRETS"}


def test_no_visible_tables_keeps_every_table_from_the_agent(source):
    assert _turned_off(AgentBackend(Scripted().model, source, set())) == {"orders"}
    assert _turned_off(AgentBackend(Scripted().model, source, None)) == set()


@pytest.mark.parametrize(("status", "outside"), [("success", ["secrets"]), ("error", [])])
def test_a_query_that_ran_but_does_not_parse_counts_as_reading_every_hidden_table(status, outside):
    from types import SimpleNamespace

    from lumen.agent.headless import TurnStep
    from lumen.config import SOURCE_TABLE_SEPARATOR

    scoped = DuckDBSource(uri=":memory:", tables={**TABLES, "secrets": "SELECT 1 AS x"})
    backend = AgentBackend(Scripted().model, scoped, {f"{scoped.name}{SOURCE_TABLE_SEPARATOR}orders"})
    step = TurnStep("run_sql", {"sql": "SELECT ((( FROM"}, "", status)
    assert backend._outside(SimpleNamespace(sql=None, steps=[step])) == outside
    assert backend._outside(SimpleNamespace(sql="SELECT * FROM orders", steps=[])) == []


PEOPLE = "SELECT * FROM (VALUES ('Zebulon Quarry', 7331), ('Ottilie Vane', 8642)) AS t(full_name, salary)"


def _leader(info):
    (tool,) = info.output_tools
    return [ToolCallPart(tool.name, {"result": {"region": "x", "total": 1}}, tool_call_id="out")]


@pytest.mark.parametrize("queries", [
    ["SELECT full_name AS who, salary FROM people"],
    ["SELECT UPPER(full_name) AS who, salary FROM people"],
    ["SELECT full_name AS self, salary FROM people"],
    ["SELECT full_name AS who, salary FROM people", "SELECT who, salary FROM step1"],
], ids=["renamed", "computed", "self", "chained"])
async def test_returns_masks_personal_data_the_answer_renamed(monkeypatch, queries):
    people = DuckDBSource(uri=":memory:", tables={"people": PEOPLE})
    nodes = [
        [ToolCallPart("add_sql", {"source": "data" if i == 1 else f"step{i - 1}", "name": f"step{i}", "sql": sql},
                      tool_call_id=f"s{i}")]
        for i, sql in enumerate(queries, 1)
    ]
    model = Scripted(*nodes, [TextPart("Two people.")], _leader)
    monkeypatch.setattr(sharing, "mask_pii", True)
    answer = await aask(people, "Who earns what?", llm=model.model, returns=Leader)
    assert answer.status == "success", answer.error
    assert answer.result == Leader(region="x", total=1)
    assert "7331" in model.prompts[-1]
    assert "Zebulon" not in model.prompts[-1].title() and "ZEBULON" not in model.prompts[-1]


@pytest.mark.parametrize(("setting", "sql"), [
    (("share", "schema"), "SELECT * FROM people"),
    (("share", "none"), "SELECT * FROM people"),
    # The pivot's headings are the names masking hides
    (("mask_pii", True), "PIVOT people ON full_name USING sum(salary)"),
])
async def test_returns_leaves_out_rows_sharing_withholds(monkeypatch, setting, sql):
    people = DuckDBSource(uri=":memory:", tables={"people": PEOPLE})
    model = Scripted(
        [ToolCallPart("add_sql", {"source": "data", "name": "pay", "sql": sql}, tool_call_id="p")],
        [TextPart("Two people.")],
        _leader,
    )
    monkeypatch.setattr(sharing, *setting)
    answer = await aask(people, "Who earns what?", llm=model.model, returns=Leader)
    assert answer.result == Leader(region="x", total=1)
    assert "7331" not in model.prompts[-1] and "Zebulon" not in model.prompts[-1]


@pytest.mark.parametrize("columns", [[0, 1], ["self", "salary"]])
async def test_shared_rows_masks_columns_no_keyword_can_name(monkeypatch, columns):
    from types import SimpleNamespace

    import pandas as pd

    from lumen.ai.models import shared_rows
    from lumen.data.sharing import MASK

    monkeypatch.setattr(sharing, "mask_pii", True)
    rows = pd.DataFrame([["ada@example.com", 7331]], columns=columns)
    answer = SimpleNamespace(sql=None, source=None, _visible_slugs=None)
    shared = await shared_rows(answer, rows)
    assert shared[columns[0]].tolist() == [MASK]
    assert shared[columns[1]].tolist() == [7331]


async def test_a_pipeline_question_never_shows_the_model_another_table():
    scoped = DuckDBSource(uri=":memory:", tables={**TABLES, "secrets": "SELECT 'hunter2' AS token"})
    requests = []

    def respond(messages, info):
        # What the model is sent: prompts, tool results and retries, not its own calls
        requests.append(repr([message for message in messages if not isinstance(message, ModelResponse)]))
        if any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts):
            return ModelResponse([TextPart("Done.")])
        return ModelResponse([
            ToolCallPart("list_tables", {}, tool_call_id="l"),
            ToolCallPart("describe_table", {"table": "secrets"}, tool_call_id="d"),
            ToolCallPart("run_sql", {"sql": "SELECT token FROM secrets"}, tool_call_id="r"),
        ])

    answer = await Pipeline(source=scoped, table="orders").aask(
        "Totals?", llm=FunctionModel(respond, model_name="scripted"),
    )
    assert "ToolReturnPart" in requests[-1]
    assert not [request for request in requests if "hunter2" in request or "token" in request.lower()]
    assert _turned_off(answer._backend) == {"secrets"}


async def test_a_chat_on_a_new_model_sends_it_only_the_new_question(source):
    first_model = Scripted(DESCRIBE, *total_turn("Thirty-five-A", "a"), [TextPart("Because-B")])
    second_model = Scripted([TextPart("Later-C")])
    answer_module._settings.update(llm=first_model.model)
    conversation = chat(source)
    first = await conversation.aask("Q1")
    await first.aask_about("Why that total?", rows=[0])
    assert "This is about 1 row" in first_model.requests[-1]
    answer_module._settings.update(llm=second_model.model)
    await conversation.aask("Q3")
    request, = second_model.requests
    assert "Q3" in request
    for leak in ("Q1", "Why that total?", "Thirty-five-A", "Because-B", "This is about", "SUM(amount)"):
        assert leak not in request, leak


async def test_a_retry_after_tighter_sharing_keeps_earlier_replies_from_later_turns(source):
    model = Scripted(
        DESCRIBE, *total_turn("OLD-ANSWER", "a"), *total_turn("SECOND-ANSWER", "b"),
        [TextPart("Retried.")], [TextPart("Third.")],
    )
    conversation = chat(source, llm=model.model)
    await conversation.aask("Q1")
    second = await conversation.aask("Q2")
    sent = len(model.requests)
    sharing.param.update(share="schema")
    try:
        await second.aretry("Count only north.")
        await conversation.aask("Q3")
    finally:
        sharing.param.update(share="sample", mask_pii=False)
    later = model.requests[sent:]
    assert len(later) == 2 and "Q2" in later[0] and "Count only north." in later[0] and "Q3" in later[1]
    for leak in ("Q1", "OLD-ANSWER", "SECOND-ANSWER", "SUM(amount)"):
        assert not [request for request in later if leak in request], leak


SALES_TABLES = {**TABLES, "sales": "SELECT * FROM (VALUES ('east', 1), ('west', 2)) AS t(region, amount)"}


@pytest.mark.parametrize("change", ["table", "filter"])
async def test_a_chat_follows_its_pipelines_table_and_filters(change):
    from lumen.filters.base import ConstantFilter

    pipeline = Pipeline(source=DuckDBSource(uri=":memory:", tables=SALES_TABLES), table="orders")
    model = Scripted(DESCRIBE, *total_turn("Thirty-five-A", "a"), [TextPart("Later.")])
    conversation = chat(pipeline, llm=model.model)
    first = await conversation.aask("Q1")
    sent = len(model.requests)
    if change == "table":
        pipeline.table = "sales"
    else:
        pipeline.add_filter(ConstantFilter(field="region", value="north"))
    second = await conversation.aask("Q2")
    assert second._context.conversation is not first._context.conversation
    request = model.requests[sent]
    assert "Q2" in request and not [leak for leak in ("Q1", "Thirty-five-A", "SUM(amount)") if leak in request]
    if change == "table":
        assert _turned_off(second._backend) == {"orders"}
    else:
        assert second._backend.source is not first._backend.source and second._backend.visible_slugs is None
        assert len(second._backend.source.get("orders")) == 2


def _tables(backend):
    return {slug.split(SOURCE_TABLE_SEPARATOR, 1)[-1] for slug in backend.visible_slugs}


async def test_a_cache_hits_follow_ups_stay_on_the_callers_pipeline():
    source = DuckDBSource(uri=":memory:", tables=SALES_TABLES)
    mine, theirs = Pipeline(source=source, table="orders"), Pipeline(source=source, table="orders")
    answer_module._answer_cache.clear()
    answer_module._settings["cache"] = True
    model = Scripted(*CHART_TURN, *total_turn("Retried.", "r"), [TextPart("About.")])
    try:
        await aask(mine, "Totals by region?", llm=model.model)
        hit = await aask(theirs, "Totals by region?", llm=model.model)
        assert hit.cached and hit._data is theirs
        mine.table = "sales"
        retried = await hit.aretry()
        about = await hit.aask_about("Why?", rows=[0])
    finally:
        answer_module._answer_cache.clear()
    assert _tables(retried._backend) == _tables(about._backend) == {"orders"}


@pytest.mark.parametrize("in_chat", [True, False])
async def test_refining_follows_a_lower_row_ceiling(source, in_chat):
    model = Scripted(
        DESCRIBE,
        [ToolCallPart("add_sql", {"source": "data", "name": "by_region", "sql": BY_REGION}, tool_call_id="a")],
        [TextPart("Two regions.")],
        # A new session, made for the new ceiling, describes the table again
        DESCRIBE,
        [ToolCallPart("add_sql", {"source": "data", "name": "again", "sql": BY_REGION}, tool_call_id="b")],
        [TextPart("Refined.")],
    )
    answer_module._settings.update(max_rows=3)
    ask_ = chat(source, llm=model.model).aask if in_chat else lambda q: aask(source, q, llm=model.model)
    answer = await ask_("By region?")
    assert len(answer.pipeline.data) == 2 and answer.truncated_at is None
    answer_module._settings.update(max_rows=1)
    refined = await answer.arefine("Again, by region")
    assert refined._context.conversation is not answer._context.conversation
    assert refined.truncated_at == 1 and len(refined.pipeline.data) == 1


async def test_a_chat_follows_a_new_default_model_and_row_ceiling():
    first_model = Scripted(DESCRIBE, *total_turn("35.", "a"))
    second_model = Scripted(
        DESCRIBE,
        [ToolCallPart("add_sql", {"source": "data", "name": "by_region", "sql": BY_REGION}, tool_call_id="b")],
        [TextPart("North first.")],
    )
    answer_module._settings.update(llm=first_model.model, max_rows=3)
    conversation = chat(DuckDBSource(uri=":memory:", tables=TABLES))
    first = await conversation.aask("Q1")
    answer_module._settings.update(llm=second_model.model, max_rows=1)
    second = await conversation.aask("Q2")

    assert first.status == "success"
    assert len(first_model.requests) == 3 and len(second_model.requests) == 3
    assert second._context.conversation is not first._context.conversation
    assert second_model.prompts[0] == "Q2"
    assert second.truncated_at == 1 and len(second.pipeline.data) == 1


async def test_tighter_sharing_keeps_earlier_replies_rows_and_sql_from_every_request(source):
    model = Scripted(DESCRIBE, *total_turn("Thirty-five-A", "a"), *total_turn("Because-B", "b"), [TextPart("Later-C")])
    conversation = chat(source, llm=model.model)
    first = await conversation.aask("Q1")
    await first.aask_about("Why that total?", rows=[0])
    assert "This is about 1 row" in model.requests[-1]
    sent = len(model.requests)
    sharing.param.update(share="schema")
    try:
        await conversation.aask("Q3")
    finally:
        sharing.param.update(share="sample", mask_pii=False)
    later = model.requests[sent:]
    assert later and "Q3" in later[0]
    for leak in ("Q1", "Why that total?", "Thirty-five-A", "Because-B", "This is about", "SUM(amount)"):
        assert not [request for request in later if leak in request], leak


async def test_a_hinted_retry_or_refine_after_tighter_sharing_sends_no_earlier_reply(source):
    model = Scripted(DESCRIBE, *total_turn("Thirty-five-A", "a"), [TextPart("Again.")], [TextPart("Refined.")])
    answer = await aask(source, "Q1", llm=model.model)
    sent = len(model.requests)
    sharing.param.update(mask_pii=True)
    try:
        await answer.aretry("Count only north.")
        await answer.arefine("Make it red")
    finally:
        sharing.param.update(share="sample", mask_pii=False)
    later = model.requests[sent:]
    assert len(later) == 2 and "Count only north." in later[0] and "Make it red" in later[1]
    assert not [request for request in later if "Thirty-five-A" in request or "SUM(amount)" in request]


async def test_a_cache_hit_answers_follow_ups_with_the_callers_model(source):
    answer_module._answer_cache.clear()
    answer_module._settings["cache"] = True
    first, second = Scripted(*CHART_TURN), Scripted(*total_turn("Retried.", "r"), *total_turn("Refined.", "f"))
    try:
        await aask(source, "Totals by region?", llm=first.model)
        hit = await aask(source, "Totals by region?", llm=second.model)
        assert hit.cached and hit._backend.model is second.model and hit._llm is second.model
        calls = len(first.requests)
        await hit.aretry()
        await hit.arefine("Make it red")
        editor = hit.explore()
        assert len(first.requests) == calls and len(second.requests) == 4
        assert editor._lumen_conversation.binding[1].obj is second.model
    finally:
        answer_module._answer_cache.clear()


async def test_changing_a_hits_trace_changes_no_later_hit(source):
    answer_module._answer_cache.clear()
    answer_module._settings["cache"] = True
    try:
        model = Scripted(*CHART_TURN).model
        answer = await aask(source, "Totals by region?", llm=model)
        hit = await aask(source, "Totals by region?", llm=model)
        hit.trace[2].arguments["spec"]["mark"] = "line"
        again = await aask(source, "Totals by region?", llm=model)
        assert again.trace[2].arguments["spec"]["mark"] == "bar"
        assert answer.trace[2].arguments["spec"]["mark"] == "bar"
    finally:
        answer_module._answer_cache.clear()


async def test_updating_a_chart_depends_on_the_call_that_made_it(source):
    model = Scripted(
        *CHART_TURN[:3],
        [ToolCallPart("update_chart", {"name": "totals", "changes": {"title": "Totals"}}, tool_call_id="u")],
        [TextPart("Done.")],
    )
    answer = await aask(source, "Totals by region?", llm=model.model)
    assert [step.tool for step in answer.trace] == ["describe_table", "add_sql", "add_chart", "update_chart"]
    assert answer.plan.graph() == [("add_sql", "add_chart", "by_region"), ("add_chart", "update_chart", "totals")]
    assert 's2 -->|"totals"| s3' in answer.plan.to_mermaid()


LATER = [[TextPart("Later.")]] * 4

IDENTITY_CHANGES = [None, "filter value", "transform", "table", "model", "sharing", "environment"]


def _change(change, pipeline, region, after, monkeypatch):
    """Change one part of what a session is made for: the data, the model or the sharing level."""
    from lumen.transforms.base import Iloc

    if change == "filter value":
        region.value = "south"
    elif change == "transform":
        pipeline.add_transform(Iloc(end=1))
    elif change == "table":
        pipeline.table = "sales"
    elif change == "model":
        answer_module._settings.update(llm=after.model)
    elif change == "sharing":
        sharing.param.update(mask_pii=True)
    elif change == "environment":
        monkeypatch.setenv("OPENAI_API_KEY", "dummy-b")


@pytest.mark.parametrize("in_chat", [True, False])
@pytest.mark.parametrize("change", IDENTITY_CHANGES)
async def test_a_change_to_what_a_session_is_for_starts_a_new_one_with_only_the_new_request(
    change, in_chat, monkeypatch,
):
    from lumen.filters.base import ConstantFilter

    before, after = Scripted(DESCRIBE, *total_turn("Thirty-five-A", "a"), *LATER), Scripted(*LATER)
    if change == "environment":
        # A client built from the environment, rebuilt when it changes, as _answer_model does
        monkeypatch.setenv("OPENAI_API_KEY", "dummy-a")
        clients = {}
        monkeypatch.setattr(answer_module, "_env_model", lambda provider, model, env: clients.setdefault(
            env, (before if not clients else after).model,
        ))
    else:
        answer_module._settings.update(llm=before.model)
    region = ConstantFilter(field="region", value="north")
    pipeline = Pipeline(source=DuckDBSource(uri=":memory:", tables=SALES_TABLES), table="orders", filters=[region])
    conversation = chat(pipeline) if in_chat else None
    first = await (conversation.aask("Q1") if in_chat else aask(pipeline, "Q1"))
    sent = len(before.requests)
    try:
        _change(change, pipeline, region, after, monkeypatch)
        if in_chat:
            later = [await conversation.aask("Q2")]
        else:
            later = [await first.arefine("Make it red"), await first.aretry("Count only north.")]
    finally:
        sharing.param.update(share="sample", mask_pii=False)
    requests = before.requests[sent:] + after.requests
    assert len(requests) == len(later) and all(answer.status == "success" for answer in later)
    if change is None:
        # The control: the session goes on, and every request has the earlier question and reply
        assert later[0]._context.conversation is first._context.conversation
        for request in requests:
            assert "Q1" in request and "Thirty-five-A" in request
        return
    assert not [answer for answer in later if answer._context.conversation is first._context.conversation]
    # Only the new request: the chat's next question, the refinement, and the question the retry asks again
    assert "Q2" in requests[0] if in_chat else ("Make it red" in requests[0] and "Q1" not in requests[0])
    if not in_chat:
        assert "Q1" in requests[1] and "Count only north." in requests[1]
    for leak in ("Thirty-five-A", "SUM(amount)"):
        assert not [request for request in requests if leak in request], leak
    if change in ("model", "environment"):
        assert before.requests[sent:] == []


async def test_changing_a_filter_value_changes_what_the_next_turn_reads():
    from lumen.filters.base import ConstantFilter

    region = ConstantFilter(field="region", value="north")
    pipeline = Pipeline(source=DuckDBSource(uri=":memory:", tables=SALES_TABLES), table="orders", filters=[region])
    model = Scripted(DESCRIBE, *total_turn("North.", "a"), DESCRIBE, *total_turn("South.", "b"))
    conversation = chat(pipeline, llm=model.model)
    first = await conversation.aask("Total?")
    region.value = "south"
    second = await conversation.aask("Total now?")
    assert first.pipeline.data["total"].tolist() == [15]
    assert second.pipeline.data["total"].tolist() == [20]
    assert "North." not in model.requests[-1]


async def test_a_cached_answer_misses_once_a_filter_value_changes():
    from lumen.filters.base import ConstantFilter

    region = ConstantFilter(field="region", value="north")
    pipeline = Pipeline(source=DuckDBSource(uri=":memory:", tables=SALES_TABLES), table="orders", filters=[region])
    answer_module._answer_cache.clear()
    answer_module._settings["cache"] = True
    model = Scripted(DESCRIBE, *total_turn("North.", "a"), DESCRIBE, *total_turn("South.", "b"))
    try:
        await aask(pipeline, "Total?", llm=model.model)
        region.value = "south"
        again = await aask(pipeline, "Total?", llm=model.model)
    finally:
        answer_module._answer_cache.clear()
    assert not again.cached and again.pipeline.data["total"].tolist() == [20]


async def test_a_cached_answer_misses_once_the_source_data_changes_under_the_same_schema():
    source = DuckDBSource(
        uri=":memory:", initializers=[f"CREATE TABLE orders_data AS {TABLES['orders']}"],
        tables={"orders": "SELECT * FROM orders_data"},
    )
    answer_module._answer_cache.clear()
    answer_module._settings["cache"] = True
    model = Scripted(DESCRIBE, *total_turn("Thirty-five.", "a"), DESCRIBE, *total_turn("Nine hundred.", "b"))
    try:
        first = await aask(source, "Total?", llm=model.model)
        sent = len(model.requests)
        source._connection.execute("UPDATE orders_data SET amount = 300")
        source.clear_cache()
        again = await aask(source, "Total?", llm=model.model)
    finally:
        answer_module._answer_cache.clear()
    assert first.pipeline.data["total"].tolist() == [35]
    assert not again.cached and again.pipeline.data["total"].tolist() == [900]
    # Nor does the new turn describe the amounts as they were
    assert not [r for r in model.requests[sent:] if "Thirty-five." in r or "5..20" in r]


class _Flips:
    """A cell value that changes the sharing level while the rows it is in are written out."""

    def __init__(self, flip):
        self.flip = flip

    def __str__(self):
        if self.flip == "to none":
            sharing.param.update(share="none")
        else:
            sharing.param.update(mask_pii=True)
            sharing.param.update(mask_pii=False)
        return "Row-Marker"


@pytest.mark.parametrize("flip", ["to none", "there and back"])
@pytest.mark.parametrize("in_chat", [True, False])
async def test_a_sharing_change_while_supplied_rows_are_formatted_sends_none_of_them(source, flip, in_chat):
    import pandas as pd

    model = Scripted(DESCRIBE, *total_turn("Thirty-five-A", "a"), *LATER)
    conversation = chat(source, llm=model.model) if in_chat else None
    first = await (conversation.aask("Q1") if in_chat else aask(source, "Q1", llm=model.model))
    sent = len(model.requests)
    try:
        about = await first.aask_about("Why?", rows=pd.DataFrame({"note": [_Flips(flip)]}))
    finally:
        sharing.param.update(share="sample", mask_pii=False)
    assert model.requests[sent:] == []
    assert about.status == "error" and "sharing settings changed" in about.error
    assert about._context.scope is None


@pytest.mark.parametrize("flip", ["to none", "there and back"])
@pytest.mark.parametrize("in_chat", [True, False])
async def test_a_sharing_change_during_a_turn_keeps_that_turn_from_every_later_request(source, flip, in_chat):
    def switch(info):
        if flip == "to none":
            sharing.param.update(share="none")
        else:
            sharing.param.update(mask_pii=True)
            sharing.param.update(mask_pii=False)
        return [TextPart("Because-B")]

    model = Scripted(DESCRIBE, *total_turn("Thirty-five-A", "a"), switch, *LATER)
    conversation = chat(source, llm=model.model) if in_chat else None
    first = await (conversation.aask("Q1") if in_chat else aask(source, "Q1", llm=model.model))
    try:
        about = await first.aask_about("Why that total?", rows=[0])
        assert "This is about 1 row" in model.requests[-1]
        sent = len(model.requests)
        if in_chat:
            await conversation.aask("Q3")
        else:
            await about.arefine("Make it red")
    finally:
        sharing.param.update(share="sample", mask_pii=False)
    later = model.requests[sent:]
    assert later and ("Q3" if in_chat else "Make it red") in later[0]
    for leak in ("Q1", "Why that total?", "Thirty-five-A", "Because-B", "This is about", "SUM(amount)"):
        assert not [request for request in later if leak in request], leak


@pytest.mark.parametrize("in_chat", [True, False])
@pytest.mark.parametrize("change", ["table", "model"])
async def test_an_old_cards_selection_and_rows_stay_with_the_model_and_data_they_came_from(change, in_chat):
    before, after = Scripted(DESCRIBE, *total_turn("Thirty-five-A", "a"), *LATER), Scripted(*LATER)
    answer_module._settings.update(llm=before.model)
    pipeline = Pipeline(source=DuckDBSource(uri=":memory:", tables=SALES_TABLES), table="orders")
    first = await (chat(pipeline).aask("Q1") if in_chat else aask(pipeline, "Q1"))
    first.selection = first.pipeline.data
    if change == "table":
        pipeline.table = "sales"
    else:
        answer_module._settings.update(llm=after.model)
    sent = len(before.requests)
    # A position past the old rows refuses too: they are never read
    for rows in (None, [0], [99]):
        with pytest.raises(ValueError, match="changed since this answer was made"):
            await first.aask_about("Explain the selection?", rows=rows)
    assert before.requests[sent:] == after.requests == []
    # Rows passed in as data are the caller's to send
    await first.aask_about("Explain these?", rows={"region": "east", "total": 1})
    request, = before.requests[sent:] + after.requests
    assert "east,1" in request and "total\\n35" not in request and "Thirty-five-A" not in request


async def test_an_old_cards_selection_goes_on_while_nothing_changed(source):
    model = Scripted(DESCRIBE, *total_turn("Thirty-five-A", "a"), *LATER)
    first = await aask(source, "Q1", llm=model.model)
    first.selection = first.pipeline.data
    await first.aask_about("Explain the selection?")
    assert "35" in model.requests[-1] and "Thirty-five-A" in model.requests[-1]


@pytest.mark.parametrize("pinned", [False, True])
async def test_follow_ups_resolve_the_default_model_again_but_keep_an_explicit_one(source, pinned):
    first, second = Scripted(DESCRIBE, *total_turn("35.", "a"), *LATER), Scripted(*LATER)
    answer_module._settings.update(llm=first.model)
    answer = await (aask(source, "Q1", llm=first.model) if pinned else aask(source, "Q1"))
    assert answer._llm is (first.model if pinned else None)
    sent = len(first.requests)
    answer_module._settings.update(llm=second.model)
    await answer.aretry()
    await answer.arefine("Make it red")
    await answer.aretry("Count only north.")
    if pinned:
        assert len(first.requests) == sent + 3 and second.requests == []
    else:
        assert first.requests[sent:] == [] and len(second.requests) == 3


async def test_an_ask_many_answer_follows_the_default_model_too(source):
    from lumen.ai.answer import aask_many

    first, second = Scripted(*total_turn("35.", "a")), Scripted(*LATER)
    answer_module._settings.update(llm=first.model)
    answer, = await aask_many(source, ["Q1"])
    answer_module._settings.update(llm=second.model)
    await answer.aretry()
    assert len(second.requests) == 1


@pytest.mark.parametrize("detached", [False, True])
@pytest.mark.parametrize("change", ["table", "model"])
async def test_explore_refuses_an_answer_made_for_other_data_or_another_model(change, detached):
    before, after = Scripted(DESCRIBE, *total_turn("Thirty-five-A", "a")), Scripted()
    answer_module._settings.update(llm=before.model)
    pipeline = Pipeline(source=DuckDBSource(uri=":memory:", tables=SALES_TABLES), table="orders")
    answer = await aask(pipeline, "Q1")
    if detached:
        answer._context = answer._context.detached()
    assert answer.explore()._lumen_conversation.binding == answer._context.scope
    if change == "table":
        pipeline.table = "sales"
    else:
        answer_module._settings.update(llm=after.model)
    with pytest.raises(ValueError, match="Ask again to explore"):
        answer.explore()


@pytest.mark.parametrize(("start", "end"), [("none", "sample"), ("sample", "none")])
async def test_a_sharing_change_mid_turn_stops_it_before_another_request_and_caches_nothing(source, start, end):
    def switch(info):
        sharing.param.update(share=end)
        return DESCRIBE

    model = Scripted(switch, DESCRIBE, *total_turn("Thirty-five-A", "a"))
    answer_module._answer_cache.clear()
    answer_module._settings["cache"] = True
    sharing.param.update(share=start)
    try:
        answer = await aask(source, "Total?", llm=model.model, returns=int)
        stopped = list(model.requests)
        sharing.param.update(share=start)
        again = await aask(source, "Total?", llm=model.model, returns=int)
    finally:
        sharing.param.update(share="sample", mask_pii=False)
        answer_module._answer_cache.clear()
    # The describe_table result, read under the new level, never went out
    assert len(stopped) == 1 and "north" not in stopped[0]
    assert answer.status == "error" and "sharing settings changed" in answer.error and answer.result is None
    assert not again.cached and again.status == "success" and again.result == 35
    assert "Thirty-five-A" not in repr(model.requests[1:])


SELECTIONS = {
    # How the data is given, what the first question reads, how it changes and what the next one reads
    "predicate": (lambda source, region: Pipeline(source=source, table="orders").apply_filters(
        [__import__("panel_flowdash.queryable", fromlist=["Predicate"]).Predicate("region", "eq", "north")])[0],
        15, None, 15),
    "chained": (lambda source, region: Pipeline(source=source, table="orders", filters=[region]).chain(),
                15, "filter", 20),
    # A filter given for another table, then pointed at this one
    "retargeted filter": (lambda source, region: Pipeline(source=source, table="orders", filters=[region]),
                          35, "retarget", 20),
    "chained retargeted filter": (lambda source, region: Pipeline(
        source=source, table="orders", filters=[region]).chain(), 35, "retarget", 20),
    "source tables": (lambda source, region: Pipeline(source=source, table="orders"), 35, "tables", 900),
    "source tables as a CTE": (lambda source, region: Pipeline(source=source, table="orders"), 35, "cte", 900),
    "source tables as an alias": (lambda source, region: Pipeline(source=source, table="orders"), 35, "alias", 900),
    "source tables edited in place": (
        lambda source, region: Pipeline(source=source, table="orders"), 35, "in place", 900),
    "transformed source tables": (lambda source, region: Pipeline(
        source=source, table="orders", transforms=[__import__("lumen.transforms.base", fromlist=["Iloc"]).Iloc(end=10)],
    ), 35, "tables", 900),
}


@pytest.mark.parametrize("mode", ["chat", "standalone", "detached"])
@pytest.mark.parametrize("kind", list(SELECTIONS))
async def test_what_a_pipeline_selects_now_is_what_is_asked(kind, mode):
    from lumen.filters.base import ConstantFilter

    make, first_total, change, second_total = SELECTIONS[kind]
    source = DuckDBSource(uri=":memory:", tables=dict(TABLES))
    region = ConstantFilter(field="region", **(
        {"value": "south", "table": "sales"} if change == "retarget" else {"value": "north"}
    ))
    data = make(source, region)
    model = Scripted(DESCRIBE, *total_turn("First-A", "a"), DESCRIBE, *total_turn("Second-B", "b"))
    conversation = chat(data, llm=model.model) if mode == "chat" else None
    first = await (conversation.aask("Q1") if conversation else aask(data, "Q1", llm=model.model))
    if mode == "detached":
        first._context = first._context.detached()
    sent = len(model.requests)
    if change == "filter":
        region.value = "south"
    elif change == "retarget":
        region.table = "orders"
    elif change == "tables":
        source.tables = {"orders": "SELECT * FROM (VALUES ('east', 900)) AS t(region, amount)"}
    elif change == "cte":
        source.tables = {"orders": "WITH r AS (SELECT * FROM (VALUES ('east', 900)) AS t(region, amount)) SELECT * FROM r"}
    elif change == "alias":
        source.connection.execute("CREATE TABLE new_data AS SELECT 'east' AS region, 900 AS amount")
        source.tables = {"orders": "new_data"}
    elif change == "in place":
        source.tables["orders"] = "SELECT * FROM (VALUES ('east', 900)) AS t(region, amount)"
    if change in ("tables", "cte", "alias", "in place"):
        assert source.get("orders")["amount"].sum() == second_total
    second = await (conversation.aask("Q2") if conversation else first.aretry())
    assert first.pipeline.data["total"].tolist() == [first_total]
    assert second.status == "success"
    if second_total is not None:
        assert second.pipeline.data["total"].tolist() == [second_total]
    if change is not None:
        assert second._context.conversation is not first._context.conversation
        # Neither the earlier reply nor a row the data no longer selects goes out again
        assert not [r for r in model.requests[sent:] if "First-A" in r or "north" in r]
        if conversation is not None:
            assert "Q1" not in model.requests[sent]


@pytest.mark.parametrize("switch", [False, True])
async def test_a_refinement_on_a_new_session_is_the_question_later_turns_repeat(source, switch):
    before = Scripted(*total_turn("Reply-A", "a"), [TextPart("Refined.")], [TextPart("East.")], [TextPart("Again.")])
    after = Scripted([TextPart("Refined.")], [TextPart("East.")], [TextPart("Again.")])
    answer_module._settings.update(llm=before.model)
    first = await aask(source, "ORIGINAL-QUESTION-private")
    sent = len(before.requests)
    if switch:
        answer_module._settings.update(llm=after.model)
    refined = await first.arefine("Explain the current table")
    about = await refined.aask_about("Which area?", rows={"region": "east"})
    retried = await refined.aretry()
    assert [a.status for a in (refined, about, retried)] == ["success"] * 3
    if not switch:
        # The control: the same session goes on, so the original question goes with it
        assert refined.question == "ORIGINAL-QUESTION-private"
        assert all("ORIGINAL-QUESTION-private" in r for r in before.requests[sent:])
        return
    assert before.requests[sent:] == [] and len(after.requests) == 3
    assert refined.question == retried.question == "Explain the current table"
    assert not [r for r in after.requests if "ORIGINAL-QUESTION-private" in r or "Reply-A" in r]
    # The next turn on the refined answer goes on from the instruction and its own reply
    assert "Explain the current table" in after.requests[1] and "Refined." in after.requests[1]


@pytest.mark.parametrize("chained", [False, True])
async def test_the_first_question_reads_what_a_materialized_pipeline_selects_now(chained):
    from lumen.filters.base import ConstantFilter

    source = DuckDBSource(uri=":memory:", tables=dict(TABLES))
    region = ConstantFilter(field="region", value="south", table="sales")
    parent = Pipeline(source=source, table="orders", filters=[region])
    data = parent.chain() if chained else parent
    assert data.data["amount"].sum() == 35
    # Nothing reports this change, so the frames held above still hold every region
    region.table = "orders"
    model = Scripted(DESCRIBE, *total_turn("South.", "a"))
    answer = await aask(data, "Total?", llm=model.model)
    assert answer.pipeline.data["total"].tolist() == [20]
    assert not [r for r in model.requests if "north" in r]


def _openai(**settings):
    from openai import AsyncOpenAI
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    return OpenAIChatModel("gpt-4o", provider=OpenAIProvider(openai_client=AsyncOpenAI(**settings)))


def _google(key):
    pytest.importorskip("google.genai")
    from pydantic_ai.models.google import GoogleModel
    from pydantic_ai.providers.google import GoogleProvider

    return GoogleModel("gemini-2.0-flash", provider=GoogleProvider(api_key=key))


def _bedrock(secret):
    pytest.importorskip("boto3")
    from pydantic_ai.models.bedrock import BedrockConverseModel
    from pydantic_ai.providers.bedrock import BedrockProvider

    return BedrockConverseModel("us.amazon.nova-micro-v1:0", provider=BedrockProvider(
        region_name="us-east-1", aws_access_key_id="dummy-id", aws_secret_access_key=secret,
    ))


@pytest.mark.parametrize("make", [
    lambda value: _openai(api_key=value),
    lambda value: _openai(api_key="dummy", organization=value),
    lambda value: _openai(api_key="dummy", project=value),
    _google,
    _bedrock,
], ids=["openai key", "openai organization", "openai project", "google key", "bedrock secret"])
def test_clients_acting_as_another_account_never_share_a_cache_entry(source, make):
    from lumen.ai.answer import _cache_key

    def key(model):
        return _cache_key(source, "Total?", AgentBackend(model, source), None)

    assert key(make("dummy-a")) == key(make("dummy-a"))
    assert key(make("dummy-a")) != key(make("dummy-b"))


def _openai_project_header(project):
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    pytest.importorskip("openai")
    from openai import AsyncOpenAI

    return OpenAIChatModel(
        "gpt-4o", provider=OpenAIProvider(openai_client=AsyncOpenAI(api_key="dummy")),
        settings={"extra_headers": {"OpenAI-Project": project}},
    )


def test_request_settings_that_name_another_account_never_share_a_cache_entry(source):
    from lumen.ai.answer import _cache_key

    def key(model):
        return _cache_key(source, "Total?", AgentBackend(model, source), None)

    assert key(_openai_project_header("dummy-a")) == key(_openai_project_header("dummy-a"))
    assert key(_openai_project_header("dummy-a")) != key(_openai_project_header("dummy-b"))


def test_a_client_with_a_key_provider_is_never_cached(source):
    from lumen.ai._agent_backend import model_identity
    from lumen.ai.answer import _cache_key

    async def provide():
        return "dummy-a"

    model = _openai(api_key=provide)
    assert model_identity(model) is None
    assert _cache_key(source, "Total?", AgentBackend(model, source), None) is None


def test_a_client_whose_account_is_unknown_is_never_cached(source):
    from pydantic_ai.models.fallback import FallbackModel

    from lumen.ai._agent_backend import model_identity
    from lumen.ai.answer import _cache_key

    model = FallbackModel(_openai(api_key="dummy-a"), _openai(api_key="dummy-b"))
    assert model_identity(model) is None
    assert _cache_key(source, "Total?", AgentBackend(model, source), None) is None


@pytest.mark.parametrize("in_chat", [False, True])
@pytest.mark.parametrize("pinned", [False, True])
def test_a_document_follow_up_never_carries_its_permission_to_another_model(library, reader, in_chat, pinned):
    model, prompts = reader
    other = Scripted()
    answer_module._settings.update(llm=model)
    options = dict(documents=library, allow_document_text=True, **({"llm": model} if pinned else {}))
    first = chat(**options).ask("Which basin?") if in_chat else ask("Which basin?", **options)
    assert first.status == "success"
    answer_module._settings.update(llm=other.model)
    if pinned:
        assert first.retry().status == first.refine("What day?").status == "success"
        assert len(prompts) == 3
    else:
        for follow_up in (first.retry, lambda: first.refine("What day?")):
            with pytest.raises(ValueError, match="allow_document_text=True"):
                follow_up()
        assert len(prompts) == 1
    assert other.requests == []


@pytest.mark.parametrize("change", [None, "project", "api_key", "base_url"])
def test_document_text_permission_follows_the_account_the_client_acts_as(library, change):
    from lumen.ai.answer import _document_backend

    model = _openai(api_key="dummy-a", project="project-a")
    backend = AgentBackend(model, None, documents=library, allow_document_text=True)
    assert backend.document_access.permits(model)
    if change == "base_url":
        model.client.base_url = "http://localhost:1/v1"
    elif change is not None:
        setattr(model.client, change, "dummy-b")
    if change is None:
        assert _document_backend(backend, model) is backend
        return
    assert not backend.document_access.permits(model)
    with pytest.raises(ValueError, match="allow_document_text=True"):
        _document_backend(backend, model)


@pytest.mark.parametrize("in_chat", [False, True])
def test_a_document_follow_up_without_text_goes_to_the_current_default_model(library, reader, in_chat):
    model, prompts = reader
    other = Scripted()
    answer_module._settings.update(llm=model)
    first = chat(documents=library).ask("Which basin?") if in_chat else ask("Which basin?", documents=library)
    answer_module._settings.update(llm=other.model)
    retried = first.retry()
    assert retried._backend.model is other.model and not retried._backend.allow_document_text
    assert prompts == [] and other.requests == []
