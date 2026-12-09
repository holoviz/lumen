from typing import get_args
from unittest.mock import patch

import pandas as pd
import pytest

try:
    import lumen.ai  # noqa
except ModuleNotFoundError:
    pytest.skip("lumen.ai could not be imported, skipping tests.", allow_module_level=True)

import lumen.ai.answer as answer_module

from lumen.ai._legacy_backend import LegacyBackend
from lumen.ai.agents import ChatAgent, SQLAgent, VegaLiteAgent
from lumen.ai.answer import (
    Answer, aask, chat, clear_cache,
)
from lumen.ai.coordinator import Plan, Planner
from lumen.ai.coordinator.planner import make_plan_model
from lumen.ai.editors import VegaLiteEditor
from lumen.ai.models import ReplaceLine, RetrySpec
from lumen.ai.report import ActorTask
from lumen.ai.usage import Usage, record_usage
from lumen.pipeline import Pipeline
from lumen.sources.data import read
from lumen.tests.ai.conftest import MockLLM
from lumen.views.base import VegaLiteView


def _chat_only(llm):
    PlanModel = make_plan_model(["ChatAgent", "SQLAgent"], [])
    (StepModel,) = get_args(PlanModel.__annotations__["steps"])
    plan = PlanModel(
        chain_of_thought="Explain", title="Explain",
        steps=[StepModel(actor="ChatAgent", instruction="Explain", title="Explain")],
    )
    llm.set_responses([plan, "Three rows."])


def _messages(question):
    return [{"role": "user", "content": question}]


@pytest.fixture(autouse=True)
def fresh_settings(monkeypatch):
    monkeypatch.setattr(answer_module, "_settings", {"agents": None, "llm": None, "cache": False})
    clear_cache()
    yield
    clear_cache()


@pytest.fixture
def frame_source():
    return read({"tiny": pd.DataFrame({"category": ["A", "B", "A"], "value": [10.5, 20.0, 7.5]})})


@pytest.fixture
def backend(llm, frame_source):
    return LegacyBackend(Planner(llm=llm, agents=[ChatAgent(), SQLAgent()], headless=True), frame_source)


async def test_an_answer_holds_the_backend_that_answered_it(llm, frame_source):
    _chat_only(llm)
    answer = await aask(frame_source, "How many rows?", llm=llm, agents=[ChatAgent(), SQLAgent()])
    assert answer.status == "success"
    assert isinstance(answer._backend, LegacyBackend)
    assert answer._backend.source is frame_source and answer._backend.planner.llm is llm


async def test_a_chat_follow_up_is_answered_on_the_legacy_backend(llm, frame_source):
    conversation = chat(frame_source, llm=llm, agents=[ChatAgent(), SQLAgent()])
    _chat_only(llm)
    first = await conversation.aask("How many rows?")
    _chat_only(llm)
    second = await conversation.aask("And now?")
    assert isinstance(first._backend, LegacyBackend) and isinstance(second._backend, LegacyBackend)


async def test_respond_returns_the_state_a_follow_up_goes_on_from(llm, backend):
    _chat_only(llm)
    first, state = await backend.respond("How many rows?", _messages("How many rows?"))
    assert first.status == "success" and first._backend is backend
    assert first._context is state and state["source"] is backend.source
    keys = set(state)
    _chat_only(llm)
    second, after = await backend.respond("And now?", _messages("And now?"), state)
    assert second.status == "success"
    # The follow-up works on a copy, so the first answer's state stays as it was
    assert after is not state and set(state) == keys


async def test_respond_with_confirm_returns_a_planned_answer_on_the_backend(llm, backend):
    _chat_only(llm)
    planned, _ = await answer_module._respond(
        backend, "How many rows?", _messages("How many rows?"), None, None, None, confirm=True,
    )
    assert planned.status == "planned" and planned._backend is backend
    assert (await planned.arun()).status == "success" and planned._backend is backend


async def test_a_planning_failure_is_an_error_answer_on_the_backend(llm, backend):
    llm.set_responses([RuntimeError("provider down")])
    answer, _ = await backend.respond("How many rows?", _messages("How many rows?"))
    assert answer.status == "error" and answer._backend is backend


def test_the_fingerprint_follows_the_model_and_agent_settings(frame_source):
    def fingerprint(llm, agents):
        return LegacyBackend(Planner(llm=llm, agents=agents, headless=True), frame_source).fingerprint()

    same = fingerprint(MockLLM(), [VegaLiteAgent()])
    assert fingerprint(MockLLM(), [VegaLiteAgent()]) == same
    assert fingerprint(MockLLM(model_kwargs={"default": {"model": "other"}}), [VegaLiteAgent()]) != same
    assert fingerprint(MockLLM(), [VegaLiteAgent(n_doc_pages=0)]) != same


async def test_a_cached_answer_keeps_its_backend(llm, frame_source):
    answer_module._settings["cache"] = True
    _chat_only(llm)
    first = await aask(frame_source, "How many rows?", llm=llm, agents=[ChatAgent(), SQLAgent()])
    hit = await aask(frame_source, "How many rows?", llm=llm, agents=[ChatAgent(), SQLAgent()])
    assert hit.cached and hit._backend is first._backend


async def test_refine_on_the_backend_changes_the_chart(llm, backend, frame_source):
    view = VegaLiteView(
        pipeline=Pipeline(source=frame_source, table="tiny"),
        spec={"mark": "bar", "encoding": {
            "x": {"field": "category", "type": "nominal"},
            "y": {"field": "value", "type": "quantitative"},
        }},
    )
    answer = Answer(
        backend=backend, editor=VegaLiteEditor(component=view), llm=llm,
        plan=Plan(ActorTask(VegaLiteAgent(n_doc_pages=0), title="Chart", instruction="Chart"), title="Chart"),
        question="Value by category?", source=frame_source, spec=view.spec, sql="SELECT * FROM tiny",
        status="success", value="B is largest.", view=view,
    )
    llm.set_responses([RetrySpec(chain_of_thought="Change the mark", edits=[ReplaceLine(line_no=8, line="mark: line")])])
    refined = await backend.refine(answer, "Use a line")
    assert refined.spec["mark"] == "line" and refined._backend is backend


async def test_refining_an_answer_goes_through_its_backend(llm, backend, frame_source):
    view = VegaLiteView(
        pipeline=Pipeline(source=frame_source, table="tiny"),
        spec={"mark": "bar", "encoding": {
            "x": {"field": "category", "type": "nominal"},
            "y": {"field": "value", "type": "quantitative"},
        }},
    )
    answer = Answer(
        backend=backend, editor=VegaLiteEditor(component=view), llm=llm,
        plan=Plan(ActorTask(VegaLiteAgent(n_doc_pages=0), title="Chart", instruction="Chart"), title="Chart"),
        question="Value by category?", source=frame_source, spec=view.spec, sql="SELECT * FROM tiny",
        status="success", value="B is largest.", view=view,
    )
    llm.set_responses([RetrySpec(chain_of_thought="Change the mark", edits=[ReplaceLine(line_no=8, line="mark: line")])])
    with patch.object(backend, "refine", wraps=backend.refine) as refine:
        refined = await answer.arefine("Use a line")
    refine.assert_awaited_once_with(answer, "Use a line")
    assert refined.spec["mark"] == "line"


async def test_typed_on_the_backend_reads_a_one_cell_result_without_a_call(llm, backend):
    source = read({"n": pd.DataFrame({"n": [3]})})
    answer = Answer(
        backend=backend, llm=llm, pipeline=Pipeline(source=source, table="n"),
        question="How many rows?", source=source, status="success", value="Three.",
    )
    with patch.object(llm, "invoke", side_effect=AssertionError("a one-cell result needs no call")):
        await backend.typed(answer, int)
    assert answer.result == 3 and answer._returns is int


async def test_explore_on_the_backend_opens_the_ui(llm, backend):
    _chat_only(llm)
    answer, _ = await backend.respond("How many rows?", _messages("How many rows?"))
    ui = backend.explore(answer)
    assert ui.llm is llm


async def test_exploring_an_answer_goes_through_its_backend(llm, backend):
    _chat_only(llm)
    answer, _ = await backend.respond("How many rows?", _messages("How many rows?"))
    with patch.object(backend, "explore", wraps=backend.explore) as explore:
        ui = answer.explore()
    explore.assert_called_once_with(answer)
    assert ui.llm is llm


async def test_running_a_planned_answer_goes_through_its_backend(llm, backend):
    _chat_only(llm)
    planned, state = await answer_module._respond(
        backend, "How many rows?", _messages("How many rows?"), None, None, None, confirm=True,
    )
    assert planned._pending is state
    with patch.object(backend, "run", wraps=backend.run) as run:
        await planned.arun()
    run.assert_awaited_once_with(planned, state)
    assert planned.status == "success" and planned._pending is None


async def test_a_run_that_raises_keeps_the_planned_answer_runnable(llm, backend):
    _chat_only(llm)
    planned, state = await answer_module._respond(
        backend, "How many rows?", _messages("How many rows?"), None, None, None, confirm=True,
    )
    with patch.object(backend, "run", side_effect=RuntimeError("cancelled")):
        with pytest.raises(RuntimeError, match="cancelled"):
            await planned.arun()
    assert planned._pending is state and planned.status == "planned"
    assert (await planned.arun()).status == "success" and planned._pending is None


def test_usage_on_the_backend_collects_calls_inside_the_block(llm, backend):
    with backend.usage() as usage:
        record_usage(llm, llm.usage, Usage("mock", 100, 10))
    record_usage(llm, llm.usage, Usage("mock", 9999, 9999))
    assert (usage.input_tokens, usage.output_tokens) == (100, 10)
