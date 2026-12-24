"""The FlowDash agent as an eval subject, recorded sessions as cases, and cassette playback."""

import asyncio
import contextlib
import json
import re

from pathlib import Path

import panel_flowdash
import pytest
import yaml

from panel_agents.adapters.cassette import Cassette
from panel_agents.adapters.model_trace import load_messages
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RequestUsage
from pydantic_evals import Case, Dataset

from lumen.agent import AgentSession
from lumen.agent.evals import FlowDashSubject, agent_fingerprint, usage
from lumen.agent.sessions import (
    dump_session, load_session, save_session, session_case,
)
from lumen.evals.cases import Expected, Inputs
from lumen.evals.results import Output
from lumen.evals.runner import artifacts_path, evaluate
from lumen.evals.scoring import CheckResult
from lumen.evals.subjects import resolve_subject
from lumen.flowdash import DECKGL_ID, SQL_ID, current_views

from .cases import DATASET, metrics, source

try:
    from pydantic_ai.models.openai import OpenAIResponsesModel  # noqa: F401
    PYDANTIC_AI_OPENAI_AVAILABLE = True
except ImportError:
    # conda-forge's instructor pins openai<3.0 (pixi.toml's `ai` feature), but
    # pydantic-ai's openai/openrouter models need openai>=3.26.
    PYDANTIC_AI_OPENAI_AVAILABLE = False

SESSIONS = Path(__file__).parent / "sessions"
SESSION_NAMES = sorted(path.stem for path in SESSIONS.glob("*.yaml"))


def scripted(*responses):
    def respond(messages, info):
        count = sum(isinstance(message, ModelResponse) for message in messages)
        return ModelResponse(parts=list(responses[count % len(responses)]))

    return FunctionModel(respond, model_name="gpt-6-luna")


def by_name(*names):
    return [case for case in DATASET.cases if case.name in names]


def test_flowdash_subject_is_registered_and_offline_with_a_model():
    subject = resolve_subject("flowdash", model=scripted([TextPart("x")]))
    assert isinstance(subject, FlowDashSubject)
    assert subject.supports_architecture is False
    assert subject.requires_api_key is False
    assert resolve_subject("flowdash").requires_api_key is True


@pytest.mark.skipif(not PYDANTIC_AI_OPENAI_AVAILABLE,
                     reason="conda-forge's instructor caps openai<3.0, below what pydantic-ai's openai support needs")
def test_openrouter_models_are_built_as_the_app_builds_them():
    from pydantic_ai.models.openai import OpenAIResponsesModel
    from pydantic_ai.models.openrouter import OpenRouterModel

    subject = FlowDashSubject()
    for name in ("anthropic/claude-haiku-5.5", "ibm-granite/granite-4.2-8b", "google/gemini-3.8-flash"):
        assert isinstance(subject.build_model(name, provider="openrouter", api_key="x"), OpenRouterModel)
    assert subject.settings == {"model_settings": {"thinking": False, "max_tokens": 1000, "cache": True}}
    assert isinstance(subject.build_model("gpt-6-luna", api_key="x"), OpenAIResponsesModel)
    assert subject.settings == {"model_settings": {"openai_reasoning_effort": "none", "max_tokens": 1000}}
    assert "openai_azure" in FlowDashSubject().settings["model_settings"]


def test_fingerprint_hashes_agent_surface_without_a_run():
    subject = FlowDashSubject()
    assert subject.fingerprint() == agent_fingerprint()
    assert len(subject.fingerprint()) == 16


async def test_subject_scored_end_to_end_on_outcomes(tmp_path):
    model = scripted(
        [ToolCallPart("list_tables", {})],
        [ToolCallPart("add_sql", {"source": "data", "name": "amount_by_category",
                                  "sql": "SELECT category, SUM(amount) AS total FROM sales GROUP BY category"})],
        [ToolCallPart("add_chart", {"data": "amount_by_category", "name": "amount_chart", "spec": {
            "mark": "bar", "encoding": {"x": {"field": "category", "type": "nominal"},
                                        "y": {"field": "total", "type": "quantitative"}}}})],
        [TextPart("A totals 15 and B 20.")],
    )
    subject = FlowDashSubject(model=model)
    dataset = Dataset[Inputs, Output, Expected](
        name="flowdash", cases=by_name("sales_by_category", "sales_chart", "agent_table_list", "validation_incomplete"),
        evaluators=[CheckResult()],
    )
    output = tmp_path / "flowdash.json"
    report = await evaluate(subject.build_model("gpt-6-luna"), dataset, source, output, subject=subject, scoring="all")
    cases = {case.name: case for case in report.cases}

    assert not report.failures
    assert {name: r.value for name, r in cases["sales_by_category"].assertions.items()} == {
        "all_turns_completed": True, "status": True, "output": True, "rows": True}
    assert {name: r.value for name, r in cases["sales_chart"].assertions.items()} == {
        "all_turns_completed": True, "status": True, "output": True, "chart_mark": True}
    assert cases["agent_table_list"].assertions["listing"].value is True
    assert not cases["validation_incomplete"].assertions

    saved = json.loads(output.read_text())
    assert saved["run"]["subject"] == "flowdash"
    assert saved["run"]["scoring"] == "outcome"
    assert saved["run"]["subject_fingerprint"] == agent_fingerprint()
    # The scripted model is no OpenAI model, so it gets the other providers' settings.
    assert saved["run"]["settings"]["subject_settings"] == {"model_settings": {"thinking": False, "max_tokens": 1000, "cache": True}}
    turn = next(case for case in saved["cases"] if case["name"] == "sales_chart")["turns"][0]
    assert turn["chart_marks"] == ["bar"]
    assert turn["chart_encodings"] == [{"x": {"field": "category", "type": "nominal"},
                                        "y": {"field": "total", "type": "quantitative"}}]
    assert sorted(turn["rows"]) == [["A", 15.0], ["B", 20.0]]
    assert [call["name"] for call in turn["tool_calls"]] == ["list_tables", "add_sql", "add_chart"]
    assert turn["usage"]["input_tokens"] > 0 and turn["usage"]["cost_usd"] > 0
    sidecar = [json.loads(line) for line in artifacts_path(output).read_text().splitlines()]
    artifacts = next(line for line in sidecar if line["name"] == "sales_chart")["artifacts"][0]
    assert "amount_chart:\n    component: Views/VegaLite" in artifacts["graph"]
    assert artifacts["messages"][0]["parts"][0]["content"] == "Plot the total amount by category as a bar chart."


async def test_seeded_query_is_placed_before_the_prompt():
    seen = {}

    def respond(messages, info):
        count = sum(isinstance(m, ModelResponse) for m in messages)
        if count == 0:
            return ModelResponse(parts=[ToolCallPart("list_tables", {})])
        if count == 1:
            seen["tables"] = messages[-1].parts[0].content
            return ModelResponse(parts=[ToolCallPart("add_chart", {"data": "result", "name": "chart", "spec": {
                "mark": "bar", "encoding": {"x": {"field": "category", "type": "nominal"},
                                            "y": {"field": "total", "type": "quantitative"}}}})])
        return ModelResponse(parts=[TextPart("Charted.")])

    subject = FlowDashSubject(model=FunctionModel(respond))
    case = by_name("agent_vega_bar")[0]
    output = await subject.run(case.inputs, subject.build_model("x"), source(case.inputs))

    assert "- result (SQL; columns: category, total)" in seen["tables"]
    turn = output.turns[0]
    assert turn.status == "success"
    assert turn.chart_marks == ["bar"]
    assert turn.sql.startswith("SELECT category, SUM(amount)")
    assert sorted(turn.rows) == [["A", 15.0], ["B", 20.0]]


async def test_run_error_is_reported_with_usage():
    subject = FlowDashSubject(model=scripted([ToolCallPart("add_sql", {"source": "data", "name": "x", "sql": "SELECT nope FROM sales"})]))
    case = by_name("sales_total")[0]
    output = await subject.run(case.inputs, subject.build_model("x"), source(case.inputs))

    turn = output.turns[0]
    assert turn.status == "error"
    assert "retries" in turn.task_errors[0]
    assert turn.usage.input_tokens > 0


def test_session_round_trip(tmp_path):
    for name in SESSION_NAMES:
        session = load_session(SESSIONS / f"{name}.yaml")
        assert dump_session(session) == (SESSIONS / f"{name}.yaml").read_text()


def test_session_becomes_case_with_rerun_expectations():
    case = session_case(SESSIONS / "paid_by_region.yaml", source)

    assert case.name == "session_paid_by_region"
    assert case.inputs.fixture == "commerce"
    assert case.inputs.prompts == ["What is the total paid order amount per region?", "Only keep the west region."]
    expected = case.metadata
    assert [sorted(rows) for rows in expected.turn_rows] == [[["east", 65.0], ["west", 40.0]], [["west", 40.0]]]
    assert expected.rows == [["west", 40.0]]
    assert expected.columns is None
    assert expected.turn_tables == ["orders", "orders"]
    assert session_case(SESSIONS / "paid_by_region.yaml", source, columns=True).metadata.columns[0] == "region"

    top = session_case(SESSIONS / "top_customer.yaml", source).metadata
    assert top.rows == [["Ada", 2]]

    chart = session_case(SESSIONS / "sales_chart.yaml", source).metadata
    assert chart.chart_mark == "bar"
    assert [sorted(rows) for rows in chart.turn_rows] == [[["A", 15.0], ["B", 20.0]]] * 2


def test_map_session_places_a_deckgl_map_of_its_query():
    session = load_session(SESSIONS / "turbines_map.yaml")
    # The session was recorded under the map's former id and input name, which load as the current ones.
    dashboard = current_views(yaml.safe_load(session.turns[-1].dashboard))
    (name,) = [name for name, node in dashboard["nodes"].items() if node["component"] == DECKGL_ID]
    (edge,) = [edge for edge in dashboard["edges"] if edge["to"] == f"{name}.data"]
    sql = dashboard["nodes"][edge["from"].split(".")[0]]
    assert sql["component"] == SQL_ID and "xlong" in sql["config"]["sql"] and "ylat" in sql["config"]["sql"]
    # The map reads the coordinates the query returns, under their own names or aliases.
    (layer,) = dashboard["nodes"][name]["config"]["spec"]["layers"]
    x, y = re.fullmatch(r"@@=\[(\w+), *(\w+)\]", layer["getPosition"]).groups()
    assert re.search(rf"\b{x}\b", sql["config"]["sql"]) and re.search(rf"\b{y}\b", sql["config"]["sql"])
    expected = session_case(SESSIONS / "turbines_map.yaml", source).metadata
    assert len(expected.rows) == 5 and expected.chart_mark is None


def recorded_fingerprints(name):
    return {
        (message.metadata or {}).get("panel_agents", {}).get("fingerprint")
        for message in load_messages(SESSIONS / f"{name}.trace.jsonl") if isinstance(message, ModelResponse)
    }


STALE = (
    "The recorded sessions were made with another agent surface (fingerprints {recorded}, now {current}): "
    "the agent's instructions or tool schemas changed, possibly through an upstream panel-flowdash docstring. "
    "Record them again with `python -m tests.evals.record_sessions` and review the answers."
)


def stale_sessions():
    current = agent_fingerprint()
    recorded = set().union(*(recorded_fingerprints(name) for name in SESSION_NAMES))
    return None if recorded == {current} else STALE.format(recorded=sorted(map(str, recorded)), current=current)


def test_recorded_sessions_match_agent_surface():
    recorded = json.loads((SESSIONS / "recorded.json").read_text()).get("panel_flowdash")
    if stale_sessions() is not None and recorded != panel_flowdash.__version__:
        pytest.skip(f"Recorded against panel-flowdash {recorded}, whose tools differ from {panel_flowdash.__version__}'s.")
    assert stale_sessions() is None, stale_sessions()


@pytest.fixture
def playback():
    if (reason := stale_sessions()) is not None:
        pytest.skip("Stale cassette, see test_recorded_sessions_match_agent_surface")
    return reason


def structure(dashboard: str) -> dict:
    """A dashboard without its edit history, whose ids and times differ on every run."""
    data = yaml.safe_load(dashboard)
    data.pop("turns", None)
    for node in data.get("nodes", {}).values():
        node.pop("origin", None)
    return data


def fixture(inputs):
    data = source(inputs)
    # Tool results show rows in the engine's order, which only one thread keeps stable.
    data._connection.execute("SET threads TO 1")
    return data


@pytest.mark.parametrize("name", SESSION_NAMES)
async def test_cassette_playback_rebuilds_recorded_graph(playback, name):
    session = load_session(SESSIONS / f"{name}.yaml")
    cassette = Cassette.from_trace(SESSIONS / f"{name}.trace.jsonl", strict=True)
    inputs = Inputs(session.questions, fixture=session.fixture)
    run = AgentSession(fixture(inputs), cassette, metrics=metrics(inputs))
    try:
        turns = [await run.ask(question) for question in session.questions]
    finally:
        run.close()

    assert [turn.error for turn in turns] == [None] * len(turns)
    assert cassette.remaining == 0
    assert [structure(turn.graph) for turn in turns] == [structure(turn.dashboard) for turn in session.turns]
    assert [[*turn.nodes, *turn.changed] for turn in turns] == [turn.nodes for turn in session.turns]


@pytest.mark.parametrize("name", SESSION_NAMES)
async def test_session_scored_by_harness_on_cassette(playback, name):
    subject = FlowDashSubject(cassette=SESSIONS / f"{name}.trace.jsonl", metrics=metrics)
    case = session_case(SESSIONS / f"{name}.yaml", fixture, metrics_factory=metrics)
    dataset = Dataset[Inputs, Output, Expected](name="sessions", cases=[case], evaluators=[CheckResult()])
    report = await evaluate(subject.build_model("cassette"), dataset, fixture, subject=subject)

    assert not report.failures
    assert all(result.value for result in report.cases[0].assertions.values())


async def test_rerun_during_live_session_keeps_its_source():
    live = AgentSession(source(Inputs(["x"], fixture="sales")), scripted([TextPart("ok")]))
    try:
        session_case(SESSIONS / "paid_by_region.yaml", source)
        live.ops.replace_yaml(live.ops.get_dashboard())
        assert live.ops.node_output("data", "source") is live.source
    finally:
        live.close()


def test_recorded_sessions_hold_no_credentials_or_local_paths():
    for path in SESSIONS.iterdir():
        text = path.read_text()
        for needle in ("/Users/", "/home/", "/private/", "sk-", "api_key", "Bearer "):
            assert needle not in text, f"{needle!r} in {path.name}"
        if path.suffix in (".jsonl", ".yaml"):
            assert load_messages(path) if path.suffix == ".jsonl" else load_session(path)


async def test_save_session_writes_loadable_file(tmp_path):
    model = scripted(
        [ToolCallPart("list_tables", {})],
        [ToolCallPart("add_sql", {"source": "data", "name": "total", "sql": "SELECT SUM(amount) AS total FROM sales"})],
        [TextPart("35")],
    )
    inputs = Inputs(["Total?"])
    run = AgentSession(source(inputs), model)
    try:
        turns = [await run.ask("Total?")]
    finally:
        run.close()
    save_session(tmp_path / "total.yaml", turns, "sales")
    case = session_case(tmp_path / "total.yaml", source)
    assert case.metadata.rows == [[35.0]]
    assert isinstance(case, Case)


async def test_timed_out_case_keeps_its_usage(tmp_path):
    answering = asyncio.Event()

    async def respond(messages, info):
        if sum(isinstance(m, ModelResponse) for m in messages) == 0:
            return ModelResponse(parts=[ToolCallPart("list_tables", {})])
        answering.set()
        await asyncio.Event().wait()

    class TimesOut(FlowDashSubject):
        """
        Times out while the model answers the second request, as the harness's
        deadline would: a deadline in seconds can pass before the first answer
        on a busy machine, leaving no usage to keep.
        """

        async def run(self, *args, **kwargs):
            run = asyncio.ensure_future(super().run(*args, **kwargs))
            waiting = asyncio.ensure_future(answering.wait())
            await asyncio.wait([run, waiting], return_when=asyncio.FIRST_COMPLETED)
            waiting.cancel()
            if run.done():
                return run.result()
            run.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await run
            raise TimeoutError

    subject = TimesOut(model=FunctionModel(respond, model_name="gpt-6-luna"))
    dataset = Dataset[Inputs, Output, Expected](name="timeout", cases=by_name("sales_total"), evaluators=[CheckResult()])
    output = tmp_path / "timeout.json"
    await evaluate(subject.build_model("x"), dataset, source, output, subject=subject, prompt_timeout=60)
    (case,) = json.loads(output.read_text())["cases"]
    assert case["turns"][0]["status"] == "timeout"
    assert case["usage"]["input_tokens"] > 0
    assert subject._session is None


async def test_partial_usage_belongs_to_the_current_case():
    subject = FlowDashSubject(model=scripted([TextPart("ok")]))
    case = by_name("sales_total")[0]
    await subject.run(case.inputs, subject.build_model("x"), source(case.inputs))
    assert subject.partial_usage().input_tokens > 0
    assert subject._session is None

    class Boom(Exception):
        pass

    def fail(*args, **kwargs):
        raise Boom()

    from lumen.agent import evals as agent_evals

    original = agent_evals.AgentSession
    agent_evals.AgentSession = fail
    try:
        with pytest.raises(Boom):
            await subject.run(case.inputs, subject.build_model("x"), source(case.inputs))
    finally:
        agent_evals.AgentSession = original
    assert subject.partial_usage() is None


def test_usage_counts_requests_and_prices_the_first_uncached_when_cold():
    responses = [ModelResponse(parts=[TextPart("x")], model_name="gpt-6-luna",
                               usage=RequestUsage(input_tokens=n, output_tokens=10, cache_read_tokens=cached))
                 for n, cached in [(1000, 800), (2000, 1500)]]
    warm, cold = usage(responses), usage(responses, first=True)

    assert warm.requests == cold.requests == 2
    assert warm.cost_usd == pytest.approx(((200 + 500) * 0.10 + 2300 * 0.01 + 20 * 0.50) / 1_000_000)
    assert warm.cold_cost_usd == pytest.approx(warm.cost_usd)
    assert cold.cold_cost_usd == pytest.approx(warm.cost_usd + 800 * (0.10 - 0.01) / 1_000_000)


@pytest.fixture
def normalized(monkeypatch):
    """The responses the subject turns into request records; pricing them as the app does fails."""
    from lumen.agent import evals as agent_evals, headless

    calls = []
    original = agent_evals.response_tokens

    def counting(response, cost=None):
        calls.append(response)
        return original(response, cost)

    def priced(response):
        raise AssertionError("Evals price requests by their own policy")

    monkeypatch.setattr(agent_evals, "response_tokens", counting)
    monkeypatch.setattr(headless, "_response_usage", priced)
    return calls


async def test_each_request_is_normalized_once(normalized):
    subject = FlowDashSubject(model=scripted([ToolCallPart("list_tables", {})], [TextPart("ok")]))
    inputs = Inputs(["What tables are there?", "And again?"], fixture="sales")
    output = await subject.run(inputs, subject.build_model("x"), source(inputs))

    assert [turn.usage.requests for turn in output.turns] == [2, 2]
    assert output.usage.requests == len(normalized) == 4
    assert subject.partial_usage() == output.usage
    assert len(normalized) == 4


async def test_timed_out_request_is_normalized_once(normalized, tmp_path):
    answering = asyncio.Event()

    async def respond(messages, info):
        if sum(isinstance(m, ModelResponse) for m in messages) == 0:
            return ModelResponse(parts=[ToolCallPart("list_tables", {})])
        answering.set()
        await asyncio.Event().wait()

    subject = FlowDashSubject(model=FunctionModel(respond, model_name="gpt-6-luna"))
    case = by_name("sales_total")[0]
    task = asyncio.create_task(subject.run(case.inputs, subject.build_model("x"), source(case.inputs)))
    await asyncio.wait_for(answering.wait(), timeout=30)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert subject.partial_usage().requests == len(normalized) == 1
    assert len(normalized) == 1


async def test_setup_failures_do_not_report_the_previous_cases_usage(tmp_path):
    from .cases import documents

    def broken_source(inputs):
        if inputs.fixture == "broken":
            raise ValueError("source unavailable")
        return source(Inputs(inputs.prompts, fixture="sales" if inputs.fixture == "broken_documents" else inputs.fixture))

    def broken_documents(inputs):
        if inputs.fixture == "broken_documents":
            raise ValueError("documents unavailable")
        return documents(inputs)

    cases = [
        *by_name("sales_total"),
        Case(name="broken_source", inputs=Inputs(["Total?"], fixture="broken"), metadata=Expected(rows=[[35]])),
        Case(name="broken_documents", inputs=Inputs(["Returns?"], fixture="broken_documents"),
             metadata=Expected(document_contains=["30 days"])),
    ]
    subject = FlowDashSubject(model=scripted([TextPart("ok")]))
    dataset = Dataset[Inputs, Output, Expected](name="setup", cases=cases, evaluators=[CheckResult()])
    output = tmp_path / "setup.json"
    await evaluate(subject.build_model("x"), dataset, broken_source, output, documents_factory=broken_documents,
                   subject=subject)

    ok, no_source, no_documents = json.loads(output.read_text())["cases"]
    assert ok["usage"]["requests"] == 1
    for failed, message in ((no_source, "source unavailable"), (no_documents, "documents unavailable")):
        assert failed["usage"] is None
        assert failed["turns"][0]["usage"] is None
        assert failed["turns"][0]["task_errors"] == [f"ValueError: {message}"]
