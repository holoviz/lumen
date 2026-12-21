import json

import httpx
import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pydantic_ai")

from panel_flowdash import FlowDash, decisions as fd_decisions, model_node
from panel_flowdash.agent import DashboardOps
from panel_flowdash.ai import ModelEntry, UsageLedger
from panel_flowdash.decisions import Question
from panel_flowdash.model_node import CONTEXT_KEY, ModelService
from panel_flowdash.project import ProjectError
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from lumen import decision_models
from lumen.flowdash import COMPONENTS, SQL_ID, bind_source
from lumen.flowdash.app import build_routes
from lumen.flowdash.decisions import (
    LumenDecisionProvider, decision_provider, flowdash_answer, lumen_question,
)
from lumen.flowdash.project import load_project
from lumen.sources.duckdb import DuckDBSource

MODEL = "Models/Model"
JEV = "openrouter:~typesafe/jev-latest"
AI = {"providers": {"openrouter": {"api_key": "${FLOWDASH_AI_OPENROUTER_KEY}"}}}
GENES = "SELECT * FROM (VALUES ('EGFR', 0.95, 'a'), ('KRAS', 0.55, 'b'), ('MET', 0.91, 'a')) AS t(gene, hr, kind)"


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    model_node._CACHE.clear()
    fd_decisions._ROW_CACHE.clear()
    monkeypatch.setattr(model_node, "estimate_cost", lambda *_a: None)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("FLOWDASH_AI_OPENROUTER_KEY", "project-key")
    yield
    model_node._CACHE.clear()
    fd_decisions._ROW_CACHE.clear()


@pytest.fixture
def jev(monkeypatch):
    """OpenRouter's decisions endpoint: a Noul's p is the row's ``hr``; set ``fail`` to answer 401."""

    class Endpoint:
        fail = False
        requests: list = []

    def handler(request):
        Endpoint.requests.append(request)
        if Endpoint.fail:
            return httpx.Response(401, json={"error": "revoked"})
        body = json.loads(request.content)
        state = body["state"]
        [(name, question)] = body["questions"].items()
        if question["type"] == "noul":
            answer = {"type": "noul", "noul": state["hr"] if "hr" in state else 0.8}
        else:
            answer = {"type": "choice", "choice": "antibody", "confidence": 0.6,
                      "probabilities": {"small_molecule": 0.3, "antibody": 0.7}}
        return httpx.Response(200, json={
            "model": "typesafe/jev-1.13", "answers": {name: answer},
            "usage": {"input_tokens": 40, "output_tokens": 2, "cost": 0.001},
        })

    client_class = httpx.AsyncClient
    monkeypatch.setattr(decision_models.httpx, "AsyncClient", lambda **kwargs: client_class(
        transport=httpx.MockTransport(handler), **kwargs
    ))
    Endpoint.requests = []
    return Endpoint


@pytest.fixture
def duck():
    source = DuckDBSource(uri=":memory:", tables={"genes": GENES})
    yield source
    source.close()


def _structured(calls):
    def respond(messages, info):
        prompt = messages[-1].parts[-1].content
        calls.append(prompt)
        items = [int(line.split()[-1]) for line in prompt.splitlines() if line.startswith("## Item")]
        answers = [{"item": i, "answer": "yes", "probabilities": {"yes": 0.6, "no": 0.4}, "confidence": 0.5} for i in items]
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"answers": answers})])
    return respond


def _service(provider=None, ledger=None, calls=None):
    luna = ModelEntry("fn:luna", label="Luna", model=FunctionModel(_structured(calls if calls is not None else [])))
    return ModelService(
        entries={"fn:luna": luna}, ledger=ledger or UsageLedger(), user="me", default="fn:luna",
        decision_provider=provider,
    )


def _editor(duck, service, sql="SELECT * FROM genes", **config):
    editor = FlowDash(components=COMPONENTS, notifications=False, include_builtin_components=True,
                      context={CONTEXT_KEY: service})
    bind_source(editor, duck, "data")
    ops = DashboardOps(editor)
    ops.add_node("Lumen/source", {"ref": "data"}, name="src")
    ops.add_node(SQL_ID, {"sql": sql}, name="rows")
    ops.connect("src.source", "rows.source")
    ops.add_node(MODEL, {"mode": "decide", "question": "Plausible target?", **config}, name="decide")
    ops.connect("rows.data", "decide.data")
    return editor, ops


def _node(ops, name="decide"):
    return ops.editor.node_component(ops.instance_id(name))


@pytest.mark.parametrize(("question", "expected"), [
    (Question("noul", "Relevant?"), {"type": "noul", "instructions": "Relevant?"}),
    (Question("choice", "Modality?", ("small molecule", "antibody")),
     {"type": "choice", "instructions": "Modality?", "criteria": {"small molecule": None, "antibody": None}}),
    (Question("score", "Evidence?", ("weak", "strong")),
     {"type": "score", "instructions": "Evidence?", "criteria": ["weak", "strong"]}),
])
def test_a_flowdash_question_becomes_the_same_lumen_question(question, expected):
    assert lumen_question(question).model_dump(exclude_none=True) == expected


def test_lumen_answers_become_flowdash_answers_with_their_probabilities():
    from lumen.agent.decisions import ChoiceAnswer, NoulAnswer, ScoreAnswer

    noul = fd_decisions.normalize_answer(Question("noul", "Q?"), flowdash_answer(Question("noul", "Q?"), NoulAnswer(noul=0.8)))
    assert noul.p() == pytest.approx(0.8) and noul.answer == "yes"

    choice_q = Question("choice", "Q?", ("small molecule", "antibody"))
    choice = fd_decisions.normalize_answer(choice_q, flowdash_answer(choice_q, ChoiceAnswer(
        choice="antibody", probabilities={"small molecule": 0.3, "antibody": 0.7}, confidence=0.6,
    ), cost=0.002))
    assert (choice.answer, choice.p(), choice.confidence, choice.cost) == ("antibody", pytest.approx(0.7), 0.6, 0.002)

    score_q = Question("score", "Q?", ("weak", "moderate", "strong"))
    score = fd_decisions.normalize_answer(score_q, flowdash_answer(score_q, ScoreAnswer(
        score=1.5, legend={0: "weak", 1: "moderate", 2: "strong"},
        probabilities={"0": 0.1, "1": 0.3, "2": 0.6}, confidence=0.5,
    )))
    assert score.probabilities == pytest.approx({"weak": 0.1, "moderate": 0.3, "strong": 0.6})
    assert score.score == pytest.approx(2.5) and score.confidence == 0.5


async def test_a_decide_node_in_a_lumen_app_asks_the_configured_decision_model(tmp_path, monkeypatch, jev):
    monkeypatch.chdir(tmp_path)
    csv = tmp_path / "genes.csv"
    csv.write_text("gene,hr\nEGFR,0.95\nKRAS,0.55\n")
    project = tmp_path / "flowdash.yaml"
    project.write_text(f"decisions:\n  model: {JEV}\n  timeout: 30\nai:\n  providers:\n    openrouter:\n      api_key: ${{FLOWDASH_AI_OPENROUTER_KEY}}\n")
    routes = build_routes([str(csv)], db_path=tmp_path / "dash.db", project=project)
    app = routes["/"]()
    try:
        assert isinstance(app.decision_provider, LumenDecisionProvider)
        ops = DashboardOps(app.editor)
        ref = next(iter(app.editor.context["lumen.sources"]))
        ops.add_node("Lumen/source", {"ref": ref}, name="src")
        ops.add_node(SQL_ID, {"sql": "SELECT * FROM genes"}, name="rows")
        ops.connect("src.source", "rows.source")
        ops.add_node(MODEL, {"mode": "decide", "question": "Plausible target?", "per_row": True}, name="decide")
        ops.connect("rows.data", "decide.data")
        node = _node(ops)
        await node.regenerate()
        decision, table = node.decision, node.table
    finally:
        app.editor.dispose()

    assert node.message == ""
    assert list(table["p_yes"]) == pytest.approx([0.95, 0.55])
    assert decision.calibrated and decision.label == JEV
    assert decision.caption().startswith(f"Decided by {JEV}") and "uncalibrated" not in decision.caption()
    assert [json.loads(r.content)["state"] for r in jev.requests] in (
        [{"gene": "EGFR", "hr": 0.95}, {"gene": "KRAS", "hr": 0.55}],
        [{"gene": "KRAS", "hr": 0.55}, {"gene": "EGFR", "hr": 0.95}],
    )
    assert {r.headers["Authorization"] for r in jev.requests} == {"Bearer project-key"}
    assert json.loads(jev.requests[0].content)["questions"] == {
        "answer": {"type": "noul", "instructions": "Plausible target?"}
    }
    assert app.decision_provider._built.timeout == 30


async def test_the_provider_answers_about_the_whole_input_and_counts_its_cost(duck, jev):
    ledger = UsageLedger()
    provider = LumenDecisionProvider(JEV, AI)
    editor, ops = _editor(duck, _service(provider, ledger))
    try:
        node = _node(ops)
        await node.regenerate()
        decision = node.decision
    finally:
        editor.dispose()
    assert len(jev.requests) == 1
    assert "EGFR" in json.loads(jev.requests[0].content)["state"]["input"]
    assert decision.answer.p() == pytest.approx(0.8)
    assert decision.calibrated
    # Each call is counted against the decision model as it is made, not against the node's model.
    assert ledger.month(JEV) == (pytest.approx(0.001), 1)
    assert ledger.month("fn:luna") == (0, 0)


async def test_the_nodes_cost_cap_stops_the_decision_model_after_the_call_that_passes_it(duck, jev):
    ledger = UsageLedger()
    provider = LumenDecisionProvider(JEV, AI, cache_size=2, concurrency=1)
    editor, ops = _editor(duck, _service(provider, ledger), per_row=True, cost_cap=0.0015)
    try:
        node = _node(ops)
        assert await node.regenerate() is None
        assert len(jev.requests) == len(provider.cache) == 2
        assert "cap" in node.message and node.table is None
        assert ledger.month(JEV) == (pytest.approx(0.002), 2)

        # The third answer evicts one of the first two, but the retry needs all three.
        node.cost_cap = 0.01
        await node.regenerate()
        assert node.message == ""
        assert list(node.table["p_yes"]) == pytest.approx([0.95, 0.55, 0.91])
        assert len(jev.requests) == 3
        assert ledger.month(JEV) == (pytest.approx(0.003), 3)
    finally:
        editor.dispose()


async def test_rows_decided_before_are_not_asked_about_again(duck, jev):
    provider = LumenDecisionProvider(JEV, AI)
    editor, ops = _editor(duck, _service(provider), sql="SELECT * FROM genes WHERE kind = 'a'", per_row=True)
    try:
        node = _node(ops)
        await node.regenerate()
        assert sorted(json.loads(r.content)["state"]["gene"] for r in jev.requests) == ["EGFR", "MET"]
        # FlowDash forgets its own answers, e.g. in a new process; the provider's cache still has them.
        fd_decisions._ROW_CACHE.clear()
        model_node._CACHE.clear()
        node.output = None
        node._result = None
        _node(ops, "rows").sql = "SELECT * FROM genes"
        await node.regenerate()
        table = node.table
    finally:
        editor.dispose()
    assert sorted(json.loads(r.content)["state"]["gene"] for r in jev.requests) == ["EGFR", "KRAS", "MET"]
    assert list(table["gene"]) == ["EGFR", "KRAS", "MET"]
    assert list(table["p_yes"]) == pytest.approx([0.95, 0.55, 0.91])


async def test_a_failing_decision_model_stops_early_and_keeps_no_answer(duck, jev):
    jev.fail = True
    provider = LumenDecisionProvider(JEV, AI, concurrency=1)
    editor, ops = _editor(duck, _service(provider), per_row=True)
    try:
        node = _node(ops)
        assert await node.regenerate() is None
    finally:
        editor.dispose()
    assert len(jev.requests) == 1
    assert node.message.startswith("The model could not answer") and "401" in node.message
    assert node.table is None and not provider.cache


@pytest.mark.parametrize("size", [0, 1, 2])
async def test_a_batch_larger_than_the_cache_keeps_duplicate_row_order(jev, size):
    provider = LumenDecisionProvider(JEV, AI, cache_size=size)
    values = [0.2, 0.8, 0.3, 0.2, 0.8]
    rows = [{"hr": value} for value in values]
    request = fd_decisions.DecisionRequest(Question("noul", "Q?"), [str(v) for v in values], rows)

    answers = await provider(request)

    assert [answer["probabilities"]["yes"] for answer in answers] == pytest.approx(values)
    assert len(jev.requests) == 3
    assert len(provider.cache) == size


async def test_changing_the_project_endpoint_reasks_the_same_question(jev):
    config = {**AI["providers"]["openrouter"], "base_url": "https://first.example/api/v1"}
    provider = LumenDecisionProvider(JEV, lambda: {"providers": {"openrouter": config}})
    request = fd_decisions.DecisionRequest(Question("noul", "Q?"), ["x"])
    await provider(request)
    config["base_url"] = "https://second.example/api/v1"
    await provider(request)
    config["base_url"] = "https://first.example/api/v1"
    await provider(request)

    assert [r.url.host for r in jev.requests] == ["first.example", "second.example"]


def test_provider_identity_tracks_the_effective_endpoint_without_resolving_secrets():
    config = {"api_key": "${UNSET_KEY}", "base_url": "https://first.example/api/v1/"}
    provider = LumenDecisionProvider(JEV, lambda: {"providers": {"openrouter": config}})
    direct = LumenDecisionProvider(decision_models.OpenRouterDecisionModel(
        api_key="private", base_url="https://user:pass@first.example/api?key=value#fragment",
    ))

    first = provider.cache_identity
    assert first == direct.cache_identity
    assert first[1:] == ("https://first.example/api", "~typesafe/jev-latest")
    config["base_url"] = "https://second.example/api/v1/"
    assert provider.cache_identity != first
    assert provider.label == JEV


async def test_a_new_key_in_the_project_makes_the_decision_model_again(jev, monkeypatch):
    monkeypatch.setenv("FIRST_KEY", "first")
    monkeypatch.setenv("SECOND_KEY", "second")
    ai = {"providers": {"openrouter": {"api_key": "${FIRST_KEY}"}}}
    provider = LumenDecisionProvider(JEV, lambda: ai)
    request = fd_decisions.DecisionRequest(Question("noul", "Q?"), ["x"])
    await provider(request)
    ai = {"providers": {"openrouter": {"api_key": "${SECOND_KEY}"}}}
    await provider(fd_decisions.DecisionRequest(Question("noul", "Other?"), ["x"]))
    assert [r.headers["Authorization"] for r in jev.requests] == ["Bearer first", "Bearer second"]


async def test_without_a_decision_model_the_nodes_model_answers_uncalibrated(tmp_path, monkeypatch, duck):
    monkeypatch.chdir(tmp_path)
    csv = tmp_path / "genes.csv"
    csv.write_text("gene,hr\nEGFR,0.95\n")
    routes = build_routes([str(csv)], db_path=tmp_path / "dash.db")
    app = routes["/"]()
    try:
        assert app.decision_provider is None
    finally:
        app.editor.dispose()

    calls = []
    editor, ops = _editor(duck, _service(calls=calls), per_row=True)
    try:
        node = _node(ops)
        await node.regenerate()
        decision = node.decision
    finally:
        editor.dispose()
    assert len(calls) == 1
    assert not decision.calibrated and decision.caption().endswith("uncalibrated")


def test_a_decision_model_given_in_code_wins_over_the_project(tmp_path):
    project = tmp_path / "flowdash.yaml"
    project.write_text("decisions: typesafe:jev-latest\n")
    loaded = load_project(project, {})
    assert decision_provider(loaded).label == "typesafe:jev-latest"
    assert decision_provider(loaded, JEV).label == JEV
    assert decision_provider(None) is None


@pytest.mark.parametrize(("text", "message"), [
    ("decisions:\n  model: openai:gpt-6\n", "prefixes"),
    ("decisions:\n  model: typesafe:jev-latest\n  temperature: 0\n", "Unknown key 'temperature'"),
    ("decisions:\n  model: typesafe:jev-latest\n  timeout: soon\n", "number of seconds"),
    ("decisions: [typesafe:jev-latest]\n", "names the decision model"),
])
def test_the_decisions_section_reports_what_is_wrong(tmp_path, text, message):
    project = tmp_path / "flowdash.yaml"
    project.write_text(text)
    with pytest.raises(ProjectError, match=message):
        load_project(project, {})


async def test_one_persons_answers_are_not_given_to_another(jev):
    provider = LumenDecisionProvider(JEV, AI)
    request = fd_decisions.DecisionRequest(Question("noul", "Q?"), ["x"], [{"gene": "EGFR", "hr": 0.9}])
    await provider(request, fd_decisions.DecisionContext(person="ada"))
    await provider(request, fd_decisions.DecisionContext(person="ada"))
    assert len(jev.requests) == 1
    await provider(request, fd_decisions.DecisionContext(person="bo"))
    assert len(jev.requests) == 2


@pytest.mark.parametrize("share", ["schema", "none"])
async def test_a_sharing_level_without_values_sends_nothing_to_the_decision_model(jev, monkeypatch, share):
    from lumen.data.sharing import sharing

    monkeypatch.setattr(sharing, "share", share)
    provider = LumenDecisionProvider(JEV, AI)
    for request in (
        fd_decisions.DecisionRequest(Question("noul", "Q?"), ["x"], [{"gene": "EGFR", "hr": 0.9}]),
        fd_decisions.DecisionRequest(Question("noul", "Q?"), ["EGFR 0.9"]),
    ):
        with pytest.raises(PermissionError, match="sharing level"):
            await provider(request)
    assert jev.requests == []


async def test_masking_personal_data_masks_it_in_the_rows_sent(jev, monkeypatch):
    from lumen.data.sharing import MASK, sharing

    monkeypatch.setattr(sharing, "mask_pii", True)
    provider = LumenDecisionProvider(JEV, AI)
    rows = [{"email": "ada@example.com", "hr": 0.9}]
    assert len(await provider(fd_decisions.DecisionRequest(Question("noul", "Q?"), ["x"], rows))) == 1
    assert json.loads(jev.requests[0].content)["state"] == {"email": MASK, "hr": 0.9}
    with pytest.raises(PermissionError, match="masks personal data"):
        await provider(fd_decisions.DecisionRequest(Question("noul", "Q?"), ["ada@example.com"]))
    assert len(jev.requests) == 1


async def test_a_model_replaced_during_a_run_is_closed_once_the_run_ends(monkeypatch):
    import asyncio

    import param

    from lumen.agent import decisions as agent_decisions

    started, release = asyncio.Event(), asyncio.Event()

    class Held(decision_models.DecisionModel):
        model_kwargs = param.Dict(default={"default": {"model": "held-1"}})

        closed = False

        async def invoke(self, state, questions, *, model_spec=None):
            started.set()
            await release.wait()
            assert not self.closed
            answers = {name: {"type": "noul", "noul": 0.5} for name in self._parse_questions(state, questions)}
            return decision_models.DecisionResult(model=self._get_model(model_spec), answers=answers, usage={})

        async def aclose(self):
            self.closed = True

    built = []
    monkeypatch.setattr(agent_decisions, "decision_model", lambda model, ai: built.append(Held()) or built[-1])
    ai = {"providers": {"openrouter": {"api_key": "one"}}}
    provider = LumenDecisionProvider(JEV, lambda: ai)
    request = fd_decisions.DecisionRequest(Question("noul", "Q?"), ["x"], [{"gene": "EGFR"}])
    run = asyncio.create_task(provider(request))
    await started.wait()
    ai = {"providers": {"openrouter": {"api_key": "two"}}}
    assert await provider.decision_model() is built[1]
    assert not built[0].closed
    release.set()
    assert len(await run) == 1
    assert built[0].closed and not built[1].closed
