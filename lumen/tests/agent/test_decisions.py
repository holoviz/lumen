import json

from types import SimpleNamespace

import httpx
import pandas as pd
import param
import pytest

from lumen.agent.decisions import (
    Choice, DecisionModel, DecisionResult, Jev, Noul, OpenRouterDecisionModel,
    Score, decide_rows, decision_model, pending_rows, row_key,
)
from lumen.ai import decisions as ai_decisions


class ScriptedDecisions(DecisionModel):
    """Answers from a function of the state, recording every call."""

    model_kwargs = param.Dict(default={"default": {"model": "scripted-1"}, "other": {"model": "scripted-2"}})

    def __init__(self, answer, **params):
        super().__init__(**params)
        self.answer = answer
        self.calls = []

    async def invoke(self, state, questions, *, model_spec=None):
        parsed = self._parse_questions(state, questions)
        self.calls.append((state, sorted(parsed), model_spec))
        answers = self.answer(state)
        if isinstance(answers, Exception):
            raise answers
        return DecisionResult(
            model=self._get_model(model_spec), answers=answers, usage={"input_tokens": 10, "cost": 0.001}
        )


GENES = pd.DataFrame({
    "gene": ["EGFR", "KRAS", "NKX2-1"],
    "hr": [1.4, 1.9, 0.8],
    "note": ["kinase", "GTPase", "transcription factor"],
})

TRACTABLE = Choice(instructions="Most likely modality?", criteria={"small_molecule": None, "antibody": None})
RELEVANT = Noul(instructions="Relevant to lung adenocarcinoma?")
EVIDENCE = Score(instructions="How strong is the evidence?", criteria=["weak", "moderate", "strong"])


def gene_answers(state):
    small = 0.9 if state["gene"] != "NKX2-1" else 0.2
    return {
        "tractable": {"type": "choice", "choice": "small_molecule" if small > 0.5 else "antibody",
                      "probabilities": {"small_molecule": small, "antibody": 1 - small}, "confidence": 0.7},
        "relevant": {"type": "noul", "noul": 0.95 if state["gene"] != "NKX2-1" else 0.4},
        "evidence": {"type": "score", "score": 1.5, "legend": {"0": "weak", "1": "moderate", "2": "strong"},
                     "probabilities": {"0": 0.1, "1": 0.3, "2": 0.6}, "confidence": 0.5},
    }


QUESTIONS = {"tractable": TRACTABLE, "relevant": RELEVANT, "evidence": EVIDENCE}


async def test_decide_rows_adds_a_column_per_question_with_probabilities_and_confidence():
    model = ScriptedDecisions(gene_answers)

    result = await decide_rows(model, GENES, QUESTIONS)

    frame = result.frame
    assert list(frame.index) == list(GENES.index)
    assert list(frame["tractable"]) == ["small_molecule", "small_molecule", "antibody"]
    assert list(frame["tractable_p_small_molecule"]) == [0.9, 0.9, 0.2]
    assert list(frame["tractable_confidence"]) == [0.7] * 3
    assert list(frame["relevant"]) == [0.95, 0.95, 0.4]
    assert "relevant_confidence" not in frame
    assert list(frame["evidence"]) == [1.5] * 3
    assert list(frame["evidence_p_2"]) == [0.6] * 3
    assert list(frame[GENES.columns].itertuples(index=False)) == list(GENES.itertuples(index=False))
    assert [state for state, _, _ in model.calls] == GENES.to_dict("records")
    assert model.calls[0][1] == ["evidence", "relevant", "tractable"]
    assert (result.calls, result.cached) == (3, 0)
    assert result.usage == {"input_tokens": 30, "cost": pytest.approx(0.003)}


async def test_decide_rows_only_asks_about_rows_the_cache_has_not_seen():
    model = ScriptedDecisions(gene_answers)
    cache = {}
    await decide_rows(model, GENES.iloc[:2], QUESTIONS, cache=cache)
    model.calls.clear()

    assert pending_rows(model, GENES, QUESTIONS, cache=cache) == 1
    result = await decide_rows(model, GENES, QUESTIONS, cache=cache)

    assert [state["gene"] for state, _, _ in model.calls] == ["NKX2-1"]
    assert (result.calls, result.cached) == (1, 2)
    assert result.usage == {"input_tokens": 10, "cost": 0.001}
    assert list(result.frame["tractable"]) == ["small_molecule", "small_molecule", "antibody"]
    json.dumps(cache)


async def test_decide_rows_asks_once_for_identical_rows():
    model = ScriptedDecisions(gene_answers)
    data = pd.concat([GENES.iloc[:1]] * 3, ignore_index=True)

    result = await decide_rows(model, data, {"relevant": RELEVANT})

    assert len(model.calls) == 1
    assert list(result.frame["relevant"]) == [0.95] * 3


async def test_the_columns_shown_decide_the_state_and_the_cache_key():
    model = ScriptedDecisions(gene_answers)
    cache = {}

    await decide_rows(model, GENES, {"relevant": RELEVANT}, cache=cache, columns=["gene"])

    assert [state for state, _, _ in model.calls] == [{"gene": g} for g in GENES["gene"]]
    assert pending_rows(model, GENES, {"relevant": RELEVANT}, cache=cache, columns=["gene"]) == 0
    assert pending_rows(model, GENES, {"relevant": RELEVANT}, cache=cache) == 3


def test_a_row_key_changes_with_the_question_and_the_model():
    model = ScriptedDecisions(gene_answers)
    state = {"gene": "EGFR"}
    key = row_key(state, {"relevant": RELEVANT}, model)

    assert key == row_key(dict(state), {"relevant": RELEVANT.model_dump()}, model)
    assert key != row_key(state, {"relevant": Noul(instructions="Druggable?")}, model)
    assert key != row_key(state, {"relevant": RELEVANT}, model, model_spec="other")
    assert key != row_key(state, {"relevant": RELEVANT}, ScriptedDecisions(gene_answers, model_kwargs={
        "default": {"model": "scripted-1", "temperature": 0}
    }))


async def test_decide_rows_keeps_the_answers_that_arrived_when_a_row_fails():
    def answer(state):
        if state["gene"] == "KRAS":
            return RuntimeError("provider down")
        return gene_answers(state)

    model = ScriptedDecisions(answer)
    cache = {}

    with pytest.raises(RuntimeError, match="provider down"):
        await decide_rows(model, GENES, QUESTIONS, cache=cache)

    assert len(cache) == 2
    assert pending_rows(model, GENES, QUESTIONS, cache=cache) == 1


async def test_decide_rows_reads_dates_and_missing_values_as_json():
    model = ScriptedDecisions(lambda state: {"relevant": {"type": "noul", "noul": 0.5}})
    data = pd.DataFrame({"when": pd.to_datetime(["2026-12-05"]), "value": [float("nan")]})

    await decide_rows(model, data, {"relevant": RELEVANT})

    assert model.calls[0][0] == {"when": "2026-12-05T00:00:00.000", "value": None}


async def test_decide_rows_rejects_no_questions_before_any_call():
    model = ScriptedDecisions(gene_answers)
    with pytest.raises(ValueError, match="At least one decision question"):
        await decide_rows(model, GENES, {})
    assert model.calls == []


@pytest.mark.parametrize(("spec", "cls", "model_kwargs"), [
    ("openrouter:~typesafe/jev-latest", OpenRouterDecisionModel, {"model": "~typesafe/jev-latest"}),
    ("openrouter:", OpenRouterDecisionModel, {"model": "~typesafe/jev-latest"}),
    ("typesafe:jev-1.13.0", Jev, {"model": "jev-1.13.0"}),
    ("jev:jev-latest", Jev, {"model": "jev-latest"}),
    ({"id": "openrouter:typesafe/jev-1.13", "settings": {"provider": {"only": ["TypeSafe"]}}},
     OpenRouterDecisionModel, {"model": "typesafe/jev-1.13", "provider": {"only": ["TypeSafe"]}}),
    (SimpleNamespace(id="typesafe:jev-latest", settings={"max_tokens": 5}), Jev, {"model": "jev-latest"}),
], ids=["openrouter", "openrouter-default", "typesafe", "jev", "entry-settings", "model-entry"])
def test_decision_model_from_a_configured_model(spec, cls, model_kwargs):
    model = decision_model(spec, timeout=7)

    assert type(model) is cls
    assert model.model_kwargs == {"default": model_kwargs}
    assert model.timeout == 7


def test_decision_model_passes_a_decision_model_through():
    model = Jev()
    assert decision_model(model) is model


@pytest.mark.parametrize("spec", ["openai:gpt-6-luna", "jev-latest"])
def test_decision_model_refuses_a_provider_without_decisions(spec):
    with pytest.raises(ValueError, match="names no decision model provider"):
        decision_model(spec)


@pytest.fixture
def decisions_endpoint(monkeypatch):
    requests = []

    def handler(request):
        state = json.loads(request.content)["state"]
        requests.append(request)
        return httpx.Response(200, json={
            "model": "typesafe/jev-1.13-20260917", "answers": {
                "relevant": {"type": "noul", "noul": 0.9 if state["gene"] == "EGFR" else 0.1},
            }, "usage": {"input_tokens": 40, "output_tokens": 2, "cost": 0.00002},
        })

    client_class = httpx.AsyncClient
    monkeypatch.setattr(ai_decisions.httpx, "AsyncClient", lambda **kwargs: client_class(
        transport=httpx.MockTransport(handler), **kwargs
    ))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    return requests


async def test_a_configured_openrouter_model_decides_rows(decisions_endpoint, monkeypatch):
    monkeypatch.setenv("PROJECT_OPENROUTER_KEY", "project-key")
    ai = {"providers": {"openrouter": {
        "api_key": "${PROJECT_OPENROUTER_KEY}", "base_url": "https://gateway.example/api/v1/",
    }}}
    model = decision_model("openrouter:~typesafe/jev-latest", ai)

    result = await decide_rows(model, GENES[["gene"]].iloc[:2], {"relevant": Noul(instructions="Relevant?")})
    await model.aclose()

    assert list(result.frame["relevant"]) == [0.9, 0.1]
    assert result.usage == {"input_tokens": 80, "output_tokens": 4, "cost": pytest.approx(0.00004)}
    assert {str(r.url) for r in decisions_endpoint} == {"https://gateway.example/api/alpha/decisions"}
    assert {r.headers["Authorization"] for r in decisions_endpoint} == {"Bearer project-key"}
    assert json.loads(decisions_endpoint[0].content) == {
        "model": "~typesafe/jev-latest", "state": {"gene": "EGFR"},
        "questions": {"relevant": {"type": "noul", "instructions": "Relevant?"}},
    }
