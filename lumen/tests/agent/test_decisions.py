import asyncio
import json

import pytest

pytest.importorskip("duckdb")

import httpx
import pandas as pd
import param

from panel_flowdash.ai import ModelEntry
from panel_flowdash.secret_store import SecretError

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


async def test_decide_rows_keeps_hits_and_new_answers_when_the_cache_is_cleared():
    model = ScriptedDecisions(gene_answers)
    cache = {}
    await decide_rows(model, GENES.iloc[[2]], QUESTIONS, cache=cache)
    data = GENES.iloc[[0, 2, 1, 0, 2]]

    result = await decide_rows(model, data, QUESTIONS, cache=cache, on_call=lambda usage: cache.clear())

    assert (result.calls, result.cached) == (2, 3)
    assert result.usage == {"input_tokens": 20, "cost": 0.002}
    assert list(result.frame.index) == [0, 2, 1, 0, 2]
    assert list(result.frame["relevant"]) == [0.95, 0.4, 0.95, 0.95, 0.4]


async def test_frame_aligns_sparse_probabilities_with_the_original_index():
    def answer(state):
        choice = gene_answers(state)["tractable"]
        choice["probabilities"] = {choice["choice"]: 1.0}
        return {"tractable": choice}

    data = GENES.iloc[[2, 0, 2]]
    result = await decide_rows(ScriptedDecisions(answer), data, {"tractable": TRACTABLE})

    expected = pd.DataFrame({
        "tractable_p_antibody": [1.0, None, 1.0], "tractable_p_small_molecule": [None, 1.0, None],
    }, index=data.index)
    pd.testing.assert_frame_equal(result.frame[expected.columns], expected)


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


@pytest.mark.parametrize("provider", [Jev, OpenRouterDecisionModel])
def test_row_keys_distinguish_endpoints_but_ignore_credentials(provider):
    def key(url, api_key):
        model = provider(base_url=url, api_key=api_key)
        return row_key({"gene": "EGFR"}, QUESTIONS, model)

    first = key("https://first.example/api", "first")
    assert first != key("https://second.example/api", "first")
    assert first != key("https://first.example/other", "first")
    assert first == key("https://user:pass@first.example/api?key=value#fragment", "rotated")


async def test_decide_rows_keeps_the_answers_of_calls_in_flight_when_a_row_fails():
    class Slow(ScriptedDecisions):
        async def invoke(self, state, questions, *, model_spec=None):
            await asyncio.sleep(0 if state["gene"] == "KRAS" else 0.01)
            return await super().invoke(state, questions, model_spec=model_spec)

    def answer(state):
        if state["gene"] == "KRAS":
            return RuntimeError("provider down")
        return gene_answers(state)

    model = Slow(answer)
    cache = {}

    with pytest.raises(RuntimeError, match="provider down"):
        await decide_rows(model, GENES, QUESTIONS, cache=cache)

    assert len(cache) == 2
    assert pending_rows(model, GENES, QUESTIONS, cache=cache) == 1
    model.answer = gene_answers
    result = await decide_rows(model, GENES, QUESTIONS, cache=cache)
    assert (result.calls, result.cached) == (1, 2)
    assert model.calls[-1][0]["gene"] == "KRAS"


async def test_a_failing_provider_is_not_called_for_every_remaining_row():
    class Failing(ScriptedDecisions):
        async def invoke(self, state, questions, *, model_spec=None):
            self.calls.append(state)
            await asyncio.sleep(0)
            raise RuntimeError("402 out of credit")

    model = Failing(gene_answers)
    data = pd.DataFrame({"gene": [f"G{i}" for i in range(500)]})

    with pytest.raises(RuntimeError, match="out of credit"):
        await decide_rows(model, data, {"relevant": RELEVANT}, concurrency=4)

    assert len(model.calls) <= 4


async def test_the_answers_refuse_to_replace_a_column_of_the_data():
    model = ScriptedDecisions(gene_answers)
    data = GENES.assign(relevant=True)

    result = await decide_rows(model, data, {"relevant": RELEVANT}, columns=["gene"])

    with pytest.raises(ValueError, match=r"replace the data's column\(s\) \['relevant'\]"):
        result.frame


def test_rows_that_differ_past_ten_significant_digits_are_asked_about_apart():
    model = ScriptedDecisions(gene_answers)
    data = pd.DataFrame({"x": [0.12345678901234, 0.12345678901299]})

    assert pending_rows(model, data, {"relevant": RELEVANT}) == 2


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
    ({"id": "openrouter:typesafe/jev-1.13", "settings": {"temperature": 0, "max_tokens": 5}},
     OpenRouterDecisionModel, {"model": "typesafe/jev-1.13"}),
    (ModelEntry(id="typesafe:jev-latest", settings={"max_tokens": 5}), Jev, {"model": "jev-latest"}),
], ids=["openrouter", "openrouter-default", "typesafe", "jev", "entry-settings", "model-entry"])
def test_decision_model_from_a_configured_model(spec, cls, model_kwargs):
    model = decision_model(spec, timeout=7)

    assert type(model) is cls
    assert model.model_kwargs == {"default": model_kwargs}
    assert model.timeout == 7


@pytest.mark.parametrize(("timeout", "expected"), [(None, 30), (7, 7)])
def test_decision_model_takes_the_timeout_of_an_entry_unless_given(timeout, expected):
    model = decision_model({"id": "openrouter:", "settings": {"timeout": 30}}, timeout=timeout)
    assert model.timeout == expected


def test_decision_model_names_a_model_entry_without_an_id():
    with pytest.raises(ValueError, match="needs an 'id'"):
        decision_model({"settings": {"timeout": 30}})


@pytest.mark.parametrize("provider", ["typesafe", "jev"])
def test_a_configured_typesafe_model_takes_its_key_and_url_from_the_project(provider, monkeypatch):
    monkeypatch.setenv("PROJECT_TYPESAFE_KEY", "project-key")
    ai = {"providers": {provider: {"api_key": "${PROJECT_TYPESAFE_KEY}", "base_url": "https://typesafe.example/v1/"}}}

    model = decision_model(f"{provider}:jev-latest", ai)

    assert type(model) is Jev
    assert (model.api_key, model.base_url) == ("project-key", "https://typesafe.example/v1")


@pytest.mark.parametrize("api_key", ["${UNSET_PROJECT_KEY}", "plaintext-key"])
def test_a_project_key_that_does_not_resolve_never_falls_back_to_the_environment(api_key, monkeypatch):
    monkeypatch.delenv("UNSET_PROJECT_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "ambient-key")

    with pytest.raises(SecretError):
        decision_model("openrouter:", {"providers": {"openrouter": {"api_key": api_key}}})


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


async def test_openrouter_prepares_the_question_once_for_all_rows(decisions_endpoint, monkeypatch):
    dumps = []
    dump = Noul.model_dump

    def record_dump(self, **kwargs):
        dumps.append(self)
        return dump(self, **kwargs)

    monkeypatch.setattr(Noul, "model_dump", record_dump)
    model = OpenRouterDecisionModel(api_key="test-key")
    cache = {}
    await decide_rows(model, GENES, {"relevant": RELEVANT}, cache=cache)
    await model.aclose()

    assert len(decisions_endpoint) == 3
    assert dumps == [RELEVANT]
    assert row_key(GENES.iloc[0].to_dict(), {"relevant": RELEVANT}, model) in cache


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


async def test_a_flowdash_model_entry_sends_none_of_its_chat_settings(decisions_endpoint, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "ambient-key")
    entry = ModelEntry(id="openrouter:~typesafe/jev-latest", settings={"temperature": 0, "max_tokens": 5, "timeout": 30})
    model = decision_model(entry)

    await decide_rows(model, GENES[["gene"]].iloc[:1], {"relevant": RELEVANT})
    await model.aclose()

    assert set(json.loads(decisions_endpoint[0].content)) == {"model", "state", "questions"}
    assert model.timeout == 30


@pytest.mark.parametrize("share", ["schema", "none"])
async def test_decide_rows_sends_nothing_at_a_sharing_level_without_values(monkeypatch, share):
    from lumen.data.sharing import sharing

    monkeypatch.setattr(sharing, "share", share)
    model = ScriptedDecisions(gene_answers)
    with pytest.raises(PermissionError, match="sharing level"):
        await decide_rows(model, GENES, {"relevant": RELEVANT})
    assert model.calls == []


async def test_decide_rows_masks_personal_data_in_the_rows_it_sends(monkeypatch):
    from lumen.data.sharing import MASK, sharing

    monkeypatch.setattr(sharing, "mask_pii", True)
    model = ScriptedDecisions(lambda state: {"relevant": {"type": "noul", "noul": 0.5}})
    data = GENES.assign(contact=["ada@example.com", "bo@example.com", "cy@example.com"])
    cache = {}
    result = await decide_rows(model, data, {"relevant": RELEVANT}, cache=cache)
    assert {state["contact"] for state, _, _ in model.calls} == {MASK}
    assert [state["gene"] for state, _, _ in model.calls] == list(GENES["gene"])
    # The answers stay with the rows as given, and the estimate counts the rows as sent
    assert list(result.frame["contact"]) == list(data["contact"])
    assert pending_rows(model, data, {"relevant": RELEVANT}, cache=cache) == 0
