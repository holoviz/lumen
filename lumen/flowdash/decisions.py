"""
Lumen's decision model as FlowDash's decision provider.

A Model node in Decide mode asks the app's ``decision_provider`` its
question. ``build_routes`` registers :class:`LumenDecisionProvider` when a
decision model is configured, in code (``decision_model=``) or in the
project file's ``decisions:`` section::

    decisions:
      model: openrouter:~typesafe/jev-latest
      timeout: 60

The provider answers with ``lumen.agent.decisions.decide_rows``: one call per
distinct row, cached by row, question and model, with calibrated
probabilities and confidence. Each call is recorded on FlowDash's
``DecisionContext``, so it is in the app's usage ledger and audit log, and
the run stops once it passes the node's cost cap or the model's limits. Without a configured decision model the app
has no provider and FlowDash asks the node's chat model, uncalibrated.
"""
from __future__ import annotations

import asyncio
import json
import logging

from collections import OrderedDict
from collections.abc import (
    AsyncIterator, Callable, Iterator, Mapping, MutableMapping,
)
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from panel_flowdash.project import (
    ProjectError, ProjectSection, Section, register_section,
)

if TYPE_CHECKING:
    from panel_flowdash.decisions import (
        DecisionContext, DecisionRequest, Question,
    )

    from ..agent.decisions import DecisionModel

logger = logging.getLogger(__name__)

SECTION = "decisions"
_SECTION_EXAMPLE = "`decisions: {model: 'openrouter:~typesafe/jev-latest'}`"
_SECTION_KEYS = ("model", "timeout")

#: The name the node's question is asked under.
_QUESTION = "answer"


def load_section(section: Section) -> dict[str, Any]:
    """
    The loader of the ``decisions:`` section: the decision model's id and
    its optional ``timeout`` in seconds. A bare model id is short for
    ``{model: <id>}``.
    """
    from ..agent.decisions import DECISION_PROVIDERS

    value = section.value
    if value is None:
        return {}
    if isinstance(value, str):
        value = {"model": value}
    if not isinstance(value, Mapping):
        raise ProjectError([section.problem((), f"The decisions section names the decision model, e.g. {_SECTION_EXAMPLE}.")])
    problems = [
        section.problem((key,), f"Unknown key {key!r}; known: `model`, `timeout`.", key=True)
        for key in value if key not in _SECTION_KEYS
    ]
    model = value.get("model")
    provider, sep, _ = str(model or "").partition(":")
    if not isinstance(model, str) or not sep or provider not in DECISION_PROVIDERS:
        known = ", ".join(f"`{p}:`" for p in DECISION_PROVIDERS)
        problems.append(section.problem(("model",), f"Name the decision model with one of the prefixes {known}, e.g. {_SECTION_EXAMPLE}."))
    timeout = value.get("timeout")
    if timeout is not None and (isinstance(timeout, bool) or not isinstance(timeout, int | float) or timeout < 1):
        problems.append(section.problem(("timeout",), "The timeout is a number of seconds, at least 1."))
    if problems:
        raise ProjectError(problems)
    return {key: value[key] for key in _SECTION_KEYS if value.get(key) is not None}


register_section(ProjectSection(SECTION, load_section))


def lumen_question(question: Question) -> Any:
    """Return FlowDash's *question* as the Lumen question a decision model answers."""
    from ..agent.decisions import Choice, Noul, Score

    if question.kind == "noul":
        return Noul(instructions=question.text)
    if question.kind == "score":
        return Score(instructions=question.text, criteria=list(question.options))
    return Choice(instructions=question.text, criteria=dict.fromkeys(question.options))


def flowdash_answer(question: Question, answer: Any, cost: float | None = None) -> dict[str, Any]:
    """Return a Lumen decision model's *answer* as the mapping FlowDash's provider hook takes."""
    from ..agent.decisions import NoulAnswer, ScoreAnswer

    if isinstance(answer, NoulAnswer):
        data: dict[str, Any] = {"probabilities": {"yes": answer.noul, "no": 1 - answer.noul}}
    elif isinstance(answer, ScoreAnswer):
        # A Score's levels are numbered from 0 in the order of FlowDash's options.
        probabilities = {}
        for level, p in answer.probabilities.items():
            index = int(level)
            if 0 <= index < len(question.options):
                probabilities[question.options[index]] = p
        data = {"probabilities": probabilities, "confidence": answer.confidence}
    else:
        data = {"answer": answer.choice, "probabilities": dict(answer.probabilities), "confidence": answer.confidence}
    if cost is not None:
        data["cost"] = cost
    return data


def _tokens(usage: Mapping[str, Any]) -> dict[str, int | None]:
    # Typesafe reports input/output tokens, OpenRouter prompt/completion tokens.
    def first(*keys: str) -> int | None:
        return next((usage[k] for k in keys if isinstance(usage.get(k), int)), None)

    return {
        "input_tokens": first("input_tokens", "prompt_tokens"),
        "output_tokens": first("output_tokens", "completion_tokens"),
    }


class _AnswerCache(OrderedDict):
    """The answers by row key, dropping the least recently used beyond *size*."""

    def __init__(self, size: int):
        super().__init__()
        self.size = size

    def __contains__(self, key: object) -> bool:
        found = super().__contains__(key)
        if found:
            self.move_to_end(key)
        return found

    def __setitem__(self, key: Any, value: Any) -> None:
        super().__setitem__(key, value)
        self.move_to_end(key)
        while len(self) > self.size:
            self.popitem(last=False)


class _PersonCache(MutableMapping):
    """The answers of one person in the provider's cache, so no one is answered from another's calls."""

    def __init__(self, cache: _AnswerCache, person: str | None):
        self._cache = cache
        self._person = person

    def __getitem__(self, key: str) -> Any:
        return self._cache[(self._person, key)]

    def __setitem__(self, key: str, value: Any) -> None:
        self._cache[(self._person, key)] = value

    def __delitem__(self, key: str) -> None:
        del self._cache[(self._person, key)]

    def __contains__(self, key: object) -> bool:
        return (self._person, key) in self._cache

    def __iter__(self) -> Iterator[str]:
        return (key for person, key in list(self._cache) if person == self._person)

    def __len__(self) -> int:
        return sum(1 for person, _ in list(self._cache) if person == self._person)


class LumenDecisionProvider:
    """
    FlowDash's ``decision_provider`` answering with a Lumen decision model.

    Parameters
    ----------
    model: DecisionModel | str | Mapping
        The decision model, or its id (``"typesafe:jev-latest"``,
        ``"openrouter:~typesafe/jev-latest"``), alone or as an entry with
        ``settings``, as ``lumen.agent.decisions.decision_model`` takes it.
    ai: Mapping | Callable | None
        The project file's ``ai:`` section, or a callable returning it as
        it is now, for the provider's key and URL. The model is made again
        when they change.
    cache_size: int
        How many answers are kept, by person, row, question and model.
    concurrency: int
        At most this many calls run at once.
    """

    calibrated = True

    def __init__(
        self,
        model: DecisionModel | str | Mapping[str, Any],
        ai: Mapping[str, Any] | Callable[[], Mapping[str, Any] | None] | None = None,
        *,
        cache_size: int = 4096,
        concurrency: int = 8,
    ):
        from ..agent.decisions import DecisionModel, _model_id

        self.model = model
        self._ai = ai
        self.concurrency = concurrency
        self.cache = _AnswerCache(cache_size)
        if isinstance(model, DecisionModel):
            self.label = f"{type(model).__name__} ({model._get_model(None)})"
            self._model_id = None
        else:
            self._model_id = _model_id(model)[0]
            self.label = self._model_id
        self._built: DecisionModel | None = model if isinstance(model, DecisionModel) else None
        self._built_with: str | None = None
        # Swaps the model one at a time; a model replaced while runs use it is closed when the last one ends
        self._lock = asyncio.Lock()
        self._runs: dict[int, int] = {}
        self._retired: dict[int, DecisionModel] = {}

    def _project_ai(self) -> Mapping[str, Any] | None:
        return self._ai() if callable(self._ai) else self._ai

    @property
    def cache_identity(self) -> tuple[str, str | None, str]:
        """FlowDash looks up answers before it calls the provider or builds a client."""
        from ..agent.decisions import _provider_identity

        if self._model_id is None:
            return _provider_identity(self.model)
        return _provider_identity(self._model_id, self._project_ai())

    async def decision_model(self) -> DecisionModel:
        """Return the decision model, made from the ``ai:`` section as it is now."""
        async with self._lock:
            return await self._current()

    async def _current(self) -> DecisionModel:
        from panel_flowdash.ai import provider_config

        from ..agent.decisions import decision_model

        if self._model_id is None:
            return self._built
        ai = self._project_ai()
        config = json.dumps(provider_config(ai, self._model_id.partition(":")[0]), sort_keys=True, default=str)
        if self._built is None or config != self._built_with:
            previous, self._built = self._built, decision_model(self.model, ai)
            self._built_with = config
            if previous is not None:
                if self._runs.get(id(previous)):
                    self._retired[id(previous)] = previous
                else:
                    await previous.aclose()
        return self._built

    @asynccontextmanager
    async def _model_for_run(self) -> AsyncIterator[DecisionModel]:
        """The decision model as it is now, kept open until the run using it ends, even if it is replaced meanwhile."""
        async with self._lock:
            model = await self._current()
            self._runs[id(model)] = self._runs.get(id(model), 0) + 1
        try:
            yield model
        finally:
            async with self._lock:
                self._runs[id(model)] -= 1
                if not self._runs[id(model)]:
                    del self._runs[id(model)]
                    if (retired := self._retired.pop(id(model), None)) is not None:
                        await retired.aclose()

    async def __call__(self, request: DecisionRequest, context: DecisionContext | None = None) -> list[dict[str, Any]]:
        import pandas as pd

        from ..agent.decisions import decide_rows
        from ..data.sharing import sharing

        # decide_rows keeps the rows to the sharing level and masks their personal data
        if request.rows is not None:
            frame = pd.DataFrame([dict(row) for row in request.rows])
        elif sharing.mask_pii:
            # The input is text written from the data, whose personal data cannot be told apart
            raise PermissionError("Lumen masks personal data, so only rows, not a whole input, go to a decision model.")
        else:
            frame = pd.DataFrame({"input": list(request.items)})

        def record(usage: Mapping[str, Any]) -> None:
            cost = usage.get("cost")
            context.record_model_call(self.label, _tokens(usage), cost if isinstance(cost, int | float) else None)

        async with self._model_for_run() as model:
            result = await decide_rows(
                model, frame, {_QUESTION: lumen_question(request.question)},
                cache=_PersonCache(self.cache, getattr(context, "person", None)), concurrency=self.concurrency,
                on_call=None if context is None else record,
            )
        # The calls were counted as they were made, so the answers report no cost of their own.
        return [flowdash_answer(request.question, answers[_QUESTION]) for answers in result.answers]


def decision_provider(project: Any, model: Any = None) -> LumenDecisionProvider | None:
    """
    Return the decision provider of an app serving *project*: on *model*,
    else on the model of the project file's ``decisions:`` section; None
    when neither names one, so FlowDash asks the node's chat model.
    """
    def ai() -> Mapping[str, Any] | None:
        try:
            return project.get("ai") if project is not None else None
        except ProjectError as exc:
            logger.warning("Not using the project file's ai settings for decisions: %s", exc)
            return None

    if model is None and project is not None:
        section = project.get(SECTION) or {}
        if section.get("model"):
            model = {"id": section["model"], "settings": {k: v for k, v in section.items() if k != "model"}}
    if model is None:
        return None
    return LumenDecisionProvider(model, ai)


__all__ = ["SECTION", "LumenDecisionProvider", "decision_provider", "flowdash_answer", "lumen_question"]
