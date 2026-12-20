"""
Typed decisions for Lumen's agent and FlowDash nodes.

The question and answer types and the Jev and OpenRouter providers are
in ``lumen.agent.decision_models``; this module resolves a decision model from a
configured model id and the project file's ``ai:`` providers, and decides
questions over the rows of a DataFrame with a cache keyed on each row.
"""
from __future__ import annotations

import asyncio
import hashlib
import json

from collections.abc import (
    Callable, Mapping, MutableMapping, Sequence,
)
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from pydantic import TypeAdapter

from ..data.sharing import mask_frame, sharing
from .decision_models import (
    Answer, Choice, ChoiceAnswer, DecisionModel, DecisionResult, Jev, Noul,
    NoulAnswer, OpenRouterDecisionModel, Question, Score, ScoreAnswer,
    _PreparedQuestions,
)

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "DECISION_PROVIDERS", "Answer", "Choice", "ChoiceAnswer", "DecisionModel", "DecisionResult", "Jev", "Noul",
    "NoulAnswer", "OpenRouterDecisionModel", "Question", "RowDecisions", "Score", "ScoreAnswer", "decide_rows",
    "decision_model", "pending_rows", "row_key",
]

DECISION_PROVIDERS: dict[str, type[DecisionModel]] = {
    "openrouter": OpenRouterDecisionModel,
    "typesafe": Jev,
    "jev": Jev,
}

_answers = TypeAdapter(dict[str, Answer])


def _model_id(model: Any) -> tuple[str, Mapping[str, Any]]:
    if isinstance(model, str):
        return model, {}
    if isinstance(model, Mapping):
        if "id" not in model:
            raise ValueError(f"A model entry needs an 'id', e.g. 'openrouter:~typesafe/jev-latest'; got {dict(model)!r}.")
        return model["id"], model.get("settings") or {}
    return model.id, getattr(model, "settings", None) or {}


def _model_settings(
    model_id: str, ai: Mapping[str, Any] | None,
) -> tuple[type[DecisionModel], dict[str, Any], dict[str, Any]]:
    from panel_flowdash.ai import provider_config

    provider, sep, name = model_id.partition(":")
    if not sep or provider not in DECISION_PROVIDERS:
        known = ", ".join(f"'{p}:'" for p in DECISION_PROVIDERS)
        raise ValueError(f"{model_id!r} names no decision model provider; use one of {known}.")
    cls = DECISION_PROVIDERS[provider]
    default = dict(cls.param.model_kwargs.default["default"])
    if name:
        default["model"] = name
    config = provider_config(ai, provider)
    if base_url := config.get("base_url"):
        base_url = base_url.rstrip("/")
        # FlowDash configures OpenRouter's chat API root; decisions live one level up.
        config["base_url"] = base_url.removesuffix("/v1") if cls is OpenRouterDecisionModel else base_url
    return cls, default, config


def decision_model(
    model: DecisionModel | str | Mapping[str, Any] | Any,
    ai: Mapping[str, Any] | None = None,
    *,
    timeout: float | None = None,
) -> DecisionModel:
    """
    Return the decision model a configured model names.

    Parameters
    ----------
    model: DecisionModel | str | Mapping | ModelEntry
        A DecisionModel, returned as is, or a ``"provider:model"`` id such as
        ``"openrouter:~typesafe/jev-latest"`` or ``"typesafe:jev-latest"``,
        alone or as a FlowDash model entry (``{"id": ..., "settings": ...}``
        or a ``panel_flowdash.ai.ModelEntry``). Of an entry's ``settings``
        only ``timeout`` applies; the others configure chat models. Without
        a model name the provider's default model is used.
    ai: Mapping | None
        The project file's ``ai:`` section. The provider's ``api_key`` (a
        secret reference or stored value) and ``base_url`` come from its
        ``providers``; without them the provider reads its usual
        environment variable, e.g. ``OPENROUTER_API_KEY``.
    timeout: float | None
        The request timeout in seconds; overrides an entry's ``timeout``.

    Returns
    -------
    DecisionModel
    """
    if isinstance(model, DecisionModel):
        return model
    model_id, settings = _model_id(model)
    cls, default, config = _model_settings(model_id, ai)
    params: dict[str, Any] = {"model_kwargs": {"default": default}}
    if timeout is None:
        timeout = settings.get("timeout")
    if timeout is not None:
        params["timeout"] = timeout
    if "api_key" in config:
        from panel_flowdash.secret_store import resolve_secret

        params["api_key"] = resolve_secret(config["api_key"])
    if base_url := config.get("base_url"):
        params["base_url"] = base_url
    return cls(**params)


def _json_rows(data: pd.DataFrame, columns: Sequence[str] | None) -> list[dict[str, Any]]:
    frame = data if columns is None else data[list(columns)]
    return json.loads(frame.to_json(
        orient="records", date_format="iso", double_precision=15, default_handler=str
    ))


def _provider_identity(
    model: DecisionModel | str, ai: Mapping[str, Any] | None = None, model_spec: str | None = None,
) -> tuple[str, str | None, str]:
    """Identify the same endpoint for FlowDash and row keys without resolving credentials."""
    if isinstance(model, str):
        cls, default, config = _model_settings(model, ai)
        name = default["model"]
        base_url = config.get("base_url") or getattr(cls, "base_url", None)
    else:
        cls = type(model)
        name = model._get_model(model_spec)
        base_url = getattr(model, "base_url", None)
    endpoint = None
    if base_url:
        raw = str(base_url).strip()
        url = urlsplit(raw)
        if not url.netloc:
            # Without //, urlsplit treats user:password@host as a scheme and path.
            url = urlsplit(f"//{raw}")
        host = url.netloc.rsplit("@", 1)[-1].lower()
        endpoint = url._replace(netloc=host, path=url.path.rstrip("/"), query="", fragment="").geturl()
    return f"{cls.__module__}.{cls.__qualname__}", endpoint, name


def _row_key_function(
    questions: _PreparedQuestions, model: DecisionModel, model_spec: str | None,
) -> Callable[[Any], str]:
    batch = {
        "provider": _provider_identity(model, model_spec=model_spec),
        "settings": model.model_kwargs[model._resolve_spec(model_spec)],
        "questions": questions.payload,
    }
    prefix = hashlib.sha256(json.dumps(batch, sort_keys=True, default=str).encode())

    def key(state: Any) -> str:
        digest = prefix.copy()
        digest.update(json.dumps(state, sort_keys=True, default=str).encode())
        return digest.hexdigest()

    return key


def row_key(
    state: Any, questions: Mapping[str, Question | dict], model: DecisionModel, model_spec: str | None = None
) -> str:
    """
    Return the cache key of deciding *questions* about one row's *state*
    with *model*: a hash of the row, the questions and the model's
    configuration, so a change to any of them asks again.
    """
    parsed = DecisionModel._parse_questions(state, dict(questions))
    return _row_key_function(parsed, model, model_spec)(state)


def _plan(
    model: DecisionModel,
    data: pd.DataFrame,
    questions: Mapping[str, Question | dict],
    columns: Sequence[str] | None,
    model_spec: str | None,
) -> tuple[_PreparedQuestions, list[dict[str, Any]], list[str]]:
    parsed = DecisionModel._parse_questions(data, dict(questions))
    key = _row_key_function(parsed, model, model_spec)
    # The rows as the model reads them, so the keys of the rows asked about match pending_rows'
    states = _json_rows(mask_frame(data), columns)
    return parsed, states, [key(state) for state in states]


def pending_rows(
    model: DecisionModel,
    data: pd.DataFrame,
    questions: Mapping[str, Question | dict],
    *,
    cache: Mapping[str, Any] | None = None,
    columns: Sequence[str] | None = None,
    model_spec: str | None = None,
) -> int:
    """
    Return how many provider calls :func:`decide_rows` would make: one per
    distinct row not in *cache*. Use it for an estimate before a run.
    """
    _, _, keys = _plan(model, data, questions, columns, model_spec)
    return len({key for key in keys if cache is None or key not in cache})


@dataclass
class RowDecisions:
    """The answers of :func:`decide_rows`, one per row of the data, in its order."""

    data: pd.DataFrame
    answers: list[dict[str, Answer]]
    usage: dict[str, float] = field(default_factory=dict)
    calls: int = 0
    cached: int = 0

    @property
    def frame(self) -> pd.DataFrame:
        """
        The data with a column per question and its probabilities and
        confidence: ``<name>`` holds a Noul's probability, a Choice's choice
        or a Score's score; ``<name>_p_<option>`` the probability of each
        option or score level; ``<name>_confidence`` the confidence.
        Raises a ValueError when one of these names is already a column
        of the data.
        """
        import pandas as pd

        columns: dict[str, list[Any]] = {}
        for i, answers in enumerate(self.answers):
            for name, answer in answers.items():
                values: dict[str, Any] = {}
                if isinstance(answer, NoulAnswer):
                    values[name] = answer.noul
                else:
                    values[name] = answer.choice if isinstance(answer, ChoiceAnswer) else answer.score
                    values.update({f"{name}_p_{option}": p for option, p in answer.probabilities.items()})
                    values[f"{name}_confidence"] = answer.confidence
                for column, value in values.items():
                    if column not in columns:
                        columns[column] = [None] * len(self.answers)
                    columns[column][i] = value
        if clashes := [column for column in columns if column in self.data.columns]:
            raise ValueError(
                f"The answers would replace the data's column(s) {clashes}; rename the question(s) or the column(s)."
            )
        return self.data.assign(**{
            column: pd.Series(values, index=self.data.index) for column, values in columns.items()
        })


def _add_usage(total: dict[str, float], usage: Mapping[str, Any]) -> None:
    for key, value in usage.items():
        if isinstance(value, int | float) and not isinstance(value, bool):
            total[key] = total.get(key, 0) + value


async def decide_rows(
    model: DecisionModel,
    data: pd.DataFrame,
    questions: Mapping[str, Question | dict],
    *,
    cache: MutableMapping[str, Any] | None = None,
    columns: Sequence[str] | None = None,
    model_spec: str | None = None,
    concurrency: int = 8,
    on_call: Callable[[Mapping[str, Any]], None] | None = None,
) -> RowDecisions:
    """
    Decide *questions* about each row of *data*, one provider call per
    distinct row that isn't cached.

    Parameters
    ----------
    model: DecisionModel
        The provider, e.g. from :func:`decision_model`.
    data: pandas.DataFrame
        The rows. Each row, as a JSON record of its *columns*, is the state
        the questions are asked about, with its personal data masked when
        data sharing masks it.
    questions: Mapping[str, Question | dict]
        The questions by name, answered together for each row.
    cache: MutableMapping | None
        Answers by :func:`row_key`, read before asking and filled with new
        answers. Keep it (e.g. in the node's stored output) so a filter
        change only asks about new rows. Its values are JSON-serializable.
    columns: Sequence[str] | None
        The columns the questions see; all of them by default.
    model_spec: str | None
        The entry of ``model.model_kwargs`` to use.
    concurrency: int
        At most this many calls run at once.
    on_call: Callable | None
        Called with each call's usage once its answers are cached. An
        exception it raises (a spend cap, say) stops new calls and is
        raised once the calls in flight finish.

    Returns
    -------
    RowDecisions
        The answers per row, the summed usage of the calls made, and how
        many calls were made and rows came from the cache.

    Raises
    ------
    PermissionError
        When data sharing keeps row values from models.
    """
    if sharing.share != "sample":
        raise PermissionError(
            f"Lumen's data sharing level is {sharing.share!r}, which keeps row values from models; "
            "deciding about data needs the 'sample' level."
        )
    parsed, states, keys = _plan(model, data, questions, columns, model_spec)
    # A bounded cache can evict both hits and earlier completions during this run.
    batch: dict[str, Any] = {}
    todo = {}
    for key, state in zip(keys, states, strict=True):
        if cache is not None and key in cache:
            batch[key] = cache[key]
        else:
            todo[key] = state
    usage: dict[str, float] = {}
    semaphore = asyncio.Semaphore(max(1, concurrency))

    errors: list[BaseException] = []
    calls = 0

    async def ask(key: str, state: dict[str, Any]) -> None:
        nonlocal calls
        async with semaphore:
            # After a failure no new call starts: a revoked key or a rate limit would fail every row.
            if errors:
                return
            calls += 1
            try:
                result = await model.invoke(state, parsed, model_spec=model_spec)
            except Exception as e:
                errors.append(e)
                return
        _add_usage(usage, result.usage)
        batch[key] = {name: answer.model_dump() for name, answer in result.answers.items()}
        if cache is not None:
            cache[key] = batch[key]
        if on_call is not None:
            try:
                on_call(result.usage)
            except Exception as e:
                errors.append(e)

    # The calls in flight finish before the error is raised, so the answers that did arrive stay cached.
    await asyncio.gather(*(ask(key, state) for key, state in todo.items()))
    if errors:
        raise errors[0]
    answers = [_answers.validate_python(batch[key]) for key in keys]
    return RowDecisions(data, answers, usage, calls=calls, cached=len(keys) - len(todo))
