import json
import os
import re

from contextvars import ContextVar
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING, Annotated, Any, Literal,
)

import param

from pydantic import (
    BaseModel, Field, field_validator, model_validator,
)

from .config import MissingContextError

if TYPE_CHECKING:
    from pydantic_ai.models import Model

    from .llm import Llm


class EscapeBaseModel(BaseModel):

    insufficient_context_reason: str = Field(
        description="If lacking sufficient context, explain why; else use ''. Do not base off the user query; only from the data context provided.",
        examples=[
            "A timeseries is requested but SQL only provides customer and order data; please include a time dimension",
            "The previous result is one aggregated value; try a different aggregation or more dimensions",
            ""
        ]
    )

    insufficient_context: bool = Field(
        description="True if lacking context, else False. If True, leave other fields empty.",
    )

    def model_post_init(self, __context):
        """
        After model initialization, check if insufficient_context. If it is,
        raise a MissingContextError with the provided explanation to stop further processing.
        """
        if self.insufficient_context:
            raise MissingContextError(self.insufficient_context_reason)


class ErrorDescription(BaseModel):
    """
    Represents a user-facing error explanation.

    Style rules:
    - Do not use first-person pronouns (“I”, “we”).
    - All outputs must be written in neutral, system-level language.

    Guidance:
    - If you think it's an internal error, indicate that the user should rerun.
    - Otherwise, ask the user to either replan OR clarify their questions.
    - You are given the error type, message, the user query, and the plan the planning agent came up with.
    """

    explanation: str = Field(
        description="A brief description of the error suitable for a non-technical user.",
        max_length=300
    )
class YesNo(BaseModel):

    yes: bool = Field(description="True if yes, otherwise False.")


class ChunkContext(BaseModel):

    context: str = Field(description="A short description that situates the chunk within the document.")


class ThinkingYesNo(BaseModel):

    chain_of_thought: str = Field(
        description="In 1-2 sentences, explain your reasoning for yes or no.",
        examples=[
            "The query asks for top 10 hosts which requires extending the existing aggregation from LIMIT 1 to LIMIT 10.",
            "The data contains location and count columns needed for a bar chart visualization."
        ])

    yes: bool = Field(description="True if yes, otherwise False.")


class FollowUpClassification(BaseModel):
    """Classify how a follow-up question relates to existing data."""

    chain_of_thought: str = Field(
        description="In 1-2 sentences, explain which data source can answer this question and why.",
        examples=[
            "The user wants to filter the existing derived table avg_sst_by_season to two seasons — this table already has the season column with OND and MJJ values.",
            "The user wants a bar chart of the data already in memory — no new query needed.",
            "The user is asking about a completely different metric (temperature vs rainfall) — need a fresh query.",
        ]
    )

    follow_up_type: Literal["direct", "derived", "new"]


class InsertLine(BaseModel):
    op: Literal["insert"] = "insert"
    line_no: int = Field(ge=1, description=(
        "Insert new content BEFORE this original line number (1-based). "
        "To append after the last line, use line_no = last_line + 1. "
        "Multiple inserts at the same line_no appear in the order given."
    ))
    line: str = Field(min_length=1, description="Content for the new line (must be non-empty).")

class ReplaceLine(BaseModel):
    op: Literal["replace"] = "replace"
    line_no: int = Field(ge=1, description="The original line number (1-based) to replace.")
    line: str = Field(description="The new content for the line (empty string is allowed).")

class DeleteLine(BaseModel):
    op: Literal["delete"] = "delete"
    line_no: int = Field(ge=1, description="The original line number (1-based) to delete.")

LineEdit = Annotated[
    InsertLine | ReplaceLine | DeleteLine,
    Field(discriminator="op")
]

# The lines a RetrySpec edits and whether they are YAML, set while revising,
# so an edit that leaves out its op can be read against the line it points at
revision_lines: ContextVar[tuple[list[str], bool] | None] = ContextVar("revision_lines", default=None)


def _line_key(line: str) -> tuple[str, str] | None:
    """The indent and YAML key of a line, e.g. ("  ", "color"), if it has one."""
    stripped = line.lstrip()
    if ":" not in stripped:
        return None
    return line[:len(line) - len(stripped)], stripped.split(":", 1)[0]


def _infer_op(edit: dict[str, Any], revision: tuple[list[str], bool] | None) -> str:
    if "line" not in edit:
        return "delete"
    if revision is None:
        # Without the text, assume a change
        return "replace"
    lines, is_yaml = revision
    line_no = edit.get("line_no")
    if not isinstance(line_no, int) or not 1 <= line_no <= len(lines):
        # Past the end can only add a line, e.g. LIMIT 10 after a query
        return "insert"
    if not is_yaml:
        # SQL lines (a::INT, '00:00') only seem to have YAML keys
        return "replace"
    old, new = _line_key(lines[line_no - 1]), _line_key(edit["line"])
    # A different key at that spot adds a line, e.g. color: before x:
    return "insert" if old is not None and new is not None and old != new else "replace"


class RetrySpec(BaseModel):
    """Represents a revision of text with its content and changes."""

    chain_of_thought: str = Field(
        description="In 1-2 sentences, explain the plan to revise the text based on the feedback provided.",
        examples=[
            "The SQL query failed due to missing quotes around the column name. Will add double quotes to fix the syntax error.",
            "The chart needs horizontal bars instead of vertical. Will swap x and y encodings."
        ])
    edits: list[LineEdit] = Field(description="A list of line edits based on the chain_of_thought.")

    @field_validator("edits", mode="before")
    @classmethod
    def default_missing_op(cls, edits: Any) -> Any:
        # Small models often leave out "op" and fail every retry on it, so
        # it is read from the edit and the line it points at
        if not isinstance(edits, list):
            return edits
        revision = revision_lines.get()
        return [
            {**edit, "op": _infer_op(edit, revision)}
            if isinstance(edit, dict) and "op" not in edit else edit
            for edit in edits
        ]

    @model_validator(mode="after")
    def validate_indices_nonconflicting(self) -> "RetrySpec":
        # Disallow more than one delete/replace on the same original index.
        seen_replace_or_delete: set[int] = set()
        for e in self.edits:
            if e.op in ("replace", "delete"):
                if e.line_no in seen_replace_or_delete:
                    raise ValueError(
                        f"Multiple {e.op}/delete edits targeting the same line_no={e.line_no} "
                        "are ambiguous. Combine them or split into separate patches."
                    )
                seen_replace_or_delete.add(e.line_no)
        return self


# Model resolution: which model a question runs on, and on which backend.
# pydantic-ai is optional, so it is only imported by the functions that need it.

Backend = Literal["auto", "legacy", "agent"]

BACKENDS = ("auto", "legacy", "agent")

# Lumen provider names that pydantic-ai also knows, so "openai:gpt-5" goes to
# the agent backend under "auto" whether or not pydantic-ai is installed. The
# rest, e.g. kilo, litellm and the CLIs, build a Lumen Llm.
PYDANTIC_AI_PROVIDERS = frozenset({
    "anthropic", "bedrock", "google", "groq", "mistral", "ollama", "openai", "openrouter",
})

_SECRET_PARAM = re.compile(r"key|secret|token|password|credential", re.IGNORECASE)


@dataclass(frozen=True)
class ResolvedModel:
    """A model with the backend it runs on, a cache fingerprint and a label for display."""

    model: Any
    kind: Literal["legacy", "agent"]
    fingerprint: str
    label: str


def _fingerprint(obj: param.Parameterized) -> str:
    """
    The plain settings of a component, e.g. an LLM's endpoint and temperature
    or an agent's own limits, as a string. Secrets and objects such as the
    interface or another LLM are left out.
    """
    from .llm import Llm

    values = obj.param.values()
    settings = {
        key: value for key, value in values.items()
        # Private params, e.g. _ready, are state, not settings
        if key != "name" and not key.startswith("_") and not _SECRET_PARAM.search(key)
        and isinstance(value, (str, int, float, bool, type(None), list, dict))
    }
    # An agent can bring an LLM of its own, which answers in place of the Planner's
    llm = values.get("llm")
    own_llm = _fingerprint(llm) if isinstance(llm, Llm) else ""
    return type(obj).__name__ + json.dumps(settings, sort_keys=True, default=str) + own_llm


def resolve_backend(backend: str | None = None) -> str:
    """The backend to use: the one given, else LUMEN_AI_BACKEND, else "auto"."""
    backend = (backend or os.environ.get("LUMEN_AI_BACKEND") or "auto").lower()
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, not {backend!r}.")
    return backend


def _is_llm(obj: Any) -> bool:
    from .llm import Llm
    return isinstance(obj, Llm)


def _llm_model_name(llm: "Llm", model_type: str = "default") -> str | None:
    kwargs = llm.model_kwargs.get(model_type) or llm.model_kwargs.get("default") or {}
    return kwargs.get("model") or kwargs.get("model_slug")


def model_label(model: "Llm | Model") -> str:
    """A short name for a model, as ``provider:model``, e.g. ``openai:gpt-5.4-mini``."""
    if _is_llm(model):
        from .llm import LLM_PROVIDERS
        providers = {cls: name for name, cls in LLM_PROVIDERS.items()}
        provider = providers.get(type(model).__name__, type(model).__name__.lower())
        name = _llm_model_name(model)
        return f"{provider}:{name}" if name else provider
    return f"{model.system}:{model.model_name}"


def model_fingerprint(model: "Llm | Model") -> str:
    """
    The settings that decide what a model answers, as a string to key caches
    with: the class, the model name, the endpoint and the settings, never
    the credentials.
    """
    if _is_llm(model):
        return _fingerprint(model) + json.dumps(model.model_kwargs, sort_keys=True, default=str)
    return type(model).__name__ + json.dumps({
        "system": model.system, "model": model.model_name, "base_url": model.base_url,
        "settings": _public_settings(model.settings),
    }, sort_keys=True, default=str)


def _public_settings(settings: dict | None) -> dict | None:
    """Model settings without credentials: headers can carry an Authorization token."""
    if not settings:
        return settings
    return {k: v for k, v in settings.items() if k != "extra_headers" and not _SECRET_PARAM.search(k)}


def _llm_from_string(provider: str, name: str) -> "Llm":
    from .llm import llm_class

    cls = llm_class(provider)
    if not name:
        return cls()
    defaults = cls.param.model_kwargs.default
    return cls(model_kwargs={**defaults, "default": {**defaults.get("default", {}), "model": name}})


def _model_from_string(spec: str) -> "Model":
    try:
        from pydantic_ai.models import infer_model
    except ImportError as e:
        raise ImportError(
            f"{spec!r} names a pydantic-ai model, which needs pydantic-ai: install it with "
            "`pip install pydantic-ai-slim`, or pass backend='legacy' to use Lumen's own LLM classes."
        ) from e
    return infer_model(spec)


def resolve_model(model: "Llm | Model | str", backend: Backend | None = None) -> ResolvedModel:
    """
    Resolve a model and the backend it runs on.

    Parameters
    ----------
    model: Llm | Model | str
        A Lumen Llm, a pydantic-ai Model or a ``"provider:model"`` string.
        A string with a provider pydantic-ai knows, e.g. ``"openai:gpt-5.4-mini"``,
        names a pydantic-ai model. Other providers Lumen knows, e.g.
        ``"kilo:kilo-auto/free"``, build a Lumen Llm.
    backend: "auto" | "legacy" | "agent" | None
        "auto" runs a Lumen Llm on the legacy backend and a pydantic-ai model
        on the agent backend. "legacy" builds a Lumen Llm from a string.
        "agent" converts a Lumen Llm with to_pydantic_ai. None reads
        LUMEN_AI_BACKEND, and defaults to "auto".

    Returns
    -------
    ResolvedModel
        The model, its kind ("legacy" or "agent"), a cache fingerprint and a label.
    """
    backend = resolve_backend(backend)
    if isinstance(model, str):
        provider, _, name = model.partition(":")
        # A Lumen-only provider builds an Llm, which backend="agent" then converts
        model = _llm_from_string(provider, name) if builds_lumen_llm(model, backend) else _model_from_string(model)
    if _is_llm(model):
        if backend == "agent":
            model = to_pydantic_ai(model)
    elif backend == "legacy":
        raise TypeError(
            f"The legacy backend runs Lumen Llm objects, not {type(model).__name__}; "
            "pass a Lumen Llm or use backend='auto'."
        )
    elif not _is_pydantic_ai_model(model):
        raise TypeError(
            f"Expected a Lumen Llm, a pydantic-ai Model or a 'provider:model' string, not {type(model).__name__}."
        )
    kind = "legacy" if _is_llm(model) else "agent"
    return ResolvedModel(model, kind, model_fingerprint(model), model_label(model))


def builds_lumen_llm(spec: str, backend: Backend | None = None) -> bool:
    """
    Whether a ``"provider:model"`` string builds a Lumen Llm rather than a
    pydantic-ai model: always on the legacy backend, and otherwise for a
    provider only Lumen knows, e.g. ``"kilo"``. Builds nothing.
    """
    from .llm import LLM_PROVIDERS

    provider = spec.partition(":")[0]
    return resolve_backend(backend) == "legacy" or (provider not in PYDANTIC_AI_PROVIDERS and provider in LLM_PROVIDERS)


def _is_pydantic_ai_model(obj: Any) -> bool:
    try:
        from pydantic_ai.models import Model
    except ImportError:
        return False
    return isinstance(obj, Model)


def to_pydantic_ai(llm: "Llm", model_type: str = "default") -> "Model":
    """
    Convert a Lumen Llm to the pydantic-ai model it describes, with the same
    model name, endpoint and credentials (and for OpenAI-compatible APIs
    the same client settings, e.g. the organization).

    Lumen never converts an Llm by itself: call this to run an Llm on the agent backend.

    Parameters
    ----------
    llm: Llm
        The LLM, e.g. ``OpenAI(endpoint=...)`` or ``Anthropic()``.
    model_type: str
        The entry of ``llm.model_kwargs`` to take the model name from.

    Returns
    -------
    pydantic_ai.models.Model

    Raises
    ------
    TypeError
        For an LLM pydantic-ai has no model for: LlamaCpp, MLX, WebLLM,
        LiteLLM, Azure Mistral and the coding CLIs.
    """
    from . import llm as lumen_llm

    unsupported = (
        lumen_llm.LlmCli, lumen_llm.LlamaCpp, lumen_llm.MLX, lumen_llm.WebLLM,
        lumen_llm.LiteLLM, lumen_llm.AzureMistralAI,
    )
    supported = (
        lumen_llm.Anthropic, lumen_llm.AzureOpenAI, lumen_llm.Bedrock, lumen_llm.Google,
        lumen_llm.MistralAI, lumen_llm.OpenAI,
    )
    if isinstance(llm, unsupported) or not isinstance(llm, supported):
        raise TypeError(
            f"{type(llm).__name__} has no pydantic-ai equivalent, so it can only run on "
            "Lumen's legacy backend. Pass a pydantic-ai model or a 'provider:model' string "
            "to use the agent backend."
        )
    name = _llm_model_name(llm, model_type)
    if isinstance(llm, lumen_llm.AnthropicBedrock | lumen_llm.Bedrock):
        from pydantic_ai.models.bedrock import BedrockConverseModel
        from pydantic_ai.providers.bedrock import BedrockProvider
        return BedrockConverseModel(name, provider=BedrockProvider(
            aws_access_key_id=llm.aws_access_key_id, aws_secret_access_key=llm.api_key,
            aws_session_token=llm.aws_session_token, region_name=llm.region_name,
        ))
    if isinstance(llm, lumen_llm.Anthropic):
        from pydantic_ai.models.anthropic import AnthropicModel
        from pydantic_ai.providers.anthropic import AnthropicProvider
        return AnthropicModel(name, provider=AnthropicProvider(api_key=llm.api_key))
    if isinstance(llm, lumen_llm.Google):
        from pydantic_ai.models.google import GoogleModel
        from pydantic_ai.providers.google import GoogleProvider
        return GoogleModel(name, provider=GoogleProvider(api_key=llm.api_key))
    if isinstance(llm, lumen_llm.MistralAI):
        from pydantic_ai.models.mistral import MistralModel
        from pydantic_ai.providers.mistral import MistralProvider
        return MistralModel(name, provider=MistralProvider(api_key=llm.api_key))

    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel

    # Lumen's own client carries the endpoint, key, organization and API version
    client = llm._instantiate_client(async_client=True)
    if isinstance(llm, lumen_llm.AzureOpenAI):
        from pydantic_ai.providers.azure import AzureProvider
        return OpenAIChatModel(name, provider=AzureProvider(openai_client=client))
    if isinstance(llm, lumen_llm.OpenRouter):
        from pydantic_ai.providers.openrouter import OpenRouterProvider
        provider = OpenRouterProvider(openai_client=client)
    elif isinstance(llm, lumen_llm.Ollama):
        from pydantic_ai.providers.ollama import OllamaProvider
        provider = OllamaProvider(openai_client=client)
    else:
        # OpenAI itself and the OpenAI-compatible APIs: Groq, Kilo, AI Navigator and AI Catalyst
        from pydantic_ai.providers.openai import OpenAIProvider
        provider = OpenAIProvider(openai_client=client)
    model_cls = OpenAIResponsesModel if llm.api == "responses" else OpenAIChatModel
    return model_cls(name, provider=provider)
