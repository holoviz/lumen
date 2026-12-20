import hashlib
import json
import os
import re
import warnings

from collections.abc import Iterator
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
    import pandas as pd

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


# Prefer the native pydantic-ai provider when both libraries know the name.
PYDANTIC_AI_PROVIDERS = frozenset({
    "anthropic", "bedrock", "google", "groq", "mistral", "ollama", "openai", "openrouter",
})

_SECRET_PARAM = re.compile(r"key|secret|token|password|credential", re.IGNORECASE)
# Settings named like a secret that are limits on the output, kept when their value is a number
_TOKEN_LIMITS = frozenset({"max_tokens", "max_output_tokens", "max_completion_tokens", "max_new_tokens"})


def _is_secret(name: str, value: Any) -> bool:
    if name in _TOKEN_LIMITS and (value is None or (isinstance(value, int) and not isinstance(value, bool))):
        return False
    return bool(_SECRET_PARAM.search(name))


@dataclass(frozen=True)
class ResolvedModel:
    """A pydantic-ai model with a cache fingerprint and a label for display."""

    model: "Model"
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
        if key != "name" and not key.startswith("_") and not _is_secret(key, value)
        and isinstance(value, (str, int, float, bool, type(None), list, dict))
    }
    # An agent can bring an LLM of its own, which answers in place of the Planner's
    llm = values.get("llm")
    own_llm = _fingerprint(llm) if isinstance(llm, Llm) else ""
    return type(obj).__name__ + json.dumps(settings, sort_keys=True, default=str) + own_llm


def _is_llm(obj: Any) -> bool:
    if not isinstance(obj, param.Parameterized):
        return False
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
    if model.system == "openai" and (model.base_url or "").startswith("https://api.kilo.ai/"):
        return f"kilo:{model.model_name}"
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


# Client attributes that hand out credentials or rewrite requests when they are made, so nothing
# read beforehand tells which account a request acts as
_DYNAMIC_AUTH = (
    "_api_key_provider", "_azure_ad_token_provider", "_workload_identity_auth", "_provider", "_provider_runtime",
    "credentials", "_custom_auth",
)


def _client_settings(model: "Model") -> list | None:
    """
    Who a model client acts as and where it sends requests: the request
    settings of the model and every model it wraps (headers and bodies can
    name a project or carry a key), and the client's keys, tokens,
    organization, project, region, endpoint and default headers, for the
    SDK clients whose settings are known; no client settings for a local
    FunctionModel or TestModel. None for any other client, or one whose
    credentials are decided when a request is made, which nothing then
    tells apart from another, so it is never taken for one.
    """
    from pydantic_ai.models.function import FunctionModel
    from pydantic_ai.models.test import TestModel
    from pydantic_ai.models.wrapper import WrapperModel

    settings = []
    while True:
        try:
            settings.append(json.dumps(getattr(model, "settings", None), sort_keys=True, default=repr))
        except (TypeError, ValueError):
            # Keys no sort can order, e.g. str and int mixed, tell no account apart reliably
            return None
        if not isinstance(model, WrapperModel):
            break
        model = model.wrapped
    if isinstance(model, FunctionModel | TestModel):
        return settings
    try:
        client = model.client
    except Exception:
        return None
    module = type(client).__module__.split(".")[0]
    if module in ("openai", "anthropic", "groq"):
        http = getattr(client, "_client", None)
        if (
            any(vars(client).get(name) for name in _DYNAMIC_AUTH) or callable(getattr(client, "api_key", None))
            or getattr(http, "auth", None) is not None or any(getattr(http, "event_hooks", {}).get("request", ()))
        ):
            return None
        names = (
            "api_key", "auth_token", "organization", "project", "base_url", "_api_version",
            "_azure_ad_token", "_custom_headers", "_credential_headers", "_custom_query",
        )
        return [*settings, module, type(client).__name__, *(str(getattr(client, name, None)) for name in names)]
    if module == "google":
        api = getattr(client, "_api_client", None)
        if api is None or api.vertexai or getattr(api, "_credentials", None) is not None:
            # Vertex AI acts as whichever account its credentials hold
            return None
        return [*settings, "google", str(api.api_key), str(api._http_options.base_url), str(getattr(api._http_options, "headers", None))]
    if module == "botocore":
        from botocore.credentials import Credentials

        credentials = getattr(getattr(client, "_request_signer", None), "_credentials", None)
        if type(credentials) is not Credentials:
            # Refreshable or absent credentials say nothing about the account they will act as
            return None
        return [
            *settings, "bedrock", credentials.access_key, credentials.secret_key, str(credentials.token),
            client.meta.region_name, client.meta.endpoint_url,
        ]
    return None


def model_identity(model: "Model") -> str | None:
    """
    What a model client is: its class, model name, endpoint and settings
    (see model_fingerprint) and a digest of who it acts as (see
    _client_settings), never a credential itself. None for a client whose
    credentials are unknown: only the same client object is then the same.
    """
    settings = _client_settings(model)
    if settings is None:
        return None
    digest = hashlib.sha256(json.dumps(settings, default=str).encode()).hexdigest()[:16]
    return f"{model_fingerprint(model)}\0{digest}"


def _public_settings(settings: dict | None) -> dict | None:
    """Model settings without credentials: headers can carry an Authorization token."""
    if not settings:
        return settings
    return {k: v for k, v in settings.items() if k != "extra_headers" and not _is_secret(k, v)}


def _unsupported_provider(name: str) -> TypeError:
    return TypeError(
        f"{name} has no pydantic-ai equivalent. Pass a pydantic-ai model or a "
        "'provider:model' string, or use llama.cpp, MLX, Ollama or LM Studio through an "
        "OpenAI-compatible server with OpenAI(endpoint=..., api_key=...)."
    )


def _llm_from_string(provider: str, name: str | None) -> "Llm":
    from .llm import llm_class

    if provider == "webllm":
        # WebLLM would try to import its optional browser runtime on construction.
        raise _unsupported_provider("WebLLM")
    cls = llm_class(provider)
    if not name:
        return cls()
    defaults = cls.param.model_kwargs.default
    return cls(model_kwargs={**defaults, "default": {**defaults.get("default", {}), "model": name}})


def _check_options(options: dict) -> None:
    """Reject removed options before any data access or model call."""
    if "backend" in options or "LUMEN_AI_BACKEND" in os.environ:
        setting = "backend=" if "backend" in options else "LUMEN_AI_BACKEND"
        warnings.warn(
            f"Remove {setting}: the agent backend is the only notebook backend.", FutureWarning,
            skip_file_prefixes=(os.path.dirname(os.path.dirname(__file__)) + os.sep,),
        )
        options.pop("backend", None)
    if options.pop("confirm", False):
        raise ValueError(
            "confirm=True is no longer supported: the agent chooses and runs tools in one turn. "
            "Ask without confirm and inspect answer.trace afterwards."
        )
    if options.pop("agents", None) is not None:
        raise TypeError("Remove agents=: the notebook API uses the FlowDash agent and its tools.")
    if options:
        raise TypeError(f"Unexpected keyword argument {next(iter(options))!r}")


def resolve_model(model: "Llm | Model | str", **options) -> ResolvedModel:
    """Resolve a pydantic-ai model, provider:model name or convertible Lumen Llm."""
    if options:
        _check_options(options)
    model = as_model(model)
    return ResolvedModel(model, model_fingerprint(model), model_label(model))


def as_model(model: "Llm | Model | str") -> "Model":
    """The pydantic-ai model for a model, provider:model name or Lumen Llm, without its fingerprint or label."""
    from pydantic_ai.models import Model, infer_model

    if isinstance(model, str):
        provider, _, name = model.partition(":")
        if provider not in PYDANTIC_AI_PROVIDERS:
            from .llm import LLM_PROVIDERS
            if provider in LLM_PROVIDERS or provider == "webllm":
                model = _llm_from_string(provider, name)
        if isinstance(model, str):
            model = infer_model(model)
    if _is_llm(model):
        model = to_pydantic_ai(model)
    if not isinstance(model, Model):
        raise TypeError(
            f"Expected a Lumen Llm, a pydantic-ai Model or a 'provider:model' string, not {type(model).__name__}."
        )
    return model


async def shared_rows(answer: Any, rows: "pd.DataFrame") -> "pd.DataFrame | None":
    """
    ``rows`` of the answer's data as data sharing lets the model read them,
    so personal data it renamed or computed from stays masked; None when
    no values may be shown. An agent answer carries what its session
    traced of its node, else the answer's query decides.
    """
    from ..config import SOURCE_TABLE_SEPARATOR
    from ..data.sharing import masked
    from ..data.sql import disclosure, prepare_disclosure

    shown = getattr(answer, "_shown", None)
    if shown is None:
        allowed = None
        if visible := getattr(answer, "_visible_slugs", None):
            allowed = {slug.split(SOURCE_TABLE_SEPARATOR, 1)[-1].lower() for slug in visible}
        samples = await prepare_disclosure(answer.sql, answer.source, allowed=allowed)
        shown = disclosure(rows, answer.sql, answer.source, samples)
    if not (shown.labels and shown.values):
        return None
    return masked(rows, also=shown.masked)[0]


def _shapes(df: "pd.DataFrame | None") -> Iterator[Any]:
    """
    Yield the shapes the result has: a single cell, the values of a single
    column, a single row, then all rows as records. Values are Python
    objects with missing values represented by None.
    """
    if df is None or df.empty:
        return
    if len(df.columns) == 1:
        column = df.iloc[:, 0]
        if column.hasnans:
            column = column.astype(object).where(column.notna(), None)
        values = column.tolist()
        if len(values) == 1:
            yield values[0]
        yield values
        records = [{column.name: value} for value in values]
    else:
        records = df.astype(object).where(df.notna(), None).to_dict("records")
    if len(records) == 1:
        yield records[0]
    yield records


def _openai_identity(llm: "Llm") -> dict[str, str]:
    """
    The key and endpoint an OpenAI-compatible Llm's client must use, so the
    OpenAI SDK never falls back to OPENAI_API_KEY or OPENAI_BASE_URL for
    another provider's API. A keyless local server gets a placeholder.
    """
    from . import llm as lumen_llm

    name = type(llm).__name__
    if isinstance(llm, lumen_llm.AzureOpenAI):
        if not llm.endpoint:
            raise ValueError(f"{name} needs an endpoint: pass endpoint= or set AZUREAI_ENDPOINT_URL.")
        if not llm.api_key:
            raise ValueError(f"{name} needs an API key: pass api_key= or set {llm.api_key_env_var}.")
        return {}
    identity = {}
    if type(llm) is not lumen_llm.OpenAI and not llm.endpoint:
        raise ValueError(f"{name} needs an endpoint: pass endpoint=.")
    # Each provider reads its own variable when made (see APIKeyServiceMixin), so the key is never OpenAI's
    if llm.api_key:
        identity["api_key"] = llm.api_key
    elif isinstance(llm, lumen_llm.AINavigator):
        identity["api_key"] = "not-needed"
    else:
        raise ValueError(f"{name} needs an API key: pass api_key= or set {llm.api_key_env_var}.")
    if llm.endpoint:
        identity["base_url"] = llm.endpoint
    return identity


def to_pydantic_ai(llm: "Llm", model_type: str = "default") -> "Model":
    """
    Convert a Lumen Llm to the pydantic-ai model it describes, with the same
    model name, endpoint and credentials (and for OpenAI-compatible APIs
    the same client settings, e.g. the organization).

    Notebook calls convert Llm instances automatically.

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
    from .services import refresh_environment

    refresh_environment(llm)
    unsupported = (
        lumen_llm.LlmCli, lumen_llm.LlamaCpp, lumen_llm.MLX, lumen_llm.WebLLM,
        lumen_llm.LiteLLM, lumen_llm.AzureMistralAI,
    )
    supported = (
        lumen_llm.Anthropic, lumen_llm.AzureOpenAI, lumen_llm.Bedrock, lumen_llm.Google,
        lumen_llm.MistralAI, lumen_llm.OpenAI,
    )
    if isinstance(llm, unsupported) or not isinstance(llm, supported):
        raise _unsupported_provider(type(llm).__name__)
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
    client = llm._instantiate_client(async_client=True, **_openai_identity(llm))
    if type(llm) is not lumen_llm.OpenAI and not isinstance(llm, lumen_llm.AzureOpenAI):
        # The OpenAI SDK reads OPENAI_ORG_ID and OPENAI_PROJECT_ID, which belong to OpenAI's own API.
        # Lumen has no project setting, so only an organization given to this provider is kept.
        client.project = None
        if not llm.organization:
            client.organization = None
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
    model = model_cls(name, provider=provider)
    if llm.mode is lumen_llm.Mode.MD_JSON:
        # Some routes, e.g. Kilo's keyless free tier, reject a forced tool call or a
        # response_format, so structured results are asked for as JSON in plain text
        profile = {
            **model.profile, "default_structured_output_mode": "prompted",
            "supports_json_object_output": False, "supports_json_schema_output": False,
        }
        model = model_cls(name, provider=provider, profile=profile)
    return model
