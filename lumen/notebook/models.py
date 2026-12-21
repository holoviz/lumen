"""
Model resolution for notebook questions: pydantic-ai models, ``provider:model``
names and convertible Lumen Llms, with the labels and fingerprints answers
and caches are keyed by, plus the typed-result helpers.
"""
import json
import os
import re
import warnings

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import param

if TYPE_CHECKING:
    import pandas as pd

    from pydantic_ai.models import Model

    from ..ai.llm import Llm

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
    from ..ai.llm import Llm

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
    from ..ai.llm import Llm
    return isinstance(obj, Llm)


def _llm_model_name(llm: "Llm", model_type: str = "default") -> str | None:
    kwargs = llm.model_kwargs.get(model_type) or llm.model_kwargs.get("default") or {}
    return kwargs.get("model") or kwargs.get("model_slug")


def model_label(model: "Llm | Model") -> str:
    """A short name for a model, as ``provider:model``, e.g. ``openai:gpt-5.4-mini``."""
    if _is_llm(model):
        from ..ai.llm import LLM_PROVIDERS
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
    from ..ai.llm import llm_class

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
            from ..ai.llm import LLM_PROVIDERS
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
    from ..ai import llm as lumen_llm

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
    from ..ai import llm as lumen_llm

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
