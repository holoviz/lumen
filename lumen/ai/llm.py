from __future__ import annotations

import asyncio
import base64
import contextvars
import inspect
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
import traceback

from collections.abc import Awaitable, Callable
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import lru_cache, partial
from pathlib import Path
from typing import (
    TYPE_CHECKING, Any, Literal, NotRequired, TypedDict, cast,
)
from urllib.parse import urlsplit

import instructor
import openai
import panel as pn
import param
import requests

from instructor import Mode, patch
from instructor.dsl.partial import Partial
from instructor.processing.multimodal import Image
from openai import OpenAI as OpenAIClient
from pydantic import BaseModel, ValidationError, create_model

from .config import UNRECOVERABLE_ERRORS
from .interceptor import Interceptor
from .services import (
    PROVIDER_ENV_VARS, AnthropicMixin, AzureMistralAIMixin, AzureOpenAIMixin,
    BedrockMixin, GenAIMixin, LlamaCppMixin, MistralAIMixin, OpenAIMixin,
)
from .tool_trace import (
    ModelCall, ToolCall, capture_trace, is_tracing, record_trace,
)
from .usage import (
    UsageCollector, capture_usage, meter_method, parse_usage, record_usage,
)
from .utils import (
    format_exception, format_msg_content, format_tool_error,
    format_unknown_name, log_debug, truncate_string,
)

if TYPE_CHECKING:
    from .tools import FunctionTool
    from .tools.mcp import MCPTool

class Message(TypedDict):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | Image | list[dict[str, Any]]
    name: NotRequired[str]
    tool_call_id: NotRequired[str]
    tool_calls: NotRequired[list[dict[str, Any]]]


class ImageResponse(BaseModel):
    # To easily analyze images, we need instructor patch activated,
    # so we use a pass-thru dummy string basemodel
    output: str


# Agents that benefit from a tighter budget, like SQLAgent, pass their own.
DEFAULT_MAX_TOOL_ROUNDS = 16

DUPLICATE_TOOL_CALL_NOTE = (
    "[Identical call already made in this request; returning the earlier result. "
    "Use it rather than repeating the call.]\n"
)


@dataclass
class SubmitTool:
    """
    A tool through which the model delivers its structured answer inside the tool loop.

    Offering the response model as a tool lets a request that needs no other
    tool finish in one call, and keeps the tool transcript in the prompt that
    produces the answer instead of re-sending it for a separate structured call.

    ``validate`` receives the parsed response model and raises to reject it;
    the exception message is returned to the model as the tool result so it
    can correct the answer with the context it already has.
    """

    name: str
    description: str
    validate: Callable[[BaseModel], Awaitable[None] | None] | None = None
    model: type[BaseModel] | None = None


@dataclass
class ToolLoopState:
    """Per-request bookkeeping shared by every round of one tool loop."""

    max_rounds: int = DEFAULT_MAX_TOOL_ROUNDS
    submit: SubmitTool | None = None
    rounds: int = 0
    results: dict[str, str] = field(default_factory=dict)
    answer: BaseModel | None = None
    # Set once a round past the budget has been answered; the next one stops the loop.
    closed: bool = False

    @property
    def exhausted(self) -> bool:
        return self.rounds >= self.max_rounds

    def _final_instruction(self) -> str:
        return f"call `{self.submit.name}`" if self.submit else "give your final answer"

    def budget_note(self) -> str:
        remaining = self.max_rounds - self.rounds
        if remaining > 0:
            return f"\n\n[Tool round {self.rounds} of {self.max_rounds}; {remaining} remaining.]"
        return (
            f"\n\n[Tool budget exhausted after {self.max_rounds} rounds; further tool "
            f"calls will not run. Now {self._final_instruction()}.]"
        )

    def not_run_note(self) -> str:
        return (
            f"Not run: the tool budget of {self.max_rounds} rounds is exhausted. "
            f"Now {self._final_instruction()}."
        )


def inline_schema_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """Resolve local ``$ref``s so providers that reject ``$defs`` (e.g. Gemini) accept the schema."""
    defs = schema.get("$defs", {})

    def resolve(node) -> Any:
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/$defs/"):
                target = resolve(defs[ref.rsplit("/", 1)[-1]])
                return {**target, **{k: resolve(v) for k, v in node.items() if k != "$ref"}}
            return {k: resolve(v) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [resolve(item) for item in node]
        return node

    return resolve(schema)


def format_validation_error(error: ValidationError, skip: tuple[str, ...] | list[str] = ()) -> str:
    """One line per pydantic error, dropping errors on fields in ``skip``."""
    parts = []
    for err in error.errors():
        loc = err.get("loc") or ()
        if loc and loc[0] in skip:
            continue
        where = ".".join(str(part) for part in loc) or "arguments"
        parts.append(f"{where}: {err.get('msg')}")
    return "; ".join(parts)


BASE_MODES = list(Mode)

# LLM Provider Configuration
# Mapping from provider names to LLM class names
LLM_PROVIDERS = {
    'openai': 'OpenAI',
    'google': 'Google',
    'anthropic': 'Anthropic',
    'anthropic-bedrock': 'AnthropicBedrock',
    'bedrock': 'Bedrock',
    'mistral': 'MistralAI',
    'azure-openai': 'AzureOpenAI',
    'azure-mistral': 'AzureMistralAI',
    'groq': 'Groq',
    "ai-navigator": "AINavigator",
    "ai-catalyst": "AICatalyst",
    'ollama': 'Ollama',
    'llama-cpp': 'LlamaCpp',
    'mlx': 'MLX',
    'litellm': 'LiteLLM',
    'openrouter': 'OpenRouter',
    'orcarouter': 'OrcaRouter',
    'kilo': 'Kilo',
    'codex-cli': 'CodexCli',
    'claude-code': 'ClaudeCode',
    'copilot-cli': 'CopilotCli',
    'antigravity-cli': 'AntigravityCli',
}

# Request parameters an OpenAI-compatible model may reject, and the value to
# retry with; None omits the parameter entirely. Applied only after the API
# names the parameter in a 400, so new models need no entry here.
ADAPTIVE_KWARGS = {
    "temperature": None,
    "reasoning_effort": "none",
}

# Fields in which reasoning models return their reasoning. Some require it to be
# sent back on each assistant tool-call message, under the name they used.
REASONING_FIELDS = ("reasoning_content", "reasoning", "reasoning_details")

# Every content shape a message may carry an image in, before and after
# _check_for_image normalises it.
IMAGE_TYPES = (bytes, Image, pn.pane.image.ImageBase)

# How OpenAI-compatible APIs and gateways say a model cannot read images at all.
IMAGE_CAPABILITY_ERROR = re.compile(
    r"(not|n't|endpoints found that) support images?\b|image_url is only supported|supports text(?: input)? only"
    r"|messages\[\d+\]\.content must be a string",
    re.IGNORECASE,
)

# How Kilo's routed models refuse a forced tool call or structured output:
# a generic upstream error, or naming the tool choice it cannot honour
KILO_STRUCTURED_REJECTION = re.compile(r"upstream_error|tool[ _]choice", re.IGNORECASE)

# model_kwargs entries that configure routing rather than the provider client,
# and so must never reach an SDK constructor.
ROUTING_KEYS = ("routing", "description")

# The spec keys every provider shares, described for the routing prompt. Agent
# specs are added on top by the UI layer, which can reach agent metadata.
SPEC_DESCRIPTIONS = {
    "default": "General purpose model for most tasks",
    "edit": "Advanced model for retry & edit tasks",
    "ui": "Lightweight model for UI interactions",
}


@lru_cache
def build_route_spec_model(spec_keys: tuple[str, ...]) -> type[BaseModel]:
    """Build the pydantic model constraining the routing model's output.

    The ``model_spec`` field is constrained via a ``Literal`` to the keys
    present in ``model_kwargs``, so a hallucinated key cannot silently fall
    back to ``'default'`` unnoticed. Cached on the keys because instructor
    re-derives the JSON schema per class, and routing runs on every call.
    """
    return create_model("RouteSpec", model_spec=(Literal[*spec_keys], ...))


def strip_images(messages: list[Message]) -> list[Message]:
    """Copy of messages with every image shape removed, keeping all text."""
    stripped = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            content = [
                item for item in content
                if not isinstance(item, IMAGE_TYPES)
                and not (isinstance(item, dict) and item.get("type") == "image_url")
            ]
        elif isinstance(content, IMAGE_TYPES):
            content = ""
        stripped.append({**message, "content": content})
    return stripped


def is_image_rejection(error: BaseException | None) -> bool:
    """Whether a text-only model rejected image content somewhere on the cause chain.

    Only capability errors count; a vision model rejecting one bad image
    (too large, wrong format) keeps vision enabled.
    """
    while error is not None:
        if isinstance(error, (openai.BadRequestError, openai.NotFoundError)) and IMAGE_CAPABILITY_ERROR.search(str(error)):
            return True
        error = error.__cause__
    return False


def find_bad_request(error: BaseException | None) -> openai.BadRequestError | None:
    """Find a provider 400 on an exception's cause chain, if there is one."""
    while error is not None:
        if isinstance(error, openai.BadRequestError):
            return error
        error = error.__cause__
    return None


def ollama_models(endpoint: str | None = None, timeout: float = 0.5) -> list[str] | None:
    """The models pulled on an Ollama server, or None if it is not reachable."""
    base_url = (endpoint or Ollama.param.endpoint.default).rstrip("/").removesuffix("/v1")
    try:
        tags = requests.get(f"{base_url}/api/tags", timeout=timeout).json()
    except requests.RequestException:
        return None
    return [model["name"] for model in tags.get("models", [])]


def provider_name(llm_cls: type[Llm]) -> str:
    """The ``LLM_PROVIDERS`` key, e.g. the ``--provider`` value, for an LLM class."""
    return next(name for name, class_name in LLM_PROVIDERS.items() if class_name == llm_cls.__name__)


def local_cli_providers() -> dict[type[LlmCli], bool | None]:
    """Coding CLI providers installed on PATH, mapped to whether they report a signed-in user."""
    return {
        cls: cls.signed_in()
        for class_name in LLM_PROVIDERS.values()
        if issubclass(cls := globals()[class_name], LlmCli) and shutil.which(cls.param.executable.default)
    }


def quiet_retry_log():
    """
    Silence instructor's per-attempt error log.

    Lumen sends a single attempt and reports or recovers from the error
    itself, so that log only duplicates it.
    """
    logging.getLogger("instructor.v2.retry").setLevel(logging.CRITICAL)


_quiet_retries = contextvars.ContextVar("quiet_retries", default=False)
logging.getLogger("instructor.v2.retry").addFilter(lambda record: not _quiet_retries.get())


@contextmanager
def quiet_retries():
    """
    Silence instructor's per-attempt error log for the code run inside,
    including the tasks it starts, without changing the logger for the rest
    of the process.
    """
    token = _quiet_retries.set(True)
    try:
        yield
    finally:
        _quiet_retries.reset(token)


def signed_in_cli_hint() -> str:
    """Name the keyless coding CLIs the user is signed in to, as a clause to append."""
    clis = [cls.display_name for cls, signed_in in local_cli_providers().items() if signed_in]
    return f", or {' / '.join(clis)}, which you are signed in to" if clis else ""


def llm_class(provider: str) -> type[Llm]:
    """The LLM class for a provider name, e.g. the ``--provider`` value."""
    if provider not in LLM_PROVIDERS:
        raise ValueError(
            f"Could not find LLM Provider {provider!r}, valid providers include: {list(LLM_PROVIDERS)}."
        )
    return globals()[LLM_PROVIDERS[provider]]


def get_available_llm() -> type[Llm] | None:
    """
    Detect an available LLM provider: the first one whose API key environment
    variable is set.

    Providers that need no key, such as Ollama and the coding CLIs, are only
    used when requested explicitly.

    Returns
    -------
    type[Llm] | None
        The LLM class, or None if no provider is available.
    """
    for provider, class_name in LLM_PROVIDERS.items():
        env_var = PROVIDER_ENV_VARS.get(provider)
        if env_var and os.environ.get(env_var):
            return globals()[class_name]
    return None


class Llm(param.Parameterized):
    """
    Base class for LLM implementations with standardized client caching.

    Subclasses MUST implement _create_base_client().
    Subclasses MAY set _instructor_wrapper (default: "openai").
    Subclasses MAY override _create_instructor_client() or _get_completion_method().
    """

    create_kwargs = param.Dict(default={"max_retries": 1}, doc="""
        Additional keyword arguments to pass to the LLM provider
        when calling chat.completions.create. Defaults to no instructor retries
        since agents handle retries themselves.""")

    mode = param.Selector(default=Mode.JSON_SCHEMA, objects=BASE_MODES, doc="""
        The calling mode used by instructor to guide the LLM towards generating
        outputs matching the schema.""")

    interceptor = param.ClassSelector(default=None, class_=Interceptor, doc="""
        Intercepter instance to intercept LLM calls, e.g. for logging.""")

    model_kwargs = param.Dict(default={}, doc="""
        LLM model definitions indexed by type. Supported types include
        'default', 'reasoning' and 'sql'. Agents may pick which model to
        invoke for different reasons.

        An entry may declare an optional 'description' (shown to the routing
        model so it can reason about what each option is for) and an optional
        'routing' key to opt in to model routing for that type: the routing
        model is invoked first to pick which entry to actually use for each
        call, e.g.
        {"default": {"model": "gpt-5.4-mini"},
         "edit": {"model": "gpt-5.2",
                  "description": "Best for editing tables and visualizations",
                  "routing": {"model": "nemotron-switchyard"}}}""")

    usage_pricing = param.Dict(default={}, doc="""USD per million tokens by model:
        {"model-name": {"input": 1.0, "cached": 0.1, "cache_write": 1.25,
                        "output": 4.0}}.
        Unknown models retain token counts but have no estimated cost.""")

    spec_descriptions = param.Dict(default=SPEC_DESCRIPTIONS, doc="""
        Mapping of spec key to human-readable description, used as a
        fallback in the routing prompt when ``model_kwargs`` entries
        do not declare their own ``description``. Seeded with the spec
        keys every provider shares and enriched by the UI layer from
        agent class metadata.""")

    tools = param.List(default=[], doc="""
        Default tools that are always available to this LLM instance.
        These are combined with any tools passed directly to invoke()
        or stream() calls. Accepts the same types as the tools argument
        on those methods (dicts, FunctionTool, or MCPTool instances).""")

    logfire_tags = param.List(default=None, doc="""
        Whether to log LLM calls and responses to logfire.
        If a list of tags is provided, those tags will be used for logging.
        Suppresses streaming responses if enabled since
        logfire does not track token usage on stream.""")

    display_name = param.String(default="", constant=True, doc="Display name for UI")

    select_models = param.List(default=[], constant=True, doc="Available models for selection dropdowns")

    temperature = param.Number(default=0.7, bounds=(0, None), allow_None=True, constant=True, doc="""
        The temperature to use for sampling. Set to None to omit the
        temperature from requests entirely, e.g. for models that reject it.""")

    timeout = param.Number(default=120, bounds=(1, None), constant=True, doc="""
        The timeout in seconds for API calls.""")

    _ready = param.Boolean(default=False, doc="""
        Whether the LLM has been initialized and is ready to use.""")

    # Whether the LLM supports logging to logfire
    _supports_logfire = False

    # Whether the LLM supports streaming of any kind
    _supports_stream = True

    # Whether the LLM supports streaming of Pydantic model output
    _supports_model_stream = True

    # Whether the LLM supports vision (multimodal image content)
    _supports_vision = True

    # Used for `instructor.from_*` wrapping; subclasses may override
    _instructor_wrapper: str = "openai"

    __abstract = True

    def models(self) -> set[str]:
        """
        Return the set of available model identifiers from this provider.

        By default returns an empty set. Subclasses should override to
        query their provider's API for available models.

        Returns
        -------
        set[str]
            Set of available model identifiers.
        """
        return set()

    def __init__(self, **params):
        if "mode" in params:
            if isinstance(params["mode"], str):
                params["mode"] = Mode[params["mode"].upper()]
        super().__init__(**params)
        # Instance-level client caches
        self._base_client = None
        self._instructor_clients: dict[Mode, Any] = {}
        self.usage = UsageCollector()

        # Resolved model name from the last invoke()/stream() call.
        # Set after _resolve_routing() so callers can read which model
        # actually handled the request (issue #2043).
        self._resolved_model: str | None = None

        if self.logfire_tags is not None and not self._supports_logfire:
            raise ValueError(
                f"LLM {self.__class__.__name__} does not support logfire."
            )
        self._update_logfire_tags()
        if not self.model_kwargs.get("default"):
            raise ValueError(
                f"Please specify a 'default' model in the model_kwargs "
                f"parameter for {self.__class__.__name__}."
            )
        for spec_name, config in self.model_kwargs.items():
            routing = config.get("routing") if isinstance(config, dict) else None
            if routing is not None and not isinstance(routing, dict):
                raise ValueError(
                    f"Invalid 'routing' entry for model spec {spec_name!r} in "
                    f"model_kwargs: expected a dict, got {type(routing).__name__}."
                )

    @param.depends("logfire_tags", watch=True)
    def _update_logfire_tags(self):
        if self.logfire_tags is not None and self._supports_logfire:
            import logfire
            logfire.configure(send_to_logfire=True)
            self._logfire = logfire.Logfire(tags=self.logfire_tags)
        else:
            self._logfire = None

    def _get_model_kwargs(self, model_spec: str | dict) -> dict[str, Any]:
        """
        Can specify model kwargs as a dict or as a string that is a key in the model_kwargs
        or as a string that is a model type; else the actual name of the model.

        The ``routing`` and ``description`` keys are routing-only directives and are
        stripped here so they can never reach a provider's ``get_client`` and from
        there the SDK constructor. ``_get_model_kwargs`` is the single place every
        provider resolves its model config, so stripping here protects them all.
        """
        if isinstance(model_spec, dict):
            model_kwargs = dict(model_spec)
        else:
            model_kwargs = dict(self.model_kwargs.get(model_spec) or self.model_kwargs["default"])
        for key in ROUTING_KEYS:
            model_kwargs.pop(key, None)
        return model_kwargs

    def _get_create_kwargs(self, response_model: type[BaseModel] | None) -> dict[str, Any]:
        kwargs = dict(self.create_kwargs)
        if not response_model:
            # Only available if instructor patched
            kwargs.pop("max_retries", None)
        return kwargs

    @property
    def _client_kwargs(self) -> dict[str, Any]:
        if self.temperature is None:
            return {}
        return {"temperature": self.temperature}

    def _create_base_client(self, **kwargs) -> Any:
        """Create the underlying SDK client (e.g., AsyncOpenAI, AsyncAnthropic)."""
        raise NotImplementedError(f"{self.__class__.__name__} must implement _create_base_client()")

    def capture_usage(self):
        """Capture provider usage for this LLM in the current async context."""
        return capture_usage(self)

    def trace(self):
        """Capture model round trips and tool calls in the current async context."""
        return capture_trace(self)

    async def _traced_run_client(self, model_spec: str | dict, messages: list[Message], **kwargs):
        if not is_tracing(self):
            return await self.run_client(model_spec, messages, **kwargs)
        started = time.perf_counter()
        model = model_spec.get("model", "unknown") if isinstance(model_spec, dict) else self.model_kwargs.get(model_spec, {}).get("model", str(model_spec))
        with self.capture_usage() as usage:
            try:
                result: Any = await self.run_client(model_spec, messages, **kwargs)
            except Exception as exc:
                record_trace(self, ModelCall(model, messages, None, time.perf_counter() - started, repr(exc), usage.records))
                raise
        if not kwargs.get("stream") or not hasattr(result, "__aiter__"):
            record_trace(self, ModelCall(model, messages, result, time.perf_counter() - started, usage=usage.records))
            return result

        async def traced_stream():
            last = None
            error = None
            with self.capture_usage() as stream_usage:
                try:
                    async for chunk in result:
                        last = chunk
                        yield chunk
                except Exception as exc:
                    error = repr(exc)
                    raise
                finally:
                    records = usage.records if usage.records else stream_usage.records
                    record_trace(self, ModelCall(model, messages, last, time.perf_counter() - started, error, records))

        return traced_stream()

    def _create_instructor_client(self, base_client: Any, mode: Mode) -> Any:
        """Wrap the base client with instructor. Override for non-standard wrapping."""
        wrapper_fn = getattr(instructor, f"from_{self._instructor_wrapper}")
        return wrapper_fn(base_client, mode=mode)

    def _get_completion_method(self) -> Callable:
        """Get completion method from base client. Override for non-OpenAI APIs."""
        return self._base_client.chat.completions.create

    def _get_cached_client(
        self,
        response_model: type[BaseModel] | None = None,
        model: str | None = None,
        **kwargs
    ) -> partial:
        """Get cached client callable - base or instructor-wrapped depending on response_model."""
        mode = kwargs.pop("mode", self.mode)

        if self._base_client is None:
            self._base_client = self._create_base_client(**kwargs)

        if response_model:
            if mode not in self._instructor_clients:
                self._instructor_clients[mode] = self._create_instructor_client(self._base_client, mode)
            client = self._instructor_clients[mode]
            return partial(client.chat.completions.create, model=model, **self._get_create_kwargs(response_model))
        else:
            return partial(self._get_completion_method(), model=model, **self._get_create_kwargs(response_model))

    def _add_system_message(
        self,
        messages: list[Message],
        system: str,
        input_kwargs: dict[str, Any]
    ) -> tuple[list[Message], dict[str, Any]]:
        # Collect all system content: the rendered prompt + any system messages in the history
        system_parts = []
        if system:
            system_parts.append(system)
        non_system_messages = []
        for msg in messages:
            # Responses API items such as function_call_output have no role.
            if msg.get("role") == "system":
                content = msg.get("content", "")
                if content:
                    system_parts.append(content if isinstance(content, str) else str(content))
            else:
                non_system_messages.append(msg)
        merged_system = "\n\n".join(system_parts) if system_parts else ""
        return self._apply_system(non_system_messages, merged_system, input_kwargs)

    def _apply_system(
        self,
        messages: list[Message],
        system: str,
        input_kwargs: dict[str, Any]
    ) -> tuple[list[Message], dict[str, Any]]:
        """Place the consolidated system prompt. Override for providers that
        take system as a separate parameter (e.g. Anthropic, Bedrock)."""
        if system:
            messages = [Message(role="system", content=system)] + messages
        return messages, input_kwargs

    def _serialize_image_pane(self, image: bytes | pn.pane.image.ImageBase | Image) -> Image | None:
        if isinstance(image, Image):
            return image

        image = image.object if isinstance(image, pn.pane.image.ImageBase) else image
        if isinstance(image, (Path, str)) and Path(image).is_file():
            image_object = Image.from_path(image)
        elif isinstance(image, str):
            image_object = Image.from_url(image)
        elif isinstance(image, bytes):
            base64_str = base64.b64encode(image).decode('utf-8')
            image_object = Image.from_raw_base64(base64_str)
        else:
            image_object = None
        return image_object

    def _check_for_image(self, messages: list[Message]) -> tuple[list[Message], bool]:
        contains_image = False
        for i, message in enumerate(messages):
            content = message.get("content")
            if isinstance(content, (bytes, Image, pn.pane.image.ImageBase)):
                messages[i]["content"] = self._serialize_image_pane(content)
                contains_image = True

            elif isinstance(content, list):
                new_content = []
                for item in content:
                    if isinstance(item, (bytes, Image, pn.pane.image.ImageBase)):
                        new_content.append(self._serialize_image_pane(item))
                        contains_image = True
                    else:
                        new_content.append(item)
                messages[i]["content"] = new_content
        return messages, contains_image

    @staticmethod
    def _normalize_multimodal_messages(messages: list[Message]) -> list[Message]:
        """Convert instructor Image objects and bare strings in list content
        to OpenAI-native content-part dicts.

        When response_model is absent (e.g. during the tool-loop phase),
        the raw OpenAI client is used and it cannot handle instructor
        Image objects.  This method normalises them.
        """
        for message in messages:
            content = message.get("content")
            if isinstance(content, Image):
                message["content"] = [{
                    "type": "image_url",
                    "image_url": {"url": f"data:{content.media_type};base64,{content.source}"},
                }]
            elif isinstance(content, list):
                new_content = []
                for item in content:
                    if isinstance(item, Image):
                        new_content.append({
                            "type": "image_url",
                            "image_url": {"url": f"data:{item.media_type};base64,{item.source}"},
                        })
                    elif isinstance(item, str):
                        new_content.append({"type": "text", "text": item})
                    else:
                        new_content.append(item)
                message["content"] = new_content
        return messages

    @classmethod
    def warmup(cls, model_kwargs: dict | None):
        """
        Allows LLM provider to perform actions that ensure that
        the model(s) are ready to run, e.g. downloading the model
        files.
        """

    def _route_spec_model(self) -> type[BaseModel]:
        """The routing response model for the current ``model_kwargs`` keys."""
        return build_route_spec_model(tuple(self.model_kwargs))

    def _spec_description(self, model_spec: str) -> str | None:
        """How *model_spec* describes itself to the routing model, if at all.

        An explicit ``description`` on the ``model_kwargs`` entry wins over
        ``spec_descriptions``, so per-provider config beats the generic
        agent metadata the UI layer supplies.
        """
        config = self.model_kwargs.get(model_spec)
        if isinstance(config, dict) and "description" in config:
            return config["description"]
        return self.spec_descriptions.get(model_spec)

    def _routing_system_prompt(self, model_spec: str) -> str:
        """Build the dedicated system prompt for the routing call.

        The router is told which task was requested and is given each
        ``model_kwargs`` entry's description, so it chooses between documented
        options for a named task rather than guessing from bare key names.

        See ``_spec_description`` for how each option describes itself.
        """
        options = "\n".join(
            f"- {key}: {self._spec_description(key) or 'No description provided.'}"
            for key, config in self.model_kwargs.items()
            if isinstance(config, dict)
        )
        described = self._spec_description(model_spec)
        task = f"{model_spec!r} ({described})" if described else repr(model_spec)
        return (
            "You are a routing model. Choose the configured model type best "
            f"suited to handle the request below, which was made for the {task} "
            "task. Weigh how much capability the request actually needs, so "
            "simple requests go to cheaper models.\n"
            "Available model types:\n"
            f"{options}\n"
            "Reply with exactly one of the option names above."
        )

    def _strip_for_routing(self, messages: list[Message]) -> list[Message]:
        """Prepare messages for the routing call: last user message only, images removed.

        Routing models are chosen for being small and cheap and are typically
        text-only, so every image shape ``_check_for_image`` can produce has to
        be dropped here, not just the OpenAI-native content-part dicts.
        """
        user_msgs = [m for m in messages if m.get("role") == "user"]
        return strip_images(user_msgs[-1:])

    def _routing_config(self, model_spec: str) -> dict | None:
        """The ``routing`` config governing *model_spec*, or None if it is not routed.

        Resolution mirrors ``_get_model_kwargs``: a spec that names no entry
        falls back to ``'default'``. Actors derive their spec from their class
        name (``sql``, ``chat``, ``vega_lite``, ...) and providers enumerate
        only a handful of entries, so without the fallback routing would never
        fire for the calls Lumen actually makes.
        """
        return (self.model_kwargs.get(model_spec) or self.model_kwargs["default"]).get("routing")

    async def _resolve_routing(
        self,
        model_spec: str | dict,
        messages: list[Message],
    ) -> str | dict:
        """
        Pick which ``model_kwargs`` entry to use via a routing model when the
        entry named by ``model_spec`` declares a ``routing`` config.

        Only string ``model_spec`` values are routed, and only when the entry
        they resolve to declares ``routing`` (see ``_routing_config``). Dict
        specs bypass the ``model_kwargs`` lookup entirely, so they are never
        routed.

        The routing call itself uses a dict spec and ``tools=[]``, so it can
        never trigger routing for itself nor run the real tool loop. Both
        the success and fallback paths return a dict config: dict specs
        bypass ``_resolve_routing`` downstream, so a resolved spec threads
        through the tool loop and ``stream()`` recursion without being
        re-resolved (and without paying another routing call per round).
        """
        if isinstance(model_spec, dict):
            return model_spec

        routing_spec = self._routing_config(model_spec)
        if not routing_spec:
            return model_spec

        routing_spec = dict(routing_spec)
        routing_prompt = self._routing_system_prompt(model_spec)
        routing_messages = self._strip_for_routing(messages)
        try:
            route = await self.invoke(
                messages=routing_messages,
                system=routing_prompt,
                model_spec=routing_spec,
                response_model=self._route_spec_model(),
                tools=[],
            )
        except Exception:
            log_debug(
                [
                    f"Routing for {model_spec!r} failed; falling back to {model_spec!r}",
                    traceback.format_exc(),
                ],
                prefix="[LLM routing]",
                show_sep="above",
            )
            return self._get_model_kwargs(model_spec)
        log_debug(f"Routing {model_spec!r} -> {route.model_spec!r}", prefix="[LLM routing]")
        return self._get_model_kwargs(route.model_spec)

    async def invoke(
        self,
        messages: list[Message],
        system: str = "",
        response_model: type[BaseModel] | None = None,
        allow_partial: bool = False,
        model_spec: str | dict = "default",
        tools: list[dict[str, Any] | FunctionTool | MCPTool] | None = None,
        submit_tool: SubmitTool | None = None,
        **input_kwargs,
    ) -> BaseModel | str:
        """
        Invokes the LLM and returns its response.

        Arguments
        ---------
        messages: list[Message]
            A list of messages to feed to the LLM.
        system: str
            A system message to provide to the LLM.
        response_model: BaseModel | None
            A Pydantic model that the LLM should materialize.
        allow_partial: bool
            Whether to allow the LLM to only partially fill
            the provided response_model.
        tools: list[dict[str, Any] | FunctionTool | MCPTool] | None
            Tool definitions, FunctionTool, or MCPTool instances to pass through.
            When ``response_model`` is also given, the client runs tool calls in a loop
            until none are requested, then requests the structured response (tools may be unused).
            Tool errors, unknown tools and invalid arguments are returned to the model as
            tool results; ``max_tool_rounds`` (default 16) caps the rounds.
        submit_tool: SubmitTool | None
            Offer ``response_model`` as a tool so the model can answer inside the tool
            loop. Requires ``response_model``.
        model: Literal['default' | 'reasoning' | 'sql']
            The model as listed in the model_kwargs parameter
            to invoke to answer the query.

        Returns
        -------
        The completed response_model.
        """
        # Only runs of blank lines left by empty template blocks are squeezed;
        # single blank lines separate sections the model should see as such.
        system = re.sub(r"\n{3,}", "\n\n", system.strip())
        messages, input_kwargs = self._add_system_message(messages, system, input_kwargs)
        messages, contains_image = self._check_for_image(messages)
        model_spec = await self._resolve_routing(model_spec, messages)

        # Capture the resolved model name so callers can read it via
        # ``llm._resolved_model`` after invoke() completes (issue #2043).
        if isinstance(model_spec, dict):
            self._resolved_model = model_spec.get("model", "unknown")
        else:
            config = self.model_kwargs.get(model_spec) or self.model_kwargs.get("default", {})
            self._resolved_model = config.get("model", str(model_spec))

        max_tool_rounds = int(input_kwargs.pop("max_tool_rounds", DEFAULT_MAX_TOOL_ROUNDS))

        kwargs = dict(self._client_kwargs)
        kwargs.update(input_kwargs)
        combined_tools = self._combine_tools(tools)
        tool_specs, tool_instances, tool_contexts = self._normalize_tools(combined_tools)
        submit = None
        if submit_tool is not None and response_model is not None and not contains_image:
            submit = SubmitTool(submit_tool.name, submit_tool.description, submit_tool.validate, response_model)
            tool_specs = [*(tool_specs or []), self._submit_tool_spec(submit)]
        if tool_specs is not None:
            kwargs["tools"] = tool_specs

        if contains_image:
            # Currently instructor does not support streaming with multimodal
            # https://github.com/567-labs/instructor/issues/1872
            kwargs["stream"] = False

        structured_model: type[BaseModel] | None = None
        if response_model is not None:
            if allow_partial and issubclass(response_model, BaseModel):
                structured_model = Partial[response_model]  # type: ignore[assignment]
            else:
                structured_model = response_model  # type: ignore[assignment]
        elif contains_image:
            structured_model = ImageResponse

        output = await self._run_tool_loop(
            messages,
            structured_model,
            tool_instances,
            tool_contexts,
            model_spec=model_spec,
            max_tool_rounds=max_tool_rounds,
            submit=submit,
            **kwargs
        )
        if output is None or output == "":
            raise ValueError("LLM failed to return valid output.")
        return output

    async def _run_tool_loop(
        self,
        messages: list[Message],
        structured_model: type[BaseModel] | None,
        tool_instances: dict,
        tool_contexts: dict,
        model_spec: str | dict = "default",
        max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS,
        submit: SubmitTool | None = None,
        **kwargs
    ) -> BaseModel | str:
        # ``max_retries`` is consumed by the instructor wrapper; on bare-client
        # paths it leaks to the SDK and raises ``TypeError``. Pop once and
        # re-attach only to the instructor (response_model) round-trip.
        max_retries = kwargs.pop("max_retries", None)
        requested_stream = bool(kwargs.get("stream", False))
        if requested_stream and structured_model is None:
            # In stream mode we can't know upfront whether a tool will be called.
            # Return the provider stream and let stream() inspect chunks for tool calls.
            kwargs.pop("response_model", None)
            messages = self._normalize_multimodal_messages(messages)
            return await self._traced_run_client(model_spec, messages, **kwargs)

        uses_tools = bool(tool_instances) or submit is not None
        stream = False
        if structured_model is not None and not uses_tools:
            kwargs["response_model"] = structured_model
            if max_retries is not None:
                kwargs["max_retries"] = max_retries
        else:
            if uses_tools:
                stream = kwargs.pop("stream", False)
            kwargs.pop("response_model", None)
            # Without response_model the raw client is used, which
            # cannot handle instructor Image objects in list content.
            messages = self._normalize_multimodal_messages(messages)

        output = await self._traced_run_client(model_spec, messages, **kwargs)
        if not uses_tools:
            return output

        state = ToolLoopState(max_rounds=max_tool_rounds, submit=submit)
        messages_curr = list(messages)
        while True:
            tool_calls = self._extract_tool_calls(output)
            if not tool_calls:
                break
            tool_messages, stop = await self._run_tool_round(
                tool_instances, tool_calls, tool_contexts, messages_curr, state
            )
            if state.answer is not None:
                return state.answer
            tool_calls_message = self._tool_calls_message(tool_calls, self._extract_reasoning(output))
            messages_curr = messages_curr + [tool_calls_message] + tool_messages
            if stop:
                break
            output = await self._traced_run_client(model_spec, messages_curr, **kwargs)

        if structured_model:
            if submit is not None:
                messages_curr = messages_curr + self._submit_nudge(output, submit)
            # The fallback only asks for the structured answer. Sending the
            # loop's tools with it fails on providers that refuse tools next
            # to response_format in JSON modes, such as Groq (#2449).
            final_kwargs = {k: v for k, v in kwargs.items() if k not in ("tools", "tool_choice")}
            final_kwargs["response_model"] = structured_model
            if max_retries is not None:
                final_kwargs["max_retries"] = max_retries
            output = await self._traced_run_client(model_spec, messages_curr, stream=stream, **final_kwargs)
            output = await self._check_fallback_answer(state, output)
        return output

    async def _check_fallback_answer(self, state: ToolLoopState, output: Any) -> Any:
        """
        Hold an answer from the structured fallback call to the submit tool's checks.

        Without this, an answer the submit tool would reject, or one the model
        never got to correct after the budget ran out, is returned as if accepted.
        """
        if state.submit is None or not isinstance(output, state.submit.model):
            return output
        if (rejection := await self._accept_submission(state, output)) is not None:
            raise ValueError(rejection)
        return state.answer

    def _submit_nudge(self, output: Any, submit: SubmitTool) -> list[Message]:
        """
        Messages that carry a text-only reply into the structured fallback call.

        Without them the model's final reasoning, often the query itself, is
        discarded and the structured call has to reconstruct it.
        """
        nudge: list[Message] = []
        try:
            text = self._get_content(output) if output is not None else None
        except Exception:
            text = None
        if isinstance(text, str) and text.strip():
            nudge.append(Message(role="assistant", content=text))
        nudge.append(Message(
            role="user",
            content=f"Return your final answer now in the `{submit.name}` format.",
        ))
        return nudge

    @classmethod
    def _submit_tool_spec(cls, submit: SubmitTool) -> dict[str, Any]:
        schema = inline_schema_refs(submit.model.model_json_schema())
        schema.pop("title", None)
        return {
            "type": "function",
            "function": {
                "name": submit.name,
                "description": submit.description,
                "parameters": schema,
            },
        }

    async def _run_tool_round(
        self,
        tool_instances: dict[str, FunctionTool | MCPTool],
        tool_calls: list[Any],
        tool_contexts: dict[str, Any],
        messages: list[Message],
        state: ToolLoopState,
    ) -> tuple[list[Message], bool]:
        """
        Answer one round of tool calls and report whether the loop must stop.

        Every call id is answered even when the loop stops, since the provider
        rejects a follow-up request that leaves a call pending. Past the budget,
        calls other than a submission are answered as not run and the model
        gets one more turn; the round after that stops the loop.
        """
        exhausted = state.exhausted
        tool_messages = await self._run_tool_calls(
            tool_instances, tool_calls, tool_contexts, messages, state=state
        )
        if state.answer is not None or not tool_messages:
            return tool_messages, True
        if exhausted:
            stop, state.closed = state.closed, True
            return tool_messages, stop
        state.rounds += 1
        last = dict(tool_messages[-1])
        last["content"] = f"{last.get('content', '')}{state.budget_note()}"
        tool_messages[-1] = last  # type: ignore[assignment]
        return tool_messages, False

    @classmethod
    def _get_delta(cls, chunk) -> str:
        if chunk.choices:
            return chunk.choices[0].delta.content or ""
        return ""

    @classmethod
    def _get_content(cls, response) -> str | BaseModel:
        """Extract content from a non-streaming response. Override for non-OpenAI APIs."""
        if hasattr(response, "choices"):
            return response.choices[0].message.content
        elif isinstance(response, (BaseModel, str)):
            return response
        return str(response)

    def _combine_tools(
        self,
        tools: list[dict[str, Any] | FunctionTool | MCPTool] | None,
    ) -> list[dict[str, Any] | FunctionTool | MCPTool] | None:
        """Combine instance-level ``self.tools`` with per-call *tools*.

        ``tools=None`` means "use instance tools"; an explicit empty list opts
        out of instance tools entirely (used by the routing call so the routing
        model never runs the real tool loop).
        """
        if tools is None:
            return list(self.tools) if self.tools else None
        if not tools:
            return []
        if self.tools:
            return list(self.tools) + list(tools)
        return list(tools)

    @classmethod
    def _normalize_tools(
        cls,
        tools: list[dict[str, Any] | FunctionTool | MCPTool] | None,
    ) -> tuple[list[dict[str, Any]] | None, dict[str, FunctionTool | MCPTool], dict[str, Any]]:
        tool_instances: dict[str, FunctionTool | MCPTool] = {}
        tool_contexts: dict[str, Any] = {}
        if not tools:
            return None, tool_instances, tool_contexts
        tool_specs: list[dict[str, Any]] = []
        for tool in tools:
            if isinstance(tool, dict) and "tool" in tool:
                tool_context = tool.get("context")
                tool = tool.get("tool")
            else:
                tool_context = None
            if callable(tool) and hasattr(tool, "__lumen_tool_annotations__"):
                # Deferred: .tools -> .tools.base -> .actor -> .llm is a cycle.
                from .tools import FunctionTool
                tool = FunctionTool(tool)
            if hasattr(tool, "_model"):
                tool_instances[tool.name] = tool  # type: ignore[assignment]
                if tool_context is not None:
                    tool_contexts[tool.name] = tool_context  # pyright: ignore[reportFunctionMemberAccess]
                tool_specs.append(cls._tool_spec_from_tool(tool))  # type: ignore[arg-type]
            else:
                tool_specs.append(tool)  # type: ignore[arg-type]
        return tool_specs, tool_instances, tool_contexts

    @classmethod
    def _tool_spec_from_tool(cls, tool: FunctionTool | MCPTool) -> dict[str, Any]:
        schema = tool._model.model_json_schema()
        description = tool.purpose or schema.get("description") or ""
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": description,
                "parameters": schema,
            },
        }

    @classmethod
    def _extract_tool_calls(cls, response: Any) -> list[Any]:
        if hasattr(response, "choices") and response.choices:
            message = getattr(response.choices[0], "message", None)
            tool_calls = getattr(message, "tool_calls", None) if message else None
            if tool_calls:
                return list(tool_calls)
        if isinstance(response, dict) and response.get("tool_calls"):
            return list(response["tool_calls"])
        return []

    @classmethod
    def _extract_stream_tool_calls(cls, chunk: Any) -> list[dict[str, Any]]:
        if hasattr(chunk, "choices") and chunk.choices:
            delta = getattr(chunk.choices[0], "delta", None)
            tool_calls = getattr(delta, "tool_calls", None) if delta else None
            if tool_calls:
                return list(tool_calls)
        if isinstance(chunk, dict):
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta", {})
                tool_calls = delta.get("tool_calls") if isinstance(delta, dict) else None
                if tool_calls:
                    return list(tool_calls)
        return []

    @classmethod
    def _accumulate_tool_calls(
        cls,
        accum: dict[int, dict[str, Any]],
        order: list[int],
        tool_calls: list[dict[str, Any]],
    ):
        for call in tool_calls:
            if isinstance(call, dict):
                index = call.get("index")
                call_id = call.get("id")
                function = call.get("function") or {}
                name = function.get("name") or call.get("name")
                arguments = function.get("arguments") or call.get("arguments") or ""
            else:
                index = getattr(call, "index", None)
                call_id = getattr(call, "id", None)
                function = getattr(call, "function", None)
                name = getattr(function, "name", None) if function else None
                arguments = getattr(function, "arguments", None) if function else ""
            if index is None:
                index = max(order, default=-1) + 1
            if index not in accum:
                accum[index] = {"id": call_id, "name": name, "arguments": ""}
                order.append(index)
            if call_id:
                accum[index]["id"] = call_id
            if name:
                accum[index]["name"] = name
            if arguments:
                accum[index]["arguments"] += arguments

    @classmethod
    def _tool_calls_from_accum(cls, accum: dict[int, dict[str, Any]], order: list[int]) -> list[dict[str, Any]]:
        tool_calls = []
        for index in order:
            entry = accum[index]
            tool_calls.append({
                "id": entry.get("id"),
                "type": "function",
                "function": {
                    "name": entry.get("name"),
                    "arguments": entry.get("arguments", ""),
                },
            })
        return tool_calls

    @classmethod
    def _normalize_tool_call_for_message(cls, call: Any) -> dict[str, Any]:
        if isinstance(call, dict):
            call_dict = dict(call)
            function = call_dict.get("function")
            if function is None:
                function = {
                    "name": call_dict.get("name"),
                    "arguments": call_dict.get("arguments", ""),
                }
            elif not isinstance(function, dict):
                function = {
                    "name": getattr(function, "name", None),
                    "arguments": getattr(function, "arguments", ""),
                }
            else:
                function = dict(function)
            call_dict["function"] = function
            call_dict["type"] = call_dict.get("type") or "function"
            return call_dict

        function = getattr(call, "function", None)
        return {
            "id": getattr(call, "id", None),
            "type": getattr(call, "type", None) or "function",
            "function": {
                "name": getattr(function, "name", None) if function else getattr(call, "name", None),
                "arguments": (
                    getattr(function, "arguments", "")
                    if function
                    else getattr(call, "arguments", "")
                ),
            },
        }

    @classmethod
    def _tool_calls_message(cls, tool_calls: list[dict[str, Any]], reasoning: dict[str, Any] | None = None) -> Message:
        return Message(
            role="assistant",
            content="",
            tool_calls=[cls._normalize_tool_call_for_message(call) for call in tool_calls],
            **(reasoning or {}),
        )

    @classmethod
    def _extract_reasoning(cls, response: Any) -> dict[str, Any]:
        if not getattr(response, "choices", None):
            return {}
        message = getattr(response.choices[0], "message", None)
        return {key: value for key in REASONING_FIELDS if (value := getattr(message, key, None))}

    @classmethod
    def _accumulate_reasoning(cls, reasoning: dict[str, str], chunk: Any) -> None:
        """Join streamed reasoning text; structured reasoning_details deltas are not merged."""
        if not getattr(chunk, "choices", None):
            return
        delta = getattr(chunk.choices[0], "delta", None)
        for key in REASONING_FIELDS:
            if isinstance(piece := getattr(delta, key, None), str):
                reasoning[key] = reasoning.get(key, "") + piece

    @classmethod
    def _format_tool_result(cls, result: Any) -> str:
        if isinstance(result, str):
            return result
        try:
            return json.dumps(result)
        except TypeError:
            return str(result)

    @classmethod
    def _parse_tool_call(cls, call: Any) -> tuple[str | None, dict[str, Any], str | None]:
        name, args, call_id, _ = cls._parse_tool_call_strict(call)
        return name, args, call_id

    @classmethod
    def _parse_tool_call_strict(cls, call: Any) -> tuple[str | None, dict[str, Any], str | None, str | None]:
        """Parse a tool call, also returning a description of malformed arguments."""
        if isinstance(call, dict):
            function = call.get("function") or {}
            name = function.get("name") or call.get("name")
            args = function.get("arguments") or call.get("arguments") or {}
            call_id = call.get("id")
        else:
            function = getattr(call, "function", None)
            name = getattr(function, "name", None) if function else None
            args = getattr(function, "arguments", None) if function else {}
            call_id = getattr(call, "id", None)
        error = None
        # Some models double-encode the arguments as a JSON string.
        for _ in range(2):
            if not isinstance(args, str):
                break
            if not args.strip():
                args = {}
                break
            try:
                args = json.loads(args)
            except json.JSONDecodeError as e:
                error = f"Arguments are not valid JSON ({e.msg} at position {e.pos}): {truncate_string(args, 300)}"
                args = {}
        if not isinstance(args, dict):
            error = f"Arguments must be a JSON object, got {type(args).__name__}."
            args = {}
        return name, args or {}, call_id, error

    @staticmethod
    def _describe_tool_parameters(tool: FunctionTool | MCPTool) -> str:
        schema = tool._model.model_json_schema()
        required = set(schema.get("required", []))
        params = [
            f"{name} ({'required' if name in required else 'optional'})"
            for name in schema.get("properties", {})
        ]
        return ", ".join(params) or "none"

    @classmethod
    def _validate_tool_arguments(cls, tool: FunctionTool | MCPTool, arguments: dict[str, Any]) -> str | None:
        """Check model-supplied arguments against the tool's pydantic model before running it."""
        model = getattr(tool, "_model", None)
        if model is None:
            return None
        unexpected = [key for key in arguments if key not in model.model_fields]
        if unexpected:
            return (
                f"Unexpected argument(s) {', '.join(map(repr, unexpected))} for {tool.name!r}. "
                f"Parameters: {cls._describe_tool_parameters(tool)}."
            )
        try:
            model.model_validate(arguments)
        except ValidationError as e:
            # Context-injected requirements are not the model's to supply.
            details = format_validation_error(e, skip=tool.requires)
            if details:
                return (
                    f"Invalid arguments for {tool.name!r}: {details}. "
                    f"Parameters: {cls._describe_tool_parameters(tool)}."
                )
        return None

    async def _check_submission(self, state: ToolLoopState, arguments: dict[str, Any]) -> str | None:
        """Accept a submission into ``state.answer`` or return why it was rejected."""
        name = state.submit.name
        try:
            answer = state.submit.model.model_validate(arguments)
        except ValidationError as e:
            return f"Invalid {name} arguments: {format_validation_error(e)}. Fix them and call {name} again."
        return await self._accept_submission(state, answer)

    async def _accept_submission(self, state: ToolLoopState, answer: BaseModel) -> str | None:
        submit = state.submit
        if submit.validate is not None:
            try:
                result = submit.validate(answer)
                if inspect.isawaitable(result):
                    await result
            except UNRECOVERABLE_ERRORS:
                raise
            except Exception as e:
                name = submit.name
                return f"{name} rejected: {format_tool_error(e)}\nFix the problem and call {name} again."
        state.answer = answer
        return None

    async def _execute_tool(self, tool: FunctionTool | MCPTool, arguments: dict[str, Any]) -> Any:
        # Deferred: .tools -> .tools.base -> .actor -> .llm is a cycle.
        from .tools import FunctionTool, MCPTool
        if isinstance(tool, MCPTool):
            return await tool.execute(**arguments)
        if isinstance(tool, FunctionTool):
            if inspect.iscoroutinefunction(tool.function):
                return await tool.function(**arguments)
            return await asyncio.to_thread(cast(Callable, tool.function), **arguments)
        raise TypeError(f"Unsupported tool type for {tool.name!r}: {type(tool)!r}")

    async def _run_tool_calls(
        self,
        tool_instances: dict[str, FunctionTool | MCPTool],
        tool_calls: list[Any],
        tool_contexts: dict[str, Any],
        messages: list[Message],
        state: ToolLoopState | None = None,
    ) -> list[Message]:
        """
        Run one round of tool calls and answer every call id.

        Unanswered call ids make most providers reject the next request, and a
        raised exception throws away the whole attempt, so malformed calls,
        unknown tools, invalid arguments and tool exceptions all come back to
        the model as tool results it can act on. Identical calls to read-only
        tools are answered from ``state.results`` instead of being re-executed.

        A submission is checked after the round's other calls have run, so
        side effects the model requested alongside it are not dropped.
        """
        state = state if state is not None else ToolLoopState()
        parsed = [self._parse_tool_call_strict(call) for call in tool_calls]
        exhausted = state.exhausted

        contents: list[str | None] = [None] * len(parsed)
        submission: int | None = None
        if state.submit is not None:
            for i, (name, _, _, error) in enumerate(parsed):
                if name != state.submit.name:
                    continue
                if error:
                    contents[i] = f"{error} Fix the arguments and call {name} again."
                elif submission is not None:
                    contents[i] = "Only the first submission in a round is checked."
                else:
                    submission = i

        async def run(name: str, arguments: dict[str, Any], call_id: str | None) -> tuple[str, bool]:
            tool = tool_instances[name]
            context = tool_contexts.get(name, {})
            for requirement in tool.requires:
                if requirement not in arguments and requirement in context:
                    arguments[requirement] = context[requirement]
            if (invalid := self._validate_tool_arguments(tool, arguments)) is not None:
                return invalid, False
            args_repr = truncate_string(json.dumps(arguments, default=str, ensure_ascii=False), max_length=4000)
            log_debug(
                f"LLM tool call start tool={name!r} call_id={call_id!r} arguments={args_repr}",
                prefix="[LLM tools]",
            )
            try:
                formatted = self._format_tool_result(await self._execute_tool(tool, arguments))
            except UNRECOVERABLE_ERRORS:
                raise
            except Exception as e:
                log_debug(
                    [f"LLM tool call failed tool={name!r} call_id={call_id!r}", traceback.format_exc()],
                    prefix="[LLM tools]",
                    show_sep="above",
                )
                return f"Tool {name!r} failed: {format_tool_error(e)}", False
            log_debug(
                f"LLM tool call result tool={name!r} call_id={call_id!r}\n"
                f"{truncate_string(formatted, max_length=16000)}",
                prefix="[LLM tools]",
                show_length=True,
            )
            return formatted, True

        valid_tools = [*tool_instances, *([state.submit.name] if state.submit else [])]
        keys: list[str | None] = [None] * len(parsed)
        first: dict[str, int] = {}
        pending: dict[int, asyncio.Future] = {}
        for i, (name, arguments, call_id, error) in enumerate(parsed):
            if contents[i] is not None or i == submission:
                continue
            if not name:
                contents[i] = f"Tool call is missing a tool name. Valid tools: {', '.join(sorted(valid_tools))}."
            elif name not in tool_instances:
                contents[i] = format_unknown_name("tool", name, valid_tools)
            elif error:
                contents[i] = f"{error} Parameters: {self._describe_tool_parameters(tool_instances[name])}."
            elif exhausted:
                contents[i] = state.not_run_note()
            else:
                # A repeated call to a tool with side effects must run again,
                # e.g. re-applying a filter another call has since replaced.
                if getattr(tool_instances[name], "read_only", False):
                    key = json.dumps([name, arguments], sort_keys=True, default=str)
                    keys[i] = key
                    if key in state.results or key in first:
                        continue
                    first[key] = i
                pending[i] = asyncio.ensure_future(run(name, dict(arguments), call_id))

        outcomes = dict(zip(pending, await asyncio.gather(*pending.values()), strict=True)) if pending else {}
        for i, (content, ok) in outcomes.items():
            contents[i] = content
            # Failures are not cached, so a transient error can be retried.
            if ok and keys[i] is not None:
                state.results[keys[i]] = content
        for i, key in enumerate(keys):
            if key is None or i in outcomes:
                continue
            earlier = state.results.get(key)
            if earlier is None:
                earlier = contents[first[key]]
            contents[i] = DUPLICATE_TOOL_CALL_NOTE + cast(str, earlier)

        if submission is not None:
            rejection = await self._check_submission(state, parsed[submission][1])
            contents[submission] = "accepted" if rejection is None else rejection

        tool_messages: list[Message] = []
        for (name, arguments, call_id, _), content in zip(parsed, contents, strict=True):
            record_trace(self, ToolCall(str(name), dict(arguments), content))
            tool_messages.append(Message(
                role="tool",
                content=content,
                name=name or "unknown",
                tool_call_id=call_id,
            ))
        return tool_messages

    async def initialize(self, log_level: str):
        try:
            self._ready = False
            await self.invoke(
                messages=[{'role': 'user', 'content': 'Ready? Just "Y" or "N"'}],
                model_spec="ui",
            )
            self._ready = True
        except Exception as e:
            self._ready = False
            raise e

    async def stream(
        self,
        messages: list[Message],
        system: str = "",
        response_model: type[BaseModel] | None = None,
        field: str | None = None,
        model_spec: str | dict = "default",
        tools: list[dict[str, Any] | FunctionTool | MCPTool] | None = None,
        **kwargs,
    ):
        """
        Invokes the LLM and streams its response.

        Arguments
        ---------
        messages: list[Message]
            A list of messages to feed to the LLM.
        system: str
            A system message to provide to the LLM.
        response_model: type[BaseModel] | None
            A Pydantic model that the LLM should materialize.
        field: str
            The field in the response_model to stream.
        tools: list[dict[str, Any] | FunctionTool | MCPTool] | None
            Tool definitions, FunctionTool, or MCPTool instances to pass through.
        model: Literal['default' | 'reasoning' | 'sql']
            The model as listed in the model_kwargs parameter
            to invoke to answer the query.

        Yields
        ------
        The string or response_model field.
        """
        # Tool rounds recurse through stream(), so the budget and the call
        # cache travel with the recursion instead of resetting each round.
        tool_state = kwargs.pop("_tool_state", None) or ToolLoopState(
            max_rounds=int(kwargs.get("max_tool_rounds", DEFAULT_MAX_TOOL_ROUNDS))
        )
        combined_tools = self._combine_tools(tools)
        _, tool_instances, tool_contexts = self._normalize_tools(combined_tools)
        messages, contains_image = self._check_for_image(messages)
        model_spec = await self._resolve_routing(model_spec, messages)
        if self.logfire_tags is not None or contains_image:
            output = await self.invoke(
                messages,
                system=system,
                response_model=response_model,
                model_spec=model_spec,
                tools=combined_tools,
                **kwargs,
            )
            if response_model is not None:
                # Return Pydantic model as-is, or extract field if specified
                if field is not None and hasattr(output, field):
                    output = getattr(output, field)
            elif isinstance(output, str):
                pass  # Already a string
            else:
                # No response_model and not a string - extract content from raw response
                output = self._get_content(output)
            yield output
            return

        if ((response_model and not self._supports_model_stream) or
            not self._supports_stream):
            output = await self.invoke(
                messages,
                system=system,
                response_model=response_model,
                model_spec=model_spec,
                tools=combined_tools,
                **kwargs,
            )
            yield self._get_content(output)
            return

        string = ""
        chunks: Any = await self.invoke(
            messages,
            system=system,
            response_model=response_model,
            stream=True,
            allow_partial=True,
            model_spec=model_spec,
            tools=combined_tools,
            **kwargs,
        )
        if isinstance(chunks, BaseModel):
            yield getattr(chunks, field) if field is not None else chunks
            return

        tool_call_accum: dict[int, dict[str, Any]] = {}
        tool_call_order: list[int] = []
        reasoning: dict[str, str] = {}
        response_id: str | None = None
        try:
            async for chunk in chunks:
                chunk_response = getattr(chunk, "response", None)
                chunk_response_id = getattr(chunk_response, "id", None)
                if chunk_response_id:
                    response_id = chunk_response_id
                if response_model is None:
                    string += self._get_delta(chunk)
                    yield string
                    self._accumulate_reasoning(reasoning, chunk)
                    tool_calls = self._extract_stream_tool_calls(chunk)
                    if tool_calls:
                        self._accumulate_tool_calls(tool_call_accum, tool_call_order, tool_calls)
                else:
                    yield getattr(chunk, field) if field is not None else chunk
        except TypeError:
            # Handle synchronous iterators
            for chunk in chunks:
                chunk_response = getattr(chunk, "response", None)
                chunk_response_id = getattr(chunk_response, "id", None)
                if chunk_response_id:
                    response_id = chunk_response_id
                if response_model is None:
                    string += self._get_delta(chunk)
                    yield string
                    self._accumulate_reasoning(reasoning, chunk)
                    tool_calls = self._extract_stream_tool_calls(chunk)
                    if tool_calls:
                        self._accumulate_tool_calls(tool_call_accum, tool_call_order, tool_calls)
                else:
                    yield getattr(chunk, field) if field is not None else chunk

        if response_model is None and tool_instances and tool_call_accum:
            tool_calls = self._tool_calls_from_accum(tool_call_accum, tool_call_order)
            tool_messages, stop = await self._run_tool_round(
                tool_instances, tool_calls, tool_contexts, messages, tool_state
            )
            if stop:
                log_debug(
                    f"Tool budget of {tool_state.max_rounds} rounds exhausted; ending the stream.",
                    prefix="[LLM tools]",
                )
            else:
                kwargs["_tool_state"] = tool_state
                if (
                    getattr(self, "api", None) == "responses"
                    and hasattr(self, "_tool_messages_to_response_inputs")
                ):
                    next_messages = self._tool_messages_to_response_inputs(tool_messages)
                    next_kwargs = dict(kwargs)
                    if getattr(self, "stateless_responses", False):
                        next_messages = messages + self._tool_calls_to_response_inputs(tool_calls) + next_messages
                    elif response_id:
                        next_kwargs["previous_response_id"] = response_id
                    async for chunk in self.stream(
                        next_messages,  # type: ignore[arg-type]
                        system=system,
                        response_model=response_model,
                        field=field,
                        model_spec=model_spec,
                        tools=tools,
                        **next_kwargs,
                    ):
                        yield chunk
                else:
                    tool_calls_message = self._tool_calls_message(tool_calls, reasoning)
                    async for chunk in self.stream(
                        messages + [tool_calls_message] + tool_messages,
                        system=system,
                        response_model=response_model,
                        field=field,
                        model_spec=model_spec,
                        tools=tools,
                        **kwargs,
                    ):
                        yield chunk

    def _log_messages(self, messages: list[Message]):
        log_debug(f"Input messages: \033[95m{len(messages)} messages\033[0m including system")
        previous_role = None
        for i, message in enumerate(messages):
            if "role" in message:
                role = message["role"]
            else:
                role = message["type"]
            if role == "system":
                content = message.get("content", "")
                log_debug(f"System prompt:\n\033[90m{content}\033[0m", show_length=True)
                continue
            content = message.get("content") if isinstance(message, dict) else None
            if not content and "tool_calls" in message:
                content = truncate_string(json.dumps(message["tool_calls"], indent=2), max_length=10000)
            role_char = role[0]
            log_debug(f"Message \033[95m{i} ({role_char})\033[0m: {format_msg_content(content)}")
            if previous_role == role and not role.startswith("tool"):
                log_debug(
                    "\033[91mWARNING: Two consecutive messages from the same role; "
                    "some providers disallow this.\033[0m"
                )
            previous_role = role

    async def run_client(self, model_spec: str | dict, messages: list[Message], **kwargs):
        self._log_messages(messages)
        response_model = kwargs.get("response_model")
        client = await self.get_client(model_spec, **kwargs)
        if not response_model:
            kwargs.pop("max_retries", None)
        result = await client(messages=messages, **kwargs)
        if response_model:
            log_debug(f"Response model: \033[93m{response_model.__name__!r}\033[0m")
            if isinstance(result, ImageResponse):
                result = result.output
        log_debug(f"LLM Response: \033[95m{truncate_string(str(result), max_length=10000)}\033[0m\n---")
        return result


class LlmCli(Llm):
    """Base class for locally authenticated coding CLIs.

    These providers invoke an already authenticated local CLI instead of handling
    credentials. Lumen renders its messages as a text prompt and sends it over
    standard input. Each subclass parses the CLI-specific response format to
    obtain the final text response. For structured responses, Lumen appends the
    Pydantic JSON Schema to the prompt, extracts the returned JSON value, and
    validates it against the response model.

    They are intended for local development only: output is collected after the
    command completes and native Lumen function tools are not forwarded to the
    CLI.
    """

    executable = param.String(default="", constant=True, doc="Path or name of the CLI executable.")

    working_dir = param.String(default=None, allow_None=True, constant=True, doc="""
        Working directory for CLI subprocesses. By default, the CLI inherits the
        directory from which Lumen was launched, or runs in a fresh temporary
        directory for providers that isolate each request.""")

    _supports_stream = False
    _supports_model_stream = False
    _supports_vision = False

    # Arguments that make the CLI report whether a user is signed in, if it has such a command.
    _auth_status_args: tuple[str, ...] = ()

    @classmethod
    def _auth_status(cls) -> subprocess.CompletedProcess | None:
        try:
            return subprocess.run(
                [cls.param.executable.default, *cls._auth_status_args],
                capture_output=True, text=True, timeout=5, stdin=subprocess.DEVNULL, check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None

    @classmethod
    def signed_in(cls) -> bool | None:
        """Whether the CLI reports a signed-in user, or None if it has no way to say."""
        if not cls._auth_status_args:
            return None
        result = cls._auth_status()
        return result is not None and result.returncode == 0

    def _create_base_client(self, **kwargs) -> Any:
        raise NotImplementedError("CLI-backed providers do not create an SDK client.")

    def _check_for_image(self, messages: list[Message]) -> tuple[list[Message], bool]:
        messages, contains_image = super()._check_for_image(messages)
        if contains_image:
            raise ValueError(f"{self.display_name} does not support image inputs.")
        return messages, False

    @staticmethod
    def _content_to_text(content: str | Image | list[dict[str, Any]]) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    if item.get("type") == "text":
                        parts.append(str(item.get("text", "")))
                    else:
                        parts.append(json.dumps(item, default=str, ensure_ascii=False))
                else:
                    parts.append(str(item))
            return "\n".join(parts)
        return str(content)

    def _messages_to_prompt(self, messages: list[Message]) -> str:
        rendered = []
        for message in messages:
            role = message.get("role", "user").upper()
            content = self._content_to_text(message.get("content", ""))
            tool_calls = message.get("tool_calls")
            if not content and tool_calls:
                content = json.dumps(tool_calls, default=str, ensure_ascii=False)
            rendered.append(f"[{role}]\n{content}")
        return "\n\n".join(rendered)

    @staticmethod
    def _extract_json(output: str) -> Any:
        """Extract the first JSON value from a CLI response."""
        output = output.strip()
        try:
            return json.loads(output)
        except json.JSONDecodeError:
            pass

        decoder = json.JSONDecoder()
        for index, character in enumerate(output):
            if character not in "[{":
                continue
            try:
                value, _ = decoder.raw_decode(output[index:])
            except json.JSONDecodeError:
                continue
            return value
        raise ValueError("The CLI did not return valid JSON for Lumen's structured response.")

    def _structured_prompt(self, prompt: str, response_model: type[BaseModel]) -> str:
        schema = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
        return (
            f"{prompt}\n\n"
            "Return only one JSON value matching this JSON Schema. Do not use Markdown, "
            "explain the answer, or call tools.\n"
            f"JSON Schema:\n{schema}"
        )

    async def _run_command(self, command: list[str], prompt: str, cwd: str | None = None) -> str:
        cwd = cwd or self.working_dir
        if cwd and not Path(cwd).is_dir():
            raise ValueError(f"CLI working directory does not exist: {cwd!r}")
        return await self._communicate(await self._spawn(command, cwd), prompt)

    async def _spawn(self, command: list[str], cwd: str | None) -> asyncio.subprocess.Process:
        try:
            return await asyncio.create_subprocess_exec(
                *command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=cwd,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"Could not find {self.executable!r}. Install it and sign in to its CLI before "
                f"using the {self.display_name} provider."
            ) from exc

    async def _communicate(self, process: asyncio.subprocess.Process, prompt: str) -> str:
        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(prompt.encode("utf-8")), timeout=self.timeout
            )
        except asyncio.CancelledError:
            process.kill()
            await process.wait()
            raise
        except TimeoutError as exc:
            process.kill()
            await process.wait()
            raise TimeoutError(
                f"{self.display_name} did not finish within {self.timeout:g} seconds."
            ) from exc

        stdout_text = stdout.decode("utf-8", errors="replace")
        stderr_text = stderr.decode("utf-8", errors="replace")
        if process.returncode:
            detail = stderr_text.strip() or stdout_text.strip() or "no error output"
            detail = truncate_string(detail, max_length=4000)
            raise RuntimeError(
                f"{self.display_name} exited with status {process.returncode}: {detail}"
            )
        return stdout_text

    def _build_command(self, model: str | None) -> list[str]:
        raise NotImplementedError

    def _decode_output(self, output: str) -> str:
        raise NotImplementedError

    async def _run_tool_loop(
        self,
        messages: list[Message],
        structured_model: type[BaseModel] | None,
        tool_instances: dict,
        tool_contexts: dict,
        model_spec: str | dict = "default",
        max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS,
        submit: SubmitTool | None = None,
        **kwargs,
    ) -> BaseModel | str:
        if tool_instances:
            log_debug(
                "CLI providers do not support native Lumen tools; continuing without them.",
                prefix="[LLM tools]",
            )
        kwargs.pop("tools", None)
        return await super()._run_tool_loop(
            messages,
            structured_model,
            {},
            {},
            model_spec=model_spec,
            max_tool_rounds=max_tool_rounds,
            **kwargs,
        )

    async def run_client(self, model_spec: str | dict, messages: list[Message], **kwargs):
        self._log_messages(messages)
        response_model = kwargs.get("response_model")
        model = self._get_model_kwargs(model_spec).get("model")
        prompt = self._messages_to_prompt(messages)
        if response_model is not None:
            prompt = self._structured_prompt(prompt, response_model)

        command = self._build_command(model)
        log_debug(f"CLI command: \033[96m{' '.join(command)} <stdin>\033[0m")
        stdout = await self._run_command(command, prompt)
        output = self._decode_output(stdout)

        if response_model is not None:
            try:
                result = response_model.model_validate(self._extract_json(output))
            except ValueError as exc:
                raise ValueError(
                    f"{self.display_name} returned an invalid structured response: {exc}"
                ) from exc
        else:
            result = output
        log_debug(f"LLM Response: \033[95m{truncate_string(str(result), max_length=10000)}\033[0m\n---")
        return result


class CodexCli(LlmCli):
    """Use the locally authenticated Codex CLI as a Lumen provider."""

    display_name = param.String(default="Codex CLI", constant=True)

    executable = param.String(default="codex", constant=True)

    _auth_status_args = ("login", "status")

    sandbox = param.Selector(
        default="read-only",
        objects=["read-only", "workspace-write", "danger-full-access"],
        constant=True,
        doc="Codex sandbox policy. The safe read-only policy is the default.",
    )

    model_kwargs = param.Dict(default={"default": {"model": None}})

    def _build_command(self, model: str | None) -> list[str]:
        command = [
            self.executable, "exec", "--json", "--sandbox", self.sandbox,
            "--skip-git-repo-check", "--ephemeral",
        ]
        if model:
            command.extend(["--model", model])
        return [*command, "-"]

    def _decode_output(self, output: str) -> str:
        final_message = None
        for line in output.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            item = event.get("item") if isinstance(event, dict) else None
            if isinstance(item, dict) and item.get("type") == "agent_message":
                text = item.get("text") or item.get("content")
                if text:
                    final_message = str(text)
        if final_message is None:
            raise ValueError("Codex CLI did not return a final agent message.")
        return final_message.strip()


class ClaudeCode(LlmCli):
    """Use the locally authenticated Claude Code CLI as a Lumen provider."""

    display_name = param.String(default="Claude Code CLI", constant=True)

    executable = param.String(default="claude", constant=True)

    _auth_status_args = ("auth", "status")

    # Not plan: every tool is already disabled, and plan mode adds planning
    # remarks to each answer ("I'll answer directly rather than creating a
    # plan file"), which leak into Lumen's text and break JSON replies.
    permission_mode = param.Selector(
        default="dontAsk",
        objects=["plan", "manual", "dontAsk", "acceptEdits", "auto", "bypassPermissions"],
        constant=True,
        doc="Claude Code permission mode. dontAsk never prompts and, with every tool disabled, never acts.",
    )

    max_turns = param.Integer(
        default=3,
        bounds=(1, None),
        constant=True,
        doc="Maximum Claude Code turns per Lumen request, including internal tool calls.",
    )

    model_kwargs = param.Dict(default={"default": {"model": None}})

    @classmethod
    def signed_in(cls) -> bool:
        # `claude auth status` prints JSON whose loggedIn field is the answer.
        result = cls._auth_status()
        if result is None or result.returncode != 0:
            return False
        try:
            return json.loads(result.stdout).get("loggedIn") is True
        except json.JSONDecodeError:
            return False

    def _build_command(self, model: str | None) -> list[str]:
        command = [
            self.executable, "--print", "--output-format", "json",
            "--no-session-persistence", "--max-turns", str(self.max_turns),
            "--permission-mode", self.permission_mode,
            # Lumen runs its own tool loop, so Claude Code's built-in tools and
            # MCP servers only spend turns and hit --max-turns. User settings
            # would add the user's own hooks and instructions to every answer.
            "--tools", "", "--strict-mcp-config", "--setting-sources=",
        ]
        if model:
            command.extend(["--model", model])
        return command

    async def _run_command(self, command: list[str], prompt: str, cwd: str | None = None) -> str:
        # Each request gets a fresh empty directory unless working_dir is set,
        # so Claude Code never reads the project Lumen runs in.
        with tempfile.TemporaryDirectory(prefix="lumen-cli-", ignore_cleanup_errors=True) as tmp:
            return await super()._run_command(command, prompt, cwd or self.working_dir or tmp)

    def _decode_output(self, output: str) -> str:
        try:
            response = json.loads(output)
        except json.JSONDecodeError as exc:
            raise ValueError("Claude Code CLI returned invalid JSON.") from exc
        if not isinstance(response, dict):
            raise ValueError("Claude Code CLI returned an unexpected JSON response.")
        if response.get("is_error"):
            raise RuntimeError(str(response.get("result") or "Claude Code returned an error."))
        if "result" not in response:
            raise ValueError("Claude Code CLI response did not include a result.")
        # The CLI can use several models, e.g. a small one for side tasks;
        # the one that cost the most is the one that wrote the answer
        used = response.get("modelUsage") or {}
        model = max(used, key=lambda name: (used[name] or {}).get("costUSD") or 0, default="claude-code")
        if (usage := parse_usage(response, "anthropic", model, {})) is not None:
            # The CLI prices its own calls, so no pricing table is needed
            cost = response.get("total_cost_usd")
            record_usage(self, self.usage, replace(usage, cost_usd=cost if isinstance(cost, (int, float)) else None))
        return str(response["result"]).strip()


class _AcpProcess:
    """A long-running `copilot --acp --stdio` process that answers many prompts.

    ACP is the Agent Client Protocol, JSON-RPC over stdin and stdout that lets
    a program drive a coding agent. Starting the CLI takes several seconds, so
    reusing one process makes each request much faster than launching the CLI
    per request.
    """

    def __init__(self, command: list[str]):
        self.command = command
        self.loop = asyncio.get_running_loop()
        self.process = None
        self._lock = asyncio.Lock()
        self._next_id = 0
        self._pending: dict[int, asyncio.Future] = {}
        self._chunks: dict[str, list[str]] = {}

    @property
    def alive(self) -> bool:
        return self.loop is asyncio.get_running_loop() and (
            self.process is None or self.process.returncode is None
        )

    async def _start(self):
        # Both are held for the life of the process: the directory must outlive
        # it, and an unreferenced reader task could be garbage collected.
        self._cwd = tempfile.TemporaryDirectory(prefix="lumen-cli-", ignore_cleanup_errors=True)
        self.process = await asyncio.create_subprocess_exec(
            *self.command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            cwd=self._cwd.name,
            limit=2**26,
        )
        self._reader = asyncio.create_task(self._read())
        await self._request("initialize", {"protocolVersion": 1, "clientCapabilities": {}})

    def _send(self, message: dict):
        self.process.stdin.write((json.dumps({"jsonrpc": "2.0", **message}) + "\n").encode("utf-8"))

    async def _request(self, method: str, params: dict) -> dict:
        self._next_id += 1
        request_id = self._next_id
        future = self.loop.create_future()
        self._pending[request_id] = future
        self._send({"id": request_id, "method": method, "params": params})
        try:
            response = await future
        finally:
            self._pending.pop(request_id, None)
        if "error" in response:
            raise RuntimeError(f"GitHub Copilot CLI {method} failed: {response['error'].get('message')}")
        return response["result"]

    async def _read(self):
        async for line in self.process.stdout:  # pyright: ignore[reportOptionalIterable]
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "method" in message and "id" in message:
                # Every tool is disabled, so refuse any permission or client request.
                result = {"outcome": {"outcome": "cancelled"}}
                self._send({"id": message["id"], "result": result})
            elif "id" in message:
                future = self._pending.get(message["id"])
                if future and not future.done():
                    future.set_result(message)
            elif message.get("method") == "session/update":
                update = message["params"]["update"]
                chunks = self._chunks.get(message["params"]["sessionId"])
                if chunks is not None and update.get("sessionUpdate") == "agent_message_chunk":
                    chunks.append(update["content"].get("text", ""))
        await self.process.wait()
        for future in self._pending.values():
            if not future.done():
                future.set_exception(RuntimeError(
                    f"GitHub Copilot CLI exited with status {self.process.returncode}."
                ))

    async def prompt(self, prompt: str, cwd: str) -> str:
        async with self._lock:
            if self.process is None:
                await self._start()
        session_id = (await self._request("session/new", {"cwd": cwd, "mcpServers": []}))["sessionId"]
        self._chunks[session_id] = []
        try:
            result = await self._request(
                "session/prompt", {"sessionId": session_id, "prompt": [{"type": "text", "text": prompt}]}
            )
        except BaseException:
            # A timeout or cancellation would otherwise leave Copilot generating
            # an answer nobody reads, still counting against the user's quota.
            if self.process.returncode is None:
                self._send({"method": "session/cancel", "params": {"sessionId": session_id}})
            raise
        finally:
            chunks = self._chunks.pop(session_id)
        # Copilot reports session notices as whole "Info: " or "Warning: "
        # chunks ahead of the answer; drop those before the first answer text.
        while chunks and re.match(r"(Info|Warning): ", chunks[0]):
            chunks.pop(0)
        text = "".join(chunks)
        if result.get("stopReason") != "end_turn":
            raise RuntimeError(f"GitHub Copilot CLI stopped early ({result.get('stopReason')}): {text}")
        return text


class CopilotCli(LlmCli):
    """Use the locally authenticated GitHub Copilot CLI as a Lumen provider."""

    display_name = param.String(default="GitHub Copilot CLI", constant=True)

    executable = param.String(default="copilot", constant=True)

    model_kwargs = param.Dict(default={"default": {"model": None}})

    def __init__(self, **params):
        super().__init__(**params)
        self._acp_processes: dict[tuple[str, ...], _AcpProcess] = {}

    def _build_command(self, model: str | None) -> list[str]:
        # An allowlist naming no real tool disables every tool, including user
        # MCP tools that deny rules cannot match; the deny rules are a backstop.
        command = [
            self.executable, "--no-ask-user", "--no-custom-instructions", "--disable-builtin-mcps",
            "--no-remote-export", "--no-auto-update", "--available-tools=none", "--deny-tool=shell",
            "--deny-tool=write", "--deny-tool=read", "--deny-tool=url", "--deny-tool=memory",
        ]
        if model and model != "auto":
            # ACP mode silently ignores --model, so a chosen model runs one CLI per request.
            return [*command, "--output-format", "json", "--stream", "off", "--model", model]
        return [*command, "--acp", "--stdio"]

    async def _run_command(self, command: list[str], prompt: str, cwd: str | None = None) -> str:
        # Each request gets a fresh empty directory unless working_dir is set,
        # so Copilot never sees the files of the directory Lumen runs in.
        with tempfile.TemporaryDirectory(prefix="lumen-cli-", ignore_cleanup_errors=True) as tmp:
            cwd = self.working_dir or tmp
            if "--acp" not in command:
                return await super()._run_command(command, prompt, cwd)
            if not Path(cwd).is_dir():
                raise ValueError(f"CLI working directory does not exist: {cwd!r}")
            return await self._run_acp(command, prompt, cwd)

    async def _run_acp(self, command: list[str], prompt: str, cwd: str) -> str:
        key = tuple(command)
        acp = self._acp_processes.get(key)
        if acp is None or not acp.alive:
            acp = self._acp_processes[key] = _AcpProcess(command)
        try:
            text = await asyncio.wait_for(acp.prompt(prompt, cwd), timeout=self.timeout)
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"Could not find {self.executable!r}. Install it and sign in to its CLI before "
                f"using the {self.display_name} provider."
            ) from exc
        except TimeoutError as exc:
            raise TimeoutError(f"{self.display_name} did not finish within {self.timeout:g} seconds.") from exc
        # Same event shape as the one-shot JSON output, so one decoder serves both.
        return json.dumps({"type": "assistant.message", "data": {"content": text}})

    def _decode_output(self, output: str) -> str:
        final_message = None
        for line in output.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            data = event.get("data") if isinstance(event, dict) and event.get("type") == "assistant.message" else None
            if isinstance(data, dict) and data.get("content"):
                final_message = str(data["content"])
        if final_message is None:
            raise ValueError("GitHub Copilot CLI did not return a final assistant message.")
        return final_message.strip()


class AntigravityCli(LlmCli):
    """Use the locally authenticated Google Antigravity CLI as a Lumen provider."""

    display_name = param.String(default="Antigravity CLI", constant=True)

    executable = param.String(default="agy", constant=True)

    # The fastest model measured; Antigravity's own default is far slower.
    model_kwargs = param.Dict(default={"default": {"model": "gemini-3.8-flash-low"}})

    def __init__(self, **params):
        super().__init__(**params)
        self._spares: dict[tuple[str, ...], tuple] = {}

    def _build_command(self, model: str | None) -> list[str]:
        # stream-json input is the only way to pass the prompt on stdin
        # instead of the command line, and it requires stream-json output.
        command = [self.executable, "--input-format", "stream-json", "--output-format", "stream-json"]
        if model:
            command.extend(["--model", model])
        return command

    async def _start(self, command: list[str]) -> tuple:
        # Each request gets a fresh empty directory unless working_dir is set,
        # so the agent never sees the files of the directory Lumen runs in.
        tmp = None if self.working_dir else tempfile.TemporaryDirectory(prefix="lumen-cli-", ignore_cleanup_errors=True)
        process = await self._spawn(command, self.working_dir or tmp.name)
        return asyncio.get_running_loop(), process, tmp

    async def _run_command(self, command: list[str], prompt: str) -> str:
        if self.working_dir and not Path(self.working_dir).is_dir():
            raise ValueError(f"CLI working directory does not exist: {self.working_dir!r}")
        key = tuple(command)
        loop, process, tmp = self._spares.pop(key, None) or await self._start(command)
        if loop is not asyncio.get_running_loop() or process.returncode is not None:
            loop, process, tmp = await self._start(command)
        # agy spends about ten seconds starting up before it reads stdin, so
        # start the process for the next request now. A process serves only
        # one request because every turn it reads shares one conversation.
        self._spares[key] = await self._start(command)
        message = json.dumps({"event": "user", "message": {"content": prompt}})
        try:
            return await self._communicate(process, message + "\n")
        finally:
            if tmp is not None:
                tmp.cleanup()

    def _decode_output(self, output: str) -> str:
        result = None
        for line in output.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict) and event.get("event") == "result":
                result = event.get("result") or {}
        if result is None:
            raise ValueError("Antigravity CLI did not return a result.")
        if result.get("status") != "SUCCESS":
            raise RuntimeError(str(result.get("error") or f"Antigravity CLI finished with status {result.get('status')}."))
        response = str(result.get("response") or "").strip()
        if not response:
            # A tool that headless mode blocks ends the turn with SUCCESS and no answer.
            denied = ", ".join(action.get("display_name", "") for action in result.get("denied_actions") or [])
            raise RuntimeError(f"Antigravity CLI returned no answer. Tools blocked in headless mode: {denied or 'none'}.")
        return response


class LlamaCpp(Llm, LlamaCppMixin):
    """
    A LLM implementation using Llama.cpp Python wrapper together with huggingface_hub to fetch the models.
    """

    chat_format = param.String(constant=True)

    display_name = param.String(default="Llama.cpp", constant=True)

    mode = param.Selector(default=Mode.JSON_SCHEMA, objects=BASE_MODES)

    model_kwargs = param.Dict(default={
        "default": {
            "repo_id": "unsloth/Qwen3.5-9B-GGUF",
            "filename": "Qwen3.5-9B-Q5_K_M.gguf",
            # The embedded Qwen3.5+ template opens a <think> block that the
            # JSON grammar would then have to fill.
            "chat_format": "chatml",
            # n_ctx=0 would allocate the full 262k-token KV cache.
            "n_ctx": 32768,
        },
    })

    # Entries are "<repo_id>/<filename>:<chat_format>"; see resolve_model_spec.
    select_models = param.List(default=[
        "unsloth/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf:chatml",
        "unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_M.gguf:chatml",
        "unsloth/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q5_K_M.gguf:chatml",
        "unsloth/gemma-4-26B-A4B-it-GGUF/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf:chat_template.default",
    ], constant=True)

    temperature = param.Number(default=0.4, bounds=(0, None), allow_None=True, constant=True)

    # LlamaCpp doesn't use from_* wrapper - uses patch(create=...)
    _instructor_wrapper = None

    def _routing_config(self, model_spec: str) -> dict | None:
        # A repo id names a model directly rather than resolving to an entry,
        # so routing must not override a model the caller asked for by name.
        if model_spec not in self.model_kwargs and "/" in model_spec:
            return None
        return super()._routing_config(model_spec)

    def _get_model_kwargs(self, model_spec: str | dict) -> dict[str, Any]:
        if isinstance(model_spec, dict) or model_spec in self.model_kwargs or "/" not in model_spec:
            model_kwargs = super()._get_model_kwargs(model_spec)
        else:
            # super() strips the routing keys, so the resolved repo id inherits
            # a base config that is already safe to hand to the SDK.
            base_kwargs = super()._get_model_kwargs("default")
            model_kwargs = self.resolve_model_spec(model_spec, base_kwargs)

        if "n_ctx" not in model_kwargs:
            model_kwargs["n_ctx"] = 0

        try:
            return self._instantiate_client_kwargs(model_kwargs=model_kwargs)
        except Exception:
            return dict(model_kwargs)

    def _create_base_client(self, **kwargs) -> Any:
        return self._instantiate_client(**kwargs)

    def _create_instructor_client(self, base_client: Any, mode: Mode) -> Any:
        raw_client = base_client.create_chat_completion_openai_v1
        return patch(create=raw_client, mode=mode)

    def _get_cache_key(self, model_spec: str | dict, mode: Mode) -> tuple:
        return ("llamacpp", str(model_spec), mode)

    def _load_and_cache_model(self, model_spec: str | dict, mode: Mode, **kwargs) -> Any:
        base_client = self._create_base_client(**kwargs)
        client_callable = self._create_instructor_client(base_client, mode)
        pn.state.cache[self._get_cache_key(model_spec, mode)] = client_callable
        return client_callable

    @classmethod
    def warmup(cls, model_kwargs: dict | None):
        model_kwargs = model_kwargs or cls.model_kwargs
        if 'default' not in model_kwargs:
            model_kwargs['default'] = cls.model_kwargs['default']
        cls._warmup_models(model_kwargs)

    async def get_client(self, model_spec: str | dict, response_model: BaseModel | None = None, **kwargs):
        model_kwargs = self._get_model_kwargs(model_spec)
        mode = model_kwargs.pop("mode", self.mode)

        cache_key = self._get_cache_key(model_spec, mode)
        if cached := pn.state.cache.get(cache_key):
            return cached

        llm_kwargs = self._instantiate_client_kwargs(
            model_kwargs=model_kwargs,
            n_gpu_layers=-1,
            seed=128,
            logits_all=False,
        )

        return await asyncio.to_thread(self._load_and_cache_model, model_spec, mode, **llm_kwargs)

    async def run_client(self, model_spec: str | dict, messages: list[Message], **kwargs):
        client = await self.get_client(model_spec, **kwargs)
        return client(messages=messages, **kwargs)


class OpenAI(Llm, OpenAIMixin):
    """
    An LLM implementation using the OpenAI cloud.
    """

    api = param.Selector(default="chat_completions", objects=["chat_completions", "responses"], doc="""
        OpenAI API primitive to use.
        - ``chat_completions``: Uses ``/v1/chat/completions`` (default)
        - ``responses``: Uses ``/v1/responses``""")

    stateless_responses = param.Boolean(default=False, doc="""
        Resend the full conversation on each Responses API request instead of
        chaining ``previous_response_id``, for providers such as OpenRouter
        that do not store responses.""")

    display_name = param.String(default="OpenAI", constant=True)

    mode = param.Selector(default=Mode.TOOLS)

    model_kwargs = param.Dict(default={
        "default": {"model": "gpt-6-luna"},  # Runs with reasoning disabled; see ADAPTIVE_KWARGS
    })

    select_models = param.List(default=[
        "gpt-6-luna",
        "gpt-5.6-luna",
        "gpt-6-sol",
        "gpt-5.4-nano",
    ], constant=True, doc="""Warning: Reasoning models (gpt-5, o4-mini) are much slower and not suitable for dialog interfaces.""")

    temperature = param.Number(default=0.25, bounds=(0, None), allow_None=True, constant=True)

    _supports_logfire = True

    def __init__(self, **params):
        super().__init__(**params)
        # Per-model request fixes learned from the API, e.g. gpt-5.6-luna
        # rejecting a non-default temperature. See ADAPTIVE_KWARGS.
        self._kwarg_fixes: dict[str, dict[str, Any]] = {}

    @classmethod
    def _resolve_openai_mode(cls, mode: Mode) -> Mode:
        if mode in (Mode.RESPONSES_TOOLS, Mode.RESPONSES_TOOLS_WITH_INBUILT_TOOLS):
            return mode
        return Mode.RESPONSES_TOOLS

    @classmethod
    def _transform_responses_tools(cls, tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
        if not tools:
            return tools
        transformed: list[dict[str, Any]] = []
        for tool in tools:
            if (
                isinstance(tool, dict)
                and tool.get("type") == "function"
                and isinstance(tool.get("function"), dict)
            ):
                # Chat Completions format -> Responses format
                function = tool["function"]
                transformed.append({
                    "type": "function",
                    "name": function.get("name"),
                    "description": function.get("description", ""),
                    "parameters": function.get("parameters", {}),
                })
            else:
                transformed.append(tool)
        return transformed

    @classmethod
    def _tool_messages_to_response_inputs(cls, tool_messages: list[Message]) -> list[dict[str, Any]]:
        inputs: list[dict[str, Any]] = []
        for message in tool_messages:
            call_id = message.get("tool_call_id")
            if not call_id:
                continue
            inputs.append({
                "type": "function_call_output",
                "call_id": call_id,
                "output": message["content"],
            })
        return inputs

    @classmethod
    def _response_output_items(cls, response: Any) -> list[dict[str, Any]]:
        items = getattr(response, "output", None) or []
        return [
            item if isinstance(item, dict)
            else item.model_dump(exclude_none=True) if hasattr(item, "model_dump")
            else dict(vars(item))
            for item in items
        ]

    @classmethod
    def _tool_calls_to_response_inputs(cls, tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{
            "type": "function_call",
            "call_id": call["id"],
            "name": call["function"]["name"],
            "arguments": call["function"]["arguments"],
        } for call in tool_calls]

    def models(self) -> set[str]:
        """Return the set of available model identifiers from OpenAI."""
        client = OpenAIClient(api_key=self.api_key, timeout=5)
        return {m.id for m in client.models.list().data}

    def _get_model_kwargs(self, model_spec: str | dict) -> dict[str, Any]:
        model_kwargs = super()._get_model_kwargs(model_spec)
        instance_kwargs = self._instantiate_client_kwargs()
        return {**instance_kwargs, **model_kwargs}

    def _create_base_client(self, **kwargs) -> Any:
        client = self._instantiate_client(async_client=True, **kwargs)
        if self.api == "responses":
            meter_method(self, client.responses, "create", "openai")
        else:
            meter_method(self, client.chat.completions, "create", "openai")
        if self.logfire_tags:
            self._logfire.instrument_openai(client)
        return client

    def _get_completion_method(self) -> Callable:
        if self.api == "responses":
            return self._base_client.responses.create
        return super()._get_completion_method()

    def _create_instructor_client(self, base_client: Any, mode: Mode) -> Any:
        if self.api == "responses":
            mode = self._resolve_openai_mode(mode)
        if self.interceptor:
            self.interceptor.patch_client(base_client, mode="store_inputs")  # pyright: ignore[reportCallIssue]
        wrapped = instructor.from_openai(base_client, mode=mode)
        if self.interceptor:
            self.interceptor.patch_client_response(wrapped)
        return wrapped

    @classmethod
    def _get_content(cls, response) -> str | BaseModel:
        if hasattr(response, "output_text"):
            return response.output_text or ""
        return super()._get_content(response)

    @classmethod
    def _get_delta(cls, chunk) -> str:
        event_type = getattr(chunk, "type", None)
        if isinstance(event_type, str) and event_type.startswith("response."):
            if event_type == "response.output_text.delta":
                return getattr(chunk, "delta", "") or ""
            return ""
        if isinstance(chunk, dict):
            chunk_type = chunk.get("type")
            if isinstance(chunk_type, str) and chunk_type.startswith("response."):
                if chunk_type == "response.output_text.delta":
                    return chunk.get("delta") or ""
                return ""
            if chunk_type == "response.output_text.delta":
                return chunk.get("delta") or ""
        return super()._get_delta(chunk)

    @classmethod
    def _extract_tool_calls(cls, response: Any) -> list[Any]:
        output_items = getattr(response, "output", None)
        if output_items is None and isinstance(response, dict):
            output_items = response.get("output")
        if output_items:
            tool_calls: list[dict[str, Any]] = []
            for item in output_items:
                item_type = item.get("type") if isinstance(item, dict) else getattr(item, "type", None)
                if item_type != "function_call":
                    continue
                call_id = item.get("call_id") if isinstance(item, dict) else getattr(item, "call_id", None)
                name = item.get("name") if isinstance(item, dict) else getattr(item, "name", None)
                arguments = item.get("arguments") if isinstance(item, dict) else getattr(item, "arguments", "")
                tool_calls.append({
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": arguments or ""},
                })
            if tool_calls:
                return tool_calls
        return super()._extract_tool_calls(response)

    @classmethod
    def _extract_stream_tool_calls(cls, chunk: Any) -> list[dict[str, Any]]:
        event_type = getattr(chunk, "type", None)
        if event_type is None and isinstance(chunk, dict):
            event_type = chunk.get("type")

        if event_type == "response.output_item.added":
            item = getattr(chunk, "item", None)
            output_index = getattr(chunk, "output_index", 0)
            if item is not None and getattr(item, "type", None) == "function_call":
                return [{
                    "index": output_index,
                    "id": getattr(item, "call_id", None),
                    "type": "function",
                    "function": {"name": getattr(item, "name", None), "arguments": ""},
                }]
        elif event_type == "response.function_call_arguments.delta":
            return [{
                "index": getattr(chunk, "output_index", 0),
                "type": "function",
                "function": {"name": None, "arguments": getattr(chunk, "delta", "") or ""},
            }]
        elif event_type == "response.function_call_arguments.done":
            return [{
                "index": getattr(chunk, "output_index", 0),
                "type": "function",
                "function": {
                    "name": getattr(chunk, "name", None),
                    "arguments": getattr(chunk, "arguments", "") or "",
                },
            }]

        if isinstance(chunk, dict):
            if chunk.get("type") == "response.output_item.added":
                item = chunk.get("item") or {}
                if item.get("type") == "function_call":
                    return [{
                        "index": chunk.get("output_index", 0),
                        "id": item.get("call_id"),
                        "type": "function",
                        "function": {"name": item.get("name"), "arguments": ""},
                    }]
            elif chunk.get("type") == "response.function_call_arguments.delta":
                return [{
                    "index": chunk.get("output_index", 0),
                    "type": "function",
                    "function": {"name": None, "arguments": chunk.get("delta") or ""},
                }]
            elif chunk.get("type") == "response.function_call_arguments.done":
                return [{
                    "index": chunk.get("output_index", 0),
                    "type": "function",
                    "function": {
                        "name": chunk.get("name"),
                        "arguments": chunk.get("arguments") or "",
                    },
                }]

        return super()._extract_stream_tool_calls(chunk)

    async def _run_tool_loop(
        self,
        messages: list[Message],
        structured_model: type[BaseModel] | None,
        tool_instances: dict,
        tool_contexts: dict,
        model_spec: str | dict = "default",
        max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS,
        submit: SubmitTool | None = None,
        **kwargs
    ) -> BaseModel | str:
        if self.api != "responses":
            return await super()._run_tool_loop(
                messages, structured_model, tool_instances, tool_contexts, model_spec, max_tool_rounds,
                submit=submit, **kwargs
            )

        max_retries = kwargs.pop("max_retries", None)
        requested_stream = bool(kwargs.get("stream", False))
        if requested_stream and structured_model is None:
            kwargs.pop("response_model", None)
            return await self._traced_run_client(model_spec, messages, **kwargs)

        has_inbuilt = any(
            isinstance(t, dict) and t.get("type") not in (None, "function")
            for t in kwargs.get("tools", [])
        )

        uses_tools = bool(tool_instances) or has_inbuilt or submit is not None
        # When there are NO inbuilt tools and NO function-tool instances we
        # can ask for the structured response in a single round-trip.
        if structured_model is not None and not uses_tools:
            kwargs["response_model"] = structured_model
            if max_retries is not None:
                kwargs["max_retries"] = max_retries
        else:
            kwargs.pop("response_model", None)

        output = await self._traced_run_client(model_spec, messages, **kwargs)
        if not uses_tools:
            return output

        state = ToolLoopState(max_rounds=max_tool_rounds, submit=submit)
        # Outputs for the calls of the last response, which a request chained
        # onto it through previous_response_id must include.
        pending_outputs: list[dict[str, Any]] = []
        history = list(messages)
        while True:
            tool_calls = self._extract_tool_calls(output)
            if not tool_calls:
                break
            tool_messages, stop = await self._run_tool_round(
                tool_instances, tool_calls, tool_contexts, messages, state
            )
            if state.answer is not None:
                return state.answer
            tool_outputs = self._tool_messages_to_response_inputs(tool_messages)
            if self.stateless_responses:
                history += self._response_output_items(output) + tool_outputs
            if stop or not tool_outputs:
                pending_outputs = tool_outputs
                break
            next_kwargs = dict(kwargs)
            response_id = None if self.stateless_responses else getattr(output, "id", None)
            if response_id:
                next_kwargs["previous_response_id"] = response_id
            next_inputs = history if self.stateless_responses else tool_outputs
            output = await self._traced_run_client(model_spec, next_inputs, **next_kwargs)

        if structured_model:
            final_kwargs = dict(kwargs)
            final_kwargs["response_model"] = structured_model
            if max_retries is not None:
                final_kwargs["max_retries"] = max_retries
            response_id = None if self.stateless_responses else getattr(output, "id", None)
            if response_id:
                final_kwargs["previous_response_id"] = response_id
            if self.stateless_responses and not tool_calls:
                history += self._response_output_items(output)
            final_messages = list(pending_outputs) if response_id else list(history)
            if submit is not None:
                # The previous response or the history already holds the model's text reply.
                replied = response_id or self.stateless_responses
                final_messages += self._submit_nudge(None if replied else output, submit)
            output = await self._traced_run_client(model_spec, final_messages, **final_kwargs)
            output = await self._check_fallback_answer(state, output)
        return output

    async def get_client(self, model_spec: str | dict, response_model: type[BaseModel] | None = None, **kwargs):
        model_kwargs = self._get_model_kwargs(model_spec)
        model = model_kwargs.pop("model")
        log_debug(f"LLM Model: \033[96m{model!r}\033[0m")
        mode = model_kwargs.pop("mode", self.mode)

        if self.api == "responses":
            if self._base_client is None:
                self._base_client = self._create_base_client(**model_kwargs)
            if response_model:
                mode = self._resolve_openai_mode(mode)
                if mode not in self._instructor_clients:
                    self._instructor_clients[mode] = self._create_instructor_client(self._base_client, mode)
                client = self._instructor_clients[mode]
                client_callable = partial(client.responses.create, model=model, **self._get_create_kwargs(response_model))
            else:
                client_callable = partial(self._base_client.responses.create, model=model, **self._get_create_kwargs(response_model))
        else:
            model_kwargs["mode"] = mode
            client_callable = self._get_cached_client(response_model, model=model, **model_kwargs)

        # Add timeout to the partial
        return partial(client_callable.func, *client_callable.args, timeout=self.timeout, **client_callable.keywords)

    def _apply_kwarg_fixes(self, model: str, kwargs: dict[str, Any]):
        for key, value in self._kwarg_fixes.get(model, {}).items():
            if value is None:
                kwargs.pop(key, None)
            else:
                kwargs[key] = value

    def _learn_kwarg_fix(self, model: str, error: openai.BadRequestError) -> bool:
        """
        Record how to satisfy a model that rejected a request parameter,
        returning whether anything new was learned. Explicit ``create_kwargs``
        are never overridden, so a deliberate choice still surfaces its error.
        """
        fixes = self._kwarg_fixes.setdefault(model, {})
        # Some gateways (e.g. Kilo) report a dict here rather than a parameter name.
        if not isinstance(error.param, str):
            return False
        if error.param not in ADAPTIVE_KWARGS or error.param in fixes or error.param in self.create_kwargs:
            return False
        fixes[error.param] = ADAPTIVE_KWARGS[error.param]
        log_debug(f"Adapting to \033[96m{model!r}\033[0m: {error.param}={fixes[error.param]!r}")
        return True

    async def run_client(self, model_spec: str | dict, messages: list[Message] | list[dict[str, Any]], **kwargs):
        model = self._get_model_kwargs(model_spec)["model"]
        self._apply_kwarg_fixes(model, kwargs)
        if not self._supports_vision:
            # A tool loop resends its own messages each round, so images it
            # added before vision was disabled come back here
            messages = strip_images(messages)
        while True:
            try:
                return await self._send(model_spec, messages, **kwargs)
            except Exception as e:
                # A text-only model can still answer the text, and later
                # requests should not render images it cannot read.
                if self._supports_vision and is_image_rejection(e):
                    log_debug(f"Disabling vision: \033[96m{model!r}\033[0m rejected image input")
                    self._supports_vision = False
                    messages = strip_images(messages)
                    continue
                # instructor re-raises provider errors wrapped in its own
                # retry exception, so the 400 is found on the cause chain.
                error = find_bad_request(e)
                # Each retry records one more parameter, so this terminates.
                if error is None or not self._learn_kwarg_fix(model, error):
                    raise
                self._apply_kwarg_fixes(model, kwargs)

    async def _send(self, model_spec: str | dict, messages: list[Message] | list[dict[str, Any]], **kwargs):
        if self.api == "chat_completions":
            return await super().run_client(model_spec, messages, **kwargs)

        self._log_messages(messages)
        if kwargs.get("tools"):
            kwargs = dict(kwargs)
            kwargs["tools"] = self._transform_responses_tools(kwargs.get("tools"))
        client = await self.get_client(model_spec, **kwargs)
        result = await client(input=messages, **kwargs)
        log_debug(f"LLM Response: \033[95m{truncate_string(str(result), max_length=10000)}\033[0m\n---")
        return result



class AzureOpenAI(Llm, AzureOpenAIMixin):
    """
    A LLM implementation that uses the Azure OpenAI integration.
    Inherits from AzureOpenAIMixin which extends OpenAIMixin, so it has access to all OpenAI functionality
    plus Azure-specific configuration.
    """

    display_name = param.String(default="Azure OpenAI", constant=True)

    mode = param.Selector(default=Mode.TOOLS)

    model_kwargs = param.Dict(default={
        "default": {"model": "gpt-5.4-mini"},
        "edit": {"model": "gpt-5.4"},
    })

    # GPT-5.6 and GPT-6 reject function tools on chat completions unless
    # reasoning_effort is "none", and only OpenAI applies that fix adaptively.
    select_models = param.List(default=[
        "gpt-5.4-mini",
        "gpt-5.4",
        "gpt-5.4-nano",
    ], constant=True)

    temperature = param.Number(default=1, bounds=(0, None), allow_None=True, constant=True)

    def _get_model_kwargs(self, model_spec: str | dict) -> dict[str, Any]:
        model_kwargs = super()._get_model_kwargs(model_spec)
        instance_kwargs = self._instantiate_client_kwargs()
        return {**instance_kwargs, **model_kwargs}

    def _create_base_client(self, **kwargs) -> Any:
        client = self._instantiate_client(async_client=True, **kwargs)
        meter_method(self, client.chat.completions, "create", "openai")
        return client

    def _create_instructor_client(self, base_client: Any, mode: Mode) -> Any:
        if self.interceptor:
            self.interceptor.patch_client(base_client, mode="store_inputs")  # pyright: ignore[reportCallIssue]
        wrapped = super()._create_instructor_client(base_client, mode)
        if self.interceptor:
            self.interceptor.patch_client_response(wrapped)
        return wrapped

    async def get_client(self, model_spec: str | dict, response_model: type[BaseModel] | None = None, **kwargs):
        model_kwargs = self._get_model_kwargs(model_spec)
        model = model_kwargs.pop("model")
        model_kwargs["mode"] = model_kwargs.pop("mode", self.mode)

        client_callable = self._get_cached_client(response_model, model=model, **model_kwargs)
        return partial(client_callable.func, *client_callable.args, timeout=self.timeout, **client_callable.keywords)


class MistralAI(Llm, MistralAIMixin):
    """
    A LLM implementation that calls Mistral AI.
    """

    display_name = param.String(default="Mistral AI", constant=True)

    mode = param.Selector(default=Mode.MISTRAL_TOOLS, objects=[Mode.JSON_SCHEMA, Mode.MISTRAL_TOOLS])

    model_kwargs = param.Dict(default={
        "default": {"model": "mistral-small-latest"},
        "edit": {"model": "mistral-medium-latest"},
    })

    select_models = param.List(default=[
        "mistral-small-latest",
        "mistral-medium-latest",
        "mistral-large-latest",
        "ministral-14b-latest",
        "ministral-8b-latest",
        "ministral-3b-latest",
        "codestral-latest",
    ], constant=True)

    temperature = param.Number(default=0.7, bounds=(0, 1), allow_None=True, constant=True)

    _supports_model_stream = False  # instructor doesn't work with Mistral's streaming
    _instructor_wrapper = "mistral"

    def models(self) -> set[str]:
        """Return the set of available model identifiers from Mistral."""
        from mistralai import Mistral
        return {m.id for m in Mistral(api_key=self.api_key).models.list().data}

    def _create_base_client(self, **kwargs) -> Any:
        client = self._instantiate_client(**kwargs)
        meter_method(self, client.chat, "complete_async", "mistral")
        meter_method(self, client.chat, "stream_async", "mistral", stream_method=True)
        return client

    def _get_completion_method(self, stream: bool = False) -> Callable:
        return self._base_client.chat.stream_async if stream else self._base_client.chat.complete_async

    def _create_instructor_client(self, base_client: Any, mode: Mode) -> Any:
        return instructor.from_mistral(base_client, mode=mode, use_async=True)

    async def get_client(self, model_spec: str | dict, response_model: type[BaseModel] | None = None, **kwargs):
        model_kwargs = self._get_model_kwargs(model_spec)
        model = model_kwargs.pop("model")
        mode = model_kwargs.pop("mode", self.mode)
        stream = kwargs.get("stream", False)

        if response_model:
            client_callable = self._get_cached_client(response_model, model=model, mode=mode, **model_kwargs)
            return partial(client_callable.func, *client_callable.args, timeout_ms=self.timeout * 1000, **client_callable.keywords)
        else:
            if self._base_client is None:
                self._base_client = self._create_base_client(**model_kwargs)
            return partial(
                self._get_completion_method(stream),
                model=model,
                timeout_ms=self.timeout * 1000
            )

    @classmethod
    def _get_delta(cls, chunk):
        if chunk.data.choices:
            return chunk.data.choices[0].delta.content or ""
        return ""


class AzureMistralAI(MistralAI, AzureMistralAIMixin):
    """
    A LLM implementation that calls Mistral AI models on Azure.
    """

    display_name = param.String(default="Azure Mistral AI", constant=True)

    model_kwargs = param.Dict(default={
        "default": {"model": "azureai"},
    })

    select_models = param.List(default=[
        "azureai",
        "mistral-large",
        "mistral-small"
    ], constant=True, doc="Available models for selection dropdowns")

    def _create_base_client(self, **kwargs) -> Any:
        client = self._instantiate_client(**kwargs)
        meter_method(self, client.chat, "complete_async", "mistral")
        meter_method(self, client.chat, "stream_async", "mistral", stream_method=True)
        return client


class Anthropic(Llm, AnthropicMixin):
    """
    A LLM implementation that calls Anthropic models such as Claude.
    """

    cache = param.Selector(default="5m", objects=[None, "5m", "1h"], doc="""
        Prompt-caching TTL. None disables caching; "5m" refreshes free on each
        cache hit; "1h" costs more on write. Caches the tools+system+messages
        prefix. Ignored on providers that don't support automatic caching.""")

    display_name = param.String(default="Anthropic", constant=True)

    mode = param.Selector(default=Mode.ANTHROPIC_TOOLS, objects=[Mode.ANTHROPIC_JSON, Mode.ANTHROPIC_TOOLS])

    model_kwargs = param.Dict(default={
        "default": {"model": "claude-haiku-5-5"},
        "edit": {"model": "claude-sonnet-5-5"},
    })

    # Claude 4.7+ rejects a non-default temperature and Sonnet/Opus 5.5 reject
    # the forced tool_choice instructor sends, so newer models fail here.
    select_models = param.List(default=[
        "claude-haiku-5-5",
        "claude-sonnet-5-5",
        "claude-opus-5-5",
        "claude-haiku-4-5",
        "claude-sonnet-4-6",
        "claude-opus-4-6",
    ], constant=True)

    temperature = param.Number(default=0.7, bounds=(0, 1), allow_None=True, constant=True)

    _supports_logfire = True
    _supports_model_stream = True
    _supports_prompt_cache = True
    _instructor_wrapper = "anthropic"

    def models(self) -> set[str]:
        """Return the set of available model identifiers from Anthropic."""
        from anthropic import Anthropic as AnthropicClient
        response = AnthropicClient(api_key=self.api_key, timeout=5).models.list()
        # also handle model aliases (claude-sonnet-4-5-20250929) -> (claude-sonnet-4-5)
        return {m.id for m in response.data} | {m.id.rsplit("-", maxsplit=1)[0] for m in response.data}

    @property
    def _client_kwargs(self):
        return {**super()._client_kwargs, "max_tokens": 1024}

    def _create_base_client(self, **kwargs) -> Any:
        client = self._instantiate_client(**kwargs)
        meter_method(self, client.messages, "create", "anthropic")
        if self.logfire_tags:
            self._logfire.instrument_anthropic(client)
        return client

    def _get_completion_method(self) -> Callable:
        return self._base_client.messages.create

    def _get_cached_client(
        self,
        response_model: type[BaseModel] | None = None,
        model: str | None = None,
        **kwargs
    ) -> partial:
        mode = kwargs.pop("mode", self.mode)

        if self._base_client is None:
            self._base_client = self._create_base_client(**kwargs)

        if response_model:
            if mode not in self._instructor_clients:
                self._instructor_clients[mode] = self._create_instructor_client(self._base_client, mode)
            client = self._instructor_clients[mode]
            return partial(client.messages.create, model=model, **self._get_create_kwargs(response_model))
        else:
            return partial(self._get_completion_method(), model=model, **self._get_create_kwargs(response_model))

    def _messages_to_contents(self, messages: list[Message]) -> tuple[list[Message], str | None]:
        """Extract system messages and convert tool messages to Anthropic format.

        Anthropic requires system to be passed separately, not in messages array.
        Tool-call and tool-result messages are converted into the content-block
        format that the Anthropic API expects.
        """
        filtered: list[Message] = []
        system_text = None
        pending_tool_results: list[dict[str, Any]] = []

        for msg in messages:
            role = msg["role"]
            if role == "system":
                system_text = msg["content"]
                continue

            # Assistant message with tool_calls → assistant with tool_use content blocks
            if role == "assistant" and msg.get("tool_calls"):
                # Flush pending tool results first
                if pending_tool_results:
                    filtered.append({"role": "user", "content": pending_tool_results})
                    pending_tool_results = []
                content_blocks: list[dict[str, Any]] = []
                if msg.get("content"):
                    content_blocks.append({"type": "text", "text": msg["content"]})
                for tc in msg.get("tool_calls", []):
                    name, args, call_id = self._parse_tool_call(tc)
                    content_blocks.append({
                        "type": "tool_use",
                        "id": call_id or f"call_{name}",
                        "name": name,
                        "input": args,
                    })
                filtered.append({"role": "assistant", "content": content_blocks})
                continue

            # Tool result → collect into a single user message with tool_result blocks
            if role == "tool":
                pending_tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": msg.get("tool_call_id", ""),
                    "content": msg.get("content", ""),
                })
                continue

            # Flush pending tool results before any other message
            if pending_tool_results:
                filtered.append(Message(role="user", content=pending_tool_results))
                pending_tool_results = []

            filtered.append(msg)

        if pending_tool_results:
            filtered.append(Message(role="user", content=pending_tool_results))

        return filtered, system_text

    def _apply_system(self, messages: list[Message], system: str, input_kwargs: dict[str, Any]):
        if system:
            input_kwargs["system"] = system
        return messages, input_kwargs

    async def get_client(self, model_spec: str | dict, response_model: BaseModel | None = None, **kwargs):
        if self.interceptor:
            raise NotImplementedError("Interceptors are not supported for Anthropic.")

        model_kwargs = self._get_model_kwargs(model_spec)
        model = model_kwargs.pop("model")
        model_kwargs["mode"] = model_kwargs.pop("mode", self.mode)

        client_callable = self._get_cached_client(response_model, model=model, **model_kwargs)
        return partial(client_callable.func, *client_callable.args, timeout=self.timeout, **client_callable.keywords)

    @classmethod
    def _extract_tool_calls(cls, response: Any) -> list[Any]:
        """Extract tool calls from an Anthropic Message response.

        Normalises ToolUseBlocks into OpenAI-style dicts so the base-class
        pipeline works unchanged.
        """
        if hasattr(response, "content") and not isinstance(response.content, str):
            calls = []
            for block in response.content:
                if getattr(block, "type", None) == "tool_use":
                    calls.append({
                        "id": block.id,
                        "function": {
                            "name": block.name,
                            "arguments": json.dumps(block.input),
                        },
                    })
            if calls:
                return calls
        return []

    @classmethod
    def _extract_stream_tool_calls(cls, chunk: Any) -> list[dict[str, Any]]:
        """Extract tool calls from Anthropic streaming events."""
        # content_block_start with a tool_use block
        if hasattr(chunk, "content_block"):
            block = chunk.content_block
            if getattr(block, "type", None) == "tool_use":
                return [{
                    "index": getattr(chunk, "index", 0),
                    "id": block.id,
                    "function": {
                        "name": block.name,
                        "arguments": "",
                    },
                }]
        # content_block_delta with partial JSON for tool input
        if hasattr(chunk, "delta"):
            partial = getattr(chunk.delta, "partial_json", None)
            if partial is not None:
                return [{
                    "index": getattr(chunk, "index", 0),
                    "function": {
                        "arguments": partial,
                    },
                }]
        return []

    def _cache_control(self) -> dict[str, Any] | None:
        if not (self._supports_prompt_cache and self.cache):
            return None
        cache_control = {"type": "ephemeral"}
        if self.cache == "1h":
            cache_control["ttl"] = "1h"
        return cache_control

    @staticmethod
    def _model_name(model: str) -> str:
        """Return the Claude model name without a Bedrock inference prefix."""
        return model.rsplit("anthropic.", maxsplit=1)[-1]

    @classmethod
    def _uses_native_structured_output(cls, model: str) -> bool:
        """Whether the model supports Anthropic's native structured output API."""
        name = cls._model_name(model)
        return name.startswith((
            "claude-haiku-5-5",
            "claude-sonnet-5-5",
            "claude-opus-5-5",
        ))

    @classmethod
    def _omit_temperature(cls, model: str) -> bool:
        """Whether Anthropic rejects a non-default sampling temperature."""
        name = cls._model_name(model)
        return name.startswith((
            "claude-haiku-5",
            "claude-sonnet-5",
            "claude-opus-4-7",
            "claude-opus-4-8",
            "claude-opus-5",
        ))

    async def _run_native_structured(
        self,
        model: str,
        messages: list[Message],
        response_model: type[BaseModel],
        **kwargs,
    ):
        """Run structured-only requests through Anthropic's native JSON API."""
        if self._base_client is None:
            self._base_client = self._create_base_client()

        parse_kwargs = dict(kwargs)
        parse_kwargs.pop("response_model", None)
        parse_kwargs.pop("max_retries", None)
        parse_kwargs.pop("stream", None)
        # A string system prompt already carries its own cache breakpoint.
        parse_kwargs.pop("cache_control", None)
        result = await self._base_client.messages.parse(
            model=model,
            messages=messages,
            output_format=response_model,
            **parse_kwargs,
        )
        return result.parsed_output

    async def run_client(self, model_spec: str | dict, messages: list[Message], **kwargs):
        """Override to handle Anthropic-specific message format."""
        log_debug(f"Input messages: \033[95m{len(messages)} messages\033[0m including system")

        # Convert OpenAI-format tool specs to Anthropic format
        tool_specs = kwargs.pop("tools", None)
        if tool_specs:
            anthropic_tools = []
            for spec in tool_specs:
                if isinstance(spec, dict) and spec.get("type") == "function":
                    func = spec["function"]
                    anthropic_tools.append({
                        "name": func["name"],
                        "description": func.get("description", ""),
                        "input_schema": func.get("parameters", {}),
                    })
                else:
                    anthropic_tools.append(spec)
            kwargs["tools"] = anthropic_tools

        # Extract system from messages
        filtered_messages, extracted_system = self._messages_to_contents(messages)

        # Combine system from kwargs (via _add_system_message) with extracted system
        system = kwargs.get("system")
        if not system and extracted_system:
            kwargs["system"] = extracted_system

        previous_role = None
        for i, message in enumerate(filtered_messages):
            role = message["role"]
            role_char = "u" if role == "user" else "a"
            log_debug(f"Message \033[95m{i} ({role_char})\033[0m: {format_msg_content(message['content'])}")
            if previous_role == role:
                log_debug(
                    "\033[91mWARNING: Two consecutive messages from the same role; "
                    "some providers disallow this.\033[0m"
                )
            previous_role = role

        cache_control = self._cache_control()
        if cache_control is not None:
            kwargs["cache_control"] = cache_control
            # Automatic caching only writes at the end of the conversation, so
            # a new question never reuses the previous one's tools+system
            # prefix. An explicit breakpoint on the system prompt does.
            if isinstance(kwargs.get("system"), str) and kwargs["system"]:
                kwargs["system"] = [
                    {"type": "text", "text": kwargs["system"], "cache_control": cache_control}
                ]

        model = self._get_model_kwargs(model_spec)["model"]
        if self._omit_temperature(model):
            kwargs.pop("temperature", None)

        response_model = kwargs.get("response_model")
        if (
            response_model is not None
            and not tool_specs
            and not kwargs.get("stream", False)
            and self._uses_native_structured_output(model)
        ):
            return await self._run_native_structured(
                model, filtered_messages, **kwargs
            )

        client = await self.get_client(model_spec, **kwargs)
        result = await client(messages=filtered_messages, **kwargs)
        if response_model := kwargs.get("response_model"):
            log_debug(f"Response model: \033[93m{response_model.__name__!r}\033[0m")
            if isinstance(result, ImageResponse):
                result = result.output
        log_debug(f"LLM Response: \033[95m{truncate_string(str(result), max_length=10000)}\033[0m\n---")
        return result

    @classmethod
    def _get_content(cls, response: Any) -> Any:
        """Extract text content from an Anthropic Message response."""
        content = getattr(response, "content", None)
        if isinstance(content, (str, BaseModel)):
            return content
        if isinstance(content, list):
            texts: list[str] = []
            for block in content:
                # SDK block objects (e.g. TextBlock)
                block_type = getattr(block, "type", None)
                if block_type == "text":
                    text = getattr(block, "text", None)
                    if text:
                        texts.append(text)
                    continue
                # Dict blocks (defensive for mocked/test payloads)
                if isinstance(block, dict) and block.get("type") == "text":
                    text = block.get("text")
                    if text:
                        texts.append(text)
            if texts:
                return "".join(texts)
        return response

    @classmethod
    def _get_delta(cls, chunk: Any) -> str:
        if hasattr(chunk, 'delta') and hasattr(chunk.delta, "text"):
            return chunk.delta.text
        return ""


class AnthropicBedrock(BedrockMixin, Anthropic):  # Keep it before Anthropic so API key is correct

    display_name = param.String(default="Anthropic on AWS Bedrock", constant=True)

    _supports_prompt_cache = False  # Bedrock does not support automatic prompt caching

    model_kwargs = param.Dict(default={
        "default": {"model": "us.anthropic.claude-haiku-5-5"},
        "ui": {"model": "us.anthropic.claude-haiku-5-5"},
        "edit": {"model": "us.anthropic.claude-sonnet-5-5"},
    })

    select_models = param.List(default=[
        "us.anthropic.claude-haiku-5-5",
        "us.anthropic.claude-sonnet-5-5",
        "us.anthropic.claude-opus-5-5",
        "us.anthropic.claude-haiku-4-5-20251001-v1:0",
        "us.anthropic.claude-sonnet-4-6",
        "us.anthropic.claude-opus-4-6-v1",
    ], constant=True, doc="Available Claude models on Bedrock")

    def _create_base_client(self, **kwargs) -> Any:
        from anthropic.lib.bedrock import AsyncAnthropicBedrock
        client = AsyncAnthropicBedrock(
            aws_access_key=self.aws_access_key_id,
            aws_secret_key=self.api_key,
            aws_session_token=self.aws_session_token,
            aws_region=self.region_name,
            **kwargs
        )
        meter_method(self, client.messages, "create", "anthropic")
        return client


class Bedrock(Llm, BedrockMixin):
    """
    A LLM implementation that calls AWS Bedrock models using the Converse API.

    Uses boto3 bedrock-runtime client with the Converse API for a unified
    interface across different foundation models. Supports standard AWS
    credential resolution including environment variables, ~/.aws/credentials,
    and AWS SSO.
    """

    display_name = param.String(default="AWS Bedrock", constant=True)

    mode = param.Selector(default=Mode.BEDROCK_TOOLS, objects=[Mode.BEDROCK_JSON, Mode.BEDROCK_TOOLS])

    model_kwargs = param.Dict(default={
        "default": {"model": "us.anthropic.claude-haiku-4-5-20251001-v1:0"},
        "ui": {"model": "us.anthropic.claude-haiku-4-5-20251001-v1:0"},
        "edit": {"model": "us.anthropic.claude-sonnet-4-6"},
    })

    select_models = param.List(default=[
        # Claude is only served through cross-region inference profiles
        "us.anthropic.claude-haiku-4-5-20251001-v1:0",
        "us.anthropic.claude-sonnet-4-6",
        "us.anthropic.claude-opus-4-6-v1",
        "us.amazon.nova-2-lite-v1:0",
        "qwen.qwen3-next-80b-a3b",
        "deepseek.v3.2",
    ], constant=True, doc="Available models on Bedrock")

    temperature = param.Number(default=0.7, bounds=(0, 1), allow_None=True, constant=True)

    _instructor_wrapper = "bedrock"
    _supports_stream = True
    _supports_model_stream = True

    @property
    def _client_kwargs(self):
        return {**super()._client_kwargs, "maxTokens": 4096}

    def _create_base_client(self, **kwargs) -> Any:
        """Create boto3 bedrock-runtime client for inference."""
        try:
            import boto3
        except ImportError as exc:
            raise ImportError(
                "Please install boto3 to use AWS Bedrock. "
                "You can install it with `pip install boto3`."
            ) from exc

        credentials = {}
        if self.aws_access_key_id:
            credentials["aws_access_key_id"] = self.aws_access_key_id
        if self.api_key:
            credentials["aws_secret_access_key"] = self.api_key
        if self.aws_session_token:
            credentials["aws_session_token"] = self.aws_session_token

        return boto3.client(
            service_name="bedrock-runtime",
            region_name=self.region_name,
            **credentials,
            **kwargs
        )

    def _messages_to_contents(self, messages: list[Message]) -> tuple[list[dict], str | None]:
        """Convert messages to Bedrock Converse API format.

        Extracts system messages and returns them separately since Bedrock
        requires them to be passed via the 'system' parameter.
        """
        bedrock_messages = []
        system_text = None

        for msg in messages:
            role = msg["role"]
            content = msg["content"]

            if role == "system":
                system_text = content
                continue

            if isinstance(content, str):
                bedrock_messages.append({"role": role, "content": [{"text": content}]})
            elif isinstance(content, list):
                bedrock_content = []
                for item in content:
                    if isinstance(item, str):
                        bedrock_content.append({"text": item})
                    elif isinstance(item, dict):
                        bedrock_content.append(item)
                bedrock_messages.append({"role": role, "content": bedrock_content})

        return bedrock_messages, system_text

    def _apply_system(self, messages: list[Message], system: str, input_kwargs: dict[str, Any]):
        if system:
            input_kwargs["system"] = [{"text": system}]
        return messages, input_kwargs

    async def _bedrock_invoke(self, messages, model, stream=False, response_model=None, **kwargs):
        """Async wrapper for Bedrock converse API."""
        bedrock_messages, extracted_system = self._messages_to_contents(messages)

        # Combine system from kwargs (via _add_system_message) with extracted system
        system = kwargs.get("system")
        if not system and extracted_system:
            system = [{"text": extracted_system}]

        if response_model:
            mode = kwargs.pop("mode", self.mode)
            if mode not in self._instructor_clients:
                self._instructor_clients[mode] = self._create_instructor_client(self._base_client, mode)
            client = self._instructor_clients[mode]
            create_kwargs = {
                "model": model,
                "messages": messages,
                "response_model": response_model,
                **self._get_create_kwargs(response_model),
            }
            if system:
                create_kwargs["system"] = system
            return await asyncio.to_thread(client.messages.create, **create_kwargs)

        call_kwargs = {
            "modelId": model,
            "messages": bedrock_messages,
            "inferenceConfig": self._client_kwargs,
        }
        if system:
            call_kwargs["system"] = system

        if stream:
            resp = await asyncio.to_thread(self._base_client.converse_stream, **call_kwargs)
            return self._wrap_stream(resp, model, contextvars.copy_context())
        else:
            resp = await asyncio.to_thread(self._base_client.converse, **call_kwargs)
            usage = parse_usage(resp, "bedrock", model, self.usage_pricing)
            if usage is not None:
                record_usage(self, self.usage, usage)
            return resp["output"]["message"]["content"][0]["text"]

    async def _wrap_stream(self, response, model, context):
        """Wrap synchronous Bedrock stream as async generator."""
        for chunk in response["stream"]:
            if "metadata" in chunk:
                usage = parse_usage(chunk, "bedrock", model, self.usage_pricing)
                if usage is not None:
                    context.run(record_usage, self, self.usage, usage)
            yield chunk

    @classmethod
    def _get_delta(cls, chunk) -> str:
        if "contentBlockDelta" in chunk:
            return chunk["contentBlockDelta"]["delta"].get("text", "")
        return ""

    async def get_client(self, model_spec: str | dict, response_model: BaseModel | None = None, **kwargs):
        model_kwargs = self._get_model_kwargs(model_spec)
        model = model_kwargs.pop("model")
        log_debug(f"LLM Model: \033[96m{model!r}\033[0m")

        if self._base_client is None:
            self._base_client = self._create_base_client()

        return partial(self._bedrock_invoke, model=model)


class Google(Llm, GenAIMixin):
    """
    A LLM implementation that calls Google's Gemini models.
    """

    display_name = param.String(default="Google AI", constant=True)

    mode = param.Selector(default=Mode.GENAI_TOOLS, objects=[Mode.GENAI_TOOLS, Mode.GENAI_STRUCTURED_OUTPUTS])

    model_kwargs = param.Dict(default={
        "default": {"model": "gemini-3.8-flash"},
    })

    # gemini-3.5-flash-lite and gemini-3.1-pro-preview reject the
    # thinking_budget=0 that run_client always sends, so 3.1-flash-lite stays
    # the lite option until it is shut down. gemini-3.7-flash and
    # gemini-3.5-flash are served by 3.8-flash and 3.6-flash, so only the
    # latter are listed.
    select_models = param.List(default=[
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-3.1-flash-lite",
    ], constant=True)

    temperature = param.Number(default=1, bounds=(0, 1), allow_None=True, constant=True)

    _supports_logfire = True
    _supports_model_stream = True
    _instructor_wrapper = "genai"

    def models(self) -> set[str]:
        """Return the set of available model identifiers from Google AI."""
        from google import genai
        available = set()
        for m in genai.Client(api_key=self.api_key).models.list():
            available.add(m.name)
            if m.name.startswith("models/"):
                available.add(m.name[7:])  # Strip "models/" prefix
        return available

    @property
    def _client_kwargs(self):
        return {}

    def _create_base_client(self, **kwargs) -> Any:
        if self.logfire_tags:
            self._logfire.instrument_google_genai()
        client = self._instantiate_client()
        meter_method(self, client.aio.models, "generate_content", "google")
        meter_method(self, client.aio.models, "generate_content_stream", "google", stream_method=True)
        return client

    def _create_instructor_client(self, base_client: Any, mode: Mode) -> Any:
        return instructor.from_genai(base_client, mode=mode, use_async=True)

    @classmethod
    def _get_content(cls, response: Any) -> str | BaseModel:
        """Extract content from a non-streaming Google GenAI response."""
        if hasattr(response, 'candidates') and response.candidates:
            candidate = response.candidates[0]
            if hasattr(candidate, 'content') and candidate.content:
                if hasattr(candidate.content, 'parts') and candidate.content.parts:
                    return candidate.content.parts[0].text or ""
        elif isinstance(response, (str, BaseModel)):
            return response
        return str(response)

    @classmethod
    def _messages_to_contents(
        cls, messages: list[Message]
    ) -> tuple[list[dict[str, Any]], str | None, list[dict[str, Any]]]:
        """
        Transform messages into contents format expected by Google GenAI API.

        Extracts system messages and returns them separately since Google
        requires them via the system_instruction parameter. Also returns a
        role-normalized (assistant → model) flat messages list for use with
        instructor's Gemini provider, which rejects role="assistant".

        Parameters
        ----------
        messages : list[Message]
            List of messages with 'role', 'content', and optional 'name' fields.

        Returns
        -------
        tuple[list[dict[str, Any]], str | None, list[dict[str, Any]]]
            Tuple of (contents list, system_instruction, instructor_messages)
        """
        # Normalize roles up front: Gemini (and instructor's Gemini converter)
        # use "model" instead of "assistant".
        normalized = [
            {**m, "role": "model"} if m.get("role") == "assistant" else m
            for m in messages
        ]

        contents = []
        system_instruction = None
        instructor_messages = []

        for message in normalized:
            role = message["role"]
            content = message["content"]
            if role == "system":
                system_instruction = content
                continue

            # Model message containing tool calls → function_call parts
            if role == "model" and message.get("tool_calls"):
                parts = []
                for tc in message.get("tool_calls", []):
                    name, args, _ = cls._parse_tool_call(tc)
                    part: dict[str, Any] = {"function_call": {"name": name, "args": args}}
                    # Preserve thought_signature required by Gemini 3 models
                    sig = tc.get("thought_signature") if isinstance(tc, dict) else None
                    if sig is not None:
                        part["thought_signature"] = sig
                    parts.append(part)
                contents.append({"role": "model", "parts": parts})
                continue

            # Tool result message → user with function_response part
            if role == "tool":
                name = message.get("name", "")
                try:
                    response_payload = json.loads(content) if isinstance(content, str) else content
                except (json.JSONDecodeError, TypeError):
                    response_payload = {"result": content}
                if not isinstance(response_payload, dict):
                    response_payload = {"result": response_payload}
                contents.append({
                    "role": "user",
                    "parts": [{"function_response": {"name": name, "response": response_payload}}],
                })
                continue

            if role != "user":
                role = "model"

            if isinstance(content, Image):
                contents.append({
                    "role": role,
                    "parts": [content.to_genai()]
                })
            else:
                contents.append({
                    "role": role,
                    "parts": [{"text": content}]
                })
                instructor_messages.append({"role": role, "content": content})

        return contents, system_instruction, instructor_messages

    async def get_client(self, model_spec: str | dict, response_model: BaseModel | None = None, **kwargs):
        model_kwargs = self._get_model_kwargs(model_spec)
        model = model_kwargs.pop("model")
        log_debug(f"LLM Model: \033[96m{model!r}\033[0m")
        mode = model_kwargs.pop("mode", self.mode)

        if response_model:
            return self._get_cached_client(response_model, model=model, mode=mode, **model_kwargs)

        # Ensure base client exists
        if self._base_client is None:
            self._base_client = self._create_base_client(**model_kwargs)

        if kwargs.get("stream"):
            return partial(self._base_client.aio.models.generate_content_stream, model=model)
        else:
            return partial(self._base_client.aio.models.generate_content, model=model)

    @classmethod
    def _extract_tool_calls(cls, response: Any) -> list[Any]:
        """Extract tool calls from a Google GenAI response.

        Normalises them into OpenAI-style dicts so the base-class
        ``_parse_tool_call``, ``_tool_calls_message``, and
        ``_run_tool_calls`` work without further overrides.

        The ``thought_signature`` returned by Gemini 3 models is preserved
        so it can be sent back in the follow-up request (required by the API).
        """
        if hasattr(response, "candidates") and response.candidates:
            candidate = response.candidates[0]
            if hasattr(candidate, "content") and candidate.content:
                parts = candidate.content.parts or []
                calls = []
                for i, part in enumerate(parts):
                    fc = getattr(part, "function_call", None)
                    if fc is not None:
                        args = dict(fc.args) if fc.args else {}
                        call: dict[str, Any] = {
                            "id": f"call_{fc.name}_{i}",
                            "function": {
                                "name": fc.name,
                                "arguments": json.dumps(args),
                            },
                        }
                        # Gemini 3 requires thought_signature to be echoed back
                        sig = getattr(part, "thought_signature", None)
                        if sig is not None:
                            call["thought_signature"] = sig
                        calls.append(call)
                if calls:
                    return calls
        return []

    @classmethod
    def _extract_stream_tool_calls(cls, chunk: Any) -> list[dict[str, Any]]:
        """Extract tool calls from a Google GenAI streaming chunk."""
        # Google streaming chunks share the same response shape
        return cls._extract_tool_calls(chunk)

    @classmethod
    def _const_to_enum(cls, schema: Any) -> Any:
        """Rewrite every ``const`` in a JSON schema as a one-value ``enum``.

        pydantic writes a Literal with a single value, such as the table choice
        when only one table is loaded, as ``const``. Google's Schema has no
        ``const`` field and refuses the whole declaration, but it does accept
        ``enum``, which says the same thing.
        """
        if isinstance(schema, list):
            return [cls._const_to_enum(item) for item in schema]
        if not isinstance(schema, dict):
            return schema
        converted = {}
        for key, value in schema.items():
            if key in ('properties', '$defs', 'definitions') and isinstance(value, dict):
                # The keys here are names chosen by the tool, so a field called
                # "const" must keep its name; only its schema is converted.
                converted[key] = {name: cls._const_to_enum(sub) for name, sub in value.items()}
            else:
                converted[key] = cls._const_to_enum(value)
        if 'const' in converted:
            converted['enum'] = [converted.pop('const')]
        return converted

    @classmethod
    def _translate_tool_specs(cls, tool_specs: list) -> Any:
        # Convert OpenAI-format tool specs to Google function declarations
        if not tool_specs:
            return

        from google.genai.types import FunctionDeclaration, Tool
        declarations = []
        for spec in tool_specs:
            if not isinstance(spec, dict) or spec.get("type") != "function":
                continue
            func = spec["function"]
            parameters = cls._const_to_enum(dict(func.get("parameters", {})))
            # Remove keys that are not valid in Google's schema
            parameters.pop("title", None)
            declarations.append(FunctionDeclaration(
                name=func["name"],
                description=func.get("description", ""),
                parameters=parameters,
            ))
        return [Tool(function_declarations=declarations)] if declarations else None

    @classmethod
    def _get_delta(cls, chunk: Any) -> str:
        """Extract delta content from streaming response, skipping function_call parts."""
        if hasattr(chunk, "candidates") and chunk.candidates:
            candidate = chunk.candidates[0]
            if hasattr(candidate, "content") and candidate.content:
                parts = candidate.content.parts or []
                texts = []
                for p in parts:
                    if getattr(p, "function_call", None) is not None:
                        continue
                    text = getattr(p, "text", None)
                    if text:
                        texts.append(text)
                return "".join(texts)
        if hasattr(chunk, "text"):
            return chunk.text or ""
        return ""

    async def run_client(self, model_spec: str | dict, messages: list[Message], **kwargs):
        """Override to handle Gemini-specific message format conversion."""
        try:
            from google.genai.types import (
                GenerateContentConfig, HttpOptions, ThinkingConfig,
            )
        except ImportError as exc:
            raise ImportError(
                "Please install the `google-generativeai` package to use Google AI models. "
                "You can install it with `pip install -U google-genai`."
            ) from exc

        response_model = kwargs.get("response_model")
        http_options = HttpOptions(timeout=int(self.timeout * 1000))  # timeout is in milliseconds
        thinking_config = ThinkingConfig(thinking_budget=0, include_thoughts=False)

        tools = self._translate_tool_specs(kwargs.pop("tools", []))
        client = await self.get_client(model_spec, **kwargs)
        contents, system_instruction, instructor_messages = self._messages_to_contents(messages)
        config_kwargs = dict(
            http_options=http_options,
            thinking_config=thinking_config,
            system_instruction=system_instruction,
            tools=tools,
        )
        if self.temperature is not None:
            config_kwargs["temperature"] = self.temperature
        config = GenerateContentConfig(**config_kwargs)

        if response_model:
            result = await client(messages=instructor_messages, config=config, **kwargs)
            return result

        kwargs.pop("stream", None)
        result = await client(contents=contents, config=config, **kwargs)
        return result


class AINavigator(OpenAI):
    """
    A LLM implementation that calls the [Anaconda AI Navigator](https://www.anaconda.com/products/ai-navigator) API.
    """

    display_name = param.String(default="AI Navigator", constant=True)

    endpoint = param.String(default=None, doc="""
            The API endpoint; should include the full address, including the port.""")

    def __init__(self, **params):
        if "endpoint" not in params:
            params["endpoint"] = os.environ.get("AINAVIGATOR_BASE_URL", "http://localhost:8080/v1")
        super().__init__(**params)

    mode = param.Selector(default=Mode.JSON_SCHEMA)

    model_kwargs = param.Dict(default={
        "default": {"model": "server-model"},
    })

    select_models = param.List(default=["server-model"], constant=True, doc="Available models for selection dropdowns")


class AICatalyst(OpenAI):
    """
    A LLM implementation that calls the [Anaconda AI Catalyst](https://www.anaconda.com/platform/ai-catalyst) API.
    """

    api_key = param.String(default=None, doc="The AI Catalyst API key.")

    display_name = param.String(default="AI Catalyst", constant=True)

    endpoint = param.String(default=None, doc="""
            The API endpoint; should include the full address, including the port.""")

    mode = param.Selector(default=Mode.JSON_SCHEMA)

    def __init__(self, **params):
        if "api_key" not in params:
            params["api_key"] = os.environ.get("AI_CATALYST_API_KEY")
        if "endpoint" not in params:
            params["endpoint"] = os.environ.get("AI_CATALYST_BASE_URL")
        super().__init__(**params)

    model_kwargs = param.Dict(default={
        "default": {"model": "ai_catalyst"},
    })

    select_models = param.List(default=["ai_catalyst"], constant=True, doc="Available models for selection dropdowns")


class Ollama(OpenAI):
    """
    An LLM implementation using the Ollama cloud.
    """

    api_key = param.String(default="ollama", doc="The Ollama API key; required but unused.")

    display_name = param.String(default="Ollama", constant=True)

    endpoint = param.String(default="http://localhost:11434/v1", doc="""
        The Ollama API endpoint; read from OLLAMA_HOST when it is set.""")

    mode = param.Selector(default=Mode.JSON)

    model_kwargs = param.Dict(default={
        "default": {"model": "qwen3.5:9b"},
    })

    select_models = param.List(default=[
        "qwen3.6:35b-a3b",
        "qwen3.8:27b",
        "qwen3.5:9b",
        "gemma4:26b",
        "gpt-oss:20b",
        "nemotron-3.5-lightning:30b",
    ], constant=True)

    temperature = param.Number(default=0.25, bounds=(0, None), allow_None=True, constant=True)

    def __init__(self, **params):
        if "endpoint" not in params and (host := os.environ.get("OLLAMA_HOST")):
            # Ollama accepts "host", "host:port" or a full URL here.
            url = urlsplit(host if "://" in host else f"http://{host}")
            params["endpoint"] = f"{url.scheme}://{url.hostname}:{url.port or 11434}/v1"
        super().__init__(**params)

    def models(self, endpoint: str | None = None) -> set[str]:
        """Return the set of available model identifiers from Ollama."""
        return set(ollama_models(endpoint or self.endpoint, timeout=5) or ())


class MLX(Llm):
    """
    An LLM implementation using Apple MLX via mlx-lm.

    Requires ``mlx-lm`` (``pip install mlx-lm``).

    Two modes of operation:

    - **In-process** (default, ``endpoint=None``): Loads the model
      directly into the Python process via ``mlx_lm.load`` and runs
      inference on the Metal GPU. No server needed.
    - **Server** (``endpoint="http://localhost:8080/v1"``): Connects
      to a running ``mlx_lm.server`` via its OpenAI-compatible API.
      Start the server separately with::

          mlx_lm.server --model mlx-community/Qwen3.5-27B-4bit --port 8080
    """

    display_name = param.String(default="MLX", constant=True, doc="""
        Display name shown in the UI.""")

    endpoint = param.String(default="http://localhost:8080/v1", allow_None=True, doc="""
        If set, connect to a running mlx_lm.server at this URL
        (e.g. 'http://localhost:8080/v1') instead of loading the
        model in-process. When None, the model is loaded directly
        via mlx_lm.load.""")

    mode = param.Selector(default=Mode.JSON, objects=BASE_MODES, doc="""
        The instructor calling mode. Defaults to JSON for
        structured output from local MLX models.""")

    model_kwargs = param.Dict(default={
        "default": {"model": "mlx-community/Qwen3.5-9B-MLX-4bit"},
    }, doc="""
        Model definitions indexed by type. Each value is a dict
        with at least a 'model' key naming a Hugging Face model ID.""")

    select_models = param.List(default=[
        "mlx-community/Qwen3.5-9B-MLX-4bit",
        "mlx-community/Qwen3.6-35B-A3B-4bit",
        "mlx-community/Qwen3.8-27B-4bit",
        "mlx-community/gemma-4-26b-a4b-it-4bit",
    ], constant=True, doc="""
        Available MLX models for selection dropdowns.""")

    chat_template_kwargs = param.Dict(default={}, doc="""
        Additional keyword arguments passed to the tokenizer's
        apply_chat_template. Only used in in-process mode.
        In server mode, set these via the server's
        --chat-template-args flag instead.
        Note: 'enable_thinking' is set automatically from the
        enable_thinking param; no need to include it here.""")

    enable_thinking = param.Boolean(default=False, doc="""
        Whether to enable the model's thinking/reasoning mode.
        In in-process mode this is passed to apply_chat_template.
        In server mode this is sent per-request and does NOT
        change the server's --chat-template-args flag.""")

    max_tokens = param.Integer(default=8192, bounds=(1, None), constant=True, doc="""
        Default maximum number of tokens to generate per request.
        Can be overridden per-call via invoke/stream kwargs.
        Note: in server mode this is sent as a per-request parameter
        and does NOT change the server's --max-tokens default.""")

    temperature = param.Number(default=0.4, bounds=(0, None), allow_None=True, constant=True, doc="""
        The sampling temperature. Lower values produce more
        deterministic outputs. In server mode this is sent
        per-request and does NOT change the server's --temp flag.
        When None, the backend's own default sampler is used.""")

    _instructor_wrapper = None
    _supports_vision = False

    @property
    def _use_endpoint(self) -> bool:
        return self.endpoint is not None

    def __init__(self, **params):
        super().__init__(**params)
        self._mlx_models: dict[str, tuple] = {}  # model_id -> (model, tokenizer)
        if self._use_endpoint:
            # Override to use OpenAI-compatible wrapper
            self._instructor_wrapper = "openai"

    def _load_mlx_model(self, model_id: str) -> tuple:
        """Load and cache an MLX model. Duplicate loads are harmless but wasteful."""
        if model_id not in self._mlx_models:
            from mlx_lm import load
            self._mlx_models[model_id] = load(model_id)
        return self._mlx_models[model_id]

    def _messages_to_prompt(self, tokenizer, messages: list[Message]) -> str:
        """Convert chat messages to a prompt string using the tokenizer's chat template."""
        chat_messages = []
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, list):
                content = "\n".join(
                    item if isinstance(item, str) else item["text"]
                    for item in content
                    if isinstance(item, str) or (isinstance(item, dict) and item.get("type") == "text")
                )
            if not isinstance(content, str):
                content = str(content)
            chat_messages.append({"role": msg["role"], "content": content})
        template_kwargs = {"enable_thinking": self.enable_thinking, **self.chat_template_kwargs}
        return tokenizer.apply_chat_template(
            chat_messages, tokenize=False, add_generation_prompt=True,
            **template_kwargs,
        )

    def _make_sampler(self):
        """Create an MLX sampler from the configured temperature."""
        from mlx_lm.sample_utils import make_sampler
        if self.temperature is None:
            return make_sampler()
        return make_sampler(temp=self.temperature)

    def _create_chat_completion(self, messages: list[Message], **kwargs) -> Any:
        """Synchronous chat completion compatible with instructor's patch(create=...)."""
        from mlx_lm import generate as mlx_generate

        model_spec = kwargs.pop("model", "default")
        model_kwargs = self._get_model_kwargs(model_spec)
        model_id = model_kwargs["model"]
        model, tokenizer = self._load_mlx_model(model_id)

        max_tokens = kwargs.pop("max_tokens", self.max_tokens)
        prompt = self._messages_to_prompt(tokenizer, messages)
        sampler = self._make_sampler()

        text = mlx_generate(
            model, tokenizer, prompt=prompt,
            max_tokens=max_tokens, sampler=sampler, verbose=False,
        )

        msg = MessageModel(content=text, name=None, role="assistant")
        return Response(choices=[Choice(message=msg, delta=None, finish_reason="stop")])

    def _create_endpoint_client(self, async_client: bool = True):
        """Create an AsyncOpenAI client pointed at the mlx_lm.server endpoint."""
        cls = openai.AsyncOpenAI if async_client else openai.OpenAI
        return cls(base_url=self.endpoint, api_key="mlx")

    def _create_base_client(self, **kwargs) -> Any:
        if self._use_endpoint:
            return self._create_endpoint_client(async_client=True)
        return self

    def _create_instructor_client(self, base_client: Any, mode: Mode) -> Any:
        if self._use_endpoint:
            return instructor.from_openai(base_client, mode=mode)
        return patch(create=self._create_chat_completion, mode=mode)

    def _get_completion_method(self) -> Callable:
        if self._use_endpoint:
            return self._base_client.chat.completions.create
        return self._create_chat_completion

    @property
    def _client_kwargs(self) -> dict[str, Any]:
        return {**super()._client_kwargs, "max_tokens": self.max_tokens}

    @classmethod
    def warmup(cls, model_kwargs: dict | None):
        """Pre-download model weights from Hugging Face Hub."""
        from mlx_lm import load
        model_kwargs = model_kwargs or {}
        if "default" not in model_kwargs:
            model_kwargs["default"] = cls.model_kwargs["default"]
        for spec in model_kwargs.values():
            if isinstance(spec, dict) and "model" in spec:
                load(spec["model"])

    async def get_client(self, model_spec: str | dict, response_model: type[BaseModel] | None = None, **kwargs):
        model_kwargs = self._get_model_kwargs(model_spec)
        model_id = model_kwargs["model"]
        mode = kwargs.pop("mode", self.mode)

        if self._use_endpoint:
            # Server mode: use the OpenAI-compatible client
            if self._base_client is None:
                self._base_client = self._create_base_client()
        else:
            # In-process mode: ensure model is loaded
            await asyncio.to_thread(self._load_mlx_model, model_id)

        if response_model:
            if mode not in self._instructor_clients:
                base = self._base_client if self._use_endpoint else self
                self._instructor_clients[mode] = self._create_instructor_client(base, mode)
            client = self._instructor_clients[mode]
            if self._use_endpoint:
                return partial(client.chat.completions.create, model=model_id, **self._get_create_kwargs(response_model))
            return client

        if self._use_endpoint:
            return partial(self._base_client.chat.completions.create, model=model_id, **self._get_create_kwargs(response_model))
        return self._create_chat_completion

    async def run_client(self, model_spec: str | dict, messages: list[Message], **kwargs):
        self._log_messages(messages)
        response_model = kwargs.get("response_model")
        kwargs.pop("max_retries", None)
        client = await self.get_client(model_spec, **kwargs)

        if self._use_endpoint:
            # Server mode: async OpenAI client
            result = await client(messages=messages, **kwargs)
        # In-process mode: run synchronous mlx_lm in a thread
        elif response_model:
            result = await asyncio.to_thread(client, messages=messages, **kwargs)
        else:
            kwargs.pop("response_model", None)
            kwargs.pop("stream", None)
            result = await asyncio.to_thread(
                self._create_chat_completion, messages, model=model_spec, **kwargs
            )

        log_debug(f"LLM Response: \033[95m{truncate_string(str(result), max_length=10000)}\033[0m\n---")
        return result


class Groq(OpenAI):
    """
    An LLM implementation using the Groq cloud API.

    Groq provides an OpenAI-compatible endpoint, so this is a thin
    subclass of :class:`OpenAI` with Groq-specific defaults.

    Set the ``GROQ_API_KEY`` environment variable or pass ``api_key``
    directly.  The provider is auto-detected when ``GROQ_API_KEY`` is
    present, or can be selected explicitly with ``--provider groq``.
    """

    api_key_env_var: str = PROVIDER_ENV_VARS['groq']

    display_name = param.String(
        default="Groq", constant=True, doc="Display name for UI"
    )

    endpoint = param.String(
        default="https://api.groq.com/openai/v1",
        doc="The Groq API endpoint.",
    )

    # Groq validates tool-call arguments server side and rejects a mismatch
    # with an APIError before instructor can retry, which made chart specs
    # fail every attempt. json_schema output is validated client side instead.
    mode = param.Selector(default=Mode.JSON_SCHEMA)

    model_kwargs = param.Dict(default={
        "default": {"model": "openai/gpt-oss-120b"},
    })

    select_models = param.List(default=[
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "qwen/qwen3.8-27b",
    ], constant=True, doc="Available Groq models for selection dropdowns.")


class MessageModel(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str
    name: str | None


class Choice(BaseModel):

    delta: MessageModel | None

    message: MessageModel | None

    finish_reason: str | None


class Response(BaseModel):

    choices: list[Choice]


class WebLLM(Llm):
    """WebLLM implementation using panel_web_llm. Uses patch(create=...) like LlamaCpp."""

    display_name = param.String(default="WebLLM", constant=True)

    mode = param.Parameter(default=Mode.JSON_SCHEMA)

    model_kwargs = param.Dict({'default': {'model_slug': 'Qwen2.5-7B-Instruct-q4f16_1-MLC'}})

    select_models = param.List(default=[
        "Llama-3.2-3B-Instruct-q4f16_1-MLC",
        "Phi-3.5-mini-instruct-q4f16_1-MLC",
        "Qwen2.5-7B-Instruct-q4f16_1-MLC"
    ], constant=True)

    temperature = param.Number(default=0.4, bounds=(0, None), allow_None=True)

    # WebLLM doesn't use from_* wrapper - uses patch(create=...)
    _instructor_wrapper = None

    @property
    def _client_kwargs(self) -> dict[str, Any]:
        # WebLLM has never forwarded temperature through this path; the sampler
        # is configured on the panel_web_llm component itself.
        return {}

    def __init__(self, **params):
        from panel_web_llm import WebLLM as pnWebLLM
        self._llm = pnWebLLM()
        super().__init__(**params)

    def _create_base_client(self, **kwargs) -> Any:
        return self._llm

    def _create_instructor_client(self, base_client: Any, mode: Mode) -> Any:
        return patch(create=self._create_completion, mode=mode)

    async def _create_completion(self, messages, **kwargs):
        if kwargs.get('stream', False):
            async def generator():
                async for chunk in self._llm.create_completion(messages, **kwargs):
                    yield Response(choices=[
                        Choice(
                            delta=MessageModel(
                                content=chunk['delta']['content'],
                                role=chunk['delta']['role'],
                                name=None
                            ) if chunk['delta'] else None,
                            message=None,
                            finish_reason=chunk['finish_reason']
                        )
                    ])
        else:
            content, reason, role = "", "", ""
            async for chunk in self._llm.create_completion(messages, **kwargs):
                content = chunk['message']['content']
                role = chunk['message']['role']
                reason = chunk['finish_reason']
            msg = MessageModel(content=content, name=None, role=role)
            return Response(choices=[Choice(message=msg, delta=None, finish_reason=reason)])
        return generator()

    async def get_client(self, model_spec: str | dict, response_model: BaseModel | None = None, **kwargs):
        model_kwargs = self._get_model_kwargs(model_spec)
        mode = model_kwargs.pop("mode", self.mode)

        if not self._llm.loaded:
            self._llm.param.update(**{k: v for k, v in model_kwargs.items() if k in self._llm.param})
            self._llm.param.trigger('load_model')

        # Cache instructor client by mode
        if mode not in self._instructor_clients:
            self._instructor_clients[mode] = self._create_instructor_client(self._llm, mode)
        return self._instructor_clients[mode]

    def status(self):
        return pn.Row(self._status, self._llm)

    async def initialize(self, log_level: str):
        await asyncio.sleep(2)
        progress = self._llm.param.load_status.rx().get("progress", 0)*100
        self._status.name = pn.rx('Loading LLM {:.1f}%').format(progress)
        try:
            await self.invoke(
                messages=[{'role': 'user', 'content': 'Ready? Just "Y" or "N"'}],
                model_spec="ui",
            )
        except Exception as e:
            self._status.param.update(
                status="failed",
                name="LLM Not Connected",
                description='❌ '+(format_exception(e, limit=3) if log_level == 'DEBUG' else "Failed to connect to LLM"),
            )
            raise e
        else:
            self._status.param.update(status="success", name='LLM Ready')


class LiteLLM(Llm):
    """
    A LLM implementation using LiteLLM that supports multiple providers
    through a unified interface.

    LiteLLM allows you to call 100+ LLMs using the same OpenAI-compatible
    input/output format, including providers like OpenAI, Anthropic, Cohere,
    Hugging Face, Azure, Vertex AI, and more.
    """

    display_name = param.String(default="LiteLLM", constant=True)

    enable_caching = param.Boolean(default=False, doc="""
        Enable LiteLLM's built-in caching for repeated queries.""")

    fallback_models = param.List(default=[], doc="""
        List of fallback models to try if the primary model fails.
        Example: ["gpt-5.4-nano", "anthropic/claude-haiku-4-5", "gemini/gemini-3.8-flash"]""")

    litellm_params = param.Dict(default={}, doc="""
        Additional parameters to pass to litellm.acompletion().
        Examples: custom_llm_provider, api_base, api_version, etc.""")

    mode = param.Selector(default=Mode.TOOLS, objects=BASE_MODES)

    model_kwargs = param.Dict(default={
        "default": {"model": "gpt-5.4-mini"},
        "edit": {"model": "anthropic/claude-sonnet-4-6"},
        "sql": {"model": "gpt-5.4-mini"},
    }, doc="""
        Model configurations by type. LiteLLM supports model strings like:
        - OpenAI: "gpt-5.4-mini", "gpt-5.4-nano", "gpt-5.4"
        - Anthropic: "anthropic/claude-sonnet-4-6", "anthropic/claude-haiku-4-5"
        - Google: "gemini/gemini-3.8-flash", "gemini/gemini-3.1-flash-lite"
        - Mistral: "mistral/mistral-medium-latest", "mistral/mistral-small-latest"
        - And many more with format: "provider/model" or just "model" for defaults
    """)

    router_settings = param.Dict(default={}, doc="""
        Settings for LiteLLM Router for load balancing across multiple models.
        Example: {"routing_strategy": "least-busy", "num_retries": 3}""")

    select_models = param.List(default=[
        "gpt-5.4-mini",
        "gpt-5.4-nano",
        "gpt-5.4",
        "anthropic/claude-haiku-4-5",
        "anthropic/claude-sonnet-4-6",
        "gemini/gemini-3.8-flash",
        "gemini/gemini-3.1-flash-lite",
        "mistral/mistral-small-latest",
        "mistral/mistral-medium-latest",
    ], constant=True)

    temperature = param.Number(default=0.7, bounds=(0, 2), allow_None=True, constant=True)

    _supports_logfire = True
    _supports_stream = True
    _supports_model_stream = True
    _instructor_wrapper = "litellm"

    def __init__(self, **params):
        super().__init__(**params)
        self._router = None  # Lazy init
        if self.enable_caching:
            import litellm

            from litellm import Cache
            litellm.cache = Cache()
        if self.logfire_tags:
            self._logfire.instrument_litellm()

    def _get_router(self):
        """Get or create cached LiteLLM Router."""
        if self._router is None:
            from litellm import Router
            model_list = [
                {'model_name': key, 'litellm_params': config}
                for key, config in self.model_kwargs.items()
                if isinstance(config, dict) and 'model' in config
            ]
            router_kwargs = dict(self.router_settings)
            if self.fallback_models:
                router_kwargs['fallbacks'] = self.fallback_models
            self._router = Router(model_list=model_list, timeout=self.timeout, **router_kwargs)
            meter_method(self, self._router, "acompletion", "openai")
        return self._router

    @property
    def _client_kwargs(self):
        """Base kwargs for all LiteLLM calls."""
        return {**super()._client_kwargs, **self.litellm_params}

    def _create_base_client(self, **kwargs) -> Any:
        return self._get_router()

    def _create_instructor_client(self, base_client: Any, mode: Mode) -> Any:
        return instructor.from_litellm(base_client.acompletion, mode=mode)

    def _get_completion_method(self) -> Callable:
        return self._get_router().acompletion

    async def get_client(self, model_spec: str | dict, response_model: type[BaseModel] | None = None, **kwargs):
        model_kwargs = self._get_model_kwargs(model_spec)
        model = model_kwargs.pop("model")
        mode = model_kwargs.pop("mode", self.mode)

        if response_model:
            return self._get_cached_client(response_model, model=model, mode=mode, **model_kwargs)
        else:
            router = self._get_router()
            return partial(router.acompletion, model=model, **self._client_kwargs, **model_kwargs)

    @classmethod
    def _get_delta(cls, chunk) -> str:
        """Extract delta content from streaming chunks."""
        if hasattr(chunk, 'choices') and chunk.choices:
            choice = chunk.choices[0]
            if hasattr(choice, 'delta') and hasattr(choice.delta, 'content'):
                return choice.delta.content or ""
        return ""


class OpenRouter(OpenAI):
    """
    An LLM implementation using the OpenRouter API.

    OpenRouter provides an OpenAI-compatible endpoint that routes requests to
    models from multiple providers. Set the ``OPENROUTER_API_KEY`` environment
    variable or pass ``api_key`` directly. The provider is auto-detected when
    ``OPENROUTER_API_KEY`` is present, or can be selected explicitly with
    ``--provider openrouter``.
    """

    api_key_env_var: str = PROVIDER_ENV_VARS["openrouter"]

    display_name = param.String(
        default="OpenRouter",
        constant=True,
        doc="Display name for UI",
    )

    endpoint = param.String(
        default="https://openrouter.ai/api/v1",
        doc="The OpenRouter API endpoint.",
    )

    # OpenRouter rejects previous_response_id.
    stateless_responses = param.Boolean(default=True)

    model_kwargs = param.Dict(default={
        "default": {"model": "openai/gpt-6-luna"},
    })

    select_models = param.List(default=[
        "openai/gpt-6-luna",
        "openai/gpt-6-sol",
        "qwen/qwen3.8-flash",
        "qwen/qwen3.7-plus",
        "z-ai/glm-5.3-flash",
        "z-ai/glm-5.3-flashx",
        "deepseek/deepseek-v4.1-flash",
        "deepseek/deepseek-v4-pro-0813",
        "anthropic/claude-haiku-4.5",
        "google/gemini-3.8-flash",
    ], constant=True, doc="Available OpenRouter models for selection dropdowns.")

    def models(self) -> set[str]:
        """Return the set of available model identifiers from OpenRouter."""
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        response = requests.get(
            f"{self.endpoint.rstrip('/')}/models",
            headers=headers,
            timeout=5,
        )
        if response.status_code != 200:
            return set()

        return {
            model["id"]
            for model in response.json().get("data", [])
            if model.get("id")
        }


class OrcaRouter(OpenAI):
    """
    An LLM implementation using the OrcaRouter API.

    OrcaRouter provides an OpenAI-compatible endpoint that routes requests to
    models from multiple providers. Set the ``ORCAROUTER_API_KEY`` environment
    variable or pass ``api_key`` directly. The provider is auto-detected when
    ``ORCAROUTER_API_KEY`` is present, or can be selected explicitly with
    ``--provider orcarouter``.
    """

    api_key_env_var: str = PROVIDER_ENV_VARS["orcarouter"]

    display_name = param.String(
        default="OrcaRouter",
        constant=True,
        doc="Display name for UI",
    )

    endpoint = param.String(
        default="https://api.orcarouter.ai/v1",
        doc="The OrcaRouter API endpoint.",
    )

    model_kwargs = param.Dict(default={
        "default": {"model": "orcarouter/auto"},
    })

    select_models = param.List(default=[
        "orcarouter/auto",
        "orcarouter/free",
        "orcarouter/fusion",
        "orcarouter/fusion-mini",
        "orcarouter/fusion-flash",
        "openai/gpt-6.1-sol",
        "anthropic/claude-sonnet-5.5",
        "google/gemini-3.1-pro-preview",
        "deepseek/deepseek-v4.1-flash",
    ], constant=True, doc="Available OrcaRouter models for selection dropdowns.")

    def models(self) -> set[str]:
        """Return the set of available model identifiers from OrcaRouter."""
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        response = requests.get(
            f"{self.endpoint.rstrip('/')}/models",
            headers=headers,
            timeout=5,
        )
        if response.status_code != 200:
            return set()

        return {
            model["id"]
            for model in response.json().get("data", [])
            if model.get("id")
        }


class Kilo(OpenAI):
    """
    An LLM implementation using the Kilo API.

    Kilo provides an OpenAI-compatible endpoint that routes requests to
    models from multiple providers. Its free tier needs no account; for other
    models, set the ``KILO_API_KEY`` environment variable or pass ``api_key``
    directly. The provider is auto-detected when
    ``KILO_API_KEY`` is present, or can be selected explicitly with
    ``--provider kilo``.
    """

    api_key = param.String(default="anonymous", doc="""
        The Kilo API key. The free tier accepts any placeholder value.""")

    api_key_env_var: str = PROVIDER_ENV_VARS["kilo"]

    display_name = param.String(
        default="Kilo",
        constant=True,
        doc="Display name for UI",
    )

    endpoint = param.String(
        default="https://api.kilo.ai/api/gateway",
        doc="The Kilo API endpoint.",
    )

    model_kwargs = param.Dict(default={
        "default": {"model": "kilo-auto/free"},
    })

    select_models = param.List(default=[
        "kilo-auto/free",
        "kilo-auto/balanced",
        "kilo-auto/efficient",
        "kilo-auto/frontier",
    ], constant=True, doc="Available Kilo models for selection dropdowns.")

    def __init__(self, **params):
        super().__init__(**params)
        # Some free models drop every newline from the string arguments of a
        # tool call, so the keyless free tier asks for JSON in plain text
        if "mode" not in params and self.api_key == "anonymous":
            self.mode = Mode.MD_JSON

    def models(self) -> set[str]:
        """Return the set of available model identifiers from Kilo."""
        return {model_json["id"] for model_json in requests.get("https://api.kilo.ai/api/gateway/models").json()["data"]}

    async def run_client(self, model_spec: str | dict, messages: list[Message] | list[dict[str, Any]], **kwargs):
        try:
            return await super().run_client(model_spec, messages, **kwargs)
        except Exception as e:
            error = find_bad_request(e)
            # kilo-auto/free routes to models whose upstream provider rejects a
            # forced tool call or response_format with a 400. JSON asked for in
            # plain text needs neither, so switch for the rest of the session.
            if error is None or self.mode is Mode.MD_JSON or not KILO_STRUCTURED_REJECTION.search(str(error)):
                raise
            log_debug(f"Kilo's upstream rejected a structured request; switching to {Mode.MD_JSON.name}")
            self.mode = Mode.MD_JSON
            return await super().run_client(model_spec, messages, **kwargs)
