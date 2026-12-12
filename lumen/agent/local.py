"""Models served by a local Ollama server, e.g. ``"ollama:gpt-oss:20b"``."""
from __future__ import annotations

import os
import re

from typing import Any

from pydantic_ai import ModelRetry
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import ModelAPIError, UserError

OLLAMA_ENDPOINT = "http://127.0.0.1:11434/v1"

# The assistant's requests take 8,000 to 11,000 tokens and a reasoning answer up to
# REASONING_MAX_TOKENS more, while Ollama gives a model 4,096 tokens on a GPU with less than
# 24 GB and silently cuts a longer prompt, instructions and tools first.
MIN_CONTEXT = 16384


def ollama_endpoint(base_url: str | None = None) -> str:
    """The OpenAI-compatible URL of an Ollama server: ``base_url``, ``$OLLAMA_BASE_URL`` or the local default."""
    base = (base_url or os.environ.get("OLLAMA_BASE_URL") or OLLAMA_ENDPOINT).rstrip("/")
    return base if base.endswith("/v1") else f"{base}/v1"


def ollama_model(name: str, *, base_url: str | None = None, api_key: str | None = None) -> Any:
    """A pydantic-ai chat model for Ollama model ``name``, e.g. ``"gpt-oss:20b"``, on the server at ``ollama_endpoint(base_url)``."""
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.ollama import OllamaProvider

    return OpenAIChatModel(name, provider=OllamaProvider(base_url=ollama_endpoint(base_url), api_key=api_key))


def resolve_model(model: Any) -> Any:
    """
    ``model``, with an ``"ollama:<name>"`` id made into a model on the local
    Ollama server, which pydantic-ai only finds with ``$OLLAMA_BASE_URL``
    set. Other ids and model objects are returned as they are.
    """
    if isinstance(model, str):
        provider, sep, name = model.partition(":")
        if sep and provider == "ollama" and name:
            return ollama_model(name)
    return model


# How Ollama refuses a response whose tool call arguments are not valid JSON, e.g. gpt-oss
# leaving off the closing brace: as an error event in the stream, or an HTTP error.
TOOL_CALL_ERROR = re.compile(r"error parsing tool call: raw='(?P<raw>.*)', err=(?P<err>[^'\n]*)", re.DOTALL)

MALFORMED_TOOL_CALL = (
    "Your last tool call was not valid JSON ({err}), so it did not run:\n{raw}\n"
    "Make the call again with complete, valid JSON arguments."
)


class MalformedToolCall(AbstractCapability[Any]):
    """
    Asks the model again when its server refused a response because a tool
    call's arguments were not valid JSON, as Ollama does, rather than ending
    the run: the model sees the arguments it sent and the parse error. A
    malformed call a server hands on is retried by pydantic-ai already.
    """

    async def on_model_request_error(self, ctx, *, request_context, error):
        if isinstance(error, ModelAPIError):
            body = getattr(error, "body", None)
            text = body.get("message") if isinstance(body, dict) else None
            found = TOOL_CALL_ERROR.search(text if isinstance(text, str) else str(error))
            if found:
                raise ModelRetry(MALFORMED_TOOL_CALL.format(err=found["err"].strip(), raw=found["raw"][:2000]))
        raise error


TOO_SMALL = (
    "The Ollama server runs {model} with a context of {context:,} tokens, too small for the assistant, "
    "whose requests take up to {needed:,}: Ollama cuts a longer prompt without saying so. Restart it with "
    "OLLAMA_CONTEXT_LENGTH={needed} or more, or give the model a larger num_ctx in a Modelfile."
)

# The context each Ollama model was loaded with, by server and model, once known.
CONTEXTS: dict[tuple[str, str], int] = {}


def _ollama_name(name: str) -> str:
    return name if ":" in name else f"{name}:latest"


async def loaded_context(base_url: str, name: str) -> int | None:
    """The context length Ollama loaded model ``name`` with, from its ``/api/ps``; None if it is not loaded or the server does not say."""
    import httpx

    base = base_url.rstrip("/").removesuffix("/v1")
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            loaded = (await client.get(f"{base}/api/ps")).json().get("models") or []
    except (httpx.HTTPError, ValueError):
        return None
    name = _ollama_name(name)
    for entry in loaded:
        if name in (entry.get("name"), entry.get("model")) and entry.get("context_length"):
            return int(entry["context_length"])
    return None


class OllamaContext(AbstractCapability[Any]):
    """
    Ends a run on an Ollama model loaded with a context below ``needed``
    tokens, with how to raise it, since Ollama would otherwise cut the
    assistant's prompt and the model answer without its instructions or
    tools. The context is read from the server once per model, after the
    first response, when the model is loaded.
    """

    def __init__(self, needed: int = MIN_CONTEXT):
        self.needed = needed

    async def after_model_request(self, ctx, *, request_context, response):
        model = request_context.model
        if getattr(model, "system", None) != "ollama":
            return response
        key = (str(model.base_url), model.model_name)
        if key not in CONTEXTS:
            context = await loaded_context(*key)
            if context is None:
                return response
            CONTEXTS[key] = context
        if CONTEXTS[key] < self.needed:
            raise UserError(TOO_SMALL.format(model=model.model_name, context=CONTEXTS[key], needed=self.needed))
        return response
