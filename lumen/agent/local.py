"""Models served by a local Ollama server, e.g. ``"ollama:gpt-oss:20b"``."""
from __future__ import annotations

import os
import re

from typing import Any

from pydantic_ai import ModelRetry
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import ModelAPIError

OLLAMA_ENDPOINT = "http://127.0.0.1:11434/v1"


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
