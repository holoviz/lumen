"""Models served by a local Ollama server, e.g. ``"ollama:gpt-oss:20b"``."""
from __future__ import annotations

import json
import os
import re

from collections.abc import AsyncIterator
from typing import Any

try:
    # pydantic-ai's OpenAI-compatible providers take an httpx2 client and deprecate httpx ones.
    import httpx2 as httpx
except ImportError:
    import httpx

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import UserError

OLLAMA_ENDPOINT = "http://127.0.0.1:11434/v1"

# The assistant's requests take 8,000 to 11,000 tokens and a reasoning answer up to
# REASONING_MAX_TOKENS more, while Ollama gives a model 4,096 tokens on a GPU with less than
# 24 GB and silently cuts a longer prompt, instructions and tools first.
MIN_CONTEXT = 16384


def ollama_endpoint(base_url: str | None = None) -> str:
    """The OpenAI-compatible URL of an Ollama server: ``base_url``, ``$OLLAMA_BASE_URL`` or the local default."""
    base = (base_url or os.environ.get("OLLAMA_BASE_URL") or OLLAMA_ENDPOINT).rstrip("/")
    return base if base.endswith("/v1") else f"{base}/v1"


# How Ollama refuses a response whose tool call arguments are not valid JSON, e.g. gpt-oss
# leaving off the closing brace: as the last event of a stream, or as an HTTP error.
TOOL_CALL_ERROR = re.compile(r"error parsing tool call: raw='(?P<raw>.*)', err=", re.DOTALL)


def _top_level_keys(raw: str) -> set[str]:
    """The keys of the outermost object of JSON text ``raw``, which may be cut off or malformed."""
    keys, depth, i = set(), 0, 0
    while i < len(raw):
        char = raw[i]
        if char == '"':
            end = i + 1
            while end < len(raw) and raw[end] != '"':
                end += 2 if raw[end] == "\\" else 1
            if depth == 1 and raw[end + 1:].lstrip().startswith(":"):
                keys.add(raw[i + 1:end])
            i = end + 1
            continue
        if char in "{[":
            depth += 1
        elif char in "}]":
            depth -= 1
        i += 1
    return keys


def malformed_call(message: str, tools: dict[str, set[str]]) -> tuple[str, str] | None:
    """
    The tool and raw arguments of the call an Ollama error ``message`` says
    it could not parse, if they name one of ``tools`` (each tool's parameter
    names): Ollama leaves the tool's name out, so it is the one tool whose
    parameters take every key of the arguments, or, of several, the one with
    the fewest parameters besides.
    """
    found = TOOL_CALL_ERROR.search(message)
    if found is None:
        return None
    raw = found["raw"]
    keys = _top_level_keys(raw)
    fits = sorted((len(params - keys), name) for name, params in tools.items() if keys and keys <= params)
    if not fits or (len(fits) > 1 and fits[0][0] == fits[1][0]):
        return None
    return fits[0][1], raw


def _tool_call(name: str, raw: str, index: int) -> dict[str, Any]:
    return {"index": index, "id": f"call_malformed_{index}", "type": "function",
            "function": {"name": name, "arguments": raw}}


class _RepairedStream(httpx.AsyncByteStream):
    """An Ollama event stream with an unparsable tool call's error event replaced by the call itself."""

    def __init__(self, stream: httpx.AsyncByteStream, tools: dict[str, set[str]], model: str):
        self.stream, self.tools, self.model = stream, tools, model
        self.calls = 0

    def _event(self, event: bytes) -> bytes:
        if not event.startswith(b"data: {"):
            return event
        try:
            data = json.loads(event[6:])
        except ValueError:
            return event
        error = data.get("error")
        message = error.get("message") if isinstance(error, dict) else error
        if not isinstance(message, str):
            for choice in data.get("choices") or []:
                calls = (choice.get("delta") or {}).get("tool_calls") or []
                self.calls = max([self.calls, *(call.get("index", 0) + 1 for call in calls)])
            return event
        if (call := malformed_call(message, self.tools)) is None:
            return event
        chunk = {"id": "malformed", "object": "chat.completion.chunk", "created": 0, "model": self.model,
                 "choices": [{"index": 0, "finish_reason": "tool_calls",
                              "delta": {"role": "assistant", "tool_calls": [_tool_call(*call, self.calls)]}}]}
        return f"data: {json.dumps(chunk)}\n\ndata: [DONE]".encode()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        buffer = b""
        async for chunk in self.stream:
            buffer += chunk
            while b"\n\n" in buffer:
                event, buffer = buffer.split(b"\n\n", 1)
                yield self._event(event) + b"\n\n"
        if buffer:
            yield self._event(buffer)

    async def aclose(self):
        await self.stream.aclose()


class OllamaTransport(httpx.AsyncBaseTransport):
    """
    Hands a tool call Ollama could not parse on to pydantic-ai, which asks
    the model to fix its arguments, instead of the error Ollama answers with,
    which would end the run. Ollama reports it at the end of a stream, after
    the model's text or reasoning has been shown, where pydantic-ai can no
    longer retry the request.
    """

    def __init__(self, transport: httpx.AsyncBaseTransport | None = None):
        self.transport = transport or httpx.AsyncHTTPTransport()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        response = await self.transport.handle_async_request(request)
        if request.method != "POST" or not request.url.path.endswith("/chat/completions"):
            return response
        try:
            body = json.loads(request.content)
            tools = {tool["function"]["name"]: set((tool["function"].get("parameters") or {}).get("properties") or ())
                     for tool in body.get("tools") or []}
        except (ValueError, KeyError, TypeError, AttributeError):
            return response
        if not tools or response.headers.get("content-encoding"):
            return response
        headers = [(k, v) for k, v in response.headers.multi_items() if k.lower() != "content-length"]
        if response.status_code >= 400:
            content = await response.aread()
            await response.aclose()
            try:
                error = json.loads(content).get("error")
            except (ValueError, AttributeError):
                error = None
            message = error.get("message") if isinstance(error, dict) else error
            call = malformed_call(message, tools) if isinstance(message, str) else None
            if call is None:
                return httpx.Response(response.status_code, headers=headers, content=content,
                                      extensions=response.extensions)
            model = body.get("model", "")
            if body.get("stream"):
                error_event = f"data: {json.dumps({'error': {'message': message}})}\n\n".encode()
                stream = _RepairedStream(httpx.ByteStream(error_event), tools, model)
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream,
                                      extensions=response.extensions)
            completion = {"id": "malformed", "object": "chat.completion", "created": 0, "model": model,
                          "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                              "role": "assistant", "content": None, "tool_calls": [_tool_call(*call, 0)]}}]}
            return httpx.Response(200, json=completion, extensions=response.extensions)
        if "text/event-stream" not in response.headers.get("content-type", ""):
            return response
        return httpx.Response(response.status_code, headers=headers, extensions=response.extensions,
                              stream=_RepairedStream(response.stream, tools, body.get("model", "")))

    async def aclose(self):
        await self.transport.aclose()


def ollama_model(name: str, *, base_url: str | None = None, api_key: str | None = None) -> Any:
    """
    A pydantic-ai chat model for Ollama model ``name``, e.g.
    ``"gpt-oss:20b"``, on the server at ``ollama_endpoint(base_url)``, whose
    tool calls Ollama cannot parse go back to the model (see ``OllamaTransport``).
    """
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.ollama import OllamaProvider

    client = httpx.AsyncClient(transport=OllamaTransport(), timeout=httpx.Timeout(600, connect=10))
    provider = OllamaProvider(base_url=ollama_endpoint(base_url), api_key=api_key, http_client=client)
    return OpenAIChatModel(name, provider=provider)


def resolve_model(model: Any) -> Any:
    """
    ``model``, with an ``"ollama:<name>"`` id made into an ``ollama_model``
    on the server at ``$OLLAMA_BASE_URL`` or the local default, where
    pydantic-ai needs ``$OLLAMA_BASE_URL`` set. Other ids and model objects
    are returned as they are.
    """
    if isinstance(model, str):
        provider, sep, name = model.partition(":")
        if sep and provider == "ollama" and name:
            return ollama_model(name)
    return model


TOO_SMALL = (
    "The Ollama server runs {model} with a context of {context:,} tokens, too small for the assistant, "
    "which needs {needed:,}: Ollama cuts a longer prompt without saying so. Restart it with "
    "OLLAMA_CONTEXT_LENGTH={needed} or more, or give the model a larger num_ctx in a Modelfile."
)

# The context each Ollama model was loaded with, by server and model, once known.
CONTEXTS: dict[tuple[str, str], int] = {}


def _ollama_name(name: str) -> str:
    return name if ":" in name else f"{name}:latest"


async def loaded_context(base_url: str, name: str) -> int | None:
    """The context length Ollama loaded model ``name`` with, from its ``/api/ps``; None if it is not loaded or the server does not say."""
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
