"""
Record a real LLM's answers once and replay them in CI, so tests of code
built on lumen.notebook run fast, offline and the same every time.

    from lumen.notebook.testing import cassette

    def test_heaviest_species():
        with cassette("tests/cassettes/heaviest.json") as llm:
            answer = source.ask("Which species is heaviest?", llm=llm, returns=str)
        assert answer.result == "Gentoo"

The cassette replays by default. With LUMEN_AI_RECORD=1 set it records
with the LLM given, or the one lumen.notebook would pick, and writes the file.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import os
import re

from collections import defaultdict
from collections.abc import Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from panel_agents.adapters.model_trace import fingerprint
from pydantic_ai.messages import (
    ModelMessage, ModelMessagesTypeAdapter, ModelResponse, UserPromptPart,
)
from pydantic_ai.models import (
    CompletedStreamedResponse, Model, ModelRequestParameters,
)
from pydantic_ai.models.test import TestModel
from pydantic_ai.models.wrapper import WrapperModel

if TYPE_CHECKING:
    from ..ai.llm import Llm

CASSETTE_VERSION = 3

# What changes from run to run without changing the question: the counter
# param gives unnamed objects (MetadataLookup00348, or MetadataLookup100348
# past 99999 objects), UUIDs and addresses. Only a class-style name takes the
# counter, so data such as CA94110 or id_10234 is left alone.
_VOLATILE = [
    (re.compile(r"\b([A-Z][a-z]+(?:[A-Z][a-z]*)*)\d{5,}\b"), r"\1#"),
    (re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"), "<uuid>"),
    (re.compile(r"\b0x[0-9a-f]{6,}\b"), "0x#"),
]


class MissingRecording(LookupError):
    """A replayed call that the cassette has no response for."""


def _normalize(text: str) -> str:
    for pattern, replacement in _VOLATILE:
        text = pattern.sub(replacement, text)
    return text


def _key(messages: list[ModelMessage], params: ModelRequestParameters) -> str:
    """Match prompts, tool calls and results, instructions and the requested output schema."""
    history = ModelMessagesTypeAdapter.dump_python(messages, mode="json")
    parts = [
        [{k: v for k, v in part.items() if k not in ("timestamp", "tool_call_id", "id")} for part in m["parts"]]
        for m in history
    ]
    outputs = [(t.name, t.parameters_json_schema) for t in params.output_tools]
    payload = json.dumps([parts, fingerprint(params, messages), outputs], sort_keys=True)
    return hashlib.sha256(_normalize(payload).encode()).hexdigest()


def _prompt(messages: list[ModelMessage]) -> str:
    for message in reversed(messages):
        for part in message.parts:
            if isinstance(part, UserPromptPart):
                return _normalize(str(part.content))[:500]
    return ""


def _load(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"version": CASSETTE_VERSION, "calls": {}}
    cassette = json.loads(path.read_text(encoding="utf-8"))
    if cassette.get("version") != CASSETTE_VERSION:
        raise ValueError(f"{path} was recorded by another version of lumen.notebook.testing; record it again.")
    return cassette


class _CassetteModel(WrapperModel):
    """Bypass the answer cache so playback and recording see the same calls."""


def uses_cassette(model: Model) -> bool:
    """
    Whether a cassette records or plays back model's calls anywhere in its
    chain: wrapped by any WrapperModel, or one of a FallbackModel's models.
    """
    pending, seen = [model], set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, _CassetteModel):
            return True
        if isinstance(current, WrapperModel):
            pending.append(current.wrapped)
        pending.extend(getattr(current, "models", None) or ())
    return False


class _RecordingModel(_CassetteModel):
    def __init__(self, model: Model, calls: dict, preview: bool):
        from ..agent.headless import streamable

        super().__init__(streamable(model))
        self.calls = calls
        self.preview = preview

    def _save(self, key: str, prompt: str, response: ModelResponse):
        call = self.calls.setdefault(key, {"prompt": prompt if self.preview else "", "responses": []})
        # Exclude provider metadata and run ids. Only the response is needed to play a request back.
        data, = ModelMessagesTypeAdapter.dump_python([response], mode="json")
        call["responses"].append({k: data[k] for k in ("kind", "parts", "model_name", "usage", "finish_reason")})

    async def request(self, messages, model_settings, model_request_parameters):
        key = _key(messages, model_request_parameters)
        response = await super().request(messages, model_settings, model_request_parameters)
        self._save(key, _prompt(messages), response)
        return response

    @asynccontextmanager
    async def request_stream(self, messages, model_settings, model_request_parameters, run_context=None):
        key = _key(messages, model_request_parameters)
        async with super().request_stream(messages, model_settings, model_request_parameters, run_context) as stream:
            yield stream
            self._save(key, _prompt(messages), stream.get())


@contextmanager
def record(llm: Llm | Model | str | None, path: str | Path, *, append: bool = False, preview: bool = True) -> Iterator[Model]:
    """
    Yield a model that records calls, replacing the file on successful exit.
    With append, keep earlier calls too. Responses and the first 500 characters
    of each prompt can contain data. Use preview=False to omit prompt text.
    """
    from .answer import _answer_model

    path = Path(path)
    data = _load(path) if append else {"version": CASSETTE_VERSION, "calls": {}}
    yield _RecordingModel(_answer_model(llm), data["calls"], preview)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")


class ReplayModel(_CassetteModel):
    """An offline model that plays repeated requests back in recorded order."""

    def __init__(self, path: str | Path):
        super().__init__(TestModel())
        self.path = Path(path)
        self._calls = _load(self.path)["calls"]
        self._used: defaultdict[str, int] = defaultdict(int)

    async def request(self, messages, model_settings, model_request_parameters) -> ModelResponse:
        key = _key(messages, model_request_parameters)
        call = self._calls.get(key)
        if call is None or self._used[key] >= len(call["responses"]):
            prompts = [c["prompt"] for c in self._calls.values() if c["prompt"]]
            closest = difflib.get_close_matches(_prompt(messages), prompts, n=1, cutoff=0)
            hint = f"\n\nThe closest recorded call asked:\n{closest[0]}" if closest else ""
            raise MissingRecording(
                f"No recorded response for this call in {self.path}; record again with LUMEN_AI_RECORD=1. "
                f"It asked:\n{_prompt(messages)}{hint}"
            )
        response = call["responses"][self._used[key]]
        self._used[key] += 1
        return ModelMessagesTypeAdapter.validate_python([response])[0]

    @asynccontextmanager
    async def request_stream(self, messages, model_settings, model_request_parameters, run_context=None):
        response = await self.request(messages, model_settings, model_request_parameters)
        yield CompletedStreamedResponse(response, model_request_parameters=model_request_parameters, replay_events=True)


@contextmanager
def cassette(path: str | Path, llm: Llm | Model | str | None = None, *, preview: bool = True) -> Iterator[Model]:
    """Replay offline, or record with the given or configured model if LUMEN_AI_RECORD=1."""
    if os.environ.get("LUMEN_AI_RECORD", "").lower() in ("1", "true"):
        with record(llm, path, preview=preview) as recording:
            yield recording
    else:
        yield ReplayModel(path)
