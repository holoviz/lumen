"""The agent as a subject of Lumen's eval harness, scored on what it leaves on the dashboard."""
from __future__ import annotations

import asyncio
import functools
import hashlib
import json
import os
import re

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from pydantic_ai.messages import (
    ModelMessagesTypeAdapter, ModelResponse, TextPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ..data.catalog import DocumentChunk
from ..documents import DocumentLibrary
from ..documents.evals import (
    PDF, Reference, fixture_library, references,
)
from ..documents.text import TextLibrary
from ..evals.cases import Inputs
from ..evals.pricing import Usage, aggregate, total_usage
from ..evals.results import (
    MAX_ANSWER_LENGTH, MAX_ROWS, MAX_TOOL_RESULT_LENGTH, Output, Turn,
    TurnArtifacts,
)
from ..evals.subjects import register_subject
from ..sources.base import Source
from ..sources.duckdb import DuckDBSource
from ..usage import ToolCall
from ..util import as_pandas
from . import _graph
from .assistant import (
    MODEL_SETTINGS, OTHER_MODEL_SETTINGS, create_agent, model_settings_for,
)
from .headless import (
    AgentSession, DocumentAgentSession, TurnResult, answer_nodes, read_turn,
    response_tokens, tool_calls as _tool_calls,
)
from .local import ollama_model

# Name of the SQL node a case's pre-seeded query is placed as.
SEEDED_QUERY = "result"

TRACES_ENV = "LUMEN_AGENT_TRACES"

PROVIDERS = ("openai", "openrouter", "ollama")

OPENROUTER_ENDPOINT = "https://openrouter.ai/api/v1"


def split_model(model: str, provider: str | None = None) -> tuple[str, str]:
    """
    The provider and model name of ``model``: a ``"provider:name"`` id such as
    ``"ollama:gpt-oss:20b"`` names its provider, else ``provider`` (OpenRouter
    by default) serves the name as given, e.g. ``"openai/gpt-6-luna"``.
    """
    prefix, sep, name = model.partition(":")
    if sep and prefix in PROVIDERS and name:
        return prefix, name
    return provider or "openrouter", model


def build_model(model: str, *, provider: str = "openai", api_key: str | None = None, api: str | None = None,
                base_url: str | None = None) -> Any:
    """
    A pydantic-ai model for the harness's model options: OpenAI,
    OpenRouter's OpenAI-compatible endpoint or a local Ollama server. On
    OpenRouter's chat completions it is an ``OpenRouterModel``, as an
    ``openrouter:`` model picked in the app is, so it gets the same settings:
    the cache breakpoints an Anthropic model needs, and reasoning at its
    lowest effort on a model that cannot turn it off. An Ollama model goes
    through pydantic-ai's ``OllamaProvider``, as an ``ollama:`` model picked
    in the app does, at ``base_url`` (see ``ollama_endpoint``).
    """
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
    from pydantic_ai.providers.openai import OpenAIProvider

    if provider == "ollama":
        return ollama_model(model, base_url=base_url, api_key=api_key)
    if provider == "openrouter" and (api or "chat_completions") == "chat_completions":
        from pydantic_ai.models.openrouter import OpenRouterModel
        from pydantic_ai.providers.openrouter import OpenRouterProvider

        return OpenRouterModel(model, provider=OpenRouterProvider(api_key=api_key))
    if provider == "openrouter":
        provider_ = OpenAIProvider(base_url=OPENROUTER_ENDPOINT, api_key=api_key)
        api = api or "chat_completions"
    elif provider == "openai":
        provider_ = OpenAIProvider(api_key=api_key)
        api = api or "responses"
    else:
        raise ValueError(f"Unknown provider {provider!r}")
    cls = OpenAIResponsesModel if api == "responses" else OpenAIChatModel
    return cls(model, provider=provider_)


def usage(responses: list[ModelResponse], first: bool = False) -> Usage | None:
    """
    Tokens and cost of ``responses``, one request record each as the app
    records them, priced by the eval pricing policy; ``first`` if they start
    the case, whose first request ``cold_cost_usd`` prices uncached.
    """
    return aggregate([response_tokens(response) for response in responses], first)


def tool_calls(messages: list[Any], returned: dict[str, str] | None = None) -> list[ToolCall]:
    """Each tool call of ``messages`` with its result cut to ``MAX_TOOL_RESULT_LENGTH``, see ``headless.tool_calls``."""
    return _tool_calls(messages, returned, limit=MAX_TOOL_RESULT_LENGTH)


def chart_summary(specs: list[dict[str, Any]]) -> tuple[list[str], list[dict[str, dict[str, Any]]]]:
    """Marks and encodings of the layers of Vega-Lite specs, as ``Turn.chart_marks`` and ``Turn.chart_encodings``."""
    marks, encodings = [], []
    for spec in specs:
        for layer in spec.get("layer", [spec]) if isinstance(spec, dict) else []:
            mark = layer.get("mark") if isinstance(layer, dict) else None
            if isinstance(mark, dict):
                mark = mark.get("type")
            if isinstance(mark, str):
                marks.append(mark)
            encoding = layer.get("encoding", {}) if isinstance(layer, dict) else {}
            encodings.append({
                channel: {key: value for key, value in definition.items() if key in ("field", "type", "aggregate", "timeUnit")}
                for channel, definition in encoding.items() if isinstance(definition, dict)
            })
    return marks, encodings


def result_rows(frame: Any) -> tuple[list[str], list[list[Any]], int]:
    """Columns, the first ``MAX_ROWS`` rows as JSON values and the row count of a result."""
    frame = as_pandas(frame)
    return (list(frame.columns.map(str)), json.loads(frame.head(MAX_ROWS).to_json(orient="values", date_format="iso")),
            len(frame))


def reads(ops: Any, node: str | None, answers: list[str | None]) -> list[int]:
    """
    The earlier turns whose answer nodes ``answers`` (by turn) the SQL node
    ``node`` reads through SQL-to-SQL edges, directly or through SQL nodes
    that answer no turn.
    """
    found, queue, seen = set(), [node] if node else [], set()
    while queue:
        current = queue.pop()
        for upstream in _graph.feeding_all(ops, f"{current}.source"):
            if not upstream.endswith(".result"):
                continue
            name = upstream.rsplit(".", 1)[0]
            if name in seen:
                continue
            seen.add(name)
            if name in answers:
                found.add(answers.index(name))
            else:
                queue.append(name)
    return sorted(found)


def final_rows(ops: Any, answers: list[str | None]) -> list[list[list[Any]] | None]:
    """Each turn's answer read again from the dashboard; None for a turn without one or whose node is gone."""
    rows = []
    for node in answers:
        try:
            frame = _graph.output(ops, node, "data") if node in _graph.nodes(ops) else None
        except Exception:
            frame = None
        rows.append(result_rows(frame)[1] if frame is not None else None)
    return rows


@dataclass
class DocumentSnapshot(Turn):
    references: list[Reference] = field(default_factory=list)


def snapshot(session: AgentSession | DocumentAgentSession, turn: TurnResult, turn_usage: Usage | None = None, *,
             refs: list[Reference] | None = None, document_count: int = 0) -> Turn:
    """
    Read dashboard outcomes or the verified references and redacted steps of
    a document turn; ``turn_usage`` is the turn's ``usage`` of its responses.
    """
    answer = turn.output[:MAX_ANSWER_LENGTH] if turn.output is not None else None
    if refs is not None:
        calls = tool_calls(turn.responses, turn.tool_results)
        listed = any(call.name == 'list_documents' and call.result == 'ok' for call in calls)
        return DocumentSnapshot(
            prompt=turn.prompt, status='error' if turn.error else 'success', answer=answer,
            actors=[], task_statuses=[], sql=None, columns=None, rows=None, row_count=None, view_types=[],
            usage=turn_usage, tool_calls=calls, references=refs,
            listing=f'{document_count} documents' if listed else None, document_summary=answer if refs else None,
        )
    reading = read_turn(session, turn)
    columns = rows = row_count = None
    if reading.frame is not None:
        columns, rows, row_count = result_rows(reading.frame)
    marks, encodings = chart_summary(reading.specs)
    calls = tool_calls(turn.messages, turn.tool_results)
    listing = next((call.result for call in reversed(calls) if call.name == "list_tables"), None)
    return Turn(
        prompt=turn.prompt, status="error" if turn.error else "success", answer=answer,
        actors=[], task_statuses=[], sql=reading.sql, columns=columns, rows=rows, row_count=row_count,
        view_types=[], usage=turn_usage, listing=listing, chart_marks=marks,
        chart_encodings=encodings, tool_calls=calls, task_errors=reading.errors,
    )


def _reference_source(gridded: bool = False) -> Source:
    if gridded:
        import numpy as np
        import xarray as xr

        from ..sources.xarray_sql import XArraySQLSource

        dataset = xr.Dataset({"v": (("y", "x"), np.zeros((2, 2)))}, coords={"y": [0.0, 1.0], "x": [0.0, 1.0]})
        return XArraySQLSource.from_dataset(dataset, sql_engine="duckdb")
    return DuckDBSource(uri=":memory:", tables={"t": "SELECT 1 AS x"})


@functools.cache
def agent_fingerprint(instructions: str = "", dashboard_tools: str = "data", gridded: bool = False) -> str:
    """
    The hash of the instructions and tool schemas the agent offers, as
    ``AgentRunner`` stamps it on every response it records. Neither depends
    on the data, only on whether the app has a ``gridded`` source, which
    adds add_grid and its guidance: the tools are the same with or without
    metrics (add_metric refuses in an app without them), so it is the same
    for every other source and every recorded session; extra ``instructions``,
    e.g. a suite's, are part of it, and so is the set of ``dashboard_tools``
    given to ``create_agent``. It is computed from the first request of
    a run on a model that only captures it, in a thread of its own so it can
    be called from a running event loop.
    """
    from panel_agents.adapters.model_trace import fingerprint

    captured = {}

    def capture(messages, info: AgentInfo) -> ModelResponse:
        captured["params"] = info.model_request_parameters
        return ModelResponse(parts=[TextPart("ok")])

    async def run():
        model = FunctionModel(capture)
        agent = create_agent(model, instructions=instructions or None, dashboard_tools=dashboard_tools)
        session = AgentSession(_reference_source(gridded), model, agent=agent)
        try:
            await session.ask("")
        finally:
            session.close()

    with ThreadPoolExecutor(1) as pool:
        pool.submit(asyncio.run, run()).result()
    return fingerprint(captured["params"])


@register_subject("flowdash")
class FlowDashSubject:
    """
    One pydantic-ai agent building a FlowDash dashboard of Lumen nodes. Every
    prompt of a case runs through the same agent, conversation and dashboard,
    whatever ``inputs.agents`` names; a pre-seeded ``inputs.query`` is placed
    as a SQL node named ``result`` first. Each turn reports the earlier
    turns whose answers its answer reads, and after the last turn every
    answer is read again, for ``turn_reads`` and ``stable_turns``.

    Pass ``model``, e.g. a ``FunctionModel``, or ``cassette``, the path of a
    recorded model trace, to run offline. ``model_settings`` replaces the
    agent's default model settings, ``model_settings_for`` each model;
    ``settings`` records the ones the model ``build_model`` gave gets.
    ``traces`` is a directory each case's model trace is written to, by default ``$LUMEN_AGENT_TRACES`` if set, so
    the CLI and its BIRD workers can record them too. The suite instructions
    given to ``build_model`` are appended to the agent's. ``fingerprint`` is
    the stamp of runs without them, since it may not depend on
    ``build_model``; the harness combines it with the suite instructions.
    ``metrics`` gives the metrics of a case's fixture, e.g. from its
    project file, or None for none. Nonempty document fixtures use a private
    read-only session with an offline FunctionModel (including replay). They
    never bind the SQL source, record traces or return raw artifacts.
    """

    name: ClassVar[str]
    supports_architecture = False

    def __init__(self, model: Any = None, cassette: str | os.PathLike | None = None,
                 traces: str | os.PathLike | None = None, model_settings: dict[str, Any] | None = None,
                 metrics: Callable[[Inputs], Any] | None = None):
        self.model = model
        self.metrics = metrics
        self.model_settings = None if model_settings is None else dict(model_settings)
        self.cassette = cassette
        traces = traces if traces is not None else os.environ.get(TRACES_ENV)
        self.traces = Path(traces) if traces else None
        self.instructions = ""
        self._built = None
        self._start_case()

    def _start_case(self) -> None:
        """Forget the previous case's session and usage, before anything of the next case can fail."""
        self._session = None
        self._usage = None
        self._start_turn()
        self._accounted = 0

    def _start_turn(self) -> None:
        self._pending = None
        self._read = 0

    def _turn_usage(self, session: AgentSession | DocumentAgentSession) -> Usage | None:
        """
        The usage of the session's responses after the completed turns,
        normalizing and pricing each response once however often it is read.
        """
        new = session.model.responses[self._accounted + self._read:]
        if new:
            first = self._usage is None and self._pending is None
            self._pending = total_usage([self._pending, usage(new, first=first)])
            self._read += len(new)
        return self._pending

    def _account(self, turn_usage: Usage | None) -> None:
        """Add a turn's usage to the case's and mark the session's responses so far as counted."""
        self._usage = total_usage([self._usage, turn_usage])
        self._accounted += self._read
        self._start_turn()

    def partial_usage(self) -> Usage | None:
        """
        The usage of the case running now, or of the one that just ended, e.g.
        by a timeout or an error: the completed turns' usage plus the requests
        of the turn the case stopped in, which no snapshot counted.
        """
        session = self._session
        if session is None:
            return self._usage
        return total_usage([self._usage, self._turn_usage(session)])

    @property
    def settings(self) -> dict[str, Any]:
        """
        The model settings of every request, recorded with the run settings.
        With the agent's defaults, a request that may reason goes out with
        ``REASONING_MAX_TOKENS`` rather than the ``max_tokens`` recorded here,
        see ``ReasoningBudget``.
        """
        if self.model_settings is not None:
            return {"model_settings": self.model_settings}
        if self._built is not None:
            return {"model_settings": model_settings_for(self._built)}
        return {"model_settings": {"openai_azure": MODEL_SETTINGS, "other": OTHER_MODEL_SETTINGS}}

    @property
    def requires_api_key(self) -> bool:
        return self.model is None and self.cassette is None

    def build_model(self, model: str, *, provider: str = "openai", api_key: str | None = None,
                    api: str | None = None, instructions: str = "") -> Any:
        self.instructions = instructions
        if self.model is not None:
            self._built = self.model
        elif self.cassette is not None:
            from panel_agents.adapters.cassette import Cassette

            self._built = Cassette.from_trace(self.cassette)
        else:
            self._built = build_model(model, provider=provider, api_key=api_key, api=api)
        return self._built

    def fingerprint(self) -> str | None:
        return agent_fingerprint()

    @property
    def supports_documents(self) -> bool:
        """Whether ``run`` takes document fixtures, which it only runs on an offline ``FunctionModel`` or cassette."""
        model = self._built if self._built is not None else self.model
        return isinstance(model, FunctionModel) or (model is None and self.cassette is not None)

    async def run_documents(self, inputs: Inputs, model: FunctionModel, library: DocumentLibrary | TextLibrary) -> Output:
        """Run independent cases against a caller-owned fixture library."""
        self._start_case()
        if not isinstance(model, FunctionModel):
            raise ValueError('Document evals require an offline FunctionModel or cassette.')
        if inputs.query:
            raise ValueError('Document cases cannot seed SQL nodes.')
        docs = await library.list()
        turns = []
        session = self._session = DocumentAgentSession(model, library, allow_document_text=True,
                                                  instructions=self.instructions, model_settings=self.model_settings)
        try:
            for prompt in inputs.prompts:
                # A document turn starts by clearing the session's responses.
                self._accounted = 0
                result = await session.ask(prompt)
                refs = await references(library, docs, result.citations)
                turn_usage = self._turn_usage(session)
                turn = snapshot(session, result, turn_usage, refs=refs, document_count=len(docs))
                self._account(turn_usage)
                turns.append(turn)
                if result.error:
                    break
        finally:
            self._account(self._turn_usage(session))
            self._session = None
            session.close()
        return Output(turns, self._usage)

    async def run(self, inputs: Inputs, model: Any, source: Any, documents: list[Any] | None = None) -> Output:
        self._start_case()
        if documents:
            if all(isinstance(d, DocumentChunk) for d in documents):
                with closing(TextLibrary((d.filename, d.text) for d in documents)) as library:
                    return await self.run_documents(inputs, model, library)
            if not all(isinstance(d, PDF) for d in documents):
                raise TypeError('Supply either text chunks or PDF fixtures.')
            async with fixture_library(documents) as library:
                return await self.run_documents(inputs, model, library)
        trace = None
        if self.traces is not None:
            first = re.sub(r"\W+", "-", inputs.prompts[0].lower()).strip("-")[:40] if inputs.prompts else "case"
            digest = hashlib.sha1(json.dumps([inputs.fixture, inputs.prompts, inputs.query]).encode()).hexdigest()[:8]
            trace = self.traces / f"{first}-{digest}.jsonl"
        metrics = self.metrics(inputs) if self.metrics is not None else None
        session = self._session = AgentSession(source, model, instructions=self.instructions, trace=trace,
                                               model_settings=self.model_settings, metrics=metrics)
        turns, artifacts, answers = [], [], []
        final = None
        try:
            if inputs.query:
                session.add_sql(SEEDED_QUERY, inputs.query)
            for prompt in inputs.prompts:
                result = await session.ask(prompt)
                turn_usage = self._turn_usage(session)
                turn = snapshot(session, result, turn_usage)
                self._account(turn_usage)
                answer, _ = answer_nodes(session.ops, [*result.nodes, *result.changed])
                turn.reads = reads(session.ops, answer, answers)
                answers.append(answer)
                turns.append(turn)
                artifacts.append(TurnArtifacts(
                    graph=result.graph,
                    messages=ModelMessagesTypeAdapter.dump_python(result.messages, mode="json"),
                ))
                if turn.status == "error":
                    break
            final = final_rows(session.ops, answers)
        finally:
            self._account(self._turn_usage(session))
            self._session = None
            session.close()
        return Output(turns, self._usage, artifacts, final_rows=final)
