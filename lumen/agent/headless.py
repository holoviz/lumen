"""
Run the agent on a dashboard with nobody looking at it: one source node, a
prompt per turn. ``read_turn`` and ``answer_parts`` read what a turn left
on the dashboard, the same way for the eval harness and for ``ask``.
``answer_nodes`` and ``tool_calls`` are shared with the eval harness and the
session recorder, but are not part of ``lumen.agent``'s API.
"""
from __future__ import annotations

import asyncio
import copy
import dataclasses
import datetime
import decimal
import enum
import os
import re
import time
import uuid

from collections.abc import (
    Callable, Iterable, Iterator, Mapping, Sequence,
)
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from panel_agents import events as ev
from panel_agents.adapters.pydantic_ai import AgentRunner, ModelTraceRecorder
from panel_flowdash import FlowDash
from panel_flowdash.agent import (
    DashboardOps, FlowDashDeps, approval_policy, dashboard_to_yaml,
)
from pydantic_ai.messages import (
    ModelMessage, ModelRequest, ModelResponse, RetryPromptPart, TextPart,
    ToolCallPart, ToolReturnPart,
)
from pydantic_ai.models.function import DeltaToolCall, FunctionModel
from pydantic_ai.models.wrapper import WrapperModel

from ..data.sql import Disclosure
from ..documents import DocumentLibrary
from ..documents.text import TextLibrary
from ..flowdash import (
    ANALYSES_ACCESS_KEY, ANALYSES_KEY, COMPONENTS, METRIC_ID, METRICS_KEY,
    SOURCE_ID, SQL_ID, VIEW_ID, bind_source, host_analyses, unbind_source,
)
from ..flowdash.access import parse_analysis_access
from ..pipeline import Pipeline
from ..sources.base import Source
from ..usage import ToolCall, Usage, UsageCollector
from . import _graph
from ._graph import node_sql
from .assistant import create_agent, create_document_agent
from .citations import Evidence
from .data import node_shown, prepare_node
from .documents import (
    DOCUMENT_TOOLS, DocumentAccess, DocumentTurn, run_document_turn,
)
from .history import ComparisonHistory
from .local import resolve_model

_GENERATED_NAME = re.compile(r"^[A-Za-z]*Source\d+$")

# Components only the host places or configures; the agent's attempts need approval. Lumen's
# nodes need none: a source or table node can only name a source the app already lets the agent read.
SENSITIVE_COMPONENTS: tuple[str, ...] = ()

DENIED = "Refused: nobody can approve this in a headless session."



def source_node_name(source: Source) -> str:
    """The source's name as a node name, or ``data`` for a generated one like ``DuckDBSource00012``."""
    name = re.sub(r"\W+", "_", source.name).strip("_")
    if not name or _GENERATED_NAME.match(source.name) or not re.match(r"[A-Za-z_]", name):
        return "data"
    return name.replace("__", "_")


def streamable(model: Any) -> Any:
    """
    A ``FunctionModel`` that also streams: its function's response, part by
    part. ``AgentRunner`` streams every request, which a ``FunctionModel``
    without a ``stream_function`` refuses.
    """
    if not isinstance(model, FunctionModel) or model.stream_function is not None or model.function is None:
        return model
    function = model.function

    async def stream(messages, info):
        response = function(messages, info)
        if hasattr(response, "__await__"):
            response = await response
        for index, part in enumerate(response.parts):
            if isinstance(part, TextPart):
                yield part.content
            elif isinstance(part, ToolCallPart):
                yield {index: DeltaToolCall(name=part.tool_name, json_args=part.args_as_json_str(),
                                            tool_call_id=part.tool_call_id)}

    return FunctionModel(function, stream_function=stream, model_name=model.model_name, profile=model.profile)


class Meter(WrapperModel):
    """Keeps every response of the wrapped model, including those of runs that failed."""

    def __init__(self, wrapped: Any):
        super().__init__(wrapped)
        self.responses: list[ModelResponse] = []

    async def request(self, *args, **kwargs) -> ModelResponse:
        response = await super().request(*args, **kwargs)
        self.responses.append(response)
        return response

    @asynccontextmanager
    async def request_stream(self, *args, **kwargs):
        async with super().request_stream(*args, **kwargs) as stream:
            try:
                yield stream
            finally:
                self.responses.append(stream.get())


def _error_text(error: BaseException) -> str:
    """``error`` as ``Type: message``, with credentials it quotes (URL passwords, keys, tokens) masked."""
    from panel_flowdash.value_text import redact_secrets

    from ..data.utils import format_tool_error

    return redact_secrets(format_tool_error(error))


@dataclass
class TurnResult:
    """What one turn did: its final text, the dashboard after it and the nodes it added or changed."""

    prompt: str
    output: str | None
    graph: str
    nodes: list[str]
    changed: list[str] = field(default_factory=list)
    """Nodes that existed before the turn and whose config it changed."""
    messages: list[ModelMessage] = field(default_factory=list)
    responses: list[ModelResponse] = field(default_factory=list)
    """Every model response of the turn, also those of a failed run, which ``messages`` leaves out."""
    tool_results: dict[str, str] = field(default_factory=dict)
    """What each tool call of the turn returned, by tool call id, before the history was shortened."""
    tool_errors: list[str] = field(default_factory=list)
    """The ids of the tool calls whose result was an error or a refusal, e.g. a retry the model was asked to fix."""
    error: str | None = None
    citations: list[Evidence] = field(default_factory=list)
    """Verified passages in order of their numbered references in the text."""
    tool_seconds: dict[str, float] = field(default_factory=dict)


class AgentSession:
    """
    A FlowDash editor with one source node bound to ``source``, and the agent
    working on it across the turns of one conversation.

    Parameters
    ----------
    source
        The Lumen source the source node is bound to. ``DocumentAgentSession``
        answers from documents instead.
    model
        The pydantic-ai model of every run, e.g. a ``Cassette`` to play a recording back.
    agent
        The agent; defaults to ``create_agent(model, instructions=instructions)``.
    instructions
        Extra instructions for the default agent.
    model_settings
        Model settings for the default agent, by default ``model_settings_for``
        the model of each request.
    trace
        A path the model trace of the conversation is appended to.
    metrics
        The app's metrics, e.g. ``read_metrics(load_project("flowdash.yaml"))``,
        over ``source`` by the source node's name.
    analyses
        Host-registered Lumen ``Analysis`` subclasses or instances (a mapping by
        name or a sequence) available to ``Lumen/analysis`` nodes and the agent.
    analysis_access
        Optional per-analysis ``access:`` rules mapping an analysis name to a
        ``Permission`` or rule dict. Unknown keys log a warning and are ignored;
        registered analyses without rules remain open.
    approve
        Decides the tool calls FlowDash's approval policy holds back, e.g.
        saving the dashboard, from the tool name and
        arguments. Nobody is there to approve them headless, so by default
        they are refused.
    """

    def __init__(self, source: Source, model: Any, *, agent: Any = None, instructions: str = "",
                 model_settings: dict[str, Any] | None = None,
                 trace: str | os.PathLike | None = None, metrics: Mapping[str, Any] | None = None,
                 analyses: Mapping[str, Any] | Sequence[Any] | None = None,
                 analysis_access: Mapping[str, Any] | None = None,
                 approve: Callable[[str, dict[str, Any]], bool] | None = None):
        if source is None:
            raise ValueError("Supply a source, or use DocumentAgentSession for a document library.")
        self.source = source
        self.model = Meter(streamable(model))
        self.editor = FlowDash(components=COMPONENTS)
        # A new dashboard, as the app opens one to edit, so the agent can title it.
        self.editor.new_dashboard("Untitled")
        self.ops = DashboardOps(self.editor)
        self.source_node = source_node_name(source)
        bind_source(self.editor, source, self.source_node)
        if metrics:
            self.editor.context[METRICS_KEY] = metrics
        if analyses:
            self.editor.context[ANALYSES_KEY] = analyses
        if analysis_access is not None:
            self.editor.context[ANALYSES_ACCESS_KEY] = parse_analysis_access(
                analysis_access, known=host_analyses(self.editor.context),
            )
        self.ops.add_node(SOURCE_ID, {"ref": self.source_node}, name=self.source_node)
        if agent is None:
            agent = create_agent(self.model, instructions=instructions or None, model_settings=model_settings)
        self.agent = agent
        self.deps = FlowDashDeps(self.ops)
        policy = approval_policy(sensitive_components=SENSITIVE_COMPONENTS, ops=self.ops)
        self.runner = AgentRunner(self.agent, deps=self.deps, run_kwargs={"model": self.model}, approval_policy=policy)
        self.approve = approve
        self._results: dict[str, str] = {}
        self._errors: list[str] = []
        self._started: dict[str, float] = {}
        self._seconds: dict[str, float] = {}
        self._unsubscribe = self.runner.state.subscribe(self._on_event)
        self.recorder = ModelTraceRecorder(self.runner, trace) if trace is not None else None

    def _on_event(self, event: ev.Event):
        if isinstance(event, ev.ToolCallEnd):
            # ToolCallEnd marks the end of argument streaming, before execution.
            self._started[event.tool_call_id] = time.monotonic()
        if isinstance(event, ev.ToolCallResult):
            if (start := self._started.pop(event.tool_call_id, None)) is not None:
                self._seconds[event.tool_call_id] = time.monotonic() - start
            self._results[event.tool_call_id] = event.content if isinstance(event.content, str) else str(event.content)
            if event.is_error:
                self._errors.append(event.tool_call_id)
        if isinstance(event, ev.ApprovalRequested):
            asyncio.get_running_loop().call_soon(self._decide, event)

    def _decide(self, event: ev.ApprovalRequested):
        approved = bool(self.approve and self.approve(event.tool_name, dict(event.args)))
        self.runner.state.resolve_approval(event.tool_call_id, approved, reason=None if approved else DENIED)

    def add_sql(self, name: str, sql: str, source: str | list[str] | None = None) -> str:
        """
        Place a SQL node without the agent, e.g. a query a case starts from:
        on the source node, or on the result of the SQL node ``source``, or
        the results of several to join.
        """
        self.ops.add_node(SQL_ID, {"sql": sql, "table": name}, name=name)
        upstreams = [source] if isinstance(source, str) else source or []
        for port in [f"{upstream}.result" for upstream in upstreams] or [f"{self.source_node}.source"]:
            self.ops.connect(port, f"{name}.source")
        return name

    def _configs(self) -> dict[str, dict[str, Any]]:
        return {name: _graph.config_of(self.ops, name) for name in _graph.nodes(self.ops)}

    def graph(self) -> str:
        return dashboard_to_yaml(self.editor)

    async def ask(self, prompt: str) -> TurnResult:
        """Continue the conversation with ``prompt``."""
        before = self._configs()
        self._results, self._errors = {}, []
        self._started, self._seconds = {}, {}
        history = len(self.runner.messages)
        metered = len(self.model.responses)
        self.deps.start_request()
        try:
            output = await self.runner.run(prompt)
        finally:
            self.deps.end_request()
        error = self.runner.error
        after = self._configs()
        added = [name for name in after if name not in before]
        changed = [name for name in after if name in before and after[name] != before[name]]
        return TurnResult(
            prompt=prompt,
            output=output if isinstance(output, str) else None,
            graph=self.graph(),
            nodes=added,
            changed=changed,
            messages=list(self.runner.messages[history:]),
            responses=self.model.responses[metered:],
            tool_results=dict(self._results),
            tool_errors=list(self._errors),
            tool_seconds=self._seconds,
            error=_error_text(error) if error is not None else None,
        )

    def close(self):
        if self.recorder is not None:
            self.recorder.close()
        self._unsubscribe()
        self.runner.close()
        unbind_source(self.editor, self.source_node)
        self.editor.dispose()


class DocumentAgentSession:
    """
    The read-only document agent answering from a caller-owned library over
    the turns of one conversation, without a dashboard. Each turn runs on its
    own ``DocumentTurn`` and keeps no model history; a follow-up sees only the
    passages the previous turn cited, verified again.

    Raw traces, messages and tool arguments and results are withheld.

    Parameters
    ----------
    model
        The pydantic-ai model of every run.
    documents
        The library to answer from, which the caller closes.
    allow_document_text
        Permit this model to see titles and passages while data sharing allows it.
    instructions
        Extra instructions for the document agent.
    model_settings
        Model settings for the agent, by default ``model_settings_for`` the model of each request.
    """

    def __init__(self, model: Any, documents: DocumentLibrary | TextLibrary, *, allow_document_text: bool = False,
                 instructions: str = "", model_settings: dict[str, Any] | None = None):
        self.model = Meter(streamable(resolve_model(model)))
        self.access = DocumentAccess(documents, self.model, allow_document_text)
        self.agent = create_document_agent(self.model, instructions=instructions, model_settings=model_settings)
        self.runner = AgentRunner(self.agent, run_kwargs={"model": self.model})
        self._previous: tuple[str, list[Evidence] | ComparisonHistory] = ("", [])
        self._turn: DocumentTurn | None = None
        self._called: set[str] = set()
        self._errors: list[str] = []
        self._started: dict[str, float] = {}
        self._seconds: dict[str, float] = {}
        self._unsubscribe = self.runner.state.subscribe(self._on_event)

    def _on_event(self, event: ev.Event):
        # Only that a call returned, how long it took and whether it failed, never what it returned.
        if isinstance(event, ev.ToolCallEnd):
            self._started[event.tool_call_id] = time.monotonic()
        if isinstance(event, ev.ToolCallResult):
            if (start := self._started.pop(event.tool_call_id, None)) is not None:
                self._seconds[event.tool_call_id] = time.monotonic() - start
            self._called.add(event.tool_call_id)
            if event.is_error:
                self._errors.append(event.tool_call_id)

    async def ask(
        self, prompt: str, *, previous: tuple[str, list[Evidence] | ComparisonHistory] | None = None,
    ) -> TurnResult:
        """Answer ``prompt``, after the previous turn or the one ``previous`` gives.

        Only reverified passages from the previous turn can reach the model,
        never the earlier assistant's prose or tool history.
        """
        if self._turn is not None:
            raise RuntimeError("Wait for the current document question to finish.")
        self.model.responses.clear()
        previous = previous or self._previous
        self._previous = ("", [])
        result = TurnResult(prompt, None, "", [])
        turn = self._turn = DocumentTurn(self.access, self.model, prompt)
        self.runner.clear()
        try:
            result.output, result.error = await run_document_turn(self.runner, turn, self.model, previous)
            if result.error is None:
                result.citations = turn.citations
                self._previous = (prompt, turn.history())
            self._steps(turn, result)
            return result
        finally:
            self._turn = None
            self.runner.clear()
            self.runner.state.reset()
            # A cancelled turn has no TurnResult. Keep only its metering data for the caller.
            self.model.responses[:] = [
                ModelResponse([], usage=r.usage, model_name=r.model_name) for r in self.model.responses
            ]
            self._called.clear()
            self._errors.clear()
            self._started.clear()
            self._seconds.clear()

    def _steps(self, turn: DocumentTurn, result: TurnResult):
        # Keep usage and step names, not model text, arguments, provider details or even caller-supplied IDs.
        names = {tool.__name__ for tool in DOCUMENT_TOOLS}
        for response in self.model.responses:
            calls = []
            for part in response.parts:
                if not isinstance(part, ToolCallPart) or part.tool_name not in names:
                    continue
                call = ToolCallPart(part.tool_name, {})
                calls.append(call)
                status = turn.outcomes.get(part.tool_call_id, "[withheld]")
                if part.tool_call_id in self._called:
                    result.tool_results[call.tool_call_id] = status
                    if part.tool_call_id in self._seconds:
                        result.tool_seconds[call.tool_call_id] = self._seconds[part.tool_call_id]
                if status == "error" or part.tool_call_id in self._errors:
                    result.tool_errors.append(call.tool_call_id)
            result.responses.append(ModelResponse(calls, usage=response.usage, model_name=response.model_name))

    def close(self):
        self._previous = ("", [])
        self._unsubscribe()
        self.runner.close()


def answer_nodes(ops: Any, names: Iterable[str]) -> tuple[str | None, list[str]]:
    """
    Of the nodes ``names``, the SQL or metric node whose result answers a
    turn (the last one placed, or else the one the last chart, table, map
    or other Lumen view shows) and the charts.
    """
    names = set(names)
    touched = [(name, _graph.component_of(ops, name)) for name in _graph.nodes(ops) if name in names]
    queries = [name for name, component in touched if component in (SQL_ID, METRIC_ID)]
    charts = [name for name, component in touched if component == VIEW_ID]
    views = [name for name, component in touched if _graph.view_kind(component) is not None]
    if queries:
        return queries[-1], charts
    if views:
        return _graph.upstream(ops, views[-1]), charts
    return None, charts


def _node_pipeline(ops: Any, name: str) -> Pipeline | None:
    """The Lumen pipeline node ``name`` outputs, or None for a node without one or that has none now."""
    port = _graph.pipeline_port(ops, name)
    if port is None:
        return None
    try:
        pipeline = _graph.output(ops, name, port)
    except Exception:
        return None
    return pipeline if isinstance(pipeline, Pipeline) else None


def _tool_parts(messages: list[Any]) -> Iterator[tuple[ToolCallPart, Any]]:
    """Each tool call part of ``messages`` with the part that returned its result, if any."""
    results = {
        part.tool_call_id: part for message in messages if isinstance(message, ModelRequest)
        for part in message.parts if isinstance(part, (ToolReturnPart, RetryPromptPart))
    }
    for message in messages:
        if isinstance(message, ModelResponse):
            for part in message.parts:
                if isinstance(part, ToolCallPart):
                    yield part, results.get(part.tool_call_id)


def _result_text(result: Any) -> str:
    if isinstance(result, RetryPromptPart):
        return result.model_response()
    return result.model_response_str() if result is not None else ""


def tool_calls(messages: list[Any], returned: dict[str, str] | None = None, limit: int | None = None) -> list[ToolCall]:
    """
    Each tool call of ``messages`` with its arguments and result.
    ``returned`` results by tool call id take precedence over the
    history, which may hold shortened results; ``limit`` cuts each result to that many characters.
    """
    calls = []
    for part, result in _tool_parts(messages):
        content = (returned or {}).get(part.tool_call_id, _result_text(result))
        calls.append(ToolCall(part.tool_name, part.args_as_dict(), content[:limit]))
    return calls


@dataclass(frozen=True)
class TurnStep:
    """One tool call of a turn, as it ran."""

    tool: str
    arguments: dict[str, Any]
    result: str
    status: str
    """
    ``"success"``; ``"error"`` when the tool refused or the model was asked to
    retry it; or ``"interrupted"`` when the run failed before the call returned.
    """
    seconds: float | None = None


def _turn_steps(turn: TurnResult) -> list[TurnStep]:
    """
    The tool calls of ``turn`` in the order the model made them, with their
    full results. They are read from ``turn.responses``, so the calls of a run
    that failed, which ``turn.messages`` leaves out, are steps too.
    """
    errors = set(turn.tool_errors)
    returned = {
        part.tool_call_id: part for message in turn.messages if isinstance(message, ModelRequest)
        for part in message.parts if isinstance(part, (ToolReturnPart, RetryPromptPart))
    }
    steps = []
    for response in turn.responses:
        for part in response.parts:
            if not isinstance(part, ToolCallPart):
                continue
            result = returned.get(part.tool_call_id)
            if part.tool_call_id in turn.tool_results:
                content = turn.tool_results[part.tool_call_id]
            elif result is not None:
                content = _result_text(result)
            else:
                steps.append(TurnStep(part.tool_name, part.args_as_dict(), "", "interrupted"))
                continue
            failed = part.tool_call_id in errors or isinstance(result, RetryPromptPart)
            steps.append(TurnStep(
                part.tool_name, part.args_as_dict(), content, "error" if failed else "success",
                turn.tool_seconds.get(part.tool_call_id),
            ))
    return steps


def response_tokens(response: ModelResponse, cost: float | None = None) -> Usage:
    """The tokens of one model response as a Lumen ``Usage`` request record, with ``cost`` if given."""
    tokens = response.usage
    return Usage(response.model_name or "", tokens.input_tokens, tokens.output_tokens, tokens.cache_read_tokens,
                 cost, tokens.cache_write_tokens)


def _response_usage(response: ModelResponse) -> Usage:
    """``response_tokens`` priced by ``genai-prices`` when it knows the model, else without a cost."""
    try:
        cost = float(response.cost().total_price)
    except (LookupError, ValueError):
        cost = None
    return response_tokens(response, cost)


def _turn_usage(responses: Iterable[ModelResponse]) -> UsageCollector:
    """The usage of ``responses``, e.g. a turn's, one record per model request."""
    collector = UsageCollector()
    for response in responses:
        collector.add(_response_usage(response))
    return collector


@dataclass
class TurnReading:
    """
    What a turn left on the dashboard, read while its session is open. The
    nodes are names in the session's dashboard; ``frame`` is the answer
    node's live result.
    """

    data: str | None
    """The SQL or metric node whose result answers the turn, see ``answer_nodes``."""
    charts: list[str]
    """The Vega-Lite chart nodes the turn added or changed, in the order they were placed."""
    sql: str | None
    """The SQL of ``data``, see ``node_sql``."""
    frame: Any
    """The rows of ``data``, or None without one or when reading them failed."""
    specs: list[dict[str, Any]]
    """The Vega-Lite spec, without data, of each of ``charts``."""
    errors: list[str]
    """The turn's error, if it failed, and why reading ``frame`` failed, if it did."""


def read_turn(session: AgentSession | DocumentAgentSession | None, turn: TurnResult) -> TurnReading:
    """
    Read what ``turn`` answered from the nodes it added or changed on
    ``session``'s dashboard. A turn without nodes, such as a document turn,
    never reads ``session``.
    """
    sql = frame = None
    errors = [turn.error] if turn.error else []
    touched = [*turn.nodes, *turn.changed]
    if not touched:
        # Also a DocumentAgentSession's turns, which have no dashboard.
        return TurnReading(None, [], None, None, [], errors)
    ops = session.ops
    data, charts = answer_nodes(ops, touched)
    if data is not None:
        sql = node_sql(ops, data)
        try:
            frame = _graph.output(ops, data, "data")
        except Exception as exc:
            errors.append(str(exc))
    specs = [_graph.config_of(ops, name).get("spec") or {} for name in charts]
    return TurnReading(data, charts, sql, frame, specs, errors)


@dataclass
class AnswerParts:
    """
    The parts of a Lumen ``Answer`` one turn gives, independent of the
    session, so they stay usable after ``session.close()``.
    """

    status: str
    """``"success"``, or ``"error"`` when the run failed or its answer's rows could not be read."""
    value: str
    """The model's final text."""
    error: str
    """Why the turn failed, when ``status`` is ``"error"``."""
    sql: str | None
    """The SQL of the node that answers the turn."""
    pipeline: Pipeline | None
    """
    A clone of that node's pipeline, with the rows it had at the end of the
    turn and its own copies of the filters and transforms. It shares the
    node's source, which stays open after ``session.close()``.
    """
    spec: dict[str, Any] | None
    """The Vega-Lite spec, without data, of the last chart the turn added or changed."""
    usage: UsageCollector
    """The tokens and, where priced, cost of every model request of the turn, failed runs included."""
    steps: list[TurnStep]
    """The turn's tool calls."""
    citations: list[Evidence] = field(default_factory=list)
    """The exact, versioned passages behind the answer's numbered references."""
    node: str | None = None
    """The name of the node that answers the turn, see ``answer_shown``."""


# Values that cannot be changed in place, so every copy may share them
_IMMUTABLE_VALUES = (
    str, bytes, int, float, complex, bool, type(None), type, decimal.Decimal, datetime.date,
    datetime.time, datetime.timedelta, datetime.tzinfo, uuid.UUID, enum.Enum, range,
    np.number, np.bool_, np.datetime64, np.timedelta64,
)


def plain_copy(value: Any, strict: bool = False) -> Any:
    """
    ``value`` with its lists, tuples, dicts, sets, bytearrays, arrays and
    frozen dataclasses rebuilt at every depth, so it shares nothing that
    can be changed in place. Anything else, e.g. a Source, is shared, or
    with ``strict`` raises TypeError.
    """
    kind = type(value)
    if isinstance(value, _IMMUTABLE_VALUES):
        return value
    if kind is dict:
        return {plain_copy(key, strict): plain_copy(item, strict) for key, item in value.items()}
    if kind in (list, tuple, set, frozenset):
        return kind(plain_copy(item, strict) for item in value)
    if issubclass(kind, tuple) and hasattr(kind, "_make"):
        return kind._make(plain_copy(item, strict) for item in value)
    if kind is bytearray:
        return bytearray(value)
    if kind is np.ndarray:
        if not value.dtype.hasobject:
            return value.copy()
        if value.dtype != object:
            # e.g. a structured array with an object field
            return deep_copy(value, strict)
        # e.g. the values of a LIST column in a schema's enum
        copied = np.empty(value.shape, dtype=object)
        for index, item in np.ndenumerate(value):
            copied[index] = plain_copy(item, strict)
        return copied
    if dataclasses.is_dataclass(value) and kind.__dataclass_params__.frozen:
        fields = dataclasses.fields(value)
        if all(f.init for f in fields):
            return dataclasses.replace(value, **{f.name: plain_copy(getattr(value, f.name), strict) for f in fields})
    if strict:
        raise TypeError(f"Cannot copy a {kind.__qualname__}.")
    return value


def deep_copy(value: Any, strict: bool = False) -> Any:
    """
    ``copy.deepcopy`` of ``value``; one it cannot copy, e.g. a lock, is
    shared, or with ``strict`` raises TypeError.
    """
    try:
        return copy.deepcopy(value)
    except Exception as e:
        if strict:
            raise TypeError(f"Cannot copy a {type(value).__qualname__}: {e}") from e
        return value


def copy_component(component: Any, strict: bool = False, **overrides) -> Any:
    """
    A new Lumen filter, transform or view with the settings of ``component``,
    copied by ``plain_copy``, so it follows no later change to ``component``.
    A None the parameter cannot take is left out, so it gets its default.
    """
    values = {
        name: plain_copy(value, strict) for name, value in component.param.values().items()
        if name != "name" and (value is not None or component.param[name].allow_None)
    }
    return type(component)(**{**values, **overrides})


_IMMUTABLE_CELLS = (str, bytes, int, float, bool, type(None))


def _immutable_frame(data: Any) -> bool:
    module = type(data).__module__.split(".")[0]
    return data is None or (module == "pyarrow" and type(data).__name__ in ("Table", "RecordBatch", "ChunkedArray"))


def copy_frame(data: Any, strict: bool = False) -> Any:
    """
    ``data`` with its own rows: a pandas frame copied down to the lists,
    dicts and arrays in its cells, e.g. a DuckDB LIST or STRUCT column,
    which ``DataFrame.copy`` shares, a polars frame cloned, and an arrow
    table, which cannot be changed in place, as is. Any other kind of
    data, and a frame whose attrs cannot be copied, is returned as is, and
    a cell that cannot be copied, e.g. one holding a lock, is shared; with
    ``strict`` each of these raises TypeError.
    """
    if not isinstance(data, pd.DataFrame | pd.Series):
        if type(data).__module__.split(".")[0] == "polars" and type(data).__name__ in ("DataFrame", "Series"):
            return data.clone()
        if strict and not _immutable_frame(data):
            raise TypeError(f"Cannot copy the rows of a {type(data).__qualname__}.")
        return data
    try:
        copied = data.copy()
    except Exception as e:
        # pandas copies attrs deeply, so one holding e.g. a lock cannot be copied
        if strict:
            raise TypeError(f"Cannot copy the {type(data).__qualname__}: {e}") from e
        return data
    is_series = isinstance(copied, pd.Series)
    # By position: a frame may have two columns with one label
    for position in range(1 if is_series else copied.shape[1]):
        column = copied if is_series else copied.iloc[:, position]
        if column.dtype != object:
            continue
        cells = pd.Series(
            [_copy_cell(cell, strict) for cell in column], index=column.index, dtype=object,
        )
        if is_series:
            copied = cells.rename(copied.name)
        else:
            copied.isetitem(position, cells)
    return copied


def _copy_cell(cell: Any, strict: bool) -> Any:
    if isinstance(cell, _IMMUTABLE_CELLS):
        return cell
    try:
        return copy.deepcopy(cell)
    except Exception as e:
        if strict:
            raise TypeError(f"Cannot copy a {type(cell).__qualname__} in the rows: {e}") from e
        return cell


_PIPELINE_STEPS = ("filters", "transforms", "sql_transforms")


def own_pipeline_params(params: dict[str, Any], strict: bool = False) -> dict[str, Any]:
    """
    A pipeline's parameters, but its name, source and upstream pipeline,
    with their own copy of its rows and steps and a deep copy of every other
    value, e.g. its schema. With ``strict``, rows or settings that cannot be
    copied raise TypeError, see ``copy_frame``, ``plain_copy`` and ``deep_copy``.
    """
    return {
        name: copy_frame(value, strict=strict) if name == "data"
        else [copy_component(step, strict) for step in value] if name in _PIPELINE_STEPS
        # The pipeline wraps a plain dict in its own schema type again
        else deep_copy(dict(value), strict) if name == "schema" and isinstance(value, dict)
        else deep_copy(value, strict)
        for name, value in params.items() if name not in ("name", "source", "pipeline")
    }


def snapshot_pipeline(pipeline: Pipeline) -> Pipeline:
    """
    A clone of ``pipeline`` with its own copies of its rows, down to the
    values in them where they can be copied, its schema, filters and
    transforms and any pipeline it is chained to, so a change to either
    reaches no other.
    """
    return pipeline.clone(
        pipeline=None if pipeline.pipeline is None else snapshot_pipeline(pipeline.pipeline),
        **own_pipeline_params(pipeline.param.values()),
    )


def answer_parts(session: AgentSession | DocumentAgentSession | None, turn: TurnResult) -> AnswerParts:
    """
    The parts of an ``Answer`` to ``turn``: what ``read_turn`` reads, with the
    answer node's pipeline copied and its last chart's spec, so neither is tied
    to the session's dashboard; plus the turn's usage and its tool calls as steps. Call it before ``session.close()``.
    A turn without nodes, such as a document turn, never reads ``session``.
    """
    reading = read_turn(session, turn)
    pipeline = _node_pipeline(session.ops, reading.data) if reading.data is not None else None
    if pipeline is not None:
        pipeline = snapshot_pipeline(pipeline)
    spec = copy.deepcopy(reading.specs[-1]) if reading.specs and reading.specs[-1] else None
    return AnswerParts(
        status="error" if reading.errors else "success",
        value=turn.output or "",
        error="; ".join(reading.errors),
        sql=reading.sql,
        pipeline=pipeline,
        spec=spec,
        usage=_turn_usage(turn.responses),
        steps=_turn_steps(turn),
        citations=list(turn.citations),
        node=reading.data,
    )


async def answer_shown(session: AgentSession, parts: AnswerParts) -> Disclosure | None:
    """
    What data sharing lets a model read of the rows of the node answering
    ``parts``' turn, traced through the session's dashboard to the tables
    they come from, so a column an earlier node renamed from personal data
    stays masked. None without an answering node. Call it before
    ``session.close()``.
    """
    if parts.node is None:
        return None
    ops = session.ops
    try:
        samples = await prepare_node(ops, parts.node)
        return node_shown(ops, parts.node, _graph.output(ops, parts.node, "data"), samples=samples)
    except Exception:
        return Disclosure(labels=False, values=False)
