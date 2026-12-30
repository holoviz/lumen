"""
Keeping the agent's final answer to what its turn did: the changes it made,
read from the dashboard rather than from the model's own account, checked
against the request before it answers, and a budget for runaway turns.
"""
from __future__ import annotations

import dataclasses
import json
import re

from collections import OrderedDict
from typing import Any

from panel_flowdash.agent import REFUSAL_PREFIXES, OperationError, same_target
from pydantic_ai import ModelRetry
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import ToolRetryError
from pydantic_ai.messages import ToolReturn

from . import _graph
from .data import LOOKING_TOOLS, run_stats_scope
from .documents import DOCUMENT_TOOLS
from .edits import append, kind

# The most model requests a turn makes; the last one may call no tools, so it answers.
REQUEST_BUDGET = 12
# How many requests before the last one a run is told that its budget runs out.
LOW_ON_REQUESTS_AT = 3
# How often the same call may fail in a turn before it is refused without running.
SAME_ERROR_LIMIT = 2
# The tools that only read, so their success leaves what a failed call needs as it was.
READING_TOOLS = frozenset({*LOOKING_TOOLS, "run_sql", *(tool.__name__ for tool in DOCUMENT_TOOLS)})
# Runs whose dashboard and errors are remembered at once; older runs have ended.
RUNS_REMEMBERED = 64
# The most changes a review names, and the characters of an error compared to tell a repeat.
MAX_CHANGES = 20
ERROR_KEY_CHARS = 200

REPEATED = (
    "\nThis is the same error as an earlier call in this request. Do not send the same call again: "
    "try a different approach, or say in your answer what you could not do."
)
STOPPED = (
    "Refused: this call failed the same way {count} times in this request, so it was not run again. "
    "Stop retrying it; try a different approach, or say in your answer what you could not do."
)
LOW_ON_REQUESTS = (
    "This request has {left} model request(s) left before the one for your answer. Make the calls that remain "
    "together in your next response rather than one at a time, so the work gets done."
)
OUT_OF_REQUESTS = (
    "You have used this request's budget of model requests, so no more tools run. Answer now: say what "
    "you did, and name what you did not get done."
)

REVIEW_MARK = "Before you answer, check this request's changes"
REVIEW = REVIEW_MARK + """ against the request. The dashboard shows that this request {changes}.
Go through every requirement the user stated: each period, filter, grouping, unit, count and ranking.
If the nodes do not meet one, fix them now. Then answer: describe only these changes, state numbers as
the nodes show them, and say in the answer, not on the dashboard, what you could not do and any caveat."""


def _doc(ops: Any) -> dict[str, Any] | None:
    try:
        return _graph.snapshot(ops).document
    except (OperationError, PermissionError):
        return None


def _tiles(doc: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {tile["node"]: tile for tile in (doc.get("layout") or {}).get("tiles") or [] if tile.get("node")}


def _place(doc: dict[str, Any], name: str) -> str:
    tile = _tiles(doc).get(name)
    if tile is None:
        return "no tile"
    if tile.get("visible") is False:
        return "hidden"
    return {"top": "in the top bar", "sidebar": "in the sidebar"}.get(tile.get("area") or "grid", "on the grid")


def _wiring(doc: dict[str, Any], name: str, ignore: frozenset[str] = frozenset()) -> list[tuple]:
    """The edges touching node ``name``, leaving out those to or from a node in ``ignore``."""
    wiring = []
    for e in doc.get("edges") or []:
        ends = {str(e.get("from", "")).split(".")[0], str(e.get("to", "")).split(".")[0]}
        if name in ends and not (ends - {name}) & ignore:
            wiring.append((e.get("from"), e.get("to"), str(e.get("transform"))))
    return sorted(wiring)


def graph_changes(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    """
    What changed between two dashboard documents, one phrase each: nodes
    added, with their kind and where their tile is, nodes changed, removed
    or moved, and a new title. An edge to or from an added node does not
    count as a change of the node at its other end.
    """
    old, new = before.get("nodes") or {}, after.get("nodes") or {}
    old_tiles, new_tiles = _tiles(before), _tiles(after)
    # A node a new chart reads from gains an edge, but the node itself is as it was.
    fresh = frozenset(new) - frozenset(old)
    added, changed, moved = [], [], []
    for name, node in new.items():
        node = node or {}
        what = f"{name} ({kind(node.get('component', ''))}, {_place(after, name)})"
        if name not in old:
            added.append(what)
        elif {k: v for k, v in node.items() if k != "position"} != {
                k: v for k, v in (old[name] or {}).items() if k != "position"} or _wiring(before, name) != _wiring(after, name, fresh):
            changed.append(what)
        elif old_tiles.get(name) != new_tiles.get(name):
            moved.append(what)
    removed = [name for name in old if name not in new]
    phrases = [f"{verb} {', '.join(names)}" for verb, names in
               [("added", added), ("changed", changed), ("moved or resized", moved), ("removed", removed)] if names]
    if (before.get("title") or "") != (after.get("title") or ""):
        phrases.append(f"titled the dashboard {after.get('title')!r}")
    if len(phrases) > MAX_CHANGES:
        phrases = [*phrases[:MAX_CHANGES], f"and {len(phrases) - MAX_CHANGES} more changes"]
    return phrases


def _error_text(result: Any) -> str | None:
    text = result.return_value if isinstance(result, ToolReturn) else result
    if isinstance(text, str) and text.lstrip().startswith(REFUSAL_PREFIXES):
        return text
    return None


def _key(args: dict[str, Any]) -> str:
    return json.dumps(args, sort_keys=True, default=str)


class _Run:
    def __init__(self, before: dict[str, Any] | None):
        self.before = before
        # Each failed call's tool, arguments and error, and how often each exact call failed.
        self.errors: list[tuple[str, dict[str, Any], str]] = []
        self.calls: dict[tuple[str, str], int] = {}
        self.reviewed = False


class TurnGuard(AbstractCapability[Any]):
    """
    Keeps a turn honest about what it did and bounded in what it spends:

    - with ``review``, the dashboard at the start of each run is kept until
      the run ends, so ``review`` can tell the model what the run changed,
      from the dashboard, and ask it to check that against each requirement
      of the request before it answers; runs whose deps have no dashboard
      (no ``ops``, as for ``DocumentDeps``) skip this;
    - a call that fails the same way as an earlier call of the same tool on
      the same target is told so, and a call made again with the same
      arguments after failing ``SAME_ERROR_LIMIT`` times since the last
      successful edit is refused without running;
    - a run ``LOW_ON_REQUESTS_AT`` requests short of its budget is told to
      make the calls that remain together;
    - once a run has made ``REQUEST_BUDGET - 1`` model requests, its last
      request is sent with ``tool_choice="none"`` and told to answer,
      naming what it did not get done; a tool it calls anyway is refused.
    """

    def __init__(self, budget: int | None = None, same_errors: int | None = None, review: bool = False):
        self.budget = REQUEST_BUDGET if budget is None else budget
        self.same_errors = SAME_ERROR_LIMIT if same_errors is None else same_errors
        self.reviews = review
        self._runs: OrderedDict[str, _Run] = OrderedDict()

    def _run(self, ctx) -> _Run:
        run = ctx.run_id or ""
        if run not in self._runs:
            self._runs[run] = _Run(None)
        return self._runs[run]

    async def before_run(self, ctx):
        ops = getattr(ctx.deps, "ops", None)
        self._runs[ctx.run_id or ""] = _Run(_doc(ops) if self.reviews and ops is not None else None)
        while len(self._runs) > RUNS_REMEMBERED:
            self._runs.popitem(last=False)

    async def wrap_run(self, ctx, *, handler):
        try:
            with run_stats_scope():
                return await handler()
        finally:
            self._runs.pop(ctx.run_id or "", None)

    def spent(self, ctx) -> bool:
        """Whether the run has no model requests left but the one for its answer."""
        return ctx.usage.requests >= self.budget - 1

    def get_model_settings(self):
        # The last request keeps its tools, since providers such as Bedrock reject a request whose
        # history holds tool calls but which offers no tools, and is told not to call them.
        def settings(ctx):
            return {"tool_choice": "none"} if self.spent(ctx) else {}
        return settings

    def get_instructions(self):
        def budget(ctx) -> str:
            if self.spent(ctx):
                return OUT_OF_REQUESTS
            left = self.budget - 1 - ctx.usage.requests
            return LOW_ON_REQUESTS.format(left=left) if left <= LOW_ON_REQUESTS_AT else ""
        return budget

    async def wrap_tool_execute(self, ctx, *, call, tool_def, args, handler):
        if ctx.usage.requests >= self.budget:
            # A model that called a tool on the last request despite its tool_choice.
            raise ModelRetry(OUT_OF_REQUESTS)
        run = self._run(ctx)
        called = args if isinstance(args, dict) else {}
        same_call = (tool_def.name, _key(called))
        if (count := run.calls.get(same_call, 0)) >= self.same_errors:
            return STOPPED.format(count=count)
        try:
            result = await handler(args)
        except ModelRetry as exc:
            if self._failed(run, tool_def.name, called, exc.message):
                raise ModelRetry(exc.message + REPEATED) from exc
            raise
        except ToolRetryError as exc:
            retry = exc.tool_retry
            if isinstance(retry.content, str) and self._failed(run, tool_def.name, called, retry.content):
                raise ToolRetryError(dataclasses.replace(retry, content=retry.content + REPEATED)) from exc
            raise
        if (text := _error_text(result)) is not None:
            return append(result, REPEATED) if self._failed(run, tool_def.name, called, text) else result
        if tool_def.name not in READING_TOOLS:
            # The dashboard may now have what a failed call lacked, e.g. the node it reads.
            run.calls.clear()
        return result

    def _failed(self, run: _Run, tool: str, args: dict[str, Any], text: str) -> bool:
        """Count a failure of ``tool``; whether an earlier call on the same target failed the same way."""
        same_call = (tool, _key(args))
        run.calls[same_call] = run.calls.get(same_call, 0) + 1
        error = re.sub(r"\s+", " ", text).strip()[:ERROR_KEY_CHARS]
        if any(name == tool and seen == error and same_target(other, args) for name, other, seen in run.errors):
            return True
        run.errors.append((tool, dict(args), error))
        return False

    def review(self, ctx) -> str | None:
        """
        The message asking the model to check the run's changes against the
        request, once per run, or None when the run changed nothing, was
        already asked, or has no requests left, and for a partial output
        while it streams.
        """
        run = self._run(ctx)
        if ctx.partial_output or run.reviewed or run.before is None or self.spent(ctx):
            return None
        after = _doc(ctx.deps.ops)
        changes = graph_changes(run.before, after) if after is not None else []
        if not changes:
            return None
        run.reviewed = True
        return REVIEW.format(changes="; ".join(changes))
