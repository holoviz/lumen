"""
Scenarios of the dashboard assistant, drawn from its playtests: a fixture,
a prompt per turn and checks on the dashboard each turn leaves, so every
change to the assistant can be measured against a recorded baseline.

A turn did what was asked when all its goal checks (nodes, tiles,
numbers, wiring, layout) and guards (no hidden leftovers, notes or
duplicates) pass, partly when some goal check does and not when none
does: guards pass for an agent that does nothing, so they never earn
credit alone. Its quality checks (chart titles, bar counts, the request
budget) are scored apart. Checks a later workstream of the plan is meant to
fix are listed in a scenario's ``xfail`` with that workstream, so a replay
of the recorded cassettes stays green and reports them as they flip.

Run ``python -m lumen.agent.scenarios --help`` for the runner.
"""
from __future__ import annotations

import dataclasses
import functools
import gzip
import json
import os
import re

from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .checks import (
    Check, Tile, TurnState, parse_graph,
)

__all__ = ["Check", "Scenario", "ScenarioResult", "Turn", "TurnOutcome", "run_scenario", "summarize"]


@dataclass
class Turn:
    prompt: str
    checks: list[Check] = field(default_factory=list)


@dataclass
class Scenario:
    name: str
    theme: str
    fixture: str
    turns: list[Turn]
    seed: str | None = None
    """Dashboard YAML the scenario starts from; its source node is ``data``."""
    metrics: str | None = None
    """The name of the fixture's project file in ``fixtures.METRICS``, for the app's metrics."""
    playtest: str = ""
    """The playtest turns it is drawn from, e.g. ``"C s1 t4"``."""
    xfail: dict[str, str] = field(default_factory=dict)
    """Checks expected to fail today, as ``"<turn>/<check id>"`` (turns from 1), with the workstream that fixes them."""


@dataclass
class CheckOutcome:
    id: str
    description: str
    workstream: str
    passed: bool
    detail: str = ""
    xfail: str | None = None
    quality: bool = False
    guard: bool = False


@dataclass
class TurnOutcome:
    prompt: str
    checks: list[CheckOutcome]
    requests: int
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    refusals: int
    tools: list[str]
    added: list[str]
    changed: list[str]
    removed: list[str]
    output: str | None = None
    error: str | None = None
    model: str | None = None

    @property
    def verdict(self) -> str:
        """
        Whether the turn did what was asked: ``did`` when every goal check and
        guard passes, ``partly`` when some goal check does, else ``not``.
        """
        goals = [c.passed for c in self.checks if not c.quality and not c.guard]
        guards = [c.passed for c in self.checks if c.guard]
        if goals and all(goals) and all(guards):
            return "did"
        return "partly" if any(goals) else "not"

    @property
    def clean(self) -> bool:
        """Whether the turn did what was asked and also passed its quality checks: titles, bar counts, request budget."""
        return self.verdict == "did" and all(c.passed for c in self.checks)


@dataclass
class ScenarioResult:
    name: str
    theme: str
    playtest: str
    turns: list[TurnOutcome]
    error: str | None = None
    stale: bool = False
    """Replay only: the cassette was recorded against another agent surface."""
    divergences: list[dict[str, Any]] = field(default_factory=list)
    """Replay only: where the agent sent the model something other than the recording, e.g. a tool return."""


def scenario_agent(model: Any) -> Any:
    """The agent of the app's dashboard drawer, as ``lumen serve`` builds it."""
    from ..assistant import create_agent

    return create_agent(model, dashboard_tools="layout")


def tiles_of(ops: Any) -> tuple[dict[str, Tile], list[str], list[str]]:
    """Each node's tile as the dashboard shows it, and the visible grid and top bar tiles in their order."""
    from .. import _graph

    tiles = {}
    for name in _graph.nodes(ops):
        tile = ops.tile(name)
        tiles[name] = Tile(None, False) if tile is None else Tile(
            tile.area, tile.visible, tile.width, tile.height, tile.shown_height
        )
    grid, top = ([name for name in ops.area_nodes(area) if name in tiles and tiles[name].visible]
                 for area in ("grid", "top"))
    return tiles, grid, top


def turn_state(session: Any, result: Any, before: str) -> TurnState:
    """What the checks see of a turn ``session`` just ran, from its ``TurnResult``."""
    from .. import _graph
    from ..evals import tool_calls

    tiles, grid, top = tiles_of(session.ops)

    def port(ref: str) -> Any:
        try:
            return session.ops.node_output(ref)
        except Exception:
            return None

    def edge_input(edge: dict[str, Any]) -> Any:
        (source, source_port), (target, target_port) = (end.rsplit(".", 1) for end in (edge["from"], edge["to"]))
        ops = session.ops
        return ops.editor.graph.edge_input(
            ops.instance_id(source), source_port, ops.instance_id(target), target_port, edge.get("transform"))

    def reference(sql: str):
        return session.source.execute(sql)

    def provenance(name: str) -> str | None:
        try:
            found = _graph.provenance(session.ops, name)
        except Exception:
            return None
        return None if found is None else f"{found.label}: {found.detail}" if found.detail else found.label

    usage = [r.usage for r in result.responses]
    return TurnState(
        prompt=result.prompt, graph=parse_graph(result.graph), before=parse_graph(before),
        added=list(result.nodes), changed=list(result.changed),
        calls=tool_calls(result.messages, result.tool_results), errors=len(set(result.tool_errors)),
        requests=len(result.responses), input_tokens=sum(u.input_tokens for u in usage),
        output_tokens=sum(u.output_tokens for u in usage), cached_tokens=sum(u.cache_read_tokens for u in usage),
        output=result.output, error=result.error, model=next((r.model_name for r in result.responses), None), tiles=tiles, grid=grid, top=top, port=port, edge_input=edge_input, reference=reference,
        provenance=provenance,
    )


def evaluate(scenario: Scenario, index: int, state: TurnState) -> TurnOutcome:
    """Run turn ``index``'s checks (from 0) on ``state``."""
    outcomes = []
    for check in scenario.turns[index].checks:
        passed, detail = check.run(state)
        outcomes.append(CheckOutcome(check.id, check.description, check.workstream, passed, detail,
                                     scenario.xfail.get(f"{index + 1}/{check.id}"), check.quality, check.guard))
    return TurnOutcome(
        prompt=state.prompt, checks=outcomes, requests=state.requests, input_tokens=state.input_tokens,
        output_tokens=state.output_tokens, cached_tokens=state.cached_tokens, refusals=state.refusals,
        tools=[call.name for call in state.calls], added=state.added, changed=state.changed,
        removed=state.removed, output=state.output, error=state.error, model=state.model,
    )


def recorded_usage(outcome: TurnOutcome, recorded: list[Any] | None, played: int):
    """
    The tokens and model of a turn played back from a cassette, from the
    responses it recorded: a cassette answers with its own estimate.
    """
    if not recorded:
        return
    responses = recorded[played:played + outcome.requests]
    outcome.input_tokens = sum(r.usage.input_tokens for r in responses)
    outcome.output_tokens = sum(r.usage.output_tokens for r in responses)
    outcome.cached_tokens = sum(r.usage.cache_read_tokens for r in responses)
    outcome.model = next((r.model_name for r in responses), outcome.model)


def seed(session: Any, text: str):
    """Load a scenario's starting dashboard into ``session``, whatever it holds."""
    issues = [issue for issue in session.ops.replace_yaml(text, revision=session.ops.revision())
              if issue.severity == "error"]
    if issues:
        raise ValueError(f"The seed dashboard has errors: {issues}")


async def run_scenario(scenario: Scenario, model: Any, *, trace: str | os.PathLike | None = None) -> ScenarioResult:
    """
    Run every turn of ``scenario`` with ``model``, e.g. a live model or a
    ``Cassette``, checking the dashboard after each; ``trace`` records the
    model trace a cassette is played back from.

    A cassette replays the tool calls of a response one at a time, so a
    replay cannot end its turn on a race between them that the recording
    never had; a live model runs them as the app does.
    """
    from contextlib import nullcontext

    from panel_agents.adapters.cassette import Cassette
    from pydantic_ai.tool_manager import ToolManager

    from ..headless import AgentSession
    from .fixtures import fixture_metrics, fixture_source

    source = fixture_source(scenario.fixture)
    session = AgentSession(source, model, agent=scenario_agent(model), trace=trace,
                           metrics=fixture_metrics(scenario.metrics))
    result = ScenarioResult(scenario.name, scenario.theme, scenario.playtest, [])
    try:
        if scenario.seed:
            seed(session, scenario.seed)
        for index, turn in enumerate(scenario.turns):
            before = session.graph()
            replaying = isinstance(model, Cassette)
            with ToolManager.parallel_execution_mode("sequential") if replaying else nullcontext():
                ran = await session.ask(turn.prompt)
            outcome = evaluate(scenario, index, turn_state(session, ran, before))
            played = sum(t.requests for t in result.turns)
            recorded_usage(outcome, getattr(model, "responses", None), played)
            result.turns.append(outcome)
            if ran.error and ("CassetteError" in ran.error or "fingerprint" in ran.error):
                result.stale = "fingerprint" in ran.error
                result.error = ran.error
                break
    except Exception as exc:
        result.error = f"{type(exc).__name__}: {exc}"
    finally:
        session.close()
    result.divergences = [
        {"request": d.request, "kind": d.kind, "tool": d.tool_name} for d in getattr(model, "divergences", None) or []
    ]
    return result


# -- cassettes -------------------------------------------------------------------------------------


def cassette_path(directory: str | os.PathLike, name: str) -> Path:
    return Path(directory) / f"{name}.trace.jsonl.gz"


def compress(trace: Path, target: Path):
    """Gzip a recorded trace into ``target`` with a fixed header, so a re-recording only differs by its content."""
    with open(trace, "rb") as raw, open(target, "wb") as out, gzip.GzipFile(fileobj=out, mode="wb", mtime=0, filename="") as gz:
        gz.write(raw.read())


# How pydantic-ai lowers an output validator's retry into a user prompt for a model without
# native retry feedback, as the cassette's function model is: the feedback is in this fence, which
# some pydantic-ai releases, e.g. 2.65, name without the ``pyai:`` prefix.
LOWERED_RETRY = re.compile(r"<(?:pyai:)?retry_feedback>\n(.*)\n</(?:pyai:)?retry_feedback>", re.DOTALL)


def unlowered(message: Any) -> Any:
    """``message`` with each output retry lowered into a user prompt as a retry again, as the recorder saw it."""
    from pydantic_ai.messages import (
        ModelRequest, RetryFeedbackPart, RetryInfo, UserPromptPart,
    )

    if not isinstance(message, ModelRequest):
        return message
    parts = []
    for part in message.parts:
        found = LOWERED_RETRY.search(part.content) if isinstance(part, UserPromptPart) and isinstance(part.content, str) else None
        parts.append(RetryFeedbackPart(found.group(1), retry=RetryInfo("model_retry")) if found else part)
    return dataclasses.replace(message, parts=parts)


# The markers panel-flowdash fences a tool's text with, e.g. get_report's: 0.1.0rc9 draws their
# nonce at random, later releases derive it from the text, so a replay compares them without it.
DATA_FENCE = re.compile(r"<(/?)data-[0-9a-f]{16,64}>")


def _unfenced_part(part: Any) -> Any:
    from pydantic_ai.messages import ToolReturnPart

    if isinstance(part, ToolReturnPart) and isinstance(part.content, str) and DATA_FENCE.search(part.content):
        return dataclasses.replace(part, content=DATA_FENCE.sub(r"<\1data>", part.content))
    return part


# pydantic-ai tells the model about a tool that load_tools revealed mid-run with a notice it renders as a
# prompt on the request it sends, while the trace records the part it renders from, so a replay that sends
# the same request sees one prompt more than the recording holds.
TOOL_NOTICE = re.compile(r"<system>The following tool\(s\) are (now|no longer) available: [^<]*</system>")


def unannounced(message: Any) -> Any:
    """``message`` without the notices pydantic-ai adds when the tools on offer change."""
    from pydantic_ai.messages import ModelRequest, UserPromptPart

    if not isinstance(message, ModelRequest):
        return message
    parts = [
        part for part in message.parts
        if not (isinstance(part, UserPromptPart) and isinstance(part.content, str) and TOOL_NOTICE.fullmatch(part.content))
    ]
    return dataclasses.replace(message, parts=parts) if len(parts) != len(message.parts) else message


def unfenced(message: Any) -> Any:
    """``message`` with the nonce of each data fence in its tool returns left out."""
    from pydantic_ai.messages import ModelRequest

    if not isinstance(message, ModelRequest):
        return message
    return dataclasses.replace(message, parts=[_unfenced_part(part) for part in message.parts])


@functools.cache
def _scenario_cassette() -> type:
    from panel_agents.adapters.cassette import Cassette

    class ScenarioCassette(Cassette):
        """
        A cassette that compares an output retry, e.g. the turn review, with
        the recorded one: a live model gets it as retry feedback, the
        cassette's function model as a lowered user prompt. Tool returns are
        compared without the nonces of their data fences, and requests
        without the notices of tools that load_tools revealed.
        """

        def _compare_requests(self, number, messages):
            if not getattr(self, "_unfenced", False):
                self._requests = [[unfenced(m) for m in requests] for requests in self._requests]
                self._returns = {call_id: _unfenced_part(part) for call_id, part in self._returns.items()}
                self._unfenced = True
            super()._compare_requests(number, [unannounced(unfenced(unlowered(m))) for m in messages])

    return ScenarioCassette


def load_cassette(path: str | os.PathLike, **kwargs) -> Any:
    with gzip.open(path, "rt") as f:
        records = [json.loads(line) for line in f if line.strip()]
    return _scenario_cassette().from_trace(records, **kwargs)


def recorded_fingerprints(path: str | os.PathLike) -> set[str]:
    with gzip.open(path, "rt") as f:
        return {
            stamp for line in f if line.strip()
            for stamp in [((json.loads(line).get("metadata") or {}).get("panel_agents") or {}).get("fingerprint")]
            if stamp
        }


def stale_cassette(path: str | os.PathLike, gridded: bool = False) -> bool:
    """
    Whether a cassette was recorded against other agent instructions or
    tools than the scenario agent offers now, on a ``gridded`` fixture or not. Only the first request's
    fingerprint is compared: panel-flowdash adds lines to the instructions
    as a run goes (a refused step, an unsaved dashboard), so later requests
    carry other fingerprints, and replaying the cassette checks those.
    """
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.strip() and (stamp := ((json.loads(line).get("metadata") or {}).get("panel_agents") or {}).get("fingerprint")):
                return stamp != agent_fingerprint(gridded)
    return True


def agent_fingerprint(gridded: bool = False) -> str:
    """The fingerprint the scenario agent stamps on its responses, on a ``gridded`` fixture or not, to tell a stale cassette."""
    from ..evals import agent_fingerprint as fingerprint

    return fingerprint(dashboard_tools="layout", gridded=gridded)


# -- reports ---------------------------------------------------------------------------------------


def _per_turn(turns: list[TurnOutcome], attr: str) -> float:
    return sum(getattr(t, attr) for t in turns) / len(turns) if turns else 0.0


def summarize(results: Iterable[ScenarioResult]) -> dict[str, Any]:
    """Counts of turns that did what was asked, partly or not, by scenario, theme and in total."""
    results = list(results)

    def tally(group: list[ScenarioResult]) -> dict[str, Any]:
        turns = [t for r in group for t in r.turns]
        verdicts = [t.verdict for t in turns]
        checks = [c for t in turns for c in t.checks]
        quality = [c for c in checks if c.quality]
        guards = [c for c in checks if c.guard]
        goals = [c for c in checks if not c.quality and not c.guard]
        return {
            "turns": len(turns), "did": verdicts.count("did"), "partly": verdicts.count("partly"),
            "not": verdicts.count("not"), "did_with_quality": sum(t.clean for t in turns),
            "checks": len(checks), "checks_passed": sum(c.passed for c in checks),
            "goal_checks": len(goals), "goal_passed": sum(c.passed for c in goals),
            "guard_checks": len(guards), "guard_passed": sum(c.passed for c in guards),
            "quality_checks": len(quality), "quality_passed": sum(c.passed for c in quality),
            "divergences": sum(len(r.divergences) for r in group),
            "refusals_per_turn": round(_per_turn(turns, "refusals"), 2),
            "requests_per_turn": round(_per_turn(turns, "requests"), 2),
            "tokens_per_turn": round(_per_turn(turns, "input_tokens") + _per_turn(turns, "output_tokens")),
            "max_requests": max((t.requests for t in turns), default=0),
        }

    themes: dict[str, list[ScenarioResult]] = {}
    for result in results:
        themes.setdefault(result.theme, []).append(result)
    return {
        "scenarios": {r.name: tally([r]) for r in results},
        "themes": {theme: tally(group) for theme, group in themes.items()},
        "total": tally(results),
    }


def to_json(results: list[ScenarioResult], **meta: Any) -> dict[str, Any]:
    scenarios = []
    for result in results:
        data = asdict(result)
        for turn, outcome in zip(data["turns"], result.turns, strict=True):
            turn["verdict"] = outcome.verdict
            turn["did_with_quality"] = outcome.clean
        scenarios.append(data)
    return {**meta, "summary": summarize(results), "results": scenarios}


def table(summary: dict[str, Any], group: str = "scenarios") -> str:
    """The summary as a plain text table, one row per scenario (or theme) and a total."""
    header = ["", "turns", "did", "partly", "not", "did+quality", "goals", "guards", "quality", "refusals/turn",
              "requests/turn", "tokens/turn", "diverged"]
    rows = [[name, *(_cells(row))] for name, row in summary[group].items()]
    rows.append(["total", *_cells(summary["total"])])
    widths = [max(len(str(r[i])) for r in [header, *rows]) for i in range(len(header))]
    lines = ["  ".join(str(c).ljust(w) if i == 0 else str(c).rjust(w) for i, (c, w) in enumerate(zip(r, widths, strict=True)))
             for r in [header, *rows]]
    lines.insert(1, "  ".join("-" * w for w in widths))
    return "\n".join(lines)


def _cells(row: dict[str, Any]) -> list[Any]:
    return [row["turns"], row["did"], row["partly"], row["not"], row["did_with_quality"],
            f"{row['goal_passed']}/{row['goal_checks']}", f"{row['guard_passed']}/{row['guard_checks']}",
            f"{row['quality_passed']}/{row['quality_checks']}", f"{row['refusals_per_turn']:.2f}",
            f"{row['requests_per_turn']:.1f}", f"{row['tokens_per_turn']:,}", row["divergences"]]


def diff(base: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """The turn verdicts and checks that differ between two JSON reports."""
    def index(report):
        return {
            (s["name"], i + 1): t for s in report["results"] for i, t in enumerate(s["turns"])
        }

    old, current = index(base), index(new)
    lines = []
    for key in sorted(set(old) | set(current)):
        a, b = old.get(key), current.get(key)
        if a is None or b is None:
            lines.append(f"{key[0]} t{key[1]}: {'added' if a is None else 'gone'}")
            continue
        flips = [
            f"{c['id']} {'pass' if c['passed'] else 'FAIL'}"
            for c in b["checks"]
            if any(o["id"] == c["id"] and o["passed"] != c["passed"] for o in a["checks"])
        ]
        if a["verdict"] != b["verdict"] or flips:
            lines.append(f"{key[0]} t{key[1]}: {a['verdict']} -> {b['verdict']}" + (f" ({', '.join(flips)})" if flips else ""))
    return lines
