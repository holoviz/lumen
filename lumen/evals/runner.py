"""Running a dataset of eval cases through a subject and recording the results."""
from __future__ import annotations

import asyncio
import hashlib
import json
import subprocess

from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import MISSING_EXTRA

try:
    from pydantic_evals import Case, Dataset
except ImportError as exc:
    raise ImportError(MISSING_EXTRA) from exc

from .cases import (
    DEFAULT_SCORING, UNSET_UNFINGERPRINTED, Expected, Inputs, Scoring,
)
from .pricing import Usage
from .results import Output, Turn
from .scoring import (
    APPLICABILITY, DIAGNOSTIC_PREFIX, NOT_APPLICABLE, CheckResult,
)
from .subjects import Subject, effective_scoring, resolve_subject

EVALUATOR_VERSION = 2
# The limit of a case's run per prompt; a subject may apply a shorter one of its own.
PROMPT_TIMEOUT = 180


def _error_message(exc: Exception) -> str:
    messages = []
    while exc is not None:
        messages.append(f"{type(exc).__name__}: {exc}")
        exc = exc.__cause__
    return " | caused by ".join(messages)


def run_settings(settings: dict[str, Any] | None = None, subject: str | None = None,
                 scoring: Scoring | None = None, subject_settings: dict[str, Any] | None = None) -> dict[str, Any]:
    """
    Add the subject, the scoring mode when it is not the default and the
    subject's own ``settings`` to the run settings. The subject is always
    named, as it was for every subject but the retired classic one, so
    recorded fingerprints stay valid.
    """
    settings = dict(settings or {})
    if subject:
        settings["subject"] = subject
    if scoring and scoring != DEFAULT_SCORING:
        settings["scoring"] = scoring
    if subject_settings:
        settings["subject_settings"] = subject_settings
    return settings


def case_fingerprint(cases: list[Case], fixtures: dict[str, Any] | None = None,
                     instructions: str = "", instruction_version: str = "",
                     settings: dict[str, Any] | None = None, subject_fingerprint: str | None = None) -> str:
    definitions = [
        {"name": case.name, "inputs": asdict(case.inputs), "expected": {
            key: value for key, value in asdict(case.metadata or Expected()).items()
            if key not in UNSET_UNFINGERPRINTED or value != UNSET_UNFINGERPRINTED[key]
        }}
        for case in cases
    ]
    payload = {"evaluator_version": EVALUATOR_VERSION, "cases": definitions, "fixtures": fixtures,
               "instructions": instructions, "instruction_version": instruction_version}
    if settings:
        # Only when set, so results recorded without settings keep their fingerprint.
        payload["settings"] = settings
    if subject_fingerprint is not None:
        payload["subject"] = subject_fingerprint
    payload = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _partial_usage(subject: Any) -> Usage | None:
    """What a subject's run used before it timed out or raised, if the subject reports it."""
    partial = getattr(subject, "partial_usage", None)
    return partial() if callable(partial) else None


def model_metadata(model: Any) -> dict[str, Any]:
    """Describe a pydantic-ai model for the run metadata."""
    return {"model": getattr(model, "model_name", None), "api": getattr(model, "api", None),
            "provider": getattr(model, "system", None)}


def _record_artifacts(output: Output) -> list[dict[str, Any]] | None:
    if not output.artifacts or all(item.graph is None and item.messages is None for item in output.artifacts):
        return None
    return [asdict(item) for item in output.artifacts]


def artifacts_path(output: Path) -> Path:
    """
    The JSON Lines sidecar holding per-turn artifacts of the cases in
    ``output``, one ``{"name": ..., "artifacts": [...]}`` line per case.
    """
    return output.with_name(f"{output.stem}.artifacts.jsonl")


def git_state() -> tuple[str, bool]:
    """The checked out commit and whether files that can move results differ from it."""
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    # Any change to the package can move results, prompts and agents included.
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=all", "--", "lumen", "tests/evals", "pixi.toml", "pixi.lock", "pyproject.toml"], capture_output=True, text=True, check=False).stdout.strip())
    return commit, dirty


async def evaluate(llm: Any, dataset: Dataset, source_factory: Any, output: Path | None = None,
                   case_name: str | None = None, documents_factory: Any = None, fixtures: dict[str, Any] | None = None,
                   instruction_version: str = "", settings: dict[str, Any] | None = None,
                   subject: Subject | None = None, scoring: Scoring = DEFAULT_SCORING,
                   instructions: str | None = None, prompt_timeout: float = PROMPT_TIMEOUT):
    """
    Evaluate the dataset with ``subject`` and optionally write the results to ``output``.

    ``llm`` is the model passed to the subject, which defaults to the
    ``DEFAULT_SUBJECT``, FlowDash. ``scoring="outcome"`` scores outcome
    checks only, see ``CheckResult``; a subject without architecture support
    is always scored that way. ``settings`` describes the run configuration;
    it is recorded with the results and part of the fingerprint, together
    with the subject and the effective scoring mode when it is not the
    default. ``instructions`` are the suite instructions given to
    ``build_model``, read from the subject's ``instructions`` if omitted. A case whose
    subject run exceeds ``prompt_timeout`` seconds per prompt is recorded as
    a timeout. Per-turn artifacts go to ``artifacts_path(output)``.
    """
    if subject is None:
        subject = resolve_subject()
    scoring = effective_scoring(subject, scoring)
    settings = run_settings(settings, subject.name, scoring, getattr(subject, "settings", None))
    if instructions is None:
        instructions = getattr(subject, "instructions", "")
    subject_fingerprint = subject.fingerprint()

    async def task(inputs: Inputs) -> Output:
        prompt = inputs.prompts[0] if inputs.prompts else ""
        try:
            source = source_factory(inputs)
            documents = documents_factory(inputs) if documents_factory else None
        except Exception as exc:
            # The subject never started: no usage, rather than what it kept from the previous case.
            return Output([Turn.failed(prompt, "error", _error_message(exc))], None)
        try:
            return await asyncio.wait_for(
                subject.run(inputs, llm, source, documents),
                timeout=prompt_timeout * max(1, len(inputs.prompts)),
            )
        except TimeoutError:
            usage = _partial_usage(subject)
            return Output([Turn.failed(prompt, "timeout", usage=usage)], usage)
        except Exception as exc:
            error = _error_message(exc)
            usage = _partial_usage(subject)
            return Output([Turn.failed(prompt, "error", error, usage)], usage)

    cases = [case for case in dataset.cases if case.name == case_name] if case_name else dataset.cases
    if not cases:
        raise ValueError(f"Unknown eval case: {case_name}")
    evaluators = [
        replace(evaluator, scoring=scoring, supports_architecture=subject.supports_architecture)
        if isinstance(evaluator, CheckResult) else evaluator
        for evaluator in dataset.evaluators
    ]
    selected = Dataset(name=dataset.name, cases=cases, evaluators=evaluators)
    report = await selected.evaluate(task, max_concurrency=1)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        commit, dirty = git_state()
        completed = {case.name: case for case in report.cases}
        failures = {failure.name: failure.error_message for failure in report.failures}
        for case in report.cases:
            if case.evaluator_failures:
                failures[case.name] = "; ".join(f"{failure.name}: {failure.error_message}" for failure in case.evaluator_failures)
        cases_out, artifacts = [], []
        for case in cases:
            result = completed.get(case.name)
            record = {"name": case.name, "turns": [], "usage": None, "assertions": {}, "duration": None,
                      "error": failures.get(case.name), "applicable": True, "diagnostics": {}}
            if result is not None:
                labels = {name: label.value for name, label in result.labels.items()}
                record.update(
                    turns=[asdict(turn) | {"cached_percent": turn.usage.cached_percent if turn.usage else None} for turn in result.output.turns],
                    usage=asdict(result.output.usage) | {"cached_percent": result.output.usage.cached_percent} if result.output.usage else None,
                    assertions={name: assertion.value for name, assertion in result.assertions.items()},
                    duration=result.task_duration,
                    applicable=labels.get(APPLICABILITY) != NOT_APPLICABLE,
                    diagnostics={name.removeprefix(DIAGNOSTIC_PREFIX): value == "pass" for name, value in labels.items() if name.startswith(DIAGNOSTIC_PREFIX)},
                )
                if (recorded := _record_artifacts(result.output)) is not None:
                    artifacts.append({"name": case.name, "artifacts": recorded})
            cases_out.append(record)
        sidecar = artifacts_path(output)
        if artifacts:
            sidecar.write_text("".join(json.dumps(line, default=str) + "\n" for line in artifacts), encoding="utf-8")
        else:
            sidecar.unlink(missing_ok=True)
        output.write_text(json.dumps({
            "run": {"timestamp": datetime.now(UTC).isoformat(), "commit": commit, "dirty": dirty, "dataset": selected.name,
                    "case_fingerprint": case_fingerprint(cases, fixtures, instructions, instruction_version, settings, subject_fingerprint),
                    "settings": settings, "evaluator_version": EVALUATOR_VERSION, "suite_instructions": instructions,
                    "instruction_version": instruction_version, **model_metadata(llm),
                    "subject": subject.name, "subject_fingerprint": subject_fingerprint, "scoring": scoring},
            "cases": cases_out,
            "failures": [{"name": failure.name, "error": failure.error_message} for failure in report.failures],
        }, default=str, indent=2), encoding="utf-8")
    return report
