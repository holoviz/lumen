"""Scoring a case's output against its expectations."""
from __future__ import annotations

import re

from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from . import MISSING_EXTRA

try:
    from pydantic_evals.evaluators import Evaluator, EvaluatorContext
except ImportError as exc:
    raise ImportError(MISSING_EXTRA) from exc

from .cases import (
    ARCHITECTURE_CHECKS, DEFAULT_SCORING, OUTCOME_CHECKS, Expected, Inputs,
    Scoring,
)
from .results import Output

DIAGNOSTIC_PREFIX = "diagnostic:"
APPLICABILITY = "applicability"
NOT_APPLICABLE = "not_applicable"


def _answer_contains(answer: str, expected: str | int | float) -> bool:
    """Match literal text or a complete signed decimal value in the answer."""
    if isinstance(expected, str):
        return expected in answer
    if isinstance(expected, bool):
        return False

    answer = answer.replace("\N{MINUS SIGN}", "-")
    # ISO dates and clock times are not amounts.
    answer = re.sub(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)|(?<!\d)\d{1,2}:\d{2}(?::\d{2})?(?!\d)", " ", answer)
    # A hyphen between digits separates range endpoints, unlike a leading minus.
    answer = re.sub(r"(?<=\d)-(?=\d)", " ", answer)
    # Keep signs, grouping and fractional digits together. Allow a currency code
    # after the amount, but reject suffixes that scale it (35k, 35%).
    numbers = re.finditer(
        r"(?<![\w.+-])([+-]?)[$£€₹]?(\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)"
        r"(?:USD)?(?!\w|[.,]\d|[^\S\r\n]*%)",
        answer,
    )
    target = Decimal(str(expected))
    return any(Decimal(m[1] + m[2].replace(",", "")) == target for m in numbers)


def _rows_match(rows: list[list[Any]] | None, expected: list[list[Any]]) -> bool:
    if rows is None or len(rows) != len(expected):
        return False
    # Samples are small and can contain unhashable cells. Match by value since
    # equal numbers (e.g. 1 and 1.0) can sort differently as strings.
    unmatched = expected.copy()
    for row in rows:
        try:
            unmatched.remove(row)
        except ValueError:
            return False
    return True


def _reads(value: int | list[int] | None) -> list[int]:
    return [] if value is None else [value] if isinstance(value, int) else sorted(value)


@dataclass
class CheckResult(Evaluator[Inputs, Output, Expected]):
    """
    Score a case's outcome and architecture checks.

    With ``scoring="all"`` and a subject that ``supports_architecture``, every
    check is an assertion. Otherwise only outcome checks are assertions;
    architecture checks become ``diagnostic:<name>`` labels ("pass" or "fail")
    if the subject supports them and are dropped if not, and a case whose only
    expectations are architecture expectations is labelled not applicable
    instead of being scored.
    """

    scoring: Scoring = DEFAULT_SCORING
    supports_architecture: bool = True

    def evaluate(self, ctx: EvaluatorContext[Inputs, Output, Expected]) -> dict[str, bool | str]:
        expected = ctx.metadata or Expected()
        checks = self._checks(ctx, expected)
        if unclassified := checks.keys() - OUTCOME_CHECKS - ARCHITECTURE_CHECKS:
            raise ValueError(f"Unclassified checks: {', '.join(sorted(unclassified))}")
        if self.scoring == "all" and self.supports_architecture:
            return checks
        results: dict[str, bool | str] = {
            name: passed for name, passed in checks.items() if name in OUTCOME_CHECKS
        }
        if self.supports_architecture:
            results.update({
                f"{DIAGNOSTIC_PREFIX}{name}": "pass" if passed else "fail"
                for name, passed in checks.items() if name in ARCHITECTURE_CHECKS
            })
        if expected.expectation_kinds() == {"architecture"}:
            results = {name: value for name, value in results.items() if name.startswith(DIAGNOSTIC_PREFIX)}
            results[APPLICABILITY] = NOT_APPLICABLE
        return results

    def _checks(self, ctx: EvaluatorContext[Inputs, Output, Expected], expected: Expected) -> dict[str, bool]:
        if not ctx.output.turns:
            return {"all_turns_completed": False, "status": False}
        last = ctx.output.turns[-1]
        checks = {
            "all_turns_completed": len(ctx.output.turns) == len(ctx.inputs.prompts),
            "status": last.status == expected.status and (expected.status != "success" or all(turn.status == "success" and all(status == "success" for status in turn.task_statuses) for turn in ctx.output.turns)),
        }
        if expected.status == "success":
            checks["output"] = any(
                turn.answer is not None or turn.rows is not None or turn.listing is not None
                or bool(turn.view_types) or bool(turn.chart_marks)
                for turn in ctx.output.turns
            ) and not any(turn.task_errors for turn in ctx.output.turns)
            if expected.validation_correct is None:
                checks["validation"] = all(turn.validation_correct is not False for turn in ctx.output.turns)
        if expected.actors is not None:
            checks["actors"] = all(actor in last.actors for actor in expected.actors)
        if expected.rows is not None:
            checks["rows"] = last.row_count == len(expected.rows) and _rows_match(last.rows, expected.rows)
        if expected.columns is not None:
            checks["columns"] = last.columns == expected.columns
        if expected.view_type is not None:
            checks["view_type"] = expected.view_type in last.view_types
        if expected.answer_contains is not None:
            checks["answer"] = _answer_contains(last.answer or "", expected.answer_contains)
        if expected.listing_contains is not None:
            checks["listing"] = expected.listing_contains in (last.listing or "")
        if expected.chart_mark is not None:
            checks["chart_mark"] = expected.chart_mark in (last.chart_marks or [])
        if expected.chart_fields is not None:
            checks["chart_fields"] = any(
                all(any(definition.get("field") == field and definition.get("type") == kind for definition in encoding.values())
                    for kind, field in expected.chart_fields.items())
                for encoding in (last.chart_encodings or [])
            )
        if expected.tool_calls is not None:
            names = [trace.name for trace in (last.tool_calls or [])]
            checks["tool_calls"] = all(tool in names for tool in expected.tool_calls)
        if expected.tool_arguments is not None:
            checks["tool_arguments"] = all(
                any(trace.name == tool and arguments.items() <= trace.arguments.items() for trace in (last.tool_calls or []))
                for tool, arguments in expected.tool_arguments.items()
            )
        if expected.tool_result_contains is not None:
            checks["tool_results"] = all(
                any(trace.name == tool and all(fragment in trace.result for fragment in fragments) for trace in (last.tool_calls or []))
                for tool, fragments in expected.tool_result_contains.items()
            )
        if expected.turn_rows is not None:
            checks["turn_rows"] = len(ctx.output.turns) == len(expected.turn_rows) and all(
                expected_rows is None or (turn.row_count == len(expected_rows) and _rows_match(turn.rows, expected_rows))
                for turn, expected_rows in zip(ctx.output.turns, expected.turn_rows, strict=True)
            )
        if expected.turn_tables is not None:
            checks["turn_tables"] = len(ctx.output.turns) == len(expected.turn_tables) and all(
                table in (turn.sql or "").lower() for turn, table in zip(ctx.output.turns, expected.turn_tables, strict=True)
            )
        if expected.sql_contains is not None:
            checks["sql_contains"] = all(fragment in (last.sql or "").lower() for fragment in expected.sql_contains)
        if expected.turn_planner_actors is not None:
            checks["planner_actors"] = len(ctx.output.turns) == len(expected.turn_planner_actors) and all(
                set(turn.planner_actors or []) == set(actors)
                for turn, actors in zip(ctx.output.turns, expected.turn_planner_actors, strict=True)
            )
        if expected.forbidden_actors is not None:
            checks["forbidden_actors"] = all(actor not in last.actors for actor in expected.forbidden_actors)
        if expected.follow_up_types is not None:
            checks["follow_up_types"] = [turn.follow_up_type for turn in ctx.output.turns] == expected.follow_up_types
        if expected.planned_actors is not None:
            checks["planned_actors"] = all(actor in (last.planner_actors or []) for actor in expected.planned_actors)
        if expected.document_contains is not None:
            checks["document_summary"] = all(fragment in (last.document_summary or "") for fragment in expected.document_contains)
        if expected.validation_correct is not None:
            checks["validation"] = last.validation_correct is expected.validation_correct
        if expected.error_contains is not None:
            checks["error"] = expected.error_contains in " ".join(last.task_errors or [])
        if expected.turn_reads is not None and all(turn.reads is not None for turn in ctx.output.turns):
            checks["turn_reads"] = len(ctx.output.turns) == len(expected.turn_reads) and all(
                sorted(turn.reads) == _reads(reads)
                for turn, reads in zip(ctx.output.turns, expected.turn_reads, strict=True)
            )
        if expected.stable_turns:
            final = ctx.output.final_rows or [turn.rows for turn in ctx.output.turns]
            checks["stable_turns"] = expected.turn_rows is not None and len(final) == len(expected.turn_rows) and all(
                rows is None or _rows_match(found, rows) for found, rows in zip(final, expected.turn_rows, strict=True)
            )
        return checks
