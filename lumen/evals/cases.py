"""The inputs and expectations of an eval case."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Literal

Scoring = Literal["all", "outcome"]
DEFAULT_SCORING: Scoring = "all"


@dataclass
class Inputs:
    prompts: list[str]
    fixture: str = "sales"
    # Recorded in every case fingerprint, so kept although no subject reads them any more.
    agents: tuple[str, ...] = ()
    query: str | None = None
    seed_chat: str | None = None


def _outcome(check: str) -> dict[str, str]:
    return {"kind": "outcome", "check": check}


def _architecture(check: str) -> dict[str, str]:
    return {"kind": "architecture", "check": check}


@dataclass
class Expected:
    """
    Expectations of a case. Each field is tagged with the check that scores
    it and whether that is an outcome check, which any subject can be scored
    on, or an architecture check, which asserts how a subject that reports
    its actors, plans and tool traces produced the outcome.
    """

    status: str = field(default="success", metadata=_outcome("status"))
    actors: list[str] | None = field(default=None, metadata=_architecture("actors"))
    rows: list[list[Any]] | None = field(default=None, metadata=_outcome("rows"))
    view_type: str | None = field(default=None, metadata=_architecture("view_type"))
    columns: list[str] | None = field(default=None, metadata=_outcome("columns"))
    # Strings match literal substrings. Numbers match complete values in the answer.
    answer_contains: str | int | float | None = field(default=None, metadata=_outcome("answer"))
    listing_contains: str | None = field(default=None, metadata=_outcome("listing"))
    chart_mark: str | None = field(default=None, metadata=_outcome("chart_mark"))
    chart_fields: dict[str, str] | None = field(default=None, metadata=_outcome("chart_fields"))
    tool_calls: list[str] | None = field(default=None, metadata=_architecture("tool_calls"))
    tool_arguments: dict[str, dict[str, Any]] | None = field(default=None, metadata=_architecture("tool_arguments"))
    tool_result_contains: dict[str, list[str]] | None = field(default=None, metadata=_architecture("tool_results"))
    turn_rows: list[list[list[Any]] | None] | None = field(default=None, metadata=_outcome("turn_rows"))
    turn_tables: list[str] | None = field(default=None, metadata=_outcome("turn_tables"))
    sql_contains: list[str] | None = field(default=None, metadata=_outcome("sql_contains"))
    turn_planner_actors: list[list[str]] | None = field(default=None, metadata=_architecture("planner_actors"))
    forbidden_actors: list[str] | None = field(default=None, metadata=_architecture("forbidden_actors"))
    follow_up_types: list[str] | None = field(default=None, metadata=_architecture("follow_up_types"))
    planned_actors: list[str] | None = field(default=None, metadata=_architecture("planned_actors"))
    document_contains: list[str] | None = field(default=None, metadata=_outcome("document_summary"))
    # Also scores the implicit check that no validation step reported a problem.
    validation_correct: bool | None = field(default=None, metadata=_architecture("validation"))
    gold_sql: str | None = field(default=None, metadata=_outcome("execution_accuracy"))
    error_contains: str | None = field(default=None, metadata=_outcome("error"))
    # Per turn, the earlier turn (an index, or a list of indices) whose answer the turn's answer
    # reads, or None when it reads none, which equals an empty Turn.reads. Scored only for
    # subjects that report Turn.reads.
    turn_reads: list[int | list[int] | None] | None = field(default=None, metadata=_outcome("turn_reads"))
    # After the last turn, every earlier answer still gives its turn_rows.
    stable_turns: bool = field(default=False, metadata=_outcome("stable_turns"))

    def expectation_kinds(self) -> set[str]:
        """Kinds of the expectations this case sets beyond the defaults."""
        return {
            item.metadata["kind"] for item in fields(self)
            if getattr(self, item.name) != item.default
        }


# Expectations added after evaluator version 2, left out of a case's fingerprint while unset so
# the fingerprints of cases that do not use them stay as they were.
UNSET_UNFINGERPRINTED = {"turn_reads": None, "stable_turns": False}

ARCHITECTURE_CHECKS = frozenset(
    item.metadata["check"] for item in fields(Expected) if item.metadata["kind"] == "architecture"
)
OUTCOME_CHECKS = frozenset(
    {"all_turns_completed", "output"} | {item.metadata["check"] for item in fields(Expected) if item.metadata["kind"] == "outcome"}
)
