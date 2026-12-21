"""What a subject returns for a case: one ``Turn`` per answered prompt."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..usage import ToolCall
from .pricing import Usage

MAX_ROWS = 20
MAX_ANSWER_LENGTH = 4000
MAX_TOOL_RESULT_LENGTH = 4000


@dataclass
class Turn:
    """
    One answered prompt. The field order and names are the recorded result
    format; ``actors``, ``task_statuses``, ``view_types``, ``planner_actors``,
    ``follow_up_type`` and the ``validation_*`` fields are only filled by
    subjects that support architecture checks.
    """

    prompt: str
    status: str
    answer: str | None
    actors: list[str]
    task_statuses: list[str]
    sql: str | None
    columns: list[str] | None
    rows: list[list[Any]] | None
    row_count: int | None
    view_types: list[str]
    usage: Usage | None = None
    listing: str | None = None
    chart_marks: list[str] | None = None
    chart_encodings: list[dict[str, dict[str, Any]]] | None = None
    tool_calls: list[ToolCall] | None = None
    task_errors: list[str] | None = None
    planner_actors: list[str] | None = None
    follow_up_type: str | None = None
    document_summary: str | None = None
    validation_correct: bool | None = None
    validation_missing: list[str] | None = None
    # The earlier turns whose answers this turn's answer reads, by index; empty when it reads none.
    reads: list[int] | None = None

    @classmethod
    def failed(cls, prompt: str, status: str, error: str | None = None, usage: Usage | None = None) -> Turn:
        """A turn that produced nothing: a ``"timeout"``, or an ``"error"`` recorded in ``task_errors``."""
        return cls(prompt, status, None, [], [], None, None, None, None, [], usage=usage,
                   task_errors=[error] if error is not None else None)


@dataclass
class TurnArtifacts:
    """
    Opaque per-turn artifacts a subject may return next to its ``Turn``:
    the serialized result graph after the turn (e.g. YAML text) and the
    JSON-serializable model message history of the turn.
    """

    graph: str | None = None
    messages: Any = None


@dataclass
class Output:
    turns: list[Turn]
    usage: Usage | None = None
    artifacts: list[TurnArtifacts] | None = None
    # Each turn's answer read again after the last turn, for subjects whose answers can change
    # later; None when every answer stays as it was given. An element is None when that turn's
    # answer is gone, e.g. its node was removed, which fails stable_turns for a turn with rows.
    final_rows: list[list[list[Any]] | None] | None = None
