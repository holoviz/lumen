
from contextvars import ContextVar
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel, Field, field_validator, model_validator,
)

from .config import MissingContextError


class EscapeBaseModel(BaseModel):

    insufficient_context_reason: str = Field(
        description="If lacking sufficient context, explain why; else use ''. Do not base off the user query; only from the data context provided.",
        examples=[
            "A timeseries is requested but SQL only provides customer and order data; please include a time dimension",
            "The previous result is one aggregated value; try a different aggregation or more dimensions",
            ""
        ]
    )

    insufficient_context: bool = Field(
        description="True if lacking context, else False. If True, leave other fields empty.",
    )

    def model_post_init(self, __context):
        """
        After model initialization, check if insufficient_context. If it is,
        raise a MissingContextError with the provided explanation to stop further processing.
        """
        if self.insufficient_context:
            raise MissingContextError(self.insufficient_context_reason)


class ErrorDescription(BaseModel):
    """
    Represents a user-facing error explanation.

    Style rules:
    - Do not use first-person pronouns (“I”, “we”).
    - All outputs must be written in neutral, system-level language.

    Guidance:
    - If you think it's an internal error, indicate that the user should rerun.
    - Otherwise, ask the user to either replan OR clarify their questions.
    - You are given the error type, message, the user query, and the plan the planning agent came up with.
    """

    explanation: str = Field(
        description="A brief description of the error suitable for a non-technical user.",
        max_length=300
    )
class YesNo(BaseModel):

    yes: bool = Field(description="True if yes, otherwise False.")


class ThinkingYesNo(BaseModel):

    chain_of_thought: str = Field(
        description="In 1-2 sentences, explain your reasoning for yes or no.",
        examples=[
            "The query asks for top 10 hosts which requires extending the existing aggregation from LIMIT 1 to LIMIT 10.",
            "The data contains location and count columns needed for a bar chart visualization."
        ])

    yes: bool = Field(description="True if yes, otherwise False.")


class FollowUpClassification(BaseModel):
    """Classify how a follow-up question relates to existing data."""

    chain_of_thought: str = Field(
        description="In 1-2 sentences, explain which data source can answer this question and why.",
        examples=[
            "The user wants to filter the existing derived table avg_sst_by_season to two seasons — this table already has the season column with OND and MJJ values.",
            "The user wants a bar chart of the data already in memory — no new query needed.",
            "The user is asking about a completely different metric (temperature vs rainfall) — need a fresh query.",
        ]
    )

    follow_up_type: Literal["direct", "derived", "new"]


class InsertLine(BaseModel):
    op: Literal["insert"] = "insert"
    line_no: int = Field(ge=1, description=(
        "Insert new content BEFORE this original line number (1-based). "
        "To append after the last line, use line_no = last_line + 1. "
        "Multiple inserts at the same line_no appear in the order given."
    ))
    line: str = Field(min_length=1, description="Content for the new line (must be non-empty).")

class ReplaceLine(BaseModel):
    op: Literal["replace"] = "replace"
    line_no: int = Field(ge=1, description="The original line number (1-based) to replace.")
    line: str = Field(description="The new content for the line (empty string is allowed).")

class DeleteLine(BaseModel):
    op: Literal["delete"] = "delete"
    line_no: int = Field(ge=1, description="The original line number (1-based) to delete.")

LineEdit = Annotated[
    InsertLine | ReplaceLine | DeleteLine,
    Field(discriminator="op")
]

# The lines a RetrySpec edits and whether they are YAML, set while revising,
# so an edit that leaves out its op can be read against the line it points at
revision_lines: ContextVar[tuple[list[str], bool] | None] = ContextVar("revision_lines", default=None)


def _line_key(line: str) -> tuple[str, str] | None:
    """The indent and YAML key of a line, e.g. ("  ", "color"), if it has one."""
    stripped = line.lstrip()
    if ":" not in stripped:
        return None
    return line[:len(line) - len(stripped)], stripped.split(":", 1)[0]


def _infer_op(edit: dict[str, Any], revision: tuple[list[str], bool] | None) -> str:
    if "line" not in edit:
        return "delete"
    if revision is None:
        # Without the text, assume a change
        return "replace"
    lines, is_yaml = revision
    line_no = edit.get("line_no")
    if not isinstance(line_no, int) or not 1 <= line_no <= len(lines):
        # Past the end can only add a line, e.g. LIMIT 10 after a query
        return "insert"
    if not is_yaml:
        # SQL lines (a::INT, '00:00') only seem to have YAML keys
        return "replace"
    old, new = _line_key(lines[line_no - 1]), _line_key(edit["line"])
    # A different key at that spot adds a line, e.g. color: before x:
    return "insert" if old is not None and new is not None and old != new else "replace"


class RetrySpec(BaseModel):
    """Represents a revision of text with its content and changes."""

    chain_of_thought: str = Field(
        description="In 1-2 sentences, explain the plan to revise the text based on the feedback provided.",
        examples=[
            "The SQL query failed due to missing quotes around the column name. Will add double quotes to fix the syntax error.",
            "The chart needs horizontal bars instead of vertical. Will swap x and y encodings."
        ])
    edits: list[LineEdit] = Field(description="A list of line edits based on the chain_of_thought.")

    @field_validator("edits", mode="before")
    @classmethod
    def default_missing_op(cls, edits: Any) -> Any:
        # Small models often leave out "op" and fail every retry on it, so
        # it is read from the edit and the line it points at
        if not isinstance(edits, list):
            return edits
        revision = revision_lines.get()
        return [
            {**edit, "op": _infer_op(edit, revision)}
            if isinstance(edit, dict) and "op" not in edit else edit
            for edit in edits
        ]

    @model_validator(mode="after")
    def validate_indices_nonconflicting(self) -> "RetrySpec":
        # Disallow more than one delete/replace on the same original index.
        seen_replace_or_delete: set[int] = set()
        for e in self.edits:
            if e.op in ("replace", "delete"):
                if e.line_no in seen_replace_or_delete:
                    raise ValueError(
                        f"Multiple {e.op}/delete edits targeting the same line_no={e.line_no} "
                        "are ambiguous. Combine them or split into separate patches."
                    )
                seen_replace_or_delete.add(e.line_no)
        return self
