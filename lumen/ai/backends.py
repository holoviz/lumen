"""
What answers the questions lumen.ai.ask, chat and an Answer's methods put.

Lumen's own stack (a Planner with Lumen agents and a Lumen Llm) answers on
the legacy backend; pydantic-ai models will answer on the agent backend.
An Answer holds the backend that made it and the backend's state, which is
opaque to everything but that backend.
"""
from __future__ import annotations

from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from ..pipeline import Pipeline
    from ..sources.data import DataT
    from .answer import Answer
    from .usage import UsageCollector


class AnswerBackend(Protocol):

    async def respond(
        self, question: str, messages: list[dict[str, str]], state: Any = None, *,
        data: DataT | Pipeline | None = None, agents: list | None = None, confirm: bool = False,
    ) -> tuple[Answer, Any]:
        """
        Answer the last of messages, going on from state, which is None for a
        fresh question. Returns the Answer and the state a follow-up goes on
        from. With confirm, stop once the question is planned.
        """

    async def refine(self, answer: Answer, instruction: str) -> Answer:
        """Change the answer's chart without querying the data again."""

    async def typed(self, answer: Answer, returns: Any) -> None:
        """Fill answer.result with the answer as the type returns asks for."""

    def explore(self, answer: Answer, **params) -> Any:
        """Open the answer where it can be explored further."""

    def fingerprint(self) -> str:
        """The model and settings an answer depends on, to key cached answers with."""

    def usage(self) -> AbstractContextManager[UsageCollector]:
        """Collect the usage of every model call made inside the block."""
