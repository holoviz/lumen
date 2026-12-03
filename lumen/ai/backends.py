"""
What answers the questions lumen.ai.ask, chat and an Answer's methods put.

Lumen's own stack (a Planner with Lumen agents and a Lumen Llm) answers on
the legacy backend; pydantic-ai models answer on the agent backend, where
Lumen's FlowDash agent works on a dashboard.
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
    """
    What Answer, Chat, ask and its relatives call to answer a question.
    They never reach the model, agents or Planner behind it any other way.
    """

    async def respond(
        self, question: str, messages: list[dict[str, str]], state: Any = None, *,
        data: DataT | Pipeline | None = None, agents: list | None = None, confirm: bool = False,
    ) -> tuple[Answer, Any]:
        """
        Answer the last of messages, the conversation so far as role and
        content dicts, with question its text as the user typed it.

        state is what the previous call returned for this conversation, or
        None for a fresh question; data and agents are only stored on the
        Answer, so it can be asked again. Returns the Answer, with this
        backend as its backend, and the state a follow-up goes on from.

        A question that cannot be planned or answered gives an Answer with
        status "error" or "unanswerable" rather than raising, except that
        MissingRecording, raised when a replayed cassette lacks a call, must
        propagate. LegacyBackend also raises RuntimeError when its Planner
        gives no plan at all. With confirm, stop once the question is
        planned: the Answer has status "planned", and run takes the state
        returned here.
        """

    async def run(self, answer: Answer, state: Any) -> tuple[Answer, Any]:
        """
        Run a planned answer (status "planned", from respond with confirm)
        exactly as planned, going on from state, the one respond returned.
        Returns a new Answer with the result, which the caller copies into
        the planned one, and the state a follow-up goes on from.
        """

    async def refine(self, answer: Answer, instruction: str) -> Answer:
        """
        Change answer's chart as instruction says, on the legacy backend
        without querying the data again; the agent backend may query it.
        Returns a new Answer and leaves answer as it was. Raises
        ValueError when answer failed or has no chart this backend can change.
        """

    async def typed(self, answer: Answer, returns: Any) -> None:
        """
        Read answer as the type returns, anything pydantic validates, and
        store it in answer.result; the usage of any model call goes into
        answer.usage. Sets answer._returns, so a rerun reads it again. An
        answer that did not succeed is left as it is, and one that cannot be
        read as the type gets status "error". Returns nothing.
        """

    def explore(self, answer: Answer, **params) -> Any:
        """
        Open answer where it can be explored further, with the answer as its
        starting point, passing params on to the UI. Returns the UI as a
        Panel component.
        """

    def fingerprint(self) -> str:
        """
        The model and settings an answer depends on, as a string that changes
        whenever they do. ask keys its cache of answers with it, so it must be
        the same on every run for the same settings.
        """

    def usage(self) -> AbstractContextManager[UsageCollector]:
        """
        A context manager yielding a UsageCollector, which holds the usage of
        every model call this backend made inside the block once it exits.
        """
