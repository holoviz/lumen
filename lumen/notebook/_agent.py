"""
The agent backend: a pydantic-ai model answers on a FlowDash dashboard,
through lumen.agent's AgentSession, one session per conversation.
"""
from __future__ import annotations

import asyncio
import copy
import weakref

from contextlib import asynccontextmanager, contextmanager, suppress
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

import sqlglot

from pydantic import TypeAdapter, ValidationError, create_model
from pydantic_ai.models.wrapper import WrapperModel
from sqlglot import exp

from ..config import SOURCE_TABLE_SEPARATOR
from ..data.utils import format_error
from ..model_identity import model_identity
from ..sources.xarray_sql import XArraySQLSource
from ..usage import UsageCollector
from ..util import as_pandas, log
from ._bridge import _loop, step_title_callback
from ._grid import Grid
from .models import _shapes, shared_rows

if TYPE_CHECKING:
    from pydantic_ai.models import Model

    from ..agent.citations import Citation
    from ..agent.headless import AgentSession, AnswerParts
    from ..documents import DocumentLibrary
    from ..pipeline import Pipeline
    from ..sources import Source
    from ..sources.data import DataT
    from .answer import Answer


#: AgentBackend's requested default: the model given is the one follow-ups use
_PINNED: Any = object()


def _chart_view(parts: Any) -> Any:
    """
    The answer's chart as the Lumen ``VegaLiteView`` that ``Answer`` draws
    and exports, over the pipeline the turn answered with.
    """
    if parts.spec is None or parts.pipeline is None:
        return None
    from ..views.base import VegaLiteView

    return VegaLiteView(pipeline=parts.pipeline, spec=copy.deepcopy(parts.spec))


class Same:
    """
    An object in an identity, equal only to itself: holding it keeps its
    id from being reused while the identity lives.
    """

    __slots__ = ("obj",)

    def __init__(self, obj: Any):
        self.obj = obj

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Same) and other.obj is self.obj

    def __hash__(self) -> int:
        return id(self.obj)

    def __repr__(self) -> str:
        return f"Same({type(self.obj).__name__} at {id(self.obj):#x})"


def sharing_level() -> tuple[str, bool]:
    from ..data.sharing import sharing

    return (sharing.share, sharing.mask_pii)


@contextmanager
def policy_changes():
    """Yields a list that gets an entry each time the sharing level changes while the block runs."""
    from ..data.sharing import sharing

    changes: list[tuple[str, bool]] = []
    watcher = sharing.param.watch(lambda *events: changes.append(sharing_level()), ["share", "mask_pii"])
    try:
        yield changes
    finally:
        sharing.param.unwatch(watcher)


class PolicyChanged(RuntimeError):
    """The sharing level changed while a turn ran, so the turn sends nothing more."""


class TurnPolicy:
    """
    The sharing level a turn runs under. Every model request of the turn
    checks it first, so nothing read under another level is ever sent.
    """

    def __init__(self, level: tuple[str, bool]):
        self.level = level
        # Whether the level changed during the turn, even there and back, and whether that stopped a request
        self.changed = sharing_level() != level
        self.stopped = False

    def check(self) -> None:
        if self.changed or sharing_level() != self.level:
            self.changed = self.stopped = True
            raise PolicyChanged(
                "The data sharing settings changed while Lumen was answering, so it stopped. Ask again."
            )


_turn_policy: ContextVar[TurnPolicy | None] = ContextVar("lumen_turn_policy", default=None)


@contextmanager
def held_policy(level: tuple[str, bool]):
    """
    Run the block as one turn under the sharing level given, yielding its
    TurnPolicy. Within another such block, a change the outer one saw, or
    another level, counts as a change in this one too.
    """
    from ..data.sharing import sharing

    outer = _turn_policy.get()
    policy = TurnPolicy(level)
    if outer is not None and (outer.changed or outer.level != level):
        policy.changed = True

    def changed(*events):
        policy.changed = True

    watcher = sharing.param.watch(changed, ["share", "mask_pii"])
    token = _turn_policy.set(policy)
    try:
        yield policy
    finally:
        _turn_policy.reset(token)
        sharing.param.unwatch(watcher)


class PolicyGuard(WrapperModel):
    """Sends a request only while the sharing level is still the one its turn runs under (see held_policy)."""

    def _check(self) -> None:
        if (policy := _turn_policy.get()) is not None:
            policy.check()

    async def request(self, *args, **kwargs):
        self._check()
        return await super().request(*args, **kwargs)

    @asynccontextmanager
    async def request_stream(self, *args, **kwargs):
        self._check()
        async with super().request_stream(*args, **kwargs) as stream:
            yield stream


class Conversation:
    """
    The agent backend's state: the session a conversation runs in and the
    messages it has seen. The session stays open while an Answer or a Chat
    holds this, and closes once nothing does.
    """

    def __init__(self, session: AgentSession):
        self.session = session
        self.seen: list[dict[str, str]] = []
        # The identity the session was made for (see AgentBackend.identity); a turn for any other starts a new one
        self.binding: tuple | None = None
        self._close = weakref.finalize(self, _close_later, session)
        # Nothing outside the process to release at exit
        self._close.atexit = False

    def close(self) -> None:
        self._close()


class AgentState:
    """
    An answer's place in a conversation: the conversation and the messages
    it had seen when the answer was made. Several answers share one
    conversation, so only the one at its tip goes on in its session; the
    others start a new session from their messages.
    """

    def __init__(
        self, conversation: Conversation | None, seen: list[dict[str, str]], scope: tuple | None = None,
    ):
        self.conversation = conversation
        self.seen = list(seen)
        self.previous: tuple[str, list[Citation]] | None = None
        # The identity the replies, SQL and rows in seen were written under (see AgentBackend.identity).
        # None when nothing tells, e.g. the sharing level changed during the turn: then nothing carries.
        self.scope = scope

    def carries_to(self, identity: tuple) -> bool:
        """
        Whether the replies, SQL and rows in seen, and the rows of the
        answer they made, may go on to a turn with this identity: the same
        model client, data, tables, row ceiling and sharing level.
        """
        return self.scope is not None and self.scope == identity

    def live(self, binding: tuple | None = None) -> Conversation | None:
        """
        The conversation, if its session has seen exactly these messages
        since and was made for this identity.
        """
        conversation = self.conversation
        if conversation is not None and conversation.seen == self.seen and conversation.binding == binding:
            return conversation
        return None



def _close_later(session: AgentSession) -> None:
    """Close session on the loop it was made on, from whichever thread collects it."""
    def close():
        try:
            session.close()
        except Exception as e:
            log.debug(f"Closing an agent session failed: {e}")

    loop = _loop()
    try:
        running = asyncio.get_running_loop()
    except RuntimeError:
        running = None
    if running is loop or not loop.is_running():
        close()
        return
    try:
        loop.call_soon_threadsafe(close)
    except RuntimeError:
        close()


def _render(messages: list[dict[str, str]]) -> str:
    """The prompt for messages: the last one's text, after the earlier ones as a transcript."""
    *earlier, last = messages
    if not earlier:
        return last["content"]
    transcript = "\n\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in earlier)
    return f"Earlier in this conversation:\n\n{transcript}\n\n{last['content']}"


def _unseen(seen: list[dict[str, str]], messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """The messages after the part of messages the session has seen, at least the last one."""
    common = 0
    for a, b in zip(seen, messages, strict=False):
        if a != b:
            break
        common += 1
    return messages[min(common, len(messages) - 1):]


def identity_level(identity: tuple) -> str:
    """The sharing level of an identity (see AgentBackend.identity), the part it ends with."""
    return identity[-1]


class AgentBackend:
    """
    Answers with Lumen's FlowDash agent on a pydantic-ai model. Each answer
    holds copies of its pipeline and chart, so they outlive the session.
    """

    def __init__(
        self, model: Model, source: Source | None, visible_slugs: set[str] | None = None, *,
        max_rows: int | None = 1_000_000, documents: DocumentLibrary | None = None, allow_document_text: bool = False,
        requested: Any = _PINNED, data_state: tuple = (),
    ):
        self.max_rows = max_rows
        self.model = model
        # The model as the caller gave it (None for the configured default), which follow-ups resolve again
        self.requested = model if requested is _PINNED else requested
        self.source = source
        self.visible_slugs = visible_slugs
        # What decides the rows the data asked holds, as it was when this backend was made (see answer._data_state)
        self.data_state = data_state
        self.allow_document_text = allow_document_text
        self.document_access = None
        if documents is not None:
            from ..agent.documents import DocumentAccess

            self.document_access = DocumentAccess(documents, model, allow_document_text)

    def _instructions(self) -> str:
        instructions = []
        if self.visible_slugs is not None:
            tables = sorted(slug.split(SOURCE_TABLE_SEPARATOR, 1)[-1] for slug in self.visible_slugs)
            instructions.append(f"Answer from the table{'s' if len(tables) > 1 else ''} {', '.join(tables)} only.")
        if isinstance(self.source, XArraySQLSource):
            instructions.append(
                "For a grid map use add_sql alone. The notebook draws the grid from its rows. "
                "Return both spatial dimensions under their original names and one numeric value per cell. "
                "For a slider also return time or a date derived from it. Group by all returned coordinates "
                "when aggregating. Never sample or LIMIT a grid."
            )
        return "\n".join(instructions)

    def _session(self, identity: tuple) -> Conversation:
        from ..agent import AgentSession
        from ..agent.assistant import create_notebook_agent
        from ..agent.headless import streamable
        from ..flowdash.nodes import MAX_ROW_CEILING, set_row_ceiling

        model = PolicyGuard(streamable(self.model))
        tables = self.visible_slugs if self.visible_slugs is not None else self.source.get_tables()
        agent = create_notebook_agent(model, instructions=self._instructions() or None, joins=len(tables) > 1)
        session = AgentSession(self.source, model, agent=agent)
        set_row_ceiling(session.editor, self.max_rows if self.max_rows is not None else MAX_ROW_CEILING)
        if self.visible_slugs is not None:
            self._keep_to_visible(session)
        conversation = Conversation(session)
        conversation.binding = identity
        return conversation

    def identity(self) -> tuple:
        """
        Everything that decides what the model may see, as it is now: the
        model client (what it is, who it acts as and which object), the data
        (which source, and the state of the Source or Pipeline asked: its
        settings, cache generation, table, filters and their values,
        transforms, predicates and parent pipelines), the tables it
        may read, the row ceiling and the sharing level, always last. A
        session, its history and its answers' rows belong to the identity
        they were made under, and a turn under any other starts afresh. Take
        it once per turn, before anything is sent.
        """
        slugs = None if self.visible_slugs is None else tuple(sorted(self.visible_slugs))
        return (
            model_identity(self.model), Same(self.model), Same(self.source),
            self.data_state, slugs, self.max_rows, sharing_level(),
        )

    def _keep_to_visible(self, session: AgentSession) -> None:
        """
        Turn the source's tables outside the visible ones off for the
        session's agent, so every tool refuses to list, describe or query
        them, as the catalog does for tables an admin turns off.
        """
        from ..flowdash.catalog import CATALOG_KEY, Catalog

        hidden = frozenset(self._hidden().values())
        if hidden:
            session.editor.context[CATALOG_KEY] = Catalog(hidden={session.source_node: hidden})

    def _hidden(self) -> dict[str, str]:
        """The source's tables outside the visible ones, by their lowercased names, as engines match them."""
        visible = {slug.split(SOURCE_TABLE_SEPARATOR, 1)[-1].lower() for slug in self.visible_slugs or ()}
        return {table.lower(): table for table in self.source.get_tables() if table.lower() not in visible}

    def _outside(self, parts: AnswerParts) -> list[str]:
        """
        The source's tables outside the visible ones that the turn's SQL
        reads; all of them when a query that did not fail does not parse,
        since nothing then tells what it read.
        """
        if self.visible_slugs is None:
            return []
        queries = [(parts.sql, True), *((step.arguments.get("sql"), step.status != "error") for step in parts.steps)]
        if not any(sql for sql, _ in queries) or not (hidden := self._hidden()):
            return []
        dialect = getattr(self.source, "dialect", None)
        read = set()
        for sql, ran in queries:
            if not sql:
                continue
            try:
                tree = sqlglot.parse_one(sql, read=None if dialect in (None, "any") else dialect)
            except Exception:
                if ran:
                    return sorted(hidden.values())
                continue
            read |= {table.name.lower() for table in tree.find_all(exp.Table)}
        return sorted(hidden[name] for name in read & hidden.keys())

    async def _document_turn(
        self, state: AgentState | None, messages: list[dict[str, str]], identity: tuple,
    ) -> tuple[AgentState, AnswerParts, None]:
        """
        The document runner clears its history after every turn. Keep only
        what it can reissue, so branches never replay assistant text.
        """
        from ..agent import answer_parts
        from ..agent.documents import WITHHELD
        from ..agent.headless import DocumentAgentSession, TurnResult

        prompt = messages[-1]["content"]
        access = self.document_access
        if not access.permits(self.model):
            turn, session = TurnResult(prompt, None, "", [], error=WITHHELD), None
        else:
            # Even alongside a Pipeline, document tools must not see the underlying
            # source's other tables or acquire dashboard editing tools.
            session = DocumentAgentSession(self.model, access.library, allow_document_text=True)
        try:
            if session is not None:
                turn = await session.ask(prompt, previous=state.previous if state else None)
            parts = answer_parts(None, turn)
        finally:
            if session is not None:
                session.close()
        context = AgentState(None, [], scope=identity)
        context.previous = (prompt, parts.citations)
        return context, parts, None

    async def _data_turn(
        self, state: AgentState | None, messages: list[dict[str, str]], identity: tuple,
    ) -> tuple[AgentState, AnswerParts, Any]:
        from ..agent import answer_parts
        from ..agent.headless import answer_shown
        from .testing import MissingRecording

        conversation = None if state is None else state.live(identity)
        if conversation is None:
            conversation = self._session(identity)
        session = conversation.session
        progress = step_title_callback.get()
        if progress is not None:
            from panel_agents.events import ToolCallStart

            def on_event(event):
                if isinstance(event, ToolCallStart):
                    progress(event.tool_name)

            unsubscribe = session.runner.state.subscribe(on_event)
        try:
            turn = await session.ask(_render(_unseen(conversation.seen, messages)))
        finally:
            if progress is not None:
                unsubscribe()
        if isinstance(session.runner.error, MissingRecording):
            raise session.runner.error
        parts = answer_parts(session, turn)
        shown = await answer_shown(session, parts)
        conversation.seen = [*messages, {"role": "assistant", "content": parts.value}]
        context = AgentState(conversation, conversation.seen, scope=identity)
        return context, parts, shown

    async def _turn(
        self, state: AgentState | None, question: str, messages: list[dict[str, str]],
        data: DataT | Pipeline | None, identity: tuple | None = None,
    ) -> Answer:
        """
        One turn on the session of state if it is at its tip and was made
        for identity, sending only the messages it has not seen, else on a
        new session with messages as a transcript.
        """
        from .answer import (
            Answer, Plan, _density_view, _row_cap_hit,
        )

        identity = self.identity() if identity is None else identity
        if state is not None and not state.carries_to(identity):
            # The conversation so far went to another model, was about other data or was shared under
            # another sharing level, and the user's own messages can hold the data too: only this
            # turn's request goes
            messages, state = messages[len(state.seen):] or messages[-1:], None
        with held_policy(identity_level(identity)) as policy:
            if self.document_access is not None:
                context, parts, shown = await self._document_turn(state, messages, identity)
            else:
                context, parts, shown = await self._data_turn(state, messages, identity)
        if policy.changed:
            # No one level covers what was sent and replied: the session and its history go no
            # further, and later turns start afresh
            context.scope = None
            if context.conversation is not None:
                context.conversation.binding = None
        failed = parts.status != "success"
        if policy.stopped:
            failed, parts.error = True, (
                "The data sharing settings changed while Lumen was answering, so it stopped. Ask again."
            )
        if not failed and not parts.value.strip() and parts.pipeline is None:
            failed, parts.error = True, "The agent finished without querying the data or writing an answer."
        if not failed and (outside := self._outside(parts)):
            # A backstop: the session's catalog already turns the other tables off
            failed, parts.error = True, f"The agent read {', '.join(outside)}, which this question is not about."
        truncated_at = _row_cap_hit(parts.pipeline)
        view = _chart_view(parts)
        if (
            not failed and view is None and parts.pipeline is not None
            and isinstance(parts.pipeline.source, XArraySQLSource)
            and not any(step.tool == "add_table" for step in parts.steps)
            and (grid := Grid.from_pipeline(parts.pipeline)) is not None
        ):
            if truncated_at is not None:
                parts.value = f"{parts.value}\n\nNo grid drawn because the row limit cut the result short.".strip()
            elif grid.complete():
                view = grid.view()
            else:
                reason = "the query returned no rows" if grid.frame.empty else "the result needs one row per cell at every step"
                parts.value = f"{parts.value}\n\nNo grid drawn: {reason}.".strip()
        if view is not None and (dense := _density_view(view, parts.pipeline)) is not view:
            view, parts.spec = dense, None
        answer = Answer(
            plan=Plan.from_calls(question, parts.steps),
            _backend=self, citations=tuple(parts.citations), context=context, data=data, llm=self.requested,
            error=parts.error, pipeline=parts.pipeline, question=question, source=self.source,
            spec=parts.spec, sql=parts.sql, status="error" if failed else "success",
            truncated_at=truncated_at, usage=parts.usage, view=view,
            value=parts.value or (f"Lumen could not answer {question!r}." if failed else ""),
        )
        answer._shown = shown
        return answer

    async def respond(
        self, question: str, messages: list[dict[str, str]], state: AgentState | None = None, *,
        data: DataT | Pipeline | None = None, identity: tuple | None = None,
    ) -> tuple[Answer, AgentState]:
        """
        Continue the session at its tip or start a new one from the messages,
        under identity, the one the caller took for this turn, or else now.
        """
        answer = await self._turn(state, question, messages, data, identity)
        return answer, answer._context

    async def refine(self, answer: Answer, instruction: str) -> Answer:
        """
        A follow-up turn asking for the change, after the conversation as it
        stood when answer was made. The agent may query the data again.
        """
        if answer.status == "error":
            raise ValueError("This answer failed. Use answer.retry() to ask again.")
        state = answer._context
        if not isinstance(state, AgentState):
            raise ValueError("refine needs the conversation this answer was made in.")
        messages = [*state.seen, {"role": "user", "content": instruction}]
        identity = self.identity()
        if not state.carries_to(identity):
            # A new session that hears only the instruction: it is the question later turns on this
            # answer repeat, and nothing asked or replied before it goes with them
            question, history = instruction, ([], None)
        elif self.document_access is not None:
            question, history = instruction, ([], state)
        else:
            question, history = answer.question, answer._history
        refined = await self._turn(state, question, messages, answer._data, identity)
        refined._conversation = answer._conversation
        refined._history = history
        return refined

    async def typed(self, answer: Answer, returns: Any) -> None:
        """
        Fill answer.result as the type returns: from the data when it is in
        a shape the type takes, else with one structured agent run.
        """
        from pydantic_ai import Agent

        from ..agent.headless import _turn_usage
        from .testing import MissingRecording

        answer._returns = returns
        if answer.status != "success":
            return
        adapter = TypeAdapter(returns)
        df = None if answer.pipeline is None else as_pandas(answer.pipeline.data)
        for shape in _shapes(df):
            with suppress(ValidationError):
                answer.result = adapter.validate_python(shape)
                return
        name = getattr(returns, "__name__", repr(returns))
        state = getattr(answer, "_context", None)
        # The level the answer was made under; None when it changed during that turn
        level = sharing_level() if not isinstance(state, AgentState) else None if state.scope is None else identity_level(state.scope)
        try:
            if level is None:
                raise PolicyChanged("The data sharing settings changed while Lumen was answering. Ask again.")
            with held_policy(level):
                content = f"Question: {answer.question}\n\nAnswer: {answer.value}"
                if df is not None and (rows := await shared_rows(answer, df.head(20))) is not None:
                    csv = rows.to_csv(index=False, lineterminator="\n")
                    content += f"\n\nThe data the answer was written from:\n{csv}"
                agent = Agent(
                    PolicyGuard(self.model), output_type=create_model("Result", result=(returns, ...)),
                    instructions=f"Give the answer as {name}, using only the answer and data given.",
                )
                result = await agent.run(content)
        except MissingRecording:
            raise
        except Exception as e:
            answer.param.update(status="error", error=f"The answer could not be read as {name}: {format_error(e)}")
            return
        from pydantic_ai.messages import ModelResponse

        usage = _turn_usage(m for m in result.all_messages() if isinstance(m, ModelResponse))
        if answer.usage is None:
            answer.usage = UsageCollector()
        for record in usage.records:
            answer.usage.add(record)
        answer.result = result.output.result

    def explore(self, answer: Answer, **params) -> Any:
        """
        The FlowDash editor of the answer's session, on its Explore view. The
        dashboard is the conversation's as it is now, later turns included.
        An answer no session holds, e.g. from the cache, gets a new session
        with its query as a SQL node. Either only while this backend has the
        identity the answer was made under: its dashboard belongs to that
        model and data.
        """
        if self.document_access is not None:
            raise NotImplementedError("Document answers are read-only. Use answer.open_citation(index) instead.")
        state = answer._context
        if not isinstance(state, AgentState):
            raise ValueError("explore needs the conversation this answer was made in.")
        identity = self.identity()
        if not state.carries_to(identity):
            raise ValueError(
                "The model, data or sharing settings changed since this answer was made. "
                "Ask again to explore the data as it is now."
            )
        conversation = state.conversation
        if conversation is None or conversation.binding != identity:
            conversation = self._session(identity)
            if answer.sql:
                conversation.session.add_sql("answer", answer.sql)
            # The new session has not seen the messages, so refine still starts afresh
            state.conversation = conversation
        editor = conversation.session.editor
        # The editor keeps the session open while it is shown
        editor._lumen_conversation = conversation
        editor.param.update(explore=True, **params)
        return editor
