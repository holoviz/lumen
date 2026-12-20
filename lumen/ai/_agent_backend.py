"""
The agent backend: a pydantic-ai model answers on a FlowDash dashboard,
through lumen.agent's AgentSession, one session per conversation.
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import weakref

from contextlib import closing, contextmanager, suppress
from typing import TYPE_CHECKING, Any

import sqlglot

from pydantic import TypeAdapter, ValidationError, create_model
from sqlglot import exp

from ..config import SOURCE_TABLE_SEPARATOR
from ..data.utils import format_error
from ..sources.data import joins_grids
from ..sources.xarray_sql import XArraySQLSource
from ..util import as_pandas, log
from .models import _shapes, model_fingerprint, shared_rows
from .usage import UsageCollector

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
    The answer's chart as the Lumen ``VegaLiteView`` that ``lumen.ai``'s
    ``Answer`` draws and exports, over the pipeline the turn answered with.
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


def model_identity(model: Model) -> str:
    """
    What a model client is: its class, model name, endpoint and settings
    (see model_fingerprint) and a digest of its key, never the key itself.
    """
    try:
        key = getattr(getattr(model, "client", None), "api_key", None)
    except Exception:
        key = None
    digest = hashlib.sha256(str(key).encode()).hexdigest()[:16] if key else ""
    return f"{model_fingerprint(model)}\0{digest}"


def data_revision(source: Source | None) -> int:
    """How often a source's mirrored Pipelines have changed the rows it holds; 0 for one that mirrors none."""
    return getattr(source, "mirror_revision", 0)


def sharing_level() -> tuple[str, bool]:
    from .sharing import sharing

    return (sharing.share, sharing.mask_pii)


@contextmanager
def policy_changes():
    """Yields a list that gets an entry each time the sharing level changes while the block runs."""
    from .sharing import sharing

    changes: list[tuple[str, bool]] = []
    watcher = sharing.param.watch(lambda *events: changes.append(sharing_level()), ["share", "mask_pii"])
    try:
        yield changes
    finally:
        sharing.param.unwatch(watcher)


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

    def detached(self) -> AgentState:
        """These messages without the session, e.g. for the answer cache, which must not keep sessions open."""
        return AgentState(None, self.seen, self.scope)


def questions_only(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """
    The user's own questions in messages, without the replies, SQL or rows
    sent with them, for a conversation that goes on under another identity.
    """
    return [{"role": "user", "content": m.get("question", m["content"])} for m in messages if m["role"] == "user"]


def _close_later(session: AgentSession) -> None:
    """Close session on the loop it was made on, from whichever thread collects it."""
    from .answer import _loop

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


class AgentBackend:
    """
    Answers with Lumen's FlowDash agent on a pydantic-ai model. Each answer
    holds copies of its pipeline and chart, so they outlive the session.
    """

    def __init__(
        self, model: Model, source: Source | None, visible_slugs: set[str] | None = None, *,
        max_rows: int | None = 1_000_000, documents: DocumentLibrary | None = None, allow_document_text: bool = False,
        requested: Any = _PINNED,
    ):
        self.max_rows = max_rows
        self.model = model
        # The model as the caller gave it (None for the configured default), which follow-ups resolve again
        self.requested = model if requested is _PINNED else requested
        self.source = source
        self.visible_slugs = visible_slugs
        self._scopes: list[UsageCollector] = []
        self.document_access = None
        if documents is not None:
            from ..agent.documents import DocumentAccess

            self.document_access = DocumentAccess(documents, model, allow_document_text)

    def _instructions(self) -> str:
        if self.visible_slugs is None:
            return ""
        tables = sorted(slug.split(SOURCE_TABLE_SEPARATOR, 1)[-1] for slug in self.visible_slugs)
        return f"Answer from the table{'s' if len(tables) > 1 else ''} {', '.join(tables)} only."

    def _session(self, identity: tuple) -> Conversation:
        from ..agent import AgentSession
        from ..flowdash.nodes import set_row_ceiling

        if (access := self.document_access) is not None:
            # Even alongside a Pipeline, document tools must not see the underlying
            # source's other tables or acquire dashboard editing tools.
            return Conversation(AgentSession(
                None, self.model, documents=access.library, allow_document_text=access.permits(self.model),
            ))
        session = AgentSession(self.source, self.model, instructions=self._instructions())
        set_row_ceiling(session.editor, self.max_rows if self.max_rows is not None else 2**63 - 1)
        if self.visible_slugs is not None:
            self._keep_to_visible(session)
        conversation = Conversation(session)
        conversation.binding = identity
        return conversation

    def identity(self) -> tuple:
        """
        Everything that decides what the model may see, as it is now: the
        model client (what it is and which object), the data (which source
        and the revision of the rows it mirrors, so a changed filter or
        transform counts), the tables it may read, the row ceiling and the
        sharing level. A session, its history and its answers' rows belong
        to the identity they were made under, and a turn under any other
        starts afresh. Take it once per turn, before anything is sent.
        """
        slugs = None if self.visible_slugs is None else tuple(sorted(self.visible_slugs))
        return (
            model_identity(self.model), Same(self.model), Same(self.source), data_revision(self.source),
            slugs, self.max_rows, sharing_level(),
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

    def _count(self, usage: UsageCollector) -> None:
        for scope in self._scopes:
            for record in usage.records:
                scope.add(record)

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

        prompt = messages[-1]["content"]
        with closing(self._session(identity)) as conversation:
            turn = await conversation.session.ask(prompt, previous=state.previous if state else None)
            parts = answer_parts(conversation.session, turn)
        context = AgentState(None, [], scope=identity)
        context.previous = (prompt, parts.citations)
        return context, parts, None

    async def _data_turn(
        self, state: AgentState | None, messages: list[dict[str, str]], identity: tuple,
    ) -> tuple[AgentState, AnswerParts, Any]:
        from ..agent import answer_parts
        from ..agent.headless import answer_shown
        from .answer import step_title_callback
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
            # Replies, SQL and rows were shared with another model, about other data or under
            # another sharing level, so only the questions carry over
            messages, state = questions_only(messages), None
        with policy_changes() as changes:
            if self.document_access is not None:
                context, parts, shown = await self._document_turn(state, messages, identity)
            else:
                context, parts, shown = await self._data_turn(state, messages, identity)
        if changes or sharing_level() != identity[-1]:
            # The sharing level changed during the turn, so no one level covers what was sent and
            # replied: the session and its history go no further, and later turns start afresh
            context.scope = None
            if context.conversation is not None:
                context.conversation.binding = None
        self._count(parts.usage)
        failed = parts.status != "success"
        if not failed and not parts.value.strip() and parts.pipeline is None:
            failed, parts.error = True, "The agent finished without querying the data or writing an answer."
        if not failed and (outside := self._outside(parts)):
            # A backstop: the session's catalog already turns the other tables off
            failed, parts.error = True, f"The agent read {', '.join(outside)}, which this question is not about."
        if self.document_access is None and (isinstance(self.source, XArraySQLSource) or joins_grids(self.source)):
            note = "Grid charts are not available yet. Ask for a table or plot the data with xarray."
            if failed:
                parts.error = f"{parts.error} {note}"
            elif parts.spec is None:
                parts.value = f"{parts.value}\n\n{note}".strip()
        view = _chart_view(parts)
        if view is not None and (dense := _density_view(view, parts.pipeline)) is not view:
            view, parts.spec = dense, None
        answer = Answer(
            plan=Plan.from_calls(question, parts.steps),
            _backend=self, citations=tuple(parts.citations), context=context, data=data, llm=self.requested,
            error=parts.error, pipeline=parts.pipeline, question=question, source=self.source,
            spec=parts.spec, sql=parts.sql, status="error" if failed else "success",
            truncated_at=_row_cap_hit(parts.pipeline), usage=parts.usage, view=view,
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
        question = instruction if self.document_access is not None else answer.question
        refined = await self._turn(state, question, messages, answer._data)
        refined._conversation = answer._conversation
        refined._history = ([], state) if self.document_access is not None else answer._history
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
        content = f"Question: {answer.question}\n\nAnswer: {answer.value}"
        if df is not None and (rows := await shared_rows(answer, df.head(20))) is not None:
            csv = rows.to_csv(index=False, lineterminator="\n")
            content += f"\n\nThe data the answer was written from:\n{csv}"
        agent = Agent(
            self.model, output_type=create_model("Result", result=(returns, ...)),
            instructions=f"Give the answer as {name}, using only the answer and data given.",
        )
        try:
            result = await agent.run(content)
        except MissingRecording:
            raise
        except Exception as e:
            answer.param.update(status="error", error=f"The answer could not be read as {name}: {format_error(e)}")
            return
        from pydantic_ai.messages import ModelResponse

        usage = _turn_usage(m for m in result.all_messages() if isinstance(m, ModelResponse))
        self._count(usage)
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

    def fingerprint(self) -> str:
        """
        The model's settings, the backend and the tables the agent is told to
        answer from. lumen.agent's prompts and tools are not in it, so a cached
        answer outlives a change to them within one process.
        """
        return "\0".join(("agent", model_fingerprint(self.model), self._instructions(), str(self.max_rows)))

    @contextmanager
    def usage(self):
        collector = UsageCollector()
        self._scopes.append(collector)
        try:
            yield collector
        finally:
            self._scopes.remove(collector)
