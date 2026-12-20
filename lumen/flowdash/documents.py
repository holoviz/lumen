"""A single local PDF folder, served without the project's routes or shared state."""

from __future__ import annotations

import asyncio
import re

from importlib.util import find_spec
from typing import TYPE_CHECKING

import panel as pn

from panel_agents import RunState, events as ev
from panel_agents.adapters.pydantic_ai import AgentRunner
from panel_flowdash import FlowDash, MemoryAssetStore
from panel_flowdash.agent import DashboardOps, FlowDashDeps
from panel_flowdash.asset_store import CHAT_KIND
from panel_flowdash.home import DataChip, chat_scope, set_chat_scope
from panel_flowdash.ui.text import escape_markdown
from pydantic_ai.exceptions import RunCancelled, UserError

from ..documents import DocumentError, DocumentLibrary
from .app import lumen_explore_agent

# lumen.agent loads parts of lumen.ai, which importing lumen.flowdash must not,
# so it is imported where a session uses it.
if TYPE_CHECKING:
    from ..agent.documents import DocumentTurn

_FOLDER = DataChip(id="documents", label="Local PDFs")


def _chat_text(text: str) -> str:
    """Keep chat text literal, including URL punctuation and math delimiters."""
    return re.sub(r'''([\\`*_{}\[\]()#+\-.!|<>~$&:"'=])''', r"\\\1", text)


def _answer(output: str, turn: DocumentTurn) -> str:
    parts = [_chat_text(output)]
    if turn.citations:
        parts.append("**Sources**")
        for number, citation in enumerate(turn.citations, 1):
            title = " ".join(citation.title.split())
            quote = " ".join(citation.quote.split())
            suffix = "…" if len(quote) > 240 else ""
            parts.append(_chat_text(
                f'[{number}] {title}, page {citation.page}\n\n“{quote[:240]}”{suffix}'
            ))
    elif turn.searches:
        terms = ", ".join(f'“{query}”' for query in turn.searches)
        parts.append(_chat_text(f"Searched the local PDFs for {terms}."))
    return "\n\n".join(parts)


def _document_page(root: str, model: str):
    headers = {key.lower(): value for key, value in pn.state.headers.items()}
    host, separator, port = str(headers.get("host", "")).strip().partition(":")
    local = host.lower() in ("localhost", "127.0.0.1")
    valid_port = not separator or (re.fullmatch(r"[0-9]{1,5}", port) and 1 <= int(port) <= 65535)
    proxy_headers = ("forwarded", "x-forwarded-", "x-auth-", "x-remote-", "x-real-ip", "authorization")
    if not local or not valid_port or "via" in headers or any(key.startswith(proxy_headers) for key in headers):
        return pn.ui.Alert("Local PDF chat cannot run behind a proxy.", severity="error")

    enable = pn.ui.Button(label="Enable document chat", icon="description", variant="contained", color="primary")
    error = pn.ui.Alert(severity="error", visible=False, sizing_mode="stretch_width")
    consent = pn.ui.Container(
        pn.ui.Paper(
            pn.ui.Typography("Ask about local PDFs", variant="h5"),
            pn.ui.Typography(
                "Lumen reads PDFs on this computer and keeps this chat in memory until the session ends. "
                "Anyone who can reach this server can read the folder. Use it only on a trusted, single-user computer."
            ),
            pn.ui.Typography(
                f"Enabling sends your questions, PDF filenames and passages to **{escape_markdown(model)}**. "
                "The model may run remotely and its provider may keep this data."
            ),
            enable, error, sx={"p": 3, "gap": 1}, sizing_mode="stretch_width",
        ), width_option="sm", margin=(48, 0), sizing_mode="stretch_width",
    )
    main = pn.ui.Column(consent, sizing_mode="stretch_both")
    runner = None

    def close():
        nonlocal runner
        if runner is not None:
            runner.close()
            runner = None

    def back():
        close()
        error.param.update(object="", visible=False)
        main.objects = [consent]

    def start(_event):
        from ..agent.documents import WITHHELD, DocumentAccess

        nonlocal runner
        if runner is not None:
            return
        error.param.update(object="", visible=False)
        try:
            agent = lumen_explore_agent(model, documents=True)
            library = DocumentLibrary.from_folder(root)
        except (ValueError, ImportError, OSError, UserError):  # cleanup: ignore[silent-except] Show the error inline.
            error.param.update(object="Check the PDF folder and model configuration, then try again.", visible=True)
            return
        try:
            access = DocumentAccess(library, agent.model, allowed=True)
            if not access.permits(agent.model):
                error.param.update(object=WITHHELD, visible=True)
                return
            store = MemoryAssetStore()
            chat = store.create_asset("local", "Ask about local PDFs", kind=CHAT_KIND)
            set_chat_scope(chat, [_FOLDER])
            editor = FlowDash(user="local", store=store, dashboard=chat, history=False)
            runner = _DocumentRunner(editor, agent, access)
        finally:
            if runner is None:
                library.close()
        feed = editor.explore_feed
        with pn.io.hold():
            feed.page_actions["back"] = back
            feed.scope_chip.button.disabled = True
            feed.attach(runner)
            feed.chat.on_trace = None
            feed.chat.feed.active_widget.placeholder = "Ask about your PDFs…"
            feed.shown = True
            main.objects = [feed]

    enable.on_click(start)
    pn.state.on_session_destroyed(lambda session_context: close())
    return pn.ui.Page(title="Lumen · Ask", main=[main])


def document_routes(root: str, model: str):
    """Check startup requirements without retaining a handle across sessions."""
    if find_spec("pypdfium2") is None or find_spec("pypdf") is None:
        raise ValueError("Install lumen[docs] to use --documents.")
    try:
        with DocumentLibrary.from_folder(root):
            pass
    except (OSError, ValueError):
        raise ValueError("--documents requires a readable local directory without symbolic links.") from None
    return {"/": lambda: _document_page(root, model)}


class _DocumentState(RunState):
    """Stream fixed step labels, then publish the validated answer to Explore.

    The normal runner streams drafts, tool arguments, results and model errors.
    Even the prompt can contain private evidence reissued for a follow-up.
    Filter before RunState records events or notifies the feed.
    """

    turn: DocumentTurn | None = None

    def _message(self, role, content):
        run_id = self.turn.run_id
        message_id = f"{run_id}-{role}"
        super().apply(ev.TextMessageStart(message_id=message_id, run_id=run_id, role=role))
        super().apply(ev.TextMessageContent(message_id=message_id, run_id=run_id, delta=content))
        super().apply(ev.TextMessageEnd(message_id=message_id, run_id=run_id))

    def start(self, turn, question):
        self.turn = turn
        self._steps = {}
        self._step_count = 0
        self._message("user", _chat_text(question))
        super().apply(ev.RunStarted(run_id=turn.run_id))

    def finish(self, text):
        self._message("assistant", text)
        super().apply(ev.RunFinished(run_id=self.turn.run_id))
        self.turn = None
        self._steps.clear()

    def apply(self, event, notify=True):
        from ..agent.step_text import DOCUMENT_STEPS

        if self.turn is None or event.run_id != self.turn.run_id:
            return
        # Even the call IDs can be model-supplied. Keep them out of the chat.
        if isinstance(event, ev.ToolCallStart) and event.tool_name in DOCUMENT_STEPS:
            key = f"{event.run_id}-{self._step_count}"
            self._step_count += 1
            self._steps[event.tool_call_id] = key
            super().apply(ev.ToolCallStart(run_id=event.run_id, tool_call_id=key, tool_name=event.tool_name), notify)
            super().apply(ev.ToolCallEnd(run_id=event.run_id, tool_call_id=key), notify)
        elif isinstance(event, ev.ToolCallResult) and event.tool_call_id in self._steps:
            failed = event.is_error or self.turn.outcomes.get(event.tool_call_id) == "error"
            super().apply(ev.ToolCallResult(
                run_id=event.run_id, tool_call_id=self._steps[event.tool_call_id], is_error=failed,
            ), notify)


class _DocumentRunner(AgentRunner):
    def __init__(self, editor, agent, access):
        deps = FlowDashDeps(DashboardOps(editor), surface="explore")
        super().__init__(agent, state=_DocumentState(), deps=deps)
        self.access = access
        self._previous = ("", [])

    async def run(self, prompt):
        from ..agent.documents import (
            DOCUMENTS_KEY, STALE, WITHHELD, DocumentTurn,
        )
        from ..agent.history import document_prompt

        editor = self.deps.ops.editor
        if self.access is None or DOCUMENTS_KEY in editor.context:
            return
        access, model = self.access, self.agent.model
        turn = DocumentTurn(access, model, prompt)
        editor.context[DOCUMENTS_KEY] = turn
        previous, citations = self._previous
        self._previous = ("", [])
        self.state.start(turn, prompt)
        self.deps.start_request()
        message = "Document request failed. Please try again."
        try:
            if not access.permits(model) or chat_scope(editor.dashboard) != [_FOLDER]:
                message = WITHHELD
                return
            evidence = await turn.reissue(citations, previous)
            output = await super().run(document_prompt(prompt, previous, evidence), run_id=turn.run_id, model=model)
            if isinstance(self.error, RunCancelled):
                message = "Run cancelled."
            elif self.access is None or not access.permits(model) or not await turn.current():
                message = STALE
            elif self.error is None and output is not None:
                message = _answer(output, turn)
                self._previous = (prompt, turn.citations.copy())
        except asyncio.CancelledError:
            message = "Run cancelled."
            raise
        except DocumentError:
            message = STALE
        finally:
            self.clear()
            # AgentRunner keeps arguments for approval checks even with no approval policy.
            self._validated.clear()
            self.deps.end_request()
            editor.context.pop(DOCUMENTS_KEY, None)
            self.state.finish(message)

    def close(self):
        from ..agent.documents import DOCUMENTS_KEY

        super().close()
        self._previous = ("", [])
        if self.access is None:
            return
        self.access.library.close()
        self.access = None
        editor = self.deps.ops.editor
        editor.context.pop(DOCUMENTS_KEY, None)
        editor.dispose()
