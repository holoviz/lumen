"""Project document access and the separate single-user local PDF app."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sqlite3
import threading
import time
import weakref

from collections import Counter
from collections.abc import (
    AsyncIterator, Callable, Mapping, Sequence,
)
from contextlib import ExitStack, asynccontextmanager, contextmanager
from contextvars import Context
from dataclasses import dataclass, field, replace
from functools import partial
from hashlib import blake2s, sha256
from importlib.util import find_spec
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import panel as pn

from bokeh.document import Document as BokehDocument
from bokeh.embed.bundle import extension_dirs
from bokeh.settings import settings
from panel.io.state import set_curdoc
from panel_agents import RunState, events as ev
from panel_agents.adapters.pydantic_ai import AgentRunner
from panel_flowdash import FlowDash, MemoryAssetStore
from panel_flowdash.admin import project_admins
from panel_flowdash.admin.access import (
    admin_names, is_admin, shared_password_sign_in,
)
from panel_flowdash.agent import ChatNotice
from panel_flowdash.app import FlowDashApp
from panel_flowdash.asset_store import CHAT_KIND, AssetStoreError
from panel_flowdash.auth import Identity
from panel_flowdash.home import DataChip, chat_scope, set_chat_scope
from panel_flowdash.permissions import assistant_allowed, effective_auth_config
from panel_flowdash.ui.text import escape_markdown, text_typography
from pydantic_ai.exceptions import UserError

from ..documents import (
    Document, DocumentError, DocumentLibrary, turns as saved_turns,
)
from ..documents._pdf_viewer import pdf_components
from ..documents.chunking import Source
from ..documents.connectors.base import ConnectionDenied
from ..documents.connectors.local import LocalConnector
from ..documents.connectors.upload import Destination, UploadQueue
from ..documents.embeddings import SemanticIndex
from ..documents.extractors import ocr
from ..documents.extractors.base import mime_type, structural_reader
from ..documents.index import PassageIndex, _read, ocr_count
from ..documents.jobs import JobQueue
from ..documents.library import compatible_profile
from ..documents.policy import Access, Policy, unavailable
from ..documents.progress import SyncProgress
from ..documents.publications import Publications
from ..documents.retrieval import IndexedLibrary
from ..documents.store import _CURRENT, Sharing, SQLiteStore
from ..documents.strategy import ReadPolicy
from ..documents.sync import (
    VISIBLE_WORK, SyncJob, prioritize, run_ocr,
)
from ..documents.text import TextEvidence
from .access import can_access
from .app import lumen_explore_agent
from .audit import record_document
from .document_connections import RemoteCollection, RemoteDocuments
from .documents_tables import DocumentTables
from .home import (
    CHIP_SEPARATOR, COLLECTION_PREFIX, DOCUMENT_PREFIX, Scope, attach_home,
    count_text,
)
from .project import (
    DOCUMENT_SECTIONS, DOCUMENT_SESSION, DocumentSettings, Project,
    ProjectError, load_document_project, parse_project,
)

try:
    from panel_flowdash.agent import chat_policy
except ImportError:  # Older FlowDash has no private run boundary.
    chat_policy = None

# Importing lumen.flowdash must not load lumen.ai through lumen.agent.
if TYPE_CHECKING:
    from ..agent.documents import DocumentTurn
    from .connectors import Connector

logger = logging.getLogger(__name__)

PAGE_SIZE = 12
#: The id of the notice above a document chat's composer saying why a question was not sent.
DOCUMENT_NOTICE_ID = "lumen.documents"
_FOLDER = DataChip(id="documents", label="Local PDFs")


def _sync_owners(project, config):
    if config.access.deny_groups:
        return frozenset()
    return frozenset(admin_names(project_admins(project), signed_in=True))


def request_session_fingerprint(request: Any) -> str | None:
    """Stable SHA-256 digest of Panel's signed OAuth login cookies; never stores raw cookies."""
    try:
        from bokeh.server.contexts import _RequestProxy

        proxy_types = tuple(cls for cls in _RequestProxy.__mro__ if cls is not object)
        while isinstance(request, proxy_types):
            request = request._request
    except ImportError:
        pass
    cookies = getattr(request, "cookies", None)
    if not cookies or not pn.config.oauth_provider:
        return None
    user_cookie, token_cookie = cookies.get("user"), cookies.get("id_token")
    if user_cookie is None or token_cookie is None:
        return None
    raw_user = user_cookie.value if hasattr(user_cookie, "value") else str(user_cookie)
    raw_token = token_cookie.value if hasattr(token_cookie, "value") else str(token_cookie)
    if not raw_user or not raw_token:
        return None
    return sha256(f"{pn.config.oauth_provider}\0{raw_user}\0{raw_token}".encode()).hexdigest()


def _library_page(db, row, number, section=None):
    if section is not None:
        return _read(db, row, section)
    # A shorter replacement can invalidate the page a reader has open.
    # SQLite accepts only signed 64-bit integers as locators.
    locators = (number, 1) if 1 < number < 2**63 else (1,)
    for locator in locators:
        try:
            source = _read(db, row, locator)
        except DocumentError as exc:
            if exc.code != "invalid_page":
                raise
        else:
            return source
    # Structural documents have string locators, not numbered PDF pages.
    for index in locators:
        source = db.execute(
            "SELECT locator FROM passage_sources WHERE build=? AND geometry IS NULL ORDER BY rowid LIMIT 1 OFFSET ?",
            (row["build"], index - 1),
        ).fetchone()
        if source:
            return _read(db, row, source[0])
    return None


def _scope_ids(chips):
    return frozenset(c.id for c in chips if c.id.startswith(CHIP_SEPARATOR))


def _selected(files, requested):
    resolved = set()
    selected = []
    for d in files:
        match = requested.intersection((DOCUMENT_PREFIX + d.document_id, COLLECTION_PREFIX + d.collection))
        if match:
            resolved.update(match)
            selected.append(d)
    return tuple(selected) if resolved == requested else ()


def _chat_text(text: str) -> str:
    """Keep chat text literal, including URL punctuation and math delimiters."""
    return re.sub(r'''([\\`*_{}\[\]()#+\-.!|<>~$&:"'=])''', r"\\\1", text)


def _cited_text(output, citations):
    parts = [_chat_text(output)]
    if citations:
        parts.append("**Sources**")
        for number, citation in enumerate(citations, 1):
            title = " ".join(citation.title.split())
            quote = " ".join(citation.quote.split())
            suffix = "…" if len(quote) > 240 else ""
            location = citation.location if isinstance(citation, TextEvidence) else f'page {citation.page}'
            source = f'[{number}] {title}, {location}'
            if not isinstance(citation, TextEvidence) and citation.ocr_confidence is not None:
                source += f' · OCR, lowest word confidence {citation.ocr_confidence:.0f}/100. Check the original.'
            parts.append(_chat_text(
                f'{source}\n\n“{quote[:240]}”{suffix}'
            ))
    return "\n\n".join(parts)


def _answer(output: str, turn: DocumentTurn) -> str:
    parts = [_cited_text(output, turn.citations)]
    if not turn.citations and turn.searches and turn.access.selection is None:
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


def document_app(project, models):
    """Never build a public agent as a fallback for a private project."""
    hooks = ("ChatPolicyApp", "ChatPolicy", "PrivateRun", "PrivateAnswer")
    if not models or not all(callable(getattr(chat_policy, name, None)) for name in hooks):
        return FlowDashApp, dict(agent=False, explore_agent=False)
    from pydantic_ai.models import infer_model

    from ..agent.local import resolve_model

    # Pin a concrete target, not a string that a provider can resolve again later.
    for entry in models:
        try:
            entry["model"] = infer_model(resolve_model(entry["id"]))
        except Exception:
            # Provider constructors raise their own exceptions, sometimes with credentials.
            message = f"Could not load agent model {entry['id']}. Check --agent-model and provider configuration."
            raise ProjectError([project.problem(("documents",), message)]) from None

    class DocumentApp(chat_policy.ChatPolicyApp):
        def __init__(self, **params):
            self.document_chat = _DocumentChat(self, {m["id"]: m["model"] for m in models})
            super().__init__(chat_policy=self.document_chat.policy, **params)

        def _ask_from_home(self, question, chips=(), model_id=None):
            if self.document_chat.session is None:
                return False
            if not chips:
                self._notify("info", "Pick a document, collection or table to ask about.")
                return False
            return super()._ask_from_home(question, chips, model_id)

    factory = partial(lumen_explore_agent, documents=True)
    return DocumentApp, dict(
        home="explore", agent_model=models[0]["id"], agent_models=models,
        agent_factory=factory, explore_agent_factory=factory,
    )


def _remove_periodic_callback(doc, callback, context):
    # Bokeh destroys a session's document, and its callbacks with it, before it runs the destroy hooks.
    if context is None or not context.destroyed:
        doc.remove_periodic_callback(callback)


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
            reason = self.turn.outcome_reasons.get(event.tool_call_id, "") if failed else ""
            super().apply(ev.ToolCallResult(
                run_id=event.run_id, tool_call_id=self._steps[event.tool_call_id],
                content=reason, is_error=failed,
            ), notify)


class _DocumentRunner(AgentRunner):
    """Runs the local PDF chat's document turns, one at a time, on the editor showing them."""

    def __init__(self, editor, agent, access):
        super().__init__(agent, state=_DocumentState(), run_kwargs={"model": agent.model})
        self.editor = editor
        self.access = access
        self.turn = None
        self._previous = ("", [])

    async def run(self, prompt):
        from ..agent.documents import (
            CANCELLED, FAILED, WITHHELD, DocumentTurn, run_document_turn,
        )

        if self.access is None or self.turn is not None:
            return
        access, model = self.access, self.agent.model
        turn = self.turn = DocumentTurn(access, model, prompt)
        previous, self._previous = self._previous, ("", [])
        self.state.start(turn, prompt)
        message = f"{FAILED} Please try again."
        try:
            if chat_scope(self.editor.dashboard) != [_FOLDER]:
                message = WITHHELD
                return
            output, error = await run_document_turn(self, turn, model, previous, run=super().run)
            if error is None:
                message = _answer(output, turn)
                self._previous = (prompt, turn.history())
            elif error != FAILED:
                message = error
        except asyncio.CancelledError:
            message = CANCELLED
            raise
        finally:
            self.clear()
            # AgentRunner keeps arguments for approval checks even with no approval policy.
            self._validated.clear()
            self.turn = None
            self.state.finish(message)

    def close(self):
        super().close()
        self._previous = ("", [])
        if self.access is None:
            return
        self.access.library.close()
        self.access = None
        self.editor.dispose()


@dataclass(frozen=True, repr=False)
class _Rights:
    settings: DocumentSettings
    identity: Identity
    admin: bool
    assistant: bool
    can_sync: bool = False

    @property
    def can_upload(self):
        policy = self.settings.uploads
        if not policy:
            return False
        return self.identity.in_groups(policy.groups) if policy.groups else self.admin

    def upload_access(self, project, collection, document):
        # Bind this grant only to the upload queue, never to sharing or folder sync.
        if self.can_upload and self.access(project, collection, document):
            return Access(self.identity.user, write=True)
        return None

    def delegated_access(self, project, collection, document):
        # Strictly owner-only write grant for a user's own delegated OAuth collection.
        if self.access(project, collection, document):
            return Access(self.identity.user, write=True, admin=False)
        return None

    def access(self, project, collection, document):
        config = self.settings
        if project != config.project_id:
            return None
        rules = (config.access, config.collections.get(collection), config.documents.get(document))
        if all(can_access(rule, self.identity, admin=self.admin) for rule in rules):
            return Access(self.identity.user, write=self.admin, admin=self.admin)
        return None


class _ProjectStore(SQLiteStore):
    """Use one decision for a snapshot, but check it again before commit."""

    _check: Callable[[], frozenset[str] | None] | None = None
    _service: ProjectDocuments
    _rights: _Rights

    def upload_queue(self, *, new_assistant=False):
        if new_assistant and not (self._rights.admin and self._rights.assistant):
            raise unavailable()
        config = self._rights.settings
        store = self.with_access(self._rights.upload_access)
        return UploadQueue(store, config.launcher, config.uploads, config.schedule, new_assistant=new_assistant)

    def _check_removal(self, db, row):
        if self._check is None or self._rights.admin or not self._rights.can_upload:
            return super()._check_removal(db, row)
        if not self.upload_queue().destinations(db, row['collection_id']):
            raise unavailable()

    def _can_purge(self):
        return self._rights.can_upload or super()._can_purge()

    def restore(self, document_id, *, version=None):
        if self._check is None or not self._rights.admin:
            raise unavailable()
        return super().restore(document_id, version=version)

    @contextmanager
    def _recovery_transaction(self, *, write=False):
        # Recheck only the owners whose grants we used, without rereading the project per row.
        required = set()

        def check(row):
            if not self._rights.admin:
                if row['collection_id'] not in destinations or not self._allowed(row):
                    raise unavailable()
                return
            self._recoverable(row)
            if self._rights.identity.user != row["owner"]:
                self._check_owner(row, owners)
                required.add(row["owner"])

        with super().transaction(write=write) as db:
            if not self._check or (owners := self._check()) is None:
                raise unavailable()
            destinations = {}
            if not self._rights.admin and self._rights.can_upload:
                destinations = self.upload_queue().destinations(db)
            yield db, check
            if (current := self._check()) is None or not required.issubset(current):
                raise unavailable()

    def _check_owner(self, row, owners):
        owner = row["owner"]
        # Another admin can't supply the owner's group claims. Only accept a
        # named owner with no group denies, as for detached sync.
        config = self._rights.settings
        rules = (config.collections.get(row["collection_id"]), config.documents.get(row["document_id"]))
        identity = Identity(user=owner, oauth_user=owner)
        if owner not in owners or any(rule and rule.deny_groups for rule in rules):
            raise unavailable()
        if not _Rights(config, identity, True, False).access(config.project_id, row["collection_id"], row["document_id"]):
            raise unavailable()

    def _local_source(self, collection):
        with self.transaction() as db:
            folder = self._service._folders(db, self._rights.settings).get(collection)
        return folder.connect(self._service) if folder else None

    @contextmanager
    def transaction(self, **kwargs):
        with super().transaction(**kwargs) as db:
            if self._check:
                self._check()
            yield db
            if self._check:
                self._check()

    def scoped(self, rights, check):
        store = self.with_access(rights.access)
        store._rights = rights
        store._retention = rights.settings.retention_days * 86400
        store._check = check
        return store


@dataclass(frozen=True)
class Folder:
    alias: str
    subfolder: str = ""
    patterns: str = ""
    seconds: int = 0
    ocr_language: str | None = None

    def connect(self, service):
        globs = tuple(p.strip() for p in self.patterns.split(",") if p.strip())
        if (self.alias not in service._sources or len(self.subfolder) > 512 or len(self.patterns) > 256 or
                "\\" in self.subfolder or any("/" in p or "\\" in p for p in globs)):
            raise unavailable()
        try:
            source = LocalConnector(service._config.roots[self.alias], subfolder=self.subfolder, globs=globs)
        except (OSError, ValueError):
            raise unavailable() from None
        if source.root_id != service._sources[self.alias]:
            raise unavailable()
        return source


@dataclass(frozen=True)
class LibraryFile:
    key: str
    title: str
    collection: str
    size: int
    status: str
    version: str | None
    ocr_pages: int = 0
    ocr_limited: bool = False
    revision: int = 0


@dataclass(frozen=True)
class Scan:
    collection: str
    alias: str
    state: str
    files: int
    queued: int
    size: int
    errors: dict[str, int]
    running: bool
    ocr_language: str | None = None
    remote: RemoteCollection | None = None


@dataclass(frozen=True)
class LibraryPage:
    files: list[LibraryFile]
    matches: int
    counts: Counter
    collections: set[str]
    scans: list[Scan]
    roots: tuple[str, ...]
    selected: LibraryFile | None
    page: Source | None
    sharing: Sharing | None
    rules: dict
    admin: bool
    destinations: dict[str, Destination]
    upload_limit: int
    upload_progress: dict[str, str]
    uploads_pending: bool
    providers: Mapping[str, Connector]
    uploaded: dict[str, LibraryFile] = field(default_factory=dict)


class ProjectDocuments:
    """One private store per project. Only the server starts and stops its jobs."""

    def __init__(self, project: Project, static_roots: Sequence[str | os.PathLike] = ()):
        self._project = project
        self._path = Path(project.path).absolute() if project.path else None
        config = self._config = project.get("documents")
        self._closed = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._tasks: dict[str, asyncio.Task] = {}
        self._uploads: dict[str, asyncio.Task] = {}
        self._controls: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()
        self._closing = False
        self._sessions = weakref.WeakSet()
        self._scheduler: asyncio.Task | None = None
        self._backfill: asyncio.Task | None = None
        self._semantic = SemanticIndex.configured()
        self._parsed = None
        self._last_config = config
        self._schema = (None, frozenset())
        self._gate = self._resolver = None
        self._mount: str | None = None
        try:
            self.check_static(static_roots)
            self._sources = {alias: LocalConnector(path).source_id for alias, path in config.roots.items()}
            self._store = _ProjectStore(
                config.storage, config.project_id, lambda *_: None, max_bytes=config.launcher.limits.max_bytes,
                retention_days=config.retention_days,
            )
            self._store._service = self
            try:
                self._remotes = RemoteDocuments(self._store, project, on_oauth_revoke=self._on_oauth_revoked)
            except (ValueError, ConnectionDenied):
                raise ProjectError([project.problem(
                    ("documents",), "Check private document storage, remote origins and OAuth environment configuration.",
                )]) from None
            with self._store.transaction(write=True) as db:
                UploadQueue.initialize(db)
                Publications.initialize(db)
                saved_turns.initialize(db)
                db.execute("""CREATE TABLE IF NOT EXISTS folder_syncs (
                    collection_id TEXT PRIMARY KEY REFERENCES collections, alias TEXT, subfolder TEXT,
                    patterns TEXT, seconds INTEGER)""")
                if not any(r[1] == "ocr_language" for r in db.execute("PRAGMA table_info(folder_syncs)")):
                    db.execute("ALTER TABLE folder_syncs ADD COLUMN ocr_language TEXT")
        except ProjectError:
            raise
        except (ValueError, TypeError, RuntimeError, DocumentError, OSError, sqlite3.Error):
            raise ProjectError([project.problem(("documents",), "Check private document storage and input roots.")]) from None

    def check_static(self, static_roots):
        if isinstance(static_roots, (str, bytes, os.PathLike)):
            raise TypeError("Pass a sequence of static directories.")
        public = [settings.bokehjs_path(), *extension_dirs.values(), *static_roots]
        storage = self._config.storage.resolve()
        inputs = [root.resolve() for root in self._config.roots.values()]
        for path in public:
            root = Path(path).resolve()
            if any(private.is_relative_to(root) or root.is_relative_to(private) for private in [storage, *inputs]):
                raise ValueError("Document storage and input folders must be outside static directories.")
        if any(storage.is_relative_to(root) or root.is_relative_to(storage) for root in inputs):
            raise ValueError("Document storage must be separate from input folders.")

    def _current(self):
        if self._closed:
            raise unavailable()
        project = self._project
        try:
            if self._path:
                text = self._path.read_text(encoding="utf-8")
                # Sync checks each lease and publication. Re-read the file but
                # only parse it again when the contents differ.
                parsed = self._parsed
                if parsed is None or parsed[0] != text:
                    project = parse_project(text, project.path, lazy=True)
                    load_document_project(project)
                    self._parsed = (text, project)
                else:
                    project = parsed[1]
            config = project.get("documents")
            # Never redirect a running service to new inputs, storage or a new parser.
            if not config or set(project.data) - DOCUMENT_SECTIONS or (
                config.storage != self._config.storage or config.project_id != self._config.project_id or
                config.roots != self._config.roots or config.launcher != self._config.launcher
            ):
                raise unavailable()
            return project, config
        except (ValueError, OSError):
            raise unavailable() from None

    def capture_gate(self, url_prefix: str, mount: str = ""):
        """Pin the gate this project's page factories installed on ``mount``, not another app's.

        ``url_prefix`` is the server's prefix. Without a gate on ``mount`` the
        hosted PDF route is not served and watched sessions are refused.
        """
        from panel_flowdash import users

        self._gate = self._resolver = None
        self._mount = mount
        # FlowDash before mounts installs one gate per process, on the root.
        gate = users.mount_gate(mount) if hasattr(users, "mount_gate") else users.installed_gate()
        if gate is not None and gate.url_prefix == url_prefix.rstrip("/") + mount:
            self._gate = gate

    def _auth_config(self):
        project, _ = self._current()
        return effective_auth_config(None, project.get("permissions"), ())

    def _request_admin(self, project: Project, identity: Identity) -> bool:
        from panel_flowdash.users import ADMIN, env_admins, signed_in_email

        admins = [*project_admins(project, strict=True), *env_admins()]
        auth = effective_auth_config(None, project.get("permissions"), ())
        if is_admin(identity, auth.admin_groups, admins):
            return True
        email = signed_in_email(identity.user_info or {}, identity.user, self._gate.oauth_provider())
        directory = self._gate.directory()
        person = directory.person(email) if directory is not None and email else None
        return person is not None and person.active and person.role == ADMIN

    def _pdf(self, identity: Identity, document_id: str, version: str) -> tuple[Path, int]:
        project, config = self._current()
        if not identity or not identity.user or identity.user != identity.oauth_user:
            raise unavailable()
        rights = _Rights(config, identity, self._request_admin(project, identity), False)
        store = self._store.with_access(rights.access)
        with store.transaction() as db:
            row = store._current(db, document_id, version=version)
        key, size = row["blob_key"], row["size"]
        if (
            not compatible_profile(row["parser_profile"], config.launcher.profile) or
            not 0 < size <= store._max_bytes or not re.fullmatch("[0-9a-f]{32}", key)
        ):
            raise unavailable()
        return store._directory / key, size

    def session(self, app) -> DocumentSession:
        return DocumentSession(self, app)

    def attach(self, app, doc):
        if app.editor is None:
            return
        context = app.editor.context
        context.pop(DOCUMENT_SESSION, None)
        try:
            session = self.session(app)
        except DocumentError:  # cleanup: ignore[silent-except] No handle for an unauthorized session.
            return
        context[DOCUMENT_SESSION] = session
        session.tables.attach(app.editor, doc)
        if hasattr(app, "document_chat") and getattr(app, "agent_session", None) is not None:
            try:
                app.document_chat.attach(session, doc)
            except Exception:  # cleanup: ignore[blind-except] Optional host hooks can raise with private session data.
                app.document_chat.close()
                logger.warning("Could not attach private document chat. The document library is still available.")
            else:
                session.chat = app.document_chat
        if doc is not None:
            doc.on_session_destroyed(lambda session_context: session.close())
            if self._resolver and self._resolver.bind_session(doc.session_context, app.identity):
                session._content_prefix = self._gate.url_prefix
                session._session_fingerprint = request_session_fingerprint(doc.session_context.request)
                session._viewer = pdf_components()

    @property
    def oauth_enabled(self) -> bool:
        return bool(self._remotes.oauth_providers) and self._gate is not None and not self._gate.conflict

    def configure_oauth(self, providers, policy, **kwargs):
        return self._remotes.configure_oauth(providers, policy, **kwargs)

    def bind_oauth(self, session: DocumentSession, collection_id: str, ref: str):
        """Server-side only: bind a worker OAuthGrantHandle for the session owner's grant."""
        if not isinstance(session, DocumentSession) or session._service is not self:
            raise ConnectionDenied()
        session._check()
        oauth = self._remotes.oauth
        if oauth is None:
            raise ConnectionDenied()
        return oauth.bind(session._delegated_store(), collection_id, ref)

    def _on_oauth_revoked(self, collection_id: str) -> None:
        task = self._tasks.get(collection_id)
        if task is not None and self._loop is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(task.cancel)
        self._notify()

    async def complete_oauth(
        self, identity: Identity, session_fingerprint: str, provider: str, callback_uri: str,
        state: str, code: str | None, *, error: str | None = None,
    ) -> dict:
        oauth = self._remotes.oauth
        if oauth is None or not identity or not identity.user or identity.user != identity.oauth_user:
            raise ConnectionDenied()
        project, config = self._current()
        rights = _Rights(config, identity, self._request_admin(project, identity), False)
        if not rights.access(config.project_id, None, None):
            raise ConnectionDenied()

        def check_session(session_id: str, expected_user: str, expected_fp: str) -> bool:
            for s in list(self._sessions):
                if s._session_id == session_id:
                    if s._closed or s._revoked or s._session_fingerprint != expected_fp:
                        return False
                    try:
                        s._check()
                    except DocumentError:
                        return False
                    return s._rights.identity.user == expected_user
            return False

        def check_live():
            cur_project, cur_config = self._current()
            if cur_config != config:
                raise unavailable()
            cur_rights = _Rights(cur_config, identity, self._request_admin(cur_project, identity), False)
            if not cur_rights.access(cur_config.project_id, None, None):
                raise unavailable()

        store = self._store.scoped(rights, check_live).with_access(rights.delegated_access)
        card = await oauth.complete(
            store, user=identity.user, session_fingerprint=session_fingerprint, provider=provider,
            callback_uri=callback_uri, state=state, code=code, check_session=check_session, error=error,
        )
        self._notify()
        return card

    async def start(self):
        """Call on the server loop after fork, before accepting hosted inputs."""
        if self._closed or self._loop is not None:
            raise RuntimeError("Document service already started or closed.")
        self.check_static(())
        await self._config.launcher.check()
        self._slots = asyncio.Semaphore(2)
        self._loop = asyncio.get_running_loop()
        self._scheduler = self._loop.create_task(self._tick(), context=Context())

    async def close(self):
        self._closing = True
        # Let an accepted control finish registering its task before taking the shutdown snapshot.
        for lock in list(self._controls.values()):
            async with lock:
                pass
        self._closed = True
        for session in list(self._sessions):
            session.close()
        tasks = [*self._tasks.values(), *self._uploads.values()]
        if self._scheduler:
            tasks.append(self._scheduler)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if self._semantic:
            await asyncio.to_thread(self._semantic.close)
        if self._backfill:
            await asyncio.gather(self._backfill, return_exceptions=True)

    def _resume_uploads(self, session, queue):
        if self._closing or session._closed or queue.owner in self._uploads:
            return
        self._uploads[queue.owner] = self._loop.create_task(self._ingest(session, queue), context=Context())

    async def _ingest(self, session, queue):
        # Never reconstruct group membership from a job. A fresh owner session
        # can resume a dropped connection's durable work after lease expiry.
        try:
            while not self._closing and not session._closed:
                async with self._slots:
                    if not await queue.process():
                        break
                    self._notify()
        except (DocumentError, OSError, sqlite3.Error):
            logger.warning("Document upload processing interrupted.")
        finally:
            self._uploads.pop(queue.owner, None)

    def _tables(self, db):
        # Indexing and the first sync install their tables lazily.
        version = db.execute("PRAGMA schema_version").fetchone()[0]
        cached, tables = self._schema
        if version != cached:
            tables = frozenset(r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'"))
            self._schema = version, tables
        return tables

    def _folders(self, db, config):
        folders = {key: Folder(alias, seconds=seconds) for key, (alias, seconds) in config.schedule.items()}
        for key, alias, subfolder, patterns, seconds, language in db.execute("SELECT * FROM folder_syncs"):
            if alias in config.roots:
                folders[key] = Folder(alias, subfolder, patterns, seconds, language)
        return folders

    def _syncs(self, db, config):
        return self._folders(db, config) | self._remotes.collections(db)

    def _notify(self):
        for session in list(self._sessions):
            session.tables.changed()
            if callback := session.on_change:
                callback()

    def _owner(self, collection):
        with self._store.transaction() as db:
            row = db.execute(
                "SELECT owner, policy_revision FROM collections WHERE project=? AND collection_id=?",
                (self._config.project_id, collection),
            ).fetchone()
        if not row:
            raise unavailable()
        return tuple(row)

    def _job(self, store, config, collection, *, detached=False):
        # Progress and bulk operations cover the whole collection. A detached
        # worker also cannot prove absence from a group with old sign-in claims.
        with store.transaction() as db:
            store._collection(db, collection)
            folder = self._syncs(db, config).get(collection)
            if not folder:
                raise unavailable()
            ids = {row[0] for row in db.execute(
                "SELECT document_id FROM documents WHERE collection_id=?", (collection,),
            )} if config.documents else set()
        restricted = ids.intersection(config.documents)
        if any(not store._access(config.project_id, collection, key) for key in restricted):
            raise unavailable()
        if detached:
            rules = [config.collections.get(collection), *(config.documents[key] for key in restricted)]
            if any(rule and rule.deny_groups for rule in rules):
                raise unavailable()
        if isinstance(folder, RemoteCollection):
            source = self._remotes.bind(store, collection, folder)
        else:
            source = folder.connect(self)
        job = SyncJob(JobQueue(store), collection, source, launcher=config.launcher, ocr_language=folder.ocr_language)
        job.interval = folder.seconds or None
        return job

    def _is_delegated(self, db, collection: str) -> bool:
        row = db.execute(
            "SELECT delegated FROM collections WHERE project=? AND collection_id=?",
            (self._config.project_id, collection),
        ).fetchone()
        if row and row[0]:
            return True
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='document_oauth_grants'").fetchone():
            return db.execute(
                "SELECT 1 FROM document_oauth_grants WHERE collection_id=?", (collection,),
            ).fetchone() is not None
        return False

    def _background_job(self, collection, config, origin=None):
        with self._store.transaction() as db:
            if self._is_delegated(db, collection):
                # Never let a detached background job inherit a user's delegated OAuth credentials.
                raise unavailable()
        owner, revision = self._owner(collection)
        if origin is not None:
            session = origin()
            if not session or not session._rights.admin or session._rights.identity.user != owner:
                raise unavailable()
            session._check()
        rights = _Rights(config, Identity(user=owner, oauth_user=owner), True, False)

        def check():
            project, current = self._current()
            if current != config or self._owner(collection) != (owner, revision):
                raise unavailable()
            if owner not in _sync_owners(project, current):
                raise unavailable()
            session = origin() if origin else None
            if session and (session._revoked or not session._closed):
                session._check()
                if session._rights.identity.user != owner or not session._rights.admin:
                    raise unavailable()

        return self._job(self._store.scoped(rights, check), config, collection, detached=True)

    async def _run(self, collection, config, job, confirm):
        try:
            async with self._slots:
                interval = None
                if job is None:
                    job = await asyncio.to_thread(self._background_job, collection, config)
                    interval = job.interval
                result = await job.run(interval=interval, confirm=confirm)
                if result is not None:
                    record_document(self._project, "sync_finished", collection)
        except Exception:  # cleanup: ignore[blind-except] Never log provider errors from a detached task.
            logger.warning("Document sync stopped for collection %s", collection)
        finally:
            self._tasks.pop(collection, None)
            self._notify()

    def _start_sync(self, collection, config, origin=None, confirm=False, *, prepared=None):
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            raise unavailable() from None
        if self._closed or self._loop is not loop or type(confirm) is not bool:
            raise unavailable()
        lock = self._controls.get(collection)
        if collection in self._tasks or (prepared is None and (self._closing or (lock and lock.locked()))):
            if origin is not None:
                raise unavailable()
            return
        # A manual request must pass the detached worker's checks before we
        # create a sync row or tell the caller it started.
        job = prepared
        if origin is not None and job is None:
            job = self._background_job(collection, config, weakref.ref(origin))
        self._tasks[collection] = loop.create_task(self._run(collection, config, job, confirm), context=Context())
        self._notify()

    def _due(self):
        # Skip the Podman probe when it isn't time to run. SyncJob still
        # checks the interval and lease atomically before claiming work.
        _, config = self._current()
        now = time.time()
        with self._store.transaction() as db:
            folders = {k: v for k, v in self._syncs(db, config).items() if not self._is_delegated(db, k)}
            due = {key for key, folder in folders.items() if folder.seconds}
            if folders:
                if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='sync_jobs'").fetchone():
                    for row in db.execute("SELECT collection_id, state, finished, retry_at FROM sync_jobs"):
                        key, state, finished, retry_at = row
                        if key not in folders:
                            continue
                        resumable = state in ("discovering", "indexing")
                        if (
                            state == "paused" or state.startswith("held_") or (retry_at and retry_at > now) or
                            (not resumable and finished is not None and finished + folders[key].seconds > now)
                        ):
                            due.discard(key)
                        elif resumable:
                            due.add(key)
        return config, due

    def _history_assets(self):
        # Kept out of _tick so its long-lived frame never holds a session.
        for session in list(self._sessions):
            if session.chat and session.chat.history:
                return session._app.store
        return None

    async def _tick(self):
        sweep = time.monotonic() + 300
        while not self._closed:
            try:
                if time.monotonic() >= sweep:
                    expired = await asyncio.to_thread(self._store.cleanup)
                    if (assets := self._history_assets()) is not None:
                        await asyncio.to_thread(saved_turns.expire_orphans, self._store, assets)
                    sweep = time.monotonic() + 300
                    if expired:
                        self._notify()
                config, due = await asyncio.to_thread(self._due)
                if config != self._last_config:
                    self._last_config = config
                    self._notify()
                for collection in due:
                    self._start_sync(collection, config)
                if self._semantic and (not self._backfill or self._backfill.done()):
                    self._backfill = asyncio.create_task(asyncio.to_thread(self._semantic.backfill, self._store))
            except (AssetStoreError, DocumentError, OSError, sqlite3.Error):
                if self._last_config is not None:
                    self._last_config = None
                    self._notify()
                logger.warning("Document schedule unavailable.")
            await asyncio.sleep(30)


class DocumentSession:
    """A session may hold this handle, never the project store or a raw job."""

    def __init__(self, service: ProjectDocuments, app: Any):
        self._service = service
        self._app = app
        self._closed = False
        self._revoked = False
        self._session_id = uuid4().hex
        self._session_fingerprint: str | None = None
        self._content_prefix: str | None = None
        self._viewer = None
        self._source_target = None
        self._rights, _ = self._current()
        self._store = service._store.scoped(self._rights, self._check)
        self.tables = DocumentTables(self)
        self.chat = None
        self.on_change = self.on_close = None
        service._sessions.add(self)

    def _current(self):
        project, config = self._service._current()
        app = self._app
        try:
            identity = app.identity
            if (
                not isinstance(identity, Identity) or not isinstance(identity.user, str) or
                not identity.user.strip() or identity.user != identity.user.strip() or identity.user != identity.oauth_user or
                identity.user.casefold() in ("guest", "anonymous") or shared_password_sign_in() or
                getattr(app, "_access_ended", False) or getattr(app, "_admin_by_token", False)
            ):
                raise unavailable()
            permissions = project.get("permissions") or {}
            if getattr(app, "_permissions_error", None):
                raise unavailable()
            admin = app.still_admin() is True
            if getattr(app, "_access_watched", False):
                from panel_flowdash.users import email_unverified

                # The gate of this project's mount: on a worker or during another
                # session's request, the current session's gate may be another app's.
                gate = self._service._gate
                if gate is None or gate.conflict or email_unverified(identity.user_info or {}):
                    raise unavailable()
                # The gate's admin shortcut reads Panel's current document, which
                # may belong to another session or be absent on a worker.
                if not admin and not Context().run(gate.check, identity.user_info, identity.oauth_user).allowed:
                    raise unavailable()
            if hasattr(app, "_fresh_identity"):
                fresh = app._fresh_identity(app._fresh_auth_config())
                if fresh.user != identity.user or fresh.oauth_user != identity.oauth_user:
                    raise unavailable()
                identity = fresh
            elif getattr(app, "_permissions", permissions) != permissions:
                # Older hosts cannot reconstruct provider groups. Require a new sign-in.
                raise unavailable()
            assistant = assistant_allowed(permissions, identity)
        except Exception:
            # Auth providers may include claim values in errors. Never fall back
            # to the editor's identity or admin status from session creation.
            raise unavailable() from None
        owners = _sync_owners(project, config) if admin else frozenset()
        rights = _Rights(config, identity, admin, assistant, identity.user in owners)
        if not rights.access(config.project_id, None, None):
            raise unavailable()
        return rights, owners

    def _check(self):
        if self._closed or self._revoked:
            raise unavailable()
        try:
            rights, owners = self._current()
            if rights != self._rights:
                raise unavailable()
            return owners
        except DocumentError:
            self._revoked = True
            raise

    def close(self):
        self._closed = True
        self._source_target = None
        # Every step runs, in reverse order of registration, even if an earlier one fails.
        with ExitStack() as steps:
            steps.callback(self._detach)
            if self.on_close:
                steps.callback(self.on_close)
            if self.chat:
                steps.callback(self.chat.close)
            steps.callback(self.tables.close)

    def _detach(self):
        self._app = self.chat = self.on_change = self.on_close = None

    @property
    def uploads_enabled(self) -> bool:
        self._check()
        return self._rights.can_upload

    async def upload(self, request, files, destination=None, *, replace=None, new_assistant=False):
        """Use a new random request ID per drop; repeat it only to retry that batch."""
        service = self._active_service()

        def created(collection):
            record_document(service._project, 'create', collection)
            if new_assistant:
                record_document(service._project, 'policy', collection)

        def submit():
            if not self.uploads_enabled:
                raise unavailable()
            queue = self._store.upload_queue(new_assistant=new_assistant)
            return queue, queue.submit(request, files, destination, replace, on_create=created)

        queue, receipts = await asyncio.to_thread(submit)
        if any(item.job for item in receipts):
            service._resume_uploads(self, queue)
        return receipts

    def list(self) -> tuple[Document, ...]:
        documents = self._store.list()
        record_document(self._service._project, "list")
        return documents

    def _managed_collections(self, db, tables):
        collections, scans = set(), []
        if not self._rights.admin:
            return collections, scans
        config = self._rights.settings
        folders = self._service._syncs(db, config)
        running = self._service._tasks.copy()
        for row in db.execute("SELECT *, NULL AS document_id, NULL AS restriction FROM collections WHERE project=?",
                              (config.project_id,)):
            key = row["collection_id"]
            if not self._store._allowed(row):
                continue
            # Admin readers can still manage a collection after its last file is removed.
            collections.add(key)
            if key not in folders or not self._store._allowed(row, write=True):
                continue
            if config.documents and any(
                not self._rights.access(config.project_id, key, doc)
                for doc, in db.execute("SELECT document_id FROM documents WHERE collection_id=?", (key,))
            ):
                continue
            job = None
            if "sync_jobs" in tables:
                job = db.execute("SELECT state, retry_at FROM sync_jobs WHERE collection_id=?", (key,)).fetchone()
            state = job[0] if job else "idle"
            if job and job[1] and not state.startswith("held_"):
                state = "retrying"
            files = queued = size = 0
            errors = {}
            if job:
                files, queued, size = db.execute(
                    "SELECT count(*), coalesce(sum(state='queued'),0), coalesce(sum(size),0) "
                    f"FROM ({VISIBLE_WORK}) WHERE collection_id=?", (key,),
                ).fetchone()
                # Older scans didn't store failure codes.
                field = "failure" if any(r[1] == "failure" for r in db.execute("PRAGMA table_info(sync_work)")) else "NULL"
                errors = dict(db.execute(
                    f"SELECT {field}, count(*) FROM ({VISIBLE_WORK}) WHERE collection_id=? AND state='failed' GROUP BY 1",
                    (key,),
                ))
            folder = folders[key]
            scans.append(Scan(key, folder.alias, state, files, queued, size, errors, key in running,
                              folder.ocr_language, folder if isinstance(folder, RemoteCollection) else None))
        return collections, scans

    def library(self, *, name="", collection="", kind="", status="", offset=0, selected="", number=1, boost=False,
                upload_ids=(), section=None):
        """Filter within the live grant before counting, paging or resolving a selection."""
        if type(number) is not int or number < 1:
            raise DocumentError("invalid_page", "Provide a positive page number.")
        files, counts = [], Counter()
        matches = 0
        selection = page = priority = None
        queue = self._store.upload_queue() if self._rights.can_upload else None
        progress, published_jobs, uploaded = {}, {}, {}
        uploads_pending = False
        with self._store.transaction() as db:
            tables = self._service._tables(db)
            collections, scans = self._managed_collections(db, tables)
            managed = {s.collection for s in scans if s.state != "cancelled"}
            # Current versions are readable under the file grant. Only an authorized
            # owner may see unpublished work or the outcome of an attempted update.
            work = "SELECT NULL collection_id, NULL external_id, NULL item, NULL size, NULL state WHERE 0"
            if managed and "sync_work" in tables:
                db.execute("CREATE TEMP TABLE managed (collection_id TEXT PRIMARY KEY)")
                db.executemany("INSERT INTO managed VALUES (?)", ((k,) for k in managed))
                work = (f"SELECT collection_id, external_id, item, size, state FROM ({VISIBLE_WORK}) "
                        "JOIN managed USING (collection_id)")
            destinations = queue.destinations(db) if queue else {}
            if destinations:
                db.execute("CREATE TEMP TABLE writable (collection_id TEXT PRIMARY KEY)")
                db.executemany("INSERT INTO writable VALUES (?)", ((k,) for k in destinations))
                work += """ UNION ALL
                    SELECT collection_id, external_id, json_object('label', title), size,
                           CASE state WHEN 'queued' THEN 'waiting' ELSE state END
                    FROM jobs WHERE rowid IN (
                        SELECT max(j.rowid) FROM jobs j JOIN writable USING(collection_id)
                        WHERE j.stage='upload' GROUP BY collection_id, external_id
                    ) AND (state IN ('queued','running') OR (state='failed' AND expected IS NOT NULL)) AND title!=''"""
                for job_id in upload_ids:
                    try:
                        job = queue._job(db, job_id)
                    except DocumentError:
                        continue
                    if job['stage'] != 'upload' or job['collection_id'] not in destinations:
                        continue
                    if job['state'] == 'succeeded':
                        published_jobs[job['collection_id'], job['external_id']] = job
                    else:
                        progress[job_id] = job['error'] if job['state'] == 'failed' else job['state']
            builds = "passage_builds" if "passage_builds" in tables else "(SELECT NULL extraction_id, NULL build, NULL partial WHERE 0)"
            rows = db.execute(f"""
                WITH work AS ({work})
                SELECT c.*, d.document_id, d.restriction, d.external_id, d.title, v.size, v.version, d.generation,
                       v.extraction_id, b.build, b.partial, v.parser_profile, w.state
                FROM collections c JOIN documents d USING (collection_id)
                JOIN versions v ON v.version=d.current_version
                LEFT JOIN {builds} b USING (extraction_id)
                LEFT JOIN work w USING (collection_id, external_id)
                WHERE c.project=? AND d.deleted_at IS NULL
                UNION ALL
                SELECT c.*, NULL, NULL, w.external_id, json_extract(w.item, '$.label'), w.size, NULL, NULL, NULL, NULL, NULL, NULL, w.state
                FROM collections c JOIN work w USING (collection_id)
                LEFT JOIN documents d ON d.collection_id=w.collection_id AND d.external_id=w.external_id
                                     AND d.deleted_at IS NULL
                WHERE c.project=? AND d.document_id IS NULL AND w.state IN ('waiting','queued','running','failed')
                ORDER BY title COLLATE NOCASE, external_id
            """, (self._store.project, self._store.project))
            for row in rows:
                key, doc = row["collection_id"], row["document_id"]
                if not self._store._allowed(row):
                    continue
                collections.add(key)
                state = row["state"]
                published = "Needs OCR" if row["partial"] else "Ready" if row["build"] else "Direct"
                if job := published_jobs.get((key, row['external_id'])):
                    progress[job['id']] = published
                    # A later replacement or policy edit must not inherit the upload's consent.
                    if (row['generation'] == job['generation'] + 1 and row['policy_revision'] == job['policy_revision']
                            and self._store._allowed(row, assistant=True)):
                        uploaded[job['id']] = LibraryFile(doc, row['title'], key, row['size'], published,
                                                          row['version'], revision=row['policy_revision'])
                if state in ('waiting', 'running'):
                    uploads_pending = True
                stage = {"waiting": "Queued", "queued": "Indexing", "running": "Indexing", "failed": "Failed"}.get(state, published)
                counts[stage] += 1
                title = row["title"]
                if selected or (len(files) < PAGE_SIZE and matches >= offset):
                    pending = blake2s((key + row["external_id"]).encode(), digest_size=16).hexdigest()
                    estimate = 0
                    limited = False
                    if selected == doc and row["partial"] and self._store._allowed(row, write=True):
                        base = self._rights.settings.launcher.profile
                        if ocr.matches(row["parser_profile"], base):
                            estimate = ocr_count(db, row["build"])
                            # A partial OCR build already used its allowance during folder sync.
                            limited = estimate > ocr.MAX_PAGES or row["parser_profile"] != base
                    item = LibraryFile(doc or pending, title, key, row["size"], stage, row["version"], estimate, limited,
                                       row["policy_revision"])
                    if selected and (selected == doc or ((key in managed or key in destinations) and selected == pending)):
                        selection = item
                        if boost and key in managed and state == "queued":
                            priority = key, row["external_id"]
                        if row["build"]:
                            page = _library_page(db, row, number, section)
                if (name.casefold() not in title.casefold() or (collection and key != collection) or
                        (status and stage != status) or (kind and mime_type(title) != mime_type('.' + kind))):
                    continue
                if matches >= offset and len(files) < PAGE_SIZE:
                    files.append(item)
                matches += 1
            # Keep polling during backoff or a live lease, but don't start a writer until work is due.
            resume = False
            if uploads_pending and destinations:
                resume = db.execute("""
                    SELECT 1 FROM jobs JOIN writable USING(collection_id)
                    WHERE stage='upload' AND ((state='queued' AND ready<=?1) OR (state='running' AND expires<=?1))
                    LIMIT 1
                """, (queue.clock(),)).fetchone() is not None
            sharing = None
            rules = {}
            if selection and selection.version:
                manage = selection.collection, selection.key
            elif not selected and collection in collections:
                manage = collection, None
            else:
                manage = None
            if manage:
                try:
                    sharing = self._store._sharing(db, *manage)
                    config = self._rights.settings
                    rules = {"Project": config.access, "Collection": config.collections.get(manage[0]),
                             "Document": config.documents.get(manage[1])}
                except DocumentError:  # cleanup: ignore[silent-except] Render a read-only preview.
                    sharing = None
        if priority:
            with self._store.transaction(write=True) as db:
                self._store._collection(db, priority[0])
                prioritize(db, *priority)
        roots = tuple(self._rights.settings.roots) if self._rights.can_sync else ()
        if resume and self._service._loop:
            self._service._loop.call_soon_threadsafe(self._service._resume_uploads, self, queue)
        return LibraryPage(files, matches, counts, collections, scans, roots, selection, page, sharing, rules,
                           self._rights.admin, destinations, queue.limit if queue else 0, progress, uploads_pending,
                           MappingProxyType(dict(self._service._remotes.providers)) if self._rights.can_sync else MappingProxyType({}),
                           uploaded)

    def estimate(self, folder: Folder) -> tuple[int, int, bool]:
        """Stop counting at the discovery cap. Never open a file to estimate."""
        self._check()
        if not self._rights.admin:
            raise unavailable()
        policy = ReadPolicy()
        files = size = 0
        cursor = None
        with folder.connect(self._service) as source:
            while True:
                try:
                    page = source._page(cursor, 256)
                except OSError:
                    raise unavailable() from None
                self._check()
                files += len(page.items)
                size += sum(item.size for item in page.items)
                over = files > policy.confirm_files or size > policy.confirm_bytes
                if over or page.complete:
                    return files, size, over
                cursor = page.cursor

    def add_folder(self, folder: Folder) -> str:
        self._check()
        if not self._rights.can_sync or folder.seconds not in (0, 3600, 86400, 604800):
            raise unavailable()
        folder.connect(self._service)
        if folder.ocr_language is not None:
            ocr.profile(self._rights.settings.launcher.profile, folder.ocr_language)
        key = self.create_collection()
        with self._store.transaction(write=True) as db:
            self._store._collection(db, key)
            db.execute("INSERT INTO folder_syncs VALUES (?,?,?,?,?,?)",
                       (key, folder.alias, folder.subfolder, folder.patterns, folder.seconds, folder.ocr_language))
        return key

    def _active_service(self):
        service = self._service
        if service._closing or service._closed or service._loop is not asyncio.get_running_loop():
            raise unavailable()
        return service

    async def recognize(self, item, language, progress):
        service = self._active_service()
        await asyncio.to_thread(self._check)
        index = await asyncio.to_thread(PassageIndex, self._store)
        if service._closing:
            raise unavailable()
        await run_ocr(index, item.key, item.version, language, launcher=self._rights.settings.launcher,
                      progress=progress)
        record_document(service._project, "ocr", item.key)
        service._notify()

    async def control(self, collection, action):
        """Keep store, mount and policy checks off the document loop."""
        service = self._active_service()
        async with service._controls.setdefault(collection, asyncio.Lock()):
            await asyncio.to_thread(self._check)
            if service._closing:
                raise unavailable()
            if action in ("pause", "cancel"):
                job, _ = await asyncio.to_thread(self._job, collection)
                await asyncio.to_thread(job.pause if action == "pause" else job.cancel)
                if task := service._tasks.get(collection):
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
            else:
                if action not in ("sync", "confirm", "resume", "retry") or collection in service._tasks:
                    raise unavailable()
                config = self._rights.settings
                job = await asyncio.to_thread(service._background_job, collection, config, weakref.ref(self))
                if service._closing or (action == "confirm" and (await asyncio.to_thread(job.progress)).state != "paused"):
                    raise unavailable()
                if action in ("resume", "retry"):
                    await asyncio.to_thread(job.resume if action == "resume" else job.retry_failed)
                service._start_sync(collection, config, self, action == "confirm", prepared=job)
        record_document(service._project, action, collection)
        service._notify()

    def content_url(self, document_id: str, version: str | None = None) -> str | None:
        """Give viewers a current snapshot URL, or None to keep the text preview."""
        if self._content_prefix is None:
            return None
        current = self._store.resolve(document_id, version=version)
        if not compatible_profile(current.parser_profile, self._rights.settings.launcher.profile):
            return None
        return f"{self._content_prefix}/lumen/documents/{current.document_id}/versions/{current.version}/content"

    def set_source_target(self, citation, number, revision):
        self._source_target = citation, number, revision

    def take_source_target(self, document_id, version):
        """Consume a citation only on the matching Data navigation, never as an access grant."""
        target, self._source_target = self._source_target, None
        if target and (target[0].document_id, target[0].version) == (document_id, version):
            return target
        return None

    def viewer_source(self, document_id, version):
        if self._viewer and (url := self.content_url(document_id, version)):
            return url, *self._viewer
        return None

    def chat_files(self, requested=None):
        """One snapshot of current assistant grants, policy revisions and index coverage."""
        if not self._rights.assistant:
            raise unavailable()
        with self._store.transaction() as db:
            tables = self._service._tables(db)
            folders = self._service._folders(db, self._rights.settings) if requested is None and self._rights.admin else {}
            builds = "passage_builds" if "passage_builds" in tables else "(SELECT NULL extraction_id, NULL build, NULL partial WHERE 0)"
            sync = "sync_jobs" if "sync_jobs" in tables else "(SELECT NULL collection_id, NULL state WHERE 0)"
            where = ""
            args = [self._store.project]
            if requested is not None:
                where = """WHERE document_id IN (SELECT value FROM json_each(?))
                            OR collection_id IN (SELECT value FROM json_each(?))"""
                for prefix in (DOCUMENT_PREFIX, COLLECTION_PREFIX):
                    args.append(json.dumps([key.removeprefix(prefix) for key in requested if key.startswith(prefix)]))
            rows = db.execute(f"""
                SELECT current.*, b.build, b.partial, s.state FROM ({_CURRENT}) current
                LEFT JOIN {builds} b USING (extraction_id)
                LEFT JOIN {sync} s USING (collection_id)
                {where}
                ORDER BY title, document_id
            """, args)
            files = []
            for row in rows:
                if not self._store._allowed(row, assistant=True):
                    continue
                folder = folders.get(row["collection_id"])
                files.append(_ChatFile(
                    row["document_id"], row["title"], row["size"], row["collection_id"], row["version"],
                    row["extraction_id"], row["generation"], row["policy_revision"], bool(row["build"]),
                    bool(row["partial"]) or row["state"] not in (None, "complete", "idle"),
                    folder.alias if folder and self._store._allowed(row, write=True) else None,
                    bool(structural_reader(row['parser_profile'])),
                ))
            return tuple(files)

    def for_assistant(self, model: str, *, consent: bool = False) -> tuple[Document, ...]:
        """Only metadata, and only for an explicitly selected and approved model."""
        self._check()
        if consent is not True or not self._rights.assistant or model not in self._rights.settings.models:
            raise unavailable()
        documents = self._store.list(assistant=True)
        record_document(self._service._project, "assistant_list")
        return documents

    def create_collection(self, *, delegated=False) -> str:
        collection = self._store.create_collection(delegated=delegated)
        record_document(self._service._project, "create", collection)
        return collection

    def _delegated_store(self):
        self._check()
        return self._service._store.scoped(self._rights, self._check).with_access(self._rights.delegated_access)

    @property
    def oauth_providers(self) -> tuple[str, ...]:
        self._check()
        if not (self._service.oauth_enabled and self._content_prefix is not None and self._session_fingerprint):
            return ()
        return self._service._remotes.oauth_providers

    def oauth_grants(self) -> list[dict]:
        self._check()
        oauth = self._service._remotes.oauth
        if oauth is None:
            return []
        return oauth.list_grants(self._delegated_store(), self._rights.identity.user)

    def begin_oauth(
        self, provider: str, *, origin: str, collection: str | None = None, ref: str | None = None, mode: str | None = None,
    ):
        self._check()
        oauth = self._service._remotes.oauth
        if oauth is None or self._content_prefix is None or not self._session_fingerprint:
            raise ConnectionDenied()
        callback_path = f"{self._content_prefix}/lumen/documents/oauth/{provider}/callback"
        return oauth.begin(
            self._delegated_store(), provider=provider, user=self._rights.identity.user,
            session_id=self._session_id, session_fingerprint=self._session_fingerprint,
            origin=origin, callback_path=callback_path, collection=collection, ref=ref, mode=mode,
        )

    async def disconnect_oauth(self, collection_id: str, ref: str) -> None:
        self._check()
        oauth = self._service._remotes.oauth
        if oauth is None:
            raise ConnectionDenied()
        await oauth.disconnect(self._delegated_store(), collection_id, ref)

    def set_oauth_picker_items(self, collection_id: str, ref: str, item_ids) -> dict:
        self._check()
        oauth = self._service._remotes.oauth
        if oauth is None:
            raise ConnectionDenied()
        return oauth.set_picker_items(self._delegated_store(), collection_id, ref, item_ids)

    def _store_for_collection(self, collection: str):
        self._check()
        with self._store.transaction() as db:
            row = db.execute(
                "SELECT delegated, owner FROM collections WHERE project=? AND collection_id=?",
                (self._store.project, collection),
            ).fetchone()
        if row and row["delegated"] and row["owner"] == self._rights.identity.user:
            return self._delegated_store()
        return self._store

    def _store_for_document(self, document_id: str):
        self._check()
        with self._store.transaction() as db:
            row = db.execute(
                "SELECT c.delegated, c.owner FROM documents d JOIN collections c USING (collection_id) "
                "WHERE c.project=? AND d.document_id=?",
                (self._store.project, document_id),
            ).fetchone()
        if row and row["delegated"] and row["owner"] == self._rights.identity.user:
            return self._delegated_store()
        return self._store

    @property
    def retention_days(self):
        return self._rights.settings.retention_days

    def access(self, collection: str, document_id: str | None = None):
        return self._store_for_collection(collection).sharing(collection, document_id)

    def _changed(self, action, collection, resource):
        service = self._service
        if (task := service._tasks.get(collection)) and service._loop and service._loop.is_running():
            service._loop.call_soon_threadsafe(task.cancel)
        service._notify()
        record_document(service._project, action, resource)

    def set_policy(self, collection: str, policy: Policy | None, *, document_id: str | None = None, revision=None):
        self._store_for_collection(collection).set_policy(collection, policy, document_id=document_id, revision=revision)
        self._changed("policy", collection, document_id or collection)

    def delete(self, document_id: str, *, version=None):
        collection = self._store_for_document(document_id).delete(document_id, version=version)
        self._changed("delete", collection, document_id)

    def trash(self):
        return self._store.trash()

    def restore(self, document_id: str, *, version=None):
        result = self._store.restore(document_id, version=version)
        self._service._notify()
        record_document(self._service._project, "restore", document_id)
        return result

    def purge(self, document_id: str, *, version=None):
        self._store.purge(document_id, version=version)
        self._service._notify()
        record_document(self._service._project, "purge", document_id)

    def _job(self, collection):
        self._check()
        expected = self._service._owner(collection)

        def check():
            self._check()
            if self._service._owner(collection) != expected:
                raise unavailable()

        store = self._service._store.scoped(self._rights, check)
        return self._service._job(store, self._rights.settings, collection), expected

    def progress(self, collection: str) -> SyncProgress:
        job, _ = self._job(collection)
        progress = job.progress()
        record_document(self._service._project, "progress", collection)
        return progress

    def sync(self, collection: str, *, confirm: bool = False):
        self._check()
        self._service._start_sync(collection, self._rights.settings, self, confirm)
        record_document(self._service._project, "sync", collection)

    def cancel(self, collection: str):
        job, _ = self._job(collection)
        job.cancel()
        task = self._service._tasks.get(collection)
        loop = self._service._loop
        if task is not None and loop is not None and loop.is_running():
            loop.call_soon_threadsafe(task.cancel)
        record_document(self._service._project, "cancel", collection)

    async def subscribe(self, collection: str) -> AsyncIterator[SyncProgress]:
        """Pull updates under the original policy, with no cross-session event queue."""
        job, initial = self._job(collection)
        record_document(self._service._project, "subscribe", collection)
        while True:
            progress = await asyncio.to_thread(job.progress)
            self._check()
            if self._service._owner(collection) != initial:
                raise unavailable()
            yield progress
            await asyncio.sleep(1)


@dataclass(frozen=True, repr=False)
class _ChatFile:
    document_id: str
    title: str
    size: int
    collection: str
    version: str
    extraction_id: str
    generation: int
    revision: int
    indexed: bool
    partial: bool
    alias: str | None
    structural: bool

    @property
    def collection_label(self):
        return f"{self.alias or 'Collection'} {self.collection[:8]}"


@dataclass(repr=False)
class _Selection:
    chat: _DocumentChat
    run: Any
    documents: tuple[_ChatFile, ...]
    generation: int
    mention: Any = None
    caption: Any = field(init=False)
    buttons: dict = field(default_factory=dict)
    answer: Any = None
    reference: Any = None
    restored: bool = False
    parent: Any = None
    sql_refs: frozenset[str] = frozenset()
    ordinary_refs: frozenset[str] = frozenset()
    sql_deps: frozenset[tuple] = frozenset()
    sql_editor: Any = None
    sql_ops: Any = None

    def library(self):
        session = self.chat.session
        if self.direct:
            return DocumentLibrary(session._store, launcher=session._rights.settings.launcher)
        return IndexedLibrary(PassageIndex(session._store, semantic=session._service._semantic))

    async def citations(self, saved, library):
        from ..agent.citations import Citation

        anchors = await saved.anchors(library, self.documents)
        return [
            anchor if isinstance(anchor, TextEvidence) else Citation.from_anchor(anchor, title)
            for anchor, title in anchors
        ]

    def active(self):
        if self.restored:
            return self.chat._restored.get(self.reference) is self
        return self.chat._views.get(self.run.surface) is self

    def dispose(self, *, clear_draft=True):
        if self.answer is not None:
            self.answer.dispose(clear_draft=clear_draft)
            self.answer = None
        if self.sql_editor is not None:
            try:
                self.sql_editor.dispose()
            except Exception:
                pass
            self.sql_editor = None
            self.sql_ops = None

    def current_files(self):
        chat, run = self.chat, self.run
        if (chat.generation != self.generation or chat.session is None or chat.session.chat is not chat or
                chat.app.identity != run.identity or
                (not self.restored and run.scope is not chat.turns.scopes.get(run.chat_id))):
            return ()
        if self.sql_deps and not chat.check_sql_dependencies(self.sql_deps):
            return ()
        if self.reference or self.parent:
            try:
                saved = chat.saved(self.reference or self.parent)
            except (DocumentError, sqlite3.Error):
                return ()
            if not saved:
                return ()
            files = saved[1]
        else:
            files = chat.selection(run) or ()
        return files if saved_turns.inputs(self.documents) == saved_turns.inputs(files) else ()

    def current(self):
        if self.documents:
            return bool(self.current_files())
        chat, run = self.chat, self.run
        if (chat.generation != self.generation or chat.session is None or chat.session.chat is not chat or
                chat.app.identity != run.identity or
                (not self.restored and run.scope is not chat.turns.scopes.get(run.chat_id))):
            return False
        if self.reference or self.parent:
            try:
                if not chat.saved(self.reference or self.parent):
                    return False
            except (DocumentError, sqlite3.Error):
                return False
        return bool(self.sql_deps) and chat.check_sql_dependencies(self.sql_deps)

    def refresh(self, selected, files):
        # The request keeps its original search strategy and limitations.
        self.caption.object = replace(self, documents=selected).coverage
        if self.buttons:
            offered = {DOCUMENT_PREFIX + d.document_id for d in files}
            for doc_id, button in self.buttons.items():
                if doc_id not in offered:
                    button.param.update(visible=False, label="")

    @property
    def direct(self):
        policy = ReadPolicy()
        return (not any(d.indexed for d in self.documents) and len(self.documents) <= policy.direct_files and
                sum(d.size for d in self.documents) <= policy.direct_bytes)

    @property
    def coverage(self):
        parts = []
        if self.documents:
            indexed = sum(d.indexed for d in self.documents)
            count = len(self.documents)
            unit = 'document' if any(d.structural for d in self.documents) else 'PDF'
            if self.direct:
                strategy = f"Direct reading · {count_text(count, unit)}"
            else:
                strategy = f"Index search · {indexed} of {count_text(count, unit)} indexed"
            if self.partial:
                strategy += " · Partial coverage"
            parts.append(strategy)
        sql_count = len(self.sql_refs) + len(self.ordinary_refs)
        if sql_count:
            parts.append(f"SQL scope · {count_text(sql_count, 'source')}")
        return " · ".join(parts) or "Document chat"

    @property
    def partial(self):
        indexed = {d.indexed for d in self.documents}
        return len(indexed) > 1 or any(d.partial for d in self.documents)


class _DocumentChat:
    """One signed-in app. Scope lives in FlowDash's session, never on a saved asset."""

    def __init__(self, app, models):
        self.app = app
        self.models = models
        self.interactive = False
        self.attachments = None
        self.session = None
        self.previous = None
        self.pending = {}
        self.history = self.followup = None
        self._restored = {}
        self._views = {}
        self._cleanup = ExitStack()
        self.generation = 0
        self._syncing = False

    def policy(self, identity):
        hooks = ('ProtectedTurns', 'ProtectedRef', 'ResolvedTurn', 'ChatRun')
        if (all(callable(getattr(chat_policy, name, None)) for name in hooks) and
                hasattr(chat_policy.ChatPolicy, 'protected') and hasattr(chat_policy.PrivateAnswer, 'save')):
            self.history = chat_policy.ProtectedTurns(saved_turns.NAMESPACE, self.save, self.resolve, self.delete)
            return chat_policy.ChatPolicy(self.begin, self.final, self.cleanup, protected=self.history)
        return chat_policy.ChatPolicy(self.begin, self.final, self.cleanup)

    def _all_scope_ids(self, chips):
        return frozenset(c.id for c in chips if getattr(c, 'id', None))

    def sql_dependencies(self, scope: Scope) -> frozenset[tuple]:
        """Snapshot every published document table and ordinary table in ``scope`` for dependency tracking."""
        from .catalog import assistant_tables
        from .documents_tables import document_read
        from .nodes import lookup_source

        context = self.app.editor.context
        deps: set[tuple] = set()
        for ref in scope.document_refs:
            source = lookup_source(ref, context)
            if (read := document_read(source)) is not None:
                deps.add((read.ref, read.table, read.document_id or None, read.parent_version or None, read.revision or None))
        for ref in scope.ordinary_refs:
            source = lookup_source(ref, context)
            if source is None:
                continue
            tables = scope.tables(source)
            names = sorted(tables) if tables is not None else sorted(assistant_tables(source, context))
            for table in names:
                deps.add((ref, table, None, None, None))
        return frozenset(deps)

    def check_sql_dependencies(self, deps: frozenset[tuple]) -> bool:
        """Verify live access, assistant flag, revision and catalog rules for every SQL dependency."""
        from ..data.sharing import sharing
        from .access import can_access_source, can_access_table
        from .catalog import is_catalog_hidden
        from .documents_tables import confined, document_read
        from .nodes import lookup_source

        if not self.session or not self.session._rights.assistant or sharing.share != 'sample' or sharing.mask_pii:
            return False
        context = self.app.editor.context
        identity = self.app.identity
        for ref, table, doc_id, version, revision in deps:
            source = lookup_source(ref, context)
            if source is None or is_catalog_hidden(source, ref, table, context):
                return False
            if read := document_read(source):
                if (
                    read.table != table
                    or (doc_id and read.document_id != doc_id)
                    or (version and read.parent_version != version)
                    or (revision and read.revision != revision)
                    or not read.assistant_allows(context, identity)
                ):
                    return False
            elif (
                not confined(source)
                or not can_access_source(source, context, identity=identity)
                or not can_access_table(source, table, context, identity=identity)
            ):
                return False
        return True

    def save(self, ref, run, answer):
        from panel_flowdash.value_text import redact_secrets

        request = self.pending[run.run_id]
        selection, turn = request.selection, request.turn
        if (selection.run is not run or run.surface != 'explore' or (ref.chat_id, ref.run_id) != (run.chat_id, run.run_id)
                or not (turn.citations or turn.sql_results) or not turn.verified or not turn.access.permits(request.model)):
            return False
        for text in (run.question, turn.verified, run.model_id):
            if '://' in text or redact_secrets(text) != text:
                return False
        provenance = json.dumps(saved_turns._serialize_provenance(turn.sql_results), ensure_ascii=False)
        if '://' in provenance or redact_secrets(provenance) != provenance:
            return False
        saved_turns.save(self.session._store, ref, run.identity.user, run.model_id, request.model,
                         self._all_scope_ids(run.scope), selection.documents, run.question, turn,
                         sql_deps=selection.sql_deps)
        selection.reference = ref
        return True

    def delete(self, ref):
        # Only a failed write rolls back to a live, session-only answer.
        request = self.pending.get(ref.run_id)
        if request and request.selection.reference == ref:
            request.selection.reference = None
        if self.session:
            saved_turns.delete(self.session._store, ref, self.app.identity.user)

    def saved(self, ref):
        """Check both halves of a reference. A private row alone cannot revive a deleted chat."""
        session, app = self.session, self.app
        if (not self.history or not session or session.chat is not self or app._open_chat_id() != ref.chat_id or
                not app._assistant_still_allowed() or ref not in self.turns.references(app, ref.chat_id)):
            return None
        saved = saved_turns.load(session._store, ref, app.identity.user)
        if not saved or (not saved.spans and not saved.sql_provenance):
            return None
        if not saved.dependencies and not saved.sql_dependencies:
            return None
        agent = app.agent_session
        model = self.models.get(saved.model)
        if (model is None or saved.model not in session._rights.settings.models or
                agent._running_id(agent.explore_runner) != saved.model or saved_turns.target(model) != saved.target):
            return None
        scope = self.turns.scope(app.editor.dashboard)
        if scope and self._all_scope_ids(scope) != saved.scope:
            return None
        if saved.sql_dependencies and not self.check_sql_dependencies(saved.sql_dependencies):
            return None
        doc_scope = frozenset(k for k in saved.scope if k.startswith(CHIP_SEPARATOR))
        files = self.select(doc_scope) if doc_scope else ()
        if saved_turns.inputs(files) != saved.dependencies:
            return None
        return saved, files

    async def resolve(self, ref, followup):
        # FlowDash's generic history would replay old prose and markers. Only reissue
        # evidence through DocumentTurn, after an explicit follow-up selection.
        if followup is not None or not self.session:
            return None
        version = None
        try:
            version = self._data_version()
            if not (result := self.saved(ref)):
                return None
            saved, files = result
            from .home import data_chips

            offered = {c['id']: c for c in data_chips(self.app.editor.context, self.app.identity)}
            chips = tuple(DataChip.coerce(offered[cid]) for cid in sorted(saved.scope) if cid in offered)
            run = chat_policy.ChatRun(ref.chat_id, ref.run_id, 'explore', saved.model, self.app.identity, chips, saved.question)
            selection = _Selection(
                self, run, files, self.generation, reference=ref, restored=True,
                sql_deps=saved.sql_dependencies,
            )
            citations = []
            if saved.spans:
                with selection.library() as library:
                    citations = await selection.citations(saved, library)
            if not selection.current():
                return None
        except (DocumentError, ValueError, sqlite3.Error):  # cleanup: ignore[silent-except] Same placeholder for all denials.
            return None
        finally:
            # FlowDash publishes the whole batch after the last asynchronous read.
            # An earlier result may have been revoked while this one was pending.
            if self._restored and self.session:
                self._check_batch(version)
        if prior := self._restored.get(ref):
            prior.dispose(clear_draft=False)
        self._restored[ref] = selection
        follow = pn.ui.Button(label='Follow up', size='small', variant='outlined')
        follow.on_click(partial(self.resume, selection))
        view = pn.ui.Column(follow, sizing_mode='stretch_width')
        restored_sql = self._restored_sql_provenance(saved.sql_provenance)
        answer = self._render(selection, saved.answer, citations, view, sql_results=restored_sql)
        return chat_policy.ResolvedTurn(ref, saved.question, answer)

    @staticmethod
    def _restored_sql_provenance(items):
        from ..agent.citations import SqlProvenance, SqlSourceRef

        return [
            SqlProvenance(
                node=item['node'],
                sql=item.get('sql', ''),
                sources=tuple(
                    SqlSourceRef(
                        ref=s['ref'], table=s['table'], document_id=s.get('document_id'),
                        title=s.get('title'), version=s.get('version'), candidate_id=s.get('candidate_id'),
                    )
                    for s in item.get('sources', ())
                ),
                row_count=item.get('row_count', 0),
                columns=tuple(item.get('columns', ())),
            )
            for item in items
        ]

    def _check_batch(self, version):
        try:
            if version == self._data_version():
                return
            if all(prior.current() for prior in self._restored.values()):
                return
        except sqlite3.Error:
            return self.hide_history()
        self.hide_history()

    def resume(self, selection, event):
        if not selection.active() or not selection.current():
            self.hide_history()
            return
        self.set_scope(selection.run.scope)
        self.followup = selection.reference
        self.turns.restore(self.app.agent_session)

    def hide_history(self):
        for selection in self._restored.values():
            selection.dispose()
        self._restored.clear()
        self.turns.hide_restored()

    def attach(self, session, doc):
        from ..data.sharing import sharing

        def watch(obj, callback, names):
            self._cleanup.callback(obj.param.unwatch, obj.param.watch(callback, names))

        agent = self.app.agent_session
        self.turns = agent.chat_turns
        feed = self.app.editor.explore_feed
        if self.history and not all(callable(getattr(obj, name, None)) for obj, name in (
            (self.turns, 'references'), (self.turns, 'hide_restored'), (agent, '_running_id'),
            (self.app.store, '_load_any'), (self.turns, 'restore'),
        )):
            self.history = None
        if not (
            self.turns and callable(self.turns.cancel) and callable(feed._sync_scope) and
            callable(self.app._notify) and hasattr(self.app, "_home_page") and
            callable(chat_policy.ChatPolicyApp._ask_from_home) and "offered" in feed.scope_chip.param
        ):
            raise AttributeError("Missing private chat hooks")
        self.session = session
        self.interactive = (
            doc is not None and hasattr(feed, "chat_configured") and callable(getattr(feed, "configure_chat", None)) and
            callable(getattr(feed, "open_inspector", None)) and callable(getattr(feed, "close_inspector", None))
        )
        if self.interactive and not feed.chat_configured:
            from .add_documents import ChatAttachments

            self.attachments = ChatAttachments(self)
            feed.configure_chat(inspector=True, on_close=self._inspector_closed, composer_action=self.attachments.layout)
            if feed.inspector is not None:
                from .answers import track_citation_inspector

                track_citation_inspector(feed.inspector)
        # data_version is comparable only on the same connection. Never use it to authorize a request.
        self._monitor = sqlite3.connect(session._store._database, check_same_thread=False)
        # Periodic callbacks, restored-history reads and teardown run on different threads, and
        # closing a connection while another thread executes on it can crash the interpreter.
        self._monitor_lock = threading.Lock()
        self._cleanup.callback(self._close_monitor)
        self._version = self._data_version()
        self._catalog = self.files()
        watch(sharing, self._sharing_changed, ["share", "mask_pii"])
        for runner in agent.runners:
            watch(runner, self.forget, "model")
        watch(self.app.editor, self.forget, "dashboard")
        watch(feed.scope_chip, self._scope_changed, "scope")
        self.picker = pn.ui.MultiChoice(label="Documents for this chat", sizing_mode="stretch_width")
        watch(self.picker, self._pick, "value")
        watch(agent.drawer, self._sync_picker, "open")
        self._cleanup.callback(self.picker.param.update, visible=False, options={}, value=[])
        agent._place_notice(self.picker)
        self._cleanup.enter_context(self.app.param.update(data_overview=self.overview))
        attach_home(self.app)
        if doc is not None:
            callback = doc.add_periodic_callback(self.refresh, 2000)
            self._cleanup.callback(_remove_periodic_callback, doc, callback, doc.session_context)

    def _data_version(self):
        with self._monitor_lock:
            return self._monitor.execute("PRAGMA data_version").fetchone()

    def _close_monitor(self):
        with self._monitor_lock:
            self._monitor.close()

    async def overview(self, identity):
        # Replace the SQL promise until panel-extensions/panel-flowdash#629 exposes the subtitle.
        from panel_flowdash.ui import home

        page = self.app._home_page
        if page and page.ask:
            for label in page.ask.__panel__().select(pn.ui.Typography):
                if label.object and label.object == getattr(home, "_SUBHEADING", None):
                    label.object = ("Ask about your documents. Cited answers are saved privately in this chat."
                                    if self.history else "Ask about your documents. Private answers are not saved.")
        return pn.ui.Typography(
            "Pick a document or collection above. Confirm the model before sending titles and passages.", variant="body2",
        )

    def _inspector_closed(self):
        for selection in [self._views.get("explore"), *self._restored.values()]:
            if selection and selection.answer:
                selection.answer.close()

    def notice(self, surface, title, text):
        """
        Show ``title`` and ``text`` above the composer of ``surface`` until the
        next question or a change of the chat's documents.

        Unlike ``AgentSession.show_notice``, a surface without a composer gets
        ``text`` alone in a snackbar: each title summarises its text, so the
        two joined would say the same thing twice.
        """
        notices = self.app.agent_session.surface_notices(surface)
        if notices is None:
            self.app._notify("info", text)
        else:
            notices.show(DOCUMENT_NOTICE_ID, ChatNotice("info", title, text))

    def clear_notice(self, surface):
        self.app.agent_session.show_notice(surface, DOCUMENT_NOTICE_ID, None)

    def forget(self, *_):
        self.previous = self.followup = None
        for surface in ("explore", "assistant"):
            self.clear_notice(surface)
        if self._restored:
            self.hide_history()
        updating = self.attachments and self.attachments.updating
        if self.attachments and not updating:
            self.attachments.clear()
        for selection in self._views.values():
            selection.dispose(clear_draft=not updating)
        self._views.clear()

    def _scope_changed(self, event):
        # FlowDash also republishes the same chips when the composer refreshes.
        if event.new != event.old:
            self.forget()

    def _sharing_changed(self, *_):
        self.generation += 1
        self.forget()
        self._catalog = None

    def close(self):
        attached = self.session is not None and self.session.chat is self
        self.session = None
        self._catalog = ()
        # Every step runs, in reverse order of registration, even if an earlier one fails.
        with ExitStack() as steps:
            if attached:
                steps.callback(self.turns.clear)
            steps.callback(self._cleanup.close)
            steps.callback(self.forget)

    def refresh(self):
        if self.session is None:
            return
        try:
            self.session._check()
            version = self._data_version()
            if self._catalog is not None and self._version == version:
                self._refresh_history(self._catalog)
                if self.attachments:
                    self.attachments.refresh()
                return
            self._version = version
            files = self.files()
        except (DocumentError, sqlite3.Error):
            self._version, files = None, ()
        previous, self._catalog = self._catalog, files
        # A file selected between polls can disappear again before the catalog comparison.
        with pn.io.hold():
            if previous is None:
                # Sharing policy changed, even if it changed back between polls.
                self.app.clear_private_chat()
            else:
                self._refresh_scopes(previous, files)
                self._refresh_history(files)
            from .home import data_chips

            chips = data_chips(self.app.editor.context, self.app.identity)
            feed = self.app.editor.explore_feed
            offered = [DataChip.coerce(c) for c in chips]
            if feed._offered_chips != offered:
                feed._offered_chips = offered
                feed.scope_chip.offered = offered
                page = self.app._home_page
                if page and page.ask:
                    page.ask.load_chips()
            self._sync_picker(chips=chips)
            if self.attachments:
                self.attachments.refresh()

    def _refresh_history(self, files):
        live = self._views.get('explore')
        if not self._restored and not (live and live.reference):
            return
        app, agent = self.app, self.app.agent_session
        chat_id = app._open_chat_id()
        refs = set(self.turns.references(app, chat_id)) if chat_id and app._assistant_still_allowed() else set()
        model_id = agent._running_id(agent.explore_runner)

        def current(selection):
            if selection.reference not in refs or selection.run.model_id != model_id:
                return False
            if selection.sql_deps and not self.check_sql_dependencies(selection.sql_deps):
                return False
            req = _scope_ids(selection.run.scope)
            selected = _selected(files, req) if req else ()
            return saved_turns.inputs(selected) == saved_turns.inputs(selection.documents)

        if live and live.reference and not current(live):
            live.dispose()
            self.previous = None
            self.turns.slots['explore'].param.update(objects=[], visible=False)
            del self._views['explore']
        if any(not current(selection) for selection in self._restored.values()):
            self.hide_history()
            if refs:
                self.turns.restore(agent)

    def _refresh_scopes(self, previous, files):
        turns = self.turns
        current = self.app.editor.dashboard
        for key, chips in list(turns.scopes.items()):
            requested = _scope_ids(chips)
            views = [s for s in self._views.values() if s.run.scope is chips]
            if requested:
                selected = _selected(files, requested)
                before = [s.documents for s in views] or [_selected(previous, requested)]
                fingerprint = saved_turns.inputs(selected)
                sql_ok = all(not s.sql_deps or self.check_sql_dependencies(s.sql_deps) for s in views)
                if selected and sql_ok and all(saved_turns.inputs(old) == fingerprint for old in before):
                    for selection in views:
                        selection.refresh(selected, files)
                    continue
            elif views and all(not s.sql_deps or self.check_sql_dependencies(s.sql_deps) for s in views):
                continue
            elif not views:
                scope = Scope.of(chips, self.app.editor.context)
                if scope is not None and not scope.denied:
                    continue
            del turns.scopes[key]
            surfaces = {selection.run.surface for selection in views}
            for selection in views:
                surface = selection.run.surface
                selection.dispose()
                turns.cancel(surface)
                turns.slots[surface].param.update(objects=[], visible=False)
                del self._views[surface]
                if self.previous and self.previous[0].selection is selection:
                    self.previous = None
            if current is not None and key == current.asset_id:
                self.app.editor.explore_feed._sync_scope()
                # A chat picks its documents in Explore's composer, a dashboard in the drawer's picker.
                surfaces = surfaces or {"explore" if current.kind == CHAT_KIND else "assistant"}
            # After _sync_scope, whose change of scope clears the stacks.
            for surface in sorted(surfaces):
                self.notice(surface, "Select your documents again", "Document access or contents changed. Select your documents again.")

    def files(self, requested=None):
        from ..data.sharing import sharing

        if (not self.session or not self.session._rights.assistant or sharing.share != "sample" or sharing.mask_pii
                or self.session._rights.settings.models.isdisjoint(self.models)):
            return ()
        try:
            return self.session.chat_files(requested)
        except (DocumentError, sqlite3.Error):
            # Clear on failure and retry even if the database hasn't changed.
            self._version = None
            return ()

    def chips(self, identity):
        if identity != self.app.identity:
            return []
        return self._chips(self.files())

    @staticmethod
    def _chips(files):
        counts = Counter(d.collection for d in files)
        labels = {d.collection: d.collection_label for d in files}
        mixed = {d.collection for d in files if d.structural}
        return [
            dict(id=COLLECTION_PREFIX + key, kind="collection", icon="folder",
                 label=labels[key], detail=count_text(count, "document" if key in mixed else "PDF"))
            for key, count in counts.items()
        ] + [
            dict(id=DOCUMENT_PREFIX + d.document_id, kind="document", icon="description",
                 label=" ".join(d.title.split()) or "PDF", detail=d.collection_label) for d in files
        ]

    def select(self, requested):
        return _selected(self.files(requested), requested)

    def selection(self, run):
        if run.model_id not in self.models or run.model_id not in self.session._rights.settings.models:
            return ()
        scope = Scope.of(run.scope, self.app.editor.context)
        if scope is None or not scope.documents:
            return ()
        return scope.documents

    def _sync_picker(self, *_, chips=None):
        if chips is None:
            chips = self.chips(self.app.identity)
        scope = self.turns.scope(self.app.editor.dashboard)
        options = {f"{i}. {c['label']} · {c['detail']}": c['id'] for i, c in enumerate(chips, 1)}
        self._syncing = True
        try:
            self.picker.param.update(options=options, value=[c.id for c in scope if c.id in options.values()])
        finally:
            self._syncing = False

    def _pick(self, event):
        if self._syncing or self.session is None:
            return
        offered = {c["id"]: DataChip.coerce(c) for c in self.chips(self.app.identity)}
        self.set_scope([offered[key] for key in event.new] if offered.keys() >= set(event.new) else [])

    def set_scope(self, chips, *, extending=False):
        asset = self.app.editor.dashboard
        if asset is None:
            return
        previous = self.previous if extending else None
        self.forget()
        self.turns.set_scope(asset.asset_id, chips)
        self.app.editor.explore_feed._sync_scope()
        self._sync_picker()
        if previous:
            access, _, _ = previous
            prior = access.selection
            # Only an explicit attachment can carry context into a larger scope.
            # Keep the original question, model and generation for the consent checks.
            run = replace(prior.run, scope=self.turns.scope(asset))
            files = self.selection(run)
            if (prior.run.chat_id == asset.asset_id and prior.run.surface == 'explore' and
                    saved_turns.inputs(prior.documents) <= saved_turns.inputs(files or ())):
                # Access checks only need run, documents, generation and current(), not a live view or caption.
                # Dropping the saved-turn link makes access check the live, larger selection.
                access.selection = replace(prior, run=run, documents=files, reference=None, parent=None)
                self.previous = previous

    def begin(self, run):
        if self.session is None:
            return None
        self.clear_notice(run.surface)
        attachments = self.attachments if run.surface == 'explore' else None
        if attachments and attachments.wait_for_upload(run):
            return None
        files = self.selection(run)
        mention = attachments.take(run, files) if attachments else None
        previous, self.previous = self.previous, None
        followup, self.followup = self.followup, None
        if prior := self._views.pop(run.surface, None):
            prior.dispose(clear_draft=False)
        scope = Scope.of(run.scope, self.app.editor.context)
        if scope is None:
            self.notice(run.surface, "Pick a document, collection or table", "Pick an available document, collection or table to ask about.")
            return None
        if scope.denied:
            self.notice(run.surface, "Selected data is unavailable", "Selected data is unavailable in this scope.")
            return None
        sql_deps = self.sql_dependencies(scope)
        if not files and not scope.document_refs and not scope.ordinary_refs:
            self.notice(run.surface, "Pick a document, collection or table", "Pick an available document, collection or table to ask about.")
            return None
        selection = _Selection(
            self, run, files, self.generation, mention,
            sql_refs=scope.document_refs, ordinary_refs=scope.ordinary_refs, sql_deps=sql_deps,
        )
        if not selection.current():
            return None
        if files and not selection.direct and not any(d.indexed for d in files):
            self.notice(run.surface, "Wait for indexing", "Wait for indexing or select fewer, smaller documents.")
            return None
        selection.caption = pn.ui.Typography(escape_markdown(selection.coverage), variant="caption")
        self._views[run.surface] = selection
        request = self.pending[run.run_id] = _PrivateRequest(selection, previous, followup)
        return chat_policy.PrivateRun(request, progress="Review document access")

    def _open_review(self, selection, target):
        if not selection.current() or self.session is None:
            return
        if not self.session.tables.can_review(target.document_id):
            return
        self.app.navigate(f"/data/documents/{target.document_id}/{target.version}")

    def _open_data_table(self, selection, ref, table):
        from .data_section import table_url

        if not selection.current() or self.session is None:
            return
        self.app.navigate(table_url(ref, table))

    async def final(self, run, output):
        request = self.pending[run.run_id]
        turn = request.turn
        if output != turn.verified or not await turn.current() or not turn.access.permits(request.model):
            return None
        comparison = turn.comparison if turn.comparison and turn.comparison.rows else None
        if turn.citations or comparison or turn.sql_results:
            self.previous = (
                turn.access, turn.history(), tuple(saved_turns._serialize_provenance(turn.sql_results)),
            )
        view = pn.ui.Column(request.selection.caption, sizing_mode="stretch_width", min_width=0)
        for chip in self.chips(run.identity) if turn.outside else ():
            if chip["kind"] != "document" or chip["id"].removeprefix(DOCUMENT_PREFIX) not in turn.outside:
                continue
            button = pn.ui.Button(label=f"Add to chat: {chip['label']}", variant="text")
            button.on_click(partial(self.add, request.selection, chip["id"]))
            request.selection.buttons[chip["id"]] = button
            view.append(button)
        review_targets = []
        if turn.review_needed and turn.review_requested and not turn.sql_results and self.session is not None:
            for target in turn.review_needed.values():
                can_rev = self.session.tables.can_review(target.document_id)
                review_targets.append(replace(target, can_review=can_rev))
        sql_results = list(turn.sql_results.values())
        answer = self._render(
            request.selection, output, turn.citations, view, comparison,
            sql_results=sql_results, placed_views=turn.placed_views, review_targets=review_targets,
        )
        if self.history and (turn.citations or turn.sql_results) and run.surface == 'explore':
            return replace(answer, save=True)
        return answer

    def _render(
        self, selection, output, citations, view, comparison=None, *,
        sql_results=(), placed_views=(), review_targets=(),
    ):
        from .answers import (
            CitationAnswer, review_needed_view, sql_result_view,
        )

        text = ""
        if (citations or comparison) and self.interactive:
            answer = selection.answer = CitationAnswer(selection, citations)
            answer.render(output, comparison)
            view.insert(0, answer.view)
        else:
            text = _cited_text(output, citations)
        if sql_results:
            sql_card = sql_result_view(
                sql_results,
                ops=selection.sql_ops,
                placed_views=placed_views,
                on_open_table=partial(self._open_data_table, selection),
            )
            if sql_card is not None:
                view.insert(0 if not citations else 1, sql_card)
        if review_targets:
            notice = review_needed_view(
                review_targets, on_review=partial(self._open_review, selection),
            )
            if notice is not None:
                view.insert(0, notice)
        return chat_policy.PrivateAnswer(text, view=view)

    def add(self, selection, key, event):
        if not selection.current():
            return
        for chip in self.chips(selection.run.identity):
            if chip["id"] == key:
                self.set_scope([*selection.run.scope, DataChip.coerce(chip)])
                break

    def cleanup(self, run):
        request = self.pending.pop(run.run_id, None)
        if request and request.turn:
            request.turn.library.close()
        if request and self._views.get(run.surface) is request.selection and not self.turns.slots[run.surface].visible:
            request.selection.dispose()
            del self._views[run.surface]


class _PrivateRequest:
    """Adapt a private ChatRun to one FlowDash agent with fresh, request-local dependencies."""

    def __init__(self, selection, previous, followup):
        self.followup = followup
        self.selection = selection
        self.previous = previous
        self.model = selection.chat.models[selection.run.model_id]
        self.turn = None

    @staticmethod
    def _sql_prior_summary(items):
        from panel_flowdash.value_text import redact_secrets

        summary = []
        for item in items or ():
            node = str(item.get('node', ''))
            sql = str(item.get('sql', ''))
            if not node or not sql or '://' in sql or redact_secrets(sql) != sql or redact_secrets(node) != node:
                continue
            sources = [
                {
                    'ref': s.get('ref', ''),
                    'table': s.get('table', ''),
                    **({'title': s['title']} if s.get('title') else {}),
                    **({'version': s['version']} if s.get('version') else {}),
                }
                for s in item.get('sources', ())
            ]
            summary.append({
                'node': node,
                'sql': sql,
                'row_count': item.get('row_count', 0),
                'columns': list(item.get('columns', ())),
                'sources': sources,
            })
        return summary

    async def _prior(self, library):
        selection = self.selection
        run = selection.run
        if self.followup is not None:
            if run.surface != 'explore' or self.followup.chat_id != run.chat_id:
                return None
            result = selection.chat.saved(self.followup)
            if not result:
                return None
            saved, _ = result
            if (saved.model != run.model_id or saved.dependencies != saved_turns.inputs(selection.documents) or
                    saved.sql_dependencies != selection.sql_deps):
                return None
            citations = await selection.citations(saved, library) if saved.spans else []
            return saved.question, citations, self.followup, saved.sql_provenance
        if not self.previous:
            return None
        previous_access, citations, prior_sql = self.previous
        prior = previous_access.selection
        if (prior.run.surface != run.surface or prior.run.model_id != run.model_id or
                prior.run.chat_id != run.chat_id or prior.run.scope is not run.scope or
                saved_turns.inputs(prior.documents) != saved_turns.inputs(selection.documents) or
                prior.sql_deps != selection.sql_deps or
                (prior.sql_deps and not selection.chat.check_sql_dependencies(prior.sql_deps)) or
                not previous_access.permits(self.model)):
            return None
        return prior.run.question, citations, prior.reference, prior_sql

    async def consent(self, reuse):
        run = self.selection.run
        slot = self.selection.chat.turns.slots[run.surface]
        approve = pn.ui.Button(label="Allow this question", color="primary", variant="contained")
        decision = asyncio.get_running_loop().create_future()
        approve.on_click(lambda _: decision.done() or decision.set_result(True))
        files = self.selection.documents
        titles = ", ".join(" ".join(d.title.split())[:100] for d in files[:3])
        if len(files) > 3:
            titles += f" and {len(files) - 3} more"
        message = f"Send your question, selected filenames and passages to {run.model_id}? "
        if self.selection.mention:
            message += "This includes your selected passage. "
        if reuse:
            which = 'the selected' if self.followup else 'your last'
            message += f"This includes {which} question and its verified passages. "
        if self.selection.chat.history and run.surface == 'explore':
            message += "Cited answers and questions are saved privately. "
        has_sql = bool(self.selection.sql_refs or self.selection.ordinary_refs)
        if has_sql:
            table_names = sorted({dep[1] for dep in self.selection.sql_deps})
            sql_note = f"Approved tables in scope: {', '.join(table_names)}." if table_names else "Approved SQL tables may be queried."
        else:
            sql_note = "Tables are not queried."
        confirmation = pn.ui.Paper(
            self.selection.caption, text_typography(titles or "Published tables", variant="body2"),
            text_typography(message + sql_note, variant="body2"),
            approve, sx={"p": 1}, sizing_mode="stretch_width",
        )
        slot.append(confirmation)
        await decision
        slot.remove(confirmation)

    @asynccontextmanager
    async def run_stream_events(self, prompt, *, deps, model, **kwargs):
        from panel_flowdash.agent import DashboardOps

        from ..agent.assistant import (
            DocumentSqlDeps, create_document_agent, create_document_sql_agent,
        )
        from ..agent.documents import (
            DocumentAccess, DocumentDeps, DocumentTurn,
        )
        from ..agent.history import document_prompt
        from .documents_tables import DocumentSqlGrant

        selection = self.selection
        chat, run = selection.chat, selection.run
        if deps is not run or model is not self.model or not selection.current():
            raise unavailable()
        session = chat.session
        library = await asyncio.to_thread(selection.library)
        access = DocumentAccess(library, model, True, selection=selection)
        turn = self.turn = DocumentTurn(access, model, prompt)
        turn.run_id = run.run_id
        if not access.permits(model):
            raise unavailable()
        if selection.partial:
            turn.errors.add("partial")
        evidence = selected = None
        if selection.mention:
            selected = await turn.reissue([selection.mention.citation], '')
            if not selected:
                chat.notice(run.surface, 'Select the passage again', 'Select the passage again in the current documents.')
                raise unavailable()
        question = ''
        if prior := await self._prior(library):
            question, citations, reference, prior_sql = prior
            if citations:
                evidence = await turn.reissue(citations, question)
            if prior_sql and selection.sql_deps and chat.check_sql_dependencies(selection.sql_deps):
                summary = self._sql_prior_summary(prior_sql)
                if summary:
                    extra = {'sql_results': summary}
                    cost = len(json.dumps(extra, ensure_ascii=False)) + (
                        0 if evidence else len(json.dumps(question, ensure_ascii=False))
                    )
                    if turn.spent + cost <= turn.limit:
                        turn.spent += cost
                        evidence = {**(evidence or {'passages': []}), **extra}
            if evidence:
                selection.parent = reference
            else:
                question = ''
        prompt = document_prompt(prompt, question, evidence, selected=selected)
        if not access.permits(model):
            raise unavailable()
        await self.consent(bool(evidence))
        if not access.permits(model):
            raise unavailable()
        record_document(session._service._project, "assistant_list")
        if selection.sql_refs or selection.ordinary_refs:
            grant = DocumentSqlGrant(
                allowed_refs=selection.sql_refs,
                check=lambda: access.permits(model) and selection.current(),
            )
            turn.sql_grant = grant
            ephemeral_store = MemoryAssetStore()
            ephemeral_chat = ephemeral_store.create_asset(run.identity.user, "Private SQL", kind=CHAT_KIND)
            set_chat_scope(ephemeral_chat, list(run.scope))
            # Build the private editor under its own Document: FlowDash registers itself as the
            # current session's editor and schedules work on the session's document, which must
            # stay with the live editor. The context is shared so bound sources, ACL and session stay live.
            detached = BokehDocument()
            with set_curdoc(detached):
                sql_editor = FlowDash(
                    components=chat.app.editor.components,
                    include_builtin_components=False,
                    user=run.identity.user, store=ephemeral_store, dashboard=ephemeral_chat,
                    notifications=False, history=False,
                )
            sql_editor.context = chat.app.editor.context
            # Keep scope resolution consistent with chat.turns.scopes for this ephemeral chat asset.
            chat.turns.scopes[ephemeral_chat.asset_id] = tuple(run.scope)
            ops = DashboardOps(sql_editor)
            ops._ephemeral_document_sql = True
            ops._document_sql_doc = detached
            selection.sql_editor = sql_editor
            selection.sql_ops = ops
            agent = create_document_sql_agent(model)
            try:
                async with agent.run_stream_events(
                    prompt, deps=DocumentSqlDeps(ops=ops, document_turn=turn), model=model, **kwargs
                ) as events:
                    yield events
            finally:
                chat.turns.scopes.pop(ephemeral_chat.asset_id, None)
        else:
            agent = create_document_agent(model)
            async with agent.run_stream_events(prompt, deps=DocumentDeps(turn), model=model, **kwargs) as events:
                yield events
