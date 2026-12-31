"""Session-local bindings and execution policy for reviewed document tables.

A host binds one immutable table per session and private DuckDB connection.
The host's policy must return the current, non-repeating revision only while
both the publication and its exact parent version are ready and readable by
this session. A None result, a revision change, a catalog denial in the
binding's own session or removal of the binding invalidates even previously
compiled results. Bind a fresh source even if the denial was temporary.

Document projects only accept confined engines, including for unrelated
queries. Human permission does not grant model access: these sources are
not available to the assistant or metadata enrichment. Pipeline reads
recheck access. Like rendered views, DataFrames and numbers already
delivered to other nodes cannot be recalled.
"""
from __future__ import annotations

import logging
import sqlite3
import threading

from collections.abc import (
    Callable, Iterator, Mapping, Sequence,
)
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import partial, wraps
from typing import TYPE_CHECKING, Any
from weakref import WeakSet

import duckdb
import pandas as pd
import param

from panel_flowdash import current_dashboard, dashboard_context
from panel_flowdash.auth import Identity

from ..pipeline import DataFrame, Pipeline, _SchemaParam
from ..sources.base import BaseSQLSource, Source
from ..sources.duckdb import DuckDBSource
from .audit import record_document
from .project import DOCUMENT_SERVICE, DOCUMENT_SESSION

if TYPE_CHECKING:
    from ..documents.models import TableCandidate
    from ..documents.publications import Publication, TableReview

logger = logging.getLogger(__name__)

DENIED = "You do not have permission to read this document table."
DOCUMENT_ENGINES = "lumen.document_engines"
_CONFINED: WeakSet[duckdb.DuckDBPyConnection] = WeakSet()
_ACTIVE: ContextVar[dict[threading.Event, Mapping[str, Any] | None] | None] = ContextVar("document_reads", default=None)


@dataclass(frozen=True, repr=False)
class DocumentSqlGrant:
    """Per-run assistant permission to query selected published document refs."""

    allowed_refs: frozenset[str]
    check: Callable[[], bool]
    confirm_edit: Callable[[str, Mapping[str, Any]], bool] | None = None


_SQL_GRANT: ContextVar[DocumentSqlGrant | None] = ContextVar("document_sql_grant", default=None)


def active_document_sql() -> DocumentSqlGrant | None:
    """The active per-run document-SQL assistant grant, or None outside an authorized turn."""
    return _SQL_GRANT.get()


@contextmanager
def document_sql_grant(grant: DocumentSqlGrant | None) -> Iterator[None]:
    """Scope an assistant document-SQL grant to one run."""
    token = _SQL_GRANT.set(grant)
    try:
        yield
    finally:
        _SQL_GRANT.reset(token)


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def assistant_allows_document_source(source: Any, context: Mapping[str, Any] | None = None) -> bool:
    """Whether an explicitly authorized assistant turn may read ``source``, a published document source."""
    from ..data.sharing import sharing

    if sharing.share != "sample" or sharing.mask_pii:
        return False
    read = document_read(source)
    if read is None:
        return False
    grant = _SQL_GRANT.get()
    if grant is None:
        return False
    from .access import session_identity
    from .catalog import is_catalog_hidden
    from .nodes import lookup_source

    if context is None:
        editor = current_dashboard()
        context = editor.context if editor is not None else read.context
    try:
        if not grant.check():
            return False
    except Exception:  # cleanup: ignore[blind-except] Fail closed on host checks.
        return False
    identity = session_identity(context)
    if read.contributors:
        for contributor in read.contributors:
            if isinstance(contributor, _Read):
                if contributor.ref not in grant.allowed_refs:
                    return False
                if not contributor.assistant_allows(context, identity):
                    return False
                bound = lookup_source(contributor.ref, context)
                if is_catalog_hidden(bound, contributor.ref, contributor.table, context):
                    return False
            elif isinstance(contributor, tuple):
                src, tables, statement = contributor
                from .access import (
                    can_access_source, can_access_table, sql_access_denial,
                )
                from .catalog import hidden_reads, hidden_tables

                if not confined(src) or not can_access_source(src, context):
                    return False
                if any(
                    not can_access_table(src, t, context) or is_catalog_hidden(src, None, t, context)
                    for t in tables
                ):
                    return False
                if statement and sql_access_denial(statement, src, context):
                    return False
                if statement and hidden_reads(statement, src, hidden_tables(src, context)):
                    return False
    else:
        if read.ref not in grant.allowed_refs:
            return False
        if is_catalog_hidden(source, read.ref, read.table, context):
            return False
    return read.assistant_allows(context, identity)


def document_project(context: Mapping[str, Any]) -> bool:
    from .nodes import SOURCES_KEY

    return DOCUMENT_ENGINES in context or DOCUMENT_SERVICE in context or DOCUMENT_SESSION in context or any(
        isinstance(source, _DocumentSource) for source in (context.get(SOURCES_KEY) or {}).values()
    )


def confined(source: Source) -> bool:
    """Check the running engine, not its requested configuration or a path blocklist."""
    if not isinstance(source, DuckDBSource) or source.uri not in ("", ":memory:"):
        return False
    connection = source.connection
    if connection is None:
        return False
    if not source._owns_connection and not document_read(source):
        # Only a tracked result can borrow its root's connection. A second
        # host source on a publication's connection would skip its policy.
        from .audit import query_source_of
        from .results import root_of

        root = root_of(query_source_of(source))
        if not isinstance(root, DuckDBSource) or not root._owns_connection or document_read(root):
            return False
        if connection is not root.connection:
            return False
    # DuckDB cannot unlock a locked configuration. Ownership and the
    # connection itself can change, so only reuse the settings check.
    if connection in _CONFINED:
        return True
    try:
        with connection.cursor() as cursor:
            settings = cursor.execute("""
                SELECT current_setting('lock_configuration'), current_setting('enable_external_access'),
                       current_setting('allowed_directories'), current_setting('allowed_paths'),
                       current_setting('temp_directory')
            """).fetchone()
    except duckdb.Error:
        return False
    if settings != (True, False, [], [], ''):
        return False
    _CONFINED.add(connection)
    return True


def document_read(value: Any) -> _Read | None:
    if isinstance(value, Pipeline):
        value = value.source
    return value._read if isinstance(value, _DocumentSource) else None


def require_access(value: Any, context: Mapping[str, Any] | None = None) -> None:
    if read := document_read(value):
        try:
            read.require(context)
        except PermissionError:
            if isinstance(value, Pipeline):
                from .nodes import forget

                forget(value)
            raise
    elif isinstance(value, (Source, Pipeline)):
        context = dashboard_context() if context is None else context
        if document_project(context):
            source = value.source if isinstance(value, Pipeline) else value
            # In-memory rows alone give no assurance about the engine that reads them.
            if not confined(source):
                raise PermissionError("Document projects require a confined query engine.")


def make_pipeline(*, source: Source, **params) -> Pipeline:
    """
    A pipeline a node owns. It watches neither its source nor its steps: the
    dashboard's refresh and a changed node build a new one, and reading its
    data recomputes it once its source reloads (see ``Pipeline._held_is_valid``),
    so a replaced pipeline and its rows are freed as soon as nothing refers to it.
    """
    cls = _DocumentPipeline if document_read(source) else Pipeline
    return cls(source=source, _lean=True, **params)


@contextmanager
def checked_read(value: Any, context: Mapping[str, Any] | None = None) -> Iterator[None]:
    """Share the parent policy check only within one read, including its SQL worker."""
    require_access(value, context)
    read = document_read(value)
    if not read or read.revoked in (_ACTIVE.get() or {}):
        yield
    else:
        active = {read.revoked: context}
        token = _ACTIVE.set(active)
        try:
            yield
        finally:
            # A task with a copy of this context must not keep the grant.
            active.clear()
            _ACTIVE.reset(token)
    require_access(value, context)


def _checked(method):
    @wraps(method)
    def checked(self, *args, **kwargs):
        with checked_read(self):
            return method(self, *args, **kwargs)

    return checked


@dataclass(frozen=True, repr=False)
class _Read:
    context: Mapping[str, Any]
    identity: Identity
    ref: str
    table: str
    publication: str
    parent_version: str
    revision: str
    policy: Callable[[Mapping[str, Any], str, str], str | None]
    checks: tuple[Callable[[], bool], ...] = ()
    revoked: threading.Event = field(default_factory=threading.Event)
    on_revoke: Callable[[_Read], None] | None = None
    document_id: str = ""
    candidate_id: str = ""
    assistant_policy: Callable[[Mapping[str, Any], str, str], str | None] | None = None
    contributors: tuple[Any, ...] = ()

    def catalog_allows(self, root, context):
        # Import here because access uses the source type during authorization.
        from .access import (
            can_access, session_is_admin, source_permissions,
            table_permissions,
        )

        rules = [*source_permissions(root, context), *table_permissions(root, self.table, context)]
        return all(can_access(p, self.identity, admin=lambda: session_is_admin(context)) for p in rules)

    def allows(self, context: Mapping[str, Any], identity: Identity | None) -> bool:
        from .access import (
            can_access_source, can_access_table, session_identity,
        )
        from .nodes import _raw_source

        if self.revoked.is_set() or identity is None or identity != self.identity:
            return False
        if session_identity(self.context) != self.identity:
            return False
        if self.contributors:
            try:
                for contributor in self.contributors:
                    if isinstance(contributor, _Read):
                        if not contributor.allows(self.context, identity):
                            self.revoke()
                            return False
                        if context is not self.context and not contributor.allows(context, identity):
                            return False
                    elif isinstance(contributor, tuple):
                        src, tables, statement = contributor
                        from .access import sql_access_denial

                        if not confined(src) or not can_access_source(src, context, identity=identity):
                            return False
                        if any(not can_access_table(src, t, context, identity=identity) for t in tables):
                            return False
                        if statement and sql_access_denial(statement, src, context, identity=identity):
                            return False
                return all(check() for check in self.checks)
            except Exception as exc:  # cleanup: ignore[blind-except] Fail closed for arbitrary host callbacks.
                logger.warning("Joined document table access check failed (%s).", type(exc).__name__)
                return False
        root = _raw_source(self.ref, self.context)
        if not isinstance(root, _DocumentSource) or root._read.revoked is not self.revoked:
            return False
        if _raw_source(self.ref, context) is not root:
            return False
        try:
            active = _ACTIVE.get() or {}
            if self.revoked not in active:
                current = self.policy(self.context, self.publication, self.parent_version)
                if not self.revision or current != self.revision:
                    self.revoke()
                    return False
            if context is not self.context and context is not active.get(self.revoked):
                if self.policy(context, self.publication, self.parent_version) != self.revision:
                    return False
            if not self.catalog_allows(root, self.context):
                self.revoke()
                return False
            return (context is self.context or self.catalog_allows(root, context)) and all(check() for check in self.checks)
        except Exception as exc:  # cleanup: ignore[blind-except] Fail closed for arbitrary host callbacks.
            logger.warning("Document table access check failed (%s).", type(exc).__name__)
            return False

    def assistant_allows(self, context: Mapping[str, Any], identity: Identity | None = None) -> bool:
        """Whether the assistant may read this table: live access AND parent assistant=True."""
        from .access import session_identity

        if identity is None:
            identity = session_identity(context)
        if not self.allows(context, identity):
            return False
        if self.contributors:
            for contributor in self.contributors:
                if isinstance(contributor, _Read) and not contributor.assistant_allows(context, identity):
                    return False
            return True
        if self.assistant_policy is None:
            return False
        try:
            if not self.revision or self.assistant_policy(self.context, self.publication, self.parent_version) != self.revision:
                return False
            if context is not self.context:
                if self.assistant_policy(context, self.publication, self.parent_version) != self.revision:
                    return False
            return True
        except Exception:  # cleanup: ignore[blind-except] Fail closed on policy check errors.
            return False

    def revoke(self):
        self.revoked.set()
        if self.on_revoke:
            self.on_revoke(self)

    def require(self, context: Mapping[str, Any] | None = None) -> None:
        from .access import session_identity

        if context is None:
            editor = current_dashboard()
            context = editor.context if editor is not None else self.context
        if not self.allows(context, session_identity(context)):
            raise PermissionError(DENIED)

    def narrow(self, *checks: Callable[[], bool]) -> _Read:
        return replace(self, checks=(*self.checks, *checks))


class _Tables(param.ClassSelector):
    # FlowDash samples the tables parameter directly, without calling get_tables.
    def __get__(self, obj, objtype):
        tables = super().__get__(obj, objtype)
        if obj is not None and tables:
            try:
                obj._read.require()
            except PermissionError:
                return {}
        return tables


class _DocumentSource(DuckDBSource):
    """An in-memory engine with no serializable spec or shared caches."""

    cache_data = param.Boolean(default=False, constant=True)

    cache_dir = param.String(default=None, constant=True)

    cache_metadata = param.Boolean(default=False, constant=True)

    cache_schema = param.Boolean(default=False, constant=True)

    tables = _Tables(class_=(list, dict))

    source_type = None

    def __init__(self, read: _Read, *, _connection=None):
        self._read = read
        super().__init__(uri=":memory:", _connection=_connection)
        if _connection is None:
            self.lock_down([])

    @classmethod
    def from_frame(cls, read: _Read, table: str, frame: pd.DataFrame) -> _DocumentSource:
        source = cls(read)
        source._ingest_table(table, frame.copy())
        source.tables = {table: f"SELECT * FROM {_quote_ident(table)}"}
        return source

    def create_sql_expr_source(self, tables, materialize=False, *, read=None):
        self._read.require()
        if materialize:
            raise ValueError("Document queries cannot create shared views.")
        # DuckDBSource.__init__ registers SELECTs as views even with materialize=False.
        # Keep result definitions local to the pipeline and inline them only when read.
        source = type(self)(read or self._read, _connection=self.connection)
        source.tables = {**self.tables, **tables}
        return source

    def to_spec(self, context=None):
        raise PermissionError("Document sources can only be referenced by name.")

    execute = _checked(DuckDBSource.execute)
    fetch = _checked(DuckDBSource.fetch)
    get = _checked(DuckDBSource.get)
    get_metadata = _checked(DuckDBSource.get_metadata)
    get_schema = _checked(DuckDBSource.get_schema)
    get_tables = _checked(DuckDBSource.get_tables)

    async def execute_with_timeout(self, *args, **kwargs):
        self._read.require()
        result = await super().execute_with_timeout(*args, **kwargs)
        self._read.require()
        return result


class _Rows(DataFrame):
    def __get__(self, obj, objtype):
        with checked_read(obj):
            return super().__get__(obj, objtype)


class _Schema(_SchemaParam):
    def __get__(self, obj, objtype):
        require_access(obj)
        return super().__get__(obj, objtype)


class _DocumentPipeline(Pipeline):
    # Pipeline keeps rows and schema on the instance, ahead of any source read.
    data = _Rows()

    schema = _Schema()

    def chain(self, filters=None, transforms=None, sql_transforms=None, **kwargs):
        # Pipeline.chain would mirror rows into a new, unconfined DuckDB.
        if sql_transforms:
            raise PermissionError("Document pipelines cannot be mirrored into another engine.")
        return super().chain(filters=filters, transforms=transforms, **kwargs)

    def _held_is_valid(self):
        require_access(self)
        return super()._held_is_valid()


class DocumentTables:
    """Publish immutable reviews and bind only this session's authorized engines."""

    def __init__(self, session):
        from ..documents.publications import Publications

        self._session = session
        self._publications = Publications(session._store, session._rights.settings.launcher.profile)
        self._bound: dict[str, _DocumentSource] = {}
        self._editor = self._doc = None
        self._lock = threading.RLock()

    def can_review(self, document_id: str) -> bool:
        """Whether this session may open the Extracted Tables review UI for ``document_id``."""
        return self._publications.can_review(document_id)

    def readable_candidates(self, document_id: str, *, assistant: bool = False) -> tuple[TableCandidate, ...]:
        """Extracted table candidates readable by this session."""
        if assistant and not self._session._rights.assistant:
            return ()
        return self._publications.readable_candidates(document_id, assistant=assistant)

    def candidates(self, document_id: str) -> tuple[TableReview, ...]:
        return self._publications.candidates(document_id)

    def publish(self, review: TableReview, name: str, columns) -> Publication:
        """Approve a current review with one (label, type) pair per column, in page order."""
        publication = self._publications.publish(review, name, columns)
        self._changed('publish_table', publication.ref)
        return publication

    def unpublish(self, ref: str) -> None:
        from ..documents.models import DocumentError

        self._publications.unpublish(ref)
        try:
            with self._session._store.transaction(write=True) as db:
                if db.execute("SELECT 1 FROM sqlite_master WHERE name = 'table_cards'").fetchone():
                    db.execute("DELETE FROM table_cards WHERE source_ref = ?", (ref,))
        except (DocumentError, sqlite3.Error):
            pass
        self._changed('unpublish_table', ref)

    def _changed(self, action, ref):
        service = self._session._service
        service._notify()
        record_document(service._project, action, ref)

    def available(self, document_id: str | None = None) -> tuple[Publication, ...]:
        """Authoritative publication records in the store, safe to call off the UI thread."""
        return self._publications.available(document_id)

    def published(self) -> tuple[Publication, ...]:
        """List approvals whose parent and catalog rules still allow this session to read them."""
        with self._lock:
            if self._editor is None:
                return ()
            return tuple(
                p for p in self._publications.available() if (source := self._bound.get(p.ref))
                and source._read.allows(self._editor.context, self._session._rights.identity)
            )

    def assistant_published(self, document_id: str | None = None) -> tuple[Publication, ...]:
        """Approvals currently permitted for the assistant (parent assistant=True, ACL, not hidden)."""
        from .catalog import is_catalog_hidden

        with self._lock:
            if self._editor is None or not self._session._rights.assistant:
                return ()
            context = self._editor.context
            identity = self._session._rights.identity
            items = []
            for p in self._publications.available(document_id):
                source = self._bound.get(p.ref)
                if source is None or not source._read.assistant_allows(context, identity):
                    continue
                if is_catalog_hidden(source, p.ref, p.table, context):
                    continue
                items.append(p)
            return tuple(items)

    def provenance(self, ref: str) -> tuple[TableCandidate, int]:
        """Physical candidate lineage and current parent policy revision for a bound table."""
        from ..documents.policy import unavailable

        with self._lock:
            source = self._bound.get(ref)
        if source is None:
            raise unavailable()
        with checked_read(source):
            return self._publications.provenance(ref)

    def lineage(self, ref: str) -> TableCandidate:
        """Physical rows and cells in publication order, including their page coordinates."""
        return self.provenance(ref)[0]

    def _policy(self, context, ref, version):
        from ..documents.models import DocumentError

        if context.get(DOCUMENT_SESSION) is not self._session:
            return None
        try:
            return self._publications.revision(ref, version)
        except (DocumentError, sqlite3.Error):  # cleanup: ignore[silent-except] None revokes the grant.
            return None

    def _assistant_policy(self, context, ref, version):
        from ..documents.models import DocumentError

        if context.get(DOCUMENT_SESSION) is not self._session or not self._session._rights.assistant:
            return None
        try:
            return self._publications.assistant_revision(ref, version)
        except (DocumentError, sqlite3.Error):  # cleanup: ignore[silent-except] None denies assistant reads.
            return None

    def attach(self, editor, doc):
        from .nodes import SOURCES_KEY

        self._editor, self._doc = editor, doc
        # A host may reuse the nested sources dictionary across editor contexts.
        editor.context[SOURCES_KEY] = {
            ref: source for ref, source in (editor.context.get(SOURCES_KEY) or {}).items() if not document_read(source)
        }
        self.refresh()

    def _schedule(self, callback):
        if self._editor is None:
            return
        if self._doc is None:
            callback()
        else:
            self._doc.add_next_tick_callback(callback)

    def changed(self):
        # Store writes can finish on a worker or in another user's document.
        self._schedule(self.refresh)

    def _revoked(self, read):
        self._schedule(partial(self._remove, read))

    def _remove(self, read, *, closing=False):
        from .nodes import SOURCES_KEY, unbind_source

        with self._lock:
            source = self._bound.get(read.ref)
            if source is None or source._read.revoked is not read.revoked:
                return
            read.revoked.set()
            del self._bound[read.ref]
            source.close()
            sources = self._editor.context.get(SOURCES_KEY, {})
            if sources.get(read.ref) is not source:
                return
            if closing:
                # A destroyed Bokeh document must not receive node refreshes.
                del sources[read.ref]
            else:
                unbind_source(self._editor, read.ref)

    def close(self):
        with self._lock:
            for source in list(self._bound.values()):
                self._remove(source._read, closing=True)
            self._editor = self._doc = None

    def refresh(self):
        """Reconcile by ref and grant, never sharing sources or replacing host bindings."""
        from ..documents.models import DocumentError
        from .access import session_identity
        from .nodes import SOURCES_KEY

        with self._lock:
            if self._editor is None:
                return
            context = self._editor.context
            identity = session_identity(context)
            available = {}
            if context.get(DOCUMENT_SESSION) is self._session and identity == self._session._rights.identity:
                try:
                    available = {p.ref: p for p in self._publications.available()}
                except (DocumentError, sqlite3.Error):
                    logger.warning('Document tables unavailable for this session.')
            for ref, source in list(self._bound.items()):
                if ref not in available or not source._read.allows(context, identity):
                    self._remove(source._read)
            for ref, publication in available.items():
                if ref not in context[SOURCES_KEY]:
                    self._bind(context, identity, publication)

    def _bind(self, context, identity, publication):
        from ..documents.models import DocumentError
        from .nodes import SOURCE_ALIASES_KEY, SOURCES_KEY, bind_source

        ref, table = publication.ref, publication.table
        if ref in (context.get(SOURCE_ALIASES_KEY) or {}):
            return
        read = _Read(context, identity, ref, table, ref, publication.version, publication.revision,
                     self._policy, on_revoke=self._revoked, document_id=publication.document_id,
                     candidate_id=publication.candidate_id, assistant_policy=self._assistant_policy)
        source = _DocumentSource(read)
        try:
            # Resolve aliases and table rules as for the final binding, before loading any rows.
            prospective = {**context, SOURCES_KEY: {**context[SOURCES_KEY], ref: source}}
            if not read.catalog_allows(source, prospective):
                return
            data = self._publications.read(publication)
            source.connection.from_arrow(data).create(table)
            source.tables = {table: f"SELECT * FROM {_quote_ident(table)}"}
            if (self._policy(context, ref, publication.version) != read.revision or
                    not read.catalog_allows(source, prospective)):
                return
            self._bound[ref] = source
        except (DocumentError, sqlite3.Error, duckdb.Error):  # cleanup: ignore[silent-except] Skip only this binding.
            logger.warning('Could not load a document table.')
            return
        finally:
            if ref not in self._bound:
                source.close()
        try:
            bind_source(self._editor, source, ref)
        except PermissionError:
            self._remove(read)


def join_document_sources(sources: Sequence[BaseSQLSource], context: Mapping[str, Any] | None = None) -> _DocumentSource:
    """Safely join confined result sources where at least one derives from a published document table.

    Copies each input's materialized result tables into a fresh confined in-memory
    DuckDB connection whose ``_Read`` re-checks every contributing document policy
    and ordinary source ACL on every read.
    """
    from .access import can_access_source, can_access_table, session_identity
    from .results import expand, results_of, root_of

    if context is None:
        editor = current_dashboard()
        if editor is not None:
            context = editor.context
        else:
            doc_reads = [document_read(s) for s in sources if document_read(s) is not None]
            context = doc_reads[0].context if doc_reads else {}
    identity = session_identity(context)
    contributors: list[Any] = []
    seen_reads: set[int] = set()
    first_read: _Read | None = None
    tables_data: dict[str, tuple[tuple[int, str], pd.DataFrame]] = {}
    stored_schema: dict[str, Any] = {}

    for src in sources:
        root = root_of(src)
        if not confined(root):
            raise PermissionError("Document projects require a confined query engine.")
        require_access(src, context)
        results = results_of(src)
        if read := document_read(src):
            read.require(context)
            if first_read is None:
                first_read = read
            items = read.contributors or (read,)
            for item in items:
                if isinstance(item, _Read):
                    if id(item.revoked) not in seen_reads:
                        seen_reads.add(id(item.revoked))
                        contributors.append(item)
                else:
                    contributors.append(item)
        if not results:
            raise ValueError("Joining across sources requires SQL node results.")
        ordinary_tables: list[str] = []
        ordinary_stmts: list[str] = []
        unparsed = False
        for table, sql in results.items():
            exp_root, statement = expand(sql, src)
            key = (id(exp_root), statement)
            clash = next((name for name in tables_data if name.lower() == table.lower()), None)
            if clash is not None:
                if tables_data[clash][0] != key:
                    raise ValueError(
                        f"Two inputs hold different results named {table!r}; give one of their SQL nodes another table name."
                    )
                continue
            if not document_read(src):
                from .access import sql_access_denial
                from .catalog import hidden_reads, hidden_tables

                if sql_access_denial(statement, exp_root, context, identity=identity):
                    raise PermissionError(DENIED)
                ordinary_stmts.append(statement)
                try:
                    import sqlglot

                    from ..data.relations import listed_reads

                    listed = set(exp_root.get_tables())
                    parsed = sqlglot.parse_one(statement, read=getattr(exp_root, "dialect", None))
                    reads = list(listed_reads(parsed, listed))
                except Exception:
                    unparsed = True
                    reads = list(exp_root.get_tables())
                ordinary_tables.extend(reads)
                if active_document_sql() is not None:
                    try:
                        hidden = hidden_reads(statement, exp_root, hidden_tables(exp_root, context))
                    except Exception:  # cleanup: ignore[blind-except] Fail closed when the query cannot be parsed.
                        hidden = True
                    if hidden:
                        raise PermissionError(DENIED)
            with checked_read(src, context):
                frame = exp_root.execute(statement)
            tables_data[table] = (key, frame)
        if not document_read(src):
            if not can_access_source(root, context, identity=identity):
                raise PermissionError(DENIED)
            used_tables = tuple(dict.fromkeys(ordinary_tables))
            if unparsed:
                used_tables = tuple(dict.fromkeys((*used_tables, *root.get_tables())))
            if any(not can_access_table(root, t, context, identity=identity) for t in used_tables):
                raise PermissionError(DENIED)
            for stmt in ordinary_stmts or [""]:
                contributors.append((root, used_tables, stmt))
        stored_schema.update(src._get_schema_cache() or {})

    if first_read is None:
        raise PermissionError(DENIED)
    joined_read = _Read(
        first_read.context, first_read.identity, first_read.ref, first_read.table,
        first_read.publication, first_read.parent_version, first_read.revision,
        first_read.policy, checks=first_read.checks,
        document_id=first_read.document_id, candidate_id=first_read.candidate_id,
        assistant_policy=first_read.assistant_policy, contributors=tuple(contributors),
    )
    joined = _DocumentSource(joined_read)
    table_exprs: dict[str, str] = {}
    for table, (_, frame) in tables_data.items():
        joined._ingest_table(table, frame.copy())
        table_exprs[table] = f"SELECT * FROM {_quote_ident(table)}"
    joined.tables = table_exprs
    if stored_schema:
        joined._schema_cache = stored_schema
    return joined


def source_provenance(
    source: Any, context: Mapping[str, Any] | None = None, *, sql: str | None = None,
) -> tuple[Any, ...]:
    """Return ``SqlSourceRef`` entries for every contributing source/version of ``source``."""
    from ..agent.citations import SqlSourceRef
    from .access import authorized_sources, authorized_tables, can_access_table
    from .catalog import hidden_tables, is_catalog_hidden
    from .results import expand, root_of

    if context is None:
        editor = current_dashboard()
        if editor is not None:
            context = editor.context
        else:
            read_src = document_read(source)
            context = read_src.context if read_src is not None else {}
    session = context.get(DOCUMENT_SESSION)
    titles: dict[str, str] = {}
    if session is not None:
        from ..documents.models import DocumentError

        try:
            for doc in session._store.list():
                titles[doc.document_id] = doc.title
        except (DocumentError, sqlite3.Error):
            pass

    refs: list[SqlSourceRef] = []
    seen: set[tuple[str, str]] = set()

    def _add(item: SqlSourceRef) -> None:
        key = (item.ref, item.table)
        if key not in seen:
            seen.add(key)
            refs.append(item)

    if read := document_read(source):
        items = read.contributors or (read,)
        for item in items:
            if isinstance(item, _Read):
                _add(SqlSourceRef(
                    ref=item.ref, table=item.table, document_id=item.document_id or None,
                    title=titles.get(item.document_id), version=item.parent_version or None,
                    candidate_id=item.candidate_id or None,
                ))
            elif isinstance(item, tuple):
                src, tables = item[0], item[1]
                ref = next((r for r, v in authorized_sources(context).items() if v is src), src.name)
                for table in tables:
                    if can_access_table(src, table, context) and not is_catalog_hidden(src, ref, table, context):
                        _add(SqlSourceRef(ref=ref, table=table))
    else:
        from .audit import query_source_of

        base = query_source_of(source) if isinstance(source, BaseSQLSource) else source
        root = root_of(base) if isinstance(base, BaseSQLSource) else base
        ref = next((r for r, v in authorized_sources(context).items() if v is root), getattr(root, "name", "source"))
        if isinstance(root, Source):
            hidden = hidden_tables(root, context)
            permitted = [
                t for t in authorized_tables(root, context)
                if t not in hidden and can_access_table(root, t, context)
            ]
        else:
            permitted = []
        tables: list[str] = []
        if sql and isinstance(base, BaseSQLSource) and permitted:
            try:
                import sqlglot

                from ..data.relations import listed_reads

                exp_root, statement = expand(sql, base)
                parsed = sqlglot.parse_one(statement, read=getattr(exp_root, "dialect", None))
                tables = [
                    t for t in listed_reads(parsed, set(permitted))
                    if can_access_table(root, t, context) and not is_catalog_hidden(root, ref, t, context)
                ]
            except Exception:
                tables = []
        if not tables:
            tables = permitted
        for table in tables[:8]:
            _add(SqlSourceRef(ref=ref, table=table))
    return tuple(refs)
