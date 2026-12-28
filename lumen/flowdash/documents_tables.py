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

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import partial, wraps
from typing import Any
from weakref import WeakSet

import duckdb
import pandas as pd
import param

from panel_flowdash import current_dashboard, dashboard_context
from panel_flowdash.auth import Identity

from ..documents.models import DocumentError, TableCandidate
from ..documents.policy import unavailable
from ..documents.publications import Publication, Publications, TableReview
from ..pipeline import DataFrame, Pipeline, _SchemaParam
from ..sources import _duckdb_threads as duckdb_threads
from ..sources.base import Source
from ..sources.duckdb import DuckDBSource
from .audit import record_document
from .project import DOCUMENT_SERVICE, DOCUMENT_SESSION

logger = logging.getLogger(__name__)

DENIED = "You do not have permission to read this document table."
DOCUMENT_ENGINES = "lumen.document_engines"
_CONFINED: WeakSet[duckdb.DuckDBPyConnection] = WeakSet()
_ACTIVE: ContextVar[dict[threading.Event, Mapping[str, Any] | None] | None] = ContextVar("document_reads", default=None)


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
        with duckdb_threads.cursor(connection) as cursor:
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

    def catalog_allows(self, root, context):
        # Import here because access uses the source type during authorization.
        from .access import (
            can_access, session_is_admin, source_permissions,
            table_permissions,
        )

        rules = [*source_permissions(root, context), *table_permissions(root, self.table, context)]
        return all(can_access(p, self.identity, admin=lambda: session_is_admin(context)) for p in rules)

    def allows(self, context: Mapping[str, Any], identity: Identity | None) -> bool:
        from .access import session_identity
        from .nodes import _raw_source

        if self.revoked.is_set() or identity is None or identity != self.identity:
            return False
        if session_identity(self.context) != self.identity:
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
        source.tables = {table: source.sql_expr.format(table=table)}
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
        self._session = session
        self._publications = Publications(session._store, session._rights.settings.launcher.profile)
        self._bound: dict[str, _DocumentSource] = {}
        self._editor = self._doc = None
        self._lock = threading.RLock()

    def candidates(self, document_id: str) -> tuple[TableReview, ...]:
        return self._publications.candidates(document_id)

    def publish(self, review: TableReview, name: str, columns) -> Publication:
        """Approve a current review with one (label, type) pair per column, in page order."""
        publication = self._publications.publish(review, name, columns)
        self._changed('publish_table', publication.ref)
        return publication

    def unpublish(self, ref: str) -> None:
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

    def provenance(self, ref: str) -> tuple[TableCandidate, int]:
        """Physical candidate lineage and current parent policy revision for a bound table."""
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
        if context.get(DOCUMENT_SESSION) is not self._session:
            return None
        try:
            return self._publications.revision(ref, version)
        except (DocumentError, sqlite3.Error):  # cleanup: ignore[silent-except] None revokes the grant.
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
        from .nodes import SOURCE_ALIASES_KEY, SOURCES_KEY, bind_source

        ref, table = publication.ref, publication.table
        if ref in (context.get(SOURCE_ALIASES_KEY) or {}):
            return
        read = _Read(context, identity, ref, table, ref, publication.version, publication.revision,
                     self._policy, on_revoke=self._revoked)
        source = _DocumentSource(read)
        try:
            # Resolve aliases and table rules as for the final binding, before loading any rows.
            prospective = {**context, SOURCES_KEY: {**context[SOURCES_KEY], ref: source}}
            if not read.catalog_allows(source, prospective):
                return
            data = self._publications.read(publication)
            with duckdb_threads.lock(source.connection):
                source.connection.from_arrow(data).create(table)
            source.tables = {table: source.sql_expr.format(table=table)}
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
