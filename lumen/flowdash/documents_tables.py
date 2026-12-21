"""Execution policy for document tables, independent of publication and storage.

A host binds one immutable table per session and private DuckDB connection.
The host's policy must return the current, non-repeating revision only while
both the publication and its exact parent version are ready and readable by
this session. Returning None, changing revision or removing the binding
invalidates even previously compiled results. Bind a fresh source after a
revision change or any None from the session policy, even if the table was
only temporarily unavailable.

Document projects only accept confined engines, including for unrelated
queries. Human permission does not grant model access: these sources are
not available to the assistant or metadata enrichment. Pipeline reads
recheck access. Like rendered views, DataFrames and numbers already
delivered to other nodes cannot be recalled.
"""
from __future__ import annotations

import logging
import threading

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import wraps
from typing import Any
from weakref import WeakSet

import duckdb
import pandas as pd
import param

from panel_flowdash import current_dashboard, dashboard_context
from panel_flowdash.auth import Identity

from ..pipeline import DataFrame, Pipeline, _SchemaParam
from ..sources.base import Source
from ..sources.duckdb import DuckDBSource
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
    cls = _DocumentPipeline if document_read(source) else Pipeline
    return cls(source=source, **params)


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

    def allows(self, context: Mapping[str, Any], identity: Identity | None) -> bool:
        # Import here because access uses the source type during authorization.
        from .access import (
            can_access, session_identity, session_is_admin, source_permissions,
            table_permissions,
        )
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
                    self.revoked.set()
                    return False
            if context is not self.context and context is not active.get(self.revoked):
                if self.policy(context, self.publication, self.parent_version) != self.revision:
                    return False
            rules = [*source_permissions(root, self.context), *table_permissions(root, self.table, self.context)]
            return all(can_access(p, identity, admin=lambda: session_is_admin(self.context)) for p in rules) and all(
                check() for check in self.checks
            )
        except Exception as exc:  # cleanup: ignore[blind-except] Fail closed for arbitrary host callbacks.
            logger.warning("Document table access check failed (%s).", type(exc).__name__)
            return False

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

    # A pipeline's result stays its own: it never becomes a view other readers of the document see
    _shares_views = False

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
        # Assigned after __init__, and bound on the new source's own query cursors only, as
        # _shares_views is off, so the results never become views the parent reads or lists.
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
