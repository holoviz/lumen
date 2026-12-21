from __future__ import annotations

import asyncio
import os
import re
import shutil
import string
import sys
import threading
import weakref

from contextlib import contextmanager, nullcontext
from typing import TYPE_CHECKING, Any, ClassVar

import duckdb
# https://duckdb.org/docs/stable/clients/python/known_issues#numpy-import-multithreading
import numpy.core.multiarray  # noqa: F401
import pandas as pd
import param
import sqlglot

from ..config import config
from ..pipeline import Pipeline
from ..serializers import Serializer
from ..transforms import Filter
from ..transforms.sql import (
    SQLCount, SQLFilter, SQLLimit, SQLSelectFrom,
)
from ..util import (
    as_pandas, detect_file_encoding, geometry_columns, log,
    normalize_table_name, try_import,
)
from .base import (
    BaseSQLSource, QueryTimeoutError, Source, cached,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd
    import polars as pl
    import pyarrow as pa

# DuckDB reports a geometry column carrying a CRS as GEOMETRY('EPSG:4326')
GEOMETRY_CRS = re.compile(r"GEOMETRY\('(.+)'\)")

# A call of one of DuckDB's read_* table functions, e.g. read_parquet('x.parquet'), but not thread_stats
_READ_CALL = re.compile(r"\bread_\w+\s*\(")

# A table expression that is a single table function call, e.g. read_csv('x.csv')
TABLE_FUNCTION = re.compile(r"^[A-Za-z_]\w*\s*\(.*\)$", re.DOTALL)

MISSING_TABLE = re.compile(r"Table with name\s+\"?([^\s\"!]+)\"?\s+does not exist", re.IGNORECASE)


_ASCII_LOWER = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)


def _fold_ident(name: str) -> str:
    """
    An identifier as DuckDB compares it: ASCII letters case-insensitively,
    every other character as written, so "ÉTÉ" and "été" are two tables.
    """
    return name.translate(_ASCII_LOWER)


# The writes made through Lumen to each database, counted for every source
# reading it: a file by its path, which every connection to it in this
# process shares, a private in-memory database by its connection
_database_writes: dict[str, int] = {}
_connection_writes: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()

def _only_reads(connection, sql: str) -> bool:
    """
    Whether every statement in sql is a SELECT, which includes DESCRIBE, SHOW
    and SUMMARIZE, by DuckDB's own parser on connection, so a parser extension
    it loaded is honoured and nothing is logged. Any other statement, or one
    that does not parse, may write.
    """
    try:
        statements = connection.extract_statements(sql)
    except Exception:
        return False
    return bool(statements) and all(
        statement.type == duckdb.StatementType.SELECT for statement in statements
    )


def _frame_fingerprint(df: pd.DataFrame) -> tuple | None:
    """
    The columns, dtypes and a hash of every row, index included, of df as it is now, or
    None where a cell cannot be hashed, so a frame is never taken to match without it.
    """
    try:
        hashes = pd.util.hash_pandas_object(df, index=True).to_numpy()
    except Exception:
        return None
    return tuple(map(str, df.columns)), tuple(map(str, df.dtypes)), hashes.tobytes()


class _MirrorRegistration:
    """
    A mirror exposed as a table on one connection, shared by every source
    reading it there. While any of them still follows it, one watcher on a
    mirrored Pipeline re-ingests its data and refreshes each reader; it is
    removed, and the registration with it, when the last reader stops.
    """

    def __init__(self, mirror: Any, table: str, views: tuple[threading.Lock, dict], reader: DuckDBSource):
        self.mirror, self.table = mirror, table
        self._lock, self._exposed = views
        self._key = ('mirror', _fold_ident(table))
        self._readers: weakref.WeakSet[DuckDBSource] = weakref.WeakSet([reader])
        self._watcher = None if isinstance(mirror, pd.DataFrame | tuple) else mirror.param.watch(self._update, 'data')
        self._ingested: pd.DataFrame | None = None
        self._fingerprint: tuple | None = None

    def ingested(self, df: pd.DataFrame) -> None:
        """Record the frame the table now holds and its contents as they are now."""
        self._ingested, self._fingerprint = df, _frame_fingerprint(df)

    def _live_readers(self) -> list[DuckDBSource]:
        return [reader for reader in list(self._readers) if reader._connection is not None]

    def add(self, reader: DuckDBSource) -> bool:
        """Follow the mirror for reader too; False once the registration has ended. Called under the lock."""
        if self._exposed.get(self._key) is not self:
            return False
        self._readers.add(reader)
        return True

    def remove(self, reader: DuckDBSource) -> None:
        with self._lock:
            self._readers.discard(reader)
            if self._live_readers():
                return
            if self._exposed.get(self._key) is self:
                del self._exposed[self._key]
        self._unwatch()

    def _unwatch(self) -> None:
        watcher, self._watcher = self._watcher, None
        if watcher is not None:
            self.mirror.param.unwatch(watcher)

    def _update(self, event) -> None:
        with self._lock:
            replaced = self._exposed.get(self._key) is not self
            readers = self._live_readers()
            if not readers and not replaced:
                del self._exposed[self._key]
        if replaced or not readers:
            # Every reader is gone, or another mirror has replaced this one on the connection
            self._unwatch()
            return
        # from_df and select_dtypes are pandas only, and a mirrored
        # Pipeline hands over whichever library its source produced.
        df = as_pandas(event.new)
        for col in df.select_dtypes(include=['string']).columns:
            df[col] = df[col].astype(object)
        # A recomputed frame holding the rows last ingested leaves the table as it is. The frame
        # the table was made from may have been edited in place since, and the Pipeline then
        # notifies with that frame, so only a new frame matching what was ingested is skipped.
        if (
            event.new is not event.old and df is not self._ingested and self._fingerprint is not None
            and _frame_fingerprint(df) == self._fingerprint
        ):
            return
        readers[0]._ingest_table(self.table, df)
        self.ingested(df)
        for reader in readers:
            reader._refresh_mirror(self._key[1], df)


def _quote_ident(ident: str) -> str:
    """Quote a SQL identifier, escaping embedded double quotes."""
    return '"{}"'.format(ident.replace('"', '""'))


class DuckDBSource(BaseSQLSource):
    """
    DuckDBSource provides a simple wrapper around the DuckDB SQL
    connector.

    To specify tables to be queried provide a list or dictionary of
    tables. A SQL expression to fetch the data from the table will
    then be generated using the `sql_expr`, e.g. if we specify a local
    table flights.db the default sql_expr `SELECT * FROM {table}` will
    expand that to `SELECT * FROM flights.db`. If you want to specify
    a full SQL expression as a table you must change the `sql_expr` to
    '{table}' ensuring no further templating is applied.

    Note that certain functionality in DuckDB requires modules to be
    loaded before making a query. These can be specified using the
    `initializers` parameter, providing the ability to define DuckDb
    statements to be run when initializing the connection.
    """

    filter_in_sql = param.Boolean(default=True, doc="""
        Whether to apply filters in SQL or in-memory.""")

    initializers = param.List(default=[], doc="""
        SQL to run when opening the connection. Each list entry runs on
        its own cursor. Use `SET GLOBAL` for settings that later entries
        or queries need to see.""")

    mirrors = param.Dict(default={}, doc="""
        Mirrors the tables into the DuckDB database. The mirrors
        should define a mapping from the table names to the source of
        the mirror which may be defined as a Pipeline or a tuple of
        the source and the table.""")

    load_schema = param.Boolean(default=True, doc="Whether to load the schema")

    sql_expr = param.String(default='SELECT * FROM {table}', doc="""
        The SQL expression to execute.""")

    ephemeral = param.Boolean(default=False, doc="""
        Whether the data is ephemeral, i.e. manually inserted into the
        DuckDB table or derived from real data.""")

    geometry_crs = param.String(default=None, allow_None=True, doc="""
        CRS to reapply to geometry columns after the WKB roundtrip through
        DuckDB, used as a fallback when the column type carries no CRS of its
        own. May be set explicitly for a known dataset; an ingested frame
        instead records its CRS on the GEOMETRY column type itself.""")

    read_only = param.Boolean(default=None, doc="""
        Whether to open the DuckDB database in read-only mode.""")

    tables = param.ClassSelector(class_=(list, dict), doc="""
        List or dictionary of tables.""")

    table_params = param.Dict(default={}, doc="""
        Dictionary mapping table names to lists of SQL parameters.
        Parameters are used with placeholders (?) in SQL expressions.""")

    uri = param.String(doc="The URI of the DuckDB database")

    source_type = 'duckdb'

    _tracks_changes = True

    # Whether a source made on another's connection may replace the connection's views
    _shares_views: ClassVar[bool] = True

    dialect = 'duckdb'

    cancels_queries: ClassVar[bool] = True

    _install_extension_pattern = re.compile(r"^\s*INSTALL\s+([A-Za-z_][\w]*)\s*;?\s*$", re.IGNORECASE)

    def __init__(self, **params):
        connection = params.pop('_connection', None)
        views = params.pop('_views', None)
        params["read_only"] = params.get('read_only', params.get("uri") not in (None, ':memory:'))
        super().__init__(**params)
        # A connection handed in belongs to the caller, so close() leaves it open
        self._owns_connection = not connection
        # The registrations of the mirrors this source reads, shared with the other sources on its connection
        self._mirrors: list[_MirrorRegistration] = []
        # The keys of the results cached for each mirrored table, by its folded name
        self._table_cache_keys: dict[str, set[str]] = {}
        # Counts the re-ingests of mirrored Pipelines, so a change to the rows they select is seen
        self.mirror_revision = 0
        # The body of each view created on the connection and, under ('mirror', table), each
        # mirror exposed on it, and the lock creating them, shared by the sources reusing it,
        # so their tables are not created again, concurrently or at all.
        self._views: tuple[threading.Lock, dict[Any, Any]] = views if connection and views else (threading.Lock(), {})
        if connection:
            self._connection = connection
        else:
            self._connection = duckdb.connect(self.uri, read_only=self.read_only)
            for init in self.initializers:
                self._run_initializer(init)

        self._processing_tables = False
        # The view each of this source's tables reads, by folded name: its quoted name and body
        self._own_views: dict[str, tuple[str, str]] = {}
        # The views a source on another's connection makes on each of its own cursors instead
        self._local_views: dict[str, tuple[str, str]] = {}
        self._process_tables()
        # Queries name the views, so a change to a table's definition has to reach them
        self.param.watch(self._tables_changed, 'tables')

        lock, exposed = self._views
        for table, mirror in self.mirrors.items():
            key = ('mirror', _fold_ident(table))
            with lock:
                current = exposed.get(key)
                if current is not None and current.mirror is mirror and current.add(self):
                    # A source made from another on its connection, e.g. by
                    # create_sql_expr_source, finds the other's mirror there
                    # already, which the shared registration keeps current for both
                    self._mirrors.append(current)
                    continue
                registration = exposed[key] = _MirrorRegistration(mirror, table, self._views, self)
            if current is not None:
                # The mirror it replaces on the connection stops following its upstream now
                current._unwatch()
            self._mirrors.append(registration)
            if isinstance(mirror, pd.DataFrame):
                df = mirror
            elif isinstance(mirror, tuple):
                source, src_table = mirror
                df = source.get(src_table)
            else:
                df = mirror.data
            df = as_pandas(df)
            try:
                for col in df.select_dtypes(include=['string']).columns:
                    df[col] = df[col].astype(object)
                self._ingest_table(table, df)
            except (duckdb.CatalogException, duckdb.ParserException):
                continue
            registration.ingested(df)

    def _defined_tables(self) -> dict | list:
        """
        The tables as assigned, also where a subclass's descriptor hides them from a reader
        without access, so processing never writes the hidden view back as the definition.
        """
        return param.Parameter.__get__(type(self).param['tables'], self, type(self))

    def _process_tables(self) -> None:
        """Register file-based tables and create a view for each table given as a query or file."""
        # A file-based table processed before comes back as the view reading it
        previous, read_views = getattr(self, "_file_based_tables", {}), getattr(self, "_file_views", {})
        self._file_based_tables, self._file_views = {}, {}
        tables = self._defined_tables()
        if isinstance(tables, dict):
            processed_tables = {}
            sql_based_tables = {}
            # First pass: separate file paths from SQL expressions
            for table_name, table_expr in tables.items():
                if table_name in previous and table_expr == read_views.get(table_name):
                    self._file_based_tables[table_name] = previous[table_name]
                elif isinstance(table_expr, str) and self._is_file_path(table_expr):
                    # Must match normalize_table, which every lookup goes
                    # through. Substituting non-word characters alone left the
                    # leading underscore an absolute path produces, so the
                    # registered key did not survive its own normalization and
                    # the source could not find its own table.
                    table_name = normalize_table_name(table_name)
                    self._file_based_tables[table_name] = table_expr
                else:
                    sql_based_tables[table_name] = table_expr

            # Second pass: create views for file-based tables
            for table_name, file_path in self._file_based_tables.items():
                # Auto-detect file type and create appropriate view
                read_expr = self._create_file_read_expr(file_path)
                quoted_table = self._create_view(table_name, read_expr)
                processed_tables[table_name] = read_expr if quoted_table is None else f"SELECT * FROM {quoted_table}"
                self._file_views[table_name] = processed_tables[table_name]

            # Third pass: process SQL-based tables (which may reference file-based tables)
            views = []
            for table_name, sql_expr in sql_based_tables.items():
                table_alias = self.normalize_table(table_name)
                # Skip non-string expressions (e.g., dicts)
                # Prevent recursive view creation
                equivalent_sql_exprs = (
                    self.sql_expr.format(table=f'"{table_name}"'),
                    self.sql_expr.format(table=table_name),
                )
                if not isinstance(sql_expr, str) or sql_expr in equivalent_sql_exprs:
                    processed_tables[table_alias] = sql_expr
                    continue

                # Every other definition (a query, CTE, table function or another table's name) becomes
                # a view, so SQL naming the table reads what the definition selects now.
                views.append((table_alias, sql_expr))
                processed_tables[table_alias] = sql_expr
            # A view can only be made once the tables it reads exist, so one reading a table
            # defined after it is made again later; whatever still fails is reported then.
            while views:
                failed = [(name, expr) for name, expr in views if not self._sync_view(name, expr, warn=False)]
                if len(failed) == len(views):
                    for name, expr in failed:
                        self._sync_view(name, expr)
                    break
                views = failed

            self.tables = processed_tables
            # A table no longer defined here has no view of its own
            defined = {
                _fold_ident(t[1:-1].replace('""', '"') if len(t) > 1 and t[0] == t[-1] == '"' else t)
                for t in processed_tables
            }
            self._own_views = {key: view for key, view in self._own_views.items() if key in defined}
            self._local_views = {key: view for key, view in self._local_views.items() if key in defined}
            tables = processed_tables
        self._processed_tables = dict(tables) if isinstance(tables, dict) else None

        if (
            self._owns_connection and self.uri and not self.uri.startswith(':memory:')
            and not self.ephemeral and not self.mirrors
        ):
            # Two files can produce the same SELECT once exposed as views.
            uri = self.uri if '://' in self.uri or self.uri.startswith('md:') else os.path.abspath(self.uri)
            self._cache_scope = (uri, dict(self._file_based_tables))

    def _tables_changed(self, event: param.parameterized.Event) -> None:
        # Source clears the cache on a change to tables, as on any reload parameter
        if self._processing_tables:
            return
        self._processing_tables = True
        try:
            self._process_tables()
        finally:
            self._processing_tables = False

    def _sync_view(self, name: str, sql_expr: str, warn: bool = True) -> bool:
        """
        Point the view `name` at what `sql_expr` selects, normalized as get_sql_expr does. A
        definition that names the table itself, or that cannot become a view, drops the view this
        source created for an earlier definition, so a query inlines the current one instead.
        Returns False only if making the view failed.
        """
        stripped = sql_expr.strip()
        try:
            body = (
                f"SELECT * FROM {stripped}" if TABLE_FUNCTION.match(stripped)
                else SQLSelectFrom(sql_expr=self.sql_expr, read=self.dialect).apply(stripped)
            )
            parsed = sqlglot.parse_one(body, read=self.dialect)
            ctes = {cte.alias_or_name.lower() for cte in parsed.find_all(sqlglot.exp.CTE)}
            names = {t.name.lower() for t in parsed.find_all(sqlglot.exp.Table)} - ctes
        except Exception:
            body, names = None, set()
        # A source on another's connection, e.g. from create_sql_expr_source, has always replaced the
        # connection's view for a query or table function, which sources listing the table then read.
        # Any other definition it makes is a view on its own query cursors, so deriving one never
        # changes what the others read or list.
        local = not self._owns_connection and not (
            self._shares_views and (stripped.upper().startswith('SELECT') or TABLE_FUNCTION.match(stripped))
        )
        failed = False
        if body is not None and name.strip('"').lower() not in names:
            if self._create_view(name, body, local=local, warn=warn):
                return True
            failed = True
        quoted = name if name.startswith('"') and name.endswith('"') else f'"{name}"'
        unquoted = quoted[1:-1].replace('""', '"')
        key = _fold_ident(unquoted)
        own = self._own_views.pop(key, None)
        self._local_views.pop(key, None)
        lock, created = self._views
        with lock:
            # Another source's later definition of the name stays on the connection
            if own is not None and created.get(key) == own[1]:
                del created[key]
                with self._writing():
                    self._drop_relation('VIEW', unquoted)
        return not failed

    def _query_cursor(self):
        """
        A cursor for a query on this source: its tables as defined now. Each table a source on
        another's connection defines, and each one whose view on the connection another source
        has since redefined, is a temporary view of this source's definition on this cursor only.
        A name a frame or mirror has since replaced reads what replaced it, as before.
        """
        self._sync_tables()
        cursor = self._connection.cursor()
        lock, created = self._views
        with lock:
            shadowed = [
                (quoted, body) for key, (quoted, body) in self._own_views.items()
                if created.get(key) not in (None, body)
            ]
        if failed := self._bind_views(cursor, [*shadowed, *self._local_views.values()]):
            cursor.close()
            raise next(iter(failed.values()))
        return cursor

    @staticmethod
    def _bind_views(cursor, views: list[tuple[str, str]]) -> dict[str, Exception]:
        """
        Create each view as a temporary view on cursor, returning the error of each one that
        could not be, by quoted name. A view needs what it reads when it is created, so one
        reading another of them is tried again once that one exists.
        """
        pending = list(views)
        while pending:
            failed: dict[str, Exception] = {}
            for quoted, body in pending:
                try:
                    cursor.execute(f"CREATE OR REPLACE TEMP VIEW {quoted} AS {body}")
                except duckdb.Error as e:
                    failed[quoted] = e
            if len(failed) == len(pending):
                return failed
            pending = [(quoted, body) for quoted, body in pending if quoted in failed]
        return {}

    def _sync_tables(self) -> None:
        """Bring the views in line with a tables mapping edited in place since it was processed."""
        tables = self._defined_tables()
        if not isinstance(tables, dict) or tables == self._processed_tables or self._processing_tables:
            return
        self._processing_tables = True
        try:
            self._process_tables()
        finally:
            self._processing_tables = False
        # The mapping object may be the one processed before, so nothing else clears what it cached
        self.clear_cache()

    def _write_counts(self) -> tuple[Any, Any] | None:
        """
        Where the writes to this source's database are counted, and its key
        there; None for a remote database, e.g. MotherDuck, which others write.
        """
        uri = self.uri or ':memory:'
        if '://' in uri or uri.startswith('md:') or self._connection is None:
            return None
        if uri == ':memory:':
            return _connection_writes, self._connection
        # A named in-memory database is shared by name
        return _database_writes, uri if uri.startswith(':memory:') else os.path.realpath(uri)

    def _record_write(self) -> None:
        if (counts := self._write_counts()) is not None:
            writes, key = counts
            writes[key] = writes.get(key, 0) + 1

    @contextmanager
    def _writing(self, sql: str | None = None, cursor=None):
        """
        Count a write to this source's database, unless sql, parsed on
        cursor, only reads, both before and after it runs, failed or not, so
        neither a read made before nor one made while it runs matches the
        revision after it.
        """
        if sql is not None and cursor is not None and _only_reads(cursor, sql):
            yield
            return
        self._record_write()
        try:
            yield
        finally:
            self._record_write()

    def _revision(self) -> tuple | None:
        revision = super()._revision()
        if revision is None or (counts := self._write_counts()) is None:
            return None
        writes, key = counts
        return (*revision, writes.get(key, 0))

    def _cached(self, key: str, table: str) -> None:
        folded = _fold_ident(table)
        if any(_fold_ident(name) == folded for name in self.mirrors):
            self._table_cache_keys.setdefault(folded, set()).add(key)

    def _evicted(self, key: str) -> None:
        if self._disk_cache_enabled:
            # Its file stays, so a mirror update still has to drop it
            return
        for table, keys in list(self._table_cache_keys.items()):
            keys.discard(key)
            if not keys:
                del self._table_cache_keys[table]

    def clear_cache(self, *events: param.parameterized.Event):
        super().clear_cache(*events)
        if not self._disk_cache_enabled:
            # Only results still held need dropping when a mirror updates
            self._table_cache_keys = {
                table: kept for table, keys in self._table_cache_keys.items() if (kept := keys & self._cache.keys())
            }

    def _refresh_mirror(self, table: str, df: pd.DataFrame) -> None:
        """
        Drop every result cached for the mirrored table, filtered or not, and
        cache its new data under the name this source gives it.
        """
        self._cache_generation += 1
        self.mirror_revision += 1
        for key in self._table_cache_keys.pop(table, ()):
            self._cache.pop(key, None)
            if self._disk_cache_enabled:
                path = self.root / self.cache_dir / f'{key}.parq'
                if path.is_dir():
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    path.unlink(missing_ok=True)
                path.with_suffix('.backend').unlink(missing_ok=True)
        name = next((name for name in self.mirrors if _fold_ident(name) == table), None)
        if name is not None:
            self._set_cache(df, name)

    def stop_mirroring(self) -> None:
        """
        Stop re-ingesting mirrored Pipelines for this source when their data
        changes; the tables keep what they hold. Other sources reading the
        same mirror on the connection keep following it.
        """
        for registration in self._mirrors:
            registration.remove(self)
        self._mirrors = []

    @property
    def connection(self):
        return self._connection

    def lock_down(self, directories: Sequence[str | os.PathLike]) -> None:
        """
        Confine SQL run on this source's connection to reading the files
        under ``directories``: no other file, no network, no extension
        installed or loaded and no secret stored, with the configuration
        locked so no query can lift it. Views created before keep working.
        Raises if the connection cannot be confined (DuckDB before 1.3 has
        no ``allowed_directories``), so a caller never uses one left half-open,
        and if ``directories`` is a single path or names an empty one, which
        would otherwise open every directory its characters spell or the
        working directory.

        Every source sharing the connection is confined with it.
        """
        if isinstance(directories, (str, bytes, os.PathLike)):
            raise TypeError("lock_down takes a list of directories, not a single path.")
        allowed: dict[str, None] = {}
        for directory in directories:
            if not str(os.fspath(directory)).strip():
                raise ValueError("lock_down cannot confine a connection to an empty directory path.")
            # DuckDB compares the paths as written, so a view reading a relative path needs the relative form too
            for path in (os.path.normpath(directory), os.path.abspath(directory), os.path.realpath(directory)):
                allowed[path.rstrip(os.sep) + os.sep] = None
        listed = ", ".join("'{}'".format(path.replace("'", "''")) for path in allowed)
        with self._connection.cursor() as cursor:
            for statement in (
                "SET autoinstall_known_extensions = false",
                "SET autoload_known_extensions = false",
                "SET allow_community_extensions = false",
                "SET allow_unsigned_extensions = false",
                "SET allow_persistent_secrets = false",
                # DuckDB adds its temp directory (.tmp in the working directory, shared
                # by every connection) to the allowed ones unless it is unset.
                "SET temp_directory = ''",
                f"SET allowed_directories = [{listed}]",
                "SET enable_external_access = false",
                "SET lock_configuration = true",
            ):
                cursor.execute(statement)

    def _create_view(self, name: str, body: str, local: bool = False, warn: bool = True) -> str | None:
        """
        Create a view `name` defined by `body`, returning its quoted name or None on failure.
        A local view is made on each of this source's query cursors instead of the connection.
        """
        quoted = name if name.startswith('"') and name.endswith('"') else f'"{name}"'
        lock, created = self._views
        unquoted = quoted[1:-1].replace('""', '"')
        # DuckDB matches identifiers case-insensitively, quoted or not
        key = _fold_ident(unquoted)
        try:
            with lock:
                if (previous := created.get(key)) == body:
                    self._own_views[key] = (quoted, body)
                    self._local_views.pop(key, None)
                    return quoted
                if local:
                    local = {**self._local_views, key: (quoted, body)}
                    with self._connection.cursor() as cursor:
                        if error := self._bind_views(cursor, list(local.values())).get(quoted):
                            raise error
                    self._own_views.pop(key, None)
                    self._local_views = local
                    return quoted
                with self._connection.cursor() as cursor:
                    # Counted as a write unless the view is provably new: another source,
                    # connection or library may have made the one this replaces
                    try:
                        new = previous is None and not any(
                            _fold_ident(view) == key for (view,) in cursor.execute(
                                "SELECT view_name FROM duckdb_views() WHERE NOT internal"
                            ).fetchall()
                        )
                    except duckdb.Error:
                        new = False
                    with nullcontext() if new else self._writing():
                        cursor.execute(f"CREATE OR REPLACE VIEW {quoted} AS {body}")
                created[key] = body
                self._own_views[key] = (quoted, body)
                self._local_views.pop(key, None)
        except Exception as e:
            # Queries naming the table then fail with a catalog error that
            # hides this cause, so surface it here.
            if warn:
                log.warning(f"DuckDBSource could not create a view for table {name!r}: {e}")
            return None
        return quoted

    def missing_table(self, error: Exception) -> str | None:
        if not isinstance(error, duckdb.CatalogException) or not (match := MISSING_TABLE.search(str(error))):
            return None
        name = match.group(1)
        # DuckDB resolves identifiers case-insensitively.
        return next((table for table in self.get_tables() if _fold_ident(table) == _fold_ident(name)), name)

    async def execute_with_timeout(self, sql_query: str, timeout: float | None, fetch: bool = False):
        cursor = self._query_cursor()
        timed_out = threading.Event()

        def run():
            with cursor:
                if timed_out.is_set():
                    return None
                if fetch:
                    return self._fetch_df(cursor, sql_query, date_as_object=True, backend=self.dataframe_backend)
                return self._fetch_df(cursor, sql_query)

        work = asyncio.ensure_future(asyncio.to_thread(run))
        # The interrupted statement's error is expected, so asyncio should not report it as never retrieved
        work.add_done_callback(lambda done: done.cancelled() or done.exception())
        try:
            return await asyncio.wait_for(asyncio.shield(work), timeout)
        except (TimeoutError, asyncio.CancelledError) as e:
            # DuckDB drops an interrupt sent just before the statement starts, so it is sent again
            # until the worker closes the cursor, for up to a second.
            timed_out.set()
            for _ in range(20):
                try:
                    cursor.interrupt()
                except duckdb.ConnectionException:
                    break
                finished, _ = await asyncio.wait([work], timeout=0.05)
                if finished:
                    break
            if isinstance(e, asyncio.CancelledError):
                raise
            raise QueryTimeoutError(f"The query did not finish within {timeout} seconds.") from e

    def _ingest_table(self, name: str, df: pd.DataFrame):
        """Expose a DataFrame on the connection under `name`.

        A frame without geometry columns is exposed as a view directly.
        DuckDB's pandas scanner does not understand the geometry dtype, so
        geometry columns pass through WKB and ST_GeomFromWKB into a native
        GEOMETRY table instead. WKB carries no CRS, so each column's CRS is
        recorded on its GEOMETRY('<crs>') column type for `_fetch_df` to
        reapply after fetching.
        """
        lock, created = self._views
        with lock:
            # A view this replaces is made again when asked for, even with the same body
            created.pop(_fold_ident(name), None)
        with self._writing():
            self._expose_frame(name, df)

    def _expose_frame(self, name: str, df: pd.DataFrame):
        geom_cols = geometry_columns(df)
        if not geom_cols:
            self._drop_relation('TABLE', name)
            self._connection.from_df(df).to_view(name)
            return
        gpd = try_import("geopandas")
        wkb, crs = pd.DataFrame(df).copy(), {}
        for col in geom_cols:
            series = gpd.GeoSeries(df[col])
            crs[col] = series.crs
            wkb[col] = series.to_wkb()

        def geom_expr(col: str) -> str:
            expr = f'ST_GeomFromWKB({_quote_ident(col)})'
            if crs[col] is not None:
                expr += "::GEOMETRY('{}')".format(str(crs[col]).replace("'", "''"))
            return f'{expr} AS {_quote_ident(col)}'

        selected = ', '.join(
            geom_expr(c) if c in geom_cols else _quote_ident(c)
            for c in df.columns
        )
        self._connection.execute('INSTALL spatial;\nLOAD spatial;')
        self._set_axis_order()
        self._connection.register(f'{name}__wkb', wkb)
        try:
            self._drop_relation('VIEW', name)
            # Materialized as a real table: a view over the registered frame
            # would be invisible to the cursors queries run on.
            self._connection.execute(
                f'CREATE OR REPLACE TABLE {_quote_ident(name)} AS '
                f'SELECT {selected} FROM {_quote_ident(name + "__wkb")}'
            )
        finally:
            self._connection.unregister(f'{name}__wkb')

    def _drop_relation(self, kind: str, name: str):
        """Drop a leftover `kind` under `name` so a re-ingest can flip between
        view (plain frame) and table (geometry frame), e.g. a mirrored
        Pipeline whose update gains or loses geometry columns: CREATE OR
        REPLACE only replaces a relation of its own kind. A type mismatch on
        the drop raises CatalogException instead of honoring IF EXISTS, but
        then the name holds the kind CREATE OR REPLACE replaces anyway.
        """
        try:
            self._connection.execute(f'DROP {kind} IF EXISTS {_quote_ident(name)}')
        except duckdb.CatalogException:
            pass

    def _set_axis_order(self) -> None:
        """
        Keep the spatial extension's pre-2.0 axis order, (latitude, longitude)
        for the sphere and spheroid functions, whatever the DuckDB version.
        DuckDB 2.0 raises from them until the order is set explicitly, and
        2.1 will assume (longitude, latitude), which would make the flipped
        queries Lumen advises wrong without an error. Global, so cursors see it.
        """
        try:
            self._connection.execute('SET GLOBAL geometry_always_xy = false')
        except duckdb.Error:
            # Versions before 2.0 have no such setting
            pass

    def _run_initializer(self, init: str) -> None:
        try:
            # Counted as a write whatever it says: an initializer can change any setting or table
            with self._connection.cursor() as cursor, self._writing():
                cursor.execute(init)
            if re.search(r'\bLOAD\s+spatial\b', init, re.IGNORECASE):
                self._set_axis_order()
        except duckdb.IOException as e:
            message = str(e)
            if "delete file" in message and "duckdb_extension" in message:
                return
            match = self._install_extension_pattern.match(init)
            if (
                sys.platform == 'win32'
                and match is not None
                and 'Could not move file: Access is denied.' in message
            ):
                # DuckDB extension installs can hit transient file locking on Windows.
                # If the extension is already present, LOAD succeeds and we can continue.
                extension = match.group(1)
                with self._connection.cursor() as cursor:
                    cursor.execute(f"LOAD {extension};")
                if extension.lower() == 'spatial':
                    self._set_axis_order()
                return
            raise

    def _is_file_path(self, table_expr: str) -> bool:
        """
        Detect if a table expression is a file path vs SQL expression.

        Returns True if it's likely a file path, False if it's SQL.
        """
        if not isinstance(table_expr, str):
            return False
        file_extensions = ('.csv', '.parquet', '.json', '.jsonl', '.ndjson', '.tsv')
        if any(table_expr.lower().endswith(ext) for ext in file_extensions):
            return True
        return False

    def _create_file_read_expr(self, file_path: str) -> str:
        """
        Create appropriate DuckDB read expression based on file extension.
        """
        file_lower = file_path.lower()

        if file_lower.endswith('.csv'):
            encoding = detect_file_encoding(file_path)
            return f"SELECT * FROM READ_CSV('{file_path}', encoding='{encoding}')"
        elif file_lower.endswith('.parquet'):
            return f"SELECT * FROM READ_PARQUET('{file_path}')"
        elif file_lower.endswith(('.json', '.jsonl', '.ndjson')):
            return f"SELECT * FROM READ_JSON('{file_path}')"
        elif file_lower.endswith('.tsv'):
            return f"SELECT * FROM READ_CSV('{file_path}', delim='\t')"
        else:
            # Default to CSV for unknown extensions
            return f"SELECT * FROM READ_CSV('{file_path}')"

    @classmethod
    def _recursive_resolve(
        cls, spec: dict[str, Any], source_type: type[Source]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        spec, refs = super()._recursive_resolve(spec, source_type)
        return spec, refs

    def _serialize_tables(self):
        tables = {}
        for t in self.get_tables():
            tdf = self.get(t)
            serializer = Serializer._get_type(config.serializer)()
            tables[t] = serializer.serialize(tdf)
        return tables

    def _process_sql_paths(self, sql_expr: dict | str) -> str:
        if isinstance(sql_expr, dict):
            return {self._process_sql_paths(k): v for k, v in sql_expr.items()}

        # Check if this is a raw file path (not a SQL expression)
        if self._is_file_path(sql_expr):
            if not re.match(r'^(?:http|ftp)s?://', sql_expr) and not os.path.isabs(sql_expr):
                return os.path.abspath(sql_expr)
            return sql_expr

        # Look for read_* patterns (case insensitive) like read_parquet, READ_CSV etc.
        matches = re.finditer(r"(?i)read_\w+\('([^']+)'\)", sql_expr)
        processed_sql = sql_expr

        for match in matches:
            file_path = match.group(1)
            # Ensure it isn't a URL and convert to absolute path if it's not already
            if re.match(r'^(?:http|ftp)s?://', file_path):
                continue
            if not os.path.isabs(file_path):
                abs_path = os.path.abspath(file_path)
                # Replace the old path with the absolute path in the SQL
                processed_sql = processed_sql.replace(
                    f"'{file_path}'", f"'{abs_path}'"
                )
        return processed_sql

    def to_spec(self, context: dict[str, Any] | None = None) -> dict[str, Any]:
        spec = super().to_spec(context)
        if self.ephemeral:
            spec['tables'] = self._serialize_tables()
        # Handle tables that are either a list or dictionary
        elif isinstance(self.tables, list):
            spec['tables'] = [self._process_sql_paths(table_name) for table_name in self.tables]
        elif isinstance(self.tables, dict):
            # For dictionary case, process each SQL expression
            processed_tables = {}
            for table_name, sql_expr in self.tables.items():
                if table_name in self._file_based_tables:
                    sql_expr = self._file_based_tables[table_name]
                processed_tables[table_name] = self._process_sql_paths(sql_expr)
            spec['tables'] = processed_tables

        if 'mirrors' not in spec:
            return spec

        mirrors = {}
        for table, mirror in spec['mirrors'].items():
            if isinstance(mirror, pd.DataFrame):
                serializer = Serializer._get_type(config.serializer)()
                mirrors[table] = serializer.serialize(mirror)
            elif isinstance(mirror, tuple):
                source, src_table = mirror
                src_spec = source.to_spec(context=context)
                mirrors[table] = (src_spec, src_table)
            elif isinstance(mirror, Pipeline):
                mirrors[table] = mirror.to_spec(context=context)
        spec['mirrors'] = mirrors
        return spec

    @classmethod
    def from_df(cls, tables: dict[str, pd.DataFrame | pa.Table | pl.DataFrame], **kwargs):
        """
        Creates an ephemeral, in-memory DuckDBSource containing the
        supplied dataframe.

        Arguments
        ---------
        tables: dict[str, pandas.DataFrame | pyarrow.Table | polars.DataFrame]
            A dictionary mapping from table names to DataFrames. Frames
            other than pandas are read through the Arrow stream, without
            a conversion to pandas.
        kwargs: any
            Additional keyword arguments for the source

        Returns
        -------
        source: DuckDBSource
        """
        source = DuckDBSource(uri=':memory:', ephemeral=True, **kwargs)
        table_defs = {}
        for name, df in tables.items():
            if isinstance(df, pd.DataFrame):
                # DuckDB occasionally has issues with the new pandas string dtype
                for col in df.select_dtypes(include=['string']).columns:
                    df[col] = df[col].astype(object)
                source._ingest_table(name, df)
            else:
                source._connection.from_arrow(df).to_view(name)
            table_defs[name] = source.sql_expr.format(table=name)
        source.tables = table_defs
        return source

    @classmethod
    def from_spec(cls, spec: dict[str, Any] | str) -> Source:
        if spec.get('ephemeral') and 'tables' in spec:
            ephemeral_tables, tables = {}, {}
            for table, table_spec in spec['tables'].items():
                if isinstance(table_spec, str):
                    tables[table] = table_spec
                else:
                    ephemeral_tables[table] = table_spec
            spec['tables'] = tables
        else:
            ephemeral_tables = {}

        # Mirrors are ingested when the source is built, so they have to be
        # rebuilt from their specs before it, not after
        mirrors = {}
        for table, mirror in spec.pop("mirrors", {}).items():
            if isinstance(mirror, (tuple, list)):  # a tuple comes back from YAML as a list
                src_spec, src_table = mirror
                mirrors[table] = (cls.from_spec(src_spec), src_table)
            elif 'serializer' in mirror:  # a serialized DataFrame
                mirrors[table] = Serializer.deserialize(mirror)
            else:
                mirrors[table] = Pipeline.from_spec(mirror)
        if mirrors:
            spec['mirrors'] = mirrors

        source = super().from_spec(spec)
        if not ephemeral_tables:
            return source
        new_tables = {}
        for t, data in ephemeral_tables.items():
            df = Serializer.deserialize(data)
            for col in df.select_dtypes(include=['string']).columns:
                df[col] = df[col].astype(object)
            try:
                source._connection.from_df(df).to_view(t)
            except duckdb.ParserException:
                continue
            new_tables[t] = source.sql_expr.format(table=t)
        source.tables = dict(new_tables, **tables)
        return source

    def create_sql_expr_source(
        self, tables: dict[str, str], materialize: bool = True, params: dict[str, list | dict] | None = None, **kwargs
    ):
        """
        Creates a new SQL Source given a set of table names and
        corresponding SQL expressions.

        Arguments
        ---------
        tables: dict[str, str]
            Mapping from table name to SQL expression.
        materialize: bool
            Whether to materialize new tables
        params: dict[str, list | dict] | None
            Optional mapping from table name to parameters:
            - list: Positional parameters for ? placeholders
            - dict: Named parameters for $param_name placeholders
        kwargs: any
            Additional keyword arguments.

        Returns
        -------
        source: DuckDBSource
        """
        if params is None:
            params = {}

        source_params = dict(self.param.values(), **kwargs)

        # Only preserve existing tables if reusing the connection
        # If uri or initializers changed, start fresh with only new tables
        all_tables = tables
        if 'uri' not in kwargs and 'initializers' not in kwargs:
            # Reuse connection - start with ALL existing tables (upsert behavior)
            if isinstance(self.tables, dict):
                all_tables = dict(self.tables)
                # Update with new tables (overwrites if exists, adds if new)
                all_tables.update(tables)
            elif isinstance(self.tables, list):
                # Convert list to dict using sql_expr, then update with new tables
                all_tables = {t: self.sql_expr.format(table=t) for t in self.tables}
                all_tables.update(tables)
        else:
            # New connection - only use the new tables, but include file-based dependencies
            all_tables = dict(tables)
            # Analyze SQL expressions to find table dependencies
            for sql_expr in tables.values():
                if not isinstance(sql_expr, str):
                    continue
                try:
                    parsed = sqlglot.parse_one(sql_expr, dialect='duckdb')
                except Exception:
                    continue  # If parsing fails, continue without dependencies
                # Find all table references in the SQL
                # Add file-based tables that are referenced but not already included
                for table_obj in parsed.find_all(sqlglot.exp.Table):
                    table = table_obj.name
                    if table in self._file_based_tables and table not in all_tables:
                        all_tables[table] = self._file_based_tables[table]
        source_params['tables'] = all_tables

        if params:
            source_params['table_params'] = params
        # Reuse connection unless it has changed
        if 'uri' not in kwargs and 'initializers' not in kwargs:
            source_params['_connection'] = self._connection
            source_params['_views'] = self._views
        source_params.pop('name', None)
        source = type(self)(**source_params)

        if not materialize:
            return source

        for table, sql_expr in tables.copy().items():
            # Skip file paths - they're already handled by __init__
            if self._is_file_path(sql_expr):
                continue

            equivalent_sql_exprs = (
                self.sql_expr.format(table=f'"{table}"'),
                self.sql_expr.format(table=table),
            )
            if table in (self.tables or {}):
                # do not need to re-materialize existing
                continue
            elif sql_expr in equivalent_sql_exprs:
                continue
            table_expr = f'CREATE OR REPLACE TEMP TABLE "{table}" AS ({sql_expr})'
            with self._query_cursor() as cursor:
                self._execute_resolving_tables(cursor, table_expr, params.get(table))

        # Preserve file-based metadata from parent source and merge with
        # any new file-based tables detected during __init__
        source._file_based_tables = {**self._file_based_tables, **source._file_based_tables}
        return source

    def _execute_resolving_tables(self, cursor, sql_expr: str, params: list | dict | None = None):
        """Execute `sql_expr`, inlining the definition of each table the
        connection cannot resolve by name, one per CatalogException, so a
        join across several such tables resolves all of them.
        """
        original = None
        resolved: set[str] = set()
        while True:
            try:
                with self._writing(sql_expr, cursor):
                    return cursor.execute(sql_expr, params) if params else cursor.execute(sql_expr)
            except duckdb.CatalogException as e:
                original = original or e
                name = self.missing_table(e)
                tables = self.tables if isinstance(self.tables, dict) else {}
                if name not in tables or name in resolved:
                    if e is original:
                        raise
                    raise original from e
                resolved.add(name)
                sql_expr = SQLSelectFrom(sql_expr=self.sql_expr, tables={name: tables[name]}).apply(sql_expr)

    def _fetch_df(
        self, cursor, sql_expr: str, params: list | dict | None = None,
        date_as_object: bool = False, backend: str | None = None
    ):
        """Fetch a query result, safely handling native GEOMETRY columns.

        DuckDB cannot convert a native GEOMETRY column to NumPy, so re-select
        any geometry columns as WKB via ST_AsWKB before fetching, then rebuild
        a GeoDataFrame when geopandas is available (WKB bytes otherwise).

        A geometry result ignores `backend` and stays pandas: geometry only
        survives as a GeoDataFrame, and narwhals has no geometry dtype, so any
        other library would hold the column as opaque bytes, drop it from the
        schema, and render a blank map with nothing raising.
        """
        with self._writing(sql_expr, cursor):
            if backend in ('polars', 'pyarrow'):
                # Through a relation on every version: what execute() returns
                # has no pl() or arrow() on duckdb 2. pandas stays on execute()
                # since relations lack fetch_df on duckdb 1.2.
                rel = cursor.sql(sql_expr, params=params)
            else:
                rel = cursor.execute(sql_expr, params) if params else cursor.execute(sql_expr)
        geom_crs = {
            d[0]: (m.group(1) if (m := GEOMETRY_CRS.search(str(d[1]))) else self._missing_crs(sql_expr, d[0]))
            for d in rel.description if str(d[1]).startswith('GEOMETRY')
        }
        geom_cols = list(geom_crs)
        if not geom_cols:
            if backend == 'polars':
                return rel.pl()
            if backend == 'pyarrow':
                return rel.to_arrow_table()
            return rel.fetch_df(date_as_object=date_as_object)

        selected = ', '.join(
            f'ST_AsWKB({_quote_ident(d[0])}::GEOMETRY) AS {_quote_ident(d[0])}'
            if d[0] in geom_cols else _quote_ident(d[0])
            for d in rel.description
        )
        wrapped = f'SELECT {selected} FROM ({sql_expr})'
        rel = cursor.execute(wrapped, params) if params else cursor.execute(wrapped)
        df = rel.fetch_df(date_as_object=date_as_object)
        if gpd := try_import("geopandas"):
            for col in geom_cols:
                df[col] = gpd.GeoSeries.from_wkb(
                    df[col].apply(bytes), crs=geom_crs[col]
                )
            df = gpd.GeoDataFrame(df, geometry=geom_cols[0])
        return df

    def _missing_crs(self, sql_expr: str, column: str) -> str | None:
        """
        The CRS of a result geometry column whose type carries none.

        DuckDB drops the CRS through ST_Transform, so a transformed result
        takes its target. Otherwise it is the source's geometry_crs, or the
        one CRS every geometry column on the connection shares.
        """
        try:
            parsed = sqlglot.parse_one(sql_expr, read='duckdb')
        except sqlglot.errors.SqlglotError:
            parsed = None
        if parsed is not None:
            select = parsed if isinstance(parsed, sqlglot.exp.Select) else parsed.find(sqlglot.exp.Select)
            projected = [p for p in (select.expressions if select else []) if p.alias_or_name == column]
            # The column's own projection, outermost transform first, else the query's only target
            scopes = projected or [parsed]
            targets = [
                f.expressions[2].name for scope in scopes for f in scope.find_all(sqlglot.exp.Anonymous)
                if f.name.upper() == 'ST_TRANSFORM' and len(f.expressions) > 2
                and isinstance(f.expressions[2], sqlglot.exp.Literal)
            ]
            if projected and targets:
                return targets[0]
            if len(set(targets)) == 1:
                return targets[0]
            if targets:
                return None
        if self.geometry_crs:
            return self.geometry_crs
        # Its own cursor: the caller's cursor still holds the result being fetched
        with self._connection.cursor() as meta:
            types = meta.execute(
                "SELECT DISTINCT data_type FROM information_schema.columns WHERE data_type LIKE 'GEOMETRY(%'"
            ).fetchall()
        crs = {m.group(1) for (kind,) in types if (m := GEOMETRY_CRS.search(kind))}
        return crs.pop() if len(crs) == 1 else None

    def execute(self, sql_query: str, params: list | dict | None = None, *args, **kwargs):
        with self._query_cursor() as cursor:
            return self._fetch_df(cursor, sql_query, params)

    def fetch(self, sql_query: str, params: list | dict | None = None, backend: str | None = None):
        """Fetch query results in `dataframe_backend`, or backend if given, built by DuckDB itself.

        Not the inherited fetch, which reads through execute. Two reasons: the
        data path asks for date_as_object so a DATE stays a date rather than
        becoming a timestamp, and DuckDB can materialise polars and arrow
        directly. Building the frame in the asked-for library rather than
        converting a pandas one is most of the point of the parameter: on a
        5M row table fetching arrow rather than pandas is an order of
        magnitude quicker and allocates less than half the memory.
        """
        with self._query_cursor() as cursor:
            return self._fetch_df(
                cursor, sql_query, params, date_as_object=True,
                backend=backend or self.dataframe_backend,
            )

    def get_tables(self):
        if isinstance(self.tables, dict | list):
            return [t for t in list(self.tables) if not self._is_table_excluded(t)]

        with self._connection.cursor() as cursor:
            cursor.execute('SHOW TABLES')
            return [
                t[0] for t in cursor.fetchall()
                if not self._is_table_excluded(t[0])
            ]

    def normalize_table(self, table: str):
        # Listing the tables may scan the database, so only a read_*(...) call asks for them
        if _READ_CALL.search(table) and table not in self.get_tables():
            # Extract table name from read_* function
            table = re.search(r"read_(\w+)\('(.+?)'", table).group(2)
        table = normalize_table_name(table)
        return table

    @cached
    def get(self, table, **query):
        query.pop('__dask', None)
        sql_expr = self.get_sql_expr(table)
        sql_transforms = query.pop('sql_transforms', [])
        conditions = list(query.items())
        if self.filter_in_sql:
            sql_transforms = [SQLFilter(conditions=conditions)] + sql_transforms
        for st in sql_transforms:
            sql_expr = st.apply(sql_expr)

        # Apply stored SQL parameters if available for this table
        df = self.fetch(sql_expr, self.table_params.get(table))
        if not self.filter_in_sql:
            df = Filter.apply_to(df, conditions=conditions)
        return df

    def _get_table_metadata(self, tables: list[str]) -> dict[str, Any]:
        """
        Generate metadata for all tables or a single table (batched=False) in DuckDB.
        Handles formats: database.schema.table_name, schema.table_name, or table_name.

        Args:
            table: Table name(s) to get metadata for

        Returns:
            Dictionary with table metadata including description, columns, row count, etc.
        """
        metadata = {}
        for table_name in tables:
            sql_expr = self.get_sql_expr(table_name)
            schema_expr = SQLLimit(limit=0).apply(sql_expr)
            count_expr = SQLCount().apply(sql_expr)
            schema_result = self.execute(schema_expr)
            count = self.execute(count_expr).iloc[0, 0]
            table_metadata = {
                "description": "",
                "columns": {
                    col: {"data_type": str(dtype), "description": ""}
                    for col, dtype in zip(schema_result.columns, schema_result.dtypes, strict=False)
                },
                "rows": count,
                "updated_at": None,
                "created_at": None,
            }
            metadata[table_name] = table_metadata
        return metadata

    def close(self):
        """
        Close the DuckDB connection, releasing associated resources.

        This method should be called when the source is no longer needed to prevent
        connection leaks and properly clean up server-side resources.
        """
        if self._connection is not None and self._owns_connection:
            # Every mirror on the connection ends with it, whichever source still reads it
            lock, exposed = self._views
            with lock:
                ended = [
                    exposed.pop(key) for key, value in list(exposed.items())
                    if isinstance(value, _MirrorRegistration)
                ]
            for registration in ended:
                registration._unwatch()
            self._mirrors = []
            self._connection.close()
        self.stop_mirroring()
        self._connection = None
