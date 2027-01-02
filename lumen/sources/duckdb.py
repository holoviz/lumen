from __future__ import annotations

import asyncio
import functools
import math
import os
import re
import shutil
import string
import sys
import threading
import time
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


def _object_strings(df: pd.DataFrame) -> pd.DataFrame:
    """
    df with its pandas string columns cast to object, which DuckDB reads more
    reliably. A copy: the frame belongs to the caller, e.g. a Pipeline other
    sessions render or a source's cache, and must not change under them.
    """
    strings = df.select_dtypes(include=['string']).columns
    return df.astype({col: object for col in strings}) if len(strings) else df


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
_writes_lock = threading.Lock()

# The cursors running a statement on each connection, which closing it
# interrupts: DuckDB 2.0 refuses to close a connection while one runs
_running: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_running_lock = threading.Lock()
_CONNECTION_BUSY = getattr(duckdb, 'ResourceInUseException', ())


@contextmanager
def _running_on(connection, cursor):
    with _running_lock:
        _running.setdefault(connection, set()).add(cursor)
    try:
        yield
    finally:
        with _running_lock:
            _running[connection].discard(cursor)


def _close(connection, timeout: float = 2) -> None:
    """
    Close ``connection``, interrupting the statements still running on it
    and on the cursors Lumen opened from it. One that does not stop within
    ``timeout`` seconds, or that runs on a cursor Lumen did not open, leaves
    the connection open for the garbage collector rather than raising.
    """
    def interrupt(*extra):
        with _running_lock:
            cursors = list(_running.get(connection, ()))
        for cursor in (*extra, *cursors):
            try:
                cursor.interrupt()
            except duckdb.Error:
                pass

    # DuckDB 1.x closes a connection while its cursors still run a statement
    # and leaves those running, so they are interrupted before the first attempt
    interrupt()
    deadline = time.monotonic() + timeout
    while True:
        try:
            connection.close()
            return
        except _CONNECTION_BUSY:
            if time.monotonic() >= deadline:
                break
            # The connection itself runs the statements of relations read from it
            interrupt(connection)
            time.sleep(0.01)
    log.warning("A DuckDB connection was left open: a statement on it did not stop within %s seconds.", timeout)


@functools.lru_cache(maxsize=4096)
def _definition_body(name: str, definition: str, sql_expr: str, dialect: str) -> tuple[str, bool | None]:
    """
    The query reading table `name` through `definition`, exactly as get runs
    it, and whether that query reads `name` itself, i.e. the relation of the
    same name it would replace, or None when sqlglot cannot parse it and so
    cannot tell. A name qualified by a schema or catalog is not the table
    itself, and one a CTE defines is the CTE.
    """
    body = SQLSelectFrom(sql_expr=sql_expr, read=dialect).apply(definition)
    try:
        parsed = sqlglot.parse_one(body, read='duckdb')
    except sqlglot.errors.SqlglotError:
        return body, None
    ctes = {_fold_ident(cte.alias_or_name) for cte in parsed.find_all(sqlglot.exp.CTE)}
    reads = {
        _fold_ident(table.name) for table in parsed.find_all(sqlglot.exp.Table)
        if table.name and not table.db and not table.catalog
    }
    return body, _fold_ident(name) in reads - ctes


@functools.lru_cache(maxsize=256)
def _name_pattern(names: tuple[str, ...]) -> re.Pattern:
    """
    Every mention of one of `names` in SQL text, quoted or not, in any case.
    It may match more than SQL resolves (a column or a string of the same
    name), which only binds a definition a query does not read.
    """
    spellings = {spelling for name in names for spelling in (name, name.replace('"', '""'))}
    alternatives = '|'.join(re.escape(spelling) for spelling in sorted(spellings, key=len, reverse=True))
    return re.compile(rf'(?<![\w$])(?:{alternatives})(?![\w$])', re.IGNORECASE)


def _read_statement_kind(connection, sql: str) -> tuple[bool, bool]:
    """
    Return ``(only_reads, single_select)`` by DuckDB's own parser on
    ``connection``: ``only_reads`` is True when every statement is a SELECT
    (including DESCRIBE, SHOW and SUMMARIZE), and ``single_select`` is True
    when there is exactly one such statement (safe to hand to ``cursor.sql``).
    """
    try:
        statements = connection.extract_statements(sql)
    except Exception:
        return False, False
    if not statements:
        return False, False
    only_reads = all(statement.type == duckdb.StatementType.SELECT for statement in statements)
    return only_reads, only_reads and len(statements) == 1


def _only_reads(connection, sql: str) -> bool:
    """
    Whether every statement in sql is a SELECT, which includes DESCRIBE, SHOW
    and SUMMARIZE, by DuckDB's own parser on connection, so a parser extension
    it loaded is honoured and nothing is logged. Any other statement, or one
    that does not parse, may write.
    """
    return _read_statement_kind(connection, sql)[0]


# DuckDB scalar types whose Arrow-to-pandas conversion matches rel.fetch_df()
# exactly (including nullable Int/UInt/boolean dtypes, Arrow strings and DATE).
_ARROW_PANDAS_SAFE_TYPES = frozenset({
    'TINYINT', 'SMALLINT', 'INTEGER', 'BIGINT',
    'UTINYINT', 'USMALLINT', 'UINTEGER', 'UBIGINT',
    'FLOAT', 'DOUBLE', 'BOOLEAN', 'VARCHAR', 'DATE',
    'TIMESTAMP', 'TIMESTAMP_S', 'TIMESTAMP_MS', 'TIMESTAMP_NS',
})

_PARQUET_INT_TYPES = frozenset({
    'TINYINT', 'SMALLINT', 'INTEGER', 'BIGINT',
    'UTINYINT', 'USMALLINT', 'UINTEGER', 'UBIGINT',
})
_PARQUET_FLOAT_TYPES = frozenset({'FLOAT', 'DOUBLE'})
_PARQUET_TEMPORAL_TYPES = frozenset({
    'DATE', 'TIMESTAMP', 'TIMESTAMP_S', 'TIMESTAMP_MS', 'TIMESTAMP_NS',
})
_PLAIN_SELECT_STAR_RE = re.compile(r'^\s*SELECT\s+\*\s+FROM\s+"?([^"\s;]+)"?\s*;?\s*$', re.IGNORECASE)


def _arrow_nullable_map(pa) -> dict:
    return {
        pa.int8(): pd.Int8Dtype(),
        pa.int16(): pd.Int16Dtype(),
        pa.int32(): pd.Int32Dtype(),
        pa.int64(): pd.Int64Dtype(),
        pa.uint8(): pd.UInt8Dtype(),
        pa.uint16(): pd.UInt16Dtype(),
        pa.uint32(): pd.UInt32Dtype(),
        pa.uint64(): pd.UInt64Dtype(),
        pa.bool_(): pd.BooleanDtype(),
    }


def _is_arrow_string(pa, dtype) -> bool:
    return (
        pa.types.is_string(dtype) or pa.types.is_large_string(dtype)
        or getattr(pa.types, 'is_string_view', lambda _: False)(dtype)
    )


def _arrow_to_pandas(tbl, date_as_object: bool, pa) -> pd.DataFrame:
    """
    Convert an Arrow table of scalar columns from DuckDB into a pandas
    DataFrame matching ``rel.fetch_df(date_as_object=date_as_object)`` dtypes,
    writability and values, without DuckDB's Python-object VARCHAR / .dt.date
    round trips.
    """
    if tbl.num_rows == 0:
        cols = {}
        for field, chunked in zip(tbl.schema, tbl.columns, strict=True):
            if _is_arrow_string(pa, field.type):
                cols[field.name] = pd.Series([], dtype=object)
            elif not date_as_object and pa.types.is_date(field.type):
                cols[field.name] = pd.Series([], dtype='datetime64[us]')
            else:
                cols[field.name] = chunked.to_pandas(date_as_object=date_as_object)
        return pd.DataFrame(cols, copy=False)

    nullable_map = _arrow_nullable_map(pa)
    special: list[tuple[int, str, Any, Any, str]] = []
    for idx, (field, chunked) in enumerate(zip(tbl.schema, tbl.columns, strict=True)):
        if _is_arrow_string(pa, field.type) and chunked.null_count == tbl.num_rows:
            # DuckDB's fetch_df() gives an all-NULL VARCHAR column as object None
            special.append((idx, field.name, field, chunked, 'null_str'))
        elif chunked.null_count > 0 and field.type in nullable_map:
            special.append((idx, field.name, field, chunked, 'nullable'))
        elif pa.types.is_date(field.type):
            if not date_as_object:
                special.append((idx, field.name, field, chunked, 'date_us'))
            elif chunked.null_count > 0:
                special.append((idx, field.name, field, chunked, 'date_nat'))

    if not special:
        df = tbl.to_pandas(date_as_object=date_as_object)
    else:
        special_names = [name for _, name, _, _, _ in special]
        if len(special) == tbl.num_columns:
            df = pd.DataFrame(index=pd.RangeIndex(tbl.num_rows))
        else:
            df = tbl.drop_columns(special_names).to_pandas(date_as_object=date_as_object)
        pc = try_import('pyarrow.compute') if any(kind == 'date_us' for *_, kind in special) else None
        for idx, name, _field, chunked, kind in special:
            if kind == 'null_str':
                col = pd.Series([None] * tbl.num_rows, dtype=object)
            elif kind == 'nullable':
                col = chunked.to_pandas(types_mapper=nullable_map.get)
            elif kind == 'date_us':
                if pc is not None:
                    col = pc.cast(chunked, pa.timestamp('us')).to_pandas()
                else:
                    col = chunked.to_pandas(date_as_object=False).astype('datetime64[us]')
            elif chunked.null_count == tbl.num_rows:
                # DuckDB's fetch_df() gives an all-NULL DATE column as datetime64[s]
                col = pd.Series(pd.NaT, index=pd.RangeIndex(tbl.num_rows), dtype='datetime64[s]')
            else:
                col = chunked.to_pandas(date_as_object=True)
                arr = col.to_numpy(copy=True)
                arr[pd.isna(arr)] = pd.NaT
                col = pd.Series(arr, dtype=object)
            df.insert(idx, name, col)
    # Arrow zero-copies numeric and datetime columns into read-only buffers;
    # copy them so they are writable like DuckDB's fetch_df() results.
    for blk in df._mgr.blocks:
        values = blk.values
        arr = getattr(values, '_ndarray', values)
        if hasattr(arr, 'flags') and not arr.flags.writeable:
            blk.values = values.copy()
    return df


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
        df = _object_strings(as_pandas(event.new))
        readers[0]._ingest_table(self.table, df)
        for reader in readers:
            reader._refresh_mirror(self._key[1], df)


def _quote_ident(ident: str) -> str:
    """Quote a SQL identifier, escaping embedded double quotes."""
    return '"{}"'.format(ident.replace('"', '""'))


def _table_body(sql_expr: str) -> str | None:
    """The query a SQL table expression stands for: a complete query or a table function call."""
    stripped = sql_expr.strip()
    # SELECT as a word: a table named selected_data is not a query
    if re.match(r'SELECT(?![\w$])', stripped, re.IGNORECASE):
        return sql_expr
    if TABLE_FUNCTION.match(stripped):
        return f"SELECT * FROM {stripped}"
    return None


# Types an Arrow snapshot returns unchanged on every supported DuckDB.
# Aliases (JSON, GEOMETRY before DuckDB 2) report a base id but name
# themselves differently, so only types named by their id qualify.
_SNAPSHOT_TYPES = frozenset({
    'boolean', 'tinyint', 'smallint', 'integer', 'bigint', 'utinyint',
    'usmallint', 'uinteger', 'ubigint', 'float', 'double', 'decimal',
    'varchar', 'blob', 'date', 'time', 'timestamp', 'timestamp with time zone',
    'timestamp_s', 'timestamp_ms', 'timestamp_ns', 'interval',
})
_NESTED_SNAPSHOT_TYPES = frozenset({'list', 'array', 'struct', 'map'})


def _snapshot_safe(dtype) -> bool:
    """Whether a column of DuckDB type ``dtype`` keeps its type through an Arrow snapshot."""
    if dtype.id in _NESTED_SNAPSHOT_TYPES:
        # An ARRAY also lists its size, which is not a type
        children = [child for _, child in dtype.children if hasattr(child, 'id')]
        return bool(children) and all(_snapshot_safe(child) for child in children)
    return dtype.id in _SNAPSHOT_TYPES and (dtype.id == 'decimal' or str(dtype).lower() == dtype.id)


def _mentions(sql: str, name: str) -> bool:
    """Whether case-folded ``sql`` contains the folded identifier ``name`` as a whole word."""
    return re.search(rf'(?<![\w$]){re.escape(name)}(?![\w$])', sql) is not None


class _Watch:
    """The deadline of one statement and the cursor running it."""

    __slots__ = ('cursor', 'deadline', 'fired', 'started')

    def __init__(self, deadline: float | None):
        self.deadline, self.cursor, self.fired, self.started = deadline, None, False, False


class _Watchdog:
    """
    One daemon thread interrupting the DuckDB cursors whose deadline has
    passed. DuckDB drops an interrupt that arrives before the statement
    starts, so a cursor is interrupted again every ``REPEAT`` seconds until
    its statement returns.
    """

    REPEAT = 0.05

    def __init__(self):
        self._cond = threading.Condition()
        self._watches: set[_Watch] = set()
        self._thread: threading.Thread | None = None

    @contextmanager
    def track(self, cursor, watch: _Watch):
        """
        Interrupt ``cursor`` once ``watch`` expires while the block runs, and
        raise QueryTimeoutError from the error the interrupted statement raises.
        """
        if watch.deadline is None:
            yield
            return
        with self._cond:
            watch.cursor = cursor
            self._watches.add(watch)
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name='lumen-duckdb-interrupt', daemon=True)
                self._thread.start()
            self._cond.notify()
        try:
            if time.monotonic() >= watch.deadline:
                watch.fired = True
                raise QueryTimeoutError("The query did not start before its deadline.")
            yield
        except duckdb.Error as e:
            if watch.fired:
                raise QueryTimeoutError("The query was interrupted at its deadline.") from e
            raise
        finally:
            with self._cond:
                self._watches.discard(watch)
                watch.cursor = None

    def start(self, watch: _Watch) -> None:
        """
        Mark ``watch``'s statement as started, or raise QueryTimeoutError
        when its deadline has passed, so it opens no cursor.
        """
        with self._cond:
            if watch.deadline is not None and time.monotonic() >= watch.deadline:
                watch.fired = True
                raise QueryTimeoutError("The query did not start before its deadline.")
            watch.started = True

    def expire(self, watch: _Watch) -> None:
        """Interrupt ``watch``'s statement now, or stop it from starting."""
        with self._cond:
            watch.deadline = time.monotonic()
            self._cond.notify()

    def _run(self) -> None:
        with self._cond:
            while True:
                now = time.monotonic()
                for watch in self._watches:
                    if watch.deadline <= now:
                        watch.fired = True
                        watch.deadline = now + self.REPEAT
                        try:
                            watch.cursor.interrupt()
                        except Exception:
                            pass
                due = min((watch.deadline for watch in self._watches), default=float('inf'))
                self._cond.wait(None if due == float('inf') else max(due - time.monotonic(), 0))


_WATCHDOG = _Watchdog()


@contextmanager
def interrupt_at(cursor, deadline: float | None):
    """
    Interrupt the statement ``cursor`` runs in the block once
    ``time.monotonic()`` passes ``deadline``, raising QueryTimeoutError,
    also when the deadline has passed before the block starts. A cursor per
    statement, so the interrupt stops only this one.
    """
    with _WATCHDOG.track(cursor, _Watch(deadline)):
        yield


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

    config = param.Dict(default={}, doc="""
        DuckDB configuration options to open the connection with, e.g. a
        MotherDuck token as ``motherduck_token``.""")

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

    dialect = 'duckdb'

    cancels_queries: ClassVar[bool] = True

    _extension_name = r"[A-Za-z_][A-Za-z0-9_]*"

    # ASCII only: with IGNORECASE alone, [A-Za-z] also matches the Kelvin sign and the long s
    _extension_statement_pattern = re.compile(
        rf'\s*(INSTALL|LOAD)\s+(")?({_extension_name})(?(2)")(?:\s+FROM\s+community)?\s*;?\s*',
        re.IGNORECASE | re.ASCII,
    )

    def __init__(self, **params):
        connection = params.pop('_connection', None)
        views = params.pop('_views', None)
        snapshots = params.pop('_snapshots', None)
        logical = params.pop('_logical', None)
        params["read_only"] = params.get('read_only', params.get("uri") not in (None, ':memory:'))
        super().__init__(**params)
        # A connection handed in belongs to the caller, so close() leaves it open
        self._owns_connection = not connection
        # The registrations of the mirrors this source reads, shared with the other sources on its connection
        self._mirrors: list[_MirrorRegistration] = []
        # The keys of the results cached for each mirrored table, by its folded name
        self._table_cache_keys: dict[str, set[str]] = {}
        # The body of each view created on the connection and, under ('mirror', table), each
        # mirror exposed on it, and the lock creating them, shared by the sources reusing it,
        # so their tables are not created again, concurrently or at all.
        self._views: tuple[threading.Lock, dict[Any, Any]] = views if connection and views else (threading.Lock(), {})
        # A source derived from another on its connection, which registers nothing
        # there: its SQL tables are inlined into the queries reading them
        derived = bool(connection and views)
        # The results materialized for this source, by folded table name, as
        # (name, Arrow table); the cursors reading them see them, nothing else does
        self._snapshots: dict[str, tuple[str, Any]] = dict(snapshots or {})
        # The cursor relation() registers snapshots on, opened on first use
        self._reader = None
        self._reader_lock = threading.Lock()
        # The tables added by create_sql_expr_source, here or on the sources this
        # one derives from, which only exist in the queries reading them
        self._logical: frozenset[str] = frozenset(
            self.normalize_table(name) for name in logical or ()
        ) if derived else frozenset()
        # The body of each view this source exposed on the connection, by folded name
        self._published: dict[str, str] = {}
        # True only while __init__ populates a brand-new private :memory: connection
        # with no initializers, where no pre-existing views can exist yet.
        self._initializing_fresh_memory = False
        if connection:
            self._connection = connection
        else:
            self._connection = duckdb.connect(self.uri, read_only=self.read_only, config=dict(self.config))
            for init in self.initializers:
                self._run_initializer(init)
            if self.uri == ':memory:' and not self.initializers:
                self._initializing_fresh_memory = True

        # Process tables to handle automatic file detection
        self._file_based_tables = {}
        try:
            if isinstance(self.tables, dict):
                processed_tables = {}
                sql_based_tables = {}
                # First pass: separate file paths from SQL expressions
                for table_name, table_expr in self.tables.items():
                    if isinstance(table_expr, str) and self._is_file_path(table_expr):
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

                # Third pass: process SQL-based tables (which may reference file-based tables)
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

                    # Expose complete queries and table functions such as read_csv(...)
                    # of a root source as views so SQL can reference the table by name.
                    if not derived and (body := _table_body(sql_expr)) is not None:
                        self._create_view(table_alias, body)
                    processed_tables[table_alias] = sql_expr

                self.tables = processed_tables
        finally:
            self._initializing_fresh_memory = False

        if (
            self._owns_connection and self.uri and not self.uri.startswith(':memory:')
            and not self.ephemeral and not self.mirrors
        ):
            # Two files can produce the same SELECT once exposed as views.
            uri = self.uri if '://' in self.uri or self.uri.startswith('md:') else os.path.abspath(self.uri)
            self._cache_scope = (uri, self._file_based_tables)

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
            try:
                df = _object_strings(as_pandas(df))
                self._ingest_table(table, df)
            except (duckdb.CatalogException, duckdb.ParserException):
                continue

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

    def _write_count(self) -> int | None:
        if (counts := self._write_counts()) is None:
            return None
        writes, key = counts
        with _writes_lock:
            return writes.get(key, 0)

    def _record_write(self) -> None:
        if (counts := self._write_counts()) is not None:
            writes, key = counts
            with _writes_lock:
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

    def _create_view(self, name: str, body: str) -> str | None:
        """Create a view `name` defined by `body`, returning its quoted name or None on failure."""
        if isinstance(self.uri, str) and self.uri.lower().startswith(("md:", "motherduck:")):
            # A MotherDuck database is the customer's own: a helper view would persist in it, or replace one of theirs.
            # Temporary views are per connection, so the table is inlined into the queries that read it instead.
            return None
        quoted = name if name.startswith('"') and name.endswith('"') else f'"{name}"'
        lock, created = self._views
        unquoted = quoted[1:-1].replace('""', '"')
        # DuckDB matches identifiers case-insensitively, quoted or not
        key = _fold_ident(unquoted)
        try:
            with lock:
                if (previous := created.get(key)) == body:
                    self._published[key] = body
                    return quoted
                with self._connection.cursor() as cursor:
                    # Counted as a write unless the view is provably new: another source,
                    # connection or library may have made the one this replaces
                    if previous is None and self._initializing_fresh_memory:
                        new = True
                    else:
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
                created[key] = self._published[key] = body
                # Any later write on the database may have replaced the view
                created[('view_writes', key)] = self._write_count()
        except Exception as e:
            # Queries naming the table then fail with a catalog error that
            # hides this cause, so surface it here.
            log.warning(f"DuckDBSource could not create a view for table {name!r}: {e}")
            return None
        return quoted

    def _logical_tables(self) -> dict[str, str]:
        """
        The query defining each SQL table create_sql_expr_source added to
        this source, which every query reading it inlines.
        """
        if not self._logical or not isinstance(self.tables, dict):
            return {}
        logical = {}
        for name in self._logical:
            sql_expr = self.tables.get(name)
            # A table taking parameters only reads through get(), which binds them
            if name in self.table_params or not isinstance(sql_expr, str) or (body := _table_body(sql_expr)) is None:
                continue
            if _fold_ident(name) in self._snapshots or sql_expr in (
                self.sql_expr.format(table=name), self.sql_expr.format(table=f'"{name}"')
            ):
                continue
            logical[name] = body
        return logical

    def _resolve(self, sql: str) -> tuple[str, list[tuple[str, Any]]]:
        """
        ``sql`` with the logical tables it reads inlined as CTEs, and the
        snapshots the statement reads, to register on its cursor.
        """
        folded = _fold_ident(sql)
        # Parsing and inlining costs more than the check, so only SQL naming a logical table pays it
        if (logical := self._logical_tables()) and any(_mentions(folded, _fold_ident(name)) for name in logical):
            from ..data.sql import inline_tables
            try:
                sql = inline_tables(sql, logical, self.dialect)
            except (sqlglot.errors.SqlglotError, ValueError):
                # DuckDB reports what it cannot parse or resolve better than sqlglot
                pass
            folded = _fold_ident(sql)
        snapshots = [snapshot for key, snapshot in self._snapshots.items() if _mentions(folded, key)]
        return sql, snapshots

    def relation(self, sql: str) -> duckdb.DuckDBPyRelation:
        """
        A lazy DuckDB relation for ``sql`` read as this source reads it,
        with its logical tables inlined, its snapshots visible and its tables
        read through their current definitions, which stays readable after
        this call returns, for consumers such as GraphicWalker that take a
        relation rather than a DataFrame.
        """
        sql, snapshots = self._resolve(sql)
        # A relation reads through the cursor it came from, so the definitions
        # and snapshots are bound on one this source keeps open rather than one per statement
        with self._reader_lock:
            if self._reader is None:
                self._reader = self._connection.cursor()
            bound = self._bind_definitions(self._reader, sql, reused=True)
            if not snapshots and not bound:
                return self._connection.query(sql)
            for name, table in snapshots:
                self._reader.register(name, table)
            return self._reader.query(sql)

    @contextmanager
    def _statement(self, sql: str):
        """A cursor of its own for ``sql``, as it runs on the connection, with the snapshots it reads."""
        sql, snapshots = self._resolve(sql)
        with self._connection.cursor() as cursor, _running_on(self._connection, cursor):
            self._bind_definitions(cursor, sql)
            for name, table in snapshots:
                cursor.register(name, table)
            yield cursor, sql

    def get_sql_expr(self, table: str | dict):
        if isinstance(table, str) and (snapshot := self._snapshots.get(_fold_ident(self.normalize_table(table)))):
            return self.sql_expr.format(table=_quote_ident(snapshot[0]))
        return super().get_sql_expr(table)

    def _bind_definitions(self, cursor, sql: str, reused: bool = False) -> set[str]:
        """
        Bind the current definition of every table `sql` reads, directly or
        through another definition, as a TEMP view on `cursor`, and return
        the folded names of those it bound.

        A view on the connection is shared by every source on it and holds
        whichever definition was exposed last, by this source or one derived
        from it, and none for a definition that is not a plain SELECT. A
        cursor is a connection of its own, so a TEMP view on it shadows the
        shared relation of the same name for this query only and vanishes
        with the cursor. A definition whose shared view already has exactly
        its body is not bound again.

        A definition sqlglot cannot parse is not bound, since it may read its
        own name and DuckDB does not always refuse such a view; the query
        reads it as it would on its own. A definition that cannot be bound,
        because DuckDB refuses it as a view
        or because it reads its own name while the view of that name holds a
        definition this source exposed, makes a query reading it raise rather
        than read the relation it was meant to replace.

        A `reused` cursor may still hold a view an earlier query bound, so
        every definition read is bound again even where the shared view
        matches it, and the view of one left unbound is dropped.
        """
        # The tables as assigned, also where a subclass's descriptor hides them
        tables = param.Parameter.__get__(type(self).param['tables'], self, type(self))
        if not isinstance(tables, dict):
            return set()
        # A snapshot or an inlined logical table is read through the cursor's registration or the
        # query's inlined CTE, which a view of the same name must not shadow
        unbound = self._snapshots.keys() | {_fold_ident(name) for name in self._logical_tables()}
        definitions = {
            _fold_ident(name): (name, definition) for name, definition in tables.items()
            if isinstance(definition, str) and definition.strip() and _fold_ident(name) not in unbound
        }
        if not definitions:
            return set()
        pattern = _name_pattern(tuple(name for name, _ in definitions.values()))

        def reads(text: str) -> set[str]:
            return {key for match in pattern.findall(text) if (key := _fold_ident(match.replace('""', '"'))) in definitions}

        file_based = {_fold_ident(name) for name in self._file_based_tables}
        lock, created = self._views
        bodies, blocked = {}, {}
        seen, pending = set(), reads(sql)
        while pending:
            key = pending.pop()
            seen.add(key)
            name, definition = definitions[key]
            body, self_reference = _definition_body(name, definition, self.sql_expr, self.dialect)
            pending |= reads(body) - seen - {key}
            with lock:
                shared = created.get(key)
            if self_reference is None:
                continue
            elif self_reference:
                if key not in file_based and shared is not None and shared == self._published.get(key):
                    blocked[key] = "it reads a table of its own name, and the view of that name holds a definition of this source"
            elif reused or shared is None or shared != _table_body(definition):
                bodies[key] = body
        bound = set()
        while bodies:
            failed = {}
            for key, body in bodies.items():
                try:
                    cursor.execute(f"CREATE OR REPLACE TEMP VIEW {_quote_ident(definitions[key][0])} AS {body}")
                except duckdb.Error as e:
                    failed[key] = e
                else:
                    bound.add(key)
            if len(failed) == len(bodies):
                break
            bodies = {key: bodies[key] for key in failed}
        else:
            failed = {}
        if reused:
            for key in seen - bound:
                cursor.execute(f"DROP VIEW IF EXISTS temp.main.{_quote_ident(definitions[key][0])}")
        if failed:
            existing = {
                _fold_ident(name) for (name,) in cursor.execute(
                    "SELECT table_name FROM duckdb_tables() WHERE NOT temporary "
                    "UNION ALL SELECT view_name FROM duckdb_views() WHERE NOT temporary AND NOT internal"
                ).fetchall()
            }
            # Without a relation of the same name, the query fails to find the table as it would on its own
            blocked.update({key: f"DuckDB refused it: {e}" for key, e in failed.items() if key in existing})
        if blocked:
            key, reason = next(iter(blocked.items()))
            raise duckdb.BinderException(
                f"Table {definitions[key][0]!r} cannot be read through its current definition: {reason}"
            )
        return bound

    def missing_table(self, error: Exception) -> str | None:
        if not isinstance(error, duckdb.CatalogException) or not (match := MISSING_TABLE.search(str(error))):
            return None
        name = match.group(1)
        # DuckDB resolves identifiers case-insensitively.
        return next((table for table in self.get_tables() if _fold_ident(table) == _fold_ident(name)), name)

    def _run_until(self, sql_query: str, watch: _Watch, fetch: bool = False):
        _WATCHDOG.start(watch)
        with self._statement(sql_query) as (cursor, sql), _WATCHDOG.track(cursor, watch):
            if fetch:
                return self._fetch_df(cursor, sql, date_as_object=True, backend=self.dataframe_backend)
            return self._fetch_df(cursor, sql)

    def execute_with_deadline(self, sql_query: str, timeout: float | None, fetch: bool = False):
        """
        Run the query in this thread on a cursor of its own, interrupted
        after ``timeout`` seconds, unless a subclass or the instance
        customises ``execute_with_timeout``, which then runs instead.
        """
        customised = type(self).execute_with_timeout is not DuckDBSource.execute_with_timeout
        if customised or 'execute_with_timeout' in vars(self):
            return super().execute_with_deadline(sql_query, timeout, fetch)
        deadline = None if timeout is None else time.monotonic() + timeout
        try:
            return self._run_until(sql_query, _Watch(deadline), fetch)
        except QueryTimeoutError as e:
            raise QueryTimeoutError(f"The query did not finish within {timeout} seconds.") from e

    @staticmethod
    async def _stop(work: asyncio.Future, watch: _Watch) -> None:
        """
        Interrupt the statement ``work`` runs, or keep it from starting, and
        wait up to a second for a started one to return and close its cursor,
        also while it is still opening the cursor. Work that starts after the
        expiry opens none.
        """
        _WATCHDOG.expire(watch)
        if watch.started:
            await asyncio.wait([work], timeout=1)

    async def execute_with_timeout(self, sql_query: str, timeout: float | None, fetch: bool = False):
        watch = _Watch(None if timeout is None else time.monotonic() + timeout)
        if timeout is None:
            # Cancelling still interrupts the statement
            watch.deadline = float('inf')
        work = asyncio.ensure_future(asyncio.to_thread(self._run_until, sql_query, watch, fetch))
        # The interrupted statement's error is expected, so asyncio should not report it as never retrieved
        work.add_done_callback(lambda done: done.cancelled() or done.exception())
        try:
            # The deadline counts from now, so time spent waiting for a worker thread counts too
            done, _ = await asyncio.wait([work], timeout=timeout)
        except asyncio.CancelledError:
            await self._stop(work, watch)
            raise
        if not done:
            await self._stop(work, watch)
            raise QueryTimeoutError(f"The query did not finish within {timeout} seconds.")
        try:
            return work.result()
        except QueryTimeoutError as e:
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
            if re.search(r'\bLOAD\s+"?spatial\b', init, re.IGNORECASE):
                self._set_axis_order()
        except duckdb.IOException as e:
            message = str(e)
            if "delete file" in message and "duckdb_extension" in message:
                return
            match = self._extension_statement_pattern.fullmatch(init)
            if (
                sys.platform == 'win32'
                and match is not None
                and match.group(1).upper() == 'INSTALL'
                and 'Could not move file: Access is denied.' in message
            ):
                # DuckDB extension installs can hit transient file locking on Windows.
                # If the extension is already present, LOAD succeeds and we can continue.
                extension = match.group(3)
                with self._connection.cursor() as cursor:
                    cursor.execute(f"LOAD {extension};")
                if extension.lower() == 'spatial':
                    self._set_axis_order()
                return
            raise

    def load_extension(self, name: str) -> None:
        """
        Install and load a DuckDB extension.

        A core extension is installed from DuckDB's default repository, and
        any other from its community repository, e.g. ``h3``. The statements
        are added to ``initializers``, so a source rebuilt from its spec or
        derived from this one loads the extension again. Loading one the
        source has is a no-op.

        Extensions load only before ``lock_down``: a locked-down connection
        refuses them, and loading one never lifts the lock.

        Parameters
        ----------
        name: str
            The extension's name, e.g. ``"spatial"`` or ``"h3"``.
        """
        name = self._validate_extension_name(name).lower()
        if self._locked_down():
            raise RuntimeError(
                f"Cannot load the DuckDB extension {name!r}: this source's connection is locked down. "
                "Load extensions before lock_down(), e.g. with lumen.read(..., extensions=[...])."
            )
        present = {
            (match.group(1).upper(), match.group(3).lower())
            for init in self.initializers
            if isinstance(init, str) and (match := self._extension_statement_pattern.fullmatch(init))
        }
        repository = "" if self._is_core_extension(name) else " FROM community"
        for verb, statement in (("INSTALL", f'INSTALL "{name}"{repository};'), ("LOAD", f'LOAD "{name}";')):
            if (verb, name) not in present:
                self._run_initializer(statement)
                self.initializers = [*self.initializers, statement]

    @classmethod
    def _validate_extension_name(cls, name: str) -> str:
        """Return the name if it is a DuckDB extension name, which is quoted in SQL as is, else raise ValueError."""
        if not isinstance(name, str) or not re.fullmatch(cls._extension_name, name, re.ASCII):
            raise ValueError(f"{name!r} is not a DuckDB extension name.")
        return name

    def _locked_down(self) -> bool:
        """Whether the connection's configuration is locked or its external access is off, as ``lock_down`` leaves it."""
        with self._connection.cursor() as cursor:
            locked, external = cursor.execute(
                "SELECT current_setting('lock_configuration'), current_setting('enable_external_access')"
            ).fetchone()
        return bool(locked) or not external

    def _is_core_extension(self, name: str) -> bool:
        """Whether DuckDB ships the extension, under its name or an alias, rather than its community repository."""
        with self._connection.cursor() as cursor:
            extensions = cursor.execute(
                "SELECT extension_name, aliases, installed_from FROM duckdb_extensions()"
            ).fetchall()
        name = name.lower()
        # A community extension is listed only once installed, and then from 'community'
        return any(
            installed_from in ("", "core") and name in (extension.lower(), *(alias.lower() for alias in aliases))
            for extension, aliases, installed_from in extensions
        )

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
        if not self._excluded_from_spec('tables'):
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
                source._ingest_table(name, _object_strings(df))
            else:
                source._connection.from_arrow(df).to_view(name)
            table_defs[name] = source.sql_expr.format(table=name)
        source.tables = table_defs
        return source

    @classmethod
    def from_spec(cls, spec: dict[str, Any] | str) -> Source:
        if isinstance(spec, str):
            return super().from_spec(spec)
        # Mirrors are loaded below before the base loader runs, so the
        # spec is checked against the resolved type first.
        spec = dict(spec)
        source_type = Source._get_type(spec['type']) if 'type' in spec else cls
        source_type._refuse_unserializable_({k: v for k, v in spec.items() if k != 'type'})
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
            Whether to materialize new tables: each is computed once and
            read from that snapshot, which the new source owns, rather than
            from its query. A table with a column whose type an Arrow
            snapshot would change (GEOMETRY, JSON, ENUM, UUID, HUGEINT,
            BIT, UNION, TIME WITH TIME ZONE and other extension types) is
            not materialized and is read from its query instead. Either way
            nothing is added to the connection, so sources derived from one
            source never see each other's tables.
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
            # A table the new source redefines no longer reads the snapshot
            redefined = {_fold_ident(table) for table in tables}
            source_params['_snapshots'] = {
                key: snapshot for key, snapshot in self._snapshots.items() if key not in redefined
            }
            source_params['_logical'] = self._logical | set(tables)
        source_params.pop('name', None)
        source = type(self)(**source_params)

        if materialize:
            logical = source._logical_tables()
            for table in tables:
                name = source.normalize_table(table)
                if table in (self.tables or {}) or name not in logical:
                    # Existing tables, file paths and plain table names are read as they are
                    continue
                with source._statement(f'SELECT * FROM {_quote_ident(name)}') as (cursor, sql):
                    relation = cursor.sql(sql)
                    if not all(_snapshot_safe(dtype) for dtype in relation.types):
                        # Arrow would change a column's type, so the table stays logical
                        continue
                    snapshot = relation.to_arrow_table()
                source._snapshots[_fold_ident(name)] = (name, snapshot)

        # Preserve file-based metadata from parent source and merge with
        # any new file-based tables detected during __init__
        source._file_based_tables = {**self._file_based_tables, **source._file_based_tables}
        return source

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
        only_reads, single_select = _read_statement_kind(cursor, sql_expr)
        pa = try_import('pyarrow') if backend not in ('polars', 'pyarrow') and single_select else None
        if pa is not None:
            try:
                rel = cursor.sql(sql_expr, params=params) if params else cursor.sql(sql_expr)
            except duckdb.Error:
                # cursor.sql() omits LINE n: caret blocks from binder errors;
                # fall through to cursor.execute() so error diagnostics match.
                rel = cursor.execute(sql_expr, params) if params else cursor.execute(sql_expr)
            else:
                types = [str(t) for t in rel.types]
                if not any(t.startswith('GEOMETRY') for t in types):
                    cols = rel.columns
                    if (
                        hasattr(rel, 'to_arrow_table')
                        and len(set(cols)) == len(cols)
                        and all(t in _ARROW_PANDAS_SAFE_TYPES for t in types)
                    ):
                        return _arrow_to_pandas(rel.to_arrow_table(), date_as_object, pa)
                rel = cursor.execute(sql_expr, params) if params else cursor.execute(sql_expr)
        else:
            with nullcontext() if only_reads else self._writing():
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
        with self._statement(sql_query) as (cursor, sql):
            return self._fetch_df(cursor, sql, params)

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
        with self._statement(sql_query) as (cursor, sql):
            return self._fetch_df(
                cursor, sql, params, date_as_object=True,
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

    def _parquet_file_for(self, sql_expr: str) -> str | None:
        """
        Local Parquet path when ``sql_expr`` reads one unmodified file-based
        Parquet table whose view still points at that file; None otherwise.
        """
        if not self._file_based_tables or not isinstance(sql_expr, str):
            return None
        match = _PLAIN_SELECT_STAR_RE.match(sql_expr)
        if not match:
            return None
        table = match.group(1)
        candidate = self._file_based_tables.get(table)
        if candidate is None:
            return None
        if not candidate.lower().endswith(('.parquet', '.parq')) or '://' in candidate or any(ch in candidate for ch in '*?['):
            return None
        # Ensure the table definition and shared view have not been redirected.
        if isinstance(self.tables, dict) and self.tables.get(table) != sql_expr:
            return None
        key = _fold_ident(table)
        if key in self._snapshots or key in self._logical:
            return None
        lock, created = self._views
        with lock:
            view_body = created.get(key)
            written = created.get(('view_writes', key))
        if view_body is None or view_body != self._published.get(key):
            return None
        if written is None or written != self._write_count():
            return None
        path = os.path.abspath(os.path.expanduser(candidate))
        return path if os.path.isfile(path) else None

    def _parquet_schema_stats(
        self, path: str, min_maxes: list[str]
    ) -> tuple[int, dict[str, tuple[Any, Any]]] | None:
        """
        Read exact row count and column min/max from Parquet row-group footers.
        Returns None unless every requested column has complete, exact, NaN-free
        statistics in an allowlisted scalar type.
        """
        escaped = path.replace("'", "''")
        try:
            with self._connection.cursor() as cursor:
                if min_maxes:
                    # Binding the relation reads only the footer and gives the top-level
                    # column types; parquet_schema() also lists nested fields by bare name.
                    rel = cursor.sql(f"SELECT * FROM read_parquet('{escaped}')")
                    col_types = dict(zip(rel.columns, (str(t) for t in rel.types), strict=True))
                    wanted = set(min_maxes)
                    for col in min_maxes:
                        dtype = col_types.get(col)
                        if dtype not in _PARQUET_INT_TYPES and dtype not in _PARQUET_FLOAT_TYPES and dtype not in _PARQUET_TEMPORAL_TYPES:
                            return None
                    rows = cursor.execute(
                        "SELECT row_group_id, row_group_num_rows, path_in_schema, stats_null_count, "
                        "stats_min_value, stats_max_value, min_is_exact, max_is_exact, stats_nan_count "
                        f"FROM parquet_metadata('{escaped}')"
                    ).fetchall()
                else:
                    row = cursor.execute(
                        f"SELECT COALESCE(SUM(num_rows), 0) FROM parquet_file_metadata('{escaped}')"
                    ).fetchone()
                    return (int(row[0]), {}) if row is not None else None
        except Exception:
            return None

        if not rows:
            return None

        rg_rows: dict[int, int] = {}
        by_col: dict[str, list[tuple]] = {col: [] for col in min_maxes}
        for rg_id, n_rows, col_name, n_nulls, lo, hi, lo_exact, hi_exact, n_nans in rows:
            rg_rows[int(rg_id)] = int(n_rows)
            if col_name in wanted:
                by_col[col_name].append((int(n_rows), n_nulls, lo, hi, lo_exact, hi_exact, n_nans))

        count = sum(rg_rows.values())
        n_rgs = len(rg_rows)
        minmax_values: dict[str, tuple[Any, Any]] = {}
        for col in min_maxes:
            entries = by_col[col]
            if len(entries) != n_rgs:
                return None
            dtype = col_types[col]
            mins, maxs = [], []
            for n_rows, n_nulls, lo, hi, lo_exact, hi_exact, n_nans in entries:
                if n_rows == 0:
                    continue
                if n_nans:
                    return None
                if n_nulls is not None and int(n_nulls) == n_rows:
                    continue
                if lo is None or hi is None or lo_exact is False or hi_exact is False:
                    return None
                try:
                    if dtype in _PARQUET_INT_TYPES:
                        lo_v, hi_v = int(lo), int(hi)
                    elif dtype in _PARQUET_FLOAT_TYPES:
                        lo_v, hi_v = float(lo), float(hi)
                        if math.isnan(lo_v) or math.isnan(hi_v):
                            return None
                    else:
                        lo_v, hi_v = pd.Timestamp(lo), pd.Timestamp(hi)
                        if pd.isna(lo_v) or pd.isna(hi_v) or lo_v.tzinfo is not None or hi_v.tzinfo is not None:
                            return None
                except (TypeError, ValueError):
                    return None
                mins.append(lo_v)
                maxs.append(hi_v)
            if not mins:
                return None
            minmax_values[col] = (min(mins), max(maxs))
        return count, minmax_values

    def _get_schema_stats(
        self, sql_expr: str, params: list | dict | None, enums: list[str],
        min_maxes: list[str], batch: bool | None = None
    ) -> tuple[int, dict[str, list | None], dict[str, tuple[Any, Any]]]:
        if batch is not False and not params and (path := self._parquet_file_for(sql_expr)):
            if (meta := self._parquet_schema_stats(path, min_maxes)) is not None:
                count, minmax_values = meta
                enum_values = self._get_enum_values(sql_expr, params, enums)
                return count, enum_values, minmax_values
        return super()._get_schema_stats(sql_expr, params, enums, min_maxes, batch=batch)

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
        if self._reader is not None:
            try:
                self._reader.close()
            except duckdb.Error:
                pass
            self._reader = None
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
            _close(self._connection)
        self.stop_mirroring()
        self._connection = None
