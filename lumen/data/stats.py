"""
Column statistics for the table context shown to the LLM.

`Source.get_schema` describes a table for widgets and filters. The LLM needs
something different: SQL types, keys, true value ranges and literal values,
and it needs them to be byte-identical across runs so providers can cache the
prompt. Computing that must also stay affordable on warehouse tables, so each
table is profiled with the cheapest strategy that is still accurate:

1. Metadata the engine already maintains (``pg_stats``, Parquet footers,
   Snowflake micro-partition metadata, Postgres and SQLite row estimates),
   which is free.
2. One exact aggregate pass when the table has at most ``exact_row_limit`` rows.
3. A seeded engine-side sample of ``sample_rows`` rows above that.

Low-cardinality columns found in step 2 or 3 get exact value counts when the
engine can afford a ``GROUP BY``. Every result records how it was computed so
the prompt can say ``stats from a 10000-row sample`` rather than implying
that a sampled range is exact.

Results are cached in memory and, for sources with a stable identity, on disk,
keyed by the table definition and validated against its column types and a
modification token where the engine exposes one. Persisted entries contain
real data values (ranges, frequent values, examples); set
``LUMEN_TABLE_STATS_CACHE`` to an empty string to keep them in memory only.
"""
from __future__ import annotations

import asyncio
import copy
import datetime as dt
import decimal
import functools
import hashlib
import json
import math
import os
import re
import struct
import threading
import time
import uuid
import weakref

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import (
    Future, ThreadPoolExecutor, TimeoutError as FutureTimeout,
)
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NamedTuple
from urllib.parse import unquote

import numpy as np
import pandas as pd
import param
import sqlglot

from platformdirs import user_cache_dir
from sqlglot import exp
from sqlglot.dialects import Dialect

from .relations import physical_tables
from .sharing import shares_values, sharing
from .utils import log_debug

if TYPE_CHECKING:
    from ..sources.base import Source

#: Bumped whenever the computed statistics change meaning, which invalidates
#: every persisted entry.
STATS_VERSION = 2

EXACT = "exact"
ESTIMATED = "estimated"
SAMPLED = "sampled"
TYPES_ONLY = "types"
#: Adapted from a `Source.get_schema` dict whose provenance is unknown.
SCHEMA = "schema"

_NUMERIC_RE = re.compile(
    r"INT|DEC|NUMERIC|NUMBER|REAL|FLOAT|DOUBLE|MONEY|SERIAL|BIGNUM", re.IGNORECASE
)
_TEMPORAL_RE = re.compile(r"DATE|TIME", re.IGNORECASE)
_BOOLEAN_RE = re.compile(r"^BOOL", re.IGNORECASE)
_STRING_RE = re.compile(r"CHAR|TEXT|STRING|CLOB|UUID|ENUM|NAME|VARCHAR", re.IGNORECASE)
_OTHER_RE = re.compile(
    r"BLOB|BINARY|BYTEA|BYTES|STRUCT|MAP|LIST|ARRAY|\[\]|JSON|GEOMETRY|GEOGRAPHY|VARIANT|OBJECT|INTERVAL",
    re.IGNORECASE,
)
# Hyphens are allowed because BigQuery project IDs contain them.
_BARE_NAME_RE = re.compile(r'^\s*(?:"[^"]+"|`[^`]+`|[A-Za-z_][\w$-]*)(?:\s*\.\s*(?:"[^"]+"|`[^`]+`|[A-Za-z_][\w$-]*)){0,2}\s*$')
_PLAIN_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_$]*$")
_SELECT_STAR_RE = re.compile(r'^\s*SELECT\s+\*\s+FROM\s+(.+?)\s*;?\s*$', re.IGNORECASE | re.DOTALL)
_WHOLE_PARQUET_RE = re.compile(
    r"""^\s*(?:SELECT\s+\*\s+FROM\s+)?read_parquet\s*\(\s*'([^']+)'\s*\)\s*;?\s*$""", re.IGNORECASE
)
_FILE_ARG_RE = re.compile(r"""read_\w+\s*\(\s*\[?\s*['"]([^'"]+)['"]""", re.IGNORECASE)


@dataclass
class ColumnStats:
    """Statistics for one column, JSON-serializable."""

    name: str
    type: str | None = None
    kind: str = "other"
    nulls: float | None = None
    min: Any = None
    max: Any = None
    distinct: int | None = None
    values: list[list[Any]] | None = None
    values_complete: bool = False
    examples: list[Any] | None = None
    primary_key: bool = False
    references: str | None = None
    #: Whether `references` was inferred from matching values rather than declared.
    references_inferred: bool = False


@dataclass
class TableStats:
    """Statistics for one table and how they were obtained."""

    table: str
    columns: list[ColumnStats] = field(default_factory=list)
    rows: int | None = None
    rows_exact: bool = False
    #: Lower bound when the row count is unknown but exceeds a limit.
    rows_at_least: int | None = None
    method: str = TYPES_ONLY
    sample_size: int | None = None
    #: False when the "sample" is the first rows, which may be sorted.
    sample_random: bool = True
    ranges_exact: bool = False
    #: Hash of the column names and types as the engine described them.
    signature: str | None = None
    fingerprint: str | None = None
    computed_at: float = 0.0
    version: int = STATS_VERSION

    def column(self, name: str) -> ColumnStats | None:
        return next((col for col in self.columns if col.name == name), None)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TableStats:
        data = dict(data)
        data["columns"] = [ColumnStats(**col) for col in data.get("columns", [])]
        return cls(**data)

    @classmethod
    def from_json_schema(cls, table: str, schema: dict[str, Any]) -> TableStats:
        """
        Adapt a `Source.get_schema`-style dict, as older callers still set on
        `Metaset.schemas`, so every table renders through the same path.
        """
        columns = []
        for name, spec in schema.items():
            if name == "__len__":
                continue
            col = ColumnStats(name=name)
            if not isinstance(spec, dict):
                col.nulls = 1.0 if spec == "<null>" else None
                columns.append(col)
                continue
            json_type = spec.get("type")
            if json_type in ("integer", "int"):
                col.type, col.kind = "INTEGER", "numeric"
            elif json_type in ("number", "num"):
                col.type, col.kind = "DOUBLE", "numeric"
            elif json_type in ("boolean", "bool"):
                col.type, col.kind = "BOOLEAN", "boolean"
            elif spec.get("format") in ("datetime", "date", "date-time"):
                col.type, col.kind = "TIMESTAMP", "temporal"
            elif json_type in ("string", "str", "enum") or "enum" in spec:
                col.type, col.kind = "VARCHAR", "string"
            lo = spec.get("min", spec.get("inclusiveMinimum"))
            hi = spec.get("max", spec.get("inclusiveMaximum"))
            if lo is not None or hi is not None:
                col.min, col.max = _to_python(lo), _to_python(hi)
                if col.kind == "other":
                    col.kind = "numeric"
            if enum := spec.get("enum"):
                values = [_to_python(v) for v in enum if v != "..."]
                col.values = [[v, None] for v in values if v is not None]
                col.values_complete = "..." not in enum
            columns.append(col)
        rows = schema.get("__len__")
        return cls(
            table=table, columns=columns, rows=None if rows is None else int(rows),
            rows_exact=rows is not None, method=SCHEMA,
        )


class StatsBudgetExceeded(Exception):
    """Raised when a source has spent its statistics budget."""


class StatementTimeout(Exception):
    """Raised when one statistics query exceeds its statement timeout."""


def column_kind(sql_type: str | None) -> str:
    """Classify a SQL type into the families the renderer distinguishes."""
    if not sql_type:
        return "other"
    if _OTHER_RE.search(sql_type):
        return "other"
    if _BOOLEAN_RE.search(sql_type):
        return "boolean"
    if _TEMPORAL_RE.search(sql_type) and not _STRING_RE.search(sql_type):
        return "temporal"
    if _NUMERIC_RE.search(sql_type):
        return "numeric"
    if _STRING_RE.search(sql_type):
        return "string"
    return "other"


def _kind_from_series(series: pd.Series) -> tuple[str, str]:
    """A SQL type guessed from fetched values, for engines that did not report one."""
    series = series.infer_objects()
    kind = getattr(series.dtype, "kind", "O")
    if kind == "O":
        # Drivers return DATE and DECIMAL as Python objects, which would
        # otherwise read as text and lose their ranges.
        sample = series.dropna()
        first = sample.iloc[0] if len(sample) else None
        if isinstance(first, dt.datetime):
            return "TIMESTAMP", "temporal"
        if isinstance(first, dt.date):
            return "DATE", "temporal"
        if isinstance(first, decimal.Decimal):
            return "DECIMAL", "numeric"
    if kind == "b":
        return "BOOLEAN", "boolean"
    if kind in "iu":
        return "INTEGER", "numeric"
    if kind == "f":
        return "DOUBLE", "numeric"
    if kind == "M":
        return "TIMESTAMP", "temporal"
    return "VARCHAR", "string"


def _to_python(value: Any) -> Any:
    """Convert a scalar to something JSON can round-trip without loss of meaning."""
    if value is None:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value
    if isinstance(value, bool | int | str):
        return value
    if isinstance(value, decimal.Decimal):
        if value.is_nan():
            return None
        as_float = float(value)
        return int(value) if value == value.to_integral_value() else as_float
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            return None
        value = value.to_pydatetime()
    if isinstance(value, dt.datetime):
        return value.isoformat(sep=" ")
    if isinstance(value, dt.date | dt.time):
        return value.isoformat()
    if isinstance(value, bytes | bytearray | memoryview):
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def quote_identifier(name: str, dialect: str | None) -> str:
    if dialect in ("mysql", "mariadb", "bigquery", "databricks", "spark", "hive"):
        return "`" + name.replace("`", "``") + "`"
    if dialect in ("mssql", "tsql"):
        return "[" + name.replace("]", "]]") + "]"
    return '"' + name.replace('"', '""') + '"'


def _reserved_words() -> frozenset[str]:
    # sqlglot only lists reserved words for some dialects; their union is a
    # superset, and quoting a non-reserved name is harmless once case-folded.
    words: set[str] = set()
    for name in ("duckdb", "bigquery", "mysql", "postgres", "snowflake", "tsql", "oracle"):
        try:
            words |= {w.lower() for w in Dialect.get_or_raise(name).generator_class.RESERVED_KEYWORDS}
        except Exception:
            continue
    return frozenset(words | {"order", "group", "user", "table", "select", "from", "where", "limit"})


_RESERVED = _reserved_words()


def _quote_part(part: str, dialect: str | None) -> str:
    """
    Quote one name part only when it needs it. Quoting makes a name
    case-sensitive, so plain names stay unquoted to keep the engine's own
    case folding, and reserved words are folded the way the engine would
    have folded them unquoted.
    """
    if part[0] in '"`[':
        return part
    if _PLAIN_IDENT_RE.match(part) and part.lower() not in _RESERVED:
        return part
    if _PLAIN_IDENT_RE.match(part):
        if dialect in ("postgresql", "postgres", "redshift"):
            part = part.lower()
        elif dialect in ("snowflake", "oracle"):
            part = part.upper()
    return quote_identifier(part, dialect)


def _quote_qualified(name: str, dialect: str | None) -> str:
    parts = re.findall(r'"[^"]+"|`[^`]+`|\[[^\]]+\]|[^.\s]+', name)
    return ".".join(_quote_part(part, dialect) for part in parts)


def _stat_token(paths: list[str], journals: tuple[str, ...] = ()) -> str | None:
    """
    Size and mtime of `paths`, plus each path's write-ahead log (suffixes in
    `journals`) when it exists: in WAL mode a commit, UPDATE included, only
    touches the log until the next checkpoint.
    """
    tokens = []
    for path in paths:
        try:
            stat = os.stat(path)
        except OSError:
            return None
        tokens.append(f"{path}:{stat.st_size}:{stat.st_mtime_ns}")
        for suffix in journals:
            try:
                stat = os.stat(path + suffix)
            except OSError:
                continue
            tokens.append(f"{suffix}:{stat.st_size}:{stat.st_mtime_ns}")
    return "|".join(tokens)


# ---------------------------------------------------------------------------
# Engine adapters
# ---------------------------------------------------------------------------

class _Pin(NamedTuple):
    """What `StatsAdapter.pin` fixed for a table."""

    definition: str
    bare: str | None
    #: The FROM-clause item, or the error reading it raised.
    relation: str | Exception
    params: Any
    #: The definition the cache key uses, naming the SQL that runs.
    key_definition: str
    #: The SQL the source runs, None when it has none.
    sql: str | None
    #: The `_table_id` of every table the SQL reads; None unless each is a
    #: plain stored table the source lists, so nothing is cached.
    dependencies: frozenset[str] | None


class StatsAdapter:
    """
    Engine-specific access used by the profiler. The base class only relies
    on `Source.execute` and portable SQL, so any SQL source is supported;
    subclasses add free metadata, keys, seeded sampling and cancellation.
    """

    #: Whether an unfiltered COUNT(*) is answered from metadata.
    metadata_count = False

    #: Whether exact GROUP BY value counts are affordable on large tables.
    local = False

    #: Whether reading the first rows bills a full scan (BigQuery), so it is
    #: never used as a fallback for a failed or empty sample.
    limit_scans_table = False

    #: Whether only the thread that created the data can see it, so the
    #: table cannot be profiled on a worker thread.
    thread_bound = False

    #: Whether min/max from `metadata_stats` are exact rather than estimates.
    exact_metadata_ranges = False

    #: Per table, what `pin` fixed.
    _pinned: Mapping[str, _Pin] = MappingProxyType({})

    def __init__(self, source: Source):
        self.source = source
        self.dialect = getattr(source, "dialect", None)

    def pin(self, table: str, snapshot: Callable[[Any], Any]) -> Any:
        """
        Fix `table`'s definition, the SQL the source runs for it, its
        relation and bound parameters as they are now, so rebinding the
        source cannot change what this adapter reads, and return the
        parameters. `snapshot` copies the live parameters.

        The definition is read once and the SQL is rendered from that read
        by the source's own template, so the cache key names exactly what
        runs. A source whose SQL cannot be rendered from the definition
        alone has it read separately, and the key names both. The bare name
        is kept only when that SQL scans the table whole.
        """
        self._pinned = {k: v for k, v in self._pinned.items() if k != table}
        tables = getattr(self.source, "tables", None)
        entry = tables.get(table) if isinstance(tables, dict) else None
        if isinstance(entry, str):
            definition, named = entry, entry
        else:
            # Non-SQL sources may map names to DataFrames, whose repr is no definition.
            named = None if isinstance(tables, dict) and table in tables else table
            expression: str | Exception
            try:
                definition = expression = self.source.get_sql_expr(table)
            except Exception as e:
                # Sources without SQL have no relation; reading it raises again.
                definition, expression = table, e
        bare = _bare_name(named)
        params = snapshot(self.params(table))
        key_definition = definition
        # The SQL the source reads for `table`, or why it cannot be known.
        read: str | Exception
        if not isinstance(entry, str):
            read = expression
        elif not hasattr(self.source, "get_sql_expr"):
            # Schema-only sources, e.g. a FileSource reading a CSV path.
            read = NotImplementedError(f"{type(self.source).__name__} has no SQL expressions")
        else:
            # The template is read once, by the same rendering the source uses.
            if (read := self._render(table, entry, getattr(self.source, "sql_expr", None))) is None:
                try:
                    read = self.source.get_sql_expr(table)
                except Exception as e:
                    read = e
            key_definition = json.dumps([definition, read if isinstance(read, str) else None])
        # A bare name is only read directly, and used for metadata shortcuts,
        # when the source reads the whole table under that name.
        if bare and isinstance(read, str) and not self._scans(read, bare):
            bare = None
        dependencies: frozenset[str] | None
        if not hasattr(self.source, "execute"):
            # Described by its schema alone, which depends on nothing else.
            dependencies = frozenset({_table_id(table)})
        elif isinstance(read, Exception):
            # The SQL could not be rendered: never read the bare table instead.
            bare, dependencies = None, None
        else:
            dependencies = self._dependencies(f"SELECT * FROM {_quote_qualified(bare, self.dialect)}" if bare else read)
        relation: str | Exception
        if bare:
            relation = _quote_qualified(bare, self.dialect)
        elif isinstance(read, Exception):
            relation = read
        else:
            relation = f"({read}) {self.alias('lumen_t')}"
        sql = read if isinstance(read, str) else None
        self._pinned = {
            **self._pinned,
            table: _Pin(definition, bare, relation, params, key_definition, sql, dependencies),
        }
        return params

    def dependencies(self, table: str) -> frozenset[str] | None:
        """
        The `_table_id` of every table `table` reads, or None unless each is
        a plain stored table, in which case its statistics are never cached:
        a change to anything else could not be seen.
        """
        if table not in self._pinned:
            self.pin(table, lambda params: params)
        return self._pinned[table].dependencies

    def _dependencies(self, sql: str) -> frozenset[str] | None:
        """
        The `_table_id` of every table `sql` reads, or None unless it parses
        as a query reading only plain table references (see `_reads`), each
        one a table the source lists and the engine stores (see `_stored`).
        """
        try:
            tree = sqlglot.parse_one(sql, read=self.dialect or None)
        except Exception:
            return None
        if (refs := _reads(tree)) is None:
            return None
        names = {name for *_, name in refs}
        if names and (listed := self._listed()) is not None and not names <= listed:
            return None
        if not self._stored(refs):
            return None
        return frozenset(names)

    def _listed(self) -> set[str] | None:
        """
        The `_table_id` of every table the source lists, or None when it
        lists the whole database of a remote engine, where listing costs a
        round trip on every lookup and would name each table anyway.
        """
        if not self.local and not isinstance(getattr(self.source, "tables", None), dict | list):
            return None
        try:
            return {_table_id(name) for name in self.source.get_tables()}
        except Exception:
            return set()

    def _stored(self, refs: set[tuple[str | None, str | None, str]]) -> bool:
        """
        Whether every `(catalog, schema, _table_id)` in `refs` is a stored
        table rather than a view, which hides what it reads. Engines whose
        catalog costs a remote round trip are trusted to list only what
        they store.
        """
        return True

    def key_definition(self, table: str) -> str:
        """The definition `table`'s statistics are keyed by."""
        if (pinned := self._pinned.get(table)) is not None:
            return pinned.key_definition
        return self.definition(table)

    def sql(self, table: str) -> str | None:
        """The SQL the source runs for `table`, or None when it has none."""
        if (pinned := self._pinned.get(table)) is not None:
            return pinned.sql
        try:
            sql = self.source.get_sql_expr(table)
        except Exception:
            return None
        return sql if isinstance(sql, str) else None

    def _scans(self, sql: str, bare: str) -> bool:
        """Whether `sql` reads every row and column of the table named `bare`."""
        name = _bare_name(sql)
        return name is not None and _quote_qualified(name, self.dialect) == _quote_qualified(bare, self.dialect)

    def _render(self, table: str, definition: str, template: str | None) -> str | Exception | None:
        """
        What `get_sql_expr(table)` returns (or raises) for `definition` under
        `template`, computed without reading the source again, or None when
        it cannot be.
        """
        from ..sources.base import BaseSQLSource
        from ..transforms.sql import SQLSelectFrom
        getter = getattr(self.source.get_sql_expr, "__func__", None)
        try:
            if getter is not BaseSQLSource.get_sql_expr or self.source.normalize_table(table) != table:
                return None
            return SQLSelectFrom(sql_expr=template, read=self.dialect).apply(definition)
        except Exception as e:
            return e

    # Identity ---------------------------------------------------------------

    def identity(self) -> str | None:
        """A string identifying the database, or None when not stable across processes."""
        return None

    def definition(self, table: str) -> str:
        if (pinned := self._pinned.get(table)) is not None:
            return pinned.definition
        tables = getattr(self.source, "tables", None)
        # Non-SQL sources may map names to DataFrames, whose repr is no definition.
        if isinstance(tables, dict) and isinstance(tables.get(table), str):
            return tables[table]
        try:
            return self.source.get_sql_expr(table)
        except Exception:
            return table

    def modified(self, table: str) -> str | None:
        """A token that changes when the table's data changes, if cheaply known."""
        paths = self._file_paths(table)
        return _stat_token(paths) if paths else None

    def _file_paths(self, table: str) -> list[str]:
        file_tables = getattr(self.source, "_file_based_tables", {}) or {}
        candidates = [str(file_tables[table])] if table in file_tables else []
        candidates += _FILE_ARG_RE.findall(self.sql(table) or self.definition(table))
        paths = []
        for candidate in candidates:
            if "://" in candidate or any(ch in candidate for ch in "*?["):
                continue
            path = Path(candidate).expanduser()
            if path.exists():
                paths.append(str(path.resolve()))
        return sorted(set(paths))

    # Relation ----------------------------------------------------------------

    def bare_name(self, table: str) -> str | None:
        """The physical table name if `table` is not defined by an expression."""
        if (pinned := self._pinned.get(table)) is not None:
            return pinned.bare
        tables = getattr(self.source, "tables", None)
        return _bare_name(tables[table] if isinstance(tables, dict) and table in tables else table)

    def relation(self, table: str) -> str:
        """A FROM-clause item for `table`."""
        if (pinned := self._pinned.get(table)) is not None:
            if isinstance(pinned.relation, Exception):
                raise pinned.relation
            return pinned.relation
        if name := self.bare_name(table):
            return _quote_qualified(name, self.dialect)
        return f"({self.source.get_sql_expr(table)}) {self.alias('lumen_t')}"

    def params(self, table: str):
        if (pinned := self._pinned.get(table)) is not None:
            return pinned.params
        return (getattr(self.source, "table_params", None) or {}).get(table) or None

    # Dialect -------------------------------------------------------------------

    def limit(self, sql: str, rows: int) -> str:
        """`sql` (a plain SELECT) restricted to its first `rows` rows."""
        if self.dialect in ("mssql", "tsql"):
            return re.sub(r"^\s*SELECT\s", f"SELECT TOP {rows} ", sql, count=1, flags=re.IGNORECASE)
        if self.dialect == "oracle":
            return f"{sql} FETCH FIRST {rows} ROWS ONLY"
        return f"{sql} LIMIT {rows}"

    def alias(self, name: str) -> str:
        """A subquery alias; Oracle rejects ``AS`` there."""
        return name if self.dialect == "oracle" else f"AS {name}"

    # Execution -----------------------------------------------------------------

    def execute(self, sql: str, params=None, timeout: float | None = None) -> pd.DataFrame:
        # Sources without a stable identity share a pool per type rather
        # than leaking one per instance.
        pool = self.identity() or type(self.source).__name__
        return _run_abandonable(lambda: self.source.execute(sql, params), timeout, pool)

    # Metadata ------------------------------------------------------------------

    def columns(self, table: str, relation: str, timeout: float | None) -> list[tuple[str, str | None]]:
        df = self.execute(self.limit(f"SELECT * FROM {relation}", 0), self.params(table), timeout)
        return [(str(name), None) for name in df.columns] if df is not None else []

    def keys(self, table: str) -> tuple[set[str], dict[str, str]]:
        return set(), {}

    def exact_row_count(self, table: str) -> int | None:
        """An exact row count from metadata, e.g. Parquet footers."""
        return None

    def row_estimate(self, table: str) -> int | None:
        """A row count the engine already knows without scanning."""
        return None

    def metadata_stats(self, table: str, columns: list[ColumnStats], rows: int | None, timeout: float | None) -> bool:
        """Fill min/max/nulls (and more) from engine metadata; return True on success."""
        return False

    def sample_sql(self, relation: str, rows: int, total: int | None, seed: int) -> tuple[str | None, bool]:
        """
        A query returning roughly `rows` rows and whether it is a random
        sample, or None when no affordable sample exists.
        """
        return self.limit(f"SELECT * FROM {relation}", rows), False



def _bare_name(definition: Any) -> str | None:
    """The physical table name `definition` selects from, if it is no expression."""
    if not isinstance(definition, str):
        return None
    if match := _SELECT_STAR_RE.match(definition):
        definition = match.group(1)
    if _BARE_NAME_RE.match(definition):
        return definition.strip()
    return None


def _table_id(name: str) -> str:
    """
    The name a table is tracked by in cache keys, freshness and
    invalidation: its last identifier, unquoted and lowercased, so
    `main.base`, `"Base"` and `base` are one table. Tables of the same name
    in different schemas share it, which only invalidates more.
    """
    parts = re.findall(r'"(?:[^"]|"")*"|`[^`]*`|\[[^\]]*\]|[^.]+', name.strip())
    last = parts[-1].strip() if parts else name.strip()
    if last[:1] == '"' and last[-1:] == '"' and len(last) > 1:
        last = last[1:-1].replace('""', '"')
    elif last[:1] in "`[" and len(last) > 1:
        last = last[1:-1]
    return last.lower()


def _reads(tree: exp.Expression) -> set[tuple[str | None, str | None, str]] | None:
    """
    The stored tables a query reads, as `(catalog, schema, _table_id)` with
    the qualifiers lowercased or None, CTE references excluded by SQL's
    scoping. None unless `tree` is a query whose every FROM and JOIN item
    is a plain table reference, a subquery or VALUES, each checked the
    same way: a table function, a LATERAL item, UNNEST or anything else
    reads what is unknown.
    """
    if not isinstance(tree, exp.Query) or tree.find(exp.Lateral) is not None:
        return None
    for clause in tree.find_all(exp.From, exp.Join):
        if not isinstance(clause.this, exp.Table | exp.Subquery | exp.Values):
            return None
    physical = {id(t) for t in physical_tables(tree)}
    refs: set[tuple[str | None, str | None, str]] = set()
    for table in tree.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            return None
        if id(table) in physical:
            catalog, schema = (table.args.get(part) for part in ("catalog", "db"))
            refs.add((
                catalog.name.lower() if catalog else None,
                schema.name.lower() if schema else None,
                _table_id(table.this.sql()),
            ))
    return refs


def _percent(rows: int, total: int | None) -> float:
    if not total:
        return 100.0
    return min(100.0, max(0.001, 100.0 * rows * 1.5 / total))


class DuckDBStatsAdapter(StatsAdapter):

    local = True

    # Parquet footers bound every row group exactly.
    exact_metadata_ranges = True

    def identity(self) -> str | None:
        uri = getattr(self.source, "uri", None)
        if uri and uri != ":memory:" and "://" not in uri:
            return f"duckdb:{Path(uri).expanduser().resolve()}"
        return None

    def modified(self, table: str) -> str | None:
        # A table or view's oid changes on CREATE OR REPLACE and its
        # estimated size on inserts; neither changes on UPDATE, which only
        # the database file and its WAL reveal. In-memory databases have no
        # file, so an UPDATE there is not seen while the connection lives.
        if (names := self.dependencies(table)) is None:
            # What the table depends on is unknown, so it is never reused.
            return f"unknown:{uuid.uuid4().hex}"
        tokens = []
        if identity := self.identity():
            if (db := _stat_token([identity.removeprefix("duckdb:")], (".wal",))) is None:
                return None
            tokens.append(db)
        if names := sorted(names):
            placeholders = ", ".join("?" for _ in names)
            try:
                df = self.execute(
                    "SELECT lower(table_name) AS name, table_oid AS oid, estimated_size AS size "
                    f"FROM duckdb_tables() WHERE lower(table_name) IN ({placeholders}) ORDER BY 1, 2",
                    names, 5,
                )
            except Exception:
                return None
            tokens.append(";".join(f"{name}:{oid}:{size}" for name, oid, size in df.itertuples(index=False)))
        return "|".join(tokens) or None

    def _stored(self, refs):
        """
        Every reference names a table of an open database, outside any
        attached one whose file the freshness token does not watch, and no
        view or registered DataFrame shadows or shares its name. The catalog
        is only read where that costs no remote round trip.
        """
        if not self.local:
            return super()._stored(refs)
        for catalog, schema, name in refs:
            if catalog is not None:
                return False
            try:
                found = self.execute(
                    "SELECT 'table' AS kind, lower(schema_name) AS schema FROM duckdb_tables() "
                    "WHERE lower(table_name) = ? UNION ALL SELECT 'view', lower(schema_name) "
                    "FROM duckdb_views() WHERE NOT internal AND lower(view_name) = ?",
                    [name, name], 5,
                )
            except Exception:
                return False
            kinds = set(found["kind"])
            schemas = set(found.loc[found["kind"] == "table", "schema"])
            if kinds != {"table"} or (schema is not None and schema not in schemas):
                return False
        return True

    def execute(self, sql: str, params=None, timeout: float | None = None) -> pd.DataFrame:
        # A cursor per statement so interrupt() only stops this one.
        cursor = self.source._connection.cursor()

        def run():
            return (cursor.execute(sql, params) if params else cursor.execute(sql)).fetch_df()

        try:
            return _run_interruptible(run, timeout, cursor.interrupt)
        finally:
            cursor.close()

    def columns(self, table, relation, timeout):
        df = self.execute(f"DESCRIBE SELECT * FROM {relation}", self.params(table), timeout)
        return list(zip(df["column_name"].astype(str), df["column_type"].astype(str), strict=False))

    def keys(self, table):
        name = self.bare_name(table)
        if not name:
            return set(), {}
        table_name = name.split(".")[-1].strip('"')
        try:
            df = self.execute(
                "SELECT constraint_type, constraint_column_names, referenced_table, "
                "referenced_column_names FROM duckdb_constraints() WHERE table_name = ?",
                [table_name], 5,
            )
        except Exception:
            return set(), {}
        pk, fks = set(), {}
        for row in df.itertuples(index=False):
            cols = list(row.constraint_column_names)
            if row.constraint_type == "PRIMARY KEY" and len(cols) == 1:
                pk.add(cols[0])
            elif row.constraint_type == "FOREIGN KEY":
                refs = list(row.referenced_column_names)
                for col, ref in zip(cols, refs, strict=False):
                    fks[col] = f"{row.referenced_table}.{ref}"
        return pk, fks

    def exact_row_count(self, table):
        if path := self._parquet_path(table):
            try:
                df = self.execute(f"SELECT SUM(num_rows) AS n FROM parquet_file_metadata('{path}')", None, 10)
                return int(df["n"].iloc[0])
            except Exception:
                return None
        return None

    def _parquet_path(self, table) -> str | None:
        """
        The Parquet file `table` reads in full. Footer counts and ranges
        describe the whole file, so any filter, join or projection on top of
        it disqualifies the table.
        """
        file_tables = getattr(self.source, "_file_based_tables", {}) or {}
        if table in file_tables:
            candidate = str(file_tables[table])
        elif match := _WHOLE_PARQUET_RE.match(self.definition(table)):
            candidate = match.group(1)
        else:
            return None
        if not candidate.lower().endswith((".parquet", ".parq")) or "://" in candidate or any(ch in candidate for ch in "*?["):
            return None
        path = Path(candidate).expanduser()
        return str(path.resolve()).replace("'", "''") if path.exists() else None

    def metadata_stats(self, table, columns, rows, timeout):
        path = self._parquet_path(table)
        if not path:
            return False
        try:
            df = self.execute(
                "SELECT path_in_schema AS col, SUM(stats_null_count) AS nulls, "
                "LIST(stats_min_value) AS mins, LIST(stats_max_value) AS maxs "
                f"FROM parquet_metadata('{path}') GROUP BY path_in_schema",
                None, timeout,
            )
        except Exception:
            return False
        by_name = {str(row.col): row for row in df.itertuples(index=False)}
        found = False
        for col in columns:
            row = by_name.get(col.name)
            if row is None:
                continue
            found = True
            if rows and row.nulls is not None and not pd.isna(row.nulls):
                col.nulls = float(row.nulls) / rows
            if col.kind in ("numeric", "temporal"):
                caster = _caster(col)
                mins = [caster(v) for v in row.mins if v is not None]
                maxs = [caster(v) for v in row.maxs if v is not None]
                mins = [v for v in mins if v is not None]
                maxs = [v for v in maxs if v is not None]
                if mins and maxs:
                    col.min, col.max = _to_python(min(mins)), _to_python(max(maxs))
        return found

    #: Below this many rows a reservoir sample (one full scan) is affordable;
    #: system sampling picks whole 2048-row vectors and on smaller tables
    #: often returns nothing at all.
    reservoir_row_limit = 50_000_000

    def sample_sql(self, relation, rows, total, seed):
        if total is None or total <= rows:
            return super().sample_sql(relation, rows, total, seed)
        if total <= self.reservoir_row_limit:
            return (
                f"SELECT * FROM {relation} USING SAMPLE reservoir({rows} ROWS) REPEATABLE ({seed})"
            ), True
        pct = _percent(rows, total)
        return (
            f"SELECT * FROM (SELECT * FROM {relation} USING SAMPLE {pct:.4f} PERCENT (system, {seed})) "
            f"AS lumen_s LIMIT {rows}"
        ), True



def _caster(col: ColumnStats):
    if col.kind == "numeric":
        def cast(v):
            try:
                return float(v) if not re.fullmatch(r"-?\d+", str(v)) else int(v)
            except (TypeError, ValueError):
                return None
        return cast
    def cast_time(v):
        try:
            return pd.Timestamp(v)
        except (TypeError, ValueError):
            return None
    return cast_time


class SQLAlchemyStatsAdapter(StatsAdapter):

    def __init__(self, source):
        super().__init__(source)
        self.local = self.dialect == "sqlite"
        # SingletonThreadPool, SQLAlchemy's default for SQLite :memory:,
        # gives every thread its own empty database.
        pool = getattr(getattr(source, "_engine", None), "pool", None)
        self.thread_bound = (
            self.dialect == "sqlite" and type(pool).__name__ == "SingletonThreadPool"
            and (getattr(getattr(source, "_url", None), "database", None) or ":memory:") == ":memory:"
        )

    def identity(self) -> str | None:
        url = getattr(self.source, "_url", None)
        if url is None:
            return None
        if url.get_backend_name() == "sqlite":
            path = self._sqlite_path()
            return f"sqlite:{path}" if path else None
        return url.render_as_string(hide_password=True)

    def _sqlite_path(self) -> str | None:
        database = self.source._url.database or ""
        if database in ("", ":memory:"):
            return None
        database = database.split("?", 1)[0].removeprefix("file:")
        path = Path(unquote(database)).expanduser()
        return str(path.resolve()) if path.exists() else None

    def modified(self, table):
        if self.dialect == "sqlite" and (path := self._sqlite_path()):
            return _stat_token([path], ("-wal",))
        return super().modified(table)

    def _split(self, table: str) -> tuple[str | None, str] | None:
        name = self.bare_name(table)
        if not name:
            return None
        parts = [p.strip('"`') for p in re.findall(r'"[^"]+"|`[^`]+`|[^.\s]+', name)]
        if len(parts) == 1:
            return getattr(self.source, "schema", None), parts[0]
        return parts[-2], parts[-1]

    def columns(self, table, relation, timeout):
        split = self._split(table)
        inspector = getattr(self.source, "_inspector", None)
        if split and inspector is not None:
            try:
                cols = inspector.get_columns(split[1], schema=split[0])
                if cols:
                    return [(col["name"], str(col["type"]) or None) for col in cols]
            except Exception as e:
                log_debug(f"[table_stats] inspector failed for {table!r}: {e}")
        return super().columns(table, relation, timeout)

    def keys(self, table):
        split = self._split(table)
        inspector = getattr(self.source, "_inspector", None)
        if not split or inspector is None:
            return set(), {}
        pk, fks = set(), {}
        try:
            constraint = inspector.get_pk_constraint(split[1], schema=split[0]) or {}
            cols = constraint.get("constrained_columns") or []
            if len(cols) == 1:
                pk.add(cols[0])
            for fk in inspector.get_foreign_keys(split[1], schema=split[0]) or []:
                for col, ref in zip(fk.get("constrained_columns") or [], fk.get("referred_columns") or [], strict=False):
                    fks[col] = f"{fk.get('referred_table')}.{ref}"
        except Exception as e:
            log_debug(f"[table_stats] key inspection failed for {table!r}: {e}")
        return pk, fks

    def execute(self, sql, params=None, timeout=None):
        if self.dialect == "sqlite" and not getattr(self.source, "_driver_is_async", False):
            return self._execute_sqlite(sql, params, timeout)
        if self.dialect in ("postgresql", "postgres") and timeout and not getattr(self.source, "_driver_is_async", False):
            return self._execute_postgres(sql, params, timeout)
        return super().execute(sql, params, timeout)

    def _execute_sqlite(self, sql, params, timeout):
        # SQLite has no statement timeout, but a progress handler can abort
        # the statement from inside the engine rather than abandoning a thread.
        raw = self.source._engine.raw_connection()
        try:
            conn = getattr(raw, "driver_connection", None) or raw.connection
            deadline = time.monotonic() + timeout if timeout else None
            if deadline is not None:
                conn.set_progress_handler(lambda: time.monotonic() > deadline, 10000)
            try:
                cursor = conn.execute(sql, params or [])
                names = [d[0] for d in cursor.description or []]
                return pd.DataFrame(cursor.fetchall(), columns=names)
            except Exception as e:
                if deadline is not None and time.monotonic() > deadline:
                    raise StatementTimeout(f"statement exceeded {timeout:g}s") from e
                raise
            finally:
                if deadline is not None:
                    conn.set_progress_handler(None, 0)
        finally:
            raw.close()

    def _execute_postgres(self, sql, params, timeout):
        from sqlalchemy import text

        # Without bind parameters every colon is literal, e.g. inside a
        # quoted identifier, and must not be parsed as one.
        stmt = text(sql) if params else text(sql.replace(":", "\\:"))
        start = time.monotonic()
        try:
            # SET LOCAL ends with the transaction, so nothing has to run
            # after a timeout has aborted it.
            with self.source._engine.connect() as conn, conn.begin():
                conn.exec_driver_sql(f"SET LOCAL statement_timeout = {max(1, int(timeout * 1000))}")
                result = conn.execute(stmt, params or {})
                return pd.DataFrame(result.fetchall(), columns=list(result.keys()))
        except Exception as e:
            if _is_pg_timeout(e) or time.monotonic() - start >= timeout:
                raise StatementTimeout(f"statement exceeded {timeout:g}s") from e
            raise

    def _stored(self, refs):
        """In SQLite, every reference names a table of the main or temporary schema, never a view."""
        if self.dialect != "sqlite":
            return super()._stored(refs)
        for catalog, schema, name in refs:
            if catalog is not None or schema not in (None, "main", "temp"):
                return False
            try:
                found = self.execute(
                    "SELECT type FROM sqlite_master WHERE lower(name) = ? "
                    "UNION ALL SELECT type FROM sqlite_temp_master WHERE lower(name) = ?",
                    [name, name], 5,
                )
            except Exception:
                return False
            if set(found["type"]) != {"table"}:
                return False
        return True

    def row_estimate(self, table):
        split = self._split(table)
        if not split:
            return None
        schema, name = split
        try:
            if self.dialect == "sqlite":
                df = self.execute("SELECT stat FROM sqlite_stat1 WHERE tbl = ? LIMIT 1", [name], 5)
                if len(df):
                    return int(str(df["stat"].iloc[0]).split()[0])
            elif self.dialect in ("postgresql", "postgres"):
                qualified = f"{schema}.{name}" if schema else name
                df = self.execute(
                    "SELECT reltuples::bigint AS n FROM pg_class WHERE oid = to_regclass(:name)",
                    {"name": qualified}, 5,
                )
                if len(df) and df["n"].iloc[0] is not None and int(df["n"].iloc[0]) >= 0:
                    return int(df["n"].iloc[0])
        except Exception:
            return None
        return None

    def metadata_stats(self, table, columns, rows, timeout):
        if self.dialect not in ("postgresql", "postgres"):
            return False
        split = self._split(table)
        if not split:
            return False
        schema, name = split
        try:
            df = self.execute(
                "SELECT attname, null_frac, n_distinct, most_common_vals::text AS mcv, "
                "most_common_freqs::text AS mcf, histogram_bounds::text AS hist "
                "FROM pg_stats WHERE tablename = :name AND schemaname = COALESCE(:schema, current_schema())",
                {"name": name, "schema": schema}, timeout,
            )
        except Exception:
            return False
        if df.empty:
            return False
        by_name = {row.attname: row for row in df.itertuples(index=False)}
        for col in columns:
            row = by_name.get(col.name)
            if row is None:
                continue
            col.nulls = float(row.null_frac)
            n_distinct = float(row.n_distinct)
            if n_distinct < 0 and rows:
                col.distinct = round(-n_distinct * rows)
            elif n_distinct > 0:
                col.distinct = int(n_distinct)
            mcv = _parse_pg_array(row.mcv)
            freqs = [float(f) for f in _parse_pg_array(row.mcf)]
            caster = _caster(col) if col.kind in ("numeric", "temporal") else (lambda v: v)
            if mcv and len(mcv) == len(freqs):
                col.values = [[_to_python(caster(v)), f] for v, f in zip(mcv, freqs, strict=False)]
                col.values_complete = bool(col.distinct and len(mcv) >= col.distinct)
            hist = _parse_pg_array(row.hist)
            if col.kind in ("numeric", "temporal"):
                bounds = [caster(v) for v in hist + mcv]
                bounds = [b for b in bounds if b is not None]
                if bounds:
                    col.min, col.max = _to_python(min(bounds)), _to_python(max(bounds))
        return True

    def sample_sql(self, relation, rows, total, seed):
        if total is None or total <= rows:
            return super().sample_sql(relation, rows, total, seed)
        if self.dialect in ("postgresql", "postgres") and not relation.startswith("("):
            pct = _percent(rows, total)
            return (
                f"SELECT * FROM {relation} TABLESAMPLE SYSTEM ({pct:.4f}) REPEATABLE ({seed}) LIMIT {rows}"
            ), True
        if self.dialect == "sqlite" and not relation.startswith("("):
            # Deterministic hash of rowid rather than ORDER BY RANDOM(), which
            # sorts the whole table and differs on every run. Reducing modulo
            # a 31-bit prime before the multiply keeps the product below
            # 2**63, past which SQLite switches to REAL and % stops hashing,
            # e.g. for epoch-millisecond keys.
            modulus = max(1, math.ceil(total / rows))
            return (
                f"SELECT * FROM {relation} WHERE "
                f"((((abs(rowid) % 2147483647) * 48271 + {seed}) % 2147483647) % {modulus}) = 0 "
                f"LIMIT {rows}"
            ), True
        return super().sample_sql(relation, rows, total, seed)


def _parse_pg_array(text: str | None) -> list[str]:
    """Parse the text form of a Postgres array, e.g. ``{a,"b c",NULL}``."""
    if not isinstance(text, str) or text in ("", "{}"):
        return []
    text = text.strip()
    if text.startswith("{") and text.endswith("}"):
        text = text[1:-1]
    values, current, quoted, escape, was_quoted = [], [], False, False, False
    for ch in text:
        if escape:
            current.append(ch)
            escape = False
        elif ch == "\\":
            escape = True
        elif ch == '"':
            quoted = not quoted
            was_quoted = True
        elif ch == "," and not quoted:
            value = "".join(current)
            values.append(None if value == "NULL" and not was_quoted else value)
            current, was_quoted = [], False
        else:
            current.append(ch)
    value = "".join(current)
    values.append(None if value == "NULL" and not was_quoted else value)
    return [v for v in values if v is not None]


#: Snowflake's internal type names, as cursor metadata reports them, mapped
#: to SQL type names the profiler classifies.
_SNOWFLAKE_TYPES = {"FIXED": "NUMBER", "REAL": "FLOAT", "TEXT": "VARCHAR"}


class SnowflakeStatsAdapter(StatsAdapter):

    # Snowflake answers COUNT(*), COUNT(col), MIN and MAX on base tables from
    # micro-partition metadata, so these never consume warehouse time.
    metadata_count = True

    exact_metadata_ranges = True

    def columns(self, table, relation, timeout):
        # A LIMIT 0 result carries names only, and without types no column
        # would get a range. describe() compiles the query without running it.
        from snowflake.connector.constants import (  # type: ignore[import-not-found]
            FIELD_ID_TO_NAME,
        )
        cursor = self.source._conn.cursor()
        try:
            meta = cursor.describe(f"SELECT * FROM {relation}")
        except Exception as e:
            log_debug(f"[table_stats] describe failed for {table!r}: {e}")
            return super().columns(table, relation, timeout)
        finally:
            cursor.close()
        columns = []
        for col in meta:
            name = FIELD_ID_TO_NAME.get(col.type_code)
            columns.append((col.name, _SNOWFLAKE_TYPES.get(name, name)))
        return columns

    def identity(self):
        src = self.source
        if not getattr(src, "account", None):
            return None
        # Stats computed under one role must not be served to another.
        conn = getattr(src, "_conn", None)
        conn_kwargs = getattr(src, "conn_kwargs", None) or {}
        user = getattr(src, "user", None) or getattr(conn, "user", None)
        role = getattr(conn, "role", None) or conn_kwargs.get("role")
        parts = [src.account, user, role, getattr(src, "database", None), getattr(src, "schema", None)]
        return "snowflake:" + "/".join(str(p) for p in parts)

    def execute(self, sql, params=None, timeout=None):
        # The source's shared cursor would interleave with user queries, and
        # a cursor-level timeout cancels the query server-side.
        cursor = self.source._conn.cursor()
        kwargs = {"timeout": max(1, math.ceil(timeout))} if timeout else {}
        start = time.monotonic()
        try:
            if params:
                cursor.execute(sql, params, **kwargs)
            else:
                cursor.execute(sql, **kwargs)
            return cursor.fetch_pandas_all()
        except Exception as e:
            if timeout and time.monotonic() - start >= timeout:
                raise StatementTimeout(f"statement exceeded {timeout:g}s") from e
            raise
        finally:
            cursor.close()

    def metadata_stats(self, table, columns, rows, timeout):
        if not self.bare_name(table):
            return False
        relation = self.relation(table)
        exprs = []
        for i, col in enumerate(columns):
            q = quote_identifier(col.name, self.dialect)
            exprs.append(f"COUNT({q}) AS N{i}")
            if col.kind in ("numeric", "temporal"):
                exprs += [f"MIN({q}) AS LO{i}", f"MAX({q}) AS HI{i}"]
        try:
            df = self.execute(f"SELECT COUNT(*) AS N, {', '.join(exprs)} FROM {relation}", None, timeout)
        except Exception:
            return False
        row = {str(k).upper(): df[k].iloc[0] for k in df.columns}
        total = int(row["N"])
        for i, col in enumerate(columns):
            if total:
                col.nulls = 1 - int(row[f"N{i}"]) / total
            if col.kind in ("numeric", "temporal"):
                col.min, col.max = _to_python(row.get(f"LO{i}")), _to_python(row.get(f"HI{i}"))
        return True

    def sample_sql(self, relation, rows, total, seed):
        if total is None or total <= rows or relation.startswith("("):
            return super().sample_sql(relation, rows, total, seed)
        pct = _percent(rows, total)
        return f"SELECT * FROM {relation} SAMPLE SYSTEM ({pct:.4f}) SEED ({seed}) LIMIT {rows}", True



class BigQueryStatsAdapter(StatsAdapter):

    # An unfiltered COUNT(*) on a BigQuery table bills zero bytes.
    metadata_count = True

    def __init__(self, source, max_bytes_billed: int | None = None):
        super().__init__(source)
        self.max_bytes_billed = max_bytes_billed

    # LIMIT does not reduce the bytes BigQuery bills.
    limit_scans_table = True

    def identity(self):
        project = getattr(self.source, "project_id", None)
        if not project:
            return None
        principal = getattr(getattr(self.source, "_credentials", None), "service_account_email", None)
        return f"bigquery:{project}" + (f"/{principal}" if principal else "")

    def _render(self, table: str, definition: str, template: str | None) -> str | Exception | None:
        from ..sources.bigquery import BigQuerySource
        getter = getattr(self.source.get_sql_expr, "__func__", None)
        return definition if getter is BigQuerySource.get_sql_expr else None

    def _table(self, table: str):
        """
        The BigQuery table object for a bare table name. `get_metadata` would
        list every dataset and table to answer the same question.
        """
        if not (name := self.bare_name(table)):
            return None
        try:
            return self.source._get_table(name.replace("`", ""))
        except Exception:
            return None

    def modified(self, table):
        bq_table = self._table(table)
        return str(bq_table.modified) if bq_table is not None and bq_table.modified else None

    def columns(self, table, relation, timeout):
        from google.cloud import bigquery  # type: ignore[import-not-found]

        # A LIMIT 0 result carries no SQL types. Tables have a schema; any
        # other expression gets one from a dry run, which bills nothing.
        if (bq_table := self._table(table)) is not None and bq_table.schema:
            fields = bq_table.schema
        else:
            try:
                job = self.source._sql_client.query(
                    f"SELECT * FROM {relation}",
                    job_config=bigquery.QueryJobConfig(dry_run=True, use_query_cache=False),
                )
                fields = job.schema
            except Exception as e:
                log_debug(f"[table_stats] dry run failed for {table!r}: {e}")
                return super().columns(table, relation, timeout)
        return [(field.name, _bigquery_type(field)) for field in fields]

    def execute(self, sql, params=None, timeout=None):
        from google.cloud import bigquery  # type: ignore[import-not-found]

        # Built here rather than by source.execute, which replaces any
        # job_config when it binds parameters and would drop the caps.
        config = self.source._build_query_config(params) if params else bigquery.QueryJobConfig()
        if self.max_bytes_billed:
            config.maximum_bytes_billed = int(self.max_bytes_billed)
        if timeout:
            config.job_timeout_ms = max(1, int(timeout * 1000))
        start = time.monotonic()
        try:
            return self.source.execute(sql, None, job_config=config)
        except Exception as e:
            if timeout and time.monotonic() - start >= timeout:
                raise StatementTimeout(f"statement exceeded {timeout:g}s") from e
            raise

    def row_estimate(self, table):
        bq_table = self._table(table)
        return int(bq_table.num_rows) if bq_table is not None and bq_table.num_rows is not None else None

    def sample_sql(self, relation, rows, total, seed):
        if total is None or total <= rows:
            return super().sample_sql(relation, rows, total, seed)
        if relation.startswith("("):
            # TABLESAMPLE only applies to tables, and anything else bills a
            # scan of the whole expression.
            return None, False
        pct = _percent(rows, total)
        # BigQuery cannot seed TABLESAMPLE; the persisted cache is what keeps
        # the rendered context stable across runs.
        return f"SELECT * FROM {relation} TABLESAMPLE SYSTEM ({pct:.4f} PERCENT) LIMIT {rows}", True



def _bigquery_type(field) -> str:
    if field.field_type in ("RECORD", "STRUCT"):
        sql_type = "STRUCT"
    else:
        sql_type = field.field_type
    return f"ARRAY<{sql_type}>" if field.mode == "REPEATED" else sql_type


#: Adapter factories by source class name, called with the source and the
#: bytes a BigQuery-like engine may bill. Matched by name so a source class
#: is never imported, and with it its driver, to profile another source.
_ADAPTERS: dict[str, Callable[[Source, int | None], StatsAdapter]] = {}


def register_stats_adapter(source_type: str, factory: Callable[[Source, int | None], StatsAdapter]) -> None:
    """Profile sources of the class named ``source_type``, or of a subclass, with ``factory(source, max_bytes_billed)``."""
    _ADAPTERS[source_type] = factory


register_stats_adapter("SnowflakeSource", lambda source, _max_bytes: SnowflakeStatsAdapter(source))
register_stats_adapter("BigQuerySource", BigQueryStatsAdapter)


def get_adapter(source: Source, max_bytes_billed: int | None = None) -> StatsAdapter:
    from ..sources.duckdb import DuckDBSource
    if isinstance(source, DuckDBSource):
        return DuckDBStatsAdapter(source)
    for cls in type(source).__mro__:
        if (factory := _ADAPTERS.get(cls.__name__)) is not None:
            return factory(source, max_bytes_billed)
    if hasattr(source, "_engine") and hasattr(source, "_url"):
        return SQLAlchemyStatsAdapter(source)
    return StatsAdapter(source)


#: Statements of engines that cannot be interrupted from inside run in
#: these pools so the profiler can give up on them. An abandoned statement
#: keeps its thread, so each database gets its own pool and one slow
#: database cannot starve the others.
_EXECUTORS: dict[str, ThreadPoolExecutor] = {}
_EXECUTORS_LOCK = threading.Lock()


def _executor(key: str) -> ThreadPoolExecutor:
    with _EXECUTORS_LOCK:
        if (pool := _EXECUTORS.get(key)) is None:
            pool = _EXECUTORS[key] = ThreadPoolExecutor(max_workers=4, thread_name_prefix="lumen-table-stats-sql")
        return pool


def _run_abandonable(fn, timeout: float | None, pool: str = "default"):
    """
    Run `fn` in a worker and stop waiting after `timeout` seconds. The deadline
    covers time spent queued behind statements abandoned earlier, and a
    statement that never started is cancelled rather than run late.
    """
    if not timeout:
        return fn()
    deadline = time.monotonic() + timeout
    started = threading.Event()

    def run():
        started.set()
        return fn()

    future = _executor(pool).submit(run)
    try:
        if not started.wait(timeout):
            raise FutureTimeout
        return future.result(timeout=max(0.0, deadline - time.monotonic()))
    except FutureTimeout as e:
        future.cancel()
        raise StatementTimeout(f"statement exceeded {timeout:g}s") from e


def _run_interruptible(fn, timeout: float | None, interrupt):
    """Run `fn` in this thread and call `interrupt` from a timer once `timeout` passes."""
    if not timeout:
        return fn()
    fired = threading.Event()

    def fire():
        fired.set()
        try:
            interrupt()
        except Exception:
            pass

    timer = threading.Timer(timeout, fire)
    timer.daemon = True
    timer.start()
    try:
        return fn()
    except Exception as e:
        if fired.is_set():
            raise StatementTimeout(f"statement exceeded {timeout:g}s") from e
        raise
    finally:
        timer.cancel()


def _is_pg_timeout(error: Exception) -> bool:
    orig = getattr(error, "orig", error)
    return (getattr(orig, "pgcode", None) or getattr(orig, "sqlstate", None)) == "57014"


# ---------------------------------------------------------------------------
# Profiler
# ---------------------------------------------------------------------------

class _Budget:
    """Wall time spent profiling one database, accumulated across tables."""

    def __init__(self, seconds: float | None):
        self.seconds = seconds
        self.spent = 0.0
        self.created = time.monotonic()
        self._local = threading.local()

    def __enter__(self):
        self._local.start = time.monotonic()
        return self

    def __exit__(self, *exc):
        self.spent += time.monotonic() - self._local.start
        self._local.start = None

    def remaining(self) -> float | None:
        if self.seconds is None:
            return None
        start = getattr(self._local, "start", None)
        running = 0 if start is None else time.monotonic() - start
        return self.seconds - self.spent - running

    def timeout(self, statement_timeout: float | None) -> float | None:
        remaining = self.remaining()
        if remaining is not None and remaining <= 0:
            raise StatsBudgetExceeded("statistics budget exhausted")
        if remaining is None:
            return statement_timeout
        return remaining if statement_timeout is None else min(remaining, statement_timeout)


def _signature(columns: list[tuple[str, str | None]]) -> str:
    return hashlib.sha1(json.dumps(columns, default=str).encode()).hexdigest()


class TableProfiler(param.Parameterized):
    """
    Computes `TableStats` for one table with the tiered strategy described in
    the module docstring.
    """

    exact_row_limit = param.Integer(default=1_000_000, bounds=(0, None), doc="""
        Tables with at most this many rows get exact statistics from one
        aggregate pass; larger tables are sampled.""")

    sample_rows = param.Integer(default=10_000, bounds=(1, None), doc="""
        Rows drawn by the engine-side sample for tables above
        `exact_row_limit`, and the source of example values.""")

    group_by_row_limit = param.Integer(default=10_000_000, bounds=(0, None), doc="""
        On local engines, largest table for which exact value counts of
        low-cardinality columns are computed after sampling.""")

    enum_limit = param.Integer(default=24, bounds=(1, None), doc="""
        Columns with at most this many distinct values list their values.""")

    top_values = param.Integer(default=12, bounds=(1, None), doc="""
        Values listed for an enumerated column.""")

    statement_timeout = param.Number(default=30, allow_None=True, doc="""
        Seconds any single statistics query may run.""")

    seed = param.Integer(default=42, doc="Seed for engine-side sampling.")

    max_bytes_billed = param.Integer(default=10 * 1024**3, allow_None=True, doc="""
        Per-query cap on bytes billed for BigQuery statistics queries.""")

    def profile(
        self, source: Source, table: str, budget: _Budget | None = None, adapter: StatsAdapter | None = None
    ) -> TableStats:
        """
        Profile `table` of `source`, through `adapter` when given, e.g. one
        pinned to the definition and parameters the result is cached under.
        """
        budget = budget or _Budget(None)
        with budget:
            return self._profile(source, table, budget, adapter)

    def _profile(self, source: Source, table: str, budget: _Budget, adapter: StatsAdapter | None = None) -> TableStats:
        adapter = adapter or get_adapter(source, self.max_bytes_billed)
        stats = TableStats(table=table, computed_at=time.time())
        relation = adapter.relation(table)
        params = adapter.params(table)
        try:
            # Names and types are cheap and still rendered once the budget is spent.
            columns = adapter.columns(table, relation, self.statement_timeout)
        except Exception as e:
            log_debug(f"[table_stats] could not describe {table!r}: {e}")
            return stats
        stats.signature = _signature(columns)
        pk, fks = adapter.keys(table)
        stats.columns = [
            ColumnStats(
                name=name, type=sql_type, kind=column_kind(sql_type),
                primary_key=name in pk, references=fks.get(name),
            ) for name, sql_type in columns
        ]
        try:
            self._compute(adapter, stats, relation, params, budget)
        except (StatsBudgetExceeded, StatementTimeout) as e:
            log_debug(f"[table_stats] {table!r} limited to {stats.method}: {e}")
        except Exception as e:
            log_debug(f"[table_stats] statistics failed for {table!r}: {type(e).__name__}: {e}")
        return stats

    def _compute(self, adapter, stats, relation, params, budget):
        rows = self._row_count(adapter, stats, relation, params, budget)
        if stats.rows_exact and rows <= self.exact_row_limit:
            try:
                # Only for example values. Where LIMIT bills a full scan, a
                # real sample is cheaper than the first rows.
                sample = self._sample(adapter, stats, relation, params, budget, rows if adapter.limit_scans_table else None)
            except (StatsBudgetExceeded, StatementTimeout):
                raise
            except Exception as e:
                log_debug(f"[table_stats] no example rows for {stats.table!r}: {e}")
                sample = None
            self._exact(adapter, stats, relation, params, budget, sample)
            return
        if adapter.metadata_stats(stats.table, stats.columns, stats.rows, budget.timeout(self.statement_timeout)):
            stats.method = ESTIMATED
            # Only a claim about the ranges metadata actually supplied;
            # anything filled from the sample later is not exact.
            ranged = [c for c in stats.columns if c.kind in ("numeric", "temporal")]
            stats.ranges_exact = adapter.exact_metadata_ranges and bool(ranged) and all(
                c.min is not None and c.max is not None for c in ranged
            )
        sample = self._sample(adapter, stats, relation, params, budget, rows)
        if sample is None:
            return
        self._from_sample(stats, sample)
        if stats.method != ESTIMATED:
            stats.method = SAMPLED
        if adapter.local and stats.rows is not None and stats.rows <= self.group_by_row_limit:
            self._value_counts(adapter, stats, relation, params, budget)

    def _row_count(self, adapter, stats, relation, params, budget) -> int:
        """
        Set `stats.rows` and return it, or a lower bound when the table is
        larger than `exact_row_limit` and the engine offers no estimate.
        """
        if (exact := adapter.exact_row_count(stats.table)) is not None:
            stats.rows, stats.rows_exact = exact, True
            return exact
        if adapter.metadata_count and adapter.bare_name(stats.table):
            df = adapter.execute(f"SELECT COUNT(*) AS n FROM {relation}", params, budget.timeout(self.statement_timeout))
            stats.rows, stats.rows_exact = int(df.iloc[0, 0]), True
            return stats.rows
        estimate = adapter.row_estimate(stats.table)
        if estimate is not None and estimate > self.exact_row_limit:
            stats.rows, stats.rows_exact = estimate, False
            return estimate
        # Bounded so a huge table costs at most exact_row_limit rows of scan.
        limit = self.exact_row_limit + 1
        bounded = adapter.limit(f"SELECT 1 AS one FROM {relation}", limit)
        df = adapter.execute(
            f"SELECT COUNT(*) AS n FROM ({bounded}) {adapter.alias('lumen_c')}",
            params, budget.timeout(self.statement_timeout),
        )
        count = int(df.iloc[0, 0])
        if count < limit:
            stats.rows, stats.rows_exact = count, True
            return count
        if estimate is None and adapter.local:
            try:
                df = adapter.execute(f"SELECT COUNT(*) AS n FROM {relation}", params, budget.timeout(self.statement_timeout))
                stats.rows, stats.rows_exact = int(df.iloc[0, 0]), True
                return stats.rows
            except StatementTimeout:
                pass
        stats.rows, stats.rows_exact = estimate, False
        if estimate is None:
            stats.rows_at_least = self.exact_row_limit
            return limit
        return estimate

    def _sample(self, adapter, stats, relation, params, budget, total: int | None) -> pd.DataFrame | None:
        sql, random = adapter.sample_sql(relation, self.sample_rows, total, self.seed)
        if sql is None:
            return None
        first_rows = adapter.limit(f"SELECT * FROM {relation}", self.sample_rows)
        try:
            df = adapter.execute(sql, params, budget.timeout(self.statement_timeout))
        except (StatsBudgetExceeded, StatementTimeout):
            raise
        except Exception as e:
            if not random or adapter.limit_scans_table:
                raise
            log_debug(f"[table_stats] sampling failed for {stats.table!r}, reading first rows: {e}")
            df, random = adapter.execute(first_rows, params, budget.timeout(self.statement_timeout)), False
        if random and df is not None and df.empty and (total or 0) > 0 and not adapter.limit_scans_table:
            # Block sampling can miss every block of a small or skewed table.
            df, random = adapter.execute(first_rows, params, budget.timeout(self.statement_timeout)), False
        if df is None:
            return None
        stats.sample_size = len(df)
        # Fewer rows than requested means the read covered the whole table.
        stats.sample_random = random or len(df) < self.sample_rows
        for col in stats.columns:
            # SQLite columns may be declared without a type, and generic
            # adapters report none at all.
            if col.type in (None, "", "NULL") and col.name in df.columns:
                col.type, col.kind = _kind_from_series(df[col.name])
        return df

    def _exact(self, adapter, stats, relation, params, budget, sample):
        # Aliases must be valid unquoted identifiers everywhere, so no
        # leading underscores (Oracle).
        groups = []
        for i, col in enumerate(stats.columns):
            q = quote_identifier(col.name, adapter.dialect)
            exprs = [f"COUNT({q}) AS lumen_c{i}"]
            if col.kind != "other":
                exprs.append(f"COUNT(DISTINCT {q}) AS lumen_d{i}")
            if col.kind in ("numeric", "temporal"):
                exprs += [f"MIN({q}) AS lumen_lo{i}", f"MAX({q}) AS lumen_hi{i}"]
            groups.append(exprs)

        def aggregate(exprs):
            df = adapter.execute(
                f"SELECT {', '.join(['COUNT(*) AS lumen_n', *exprs])} FROM {relation}",
                params, budget.timeout(self.statement_timeout),
            )
            # Per column, since a row-wise iloc upcasts mixed dtypes to float.
            return {str(k).lower(): df[k].iloc[0] for k in df.columns}

        # Chunked so very wide tables stay under engine limits on select-list size.
        row: dict[str, Any] = {}
        chunk: list[list[str]] = []
        for group in [*groups, None]:
            if group is not None and sum(map(len, chunk)) + len(group) <= 240:
                chunk.append(group)
                continue
            if chunk:
                try:
                    row.update(aggregate([e for g in chunk for e in g]))
                except (StatsBudgetExceeded, StatementTimeout):
                    raise
                except Exception as e:
                    # One column the engine cannot aggregate, such as a CLOB
                    # or a Postgres range, fails the statement. Retrying per
                    # column limits the loss to that column, keeping its plain
                    # COUNT where DISTINCT or MIN/MAX are what failed.
                    log_debug(f"[table_stats] aggregates failed for {stats.table!r}, retrying per column: {e}")
                    for g in chunk:
                        for attempt in (g, g[:1]) if len(g) > 1 else (g,):
                            try:
                                row.update(aggregate(attempt))
                                break
                            except (StatsBudgetExceeded, StatementTimeout):
                                raise
                            except Exception:
                                continue
            chunk = [group] if group is not None else []
        if "lumen_n" not in row:
            row.update(aggregate([]))
        total = int(row["lumen_n"])
        stats.rows, stats.rows_exact, stats.rows_at_least = total, True, None
        for i, col in enumerate(stats.columns):
            if f"lumen_c{i}" not in row:
                continue
            nonnull = int(row[f"lumen_c{i}"])
            col.nulls = (1 - nonnull / total) if total else 0.0
            if f"lumen_d{i}" in row and row[f"lumen_d{i}"] is not None:
                col.distinct = int(row[f"lumen_d{i}"])
            if col.kind in ("numeric", "temporal"):
                col.min, col.max = _to_python(row.get(f"lumen_lo{i}")), _to_python(row.get(f"lumen_hi{i}"))
        stats.method, stats.ranges_exact, stats.sample_size = EXACT, True, None
        if sample is not None:
            self._examples(stats, sample)
        self._value_counts(adapter, stats, relation, params, budget)

    def _is_candidate(self, col: ColumnStats) -> bool:
        return (
            col.kind in ("string", "boolean")
            and col.distinct is not None
            and 0 < col.distinct <= self.enum_limit
        )

    def _value_counts(self, adapter, stats, relation, params, budget):
        for col in stats.columns:
            if not self._is_candidate(col):
                continue
            q = quote_identifier(col.name, adapter.dialect)
            sql = adapter.limit(
                f"SELECT {q} AS v, COUNT(*) AS n FROM {relation} WHERE {q} IS NOT NULL "
                f"GROUP BY {q} ORDER BY n DESC, v", self.top_values,
            )
            try:
                df = adapter.execute(sql, params, budget.timeout(self.statement_timeout))
            except (StatsBudgetExceeded, StatementTimeout):
                raise
            except Exception as e:
                log_debug(f"[table_stats] value counts failed for {col.name!r}: {e}")
                continue
            col.values = [[_to_python(v), int(n)] for v, n in zip(df.iloc[:, 0], df.iloc[:, 1], strict=False)]
            # Fewer rows than the LIMIT means GROUP BY returned every value.
            col.values_complete = len(col.values) < self.top_values or (
                stats.method == EXACT and len(col.values) >= (col.distinct or 0)
            )
            if col.values_complete:
                col.distinct = len(col.values)
            col.examples = None

    def _examples(self, stats: TableStats, sample: pd.DataFrame):
        for col in stats.columns:
            if col.kind != "string" or col.name not in sample.columns or self._is_candidate(col):
                continue
            series = sample[col.name].dropna()
            if series.empty:
                continue
            try:
                counts = series.astype(str).value_counts()
            except Exception:
                continue
            # Most frequent first, ties broken by value, so the pick is stable.
            ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
            col.examples = [value for value, _ in ordered[:3]]

    def _from_sample(self, stats: TableStats, sample: pd.DataFrame):
        n = len(sample)
        for col in stats.columns:
            if col.name not in sample.columns:
                continue
            series = sample[col.name]
            nonnull = series.dropna()
            if col.nulls is None and n:
                col.nulls = 1 - len(nonnull) / n
            if col.kind == "other" or nonnull.empty:
                continue
            try:
                distinct = int(nonnull.astype(str).nunique()) if nonnull.dtype == object else int(nonnull.nunique())
            except Exception:
                continue
            if col.distinct is None:
                col.distinct = distinct
            if col.kind in ("numeric", "temporal") and col.min is None:
                try:
                    col.min, col.max = _to_python(nonnull.min()), _to_python(nonnull.max())
                except Exception:
                    pass
            if col.values is None and col.kind in ("string", "boolean") and distinct <= self.enum_limit:
                counts = nonnull.value_counts()
                ordered = sorted(
                    ((_to_python(v), int(c)) for v, c in counts.items()),
                    key=lambda kv: (-kv[1], str(kv[0])),
                )[:self.top_values]
                col.values = [[v, round(c / n, 4)] for v, c in ordered]
                col.values_complete = False
        self._examples(stats, sample)


# ---------------------------------------------------------------------------
# Inferred joins
# ---------------------------------------------------------------------------

#: Share of a column's sampled distinct values that must appear in the
#: target column before a join is inferred.
INFER_MIN_CONTAINMENT = 0.9
#: Distinct values of the referencing column checked against the target.
INFER_SAMPLE_VALUES = 200
#: Candidate joins validated per call, so a wide catalog stays
#: affordable. Candidates by value are only probed on local engines, where
#: a probe is a cheap query rather than a billed scan.
INFER_MAX_CANDIDATES = 40
INFER_MAX_VALUE_CANDIDATES = 200

_KEY_SUFFIX_RE = re.compile(r"^(.+?)_?(?:id|key|code|no|num|nr)$")
_INTEGER_TYPE_RE = re.compile(r"INT|SERIAL|NUMBER\(\d+,\s*0\)|NUMBER$", re.IGNORECASE)
_TABLE_EXT_RE = re.compile(r"\.(?:csv|tsv|parquet|pq|json|jsonl|ndjson|xlsx?|arrow|feather)$", re.IGNORECASE)


@dataclass(frozen=True)
class InferredReference:
    """A join found by `infer_references`: `table.column` references `target.target_column`."""

    table: str
    column: str
    target: str
    target_column: str
    containment: float


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _singular(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("ses", "xes", "ches", "shes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 2:
        return word[:-1]
    return word


def _table_words(table: str) -> set[str]:
    """Names a column may use for `table`: ``order_items`` gives ``order_items``, ``order_item`` and ``item``."""
    base = _norm(_TABLE_EXT_RE.sub("", table.rsplit("/", 1)[-1]).split(".")[-1])
    words = {base, _singular(base)}
    if "_" in base:
        last = base.rsplit("_", 1)[-1]
        words |= {last, _singular(last)}
    return {w for w in words if w}


def _stem(column: str) -> str | None:
    """The thing a key column names, ``customer`` for ``customer_id`` or ``CustomerID``."""
    match = _KEY_SUFFIX_RE.match(_norm(column))
    return match.group(1).rstrip("_") if match else None


def _join_kind(col: ColumnStats) -> str | None:
    if col.kind == "string":
        return "string"
    if col.kind == "numeric" and col.type and _INTEGER_TYPE_RE.search(col.type):
        return "integer"
    if col.kind == "numeric" and col.type is None and isinstance(col.min, int) and isinstance(col.max, int):
        return "integer"
    return None


def _unique(stats: TableStats, col: ColumnStats) -> bool | None:
    """Whether `col` holds no value twice, from the statistics; None when they cannot tell."""
    if col.primary_key:
        return True
    if stats.method == EXACT and col.distinct is not None and stats.rows is not None:
        present = stats.rows - round((col.nulls or 0) * stats.rows)
        return col.distinct >= present
    if col.distinct is not None and stats.sample_size and col.distinct < 0.5 * stats.sample_size * (1 - (col.nulls or 0)):
        # Values repeat within the sample, so they repeat in the table.
        return False
    return None


def _candidates(stats: dict[str, TableStats]) -> list[tuple[str, ColumnStats, str, ColumnStats, bool]]:
    """
    Name-based join candidates ``(table, column, target, target_column,
    names_target)``, where `names_target` is whether the column names the
    target table (``customer_id`` and ``customers``).
    """
    found = []
    for table, tstats in stats.items():
        for col in tstats.columns:
            kind = _join_kind(col)
            name = _norm(col.name)
            # A table's own id names no other table; matching it by value
            # would join every dense 1..N integer column.
            if kind is None or name == "id" or (col.references and not col.references_inferred):
                continue
            if col.nulls is not None and col.nulls >= 1:
                continue
            stem = _stem(col.name)
            suffix = name[len(stem):].strip("_") if stem else None
            for target, ustats in stats.items():
                if target == table:
                    continue
                words = _table_words(target)
                names_target = bool(({stem, name} - {None}) & words)
                for tcol in ustats.columns:
                    tname = _norm(tcol.name)
                    if _join_kind(tcol) != kind or _unique(ustats, tcol) is False:
                        continue
                    same = tname == name
                    to_id = names_target and (tname in ("id", suffix) or (tcol.primary_key and _stem(tcol.name) in (None, stem)))
                    if same or to_id:
                        found.append((table, col, target, tcol, names_target))
    # Columns that name their target first, then by name, so the cap keeps the likeliest.
    found.sort(key=lambda c: (not c[4], c[0], c[1].name, c[2], c[3].name))
    return found


def _known_values(col: ColumnStats) -> list[str]:
    values = [v for v, _ in col.values or ()] or list(col.examples or ())
    return sorted({str(v) for v in values if v is not None})


def _value_candidates(
    stats: dict[str, TableStats], named: set[tuple[str, str, str, str]],
) -> list[tuple[str, ColumnStats, str, ColumnStats, list[str]]]:
    """
    Text columns whose names say nothing about a join, e.g. ``origin`` and
    ``faa``, paired with the text columns of other tables that may be keys,
    with the values the statistics list for the column, which the target
    must all hold before the join is checked.
    """
    found = []
    for table, tstats in stats.items():
        for col in tstats.columns:
            if col.kind != "string" or (col.references and not col.references_inferred):
                continue
            known = _known_values(col)
            if len(known) < 2 or _unique(tstats, col):
                continue
            for target, ustats in stats.items():
                if target == table:
                    continue
                for tcol in ustats.columns:
                    if (
                        tcol.kind == "string" and _unique(ustats, tcol) is not False
                        and (table, col.name, target, tcol.name) not in named
                        and not (tcol.values_complete and not set(known) <= set(_known_values(tcol)))
                    ):
                        found.append((table, col, target, tcol, known))
    # Targets known to be keys first.
    found.sort(key=lambda c: (_unique(stats[c[2]], c[3]) is not True, c[0], c[1].name, c[2], c[3].name))
    return found


def _plausible(col: ColumnStats, tstats: TableStats, tcol: ColumnStats, ustats: TableStats) -> bool:
    """Whether the statistics leave `col` referencing `tcol` possible."""
    exact_target = ustats.method == EXACT or ustats.ranges_exact
    if (
        exact_target and _join_kind(col) == "integer"
        and None not in (col.min, col.max, tcol.min, tcol.max)
    ):
        try:
            if col.min < tcol.min or col.max > tcol.max:
                return False
        except TypeError:
            pass
    if (
        exact_target and col.distinct is not None and tcol.distinct is not None
        and tstats.method == EXACT and col.distinct > tcol.distinct
    ):
        return False
    if col.values and col.values_complete and tcol.values and tcol.values_complete:
        source = {str(v) for v, _ in col.values if v is not None}
        target = {str(v) for v, _ in tcol.values if v is not None}
        return not source or len(source & target) / len(source) >= INFER_MIN_CONTAINMENT
    return True


def _containment(adapter: StatsAdapter, source: tuple[str, str], target: tuple[str, str], timeout) -> float | None:
    """
    The share of up to `INFER_SAMPLE_VALUES` distinct values of `source`
    found in `target`, each a ``(table, column)``, read by joining them;
    None when no value was sampled.
    """
    (table, column), (ttable, tcolumn) = source, target
    q, tq = quote_identifier(column, adapter.dialect), quote_identifier(tcolumn, adapter.dialect)
    sample = adapter.limit(
        f"SELECT DISTINCT {q} AS v FROM {adapter.relation(table)} WHERE {q} IS NOT NULL", INFER_SAMPLE_VALUES,
    )
    sql = (
        f"SELECT COUNT(*) AS n, COUNT(u.v) AS hits FROM ({sample}) {adapter.alias('s')} "
        f"LEFT JOIN (SELECT DISTINCT {tq} AS v FROM {adapter.relation(ttable)}) {adapter.alias('u')} ON s.v = u.v"
    )
    df = adapter.execute(sql, None, timeout)
    n, hits = int(df.iloc[0, 0] or 0), int(df.iloc[0, 1] or 0)
    return hits / n if n else None


def _holds_all(adapter: StatsAdapter, target: tuple[str, str], values: list[str], timeout) -> bool:
    """Whether the ``(table, column)`` `target` holds every one of `values`."""
    table, column = target
    q = quote_identifier(column, adapter.dialect)
    listed = ", ".join(exp.Literal.string(v).sql(dialect=adapter.dialect) for v in values)
    df = adapter.execute(
        f"SELECT COUNT(DISTINCT {q}) AS n FROM {adapter.relation(table)} WHERE {q} IN ({listed})", None, timeout,
    )
    return int(df.iloc[0, 0] or 0) == len(values)


def _is_unique(adapter: StatsAdapter, table: str, column: str, timeout) -> bool:
    q = quote_identifier(column, adapter.dialect)
    df = adapter.execute(
        f"SELECT COUNT({q}) AS n, COUNT(DISTINCT {q}) AS d FROM {adapter.relation(table)}", None, timeout,
    )
    return int(df.iloc[0, 0] or 0) == int(df.iloc[0, 1] or 0)


def infer_references(
    adapter: StatsAdapter, stats: dict[str, TableStats], *, timeout: float | None = None,
    checked: dict[tuple, Any] | None = None, budget: _Budget | None = None,
) -> list[InferredReference]:
    """
    Joins between the tables in `stats` that no foreign key declares,
    proposed by column name, or for text columns by the values their
    statistics list all appearing in the target, and kept only when the
    target column is unique and at least `INFER_MIN_CONTAINMENT` of the
    column's sampled distinct values join to it. Each accepted join is
    written to the column's `references`, with `references_inferred` set;
    declared references are never replaced, and an inferred reference that
    no longer holds, or whose target is not in `stats`, is cleared.
    `checked` caches query results across calls, keyed by the tables'
    fingerprints.
    """
    checked = {} if checked is None else checked
    budget = budget or _Budget(None)

    def version(table: str) -> tuple:
        return (table, stats[table].fingerprint, stats[table].computed_at)

    def cached(key, check, *args):
        if key not in checked:
            try:
                with budget:
                    checked[key] = check(adapter, *args, budget.timeout(timeout))
            except (StatsBudgetExceeded, StatementTimeout):
                raise
            except Exception as e:
                log_debug(f"[table_stats] join check {key!r} failed: {type(e).__name__}: {e}")
                checked[key] = None
        return checked[key]

    usable = {t: s for t, s in stats.items() if s.columns and adapter.params(t) is None}
    best: dict[tuple[str, str], tuple[tuple, InferredReference]] = {}
    evaluated: set[tuple[str, str]] = set()
    complete = True
    named = _candidates(usable)[:INFER_MAX_CANDIDATES]
    pairs = {(t, c.name, u, d.name) for t, c, u, d, _ in named}
    candidates = [(*c, None) for c in named]
    if adapter.local:
        candidates += [
            (table, col, target, tcol, False, known)
            for table, col, target, tcol, known in _value_candidates(usable, pairs)[:INFER_MAX_VALUE_CANDIDATES]
        ]
    try:
        for table, col, target, tcol, names_target, known in candidates:
            evaluated.add((table, col.name))
            tstats, ustats = usable[table], usable[target]
            if _unique(tstats, col) and not names_target:
                # Two keys of the same name, e.g. two tables' own ``code``.
                continue
            if not _plausible(col, tstats, tcol, ustats):
                continue
            if known is not None and not cached(
                ("holds", version(target), tcol.name, tuple(known)),
                _holds_all, (target, tcol.name), known,
            ):
                continue
            unique = _unique(ustats, tcol)
            if unique is None:
                unique = cached(("unique", version(target), tcol.name), _is_unique, target, tcol.name)
            if not unique:
                continue
            share = cached(
                ("contained", version(table), col.name, version(target), tcol.name),
                _containment, (table, col.name), (target, tcol.name),
            )
            if share is None or share < INFER_MIN_CONTAINMENT:
                continue
            ref = InferredReference(table, col.name, target, tcol.name, share)
            rank = (names_target, known is None, tcol.primary_key, share)
            if (current := best.get((table, col.name))) is None or rank > current[0]:
                best[(table, col.name)] = (rank, ref)
    except (StatsBudgetExceeded, StatementTimeout) as e:
        log_debug(f"[table_stats] join inference stopped: {e}")
        complete = False
    accepted = [ref for _, ref in best.values()]
    by_column = {(ref.table, ref.column): ref for ref in accepted}
    for table, tstats in usable.items():
        for col in tstats.columns:
            ref = by_column.get((table, col.name))
            # The flag is set before and cleared after the reference, so a
            # prompt rendered meanwhile never shows an inferred join as declared.
            if ref is not None:
                if not col.references or col.references_inferred:
                    col.references_inferred = True
                    col.references = f"{ref.target}.{ref.target_column}"
            elif col.references_inferred and (
                (complete and (table, col.name) in evaluated)
                # The target's statistics were dropped, e.g. the table was refreshed or removed.
                or not any(col.references.startswith(f"{target}.") for target in usable)
            ):
                col.references = None
                col.references_inferred = False
    return accepted


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

_PLAIN_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_UNSAFE_VALUE_RE = re.compile(r"[,:{}'\"]|^\s|\s$|^$|^NULL$")
MAX_VALUE_CHARS = 60
# Characters of listed values per column before the rest are summarised as
# "+N more"; long values (descriptions, JSON) otherwise dominate the prompt.
MAX_VALUES_CHARS = 180
MAX_EXAMPLE_CHARS = 40
MAX_EXAMPLES_CHARS = 60


def format_name(name: str) -> str:
    """Column names are rendered as SQL would need them."""
    return name if _PLAIN_NAME_RE.match(name) else '"' + name.replace('"', '""') + '"'


def format_number(value: float | int) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, int) or (isinstance(value, float) and value.is_integer() and abs(value) < 1e15):
        return str(int(value))
    if value != 0 and (abs(value) >= 1e15 or abs(value) < 1e-4):
        return f"{value:.6g}"
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    # Keep six significant digits for small magnitudes, e.g. 0.00176056.
    if abs(value) < 1:
        text = f"{value:.6g}"
    return text


def format_value(
    value: Any, kind: str = "string", quote: bool | None = None, sql_type: str | None = None,
    max_chars: int = MAX_VALUE_CHARS,
) -> str:
    """Render a literal compactly without losing what a SQL filter needs."""
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, int | float) and kind != "string":
        return format_number(value)
    text = str(value)
    if kind == "temporal":
        if sql_type and re.fullmatch(r"DATE", sql_type.strip(), re.IGNORECASE) and text.endswith(" 00:00:00"):
            text = text[:-9]
        return text
    if len(text) > max_chars:
        text = text[:max_chars - 1] + "…"
    if quote is None:
        quote = bool(_UNSAFE_VALUE_RE.search(text))
    if quote:
        return "'" + text.replace("'", "''") + "'"
    return text


def _fit(items: list[str], max_chars: int, minimum: int) -> list[str]:
    """The leading items whose combined length stays within `max_chars`."""
    kept, used = [], 0
    for item in items:
        if len(kept) >= minimum and used + len(item) > max_chars:
            break
        kept.append(item)
        used += len(item) + 2
    return kept


def _format_count(count: Any) -> str:
    if count is None:
        return ""
    # Floats are shares of a sample or of pg_stats; counts are always ints.
    if isinstance(count, float):
        pct = count * 100
        return ":<1%" if 0 < pct < 1 else f":{pct:.0f}%"
    return f":{int(count)}"


def _format_nulls(nulls: float | None) -> str | None:
    if not nulls:
        return None
    if nulls >= 1:
        return None
    pct = nulls * 100
    if pct < 1:
        return "nulls <1%"
    if pct > 99:
        return "nulls >99%"
    return f"nulls {pct:.0f}%"


def compact_geometry_type(sql_type: str) -> str:
    """
    A geometry type with its CRS as an authority code, e.g. GEOMETRY('EPSG:4326').
    GeoParquet's CRS arrives as PROJJSON, about 1.5 KB in every schema line.
    """
    match = re.fullmatch(r"GEOMETRY\('(\{.*\})'\)", sql_type, re.DOTALL)
    if match is None:
        return sql_type
    try:
        crs_id = json.loads(match.group(1)).get("id") or {}
    except ValueError:
        return sql_type
    if "authority" in crs_id and "code" in crs_id:
        return f"GEOMETRY('{crs_id['authority']}:{crs_id['code']}')"
    return "GEOMETRY"


def render_column(
    col: ColumnStats, stats: TableStats | None = None, description: str | None = None,
    detail: str = "full", name: str | None = None,
) -> str:
    """
    One line per column, e.g. ``AvgScrMath INTEGER 289..699 nulls 26%``.

    `detail` is ``"full"`` for every statistic, ``"types"`` for name, type and
    keys only, and ``"names"`` for the name alone, which is what sharing
    nothing beyond names (``share="none"``) always gives.
    """
    parts = [name or format_name(col.name)]
    if sharing.share == "none":
        # Names only, as the sharing level asks
        detail = "names"
    if col.type and detail != "names":
        parts.append(compact_geometry_type(col.type))
    if col.primary_key and detail != "names":
        parts.append("PK")
    if col.references and detail != "names":
        parts.append(f"-> {col.references}" + (" (inferred)" if col.references_inferred else ""))
    if detail == "full" and stats is not None and stats.method != TYPES_ONLY:
        parts.extend(_column_facts(col, stats))
    line = " ".join(parts)
    if description:
        line += f" -- {' '.join(description.split())}"
    return line


def _column_facts(col: ColumnStats, stats: TableStats) -> list[str]:
    facts = []
    if col.nulls is not None and col.nulls >= 1:
        return ["all NULL"]
    exact = stats.method == EXACT
    if not shares_values(col.name, [v for v, _ in col.values or ()] + list(col.examples or ())):
        # Counts and nulls only, so no value of the column reaches the prompt
        if exact and col.distinct:
            facts.append(f"{col.distinct} distinct")
        if nulls := _format_nulls(col.nulls):
            facts.append(nulls)
        return facts
    nonnull_rows = None
    if exact and stats.rows is not None and col.nulls is not None:
        nonnull_rows = round(stats.rows * (1 - col.nulls))
    unique = bool(exact and col.distinct and nonnull_rows and nonnull_rows > 1 and col.distinct == nonnull_rows)
    if col.values:
        items = _fit([format_value(v, col.kind, sql_type=col.type) + _format_count(c) for v, c in col.values],
                     MAX_VALUES_CHARS, minimum=3)
        shown = ", ".join(items)
        hidden = None
        if col.distinct and col.distinct > len(items) and (exact or col.values_complete):
            hidden = col.distinct - len(items)
        elif len(items) < len(col.values):
            hidden = len(col.values) - len(items) if col.values_complete else None
        if hidden:
            facts.append("{" + shown + f", +{hidden} more" + "}")
        elif col.values_complete:
            facts.append("{" + shown + "}")
        else:
            facts.append("{" + shown + ", ...}")
    elif col.kind in ("numeric", "temporal") and col.min is not None and col.max is not None:
        lo = format_value(col.min, col.kind, sql_type=col.type)
        hi = format_value(col.max, col.kind, sql_type=col.type)
        facts.append(lo if lo == hi else f"{lo}..{hi}")
        if unique and not col.primary_key:
            facts.append("unique")
    elif col.kind == "string":
        if unique and not col.primary_key:
            facts.append("unique")
        elif exact and col.distinct and not unique:
            facts.append(f"{col.distinct} distinct")
        if col.examples:
            examples = [format_value(v, "string", quote=True, max_chars=MAX_EXAMPLE_CHARS) for v in col.examples]
            facts.append("e.g. " + ", ".join(_fit(examples, MAX_EXAMPLES_CHARS, minimum=1)))
    if nulls := _format_nulls(col.nulls):
        facts.append(nulls)
    return facts


def render_stats_header(stats: TableStats | None) -> str:
    """Row count and how the column statistics were obtained."""
    if stats is None:
        return ""
    if stats.rows is None:
        rows = f"over {stats.rows_at_least} rows" if stats.rows_at_least else None
    elif stats.rows_exact:
        rows = f"{stats.rows} rows"
    else:
        rows = f"~{stats.rows} rows"
    notes = [rows] if rows else []
    if stats.method == SAMPLED:
        if stats.sample_random:
            notes.append(f"stats from a {stats.sample_size}-row sample")
        else:
            notes.append(f"stats from the first {stats.sample_size} rows")
    elif stats.method == ESTIMATED:
        notes.append("engine-estimated stats" + ("" if not stats.ranges_exact else ", exact ranges"))
    return "; ".join(notes)


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------

class _Unkeyable(Exception):
    """A bound parameter has no stable, typed representation."""


def _canonical(value: Any) -> Any:
    # Tagged with the exact type, since 1, 1.0, True, "1" and np.int64(1)
    # may bind differently; subclasses may bind differently again.
    kind = type(value)
    if isinstance(value, np.generic):
        # Drivers receive the NumPy scalar itself and may adapt types sharing
        # a dtype differently (np.int64 and np.longlong on some platforms),
        # so the exact type, dtype and raw bytes; subclasses are not keyed.
        if kind.__module__ != "numpy" or value.dtype.kind not in "biufcmMSU":
            raise _Unkeyable(kind.__name__)
        return ["numpy", kind.__name__, value.dtype.str, value.tobytes().hex()]
    if value is None:
        return ["null"]
    if kind is bool:
        return ["bool", value]
    if kind is int:
        return ["int", str(value)]
    if kind is float:
        # The bits, since repr gives every NaN the same "nan" whatever its sign.
        return ["float", struct.pack(">d", value).hex()]
    if kind is str:
        return ["str", value]
    if kind is bytes:
        return ["bytes", value.hex()]
    if kind is decimal.Decimal:
        return ["decimal", str(value)]
    if kind is dt.date:
        return ["date", value.isoformat()]
    if kind in (dt.datetime, dt.time, pd.Timestamp):
        # The offset alone does not tell time zones or repeated hours apart.
        zone = None if value.tzinfo is None else repr(value.tzinfo)
        unit = value.unit if kind is pd.Timestamp else None
        return [kind.__name__, value.isoformat(), value.fold, zone, unit]
    if kind in (list, tuple):
        return [kind.__name__, [_canonical(v) for v in value]]
    raise _Unkeyable(kind.__name__)


class _Unshareable(Exception):
    """Bound parameters that cannot be copied, so a result cannot be tied to them."""


class _Uncacheable(Exception):
    """What a table reads is not all known, so its statistics are profiled but never kept."""

    def __init__(self, adapter: StatsAdapter):
        super().__init__("unresolved dependencies")
        self.adapter = adapter


#: Immutable values outside `_canonical` whose equality is binding equality.
_EQUAL_TYPES = (uuid.UUID, dt.timedelta)


def _snapshot(params: Any) -> Any:
    """
    A copy of bound parameters that later changes to `params` cannot reach.
    The outer collection becomes a plain dict, list or tuple, since drivers
    only iterate it; the values keep their exact types (see `_copy`).
    """
    if isinstance(params, Mapping):
        return {k: _copy(v) for k, v in params.items()}
    if isinstance(params, (list, tuple)):
        values = [_copy(v) for v in params]
        return tuple(values) if isinstance(params, tuple) else values
    return _copy(params)


def _copy(value: Any) -> Any:
    """
    A copy of a bound value of exactly the same type, since a driver may
    adapt a subclass differently from its base. Built-in containers and
    buffers are copied one level at a time, so one value that cannot be
    copied does not leave the rest shared; anything else is deep-copied.
    """
    kind = type(value)
    if kind is dict:
        return {_copy(k): _copy(v) for k, v in value.items()}
    if kind in (list, tuple):
        return kind(_copy(v) for v in value)
    if kind is memoryview:
        try:
            copied = memoryview(value.tobytes())
            return copied if (value.format, value.ndim) == ("B", 1) else copied.cast(value.format, value.shape)
        except (TypeError, ValueError) as e:
            raise _Unshareable("memoryview") from e
    if kind is bytearray:
        return bytearray(value)
    try:
        copied = copy.deepcopy(value)
    except Exception as e:
        raise _Unshareable(kind.__name__) from e
    if type(copied) is not kind:
        raise _Unshareable(kind.__name__)
    return copied


def _same(a: Any, b: Any) -> bool:
    """
    Whether bound values `a` and `b` bind identically: the same exact types
    throughout, mappings with the same keys in the same order, since a
    struct's field names and order are part of its value, and scalars
    compared canonically. False when that cannot be told, e.g. for types
    outside the built-ins, which may compare equal yet bind differently.
    """
    kind = type(a)
    if kind is not type(b):
        return False
    if kind in (list, tuple):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    if kind is dict:
        return len(a) == len(b) and all(
            _same(ka, kb) and _same(va, vb) for (ka, va), (kb, vb) in zip(a.items(), b.items(), strict=True)
        )
    if kind is memoryview:
        return (a.format, a.shape) == (b.format, b.shape) and a.tobytes() == b.tobytes()
    if kind is bytearray:
        return a == b
    if kind in _EQUAL_TYPES:
        return a == b
    try:
        return _canonical(a) == _canonical(b)
    except _Unkeyable:
        return False


def _binding(params: Any) -> str | None:
    """
    A canonical string for a table's bound parameters, None when unbound.
    Raises `_Unkeyable` for values with no stable representation.
    """
    if not params:
        return None
    # The container's own type does not change how its values bind.
    if isinstance(params, Mapping):
        if any(type(k) is not str for k in params):
            raise _Unkeyable("named parameters")
        if len({k.casefold() for k in params}) < len(params):
            # Drivers such as DuckDB match names case-insensitively, so when
            # names collide their order decides which value binds.
            items = [[k, _canonical(v)] for k, v in params.items()]
            return json.dumps(["named-ordered", items], separators=(",", ":"))
        items = sorted((k, _canonical(v)) for k, v in params.items())
        return json.dumps(["named", items], separators=(",", ":"))
    if isinstance(params, (list, tuple)):
        return json.dumps(["positional", [_canonical(v) for v in params]], separators=(",", ":"))
    raise _Unkeyable(type(params).__name__)


#: Statistics reading more tables than this are kept in memory only.
_MAX_NAMED_DEPENDENCIES = 8


def _short(value: Any, length: int = 16) -> str:
    return hashlib.sha1(json.dumps(value).encode()).hexdigest()[:length]


def _default_cache_dir() -> Path | None:
    env = os.environ.get("LUMEN_TABLE_STATS_CACHE")
    if env is not None:
        return Path(env).expanduser() if env.strip() else None
    return Path(user_cache_dir("lumen")) / "table_stats"


@dataclass
class _Entry:
    stats: TableStats
    token: str | None
    checked_at: float


#: Profiling runs here rather than in the event loop's default executor,
#: which also serves LLM tool calls and query execution.
_PROFILE_EXECUTOR = ThreadPoolExecutor(max_workers=8, thread_name_prefix="lumen-table-stats")


def _forget(store_ref: weakref.ref, identity: str) -> None:
    if (store := store_ref()) is not None:
        store._forget(identity)


def _forget_isolated(store_ref: weakref.ref, tokens: dict) -> None:
    if (store := store_ref()) is not None:
        store._forget_isolated({token for _, token, _ in tokens.values()})


class TableStatsStore(param.Parameterized):
    """
    Computes table statistics in the background and caches them in memory
    and, for sources with a stable identity, on disk.
    """

    budget_seconds = param.Number(default=300, allow_None=True, doc="""
        Wall time one database may spend on statistics within
        `budget_window`. Once spent, further tables render names and types
        only.""")

    budget_window = param.Number(default=3600, allow_None=True, doc="""
        Seconds after which a database's spent budget is reset, so a
        long-running server keeps profiling new and changed tables. None
        never resets it.""")

    cache_dir = param.Parameter(default=None, doc="""
        Directory for persisted statistics; None disables persistence.
        Defaults to the user cache directory, or LUMEN_TABLE_STATS_CACHE.
        Entries contain data values and are written readable by the
        current user only on POSIX systems; on Windows the user cache
        directory's ACL applies.""")

    max_age = param.Number(default=7 * 24 * 3600, allow_None=True, doc="""
        Seconds cached statistics stay valid when the engine exposes no
        modification token for the table.""")

    retry_after = param.Number(default=300, doc="""
        Seconds before a table whose statistics could not be computed, and
        which therefore renders names and types only, is profiled again.""")

    revalidate_interval = param.Number(default=60, doc="""
        Seconds between checks that a cached table on a remote engine is
        unchanged. Tables on local engines are checked on every lookup.""")

    max_entries = param.Integer(default=5000, bounds=(1, None), doc="""
        Tables kept in memory; the least recently used are dropped first.""")

    concurrency = param.Integer(default=2, bounds=(1, None), doc="""
        Tables of one source profiled concurrently.""")

    def __init__(self, profiler: TableProfiler | None = None, **params):
        if "cache_dir" not in params:
            params["cache_dir"] = _default_cache_dir()
        super().__init__(**params)
        self.profiler = profiler or TableProfiler()
        self._memory: OrderedDict[tuple, _Entry] = OrderedDict()
        self._tasks: dict[tuple, asyncio.Future] = {}
        # One computation per key, shared by sync and async callers.
        self._inflight: dict[tuple, Future] = {}
        # Advanced by invalidate and clear; a computation started under an
        # older generation is returned to its callers but never published.
        self._epoch = 0
        self._source_generations: dict[str, int] = {}
        self._table_generations: dict[tuple[str, str], int] = {}
        # Per source, the unkeyable parameters of each table, the token that
        # keys their statistics in memory only and the database identity.
        self._isolated: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
        # Files invalidation could not remove; never loaded until replaced.
        self._retired: set[Path] = set()
        # Keyed by database identity so sources derived from one another
        # share a single budget and concurrency limit.
        self._budgets: dict[str, _Budget] = {}
        self._slots: dict[str, threading.BoundedSemaphore] = {}
        self._async_slots: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
        self._ephemeral: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
        # Join checks by database identity, keyed by the tables' versions.
        self._joins: dict[str, dict[tuple, Any]] = {}
        self._join_locks: dict[str, threading.Lock] = {}
        self._lock = threading.RLock()

    def clear(self):
        with self._lock:
            self._epoch += 1
            self._source_generations.clear()
            self._table_generations.clear()
            # Emptied in place, since each source's finalizer holds its dict.
            for tokens in self._isolated.values():
                tokens.clear()
            self._memory.clear()
            self._tasks.clear()
            self._inflight.clear()
            self._budgets.clear()
            self._slots.clear()
            self._joins.clear()

    def invalidate(
        self, source: Source, table: str | None = None, *, tables: Sequence[str] = ()
    ) -> None:
        """
        Drop cached statistics for ``table`` of ``source`` and for every
        table whose SQL reads it, directly or through views (names compared
        case-insensitively), or for every table of its database in memory
        when ``table`` is None, whatever SQL or parameters they were
        computed for. On disk the same tables are dropped, plus those named
        in ``tables``, whose entries may be on disk only; without ``tables``
        every file of the database is. File names list the table and what it
        reads, so evicted variants go too. The source is not queried.
        """
        try:
            adapter = self._adapter(source)
            identity = self._identity(source, adapter)
        except Exception:
            return

        name = None if table is None else _table_id(table)

        def matches(key):
            return key[0] == identity and (name is None or _table_id(key[1]) == name or name in key[4])

        # One step for new readers: a computation that starts after the
        # generation advances finds neither the old entry nor its file.
        with self._lock:
            if table is None:
                self._source_generations[identity] = self._source_generations.get(identity, 0) + 1
            else:
                gen_key = (identity, name)
                self._table_generations[gen_key] = self._table_generations.get(gen_key, 0) + 1
            removed = [k for k in self._memory if matches(k)]
            for key in removed:
                del self._memory[key]
            self._drop_isolated(identity, table, {k[3] for k in removed})
            for key in [k for k in self._tasks if matches(k)]:
                del self._tasks[key]
            for key in [k for k in self._inflight if matches(k)]:
                del self._inflight[key]
            paths = {path for key in removed if (path := self._path(key)) is not None}
            if self.cache_dir is not None and not identity.startswith("memory:"):
                names = None if table is None and not tables else (
                    {table} if table is not None else {*tables, *(k[1] for k in removed)}
                )
                try:
                    found = Path(self.cache_dir).glob(f"{_short(identity)}-*.json")
                    paths.update(path for path in found if self._names_any(path, identity, names))
                except OSError:
                    pass
            retired, failed = [], []
            for path in paths:
                try:
                    path.unlink(missing_ok=True)
                except OSError as e:
                    self._retired.add(path)
                    (retired if self._retire(path) else failed).append(f"{path} ({e})")
                else:
                    self._retired.discard(path)
        if retired:
            self.param.warning(
                "Could not remove invalidated table statistics; they are ignored "
                f"until recomputed: {', '.join(retired)}"
            )
        if failed:
            self.param.warning(
                "Could not invalidate table statistics on disk; this store ignores "
                f"them, but other processes may still load them: {', '.join(failed)}"
            )

    @staticmethod
    def _marker(path: Path) -> Path:
        """A file whose presence tells every reader `path` was invalidated."""
        return path.with_name(f"{path.name}.invalid")

    def _retire(self, path: Path) -> bool:
        """
        Take a file that could not be removed out of every reader's way:
        rename it, or failing that, mark it invalid until it is replaced.
        """
        try:
            path.rename(path.with_name(f"{path.name}.{uuid.uuid4().hex}.retired"))
        except FileNotFoundError:
            return True
        except OSError:
            pass
        else:
            return True
        try:
            fd = os.open(self._marker(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            os.close(fd)
        except OSError:
            return False
        return True

    # Keys ----------------------------------------------------------------------

    def _adapter(self, source: Source) -> StatsAdapter:
        return get_adapter(source, self.profiler.max_bytes_billed)

    def _identity(self, source: Source, adapter: StatsAdapter) -> str:
        if (identity := adapter.identity()) is not None:
            return identity
        # Sources derived with create_sql_expr_source share a DuckDB
        # connection, so key by it and every derivation reuses the stats.
        # The identity is minted per object because id() is reused once an
        # object is freed, which would serve one session's data to another.
        owner = getattr(source, "_connection", None)
        if owner is None:
            owner = source
        with self._lock:
            identity = self._ephemeral.get(owner)
            if identity is None:
                identity = f"memory:{uuid.uuid4().hex}"
                self._ephemeral[owner] = identity
                weakref.finalize(owner, _forget, weakref.ref(self), identity)
        return identity

    def _forget(self, identity: str) -> None:
        with self._lock:
            for key in [k for k in self._memory if k[0] == identity]:
                del self._memory[key]
            for key in [k for k in self._tasks if k[0] == identity]:
                del self._tasks[key]
            for key in [k for k in self._inflight if k[0] == identity]:
                del self._inflight[key]
            self._source_generations.pop(identity, None)
            for key in [k for k in self._table_generations if k[0] == identity]:
                del self._table_generations[key]
            self._budgets.pop(identity, None)
            self._slots.pop(identity, None)
            self._joins.pop(identity, None)
            self._join_locks.pop(identity, None)
            for slots in list(self._async_slots.values()):
                slots.pop(identity, None)

    def _forget_isolated(self, tokens: set[str]) -> None:
        with self._lock:
            for key in [k for k in self._memory if k[3] in tokens]:
                del self._memory[key]

    def _drop_isolated(self, identity: str, table: str | None, keys: set) -> None:
        """
        Release the parameter snapshots of `table` (every table when None)
        of every source on the database `identity`, whether their statistics
        are in memory, in flight or evicted, and those whose token is among
        `keys`.
        """
        for tokens in list(self._isolated.values()):
            for tbl, (_, token, ident) in list(tokens.items()):
                if token in keys or (ident == identity and (table is None or _table_id(tbl) == _table_id(table))):
                    del tokens[tbl]

    def _isolated_binding(self, source: Source, identity: str, table: str, snapshot: Any) -> str:
        """
        A memory-only key for parameters with no canonical form, minted per
        source and reused while the parameters bind like the last snapshot.
        """
        with self._lock:
            try:
                tokens = self._isolated.get(source)
                if tokens is None:
                    tokens = self._isolated[source] = {}
                    weakref.finalize(source, _forget_isolated, weakref.ref(self), tokens)
            except TypeError:
                # Not weakly referenceable, so nothing could share the entry.
                return f"isolated:{uuid.uuid4().hex}"
            held, token, _ = tokens.get(table, (None, None, None))
            if token is None or not _same(held, snapshot):
                token = f"isolated:{uuid.uuid4().hex}"
                # A copy of its own, so nothing the driver does to the
                # snapshot it receives can make it match.
                tokens[table] = (_snapshot(snapshot), token, identity)
            return token

    def _key(self, source: Source, table: str) -> tuple[tuple, StatsAdapter]:
        """
        The key of `table`'s statistics in memory, in flight and on disk:
        database identity, table, the definition and the SQL rendered from
        it, and bound parameters. The adapter is pinned to that SQL and a
        copy of the parameters, so whatever is computed through it matches
        the key even if the source is rebound meanwhile. Raises
        `_Unshareable` when the parameters cannot be copied.
        """
        adapter = self._adapter(source)
        snapshot = adapter.pin(table, _snapshot)
        identity = self._identity(source, adapter)
        try:
            binding = _binding(snapshot)
        except _Unkeyable:
            binding = self._isolated_binding(source, identity, table, snapshot)
        if (dependencies := adapter.dependencies(table)) is None:
            raise _Uncacheable(adapter)
        return (identity, table, adapter.key_definition(table), binding, tuple(sorted(dependencies))), adapter

    def _generation(self, key: tuple) -> tuple:
        """
        What invalidation has advanced for `key`: everything, its database,
        and the table and each table it reads, by `_table_id`.
        """
        names = sorted({_table_id(key[1]), *key[4]})
        return (
            self._epoch,
            self._source_generations.get(key[0], 0),
            tuple(self._table_generations.get((key[0], name), 0) for name in names),
        )

    def _path(self, key: tuple) -> Path | None:
        identity, table, _, binding, dependencies = key
        if self.cache_dir is None or identity.startswith("memory:"):
            return None
        if binding is not None and binding.startswith("isolated:"):
            return None
        if len(dependencies) > _MAX_NAMED_DEPENDENCIES:
            # The file name could not list them for invalidation to find.
            return None
        # Settings that change what is computed are part of the key, so a
        # store configured differently never loads another store's entries.
        p = self.profiler
        settings = [p.exact_row_limit, p.sample_rows, p.group_by_row_limit, p.enum_limit, p.top_values, p.seed]
        digest = hashlib.sha1(json.dumps([*key, settings], default=str).encode()).hexdigest()
        read = "_".join(_short(name, 12) for name in dependencies) or "none"
        return Path(self.cache_dir) / f"{_short(identity)}-{_short([identity, _table_id(table)])}-{read}-{digest}.json"

    @staticmethod
    def _names_any(path: Path, identity: str, names: set[str] | None) -> bool:
        """
        Whether the file `path` holds statistics of a table in `names` (any
        when None), or of one reading a table or view in `names`, which its
        name lists, so invalidation finds variants no longer in memory.
        """
        if names is None:
            return True
        parts = path.stem.split("-")
        if len(parts) != 4:
            return False
        reads = set(parts[2].split("_"))
        ids = {_table_id(name) for name in names}
        return any(parts[1] == _short([identity, name]) or _short(name, 12) in reads for name in ids)

    @staticmethod
    def _fingerprint(signature: str | None, token: str | None) -> str:
        return hashlib.sha1(json.dumps([STATS_VERSION, signature, token], default=str).encode()).hexdigest()

    @staticmethod
    def _token(adapter: StatsAdapter, table: str) -> str | None:
        try:
            return adapter.modified(table)
        except Exception:
            return None

    # Memory --------------------------------------------------------------------

    def _lookup(self, key: tuple, adapter: StatsAdapter, table: str, validate: str = "local") -> TableStats | None:
        """
        A cached entry if it is still valid. `validate` is ``"local"`` to
        check the modification token on local engines only, since remote
        ones may need a network round trip, ``"all"`` to also check remote
        engines once `revalidate_interval` has passed, or ``"none"`` for an
        entry already validated by the caller.
        """
        with self._lock:
            entry = self._memory.get(key)
        if entry is None:
            return None
        now = time.time()
        stats = entry.stats
        valid = True
        if stats.method == TYPES_ONLY and now - stats.computed_at > self.retry_after:
            valid = False
        elif entry.token is None and self.max_age is not None and now - stats.computed_at > self.max_age:
            valid = False
        elif validate != "none" and (
            adapter.local or (validate == "all" and now - entry.checked_at > self.revalidate_interval)
        ):
            valid = self._token(adapter, table) == entry.token
            entry.checked_at = now
        with self._lock:
            if not valid:
                if self._memory.get(key) is entry:
                    del self._memory[key]
                return None
            if key in self._memory:
                self._memory.move_to_end(key)
        return stats

    def _needs_check(self, key: tuple, adapter: StatsAdapter) -> bool:
        entry = self._memory.get(key)
        return (
            entry is not None and not adapter.local
            and time.time() - entry.checked_at > self.revalidate_interval
        )

    def _remember(self, key: tuple, stats: TableStats, token: str | None, generation: tuple) -> bool:
        """Publish `stats` unless `key` was invalidated since `generation`."""
        with self._lock:
            if self._generation(key) != generation:
                return False
            self._memory[key] = _Entry(stats, token, time.time())
            self._memory.move_to_end(key)
            while len(self._memory) > self.max_entries:
                self._memory.popitem(last=False)
            return True

    # Disk ----------------------------------------------------------------------

    def _load(self, key: tuple, adapter: StatsAdapter, table: str, generation: tuple) -> TableStats | None:
        path = self._path(key)
        if path is None:
            return None
        with self._lock:
            if path in self._retired:
                return None
        if not path.exists() or self._marker(path).exists():
            return None
        try:
            stats = TableStats.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            return None
        if stats.version != STATS_VERSION:
            return None
        token = self._token(adapter, table)
        if token is None and self.max_age is not None and time.time() - stats.computed_at > self.max_age:
            return None
        try:
            columns = adapter.columns(table, adapter.relation(table), self.profiler.statement_timeout)
        except Exception:
            return None
        if stats.fingerprint != self._fingerprint(_signature(columns), token):
            return None
        self._remember(key, stats, token, generation)
        return stats

    def _persist(self, path: Path, key: tuple, stats: TableStats, generation: tuple) -> None:
        tmp = None
        try:
            tmp = self._write_temporary(path, stats)
            # Invalidation advances the generation and unlinks in one step
            # under this lock, so a stale file is never put back.
            with self._lock:
                if self._generation(key) == generation:
                    os.replace(tmp, path)
                    # Until the marker is gone the new file is ignored too.
                    self._marker(path).unlink(missing_ok=True)
                    self._retired.discard(path)
            tmp.unlink(missing_ok=True)
        except OSError as e:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
            log_debug(f"[table_stats] could not persist stats for {stats.table!r}: {e}")

    @staticmethod
    def _write_temporary(path: Path, stats: TableStats) -> Path:
        tmp = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(json.dumps(stats.to_dict(), default=str))
        except OSError:
            tmp.unlink(missing_ok=True)
            raise
        return tmp

    # Computation ---------------------------------------------------------------

    def _budget(self, identity: str) -> _Budget:
        with self._lock:
            budget = self._budgets.get(identity)
            if budget is None or (
                self.budget_window is not None and time.monotonic() - budget.created > self.budget_window
            ):
                budget = self._budgets[identity] = _Budget(self.budget_seconds)
            return budget

    def _from_schema(self, source: Source, table: str) -> TableStats:
        # Sources without SQL describe themselves through get_schema; the
        # whole table, unshuffled, so the result is deterministic.
        try:
            schema = source.get_schema(table)
        except Exception as e:
            log_debug(f"[table_stats] get_schema failed for {table!r}: {e}")
            return TableStats(table=table, computed_at=time.time())
        stats = TableStats.from_json_schema(table, schema)
        stats.computed_at = time.time()
        stats.signature = _signature([(c.name, c.type) for c in stats.columns])
        return stats

    def get(self, source: Source, table: str) -> TableStats | None:
        """
        Cached statistics, if any, without computing anything or touching
        remote engines, so it is safe to call from the event loop.
        """
        try:
            key, adapter = self._key(source, table)
        except Exception:
            return None
        return self._lookup(key, adapter, table)

    def compute(self, source: Source, table: str) -> TableStats:
        """
        Compute (or load) statistics synchronously. Concurrent callers for
        the same key wait for one computation.
        """
        try:
            key, adapter = self._key(source, table)
        except _Unshareable:
            return self._compute_private(source, table)
        except _Uncacheable as e:
            return self._profile_uncached(source, table, e.adapter)
        return self._compute_shared(source, table, key, adapter)

    def _compute_private(self, source: Source, table: str) -> TableStats:
        """
        Profile `table` against its live parameters, which cannot be copied,
        and keep the result nowhere: no key could tell it from another binding.
        The adapter is pinned to the live parameters for this call only, so
        the template renders and binds them as `source.get` would.
        """
        adapter = self._adapter(source)
        adapter.pin(table, lambda params: params)
        return self._profile_uncached(source, table, adapter)

    def _profile_uncached(self, source: Source, table: str, adapter: StatsAdapter) -> TableStats:
        """Profile `table` through the pinned `adapter` and keep the result nowhere."""
        identity = self._identity(source, adapter)
        with self._lock:
            slot = self._slots.setdefault(identity, threading.BoundedSemaphore(self.concurrency))
        with slot:
            if hasattr(source, "execute"):
                return self.profiler.profile(source, table, self._budget(identity), adapter)
            return self._from_schema(source, table)

    def _compute_shared(self, source: Source, table: str, key: tuple, adapter: StatsAdapter) -> TableStats:
        """Compute `key` through `adapter`, pinned to it, or wait for whoever already is."""
        if (cached := self._lookup(key, adapter, table, validate="all")) is not None:
            return cached
        with self._lock:
            shared = self._inflight.get(key)
            if shared is None:
                shared = self._inflight[key] = Future()
                # Running, so a cancelled waiter cannot cancel it for others.
                shared.set_running_or_notify_cancel()
                generation = self._generation(key)
            else:
                generation = None
        if generation is None:
            return shared.result()
        try:
            stats = self._compute(source, table, key, adapter, generation)
        except BaseException as e:
            shared.set_exception(e)
            raise
        else:
            shared.set_result(stats)
            return stats
        finally:
            with self._lock:
                if self._inflight.get(key) is shared:
                    del self._inflight[key]

    def _compute(
        self, source: Source, table: str, key: tuple, adapter: StatsAdapter, generation: tuple
    ) -> TableStats:
        with self._lock:
            slot = self._slots.setdefault(key[0], threading.BoundedSemaphore(self.concurrency))
        with slot:
            # Invalid entries were dropped above, so anything here was just
            # computed by another thread.
            if (cached := self._lookup(key, adapter, table, validate="none")) is not None:
                return cached
            if (loaded := self._load(key, adapter, table, generation)) is not None:
                return loaded
            # Read before profiling: a change during the profile then leaves
            # the entry with a stale token, so the next lookup recomputes.
            token = self._token(adapter, table)
            if hasattr(source, "execute"):
                stats = self.profiler.profile(source, table, self._budget(key[0]), adapter)
            else:
                stats = self._from_schema(source, table)
        if not stats.columns:
            # Not even described; caching that would hide the table until
            # retry_after, though the cause (e.g. a transient error) may pass.
            return stats
        stats.fingerprint = self._fingerprint(stats.signature, token)
        if not self._remember(key, stats, token, generation):
            return stats
        path = self._path(key)
        if path is not None and stats.method != TYPES_ONLY:
            self._persist(path, key, stats, generation)
        return stats

    def infer_references(
        self, source: Source, tables: Sequence[str] = (), *, wait: bool = True
    ) -> list[InferredReference]:
        """
        Infer joins between `tables` of `source` and its other tables whose
        statistics are cached, and write them to those statistics (see
        `infer_references`). Tables without cached statistics are skipped,
        nothing is profiled. Only local engines are checked, since on a
        remote one each check could be a billed scan. Unless `wait`, returns
        nothing while another call for the same database runs, rather than
        holding a thread until it is done. Runs queries, so call it off the
        event loop.
        """
        if not hasattr(source, "execute"):
            return []
        try:
            adapter = self._adapter(source)
            if not adapter.local:
                return []
            identity = self._identity(source, adapter)
        except Exception:
            return []
        stats: dict[str, TableStats] = {}
        for table in tables:
            if (found := self.get(source, table)) is not None:
                stats[table] = found
        with self._lock:
            peers = [(key, entry.stats) for key, entry in self._memory.items() if key[0] == identity]
        for key, found in peers:
            table = key[1]
            if table in stats:
                continue
            try:
                if self._key(source, table)[0] == key:
                    stats[table] = found
            except Exception:
                continue
        if not stats:
            return []
        with self._lock:
            lock = self._join_locks.setdefault(identity, threading.Lock())
            checked = self._joins.setdefault(identity, {})
            if len(checked) > 10_000:
                checked.clear()
        if not lock.acquire(blocking=wait):
            return []
        try:
            return infer_references(
                adapter, stats, timeout=self.profiler.statement_timeout,
                checked=checked, budget=self._budget(identity),
            )
        finally:
            lock.release()

    def compute_within(self, source: Source, table: str, timeout: float) -> tuple[TableStats | None, Future | None]:
        """
        Compute (or load) statistics, waiting at most ``timeout`` seconds.
        Returns the statistics, or None and the future of the computation,
        which keeps running on the profiling pool and caches its result.
        A thread-bound source is computed in the calling thread. Parameters
        that cannot be copied are not profiled later, when they may differ.
        """
        if self._adapter(source).thread_bound:
            return self.compute(source, table), None
        # Keyed and pinned now, so a rebinding while queued changes nothing.
        try:
            key, adapter = self._key(source, table)
        except _Unshareable:
            return None, None
        except _Uncacheable as e:
            future = _PROFILE_EXECUTOR.submit(self._profile_uncached, source, table, e.adapter)
        else:
            future = _PROFILE_EXECUTOR.submit(self._compute_shared, source, table, key, adapter)
        try:
            return future.result(timeout=timeout), None
        except FutureTimeout:
            return None, future

    def _async_slot(self, identity: str) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        with self._lock:
            slots = self._async_slots.get(loop)
            if slots is None:
                slots = self._async_slots[loop] = {}
            return slots.setdefault(identity, asyncio.Semaphore(self.concurrency))

    def schedule(self, source: Source, tables: list[str]) -> list[asyncio.Future]:
        """Start computing statistics for `tables` in the background."""
        return list(self._schedule(source, tables)[1].values())

    def _schedule(
        self, source: Source, tables: list[str]
    ) -> tuple[dict[str, TableStats], dict[str, asyncio.Future]]:
        """
        Validated cached statistics, and for the tables that need computing
        a handle per caller on the shared task, so cancelling one handle
        leaves the task running for every other caller.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return {}, {}
        ready, futures = {}, {}
        for table in tables:
            try:
                key, adapter = self._key(source, table)
            except _Uncacheable as e:
                futures[table] = loop.create_task(self._run_uncached(source, table, e.adapter))
                continue
            except Exception:
                continue
            cached = self._lookup(key, adapter, table)
            if cached is not None:
                ready[table] = cached
                if not self._needs_check(key, adapter):
                    continue
            with self._lock:
                task = self._tasks.get(key)
                if task is None or task.done() or task.get_loop() is not loop:
                    task = loop.create_task(self._run(source, table, key, adapter))
                    self._tasks[key] = task
            futures[table] = asyncio.shield(task)
        return ready, futures

    async def _run_uncached(self, source, table, adapter):
        try:
            async with self._async_slot(self._identity(source, adapter)):
                if adapter.thread_bound:
                    return self._profile_uncached(source, table, adapter)
                loop = asyncio.get_running_loop()
                return await loop.run_in_executor(_PROFILE_EXECUTOR, self._profile_uncached, source, table, adapter)
        except Exception as e:
            log_debug(f"[table_stats] failed for {table!r}: {e}")
            return None

    async def _run(self, source, table, key, adapter):
        try:
            with self._lock:
                shared = self._inflight.get(key)
            if shared is not None:
                return await asyncio.wrap_future(shared)
            # Tables wait for a slot here rather than in a worker thread, so
            # a large catalog holds no threads while queued.
            async with self._async_slot(key[0]):
                if adapter.thread_bound:
                    # Only the thread that created the data sees it, which
                    # is normally the loop's; the statement timeout still
                    # bounds how long the loop is blocked.
                    return self._compute_shared(source, table, key, adapter)
                loop = asyncio.get_running_loop()
                return await loop.run_in_executor(
                    _PROFILE_EXECUTOR, self._compute_shared, source, table, key, adapter
                )
        except Exception as e:
            log_debug(f"[table_stats] failed for {table!r}: {e}")
            return None
        finally:
            try:
                current = asyncio.current_task()
            except RuntimeError:
                # A loop that closed before the task ran closes this
                # coroutine outside any loop; _schedule replaces the task
                current = None
            with self._lock:
                if current is not None and self._tasks.get(key) is current:
                    self._tasks.pop(key, None)

    async def ensure(
        self, source: Source, tables: list[str], timeout: float | None = None
    ) -> dict[str, TableStats]:
        """
        Return statistics for `tables`, waiting at most `timeout` seconds for
        any still being computed; those keep computing in the background.
        """
        started = time.monotonic()
        ready, futures = self._schedule(source, tables)
        # A cached table due for a recheck is served as is; waiting on the
        # recheck would queue behind background profiling for the slots.
        pending = [f for table, f in futures.items() if table not in ready and not f.done()]
        if pending:
            await asyncio.wait(pending, timeout=timeout)
        # Results come from the tasks and the lookups above, so no table is
        # validated twice.
        for table, future in futures.items():
            if future.done() and not future.cancelled() and (stats := future.result()) is not None:
                ready[table] = stats
        # Joins found here reach the prompt through the same statistics.
        try:
            adapter = self._adapter(source) if ready and hasattr(source, "execute") else None
            if adapter is not None and adapter.local and adapter.thread_bound:
                self.infer_references(source, list(ready), wait=False)
            elif adapter is not None and adapter.local:
                loop = asyncio.get_running_loop()
                inference = loop.run_in_executor(
                    _PROFILE_EXECUTOR, functools.partial(self.infer_references, wait=False), source, list(ready),
                )
                left = None if timeout is None else max(0.0, timeout - (time.monotonic() - started))
                await asyncio.wait([inference], timeout=left)
        except Exception as e:
            log_debug(f"[table_stats] join inference failed: {e}")
        return {table: ready[table] for table in tables if table in ready}


_DEFAULT_STORE: dict[str, TableStatsStore] = {}


def get_stats_store() -> TableStatsStore:
    """The process-wide store agents and metasets share."""
    if "store" not in _DEFAULT_STORE:
        _DEFAULT_STORE["store"] = TableStatsStore()
    return _DEFAULT_STORE["store"]


def set_stats_store(store: TableStatsStore | None) -> None:
    """Replace the shared store, or reset it to a fresh default with None."""
    if store is None:
        _DEFAULT_STORE.pop("store", None)
    else:
        _DEFAULT_STORE["store"] = store
