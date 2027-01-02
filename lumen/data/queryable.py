"""Helpers behind :class:`lumen.pipeline.Pipeline`'s implementation of
FlowDash's ``Queryable`` protocol: the per-source query cache, catalog schema
to ``ColumnMeta`` conversion, splitting predicates around aggregating SQL
transforms and the Narwhals fallback for pipelines that cannot compile to SQL.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import threading
import types
import weakref
import zoneinfo

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal

import narwhals as nw
import numpy as np
import pandas as pd
import sqlglot

from sqlglot import exp

from ..transforms.sql import (
    MetricAggregate, SQLGroupBy, SQLLimit, SQLPreFilter, SQLTransform,
)
from . import predicates as P
from .relations import OuterRelations

if TYPE_CHECKING:
    from panel_flowdash.queryable import ColumnMeta

    from ..sources.base import Source
    from .predicates import ColumnType, SQLPredicate

_QUERY_CACHE_MAX_ENTRIES = 128
_QUERY_CACHE_MAX_BYTES = 256 * 1024 ** 2


def _entry_size(value: Any) -> int:
    if isinstance(value, nw.DataFrame):
        try:
            return int(value.estimated_size(unit="b"))
        except Exception:
            return 0
    return 0


class _SourceQueryCache:
    """Thread-safe LRU cache tied to one Source, bounded by entries and bytes.

    Frames are stored and handed out as copies, so a caller assigning into
    the frame it got cannot change what the next caller sees.
    """

    def __init__(
        self, generation: int = 0, max_entries: int = _QUERY_CACHE_MAX_ENTRIES,
        max_bytes: int = _QUERY_CACHE_MAX_BYTES,
    ) -> None:
        self.lock = threading.RLock()
        self.generation = generation
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.nbytes = 0
        self.entries: OrderedDict[tuple[str, str], tuple[Any, int]] = OrderedDict()

    def _reset(self, generation: int) -> None:
        self.entries.clear()
        self.nbytes = 0
        self.generation = generation

    def get(self, key: tuple[str, str], generation: int) -> tuple[bool, Any]:
        with self.lock:
            if self.generation != generation:
                self._reset(generation)
                return False, None
            if key not in self.entries:
                return False, None
            self.entries.move_to_end(key)
            value = self.entries[key][0]
        return True, value.clone() if isinstance(value, nw.DataFrame) else value

    def set(self, key: tuple[str, str], value: Any, generation: int) -> None:
        size = _entry_size(value)
        if size > self.max_bytes:
            return
        if isinstance(value, nw.DataFrame):
            value = value.clone()
        with self.lock:
            if self.generation != generation:
                self._reset(generation)
            if key in self.entries:
                self.nbytes -= self.entries.pop(key)[1]
            self.entries[key] = (value, size)
            self.nbytes += size
            while len(self.entries) > self.max_entries or self.nbytes > self.max_bytes:
                self.nbytes -= self.entries.popitem(last=False)[1][1]


_QUERY_CACHE_LOCK = threading.RLock()
_QUERY_CACHE: weakref.WeakKeyDictionary[Source, _SourceQueryCache] = weakref.WeakKeyDictionary()


def source_query_cache(source: Source) -> _SourceQueryCache:
    with _QUERY_CACHE_LOCK:
        cache = _QUERY_CACHE.get(source)
        if cache is None:
            cache = _SourceQueryCache(generation=getattr(source, "_cache_generation", 0))
            _QUERY_CACHE[source] = cache
        return cache


def sql_digest(sql: str) -> str:
    return hashlib.sha256(sql.encode("utf-8")).hexdigest()[:16]


def _source_column_metadata(source: Source | None, table: str | None) -> dict[str, dict[str, Any]]:
    """Read already-available column metadata/descriptions without running new DB queries."""
    if source is None or not table:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for attr in ("_metadata_cache", "metadata", "descriptions"):
        mapping = getattr(source, attr, None)
        if not isinstance(mapping, Mapping):
            continue
        tmeta = mapping.get(table)
        if not isinstance(tmeta, Mapping):
            continue
        cols = tmeta.get("columns")
        if not isinstance(cols, Mapping):
            continue
        for col_name, entry in cols.items():
            target = out.setdefault(str(col_name), {})
            if isinstance(entry, str):
                if entry:
                    target["description"] = entry
            elif isinstance(entry, Mapping):
                for k, v in entry.items():
                    if v is not None and v != "":
                        target[k] = v
    return out


def _source_sql_column_types(
    source: Source | None,
    table: str | None,
    dialect: str | None,
) -> dict[str, str]:
    """Read native SQL column types for *table* without scanning rows.

    ``BaseSQLSource.get_schema`` runs ``execute()``, which on DuckDB converts
    ``DATE`` columns to ``datetime64`` and reports ``format='datetime'``.
    """
    if source is None or not table:
        return {}
    conn = getattr(source, "_connection", None)
    if conn is not None and hasattr(source, "_statement") and hasattr(source, "get_sql_expr"):
        try:
            sql_expr = source.get_sql_expr(table)
            schema_sql = SQLLimit(limit=0, read=dialect, write=dialect).apply(sql_expr)
            params = getattr(source, "table_params", {}).get(table)
            # Read as the source reads it, so derived tables resolve
            with source._statement(schema_sql) as (cur, sql):
                res = cur.execute(sql, params) if params else cur.execute(sql)
                return {str(d[0]): str(d[1]) for d in (res.description or ())}
        except Exception:
            return {}
    return {}


def json_schema_to_column_meta(
    raw_schema: Mapping[str, Any],
    *,
    source: Source | None,
    table: str | None,
    skip_sql_types: set[str] | frozenset[str] = frozenset(),
) -> dict[str, ColumnMeta]:
    from panel_flowdash.queryable import ColumnMeta

    dialect = P.normalize_dialect(getattr(source, "dialect", None)) if source is not None else None
    col_meta_map = _source_column_metadata(source, table)
    ds = getattr(source, "dataset", None) if source is not None else None
    sql_types: dict[str, str] | None = None

    result: dict[str, ColumnMeta] = {}
    for col, spec in raw_schema.items():
        if col == "__len__":
            continue
        col_name = str(col)
        spec_dict = spec if isinstance(spec, Mapping) else {}
        meta_entry = col_meta_map.get(col_name, {})
        col_type = P.normalize_column_type(spec_dict, dialect=dialect)

        if col_name not in skip_sql_types:
            raw_dt = meta_entry.get("data_type")
            if isinstance(raw_dt, str) and raw_dt:
                meta_type = P.normalize_column_type(raw_dt, dialect=dialect)
                if col_type == "timestamp" and meta_type == "date":
                    col_type = "date"
                elif dialect == "sqlite" and col_type == "string" and meta_type == "text_date":
                    col_type = "text_date"
            if col_type == "timestamp":
                if sql_types is None:
                    sql_types = _source_sql_column_types(source, table, dialect)
                if (native_dt := sql_types.get(col_name)) and (
                    P.normalize_column_type(native_dt, dialect=dialect) == "date"
                ):
                    col_type = "date"

        if col_type == "timestamp":
            kind = "datetime"
        elif col_type == "text_date":
            # Detect whether SQLite TEXT dates include time components.
            enums = [v for v in (spec_dict.get("enum") or ()) if isinstance(v, str)]
            has_time = any((" " in v or "T" in v) for v in enums[:20])
            raw_dt = meta_entry.get("data_type")
            meta_is_date = isinstance(raw_dt, str) and P.normalize_column_type(raw_dt, dialect=None) == "date"
            kind = "datetime" if (has_time or (spec_dict.get("format") == "datetime" and not meta_is_date)) else "date"
        elif col_type in ("integer", "number", "boolean", "date", "categorical", "string", "other"):
            kind = col_type
        else:
            kind = "other"

        dtype = str(spec_dict.get("dtype") or "")
        if not dtype:
            dtype = {
                "integer": "int64",
                "number": "float64",
                "boolean": "bool",
                "datetime": "datetime64[ns]",
                "date": "date",
                "categorical": "category",
                "string": "string",
                "other": "object",
            }.get(kind, "object")

        label = spec_dict.get("label") or spec_dict.get("title") or meta_entry.get("label") or meta_entry.get("long_name")
        units = spec_dict.get("units") or meta_entry.get("units")
        role: Literal["column", "dimension", "coordinate", "variable"] = "column"
        attrs: dict[str, Any] = {}
        if desc := (spec_dict.get("description") or meta_entry.get("description")):
            attrs["description"] = desc
        if d3_fmt := (spec_dict.get("d3_format") or meta_entry.get("d3_format")):
            attrs["d3_format"] = d3_fmt

        if ds is not None:
            if col_name in getattr(ds, "dims", ()):
                role = "dimension"
            elif col_name in getattr(ds, "coords", ()):
                role = "coordinate"
            elif col_name in getattr(ds, "data_vars", ()):
                role = "variable"
            var = ds.coords.get(col_name) if col_name in getattr(ds, "coords", ()) else getattr(ds, "data_vars", {}).get(col_name)
            if var is not None:
                vattrs = getattr(var, "attrs", {}) or {}
                if label is None and (ln := vattrs.get("long_name")):
                    label = str(ln).strip() or None
                if units is None and (un := vattrs.get("units")):
                    units = str(un).strip() or None
                for k, v in vattrs.items():
                    attrs.setdefault(k, v)
        elif spec_dict.get("dimension"):
            role = "dimension"

        result[col_name] = ColumnMeta(
            name=col_name,
            dtype=dtype,
            label=str(label) if label is not None else None,
            kind=kind,  # type: ignore[arg-type]
            units=str(units) if units is not None else None,
            role=role,
            nullable=bool(spec_dict.get("nullable", True)),
            attrs=types.MappingProxyType(attrs),
        )
    return result


def snap_nearest_coord(ds: Any, col: str, values: tuple[Any, ...]) -> tuple[Any, ...]:
    """Snap target value(s) to the nearest value on 1D xarray coordinate *col*."""
    coord = ds.coords[col]
    raw_vals = np.asarray(coord.values)
    if raw_vals.size == 0:
        return values
    snapped: list[Any] = []
    is_dt = np.issubdtype(raw_vals.dtype, np.datetime64)
    for v in values:
        v = P.unwrap_scalar(v)
        if v is None:
            continue
        if is_dt:
            if isinstance(v, str):
                target = np.datetime64(dt.datetime.fromisoformat(v))
            elif isinstance(v, dt.datetime):
                target = np.datetime64(v.replace(tzinfo=None))
            elif isinstance(v, dt.date):
                target = np.datetime64(dt.datetime.combine(v, dt.time()))
            else:
                target = np.datetime64(v)
            idx = int(np.argmin(np.abs(raw_vals - target)))
        else:
            idx = int(np.argmin(np.abs(raw_vals - v)))
        snapped.append(P.unwrap_scalar(raw_vals[idx]))
    return tuple(dict.fromkeys(snapped))


def _narwhals_align_temporal(value: Any, dtype: nw.dtypes.DType) -> Any:
    """Align a Python date/datetime scalar to a Narwhals column dtype."""
    if value is None:
        return None
    if dtype == nw.Date:
        if isinstance(value, dt.datetime):
            return value.date()
        return value
    if isinstance(dtype, nw.Datetime) or dtype == nw.Datetime:
        if P._is_bare_date(value):
            value = dt.datetime.combine(value, dt.time())
        if isinstance(value, dt.datetime):
            tz_name = getattr(dtype, "time_zone", None)
            if tz_name is not None:
                tz = zoneinfo.ZoneInfo(tz_name)
                if value.tzinfo is None:
                    return value.replace(tzinfo=dt.UTC).astimezone(tz)
                return value.astimezone(tz)
            if value.tzinfo is not None:
                return value.astimezone(dt.UTC).replace(tzinfo=None)
    return value


def _str_temporal_spellings(value: Any) -> list[Any]:
    """Return ISO string spelling(s) matching SQLite TEXT date semantics."""
    if P._is_naive_midnight(value):
        return [value.date().isoformat(), value.isoformat(sep=" ")]
    if isinstance(value, dt.datetime):
        return [value.isoformat(sep=" ")]
    if P._is_bare_date(value):
        return [value.isoformat()]
    return [value]


def _str_bound_value(value: Any, *, bare_date_if_midnight: bool) -> Any:
    """Return an ISO string bound for a SQLite TEXT date column."""
    if P._is_naive_midnight(value):
        return value.date().isoformat() if bare_date_if_midnight else value.isoformat(sep=" ")
    if isinstance(value, dt.datetime):
        return value.isoformat(sep=" ")
    if P._is_bare_date(value):
        return value.isoformat()
    return value


def _always_false_expr(schema: Mapping[str, nw.dtypes.DType]) -> nw.Expr:
    """Return a length-preserving all-False Narwhals mask (``nw.lit(False)`` fails ``filter``)."""
    col = nw.col(next(iter(schema)))
    return col.is_null() & (~col.is_null())


def _eval_columnless(pred: SQLPredicate) -> bool:
    """Evaluate boolean combinators when a frame has zero columns."""
    if isinstance(pred, P.And):
        return all(_eval_columnless(p) for p in pred.predicates)
    if isinstance(pred, P.Or):
        return any(_eval_columnless(p) for p in pred.predicates)
    if isinstance(pred, P.Not):
        return not _eval_columnless(pred.predicate)
    return True


def _resolve_object_date_schema(
    frame: nw.DataFrame[Any] | nw.LazyFrame[Any],
    nw_schema: Mapping[str, nw.dtypes.DType],
    columns: set[str],
) -> dict[str, nw.dtypes.DType]:
    """Treat ``nw.Object`` columns holding Python ``datetime.date`` values as ``nw.Date``."""
    resolved = dict(nw_schema)
    if not isinstance(frame, nw.DataFrame) or len(frame) == 0:
        return resolved
    for col_name in columns:
        if resolved.get(col_name) != nw.Object:
            continue
        series = frame[col_name].drop_nulls()
        if len(series) > 0 and P._is_bare_date(series[0]):
            resolved[col_name] = nw.Date
    return resolved


def _negate_predicate_to_narwhals_expr(
    pred: SQLPredicate,
    schema: Mapping[str, nw.dtypes.DType],
) -> nw.Expr | None:
    """Negate *pred* under SQL 3-valued logic (NULL comparisons stay false, not true)."""
    if isinstance(pred, P.Not):
        return _predicate_to_narwhals_expr(pred.predicate, schema)
    if isinstance(pred, P.And):
        return _predicate_to_narwhals_expr(
            P.Or(tuple(P.Not(p) for p in pred.predicates)), schema
        )
    if isinstance(pred, P.Or):
        return _predicate_to_narwhals_expr(
            P.And(tuple(P.Not(p) for p in pred.predicates)), schema
        )
    if isinstance(pred, P.IsNull):
        return _predicate_to_narwhals_expr(
            P.IsNull(pred.column, negated=not pred.negated), schema
        )
    if isinstance(pred, P.Eq):
        if pred.value is None:
            return _predicate_to_narwhals_expr(
                P.IsNull(pred.column, negated=True), schema
            )
        return _predicate_to_narwhals_expr(
            P.Compare(pred.column, "!=", pred.value, column_type=pred.column_type),
            schema,
        )
    if isinstance(pred, P.Compare):
        op_flip = {"=": "!=", "!=": "=", "<": ">=", "<=": ">", ">": "<=", ">=": "<"}
        flipped = op_flip[pred.op]
        if flipped == "=":
            return _predicate_to_narwhals_expr(
                P.Eq(pred.column, pred.value, column_type=pred.column_type),
                schema,
            )
        return _predicate_to_narwhals_expr(
            P.Compare(pred.column, flipped, pred.value, column_type=pred.column_type),
            schema,
        )
    if isinstance(pred, P.In):
        if not pred.values:
            if pred.negated:
                return _always_false_expr(schema)
            return None
        col = nw.col(pred.column)
        non_null = [v for v in pred.values if v is not None]
        if not non_null:
            return col.is_null() if pred.negated else (~col.is_null())
        if pred.negated:
            return _predicate_to_narwhals_expr(
                P.In(pred.column, (*non_null, None), negated=False, column_type=pred.column_type),
                schema,
            )
        return _predicate_to_narwhals_expr(
            P.In(pred.column, tuple(non_null), negated=True, column_type=pred.column_type),
            schema,
        )
    inner = _predicate_to_narwhals_expr(pred, schema)
    if inner is None:
        return _always_false_expr(schema)
    return (~inner) & (~nw.col(pred.column).is_null())


def _predicate_to_narwhals_expr(
    pred: SQLPredicate,
    schema: Mapping[str, nw.dtypes.DType],
) -> nw.Expr | None:
    """Translate a typed :data:`SQLPredicate` to a Narwhals expression for non-SQL fallback."""
    if isinstance(pred, P.And):
        parts = [e for p in pred.predicates if (e := _predicate_to_narwhals_expr(p, schema)) is not None]
        if not parts:
            return None
        expr = parts[0]
        for part in parts[1:]:
            expr = expr & part
        return expr
    if isinstance(pred, P.Or):
        if not pred.predicates:
            return _always_false_expr(schema)
        parts = []
        for p in pred.predicates:
            e = _predicate_to_narwhals_expr(p, schema)
            if e is None:
                return None
            parts.append(e)
        expr = parts[0]
        for part in parts[1:]:
            expr = expr | part
        return expr
    if isinstance(pred, P.Not):
        return _negate_predicate_to_narwhals_expr(pred.predicate, schema)

    col = nw.col(pred.column)
    dtype = schema[pred.column]
    is_dt_col = isinstance(dtype, nw.Datetime) or dtype == nw.Datetime
    is_str_col = dtype == nw.String

    if isinstance(pred, P.IsNull):
        return (~col.is_null()) if pred.negated else col.is_null()

    if isinstance(pred, P.Contains):
        target = col.cast(nw.String)
        if pred.case_sensitive:
            return target.str.contains(pred.value, literal=True).fill_null(False)
        return target.str.to_lowercase().str.contains(pred.value.lower(), literal=True).fill_null(False)

    if isinstance(pred, P.Eq):
        val = pred.value
        if val is None:
            return col.is_null()
        if P._is_bare_date(val) and (is_dt_col or is_str_col):
            return _predicate_to_narwhals_expr(
                P.Between(pred.column, val, val, closed="both", column_type=pred.column_type),
                schema,
            )
        if is_str_col and isinstance(val, dt.datetime):
            spellings = _str_temporal_spellings(val)
            if len(spellings) > 1:
                return col.is_in(spellings).fill_null(False)
            return (col == spellings[0]).fill_null(False)
        aligned = _narwhals_align_temporal(val, dtype)
        return (col == aligned).fill_null(False)

    if isinstance(pred, P.Compare):
        val = pred.value
        op = pred.op
        if op == "=":
            return _predicate_to_narwhals_expr(P.Eq(pred.column, val, column_type=pred.column_type), schema)
        if op == "!=":
            if val is None:
                return ~col.is_null()
            if P._is_bare_date(val) and (is_dt_col or is_str_col):
                lo = val.isoformat() if is_str_col else _narwhals_align_temporal(val, dtype)
                lower = col < lo
                if val == dt.date.max:
                    return lower.fill_null(False)
                next_day = val + dt.timedelta(days=1)
                hi = next_day.isoformat() if is_str_col else _narwhals_align_temporal(next_day, dtype)
                return (lower | (col >= hi)).fill_null(False)
            if is_str_col and isinstance(val, dt.datetime):
                spellings = _str_temporal_spellings(val)
                if len(spellings) > 1:
                    return (~col.is_in(spellings).fill_null(False)) & (~col.is_null())
                return ((col != spellings[0]) & (~col.is_null())).fill_null(False)
            aligned = _narwhals_align_temporal(val, dtype)
            return ((col != aligned) & (~col.is_null())).fill_null(False)
        if P._is_bare_date(val) and (is_dt_col or is_str_col):
            if op == "<=":
                if val == dt.date.max:
                    return None
                next_day = val + dt.timedelta(days=1)
                hi = next_day.isoformat() if is_str_col else _narwhals_align_temporal(next_day, dtype)
                return (col < hi).fill_null(False)
            if op == ">":
                if val == dt.date.max:
                    return _always_false_expr(schema)
                next_day = val + dt.timedelta(days=1)
                hi = next_day.isoformat() if is_str_col else _narwhals_align_temporal(next_day, dtype)
                return (col >= hi).fill_null(False)
        if is_str_col:
            aligned = _str_bound_value(val, bare_date_if_midnight=(op in (">=", "<")))
        else:
            aligned = _narwhals_align_temporal(val, dtype)
        if op == "<":
            return (col < aligned).fill_null(False)
        if op == "<=":
            return (col <= aligned).fill_null(False)
        if op == ">":
            return (col > aligned).fill_null(False)
        return (col >= aligned).fill_null(False)

    if isinstance(pred, P.Between):
        start, end = pred.start, pred.end
        if start is None and end is None:
            return None
        start_in = pred.closed in ("both", "left")
        end_in = pred.closed in ("both", "right")
        if is_dt_col or is_str_col:
            start, start_in, end, end_in, empty = P._day_bounds(start, start_in, end, end_in)
            if empty:
                return _always_false_expr(schema)
        parts = []
        if start is not None:
            lo = (
                _str_bound_value(start, bare_date_if_midnight=start_in)
                if is_str_col
                else _narwhals_align_temporal(start, dtype)
            )
            parts.append((col >= lo) if start_in else (col > lo))
        if end is not None:
            hi = (
                _str_bound_value(end, bare_date_if_midnight=not end_in)
                if is_str_col
                else _narwhals_align_temporal(end, dtype)
            )
            parts.append((col <= hi) if end_in else (col < hi))
        if not parts:
            return None
        expr = parts[0]
        for part in parts[1:]:
            expr = expr & part
        return expr.fill_null(False)

    if isinstance(pred, P.In):
        vals = pred.values
        if not vals:
            return None if pred.negated else _always_false_expr(schema)
        has_null = any(v is None for v in vals)
        if is_str_col:
            non_null: list[Any] = []
            for v in vals:
                if v is None:
                    continue
                if P._is_bare_date(v):
                    non_null.extend(_str_temporal_spellings(dt.datetime.combine(v, dt.time())))
                else:
                    non_null.extend(_str_temporal_spellings(v))
        else:
            non_null = [_narwhals_align_temporal(v, dtype) for v in vals if v is not None]
        if not non_null:
            return (~col.is_null()) if pred.negated else col.is_null()
        if pred.negated:
            return (~col.is_in(non_null).fill_null(False)) & (~col.is_null())
        in_expr = col.is_in(non_null).fill_null(False)
        return (in_expr | col.is_null()) if has_null else in_expr

    raise TypeError(f"Unsupported predicate type {type(pred).__name__}.")


def filter_frame(
    frame: nw.DataFrame[Any] | nw.LazyFrame[Any],
    predicates: Sequence[SQLPredicate],
) -> nw.DataFrame[Any] | nw.LazyFrame[Any]:
    if not predicates:
        return frame
    nw_schema = frame.collect_schema()
    combined = P.And(tuple(predicates))
    if not nw_schema:
        return frame if _eval_columnless(combined) else frame.head(0)
    resolved_schema = _resolve_object_date_schema(frame, nw_schema, set(combined.columns))
    expr = _predicate_to_narwhals_expr(combined, resolved_schema)
    if expr is None:
        return frame
    return frame.filter(expr)


def parse_temporal_frame(sql_transforms: Sequence[SQLTransform], data: Any) -> Any:
    """Convert SQLite TEXT truncated-date columns of a ``MetricAggregate`` to timestamps."""
    step = next((t for t in sql_transforms if isinstance(t, MetricAggregate)), None)
    if step is None or not isinstance(data, pd.DataFrame):
        return data
    text_cols = [
        c for c in step.temporal
        if c in data.columns and not pd.api.types.is_datetime64_any_dtype(data[c])
    ]
    if not text_cols:
        return data
    data = data.copy()
    for col in text_cols:
        data[col] = pd.to_datetime(data[col])
    return data


def truncated_metric_column(
    transform: MetricAggregate,
    col: str,
    dialect: str | None,
) -> tuple[str, exp.Expression] | None:
    """Return ``(base_column, trunc_expr)`` if *col* is a grain-truncated column time dimension."""
    if col not in transform.temporal:
        return None
    read_dialect = P.normalize_dialect(transform.read or dialect)
    base_cols = set(transform.columns)
    for name, expr_text in transform.dimensions:
        if name != col:
            continue
        try:
            parsed = sqlglot.parse_one(expr_text, read=read_dialect).unalias()
        except Exception:
            return None
        if isinstance(parsed, exp.Column) and not parsed.table:
            return None
        raw_col = P.extract_truncated_column(parsed, unwrap_cast=False)
        if raw_col is not None and not raw_col.table and raw_col.name in base_cols:
            return raw_col.name, parsed
    return None


def _is_range_predicate(pred: SQLPredicate) -> bool:
    return isinstance(pred, P.Between) or (isinstance(pred, P.Compare) and pred.op in ("<", "<=", ">", ">="))


def _leaves(pred: SQLPredicate) -> list[SQLPredicate]:
    """Return the predicates an ``And``/``Or``/``Not`` is built from, or *pred* on its own."""
    if isinstance(pred, P.Not):
        return _leaves(pred.predicate)
    if isinstance(pred, (P.And, P.Or)):
        return [leaf for part in pred.predicates for leaf in _leaves(part)]
    return [pred]


def _filters_rows(pred: SQLPredicate) -> bool:
    """Whether *pred* is a range that filters a time dimension's own times instead of whole buckets."""
    return _is_range_predicate(pred) and not getattr(pred, "bucket", False)


def _ranges_on_rows(pred: SQLPredicate, names: Mapping[str, str]) -> SQLPredicate:
    """Return *pred* with the ranges that filter rows renamed to the column *names* gives for their dimension."""
    if isinstance(pred, P.Not):
        return P.Not(_ranges_on_rows(pred.predicate, names))
    if isinstance(pred, (P.And, P.Or)):
        return type(pred)(tuple(_ranges_on_rows(part, names) for part in pred.predicates))
    return replace(pred, column=names[pred.column]) if _filters_rows(pred) and pred.column in names else pred


def split_metric_predicates(
    transform: MetricAggregate,
    predicates: Sequence[SQLPredicate],
    dialect: str | None,
) -> tuple[
    list[tuple[list[SQLPredicate], dict[str, exp.Expression]]], list[SQLPredicate], list[tuple[SQLPredicate, str]]
]:
    """Split *predicates* into pre-aggregation push groups, post-aggregation predicates and those that fit neither.

    A range predicate on a grain-truncated column time dimension filters the
    raw column's own times before aggregation, so a range spanning the column
    keeps every bucket and partial weeks keep their in-range rows. Point/set
    predicates and expression-based dimensions filter on the truncation
    expression below ``GROUP BY`` so whole buckets are kept, as does a
    ``Between`` with ``bucket`` set.

    An ``Or`` or ``Not`` cannot be split, so all of it filters before the
    aggregation when every column allows it, each member as it would on its
    own. One that combines a condition on the rows with a measure is returned
    in the last list, with the reason.
    """
    read_dialect = P.normalize_dialect(transform.read or dialect)
    dims: dict[str, exp.Expression] = {}
    trunc_raw: dict[str, exp.Column] = {}
    base_cols = set(transform.columns)
    temporal = set(transform.temporal)
    for name, expr_text in transform.dimensions:
        try:
            parsed = sqlglot.parse_one(expr_text, read=read_dialect).unalias()
        except Exception:
            continue
        if isinstance(parsed, exp.Column) and not parsed.table:
            dims[name] = parsed
        elif P.extract_truncated_column(parsed) is not None:
            dims[name] = parsed
            if name in temporal:
                raw_col = P.extract_truncated_column(parsed, unwrap_cast=False)
                if raw_col is not None and not raw_col.table and raw_col.name in base_cols:
                    trunc_raw[name] = exp.Column(this=exp.Identifier(this=raw_col.name, quoted=True))

    outputs = {name for name, _ in transform.dimensions} | {name for name, _ in transform.measures}
    before_raw: list[SQLPredicate] = []
    # By the raw column's name, as the source can have another column with the dimension's name.
    raw_names = {name: raw.name for name, raw in trunc_raw.items()}
    before_dim: list[SQLPredicate] = []
    dim_map: dict[str, exp.Expression] = {}
    after: list[SQLPredicate] = []
    blocked: list[tuple[SQLPredicate, str]] = []
    for pred in predicates:
        cols = pred.columns
        if isinstance(pred, (P.And, P.Or, P.Not)):
            leaves = _leaves(pred)
            row_dims = {leaf.column for leaf in leaves if _filters_rows(leaf)} & trunc_raw.keys()
            if row_dims and len(cols) == 1 and all(map(_filters_rows, leaves)):
                before_raw.append(_ranges_on_rows(pred, raw_names))
                continue
            if cols and cols <= (base_cols - outputs) | dims.keys():
                names: dict[str, str] = {}
                for name in row_dims:
                    # A name of its own, as the same predicate can also pick whole buckets of the dimension.
                    alias = f"__rows_{name}"
                    while alias in base_cols | outputs:
                        alias = f"_{alias}"
                    names[name] = alias
                    dim_map[alias] = trunc_raw[name]
                before_dim.append(_ranges_on_rows(pred, names))
                dim_map.update({name: dims[name] for name in cols if name in dims})
                continue
            if row_dims or cols & (base_cols - outputs):
                blocked.append((pred, "cannot combine a filter on rows with a filter on an aggregated column"))
                continue
        if isinstance(pred, P.Within) and cols <= (base_cols - outputs) | dims.keys():
            before_dim.append(pred)
            dim_map.update({name: dims[name] for name in cols if name in dims})
            continue
        if len(cols) == 1:
            col = next(iter(cols))
            if col in trunc_raw and _filters_rows(pred):
                before_raw.append(_ranges_on_rows(pred, raw_names))
                continue
            if col in dims:
                before_dim.append(pred)
                dim_map[col] = dims[col]
                continue
            if col not in outputs and col in base_cols:
                before_dim.append(pred)
                continue
        after.append(pred)

    groups: list[tuple[list[SQLPredicate], dict[str, exp.Expression]]] = []
    if before_raw:
        groups.append((before_raw, {}))
    if before_dim:
        groups.append((before_dim, dim_map))
    return groups, after, blocked


def split_groupby_predicates(
    transform: SQLGroupBy,
    predicates: Sequence[SQLPredicate],
) -> tuple[list[SQLPredicate], list[SQLPredicate]]:
    """Split *predicates* into those that can filter before a ``SQLGroupBy`` and those after it."""
    by_set = set(transform.by)
    agg_cols: set[str] = set()
    for cols in transform.aggregates.values():
        if isinstance(cols, str):
            agg_cols.add(cols)
        else:
            agg_cols.update(cols)
    outputs = by_set | agg_cols
    before: list[SQLPredicate] = []
    after: list[SQLPredicate] = []
    for pred in predicates:
        cols = pred.columns
        if (len(cols) == 1 and (next(iter(cols)) in by_set or next(iter(cols)) not in outputs)) or (
            len(cols) > 1 and (cols <= by_set or (isinstance(pred, (P.Within, P.And, P.Or, P.Not)) and cols.isdisjoint(agg_cols)))
        ):
            before.append(pred)
        else:
            after.append(pred)
    return before, after


def apply_prefilter_predicates(
    sql_in: str,
    transform: SQLPreFilter,
    predicates: Sequence[SQLPredicate],
    dialect: str | None,
    column_types: Mapping[str, ColumnType],
    output_names: set[str],
) -> tuple[str, list[SQLPredicate], list[tuple[SQLPredicate, str]]]:
    """Apply *transform* and filter the tables its query reads on columns its result does not have.

    The transform's ``prefilter_tables`` maps each table the query reads to
    its columns. A filter only narrows the plain references to them in the
    FROM and JOINs of the SELECTs whose rows are the result, one in each
    of them (see ``OuterRelations``), so a total a subquery, a CTE or the
    right side of an EXCEPT reads keeps every row. It is combined with the
    transform's own filter of the same reference into one subquery.
    Returns the new SQL, the predicates left for the result, and the
    predicates that could not be pushed, each with the reason.
    """
    tables = transform.prefilter_tables
    owned: list[tuple[SQLPredicate, str]] = []
    remaining: list[SQLPredicate] = []
    for pred in predicates:
        cols = pred.columns
        if len(cols) == 1 and (col := next(iter(cols))) not in output_names:
            if any(col in tcols for tcols in tables.values()):
                owned.append((pred, col))
                continue
        remaining.append(pred)

    if not owned:
        return transform.apply(sql_in), remaining, []

    ast = sqlglot.parse_one(sql_in, read=dialect)
    relations = OuterRelations(ast, tables)
    pushed: dict[int, list[SQLPredicate]] = {}
    unapplied: list[tuple[SQLPredicate, str]] = []
    for pred, col in owned:
        owners = relations.owners(col)
        if owners is None:
            unapplied.append((pred, f"more than one table the query reads has {col!r}"))
        elif not owners:
            unapplied.append((pred, f"cannot push filter on {col!r} into the tables the query reads"))
        for _, table in owners or ():
            pushed.setdefault(id(table), []).append(pred)

    if not pushed:
        return transform.apply(sql_in), remaining, unapplied
    for name, table in relations.references():
        wheres = [where for where in (
            transform.prefilter_where(name),
            P.compile_predicates(pushed.get(id(table), ()), dialect=dialect, column_types=column_types),
        ) if where is not None]
        if wheres:
            relations.wrap(table, exp.and_(*wheres))
    return ast.sql(dialect=dialect), remaining, unapplied
