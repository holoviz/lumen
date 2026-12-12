from __future__ import annotations

import copy
import datetime as dt
import hashlib
import math
import re
import sys
import threading
import types
import weakref

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from functools import partial
from itertools import product
from typing import (
    TYPE_CHECKING, Any, ClassVar, Literal,
)

import narwhals as nw
import numpy as np
import pandas as pd
import panel as pn
import param  # type: ignore
import sqlglot
import tqdm  # type: ignore

from holoviews import Dataset  # type: ignore
from panel.io.document import unlocked
from panel.io.state import state as pn_state
from panel.layout import Column, Row
from panel.param import Param
from panel.viewable import Viewer
from panel.widgets import Tabulator, Widget
from sqlglot import exp

from .base import Component
from .filters.base import Filter, ParamFilter, WidgetFilter
from .sources.base import BaseSQLSource, Source
from .state import state
from .transforms.base import Columns, Filter as FilterTransform, Transform
from .transforms.sql import (
    NO_BOOLEAN_LITERALS, MetricAggregate, SQLColumns, SQLFilter, SQLGroupBy,
    SQLLimit, SQLTransform,
)
from .util import (
    DATAFRAME_BACKENDS, VARIABLE_RE, as_narwhals, as_pandas, catch_and_notify,
    collect_lazy, get_dataframe_schema, is_narwhals, is_ref, to_backend,
)
from .validation import ValidationError, match_suggestion_message

if TYPE_CHECKING:
    from panel_flowdash.queryable import ColumnMeta, Predicate, UnappliedFilter

    from .ai.answer import Answer, Answers
    from .ai.llm import Llm
    from .data.predicates import ColumnType, SQLPredicate


# ---------------------------------------------------------------------------
# Per-source bounded LRU query cache (deduplicates shared upstream + filters)
# ---------------------------------------------------------------------------

_QUERY_CACHE_MAX_ENTRIES = 128


class _SourceQueryCache:
    """Thread-safe bounded LRU cache tied to one Source instance."""

    def __init__(self, generation: int = 0, max_entries: int = _QUERY_CACHE_MAX_ENTRIES) -> None:
        self.lock = threading.RLock()
        self.generation = generation
        self.max_entries = max_entries
        self.entries: OrderedDict[tuple[str, str], Any] = OrderedDict()

    def get(self, key: tuple[str, str], generation: int) -> tuple[bool, Any]:
        with self.lock:
            if self.generation != generation:
                self.entries.clear()
                self.generation = generation
                return False, None
            if key not in self.entries:
                return False, None
            self.entries.move_to_end(key)
            return True, self.entries[key]

    def set(self, key: tuple[str, str], value: Any, generation: int) -> None:
        with self.lock:
            if self.generation != generation:
                self.entries.clear()
                self.generation = generation
            self.entries[key] = value
            self.entries.move_to_end(key)
            while len(self.entries) > self.max_entries:
                self.entries.popitem(last=False)


_QUERY_CACHE_LOCK = threading.RLock()
_QUERY_CACHE: weakref.WeakKeyDictionary[Source, _SourceQueryCache] = weakref.WeakKeyDictionary()


def _source_query_cache(source: Source) -> _SourceQueryCache:
    with _QUERY_CACHE_LOCK:
        cache = _QUERY_CACHE.get(source)
        if cache is None:
            cache = _SourceQueryCache(generation=getattr(source, "_cache_generation", 0))
            _QUERY_CACHE[source] = cache
        return cache


def clear_query_cache(source: Source | None = None) -> None:
    """Clear the Pipeline query deduplication cache for *source*, or for all sources."""
    with _QUERY_CACHE_LOCK:
        if source is None:
            _QUERY_CACHE.clear()
        else:
            _QUERY_CACHE.pop(source, None)


def _sql_digest(sql: str) -> str:
    return hashlib.sha256(sql.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Dual-compatible Pipeline.schema (dict access + callable Queryable.schema())
# ---------------------------------------------------------------------------


class _PipelineSchema(dict):
    """Dict subclass storing the Lumen JSON schema while also implementing
    ``pipeline.schema() -> dict[str, ColumnMeta]`` for FlowDash's ``Queryable``.
    """

    def __init__(self, data: Mapping[str, Any] = (), owner: Pipeline | None = None) -> None:
        super().__init__(data)
        self._owner: weakref.ref[Pipeline] | None = weakref.ref(owner) if owner is not None else None

    def _invalidate(self) -> None:
        owner = self._owner() if self._owner is not None else None
        if owner is not None:
            owner._column_meta_cache = None

    def __call__(self) -> dict[str, ColumnMeta]:
        owner = self._owner() if self._owner is not None else None
        if owner is None:
            return _json_schema_to_column_meta(self, source=None, table=None)
        return owner._queryable_schema()

    def __setitem__(self, key: Any, value: Any) -> None:
        super().__setitem__(key, value)
        self._invalidate()

    def __delitem__(self, key: Any) -> None:
        super().__delitem__(key)
        self._invalidate()

    def update(self, *args: Any, **kwargs: Any) -> None:
        super().update(*args, **kwargs)
        self._invalidate()

    def pop(self, *args: Any) -> Any:
        result = super().pop(*args)
        self._invalidate()
        return result

    def clear(self) -> None:
        super().clear()
        self._invalidate()

    def setdefault(self, key: Any, default: Any = None) -> Any:
        existed = key in self
        result = super().setdefault(key, default)
        if not existed:
            self._invalidate()
        return result

    def __deepcopy__(self, memo: dict[int, Any]) -> dict[str, Any]:
        return copy.deepcopy(dict(self), memo)

    def __reduce__(self) -> tuple[type[dict], tuple[dict[str, Any]]]:
        return (dict, (dict(self),))


class _SchemaParam(param.Dict):
    """``param.Dict`` descriptor wrapping assigned dicts in :class:`_PipelineSchema`."""

    def __set__(self, obj: Any, val: Any) -> None:
        if obj is not None and isinstance(val, dict):
            val = _PipelineSchema(val, owner=obj)
        super().__set__(obj, val)
        if obj is not None:
            obj._column_meta_cache = None


# ---------------------------------------------------------------------------
# ColumnMeta & Narwhals / xarray helpers for Pipeline Queryable
# ---------------------------------------------------------------------------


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


def _preds():
    """Deferred import of :mod:`lumen.data.predicates` to avoid circular import with ``lumen.data``."""
    from .data import predicates
    return predicates


def _json_schema_to_column_meta(
    raw_schema: Mapping[str, Any],
    *,
    source: Source | None,
    table: str | None,
) -> dict[str, ColumnMeta]:
    from panel_flowdash.queryable import ColumnMeta

    preds = _preds()
    dialect = preds.normalize_dialect(getattr(source, "dialect", None)) if source is not None else None
    col_meta_map = _source_column_metadata(source, table)
    ds = getattr(source, "dataset", None) if source is not None else None

    result: dict[str, ColumnMeta] = {}
    for col, spec in raw_schema.items():
        if col == "__len__":
            continue
        col_name = str(col)
        spec_dict = spec if isinstance(spec, Mapping) else {}
        col_type = preds.normalize_column_type(spec_dict, dialect=dialect)

        if col_type == "timestamp":
            kind = "datetime"
        elif col_type == "text_date":
            # Detect whether SQLite TEXT dates include time components.
            enums = [v for v in (spec_dict.get("enum") or ()) if isinstance(v, str)]
            has_time = any((" " in v or "T" in v) for v in enums[:20])
            kind = "datetime" if (has_time or spec_dict.get("format") == "datetime") else "date"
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

        meta_entry = col_meta_map.get(col_name, {})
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


def _snap_nearest_coord(ds: Any, col: str, values: tuple[Any, ...]) -> tuple[Any, ...]:
    """Snap target value(s) to the nearest value on 1D xarray coordinate *col*."""
    preds = _preds()
    coord = ds.coords[col]
    raw_vals = np.asarray(coord.values)
    if raw_vals.size == 0:
        return values
    snapped: list[Any] = []
    is_dt = np.issubdtype(raw_vals.dtype, np.datetime64)
    for v in values:
        v = preds.unwrap_scalar(v)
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
        snapped.append(preds.unwrap_scalar(raw_vals[idx]))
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
        if _preds()._is_bare_date(value):
            value = dt.datetime.combine(value, dt.time())
        if isinstance(value, dt.datetime):
            tz_name = getattr(dtype, "time_zone", None)
            if tz_name is not None:
                from panel_flowdash.queryable import _zone
                tz = _zone(tz_name)
                if value.tzinfo is None:
                    return value.replace(tzinfo=dt.UTC).astimezone(tz)
                return value.astimezone(tz)
            if value.tzinfo is not None:
                return value.astimezone(dt.UTC).replace(tzinfo=None)
    return value


def _negate_predicate_to_narwhals_expr(
    pred: SQLPredicate,
    schema: Mapping[str, nw.dtypes.DType],
) -> nw.Expr | None:
    """Negate *pred* under SQL 3-valued logic (NULL comparisons stay false, not true)."""
    preds = _preds()
    if isinstance(pred, preds.Not):
        return _predicate_to_narwhals_expr(pred.predicate, schema)
    if isinstance(pred, preds.And):
        return _predicate_to_narwhals_expr(
            preds.Or(tuple(preds.Not(p) for p in pred.predicates)), schema
        )
    if isinstance(pred, preds.Or):
        return _predicate_to_narwhals_expr(
            preds.And(tuple(preds.Not(p) for p in pred.predicates)), schema
        )
    if isinstance(pred, preds.IsNull):
        return _predicate_to_narwhals_expr(
            preds.IsNull(pred.column, negated=not pred.negated), schema
        )
    if isinstance(pred, preds.Eq):
        if pred.value is None:
            return _predicate_to_narwhals_expr(
                preds.IsNull(pred.column, negated=True), schema
            )
        return _predicate_to_narwhals_expr(
            preds.Compare(pred.column, "!=", pred.value, column_type=pred.column_type),
            schema,
        )
    if isinstance(pred, preds.Compare):
        op_flip = {"=": "!=", "!=": "=", "<": ">=", "<=": ">", ">": "<=", ">=": "<"}
        flipped = op_flip[pred.op]
        if flipped == "=":
            return _predicate_to_narwhals_expr(
                preds.Eq(pred.column, pred.value, column_type=pred.column_type),
                schema,
            )
        return _predicate_to_narwhals_expr(
            preds.Compare(pred.column, flipped, pred.value, column_type=pred.column_type),
            schema,
        )
    if isinstance(pred, preds.In):
        if not pred.values:
            if pred.negated:
                first_col = next(iter(schema))
                return nw.col(first_col).is_null() & (~nw.col(first_col).is_null())
            return None
        col = nw.col(pred.column)
        non_null = [v for v in pred.values if v is not None]
        if not non_null:
            return col.is_null() if pred.negated else (~col.is_null())
        if pred.negated:
            return _predicate_to_narwhals_expr(
                preds.In(pred.column, (*non_null, None), negated=False, column_type=pred.column_type),
                schema,
            )
        return _predicate_to_narwhals_expr(
            preds.In(pred.column, tuple(non_null), negated=True, column_type=pred.column_type),
            schema,
        )
    inner = _predicate_to_narwhals_expr(pred, schema)
    if inner is None:
        first_col = next(iter(schema))
        return nw.col(first_col).is_null() & (~nw.col(first_col).is_null())
    return (~inner) & (~nw.col(pred.column).is_null())


def _predicate_to_narwhals_expr(
    pred: SQLPredicate,
    schema: Mapping[str, nw.dtypes.DType],
) -> nw.Expr | None:
    """Translate a typed :data:`SQLPredicate` to a Narwhals expression for non-SQL fallback."""
    preds = _preds()
    if isinstance(pred, preds.And):
        parts = [e for p in pred.predicates if (e := _predicate_to_narwhals_expr(p, schema)) is not None]
        if not parts:
            return None
        expr = parts[0]
        for part in parts[1:]:
            expr = expr & part
        return expr
    if isinstance(pred, preds.Or):
        if not pred.predicates:
            first_col = next(iter(schema))
            return nw.col(first_col).is_null() & (~nw.col(first_col).is_null())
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
    if isinstance(pred, preds.Not):
        return _negate_predicate_to_narwhals_expr(pred.predicate, schema)

    col = nw.col(pred.column)
    dtype = schema[pred.column]

    if isinstance(pred, preds.IsNull):
        return (~col.is_null()) if pred.negated else col.is_null()

    if isinstance(pred, preds.Contains):
        target = col.cast(nw.String)
        if pred.case_sensitive:
            return target.str.contains(pred.value, literal=True).fill_null(False)
        return target.str.to_lowercase().str.contains(pred.value.lower(), literal=True).fill_null(False)

    if isinstance(pred, preds.Eq):
        val = pred.value
        if val is None:
            return col.is_null()
        if preds._is_bare_date(val) and (isinstance(dtype, nw.Datetime) or dtype == nw.Datetime):
            return _predicate_to_narwhals_expr(
                preds.Between(pred.column, val, val, closed="both", column_type=pred.column_type),
                schema,
            )
        aligned = _narwhals_align_temporal(val, dtype)
        return (col == aligned).fill_null(False)

    if isinstance(pred, preds.Compare):
        val = pred.value
        op = pred.op
        if op == "=":
            return _predicate_to_narwhals_expr(preds.Eq(pred.column, val, column_type=pred.column_type), schema)
        if op == "!=":
            if val is None:
                return ~col.is_null()
            if preds._is_bare_date(val) and (isinstance(dtype, nw.Datetime) or dtype == nw.Datetime):
                lo = _narwhals_align_temporal(val, dtype)
                lower = col < lo
                if val == dt.date.max:
                    return lower.fill_null(False)
                hi = _narwhals_align_temporal(val + dt.timedelta(days=1), dtype)
                return (lower | (col >= hi)).fill_null(False)
            aligned = _narwhals_align_temporal(val, dtype)
            return ((col != aligned) & (~col.is_null())).fill_null(False)
        if preds._is_bare_date(val) and (isinstance(dtype, nw.Datetime) or dtype == nw.Datetime):
            if op == "<=":
                if val == dt.date.max:
                    return None
                next_day = _narwhals_align_temporal(val + dt.timedelta(days=1), dtype)
                return (col < next_day).fill_null(False)
            if op == ">":
                if val == dt.date.max:
                    return col.is_null() & (~col.is_null())
                next_day = _narwhals_align_temporal(val + dt.timedelta(days=1), dtype)
                return (col >= next_day).fill_null(False)
        aligned = _narwhals_align_temporal(val, dtype)
        if op == "<":
            return (col < aligned).fill_null(False)
        if op == "<=":
            return (col <= aligned).fill_null(False)
        if op == ">":
            return (col > aligned).fill_null(False)
        return (col >= aligned).fill_null(False)

    if isinstance(pred, preds.Between):
        start, end = pred.start, pred.end
        if start is None and end is None:
            return None
        start_in = pred.closed in ("both", "left")
        end_in = pred.closed in ("both", "right")
        if isinstance(dtype, nw.Datetime) or dtype in (nw.Datetime, nw.String):
            start, start_in, end, end_in, empty = preds._day_bounds(start, start_in, end, end_in)
            if empty:
                return col.is_null() & (~col.is_null())
        parts = []
        if start is not None:
            lo = _narwhals_align_temporal(start, dtype)
            parts.append((col >= lo) if start_in else (col > lo))
        if end is not None:
            hi = _narwhals_align_temporal(end, dtype)
            parts.append((col <= hi) if end_in else (col < hi))
        if not parts:
            return None
        expr = parts[0]
        for part in parts[1:]:
            expr = expr & part
        return expr.fill_null(False)

    if isinstance(pred, preds.In):
        vals = pred.values
        if not vals:
            return None if pred.negated else (col.is_null() & (~col.is_null()))
        has_null = any(v is None for v in vals)
        non_null = [_narwhals_align_temporal(v, dtype) for v in vals if v is not None]
        if not non_null:
            return (~col.is_null()) if pred.negated else col.is_null()
        if pred.negated:
            return (~col.is_in(non_null).fill_null(False)) & (~col.is_null())
        in_expr = col.is_in(non_null).fill_null(False)
        return (in_expr | col.is_null()) if has_null else in_expr

    raise TypeError(f"Unsupported predicate type {type(pred).__name__}.")


def _filter_narwhals_with_predicates(
    frame: nw.DataFrame[Any] | nw.LazyFrame[Any],
    predicates: Sequence[SQLPredicate],
) -> nw.DataFrame[Any] | nw.LazyFrame[Any]:
    if not predicates:
        return frame
    nw_schema = frame.collect_schema()
    expr = _predicate_to_narwhals_expr(_preds().And(tuple(predicates)), nw_schema)
    if expr is None:
        return frame
    return frame.filter(expr)


def _parse_temporal_frame(sql_transforms: Sequence[SQLTransform], data: Any) -> Any:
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


def auto_filters(schema: dict[str, dict[str, Any]]) -> list[dict[str, str]]:
    """
    Automatically generates filter specifications from a schema.

    Arguments
    ---------
    schema:
      A schema describing the types of various fields.

    Returns
    -------
    filter_specs: A list of filter specifications.
    """
    filters = {}
    for field, fschema in schema.items():
        if field == '__len__':
            continue
        ftype = fschema['type']
        if ftype in ('number', 'integer'):
            fmin = fschema['inclusiveMinimum']
            fmax = fschema['inclusiveMaximum']
            if (fmin == fmax or not np.isfinite(fmin) or not np.isfinite(fmax)):
                continue
        elif ftype == 'enum' and len(fschema['enum']):
            continue
        filters[field] = {'type': 'widget', 'field': field}
    return filters


class DataFrame(param.DataFrame):
    """
    DataFrame parameter that resolves data on access.

    param.DataFrame is a ClassSelector on pandas.DataFrame, which would reject
    a frame from any other dataframe library before a Source could hand one
    over, so the check is widened to anything narwhals can read.
    """

    def _validate(self, val):
        if val is None or isinstance(val, pd.DataFrame):
            super()._validate(val)
        elif not is_narwhals(as_narwhals(val)):
            raise ValueError(
                f'{self.name!r} expects a pandas DataFrame or a frame from a '
                f'dataframe library narwhals supports, not {type(val).__name__}.'
            )

    def __get__(self, obj, objtype):
        if obj is not None:
            # Param 1.x compat
            if hasattr(self, '_internal_name'):
                internal_is_None = obj.__dict__.get(self._internal_name) is None
            else:
                internal_is_None = obj._param__private.values.get(self.name) is None
            if internal_is_None or (obj._stale and obj.auto_update):
                obj._update_data(force=True)
        return super().__get__(obj, objtype)


def expand_queries(values, groups=('filters', 'variables')):
    spec_groups = []
    for group in groups:
        if group in values:
            var_names, var_values = zip(*values[group].items(), strict=False)
            variable_space = (dict(zip(var_names, vs, strict=False)) for vs in product(*var_values))
        else:
            variable_space = [{}]
        spec_groups.append(list(variable_space))
    return [dict(zip(groups, group, strict=False)) for group in product(*spec_groups)]


class Pipeline(Viewer, Component):
    """
    `Pipeline` encapsulates filters and transformations applied to a
    :class:`lumen.sources.base.Source` table.

    A `Pipeline` ingests data from a
    :class:`lumen.sources.base.Source` table or another `Pipeline`
    applying the declared :class:`lumen.filters.base.Filter`,
    :class:`lumen.transforms.base.Transform` and
    :class:`lumen.transforms.sql.SQLTransform` definitions. It can be
    used to drive one or more visual outputs or leveraged as a
    standalone component to encapsulate multiple data processing
    steps.
    """

    data = DataFrame(doc="The current data on this source.")

    schema = _SchemaParam(doc="The schema of the input data (dict; also callable for Queryable.schema()).")

    predicates = param.ClassSelector(class_=tuple, default=(), doc="""
        Immutable tuple of typed :data:`lumen.data.predicates.SQLPredicate`
        filters attached to this pipeline via :meth:`apply_filters`."""
    )

    dataframe_backend = param.Selector(default=None, objects=[None, *DATAFRAME_BACKENDS], doc="""
        The dataframe library `Pipeline.data` is returned as. Leave unset to
        get whatever the Source produced, which avoids a conversion."""
    )

    auto_update = param.Boolean(default=True, constant=True, doc="""
        Whether changes in filters, transforms and references automatically
        trigger updates in the data or whether an update has to be triggered
        manually using the update event or the update button in the UI."""
    )

    source = param.ClassSelector(class_=Source, doc="""
        The Source this pipeline is fed by."""
    )

    pipeline = param.ClassSelector(class_=None, doc="""
        Optionally a pipeline may be chained to another pipeline."""
    )

    filters = param.List(item_type=Filter, doc="""
        A list of Filters to apply to the source data."""
    )

    sql_transforms = param.List(item_type=SQLTransform, doc="""
        A list of SQLTransforms to apply to the source data."""
    )

    sql_pushdown = param.Boolean(default=True, doc="""
        Whether to narrow the query to the columns the transforms actually
        need when the Source supports SQL, instead of fetching every column
        and projecting in pandas. Only applied where the result is provably
        identical; set to False to always fetch the full table."""
    )

    transforms = param.List(item_type=Transform, doc="""
        A list of Transforms to apply to the source data."""
    )

    table = param.String(doc="""
        The name of the table driving this pipeline."""
    )

    update = param.Event(label='Apply update', doc="""
        Update event trigger (if manual update is set)."""
    )

    _stale = param.Boolean(default=False, precedence=-1, doc="""
        Whether the pipeline is stale."""
    )

    _internal_params: ClassVar[list[str]] = ['data', 'name', 'schema', '_stale', 'predicates']
    _required_fields: ClassVar[list[str | tuple[str, str]]] = [('source', 'pipeline')]
    _valid_keys: ClassVar[list[str] | Literal['params'] | None] = 'params'

    def __init__(self, *, source, table, schema=None, filters=None, _lean: bool = False, **params):
        if schema is None:
            schema = source.get_schema(table)
        if filters == 'auto':
            filters = [
                Filter.from_spec(filt, source_schema={table: schema})
                for filt in auto_filters(schema).values()
            ]
        elif filters is None:
            filters = []
        if any(isinstance(t, SQLTransform) for t in params.get('transforms') or []):
            raise TypeError('Pipeline.transforms must be regular Transform components, not SQLTransform.')
        if 'predicates' in params and params['predicates'] is not None:
            params['predicates'] = tuple(params['predicates'])
        self._update_widget_instance = None
        self._loading = False
        self._initialized = False
        self._column_meta_cache: dict[str, ColumnMeta] | None = None
        super().__init__(source=source, table=table, filters=filters, schema=schema, **params)
        self._initialized = True
        if not _lean:
            self._init_callbacks()

    @property
    def _update_widget(self):
        if self._update_widget_instance is None:
            self._update_widget_instance = Param(
                self.param['update'], widgets={'update': {'color': 'success'}}
            )[0]
            if self._stale:
                self._update_widget_instance.color = 'warning'
        return self._update_widget_instance

    def _update_stale(self, event):
        if event.new:
            self._stale = event.new

    @param.depends('_stale', watch=True)
    def _handle_stale(self):
        if self._update_widget_instance is not None:
            self._update_widget_instance.color = 'warning' if self._stale else 'success'

    def _init_callbacks(self):
        self.param.watch(self._update_data, ['filters', 'sql_transforms', 'transforms', 'table', 'update'])
        self.param.watch(self._sync_source, 'source')
        self._source_watcher = self.source.param.watch(self._update_data, self.source._reload_params)
        for filt in self.filters:
            filt.param.watch(self._update_data, ['value'])
        for transform in self.transforms+self.sql_transforms:
            transform.param.watch(self._update_data, list(transform.param))
            for fp in transform._field_params:
                if isinstance(transform.param[fp], param.Selector):
                    transform.param[fp].objects = list(self.schema)
        if self.pipeline is not None:
            self.pipeline.param.watch(self._update_stale, '_stale')
            self.pipeline.param.watch(self._update_data, 'data')

    def _sync_source(self, event):
        event.old.param.unwatch(self._source_watcher)
        self._source_watcher = self.source.param.watch(self._update_data, self.source._reload_params)
        self._update_data()

    def _update_refs(self, *events: param.parameterized.Event):
        self._update_data()

    def ask(
        self, question: str, *, llm: Llm | None = None, agents: list | None = None, confirm: bool = False,
        returns: Any = None,
    ) -> Answer:
        """
        Ask this pipeline's table a question with Lumen AI and return the Answer.

        ``llm`` defaults to the first provider with an API key set, and
        ``agents`` to the ones :func:`lumen.ai.answer.ask` picks for the data.
        """
        # Deferred: lumen.ai pulls in the Panel UI stack, which import lumen avoids
        from .ai.answer import ask
        return ask(self, question, llm=llm, agents=agents, confirm=confirm, returns=returns)

    async def aask(
        self, question: str, *, llm: Llm | None = None, agents: list | None = None, confirm: bool = False,
        returns: Any = None,
    ) -> Answer:
        """
        Ask this pipeline's table a question with Lumen AI and await the Answer.

        ``llm`` defaults to the first provider with an API key set, and
        ``agents`` to the ones :func:`lumen.ai.answer.aask` picks for the data.
        """
        # Deferred: lumen.ai pulls in the Panel UI stack, which import lumen avoids
        from .ai.answer import aask
        return await aask(self, question, llm=llm, agents=agents, confirm=confirm, returns=returns)

    def ask_many(
        self, questions: list[str], *, llm: Llm | None = None, agents: list | None = None,
        returns: Any = None, concurrency: int = 4,
    ) -> Answers:
        """
        Ask this pipeline's table several independent questions at once and return their
        Answers in order, at most ``concurrency`` in flight at a time.
        """
        # Deferred: lumen.ai pulls in the Panel UI stack, which import lumen avoids
        from .ai.answer import ask_many
        return ask_many(self, questions, llm=llm, agents=agents, returns=returns, concurrency=concurrency)

    async def aask_many(
        self, questions: list[str], *, llm: Llm | None = None, agents: list | None = None,
        returns: Any = None, concurrency: int = 4,
    ) -> Answers:
        """
        Ask this pipeline's table several independent questions at once and await their
        Answers in order, at most ``concurrency`` in flight at a time.
        """
        # Deferred: lumen.ai pulls in the Panel UI stack, which import lumen avoids
        from .ai.answer import aask_many
        return await aask_many(self, questions, llm=llm, agents=agents, returns=returns, concurrency=concurrency)

    def __panel__(self) -> Row:
        controls = self.control_panel
        # Tabulator reads .index and .iloc, so it needs real pandas. This is
        # the notebook and pn.panel(pipeline) path, which does not go through
        # View.get_data where the other materialization lives.
        table = Tabulator(
            param.rx(as_pandas)(self.param.data), pagination='remote',
            sizing_mode="stretch_both", min_height=200
        )
        if controls:
            return Row(self.control_panel, table)
        return table

    def to_spec(self, context: dict[str, Any] | None = None) -> dict[str, Any]:
        """
        Exports the full specification to reconstruct this component.

        Parameters
        ----------
        context: Dict[str, Any]
            Context contains the specification of all previously
            serialized components, e.g. to allow resolving of
            references.

        Returns
        -------
        Declarative specification of this component.
        """
        spec = super().to_spec(context=context)
        if 'pipeline' in spec and 'source' in spec:
            del spec['source']
        if context is None:
            return spec
        if 'pipelines' not in context:
            context['pipelines'] = {}
        for type_name in ('pipeline', 'source'):
            if type_name not in spec:
                continue
            obj = spec.pop(type_name)
            plural = f'{type_name}s'
            obj_name = getattr(self, type_name).name
            if plural not in context:
                context[plural] = {}
            context[plural][obj_name] = obj
            spec[type_name] = obj_name
            break
        context['pipelines'][self.name] = spec
        return spec

    @property
    def refs(self) -> list[str]:
        refs = self.source.refs.copy()
        for filt in self.filters:
            for ref in filt.refs:
                if ref not in refs:
                    refs.append(ref)
        for transform in self.sql_transforms+self.transforms:
            for ref in transform.refs:
                if ref not in refs:
                    refs.append(ref)
        return refs

    def _filter_query(self) -> dict:
        """Build the query dict of active filter conditions for this table."""
        query = {}
        for filt in self.filters:
            filt_query = filt.query
            if (filt_query is not None and not getattr(filt, 'disabled', None) and
                (filt.table is None or filt.table == self.table)):
                query[filt.field] = filt_query
        return query

    # ------------------------------------------------------------------
    # Queryable protocol (panel_flowdash.queryable.Queryable)
    # ------------------------------------------------------------------

    def _queryable_schema(self) -> dict[str, ColumnMeta]:
        if self._column_meta_cache is None:
            raw = dict(self.schema or {})
            if not raw and self.source is not None and self.table and not self.sql_transforms:
                try:
                    raw = self.source.get_schema(self.table) or {}
                except Exception:
                    raw = {}
            raw = self._narrow_schema_for_sql_transforms(raw)
            self._column_meta_cache = _json_schema_to_column_meta(
                raw, source=self.source, table=self.table
            )
        return dict(self._column_meta_cache)

    def _narrow_schema_for_sql_transforms(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Align *raw* schema with column-shaping SQL transforms when ``self.schema`` was left at the base table."""
        if not self.sql_transforms:
            return raw
        current = dict(raw)
        for transform in self.sql_transforms:
            if isinstance(transform, SQLGroupBy) and transform.by:
                agg_cols: list[str] = []
                for cols in transform.aggregates.values():
                    if isinstance(cols, str):
                        agg_cols.append(cols)
                    else:
                        agg_cols.extend(cols)
                out_cols = list(dict.fromkeys([*transform.by, *agg_cols]))
                current = {
                    c: current.get(c, {"type": "number" if c in agg_cols else "string"})
                    for c in out_cols
                }
            elif isinstance(transform, MetricAggregate):
                narrowed: dict[str, Any] = {}
                temporal_set = set(transform.temporal)
                for name, expr_text in transform.dimensions:
                    if name in current:
                        narrowed[name] = current[name]
                    elif name in temporal_set:
                        narrowed[name] = {"type": "string", "format": "datetime"}
                    elif expr_text in current:
                        narrowed[name] = current[expr_text]
                    else:
                        narrowed[name] = {"type": "string"}
                for name, _ in transform.measures:
                    narrowed[name] = current.get(name, {"type": "number"})
                current = narrowed
            elif isinstance(transform, SQLColumns) and transform.columns:
                if all(c in current for c in transform.columns):
                    current = {c: current[c] for c in transform.columns}
        return current

    def _is_lean_sql(self) -> bool:
        return (
            self.pipeline is None
            and not self.transforms
            and isinstance(self.source, BaseSQLSource)
            and self.table not in getattr(self.source, "table_params", {})
            and not any(isinstance(f, ParamFilter) for f in self.filters)
        )

    def _source_base_schema(self) -> dict[str, Any]:
        if self.source is None or not self.table:
            return {}
        try:
            return dict(self.source.get_schema(self.table) or {})
        except Exception:
            return {}

    def _base_pushable_columns(
        self,
        output_names: set[str],
        dialect: str | None,
    ) -> tuple[dict[str, ColumnType | None], set[str]]:
        """Return ``(pushable_col_types, blocked_cols)`` for columns absent from output."""
        preds = _preds()
        pushable: dict[str, ColumnType | None] = {}
        blocked: set[str] = set()
        if not self._is_lean_sql():
            return pushable, blocked

        base_schema = self._source_base_schema()
        for transform in self.sql_transforms:
            if isinstance(transform, MetricAggregate):
                for col in transform.columns:
                    if col not in output_names:
                        pushable[col] = preds.normalize_column_type(base_schema.get(col), dialect=dialect)
                return pushable, blocked
            if isinstance(transform, SQLGroupBy):
                for col, spec in base_schema.items():
                    if col != "__len__" and col not in output_names:
                        pushable[col] = preds.normalize_column_type(spec, dialect=dialect)
                return pushable, blocked
            if hasattr(transform, "tables") and isinstance(getattr(transform, "tables", None), Mapping):
                # MetricPreFilter on a SQL metric
                for cols in transform.tables.values():
                    for col in cols:
                        if col not in output_names:
                            pushable[col] = None
                return pushable, blocked

        # Inspect raw SQL query (e.g. a DuckDBSource table defined by a GROUP BY / LIMIT SQL query).
        try:
            raw_sql = self.source.get_sql_expr(self.table)
            ast = sqlglot.parse_one(raw_sql, read=dialect)
            can_push, has_agg, has_star, _plain, _trunc, sql_outputs = preds.analyze_select_pushdown(ast)
        except Exception:
            return pushable, blocked

        if (has_agg or not can_push) and sql_outputs and not has_star:
            # Find referenced base table schemas on the same source to distinguish
            # "exists on base table but blocked by aggregation" from "no column".
            for tbl in ast.find_all(exp.Table):
                tname = tbl.name
                if not tname or tname == self.table:
                    continue
                if tname in self.source.get_tables():
                    try:
                        tschema = self.source.get_schema(tname) or {}
                    except Exception:
                        continue
                    for col in tschema:
                        if col != "__len__" and col not in output_names:
                            blocked.add(str(col))
        return pushable, blocked

    def _split_metric_predicates(
        self,
        transform: MetricAggregate,
        predicates: Sequence[SQLPredicate],
        dialect: str | None,
        output_names: set[str],
    ) -> tuple[list[SQLPredicate], dict[str, exp.Expression], list[SQLPredicate]]:
        preds = _preds()
        plain_dims: dict[str, exp.Expression] = {}
        trunc_dims: dict[str, exp.Expression] = {}
        read_dialect = preds.normalize_dialect(transform.read or dialect)
        for name, expr_text in transform.dimensions:
            try:
                parsed = sqlglot.parse_one(expr_text, read=read_dialect)
            except Exception:
                continue
            unaliased = parsed.unalias()
            if isinstance(unaliased, exp.Column) and not unaliased.table:
                plain_dims[name] = unaliased
            elif (raw_col := preds.extract_truncated_column(unaliased)) is not None:
                trunc_dims[name] = raw_col

        before: list[SQLPredicate] = []
        col_map: dict[str, exp.Expression] = {}
        after: list[SQLPredicate] = []
        base_cols = set(transform.columns)
        metric_outputs = (
            {name for name, _ in transform.dimensions}
            | {name for name, _ in transform.measures}
        )

        for pred in predicates:
            cols = pred.columns
            if len(cols) == 1:
                col = next(iter(cols))
                if col in plain_dims:
                    before.append(pred)
                    col_map[col] = plain_dims[col]
                    continue
                is_range = isinstance(pred, preds.Between) or (
                    isinstance(pred, preds.Compare) and pred.op in ("<", "<=", ">", ">=")
                )
                if col in trunc_dims and is_range:
                    before.append(pred)
                    col_map[col] = trunc_dims[col]
                    continue
                if col not in metric_outputs and col in base_cols:
                    before.append(pred)
                    continue
            after.append(pred)
        return before, col_map, after

    def _split_groupby_predicates(
        self,
        transform: SQLGroupBy,
        predicates: Sequence[SQLPredicate],
        output_names: set[str],
    ) -> tuple[list[SQLPredicate], list[SQLPredicate]]:
        by_set = set(transform.by)
        agg_cols: set[str] = set()
        for cols in transform.aggregates.values():
            if isinstance(cols, str):
                agg_cols.add(cols)
            else:
                agg_cols.update(cols)
        transform_outputs = by_set | agg_cols
        before: list[SQLPredicate] = []
        after: list[SQLPredicate] = []
        for pred in predicates:
            cols = pred.columns
            if len(cols) == 1:
                col = next(iter(cols))
                if col in by_set or col not in transform_outputs:
                    before.append(pred)
                    continue
            elif cols and cols <= by_set:
                before.append(pred)
                continue
            after.append(pred)
        return before, after

    def _apply_prefilter_predicates(
        self,
        sql_in: str,
        transform: Any,
        predicates: Sequence[SQLPredicate],
        dialect: str | None,
        column_types: Mapping[str, ColumnType],
        output_names: set[str],
    ) -> tuple[str, list[SQLPredicate]]:
        from .data.predicates import compile_predicates

        tables_map: Mapping[str, Sequence[str]] = getattr(transform, "tables", {}) or {}
        by_table: dict[str, list[SQLPredicate]] = {}
        remaining: list[SQLPredicate] = []

        for pred in predicates:
            cols = pred.columns
            if len(cols) == 1:
                col = next(iter(cols))
                if col not in output_names:
                    owners = [t for t, tcols in tables_map.items() if col in tcols]
                    if owners:
                        for t in owners:
                            by_table.setdefault(t, []).append(pred)
                        continue
            remaining.append(pred)

        if not by_table:
            return sql_in, remaining

        ast = sqlglot.parse_one(sql_in, read=dialect)
        ctes = {cte.alias_or_name.lower() for cte in ast.find_all(exp.CTE)}

        def _replace(node: exp.Expression) -> exp.Expression:
            if (
                isinstance(node, exp.Table)
                and node.name in by_table
                and node.name.lower() not in ctes
                and isinstance(node.this, exp.Identifier)
            ):
                where_expr = compile_predicates(
                    by_table[node.name],
                    dialect=dialect,
                    column_types=column_types,
                )
                base_table = exp.Table(this=exp.Identifier(this=node.name, quoted=True))
                sub = exp.select("*").from_(base_table)
                if where_expr is not None:
                    sub = sub.where(where_expr)
                return sub.subquery(alias=node.alias or node.name)
            return node

        return ast.transform(_replace).sql(dialect=dialect), remaining

    def compiled_sql(
        self,
        *,
        limit: int | None = None,
        include_limit: bool = True,
    ) -> str | None:
        """Return the compiled SQL statement for this pipeline, or ``None`` for non-SQL sources."""
        if not self._is_lean_sql():
            return None

        preds = _preds()
        source = self.source
        dialect = preds.normalize_dialect(getattr(source, "dialect", None))
        sql = source.get_sql_expr(self.table)

        legacy_conditions = list(self._filter_query().items())
        if legacy_conditions and getattr(source, "filter_in_sql", True):
            sql = SQLFilter(
                conditions=legacy_conditions,
                read=dialect,
                write=dialect,
                boolean_literals=dialect not in NO_BOOLEAN_LITERALS,
            ).apply(sql)

        meta_map = self._queryable_schema()
        output_names = set(meta_map)
        col_types: dict[str, ColumnType] = {}
        for col, meta in meta_map.items():
            ctype = preds.normalize_column_type(meta, dialect=dialect)
            if ctype is not None:
                col_types[col] = ctype
        base_schema = self._source_base_schema()
        for col, spec in base_schema.items():
            if col != "__len__" and col not in col_types:
                ctype = preds.normalize_column_type(spec, dialect=dialect)
                if ctype is not None:
                    col_types[str(col)] = ctype

        pending_preds: list[SQLPredicate] = list(self.predicates)
        deferred_limits: list[SQLLimit] = []

        for transform in self.sql_transforms:
            if isinstance(transform, SQLLimit):
                if include_limit:
                    deferred_limits.append(transform)
                continue
            if isinstance(transform, MetricAggregate) and pending_preds:
                before, col_map, after = self._split_metric_predicates(
                    transform, pending_preds, dialect, output_names
                )
                if before:
                    sql = preds.apply_predicates_to_sql(
                        sql,
                        before,
                        dialect=dialect,
                        column_types=col_types,
                        pre_aggregation_columns=col_map or None,
                    )
                sql = transform.apply(sql)
                pending_preds = after
                continue
            if isinstance(transform, SQLGroupBy) and pending_preds:
                before, after = self._split_groupby_predicates(
                    transform, pending_preds, output_names
                )
                if before:
                    sql = preds.apply_predicates_to_sql(
                        sql,
                        before,
                        dialect=dialect,
                        column_types=col_types,
                    )
                sql = transform.apply(sql)
                pending_preds = after
                continue
            if (
                pending_preds
                and hasattr(transform, "tables")
                and isinstance(getattr(transform, "tables", None), Mapping)
            ):
                sql = transform.apply(sql)
                sql, pending_preds = self._apply_prefilter_predicates(
                    sql, transform, pending_preds, dialect, col_types, output_names
                )
                continue
            sql = transform.apply(sql)

        if pending_preds:
            sql, _ = preds.push_predicates_into_sql(
                sql,
                pending_preds,
                dialect=dialect,
                column_types=col_types,
            )

        if include_limit:
            for lim_transform in deferred_limits:
                sql = lim_transform.apply(sql)
            if limit is not None:
                sql = SQLLimit(limit=limit, read=dialect, write=dialect).apply(sql)

        return sql

    def query_key(self, *, limit: int | None = None) -> tuple[int, str, str] | None:
        """Return ``(source_id, sql_hash, predicate_hash)`` for query deduplication."""
        sql = self.compiled_sql(limit=limit)
        if sql is None:
            return None
        return (id(self.source), _sql_digest(sql), _preds().predicate_hash(self.predicates))

    def _with_predicates(self, predicates: tuple[SQLPredicate, ...]) -> Pipeline:
        """Return a lightweight immutable Pipeline copy with *predicates* without mutating ``self``."""
        return type(self)(
            source=self.source,
            table=self.table,
            schema=dict(self.schema or {}),
            filters=list(self.filters),
            transforms=list(self.transforms),
            sql_transforms=list(self.sql_transforms),
            pipeline=self.pipeline,
            dataframe_backend=self.dataframe_backend,
            auto_update=self.auto_update,
            sql_pushdown=self.sql_pushdown,
            predicates=predicates,
            _lean=True,
        )

    def apply_filters(
        self,
        predicates: Sequence[Predicate | SQLPredicate],
    ) -> tuple[Pipeline, list[UnappliedFilter]]:
        """Return ``(filtered_pipeline, unapplied)`` without mutating ``self``.

        Accepts FlowDash :class:`~panel_flowdash.queryable.Predicate` objects or
        Lumen :data:`~lumen.data.predicates.SQLPredicate` instances. Predicates
        that cannot be applied (missing column, type mismatch, unsupported
        ``nearest``, or blocked by an aggregation/query boundary) are returned
        in ``unapplied`` with an explanatory reason.
        """
        from panel_flowdash.queryable import UnappliedFilter

        if not predicates:
            return self, []

        preds = _preds()
        sql_pred_types = (
            preds.Eq, preds.In, preds.Between, preds.Compare,
            preds.IsNull, preds.Contains, preds.And, preds.Or, preds.Not,
        )
        meta_map = self._queryable_schema()
        output_names = set(meta_map)
        dialect = preds.normalize_dialect(getattr(self.source, "dialect", None))
        ds = getattr(self.source, "dataset", None) if hasattr(self.source, "to_dataset") else None
        pushable_base, blocked_base = self._base_pushable_columns(output_names, dialect)

        applied: list[SQLPredicate] = []
        unapplied: list[UnappliedFilter] = []

        for raw_pred in predicates:
            is_sql_pred = isinstance(raw_pred, sql_pred_types)
            if is_sql_pred and isinstance(raw_pred, (preds.And, preds.Or, preds.Not)):
                missing = [
                    c for c in sorted(raw_pred.columns)
                    if c not in output_names and c not in pushable_base
                ]
                if missing:
                    col = missing[0]
                    reason = (
                        f"cannot push filter on {col!r} past aggregation"
                        if col in blocked_base
                        else f"no column {col!r}"
                    )
                    unapplied.append(UnappliedFilter(col, reason))
                    continue
                applied.append(raw_pred)
                continue

            col = raw_pred.column if is_sql_pred else raw_pred.field
            nearest = bool(getattr(raw_pred, "nearest", False))

            is_gridded_coord = (
                ds is not None
                and col in getattr(ds, "coords", ())
                and getattr(ds.coords[col], "ndim", 0) == 1
            )
            if nearest and not is_gridded_coord:
                unapplied.append(
                    UnappliedFilter(
                        col,
                        "nearest matching is only supported on gridded coordinates",
                    )
                )
                continue

            if col in meta_map:
                col_type = preds.normalize_column_type(meta_map[col], dialect=dialect)
                explicit_type = getattr(raw_pred, "column_type", None) if is_sql_pred else None
                if explicit_type == "text_date" and col_type == "string":
                    col_type = "text_date"
            elif col in pushable_base:
                col_type = pushable_base[col]
            elif col in blocked_base:
                unapplied.append(
                    UnappliedFilter(col, f"cannot push filter on {col!r} past aggregation")
                )
                continue
            else:
                unapplied.append(UnappliedFilter(col, f"no column {col!r}"))
                continue

            try:
                converted = preds.from_flowdash_predicate(
                    raw_pred,
                    column_type=col_type,
                    allow_nearest=is_gridded_coord,
                )
            except preds.PredicateError as exc:
                unapplied.append(UnappliedFilter(col, str(exc)))
                continue

            if nearest and is_gridded_coord:
                try:
                    if isinstance(converted, preds.Eq):
                        snapped = _snap_nearest_coord(ds, col, (converted.value,))
                        if not snapped:
                            unapplied.append(UnappliedFilter(col, f"no coordinate value near {converted.value!r}"))
                            continue
                        converted = preds.Eq(col, snapped[0], column_type=col_type, nearest=False)
                    elif isinstance(converted, preds.In):
                        snapped = _snap_nearest_coord(ds, col, converted.values)
                        converted = preds.In(col, snapped, negated=converted.negated, column_type=col_type, nearest=False)
                except (TypeError, ValueError):
                    unapplied.append(
                        UnappliedFilter(col, "holds values the filter's cannot be compared with")
                    )
                    continue

            applied.append(converted)

        if not applied:
            return self, unapplied

        return self._with_predicates((*self.predicates, *applied)), unapplied

    def distinct_values(self, col: str, limit: int = 200) -> list[Any]:
        """Return up to *limit* sorted distinct non-null values of *col*."""
        meta_map = self._queryable_schema()
        if col not in meta_map:
            raise KeyError(f"Unknown column {col!r}.")
        if limit <= 0:
            return []

        sql = self.compiled_sql(include_limit=False)
        if sql is not None:
            preds = _preds()
            dialect = preds.normalize_dialect(getattr(self.source, "dialect", None))
            parsed = sqlglot.parse_one(sql, read=dialect)
            sub, with_clause = preds.wrap_query_as_subquery(parsed, "_lumen_distinct")
            col_expr = exp.Column(this=exp.Identifier(this=col, quoted=True))
            distinct_ast = (
                exp.select(col_expr)
                .distinct()
                .from_(sub)
                .where(col_expr.is_(exp.Null()).not_())
                .order_by(col_expr)
                .limit(limit)
            )
            if with_clause is not None:
                distinct_ast.set("with_", with_clause)
            distinct_query = distinct_ast.sql(dialect=dialect)
            cache_key = ("distinct", _sql_digest(distinct_query))
            use_cache = bool(getattr(self.source, "cache_data", True))
            generation = getattr(self.source, "_cache_generation", 0)
            if use_cache:
                hit, cached_vals = _source_query_cache(self.source).get(cache_key, generation)
                if hit:
                    return list(cached_vals)

            df = self.source.execute(distinct_query)
            raw_series = df.iloc[:, 0].tolist() if len(df.columns) else []
            values: list[Any] = []
            seen: set[Any] = set()
            for raw in raw_series:
                val = preds.unwrap_scalar(raw)
                if val is None or (isinstance(val, float) and math.isnan(val)):
                    continue
                if val not in seen:
                    seen.add(val)
                    values.append(val)
                    if len(values) >= limit:
                        break
            try:
                values = sorted(values)
            except TypeError:
                values = sorted(values, key=str)
            if use_cache:
                _source_query_cache(self.source).set(cache_key, tuple(values), generation)
            return values

        from panel_flowdash.queryable import NarwhalsQueryable
        return NarwhalsQueryable(self.to_frame()).distinct_values(col, limit=limit)

    def _truncated_span_query(self, col: str, dialect: str | None) -> str | None:
        """If *col* is a grain-truncated time dimension whose range filters push down
        to a raw column before ``GROUP BY``, return a ``MIN(raw), MAX(raw)`` query so
        full-span range filters do not drop the last bucket.
        """
        preds = _preds()
        lo_alias = exp.Identifier(this="__lo", quoted=True)
        hi_alias = exp.Identifier(this="__hi", quoted=True)

        # Case 1: MetricAggregate transform with a truncated time dimension
        for idx, transform in enumerate(self.sql_transforms):
            if not isinstance(transform, MetricAggregate):
                continue
            read_dialect = preds.normalize_dialect(transform.read or dialect)
            raw_col: exp.Column | None = None
            for name, expr_text in transform.dimensions:
                if name != col:
                    continue
                try:
                    parsed_dim = sqlglot.parse_one(expr_text, read=read_dialect)
                except Exception:
                    continue
                raw_col = preds.extract_truncated_column(parsed_dim)
                break
            if raw_col is None:
                break

            # Build pre-aggregation SQL up to this MetricAggregate (with its WHERE and pushable preds).
            meta_map = self._queryable_schema()
            output_names = set(meta_map)
            before, col_map, after = self._split_metric_predicates(
                transform, list(self.predicates), dialect, output_names
            )
            if after:
                # Post-aggregation predicates restrict which buckets survive; fall back to output span.
                return None
            col_types: dict[str, ColumnType] = {}
            for cname, spec in self._source_base_schema().items():
                if cname != "__len__":
                    ctype = preds.normalize_column_type(spec, dialect=dialect)
                    if ctype is not None:
                        col_types[str(cname)] = ctype
            for cname, cmeta in meta_map.items():
                ctype = preds.normalize_column_type(cmeta, dialect=dialect)
                if ctype is not None:
                    col_types.setdefault(cname, ctype)

            pre_sql = self.source.get_sql_expr(self.table)
            legacy_conditions = list(self._filter_query().items())
            if legacy_conditions and getattr(self.source, "filter_in_sql", True):
                pre_sql = SQLFilter(
                    conditions=legacy_conditions,
                    read=dialect,
                    write=dialect,
                    boolean_literals=dialect not in NO_BOOLEAN_LITERALS,
                ).apply(pre_sql)
            for earlier in self.sql_transforms[:idx]:
                if not isinstance(earlier, SQLLimit):
                    pre_sql = earlier.apply(pre_sql)
            if before:
                pre_sql = preds.apply_predicates_to_sql(
                    pre_sql,
                    before,
                    dialect=dialect,
                    column_types=col_types,
                    pre_aggregation_columns=col_map or None,
                )
            parsed_pre = sqlglot.parse_one(pre_sql, read=dialect)
            sub, with_clause = preds.wrap_query_as_subquery(parsed_pre, "_lumen_span")
            span_ast = exp.select(
                exp.Min(this=raw_col.copy()).as_(lo_alias),
                exp.Max(this=raw_col.copy()).as_(hi_alias),
            ).from_(sub)
            if with_clause is not None:
                span_ast.set("with_", with_clause)
            for cond in transform.where:
                span_ast = span_ast.where(sqlglot.parse_one(cond, read=read_dialect))
            return span_ast.sql(dialect=dialect)

        # Case 2: Raw SQL query with DATE_TRUNC / DATE / STRFTIME in SELECT ... GROUP BY
        if not self.sql_transforms:
            sql = self.compiled_sql(include_limit=False)
            if sql is None:
                return None
            ast = sqlglot.parse_one(sql, read=dialect)
            can_push, _has_agg, _has_star, _plain, trunc_cols, _outputs = preds.analyze_select_pushdown(ast)
            if can_push and col in trunc_cols and isinstance(ast, exp.Select):
                raw_col = trunc_cols[col]
                span_ast = ast.copy()
                for clause in ("group", "having", "order", "limit", "offset", "qualify"):
                    span_ast.set(clause, None)
                span_ast.set(
                    "expressions",
                    [
                        exp.Min(this=raw_col.copy()).as_(lo_alias),
                        exp.Max(this=raw_col.copy()).as_(hi_alias),
                    ],
                )
                return span_ast.sql(dialect=dialect)

        return None

    def column_span(self, col: str) -> tuple[Any, Any] | None:
        """Return ``(min, max)`` for a numeric or temporal column, or ``None``."""
        meta = self._queryable_schema().get(col)
        if meta is None or meta.kind not in ("integer", "number", "datetime", "date"):
            return None

        sql = self.compiled_sql(include_limit=False)
        if sql is not None:
            preds = _preds()
            dialect = preds.normalize_dialect(getattr(self.source, "dialect", None))
            span_query = self._truncated_span_query(col, dialect)
            if span_query is None:
                parsed = sqlglot.parse_one(sql, read=dialect)
                sub, with_clause = preds.wrap_query_as_subquery(parsed, "_lumen_span")
                col_expr = exp.Column(this=exp.Identifier(this=col, quoted=True))
                span_ast = exp.select(
                    exp.Min(this=col_expr).as_(exp.Identifier(this="__lo", quoted=True)),
                    exp.Max(this=col_expr).as_(exp.Identifier(this="__hi", quoted=True)),
                ).from_(sub)
                if with_clause is not None:
                    span_ast.set("with_", with_clause)
                span_query = span_ast.sql(dialect=dialect)
            cache_key = ("span", _sql_digest(span_query))
            use_cache = bool(getattr(self.source, "cache_data", True))
            generation = getattr(self.source, "_cache_generation", 0)
            if use_cache:
                hit, cached_span = _source_query_cache(self.source).get(cache_key, generation)
                if hit:
                    return cached_span

            df = self.source.execute(span_query)
            if len(df) == 0:
                return None
            row = {str(c).lower(): df[c].iloc[0] for c in df.columns}
            lo = preds.unwrap_scalar(row.get("__lo"))
            hi = preds.unwrap_scalar(row.get("__hi"))
            if lo is None or hi is None:
                return None
            if meta.kind == "date":
                if isinstance(lo, str):
                    lo = dt.date.fromisoformat(lo[:10])
                elif isinstance(lo, dt.datetime):
                    lo = lo.date()
                if isinstance(hi, str):
                    hi = dt.date.fromisoformat(hi[:10])
                elif isinstance(hi, dt.datetime):
                    hi = hi.date()
            elif meta.kind == "datetime":
                if isinstance(lo, str):
                    lo = dt.datetime.fromisoformat(lo)
                if isinstance(hi, str):
                    hi = dt.datetime.fromisoformat(hi)
            span = (lo, hi)
            if use_cache:
                _source_query_cache(self.source).set(cache_key, span, generation)
            return span

        from panel_flowdash.queryable import NarwhalsQueryable
        return NarwhalsQueryable(self.to_frame()).column_span(col)

    def to_frame(self, *, limit: int | None = None) -> nw.DataFrame[Any]:
        """Materialize rows as an eager Narwhals :class:`~narwhals.DataFrame`.

        Deduplicates SQL execution per ``Source`` using the compiled SQL hash,
        so multiple views sharing an upstream pipeline and active predicates
        run SQL once.
        """
        if limit is not None and limit < 0:
            raise ValueError(f"limit must be non-negative, got {limit!r}.")

        sql = self.compiled_sql(limit=limit)
        if sql is not None:
            use_cache = bool(getattr(self.source, "cache_data", True))
            generation = getattr(self.source, "_cache_generation", 0)
            cache_key = ("frame", _sql_digest(sql))
            if use_cache:
                cache = _source_query_cache(self.source)
                hit, cached_frame = cache.get(cache_key, generation)
                if hit:
                    return cached_frame
                if limit is not None:
                    unbounded_sql = self.compiled_sql(limit=None)
                    if unbounded_sql is not None:
                        uhit, full_frame = cache.get(("frame", _sql_digest(unbounded_sql)), generation)
                        if uhit:
                            return full_frame.head(limit)

            raw = self.source.fetch(sql)
            raw = _parse_temporal_frame(self.sql_transforms, raw)
            frame = nw.from_native(raw)
            if isinstance(frame, nw.LazyFrame):
                frame = frame.collect()
            if use_cache:
                _source_query_cache(self.source).set(cache_key, frame, generation)
            return frame

        # Non-SQL / pandas / chained / transforms path
        raw = self._compute_data(include_predicates=False)
        nw_frame = nw.from_native(raw)
        if self.predicates:
            nw_frame = _filter_narwhals_with_predicates(nw_frame, self.predicates)
        if limit is not None:
            nw_frame = nw_frame.head(limit)
        if isinstance(nw_frame, nw.LazyFrame):
            nw_frame = nw_frame.collect()
        return nw_frame

    def to_dataset(self):
        """Return the pipeline data as a gridded ``xarray.Dataset`` when backed by
        a gridded source (e.g. :class:`~lumen.sources.xarray_sql.XArraySQLSource`)
        with no chained pipeline, ``ParamFilter``, or Python transforms; else ``None``.
        """
        if (
            self.pipeline is not None
            or self.transforms
            or not hasattr(self.source, "to_dataset")
            or any(isinstance(f, ParamFilter) for f in self.filters)
        ):
            return None
        if self.predicates and hasattr(self.source, "to_dataset_sql"):
            sql = self.compiled_sql(include_limit=False)
            if sql is not None:
                return self.source.to_dataset_sql(sql)
        query = self._filter_query()
        if self.sql_transforms:
            query["sql_transforms"] = self.sql_transforms
        return self.source.to_dataset(self.table, **query)

    def get_dataset(self):
        """Alias for :meth:`to_dataset` kept for backwards compatibility."""
        return self.to_dataset()

    def _pushdown_transform(self) -> SQLColumns | None:
        """
        Return a projection to push into the query, or None when narrowing
        the query cannot be proven to leave the result unchanged.

        The transforms still run in pandas afterwards. This only spares the
        source from sending columns that nothing downstream reads: on a
        2M x 9 DuckDB table, projecting to one column takes the frame the
        source hands back from 454MB to 16MB.
        """
        if not self.sql_pushdown or self.pipeline is not None or not self.source._supports_sql:
            return None
        if any(isinstance(filt, ParamFilter) for filt in self.filters):
            # _compute_data runs these against the source output before the
            # transforms, so they may read a column no transform names.
            return None

        # The last Columns decides how wide the result is. Without one the
        # pipeline returns every column, so there is nothing to narrow to.
        projections = [i for i, t in enumerate(self.transforms) if isinstance(t, Columns) and t.columns]
        if not projections:
            return None
        last = projections[-1]

        required = set(self.transforms[last].columns)
        for transform in self.transforms[:last]:
            columns = transform.requires_columns()
            if columns is None:
                # The transform may read a column it does not name, so the
                # union below would be incomplete.
                return None
            required |= columns
        # A source with filter_in_sql off filters in pandas after the query,
        # so every filtered column has to survive the projection. Keeping them
        # unconditionally costs a column or two and spares this from having to
        # know which sources declare that parameter.
        required |= {filt.field for filt in self.filters if filt.field}

        if any(re.search(r'\W', col) for col in required):
            # SQLColumns renders the names unquoted, and quoting them here
            # would change identifier case-sensitivity for existing users.
            return None
        # The schema carries the row count alongside the columns.
        schema_columns = [col for col in self.schema if col != '__len__']
        columns = [col for col in schema_columns if col in required]
        if len(columns) != len(required) or len(columns) == len(schema_columns):
            # A column the schema does not know, or nothing to save.
            return None
        return SQLColumns(columns=columns)

    def _compute_data(self, *, include_predicates: bool = True):
        if include_predicates and self.predicates and self._is_lean_sql():
            return to_backend(self.to_frame().to_native(), self.dataframe_backend)

        query = self._filter_query()

        if self.pipeline is None:
            # Compute SQL transform expression
            if self.sql_transforms:
                if not self.source._supports_sql:
                    raise ValidationError(
                        'Can only use sql transforms source that support them. '
                        f'Found source typed {self.source.source_type!r} instead.'
                    )
                query['sql_transforms'] = self.sql_transforms
            if pushdown := self._pushdown_transform():
                # Last, so the filter and the declared transforms above still
                # see every column.
                query['sql_transforms'] = [*query.get('sql_transforms', []), pushdown]
            data = self.source.get(self.table, **query)
        else:
            pipelines = []
            current = self
            while current.pipeline is not None:
                pipelines.append(current.pipeline)
                current = current.pipeline
            if self.pipeline.data is None or any(p._stale for p in pipelines):
                self.pipeline._update_data(force=True)
            data = FilterTransform.apply_to(
                self.pipeline.data, conditions=list(query.items())
            )

        # Apply ParamFilter
        for filt in self.filters:
            if not isinstance(filt, ParamFilter):
                continue
            if filt.value is not None:
                # HoloViews only learned to read narwhals frames in 1.22 and the
                # floor is lower than that, so hand it pandas.
                ds = Dataset(as_pandas(data))
                data = ds.select(filt.value).data

        # Apply transforms
        for transform in self.transforms:
            data = transform._coerce(data)
            data = transform.apply(data)
        if include_predicates and self.predicates:
            nw_frame = _filter_narwhals_with_predicates(nw.from_native(data), self.predicates)
            if isinstance(nw_frame, nw.LazyFrame):
                nw_frame = nw_frame.collect()
            data = nw_frame.to_native()
        # A lazy Source stays lazy through the transforms above and is
        # collected exactly once here, because everything downstream of
        # Pipeline.data calls len(), .iloc or .index on it.
        return to_backend(collect_lazy(data), self.dataframe_backend)

    def get_schema(self):
        """
        Generates a JSON schema for the current data held by the Pipeline.

        Returns
        -------
        schema: dict[str, any]
            JSON schema for each column in the current data.
        """
        if self._stale:
            self._update_data(force=True)
        return get_dataframe_schema(self.data)['items']['properties']

    @catch_and_notify
    def _update_data(self, *events: param.parameterized.Event, force: bool = False):
        if not self._initialized or self._loading:
            return
        if not force and not self.auto_update and not self.update:
            self._stale = True
            return

        self._loading = True
        if self._update_widget_instance is not None:
            self._update_widget_instance.loading = True
        try:
            # Ensure all refs are up-to-date before we run the pipeline
            for f in self.filters+self.transforms+self.sql_transforms:
                f._sync_refs()

            new_data = self._compute_data()
            if pn_state._unblocked(pn_state.curdoc):
                with unlocked():
                    self.data = new_data
            else:
                self.data = new_data
            if state.config and state.config.on_update:
                pn.state.execute(partial(state.config.on_update, self))
            self._stale = False
        finally:
            self._loading = False
            if self._update_widget_instance is not None:
                self._update_widget_instance.loading = False

    @classmethod
    def _validate_source(
        cls, source_spec: dict[str, Any] | str, spec: dict[str, Any], context: dict[str, Any]
    ) -> dict[str, Any] | str:
        if isinstance(source_spec, str):
            if source_spec not in context['sources']:
                msg = f'Pipeline specified non-existent source {source_spec!r}.'
                msg = match_suggestion_message(source_spec, list(context['sources']), msg)
                raise ValidationError(msg, spec, source_spec)
            return source_spec
        return Source.validate(source_spec, context)

    @classmethod
    def _validate_pipeline(
        cls, pipeline_spec: dict[str, Any] | str, spec: dict[str, Any], context: dict[str, Any]
    ) -> dict[str, Any] | str:
        if isinstance(pipeline_spec, str):
            if pipeline_spec not in context['pipelines']:
                msg = f'Pipeline specified non-existent pipeline {pipeline_spec!r}.'
                msg = match_suggestion_message(pipeline_spec, list(context['pipelines']), msg)
                raise ValidationError(msg, spec, pipeline_spec)
            return pipeline_spec
        return Pipeline.validate(pipeline_spec, context)

    @classmethod
    def _validate_filters(
        cls,
        filter_specs: dict[str, dict[str, Any] | str] | list[dict[str, Any] | str] | Literal['auto'],
        spec: dict[str, Any],
        context: dict[str, Any]
    ) -> dict[str, dict[str, Any] | str] | list[dict[str, Any] | str]:
        if filter_specs == 'auto':
            return filter_specs
        for filter_spec in (filter_specs if isinstance(filter_specs, list) else filter_specs.values()):
            if not isinstance(filter_spec, str):
                continue
            elif not isinstance(spec['source'], str):
                raise ValidationError(
                    'Pipeline may only reference filters by name if the Source has been '
                    'defined by reference. Please simply move the filter definition from '
                    'the Source to the Pipeline.', spec, filter_spec
                )
            source = context['sources'][spec['source']]
            if 'filters' not in source:
                raise ValidationError(
                    f'Pipeline could not resolve {filter_spec!r} filter on {spec["source"]} source, '
                    'the source does not define any filters. ', spec, filter_spec
                )
            elif filter_spec not in source['filters']:
                msg = f'Pipeline could not resolve {filter_spec!r} filter on {spec["source"]} source.'
                msg = match_suggestion_message(filter_spec, list(source['filters']), msg)
                raise ValidationError(msg, spec, filter_spec)
        return cls._validate_dict_or_list_subtypes('filters', Filter, filter_specs, spec, context)

    @classmethod
    def validate(
        cls, spec: dict[str, Any] | str, context: dict[str, Any] | None = None
    ) -> dict[str, Any] | str:
        if isinstance(spec, str):
            if context is not None and spec not in context['pipelines']:
                msg = f'Referenced non-existent pipeline {spec!r}.'
                msg = match_suggestion_message(spec, list(context['pipelines']), msg)
                raise ValidationError(msg, spec, spec)
            return spec
        return super().validate(spec, context)

    @classmethod
    def from_spec(
        cls, spec: dict[str, Any] | str, source: Source | None = None,
        source_filters: dict[str, Filter] | None = None
    ):
        """
        Creates a Pipeline from a specification.

        Parameters
        ----------
        spec : dict or str
            Specification declared as a dictionary of parameter values
            or a string referencing a source in the sources dictionary.

        Returns
        -------
        Resolved and instantiated Pipeline object
        """
        if isinstance(spec, str):
            return state.pipelines[spec]
        elif isinstance(spec, Pipeline):
            return spec

        spec = spec.copy()
        if source is not None:
            spec['source'] = source
        params = dict(spec)

        # Resolve source
        if 'source' in spec:
            source = spec['source']
            if isinstance(source, dict):
                resolved_source = Source.from_spec(source)
            elif isinstance(source, str):
                if source in state.sources:
                    resolved_source = state.sources[source]
                else:
                    resolved_source = state.load_source(source, state.spec['sources'][source])
            else:
                resolved_source = source  # type: ignore
            params['source'] = resolved_source
        elif 'pipeline' in spec:
            pipeline = spec['pipeline']
            if isinstance(pipeline, dict):
                pipeline = Pipeline.from_spec(pipeline)
            elif isinstance(pipeline, str) and pipeline in state.pipelines:
                pipeline = state.pipelines[pipeline]
            else:
                raise ValidationError(f'Pipeline {pipeline!r} could not be resolved.', spec)
            params['pipeline'] = pipeline
            params['source'] = resolved_source = pipeline.source
            params['table'] = pipeline.table

        # Validate table
        table = params.get('table')
        tables = resolved_source.get_tables()
        if table is None:
            if len(tables) > 1:
                raise ValidationError(
                    "The Pipeline specification does not contain a table and the "
                    "supplied Source has multiple tables. Please specify one of the "
                    f"following tables: {tables} in the pipeline specification.",
                    spec
                )
            params['table'] = table = tables[0]
        elif table not in tables:
            if hasattr(resolved_source, '_get_source'):
                # Certain sources perform fuzzy matching so we use the
                # internal API to see if the table has a match
                resolved_table = state.resolve_reference(table) if is_ref(table) else table
                resolved_source._get_source(resolved_table)
            else:
                raise ValidationError(
                    f"The Pipeline specification references a table {table} that is not "
                    "available on the specified source.", spec
                )

        # Resolve filters
        params['filters'] = filters = []
        filter_specs = spec.pop('filters', {})
        if filter_specs:
            params['schema'] = schema = resolved_source.get_schema(table)
        if filter_specs == 'auto':
            filter_specs = auto_filters(schema)
        for filt_spec in (filter_specs.items() if isinstance(filter_specs, dict) else filter_specs):
            if isinstance(filt_spec, tuple):
                filt_spec = dict(filt_spec[1], table=table, name=filt_spec[0])
            else:
                filt_spec = dict(filt_spec, table=table)
            filt = Filter.from_spec(filt_spec, {table: schema}, source_filters)
            filters.append(filt)

        # Resolve transforms
        transform_specs = spec.pop('transforms', [])
        params['transforms'] = [Transform.from_spec(tspec) for tspec in transform_specs]
        sql_transform_specs = spec.pop('sql_transforms', [])
        params['sql_transforms'] = [Transform.from_spec(tspec) for tspec in sql_transform_specs]

        # Instantiate and populate pre-cache
        precache = params.pop('precache', None)
        obj = cls(**params)
        if precache:
            obj.precache(precache)
        return obj

    def add_filter(
        self, filt: Filter | type[Filter] | Widget, field: str | None = None, **kwargs
    ):
        """
        Add a filter to the pipeline.

        Arguments
        ---------
        filt: Filter | Type[Filter]
           The filter instance or filter type to add.
        field: str | None
           The field to filter on (required to instantiate Filter type).
        """
        if isinstance(filt, str):
            filt = Filter._get_type(filt)
        elif isinstance(filt, Widget):
            filt = WidgetFilter(
                widget=filt, field=field, table=self.table,
                schema={self.table: self.schema}
            )
        if not isinstance(filt, Filter):
            tspec = f'{filt.__module__}.{filt.__name__}'
            filt = Filter.from_spec(
                dict({'type': tspec, 'field': field, 'table': self.table}, **kwargs),
                {self.table: self.schema}
            )
        self.filters.append(filt)
        filt.param.watch(self._update_data, ['value'])
        self._stale = True

    def add_transform(self, transform: Transform, **kwargs):
        """
        Add a (SQL)Transform to the pipeline.

        Arguments
        ---------
        filt: Transform
           The Transform instance to add.
        """
        fields = list(self.schema)
        if isinstance(transform, str):
            transform = Transform._get_type(transform)(**kwargs)
            for fparam in transform._field_params:
                transform.param[fparam].objects = fields
                transform.param.update(**{fparam: kwargs.get(fparam, fields)})
        else:
            for fparam in transform._field_params:
                transform.param[fparam].objects = fields
        if isinstance(transform, SQLTransform):
            self.sql_transforms.append(transform)
        else:
            self.transforms.append(transform)
        transform.param.watch(self._update_data, list(transform.param))
        self._stale = True

    def chain(
        self,
        filters: list[Filter] | None = None,
        transforms: list[Transform] | None = None,
        sql_transforms: list[Transform] | None = None,
        **kwargs
    ):
        """
        Chains additional filtering, transform and sql_transform operations
        on an existing pipeline. Note that if one or more sql_transforms
        are provided the existing table will be mirrored into a DuckDB
        database.

        Arguments
        ---------
        filters: List[Filter] | None
          Additional filters to apply on top of existing pipeline.
        transforms: List[Transform] | None
          Additional transforms to apply on top of existing pipeline.
        sql_transforms: List[SQLTransform] | None
          Additional filters to apply on top of existing pipeline.

        Returns
        -------
        Pipeline
        """
        chain_update = kwargs.pop('_chain_update', False)
        if sql_transforms:
            try:
                # Deferred: .sources.duckdb needs duckdb, which the core
                # install does not pull in.
                from .sources.duckdb import DuckDBSource
            except Exception as e:
                raise RuntimeError(
                    'Cannot chain SQL transforms on a Pipeline without '
                    'DuckDB. Ensure DuckDB is installed.'
                ) from e
            sql_src = DuckDBSource(uri=':memory:', mirrors={self.name: self})
            new = Pipeline(
                source=sql_src,
                filters=filters or [],
                table=self.name,
                sql_transforms=sql_transforms,
                transforms=transforms or []
            )
            self.param.watch(lambda e: setattr(new, '_stale', True), 'data')
        else:
            params = {
                'filters': filters or [],
                'transforms': transforms or [],
                'sql_transforms': [],
                'pipeline': self,
                'schema': get_dataframe_schema(self.data)['items']['properties'],
                'data': None
            }
            params.update(kwargs)
            new = self.clone(**params)
            if chain_update and not new.auto_update:
                self.param.watch(lambda e: new.param.trigger('update'), 'update')
        return new

    def clone(self, **params) -> Pipeline:
        """
        Create a new instance of the pipeline with optionally overridden parameter values.
        """
        return type(self)(**dict({p: v for p, v in self.param.values().items()
                                  if p != 'name'}, **params))

    def precache(
        self, queries: dict[str, dict[str, list[Any]]] | list[dict[str, dict[str, Any]]]
    ) -> None:
        """
        Populates the cache of the :class:`lumen.sources.base.Source` with the provided queries.

        Queries can be provided in two formats:

          - A dictionary containing 'filters' and 'variables'
            dictionaries each containing lists of values to compute
            a cross-product for, e.g.

              {
                'filters': {
                  <filter>': ['a', 'b', 'c', ...],
                  ...
                },
                'variables': {
                  <variable>: [0, 2, 4, ...],
                  ...
                }
              }
          - A list containing dictionaries of explicit values
            for each filter and variables.

              [{
                 'filters': {<filter>: 'a'},
                 'variables': {<variable>: 0}
               },
               {
                 'filters': {<filter>: 'a'},
                 'variables': {<variable>: 1}
               },
               ...
              ]
        """
        if not self.source.cache_dir or not self.precache:
            return

        if not isinstance(queries, list):
            queries = expand_queries(queries)

        old_auto = self.auto_update
        self.auto_update = False
        restore = None
        for qspec in tqdm.tqdm(queries, leave=True, file=sys.stdout):
            try:
                previous = self._set_spec(qspec)
                if restore is None:
                    restore = previous
                self._update_data(force=True)
            except Exception as e:
                raise e
        if restore:
            self._set_spec(restore)
            self._update_data(force=True)
        self.auto_update = old_auto

    def _set_spec(self, spec: dict[str, Any]):
        previous: dict[str, dict[str, Any]] = {'variables': {}, 'filters': {}}
        filters = self.traverse('filters')
        for var_name, var_val in spec.get('variables', {}).items():
            variable = state.variables._vars[var_name]
            previous['variables'][var_name] = variable.value
            variable.value = var_val
        filt_spec = spec.get('filters', {})
        for filt in filters:
            if filt.field in filt_spec:
                previous['filters'][filt.field] = filt.value
                filt.value = filt_spec[filt.field]
        return previous

    def traverse(self, type) -> list[Transform] | list[Filter]:
        """
        Returns all Filter or Transform objects in a potentially chained
        pipeline.
        """
        if type not in ('filters', 'transforms', 'sql_transforms'):
            raise TypeError(f'May only traverse Pipeline filters, transforms or sql_transforms, not {type}')
        objects = []
        pipeline = self
        while pipeline is not None:
            objects.extend(getattr(pipeline, type))
            pipeline = pipeline.pipeline
        return objects

    @property
    def control_panel(self) -> Column:
        col = Column()
        filters = [filt.panel for filt in self.traverse('filters')]
        if any(filters):
            col.append('<div style="font-size: 1.5em; font-weight: bold;">Filters</div>')
        col.extend([filt for filt in filters if filt is not None])
        transforms = self.traverse('transforms')+self.traverse('sql_transforms')
        controls = [t.control_panel for t in transforms if t.controls]
        if controls:
            col.append('<div style="font-size: 1.5em; font-weight: bold;">Transforms</div>')
        col.extend(controls)
        variables, variable_controls = [], []
        for transform in transforms:
            for ref in transform.refs:
                var_refs = VARIABLE_RE.findall(ref)
                for var_ref in var_refs:
                    if var_ref not in variables:
                        variables.append(var_ref)
        for var_ref in variables:
            vpanel = state.variables._vars[var_ref].panel
            if vpanel is not None:
                variable_controls.append(vpanel)
        if variable_controls:
            col.append('<div style="font-size: 1.5em; font-weight: bold;">Variables</div>')
        col.extend(variable_controls)
        if not self.auto_update:
            col.append(self._update_widget)
        return col


Pipeline.param.pipeline.class_ = Pipeline
