"""Typed ``sqlglot`` AST predicates for dialect-aware SQL filtering.

Predicates (:class:`Eq`, :class:`In`, :class:`Between`, :class:`Compare`,
:class:`IsNull`, :class:`Contains`, :class:`Within`, :class:`And`, :class:`Or`, :class:`Not`)
are coerced against the column's catalog type and compiled to ``sqlglot``
expressions for the source's dialect. On SQLite TEXT date columns a bare date
bound covers the whole day as a half-open interval, and a naive midnight
datetime matches both the bare date and the ``00:00:00`` spelling.
"""

from __future__ import annotations

import datetime as dt
import decimal
import math
import re

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any, Literal

import sqlglot

from sqlglot import exp

from ..transforms.sql import NO_BOOLEAN_LITERALS

if TYPE_CHECKING:
    from panel_flowdash.geometry import Shape
    from panel_flowdash.queryable import Predicate as FlowDashPredicate

ColumnType = Literal[
    "integer",
    "number",
    "boolean",
    "date",
    "timestamp",
    "text_date",
    "categorical",
    "string",
    "other",
]

CompareOp = Literal["=", "!=", "<", "<=", ">", ">="]
RangeClosed = Literal["both", "left", "right", "neither"]


_DIALECT_ALIASES: dict[str, str] = {
    "postgresql": "postgres",
    "mssql": "tsql",
}

_COMPARE_OP_ALIASES: dict[str, CompareOp] = {
    "=": "=",
    "==": "=",
    "eq": "=",
    "!=": "!=",
    "<>": "!=",
    "ne": "!=",
    "<": "<",
    "lt": "<",
    "<=": "<=",
    "le": "<=",
    ">": ">",
    "gt": ">",
    ">=": ">=",
    "ge": ">=",
}

# sqlglot 28 renamed the WITH arg of a query from "with" to "with_".
WITH_KEY = "with_" if "with_" in exp.Select.arg_types else "with"

_VALID_CLOSED = frozenset({"both", "left", "right", "neither"})
_ISO_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ISO_TEXT_DATE_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?$"
)
_SQL_INT_RE = re.compile(r"\b(?:TINYINT|SMALLINT|MEDIUMINT|INT|INTEGER|BIGINT|HUGEINT|INT\d+|UINT\d+|BYTEINT)\b", re.IGNORECASE)
_SQL_NUM_RE = re.compile(r"\b(?:FLOAT|DOUBLE|REAL|DECIMAL|NUMERIC|NUMBER|FLOAT\d+)\b", re.IGNORECASE)
_SQL_BOOL_RE = re.compile(r"\b(?:BOOL|BOOLEAN)\b", re.IGNORECASE)
_SQL_TS_RE = re.compile(r"\b(?:TIMESTAMP|TIMESTAMPTZ|DATETIME|DATETIME64)\b", re.IGNORECASE)
_SQL_DATE_RE = re.compile(r"\bDATE\b", re.IGNORECASE)
_SQL_STR_RE = re.compile(r"\b(?:CHAR|VARCHAR|NVARCHAR|TEXT|STRING|CLOB|UUID|STR)\b", re.IGNORECASE)


class PredicateError(ValueError):
    """Raised when a predicate cannot be coerced or applied to a column."""




def normalize_dialect(dialect: str | None) -> str | None:
    """Normalize a Lumen/SQLAlchemy dialect name for ``sqlglot``."""
    if not dialect:
        return None
    low = str(dialect).strip().lower()
    if low == "any" or not low:
        return None
    return _DIALECT_ALIASES.get(low, low)


def _is_na(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    cls_name = type(value).__name__
    if cls_name in ("NaTType", "NAType"):
        return True
    if cls_name == "datetime64":
        try:
            import numpy as np
            return bool(np.isnat(value))
        except Exception:
            return False
    return False


def unwrap_scalar(value: Any) -> Any:
    """Convert numpy, pandas, or PyArrow scalar objects to plain Python scalars."""
    if _is_na(value):
        return None
    cls_name = type(value).__name__
    if cls_name == "datetime64":
        import pandas as pd
        ts = pd.Timestamp(value)
        if pd.isna(ts):
            return None
        return ts if ts.nanosecond else ts.to_pydatetime(warn=False)
    if cls_name == "timedelta64":
        import pandas as pd
        td = pd.Timedelta(value)
        return None if pd.isna(td) else td.to_pytimedelta()
    if hasattr(value, "to_pydatetime") and callable(value.to_pydatetime):
        # Preserve pandas Timestamp when sub-microsecond nanoseconds are present.
        if getattr(value, "nanosecond", 0):
            return value
        try:
            return value.to_pydatetime(warn=False)
        except TypeError:
            return value.to_pydatetime()
    if hasattr(value, "as_py") and callable(value.as_py):
        return value.as_py()
    item = getattr(value, "item", None)
    if callable(item) and getattr(value, "ndim", None) == 0:
        unwrapped = item()
        return None if _is_na(unwrapped) else unwrapped
    return value


def _is_bare_date(value: Any) -> bool:
    return isinstance(value, dt.date) and not isinstance(value, dt.datetime)


def _is_naive_midnight(value: Any) -> bool:
    """True for a naive ``datetime`` at exact midnight (00:00:00.000000)."""
    return (
        isinstance(value, dt.datetime)
        and value.tzinfo is None
        and value.hour == 0
        and value.minute == 0
        and value.second == 0
        and value.microsecond == 0
        and getattr(value, "nanosecond", 0) == 0
    )


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_no_nul(value: Any) -> None:
    if isinstance(value, str) and "\x00" in value:
        raise PredicateError("cannot be compared with a value holding a NUL character")


def normalize_column_type(spec: Any, *, dialect: str | None = None) -> ColumnType | None:
    """Infer a canonical :data:`ColumnType` from a schema dict, ``ColumnMeta``, or dtype string."""
    if spec is None:
        return None
    norm_dialect = normalize_dialect(dialect)

    if isinstance(spec, str):
        low = spec.strip().lower()
        if low in ("integer", "number", "boolean", "date", "timestamp", "text_date", "categorical", "string", "other"):
            if low in ("date", "timestamp") and norm_dialect == "sqlite":
                return "text_date"
            return low  # type: ignore[return-value]
        if low == "datetime":
            return "text_date" if norm_dialect == "sqlite" else "timestamp"
        if low in ("category", "categorical", "enum"):
            return "categorical"
        if _SQL_BOOL_RE.search(spec):
            return "boolean"
        if _SQL_TS_RE.search(spec):
            return "text_date" if norm_dialect == "sqlite" else "timestamp"
        if _SQL_DATE_RE.search(spec):
            return "text_date" if norm_dialect == "sqlite" else "date"
        if _SQL_INT_RE.search(spec):
            return "integer"
        if _SQL_NUM_RE.search(spec):
            return "number"
        if _SQL_STR_RE.search(spec):
            return "string"
        return "other"

    if isinstance(spec, Mapping):
        if (explicit_kind := spec.get("kind")) is not None:
            return normalize_column_type(str(explicit_kind), dialect=norm_dialect)
        dtype = spec.get("dtype")
        if dtype is not None and str(dtype).lower() == "category":
            return "categorical"
        jtype = spec.get("type")
        jfmt = spec.get("format")
        if jtype == "integer":
            return "integer"
        if jtype == "number":
            return "number"
        if jtype == "boolean":
            return "boolean"
        if jtype == "string":
            if jfmt == "datetime":
                return "text_date" if norm_dialect == "sqlite" else "timestamp"
            if jfmt == "date":
                return "text_date" if norm_dialect == "sqlite" else "date"
            enum_vals = [v for v in (spec.get("enum") or ()) if v is not None]
            if enum_vals:
                if all(_is_bare_date(v) for v in enum_vals[:20]):
                    return "date"
                if all(isinstance(v, dt.datetime) for v in enum_vals[:20]):
                    return "timestamp"
                if norm_dialect == "sqlite" and all(
                    isinstance(v, str) and _ISO_TEXT_DATE_RE.match(v)
                    for v in enum_vals[:20]
                ):
                    return "text_date"
            return "string"
        if dtype is not None:
            return normalize_column_type(str(dtype), dialect=norm_dialect)
        return "other"

    # Duck-type panel_flowdash.queryable.ColumnMeta
    kind = getattr(spec, "kind", None)
    if kind is not None:
        return normalize_column_type(str(kind), dialect=norm_dialect)
    dtype = getattr(spec, "dtype", None)
    if dtype is not None:
        return normalize_column_type(str(dtype), dialect=norm_dialect)
    return None




@dataclass(frozen=True)
class Eq:
    """Equality predicate: ``column = value`` (or ``IS NULL`` when ``value is None``)."""

    column: str
    value: Any
    column_type: ColumnType | None = None
    nearest: bool = False

    def __post_init__(self) -> None:
        if not self.column:
            raise ValueError("Predicate column name must be non-empty.")
        object.__setattr__(self, "value", unwrap_scalar(self.value))

    @property
    def columns(self) -> frozenset[str]:
        return frozenset({self.column})


@dataclass(frozen=True)
class In:
    """Set membership predicate: ``column IN (...)`` or ``column NOT IN (...)``."""

    column: str
    values: tuple[Any, ...]
    negated: bool = False
    column_type: ColumnType | None = None
    nearest: bool = False

    def __post_init__(self) -> None:
        if not self.column:
            raise ValueError("Predicate column name must be non-empty.")
        raw = self.values
        if isinstance(raw, (str, bytes)) or not isinstance(raw, Iterable):
            raise ValueError(f"In predicate expects an iterable of values, got {raw!r}.")
        object.__setattr__(self, "values", tuple(unwrap_scalar(v) for v in raw))

    @property
    def columns(self) -> frozenset[str]:
        return frozenset({self.column})


@dataclass(frozen=True)
class Between:
    """Interval predicate on ``column`` with optional open bounds and endpoint closure."""

    column: str
    start: Any = None
    end: Any = None
    closed: RangeClosed = "both"
    column_type: ColumnType | None = None
    bucket: bool = False
    """Whether the interval selects the buckets of a truncated time dimension whose start is in it, rather than the rows."""

    def __post_init__(self) -> None:
        if not self.column:
            raise ValueError("Predicate column name must be non-empty.")
        if self.closed not in _VALID_CLOSED:
            raise ValueError(
                f"Between closed must be 'both', 'left', 'right', or 'neither', got {self.closed!r}."
            )
        object.__setattr__(self, "start", unwrap_scalar(self.start))
        object.__setattr__(self, "end", unwrap_scalar(self.end))

    @property
    def columns(self) -> frozenset[str]:
        return frozenset({self.column})


@dataclass(frozen=True)
class Compare:
    """Binary comparison predicate: ``column <op> value`` for ``=``, ``!=``, ``<``, ``<=``, ``>``, ``>=``."""

    column: str
    op: CompareOp
    value: Any
    column_type: ColumnType | None = None

    def __post_init__(self) -> None:
        if not self.column:
            raise ValueError("Predicate column name must be non-empty.")
        norm = _COMPARE_OP_ALIASES.get(str(self.op).strip().lower())
        if norm is None:
            raise ValueError(f"Unsupported comparison operator {self.op!r}.")
        object.__setattr__(self, "op", norm)
        object.__setattr__(self, "value", unwrap_scalar(self.value))

    @property
    def columns(self) -> frozenset[str]:
        return frozenset({self.column})


@dataclass(frozen=True)
class IsNull:
    """Null check predicate: ``column IS NULL`` or ``column IS NOT NULL``."""

    column: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not self.column:
            raise ValueError("Predicate column name must be non-empty.")

    @property
    def columns(self) -> frozenset[str]:
        return frozenset({self.column})


@dataclass(frozen=True)
class Contains:
    """Literal substring match predicate (escapes SQL LIKE wildcards)."""

    column: str
    value: str
    case_sensitive: bool = True

    def __post_init__(self) -> None:
        if not self.column:
            raise ValueError("Predicate column name must be non-empty.")
        val = unwrap_scalar(self.value)
        if not isinstance(val, str):
            raise ValueError(f"Contains expects a string value, got {val!r}.")
        object.__setattr__(self, "value", val)

    @property
    def columns(self) -> frozenset[str]:
        return frozenset({self.column})


@dataclass(frozen=True)
class And:
    """Logical conjunction of predicates."""

    predicates: tuple[SQLPredicate, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "predicates", tuple(self.predicates))

    @property
    def columns(self) -> frozenset[str]:
        cols: set[str] = set()
        for p in self.predicates:
            cols.update(p.columns)
        return frozenset(cols)


@dataclass(frozen=True)
class Or:
    """Logical disjunction of predicates."""

    predicates: tuple[SQLPredicate, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "predicates", tuple(self.predicates))

    @property
    def columns(self) -> frozenset[str]:
        cols: set[str] = set()
        for p in self.predicates:
            cols.update(p.columns)
        return frozenset(cols)


@dataclass(frozen=True)
class Not:
    """Logical negation of a predicate."""

    predicate: SQLPredicate

    @property
    def columns(self) -> frozenset[str]:
        return self.predicate.columns


@dataclass(frozen=True)
class Within:
    """Test a pair of numeric columns against a FlowDash selection shape."""

    column: str
    y: str
    shape: Shape
    spatial: bool = False

    def __post_init__(self):
        from panel_flowdash.geometry import Shape

        if not isinstance(self.shape, Shape):
            raise PredicateError("Expected a Box, Circle or Polygon selection shape.")

    @property
    def columns(self) -> frozenset[str]:
        return frozenset((self.column, self.y))

    @cached_property
    def expression(self) -> exp.Expression:
        from panel_flowdash.geometry import within_sql

        # Validation, fetch and the query cache compile the same lasso. Parse its edges once.
        return sqlglot.parse_one(within_sql(self.shape, "x", "y", spatial=self.spatial))


SQLPredicate = Eq | In | Between | Compare | IsNull | Contains | Within | And | Or | Not


@dataclass(frozen=True)
class Range:
    """
    A ``(start, end)`` filter condition value whose ``closed`` ends are
    included, e.g. ``closed="left"`` for a half-open time window. A plain
    tuple is closed on both ends; either bound may be None.
    """

    start: Any = None
    end: Any = None
    closed: RangeClosed = "both"

    def __post_init__(self) -> None:
        if self.closed not in _VALID_CLOSED:
            raise ValueError(
                f"Range closed must be 'both', 'left', 'right', or 'neither', got {self.closed!r}."
            )




def _coerce_number(value: Any) -> int | float | None:
    value = unwrap_scalar(value)
    if value is None:
        return None
    if isinstance(value, bool):
        raise PredicateError(f"holds numbers, and {value!r} is not one")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise PredicateError(f"holds numbers, and {value!r} is not a finite one")
        return int(value) if value.is_integer() else value
    if isinstance(value, str):
        _check_no_nul(value)
        try:
            num = decimal.Decimal(value.strip())
        except decimal.InvalidOperation:
            raise PredicateError(f"holds numbers, and {value!r} is not one") from None
        if not num.is_finite() or not math.isfinite(float(num)):
            raise PredicateError(f"holds numbers, and {value!r} is not a finite one")
        if num == num.to_integral_value():
            return int(num)
        return float(num)
    raise PredicateError(f"holds numbers, and {value!r} is not one")


def _coerce_date(value: Any) -> dt.date | None:
    value = unwrap_scalar(value)
    if value is None:
        return None
    if isinstance(value, str):
        _check_no_nul(value)
        text = value.strip()
        try:
            if _ISO_DATE_ONLY_RE.match(text):
                return dt.date.fromisoformat(text)
            return dt.datetime.fromisoformat(text).date()
        except ValueError:
            raise PredicateError(f"holds dates, and {value!r} is not one") from None
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    raise PredicateError(f"holds dates, and {value!r} is not one")


def _coerce_timestamp(value: Any, *, preserve_date: bool = False) -> dt.date | dt.datetime | None:
    value = unwrap_scalar(value)
    if value is None:
        return None
    if isinstance(value, str):
        _check_no_nul(value)
        text = value.strip()
        if preserve_date and _ISO_DATE_ONLY_RE.match(text):
            try:
                return dt.date.fromisoformat(text)
            except ValueError:
                raise PredicateError(f"holds dates, and {value!r} is not one") from None
        try:
            parsed = dt.datetime.fromisoformat(text)
        except ValueError:
            raise PredicateError(f"holds dates, and {value!r} is not one") from None
        return parsed
    if isinstance(value, dt.datetime):
        return value
    if isinstance(value, dt.date):
        if preserve_date:
            return value
        return dt.datetime.combine(value, dt.time())
    raise PredicateError(f"holds dates, and {value!r} is not one")


def _coerce_bool(value: Any) -> bool | None:
    value = unwrap_scalar(value)
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    raise PredicateError(f"holds booleans, and {value!r} is not one")


def _coerce_text(value: Any) -> str | None:
    value = unwrap_scalar(value)
    if value is None:
        return None
    if isinstance(value, str):
        _check_no_nul(value)
        return value
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, (dt.datetime, dt.date)):
        return value.isoformat()
    return str(value)


def _coerce_scalar_for_type(
    value: Any,
    column_type: ColumnType | None,
    *,
    is_range: bool = False,
) -> Any:
    value = unwrap_scalar(value)
    _check_no_nul(value)
    if value is None or column_type is None or column_type == "other":
        return value
    if column_type in ("integer", "number"):
        return _coerce_number(value)
    if column_type == "date":
        return _coerce_date(value)
    if column_type in ("timestamp", "text_date"):
        return _coerce_timestamp(value, preserve_date=is_range)
    if column_type == "boolean":
        return _coerce_bool(value)
    if column_type == "string":
        if is_range:
            if not isinstance(value, str):
                raise PredicateError(
                    "holds text, which a range of numbers or dates cannot compare"
                )
            return value
        return _coerce_text(value)
    if column_type == "categorical":
        return value
    return value


def _split_conjunction(predicate: SQLPredicate) -> list[SQLPredicate]:
    """Return the predicates a top-level ``And`` joins, nested ones included, or *predicate* on its own."""
    if isinstance(predicate, And):
        return [member for part in predicate.predicates for member in _split_conjunction(part)]
    return [predicate]


def coerce_predicate(
    predicate: SQLPredicate,
    column_type: ColumnType | None,
    *,
    allow_nearest: bool = False,
) -> SQLPredicate:
    """Validate and coerce *predicate*'s values against *column_type*.

    Raises :class:`PredicateError` with a user-facing reason when the predicate
    cannot be compared against a column of *column_type*.
    """
    if isinstance(predicate, And):
        return And(tuple(coerce_predicate(p, column_type, allow_nearest=allow_nearest) for p in predicate.predicates))
    if isinstance(predicate, Or):
        return Or(tuple(coerce_predicate(p, column_type, allow_nearest=allow_nearest) for p in predicate.predicates))
    if isinstance(predicate, Not):
        return Not(coerce_predicate(predicate.predicate, column_type, allow_nearest=allow_nearest))
    if isinstance(predicate, (IsNull, Within)):
        return predicate

    effective_type = column_type if column_type is not None else getattr(predicate, "column_type", None)

    if isinstance(predicate, Contains):
        if effective_type is not None and effective_type not in ("string", "categorical", "text_date", "other"):
            raise PredicateError(f"holds {effective_type} values, which cannot be searched as text")
        _check_no_nul(predicate.value)
        return predicate

    if isinstance(predicate, Eq):
        if predicate.nearest and not allow_nearest:
            raise PredicateError("nearest matching is only supported on gridded coordinates")
        val = _coerce_scalar_for_type(predicate.value, effective_type, is_range=False)
        return Eq(predicate.column, val, column_type=effective_type, nearest=predicate.nearest)

    if isinstance(predicate, In):
        if predicate.nearest and not allow_nearest:
            raise PredicateError("nearest matching is only supported on gridded coordinates")
        vals = tuple(_coerce_scalar_for_type(v, effective_type, is_range=False) for v in predicate.values)
        return In(
            predicate.column,
            vals,
            negated=predicate.negated,
            column_type=effective_type,
            nearest=predicate.nearest,
        )

    if isinstance(predicate, Compare):
        if predicate.op in ("<", "<=", ">", ">="):
            if predicate.value is None:
                raise PredicateError(f"{predicate.op!r} requires a non-null value")
            if effective_type == "boolean":
                raise PredicateError("holds booleans, which have no range")
            val = _coerce_scalar_for_type(predicate.value, effective_type, is_range=True)
        else:
            val = _coerce_scalar_for_type(predicate.value, effective_type, is_range=False)
        return Compare(predicate.column, predicate.op, val, column_type=effective_type)

    if isinstance(predicate, Between):
        if effective_type == "boolean":
            raise PredicateError("holds booleans, which have no range")
        start = _coerce_scalar_for_type(predicate.start, effective_type, is_range=True)
        end = _coerce_scalar_for_type(predicate.end, effective_type, is_range=True)
        return Between(
            predicate.column,
            start,
            end,
            closed=predicate.closed,
            column_type=effective_type,
            bucket=predicate.bucket,
        )

    raise PredicateError(f"Unsupported predicate type {type(predicate).__name__}.")




def from_flowdash_predicate(
    pred: FlowDashPredicate | SQLPredicate,
    *,
    column_type: ColumnType | None = None,
    allow_nearest: bool = False,
) -> SQLPredicate:
    """Convert a FlowDash ``Predicate`` (or existing ``SQLPredicate``) into a typed ``SQLPredicate``."""
    if isinstance(pred, (Eq, In, Between, Compare, IsNull, Contains, Within, And, Or, Not)):
        if column_type is not None:
            return coerce_predicate(pred, column_type, allow_nearest=allow_nearest)
        return pred

    col = pred.field
    op = pred.op
    vals = pred.values
    nearest = bool(getattr(pred, "nearest", False))

    converted: SQLPredicate
    if op == "is_null":
        converted = IsNull(col, negated=False)
    elif op == "is_not_null":
        converted = IsNull(col, negated=True)
    elif op == "eq":
        converted = Eq(col, vals[0], column_type=column_type, nearest=nearest)
    elif op == "ne":
        converted = Compare(col, "!=", vals[0], column_type=column_type)
    elif op in ("lt", "le", "gt", "ge"):
        converted = Compare(col, _COMPARE_OP_ALIASES[op], vals[0], column_type=column_type)
    elif op == "in":
        converted = In(col, vals, negated=False, column_type=column_type, nearest=nearest)
    elif op == "not_in":
        converted = In(col, vals, negated=True, column_type=column_type)
    elif op == "range":
        converted = Between(
            col,
            vals[0],
            vals[1],
            closed=getattr(pred, "closed", "both"),
            column_type=column_type,
        )
    elif op == "within":
        converted = Within(col, pred.y, vals[0])
    elif op == "contains":
        raw = unwrap_scalar(vals[0])
        if not isinstance(raw, str):
            raise PredicateError(f"contains expects a string, got {raw!r}")
        converted = Contains(col, raw, case_sensitive=True)
    else:
        raise PredicateError(f"Unsupported predicate op {op!r}.")

    return coerce_predicate(converted, column_type, allow_nearest=allow_nearest)


def _is_range_like(value: Any) -> bool:
    if isinstance(value, Range):
        return True
    if isinstance(value, (tuple, slice)):
        return isinstance(value, slice) or len(value) == 2
    return type(value).__name__ == "Range" and hasattr(value, "start") and hasattr(value, "end")


def _from_range_like(
    column: str,
    value: Any,
    *,
    column_type: ColumnType | None = None,
) -> Between | None:
    if isinstance(value, slice):
        start, end, closed = value.start, value.stop, "both"
    elif isinstance(value, tuple) and len(value) == 2:
        start, end, closed = value[0], value[1], "both"
    elif type(value).__name__ == "Range" and hasattr(value, "start") and hasattr(value, "end"):
        start = value.start
        end = value.end
        closed = getattr(value, "closed", "both")
    else:
        raise PredicateError(f"Expected a range, got {value!r}.")
    start = unwrap_scalar(start)
    end = unwrap_scalar(end)
    if start is None and end is None:
        return None
    return Between(column, start, end, closed=closed, column_type=column_type)


def from_lumen_condition(
    column: str,
    value: Any,
    *,
    column_type: ColumnType | None = None,
) -> SQLPredicate | None:
    """Convert a legacy Lumen ``(column, value)`` filter condition into a typed ``SQLPredicate``.

    Returns ``None`` for an open/no-op condition such as ``(None, None)``.
    """
    # Explicit NaT never equals anything (matches no rows).
    if type(value).__name__ in ("datetime64", "NaTType") and _is_na(value):
        return In(column, (), column_type=column_type)

    val = unwrap_scalar(value)
    if val is None:
        return IsNull(column, negated=False)
    if isinstance(val, bool):
        return Eq(column, val, column_type=column_type or "boolean")
    if _is_bare_date(val):
        # In Lumen filter conditions, a bare date means its whole day [d, d+1).
        return Between(column, val, val, closed="both", column_type=column_type)
    if isinstance(val, (int, float, str, dt.datetime)):
        return Eq(column, val, column_type=column_type)
    if _is_range_like(val):
        return _from_range_like(column, val, column_type=column_type)
    if isinstance(val, list):
        if not val:
            # In Lumen filter conditions (e.g. an empty MultiSelect), [] leaves data unfiltered.
            return None
        if all(_is_range_like(v) for v in val):
            parts = [
                p for p in (_from_range_like(column, v, column_type=column_type) for v in val)
                if p is not None
            ]
            if not parts:
                return None
            return parts[0] if len(parts) == 1 else Or(tuple(parts))
        if any(_is_range_like(v) for v in val):
            raise PredicateError(f"Condition {value!r} on {column!r} mixes ranges with other values.")
        unwrapped = [unwrap_scalar(v) for v in val]
        if any(isinstance(v, bool) for v in unwrapped):
            if not all(isinstance(v, bool) for v in unwrapped):
                raise PredicateError(f"Condition {value!r} on {column!r} mixes booleans with other values.")
            return In(column, tuple(unwrapped), column_type=column_type or "boolean")
        return In(column, tuple(unwrapped), column_type=column_type)
    raise PredicateError(f"Unsupported condition {value!r} on column {column!r}.")




def _always_false() -> exp.Expression:
    return exp.EQ(this=exp.Literal.number(1), expression=exp.Literal.number(0))


def _col_expr(
    column: str,
    *,
    table: str | None = None,
    column_map: Mapping[str, str | exp.Expression] | None = None,
) -> exp.Expression:
    if column_map and column in column_map:
        mapped = column_map[column]
        if isinstance(mapped, exp.Expression):
            return mapped.copy()
        column = mapped
    return exp.Column(
        this=exp.Identifier(this=column, quoted=True),
        table=exp.Identifier(this=table, quoted=True) if table else None,
    )


def _format_datetime(value: dt.datetime) -> str:
    return value.isoformat(sep=" ")


def _typed_date_literal(value: dt.date, dialect: str | None, column_type: ColumnType | None) -> exp.Expression:
    lit = exp.Literal.string(value.isoformat())
    if dialect == "bigquery" and column_type == "date":
        return exp.Cast(this=lit, to=exp.DataType.build("DATE"))
    if dialect == "bigquery" and column_type == "timestamp":
        return exp.Cast(this=exp.Literal.string(f"{value.isoformat()} 00:00:00"), to=exp.DataType.build("TIMESTAMP"))
    return lit


def _typed_timestamp_literal(value: dt.datetime, dialect: str | None, column_type: ColumnType | None) -> exp.Expression:
    text = _format_datetime(value)
    lit = exp.Literal.string(text)
    if dialect == "bigquery" and column_type == "timestamp":
        return exp.Cast(this=lit, to=exp.DataType.build("TIMESTAMP"))
    if dialect == "bigquery" and column_type == "date":
        return exp.Cast(this=exp.Literal.string(value.date().isoformat()), to=exp.DataType.build("DATE"))
    return lit


def _literal_expr(
    value: Any,
    *,
    dialect: str | None = None,
    column_type: ColumnType | None = None,
) -> exp.Expression:
    value = unwrap_scalar(value)
    if value is None:
        return exp.Null()
    if isinstance(value, bool):
        if dialect in NO_BOOLEAN_LITERALS:
            return exp.Literal.number(1 if value else 0)
        return exp.Boolean(this=value)
    if isinstance(value, (int, float)):
        return exp.Literal.number(value)
    if isinstance(value, dt.datetime):
        return _typed_timestamp_literal(value, dialect, column_type)
    if isinstance(value, dt.date):
        return _typed_date_literal(value, dialect, column_type)
    return exp.Literal.string(str(value))


def _midnight_literals(
    value: Any,
    *,
    dialect: str | None = None,
    column_type: ColumnType | None = None,
) -> list[exp.Expression]:
    """Return SQL literal(s) for *value*, yielding both spellings for naive midnight datetimes.

    On SQLite TEXT (and DuckDB VARCHAR) columns, ``'2001-05-17'`` sorts before
    ``'2001-05-17 00:00:00'``, while typed ``DATE``/``TIMESTAMP`` columns parse
    both strings to the same instant. Emitting both spellings for ``=`` / ``IN``
    and choosing the right one for bound operators keeps all backends consistent.
    """
    value = unwrap_scalar(value)
    if _is_naive_midnight(value):
        if dialect == "bigquery" and column_type in ("date", "timestamp"):
            return [_literal_expr(value, dialect=dialect, column_type=column_type)]
        return [
            _typed_date_literal(value.date(), dialect, column_type),
            _typed_timestamp_literal(value, dialect, column_type),
        ]
    return [_literal_expr(value, dialect=dialect, column_type=column_type)]


def _bound_literal(
    value: Any,
    *,
    bare_date_if_midnight: bool,
    dialect: str | None = None,
    column_type: ColumnType | None = None,
) -> exp.Expression:
    """Return the bound literal: bare date on ``>=``/``<``, ``00:00:00`` on ``<=``/``>``."""
    literals = _midnight_literals(value, dialect=dialect, column_type=column_type)
    return literals[0] if bare_date_if_midnight else literals[-1]


def _day_bounds(
    start: Any,
    start_in: bool,
    end: Any,
    end_in: bool,
) -> tuple[Any, bool, Any, bool, bool]:
    """Expand whole-day ``datetime.date`` bounds to half-open intervals.

    Returns ``(start, start_in, end, end_in, matches_nothing)``.
    """
    if _is_bare_date(start) and not start_in:
        if start == dt.date.max:
            return None, False, None, False, True
        start = start + dt.timedelta(days=1)
        start_in = True
    if _is_bare_date(end) and end_in:
        if end == dt.date.max:
            end = None
            end_in = False
        else:
            end = end + dt.timedelta(days=1)
            end_in = False
    return start, start_in, end, end_in, False


def _compile_between(
    col: exp.Expression,
    pred: Between,
    *,
    dialect: str | None = None,
    column_type: ColumnType | None = None,
) -> exp.Expression | None:
    start = pred.start
    end = pred.end
    if start is None and end is None:
        return None
    start_in = pred.closed in ("both", "left")
    end_in = pred.closed in ("both", "right")

    start, start_in, end, end_in, empty = _day_bounds(start, start_in, end, end_in)
    if empty:
        return _always_false()
    if start is None and end is None:
        return None

    start_lit = (
        _bound_literal(start, bare_date_if_midnight=start_in, dialect=dialect, column_type=column_type)
        if start is not None
        else None
    )
    end_lit = (
        _bound_literal(end, bare_date_if_midnight=not end_in, dialect=dialect, column_type=column_type)
        if end is not None
        else None
    )

    if start_lit is not None and end_lit is not None and start_in and end_in:
        return col.between(start_lit, end_lit)

    lower = upper = None
    if start_lit is not None:
        lower = (col >= start_lit) if start_in else (col > start_lit)
    if end_lit is not None:
        upper = (col <= end_lit) if end_in else (col < end_lit)
    if lower is not None and upper is not None:
        return exp.and_(lower, upper)
    return lower if lower is not None else upper


def _compile_contains(
    col: exp.Expression,
    pred: Contains,
    *,
    dialect: str | None = None,
) -> exp.Expression:
    # SQLite's LIKE is ASCII case-insensitive; use INSTR for exact case-sensitive match.
    if dialect == "sqlite":
        if pred.case_sensitive:
            instr = exp.Anonymous(this="INSTR", expressions=[col, exp.Literal.string(pred.value)])
        else:
            instr = exp.Anonymous(
                this="INSTR",
                expressions=[exp.Lower(this=col), exp.Literal.string(pred.value.lower())],
            )
        return exp.GT(this=instr, expression=exp.Literal.number(0))

    escaped = pred.value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    pattern = f"%{escaped}%"
    if pred.case_sensitive:
        like_expr = exp.Like(this=col, expression=exp.Literal.string(pattern))
    else:
        like_expr = exp.Like(
            this=exp.Lower(this=col),
            expression=exp.Literal.string(pattern.lower()),
        )
    return exp.Escape(this=like_expr, expression=exp.Literal.string("\\"))


def compile_predicate(
    predicate: SQLPredicate,
    *,
    dialect: str | None = None,
    table: str | None = None,
    column_types: Mapping[str, ColumnType] | None = None,
    column_map: Mapping[str, str | exp.Expression] | None = None,
) -> exp.Expression | None:
    """Compile a single typed :data:`SQLPredicate` into a ``sqlglot`` AST expression.

    Returns ``None`` when the predicate is a no-op (e.g. ``Between(col, None, None)``,
    empty ``And``, or empty ``In(..., negated=True)``).
    """
    norm_dialect = normalize_dialect(dialect)

    if isinstance(predicate, And):
        compiled = [
            expr
            for p in predicate.predicates
            if (
                expr := compile_predicate(
                    p,
                    dialect=norm_dialect,
                    table=table,
                    column_types=column_types,
                    column_map=column_map,
                )
            )
            is not None
        ]
        if not compiled:
            return None
        return compiled[0] if len(compiled) == 1 else exp.and_(*compiled)

    if isinstance(predicate, Or):
        if not predicate.predicates:
            return _always_false()
        compiled = []
        for p in predicate.predicates:
            expr = compile_predicate(
                p,
                dialect=norm_dialect,
                table=table,
                column_types=column_types,
                column_map=column_map,
            )
            if expr is None:
                # Disjunction containing a tautology is itself a tautology (no-op).
                return None
            compiled.append(expr)
        return compiled[0] if len(compiled) == 1 else exp.or_(*compiled)

    if isinstance(predicate, Not):
        inner = compile_predicate(
            predicate.predicate,
            dialect=norm_dialect,
            table=table,
            column_types=column_types,
            column_map=column_map,
        )
        if inner is None:
            return _always_false()
        return exp.Not(this=exp.Paren(this=inner))

    col = _col_expr(predicate.column, table=table, column_map=column_map)
    if isinstance(predicate, Within):
        coordinates = {"x": col, "y": _col_expr(predicate.y, table=table, column_map=column_map)}

        def coordinate(node: exp.Expression) -> exp.Expression:
            if not isinstance(node, exp.Column):
                return node
            if node.name not in coordinates:
                raise PredicateError(f"Unexpected shape coordinate {node.name!r}.")
            return coordinates[node.name].copy()

        return predicate.expression.transform(coordinate)

    col_type = (
        (column_types or {}).get(predicate.column)
        or getattr(predicate, "column_type", None)
    )
    if norm_dialect == "sqlite" and col_type in ("date", "timestamp"):
        col_type = "text_date"

    if isinstance(predicate, IsNull):
        null_check = col.is_(exp.Null())
        return null_check.not_() if predicate.negated else null_check

    if isinstance(predicate, Contains):
        return _compile_contains(col, predicate, dialect=norm_dialect)

    if isinstance(predicate, Eq):
        val = predicate.value
        if val is None:
            return col.is_(exp.Null())
        if _is_bare_date(val) and (col_type in ("text_date", "timestamp", None) or norm_dialect == "sqlite"):
            return _compile_between(
                col,
                Between(predicate.column, val, val, closed="both", column_type=col_type),
                dialect=norm_dialect,
                column_type=col_type,
            )
        literals = _midnight_literals(val, dialect=norm_dialect, column_type=col_type)
        if len(literals) > 1:
            return col.isin(*literals)
        return col.eq(literals[0])

    if isinstance(predicate, Compare):
        val = predicate.value
        op = predicate.op
        if op == "=":
            return compile_predicate(
                Eq(predicate.column, val, column_type=col_type),
                dialect=norm_dialect,
                table=table,
                column_types=column_types,
                column_map=column_map,
            )
        if op == "!=":
            if val is None:
                return col.is_(exp.Null()).not_()
            if _is_bare_date(val) and (col_type in ("text_date", "timestamp", None) or norm_dialect == "sqlite"):
                # Whole-day inequality: < d OR >= d+1
                lower = col < _typed_date_literal(val, norm_dialect, col_type)
                if val == dt.date.max:
                    return lower
                upper = col >= _typed_date_literal(val + dt.timedelta(days=1), norm_dialect, col_type)
                return exp.or_(lower, upper)
            literals = _midnight_literals(val, dialect=norm_dialect, column_type=col_type)
            if len(literals) > 1:
                return col.isin(*literals).not_()
            return col.neq(literals[0])
        if val is None:
            raise PredicateError(f"{op!r} requires a non-null value")
        # Ordering comparison (<, <=, >, >=) with whole-day date and midnight handling.
        if _is_bare_date(val):
            if op == ">=":
                return col >= _typed_date_literal(val, norm_dialect, col_type)
            if op == "<":
                return col < _typed_date_literal(val, norm_dialect, col_type)
            if op == "<=":
                if val == dt.date.max:
                    return None
                return col < _typed_date_literal(val + dt.timedelta(days=1), norm_dialect, col_type)
            # op == ">"
            if val == dt.date.max:
                return _always_false()
            return col >= _typed_date_literal(val + dt.timedelta(days=1), norm_dialect, col_type)

        bare = op in (">=", "<")
        lit = _bound_literal(val, bare_date_if_midnight=bare, dialect=norm_dialect, column_type=col_type)
        if op == "<":
            return col < lit
        if op == "<=":
            return col <= lit
        if op == ">":
            return col > lit
        return col >= lit

    if isinstance(predicate, Between):
        return _compile_between(col, predicate, dialect=norm_dialect, column_type=col_type)

    if isinstance(predicate, In):
        values = predicate.values
        if not values:
            return None if predicate.negated else _always_false()

        has_null = any(v is None for v in values)
        non_null = [v for v in values if v is not None]

        if not non_null:
            return col.is_(exp.Null()).not_() if predicate.negated else col.is_(exp.Null())

        # Expand naive midnights into both bare-date and midnight-timestamp literals.
        literals: list[exp.Expression] = []
        for v in non_null:
            if _is_bare_date(v) and col_type in ("text_date", "timestamp"):
                literals.extend(
                    _midnight_literals(
                        dt.datetime.combine(v, dt.time()),
                        dialect=norm_dialect,
                        column_type=col_type,
                    )
                )
            else:
                literals.extend(_midnight_literals(v, dialect=norm_dialect, column_type=col_type))

        if predicate.negated:
            # SQL NOT IN naturally rejects NULLs too; adding IS NOT NULL is explicit.
            return exp.and_(col.isin(*literals).not_(), col.is_(exp.Null()).not_())

        in_expr = col.isin(*literals)
        if has_null:
            return exp.or_(col.is_(exp.Null()), in_expr)
        return in_expr

    raise PredicateError(f"Unsupported predicate type {type(predicate).__name__}.")


def compile_predicates(
    predicates: Sequence[SQLPredicate],
    *,
    dialect: str | None = None,
    table: str | None = None,
    column_types: Mapping[str, ColumnType] | None = None,
    column_map: Mapping[str, str | exp.Expression] | None = None,
) -> exp.Expression | None:
    """Compile a sequence of predicates combined with ``AND``."""
    if not predicates:
        return None
    return compile_predicate(
        And(tuple(predicates)),
        dialect=dialect,
        table=table,
        column_types=column_types,
        column_map=column_map,
    )


def _unwrap_cast_column(node: exp.Expression | None, *, unwrap_cast: bool = True) -> exp.Column | None:
    wrappers: tuple[type[exp.Expression], ...] = (
        (exp.Cast, exp.TryCast, exp.TsOrDsToTimestamp, exp.TsOrDsToDate, exp.Paren)
        if unwrap_cast
        else (exp.TsOrDsToTimestamp, exp.TsOrDsToDate, exp.Paren)
    )
    while node is not None:
        if isinstance(node, exp.Column):
            return node
        if isinstance(node, wrappers):
            node = node.this
            continue
        break
    return None


def extract_truncated_column(expr: exp.Expression, *, unwrap_cast: bool = True) -> exp.Column | None:
    """If *expr* is a time-grain truncation of a single column, return that ``Column``.

    Recognizes ``DATE_TRUNC(...)``, ``TIMESTAMP_TRUNC(...)``, SQLite
    ``DATE(col, ...)`` and ``STRFTIME(..., col)``.
    """
    unaliased = expr.unalias()
    # DATE_TRUNC('week', col) / TIMESTAMP_TRUNC
    if isinstance(unaliased, (exp.TimestampTrunc, exp.DateTrunc)):
        return _unwrap_cast_column(unaliased.this, unwrap_cast=unwrap_cast)
    # STRFTIME('%Y-%m-01', col) parsed by sqlglot as TimeToStr
    if isinstance(unaliased, exp.TimeToStr):
        return _unwrap_cast_column(unaliased.this, unwrap_cast=unwrap_cast)
    # DATE(col)
    if isinstance(unaliased, exp.Date):
        return _unwrap_cast_column(unaliased.this, unwrap_cast=unwrap_cast)
    # SQLite DATE(col, 'start of month', ...) or STRFTIME(fmt, col) or DATE_TRUNC(unit, col)
    if isinstance(unaliased, exp.Anonymous):
        fname = str(unaliased.this).lower()
        args = unaliased.expressions
        if fname == "date" and args:
            return _unwrap_cast_column(args[0], unwrap_cast=unwrap_cast)
        if fname in ("strftime", "date_trunc", "timestamp_trunc") and len(args) >= 2:
            return _unwrap_cast_column(args[1], unwrap_cast=unwrap_cast)
    return None


def _has_top_level_node(select_ast: exp.Select, node_types: tuple[type[exp.Expression], ...]) -> bool:
    """Return True if *select_ast* contains *node_types* outside nested subqueries/CTEs."""
    stack: list[exp.Expression] = list(select_ast.expressions)
    for clause in ("having", "qualify", "order"):
        if (node := select_ast.args.get(clause)) is not None:
            stack.append(node)
    while stack:
        curr = stack.pop()
        if isinstance(curr, node_types):
            return True
        if isinstance(curr, (exp.Subquery, exp.Select, exp.Union)):
            continue
        for child in curr.iter_expressions():
            stack.append(child)
    return False


def _matches_group_expr(
    group_exprs: Sequence[exp.Expression],
    proj_index: int,
    alias: str,
    target_expr: exp.Expression,
) -> bool:
    """Check whether projection *proj_index* (*alias*, *target_expr*) is in ``GROUP BY``."""
    target_sql = target_expr.sql().lower()
    alias_low = alias.lower()
    for g in group_exprs:
        if isinstance(g, exp.Literal) and g.is_int and int(g.this) == proj_index:
            return True
        if isinstance(g, exp.Column) and not g.table and g.name.lower() == alias_low:
            return True
        if g.sql().lower() == target_sql:
            return True
    return False


def analyze_select_pushdown(
    select_ast: exp.Expression,
) -> tuple[bool, bool, bool, dict[str, exp.Column], dict[str, exp.Expression], set[str]]:
    """Inspect a parsed SQL statement for safe pre-aggregation predicate push-down.

    Returns ``(can_push, has_agg, has_star, plain_columns, truncated_columns, output_names)``:
    - ``can_push``: whether predicates may be added to ``select_ast``'s ``WHERE`` clause.
    - ``has_agg``: whether ``select_ast`` contains a ``GROUP BY`` or aggregate function.
    - ``has_star``: whether ``select_ast`` projects ``*``.
    - ``plain_columns``: output alias -> underlying ``exp.Column`` safe to push into ``WHERE``.
    - ``truncated_columns``: output alias -> the grain truncation expression of a
      time dimension (e.g. ``DATE_TRUNC('week', col)``), which predicates on the
      bucket filter in ``WHERE`` before ``GROUP BY`` with the same result as
      filtering the buckets afterwards.
    - ``output_names``: set of explicit output column names (empty if only ``SELECT *``).
    """
    if not isinstance(select_ast, exp.Select):
        return False, False, False, {}, {}, set()

    has_blockers = bool(
        select_ast.args.get("limit") is not None
        or select_ast.args.get("offset") is not None
        or select_ast.args.get("distinct") is not None
        or _has_top_level_node(select_ast, (exp.Window,))
    )
    group = select_ast.args.get("group")
    group_exprs: list[exp.Expression] = list(group.expressions) if group else []
    has_agg = bool(group_exprs) or _has_top_level_node(select_ast, (exp.AggFunc,))

    plain: dict[str, exp.Column] = {}
    truncated: dict[str, exp.Expression] = {}
    outputs: set[str] = set()
    has_star = False

    for idx, proj in enumerate(select_ast.expressions, start=1):
        if isinstance(proj, exp.Star) or (isinstance(proj, exp.Column) and isinstance(proj.this, exp.Star)):
            has_star = True
            continue
        alias = proj.alias_or_name
        if alias:
            outputs.add(alias)
        if has_blockers:
            continue
        unaliased = proj.unalias()
        if isinstance(unaliased, exp.Column):
            if not has_agg or _matches_group_expr(group_exprs, idx, alias, unaliased):
                plain[alias] = unaliased
        elif extract_truncated_column(unaliased) is not None:
            if not has_agg or _matches_group_expr(group_exprs, idx, alias, unaliased):
                truncated[alias] = unaliased

    if has_blockers:
        return False, has_agg, has_star, {}, {}, outputs

    return True, has_agg, has_star, plain, truncated, outputs


def wrap_query_as_subquery(
    ast: exp.Expression,
    alias: str,
) -> tuple[exp.Expression, exp.With | None]:
    """Wrap *ast* as a derived table with *alias*, lifting any top-level ``WITH`` CTEs.

    Lifting ``WITH`` onto the outer ``SELECT`` keeps CTE queries valid in
    dialects that forbid ``WITH`` inside derived tables (PostgreSQL, Snowflake,
    T-SQL), and wrapping ``PIVOT`` directly avoids ``AttributeError``.
    """
    if isinstance(ast, exp.Alias):
        return ast, None
    if isinstance(ast, exp.Pivot):
        return (
            exp.Subquery(this=ast.copy(), alias=exp.TableAlias(this=exp.to_identifier(alias))),
            None,
        )
    inner = ast.copy()
    with_clause = inner.args.pop(WITH_KEY, None) if isinstance(inner, exp.Select) else None
    safe_alias = alias
    if with_clause is not None:
        cte_names = {cte.alias_or_name.lower() for cte in with_clause.expressions}
        while safe_alias.lower() in cte_names:
            safe_alias = f"_{safe_alias}"
    return inner.subquery(safe_alias), with_clause


def _dimension_expr(mapped: str | exp.Expression | None) -> exp.Expression | None:
    """The grain truncation a time dimension filters on, when an output column has its name.

    Only a truncation is unambiguous: a predicate on any other dimension named
    like an output column may mean that column (a filter on a source column a
    dimension shadows), so it keeps filtering the column. Returns ``None`` for
    anything else and for an expression reading a table-qualified column,
    which only the base query can resolve.
    """
    if mapped is None or isinstance(mapped, str):
        return None
    if extract_truncated_column(mapped) is None or any(col.table for col in mapped.find_all(exp.Column)):
        return None
    return mapped


def _reads_joined_tables(select: exp.Select) -> bool:
    """Whether *select* reads more than one table, so a bare column name may be ambiguous in it."""
    if select.args.get("joins") or select.args.get("laterals"):
        return True
    # ``FROM a JOIN b SELECT *`` and ``FROM (a JOIN b)`` keep the join on the first table.
    source = select.args.get("from_") or select.args.get("from")
    while isinstance(source, (exp.From, exp.Subquery, exp.Table)):
        if source.args.get("joins"):
            return True
        source = source.this
    return False


def _star_changes(select: exp.Select, names: Iterable[str]) -> bool:
    """Whether an output column in *names* of a ``SELECT *`` may be another column in its ``WHERE``.

    A joined table can have a column of that name too, and ``REPLACE`` or
    ``RENAME`` only apply after ``WHERE``.
    """
    if _reads_joined_tables(select):
        return True
    names = {name.lower() for name in names}
    stars = [proj.this if isinstance(proj, exp.Column) else proj for proj in select.expressions if proj.is_star]
    changed = [column for star in stars for key in ("replace", "rename") for column in star.args.get(key) or []]
    return any(column.alias.lower() in names for column in changed)


def push_predicates_into_sql(
    sql: str,
    predicates: Sequence[SQLPredicate],
    *,
    dialect: str | None = None,
    column_types: Mapping[str, ColumnType] | None = None,
    pre_aggregation_columns: Mapping[str, str | exp.Expression] | None = None,
) -> tuple[str, list[tuple[SQLPredicate, str]]]:
    """Apply typed *predicates* to *sql*, pushing valid predicates below ``GROUP BY``.

    Returns ``(new_sql, unapplied)`` where ``unapplied`` lists ``(predicate, reason)``
    for predicates that target a non-output column blocked by an aggregation or
    query boundary.

    ``pre_aggregation_columns`` maps a metric dimension to an expression over the
    output columns of *sql*. A predicate on a grain-truncated time dimension
    filters on the truncation, also when *sql* has an output column of the same name.
    """
    if not predicates:
        return sql, []

    norm_dialect = normalize_dialect(dialect)
    ast = sqlglot.parse_one(sql, read=norm_dialect)
    can_push, has_agg, has_star, plain_cols, trunc_cols, output_names = analyze_select_pushdown(ast)
    if has_star:
        # The star may return a column of the same name, which the result then means.
        plain_cols, trunc_cols = {}, {}
    # Engines fold the case of unquoted names, so the result may spell a name differently.
    folded_outputs = {name.lower() for name in output_names}

    pre_exprs: list[exp.Expression] = []
    post_exprs: list[exp.Expression] = []
    unapplied: list[tuple[SQLPredicate, str]] = []

    pre_col_map: dict[str, str | exp.Expression] = dict(pre_aggregation_columns or {})
    has_explicit_outputs = bool(output_names) and not has_star

    for pred in predicates:
        cols = pred.columns
        if len(cols) == 1:
            col_name = next(iter(cols))
            mapped = _dimension_expr(pre_col_map.get(col_name))
            if col_name in output_names and mapped is not None:
                # A truncated time dimension shadowing an output column of the same name
                # filters on its truncation, pushed into WHERE when every column it reads
                # is a plain output column and on the result otherwise.
                refs = list(mapped.find_all(exp.Column))
                pushable = can_push and all(ref.name in plain_cols for ref in refs)
                if pushable:
                    mapped = mapped.transform(
                        lambda n: plain_cols[n.name].copy() if isinstance(n, exp.Column) else n
                    )
                expr = compile_predicate(
                    pred,
                    dialect=norm_dialect,
                    column_types=column_types,
                    column_map={col_name: mapped},
                )
                if expr is not None:
                    (pre_exprs if pushable else post_exprs).append(expr)
                continue

            # 1. Plain column pushable into WHERE (below GROUP BY if grouped).
            if can_push and col_name in plain_cols:
                expr = compile_predicate(
                    pred,
                    dialect=norm_dialect,
                    column_types=column_types,
                    column_map={col_name: plain_cols[col_name]},
                )
                if expr is not None:
                    pre_exprs.append(expr)
                continue

            # 2. Grain-truncated time dimension: filter on the truncation expression
            #    below GROUP BY, so every op selects whole buckets.
            if can_push and col_name in trunc_cols:
                expr = compile_predicate(
                    pred,
                    dialect=norm_dialect,
                    column_types=column_types,
                    column_map={col_name: trunc_cols[col_name]},
                )
                if expr is not None:
                    pre_exprs.append(expr)
                continue

            # 3. Pre-aggregation source column not in output projections (e.g. metric dimension).
            if col_name in pre_col_map and col_name not in output_names:
                if can_push:
                    dimension = _col_expr(col_name, column_map=pre_col_map)
                    refs = list(dimension.find_all(exp.Column))
                    computed = {ref.name for ref in refs} - plain_cols.keys()
                    # Only the query itself can resolve a table-qualified column.
                    pushable = any(ref.table for ref in refs) or not (
                        any(name.lower() in folded_outputs for name in computed)
                        or (computed and has_star and _star_changes(ast, computed))
                    )
                    if pushable:
                        dimension = dimension.transform(
                            lambda n: plain_cols[n.name].copy()
                            if isinstance(n, exp.Column) and not n.table and n.name in plain_cols else n
                        )
                    expr = compile_predicate(
                        pred,
                        dialect=norm_dialect,
                        column_types=column_types,
                        column_map={col_name: dimension},
                    )
                    if expr is not None:
                        (pre_exprs if pushable else post_exprs).append(expr)
                else:
                    unapplied.append(
                        (pred, f"cannot push filter on {col_name!r} past query boundary")
                    )
                continue

            # 4. Simple non-aggregated SELECT (SELECT * or unprojected base column).
            if can_push and not has_agg and col_name.lower() not in folded_outputs:
                pushable = not _star_changes(ast, cols) if has_star else pre_aggregation_columns is None
                if pushable:
                    expr = compile_predicate(
                        pred,
                        dialect=norm_dialect,
                        column_types=column_types,
                    )
                    if expr is not None:
                        pre_exprs.append(expr)
                    continue

            # 5. Non-output column when query has explicit projections and cannot push.
            if has_explicit_outputs and col_name.lower() not in folded_outputs:
                reason = (
                    f"cannot push filter on {col_name!r} past aggregation"
                    if has_agg
                    else f"cannot push filter on {col_name!r} past query boundary"
                )
                unapplied.append((pred, reason))
                continue

        # Default: apply post-aggregation on the query result.
        # A two-coordinate predicate can reference two differently aliased dimensions.
        expr = compile_predicate(
            pred,
            dialect=norm_dialect,
            column_types=column_types,
            column_map=pre_col_map if isinstance(pred, Within) else None,
        )
        if expr is not None:
            post_exprs.append(expr)

    result_ast = ast
    if pre_exprs and isinstance(result_ast, exp.Select):
        result_ast = result_ast.copy()
        for expr in pre_exprs:
            result_ast = result_ast.where(expr)

    if post_exprs:
        subquery, with_clause = wrap_query_as_subquery(result_ast, "_lumen_filtered")
        outer = exp.select("*").from_(subquery)
        if with_clause is not None:
            outer.set(WITH_KEY, with_clause)
        outer = outer.where(exp.and_(*post_exprs) if len(post_exprs) > 1 else post_exprs[0])
        result_ast = outer

    return result_ast.sql(dialect=norm_dialect), unapplied


__all__ = [
    "And",
    "Between",
    "ColumnType",
    "Compare",
    "CompareOp",
    "Contains",
    "Eq",
    "In",
    "IsNull",
    "Not",
    "Or",
    "PredicateError",
    "RangeClosed",
    "SQLPredicate",
    "Within",
    "analyze_select_pushdown",
    "coerce_predicate",
    "compile_predicate",
    "compile_predicates",
    "extract_truncated_column",
    "from_flowdash_predicate",
    "from_lumen_condition",
    "normalize_column_type",
    "normalize_dialect",
    "push_predicates_into_sql",
    "unwrap_scalar",
    "wrap_query_as_subquery",
]
