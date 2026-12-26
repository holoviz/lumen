"""
The Transform components allow transforming tables in arbitrary ways.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import math

from dataclasses import dataclass
from functools import reduce
from operator import and_, or_
from typing import (
    TYPE_CHECKING, Any, ClassVar, Literal,
)

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
import panel as pn
import param  # type: ignore

from packaging.version import Version
from panel.io.cache import _generate_hash

from ..base import MultiTypeComponent
from ..state import state
from ..util import (
    as_narwhals, as_pandas, is_lazyframe, is_narwhals, is_ref, log,
)

pd_version = Version(pd.__version__)

# Aggregation names whose narwhals result is verified equal to pandas on every
# backend. Anything absent takes the pandas path, because a shared name is not
# a shared meaning: pyarrow's median is approximate, and narwhals `first` does
# not skip missing values the way pandas groupby.first does.
_NARWHALS_AGGREGATIONS = frozenset({
    'max', 'mean', 'min', 'std', 'sum', 'var',
})

if TYPE_CHECKING:
    from dask.dataframe import DataFrame as dDataFrame, Series as dSeries
    from panel.viewable import Viewable
    DataFrame = pd.DataFrame | dDataFrame
    Series = pd.Series | dSeries


def _is_nan(value: Any) -> bool:
    return isinstance(value, float) and math.isnan(value)


def _is_missing(value):
    """True for every spelling of a missing value a schema enum can carry.

    The pandas schema path emits NaN for a missing string where the narwhals
    path emits None, and either can arrive back here as a filter value.
    """
    return value is None or (isinstance(value, float) and math.isnan(value))


def _narwhals_dtype(dtype):
    """Return the narwhals dtype to cast to, or refuse the cast.

    narwhals has no public parser for a dtype name and every
    native_to_narwhals_dtype is private to a backend, so the spec is resolved
    through an empty pandas column. That reuses pandas' own parser and
    narwhals' own mapping instead of restating either as a table here, and it
    takes whatever a spec can carry: a string, a builtin, a numpy dtype or an
    extension dtype instance.

    Only a numeric target is allowed through, because a shared dtype name is
    not a shared conversion and the disagreements are silent. pyarrow renders
    1.0 as '1' where pandas renders '1.0', both spell a boolean 'true' where
    pandas spells it 'True', polars reads an integer as a date rather than a
    count of nanoseconds, and a category takes its order of appearance where
    pandas sorts it, which decides how it later sorts and groups. None of
    those raise, so nothing downstream could catch them.
    """
    asked = pd.api.types.pandas_dtype(dtype)
    resolved = nw.from_native(pd.Series([], dtype=dtype), series_only=True).dtype
    if not resolved.is_numeric():
        raise NotImplementedError(f'{dtype!r} does not cast alike on every backend')
    if pd.api.types.pandas_dtype(nw.Schema({'c': resolved}).to_pandas()['c']) != asked:
        # Int64 and int64 are one narwhals dtype, so a nullable spec would come
        # back as the numpy dtype rather than the one that was asked for.
        raise NotImplementedError(f'{dtype!r} has no distinct narwhals dtype')
    return resolved


class Transform(MultiTypeComponent):
    """
    `Transform` components implement transforms of `DataFrame` objects.
    """

    controls = param.List(default=[], doc="""
        Parameters that should be exposed as widgets in the UI.""")

    transform_type: ClassVar[str | None] = None

    _field_params: ClassVar[list[str]] = []

    # Whether apply() can work on a lazy frame. False means _narwhals_frame
    # collects one first, because slicing, sampling and len() need real rows.
    _lazy: ClassVar[bool] = True

    # Whether apply() handles narwhals frames. False means _coerce materializes
    # the data to pandas first, which keeps third-party subclasses working.
    _narwhals: ClassVar[bool] = False

    _valid_keys: ClassVar[list[str] | Literal['params'] | None] = 'params'

    __abstract = True

    @classmethod
    def from_spec(cls, spec: dict[str, Any] | str) -> Transform:
        """
        Resolves a Transform specification.

        Parameters
        ----------
        spec: dict
            Specification declared as a dictionary of parameter values.

        Returns
        -------
        The resolved Transform object.
        """
        if isinstance(spec, str):
            raise ValueError(
                "Transform cannot be materialized by reference. Please pass "
                "full specification for the transform."
            )
        spec = dict(spec)
        transform_type = Transform._get_type(spec.pop('type', None))
        new_spec, refs = {}, {}
        for k, v in spec.items():
            if is_ref(v):
                refs[k] = v
                v = state.resolve_reference(v)
            elif isinstance(v, dict):
                resolved = {}
                for sk, sv in v.items():
                    if is_ref(sv):
                        refs[f'{k}.{sk}'] = sv
                        sv = state.resolve_reference(sv)
                    resolved[sk] = sv
                v = resolved
            if (k in transform_type.param and
                isinstance(transform_type.param[k], param.ListSelector) and
                not isinstance(v, list)):
                v = [v]
            new_spec[k] = v

        # Resolve any specs for the controls
        controls, control_kwargs = [], {}
        for control in new_spec.get('controls', []):
            if isinstance(control, dict):
                ckws = {}
                if 'options' in control:
                    options = control['options']
                    if isinstance(options, str):
                        options = state.resolve_reference(options)
                    ckws['objects'] = options
                if 'start' in control or 'end' in control:
                    ckws['bounds'] = (control.get('start'), control.get('end'))
                control = control['name']
                control_kwargs[control] = ckws
            controls.append(control)
        new_spec['controls'] = controls

        # Instantiate the transform
        transform = transform_type(refs=refs, **new_spec)

        # Modify the parameters for the controls
        for p, vs in control_kwargs.items():
            p = transform.param[p]
            for attr, val in vs.items():
                if hasattr(p, attr):
                    setattr(p, attr, val)
                else:
                    attr = 'options' if attr == 'objects' else attr
                    cls.param.warning(
                        f"{transform_type.__name__} is of type {type(p).__name__} "
                        f"and has not attribute {attr!r}. Ensure the controls "
                        "parameter supports the provided options, e.g. if "
                        "you are declaring 'options' ensure that the parameter "
                        "is a param.Selector type."
                    )
        return transform

    @classmethod
    def _coerce(cls, table: Any) -> Any:
        """Materialize to pandas for transforms with no narwhals implementation.

        Most transforms encode a pandas concept narwhals has no counterpart for,
        such as the index or the query expression language. Rather than fail deep
        inside another dataframe library, they convert and say what it cost.
        """
        if cls._narwhals:
            return table
        return cls._coerce_to_pandas(table)

    @classmethod
    def _coerce_to_pandas(cls, table: Any) -> Any:
        """Convert a non-pandas frame to pandas, saying what it cost."""
        if isinstance(table, pd.DataFrame):
            return table
        narwhals_table = as_narwhals(table)
        if not is_narwhals(narwhals_table):
            return table
        cls.param.warning(
            f'{cls.__name__} has no narwhals implementation, so the data was '
            'converted to pandas, loading the whole frame into memory.'
        )
        return as_pandas(narwhals_table)

    def _narwhals_frame(self, table: Any, lazy: bool = False):
        """Return table as a narwhals frame, or None to take the pandas path."""
        if isinstance(table, pd.DataFrame):
            return None
        narwhals_table = as_narwhals(table)
        if not is_narwhals(narwhals_table):
            return None
        if not (self._lazy or lazy) and is_lazyframe(narwhals_table):
            return narwhals_table.collect()
        return narwhals_table

    def _to_native(self, frame, source):
        """Return frame as the same kind of object the caller handed in."""
        if is_lazyframe(as_narwhals(source)) and not is_lazyframe(frame):
            return frame.lazy().to_native()
        return frame.to_native()

    def _try_narwhals(self, table, build, lazy=False):
        """Run build() on a narwhals frame, or hand back a pandas table.

        Returns (result, table). A result of None means take the pandas path
        using the returned table, which has been converted if it was not
        pandas already.

        Every narwhals gap routes through here: an option narwhals has no
        counterpart for, an expression method it does not implement, a dtype a
        backend rejects. Catching them in one place is what stops each ported
        transform needing its own hand-written predicate for what narwhals can
        and cannot do, which is where the divergences kept coming from.
        """
        frame = self._narwhals_frame(table, lazy=lazy)
        if frame is None:
            return None, table
        try:
            return self._to_native(build(frame), table), table
        except (MemoryError, RecursionError):
            # Recovering by materializing the same data as pandas would only
            # exhaust the same resource again, with the first failure hidden.
            raise
        except Exception as e:
            log.debug(
                '%s could not be expressed in narwhals, using pandas: %r',
                type(self).__name__, e, exc_info=True
            )
            type(self).param.warning(
                f'{type(self).__name__} could not run this configuration on '
                f'{type(table).__name__}, so the data was converted to pandas.'
            )
            return None, as_pandas(table)

    @classmethod
    def apply_to(cls, table: DataFrame, **kwargs) -> DataFrame:
        """
        Calls the apply method based on keyword arguments passed to define transform.

        Parameters
        ----------
        table: `pandas.DataFrame`

        Returns
        -------
        A DataFrame with the results of the transformation.
        """
        return cls(**kwargs).apply(cls._coerce(table))

    def __hash__(self) -> int:
        """
        Implements hashing to allow a Source to compute a hash key.
        """
        sha = hashlib.sha256()
        hash_vals: tuple[Any, ...] = (type(self).__name__.encode('utf-8'),)
        hash_vals += tuple(sorted([
            (k, v) for k, v in self.param.values().items()
            if k not in Transform.param
        ]))
        sha.update(_generate_hash(hash_vals))
        return int(sha.hexdigest(), base=16)

    def apply(self, table: DataFrame) -> DataFrame:
        """
        Given a table transform it in some way and return it.

        Parameters
        ----------
        table : DataFrame
            The queried table as a DataFrame.

        Returns
        -------
        DataFrame
            A DataFrame containing the transformed data.
        """
        return table

    def requires_columns(self) -> set[str] | None:
        """
        Return the columns this transform reads, or None if it may read any.

        A Pipeline uses this to narrow the query it sends to a SQL source to
        the columns something actually needs. None is the safe answer and the
        default: it means the query cannot be narrowed, because a projection
        might drop a column this transform reads. Only override it where
        every column the transform touches is named by its parameters, and
        return None for the parameter values that mean "all the rest".
        """
        return None

    @property
    def control_panel(self) -> Viewable:
        return pn.ui.Param(
            self.param, parameters=self.controls, sizing_mode='stretch_width',
            margin=(-10, 0, 5, 0)
        )

    def _drop_none_values(self, **kwargs: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in kwargs.items() if v is not None}


_CLOSED = ("both", "left", "right", "neither")

_RANGE_KEYS = {"start", "end", "closed", "type"}


def _is_nat(value: Any) -> bool:
    return value is pd.NaT or (isinstance(value, np.datetime64) and np.isnat(value))


def _as_bound(value: Any) -> Any:
    if isinstance(value, np.datetime64):
        return None if np.isnat(value) else pd.Timestamp(value).to_pydatetime(warn=False)
    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime(warn=False)
    if isinstance(value, np.generic):
        return value.item()
    return value


def _is_day(value: Any) -> bool:
    return isinstance(value, dt.date) and not isinstance(value, dt.datetime)


@dataclass(frozen=True)
class Range:
    """
    A range filter value that says which of its bounds are included.

    A plain ``(start, end)`` tuple keeps values from ``start`` to ``end``,
    both included. A ``Range`` says it with ``closed``, as ``pd.Interval``
    does: ``"both"``, ``"left"`` (``start <= value < end``), ``"right"`` or
    ``"neither"``, so consecutive ranges such as the months of a year can
    share a bound without overlapping. Either bound may be None to leave that
    side open; a NaT bound matches nothing.

    On a datetime column a date bound stands for the whole day: an included
    start keeps it from midnight, an excluded one from the next midnight, an
    included end keeps the whole day and an excluded one stops at its
    midnight. Datetime bounds are compared as they are; naive bounds against
    a timezone-aware column are read in the column's timezone.

    ``Filter``, ``SQLFilter`` and ``SQLPreFilter`` accept it wherever they
    accept a range tuple, also in a list of ranges, which keeps rows in any
    of them. In a spec it is written as ``{start, end, closed}``, see
    ``to_spec``.
    """

    start: Any = None
    end: Any = None
    closed: Literal["both", "left", "right", "neither"] = "both"

    def __post_init__(self):
        if self.closed not in _CLOSED:
            raise ValueError(f"Range.closed must be one of {', '.join(map(repr, _CLOSED))}, not {self.closed!r}.")

    @property
    def matches_nothing(self) -> bool:
        """Whether a bound is NaT, which no value compares with."""
        return _is_nat(self.start) or _is_nat(self.end)

    def bounds(self, temporal: bool = False) -> tuple[Any, bool, Any, bool]:
        """
        Return ``(start, start_included, end, end_included)``, with date
        bounds turned into midnights when ``temporal`` says the values
        compared are datetimes.
        """
        start, end = _as_bound(self.start), _as_bound(self.end)
        start_in = self.closed in ("both", "left")
        end_in = self.closed in ("both", "right")
        if temporal and _is_day(start):
            day = start if start_in else start + dt.timedelta(days=1)
            start, start_in = dt.datetime(day.year, day.month, day.day), True
        if temporal and _is_day(end):
            day = end + dt.timedelta(days=1) if end_in else end
            end, end_in = dt.datetime(day.year, day.month, day.day), False
        return start, start_in, end, end_in

    def to_spec(self) -> dict[str, Any]:
        """
        Return the range as a dict that YAML and JSON can hold: ``start``,
        ``end`` and ``closed``, with datetimes and dates written in ISO
        format and their kind in ``type``, per bound when they differ, e.g.
        ``{"start": "date", "end": "datetime"}``.
        """
        bounds = {"start": _as_bound(self.start), "end": _as_bound(self.end)}
        spec: dict[str, Any] = dict(bounds, closed=self.closed)
        kinds = {
            key: "datetime" if isinstance(value, dt.datetime) else "date"
            for key, value in bounds.items() if isinstance(value, dt.date)
        }
        for key in kinds:
            spec[key] = bounds[key].isoformat()
        if len(set(kinds.values())) == 1:
            spec["type"] = next(iter(kinds.values()))
        elif kinds:
            spec["type"] = kinds
        return spec

    @classmethod
    def from_spec(cls, spec: dict[str, Any]) -> Range:
        """Return the range ``to_spec`` wrote."""
        kinds = spec.get("type")
        def parse(key):
            value = spec.get(key)
            kind = kinds.get(key) if isinstance(kinds, dict) else kinds
            if not isinstance(value, str) or kind is None:
                return value
            if kind == "date":
                return dt.date.fromisoformat(value)
            return dt.datetime.fromisoformat(value)
        return cls(parse("start"), parse("end"), spec.get("closed", "both"))

    @staticmethod
    def is_spec(value: Any) -> bool:
        """Whether ``value`` is a dict ``to_spec`` could have written."""
        return isinstance(value, dict) and "closed" in value and set(value) <= _RANGE_KEYS


def _localize(value: Any, time_zone: Any) -> Any:
    """A naive datetime bound read in ``time_zone``, the timezone of the column it is compared with."""
    if isinstance(value, dt.datetime) and value.tzinfo is None:
        return pd.Timestamp(value).tz_localize(time_zone).to_pydatetime()
    return value


def _range_mask(column: Any, start: Any, start_in: bool, end: Any, end_in: bool) -> Any:
    """``column`` within the bounds; works on pandas Series and narwhals expressions alike."""
    if start is None and end is None:
        return None
    lower = None if start is None else (column >= start if start_in else column > start)
    upper = None if end is None else (column <= end if end_in else column < end)
    if lower is None:
        return upper
    return lower if upper is None else lower & upper


def _is_range(value: Any) -> bool:
    return isinstance(value, Range) or (isinstance(value, tuple) and len(value) == 2)


def _parse_condition_value(value: Any) -> Any:
    if Range.is_spec(value):
        return Range.from_spec(value)
    if isinstance(value, list) and any(Range.is_spec(v) for v in value):
        return [Range.from_spec(v) if Range.is_spec(v) else v for v in value]
    return value


def _spec_condition_value(value: Any) -> Any:
    if isinstance(value, Range):
        return value.to_spec()
    if isinstance(value, list) and any(isinstance(v, Range) for v in value):
        # A tuple in a list would come back as a list, so every range is written as a Range.
        return [
            v.to_spec() if isinstance(v, Range)
            else Range(*v).to_spec() if isinstance(v, tuple) and len(v) == 2 else v
            for v in value
        ]
    return value


def parse_conditions(conditions: list) -> list:
    """``conditions`` with the ranges a spec writes as dicts turned back into ``Range``."""
    parsed = []
    for condition in conditions:
        if isinstance(condition, (list, tuple)) and len(condition) == 2:
            value = _parse_condition_value(condition[1])
            if value is not condition[1]:
                condition = (condition[0], value)
        parsed.append(condition)
    return parsed


def spec_conditions(conditions: list) -> list:
    """``conditions`` as a spec holds them, with each ``Range`` written as its dict."""
    written = []
    for condition in conditions:
        if isinstance(condition, (list, tuple)) and len(condition) == 2:
            value = _spec_condition_value(condition[1])
            if value is not condition[1]:
                condition = [condition[0], value]
        written.append(condition)
    return written


class Filter(Transform):
    """
    `Filter` transform implement the filtering behavior of `Filter` components.

    The filter `conditions` must be declared as a list of tuple containing
    the name of the column to be filtered and one of the following:

      * scalar: A scalar value will be matched using equality operators
      * tuple:  A tuple value specifies a numeric or date range.
      * Range:  A range that says which of its bounds are included, see ``Range``.
      * list:   A list value specifies a set of categories to match against.
      * list(tuple): A list of tuples or ``Range`` values specifies a list of ranges.
    """

    conditions = param.List(doc="""
      List of filter conditions expressed as tuples of the column
      name and the filter value.""")

    _narwhals: ClassVar[bool] = True

    def __init__(self, **params):
        if "conditions" in params:
            params["conditions"] = parse_conditions(params["conditions"])
        super().__init__(**params)

    def to_spec(self, context: dict[str, Any] | None = None) -> dict[str, Any]:
        spec = super().to_spec(context=context)
        if "conditions" in spec:
            spec["conditions"] = spec_conditions(spec["conditions"])
        return spec

    @staticmethod
    def _range_value_expr(name: str, value: Range, dtype: Any):
        """The narwhals expression of a ``Range`` against the column ``name`` of type ``dtype``."""
        column = nw.col(name)
        if value.matches_nothing:
            return column.is_null() & ~column.is_null()
        temporal = isinstance(dtype, (nw.Datetime, nw.Date))
        start, start_in, end, end_in = value.bounds(temporal)
        time_zone = getattr(dtype, "time_zone", None)
        if time_zone:
            start, end = (_localize(b, time_zone) for b in (start, end))
        return _range_mask(column, start, start_in, end, end_in)

    @staticmethod
    def _range_value_mask(column: Series, value: Range) -> Series | None:
        if value.matches_nothing:
            return pd.Series(False, index=column.index)
        start, start_in, end, end_in = value.bounds(column.dtype.kind == "M")
        time_zone = getattr(column.dtype, "tz", None)
        if time_zone is not None:
            start, end = (_localize(b, time_zone) for b in (start, end))
        return _range_mask(column, start, start_in, end, end_in)

    @staticmethod
    def _widen_dates(start: Any, end: Any) -> tuple[Any, Any]:
        """Grow a date range to cover the whole of its first and last day."""
        if isinstance(start, dt.date) and not isinstance(start, dt.datetime):
            start = dt.datetime(*start.timetuple()[:3], 0, 0, 0)
        if isinstance(end, dt.date) and not isinstance(end, dt.datetime):
            end = dt.datetime(*end.timetuple()[:3], 23, 59, 59)
        return start, end

    @classmethod
    def _range_expr(cls, temporal: bool, name: str, start: Any, end: Any):
        """Narwhals counterpart of _range_filter, expressed against a column name."""
        if temporal:
            start, end = cls._widen_dates(start, end)
        if start is None and end is None:
            return None
        column = nw.col(name)
        if start is None:
            return column <= end
        if end is None:
            return column >= start
        return (column >= start) & (column <= end)

    def _apply_narwhals(self, df):
        schema = df.collect_schema()
        exprs = []
        for k, val in self.conditions:
            if k not in schema.names():
                continue
            temporal = isinstance(schema[k], (nw.Datetime, nw.Date))
            if _is_nan(val):
                # A NaN stands for a missing value, as in a list
                expr = nw.col(k).is_null()
                if schema[k].is_float():
                    expr = expr | nw.col(k).is_nan()
            elif np.isscalar(val) or isinstance(val, dt.date):
                if temporal:
                    val, _ = self._widen_dates(val, None)
                expr = nw.col(k) == val
            elif isinstance(val, list) and all(_is_range(v) for v in val):
                ranges = [
                    self._range_value_expr(k, v, schema[k]) if isinstance(v, Range)
                    else self._range_expr(temporal, k, *v) for v in val
                ]
                ranges = [r for r in ranges if r is not None]
                if not ranges:
                    continue
                expr = reduce(or_, ranges)
            elif isinstance(val, list) and any(isinstance(v, Range) for v in val):
                self.param.warning(
                    f'Condition {val!r} on {k!r} column mixes ranges with other values. '
                    'Filter query will not be applied.'
                )
                continue
            elif isinstance(val, list):
                if not val:
                    continue
                # A None in the list matches nulls for pandas isin on an object
                # column, but polars drops those rows, so ask for nulls
                # separately. The schema emits such lists for nullable columns.
                # Numeric columns are excluded because pandas isin([None]) does
                # not match NaN there, and matching it would be a difference.
                # A missing marker matches nulls for pandas isin on an object
                # column, but polars drops those rows, so ask for nulls
                # separately. Numeric columns are excluded because pandas
                # isin([None]) does not match NaN there.
                members = [v for v in val if not _is_missing(v)]
                expr = nw.col(k).is_in(members) if members else nw.col(k).is_null() & ~nw.col(k).is_null()
                if len(members) != len(val) and not schema[k].is_numeric():
                    expr = expr | nw.col(k).is_null()
            elif isinstance(val, tuple):
                expr = self._range_expr(temporal, k, *val)
            elif isinstance(val, Range):
                expr = self._range_value_expr(k, val, schema[k])
            else:
                self.param.warning(
                    f'Condition {val!r} on {k!r} column not understood. '
                    'Filter query will not be applied.'
                )
                continue
            if expr is not None:
                exprs.append(expr)
        if exprs:
            df = df.filter(reduce(and_, exprs))
        return df

    @classmethod
    def _range_filter(cls, column: Series, start: Any, end: Any) -> Series | None:
        if column.dtype.kind == 'M':
            start, end = cls._widen_dates(start, end)
        if start is None and end is None:
            return None
        elif start is None:
            mask = column<=end
        elif end is None:
            mask = column>=start
        else:
            mask = (column>=start) & (column<=end)
        return mask

    def apply(self, df: DataFrame) -> DataFrame:
        result, df = self._try_narwhals(df, self._apply_narwhals)
        if result is not None:
            return result
        filters = []
        for k, val in self.conditions:
            if k not in df.columns:
                continue
            column = df[k]
            if _is_nan(val):
                # A NaN stands for a missing value, as in a list
                mask = column.isna()
            elif np.isscalar(val) or isinstance(val, dt.date):
                if (column.dtype.kind == 'M' and isinstance(val, dt.date)
                    and not isinstance(val, dt.datetime)):
                    val, _ = self._widen_dates(val, None)
                mask = column == val
            elif isinstance(val, list) and all(_is_range(v) for v in val):
                masks = [
                    self._range_value_mask(column, v) if isinstance(v, Range)
                    else self._range_filter(column, *v) for v in val
                ]
                masks = [m for m in masks if m is not None]
                if not masks:
                    continue
                mask = reduce(or_, masks)
            elif isinstance(val, list) and any(isinstance(v, Range) for v in val):
                self.param.warning(
                    f'Condition {val!r} on {k!r} column mixes ranges with other values. '
                    'Filter query will not be applied.'
                )
                continue
            elif isinstance(val, list):
                if not val:
                    continue
                members = [v for v in val if not _is_missing(v)]
                if len(members) != len(val) and not pd.api.types.is_numeric_dtype(column):
                    # isin matches a None against a None but not against a NaN, and the
                    # other way round, so ask for missing values separately, as the
                    # narwhals path does. On a numeric column isin already matches NaN.
                    mask = column.isin(members) | column.isna()
                else:
                    mask = column.isin(val)
            elif isinstance(val, tuple):
                mask = self._range_filter(column, *val)
            elif isinstance(val, Range):
                mask = self._range_value_mask(column, val)
            else:
                self.param.warning(
                    f'Condition {val!r} on {k!r} column not understood. '
                    'Filter query will not be applied.'
                )
                continue
            if mask is not None:
                filters.append(mask)
        if filters:
            mask = filters[0]
            for f in filters[1:]:
                mask &= f
            df = df[mask]
        return df


class Columns(Transform):
    """
    `Columns` selects a subset of columns.

    `df[<columns>]`
    """

    columns = param.ListSelector(doc="""
        The subset of columns to select.""")

    transform_type: ClassVar[str] = 'columns'

    _field_params: ClassVar[list[str]] = ['columns']

    _narwhals: ClassVar[bool] = True

    def requires_columns(self) -> set[str] | None:
        return set(self.columns or [])

    def apply(self, table: DataFrame) -> DataFrame:
        result, table = self._try_narwhals(table, lambda f: f.select(self.columns))
        if result is not None:
            return result
        return table[self.columns]


class Iloc(Transform):
    """
    `Iloc` allows selecting the data with integer indexing, see `pandas.DataFrame.iloc`.

    `df.iloc[<start>:<end>]`
    """

    start = param.Integer(default=None)

    end = param.Integer(default=None)

    transform_type: ClassVar[str] = 'iloc'

    _lazy: ClassVar[bool] = False

    _narwhals: ClassVar[bool] = True

    def apply(self, table: DataFrame) -> DataFrame:
        if is_lazyframe(as_narwhals(table)) and not self.start and self.end and self.end > 0:
            # A leading slice is head(), which a lazy backend pushes down
            # rather than materializing the whole frame to throw most away.
            result, table = self._try_narwhals(
                table, lambda f: f.head(self.end), lazy=True
            )
            if result is not None:
                return result
        result, table = self._try_narwhals(table, lambda f: f[self.start:self.end])
        if result is not None:
            return result
        return table.iloc[self.start:self.end]


__all__ = [name for name, obj in locals().items() if isinstance(obj, type) and issubclass(obj, Transform)] + ["Range"]
