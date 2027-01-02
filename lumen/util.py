from __future__ import annotations

import asyncio
import contextvars
import datetime as dt
import importlib
import io
import json
import os
import re
import sys
import threading
import unicodedata

from concurrent.futures import (
    Future, ThreadPoolExecutor, TimeoutError as FutureTimeout,
)
from functools import partial, wraps
from logging import getLogger
from pathlib import Path
from subprocess import check_output
from urllib.parse import urlparse

import bokeh
import narwhals as narwhals_any
import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
import panel as pn
import param
import pyarrow as pa
import yaml

from jinja2 import DebugUndefined, Environment, Undefined
from packaging.version import Version
from pandas.core.dtypes.dtypes import CategoricalDtype
from panel.io.state import state
from panel.viewable import (
    Child, ChildDict, Children, Viewable,
)

# Panel and Param internals used by the spec file-path checks (as of Panel
# 1.11). They are imported here so that a rename fails at import time instead
# of silently disabling a check.
# isort: off
from panel.chat.feed import ChatFeed
from panel.chat.message import ChatMessage
from panel.pane.base import ReplacementPane
from panel.pane.image import FileBase
from panel.pane.media import _MediaBase
from panel.param import ReactiveExpr
from panel.widgets.file_selector import BaseFileSelector
from param.parameterized import transform_reference
# isort: on

log = getLogger(__name__)

bokeh3 = Version(bokeh.__version__) > Version("3.0")
param2 = Version(param.__version__) > Version("2.0rc1")

disallow_refs = {'allow_refs': False} if param2 else {}

VARIABLE_RE = re.compile(r'\$variables\.([a-zA-Z_]\w*)')
REF_RE = re.compile(r'\$[a-zA-Z_]\w*')


def __getattr__(name: str):
    # Nothing in Lumen imports these from here any more; they stay importable for
    # code outside it without importing HoloViews and hvPlot with this module.
    if name == 'Dimensioned':
        from holoviews.core.dimension import Dimensioned
        globals()['Dimensioned'] = Dimensioned
        return Dimensioned
    if name == 'hvplot_extension':
        from hvplot.utilities import hvplot_extension  # type: ignore
        globals()['hvplot_extension'] = hvplot_extension
        return hvplot_extension
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class NumpyDumper(yaml.SafeDumper):
    """A YAML Dumper that converts NumPy scalars to native Python types."""

    def represent_data(self, data):
        # Check for common NumPy scalar types and convert them to Python equivalents
        if isinstance(data, (np.integer,)):
            data = int(data)
        elif isinstance(data, (np.floating,)):
            data = float(data)
        elif isinstance(data, (np.bool_,)):
            data = bool(data)
        elif isinstance(data, (np.complexfloating,)):
            data = complex(data)
        elif isinstance(data, (np.bytes_,)):
            data = bytes(data)
        elif isinstance(data, (np.str_,)):
            data = str(data)
        elif isinstance(data, np.datetime64):
            data = str(data)
        return super().represent_data(data)


def in_kernel() -> bool:
    """Whether code runs in a Jupyter kernel, where Panel output gets comms."""
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    try:
        return get_ipython().kernel is not None
    except AttributeError:  # no IPython at all, or a terminal IPython
        return False


def is_narwhals(obj):
    """Return True if obj is a narwhals DataFrame or LazyFrame.

    Tested against the bare namespace on purpose: narwhals.stable.v1 and v2
    both subclass it, so this recognises a frame whichever namespace the
    caller wrapped it with.
    """
    return isinstance(obj, (narwhals_any.DataFrame, narwhals_any.LazyFrame))


def is_lazyframe(obj):
    """Return True if obj is a narwhals LazyFrame, from any narwhals namespace.

    Callers need this before len(), slicing or item access, none of which a
    LazyFrame supports.
    """
    return isinstance(obj, narwhals_any.LazyFrame)


def as_narwhals(df):
    """Return df wrapped as a narwhals frame, or df unchanged if it cannot be.

    Wrapping a pandas DataFrame is lossless and free: to_native() returns the
    caller's original object. Dask frames are deliberately left alone because
    narwhals maps them to a LazyFrame, which would bypass the hasattr(df,
    'compute') branches the dask paths rely on.
    """
    if df is None or is_narwhals(df):
        return df
    dd = try_import('dask.dataframe', load=False)
    if dd is not None and isinstance(df, dd.DataFrame):
        return df
    return nw.from_native(df, pass_through=True)


def collect_lazy(df):
    """Return df with any lazy frame collected, in its own backend.

    A Source must not hand a lazy frame further in: everything downstream
    calls len(), .iloc or .index on it, none of which a LazyFrame answers to,
    and the failure would surface far from its cause.
    """
    narwhals_df = as_narwhals(df)
    if is_lazyframe(narwhals_df):
        return narwhals_df.collect().to_native()
    return df


DATAFRAME_BACKENDS = ['pandas', 'polars', 'pyarrow']

# The pandas dtype that holds each arrow integer and boolean type without
# widening it, because numpy has no missing value for either. Arrow has no
# other integer type, so every column _to_pandas reroutes has an entry here.
_NULLABLE_DTYPES = {
    pa.int8(): pd.Int8Dtype(), pa.int16(): pd.Int16Dtype(),
    pa.int32(): pd.Int32Dtype(), pa.int64(): pd.Int64Dtype(),
    pa.uint8(): pd.UInt8Dtype(), pa.uint16(): pd.UInt16Dtype(),
    pa.uint32(): pd.UInt32Dtype(), pa.uint64(): pd.UInt64Dtype(),
    pa.bool_(): pd.BooleanDtype(),
}


def _cast_unsigned_dictionaries(narwhals_df):
    """Return the frame with any unsigned dictionary index cast to int32.

    pyarrow before 23 refuses to convert an unsigned dictionary index to
    pandas, and polars writes uint32 indices for a Categorical, so a
    pyarrow-backed frame carrying one cannot reach pandas at all. int32 is
    the index pyarrow 23 produces for the same column, so the cast leaves the
    resulting categorical identical and is dead weight once the floor moves.
    """
    table = narwhals_df.to_native()
    if not isinstance(table, pa.Table):
        return narwhals_df

    def signed(field):
        if not (pa.types.is_dictionary(field.type) and
                pa.types.is_unsigned_integer(field.type.index_type)):
            return field
        return field.with_type(
            pa.dictionary(pa.int32(), field.type.value_type, field.type.ordered)
        )

    fields = [signed(field) for field in table.schema]
    if fields == list(table.schema):
        return narwhals_df
    return nw.from_native(table.cast(pa.schema(fields)))


def _to_pandas(narwhals_df):
    """Convert to pandas without widening an integer or boolean column.

    Every backend but pandas holds nulls in the column's own type, and
    ``to_pandas`` lands those on numpy, which has no missing value for an
    integer or a boolean. An id comes back as 3.0 and, past 2**53, as a
    different number entirely. The columns that would widen come across
    through arrow as the pandas nullable dtype instead.

    Only those columns are rerouted. Sending the whole frame through arrow
    would be shorter and would break more: pyarrow cannot convert the
    dictionary indices behind a polars categorical, which polars itself
    converts fine.
    """
    narwhals_df = _cast_unsigned_dictionaries(narwhals_df)
    df = narwhals_df.to_pandas()
    for name, dtype in narwhals_df.collect_schema().items():
        widened = df[name].dtype.kind in 'fO'
        if widened and (dtype.is_integer() or isinstance(dtype, nw.Boolean)):
            df[name] = narwhals_df[name].to_arrow().to_pandas(
                types_mapper=_NULLABLE_DTYPES.get
            )
    return df


def widen_nullable(df):
    """Return df with the nullable dtypes _to_pandas keeps widened to numpy.

    datashader reads the dtype of every plotted column and raises on a pandas
    extension dtype, so a rasterized plot cannot take the nullable columns.
    numpy widens them exactly the way ``to_pandas`` used to: an integer holding
    a null becomes float64, a boolean becomes object, and a column with no
    nulls keeps its type.
    """
    widened = [c for c in df.columns if df[c].dtype in _NULLABLE_DTYPES.values()]
    if not widened:
        return df
    # Copied rather than assigned in place because the caller hands out a
    # cached frame, and item assignment takes a column named anything, which
    # DataFrame.assign does not.
    df = df.copy()
    for name in widened:
        df[name] = np.asarray(df[name])
    return df


def to_backend(df, backend):
    """Return df as a frame of the named dataframe library.

    A backend of None leaves the frame as whatever produced it. Converting
    costs a full copy, so this is only worth asking for at a boundary where
    the consumer needs a specific library.
    """
    if backend is None or df is None:
        return df
    narwhals_df = as_narwhals(df)
    if not is_narwhals(narwhals_df):
        return df
    if is_lazyframe(narwhals_df):
        narwhals_df = narwhals_df.collect()
    if narwhals_df.implementation.name.lower() == backend:
        return df
    if backend == 'pandas':
        return _to_pandas(narwhals_df)
    if backend == 'polars':
        return narwhals_df.to_polars()
    return narwhals_df.to_arrow()


def as_pandas(df):
    """Return df as a pandas DataFrame, collecting it first if it is lazy.

    The boundary for consumers that need real pandas: hvplot's accessor,
    Panel's Tabulator, Perspective and Vega panes, and the LLM schema summary.
    A pandas frame is returned untouched, which also keeps a GeoDataFrame from
    being flattened into a plain DataFrame on the way through.
    """
    if isinstance(df, pd.DataFrame):
        return df
    narwhals_df = as_narwhals(df)
    if not is_narwhals(narwhals_df):
        return df
    if is_lazyframe(narwhals_df):
        narwhals_df = narwhals_df.collect()
    return _to_pandas(narwhals_df)


def _narwhals_dataframe_schema(df, columns=None):
    """Return a JSON schema for a narwhals-wrapped frame.

    Mirrors get_dataframe_schema for the dataframe libraries pandas cannot
    describe. It is a separate function rather than the shared implementation
    because the pandas path covers two things narwhals has no representation
    for: geopandas geometry columns, and pandas categorical categories that
    no row uses.
    """
    schema = {'type': 'array', 'items': {'type': 'object', 'properties': {}}}
    if is_lazyframe(df):
        df = df.collect()
    df_schema = df.collect_schema()
    empty = len(df) == 0
    properties = schema['items']['properties']
    names = df_schema.names() if columns is None else columns

    # One query for every bound rather than two per column: a frame with a
    # hundred numeric columns is otherwise two hundred separate query plans.
    bounds = {}
    if not empty:
        bounded = [
            n for n in names
            if df_schema[n].is_numeric() or isinstance(df_schema[n], (nw.Datetime, nw.Date))
        ]
        if bounded:
            # Aliased positionally because a column may legally be named
            # anything, including whatever we would otherwise build a key from.
            wanted = [(name, agg) for name in bounded for agg in ('min', 'max')]
            row = df.select(*[
                getattr(nw.col(name), agg)().alias(str(i))
                for i, (name, agg) in enumerate(wanted)
            ]).to_dict(as_series=False)
            bounds = {
                pair: nw.to_py_scalar(row[str(i)][0])
                for i, pair in enumerate(wanted)
            }

    for name in names:
        dtype = df_schema[name]
        temporal = isinstance(dtype, (nw.Datetime, nw.Date))
        if temporal:
            if empty:
                vmin = vmax = pd.NaT
            else:
                vmin = bounds[name, 'min']
                vmax = bounds[name, 'max']
            # An all-null column has no min, and pandas renders its NaT as the
            # string 'NaT', so match that rather than emitting null.
            properties[name] = {
                'type': 'string',
                'inclusiveMinimum': 'NaT' if vmin is None else vmin.isoformat(),
                'inclusiveMaximum': 'NaT' if vmax is None else vmax.isoformat(),
                'format': 'datetime',
            }
        elif dtype.is_numeric():
            # pandas leaves the type unset for an empty frame, and auto_filters
            # keys off that, so an empty frame has to look the same here.
            kind, vmin, vmax = None, float('NaN'), float('NaN')
            if not empty:
                cast = int if dtype.is_integer() else float
                kind = 'integer' if dtype.is_integer() else 'number'
                try:
                    vmin = cast(bounds[name, 'min'])
                    vmax = cast(bounds[name, 'max'])
                except Exception:
                    vmin = vmax = float('NaN')
            properties[name] = {
                'type': kind, 'inclusiveMinimum': vmin, 'inclusiveMaximum': vmax
            }
        elif isinstance(dtype, nw.Boolean):
            properties[name] = {'type': 'boolean'}
        elif isinstance(dtype, nw.Enum):
            properties[name] = {'type': 'string', 'enum': list(dtype.categories)}
        elif isinstance(dtype, (nw.String, nw.Categorical, nw.Object)):
            cats = [] if empty else df[name].unique(maintain_order=True).to_list()
            properties[name] = {'type': 'string', 'enum': cats}
        # Anything else (duration, binary, list, struct, unknown) is left out
        # of the schema: a widget built on a dtype no filter understands is
        # worse than none. The pandas path also omits these, except for time
        # columns, which it happens to reach through its object-dtype branch.
    return schema


def get_dataframe_schema(df, columns=None):
    """
    Returns a JSON schema optionally filtered by a subset of the columns.

    Parameters
    ----------
    df : pandas.DataFrame, dask.DataFrame or any frame narwhals supports
        The DataFrame to describe with the schema
    columns: list(str) or None
        List of columns to include in schema

    Returns
    -------
    dict
        The JSON schema describing the DataFrame
    """
    if df is not None and not isinstance(df, pd.DataFrame):
        # pandas frames keep the path below: it describes geometry columns and
        # unused categorical categories, neither of which survives narwhals.
        narwhals_df = as_narwhals(df)
        if is_narwhals(narwhals_df):
            return _narwhals_dataframe_schema(narwhals_df, columns)

    if 'dask.dataframe' in sys.modules:
        import dask.dataframe as dd
        is_dask = isinstance(df, dd.DataFrame)
    else:
        is_dask = False

    schema = {'type': 'array', 'items': {'type': 'object', 'properties': {}}}
    if df is None:
        return schema

    if columns is None:
        columns = list(df.columns)

    geom_cols = set(geometry_columns(df))

    properties = schema['items']['properties']
    for name in columns:
        dtype = df.dtypes[name]
        column = df[name]
        if name in geom_cols:
            geom_type = 'unknown'
            crs = None
            if not (df.empty or is_dask):
                non_null = column.dropna()
                if len(non_null):
                    geom_type = non_null.iloc[0].geom_type
                # crs lets a consumer decide whether a basemap adds context: a
                # geographic (lat/lon) crs suits a map, a projected/absent one a plain plot
                crs = column.array.crs
            properties[name] = {
                'type': 'string', 'format': 'geometry', 'geometry_type': geom_type,
                'crs': str(crs) if crs is not None else None,
                'geographic': bool(crs is not None and crs.is_geographic),
            }
        elif dtype.kind in 'uifM':
            kind = None
            if df.empty:
                if dtype.kind == 'M':
                    vmin, vmax = pd.NaT, pd.NaT
                else:
                    vmin, vmax = float('NaN'), float('NaN')
            else:
                vmin, vmax = column.min(), column.max()
                if is_dask:
                    vmin, vmax = dd.compute(vmin, vmax)
            if dtype.kind == 'M':
                kind = 'string'
                vmin, vmax = vmin.isoformat(), vmax.isoformat()
            elif not df.empty:
                if dtype.kind == 'f':
                    cast = float
                    kind = 'number'
                else:
                    cast = int
                    kind = 'integer'
                try:
                    vmin, vmax = cast(vmin), cast(vmax)
                except Exception:
                    vmin, vmax = float('NaN'), float('NaN')
            properties[name] = {
                'type': kind,
                'inclusiveMinimum': vmin,
                'inclusiveMaximum': vmax
            }
            if dtype.kind == 'M':
                properties[name]['format'] = 'datetime'
        elif dtype.kind == 'b':
            properties[name] = {'type': 'boolean'}
        elif dtype.kind == 'O':
            if isinstance(dtype, CategoricalDtype) and len(dtype.categories):
                cats = list(dtype.categories)
            elif df.empty:
                cats = []
            else:
                try:
                    cats = column.unique()
                    if is_dask:
                        cats = cats.compute()
                except Exception:
                    cats = []
                cats = list(cats)
            properties[name] = {'type': 'string', 'enum': cats}
    return schema

_period_regex = re.compile(r'((?P<weeks>\d+?)w)?((?P<days>\d+?)d)?((?P<hours>\d+?)h)?((?P<minutes>\d+?)m)?((?P<seconds>\d+?)s)?')


def parse_timedelta(time_str):
    # Every unit is optional, so the regex on its own matches any string.
    parts = _period_regex.fullmatch(time_str)
    if not parts or not time_str:
        return
    parts = parts.groupdict()
    time_params = {}
    for (name, p) in parts.items():
        if p:
            time_params[name] = int(p)
    return dt.timedelta(**time_params)


def _j_getenv(x):
    if isinstance(x, Undefined):
        x = x._undefined_name
    return os.getenv(x, '')

def _j_getshell(x):
    if isinstance(x, Undefined):
        x = x._undefined_name
    try:
        return check_output(x, shell=True).decode()
    except OSError:
        return ""

def _j_getheaders(x):
    if isinstance(x, Undefined):
        x = x._undefined_name
    return state.headers.get(x, '')

def _j_getcookies(x):
    if isinstance(x, Undefined):
        x = x._undefined_name
    return state.cookies.get(x, '')

def _j_getoauth(x):
    if isinstance(x, Undefined):
        x = x._undefined_name
    if state.user_info is None:
        return ''
    return state.user_info.get(x, '')

def expand_spec(pars, context=None, getenv=True, getshell=True, getheaders=True,
                getcookies=True, getoauth=True):
    """
    Render variables in context into the set of parameters with jinja2.

    For variables that are not strings, nothing happens.

    Parameters
    ----------
    pars: dict
        values are strings containing some jinja2 controls
    context: dict
        values to use while rendering

    Returns
    -------
    dict with the same keys as ``pars``, but updated values
    """
    if context is None:
        context = {}
    if isinstance(pars, dict):
        return {k: expand_spec(
            v, context, getenv, getshell, getheaders, getcookies, getoauth
        ) for k, v in pars.items()}
    elif isinstance(pars, list | tuple | set):
        return type(pars)(expand_spec(
            v, context, getenv, getshell, getheaders, getcookies, getoauth
        ) for v in pars)
    elif isinstance(pars, str):
        jinja = Environment(undefined=DebugUndefined)
        if getenv:
            jinja.globals['env'] = _j_getenv
        if getshell:
            jinja.globals['shell'] = _j_getshell
        if getheaders:
            jinja.globals['header'] = _j_getheaders
        if getcookies:
            jinja.globals['cookie'] = _j_getcookies
        if getoauth:
            jinja.globals['oauth'] = _j_getoauth
        return jinja.from_string(pars).render(context)
    else:
        # no expansion
        return pars


def merge_schemas(schema, old_schema):
    """
    Merges two JSON schemas on a column.
    """
    if old_schema is None:
        return schema
    elif schema['type'] != old_schema['type']:
        return old_schema
    elif 'enum' in schema and 'enum' in old_schema:
        merged_enum = list(old_schema['enum'])
        for enum in schema['enum']:
            if enum not in merged_enum:
                merged_enum.append(enum)
        return dict(old_schema, enum=merged_enum)
    elif 'inclusiveMinimum' in schema and 'inclusiveMinimum' in old_schema:
        merged_min = min(schema['inclusiveMinimum'], old_schema['inclusiveMinimum'])
        merged_max = max(schema['inclusiveMaximum'], old_schema['inclusiveMaximum'])
        return dict(old_schema, inclusiveMinimum=merged_min, inclusiveMaximum=merged_max)


def resolve_module_reference(reference, component_type=None):
    cls_name = component_type.__name__ if component_type else 'Component'
    *modules, ctype = reference.split('.')
    module = '.'.join(modules)
    try:
        module = importlib.import_module(module)
    except Exception as exc:
        raise ValueError(
            f"{cls_name} reference {reference!r} could not be resolved. "
            f"Module {module!r} could not be found."
        ) from exc
    if not hasattr(module, ctype):
        raise ValueError(
            f"{cls_name} reference {reference!r} could not be resolved. "
            f"Module {module!r} has no member {ctype}."
        )
    component = getattr(module, ctype)
    if component_type and not (
        isinstance(component, component_type) or
        (isinstance(component, type) and issubclass(component, component_type))
    ):
        raise ValueError(f"{cls_name} reference {reference!r} did not resolve "
                         f"to a {cls_name!r} subclass.")
    return component

# Functions a serialized rx expression may apply: the operators, math and the
# builtins param.reactive applies, so a spec cannot name e.g. os.system.
_RX_MODULES = ('operator', '_operator', 'math')
_RX_BUILTINS = {
    'abs', 'bool', 'dict', 'divmod', 'float', 'int', 'len', 'list', 'max',
    'min', 'next', 'pow', 'round', 'set', 'sorted', 'str', 'sum', 'tuple',
}

# Builtin types a specification may pass as a class value
_SPEC_BUILTIN_TYPES = (bool, bytes, complex, dict, float, frozenset, int, list, set, str, tuple)

# Methods a serialized rx expression may call on its value by name: those of
# the builtin value types and pandas methods that only compute or select.
# Writers such as DataFrame.to_csv or ndarray.dump, and methods that look up
# another method by name (agg, apply, pipe, query, eval), are not among them.
_RX_METHODS = {
    name for t in _SPEC_BUILTIN_TYPES for name in dir(t) if not name.startswith('_')
} | {
    'abs', 'all', 'any', 'astype', 'between', 'clip', 'count', 'cummax',
    'cummin', 'cumprod', 'cumsum', 'describe', 'diff', 'drop',
    'drop_duplicates', 'dropna', 'duplicated', 'fillna', 'head', 'idxmax',
    'idxmin', 'isin', 'isna', 'isnull', 'max', 'mean', 'median', 'min',
    'nlargest', 'nsmallest', 'notna', 'notnull', 'nunique', 'pct_change',
    'prod', 'quantile', 'rank', 'reset_index', 'round', 'sample', 'set_index',
    'shift', 'sort_index', 'sort_values', 'std', 'sum', 'tail', 'tolist',
    'unique', 'value_counts', 'var',
}


def resolve_rx_operation(reference: str):
    """Resolve the function of a serialized rx operation, if it is allowed."""
    module, _, name = reference.rpartition('.')
    if module not in _RX_MODULES and not (module == 'builtins' and name in _RX_BUILTINS):
        raise ValueError(
            f"rx operation {reference!r} is not allowed in a specification; "
            "only operator, math and basic builtin functions are."
        )
    return resolve_module_reference(reference)


def check_rx_method(name: str) -> str:
    """Raise unless a serialized rx operation may call the method ``name``."""
    if name not in _RX_METHODS:
        raise ValueError(
            f"rx method {name!r} is not allowed in a specification; only "
            "methods of builtin types and pandas methods that compute or "
            "select are."
        )
    return name


# Packages whose classes a specification may instantiate or pass as a value
# where the receiving parameter does not declare which classes it takes.
_SPEC_PACKAGES = ('bokeh', 'geoviews', 'holoviews', 'panel', 'param')

# Functions a specification may refer to like a class: the hvPlot options
# helper Lumen substitutes when it serializes an hvPlot plot.
_SPEC_FUNCTIONS = ('lumen.util._set_backend_opts',)


def _from_spec_package(cls: type) -> bool:
    return cls.__module__.split('.')[0] in _SPEC_PACKAGES


def is_class_spec(spec) -> bool:
    """Whether a nested specification refers to a class rather than an instance."""
    return isinstance(spec, dict) and spec.get('instance', True) is False


def resolve_class_spec(spec: dict):
    """Resolve a class reference ``{'type': ..., 'instance': False}`` without instantiating it."""
    reference = spec['type']
    extra = sorted(set(spec) - {'type', 'instance'})
    if extra:
        raise ValueError(
            f"Class reference {reference!r} cannot be given parameters "
            f"({', '.join(map(str, extra))})."
        )
    cls = resolve_module_reference(reference)
    if not isinstance(cls, type) and reference not in _SPEC_FUNCTIONS:
        raise ValueError(f"Reference {reference!r} did not resolve to a class.")
    return cls


def _class_names(bound) -> str:
    bounds = bound if isinstance(bound, tuple) else (bound,)
    return ' or '.join(repr(b.__name__) for b in bounds)


def parameter_class_bound(owner, pname: str):
    """
    The classes a nested specification passed to ``owner.pname`` may
    instantiate, as the parameter declares them, or None if it does not.
    """
    if not (isinstance(owner, type) and issubclass(owner, param.Parameterized) and pname in owner.param):
        return None
    parameter = owner.param[pname]
    if isinstance(parameter, (Child, Children)):
        from holoviews.core.dimension import Dimensioned

        bound = parameter.class_ if isinstance(parameter, Child) else parameter.item_type
        # Panel renders a HoloViews object it is given with its HoloViews pane
        return (*(bound if isinstance(bound, tuple) else (bound or Viewable,)), Dimensioned)
    if isinstance(parameter, param.ClassSelector) and parameter.is_instance:
        bound = parameter.class_
    elif isinstance(parameter, param.List):
        bound = parameter.item_type
    else:
        return None
    return None if bound in (None, object, param.Parameterized) else bound


def resolve_spec_class(reference: str, bound=None) -> type:
    """
    Resolve the class a nested specification instantiates.

    It must be Parameterized and a subclass of ``bound``, the classes the
    receiving parameter declares; where it declares none, the class must
    come from a HoloViz package.
    """
    cls = resolve_module_reference(reference)
    if not (isinstance(cls, type) and issubclass(cls, param.Parameterized)):
        raise ValueError(f"Reference {reference!r} did not resolve to a 'Parameterized' subclass.")
    if bound is None:
        if not _from_spec_package(cls):
            raise ValueError(
                f"Reference {reference!r} is not a class from {', '.join(_SPEC_PACKAGES)} "
                "and the parameter it is given to does not declare the classes it takes."
            )
    elif not issubclass(cls, bound):
        raise ValueError(f"Reference {reference!r} did not resolve to a {_class_names(bound)} subclass.")
    return cls


def check_class_value(owner, pname: str, cls) -> None:
    """
    Raise unless a specification may pass ``cls`` to parameter ``pname``.

    The receiving parameter may call the class, so only Parameterized classes,
    basic builtin types and classes from the HoloViz packages are allowed,
    unless the parameter is a ClassSelector for classes, which validates the
    class itself.
    """
    owner_name = getattr(owner, '__name__', owner)
    if callable(cls) and f'{cls.__module__}.{cls.__name__}' in _SPEC_FUNCTIONS:
        return
    if not isinstance(cls, type):
        raise ValueError(f"{owner_name}.{pname} was given {cls!r} where a class reference was expected.")
    if issubclass(cls, param.Parameterized) or cls in _SPEC_BUILTIN_TYPES or _from_spec_package(cls):
        return
    parameter = None
    if isinstance(owner, type) and issubclass(owner, param.Parameterized) and pname in owner.param:
        parameter = owner.param[pname]
    if isinstance(parameter, param.ClassSelector) and not parameter.is_instance:
        return
    raise ValueError(
        f"{owner_name}.{pname} cannot be given the class "
        f"{cls.__module__}.{cls.__name__} by a specification; only Parameterized "
        "classes, builtin types and classes from HoloViz packages are allowed."
    )


# Parameters whose deserializers treat a string as a file path and read it,
# with pandas.read_pickle or numpy.load among the readers.
PATH_DESERIALIZERS = tuple({
    param.Array, param.DataFrame, getattr(param, 'DataFrameLike', param.DataFrame)
})

def _is_http_url(value: str) -> bool:
    parsed = urlparse(value)
    return parsed.scheme.lower() in ('http', 'https') and bool(parsed.netloc)


def _is_inline_svg(value: str) -> bool:
    s = value.lstrip()
    if s.startswith('<?xml'):
        end = s.find('?>')
        if end == -1:
            return False
        s = s[end + 2:].lstrip()
    return s.startswith('<svg')


def _is_reactive_ref(value, *, include_widgets: bool = False) -> bool:
    if isinstance(value, (param.rx, param.Parameter)) or hasattr(value, '_dinfo'):
        return True
    if include_widgets:
        return transform_reference(value) is not value
    return False


def _vtkjs_type() -> type | None:
    vtk_mod = sys.modules.get('panel.pane.vtk.vtk')
    if vtk_mod is None:
        return None
    vtkjs = getattr(vtk_mod, 'VTKJS', None)
    return vtkjs if isinstance(vtkjs, type) else None


def _file_reading_panes() -> tuple[type, ...]:
    panes: list[type] = [FileBase, _MediaBase]
    vtkjs = _vtkjs_type()
    if vtkjs is not None:
        panes.append(vtkjs)
    return tuple(panes)


def _is_allowed_media_object(owner_type: type, value) -> bool:
    if isinstance(value, os.PathLike) or _is_reactive_ref(value, include_widgets=True):
        return False
    if not isinstance(value, str):
        return True
    if not value:
        return True
    if _is_http_url(value):
        vtkjs = _vtkjs_type()
        return not (vtkjs is not None and issubclass(owner_type, vtkjs))
    if issubclass(owner_type, (pn.pane.SVG, pn.pane.Image)) and _is_inline_svg(value):
        return True
    return False


def _refuse_child_file_path(value, msg: str, *, url_msg: str | None = None) -> None:
    if isinstance(value, os.PathLike) or _is_reactive_ref(value):
        raise ValueError(msg)
    if not isinstance(value, str) or not value or _is_inline_svg(value):
        return
    pane_type = pn.pane.PaneBase.get_pane_type(value)
    if pane_type is not None and issubclass(pane_type, _file_reading_panes()):
        if not _is_allowed_media_object(pane_type, value):
            raise ValueError(url_msg if (url_msg and _is_http_url(value)) else msg)


def _refuse_avatar_file_path(
    value,
    msg: str,
    *,
    allow_url: bool = True,
    url_msg: str | None = None,
) -> None:
    if isinstance(value, os.PathLike) or _is_reactive_ref(value, include_widgets=True):
        raise ValueError(msg)
    if (
        not allow_url
        and isinstance(value, FileBase)
        and isinstance(value.object, str)
        and _is_http_url(value.object)
    ):
        raise ValueError(url_msg or msg)
    if not isinstance(value, str) or len(value) <= 1:
        return
    if _is_http_url(value):
        if not allow_url:
            raise ValueError(url_msg or msg)
    elif not _is_inline_svg(value) and pn.pane.Image.applies(value):
        raise ValueError(msg)
    _refuse_child_file_path(value, msg, url_msg=url_msg)


def _refuse_avatar_mapping(
    value,
    msg: str,
    *,
    allow_url: bool = True,
    url_msg: str | None = None,
) -> None:
    if _is_reactive_ref(value, include_widgets=True):
        raise ValueError(msg)
    if isinstance(value, dict):
        for avatar in value.values():
            _refuse_avatar_file_path(avatar, msg, allow_url=allow_url, url_msg=url_msg)


def _pmui_type(name: str) -> type | None:
    # Legacy specs may load only panel_material_ui. Importing panel.ui or
    # accessing its attributes would select a design for the current session.
    ui = sys.modules.get('panel.ui') or sys.modules.get('panel_material_ui')
    cls = vars(ui).get(name) if ui is not None else None
    return cls if isinstance(cls, type) else None


def _is_pmui_chat_type(cls: type) -> bool:
    chat_types = tuple(
        t for name in ('ChatMessage', 'ChatFeed')
        if (t := _pmui_type(name)) is not None
    )
    return bool(chat_types) and issubclass(cls, chat_types)


def _refuse_page_file_path(pname: str, value, msg: str, *, url_msg: str | None = None) -> None:
    if pname == 'template':
        # A string is either a file path or a Jinja template compiled with an
        # unsandboxed environment, so neither may come from a spec.
        if value is not None:
            raise ValueError(msg)
    elif pname == 'logo':
        if _is_reactive_ref(value, include_widgets=True):
            raise ValueError(msg)
        for icon in (value.values() if isinstance(value, dict) else [value]):
            _refuse_avatar_file_path(icon, msg, url_msg=url_msg)
    elif pname == 'favicon':
        _refuse_avatar_file_path(value, msg, url_msg=url_msg)
    elif pname == 'meta':
        if _is_reactive_ref(value, include_widgets=True):
            raise ValueError(msg)
        if isinstance(value, param.Parameterized):
            for key in ('icon', 'apple_touch_icon'):
                _refuse_avatar_file_path(getattr(value, key, None), msg, url_msg=url_msg)


def refuse_file_reading_type(owner: str, cls: type) -> None:
    """
    Raise if ``cls`` exposes the server's filesystem whatever its parameters.

    A FileSelector lists the server's working directory by default, so no
    check on its parameters can make it safe to build from a spec.
    """
    if isinstance(cls, type) and issubclass(cls, BaseFileSelector):
        raise ValueError(
            f"{owner} cannot use {cls.__name__}; spec components may not "
            "browse files on the server."
        )


def refuse_file_path(
    owner: str,
    pname: str,
    parameter: param.Parameter | None,
    value,
    owner_type: type | None = None,
) -> None:
    """
    Raise if deserializing or passing ``value`` to ``parameter`` would read a
    server file or fetch a remote URL on the server.

    Spec values come from YAML files, URLs, saved dashboards and LLMs, so a
    string, path, or reactive reference must never reach a deserializer or
    Panel component that loads it from the server's disk or fetches a URL
    server-side.
    """
    msg = (
        f"{owner} cannot read {pname!r} from a file path; spec values "
        "are never loaded from files on the server."
    )
    url_msg = (
        f"{owner} cannot fetch {pname!r} from a URL on the server; spec values "
        "may not trigger server-side requests."
    )
    if isinstance(value, (str, os.PathLike)) and isinstance(parameter, PATH_DESERIALIZERS):
        raise ValueError(msg)

    cls = owner_type if owner_type is not None else getattr(parameter, 'owner', None)
    page_type = _pmui_type('Page')
    if isinstance(cls, type):
        if page_type is not None and issubclass(cls, page_type):
            _refuse_page_file_path(pname, value, msg, url_msg=url_msg)
        elif pname == 'file' and issubclass(cls, pn.widgets.FileDownload):
            if isinstance(value, (str, os.PathLike)) or _is_reactive_ref(value, include_widgets=True):
                raise ValueError(msg)
        elif pname == 'embed' and issubclass(cls, _file_reading_panes() + (ChatMessage, ChatFeed)):
            if _is_reactive_ref(value, include_widgets=True) or value:
                raise ValueError(url_msg)
        elif pname == 'object' and issubclass(cls, _file_reading_panes()):
            if not _is_allowed_media_object(cls, value):
                raise ValueError(url_msg if isinstance(value, str) and _is_http_url(value) else msg)
        elif (
            (pname == 'object' and issubclass(cls, (ReplacementPane, ReactiveExpr, ChatMessage, ChatFeed)))
            or (pname == 'value' and issubclass(cls, ChatFeed))
        ):
            _refuse_child_file_path(value, msg, url_msg=url_msg)
        elif pname == 'avatar' and issubclass(cls, (ChatMessage, ChatFeed)):
            _refuse_avatar_file_path(
                value, msg, allow_url=not _is_pmui_chat_type(cls), url_msg=url_msg,
            )
        elif pname == 'callback_avatar' and issubclass(cls, ChatFeed):
            _refuse_avatar_file_path(
                value, msg, allow_url=not _is_pmui_chat_type(cls), url_msg=url_msg,
            )
        elif pname == 'default_avatars' and issubclass(cls, (ChatMessage, ChatFeed)):
            _refuse_avatar_mapping(
                value, msg, allow_url=not _is_pmui_chat_type(cls), url_msg=url_msg,
            )
        elif pname == 'message_params' and issubclass(cls, ChatFeed):
            if _is_reactive_ref(value):
                raise ValueError(msg)
            if isinstance(value, dict):
                allow_url = not _is_pmui_chat_type(cls)
                if _is_reactive_ref(value.get('embed'), include_widgets=True) or value.get('embed'):
                    raise ValueError(url_msg)
                if 'avatar' in value:
                    _refuse_avatar_file_path(
                        value['avatar'], msg, allow_url=allow_url, url_msg=url_msg,
                    )
                if 'default_avatars' in value:
                    _refuse_avatar_mapping(
                        value['default_avatars'], msg, allow_url=allow_url, url_msg=url_msg,
                    )
                for key in ('object', 'value'):
                    if key in value:
                        _refuse_child_file_path(value[key], msg, url_msg=url_msg)

    if isinstance(parameter, Child):
        _refuse_child_file_path(value, msg, url_msg=url_msg)
    elif isinstance(parameter, Children):
        if _is_reactive_ref(value):
            raise ValueError(msg)
        if isinstance(value, (list, tuple)):
            for item in value:
                # Tabs/Accordion accept (title, child) pairs alongside plain children.
                child = item[1] if isinstance(item, (list, tuple)) and len(item) == 2 else item
                _refuse_child_file_path(child, msg, url_msg=url_msg)
    elif isinstance(parameter, ChildDict):
        if _is_reactive_ref(value):
            raise ValueError(msg)
        if isinstance(value, dict):
            for child in value.values():
                _refuse_child_file_path(child, msg, url_msg=url_msg)


def is_ref(value):
    """
    Whether the value is a reference.

    A reference is either a standalone source reference, e.g. ``$source``
    or ``$source.table.field``, or any string containing a variable
    reference, e.g. ``$variables.name``. A lone ``$`` or a literal such as
    ``$1`` is not a reference.
    """
    if not isinstance(value, str):
        return False
    return bool(VARIABLE_RE.findall(value)) or bool(REF_RE.match(value))

def reject_variable_ref(reference: str):
    """
    Raise for a reference to a dashboard variable, which Lumen 2.0 removed.
    """
    if VARIABLE_RE.search(reference) or reference.split('.', maxsplit=1)[0] == '$variables':
        raise ValueError(
            f'Cannot resolve reference {reference!r}: Lumen 2.0 has no '
            'dashboard variables.'
        )

def catch_and_notify(message=None):
    """Catch exception and notify user

    A decorator which catches all the exception of a function.
    When an error occurs a panel notification will be send to the
    dashboard with the message and logged the error and which method
    it arrived from.

    Parameters
    ----------
    message : str | None
        The notification message, by default None.
        None will give this "Error: {e}" where e is the
        exception message.

    """
    # This is to be able to call the decorator
    # like this @catch_and_notify
    function = None
    if callable(message):
        function = message
        message = None

    if message is None:
        message = "Error: {e}"

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                # Deferred: .state imports is_ref from this module.
                from .state import state as session_state
                if session_state.config and session_state.config.on_error:
                    state.execute(partial(session_state.config.on_error, e))
                if pn.config.notifications:
                    log.error(
                        f"{func.__qualname__!r} raised {type(e).__name__}: {e}"
                    )
                    state.notifications.error(message.format(e=e))
                    if session_state.config and session_state.config.raise_with_notifications:
                        raise e
                else:
                    raise e
        return wrapper

    if function:
        return decorator(function)

    return decorator

def slugify(value, allow_unicode=False) -> str:
    """
    Convert to ASCII if 'allow_unicode' is False. Convert spaces or repeated
    dashes to single dashes. Remove characters that aren't alphanumerics,
    underscores, or hyphens. Convert to lowercase. Also strip leading and
    trailing whitespace, dashes, and underscores.

    From: https://docs.djangoproject.com/en/4.0/_modules/django/utils/text/#slugify
    """
    value = str(value)
    if allow_unicode:
        value = unicodedata.normalize("NFKC", value)
    else:
        value = (
            unicodedata.normalize("NFKD", value)
            .encode("ascii", "ignore")
            .decode("ascii")
        )
    value = re.sub(r"[^\w\s-]", "", value.lower())
    return re.sub(r"[-\s]+", "-", value).strip("-_")


def detect_file_encoding(file_obj: Path | str | io.BytesIO | io.StringIO | bytes, sample_size: int = 8192) -> str:
    """
    Simple, fast file encoding detection.

    Parameters
    ----------
    file_obj : Path | str | io.BytesIO | io.StringIO | bytes
        File path or file-like object to detect encoding
    sample_size : int, default=8192
        Bytes to read for detection

    Returns
    -------
    str
        Detected encoding
    """
    def read_sample(stream):
        sample = stream.read(sample_size)
        # A UTF-8 character may need up to three more continuation bytes.
        if sample and sample[-1] >= 0x80:
            for _ in range(3):
                byte = stream.read(1)
                if not byte or not 0x80 <= byte[0] <= 0xBF:
                    break
                sample += byte
        return sample

    # Get bytes data from different input types
    if isinstance(file_obj, bytes):
        data = file_obj
    elif isinstance(file_obj, (str, Path)):
        # File path
        file_path = Path(file_obj)
        if not file_path.exists():
            data = None
        else:
            with file_path.open("rb") as f:
                data = read_sample(f)
    elif isinstance(file_obj, io.BytesIO):
        # BytesIO - preserve position
        pos = file_obj.tell()
        data = read_sample(file_obj)
        file_obj.seek(pos)
    elif isinstance(file_obj, io.StringIO):
        # StringIO - read and encode
        pos = file_obj.tell()
        content = file_obj.read(sample_size)
        file_obj.seek(pos)
        data = content.encode('utf-8')
    else:
        raise ValueError(f"Unsupported file object type: {type(file_obj)}")

    if not data:
        return "utf-8"

    # Check BOM first (instant detection)
    if data.startswith(b'\xef\xbb\xbf'):
        return 'utf-8-sig'
    elif data.startswith(b'\xff\xfe'):
        return 'utf-16-le'
    elif data.startswith(b'\xfe\xff'):
        return 'utf-16-be'

    # Try UTF-8 (most common)
    try:
        data.decode('utf-8')
        return 'utf-8'
    except UnicodeDecodeError:
        pass

    # Use chardet if available, otherwise fallback; the core install does not
    # pull it in, only the ai extra does.
    try:
        import chardet
    except ImportError:
        return _western_encoding(data)
    detect_all = getattr(chardet, 'detect_all', None)
    candidates = (detect_all(data) if detect_all else None) or [chardet.detect(data)]
    top = candidates[0]
    encoding = (top.get('encoding') or '').lower()
    if not encoding:
        return _western_encoding(data)
    # A short Western sample with a few accented bytes fits several single-byte code
    # pages equally well, and chardet breaks the tie almost at random (e.g. Baltic
    # iso8859-4 for "Doña"). Prefer the Western default whenever it is in a near tie.
    top_confidence = top.get('confidence') or 0
    for candidate in candidates:
        name = (candidate.get('encoding') or '').lower()
        if name in _WESTERN_ENCODINGS and (candidate.get('confidence') or 0) >= 0.9 * top_confidence:
            return _western_encoding(data)
    return encoding


_WESTERN_ENCODINGS = {'windows-1252', 'cp1252', 'iso-8859-1', 'iso8859-1', 'latin-1'}


def _western_encoding(data: bytes) -> str:
    """Windows-1252 where it can decode *data*, else latin-1, which decodes any bytes."""
    try:
        data.decode('cp1252')
    except UnicodeDecodeError:
        return 'latin-1'
    return 'cp1252'


def _set_backend_opts(element, cur_opts, compat_opts):
    """Utility to make it possible to serialize hvPlot generated plots"""
    from hvplot.utilities import hvplot_extension  # type: ignore

    element = element.opts(**cur_opts, backend='bokeh')
    if hvplot_extension.compatibility and compat_opts:
        element = element.opts(**compat_opts, backend=hvplot_extension.compatibility)
    return element


def normalize_table_name(name: str) -> str:
    """
    Normalize a table name to a valid SQL identifier.

    Replaces all non-word characters (anything except letters, digits,
    and underscores) with underscores, strips leading/trailing underscores,
    and converts to lowercase.

    This matches the behavior of DuckDBSource.normalize_table() to ensure
    consistent table naming across the codebase.

    Parameters
    ----------
    name : str
        The table name to normalize (e.g., filename without extension)

    Returns
    -------
    str
        The normalized table name

    Examples
    --------
    >>> normalize_table_name("customer (orders)")
    'customer_orders'
    >>> normalize_table_name("My-Data File")
    'my_data_file'
    >>> normalize_table_name("table__name")
    'table_name'
    """
    return re.sub(r'\W+', '_', name).strip('_').lower()


def try_import(module_name, load=True):
    """Import and return a module, or None if it is unavailable.

    With load=False the module is returned only if it has already been
    imported, a cheap check that never triggers an import; this lets a hot path
    ask whether an optional dependency is in play without paying to import it.
    With load=True (the default) the module is imported on demand.
    """
    if not load:
        return sys.modules.get(module_name)
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None


def try_import_xarray(load=True):
    """Import and return xarray, or None if xarray or xarray-sql is unavailable."""
    if try_import("xarray_sql", load=load) is None:
        return None
    return try_import("xarray", load=load)


def is_geodataframe(df):
    """Return True if df is a geopandas GeoDataFrame.

    Uses an already-imported geopandas rather than importing it: a df cannot be
    a GeoDataFrame unless geopandas is loaded, so this stays cheap on the hot
    path and never speculatively imports geopandas.
    """
    gpd = try_import("geopandas", load=False)
    return gpd is not None and isinstance(df, gpd.GeoDataFrame)


def geometry_columns(df):
    """Return the names of geometry-typed columns in df.

    Empty when geopandas is not imported (no geometry column can exist without
    it) or df has no geometry columns; never speculatively imports geopandas.
    """
    gpd = try_import("geopandas", load=False)
    if gpd is None:
        return []
    names = [c for c, dtype in zip(df.columns, df.dtypes, strict=True) if isinstance(dtype, gpd.array.GeometryDtype)]
    return list(dict.fromkeys(names))


def geometry_to_wkt(df):
    """Return a copy of df with geometry columns converted to WKT strings.

    A GeoDataFrame geometry column holds shapely objects that cannot be
    serialized to the browser (e.g. by Bokeh in a Tabulator), so convert them
    to WKT text for tabular display. Returns df unchanged if it has no
    geometry columns.
    """
    geom_cols = geometry_columns(df)
    if not geom_cols:
        return df
    gpd = try_import("geopandas", load=False)
    df = pd.DataFrame(df).copy()
    for col in geom_cols:
        df[col] = gpd.GeoSeries(df[col]).to_wkt()
    return df


def geometry_to_geojson(df, clockwise: bool = False):
    """Return a GeoDataFrame as a GeoJSON FeatureCollection dict.

    Shapely geometry cannot be sent to the browser, so views that render
    geometry emit a FeatureCollection instead. ``default=str`` is required
    because to_json defers to json.dumps, which cannot encode the Timestamps
    and Decimals a SQL source yields.

    ``clockwise`` winds polygons clockwise, as Vega's d3-geo expects: on its
    sphere a counter-clockwise ring, the GeoJSON convention (RFC 7946) shapely
    follows, encloses everything outside the shape, and the map fills solid.
    Leave it off for consumers of plain GeoJSON, e.g. deck.gl.
    """
    if clockwise:
        shapely = try_import("shapely", load=False)
        geometry = df.geometry.name
        if Version(shapely.__version__) >= Version("2.1"):
            oriented = shapely.orient_polygons(df.geometry.array, exterior_cw=True)
        else:
            # shapely before 2.1: orient each geometry, exterior ring clockwise
            from shapely.geometry import MultiPolygon, Polygon
            from shapely.geometry.polygon import orient

            def wind(geom):
                if isinstance(geom, Polygon):
                    return orient(geom, sign=-1.0)
                if isinstance(geom, MultiPolygon):
                    return MultiPolygon([orient(part, sign=-1.0) for part in geom.geoms])
                return geom

            oriented = [wind(geom) for geom in df.geometry]
        df = df.assign(**{geometry: oriented})
    return json.loads(df.to_json(default=str))


class _LoopThread:
    """
    An event loop running for the life of the process in a daemon thread,
    so synchronous code can run a coroutine without starting a thread and
    a loop each time. Its default executor has ``workers`` threads: work a
    timeout gave up on keeps its thread until it returns, so it cannot hold
    more than those.
    """

    def __init__(self, name: str, workers: int):
        self._name, self._workers = name, workers
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def _start(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._loop is None or not self._thread.is_alive():
                loop = asyncio.new_event_loop()
                loop.set_default_executor(ThreadPoolExecutor(self._workers, thread_name_prefix=f"{self._name}-worker"))
                self._thread = threading.Thread(target=loop.run_forever, name=self._name, daemon=True)
                self._thread.start()
                self._loop = loop
            return self._loop

    def run(self, coro, timeout: float | None = None):
        if threading.current_thread() is self._thread:
            # Re-entered from this loop's own thread, so run on a fresh thread and loop; a timeout
            # leaves that thread running instead of stalling this loop
            pool = ThreadPoolExecutor(1)
            try:
                return pool.submit(contextvars.copy_context().run, asyncio.run, coro).result(timeout)
            finally:
                pool.shutdown(wait=False)
        loop = self._start()
        result: Future = Future()
        tasks: list[asyncio.Task] = []

        def start():
            # Runs in the caller's context, which the task copies, so its context variables apply
            task = loop.create_task(coro)
            tasks.append(task)

            def done(task):
                if task.cancelled():
                    result.cancel()
                elif (error := task.exception()) is not None:
                    result.set_exception(error)
                else:
                    result.set_result(task.result())
            task.add_done_callback(done)

        loop.call_soon_threadsafe(start, context=contextvars.copy_context())
        try:
            return result.result(timeout)
        except FutureTimeout:
            loop.call_soon_threadsafe(lambda: tasks and tasks[0].cancel())
            raise


# Separate loops, so work that overruns or blocks one cannot delay the others:
_LOOPS: dict[str, _LoopThread] = {
    # SQL queries
    "sql": _LoopThread("lumen-sql", 32),
    # Pipelines computing their rows in Python, whose threads a timeout cannot stop
    "compute": _LoopThread("lumen-compute", 8),
    # Lumen's own background coroutines (metadata enrichment, dbt conversion)
    "tasks": _LoopThread("lumen-tasks", 8),
}


def run_sync(coro, timeout: float | None = None, *, loop: str = "tasks"):
    """
    Run ``coro`` from synchronous code on a persistent event loop, ``loop``
    (a key of ``_LOOPS``), in the caller's context, and return its
    result. Raises ``concurrent.futures.TimeoutError`` and cancels the
    coroutine when ``timeout`` seconds pass first.
    """
    return _LOOPS[loop].run(coro, timeout)
