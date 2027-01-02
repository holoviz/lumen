"""
XArraySQLSource -- SQL-backed xarray source for Lumen.

Uses xarray-sql to provide SQL query capabilities over N-dimensional
xarray datasets, on Apache DataFusion or DuckDB. Each data variable in
the dataset is exposed as a separate SQL table with coordinate columns.
"""

from __future__ import annotations

import math

from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import param
import pyarrow as pa
import sqlglot

from sqlglot import exp

from ..data.relations import with_of
from ..transforms.sql import SQLFilter
from ..util import log, try_import_xarray
from .base import BaseSQLSource, cached
from .duckdb import DuckDBSource

#: File extensions xarray reads (NetCDF, HDF5, Zarr and GRIB)
XARRAY_EXTENSIONS = (
    "nc", "nc4", "netcdf", "h5", "hdf5", "he5", "zarr",
    "grib", "grib2", "grb", "grb2",
)


def _calendar(coord: Any) -> str | None:
    """The calendar of a time coordinate, cftime or numpy, or None for any other."""
    try:
        return coord.dt.calendar
    except (AttributeError, TypeError):
        return None


def _cf_description(attrs: dict, calendar: str | None = None) -> str:
    """
    A column's CF metadata as one description: its long name, units and
    standard name, and a calendar other than the standard one, so the LLM
    writes SQL in the right units and dates.
    """
    parts = [attrs.get("long_name", "")]
    if units := attrs.get("units"):
        parts.append(f"[{units}]")
    if (standard := attrs.get("standard_name")) and standard.lower() != str(attrs.get("long_name", "")).lower():
        parts.append(f"({standard})")
    if calendar and calendar not in ("standard", "gregorian", "proleptic_gregorian"):
        parts.append(f"calendar: {calendar}")
    return " ".join(part for part in parts if part)


@dataclass(frozen=True)
class _Col:
    """An output column of a query: the dims its values are a pure function
    of (None when it reads a data variable, aggregates or is a constant) and
    the dim it passes through unchanged, if any."""

    name: str
    deps: frozenset[str] | None = None
    ident: str | None = None


#: Select clauses a query may use and still return cells of a grid unchanged
_PLAIN_SELECT_ARGS = {"expressions", "from", "from_", "where", "order", "limit", "offset", "with", "with_"}

#: Nodes of the filters SQLFilter writes on dimensions
_FILTER_NODES = (
    exp.Column, exp.Identifier, exp.Literal, exp.Boolean, exp.Null, exp.Paren, exp.Tuple,
    exp.And, exp.Or, exp.Not, exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE,
    exp.In, exp.Between, exp.Is, exp.Neg, exp.Cast, exp.DataType,
)


def _statement(sql: str, dialect: str | None) -> exp.Expression | None:
    """The single statement in ``sql``, ignoring a trailing ``;`` or comment."""
    try:
        statements = [
            s for s in sqlglot.parse(sql, read=dialect)
            if s is not None and not isinstance(s, exp.Semicolon)
        ]
    except sqlglot.errors.SqlglotError:
        return None
    return statements[0] if len(statements) == 1 else None


def _from_sources(select: exp.Select) -> list[exp.Expression] | None:
    frm = select.args.get("from_", select.args.get("from"))
    if frm is None:
        return None
    return [frm.this, *(join.this for join in select.args.get("joins") or [])]


def _column_list(node: exp.Expression) -> list[str] | None:
    """The positional column list of an alias such as ``t(a, b)``."""
    alias = node.args.get("alias")
    return [c.name for c in alias.columns] if isinstance(alias, exp.TableAlias) and alias.columns else None


def _renamed(cols: tuple[_Col, ...] | None, node: exp.Expression) -> tuple[_Col, ...] | None:
    if (names := _column_list(node)) is None or cols is None:
        return cols
    if len(names) != len(cols):
        return None
    return tuple(_Col(n, c.deps, c.ident) for c, n in zip(cols, names, strict=True))


class _Lineage:
    """Traces which output columns of a query pass through or derive from
    the dataset's dims. Only the shapes handled here are traced; anything
    else is unknown (None)."""

    def __init__(self, tables: dict[str, tuple[str, tuple[str, ...]]]):
        self._tables = tables

    def columns(self, node: exp.Expression, ctes: dict) -> tuple[_Col, ...] | None:
        if (with_ := with_of(node)) is not None:
            ctes = dict(ctes)
            for cte in with_.expressions:
                ctes[cte.alias_or_name.lower()] = _renamed(self.columns(cte.this, ctes), cte)
        if isinstance(node, exp.Subquery):
            return _renamed(self.columns(node.this, ctes), node)
        if isinstance(node, exp.Union | exp.Intersect | exp.Except):
            left, right = self.columns(node.left, ctes), self.columns(node.right, ctes)
            if left is None or right is None or len(left) != len(right):
                return None
            return tuple(
                l if (l.deps, l.ident) == (r.deps, r.ident) else _Col(l.name)
                for l, r in zip(left, right, strict=True)
            )
        if isinstance(node, exp.Select):
            return self._select(node, ctes)
        return None

    def _source(self, node: exp.Expression, ctes: dict) -> tuple[_Col, ...] | None:
        if isinstance(node, exp.Subquery):
            return self.columns(node, ctes)
        if not isinstance(node, exp.Table) or node.db:
            return None
        if (name := node.name.lower()) in ctes:
            return _renamed(ctes[name], node)
        if name in self._tables:
            var, dims = self._tables[name]
            return _renamed((*(_Col(d, frozenset({d}), d) for d in dims), _Col(var)), node)
        return None

    def _select(self, node: exp.Select, ctes: dict) -> tuple[_Col, ...] | None:
        if (sources := _from_sources(node)) is None:
            return None
        scope = {src.alias_or_name.lower(): self._source(src, ctes) for src in sources}
        rels = list(scope.values())

        def resolve(col: exp.Column) -> _Col | None:
            candidates = [scope.get(col.table.lower())] if col.table else rels
            if any(cols is None for cols in candidates):
                return None
            found = [c for cols in candidates for c in cols if c.name.lower() == col.name.lower()]
            return found[0] if len(found) == 1 else None

        def column(expr: exp.Expression, name: str) -> _Col:
            if isinstance(expr, exp.Column) and not isinstance(expr.this, exp.Star):
                src = resolve(expr)
                return _Col(name, src.deps, src.ident) if src is not None else _Col(name)
            if expr.find(exp.AggFunc, exp.Window, exp.Subquery):
                return _Col(name)
            deps: set[str] = set()
            for ref in expr.find_all(exp.Column):
                src = resolve(ref)
                if src is None or src.deps is None:
                    return _Col(name)
                deps |= src.deps
            return _Col(name, frozenset(deps)) if deps else _Col(name)

        cols: list[_Col] = []
        for proj in node.expressions:
            if isinstance(proj, exp.Star) or (isinstance(proj, exp.Column) and isinstance(proj.this, exp.Star)):
                star = proj if isinstance(proj, exp.Star) else proj.this
                expanded = [scope.get(proj.table.lower())] if isinstance(proj, exp.Column) and proj.table else rels
                if any(star.args.values()) or any(r is None for r in expanded):
                    return None
                cols.extend(c for r in expanded for c in r)
                continue
            cols.append(column(proj.unalias() if isinstance(proj, exp.Alias) else proj, proj.alias_or_name))
        return tuple(cols)


class XArraySQLSource(BaseSQLSource):
    """
    SQL-queryable xarray data source for Lumen.

    Wraps xarray datasets with Apache DataFusion or DuckDB (via
    xarray-sql) to provide full SQL query support. Each data variable in
    the dataset is exposed as a separate SQL table with coordinate columns.

    To use this source, install the optional xarray dependencies::

        pip install lumen[xarray]

    Parameters
    ----------
    uri : str
        Path or URL to a NetCDF/Zarr/HDF5/GRIB file.
    engine : str or None
        xarray engine to use. Auto-detected from file extension if None.
    chunks : dict or str or None
        Chunking specification for dask-backed lazy loading.
        Use 'auto' for automatic chunking, or a dict like {'time': 100}.
    open_kwargs : dict
        Additional keyword arguments passed to xr.open_dataset().
    variables : list or None
        Subset of data variables to expose. None means all variables.
    sql_engine : str
        The SQL engine queries run on, 'datafusion' or 'duckdb'.
    initializers : list
        SQL statements run on a new DuckDB connection, e.g. to load
        the spatial extension. DuckDB only.
    source : DuckDBSource or None
        A DuckDBSource to register the grid on, so it joins that
        source's tables. DuckDB only.

    Examples
    --------
    >>> source = XArraySQLSource(uri="air_temperature.nc")
    >>> source.get_tables()
    ['air']
    >>> df = source.execute("SELECT lat, lon, AVG(air) FROM air GROUP BY lat, lon")
    >>> schema = source.get_schema("air")

    On DuckDB, the grid joins with anything else on the connection, such
    as polygons read with the spatial extension::

    >>> regions = DuckDBSource(
    ...     initializers=["INSTALL spatial;", "LOAD spatial;"],
    ...     tables={"regions": "SELECT * FROM ST_Read('regions.geojson')"},
    ... )
    >>> source = XArraySQLSource(uri="air_temperature.nc", source=regions)
    >>> source.execute(
    ...     "SELECT r.name, AVG(a.air) AS air FROM air a JOIN regions r "
    ...     "ON ST_Contains(r.geom, ST_Point(a.lon, a.lat)) GROUP BY r.name"
    ... )
    """

    source_type: ClassVar[str | None] = "xarray"

    _xarray_engines: ClassVar[dict[str, str]] = {
        ".nc": "netcdf4",
        ".nc4": "netcdf4",
        ".netcdf": "netcdf4",
        ".zarr": "zarr",
        ".grib": "cfgrib",
        ".grib2": "cfgrib",
        ".grb": "cfgrib",
        ".grb2": "cfgrib",
    }

    uri = param.String(default=None, allow_None=True, doc="""
        Path or URL to the xarray-compatible data file.
        Supports NetCDF (.nc), Zarr (.zarr), HDF5 (.h5), GRIB (.grib).""")

    engine = param.String(default=None, allow_None=True, doc="""
        xarray backend engine. Auto-detected from file extension if None.
        Options: netcdf4, zarr, cfgrib, h5netcdf.""")

    chunks = param.Parameter(default="auto", doc="""
        Dask chunk specification for lazy loading.
        Use 'auto', a dict like {'time': 100}, or None for eager loading.""")

    open_kwargs = param.Dict(default={}, doc="""
        Additional keyword arguments for xr.open_dataset().""")

    variables = param.List(default=None, allow_None=True, doc="""
        Subset of data variables to expose as tables.
        None means all variables are exposed.""")

    tables = param.ClassSelector(class_=(list, dict), default=None, allow_None=True, doc="""
        List or dict of tables. Populated automatically from dataset variables.
        When a dict, maps logical table names to SQL expressions.""")

    sql_expr = param.String(default='SELECT * FROM {table}', doc="""
        The SQL expression template for table queries.""")

    sql_engine = param.Selector(default="datafusion", objects=["datafusion", "duckdb"], doc="""
        The SQL engine queries run on. DuckDB joins the grid with other
        tables on its connection, and with its extensions, such as spatial.
        Defaults to 'duckdb' when initializers or a source are given.""")

    initializers = param.List(default=[], item_type=str, doc="""
        SQL statements run on a new DuckDB connection before the grid is
        registered, e.g. ["INSTALL spatial;", "LOAD spatial;"]. DuckDB only.""")

    source = param.ClassSelector(class_=DuckDBSource, default=None, doc="""
        A DuckDBSource to register the grid on instead of a new connection,
        so queries join the grid with that source's tables. DuckDB only.""")

    def __init__(self, _dataset=None, _ctx=None, **params):
        if try_import_xarray() is None:
            raise ImportError(
                "xarray and xarray-sql are required for XArraySQLSource. "
                "Install them with: pip install lumen[xarray]"
            )
        if params.get("initializers") or params.get("source") is not None:
            params.setdefault("sql_engine", "duckdb")
            if params["sql_engine"] != "duckdb":
                raise ValueError("initializers and source need sql_engine='duckdb'.")
        super().__init__(**params)
        if self.sql_engine == "duckdb":
            # SQL transforms and the SQL prompts read the dialect
            self.dialect = "duckdb"
        self._dataset = _dataset
        self._ctx = _ctx
        self._registered_tables = set()
        if self._ctx is None:
            self._initialize()
        else:
            if self._dataset is not None:
                self._registered_tables = set(self._dataset.data_vars)
            if self.tables is None:
                self.tables = list(self._registered_tables)

    @classmethod
    def _detect_engine(cls, path: str) -> str | None:
        """Detect xarray engine from file extension."""
        suffix = Path(path).suffix.lower()
        return cls._xarray_engines.get(suffix)

    def _initialize(self):
        """Load the xarray dataset and register variables with the SQL engine."""
        self._dataset = self._load_dataset(
            dataset=self._dataset,
            uri=self.uri,
            engine=self.engine,
            chunks=self.chunks,
            open_kwargs=self.open_kwargs,
            variables=self.variables,
        )

        duckdb = self.sql_engine == "duckdb"
        if duckdb:
            from xarray_sql import arrow_dataset
            self._ctx = self.source if self.source is not None else DuckDBSource(uri=":memory:", initializers=self.initializers)
        else:
            from xarray_sql import XarrayContext
            self._ctx = XarrayContext()
        chunk_spec = self._resolve_chunks(self._dataset, self.chunks)

        for var_name in self._dataset.data_vars:
            var_ds = self._dataset[[var_name]]
            var_chunks = {k: v for k, v in chunk_spec.items() if k in var_ds.dims}
            if duckdb:
                # A view, not xarray_sql.register: register binds the table to
                # this connection only, and DuckDBSource queries through cursors
                self._ctx._connection.from_arrow(arrow_dataset(var_ds, var_chunks)).to_view(var_name)
            else:
                self._ctx.from_dataset(var_name, var_ds, chunks=var_chunks)
            self._registered_tables.add(var_name)

        if self.tables is None:
            self.tables = list(self._registered_tables)

    @staticmethod
    def _resolve_chunks(dataset, chunks):
        """Resolve chunk specification for registration with the SQL engine."""
        if isinstance(chunks, dict):
            return chunks
        if dataset.chunks:
            return {dim: sizes[0] for dim, sizes in dataset.chunks.items()}
        return dict(dataset.sizes)

    @classmethod
    def _load_dataset(cls, dataset, uri, engine, chunks, open_kwargs, variables):
        """Load an xarray dataset from URI or use a provided one."""
        if dataset is not None:
            ds = dataset
        elif uri is not None:
            resolved_engine = engine or cls._detect_engine(uri)
            kw = dict(open_kwargs)
            if resolved_engine:
                kw["engine"] = resolved_engine
            if chunks is not None:
                kw["chunks"] = chunks
            xr = try_import_xarray()
            ds = xr.open_dataset(uri, **kw)
        else:
            raise ValueError("Either 'uri' or '_dataset' must be provided.")

        if variables:
            available = list(ds.data_vars)
            missing = [v for v in variables if v not in available]
            if missing:
                raise ValueError(
                    f"Variables {missing} not found in dataset. "
                    f"Available: {available}"
                )
            ds = ds[variables]
        return ds

    @classmethod
    def from_dataset(cls, dataset, chunks='auto', **kwargs):
        """
        Creates an in-memory XArraySQLSource from an xarray Dataset.

        Arguments
        ---------
        dataset: xr.Dataset
            The xarray Dataset to query.
        chunks: dict or str
            Chunk specification for registration with the SQL engine.
        kwargs: any
            Additional keyword arguments for the source.

        Returns
        -------
        source: XArraySQLSource
        """
        return cls(_dataset=dataset, chunks=chunks, **kwargs)

    @property
    def dataset(self):
        """Access the underlying xarray Dataset."""
        return self._dataset

    def _load_schema(self, table: str, limit: int | None, shuffle: bool) -> dict[str, Any]:
        # DataFusion supports neither TABLESAMPLE nor ORDER BY RAND().
        schema = super()._load_schema(table, limit, shuffle=False)
        self._annotate_dimensions(table, schema)
        return schema

    def _annotate_dimensions(self, table: str, tschema: dict[str, Any]) -> None:
        """Flag coordinate-dimension columns so filter UIs can surface them.

        A column is marked ``"dimension": True`` when it is a dimension
        coordinate of the dataset (a label-based axis such as ``time``/``lat``/
        ``lon``). This holds for any table exposing those columns -- the raw
        data variable as well as the derived/exploration tables produced by SQL
        queries -- not just the data-variable table itself. The flag is
        additive: consumers that do not understand it (tabular filter widgets,
        ``auto_filters``) ignore it.
        """
        ds = self._dataset
        dim_coords = {dim for dim in ds.dims if dim in ds.coords}
        for col, col_schema in tschema.items():
            if col in dim_coords and isinstance(col_schema, dict):
                col_schema["dimension"] = True

    # ---- BaseSQLSource required overrides ----

    def get_tables(self) -> list[str]:
        if isinstance(self.tables, (dict, list)):
            return sorted(self.tables)
        return sorted(self._registered_tables)

    def normalize_table(self, table: str) -> str:
        table = table.strip('"').strip("'").strip("`")
        known = set(self._registered_tables)
        if isinstance(self.tables, dict):
            known.update(self.tables.keys())
        elif isinstance(self.tables, list):
            known.update(self.tables)
        if table in known:
            return table
        # Case-insensitive fallback (DataFusion lowercases unquoted identifiers)
        lower_map = {t.lower(): t for t in known}
        return lower_map.get(table.lower(), table)

    def execute(self, sql_query, params=None, *args, **kwargs):
        """Execute a SQL query against the SQL engine."""
        if self.sql_engine == "duckdb":
            return self._ctx.execute(sql_query, params)
        result = self._ctx.sql(sql_query)
        return result.to_pandas()

    def fetch(self, sql_query, params=None):
        """Fetch query results in `dataframe_backend`, built by the SQL engine.

        Both engines are arrow native, so the to_pandas in execute is a
        conversion this can skip entirely when another library was asked for.
        """
        if self.sql_engine == "duckdb":
            return self._ctx.fetch(sql_query, params, backend=self.dataframe_backend)
        result = self._ctx.sql(sql_query)
        if self.dataframe_backend == 'polars':
            return result.to_polars()
        if self.dataframe_backend == 'pyarrow':
            return result.to_arrow_table()
        return result.to_pandas()

    def _build_sql(self, table, **query) -> str:
        """Build the SQL for a table query, applying filters and any
        sql_transforms. Shared by ``get`` and ``to_dataset``."""
        query.pop('__dask', None)
        sql_expr = self.get_sql_expr(table)
        sql_transforms = query.pop('sql_transforms', [])
        conditions = [
            (col, (val.start, val.stop) if isinstance(val, slice) else val)
            for col, val in query.items()
            if not col.startswith("__")
        ]
        sql_transforms = [SQLFilter(conditions=conditions, read=self.dialect)] + sql_transforms
        for st in sql_transforms:
            sql_expr = st.apply(sql_expr)
        return sql_expr

    @cached
    def get(self, table, **query):
        return self.fetch(self._build_sql(table, **query))

    #: How many cells a grid inferred from a transformed result may have
    #: per row before it is returned as a table instead.
    _max_grid_fill: ClassVar[int] = 2

    def _grid_tables(self) -> dict[str, tuple[str, tuple[str, ...]]]:
        return {
            var.lower(): (var, tuple(self._dataset[var].dims))
            for var in self._registered_tables if var in self._dataset.data_vars
        }

    def _plain_grid(self, node: exp.Expression, tables: dict, ctes: dict) -> tuple | None:
        """The dims and columns of a query that returns cells of one grid
        table unchanged, or None. Every level must read one source, project
        bare columns or ``*`` under their own names keeping every dim, and
        filter on dims only."""
        if isinstance(node, exp.Subquery):
            return None if _column_list(node) else self._plain_grid(node.this, tables, ctes)
        if not isinstance(node, exp.Select) or {k for k, v in node.args.items() if v} - _PLAIN_SELECT_ARGS:
            return None
        if (with_ := with_of(node)) is not None:
            ctes = dict(ctes)
            for cte in with_.expressions:
                plain = None if _column_list(cte) else self._plain_grid(cte.this, tables, ctes)
                ctes[cte.alias_or_name.lower()] = plain
        if (sources := _from_sources(node)) is None or len(sources) != 1 or _column_list(sources[0]):
            return None
        src = sources[0]
        if isinstance(src, exp.Subquery):
            rel = self._plain_grid(src, tables, ctes)
        elif isinstance(src, exp.Table) and not src.db and (name := src.name.lower()) in ctes:
            rel = ctes[name]
        elif isinstance(src, exp.Table) and not src.db and name in tables:
            var, dims = tables[name]
            rel = (dims, (*dims, var))
        else:
            return None
        if rel is None:
            return None
        dims, cols = rel
        if (where := node.args.get("where")) is not None and not all(
            isinstance(n, _FILTER_NODES) and (not isinstance(n, exp.Column) or n.name in dims)
            for n in where.this.walk()
        ):
            return None
        out: list[str] = []
        for proj in node.expressions:
            star = proj.this if isinstance(proj, exp.Column) and isinstance(proj.this, exp.Star) else proj
            if isinstance(star, exp.Star) and not any(star.args.values()):
                out.extend(cols)
            elif (isinstance(proj, exp.Column) and proj.name in cols) or (
                isinstance(proj, exp.Alias) and isinstance(proj.this, exp.Column)
                and proj.this.name in cols and proj.alias == proj.this.name
            ):
                out.append(proj.alias_or_name)
            else:
                return None
        if len(set(out)) != len(out) or not set(dims) <= set(out):
            return None
        return dims, tuple(out)

    def _grid_axes(self, tree: exp.Expression | None, tables: dict, columns: list[str]) -> tuple[list[str], str | None]:
        """The result columns to grid on in the dataset's dim order, or why
        there are none. A dim kept under its own name is its axis, else its
        first renamed pass-through, else every column derived from it alone;
        columns combining several dims are never axes."""
        cols = _Lineage(tables).columns(tree, {}) if tree is not None else None
        if cols is None or len(cols) != len(columns):
            return [], "its columns could not be traced to the dataset's dimensions"
        bound = [_Col(name, c.deps, c.ident) for c, name in zip(cols, columns, strict=True)]
        axes, sources, retained = [], set(), False
        for dim in self._dataset.dims:
            if idents := [c for c in bound if c.ident == dim]:
                axis = next((c for c in idents if c.name == dim), idents[0])
                retained |= axis.name == dim
                axes.append(axis.name)
            elif derived := [c.name for c in bound if c.ident is None and c.deps == frozenset({dim})]:
                axes.extend(derived)
            else:
                continue
            sources.add(dim)
        if not axes:
            return [], "it keeps no dimension"
        if not retained and len(sources) < 2:
            # A series over one renamed or derived dim (a monthly mean) is a table
            return [], f"{axes} all derive from {next(iter(sources))}"
        return axes, None

    def _not_a_grid(self, df, axes: list[str]) -> str | None:
        """Why ``df`` is not one row per cell of a dense enough grid over ``axes``."""
        key = df[axes]
        if key.isna().any(axis=None):
            return f"{axes} contain nulls"
        if key.duplicated().any():
            return f"rows are not unique per {axes}"
        dense = math.prod(key.nunique().tolist())
        if dense > self._max_grid_fill * max(len(df), 1):
            return f"a grid over {axes} would have {dense} cells for {len(df)} rows"
        return None

    def to_dataset_sql(self, sql: str):
        """Execute a pre-compiled SQL statement and return a gridded ``xr.Dataset``,
        or None when the result is a table rather than a grid.

        A query that returns cells of one variable unchanged (plain columns
        keeping every dim under its own name, filtered on dims only) is
        gridded lazily. Any other result is fetched once and gridded on the
        dims it keeps, or on columns renamed or derived from a single dim
        (such as ``CAST(time AS DATE) AS day``), only when those rows form a
        unique, non-null and dense enough key. Otherwise, and for a series
        over a single renamed or derived dim, this logs why and returns None
        so callers use the long-form table. Rows are never dropped or merged.
        """
        duckdb = self.sql_engine == "duckdb"
        tree = _statement(sql, self.dialect)
        tables = self._grid_tables()
        result = self._ctx._connection.sql(sql) if duckdb else self._ctx.sql(sql)
        if tree is not None and (plain := self._plain_grid(tree, tables, {})) is not None:
            dims = [d for d in self._dataset.dims if d in plain[0]]
            if duckdb:
                from xarray_sql import to_dataset
                ds = to_dataset(result, dims=dims)
            else:
                ds = result.to_dataset(dims=dims)
            # Coordinates come in the order the rows did, and a grid with
            # unsorted coordinates plots and slices wrong
            return ds.sortby(dims)
        columns = list(result.columns if duckdb else result.schema().names)
        axes, reason = self._grid_axes(tree, tables, columns)
        if reason is None:
            df = pa.table(result).to_pandas()
            if (reason := self._not_a_grid(df, axes)) is None:
                return df.set_index(axes).to_xarray()
        log.info("XArraySQLSource: returning the result as a table, not a grid: %s.", reason)
        return None

    def to_dataset(self, table, **query):
        """Return the query result as a gridded ``xr.Dataset``, or None when
        the result is a table rather than a grid (see ``to_dataset_sql``).

        A plain selection of a variable uses xarray-sql's ``to_dataset``,
        which is lazy and keeps the data gridded, so a gridded source is
        never materialized as long-form.
        """
        return self.to_dataset_sql(self._build_sql(table, **query))

    def create_sql_expr_source(
        self,
        tables: dict[str, str],
        params: dict[str, list | dict] | None = None,
        **kwargs,
    ):
        """Create a new XArraySQLSource sharing the same SQL engine connection."""
        all_tables = {}
        if isinstance(self.tables, dict):
            all_tables.update(self.tables)
        elif isinstance(self.tables, (list, tuple)):
            for t in self.tables:
                all_tables[t] = self.sql_expr.format(table=t)
        all_tables.update(tables)

        all_params = dict(self.table_params)
        if params:
            all_params.update(params)

        return XArraySQLSource(
            _dataset=self._dataset,
            _ctx=self._ctx,
            uri=self.uri,
            engine=self.engine,
            chunks=self.chunks,
            variables=self.variables,
            open_kwargs=self.open_kwargs,
            sql_engine=self.sql_engine,
            initializers=self.initializers,
            source=self.source,
            tables=all_tables,
            table_params=all_params,
        )

    def _build_column_metadata(
        self, var: Any, table: str,
    ) -> dict[str, dict[str, str]]:
        """Build per-column metadata for a single data variable."""
        ds = self._dataset
        columns = {}
        for dim in var.dims:
            if dim not in ds.coords:
                columns[dim] = {
                    "data_type": "int64",
                    "description": f"index along {dim} dimension",
                }
                continue
            coord = ds.coords[dim]
            columns[dim] = {
                "data_type": str(coord.dtype),
                "description": _cf_description(coord.attrs, _calendar(coord)),
            }
        columns[table] = {
            "data_type": str(var.dtype),
            "description": _cf_description(var.attrs),
        }
        return columns

    def column_units(self, table: str) -> dict[str, str]:
        """The CF units of a table's columns that declare them, by column name."""
        if table not in self._dataset.data_vars:
            # A table derived by a query, e.g. a follow-up's result, has no variable of its own
            return {}
        var = self._dataset[table]
        units = {dim: self._dataset.coords[dim].attrs.get("units") for dim in var.dims if dim in self._dataset.coords}
        units[table] = var.attrs.get("units")
        return {column: unit for column, unit in units.items() if unit}

    def _format_aux_coords(self, var: Any) -> str:
        """Format auxiliary coordinate labels for a data variable."""
        ds = self._dataset
        aux_coords = [c for c in var.coords if c not in var.dims and c != var.name]
        if not aux_coords:
            return ""
        labels = []
        for ac in aux_coords:
            long_name = ds.coords[ac].attrs.get("long_name")
            labels.append(f"{ac} [{long_name}]" if long_name else ac)
        return f" (auxiliary coords: {', '.join(labels)})"

    def _get_table_metadata(self, tables: list[str]) -> dict[str, Any]:
        """Build metadata from xarray attributes for AI table discovery."""
        ds = self._dataset
        metadata = {}
        for table in tables:
            if table not in ds.data_vars:
                continue
            var = ds[table]
            attrs = dict(var.attrs)

            description = attrs.get("long_name", table)
            if "units" in attrs:
                description += f" [{attrs['units']}]"
            description += self._format_aux_coords(var)

            metadata[table] = {
                "description": description,
                "columns": self._build_column_metadata(var, table),
                "rows": var.size,
            }
        return metadata

    def close(self):
        """Clean up resources."""
        if self._dataset is not None:
            self._dataset.close()
        self._ctx = None
        self._registered_tables.clear()
