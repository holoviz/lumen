"""
XArraySQLSource -- SQL-backed xarray source for Lumen.

Uses xarray-sql to provide SQL query capabilities over N-dimensional
xarray datasets, on Apache DataFusion or DuckDB. Each data variable in
the dataset is exposed as a separate SQL table with coordinate columns.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

import param
import sqlglot

from sqlglot import exp

from ..transforms.sql import SQLFilter
from ..util import try_import_xarray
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


def _lookup_case(mapping: dict[str, Any], name: str) -> Any:
    if name in mapping:
        return mapping[name]
    lowered = name.lower()
    for key, val in mapping.items():
        if key.lower() == lowered:
            return val
    return None


def _expr_dim_deps(
    node: exp.Expression,
    by_alias: dict[str, dict[str, frozenset[str]]],
    all_dims: dict[str, frozenset[str]],
) -> frozenset[str] | None:
    """Original dataset dims a projected SQL expression depends on, or None."""
    if node.find(exp.AggFunc, exp.Window):
        return None
    cols = list(node.find_all(exp.Column))
    if not cols:
        return None
    deps: set[str] = set()
    for col in cols:
        if col.table:
            src_dims = _lookup_case(by_alias, col.table)
            col_deps = _lookup_case(src_dims, col.name) if src_dims is not None else None
        else:
            col_deps = _lookup_case(all_dims, col.name)
        if col_deps is None:
            return None
        deps |= col_deps
    return frozenset(deps)


def _select_dim_deps(
    node: exp.Expression | None,
    dataset_dims: set[str],
    grid_tables_lower: set[str],
    parent_ctes: dict[str, dict[str, frozenset[str]]],
) -> dict[str, frozenset[str]]:
    """Trace each output column of a query that is an original or derived grid dim."""
    if node is None:
        return {}
    ctes = dict(parent_ctes)
    with_ = node.args.get("with_")
    if with_ is not None:
        for cte in with_.expressions:
            ctes[cte.alias_or_name] = _select_dim_deps(cte.this, dataset_dims, grid_tables_lower, ctes)
    if isinstance(node, exp.Subquery):
        return _select_dim_deps(node.this, dataset_dims, grid_tables_lower, ctes)
    if isinstance(node, exp.SetOperation):
        return _select_dim_deps(node.this, dataset_dims, grid_tables_lower, ctes)
    if not isinstance(node, exp.Select):
        return {}

    sources: list[exp.Expression] = []
    if (frm := node.args.get("from_")) is not None:
        sources.append(frm.this)
    for join in node.args.get("joins") or []:
        sources.append(join.this)

    by_alias: dict[str, dict[str, frozenset[str]]] = {}
    all_dims: dict[str, frozenset[str]] = {}
    base_dims = {d: frozenset({d}) for d in dataset_dims}
    for src in sources:
        alias = src.alias_or_name
        if isinstance(src, exp.Subquery):
            src_map = _select_dim_deps(src.this, dataset_dims, grid_tables_lower, ctes)
        elif isinstance(src, exp.Table):
            if not src.db and (cte_map := _lookup_case(ctes, src.name)) is not None:
                src_map = cte_map
            elif src.name.lower() in grid_tables_lower:
                src_map = dict(base_dims)
            else:
                src_map = {}
        else:
            src_map = {}
        if alias:
            by_alias[alias] = src_map
        all_dims.update(src_map)

    out: dict[str, frozenset[str]] = {}
    for proj in node.expressions:
        if isinstance(proj, exp.Star):
            excluded = {c.name.lower() for c in (proj.args.get("except_") or []) if isinstance(c, exp.Column)}
            for name, deps in all_dims.items():
                if name.lower() not in excluded:
                    out[name] = deps
            for rep in proj.args.get("replace") or []:
                alias = rep.alias_or_name
                if not alias:
                    continue
                inner = rep.unalias() if isinstance(rep, exp.Alias) else rep
                rep_deps = _expr_dim_deps(inner, by_alias, all_dims)
                if rep_deps is None:
                    out.pop(alias, None)
                else:
                    out[alias] = rep_deps
        elif isinstance(proj, exp.Column) and isinstance(proj.this, exp.Star):
            star_dims = _lookup_case(by_alias, proj.table) if proj.table else all_dims
            if star_dims is not None:
                out.update(star_dims)
        else:
            alias = proj.alias_or_name
            inner = proj.unalias() if isinstance(proj, exp.Alias) else proj
            if alias and (deps := _expr_dim_deps(inner, by_alias, all_dims)) is not None:
                out[alias] = deps
    return out


def _result_dims(
    sql: str,
    result_columns: Sequence[str],
    dataset_dims: Sequence[str],
    grid_tables: set[str],
    dialect: str | None,
) -> list[str]:
    """Grid dimensions present in a SQL result, including aliased or derived dims."""
    dim_set = set(dataset_dims)
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
        traced = _select_dim_deps(tree, dim_set, {t.lower() for t in grid_tables}, {})
    except sqlglot.errors.ParseError:
        traced = {d: frozenset({d}) for d in dataset_dims}

    matched: list[tuple[str, frozenset[str]]] = []
    for col in result_columns:
        deps = _lookup_case(traced, col)
        if deps is not None:
            matched.append((col, deps))

    direct = {col for col, _ in matched if col in dim_set}
    dims = [col for col, deps in matched if col in direct or not (deps & direct)]
    # A 1D series whose dim is only derived/renamed (e.g. monthly mean
    # renaming time to month) is a table rather than a spatial/multi-dim grid.
    if len(dim_set) >= 2 and len(dims) < 2 and not direct:
        return []
    return dims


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

    def to_dataset_sql(self, sql: str):
        """Execute a pre-compiled SQL statement and return a gridded ``xr.Dataset``,
        or None when the result keeps none of the dataset's dims."""
        duckdb = self.sql_engine == "duckdb"
        if duckdb:
            from xarray_sql import to_dataset
            result = self._ctx._connection.sql(sql)
            columns = list(result.columns)
        else:
            result = self._ctx.sql(sql)
            columns = list(result.schema().names)
        # Keep dataset dims present in the result as well as columns derived
        # from or aliasing a replaced dataset dim (e.g. CAST(time AS DATE) AS
        # date, or time AS timestamp). Multiple data vars need dims passed
        # explicitly, while dropped bounds/projected dims must be omitted.
        dims = _result_dims(
            sql, columns, list(self._dataset.dims), set(self._registered_tables), self.dialect
        )
        if not dims:
            # Nothing left to grid on (e.g. a monthly mean renaming time to
            # month, or a single aggregate): the result is a table, so let
            # callers fall back to the long-form frame.
            return None
        ds = to_dataset(result, dims=dims) if duckdb else result.to_dataset(dims=dims)
        # Coordinates come in the order the rows did, which a GROUP BY leaves
        # arbitrary, and a grid with unsorted coordinates plots and slices wrong
        return ds.sortby([d for d in dims if d in ds.coords])

    def to_dataset(self, table, **query):
        """Return the query result as a gridded ``xr.Dataset``, or None when
        the result keeps none of the dataset's dims.

        Uses xarray-sql's ``to_dataset``, which is lazy and keeps the data
        gridded, so a gridded source is never materialized as long-form.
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
