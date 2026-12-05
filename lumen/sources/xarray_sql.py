"""
XArraySQLSource -- SQL-backed xarray source for Lumen.

Uses xarray-sql to provide SQL query capabilities over N-dimensional
xarray datasets, on Apache DataFusion or DuckDB. Each data variable in
the dataset is exposed as a separate SQL table with coordinate columns.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
import param

from ..transforms.sql import SQLFilter
from ..util import try_import_xarray
from .base import BaseSQLSource, cached
from .duckdb import DuckDBSource


@dataclass(frozen=True)
class CoordinateAxis:
    """Bounds and optional regular spacing of a 1D coordinate axis.

    Numeric axes store finite floats; datetime axes store integer
    microseconds since the Unix epoch.
    """

    low: float | int
    high: float | int
    step: float | int | None = None
    kind: Literal["number", "datetime"] = "number"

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

    def get_schema(self, table=None, limit=None, shuffle=False):
        # DataFusion supports neither TABLESAMPLE nor ORDER BY RAND(),
        # so force shuffle=False to make the parent use SQLLimit instead.
        schema = super().get_schema(table, limit, shuffle=False)
        if table is None:
            for tname, tschema in schema.items():
                self._annotate_dimensions(tname, tschema)
        else:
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

    def to_dataset(self, table, **query):
        """Return the query result as a gridded ``xr.Dataset``.

        Uses xarray-sql's ``to_dataset``, which is lazy and keeps the data
        gridded, so a gridded source is never materialized as long-form.
        """
        sql = self._build_sql(table, **query)
        duckdb = self.sql_engine == "duckdb"
        if duckdb:
            from xarray_sql import to_dataset
            result = self._ctx._connection.sql(sql)
            names = set(result.columns)
        else:
            result = self._ctx.sql(sql)
            names = set(result.schema().names)
        # Pass only the dims the result actually has a column for. Multiple
        # data vars need dims passed explicitly (the FROM clause is
        # ambiguous), but a bounds dim (e.g. nbnds) or a projecting/
        # aggregating sql_transform can leave a dataset dim out of the
        # result, and to_dataset(dims=...) errors on a dim it can't find.
        dims = [d for d in self._dataset.dims if d in names]
        ds = to_dataset(result, dims=dims) if duckdb else result.to_dataset(dims=dims)
        # Coordinates come in the order the rows did, which a GROUP BY leaves
        # arbitrary, and a grid with unsorted coordinates plots and slices wrong
        return ds.sortby([d for d in dims if d in ds.coords])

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
        if self._dataset is None or table not in self._dataset.data_vars:
            # A table derived by a query, e.g. a follow-up's result, has no variable of its own
            return {}
        var = self._dataset[table]
        units = {dim: self._dataset.coords[dim].attrs.get("units") for dim in var.dims if dim in self._dataset.coords}
        units[table] = var.attrs.get("units")
        return {column: unit for column, unit in units.items() if unit}

    def column_coordinates(self, table: str) -> dict[str, CoordinateAxis]:
        """Bounds and regular grid spacing (when proven) of a table's 1D dimension coordinates."""
        if self._dataset is None or table not in self._dataset.data_vars:
            return {}
        ds = self._dataset
        var = ds[table]
        coordinates: dict[str, CoordinateAxis] = {}
        for dim in var.dims:
            if dim not in ds.coords:
                continue
            coord = ds.coords[dim]
            if coord.ndim != 1 or coord.size == 0 or coord.chunks is not None:
                continue
            if _calendar(coord) not in (None, "standard", "gregorian", "proleptic_gregorian"):
                continue
            arr = np.asarray(coord.values)
            if np.issubdtype(arr.dtype, np.datetime64):
                if np.isnat(arr).any():
                    continue
                ints = arr.astype("datetime64[us]").astype("int64")
                low_us, high_us = int(ints.min()), int(ints.max())
                step_us: int | None = None
                if ints.size >= 3:
                    diffs = np.diff(ints)
                    if ((diffs > 0).all() or (diffs < 0).all()) and (diffs == diffs[0]).all():
                        step_us = int(abs(diffs[0]))
                coordinates[dim] = CoordinateAxis(
                    low=low_us, high=high_us, step=step_us, kind="datetime"
                )
            elif arr.dtype.kind in "fiu":
                farr = arr.astype("float64")
                if not np.isfinite(farr).all():
                    continue
                low_f, high_f = float(farr.min()), float(farr.max())
                step_f: float | None = None
                if farr.size >= 3:
                    diffs = np.diff(farr)
                    if (diffs > 0).all() or (diffs < 0).all():
                        rtol = 1e-4 if arr.dtype == np.float32 else 1e-6
                        signed_step = (farr[-1] - farr[0]) / (farr.size - 1)
                        step_mag = float(abs(signed_step))
                        expected = farr[0] + np.arange(farr.size) * signed_step
                        if (
                            step_mag > 0
                            and np.allclose(diffs, signed_step, rtol=rtol, atol=0.0)
                            and float(np.max(np.abs(farr - expected))) <= max(rtol * step_mag, 1e-9)
                        ):
                            step_f = step_mag
                coordinates[dim] = CoordinateAxis(
                    low=low_f, high=high_f, step=step_f, kind="number"
                )
        return coordinates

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
