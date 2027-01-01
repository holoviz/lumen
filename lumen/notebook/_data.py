"""An Answer's data: as frames, files and a compiled function, and as code that rebuilds it."""
from __future__ import annotations

import inspect
import sys
import warnings

from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

import pandas as pd
import sqlglot

from sqlglot import exp

from ..config import config
from ..pipeline import Pipeline
from ..sources import Source
from ..sources.data import input_kinds, joins_grids
from ..sources.duckdb import DuckDBSource
from ..sources.xarray_sql import XArraySQLSource
from ..transforms.sql import SQLLimit
from ..util import as_pandas, in_kernel as _in_kernel, is_geodataframe
from ..views import View
from ._grid import Grid
from .export import (
    _table_files, _write_table_files, format_output, make_preamble,
)


def _literal(node: exp.Expression | None) -> exp.Expression | None:
    """The literal a value is, inside a cast such as DATE '2024-01-01' too, or None."""
    inner = node.this if isinstance(node, exp.Cast) else node
    if isinstance(inner, exp.Literal) or (isinstance(inner, exp.Neg) and isinstance(inner.this, exp.Literal)):
        return inner
    return None


def _literals(node: exp.Expression) -> tuple[str, Any] | None:
    """
    What a comparison compares its column with, as (kind, values): one
    value, a BETWEEN pair or an IN list. None when that is not literals.
    """
    if isinstance(node, exp.In):
        literals = [_literal(e) for e in node.expressions]
        return None if not literals or None in literals else ("in", tuple(e.to_py() for e in literals))
    if isinstance(node, exp.Between):
        low, high = _literal(node.args["low"]), _literal(node.args["high"])
        return None if low is None or high is None else ("between", (low.to_py(), high.to_py()))
    literal = _literal(node.expression)
    return None if literal is None else ("value", literal.to_py())


def _parameterize(node: exp.Expression, kind: str, name: str) -> None:
    """Put the named parameter where the comparison had its literals."""
    if kind == "in":
        # One list parameter, whatever the number of values asked for later
        node.replace(exp.func("list_contains", exp.Placeholder(this=name), node.this.copy(), dialect="duckdb"))
    elif kind == "between":
        _literal(node.args["low"]).replace(exp.Placeholder(this=f"{name}_low"))
        _literal(node.args["high"]).replace(exp.Placeholder(this=f"{name}_high"))
    else:
        _literal(node.expression).replace(exp.Placeholder(this=name))


def _binder(kind: str, name: str) -> Callable[[Any], dict[str, Any]]:
    """How an argument's value becomes the query's parameters."""
    if kind == "between":
        return lambda value: {f"{name}_low": value[0], f"{name}_high": value[1]}
    if kind == "in":
        return lambda value: {name: list(value)}
    return lambda value: {name: value}


def _read_kinds(source: Source | None, sql: str | None) -> set[str]:
    """The libraries of the tables a query read, as lumen.read recorded them."""
    kinds = input_kinds(source) if source is not None else {}
    if None in kinds or not kinds:
        return {kinds.get(None, "pandas")}
    read = set(kinds)
    if sql:
        with suppress(sqlglot.errors.ParseError):
            read &= {table.name for table in sqlglot.parse_one(sql, read="duckdb").find_all(sqlglot.exp.Table)}
    return {kinds[table] for table in (read or kinds)}


def _as_input_type(df: pd.DataFrame, kinds: set[str]) -> Any:
    """A result in the library its input came in: polars, pyarrow or pandas."""
    # Input of that type means its library is already imported
    if kinds == {"polars"}:
        return sys.modules["polars"].from_pandas(df)
    if kinds == {"pyarrow"}:
        return sys.modules["pyarrow"].Table.from_pandas(df, preserve_index=False)
    return df


class DataMixin:
    """The data of an Answer, and code and files that rebuild it without an LLM."""

    @property
    def gdf(self) -> Any:
        """
        The answer's data as a GeoDataFrame with its CRS, or None when it has
        no geometry. Warns once when the geometry has no CRS but its
        coordinates look like longitude and latitude.
        """
        data = None if self.pipeline is None else self.pipeline.data
        if not is_geodataframe(data):
            return None
        if data.crs is None and not self._crs_warned and len(data):
            west, south, east, north = data.total_bounds
            if -180 <= west <= east <= 360 and -90 <= south <= north <= 90:
                warnings.warn(
                    "This geometry has no CRS but looks like longitude and latitude. "
                    "Set it with answer.gdf.set_crs('EPSG:4326') if so.", stacklevel=2,
                )
                self._crs_warned = True
        return data

    @property
    def ds(self) -> Any:
        """
        The answer's data as an xarray Dataset, for an answer about a grid,
        or None otherwise. A grid includes the time axis even when SQL
        derived it, for example by grouping observations by day.
        """
        if self.pipeline is None or not isinstance(self.pipeline.source, XArraySQLSource):
            return None
        if self.truncated_at is not None:
            return None
        if (grid := Grid.from_pipeline(self.pipeline)) is not None:
            return grid.dataset() if grid.complete() else None
        return self.pipeline.get_dataset()

    @property
    def data(self) -> Any:
        """
        The answer's data in the type it was asked with: polars or pyarrow
        for polars or pyarrow input, the GeoDataFrame of gdf for GeoPandas
        input and the Dataset of ds for xarray input, pandas otherwise.
        When the query read tables of different types, pandas.
        """
        if self.pipeline is None:
            return None
        kinds = self._input_kinds()
        if kinds == {"xarray"} and (ds := self.ds) is not None:
            return ds
        if kinds == {"geopandas"} and (gdf := self.gdf) is not None:
            return gdf
        if kinds in ({"polars"}, {"pyarrow"}):
            return self._fetch_as(*kinds)
        return as_pandas(self.pipeline.data)

    def _fetch_as(self, backend: str) -> Any:
        """
        The pipeline's data read in polars or pyarrow by DuckDB itself, with
        no pandas stop on the way. The query runs on its own, so the shared
        source is never changed and nothing watches it afterwards.
        """
        pipeline = self.pipeline
        source = pipeline.source
        if not isinstance(source, DuckDBSource) or pipeline.filters or pipeline.transforms:
            # Filters and Python transforms only run through the Pipeline, so convert its pandas data
            df = as_pandas(pipeline.data)
            if backend == "polars":
                return sys.modules["polars"].from_pandas(df)
            return sys.modules["pyarrow"].Table.from_pandas(df, preserve_index=False)
        sql = source.get_sql_expr(pipeline.table)
        for transform in pipeline.sql_transforms:
            sql = transform.apply(sql)
        return source.fetch(sql, source.table_params.get(pipeline.table), backend=backend)

    def compile(self, params: list[str] | None = None) -> Callable[..., Any]:
        """
        The answer's query as a function that runs without an LLM.

        Each name in params is a column the query compares with values,
        e.g. ``year = 2008``, ``year BETWEEN 2008 AND 2009`` or
        ``island IN ('Biscoe', 'Dream')``; it becomes a keyword argument
        that defaults to those values, a pair for BETWEEN and a list for
        IN. ``f()`` gives this answer's data and ``f(year=2009)`` the same
        query for 2009, in the type the question was asked with. Values
        are bound as query parameters, never written into the SQL.
        """
        if not self.sql or self._sql_failed or self.source is None:
            raise ValueError("This answer has no query that worked to compile.")
        # The query can read tables an earlier step made, which only the
        # pipeline's source holds
        source = self.source if self.pipeline is None else self.pipeline.source
        if not isinstance(source, DuckDBSource):
            # DuckDB named parameters only; other engines bind differently
            raise ValueError("compile needs a DuckDB source, such as one from lumen.read.")
        try:
            tree = sqlglot.parse_one(self.sql, read="duckdb")
        except sqlglot.errors.ParseError as e:
            raise ValueError(f"The answer's query could not be parsed for compile: {e}") from e
        defaults: dict[str, Any] = {}
        binders: dict[str, Callable[[Any], dict[str, Any]]] = {}
        for i, name in enumerate(params or []):
            nodes = [
                node for node in tree.find_all(exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.In, exp.Between)
                if isinstance(node.this, exp.Column) and node.this.name == name
            ]
            values = {_literals(node) for node in nodes} - {None}
            if not values:
                compared = sorted({
                    node.this.name for node in tree.find_all(exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.In, exp.Between)
                    if isinstance(node.this, exp.Column) and _literals(node) is not None
                })
                raise ValueError(f"The query compares no column {name!r} with a value. It compares: {', '.join(compared) or 'none'}.")
            if len(values) > 1:
                raise ValueError(f"The query compares {name!r} with different values in different places, so one argument cannot stand for them.")
            (kind, default), = values
            defaults[name] = {"in": list, "between": tuple}.get(kind, lambda value: value)(default)
            # Columns can have names a parameter cannot, e.g. with spaces
            for node in nodes:
                _parameterize(node, kind, f"p{i}")
            binders[name] = _binder(kind, f"p{i}")
        # Without parameters the query runs as written, untouched by sqlglot
        sql = tree.sql("duckdb") if params else self.sql
        from .answer import _settings

        if _settings["max_rows"] is not None:
            # The same row cap as the answer's own data
            sql = SQLLimit(limit=_settings["max_rows"], write="duckdb").apply(sql)
        kinds = self._input_kinds()

        def run(**kwargs: Any) -> Any:
            unknown = set(kwargs) - set(defaults)
            if unknown:
                raise TypeError(f"Unknown arguments {sorted(unknown)}; this query takes {sorted(defaults)}.")
            bound: dict[str, Any] = {}
            for name, value in {**defaults, **kwargs}.items():
                bound.update(binders[name](value))
            return _as_input_type(source.execute(sql, bound), kinds)

        if all(name.isidentifier() for name in defaults):
            # A column such as "body mass" can still be passed with **{...}
            run.__signature__ = inspect.Signature([
                inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=value) for name, value in defaults.items()
            ])
        run.__doc__ = f"{self.question}\n\n{sql}"
        run.sql = sql
        return run

    def _input_kinds(self) -> set[str]:
        """The libraries of the tables this answer's query read."""
        return _read_kinds(self.source, self.sql)

    def to_file(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """
        Write the answer's data to a file, in the format its extension names:
        ``.parquet`` (GeoParquet when the data has geometry), ``.geojson``,
        ``.gpkg`` and ``.csv`` for tables, ``.zarr`` and ``.nc`` for grids.
        Raises FileExistsError for a path that exists unless ``overwrite``
        is set, and warns when the data was cut at ``max_rows``. Returns
        the path.
        """
        path = Path(path)
        suffix = path.suffix.lower()
        if path.exists() and not overwrite:
            raise FileExistsError(f"{path} exists. Pass overwrite=True to replace it.")
        if self.truncated_at is not None:
            warnings.warn(
                f"The answer's data stops at the first {self.truncated_at:,} rows, so the file holds only those. "
                "Raise it with lumen.notebook.configure(max_rows=...).",
                stacklevel=2,
            )
        if suffix in (".zarr", ".nc"):
            ds = self.ds
            if ds is None:
                raise ValueError(f"{suffix} files hold grids, and this answer is a table. Use .parquet or .csv.")
            if suffix == ".zarr":
                # Consolidated metadata is not part of the Zarr 3 format
                ds.to_zarr(path, mode="w", consolidated=False)
            else:
                ds.to_netcdf(path)
            return path
        if self.pipeline is None:
            raise ValueError("This answer has no data to write.")
        gdf = self.gdf
        data = gdf if gdf is not None else as_pandas(self.pipeline.data)
        if suffix == ".parquet":
            data.to_parquet(path)
        elif suffix in (".geojson", ".gpkg"):
            if gdf is None:
                raise ValueError(f"{suffix} files hold geometry, and this answer has none. Use .parquet or .csv.")
            gdf.to_file(path, driver="GeoJSON" if suffix == ".geojson" else "GPKG")
        elif suffix == ".csv":
            data.to_csv(path, index=False)
        else:
            raise ValueError(f"Cannot write {suffix!r} files. Use .parquet, .geojson, .gpkg, .csv, .zarr or .nc.")
        return path

    def export(self, directory: str | Path) -> Path:
        """
        Write this answer as a script that reruns it without an LLM.

        Writes ``answer.py`` and, for data held in memory, one Parquet file
        per table under ``data/``, so the script stays small however large
        the data is. Returns the path of the script.
        """
        component = self._rebuilt()
        if component is None:
            raise ValueError("This answer has no chart or data to export.")
        with config.param.update(serializer="csv"):
            spec = component.to_spec()
        files = _table_files(spec)
        cell, extension = format_output(
            component, spec=spec,
            load_spec='yaml.safe_load(yaml_spec.replace("$LUMEN_DATA", str(Path(__file__).parent / "data")))',
        )
        if cell is None:
            raise ValueError(
                "This answer's spec holds values that cannot be written as plain YAML, "
                "so it cannot be exported as a script."
            )
        # Nothing is written until the script is known, so a refused export leaves a previous one intact
        directory = Path(directory)
        _write_table_files(files, directory / "data")
        (preamble,) = make_preamble("from pathlib import Path\n", extensions=[extension] if extension else [])
        script = directory / "answer.py"
        script.write_text(f"{preamble.source}\n\n{cell.source}\n")
        return script

    def _rebuilt(self) -> View | Pipeline | None:
        """The chart, or else the data, that code and export rebuild."""
        if joins_grids(self.source) or joins_grids(self.pipeline and self.pipeline.source):
            raise ValueError(
                "This answer's data joins xarray data into DuckDB, and those tables live only "
                "in memory, so they cannot be rebuilt from a spec. Read the xarray data on its "
                "own for answer.code and answer.export."
            )
        if (
            self.view is not None and self.pipeline is not None and self.view.pipeline is not self.pipeline
            and isinstance(self.pipeline.source, XArraySQLSource)
        ):
            # In-memory xarray sources have no URI to reopen. Export only the result rows.
            source = DuckDBSource.from_df({"grid": self.view.pipeline.data})
            pipeline = Pipeline(source=source, table="grid")
            settings = {k: v for k, v in self.view.to_spec().items() if k not in ("pipeline", "type")}
            return type(self.view)(pipeline=pipeline, **settings)
        return self.view if self.view is not None else self.pipeline

    @property
    def code(self) -> str:
        """
        Python that rebuilds the chart, or else the data, with Lumen alone.

        No LLM is called. In-memory data is embedded in the spec, so the
        code runs anywhere Lumen is installed; for a large table use
        ``export``, which keeps the data in Parquet files beside a small
        script. File-based sources keep their absolute paths. Source specs
        go in as they are, so a database URI or initializer holding a
        password ends up in the code.
        """
        component = self._rebuilt()
        if component is None:
            return ""
        cell, extension = format_output(component)
        if cell is None:
            return ""
        (preamble,) = make_preamble("", extensions=[extension] if extension else [])
        return f"{preamble.source}\n\n{cell.source}"

    def to_cell(self) -> None:
        """Put answer.code into a new cell below this one, in Jupyter."""
        code = self.code
        if not code:
            raise ValueError("This answer has no chart or data to turn into code.")
        if not _in_kernel():
            raise RuntimeError("to_cell needs a Jupyter kernel. answer.code holds the code as a string.")
        # IPython is present, since this runs in a kernel
        from IPython import get_ipython
        get_ipython().set_next_input(code, replace=False)
