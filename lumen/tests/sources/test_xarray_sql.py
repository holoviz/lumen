"""
Tests for XArraySQLSource -- SQL-backed xarray source via DataFusion.

Tests cover:
- Construction from dataset, file path, and Zarr store
- SQL query execution via DataFusion
- Table listing, schema, and metadata generation
- Lumen integration (get, get_sql_expr, normalize_table)
- Serialization (to_spec / from_spec)
- Async operations
- Edge cases and error handling
"""

import warnings

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

xr = pytest.importorskip("xarray")
pytest.importorskip("xarray_sql")

from lumen.sources.duckdb import DuckDBSource
from lumen.sources.xarray_sql import XArraySQLSource
from lumen.transforms.sql import SQLColumns

# ---- Fixtures ----

@pytest.fixture
def synthetic_dataset():
    """
    Synthetic 3D dataset with known values for deterministic testing.
    Dimensions: time(10) x lat(5) x lon(4)
    Variables: temperature, pressure
    """
    times = pd.date_range("2020-01-01", periods=10, freq="D")
    lats = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    lons = np.array([100.0, 110.0, 120.0, 130.0])

    rng = np.random.default_rng(42)
    temp = rng.uniform(250, 310, (10, 5, 4))
    pressure = rng.uniform(950, 1050, (10, 5, 4))

    return xr.Dataset(
        {
            "temperature": (["time", "lat", "lon"], temp, {
                "units": "K",
                "long_name": "Air Temperature",
            }),
            "pressure": (["time", "lat", "lon"], pressure, {
                "units": "hPa",
                "long_name": "Surface Pressure",
            }),
        },
        coords={
            "time": times,
            "lat": ("lat", lats, {"units": "degrees_north"}),
            "lon": ("lon", lons, {"units": "degrees_east"}),
        },
        attrs={
            "title": "Synthetic Test Dataset",
            "source": "lumen-xarray tests",
        },
    )


@pytest.fixture
def bounds_dataset():
    """
    CF-compliant dataset where a bounds variable spans only a subset of dims.

    Models the common NOAA/CF pattern (time_bnds, climatology_bounds, lat_bnds):
    `climatology_bounds` has dims (time, nbnds) only, while the data variable
    `air` carries the full (time, lat, lon) grid. Reproduces gh-1885.
    """
    times = pd.date_range("2020-01-01", periods=10, freq="D")
    lats = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    lons = np.array([100.0, 110.0, 120.0, 130.0])

    rng = np.random.default_rng(42)
    air = rng.uniform(250, 310, (10, 5, 4))
    bounds = np.stack(
        [np.arange(10, dtype="float64"), np.arange(1, 11, dtype="float64")], axis=1
    )  # (time, nbnds=2)

    return xr.Dataset(
        {
            "air": (["time", "lat", "lon"], air, {"units": "K"}),
            "climatology_bounds": (["time", "nbnds"], bounds),
        },
        coords={
            "time": times,
            "lat": ("lat", lats, {"units": "degrees_north"}),
            "lon": ("lon", lons, {"units": "degrees_east"}),
        },
        attrs={"title": "Synthetic CF Dataset with bounds"},
    )


@pytest.fixture
def nc_file(synthetic_dataset, tmp_path):
    """Write synthetic dataset to a temporary NetCDF file."""
    pytest.importorskip("netCDF4")
    path = tmp_path / "test_data.nc"
    synthetic_dataset.to_netcdf(path)
    return str(path)


@pytest.fixture
def bounds_nc_file(bounds_dataset, tmp_path):
    """Write the CF bounds dataset to a temporary NetCDF file."""
    pytest.importorskip("netCDF4")
    path = tmp_path / "test_bounds.nc"
    bounds_dataset.to_netcdf(path)
    return str(path)


@pytest.fixture
def zarr_path(synthetic_dataset, tmp_path):
    """Write synthetic dataset to a temporary Zarr store."""
    zarr = pytest.importorskip("zarr")  # noqa: F841
    path = tmp_path / "test_data.zarr"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        synthetic_dataset.to_zarr(path)
    return str(path)


# ---- Construction ----

class TestConstruction:

    def test_from_dataset(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        assert source.get_tables() == ["pressure", "temperature"]

    def test_bounds_variable_loads(self, bounds_dataset):
        # gh-1885: a bounds variable (time, nbnds) must not crash _initialize
        # with "chunks keys (...) not found in data dimensions".
        source = XArraySQLSource(_dataset=bounds_dataset)
        assert "climatology_bounds" in source.get_tables()
        assert "air" in source.get_tables()

    def test_from_netcdf(self, nc_file):
        source = XArraySQLSource(uri=nc_file)
        assert "temperature" in source.get_tables()
        assert "pressure" in source.get_tables()

    def test_from_zarr(self, zarr_path):
        source = XArraySQLSource(uri=zarr_path, engine="zarr")
        assert "temperature" in source.get_tables()

    def test_auto_engine_detection(self, nc_file):
        source = XArraySQLSource(uri=nc_file)
        assert source.dataset is not None

    def test_variable_filtering(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset, variables=["temperature"])
        assert source.get_tables() == ["temperature"]

    def test_invalid_variable_raises(self, synthetic_dataset):
        with pytest.raises(ValueError, match="not found"):
            XArraySQLSource(_dataset=synthetic_dataset, variables=["nonexistent"])

    def test_no_uri_no_dataset_raises(self):
        with pytest.raises(ValueError, match="Either 'uri' or '_dataset'"):
            XArraySQLSource()

    def test_dialect(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        assert source.dialect is None

    def test_from_dataset_classmethod(self, synthetic_dataset):
        source = XArraySQLSource.from_dataset(synthetic_dataset)
        assert source.get_tables() == ["pressure", "temperature"]
        df = source.execute("SELECT * FROM temperature LIMIT 3")
        assert len(df) == 3

    def test_supports_sql(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        assert source._supports_sql is True

    def test_source_type(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        assert source.source_type == "xarray"

    def test_engine_detection_all_formats(self):
        assert XArraySQLSource._detect_engine("/data/file.nc") == "netcdf4"
        assert XArraySQLSource._detect_engine("/data/file.nc4") == "netcdf4"
        assert XArraySQLSource._detect_engine("/data/file.zarr") == "zarr"
        assert XArraySQLSource._detect_engine("/data/file.grib") == "cfgrib"
        assert XArraySQLSource._detect_engine("/data/file.grib2") == "cfgrib"
        assert XArraySQLSource._detect_engine("/data/file.grb") == "cfgrib"
        assert XArraySQLSource._detect_engine("/data/file.h5") is None
        assert XArraySQLSource._detect_engine("/data/file.txt") is None

    def test_from_grib(self):
        """GRIB file I/O via cfgrib engine."""
        pytest.importorskip("cfgrib")
        grib_path = Path(xr.__file__).parent / "tests" / "data" / "example.grib"
        if not grib_path.exists():
            pytest.skip("xarray example.grib not found")
        source = XArraySQLSource(uri=str(grib_path), engine="cfgrib")
        tables = source.get_tables()
        assert "z" in tables
        assert "t" in tables

        df = source.execute("SELECT * FROM z LIMIT 5")
        assert len(df) == 5
        assert "z" in df.columns
        assert "latitude" in df.columns
        assert "longitude" in df.columns


# ---- Bounds variables (CF subset-dim regression, gh-1885) ----

class TestBoundsVariables:

    def test_query_bounds_variable(self, bounds_dataset):
        source = XArraySQLSource(_dataset=bounds_dataset)
        df = source.execute("SELECT * FROM climatology_bounds")
        # nbnds is a bare dimension (no coordinate), so 10 time x 2 nbnds rows.
        assert len(df) == 20
        assert "climatology_bounds" in df.columns
        assert "time" in df.columns

    def test_query_full_dim_variable_still_works(self, bounds_dataset):
        # The primary data var keeps its full grid alongside the bounds var.
        source = XArraySQLSource(_dataset=bounds_dataset)
        df = source.execute("SELECT COUNT(*) as cnt FROM air")
        assert df["cnt"].iloc[0] == 10 * 5 * 4

    def test_schema_bounds_variable(self, bounds_dataset):
        source = XArraySQLSource(_dataset=bounds_dataset)
        schema = source.get_schema("climatology_bounds")
        assert "climatology_bounds" in schema
        assert "time" in schema
        assert "__len__" in schema

    def test_bounds_from_netcdf(self, bounds_nc_file):
        # Exercises the real _load_dataset + engine path, closest to gh-1885.
        source = XArraySQLSource(uri=bounds_nc_file)
        assert "climatology_bounds" in source.get_tables()
        assert "air" in source.get_tables()

    def test_bounds_with_user_chunks(self, bounds_dataset):
        # A user-supplied chunks dict naming a dim some var lacks must also be
        # filtered per variable (covers the dict branch of _resolve_chunks).
        source = XArraySQLSource(_dataset=bounds_dataset, chunks={"time": 5, "lat": 5})
        assert "climatology_bounds" in source.get_tables()
        df = source.execute("SELECT * FROM climatology_bounds LIMIT 3")
        assert len(df) == 3

    def test_bounds_dask_backed(self, bounds_dataset):
        # Large CF files are opened lazily; the dask branch of _resolve_chunks
        # builds the spec from dataset.chunks, which still spans every dim.
        pytest.importorskip("dask")
        source = XArraySQLSource(_dataset=bounds_dataset.chunk({"time": 5}))
        assert "climatology_bounds" in source.get_tables()
        assert "air" in source.get_tables()
        assert source.execute("SELECT COUNT(*) as cnt FROM air")["cnt"].iloc[0] == 10 * 5 * 4


# ---- SQL Execution ----

class TestSQLExecution:

    @pytest.mark.parametrize("sql_engine", ["datafusion", "duckdb"])
    def test_variables_with_different_dask_chunks(self, synthetic_dataset, sql_engine):
        pytest.importorskip("dask")
        dataset = synthetic_dataset.chunk({"time": 2})
        dataset["pressure"] = synthetic_dataset["pressure"].chunk({"time": 5})

        source = XArraySQLSource.from_dataset(dataset, sql_engine=sql_engine)

        for name in ("temperature", "pressure"):
            result = source.execute(
                f"SELECT {name} FROM {name} WHERE lat = 30 AND lon = 110 ORDER BY time"
            )
            expected = synthetic_dataset[name].sel(lat=30, lon=110)
            np.testing.assert_allclose(result[name], expected)

    def test_select_all(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        df = source.execute("SELECT * FROM temperature LIMIT 5")
        assert len(df) == 5
        assert "temperature" in df.columns
        assert "lat" in df.columns
        assert "lon" in df.columns
        assert "time" in df.columns

    @pytest.mark.parametrize("backend", [None, "pandas", "polars", "pyarrow"])
    def test_fetch_backends(self, synthetic_dataset, backend):
        """DataFusion is arrow native, so fetch skips the to_pandas in execute."""
        if backend not in (None, "pandas"):
            pytest.importorskip(backend)
        import narwhals.stable.v2 as nw

        from lumen.util import as_pandas

        source = XArraySQLSource(_dataset=synthetic_dataset, dataframe_backend=backend)
        query = "SELECT lat, lon, temperature FROM temperature ORDER BY lat, lon LIMIT 5"
        fetched = source.fetch(query)

        if backend in (None, "pandas"):
            assert isinstance(fetched, pd.DataFrame)
        else:
            assert nw.from_native(fetched).implementation.name.lower() == backend
        # execute stays pandas whatever the backend, so the schema and
        # metadata queries keep reading it the way they always have.
        assert isinstance(source.execute(query), pd.DataFrame)
        pd.testing.assert_frame_equal(as_pandas(fetched), source.execute(query))

    def test_select_columns(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        df = source.execute("SELECT lat, lon, temperature FROM temperature LIMIT 3")
        assert list(df.columns) == ["lat", "lon", "temperature"]
        assert len(df) == 3

    def test_where_filter(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        df = source.execute("SELECT * FROM temperature WHERE lat > 30")
        assert all(df["lat"] > 30)
        assert len(df) > 0

    def test_aggregation(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        df = source.execute("SELECT AVG(temperature) as avg_temp FROM temperature")
        assert len(df) == 1
        assert "avg_temp" in df.columns
        assert 250 < df["avg_temp"].iloc[0] < 310

    def test_group_by(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        df = source.execute(
            "SELECT lat, AVG(temperature) as avg_temp FROM temperature GROUP BY lat ORDER BY lat"
        )
        assert len(df) == 5  # 5 lat values
        assert df["lat"].is_monotonic_increasing

    def test_count(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        df = source.execute("SELECT COUNT(*) as cnt FROM temperature")
        assert df["cnt"].iloc[0] == 10 * 5 * 4  # time * lat * lon = 200

    def test_multiple_conditions(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        df = source.execute(
            "SELECT * FROM temperature WHERE lat >= 20 AND lat <= 40 AND lon > 110"
        )
        assert all(df["lat"] >= 20)
        assert all(df["lat"] <= 40)
        assert all(df["lon"] > 110)

    def test_order_by(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        df = source.execute(
            "SELECT lat, temperature FROM temperature ORDER BY temperature DESC LIMIT 10"
        )
        assert df["temperature"].is_monotonic_decreasing

    def test_cross_table_independence(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        df_t = source.execute("SELECT COUNT(*) as cnt FROM temperature")
        df_p = source.execute("SELECT COUNT(*) as cnt FROM pressure")
        assert df_t["cnt"].iloc[0] == df_p["cnt"].iloc[0]


# ---- Schema & Metadata ----

class TestSchemaMetadata:

    def test_get_schema_single_table(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        schema = source.get_schema("temperature")
        assert "temperature" in schema
        assert "lat" in schema
        assert "lon" in schema
        assert "time" in schema
        assert "__len__" in schema

    def test_get_schema_all_tables(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        schemas = source.get_schema()
        assert "temperature" in schemas
        assert "pressure" in schemas

    def test_schema_has_types(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        schema = source.get_schema("temperature")
        assert "type" in schema["temperature"]
        assert "type" in schema["lat"]

    def test_schema_has_minmax(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        schema = source.get_schema("temperature")
        assert "inclusiveMinimum" in schema.get("lat", {}) or "inclusiveMinimum" in schema.get("temperature", {})

    def test_get_schema_flags_coordinate_dimensions(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        schema = source.get_schema("temperature")
        # Coordinate dimensions are flagged so filter UIs can surface them.
        assert schema["time"].get("dimension") is True
        assert schema["lat"].get("dimension") is True
        assert schema["lon"].get("dimension") is True
        # The data variable itself is not a dimension.
        assert "dimension" not in schema["temperature"]
        # The flag must not leak onto the bookkeeping key.
        assert schema["__len__"] == int(synthetic_dataset["temperature"].size)

    def test_get_schema_all_tables_flags_dimensions(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        schemas = source.get_schema()
        for table in ("temperature", "pressure"):
            assert schemas[table]["lat"].get("dimension") is True
            assert "dimension" not in schemas[table][table]

    def test_get_schema_flags_dimensions_on_derived_table(self, synthetic_dataset):
        # Explorations query a derived slug table, not the raw data variable.
        # Coordinate dimensions must still be flagged there.
        source = XArraySQLSource(_dataset=synthetic_dataset)
        derived = source.create_sql_expr_source(
            {"derived_slug": "SELECT * FROM temperature"}
        )
        schema = derived.get_schema("derived_slug")
        assert schema["lat"].get("dimension") is True
        assert schema["lon"].get("dimension") is True
        assert schema["time"].get("dimension") is True
        assert "dimension" not in schema["temperature"]

    def test_get_schema_with_limit(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        schema = source.get_schema("temperature", limit=5)
        assert "__len__" in schema

    def test_get_schema_with_shuffle(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        schema = source.get_schema("temperature", shuffle=True)
        assert "temperature" in schema

    def test_get_metadata(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        meta = source.get_metadata("temperature")
        assert "description" in meta
        assert "columns" in meta
        assert "rows" in meta
        assert meta["rows"] == 10 * 5 * 4  # time * lat * lon

    def test_metadata_has_descriptions(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        meta = source.get_metadata("temperature")
        assert "Air Temperature" in meta["description"]
        cols = meta["columns"]
        assert cols["temperature"]["description"] == "Air Temperature [K]"
        assert cols["lat"]["data_type"] == "float64"

    def test_column_descriptions_carry_cf_units_and_standard_names(self):
        ds = xr.Dataset(
            {"air": (["lat"], [280.0, 290.0], {"long_name": "Air", "units": "degK", "standard_name": "air_temperature"})},
            coords={"lat": ("lat", [10.0, 20.0], {"long_name": "Latitude", "units": "degrees_north", "standard_name": "latitude"})},
        )
        cols = XArraySQLSource(_dataset=ds).get_metadata("air")["columns"]
        assert cols["air"]["description"] == "Air [degK] (air_temperature)"
        # A standard name that only repeats the long name is left out
        assert cols["lat"]["description"] == "Latitude [degrees_north]"
        assert XArraySQLSource(_dataset=ds).column_units("air") == {"air": "degK", "lat": "degrees_north"}

    def test_a_non_standard_calendar_is_named(self):
        cftime = pytest.importorskip("cftime")
        times = [cftime.DatetimeNoLeap(2000, 1, d) for d in (1, 2)]
        ds = xr.Dataset({"t": (["time"], [1.0, 2.0], {"long_name": "T"})}, coords={"time": times})
        description = XArraySQLSource(_dataset=ds).get_metadata("t")["columns"]["time"]["description"]
        assert "calendar: noleap" in description

    def test_metadata_all_tables(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        meta = source.get_metadata()
        assert "temperature" in meta
        assert "pressure" in meta

    def test_metadata_2d_auxiliary_coords(self):
        """Metadata correctly handles datasets with 2D auxiliary coordinates (RASM-like)."""
        y = np.arange(5)
        x = np.arange(4)
        yy, xx = np.meshgrid(y, x, indexing="ij")
        temperatures = np.random.default_rng(42).standard_normal((3, 5, 4), dtype=np.float32)
        ds = xr.Dataset(
            {"Tair": (["time", "y", "x"], temperatures)},
            coords={
                "time": np.arange(3),
                "y": y,
                "x": x,
                "xc": (["y", "x"], -120.0 + xx * 0.5),
                "yc": (["y", "x"], 50.0 + yy * 0.5),
            },
        )
        ds["Tair"].attrs = {"long_name": "Air Temperature", "units": "K"}
        ds.coords["xc"].attrs = {"long_name": "longitude"}
        ds.coords["yc"].attrs = {"long_name": "latitude"}
        source = XArraySQLSource(_dataset=ds)

        meta = source._get_table_metadata(["Tair"])
        assert "Tair" in meta

        # SQL columns = dims + data var (not 2D auxiliary coords)
        assert set(meta["Tair"]["columns"]) == {"time", "y", "x", "Tair"}
        assert "xc" not in meta["Tair"]["columns"]
        assert "yc" not in meta["Tair"]["columns"]

        # Auxiliary coords noted in description with long_name
        desc = meta["Tair"]["description"]
        assert "auxiliary coords" in desc
        assert "xc [longitude]" in desc
        assert "yc [latitude]" in desc

        # Row count correct
        assert meta["Tair"]["rows"] == 3 * 5 * 4

        # SQL queries still work with dimension coords
        df = source.execute("SELECT * FROM Tair LIMIT 5")
        assert set(df.columns) == {"time", "y", "x", "Tair"}
        assert len(df) == 5


# ---- Lumen Integration (get, get_sql_expr) ----

class TestLumenIntegration:

    def test_get_returns_dataframe(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        df = source.get("temperature")
        assert isinstance(df, pd.DataFrame)
        assert "temperature" in df.columns
        assert len(df) > 0

    def test_get_with_filter(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        df = source.get("temperature", lat=30.0)
        assert all(df["lat"] == 30.0)

    def test_get_sql_expr(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        expr = source.get_sql_expr("temperature")
        assert isinstance(expr, str)
        assert "temperature" in expr.lower()

    def test_get_sql_expr_dict_tables(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        derived = {"avg_temp": "SELECT lat, AVG(temperature) FROM temperature GROUP BY lat"}
        new_source = source.create_sql_expr_source(derived)
        expr = new_source.get_sql_expr("avg_temp")
        assert "AVG" in expr

    def test_get_sql_expr_missing_table_raises(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        derived = {"avg_temp": "SELECT 1"}
        new_source = source.create_sql_expr_source(derived)
        with pytest.raises(KeyError, match="not found"):
            new_source.get_sql_expr("nonexistent")

    def test_get_skips_dunder_keys(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        df = source.get("temperature", __limit__=10)
        assert len(df) > 0

    def test_get_with_list_filter(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        df = source.get("temperature", lat=[10.0, 30.0])
        assert set(df["lat"].unique()) <= {10.0, 30.0}

    def test_get_with_slice_filter(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        df = source.get("temperature", lat=slice(20.0, 40.0))
        assert all(df["lat"] >= 20.0)
        assert all(df["lat"] <= 40.0)

    def test_get_with_timestamp_filter(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        ts = pd.Timestamp("2020-01-03")
        df = source.get("temperature", time=ts)
        assert len(df) > 0


# ---- Normalize Table ----

class TestNormalizeTable:

    def test_exact_match(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        assert source.normalize_table("temperature") == "temperature"

    def test_case_insensitive(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        assert source.normalize_table("TEMPERATURE") == "temperature"
        assert source.normalize_table("Temperature") == "temperature"

    def test_strip_quotes(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        assert source.normalize_table('"temperature"') == "temperature"
        assert source.normalize_table("'temperature'") == "temperature"

    def test_unknown_returns_as_is(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        assert source.normalize_table("nonexistent") == "nonexistent"

    def test_normalize_derived_table(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        derived = {"avg_temp": "SELECT 1"}
        new_source = source.create_sql_expr_source(derived)
        assert new_source.normalize_table("AVG_TEMP") == "avg_temp"


# ---- get_tables ----

class TestGetTables:

    def test_includes_registered_tables(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        assert "temperature" in source.get_tables()
        assert "pressure" in source.get_tables()

    def test_includes_derived_tables(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        derived = {"avg_temp": "SELECT lat, AVG(temperature) FROM temperature GROUP BY lat"}
        new_source = source.create_sql_expr_source(derived)
        tables = new_source.get_tables()
        assert "avg_temp" in tables
        assert "temperature" in tables
        assert "pressure" in tables


# ---- Serialization ----

class TestSerialization:

    def test_to_spec(self, nc_file):
        source = XArraySQLSource(uri=nc_file)
        spec = source.to_spec()
        assert spec["type"] == "xarray"
        assert spec["uri"] == nc_file

    def test_to_spec_with_options(self, nc_file):
        source = XArraySQLSource(
            uri=nc_file, engine="netcdf4", variables=["temperature"]
        )
        spec = source.to_spec()
        assert spec["engine"] == "netcdf4"
        assert spec["variables"] == ["temperature"]

    def test_roundtrip_spec(self, nc_file):
        source1 = XArraySQLSource(uri=nc_file)
        spec = source1.to_spec()
        source2 = XArraySQLSource.from_spec(spec)
        assert source1.get_tables() == source2.get_tables()


# ---- Resource Management ----

class TestResourceManagement:

    def test_close(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        source.close()
        assert source._ctx is None

    def test_clear_cache(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        _ = source.get_schema("temperature")
        source.clear_cache()
        schema = source.get_schema("temperature")
        assert "temperature" in schema

    def test_dataset_property(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        assert source.dataset is synthetic_dataset

    def test_create_sql_expr_source(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        new_tables = {"avg_temp": "SELECT lat, AVG(temperature) FROM temperature GROUP BY lat"}
        new_source = source.create_sql_expr_source(new_tables)
        assert new_source._ctx is source._ctx  # shared context
        assert new_source._dataset is source._dataset

    def test_create_sql_expr_source_with_params(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        new_tables = {"filtered": "SELECT * FROM temperature WHERE lat > :min_lat"}
        params = {"filtered": {"min_lat": 30.0}}
        new_source = source.create_sql_expr_source(new_tables, params=params)
        assert new_source.table_params["filtered"] == {"min_lat": 30.0}

    def test_create_sql_expr_source_merges_tables(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        derived = {"avg_temp": "SELECT lat, AVG(temperature) FROM temperature GROUP BY lat"}
        new_source = source.create_sql_expr_source(derived)
        tables = new_source.get_tables()
        assert "temperature" in tables
        assert "pressure" in tables
        assert "avg_temp" in tables


# ---- Async ----

class TestAsync:

    @pytest.mark.asyncio
    async def test_execute_async(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        df = await source.execute_async("SELECT * FROM temperature LIMIT 5")
        assert len(df) == 5

    @pytest.mark.asyncio
    async def test_get_async(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        df = await source.get_async("temperature")
        assert len(df) > 0


# ---- to_dataset (gridded output via xarray-sql) ----

class TestToDataset:

    def test_to_dataset_returns_gridded(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        ds = source.to_dataset("temperature")
        assert isinstance(ds, xr.Dataset)
        assert set(ds.dims) >= {"time", "lat", "lon"}
        assert "temperature" in ds.data_vars

    def test_to_dataset_applies_sql_filter(self, synthetic_dataset):
        """A filter is applied in SQL before to_dataset, subsetting the grid."""
        source = XArraySQLSource(_dataset=synthetic_dataset)
        ds = source.to_dataset("temperature", lat=30.0)
        assert ds.sizes["lat"] == 1

    def test_to_dataset_ignores_bounds_dim(self, synthetic_dataset):
        """A bounds variable adds a dim (e.g. nbnds) the queried variable lacks;
        to_dataset must use the variable's own dims, not every dataset dim, or
        the extra dim has no column in the result and to_dataset crashes."""
        ds = synthetic_dataset.assign(
            time_bnds=(["time", "nbnds"], np.zeros((10, 2)))
        )
        source = XArraySQLSource(_dataset=ds)
        result = source.to_dataset("temperature")
        assert "nbnds" not in result.dims
        assert set(result.dims) >= {"time", "lat", "lon"}

    def test_to_dataset_ignores_projected_away_dim(self, synthetic_dataset):
        """A projecting sql_transform (e.g. DeckGL keeping only lat/lon/value)
        drops a dim from the result; to_dataset must pass only the dims the
        result still has a column for, not every dataset dim.

        One time step, so dropping the time column still leaves one row per
        (lat, lon) and the result is a grid.
        """
        source = XArraySQLSource(_dataset=synthetic_dataset.isel(time=[0]))
        transform = SQLColumns(columns=["lat", "lon", "temperature"])  # drops time
        result = source.to_dataset("temperature", sql_transforms=[transform])
        assert "time" not in result.dims
        assert set(result.dims) == {"lat", "lon"}

    @pytest.mark.parametrize("sql_engine", ["datafusion", "duckdb"])
    def test_to_dataset_keeps_derived_time_axis(self, synthetic_dataset, sql_engine):
        """A time axis the SQL derives (CAST(time AS DATE) AS date) replaces
        the source's time dim; it must become a dim, or every date collapses
        into one cell per (lat, lon) and the axis is lost."""
        ds = synthetic_dataset.assign_coords(
            time=pd.date_range("2020-01-01", periods=10, freq="12h")
        )
        source = XArraySQLSource(_dataset=ds, sql_engine=sql_engine).create_sql_expr_source({
            "daily": (
                "SELECT CAST(time AS DATE) AS date, lat, lon, AVG(temperature) AS temperature "
                "FROM temperature GROUP BY CAST(time AS DATE), lat, lon"
            )
        })
        result = source.to_dataset("daily")
        assert set(result.dims) == {"date", "lat", "lon"}
        assert list(result.data_vars) == ["temperature"]
        expected = ds["temperature"].resample(time="1D").mean()
        np.testing.assert_allclose(
            result["temperature"].transpose("date", "lat", "lon").values, expected.values
        )

    def test_to_dataset_leaves_derived_label_beside_its_dim(self, synthetic_dataset):
        """A derived column next to the dim it came from labels that dim's
        cells; the source dims already make a grid, so it stays a variable."""
        source = XArraySQLSource(_dataset=synthetic_dataset).create_sql_expr_source({
            "labelled": "SELECT time, lat, lon, temperature, CAST(time AS DATE) AS date FROM temperature"
        })
        result = source.to_dataset("labelled")
        assert set(result.dims) == {"time", "lat", "lon"}
        assert "date" in result.data_vars

    @pytest.mark.parametrize("sql_engine", ["datafusion", "duckdb"])
    @pytest.mark.parametrize("label", [
        "CASE WHEN AVG(temperature) > 280 THEN 'warm' ELSE 'cold' END AS cls",
        "'K' AS units",
    ])
    def test_to_dataset_leaves_label_per_cell_a_variable(self, synthetic_dataset, sql_engine, label):
        """A column with one value per (lat, lon) labels the cells the kept
        dims already index, so it must not become a dim of the grid."""
        source = XArraySQLSource(_dataset=synthetic_dataset, sql_engine=sql_engine).create_sql_expr_source({
            "labelled": f"SELECT lat, lon, {label}, AVG(temperature) AS temperature FROM temperature GROUP BY lat, lon"
        })
        result = source.to_dataset("labelled")
        assert set(result.dims) == {"lat", "lon"}
        assert int(result["temperature"].isnull().sum()) == 0

    @pytest.mark.parametrize("sql_engine", ["datafusion", "duckdb"])
    def test_to_dataset_keeps_derived_integer_axis(self, synthetic_dataset, sql_engine):
        """An integer the SQL derives (EXTRACT(day ...)) is an axis too when
        the kept dims alone leave several rows per cell."""
        source = XArraySQLSource(_dataset=synthetic_dataset, sql_engine=sql_engine).create_sql_expr_source({
            "by_day": (
                "SELECT EXTRACT(day FROM time) AS day, lat, lon, AVG(temperature) AS mean "
                "FROM temperature GROUP BY EXTRACT(day FROM time), lat, lon"
            )
        })
        result = source.to_dataset("by_day")
        assert set(result.dims) == {"day", "lat", "lon"}
        assert list(result.data_vars) == ["mean"]

    def test_get_still_returns_long_form(self, synthetic_dataset):
        """get() is unchanged: it returns the long-form pandas frame."""
        source = XArraySQLSource(_dataset=synthetic_dataset)
        assert isinstance(source.get("temperature"), pd.DataFrame)


# ---- DuckDB engine ----

class TestDuckDBEngine:

    def test_default_engine_is_datafusion(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset)
        assert source.sql_engine == "datafusion"
        assert source.dialect is None

    def test_dialect(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset, sql_engine="duckdb")
        assert source.dialect == "duckdb"

    def test_matches_datafusion(self, synthetic_dataset):
        query = "SELECT lat, AVG(temperature) AS t FROM temperature GROUP BY lat ORDER BY lat"
        datafusion = XArraySQLSource(_dataset=synthetic_dataset).execute(query)
        duckdb = XArraySQLSource(_dataset=synthetic_dataset, sql_engine="duckdb").execute(query)
        pd.testing.assert_frame_equal(duckdb, datafusion, check_dtype=False)

    def test_get_with_filter(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset, sql_engine="duckdb")
        df = source.get("temperature", lat=30.0)
        assert len(df) == 10 * 4
        assert (df["lat"] == 30.0).all()

    @pytest.mark.parametrize("backend", ["polars", "pyarrow"])
    def test_fetch_backends(self, synthetic_dataset, backend):
        pytest.importorskip(backend)
        import narwhals.stable.v2 as nw

        source = XArraySQLSource(_dataset=synthetic_dataset, sql_engine="duckdb", dataframe_backend=backend)
        fetched = source.fetch("SELECT lat, lon FROM temperature LIMIT 5")
        assert nw.from_native(fetched).implementation.name.lower() == backend

    def test_get_schema(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset, sql_engine="duckdb")
        schema = source.get_schema("temperature")
        assert schema["lat"]["dimension"] is True
        assert schema["temperature"]["inclusiveMinimum"] >= 250

    def test_to_dataset(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset, sql_engine="duckdb")
        ds = source.to_dataset("temperature", lat=30.0)
        assert ds.sizes["lat"] == 1
        np.testing.assert_allclose(
            ds["temperature"].transpose("time", "lat", "lon").values,
            synthetic_dataset["temperature"].sel(lat=[30.0]).values,
        )

    def test_create_sql_expr_source_shares_connection(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset, sql_engine="duckdb")
        derived = source.create_sql_expr_source({"hot": "SELECT * FROM temperature WHERE temperature > 300"})
        assert derived.sql_engine == "duckdb"
        assert derived._ctx is source._ctx
        assert (derived.get("hot")["temperature"] > 300).all()

    def test_initializers_and_source_imply_duckdb(self, synthetic_dataset):
        assert XArraySQLSource(_dataset=synthetic_dataset, initializers=["SELECT 1"]).sql_engine == "duckdb"
        assert XArraySQLSource(_dataset=synthetic_dataset, source=DuckDBSource()).sql_engine == "duckdb"

    def test_initializers_and_source_reject_datafusion(self, synthetic_dataset):
        with pytest.raises(ValueError, match="sql_engine='duckdb'"):
            XArraySQLSource(_dataset=synthetic_dataset, sql_engine="datafusion", initializers=["SELECT 1"])

    def test_initializers_run_on_the_connection(self, synthetic_dataset):
        source = XArraySQLSource(_dataset=synthetic_dataset, initializers=["CREATE TABLE ones AS SELECT 1 AS one"])
        assert source.execute("SELECT one FROM ones")["one"].tolist() == [1]

    def test_registers_on_a_given_source(self, synthetic_dataset):
        frames = DuckDBSource.from_df({"cities": pd.DataFrame({"name": ["a", "b"], "lat": [10.0, 20.0]})})
        source = XArraySQLSource(_dataset=synthetic_dataset, source=frames)
        assert source._ctx is frames
        df = source.execute(
            "SELECT c.name, COUNT(*) AS n FROM temperature t JOIN cities c ON t.lat = c.lat "
            "GROUP BY c.name ORDER BY c.name"
        )
        assert df["n"].tolist() == [10 * 4, 10 * 4]
        # The grid is a view on the same connection, so the given source sees it too
        assert len(frames.execute("SELECT * FROM temperature")) == 10 * 5 * 4

    def test_spec_roundtrip(self, nc_file):
        source = XArraySQLSource(uri=str(nc_file), initializers=["SELECT 1"])
        spec = source.to_spec()
        assert spec["sql_engine"] == "duckdb"
        assert spec["initializers"] == ["SELECT 1"]
        restored = XArraySQLSource.from_spec(spec)
        assert restored.sql_engine == "duckdb"
        assert len(restored.execute("SELECT * FROM temperature LIMIT 3")) == 3

    def test_zonal_stats_in_one_query(self, synthetic_dataset):
        """The grid joins polygons from DuckDB spatial in one SQL query."""
        try:
            regions = DuckDBSource(initializers=["INSTALL spatial;", "LOAD spatial;"])
        except Exception:
            pytest.skip("DuckDB spatial extension unavailable")
        regions.execute(
            "CREATE TABLE regions AS SELECT * FROM (VALUES "
            "('west', ST_GeomFromText('POLYGON((95 0, 115 0, 115 60, 95 60, 95 0))')), "
            "('east', ST_GeomFromText('POLYGON((115 0, 135 0, 135 60, 115 60, 115 0))'))"
            ") AS r(name, geom)"
        )
        source = XArraySQLSource(_dataset=synthetic_dataset, source=regions)
        df = source.execute(
            "SELECT r.name, AVG(t.temperature) AS temperature FROM temperature t "
            "JOIN regions r ON ST_Contains(r.geom, ST_Point(t.lon, t.lat)) "
            "GROUP BY r.name ORDER BY r.name"
        )
        temp = synthetic_dataset["temperature"]
        assert df["name"].tolist() == ["east", "west"]
        np.testing.assert_allclose(
            df["temperature"],
            [temp.sel(lon=[120.0, 130.0]).mean(), temp.sel(lon=[100.0, 110.0]).mean()],
        )
