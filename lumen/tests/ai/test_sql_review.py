from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pandas as pd
import pytest

try:
    import lumen.ai  # noqa
except ModuleNotFoundError:
    pytest.skip("lumen.ai could not be imported, skipping tests.", allow_module_level=True)

from lumen.ai.agents.sql import SQLAgent, make_sql_model
from lumen.ai.editors import SQLEditor
from lumen.ai.sharing import sharing
from lumen.ai.sql_review import (
    CoordinateAxis, TableFacts, geographic_crs, review_sql, table_facts,
)
from lumen.pipeline import Pipeline
from lumen.sources.duckdb import DuckDBSource
from lumen.sources.xarray_sql import XArraySQLSource

PLACES = {"places": TableFacts(geometry={"geometry": True}), "parks": TableFacts(geometry={"geometry": True})}
PROJECTED = {"places": TableFacts(geometry={"geometry": False})}
GRID = {"air": TableFacts(units={"air": "degK", "lat": "degrees_north"})}


@pytest.mark.parametrize("sql, expected", [
    ("SELECT ST_Buffer(geometry, 500) FROM places", "ST_Buffer(geometry, ..., 500) works in degrees"),
    ("SELECT * FROM places WHERE ST_DWithin(geometry, ST_Point(13, 52), 1000)", "ST_DWithin(geometry, ..., 1000) works in degrees"),
    ("SELECT ST_Area(geometry) FROM parks", "ST_Area(geometry) returns square degrees"),
    ("SELECT ST_Length(geometry) FROM parks", "ST_Length(geometry) returns degrees"),
    ("SELECT ST_Distance(a.geometry, b.geometry) FROM places a JOIN parks b ON ST_Intersects(a.geometry, b.geometry)",
     "ST_Distance(geometry) returns degrees"),
    ("SELECT * FROM places, parks", "places and parks both have geometry but are joined without a spatial predicate"),
    ("SELECT * FROM places CROSS JOIN parks", "joined without a spatial predicate"),
    ("SELECT * FROM air WHERE air > 30", "air is in degk, so 30 looks like degrees Celsius (303.15 K)"),
    ("SELECT * FROM air WHERE 30 < air", "air is in degk, so 30 looks like degrees Celsius (303.15 K)"),
    ("SELECT ST_Area_Spheroid(geometry) FROM parks", "reads points as (latitude, longitude)"),
    ("SELECT ST_Area(geometry) FROM parks", "ST_Area(ST_Transform(geometry, 'EPSG:4326', 'EPSG:6933', always_xy := true))"),
    ("SELECT ST_Length(geometry) FROM parks", "ST_Length_Spheroid(ST_FlipCoordinates(geometry))"),
    ("SELECT COUNT(*) FROM (SELECT lat, lon, AVG(air) AS mean_air FROM air GROUP BY lat, lon) AS t WHERE mean_air > 25",
     "mean_air is in degk, so 25 looks like degrees Celsius (298.15 K)"),
    ("SELECT lat, lon FROM air GROUP BY lat, lon HAVING AVG(air) > 25",
     "air is in degk, so 25 looks like degrees Celsius (298.15 K)"),
    ("WITH m AS (SELECT lat, lon, AVG(air) AS air_mean FROM air GROUP BY 1, 2) SELECT COUNT(*) FROM m WHERE air_mean > 25",
     "air_mean is in degk, so 25 looks like degrees Celsius (298.15 K)"),
    ("WITH m AS (SELECT lat, MAX(air) AS hi FROM air GROUP BY lat), n AS (SELECT hi AS peak FROM m) SELECT * FROM n WHERE peak > 25",
     "peak is in degk, so 25 looks like degrees Celsius (298.15 K)"),
    ("SELECT lat, ROUND(AVG(air), 1) AS mean_air FROM air GROUP BY lat HAVING mean_air > 25",
     "mean_air is in degk, so 25 looks like degrees Celsius (298.15 K)"),
    ("SELECT lat FROM air GROUP BY lat HAVING CAST(AVG(air) AS DOUBLE) > 25",
     "air is in degk, so 25 looks like degrees Celsius (298.15 K)"),
    ("SELECT lat, AVG(air) OVER (PARTITION BY lat) AS m FROM air QUALIFY m > 25",
     "m is in degk, so 25 looks like degrees Celsius (298.15 K)"),
    ("SELECT lat FROM air GROUP BY lat HAVING AVG(air) BETWEEN 20 AND 30",
     "air is in degk, so 20 looks like degrees Celsius (293.15 K)"),
])
def test_review_finds_mistakes_that_run_without_error(sql, expected):
    (finding,) = review_sql(sql, {**PLACES, **GRID})
    assert expected in finding


@pytest.mark.parametrize("sql", [
    "SELECT ST_Area_Spheroid(ST_FlipCoordinates(geometry)) FROM parks",
    "SELECT ST_Area(ST_Transform(geometry, 'EPSG:4326', 'EPSG:3857')) FROM parks",
    "SELECT ST_Buffer(geometry, 0.01) FROM places",
    "SELECT * FROM places JOIN parks ON ST_Within(places.geometry, parks.geometry)",
    "SELECT * FROM places, parks WHERE ST_Intersects(places.geometry, parks.geometry)",
    "SELECT * FROM places JOIN parks ON places.n = parks.p",
    "SELECT * FROM places a JOIN parks b ON ST_Distance_Sphere(ST_FlipCoordinates(a.geometry), ST_FlipCoordinates(b.geometry)) <= 750000",
    "SELECT * FROM air WHERE air > 300",
    "SELECT * FROM air WHERE lat > 30",
    "not sql at all (",
    "SELECT COUNT(*) FROM (SELECT lat, AVG(air) - 273.15 AS mean_c FROM air GROUP BY lat) AS t WHERE mean_c > 25",
    "SELECT lat FROM air GROUP BY lat HAVING AVG(air) - 273.15 > 25",
    "SELECT lat FROM air GROUP BY lat HAVING COUNT(air) > 25",
    "SELECT lat FROM air GROUP BY lat HAVING ROUND(AVG(air) - 273.15, 1) > 25",
    "SELECT lat FROM air GROUP BY lat HAVING AVG(air) > 300",
    "SELECT * FROM air WHERE air BETWEEN 250 AND 320",
    "WITH a AS (SELECT AVG(air) AS v FROM air), b AS (SELECT COUNT(*) AS v FROM air) SELECT * FROM b WHERE v > 25",
    "SELECT * FROM (SELECT AVG(air) - 273.15 AS air FROM air) AS t WHERE air > 25",
    "SELECT * FROM (SELECT air AS t2 FROM (SELECT AVG(air) - 273.15 AS air FROM air) AS a) AS b WHERE t2 > 25",
])
def test_review_leaves_correct_queries_alone(sql):
    assert review_sql(sql, {**PLACES, **GRID}) == []


def test_a_projected_crs_is_not_in_degrees():
    assert review_sql("SELECT ST_Area(geometry), ST_Buffer(geometry, 500) FROM places", PROJECTED) == []


def test_a_celsius_column_compared_with_kelvin():
    (finding,) = review_sql("SELECT * FROM t2m WHERE t2m < 273", {"t2m": TableFacts(units={"t2m": "degC"})})
    assert "looks like Kelvin (-0.15 °C)" in finding


def test_a_celsius_aggregate_compared_with_kelvin():
    sql = "SELECT lat FROM t GROUP BY lat HAVING AVG(t2m) < 273"
    (finding,) = review_sql(sql, {"t2m": TableFacts(units={"t2m": "degC"})})
    assert "looks like Kelvin" in finding


@pytest.mark.parametrize("column_type, expected", [
    ("GEOMETRY('EPSG:4326')", True), ("GEOMETRY('EPSG:3857')", False), ("GEOMETRY", False), ("GEOMETRY('nonsense')", False),
])
def test_geographic_crs_reads_the_column_type(column_type, expected):
    pytest.importorskip("pyproj")
    assert geographic_crs(column_type) is expected


def _north_america_grid():
    xr = pytest.importorskip("xarray")
    pytest.importorskip("xarray_sql")

    # Matches xr.tutorial "air_temperature" conventions: descending regular lat,
    # 0..360 regular lon, and 6-hourly regular datetime64 time.
    lats = np.arange(75.0, 12.5, -2.5)  # 75.0, 72.5, ..., 15.0 (25 points)
    lons = np.arange(200.0, 332.5, 2.5)  # 200.0, 202.5, ..., 330.0 (53 points)
    times = pd.date_range("2013-01-01", periods=12, freq="6h").values
    data = np.full((times.size, lats.size, lons.size), 280.0, dtype=np.float32)
    # Introduce one genuine in-range missing observation at an exact grid cell
    lat_idx = int(np.where(lats == 40.0)[0][0])
    lon_idx = int(np.where(lons == 250.0)[0][0])
    data[0, lat_idx, lon_idx] = np.nan
    ds = xr.Dataset(
        {"air": (["time", "lat", "lon"], data, {"units": "degK"})},
        coords={
            "time": times,
            "lat": ("lat", lats, {"units": "degrees_north"}),
            "lon": ("lon", lons, {"units": "degrees_east"}),
        },
    )
    return XArraySQLSource(_dataset=ds)


def _grid_facts(source=None, tables=("air",)):
    src = source or _north_america_grid()
    return table_facts(src, list(tables))


@pytest.mark.parametrize("sql, expected_parts", [
    (
        "SELECT * FROM air WHERE lat = -5",
        ("lat = -5", "outside", "15 to 75"),
    ),
    (
        "SELECT * FROM air WHERE lat = 80",
        ("lat = 80", "outside", "15 to 75"),
    ),
    (
        "SELECT * FROM air WHERE lat > 75",
        ("lat > 75", "outside", "15 to 75"),
    ),
    (
        "SELECT * FROM air WHERE lat >= 76",
        ("lat >= 76", "outside", "15 to 75"),
    ),
    (
        "SELECT * FROM air WHERE lat < 15",
        ("lat < 15", "outside", "15 to 75"),
    ),
    (
        "SELECT * FROM air WHERE lat <= 14",
        ("lat <= 14", "outside", "15 to 75"),
    ),
    (
        "SELECT * FROM air WHERE lat BETWEEN 80 AND 90",
        ("lat BETWEEN 80 AND 90", "outside", "15 to 75"),
    ),
    (
        "SELECT * FROM air WHERE lat BETWEEN 50 AND 40",
        ("lat BETWEEN 50 AND 40", "lower bound first", "lat BETWEEN 40 AND 50"),
    ),
])
def test_grid_coordinate_numeric_outside_min_max(sql, expected_parts):
    (finding,) = review_sql(sql, _grid_facts(), dialect="duckdb")
    for part in expected_parts:
        assert part in finding
    if "50 AND 40" in sql:
        assert "outside" not in finding


@pytest.mark.parametrize("sql, expected_parts", [
    (
        "SELECT * FROM air WHERE \"time\" = '1990-01-01'",
        ("time", "1990-01-01", "before", "2013-01-01 to 2013-01-03T18:00:00"),
    ),
    (
        "SELECT * FROM air WHERE \"time\" = TIMESTAMP '2020-06-01 00:00:00'",
        ("time", "2020-06-01", "after", "2013-01-01 to 2013-01-03T18:00:00"),
    ),
    (
        "SELECT * FROM air WHERE \"time\" < '2013-01-01'::DATE",
        ("time", "before", "2013-01-01 to 2013-01-03T18:00:00"),
    ),
    (
        "SELECT * FROM air WHERE \"time\" > '2013-01-03T18:00:00'::TIMESTAMP",
        ("time", "after", "2013-01-01 to 2013-01-03T18:00:00"),
    ),
    (
        "SELECT * FROM air WHERE \"time\" = '2013-01-01 03:00:00'",
        ("time", "not on", "step 0 days 06:00:00", "nearest", "2013-01-01"),
    ),
    (
        "SELECT * FROM air WHERE \"time\" BETWEEN '1990-01-01' AND '1990-01-02'",
        ("time BETWEEN", "before 2013-01-01", "2013-01-01 to 2013-01-03T18:00:00"),
    ),
    (
        "SELECT * FROM air WHERE \"time\" BETWEEN '2015-01-01' AND '2015-01-02'",
        ("time BETWEEN", "after 2013-01-03T18:00:00", "2013-01-01 to 2013-01-03T18:00:00"),
    ),
    (
        "SELECT * FROM air WHERE \"time\" BETWEEN '2013-01-01 01:00:00' AND '2013-01-01 05:00:00'",
        ("time BETWEEN", "misses every point", "step 0 days 06:00:00", "2013-01-01"),
    ),
    (
        "SELECT * FROM air WHERE \"time\" BETWEEN '2013-01-02' AND '2013-01-01'",
        ("time BETWEEN", "earlier timestamp first", "time BETWEEN '2013-01-01' AND '2013-01-02'"),
    ),
])
def test_grid_coordinate_time_bounds_and_regular_step(sql, expected_parts):
    (finding,) = review_sql(sql, _grid_facts(), dialect="duckdb")
    for part in expected_parts:
        assert part in finding


def test_grid_coordinate_paris_1990_and_longitude_conventions():
    facts = _grid_facts()
    paris_sql = (
        'SELECT "time", "lat", "lon", "air" FROM air '
        "WHERE \"time\" = '1990-01-01' AND \"lat\" = 48.86 AND \"lon\" = 2.35"
    )
    findings = review_sql(paris_sql, facts, dialect=None)
    assert len(findings) == 3
    joined = " ".join(findings)
    assert "1990-01-01" in joined and "before" in joined and "2013-01-01 to 2013-01-03T18:00:00" in joined
    assert "lat = 48.86" in joined and "step 2.5" in joined and "50" in joined
    assert "lon = 2.35" in joined and "outside" in joined and "200 to 330" in joined
    assert "do not" in joined.lower()

    # Negative longitude on a 0..360 grid: -105 -> 255 (exact), -104.2 -> 255.8 (nearest 255)
    (denver_lon,) = review_sql("SELECT * FROM air WHERE lon = -105", facts, dialect=None)
    assert "outside" in denver_lon and "200 to 330" in denver_lon and "255" in denver_lon
    (denver_off,) = review_sql("SELECT * FROM air WHERE lon = -104.2", facts, dialect=None)
    assert "255.8" in denver_off and "nearest grid value 255" in denver_off

    # -10 shifts to 350, which is still outside 200..330, so must not claim 350 is valid
    (lisbon_lon,) = review_sql("SELECT * FROM air WHERE lon = -10", facts, dialect=None)
    assert "outside" in lisbon_lon and "200 to 330" in lisbon_lon and "350" not in lisbon_lon

    # Symmetric -180..180 longitude axis (detected by CF degrees_east unit even when named x_lon)
    west_facts = {
        "na": TableFacts(
            units={"x_lon": "degrees_east"},
            coordinates={"x_lon": CoordinateAxis(low=-160.0, high=-30.0, step=2.5)},
        )
    }
    (west_exact,) = review_sql("SELECT * FROM na WHERE x_lon = 255", west_facts)
    assert "-160 to -30" in west_exact and "-105" in west_exact
    (west_off,) = review_sql("SELECT * FROM na WHERE x_lon = 255.8", west_facts)
    assert "-104.2" in west_off and "nearest grid value -105" in west_off


@pytest.mark.parametrize("sql, expected_count, expected_parts", [
    (
        "SELECT * FROM air WHERE lat = 39.74",
        1,
        ("lat = 39.74", "not on", "15 to 75", "step 2.5", "40"),
    ),
    (
        "SELECT * FROM air WHERE 48.2 = lat",
        1,
        ("lat = 48.2", "not on", "step 2.5", "47.5"),
    ),
    (
        "SELECT * FROM air WHERE lat IN (48.86, 39.74)",
        2,
        ("lat = 48.86", "50", "lat = 39.74", "40"),
    ),
    (
        "SELECT * FROM air WHERE lat IN (40.0, 48.86)",
        1,
        ("lat = 48.86", "50"),
    ),
    (
        "SELECT * FROM air WHERE lat BETWEEN 48.8 AND 48.9",
        1,
        ("lat", "48.8", "48.9", "step 2.5", "50"),
    ),
])
def test_grid_coordinate_off_regular_grid_suggests_nearest(sql, expected_count, expected_parts):
    findings = review_sql(sql, _grid_facts(), dialect=None)
    assert len(findings) == expected_count
    joined = " ".join(findings)
    for part in expected_parts:
        assert part in joined


@pytest.mark.parametrize("sql, expected", [
    ("SELECT * FROM air WHERE \"time\" >= '2013-01-01T01:00:00' AND \"time\" < '2013-01-01T05:00:00'",
     "time >= '2013-01-01T01:00:00' AND time < '2013-01-01T05:00:00' misses every point"),
    ("SELECT * FROM air WHERE lat > 41 AND lat < 42 AND lat > 40", "lat > 41 AND lat < 42 misses every point"),
    ("SELECT * FROM air WHERE 41 < lat AND lat <= 42", "lat > 41 AND lat <= 42 misses every point"),
])
def test_grid_coordinate_range_of_two_filters_between_grid_points(sql, expected):
    (finding,) = review_sql(sql, _grid_facts(), dialect=None)
    assert expected in finding


def test_grid_coordinate_range_of_two_filters_on_a_grid_point_is_left_alone():
    # 40 is a grid point; a strict bound on it is not flagged, since the check reads both ends as inclusive
    assert review_sql("SELECT * FROM air WHERE lat >= 40 AND lat <= 41", _grid_facts(), dialect=None) == []
    assert review_sql("SELECT * FROM air WHERE lat > 40 AND lat < 42", _grid_facts(), dialect=None) == []


def test_grid_coordinate_float32_axis_accepts_on_grid_and_flags_off_grid():
    xr = pytest.importorskip("xarray")
    pytest.importorskip("xarray_sql")

    lats = np.linspace(40.0, 40.4, 5, dtype=np.float32)  # step 0.1 in float32
    ds = xr.Dataset({"temp": (["lat"], np.zeros(5))}, coords={"lat": lats})
    facts = table_facts(XArraySQLSource(_dataset=ds), ["temp"])

    assert review_sql("SELECT * FROM temp WHERE lat = 40.1", facts, dialect=None) == []
    (finding,) = review_sql("SELECT * FROM temp WHERE lat = 40.15", facts, dialect=None)
    assert "not on" in finding and "40.15" in finding


@pytest.mark.parametrize("valid_sql", [
    "SELECT * FROM air WHERE \"time\" = '2013-01-01' AND lat = 47.5 AND lon = 255",
    "SELECT * FROM air WHERE \"time\" = TIMESTAMP '2013-01-02 12:00:00'",
    "SELECT * FROM air WHERE lat BETWEEN 48.0 AND 51.0",
    "SELECT * FROM air WHERE lat > 30 AND lon <= 330 AND lon >= 200",
    "SELECT * FROM air WHERE \"time\" >= '2013-01-01T02:00:00' AND \"time\" < '2013-01-02'",
    "SELECT * FROM air WHERE \"time\" BETWEEN '2013-01-01 02:00:00' AND '2013-01-01 08:00:00'",
    "SELECT * FROM air WHERE \"time\" = '2013-01-01T02:00:00+02:00'",
    "SELECT * FROM air WHERE lat = lon",
    "SELECT * FROM air WHERE lat BETWEEN lon AND 50",
    "SELECT * FROM air WHERE \"time\" = CURRENT_DATE",
    "SELECT * FROM air WHERE \"time\" = 'latest'",
    "SELECT * FROM air WHERE \"time\" = '2013-02-30'",
    "SELECT * FROM air WHERE \"time\" BETWEEN '2013-01-01' AND CURRENT_DATE",
    "SELECT 1 WHERE 1 = 1",
    "SELECT * FROM (SELECT lat FROM air) sub WHERE lat = 48.86",
    "SELECT * FROM air WHERE NOT (lat = 99)",
    "SELECT * FROM air WHERE NOT EXISTS (SELECT 1 FROM air b WHERE b.lat = 99)",
    "SELECT * FROM air WHERE lat IN (SELECT lat FROM air WHERE lat = 40)",
    "SELECT * FROM air WHERE lat = 40.0 OR lat = 99.0",
    "SELECT CASE WHEN lat > 90 THEN 1 ELSE 0 END AS polar FROM air",
    "SELECT * FROM air WHERE lon - 360 = -105",
    (
        "WITH air AS (SELECT lat + 1.36 AS lat, lon FROM (VALUES (47.5, 250.0)) AS t(lat, lon)) "
        "SELECT * FROM air WHERE lat = 48.86"
    ),
    (
        "WITH air AS (SELECT lat + 1.36 AS lat FROM (VALUES (47.5)) AS t(lat)) "
        "SELECT * FROM air a WHERE a.lat = 48.86"
    ),
])
def test_grid_coordinate_valid_and_negative_guard_queries_have_no_false_positives(valid_sql):
    facts = _grid_facts()
    # Prove facts are active on this table while valid_sql itself produces zero findings
    assert review_sql("SELECT * FROM air WHERE lat = 48.86", facts, dialect="duckdb")
    assert review_sql(valid_sql, facts, dialect="duckdb") == []


def test_grid_coordinate_parenthesized_and_case_insensitive_identifiers():
    facts = _grid_facts()

    findings = review_sql("SELECT * FROM air WHERE (lat = 48.86 AND lon = 2.35)", facts, dialect="duckdb")
    assert len(findings) == 2
    joined = " ".join(findings)
    assert "lat = 48.86" in joined and "50" in joined
    assert "lon = 2.35" in joined and "200 to 330" in joined

    (unqualified_upper,) = review_sql("SELECT * FROM AIR WHERE LAT = 48.86", facts, dialect="duckdb")
    assert "lat = 48.86" in unqualified_upper and "50" in unqualified_upper

    (qualified_upper,) = review_sql("SELECT * FROM AIR a WHERE a.LON = 2.35", facts, dialect="duckdb")
    assert "lon = 2.35" in qualified_upper and "200 to 330" in qualified_upper

    (tz_out,) = review_sql("SELECT * FROM air WHERE \"time\" = '1990-01-01T00:00:00Z'", facts, dialect="duckdb")
    assert "before 2013-01-01" in tz_out


def test_grid_coordinate_joined_non_grid_table_column_is_not_flagged():
    facts = {
        **_grid_facts(),
        "stations": TableFacts(),
    }
    sql = "SELECT * FROM air a JOIN stations s ON a.lon = s.grid_lon WHERE s.lat = 48.86"
    assert review_sql(sql, facts) == []
    # Unlisted joined table (absent from facts) is also ignored cleanly
    assert review_sql("SELECT * FROM air a JOIN other o ON a.lon = o.lon WHERE o.lat = 48.86", facts) == []
    (finding,) = review_sql(
        "SELECT * FROM air a JOIN stations s ON a.lon = s.grid_lon WHERE a.lat = 48.86",
        facts,
    )
    assert "48.86" in finding and "50" in finding


def test_grid_coordinate_irregular_and_cftime_axes_are_conservative():
    xr = pytest.importorskip("xarray")
    pytest.importorskip("xarray_sql")

    lats = np.array([0.0, 1.0, 5.0, 12.0])
    times = pd.to_datetime(["2026-01-01", "2026-02-01", "2026-03-01", "2026-04-01"]).values
    ds = xr.Dataset(
        {"precip": (["time", "lat"], np.ones((4, 4)))},
        coords={"time": times, "lat": lats},
    )
    facts = table_facts(XArraySQLSource(_dataset=ds), ["precip"])

    # Out-of-range values on irregular axes are still caught
    (lat_out,) = review_sql("SELECT * FROM precip WHERE lat = 20.0", facts, dialect=None)
    assert "outside" in lat_out and "0 to 12" in lat_out
    (time_out,) = review_sql("SELECT * FROM precip WHERE \"time\" = '2025-12-01'", facts, dialect=None)
    assert "before" in time_out and "2026-01-01 to 2026-04-01" in time_out

    # In-range values on irregular axes must NOT guess spacing or flag off-grid
    assert review_sql("SELECT * FROM precip WHERE lat = 2.5", facts, dialect=None) == []
    assert review_sql("SELECT * FROM precip WHERE \"time\" = '2026-01-15'", facts, dialect=None) == []

    # Non-standard cftime calendar is skipped conservatively so SQL dates are not miscompared
    cftime = pytest.importorskip("cftime")
    cf_times = np.array([cftime.DatetimeNoLeap(2026, 1, d) for d in (1, 2, 3, 4)], dtype=object)
    cf_ds = xr.Dataset({"t": (["time"], np.ones(4))}, coords={"time": cf_times})
    cf_facts = table_facts(XArraySQLSource(_dataset=cf_ds), ["t"])
    assert review_sql("SELECT * FROM t WHERE \"time\" = '2026-01-02'", cf_facts, dialect=None) == []


def test_grid_coordinate_singleton_and_two_point_axes():
    xr = pytest.importorskip("xarray")
    pytest.importorskip("xarray_sql")

    ds = xr.Dataset(
        {"u": (["level", "lat"], np.ones((1, 2)))},
        coords={"level": [500.0], "lat": [12.34, 48.91]},
    )
    facts = table_facts(XArraySQLSource(_dataset=ds), ["u"])

    assert review_sql("SELECT * FROM u WHERE level = 500", facts, dialect=None) == []
    (lvl_finding,) = review_sql("SELECT * FROM u WHERE level = 850", facts, dialect=None)
    assert "level = 850" in lvl_finding and "500" in lvl_finding

    # 2 points have only 1 interval: check bounds, do NOT claim regular grid spacing
    (lat_out,) = review_sql("SELECT * FROM u WHERE lat = 60", facts, dialect=None)
    assert "outside" in lat_out and "12.34 to 48.91" in lat_out
    assert review_sql("SELECT * FROM u WHERE lat = 30", facts, dialect=None) == []


def test_grid_coordinate_incomplete_metadata_and_non_gridded_sources():
    # Non-gridded tabular source has no coordinate grid constraints
    tabular = DuckDBSource.from_df({"stations": pd.DataFrame({"lat": [40.0, 50.0], "lon": [2.0, 10.0]})})
    tab_facts = table_facts(tabular, ["stations"])
    assert review_sql("SELECT * FROM stations WHERE lat = 48.86 AND lon = 2.35", tab_facts) == []

    # Empty or malformed/incomplete coordinate metadata is handled conservatively without crashing
    xr = pytest.importorskip("xarray")
    pytest.importorskip("xarray_sql")

    # Dataset with NaN coordinate on 'bad', unindexed dim 'idx', and valid regular 'lon'
    ds = xr.Dataset(
        {"v": (["idx", "bad", "lon"], np.ones((2, 3, 4)))},
        coords={
            "bad": [0.0, np.nan, 2.0],
            "lon": [10.0, 20.0, 30.0, 40.0],
        },
    )
    src = XArraySQLSource(_dataset=ds)
    facts = table_facts(src, ["v"])
    (finding,) = review_sql("SELECT * FROM v WHERE idx = 99 AND bad = 1.5 AND lon = 25", facts, dialect=None)
    assert "lon = 25" in finding and "bad" not in finding and "idx" not in finding

    # Derived query table on XArraySQLSource returns empty facts conservatively
    derived = src.create_sql_expr_source({"sub": "SELECT lon, v FROM v"})
    assert table_facts(derived, ["sub"])["sub"] == TableFacts()

    # Sub-second / singular-day datetime formatting and scientific-notation numeric bounds

    day_low = int(np.datetime64("2020-01-01", "us").astype("int64"))
    day_high = int(np.datetime64("2020-01-10", "us").astype("int64"))
    subsec_low = int(np.datetime64("2020-01-01T00:00:00.000000", "us").astype("int64"))
    subsec_high = int(np.datetime64("2020-01-01T00:00:01.500000", "us").astype("int64"))
    direct_facts = {
        "obs": TableFacts(
            coordinates={
                "day": CoordinateAxis(low=day_low, high=day_high, step=86_400_000_000, kind="datetime"),
                "subsec": CoordinateAxis(low=subsec_low, high=subsec_high, step=500_000, kind="datetime"),
                "wl": CoordinateAxis(low=1e-8, high=5e-8),
            }
        )
    }

    (day_out,) = review_sql("SELECT * FROM obs WHERE day = '2019-12-31'", direct_facts)
    assert "before 2020-01-01" in day_out and "2020-01-01 to 2020-01-10" in day_out
    (day_off,) = review_sql("SELECT * FROM obs WHERE day = '2020-01-02 12:00:00'", direct_facts)
    assert "step 1 day" in day_off

    (subsec_off,) = review_sql("SELECT * FROM obs WHERE subsec = '2020-01-01T00:00:00.250000'", direct_facts)
    assert "step 0 days 00:00:00.500000" in subsec_off and "2020-01-01T00:00:01.5" in subsec_off

    (sci_out,) = review_sql("SELECT * FROM obs WHERE wl = 1e-7", direct_facts)
    assert "1e-07" in sci_out and "1e-08 to 5e-08" in sci_out


async def test_empty_grid_answer_context_distinguishes_coverage_miss_from_in_range_gap():
    source = _north_america_grid()
    paris_sql = (
        'SELECT "time", "lat", "lon", "air" FROM air '
        "WHERE \"time\" = '1990-01-01' AND \"lat\" = 48.86 AND \"lon\" = 2.35"
    )
    paris_src = source.create_sql_expr_source({"paris": paris_sql})
    paris_ctx = await SQLEditor(
        component=Pipeline(source=paris_src, table="paris"), spec=paris_sql
    ).render_context()
    assert "grid_coverage:" in paris_ctx["data"]
    assert "1990-01-01" in paris_ctx["data"]
    assert "48.86" in paris_ctx["data"] and "50" in paris_ctx["data"]
    assert "2.35" in paris_ctx["data"] and "200 to 330" in paris_ctx["data"]

    # Genuine in-range missing observation at exact grid cell (2013-01-01, lat=40.0, lon=250.0)
    gap_sql = (
        'SELECT "time", "lat", "lon", "air" FROM air '
        "WHERE \"time\" = '2013-01-01' AND \"lat\" = 40.0 AND \"lon\" = 250.0 AND \"air\" IS NOT NULL"
    )
    gap_src = source.create_sql_expr_source({"gap": gap_sql})
    gap_ctx = await SQLEditor(
        component=Pipeline(source=gap_src, table="gap"), spec=gap_sql
    ).render_context()
    assert "records: []" in gap_ctx["data"]
    assert "grid_coverage" not in gap_ctx["data"]


async def test_sql_agent_validate_sql_reviews_off_grid_and_preserves_unchanged_out_of_coverage():
    source = _north_america_grid()
    step = SimpleNamespace(stream=lambda msg: None)

    # 1. Denver-like off-grid coordinate: review_sql flags before execution and revise fixes to nearest cell
    agent = SQLAgent()
    agent.revise = AsyncMock(
        return_value='SELECT "time", "lat", "lon", "air" FROM air WHERE "time" = \'2013-01-01\' AND "lat" = 40 AND "lon" = 255'
    )
    sql, df = await agent._validate_sql(
        {},
        'SELECT "time", "lat", "lon", "air" FROM air WHERE "time" = \'2013-01-01\' AND "lat" = 39.74 AND "lon" = 255',
        "denver",
        source,
        [],
        step,
    )
    assert agent.revise.await_count == 1
    assert "lat = 39.74 is not on air's regular lat grid" in agent.revise.await_args.args[0]
    assert "nearest grid value is 40" in agent.revise.await_args.args[0]
    assert '"lat" = 40' in sql
    assert len(df) == 1

    # 2. Paris 1990 out-of-coverage: when the model keeps the requested coordinates unchanged,
    # _validate_sql does not silently rewrite them and returns the empty result cleanly.
    paris_sql = (
        'SELECT "time", "lat", "lon", "air" FROM air '
        "WHERE \"time\" = '1990-01-01' AND \"lat\" = 48.86 AND \"lon\" = 2.35"
    )
    agent2 = SQLAgent()
    agent2.revise = AsyncMock(return_value=paris_sql)
    final_sql, empty_df = await agent2._validate_sql({}, paris_sql, "paris", source, [], step)
    assert agent2.revise.await_count == 1
    assert "1990-01-01" in final_sql and "48.86" in final_sql and "2.35" in final_sql
    assert len(empty_df) == 0


async def test_sql_agent_submit_sql_tool_and_sharing_privacy_gates():
    source = _north_america_grid()
    agent = SQLAgent()
    sources = {(source.name, "air"): source}
    Model = make_sql_model([(source.name, "air")])

    # 1. submit_sql tool: Paris 1990 triggers review_sql on round 1, and when submitted
    # unchanged on round 2 it is accepted without a redundant second empty-rows rejection.
    paris_sql = (
        'SELECT "time", "lat", "lon", "air" FROM air '
        "WHERE \"time\" = '1990-01-01' AND \"lat\" = 48.86 AND \"lon\" = 2.35"
    )
    checked: dict = {}
    submit = agent._submit_sql_tool(sources, checked)
    out = Model(query=paris_sql, table_slug="paris_temp", tables=["air"])
    with pytest.raises(ValueError, match="Check this query before it runs"):
        await submit.validate(out)
    await submit.validate(out)
    assert checked["output"] is out
    assert checked["empty"] == checked["sql"]
    assert len(checked["preview"]) == 0

    # 2. Privacy gate: when share != "sample", neither _table_facts nor SQLEditor.render_context
    # exposes coordinate bounds/values.
    prev_share = sharing.share
    try:
        for mode in ("schema", "none"):
            sharing.share = mode
            gated_facts = table_facts(source, ["air"])
            assert gated_facts["air"].coordinates == {}
            paris_src = source.create_sql_expr_source({"paris": paris_sql})
            ctx = await SQLEditor(
                component=Pipeline(source=paris_src, table="paris"), spec=paris_sql
            ).render_context()
            assert "grid_coverage" not in ctx["data"]
            assert "2013-01-01" not in ctx["data"]
    finally:
        sharing.share = prev_share
