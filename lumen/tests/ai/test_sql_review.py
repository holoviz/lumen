import pytest

try:
    import lumen.ai  # noqa
except ModuleNotFoundError:
    pytest.skip("lumen.ai could not be imported, skipping tests.", allow_module_level=True)

from lumen.ai.sql_review import TableFacts, review_sql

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
    from lumen.ai.sql_review import geographic_crs
    assert geographic_crs(column_type) is expected


WRAPPED = {
    "air": TableFacts(units={"air": "degK"}, lon_range={"lon": (200.0, 330.0)}),
    "states": TableFacts(geometry={"geometry": True}),
}


@pytest.mark.parametrize("sql", [
    "SELECT s.name FROM air a JOIN states s ON ST_Within(ST_Point(a.lon, a.lat), s.geometry)",
    "SELECT name FROM air, states WHERE ST_Within(ST_Point(lon, lat), geometry)",
    "SELECT s.name FROM air a JOIN states s ON ST_Intersects(ST_MakeEnvelope(a.lon - 1.25, a.lat - 1.25, a.lon + 1.25, a.lat + 1.25), s.geometry)",
    # Passed through a CTE first, still unshifted
    "WITH c AS (SELECT lat, lon, air - 273.15 AS t FROM air) "
    "SELECT s.name FROM states s JOIN c ON ST_Intersects(s.geometry, ST_MakeEnvelope(c.lon - 1, c.lat - 1, c.lon + 1, c.lat + 1))",
    "SELECT s.name FROM air a JOIN states s ON ST_Contains(s.geometry, ST_MakePoint(a.lon, a.lat))",
    "SELECT s.name FROM air a JOIN states s ON ST_Within(ST_Point2D(a.lon, a.lat), s.geometry)",
    # A box test against each state's extent
    "SELECT s.name FROM air a JOIN states s ON a.lon BETWEEN ST_XMin(s.geometry) AND ST_XMax(s.geometry)",
    "SELECT s.name FROM air a JOIN states s ON a.lon >= ST_XMin(s.geometry) AND a.lat <= ST_YMax(s.geometry)",
])
def test_review_finds_a_0_to_360_longitude_against_geometry(sql):
    (finding,) = review_sql(sql, WRAPPED)
    assert "runs from 0 to 360" in finding and "lon - 360" in finding


@pytest.mark.parametrize("sql", [
    "SELECT s.name FROM air a JOIN states s ON ST_Within(ST_Point(CASE WHEN a.lon > 180 THEN a.lon - 360 ELSE a.lon END, a.lat), s.geometry)",
    "WITH c AS (SELECT lat, CASE WHEN lon > 180 THEN lon - 360 ELSE lon END AS lon FROM air) "
    "SELECT s.name FROM c JOIN states s ON ST_Intersects(ST_MakeEnvelope(c.lon - 1, c.lat - 1, c.lon + 1, c.lat + 1), s.geometry)",
    "SELECT ST_Point(lon, lat) FROM air",
    "SELECT s.name FROM air a JOIN states s ON a.lon - 360 BETWEEN ST_XMin(s.geometry) AND ST_XMax(s.geometry)",
])
def test_review_leaves_shifted_longitudes_and_grids_alone(sql):
    assert review_sql(sql, WRAPPED) == []


def test_a_grid_already_in_minus_180_to_180_is_fine():
    facts = {**WRAPPED, "air": TableFacts(lon_range={"lon": (-180.0, 177.5)})}
    assert review_sql("SELECT 1 FROM air a JOIN states s ON ST_Within(ST_Point(a.lon, a.lat), s.geometry)", facts) == []
