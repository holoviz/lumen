import pytest

try:
    import lumen.ai  # noqa
except ModuleNotFoundError:
    pytest.skip("lumen.ai could not be imported, skipping tests.", allow_module_level=True)

from lumen.ai.sql_review import TableFacts, review_sql

PLACES = {"places": TableFacts(geometry={"geometry": True}), "parks": TableFacts(geometry={"geometry": True})}
PROJECTED = {"places": TableFacts(geometry={"geometry": False})}
GRID = {"air": TableFacts(units={"air": "degK", "lat": "degrees_north"})}
# Plain data; the TableFacts are built inside the tests
SHOP = {"orders": {"unique": {"id"}}, "items": {"repeated": {"order_id"}}}
LINE_ITEMS = {**SHOP, "items": {**SHOP["items"], "unique": {("order_id", "line_no")}}}


def _facts(spec):
    return {table: TableFacts(**fields) for table, fields in spec.items()}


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


@pytest.mark.parametrize("sql, expected", [
    ("SELECT SUM(o.total) FROM orders o JOIN items i ON o.id = i.order_id",
     "SUM(o.total) may repeat orders rows: orders.id is unique, but each row is joined to every matching row of items"),
    ("SELECT AVG(orders.total) FROM orders JOIN items ON items.order_id = orders.id", "AVG(orders.total) may repeat orders rows"),
    ("SELECT SUM(o.total) FROM orders o JOIN items i ON o.id = i.order_id AND i.item <> 'Mouse'", "SUM(o.total) may repeat orders rows"),
    ("SELECT SUM(o.total) FROM orders o JOIN items i ON o.id = i.order_id AND i.status = 'shipped'", "SUM(o.total) may repeat orders rows"),
    ("SELECT SUM(o.total) FROM orders o JOIN items i ON o.id = i.order_id AND i.line_no = 1", "SUM(o.total) may repeat orders rows"),
    # An AND in parentheses is still a top-level AND
    ("SELECT SUM(o.total) FROM orders o JOIN items i ON (o.id = i.order_id AND i.item <> 'Mouse')", "SUM(o.total) may repeat orders rows"),
    # HAVING is scanned too
    ("SELECT i.item FROM orders o JOIN items i ON o.id = i.order_id GROUP BY i.item HAVING SUM(o.total) > 1000",
     "SUM(o.total) may repeat orders rows"),
])
def test_review_finds_an_aggregate_repeated_by_a_join_fanout(sql, expected):
    (finding,) = review_sql(sql, _facts(SHOP))
    assert expected in finding


@pytest.mark.parametrize("condition", [
    "i.status = 'shipped'",
    "j.line_no = 1",
    "i.line_no = j.line_no",
    "i.line_no = RANDOM()",
])
def test_review_requires_the_full_key_for_the_same_join_pair(condition):
    sql = f"SELECT SUM(o.total) FROM orders o CROSS JOIN items j JOIN items i ON o.id = i.order_id AND {condition}"
    (finding,) = review_sql(sql, _facts(LINE_ITEMS))
    assert "SUM(o.total) may repeat orders rows" in finding


@pytest.mark.parametrize("sql, facts", [
    # EXISTS does not multiply the orders
    ("SELECT SUM(o.total) FROM orders o WHERE EXISTS (SELECT 1 FROM items i WHERE i.order_id = o.id)", SHOP),
    # The aggregate is per item, or counts rows, or ignores repeats
    ("SELECT SUM(o.total * i.quantity) FROM orders o JOIN items i ON o.id = i.order_id", SHOP),
    ("SELECT SUM(i.quantity) FROM orders o JOIN items i ON o.id = i.order_id", SHOP),
    ("SELECT COUNT(*) FROM orders o JOIN items i ON o.id = i.order_id", SHOP),
    ("SELECT COUNT(DISTINCT o.id) FROM orders o JOIN items i ON o.id = i.order_id", SHOP),
    ("SELECT SUM(o.total) FROM orders o", SHOP),
    # One row on each side, or no key known to be unique
    ("SELECT SUM(o.total) FROM orders o JOIN items i ON o.id = i.order_id",
     {"orders": {"unique": {"id"}}, "items": {"unique": {"order_id"}}}),
    ("SELECT SUM(o.total) FROM orders o JOIN items i ON o.id = i.order_id", {"orders": {}, "items": {}}),
    ("SELECT SUM(o.total) FROM orders o JOIN items i ON o.region = i.region", SHOP),
    # Counting orders per item is what the query asks for
    ("SELECT COUNT(o.id) FROM items i LEFT JOIN orders o ON i.order_id = o.id", SHOP),
    # A CTE that pre-aggregates the many side is not a table with facts: the suggested fix is not flagged
    ("WITH item_counts AS (SELECT order_id, COUNT(*) AS n FROM items GROUP BY order_id) "
     "SELECT SUM(o.total) FROM orders o JOIN item_counts c ON o.id = c.order_id", SHOP),
    # Not known to repeat, e.g. sampled statistics: a plain 1:1 join is not warned about
    ("SELECT SUM(o.total) FROM orders o JOIN shipments s ON o.id = s.order_id", {"orders": {"unique": {"id"}}, "shipments": {}}),
    # Together the equalities fix a known key of items
    ("SELECT SUM(o.total) FROM orders o JOIN items i ON o.id = i.order_id AND i.line_no = 1", LINE_ITEMS),
    ("SELECT SUM(o.total) FROM orders o JOIN items i ON o.id = i.order_id AND 1 = i.line_no", LINE_ITEMS),
    ("SELECT SUM(o.total) FROM orders o JOIN items i ON i.Order_ID = o.id AND i.LINE_NO = o.first_line", LINE_ITEMS),
    # Not a top-level AND: an OR says nothing about which equality holds
    ("SELECT SUM(o.total) FROM orders o JOIN items i ON o.id = i.order_id OR o.code = i.code", SHOP),
    ("SELECT SUM(o.total) FROM orders o JOIN items i ON NOT (o.id = i.order_id)", SHOP),
    # USING joins the same way, but this aggregate is of the many side
    ("SELECT SUM(i.quantity) FROM orders o JOIN items i USING (order_id)", {"orders": {"unique": {"order_id"}}, "items": {"repeated": {"order_id"}}}),
])
def test_review_leaves_aggregates_without_a_fanout_alone(sql, facts):
    assert review_sql(sql, _facts(facts)) == []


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


def test_fanout_table_facts_take_unique_columns_from_the_statistics():
    pytest.importorskip("duckdb")
    from lumen.ai.agents.sql import SQLAgent
    from lumen.ai.table_stats import get_stats_store
    from lumen.sources.duckdb import DuckDBSource

    source = DuckDBSource(tables={
        "orders": "SELECT * FROM (VALUES (1, 100), (2, 200)) t(id, total)",
        "items": "SELECT * FROM (VALUES (1, 'Laptop', 'shipped'), (1, 'Mouse', 'shipped'), (2, 'Keyboard', 'shipped')) t(order_id, item, status)",
    })
    for table in ("orders", "items"):
        get_stats_store().compute(source, table)
    facts = SQLAgent._table_facts(source, ["orders", "items"])
    assert "id" in facts["orders"].unique and "order_id" not in facts["items"].unique
    assert "order_id" in facts["items"].repeated and not facts["orders"].repeated
    sql = "SELECT SUM(o.total) FROM orders o JOIN items i ON o.id = i.order_id"
    assert "may repeat orders rows" in review_sql(sql, facts)[0]
    assert "may repeat orders rows" in review_sql(sql + " AND i.status = 'shipped'", facts)[0]
    assert review_sql(sql + " AND i.item = 'Mouse'", facts) == []


def test_a_having_aggregate_found_in_the_select_list_is_reported_once():
    sql = ("SELECT SUM(o.total) FROM orders o JOIN items i ON o.id = i.order_id "
           "GROUP BY i.item HAVING SUM(o.total) > 1000")
    assert len(review_sql(sql, _facts(SHOP))) == 1


@pytest.mark.parametrize("sql, facts", [
    # Snowflake folds names to upper case: ID in the facts, id in the query, or the other way round
    ("SELECT SUM(o.total) FROM orders o JOIN items i ON o.id = i.order_id", {"orders": {"unique": {"ID"}}, "items": {"repeated": {"ORDER_ID"}}}),
    ("SELECT SUM(O.TOTAL) FROM ORDERS O JOIN ITEMS I ON O.ID = I.ORDER_ID", SHOP),
    ("SELECT SUM(o.total) FROM orders o JOIN items i ON o.ID = i.Order_Id", SHOP),
    ("SELECT SUM(o.total) FROM orders o JOIN items i ON o.id = i.order_id", {"ORDERS": {"unique": {"id"}}, "ITEMS": {"repeated": {"order_id"}}}),
])
def test_review_matches_names_in_any_case(sql, facts):
    (finding,) = review_sql(sql, _facts(facts))
    assert "may repeat" in finding


def test_review_finds_a_fanout_through_using():
    sql = "SELECT SUM(c.balance) FROM customers c JOIN orders o USING (customer_id)"
    facts = {"customers": {"unique": {"customer_id"}}, "orders": {"repeated": {"customer_id"}}}
    (finding,) = review_sql(sql, _facts(facts))
    assert "SUM(c.balance) may repeat customers rows" in finding


def test_fanout_table_facts_know_a_repeat_only_from_exact_statistics():
    pytest.importorskip("duckdb")
    from lumen.ai.agents.sql import SQLAgent
    from lumen.ai.table_stats import get_stats_store
    from lumen.data.stats import SAMPLED
    from lumen.sources.duckdb import DuckDBSource

    source = DuckDBSource(tables={"items": "SELECT * FROM (VALUES (1, 'Laptop'), (1, 'Mouse'), (2, 'Keyboard')) t(order_id, item)"})
    stats = get_stats_store().compute(source, "items")
    assert SQLAgent._table_facts(source, ["items"])["items"].repeated == {"order_id"}
    stats.method = SAMPLED
    assert SQLAgent._table_facts(source, ["items"])["items"].repeated == set()
