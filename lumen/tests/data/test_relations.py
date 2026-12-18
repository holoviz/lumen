import pytest
import sqlglot

from lumen.data.relations import listed_reads, physical_tables


@pytest.mark.parametrize(("sql", "expected"), [
    ("WITH orders AS (SELECT 1 AS id) SELECT * FROM analytics..orders", [("analytics", "", "orders")]),
    ('WITH orders AS (SELECT 1 AS id) SELECT * FROM "ANALYTICS"..orders', [("ANALYTICS", "", "orders")]),
    ("WITH orders AS (SELECT 1 AS id) SELECT * FROM public.orders", [("", "public", "orders")]),
    ("WITH orders AS (SELECT 1 AS id) SELECT * FROM orders", []),
])
def test_physical_tables_keeps_qualified_names_shadowed_by_cte(sql, expected):
    tree = sqlglot.parse_one(sql, read="snowflake")
    assert [(table.catalog, table.db, table.name) for table in physical_tables(tree)] == expected


@pytest.mark.parametrize(("sql", "skip", "expected"), [
    ("WITH orders AS (SELECT 1 AS id) SELECT * FROM analytics..orders", (), {"ANALYTICS.PUBLIC.ORDERS": ["orders"]}),
    ("SELECT * FROM analytics..orders", ("orders",), {"ANALYTICS.PUBLIC.ORDERS": ["orders"]}),
    ("WITH orders AS (SELECT 1 AS id) SELECT * FROM orders", (), {}),
    ("SELECT * FROM orders", ("orders",), {}),
])
def test_listed_reads_keeps_catalog_qualified_snowflake_table(sql, skip, expected):
    tree = sqlglot.parse_one(sql, read="snowflake")
    assert listed_reads(tree, ["ANALYTICS.PUBLIC.ORDERS"], skip=skip) == expected
