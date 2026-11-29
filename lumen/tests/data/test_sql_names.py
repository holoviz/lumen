import pytest

from lumen.data.sql_names import (
    NameProblem, check_names, describe, nearest, source_schema,
)

SCHEMA = {
    "orders": ["id", "customer_id", "total", "order_date", "status"],
    "customers": ["id", "name", "region"],
    "events": None,
}


def names(sql, schema=SCHEMA, dialect="duckdb", **kwargs):
    return [(p.kind, p.name, p.suggestion) for p in check_names(sql, schema, dialect, **kwargs)]


def test_a_valid_query_has_no_problems():
    sql = """
    SELECT c.region, SUM(o.total) AS revenue
    FROM orders o JOIN customers c ON o.customer_id = c.id
    WHERE o.status = 'paid'
    GROUP BY c.region
    ORDER BY revenue DESC
    """
    assert names(sql) == []


def test_an_unknown_table_suggests_the_nearest():
    assert names("SELECT * FROM ordrs") == [("table", "ordrs", "orders")]


def test_an_unknown_table_far_from_any_has_no_suggestion():
    assert names("SELECT * FROM zebra") == [("table", "zebra", None)]


def test_unknown_tables_can_be_left_to_another_check():
    assert names("SELECT * FROM ordrs", check_tables=False) == []


def test_an_unknown_column_suggests_the_nearest_of_its_table():
    problems = check_names("SELECT custmer_id FROM orders", SCHEMA, "duckdb")
    assert problems == [NameProblem("column", "custmer_id", "orders", "customer_id")]
    assert problems[0].message == "orders has no column 'custmer_id'. Did you mean 'customer_id'?"


def test_a_qualified_column_is_checked_against_its_alias_table():
    problems = check_names(
        "SELECT o.region FROM orders o JOIN customers c ON o.customer_id = c.id", SCHEMA, "duckdb"
    )
    assert problems == [NameProblem("column", "region", "orders", None)]
    assert problems[0].message == "orders has no column 'region'."


def test_columns_from_a_joined_table_resolve():
    sql = "SELECT name, total FROM orders JOIN customers ON orders.customer_id = customers.id"
    assert names(sql) == []


def test_an_unqualified_column_missing_from_every_joined_table_is_reported():
    sql = "SELECT regoin FROM orders JOIN customers ON orders.customer_id = customers.id"
    assert names(sql) == [("column", "regoin", "region")]


def test_case_and_quoting_do_not_matter():
    assert names('SELECT "Total", ID FROM "Orders"') == []
    assert names('SELECT "Totl" FROM ORDERS') == [("column", "Totl", "total")]


def test_select_star_and_table_star_pass():
    assert names("SELECT * FROM orders") == []
    assert names("SELECT o.*, c.name FROM orders o, customers c") == []
    assert names("SELECT * EXCLUDE (status) FROM orders") == []


def test_a_cte_shadowing_a_table_uses_the_cte_columns():
    sql = "WITH orders AS (SELECT id AS order_id FROM customers) SELECT order_id FROM orders"
    assert names(sql) == []
    sql = "WITH orders AS (SELECT id AS order_id FROM customers) SELECT total FROM orders"
    assert names(sql) == [("column", "total", None)]


def test_a_cte_with_a_column_list_renames_its_columns():
    sql = "WITH t(a, b) AS (SELECT id, total FROM orders) SELECT a, c FROM t"
    assert names(sql) == [("column", "c", None)]


def test_a_derived_table_exposes_its_projection():
    sql = "SELECT x.n, x.totl FROM (SELECT id AS n, total FROM orders) AS x"
    assert names(sql) == [("column", "totl", "total")]


def test_a_derived_table_over_star_is_not_judged():
    assert names("SELECT x.anything FROM (SELECT * FROM orders) AS x") == []


def test_projection_aliases_can_be_referenced():
    sql = "SELECT status, COUNT(*) AS n FROM orders GROUP BY ALL HAVING n > 1 ORDER BY n"
    assert names(sql) == []


def test_a_correlated_subquery_sees_the_outer_tables():
    sql = """
    SELECT name FROM customers c
    WHERE EXISTS (SELECT 1 FROM orders o WHERE o.customer_id = c.id AND total > 10)
    """
    assert names(sql) == []


def test_a_union_checks_each_branch():
    assert names("SELECT id FROM orders UNION ALL SELECT idd FROM customers") == [("column", "idd", "id")]


def test_a_table_without_a_stored_schema_only_has_its_name_checked():
    assert names("SELECT whatever FROM events") == []
    assert names("SELECT whatever FROM events JOIN orders ON events.id = orders.id") == []


def test_struct_fields_and_lambdas_are_left_alone():
    sql = "SELECT s.field, list_transform(l, x -> x + 1) FROM orders"
    problems = names(sql)
    assert ("column", "field", None) not in problems
    assert all(name != "x" for _, name, _ in problems)


def test_tables_not_looked_at_are_reported():
    sql = "SELECT name FROM customers JOIN orders ON customers.id = orders.customer_id"
    assert names(sql, seen=["orders"]) == [("unseen", "customers", None)]
    assert names(sql, seen=["ORDERS", "Customers"]) == []
    assert names(sql) == []


def test_a_cte_is_never_unseen():
    assert names("WITH t AS (SELECT id FROM orders) SELECT id FROM t", seen=["orders"]) == []


def test_table_functions_are_allowed_only_when_listed():
    sql = "SELECT * FROM read_parquet('orders.parquet')"
    assert names(sql) == []
    assert names(sql, functions=[]) == [("function", "READ_PARQUET('orders.parquet')", None)]
    assert names(sql, functions=["READ_PARQUET('orders.parquet')"]) == []


def test_columns_of_a_table_function_are_not_judged():
    assert names("SELECT anything FROM read_csv('x.csv') AS t") == []


@pytest.mark.parametrize("sql", [
    'SELECT "region", COUNT(*) AS n FROM public.customers GROUP BY 1',
    'SELECT c."Name" FROM customers AS c WHERE c.id::int > 1',
])
def test_postgres(sql):
    assert names(sql, dialect="postgres") == []


def test_postgres_reports_a_misspelt_column():
    assert names('SELECT c."regin" FROM public.customers AS c', dialect="postgres") == [("column", "regin", "region")]


def test_snowflake_upper_case_names_match():
    sql = "SELECT REGION, COUNT(*) FROM DB.SCH.CUSTOMERS WHERE CURRENT_DATE > '2020-01-01' GROUP BY REGION"
    assert names(sql, dialect="snowflake") == []
    assert names("SELECT REGON FROM CUSTOMERS", dialect="snowflake") == [("column", "REGON", "region")]


def test_snowflake_metadata_columns_pass():
    assert names("SELECT METADATA$FILENAME FROM CUSTOMERS", dialect="snowflake") == []


@pytest.mark.parametrize("dialect, sql", [
    ("duckdb", "SELECT rowid, total FROM orders"),
    ("postgres", "SELECT ctid, total FROM orders"),
])
def test_pseudo_columns_pass(dialect, sql):
    assert names(sql, dialect=dialect) == []


def test_sql_that_does_not_parse_has_no_problems():
    assert names("SELECT FROM WHERE (") == []


def test_describe_lists_several_problems():
    problems = check_names("SELECT o.custmer_id, totl FROM orders AS o JOIN ordrs ON TRUE", SCHEMA, "duckdb")
    assert describe(problems) == (
        "The query has names that need fixing:\n"
        "- There is no table 'ordrs'. Did you mean 'orders'?\n"
        "- orders has no column 'custmer_id'. Did you mean 'customer_id'?"
    )
    assert describe(problems[:1]) == "There is no table 'ordrs'. Did you mean 'orders'?"
    assert describe([]) == ""


def test_unseen_message_names_the_table():
    assert NameProblem("unseen", "customers").message.startswith("The query reads 'customers'")


def test_nearest():
    assert nearest("Regoin", ["region", "name"]) == "region"
    assert nearest("zzz", ["region"]) is None


def test_source_schema_reads_stored_columns_only():
    DuckDBSource = pytest.importorskip("lumen.sources.duckdb").DuckDBSource
    source = DuckDBSource(uri=":memory:", tables={"t": "SELECT 1 AS a, 2 AS b", "u": "SELECT 3 AS c"})
    assert source_schema(source) == {"t": None, "u": None}
    source.get_schema("t")
    assert source_schema(source) == {"t": ["a", "b"], "u": None}


def test_source_schema_with_a_query_only_reads_its_tables_columns():
    DuckDBSource = pytest.importorskip("lumen.sources.duckdb").DuckDBSource
    source = DuckDBSource(uri=":memory:", tables={"t": "SELECT 1 AS a", "u": "SELECT 3 AS c"})
    source.get_schema("t")
    source.get_schema("u")
    assert source_schema(source, "SELECT a FROM t") == {"t": ["a"], "u": None}
    assert source_schema(source, "SELECT FROM (") == {"t": None, "u": None}


def test_a_catalog_listing_qualified_tables_matches_bare_names():
    schema = {"db.sch.orders": ["id"], "db.other.orders": ["id"], "db.sch.customers": ["id", "region"]}
    assert names("SELECT regon FROM customers", schema, dialect="snowflake") == [("column", "regon", "region")]
    assert names("SELECT anything FROM orders", schema, dialect="snowflake") == []


PIVOTED = {"orders": ["id", "customer_id", "amount", "region"]}


@pytest.mark.parametrize("dialect, sql", [
    ("duckdb", """SELECT "EU", "US" FROM orders PIVOT (sum(amount) FOR region IN ('EU', 'US'))"""),
    ("duckdb", "SELECT name, value FROM orders UNPIVOT (value FOR name IN (amount, customer_id))"),
    ("duckdb", "PIVOT orders ON region USING sum(amount)"),
    ("snowflake", """SELECT "'EU'" FROM orders PIVOT (sum(amount) FOR region IN ('EU', 'US'))"""),
])
def test_pivot_and_unpivot_columns_are_not_judged(dialect, sql):
    assert names(sql, PIVOTED, dialect=dialect) == []


def test_an_unaliased_cte_projection_is_not_judged():
    sql = 'WITH t AS (SELECT region, sum(amount) FROM orders GROUP BY region) SELECT "sum(amount)" FROM t'
    assert names(sql, PIVOTED) == []
    sql = "WITH t AS (SELECT region, sum(amount) AS total FROM orders GROUP BY region) SELECT totl FROM t"
    assert names(sql, PIVOTED) == [("column", "totl", "total")]


@pytest.mark.parametrize("dialect, sql", [
    ("duckdb", "SELECT * FROM 'penguins.csv'"),
    ("duckdb", "SELECT * FROM 'data/orders.parquet'"),
    ("duckdb", "SELECT table_name FROM information_schema.tables"),
    ("postgres", "SELECT tablename FROM pg_catalog.pg_tables"),
])
def test_files_and_system_catalogs_are_not_tables_of_the_catalog(dialect, sql):
    assert names(sql, dialect=dialect) == []
    assert names(sql, dialect=dialect, seen=["orders"]) == []


def test_a_double_quoted_string_gets_a_hint():
    [problem] = check_names("""SELECT name FROM customers WHERE region = "EU" """, SCHEMA, "duckdb")
    assert problem.message == (
        "customers has no column 'EU'. Double quotes name a column; use single quotes for text: 'EU'."
    )
    [problem] = check_names("SELECT totl FROM orders", SCHEMA, "duckdb")
    assert problem.hint is None
