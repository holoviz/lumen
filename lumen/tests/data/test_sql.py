from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import sqlglot

from lumen.data.catalog import get_metaset
from lumen.data.sql import (
    EXPLORATION_MAX_ROWS, EXPLORATION_MAX_TOKENS, build_distinct_values_sql,
    execute_distinct_values, execute_exploration_sql,
    format_exploration_result, inline_tables, validate_read_only_sql,
)
from lumen.data.utils import count_tokens


@pytest.mark.parametrize("sql", [
    "SELECT 1",
    "WITH a AS (SELECT 1 AS x) SELECT x FROM a",
    "SELECT 1; -- trailing comment",
    "SELECT * FROM t UNION ALL SELECT * FROM u",
])
def test_validate_read_only_sql_accepts_one_query(sql):
    validate_read_only_sql(sql, "duckdb")


@pytest.mark.parametrize("sql", [
    "SELECT 1; SELECT 2",
    "DELETE FROM t",
    "DROP TABLE t",
    "INSERT INTO t SELECT 1",
    "CREATE TABLE u AS SELECT 1",
    "SELECT * INTO u FROM t",
    "UPDATE t SET a = 1",
])
def test_validate_read_only_sql_rejects_writes_and_several_statements(sql):
    with pytest.raises(ValueError, match="Only one read-only SELECT query is allowed"):
        validate_read_only_sql(sql, "duckdb")


def test_build_distinct_values_sql_fetches_one_extra_row():
    sql = build_distinct_values_sql('SELECT * FROM "t"', "name", "duckdb", limit=3)
    assert "LIMIT 4" in sql
    assert 'GROUP BY "name"' in sql


def test_format_exploration_result_reports_shape_and_sample():
    pytest.importorskip("tabulate")
    result = format_exploration_result(pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}))
    assert result.startswith("2 rows x 2 columns")
    assert "a: int64, b: str" in result
    assert "Sample (all rows):" in result


PEOPLE = pd.DataFrame({"email": ["zed@quarry.example", "ann@vane.example"], "team": ["Xylo", "Quokka"], "pay": [7331, 8642]})


@pytest.mark.parametrize("share", ["schema", "none"])
def test_format_exploration_result_shows_no_values_unless_the_sharing_level_shares_them(monkeypatch, share):
    from lumen.data.sharing import sharing

    monkeypatch.setattr(sharing, "share", share)
    result = format_exploration_result(PEOPLE, capped=True)
    assert result.startswith("at least 2 rows x 3 columns" if share == "schema" else "at least 2 rows\n")
    assert not any(value in result for value in ("quarry", "vane", "Xylo", "Quokka", "7331", "8642"))
    assert f"Data sharing is set to {share!r}" in result
    assert ("pay: int64" in result) is (share == "schema")


def test_format_exploration_result_masks_personal_data(monkeypatch):
    pytest.importorskip("tabulate")
    from lumen.data.sharing import MASK, sharing

    monkeypatch.setattr(sharing, "mask_pii", True)
    result = format_exploration_result(PEOPLE)
    assert "quarry" not in result and "vane" not in result
    assert "email: str" in result and "pay: int64" in result
    assert f"masked columns: email, whose values are withheld as personal data and shown as {MASK}" in result
    assert "Xylo" in result and "7331" in result


@pytest.fixture
def masking(monkeypatch):
    from lumen.data.sharing import sharing

    monkeypatch.setattr(sharing, "mask_pii", True)


@pytest.mark.parametrize("sql", [
    "SELECT full_name AS person, pay FROM people",
    "WITH e AS (SELECT full_name AS p, pay FROM people) SELECT upper(p) AS person, pay FROM e",
    "SELECT * FROM (SELECT full_name AS person, pay FROM people)",
])
def test_a_column_renamed_from_personal_data_is_masked(masking, sql):
    from lumen.data.sql import disclosure

    frame = pd.DataFrame({"person": ["Zebulon Quarry"], "pay": [7331]})
    shown = disclosure(frame, sql)
    assert shown.labels and shown.masked == {"person"}
    pytest.importorskip("tabulate")
    result = format_exploration_result(frame, shown=shown)
    assert "Zebulon" not in result and "7331" in result
    assert "masked columns: person" in result


def test_a_count_of_personal_data_is_not_masked(masking):
    from lumen.data.sql import disclosure

    frame = pd.DataFrame({"team": ["Xylo"], "people": [3]})
    shown = disclosure(frame, "SELECT team, COUNT(DISTINCT email) AS people FROM staff GROUP BY team")
    assert shown.masked == set()


def test_a_wide_result_is_qualified_once_for_all_its_columns(masking, monkeypatch):
    from sqlglot.optimizer import qualify

    from lumen.data.sql import disclosure

    calls = []
    original = qualify.qualify
    monkeypatch.setattr(qualify, "qualify", lambda *args, **kwargs: (calls.append(1), original(*args, **kwargs))[1])
    aliases = [f"pay AS pay_{i}" for i in range(60)]
    frame = pd.DataFrame({"person": ["Zebulon Quarry"], **{f"pay_{i}": [7331] for i in range(60)}, "ghost": [1]})
    shown = disclosure(frame, f"SELECT full_name AS person, {', '.join(aliases)} FROM people")
    assert len(calls) == 1
    assert shown.masked == {"person", "ghost"}


@pytest.mark.parametrize("sql", [
    "PIVOT people ON full_name USING count(*)",
    "SELECT * FROM people PIVOT (count(*) FOR full_name IN ('Zebulon Quarry'))",
])
def test_a_pivot_over_personal_data_withholds_its_columns(masking, sql):
    from lumen.data.sql import disclosure

    frame = pd.DataFrame({"Zebulon Quarry": [1], "Ottilie Vane": [1]})
    shown = disclosure(frame, sql)
    assert not shown.labels
    result = format_exploration_result(frame, shown=shown)
    assert result.startswith("1 rows\n") and "Zebulon" not in result and "Ottilie" not in result


def test_a_pivot_withholds_its_columns_at_schema(monkeypatch):
    from lumen.data.sharing import sharing
    from lumen.data.sql import disclosure, exploration_shape

    monkeypatch.setattr(sharing, "share", "schema")
    frame = pd.DataFrame({"Xylograph Ltd": [2], "Quokka Works": [1]})
    result = format_exploration_result(frame, shown=disclosure(frame, "PIVOT people ON employer USING count(*)"))
    assert "Xylograph" not in result and "Quokka" not in result
    assert exploration_shape(result) == (1, None, False)
    assert exploration_shape(f"Placed SQL node 'x' (capped at 50 rows): {result}") == (1, None, False)
    assert exploration_shape("Placed SQL node 'x' (capped at 50 rows): 50 rows x 2 columns") == (50, 2, False)
    # An unpivot or no pivot keeps the columns, whose names come from the query
    assert disclosure(frame, "SELECT employer FROM people").labels


@pytest.mark.parametrize("share", ["schema", "none"])
def test_the_withheld_note_does_not_claim_the_user_sees_the_result(monkeypatch, share):
    from lumen.data.sharing import sharing

    monkeypatch.setattr(sharing, "share", share)
    result = format_exploration_result(PEOPLE)
    assert "the user sees" not in result and "in full" not in result
    assert "place one if they need to see this result" in result


def test_model_error_redacts_urls_and_keeps_the_message_while_values_are_shared():
    from lumen.data.utils import model_error

    error = RuntimeError("HTTP 403 for https://user:hunter2@data.example/x.csv?key=s3cr3t")
    text = model_error(error)
    assert "hunter2" not in text and "s3cr3t" not in text and "HTTP 403" in text
    assert len(model_error(RuntimeError("x" * 5000))) <= 1000


@pytest.mark.parametrize("setting", [("share", "schema"), ("share", "none"), ("mask_pii", True)])
def test_model_error_withholds_the_engine_message_when_values_are_withheld(monkeypatch, setting):
    from lumen.data.sharing import sharing
    from lumen.data.utils import model_error

    monkeypatch.setattr(sharing, *setting)
    text = model_error(RuntimeError("Conversion Error: Could not convert string 'Zebulon Quarry' to INT32 "
                                    "reading https://user:hunter2@data.example/x.csv"))
    assert "Zebulon" not in text and "hunter2" not in text and "data.example" not in text
    assert "could not be converted" in text


@pytest.mark.parametrize("setting", [("share", "schema"), ("share", "none"), ("mask_pii", True)])
async def test_a_failed_exploration_query_quotes_no_values_when_values_are_withheld(duckdb_sources, monkeypatch,
                                                                                   setting):
    from lumen.data.sharing import sharing
    from lumen.data.sql import ExplorationError, fetch_exploration_result

    monkeypatch.setattr(sharing, *setting)
    with pytest.raises(ExplorationError) as error:
        await fetch_exploration_result(
            None, "SELECT CAST(gender AS INTEGER) FROM people", sources=duckdb_sources, timeout=10
        )
    assert "Female" not in str(error.value) and "could not be converted" in str(error.value)


@pytest.fixture
def duckdb_sources():
    pytest.importorskip("duckdb")
    from lumen.sources.duckdb import DuckDBSource

    source = DuckDBSource(tables={
        "people": """
            SELECT * FROM (VALUES (1, 'Female'), (2, 'Male'), (3, 'Female')) AS t(id, gender)
        """,
        "numbers": f"SELECT range AS n FROM range({EXPLORATION_MAX_ROWS + 5})",
    })
    yield {(source.name, "people"): source, (source.name, "numbers"): source}
    source.close()


async def test_execute_exploration_sql_runs_a_read_only_query(duckdb_sources):
    pytest.importorskip("tabulate")
    result = await execute_exploration_sql(None, "SELECT gender FROM people", sources=duckdb_sources)
    assert result.startswith("3 rows x 1 columns")


async def test_execute_exploration_sql_caps_the_rows_it_reads(duckdb_sources):
    pytest.importorskip("tabulate")
    result = await execute_exploration_sql(None, "SELECT n FROM numbers", sources=duckdb_sources)
    assert result.startswith(f"at least {EXPLORATION_MAX_ROWS} rows x 1 columns")


async def test_execute_exploration_sql_refuses_writes(duckdb_sources):
    result = await execute_exploration_sql(None, "DROP TABLE people", sources=duckdb_sources)
    assert result.startswith("SQL parse/clean error")


async def test_execute_distinct_values_counts_values(duckdb_sources):
    result = await execute_distinct_values("people", "gender", sources=duckdb_sources)
    assert result.splitlines() == [
        "Values of 'gender' in 'people', most frequent first (value: rows):",
        "- 'Female': 2",
        "- 'Male': 1",
    ]


ORDERS = [("Ada", "east", 50, "paid"), ("Bo", "east", 15, "paid"), ("Cy", "west", 40, "paid"), ("Ada", "east", 7, "open")]

RESULTS = {
    "paid": "SELECT customer, region, amount FROM orders WHERE status = 'paid'",
    "by_region": "SELECT region, SUM(amount) AS total FROM paid GROUP BY region",
    "top": (
        "WITH ranked AS (SELECT region, total, RANK() OVER (ORDER BY total DESC) AS r FROM by_region) "
        "SELECT region, total FROM ranked WHERE r = 1"
    ),
}


@pytest.fixture(params=["duckdb", "sqlite"])
def engine(request):
    if request.param == "duckdb":
        duckdb = pytest.importorskip("duckdb")
        conn = duckdb.connect()
    else:
        import sqlite3
        conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE orders (customer TEXT, region TEXT, amount INTEGER, status TEXT)")
    conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", ORDERS)
    conn.execute("CREATE TABLE ranked (x INTEGER)")
    conn.execute("INSERT INTO ranked VALUES (1)")
    yield request.param, lambda sql: [tuple(row) for row in conn.execute(sql).fetchall()]
    conn.close()


def test_inline_tables_leaves_a_query_reading_none_of_them_as_written():
    sql = "SELECT  customer FROM orders -- a comment"
    assert inline_tables(sql, RESULTS, "duckdb") == sql


def test_inline_tables_runs_a_chain_on_the_base_tables(engine):
    dialect, run = engine
    sql = inline_tables("SELECT region, total FROM by_region ORDER BY region", RESULTS, dialect)
    assert sql.startswith("WITH paid AS")
    assert sql.index("paid AS") < sql.index("by_region AS")
    assert run(sql) == [("east", 65), ("west", 40)]


def test_inline_tables_hoists_a_definitions_with_and_renames_its_ctes_clashing_with_a_table(engine):
    dialect, run = engine
    sql = inline_tables("SELECT top.region, ranked.x FROM top, ranked", RESULTS, dialect)
    assert sql.count("WITH") == 1
    assert "ranked_1 AS" in sql
    assert run(sql) == [("east", 1)]


def test_inline_tables_joins_two_definitions_sharing_an_upstream_once(engine):
    dialect, run = engine
    tables = {**RESULTS, "customers": "SELECT region, COUNT(DISTINCT customer) AS n FROM paid GROUP BY region"}
    sql = inline_tables(
        "SELECT c.region, c.n, b.total FROM customers AS c JOIN by_region AS b ON c.region = b.region ORDER BY 1",
        tables, dialect,
    )
    assert sql.count("paid AS") == 1
    assert run(sql) == [("east", 2, 65), ("west", 1, 40)]


def test_inline_tables_keeps_the_querys_own_ctes_and_renames_a_definition_they_shadow(engine):
    dialect, run = engine
    sql = inline_tables(
        "WITH paid AS (SELECT * FROM paid WHERE amount > 20) SELECT paid.customer FROM paid ORDER BY 1",
        RESULTS, dialect,
    )
    assert "paid_1 AS" in sql
    assert "FROM paid_1 AS paid" in sql
    assert run(sql) == [("Ada",), ("Cy",)]


def test_inline_tables_does_not_inline_a_name_bound_to_a_cte():
    sql = "WITH by_region AS (SELECT 1 AS x FROM orders) SELECT * FROM by_region"
    assert inline_tables(sql, RESULTS, "duckdb") == sql


def test_inline_tables_reads_definitions_inside_subqueries(engine):
    dialect, run = engine
    sql = inline_tables(
        "SELECT customer FROM orders WHERE region IN (SELECT region FROM top) GROUP BY customer ORDER BY 1",
        RESULTS, dialect,
    )
    assert run(sql) == [("Ada",), ("Bo",)]


def test_inline_tables_keeps_a_recursive_with_recursive():
    tables = {"seq": "WITH RECURSIVE n AS (SELECT 1 AS i UNION ALL SELECT i + 1 FROM n WHERE i < 3) SELECT i FROM n"}
    duckdb = pytest.importorskip("duckdb")
    sql = inline_tables("SELECT SUM(i) FROM seq", tables, "duckdb")
    assert sql.startswith("WITH RECURSIVE")
    assert duckdb.sql(sql).fetchall() == [(6,)]


def test_inline_tables_raises_on_a_cycle():
    with pytest.raises(ValueError, match="cycle: a -> b -> a"):
        inline_tables("SELECT * FROM a", {"a": "SELECT * FROM b", "b": "SELECT * FROM a"})


@pytest.mark.parametrize("dialect", ["postgres", "snowflake", "bigquery", "tsql"])
def test_inline_tables_writes_one_with_clause_in_other_dialects(dialect):
    sql = inline_tables("SELECT region, total FROM top", RESULTS, dialect)
    parsed = sqlglot.parse_one(sql, read=dialect)
    assert len(list(parsed.find_all(sqlglot.exp.With))) == 1
    assert [cte.alias for cte in parsed.find_all(sqlglot.exp.CTE)] == ["paid", "by_region", "ranked", "top"]


def test_inline_tables_keeps_the_order_distinct_on_depends_on():
    duckdb = pytest.importorskip("duckdb")
    conn = duckdb.connect()
    conn.execute("CREATE TABLE orders AS SELECT * FROM (VALUES ('Ada', 50), ('Ada', 7), ('Bo', 15), ('Bo', 40)) AS t(customer, amount)")
    tables = {"biggest": "SELECT DISTINCT ON (customer) customer, amount FROM orders ORDER BY customer, amount DESC"}
    sql = inline_tables("SELECT * FROM biggest ORDER BY customer", tables, "duckdb")
    assert "ORDER BY customer, amount DESC" in sql
    for _ in range(5):
        assert conn.execute(sql).fetchall() == [("Ada", 50), ("Bo", 40)]


def test_inline_tables_keeps_an_order_by_in_other_dialects():
    sql = inline_tables("SELECT * FROM ordered", {"ordered": "SELECT a FROM t ORDER BY a"}, "postgres")
    assert "ORDER BY a" in sql and "OFFSET" not in sql


@pytest.mark.parametrize("dialect", ["tsql", "mssql"])
def test_inline_tables_makes_a_ctes_order_by_legal_on_sql_server(dialect):
    tables = {
        "by_region": "SELECT region, SUM(amount) AS total FROM orders GROUP BY region ORDER BY total DESC",
        "top": "SELECT TOP 1 region FROM by_region ORDER BY total DESC",
    }
    sql = inline_tables("SELECT region FROM top", tables, dialect)
    by_region, top = (cte.this for cte in sqlglot.parse_one(sql, read=dialect).find_all(sqlglot.exp.CTE))
    assert by_region.sql(dialect=dialect).endswith("ORDER BY total DESC OFFSET 0 ROWS")
    assert top.sql(dialect=dialect).startswith("SELECT TOP 1") and "OFFSET" not in top.sql(dialect=dialect)


def test_inline_tables_quotes_an_alias_referenced_quoted():
    sql = inline_tables(
        'SELECT "Paid".customer FROM "Paid" JOIN paid AS p ON TRUE',
        {"Paid": "SELECT customer FROM orders WHERE status = 'paid'"}, "postgres",
    )
    assert 'WITH "Paid" AS' in sql
    assert 'FROM "Paid" JOIN "Paid" AS p' in sql


def test_inline_tables_quotes_mixed_case_names_so_they_run(engine):
    dialect, run = engine
    sql = inline_tables('SELECT COUNT(*) FROM "Paid"', {"Paid": RESULTS["paid"]}, dialect)
    assert run(sql) == [(3,)]


def test_inline_tables_reads_the_table_a_definition_is_named_after(engine):
    dialect, run = engine
    tables = {"orders": "SELECT * FROM orders WHERE status = 'paid'"}
    sql = inline_tables("SELECT COUNT(*) FROM orders", tables, dialect)
    assert "orders_1 AS" in sql
    assert run(sql) == [(3,)]


@pytest.fixture
def values_source():
    pytest.importorskip("duckdb")
    from lumen.sources.duckdb import DuckDBSource

    source = DuckDBSource(tables={
        "people": """
            SELECT * FROM (VALUES (1, 'Female', 10), (2, 'female ', 20), (3, 'Male', 30),
                                  (4, 'Female', 40), (5, NULL, 50)) AS t(id, "Gender", score)
        """,
    })
    yield source
    source.close()


@pytest.fixture
def values_sources(values_source):
    return {(values_source.name, "people"): values_source}


async def test_distinct_values_counts_and_formats_values(values_source, values_sources):
    metaset = await get_metaset([values_source], ["people"])
    result = await execute_distinct_values("people", "gender", sources=values_sources, metaset=metaset)
    assert result.splitlines() == [
        "Values of 'Gender' in 'people', most frequent first (value: rows):",
        "- 'Female': 2",
        "- 'Male': 1",
        "- 'female ': 1",
        "- NULL: 1",
    ]


async def test_distinct_values_filters_case_insensitively_and_reports_truncation(values_sources):
    result = await execute_distinct_values("PEOPLE", "Gender", like="fem", sources=values_sources, limit=1)
    assert "- 'Female': 2" in result
    assert "'female '" not in result
    assert "More than 1 values match" in result


async def test_distinct_values_unknown_column_lists_closest(values_source, values_sources):
    metaset = await get_metaset([values_source], ["people"])
    result = await execute_distinct_values("people", "gendr", sources=values_sources, metaset=metaset)
    assert result.startswith("Unknown column 'gendr'. Closest matches: Gender.")


def test_distinct_values_sql_transpiles_ilike():
    sql = build_distinct_values_sql('SELECT * FROM "t"', "name", "sqlite", like="ab")
    assert "ILIKE" not in sql.upper()
    assert "LIKE" in sql.upper()
    sqlglot.parse_one(sql, read="sqlite")


async def test_exploration_sql_resolves_source_references(values_source, values_sources):
    pytest.importorskip("tabulate")
    from lumen.sources.duckdb import DuckDBSource

    other = DuckDBSource(tables={"other": "SELECT 1 AS x"})
    sources = {**values_sources, (other.name, "other"): other}
    for reference in (values_source.name.lower(), "people", "source/people"):
        result = await execute_exploration_sql(reference, "SELECT COUNT(*) AS n FROM people", sources=sources)
        assert "1 rows x 1 columns" in result
    result = await execute_exploration_sql(None, "SELECT 1", sources=sources)
    assert "pass `source`" in result


def _duckdb_source(tables, **params):
    pytest.importorskip("duckdb")
    from lumen.sources.duckdb import DuckDBSource

    return DuckDBSource(tables=tables, **params)


@pytest.mark.parametrize("backend", [None, "polars", "pyarrow"])
async def test_sql_exploration_caps_fetched_rows(backend):
    if backend:
        pytest.importorskip(backend)
    pytest.importorskip("tabulate")
    source = _duckdb_source({"numbers": "SELECT i FROM range(5000) AS t(i)"}, dataframe_backend=backend)
    with patch.object(source, "execute_with_timeout", wraps=source.execute_with_timeout) as execute:
        result = await execute_exploration_sql(source.name, "SELECT i FROM numbers", sources={(source.name, "numbers"): source})
    assert f"at least {EXPLORATION_MAX_ROWS} rows" in result
    assert "LIMIT" in execute.call_args.args[0].upper()


@pytest.mark.parametrize("query", ["SELECT 1; DROP TABLE numbers", "DELETE FROM numbers", "WITH x AS (DELETE FROM numbers) SELECT * FROM x", "SELECT * INTO temp FROM numbers", 'SELECT "unterminated FROM numbers'])
async def test_sql_exploration_rejects_non_read_only(query):
    source = _duckdb_source({"numbers": "SELECT 1 AS i"})
    with patch.object(source, "execute_with_timeout", wraps=source.execute_with_timeout) as execute:
        result = await execute_exploration_sql(source.name, query, sources={(source.name, "numbers"): source})
    assert "error" in result.lower() or "read-only" in result.lower()
    execute.assert_not_called()


@pytest.mark.parametrize("query", [
    "SELECT * FROM numbers; -- trailing note",
    "PIVOT numbers ON k USING SUM(i)",
    "UNPIVOT (SELECT 1 AS a, 2 AS b) ON a, b INTO NAME n VALUE x",
])
async def test_sql_exploration_accepts_read_only_statements(query):
    pytest.importorskip("tabulate")
    source = _duckdb_source({"numbers": "SELECT 'a' AS k, 1 AS i"})
    result = await execute_exploration_sql(source.name, query, sources={(source.name, "numbers"): source})
    assert result.splitlines()[0].endswith(" columns")


def _exploration_frame(n_rows=53, n_cols=7):
    rng = np.random.default_rng(0)
    data = {"station_id": [f"ST{i:04d}" for i in range(n_rows)]}
    for c in range(n_cols - 1):
        data[f"metric_{c}"] = rng.uniform(0, 100, n_rows).round(4)
    return pd.DataFrame(data)


def test_format_exploration_result_reports_full_shape():
    """The true row count is stated, so no follow-up COUNT(*) is needed."""
    pytest.importorskip("tabulate")
    result = format_exploration_result(_exploration_frame())
    assert "53 rows x 7 columns" in result
    assert "first 5 of 53 rows" in result


def test_format_exploration_result_stays_within_budget():
    pytest.importorskip("tabulate")
    wide = _exploration_frame(n_rows=100_000, n_cols=40)
    result = format_exploration_result(wide)
    assert count_tokens(result) <= EXPLORATION_MAX_TOKENS
    assert "100000 rows x 40 columns" in result
    assert "showing the first 25 columns" in result


def test_format_exploration_result_is_far_cheaper_than_full_dump():
    """The preview must cost a fraction of the old 50-row aligned to_string dump."""
    pytest.importorskip("tabulate")
    df = _exploration_frame()
    old = df.head(100).to_string(max_cols=25, max_rows=50)
    new = format_exploration_result(df)
    assert count_tokens(new) < count_tokens(old) / 3


def test_format_exploration_result_empty_frame():
    result = format_exploration_result(_exploration_frame(n_rows=0))
    assert "0 rows x 7 columns" in result
    assert "no rows" in result


async def test_sql_exploration_reports_timeout():
    source = _duckdb_source({"t": "SELECT 1 AS a"})
    slow = "SELECT COUNT(*) AS n FROM range(100000000) a, range(100000000) b"
    result = await execute_exploration_sql(source.name, slow, sources={(source.name, "t"): source}, timeout=0.1)
    assert result == "QueryTimeoutError: The query did not finish within 0.1 seconds."


async def test_sql_exploration_error_hides_limit_wrapper():
    source = _duckdb_source({"t": "SELECT 1 AS a"})
    result = await execute_exploration_sql(source.name, "SELECT nope FROM t", sources={(source.name, "t"): source})

    assert "subquery" not in result
    query_line, caret_line = next(
        (line, following) for line, following in zip(result.splitlines(), result.splitlines()[1:], strict=False)
        if "SELECT nope FROM t" in line
    )
    assert caret_line.index("^") == query_line.index("nope")
