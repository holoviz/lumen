import pytest

from lumen.data.stats import TableStatsStore, set_stats_store

SALES_TABLES = {"sales": "SELECT * FROM (VALUES ('A', 10), ('B', 20), ('A', 5)) AS t(category, amount)"}


@pytest.fixture(scope="module")
def read_only_source(request):
    if not hasattr(request.module, "TABLES"):
        yield None
        return
    duckdb = pytest.importorskip("lumen.sources.duckdb")
    source = duckdb.DuckDBSource(uri=":memory:", tables=request.module.TABLES.copy())
    yield source
    source.close()


@pytest.fixture(name="source")
def duckdb_source(read_only_source):
    if read_only_source is None:
        duckdb = pytest.importorskip("lumen.sources.duckdb")
        source = duckdb.DuckDBSource(uri=":memory:", tables=SALES_TABLES.copy())
    else:
        # Reuse the connection and views, not another test's tables or schema cache.
        source = read_only_source.create_sql_expr_source({}, materialize=False)
    yield source
    source.close()


@pytest.fixture(autouse=True)
def table_stats_store():
    """A fresh statistics store per test that never touches the user cache."""
    store = TableStatsStore(cache_dir=None)
    set_stats_store(store)
    yield store
    set_stats_store(None)
