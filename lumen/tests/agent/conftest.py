import pytest


@pytest.fixture(scope="module")
def read_only_source(request):
    """Share immutable SQL tables, never the session that reads them."""
    duckdb = pytest.importorskip("lumen.sources.duckdb")
    source = duckdb.DuckDBSource(uri=":memory:", tables=request.module.TABLES.copy())
    yield source
    source.close()


@pytest.fixture
def source(read_only_source):
    read_only_source.clear_cache()
    return read_only_source
