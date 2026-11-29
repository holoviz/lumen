import sys

from importlib.util import find_spec
from pathlib import Path

import pytest

if find_spec("panel_flowdash") is None:
    # panel-flowdash needs Python 3.12; test_import checks Lumen's metadata without it.
    collect_ignore = [p.name for p in Path(__file__).parent.glob("test_*.py") if p.name != "test_import.py"]

TABLES = {"sales": "SELECT * FROM (VALUES ('A', 10), ('B', 20), ('A', 5)) AS t(category, amount)"}


@pytest.fixture(autouse=True)
def release_selection_links():
    """
    Unlink the selection links a test's charts made, as the editor does when it
    removes a node. A link keeps its chart, the dashboard and its sources alive,
    so dashboards a test drops would otherwise hold their DuckDB threads for good.
    """
    yield
    selection = sys.modules.get("panel_flowdash.selection")
    links = getattr(selection, "_LINKS", None)
    release = getattr(selection, "release_links", None)
    if links is None or release is None:
        return
    for component in list(links):
        release(component)


@pytest.fixture
def executed(monkeypatch):
    """The statements DuckDB sources fetch results for, whitespace collapsed."""
    duckdb_source = pytest.importorskip("lumen.sources.duckdb")
    queries = []
    fetch = duckdb_source.DuckDBSource._fetch_df

    def logged(self, cursor, sql, *args, **kwargs):
        queries.append(" ".join(str(sql).split()))
        return fetch(self, cursor, sql, *args, **kwargs)

    monkeypatch.setattr(duckdb_source.DuckDBSource, "_fetch_df", logged)
    return queries


@pytest.fixture
def source():
    duckdb_source = pytest.importorskip("lumen.sources.duckdb")
    return duckdb_source.DuckDBSource(uri=":memory:", tables=TABLES)
