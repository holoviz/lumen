import sys

import pytest

from lumen.tests.data._fixtures import table_stats_store  # noqa: F401


def pytest_collection_modifyitems(config, items):
    if not sys.platform.startswith("win"):
        return

    for item in items:
        if "duckdb" in item.nodeid.lower() or any("duckdb" in fn for fn in item.fixturenames):
            item.add_marker(pytest.mark.xdist_group("duckdb"))
