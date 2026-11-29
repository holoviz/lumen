import gc
import weakref

import pytest

pytest.importorskip("duckdb")

from lumen.agent.data import invalidate_metaset, metaset
from lumen.sources.duckdb import DuckDBSource


async def test_a_cached_metaset_lives_and_dies_with_its_source():
    source = DuckDBSource(uri=":memory:", tables={"t": "SELECT 1 AS x"})
    first = await metaset(source)
    assert await metaset(source) is first
    invalidate_metaset(source)
    assert await metaset(source) is not first

    ref = weakref.ref(source)
    del source, first
    gc.collect()
    assert ref() is None
