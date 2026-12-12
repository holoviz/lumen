"""
The SQL review of a query against a source's tables: which queries it
describes tables for, and that describing them never blocks the event loop.
"""
import asyncio
import time

import pytest

from lumen.data.sql_review import areview_source_sql, review_source_sql

GEOMETRY = {"geometry": {"format": "geometry", "geographic": True}, "n": {"type": "string"}}


class Places:
    """A source whose schema is cached, so describing its tables costs no query."""

    dialect = "duckdb"

    def get_tables(self):
        return ["places", "parks"]

    def _get_schema_cache(self):
        return {"places": GEOMETRY, "parks": GEOMETRY}

    def get_schema(self, table, limit=None):
        raise AssertionError("The cached schema is enough")

    async def execute_with_timeout(self, sql, timeout, fetch=False):
        raise AssertionError("The cached schema is enough")


class ColdPlaces(Places):
    """A source with nothing cached whose queries take far longer than a review waits."""

    def _get_schema_cache(self):
        return {}

    def get_sql_expr(self, table):
        return f"SELECT * FROM {table}"

    def get_schema(self, table, limit=None):
        time.sleep(5)
        raise AssertionError("get_schema blocks the event loop and also counts the rows")

    async def execute_with_timeout(self, sql, timeout, fetch=False):
        await asyncio.sleep(10)


@pytest.mark.parametrize("sql", [
    "SELECT a.n FROM places a, places b",
    "SELECT a.n FROM places a JOIN places b ON TRUE",
    "SELECT * FROM places, parks",
])
async def test_a_join_without_a_spatial_predicate_is_found_even_on_one_table(sql):
    assert "without a spatial predicate" in review_source_sql(sql, Places())[0]
    assert "without a spatial predicate" in (await areview_source_sql(sql, Places()))[0]


async def test_a_query_without_joins_or_spatial_functions_describes_no_table():
    assert await areview_source_sql("SELECT n FROM places", ColdPlaces()) == []


async def test_a_cold_review_gives_up_in_time_without_blocking_the_event_loop():
    ticks = 0

    async def tick():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    ticker = asyncio.ensure_future(tick())
    start = time.perf_counter()
    try:
        findings = await areview_source_sql("SELECT a.n FROM places a, places b", ColdPlaces(), timeout=0.3)
    finally:
        ticker.cancel()
    assert findings == []
    assert time.perf_counter() - start < 2
    assert ticks >= 10


class SlowListing(ColdPlaces):
    """A source that inspects its database to list its tables, synchronously."""

    def get_tables(self):
        time.sleep(0.5)
        return ["places", "parks"]


class ThreadBound(ColdPlaces):
    """A source bound to one thread, which runs its queries inline."""

    _thread_bound = True
    probed = False

    async def execute_with_timeout(self, sql, timeout, fetch=False):
        # Inline, so it would block the event loop
        self.probed = True


async def test_slow_table_listing_shares_the_review_deadline_off_the_event_loop():
    ticks = 0

    async def tick():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    ticker = asyncio.ensure_future(tick())
    start = time.perf_counter()
    try:
        findings = await areview_source_sql("SELECT a.n FROM places a, places b", SlowListing(), timeout=0.1)
    finally:
        ticker.cancel()
    # Listing inline would hold the loop for the whole 0.5 s, before the ticker ever ran
    assert findings == []
    assert time.perf_counter() - start < 0.4
    assert ticks >= 1


async def test_a_query_shape_the_review_ignores_lists_no_tables():
    class Unlisted(SlowListing):
        def get_tables(self):
            raise AssertionError("Nothing to review, so no tables to list")

    assert await areview_source_sql("SELECT n FROM places", Unlisted()) == []


async def test_a_thread_bound_source_is_not_probed():
    source = ThreadBound()
    assert await areview_source_sql("SELECT a.n FROM places a, places b", source, timeout=0.05) == []
    assert not source.probed
