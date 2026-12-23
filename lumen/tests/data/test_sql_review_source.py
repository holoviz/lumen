"""
The SQL review of a query against a source's tables: which queries it
describes tables for, and that describing them never blocks the event loop.
"""
import asyncio
import time

import pytest

from lumen.data.sql_review import (
    TableFacts, _read_tables, _unpredicated_joins, areview_source_sql,
    review_source_sql,
)

GEOMETRY = {"geometry": {"format": "geometry", "geographic": True}, "n": {"type": "string"}}


class Places:
    """A source whose schema is cached, so describing its tables costs no query; it records any it is asked."""

    dialect = "duckdb"

    def __init__(self):
        self.calls = []

    def get_tables(self):
        return ["places", "parks"]

    def _get_schema_cache(self):
        return {"places": GEOMETRY, "parks": GEOMETRY}

    def get_schema(self, table, limit=None):
        self.calls.append("get_schema")

    async def execute_with_timeout(self, sql, timeout, fetch=False):
        self.calls.append("execute")


class ColdPlaces(Places):
    """A source with nothing cached whose queries take far longer than a review waits."""

    def _get_schema_cache(self):
        return {}

    def get_sql_expr(self, table):
        return f"SELECT * FROM {table}"

    def get_schema(self, table, limit=None):
        self.calls.append("get_schema")
        time.sleep(5)

    async def execute_with_timeout(self, sql, timeout, fetch=False):
        self.calls.append("execute")
        await asyncio.sleep(10)


async def ticks_during(review):
    ticks = 0

    async def tick():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    ticker = asyncio.ensure_future(tick())
    start = time.perf_counter()
    try:
        findings = await review
    finally:
        ticker.cancel()
    return findings, time.perf_counter() - start, ticks


@pytest.mark.parametrize("sql", [
    "SELECT a.n FROM places a, places b",
    "SELECT a.n FROM places a JOIN places b ON TRUE",
    "SELECT * FROM places, parks",
    "SELECT a.n FROM PLACES a, PLACES b",
    "SELECT a.n FROM Places a JOIN places b ON TRUE",
    "WITH places AS (SELECT a.n, a.geometry FROM places a, places b) SELECT n FROM places",
])
async def test_a_join_without_a_spatial_predicate_is_found_even_on_one_table(sql):
    source = Places()
    assert "without a spatial predicate" in review_source_sql(sql, source)[0]
    assert "without a spatial predicate" in (await areview_source_sql(sql, source))[0]
    assert source.calls == []


@pytest.mark.parametrize(("sql", "read", "found"), [
    ("SELECT a.n FROM PLACES a, PLACES b", ["places"], True),
    ("WITH places AS (SELECT a.n FROM places a, places b) SELECT n FROM places", ["places"], True),
    ("WITH places AS (SELECT n FROM parks) SELECT a.n FROM places a, places b", ["parks"], False),
])
def test_the_review_helpers_resolve_names_as_sql_scopes_them(sql, read, found):
    import sqlglot

    tree = sqlglot.parse_one(sql, read="duckdb")
    assert _read_tables(tree, ["places", "parks"]) == read
    facts = {name: TableFacts(geometry={"geometry": True}) for name in ("places", "parks")}
    assert bool(_unpredicated_joins(tree, facts)) == found


async def test_a_query_without_joins_or_spatial_functions_describes_no_table():
    source = ColdPlaces()
    assert await areview_source_sql("SELECT n FROM places", source) == []
    assert source.calls == []


async def test_a_cold_review_gives_up_in_time_without_blocking_the_event_loop():
    findings, elapsed, ticks = await ticks_during(
        areview_source_sql("SELECT a.n FROM places a, places b", ColdPlaces(), timeout=0.3))
    assert findings == []
    assert elapsed < 2
    assert ticks >= 10


class MixedPlaces(ColdPlaces):
    """A cold source with a third, nonspatial table whose probe outlasts the review."""

    def get_tables(self):
        return ["places", "parks", "others"]


async def test_a_review_probes_only_the_tables_it_is_allowed(monkeypatch):
    from lumen.data import sql_review

    probed = []

    async def probe(source, sql, timeout):
        probed.append(sql)
        return {"geometry": True}

    monkeypatch.setattr(sql_review, "_probed_geometry", probe)
    await areview_source_sql("SELECT a.n FROM places a, others c", MixedPlaces(), allowed={"places"})
    assert probed and not any("others" in sql for sql in probed), probed


def shorten_probing(monkeypatch, seconds):
    """
    Gives the probes ``seconds`` from when probing starts, or the review's own
    deadline when ``seconds`` is None. The review's deadline also covers the
    reads before probing, which a loaded runner can stretch, so tests that
    need a short deadline shorten only what is left for probing.
    """
    from lumen.data import sql_review

    results_by = sql_review.results_by

    async def short_probing(work, deadline):
        now = asyncio.get_running_loop().time()
        assert now < deadline <= now + 30
        return await results_by(work, deadline if seconds is None else now + seconds)

    monkeypatch.setattr(sql_review, "results_by", short_probing)


@pytest.mark.parametrize("cancel", [False, True])
async def test_a_slow_probe_keeps_the_facts_of_the_probes_that_finished(monkeypatch, cancel):
    from lumen.data import sql_review

    stopped = []
    started = asyncio.Event()

    async def probed(source, sql, timeout):
        if "others" not in sql:
            return {"geometry": True}
        started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            stopped.append(sql)
            raise

    monkeypatch.setattr(sql_review, "_probed_geometry", probed)
    shorten_probing(monkeypatch, None if cancel else 0.3)
    review = areview_source_sql("SELECT a.n FROM places a, places b, others c", MixedPlaces(), timeout=30)
    if cancel:
        task = asyncio.ensure_future(review)
        await asyncio.wait_for(started.wait(), 10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        findings = await review
        assert any("without a spatial predicate" in finding for finding in findings), findings
    assert len(stopped) == 1


async def test_a_probe_that_returns_after_the_deadline_is_dropped(monkeypatch):
    from lumen.data import sql_review

    async def probed(source, sql, timeout):
        if "others" not in sql:
            return {"geometry": True}
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            # Returns geometry late instead of stopping
            return {"geometry": True}

    monkeypatch.setattr(sql_review, "_probed_geometry", probed)
    shorten_probing(monkeypatch, 0.3)
    facts = await sql_review.source_table_facts(MixedPlaces(), ["places", "others"], timeout=30)
    assert facts["places"].geometry == {"geometry": True}
    assert facts["others"].geometry == {}


async def test_bounded_work_retrieves_every_error_also_when_its_caller_is_cancelled(caplog):
    import gc

    from lumen.data.utils import results_by

    loop = asyncio.get_running_loop()

    async def fails():
        await asyncio.sleep(0.01)
        raise RuntimeError("probe failed")

    async def late():
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            await asyncio.sleep(0.05)
            return "late"

    assert await results_by({"ok": asyncio.sleep(0, "ok"), "fails": fails(), "late": late()}, loop.time() + 0.1) == {
        "ok": "ok"}
    task = asyncio.ensure_future(results_by({"fails": fails(), "late": late()}, loop.time() + 5))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0.1)
    gc.collect()
    assert "exception was never retrieved" not in caplog.text


async def test_bounded_work_drops_work_cancelled_at_the_deadline_that_returns_on_the_same_tick(monkeypatch):
    from lumen.data.utils import results_by

    loop = asyncio.get_running_loop()
    # A coarse clock: everything happens on the same tick as the deadline
    monkeypatch.setattr(loop, "time", lambda: 100.0)

    async def ready():
        return "ready"

    async def late():
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            return "late"

    assert await results_by({"ready": ready(), "late": late()}, 100.0) == {"ready": "ready"}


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
    findings, elapsed, ticks = await ticks_during(
        areview_source_sql("SELECT a.n FROM places a, places b", SlowListing(), timeout=0.1))
    # Listing inline would hold the loop for the whole 0.5 s, before the ticker ever ran
    assert findings == []
    assert elapsed < 0.4
    assert ticks >= 1


async def test_a_query_shape_the_review_ignores_lists_no_tables():
    class Unlisted(SlowListing):
        def get_tables(self):
            self.calls.append("get_tables")
            return super().get_tables()

    source = Unlisted()
    assert await areview_source_sql("SELECT n FROM places", source) == []
    assert source.calls == []


async def test_a_thread_bound_source_is_not_probed():
    source = ThreadBound()
    assert await areview_source_sql("SELECT a.n FROM places a, places b", source, timeout=0.05) == []
    assert not source.probed


class SlowExpression(ColdPlaces):
    """A source that builds its tables' SQL synchronously and slowly, e.g. by inspecting a database."""

    def get_sql_expr(self, table):
        self.calls.append("get_sql_expr")
        time.sleep(0.25)
        return f"SELECT * FROM {table}"


class SlowThreadBound(ThreadBound):
    """A source bound to one thread whose table listing and table SQL block."""

    def get_tables(self):
        self.calls.append("get_tables")
        time.sleep(0.25)
        return ["places", "parks"]

    def get_sql_expr(self, table):
        self.calls.append("get_sql_expr")
        time.sleep(0.25)
        return f"SELECT * FROM {table}"


async def test_slow_table_sql_shares_the_review_deadline_off_the_event_loop():
    findings, elapsed, ticks = await ticks_during(
        areview_source_sql("SELECT a.n FROM places a, places b", SlowExpression(), timeout=0.05))
    assert findings == []
    assert elapsed < 0.2
    assert ticks >= 2


async def test_a_thread_bound_source_is_reviewed_from_its_cached_schema_alone():
    findings, elapsed, _ = await ticks_during(
        areview_source_sql("SELECT a.n FROM places a, places b", SlowThreadBound(), timeout=0.05))
    assert findings == [] and elapsed < 0.1

    class CachedThreadBound(SlowThreadBound):
        _schema_cache = {"places": GEOMETRY}

    source = CachedThreadBound()
    findings = await areview_source_sql("SELECT a.n FROM places a, places b", source, timeout=0.05)
    assert "without a spatial predicate" in findings[0] and not source.probed and source.calls == []


class SlowUnits(ColdPlaces):
    """A source whose column units are slow to read."""

    def column_units(self, table):
        time.sleep(0.25)
        return {}


class SlowSchemaCache(ThreadBound):
    """A thread-bound source whose schema cache, read from disk, is slow."""

    def get_tables(self):
        return ["places"]

    def _get_schema_cache(self):
        time.sleep(0.25)
        return {"places": GEOMETRY}


async def test_slow_column_units_are_read_off_the_event_loop():
    _, elapsed, ticks = await ticks_during(
        areview_source_sql("SELECT a.n FROM places a, places b", SlowUnits(), timeout=0.05))
    assert elapsed < 0.2 and ticks >= 2


async def test_a_thread_bound_source_never_reads_its_schema_cache_from_disk():
    findings, elapsed, _ = await ticks_during(
        areview_source_sql("SELECT a.n FROM places a, places b", SlowSchemaCache(), timeout=0.05))
    assert findings == [] and elapsed < 0.1


@pytest.mark.parametrize("cls", [SlowExpression, SlowThreadBound])
def test_a_result_is_disclosed_without_reading_the_source(cls, monkeypatch):
    import pandas as pd

    from lumen.data.sharing import sharing
    from lumen.data.sql import disclosure

    monkeypatch.setattr(sharing, "mask_pii", True)
    source, frame = cls(), pd.DataFrame({"n": ["a"]})
    start = time.perf_counter()
    shown = disclosure(frame, "SELECT n FROM places", source)
    # Nothing was sampled, so the column is not known to be safe
    assert time.perf_counter() - start < 0.1 and shown.masked == {"n"}
    assert source.calls == []


@pytest.mark.parametrize("cls", [SlowExpression, SlowThreadBound])
def test_formatting_a_result_reads_nothing_from_the_source(cls, monkeypatch):
    pytest.importorskip("tabulate")
    import pandas as pd

    from lumen.data.sharing import sharing
    from lumen.data.sql import disclosure, format_exploration_result

    monkeypatch.setattr(sharing, "mask_pii", True)
    source, frame = cls(), pd.DataFrame({"n": ["a"]})
    shown = disclosure(frame, "SELECT n FROM places", source)
    format_exploration_result(frame, shown=shown)
    assert source.calls == []


@pytest.mark.parametrize("written, warned", [
    ("geo.places", True), ("places", True), ("other.places", False),
])
def test_a_self_join_of_a_table_listed_with_its_schema_is_matched_by_schema(written, warned):
    import sqlglot

    tree = sqlglot.parse_one(f"SELECT a.n FROM {written} a CROSS JOIN {written} b", read="duckdb")
    findings = _unpredicated_joins(tree, {"geo.places": TableFacts(geometry={"geometry": True})})
    assert bool(findings) == warned, findings


@pytest.mark.parametrize("sql", ["SELECT n FROM places CROSS JOIN range(4)", "SELECT n FROM range(4) CROSS JOIN places"])
def test_a_join_with_a_table_function_is_no_join_of_two_geometries(sql):
    import sqlglot

    tree = sqlglot.parse_one(sql, read="duckdb")
    assert _unpredicated_joins(tree, {"places": TableFacts(geometry={"geometry": True})}) == []


async def test_a_review_lists_the_tables_once_and_authorizes_that_listing():
    class Counted(Places):
        def get_tables(self):
            self.calls.append("get_tables")
            return super().get_tables()

    source, seen = Counted(), []
    findings = await areview_source_sql(
        "SELECT a.n FROM places a, places b", source, allowed=lambda listed: seen.append(listed) or listed,
    )
    assert "without a spatial predicate" in findings[0]
    assert source.calls == ["get_tables"] and seen == [["places", "parks"]]
