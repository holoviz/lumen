"""Lumen's queries in FlowDash's audit log: which tables a session read, never the rows."""

from __future__ import annotations

import asyncio
import json

from types import SimpleNamespace

import pytest

pytest.importorskip("duckdb")

from bokeh.document import Document
from panel.io.document import set_curdoc
from panel_flowdash import FlowDash, audit
from panel_flowdash.agent import DashboardOps, FlowDashDeps
from panel_flowdash.audit import AuditTrail

import lumen.data.sql as lumen_sql
import lumen.flowdash.nodes as flowdash_nodes

from lumen.agent.authoring import add_sql
from lumen.agent.data import describe_table, distinct_values, run_sql
from lumen.flowdash import COMPONENTS, SOURCES_KEY, SQLNode
from lumen.flowdash.audit import in_session, record_query, source_name
from lumen.flowdash.catalog import table_detail
from lumen.flowdash.metrics_edit import PreviewResult, _run
from lumen.flowdash.nodes import (
    _pipeline_preview, conditioned_pipeline, fetch, in_background,
    table_pipeline,
)
from lumen.sources.duckdb import DuckDBSource

SECRET = "Zanzibar-7731"

TABLES = {
    "customers": f"SELECT * FROM (VALUES (1, '{SECRET}', 'north'), (2, 'Bo', 'south')) AS t(id, name, region)",
    "orders": "SELECT * FROM (VALUES (10, 1, 4242.5), (11, 2, 75.0)) AS t(order_id, customer_id, amount)",
}

JOIN = (
    "SELECT c.region, SUM(o.amount) AS total FROM orders o "
    "JOIN customers c ON c.id = o.customer_id GROUP BY c.region"
)


@pytest.fixture
def source():
    source = DuckDBSource(uri=":memory:", tables=TABLES)
    yield source
    source.close()


@pytest.fixture
def session():
    """A FlowDash session whose data access goes to an in-memory audit log."""
    trail = AuditTrail()
    doc = Document()
    audit.bind_session(doc, lambda **fields: trail.record("data_access", person="ada", **fields))
    with set_curdoc(doc):
        yield trail


def _entries(trail):
    return [entry for entry in trail.entries() if entry["kind"] == "data_access"]


async def _logged(trail, n=1):
    """The entries once ``n`` are logged, for work a worker thread does."""
    for _ in range(300):
        if len(_entries(trail)) >= n:
            break
        await asyncio.sleep(0.01)
    return _entries(trail)


def test_outside_a_flowdash_session_nothing_is_logged(source):
    assert record_query(source, "SELECT * FROM orders") is None


def test_a_sql_node_logs_one_entry_naming_its_node_and_tables(source, session):
    node = SQLNode(source=source, sql="SELECT order_id, amount FROM orders")
    assert node._error is None and len(node._object.data) == 2
    (entry,) = _entries(session)
    assert entry["table"] == "orders" and entry["person"] == "ada"
    assert entry["source"] == source.name


def test_a_join_lists_both_tables_and_never_the_values(source, session):
    node = SQLNode(source=source, sql=JOIN + f" HAVING MAX(c.name) <> '{SECRET}'")
    assert node._error is None
    (entry,) = _entries(session)
    assert set(entry["table"].split(", ")) == {"orders", "customers"}
    logged = json.dumps(session.entries())
    assert SECRET not in logged and "4242.5" not in logged and "HAVING" not in logged


def test_a_ctes_name_is_not_a_table_read(source, session):
    SQLNode(source=source, sql="WITH big AS (SELECT * FROM orders WHERE amount > 100) SELECT * FROM big")
    (entry,) = _entries(session)
    assert entry["table"] == "orders"


def test_a_source_is_named_by_its_ref_in_the_app(source, session):
    record_query(source, "SELECT * FROM orders", context={SOURCES_KEY: {"warehouse": source}})
    (entry,) = _entries(session)
    assert entry["source"] == "warehouse"


def test_a_preview_logs_once_and_a_second_read_of_its_rows_none(source, session):
    pipeline = table_pipeline(source, "customers")
    fetch(pipeline, 5)
    fetch(pipeline, 5)
    (entry,) = _entries(session)
    assert entry["table"] == "customers"
    assert SECRET not in json.dumps(session.entries())


def test_two_pipelines_sharing_one_query_each_log_their_read(source, session, executed):
    fetch(table_pipeline(source, "customers"), 5)
    fetch(table_pipeline(source, "customers"), 5)
    assert len([q for q in executed if q.endswith("LIMIT 5")]) == 1
    assert [entry["table"] for entry in _entries(session)] == ["customers", "customers"]
    assert SECRET not in json.dumps(session.entries())


def test_a_sql_nodes_downstream_read_of_its_result_is_not_logged_again(source, session):
    node = SQLNode(source=source, sql="SELECT * FROM orders")
    fetch(node._object, 100)
    assert len(_entries(session)) == 1


def test_a_read_downstream_of_a_sql_node_names_the_source_it_queries(source, session, monkeypatch):
    context = {SOURCES_KEY: {"shop": source}}
    monkeypatch.setattr(flowdash_nodes, "dashboard_context", lambda: context)
    node = SQLNode(source=source, sql="SELECT * FROM orders")
    filtered = conditioned_pipeline(node._object, [("amount", (100, 5000))])
    assert source_name(filtered.source) == "shop"
    assert len(fetch(filtered, 100)) == 1
    assert [(entry["source"], entry["table"]) for entry in _entries(session)] == [("shop", "orders")] * 2


async def test_a_sql_node_run_off_the_event_loop_logs_for_its_session(source, session, monkeypatch):
    monkeypatch.setattr(flowdash_nodes, "_in_served_session", lambda: True)
    SQLNode(source=source, sql="SELECT * FROM customers")
    # Without a served session the result is never handed back, so wait for the log instead.
    (entry,) = await _logged(session)
    assert entry["table"] == "customers"


class _Card:
    _preview_of = None
    _object = None


async def test_a_card_preview_fetched_by_a_worker_logs_for_its_session(source, session):
    card = _Card()
    assert _pipeline_preview(card, table_pipeline(source, "orders")) == "Fetching rows..."
    (entry,) = await _logged(session)
    assert entry["table"] == "orders"


async def test_a_catalog_sample_read_in_the_background_logs_under_the_ref(source, session, monkeypatch):
    monkeypatch.setattr(flowdash_nodes, "_in_served_session", lambda: True)
    in_background(lambda: table_detail(source, "customers", ref="shop"), lambda: None)
    (entry,) = await _logged(session)
    assert entry["table"] == "customers" and entry["source"] == "shop"
    assert SECRET not in json.dumps(session.entries())


def test_a_metric_preview_logs_its_query_under_the_metric_source(source, session):
    _run(source, PreviewResult("p"), "SELECT SUM(amount) AS total FROM orders", 5, 5, "shop")
    (entry,) = _entries(session)
    assert entry["table"] == "orders" and entry["source"] == "shop"


def test_in_session_carries_the_session_to_a_worker_thread(source, session):
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(record_query, source, "SELECT * FROM orders").result() is None
        assert pool.submit(in_session(record_query), source, "SELECT * FROM orders").result() is not None
    assert [entry["table"] for entry in _entries(session)] == ["orders"]


def test_a_view_reads_a_pipeline_through_fetch_and_the_audit_log(source, session):
    from panel_flowdash.selection import Predicate

    from lumen.flowdash.nodes import QueryablePipeline
    from lumen.pipeline import Pipeline

    queryable = QueryablePipeline(Pipeline(source=source, table="orders"), 1)
    filtered, unapplied = queryable.apply_filters([Predicate("amount", "range", (100, None))])
    assert isinstance(filtered, QueryablePipeline) and not unapplied
    assert len(filtered.to_frame()) == 1
    assert len(queryable.to_frame(limit=10)) == 1
    assert {entry["table"] for entry in _entries(session)} == {"orders"}


def test_a_queryable_pipeline_reads_only_the_rows_its_filters_keep(source, session):
    from panel_flowdash.selection import Predicate

    from lumen.flowdash.nodes import QueryablePipeline
    from lumen.pipeline import Pipeline

    queryable = QueryablePipeline(Pipeline(source=source, table="orders"), 1000)
    everything = len(queryable.to_frame())
    filtered, unapplied = queryable.apply_filters([Predicate("amount", "range", (100, None))])
    assert not unapplied
    assert 0 < len(filtered.to_frame()) < everything
    assert len(filtered.to_frame()) == len(filtered._pipeline.to_frame())


def test_a_queryable_pipeline_logs_a_filter_s_value_lookup(source, session):
    from lumen.flowdash.nodes import QueryablePipeline
    from lumen.pipeline import Pipeline

    QueryablePipeline(Pipeline(source=source, table="orders"), 1000).distinct_values("amount")
    assert {entry["table"] for entry in _entries(session)} == {"orders"}


def test_a_queryable_pipeline_logs_a_range_filter_s_span_lookup(source, session):
    from lumen.flowdash.nodes import QueryablePipeline
    from lumen.pipeline import Pipeline

    span = QueryablePipeline(Pipeline(source=source, table="orders"), 1000).column_span("amount")
    assert span is not None
    assert {entry["table"] for entry in _entries(session)} == {"orders"}


def _agent(source):
    editor = FlowDash(
        components=COMPONENTS, notifications=False, history=False, context={SOURCES_KEY: {"shop": source}}
    )
    deps = FlowDashDeps(DashboardOps(editor))
    return editor, SimpleNamespace(deps=deps)


async def test_run_sql_logs_one_entry_with_the_tool_and_tables(source, session):
    editor, ctx = _agent(source)
    try:
        assert "2 rows" in await run_sql(ctx, JOIN, source="shop")
    finally:
        editor.dispose()
    (entry,) = _entries(session)
    assert entry["tool"] == "run_sql" and entry["source"] == "shop"
    assert set(entry["table"].split(", ")) == {"orders", "customers"}


async def test_a_refused_run_sql_logs_nothing(source, session):
    editor, ctx = _agent(source)
    try:
        await run_sql(ctx, "DELETE FROM orders", source="shop")
    finally:
        editor.dispose()
    assert _entries(session) == []


async def test_add_sql_logs_its_query_once(source, session):
    editor, ctx = _agent(source)
    try:
        placed = await add_sql(ctx, "shop", "totals", "SELECT customer_id, SUM(amount) AS total FROM orders GROUP BY 1")
        assert placed.startswith("Placed")
    finally:
        editor.dispose()
    (entry,) = _entries(session)
    assert entry["table"] == "orders" and entry["source"] == "shop" and entry["node"]


async def test_describe_table_logs_the_table(source, session):
    editor, ctx = _agent(source)
    try:
        assert "region" in await describe_table(ctx, "customers", source="shop")
    finally:
        editor.dispose()
    (entry,) = _entries(session)
    assert entry["tool"] == "describe_table" and entry["table"] == "customers"
    assert SECRET not in json.dumps(session.entries())


async def test_distinct_values_logs_only_a_query_that_ran(source, session, monkeypatch):
    monkeypatch.setattr(lumen_sql, "shares_values", lambda column=None, values=(): column != "name")
    editor, ctx = _agent(source)
    try:
        assert "withheld" in await distinct_values(ctx, "customers", "name", source="shop")
        assert "nope" in await distinct_values(ctx, "customers", "nope", source="shop")
        assert _entries(session) == []
        assert "north" in await distinct_values(ctx, "customers", "region", source="shop")
    finally:
        editor.dispose()
    (entry,) = _entries(session)
    assert entry["tool"] == "distinct_values" and entry["table"] == "customers" and entry["source"] == "shop"


def test_a_step_on_a_source_without_sql_names_the_source_it_reads(session, monkeypatch):
    import pandas as pd

    from lumen.flowdash.transforms import frame_pipeline
    from lumen.sources.base import InMemorySource

    memory = InMemorySource(tables={"t": pd.DataFrame({"g": ["a", "b"], "v": [1, 2]})})
    monkeypatch.setattr(flowdash_nodes, "dashboard_context", lambda: {SOURCES_KEY: {"shop": memory}})
    framed = frame_pipeline(table_pipeline(memory, "t"))
    assert source_name(framed.source) == "shop"
