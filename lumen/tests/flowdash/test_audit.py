"""Lumen's queries in FlowDash's audit log: which tables a session read, never the rows."""

from __future__ import annotations

import asyncio
import json

from types import SimpleNamespace

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("panel_flowdash")

from bokeh.document import Document
from panel.io.document import set_curdoc
from panel_flowdash import FlowDash, audit
from panel_flowdash.agent import DashboardOps, FlowDashDeps
from panel_flowdash.audit import AuditTrail

import lumen.flowdash.nodes as flowdash_nodes

from lumen.agent.authoring import add_sql
from lumen.agent.data import describe_table, run_sql
from lumen.flowdash import COMPONENTS, SOURCES_KEY, SQLNode
from lumen.flowdash.audit import in_session, record_query
from lumen.flowdash.nodes import fetch, table_pipeline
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
    return DuckDBSource(uri=":memory:", tables=TABLES)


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


def test_a_sql_nodes_downstream_read_of_its_result_is_not_logged_again(source, session):
    node = SQLNode(source=source, sql="SELECT * FROM orders")
    fetch(node._object, 100)
    assert len(_entries(session)) == 1


async def test_a_sql_node_run_off_the_event_loop_logs_for_its_session(source, session, monkeypatch):
    monkeypatch.setattr(flowdash_nodes, "_in_served_session", lambda: True)
    SQLNode(source=source, sql="SELECT * FROM customers")
    # Without a served session the result is never handed back, so wait for the log instead.
    for _ in range(200):
        if _entries(session):
            break
        await asyncio.sleep(0.01)
    (entry,) = _entries(session)
    assert entry["table"] == "customers"


def test_in_session_carries_the_session_to_a_worker_thread(source, session):
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(record_query, source, "SELECT * FROM orders").result() is None
        assert pool.submit(in_session(record_query), source, "SELECT * FROM orders").result() is not None
    assert [entry["table"] for entry in _entries(session)] == ["orders"]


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
