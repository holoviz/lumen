"""A session's permission to read a document must outlive the query and every reuse."""

from __future__ import annotations

import weakref

from contextvars import copy_context
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

pytest.importorskip("duckdb")
pytest.importorskip("panel_flowdash")
pytest.importorskip("instructor")

from panel_flowdash import FlowDash
from panel_flowdash.agent import DashboardOps
from panel_flowdash.auth import Identity, Permission
from panel_flowdash.editor import _current
from panel_flowdash.util import is_failure

from lumen.analysis import Analysis
from lumen.data.stats import TableStatsStore
from lumen.flowdash import (
    ANALYSES_KEY, CATALOG_KEY, COMPONENTS, METRICS_KEY, SOURCE_ALIASES_KEY,
    SOURCES_KEY, Catalog, authorized_metrics, authorized_sources,
    authorized_tables, bind_source, can_access_source, can_access_table,
    lookup_source,
)
from lumen.flowdash.access import (
    bind_identity, has_access_rules, session_identity, sql_access_denied,
)
from lumen.flowdash.analysis import ANALYSES_ACCESS_KEY, run_analysis
from lumen.flowdash.catalog import (
    assistant_tables, cached_info, catalog_tables, known_info, known_tables,
    list_tables, table_description, table_detail,
)
from lumen.flowdash.choices import filter_choices
from lumen.flowdash.documents_tables import (
    _DocumentSource, _Read, confined, require_access,
)
from lumen.flowdash.metadata import DescriptionStore, enrich_table
from lumen.flowdash.metrics import Measure, Metric, Query
from lumen.flowdash.nodes import (
    column_values, compile_sql, fetch, filtered_pipeline, metric_pipeline,
    pipeline_frame, pipeline_number, pipeline_queryable, primed_result,
    result_source, sql_completions, sql_node_statement, table_pipeline,
)
from lumen.flowdash.results import merge
from lumen.pipeline import Pipeline
from lumen.sources.base import InMemorySource
from lumen.sources.duckdb import DuckDBSource

PUBLICATION = "e2e8c60cf3854d97a2724e793219ad8d"
VERSION = "5a77301700474117a533d77cffa9b663"
SQL = "SELECT SUM(amount) AS total FROM private_orders"
DENY = Permission.from_spec(deny_users=["ana"])


@pytest.fixture
def session():
    editors = []

    def create(user="ana"):
        editor = FlowDash(components=COMPONENTS, notifications=False, history=False)
        editors.append(editor)
        identity = Identity(user)
        bind_identity(editor, identity, admin=True)
        context = editor.context
        state = SimpleNamespace(ready=True, revision="r1", readers={"ana"}, version=VERSION, calls=0)

        def policy(context, publication, version):
            state.calls += 1
            if publication not in context.get("scope", {PUBLICATION}) or version != state.version or not state.ready:
                return None
            return state.revision if session_identity(context).user in state.readers else None

        read = _Read(context, identity, "book", "private_orders", PUBLICATION, VERSION, "r1", policy)
        source = _DocumentSource.from_frame(read, read.table, pd.DataFrame({"amount": [10, 15]}))
        bind_source(editor, source, "book")
        context[SOURCE_ALIASES_KEY] = {"old": "book"}
        context[ANALYSES_KEY] = {"double": Double}
        context[METRICS_KEY] = {
            "revenue": Metric("revenue", "old", table=read.table, measures={"total": Measure("total", "SUM(amount)")}),
            "revenue_sql": Metric("revenue_sql", "book", sql=SQL),
        }
        return SimpleNamespace(editor=editor, context=context, source=source, state=state, ops=DashboardOps(editor))

    yield create
    for editor in editors:
        editor.dispose()
        for source in editor.context[SOURCES_KEY].values():
            source.close()


def test_identical_sql_in_two_sessions_and_an_alias(session):
    owner, other = session(), session("bob")
    result = compile_sql(owner.source, SQL, "totals", context=owner.context)
    assert fetch(result).total.tolist() == [25]
    assert lookup_source("old", owner.context) is owner.source
    assert has_access_rules(other.source, other.context)
    assert not can_access_source("old", other.context)
    assert lookup_source("old", other.context) is None
    assert not authorized_sources(other.context)
    assert not authorized_tables(other.source, other.context, listed=["private_orders"])
    assert not authorized_metrics(other.context)
    assert not catalog_tables(other.context)[0]
    assert sql_access_denied(SQL, other.source, other.context)
    with pytest.raises(PermissionError):
        compile_sql(other.source, SQL, "totals", context=other.context)
    with pytest.raises(PermissionError):
        pipeline_frame(result, other)
    with pytest.raises(PermissionError):
        pipeline_queryable(result, other)
    with _current(weakref.ref(other.editor)):
        with pytest.raises(PermissionError):
            fetch(result)
        assert "private_orders" not in str(sql_completions({}, {"source": owner.source}))


def test_compile_and_fetch_check_policy_at_operation_boundaries(session):
    s = session()
    with _current(weakref.ref(s.editor)):
        s.state.calls = 0
        result = compile_sql(s.source, SQL, "totals")
        compiled = s.state.calls
        assert fetch(result).total.tolist() == [25]
        assert compiled >= 2
        assert s.state.calls - compiled >= 2
        assert s.state.calls <= 6


def test_analysis_does_not_grant_access_to_a_narrower_scope_or_later_task(session):
    s = session()
    pipeline = compile_sql(s.source, SQL, "totals", context=s.context)
    contexts = []

    class Capture(Analysis):
        def __call__(self, pipeline, context):
            contexts.append(copy_context())
            assert lookup_source("book", dict(s.context, scope=set())) is None
            return pipeline.data

    s.context[ANALYSES_KEY]["capture"] = Capture
    run_analysis(Capture, pipeline, name="capture")
    s.state.ready = False
    with pytest.raises(PermissionError):
        contexts[0].run(fetch, pipeline)


def test_narrower_scope_rechecks_previously_read_results(session):
    s = session()
    result = compile_sql(s.source, SQL, "totals", context=s.context)
    derived = result_source(result)
    narrow = dict(s.context, scope=set())
    assert lookup_source("old", narrow) is None
    assert not authorized_metrics(narrow)
    with pytest.raises(PermissionError):
        compile_sql(derived, "SELECT * FROM totals", "more", context=narrow)
    s.context["scope"] = set()
    with pytest.raises(PermissionError):
        fetch(result)


@pytest.mark.parametrize("rule", ["source", "table"])
def test_explicit_deny_overrides_admin_even_on_an_earlier_result(session, rule):
    s = session()
    result = compile_sql(s.source, SQL, "totals", context=s.context)
    derived = result_source(result)
    assert authorized_metrics(s.context).keys() == {"revenue", "revenue_sql"}
    s.context[CATALOG_KEY] = (
        Catalog(source_access={"old": DENY}) if rule == "source" else
        Catalog(table_access={"old": {"PRIVATE_ORDERS": DENY}})
    )
    assert not can_access_table(s.source, "private_orders", s.context)
    assert not authorized_metrics(s.context)
    assert sql_access_denied("SELECT * FROM totals", derived, s.context)
    with pytest.raises(PermissionError):
        fetch(result)


@pytest.mark.parametrize("change", ["readers", "ready", "revision", "version", "unbind"])
def test_materialized_results_follow_the_parent(session, change):
    s = session()
    table = table_pipeline(s.source, "private_orders", context=s.context)
    filtered = filtered_pipeline(table, "amount", 10)
    assert fetch(filtered).amount.tolist() == [10]
    assert column_values(table, "amount") == [10, 15]
    result = compile_sql(s.source, SQL, "totals", context=s.context)
    derived = result_source(result)
    again = compile_sql(derived, "SELECT * FROM totals", "again", context=s.context)
    assert again.data.total.tolist() == [25]
    assert list_tables(s.source) == ["private_orders"]
    assert known_info(derived, "totals").columns == ["total"]
    if change == "unbind":
        s.context[SOURCES_KEY].clear()
    else:
        setattr(s.state, change, {"readers": set(), "ready": False, "revision": "r2", "version": "v2"}[change])
    for read in (
        lambda: result.data, lambda: again.schema, lambda: fetch(again), lambda: fetch(filtered),
        lambda: result_source(result), lambda: pipeline_queryable(table).to_frame(),
        lambda: column_values(table, "amount"), lambda: table_detail(s.source, "private_orders"),
        lambda: run_analysis(Double, result, name="double"),
        lambda: compile_sql(derived, "SELECT * FROM totals", "more", context=s.context),
    ):
        with pytest.raises(PermissionError):
            read()
    assert not derived.tables
    assert known_tables(s.source) is None
    assert known_info(derived, "totals") is None
    assert cached_info(s.source, "private_orders") is None
    assert table_description(s.source, "private_orders") == ""


async def test_filter_options_and_cached_rows_stay_revoked_until_a_new_binding(session):
    s = session()
    pipeline = table_pipeline(s.source, "private_orders", context=s.context)
    options = await filter_choices({"field": "amount"}, {"pipeline": pipeline})
    assert "value" in options
    assert fetch(pipeline).amount.tolist() == [10, 15]
    s.state.readers.clear()
    with pytest.raises(PermissionError):
        await filter_choices({"field": "amount"}, {"pipeline": pipeline})
    s.state.readers.add("ana")
    with pytest.raises(PermissionError):
        fetch(pipeline)


def test_priming_never_replaces_a_document_read(session):
    s = session()
    with primed_result(s.source, sql_node_statement(s.source, SQL, 10), pd.DataFrame({"total": [999]})):
        result = compile_sql(s.source, SQL, "totals", 10, context=s.context)
    assert fetch(result).total.tolist() == [25]
    assert not result.source.cache_data and not result.source.cache_dir
    with pytest.raises(TypeError):
        result.source.cache_dir = "shared"
    with pytest.raises(PermissionError):
        result.source.to_spec()


def test_revocation_during_analysis_does_not_deliver_rows(session):
    s = session()
    pipeline = compile_sql(s.source, SQL, "totals", context=s.context)

    class Revoke(Analysis):
        def __call__(self, pipeline, context):
            rows = pipeline.data.copy()
            s.state.ready = False
            return rows

    s.context[ANALYSES_KEY]["revoke"] = Revoke
    with pytest.raises(PermissionError):
        run_analysis(Revoke, pipeline, name="revoke")


def test_revocation_while_sql_runs_discards_the_result(session, monkeypatch):
    s = session()
    execute = DuckDBSource.execute_with_timeout

    async def revoke(*args, **kwargs):
        rows = await execute(*args, **kwargs)
        s.state.ready = False
        return rows

    monkeypatch.setattr(DuckDBSource, "execute_with_timeout", revoke)
    with pytest.raises(PermissionError):
        compile_sql(s.source, SQL, "totals", context=s.context)


@pytest.mark.parametrize("name", ["revenue", "revenue_sql"])
def test_metric_denial_follows_a_join_of_earlier_results(session, name):
    s = session()
    metrics = s.context[METRICS_KEY]
    metric = metrics[name]
    query = Query(measures=["total"]) if metric.table else Query()
    result = metric_pipeline(metric, s.source, query, context=s.context)
    assert fetch(result).total.tolist() == [25]
    other = compile_sql(s.source, SQL, "other", context=s.context)
    joined = merge([result_source(result), result_source(other)])
    sql = f"SELECT m.total FROM {name} m CROSS JOIN other"
    pipeline = compile_sql(joined, sql, "both", context=s.context)
    assert fetch(pipeline).total.tolist() == [25]
    metrics[name] = replace(metric, access=DENY)
    assert name not in authorized_metrics(s.context)
    assert sql_access_denied(sql, joined, s.context)
    with pytest.raises(PermissionError):
        fetch(pipeline)
    assert fetch(other).total.tolist() == [25]


def _dashboard(s):
    s.ops.add_node("Lumen/source", {"ref": "old"}, name="src")
    s.ops.add_node("Lumen/sql", {"sql": SQL}, name="totals")
    s.ops.connect("src.source", "totals.source")
    s.ops.add_node("Lumen/analysis", {"analysis": "double"}, name="doubled")
    s.ops.connect("totals.result", "doubled.pipeline")
    assert s.ops.node_output("doubled.data").total.tolist() == [50]


@pytest.mark.parametrize("deny", ["analysis", "parent"])
def test_analysis_and_dashboard_reuse(session, deny):
    s = session()
    _dashboard(s)
    saved = s.editor.export_dashboard()
    output = s.ops.node_output("doubled.result")
    node = s.editor.node_component(s.ops.instance_id("doubled"))
    if deny == "analysis":
        s.context[ANALYSES_ACCESS_KEY] = {"double": {"deny_users": ["ana"]}}
    else:
        s.state.ready = False
    assert is_failure(node.result())
    assert node.__flowdash_preview__() is None
    with pytest.raises(PermissionError):
        fetch(output)
    other = session("bob")
    other.editor.import_dashboard(saved)
    report = other.ops.preview()["nodes"]
    assert report["src"]["status"] in ("invalid", "failed")
    assert report["doubled"]["status"] != "ok"
    assert "private_orders" not in str(report)


@pytest.mark.parametrize("convert", [pipeline_frame, pipeline_number, None], ids=["DataFrame", "Number", "Lumen/data"])
def test_revocation_blocks_new_port_reads_but_not_delivered_values(session, convert):
    s = session()
    _dashboard(s)
    pipeline = s.ops.node_output("totals.result")
    if convert is None:
        s.ops.add_node("Lumen/data", {}, name="stored")
        s.ops.connect("totals.result", "stored.pipeline")
        node = s.editor.node_component(s.ops.instance_id("stored"))
        delivered = node.data()
    else:
        delivered = convert(pipeline, s)
    s.state.ready = False
    if convert is None:
        assert is_failure(node.data())
    else:
        with pytest.raises(PermissionError):
            convert(pipeline, s)
    assert (delivered if convert is pipeline_number else delivered.total.item()) == 25


def test_document_analysis_cannot_query_an_unbound_pipeline(session):
    s = session()
    pipeline = compile_sql(s.source, SQL, "totals", context=s.context)

    class Other(Analysis):
        def __call__(self, pipeline, context):
            source = InMemorySource(tables={"rows": pd.DataFrame({"value": [1]})})
            return Pipeline(source=source, table="rows")

    s.context[ANALYSES_KEY]["other"] = Other
    with pytest.raises(PermissionError):
        run_analysis(Other, pipeline, name="other")


def test_document_session_rejects_unbound_in_memory_sources(session):
    s = session()
    source = InMemorySource(tables={"rows": pd.DataFrame({"value": [1]})})
    assert not can_access_source(source, s.context)
    with pytest.raises(PermissionError, match="confined"):
        require_access(source, s.context)


def test_confinement_is_cached_only_for_the_locked_connection(monkeypatch):
    source = DuckDBSource()
    try:
        assert not confined(source)
        source.lock_down([])
        with monkeypatch.context() as patch:
            connection = Mock(wraps=source.connection)
            patch.setattr(source, "_connection", connection)
            assert confined(source)
            assert confined(source)
            assert connection.cursor.call_count == 1
    finally:
        source.close()
    assert not confined(source)


def test_all_engines_in_a_document_project_must_be_confined(session, tmp_path):
    s = session()
    for directory in (None, tmp_path):
        other = DuckDBSource(tables={"public": "SELECT 1 AS value"})
        if directory:
            other.lock_down([directory])
        with pytest.raises(PermissionError, match="confined"):
            bind_source(s.editor, other, "other")
        assert not can_access_source(other, s.context)
        with pytest.raises(PermissionError):
            compile_sql(other, "SELECT * FROM public", "rows", context=s.context)
        other.close()
    wrapper = DuckDBSource(_connection=s.source.connection, tables=["private_orders"])
    assert not can_access_source(wrapper, s.context)
    assert sql_access_denied("SELECT * FROM read_csv('example.csv')", s.source, s.context)


async def test_no_shared_stats_descriptions_or_enrichment(session, tmp_path, monkeypatch):
    s = session()
    monkeypatch.setattr("lumen.data.stats.get_stats_store", lambda: pytest.fail("shared stats"))
    assert table_detail(s.source, "private_orders").sample.amount.tolist() == [10, 15]
    assert not assistant_tables(s.source, s.context)
    tables, errors = catalog_tables(s.context)
    assert not errors and not tables[0].assistant
    store = DescriptionStore(tmp_path / "descriptions.json")
    assert store.save("book", "private_orders", "private", {}, source=s.source, check_admin=False)
    assert not store.load()
    with pytest.raises(PermissionError):
        await enrich_table(s.source, "private_orders", check_admin=False, context=s.context)


def test_document_detail_ignores_supplied_stats(session):
    s = session()
    other = DuckDBSource(uri=":memory:", tables={"private_orders": "SELECT 12345 AS amount"})
    try:
        profile = TableStatsStore(cache_dir=None).compute(other, "private_orders")
    finally:
        other.close()
    detail = table_detail(s.source, "private_orders", stats=profile)
    assert detail.stats is None and detail.rows == 2
    assert "12345" not in repr(detail.columns)


class Double(Analysis):
    def __call__(self, pipeline, context):
        return pipeline.data * 2


@pytest.mark.parametrize("derived", [
    {"summary": "SELECT SUM(amount) AS total FROM private_orders"},
    {"private_orders": "SELECT 900 AS amount"},
    {"private_orders": "WITH r AS (SELECT 900 AS amount) SELECT * FROM r"},
    {"private_orders": "FROM (SELECT 900 AS amount)"},
])
def test_a_document_result_reads_its_definition_and_leaves_its_parent_alone(session, derived):
    s = session()
    parent = s.source

    def catalog():
        with parent.connection.cursor() as cursor:
            return sorted(name for (name,) in cursor.execute("SHOW TABLES").fetchall())

    before = catalog()
    child = parent.create_sql_expr_source(derived)
    assert catalog() == before
    if "summary" in derived:
        assert child.execute("SELECT total FROM summary").total.tolist() == [25]
    else:
        assert child.execute(SQL).total.tolist() == [900]
        assert child.get("private_orders").amount.sum() == 900
    assert parent.execute(SQL).total.tolist() == [25]
    assert catalog() == before
