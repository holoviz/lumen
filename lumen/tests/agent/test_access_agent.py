"""Per-resource authorization enforcement in Lumen's FlowDash agent tools."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

pytest.importorskip("duckdb")
pytest.importorskip("panel_flowdash")

from panel_flowdash import AssetModel, FlowDash
from panel_flowdash.agent import DashboardOps, FlowDashDeps
from panel_flowdash.auth import Identity
from panel_flowdash.home import DataChip, set_chat_scope
from pydantic_ai import ModelRetry

from lumen.agent import _graph
from lumen.agent.authoring import _copy_note, add_metric, add_sql
from lumen.agent.data import (
    describe_table, distinct_values, earlier_results, list_tables, metaset,
    placed_nodes, run_sql, withhold_dashboard_text,
)
from lumen.agent.edits import dashboard_state
from lumen.flowdash import (
    CATALOG_KEY, COMPONENTS, METRICS_KEY, SOURCES_KEY, ProjectCatalog,
)
from lumen.flowdash.access import bind_identity
from lumen.flowdash.checks import check_query
from lumen.flowdash.documents_tables import _DocumentSource, _Read
from lumen.flowdash.home import chip_id, data_chips
from lumen.flowdash.metrics import Metric, ProjectMetrics
from lumen.flowdash.nodes import bind_source
from lumen.flowdash.project import PROJECT_FILE, parse_project
from lumen.sources.duckdb import DuckDBSource

HR_TABLES = {
    "employees": "SELECT * FROM (VALUES (1, 'Ada', 'eng'), (2, 'Bo', 'sales')) AS t(id, name, dept)",
    "salaries": "SELECT * FROM (VALUES (1, 120000), (2, 95000)) AS t(id, salary)",
    "notes": "SELECT * FROM (VALUES (1, 'ok')) AS t(id, note)",
}

SALES_TABLES = {
    "orders": "SELECT * FROM (VALUES (101, 50), (102, 75)) AS t(order_id, amount)",
}

PROJECT_YAML = """\
catalog:
  hr:
    access:
      allow_groups: [hr, finance]
    tables:
      salaries:
        access:
          allow_groups: [hr]
      notes:
        assistant: false
metrics:
  headcount:
    description: Employee count.
    source: hr
    table: employees
    measures: {total: COUNT(*)}
  payroll:
    description: Total payroll.
    source: hr
    table: salaries
    measures: {total_pay: SUM(salary)}
  sales_rev:
    description: Sales revenue.
    source: sales
    table: orders
    access:
      allow_groups: [sales]
    measures: {revenue: SUM(amount)}
"""


def _session(identity: Identity | None, *, admin: bool = False, hr_tables=None):
    hr = DuckDBSource(uri=":memory:", tables=hr_tables or HR_TABLES)
    sales = DuckDBSource(uri=":memory:", tables=SALES_TABLES)
    context = {SOURCES_KEY: {"hr": hr, "sales": sales}}
    project = parse_project(PROJECT_YAML, PROJECT_FILE, context)
    context[CATALOG_KEY] = ProjectCatalog(project)
    context[METRICS_KEY] = ProjectMetrics(project)
    editor = FlowDash(components=COMPONENTS, notifications=False, history=False, context=context)
    bind_identity(editor, identity, admin=admin)
    ops = DashboardOps(editor)
    deps = FlowDashDeps(ops)
    session = SimpleNamespace(editor=editor, ops=ops, deps=deps, close=editor.dispose)
    return session, SimpleNamespace(deps=deps)


async def test_document_access_does_not_grant_the_assistant_access():
    user = Identity("ana")
    session, ctx = _session(user)
    editor, ops = session.editor, session.ops
    context = editor.context
    read = _Read(context, user, "ledger", "private_orders", "pub", "version", "r1", lambda *_: "r1")
    source = _DocumentSource.from_frame(read, read.table, pd.DataFrame({"private_amount": [81234]}))
    try:
        for public in context[SOURCES_KEY].values():
            public.lock_down([])
        context[METRICS_KEY] = {"private_metric": Metric("private_metric", "ledger", sql="SELECT * FROM private_orders")}
        bind_source(editor, source, "ledger")
        editor.dashboard = AssetModel(asset_id="chat", user_id="ana", title="Sales", kind="chat")
        ops.add_node("Lumen/source", {"ref": "ledger"}, name="src")
        ops.add_node("Lumen/sql", {"sql": "SELECT * FROM private_orders"}, name="totals")
        ops.connect("src.source", "totals.source")
        assert ops.node_output("totals.data").private_amount.tolist() == [81234]
        assert not _graph.metrics(ops)
        assert not placed_nodes(ops) and not earlier_results(ops)
        assert not hasattr(source, "_agent_metaset")
        with pytest.raises(PermissionError):
            await metaset(source)
        with pytest.raises(ModelRetry):
            await run_sql(ctx, "SELECT * FROM totals", source="totals")
        with pytest.raises(ModelRetry):
            await describe_table(ctx, "private_orders", source="ledger")
        for chips in ([], [DataChip(id=chip_id("sales", "orders"), label="orders")]):
            set_chat_scope(editor.dashboard, chips)
            listing = await list_tables(ctx, "sales")
            assert "orders" in listing
            for prompt in (listing, dashboard_state(ops), data_chips(context), withhold_dashboard_text(ops, ops.get_dashboard())):
                assert "private_" not in str(prompt)
                assert "ledger" not in str(prompt)
                assert "81234" not in str(prompt)
    finally:
        session.close()
        source.close()


async def test_agent_list_tables_filters_sources_tables_and_metrics():
    finance = Identity("bob", groups=frozenset({"finance"}))
    session, ctx = _session(finance)
    try:
        overview = await list_tables(ctx)
        assert "headcount" in overview
        assert "payroll" not in overview
        assert "sales_rev" not in overview
        assert "hr" in overview and "sales" in overview
        assert "employees" in overview
        assert "salaries" not in overview
        assert "notes" not in overview

        # Single-source listing for hr must NOT leak the restricted salaries table
        # in the "turned off for the assistant" count (only notes counts as turned off).
        hr_listing = await list_tables(ctx, source="hr")
        assert "1 table(s) in source 'hr'" in hr_listing
        assert "employees" in hr_listing
        assert "salaries" not in hr_listing
        assert "1 more table is turned off for the assistant" in hr_listing
    finally:
        session.close()


async def test_agent_refuses_unauthorized_source_for_sales_user():
    sales_user = Identity("sam", groups=frozenset({"sales"}))
    session, ctx = _session(sales_user)
    try:
        listing = await list_tables(ctx)
        assert "orders" in listing
        assert "sales_rev" in listing
        assert "source 'hr'" not in listing and "source hr" not in listing
        assert "employees" not in listing and "headcount" not in listing

        with pytest.raises(ModelRetry, match="permission"):
            await list_tables(ctx, source="hr")
        with pytest.raises(ModelRetry, match="permission"):
            await run_sql(ctx, "SELECT * FROM employees", source="hr")
        with pytest.raises(ModelRetry, match="permission"):
            await add_sql(ctx, "hr", "emp_q", "SELECT * FROM employees")
    finally:
        session.close()


async def test_a_copy_named_like_a_source_the_user_may_not_read_does_not_mention_it():
    session, ctx = _session(Identity("sam", groups=frozenset({"sales"})))
    try:
        await add_sql(ctx, "sales", "orders_q", "SELECT COUNT(*) AS n FROM orders")
        editor = session.editor
        editor.dashboard = AssetModel(asset_id="dash", user_id="sam", title="Orders")
        uid = editor.to_model().node(session.ops.instance_id("orders_q")).uid
        editor.add_component(
            "Lumen/sql", _graph.config_of(session.ops, "orders_q"), instance_id="hr",
            copied_from={"asset": "dash", "uid": uid},
        )
        session.ops.connect(_graph.feeding_all(session.ops, "orders_q.source")[0], "hr.source")
        await _graph.settled(session.ops, "hr")

        listing = await list_tables(ctx)
        assert "- hr: table" in listing and "app:hr" not in listing, listing
        note = _copy_note(session.ops, "orders_q", "hr")
        assert "cannot be passed as a source" in note and "app:" not in note, note
        for read in (
            lambda: run_sql(ctx, "SELECT n FROM orders_q", source="hr"),
            lambda: add_sql(ctx, "hr", "n_q", "SELECT n FROM orders_q"),
        ):
            with pytest.raises(ModelRetry) as info:
                await read()
            assert "cannot be passed as a source" in str(info.value), info.value
            assert "app:hr" not in str(info.value) and "the app provides" not in str(info.value), info.value
    finally:
        session.close()


async def test_an_alias_of_a_source_the_user_may_not_read_is_refused_not_read_as_the_only_source():
    session, ctx = _session(
        Identity("sam", groups=frozenset({"sales"})),
        hr_tables={**HR_TABLES, "orders": "SELECT 800 AS amount"},
    )
    try:
        await add_sql(ctx, "sales", "orders_q", "SELECT COUNT(*) AS n FROM orders")
        editor = session.editor
        editor.dashboard = AssetModel(asset_id="dash", user_id="sam", title="Orders")
        uid = editor.to_model().node(session.ops.instance_id("orders_q")).uid
        editor.add_component(
            "Lumen/sql", _graph.config_of(session.ops, "orders_q"), instance_id="hr",
            copied_from={"asset": "dash", "uid": uid},
        )
        session.ops.connect(_graph.feeding_all(session.ops, "orders_q.source")[0], "hr.source")
        await _graph.settled(session.ops, "hr")
        placed = set(_graph.nodes(session.ops))

        for read in (
            lambda: run_sql(ctx, "SELECT SUM(amount) AS total FROM orders", source="app:hr"),
            lambda: add_sql(ctx, "app:hr", "total_q", "SELECT SUM(amount) AS total FROM orders"),
        ):
            with pytest.raises(ModelRetry, match="permission") as info:
                await read()
            assert "125" not in str(info.value) and "800" not in str(info.value), info.value
        with pytest.raises(ModelRetry, match="No source 'app:payroll'"):
            await run_sql(ctx, "SELECT SUM(amount) AS total FROM orders", source="app:payroll")
        assert set(_graph.nodes(session.ops)) == placed
    finally:
        session.close()


async def test_agent_refuses_unauthorized_table_queries_and_metrics():
    finance = Identity("bob", groups=frozenset({"finance"}))
    session, ctx = _session(finance)
    try:
        for text in (
            await describe_table(ctx, "salaries", source="hr"),
            await distinct_values(ctx, "salaries", "salary", source="hr"),
            await run_sql(ctx, "SELECT SUM(salary) FROM salaries", source="hr"),
        ):
            assert "permission" in text.lower()
            assert "120000" not in text

        with pytest.raises(ModelRetry, match="permission"):
            await add_sql(ctx, "hr", "pay_q", "SELECT SUM(salary) AS pay FROM salaries")
        assert "pay_q" not in session.ops.nodes()

        # Finance user CAN query employees and place headcount metric.
        assert "2 rows" in await run_sql(ctx, "SELECT * FROM employees", source="hr")
        placed = await add_sql(ctx, "hr", "emp_q", "SELECT * FROM employees")
        assert placed.startswith("Placed SQL node 'emp_q'")

        # Cannot place unauthorized metrics (payroll or sales_rev).
        assert list(_graph.metrics(session.ops)) == ["headcount"]
        with pytest.raises(ModelRetry, match="No metric 'payroll'"):
            await add_metric(ctx, "payroll", "pay_m", measures=["total_pay"])
        with pytest.raises(ModelRetry, match="No metric 'sales_rev'"):
            await add_metric(ctx, "sales_rev", "rev_m", measures=["revenue"])

        placed_metric = await add_metric(ctx, "headcount", "hc_m", measures=["total"])
        assert placed_metric.startswith("Placed metric node 'hc_m'")
    finally:
        session.close()


async def test_agent_allows_authorized_user_and_admin():
    hr_user = Identity("alice", groups=frozenset({"hr"}))
    session, ctx = _session(hr_user)
    try:
        assert "salary" in await describe_table(ctx, "salaries", source="hr")
        assert "1 rows" in await run_sql(ctx, "SELECT SUM(salary) FROM salaries", source="hr")
        placed = await add_metric(ctx, "payroll", "pay_m", measures=["total_pay"])
        assert placed.startswith("Placed metric node 'pay_m'")
    finally:
        session.close()

    admin_session, admin_ctx = _session(Identity("root", groups=frozenset({"admins"})), admin=True)
    try:
        assert set(_graph.metrics(admin_session.ops)) == {"headcount", "payroll", "sales_rev"}
        placed = await add_metric(admin_ctx, "sales_rev", "rev_m", measures=["revenue"])
        assert placed.startswith("Placed metric node 'rev_m'")
    finally:
        admin_session.close()


async def test_agent_sql_may_not_read_files_on_a_source_with_rules(tmp_path):
    csv = tmp_path / "salaries.csv"
    csv.write_text("id,salary\n1,120000\n", encoding="utf-8")
    hr_tables = {**HR_TABLES, "salaries": f"SELECT * FROM read_csv_auto('{csv}')"}
    session, ctx = _session(Identity("bob", groups=frozenset({"finance"})), hr_tables=hr_tables)
    try:
        # check_query lets a query call the table function a declared table is defined by.
        sql = f"SELECT * FROM read_csv_auto('{csv}')"
        text = await run_sql(ctx, sql, source="hr")
        assert "reads files" in text and "120000" not in text
        with pytest.raises(ModelRetry, match="reads files"):
            await add_sql(ctx, "hr", "file_q", sql)
        assert "file_q" not in session.ops.nodes()
        assert "1 rows" in await run_sql(ctx, "SELECT COUNT(*) FROM employees", source="hr")
    finally:
        session.close()


def test_graph_metrics_fails_closed_per_metric(monkeypatch):
    session, _ = _session(Identity("alice", groups=frozenset({"hr"})))

    def flaky(metric, context):
        if metric.name == "payroll":
            raise RuntimeError("broken check")
        return True

    monkeypatch.setattr(_graph, "can_access_metric", flaky)
    try:
        assert set(_graph.metrics(session.ops)) == {"headcount", "sales_rev"}
    finally:
        session.close()


async def test_a_misspelled_table_is_never_matched_to_one_the_agent_may_not_read():
    finance = Identity("bob", groups=frozenset({"finance"}))
    session, ctx = _session(finance)
    try:
        for sql in ("SELECT * FROM salarie", "SELECT * FROM note"):
            text = await run_sql(ctx, sql, source="hr")
            assert "not a table of this source" in text
            assert "Did you mean" not in text
            assert "Its tables are: employees." in text
            with pytest.raises(ModelRetry) as exc:
                await add_sql(ctx, "hr", "q", sql)
            assert "Its tables are: employees." in str(exc.value)
            assert "salaries" not in str(exc.value) and "notes" not in str(exc.value)
    finally:
        session.close()


async def test_a_misspelled_table_is_matched_to_one_the_agent_may_read():
    hr_user = Identity("hal", groups=frozenset({"hr"}))
    session, ctx = _session(hr_user)
    try:
        text = await run_sql(ctx, "SELECT * FROM salarie", source="hr")
        assert "Did you mean 'salaries'?" in text
        assert "Its tables are: employees, salaries." in text
    finally:
        session.close()


def test_check_query_lists_tables_turned_off_for_the_assistant_only_outside_the_assistant():
    finance = Identity("bob", groups=frozenset({"finance"}))
    session, _ = _session(finance)
    context = session.editor.context
    hr = context[SOURCES_KEY]["hr"]
    try:
        with pytest.raises(ValueError, match=r"Did you mean 'notes'\? Its tables are: employees, notes\.$"):
            check_query("SELECT * FROM note", hr, context)
        with pytest.raises(ValueError, match=r"Its tables are: employees\.$") as exc:
            check_query("SELECT * FROM note", hr, context, assistant=True)
        assert "Did you mean" not in str(exc.value)
    finally:
        session.close()


def test_check_query_says_so_when_the_session_may_read_no_table():
    sales_user = Identity("sam", groups=frozenset({"sales"}))
    session, _ = _session(sales_user)
    context = session.editor.context
    try:
        with pytest.raises(ValueError, match=r"Its tables are: none you may read\.$") as exc:
            check_query("SELECT * FROM employee", context[SOURCES_KEY]["hr"], context)
        assert "employees" not in str(exc.value)
    finally:
        session.close()


async def test_set_config_on_a_sql_node_hides_and_refuses_tables_the_agent_may_not_read():
    from lumen.agent.authoring import CheckedConfig

    finance = Identity("bob", groups=frozenset({"finance"}))
    session, ctx = _session(finance)
    called = []

    async def handler(args):
        called.append(args)
        return "Set."

    async def set_sql(sql):
        return await CheckedConfig().wrap_tool_execute(
            ctx, call=None, tool_def=SimpleNamespace(name="set_config"),
            args={"name": "q", "config": {"sql": sql}}, handler=handler)

    try:
        await add_sql(ctx, "hr", "q", "SELECT * FROM employees")
        for sql in ("SELECT * FROM salarie", "SELECT * FROM note"):
            with pytest.raises(ModelRetry) as exc:
                await set_sql(sql)
            assert "Its tables are: employees." in str(exc.value)
            assert "salaries" not in str(exc.value) and "notes" not in str(exc.value)
        with pytest.raises(ModelRetry, match="permission"):
            await set_sql("SELECT * FROM salaries")
        with pytest.raises(ModelRetry, match="turned off"):
            await set_sql("SELECT * FROM notes")
        assert called == []
        assert _graph.config_of(session.ops, "q")["sql"].strip().endswith("employees")
    finally:
        session.close()
