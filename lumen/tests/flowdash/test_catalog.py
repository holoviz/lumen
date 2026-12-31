"""The project file's ``catalog:`` section and the admin view's Catalog section, without a browser."""
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("duckdb")

from panel_flowdash.admin import using_app
from panel_flowdash.project import Problem

from lumen.flowdash import (
    CATALOG_KEY, SOURCE_ALIASES_KEY, SOURCES_KEY, Catalog, ProjectCatalog,
    assistant_tables, catalog_admin, hidden_tables,
)
from lumen.flowdash.app import build_routes
from lumen.flowdash.catalog import hidden_reads, raw_section
from lumen.flowdash.catalog_admin import (
    CatalogSettings, set_assistant, table_detail, table_info, used_icons,
)
from lumen.flowdash.project import PROJECT_FILE, ProjectError, load_project
from lumen.flowdash.results import derive
from lumen.sources.base import InMemorySource
from lumen.sources.duckdb import DuckDBSource
from lumen.tests.flowdash._helpers import Admin
from lumen.tests.flowdash.util import (
    MARKUP, assert_shown_as_text, markdown_html,
)

TABLES = {
    "orders": "SELECT * FROM (VALUES (1, 'paid', 30), (2, 'paid', 20), (3, 'open', 40)) AS t(order_id, status, amount)",
    "customers": "SELECT * FROM (VALUES (1, 'Ada'), (2, 'Bo')) AS t(customer_id, name)",
    "raw_events": "SELECT * FROM (VALUES ('x', 1)) AS t(kind, n)",
}

YAML = """\
general:
  admins: [ana]
catalog:
  shop:
    tables:
      raw_events:
        assistant: false
"""


@pytest.fixture
def source():
    source = DuckDBSource(uri=":memory:", tables=TABLES, name="shop")
    yield source
    source.close()


@pytest.fixture
def context(source):
    return {SOURCES_KEY: {"shop": source}, SOURCE_ALIASES_KEY: {"data": "shop"}}


@pytest.fixture
def project(tmp_path, context):
    path = tmp_path / PROJECT_FILE
    path.write_text(YAML)
    return load_project(path, context)


def _app_context(context, project):
    return {**context, CATALOG_KEY: ProjectCatalog(project)}


def test_the_section_reads_the_tables_turned_off(project):
    assert project.get("catalog") == Catalog({"shop": frozenset({"raw_events"})})


@pytest.mark.parametrize(("text", "line", "message"), [
    ("catalog: [shop]\n", 1, "maps each source"),
    ("catalog:\n  shop: [orders]\n", 2, "takes `tables:`"),
    ("catalog:\n  shop:\n    hidden: [orders]\n", 3, "Unknown key 'hidden'"),
    ("catalog:\n  shop:\n    tables: [orders]\n", 3, "map each table"),
    ("catalog:\n  shop:\n    tables:\n      orders: false\n", 4, "takes `assistant: false`"),
    ("catalog:\n  shop:\n    tables:\n      orders:\n        assistant: no thanks\n", 5, "true or false"),
    ("catalog:\n  shop:\n    tables:\n      orders:\n        describe: x\n", 5, "Unknown key 'describe'"),
])
def test_a_wrong_shape_is_reported_where_it_is_written(tmp_path, context, text, line, message):
    path = tmp_path / PROJECT_FILE
    path.write_text(text)
    with pytest.raises(ProjectError) as info:
        load_project(path, context)
    problem = info.value.problems[0]
    assert message in problem.message and problem.line == line


def test_an_unknown_source_or_table_is_kept_with_a_warning(tmp_path, context):
    path = tmp_path / PROJECT_FILE
    path.write_text("catalog:\n  warehouse:\n    tables:\n      x: {assistant: false}\n"
                    "  shop:\n    tables:\n      ordres: {assistant: false}\n")
    project = load_project(path, context)
    assert project.get("catalog").hidden == {"warehouse": {"x"}, "shop": {"ordres"}}
    messages = [w.message for w in project.warnings]
    assert any("does not serve" in m and "'warehouse'" in m and "shop" in m for m in messages)
    assert any("no table 'ordres'" in m for m in messages)


def test_hidden_tables_follow_aliases_and_query_results(project, context, source):
    context = _app_context(context, project)
    assert hidden_tables(source, context) == {"raw_events"}
    assert assistant_tables(source, context) == ["orders", "customers"]
    result = derive(source, "paid", "SELECT * FROM orders WHERE status = 'paid'")
    assert hidden_tables(result, context) == {"raw_events"}
    other = DuckDBSource(uri=":memory:", tables=TABLES)
    assert hidden_tables(other, context) == frozenset()
    assert hidden_tables(source, {**context, CATALOG_KEY: Catalog({"data": frozenset({"orders"})})}) == {"orders"}
    assert hidden_tables(source, {SOURCES_KEY: {"shop": source}}) == frozenset()


def test_an_earlier_name_of_a_hidden_table_is_hidden_too(tmp_path):
    from lumen.flowdash.nodes import add_legacy_tables

    source = DuckDBSource(uri=":memory:", tables=dict(TABLES), name="shop")
    add_legacy_tables(source, {"raw_events_csv": "raw_events"})
    context = {SOURCES_KEY: {"shop": source}, CATALOG_KEY: Catalog({"shop": frozenset({"raw_events"})})}
    assert hidden_tables(source, context) == {"raw_events", "raw_events_csv"}


@pytest.mark.parametrize(("sql", "read"), [
    ("SELECT * FROM orders", []),
    ("SELECT * FROM raw_events", ["raw_events"]),
    ('SELECT * FROM "RAW_EVENTS"', ["raw_events"]),
    ("SELECT * FROM main.raw_events", ["raw_events"]),
    # Another schema's raw_events may be the hidden one under a name the source does not list, so it counts.
    ("SELECT * FROM other.raw_events", ["raw_events"]),
    ("SELECT * FROM other.orders", []),
    ("WITH raw_events AS (SELECT 1 AS n) SELECT * FROM raw_events", []),
    ("SELECT * FROM orders JOIN (SELECT kind FROM raw_events) r ON true", ["raw_events"]),
])
def test_hidden_reads_finds_the_hidden_tables_a_query_names(source, sql, read):
    assert hidden_reads(sql, source, frozenset({"raw_events"})) == read


def test_a_result_table_named_like_a_hidden_table_is_not_one(source):
    result = derive(source, "raw_events", "SELECT * FROM orders")
    assert hidden_reads("SELECT * FROM raw_events", result, frozenset({"raw_events"})) == []


def test_an_admin_turns_a_table_off_and_on(project, context, source):
    catalog = ProjectCatalog(project)
    assert set_assistant(project, "shop", "orders", False, app=Admin()) == []
    assert raw_section(project) == {"shop": {"tables": {"raw_events": {"assistant": False}, "orders": {"assistant": False}}}}
    assert catalog.hidden == {"shop": {"raw_events", "orders"}}

    assert set_assistant(project, "shop", "raw_events", True, app=Admin()) == []
    assert set_assistant(project, "shop", "orders", True, app=Admin()) == []
    assert raw_section(project) == {}
    assert catalog.hidden == {}
    assert load_project(project.path).raw("general") == {"admins": ["ana"]}


def test_turning_a_table_on_clears_it_under_an_alias(tmp_path, context):
    path = tmp_path / PROJECT_FILE
    path.write_text("catalog:\n  data:\n    tables:\n      orders: {assistant: false}\n      customers: {assistant: false}\n")
    project = load_project(path, context)
    assert set_assistant(project, "shop", "orders", True, app=Admin()) == []
    assert raw_section(project) == {"data": {"tables": {"customers": {"assistant": False}}}}


@pytest.mark.parametrize("app", [None, Admin(admin=False)], ids=["no app", "no longer admin"])
def test_only_an_admin_turns_tables_off(project, app):
    before = open(project.path).read()
    assert "Only admins" in set_assistant(project, "shop", "orders", False, app=app)[0].message
    assert open(project.path).read() == before


def test_build_routes_gives_the_app_the_catalog_the_admin_view_writes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "turbines.csv").write_text("p_name,t_state,p_cap\nAlta,CA,6.0\n")
    (tmp_path / "readings.csv").write_text("t,value\n1,2\n")
    (tmp_path / PROJECT_FILE).write_text(YAML.replace("shop", "local").replace("raw_events", "readings"))
    app = build_routes(["turbines.csv", "readings.csv"], db_path=tmp_path / "dash.db",
                       project=tmp_path / PROJECT_FILE)["/"]()
    context = app.editor.context
    source = context[SOURCES_KEY]["local"]
    assert assistant_tables(source, context) == ["turbines"]
    assert set_assistant(app.settings_project(), "local", "readings", True, app=Admin()) == []
    assert assistant_tables(source, context) == ["turbines", "readings"]


def test_table_info_and_detail_read_columns_rows_and_first_rows(source):
    info = table_info(source, "orders")
    assert (info.rows, info.columns, info.error) == (3, ["order_id", "status", "amount"], None)
    source.describe("orders", "One row per order", columns={"amount": "Order value in EUR"})
    detail = table_detail(source, "orders")
    assert detail.rows == 3 and detail.description == "One row per order"
    columns = {c.name: c for c in detail.columns}
    assert columns["amount"].type == "integer" and columns["amount"].values == "20 to 40"
    assert columns["amount"].description == "Order value in EUR"
    assert columns["status"].values in ("paid, open", "open, paid")
    assert list(detail.sample.columns) == ["order_id", "status", "amount"] and len(detail.sample) == 3


def test_table_info_reports_a_table_it_cannot_read():
    source = DuckDBSource(uri=":memory:", tables={"broken": "SELECT * FROM missing_table"})
    info = table_info(source, "broken")
    assert info.error and "missing_table" in info.error


def _settings(project, admin=True, editable=True):
    with using_app(Admin(admin)):
        return CatalogSettings(project, editable=editable)


def _row_text(row):
    """The text of a DataTable row's cells, as the browser shows and searches it."""
    def text(value):
        if isinstance(value, dict):
            return " ".join(text(v) for v in value.values())
        if isinstance(value, list):
            return " ".join(text(v) for v in value)
        return "" if value is None else str(value)
    return " ".join(text(v) for k, v in row.items() if k != "_search")


def test_the_section_lists_every_table_with_its_rows_and_columns(project):
    view = _settings(project)
    rows = {(r["ref"], r["table"]): r for r in view.rows()}
    assert list(rows) == [("shop", "orders"), ("shop", "customers"), ("shop", "raw_events")]
    assert [r["assistant"] for r in rows.values()] == [True, True, False]
    assert rows[("shop", "orders")]["info"].rows == 3
    texts = [_row_text(row) for row in view._table.object]
    assert "orders" in texts[0] and "3 columns" in texts[0] and "order_id, status, amount" in texts[0]
    assert "DuckDB" in texts[0]
    assert [c.label for c in view._chip_row] == ["All 3", "Assistant off 1"]


def test_the_switch_turns_a_table_off_for_everyone(project, context, source):
    view = _settings(project)
    assert view._table.object[0]["assistant"]["value"]
    view._table._handle_msg({"type": "edit", "row": "shop--orders", "key": "assistant", "value": False})
    assert raw_section(project)["shop"]["tables"]["orders"] == {"assistant": False}
    assert hidden_tables(source, _app_context(context, project)) == {"orders", "raw_events"}
    assert [c.label for c in view._chip_row] == ["All 3", "Assistant off 2"]


def test_the_switch_refuses_someone_no_longer_admin(project, monkeypatch):
    view = _settings(project, admin=False)
    resets = []
    monkeypatch.setattr(view._table, "reset_edits", lambda: resets.append(True))
    view._table._handle_msg({"type": "edit", "row": "shop--orders", "key": "assistant", "value": False})
    # The refused edit puts the switch back, since the rows it was drawn from did not change.
    assert resets == [True]
    assert "Only admins" in view._alert.object and view._alert.visible
    assert "orders" not in raw_section(project)["shop"]["tables"]
    # Someone who may not change it sees each table's status instead of a switch.
    viewer = _settings(project, editable=False)
    assert [c["kind"] for c in viewer._table.columns if c["key"] == "assistant"] == ["chip"]
    assert "On" in _row_text(viewer._table.object[0]) and "Off" in _row_text(viewer._table.object[2])


def test_search_and_chips_filter_the_tables(project):
    view = _settings(project)
    view.query = "customer_id"
    assert [r["table"] for r in view.visible_rows()] == ["customers"]
    # The browser searches the rows it holds; the query reaches it as the table's search.
    assert view._table.search == "customer_id" and len(view._table.object) == 3
    assert "customer_id" in view._table.object[1]["_search"]
    view._table.search = ""
    assert view.query == ""
    view.filter = "off"
    assert [r["table"] for r in view.visible_rows()] == ["raw_events"]
    assert len(view._table.object) == 1


def test_several_sources_get_a_chip_each(tmp_path, source):
    other = DuckDBSource(uri=":memory:", tables={"t": "SELECT 1 AS x"}, name="other")
    path = tmp_path / PROJECT_FILE
    path.write_text("")
    project = load_project(path, {SOURCES_KEY: {"shop": source, "other": other}})
    view = _settings(project)
    assert [c.label for c in view._chip_row] == ["All 4", "shop 3", "other 1"]
    view.filter = "source:other"
    assert [r["table"] for r in view.visible_rows()] == ["t"]


def test_the_filter_chips_take_flowdashs_filter_role(project):
    view = _settings(project)
    view.filter = "off"
    all_, off = view._chip_row
    for widget in (all_, off):
        assert "fd-chip-filter" in widget.css_classes and widget.sx["height"] == "28px"
    assert (off.variant, off.icon) == ("filled", "check") and (all_.variant, all_.icon) == ("outlined", None)
    view.filter = "all"
    assert (all_.variant, all_.icon) == ("filled", "check") and (off.variant, off.icon) == ("outlined", None)


def test_the_drawer_shows_a_tables_columns_and_first_rows(project):
    view = _settings(project)
    view.open_table("shop", "orders")
    assert view._drawer.open and view._drawer_title.object == "orders"
    assert view._drawer_switch.value and view._switch_text.object == "Uses it" and "<dd>3</dd>" in view._details.object
    view._drawer_switch.value = False
    assert raw_section(project)["shop"]["tables"]["orders"] == {"assistant": False}
    assert "order_id" in view._columns.object and "20 to 40" in view._columns.object
    assert "paid" in view._sample.object and view._detail_body.visible
    view.close_table()
    assert not view._drawer.open and view.selected is None


def test_a_long_list_is_paged_in_the_browser(tmp_path, monkeypatch):
    source = DuckDBSource(uri=":memory:", tables={f"t{i}": f"SELECT {i} AS x" for i in range(5)}, name="many")
    path = tmp_path / PROJECT_FILE
    path.write_text("")
    view = _settings(load_project(path, {SOURCES_KEY: {"many": source}}))
    assert len(view._table.object) == 5 and view._table.page_size == catalog_admin.PAGE_SIZE


def test_clicking_a_row_opens_its_drawer_and_its_menu_acts_on_it(project, monkeypatch):
    view = _settings(project)
    view._table._handle_msg({"type": "click", "row": "shop--customers"})
    assert view._drawer.open and view.selected == ("shop", "customers")
    assert [item["action"] for item in view._table.object[0]["menu"]] == ["refresh", "enrich", "describe", "access"]
    ran = []
    monkeypatch.setattr(view, "run", lambda action, ref, table: ran.append((action, ref, table)))
    view._table._handle_msg({"type": "action", "row": "shop--orders", "action": "describe"})
    assert ran == [("describe", "shop", "orders")]


def test_tables_still_being_read_say_so_in_their_cells(project):
    from lumen.flowdash.catalog import TableInfo

    view = _settings(project)
    view._infos[("shop", "orders")] = TableInfo(loading=True)
    view.refresh()
    row = view._table.object[0]
    assert row["rows"] == row["columns"] == {"text": "Reading…", "muted": True}
    assert view._table.object[1]["rows"] == 2


def test_a_source_that_cannot_list_its_tables_says_so(tmp_path, source):
    class Broken(DuckDBSource):
        def get_tables(self):
            raise RuntimeError("connection refused")

    path = tmp_path / PROJECT_FILE
    path.write_text("")
    view = _settings(load_project(path, {SOURCES_KEY: {"shop": source, "remote": Broken(uri=":memory:", tables={})}}))
    assert [r["ref"] for r in view.rows()] == ["shop"] * 3
    assert "connection refused" in _row_text(view._table.object[-1])


def test_the_section_escapes_what_the_source_says(tmp_path):
    hostile = "<img src=x onerror=alert(1)>"
    source = DuckDBSource(uri=":memory:", tables={"t": f"SELECT '{hostile}' AS \"{hostile}\""}, name="shop")
    source.describe("t", hostile)
    path = tmp_path / PROJECT_FILE
    path.write_text("")
    view = _settings(load_project(path, {SOURCES_KEY: {"shop": source}}))
    view.open_table("shop", "t")
    html = view._columns.object + view._sample.object + view._details.object
    assert "&lt;img src=x onerror=alert(1)&gt;" in html and "<img" not in html
    # The table's cells are text, which the browser never reads as HTML.
    assert hostile in _row_text(view._table.object[0])
    assert all(c.get("kind", "text") != "html" for c in view._table.columns)


def test_used_by_counts_each_kind_of_user_in_its_own_column(project):
    assert used_icons("Dashboards", ["Fleet <1>", "Ops"]) == [
        {"icon": "dashboard", "label": "2", "off": False, "title": "Dashboards: Fleet <1>, Ops"},
    ]
    # A kind nothing uses keeps its cell, dimmed, so the other stays in its column.
    assert used_icons("Metrics", []) == [{"icon": "functions", "label": "0", "off": True, "title": "No metrics"}]
    view = _settings(project)
    keys = [c["key"] for c in view._table.columns]
    assert keys.index("metrics") == keys.index("dashboards") + 1


def test_an_admin_sees_the_own_access_rule_of_a_table(tmp_path, source):
    path = tmp_path / PROJECT_FILE
    path.write_text(
        "general:\n  admins: [ana]\ncatalog:\n  shop:\n    tables:\n      orders:\n"
        "        access:\n          allow_users: [ana]\n"
    )
    project = load_project(path, {SOURCES_KEY: {"shop": source}})
    rows = {row["id"]: row for row in _settings(project)._table.object}
    assert rows["shop--orders"]["name"]["badges"] == [{"lock": "Access: Allow user ana", "title": "Allow user ana"}]
    assert "badges" not in rows["shop--customers"]["name"]
    # Someone who may not edit access rules does not see them.
    viewer = {row["id"]: row for row in _settings(project, editable=False)._table.object}
    assert "badges" not in viewer["shop--orders"]["name"]


def test_only_the_actions_a_rows_menu_offers_run(project, monkeypatch):
    view = _settings(project)
    ran = []
    monkeypatch.setattr(view, "run", lambda action, ref, table: ran.append((action, ref, table)))
    # No upload backs the row, so it offers no delete; an unknown row runs nothing either.
    view._table._handle_msg({"type": "action", "row": "shop--orders", "action": "delete"})
    view._table._handle_msg({"type": "action", "row": "shop--hidden", "action": "refresh"})
    assert ran == []
    view._table._handle_msg({"type": "action", "row": "shop--orders", "action": "refresh"})
    assert ran == [("refresh", "shop", "orders")]


def test_the_drawer_and_alerts_show_table_names_and_errors_as_text(tmp_path):
    # DuckDB makes table names identifiers, but a source's ref is any text.
    source = DuckDBSource(uri=":memory:", tables={"orders": "SELECT 1 AS x"}, name=MARKUP)
    path = tmp_path / PROJECT_FILE
    path.write_text("")
    view = _settings(load_project(path, {SOURCES_KEY: {MARKUP: source}}))
    view.open_table(MARKUP, "orders")
    assert view._drawer.open and view._drawer_title.object == "orders"
    assert_shown_as_text(markdown_html(view._drawer_subtitle))
    data = InMemorySource(tables={MARKUP: pd.DataFrame({"x": [1]})}, name="mem")
    view = _settings(load_project(path, {SOURCES_KEY: {"mem": data}}))
    view.open_table("mem", MARKUP)
    assert view._drawer.open
    assert_shown_as_text(markdown_html(view._drawer_title))
    view._show_problems([Problem(f"Could not refresh {MARKUP}")])
    assert_shown_as_text(markdown_html(view._alert))


def test_a_refresh_reads_the_project_file_and_parses_its_access_rules_once(tmp_path, source, monkeypatch):
    from lumen.flowdash import access, catalog_admin as module

    path = tmp_path / PROJECT_FILE
    path.write_text(
        "general:\n  admins: [ana]\ncatalog:\n  shop:\n    tables:\n"
        "      orders:\n        access:\n          allow_users: [ana]\n"
        "      customers:\n        access:\n          allow_groups: [sales]\n"
    )
    project = load_project(path, {SOURCES_KEY: {"shop": source}})
    view = _settings(project)
    parsed, reads = [], []
    parse, read = access._raw_access_permission, module.raw_section
    monkeypatch.setattr(access, "_raw_access_permission", lambda value: parsed.append(value) or parse(value))
    monkeypatch.setattr(module, "raw_section", lambda project: reads.append(project) or read(project))
    view.refresh()
    assert len(reads) == 1 and len(parsed) == 2
    rows = {row["id"]: row for row in view._table.object}
    assert rows["shop--orders"]["name"]["badges"][0]["title"] == "Allow user ana"
    assert rows["shop--customers"]["name"]["badges"][0]["title"] == "Allow group sales"


def test_statistics_arriving_late_redraw_the_drawer_without_reading_its_first_rows_again(project, monkeypatch):
    from concurrent.futures import Future

    from lumen.data.stats import get_stats_store
    from lumen.flowdash import catalog_admin as module

    samples = []

    def detail(source, table, **kwargs):
        samples.append(kwargs.get("include_sample", True))
        result = table_detail(source, table, **kwargs)
        if len(samples) == 1:
            result.stats_pending = Future()
            result.stats_pending.set_result(None)
        return result

    monkeypatch.setattr(module, "table_detail", detail)
    monkeypatch.setattr(type(get_stats_store()), "is_current", lambda self, source, table, pending: True)
    view = _settings(project)
    view.open_table("shop", "orders")
    assert samples == [True, False]
    assert "paid" in view._sample.object and view._detail.sample is not None


def test_drawer_and_confirm_dialog_build_lazily_on_first_use(project):
    """CatalogSettings leaves the table drawer and delete confirmation unbuilt until opened."""
    view = _settings(project)
    assert view._drawer_obj is None
    assert view._confirm_dialog_obj is None
    assert list(view._drawer_slot.objects) == []
    assert list(view._confirm_slot.objects) == []

    # Closing before opening must not materialize hidden components.
    view.close_table()
    view.cancel_enrich()
    view.close_access_editor()
    assert view._drawer_obj is None

    view.open_table("shop", "orders")
    assert view._drawer_obj is not None and view._drawer.open
    assert list(view._drawer_slot.objects) == [view._drawer_obj]
    assert view._confirm_dialog_obj is None

    # Direct access to _confirm_dialog materializes and mounts it on demand.
    dialog = view._confirm_dialog
    assert view._confirm_dialog_obj is dialog
    assert list(view._confirm_slot.objects) == [dialog]


def test_cached_raw_section_caches_unchanged_yaml_and_observes_in_place_writes(tmp_path, monkeypatch):
    """cached_raw_section skips re-parsing unchanged files, returns deep copies, and observes same-size writes."""
    from lumen.flowdash import project as project_mod
    from lumen.flowdash.project import cached_raw_section, load_project

    path = tmp_path / "flowdash.yaml"
    path.write_text("catalog:\n  shop:\n    tables:\n      orders:\n        assistant: true\n")
    proj = load_project(path)

    parses = []
    orig_parse = project_mod.parse_project_data

    def counting_parse(*args, **kwargs):
        parses.append(1)
        return orig_parse(*args, **kwargs)

    monkeypatch.setattr(project_mod, "parse_project_data", counting_parse)

    first = cached_raw_section(proj, "catalog")
    second = cached_raw_section(proj, "catalog")
    assert first == second
    assert len(parses) == 1

    # Mutating a returned copy must not pollute the cache.
    first["shop"]["tables"]["orders"]["assistant"] = False
    assert cached_raw_section(proj, "catalog")["shop"]["tables"]["orders"]["assistant"] is True
    assert len(parses) == 1

    # A same-length in-place rewrite must invalidate immediately via content digest.
    path.write_text("catalog:\n  shop:\n    tables:\n      orders:\n        assistant: 0000\n")
    third = cached_raw_section(proj, "catalog")
    assert third["shop"]["tables"]["orders"]["assistant"] == 0
    assert len(parses) == 2

    # Broken YAML fails closed instead of returning the cached section.
    path.write_text("catalog:\n  shop: [\n")
    with pytest.raises(ProjectError):
        cached_raw_section(proj, "catalog")


def test_catalog_settings_keeps_the_alert_for_a_broken_project_file(project):
    Path(project.path).write_text("catalog:\n  shop: [\n")
    view = _settings(project)
    assert view._alert.visible
