"""Access that changes during a session, explicit denies for admins and what non-admins see of restricted data."""

from __future__ import annotations

import asyncio

from types import SimpleNamespace

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("panel_flowdash")

from panel_flowdash.auth import Identity

from lumen.flowdash import access as access_module
from lumen.flowdash.access import can_access_table, session_is_admin
from lumen.flowdash.catalog_admin import CatalogSettings
from lumen.flowdash.data import visible_dashboards
from lumen.flowdash.data_section import DataPage
from lumen.flowdash.home import _picked_tables, chip_id, heuristic_questions
from lumen.flowdash.metadata import enrich_table
from lumen.flowdash.metrics_admin import MetricsSettings
from lumen.flowdash.project import PROJECT_FILE
from lumen.flowdash.source_registry import SourceRegistry
from lumen.flowdash.uploads import Uploads

from .test_access import HR_TABLES, FakeApp, _make_context


class StaleAdmin(FakeApp):
    """An admin when the session started, no longer one in the project file."""

    def __init__(self, user="root", groups=()):
        super().__init__(user=user, groups=groups, admin=True)

    def still_admin(self) -> bool:
        return False

    def _authorize_admin(self, *, fresh: bool = False) -> bool:
        return not fresh


class Store:
    def all_assets(self):
        return ["mine", "private"]

    def list_accessible(self, identity, default_allow=True):
        return ["mine"]


def test_metric_page_stops_running_a_metric_once_access_is_revoked(tmp_path):
    project, *_ = _make_context(tmp_path=tmp_path)
    app = FakeApp(user="alice", groups=("hr",))
    page = DataPage(app, project, path="metrics/payroll", search="", admin=False).metric
    first = page.run()
    assert first is not None and first.rows and not first.error

    app.identity = Identity("alice", groups=frozenset({"finance"}))
    result = page.run()
    assert result is not None and result.error and not result.rows


def test_a_demoted_admin_sees_only_the_dashboards_shared_with_them():
    app = StaleAdmin()
    app.store = Store()
    assert visible_dashboards(app) == ["mine"]


def test_a_demoted_admin_loses_admin_reads_within_the_recheck_interval(monkeypatch):
    _, context, hr, _ = _make_context()
    app = StaleAdmin(groups=("finance",))
    monkeypatch.setattr(access_module, "ADMIN_RECHECK", 0)
    assert not session_is_admin(app=app)
    assert not can_access_table(hr, "salaries", context, app=app)


def test_session_admin_is_remembered_between_rechecks(monkeypatch):
    checks = []
    app = FakeApp(user="root", admin=True)
    app.still_admin = lambda: checks.append(1) or True
    monkeypatch.setattr(access_module, "ADMIN_RECHECK", 3600)
    assert session_is_admin(app=app) and session_is_admin(app=app)
    assert len(checks) == 1


def test_an_admin_denied_a_table_cannot_refresh_or_preview_it(tmp_path):
    project, *_ = _make_context(tmp_path=tmp_path)
    admin = FakeApp(user="blocked_admin", admin=True)
    catalog = CatalogSettings(project, editable=True, app=admin)
    catalog._schedule = lambda work, done: pytest.fail("the refresh ran")
    catalog.refresh_table("hr", "salaries")
    assert ("hr", "salaries") not in catalog._infos or not catalog._infos[("hr", "salaries")].loading

    editor = MetricsSettings(project, editable=True, app=admin)._editor
    editor.load("pay", {"source": "hr", "table": "salaries", "measures": {"total": "SUM(salary)"}})
    results = editor.preview()
    assert not any(result.rows for result in results)
    assert "120000" not in str(editor._preview.object) and "215000" not in str(editor._preview.object)


def test_an_admin_denied_a_source_cannot_refresh_it(tmp_path):
    project, *_ = _make_context(tmp_path=tmp_path)
    admin = FakeApp(user="contractor", admin=True)
    catalog = CatalogSettings(project, editable=True, app=admin)
    catalog._schedule = lambda work, done: pytest.fail("the refresh ran")
    catalog.refresh_source("hr")


def test_catalog_usage_names_only_metrics_the_session_may_access(tmp_path):
    project, *_ = _make_context(tmp_path=tmp_path)
    finance = FakeApp(user="bob", groups=("finance",))
    _, metrics = CatalogSettings(project, editable=False, app=finance).usage()
    named = {name for names in metrics.values() for name in names}
    assert "headcount" in named
    assert "payroll" not in named and "orders_total" not in named


def test_ask_home_chips_naming_a_restricted_table_are_ignored():
    _, context, _, _ = _make_context()
    finance = Identity("bob", groups=frozenset({"finance"}))
    sales = Identity("sam", groups=frozenset({"sales"}))
    chips = [{"id": chip_id("hr", "salaries")}, {"id": chip_id("hr", "employees")}]
    picked = asyncio.run(_picked_tables(chips, context, finance))
    assert [(ref, table) for ref, _, table in picked] == [("hr", "employees")]
    assert asyncio.run(_picked_tables(chips, context, sales)) == []


QUOTED = ["'salaries'", "`salaries`", " 'SALARIES' "]


@pytest.mark.parametrize("table", QUOTED)
def test_a_restricted_table_is_restricted_under_any_quoting(table):
    _, context, hr, _ = _make_context()
    finance = Identity("bob", groups=frozenset({"finance"}))
    assert not can_access_table(hr, table, context, identity=finance)
    questions = asyncio.run(heuristic_questions([{"id": chip_id("hr", table)}], context, finance))
    assert not any("salar" in str(question).lower() for question in questions)


@pytest.mark.parametrize("table", QUOTED)
def test_an_admin_denied_a_table_cannot_reach_it_under_another_quoting(tmp_path, table):
    project, *_ = _make_context(tmp_path=tmp_path)
    admin = FakeApp(user="blocked_admin", admin=True)
    editor = MetricsSettings(project, editable=True, app=admin)._editor
    assert editor._columns("hr", table) == []
    catalog = CatalogSettings(project, editable=True, app=admin)
    catalog._schedule = lambda work, done: pytest.fail("the refresh ran")
    catalog.refresh_table("hr", table)


def test_the_metric_editor_lists_columns_only_of_listed_tables(tmp_path):
    project, *_ = _make_context(tmp_path=tmp_path)
    editor = MetricsSettings(project, editable=True, app=FakeApp(user="root", admin=True))._editor
    assert editor._columns("hr", "salaries") == ["id", "salary"]
    assert editor._columns("hr", "'salaries'") == []


def test_a_stored_table_a_restricted_table_reads_is_restricted():
    tables = {**HR_TABLES, "salaries": "SELECT * FROM raw_salaries"}
    _, context, hr, _ = _make_context(hr_tables=tables)
    finance = Identity("bob", groups=frozenset({"finance"}))
    assert not can_access_table(hr, "raw_salaries", context, identity=finance)
    assert can_access_table(hr, "raw_salaries", context, identity=Identity("alice", groups=frozenset({"hr"})))
    assert can_access_table(hr, "employees", context, identity=finance)


def test_metric_page_stops_running_a_metric_restricted_in_the_project_file(tmp_path):
    project, *_ = _make_context(tmp_path=tmp_path)
    app = FakeApp(user="alice", groups=("hr",))
    page = DataPage(app, project, path="metrics/payroll", search="", admin=False).metric
    first = page.run()
    assert first is not None and first.rows and not first.error

    path = tmp_path / PROJECT_FILE
    text = path.read_text(encoding="utf-8")
    restricted = text.replace(
        "    description: Total payroll.\n", "    description: Total payroll.\n    access:\n      deny_users: [alice]\n",
    )
    assert restricted != text
    path.write_text(restricted, encoding="utf-8")
    result = page.run()
    assert result is not None and result.error and not result.rows


def test_metric_page_stops_running_a_metric_removed_from_the_project_file(tmp_path):
    project, *_ = _make_context(tmp_path=tmp_path)
    page = DataPage(FakeApp(user="alice", groups=("hr",)), project, path="metrics/payroll", search="", admin=False).metric
    path = tmp_path / PROJECT_FILE
    path.write_text(path.read_text(encoding="utf-8").replace("  payroll:\n", "  payroll_old:\n"), encoding="utf-8")
    result = page.run()
    assert result is not None and result.error and not result.rows


def test_an_admin_denied_a_table_cannot_preview_a_sql_metric_over_it(tmp_path):
    project, *_ = _make_context(tmp_path=tmp_path)
    editor = MetricsSettings(project, editable=True, app=FakeApp(user="blocked_admin", admin=True))._editor
    editor.load("pay", {"source": "hr", "sql": "SELECT SUM(salary) AS total FROM salaries"})
    results = editor.preview()
    assert not any(result.rows for result in results)
    assert "215000" not in str(editor._preview.object)


def test_an_admin_denied_a_table_cannot_enrich_it(tmp_path):
    project, context, hr, _ = _make_context(tmp_path=tmp_path)
    admin = FakeApp(user="blocked_admin", admin=True)
    with pytest.raises(PermissionError):
        asyncio.run(enrich_table(hr, "salaries", ref="hr", app=admin, context=context))

    catalog = CatalogSettings(project, editable=True, app=admin)
    # The drawer was opened before the deny
    catalog.selected = ("hr", "salaries")
    catalog._detail = object()
    catalog._row = lambda ref, table: {"ref": ref, "table": table, "source": hr}
    catalog._schedule = lambda work, done: pytest.fail("the enrichment ran")
    assert catalog.start_enrich(model=object()) is False


@pytest.mark.parametrize("holder", ["editor", "project"])
def test_an_admin_denied_a_table_cannot_enrich_it_outside_a_component(holder):
    _, context, hr, _ = _make_context()
    admin = FakeApp(user="blocked_admin", admin=True)
    setattr(admin, holder, SimpleNamespace(context=context))
    with pytest.raises(PermissionError, match="cannot be described"):
        asyncio.run(enrich_table(hr, "salaries", ref="hr", app=admin, model=object()))


def test_an_admin_denied_a_source_cannot_check_it(tmp_path):
    project, context, hr, sales = _make_context(tmp_path=tmp_path)
    uploads = Uploads(tmp_path / "uploads", {"hr": hr, "sales": sales}, project=project)
    denied = SourceRegistry(uploads=uploads, app=FakeApp(user="contractor", admin=True)).check("hr")
    assert not denied.ok and "may not check" in denied.message
    allowed = SourceRegistry(uploads=uploads, app=FakeApp(user="root", admin=True)).check("hr")
    assert "may not check" not in allowed.message


def test_a_demotion_found_by_a_live_check_ends_the_remembered_admin_status(monkeypatch):
    app = FakeApp(user="root", admin=True)
    app.store = Store()
    monkeypatch.setattr(access_module, "ADMIN_RECHECK", 3600)
    assert session_is_admin(app=app)
    app.still_admin = lambda: False
    assert visible_dashboards(app) == ["mine"]
    assert not session_is_admin(app=app)


def test_source_registry_checks_and_usage_are_for_admins_only():
    registry = SourceRegistry(uploads=None, app=FakeApp(user="bob", groups=("finance",)))
    assert not registry.check("hr").ok
    assert registry.used_by("hr") == []
