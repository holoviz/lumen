"""Access that changes during a session, explicit denies for admins and what non-admins see of restricted data."""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("panel_flowdash")

from panel_flowdash.auth import Identity

from lumen.flowdash import access as access_module
from lumen.flowdash.access import can_access_table, session_is_admin
from lumen.flowdash.catalog_admin import CatalogSettings
from lumen.flowdash.data import visible_dashboards
from lumen.flowdash.data_section import DataPage
from lumen.flowdash.home import _picked_tables, chip_id
from lumen.flowdash.metrics_admin import MetricsSettings

from .test_access import FakeApp, _make_context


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
