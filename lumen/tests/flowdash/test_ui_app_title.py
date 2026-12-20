"""Playwright UI test for the browser tab's title in Lumen's FlowDash app."""
import getpass
import re

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pytest_playwright")

from panel.tests.util import serve_component
from playwright.sync_api import expect

from lumen.flowdash.app import build_routes
from lumen.flowdash.project import PROJECT_FILE

pytestmark = pytest.mark.filterwarnings("ignore:reference already known")


@pytest.fixture(autouse=True)
def stop_servers():
    yield
    from panel.io.state import state

    state.kill_all_servers()


def test_the_tab_uses_the_hosts_default_title(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    routes = build_routes([], db_path=tmp_path / "dash.db", default_title="Fleet")
    serve_component(page, routes, subpaths=True)
    expect(page).to_have_title(re.compile(r"(?:^| · )Fleet$"), timeout=20000)


def test_the_tab_reads_lumen_until_an_admin_saves_a_title(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "turbines.csv").write_text("p_name,p_cap\nAlta,6.0\n")
    project = tmp_path / PROJECT_FILE
    project.write_text(f"general:\n  admins: [{getpass.getuser()}]\n")
    routes = build_routes(["turbines.csv"], db_path=tmp_path / "dash.db", project=project)
    page.set_viewport_size({"width": 1440, "height": 900})
    serve_component(page, routes, suffix="/admin/theme", subpaths=True)
    expect(page).to_have_title("Theme · Admin · Lumen", timeout=20000)

    title = page.locator(".flowdash-setting-title input")
    expect(title).to_be_editable()
    title.fill("Wind Fleet")
    title.press("Tab")
    page.get_by_role("button", name="Save").click()
    expect(page).to_have_title("Theme · Admin · Wind Fleet", timeout=10000)

    page.reload()
    expect(page).to_have_title("Theme · Admin · Wind Fleet", timeout=20000)
