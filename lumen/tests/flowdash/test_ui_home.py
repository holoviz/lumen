"""
Lumen's FlowDash app opens on the Ask home, with the data chips, suggested
questions and Add data that Lumen gives it. Runs where pytest-playwright is
installed and panel-flowdash has the Ask home.
"""
from urllib.parse import urlsplit

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pytest_playwright")
pytest.importorskip("panel_flowdash.home")

from panel.tests.util import serve_component
from playwright.sync_api import expect

from lumen.flowdash.app import build_routes
from lumen.flowdash.project import PROJECT_FILE

# Panel warns of a model it already sent, which the test's warning filters would turn into an error.
pytestmark = pytest.mark.filterwarnings("ignore:reference already known")


@pytest.fixture(autouse=True)
def stop_servers():
    yield
    from panel.io.state import state

    state.kill_all_servers()


def _serve(page, tmp_path, **params):
    (tmp_path / "turbines.csv").write_text(
        "p_name,t_state,p_year,p_cap\nAlta,CA,2010,6.0\nRoscoe,TX,2012,4.5\nBison,ND,2014,3.0\n"
    )
    (tmp_path / "readings.csv").write_text("p_name,power_kw\nAlta,120.5\nRoscoe,80.25\n")
    (tmp_path / PROJECT_FILE).write_text("uploads:\n  enabled: true\n")
    routes = build_routes(
        ["turbines.csv", "readings.csv"], db_path=tmp_path / "dash.db", project=tmp_path / PROJECT_FILE, **params
    )
    page.set_viewport_size({"width": 1400, "height": 900})
    serve_component(page, routes)


def test_lumen_opens_on_ask_with_its_data_chips(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # pydantic-ai's test model: Ask is offered, and nothing here asks it anything.
    _serve(page, tmp_path, agent_model="test")

    expect(page.locator(".flowdash-home-ask")).to_be_visible(timeout=20000)
    expect(page.locator(".flowdash-home-switch")).to_contain_text("Ask")
    expect(page.locator(".flowdash-home-chip")).to_have_count(2)
    chips = page.locator(".flowdash-home-chips")
    expect(chips.get_by_text("local", exact=True)).to_be_visible()
    expect(chips.locator(".flowdash-home-chip", has_text="turbines")).to_be_visible()
    suggestions = page.locator(".flowdash-home-suggestions")
    expect(suggestions).to_contain_text("P cap over time in turbines", timeout=15000)
    expect(suggestions).to_contain_text("p_year · p_cap")

    data = page.locator(".flowdash-home-data")
    expect(data).to_contain_text("Your data", timeout=15000)
    expect(data).to_contain_text("turbines.csv")
    expect(data).to_contain_text("readings")
    expect(data.get_by_text("Open Data")).to_be_visible()

    chips.locator(".flowdash-home-chip", has_text="readings").click()
    expect(suggestions).not_to_contain_text(" in readings", timeout=15000)
    expect(suggestions).to_contain_text("Power kw by p name")
    expect(suggestions).to_contain_text("p_name · power_kw")
    expect(suggestions).not_to_contain_text("P cap")

    chips.get_by_text("Add data", exact=True).click()
    expect(page.locator(".flowdash-upload-file")).to_be_visible(timeout=20000)
    assert urlsplit(page.url).path == "/data"


def test_lumen_without_a_model_opens_on_browse(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _serve(page, tmp_path)

    expect(page.locator(".flowdash-home")).to_be_visible(timeout=20000)
    expect(page.locator(".flowdash-launcher")).to_be_visible()
    expect(page.locator(".flowdash-home-ask")).to_have_count(0)
    expect(page.locator(".flowdash-home-composer")).to_have_count(0)
    expect(page.locator(".flowdash-home-chip")).to_have_count(0)
    expect(page.locator(".flowdash-home-suggestions")).to_have_count(0)
