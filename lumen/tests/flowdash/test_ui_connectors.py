"""
The Data section's Add data dialog, driven through the browser: a file
added there shows at once, and Connect a source asks for the fields of
the source picked from its tiles. Runs where pytest-playwright is installed.
"""
import getpass

from urllib.parse import urlsplit

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pytest_playwright")

from panel.tests.util import serve_component
from playwright.sync_api import expect

from lumen.flowdash.add_data import _groups
from lumen.flowdash.app import build_routes
from lumen.flowdash.connectors import connectors
from lumen.flowdash.project import PROJECT_FILE

# Panel warns of a model it already sent, which the test's warning filters would turn into an error.
pytestmark = pytest.mark.filterwarnings("ignore:reference already known")


@pytest.fixture
def data_page(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "turbines.csv").write_text("p_name,p_cap\nAlta,6.0\n")
    (tmp_path / "sales.csv").write_text("region,revenue\nNorth,120.5\nSouth,98\n")
    (tmp_path / PROJECT_FILE).write_text(f"general:\n  admins: [{getpass.getuser()}]\nuploads:\n  enabled: true\n")
    routes = build_routes(["turbines.csv"], db_path=tmp_path / "dash.db", project=tmp_path / PROJECT_FILE)
    page.set_viewport_size({"width": 1440, "height": 900})
    serve_component(page, routes, suffix="/data", subpaths=True)
    expect(page.locator(".lumen-data-title")).to_have_text("Tables", timeout=20000)
    expect(page.locator(".flowdash-admin-row-turbines--turbines")).to_be_visible(timeout=15000)
    return page


def test_a_file_added_on_the_tables_page_shows_without_a_reload(data_page, tmp_path):
    page = data_page
    url = page.url
    page.locator(".lumen-data-add button").click()
    page.locator(".flowdash-upload-file input[type=file]").set_input_files(str(tmp_path / "sales.csv"))
    expect(page.locator(".flowdash-upload-name input")).to_have_value("sales", timeout=15000)
    page.locator(".flowdash-upload-submit button").click()
    expect(page.locator(".flowdash-admin-row-sales--sales")).to_be_visible(timeout=20000)
    expect(page.locator(".lumen-data-nav-sources")).to_contain_text("sales")
    assert urlsplit(page.url).path == urlsplit(url).path


def _connect(page):
    page.locator(".lumen-data-add button").click()
    page.locator(".flowdash-add-data-mode").get_by_text("Connect a source").click()
    expect(_tile(page, "location")).to_be_visible()


def _tile(page, name):
    return page.locator(f".flowdash-connector-tile-{name}").get_by_role("button")


def test_connect_a_source_asks_for_the_fields_of_the_source_type(data_page):
    page = data_page
    _connect(page)
    expect(page.locator(".flowdash-connect-group")).to_have_count(len(_groups(connectors().values())))
    expect(page.locator(".flowdash-connect-location")).to_be_hidden()

    _tile(page, "snowflake").click()
    expect(page.locator(".flowdash-connect-heading")).to_contain_text("Snowflake")
    expect(page.locator(".flowdash-connect-account input")).to_be_visible()
    expect(page.locator(".flowdash-connect-password input")).to_have_attribute("type", "password")
    expect(page.locator(".flowdash-connect-private-key")).to_be_hidden()
    expect(page.locator(".flowdash-connector-tile")).to_have_count(len(connectors()))
    expect(page.locator(".flowdash-connector-tile").first).to_be_hidden()

    page.locator(".flowdash-connect-auth").get_by_role("combobox").click()
    page.get_by_role("option", name="Key pair").click()
    expect(page.locator(".flowdash-connect-private-key textarea").first).to_be_visible()
    expect(page.locator(".flowdash-connect-password")).to_be_hidden()

    page.locator(".flowdash-connect-back button").click()
    expect(page.locator(".flowdash-connect-account")).to_be_hidden()
    _tile(page, "bigquery").click()
    expect(page.locator(".flowdash-connect-service-account textarea").first).to_be_visible()
    expect(page.locator(".flowdash-connect-account")).to_have_count(0)


def test_connector_tiles_are_picked_with_the_keyboard(data_page):
    page = data_page
    _connect(page)
    _tile(page, "location").focus()
    page.keyboard.press("Tab")
    expect(_tile(page, "snowflake")).to_be_focused()
    page.keyboard.press("Enter")
    expect(page.locator(".flowdash-connect-account input")).to_be_visible()

    page.locator(".flowdash-connect-back button").focus()
    page.keyboard.press("Enter")
    expect(page.locator(".flowdash-connect-account")).to_be_hidden()
    _tile(page, "postgres").focus()
    page.keyboard.press(" ")
    expect(page.locator(".flowdash-connect-host input")).to_be_visible()
