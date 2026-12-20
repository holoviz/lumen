"""
Lumen's FlowDash app opens on the Ask home, with the data chips, suggested
questions and Add data that Lumen gives it. Runs where pytest-playwright is
installed and panel-flowdash has the Ask home.
"""
import re

from urllib.parse import urlsplit

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pytest_playwright")
pytest.importorskip("panel_flowdash.home")

from panel.tests.util import serve_component
from playwright.sync_api import expect

from lumen.flowdash.app import build_routes
from lumen.flowdash.project import PROJECT_FILE
from lumen.sources.duckdb import DuckDBSource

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
    serve_component(page, routes, subpaths=True)


def test_lumen_opens_on_ask_with_its_data_chips(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # pydantic-ai's test model: Ask is offered, and nothing here asks it anything.
    _serve(page, tmp_path, agent_model="test")

    expect(page.locator(".flowdash-home-ask")).to_be_visible(timeout=20000)
    # Home opens on Ask with the Ask | Browse switch to view assets in place.
    switch = page.locator(".flowdash-home-switch")
    expect(switch).to_be_visible()
    # The source's two tables share one chip, which opens a list of them.
    chips = page.locator(".flowdash-home-chips")
    local = chips.locator(".flowdash-home-source").filter(has_text="local")
    expect(local).to_have_text(re.compile("local · 2 tables"), timeout=15000)
    suggestions = page.locator(".flowdash-home-suggestions")
    expect(suggestions).to_contain_text("P cap over time in turbines", timeout=15000)
    expect(suggestions).to_contain_text("p_year · p_cap")

    data = page.locator(".flowdash-home-data")
    expect(data).to_contain_text("Your data", timeout=15000)
    expect(data.get_by_text("2 CSV files", exact=False)).to_have_attribute("title", "turbines.csv\nreadings.csv")
    expect(data).to_contain_text("readings")
    expect(data.get_by_text("Open Data")).to_be_visible()

    local.click()
    tables = page.locator(".flowdash-home-source-tables")
    expect(tables.get_by_text("turbines", exact=True)).to_be_visible()
    tables.get_by_text("turbines", exact=True).click()
    page.keyboard.press("Escape")
    expect(local).to_have_text(re.compile("local · 1 of 2 tables"))
    expect(suggestions).not_to_contain_text(" in readings", timeout=15000)
    expect(suggestions).to_contain_text("Power kw by p name")
    expect(suggestions).to_contain_text("p_name · power_kw")
    expect(suggestions).not_to_contain_text("P cap")

    nav = page.get_by_role("navigation")
    expect(nav.get_by_role("button", name="Browse", exact=True)).to_have_count(0)
    switch.get_by_role("button", name="Browse", exact=True).click()
    expect(page.locator(".flowdash-launcher")).to_be_visible(timeout=20000)
    expect(page).to_have_url(re.compile(r"/\?view=browse$"))
    expect(page.locator(".flowdash-home-composer")).to_have_count(0)
    nav.get_by_role("button", name="Home", exact=True).click()
    expect(page.locator(".flowdash-home-ask")).to_be_visible(timeout=20000)

    chips.get_by_text("Add data", exact=True).click()
    expect(page.locator(".flowdash-upload-file")).to_be_visible(timeout=20000)
    assert urlsplit(page.url).path == "/data"


def test_your_data_shows_counts_after_suggestions_sample_the_tables(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(DuckDBSource, "description", "Wind fleet warehouse", raising=False)
    _serve(page, tmp_path, agent_model="test")
    expect(page.locator(".flowdash-home-suggestions")).to_contain_text("P cap over time in turbines", timeout=20000)

    page.reload()
    card = page.locator(".lumen-home-overview")
    expect(card).to_contain_text("3 rows · 4 columns", timeout=20000)
    expect(card).to_contain_text("2 rows · 2 columns")
    expect(card).not_to_contain_text("Wind fleet warehouse")


def test_lumen_without_a_model_opens_on_browse(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _serve(page, tmp_path)

    expect(page.locator(".flowdash-home")).to_be_visible(timeout=20000)
    expect(page.locator(".flowdash-launcher")).to_be_visible()
    expect(page.locator(".flowdash-home-ask")).to_have_count(0)
    expect(page.locator(".flowdash-home-composer")).to_have_count(0)
    expect(page.locator(".flowdash-home-chip")).to_have_count(0)
    expect(page.locator(".flowdash-home-suggestions")).to_have_count(0)


@pytest.mark.parametrize(("width", "theme"), [(1440, "default"), (1440, "dark"), (760, "default")])
def test_your_data_fits_its_card(page, tmp_path, monkeypatch, width, theme):
    pd = pytest.importorskip("pandas")
    from lumen.flowdash import catalog

    monkeypatch.chdir(tmp_path)
    names = [f"tcga_luad_expression_by_sample_part_{i:02d}" for i in range(11)]
    for name in names:
        pd.DataFrame({"gene": ["EGFR", "KRAS"], "tpm": [1.5, 2.5]}).to_parquet(tmp_path / f"{name}.parquet")
    (tmp_path / PROJECT_FILE).write_text("uploads:\n  enabled: true\n")
    routes = build_routes(
        [f"{name}.parquet" for name in names], db_path=tmp_path / "dash.db", project=tmp_path / PROJECT_FILE,
        agent_model="test",
    )
    about = " ".join(["Normalised RNA-seq expression for every lung adenocarcinoma sample in the cohort"] * 4)
    monkeypatch.setattr(
        catalog, "known_info",
        lambda source, table: catalog.TableInfo(rows=1_234_567, columns=["gene", "tpm"], description=about),
    )
    page.set_viewport_size({"width": width, "height": 900})
    serve_component(page, routes, suffix=f"/?theme={theme}", subpaths=True)

    data = page.locator(".flowdash-home-data")
    expect(data).to_contain_text("11 Parquet files", timeout=20000)
    card = data.locator(".lumen-home-overview")
    expect(card.locator(f'[title="{about}"]').first).to_be_visible()
    for element in (data, card, card.locator(".k")):
        assert element.evaluate("e => e.scrollWidth <= e.clientWidth"), element
    line_height = float(card.locator(".about").first.evaluate("e => parseFloat(getComputedStyle(e).lineHeight)"))
    assert card.locator(".about").first.bounding_box()["height"] <= 2 * line_height + 1
