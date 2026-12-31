"""Playwright UI tests verifying on-demand extension loading and lazy Data drawers/dialogs."""
from __future__ import annotations

import getpass

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pytest_playwright")

from panel.tests.util import serve_component
from panel_flowdash import (
    AssetEdge, AssetItem, AssetModel, AssetStore,
)
from playwright.sync_api import expect

from lumen.flowdash import (
    DATA_ID, DECKGL_ID, SOURCE_ID, SQL_ID, VIEW_ID,
)
from lumen.flowdash.app import build_routes
from lumen.flowdash.project import PROJECT_FILE

pytestmark = pytest.mark.filterwarnings("ignore:reference already known")


def _build_demo_routes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "places.csv").write_text(
        "city,lat,lon,visits\n"
        "NYC,40.71,-74.00,120\n"
        "BOS,42.36,-71.06,80\n"
        "ORD,41.88,-87.63,95\n",
        encoding="utf-8",
    )
    user = getpass.getuser()
    (tmp_path / PROJECT_FILE).write_text(
        f"general:\n  admins: [{user}]\ntheme:\n  title: Demo\n",
        encoding="utf-8",
    )
    db = tmp_path / "dash.db"
    store = AssetStore(str(db))
    model = AssetModel(
        asset_id="city-overview",
        user_id=user,
        title="City Overview",
        items=[
            AssetItem(instance_id="src", component_id=SOURCE_ID, config={"ref": "places"}, x=0, y=0),
            AssetItem(
                instance_id="q",
                component_id=SQL_ID,
                config={"table": "places_q", "sql": "SELECT city, lat, lon, visits FROM places"},
                x=320,
                y=0,
            ),
            AssetItem(
                instance_id="chart",
                component_id=VIEW_ID,
                config={
                    "spec": {
                        "mark": "bar",
                        "encoding": {
                            "x": {"field": "city", "type": "nominal"},
                            "y": {"field": "visits", "type": "quantitative"},
                        },
                    }
                },
                x=640,
                y=0,
            ),
            AssetItem(instance_id="tbl", component_id=DATA_ID, x=640, y=240),
            AssetItem(
                instance_id="map",
                component_id=DECKGL_ID,
                config={
                    "spec": {
                        "initialViewState": {"longitude": -78, "latitude": 41, "zoom": 4},
                        "layers": [{
                            "@@type": "ScatterplotLayer",
                            "getPosition": "@@=[lon, lat]",
                            "radiusUnits": "pixels",
                            "getRadius": 8,
                            "getFillColor": [230, 120, 40, 220],
                        }],
                    }
                },
                x=640,
                y=480,
            ),
        ],
        edges=[
            AssetEdge(source="src", source_port="source", target="q", target_port="source"),
            AssetEdge(source="q", source_port="result", target="chart", target_port="data"),
            AssetEdge(source="q", source_port="result", target="tbl", target_port="pipeline"),
            AssetEdge(source="q", source_port="result", target="map", target_port="data"),
        ],
        tile_layout=[
            {"instance_id": "chart", "width": 50, "height": 280},
            {"instance_id": "tbl", "width": 50, "height": 280},
            {"instance_id": "map", "width": 100, "height": 300},
            {"instance_id": "src", "visible": False},
            {"instance_id": "q", "visible": False},
        ],
    )
    store.save_asset(model)
    charts_only = AssetModel(
        asset_id="charts-only",
        user_id=user,
        title="Charts Only",
        items=[
            AssetItem(instance_id="src", component_id=SOURCE_ID, config={"ref": "places"}),
            AssetItem(
                instance_id="q",
                component_id=SQL_ID,
                config={"table": "places_q", "sql": "SELECT city, visits FROM places"},
            ),
            AssetItem(
                instance_id="chart",
                component_id=VIEW_ID,
                config={
                    "spec": {
                        "mark": "bar",
                        "encoding": {
                            "x": {"field": "city", "type": "nominal"},
                            "y": {"field": "visits", "type": "quantitative"},
                        },
                    }
                },
            ),
        ],
        edges=[
            AssetEdge(source="src", source_port="source", target="q", target_port="source"),
            AssetEdge(source="q", source_port="result", target="chart", target_port="data"),
        ],
        tile_layout=[
            {"instance_id": "chart", "width": 100, "height": 280},
            {"instance_id": "src", "visible": False},
            {"instance_id": "q", "visible": False},
        ],
    )
    store.save_asset(charts_only)
    return build_routes(["places.csv"], db_path=db, project=tmp_path / PROJECT_FILE, notifications=False)


def _loaded_script_urls(page) -> list[str]:
    return page.evaluate("() => performance.getEntriesByType('resource').map(r => r.name)")


def test_browse_defers_vega_tabulator_ace_and_renders_after_spa_navigation(page, tmp_path, monkeypatch):
    routes = _build_demo_routes(tmp_path, monkeypatch)
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.set_viewport_size({"width": 1440, "height": 900})

    serve_component(page, routes, suffix="/?view=browse", subpaths=True)
    card = page.locator(".flowdash-dashboard-card", has_text="City Overview")
    expect(card).to_be_visible(timeout=20000)

    urls = _loaded_script_urls(page)
    assert not any("vega" in u for u in urls), f"Vega loaded eagerly on Browse: {urls}"
    assert not any("tabulator" in u for u in urls), f"Tabulator loaded eagerly on Browse: {urls}"
    assert not any("ace.js" in u for u in urls), f"Ace loaded eagerly on Browse: {urls}"

    # Navigate in-place to the dashboard: Vega, Tabulator, and DeckGL all render without errors,
    # while hidden source and SQL tiles remain hidden.
    card.click()
    expect(page.locator(".vega-embed svg.marks")).to_be_visible(timeout=30000)
    expect(page.locator(".tabulator-row").first).to_be_visible(timeout=30000)
    # Runners without WebGL show the map's own "WebGL is unavailable" notice instead of a canvas.
    map_tile = page.locator(".flowdash-tile").filter(has=page.get_by_role("button", name="Expand DeckGL Map"))
    rendered = map_tile.locator("canvas").or_(map_tile.get_by_text("WebGL is unavailable")).filter(visible=True)
    expect(rendered.first).to_be_visible(timeout=30000)
    expect(page.locator(".flowdash-tile").filter(visible=True)).to_have_count(3)
    expect(page.locator(".flowdash-tile", has_text="Lumen Source")).to_be_hidden()
    expect(page.locator(".flowdash-tile", has_text="Lumen SQL")).to_be_hidden()

    # Enter Dataflow edit mode and open SQLNode's code editor to verify Ace loads on demand.
    page.locator("header.MuiAppBar-root").get_by_role("button", name="Edit", exact=True).filter(visible=True).click()
    page.get_by_role("button", name="Dataflow", exact=True).click()
    sql_node = page.locator(".react-flow__node", has_text="Lumen SQL").first
    expect(sql_node).to_be_visible(timeout=20000)
    sql_node.click()
    page.get_by_role("tab", name="Spec", exact=True).click()
    expect(page.locator(".ace_editor").first).to_be_visible(timeout=20000)
    assert any("ace.js" in u for u in _loaded_script_urls(page))
    assert errors == []


def test_direct_charts_only_asset_keeps_vega_eager_and_defers_tabulator_and_ace(page, tmp_path, monkeypatch):
    routes = _build_demo_routes(tmp_path, monkeypatch)
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.set_viewport_size({"width": 1440, "height": 900})

    serve_component(page, routes, suffix="/asset/charts-only", subpaths=True)
    expect(page.locator(".vega-embed svg.marks")).to_be_visible(timeout=30000)
    expect(page.locator(".flowdash-tile").filter(visible=True)).to_have_count(1)
    expect(page.locator(".flowdash-tile", has_text="Lumen Source")).to_be_hidden()
    expect(page.locator(".flowdash-tile", has_text="Lumen SQL")).to_be_hidden()

    urls = _loaded_script_urls(page)
    assert any("vega" in u for u in urls), f"Expected Vega eager on charts-only route: {urls}"
    assert not any("tabulator" in u for u in urls), f"Tabulator loaded eagerly on charts-only route: {urls}"
    assert not any("ace.js" in u for u in urls), f"Ace loaded eagerly on charts-only route: {urls}"
    assert errors == []


def test_data_page_defers_extensions_and_opens_lazy_drawer_and_access_dialog(page, tmp_path, monkeypatch):
    routes = _build_demo_routes(tmp_path, monkeypatch)
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.set_viewport_size({"width": 1440, "height": 900})

    serve_component(page, routes, suffix="/data", subpaths=True)
    row = page.locator(".flowdash-admin-row", has_text="places").first
    expect(row).to_be_visible(timeout=20000)

    urls = _loaded_script_urls(page)
    assert not any("vega" in u for u in urls)
    assert not any("tabulator" in u for u in urls)
    assert not any("ace.js" in u for u in urls)

    # Clicking the table row mounts and opens the lazy drawer.
    row.click()
    drawer = page.locator(".flowdash-admin-catalog-drawer")
    expect(drawer).to_be_visible(timeout=15000)
    expect(drawer.locator("th", has_text="city")).to_be_visible(timeout=15000)

    # Closing the drawer and clicking the source access button mounts and opens the lazy access dialog.
    drawer.get_by_role("button", name="Done").click()
    expect(drawer).not_to_be_visible(timeout=10000)
    page.locator(".lumen-data-source-access").first.click()
    expect(page.locator(".lumen-access-dialog")).to_be_visible(timeout=15000)
    assert errors == []
