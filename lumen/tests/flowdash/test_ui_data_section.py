"""
The Data section driven through the browser: the tables, a table's
drawer, the metrics and a metric's page.
"""
import getpass
import re
import threading

from urllib.parse import urlsplit

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pytest_playwright")

from panel.tests.util import wait_until
from panel_flowdash import AssetItem, AssetStore
from playwright.sync_api import expect

from lumen.flowdash.app import build_routes
from lumen.flowdash.contracts import TABLE_ID
from lumen.flowdash.data_section import DataPage
from lumen.flowdash.project import PROJECT_FILE
from lumen.tests.flowdash._ui import serve_component

ROWS = [
    ("Alta", "CA", 2010, 6.0, 3000),
    ("Alta", "CA", 2010, 6.0, 3000),
    ("Roscoe", "TX", 2012, 4.5, 1500),
]

PROJECT = """\
general:
  admins: [{user}]
metrics:
  fleet:
    description: Turbines and rated capacity
    source: local
    table: turbines
    measures:
      turbines: COUNT(*)
    dimensions:
      state: t_state
  output:
    description: Output by hour
    source: local
    table: hourly_output
    measures:
      kw: SUM(kw)
"""

# Panel warns of a model it already sent, which the test's warning filters would turn into an error.
pytestmark = pytest.mark.filterwarnings("ignore:reference already known")


def _path(page):
    return urlsplit(page.url).path


def test_the_data_section_shows_the_tables_and_the_metrics(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "turbines.csv").write_text(
        "p_name,t_state,p_year,p_cap,t_cap\n" + "".join(f"{n},{s},{y},{p},{c}\n" for n, s, y, p, c in ROWS)
    )
    (tmp_path / "readings.csv").write_text("p_name,power_kw\nAlta,120.5\nRoscoe,80.25\n")
    (tmp_path / PROJECT_FILE).write_text(PROJECT.format(user=getpass.getuser()))
    routes = build_routes(
        ["turbines.csv", "readings.csv"], db_path=tmp_path / "dash.db", project=tmp_path / PROJECT_FILE
    )
    page.set_viewport_size({"width": 1440, "height": 900})
    serve_component(page, routes, suffix="/data", subpaths=True)
    base = "{0.scheme}://{0.netloc}".format(urlsplit(page.url))

    expect(page.locator(".lumen-data-title")).to_have_text("Tables", timeout=20000)
    expect(page.locator(".lumen-data-source-local")).to_contain_text("2 tables")
    turbines = page.locator(".flowdash-admin-row-local--turbines")
    expect(turbines).to_contain_text("5 columns", timeout=15000)

    turbines.get_by_text("turbines.csv").click()
    drawer = page.locator(".flowdash-admin-catalog-drawer")
    expect(drawer).to_contain_text("t_state", timeout=15000)
    expect(drawer.locator(".flowdash-catalog-used-by")).to_contain_text("fleet")
    expect(page).to_have_url(re.compile(r"/data\?table=local\.turbines$"))
    drawer.get_by_role("button", name="Done").click()
    expect(drawer).to_be_hidden()

    page.locator(".lumen-data-nav").get_by_text("Metrics").click()
    expect(page.locator(".lumen-data-title")).to_have_text("Metrics", timeout=20000)
    expect(page.locator(".flowdash-metrics-banner")).to_contain_text("output can't run")
    expect(page.locator(".flowdash-admin-row-output")).to_contain_text("Table missing")
    expect(page.locator(".flowdash-admin-row-fleet")).to_contain_text("Valid")

    page.locator(".flowdash-admin-row-fleet .fd-cell-check").click()
    expect(page.locator(".lumen-metric-head")).to_contain_text("fleet", timeout=20000)
    assert _path(page) == "/data/metrics/fleet"
    page.get_by_role("combobox", name="Group by").click()
    option = page.get_by_role("option", name="state")
    expect(option.locator(".MuiIcon-colorFdmuted")).to_be_visible()
    expect(option).not_to_contain_text(":material/")
    page.keyboard.press("Escape")
    page.locator(".lumen-try-run button").click()
    result = page.locator(".lumen-try-result")
    expect(result).to_contain_text("CA", timeout=15000)
    expect(result).to_contain_text("TX")

    definition = page.locator(".lumen-metric-definition")
    preview = page.locator(".lumen-metric-try")
    wide = definition.bounding_box()
    assert preview.bounding_box()["x"] >= wide["x"] + wide["width"] - 1

    def check_stacked():
        narrow = definition.bounding_box()
        below = preview.bounding_box()
        assert narrow and below
        assert below["y"] >= narrow["y"] + narrow["height"] - 1

    page.set_viewport_size({"width": 1000, "height": 900})
    wait_until(check_stacked, page)
    page.set_viewport_size({"width": 1440, "height": 900})

    page.goto(f"{base}/data/metrics/output")
    expect(page.locator(".lumen-metric-problem")).to_contain_text("has no table 'hourly_output'", timeout=20000)
    expect(page.locator(".lumen-metric-blocked")).to_contain_text("the table it reads is missing")

    page.goto(f"{base}/admin/uploads")
    expect(page.locator(".flowdash-admin-content")).to_contain_text("Let people upload data", timeout=20000)
    expect(page.locator(".flowdash-admin-nav-data")).not_to_contain_text("Catalog")
    expect(page.locator(".flowdash-admin-nav-data")).not_to_contain_text("Metrics")


RESTRICTED = """\
general:
  admins: [someone_else]
catalog:
  local:
    tables:
      readings:
        access:
          allow_users: [someone_else]
metrics:
  fleet:
    description: Turbines and rated capacity
    source: local
    table: turbines
    measures:
      turbines: COUNT(*)
  payroll:
    description: Restricted readings
    source: local
    table: readings
    measures:
      total: SUM(power_kw)
"""


def test_the_data_section_hides_what_the_session_may_not_access(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "turbines.csv").write_text(
        "p_name,t_state,p_year,p_cap,t_cap\n" + "".join(f"{n},{s},{y},{p},{c}\n" for n, s, y, p, c in ROWS)
    )
    (tmp_path / "readings.csv").write_text("p_name,power_kw\nAlta,120.5\nRoscoe,80.25\n")
    (tmp_path / PROJECT_FILE).write_text(RESTRICTED)
    routes = build_routes(
        ["turbines.csv", "readings.csv"], db_path=tmp_path / "dash.db", project=tmp_path / PROJECT_FILE
    )
    page.set_viewport_size({"width": 1440, "height": 900})
    serve_component(page, routes, suffix="/data", subpaths=True)
    base = "{0.scheme}://{0.netloc}".format(urlsplit(page.url))

    expect(page.locator(".lumen-data-title")).to_have_text("Tables", timeout=20000)
    expect(page.locator(".flowdash-admin-row-local--turbines")).to_be_visible(timeout=15000)
    expect(page.locator(".lumen-data-source-local")).to_contain_text("1 table")
    expect(page.locator(".flowdash-admin-row-local--readings")).to_have_count(0)

    page.goto(f"{base}/data?table=local.readings")
    expect(page.locator(".lumen-data-title")).to_have_text("Tables", timeout=20000)
    expect(page.locator(".flowdash-admin-catalog-drawer")).to_be_hidden()
    expect(page.locator("body")).not_to_contain_text("power_kw")

    page.goto(f"{base}/data/metrics")
    expect(page.locator(".lumen-data-title")).to_have_text("Metrics", timeout=20000)
    expect(page.locator(".flowdash-admin-row-fleet")).to_be_visible()
    expect(page.locator(".flowdash-admin-row-payroll")).to_have_count(0)

    page.goto(f"{base}/data/metrics/payroll")
    expect(page.locator(".lumen-data-title, .lumen-metric-head").first).to_be_visible(timeout=20000)
    expect(page.locator(".lumen-metric-head")).to_have_count(0)
    expect(page.locator("body")).not_to_contain_text("Restricted readings")


def test_a_metric_name_from_the_url_shows_as_text(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "turbines.csv").write_text("p_name,p_cap\nAlta,6.0\n")
    (tmp_path / PROJECT_FILE).write_text(f"general:\n  admins: [{getpass.getuser()}]\n")
    routes = build_routes(["turbines.csv"], db_path=tmp_path / "dash.db", project=tmp_path / PROJECT_FILE)
    dialogs = []
    page.on("dialog", lambda dialog: (dialogs.append(dialog.message), dialog.dismiss()))
    serve_component(page, routes, suffix="/data", subpaths=True)
    base = "{0.scheme}://{0.netloc}".format(urlsplit(page.url))
    expect(page.locator(".lumen-data-title")).to_have_text("Tables", timeout=20000)

    # Browsers send "<", ">", "`" and spaces in a path percent-encoded, but not Markdown's other markup.
    name = "**bold**[link](https:x)$$x$$"
    page.goto(f"{base}/data/metrics/{name}")
    title = page.locator(".lumen-data-title")
    expect(title).to_have_text(name, timeout=20000)
    expect(title.locator("strong, a, mjx-container")).to_have_count(0)
    expect(page.locator("body")).to_contain_text("The project defines no metric of this name")
    assert dialogs == []


def test_the_tables_show_before_a_slow_source_counts_their_rows(page, tmp_path, monkeypatch):
    import threading

    from lumen.sources.duckdb import DuckDBSource

    counted = threading.Event()

    class Warehouse(DuckDBSource):
        def get_metadata(self, table):
            counted.wait(30)
            return super().get_metadata(table)

    monkeypatch.chdir(tmp_path)
    source = Warehouse(uri=":memory:", tables={"orders": "SELECT * FROM range(1234) AS t(x)"}, name="warehouse")
    (tmp_path / PROJECT_FILE).write_text(f"general:\n  admins: [{getpass.getuser()}]\n")
    routes = build_routes([source], db_path=tmp_path / "dash.db", project=tmp_path / PROJECT_FILE)
    page.set_viewport_size({"width": 1440, "height": 900})
    try:
        serve_component(page, routes, suffix="/data", subpaths=True)
        expect(page.locator(".lumen-data-title")).to_have_text("Tables", timeout=20000)
        expect(page.locator(".lumen-data-source-warehouse")).to_contain_text("1 table")
        orders = page.locator(".flowdash-admin-row-warehouse--orders")
        expect(orders).to_contain_text("Reading")
        counted.set()
        expect(orders).to_contain_text("1,234", timeout=15000)
        expect(orders).not_to_contain_text("Reading")
    finally:
        counted.set()


def _wide(tmp_path, monkeypatch, admins):
    """Serve one CSV with more columns than the drawer shows at once, some with long values."""
    monkeypatch.chdir(tmp_path)
    names = [f"c{i:02}" for i in range(30)]
    long = "a long value " * 12
    rows = "".join(",".join([f"{long}{n}" if i % 7 == 0 else str(i * n) for i in range(30)]) + "\n" for n in range(12))
    (tmp_path / "wide.csv").write_text(",".join(names) + "\n" + rows)
    (tmp_path / PROJECT_FILE).write_text(f"general:\n  admins: [{admins}]\n")
    return build_routes(["wide.csv"], db_path=tmp_path / "dash.db", project=tmp_path / PROJECT_FILE)


@pytest.mark.parametrize("width", [1440, 480])
def test_the_table_drawer_stacks_the_first_rows_below_the_columns(page, tmp_path, monkeypatch, width):
    routes = _wide(tmp_path, monkeypatch, getpass.getuser())
    page.set_viewport_size({"width": width, "height": 800})
    serve_component(page, routes, suffix="/data?table=wide.wide", subpaths=True)

    drawer = page.locator(".flowdash-admin-catalog-drawer")
    columns = drawer.locator(".flowdash-catalog-detail .k").first
    expect(columns).to_contain_text("c29", timeout=20000)
    first_rows = drawer.locator(".flowdash-catalog-first-rows")
    expect(first_rows).to_contain_text("First rows (10)")

    def below_the_columns(locator):
        box, top = columns.bounding_box(), locator.bounding_box()["y"]
        assert top >= box["y"] + box["height"], f"starts at {top}, inside the columns ({box})"

    below_the_columns(first_rows)
    first_rows.locator("button").first.click()
    sample = first_rows.locator(".sample")
    expect(sample).to_contain_text("a long value")
    sample.scroll_into_view_if_needed()
    below_the_columns(sample)


def test_the_old_catalog_route_opens_the_data_sections_tables(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "turbines.csv").write_text("p_name,t_cap\nA,1\n")
    (tmp_path / PROJECT_FILE).write_text(PROJECT.format(user=getpass.getuser()))
    routes = build_routes(["turbines.csv"], db_path=tmp_path / "dash.db", project=tmp_path / PROJECT_FILE)
    page.set_viewport_size({"width": 1440, "height": 900})
    serve_component(page, routes, suffix="/admin/catalog", subpaths=True)

    expect(page.locator(".lumen-data-title")).to_have_text("Tables", timeout=20000)
    assert _path(page) == "/data"
    expect(page.locator(".flowdash-admin-row-turbines--turbines")).to_contain_text("2 columns", timeout=15000)


def _menu_items(page):
    return page.get_by_role("menuitem")


def test_an_admin_gets_every_table_action_in_its_menus(page, tmp_path, monkeypatch):
    routes = _wide(tmp_path, monkeypatch, getpass.getuser())
    page.set_viewport_size({"width": 1440, "height": 900})
    serve_component(page, routes, suffix="/data", subpaths=True)

    row = page.locator(".flowdash-admin-row-wide--wide")
    expect(row).to_contain_text("30 columns", timeout=20000)
    row.locator(".fd-table-menu").click()
    expect(_menu_items(page)).to_contain_text(
        ["Refresh metadata", "Enrich with LLM", "Edit descriptions", "Edit access rules"]
    )
    expect(_menu_items(page)).to_have_count(4)
    _menu_items(page).filter(has_text="Edit access rules").click()

    drawer = page.locator(".flowdash-admin-catalog-drawer")
    expect(drawer.locator(".flowdash-catalog-access-editor")).to_be_visible(timeout=15000)
    expect(drawer).to_contain_text("c29", timeout=15000)
    # The drawer's own buttons and switch stay out of its menu.
    drawer.locator(".flowdash-catalog-drawer-menu button").click()
    expect(_menu_items(page)).to_contain_text(["Refresh metadata", "Enrich with LLM"])
    expect(_menu_items(page)).to_have_count(2)


def test_a_viewer_only_gets_the_table_actions_they_may_take(page, tmp_path, monkeypatch):
    routes = _wide(tmp_path, monkeypatch, "someone_else")
    page.set_viewport_size({"width": 1440, "height": 900})
    serve_component(page, routes, suffix="/data", subpaths=True)

    row = page.locator(".flowdash-admin-row-wide--wide")
    expect(row).to_contain_text("30 columns", timeout=20000)
    # Clicking the row opens its drawer, and a viewer may do nothing else with the table, so it has no menu.
    expect(row.locator(".fd-table-menu")).to_have_count(0)
    row.get_by_text("wide").first.click()

    drawer = page.locator(".flowdash-admin-catalog-drawer")
    expect(drawer).to_contain_text("c29", timeout=15000)
    expect(page).to_have_url(re.compile(r"/data\?table=wide\.wide$"))
    expect(drawer.locator(".flowdash-catalog-drawer-menu")).to_be_hidden()


def test_the_table_menus_hover_without_a_light_square_in_dark_mode(page, tmp_path, monkeypatch):
    routes = _wide(tmp_path, monkeypatch, getpass.getuser())
    page.set_viewport_size({"width": 1440, "height": 900})
    serve_component(page, routes, suffix="/data?table=wide.wide&theme=dark", subpaths=True)

    drawer = page.locator(".flowdash-admin-catalog-drawer")
    expect(drawer).to_contain_text("c29", timeout=20000)
    button = drawer.locator(".flowdash-catalog-drawer-menu button")
    button.hover()
    # Wait out the hover's transition. The hover is the faint tint the Close button beside it gets, not the
    # theme's light grey square for default buttons.
    page.wait_for_timeout(500)
    background = button.evaluate("e => getComputedStyle(e).backgroundColor")
    assert background.startswith("rgba(") and float(background.rstrip(")").split(",")[-1]) < 0.2, background


@pytest.mark.parametrize("theme", ["default", "dark"])
def test_the_tables_page_is_a_centred_wide_column_with_filter_chips(page, tmp_path, monkeypatch, theme):
    routes = _wide(tmp_path, monkeypatch, getpass.getuser())
    page.set_viewport_size({"width": 1920, "height": 900})
    serve_component(page, routes, suffix=f"/data?theme={theme}", subpaths=True)

    column = page.locator(".lumen-data-column")
    expect(column).to_contain_text("30 columns", timeout=20000)
    # FlowDash's wide token (1280) plus its 24 px gutter either side, centred beside the Data nav.
    box = column.bounding_box()
    nav = page.locator(".lumen-data-nav").bounding_box()
    assert box["width"] == pytest.approx(1280 + 48, abs=1)
    left, right = box["x"] - (nav["x"] + nav["width"]), 1920 - (box["x"] + box["width"])
    assert left == pytest.approx(right, abs=2)

    chip = column.locator(".fd-chip-filter .MuiChip-root").first
    expect(chip).to_contain_text("All")
    assert chip.bounding_box()["height"] == pytest.approx(28, abs=0.5)
    # The full radius: at least half the chip's height.
    assert float(chip.evaluate("e => getComputedStyle(e).borderRadius").removesuffix("px")) >= 14
    # On, it is the primary tint, and in dark mode its label takes the lighter primary text to stay readable.
    color, background = chip.evaluate("e => [getComputedStyle(e).color, getComputedStyle(e).backgroundColor]")
    label, tint = ([float(v) for v in c[c.index("(") + 1:-1].split(",")] for c in (color, background))
    assert len(tint) == 4 and 0 < tint[3] < 0.2, background
    if theme == "dark":
        assert sum(label[:3]) > sum(tint[:3]) + 100, (color, background)
    else:
        assert label[:3] == tint[:3], (color, background)


USED_PROJECT = """\
general:
  admins: [{user}]
metrics:
  fleet: {{source: local, table: turbines, measures: {{turbines: COUNT(*)}}}}
  capacity: {{source: local, table: turbines, measures: {{cap: SUM(t_cap)}}}}
  power: {{source: local, table: readings, measures: {{kw: SUM(power_kw)}}}}
"""


@pytest.mark.parametrize("width,theme", [(1440, "default"), (1440, "dark"), (480, "default")])
def test_the_used_by_column_keeps_each_kind_in_its_own_column(page, tmp_path, monkeypatch, width, theme):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "turbines.csv").write_text("p_name,t_cap\nA,1\nB,2\n")
    (tmp_path / "readings.csv").write_text("p_name,power_kw\nAlta,120.5\n")
    (tmp_path / "plants.csv").write_text("p_name\nAlta\n")
    (tmp_path / PROJECT_FILE).write_text(USED_PROJECT.format(user=getpass.getuser()))
    store = AssetStore(str(tmp_path / "dash.db"))
    for i, table in enumerate(["turbines"] * 12 + ["plants"]):
        model = store.create_asset(getpass.getuser(), f"Board {i}")
        model.items = [AssetItem("t", TABLE_ID, config={"ref": "local", "table": table})]
        store.save_asset(model)
    routes = build_routes(
        ["turbines.csv", "readings.csv", "plants.csv"], db_path=tmp_path / "dash.db", project=tmp_path / PROJECT_FILE
    )
    page.set_viewport_size({"width": width, "height": 900})
    serve_component(page, routes, suffix=f"/data?theme={theme}", subpaths=True)

    # The rows are drawn again once the background reads count them; measure them after that.
    expect(page.locator(".flowdash-admin-row-local--turbines .fd-cell-rows")).to_have_text("2", timeout=20000)
    expect(page.locator(".flowdash-admin-catalog")).not_to_contain_text("Reading")

    def slots(table):
        row = page.locator(f".flowdash-admin-row-local--{table}")
        return row.locator(".fd-cell-dashboards .fd-table-icon, .fd-cell-metrics .fd-table-icon")

    turbines, readings, plants = slots("turbines"), slots("readings"), slots("plants")
    expect(turbines.nth(0)).to_have_text("dashboard12")
    expect(turbines.nth(1)).to_have_text("functions2")
    # A kind nothing uses keeps its slot, dimmed, so each kind stays in its own column.
    expect(readings).to_have_count(2)
    expect(readings.nth(0)).to_have_css("opacity", "0.3")
    expect(plants.nth(1)).to_have_css("opacity", "0.3")
    for i in range(2):
        lefts = {round(row.nth(i).bounding_box()["x"]) for row in (turbines, readings, plants)}
        assert len(lefts) == 1, f"slot {i} starts at {lefts}"
    # At phone width the header drops the same columns the rows do, so each title stays above its cells.
    header = page.locator(".flowdash-admin-catalog .fd-table-header")
    for title in ("Source", "Columns"):
        expect(header.get_by_text(title, exact=True)).to_be_visible(visible=width > 760)
        expect(page.locator(".flowdash-admin-row-local--turbines").get_by_text(
            "local" if title == "Source" else "2 columns", exact=True)).to_be_visible(visible=width > 760)


def test_the_data_nav_lines_up_its_icons_with_or_without_focus(page, tmp_path, monkeypatch):
    routes = _wide(tmp_path, monkeypatch, getpass.getuser())
    page.set_viewport_size({"width": 1440, "height": 900})
    serve_component(page, routes, suffix="/data", subpaths=True)

    selected = page.locator(".lumen-data-nav .MuiListItemButton-root.Mui-selected")
    expect(selected).to_contain_text("Tables", timeout=20000)
    unselected = page.locator(".lumen-data-nav .MuiListItemButton-root:not(.Mui-selected)").first
    nav = page.locator(".lumen-data-nav").bounding_box()

    def icons_sit_24_px_in():
        for item in page.locator(".lumen-data-nav .MuiListItemButton-root").all():
            assert item.bounding_box()["x"] == pytest.approx(nav["x"], abs=0.5)
            icon = item.locator(".MuiListItemIcon-root").bounding_box()
            assert icon["x"] - nav["x"] == pytest.approx(24, abs=0.5)

    def pixel(item, dx):
        box = item.bounding_box()
        return page.screenshot(clip={"x": box["x"] + dx, "y": box["y"] + box["height"] / 2, "width": 1, "height": 1})

    # The selected page's stripe sits inside its left edge, so its icon lines up with the others.
    icons_sit_24_px_in()
    assert pixel(selected, 1) != pixel(selected, 12)
    assert pixel(unselected, 1) == pixel(unselected, 12)
    # Keyboard focus marks an item without moving its contents.
    for item in (selected, unselected):
        page.keyboard.press("Shift")
        item.focus()
        expect(item).to_have_class(re.compile("Mui-focusVisible"))
        icons_sit_24_px_in()


def test_the_table_drawer_spaces_its_contents_on_the_scale(page, tmp_path, monkeypatch):
    routes = _wide(tmp_path, monkeypatch, getpass.getuser())
    page.set_viewport_size({"width": 1440, "height": 900})
    serve_component(page, routes, suffix="/data?table=wide.wide", subpaths=True)

    drawer = page.locator(".flowdash-admin-catalog-drawer")
    columns = drawer.locator(".flowdash-catalog-detail .k").first
    expect(columns).to_contain_text("c29", timeout=20000)
    paper = page.locator(".MuiDrawer-paper").filter(has=columns)
    assert columns.bounding_box()["x"] - paper.bounding_box()["x"] == pytest.approx(24, abs=0.5)


def test_the_data_nav_stays_mounted_while_moving_between_its_pages(page, tmp_path, monkeypatch):
    routes = _wide(tmp_path, monkeypatch, getpass.getuser())
    page.set_viewport_size({"width": 1440, "height": 900})
    serve_component(page, routes, suffix="/data", subpaths=True)

    nav = page.locator(".flowdash-section-nav .lumen-data-nav")
    expect(nav.locator(".Mui-selected")).to_contain_text("Tables", timeout=20000)
    # Watch every frame: a remount takes the nav out of the document for a frame or more.
    nav.evaluate(
        """el => {
            window.dataNav = el;
            window.navLostFrames = 0;
            const watch = () => {
                if (!window.dataNav.isConnected) window.navLostFrames += 1;
                requestAnimationFrame(watch);
            };
            requestAnimationFrame(watch);
        }"""
    )
    items = page.locator(".lumen-data-page .MuiListItemButton-root")
    for label, path, title in [("Metrics", "/data/metrics", "Metrics"), ("wide", "/data", "Tables"), ("Tables", "/data", "Tables")]:
        items.filter(has_text=label).click()
        expect(page.locator(".lumen-data-title")).to_have_text(title, timeout=20000)
        assert _path(page) == path
        # Only the item clicked is marked, across the pages and the sources.
        marked = page.locator(".lumen-data-page .MuiListItemButton-root.Mui-selected")
        expect(marked).to_have_count(1)
        expect(marked).to_contain_text(label)
    # A remount came about 0.6 s after the click, once the new page was built.
    page.wait_for_timeout(1200)
    assert page.evaluate("window.navLostFrames") == 0
    assert nav.evaluate("el => el === window.dataNav")


def test_the_data_nav_stays_in_view_while_the_next_page_loads(page, tmp_path, monkeypatch):
    routes = _wide(tmp_path, monkeypatch, getpass.getuser())
    release = threading.Event()
    show = DataPage.show

    def held(self, path, search=""):
        if path == "metrics":
            release.wait(30)
        return show(self, path, search)

    monkeypatch.setattr(DataPage, "show", held)
    page.set_viewport_size({"width": 1440, "height": 900})
    serve_component(page, routes, suffix="/data", subpaths=True)

    nav = page.locator(".flowdash-section-nav .lumen-data-nav")
    title = page.locator(".lumen-data-title")
    expect(title).to_have_text("Tables", timeout=20000)
    nav.locator(".MuiListItemButton-root").filter(has_text="Metrics").click()
    try:
        expect(title).to_be_hidden(timeout=5000)
        expect(nav).to_be_visible()
        expect(nav.locator(".MuiListItemButton-root").filter(has_text="Tables")).to_be_visible()
    finally:
        release.set()
    expect(title).to_have_text("Metrics", timeout=20000)
    expect(nav).to_be_visible()


def test_the_data_nav_keeps_its_height_and_place_while_the_tables_scroll(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    names = [f"t{i:02}.csv" for i in range(20)]
    for name in names:
        (tmp_path / name).write_text("a,b\n1,2\n")
    (tmp_path / PROJECT_FILE).write_text(f"general:\n  admins: [{getpass.getuser()}]\n")
    routes = build_routes(names, db_path=tmp_path / "dash.db", project=tmp_path / PROJECT_FILE)
    page.set_viewport_size({"width": 1440, "height": 600})
    serve_component(page, routes, suffix="/data", subpaths=True)

    last = page.locator("[class*='flowdash-admin-row-'][class*='t19']")
    expect(last).to_be_attached(timeout=20000)
    footer = page.locator(".lumen-data-footer")
    expect(footer).to_be_visible()
    before = footer.bounding_box()
    assert before["y"] + before["height"] == pytest.approx(600, abs=1)

    page.mouse.move(900, 400)
    for _ in range(10):
        page.mouse.wheel(0, 400)
    expect(last).to_be_in_viewport()
    after = footer.bounding_box()
    assert after["y"] == pytest.approx(before["y"], abs=1)


def test_a_source_in_the_nav_filters_the_tables_it_already_read(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "turbines.csv").write_text("p_name,p_cap\nAlta,6.0\nRoscoe,4.5\n")
    (tmp_path / "sales.csv").write_text("region,revenue\nNorth,120.5\nSouth,98\n")
    (tmp_path / PROJECT_FILE).write_text(f"general:\n  admins: [{getpass.getuser()}]\nuploads:\n  enabled: true\n")
    routes = build_routes(["turbines.csv"], db_path=tmp_path / "dash.db", project=tmp_path / PROJECT_FILE)
    page.set_viewport_size({"width": 1440, "height": 900})
    serve_component(page, routes, suffix="/data", subpaths=True)
    turbines, sales = page.locator(".flowdash-admin-row-turbines--turbines"), page.locator(".flowdash-admin-row-sales--sales")
    expect(turbines).to_contain_text("2 columns", timeout=20000)
    page.locator(".lumen-data-add button").click()
    page.locator(".flowdash-upload-file input[type=file]").set_input_files(str(tmp_path / "sales.csv"))
    expect(page.locator(".flowdash-upload-name input")).to_have_value("sales", timeout=15000)
    page.locator(".flowdash-upload-submit button").click()
    expect(sales).to_contain_text("2 columns", timeout=20000)

    nav = page.locator(".lumen-data-nav-sources")
    nav.get_by_text("sales", exact=True).click()
    expect(page).to_have_url(re.compile(r"/data\?source=sales$"))
    expect(turbines).to_have_count(0)
    expect(sales).to_contain_text("2 columns")
    nav.get_by_text("turbines", exact=True).click()
    expect(page).to_have_url(re.compile(r"/data\?source=turbines$"))
    expect(sales).to_have_count(0)
    expect(turbines).to_contain_text("2 columns")
    page.locator(".lumen-data-nav").get_by_text("Tables", exact=True).click()
    expect(sales).to_be_visible()
    expect(turbines).to_contain_text("2 columns")
    turbines.get_by_text("turbines", exact=True).first.click()
    drawer = page.locator(".flowdash-admin-catalog-drawer")
    expect(drawer).to_contain_text("p_cap", timeout=15000)
    expect(page).to_have_url(re.compile(r"/data\?table=turbines\.turbines$"))
    drawer.get_by_role("button", name="Done").click()
    expect(drawer).to_be_hidden()
