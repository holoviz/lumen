"""The Data section of the sidebar and where the catalog and the metrics move from the admin view, without a browser."""
import getpass

from types import SimpleNamespace

import panel as pn
import pytest

pytest.importorskip("duckdb")

from bokeh.document import Document
from panel.io.state import set_curdoc
from panel_flowdash import AssetItem, MemoryAssetStore, routing
from panel_flowdash.admin import admin_sections
from panel_flowdash.ui import column_label, page_column

from lumen.flowdash import METRICS_KEY, SOURCES_KEY
from lumen.flowdash.add_data import AddDataDialog
from lumen.flowdash.app import build_routes
from lumen.flowdash.catalog import TableInfo, raw_section
from lumen.flowdash.contracts import METRIC_ID
from lumen.flowdash.data_section import SECTION_ID, DataPage, data_view
from lumen.flowdash.metrics import ProjectMetrics
from lumen.flowdash.project import DOCUMENT_SESSION, PROJECT_FILE, load_project
from lumen.flowdash.uploads import UPLOADS_KEY, Uploads
from lumen.sources.duckdb import DuckDBSource
from lumen.tests.flowdash._helpers import FakeSession as Session, make_project
from lumen.tests.flowdash.util import (
    MARKUP, assert_shown_as_text, markdown_html,
)

TABLES = {"orders": "SELECT * FROM (VALUES (1, 'paid', 30), (2, 'open', 20), (3, 'paid', 5)) AS t(order_id, status, amount)"}

YAML = """\
metrics:
  paid:
    description: Value of the orders
    source: shop
    table: orders
    measures:
      amount: SUM(amount)
    dimensions:
      status: status
    parameters:
      since: {type: integer, column: order_id, op: ">="}
  hourly:
    description: Output by hour
    source: shop
    table: hourly_output
    measures:
      output: SUM(kw)
"""


class Context:
    def __init__(self, app):
        self.app = app
        self.is_admin = app.is_admin
        self.opened = []

    def navigate(self, url):
        self.opened.append(url)


@pytest.fixture
def project(tmp_path):
    source = DuckDBSource(uri=":memory:", tables=TABLES, name="shop")
    project = make_project(tmp_path, YAML, source)
    project.context[METRICS_KEY] = ProjectMetrics(project)
    yield project
    source.close()


def page(project, path="", search="", admin=False, **params):
    opened = []
    session = Session(project, admin=admin, **params)
    view = DataPage(session, project, path, search, admin=admin, navigate=opened.append)
    view.opened = opened
    return view


def _text(view):
    return "".join(str(o.object) for o in view.__panel__().select() if isinstance(getattr(o, "object", None), str))


def _admin_names():
    return [section.name for section in admin_sections()]


def _serve(tmp_path, monkeypatch, **params):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "turbines.csv").write_text("p_name,p_cap\nAlta,6.0\n")
    (tmp_path / PROJECT_FILE).write_text(f"general:\n  admins: [{getpass.getuser()}]\n")
    return build_routes(["turbines.csv"], db_path=tmp_path / "dash.db", project=tmp_path / PROJECT_FILE, **params)


# ---------------------------------------------------------------------------
# The section and the admin view


def test_the_data_section_takes_the_catalog_and_metrics_out_of_the_admin_view(tmp_path, monkeypatch):
    routes = _serve(tmp_path, monkeypatch)
    with set_curdoc(Document()):
        app = routes["/"]()
        # Lumen opens on Ask, which lists chats beside the dashboards and reports.
        assert [s.id for s in app.sections] == ["dashboards", "chats", "reports", SECTION_ID]
        # Served below the app's root, which reads /data and /data/<page> from the URL.
        assert app.sections[-1].route == "data"
        names = _admin_names()
        assert "catalog" not in names and "metrics" not in names
        assert "uploads" in names


@pytest.mark.parametrize("params", [{"nav_variant": "left"}, {"sections": "own"}])
def test_the_admin_view_keeps_them_where_the_data_section_is_not_shown(tmp_path, monkeypatch, params):
    from panel_flowdash.sidebar import SidebarSection

    if params.get("sections") == "own":
        own = SidebarSection(id=SECTION_ID, label="Our data", icon="storage", route="ours", view=lambda ctx, path: "")
        params = {"sections": lambda: [own]}
    routes = _serve(tmp_path, monkeypatch, **params)
    with set_curdoc(Document()):
        app = routes["/"]()
        assert all(s.view is not data_view for s in app.sections)
        assert {"catalog", "metrics"} <= set(_admin_names())


def test_the_admin_views_old_routes_lead_to_data():
    from lumen.flowdash.app import _with_moved_admin_sections

    params = {"admin_section_redirects": {"metrics": "/elsewhere"}}
    _with_moved_admin_sections(params)
    redirects = params["admin_section_redirects"]
    assert redirects["catalog"] == "/data" and redirects["metrics"] == "/elsewhere"


def test_the_section_opens_the_page_its_path_names(project):
    context = Context(Session(project, admin=True))
    assert data_view(context, "").page == "tables"
    assert data_view(context, "metrics").page == "metrics"
    assert data_view(context, "metrics/paid").page == "metric"
    assert data_view(context, "nothing/here").page == "tables"


def test_a_visit_within_the_section_updates_the_sessions_page_in_place(project):
    context = Context(Session(project, admin=True))
    first = data_view(context, "")
    layout = first.__panel__()
    nav = layout[0]
    parts = list(nav.objects)
    pages = first._pages_menu
    assert pages.active == (0,)

    again = data_view(context, "metrics")

    # A new page or nav would be mounted anew in the browser, blanking it for a frame.
    assert again is first and again.page == "metrics"
    assert again.__panel__() is layout and layout[0] is nav
    assert list(nav.objects) == parts
    assert pages.active == (1,)
    assert data_view(Context(Session(project, admin=True)), "metrics") is not first
    assert data_view(Context(context.app), "") is first
    context.app.is_admin = False
    assert data_view(Context(context.app), "").admin is False


async def test_documents_only_navigation_releases_the_session(tmp_path):
    path = tmp_path / PROJECT_FILE
    path.write_text(f'''documents:
  project_id: reports
  storage: /private
  image: "{'a' * 64}"
  access: {{allow_users: [bo]}}
''')
    project = load_project(path)
    app = Session(project)
    session = SimpleNamespace()
    app.editor = SimpleNamespace(context={DOCUMENT_SESSION: session})
    view = DataPage(app, project)
    assert view.documents.session is session and session.on_change
    view.show('metrics')
    assert view.documents is None and session.on_change is session.on_close is None
    assert 'This page is unavailable' in _text(view)
    assert [item['label'] for item in view._pages_menu.items] == ['Documents']
    app.editor.context.clear()
    view.show('documents')
    assert 'This page is unavailable' in _text(view)
    assert not view._pages_menu.items and not view._narrow_nav().objects


def test_the_nav_column_carries_the_section_nav_class(project):
    nav = page(project, admin=True).__panel__()[0]
    assert "flowdash-section-nav" in nav.css_classes


def test_picking_a_source_unmarks_the_pages_at_once(project):
    view = page(project, admin=True)
    pages, sources = view._pages_menu, view._sources_menu
    assert pages.active == (0,)
    sources._process_click({}, (0,), sources.items[0])
    assert pages.active is None and sources.active == (0,)
    assert view.opened == ["/data?source=shop"]
    pages._process_click({}, (1,), pages.items[1])
    assert sources.active is None and pages.active == (1,)


def test_a_source_listing_its_tables_counts_them_in_the_same_nav(project):
    view = page(project, "metrics", admin=True)
    nav = view.__panel__()[0]
    pages = view._pages_menu
    view.n_tables = 0
    view._listed()
    assert view.__panel__()[0] is nav and view._pages_menu is pages
    assert pages.items[0]["secondary"] == "1"


@pytest.mark.parametrize("path", ["", "metrics"])
def test_the_tables_and_metrics_sit_in_a_wide_page_column(project, path):
    columns = [obj for obj in page(project, path, admin=True).__panel__().select(pn.ui.Column)
               if "lumen-data-column" in obj.css_classes]
    assert len(columns) == 1 and page_column("wide").items() <= columns[0].styles.items()


# ---------------------------------------------------------------------------
# Tables


def _deletes(catalog):
    """Whether the open table's drawer menu offers to delete its upload."""
    return catalog._drawer_menu.visible and any(item["action"] == "delete" for item in catalog._drawer_menu.items)


def _switches(view):
    """The assistant switches of the catalog's rows; a session that may not change them sees chips."""
    if [c["kind"] for c in view._table.columns if c["key"] == "assistant"] != ["switch"]:
        return []
    return [row["assistant"] for row in view._table.object if "assistant" in row]


def _cells_text(value):
    """The text of DataTable cells, as the browser shows and searches it."""
    if isinstance(value, dict):
        return " ".join(_cells_text(v) for k, v in value.items() if k != "_search")
    if isinstance(value, list):
        return " ".join(_cells_text(v) for v in value)
    return "" if value is None or isinstance(value, bool) else str(value)


def test_the_nav_counts_the_data_and_filters_by_source(project):
    view = page(project, admin=True)
    text = _text(view)
    assert "1 source · 1 table · 2 metrics" in text and "Admin, Uploads" in text
    nav = next(o for o in view.__panel__().select() if "lumen-data-nav-sources" in getattr(o, "css_classes", []))
    nav._process_click({}, (0,), nav.items[0])
    assert view.opened == ["/data?source=shop"]
    assert page(project, search="?source=shop", admin=True).catalog.filter == "source:shop"


def test_an_admin_turns_tables_off_and_adds_data(project):
    view = page(project, admin=True)
    catalog = view.catalog
    assert [r["table"] for r in catalog.rows()] == ["orders"]
    assert _switches(catalog) and not any(s.get("disabled") for s in _switches(catalog))
    assert catalog.set_assistant("shop", "orders", False)
    assert raw_section(project) == {"shop": {"tables": {"orders": {"assistant": False}}}}
    assert "From the command line" not in _text(view) and "Served by the app" in _text(view)
    assert catalog.may_add()
    catalog.add_data("connect")
    assert catalog._upload_dialog._mode.visible and catalog._upload_dialog.connecting


def test_a_viewer_sees_status_and_no_add_data_where_uploads_are_off(project):
    view = page(project)
    catalog = view.catalog
    assert not _switches(catalog)
    assert not catalog.set_assistant("shop", "orders", False) and raw_section(project) == {}
    assert not catalog.may_add()
    assert "Adding files is off in this app." in _text(view)
    catalog.add_data()
    assert catalog.upload_dialog() is None and not catalog.upload_slot.objects
    assert not [o for o in view.__panel__().select(AddDataDialog)]


def test_a_viewer_allowed_to_upload_adds_a_file_without_the_connect_tab(project):
    project.set("uploads", {"enabled": True})
    view = page(project)
    catalog = view.catalog
    assert catalog.may_add() and "You can add files" in _text(view)
    assert not catalog.upload_slot.objects
    catalog.add_data("connect")
    dialog = catalog._upload_dialog
    assert not dialog._mode.visible and not dialog.connecting
    dialog.choose(b"region,revenue\nNorth,1\n", "sales.csv")
    assert dialog._preview.tables == ["sales"] and "Added as the source sales" in dialog._note.object
    dialog._assistant.value = False
    assert dialog.submit() is not None
    assert view.opened == [] and "sales" in [s.ref for s in view.sources]
    assert raw_section(project)["sales"] == {"tables": {"sales": {"assistant": False}}}
    catalog.open_table("sales", "sales")
    # The viewer uploaded it themself ("bo", Session's default user), so they, not just an admin, may delete it.
    assert _deletes(catalog) and catalog.delete_upload()
    assert "sales" not in project.context[SOURCES_KEY]


def test_a_viewer_cannot_delete_someone_elses_upload(project):
    project.set("uploads", {"enabled": True})
    uploader = page(project, user="ana")
    uploader.catalog.add_data()
    uploader.catalog._upload_dialog.choose(b"region,revenue\nNorth,1\n", "sales.csv")
    assert uploader.catalog._upload_dialog.submit() is not None
    stranger = page(project, user="bo")
    stranger.catalog.open_table("sales", "sales")
    assert not _deletes(stranger.catalog) and not stranger.catalog.delete_upload()
    assert "sales" in project.context[SOURCES_KEY]


def test_a_tables_row_menu_offers_what_the_session_may_do(project):
    project.set("uploads", {"enabled": True})
    uploader = page(project, user="ana")
    uploader.catalog.add_data()
    uploader.catalog._upload_dialog.choose(b"region,revenue\nNorth,1\n", "sales.csv")
    assert uploader.catalog._upload_dialog.submit() is not None

    def actions(view, ref, table):
        return [item["action"] for item in view.catalog.table_actions(view.catalog._row(ref, table))]

    def row_menus(view):
        return [row["menu"] for row in view.catalog._table.object if row.get("menu")]

    admin = page(project, admin=True, user="cy")
    assert actions(admin, "shop", "orders") == ["refresh", "enrich", "describe", "access"]
    assert actions(admin, "sales", "sales") == ["refresh", "enrich", "describe", "access", "delete"]
    assert len(row_menus(admin)) == 2
    # Clicking the row opens its drawer, so a session that may do nothing else gets no menu.
    stranger = page(project, user="bo")
    assert actions(stranger, "shop", "orders") == actions(stranger, "sales", "sales") == []
    assert row_menus(stranger) == []
    owner = page(project, user="ana")
    assert actions(owner, "sales", "sales") == ["delete"]

    # Deleting from a row asks first without opening the table's drawer.
    owner.catalog.run("delete", "sales", "sales")
    assert owner.catalog._confirm_dialog.open and not owner.catalog._drawer.open
    assert owner.catalog.delete_upload()
    assert "sales" not in project.context[SOURCES_KEY]


def test_a_row_menu_action_runs_once_and_only_for_the_drawers_latest_open(project):
    catalog = page(project, admin=True, user="cy").catalog
    jobs = []
    catalog._schedule = lambda work, done: jobs.append((work, done))
    described = []
    catalog.open_descriptions_editor = lambda: described.append(catalog.selected)

    def finish():
        for work, done in jobs:
            work()
            done()
        jobs.clear()

    # Closing the drawer and opening the table again before its columns are read drops the menu's action.
    catalog.run("describe", "shop", "orders")
    catalog.close_table()
    catalog.open_table("shop", "orders")
    finish()
    assert described == [] and catalog._detail is not None

    catalog.close_table()
    catalog.run("describe", "shop", "orders")
    catalog.run("describe", "shop", "orders")
    finish()
    assert described == [("shop", "orders")]

    refreshed = []
    catalog.refresh_table = lambda ref, table: refreshed.append((ref, table))
    catalog._infos[("shop", "orders")] = TableInfo(loading=True)
    catalog.run("refresh", "shop", "orders")
    assert refreshed == []


def test_the_table_drawer_opens_from_the_url_and_names_what_uses_the_table(project):
    store = MemoryAssetStore()
    model = store.create_asset("bo", "Orders")
    model.items = [AssetItem("t", "Lumen/table", config={"ref": "shop", "table": "orders"})]
    store.save_asset(model)
    view = page(project, search="?table=shop.orders", store=store)
    catalog = view.catalog
    assert catalog._drawer.open and catalog.selected == ("shop", "orders")
    assert [b.label for b in catalog._used_links] == ["Orders", "paid"]
    catalog._used_links[1].clicks += 1
    assert view.opened[-1] == "/data/metrics/paid"


def test_an_empty_app_says_how_data_gets_there(tmp_path):
    path = tmp_path / PROJECT_FILE
    path.write_text("")
    empty = load_project(path, {SOURCES_KEY: {}})
    empty.context[UPLOADS_KEY] = Uploads(tmp_path / "uploads", empty.context[SOURCES_KEY], project=empty)
    admin = page(empty, admin=True)
    assert "No data yet" in _text(admin) and "lumen serve turbines.csv" in _text(admin)
    assert any("lumen-data-empty-add" in getattr(o, "css_classes", []) for o in admin.__panel__().select())
    viewer = page(empty)
    assert "An admin can add files or connect a database." in _text(viewer)
    assert not any("lumen-data-empty-add" in getattr(o, "css_classes", []) for o in viewer.__panel__().select())


# ---------------------------------------------------------------------------
# Metrics


def test_the_metrics_list_their_checks_and_an_admin_gets_the_banner(project):
    view = page(project, "metrics", admin=True)
    metrics = view.metrics
    assert [s.check for s in metrics.statuses()] == ["valid", "table"]
    assert metrics._banner.visible and "hourly can" in metrics._banner[0][0].object
    assert "hourly_output" in metrics._banner[0][0].object
    metrics.open("paid")
    assert view.opened == ["/data/metrics/paid"]
    assert set(metrics._menus) == {"paid", "hourly"}


def test_a_viewer_gets_the_metrics_without_editing_or_the_banner(project):
    metrics = page(project, "metrics").metrics
    assert not metrics._banner.visible and not metrics._menus and not metrics._new.visible


def test_the_metric_page_shows_the_definition_and_runs_try_it(project):
    view = page(project, "metrics/paid")
    metric = view.metric
    text = _text(view)
    assert "Keeps rows with order_id &gt;= since." in text and "SUM(amount)" in text
    assert metric.controller is None
    metric._inputs["since"][0].value = "2"
    metric._filter.value = "paid"
    result = metric.run()
    assert result.error is None and result.rows == [["paid", 5]]
    assert "LIMIT" in result.sql and metric._sql_card.visible


def test_a_cleared_field_of_the_metric_page_asks_for_nothing(project):
    metric = page(project, "metrics/paid").metric
    assert metric.query().order_by == ["-amount"]
    metric._order._process_events({"value_input": ""})
    metric._inputs["since"][0]._process_events({"value_input": ""})
    assert metric._order.value == "-amount"
    query = metric.query()
    assert query.order_by == [] and "since" not in query.parameters


def test_the_metric_page_shows_the_type_of_each_measure_and_dimension(project):
    view = page(project, "metrics/paid")
    text = _text(view)
    assert 'title="Number">numbers</span>amount</span>' in text
    assert 'title="Category">category</span>status</span>' in text
    assert view.metric._group.options == {"Nothing": "", column_label("status", "categorical"): "status"}


def test_the_metric_page_names_the_project_file_under_windows_path_semantics(project):
    # On Windows, project.path is a backslash-joined drive path; the breadcrumb must
    # still show just the file name instead of the raw path (rsplit("/", ...) alone
    # leaves backslashes untouched).
    project.path = r"C:\Users\ana\Documents\project.yaml"
    text = _text(page(project, "metrics/paid"))
    assert "project.yaml" in text and "C:\\Users" not in text


def test_the_metric_page_says_where_a_metric_is_defined_as_caption_text(project):
    view = page(project, "metrics/paid")
    text = _text(view)
    assert f'<span class="origin muted small">{PROJECT_FILE}</span>' in text and "chip outlined" not in text
    # Try it goes under the definition below MUI's lg breakpoint.
    assert view.metric._layout.sx["@media (max-width: 1199.95px)"]["flexDirection"] == "column"


def test_a_failing_metric_page_says_why_and_try_it_waits(project):
    store = MemoryAssetStore()
    model = store.create_asset("bo", "Power")
    model.items = [AssetItem("m", METRIC_ID, config={"metric": "hourly"})]
    store.save_asset(model)
    view = page(project, "metrics/hourly", admin=True, store=store)
    text = _text(view)
    assert "This metric can&#x27;t run" in text and "has no table &#x27;hourly_output&#x27;" in text
    assert "Power shows this error where it uses the metric." in text
    assert "the table it reads is missing" in text
    assert view.metric.controller is not None


def test_an_admin_edits_a_metric_from_its_page(project):
    view = page(project, "metrics/paid", admin=True)
    controller = view.metric.controller
    controller.open_metric("paid")
    assert controller._drawer.open
    controller.run("delete", "paid")
    assert controller.confirm()
    assert view.opened == ["/data/metrics"] and "paid" not in load_project(project.path).raw("metrics")


def test_an_admins_metric_page_builds_only_the_editor_not_the_metrics_table(project, monkeypatch):
    from lumen.flowdash import metrics_admin

    built = []
    monkeypatch.setattr(metrics_admin.MetricsSettings, "refresh", lambda self: built.append(self))
    controller = page(project, "metrics/paid", admin=True).metric.controller
    assert isinstance(controller, metrics_admin.MetricDrawer) and built == []
    assert not hasattr(controller, "_table")


def test_the_metrics_count_only_the_dashboards_the_session_may_open(project):
    store = MemoryAssetStore()
    for owner in ("ana", "bo"):
        model = store.create_asset(owner, f"{owner}'s")
        model.items = [AssetItem("m", METRIC_ID, config={"metric": "paid"})]
        store.save_asset(model)
    assert [r.title for r in page(project, "metrics", store=store).metrics.usage()["paid"]] == ["bo's"]
    admin = page(project, "metrics", admin=True, store=store)
    assert sorted(r.title for r in admin.metrics.usage()["paid"]) == ["ana's", "bo's"]


def test_a_source_listed_without_its_credentials_offers_to_enter_them_again(project, monkeypatch):
    from panel_flowdash.secret_store import (
        KEY_ENV, encryption_available, fernet_key,
    )

    if not encryption_available():
        pytest.skip("needs cryptography")
    monkeypatch.setenv(KEY_ENV, fernet_key())
    monkeypatch.setattr(Uploads, "_open", lambda self, location, ref: DuckDBSource(
        uri=":memory:", tables={"readings": "SELECT 1 AS kw"}, name=ref))
    uploads = project.context[UPLOADS_KEY]
    uploads.connect("postgresql://ana:hunter2@db.example.com/plant", "plant", app=Session(project, admin=True))
    monkeypatch.setenv(KEY_ENV, fernet_key())
    sources = project.context[SOURCES_KEY]
    sources.pop("plant")
    restored = project.context[UPLOADS_KEY] = Uploads(uploads.directory, sources, project=project)
    restored.restore()

    view = page(project, admin=True)
    text = _text(view)
    assert "Credentials can&#x27;t be read; enter them again" in text and "hunter2" not in text
    menus = [o for o in view.__panel__().select() if "lumen-data-source-menu" in getattr(o, "css_classes", [])]
    assert [item["label"] for item in menus[0].items] == ["Enter credentials again", "Remove source"]
    view.reconnect(next(s for s in view.sources if s.ref == "plant"))
    dialog = view.catalog._upload_dialog
    assert dialog.connecting and dialog._ref.value == "plant"
    assert dialog._location.value == "postgresql://ana:***@db.example.com/plant"


def test_a_file_outside_the_project_is_shown_by_its_name(project, tmp_path):
    from lumen.flowdash.nodes import set_served_files

    set_served_files(project.context[SOURCES_KEY]["shop"], {"orders": "/srv/data/orders.parquet"})
    admin, viewer = page(project, admin=True).catalog, page(project).catalog
    name = admin._table.object[0]["name"]
    assert name["secondary"] == "orders.parquet" and name["title"] == "/srv/data/orders.parquet"
    viewer_text = _cells_text(viewer._table.object[0])
    assert "orders.parquet" in viewer_text and "/srv/data" not in viewer_text


def test_an_upload_shows_on_the_tables_page_at_once(project):
    view = page(project, admin=True)
    assert [s.ref for s in view.sources] == ["shop"]
    uploads = project.context[UPLOADS_KEY]
    upload = uploads.add(b"region,revenue\nNorth,1\n", "sales.csv", app=Session(project, admin=True))
    view.catalog._on_uploaded(upload)
    assert [s.ref for s in view.sources] == ["shop", "sales"] and view.opened == []
    assert "sales" in _text(view)


def test_removing_a_source_draws_the_page_again(project, monkeypatch):
    monkeypatch.setattr(Uploads, "_open", lambda self, location, ref: DuckDBSource(
        uri=":memory:", tables={"readings": "SELECT 1 AS kw"}, name=ref))
    view = page(project, admin=True)
    project.context[UPLOADS_KEY].connect("plant.db", "plant", app=Session(project, admin=True))
    view.reload()
    assert "plant" in [s.ref for s in view.sources]
    view.remove_source("plant")
    assert [s.ref for s in view.sources] == ["shop"]


def test_a_database_file_is_shown_relative_to_the_project(project, tmp_path):
    from lumen.flowdash.data import display_path

    roots = [tmp_path]
    assert display_path(f"sqlite:///{tmp_path}/data/plant.db", roots) == "sqlite:///data/plant.db"
    assert display_path(f"duckdb:///{tmp_path}/w.duckdb?access_mode=read_only", roots) == (
        "duckdb:///w.duckdb?access_mode=read_only"
    )
    assert display_path("sqlite:////srv/elsewhere/plant.db", roots) == "sqlite:///plant.db"
    assert display_path("sqlite:///plant.db", roots) == "sqlite:///plant.db"
    assert display_path("postgresql://ana:pw@db/plant", roots) == "postgresql://ana:***@db/plant"
    database = tmp_path / "data" / "fleet.duckdb"
    database.parent.mkdir()
    import duckdb

    duckdb.connect(str(database)).close()
    project.context[SOURCES_KEY]["fleet"] = DuckDBSource(uri=str(database), tables=TABLES, name="fleet")
    text = _text(page(project))
    assert "data/fleet.duckdb" in text and str(tmp_path) not in text


def test_a_connector_source_offers_its_fields_again_without_its_secrets(project, monkeypatch):
    from dataclasses import replace

    from panel_flowdash.secret_store import (
        KEY_ENV, encryption_available, fernet_key,
    )

    from lumen.flowdash import connectors

    if not encryption_available():
        pytest.skip("needs cryptography")
    monkeypatch.setenv(KEY_ENV, fernet_key())
    monkeypatch.setattr(connectors, "_CONNECTORS", {**connectors._CONNECTORS, "snowflake": replace(
        connectors.SNOWFLAKE, requires=(), build=lambda values: DuckDBSource(
            uri=":memory:", tables={"orders": "SELECT 1 AS id"}))})
    values = {"account": "acme", "user": "LUMEN", "password": "hunter2-secret", "database": "ANALYTICS"}
    uploads = project.context[UPLOADS_KEY]
    uploads.connect(name="sales", app=Session(project, admin=True), connector="snowflake", values=values)
    monkeypatch.setenv(KEY_ENV, fernet_key())
    sources = project.context[SOURCES_KEY]
    sources.pop("sales")
    restored = project.context[UPLOADS_KEY] = Uploads(uploads.directory, sources, project=project)
    restored.restore()

    view = page(project, admin=True)
    assert "snowflake://LUMEN@acme/ANALYTICS" in _text(view) and "hunter2" not in _text(view)
    view.reconnect(next(s for s in view.sources if s.ref == "sales"))
    dialog = view.catalog._upload_dialog
    assert dialog.connecting and dialog.connector.name == "snowflake" and dialog._ref.value == "sales"
    assert dialog.values()["account"] == "acme" and dialog.values()["password"] == ""


def test_an_error_shown_with_a_table_never_shows_a_server_folder():
    from lumen.flowdash.catalog import safe_error
    from lumen.flowdash.data import hide_paths

    error = OSError('IO Error: No files found that match the pattern "/home/ana/private/plant.parquet"')
    assert safe_error(error) == 'IO Error: No files found that match the pattern "plant.parquet"'
    assert hide_paths(r"unable to open C:\\Users\\ana\\plant.db") == "unable to open plant.db"
    kept = "see https://example.com/a/b.csv, data/a.csv and 1/2"
    assert hide_paths(kept) == kept


def test_the_ask_homes_add_data_link_opens_the_dialog_only_for_someone_who_may_add(project):
    assert page(project, search="?add=1").catalog._upload_dialog is None
    project.set("uploads", {"enabled": True})
    assert page(project, search="?add=1").catalog._upload_dialog._dialog.open
    assert page(project, search="?add=0").catalog._upload_dialog is None


# ---------------------------------------------------------------------------
# A slow source does not hold up the page


class SlowSource(DuckDBSource):
    """A source that records when it is listed or counted, as a slow remote database would be."""

    def get_tables(self):
        self.__dict__.setdefault("reads", []).append("tables")
        return super().get_tables()

    def get_metadata(self, table):
        self.__dict__.setdefault("reads", []).append(f"metadata {table}")
        return super().get_metadata(table)


@pytest.fixture
def slow_project(tmp_path):
    source = SlowSource(uri=":memory:", tables=TABLES, name="warehouse")
    source.reads = []
    sources = {"warehouse": source}
    path = tmp_path / PROJECT_FILE
    path.write_text("")
    project = load_project(path, {SOURCES_KEY: sources})
    project.context[UPLOADS_KEY] = Uploads(tmp_path / "uploads", sources, project=project)
    project.context[METRICS_KEY] = ProjectMetrics(project)
    return project, source


@pytest.fixture
def jobs(monkeypatch):
    """The work the page leaves to a worker thread, run only when the test says so."""
    from lumen.flowdash import nodes

    class Jobs(list):
        def run(self):
            while self:
                work, done = self.pop(0)
                work()
                done()

    queued = Jobs()
    monkeypatch.setattr(nodes, "in_background", lambda work, done, pool=None: queued.append((work, done)))
    return queued


def _row_text(view, table):
    return _cells_text(next(row for row in view.catalog._table.object if row["id"].endswith(f"--{table}")))


def test_the_tables_page_draws_before_a_source_lists_or_counts_its_tables(slow_project, jobs):
    project, source = slow_project
    view = page(project, admin=True)
    # Drawn without a query: the source's card and the table say its tables are being listed.
    assert source.reads == []
    assert "Listing its tables" in _text(view)
    assert "Listing its tables" in _cells_text(view.catalog._table.object)
    assert view.n_tables == 0 and jobs

    jobs.run()
    assert source.reads[0] == "tables"
    assert view.n_tables == 1 and "1 table" in _text(view) and "Listing its tables" not in _text(view)
    assert "3" in _row_text(view, "orders") and "3 columns" in _row_text(view, "orders")


def test_a_tables_rows_read_once_draw_at_once_for_the_next_session(slow_project, jobs):
    project, source = slow_project
    page(project, admin=True)
    jobs.run()
    reads = list(source.reads)

    # The next visit, by anyone, finds the tables and their rows in the catalog.
    view = page(project, user="ana")
    assert source.reads == reads and not jobs
    assert "3 columns" in _row_text(view, "orders") and "Reading" not in _row_text(view, "orders")


def test_a_table_being_read_shows_reading_until_its_rows_are_known(slow_project, jobs):
    from lumen.flowdash.catalog import list_tables

    project, source = slow_project
    list_tables(source)
    view = page(project, admin=True)
    assert "Reading" in _row_text(view, "orders")
    jobs.run()
    assert "Reading" not in _row_text(view, "orders") and "3 columns" in _row_text(view, "orders")


def test_refreshing_a_source_forgets_what_the_catalog_kept_of_it(slow_project, jobs):
    from lumen.flowdash.catalog import cached_info, known_tables
    from lumen.flowdash.metadata import invalidate_source, invalidate_table

    project, source = slow_project
    page(project, admin=True)
    jobs.run()
    assert known_tables(source) == ["orders"] and cached_info(source, "orders").rows == 3
    invalidate_table(source, "orders")
    assert cached_info(source, "orders") is None and known_tables(source) == ["orders"]
    invalidate_source(source)
    assert known_tables(source) is None


def test_a_source_that_cannot_list_its_tables_says_why_without_listing_again(slow_project, jobs, monkeypatch):
    project, source = slow_project
    monkeypatch.setattr(SlowSource, "get_tables", lambda self: self.reads.append("tables") or 1 / 0)
    view = page(project, admin=True)
    jobs.run()
    assert source.reads == ["tables"]
    assert "Could not list its tables" in _cells_text(view.catalog._table.object)
    page(project, admin=True)
    assert not jobs and source.reads == ["tables"]


def test_a_source_the_user_may_not_access_is_not_named_while_it_lists_or_fails(tmp_path, jobs, monkeypatch):
    from lumen.flowdash.catalog import CATALOG_KEY, ProjectCatalog

    open_source = SlowSource(uri=":memory:", tables=TABLES, name="warehouse")
    secret = SlowSource(uri=":memory:", tables=TABLES, name="secret")
    sources = {"warehouse": open_source, "secret": secret}
    path = tmp_path / PROJECT_FILE
    path.write_text("catalog:\n  secret:\n    access:\n      deny_users: [bo]\n")
    project = load_project(path, {SOURCES_KEY: sources})
    project.context[CATALOG_KEY] = ProjectCatalog(project)
    project.context[METRICS_KEY] = ProjectMetrics(project)

    def table_text(view):
        return _cells_text(view.catalog._table.object)

    view = page(project, user="bo")
    assert "warehouse" in table_text(view) and "secret" not in table_text(view)
    assert not any("secret" in chip.label for chip in view.catalog._chip_row)
    assert page(project, admin=True, user="ana").catalog._unlisted == ["warehouse", "secret"]

    monkeypatch.setattr(SlowSource, "get_tables", lambda self: 1 / 0)
    jobs.run()
    view = page(project, user="bo")
    assert "Could not list its tables" in table_text(view) and "secret" not in table_text(view)
    assert "secret" in page(project, admin=True, user="ana").catalog._listing_errors


def test_sessions_reading_the_same_table_at_once_read_it_once(monkeypatch):
    import threading

    from concurrent.futures import Future

    from lumen.flowdash.catalog import shared_read

    started, waiting, release, calls = threading.Event(), threading.Event(), threading.Event(), []
    result = Future.result

    def wait_for_result(future, timeout=None):
        waiting.set()
        return result(future, timeout)

    monkeypatch.setattr(Future, "result", wait_for_result)

    def read():
        calls.append(1)
        started.set()
        release.wait(5)
        return "rows"

    results = []
    first = threading.Thread(target=lambda: results.append(shared_read(("info", "t"), read)))
    first.start()
    started.wait(5)
    second = threading.Thread(target=lambda: results.append(shared_read(("info", "t"), read)))
    second.start()
    # The first read finishes only once the second session waits for it, or the second would read again.
    assert waiting.wait(5)
    release.set()
    first.join(5)
    second.join(5)
    assert results == ["rows", "rows"] and calls == [1]


def test_the_page_of_an_unknown_metric_shows_the_name_from_the_url_as_text(project):
    view = page(project, f"metrics/{MARKUP}")
    html = markdown_html(view.__panel__())
    assert_shown_as_text(html)
    assert "<p>The project defines no metric of this name, or no longer does.</p>" in html


def test_a_failing_metric_page_shows_the_table_and_dashboard_names_as_text(project):
    project.set("metrics", {"hourly": {"source": "shop", "table": MARKUP, "measures": {"output": "SUM(kw)"}}})
    store = MemoryAssetStore()
    model = store.create_asset("bo", MARKUP)
    model.items = [AssetItem("m", METRIC_ID, config={"metric": "hourly"})]
    store.save_asset(model)
    view = page(project, "metrics/hourly", admin=True, store=store)
    assert view.metric.status.check == "table"
    assert_shown_as_text(markdown_html(view.__panel__()))


def test_a_source_filter_keeps_the_tables_and_what_they_read(project):
    view = page(project, admin=True)
    catalog = view.catalog
    info = catalog._infos[("shop", "orders")]
    view.show("", "?source=shop")
    assert view.catalog is catalog and catalog.filter == "source:shop"
    assert catalog._infos[("shop", "orders")] is info
    view.show("", "?table=shop.orders")
    assert view.catalog is catalog and catalog.filter == "all" and catalog.selected == ("shop", "orders")
    refreshes, selected = [], []
    catalog._on_select = selected.append
    original = catalog.refresh
    catalog.refresh = lambda: refreshes.append(1) or original()
    view.show("", "?table=shop.orders")
    assert catalog.selected == ("shop", "orders") and selected == [] and len(refreshes) == 1
    # Leaving the table for a source closes the drawer without changing the URL that asked for the source.
    view.show("", "?source=shop")
    assert catalog.selected is None and not catalog._drawer.open and selected == []
    view.show("", "")
    assert view.catalog is catalog and catalog.filter == "all"
    # Drawn again after the data changed, the tables are read again.
    view.reload()
    assert view.catalog is not catalog


@pytest.mark.parametrize("root", ["", "/a", "/x/a"])
def test_a_change_to_the_page_shown_draws_it_again_under_a_mount(project, monkeypatch, root):
    view = page(project, admin=True)
    reloads = []
    monkeypatch.setattr(view, "reload", lambda **_: reloads.append(1))
    location = SimpleNamespace(pathname=f"{root}/data", path="/data", root=root, search="")
    monkeypatch.setattr(routing, "_served", lambda _location: True)
    monkeypatch.setattr(pn.state, "_location", location)
    view._changed("/data")
    assert (reloads, view.opened) == ([1], [])
    view._changed("/data?source=shop")
    assert view.opened == ["/data?source=shop"]


def test_source_access_dialog_builds_lazily_on_first_open(project):
    """DataPage does not construct the hidden source access dialog until edit_source_access is called."""
    view = page(project, admin=True)
    assert view._access_dialog is None
    assert view._access_dialog_slot is not None and list(view._access_dialog_slot.objects) == []

    assert view.edit_source_access("shop")
    assert view._access_dialog is not None and view._access_dialog.is_open
    assert len(view._access_dialog_slot.objects) == 1
