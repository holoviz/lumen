"""Unit tests for LS5 browser/wire optimizations: route-aware extensions, lazy nodes, and lazy Data drawers/dialogs."""
from __future__ import annotations

import getpass

from types import SimpleNamespace
from urllib.parse import urlsplit

import panel as pn
import pytest

pytest.importorskip("duckdb")

from bokeh.document import Document
from panel.io.document import MockSessionContext
from panel.io.state import set_curdoc
from panel_flowdash import (
    AssetItem, AssetModel, AssetStore, FlowDash,
)
from panel_flowdash.admin import PermissionDialog
from panel_flowdash.agent import DashboardOps
from panel_flowdash.auth import Identity, Permission

from lumen.flowdash import (
    COMPONENTS, DATA_ID, DECKGL_ID, SOURCE_ID, SOURCES_KEY, SQL_ID, TABLE_ID,
    VIEW_ID,
)
from lumen.flowdash.app import _route_needed_extensions, build_routes
from lumen.flowdash.catalog_admin import CatalogSettings
from lumen.flowdash.data_section import DataPage
from lumen.flowdash.metric_page import MetricPage
from lumen.flowdash.metrics_admin import MetricDrawer, MetricsSettings
from lumen.flowdash.project import PROJECT_FILE, load_project
from lumen.sources.duckdb import DuckDBSource


class _ServerSession(MockSessionContext):
    @property
    def request(self):
        req = super().request
        req.app_path = req.path = self.url.path
        req.uri = self.url.geturl()
        req.protocol = "http"
        req.host = "127.0.0.1"
        return req

    @property
    def server_context(self):
        return True


def _seed_asset(store: AssetStore, asset_id: str, items: list[AssetItem], *, tile_layout=None, kind="dashboard", permission=None):
    user = getpass.getuser()
    model = AssetModel(
        asset_id=asset_id,
        user_id=user,
        title=asset_id,
        items=items,
        tile_layout=tile_layout or [],
        kind=kind,
        permission=permission or Permission(),
    )
    store.save_asset(model)


def _session_exts(
    routes, path: str, *, inline: bool = False, served: bool = True, populate_location: bool = True,
) -> list[str]:
    doc = Document()
    url = urlsplit(path)
    if served:
        session = _ServerSession(doc)
        session.url = url
        doc._session_context = lambda: session
    prev_inline = pn.config.inline
    pn.config.inline = inline
    try:
        with set_curdoc(doc):
            if populate_location and pn.state.location is not None:
                pn.state.location.param.update(
                    pathname=url.path,
                    search=("?" + url.query) if url.query else "",
                )
            routes["/"]()
            return list(pn.state._extensions_.get(doc, []))
    finally:
        pn.config.inline = prev_inline
        pn.state._extensions_.pop(doc, None)
        pn.state._onload.pop(doc, None)


def test_route_extensions_defer_unused_libraries_and_keep_needed_ones(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sales.csv").write_text("region,amount\nNorth,10\nSouth,20\n")
    db = tmp_path / "dash.db"
    store = AssetStore(str(db))
    _seed_asset(
        store,
        "charts-only",
        [
            AssetItem(instance_id="q", component_id=SQL_ID),
            AssetItem(instance_id="chart", component_id=VIEW_ID),
        ],
        tile_layout=[
            {"instance_id": "q", "visible": False},
            {"instance_id": "chart", "visible": True},
        ],
    )
    _seed_asset(
        store,
        "charts-and-table",
        [
            AssetItem(instance_id="chart", component_id=VIEW_ID),
            AssetItem(instance_id="tbl", component_id=DATA_ID),
        ],
        tile_layout=[
            {"instance_id": "chart", "visible": True},
            {"instance_id": "tbl", "visible": True},
        ],
    )
    _seed_asset(
        store,
        "saved-report",
        [
            AssetItem(instance_id="q", component_id=SQL_ID),
            AssetItem(instance_id="chart", component_id=VIEW_ID),
        ],
        tile_layout=[
            {"instance_id": "q", "visible": False},
            {"instance_id": "chart", "visible": True},
        ],
        kind="report",
    )
    _seed_asset(
        store,
        "saved-chat",
        [AssetItem(instance_id="chart", component_id=VIEW_ID)],
        kind="chat",
    )
    _seed_asset(
        store,
        "private-dash",
        [
            AssetItem(instance_id="chart", component_id=VIEW_ID),
            AssetItem(instance_id="tbl", component_id=DATA_ID),
        ],
        permission=Permission(allow_users=frozenset({"someone-else"}), deny_users=frozenset({getpass.getuser()})),
    )

    routes = build_routes(["sales.csv"], db_path=db, notifications=False)

    # Non-asset routes drop codeeditor, tabulator, and vega while keeping deckgl eager.
    for path in ("/", "/?view=browse", "/data"):
        exts = _session_exts(routes, path)
        assert "vega" not in exts
        assert "tabulator" not in exts
        assert "codeeditor" not in exts
        assert "deckgl" in exts

    # Charts-only dashboard keeps vega, drops tabulator (hidden SQL node) and codeeditor.
    exts = _session_exts(routes, "/asset/charts-only")
    assert "vega" in exts
    assert "tabulator" not in exts
    assert "codeeditor" not in exts

    # Empty pn.state.location falls back to request path and query on initial HTTP load.
    exts = _session_exts(routes, "/asset/charts-only", populate_location=False)
    assert "vega" in exts
    assert "tabulator" not in exts
    assert "codeeditor" not in exts

    # Report assets include hidden nodes so tabulator stays eager for reports.
    exts = _session_exts(routes, "/asset/saved-report")
    assert "vega" in exts
    assert "tabulator" in exts
    assert "codeeditor" not in exts

    # Charts + visible table keeps both vega and tabulator, drops codeeditor.
    exts = _session_exts(routes, "/asset/charts-and-table")
    assert "vega" in exts
    assert "tabulator" in exts
    assert "codeeditor" not in exts

    # Saved chat keeps vega and tabulator, drops codeeditor.
    exts = _session_exts(routes, "/asset/saved-chat")
    assert "vega" in exts
    assert "tabulator" in exts
    assert "codeeditor" not in exts

    # Unauthorized asset does not leak its component extensions.
    exts = _session_exts(routes, "/asset/private-dash")
    assert "vega" not in exts
    assert "tabulator" not in exts
    assert "codeeditor" not in exts

    # Inline mode and unserved sessions leave all extensions untouched.
    exts = _session_exts(routes, "/", inline=True)
    assert {"codeeditor", "tabulator", "vega", "deckgl"}.issubset(exts)
    exts = _session_exts(routes, "/", served=False)
    assert {"codeeditor", "tabulator", "vega", "deckgl"}.issubset(exts)


def test_route_needed_extensions_fails_closed_and_resolves_home_dashboard(tmp_path):
    db = tmp_path / "dash.db"
    store = AssetStore(str(db))
    user = getpass.getuser()
    store.save_asset(
        AssetModel(
            asset_id="sales-id",
            user_id=user,
            title="Sales Overview",
            items=[
                AssetItem(instance_id="chart", component_id=VIEW_ID),
                AssetItem(instance_id="tbl", component_id=DATA_ID),
            ],
            tile_layout=[
                {"instance_id": "chart", "visible": True},
                {"instance_id": "tbl", "visible": True},
            ],
            kind="dashboard",
            permission=Permission(),
        )
    )

    def _check(app, path: str) -> set[str]:
        doc = Document()
        session = _ServerSession(doc)
        session.url = urlsplit(path)
        doc._session_context = lambda: session
        with set_curdoc(doc):
            return _route_needed_extensions(app, doc)

    identity = Identity(user=user)
    base_app = SimpleNamespace(
        store=store,
        _identity=identity,
        _default_allow=lambda: True,
        _authorize_dashboard=lambda model, access: True,
        _kind_on=lambda kind: True,
        _permissions_error=None,
        _wizard_due=False,
        home_dashboard="Sales Overview",
    )

    # Normal authorized access on /asset/<id> returns both extensions.
    assert _check(base_app, "/asset/sales-id") == {"vega", "tabulator"}

    # Permissions error fails closed even when _authorize_dashboard returns True.
    err_app = SimpleNamespace(**{**vars(base_app), "_permissions_error": "flowdash.yaml unreadable"})
    assert _check(err_app, "/asset/sales-id") == set()

    # Missing _authorize_dashboard hook fails closed.
    no_auth = SimpleNamespace(**{k: v for k, v in vars(base_app).items() if k != "_authorize_dashboard"})
    assert _check(no_auth, "/asset/sales-id") == set()

    # Disabled asset kind fails closed.
    kind_off = SimpleNamespace(**{**vars(base_app), "_kind_on": lambda kind: False})
    assert _check(kind_off, "/asset/sales-id") == set()

    # home_dashboard resolves by title on "/" unless ?view=browse or _wizard_due is set.
    assert _check(base_app, "/") == {"vega", "tabulator"}
    assert _check(base_app, "/?view=browse") == set()
    wizard_app = SimpleNamespace(**{**vars(base_app), "_wizard_due": True})
    assert _check(wizard_app, "/") == set()


def test_lumen_node_panel_is_lazy_until_rendered():
    queries = []

    class CountingDuckDBSource(DuckDBSource):
        def execute(self, sql_query, *args, **kwargs):
            queries.append(sql_query)
            return super().execute(sql_query, *args, **kwargs)

    source = CountingDuckDBSource(uri=":memory:", tables={
        "nums": "SELECT * FROM range(20) AS t(i)",
    })
    editor = FlowDash(components=COMPONENTS, context={SOURCES_KEY: {"src": source}})
    ops = DashboardOps(editor)
    ops.add_node(SOURCE_ID, {"ref": "src"}, name="src")
    ops.add_node(SQL_ID, {"table": "q", "sql": "SELECT i FROM nums"}, name="q")
    ops.connect("src.source", "q.source")
    node = editor.node_component(ops.instance_id("q"))

    body_calls = 0
    orig_body = node._body

    def tracked_body():
        nonlocal body_calls
        body_calls += 1
        return orig_body()

    node._body = tracked_body
    queries.clear()

    view = node.__panel__()
    assert isinstance(view, pn.ui.ParamMethod)
    assert view.lazy is True
    assert body_calls == 0
    assert queries == []

    doc = Document()
    view.get_root(doc)
    assert body_calls == 1
    assert len(view._inner_layout[0].value) == 20


def _make_data_project(tmp_path):
    (tmp_path / "orders.csv").write_text("order_id,amount\n1,10\n2,20\n")
    user = getpass.getuser()
    (tmp_path / PROJECT_FILE).write_text(
        f"""\
general:
  admins: [{user}]
metrics:
  revenue:
    description: Total order amount
    source: orders
    table: orders
    measures:
      total: SUM(amount)
""",
        encoding="utf-8",
    )
    source = DuckDBSource(uri=":memory:", tables={"orders": f"SELECT * FROM read_csv_auto('{tmp_path / 'orders.csv'}')"})
    project = load_project(tmp_path / PROJECT_FILE, context={SOURCES_KEY: {"orders": source}})
    app = SimpleNamespace(
        _is_admin=True,
        _admin_possible=True,
        _authorize_admin=lambda fresh=False: True,
        still_admin=lambda: True,
        _identity=SimpleNamespace(user=user, groups=frozenset()),
        notify=lambda *a, **k: None,
        store=None,
    )
    return project, app


def test_data_section_and_catalog_defer_offscreen_drawers_and_dialogs(tmp_path):
    project, app = _make_data_project(tmp_path)
    page = DataPage(app, project, admin=True, navigate=lambda _url: None)
    catalog = page.catalog

    # Neither the catalog drawer, confirm dialog, nor source access dialog is built on initial render.
    assert catalog._drawer_built is None
    assert catalog._confirm_built is None
    assert catalog._access_editor_built is None
    assert catalog._enrich_built is None
    assert page._access_dialog_built is None
    assert not page.__panel__().select(pn.ui.Drawer)
    assert not page.__panel__().select(PermissionDialog)

    # Opening a table mounts only the drawer; access editor and descriptions editor stay deferred.
    catalog.open_table("orders", "orders")
    assert catalog._drawer_built is not None and catalog._drawer_built.open
    assert catalog._access_editor_built is None
    assert catalog._enrich_built is None

    # Opening access editor and descriptions editor builds each on demand.
    assert catalog.open_access_editor()
    assert catalog._access_editor_built is not None
    assert catalog.open_descriptions_editor()
    assert catalog._enrich_built is not None

    # Opening source access dialog builds and mounts PermissionDialog on demand.
    assert page.edit_source_access("orders")
    assert page._access_dialog_built is not None
    assert page._access_dialog.is_open


def test_metrics_drawer_and_metric_page_defer_offscreen_editors(tmp_path):
    project, app = _make_data_project(tmp_path)
    settings = MetricsSettings(project, editable=True, app=app)
    assert settings._editor_built is None
    assert settings._drawer_built is None
    assert settings._dialog_built is None
    assert not settings.__panel__().select(pn.ui.Drawer)

    settings.open_metric("revenue")
    assert settings._drawer_built is not None and settings._drawer_built.open
    assert settings._editor_built is not None
    assert settings._dialog_built is None

    page = DataPage(app, project, "metrics/revenue", admin=True, navigate=lambda _url: None)
    metric_view: MetricPage = page.metric
    assert metric_view._access_editor_built is None
    assert isinstance(metric_view.controller, MetricDrawer)
    assert metric_view.controller._drawer_built is None
    assert metric_view.open_access_editor()
    assert metric_view._access_editor_built is not None
