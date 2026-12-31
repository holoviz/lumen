"""
The Data section of a Lumen FlowDash app's sidebar: the tables of the
sources the app serves, the sources people uploaded or an admin connected,
and the app's metrics, for everyone who can open the app.

``lumen serve`` registers it in the rail at ``/data`` (the tables,
``?table=<ref>.<table>`` opening one's drawer and ``?source=<ref>``
filtering by source), ``/data/metrics`` and ``/data/metrics/<name>``. It
shows the catalog (``catalog_admin.CatalogSettings``) and the metrics
(``metrics_admin.MetricsSettings``, ``metric_page.MetricPage``), which then
leave the admin view, whose old routes lead here. Everyone sees it all;
only an admin turns tables off for the assistant, connects and removes
sources, and defines metrics; anyone the uploads settings let upload may
add files and delete their own upload, an admin anyone's.
"""
from __future__ import annotations

import logging
import typing as t
import weakref

from functools import partial
from urllib.parse import parse_qs, quote

import panel as pn
import param

from panel.viewable import Viewer
from panel_flowdash.admin import cell
from panel_flowdash.routing import route_path
from panel_flowdash.sidebar import SECTION_NAV_CLASS, SidebarSection
from panel_flowdash.ui import BREAKPOINTS, page_column
from panel_flowdash.ui.text import escape_markdown, text_typography

from .markup import esc

logger = logging.getLogger(__name__)

SECTION_ID = "data"
ROUTE = "data"

# Below this width the section's nav gives way to buttons above the page, as the admin view's does.
_WIDE = BREAKPOINTS["md"]

# The admin view's sections that moved here, by the Data page each leads to.
MOVED = {"catalog": f"/{ROUTE}", "metrics": f"/{ROUTE}/metrics"}


_NAV_SX = {
    "py": 0,
    "& .MuiListItemButton-root.MuiListItemButton-root": {"ml": 0, "pl": 3, "pr": 2, "py": 1},
    "& .MuiListItemIcon-root": {"minWidth": "34px"},
    "& .MuiListItemText-root": {"display": "flex", "justifyContent": "space-between", "alignItems": "baseline",
                                "gap": "8px", "my": 0},
    "& .MuiListItemText-primary": {"fontSize": "0.875rem", "letterSpacing": "0.15px", "overflow": "hidden",
                                   "textOverflow": "ellipsis", "whiteSpace": "nowrap"},
    "& .MuiListItemText-secondary": {"fontSize": "0.8125rem", "flex": "0 0 auto"},
    # The stripe is an inset shadow in place of pmui's 6 px left border, and the items drop pmui's
    # margins around it, so every label sits 24 px in; the doubled class outranks pmui's own rules.
    "& .MuiListItemButton-root.MuiListItemButton-root.Mui-selected": {
        "borderLeft": "none", "ml": 0, "boxShadow": "inset 3px 0 0 var(--mui-palette-primary-main)",
        "bgcolor": "rgba(var(--mui-palette-primary-mainChannel) / 0.12)",
    },
    # pmui draws keyboard focus as borders, which would shift the item's contents; an inset
    # outline marks it in place. The tripled class outranks pmui's focused, selected rule.
    "& .MuiListItemButton-root.MuiListItemButton-root.MuiListItemButton-root.Mui-focusVisible": {
        "border": "none", "outline": "2px solid var(--mui-palette-secondary-main)", "outlineOffset": "-2px",
    },
    "& .MuiListItemButton-root.Mui-selected .MuiListItemText-primary": {"fontWeight": 500},
}

_SOURCES_SX = {
    **_NAV_SX,
    "& .MuiListItemButton-root.MuiListItemButton-root": {"ml": 0, "pl": 3, "pr": 2, "py": 0.5},
    "& .MuiListItemText-primary": {"fontSize": "0.875rem", "overflow": "hidden", "textOverflow": "ellipsis",
                                   "whiteSpace": "nowrap"},
}

_CAPTION_SX = {"color": "text.secondary", "letterSpacing": "0.25px"}

_TITLE_SX = {"fontWeight": 400, "fontSize": "1.75rem", "lineHeight": 1.3, "letterSpacing": 0}

_CARD_CSS = """
:host { min-width: 0; }
.card { display: flex; gap: 12px; align-items: flex-start; min-width: 0; }
.icon { flex: 0 0 32px; height: 32px; border-radius: var(--fd-radius-md, 8px); display: flex; align-items: center; justify-content: center;
  background: rgba(var(--mui-palette-primary-mainChannel) / 0.1); color: var(--mui-palette-primary-main); }
.icon svg { width: 18px; height: 18px; fill: currentColor; }
.text { min-width: 0; }
.name { font-family: "Roboto Mono", ui-monospace, monospace; font-size: 0.875rem; font-weight: 500; }
.line { font-size: 0.8125rem; color: var(--mui-palette-text-secondary); overflow: hidden; text-overflow: ellipsis;
  white-space: nowrap; margin-top: 2px; }
.line.problem { color: var(--mui-palette-error-main, #d32f2f); }
.line.access { color: var(--mui-palette-warning-dark, #e65100); }
:host-context(.dark) .line.access, :host-context([data-mui-color-scheme="dark"]) .line.access {
  color: var(--mui-palette-warning-light, #ffb74d); }
"""

_EMPTY_CSS = """
.empty { text-align: center; padding: 48px 24px 8px 24px; font-family: inherit; color: var(--mui-palette-text-primary); }
.empty svg { width: 40px; height: 40px; fill: var(--mui-palette-primary-main); }
.empty h3 { font-size: 1.25rem; font-weight: 500; margin: 8px 0; }
.empty p { color: var(--mui-palette-text-secondary); max-width: 440px; margin: 0 auto; line-height: 1.5; }
.empty code { font-family: "Roboto Mono", ui-monospace, monospace; font-size: 0.8125rem; }
"""

DATABASE_SVG = (
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3C7.58 3 4 4.79 4 7v10c0 2.21 3.59 4 8 4s8-1.79 8-4V7c0'
    "-2.21-3.58-4-8-4m6 14c0 .5-2.13 2-6 2s-6-1.5-6-2v-2.23c1.61.78 3.72 1.23 6 1.23s4.39-.45 6-1.23zm0-4.55c-1.3.95-"
    "3.58 1.55-6 1.55s-4.7-.6-6-1.55V9.64c1.47.83 3.61 1.36 6 1.36s4.53-.53 6-1.36zM12 9C8.13 9 6 7.5 6 7s2.13-2 6-2"
    ' 6 1.5 6 2-2.13 2-6 2"/></svg>'
)

UPLOAD_SVG = (
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M14 2H6c-1.1 0-2 .9-2 2v16c0 1.1.89 2 1.99 2H18c1.1 0 2-.9'
    " 2-2V8zm4 18H6V4h7v5h5zM8 15.01l1.41 1.41L11 14.84V19h2v-4.16l1.59 1.59L16 15.01 12.01 11z\"/></svg>"
)


def data_section() -> SidebarSection:
    return SidebarSection(
        id=SECTION_ID, label="Data", icon="storage", order=50, route=ROUTE, view=data_view,
    )


def table_url(ref: str, table: str) -> str:
    """The URL opening the drawer of ``table`` of the source ``ref``."""
    return f"/{ROUTE}?table={quote(f'{ref}.{table}', safe='')}"


def _short(problem: str) -> str:
    """A connected source's problem in a card's one line, e.g. "Credentials can't be read; enter them again"."""
    if "credentials can't be read" in problem:
        return "Credentials can't be read; enter them again"
    return problem.split(". ", 1)[0]


def _query(search: str) -> dict[str, str]:
    return {key: values[-1] for key, values in parse_qs(search.lstrip("?")).items() if values}


def _update_menu(menu: pn.ui.MenuList, items: list[dict[str, t.Any]], active: tuple[int, ...] | None) -> None:
    """Give ``menu`` these items and this active one, leaving alone what did not change."""
    if menu.items != items:
        menu.items = items
    if menu.active != active:
        menu.active = active


def _heading(title: str, description: str, *actions: t.Any) -> pn.ui.Column:
    return pn.ui.Column(
        pn.ui.Row(
            text_typography(title, variant="h4", margin=0, sx=_TITLE_SX, css_classes=["lumen-data-title"]),
            pn.ui.HSpacer(),
            *actions,
            margin=0, sizing_mode="stretch_width", sx={"alignItems": "center", "gap": "8px"},
        ),
        text_typography(description, variant="body2", margin=(4, 0, 0, 0),
                       sx={"color": "text.secondary", "letterSpacing": "0.25px"}),
        margin=(0, 0, 16, 0), sizing_mode="stretch_width",
    )


class DataPage(Viewer):
    """
    The Data section's page at ``/data/<path>?<search>``: the section's
    nav, with Tables, Metrics and the sources as filters, beside the
    tables, the metrics or one metric. ``navigate`` opens a URL in the app.
    """

    def __init__(
        self, app: t.Any, project: t.Any, path: str = "", search: str = "", *, admin: bool = False,
        navigate: t.Callable[[str], t.Any] | None = None, **params,
    ):
        super().__init__(**params)
        self.app = app
        self.project = project
        self.admin = admin
        self._navigate = navigate
        self.documents = None
        self._nav_column: pn.ui.Column | None = None
        self._path, self._search = path, search
        self.catalog = None
        self._context_watcher = None
        self._layout = self._build(path, search)
        self._watch_editor_context()

    def _watch_editor_context(self) -> None:
        editor = getattr(self.app, "editor", None)
        if not isinstance(editor, param.Parameterized) or "context" not in editor.param:
            return
        ref = weakref.ref(self)

        def on_context(_event):
            from .nodes import SOURCES_KEY

            page = ref()
            if page is None or page._session is None:
                return
            base = page.project.context or {}
            editor_ctx = getattr(editor, "context", None) or {}
            page.context = {**base, **editor_ctx}
            if SOURCES_KEY in base or SOURCES_KEY in editor_ctx:
                page.context[SOURCES_KEY] = {**(base.get(SOURCES_KEY) or {}), **(editor_ctx.get(SOURCES_KEY) or {})}
            previous = [s.ref for s in getattr(page, "sources", ())]
            page._read_sources({})
            current = [s.ref for s in page.sources]
            if page.page == "tables" and (bool(previous) != bool(current) or previous != current):
                page.reload(keep_catalog=True)
            else:
                page._nav(page._query.get("source"))

        watcher = editor.param.watch(on_context, "context")
        self._context_watcher = watcher
        if (doc := pn.state.curdoc) is not None:
            doc.on_session_destroyed(lambda _ctx: editor.param.unwatch(watcher))

    def _build(self, path: str, search: str, *, keep_catalog: bool = False) -> pn.ui.Row:
        """
        The page at ``path``; with ``keep_catalog`` the Tables page keeps its
        table view, with the rows and columns it read, as a visit within the
        section does.
        """
        from .nodes import SOURCES_KEY
        from .project import DOCUMENT_SESSION
        from .uploads import UPLOADS_KEY

        project = self.project
        editor = getattr(self.app, "editor", None)
        base_ctx = project.context or {}
        editor_ctx = getattr(editor, "context", None) or {}
        self.context = {**base_ctx, **editor_ctx}
        if SOURCES_KEY in base_ctx or SOURCES_KEY in editor_ctx:
            self.context[SOURCES_KEY] = {**(base_ctx.get(SOURCES_KEY) or {}), **(editor_ctx.get(SOURCES_KEY) or {})}
        self.uploads = self.context.get(UPLOADS_KEY)
        parts = [part for part in path.strip("/").split("/") if part]
        self._query = query = _query(search)
        self.page = "metric" if parts[:1] == ["metrics"] and len(parts) > 1 else (parts[0] if parts else "tables")
        self._session = editor_ctx.get(DOCUMENT_SESSION)
        self._documents_only = "documents" in project
        if self._documents_only and not parts and not (query.get("table") or query.get("source")):
            self.page = "documents"
        if self.documents is not None and (self.page != "documents" or self.documents.session is not self._session):
            self.documents.stop()
            self.documents = None
        self._access_dialog = None
        self._access_dialog_slot = None
        section = self._read_catalog()
        if self.page == "documents" and self._session is not None:
            from .documents_ui import DocumentsView

            if self.documents is None:
                self.documents = DocumentsView(self._session, self.navigate)
            self.documents.show("/".join(parts[1:]))
            content = self._content(self.documents)
        elif self._documents_only and self.page != "tables":
            content = self._content(pn.ui.Typography("This page is unavailable."))
        elif self._documents_only and self._session is None:
            content = self._content(pn.ui.Typography("This page is unavailable."))
        elif self.page == "metrics":
            content = self._metrics_page()
        elif self.page == "metric":
            content = self._metric_page("/".join(parts[1:]))
        elif self.page == "integrations":
            content = self._integrations_page()
        else:
            self.page = "tables"
            content = self._tables_page(query, section, keep_catalog=keep_catalog)
        if self.page != "tables" and not self._documents_only:
            self._list_sources()
        return pn.ui.Row(
            self._nav(query.get("source")),
            pn.ui.Column(
                self._narrow_nav(), content, margin=0, sizing_mode="stretch_width", min_width=0,
                # The page fills the window and its content scrolls on its own, so the nav beside it
                # keeps its full height and stays put.
                styles={"flex": "1 1 auto", "max-height": "100%", "overflow-y": "auto"},
            ),
            sizing_mode="stretch_both", margin=0, min_width=0,
            sx={"alignItems": "stretch"}, styles={"min-height": "100%"},
            css_classes=["lumen-data-page", f"lumen-data-{self.page}"],
        )

    def _read_catalog(self) -> dict[str, t.Any] | None:
        """Read the sources, metrics and integrations to show; returns the ``catalog:`` section, None if unreadable."""
        if self._documents_only:
            self._read_sources({})
            self.statuses = []
            self.integrations = []
            return {}
        from .access import can_access_metric
        from .catalog import raw_section
        from .data import metric_statuses
        from .mcp import visible_mcp_servers

        try:
            section = raw_section(self.project)
        except Exception:
            section = None
        self._read_sources(section or {})
        statuses, _ = metric_statuses(self.project)
        self.statuses = [
            status for status in statuses
            if can_access_metric(status, self.context, app=self.app)
        ]
        self.integrations = visible_mcp_servers(self.project, self.app, admin=self.admin)
        return section

    def _read_sources(self, section: dict[str, t.Any]) -> None:
        """
        The sources and the number of tables from what the sources listed
        before, without a query; ``_unlisted`` names those still to list.
        """
        from .access import can_access_source, can_access_table
        from .catalog import catalog_tables, unlisted_refs
        from .data import data_roots, source_summaries

        raw_tables, _ = catalog_tables(self.context, section, known=True)
        tables = [
            entry for entry in raw_tables
            if can_access_table(entry.source, entry.table, self.context, app=self.app)
        ]
        self.sources = [
            summary for summary in source_summaries(self.context, tables, data_roots(self.project))
            if can_access_source(summary.ref, self.context, app=self.app)
        ]
        self.n_tables = len(tables)
        self._unlisted = set(unlisted_refs(self.context))

    def _list_sources(self) -> None:
        """List the tables of the sources not listed yet in the background, then count them."""
        from .catalog import catalog_pool, list_tables_quietly
        from .nodes import host_sources, in_background

        for ref, source in host_sources(self.context).items():
            if ref in self._unlisted:
                in_background(partial(list_tables_quietly, source), self._listed, pool=catalog_pool())

    def _listed(self) -> None:
        """Count the tables again in the nav and the source cards once a source listed them."""
        from .catalog import raw_section

        try:
            section = raw_section(self.project)
        except Exception:
            section = {}
        self._read_sources(section)
        if not hasattr(self, "_layout"):
            return  # Listed while the page is built, which then draws the nav and cards from these.
        with pn.io.hold():
            self._nav(self._query.get("source"))
            if hasattr(self, "_cards_box"):
                self._cards_box[:] = self._card_items()

    def navigate(self, url: str):
        if self._navigate is not None:
            self._navigate(url)

    def show(self, path: str = "", search: str = "") -> None:
        """
        Show ``/data/<path>?<search>`` in place, as a visit within the section
        does: the nav stays and only what it shows changes, and the tables
        keep the rows and columns they read, e.g. when a source filters them.
        """
        self._path, self._search = path, search
        self.reload(keep_catalog=True)

    def reload(self, *, keep_catalog: bool = False) -> None:
        """Draw the page again from the app's sources and project file, e.g. after a source was added."""
        fresh = self._build(self._path, self._search, keep_catalog=keep_catalog)
        with pn.io.hold():
            self._layout.param.update(objects=fresh.objects, css_classes=fresh.css_classes)

    def _changed(self, url: str) -> None:
        """
        Show ``url`` after the data changed: draw the page again when it is
        the one shown, since navigating to the URL already open does nothing.
        """
        location = pn.state.location
        current = f"{route_path(location)}{location.search or ''}" if location is not None else None
        if current is None or current.rstrip("?") == url or self._navigate is None:
            self.reload()
        else:
            self.navigate(url)

    # ------------------------------------------------------------------
    # The nav

    def _summary(self) -> str:
        if not self.sources and not self.statuses and not self.integrations:
            return "No data yet"
        parts = [(len(self.sources), "source"), (self.n_tables, "table"), (len(self.statuses), "metric")]
        if self.integrations:
            parts.append((len(self.integrations), "integration"))
        return " · ".join(f"{n} {noun}{'' if n == 1 else 's'}" for n, noun in parts)

    def _footer(self) -> str:
        if self.admin:
            return "Who may upload, file types and size are in Admin, Uploads."
        settings = self.uploads.settings() if self.uploads is not None else None
        if settings is None or not settings.enabled:
            return "Admins add sources and define metrics. Adding files is off in this app."
        if self.uploads.offered(self.app, admin=self.admin):
            return "Admins add sources and define metrics. You can add files from Tables."
        return "Admins add sources and define metrics. Adding files is open to some people in this app."

    def _nav(self, source: str | None) -> pn.ui.Column:
        """
        The section's nav, built once and updated in place: a new nav on each
        visit would be mounted anew in the browser, blanking it for a frame.
        """
        if self._nav_column is None:
            self._pages_menu = pn.ui.MenuList(
                items=[], dense=False, margin=0, sizing_mode="stretch_width", sx=_NAV_SX,
                css_classes=["lumen-data-nav"],
            )
            self._pages_menu.on_click(partial(self._go, "pages"))
            self._sources_menu = pn.ui.MenuList(
                items=[], dense=True, margin=0, sizing_mode="stretch_width", sx=_SOURCES_SX,
                css_classes=["lumen-data-nav-sources"],
            )
            self._sources_menu.on_click(partial(self._go, "sources"))
            self._no_sources = pn.ui.Typography("No sources yet", variant="body2", margin=(4, 24))
            self._summary_text = pn.ui.Typography(
                "", variant="caption", margin=(2, 24, 16, 24), sx=_CAPTION_SX, css_classes=["lumen-data-summary"],
            )
            self._footer_text = pn.ui.Typography(
                "", variant="caption", margin=0, sizing_mode="stretch_width",
                sx={**_CAPTION_SX, "borderTop": 1, "borderColor": "divider", "display": "block", "px": 3, "py": 2},
                css_classes=["lumen-data-footer"],
            )
            self._nav_column = pn.ui.Column(
                pn.ui.Typography("Data", variant="h6", margin=(24, 24, 0, 24), sx={"fontWeight": 400}),
                self._summary_text,
                self._pages_menu,
                pn.ui.Typography("Sources", variant="body2", margin=(24, 24, 4, 24),
                                sx={"color": "text.secondary", "fontSize": "0.8125rem", "letterSpacing": "0.4px"}),
                self._no_sources,
                pn.ui.VSpacer(),
                self._footer_text,
                # Its width is CSS's alone: a width Panel knows would count towards the page's least width on phones.
                margin=0, sizing_mode="stretch_height", css_classes=[SECTION_NAV_CLASS],
                styles={"flex": "0 0 240px", "width": "240px", "border-right": "1px solid var(--mui-palette-divider)",
                        "height": "100%"},
                stylesheets=[f"@media (max-width: {_WIDE - 0.05}px) {{ :host {{ display: none !important; }} }}"],
            )
            if self._documents_only:
                self._nav_column[:] = [self._nav_column[0], self._pages_menu]
        documents = {"label": "Documents", "icon": "description", "url": f"/{ROUTE}/documents"}
        if self._documents_only:
            available = self._session is not None
            show_tables = available and (bool(self.sources) or self.page == "tables")
            items = []
            if show_tables:
                items.append({
                    "label": "Tables", "icon": "table_chart", "secondary": str(self.n_tables), "url": f"/{ROUTE}/tables",
                })
            if available:
                items.append(documents)
            if not available:
                active_doc: tuple[int, ...] | None = None
            elif self.page == "documents":
                active_doc = (len(items) - 1,)
            elif self.page == "tables" and show_tables:
                active_doc = (0,)
            else:
                active_doc = None
            _update_menu(self._pages_menu, items, active_doc)
            return self._nav_column
        nav_items = [
            {"label": "Tables", "icon": "table_chart", "secondary": str(self.n_tables), "url": f"/{ROUTE}"},
            {"label": "Metrics", "icon": "functions", "secondary": str(len(self.statuses)),
             "url": f"/{ROUTE}/metrics"},
            {"label": "Integrations", "icon": "extension", "secondary": str(len(self.integrations)),
             "url": f"/{ROUTE}/integrations"},
        ]
        if self._session is not None:
            nav_items.append(documents)
        if self.page == "documents" and self._session is not None:
            active: tuple[int, ...] | None = (len(nav_items) - 1,)
        elif self.page in ("metrics", "metric"):
            active = (1,)
        elif self.page == "integrations":
            active = (2,)
        elif not source:
            active = (0,)
        else:
            active = None
        refs = [s.ref for s in self.sources]
        source_items = [
            {"label": s.ref, "icon": "upload_file" if s.upload is not None else "storage",
             "secondary": s.kind, "url": f"/{ROUTE}?source={quote(s.ref, safe='')}"}
            for s in self.sources
        ]
        with pn.io.hold():
            self._summary_text.object = escape_markdown(self._summary())
            self._footer_text.object = escape_markdown(self._footer())
            _update_menu(self._pages_menu, nav_items, active)
            _update_menu(
                self._sources_menu, source_items,
                (refs.index(source),) if source in refs and self.page == "tables" else None,
            )
            listed = self._sources_menu if self.sources else self._no_sources
            if self._nav_column[4] is not listed:
                self._nav_column[4] = listed
        return self._nav_column

    def _go(self, menu: str, item: dict[str, t.Any]) -> None:
        # Unmark the other list at once: it would stay marked beside the item clicked until the page changed.
        other = self._sources_menu if menu == "pages" else self._pages_menu
        other.active = None
        self.navigate(item["url"])

    def _narrow_nav(self) -> pn.ui.Row:
        """Tables, Metrics and Integrations as buttons above the page on narrow screens."""
        entries = [
            ("Tables", f"/{ROUTE}", self.page == "tables"),
            ("Metrics", f"/{ROUTE}/metrics", self.page in ("metrics", "metric")),
            ("Integrations", f"/{ROUTE}/integrations", self.page == "integrations"),
        ]
        if self._documents_only:
            entries = (
                [("Tables", f"/{ROUTE}/tables", self.page == "tables")]
                if self._session is not None and (bool(self.sources) or self.page == "tables") else []
            )
        if self._session is not None:
            entries.append(("Documents", f"/{ROUTE}/documents", self.page == "documents"))
        buttons = []
        for label, url, current in entries:
            button = pn.ui.Button(label=label, variant="contained" if current else "outlined", size="small", margin=0)
            button.on_click(lambda _event, url=url: self.navigate(url))
            buttons.append(button)
        return pn.ui.Row(
            *buttons, margin=(16, 16, 0, 16), sx={"gap": "8px"}, css_classes=["lumen-data-narrow-nav"],
            stylesheets=[f"@media (min-width: {_WIDE}px) {{ :host {{ display: none !important; }} }}"],
        )

    # ------------------------------------------------------------------
    # Tables

    def _tables_page(
        self, query: dict[str, str], section: dict[str, t.Any] | None = None, *, keep_catalog: bool = False,
    ) -> pn.ui.Column:
        from .catalog_admin import CatalogSettings

        kept = keep_catalog and self.catalog is not None and self.catalog.project is self.project
        if not kept:
            self.catalog = CatalogSettings(
                self.project, editable=self.admin, app=self.app, show_add=False,
                on_select=self._on_table, on_open=self.navigate, on_change=lambda: self._changed(f"/{ROUTE}"),
                on_listed=self._listed,
            )
        self._access_dialog = None
        self._access_dialog_slot = pn.ui.Column(margin=0) if self.admin else None
        add = pn.ui.Button(
            label="Add data", icon="add", variant="contained", margin=0, visible=self.catalog.may_add(),
            css_classes=["lumen-data-add"],
        )
        add.on_click(lambda _event: self.catalog.add_data())
        description = (
            "The tables the app serves, from every source. Dashboards read them, and the assistant reads the ones "
            "that are on." if self.admin else
            "The tables the app serves. Dashboards read them, and the assistant reads the ones an admin turned on."
        )
        heading = _heading("Tables", description, add)
        if query.get("add") == "1" and self.catalog.may_add():
            # The Ask home's Add data links here with ?add=1.
            self.catalog.add_data()
        if not self.sources:
            return self._content(heading, self._empty(), self.catalog.upload_slot)
        table = query.get("table") or ""
        opens = tuple(table.split(".", 1)) if "." in table else None
        shown = self.catalog.filter
        if (source := query.get("source")) and source in {s.ref for s in self.sources}:
            self.catalog.filter = f"source:{source}"
        elif kept:
            self.catalog.filter = "all"
        if kept:
            if self.catalog.selected is not None and self.catalog.selected != opens:
                # The URL already says what to show, so the drawer closes without changing it.
                self.catalog.close_table(notify=False)
            if self.catalog.filter == shown:
                self.catalog.refresh()
        if opens is not None and self.catalog.selected != opens:
            self.catalog.open_table(*opens)
        self._cards_box = self._cards(section)
        return self._content(
            heading, self._cards_box, self.catalog,
            *([self._access_dialog_slot] if self._access_dialog_slot is not None else []),
        )

    def _content(self, *objects: t.Any) -> pn.ui.Column:
        return pn.ui.Column(
            *objects, margin=0, sizing_mode="stretch_width", min_width=0,
            styles={**page_column("wide"), "padding-top": "24px", "padding-bottom": "48px"},
            stylesheets=[f"@media (max-width: {_WIDE - 0.05}px) {{ :host {{ padding-top: 16px !important; padding-bottom: 16px !important; }} }}"],
            css_classes=["lumen-data-column"],
        )

    def _empty(self) -> pn.ui.Paper:
        if self._documents_only:
            text = "No published document tables yet. Review extracted tables in Documents to publish them to Data."
            open_docs = pn.ui.Button(
                label="Open Documents", icon="description", variant="contained", margin=(16, 0, 0, 0), align="center",
            )
            open_docs.on_click(lambda _event: self.navigate(f"/{ROUTE}/documents"))
            return pn.ui.Paper(
                cell(f'<div class="empty">{DATABASE_SVG}<h3>No tables yet</h3><p>{esc(text)}</p></div>',
                     stylesheets=[_EMPTY_CSS]),
                pn.ui.Row(pn.ui.HSpacer(), open_docs, pn.ui.HSpacer(), margin=0, sizing_mode="stretch_width"),
                variant="outlined", margin=0, sizing_mode="stretch_width", sx={"pb": 4},
                css_classes=["lumen-data-empty"],
            )
        if self.catalog.may_add():
            text = ("Upload a file or connect a database. Its tables show up here, and dashboards and the "
                    "assistant can read them.") if self.admin else (
                    "Upload a file. Its tables show up here, and dashboards and the assistant can read them.")
            add = pn.ui.Button(label="Add data", icon="add", variant="contained", margin=(16, 0, 0, 0), align="center",
                              css_classes=["lumen-data-empty-add"])
            add.on_click(lambda _event: self.catalog.add_data())
            actions = [pn.ui.Row(pn.ui.HSpacer(), add, pn.ui.HSpacer(), margin=0, sizing_mode="stretch_width")]
        else:
            text, actions = "An admin can add files or connect a database.", []
        note = (
            '<p style="font-size: 0.8125rem; margin-top: 24px">Files given on the command line, like '
            "<code>lumen serve turbines.csv</code>, show up here too.</p>" if self.admin else ""
        )
        return pn.ui.Paper(
            cell(f'<div class="empty">{DATABASE_SVG}<h3>No data yet</h3><p>{esc(text)}</p></div>',
                 stylesheets=[_EMPTY_CSS]),
            *actions,
            cell(f'<div class="empty" style="padding: 0 24px 32px 24px">{note}</div>', stylesheets=[_EMPTY_CSS]),
            variant="outlined", margin=0, sizing_mode="stretch_width", css_classes=["lumen-data-empty"],
        )

    def _card_items(self, section: dict[str, t.Any] | None = None) -> list[pn.ui.Paper]:
        """The source cards, from the ``catalog:`` ``section`` when the caller read it already."""
        from panel_flowdash.project import ProjectError

        from .access import (
            describe_access, effective_source_access, section_access,
        )
        from .catalog import raw_section
        from .documents_tables import document_read
        from .nodes import _raw_source

        access = None
        if self.admin and not self._documents_only:
            if section is None:
                try:
                    section = raw_section(self.project)
                except ProjectError:
                    section = None
            access = section_access(section)
        cards = []
        for summary in self.sources:
            is_doc = document_read(_raw_source(summary.ref, self.context)) is not None
            files = ", ".join(summary.files)
            line = f"{summary.kind} · {files}" if files else summary.kind
            noun = "table" if summary.tables == 1 else "tables"
            if summary.problem:
                last = f'<div class="line problem" title="{esc(summary.problem)}">{esc(_short(summary.problem))}</div>'
            elif summary.ref in self._unlisted:
                last = f'<div class="line">Listing its tables… · {esc(summary.origin)}</div>'
            else:
                last = f'<div class="line">{summary.tables} {noun} · {esc(summary.origin)}</div>'
            effective = (
                effective_source_access(summary.ref, self.context, section=access)
                if self.admin and not is_doc else None
            )
            rule_text = describe_access(effective) if effective is not None else ""
            access_line = (
                f'<div class="line access" title="{esc(rule_text)}">Access: {esc(rule_text)}</div>' if rule_text else ""
            )
            body = cell(
                f'<div class="card"><div class="icon">{UPLOAD_SVG if summary.upload is not None else DATABASE_SVG}'
                f'</div><div class="text"><div class="name">{esc(summary.ref)}</div>'
                f'<div class="line" title="{esc(line)}">{esc(line)}</div>{last}{access_line}</div></div>',
                stylesheets=[_CARD_CSS],
            )
            open_it = pn.ui.Clickable(object=body, sizing_mode="stretch_width", margin=0)
            open_it.on_click(lambda *_args, ref=summary.ref: self.navigate(f"/{ROUTE}?source={quote(ref, safe='')}"))
            parts: list[t.Any] = [open_it]
            if self.admin and not is_doc:
                restricted = effective is not None and not effective.is_empty
                access_btn = pn.ui.IconButton(
                    icon="lock" if restricted else "lock_open", size="small", margin=0,
                    color="warning" if restricted else "default",
                    description=f"Edit access rules for {summary.ref}",
                    css_classes=["lumen-data-source-access"],
                )
                access_btn.on_click(lambda _event, ref=summary.ref: self.edit_source_access(ref))
                parts.append(access_btn)
            # Refreshing drops caches every session shares, so it is an admin's.
            if self.admin and not is_doc and not summary.problem:
                refresh = pn.ui.IconButton(
                    icon="refresh", size="small", margin=0,
                    description=f"Read schema and fetch metadata for {summary.ref}",
                    css_classes=["lumen-data-source-refresh"],
                )
                refresh.on_click(lambda _event, ref=summary.ref: self.refresh_source(ref))
                parts.append(refresh)
            # A connected source is an admin's to manage; an upload is its uploader's too, not just an admin's.
            may_manage = (
                self.admin if summary.connection is not None
                else summary.upload is not None and self.uploads is not None
                and self.uploads.may_delete(summary.upload, self.app, admin=self.admin)
            )
            if may_manage:
                items = [{"label": "Delete upload" if summary.upload is not None else "Remove source",
                          "icon": "delete", "action": "remove"}]
                if summary.problem:
                    items.insert(0, {"label": "Enter credentials again", "icon": "key", "action": "reconnect"})
                menu = pn.ui.MenuButton(
                    items=items, icon="more_vert", label="", variant="text", color="default", size="small", margin=0,
                    description=f"More actions for {summary.ref}", css_classes=["lumen-data-source-menu"],
                    sx={"minWidth": 0, "& .MuiButton-endIcon": {"display": "none"}},
                )
                menu.on_click(lambda item, summary=summary: self.reconnect(summary) if item.get("action") == "reconnect"
                              else self.remove_source(summary.ref))
                parts.append(menu)
            cards.append(pn.ui.Paper(
                pn.ui.Row(*parts, margin=0, sizing_mode="stretch_width", sx={"alignItems": "flex-start"}),
                variant="outlined", margin=0, sizing_mode="stretch_width",
                styles={"flex": "1 1 280px", "min-width": "0", "max-width": "100%"},
                sx={"p": "16px 12px 16px 16px", "borderRadius": 2},
                css_classes=["lumen-data-source", f"lumen-data-source-{summary.ref}"],
            ))
        return cards

    def _cards(self, section: dict[str, t.Any] | None = None) -> pn.ui.FlexBox:
        return pn.ui.FlexBox(
            *self._card_items(section), gap="12px", flex_wrap="wrap", margin=(0, 0, 16, 0), sizing_mode="stretch_width",
            css_classes=["lumen-data-sources"],
        )

    def edit_source_access(self, ref: str) -> bool:
        """Open the access rules editor dialog for source ``ref`` (admins only)."""
        from panel_flowdash.project import ProjectError

        from .access import effective_source_access
        from .access_editor import build_access_dialog, open_access_dialog
        from .catalog import raw_section, set_source_access

        if not self.admin or self.page != "tables" or self._access_dialog_slot is None:
            return False
        try:
            section: dict[str, t.Any] | None = raw_section(self.project)
        except ProjectError:
            section = None
        effective = effective_source_access(ref, self.context, section=section)

        def on_save(perm):
            problems = set_source_access(self.project, ref, perm, app=self.app)
            if not problems:
                if hasattr(self, "_cards_box"):
                    self._cards_box[:] = self._card_items()
                self.catalog.refresh()
                if self.catalog.selected is not None and self.catalog.selected[0] == ref:
                    self.catalog._render_head()
                if hasattr(self.app, "notify"):
                    self.app.notify("success", f"Saved access rules for {ref}.")
            return problems

        with pn.io.hold():
            if self._access_dialog is None:
                self._access_dialog = build_access_dialog(app=self.app, project=self.project)
                self._access_dialog_slot[:] = [self._access_dialog]
            open_access_dialog(
                self._access_dialog, f"Access rules: {ref}", effective, on_save, app=self.app, project=self.project
            )
        return True

    def refresh_source(self, ref: str) -> None:
        """Explicitly invalidate and re-read schema, metadata and statistics for ``ref`` (admins only)."""
        self.catalog.refresh_source(ref)

    def reconnect(self, summary: t.Any) -> None:
        """Open Connect a source on a source listed without its credentials, to enter them again."""
        if summary.connection is None or (dialog := self.catalog.upload_dialog()) is None:
            return
        connection = summary.connection
        if connection.connector:
            from .connectors import get_connector, masked

            connector = get_connector(connection.connector)
            values = masked(connector, connection.options or {}) if connector is not None else {}
            dialog.open("connect", name=summary.ref, connector=connection.connector, values=values)
            return
        dialog.open("connect", location=connection.shown, name=summary.ref)

    def remove_source(self, ref: str) -> None:
        """Remove the source an admin connected, or ask before deleting an upload, from its card's menu."""
        if self.uploads is None:
            return
        if self.uploads.get(ref) is not None:
            self.catalog.ask_delete(ref)
            return
        problems = self.uploads.disconnect(ref, app=self.app)
        if problems:
            self.catalog._show_problems(problems)
            return
        if hasattr(self.app, "notify"):
            self.app.notify("success", f"Removed the source {ref}.")
        self._changed(f"/{ROUTE}")

    def _on_table(self, selected: tuple[str, str] | None):
        # The URL follows the drawer, so a reload or a shared link opens it again.
        search = f"?table={quote(f'{selected[0]}.{selected[1]}', safe='')}" if selected else ""
        self._search = search
        if not selected and self._documents_only and not self._path and self.page == "tables":
            self._path = "tables"
        location = pn.state.location
        if location is None:
            return
        if (location.search or "") != search:
            location.search = search

    # ------------------------------------------------------------------
    # Metrics

    def _metrics_controller(self, **params) -> t.Any:
        from .metrics_admin import MetricsSettings

        return MetricsSettings(
            self.project, editable=self.admin, app=self.app, show_new=False,
            on_open=lambda name: self.navigate(f"/{ROUTE}/metrics/{quote(name, safe='')}"), **params,
        )

    def _metrics_page(self) -> pn.ui.Column:
        new = pn.ui.Button(label="New metric", icon="add", variant="contained", margin=0, visible=self.admin,
                          css_classes=["lumen-data-new-metric"])
        self.metrics = self._metrics_controller(
            on_change=lambda _name: self.navigate(f"/{ROUTE}/metrics"), new_button=new,
        )
        heading = _heading(
            "Metrics",
            "The agreed definitions of the app's key numbers. Dashboards and the assistant use them by name instead "
            "of writing their own SQL.",
            new,
        )
        return self._content(heading, self.metrics)

    def _metric_page(self, name: str) -> t.Any:
        from .metric_page import MetricPage
        from .metrics_admin import MetricDrawer

        status = next((s for s in self.statuses if s.name == name), None)
        if status is None:
            back = pn.ui.Button(label="All metrics", variant="outlined", margin=0)
            back.on_click(lambda _event: self.navigate(f"/{ROUTE}/metrics"))
            return self._content(_heading(name, "The project defines no metric of this name, or no longer does.", back))

        def changed(saved: str | None):
            self.navigate(f"/{ROUTE}/metrics/{quote(saved, safe='')}" if saved else f"/{ROUTE}/metrics")

        controller = MetricDrawer(self.project, editable=True, app=self.app, on_change=changed) if self.admin else None
        self.metric = MetricPage(
            self.app, self.project, status, admin=self.admin, controller=controller, navigate=self.navigate,
        )
        return self.metric

    # ------------------------------------------------------------------
    # Integrations (MCP servers)

    def _integrations_page(self) -> pn.ui.Column:
        from .mcp import integrations_view

        self.integrations_view = integrations_view(
            self.project,
            app=self.app,
            editable=self.admin,
            on_change=lambda: self.navigate(f"/{ROUTE}/integrations"),
        )
        add = pn.ui.Button(
            label="Add server", icon="add", variant="contained", margin=0, visible=self.admin,
            css_classes=["lumen-data-add-mcp"],
        )
        add.on_click(lambda _event: self.integrations_view.open_server(None))
        description = (
            "External MCP tool servers connected to the assistant. Tools require approval by default unless "
            "allowed per server." if self.admin else
            "External MCP tool servers connected to the assistant. Admins configure servers, approvals and access."
        )
        heading = _heading("Integrations", description, add)
        return self._content(heading, self.integrations_view)

    def __panel__(self):
        return self._layout


#: Each session's Data page, so a visit within the section updates it rather than mounting a new one.
_PAGES: weakref.WeakKeyDictionary[t.Any, DataPage] = weakref.WeakKeyDictionary()


def data_view(ctx: t.Any, path: str) -> DataPage:
    """The page of ``/data/<path>`` for the session of ``ctx``, a ``panel_flowdash.SidebarContext``."""
    location = pn.state.location
    search = (location.search or "") if location is not None else ""
    page = _PAGES.get(ctx.app)
    if page is None or page.admin != ctx.is_admin:
        if page is not None and page.documents is not None:
            page.documents.stop()
        if page is None and (doc := pn.state.curdoc) is not None:
            doc.on_session_destroyed(lambda session_context: _PAGES.pop(ctx.app, None))
        page = _PAGES[ctx.app] = DataPage(
            ctx.app, ctx.app.settings_project(), path, search, admin=ctx.is_admin, navigate=ctx.navigate,
        )
    else:
        page.project = ctx.app.settings_project()
        page.show(path, search)
    return page
