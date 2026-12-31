"""
The catalog's view: the sources the app serves and their tables, and which
of them Lumen's assistant may use. The admin view shows the Catalog
when the app has no Data section.

The table lists every table of every source with its row and column
counts, read off the event loop; its switch turns a table off or on for
the assistant at once, writing the project file's ``catalog:`` section (see
``lumen.flowdash.catalog``, which reads and writes what this shows). A
table's drawer shows its columns with their types, value ranges and
descriptions, its other metadata and its first rows. Turning a table off or
on checks again that the caller is an admin; someone who is not sees it
all read-only, and can add data where uploads let them.
"""
from __future__ import annotations

import logging
import numbers
import sqlite3
import typing as t
import weakref

from collections.abc import Sequence
from dataclasses import replace
from functools import partial

import panel as pn
import param

from panel.viewable import Viewer
from panel_flowdash.admin import (
    caption, cell, chip, current_app,
)
from panel_flowdash.project import Problem, Project, ProjectError
from panel_flowdash.ui import (
    BREAKPOINTS, COLUMN_ICON_CSS, DataTable, chip as ui_chip, column_icon_html,
    column_type, style_chip,
)
from panel_flowdash.ui.dialogs import (
    cancel_button, make_dialog, primary_button,
)
from panel_flowdash.ui.text import escape_markdown
from panel_flowdash.value_text import error_text

from ..documents import DocumentError
from ..sources.base import Source
from .access import (
    SectionAccess, can_access_table, describe_access, effective_table_access,
    section_access, session_is_admin,
)
from .access_editor import (
    ACCESS_CSS, build_access_editor, effective_access_html, load_access_editor,
)
from .add_data import AddDataDialog
from .catalog import (
    NOT_ADMIN_ACCESS, ColumnInfo, TableDetail, TableInfo, catalog_pool,
    catalog_tables, known_info, list_tables_quietly, listing_due, plain_text,
    raw_section, remember_info, safe_error, set_assistant, set_table_access,
    table_detail, table_info, unlisted_refs,
)
from .doc_tables_ui import table_provenance
from .documents_tables import document_read
from .markup import esc
from .metadata import (
    NO_MODEL, NO_STORE, NOT_ADMIN_ENRICH, NOT_ADMIN_REFRESH, EnrichmentModel,
    TableEnrichment, _is_admin, configured_model, description_store,
    enrich_table_sync, refresh_source as _refresh_source,
    refresh_table as _refresh_table,
)
from .project import DOCUMENT_SESSION
from .uploads import UPLOADS_KEY, Upload

logger = logging.getLogger(__name__)

# The tables whose row and column counts the list reads by itself; the others when their drawer opens.
LIST_TABLES = 50
# Milliseconds the table waits to draw again after a read finishes, so reads finishing together are drawn once.
REDRAW_DELAY = 250
# The column names a row lists.
NAMES_SHOWN = 6
# The sources the filter chips name each, at most.
SOURCE_CHIPS = 6
# The dashboards and metrics a drawer's Used by names before saying how many more.
USED_SHOWN = 8
# The columns past which a drawer folds the table's first rows.
FOLD_COLUMNS = 8

# A ⋮ button opening a table's menu, as the source cards and metrics have.
_MENU = {
    "icon": "more_vert", "label": "", "variant": "text", "color": "default", "size": "small", "icon_size": "20px",
    "margin": 0,
    # The theme's hover for a text button of the default color is a light grey square, also in dark mode.
    "sx": {
        "minWidth": 0, "& .MuiButton-endIcon": {"display": "none"},
        "&:hover": {"backgroundColor": "action.hover", "color": "var(--mui-palette-default-main)"},
    },
}

# Panel caps a pane at its parent's height, which in the drawer's scroll area is the height it shows, so a
# longer schema would draw over the sections after it instead of pushing them down.
_GROW = {"max-height": "none"}

_OVERLINE_SX = {
    "color": "text.secondary",
    "fontSize": "0.75rem",
    "fontWeight": 500,
    "letterSpacing": "1.2px",
    "lineHeight": 2,
}

_DL_CSS = """
.k dl { display: grid; grid-template-columns: 120px 1fr; gap: 12px 16px; margin: 0; }
.k dt { color: var(--mui-palette-text-secondary); font-size: 0.8125rem; letter-spacing: 0.25px; }
.k dd { margin: 0; min-width: 0; overflow-wrap: anywhere; }
"""

_TABLE_CSS = """
.k .scroll { overflow-x: auto; border: 1px solid var(--mui-palette-divider); border-radius: var(--fd-radius-sm, 4px); }
.k table { border-collapse: collapse; width: 100%; font-size: 0.8125rem; }
.k th { text-align: left; font-weight: 500; color: var(--mui-palette-text-secondary); white-space: nowrap; }
.k th, .k td { padding: 8px 12px; border-bottom: 1px solid var(--mui-palette-divider); vertical-align: top; }
.k tr:last-child td { border-bottom: none; }
.k td.n { text-align: right; font-variant-numeric: tabular-nums; }
"""

_SAMPLE_CSS = _TABLE_CSS + """
.k .sample td { white-space: nowrap; max-width: 220px; overflow: hidden; text-overflow: ellipsis; }
"""

_COLUMNS_CSS = _TABLE_CSS + """
.k .col { font-family: "Roboto Mono", ui-monospace, monospace; font-size: 0.75rem; white-space: nowrap; }
.k .badge { display: inline-block; margin-left: 4px; padding: 0 4px; border-radius: var(--fd-radius-sm, 4px); font-size: 0.6875rem;
  font-weight: 500; background: rgba(var(--mui-palette-primary-mainChannel) / 0.12);
  color: var(--mui-palette-primary-main); vertical-align: middle; }
.k .sub { font-size: 0.75rem; margin-top: 2px; }
.k .badge.inferred { margin-left: 4px; background: rgba(var(--mui-palette-text-primaryChannel) / 0.08);
  color: var(--mui-palette-text-secondary); }
"""


# ---------------------------------------------------------------------------
# The view


def uploaded_text(upload: Upload) -> str:
    """Who uploaded ``upload`` and when, e.g. "Uploaded by ana on 24 Nov 2026"."""
    when = upload.when
    on = f" on {when.astimezone():%d %b %Y}" if when is not None else ""
    return f"Uploaded by {upload.uploaded_by}{on}"


def _key(ref: str, table: str) -> str:
    return f"{ref}--{table}"


def _type_name(source: Source) -> str:
    return type(source).__name__.removesuffix("Source") or type(source).__name__


def _column_names(names: Sequence[str]) -> str:
    if len(names) <= NAMES_SHOWN:
        return ", ".join(names)
    return f"{', '.join(names[:NAMES_SHOWN])} +{len(names) - NAMES_SHOWN} more"


def _sample_html(frame: t.Any) -> str:
    from ..util import as_pandas

    frame = as_pandas(frame)
    if frame is None or not len(frame.columns):
        return '<span class="muted">No rows</span>'
    head = "".join(f"<th>{esc(c)}</th>" for c in frame.columns)
    body = "".join(
        "<tr>" + "".join(
            f'<td class="{"n" if isinstance(v, numbers.Number) and not isinstance(v, bool) else ""}" '
            f'title="{esc(plain_text(v))}">{esc(plain_text(v))}</td>'
            for v in row
        ) + "</tr>"
        for row in frame.itertuples(index=False)
    ) or f'<tr><td colspan="{len(frame.columns)}" class="muted">No rows</td></tr>'
    return f'<div class="scroll sample"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _columns_html(columns: Sequence[ColumnInfo]) -> str:
    if not columns:
        return '<span class="muted">No columns known</span>'
    has_nulls = any(c.nulls for c in columns)
    has_distinct = any(c.distinct for c in columns)
    described = any(c.description for c in columns)
    none = '<span class="muted">-</span>'
    rows = []
    for c in columns:
        kind = column_type(c.type)
        if kind == "unknown":
            kind = column_type(c.sql_type)
        name_html = column_icon_html(kind) + esc(c.name)
        if c.primary_key:
            name_html += '<span class="badge">PK</span>'
        if c.references:
            inferred = (
                ' <span class="badge inferred" title="Found from matching values, not declared by the database">'
                'inferred</span>' if c.references_inferred else ""
            )
            name_html += f'<div class="sub muted">-&gt; {esc(c.references)}{inferred}</div>'
        type_title = f' title="{esc(c.sql_type)}"' if c.sql_type and c.sql_type.lower() != c.type.lower() else ""
        values_html = esc(c.values) if c.values else none
        if c.stats_summary and c.stats_summary != c.values:
            values_html += f'<div class="sub muted">{esc(c.stats_summary)}</div>'
        row = f'<tr><td class="col">{name_html}</td><td{type_title}>{esc(c.type) or "&nbsp;"}</td>'
        if has_nulls:
            row += f'<td class="n">{esc(c.nulls) or none}</td>'
        if has_distinct:
            row += f'<td class="n">{esc(c.distinct) or none}</td>'
        row += f"<td>{values_html}</td>"
        if described:
            row += f"<td>{esc(c.description) or none}</td>"
        row += "</tr>"
        rows.append(row)
    return (
        '<div class="scroll"><table><thead><tr><th>Column</th><th>Type</th>'
        + ("<th>Nulls</th>" if has_nulls else "")
        + ("<th>Distinct</th>" if has_distinct else "")
        + "<th>Values</th>"
        + ("<th>Description</th>" if described else "")
        + f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def used_icons(kind: str, names: Sequence[str]) -> list[dict[str, t.Any]]:
    """
    How many dashboards or metrics (``kind``) use a table, by ``names``, as
    a DataTable ``icons`` cell with the names as its tooltip, dimmed when
    nothing uses it. Each kind has its own column, so it lines up down the
    table.
    """
    icon = {"Dashboards": "dashboard", "Metrics": "functions"}[kind]
    title = f"{kind}: {', '.join(names)}" if names else f"No {kind.lower()}"
    return [{"icon": icon, "label": str(len(names)), "off": not names, "title": title}]


# Below this width of its own the table drops its Source and Columns columns, as Browse's list does.
_NARROW = BREAKPOINTS["sm"]

# The DataTable rows a page shows; search, sort and paging run in the browser.
PAGE_SIZE = 50


class CatalogSettings(Viewer):
    """
    The catalog: the table of the sources' tables and a drawer showing one
    of them. Only an ``editable`` one turns tables off for the assistant;
    anyone the uploads settings let upload may add data, and may delete
    their own upload, an admin anyone's. ``app`` is the session's app, by
    default the one whose admin view builds it.
    """

    editable = param.Boolean(default=True)

    filter = param.String(default="all", doc="""
        The chip filtering the table: ``all``, ``off``, or ``source:<ref>`` for one source.""")

    query = param.String(default="")

    def __init__(
        self, project: Project, editable: bool = True, app: t.Any = None, show_add: bool = True,
        on_select: t.Callable[[tuple[str, str] | None], t.Any] | None = None,
        on_open: t.Callable[[str], t.Any] | None = None, on_change: t.Callable[[], t.Any] | None = None,
        on_listed: t.Callable[[], t.Any] | None = None, **params,
    ):
        from .nodes import _in_served_session

        super().__init__(editable=editable, **params)
        self.project = project
        self._app = app if app is not None else current_app()
        # Told the table the drawer shows, or None when it closes; asked to open a dashboard or metric URL;
        # and told a source was added or deleted.
        self._on_select = on_select
        self._quiet_close = False
        self._on_open = on_open
        self._on_change = on_change
        # Told a source listed its tables in the background, e.g. so the Data page counts them.
        self._on_listed = on_listed
        self._doc = pn.state.curdoc if _in_served_session() else None
        self._redraw_queued = False
        self._listing: set[str] = set()
        self._unlisted: list[str] = []
        self._usage: tuple[dict, dict] | None = None
        self._model_known: bool | None = None
        self._rendering = False
        self._infos: dict[tuple[str, str], TableInfo] = {}
        self._listing_errors: dict[str, str] = {}
        self.selected: tuple[str, str] | None = None
        self._doc_candidate: t.Any = None
        self._deleting: str | None = None
        # Counts the drawer's opens, so only the latest one's read shows its table and runs its follow-up action.
        self._opened = 0
        self._alert = pn.ui.Alert(
            object="", severity="error", visible=False, sizing_mode="stretch_width", margin=0
        )
        self._chips: dict[str, pn.ui.Chip] = {}
        self._chip_row = pn.ui.Row(margin=0, sx={"gap": "8px", "flexWrap": "wrap", "alignItems": "center"})
        self.uploads = (project.context or {}).get(UPLOADS_KEY)
        # Created when someone who may add data opens it, so other sessions have no file input to send bytes to.
        self._upload_dialog: AddDataDialog | None = None
        self.upload_slot = pn.ui.Column(margin=0)
        self._upload = pn.ui.Button(
            label="Add data", icon="add", variant="contained", margin=0,
            visible=show_add and self.may_add(), css_classes=["flowdash-catalog-upload"],
        )
        self._upload.on_click(lambda _event: self.add_data())
        toolbar = pn.ui.Row(
            self._chip_row,
            pn.ui.HSpacer(),
            self._upload,
            margin=0,
            sizing_mode="stretch_width",
            sx={"alignItems": "center", "gap": "8px", "flexWrap": "wrap"},
            styles={
                "padding": "8px 12px",
                "border-bottom": "1px solid var(--mui-palette-divider)",
            },
        )
        # The table's rows by their ids, as (source ref, table); the rows of a source's listing have none.
        self._row_tables: dict[str, tuple[str, str]] = {}
        # The same rows' listing entries, which decide the actions their menus offer.
        self._row_entries: dict[str, dict[str, t.Any]] = {}
        self._table = DataTable(
            columns=self._columns_spec(),
            row_key="id",
            label_key="name",
            searchable=True,
            search_placeholder="Search tables and columns",
            clickable=True,
            page_size=PAGE_SIZE,
            row_class="flowdash-admin-row",
            toolbar=toolbar,
            footer=caption(
                "Off keeps the assistant from listing, describing or querying a table. Dashboards, the "
                "component list and SQL people write still read it.",
                margin=(12, 12),
            ),
            empty="No tables match.",
            css_classes=["flowdash-admin-catalog"],
        )
        self._table.on_click(self._on_row_click)
        self._table.on_edit(self._on_row_edit)
        self._table.on_action(self._on_row_action)
        # Search runs in the browser; ``query`` follows it, and setting ``query`` searches the table.
        self._table.param.watch(lambda event: setattr(self, "query", event.new or ""), "search")
        self._drawer_built: pn.ui.Drawer | None = None
        self._drawer_slot = pn.ui.Column(margin=0)
        self._confirm_built: t.Any = None
        self._confirm_slot = pn.ui.Column(margin=0)
        self._access_editor_built: t.Any = None
        self._enrich_built: pn.ui.Paper | None = None
        self._enrich_origin = "manual"
        self._enrich_running = False
        self._enrich_col_inputs: dict[str, pn.ui.TextInput] = {}
        self._detail: TableDetail | None = None
        self._layout = pn.ui.Column(
            self._alert,
            self._table,
            self._drawer_slot,
            self._confirm_slot,
            self.upload_slot,
            margin=0,
            sizing_mode="stretch_width",
            css_classes=["flowdash-admin-catalog-section"],
        )
        # Drawn from what the sources listed and read before; the rest is read in the background.
        self._watch_editor_context()
        self._list_sources()
        section = self.section()
        self._read_infos(self.rows(section))
        self.refresh(section=section)

    # ------------------------------------------------------------------
    # Data

    def _context(self) -> dict[str, t.Any]:
        """Session context combining shared project context with session-local sources."""
        from .nodes import SOURCES_KEY

        base = self.project.context or {}
        editor = getattr(self._app, "editor", None)
        editor_ctx = getattr(editor, "context", None)
        if not editor_ctx:
            return dict(base)
        merged = {**base, **editor_ctx}
        if SOURCES_KEY in base or SOURCES_KEY in editor_ctx:
            merged[SOURCES_KEY] = {**(base.get(SOURCES_KEY) or {}), **(editor_ctx.get(SOURCES_KEY) or {})}
        return merged

    def _watch_editor_context(self) -> None:
        editor = getattr(self._app, "editor", None)
        if not isinstance(editor, param.Parameterized) or "context" not in editor.param:
            return
        ref = weakref.ref(self)

        def on_context(_event):
            view = ref()
            if view is None:
                return
            view._on_context_changed()

        watcher = editor.param.watch(on_context, "context")
        if self._doc is not None:
            self._doc.on_session_destroyed(lambda _ctx: editor.param.unwatch(watcher))

    def _on_context_changed(self) -> None:
        if self.selected is not None and self._row(*self.selected) is None:
            self.close_table()
        self._list_sources()
        self._read_infos()
        self.refresh()

    def may_add(self) -> bool:
        """Whether this session may add data: an admin always, others where the uploads settings let them."""
        if self.uploads is None:
            return False
        return self.editable or self.uploads.offered(self._app, admin=session_is_admin(app=self._app))

    def upload_dialog(self) -> AddDataDialog | None:
        """The Add data dialog, created and mounted on first use, or None if this session may not add data."""
        if not self.may_add():
            return None
        if self._upload_dialog is None:
            self._upload_dialog = AddDataDialog(self.uploads, self._app, on_added=self._on_uploaded)
            self.upload_slot.append(self._upload_dialog)
        return self._upload_dialog

    def add_data(self, mode: str = "upload"):
        """Open the Add data dialog."""
        if (dialog := self.upload_dialog()) is not None:
            dialog.open(mode)

    def usage(self) -> tuple[dict[tuple[str, str], list[t.Any]], dict[tuple[str, str], list[str]]]:
        """
        The dashboards this session may open that read each table, and the
        metrics computed from it, by source ref and table.
        """
        if self._usage is None:
            from .access import can_access_metric
            from .data import metric_tables, table_usage, visible_dashboards
            from .metrics import DBT_KEY
            from .metrics_edit import raw_section as metrics_section

            context = self._context()
            metrics: dict[tuple[str, str], list[str]] = {}
            try:
                section = metrics_section(self.project)
            except ProjectError:
                section = {}
            for name, spec in section.items():
                if name == DBT_KEY:
                    continue
                if not can_access_metric(spec, context, app=self._app):
                    continue
                for key in metric_tables(spec, context):
                    metrics.setdefault(key, []).append(str(name))
            self._usage = (table_usage(visible_dashboards(self._app), context), metrics)
        return self._usage

    def sources(self) -> dict[str, Source]:
        """The sources the app serves, by ref, in the order given."""
        from .nodes import host_sources

        return host_sources(self._context())

    def section(self) -> dict[str, t.Any]:
        """The ``catalog:`` section as the file has it now."""
        try:
            return raw_section(self.project)
        except ProjectError as exc:
            problems = exc.problems if isinstance(exc, ProjectError) else [Problem(error_text(exc))]
            self._show_problems(problems)
            return {}

    def rows(self, section: dict[str, t.Any] | None = None) -> list[dict[str, t.Any]]:
        """
        What the table shows for each table of each source, in the order the
        sources are served, from the ``catalog:`` ``section`` when the caller
        read it already.
        """
        from .access import can_access_source

        context = self._context()
        section = self.section() if section is None else section
        tables, self._listing_errors = catalog_tables(context, section, known=True)
        self._unlisted = [ref for ref in unlisted_refs(context) if can_access_source(ref, context, app=self._app)]
        self._listing_errors = {
            ref: error for ref, error in self._listing_errors.items() if can_access_source(ref, context, app=self._app)
        }
        rows = []
        for entry in tables:
            if not can_access_table(entry.source, entry.table, context, app=self._app):
                continue
            key = (entry.ref, entry.table)
            info = self._infos.get(key)
            if info is None and (known := known_info(entry.source, entry.table)) is not None:
                info = self._infos[key] = known
            rows.append({
                "ref": entry.ref, "source": entry.source, "table": entry.table, "assistant": entry.assistant,
                "info": info or TableInfo(), "upload": entry.upload,
            })
        return rows

    def _filter_passes(self, row: dict[str, t.Any]) -> bool:
        if self.filter == "off" and row["assistant"]:
            return False
        return not (self.filter.startswith("source:") and row["ref"] != self.filter[7:])

    def _passes(self, row: dict[str, t.Any]) -> bool:
        if not self._filter_passes(row):
            return False
        info = row["info"]
        haystack = " ".join([row["ref"], row["table"], info.description, *(info.columns or [])]).lower()
        return all(word in haystack for word in self.query.lower().split())

    def visible_rows(self) -> list[dict[str, t.Any]]:
        """The rows passing the search and the filter chip, as the browser shows them."""
        return [row for row in self.rows() if self._passes(row)]

    def _show_problems(self, problems: Sequence[Problem]):
        self._alert.param.update(
            object="\n\n".join(escape_markdown(p.message) for p in problems), visible=bool(problems),
        )

    # ------------------------------------------------------------------
    # Reading the tables' metadata

    def _schedule(self, work: t.Callable[[], t.Any], done: t.Callable[[], t.Any]) -> None:
        from .nodes import in_background

        in_background(work, done, pool=catalog_pool())

    def _redraw(self) -> None:
        """Draw the table again shortly, once for all the reads finishing meanwhile."""
        if self._doc is None:
            self.refresh()
            return
        if self._redraw_queued:
            return
        self._redraw_queued = True

        def draw():
            self._redraw_queued = False
            self.refresh()

        try:
            self._doc.add_timeout_callback(draw, REDRAW_DELAY)
        except Exception:
            self._redraw_queued = False
            self.refresh()

    def _list_sources(self) -> None:
        """
        List the tables of each source that has not listed them within
        ``catalog.LISTING_TTL``, in the background, then draw the table and
        read the rows and columns of the tables it did not show before.
        """
        for ref, source in self.sources().items():
            if ref in self._listing or not listing_due(source):
                continue
            self._listing.add(ref)

            def done(ref=ref):
                self._listing.discard(ref)
                self._read_infos()
                self._redraw()
                if self._on_listed is not None:
                    self._on_listed()

            self._schedule(partial(list_tables_quietly, source), done)

    def _read_infos(self, rows: Sequence[dict[str, t.Any]] | None = None):
        """
        Read the rows and columns of the first ``LIST_TABLES`` tables not
        known yet, each on its own, showing "Reading…" meanwhile, so a slow
        table holds up only its own row.
        """
        rows = self.rows() if rows is None else rows
        pending = [
            (row["ref"], row["source"], row["table"]) for row in rows if (row["ref"], row["table"]) not in self._infos
        ][:LIST_TABLES]
        for ref, _, table in pending:
            self._infos[(ref, table)] = TableInfo(loading=True)
        for ref, source, table in pending:
            def work(ref=ref, source=source, table=table):
                self._infos[(ref, table)] = table_info(source, table)

            self._schedule(work, self._redraw)

    def _may_refresh(self) -> bool:
        """Whether this session may refresh metadata, which drops caches every session shares (admins only)."""
        if self.editable and _is_admin(self._app):
            return True
        self._show_problems([Problem(NOT_ADMIN_REFRESH)])
        return False

    def refresh_source(self, ref: str, *, on_done: t.Callable[[], t.Any] | None = None) -> None:
        """
        Invalidate cached schema, metadata and stats for ``ref`` and read its
        tables fresh in the background, profiling only the first few.
        """
        from .access import can_access_source

        source = self.sources().get(ref)
        if source is None or not self._may_refresh():
            return
        # An explicit deny holds for admins too
        if not can_access_source(source, self._context(), app=self._app):
            return
        for row in self.rows():
            if row["ref"] == ref:
                self._infos[(ref, row["table"])] = TableInfo(loading=True)
        self.refresh()
        result: list[tuple[dict[str, TableInfo], str | None]] = []

        def work():
            result.append(_refresh_source(source))

        def done():
            if not result:
                return
            infos, error = result[0]
            for key in [k for k in self._infos if k[0] == ref and k[1] not in infos]:
                del self._infos[key]
            for table, info in infos.items():
                self._infos[(ref, table)] = info
            self._usage = None
            if error:
                self._listing_errors[ref] = error
                self._show_problems([Problem(f"Could not refresh {ref}: {error}")])
            else:
                self._listing_errors.pop(ref, None)
                if self._app is not None and hasattr(self._app, "notify"):
                    n = len(infos)
                    self._app.notify("success", f"Refreshed metadata for {ref} ({n} table{'' if n == 1 else 's'}).")
            self.refresh()
            if self.selected is not None and self.selected[0] == ref:
                self.open_table(*self.selected)
            if on_done is not None:
                on_done()

        self._schedule(work, done)

    def refresh_table(self, ref: str, table: str) -> None:
        """Invalidate cached schema, metadata and stats for one table and read them fresh."""
        source = self.sources().get(ref)
        if source is None or not self._may_refresh():
            return
        # Only a table the catalog lists, as it lists it: the browser can send any name
        if self._row(ref, table) is None or not can_access_table(source, table, self._context(), app=self._app):
            return
        self._infos[(ref, table)] = TableInfo(loading=True)
        is_open = self.selected == (ref, table) and self._drawer_built is not None
        if is_open:
            # Supersedes the opening, whose detail and statistics predate the refresh.
            self._opened += 1
            self._loading.visible = True
        self.refresh()
        visible = self._visible_tables(source)
        result: list[TableDetail] = []

        def work():
            result.append(_refresh_table(source, table, visible=visible))

        def done():
            if not result:
                if self.selected == (ref, table) and self._drawer_built is not None:
                    self._loading.visible = False
                return
            detail = result[0]
            self._infos[(ref, table)] = info = TableInfo(
                rows=detail.rows,
                columns=[c.name for c in detail.columns],
                description=detail.description,
                error=detail.error if not detail.columns else None,
            )
            remember_info(source, table, info)
            self.refresh()
            if self.selected == (ref, table):
                self._detail = detail
                self._render_detail()
            if detail.error and not detail.columns:
                self._show_problems([Problem(f"Could not refresh {table}: {detail.error}")])
            elif self._app is not None and hasattr(self._app, "notify"):
                self._app.notify("success", f"Refreshed metadata for {table}.")

        self._schedule(work, done)

    def refresh_selected(self) -> None:
        """Refresh schema, metadata and stats for the table currently shown in the drawer."""
        if self.selected is not None:
            self.refresh_table(*self.selected)

    # ------------------------------------------------------------------
    # The table

    def _set_filter(self, key: str, *_args):
        self.filter = key

    def _chip(self, key: str) -> pn.ui.Chip:
        if key not in self._chips:
            css = "".join(c if c.isalnum() else "-" for c in key).lower()
            widget = ui_chip(key, "filter", css_classes=[f"filter-{css}"])
            widget.on_click(partial(self._set_filter, key))
            self._chips[key] = widget
        return self._chips[key]

    def _columns_spec(self) -> list[dict[str, t.Any]]:
        assistant = (
            {"key": "assistant", "label": "Assistant", "kind": "switch", "width": "88px"} if self.editable
            else {"key": "assistant", "label": "Assistant", "kind": "chip", "width": "88px"}
        )
        return [
            assistant,
            {"key": "name", "label": "Table", "width": "2fr"},
            {"key": "source", "label": "Source", "width": "1fr", "hide_below": _NARROW},
            {"key": "rows", "label": "Rows", "kind": "number", "width": "0.7fr"},
            {"key": "columns", "label": "Columns", "width": "2.2fr", "hide_below": _NARROW},
            {"key": "dashboards", "label": "Used by", "kind": "icons", "width": "40px", "sortable": False,
             "searchable": False},
            {"key": "metrics", "label": "", "kind": "icons", "width": "40px", "sortable": False,
             "searchable": False},
            {"key": "menu", "label": "", "kind": "actions", "width": "44px"},
        ]

    @param.depends("query", watch=True)
    def _search_table(self):
        self._table.search = self.query

    @param.depends("filter", watch=True)
    def refresh(self, *, section: dict[str, t.Any] | None = None):
        """Draw the chips and the table from the sources and the project file."""
        if section is None:
            self._alert.visible = False
            self._list_sources()
            section = self.section()
        rows = self.rows(section)
        refs = list(dict.fromkeys([*(row["ref"] for row in rows), *self._unlisted]))
        counts = {"all": len(rows), "off": sum(not row["assistant"] for row in rows)}
        for ref in refs:
            counts[f"source:{ref}"] = sum(row["ref"] == ref for row in rows)
        # Past a handful of sources the chips would crowd the search; the Data section's nav filters by source too.
        by_source = 1 < len(refs) <= SOURCE_CHIPS or self.filter.startswith("source:")
        labels = {
            "all": "All", **({f"source:{ref}": ref for ref in refs} if by_source else {}),
            "off": "Assistant off",
        }
        if self.filter not in labels:
            self.filter = "all"
            return
        chips = []
        for key, label in labels.items():
            active = key == self.filter
            if key == "off" and not counts[key] and not active:
                continue
            widget = self._chip(key)
            style_chip(widget, "filter", selected=active, label=f"{label} {counts.get(key, 0)}")
            chips.append(widget)
        # The chips filter here and the search in the browser, so the table holds every row of the chip.
        # Each change resends them all; a DataTable that could update one row would spare large sources that.
        shown = [row for row in rows if self._filter_passes(row)]
        self._row_tables = {_key(row["ref"], row["table"]): (row["ref"], row["table"]) for row in shown}
        self._row_entries = {_key(row["ref"], row["table"]): row for row in shown}
        # Parsed once here, not per row; the menus show what the session's admin status allows.
        access = section_access(section) if self.editable else None
        admin = session_is_admin(app=self._app)
        table_rows = [self._cells(row, access, admin=admin) for row in shown]
        table_rows += [
            {"id": f"{ref}--error", "name": {"text": "Could not list its tables", "secondary": message,
                                             "mono_secondary": True, "tone": "error"},
             "source": {"text": ref}}
            for ref, message in self._listing_errors.items()
            if self.filter in ("all", f"source:{ref}")
        ]
        table_rows += [
            {"id": f"{ref}--listing", "name": {"text": "Listing its tables…", "muted": True}, "source": {"text": ref}}
            for ref in self._unlisted
            if self.filter in ("all", f"source:{ref}")
        ]
        with pn.io.hold():
            self._chip_row[:] = chips
            self._table.object = table_rows

    def _cells(
        self, row: dict[str, t.Any], access: SectionAccess | None = None, *, admin: bool | None = None,
    ) -> dict[str, t.Any]:
        """
        The DataTable row of a table; with the ``catalog:`` section's
        ``access`` rules, the table's own access rule. A rule it only
        inherits shows on its source's card.
        """
        from .data import data_roots, display_path
        from .nodes import served_file

        ref, table, info, source = row["ref"], row["table"], row["info"], row["source"]
        is_doc = document_read(source) is not None
        upload = row["upload"]
        name: dict[str, t.Any] = {"text": table, "muted": not row["assistant"]}
        if info.description:
            name["secondary"] = info.description
        elif upload is not None:
            name["secondary"] = uploaded_text(upload)
        elif is_doc:
            name["secondary"] = "Published from a document"
        elif path := served_file(source, table):
            shown = display_path(path, data_roots(self.project))
            name.update(secondary=shown, mono_secondary=True)
            if self.editable and shown != path:
                name["title"] = path
        if access is not None and not is_doc:
            effective = effective_table_access(ref, source, table, self._context(), section=access)
            if effective.has_own and (rule := describe_access(effective)):
                name["badges"] = [{"lock": f"Access: {rule}", "title": rule}]
        reading = {"text": "Reading…", "muted": True}
        if info.error:
            rows: t.Any = {"text": "Unknown", "muted": True, "title": info.error}
            columns: t.Any = {"text": info.error, "tone": "error"}
        elif info.loading:
            rows, columns = reading, reading
        else:
            rows = info.rows
            if info.columns is None:
                columns = None
            else:
                n = len(info.columns)
                columns = {"text": f"{n} column{'' if n == 1 else 's'}", "secondary": _column_names(info.columns),
                           "mono_secondary": True, "sort": n}
        if self.editable:
            assistant: t.Any = (
                {"value": False, "label": f"Assistant does not read {table}", "disabled": True}
                if is_doc else {"value": row["assistant"], "label": f"Assistant reads {table}"}
            )
        else:
            assistant = {"label": "On", "tone": "success"} if row["assistant"] else {"label": "Off", "tone": "warning"}
        dashboards, metrics = self.usage()
        source_kind = "Document table" if is_doc else f"{'Upload, ' if upload is not None else ''}{_type_name(source)}"
        return {
            "id": _key(ref, table),
            "assistant": assistant,
            "name": name,
            "source": {"text": ref, "secondary": source_kind, "mono_secondary": True},
            "rows": rows,
            "columns": columns,
            "dashboards": used_icons("Dashboards", [d.title for d in dashboards.get((ref, table), [])]),
            "metrics": used_icons("Metrics", metrics.get((ref, table), [])),
            "menu": self.table_actions(row, admin=admin),
            "_search": " ".join([info.description, *(info.columns or [])]),
        }

    def _on_row_click(self, row_id: str) -> None:
        if (key := self._row_tables.get(row_id)) is not None:
            self.open_table(*key)

    def _on_row_edit(self, row_id: str, column: str, value: t.Any) -> None:
        key = self._row_tables.get(row_id)
        entry = self._row_entries.get(row_id)
        if (
            column != "assistant" or key is None
            or (entry is not None and document_read(entry["source"]) is not None)
            or not self.set_assistant(*key, bool(value))
        ):
            self._table.reset_edits()

    def _on_row_action(self, row_id: str, action: str) -> None:
        # The browser can send any action, so only those the row's menu offers now run.
        key, row = self._row_tables.get(row_id), self._row_entries.get(row_id)
        if key is not None and row is not None and action in {i["action"] for i in self.table_actions(row)}:
            self.run(action, *key)

    def _file_html(self, path: str | None, css: str) -> str:
        """
        The file a table reads, relative to the project's or the uploads'
        folder, else by its name, so the server's folders are not shown; an
        admin gets the whole path as a tooltip.
        """
        from .data import data_roots, display_path

        if not path:
            return '<span class="mono">&nbsp;</span>'
        shown = display_path(path, data_roots(self.project))
        title = f' title="{esc(path)}"' if self.editable and shown != path else ""
        if css == "code":
            return f"<code{title}>{esc(shown)}</code>"
        return f'<span class="mono"{title}>{esc(shown)}</span>'

    def table_actions(
        self, row: dict[str, t.Any], *, drawer: bool = False, admin: bool | None = None,
    ) -> list[dict[str, str]]:
        """
        The ⋮ menu of a table's row, or with ``drawer`` of its drawer: what
        this session may do with the table that is not a button beside it.
        The menu follows the session's ``admin`` status as last checked
        (``session_is_admin``); each action checks again before it runs.
        """
        if document_read(row["source"]) is not None:
            return []
        if admin is None:
            admin = session_is_admin(app=self._app)
        items = []
        if self.editable:
            items.append({"label": "Refresh metadata", "icon": "refresh", "action": "refresh"})
            if not drawer or self._detail is not None:
                enrich = {"label": "Enrich with LLM", "icon": "auto_awesome", "action": "enrich"}
                if drawer and not self._has_model():
                    enrich["tooltip"] = NO_MODEL
                items.append(enrich)
            if not drawer:
                items.append({"label": "Edit descriptions", "icon": "edit", "action": "describe"})
                items.append({"label": "Edit access rules", "icon": "lock_open", "action": "access"})
        if self.uploads is not None and self.uploads.may_delete(row["upload"], self._app, admin=admin):
            items.append({"label": "Delete upload", "icon": "delete", "action": "delete"})
        return items

    def run(self, action: str | None, ref: str, table: str) -> None:
        """Carry out the ⋮ menu's ``action`` on ``table`` of the source ``ref``."""
        shown = self.selected == (ref, table) and self._drawer_built is not None and self._drawer_built.open
        if action == "refresh":
            info = self._infos.get((ref, table))
            if info is None or not info.loading:
                self.refresh_table(ref, table)
        elif action in ("enrich", "describe"):
            then = self.start_enrich if action == "enrich" else self.open_descriptions_editor
            if shown and self._detail is not None:
                then()
            else:
                self.open_table(ref, table, then=then)
        elif action == "access":
            if not shown:
                self.open_table(ref, table)
            self.open_access_editor()
        elif action == "delete":
            self.ask_delete(ref)

    def set_assistant(self, ref: str, table: str, on: bool) -> bool:
        """Turn ``table`` of ``ref`` on or off for the assistant, for everyone, writing the project file at once."""
        if not self.editable:
            self.refresh()
            return False
        problems = set_assistant(self.project, ref, table, on, app=self._app)
        self.refresh()
        if problems:
            self._show_problems(problems)
            return False
        if self.selected == (ref, table):
            self._render_head()
        return True

    # ------------------------------------------------------------------
    # The drawer

    @property
    def _drawer(self) -> pn.ui.Drawer:
        return self._ensure_drawer()

    @property
    def _confirm_dialog(self) -> t.Any:
        return self._ensure_confirm()

    @property
    def _access_editor(self) -> t.Any:
        return self._ensure_access_editor()

    @property
    def _enrich_panel(self) -> pn.ui.Paper:
        return self._ensure_enrich_panel()

    def _ensure_drawer(self) -> pn.ui.Drawer:
        if self._drawer_built is None:
            self._build_drawer()
            self._drawer_slot[:] = [self._drawer_built]
        return self._drawer_built

    def _ensure_confirm(self) -> t.Any:
        if self._confirm_built is None:
            self._build_confirm()
            self._confirm_slot[:] = [self._confirm_built]
        return self._confirm_built

    def _ensure_access_editor(self) -> t.Any:
        if not self.editable:
            return None
        self._ensure_drawer()
        if self._access_editor_built is None:
            self._access_editor_built = build_access_editor(
                title="Table access rules", framed=True, app=self._app, project=self.project,
                on_save=self._save_table_access, on_cancel=self.close_access_editor,
            )
            self._access_panel[:] = [self._access_editor_built]
        return self._access_editor_built

    def _ensure_enrich_panel(self) -> pn.ui.Paper:
        self._ensure_drawer()
        if self._enrich_built is None:
            self._build_enrich_panel()
            self._enrich_slot[:] = [self._enrich_built]
        return self._enrich_built

    def _build_drawer(self):
        self._drawer_title = pn.ui.Typography("", variant="h6", margin=0, sx={"fontWeight": 400})
        self._drawer_subtitle = caption("")
        close = pn.ui.IconButton(icon="close", description="Close", size="small", margin=0)
        close.on_click(lambda _event: self.close_table())
        self._details = cell("", stylesheets=[_DL_CSS], styles=_GROW)
        self._columns = cell("", stylesheets=[_COLUMNS_CSS, COLUMN_ICON_CSS], styles=_GROW)
        self._sample = cell("", stylesheets=[_SAMPLE_CSS], styles=_GROW)
        self._drawer_switch = pn.ui.Switch(value=True, margin=0, css_classes=["flowdash-catalog-drawer-assistant"])
        self._drawer_switch.param.watch(self._on_drawer_switch, "value")
        self._switch_text = pn.ui.Typography("", variant="body2", margin=0)
        self._switch_row = pn.ui.Row(
            pn.ui.Typography("Assistant", variant="body2", margin=0, sx={"color": "text.secondary"}, width=120),
            self._drawer_switch, self._switch_text,
            margin=0, sizing_mode="stretch_width", visible=self.editable,
            sx={"alignItems": "center", "gap": "16px"},
        )
        self._used_links = pn.ui.Row(margin=0, sizing_mode="stretch_width", sx={"flexWrap": "wrap", "gap": "0 4px"})
        self._used_row = pn.ui.Row(
            pn.ui.Typography("Used by", variant="body2", margin=(4, 0, 0, 0), sx={"color": "text.secondary"},
                            width=120, styles={"flex": "0 0 120px"}),
            self._used_links,
            margin=0, sizing_mode="stretch_width", sx={"gap": "16px", "alignItems": "flex-start"},
            css_classes=["flowdash-catalog-used-by"],
        )
        self._drawer_menu = pn.ui.MenuButton(
            items=[], visible=False, description="More actions for this table",
            css_classes=["flowdash-catalog-drawer-menu"], **_MENU,
        )
        self._drawer_menu.on_click(
            lambda item: self.run(item.get("action"), *self.selected) if self.selected is not None else None
        )
        self._edit_desc_btn = pn.ui.Button(
            label="Edit descriptions", icon="edit", variant="text", size="small", margin=0,
            visible=self.editable, css_classes=["flowdash-catalog-edit-descriptions"],
        )
        self._edit_desc_btn.on_click(lambda _event: self.open_descriptions_editor())
        self._access_btn = pn.ui.Button(
            label="Access", icon="lock_open", variant="outlined", size="small", margin=0,
            visible=self.editable, css_classes=["flowdash-catalog-access"],
        )
        self._access_btn.on_click(lambda _event: self.open_access_editor())
        self._provenance_btn = pn.ui.Button(
            label="View source document", icon="find_in_page", variant="outlined", size="small", margin=0,
            visible=False, css_classes=["flowdash-catalog-provenance"],
        )
        self._provenance_btn.on_click(lambda _event: self.open_provenance())
        self._drawer_actions = pn.ui.Row(
            self._edit_desc_btn,
            self._access_btn,
            self._provenance_btn,
            margin=0, sizing_mode="stretch_width",
            sx={"gap": "8px", "flexWrap": "wrap", "alignItems": "center"},
            css_classes=["flowdash-catalog-drawer-actions"],
        )
        self._enrich_slot = pn.ui.Column(margin=0, sizing_mode="stretch_width", styles=_GROW)
        self._access_summary = cell("", stylesheets=[ACCESS_CSS], css_classes=["flowdash-catalog-access-text"])
        self._access_row = pn.ui.Row(
            pn.ui.Typography("Access", variant="body2", margin=(2, 0, 0, 0), sx={"color": "text.secondary"},
                            width=120, styles={"flex": "0 0 120px"}),
            self._access_summary,
            margin=0, sizing_mode="stretch_width", visible=self.editable,
            sx={"gap": "16px", "alignItems": "flex-start"},
            css_classes=["flowdash-catalog-access-summary"],
        )
        self._access_panel = pn.ui.Column(
            margin=0, sizing_mode="stretch_width", visible=False, styles=_GROW,
            css_classes=["flowdash-catalog-access-editor"],
        )
        self._first_rows = pn.ui.Card(
            self._sample, title="First rows", collapsible=True, collapsed=False, margin=0, title_variant="body1",
            sizing_mode="stretch_width", styles=_GROW, css_classes=["flowdash-catalog-first-rows"],
        )
        self._detail_body = pn.ui.Column(
            pn.ui.Typography("Columns", variant="overline", sx=_OVERLINE_SX, margin=(12, 0, 0, 0)),
            self._columns,
            self._first_rows,
            margin=0,
            sizing_mode="stretch_width",
            sx={"gap": "8px"}, styles=_GROW,
            css_classes=["flowdash-catalog-detail"],
        )
        self._loading = pn.ui.LoadingSpinner(value=True, size=28, margin=(24, 0), visible=False)
        done = pn.ui.Button(label="Done", variant="contained", margin=0)
        done.on_click(lambda _event: self.close_table())
        head = pn.ui.Row(
            pn.ui.Column(self._drawer_title, self._drawer_subtitle, margin=0, sizing_mode="stretch_width"),
            self._drawer_menu,
            close,
            margin=0,
            sizing_mode="stretch_width",
            sx={"alignItems": "flex-start", "gap": "8px"},
            styles={
                "padding": "16px 24px 12px 24px",
                "box-sizing": "border-box", "flex": "0 0 auto",
            },
        )
        fields = pn.ui.Column(
            self._drawer_actions,
            self._enrich_slot,
            self._access_panel,
            self._switch_row,
            self._access_row,
            self._details,
            self._used_row,
            self._loading,
            self._detail_body,
            margin=0,
            sizing_mode="stretch_width",
            sx={"gap": "12px"},
            styles={
                "padding": "4px 24px 24px 24px", "overflow-y": "auto", "flex": "1 1 auto",
                "min-height": "0", "box-sizing": "border-box",
            },
        )
        foot = pn.ui.Row(
            pn.ui.HSpacer(),
            done,
            margin=0,
            sizing_mode="stretch_width",
            sx={"gap": "8px"},
            styles={
                "border-top": "1px solid var(--mui-palette-divider)", "padding": "16px 24px",
                "box-sizing": "border-box", "flex": "0 0 auto",
            },
        )
        body = pn.ui.Column(
            head, fields, foot,
            margin=0,
            sizing_mode="stretch_width",
            styles={"height": "100vh", "box-sizing": "border-box"},
            css_classes=["flowdash-admin-catalog-drawer"],
        )
        self._drawer_built = pn.ui.Drawer(
            body, anchor="right", variant="temporary", size=680, open=False, sx={"maxWidth": "100vw"},
        )
        self._drawer_built.param.watch(self._on_drawer_open, "open")

    def _build_enrich_panel(self):
        self._enrich_origin = "manual"
        self._enrich_running = False
        self._enrich_col_inputs: dict[str, pn.ui.TextInput] = {}
        self._enrich_title = pn.ui.Typography("Review descriptions", variant="subtitle2", margin=0)
        self._enrich_caption = caption(
            "Review and edit before saving. Saved descriptions are shared with dashboards and the assistant.",
            margin=(2, 0, 8, 0),
        )
        self._enrich_alert = pn.ui.Alert(
            object="", severity="error", visible=False, sizing_mode="stretch_width", margin=(0, 0, 8, 0),
        )
        self._enrich_spinner = pn.ui.Row(
            pn.ui.LoadingSpinner(value=True, size=20, margin=0),
            pn.ui.Typography("Generating descriptions with the app's model…", variant="body2", margin=0),
            visible=False, margin=(4, 0), sx={"alignItems": "center", "gap": "8px"},
        )
        self._enrich_table_input = pn.ui.TextAreaInput(
            label="Table description", value="", rows=2, sizing_mode="stretch_width", margin=0,
            css_classes=["flowdash-enrich-table-desc"],
        )
        self._enrich_cols_box = pn.ui.Column(
            margin=0, sizing_mode="stretch_width",
            sx={"gap": "8px"}, styles={"max-height": "280px", "overflow-y": "auto", "padding-top": "4px"},
        )
        self._enrich_cancel = pn.ui.Button(
            label="Cancel", variant="outlined", color="default", size="small", margin=0,
            css_classes=["flowdash-enrich-cancel"],
        )
        self._enrich_cancel.on_click(lambda _event: self.cancel_enrich())
        self._enrich_regenerate = pn.ui.Button(
            label="Regenerate", icon="auto_awesome", variant="outlined", size="small", margin=0,
            css_classes=["flowdash-enrich-regenerate"],
        )
        self._enrich_regenerate.on_click(lambda _event: self.start_enrich())
        self._enrich_save = pn.ui.Button(
            label="Save descriptions", icon="save", variant="contained", color="primary", size="small", margin=0,
            css_classes=["flowdash-enrich-save"],
        )
        self._enrich_save.on_click(lambda _event: self.save_descriptions())
        self._enrich_form = pn.ui.Column(
            self._enrich_table_input,
            pn.ui.Typography("Column descriptions", variant="overline", sx=_OVERLINE_SX, margin=(8, 0, 0, 0)),
            self._enrich_cols_box,
            pn.ui.Row(
                pn.ui.HSpacer(), self._enrich_cancel, self._enrich_regenerate, self._enrich_save,
                margin=(12, 0, 0, 0), sizing_mode="stretch_width", sx={"gap": "8px"},
            ),
            margin=0, sizing_mode="stretch_width", sx={"gap": "4px"},
        )
        self._enrich_built = pn.ui.Paper(
            pn.ui.Column(
                self._enrich_title,
                self._enrich_caption,
                self._enrich_alert,
                self._enrich_spinner,
                self._enrich_form,
                margin=0, sizing_mode="stretch_width",
            ),
            variant="outlined", visible=False, margin=0, sizing_mode="stretch_width", styles=_GROW,
            sx={"p": 2, "borderRadius": 2},
            css_classes=["flowdash-catalog-enrich-review"],
        )

    def open_descriptions_editor(
        self, draft: TableEnrichment | None = None, *, origin: str = "manual",
    ) -> bool:
        """Open the inline review and edit panel for the selected table's descriptions (admins only)."""
        if not self.editable or self.selected is None:
            return False
        self._ensure_enrich_panel()
        if not _is_admin(self._app):
            self._enrich_alert.param.update(object=NOT_ADMIN_ENRICH, visible=True)
            self._enrich_panel.visible = True
            self._enrich_form.visible = False
            return False
        ref, table = self.selected
        row = self._row(ref, table)
        detail = self._detail
        # Without the loaded columns, saving would replace their descriptions with none.
        if row is None or detail is None:
            return False
        current_desc = detail.description or row["info"].description
        current_cols = {c.name: c.description for c in detail.columns}
        col_names = [c.name for c in detail.columns]
        if draft is not None:
            table_desc = draft.description or current_desc
            col_values = {name: draft.columns.get(name, current_cols.get(name, "")) for name in col_names}
            self._enrich_title.object = "Review suggested descriptions"
        else:
            table_desc = current_desc
            col_values = {name: current_cols.get(name, "") for name in col_names}
            self._enrich_title.object = "Edit descriptions"
        self._enrich_origin = origin
        self._enrich_running = False
        self._enrich_table_input.value = table_desc
        inputs: dict[str, pn.ui.TextInput] = {}
        widgets = []
        for name in col_names:
            css = "".join(c if c.isalnum() else "-" for c in name).lower()
            field_input = pn.ui.TextInput(
                label=name, value=col_values.get(name, ""), placeholder=f"Description for {name}",
                size="small", sizing_mode="stretch_width", margin=0,
                css_classes=["flowdash-enrich-col-desc", f"flowdash-enrich-col-{css}"],
            )
            inputs[name] = field_input
            widgets.append(field_input)
        self._enrich_col_inputs = inputs
        self._enrich_cols_box[:] = widgets or [caption("No columns loaded yet.", margin=(4, 0))]
        has_model = self._has_model()
        with pn.io.hold():
            self._enrich_alert.visible = False
            self._enrich_spinner.visible = False
            self._enrich_regenerate.visible = has_model
            self._enrich_regenerate.disabled = False
            self._enrich_save.disabled = False
            self._enrich_form.visible = True
            self._enrich_panel.visible = True
        return True

    def _has_model(self) -> bool:
        """Whether the session's assistant has a model enrichment can run on, checked once per drawer."""
        if self._model_known is None:
            self._model_known = configured_model(self._app) is not None
        return self._model_known

    def start_enrich(self, *, model: EnrichmentModel | None = None) -> bool:
        """Generate table and column descriptions with the assistant's model for review before saving."""
        if not self.editable or self.selected is None:
            return False
        self._ensure_enrich_panel()
        if not _is_admin(self._app):
            self._enrich_alert.param.update(object=NOT_ADMIN_ENRICH, visible=True)
            self._enrich_panel.visible = True
            self._enrich_form.visible = False
            return False
        if model is None and not self._has_model():
            self._enrich_alert.param.update(object=NO_MODEL, visible=True)
            self._enrich_panel.visible = True
            self._enrich_form.visible = False
            return False
        ref, table = self.selected
        row = self._row(ref, table)
        if row is None or self._detail is None or self._enrich_running:
            return False
        source = row["source"]
        context = self._context()
        # The rows are cached, and an explicit deny holds for admins too
        if not can_access_table(source, table, context, app=self._app):
            return False
        detail = self._detail
        self._enrich_running = True
        with pn.io.hold():
            self._enrich_title.object = "Enrich with LLM"
            self._enrich_alert.visible = False
            self._enrich_form.visible = False
            self._enrich_spinner.visible = True
            self._enrich_panel.visible = True
            self._enrich_regenerate.disabled = True
            self._enrich_save.disabled = True
        result: list[TableEnrichment] = []
        errors: list[str] = []

        def work():
            try:
                draft = enrich_table_sync(
                    source, table, ref=ref, app=self._app, model=model, detail=detail, context=context,
                )
            except Exception as exc:
                errors.append(safe_error(exc))
            else:
                result.append(draft)

        def done():
            self._enrich_running = False
            if self.selected != (ref, table):
                return
            self._enrich_spinner.visible = False
            if errors:
                self._enrich_alert.param.update(object=escape_markdown(errors[0]), visible=True)
                self._enrich_form.visible = False
                self._enrich_panel.visible = True
                return
            if result:
                self.open_descriptions_editor(result[0], origin="llm")

        self._schedule(work, done)
        return True

    def save_descriptions(self) -> bool:
        """Persist the reviewed table and column descriptions and update the source and assistant."""
        # Only from an open editor, whose inputs hold every loaded column's description.
        if not self.editable or self.selected is None or self._detail is None or self._enrich_built is None or not self._enrich_form.visible:
            return False
        ref, table = self.selected
        row = self._row(ref, table)
        if row is None:
            return False
        source = row["source"]
        description = (self._enrich_table_input.value or "").strip()
        columns = {name: (widget.value or "").strip() for name, widget in self._enrich_col_inputs.items()}
        store = description_store(self.project)
        if store is None:
            problems = [Problem(NO_STORE)]
        else:
            problems = store.save(
                ref, table, description, columns, source=source, app=self._app, origin=self._enrich_origin,
            )
        if problems:
            self._enrich_alert.param.update(
                object="\n\n".join(escape_markdown(p.message) for p in problems), visible=True,
            )
            return False
        if self._detail is not None:
            self._detail.description = description
            for col in self._detail.columns:
                if col.name in columns:
                    col.description = columns[col.name]
        info = self._infos.get((ref, table))
        if info is not None:
            info.description = description
        self.cancel_enrich()
        self._render_detail()
        self.refresh()
        if self._app is not None and hasattr(self._app, "notify"):
            self._app.notify("success", f"Saved descriptions for {table}.")
        return True

    def cancel_enrich(self) -> None:
        """Close the inline descriptions editor without saving."""
        self._enrich_running = False
        if self._enrich_built is None:
            return
        with pn.io.hold():
            self._enrich_alert.visible = False
            self._enrich_spinner.visible = False
            self._enrich_built.visible = False

    def open_access_editor(self) -> bool:
        """Open the inline access rules editor for the selected table (admins only)."""
        if not self.editable or self.selected is None:
            return False
        ref, table = self.selected
        row = self._row(ref, table)
        if row is None:
            return False
        editor = self._ensure_access_editor()
        effective = effective_table_access(ref, row["source"], table, self._context(), section=self.section())
        load_access_editor(
            editor, effective, title=f"Access rules for {table}", app=self._app, project=self.project,
        )
        self._access_panel.visible = True
        return True

    def close_access_editor(self) -> None:
        """Close the inline access rules editor without saving."""
        if self._drawer_built is None:
            return
        self._access_panel.visible = False
        if self._access_editor_built is not None:
            self._access_editor_built.show_problems([])

    def _save_table_access(self, perm: t.Any) -> list[Problem]:
        if not self.editable or self.selected is None:
            return [Problem(NOT_ADMIN_ACCESS)]
        ref, table = self.selected
        problems = set_table_access(self.project, ref, table, perm, app=self._app)
        if problems:
            return problems
        self.close_access_editor()
        self._render_head()
        self.refresh()
        if self._app is not None and hasattr(self._app, "notify"):
            self._app.notify("success", f"Saved access rules for {table}.")
        return []

    def _build_confirm(self):
        self._confirm_text = cell("")
        cancel = cancel_button()
        cancel.on_click(lambda _event: setattr(self._confirm_built, "open", False))
        confirm = primary_button("Delete upload", destructive=True, css_classes=["flowdash-catalog-confirm-delete"])
        confirm.on_click(lambda _event: self.delete_upload())
        self._confirm_built = make_dialog(
            self._confirm_text, title="Delete upload?", size="small", primary=confirm, cancel=cancel,
        )

    def _on_uploaded(self, upload: t.Any):
        self._usage = None
        if self._on_change is not None:
            self._on_change()
            return
        self.refresh()
        self._read_infos()

    def ask_delete(self, ref: str | None = None):
        """Ask before deleting the upload ``ref``, by default the one whose table the drawer shows."""
        if ref is None and self.selected is not None:
            ref = self.selected[0]
        upload = self.uploads.get(ref) if self.uploads is not None and ref else None
        if upload is None:
            return
        self._deleting = ref
        tables = ", ".join(f"<code>{esc(t)}</code>" for t in upload.tables)
        with pn.io.hold():
            dialog = self._ensure_confirm()
            self._confirm_text.object = (
                f'<div class="k">{esc(upload.filename)} and its tables {tables} are deleted for everyone. '
                "Dashboards that read them stop working.</div>"
            )
            dialog.open = True

    def delete_upload(self) -> bool:
        """Delete the upload asked about, or the one whose table the drawer shows, for everyone."""
        ref = self._deleting or (self.selected[0] if self.selected is not None else None)
        self._deleting = None
        if self.uploads is None or ref is None:
            return False
        problems = self.uploads.delete(ref, app=self._app)
        if self._confirm_built is not None:
            self._confirm_built.open = False
        if problems:
            self._show_problems(problems)
            return False
        if self.selected is not None and self.selected[0] == ref:
            self.close_table()
        for key in [key for key in self._infos if key[0] == ref]:
            del self._infos[key]
        self.refresh()
        if self._app is not None and hasattr(self._app, "notify"):
            self._app.notify("success", f"Deleted the upload {ref}.")
        if self._on_change is not None:
            self._on_change()
        return True

    def _on_drawer_open(self, event):
        if not event.new:
            self.cancel_enrich()
            self.close_access_editor()
            self.selected = None
            self._doc_candidate = None
            if self._on_select is not None and not self._quiet_close:
                self._on_select(None)

    def _on_drawer_switch(self, event):
        if self.selected is None or self._rendering:
            return
        ref, table = self.selected
        self.set_assistant(ref, table, event.new)

    def _row(
        self, ref: str, table: str, rows: Sequence[dict[str, t.Any]] | None = None,
    ) -> dict[str, t.Any] | None:
        return next((r for r in (self.rows() if rows is None else rows) if r["ref"] == ref and r["table"] == table), None)

    def open_table(self, ref: str, table: str, *, then: t.Callable[[], t.Any] | None = None):
        """
        Open the drawer on ``table`` of the source ``ref`` and read its
        columns and first rows, then call ``then``.
        """
        section = self.section()
        rows = self.rows(section)
        row = self._row(ref, table, rows)
        if row is None:
            return
        self.cancel_enrich()
        self.close_access_editor()
        self.selected = (ref, table)
        self._detail = None
        self._doc_candidate = None
        self._model_known = None
        self._opened += 1
        opened = self._opened
        with pn.io.hold():
            drawer = self._ensure_drawer()
            self._render_head(section, rows)
            self._loading.visible = True
            self._detail_body.visible = False
            drawer.open = True
        if self._on_select is not None:
            self._on_select((ref, table))
        source = row["source"]
        session = self._context().get(DOCUMENT_SESSION) if document_read(source) is not None else None
        visible = self._visible_tables(source, rows)
        result: list[TableDetail] = []
        lineage_result: list[t.Any] = []

        def work():
            result.append(table_detail(source, table, visible=visible, ref=ref))
            if session is not None:
                try:
                    lineage_result.append(session.tables.lineage(ref))
                except (DocumentError, PermissionError, sqlite3.Error):
                    lineage_result.append(None)

        def done():
            if self.selected != (ref, table) or self._opened != opened or not result:
                return
            detail = result[0]
            self._detail = detail
            self._doc_candidate = lineage_result[0] if lineage_result else None
            info = self._infos.get((ref, table))
            if info is None or info.loading or info.rows is None:
                self._infos[(ref, table)] = TableInfo(
                    rows=detail.rows, columns=[c.name for c in detail.columns],
                    description=detail.description, error=detail.error if not detail.columns else None,
                )
                self.refresh()
            self._render_head()
            self._render_detail()
            if then is not None:
                then()
            if detail.stats_pending is not None:
                self._await_stats(ref, table, source, detail.stats_pending, visible)

        self._schedule(work, done)

    def _visible_tables(self, source: Source, rows: Sequence[dict[str, t.Any]] | None = None) -> set[str]:
        """The tables of ``source`` this session may see, which the drawer's joins may name."""
        return {row["table"] for row in (self.rows() if rows is None else rows) if row["source"] is source}

    def _await_stats(self, ref: str, table: str, source: Source, pending: t.Any, visible: set[str]) -> None:
        """
        Show the drawer's table again once statistics that took longer than
        the drawer waited arrive, without reading its first rows again: the
        drawer shows those it read when it opened.
        """
        from ..data.stats import get_stats_store

        result: list[TableDetail] = []

        def current() -> bool:
            # Only the opening that started `pending`, not a refresh or a
            # later opening of the same table, only while the table is still
            # listed, from the same source and readable, and only while the
            # statistics are of the table as it is now defined and bound.
            row = self._row(ref, table)
            return (
                self.selected == (ref, table) and self._detail is not None
                and self._detail.stats_pending is pending
                and row is not None and row["source"] is source
                and can_access_table(source, table, self._context(), app=self._app)
                and get_stats_store().is_current(source, table, pending)
            )

        def work():
            try:
                stats = pending.result()
            except Exception:
                return
            # Read off the loop only to skip table_detail's schema query for
            # a stale result; done() decides on the loop.
            if not current():
                return
            # Cacheable queries go through the store's normal validated lookup
            # so modification checks still run; bound queries (and empty
            # failed profiles that were not cached) are passed directly.
            supplied = (
                stats
                if (getattr(pending, "bound", False) or (stats is not None and not stats.columns))
                else None
            )
            result.append(table_detail(source, table, visible=visible, ref=ref, stats=supplied, include_sample=False))

        def done():
            if result and current() and not (self._enrich_built is not None and self._enrich_built.visible):
                self._detail = replace(
                    result[0], sample=self._detail.sample, sample_error=self._detail.sample_error,
                )
                self._render_detail()
                if self._detail.stats_pending is not None and self._detail.stats_pending is not pending:
                    self._await_stats(ref, table, source, self._detail.stats_pending, visible)

        self._schedule(work, done)

    def open_provenance(self) -> bool:
        """Resolve the parent document region or structural locator and jump to it."""
        if self.selected is None or self._on_open is None:
            return False
        ref, table = self.selected
        context = self._context()
        session = context.get(DOCUMENT_SESSION)
        row = self._row(ref, table)
        if session is None or row is None or document_read(row["source"]) is None:
            self.close_table()
            self.refresh()
            self._show_problems([Problem("This document table is no longer available.")])
            return False
        try:
            candidate, revision = session.tables.provenance(ref)
        except (DocumentError, PermissionError, sqlite3.Error):
            self.close_table()
            self.refresh()
            self._show_problems([Problem("This document table is no longer available.")])
            return False
        prov = table_provenance(candidate)
        session.set_source_target(prov, candidate.candidate_id, revision)
        self.close_table(notify=False)
        self._on_open(f"/data/documents/{candidate.document_id}/{candidate.version}")
        return True

    def _render_head(
        self, section: dict[str, t.Any] | None = None, rows: Sequence[dict[str, t.Any]] | None = None,
    ):
        from .nodes import served_file

        if self.selected is None:
            return
        self._ensure_drawer()
        ref, table = self.selected
        section = self.section() if section is None else section
        row = self._row(ref, table, self.rows(section) if rows is None else rows)
        if row is None:
            return
        source, detail = row["source"], self._detail
        is_doc = document_read(source) is not None
        info = row["info"]
        self._drawer_title.object = escape_markdown(table)
        if is_doc:
            self._drawer_subtitle.object = escape_markdown(f"Document table of {ref}")
        else:
            kind = "an uploaded" if row["upload"] is not None else f"a {_type_name(source)}"
            self._drawer_subtitle.object = escape_markdown(f"Table of {ref}, {kind} source")
        actions = self.table_actions(row, drawer=True)
        self._drawer_menu.param.update(items=actions, visible=bool(actions))
        loaded = self._detail is not None
        context = self._context()
        session = context.get(DOCUMENT_SESSION) if is_doc else None
        self._provenance_btn.visible = is_doc and session is not None and self._on_open is not None
        self._edit_desc_btn.param.update(visible=self.editable and not is_doc, disabled=not loaded)
        if self.editable and not is_doc:
            effective = effective_table_access(ref, source, table, context, section=section)
            self._access_summary.object = effective_access_html(effective, compact=True)
            self._access_row.visible = True
            self._access_btn.param.update(
                visible=True, icon="lock" if not effective.is_empty else "lock_open",
            )
            self._switch_row.visible = True
        else:
            self._access_row.visible = False
            self._access_btn.visible = False
            self._access_panel.visible = False
            self._switch_row.visible = False
        self._rendering = True
        try:
            self._drawer_switch.value = row["assistant"]
        finally:
            self._rendering = False
        self._switch_text.object = "Uses it" if row["assistant"] else "Turned off"
        assistant = chip("Uses it", "success") if row["assistant"] else chip("Turned off", "warning")
        rows = detail.rows if detail is not None else info.rows
        description = (detail.description if detail is not None else "") or info.description
        details = [] if (self.editable and not is_doc) else [("Assistant", assistant)]
        details.append(("Rows", f"{rows:,}" if rows is not None else '<span class="muted">Reading…</span>'))
        if detail is not None and detail.stats_note:
            details.append(("Stats", esc(detail.stats_note)))
        upload = row["upload"]
        if upload is not None:
            when = upload.when
            details.append(("Uploaded by", esc(upload.uploaded_by)))
            if when is not None:
                details.append(("Uploaded", f"{when.astimezone():%d %b %Y, %H:%M}"))
            details.append(("File", f"<code>{esc(upload.filename)}</code>" + (
                f" (sheet {esc(upload.sheet)})" if upload.sheet else ""
            )))
        elif is_doc:
            details.append(("Source", f"{esc(ref)}, Document table"))
            if (candidate := self._doc_candidate) is not None:
                if candidate.caption:
                    details.append(("Caption", esc(candidate.caption)))
                prov = table_provenance(candidate)
                if candidate.pages:
                    origin = (
                        f"Page {candidate.pages[0]}" if len(candidate.pages) == 1
                        else f"Pages {candidate.pages[0]}-{candidate.pages[-1]}"
                    )
                    details.append(("Origin", esc(origin)))
                elif prov.locator:
                    details.append(("Origin", esc(f"Section {prov.locator}")))
        else:
            if where := served_file(source, table):
                details.append(("File", self._file_html(where, "code")))
            details.append(("Source", f"{esc(ref)}, {esc(_type_name(source))}"))
        if description:
            details.append(("Description", esc(description)))
        if detail is not None:
            details += [(esc(key.replace("_", " ").capitalize()), esc(plain_text(value))) for key, value in detail.metadata.items()]
            if detail.error:
                details.append(("Problem", f'<span class="error-text">{esc(detail.error)}</span>'))
        self._details.object = '<div class="k"><dl>' + "".join(
            f"<dt>{label}</dt><dd>{value}</dd>" for label, value in details
        ) + "</dl></div>"
        self._render_used(ref, table)

    def _render_used(self, ref: str, table: str):
        """The dashboards and metrics using the table, each a link."""
        dashboards, metrics = self.usage()
        links = [
            *((f"/asset/{d.dashboard_id}", d.title, "space_dashboard") for d in dashboards.get((ref, table), [])),
            *((f"/data/metrics/{name}", name, "functions") for name in metrics.get((ref, table), [])),
        ]
        buttons = []
        for url, label, icon in links[:USED_SHOWN]:
            button = pn.ui.Button(
                label=label, icon=icon, variant="text", size="small", margin=0,
                disabled=self._on_open is None, sx={"textTransform": "none", "minWidth": 0},
            )
            button.on_click(lambda _event, url=url: self._on_open(url) if self._on_open is not None else None)
            buttons.append(button)
        if len(links) > USED_SHOWN:
            buttons.append(caption(f"and {len(links) - USED_SHOWN} more", margin=(4, 4, 0, 4)))
        self._used_links[:] = buttons or [caption("Nothing yet", margin=(4, 0, 0, 0))]

    def _render_detail(self):
        detail = self._detail
        if detail is None:
            return
        self._ensure_drawer()
        with pn.io.hold():
            self._render_head()
            self._columns.object = f'<div class="k">{_columns_html(detail.columns)}</div>'
            if detail.sample_error:
                sample = f'<span class="error-text">{esc(detail.sample_error)}</span>'
            elif detail.sample is None:
                sample = '<span class="muted">Not a SQL source; open it in a dashboard to see its rows.</span>'
            else:
                sample = _sample_html(detail.sample)
            self._sample.object = f'<div class="k">{sample}</div>'
            n = len(detail.sample) if detail.sample is not None else 0
            self._first_rows.param.update(
                title=f"First rows ({n})" if n else "First rows",
                # A wide table's columns already fill the drawer, so its rows wait to be unfolded.
                collapsed=len(detail.columns) > FOLD_COLUMNS,
            )
            self._loading.visible = False
            self._detail_body.visible = True

    def close_table(self, *, notify: bool = True):
        """Close the drawer; without ``notify``, ``on_select`` is not told."""
        self.cancel_enrich()
        self.close_access_editor()
        self._quiet_close = not notify
        try:
            if self._drawer_built is not None and self._drawer_built.open:
                self._drawer_built.open = False
        finally:
            self._quiet_close = False
        self.selected = None
        self._doc_candidate = None

    def __panel__(self):
        return self._layout


def catalog_settings(project: Project, editable: bool) -> CatalogSettings:
    """Build the admin view's Catalog section."""
    return CatalogSettings(project, editable)
