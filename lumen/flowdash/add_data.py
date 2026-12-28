"""
Add data: the dialog that adds a data file people upload, or a source an
admin connects, to a Lumen FlowDash app, and the dashboard bar's button
opening it (see ``lumen.flowdash.uploads`` for what it adds and who may).

The dialog previews what it would add before adding it: the source's
name, its tables and, for the first tables, each column's type and first
values, read off the event loop. Someone the uploads settings let upload
gets the upload alone; an admin can also connect a source, picking a
connector from tiles grouped by ``Connector.group``: a warehouse, database,
lake or object store, semantic layer, or a file, URL or connection string
as ``lumen serve`` takes them. A connector whose driver is missing keeps its
tile, muted, saying what to install. Either may keep the new tables from the assistant.
"""
from __future__ import annotations

import asyncio
import functools
import re
import types
import typing as t

from collections.abc import Callable
from pathlib import Path, PureWindowsPath

import panel as pn

from panel.viewable import Viewer
from panel_flowdash.ui.dialogs import (
    cancel_button, make_dialog, primary_button, submit_on_enter,
)
from panel_flowdash.ui.text import escape_markdown, text_typography

from .access import is_admin
from .connectors import (
    LOCATION, Configured, Connector, Field, connectors, get_connector,
)
from .markup import esc
from .uploads import (
    Connection, Preview, Upload, UploadError, Uploads, _slug, excel_sheets,
    extension_of,
)

ALL_SHEETS = "All sheets, a table each"

# The dialog's tabs, in order, by the ``mode`` ``AddDataDialog.open`` takes.
MODES = {"upload": "Upload a file", "connect": "Connect a source"}
CONNECT = list(MODES).index("connect")

_PREVIEW_CSS = """
.k { font-size: 0.875rem; color: var(--mui-palette-text-primary); }
.k .overline { color: var(--mui-palette-text-secondary); font-size: 0.75rem; font-weight: 500;
  letter-spacing: 1.2px; text-transform: uppercase; margin: 4px 0 8px 0; }
.k .scroll { overflow-x: auto; border: 1px solid var(--mui-palette-divider); border-radius: var(--fd-radius-sm, 4px); }
.k table { border-collapse: collapse; width: 100%; font-size: 0.8125rem; }
.k th { text-align: left; font-weight: 500; color: var(--mui-palette-text-secondary); white-space: nowrap; }
.k th, .k td { padding: 8px 12px; border-bottom: 1px solid var(--mui-palette-divider); vertical-align: top; }
.k tr:last-child td { border-bottom: none; }
.k td.v { max-width: 340px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.k code, .k .col { font-family: "Roboto Mono", ui-monospace, monospace; font-size: 0.8125rem; }
.k .muted { color: var(--mui-palette-text-secondary); }
.k .error-text { color: var(--mui-palette-error-main, #d32f2f); }
"""


# The headings connector tiles are grouped under, in order; any other group follows them.
GROUPS = ("Files and URLs", "Warehouses", "Databases", "Lakes and object storage", "Semantic layers")

# Above this many connectors the tiles get a search field.
TILE_FILTER_THRESHOLD = 12

LOGOS = Path(__file__).parent / "static" / "connectors"

# Material Icons (Apache 2.0) for connectors without a logo: a file, cloud storage or a database.
_GLYPHS = {
    "Files and URLs": "M6 2c-1.1 0-1.99.9-1.99 2L4 20c0 1.1.89 2 1.99 2H18c1.1 0 2-.9 2-2V8l-6-6H6zm7 7V3.5L18.5 9H13z",
    "Lakes and object storage": (
        "M19.35 10.04C18.67 6.59 15.64 4 12 4 9.11 4 6.6 5.64 5.35 8.04 2.34 8.36 0 10.91 0 14c0 3.31 2.69 6 6 "
        "6h13c2.76 0 5-2.24 5-5 0-2.64-2.05-4.78-4.65-4.96z"
    ),
}
_DATABASE_GLYPH = "M2 20h20v-4H2v4zm2-3h2v2H4v-2zM2 4v4h20V4H2zm4 3H4V5h2v2zm-4 7h20v-4H2v4zm2-3h2v2H4v-2z"

# Simple Icons' brand colours of the vendored logos (see static/connectors/README.md).
BRAND_COLOURS = {
    "clickhouse.svg": "#FFCC01", "databricks.svg": "#FF3621", "dbt.svg": "#FF694B",
    "googlebigquery.svg": "#669DF6", "googlecloudstorage.svg": "#AECBFA", "mysql.svg": "#4479A1",
    "postgresql.svg": "#4169E1", "snowflake.svg": "#29B5E8", "trino.svg": "#DD00A1",
}

_TILE_CSS = """
.tile { display: flex; align-items: center; gap: 12px; height: 100%; min-height: 68px; padding: 8px 12px;
  box-sizing: border-box; text-align: left; color: var(--mui-palette-text-primary); }
.logo { display: inline-flex; flex: none; align-items: center; justify-content: center; width: 32px; height: 32px;
  border-radius: var(--fd-radius-md, 8px); background: var(--brand, var(--mui-palette-action-selected));
  color: var(--on-brand, var(--mui-palette-text-secondary)); }
.logo svg { width: 20px; height: 20px; fill: currentColor; }
.text { display: flex; flex-direction: column; min-width: 0; }
.name { font-size: 0.8125rem; font-weight: 500; line-height: 20px; overflow-wrap: anywhere; }
.needs { font-size: 0.75rem; line-height: 16px; color: var(--mui-palette-text-secondary); }
.muted .logo { filter: grayscale(1); opacity: 0.5; }
.muted .name { color: var(--mui-palette-text-secondary); }
.heading { display: flex; align-items: center; gap: 12px; color: var(--mui-palette-text-primary); }
.heading .name { font-size: 1rem; line-height: 24px; }
"""


@functools.cache
def _logo_file(icon: str) -> str:
    """The SVG of the logo ``icon`` names, hidden from screen readers as the name is next to it, or ""."""
    if not icon or Path(icon).name != icon or not icon.endswith(".svg") or not (LOGOS / icon).is_file():
        return ""
    svg = re.sub(r"<title>.*?</title>", "", (LOGOS / icon).read_text(encoding="utf-8"), flags=re.S)
    return re.sub(r"^<svg\b(?:\s+role=\"img\")?", '<svg aria-hidden="true" focusable="false"', svg.strip())


def connector_logo(connector: Connector) -> str:
    """The SVG ``connector``'s tile shows: its logo, or a generic glyph for its group."""
    if svg := _logo_file(connector.icon):
        return svg
    path = _GLYPHS.get(connector.group, _DATABASE_GLYPH)
    return f'<svg aria-hidden="true" focusable="false" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg"><path d="{path}"/></svg>'


def _luminance(hex_colour: str) -> float:
    channels = [int(hex_colour.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def logo_chip(connector: Connector) -> str:
    """``connector``'s logo on a chip of its brand colour, its mark white or black, whichever contrasts more."""
    colour = BRAND_COLOURS.get(connector.icon) if _logo_file(connector.icon) else None
    style = ""
    if colour:
        # Below a relative luminance of 0.179 white contrasts more with the chip than black does.
        on = "#FFFFFF" if _luminance(colour) < 0.179 else "#000000"
        style = f' style="--brand: {colour}; --on-brand: {on}"'
    return f'<span class="logo"{style}>{connector_logo(connector)}</span>'


def needs(connector: Connector) -> str:
    """What ``connector`` lacks here, short enough for its tile, e.g. "Needs lumen[snowflake]", or ""."""
    if connector.available():
        return ""
    if connector.extra:
        return f"Needs lumen[{connector.extra}]"
    return "Needs " + " and ".join(" or ".join(group.split("|")) for group in connector.requires)


def tile_html(connector: Connector) -> str:
    """A connector's tile: its logo, its name and, if its driver is missing, what it needs."""
    missing = connector.missing()
    hint = f'<span class="needs">{esc(needs(connector))}</span>' if missing else ""
    title = f' title="{esc(missing)}"' if missing else ""
    return (
        f'<div class="tile{" muted" if missing else ""}"{title}>{logo_chip(connector)}'
        f'<span class="text"><span class="name">{esc(connector.label)}</span>{hint}</span></div>'
    )


def _groups(items: t.Iterable[Connector]) -> dict[str, list[Connector]]:
    """``items`` by group, the groups in ``GROUPS`` order and any others after them, in the order registered."""
    grouped: dict[str, list[Connector]] = {group: [] for group in GROUPS}
    for connector in items:
        grouped.setdefault(connector.group or "Other", []).append(connector)
    return {group: members for group, members in grouped.items() if members}


def _redacted_log(widget, msg: str, *args, level: str = "debug") -> None:
    type(widget)._log(widget, msg, *("<redacted>" for _ in args), level=level)


def _keep_out_of_log(widget: t.Any) -> t.Any:
    """``widget``, with the values it receives left out of Panel's debug log, as they may be secrets."""
    widget._log = types.MethodType(_redacted_log, widget)
    return widget


def file_size(size: float) -> str:
    """``size`` bytes as people read it, e.g. "14.2 KB"."""
    for unit in ("bytes", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:,.0f} {unit}" if unit == "bytes" else f"{size:,.1f} {unit}"
        size /= 1024
    return str(size)


def _names(names: t.Sequence[str]) -> str:
    quoted = [f"<code>{esc(n)}</code>" for n in names]
    return quoted[0] if len(quoted) == 1 else f"{', '.join(quoted[:-1])} and {quoted[-1]}"


def preview_html(preview: Preview | Configured | None) -> str:
    """What adding would add: the tables and, for the first, each column's type and first values."""
    if preview is None:
        return ""
    if isinstance(preview, Configured):
        names = f"<div>{_names(preview.names)}</div>" if preview.names else ""
        return f'<div class="k"><div class="muted">{esc(preview.summary)}</div>{names}</div>'
    noun = "table" if len(preview.tables) == 1 else "tables"
    parts = [f'<div class="muted">Adds the {noun} {_names(preview.tables)}.</div>']
    first = preview.previews[0] if preview.previews else None
    if first is not None:
        rows = "".join(
            f'<tr><td class="col">{esc(name)}</td><td>{esc(kind)}</td><td class="v" title="{esc(values)}">'
            f"{esc(values) or '<span class=muted>-</span>'}</td></tr>"
            for name, kind, values in first.columns
        )
        parts.append(
            f'<div class="overline">Preview of {esc(first.table)}</div>'
            '<div class="scroll"><table><thead><tr><th>Column</th><th>Type</th><th>First rows</th></tr></thead>'
            f"<tbody>{rows}</tbody></table></div>"
        )
    return f'<div class="k">{"".join(parts)}</div>'


class AddDataDialog(Viewer):
    """
    The Add data dialog: a file, the table name it gets and, for Excel,
    its sheet, or for an admin a source to connect or a semantic layer;
    a preview; whether the assistant may use it. ``on_added`` is called
    with the ``Upload`` or ``Connection`` added, or the ``Configured``
    of a semantic layer.
    """

    def __init__(
        self, uploads: Uploads, app: t.Any,
        on_added: Callable[[Upload | Connection | Configured], t.Any] | None = None,
        **params,
    ):
        super().__init__(**params)
        self.uploads = uploads
        self._app = app
        self._on_added = on_added
        self._content: bytes | None = None
        self._filename = ""
        self._preview: Preview | Configured | None = None
        self._source: t.Any = None
        self._read_inputs: tuple | None = None
        self._registered: tuple = ()
        # Bumped per preview, so the result of one superseded while it was read is dropped.
        self._run = 0
        # Counts the files picked, so a sheet listing finished after a newer pick is dropped.
        self._picked = 0
        # The preview run, file and table name an Enter in the table name was pressed for while
        # that preview was read: the add runs once exactly that preview succeeds.
        self._pending_enter: tuple[int, int, str] | None = None
        # Set while an add runs, so a second Enter or click cannot add the same thing twice.
        self._submitting = False
        self._limits = pn.ui.Typography("", variant="body2", margin=(0, 0, 4, 0), sx={"color": "text.secondary"})
        self._mode = pn.ui.TabMenu(
            items=list(MODES.values()), active=0, sizing_mode="stretch_width", margin=0,
            css_classes=["flowdash-add-data-mode"],
        )
        self._mode.param.watch(lambda _event: self._show_mode(), "active")
        # Upload a file
        self._file = pn.ui.FileInput(
            label="Choose a file", icon="upload_file", variant="outlined", margin=0,
            css_classes=["flowdash-upload-file"],
        )
        self._file.param.watch(self._on_file, "value")
        self._chosen = pn.ui.Typography("", variant="body2", margin=0, sx={"color": "text.secondary"})
        self._name = pn.ui.TextInput(
            label="Table name", placeholder="e.g. sales", sizing_mode="stretch_width", margin=0,
            css_classes=["flowdash-upload-name"],
        )
        self._name.param.watch(lambda _event: self._refresh_preview(), "value")
        self._name.param.watch(self._on_name_typed, "value_input")
        self._sheet = pn.ui.Select(
            label="Sheet", options={ALL_SHEETS: ""}, value="", visible=False,
            sizing_mode="stretch_width", margin=0, css_classes=["flowdash-upload-sheet"],
        )
        self._sheet.param.watch(lambda _event: self._refresh_preview(), "value")
        self._upload_pane = pn.ui.Column(
            pn.ui.Row(self._file, self._chosen, margin=0, sx={"alignItems": "center", "gap": "12px"}),
            pn.ui.Row(self._name, self._sheet, margin=0, sizing_mode="stretch_width", sx={"gap": "12px"}),
            margin=0, sizing_mode="stretch_width", sx={"gap": "16px"},
        )
        # Connect a source: a tile per connector, then the form of the one picked.
        self._connector_name: str | None = None
        self._tiles: dict[str, t.Any] = {}
        self._tile_groups: dict[str, t.Any] = {}
        self._tiles_grid = pn.ui.Column(margin=0, sizing_mode="stretch_width", sx={"gap": "16px"},
                                        css_classes=["flowdash-connect-tiles"])
        self._filter = pn.ui.TextInput(
            placeholder="Search sources", sizing_mode="stretch_width", margin=0, visible=False,
            css_classes=["flowdash-connect-filter"],
        )
        self._filter.param.watch(lambda _event: self._filter_tiles(), "value_input")
        self._tiles_pane = pn.ui.Column(self._filter, self._tiles_grid, margin=0, sizing_mode="stretch_width",
                                        sx={"gap": "12px"})
        self._back = pn.ui.Button(
            label="All sources", icon="arrow_back", variant="text", size="small", margin=0,
            css_classes=["flowdash-connect-back"], sx={"textTransform": "none"},
        )
        self._back.on_click(lambda _event: self.pick(None))
        self._heading = pn.ui.HTML("", margin=0, stylesheets=[_TILE_CSS], css_classes=["flowdash-connect-heading"],
                                   styles={"flex": "1 1 auto", "min-width": "0"})
        # A connection string may hold a password.
        self._location = _keep_out_of_log(pn.ui.TextInput(
            label=LOCATION.fields[0].label, placeholder=LOCATION.fields[0].placeholder,
            sizing_mode="stretch_width", margin=0, css_classes=["flowdash-connect-location"],
        ))
        self._ref = pn.ui.TextInput(
            label="Source name", placeholder="e.g. windfarm", sizing_mode="stretch_width", margin=0,
            css_classes=["flowdash-connect-name"],
        )
        self._read = pn.ui.Button(
            label="Read", icon="sync", variant="outlined", margin=0, css_classes=["flowdash-connect-read"],
        )
        self._read.on_click(lambda _event: self._refresh_preview())
        # Each connector's field widgets by field name, made the first time it is picked.
        self._fields: dict[str, dict[str, t.Any]] = {LOCATION.name: {"location": self._location}}
        self._form = pn.ui.Column(margin=0, sizing_mode="stretch_width", sx={"gap": "12px"},
                                  css_classes=["flowdash-connect-form"])
        self._hint = text_typography(
            LOCATION.hint, variant="caption", margin=0, sx={"color": "text.secondary"}, styles={"flex": "1 1 auto"},
        )
        self._form_pane = pn.ui.Column(
            pn.ui.Row(self._back, self._heading, margin=0, sizing_mode="stretch_width",
                      sx={"gap": "12px", "alignItems": "center", "flexWrap": "wrap"}),
            self._ref,
            self._form,
            pn.ui.Row(
                self._hint,
                self._read, margin=0, sizing_mode="stretch_width", sx={"gap": "12px", "alignItems": "center"},
            ),
            margin=0, sizing_mode="stretch_width", sx={"gap": "12px"}, visible=False,
        )
        self._connect_pane = pn.ui.Column(
            self._tiles_pane, self._form_pane, margin=0, sizing_mode="stretch_width", visible=False,
            css_classes=["flowdash-connect"],
        )
        self._previewing = pn.ui.LinearProgress(variant="indeterminate", visible=False, margin=0, sizing_mode="stretch_width")
        self._preview_pane = pn.ui.HTML("", margin=0, sizing_mode="stretch_width", stylesheets=[_PREVIEW_CSS],
                                        css_classes=["flowdash-add-data-preview"])
        self._alert = pn.ui.Alert(object="", severity="error", visible=False, sizing_mode="stretch_width", margin=0)
        self._assistant = pn.ui.Switch(value=True, margin=0, css_classes=["flowdash-add-data-assistant"])
        self._assistant_row = assistant = pn.ui.Row(
            pn.ui.Column(
                pn.ui.Typography("The assistant can use it", variant="body1", margin=0),
                pn.ui.Typography("Off keeps the assistant from listing, describing or querying it.", variant="caption",
                                margin=0, sx={"color": "text.secondary"}),
                margin=0, sizing_mode="stretch_width",
            ),
            self._assistant,
            margin=0, sizing_mode="stretch_width", sx={"alignItems": "center", "gap": "12px"},
        )
        self._note = pn.ui.Typography("", variant="caption", margin=0, sx={"color": "text.secondary"},
                                     css_classes=["flowdash-add-data-note"])
        self._cancel = cancel_button()
        self._cancel.on_click(lambda _event: self.close())
        self._submit = primary_button("Add table", disabled=True, css_classes=["flowdash-upload-submit"])
        self._submit.on_click(self._on_submit)
        self._dialog = make_dialog(
            # One Material UI column, so the panes shown and hidden reflow with CSS.
            pn.ui.Column(
                self._mode, self._limits, self._upload_pane, self._connect_pane, self._previewing,
                self._preview_pane, self._alert, assistant, self._note,
                margin=0, sizing_mode="stretch_width", sx={"gap": "12px"}, css_classes=["flowdash-upload-dialog"],
            ),
            # Enter is wired below: in the table name it waits for the preview a changed name starts.
            title="Add data", size="medium", primary=self._submit, cancel=self._cancel, submit=False,
            # Its content stretches, which would otherwise stretch the dashboard bar item holding it.
            sizing_mode=None, margin=0,
        )
        self._name.param.watch(self._on_name_enter, "enter_pressed")
        submit_on_enter(self._submit, self._ref, self._location)
        # Closed from the browser too, with its close button or Escape.
        self._dialog.param.watch(lambda event: None if event.new else self._forget(), "open")
        self._show_connector()

    # ------------------------------------------------------------------
    # State

    @property
    def connecting(self) -> bool:
        return self._mode.active == CONNECT

    @property
    def connector(self) -> Connector:
        return get_connector(self._connector_name or "") or LOCATION

    @property
    def picking(self) -> bool:
        """Whether the tiles to pick a connector from show, rather than a connector's form."""
        return self._connector_name is None

    def pick(self, name: str | None):
        """Show the form of the connector ``name``, or with None the tiles to pick one from."""
        self._connector_name = name if get_connector(name or "") is not None else None
        self._show_connector()

    def _tile(self, connector: Connector) -> t.Any:
        slug = re.sub(r"\W+", "-", connector.name).strip("-")
        missing = bool(connector.missing())
        # Stretched in width only and filling its grid cell's height with CSS: stretching in
        # height would make every layout up to the dialog's content stretch, and collapse it.
        tile = pn.ui.Clickable(
            pn.ui.HTML(tile_html(connector), margin=0, sizing_mode="stretch_width", stylesheets=[_TILE_CSS]),
            margin=0, sizing_mode="stretch_width", styles={"height": "100%"},
            css_classes=["flowdash-connector-tile", f"flowdash-connector-tile-{slug}"],
            sx={
                "height": "100%",
                # A connector whose driver is missing reads as not installed: dashed, its logo grey.
                "border": "1px dashed" if missing else "1px solid", "borderColor": "divider",
                "borderRadius": "var(--fd-radius-md, 8px)",
                "&:hover": {"backgroundColor": "action.hover"},
                "&.Mui-focusVisible": {"outline": "2px solid", "outlineColor": "primary.main", "outlineOffset": "2px"},
            },
        )
        tile.on_click(lambda _event, name=connector.name: self.pick(name))
        return tile

    def _sync_tiles(self):
        """Make a tile per connector, again when connectors were registered since."""
        registered = connectors()
        if tuple(registered.values()) == self._registered:
            return
        self._registered = tuple(registered.values())
        self._tiles = {name: self._tile(connector) for name, connector in registered.items()}
        self._tile_groups = {}
        for group, members in _groups(registered.values()).items():
            self._tile_groups[group] = pn.ui.Column(
                text_typography(group, variant="overline", margin=0, sx={"color": "text.secondary", "lineHeight": 2}),
                pn.ui.Row(
                    *(self._tiles[c.name] for c in members), margin=0, sizing_mode="stretch_width",
                    sx={
                        # As many 176px columns as fit, one on a phone.
                        "display": "grid", "gridTemplateColumns": "repeat(auto-fill, minmax(min(100%, 176px), 1fr))",
                        "gridAutoRows": "minmax(68px, auto)", "gap": "8px",
                    },
                ),
                margin=0, sizing_mode="stretch_width", css_classes=["flowdash-connect-group"],
            )
        self._tiles_grid[:] = list(self._tile_groups.values())
        self._filter.visible = len(self._tiles) > TILE_FILTER_THRESHOLD
        self._filter_tiles()

    def _filter_tiles(self):
        """Show only the tiles whose name or group has the text searched for, and the groups with any."""
        text = (self._filter.value_input or "").strip().lower() if self._filter.visible else ""
        registered = connectors()
        with pn.io.hold():
            for group, members in _groups(c for c in registered.values() if c.name in self._tiles).items():
                shown = 0
                for connector in members:
                    visible = not text or text in connector.label.lower() or text in group.lower()
                    self._tiles[connector.name].visible = visible
                    shown += visible
                if group in self._tile_groups:
                    self._tile_groups[group].visible = bool(shown)

    def _widget(self, field: Field) -> t.Any:
        css = [f"flowdash-connect-{field.name.replace('_', '-')}"]
        label = field.label if field.required or field.options else f"{field.label} (optional)"
        if field.sources:
            sources = self.uploads.sql_sources()
            return pn.ui.Select(label=label, options=sources, value=sources[0] if sources else None,
                                sizing_mode="stretch_width", margin=0, css_classes=css)
        if field.options:
            widget = pn.ui.Select(label=label, options=dict(field.options), value=field.default,
                                 sizing_mode="stretch_width", margin=0, css_classes=css)
            widget.param.watch(lambda _event: self._sync_fields(), "value")
            return widget
        if field.multiline:
            widget = pn.ui.TextAreaInput(label=label, placeholder=field.placeholder, rows=4,
                                         sizing_mode="stretch_width", margin=0, css_classes=css)
        else:
            cls = pn.ui.PasswordInput if field.secret else pn.ui.TextInput
            widget = cls(label=label, placeholder=field.placeholder, sizing_mode="stretch_width", margin=0,
                         css_classes=css)
        return _keep_out_of_log(widget) if field.secret else widget

    def _show_connector(self):
        """Show the tiles or the picked connector's fields, its hint and, if it can't be used here, why."""
        # A read still running was for another connector, so its result is dropped.
        self._run += 1
        self._previewing.visible = False
        if self.picking:
            with pn.io.hold():
                self._sync_tiles()
                self._tiles_pane.visible, self._form_pane.visible = True, False
                self._preview, self._source = None, None
                self._preview_pane.object = ""
                self._alert.visible = False
                self._sync_submit()
            return
        connector = self.connector
        widgets = self._fields.setdefault(connector.name, {})
        for field in connector.fields:
            if field.name not in widgets:
                widgets[field.name] = self._widget(field)
                submit_on_enter(self._submit, widgets[field.name])
            elif field.sources:
                sources = self.uploads.sql_sources()
                widget = widgets[field.name]
                widget.param.update(options=sources, value=widget.value if widget.value in sources else
                                    (sources[0] if sources else None))
        with pn.io.hold():
            self._tiles_pane.visible, self._form_pane.visible = False, True
            self._heading.object = (
                f'<div class="heading{" muted" if connector.missing() else ""}">{logo_chip(connector)}'
                f'<span class="name">{esc(connector.label)}</span></div>'
            )
            self._form[:] = [widgets[field.name] for field in connector.fields]
            self._sync_configures()
            self._hint.object = escape_markdown(connector.hint)
            self._preview, self._source = None, None
            self._preview_pane.object = ""
            missing = connector.missing()
            self._read.disabled = missing is not None
            if missing is not None:
                self._fail(missing)
            else:
                self._alert.visible = False
            self._sync_fields()
            self._sync_submit()

    def _sync_configures(self):
        """Hide the source name and the assistant switch for a connector that adds no source, e.g. dbt."""
        source = not self.connecting or self.connector.configure is None
        self._ref.visible = source
        self._assistant_row.visible = source

    def _sync_fields(self):
        """Show only the fields that apply to the values chosen, e.g. a password or a private key."""
        connector = self.connector
        widgets = self._fields.get(connector.name, {})
        active = {field.name for field in connector.active(self.values())}
        for name, widget in widgets.items():
            widget.visible = name in active

    def values(self) -> dict[str, str]:
        """The values of the picked connector's fields, as entered."""
        values = {}
        for name, widget in self._fields.get(self.connector.name, {}).items():
            value = getattr(widget, "value_input", None) or widget.value or ""
            values[name] = value if isinstance(value, str) else str(value)
        return values

    def _sync_limits(self):
        allowed = self.uploads.allowed()
        self._file.param.update(
            accept=",".join(f".{ext}" for ext in allowed), max_file_size=self.uploads.max_bytes(),
        )
        labels = [f.label for f in allowed.values()]
        types = f"{', '.join(labels[:-1])} or {labels[-1]}" if len(labels) > 1 else (labels[0] if labels else "No file types")
        self._limits.object = (
            "A warehouse, database, lake or object store, semantic layer, or a file, URL or connection string as "
            "lumen serve takes them." if self.connecting
            else f"{escape_markdown(types)}, up to {escape_markdown(self.uploads.settings().max_mb)} MB."
        )

    def _show_mode(self):
        self._pending_enter = None
        with pn.io.hold():
            self._upload_pane.visible = not self.connecting
            self._connect_pane.visible = self.connecting
            self._preview, self._source = None, None
            self._preview_pane.object = ""
            self._alert.visible = False
            self._sync_limits()
            self._sync_submit()
            self._sync_configures()
            if self.connecting:
                self._show_connector()
        if not self.connecting and self._content is not None:
            self._refresh_preview()

    def _sync_submit(self):
        preview = self._preview
        self._submit.param.update(disabled=preview is None or self._submitting, label=self._submit_label())
        if preview is None:
            self._note.object = "Everyone who can open the app can read what you add in dashboards."
        elif isinstance(preview, Configured):
            self._note.object = escape_markdown(preview.note)
        else:
            self._note.object = (
                f"Added as the source {escape_markdown(preview.ref)}. Everyone who can open the app can read it "
                "in dashboards."
            )

    def _submit_label(self) -> str:
        """The primary action, named for what it adds."""
        if not self.connecting:
            several = self._sheet.visible and not self._sheet.value
            return "Add tables" if several else "Add table"
        if not self.picking and self.connector.configure is not None:
            return f"Connect {self.connector.label}"
        return "Connect source"

    def open(
        self, mode: str = "upload", location: str = "", name: str = "", connector: str = "",
        values: dict[str, str] | None = None,
    ):
        """
        Open the dialog with nothing chosen, on uploading a file or, for an
        admin, ``mode="connect"``, there filled in with ``location``, or the
        connector ``connector`` and its field ``values``, and ``name``, e.g.
        to enter a source's credentials again.
        """
        admin = is_admin(self._app)
        # Whatever was still being listed or read belongs to the file chosen before.
        self._picked += 1
        self._run += 1
        with pn.io.hold():
            self._content, self._filename, self._preview, self._source = None, "", None, None
            self._previewing.visible = False
            self._chosen.object = "No file chosen"
            self._file.label = "Choose a file"
            self._name.value = ""
            self._sheet.param.update(options={ALL_SHEETS: ""}, value="", visible=False)
            self._location.value = location
            self._ref.value = name
            # Reconnecting fills in the connector it was made with; otherwise the tiles show.
            if get_connector(connector) is not None:
                picked = connector
            else:
                picked = LOCATION.name if location else None
            self._set(self._filter, "")
            self.pick(picked)
            if picked is not None and picked != LOCATION.name:
                for field in self.connector.fields:
                    value = (values or {}).get(field.name, field.default)
                    widget = self._fields[picked][field.name]
                    if field.sources and value not in widget.options:
                        continue
                    self._set(widget, value)
                self._sync_fields()
            self._preview_pane.object = ""
            self._alert.visible = False
            self._assistant.value = True
            self._submit.loading = False
            self._mode.visible = admin
            self._mode.active = CONNECT if admin and mode == "connect" else 0
            self._show_mode()
            self._dialog.open = True

    def close(self):
        self._dialog.open = False
        self._forget()

    def _forget(self):
        """Drop the file, the source read and every secret typed, including a location's password."""
        self._picked += 1
        self._run += 1
        self._pending_enter = None
        self._previewing.visible = False
        self._content = None
        self._source = None
        self._read_inputs = None
        self._set(self._location, "")
        for name, widgets in self._fields.items():
            connector = get_connector(name)
            for field in connector.fields if connector is not None else ():
                if field.secret:
                    self._set(widgets[field.name], "")

    @staticmethod
    def _set(widget: t.Any, value: str):
        """Set ``widget``'s value, and the text typed into it, so nothing typed before lingers."""
        from panel.util import edit_readonly

        widget.value = value
        if "value_input" in widget.param:
            with edit_readonly(widget):
                widget.value_input = value

    def _fail(self, message: str):
        self._alert.param.update(object=escape_markdown(message), visible=True)

    # ------------------------------------------------------------------
    # Choosing and previewing

    def choose(self, content: bytes, filename: str, sheets: list[str] | None = None):
        """
        Take ``content`` as the file ``filename`` to upload, filling in its
        table name and, for Excel, its ``sheets``, listed here unless given.
        A file the session may not upload is refused before anything reads it.
        """
        self._picked += 1
        # Browsers send a bare name, but drop any directory part, / or \, the same on every OS.
        filename = PureWindowsPath(filename).name
        refusal = self.uploads.refusal(filename, len(content), self._app)
        if refusal is not None:
            self._run += 1
            with pn.io.hold():
                self._content, self._filename, self._preview, self._source = None, "", None, None
                self._preview_pane.object = ""
                self._previewing.visible = False
                self._chosen.object = "No file chosen"
                self._file.label = "Choose a file"
                self._sheet.param.update(options={ALL_SHEETS: ""}, value="", visible=False)
                self._sync_submit()
                self._fail(refusal)
            return
        self._content, self._filename = content, filename
        if sheets is None:
            sheets = excel_sheets(content) if extension_of(filename) == "xlsx" else []
        with pn.io.hold():
            more = f", {len(sheets)} sheets" if len(sheets) > 1 else ""
            self._chosen.object = escape_markdown(f"{self._filename}, {file_size(len(content))}{more}")
            self._file.label = f"Uploaded {self._filename}"
            self._sheet.param.update(
                options={ALL_SHEETS: "", **{s: s for s in sheets}}, value="", visible=len(sheets) > 1,
            )
            name = _slug(Path(self._filename).stem)
            if self._name.value == name:
                self._refresh_preview()
            else:
                self._name.value = name

    async def _on_file(self, event):
        if event.new is None:
            return
        content, filename = event.new, Path(self._file.filename or "upload").name
        self._file.clear()
        self._picked += 1
        picked = self._picked
        # The file shown is being replaced: nothing may add it, by click or by an Enter
        # pressed before or after, while the new one's sheets are listed.
        self._run += 1
        self._pending_enter = None
        with pn.io.hold():
            self._content, self._filename, self._preview, self._source = None, "", None, None
            self._preview_pane.object = ""
            self._previewing.visible = False
            self._chosen.object = escape_markdown(f"Reading {filename}")
            self._file.label = "Choose a file"
            self._sheet.param.update(options={ALL_SHEETS: ""}, value="", visible=False)
            self._sync_submit()
        sheets = None
        if extension_of(filename) == "xlsx" and self.uploads.refusal(filename, len(content), self._app) is None:
            sheets = await asyncio.to_thread(excel_sheets, content)
            if picked != self._picked:
                return
        self.choose(content, filename, sheets)

    def _refresh_preview(self):
        """Read what adding would add, off the event loop, and show it."""
        from .nodes import in_background

        self._run += 1
        run = self._run
        self._preview, self._source = None, None
        self._alert.visible = False
        self._sync_submit()
        if self.connecting and self.picking:
            return
        if self.connecting:
            name = (self._ref.value_input or self._ref.value or "").strip() or None
            connector = self.connector
            self._read_inputs = self._connect_inputs()
            if connector is not LOCATION:
                values = self.values()
                if problems := connector.problems(values):
                    self._preview_pane.object = ""
                    self._fail(" ".join(problems))
                    return
                if connector.configure is not None:
                    work = lambda: (self.uploads.read_configured(connector.name, values, app=self._app), None)
                else:
                    work = lambda: self.uploads.read_connector(connector.name, values, name, app=self._app)
            else:
                location = (self._location.value_input or self._location.value or "").strip()
                if not location:
                    self._preview_pane.object = ""
                    return
                work = lambda: self.uploads.read_location(location, name, app=self._app)
        else:
            if self._content is None:
                return
            refusal = self.uploads.refusal(self._filename, len(self._content), self._app)
            if refusal is not None:
                self._preview_pane.object = ""
                self._fail(refusal)
                return
            content, filename = self._content, self._filename
            name, sheet = self._name.value or None, self._sheet.value or None
            work = lambda: (self.uploads.preview(content, filename, name, app=self._app, sheet=sheet), None)
        result: list[t.Any] = []

        def read():
            try:
                result.append(work())
            except UploadError as exc:
                result.append(exc)

        def done():
            if run != self._run or not result:
                return
            pending = self._pending_enter == (run, self._picked, self._name.value) and not self.connecting
            self._pending_enter = None
            with pn.io.hold():
                self._previewing.visible = False
                if isinstance(result[0], UploadError):
                    self._preview_pane.object = ""
                    self._fail(str(result[0]))
                else:
                    self._preview, self._source = result[0]
                    self._preview_pane.object = preview_html(self._preview)
                self._sync_submit()
            if pending and self._dialog.open:
                self._press_submit()

        self._previewing.visible = True
        in_background(read, done)

    # ------------------------------------------------------------------
    # Adding

    def _connect_inputs(self) -> tuple[str, str, dict[str, str]]:
        """What a connection is read from: the connector, the location and the connector's fields."""
        return self.connector.name, (self._location.value_input or self._location.value or "").strip(), self.values()

    def _add(self) -> Upload | Connection | Configured:
        assistant = bool(self._assistant.value)
        if self.connecting and self.picking:
            raise UploadError("Pick a source to connect first.")
        if self.connecting and self.connector.configure is not None:
            unchanged = self._connect_inputs() == self._read_inputs and isinstance(self._preview, Configured)
            return self.uploads.configure(
                self.connector.name, self.values(), app=self._app, checked=self._preview if unchanged else None,
            )
        if self.connecting:
            name = (self._ref.value_input or self._ref.value or "").strip() or None
            # The source read for the preview is kept only if nothing was changed since, so the
            # connection kept is the one read.
            source = self._source if self._connect_inputs() == self._read_inputs else None
            if self.connector is not LOCATION:
                return self.uploads.connect(
                    name=name, app=self._app, assistant=assistant, source=source,
                    connector=self.connector.name, values=self.values(),
                )
            location = (self._location.value_input or self._location.value or "").strip()
            return self.uploads.connect(location, name, app=self._app, assistant=assistant, source=source)
        return self.uploads.add(
            self._content, self._filename, self._name.value or None, app=self._app,
            sheet=self._sheet.value or None, assistant=assistant,
        )

    def submit(self) -> Upload | Connection | Configured | None:
        """Add the chosen file or source; show why if it is refused. Reads it, so prefer ``_on_submit`` on a server."""
        if self._submitting or self._preview is None or (self.connecting and self.picking):
            return None
        try:
            added = self._add()
        except UploadError as exc:
            self._fail(str(exc))
            return None
        self._added(added)
        return added

    async def _on_submit(self, _event=None):
        if self._submitting or self._preview is None or (self.connecting and self.picking):
            return
        self._submitting = True
        self._submit.param.update(loading=True, disabled=True)
        self._alert.visible = False
        try:
            added = await asyncio.to_thread(self._add)
        except UploadError as exc:
            self._fail(str(exc))
            return
        finally:
            self._submitting = False
            self._submit.loading = False
            self._sync_submit()
        self._added(added)

    def _press_submit(self):
        if self._submit.visible and not self._submit.disabled:
            self._submit.clicks += 1

    def _on_name_enter(self, _event):
        """Add on Enter in the table name, or once the preview the typed name starts succeeds."""
        # The browser sends Enter before it commits the typed text, and committing a
        # new table name starts a new preview that the add has to wait for.
        typed = self._name.value_input
        if typed is not None and self._name.value != typed:
            self._name.value = typed
        if not self._submit.disabled:
            self._press_submit()
        elif self._previewing.visible and not self._submitting and self._content is not None:
            self._pending_enter = (self._run, self._picked, self._name.value)

    def _on_name_typed(self, event):
        # Typing after Enter, even before the text is committed, withdraws it.
        if self._pending_enter is not None and event.new != self._pending_enter[2]:
            self._pending_enter = None

    def _added(self, added: Upload | Connection | Configured):
        label = self.connector.label
        self.close()
        if isinstance(added, Configured):
            message = f"Connected the {label}; its metrics show under Metrics."
        elif isinstance(added, Upload):
            tables = ", ".join(added.tables)
            noun = "table" if len(added.tables) == 1 else "tables"
            message = f"Added the {noun} {tables} as source {added.ref}; find it in the component list."
        else:
            message = f"Connected the source {added.ref}; find its tables in the component list."
        if self._app is not None and hasattr(self._app, "notify"):
            self._app.notify("success", message, duration=6000)
        if self._on_added is not None:
            self._on_added(added)

    def __panel__(self):
        return self._dialog


def _icon_only(editing: bool) -> list[str]:
    """
    The stylesheet that shows only the button's icon, with its name as a
    tooltip: on narrow screens, as the dashboard bar's Share does, and
    below the width where the dashboard bar's own edit actions do while
    editing.
    """
    from panel_flowdash.ui import (
        EDIT_COMPACT_BREAKPOINT, ICON_ONLY_WHEN_COMPACT, icon_only_below,
    )

    return [icon_only_below(EDIT_COMPACT_BREAKPOINT) if editing else ICON_ONLY_WHEN_COMPACT]


class UploadButton(Viewer):
    """The dashboard bar's Add data button and its dialog, for someone who may upload."""

    def __init__(self, uploads: Uploads, app: t.Any, **params):
        super().__init__(**params)
        self.uploads = uploads
        self._app = app
        # Created on first open, so a session that may not upload has no file input to send bytes to.
        self.dialog: AddDataDialog | None = None
        self.button = pn.ui.Button(
            label="Add data", icon="upload_file", variant="text", size="small", margin=(4, 2),
            description="Add data: upload a file as a table for everyone", css_classes=["flowdash-add-data"],
        )
        self.button.on_click(lambda _event: self.open())
        self._layout = pn.ui.Row(self.button, margin=0, visible=False, sizing_mode="fixed")
        editor = getattr(app, "editor", None)
        if editor is not None:
            editor.param.watch(lambda _event: self.sync(), "editable")
        self.sync()

    def sync(self):
        """Show the button if uploads are offered to this session."""
        editor = getattr(self._app, "editor", None)
        with pn.io.hold():
            self.button.stylesheets = _icon_only(bool(editor is not None and editor.editable))
            self._layout.visible = editor is not None and self._offered()

    def _offered(self) -> bool:
        from .access import session_is_admin

        return self.uploads.offered(self._app, admin=session_is_admin(app=self._app))

    def open(self):
        if not self._offered():
            self.sync()
            return
        if self.dialog is None:
            self.dialog = AddDataDialog(self.uploads, self._app)
            self._layout.append(self.dialog)
        self.dialog.open()

    def __panel__(self):
        return self._layout
