"""
A metric's page in the Data section: its definition as the project file
has it, what it reads and who uses it, why it does not run when it does
not, and Try it, which runs it with the parameters and filters picked.

Try it is for everyone who can open the app, as a dashboard runs the
metric for them: it runs the saved definition, never one typed in, with
the values checked and bound as a metric node binds them, read-only, at
most ``PREVIEW_ROWS`` rows in ``PREVIEW_TIMEOUT`` seconds. An admin also
gets Edit, Duplicate and Delete, through the metrics' editor.
"""
from __future__ import annotations

import copy
import logging
import typing as t

from pathlib import PureWindowsPath
from urllib.parse import quote

import panel as pn

from panel.viewable import Viewer
from panel_flowdash.admin import caption, cell, chip
from panel_flowdash.project import Problem, ProjectError
from panel_flowdash.ui import (
    BREAKPOINTS, COLUMN_ICON_CSS, column_icon_html, column_label,
)
from panel_flowdash.ui.text import escape_markdown, text_typography
from panel_flowdash.value_text import error_text

from .access import effective_metric_access
from .access_editor import (
    ACCESS_CSS, build_access_editor, effective_access_html, load_access_editor,
)
from .markup import esc
from .metrics import DBT_ORIGIN, MEASURE_TYPE, dimension_types
from .metrics_edit import (
    NOT_ADMIN_ACCESS, PREVIEW_ROWS, PREVIEW_TIMEOUT, UNSET, set_metric_access,
)

logger = logging.getLogger(__name__)

_MONO_SX = {"fontFamily": '"Roboto Mono", ui-monospace, monospace', "fontSize": "0.8125rem"}

_BANNER_CSS = """
.banner { display: flex; gap: 12px; font-family: inherit; color: var(--mui-palette-text-primary); }
.banner svg { flex: 0 0 20px; width: 20px; height: 20px; fill: var(--mui-palette-error-main, #d32f2f); margin-top: 2px; }
.banner b { display: block; font-weight: 500; margin-bottom: 4px; }
.banner p { margin: 0; font-size: 0.875rem; line-height: 1.5; }
"""

_ERROR_SVG = (
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M11 15h2v2h-2zm0-8h2v6h-2zm.99-5C6.47 2 2 6.48 2 12s4.47 10'
    ' 9.99 10C17.52 22 22 17.52 22 12S17.52 2 11.99 2M12 20c-4.42 0-8-3.58-8-8s3.58-8 8-8 8 3.58 8 8-3.58 8-8 8"/></svg>'
)


def problem_banner(title: str, text: str, actions: t.Sequence[t.Any] = (), **params) -> pn.ui.Column:
    """A tinted banner saying what cannot run and why, with ``actions`` under the text."""
    body = cell(f'<div class="banner">{_ERROR_SVG}<div><b>{esc(title)}</b><p>{esc(text)}</p></div></div>',
                stylesheets=[_BANNER_CSS])
    return pn.ui.Column(
        body, *([pn.ui.Row(*actions, margin=(4, 0, 0, 24), sx={"gap": "8px"})] if actions else []),
        margin=0, sizing_mode="stretch_width",
        styles={"background": "rgba(var(--mui-palette-error-mainChannel) / 0.08)", "border-radius": "var(--fd-radius-md, 8px)",
                "padding": "12px 16px 8px 16px", "box-sizing": "border-box"},
        **params,
    )


_OVERLINE_SX = {
    "color": "text.secondary", "fontSize": "0.75rem", "fontWeight": 500, "letterSpacing": "1.2px", "lineHeight": 2,
}

_PAGE_CSS = """
.k { font-size: 0.875rem; color: var(--mui-palette-text-primary); }
.k dl { display: grid; grid-template-columns: 120px 1fr; gap: 8px 16px; margin: 0; }
.k dt { color: var(--mui-palette-text-secondary); font-size: 0.8125rem; }
.k dd { margin: 0; min-width: 0; overflow-wrap: anywhere; }
.k .scroll { overflow-x: auto; border: 1px solid var(--mui-palette-divider); border-radius: var(--fd-radius-sm, 4px); }
.k table { border-collapse: collapse; width: 100%; font-size: 0.8125rem; }
.k th { text-align: left; font-weight: 400; color: var(--mui-palette-text-secondary); white-space: nowrap; }
.k th, .k td { padding: 8px 12px; border-bottom: 1px solid var(--mui-palette-divider); vertical-align: top; }
.k tr:last-child td { border-bottom: none; }
.k td.n { text-align: right; font-variant-numeric: tabular-nums; }
.k code, .k .mono { font-family: "Roboto Mono", ui-monospace, monospace; font-size: 0.8125rem; }
.k pre { margin: 0; padding: 8px 12px; border-radius: var(--fd-radius-sm, 4px); white-space: pre-wrap; overflow-x: auto;
  font-family: "Roboto Mono", ui-monospace, monospace; font-size: 0.75rem; line-height: 1.55;
  background: rgba(var(--mui-palette-text-primaryChannel) / 0.06); color: var(--mui-palette-text-primary); }
.k .muted { color: var(--mui-palette-text-secondary); }
.k .error-text { color: var(--mui-palette-error-main, #d32f2f); }
.k .note { color: var(--mui-palette-text-secondary); font-size: 0.8125rem; }
.k .blocked { border: 1px dashed var(--mui-palette-divider); border-radius: var(--fd-radius-md, 8px); padding: 16px;
  color: var(--mui-palette-text-secondary); }
"""

_HEAD_CSS = """
.head { display: flex; gap: 16px; align-items: flex-start; font-family: inherit; }
.icon { flex: 0 0 44px; height: 44px; border-radius: var(--fd-radius-lg, 12px); display: flex; align-items: center; justify-content: center;
  background: rgba(var(--mui-palette-primary-mainChannel) / 0.1); color: var(--mui-palette-primary-main);
  font-size: 1.25rem; font-weight: 500; }
.name { font-family: "Roboto Mono", ui-monospace, monospace; font-size: 1.75rem; line-height: 1.25;
  color: var(--mui-palette-text-primary); }
.label { color: var(--mui-palette-text-primary); font-size: 1rem; margin-top: 4px; }
.chips { margin-top: 8px; display: flex; flex-wrap: wrap; align-items: center; gap: 4px 8px; }
.chips .chip { margin: 0; }
"""

# Below this width Try it goes under the definition: beside the rail and the Data nav, the definition
# would get less than 500 px.
_STACKED = BREAKPOINTS["lg"]

# How each kind of failure stops Try it.
_BLOCKED = {
    "source": "Not run: the source it reads is not served.",
    "table": "Not run: the table it reads is missing.",
    "column": "Not run: a column it reads is missing.",
    "query": "Not run: its query does not run.",
    "invalid": "Not run: its definition has problems.",
}


def _table(head: t.Sequence[str], rows: t.Sequence[t.Sequence[str]]) -> str:
    """An escaped HTML table; each cell of ``rows`` is markup already."""
    header = "".join(f"<th>{esc(h)}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>'


def _code(text: t.Any) -> str:
    return f'<span class="mono">{esc(text)}</span>' if text not in (None, "") else '<span class="muted">-</span>'


def _column(name: str, kind: str) -> str:
    """A measure or dimension in code type, after the icon of its type."""
    return f'<span class="mono">{column_icon_html(kind)}{esc(name)}</span>'


def what_it_does(parameter: t.Any) -> str:
    """What a metric's parameter does, e.g. "Keeps rows with p_year >= since. Optional."."""
    from .metrics import json_value

    if parameter.column and parameter.op:
        text = f"Keeps rows with {parameter.column} {parameter.op} {parameter.name}."
    else:
        text = parameter.description.rstrip(".") + "." if parameter.description else ""
    if parameter.required:
        text += " Required."
    elif parameter.default is not None:
        text += f" Default {json_value(parameter.default)}."
    elif parameter.column:
        text += " Optional."
    return text.strip()


def formatted(value: t.Any, spec: str | None) -> str:
    """``value`` in a measure's d3 ``format``, where Python's format language reads it the same; else nothing."""
    if not spec:
        return ""
    try:
        return format(value, spec.replace("~", ""))
    except (ValueError, TypeError):
        return ""


def _values(text: str, kind: str) -> t.Any:
    """What someone typed for a parameter or a filter: a list for comma-separated values or a list type."""
    text = text.strip()
    if not text:
        return None
    if kind in ("list", "range") or "," in text:
        return [part.strip() for part in text.split(",") if part.strip()]
    return text


def _typed(widget: t.Any) -> str:
    """What a text field shows: what was last typed, even an emptied field."""
    return widget.value_input or ""


class MetricPage(Viewer):
    """
    The page of one metric, a ``data.MetricStatus``. ``controller`` is the
    metrics' editor (``MetricDrawer``) an admin edits it with;
    ``navigate`` opens a URL in the app.
    """

    def __init__(
        self, app: t.Any, project: t.Any, status: t.Any, *, admin: bool = False, controller: t.Any = None,
        navigate: t.Callable[[str], t.Any] | None = None, **params,
    ):
        super().__init__(**params)
        from .data import metric_usage, visible_dashboards

        self.app = app
        self.project = project
        self.status = status
        self.admin = admin
        self.controller = controller
        self._navigate = navigate or (lambda url: None)
        self.context = project.context or {}
        self.metric = status.metric
        self.used = metric_usage(visible_dashboards(app)).get(status.name, [])
        self._access_base: t.Any = UNSET
        self._access_editor_built: t.Any = None
        if self.admin:
            self._access_summary: t.Any = cell("", stylesheets=[ACCESS_CSS], css_classes=["lumen-metric-access-text"])
            # dbt metrics are not in the project file, so they only inherit
            # access from their source and table and have no own rule to edit.
            if status.origin != DBT_ORIGIN:
                self._access_btn: t.Any = pn.ui.Button(
                    label="Edit access", icon="lock_open", variant="text", size="small", margin=0,
                    sx={"textTransform": "none", "minWidth": 0}, css_classes=["lumen-metric-access-edit"],
                )
                self._access_btn.on_click(lambda _event: self.open_access_editor())
                self._access_panel: t.Any = pn.ui.Column(
                    margin=(4, 0, 4, 0), sizing_mode="stretch_width", visible=False,
                    css_classes=["lumen-metric-access-editor"],
                )
            else:
                self._access_btn = self._access_panel = None
            self._render_access()
        else:
            self._access_summary = self._access_btn = self._access_panel = None
        main = pn.ui.Column(
            self._head(),
            *self._problem(),
            self._facts(),
            *([self._access_panel] if self._access_panel is not None else []),
            *self._definition(),
            margin=0, sizing_mode="stretch_width", min_width=0,
            sx={"gap": "12px"},
            styles={"padding": "24px 32px 48px 32px", "box-sizing": "border-box", "min-width": "0",
                    "flex": "1 1 auto"},
            stylesheets=[f"@media (max-width: {_STACKED - 0.05}px) {{ :host {{ padding: 16px !important; }} }}"],
            css_classes=["lumen-metric-definition"],
        )
        side = pn.ui.Column(
            *self._try_it(),
            margin=0, sizing_mode="stretch_width", min_width=0,
            sx={"gap": "12px"},
            styles={"flex": "0 0 380px", "max-width": "380px", "padding": "24px 24px 48px 24px",
                    "box-sizing": "border-box", "border-left": "1px solid var(--mui-palette-divider)",
                    "min-height": "calc(100vh - 56px)"},
            stylesheets=[f"@media (max-width: {_STACKED - 0.05}px) {{ :host {{ max-width: none !important; "
                         "border-left: none !important; min-height: 0 !important; }} }}"],
            css_classes=["lumen-metric-try"],
        )
        parts: list[t.Any] = [main, side]
        if controller is not None and not status.read_only:
            parts += [controller._drawer_slot, controller._dialog_slot, controller._focus_guard]
        # An explicit least width, so Panel does not add up its children's into one a phone cannot fit.
        self._layout = pn.ui.Row(
            *parts, margin=0, sizing_mode="stretch_width", min_width=0, css_classes=["lumen-metric-page"],
            sx={"alignItems": "stretch", f"@media (max-width: {_STACKED - 0.05}px)": {"flexDirection": "column"}},
        )

    # ------------------------------------------------------------------
    # The definition

    def _head(self) -> pn.ui.Row:
        from .data import CHECKS

        status = self.status
        check = (chip(CHECKS["valid"], "success") if status.check == "valid"
                 else chip(CHECKS[status.check], "error"))
        # PureWindowsPath(...).name splits on both "/" and "\\" regardless of host OS,
        # so a Windows project path still shows just its file name in the breadcrumb.
        where = PureWindowsPath(self.project.path).name if self.project.path else "the project file"
        description = status.description
        # Where the metric is defined is metadata, so it is caption text beside the check's status chip.
        origin = f"From {status.origin} · Read-only" if status.origin else where
        head = cell(
            f'<div class="head"><div class="icon">Σ</div><div><div class="name">{esc(status.name)}</div>'
            + (f'<div class="label">{esc(description)}</div>' if description else "")
            + f'<div class="chips">{check}<span class="origin muted small">{esc(origin)}</span></div></div></div>',
            stylesheets=[_HEAD_CSS], css_classes=["lumen-metric-head"],
        )
        actions = []
        if self.admin and self.controller is not None and not status.read_only:
            edit = pn.ui.Button(label="Edit", icon="edit", variant="outlined", margin=0,
                               css_classes=["lumen-metric-edit"])
            edit.on_click(lambda _event: self.controller.open_metric(status.name))
            menu = pn.ui.MenuButton(
                items=[{"label": "Duplicate", "icon": "content_copy", "action": "duplicate"},
                       {"label": "Delete", "icon": "delete", "action": "delete"}],
                icon="more_vert", label="", variant="text", color="default", size="small", margin=0,
                description=f"More actions for {status.name}", css_classes=["lumen-metric-menu"],
                sx={"minWidth": 0, "& .MuiButton-endIcon": {"display": "none"}},
            )
            menu.on_click(lambda item: self.controller.run(item.get("action"), status.name))
            actions = [edit, menu]
        return pn.ui.Row(head, pn.ui.HSpacer(), *actions, margin=0, sizing_mode="stretch_width",
                         sx={"alignItems": "flex-start", "gap": "8px"})

    def _where_it_shows(self) -> str:
        if not self.used:
            return "No dashboard uses it yet."
        titles = ", ".join(d.title for d in self.used[:3]) + (f" and {len(self.used) - 3} more" if len(self.used) > 3 else "")
        return f"{titles} {'shows' if len(self.used) == 1 else 'show'} this error where {'it uses' if len(self.used) == 1 else 'they use'} the metric."

    def _problem(self) -> list[t.Any]:
        status = self.status
        if status.check == "valid":
            return []
        buttons = []
        if self.admin and self.controller is not None and not status.read_only:
            edit = pn.ui.Button(label="Edit definition", variant="text", size="small", margin=0,
                               sx={"textTransform": "none"})
            edit.on_click(lambda _event: self.controller.open_metric(status.name))
            buttons.append(edit)
        ref = status.spec.get("source")
        if status.check in ("table", "column") and isinstance(ref, str):
            show = pn.ui.Button(label=f"Show {ref}'s tables", variant="text", size="small", margin=0,
                               sx={"textTransform": "none"})
            show.on_click(lambda _event: self._navigate(f"/data?source={quote(ref, safe='')}"))
            buttons.append(show)
        text = f"{status.message} {self._where_it_shows()} The assistant leaves the metric out until it is fixed."
        return [problem_banner("This metric can't run", text, buttons, css_classes=["lumen-metric-problem"])]

    def _link(self, label: str, url: str, icon: str | None = None, mono: bool = False) -> pn.ui.Button:
        button = pn.ui.Button(
            label=label, icon=icon, variant="text", size="small", margin=0,
            sx={"textTransform": "none", "minWidth": 0,
                **({"fontFamily": '"Roboto Mono", ui-monospace, monospace'} if mono else {})},
        )
        button.on_click(lambda _event: self._navigate(url))
        return button

    def _fact(self, label: str, *value: t.Any) -> pn.ui.Row:
        return pn.ui.Row(
            text_typography(label, variant="body2", margin=0,
                           sx={"color": "text.secondary"}, styles={"flex": "0 0 120px", "width": "120px"}),
            pn.ui.Row(*value, margin=0, sizing_mode="stretch_width",
                      sx={"flexWrap": "wrap", "alignItems": "center", "gap": "0 8px"}, styles={"min-height": "30px"}),
            margin=0, sizing_mode="stretch_width", sx={"gap": "16px", "alignItems": "center"},
        )

    def _facts(self) -> pn.ui.Column:
        from .data import hidden_reads_of, metric_tables

        status, spec = self.status, self.status.spec
        ref = str(spec.get("source") or "")
        rows = []
        reads: list[t.Any] = [text_typography(f"{ref} ·", variant="body2", margin=0, sx=_MONO_SX)]
        if status.check == "table" and spec.get("table"):
            reads.append(text_typography(str(spec["table"]), variant="body2", margin=0,
                                        sx={**_MONO_SX, "color": "error.main"}))
            reads.append(caption("not found"))
        else:
            tables = metric_tables(spec, self.context)
            for table_ref, table in tables[:6]:
                reads.append(self._link(table, f"/data?table={quote(f'{table_ref}.{table}', safe='')}", mono=True))
            note = "opens the table" if spec.get("table") else "its SQL query reads it" if len(tables) == 1 else "its SQL query reads them"
            reads.append(caption(escape_markdown(note)))
        rows.append(self._fact("Reads", *reads))
        if status.origin == DBT_ORIGIN:
            detail = "dbt Semantic Layer (read-only · compiled SQL)" if self.metric and self.metric.form == "sql" else "dbt Semantic Layer (read-only)"
            rows.append(self._fact("Origin", caption(escape_markdown(detail))))
        if status.check == "valid":
            rows.append(self._fact("On dashboards", caption(f"Σ  Metric: {escape_markdown(status.name)}")))
        used = [self._link(d.title, f"/asset/{d.dashboard_id}", icon="space_dashboard") for d in self.used[:8]]
        rows.append(self._fact("Used by", *(used or [caption("No dashboard yet")])))
        if hidden := hidden_reads_of(spec, self.context):
            names = ", ".join(hidden)
            rows.append(self._fact("Assistant", caption(
                f"Leaves this metric out: {escape_markdown(names)} {'is' if len(hidden) == 1 else 'are'} turned off for the assistant.")))
        if self.admin and self._access_summary is not None:
            access_row = self._fact(
                "Access", self._access_summary, *([self._access_btn] if self._access_btn is not None else []),
            )
            access_row.css_classes = ["lumen-metric-access-row"]
            rows.append(access_row)
        return pn.ui.Column(*rows, margin=(4, 0, 4, 0), sizing_mode="stretch_width", sx={"gap": "4px"},
                            css_classes=["lumen-metric-facts"])

    def _effective_access(self):
        from .catalog import raw_section as raw_catalog_section
        from .metrics_edit import raw_section as raw_metrics_section

        try:
            catalog_section = raw_catalog_section(self.project)
        except (ProjectError, OSError):
            catalog_section = None
        target: t.Any = self.status
        try:
            entry = raw_metrics_section(self.project).get(self.status.name)
            if isinstance(entry, dict):
                target = entry
        except (ProjectError, OSError):
            pass
        return effective_metric_access(target, self.context, section=catalog_section)

    def _render_access(self) -> None:
        if not self.admin or self._access_summary is None:
            return
        effective = self._effective_access()
        self._access_summary.object = effective_access_html(effective, compact=True)
        if self._access_btn is not None:
            self._access_btn.icon = "lock" if not effective.is_empty else "lock_open"

    @property
    def _access_editor(self) -> t.Any:
        return self._ensure_access_editor()

    def _ensure_access_editor(self) -> t.Any:
        if not self.admin or self._access_panel is None:
            return None
        if self._access_editor_built is None:
            self._access_editor_built = build_access_editor(
                title=f"Access rules for {self.status.name}", framed=True, app=self.app, project=self.project,
                on_save=self._save_access, on_cancel=self.close_access_editor,
            )
            self._access_panel[:] = [self._access_editor_built]
        return self._access_editor_built

    def open_access_editor(self) -> bool:
        """Open the inline access rules editor for this metric (admins only)."""
        from .metrics_edit import raw_section as raw_metrics_section

        if not self.admin or self._access_panel is None:
            return False
        editor = self._ensure_access_editor()
        if editor is None:
            return False
        self._access_base = UNSET
        try:
            section = raw_metrics_section(self.project)
        except (ProjectError, OSError):
            section = {}
        entry = section.get(self.status.name)
        if isinstance(entry, dict):
            self._access_base = copy.deepcopy(entry.get("access"))
        effective = self._effective_access()
        load_access_editor(
            editor, effective, title=f"Access rules for {self.status.name}",
            app=self.app, project=self.project,
        )
        self._access_panel.visible = True
        return True

    def close_access_editor(self) -> None:
        """Close the inline access rules editor without saving."""
        if self._access_panel is not None:
            self._access_panel.visible = False
        if self._access_editor_built is not None:
            self._access_editor_built.show_problems([])

    def _save_access(self, perm: t.Any) -> list[Problem]:
        if not self.admin:
            return [Problem(NOT_ADMIN_ACCESS)]
        problems = set_metric_access(
            self.project, self.status.name, perm, app=self.app, base=self._access_base,
        )
        if problems:
            return problems
        self.close_access_editor()
        self._render_access()
        if hasattr(self.app, "notify"):
            self.app.notify("success", f"Saved access rules for {self.status.name}.")
        return []

    def _definition(self) -> list[t.Any]:
        metric, spec = self.metric, self.status.spec
        parts: list[t.Any] = []

        def section(title: str, html: str):
            parts.append(text_typography(title, variant="overline", sx=_OVERLINE_SX, margin=(8, 0, 0, 0)))
            parts.append(cell(f'<div class="k">{html}</div>', stylesheets=[_PAGE_CSS, COLUMN_ICON_CSS]))

        if metric is None:
            import yaml

            section("Definition", f"<pre>{esc(yaml.safe_dump(spec, sort_keys=False))}</pre>")
            return parts
        if metric.form == "sql":
            section("Query", f"<pre>{esc(metric.sql.strip())}</pre>")
        else:
            section("Measures", _table(["Measure", "Expression", "Format"], [
                [_column(m.name, MEASURE_TYPE), _code(m.expr), _code(m.format)]
                for m in metric.measures.values()
            ]))
            if metric.dimensions:
                types = dimension_types(metric.dimensions)
                section("Dimensions", _table(["Dimension", "Column", "Kind"], [
                    [_column(d.name, types[key]), _code(d.column or d.expr),
                     esc(f"time, by {' or '.join(d.grains)}" if d.time and d.grains else "time" if d.time else "value")]
                    for key, d in metric.dimensions.items()
                ]))
        # A metric's limit and order_by are listed with the parameters it declares, as a metric node offers them.
        parameters = {**metric.parameters, **metric.knobs()} if metric.parameters else {}
        if parameters:
            section("Parameters", _table(["Parameter", "Type", "What it does"], [
                [_code(p.name), esc("list of columns" if p.name == "order_by" and p.kind == "list" else p.type),
                 esc(what_it_does(p))]
                for p in parameters.values()
            ]))
        filters = metric._filterable()
        if filters:
            first = metric.dimensions[filters[0]]
            parts.append(caption(
                f"{'No parameters. ' if not metric.parameters else ''}Every dimension also filters, e.g. "
                f"{escape_markdown(filters[0])} = a value or a list of values of {escape_markdown(first.column)}.", margin=(4, 0, 0, 0)))
        return parts

    # ------------------------------------------------------------------
    # Try it

    def _try_it(self) -> list[t.Any]:
        status, metric = self.status, self.metric
        parts: list[t.Any] = [pn.ui.Typography("Try it", variant="overline", sx=_OVERLINE_SX, margin=0)]
        if status.check != "valid" or metric is None:
            parts.append(cell(f'<div class="blocked">{esc(_BLOCKED.get(status.check, _BLOCKED["query"]))}</div>',
                              stylesheets=[_PAGE_CSS], css_classes=["lumen-metric-blocked"]))
            parts.append(pn.ui.Typography("Where it shows", variant="overline", sx=_OVERLINE_SX, margin=(12, 0, 0, 0)))
            parts.append(caption(escape_markdown(self._where_it_shows())))
            return parts
        self._inputs: dict[str, t.Any] = {}
        dimensions = list(metric.dimensions)
        if metric.form == "structured" and dimensions:
            types = dimension_types(metric.dimensions)
            options = {"Nothing": "", **{column_label(d, types[d]): d for d in dimensions}}
            self._group = pn.ui.Select(label="Group by", options=options,
                                      value=dimensions[0], sizing_mode="stretch_width", margin=0,
                                      css_classes=["lumen-try-group"], stylesheets=[COLUMN_ICON_CSS])
            self._group.param.watch(lambda _event: self._sync_filter(), "value")
            parts.append(self._group)
        else:
            self._group = None
        for parameter in metric.parameters.values():
            if parameter.name in metric.knobs():
                continue
            default = parameter.default
            placeholder = "Required" if parameter.required else (
                f"Default {default}" if default is not None else "Any")
            widget = pn.ui.TextInput(label=parameter.name, placeholder=placeholder, sizing_mode="stretch_width",
                                    margin=0, css_classes=[f"lumen-try-{parameter.name}"])
            self._inputs[parameter.name] = (widget, parameter.kind)
            parts.append(widget)
        self._filter = pn.ui.TextInput(label="", placeholder="Any", sizing_mode="stretch_width", margin=0,
                                      visible=False, css_classes=["lumen-try-filter"])
        parts.append(self._filter)
        knobs = metric.knobs()
        if knobs:
            first = next(iter(metric.measures), "")
            self._order = pn.ui.TextInput(label="order_by", value=f"-{first}" if first else "", margin=0,
                                         sizing_mode="stretch_width", css_classes=["lumen-try-order"])
            self._limit = pn.ui.IntInput(label="limit", value=5, start=1, end=PREVIEW_ROWS, margin=0, width=110,
                                        css_classes=["lumen-try-limit"])
            parts.append(pn.ui.Row(self._order, self._limit, margin=0, sizing_mode="stretch_width",
                                   sx={"gap": "12px"}))
        else:
            self._order = self._limit = None
        self._run_button = pn.ui.Button(label="Run", icon="play_arrow", variant="outlined", margin=0,
                                       css_classes=["lumen-try-run"])
        self._run_button.on_click(lambda _event: self.run())
        self._result = cell("", stylesheets=[_PAGE_CSS], css_classes=["lumen-try-result"])
        self._took = caption("", visible=False)
        self._sql = cell("", stylesheets=[_PAGE_CSS])
        self._sql_card = pn.ui.Card(self._sql, title="The SQL it ran", collapsible=True, collapsed=True, margin=0,
                                   title_variant="body1",
                                   sizing_mode="stretch_width", visible=False, css_classes=["lumen-try-sql"])
        parts += [self._run_button, self._result, self._took, self._sql_card]
        self._sync_filter()
        assistant = self._assistant_reads()
        if assistant:
            parts.append(pn.ui.Typography("The assistant reads", variant="overline", sx=_OVERLINE_SX,
                                         margin=(12, 0, 0, 0)))
            parts.append(cell(f'<div class="k"><pre>{esc(assistant)}</pre></div>', stylesheets=[_PAGE_CSS],
                              css_classes=["lumen-try-assistant"]))
        return parts

    def _assistant_reads(self) -> str:
        """The metric as the assistant's list_tables describes it, or nothing where Lumen's agent is not installed."""
        try:
            from ..agent.data import metric_line
        except Exception:
            return ""
        try:
            return metric_line(self.metric).removeprefix("- ")
        except Exception:
            return ""

    def _sync_filter(self):
        dimension = self._group.value if self._group is not None else ""
        spec = self.metric.dimensions.get(dimension) if dimension else None
        filterable = spec is not None and spec.column is not None and not spec.time
        self._filter.param.update(label=dimension or "", visible=filterable)

    def query(self) -> t.Any:
        """The ``metrics.Query`` the inputs ask for."""
        from .metrics import Query

        metric = self.metric
        values = {name: _values(_typed(widget), kind)
                  for name, (widget, kind) in self._inputs.items()}
        dimension = self._group.value if self._group is not None else ""
        if self._filter.visible and (given := _values(_typed(self._filter), "")):
            values[dimension] = given
        if metric.form == "sql":
            return Query(parameters={k: v for k, v in values.items() if v is not None})
        order = [p.strip() for p in _typed(self._order).split(",") if p.strip()] \
            if self._order is not None else []
        dimensions = [dimension] if dimension else []
        grain = None
        if dimension and metric.dimensions[dimension].time and metric.dimensions[dimension].grains:
            grain = metric.dimensions[dimension].grains[0]
        outputs = {*dimensions, *metric.measures}
        return Query(
            measures=list(metric.measures), dimensions=dimensions, grain=grain,
            order_by=[o for o in order if o.lstrip("-") in outputs],
            limit=self._limit.value if self._limit is not None else None,
            parameters={k: v for k, v in values.items() if v is not None},
        )

    def _current_definition(self) -> t.Any:
        """
        The metric as the project file defines it now, or as the host
        provides it (e.g. from dbt); None once it is gone or unreadable.
        """
        from .metrics_edit import raw_section
        from .nodes import host_metrics

        try:
            if getattr(self.status, "origin", None) is not None:
                return host_metrics(self.context).get(self.status.name)
            spec = raw_section(self.project).get(self.status.name)
            return spec if isinstance(spec, dict) else None
        except Exception as exc:
            logger.warning("Could not read metric %r again: %s", self.status.name, error_text(exc))
            return None

    def run(self) -> t.Any:
        """Run the metric with the inputs, off the event loop, and show the result."""
        from .access import can_access_metric
        from .metrics_edit import PreviewResult, try_metric
        from .nodes import in_background

        query = self.query()
        result: list[t.Any] = []
        self._run_button.loading = True

        def work():
            # Access may have been revoked since the page opened, in the project file too
            current = self._current_definition()
            if (
                current is None or not can_access_metric(current, self.context, app=self.app)
                or not can_access_metric(self.status, self.context, app=self.app)
            ):
                result.append(PreviewResult("Try it", error="You no longer have access to this metric."))
                return
            result.append(try_metric(self.metric, self.context, query))

        def done():
            self._run_button.loading = False
            if result:
                self._show(result[0])

        in_background(work, done)
        return result[0] if result else None

    def _show(self, result: t.Any):
        from .metrics_admin import _number

        with pn.io.hold():
            if result.error:
                self._result.object = f'<div class="k"><span class="error-text">{esc(result.error)}</span></div>'
                self._took.visible = False
            elif not result.rows:
                self._result.object = '<div class="k"><span class="muted">No rows.</span></div>'
            else:
                formats = [self.metric.measures[c].format if c in self.metric.measures else None for c in result.columns]
                rows = [
                    [f'<span style="display:block;text-align:right">{esc(formatted(v, f) or _number(v))}</span>'
                     if isinstance(v, (int, float)) and not isinstance(v, bool) else esc(_number(v))
                     for v, f in zip(row, formats, strict=False)]
                    for row in result.rows
                ]
                self._result.object = f'<div class="k">{_table(result.columns, rows)}</div>'
            if not result.error:
                took = f" · {result.seconds:.1f} s" if result.seconds is not None else ""
                self._took.param.update(
                    object=f"Runs read-only, at most {PREVIEW_ROWS} rows in {PREVIEW_TIMEOUT} seconds{escape_markdown(took)}",
                    visible=True,
                )
            self._sql.object = f'<div class="k"><pre>{esc(result.sql)}</pre></div>' if result.sql else ""
            self._sql_card.visible = bool(result.sql)

    def __panel__(self):
        return self._layout
