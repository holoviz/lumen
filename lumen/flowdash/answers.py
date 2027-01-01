"""
What Lumen gives the answers of FlowDash's chats: headers in words for the
columns of an answer's table, from the catalog's column descriptions, and
the navigation a notice above the chat's composer uses to open a table in Data.
The citation inspector rechecks access before showing a verified passage.

Lumen has no SQL editor of its own in FlowDash, so a card's SQL tab offers
Copy SQL only (``ExploreFeed.open_sql`` stays unset).
"""
from __future__ import annotations

import asyncio
import logging
import re
import sqlite3
import time
import typing as t

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial

import panel as pn
import param

# panel.ui.Tooltip doesn't send hover or focus requests to Python.
from panel.custom import Children, JSComponent
from panel.util import edit_readonly
from panel_flowdash.ui.text import code_block, text_typography

logger = logging.getLogger(__name__)

# A description reads as a column's label when it is a short phrase, e.g. "Capacity (kW)".
LABEL_WORDS = 6
LABEL_CHARS = 40
# Seconds a card keeps the labels it read, long enough to render one table.
LABELS_TTL = 1.0

_SENTENCE_END = re.compile(r"(?<=[^\s.])\.(\s|$)")


# cited_answer permits no brackets in the claim. It alone appends this
# terminal number; never scan a draft or an arbitrary Markdown pane for it.
_NUMBERED = re.compile(r"([^\[\]]+)\[([1-9][0-9]*)\]([.!?]?)")


_ACTION_SIZE = "28px"
_ACTION_ICON_SIZE = "18px"
_ACTION_GAP = "4px"
# The target of the close button in FlowDash's ChatInspector header, which
# Lumen's actions share a row with in Explore.
_HOST_ACTION_SIZE = "44px"

# The size, icon size and colour of FlowDash's own panel header buttons.
_ACTION_ICON_SX = {
    "color": "text.secondary",
    "width": _ACTION_SIZE,
    "height": _ACTION_SIZE,
    "p": 0,
    "flexShrink": 0,
}

# pmui's Dialog wraps its content inside a direct div child of MuiDialogContent-root
# that does not flex by default; stretching it lets the PDF viewer fill the 85vh paper.
_DIALOG_PDF_SX = {
    "& .MuiDialog-paper": {"height": "85vh"},
    "& .MuiDialogContent-root": {
        "display": "flex",
        "flexDirection": "column",
        "overflow": "hidden",
        "p": 2,
    },
    "& .MuiDialogContent-root > div": {
        "display": "flex",
        "flexDirection": "column",
        "flex": "1 1 auto",
        "minHeight": 0,
    },
}

_DIALOG_TEXT_SX = {
    "& .MuiDialogContent-root": {
        "display": "flex",
        "flexDirection": "column",
        "p": 2,
    },
}


_INSPECTOR_CLASS = "lumen-citation-inspector"
_BODY_CLASS = "lumen-citation-body"

# FlowDash's ChatInspector header only takes a plain-text title. While a citation
# is shown, the host header floats over the citation's own header row as a unit,
# keeping its native close button, and the title is kept only for screen readers.
_INSPECTOR_CSS = f"""
:host(.{_INSPECTOR_CLASS}) header {{
  position: absolute;
  top: 6px;
  right: 16px;
  z-index: 1;
  padding: 0;
  border-bottom: none;
}}
:host(.{_INSPECTOR_CLASS}) h2 {{
  position: absolute;
  width: 1px;
  height: 1px;
  overflow: hidden;
  clip-path: inset(50%);
}}
:host(.{_INSPECTOR_CLASS}) .body {{ padding-top: 8px; }}
"""


def track_citation_inspector(inspector) -> None:
    """Restyle the shared inspector only while its body is a citation.

    Other controls replace or close the host's content without telling the
    answer that opened it, so the class follows the body instead.
    """
    def sync(*_):
        cited = any(_BODY_CLASS in getattr(obj, "css_classes", ()) for obj in inspector.body.objects)
        classes = [c for c in inspector.css_classes if c != _INSPECTOR_CLASS]
        if cited:
            classes.append(_INSPECTOR_CLASS)
        if classes != inspector.css_classes:
            inspector.css_classes = classes

    inspector.stylesheets = list(dict.fromkeys([*inspector.stylesheets, _INSPECTOR_CSS]))
    inspector.body.param.watch(sync, "objects")
    sync()


def _icon_button(icon: str, label: str, **kwargs) -> pn.ui.IconButton:
    return pn.ui.IconButton(
        icon=icon,
        description=label,
        aria_label=label,
        size="small",
        icon_size=_ACTION_ICON_SIZE,
        margin=0,
        sx=_ACTION_ICON_SX,
        **kwargs,
    )


def _size_actions(header, actions, size: str, *, gap: str, reserve: bool) -> None:
    for action in actions:
        if isinstance(action, pn.ui.IconButton):
            action.sx = {**action.sx, "width": size, "height": size}
    styles = {k: v for k, v in header.styles.items() if k != "padding-right"}
    styles["min-height"] = size
    if reserve:
        styles["padding-right"] = f"calc({size} + {gap})"
    header.styles = styles
    header.sx = {**header.sx, "gap": gap}


def _short_location(citation) -> str:
    """Where a citation sits, without internal locators such as ``pptx:slide-2/shape-2``."""
    from ..documents.text import TextEvidence

    if not isinstance(citation, TextEvidence):
        return f"p. {citation.page}"
    if citation.headings:
        return " / ".join(citation.headings)
    if citation.position and ":" in citation.locator:
        return f"section {citation.position}"
    if citation.locator:
        return f"section {citation.locator}"
    return ""


def _inspector_meta(citation, document) -> str:
    """One short provenance line with no hashes or internal IDs."""
    from ..documents.text import TextEvidence

    parts = [document.title]
    if alias := (document.alias or "").strip():
        parts.append(alias)
    if location := _short_location(citation):
        parts.append(location)
    if isinstance(citation, TextEvidence):
        if citation.cell:
            parts.append(f"table cell, row {citation.cell.row + 1}, column {citation.cell.column + 1}")
    else:
        if citation.cell:
            parts.append(f"table cell, row {citation.cell.row + 1}, column {citation.cell.column + 1}")
        elif citation.figure:
            parts.append("figure")
        if citation.ocr_confidence is not None:
            parts.append("OCR, check the original")
    return " · ".join(parts)


def _inspector_tooltip(citation, document) -> str:
    """Full filename, collection and internal identifiers for the hover tooltip."""
    from ..documents.text import TextEvidence

    lines = [document.title]
    alias = (document.alias or "").strip()
    collection = document.collection
    if alias and collection:
        lines.append(f"Collection: {alias} ({collection})")
    elif collection:
        lines.append(f"Collection: {collection}")
    if isinstance(citation, TextEvidence):
        lines.append(citation.location)
    else:
        lines.append(f"Page {citation.page} · {citation.source_method}")
    if citation.cell:
        cell_ref = f"r{citation.cell.row + 1}:c{citation.cell.column + 1}"
        if citation.candidate_id:
            cell_ref = f"{citation.candidate_id}:{cell_ref}"
        lines.append(f"Cell: {cell_ref}")
    if document.document_id and document.version:
        lines.append(f"Document: {document.document_id} · Version: {document.version}")
    return "\n".join(lines)


def review_needed_view(
    targets: Sequence[t.Any], *, on_review: t.Callable[[t.Any], t.Any] | None = None,
) -> pn.ui.Column | None:
    """Render a review-needed notice. Only offers ``Review in Data`` to users with ``target.can_review``."""
    if not targets:
        return None
    items: list[t.Any] = []
    seen: set[tuple[str, str | None]] = set()
    for target in targets:
        key = (target.document_id, getattr(target, "candidate_id", None))
        if key in seen:
            continue
        seen.add(key)
        caption = f" ({target.caption})" if getattr(target, "caption", "") else ""
        can_review = bool(getattr(target, "can_review", False)) and callable(on_review)
        note = (
            f"Table in {target.title}{caption} has not been reviewed and published to Data yet, "
            "so totals and aggregates cannot be computed from it."
        )
        guidance = (
            "Open Data > Documents to review headers, types and cell coordinates, then publish."
            if can_review else
            "Ask a document manager to review and publish this table in Data before computing totals."
        )
        controls: list[t.Any] = [
            pn.ui.Typography("Table review required", variant="subtitle2", margin=0),
            text_typography(note, variant="body2", margin=0),
            text_typography(guidance, variant="caption", margin=0, sx={"color": "text.secondary"}),
        ]
        if can_review:
            btn = pn.ui.Button(
                label="Review in Data", icon="rate_review", size="small", variant="contained", color="primary",
                margin=(4, 0, 0, 0), css_classes=["lumen-review-in-data-btn"],
            )
            btn.on_click(lambda _e, item=target: on_review(item))
            controls.append(btn)
        items.append(pn.ui.Paper(
            *controls, variant="outlined", sizing_mode="stretch_width", margin=0,
            sx={"p": 1.5, "gap": 0.5, "borderColor": "info.main"},
            css_classes=["lumen-review-needed-notice"],
        ))
    return pn.ui.Column(*items, sizing_mode="stretch_width", margin=0, sx={"gap": 1})


def sql_provenance_lines(prov: t.Any) -> list[str]:
    """Human-readable provenance lines tying a SQL result to its node and contributing tables/versions."""
    lines = [f"SQL node: {prov.node}"]
    sources = getattr(prov, "sources", ()) or ()
    for src in sources:
        if isinstance(src, Mapping):
            ref, table = src.get("ref", ""), src.get("table", "")
            doc_id, title, version = src.get("document_id"), src.get("title"), src.get("version")
        else:
            ref, table = src.ref, src.table
            doc_id, title, version = src.document_id, src.title, src.version
        if doc_id:
            who = title or doc_id[:8]
            ver = f" · v{version[:8]}" if version else ""
            lines.append(f"Source table: {table} (published from {who}{ver}, ref {ref})")
        else:
            lines.append(f"Source table: {ref}.{table}" if ref else f"Source table: {table}")
    return lines


def sql_result_view(
    sql_results: Sequence[t.Any],
    *,
    ops: t.Any = None,
    placed_views: Sequence[str] = (),
    on_open_table: t.Callable[[str, str], t.Any] | None = None,
) -> pn.ui.Column | None:
    """Render placed SQL-backed views (charts/tables/KPIs) and explicit SQL provenance cards."""
    if not sql_results:
        return None
    cards: list[t.Any] = []
    # Always show a provenance card distinguishing computed SQL from quoted document cells.
    for prov in sql_results:
        lines = sql_provenance_lines(prov)
        header_items: list[t.Any] = [
            pn.ui.Chip(label="Computed by SQL", size="small", color="primary", variant="outlined", margin=0),
            text_typography(f"Node: {prov.node}", variant="subtitle2", margin=0),
            pn.ui.HSpacer(),
        ]
        if callable(on_open_table):
            for src in getattr(prov, "sources", ()) or ():
                ref = src["ref"] if isinstance(src, Mapping) else src.ref
                table = src["table"] if isinstance(src, Mapping) else src.table
                if ref and table:
                    btn = pn.ui.Button(
                        label=f"Open {table} in Data", icon="table_view", size="small", variant="text", margin=0,
                    )
                    btn.on_click(lambda _e, r=ref, tbl=table: on_open_table(r, tbl))
                    header_items.append(btn)
        header = pn.ui.FlexBox(*header_items, sizing_mode="stretch_width", margin=0, sx={"alignItems": "center", "gap": 1})
        body: list[t.Any] = [
            header,
            *(text_typography(line, variant="caption", margin=0, sx={"color": "text.secondary"}) for line in lines[1:]),
        ]
        if ops is not None and not placed_views:
            try:
                from ..agent import _graph

                frame = _graph.output(ops, prov.node, "data")
            except Exception:
                frame = None
            if frame is not None and len(frame) > 0:
                body.append(pn.ui.DataFrame(frame.head(20), sizing_mode="stretch_width", max_height=180, margin=(4, 0, 0, 0)))
        if prov.sql:
            sql_block = pn.ui.Typography(code_block(prov.sql), variant="body2", margin=0, sizing_mode="stretch_width")
            body.append(pn.ui.Accordion(
                ("SQL query", sql_block), active=[], title_variant="caption", elevation=0,
                sizing_mode="stretch_width", margin=0,
            ))
        cards.append(pn.ui.Paper(
            *body, variant="outlined", sizing_mode="stretch_width", margin=0,
            sx={"p": 1, "gap": 0.5}, css_classes=["lumen-sql-provenance-card"],
        ))
    # Render any placed views (chart, table, KPI) from the session-local ops canvas.
    if ops is not None:
        for view_name in placed_views:
            try:
                iid = ops.instance_id(view_name)
                comp = ops.editor.node_component(iid)
                rendered = comp.view() if hasattr(comp, "view") else comp.__panel__()
            except Exception:
                continue
            if rendered is not None:
                cards.append(pn.ui.Paper(
                    pn.ui.Column(rendered, sizing_mode="stretch_width", min_height=280, height=280, margin=0),
                    variant="outlined", sizing_mode="stretch_width", margin=0,
                    sx={"p": 1}, css_classes=["lumen-sql-result-view"],
                ))
    return pn.ui.Column(*cards, sizing_mode="stretch_width", margin=0, sx={"gap": 1})


def _label_from(entry: t.Any) -> str | None:
    """The label a catalog column entry gives: its ``label``, or its description when that is a short phrase."""
    if isinstance(entry, str):
        entry = {"description": entry}
    if not isinstance(entry, Mapping):
        return None
    if isinstance(label := entry.get("label"), str) and label.strip():
        return label.strip()
    description = entry.get("description")
    if not isinstance(description, str) or not (text := description.strip()):
        return None
    if _SENTENCE_END.search(text.rstrip(".")) or ";" in text:
        return None
    text = text.rstrip(".").strip()
    if len(text) > LABEL_CHARS or len(text.split()) > LABEL_WORDS:
        return None
    return text[:1].upper() + text[1:]


def _column_entries(source: t.Any, skip: t.Collection[str] = ()) -> t.Iterator[tuple[str, t.Any]]:
    """
    Each described column of ``source`` with its catalog entry, leaving out
    the tables in ``skip``. A column the set descriptions describe is not
    given again from the source's metadata: an admin's entry replaces the
    source's whole entry, not field by field as ``Source._apply_descriptions``
    merges them, as a ``label`` kept from the metadata would win over the
    admin's new description.
    """
    skipped = {str(table).lower() for table in skip}
    seen: set[tuple[str, str]] = set()
    for attr in ("descriptions", "metadata"):
        tables = getattr(source, attr, None) or {}
        if not isinstance(tables, Mapping):
            continue
        for name, table in tables.items():
            if (table_key := str(name).lower()) in skipped:
                continue
            columns = table.get("columns") if isinstance(table, Mapping) else None
            if not isinstance(columns, Mapping):
                continue
            for column, entry in columns.items():
                if (key := (table_key, str(column))) not in seen:
                    seen.add(key)
                    yield column, entry


def column_labels(context: Mapping[str, t.Any] | None, identity: t.Any = None) -> dict[str, str]:
    """
    The labels of the columns of the tables the session whose editor
    context is ``context`` may access and the catalog leaves on, by column
    name. A column described differently in two tables gets none, as its
    label would be a guess.
    """
    from .access import authorized_sources, restricted_tables
    from .catalog import hidden_tables

    kwargs = {} if identity is None else {"identity": identity}
    found: dict[str, str | None] = {}
    for source in authorized_sources(context, **kwargs).values():
        skip = restricted_tables(source, context, **kwargs) | hidden_tables(source, context)
        for column, entry in _column_entries(source, skip):
            if (label := _label_from(entry)) is not None:
                found[column] = label if found.get(column, label) == label else None
    return {column: label for column, label in found.items() if label is not None}


def column_label(context: Mapping[str, t.Any] | None, column: str) -> str | None:
    """The label of ``column`` from the catalog's descriptions, or None to keep panel-flowdash's."""
    try:
        return column_labels(context).get(str(column))
    except Exception as exc:
        logger.debug("Could not label the column %r: %s", column, exc)
        return None


class _Labeller:
    """
    Labels the columns of the answers in ``context``'s chats from the labels
    read once per ``LABELS_TTL`` seconds, so a card's table reads the catalog
    once rather than once per column.
    """

    def __init__(self, context: Mapping[str, t.Any]):
        self.context = context
        self._labels: dict[str, str] = {}
        self._read = -LABELS_TTL

    def __call__(self, column: str) -> str | None:
        if (now := time.monotonic()) - self._read >= LABELS_TTL:
            try:
                self._labels = column_labels(self.context)
            except Exception as exc:
                logger.debug("Could not label the columns: %s", exc)
                self._labels = {}
            self._read = now
        return self._labels.get(str(column))


def attach_answers(app: t.Any) -> None:
    """Give ``app``'s views and chats Lumen's column labels, and its notices a way to open a table in Data."""
    editor = getattr(app, "editor", None)
    context = getattr(editor, "context", None)
    if not isinstance(context, Mapping):
        return
    if "column_labels" in editor.param and editor.column_labels is None:
        editor.column_labels = _Labeller(context)
    feed = getattr(editor, "explore_feed", None)
    if feed is not None and callable(navigate := getattr(app, "navigate", None)):
        feed.page_actions.setdefault("navigate", navigate)


_CHIP_CSS = """
:host { display: inline-block; vertical-align: baseline; max-width: 100%; }
button {
  --c: var(--mui-palette-primary-main, #1976d2);
  --on: var(--mui-palette-primary-contrastText, #fff);
  --fg: color-mix(in srgb, var(--c) 55%, var(--mui-palette-text-primary, #000));
  position: relative; display: inline-flex; align-items: center; justify-content: center; gap: 2px;
  box-sizing: border-box; min-width: 18px; height: 18px; padding: 0 4px; margin: 0;
  border: 1px solid transparent; border-radius: 999px; cursor: pointer; vertical-align: baseline;
  background: color-mix(in srgb, var(--c) 18%, transparent); color: var(--fg);
  font-family: inherit; font-size: 0.6875rem; font-weight: 600; line-height: 1; font-variant-numeric: tabular-nums;
}
button:hover { border-color: var(--c); }
button:focus-visible { outline: 2px solid var(--c); outline-offset: 1px; }
button.active { background: var(--c); color: var(--on); }
button.failed { --c: var(--mui-palette-error-main, #d32f2f); --on: var(--mui-palette-error-contrastText, #fff); }
button svg { width: 11px; height: 11px; flex: none; }
button:not(.pill).pending::after, button.pill.pending .n::after {
  content: ""; position: absolute; inset: -3px; border-radius: 999px;
  border: 2px solid var(--c); border-right-color: transparent; animation: spin .8s linear infinite;
}
@keyframes spin { to { transform: rotate(360deg); } }
@media (prefers-reduced-motion: reduce) { button:not(.pill).pending::after, button.pill.pending .n::after { animation: none; border-right-color: var(--c); } }
@media (pointer: coarse) {
  button { min-width: 22px; height: 22px; font-size: 0.75rem; }
  button::before { content: ""; position: absolute; inset: -11px; }
}
button.pill {
  max-width: 100%; height: 26px; padding: 0 8px 0 4px; gap: 4px;
  border-color: var(--mui-palette-divider, #0000001f); background: transparent;
  color: var(--mui-palette-text-primary, inherit); font-size: 0.8125rem; font-weight: 400;
}
button.pill:hover { border-color: var(--c); }
button.pill .n {
  position: relative; display: inline-flex; align-items: center; justify-content: center; min-width: 18px; height: 18px;
  padding: 0 4px; box-sizing: border-box; border-radius: 999px; font-size: 0.6875rem; font-weight: 600;
  background: color-mix(in srgb, var(--c) 18%, transparent); color: var(--fg);
}
button.pill.active { background: color-mix(in srgb, var(--c) 10%, transparent); border-color: var(--c); color: inherit; }
button.pill.active .n { background: var(--c); color: var(--on); }
button.pill.failed { border-color: color-mix(in srgb, var(--c) 45%, transparent); }
button.pill .t { overflow: hidden; white-space: nowrap; text-overflow: ellipsis; min-width: 0; }
@media (pointer: coarse) { button.pill { height: 32px; } button.pill::before { inset: -6px 0; } }
"""


class CitationBadge(JSComponent):
    """The browser can request only the citation bound to this button."""

    active = param.Boolean(default=False, doc="""Whether this citation is open in the inspector.""")

    failed = param.Boolean(default=False, doc="""Whether its page could not be loaded.""")

    label = param.String(default="", doc="""Source name shown next to the number, making this a pill.""")

    number = param.Integer(bounds=(1, None), default=1, doc="""One-based citation number.""")

    _stylesheets = [_CHIP_CSS]

    _esm = """
    const ICON = '<svg viewBox="0 0 24 24" aria-hidden="true"><path fill="currentColor" d="M11 15h2v2h-2zm0-8h2v6h-2zm1-5a10 10 0 1 0 0 20 10 10 0 0 0 0-20m0 18a8 8 0 1 1 0-16 8 8 0 0 1 0 16"/></svg>'
    const CARD = `position:fixed;inset:auto;margin:0;padding:12px 16px;box-sizing:border-box;
      border:1px solid var(--mui-palette-divider,#8885);border-radius:12px;
      background:var(--mui-palette-background-paper,Canvas);color:var(--mui-palette-text-primary,CanvasText);
      box-shadow:0 6px 24px #0003;font-family:inherit;font-size:0.875rem;line-height:1.45;
      width:max-content;max-width:min(360px,calc(100vw - 24px));max-height:45vh;overflow:auto;overflow-wrap:anywhere`

    export function render({model, el}) {
      const button = document.createElement('button')
      button.type = 'button'
      const tip = document.createElement('div')
      tip.popover = 'manual'
      tip.id = 'passage'
      tip.role = 'tooltip'
      tip.style.cssText = CARD
      el.append(button, tip)
      let pending = false
      function draw() {
        button.replaceChildren()
        if (model.label) {
          const n = document.createElement('span')
          n.className = 'n'
          n.textContent = model.number
          if (model.failed) n.insertAdjacentHTML('afterbegin', ICON)
          const t = document.createElement('span')
          t.className = 't'
          t.textContent = model.label
          button.append(n, t)
          button.ariaLabel = `Open source ${model.number}: ${model.label}`
        } else {
          if (model.failed) button.insertAdjacentHTML('afterbegin', ICON)
          button.append(String(model.number))
          button.ariaLabel = `Inspect source ${model.number}`
        }
        button.className = [model.label && 'pill', model.active && 'active', model.failed && 'failed',
                            pending && 'pending'].filter(Boolean).join(' ')
        if (model.active) button.setAttribute('aria-current', 'true')
        else button.removeAttribute('aria-current')
      }
      function settle() { pending = false; draw() }
      model.on(['active', 'failed', 'label', 'number'], settle)
      draw()
      let request = 0
      let timer = null
      function hide() {
        request++
        clearTimeout(timer)
        if (tip.hidePopover && tip.matches(':popover-open')) tip.hidePopover()
        tip.replaceChildren()
        button.removeAttribute('aria-describedby')
      }
      function preview(delay) {
        if (!tip.showPopover) return
        document.dispatchEvent(new CustomEvent('lumen-citation-card', {detail: tip}))
        hide()
        const id = request
        timer = setTimeout(() => {
          if (id === request) model.send_event('preview', new CustomEvent('preview', {detail: request}))
        }, delay)
      }
      function line(text, css) {
        const div = document.createElement('div')
        div.textContent = text
        div.style.cssText = css
        return div
      }
      model.on('msg:custom', data => {
        if (data.settled) { settle(); return }
        if (data.request !== request || !button.isConnected) return
        const head = document.createElement('div')
        head.style.cssText = 'margin-bottom:8px'
        const title = document.createElement('strong')
        title.textContent = data.title
        title.style.fontWeight = '600'
        const meta = document.createElement('span')
        meta.textContent = data.meta
        meta.style.color = 'var(--mui-palette-text-secondary,GrayText)'
        head.append(title, meta)
        const quote = line(data.quote, `white-space:pre-wrap;padding-left:12px;
          border-left:3px solid var(--mui-palette-primary-main,#1976d2)`)
        const hint = model.failed ? "Couldn't load the page. Click to try again." : 'Click to open the source'
        const foot = line(hint, `margin-top:8px;font-size:0.75rem;color:${model.failed ?
          'var(--mui-palette-error-main,#d32f2f)' : 'var(--mui-palette-text-secondary,GrayText)'}`)
        tip.replaceChildren(head, quote, foot)
        tip.showPopover()
        const box = button.getBoundingClientRect()
        const width = tip.offsetWidth, height = tip.offsetHeight
        tip.style.left = `${Math.max(12, Math.min(box.left + box.width / 2 - width / 2, innerWidth - width - 12))}px`
        tip.style.top = `${box.top > height + 16 ? box.top - height - 8 : box.bottom + 8}px`
        button.setAttribute('aria-describedby', tip.id)
      })
      button.onpointerenter = e => { if (e.pointerType === 'mouse') preview(250) }
      button.onfocus = () => {
        if (matchMedia('(hover: hover)').matches || button.matches(':focus-visible')) preview(0)
      }
      button.onpointerleave = button.onblur = hide
      button.onkeydown = e => { if (e.key === 'Escape') hide() }
      button.onclick = () => {
        hide()
        if (!model.active || model.failed) { pending = true; draw() }
        model.send_event('inspect', new CustomEvent('inspect'))
      }
      const others = e => { if (e.detail !== tip) hide() }
      document.addEventListener('lumen-citation-card', others)
      model.on('remove', () => { hide(); document.removeEventListener('lumen-citation-card', others) })
    }
    """


class CitationText(JSComponent):
    """Literal answer lines, each cited line ending in its chip."""

    chips = Children(doc="""Citation chips in the order the lines cite them.""")

    lines = param.List(doc="""Pairs of literal text and the index of its chip, or None.""")

    _stylesheets = ["""
    :host { display: block; width: 100%; }
    p { margin: 0 0 .75em; font: inherit; color: inherit; white-space: pre-wrap; overflow-wrap: anywhere; }
    p:last-child { margin-bottom: 0; }
    """]

    _esm = """
    export function render({model, el}) {
      const chips = model.get_child('chips')
      for (const [text, index] of model.lines) {
        const p = document.createElement('p')
        p.textContent = text
        if (index !== null && chips[index]) p.append('\\u00a0', chips[index])
        el.append(p)
      }
    }
    """


@dataclass(frozen=True, repr=False)
class PassageMention:
    """The chip itself is the handle. No locator or passage enters editable text."""

    chat_id: str
    model_id: str
    revision: int
    citation: t.Any
    viewport: dict
    chip: pn.ui.Chip


class ComparisonTable(JSComponent):
    """Render a snapshot of one answer. Build a new table if rows or headings change."""

    badges = Children(doc="""Citation controls in row order.""")

    headings = param.List(doc="""Literal topic labels.""")

    rows = param.List(doc="""Report titles and verified text or status for each topic.""")

    _esm = """
    export function render({model, el}) {
      const badges = model.get_child('badges')
      const style = document.createElement('style')
      style.textContent = `
        .reports {max-width:100%; overflow-x:auto; container-type:inline-size}
        table {width:100%; border-spacing:0; color:inherit; font:inherit}
        th,td {text-align:left; vertical-align:top; padding:.75rem; min-width:8rem;
          border-bottom:1px solid var(--mui-palette-divider,#8885); overflow-wrap:anywhere}
        th {font-weight:600; background:var(--mui-palette-background-paper,Canvas)}
        th:first-child {position:sticky; left:0; z-index:1; min-width:6rem; max-width:12rem}
        td div {display:flex; align-items:center; gap:.5rem}
        td span {white-space:pre-wrap; font-variant-numeric:tabular-nums}
        .missing {font-style:italic; color:var(--mui-palette-text-secondary,inherit)}
        @container (max-width:32rem) {
          th,td {padding:.5rem; min-width:7rem}
          th:first-child {min-width:5rem; max-width:6rem}
        }
      `
      const region = document.createElement('div')
      region.className = 'reports'
      region.role = 'region'
      region.ariaLabel = 'Compare reports'
      region.tabIndex = 0
      const table = document.createElement('table')
      table.ariaLabel = 'Document comparison'
      const header = (row, label, scope) => {
        const th = document.createElement('th')
        th.scope = scope
        th.textContent = label
        row.append(th)
      }
      const head = table.createTHead().insertRow()
      for (const label of ['Report', ...model.headings]) header(head, label, 'col')
      const body = table.createTBody()
      for (const [title, cells] of model.rows) {
        const row = body.insertRow()
        header(row, title, 'row')
        for (const [value, number] of cells) {
          const box = document.createElement('div')
          const text = document.createElement('span')
          text.textContent = value
          box.append(text)
          if (number) box.append(badges[number - 1])
          else text.className = 'missing'
          row.insertCell().append(box)
        }
      }
      region.append(table)
      el.append(style, region)
    }
    """


class CitationAnswer:
    """One verified private turn. No file handles or browser-provided locators."""

    def __init__(self, selection, citations):
        from .doc_viewer_pane import SourcePreview

        self.selection = selection
        self.citations = tuple(citations)
        self.feed = selection.chat.app.editor.explore_feed
        chat = self.feed.chat if selection.run.surface == "explore" else selection.chat.app.agent_session.drawer.chat
        self.composer = chat.feed.active_widget
        self.choice = pn.ui.Column(sizing_mode='stretch_width', min_width=0, margin=0, visible=False)
        choose = self._selected if selection.run.surface == 'explore' and selection.chat.attachments else None
        self.preview = SourcePreview(
            self._pdf_failed,
            self._page_changed,
            text_selected=choose,
            ocr_requested=self._ocr_requested,
            fill_height=True,
            hide_quote_with_pdf=True,
        )
        self.body = pn.ui.Column(
            sizing_mode="stretch_width", min_width=0, min_height=0, margin=0, sx={"gap": 1}, css_classes=[_BODY_CLASS],
        )
        self.dialog = None
        self.view = pn.ui.Column(sizing_mode="stretch_width", min_width=0)
        self.closed = False
        self._chips = []
        self._host_watcher = None

    def _badge(self, number, label=""):
        badge = CitationBadge(number=number, label=label, margin=0)
        badge.on_event("preview", partial(self._preview, number, badge))
        badge.on_event("inspect", partial(self.open, number, badge=badge))
        self._chips.append(badge)
        return badge

    def _mark(self, number=None):
        """Fill the chips of the citation open in the inspector."""
        for chip in self._chips:
            chip.active = chip.number == number

    def _lines(self, output):
        lines, chips = [], []
        for line in output.splitlines():
            if not line.strip():
                continue
            match = _NUMBERED.fullmatch(line)
            if not match or int(match[2]) > len(self.citations):
                lines.append([line, None])
                continue
            lines.append([match[1].rstrip() + match[3], len(chips)])
            chips.append(self._badge(int(match[2])))
        self.view.append(CitationText(lines=lines, chips=chips, sizing_mode="stretch_width", margin=(4, 8)))

    def render(self, output, comparison=None):
        if comparison:
            self.view.append(ComparisonTable(
                headings=comparison.topics,
                rows=[
                    [title, [[cell.text, cell.number] for cell in row]]
                    for title, row in zip(comparison.documents.values(), comparison.rows, strict=True)
                ],
                badges=[self._badge(i) for i in range(1, len(self.citations) + 1)],
                sizing_mode="stretch_width", min_width=0, margin=0,
            ))
        else:
            self._lines(output)
        mention = self.selection.mention
        if mention and mention.citation not in self.citations:
            self.citations += (mention.citation,)
        if not self.citations:
            return
        pills = []
        for number, citation in enumerate(self.citations, 1):
            label = " · ".join(filter(None, (citation.title, _short_location(citation))))
            pills.append(self._badge(number, label))
        if mention:
            number = self.citations.index(mention.citation) + 1
            back = pn.ui.Button(label='Return to selected passage', icon='format_quote', size='small', variant='text')
            back.on_click(partial(self.open, number))
            self.view.append(back)
        self.view.append(pn.ui.FlexBox(
            text_typography("Sources", variant="body2", color="text.secondary", margin=0),
            *pills,
            sizing_mode="stretch_width", min_width=0, margin=(4, 8),
            css_classes=["lumen-citation-sources"],
            sx={"alignItems": "center", "gap": 1, "flexWrap": "wrap", "minWidth": 0},
        ))

    def _authorize(self, number, deferred=False):
        from ..documents import DocumentError

        selection = self.selection
        if self.closed or not selection.active():
            return None
        citation = self.citations[number - 1]
        for doc in selection.current_files():
            if (doc.document_id, doc.title, doc.version) != (citation.document_id, citation.title, citation.version):
                continue
            try:
                selection.chat.session._store.resolve(
                    doc.document_id, version=doc.version, extraction_id=citation.extraction_id, assistant=True,
                )
            except (DocumentError, sqlite3.Error):
                break
            return citation, doc
        self._fail_closed(deferred)
        return None

    def _fail_closed(self, deferred):
        if deferred:
            # The OCR request coroutine runs without the document lock, so tear the
            # inspector down in a locked, scheduled update rather than from there.
            def apply():
                if not self.closed:
                    self.unavailable()

            pn.state.execute(apply, schedule=True)
        else:
            self.unavailable()

    def _page_changed(self, page):
        from .doc_viewer_pane import plain_text

        if self.choice.visible:
            self.choice[:] = [plain_text('Select a passage on this page.')]

    async def _ocr_requested(self, number, reader, page_num, generation):
        from ..documents import DocumentError
        from ..documents.index import PassageIndex
        from ..documents.models import Page
        from ..documents.text import TextEvidence
        from .doc_viewer_pane import ocr_layer_words

        source = self._authorize(number, deferred=True)
        if not source:
            return None
        citation, doc = source
        if isinstance(citation, TextEvidence) or not doc.indexed:
            return []
        store = self.selection.chat.session._store

        def read():
            return PassageIndex(store).read(doc.document_id, page_num)

        try:
            page = await asyncio.to_thread(read)
        except (DocumentError, sqlite3.Error) as exc:
            if self.preview._reader is not reader or reader.document_generation != generation:
                return None
            if isinstance(exc, DocumentError) and exc.code == 'invalid_page':
                return []
            self._authorize(number, deferred=True)
            return None
        if (self.preview._reader is not reader or
                reader.document_generation != generation or
                reader.page != page_num):
            return None
        current = self._authorize(number, deferred=True)
        if not current:
            return None
        cur_citation, cur_doc = current
        if (not isinstance(page, Page) or
                page.document_id != cur_doc.document_id or
                page.version != cur_doc.version or
                page.extraction_id != cur_citation.extraction_id or
                page.page != page_num):
            self._fail_closed(True)
            return None
        return ocr_layer_words(page)

    def _selected(self, number, reader, detail):
        from ..agent.citations import Citation
        from ..documents import DocumentError
        from ..documents.index import PassageIndex
        from ..documents.models import Page
        from ..documents.text import TextEvidence
        from .doc_viewer_pane import _chip_text, plain_text, selected_anchor

        if not (source := self._authorize(number)):
            return
        retry = 'Select a short, distinct line again on the current page.'
        self.choice.visible = True
        citation, doc = source
        page = anchor = None
        if (isinstance(detail, dict) and detail.get('page') == reader.page and
                1 <= reader.page <= 2**31 - 1 and not isinstance(citation, TextEvidence)):
            try:
                page = PassageIndex(self.selection.chat.session._store).read(doc.document_id, reader.page)
            except (DocumentError, sqlite3.Error):  # cleanup: ignore[silent-except] Keep the request for a new selection.
                page = None
            if (isinstance(page, Page) and page.version == doc.version and
                    page.extraction_id == citation.extraction_id):
                anchor = selected_anchor(page, detail)
        if anchor is None:
            self.choice[:] = [plain_text(retry)]
            return
        selected = Citation.from_anchor(anchor, doc.title)
        generation = getattr(reader, 'document_generation', None)
        ask = pn.ui.Button(label='Ask about selection', icon='format_quote', size='small', variant='outlined')
        summary = [plain_text(f'Page {page.page} · “{selected.quote}”')]
        if selected.ocr_confidence is not None:
            summary.append(plain_text(selected.source_method))
        self.choice[:] = [*summary, ask]

        def confirm(event):
            if (ask not in self.choice.objects or self.preview._reader is not reader or
                    reader.page != selected.page or
                    getattr(reader, 'document_generation', None) != generation or
                    not (current := self._authorize(number))):
                return
            cur_citation, cur_doc = current
            try:
                live_page = PassageIndex(self.selection.chat.session._store).read(cur_doc.document_id, selected.page)
            except (DocumentError, sqlite3.Error):
                if self._authorize(number):
                    self.choice[:] = [plain_text(retry)]
                return
            if (not isinstance(live_page, Page) or
                    live_page.version != cur_doc.version or
                    live_page.extraction_id != cur_citation.extraction_id or
                    (resolved := selected.resolve_on(live_page)) is None):
                self.choice[:] = [plain_text(retry)]
                return
            short = _chip_text(resolved.quote, 32)
            chip = pn.ui.Chip(label=f'p. {resolved.page} · {short}', description='Remove selected passage',
                              icon='close', size='small', margin=0, color='primary')
            viewport = dict(zoom=reader.zoom, rotation=reader.rotation)
            run = self.selection.run
            mention = PassageMention(run.chat_id, run.model_id, cur_doc.revision, resolved, viewport, chip)
            if self.selection.chat.attachments.confirm(self.selection, mention):
                self.choice[:] = [plain_text('Passage added. Type your question in the chat.')]
            else:
                self.choice[:] = [plain_text('Select the passage again in the current chat.')]

        ask.on_click(confirm)

    def _pdf_failed(self, number, denied):
        if not self._authorize(number):
            return
        if denied:
            self.unavailable()
        else:
            for chip in self._chips:
                if chip.number == number:
                    chip.failed = True
            self.preview.fallback()
            self.body.sizing_mode = "stretch_width"
            if self.dialog is not None and self.dialog.open:
                self.dialog.sx = _DIALOG_TEXT_SX

    def _preview(self, number, badge, event):
        request = event.data.get("detail")
        if type(request) is int and (source := self._authorize(number)):
            citation, doc = source
            badge._send_msg({
                "request": request,
                "title": doc.title,
                "meta": _inspector_meta(citation, doc).removeprefix(doc.title),
                "quote": citation.quote,
            })

    def _action_buttons(self, number):
        buttons = []
        if len(self.citations) > 1:
            for delta, icon, label in (
                (-1, "chevron_left", "Previous source"),
                (1, "chevron_right", "Next source"),
            ):
                enabled = 1 <= number + delta <= len(self.citations)
                button = _icon_button(icon, label, disabled=not enabled)
                if enabled:
                    button.on_click(partial(self.open, number + delta))
                buttons.append(button)
        data = _icon_button("open_in_new", "Open in Data")
        data.on_click(partial(self._data, number))
        buttons.append(data)
        return buttons

    def open(self, number, event, badge=None):
        try:
            self._open(number)
        finally:
            # Clicks that change nothing (a stale or unauthorized one) must still stop the spinner.
            if badge is not None and not self.closed:
                badge._send_msg({"settled": True})

    @pn.io.hold()
    def _open(self, number):
        from ..documents import DocumentError
        from ..documents.text import TextEvidence

        if not (source := self._authorize(number)):
            return
        citation, doc = source
        try:
            if isinstance(citation, TextEvidence):
                pdf = page = None
            else:
                pdf = self.selection.chat.session.viewer_source(doc.document_id, doc.version)
                page = citation.page
        except (DocumentError, sqlite3.Error):
            return self.unavailable()
        self.choice.clear()
        self.choice.visible = False
        if any(chip.failed for chip in self._chips if chip.number == number):
            # fallback() keeps the failed key so library refreshes don't retry; a click should.
            self.preview.clear()
        for chip in self._chips:
            if chip.number == number:
                chip.failed = False
        self._mark(number)
        mention = self.selection.mention
        viewport = mention.viewport if mention and mention.citation == citation else None
        self.preview.show(
            citation.quote, pdf, page, citation, number, viewport,
            extraction_id=None if isinstance(citation, TextEvidence) else citation.extraction_id,
        )
        showing_pdf = self.preview.showing_pdf
        self.body.sizing_mode = "stretch_both" if showing_pdf else "stretch_width"
        choice = [self.choice] if showing_pdf and self.preview._text_selected else []
        meta_line = text_typography(
            _inspector_meta(citation, doc),
            variant="body2",
            color="text.secondary",
            margin=0,
            min_width=0,
            sizing_mode="stretch_width",
            css_classes=["lumen-citation-meta-line"],
            styles={"flex": "1 1 0%", "min-width": "0", "width": "100%", "overflow": "hidden"},
            sx={
                "display": "block",
                "whiteSpace": "nowrap",
                "overflow": "hidden",
                "textOverflow": "ellipsis",
                "minWidth": 0,
                "width": "100%",
                # Key differs from "& p" because pmui's Typography appends its own "& p" after sx.
                "& > p": {
                    "m": 0,
                    "whiteSpace": "nowrap",
                    "overflow": "hidden",
                    "textOverflow": "ellipsis",
                },
            },
        )
        meta = pn.ui.Tooltip(
            meta_line,
            title=_inspector_tooltip(citation, doc),
            placement="bottom-start",
            sizing_mode="stretch_width",
            min_width=0,
            margin=0,
            align="center",
            css_classes=["lumen-citation-meta"],
            stylesheets=[":host { min-width: 0; overflow: hidden; } .MuiBox-root { min-width: 0; overflow: hidden; }"],
            sx={"& .MuiTooltip-tooltip": {"whiteSpace": "pre-line"}},
            styles={"flex": "1 1 0%", "min-width": "0", "overflow": "hidden"},
        )
        label = _inspector_meta(citation, doc)
        actions = self._action_buttons(number)
        if len(self.citations) > 1:
            actions.insert(0, text_typography(
                f"{number} of {len(self.citations)}",
                variant="body2",
                color="text.secondary",
                margin=(0, 4),
                align="center",
                css_classes=["lumen-citation-position"],
                styles={"flex": "0 0 auto", "white-space": "nowrap"},
            ))
        header = pn.ui.Row(
            meta,
            *actions,
            sizing_mode="stretch_width",
            min_width=0,
            margin=0,
            css_classes=["lumen-citation-header"],
            sx={"alignItems": "center", "gap": _ACTION_GAP, "flexWrap": "nowrap"},
            styles={"min-height": _ACTION_SIZE},
        )
        inspector = self.feed.inspector
        if self.selection.run.surface == "explore" and inspector is not None and self.feed.shown:
            # The host's plain-text title would add a row of its own, so its native
            # close button floats into this header row instead and the title stays
            # as the inspector's accessible name. The actions take the close
            # button's target size so all of the row's icons share one pitch.
            _size_actions(header, actions, _HOST_ACTION_SIZE, gap="0px", reserve=True)
            self.body[:] = [header, *choice, self.preview.layout]
            self.feed.open_inspector(self.body, title=label)
            if self.body in inspector.body.objects:
                if self._host_watcher is None:
                    self._host_watcher = inspector.body.param.watch(self._host_changed, "objects")
                return
            _size_actions(header, actions, _ACTION_SIZE, gap=_ACTION_GAP, reserve=False)
        # The host split belongs to Explore, not the dashboard's drawer.
        close = _icon_button("close", "Close")
        close.on_click(lambda _: self.close())
        header.append(close)
        self.body[:] = [header, *choice, self.preview.layout]
        if self.dialog is None:
            self.dialog = pn.ui.Dialog(
                self.body,
                show_close_button=False,
                close_on_escape=True,
                initial_focus="paper",
                width_option="md",
                sizing_mode="stretch_both",
                margin=0,
            )
            self.dialog.param.watch(self._dialog_changed, "open")
            self.view.append(self.dialog)
        self.dialog.param.update(
            title="",
            label=label,
            sx=_DIALOG_PDF_SX if showing_pdf else _DIALOG_TEXT_SX,
            open=True,
        )

    def _host_changed(self, event):
        if self.body in event.old and self.body not in event.new:
            self._mark()
            self.choice.clear()
            self.choice.visible = False
            self.preview.clear()
            self.body.clear()

    def _dialog_changed(self, event):
        if not event.new:
            self._mark()
            self.choice.clear()
            self.choice.visible = False
            self.preview.clear()
            self.body.clear()

    def _data(self, number, event):
        if source := self._authorize(number):
            citation, doc = source
            chat = self.selection.chat
            chat.session.set_source_target(citation, number, doc.revision)
            self.close()
            chat.app.navigate(f"/data/documents/{doc.document_id}/{doc.version}")

    def close(self):
        self._mark()
        self.choice.clear()
        self.choice.visible = False
        self.preview.clear()
        self.body.clear()
        if self.dialog is not None:
            self.dialog.open = False
        if self.feed.inspector is not None and self.body in self.feed.inspector.body.objects:
            self.feed.close_inspector()

    def dispose(self, *, clear_draft=True):
        if self.closed:
            return
        self.closed = True
        if clear_draft:
            attachments = self.selection.chat.attachments
            if (attachments is not None and attachments.mention is not None and
                    attachments.mention.chat_id == self.selection.run.chat_id):
                attachments._discard(attachments.mention)
            if self.selection.chat.session is not None:
                with edit_readonly(self.composer):
                    self.composer.value_input = ""
        self.close()
        if self._host_watcher is not None and self.feed.inspector is not None:
            self.feed.inspector.body.param.unwatch(self._host_watcher)
            self._host_watcher = None
        self.view.clear()

    def unavailable(self):
        from .doc_viewer_pane import plain_text

        if self.selection.restored:
            self.selection.chat.hide_history()
            return
        self.dispose()
        self.selection.chat.previous = None
        self.view.append(plain_text("Source unavailable. Check your access and ask again."))
