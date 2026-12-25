"""Review extracted document table candidates beside the source and publish to Data."""

from __future__ import annotations

import asyncio
import sqlite3

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from functools import partial
from typing import Any
from urllib.parse import quote

import panel as pn

from panel_flowdash.ui.text import escape_markdown

from ..documents import DocumentError
from ..documents.coords import Quad
from ..documents.models import TableCandidate, TableCell
from ..documents.publications import Publication, TableReview, reviewed_schema
from ..documents.tables import _convert
from .access import describe_permission
from .doc_viewer_pane import plain_text

GRID_PAGE_SIZE = 10
MAX_VISIBLE_COLS = 12
MAX_CELL_CHARS = 40
MAX_ERRORS_SHOWN = 8

_WARNING_TEXT = {
    "inferred_columns": "Columns were inferred from horizontal rules and spacing.",
    "merged_header": "Merged header cells were flattened.",
    "merged_cells": "Merged data cells cannot be published.",
    "collapsed_columns": "Columns may be collapsed or empty.",
    "uncertain_header": "Header row may contain data values.",
    "possible_diagram": "Sparse or non-numeric grid may be a diagram.",
    "incomplete_grid": "Grid has missing cell positions.",
    "ambiguous_date": "Ambiguous date format (kept as text by default).",
    "spaced_date": "Spaced characters detected in date.",
    "invalid_date": "Invalid calendar date value.",
    "ambiguous_number": "Ambiguous number format or locale separators (kept as text by default).",
    "uncached_formula": "Formula cells without cached results are empty (formulas are never executed).",
}
_ERRORS = (DocumentError, OSError, sqlite3.Error, ValueError)


@dataclass(frozen=True)
class HighlightSpec:
    """Pure PDF highlight description so table review does not import panel_pdf."""

    id: str
    page: int
    quads: tuple[tuple[float, ...], ...]
    color: str
    opacity: float
    label: str


@dataclass(frozen=True)
class TableProvenance:
    """Verified jump target from a published Data table back to its source."""

    document_id: str
    version: str
    extraction_id: str
    candidate_id: str
    page: int
    locator: str | None
    caption: str
    quads: tuple[Quad, ...]


def _flat_quad(quad: Quad) -> tuple[float, ...]:
    return tuple(float(n) for point in quad for n in point)


def _btn(label: str, callback: Callable, **kwargs) -> pn.ui.Button:
    button = pn.ui.Button(label=label, size="small", margin=0, **kwargs)
    button.on_click(callback)
    return button


def _alert(severity: str = "info", **kwargs) -> pn.ui.Alert:
    return pn.ui.Alert(object="", severity=severity, visible=False, sizing_mode="stretch_width", margin=0, **kwargs)


def _structural_locator(candidate: TableCandidate) -> str | None:
    return next((cell.locator for row in candidate.rows for cell in row if cell.locator), None) or candidate.caption_locator


def table_provenance(candidate: TableCandidate) -> TableProvenance:
    """Resolve the original PDF region or structural locator of ``candidate``."""
    if candidate.pages:
        first_page = candidate.pages[0]
        quads = tuple(dict.fromkeys(
            cell.quad for row in candidate.rows for cell in row
            if cell.page == first_page and cell.quad is not None
        ))
        return TableProvenance(
            candidate.document_id, candidate.version, candidate.extraction_id,
            candidate.candidate_id, first_page, None, candidate.caption, quads,
        )
    return TableProvenance(
        candidate.document_id, candidate.version, candidate.extraction_id,
        candidate.candidate_id, 1, _structural_locator(candidate), candidate.caption, (),
    )


def provenance_highlights(provenance: TableProvenance) -> tuple[tuple[HighlightSpec, ...], str | None]:
    """Highlight specs for a provenance jump to a PDF table region."""
    if not provenance.quads:
        return (), None
    region = HighlightSpec(
        "table-region", provenance.page, tuple(_flat_quad(q) for q in provenance.quads),
        "#64b5f6", 0.24, provenance.caption or "Source table region",
    )
    return (region,), region.id


def candidate_highlights(
    candidate: TableCandidate,
    selected: tuple[int, int] | None = None,
    page: int | None = None,
    headers: tuple[str, ...] | None = None,
) -> tuple[tuple[HighlightSpec, ...], str | None]:
    """Build region, row and active cell highlights for ``candidate`` on ``page``."""
    data_rows = candidate.data_rows
    cell: TableCell | None = None
    if selected is not None:
        r_idx, c_idx = selected
        if 0 <= r_idx < len(data_rows) and 0 <= c_idx < len(data_rows[r_idx]):
            cell = data_rows[r_idx][c_idx]
    target_page = (
        page if page is not None
        else (cell.page if cell and cell.page is not None else (candidate.pages[0] if candidate.pages else None))
    )
    if target_page is None:
        return (), None
    specs: list[HighlightSpec] = []
    region_quads = tuple(dict.fromkeys(
        _flat_quad(c.quad) for row in candidate.rows for c in row
        if c.page == target_page and c.quad is not None
    ))
    if region_quads:
        specs.append(HighlightSpec(
            "table-region", target_page, region_quads, "#64b5f6", 0.18,
            candidate.caption or "Extracted table",
        ))
    active = "table-region" if specs else None
    if cell is not None and cell.page == target_page and cell.quad is not None:
        r_idx, c_idx = selected
        row_quads = tuple(dict.fromkeys(
            _flat_quad(c.quad) for c in data_rows[r_idx] if c.page == target_page and c.quad is not None
        ))
        if row_quads:
            specs.append(HighlightSpec(f"table-row-{r_idx + 1}", target_page, row_quads, "#ffe082", 0.25, f"Row {r_idx + 1}"))
        col_names = headers or candidate.headers
        col_label = col_names[c_idx] if c_idx < len(col_names) and col_names[c_idx] else f"Column {c_idx + 1}"
        cell_id = f"table-cell-{r_idx + 1}-{c_idx + 1}"
        specs.append(HighlightSpec(
            cell_id, target_page, (_flat_quad(cell.quad),), "#ffc107", 0.45,
            f"Row {r_idx + 1}, {col_label}: {cell.raw}",
        ))
        active = cell_id
    return tuple(specs), active


def suggest_column_types(candidate: TableCandidate) -> tuple[str, ...]:
    """Infer initial column types from cell suggestions without guessing locales."""
    rows = candidate.data_rows
    types: list[str] = []
    for j in range(len(candidate.headers)):
        seen = {row[j].suggested_type for row in rows if j < len(row) and row[j].raw.strip()}
        if not seen or "text" in seen:
            types.append("text")
        elif seen == {"integer"}:
            types.append("integer")
        elif seen <= {"integer", "decimal"}:
            types.append("decimal")
        elif seen == {"date"}:
            types.append("date")
        else:
            types.append("text")
    return tuple(types)


def default_table_name(candidate: TableCandidate, doc_title: str, index: int) -> str:
    """Suggest a readable starting table name from the caption or document title."""
    if candidate.caption.strip():
        return candidate.caption.strip()[:60]
    stem = doc_title.rsplit(".", 1)[0].strip() if doc_title else "table"
    return f"{stem}_{index + 1}"[:60]


def validate_review(
    candidate: TableCandidate, name: str, columns: list[tuple[str, str]],
) -> tuple[str | None, tuple[tuple[str, str], ...] | None, list[str], dict[tuple[int, int], str]]:
    """Validate schema names and every data cell with the exact publication rules."""
    errors: list[str] = []
    cell_errors: dict[tuple[int, int], str] = {}
    sql_table = sql_schema = None
    try:
        sql_table, sql_schema = reviewed_schema(name, columns)
    except ValueError as exc:
        errors.append(str(exc))

    rows = candidate.data_rows
    if not rows:
        errors.append("No data rows available to publish.")
        return sql_table, sql_schema, errors, cell_errors
    if any(not row for row in candidate.rows) or any(
        len(row) != len(columns) or any(
            cell.column != j or cell.rowspan != 1 or cell.colspan != 1 for j, cell in enumerate(row)
        ) for row in rows
    ):
        errors.append("Only complete, unmerged data rows can be published.")
        return sql_table, sql_schema, errors, cell_errors

    col_names = [c[0] for c in sql_schema] if sql_schema else [label or f"col_{j + 1}" for j, (label, _) in enumerate(columns)]
    for j, (_, kind) in enumerate(columns):
        decimals: list[Decimal] = []
        for i, row in enumerate(rows):
            try:
                converted = _convert(row[j].raw, kind)
            except ValueError:
                msg = f"Row {i + 1}, {col_names[j]}: cannot convert {row[j].raw!r} to {kind}."
                cell_errors[(i, j)] = msg
                errors.append(msg)
            else:
                if kind == "decimal" and isinstance(converted, Decimal):
                    decimals.append(converted)
        if kind == "decimal" and decimals:
            scale = max((-v.as_tuple().exponent for v in decimals), default=0)
            if scale > 38 or any(not v.is_zero() and v.adjusted() + 1 + scale > 38 for v in decimals):
                errors.append(f"Column {col_names[j]} exceeds decimal precision.")
    return sql_table, sql_schema, errors, cell_errors


def format_normalized(raw: str, kind: str) -> tuple[str, bool]:
    """Format one cell under ``kind``. Returns ``(display_text, ok)``."""
    try:
        value = _convert(raw, kind)
    except ValueError:
        return f"Invalid ({kind}): {raw}", False
    if value is None:
        return "NULL", True
    return (value.isoformat() if isinstance(value, date) else str(value)), True


def effective_readership_text(sharing: Any, rules: dict[str, Any] | None = None) -> str:
    """Summarize who can read a table published from this document."""
    if sharing is None:
        return "Effective readership unavailable."
    parent = sharing.collection
    policy = sharing.restriction or parent
    readers = sorted(parent.readers & policy.readers)
    if sharing.delegated:
        audience = f"Owner only ({sharing.owner}; delegated collection)"
    elif readers:
        audience = f"Owner ({sharing.owner}) and {', '.join(readers)}"
    else:
        audience = f"Owner only ({sharing.owner}, private)"
    parts = [f"Effective readership: {audience}"]
    extra = [f"{label}: {describe_permission(rule)}" for label, rule in (rules or {}).items() if rule and not rule.is_empty]
    if extra:
        parts.append("Project rules: " + " · ".join(extra))
    parts.append("Assistant access: Off (published document tables are human-query only).")
    return "\n".join(parts)


def _short_cell(text: str) -> str:
    single = " ".join(text.splitlines())
    if not single:
        return "(empty)"
    return single if len(single) <= MAX_CELL_CHARS else single[:MAX_CELL_CHARS - 1] + "…"


def _confidence_label(confidence: float) -> str:
    band = "High" if confidence >= 0.8 else "Medium" if confidence >= 0.5 else "Low"
    return f"Confidence: {round(confidence * 100)}% ({band})"


class ExtractedTablesPanel(pn.viewable.Viewer):
    """Side-by-side table candidate review and explicit Publish to Data controls."""

    def __init__(self, session: Any, navigate: Callable[[str], Any], on_highlight: Callable, on_changed: Callable[[], Any]):
        super().__init__()
        self._session, self._navigate, self._on_highlight, self._on_changed = session, navigate, on_highlight, on_changed
        self._reset_state()
        self._busy = self._suppress_watch = False
        self._sharing = None
        self._rules: dict[str, Any] = {}

        self._candidate_select = pn.ui.Select(
            label="Candidate table", options={}, size="small", sizing_mode="stretch_width", visible=False,
        )
        self._candidate_select.param.watch(self._on_pick_candidate, "value")
        self._stale_alert = _alert("warning")
        self._reload_btn = _btn("Reload current candidate", lambda _: self._reload_current(), variant="outlined", visible=False)
        self._status_alert = _alert("info")
        self._caption_text, self._meta_text, self._selected_info = plain_text(), plain_text(), plain_text()
        self._warnings_alert = _alert("warning")
        self._normalized_switch = pn.ui.Switch(label="Show normalized values", value=False, margin=0)
        self._normalized_switch.param.watch(lambda _: self._render_grid(), "value")
        self._grid_box = pn.ui.Column(
            margin=0, sizing_mode="stretch_width", min_width=0, styles={"overflow-x": "auto"},
            sx={"gap": 0.5}, css_classes=["lumen-doc-table-grid"],
        )
        self._prev_rows = _btn("Previous rows", lambda _: self._page_rows(-GRID_PAGE_SIZE), variant="text")
        self._next_rows = _btn("Next rows", lambda _: self._page_rows(GRID_PAGE_SIZE), variant="text")
        self._row_range = pn.ui.Typography("", variant="caption", margin=0)
        self._prev_cols = _btn("Prev columns", lambda _: self._page_cols(-MAX_VISIBLE_COLS), variant="text", visible=False)
        self._next_cols = _btn("Next columns", lambda _: self._page_cols(MAX_VISIBLE_COLS), variant="text", visible=False)
        self._table_name = pn.ui.TextInput(
            label="Table name", value="", size="small", sizing_mode="stretch_width", margin=0,
            css_classes=["lumen-doc-table-name"],
        )
        self._table_name.param.watch(self._on_schema_edit, "value")
        self._sql_preview, self._readership = plain_text(), plain_text()
        self._schema_box = pn.ui.Column(margin=0, sizing_mode="stretch_width", sx={"gap": 1}, css_classes=["lumen-doc-table-schema"])
        self._errors_alert = _alert("error", css_classes=["lumen-doc-table-errors"])
        self._publish_btn = _btn(
            "Publish to Data", self._on_publish, icon="publish", variant="contained", color="primary",
            css_classes=["lumen-doc-table-publish"],
        )
        self._open_data_btn = _btn(
            "Open in Data", self._on_open_data, icon="table_chart", variant="outlined", visible=False,
            css_classes=["lumen-doc-table-open-data"],
        )
        self._unpublish_btn = _btn(
            "Unpublish", self._on_unpublish, icon="unpublished", variant="outlined", color="error", visible=False,
            css_classes=["lumen-doc-table-unpublish"],
        )
        self._layout = pn.ui.Paper(
            pn.ui.Typography("Extracted Tables", variant="h6", margin=0),
            self._candidate_select, self._stale_alert, self._reload_btn, self._status_alert,
            self._caption_text, self._meta_text, self._warnings_alert,
            pn.ui.FlexBox(
                pn.ui.Typography("Cell review", variant="subtitle2", margin=0), pn.ui.HSpacer(), self._normalized_switch,
                margin=0, sizing_mode="stretch_width", sx={"alignItems": "center", "gap": 1},
            ),
            self._selected_info, self._grid_box,
            pn.ui.FlexBox(
                self._prev_rows, self._row_range, self._next_rows, self._prev_cols, self._next_cols,
                margin=0, sizing_mode="stretch_width", sx={"gap": 1, "alignItems": "center"},
            ),
            pn.ui.Divider(margin=0),
            pn.ui.Typography("Schema and publication", variant="subtitle2", margin=0),
            self._table_name, self._sql_preview, self._schema_box, self._errors_alert, self._readership,
            pn.ui.FlexBox(
                self._publish_btn, self._open_data_btn, self._unpublish_btn,
                margin=0, sizing_mode="stretch_width", sx={"gap": 1, "alignItems": "center"},
            ),
            variant="outlined", margin=0, visible=False, sizing_mode="stretch_width", min_width=0,
            styles={"flex": "1 1 520px", "min-width": "0"},
            sx={"p": 2, "gap": 1.5, "display": "flex", "flexDirection": "column"},
            css_classes=["lumen-doc-tables-panel"],
        )

    def _reset_state(self) -> None:
        self._doc_id = self._review = self._review_key = self._selected_cell = self._grid_key = None
        self._doc_title = ""
        self._reviews: tuple[TableReview, ...] = ()
        self._published: dict[str, Publication] = {}
        self._stale = self._dirty = False
        self._row_offset = self._col_offset = 0
        self._header_inputs: list[pn.ui.TextInput] = []
        self._type_selects: list[pn.ui.Select] = []
        self._cell_errors: dict[tuple[int, int], str] = {}
        self._header_labels: dict[int, pn.ui.Typography] = {}
        self._row_boxes: dict[int, pn.ui.Row] = {}
        self._row_tags: dict[int, pn.ui.Typography] = {}
        self._cell_buttons: dict[tuple[int, int], pn.ui.Button] = {}

    @property
    def visible(self) -> bool:
        return bool(self._layout.visible)

    def clear(self) -> None:
        self._reset_state()
        self._layout.visible = False
        self._grid_box.clear()
        self._schema_box.clear()
        for widget in (self._status_alert, self._stale_alert, self._reload_btn, self._errors_alert):
            widget.visible = False

    def _key_of(self, review: TableReview) -> tuple[str, str, str, str, int]:
        c = review.candidate
        return (c.document_id, c.version, c.extraction_id, c.candidate_id, review.revision)

    def highlights_for_page(self, page: int) -> tuple[tuple[HighlightSpec, ...], str | None]:
        """Return candidate highlights for an explicit PDF ``page``."""
        if not self.visible or self._review is None:
            return (), None
        headers = tuple(h.value or "" for h in self._header_inputs)
        return candidate_highlights(self._review.candidate, self._selected_cell, page, headers)

    def update(
        self, doc_id: str | None, doc_title: str, reviews: tuple[TableReview, ...],
        published: tuple[Publication, ...], sharing: Any, rules: dict[str, Any],
        *, select_candidate_id: str | None = None, emit_highlight: bool = True,
    ) -> None:
        """Apply live candidates and publications for the selected document."""
        if not doc_id or not reviews:
            self.clear()
            return
        same_doc = doc_id == self._doc_id
        self._doc_id, self._doc_title, self._reviews = doc_id, doc_title, reviews
        self._published = {p.candidate_id: p for p in published if p.document_id == doc_id}
        self._sharing, self._rules = sharing, rules
        self._readership.object = effective_readership_text(sharing, rules)

        # Keep an edited draft pinned when the document changes underneath so submit hits the live version check.
        if same_doc and self._review is not None and not select_candidate_id:
            current_match = next((r for r in reviews if self._key_of(r) == self._review_key), None)
            if current_match is None and self._dirty:
                self._stale = True
                self._stale_alert.param.update(
                    object=(
                        "This document or its access changed since you opened this review. "
                        "Submitting will be rejected until you reload the current candidate."
                    ),
                    visible=True,
                )
                self._reload_btn.visible = self._layout.visible = True
                return
            if current_match is not None:
                self._stale = self._stale_alert.visible = self._reload_btn.visible = False
                self._update_publication_controls()
                self._layout.visible = True
                return

        self._stale = self._stale_alert.visible = self._reload_btn.visible = False
        self._refresh_selector(select_candidate_id, emit_highlight=emit_highlight)
        self._layout.visible = True

    def _refresh_selector(
        self, select_candidate_id: str | None = None, *, emit_highlight: bool = True, user_action: bool = False,
    ) -> None:
        options: dict[str, str] = {}
        for idx, review in enumerate(self._reviews):
            c = review.candidate
            pages = f"p.{c.pages[0]}" if len(c.pages) == 1 else f"pp.{c.pages[0]}-{c.pages[-1]}" if c.pages else "structural"
            options[f"{idx + 1}. {c.caption.strip() or f'Table {idx + 1}'} ({pages})"] = c.candidate_id
        target = select_candidate_id if select_candidate_id in options.values() else next(iter(options.values()))
        self._suppress_watch = True
        try:
            self._candidate_select.param.update(options=options, value=target, visible=len(options) > 1)
        finally:
            self._suppress_watch = False
        self._load_candidate(target, emit_highlight=emit_highlight, user_action=user_action)

    def _on_pick_candidate(self, event) -> None:
        if not self._suppress_watch and event.new:
            self._load_candidate(event.new, emit_highlight=True, user_action=True)

    def _reload_current(self) -> None:
        self._stale = self._dirty = False
        self._stale_alert.visible = self._reload_btn.visible = self._status_alert.visible = False
        if self._reviews:
            self._refresh_selector(emit_highlight=True, user_action=True)
        self._on_changed()

    def _load_candidate(self, candidate_id: str, *, emit_highlight: bool = True, user_action: bool = False) -> None:
        idx = next((i for i, r in enumerate(self._reviews) if r.candidate.candidate_id == candidate_id), 0)
        review = self._reviews[idx]
        candidate = review.candidate
        self._review, self._review_key = review, self._key_of(review)
        self._dirty = self._status_alert.visible = False
        self._selected_cell = None
        self._row_offset = self._col_offset = 0

        pub = self._published.get(candidate.candidate_id)
        default_types = suggest_column_types(candidate)
        if pub is not None and len(pub.columns) == len(candidate.headers):
            init_name, init_cols = pub.table, list(pub.columns)
        else:
            init_name = default_table_name(candidate, self._doc_title, idx)
            init_cols = [(candidate.headers[j] or f"column_{j + 1}", default_types[j]) for j in range(len(candidate.headers))]

        self._suppress_watch = True
        try:
            self._table_name.value = init_name
            self._header_inputs, self._type_selects, schema_rows = [], [], []
            for j, (col_label, col_type) in enumerate(init_cols):
                header_in = pn.ui.TextInput(
                    label=f"Column {j + 1} header", value=col_label, size="small",
                    sizing_mode="stretch_width", margin=0, css_classes=[f"lumen-doc-col-header-{j + 1}"],
                )
                type_sel = pn.ui.Select(
                    label=f"Column {j + 1} type",
                    options={"Text": "text", "Integer": "integer", "Decimal": "decimal", "Date": "date"},
                    value=col_type, size="small", width=135, margin=0, css_classes=[f"lumen-doc-col-type-{j + 1}"],
                )
                header_in.param.watch(self._on_schema_edit, "value")
                type_sel.param.watch(self._on_schema_edit, "value")
                self._header_inputs.append(header_in)
                self._type_selects.append(type_sel)
                schema_rows.append(pn.ui.FlexBox(
                    header_in, type_sel, margin=0, sizing_mode="stretch_width",
                    sx={"gap": 1, "alignItems": "center", "flexWrap": "nowrap"},
                ))
            self._schema_box[:] = schema_rows
        finally:
            self._suppress_watch = False

        self._render_header_info()
        self._validate_and_render()
        if emit_highlight:
            self._emit_highlight(user_action=user_action)

    def _current_columns(self) -> list[tuple[str, str]]:
        return [(h.value or "", t.value or "text") for h, t in zip(self._header_inputs, self._type_selects, strict=True)]

    def _render_header_info(self) -> None:
        if self._review is None:
            return
        c = self._review.candidate
        self._caption_text.object = c.caption or "(No caption detected)"
        pages = (
            f"Page {c.pages[0]}" if len(c.pages) == 1
            else f"Pages {c.pages[0]}-{c.pages[-1]}" if c.pages
            else (_structural_locator(c) or "Structural section")
        )
        method = "Ruled grid" if c.method == "ruled" else "Inferred columns" if c.method == "horizontal" else c.method
        self._meta_text.object = (
            f"{method} · {pages} · {len(c.data_rows):,d} rows x {len(c.headers):,d} columns · {_confidence_label(c.confidence)}"
        )
        if c.warnings:
            lines = [f"- {escape_markdown(_WARNING_TEXT.get(code, code))}" for code in c.warnings]
            self._warnings_alert.param.update(object="**Warnings**\n\n" + "\n".join(lines), visible=True)
        else:
            self._warnings_alert.visible = False

    def _on_schema_edit(self, _event) -> None:
        if not self._suppress_watch:
            self._dirty = True
            self._status_alert.visible = False
            self._validate_and_render()

    def _validate_and_render(self) -> None:
        if self._review is None:
            return
        sql_table, sql_schema, errors, self._cell_errors = validate_review(
            self._review.candidate, self._table_name.value or "", self._current_columns(),
        )
        if sql_table and sql_schema:
            self._sql_preview.object = f"SQL target: {sql_table} ({', '.join(f'{n} ({k})' for n, k in sql_schema)})"
        else:
            self._sql_preview.object = "SQL target: fix schema errors below before publishing."
        if errors:
            shown = errors[:MAX_ERRORS_SHOWN]
            if len(errors) > MAX_ERRORS_SHOWN:
                shown.append(f"...and {len(errors) - MAX_ERRORS_SHOWN} more conversion errors.")
            self._errors_alert.param.update(object="\n".join(escape_markdown(e) for e in shown), visible=True)
        else:
            self._errors_alert.visible = False
        self._render_grid()
        self._update_publication_controls(has_errors=bool(errors))

    def _update_publication_controls(self, *, has_errors: bool | None = None) -> None:
        if self._review is None:
            return
        if has_errors is None:
            _, _, errors, _ = validate_review(self._review.candidate, self._table_name.value or "", self._current_columns())
            has_errors = bool(errors)
        pub = self._published.get(self._review.candidate.candidate_id)
        is_published = pub is not None and not self._stale
        locked = self._busy or is_published
        self._table_name.disabled = locked
        for widget in (*self._header_inputs, *self._type_selects):
            widget.disabled = locked
        self._publish_btn.disabled = locked or has_errors
        self._unpublish_btn.param.update(visible=is_published, disabled=self._busy)
        self._open_data_btn.visible = is_published
        if is_published:
            self._status_alert.param.update(
                object=f"Published to Data as {escape_markdown(pub.table)} ({escape_markdown(pub.ref)}).",
                severity="success", visible=True,
            )

    def _page_rows(self, delta: int) -> None:
        if self._review is not None:
            last = max(0, (len(self._review.candidate.data_rows) - 1) // GRID_PAGE_SIZE * GRID_PAGE_SIZE)
            self._row_offset = min(last, max(0, self._row_offset + delta))
            self._render_grid()

    def _page_cols(self, delta: int) -> None:
        if self._review is not None:
            last = max(0, (len(self._review.candidate.headers) - 1) // MAX_VISIBLE_COLS * MAX_VISIBLE_COLS)
            self._col_offset = min(last, max(0, self._col_offset + delta))
            self._render_grid()

    def _select_cell(self, row_idx: int, col_idx: int, _event=None) -> None:
        self._selected_cell = (row_idx, col_idx)
        self._render_grid()
        self._emit_highlight(user_action=True)

    def _render_selected_info(self) -> None:
        if self._review is None:
            self._selected_info.object = ""
            return
        rows = self._review.candidate.data_rows
        if self._selected_cell is None:
            self._selected_info.object = "Click any cell to highlight its exact position on the source page."
            return
        r_idx, c_idx = self._selected_cell
        if not (0 <= r_idx < len(rows) and 0 <= c_idx < len(rows[r_idx])):
            self._selected_info.object = ""
            return
        cell = rows[r_idx][c_idx]
        cols = self._current_columns()
        col_label, col_type = cols[c_idx] if c_idx < len(cols) else (f"Column {c_idx + 1}", "text")
        norm_text, ok = format_normalized(cell.raw, col_type)
        where = f"Page {cell.page}" if cell.page is not None else (cell.locator or "Source")
        parts = [
            f"Selected: Row {r_idx + 1}, {col_label or f'Column {c_idx + 1}'} · {where}",
            f"Raw: {cell.raw!r} · Normalized ({col_type}): {norm_text}",
        ]
        if cell.warnings:
            parts.append("Cell warnings: " + "; ".join(_WARNING_TEXT.get(w, w) for w in cell.warnings))
        if not ok and (r_idx, c_idx) in self._cell_errors:
            parts.append(self._cell_errors[(r_idx, c_idx)])
        self._selected_info.object = "\n".join(parts)

    def _render_grid(self) -> None:
        if self._review is None:
            self._grid_box.clear()
            return
        candidate = self._review.candidate
        data_rows = candidate.data_rows
        total_rows, total_cols = len(data_rows), len(candidate.headers)
        cols = self._current_columns()
        col_start, col_end = self._col_offset, min(total_cols, self._col_offset + MAX_VISIBLE_COLS)
        row_start, row_end = self._row_offset, min(total_rows, self._row_offset + GRID_PAGE_SIZE)
        normalized = bool(self._normalized_switch.value)
        grid_key = (candidate.candidate_id, row_start, col_start)

        if grid_key != self._grid_key:
            self._grid_key = grid_key
            self._header_labels, self._row_boxes, self._row_tags, self._cell_buttons = {}, {}, {}, {}
            col_w, row_w = 96, 56
            header_cells: list[Any] = [
                pn.ui.Typography("Row", variant="caption", width=row_w, margin=0, sx={"fontWeight": 600, "flexShrink": 0}),
            ]
            for j in range(col_start, col_end):
                hdr = pn.ui.Typography(
                    "", variant="caption", width=col_w, margin=0,
                    sx={"fontWeight": 600, "flexShrink": 0, "overflow": "hidden", "textOverflow": "ellipsis", "whiteSpace": "nowrap"},
                )
                self._header_labels[j] = hdr
                header_cells.append(hdr)
            grid_items: list[Any] = [pn.ui.Row(
                *header_cells, margin=0,
                sx={"gap": 0.5, "alignItems": "center", "borderBottom": 1, "borderColor": "divider", "pb": 0.5},
            )]
            for r_idx in range(row_start, row_end):
                row = data_rows[r_idx]
                first_page = row[0].page if row and row[0].page is not None else None
                row_tag = f"R{r_idx + 1} · p.{first_page}" if first_page is not None else f"R{r_idx + 1}"
                tag_widget = pn.ui.Typography(
                    escape_markdown(row_tag), variant="caption", width=row_w, margin=0,
                    sx={"fontWeight": 400, "color": "text.secondary", "whiteSpace": "nowrap", "flexShrink": 0},
                )
                self._row_tags[r_idx] = tag_widget
                widgets: list[Any] = [tag_widget]
                for c_idx in range(col_start, col_end):
                    if c_idx >= len(row):
                        widgets.append(pn.ui.Typography("", variant="caption", width=col_w, margin=0, sx={"flexShrink": 0}))
                        continue
                    btn = _btn(
                        "", partial(self._select_cell, r_idx, c_idx), variant="text", color="primary", width=col_w,
                        sx={
                            "textTransform": "none", "justifyContent": "flex-start", "flexShrink": 0, "minWidth": 0,
                            "px": 0.5, "py": 0.25, "fontFamily": "monospace",
                            "overflow": "hidden", "textOverflow": "ellipsis", "whiteSpace": "nowrap",
                        },
                        css_classes=["lumen-doc-table-cell", f"lumen-doc-cell-r{r_idx + 1}-c{c_idx + 1}"],
                    )
                    self._cell_buttons[(r_idx, c_idx)] = btn
                    widgets.append(btn)
                row_box = pn.ui.Row(
                    *widgets, margin=0,
                    sx={"gap": 0.5, "alignItems": "center", "bgcolor": "transparent", "borderRadius": 1, "py": 0.25},
                    css_classes=["lumen-doc-table-row", f"lumen-doc-row-{r_idx + 1}"],
                )
                self._row_boxes[r_idx] = row_box
                grid_items.append(row_box)
            self._grid_box[:] = grid_items

        with pn.io.hold():
            for j, hdr in self._header_labels.items():
                label, kind = cols[j] if j < len(cols) else (f"Col {j + 1}", "text")
                hdr.object = f"{escape_markdown(label or f'Col {j + 1}')} ({escape_markdown(kind)})"
            for r_idx, row_box in self._row_boxes.items():
                row_selected = self._selected_cell is not None and self._selected_cell[0] == r_idx
                self._row_tags[r_idx].sx = {
                    "fontWeight": 600 if row_selected else 400, "color": "text.secondary",
                    "whiteSpace": "nowrap", "flexShrink": 0,
                }
                row_box.sx = {
                    "gap": 0.5, "alignItems": "center",
                    "bgcolor": "action.selected" if row_selected else "transparent", "borderRadius": 1, "py": 0.25,
                }
            for (r_idx, c_idx), btn in self._cell_buttons.items():
                cell = data_rows[r_idx][c_idx]
                _, kind = cols[c_idx] if c_idx < len(cols) else ("", "text")
                has_err = (r_idx, c_idx) in self._cell_errors
                shown, ok = format_normalized(cell.raw, kind) if normalized else (cell.raw, True)
                has_err = has_err or not ok
                is_selected = self._selected_cell == (r_idx, c_idx)
                variant = "contained" if is_selected else "outlined" if (has_err or cell.warnings) else "text"
                color = "error" if has_err else "warning" if cell.warnings and not is_selected else "primary"
                btn.param.update(label=_short_cell(shown), variant=variant, color=color)

            self._prev_rows.disabled = row_start == 0
            self._next_rows.disabled = row_end >= total_rows
            self._row_range.object = f"Rows {row_start + 1:,d}-{row_end:,d} of {total_rows:,d}" if total_rows else "No data rows"
            many_cols = total_cols > MAX_VISIBLE_COLS
            self._prev_cols.param.update(visible=many_cols, disabled=col_start == 0)
            self._next_cols.param.update(visible=many_cols, disabled=col_end >= total_cols)
            self._render_selected_info()

    def _emit_highlight(self, *, user_action: bool = False) -> None:
        if self._review is None:
            return
        candidate = self._review.candidate
        headers = tuple(h.value or "" for h in self._header_inputs)
        data_rows = candidate.data_rows
        page = candidate.pages[0] if candidate.pages else None
        locator = _structural_locator(candidate) if not candidate.pages else None
        if self._selected_cell is not None:
            r_idx, c_idx = self._selected_cell
            if 0 <= r_idx < len(data_rows) and 0 <= c_idx < len(data_rows[r_idx]):
                cell = data_rows[r_idx][c_idx]
                page = cell.page if cell.page is not None else page
                locator = cell.locator if cell.locator is not None else locator
        specs, active = candidate_highlights(candidate, self._selected_cell, page, headers)
        self._on_highlight(page, locator, specs, active, user_action=user_action)

    async def _on_publish(self, _event) -> None:
        if self._busy or self._review is None:
            return
        review, name, cols = self._review, self._table_name.value or "", self._current_columns()
        if validate_review(review.candidate, name, cols)[2]:
            self._validate_and_render()
            return
        self._busy = True
        self._update_publication_controls(has_errors=False)
        try:
            publication = await asyncio.to_thread(self._session.tables.publish, review, name, cols)
        except DocumentError as exc:
            if exc.code == "published":
                msg = "This table is already published."
            else:
                msg = "Cannot publish: the document version, access policy or management permission changed. Reload and review the current version."
                self._stale = self._reload_btn.visible = True
            self._status_alert.param.update(object=escape_markdown(msg), severity="error", visible=True)
        except _ERRORS as exc:
            self._status_alert.param.update(object=escape_markdown(str(exc)), severity="error", visible=True)
        else:
            self._dirty = self._stale = self._stale_alert.visible = self._reload_btn.visible = False
            self._published[publication.candidate_id] = publication
            self._status_alert.param.update(
                object=f"Published to Data as {escape_markdown(publication.table)} ({escape_markdown(publication.ref)}).",
                severity="success", visible=True,
            )
            self._on_changed()
        finally:
            self._busy = False
            self._update_publication_controls()

    async def _on_unpublish(self, _event) -> None:
        if self._busy or self._review is None:
            return
        pub = self._published.get(self._review.candidate.candidate_id)
        if pub is None:
            return
        self._busy = True
        self._update_publication_controls()
        try:
            await asyncio.to_thread(self._session.tables.unpublish, pub.ref)
        except _ERRORS:
            self._status_alert.param.update(
                object="Could not unpublish. Check your access and the current document.", severity="error", visible=True,
            )
        else:
            self._published.pop(pub.candidate_id, None)
            self._status_alert.param.update(
                object=f"Unpublished {escape_markdown(pub.table)} from Data.", severity="info", visible=True,
            )
            self._on_changed()
        finally:
            self._busy = False
            self._update_publication_controls()

    def _on_open_data(self, _event) -> None:
        if self._review is not None and (pub := self._published.get(self._review.candidate.candidate_id)) is not None:
            self._navigate(f"/data?table={quote(f'{pub.ref}.{pub.table}', safe='')}")

    def __panel__(self):
        return self._layout
