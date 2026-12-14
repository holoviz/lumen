"""
A lightweight inspector for a :class:`lumen.Pipeline`, used when a pipeline
is displayed in a notebook or with ``pn.panel(pipeline)``.

It shows where the data comes from, the column schema with the catalog's
labels and descriptions, the SQL the pipeline runs with its predicates, how
many rows (or which dimensions) the result has, and a preview drawn by
FlowDash's ``Table`` view, which displays up to ``preview_rows`` rows.

What it shows may end up in a saved notebook, so sources are named by their
type rather than their connection details, the SQL has its constants and
every cell of inline data (``VALUES`` tables and ``SELECT`` rows without
``FROM``) hidden, on top of the policy of FlowDash's code panel, columns
the database named after an expression with a constant in it are shown
under neutral names, and failures are named by their exception type rather than their message, which
drivers often fill with the query or the connection string.

It reads the pipeline only through its public query surface and imports
nothing from ``lumen.views``, ``lumen.filters`` or ``lumen.state``.
"""
from __future__ import annotations

import html
import os
import re
import weakref

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import narwhals as nw
import panel as pn
import panel_material_ui as pmui
import param
import sqlglot

from panel.viewable import Viewer
from sqlglot import exp

from .data import predicates as P
from .util import in_kernel as _in_kernel

if TYPE_CHECKING:
    from .pipeline import Pipeline

PREVIEW_ROWS = 100
STATIC_PREVIEW_ROWS = 10


@dataclass(frozen=True)
class ColumnInfo:
    """One column of a pipeline's result, with what the catalog says about it."""

    name: str
    kind: str
    dtype: str
    label: str | None = None
    description: str | None = None
    units: str | None = None
    role: str = "column"


@dataclass(frozen=True)
class PipelineSummary:
    """What :class:`PipelineViewer` shows about a pipeline, computed once per refresh."""

    table: str
    source: str
    description: str | None = None
    upstream: tuple[str, ...] = ()
    steps: tuple[str, ...] = ()
    predicates: tuple[str, ...] = ()
    sql: str | None = None
    compiled: bool = False
    columns: tuple[ColumnInfo, ...] = ()
    rows: int | None = None
    dims: dict[str, int] = field(default_factory=dict)
    variables: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    # Display names of the result's columns that are named after an
    # expression with a constant in it, keyed by their real names.
    renamed: dict[str, str] = field(default_factory=dict)
    dataset: Any = field(default=None, repr=False, compare=False)
    # The materialized result of a pipeline that does not run as one SQL
    # statement, so its count, schema and preview come from one run.
    frame: Any = field(default=None, repr=False, compare=False)

    @property
    def gridded(self) -> bool:
        return bool(self.dims)

    @property
    def shape(self) -> str:
        """The size of the result in words, e.g. ``1,204 rows · 5 columns``."""
        ncols = len(self.columns)
        cols = f"{ncols} column{'' if ncols == 1 else 's'}"
        parts = []
        if self.dims:
            parts.append(" \N{MULTIPLICATION SIGN} ".join(f"{name} {size:,}" for name, size in self.dims.items()))
        if self.rows is not None:
            parts.append(f"{self.rows:,} row{'' if self.rows == 1 else 's'}")
        parts.append(cols)
        return " · ".join(parts)


def _source_label(source: Any) -> str:
    # Never the uri, url or root: they can hold credentials or signed locations.
    return "no source" if source is None else type(source).__name__


def _failure(what: str, error: Exception) -> str:
    return f"Could not {what} ({type(error).__name__})."


def _table_description(source: Any, table: str) -> str | None:
    # Descriptions set with describe() replace what the database says.
    for attr in ("descriptions", "_metadata_cache", "metadata"):
        mapping = getattr(source, attr, None)
        entry = mapping.get(table) if isinstance(mapping, dict) else None
        if isinstance(entry, str) and entry:
            return entry
        if isinstance(entry, dict) and isinstance(entry.get("description"), str) and entry["description"]:
            return entry["description"]
    return None


def _predicate_sql(predicate: Any, dialect: str | None) -> str:
    try:
        compiled = P.compile_predicate(predicate, dialect=dialect)
    except Exception:
        compiled = None
    return repr(predicate) if compiled is None else compiled.sql(dialect=dialect)


def _pretty_sql(sql: str, dialect: str | None) -> str:
    try:
        return sqlglot.transpile(sql, read=dialect, write=dialect, pretty=True)[0]
    except Exception:
        return sql


# Literal leaves out booleans and the hex, bit, byte, raw and national strings.
_CONSTANTS = (
    exp.Literal, exp.Boolean, exp.HexString, exp.BitString, exp.ByteString, exp.RawString, exp.National,
)


def _shown_sql(sql: str, dialect: str | None) -> str | None:
    """
    ``sql`` with every literal that could be data hidden, and anything that
    looks like a credential, or None when it cannot be shown safely. Table
    definitions can inline data or locations, so every constant of a query
    is hidden, except the counts of ``LIMIT`` and ``OFFSET``, and so is every
    cell of an inline ``VALUES`` table or of a ``SELECT`` without ``FROM``,
    whatever expression it holds, keeping the names of the columns.
    """
    from .flowdash.redact import REDACTED, _redact_sql, _Redactor

    shown = _Redactor(os.environ).shown(_redact_sql(_pretty_sql(sql, dialect), dialect or "duckdb"))
    if shown == REDACTED:
        return None
    try:
        tree = sqlglot.parse_one(shown, read=dialect)
    except Exception:
        return None
    if tree is None:
        return None

    def hidden() -> exp.Expression:
        return exp.Literal.string(REDACTED)

    def hide(node: exp.Expression) -> exp.Expression:
        if isinstance(node, exp.Values):
            rows = [
                exp.Tuple(expressions=[hidden() for _ in row.expressions]) if isinstance(row, exp.Tuple) else hidden()
                for row in node.expressions
            ]
            values = node.copy()
            values.set("expressions", rows)
            return values
        # sqlglot 26 and later call it from_
        if isinstance(node, exp.Select) and not (node.args.get("from_") or node.args.get("from")):
            # A row of inline data, e.g. SELECT 2, NULL, -4567 in a UNION.
            node.set("expressions", [
                exp.alias_(hidden(), e.alias) if e.alias else hidden() for e in node.expressions
            ])
            return node
        if isinstance(node, exp.Neg) and isinstance(node.this, _CONSTANTS):
            return hidden()
        if isinstance(node, _CONSTANTS) and not isinstance(node.parent, (exp.Limit, exp.Offset)):
            return hidden()
        return node

    try:
        return _pretty_sql(tree.transform(hide).sql(dialect=dialect), dialect)
    except Exception:
        return None


_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _constant_text(node: exp.Expression) -> str:
    if isinstance(node, exp.Boolean):
        return "true" if node.this else "false"
    return str(node.this).lower()


def _neutral_names(names: list[str], sql: str | None, dialect: str | None) -> dict[str, str]:
    """
    Neutral display names for the columns in ``names`` that the database
    named after an unaliased expression with a constant in it, such as
    ``'excluded-sentinel'`` for ``SELECT 2 AS id, 'excluded-sentinel'``.
    The SQL shown hides constants, and a row filtered out of the result
    still names its columns when it comes first, so these columns are shown
    as ``column_1``, ``column_2``, ... by position. Names the SQL gives as
    aliases or column references are kept. When ``sql`` cannot be parsed,
    every name that is not a plain identifier is replaced.
    """
    if not sql:
        return {}
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except Exception:
        tree = None
    if tree is None:
        derived = [n for n in names if not _IDENTIFIER.fullmatch(n)]
    else:
        identifiers = {i.name for i in tree.find_all(exp.Identifier)}
        constants = {
            text
            for select in tree.find_all(exp.Select)
            for e in select.expressions if not isinstance(e, exp.Alias)
            for c in e.find_all(*_CONSTANTS) if (text := _constant_text(c))
        }
        derived = [
            n for n in names
            if n not in identifiers and any(text in n.lower() for text in constants)
        ]
    renamed = {}
    for name in derived:
        shown = f"column_{names.index(name) + 1}"
        while shown in names or shown in renamed.values():
            shown += "_"
        renamed[name] = shown
    return renamed


def _definition_sql(pipeline: Pipeline) -> str | None:
    """The SQL that defines the pipeline's table, if its source has one."""
    try:
        sql = pipeline.source.get_sql_expr(pipeline.table)
    except Exception:
        return None
    return sql if isinstance(sql, str) else None


def _steps(pipeline: Pipeline) -> tuple[str, ...]:
    steps = []
    for filt in pipeline.filters:
        column = getattr(filt, "field", None)
        steps.append(f"{type(filt).__name__} on {column}" if column else type(filt).__name__)
    steps += [type(t).__name__ for t in pipeline.sql_transforms]
    steps += [f"{type(t).__name__} (Python)" for t in pipeline.transforms]
    return tuple(steps)


def _column_info(meta: Any, known: Any = None) -> ColumnInfo:
    """A column from its metadata, with the label, description and units the catalog gives ``known``."""
    described = known or meta
    return ColumnInfo(
        name=meta.name, kind=meta.kind or "other", dtype=meta.dtype, label=described.label,
        description=(described.attrs or {}).get("description"), units=described.units, role=described.role,
    )


def _output_columns(frame: nw.DataFrame[Any], catalog: dict[str, Any]) -> tuple[ColumnInfo, ...]:
    """The columns of a materialized result, joined with the catalog by name."""
    from panel_flowdash.queryable import NarwhalsQueryable

    return tuple(
        _column_info(meta, catalog.get(name)) for name, meta in NarwhalsQueryable(frame).schema().items()
    )


def summarize(pipeline: Pipeline, data: Any = None) -> PipelineSummary:
    """
    Describe ``pipeline`` for display: its provenance, schema, SQL,
    predicates and size. Failures to read any one part are reported in
    ``errors`` rather than raised, so a broken source still shows what is
    known about it.

    A pipeline that runs as one SQL statement is counted in SQL. Any other
    is described from one materialized result: ``data`` when given (the
    pipeline's new data), else the data it holds, else its result computed
    without notifying failures or updating the pipelines it is chained on.
    """
    errors: list[str] = []
    source = pipeline.source
    dialect = P.normalize_dialect(getattr(source, "dialect", None))

    upstream = []
    parent = pipeline.pipeline
    while parent is not None:
        upstream.append(f"{parent.table} from {_source_label(parent.source)}")
        parent = parent.pipeline

    if getattr(pipeline, "_lean", False):
        # A filtered copy's column caches are copies of its parent's taken
        # when it was made, which the controls it shares may have outdated.
        pipeline._column_meta_cache = None
        pipeline._base_column_meta_cache = None
    try:
        catalog = pipeline.schema()
    except Exception as e:
        catalog = {}
        errors.append(_failure("read the schema", e))

    try:
        raw_sql = pipeline.compiled_sql()
    except Exception as e:
        raw_sql = None
        errors.append(_failure("compile the SQL", e))
        compiled = False
    else:
        compiled = raw_sql is not None
    sql = None if raw_sql is None else _shown_sql(raw_sql, dialect)

    dims: dict[str, int] = {}
    variables: tuple[str, ...] = ()
    dataset = None
    if hasattr(source, "to_dataset"):
        try:
            dataset = pipeline.to_dataset()
        except Exception as e:
            dataset = None
            errors.append(_failure("read the dataset", e))
        if dataset is not None:
            dims = {str(k): int(v) for k, v in dataset.sizes.items()}
            variables = tuple(str(v) for v in dataset.data_vars)

    frame = None
    rows: int | None = None
    names_sql = raw_sql if compiled else _definition_sql(pipeline)
    if compiled:
        renamed = _neutral_names([str(n) for n in catalog], names_sql, dialect)
        columns = tuple(_column_info(meta) for meta in catalog.values())
        try:
            rows = pipeline.row_count()
        except Exception as e:
            errors.append(_failure("count the rows", e))
    else:
        columns, renamed = (), {}
        try:
            frame = nw.from_native(pipeline._materialize() if data is None else data, eager_only=True)
            rows = len(frame)
            columns = _output_columns(frame, catalog)
            renamed = _neutral_names([str(c) for c in frame.columns], names_sql, dialect)
        except Exception as e:
            frame = None
            errors.append(_failure("compute the data", e))
    columns = tuple(replace(c, name=renamed[c.name]) if c.name in renamed else c for c in columns)

    return PipelineSummary(
        table=pipeline.table,
        source=_source_label(source),
        description=_table_description(source, pipeline.table),
        upstream=tuple(upstream),
        steps=_steps(pipeline),
        predicates=tuple(_predicate_sql(p, dialect) for p in pipeline.predicates),
        sql=sql,
        compiled=compiled,
        columns=columns,
        rows=rows,
        dims=dims,
        variables=variables,
        errors=tuple(errors),
        renamed=renamed,
        dataset=dataset,
        frame=frame,
    )


def _schema_records(columns: tuple[ColumnInfo, ...]) -> tuple[list[str], list[dict[str, Any]]]:
    """The schema as table rows, leaving out the optional fields no column has."""
    fields = ["name", "kind", "dtype"]
    fields += [
        f for f in ("label", "description", "units") if any(getattr(c, f) for c in columns)
    ]
    if any(c.role != "column" for c in columns):
        fields.append("role")
    return fields, [{f: getattr(c, f) or "" for f in fields} for c in columns]


def _html_table(fields: list[str], records: list[dict[str, Any]]) -> str:
    head = "".join(f"<th>{html.escape(f.title())}</th>" for f in fields)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(r[f]))}</td>" for f in fields) + "</tr>"
        for r in records
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _provenance(summary: PipelineSummary) -> str:
    text = f"{summary.table} from {summary.source}"
    if summary.upstream:
        text += ", chained on " + " ← ".join(summary.upstream)
    return text


def _preview_frame(pipeline: Pipeline, summary: PipelineSummary, rows: int) -> nw.DataFrame[Any] | None:
    """
    The first ``rows`` rows, with the summary's display names, or None when
    the pipeline's result could not be computed, which the summary already
    reports and which is not retried.
    """
    if summary.frame is not None:
        frame = summary.frame.head(rows)
    elif summary.compiled:
        frame = pipeline.to_frame(limit=rows)
    else:
        return None
    renamed = {k: v for k, v in summary.renamed.items() if k in frame.columns}
    return frame.rename(renamed) if renamed else frame


def static_html(pipeline: Pipeline, summary: PipelineSummary | None = None, rows: int = STATIC_PREVIEW_ROWS) -> str:
    """The inspector as static HTML, for front-ends without a Panel kernel."""
    summary = summary or summarize(pipeline)
    parts = [
        f"<p><strong>{html.escape(summary.table)}</strong> · {html.escape(summary.shape)}</p>",
        f"<p>{html.escape(_provenance(summary))}</p>",
    ]
    if summary.description:
        parts.append(f"<p>{html.escape(summary.description)}</p>")
    for error in summary.errors:
        parts.append(f"<p><em>{html.escape(error)}</em></p>")
    if summary.predicates:
        items = "".join(f"<li><code>{html.escape(p)}</code></li>" for p in summary.predicates)
        parts.append(f"<p>Predicates</p><ul>{items}</ul>")
    if summary.steps:
        parts.append(f"<p>Steps: {html.escape(', '.join(summary.steps))}</p>")
    if summary.variables:
        parts.append(f"<p>Variables: {html.escape(', '.join(summary.variables))}</p>")
    if summary.columns:
        fields, records = _schema_records(summary.columns)
        parts.append(f"<details open><summary>Schema</summary>{_html_table(fields, records)}</details>")
    if summary.sql:
        parts.append(f"<details><summary>SQL</summary><pre><code>{html.escape(summary.sql)}</code></pre></details>")
    if summary.rows == 0:
        parts.append("<p>No rows.</p>")
        return "\n".join(parts)
    try:
        frame = _preview_frame(pipeline, summary, rows)
    except Exception as e:
        parts.append(f"<p><em>{html.escape(_failure('load a preview', e))}</em></p>")
    else:
        if frame is not None and len(frame):
            columns = [str(c) for c in frame.columns]
            records = [{c: v for c, v in zip(columns, row, strict=True)} for row in frame.iter_rows()]
            parts.append(f"<details open><summary>Preview</summary>{_html_table(columns, records)}</details>")
        elif frame is not None:
            parts.append("<p>No rows.</p>")
    return "\n".join(parts)


def mimebundle(pipeline: Pipeline, include: Any = None, exclude: Any = None) -> Any:
    """
    The notebook display of ``pipeline``: ``pn.panel(pipeline)``, the live
    inspector with the pipeline's controls, in a Jupyter kernel, and the
    inspector's static HTML anywhere else (or when Panel cannot render).
    """
    if _in_kernel():
        from panel.config import panel_extension

        if "tabulator" not in panel_extension._loaded_extensions:
            pn.extension("tabulator")
        view = pn.panel(pipeline)
        try:
            bundle = view._repr_mimebundle_(include, exclude)
        except ImportError:
            # VS Code renders Panel through jupyter_bokeh, which may be missing
            bundle = None
        if bundle:
            return bundle
        # The live viewer has computed the summary, which is not run again.
        viewers = [
            v for v in (getattr(o, "_lumen_pipeline_viewer", None) for o in view.select(pmui.Column))
            if v is not None
        ]
        summary = viewers[0].summary if viewers else None
    else:
        summary = None
    summary = summary or summarize(pipeline)
    plain = f"Pipeline({summary.table!r}, {summary.source}, {summary.shape})"
    return {"text/plain": plain, "text/html": static_html(pipeline, summary)}


def _sql_block(sql: str) -> str:
    from panel_flowdash.ui.text import code_block

    fence, body = code_block(sql).split("\n", 1)
    return f"{fence}sql\n{body}"


class PipelineViewer(Viewer):
    """
    Inspect a :class:`lumen.Pipeline`: its provenance, schema, SQL and
    predicates, size, and a preview of its first rows.
    """

    pipeline = param.ClassSelector(class_=param.Parameterized, allow_None=True, doc="""
        The pipeline to inspect.""")

    preview_rows = param.Integer(default=PREVIEW_ROWS, bounds=(1, None), doc="""
        The most rows the preview displays.""")

    summary = param.ClassSelector(class_=PipelineSummary, allow_None=True, constant=True, doc="""
        What is shown about the pipeline, recomputed when it changes.""")

    controls = param.Boolean(default=False, doc="""
        Whether to show the widgets of the pipeline's filters and transforms
        beside the inspector, rebuilt when a list of them is replaced.""")

    def __init__(self, **params: Any):
        super().__init__(**params)
        self._watchers: list[weakref.finalize] = []
        self._component_watchers: list[weakref.finalize] = []
        self._table: Any = None
        self._layout = pmui.Column(sizing_mode="stretch_width", margin=(5, 10), css_classes=["lumen-pipeline-viewer"])
        # Panel keeps the layout, not the viewer, so the layout owns the
        # viewer: the viewer then lives exactly as long as its display.
        self._layout._lumen_pipeline_viewer = self
        self._controls = pn.Column(visible=False, margin=0)
        self._root = pn.Row(self._controls, self._layout, sizing_mode="stretch_width")
        self._watch_data()
        self._refresh()

    def _watch_data(self) -> None:
        # The pipeline only holds a weak reference to the viewer, so a viewer
        # nobody displays any more is collected and stops watching.
        for watcher in (*self._watchers, *self._component_watchers):
            watcher()
        self._watchers, self._component_watchers = [], []
        self._show_controls()
        pipeline = self.pipeline
        if pipeline is None or "data" not in pipeline.param:
            return
        ref = weakref.ref(self)
        lean = getattr(pipeline, "_lean", False)

        def refresh(data: Any = None) -> None:
            if (viewer := ref()) is not None:
                viewer._refresh(data)

        def updated(event: param.parameterized.Event) -> None:
            # The new data, so a pipeline that just computed it is not run again.
            refresh(event.new)

        # A filtered copy has no callbacks of its own, but it shares its
        # controls with the pipeline it came from, which the viewer follows,
        # rebinding to the new ones when a list of them is replaced.
        def changed(*events: Any) -> None:
            if pipeline.auto_update:
                refresh()
            else:
                pipeline._stale = True

        def replaced(*events: Any) -> None:
            if (viewer := ref()) is None:
                return
            viewer._show_controls()
            if lean:
                viewer._watch_components(pipeline, changed)
                changed()

        self._watch(pipeline, updated, "data")
        current = pipeline
        while current is not None:
            self._watch(current, replaced, ["filters", "transforms", "sql_transforms"])
            current = current.pipeline
        if not lean:
            return

        def apply(*events: Any) -> None:
            pipeline._stale = False
            if pipeline._param__private.values.get("data") is None:
                refresh()
                return
            # The data it holds is out of date: it is replaced once, which
            # refreshes the viewer, or dropped so it is computed when read.
            try:
                data = pipeline._compute_data(quiet=True)
            except Exception:
                pipeline._param__private.values["data"] = None
                refresh()
            else:
                pipeline.data = data

        self._watch(pipeline, apply, "update")
        self._watch_components(pipeline, changed)

    def _watch_components(self, pipeline: Pipeline, changed: Any) -> None:
        for watcher in self._component_watchers:
            watcher()
        self._component_watchers = []
        filters = pipeline.traverse("filters")
        for component in (*filters, *pipeline.traverse("transforms"), *pipeline.traverse("sql_transforms")):
            names = ["value"] if component in filters else list(component.param)
            self._watch(component, changed, names, self._component_watchers)

    def _watch(
        self, obj: param.Parameterized, callback: Any, names: str | list[str],
        watchers: list[weakref.finalize] | None = None,
    ) -> None:
        watcher = obj.param.watch(callback, names)
        (self._watchers if watchers is None else watchers).append(weakref.finalize(self, obj.param.unwatch, watcher))

    @param.depends("controls", watch=True)
    def _show_controls(self) -> None:
        panel = self.pipeline.control_panel if self.controls and self.pipeline is not None else None
        self._controls.objects = [panel] if panel else []
        self._controls.visible = bool(panel)

    @param.depends("pipeline", watch=True)
    def _pipeline_changed(self) -> None:
        self._watch_data()
        self._refresh()

    @param.depends("preview_rows", watch=True)
    def _preview_rows_changed(self) -> None:
        if getattr(self.pipeline, "_stale", False):
            # Edits wait for Apply, which refreshes with the new size.
            return
        frame = None if self.summary is None else self.summary.frame
        self._refresh(None if frame is None else frame.to_native())

    def _refresh(self, data: Any = None) -> None:
        from panel_flowdash.ui.text import text_typography

        pipeline = self.pipeline
        self._table = None
        if pipeline is None:
            with param.edit_constant(self):
                self.summary = None
            self._layout.objects = [text_typography("No pipeline", variant="body2", css_classes=["lumen-pipeline-empty"])]
            return
        summary = summarize(pipeline, data)
        with param.edit_constant(self):
            self.summary = summary
        self._layout.objects = [
            self._header(summary),
            *self._alerts(summary),
            pmui.Tabs(*self._tabs(pipeline, summary), sizing_mode="stretch_width", dynamic=True),
        ]

    def _header(self, summary: PipelineSummary) -> pmui.Column:
        from panel_flowdash.ui.text import text_typography

        items: list[Any] = [
            pmui.Row(
                text_typography(summary.table, variant="h6", margin=(0, 10, 0, 0), css_classes=["lumen-pipeline-table"]),
                text_typography(summary.shape, variant="body2", color="text.secondary",
                                css_classes=["lumen-pipeline-shape"], margin=(4, 0, 0, 0)),
                margin=0,
            ),
            text_typography(_provenance(summary), variant="caption", color="text.secondary",
                            css_classes=["lumen-pipeline-provenance"], margin=0),
        ]
        if summary.description:
            items.append(text_typography(summary.description, variant="body2", margin=(4, 0),
                                         css_classes=["lumen-pipeline-description"]))
        chips = [
            pmui.Chip(label=p, icon="filter_alt", size="small", variant="outlined", css_classes=["lumen-pipeline-predicate"])
            for p in summary.predicates
        ]
        chips += [pmui.Chip(label=s, size="small", css_classes=["lumen-pipeline-step"]) for s in summary.steps]
        if chips:
            items.append(pmui.FlexBox(*chips, gap="6px", margin=(6, 0)))
        return pmui.Column(*items, margin=(0, 0, 8, 0), sizing_mode="stretch_width")

    def _alerts(self, summary: PipelineSummary) -> list[Any]:
        from panel_flowdash.ui.text import text_alert

        return [text_alert(error, alert_type="warning", sizing_mode="stretch_width") for error in summary.errors]

    def _tabs(self, pipeline: Pipeline, summary: PipelineSummary) -> list[tuple[str, Any]]:
        from panel_flowdash.ui.text import markdown_pane

        tabs: list[tuple[str, Any]] = [("Preview", self._preview(pipeline, summary))]
        if summary.columns:
            tabs.append(("Schema", self._schema(summary)))
        if summary.sql:
            tabs.append(("SQL", markdown_pane(
                _sql_block(summary.sql), sizing_mode="stretch_width", max_height=360,
                styles={"overflow": "auto"}, css_classes=["lumen-pipeline-sql"],
            )))
        if summary.dataset is not None:
            tabs.append(("Dataset", pn.pane.HTML(summary.dataset._repr_html_(), sizing_mode="stretch_width")))
        return tabs

    def _preview(self, pipeline: Pipeline, summary: PipelineSummary) -> Any:
        from panel_flowdash.ui.text import text_alert, text_typography
        from panel_flowdash.views import Table

        if summary.rows == 0:
            return text_typography("No rows", variant="body2", css_classes=["lumen-pipeline-empty"], margin=10)
        # Fetched here, inside the error boundary, because the Table view
        # would show the exception's own message. The summary's frame is
        # that of a pipeline that does not run as one SQL statement.
        try:
            frame = _preview_frame(pipeline, summary, self.preview_rows)
        except Exception as e:
            return text_alert(_failure("load a preview", e), alert_type="warning", sizing_mode="stretch_width")
        if frame is None:
            return text_typography("No preview", variant="body2", css_classes=["lumen-pipeline-empty"], margin=10)
        self._table = Table(data=frame, row_limit=self.preview_rows)
        return pmui.Column(self._table, height=360, sizing_mode="stretch_width", margin=0, css_classes=["lumen-pipeline-preview"])

    def _schema(self, summary: PipelineSummary) -> pn.widgets.Tabulator:
        import pandas as pd

        fields, records = _schema_records(summary.columns)
        df = pd.DataFrame.from_records(records, columns=fields)
        return pn.widgets.Tabulator(
            df, disabled=True, show_index=False, layout="fit_data_stretch", sizing_mode="stretch_width",
            titles={f: f.title() for f in fields}, max_height=360, css_classes=["lumen-pipeline-schema"],
        )

    def __panel__(self) -> pmui.Column | pn.Row:
        return self._root if self.controls else self._layout


__all__ = ["ColumnInfo", "PipelineSummary", "PipelineViewer", "mimebundle", "static_html", "summarize"]
