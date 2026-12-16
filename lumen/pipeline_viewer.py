"""
A lightweight inspector for a :class:`lumen.Pipeline`, used when a pipeline
is displayed in a notebook or with ``pn.panel(pipeline)``.

It shows where the data comes from, the column schema with the catalog's
labels and descriptions, the SQL the pipeline runs with its predicates, how
many rows (or which dimensions) the result has, and a preview drawn by
FlowDash's ``Table`` view, which displays up to ``preview_rows`` rows.

What it shows may end up in a saved notebook, so sources are named by their
type rather than their connection details and failures are named by their
exception type rather than their message, which drivers often fill with the
query or the connection string. The SQL is shown as the pipeline runs it,
so literals written into it, such as the rows of an inline ``VALUES`` table
or ``UNION``, are visible even when a filter excludes those rows.

It reads the pipeline only through its public query surface and imports
nothing from ``lumen.views``, ``lumen.filters`` or ``lumen.state``.
"""
from __future__ import annotations

import html
import weakref

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import narwhals as nw
import panel as pn
import panel_material_ui as pmui
import param
import sqlglot

from panel.viewable import Viewer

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
    dataset: Any = field(default=None, repr=False, compare=False)
    # The rows the preview shows: the whole result when it was materialized
    # (``partial`` False), else the first rows of one that runs as SQL.
    frame: Any = field(default=None, repr=False, compare=False)
    partial: bool = False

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


def summarize(
    pipeline: Pipeline, data: Any = None, error: Exception | None = None, rows: int = PREVIEW_ROWS,
    *, error_what: str = "compute the data", compiled_sql: tuple[bool, str | None] | None = None,
) -> PipelineSummary:
    """
    Describe ``pipeline`` for display: its provenance, schema, SQL,
    predicates, size and the rows of its preview. Failures to read any one
    part are reported in ``errors`` rather than raised, so a broken source
    still shows what is known about it.

    The size and preview come from ``data`` when given (the pipeline's new
    data), else the data it holds. Without either, a pipeline that runs as
    one SQL statement fetches its first ``rows`` rows and is counted in SQL
    only when there may be more; any other is computed without notifying
    failures or updating the pipelines it is chained on. ``error`` is a
    failure to compute the result, reported without running it again.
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

    if data is None and error is None:
        data = pipeline._held_data()
        if compiled_sql is None and data is not None:
            compiled_sql = pipeline._held_sql()

    compile_failed = False
    if compiled_sql is not None:
        compiled, raw_sql = compiled_sql
    else:
        try:
            raw_sql = pipeline.compiled_sql()
        except Exception as e:
            raw_sql = None
            errors.append(_failure("compile the SQL", e))
            compiled = False
            compile_failed = True
        else:
            compiled = raw_sql is not None
    sql = None if raw_sql is None else _pretty_sql(raw_sql, dialect)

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

    limit = rows
    frame = None
    partial = False
    count: int | None = None
    columns: tuple[ColumnInfo, ...] = ()
    if error is not None:
        errors.append(_failure(error_what, error))
    elif compile_failed:
        pass
    elif compiled and data is None:
        try:
            frame = pipeline.to_frame(limit=limit, _sql=raw_sql)
        except Exception as e:
            errors.append(_failure("load a preview", e))
        else:
            partial = len(frame) >= limit
            if partial:
                try:
                    count = pipeline.row_count(_sql=raw_sql)
                except Exception as e:
                    errors.append(_failure("count the rows", e))
            else:
                count = len(frame)
    else:
        try:
            frame = nw.from_native(pipeline._materialize() if data is None else data, eager_only=True)
            count = len(frame)
            if not compiled:
                columns = _output_columns(frame, catalog)
        except Exception as e:
            frame = None
            errors.append(_failure("compute the data", e))
    if compiled:
        columns = tuple(_column_info(meta) for meta in catalog.values())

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
        rows=count,
        dims=dims,
        variables=variables,
        errors=tuple(errors),
        dataset=dataset,
        frame=frame,
        partial=partial,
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


def static_html(pipeline: Pipeline, summary: PipelineSummary | None = None, rows: int = STATIC_PREVIEW_ROWS) -> str:
    """The inspector as static HTML, for front-ends without a Panel kernel."""
    summary = summary or summarize(pipeline, rows=rows)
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
    frame = None if summary.frame is None else summary.frame.head(rows)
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
    summary = summary or summarize(pipeline, rows=STATIC_PREVIEW_ROWS)
    plain = f"Pipeline({summary.table!r}, {summary.source}, {summary.shape})"
    return {"text/plain": plain, "text/html": static_html(pipeline, summary)}


class _SharedSummary:
    """
    The summary every viewer of one pipeline shows. It is computed once per
    update of the pipeline, or the failure to compute it, and given to all
    of them, so no viewer runs the pipeline itself and all show the same rows.

    A pipeline's new data is summarized as it is set. A filtered copy has
    no callbacks of its own but shares its controls with the pipeline it
    came from: their edits wait for Apply (or apply at once with
    ``auto_update``), which computes the copy's result here, replacing the
    data it holds.
    """

    def __init__(self, pipeline: Pipeline):
        self.pipeline = pipeline
        self.summary: PipelineSummary | None = None
        self._viewers: weakref.WeakSet = weakref.WeakSet()
        self._watchers: list[tuple[param.Parameterized, Any]] = []
        self._component_watchers: list[tuple[param.Parameterized, Any]] = []

    @classmethod
    def of(cls, pipeline: Pipeline) -> _SharedSummary:
        shared = getattr(pipeline, "_lumen_shared_summary", None)
        if shared is None:
            shared = pipeline._lumen_shared_summary = cls(pipeline)
        return shared

    @property
    def viewers(self) -> list[PipelineViewer]:
        return list(self._viewers)

    @property
    def rows(self) -> int:
        return max((v.preview_rows for v in self.viewers), default=PREVIEW_ROWS)

    def add(self, viewer: PipelineViewer) -> weakref.finalize:
        """Show the summary in ``viewer`` from now on, until the returned finalizer is called or it is collected."""
        if not self.viewers:
            self._bind()
        self._viewers.add(viewer)
        return weakref.finalize(viewer, self._discard, weakref.ref(viewer))

    def _discard(self, ref: weakref.ref) -> None:
        if (viewer := ref()) is not None:
            self._viewers.discard(viewer)
        if not self.viewers:
            self._unbind(self._watchers)
            self._unbind(self._component_watchers)
            if self._on_error in self.pipeline._error_watchers:
                self.pipeline._error_watchers.remove(self._on_error)
            self.summary = None

    def current(self, viewer: PipelineViewer) -> PipelineSummary:
        """The summary a viewer shows when it is created or needs more rows than the others."""
        pipeline = self.pipeline
        summary = self.summary
        if summary is not None and (
            pipeline._stale or not summary.partial or len(summary.frame) >= viewer.preview_rows
        ):
            return summary
        summary = summarize(pipeline, rows=self.rows)
        if pipeline._stale:
            # Edits not yet applied: the other viewers keep what they show.
            return summary
        self.publish(summary, exclude=viewer)
        return summary

    def publish(self, summary: PipelineSummary, exclude: PipelineViewer | None = None) -> None:
        self.summary = summary
        for viewer in self.viewers:
            if viewer is not exclude:
                viewer._show(summary)

    def _bind(self) -> None:
        pipeline = self.pipeline
        self._watch(pipeline, self._data_changed, "data")
        if self._on_error not in pipeline._error_watchers:
            pipeline._error_watchers.append(self._on_error)
        if not pipeline._lean:
            return
        self._watch(pipeline, self.apply, "update")
        current = pipeline
        while current is not None:
            self._watch(current, self._replaced, ["filters", "transforms", "sql_transforms"])
            current = current.pipeline
        self._watch_components()

    def _watch(self, obj: param.Parameterized, callback: Any, names: Any, watchers: list | None = None) -> None:
        (self._watchers if watchers is None else watchers).append((obj, obj.param.watch(callback, names)))

    @staticmethod
    def _unbind(watchers: list[tuple[param.Parameterized, Any]]) -> None:
        for obj, watcher in watchers:
            obj.param.unwatch(watcher)
        watchers.clear()

    def _watch_components(self) -> None:
        self._unbind(self._component_watchers)
        pipeline = self.pipeline
        filters = pipeline.traverse("filters")
        for component in (*filters, *pipeline.traverse("transforms"), *pipeline.traverse("sql_transforms")):
            names = ["value"] if component in filters else list(component.param)
            self._watch(component, self._changed, names, self._component_watchers)

    def _data_changed(self, event: param.parameterized.Event) -> None:
        if self.viewers:
            self.publish(summarize(
                self.pipeline, event.new, rows=self.rows, compiled_sql=self.pipeline._last_sql,
            ))

    def _on_error(
        self, stage: str, error: Exception, compiled_sql: tuple[bool, str | None] | None,
    ) -> None:
        if self.viewers:
            self.publish(summarize(
                self.pipeline, error=error, error_what=stage, compiled_sql=compiled_sql,
            ))

    def _changed(self, *events: Any) -> None:
        if self.pipeline.auto_update:
            self.apply()
        else:
            self.pipeline._stale = True

    def _replaced(self, *events: Any) -> None:
        self._watch_components()
        self._changed()

    def apply(self, *events: Any) -> None:
        """Compute the filtered copy's result once and show it, or its failure, in every viewer."""
        if not self.viewers:
            return
        pipeline = self.pipeline
        pipeline._stale = False
        values = pipeline._param__private.values
        if values.get("data") is None:
            pipeline._last_sql = None
            self.publish(summarize(pipeline, rows=self.rows))
            return
        # The data it holds is out of date: it is replaced, which publishes
        # the summary of the new data, or dropped so it is computed when read.
        pipeline._last_sql = None
        pipeline._last_error_stage = "compute the data"
        try:
            data = pipeline._compute_data(quiet=True)
        except Exception as e:
            values["data"] = None
            pipeline._data_valid = False
            compiled_sql = pipeline._last_sql if pipeline._last_sql is not None else (False, None)
            self.publish(summarize(
                pipeline, error=e, error_what=pipeline._last_error_stage or "compute the data",
                compiled_sql=compiled_sql,
            ))
        else:
            pipeline.data = data


def _sql_block(sql: str) -> str:
    from panel_flowdash.ui.text import code_block

    fence, body = code_block(sql).split("\n", 1)
    return f"{fence}sql\n{body}"


class PipelineViewer(Viewer):
    """
    Inspect a :class:`lumen.Pipeline`: its provenance, schema, SQL and
    predicates, size, and a preview of its first rows.

    The SQL tab shows the query as written, so literals inlined in it (the
    rows of a ``VALUES`` table or ``UNION``) are visible even when a filter
    excludes their rows from the preview.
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
        self._table: Any = None
        self._layout = pmui.Column(sizing_mode="stretch_width", margin=(5, 10), css_classes=["lumen-pipeline-viewer"])
        # Panel keeps the layout, not the viewer, so the layout owns the
        # viewer: the viewer then lives exactly as long as its display.
        self._layout._lumen_pipeline_viewer = self
        self._controls = pn.Column(visible=False, margin=0)
        self._root = pn.Row(self._controls, self._layout, sizing_mode="stretch_width")
        self._watch_data()
        self._refresh()

    @property
    def _shared(self) -> _SharedSummary | None:
        pipeline = self.pipeline
        if pipeline is None or "data" not in pipeline.param:
            return None
        return _SharedSummary.of(pipeline)

    def _watch_data(self) -> None:
        # The pipeline only holds a weak reference to the viewer, so a viewer
        # nobody displays any more is collected and stops watching.
        for watcher in self._watchers:
            watcher()
        self._watchers = []
        self._show_controls()
        if (shared := self._shared) is None:
            return
        self._watchers.append(shared.add(self))
        ref = weakref.ref(self)

        def replaced(*events: Any) -> None:
            if (viewer := ref()) is not None:
                viewer._show_controls()

        current = self.pipeline
        while current is not None:
            watcher = current.param.watch(replaced, ["filters", "transforms", "sql_transforms"])
            self._watchers.append(weakref.finalize(self, current.param.unwatch, watcher))
            current = current.pipeline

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
        self._refresh()

    def _refresh(self) -> None:
        shared = self._shared
        if shared is None:
            self._show(None)
        else:
            self._show(shared.current(self))

    def _show(self, summary: PipelineSummary | None) -> None:
        from panel_flowdash.ui.text import text_typography

        self._table = None
        with param.edit_constant(self):
            self.summary = summary
        if summary is None:
            self._layout.objects = [text_typography("No pipeline", variant="body2", css_classes=["lumen-pipeline-empty"])]
            return
        self._layout.objects = [
            self._header(summary),
            *self._alerts(summary),
            pmui.Tabs(*self._tabs(summary), sizing_mode="stretch_width", dynamic=True),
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

    def _tabs(self, summary: PipelineSummary) -> list[tuple[str, Any]]:
        from panel_flowdash.ui.text import markdown_pane

        tabs: list[tuple[str, Any]] = [("Preview", self._preview(summary))]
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

    def _preview(self, summary: PipelineSummary) -> Any:
        from panel_flowdash.ui.text import text_typography
        from panel_flowdash.views import Table

        if summary.rows == 0:
            return text_typography("No rows", variant="body2", css_classes=["lumen-pipeline-empty"], margin=10)
        if summary.frame is None:
            return text_typography("No preview", variant="body2", css_classes=["lumen-pipeline-empty"], margin=10)
        self._table = Table(data=summary.frame.head(self.preview_rows), row_limit=self.preview_rows)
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
