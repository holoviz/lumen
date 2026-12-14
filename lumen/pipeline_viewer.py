"""
A lightweight inspector for a :class:`lumen.Pipeline`, used when a pipeline
is displayed in a notebook or with ``pn.panel(pipeline)``.

It shows where the data comes from, the column schema with the catalog's
labels and descriptions, the SQL the pipeline runs with its predicates, how
many rows (or which dimensions) the result has, and a preview drawn by
FlowDash's ``Table`` view, which reads at most ``preview_rows`` rows through
the pipeline's ``Queryable`` interface.

It reads the pipeline only through its public query surface and imports
nothing from ``lumen.views``, ``lumen.filters`` or ``lumen.state``.
"""
from __future__ import annotations

import html
import weakref

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import panel as pn
import panel_material_ui as pmui
import param
import sqlglot

from panel.viewable import Viewer

from .data import predicates as P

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
    columns: tuple[ColumnInfo, ...] = ()
    rows: int | None = None
    dims: dict[str, int] = field(default_factory=dict)
    variables: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    dataset: Any = field(default=None, repr=False, compare=False)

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
            parts.append(" × ".join(f"{name} {size:,}" for name, size in self.dims.items()))  # noqa: RUF001
        if self.rows is not None:
            parts.append(f"{self.rows:,} row{'' if self.rows == 1 else 's'}")
        parts.append(cols)
        return " · ".join(parts)


def _source_label(source: Any) -> str:
    if source is None:
        return "no source"
    label = type(source).__name__
    for attr in ("uri", "url", "root"):
        value = getattr(source, attr, None)
        if isinstance(value, str) and value:
            return f"{label} ({value})"
    return label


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


def summarize(pipeline: Pipeline) -> PipelineSummary:
    """
    Describe ``pipeline`` for display: its provenance, schema, SQL,
    predicates and size. Failures to read any one part are reported in
    ``errors`` rather than raised, so a broken source still shows what is
    known about it.
    """
    errors: list[str] = []
    source = pipeline.source
    dialect = P.normalize_dialect(getattr(source, "dialect", None))

    upstream = []
    parent = pipeline.pipeline
    while parent is not None:
        upstream.append(f"{parent.table} from {_source_label(parent.source)}")
        parent = parent.pipeline

    try:
        columns = tuple(
            ColumnInfo(
                name=meta.name, kind=meta.kind or "other", dtype=meta.dtype, label=meta.label,
                description=(meta.attrs or {}).get("description"), units=meta.units, role=meta.role,
            )
            for meta in pipeline.schema().values()
        )
    except Exception as e:
        columns = ()
        errors.append(f"Could not read the schema: {e}")

    try:
        sql = pipeline.compiled_sql()
        sql = None if sql is None else _pretty_sql(sql, dialect)
    except Exception as e:
        sql = None
        errors.append(f"Could not compile the SQL: {e}")

    dims: dict[str, int] = {}
    variables: tuple[str, ...] = ()
    dataset = None
    if hasattr(source, "to_dataset"):
        try:
            dataset = pipeline.to_dataset()
        except Exception as e:
            dataset = None
            errors.append(f"Could not read the dataset: {e}")
        if dataset is not None:
            dims = {str(k): int(v) for k, v in dataset.sizes.items()}
            variables = tuple(str(v) for v in dataset.data_vars)

    try:
        rows = pipeline.row_count()
    except Exception as e:
        rows = None
        errors.append(f"Could not count the rows: {e}")

    return PipelineSummary(
        table=pipeline.table,
        source=_source_label(source),
        description=_table_description(source, pipeline.table),
        upstream=tuple(upstream),
        steps=_steps(pipeline),
        predicates=tuple(_predicate_sql(p, dialect) for p in pipeline.predicates),
        sql=sql,
        columns=columns,
        rows=rows,
        dims=dims,
        variables=variables,
        errors=tuple(errors),
        dataset=dataset,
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
    try:
        frame = pipeline.to_frame(limit=rows)
    except Exception as e:
        parts.append(f"<p><em>{html.escape(f'Could not load a preview: {e}')}</em></p>")
    else:
        if len(frame):
            columns = [str(c) for c in frame.columns]
            records = [{c: v for c, v in zip(columns, row, strict=True)} for row in frame.iter_rows()]
            parts.append(f"<details open><summary>Preview</summary>{_html_table(columns, records)}</details>")
        else:
            parts.append("<p>No rows.</p>")
    return "\n".join(parts)


def _in_kernel() -> bool:
    """Whether code runs in a Jupyter kernel, where Panel output gets comms."""
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    try:
        return get_ipython().kernel is not None
    except AttributeError:  # no IPython at all, or a terminal IPython
        return False


def mimebundle(pipeline: Pipeline, include: Any = None, exclude: Any = None) -> Any:
    """
    The notebook display of ``pipeline``: the live inspector in a Jupyter
    kernel, and its static HTML anywhere else (or when Panel cannot render).
    """
    if _in_kernel():
        from panel.config import panel_extension

        if "tabulator" not in panel_extension._loaded_extensions:
            pn.extension("tabulator")
        try:
            bundle = PipelineViewer(pipeline=pipeline).__panel__()._repr_mimebundle_(include, exclude)
        except ImportError:
            # VS Code renders Panel through jupyter_bokeh, which may be missing
            bundle = None
        if bundle:
            return bundle
    summary = summarize(pipeline)
    plain = f"Pipeline({summary.table!r}, {summary.source}, {summary.shape})"
    return {"text/plain": plain, "text/html": static_html(pipeline, summary)}


class PipelineViewer(Viewer):
    """
    Inspect a :class:`lumen.Pipeline`: its provenance, schema, SQL and
    predicates, size, and a preview of its first rows.
    """

    pipeline = param.ClassSelector(class_=param.Parameterized, allow_None=True, doc="""
        The pipeline to inspect.""")

    preview_rows = param.Integer(default=PREVIEW_ROWS, bounds=(1, None), doc="""
        The most rows the preview reads from the pipeline.""")

    summary = param.ClassSelector(class_=PipelineSummary, allow_None=True, constant=True, doc="""
        What is shown about the pipeline, recomputed when it changes.""")

    def __init__(self, **params: Any):
        super().__init__(**params)
        self._data_watcher: weakref.finalize | None = None
        self._table: Any = None
        self._layout = pmui.Column(sizing_mode="stretch_width", margin=(5, 10), css_classes=["lumen-pipeline-viewer"])
        self._watch_data()
        self._refresh()

    def _watch_data(self) -> None:
        # The pipeline only holds a weak reference to the viewer, so a viewer
        # nobody displays any more is collected and stops watching.
        if self._data_watcher is not None:
            self._data_watcher()
            self._data_watcher = None
        if self.pipeline is None or "data" not in self.pipeline.param:
            return
        ref = weakref.ref(self)

        def refresh(*_events: Any) -> None:
            if (viewer := ref()) is not None:
                viewer._refresh()

        watcher = self.pipeline.param.watch(refresh, "data")
        self._data_watcher = weakref.finalize(self, self.pipeline.param.unwatch, watcher)

    @param.depends("pipeline", watch=True)
    def _pipeline_changed(self) -> None:
        self._watch_data()
        self._refresh()

    @param.depends("preview_rows", watch=True)
    def _refresh(self, *_events: Any) -> None:
        pipeline = self.pipeline
        self._table = None
        if pipeline is None:
            with param.edit_constant(self):
                self.summary = None
            self._layout.objects = [pmui.Typography("No pipeline", variant="body2", css_classes=["lumen-pipeline-empty"])]
            return
        summary = summarize(pipeline)
        with param.edit_constant(self):
            self.summary = summary
        self._layout.objects = [
            self._header(summary),
            *self._alerts(summary),
            pmui.Tabs(*self._tabs(pipeline, summary), sizing_mode="stretch_width", dynamic=True),
        ]

    def _header(self, summary: PipelineSummary) -> pmui.Column:
        items: list[Any] = [
            pmui.Row(
                pmui.Typography(summary.table, variant="h6", margin=(0, 10, 0, 0)),
                pmui.Typography(summary.shape, variant="body2", color="text.secondary",
                                css_classes=["lumen-pipeline-shape"], margin=(4, 0, 0, 0)),
                margin=0,
            ),
            pmui.Typography(_provenance(summary), variant="caption", color="text.secondary",
                            css_classes=["lumen-pipeline-provenance"], margin=0),
        ]
        if summary.description:
            items.append(pmui.Typography(summary.description, variant="body2", margin=(4, 0)))
        chips = [
            pmui.Chip(label=p, icon="filter_alt", size="small", variant="outlined", css_classes=["lumen-pipeline-predicate"])
            for p in summary.predicates
        ]
        chips += [pmui.Chip(label=s, size="small", css_classes=["lumen-pipeline-step"]) for s in summary.steps]
        if chips:
            items.append(pmui.FlexBox(*chips, gap="6px", margin=(6, 0)))
        return pmui.Column(*items, margin=(0, 0, 8, 0), sizing_mode="stretch_width")

    def _alerts(self, summary: PipelineSummary) -> list[Any]:
        return [pmui.Alert(object=error, alert_type="warning", sizing_mode="stretch_width") for error in summary.errors]

    def _tabs(self, pipeline: Pipeline, summary: PipelineSummary) -> list[tuple[str, Any]]:
        tabs: list[tuple[str, Any]] = [("Preview", self._preview(pipeline, summary))]
        if summary.columns:
            tabs.append(("Schema", self._schema(summary)))
        if summary.sql:
            tabs.append(("SQL", pn.pane.Markdown(
                f"```sql\n{summary.sql}\n```", sizing_mode="stretch_width", max_height=360,
                styles={"overflow": "auto"}, css_classes=["lumen-pipeline-sql"],
            )))
        if summary.dataset is not None:
            tabs.append(("Dataset", pn.pane.HTML(summary.dataset._repr_html_(), sizing_mode="stretch_width")))
        return tabs

    def _preview(self, pipeline: Pipeline, summary: PipelineSummary) -> Any:
        if summary.rows == 0:
            return pmui.Typography("No rows", variant="body2", css_classes=["lumen-pipeline-empty"], margin=10)
        from panel_flowdash.views import Table

        self._table = Table(data=pipeline, row_limit=self.preview_rows)
        return pmui.Column(self._table, height=360, sizing_mode="stretch_width", margin=0, css_classes=["lumen-pipeline-preview"])

    def _schema(self, summary: PipelineSummary) -> pn.widgets.Tabulator:
        import pandas as pd

        fields, records = _schema_records(summary.columns)
        df = pd.DataFrame.from_records(records, columns=fields)
        return pn.widgets.Tabulator(
            df, disabled=True, show_index=False, layout="fit_data_stretch", sizing_mode="stretch_width",
            titles={f: f.title() for f in fields}, max_height=360, css_classes=["lumen-pipeline-schema"],
        )

    def __panel__(self) -> pmui.Column:
        return self._layout


__all__ = ["ColumnInfo", "PipelineSummary", "PipelineViewer", "mimebundle", "static_html", "summarize"]
