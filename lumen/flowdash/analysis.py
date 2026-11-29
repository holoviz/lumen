"""
Lumen ``Analysis`` classes (``lumen/ai/analysis.py``) as a FlowDash node.

``AnalysisNode`` wraps host-registered ``Analysis`` subclasses or instances by
composition without modifying ``lumen/ai/analysis.py``. The host hands the
editor the analyses a dashboard may run under ``ANALYSES_KEY``
(``"lumen.analyses"``) in the editor's context (or via ``bind_analysis``), and a
node only names one of them by ``analysis``; it never imports classes from
dashboard YAML.

Depending on what ``Analysis.__call__`` returns, the node populates either its
``result`` (pipeline) and ``data`` outputs (for a ``Pipeline`` or ``DataFrame``)
or its ``view`` output and tile body (for a Lumen ``View``, Panel ``Viewable``,
or renderable object).
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import inspect
import logging
import re
import sys
import weakref

from collections.abc import Mapping, Sequence
from concurrent.futures import (
    ThreadPoolExecutor, TimeoutError as FutureTimeout,
)
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import pandas as pd
import panel as pn
import param

from panel_flowdash import dashboard_context, register
from panel_flowdash.dataflow_engine import failure_text
from panel_flowdash.util import is_failure

from ..pipeline import Pipeline
from ..sources.base import InMemorySource
from ..util import as_pandas, get_dataframe_schema, is_narwhals
from .access import (
    access_denied_analysis, authorized_analyses, can_access_analysis,
    parse_access, parse_access_spec,
)
from .checks import CheckDiagnostic, pipeline_columns
from .choices import palette_presets
from .nodes import (
    NODE_TIMEOUT, PIPELINE_TYPE, PREVIEW_ROWS, RESULT_LIMIT,
    GlobalFilterTarget, LumenNode, _clone, _pipeline_preview, _preview_frame,
    fetch, reads_as_data, refresh_provenance, row_ceiling,
)
from .project import (
    Problem, ProjectError, ProjectSection, Section, register_section,
)

if TYPE_CHECKING:
    from ..ai.analysis import Analysis

ANALYSIS_ID = "Lumen/analysis"
ANALYSES_KEY = "lumen.analyses"
ANALYSES_ACCESS_KEY = "lumen.analysis_access"

logger = logging.getLogger(__name__)

# Live AnalysisNodes per editor, refreshed when ``bind_analysis`` binds an analysis by name.
_ANALYSIS_NODES: weakref.WeakKeyDictionary[Any, weakref.WeakSet] = weakref.WeakKeyDictionary()

# Default timeout (seconds) for running an async Analysis hook synchronously from ``_resolve``.
ANALYSIS_TIMEOUT = 30

# Entries already warned about, since the host's analyses are normalized on every lookup.
_WARNED: set[tuple[str, int]] = set()


def _analysis_base() -> type[Analysis]:
    """Import ``Analysis`` lazily so importing ``lumen.flowdash`` needs no AI extras."""
    from ..ai.analysis import Analysis

    return Analysis


def _is_analysis(value: Any) -> bool:
    base = _analysis_base()
    return isinstance(value, base) or (isinstance(value, type) and issubclass(value, base))


def _entry_name(entry: Any) -> str:
    name = getattr(entry, "name", "")
    if isinstance(name, str) and name:
        return name
    return entry.__name__ if isinstance(entry, type) else type(entry).__name__


def _normalize_analyses(raw: Any) -> dict[str, Any]:
    """Normalize a mapping or sequence of ``Analysis`` classes/instances into ``{name: entry}``."""
    if not raw:
        return {}
    if isinstance(raw, Mapping):
        entries = [(str(name), entry) for name, entry in raw.items() if entry is not None]
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        entries = [(_entry_name(entry), entry) for entry in raw if entry is not None]
    else:
        return {}
    valid: dict[str, Any] = {}
    for name, entry in entries:
        if not name or not _is_analysis(entry):
            if (name, id(entry)) not in _WARNED:
                _WARNED.add((name, id(entry)))
                logger.warning("Ignoring non-Analysis entry %r in %s.", name, ANALYSES_KEY)
            continue
        valid[name] = entry
    return valid


def host_analyses(context: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """
    The ``Analysis`` classes or instances the host lets a dashboard run, by
    name, from ``context`` or else ``dashboard_context()``.
    """
    context = dashboard_context() if context is None else context
    raw = context.get(ANALYSES_KEY)
    if not raw:
        return {}
    return _normalize_analyses(raw)


def bound_analyses(editor: Any) -> dict[str, Any]:
    """The analyses bound in ``editor``'s context, by name."""
    return host_analyses(editor.context)


def bind_analysis(
    editor: Any,
    analysis: Any,
    name: str | None = None,
    *,
    access: Any = None,
) -> str:
    """
    Let ``Lumen/analysis`` nodes of ``editor`` run ``analysis`` under ``name``
    (defaulting to ``analysis.name``), refreshing any existing nodes naming it.
    Optional ``access`` accepts a ``Permission`` or an ``access:`` rule mapping.
    """
    if not _is_analysis(analysis):
        raise TypeError(f"Expected a Lumen Analysis subclass or instance, got {type(analysis).__name__}.")
    perm = parse_access_spec(access) if access is not None else None
    key = name or _entry_name(analysis)
    existing = host_analyses(editor.context)
    existing[key] = analysis
    editor.context[ANALYSES_KEY] = existing
    if perm is not None:
        raw_rules = editor.context.get(ANALYSES_ACCESS_KEY)
        rules = dict(raw_rules) if isinstance(raw_rules, Mapping) else {}
        if perm.is_empty:
            rules.pop(key, None)
        else:
            rules[key] = perm
        editor.context[ANALYSES_ACCESS_KEY] = rules
    for node in list(_ANALYSIS_NODES.get(editor, ())):
        if node.analysis == key:
            node._refresh()
    return key


def unbind_analysis(editor: Any, name: str) -> None:
    """Forget an analysis bound with ``bind_analysis``, refreshing any nodes naming it."""
    existing = host_analyses(editor.context)
    if name not in existing:
        return
    existing.pop(name, None)
    editor.context[ANALYSES_KEY] = existing
    raw_rules = editor.context.get(ANALYSES_ACCESS_KEY)
    if isinstance(raw_rules, Mapping) and name in raw_rules:
        rules = dict(raw_rules)
        rules.pop(name, None)
        editor.context[ANALYSES_ACCESS_KEY] = rules
    for node in list(_ANALYSIS_NODES.get(editor, ())):
        if node.analysis == name:
            node._refresh()


def missing_analysis(name: str, analyses: Mapping[str, Any], *, restricted: bool = False) -> str:
    """What an analysis node reports when the host provides only ``analyses``."""
    if analyses:
        return f"The app defines no analysis `{name}`; its analyses are: {', '.join(f'`{a}`' for a in sorted(analyses))}."
    if restricted:
        return f"The app defines no analysis `{name}` available to this session."
    return 'The app provides no Lumen analyses. Pass `analyses=[...]` to `build_routes`, or set `editor_options = {"context": {"lumen.analyses": {...}}}`.'


def analysis_param_names(entry: Any) -> list[str]:
    """
    The user-configurable parameter names of ``entry``, matching
    ``Analysis.controls()``: parameters defined on the subclass with
    non-negative precedence, excluding base ``Analysis`` internals.
    """
    base = _analysis_base()
    return [p for p in entry.param if p not in base.param and (entry.param[p].precedence is None or entry.param[p].precedence >= 0)]


def analysis_doc(entry: Any) -> str:
    """The cleaned docstring of an ``Analysis`` class or instance, or empty string."""
    cls = entry if isinstance(entry, type) else type(entry)
    doc = inspect.getdoc(cls) or ""
    if doc == inspect.getdoc(_analysis_base()):
        return ""
    return doc


def analysis_param_summary(entry: Any) -> list[str]:
    """Human-readable descriptions of each configurable parameter on ``entry``."""
    names = analysis_param_names(entry)
    cls = entry if isinstance(entry, type) else type(entry)
    is_instance = not isinstance(entry, type)
    field_params = set(getattr(cls, "_field_params", ()))
    summaries: list[str] = []
    for pname in names:
        pobj = entry.param[pname]
        parts: list[str] = []
        if pobj.doc:
            parts.append(" ".join(pobj.doc.split()))
        kind = type(pobj).__name__.lower()
        if pname in field_params:
            parts.append("column name")
        else:
            parts.append(kind)
        default = getattr(entry, pname) if is_instance else pobj.default
        if default is not None:
            parts.append(f"default {default!r}")
        if isinstance(pobj, param.Selector) and pobj.objects and pname not in field_params:
            opts = list(pobj.objects)[:10]
            parts.append(f"choices {opts}")
        if isinstance(pobj, (param.Number, param.Integer)) and pobj.bounds:
            lo, hi = pobj.bounds
            if lo is not None or hi is not None:
                parts.append(f"bounds [{lo}, {hi}]")
        summaries.append(f"{pname} ({'; '.join(parts)})")
    return summaries


def missing_columns(entry: Any, columns: Sequence[str]) -> list[str]:
    """Required column specs of ``entry`` that are not present in ``columns``."""
    col_set = set(columns)
    missing: list[str] = []
    for spec in getattr(entry, "columns", ()) or ():
        if isinstance(spec, tuple):
            if not any(c in col_set for c in spec):
                missing.append("one of (" + ", ".join(repr(c) for c in spec) + ")")
        elif spec not in col_set:
            missing.append(repr(spec))
    return missing


def build_analysis(
    entry: Any,
    params: Mapping[str, Any] | None = None,
    *,
    name: str | None = None,
    columns: Sequence[str] | None = None,
) -> Analysis:
    """
    Build a fresh ``Analysis`` instance from ``entry`` (class or configured
    instance), populating ``_field_params`` with ``columns`` and validating
    ``params`` against the subclass's declared public parameters.
    """
    label = name or _entry_name(entry)
    if params is not None and not isinstance(params, Mapping):
        raise ValueError(f"Parameters for analysis {label!r} must be a mapping, got {type(params).__name__}.")
    allowed = analysis_param_names(entry)
    given = dict(params or {})
    unknown = [k for k in given if k not in allowed]
    if unknown:
        hint = f"Its parameters are: {', '.join(allowed)}." if allowed else f"Analysis {label!r} takes no parameters."
        raise ValueError(f"Analysis {label!r} has no parameter {', '.join(map(repr, unknown))}. {hint}")

    cls = entry if isinstance(entry, type) else type(entry)
    instance = cls.instance()
    fields = [f for f in getattr(cls, "_field_params", ()) or () if f in instance.param]

    # Populate column-selector choices before applying params so Selector validation passes.
    if columns is not None:
        col_list = list(columns)
        for field in fields:
            if isinstance(instance.param[field], param.Selector):
                instance.param[field].objects = col_list

    # Preserve the columns and non-default values configured on a host-registered Analysis instance.
    if not isinstance(entry, type):
        if list(entry.columns) != list(instance.columns):
            with param.edit_constant(instance):
                instance.columns = list(entry.columns)
        for pname in allowed:
            if pname in given:
                continue
            val = getattr(entry, pname)
            if val != cls.param[pname].default:
                try:
                    setattr(instance, pname, val)
                except (ValueError, TypeError) as exc:
                    logger.debug("Dropped %s=%r configured on analysis %r: %s", pname, val, label, exc)

    for key, value in given.items():
        try:
            setattr(instance, key, value)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid value for parameter {key!r} of analysis {label!r}: {exc}") from exc
        if columns is not None and key in fields and not isinstance(instance.param[key], param.Selector):
            names = [value] if isinstance(value, str) else value if isinstance(value, (list, tuple)) else []
            if unknown := [n for n in names if n not in columns]:
                raise ValueError(
                    f"Parameter {key!r} of analysis {label!r} names column(s) {', '.join(map(repr, unknown))}, "
                    f"not in pipeline columns ({', '.join(columns) or 'none'})."
                )
    return instance


def _run_coroutine_sync(coro: Any, timeout: float = ANALYSIS_TIMEOUT) -> Any:
    """Run ``coro`` to completion from synchronous code without blocking an active loop."""
    pool = ThreadPoolExecutor(1)
    future = pool.submit(asyncio.run, coro)
    try:
        return future.result(timeout)
    except FutureTimeout:
        raise TimeoutError(f"Analysis did not finish within {timeout} seconds.") from None
    finally:
        pool.shutdown(wait=False)


async def check_analysis_applies(entry: Any, pipeline: Pipeline) -> bool:
    """Await ``entry.applies(pipeline)``, supporting both async and sync implementations."""
    result = entry.applies(pipeline)
    if inspect.isawaitable(result):
        return bool(await result)
    return bool(result)


def _check_applies_sync(entry: Any, pipeline: Pipeline, timeout: float = ANALYSIS_TIMEOUT) -> bool:
    # The base check only looks for the columns, which missing_columns already did.
    cls = entry if isinstance(entry, type) else type(entry)
    if getattr(cls.applies, "__func__", None) is _analysis_base().applies.__func__:
        return True
    result = entry.applies(pipeline)
    if inspect.isawaitable(result):
        return bool(_run_coroutine_sync(result, timeout=timeout))
    return bool(result)


def _slug_table(name: str) -> str:
    slug = re.sub(r"\W+", "_", name).strip("_").lower()
    return slug or "analysis_result"


def _frame_pipeline(frame: pd.DataFrame, name: str) -> Pipeline:
    """Wrap a DataFrame returned by an ``Analysis`` in an in-memory ``Pipeline``."""
    table = _slug_table(name)
    source = InMemorySource(tables={table: frame})
    schema = get_dataframe_schema(frame)["items"]["properties"] if len(frame.columns) else {}
    return Pipeline(source=source, table=table, schema=schema, data=frame, name=table)


@dataclass(frozen=True)
class AnalysisResult:
    """Classified output of one ``Analysis.__call__`` execution."""

    kind: Literal["pipeline", "data", "view", "empty"]
    pipeline: Pipeline | None = None
    data: pd.DataFrame | None = None
    view: Any = None
    # The row ceiling when the input reached it, so the analysis saw at most that many rows.
    capped_at: int | None = None
    # Whether the input is known to have more rows than ``capped_at``. An input of exactly that many
    # may still have been cut, since the nodes upstream stop at the same ceiling.
    input_has_more: bool = False
    # The row ceiling when the pipeline the analysis returned has more rows, so its data output is cut there.
    output_capped_at: int | None = None


def classify_result(raw: Any, analysis_name: str) -> AnalysisResult:
    """Classify the return value of ``Analysis.__call__`` into pipeline/data or view outputs."""
    from ..views.base import View as LumenView

    if raw is None:
        return AnalysisResult("empty")
    if isinstance(raw, Pipeline):
        return AnalysisResult("pipeline", pipeline=raw)
    if isinstance(raw, pd.DataFrame) or is_narwhals(raw):
        df = as_pandas(raw)
        return AnalysisResult("data", pipeline=_frame_pipeline(df, analysis_name), data=df)
    if isinstance(raw, LumenView):
        if getattr(raw, "_panel", None) is None:
            raw.update()
        return AnalysisResult("view", view=raw.panel)
    if isinstance(raw, pn.viewable.Viewable):
        return AnalysisResult("view", view=raw)
    return AnalysisResult("view", view=pn.panel(raw))


def _bounded_pipeline(pipeline: Pipeline, limit: int, timeout: float) -> Pipeline:
    """
    A copy of ``pipeline`` with its first ``limit`` rows, so the analysis
    shares ``fetch``'s cache and respects the host's row ceiling. One row
    past the limit is fetched, so ``_rows_past`` can tell whether the input
    has more without a second query.
    """
    rows = fetch(pipeline, limit + 1, timeout)
    return _clone(pipeline, data=rows.head(limit))


def _rows_past(pipeline: Pipeline, limit: int, timeout: float) -> int:
    """How many rows ``pipeline`` has up to one past ``limit``."""
    return len(fetch(pipeline, limit + 1, timeout))


def run_analysis(
    entry: Any,
    pipeline: Pipeline,
    params: Mapping[str, Any] | None = None,
    *,
    name: str | None = None,
    limit: int = RESULT_LIMIT,
    timeout: float = NODE_TIMEOUT,
) -> AnalysisResult:
    """
    Validate and execute ``entry`` on ``pipeline`` with ``params``, returning a
    classified :class:`AnalysisResult`.
    """
    if is_failure(pipeline):
        raise ValueError(f"The input failed: {failure_text(pipeline)}")
    if not isinstance(pipeline, Pipeline):
        raise ValueError(f"Expected a Lumen pipeline, got {type(pipeline).__name__}.")
    label = name or _entry_name(entry)
    columns = pipeline_columns(pipeline)
    if missing := missing_columns(entry, columns):
        raise ValueError(f"Analysis {label!r} requires column(s) {', '.join(missing)}, not in pipeline columns ({', '.join(columns) or 'none'}).")
    instance = build_analysis(entry, params, name=label, columns=columns)
    bounded = _bounded_pipeline(pipeline, limit, timeout)
    if not _check_applies_sync(entry, bounded, timeout=max(timeout, ANALYSIS_TIMEOUT)):
        raise ValueError(f"Analysis {label!r} does not apply to this pipeline.")
    # Fresh context dict so an analysis mutating context never alters editor state.
    context: dict[str, Any] = {
        "pipeline": bounded,
        "source": bounded.source,
        "table": bounded.table,
        "data": bounded.data,
    }
    raw = instance(bounded, context)
    if inspect.isawaitable(raw):
        raw = _run_coroutine_sync(raw, timeout=max(timeout, ANALYSIS_TIMEOUT))
    result = classify_result(raw, label)
    rows = _rows_past(pipeline, limit, timeout)
    cut = result.kind == "pipeline" and _rows_past(result.pipeline, limit, timeout) > limit
    return replace(result, capped_at=limit if rows >= limit else None, input_has_more=rows > limit,
                   output_capped_at=limit if cut else None)


def check_analysis_config(config: dict[str, Any], inputs: dict[str, Any]) -> Any:
    """
    Check a ``Lumen/analysis`` config without running the analysis: the named
    analysis must be registered by the host and permitted for the session, its
    parameters must be valid, and any required ``columns`` must exist on the
    connected pipeline.
    """
    name = config.get("analysis")
    if not name:
        return None
    context = dashboard_context()
    analyses = host_analyses(context)
    entry = analyses.get(name)
    if entry is not None and not can_access_analysis(name, context):
        return CheckDiagnostic(access_denied_analysis(name), field="analysis")
    if entry is None:
        return CheckDiagnostic(
            missing_analysis(name, authorized_analyses(context), restricted=bool(analyses)),
            field="analysis",
        )
    pipeline = inputs.get("pipeline")
    columns: list[str] | None = None
    if isinstance(pipeline, Pipeline) and not is_failure(pipeline):
        columns = pipeline_columns(pipeline)
        if missing := missing_columns(entry, columns):
            return CheckDiagnostic(
                f"Analysis {name!r} requires column(s) {', '.join(missing)}, not in pipeline columns ({', '.join(columns) or 'none'}).",
                field="analysis",
            )
    params = config.get("params")
    if params is not None and not isinstance(params, Mapping):
        return CheckDiagnostic("params must be a mapping of parameter names to values.", field="params")
    try:
        build_analysis(entry, params, name=name, columns=columns)
    except ValueError as exc:
        return CheckDiagnostic(str(exc), field="params")
    return None


def analysis_choices(config: dict[str, Any], inputs: dict[str, Any]) -> dict[str, Any]:
    """Offer the names of the analyses the host registered that the session may access."""
    analyses = authorized_analyses(dashboard_context())
    return {"analysis": sorted(analyses)} if analyses else {}


def analysis_presets(context: Mapping[str, Any]) -> list[dict[str, Any]]:
    """A ``Lumen/analysis`` palette entry per analysis the session may access."""
    presets = []
    for name, entry in authorized_analyses(context).items():
        doc = analysis_doc(entry)
        first_line = doc.splitlines()[0].strip() if doc else f"Run the {name} analysis on a pipeline."
        cols = [str(c) for c in (getattr(entry, "columns", ()) or ())]
        tooltip = f"Analysis {name}" + (f" (requires: {', '.join(cols)})" if cols else "")
        presets.append(
            {
                "title": f"{name} (analysis)",
                "description": first_line,
                "tooltip": tooltip,
                "tags": ["analysis", name],
                "config": {"analysis": name},
            }
        )
    return presets


def _track_analysis(node: LumenNode) -> None:
    if node.editor is not None:
        _ANALYSIS_NODES.setdefault(node.editor, weakref.WeakSet()).add(node)


@register(
    component=True,
    page=False,
    title="Lumen Analysis",
    icon="insights",
    description="Runs a host Analysis on a pipeline.",
    config=["analysis", "params"],
    check_config=check_analysis_config,
    config_choices=analysis_choices,
    requires=[{"key": "pipeline", "type": PIPELINE_TYPE, "required": True}],
    provides=[
        {"key": "result", "type": PIPELINE_TYPE},
        {"key": "data", "type": "DataFrame"},
        {"key": "view"},
    ],
    **palette_presets(analysis_presets),
)
class AnalysisNode(GlobalFilterTarget, LumenNode):
    pipeline = param.Parameter(doc="The upstream pipeline.")

    analysis = param.String(default="", doc="Name of an Analysis registered by the host.")

    params = param.Dict(default={}, doc="Parameter values passed to the selected Analysis.")

    _filter_inputs = ("pipeline",)

    def __init__(self, **params):
        self._filtered: tuple[Any, Any, AnalysisResult] | None = None
        super().__init__(**params)
        _track_analysis(self)

    def _filter_pipeline(self) -> Any:
        return self.pipeline

    @param.depends("pipeline", "analysis", "params", watch=True, on_init=True)
    def _refresh(self, *events):
        super()._refresh()

    def _resolve(self) -> AnalysisResult | None:
        if self.pipeline is None or not self.analysis:
            return None
        analyses = host_analyses(self._context)
        entry = analyses.get(self.analysis)
        if entry is not None and not can_access_analysis(self.analysis, self._context):
            raise PermissionError(access_denied_analysis(self.analysis))
        if entry is None:
            raise ValueError(
                missing_analysis(self.analysis, authorized_analyses(self._context), restricted=bool(analyses))
            )
        return run_analysis(
            entry,
            self.pipeline,
            self.params,
            name=self.analysis,
            limit=row_ceiling(self.editor),
        )

    @param.output(param.Parameter)
    @param.depends("_object", "_error")
    def result(self):
        result = self._value()
        if result is None or is_failure(result):
            return result
        return result.pipeline

    @param.output(param.DataFrame)
    @param.depends("_object", "_error")
    def data(self):
        result = self._value()
        if result is None or is_failure(result):
            return result
        if result.data is not None:
            return result.data
        if result.pipeline is not None:
            return fetch(result.pipeline, row_ceiling(self.editor))
        return None

    @param.output(param.Parameter)
    @param.depends("_object", "_error")
    def view(self):
        result = self._value()
        if result is None or is_failure(result):
            return result
        return result.view

    def _body(self):
        result = self._object
        if result is None:
            if self.pipeline is None:
                return pn.pane.Markdown("Waiting for a pipeline")
            return pn.pane.Markdown("Pick an analysis")
        if self._global_filters and isinstance(self.pipeline, Pipeline):
            try:
                result = self._filtered_result()
            except Exception as exc:
                return pn.pane.Alert(str(exc), alert_type="danger")
        if result.kind == "view":
            body = result.view
        elif result.kind == "data":
            body = pn.widgets.Tabulator(result.data.head(PREVIEW_ROWS), disabled=True, sizing_mode="stretch_both")
        elif result.kind == "pipeline":
            preview = fetch(result.pipeline, PREVIEW_ROWS)
            body = pn.widgets.Tabulator(preview, disabled=True, sizing_mode="stretch_both")
        else:
            return pn.pane.Markdown(f"{self.analysis}: no output")
        notes = []
        if result.capped_at is not None:
            notes.append(f"Ran on the first {result.capped_at:,} rows of the input.")
        if result.output_capped_at is not None:
            notes.append(f"Its output has more rows than the first {result.output_capped_at:,} it passes on.")
        if not notes:
            return body
        note = pn.pane.Markdown(" ".join(notes), styles={"font-size": "0.85em"}, margin=(0, 10))
        return pn.Column(note, body, sizing_mode="stretch_both")

    def __flowdash_provenance__(self, via: Sequence[Mapping[str, Any]] = ()) -> dict[str, str] | None:
        """
        A "first N rows" warning for the views reading the node's output when
        the host's row ceiling cut the rows the analysis ran on, or the rows
        of the pipeline it returned, so a chart or number fed from it says
        it may leave rows out. The label of the nodes upstream comes first,
        as a metric node's does when its own limit cuts it. An analysis
        that saw and passed on every row labels nothing, and the views keep
        the label of the nodes upstream.
        """
        result = self._object
        if self._error is not None or result is None:
            return None
        cut = result.capped_at or result.output_capped_at
        if cut is None or not reads_as_data(self.editor, via):
            return None
        reasons = []
        if result.capped_at is not None:
            more = "which has more" if result.input_has_more else "which may have more"
            reasons.append(f"ran on only the first {result.capped_at:,} rows of its input, {more}")
        if result.output_capped_at is not None:
            reasons.append(f"returned more than {result.output_capped_at:,} rows, of which only the first "
                           f"{result.output_capped_at:,} are passed on")
        detail = f"The {self.analysis} analysis {' and '.join(reasons)}, so its results may leave rows out."
        upstream = self._input_provenance()
        if upstream is None:
            return {"label": f"First {cut:,} rows", "kind": "capped", "icon": "warning", "level": "warning",
                    "detail": detail}
        return {"label": f"{upstream.label}, first {cut:,} rows", "kind": "capped", "icon": "warning",
                "level": "warning", "detail": f"{upstream.detail.rstrip()} {detail}".lstrip()}

    def _input_provenance(self) -> Any:
        """The provenance of the node's input, as the dashboard resolves it upstream, if any."""
        editor, node = self.editor, self.node_id()
        if editor is None or node is None or not hasattr(editor, "node_provenance"):
            return None
        source = next((e["source"] for e in editor._dataflow_graph.edges
                       if e["target"] == node and e["target_port"] == "pipeline"), None)
        found = editor.node_provenance(source) if source is not None else None
        return found[0] if found is not None else None

    @param.depends("_object", "_error", watch=True)
    def _provenance_changed(self):
        refresh_provenance(self)

    def _filtered_result(self) -> AnalysisResult:
        """
        The analysis run on the globally filtered input. An analysis is not a
        query the filters can be pushed into, so they apply to its input and
        it runs again; the result is kept until the node or the filters change.
        """
        cached = self._filtered
        if cached is not None and cached[0] is self._object and cached[1] is self._global_filters:
            return cached[2]
        analyses = host_analyses(self._context)
        entry = analyses.get(self.analysis)
        if entry is not None and not can_access_analysis(self.analysis, self._context):
            raise PermissionError(access_denied_analysis(self.analysis))
        if entry is None:
            raise ValueError(
                missing_analysis(self.analysis, authorized_analyses(self._context), restricted=bool(analyses))
            )
        result = run_analysis(
            entry, self._shown(self.pipeline), self.params, name=self.analysis, limit=row_ceiling(self.editor),
        )
        self._filtered = (self._object, self._global_filters, result)
        return result

    def __flowdash_preview__(self, output: str | None = None) -> Any:
        if self._error is not None or self._object is None:
            return None
        result: AnalysisResult = self._object
        if output == "view" or (output is None and result.kind == "view"):
            if result.kind != "view":
                return None
            capped = f", ran on the first {result.capped_at} rows" if result.capped_at else ""
            return f"{self.analysis} view ({type(result.view).__name__}{capped})"
        if output == "data" and result.data is not None:
            return _preview_frame(result.data.head(PREVIEW_ROWS), len(result.data))
        if result.pipeline is not None:
            return _pipeline_preview(self, result.pipeline)
        if result.data is not None:
            return _preview_frame(result.data.head(PREVIEW_ROWS), len(result.data))
        return f"{self.analysis}: no output"


# ---------------------------------------------------------------------------
# Analyses named on the command line and their access rules in the project file

# The project file's section of access rules for the host's analyses.
SECTION = "analyses"
_SECTION_EXAMPLE = "`analyses: {delay_profile: {access: {allow_groups: [analysts]}}}`"


def _import_target(target: str) -> Any:
    if target.endswith(".py") or "/" in target or "\\" in target:
        path = Path(target).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"There is no Python file {target!r} to read analyses from.")
        name = f"lumen_flowdash_analyses_{path.stem}_{abs(hash(str(path))):x}"
        if name in sys.modules:
            return sys.modules[name]
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[name]
            raise
        return module
    try:
        return importlib.import_module(target)
    except ModuleNotFoundError as exc:
        if exc.name != target and not target.startswith(f"{exc.name}."):
            raise
        raise ValueError(f"There is no module {target!r} to read analyses from.") from exc


def import_analyses(specs: Sequence[str]) -> dict[str, Any]:
    """
    The ``Analysis`` classes or instances ``specs`` name, by name, e.g. for
    ``lumen serve --flowdash --analysis``. Each spec is ``module:Name`` or
    ``path/to/file.py:Name``, or a module or file alone for every
    ``Analysis`` subclass it defines. A file is read by its path, a module
    by import.
    """
    base = _analysis_base()
    analyses: dict[str, Any] = {}
    for spec in specs:
        target, sep, attr = spec.rpartition(":")
        # A Windows path's drive, e.g. C:\x.py, is no attribute.
        if not sep or not attr.isidentifier():
            target, attr = spec, ""
        module = _import_target(target)
        if attr:
            if not hasattr(module, attr):
                raise ValueError(f"{target!r} has no {attr!r} for --analysis {spec!r}.")
            entries = [getattr(module, attr)]
            if not _is_analysis(entries[0]):
                raise ValueError(f"--analysis {spec!r} names {type(entries[0]).__name__}, not a Lumen Analysis.")
        else:
            entries = [
                value for value in vars(module).values()
                if isinstance(value, type) and issubclass(value, base) and value is not base
                and value.__module__ == module.__name__
            ]
            if not entries:
                raise ValueError(f"{target!r} defines no Lumen Analysis subclass for --analysis {spec!r}.")
        for entry in entries:
            analyses[_entry_name(entry)] = entry
    return analyses


def load_section(section: Section) -> dict[str, Any]:
    """
    The loader of the ``analyses:`` section: each host analysis's ``access:``
    rule, by name. The analyses themselves are given in code or on the
    command line, never by the file, so editing it imports nothing.
    """
    value = section.value
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ProjectError([section.problem((), f"The analyses section gives each analysis its access rule, e.g. {_SECTION_EXAMPLE}.")])
    problems: list[Problem] = []
    rules: dict[str, Any] = {}
    for name, spec in value.items():
        if not isinstance(spec, Mapping):
            problems.append(section.problem((name,), f"Analysis {name!r} takes `access:`, e.g. {_SECTION_EXAMPLE}."))
            continue
        for key in spec:
            if key != "access":
                problems.append(section.problem((name, key), f"Unknown key {key!r} of analysis {name!r}; it takes `access:`.", key=True))
        perm, access_problems = parse_access(spec.get("access"), section, (name, "access"))
        problems.extend(access_problems)
        if not perm.is_empty:
            rules[str(name)] = perm
    if problems:
        raise ProjectError(problems)
    if ANALYSES_KEY in section.context:
        known = host_analyses(section.context)
        # Section.warn logs the warning and keeps it in the project's warnings.
        report = section.warn
        for name in value:
            if str(name) not in known:
                report((name,), f"No analysis {name!r} is registered, so its access rule does nothing.", key=True)
    return rules


register_section(ProjectSection(SECTION, load_section))
