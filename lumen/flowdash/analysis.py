"""
Lumen ``Analysis`` classes (``lumen/ai/analysis.py``) as a FlowDash node.

``AnalysisNode`` wraps host-registered ``Analysis`` subclasses or instances by
composition without modifying ``lumen/ai/analysis.py``. The host hands the
editor the analyses a dashboard may run under ``ANALYSES_KEY``
(``"lumen.analyses"``) in the editor's context (or via ``bind_analysis``), and a
node only names one of them by ``analysis``; it never imports classes from
dashboard YAML.

An analysis receives its input as the type it declares, see ``input_kind``:
the global filters reach a pipeline first, as predicates its query applies,
and the rows it then fetches become the frame the analysis asks for, while
a lazy pipeline or a domain object passes through as it is. The node's
input also takes a frame or a domain object another node outputs, e.g.
an ``AnnData``, when the analysis declares it.

Depending on what ``Analysis.__call__`` returns, the node populates its
``result`` output (a pipeline, for a ``Pipeline`` or any Narwhals-compatible
frame, which FlowDash converts for inputs taking a DataFrame or a number),
its untyped ``object`` output (for a domain object, e.g. an ``AnnData`` or an
xarray ``Dataset``, passed on as it is) and its ``view`` output and tile body
(for a Panel ``Viewable`` or any other object Panel renders).
"""

from __future__ import annotations

import asyncio
import contextvars
import importlib
import importlib.util
import inspect
import logging
import numbers
import re
import sys
import types
import typing
import weakref

from collections.abc import Mapping, Sequence
from concurrent.futures import (
    ThreadPoolExecutor, TimeoutError as FutureTimeout,
)
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import narwhals as nw
import pandas as pd
import panel as pn
import param

from panel_flowdash import dashboard_context, register
from panel_flowdash.dataflow_engine import failure_text
from panel_flowdash.ui.text import escape_markdown, markdown_pane, text_alert
from panel_flowdash.util import is_failure

from ..pipeline import Pipeline
from ..sources.base import InMemorySource
from ..util import as_pandas, get_dataframe_schema, is_narwhals
from .access import (
    authorized_analyses, can_access_analysis, parse_access, parse_access_spec,
)
from .checks import CheckDiagnostic, pipeline_columns
from .documents_tables import (
    DENIED, _DocumentSource, checked_read, document_read, make_pipeline,
    require_access,
)
from .nodes import (
    NODE_TIMEOUT, PIPELINE_TYPE, PREVIEW_ROWS, RESULT_LIMIT,
    GlobalFilterTarget, LumenNode, _clone, _pipeline_preview, _preview_frame,
    bounded_count, data_table, fetch, reads_as_data, refresh_provenance,
    row_ceiling,
)
from .project import (
    Problem, ProjectError, ProjectSection, Section, register_section,
)

if TYPE_CHECKING:
    from ..analysis import Analysis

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
    """Import ``Analysis`` lazily, since it pulls in Panel's chat components."""
    from ..analysis import Analysis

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


def _differs(value: Any, default: Any) -> bool:
    """Whether ``value`` is not ``default``; a value without a plain equality, e.g. a DataFrame, differs unless it is it."""
    if value is default:
        return False
    try:
        return bool(value != default)
    except (TypeError, ValueError):
        return True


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
            if _differs(val, cls.param[pname].default):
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


# User coroutines may block the loop they run on, so each gets a loop of its own. The pool
# bounds the threads that analyses a timeout gave up on can hold.
_ANALYSIS_POOL = ThreadPoolExecutor(8, thread_name_prefix="lumen-analysis")


def _run_coroutine_sync(coro: Any, timeout: float = ANALYSIS_TIMEOUT) -> Any:
    """Run ``coro`` to completion from synchronous code without blocking an active loop."""
    future = _ANALYSIS_POOL.submit(contextvars.copy_context().run, asyncio.run, coro)
    try:
        return future.result(timeout)
    except FutureTimeout:
        # Only stops a call still queued behind busy workers; a running one keeps its thread
        if future.cancel():
            coro.close()
        raise TimeoutError(f"Analysis did not finish within {timeout} seconds.") from None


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


# The kinds of input an Analysis can declare, see ``input_kind``.
InputKind = Literal[
    "pipeline", "narwhals", "narwhals_lazy", "pandas", "polars", "polars_lazy", "arrow", "xarray", "object",
]

# Kinds by the module and name of the type, so optional libraries are only imported by the analyses using them.
_FRAME_KINDS: dict[tuple[str, str], InputKind] = {
    ("narwhals", "DataFrame"): "narwhals",
    ("narwhals", "LazyFrame"): "narwhals_lazy",
    ("pandas", "DataFrame"): "pandas",
    ("polars", "DataFrame"): "polars",
    ("polars", "LazyFrame"): "polars_lazy",
    ("pyarrow", "Table"): "arrow",
    ("xarray", "Dataset"): "xarray",
}

# Spellings of string annotations that cannot be resolved, e.g. of a type imported under TYPE_CHECKING.
_ANNOTATION_PREFIXES = {
    "nw": "narwhals", "narwhals": "narwhals", "pd": "pandas", "pandas": "pandas", "pl": "polars",
    "polars": "polars", "pa": "pyarrow", "pyarrow": "pyarrow", "xr": "xarray", "xarray": "xarray",
}


def _declared_input(entry: Any) -> Any:
    """
    The type ``entry`` declares for its input: the annotation of the first
    argument of its ``__call__``, else the type of a parameter of that
    name (``param.DataFrame`` or a ``param.ClassSelector``'s class), else
    None. An annotation that cannot be resolved stays a string.
    """
    cls = entry if isinstance(entry, type) else type(entry)
    call = cls.__call__
    try:
        arguments = [
            p for p in inspect.signature(call).parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
    except (TypeError, ValueError):
        return None
    if len(arguments) < 2:
        return None
    argument = arguments[1]
    annotation = None if argument.annotation is inspect.Parameter.empty else argument.annotation
    if isinstance(annotation, str):
        try:
            annotation = typing.get_type_hints(call).get(argument.name, annotation)
        except Exception:
            pass
    if annotation is None and argument.name in cls.param:
        parameter = cls.param[argument.name]
        if isinstance(parameter, param.DataFrame):
            annotation = pd.DataFrame
        elif isinstance(parameter, param.ClassSelector) and isinstance(parameter.class_, type):
            annotation = parameter.class_
    return annotation


def _kind_of(annotation: Any) -> tuple[InputKind, Any]:
    if isinstance(annotation, str):
        head, _, name = annotation.strip().rpartition(".")
        module = _ANNOTATION_PREFIXES.get(head.split(".")[0]) if head else None
        return _FRAME_KINDS.get((module, name), "pipeline"), None
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(annotation) if a is not type(None)]
        # A Pipeline arm wins, so the analysis gets the lazy pipeline, whatever order the arms are in.
        kinds = [_kind_of(a) for a in args]
        return next((k for k in kinds if k[0] == "pipeline"), kinds[0] if kinds else ("pipeline", None))
    if annotation is None or annotation in (typing.Any, object) or not isinstance(annotation, type):
        return "pipeline", None
    if issubclass(annotation, Pipeline) or getattr(annotation, "_is_protocol", False):
        return "pipeline", None
    for klass in annotation.__mro__:
        kind = _FRAME_KINDS.get((klass.__module__.split(".")[0], klass.__name__))
        if kind is not None:
            return kind, annotation
    return "object", annotation


def input_kind(entry: Any) -> tuple[InputKind, Any]:
    """
    What ``entry`` takes as its input, see ``_declared_input``, and the
    type it declares: ``"pipeline"`` (the default, for ``Pipeline``, a
    ``Queryable`` or no declaration) gets the pipeline itself; a Narwhals,
    pandas or Polars ``DataFrame`` or ``LazyFrame``, or a PyArrow
    ``Table``, gets the pipeline's rows in that type; an xarray
    ``Dataset`` gets the gridded data of the pipeline's source; and any
    other type is a domain object, e.g. ``AnnData``, passed as it is.
    """
    return _kind_of(_declared_input(entry))


def _as_frame(data: Any, kind: InputKind) -> Any:
    """``data``, any Narwhals-compatible frame, as the frame ``kind`` names."""
    frame = nw.from_native(data)
    if kind == "narwhals_lazy":
        return frame.lazy() if isinstance(frame, nw.DataFrame) else frame
    if isinstance(frame, nw.LazyFrame):
        frame = frame.collect()
    if kind == "narwhals":
        return frame
    if kind == "pandas":
        return frame.to_pandas()
    if kind == "arrow":
        return frame.to_arrow()
    polars = frame.to_polars()
    return polars.lazy() if kind == "polars_lazy" else polars


def _is_frame(value: Any) -> bool:
    return isinstance(value, pd.DataFrame) or is_narwhals(nw.from_native(value, pass_through=True))


def _frame_pipeline(frame: pd.DataFrame, name: str) -> Pipeline:
    """Wrap a DataFrame returned by an ``Analysis`` in an in-memory ``Pipeline``."""
    table = _slug_table(name)
    source = InMemorySource(tables={table: frame})
    schema = get_dataframe_schema(frame)["items"]["properties"] if len(frame.columns) else {}
    return Pipeline(source=source, table=table, schema=schema, data=frame, name=table)


@dataclass(frozen=True)
class AnalysisResult:
    """Classified output of one ``Analysis.__call__`` execution."""

    kind: Literal["pipeline", "data", "object", "view", "empty"]
    pipeline: Pipeline | None = None
    data: pd.DataFrame | None = None
    view: Any = None
    # A domain object the analysis returned, e.g. an AnnData or an xarray Dataset, passed on as it is.
    value: Any = None
    # The row ceiling when the input reached it, so the analysis saw at most that many rows.
    capped_at: int | None = None
    # Whether the input is known to have more rows than ``capped_at``. An input of exactly that many
    # may still have been cut, since the nodes upstream stop at the same ceiling.
    input_has_more: bool = False
    # The row ceiling when the pipeline the analysis returned has more rows, so its data output is cut there.
    output_capped_at: int | None = None


def classify_result(raw: Any, analysis_name: str) -> AnalysisResult:
    """
    Classify the return value of ``Analysis.__call__``: a ``Pipeline`` is
    passed on, any Narwhals-compatible frame (pandas, Polars, PyArrow,
    Narwhals) becomes a pipeline over its rows, and anything Panel renders
    is the view. A domain object, an xarray ``Dataset`` or any other object
    Panel can only print, e.g. an ``AnnData``, is passed on as it is and
    shown by Panel.
    """
    if raw is None:
        return AnalysisResult("empty")
    if isinstance(raw, Pipeline):
        return AnalysisResult("pipeline", pipeline=raw)
    if _is_frame(raw):
        df = as_pandas(nw.from_native(raw, pass_through=True))
        return AnalysisResult("data", pipeline=_frame_pipeline(df, analysis_name), data=df)
    if isinstance(raw, pn.viewable.Viewable):
        return AnalysisResult("view", view=raw)
    pane = pn.panel(raw)
    plain = isinstance(raw, (str, bytes, numbers.Number, Mapping, Sequence)) or hasattr(raw, "__panel__")
    if _is_xarray(raw) or (isinstance(pane, pn.ui.Str) and not plain):
        return AnalysisResult("object", view=pane, value=raw)
    return AnalysisResult("view", view=pane)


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
    """How many rows ``pipeline`` has up to one past ``limit``, counted by a SQL source rather than fetched."""
    return bounded_count(pipeline, limit + 1, timeout)


def _is_xarray(value: Any) -> bool:
    return type(value).__module__.split(".")[0] == "xarray"


def _refusal(kind: InputKind, declared: Any, value: Any, label: str) -> str | None:
    """Why an analysis taking ``kind`` cannot run on ``value``, or None if it can."""
    if isinstance(value, Pipeline):
        if kind == "object":
            return f"Analysis {label!r} takes a {declared.__name__}, not a Lumen pipeline."
        return None
    if kind == "object" and isinstance(value, declared):
        return None
    if _is_frame(value) and kind not in ("object", "xarray"):
        return None
    if kind == "xarray" and _is_xarray(value):
        return None
    takes = "a Lumen pipeline" if kind == "pipeline" else getattr(declared, "__name__", kind)
    return f"Analysis {label!r} takes {takes}, got {type(value).__name__}."


def _frame_columns(value: Any) -> list[str]:
    return list(nw.from_native(value).collect_schema().names())


def _input_columns(entry: Any, value: Any, label: str) -> list[str] | None:
    """The columns of ``value`` as the input ``entry`` takes, if it is a table, read without fetching rows."""
    kind, declared = input_kind(entry)
    if refusal := _refusal(kind, declared, value, label):
        raise ValueError(refusal)
    if isinstance(value, Pipeline):
        return pipeline_columns(value)
    if _is_frame(value) and kind not in ("object", "xarray"):
        return _frame_columns(value)
    return None


def _analysis_input(
    entry: Any, value: Any, label: str, limit: int, timeout: float,
) -> tuple[Any, dict[str, Any], list[str] | None]:
    """
    The input ``entry`` takes, see ``input_kind``, made from ``value``, the
    context it is called with, and the columns it has, if it is a table.
    A pipeline's rows are fetched once, with its predicates, up to the
    host's row ceiling; a frame or domain object from another node passes
    through when it is what the analysis takes, a frame converted to it.
    """
    kind, declared = input_kind(entry)
    if refusal := _refusal(kind, declared, value, label):
        raise ValueError(refusal)
    if isinstance(value, Pipeline):
        context: dict[str, Any] = {"pipeline": value, "source": value.source, "table": value.table}
        columns = pipeline_columns(value)
        if kind == "xarray":
            dataset = value.to_dataset()
            if dataset is None:
                raise ValueError(f"Analysis {label!r} takes an xarray Dataset, which this pipeline does not hold.")
            return dataset, dict(context, data=dataset), columns
        bounded = _bounded_pipeline(value, limit, timeout)
        context.update(pipeline=bounded, source=bounded.source, table=bounded.table)
        if kind == "pipeline":
            return bounded, dict(context, data=bounded.data), columns
        frame = _as_frame(bounded.data, kind)
        return frame, dict(context, data=frame), columns
    if _is_frame(value) and kind not in ("object", "xarray"):
        columns = _frame_columns(value)
        if kind == "pipeline":
            pipeline = _frame_pipeline(as_pandas(nw.from_native(value)), label)
            return pipeline, {"pipeline": pipeline, "source": pipeline.source, "table": pipeline.table,
                              "data": pipeline.data}, columns
        frame = _as_frame(value, kind)
        return frame, {"data": frame}, columns
    return value, {"data": value}, None


def run_analysis(
    entry: Any,
    pipeline: Any,
    params: Mapping[str, Any] | None = None,
    *,
    name: str | None = None,
    limit: int = RESULT_LIMIT,
    timeout: float = NODE_TIMEOUT,
) -> AnalysisResult:
    """
    Validate and execute ``entry`` on ``pipeline`` with ``params``, returning a
    classified :class:`AnalysisResult`. ``pipeline`` is a Lumen pipeline, or
    a frame or domain object the analysis takes, see ``_analysis_input``.
    """
    if is_failure(pipeline):
        raise ValueError(f"The input failed: {failure_text(pipeline)}")
    label = name or _entry_name(entry)
    with checked_read(pipeline):
        return _run_analysis(entry, pipeline, params, label, limit, timeout)


def _run_analysis(entry: Any, pipeline: Any, params: Mapping[str, Any] | None, label: str,
                  limit: int, timeout: float) -> AnalysisResult:
    read = document_read(pipeline)
    if read:
        session = read.context

        def permitted():
            return can_access_analysis(label, session) and host_analyses(session).get(label) is entry

        read = read.narrow(permitted)
        read.require()
    # Checked before the input's rows are fetched, which a wrong column or parameter would waste.
    columns = _input_columns(entry, pipeline, label)
    if columns is not None and (missing := missing_columns(entry, columns)):
        raise ValueError(f"Analysis {label!r} requires column(s) {', '.join(missing)}, not in the input columns ({', '.join(columns) or 'none'}).")
    instance = build_analysis(entry, params, name=label, columns=columns)
    data, context, columns = _analysis_input(entry, pipeline, label, limit, timeout)
    if isinstance(context.get("pipeline"), Pipeline):
        if not _check_applies_sync(entry, context["pipeline"], timeout=max(timeout, ANALYSIS_TIMEOUT)):
            raise ValueError(f"Analysis {label!r} does not apply to this pipeline.")
    raw = instance(data, context)
    if inspect.isawaitable(raw):
        raw = _run_coroutine_sync(raw, timeout=max(timeout, ANALYSIS_TIMEOUT))
    result = classify_result(raw, label)
    if read and result.kind in ("view", "object"):
        # The graph would retain an unguarded object after its parent is revoked.
        raise PermissionError("Document analyses must return tabular results.")
    if read and result.pipeline is not None:
        # A returned frame is already materialized. Don't query the unconfined
        # InMemorySource that classify_result creates for ordinary projects.
        if result.data is not None:
            frame = result.data
        else:
            parent = document_read(result.pipeline)
            if not parent or parent.revoked is not read.revoked:
                raise PermissionError(DENIED)
            read = read.narrow(*parent.checks)
            frame = as_pandas(nw.from_native(fetch(result.pipeline, limit + 1, timeout)))
        table = _slug_table(label)
        source = _DocumentSource.from_frame(read, table, frame.head(limit))
        guarded = make_pipeline(source=source, table=table, name=table, data=frame.head(limit))
        result = AnalysisResult("pipeline", pipeline=guarded)
        cut = len(frame) > limit
    else:
        cut = result.kind == "pipeline" and _rows_past(result.pipeline, limit, timeout) > limit
    if not isinstance(pipeline, Pipeline) or input_kind(entry)[0] == "xarray":
        # An xarray analysis reads the pipeline's whole dataset, which no row ceiling cuts.
        return replace(result, output_capped_at=limit if cut else None)
    rows = _rows_past(pipeline, limit, timeout)
    if read:
        read.require()
    return replace(result, capped_at=limit if rows >= limit else None, input_has_more=rows > limit,
                   output_capped_at=limit if cut else None)


def check_analysis_config(config: dict[str, Any], inputs: dict[str, Any]) -> Any:
    """
    Check a ``Lumen/analysis`` config without running the analysis: the named
    analysis must be registered by the host and permitted for the session, its
    parameters must be valid, and any required ``columns`` must exist on the
    connected input, which must be what the analysis takes, see ``input_kind``.
    """
    name = config.get("analysis")
    if not name:
        return None
    context = dashboard_context()
    analyses = host_analyses(context)
    entry = analyses.get(name)
    # An analysis the session may not use is reported like one that does not exist
    if entry is None or not can_access_analysis(name, context):
        return CheckDiagnostic(
            missing_analysis(name, authorized_analyses(context), restricted=bool(analyses)),
            field="analysis",
        )
    pipeline = inputs.get("pipeline")
    columns: list[str] | None = None
    if pipeline is not None and not is_failure(pipeline):
        try:
            require_access(pipeline, context)
        except PermissionError:
            return CheckDiagnostic(DENIED, field="pipeline")
        if refusal := _refusal(*input_kind(entry), pipeline, name):
            return CheckDiagnostic(refusal, field="analysis")
        if isinstance(pipeline, Pipeline):
            columns = pipeline_columns(pipeline)
        elif _is_frame(pipeline):
            columns = _frame_columns(pipeline)
        if columns is not None and (missing := missing_columns(entry, columns)):
            return CheckDiagnostic(
                f"Analysis {name!r} requires column(s) {', '.join(missing)}, not in the input columns ({', '.join(columns) or 'none'}).",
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
    description=(
        "Runs a host Analysis on a pipeline, or on the frame or domain object (e.g. an AnnData) the "
        "analysis declares it takes. Its `result` feeds a view, a table or a KPI as they take it; "
        "`object` is a domain object the analysis returns, e.g. an AnnData or an xarray Dataset, "
        "for another analysis; `view` is the view the analysis draws, if it draws one."
    ),
    config=["analysis", "params"],
    check_config=check_analysis_config,
    config_choices=analysis_choices,
    requires=[{"key": "pipeline", "type": PIPELINE_TYPE, "label": "Input", "required": True}],
    provides=[
        {"key": "result", "type": PIPELINE_TYPE, "label": "Result"},
        {"key": "object", "label": "Object"},
        {"key": "view"},
    ],
    port_aliases={"data": ("result", "DataFrame")},
    palette_presets=analysis_presets,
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

    def _denied(self) -> bool:
        if super()._denied():
            return True
        if self._object is not None and document_read(self.pipeline):
            try:
                require_access(self._object.pipeline, self._context)
            except PermissionError:
                return True
        return False

    @param.depends("pipeline", "analysis", "params", watch=True, on_init=True)
    def _refresh(self, *events):
        # An analysis fetches its input and may compute for a while.
        if self.pipeline is not None and self.analysis:
            self._refresh_off_loop()
        else:
            super()._refresh()

    def _resolve(self) -> AnalysisResult | None:
        if self.pipeline is None or not self.analysis:
            return None
        analyses = host_analyses(self._context)
        entry = analyses.get(self.analysis)
        # An analysis the session may not use is reported like one that does not exist
        if entry is None or not can_access_analysis(self.analysis, self._context):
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

    @param.output(param.Parameter)
    @param.depends("_object", "_error")
    def object(self):
        result = self._value()
        if result is None or is_failure(result):
            return result
        return result.value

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
                return pn.ui.Markdown("Waiting for an input")
            return pn.ui.Markdown("Pick an analysis")
        if self._global_filters and isinstance(self.pipeline, Pipeline):
            try:
                result = self._filtered_result()
            except Exception as exc:
                return text_alert(str(exc), severity="error")
        if result.kind in ("view", "object"):
            body = result.view
        elif result.kind == "data":
            body = data_table(result.data.head(PREVIEW_ROWS))
        elif result.kind == "pipeline":
            preview = fetch(result.pipeline, PREVIEW_ROWS)
            body = data_table(preview)
        else:
            return markdown_pane(f"{escape_markdown(self.analysis)}: no output")
        return body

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
        if editor is None or node is None:
            return None
        source = next((e["source"] for e in editor.node_inputs(node, "pipeline")), None)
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
        if self._denied():
            self._filtered = None
            raise PermissionError(DENIED)
        cached = self._filtered
        if cached is not None and cached[0] is self._object and cached[1] is self._global_filters:
            return cached[2]
        analyses = host_analyses(self._context)
        entry = analyses.get(self.analysis)
        # An analysis the session may not use is reported like one that does not exist
        if entry is None or not can_access_analysis(self.analysis, self._context):
            raise ValueError(
                missing_analysis(self.analysis, authorized_analyses(self._context), restricted=bool(analyses))
            )
        result = run_analysis(
            entry, self._shown(self.pipeline), self.params, name=self.analysis, limit=row_ceiling(self.editor),
        )
        self._filtered = (self._object, self._global_filters, result)
        return result

    def __flowdash_preview__(self, output: str | None = None) -> Any:
        if self._error is not None or self._object is None or self._denied():
            return None
        result: AnalysisResult = self._object
        if result.kind == "object" and output in (None, "object"):
            return f"{self.analysis} result ({type(result.value).__name__})"
        if output == "object" or (output == "result" and result.kind == "object"):
            return None
        if output == "view" or (output is None and result.kind == "view"):
            if result.kind not in ("view", "object"):
                return None
            capped = f", ran on the first {result.capped_at} rows" if result.capped_at else ""
            return f"{self.analysis} view ({type(result.view).__name__}{capped})"
        if result.data is not None:
            return _preview_frame(result.data.head(PREVIEW_ROWS), len(result.data))
        if result.pipeline is not None:
            return _pipeline_preview(self, result.pipeline)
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
