"""
Lumen sources, tables, filters, SQL queries and metrics as FlowDash nodes,
drawn by FlowDash's built-in views (see ``lumen.flowdash.views``).

Edges between these nodes carry a Lumen ``Source`` or ``Pipeline`` rather
than a DataFrame, so a query placed on a SQL node runs in the source's
engine, and the filters and row limit of table and filter nodes become part
of the query the source runs rather than being applied after fetching. Table
and filter nodes fetch nothing themselves: rows are fetched where they are
needed, by a data node (the boundary to components that take a DataFrame),
a view node or a tile preview. Each node resolves its Lumen object once per
change and every output reads that object.

Source and table nodes never build a source from their config: the host
hands the editor the sources a dashboard may use, by ref, in the editor's
context under ``"lumen.sources"`` (``FlowDash(context={"lumen.sources":
{...}})``, or ``bind_source`` on an editor that exists), and a node only
names one of them by ``ref``. Whoever edits a dashboard can therefore only
point it at sources the host chose, never open a new connection. A node
whose ref is bound later picks the source up then. A table node names its
source by ``ref`` itself, so one node reads a table; a source node is for
SQL nodes and for table nodes that share it through its output.

The host also sets how many rows a query of these nodes may return
(``set_row_ceiling``); a node's ``limit`` can lower that, never raise it.
"""
from __future__ import annotations

import asyncio
import copy
import dataclasses
import datetime as dt
import decimal
import hashlib
import logging
import math
import os
import threading
import time
import weakref

from collections import OrderedDict
from collections.abc import (
    Callable, Iterable, Iterator, Mapping, Sequence,
)
from concurrent.futures import (
    Future, ThreadPoolExecutor, TimeoutError as FutureTimeout,
)
from contextlib import contextmanager
from contextvars import ContextVar
from decimal import Decimal
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import panel as pn
import param
import sqlglot
import yaml

from narwhals.dependencies import is_polars_dataframe
from panel.viewable import Viewer
from panel_flowdash import (
    Choices, current_dashboard, current_node_id, dashboard_context,
    preview_off_loop, register, register_converter, register_port_type,
    request_filters,
)
from panel_flowdash.dataflow_engine import failure_text
from panel_flowdash.selection import SELECTION_TYPE, Selection
from panel_flowdash.ui.text import (
    code_span, escape_markdown, markdown_pane, text_alert,
)
from panel_flowdash.util import is_failure

from ..data import predicates as P
from ..data.predicates import Range
from ..data.relations import OuterRelations
from ..data.sql import _legal_order, is_sql_server
from ..data.utils import ANSI_ESCAPE
from ..pipeline import (
    ROW_CEILING, Pipeline, SQLPlan, distinct_sql,
)
from ..sources.base import BaseSQLSource, QueryTimeoutError, Source
from ..sources.duckdb import DuckDBSource
from ..transforms.sql import (
    NO_BOOLEAN_LITERALS, MetricAggregate, SQLCount, SQLLimit, SQLMinMax,
    SQLTransform,
)
from ..util import geometry_columns, get_dataframe_schema, run_sync
from .access import (
    access_denied_metric, access_denied_source, authorized_metrics,
    authorized_sources, authorized_tables, can_access_metric,
    can_access_source, can_access_table, restricted_tables, sql_access_denied,
)
from .audit import (
    in_session, query_source_of, reads_from, record_query, session_document,
)
from .checks import (
    CheckDiagnostic, _engine_error, _read, _tables_token, _unverified,
    check_filter_config, check_query, check_source_config, check_sql_config,
    check_table_config, forget_probes, pipeline_columns,
)
from .choices import (
    filter_choices, forget_distinct, metric_choices, metric_presets,
    palette_presets, parameter_choices, pipeline_column_types, source_choices,
    source_presets, table_choices, table_presets,
)
from .contracts import (
    DATA_ID, FILTER_ID, METRIC_ID, PARAMETER_ID, SOURCE_ID, SQL_ID, TABLE_ID,
    SourceContract,
)
from .data import parsed_tables
from .documents_tables import (
    DENIED, DOCUMENT_ENGINES, checked_read, confined, document_project,
    document_read, make_pipeline, require_access,
)
from .metrics import (
    METRICS_KEY, Metric, MetricError, MetricPreFilter, Query, aggregate,
    bind_sql, coerce_dimension_values, column_kind, default_limit,
    metrics_page, prepare, table_columns, table_sql,
)
from .redact import redact_spec
from .results import (
    derive, expand, is_derived, merge, not_a_source, root_of,
)

logger = logging.getLogger(__name__)

SOURCE_TYPE = register_port_type("lumen.Source")
# Its columns come from the schema, so the inspector offers them without fetching rows.
PIPELINE_TYPE = register_port_type("lumen.Pipeline", columns=pipeline_column_types)

# The forms a query's or metric's result had as outputs of their own, which
# saved dashboards may still connect; FlowDash converts the result to each.
RESULT_FORMS = {
    "pipeline": "result",
    "data": ("result", "DataFrame"),
    "value": ("result", "Number"),
}

# The key of the editor context the host puts its sources in, by ref.
SOURCES_KEY = "lumen.sources"
# The key of further names of those sources, ``{alias: ref}``, e.g. the positional
# refs ``lumen serve`` gave before its refs were stable.
SOURCE_ALIASES_KEY = "lumen.source_aliases"

# Rows a SQL node keeps in memory and a table, filter or data node lets the source
# return, unless the host sets another ceiling.
RESULT_LIMIT = ROW_CEILING
# The highest ceiling: queries ask for one row past it to tell a cut result, and a SQL LIMIT is a 64-bit integer.
MAX_ROW_CEILING = 2**63 - 2
# Seconds a query placed by add_sql may run; it runs off the event loop.
QUERY_TIMEOUT = 30
# Rows a table or filter node shows in its own preview.
PREVIEW_ROWS = 50
# Seconds a query may run when a node resolves it itself, e.g. after set_config or an
# import: that happens in a synchronous watcher, which blocks the event loop meanwhile.
NODE_TIMEOUT = 5

_CEILINGS: weakref.WeakKeyDictionary[Any, int] = weakref.WeakKeyDictionary()
_SOURCE_NODES: weakref.WeakKeyDictionary[Any, weakref.WeakSet] = weakref.WeakKeyDictionary()
# Results the caller already ran, by source and statement, seen only by the code it runs
# within, so another session running the same query neither takes nor reads them.
_PRIMED: ContextVar[dict[tuple[int, str], Any] | None] = ContextVar("lumen_primed_results", default=None)


@dataclasses.dataclass
class _Fetched:
    """The largest fetch of one pipeline. Only a view's truncation probe can read past limit."""

    requested: int = 0
    limit: int = 0
    data: Any = None


_FETCHED: weakref.WeakKeyDictionary[Pipeline, _Fetched] = weakref.WeakKeyDictionary()
# A copy of a pipeline a view reads sorted or limited to some columns, with the pipeline it copies.
_COPY_OF: weakref.WeakKeyDictionary[Pipeline, weakref.ref] = weakref.WeakKeyDictionary()
# How many rows the largest fetch of a copy of a pipeline read, by the pipeline.
_COPY_ROWS: weakref.WeakKeyDictionary[Pipeline, int] = weakref.WeakKeyDictionary()
# What a SQL or metric node's result source is made of, ``derive``'s arguments, and the
# source once it is first read. The entry lives on the pipeline because it refers back to
# it: as a WeakKeyDictionary value it kept every pipeline and its DuckDB threads alive.
_RESULT_ATTR = "_flowdash_result_source"
_RESULT_PIPELINES: weakref.WeakSet[Pipeline] = weakref.WeakSet()
_RESULT_LOCK = threading.Lock()


def _set_result_entry(pipeline: Pipeline, entry: list) -> None:
    setattr(pipeline, _RESULT_ATTR, entry)
    _RESULT_PIPELINES.add(pipeline)


def _result_entry(pipeline: Any) -> list | None:
    return getattr(pipeline, _RESULT_ATTR, None) if isinstance(pipeline, Pipeline) else None


# The column dimensions of a structured metric pipeline, by name: the column each one
# is and its kind, so a global filter on one its result lacks filters the rows it aggregates.
_METRIC_DIMENSIONS: weakref.WeakKeyDictionary[Pipeline, dict[str, tuple[str, str | None]]] = (
    weakref.WeakKeyDictionary()
)

# Rows and filter options shared by the pipelines of one session that run the same SQL
# on one source, e.g. sibling views under a global filter. They are held per session
# document, so they go with the session and a new session queries afresh; outside a
# session nothing is shared, and neither is anything read from a source with
# ``cache_data`` off or one that reads such a source. Each source's entries reset when
# it or a source it reads reloads, redefines its tables or is forgotten.
_COLUMN_VALUES_CACHE_SIZE = 128
_FETCHED_SQL_CACHE_SIZE = 32
# Bytes of shared rows a session keeps per source; a larger result is not shared.
_FETCHED_SQL_CACHE_BYTES = 64 * 2**20
_SOURCE_CACHE_LOCK = threading.Lock()
_COLUMN_VALUES = "column_values"
_FETCHED_SQL = "fetched_sql"
_SESSION_CACHES: weakref.WeakKeyDictionary[Any, dict[str, weakref.WeakKeyDictionary]] = (
    weakref.WeakKeyDictionary()
)
# Bumped when a source's shared entries are dropped, so a read that started earlier
# cannot store its rows afterwards.
_GENERATIONS: weakref.WeakKeyDictionary[Source, int] = weakref.WeakKeyDictionary()
# Metric column schemas from LIMIT 0 queries, shared across sessions per root source
# while the source's token, caches and write revision stay unchanged.
_METRIC_SCHEMA_CACHE_SIZE = 512
_METRIC_SCHEMAS: weakref.WeakKeyDictionary[Source, OrderedDict[tuple, tuple[tuple, dict[str, Any]]]] = (
    weakref.WeakKeyDictionary()
)
# The shared entries each pipeline's rows went into or came from, so replacing the
# pipeline drops them without rebuilding its SQL on what may be an obsolete source.
_SHARED_KEYS: weakref.WeakKeyDictionary[Pipeline, list[tuple[weakref.ref, Any]]] = (
    weakref.WeakKeyDictionary()
)
# Bumped when a pipeline is replaced, so a fetch of it still running, e.g. a card's
# preview, cannot share its rows after the replaced pipeline's entries were dropped.
_PUBLISH_TOKENS: weakref.WeakKeyDictionary[Pipeline, int] = weakref.WeakKeyDictionary()


def _lineage(source: Any) -> list[Source]:
    """``source``, the host source it derives from and the source its query runs on."""
    if not isinstance(source, Source):
        return []
    found = {id(source): source}
    upstream = query_source_of(source)
    for item in (root_of(source), upstream, root_of(upstream)):
        if isinstance(item, Source):
            found.setdefault(id(item), item)
    return list(found.values())


def _cache_state(source: Any) -> tuple | None:
    """
    What the shared entries of ``source`` are valid for: the generation,
    data cache and tables of each source in its lineage. None when one of
    them has ``cache_data`` off, so nothing is shared. Call it holding
    ``_SOURCE_CACHE_LOCK``.
    """
    lineage = _lineage(source)
    if not lineage or not all(getattr(s, "cache_data", True) for s in lineage):
        return None
    return tuple((_GENERATIONS.get(s, 0), getattr(s, "_cache", None), _tables_token(s)) for s in lineage)


def source_token(source: Any) -> tuple[tuple, tuple] | None:
    """
    ``_cache_state`` of ``source`` split into a hashable token, which
    changes when its tables change or its shared entries are dropped, and
    the data caches of its lineage, to compare by identity since a cleared
    cache is replaced; None when it has caching off.
    """
    with _SOURCE_CACHE_LOCK:
        state = _cache_state(source)
    if state is None:
        return None
    return tuple((generation, tables) for generation, _, tables in state), tuple(cache for _, cache, _ in state)


def _same_state(a: tuple | None, b: tuple | None) -> bool:
    if a is None or b is None or len(a) != len(b):
        return False
    # The data cache by identity: a source that reloads replaces it.
    return all(x[0] == y[0] and x[1] is y[1] and x[2] == y[2] for x, y in zip(a, b, strict=True))


def _source_cache(kind: str, source: Any, state: tuple | None, create: bool = False) -> OrderedDict | None:
    """
    The current session's ``kind`` cache for ``source`` while it is valid
    for ``state``, see ``_cache_state``, or None outside a session or with
    caching off. Call it holding ``_SOURCE_CACHE_LOCK``.
    """
    doc = session_document()
    if doc is None or state is None or not _same_state(state, _cache_state(source)):
        return None
    stores = _SESSION_CACHES.get(doc)
    if stores is None:
        if not create:
            return None
        stores = _SESSION_CACHES[doc] = {}
    store = stores.setdefault(kind, weakref.WeakKeyDictionary())
    entry = store.get(source)
    if entry is None or not _same_state(entry[0], state):
        if entry is not None:
            del store[source]
        if not create:
            return None
        cache: OrderedDict = OrderedDict()
        store[source] = (state, cache)
        return cache
    return entry[1]


def _remember_shared(pipeline: Pipeline, cache: OrderedDict, key: Any) -> None:
    keys = _SHARED_KEYS.setdefault(pipeline, [])
    if not any(ref() is cache and k == key for ref, k in keys):
        keys.append((weakref.ref(cache), key))


def _bounded_set(cache: OrderedDict, key: Any, value: Any, max_size: int) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > max_size:
        cache.popitem(last=False)


def _isolated(frame: Any) -> Any:
    """
    Copy pandas and Polars frames, leaving other results untouched.
    The pandas copy is deep even where pandas copies on write:
    ``Series.array`` and ``to_numpy`` hand out the shared storage itself,
    and writing to it bypasses copy-on-write.
    """
    if is_polars_dataframe(frame):
        return frame.clone()
    if not isinstance(frame, pd.DataFrame):
        return frame
    result = frame.copy(deep=True)
    # pandas copies the object array, but not the lists, dicts or arrays in its cells.
    for i, dtype in enumerate(frame.dtypes):
        if pd.api.types.is_object_dtype(dtype):
            values = frame.iloc[:, i].to_numpy()
            if pd.api.types.infer_dtype(values, skipna=True) not in _SCALAR_KINDS:
                result.isetitem(i, copy.deepcopy(values))
    return result


# What ``pd.api.types.infer_dtype`` calls a column of immutable scalars, which
# ``memory_usage(deep=True)`` measures in full.
_SCALAR_KINDS = frozenset({
    "empty", "string", "bytes", "integer", "floating", "mixed-integer-float", "decimal",
    "complex", "boolean", "datetime64", "datetime", "date", "timedelta64", "timedelta",
    "time", "period", "interval",
})


def _frame_bytes(frame: Any) -> int | None:
    """
    The bytes ``frame`` holds, or None when they cannot be measured: a
    column of lists, dicts or other objects, whose contents ``memory_usage``
    does not count and which a copy would share with every reader, or a
    geometry column, which ``memory_usage`` counts as one pointer per row.
    """
    if not isinstance(frame, pd.DataFrame):
        return None
    try:
        if geometry_columns(frame):
            return None
        for values in (frame.index, *(frame.iloc[:, i] for i in range(frame.shape[1]))):
            if values.dtype == object and pd.api.types.infer_dtype(values, skipna=True) not in _SCALAR_KINDS:
                return None
        return int(frame.memory_usage(index=True, deep=True).sum())
    except Exception:
        return None


def _forget_source_caches(source: Any) -> None:
    """Drop every session's cached rows and filter options of ``source`` and the sources it reads."""
    lineage = _lineage(source)
    if not lineage:
        return
    with _SOURCE_CACHE_LOCK:
        for target in lineage:
            _GENERATIONS[target] = _GENERATIONS.get(target, 0) + 1
            _METRIC_SCHEMAS.pop(target, None)
        for stores in list(_SESSION_CACHES.values()):
            for store in stores.values():
                for target in lineage:
                    store.pop(target, None)


# Marks a table that only keeps a name an earlier release gave a served file, so
# saved queries still read it; listings leave it out. Derived sources copy it.
LEGACY_TABLE = "/* lumen.flowdash: earlier name */"


def add_legacy_tables(source: Source, names: Mapping[str, str]) -> None:
    """Let queries on a DuckDB ``source`` read its table ``names[name]`` as ``name`` too, unlisted."""
    connection = getattr(source, "_connection", None)
    if connection is None or not names:
        return
    for name, table in names.items():
        connection.execute(f'CREATE OR REPLACE VIEW "{name}" AS SELECT * FROM "{table}"')
    source.tables = {**source.tables, **{name: f'SELECT * FROM "{table}" {LEGACY_TABLE}' for name, table in names.items()}}


# The file each table of a served data files' source reads, by table.
_SERVED_FILES: weakref.WeakKeyDictionary[Source, dict[str, str]] = weakref.WeakKeyDictionary()


def set_served_files(source: Source, files: Mapping[str, str]) -> None:
    """Record the file, as given, that each table of ``source`` reads."""
    _SERVED_FILES[source] = dict(files)


def served_file(source: Source, table: str) -> str | None:
    """The file, as given, that ``table`` of a served ``source`` reads, if it reads one."""
    return _SERVED_FILES.get(source, {}).get(table)


def listed_tables(source: Source) -> list[str]:
    """The tables of ``source`` to list, without those that only keep an earlier name."""
    declared = getattr(source, "tables", None)
    tables = source.get_tables()
    if not isinstance(declared, dict):
        return tables
    return [t for t in tables if not (isinstance(declared.get(t), str) and LEGACY_TABLE in declared[t])]


def bind_source(editor: Any, source: Source, ref: str = "data") -> str:
    """
    Let source nodes of ``editor`` whose ``ref`` is ``ref`` use ``source``,
    including nodes already placed, by adding it to the editor's context.
    Returns the ref.
    """
    if document_read(source) or document_project(editor.context):
        sources = {**(editor.context.get(SOURCES_KEY) or {}), ref: source}
        if not all(confined(s) for s in sources.values()):
            raise PermissionError("Document projects require confined, independent query engines.")
        # Removing the last publication must not relax the rest of the session.
        editor.context[DOCUMENT_ENGINES] = True
    editor.context.setdefault(SOURCES_KEY, {})[ref] = source
    _refresh_ref(editor, ref)
    _context_changed(editor)
    return ref


def _refresh_ref(editor, ref):
    aliases = editor.context.get(SOURCE_ALIASES_KEY) or {}
    for node in list(_SOURCE_NODES.get(editor, ())):
        if ref in (node.ref, aliases.get(node.ref)):
            node._refresh()


def unbind_source(editor: Any, ref: str) -> None:
    """Forget a source bound with ``bind_source``."""
    source = editor.context.get(SOURCES_KEY, {}).pop(ref, None)
    # Only document withdrawal must clear results from nodes already on the canvas.
    if document_read(source):
        _refresh_ref(editor, ref)
    _context_changed(editor)


def _context_changed(editor: Any) -> None:
    """Tell ``editor`` its context changed in place, so its palette offers the bound sources' presets."""
    if isinstance(editor, param.Parameterized) and "context" in editor.param:
        editor.param.trigger("context")


def bound_sources(editor: Any) -> dict[str, Source]:
    return host_sources(editor.context)


def host_sources(context: Mapping[str, Any] | None = None) -> dict[str, Source]:
    """
    The sources the host lets a dashboard use, by ref, from ``context``
    or else ``dashboard_context()``. A node looks one up by ref with
    ``lookup_source``.
    """
    context = dashboard_context() if context is None else context
    sources = dict(context.get(SOURCES_KEY) or {})
    if document_project(context):
        return {ref: source for ref, source in sources.items() if can_access_source(source, context)}
    return sources


def lookup_source(ref: str, context: Mapping[str, Any] | None = None) -> Source | None:
    context = dashboard_context() if context is None else context
    source = _raw_source(ref, context)
    if source is not None and document_project(context) and not can_access_source(source, context):
        return None
    return source


def _raw_source(ref: str, context: Mapping[str, Any] | None = None) -> Source | None:
    """
    The host source ``ref`` names in ``context`` (or ``dashboard_context()``):
    the source of that ref, or else of the ref it is an alias of.
    """
    context = dashboard_context() if context is None else context
    sources = context.get(SOURCES_KEY) or {}
    if ref in sources:
        return sources[ref]
    alias = (context.get(SOURCE_ALIASES_KEY) or {}).get(ref)
    return sources.get(alias) if isinstance(alias, str) else None


def host_metrics(context: Mapping[str, Any] | None = None) -> Mapping[str, Metric]:
    """
    The metrics the host lets a dashboard use, by name, from ``context`` or
    else ``dashboard_context()``: one snapshot of the ``MetricSet`` under
    ``METRICS_KEY``, which an admin's save does not change while it is read.
    """
    context = dashboard_context() if context is None else context
    metrics = context.get(METRICS_KEY)
    snapshot = getattr(metrics, "snapshot", None)
    return snapshot() if callable(snapshot) else (metrics or {})


def missing_metric(name: str, metrics: Mapping[str, Metric]) -> str:
    if metrics:
        return f"The app defines no metric `{name}`; its metrics are: {', '.join(f'`{m}`' for m in metrics)}."
    return (
        "The app defines no metrics. Define them in the `metrics:` section of the project file "
        "(`flowdash.yaml`, or `lumen serve --project FILE`)."
    )


def missing_source(ref: str, sources: Mapping[str, Source]) -> str:
    """What a source node naming ``ref`` reports when the host provides only ``sources``."""
    if sources:
        return f"The app provides no source `{ref}`; its sources are: {', '.join(f'`{r}`' for r in sorted(sources))}."
    return (
        "The app provides no Lumen sources. Serve the data with `lumen serve <data>`, "
        "or set `editor_options = {\"context\": {\"lumen.sources\": {\"data\": source}}}` "
        "in the FlowDash project's `__init__.py`."
    )


def missing_table(source: Source, table: str, context: Mapping[str, Any] | None = None) -> str:
    """
    What a node naming ``table`` of ``source`` reports when the source has no
    such table or the session may not read it: the same message either way,
    listing only the tables the session may read.
    """
    tables = authorized_tables(source, context)
    return f"The source has no table {table!r}. Its tables are: {', '.join(sorted(tables))}."


def set_row_ceiling(editor: Any, rows: int) -> None:
    """Let the SQL nodes of ``editor`` keep up to ``rows`` rows instead of ``RESULT_LIMIT``, at most ``MAX_ROW_CEILING``."""
    _CEILINGS[editor] = min(rows, MAX_ROW_CEILING)


def row_ceiling(editor: Any) -> int:
    return _CEILINGS.get(editor, RESULT_LIMIT) if editor is not None else RESULT_LIMIT


def effective_limit(editor: Any, limit: int | None) -> int:
    ceiling = row_ceiling(editor)
    return ceiling if limit is None else min(limit, ceiling)


def result_sql(source: BaseSQLSource, sql: str, limit: int = RESULT_LIMIT) -> str:
    """The statement for ``sql`` capped at ``limit`` rows."""
    return SQLLimit(limit=limit, write=source.dialect, pretty=True, identify=False).apply(sql)


def sql_node_statement(source: BaseSQLSource, sql: str, limit: int) -> str:
    """Include the view's probe row in both the executed statement and its priming key."""
    return result_sql(source, sql, limit + 1)


def python_value(value: Any) -> Any:
    """
    ``value`` with numpy scalars, also inside lists and tuples, turned into
    Python ones; datetime64 and timedelta64 become ``datetime`` and
    ``timedelta``, which SQL renders as timestamps and pandas compares.
    """
    if isinstance(value, np.datetime64):
        return pd.Timestamp(value).to_pydatetime()
    if isinstance(value, np.timedelta64):
        return pd.Timedelta(value).to_pytimedelta()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return type(value)(python_value(v) for v in value)
    return value


@contextmanager
def primed_result(source: BaseSQLSource, sql: str, frame: Any) -> Iterator[None]:
    """
    Hand the next SQL node in the block the result the caller already
    fetched with ``sql_node_statement(root, statement, limit)``, including the
    truncation probe. On a result source, use ``expand`` to get the root
    source and statement.
    """
    if document_read(source):
        yield
        return
    key = (id(root_of(source)), sql)
    primed, token = _PRIMED.get(), None
    if primed is None:
        primed = {}
        token = _PRIMED.set(primed)
    # A block within another adds to its results, so a result taken inside is gone outside too
    previous = primed.get(key)
    primed[key] = frame
    try:
        yield
    finally:
        if previous is None:
            primed.pop(key, None)
        else:
            primed[key] = previous
        if token is not None:
            _PRIMED.reset(token)


def execute(source: BaseSQLSource, sql: str, timeout: float = QUERY_TIMEOUT) -> Any:
    """Run ``sql`` on ``source``, stopping it after ``timeout`` seconds."""
    with checked_read(source):
        if not document_read(source) and (primed := (_PRIMED.get() or {}).pop((id(source), sql), None)) is not None:
            return primed
        return source.execute_with_deadline(sql, timeout)


def compile_sql(source: Source, sql: str, table: str, limit: int = RESULT_LIMIT,
                timeout: float = NODE_TIMEOUT, *, context: Mapping[str, Any] | None = None,
                node: str | None = None) -> Pipeline:
    """
    A pipeline whose table is ``sql`` evaluated by ``source``'s engine, with
    at most ``limit`` rows and one extra row cached for truncation checks.
    The query runs once with a timeout of ``timeout`` seconds.

    The table is the full statement and the cap the pipeline's last SQL
    transform, as on ``table_pipeline``: a filter or an aggregate downstream
    goes into the query ahead of the cap, so it reads every row of the
    result, not only the ones the node keeps. SQL does not promise that the
    outer query keeps the subquery's ORDER BY; DuckDB keeps it in practice.

    On another SQL node's result source, ``sql`` runs as one statement on
    the root source with the results it reads inlined (``expand``).
    ``result_source`` gives the result as a source of its own.

    The query goes into the session's audit log, naming the source by its
    ref in ``context`` and the node ``node``.

    Raises ``ValueError`` unless ``sql`` passes ``check_query``.
    """
    if is_failure(source):
        raise ValueError(f"The source failed: {failure_text(source)}")
    if not isinstance(source, BaseSQLSource):
        raise ValueError(f"{type(source).__name__} does not run SQL.")
    if context is None:
        editor = current_dashboard()
        context = editor.context if editor is not None else {}
    with checked_read(source, context):
        return _compile_sql(source, sql, table, limit, timeout, context, node)


def _compile_sql(source: BaseSQLSource, sql: str, table: str, limit: int, timeout: float,
                 context: Mapping[str, Any], node: str | None) -> Pipeline:
    if document_read(source) or document_project(context):
        if denied := sql_access_denied(sql, source, context):
            raise PermissionError(denied)
    check_query(sql, source, context)
    root, statement = expand(sql, source)
    rows = execute(root, sql_node_statement(root, statement, limit), timeout)
    frame = rows.head(limit) if len(rows) > limit else rows
    record_query(root, statement, context=context, node=node)
    # The result table joins the source's own tables, so it must not shadow one the query reads.
    table = _free_table(source, table)
    kwargs = {"materialize": False} if isinstance(root, DuckDBSource) else {}
    # The full statement with the cap as the pipeline's last step, so a filter or an aggregate
    # downstream goes into the query ahead of the cap and reads every row of the result.
    if read := document_read(source):
        kwargs["read"] = read
    query_source = root.create_sql_expr_source({table: _derived_table(statement, root.dialect)}, **kwargs)
    reads_from(query_source, root)
    schema = get_dataframe_schema(frame)["items"]["properties"]
    pipeline = make_pipeline(
        source=query_source, table=table, schema=schema, data=frame, name=table,
        sql_transforms=[SQLLimit(limit=limit, write=root.dialect)],
    )
    cached = _isolated(rows)
    with _SOURCE_CACHE_LOCK:
        _FETCHED[pipeline] = _Fetched(requested=limit + 1, limit=limit, data=cached)
    _set_result_entry(pipeline, [(source, table, sql, schema), None])
    return pipeline


def _derived_table(sql: str, dialect: str) -> str:
    """
    ``sql`` as the steps after it read it, from a derived table: on SQL
    Server a top-level ORDER BY gets ``OFFSET 0 ROWS``, without which it
    refuses one there; elsewhere ``sql`` is unchanged.
    """
    if not is_sql_server(dialect):
        return sql
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except sqlglot.errors.SqlglotError:
        return sql
    if tree.args.get("offset") is not None:
        return sql
    _legal_order(tree, dialect)
    return sql if tree.args.get("offset") is None else tree.sql(dialect=dialect)


def result_source(pipeline: Pipeline) -> BaseSQLSource | None:
    """
    The source of the SQL or metric node that compiled ``pipeline``, plus
    its result as a table: the full query, not the capped statement, so a
    query on it counts every row. Its table is ``result_table``.
    """
    require_access(pipeline)
    entry = _result_entry(pipeline)
    if entry is None:
        return None
    if entry[1] is None:
        source = derive(*entry[0], read=document_read(pipeline))
        # Nodes resolve in parallel: keep the first source derived, so they
        # all share it and what is cached by its identity.
        with _RESULT_LOCK:
            if entry[1] is None:
                entry[1] = source
    return entry[1]


def result_query(pipeline: Any) -> tuple[BaseSQLSource, str] | None:
    """
    The source the SQL or metric node that compiled ``pipeline`` runs on
    and the full query that defines its result, as registered: no source
    is derived and nothing is read, so it is safe on the event loop.
    """
    require_access(pipeline)
    entry = _result_entry(pipeline)
    if entry is None:
        return None
    source, _table, sql, _schema = entry[0]
    return source, sql


def result_table(pipeline: Any) -> str | None:
    """The name a query on ``result_source(pipeline)`` reads the result by, None for no such result."""
    require_access(pipeline)
    entry = _result_entry(pipeline)
    return entry[0][1] if entry is not None else None


def _free_table(source: Source, table: str) -> str:
    """
    ``table``, or with ``_result`` appended until it is none of ``source``'s
    tables in any case, since engines and the CTEs inlined for a result
    match names regardless of case.
    """
    taken = {name.lower() for name in source.get_tables()}
    while table.lower() in taken:
        table = f"{table}_result"
    return table


def table_pipeline(source: Source, table: str, limit: int = RESULT_LIMIT, *,
                   context: Mapping[str, Any] | None = None) -> Pipeline:
    """
    A pipeline over ``table`` of ``source`` that fetches nothing until its
    data is read. On a SQL source the row limit is part of the query the
    source runs, as are the predicates a filter node adds later; on other
    sources ``fetch`` and the views reading it cut the rows after fetching,
    and the predicates filter them first. A missing table is reported with
    the tables the session of ``context`` may read.
    """
    if is_failure(source):
        raise ValueError(f"The source failed: {failure_text(source)}")
    if not isinstance(source, Source):
        raise ValueError(f"Expected a Lumen source, got {type(source).__name__}.")
    context = dashboard_context() if context is None else context
    if (document_read(source) or document_project(context)) and not can_access_table(source, table, context):
        raise PermissionError(DENIED)
    if table not in source.get_tables():
        raise ValueError(missing_table(source, table, context))
    if source._supports_sql:
        return make_pipeline(
            source=source, table=table, sql_transforms=[SQLLimit(limit=limit, write=source.dialect)], name=table,
        )
    return make_pipeline(source=source, table=table, name=table)


def filter_value(value: Any) -> bool:
    """Whether ``value`` selects something; None and empty strings or lists filter nothing."""
    return not (value is None or (isinstance(value, (str, list, tuple, set)) and len(value) == 0))


_SCALARS = (str, bool, int, float, dt.date)


def filter_condition(value: Any) -> Any:
    """
    ``value`` as a filter condition, or ``ValueError`` if no source can
    apply it: a scalar (text, number, boolean, date or datetime) keeps equal
    rows, a list or set of scalars keeps rows equal to one of them, and a
    ``(start, end)`` tuple of numbers or dates, either of which may be None,
    keeps rows within it. numpy scalars count as the Python ones.
    """
    value = python_value(sorted(value) if isinstance(value, set) else value)
    if isinstance(value, _SCALARS):
        return value
    if isinstance(value, list) and all(v is None or isinstance(v, _SCALARS) for v in value):
        return value
    if (isinstance(value, tuple) and len(value) == 2 and any(v is not None for v in value)
            and all(v is None or (isinstance(v, (int, float, dt.date)) and not isinstance(v, bool)) for v in value)):
        return value
    if isinstance(value, Range):
        bounds = filter_condition((value.start, value.end))
        return Range(*bounds, closed=value.closed)
    raise ValueError(
        f"Cannot filter on {value!r}: give a single value, a list of values, or a (start, end) "
        "range of numbers or dates."
    )


def selection_conditions(selection: Selection) -> list[tuple[str, Any]]:
    """
    ``selection``'s predicates as filter conditions: a range closed on both
    ends is a ``(start, end)`` tuple, other ranges a
    ``lumen.data.predicates.Range``, and ``in`` a list. Raises
    ``ValueError`` for positional or multi-column predicates.
    """
    selection.check_filterable()
    conditions = []
    for predicate in selection.predicates:
        if predicate.op == "in":
            conditions.append((predicate.field, list(predicate.values)))
        elif predicate.op != "range":
            raise ValueError(f"{predicate.op!r} cannot be expressed as a single-column range or list.")
        elif predicate.closed != "both":
            conditions.append((predicate.field, Range(*predicate.values, closed=predicate.closed)))
        else:
            conditions.append((predicate.field, tuple(predicate.values)))
    return conditions


def filtered_pipeline(pipeline: Pipeline, field: str, value: Any, limit: int = RESULT_LIMIT) -> Pipeline:
    """
    ``pipeline`` keeping the rows whose ``field`` matches ``value``, see
    ``filter_condition``; an empty value keeps every row.

    The condition becomes a typed predicate of the pipeline (see
    ``conditioned_pipeline``). On a pipeline read straight from a SQL source
    it is compiled into the source's query, before the row limit, so the
    limit caps the filtered rows and every filter added this way narrows
    the ones before it. The query is capped at ``limit`` rows unless the
    pipeline already caps it. On other sources, and on a pipeline derived
    from another one, Narwhals filters the rows after fetching, before any
    row limit. Both compare values coerced to the column's type, where
    the schema knows it.
    """
    _check_pipeline(pipeline)
    columns = filterable_columns(pipeline)
    if field not in columns:
        raise ValueError(f"The data has no column {field!r}. Its columns are: {', '.join(columns)}.")
    if not filter_value(value):
        return pipeline
    return conditioned_pipeline(pipeline, [(field, value)], limit)


def _check_pipeline(pipeline: Any) -> None:
    if is_failure(pipeline):
        raise ValueError(f"The input failed: {failure_text(pipeline)}")
    if not isinstance(pipeline, Pipeline):
        raise ValueError(f"Expected a Lumen pipeline, got {type(pipeline).__name__}.")


def _metric_step(pipeline: Pipeline) -> tuple[int, Any] | None:
    """Where a metric pipeline aggregates or reads its tables, and that step, if ``pipeline`` is one."""
    if pipeline.pipeline is not None:
        return None
    return next(
        ((i, t) for i, t in enumerate(pipeline.sql_transforms) if isinstance(t, (MetricAggregate, MetricPreFilter))),
        None,
    )


def filterable_columns(pipeline: Pipeline) -> list[str]:
    """
    The columns a filter on ``pipeline`` may name: its own, and on a metric
    the columns of the rows it aggregates or the tables its query reads.
    """
    columns = pipeline_columns(pipeline)
    step = _metric_step(pipeline)
    if step is None:
        return columns
    transform = step[1]
    base = transform.columns if isinstance(transform, MetricAggregate) else [
        column for names in transform.tables.values() for column in names
    ]
    return list(dict.fromkeys([*columns, *base]))


def _plain_dimensions(transform: MetricAggregate) -> dict[str, str]:
    """The dimensions of a structured metric that are a column of the rows it aggregates, by name, with that column."""
    plain = {}
    for name, expr in transform.dimensions:
        parsed = sqlglot.parse_one(expr, read=transform.read)
        if isinstance(parsed, sqlglot.exp.Column) and not parsed.table:
            plain[name] = parsed.name
    return plain


def _truncated_columns(pipeline: Pipeline, plain: dict[str, str] | None = None) -> dict[str, str]:
    """
    The time dimensions of a structured metric pipeline that truncate a
    column of the rows it aggregates to a grain, by name, with that column,
    given its ``plain`` dimensions if known. Only a pipeline whose
    aggregated rows ``input_rows_sql`` can read has them: the span of the
    column is then read there, otherwise ``column_values`` could only offer
    the bucket starts, and a range over those would drop the last bucket.
    """
    step = _metric_step(pipeline)
    if step is None or not isinstance(step[1], MetricAggregate):
        return {}
    transform = step[1]
    if plain is None:
        plain = _plain_dimensions(transform)
    dimensions = _METRIC_DIMENSIONS.get(pipeline, {})
    truncated = {}
    for name, _ in transform.dimensions:
        column = dimensions.get(name, (None,))[0]
        if name in plain or name not in transform.temporal or column not in transform.columns:
            continue
        if input_rows_sql(pipeline, SourceColumn(column)) is not None:
            truncated[name] = column
    return truncated


def _coerce_with(predicate: Any, types: dict[str, Any]) -> Any:
    """``predicate`` with each leaf's values coerced to the type of its column in ``types``; raises ``ValueError``."""
    if isinstance(predicate, (P.And, P.Or)):
        return type(predicate)(tuple(_coerce_with(p, types) for p in predicate.predicates))
    if isinstance(predicate, P.Not):
        return P.Not(_coerce_with(predicate.predicate, types))
    try:
        return P.coerce_predicate(predicate, types.get(predicate.column))
    except P.PredicateError as error:
        raise ValueError(f"Cannot filter on {predicate.column!r}: {error}.") from None


def _table_types(source: Source, tables, transform: MetricPreFilter) -> dict[str, dict]:
    """The column types, from ``source``'s schemas, of ``tables``; a cached schema costs no query."""
    dialect = P.normalize_dialect(transform.write)
    types = {}
    for table in tables:
        try:
            schema = source.get_schema(table) or {}
        except Exception:
            continue
        types[table] = {
            str(column): kind for column, spec in schema.items()
            if column != "__len__" and (kind := P.normalize_column_type(spec, dialect=dialect)) is not None
        }
    return types


def _metric_prefiltered(
    pipeline: Pipeline, condition: list[tuple[str, Any]],
) -> tuple[Pipeline, list[tuple[str, Any]]]:
    """
    ``pipeline`` with the conditions on a column of a table a SQL metric's
    query reads that its result lacks applied to that table inside the
    query, as typed predicates of its ``MetricPreFilter``, and the
    conditions left to filter its result. Any other pipeline is returned
    with every condition.
    """
    step = _metric_step(pipeline)
    if step is None or not isinstance(step[1], MetricPreFilter):
        return pipeline, condition
    at, transform = step
    outputs = pipeline_columns(pipeline)
    tables: dict[str, list] = {}
    after = []
    relations = None
    for field, value in condition:
        predicate = P.from_lumen_condition(str(field), value)
        if field in outputs or predicate is None or not any(field in cols for cols in transform.tables.values()):
            after.append((field, value))
            continue
        if relations is None:
            relations = OuterRelations(transform.parse_sql(pipeline.source.get_sql_expr(pipeline.table)), transform.tables)
        owners = relations.owners(str(field))
        if owners is None:
            raise ValueError(f"Cannot filter on {field!r}: more than one table the query reads has {field!r}.")
        if not owners:
            after.append((field, value))
            continue
        for table in dict.fromkeys(table for table, _ in owners):
            tables.setdefault(table, []).append(predicate)
    if not tables:
        return pipeline, after
    # The metric's own query source is new on every resolve, so its schemas are read from the source it reads, whose cache is warm.
    column_types = _table_types(query_source_of(pipeline.source), tables, transform)
    predicates = {table: list(preds) for table, preds in transform.predicates.items()}
    for table, preds in tables.items():
        predicates.setdefault(table, []).extend(_coerce_with(p, column_types.get(table, {})) for p in preds)
    sql_transforms = list(pipeline.sql_transforms)
    sql_transforms[at] = MetricPreFilter(
        predicates=predicates, tables=transform.tables, write=transform.write,
        boolean_literals=transform.boolean_literals, column_types={**transform.column_types, **column_types},
    )
    return _clone(pipeline, sql_transforms=sql_transforms), after


def _is_legacy_range(value: Any) -> bool:
    return f"{type(value).__module__}.{type(value).__qualname__}" == "lumen.transforms.base.Range"


def condition_predicate(field: str, value: Any, buckets: bool = False) -> P.SQLPredicate | None:
    """
    The typed predicate (``lumen.data.predicates``) of the condition that
    ``field`` matches ``value``, as ``filter_condition`` gives it, or None
    for a range open on both ends. A ``Range`` keeps its closed ends, and a
    date on its own covers its whole day.

    ``Pipeline`` filters a structured metric's time dimension that
    truncates a column by a range on that column's times. A date on its own
    selects the bucket starting that day instead, and with ``buckets`` so
    does a range, the buckets whose start is in it, as a chart's selection
    highlights the bars whose start is in the brush: such a ``Between``
    has ``bucket`` set, which ``Pipeline`` applies to the truncated values.
    """
    predicate = P.from_lumen_condition(str(field), value)
    if isinstance(predicate, P.Between) and (buckets or not (isinstance(value, (tuple, Range)) or _is_legacy_range(value))):
        predicate = dataclasses.replace(predicate, bucket=True)
    return predicate


def conditioned_pipeline(pipeline: Pipeline, conditions: list[tuple[str, Any]],
                         limit: int = RESULT_LIMIT, buckets: bool = False) -> Pipeline:
    """
    ``pipeline`` keeping the rows that match every ``(field, value)``
    condition, each as a typed predicate the pipeline applies (see
    ``Pipeline.apply_filters``), coerced to its column's type. On a
    structured metric pipeline a predicate on a column of the rows it
    aggregates, or a dimension that is one, filters them before the
    aggregation, and a range on a time dimension that truncates a column
    filters that column's times, unless ``buckets`` keeps it on whole
    buckets (see ``condition_predicate``); on a SQL metric one on a column
    of a table its query reads that its result lacks filters that table
    inside the query. Raises ``ValueError`` for a condition the pipeline
    cannot apply.
    """
    _check_pipeline(pipeline)
    columns = filterable_columns(pipeline)
    for field, _ in conditions:
        if field not in columns:
            raise ValueError(f"The data has no column {field!r}. Its columns are: {', '.join(columns)}.")
    condition = [(field, filter_condition(value)) for field, value in conditions if filter_value(value)]
    if not condition:
        return pipeline
    pipeline, condition = _metric_prefiltered(pipeline, condition)
    predicates = [
        predicate for field, value in condition
        if (predicate := condition_predicate(field, value, buckets)) is not None
    ]
    if not predicates:
        return pipeline
    params: dict[str, Any] = {}
    straight = pipeline.pipeline is None and not pipeline.transforms and pipeline.source._supports_sql
    if pipeline._is_lean_sql():
        filtered, unapplied = pipeline.apply_filters(predicates)
        if unapplied:
            raise ValueError(" ".join(f"Cannot filter on {u.column!r}: {u.reason}." for u in unapplied))
        if any(isinstance(t, SQLLimit) for t in pipeline.sql_transforms) or not straight:
            # The filtered copy, compiled once when its predicates were checked, is the result.
            return _keep_dimensions(pipeline, filtered)
        params["predicates"] = tuple(filtered.predicates)
    elif straight:
        # The source cannot compile the pipeline as a whole, e.g. a table that takes parameters:
        # a step of its own keeps the filter in SQL, before the row limit.
        sql_transforms = list(pipeline.sql_transforms)
        at = _limit_start(sql_transforms)
        dialect = pipeline.source.dialect
        try:
            types = pipeline._column_types(P.normalize_dialect(dialect))
        except Exception:
            types = {}
        predicates = [_coerce_with(p, types) for p in predicates]
        sql_transforms.insert(at, PredicateFilter(predicates=predicates, column_types=types, write=dialect))
        params["sql_transforms"] = sql_transforms
    else:
        # Narwhals filters the rows the pipeline computes, whose columns its steps may have changed.
        params["predicates"] = (*pipeline.predicates, *_coerced(pipeline, predicates))
        if pipeline.pipeline is None and pipeline.source._supports_sql:
            # The source would cut its rows at the limit before they are filtered; fetch cuts after the predicates.
            # The pandas transforms then read the whole table: the price of keeping every match.
            sql_transforms = pipeline.sql_transforms
            params["sql_transforms"] = sql_transforms[:_limit_start(sql_transforms)]
    if straight and not any(isinstance(t, SQLLimit) for t in params.get("sql_transforms", pipeline.sql_transforms)):
        params["sql_transforms"] = [
            *params.get("sql_transforms", pipeline.sql_transforms), SQLLimit(limit=limit, write=pipeline.source.dialect),
        ]
    return _clone(pipeline, **params)


def _coerced(pipeline: Pipeline, predicates: list[Any]) -> list[Any]:
    """``predicates`` with their values coerced to the types of the columns of ``pipeline``'s schema, as SQL compares them."""
    try:
        types = pipeline._column_types(None)
    except Exception:
        return predicates
    return [_coerce_with(predicate, types) for predicate in predicates]


class PredicateFilter(SQLTransform):
    """
    Keeps the rows matching ``predicates`` (``lumen.data.predicates``), each
    compared with values coerced to its column's type in ``column_types``. A
    pipeline whose source cannot compile it whole filters with it in SQL.
    """

    predicates = param.List(default=[], doc="The typed predicates every row must match.")

    column_types = param.Dict(default={}, doc="The type of each column the predicates name.")

    transform_type: ClassVar[str] = "sql_predicate_filter"

    def apply(self, sql_in: str) -> str:
        where = P.compile_predicates(
            self.predicates, dialect=P.normalize_dialect(self.write), column_types=self.column_types,
        )
        if where is None:
            return sql_in
        return self.to_sql(sqlglot.exp.select("*").from_(self._to_subquery(self.parse_sql(sql_in))).where(where))


def _limit_start(transforms: list[SQLTransform]) -> int:
    """Only trailing SQL limits cap the result. Earlier ones change what later steps read."""
    at = len(transforms)
    while at and isinstance(transforms[at - 1], SQLLimit):
        at -= 1
    return at


def _clone(pipeline: Pipeline, **params) -> Pipeline:
    """
    ``pipeline`` with ``params`` changed, no data and no watchers, like
    the pipelines ``make_pipeline`` builds. ``Pipeline.clone`` copies the
    parent's data, and reading it to copy it would fetch the parent's rows,
    which is what pushing the filter down avoids.
    """
    values = {name: getattr(pipeline, name) for name in pipeline.param if name not in ("name", "data")}
    return _keep_dimensions(pipeline, type(pipeline)(**dict(values, **params), _lean=True))


def _keep_dimensions(source: Pipeline, derived: Pipeline) -> Pipeline:
    """``derived``, given the metric dimensions of the pipeline it derives from."""
    if source in _METRIC_DIMENSIONS:
        _METRIC_DIMENSIONS[derived] = _METRIC_DIMENSIONS[source]
    return derived


def sql_plan(pipeline: Pipeline) -> SQLPlan | None:
    """
    The plan of the statement a SQL source runs for ``pipeline``, see
    ``Pipeline._sql_plan``, or None when the pipeline is not read straight
    from a SQL source or its predicates do not compile. Without predicates
    or filters a pipeline the source cannot compile as a whole, e.g. on a
    table that takes parameters, is its steps applied in turn.
    """
    source = pipeline.source
    if pipeline.pipeline is not None or not isinstance(source, BaseSQLSource):
        return None
    if pipeline._is_lean_sql() or pipeline.predicates or pipeline._filter_query():
        return pipeline._sql_plan()
    transforms = pipeline.sql_transforms
    at = _limit_start(transforms)
    sql = source.get_sql_expr(pipeline.table)
    for transform in transforms[:at]:
        sql = transform.apply(sql)
    return SQLPlan(sql, tuple(transforms[at:]), (), P.normalize_dialect(source.dialect))


def pipeline_sql(pipeline: Pipeline, limits: bool = True) -> str | None:
    """
    The statement a SQL source runs for ``pipeline``, its predicates and
    trailing row limits included (left out with ``limits=False``; a limit
    earlier in its steps always stays, since it changes what the steps after
    it read), or None when the pipeline is not read straight from a SQL source.
    """
    plan = sql_plan(pipeline)
    if plan is None:
        return None
    return plan.capped() if limits else plan.sql


class SourceColumn(str):
    """
    A column of the table a structured metric aggregates, as a condition's
    field, which filters the rows it aggregates, though a dimension the
    metric groups by may have its name.
    """


def input_rows_sql(pipeline: Pipeline, field: str) -> str | None:
    """
    The statement reading the rows of a pipeline read straight from a SQL
    source that hold ``field``, with its predicates but not its row limit,
    or None for any other pipeline. A field the pipeline's result lacks is
    read from the rows of the first SQL transform whose
    ``input_rows(field, sql_in)`` gives a statement holding it, e.g. the
    rows a metric aggregates, given the rows it reads with the predicates
    that filter them before it; without one, None.
    """
    source = pipeline.source
    if pipeline.pipeline is not None or pipeline.transforms or not isinstance(source, BaseSQLSource):
        return None
    if pipeline.table in getattr(source, "table_params", {}):
        return None
    if not (isinstance(field, SourceColumn) or field not in pipeline_columns(pipeline)):
        return pipeline_sql(pipeline, limits=False)
    filtered = bool(pipeline.predicates or pipeline._filter_query())
    sql = source.get_sql_expr(pipeline.table)
    for at, transform in enumerate(pipeline.sql_transforms):
        input_rows = getattr(transform, "input_rows", None)
        if input_rows is not None:
            rows_in = pipeline.compiled_input_sql(at) if filtered else sql
            if rows_in is not None and (rows := input_rows(str(field), rows_in)) is not None:
                return rows
        if not isinstance(transform, SQLLimit):
            sql = transform.apply(sql)
    return None


def _pipeline_sql_parts(
    pipeline: Pipeline, limit: int
) -> tuple[str, list[str], int, tuple[str, tuple[str, ...]]] | None:
    """
    The statement fetching at most ``limit`` rows of ``pipeline``, the
    tables it reads, the rows it returns at most and the key its rows are
    shared by, all from one compilation of the pipeline and one parse of
    its statement; None when it does not run as one statement.
    """
    source = pipeline.source
    if pipeline.table in getattr(source, "table_params", {}) or pipeline.transforms:
        return None
    plan = sql_plan(pipeline)
    if plan is None:
        return None
    effective_limit = min((limit, *plan.caps))
    # Applying the trailing limits and ``limit`` in turn keeps the smallest, as one limit does.
    cap = SQLLimit(limit=effective_limit, write=source.dialect)
    parsed = cap.parse_sql(plan.sql)
    # A table the source defines by an expression, e.g. a file it reads, is named for itself.
    tables = parsed_tables(parsed) or [pipeline.table]
    executed_sql = cap.apply_parsed(parsed, plan.sql)
    temporal = _temporal(pipeline)
    if any(isinstance(t, SQLLimit) for t in pipeline.sql_transforms[:_limit_start(pipeline.sql_transforms)]):
        # A limit before another step changes the rows: only the same statement shares them.
        return executed_sql, tables, limit, (executed_sql, temporal)
    # Key by SQL without trailing SQLLimit so sibling globally-filtered pipelines and previews share one fetch.
    return executed_sql, tables, effective_limit, (plan.sql, temporal)


def _forget_pipeline_sql(pipeline: Pipeline) -> None:
    """Drop the shared rows ``pipeline`` stored or read, by the keys ``fetch`` used."""
    with _SOURCE_CACHE_LOCK:
        _PUBLISH_TOKENS[pipeline] = _PUBLISH_TOKENS.get(pipeline, 0) + 1
        for ref, key in _SHARED_KEYS.pop(pipeline, ()):
            if (cache := ref()) is not None:
                cache.pop(key, None)


def _covers(entry: tuple[int, Any, int], limit: float) -> bool:
    """Whether shared rows fetched under ``entry``'s limit hold the first ``limit`` rows."""
    fetched_limit, rows, _ = entry
    return fetched_limit >= limit or len(rows) < fetched_limit


def _share_rows(
    pipeline: Pipeline, source: Source, state: tuple | None, token: int, key: Any, limit: int, data: Any
) -> None:
    """
    Share the private cache frame ``data`` fetched by a query that began
    in ``state`` while ``pipeline``'s publication token was ``token``, for
    the session's other pipelines that run ``key``: one result per key,
    the one holding the most rows, within the session's count and byte
    budget for ``source``. Rows whose size cannot be measured are not kept.
    """
    if state is None or session_document() is None:
        return
    size = _frame_bytes(data)
    if size is None or size > _FETCHED_SQL_CACHE_BYTES:
        return
    with _SOURCE_CACHE_LOCK:
        if _PUBLISH_TOKENS.get(pipeline, 0) != token:
            return
        sql_cache = _source_cache(_FETCHED_SQL, source, state, create=True)
        if sql_cache is None:
            return
        _remember_shared(pipeline, sql_cache, key)
        entry = sql_cache.get(key)
        if entry is not None and _covers(entry, math.inf if len(data) < limit else limit):
            sql_cache.move_to_end(key)
            return
        _bounded_set(sql_cache, key, (limit, data, size), _FETCHED_SQL_CACHE_SIZE)
        while len(sql_cache) > 1 and sum(e[2] for e in sql_cache.values()) > _FETCHED_SQL_CACHE_BYTES:
            sql_cache.popitem(last=False)


def fetch(pipeline: Pipeline, limit: int = RESULT_LIMIT, timeout: float = NODE_TIMEOUT) -> Any:
    """
    The rows of ``pipeline``, at most ``limit``, raising what the source
    raises; reading ``Pipeline.data`` instead would turn a failed query
    into a notification and no data. On a SQL source the limit is part of
    the query, which is stopped after ``timeout`` seconds; otherwise
    fetching is abandoned after ``timeout`` seconds and runs on in its
    thread. A pipeline reuses its largest fetch until a larger request
    needs more rows. A node that changes builds a new pipeline, and
    ``forget`` drops what was fetched.

    A filter node's conditions are part of the pipeline's SQL transforms,
    so they are applied in SQL even on a source with ``filter_in_sql``
    off; that setting only affects the pipeline's own ``filters``.
    """
    return _fetch(pipeline, limit, timeout, probe=False)


def bounded_count(pipeline: Pipeline, limit: int, timeout: float = NODE_TIMEOUT) -> int:
    """
    How many rows ``pipeline`` has, counting at most ``limit``: on a SQL
    source counted by the source rather than fetched, unless its rows are
    fetched already; elsewhere fetched.
    """
    parts = None if _holds_rows(pipeline, limit) else _pipeline_sql_parts(pipeline, limit)
    if parts is None:
        return len(fetch(pipeline, limit, timeout))
    executed_sql, tables = parts[0], parts[1]
    source = pipeline.source
    with checked_read(pipeline):
        counted = execute(source, SQLCount(read=source.dialect, write=source.dialect).apply(executed_sql), timeout)
        record_query(source, tables=tables)
    return int(counted.iloc[0, 0])


def _fetch(pipeline: Pipeline, limit: int, timeout: float, *, probe: bool) -> Any:
    with checked_read(pipeline):
        return _fetch_rows(pipeline, limit, timeout, probe=probe)


def _fetch_rows(pipeline: Pipeline, limit: int, timeout: float, *, probe: bool) -> Any:
    transforms = pipeline.sql_transforms
    at = _limit_start(transforms)
    cap = min((t.limit for t in transforms[at:] if t.limit is not None), default=None)
    rows = limit + 1 if probe else limit
    if cap is not None and cap < limit:
        rows = cap
    # Hold onto this entry, not the pipeline key: forget() detaches it during a refresh.
    with _SOURCE_CACHE_LOCK:
        fetched = _FETCHED.setdefault(pipeline, _Fetched())
        cached = fetched.data
        covered = cached is not None and (fetched.requested >= rows or len(cached) < fetched.requested)
    if covered:
        return _isolated(cached if len(cached) <= rows else cached.head(rows))

    query = pipeline
    if probe and cap == limit:
        wider = SQLLimit(limit=rows, write=pipeline.source.dialect)
        query = _clone(pipeline, sql_transforms=[*transforms[:at], wider])
    data, cached = _read_rows(pipeline, query, rows, timeout)
    with _SOURCE_CACHE_LOCK:
        if fetched.data is None or rows > fetched.requested:
            fetched.requested, fetched.limit, fetched.data = rows, limit, cached
        if (copied := _COPY_OF.get(pipeline)) is not None and (original := copied()) is not None:
            count = min(len(cached), limit)
            _COPY_ROWS[original] = max(count, _COPY_ROWS.get(original, 0))
    return data


def _holds_rows(pipeline: Pipeline, rows: int) -> bool:
    """Whether ``fetch`` reads ``rows`` rows of ``pipeline`` from rows already fetched rather than run a query."""
    with _SOURCE_CACHE_LOCK:
        fetched = _FETCHED.get(pipeline)
        if fetched is not None and fetched.data is not None and (
            fetched.requested >= rows or len(fetched.data) < fetched.requested
        ):
            return True
    try:
        parts = _pipeline_sql_parts(pipeline, rows)
    except Exception:
        return False
    if parts is None:
        return False
    sql_key, limit = parts[3], parts[2]
    with _SOURCE_CACHE_LOCK:
        sql_cache = _source_cache(_FETCHED_SQL, pipeline.source, _cache_state(pipeline.source))
        entry = sql_cache.get(sql_key) if sql_cache is not None else None
        return entry is not None and _covers(entry, limit)


def _read_rows(pipeline: Pipeline, query: Pipeline, limit: int, timeout: float) -> tuple[Any, Any]:
    """Return the caller's rows and a private copy for both caches."""
    source = pipeline.source
    parts = _pipeline_sql_parts(query, limit)
    if parts is not None:
        executed_sql, tables, effective_limit, sql_key = parts
        primed = (id(source), executed_sql) in (_PRIMED.get() or {})
        with _SOURCE_CACHE_LOCK:
            # Taken before the query runs, so rows read across a refresh are not shared after it.
            state = _cache_state(source)
            token = _PUBLISH_TOKENS.get(pipeline, 0)
            sql_cache = None if primed else _source_cache(_FETCHED_SQL, source, state)
            entry = sql_cache.get(sql_key) if sql_cache is not None else None
            if entry is not None and _covers(entry, effective_limit):
                sql_cache.move_to_end(sql_key)
                _remember_shared(pipeline, sql_cache, sql_key)
                cached = entry[1]
            else:
                cached = None
        if cached is not None:
            # Rows shared with another pipeline are still a read of its tables.
            record_query(source, tables=tables)
            if len(cached) > effective_limit:
                cached = cached.head(effective_limit)
            return _isolated(cached), cached
        data = execute(source, executed_sql, timeout)
        record_query(source, tables=tables)
        data = _parse_temporal(pipeline, data if len(data) <= limit else data.head(limit))
        cached = _isolated(data)
        _share_rows(pipeline, source, state, token, sql_key, effective_limit, cached)
        return data, cached
    data = _compute(query, timeout)
    record_query(source, tables=[pipeline.table])
    data = _parse_temporal(pipeline, data if len(data) <= limit else data.head(limit))
    return data, _isolated(data)


# FlowDash's global filters (panel-flowdash releases after 0.1.0rc7) hand a view the
# predicates of the filter bar, ``{column: Predicate}``, and ask it for its
# columns and the values a filter offers. The nodes below add the predicates
# to the query of what they show rather than filtering fetched rows.

# The most distinct values a select filter offers, as panel-flowdash caps them.
FILTER_OPTIONS = 1000
_RANGE_KINDS = ("integer", "number", "date", "datetime")


class FilterMismatch(ValueError):
    """A global filter's values cannot be compared with the column of that name, e.g. text with numbers."""


def _number(value: Any) -> Any:
    """
    ``value`` as a number for a column of numbers. Strings are parsed
    exactly, so an integral one stays an exact ``int`` however large;
    others become floats, the precision of such a column. NaN, infinities
    and values beyond a float's range are refused.
    """
    if isinstance(value, bool):
        raise FilterMismatch(f"holds numbers, and {value!r} is not one")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        number = decimal.Decimal(value) if math.isfinite(value) else None
    elif isinstance(value, str):
        try:
            number = decimal.Decimal(value.strip())
        except decimal.InvalidOperation:
            raise FilterMismatch(f"holds numbers, and {value!r} is not one") from None
    else:
        raise FilterMismatch(f"holds numbers, and {value!r} is not one")
    if number is None or not number.is_finite() or not math.isfinite(float(number)):
        raise FilterMismatch(f"holds numbers, and {value!r} is not a finite one")
    if number == number.to_integral_value():
        return int(number)
    if isinstance(value, float):
        return value
    return float(number)


def _moment(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return dt.datetime.fromisoformat(value)
        except ValueError:
            raise FilterMismatch(f"holds dates, and {value!r} is not one") from None
    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()
    if isinstance(value, dt.date):
        return value
    raise FilterMismatch(f"holds dates, and {value!r} is not one")


def _text(value: Any) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, dt.date):
        return value.isoformat()
    return str(value)


def _coerce(value: Any, kind: str | None) -> Any:
    """``value`` made comparable with a column of ``kind``, see ``pipeline_column_types``."""
    value = python_value(value)
    if isinstance(value, str) and "\x00" in value:
        raise FilterMismatch("cannot be compared with a value holding a NUL character")
    if value is None or kind is None:
        return value
    if kind in ("integer", "number"):
        return _number(value)
    if kind in ("datetime", "date"):
        return _moment(value)
    if kind == "boolean":
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.lower() in ("true", "false"):
            return value.lower() == "true"
        raise FilterMismatch(f"holds booleans, and {value!r} is not one")
    return _text(value)


def global_condition(predicate: Any, kind: str | None = None) -> Any:
    """
    The filter condition of a FlowDash global filter ``predicate`` on a
    column of ``kind``, as ``filter_condition`` takes it: ``in`` is a list
    of values, a range closed on both ends a ``(start, end)`` tuple and one
    closed on the left a ``Range``. Values are converted where that is safe,
    as panel-flowdash converts them for a DataFrame: numeric strings to
    numbers, ISO strings to dates, numbers to text. Raises ``FilterMismatch``
    for values the column cannot be compared with, including a range on a
    column of text.
    """
    if predicate.op == "in" and len(predicate.values) > FILTER_OPTIONS:
        raise FilterMismatch(
            f"takes a selection of at most {FILTER_OPTIONS} values, and {len(predicate.values)} were selected"
        )
    if predicate.op != "in" and kind in ("string", "boolean"):
        raise FilterMismatch(f"holds {'text' if kind == 'string' else 'booleans'}, which have no range")
    values = [_coerce(v, kind) for v in predicate.values]
    try:
        if predicate.op == "in":
            if kind == "integer" and any(isinstance(v, float) for v in values):
                raise FilterMismatch("holds integers, which a fractional value never equals")
            return filter_condition(values)
        start, end = values
        if predicate.closed == "left":
            return filter_condition(Range(start, end, closed="left"))
        return filter_condition((start, end))
    except ValueError as exc:
        raise FilterMismatch(str(exc)) from None


def metric_dimensions(pipeline: Any) -> dict[str, tuple[str, str | None]]:
    """
    The column dimensions of a structured metric pipeline that its result
    lacks, by name, with the column each one is and its kind: a global
    filter on one filters the rows the metric aggregates, e.g. a total by
    ``carrier``. Empty for any other pipeline.
    """
    try:
        dimensions = _METRIC_DIMENSIONS.get(pipeline)
    except TypeError:
        return {}
    if not dimensions:
        return {}
    outputs = set(pipeline_columns(pipeline))
    return {name: spec for name, spec in dimensions.items() if name not in outputs}


def filter_columns(pipeline: Any) -> dict[str, str | None] | None:
    """
    The columns a global filter can filter ``pipeline`` on, its own and
    ``metric_dimensions``, with their kinds (see ``pipeline_column_types``),
    None where it is not known, so FlowDash shows each column's type.
    """
    if not isinstance(pipeline, Pipeline):
        return None
    columns: dict[str, str | None] = dict(pipeline_column_types(pipeline) or {})
    for name, (_, kind) in metric_dimensions(pipeline).items():
        columns.setdefault(name, kind)
    return columns


def global_conditions(pipeline: Pipeline, filters: Mapping[str, Any]) -> tuple[list[tuple[str, Any]], dict[str, str]]:
    """
    The conditions the global ``filters`` (``{column: Predicate}``) put on
    ``pipeline``, and why the others could not be applied, by column. A
    filter on a column the pipeline does not have is left out, as is one
    whose values its column cannot be compared with. One on a metric
    dimension the result lacks is a condition on its column, which
    ``conditioned_pipeline`` applies before the aggregation.
    """
    types = pipeline_column_types(pipeline) or {}
    dimensions = metric_dimensions(pipeline)
    conditions, mismatched = [], {}
    for column, predicate in filters.items():
        if column in types:
            field, kind = column, types[column]
        elif column in dimensions:
            field, kind = SourceColumn(dimensions[column][0]), dimensions[column][1]
        else:
            continue
        try:
            conditions.append((field, global_condition(predicate, kind)))
        except FilterMismatch as exc:
            mismatched[column] = str(exc)
    return conditions, mismatched


def globally_filtered(pipeline: Any, filters: Mapping[str, Any], limit: int = RESULT_LIMIT) -> Any:
    """
    ``pipeline`` keeping the rows that match the global ``filters``, see
    ``global_conditions``. As for a filter node, on a pipeline read from a
    SQL source the conditions become part of the source's query, rendered
    as quoted literals of its dialect, never by formatting values into SQL.
    """
    if not filters or not isinstance(pipeline, Pipeline):
        return pipeline
    conditions, _ = global_conditions(pipeline, filters)
    return conditioned_pipeline(pipeline, conditions, limit) if conditions else pipeline


def _plain(value: Any) -> Any:
    value = python_value(value)
    if isinstance(value, pd.Timestamp):
        value = value.to_pydatetime()
    if isinstance(value, (dt.datetime, dt.date)):
        return value.isoformat()
    return value


def _bound(value: Any, upper: bool = False) -> Any:
    """
    ``value`` as a bound of a span, a time to the microsecond a ``datetime``
    holds: rounded down for the lower bound and up for the upper one, so the
    span still holds a column's times with nanoseconds.
    """
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        time = pd.Timestamp(value)
        # Shift by the nanoseconds rather than flooring: flooring a tz-aware
        # time goes through its wall clock and fails in a DST fall-back hour.
        if ns := time.nanosecond:
            time += pd.Timedelta(1000 - ns if upper else -ns, unit="ns")
        return time.to_pydatetime()
    return python_value(value)


def column_values(pipeline: Any, column: str, limit: int = FILTER_OPTIONS, span: bool = False,
                  timeout: float = NODE_TIMEOUT) -> list | tuple | None:
    """
    The distinct values of ``column`` in ``pipeline``, sorted and at most
    ``limit`` of them, or with ``span`` its ``(min, max)``; None when the
    pipeline has no such column or no values. On a SQL source the source
    computes them, with the pipeline's filters and without its row limit,
    so no rows are fetched; otherwise they come from the fetched rows.
    Dates are given in ISO format, as panel-flowdash offers them. A metric
    dimension its result lacks offers the values of its column in the rows
    the metric aggregates, see ``metric_dimensions``, and the span of a time
    dimension that truncates a column is that column's, see ``conditioned_pipeline``.
    """
    if not isinstance(pipeline, Pipeline):
        return None
    require_access(pipeline)
    dimension = metric_dimensions(pipeline).get(column)
    field = column if dimension is None else SourceColumn(dimension[0])
    if dimension is None and column not in pipeline_columns(pipeline):
        return None
    if span and dimension is None and (raw := _truncated_columns(pipeline).get(column)):
        field = SourceColumn(raw)
    source = pipeline.source
    sql = input_rows_sql(pipeline, field)
    cache_key = (sql, str(field), limit, span) if sql is not None else None
    state = None
    if cache_key is not None:
        with _SOURCE_CACHE_LOCK:
            # Taken before the query runs, so values read across a refresh are not shared after it.
            state = _cache_state(source)
            col_cache = _source_cache(_COLUMN_VALUES, source, state)
            if col_cache is not None and cache_key in col_cache:
                col_cache.move_to_end(cache_key)
                cached = col_cache[cache_key]
                return list(cached) if isinstance(cached, list) else cached
    if sql is not None:
        dialect = source.dialect
        if span:
            frame = execute(source, SQLMinMax(columns=[field], identify=True, write=dialect).apply(sql), timeout)
            series = frame.iloc[0] if len(frame) else pd.Series(dtype=object)
        else:
            query = distinct_sql(sql, field, limit, P.normalize_dialect(dialect))
            series = execute(source, query, timeout).iloc[:, 0]
    elif dimension is None:
        series = fetch(pipeline, RESULT_LIMIT, timeout)[column]
    else:
        return None
    series = series.dropna()
    if series.empty:
        result: list | tuple | None = None
    elif span:
        result = _bound(series.min()), _bound(series.max(), upper=True)
    else:
        values = list(dict.fromkeys(_plain(v) for v in series))[:limit]
        try:
            result = sorted(values)
        except TypeError:
            result = sorted(values, key=str)
    if cache_key is not None:
        with _SOURCE_CACHE_LOCK:
            col_cache = _source_cache(_COLUMN_VALUES, source, state, create=True)
            if col_cache is not None:
                stored = list(result) if isinstance(result, list) else result
                _bounded_set(col_cache, cache_key, stored, _COLUMN_VALUES_CACHE_SIZE)
    return result


def _temporal(pipeline: Pipeline) -> tuple[str, ...]:
    """The columns of a metric pipeline that hold truncated dates."""
    step = next((t for t in pipeline.sql_transforms if isinstance(t, MetricAggregate)), None)
    return tuple(step.temporal) if step is not None else ()


def _parse_temporal(pipeline: Pipeline, data: Any) -> Any:
    """
    ``data`` with the truncated dates of a metric pipeline as timestamps,
    which an engine without a timestamp type, such as SQLite, returns as text.
    """
    if not isinstance(data, pd.DataFrame):
        return data
    text = [c for c in _temporal(pipeline) if c in data.columns and not pd.api.types.is_datetime64_any_dtype(data[c])]
    if not text:
        return data
    data = data.copy()
    for column in text:
        data[column] = pd.to_datetime(data[column])
    return data


_REFRESHED: weakref.WeakKeyDictionary[Any, weakref.WeakSet] = weakref.WeakKeyDictionary()


def _watch_refresh(editor: Any, node: Any) -> None:
    """
    Run ``node`` again on ``editor``'s refresh. One watcher per editor holds
    its nodes weakly, so removed nodes stop running.
    """
    if "refresh" not in editor.param:
        return
    if editor not in _REFRESHED:
        _REFRESHED[editor] = weakref.WeakSet()
        ref = weakref.ref(editor)
        editor.param.watch(lambda *events: _refresh_dashboard(ref()), "refresh")
    _REFRESHED[editor].add(node)


# The editors showing a Lumen metric node, with the document of their session, see ``metrics_changed``.
_METRIC_EDITORS: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()


def _session_doc() -> Any:
    """The document of the session the code runs in, None outside one."""
    return pn.state.curdoc


def metrics_changed() -> None:
    """
    Have every open dashboard with a metric node offer its provenance
    labels and node actions anew, e.g. "Missing metric" once an admin
    deleted the metric, after the project's metrics were saved or deleted.
    Each one runs on its own session's event loop, never inline on the
    caller's; one whose session is not known is refreshed only when the
    caller is outside any session too, e.g. a script or a test.
    """
    inside = _session_doc() is not None
    for editor, doc in list(_METRIC_EDITORS.items()):
        refresh = getattr(editor, "refresh_provenance", None)
        if refresh is None or (doc is None and inside):
            continue

        def run(refresh=refresh):
            try:
                refresh()
            except Exception:
                logger.exception("Could not refresh the provenance labels of a dashboard.")

        _schedule(run, doc, None)


def _refresh_dashboard(editor: Any) -> None:
    """
    Run the nodes of ``editor`` that read a source again, each source's
    caches cleared first, once however many nodes read it, so the nodes
    share the schema and rows they read afresh.
    """
    refreshed = [
        (node, sources) for node in list(_REFRESHED.get(editor, ()))
        if (sources := node._refresh_sources()) is not None
    ]
    for source in {id(source): source for _, sources in refreshed for source in sources}.values():
        _invalidate_source(source)
    for node, _ in refreshed:
        node._refresh()


def _invalidate_source(source: Source) -> None:
    """Drop what ``source`` and the queries on it cached, so the next read queries it again."""
    source.clear_cache()
    _forget_source_caches(source)
    if isinstance(source, BaseSQLSource):
        forget_probes(source)


def forget(pipeline: Any) -> None:
    """Drop the rows ``fetch`` holds for ``pipeline``, so the next fetch runs its query again."""
    if isinstance(pipeline, Pipeline):
        with _SOURCE_CACHE_LOCK:
            _FETCHED.pop(pipeline, None)
            _COPY_ROWS.pop(pipeline, None)
        _PREVIEW_FAILED.pop(pipeline, None)
        forget_distinct(pipeline)
        _forget_source_caches(pipeline.source)
        with _SOURCE_CACHE_LOCK:
            _SHARED_KEYS.pop(pipeline, None)


def _compute(pipeline: Pipeline, timeout: float) -> Any:
    # Pipeline offers no public way to compute its rows that raises on failure.
    try:
        return run_sync(asyncio.to_thread(pipeline._compute_data), timeout, loop="compute")
    except FutureTimeout:
        raise TimeoutError(f"Fetching the rows did not finish within {timeout} seconds.") from None


def default_table(sql: str) -> str:
    return f"query_{hashlib.sha1(sql.encode()).hexdigest()[:8]}"


# Column names an overview row lists before saying how many more there are.
_OVERVIEW_NAMES = 6
# Tables of a source whose schema a source's overview reads; the others are listed by name only.
_OVERVIEW_TABLES = 20
# Tables whose schema FlowDash's preview worker reads straight away, while the inspector waits for it.
_OVERVIEW_TABLES_INLINE = 5
# Seconds a schema read for a source's overview is remembered, so a changed table shows up again.
_SCHEMA_TTL = 120
# The schema of each table read for a source's overview, or None if it failed, with when it was
# read, so it is read once in a while even when the source does not store schemas itself.
_SCHEMAS_READ: weakref.WeakKeyDictionary[Source, dict[str, tuple[float, dict | None]]] = weakref.WeakKeyDictionary()
# The schema reads queued or running, and the source nodes to refresh once each is done.
_SCHEMA_PENDING: weakref.WeakKeyDictionary[Source, tuple[Future, weakref.WeakSet]] = weakref.WeakKeyDictionary()


def _table_metadata(source: Source, table: str, cached: Mapping[str, Any]) -> tuple[int | None, list[str] | None]:
    """The row count and column names of ``table`` that are known without a query."""
    schema = cached.get(table)
    if not isinstance(schema, dict):
        schema = _schemas_read(source).get(table)
    if isinstance(schema, dict):
        length = schema.get("__len__")
        rows = length if isinstance(length, int) and not isinstance(length, bool) else None
        return rows, [str(key) for key in schema if key != "__len__"]
    in_memory = source.tables if isinstance(getattr(source, "tables", None), Mapping) else {}
    frame = in_memory.get(table)
    shape, columns = getattr(frame, "shape", None), getattr(frame, "columns", None)
    if not isinstance(shape, tuple) or len(shape) != 2 or columns is None:
        return None, None
    # A lazy frame, e.g. a Dask one, has no row count until it is computed.
    rows = shape[0] if isinstance(shape[0], int) and not isinstance(shape[0], bool) else None
    return rows, [str(column) for column in columns]


def _column_names(names: list[str]) -> str:
    if len(names) <= _OVERVIEW_NAMES:
        return ", ".join(names)
    return f"{', '.join(names[:_OVERVIEW_NAMES])} +{len(names) - _OVERVIEW_NAMES} more"


def _source_overview(source: Source, tables: list[str] | None = None) -> tuple[pd.DataFrame | str, list[str]]:
    """
    An overview of ``source``'s tables from the schemas it stored or the
    frames it holds, without a query, and the tables whose schema it does
    not know yet. Without a known schema for any table the overview is a
    line naming the tables: a one-column frame would be captioned as its
    own shape, e.g. "1 row, 1 column".
    """
    tables = list(listed_tables(source) if tables is None else tables)
    cached = source._get_schema_cache() or {}
    entries = [(table, *_table_metadata(source, table, cached)) for table in tables]
    read = _schemas_read(source)
    missing = [table for table, _, names in entries[:_OVERVIEW_TABLES] if names is None and table not in read]
    if all(names is None for _, _, names in entries):
        count = len(entries)
        listed = ", ".join(tables)
        return (f"{count:,} table{'' if count == 1 else 's'}: {listed}" if entries else "No tables"), missing
    overview = pd.DataFrame({
        "table": [table for table, _, _ in entries],
        "rows": [rows if rows is not None else "" for _, rows, _ in entries],
        "columns": [len(names) if names is not None else "" for _, _, names in entries],
        "column names": [_column_names(names) if names is not None else "" for _, _, names in entries],
    })
    return overview, missing


def _schemas_read(source: Source) -> dict[str, dict | None]:
    """The schemas read for ``source``'s overview that have not expired, None for those that failed."""
    now = time.monotonic()
    with _PREVIEW_LOCK:
        read = _SCHEMAS_READ.get(source, {})
        for table in [table for table, (at, _) in read.items() if now - at > _SCHEMA_TTL]:
            del read[table]
        return {table: schema for table, (_, schema) in read.items()}


def invalidate_source_schemas(source: Source, table: str | None = None) -> None:
    """Drop cached overview schemas for ``table`` of ``source``, or all tables when ``table`` is None."""
    with _PREVIEW_LOCK:
        if table is None:
            _SCHEMAS_READ.pop(source, None)
        elif (read := _SCHEMAS_READ.get(source)) is not None:
            read.pop(table, None)


def _read_schemas(source: Source, tables: list[str]) -> None:
    """Read the schema of each of ``tables`` and remember it, or that it failed."""
    for table in tables:
        try:
            schema = source.get_schema(table)
        except Exception:
            schema = None
        with _PREVIEW_LOCK:
            _SCHEMAS_READ.setdefault(source, {})[table] = (
                time.monotonic(), schema if isinstance(schema, dict) else None
            )


def _source_summary(node: LumenNode, source: Source, tables: list[str] | None = None) -> pd.DataFrame | str:
    """
    The overview a source node previews: its tables with their row and
    column counts and column names. Reading a schema counts the table's
    rows, so on the event loop the schemas not known yet are read by a
    worker and the node's previews refresh once the batch is done. On
    FlowDash's preview worker, which runs the inspector's Data tab off the
    loop, the first few are read straight away. Anywhere else, e.g. headless
    or an agent's tool thread, only what is known is shown, so nothing is
    queried.
    """
    overview, missing = _source_overview(source, tables)
    if not missing:
        return overview
    if not _blocks_event_loop():
        if not preview_off_loop():
            return overview
        _read_schemas(source, missing[:_OVERVIEW_TABLES_INLINE])
        return _source_overview(source, tables)[0]
    with _PREVIEW_LOCK:
        if (pending := _SCHEMA_PENDING.get(source)) is not None:
            pending[1].add(node)
            return overview
        waiters = weakref.WeakSet([node])
        doc = pn.state.curdoc if getattr(pn.state.curdoc, "session_context", None) else None
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        def refresh():
            for waiter in list(waiters):
                if waiter._object is source:
                    waiter._preview_rev += 1

        def done(future: Future) -> None:
            with _PREVIEW_LOCK:
                _SCHEMA_PENDING.pop(source, None)
            if not future.cancelled():
                _schedule(refresh, doc, loop)

        future = _preview_pool().submit(_read_schemas, source, missing)
        _SCHEMA_PENDING[source] = (future, waiters)
    future.add_done_callback(done)
    return overview


# A card preview fetches one row more than it shows, to tell whether the pipeline has more.
_PREVIEW_FETCH = PREVIEW_ROWS + 1

_PREVIEW_LOCK = threading.RLock()
_PREVIEW_POOL: list[ThreadPoolExecutor] = []
# Why a pipeline's preview could not be fetched, so a failing query is not run on every refresh.
_PREVIEW_FAILED: weakref.WeakKeyDictionary[Pipeline, str] = weakref.WeakKeyDictionary()
# The preview fetches queued or running, and the nodes to refresh once each is done.
_PREVIEW_PENDING: dict[Pipeline, tuple[Future, weakref.WeakSet]] = {}


class _AtLeast(int):
    """A row count only known to be at least this many, written like ``50+``."""

    def __format__(self, spec: str) -> str:
        return f"{int(self):{spec}}+"


class _PreviewFrame(pd.DataFrame):
    """
    The first rows of a pipeline whose ``shape`` gives the pipeline's row
    count, so the caption of a card's table says how many rows it has
    rather than how many were fetched. Anything derived from it is a plain
    DataFrame.
    """

    _metadata = ["_row_count"]

    @property
    def _constructor(self):
        return pd.DataFrame

    @property
    def shape(self) -> tuple[int, int]:
        return (self._row_count, len(self.columns))


def data_table(data: Any) -> pn.ui.Tabulator:
    """
    A read-only table of ``data`` for a node's tile, which leaves out an
    unnamed integer index: row numbers pandas made up (and a sort or filter
    reordered), not a column of the data.
    """
    index = getattr(data, "index", None)
    numbered = (
        isinstance(index, pd.Index) and index.nlevels == 1 and index.name is None
        and pd.api.types.is_integer_dtype(index.dtype)
    )
    return pn.ui.Tabulator(data, disabled=True, show_index=not numbered, sizing_mode="stretch_both")


def _preview_frame(frame: pd.DataFrame, count: int) -> pd.DataFrame:
    if not isinstance(count, _AtLeast) and count == len(frame):
        return frame
    preview = _PreviewFrame(frame)
    preview._row_count = count
    return preview


def _largest_fetch(pipeline: Pipeline) -> tuple[int, Any] | None:
    require_access(pipeline)
    with _SOURCE_CACHE_LOCK:
        fetched = _FETCHED.get(pipeline)
        if fetched is None or fetched.data is None:
            return None
        limit, data = fetched.limit, fetched.data
    return limit, data.head(limit) if len(data) > limit else data


def fetched_rows(pipeline: Pipeline) -> int | None:
    """How many rows the largest fetch of ``pipeline``, or of a sorted or narrowed copy of it, read."""
    with _SOURCE_CACHE_LOCK:
        copied = _COPY_ROWS.get(pipeline)
    own = _largest_fetch(pipeline)
    counts = [count for count in (copied, None if own is None else len(own[1])) if count is not None]
    return max(counts, default=None)


def _fetched_preview(pipeline: Pipeline) -> pd.DataFrame | None:
    """The first rows and row count from the largest fetch of this pipeline."""
    if (entry := _largest_fetch(pipeline)) is None:
        return None
    limit, data = entry
    if len(data) < limit:
        count = len(data)
    else:
        count = _AtLeast(PREVIEW_ROWS if limit == _PREVIEW_FETCH else len(data))
    return _preview_frame(_isolated(data.head(PREVIEW_ROWS)), count)


def _blocks_event_loop() -> bool:
    # FlowDash's preview worker makes the session's document current, but runs off its loop.
    if preview_off_loop():
        return False
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        doc = pn.state.curdoc
        return doc is not None and doc.session_context is not None
    return True


def _in_served_session() -> bool:
    doc = pn.state.curdoc
    return doc is not None and getattr(doc, "session_context", None) is not None


def _preview_pool() -> ThreadPoolExecutor:
    """The workers of card previews and metadata, e.g. a table's schema or a filter's values."""
    with _PREVIEW_LOCK:
        if not _PREVIEW_POOL:
            _PREVIEW_POOL.append(ThreadPoolExecutor(2, thread_name_prefix="lumen-preview"))
        return _PREVIEW_POOL[0]


# The most queries the nodes of all sessions run at once; a slow one waits for its source, not for the others.
QUERY_WORKERS = min(32, (os.cpu_count() or 4) * 2)
_QUERY_POOL: list[ThreadPoolExecutor] = []


def _query_pool() -> ThreadPoolExecutor:
    """The workers that resolve the nodes of served sessions, apart from the previews'."""
    with _PREVIEW_LOCK:
        if not _QUERY_POOL:
            _QUERY_POOL.append(ThreadPoolExecutor(QUERY_WORKERS, thread_name_prefix="lumen-query"))
        return _QUERY_POOL[0]


def resolving(nodes: Iterable[Any]) -> list[Future]:
    """
    The runs of ``nodes`` resolving on a query worker, each done once its
    result is applied on the session's event loop or a later run superseded
    it, e.g. for an assistant to wait for before reading their outputs.
    """
    return [
        future for node in nodes
        if (future := getattr(node, "_resolving", None)) is not None and not future.done()
    ]


def _fetch_preview(pipeline: Pipeline) -> None:
    try:
        fetch(pipeline, _PREVIEW_FETCH)
    except Exception as exc:
        message = str(exc).strip().splitlines()
        _PREVIEW_FAILED[pipeline] = message[0] if message else type(exc).__name__


def in_background(
    work: Callable[[], Any], done: Callable[[], Any], pool: ThreadPoolExecutor | None = None,
) -> None:
    """
    Run ``work`` on a worker thread of ``pool`` (by default the previews')
    and then ``done`` on the session's event loop, e.g. to read a table's
    metadata for a view; both at once outside a served session.
    """
    if not _in_served_session():
        work()
        done()
        return
    doc = pn.state.curdoc
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    def finished(future):
        if not future.cancelled():
            if (exc := future.exception()) is not None:
                logger.warning("Could not read the data: %s", type(exc).__name__)
            _schedule(done, doc, loop)

    (pool or _preview_pool()).submit(in_session(work)).add_done_callback(finished)


def _schedule(callback: Any, doc: Any, loop: asyncio.AbstractEventLoop | None) -> bool:
    """
    Run ``callback`` on the event loop that asked for the preview, if it is
    still there; whether it was scheduled or run.
    """
    if doc is not None:
        try:
            doc.add_next_tick_callback(callback)
        except Exception:
            # A closed document no longer owns a callback. Never run it off the document lock.
            logger.debug("Could not schedule a document callback", exc_info=True)
            return False
    elif loop is not None:
        try:
            loop.call_soon_threadsafe(callback)
        except RuntimeError:
            if not loop.is_closed():
                raise
            return False
    else:
        callback()
    return True


def _preview_future(pipeline: Pipeline) -> Future | None:
    """The background fetch of ``pipeline``'s preview rows, if one is queued or running."""
    with _PREVIEW_LOCK:
        pending = _PREVIEW_PENDING.get(pipeline)
    return pending[0] if pending is not None else None


def _pipeline_preview(node: LumenNode, pipeline: Pipeline) -> Any:
    """
    The rows a card previews for ``pipeline``, without querying on the
    event loop. Rows already fetched are shown as they are. Otherwise, on
    the event loop, a worker fetches them while the card says so, and the
    node's card refreshes once they are there; elsewhere they are fetched
    straight away. A failure is kept, so the query is not run again until
    the pipeline changes or is forgotten.
    """
    if (rows := _fetched_preview(pipeline)) is not None:
        return rows
    if (failed := _PREVIEW_FAILED.get(pipeline)) is not None:
        return f"No preview: {failed}"
    if not _blocks_event_loop():
        _fetch_preview(pipeline)
        if (failed := _PREVIEW_FAILED.get(pipeline)) is not None:
            return f"No preview: {failed}"
        return _fetched_preview(pipeline)
    with _PREVIEW_LOCK:
        previous = node._preview_of() if node._preview_of is not None else None
        if previous is not None and previous is not pipeline and previous in _PREVIEW_PENDING:
            future, waiters = _PREVIEW_PENDING[previous]
            waiters.discard(node)
            # A slider dragged over a filter builds a pipeline per value; only the last one is wanted.
            if not waiters:
                future.cancel()
        node._preview_of = weakref.ref(pipeline)
        if pipeline in _PREVIEW_PENDING:
            _PREVIEW_PENDING[pipeline][1].add(node)
            return "Fetching rows..."
        waiters = weakref.WeakSet([node])
        pool = _preview_pool()
        doc = pn.state.curdoc if getattr(pn.state.curdoc, "session_context", None) else None
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        def refresh():
            for waiter in list(waiters):
                if waiter._object is pipeline:
                    waiter._preview_rev += 1

        def done(future: Future) -> None:
            with _PREVIEW_LOCK:
                _PREVIEW_PENDING.pop(pipeline, None)
            if not future.cancelled():
                _schedule(refresh, doc, loop)

        future = pool.submit(in_session(_fetch_preview), pipeline)
        _PREVIEW_PENDING[pipeline] = (future, waiters)
    future.add_done_callback(done)
    return "Fetching rows..."


# The inputs of a Lumen node that carry the data it shows or transforms; its other inputs,
# e.g. a filter's value or selection, only control which of that data it keeps.
DATA_INPUTS = ("pipeline", "source")


def reads_as_data(editor: Any, via: Sequence[Mapping[str, Any]]) -> bool:
    """
    Whether the edges ``via`` (see ``panel_flowdash.node_actions``) carry
    the reporting node's data to the view asking, rather than a value
    controlling a Lumen node on the way, e.g. a SQL node's distinct values
    feeding a filter's ``value``, which labels nothing the filter passes on.
    """
    if not via or editor is None:
        return True
    instances = {name: editor.node_component(node) for node, name in editor.node_names().items()}
    for edge in via:
        name, port = edge["to"].rsplit(".", 1)
        if isinstance(instances.get(name), LumenNode) and port not in DATA_INPUTS:
            return False
    return True


def refresh_provenance(node: LumenNode) -> None:
    """Have the dashboard of ``node`` offer the provenance labels of it and the nodes downstream anew."""
    editor = node.editor
    refresh = getattr(editor, "refresh_provenance", None)
    if refresh is None or (node_id := node.node_id()) is None:
        return
    try:
        refresh(nodes=[node_id])
    except Exception:
        logger.exception("Could not refresh the provenance labels of a dashboard.")


class LumenNode(Viewer):

    _object = param.Parameter(default=None, precedence=-1)

    _error = param.String(default=None, allow_None=True, precedence=-1)

    # Bumped when the rows a card previews arrive, so the card refreshes.
    _preview_rev = param.Integer(default=0, precedence=-1)

    # The dashboard's global filters that reach the node as a view, by column, see GlobalFilterTarget.
    _global_filters = param.Dict(default={}, precedence=-1)

    __abstract = True

    _preview_of: weakref.ref | None = None

    def __init__(self, **params):
        editor = current_dashboard()
        self._editor = weakref.ref(editor) if editor is not None else None
        self._node_id = current_node_id()
        # Taken now, while the editor creating the node is known; it follows later bindings.
        self._context = dashboard_context()
        super().__init__(**params)
        if editor is not None and self._reads_source:
            _watch_refresh(editor, self)

    @property
    def editor(self) -> Any:
        return self._editor() if self._editor is not None else None

    def node_id(self) -> str | None:
        """The id of the node the component was created for."""
        if self._node_id is None and self.editor is not None:
            self._node_id = self.editor.node_id(self)
        return self._node_id

    # Whether the node reads a source directly, and so runs again on the dashboard's refresh.
    _reads_source: ClassVar[bool] = False

    def _read_source(self) -> Any:
        """The source the node reads, if it reads one directly."""
        return getattr(self, "source", None)

    def _refresh_sources(self) -> list[Source] | None:
        """
        The sources whose caches the dashboard's refresh clears before it
        runs the node again, or None if the refresh leaves the node alone.
        Only nodes that read a source run again: each builds a new pipeline,
        which flows downstream and is fetched afresh, so one refresh runs
        each query once.
        """
        source = self._read_source()
        inputs = source if isinstance(source, (list, tuple)) else [source]
        # A SQL node's result changes when that node runs again, which runs this node then.
        if any(is_derived(source) for source in inputs):
            return None
        return [source for source in inputs if isinstance(source, Source)]

    def _resolve(self) -> Any:
        raise NotImplementedError

    def _resolve_result(self, resolve: Callable[[], Any] | None = None) -> tuple[Any, ...]:
        """``(result, error)`` of ``resolve``, by default ``_resolve``, which ``_apply`` takes."""
        try:
            pipeline = getattr(self, "pipeline", None)
            require_access(pipeline, self._context)
            result = (resolve or self._resolve)()
            require_access(pipeline, self._context)
            require_access(result, self._context)
            return result, None
        except Exception as exc:
            return None, self._error_text(exc)

    # Bumped per run, so the result of a run superseded while it resolved off the loop is dropped.
    _run = 0

    # The latest run resolving on a query worker, done once its result is applied or dropped.
    _resolving: Future | None = None

    def _refresh(self, *events):
        self._run += 1
        self._apply(*self._resolve_result())

    def _refresh_off_loop(self) -> None:
        """
        Resolve the node on a query worker in a served session and apply the
        result on its event loop, so a slow query blocks neither the session
        nor the others; elsewhere, e.g. headless, where the caller reads the
        outputs right after a change, at once.
        """
        if not _in_served_session():
            LumenNode._refresh(self)
            return
        self._run += 1
        run, doc = self._run, pn.state.curdoc
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        applied: Future = Future()
        self._resolving = applied

        def apply(result):
            try:
                if run == self._run:
                    self._apply(*result)
            finally:
                applied.set_result(None)

        def resolved(future):
            if future.cancelled():
                applied.cancel()
                return
            # _resolve_result reports errors as its result; this is one raised around it, e.g. by in_session.
            exc = future.exception()
            result = (None, str(exc) or type(exc).__name__) if exc is not None else future.result()
            scheduled = False
            try:
                scheduled = _schedule(lambda: apply(result), doc, loop)
            finally:
                if not scheduled:
                    applied.set_result(None)

        _query_pool().submit(in_session(self._resolve_result)).add_done_callback(resolved)

    def _apply(self, obj: Any, error: str | None) -> None:
        self.param.update(_object=obj, _error=error)

    def _error_text(self, exc: Exception) -> str:
        return str(exc)

    def _denied(self) -> bool:
        try:
            require_access(self._object, self._context)
            require_access(getattr(self, "pipeline", None), self._context)
        except PermissionError:
            return True
        return False

    def _value(self):
        if self._denied():
            return param.ReactiveError(PermissionError(DENIED))
        if self._error is not None:
            return param.ReactiveError(ValueError(self._error))
        return self._object

    @param.depends("_object", "_error", "_global_filters")
    def _render(self):
        if self._denied():
            return text_alert(DENIED, severity="error")
        if self._error:
            return text_alert(self._error, severity="error")
        return self._body()

    def _body(self):
        return pn.ui.Str(str(self._object))

    def __flowdash_preview__(self, output: str | None = None) -> Any:
        if self._error is not None or self._object is None or self._denied():
            return None
        if isinstance(self._object, Pipeline):
            return _pipeline_preview(self, self._object)
        return self._object

    def __panel__(self):
        return pn.panel(self._render)


class GlobalFilterTarget:
    """
    A node that applies FlowDash's global filters to what it shows, by
    adding them to the query of its pipeline (panel-flowdash's
    ``FilterTarget`` protocol). Only what the node shows is filtered, never
    its outputs, so nodes downstream still see every row, as for any
    component FlowDash filters. An older panel-flowdash never calls these
    methods, and the node shows every row.
    """

    # The parameters whose change can change the columns of ``_filter_pipeline``.
    _filter_inputs: ClassVar[tuple[str, ...]] = ("_object",)

    def __init__(self, **params):
        super().__init__(**params)
        self._declared = self.__flowdash_columns__()
        self.param.watch(self._columns_changed, list(self._filter_inputs))

    def _filter_pipeline(self) -> Any:
        """The pipeline whose rows the node shows, before the global filters."""
        return self._object

    def _shown(self, pipeline: Any) -> Any:
        """``pipeline`` with the global filters that reach the node."""
        return globally_filtered(pipeline, self._global_filters, row_ceiling(self.editor))

    def __flowdash_columns__(self) -> dict[str, str | None] | None:
        return filter_columns(self._filter_pipeline())

    def __flowdash_apply_filters__(self, filters: Mapping[str, Any]) -> dict[str, str]:
        """Apply ``filters`` to what the node shows; return why it skips the others, by column."""
        filters = dict(filters)
        if filters != self._global_filters:
            self._global_filters = filters
        pipeline = self._filter_pipeline()
        if not filters or not isinstance(pipeline, Pipeline):
            return {}
        return global_conditions(pipeline, filters)[1]

    def __flowdash_column_values__(self, column: str) -> list | tuple | None:
        span = _filter_widget(self.editor, column) == "range"
        return column_values(self._filter_pipeline(), column, FILTER_OPTIONS, span=span)

    def _columns_changed(self, *events):
        """
        Have FlowDash hand the node its filters again when its columns
        change without an input changing, e.g. when a query run off the
        event loop returns.
        """
        columns = self.__flowdash_columns__()
        if columns == self._declared:
            return
        self._declared = columns
        request_filters(self)


def _filter_widget(editor: Any, column: str) -> str | None:
    """The widget the editor's global filter on ``column`` names, if it names one."""
    try:
        filters = editor.filters
    except Exception:
        return None
    entry = next((f for f in filters or () if isinstance(f, dict) and f.get("column") == column), None)
    return entry.get("widget") if entry else None


def _track_ref(node: LumenNode) -> None:
    """Refresh ``node``, which names a host source by ref, when ``bind_source`` binds that ref."""
    if node.editor is not None:
        _SOURCE_NODES.setdefault(node.editor, weakref.WeakSet()).add(node)


def _ref_source(ref: str, context: Mapping[str, Any]) -> Source | None:
    """The host source ``ref`` names, None for no ref; an unknown ref raises with the refs there are."""
    if not ref:
        return None
    source = _raw_source(ref, context)
    if source is None:
        raise ValueError(missing_source(ref, authorized_sources(context)))
    if not can_access_source(source, context):
        raise PermissionError(DENIED if document_read(source) else access_denied_source(ref))
    return source


@register(
    component=True, page=False, title="Lumen Source", icon="storage",
    description=(
        "An app data source, named by its ref, for SQL nodes or tables sharing one connection; a table "
        "node can name the ref itself."
    ),
    config=["ref"],
    check_config=check_source_config,
    contract=SourceContract(),
    config_choices=source_choices,
    provides=[{"key": "source", "type": SOURCE_TYPE}],
    **palette_presets(source_presets),
)
class SourceNode(LumenNode):

    ref = param.String(default="", doc="Name of a source the host provides.")

    def __init__(self, **params):
        super().__init__(**params)
        _track_ref(self)

    @param.depends("ref", watch=True, on_init=True)
    def _refresh(self, *events):
        super()._refresh()

    def _resolve(self) -> Source | None:
        return _ref_source(self.ref, self._context)

    @param.output(param.Parameter)
    @param.depends("_object", "_error")
    def source(self):
        return self._value()

    def _body(self):
        source = self._object
        if source is None:
            return pn.ui.Markdown("No source")
        tables = ", ".join(authorized_tables(source, self._context))
        return markdown_pane(escape_markdown(f"{self.ref}: {tables}"))

    def __flowdash_preview__(self, output: str | None = None) -> pd.DataFrame | str | None:
        if self._error is not None or self._object is None:
            return None
        if document_read(self._object):
            return None if self._denied() else ", ".join(authorized_tables(self._object, self._context))
        return _source_summary(self, self._object, authorized_tables(self._object, self._context))

    def __flowdash_definition__(self) -> tuple[str, str] | None:
        """The source's spec as YAML, read only in FlowDash's code panel, with its credentials hidden."""
        if self._error is not None or self._object is None:
            return None
        if document_read(self._object):
            return None
        spec = self._object.to_spec()
        restricted = restricted_tables(self._object, self._context)
        if restricted and isinstance(declared := spec.get("tables"), Mapping):
            spec["tables"] = {name: table for name, table in declared.items() if name not in restricted}
        elif restricted and isinstance(declared, list):
            spec["tables"] = [name for name in declared if name not in restricted]
        spec = redact_spec({"type": spec.pop("type", None), **spec} if "type" in spec else spec)
        return "yaml", yaml.safe_dump(spec, sort_keys=False, allow_unicode=True)


def single_number(data: Any) -> float | int | None:
    """
    The one cell of a result of one row and one column as a Python number,
    None if it is NULL, raising ``ValueError`` for a result of another shape
    or a cell that is not a number.
    """
    if data is None:
        return None
    rows, columns = data.shape
    if (rows, columns) != (1, 1):
        raise ValueError(
            f"A number needs a result of one row and one column, e.g. SELECT SUM(x) FROM t; "
            f"this query returns {rows:,} row{'' if rows == 1 else 's'} and "
            f"{columns:,} column{'' if columns == 1 else 's'}."
        )
    value = python_value(data.iat[0, 0])
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return None
    if isinstance(value, Decimal):
        value = float(value)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"A number needs a numeric result; the query's {data.columns[0]!r} is "
            f"{type(value).__name__} {value!r}."
        )
    return value


def _editor_of(node: Any) -> Any:
    return getattr(node, "editor", None)


def pipeline_frame(pipeline: Pipeline, node: Any = None) -> Any:
    """A pipeline's rows, at most the row ceiling of the source node's editor, for an input taking a DataFrame."""
    editor = _editor_of(node)
    require_access(pipeline, getattr(editor, "context", None))
    return fetch(pipeline, row_ceiling(editor))


class QueryablePipeline:
    """
    A Lumen pipeline as FlowDash's views read it: a ``Queryable`` whose rows
    come from ``fetch``, so a view's reads keep the row ceiling, the query
    timeout, the fetch cache and the audit log that ``Pipeline.to_frame``
    would skip. Filters a view pushes down give a new adapter over the
    filtered pipeline; the rest of the pipeline's interface is read through.
    """

    def __init__(self, pipeline: Pipeline, ceiling: int = RESULT_LIMIT, editor: Any = None):
        require_access(pipeline, getattr(editor, "context", None))
        self._pipeline = pipeline
        self._ceiling = ceiling
        self._editor = editor

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name in ("_pipeline", "_editor"):
            raise AttributeError(name)
        return getattr(self._pipeline, name)

    def schema(self) -> dict[str, Any]:
        return self._pipeline.schema()

    def distinct_values(self, col: str, limit: int = 200) -> list[Any]:
        values = self._pipeline.distinct_values(col, limit)
        record_query(self._pipeline.source, tables=[self._pipeline.table])
        return values

    def column_span(self, col: str) -> tuple[Any, Any] | None:
        span = self._pipeline.column_span(col)
        record_query(self._pipeline.source, tables=[self._pipeline.table])
        return span

    def filterable_columns(self) -> list[str]:
        """The columns a filter can use: the result's own and the dimensions of a metric it aggregates."""
        return list(filter_columns(self._pipeline) or ())

    def filter_values(self, column: str) -> list[Any] | tuple[Any, Any] | None:
        """The ``(min, max)`` of a column its filter shows as a range, the distinct values of any other; unnamed, a number or time column of the result is a range; a metric dimension the result lacks lists its values."""
        dimension = metric_dimensions(self._pipeline).get(column)
        kind = dimension[1] if dimension else (pipeline_column_types(self._pipeline) or {}).get(column)
        widget = _filter_widget(self._editor, column)
        span = widget == "range" if widget else (dimension is None and kind in _RANGE_KINDS)
        return column_values(self._pipeline, column, FILTER_OPTIONS, span=span)

    def apply_filters(self, predicates: Any) -> tuple[QueryablePipeline, list[Any]]:
        from panel_flowdash.queryable import UnappliedFilter

        dimensions = metric_dimensions(self._pipeline)
        pipeline, unapplied, conditions, remaining = self._pipeline, [], [], []
        shapes = []
        for predicate in predicates:
            if predicate.op == "within" and any(field in dimensions for field in predicate.fields):
                # Only dimensions absent from the result need resolving here. The SQL
                # compiler maps grouped dimensions, which the metric projects itself.
                x, y = predicate.fields
                shape = dataclasses.replace(
                    predicate, field=dimensions[x][0] if x in dimensions else x,
                    y=dimensions[y][0] if y in dimensions else y,
                )
                shapes.append((x, shape))
            elif predicate.field in dimensions:
                found, mismatched = global_conditions(self._pipeline, {predicate.field: predicate})
                conditions += found
                unapplied += [UnappliedFilter(column, reason) for column, reason in mismatched.items()]
            else:
                remaining.append(predicate)
        if conditions:
            pipeline = conditioned_pipeline(pipeline, conditions, self._ceiling)
        for field, shape in shapes:
            pipeline, missed = pipeline.apply_filters([shape])
            unapplied.extend(UnappliedFilter(field, error.reason) for error in missed)
        filtered, rest = pipeline.apply_filters(remaining)
        return QueryablePipeline(filtered, self._ceiling, self._editor), [*unapplied, *rest]

    def _derived(self, pipeline: Pipeline | None, read: Callable[[Any], Any], same_rows: bool = True) -> Any:
        """
        An adapter over ``pipeline``, a step of this one's query, which has
        the same rows if ``same_rows``, so a metric's dimensions still
        filter it before it aggregates and its fetch counts this one's rows;
        else ``read`` of the rows up to the row ceiling, for a pipeline that
        does not run as one query.
        """
        if pipeline is None:
            from panel_flowdash.queryable import NarwhalsQueryable

            return read(NarwhalsQueryable(self.to_frame()))
        if pipeline is self._pipeline:
            return self
        if same_rows:
            with _SOURCE_CACHE_LOCK:
                _COPY_OF[pipeline] = weakref.ref(self._pipeline)
            if _metric_step(pipeline) is not None:
                pipeline = _keep_dimensions(self._pipeline, pipeline)
        return QueryablePipeline(pipeline, self._ceiling, self._editor)

    def select(self, columns: Sequence[str]) -> Any:
        """
        The pipeline limited to ``columns`` in its query, for a view reading
        only those, unless its rows are fetched already, e.g. by a data
        node, which the view then shares rather than query again.
        """
        if _holds_rows(self._pipeline, self._ceiling):
            return self
        return self._derived(self._pipeline.selected_pipeline(columns), lambda q: q.select(columns))

    def sorted(self, order: Sequence[tuple[str, bool]]) -> Any:
        """
        The pipeline sorted by ``(column, descending)`` pairs in its query,
        before the row ceiling cuts it; a node's own lower limit, e.g. a
        SQL node's top N, still picks the rows that are sorted.
        """
        return self._derived(self._pipeline.sorted_pipeline(order, self._ceiling), lambda q: q.sorted(order))

    def grouped(self, by: str, column: str, how: str, top: int = 0) -> Any:
        """
        ``column`` reduced by ``how`` per value of ``by`` in the pipeline's
        query, over all of its rows up to its own limit, if lower than the
        row ceiling.
        """
        return self._derived(
            self._pipeline.grouped_pipeline(by, column, how, top, self._ceiling),
            lambda q: q.grouped(by, column, how, top), same_rows=False,
        )

    def to_frame(self, *, limit: int | None = None) -> Any:
        import narwhals as nw

        require_access(self._pipeline, getattr(self._editor, "context", None))
        # SpecView requests one extra row to decide whether to show the truncation warning.
        probe = limit == self._ceiling + 1
        rows = self._ceiling if limit is None else min(limit, self._ceiling)
        return nw.from_native(_fetch(self._pipeline, rows, NODE_TIMEOUT, probe=probe))


def pipeline_queryable(pipeline: Pipeline, node: Any = None) -> QueryablePipeline:
    """A pipeline for an input taking a ``Queryable``, e.g. a view, which pushes its filters into the query."""
    return QueryablePipeline(pipeline, row_ceiling(_editor_of(node)), _editor_of(node))


def pipeline_number(pipeline: Pipeline, node: Any = None) -> float | int | None:
    """The number of a pipeline of one row of one number, for an input taking a number, e.g. a KPI."""
    return single_number(pipeline_frame(pipeline, node))


def pipeline_source(pipeline: Pipeline) -> BaseSQLSource:
    """A SQL or metric node's source plus its result as a table, for another SQL node's ``source``."""
    source = result_source(pipeline)
    if source is None:
        raise ValueError(
            "Only the result of a SQL or metric node can be queried by another SQL node; "
            "connect the source instead."
        )
    return source


def _describe_source(source: Any) -> str:
    for (_, table, *_rest), derived in [_result_entry(p) for p in list(_RESULT_PIPELINES)]:
        if derived is source:
            return f"it as table `{table}`"
    return "it as a source"


register_converter(PIPELINE_TYPE, "DataFrame", pipeline_frame)
# FlowDash's views take the pipeline itself, so their filters, columns and row limit are part of
# its query.
register_converter(PIPELINE_TYPE, "Queryable", pipeline_queryable)
register_converter(PIPELINE_TYPE, "Number", pipeline_number)
register_converter(PIPELINE_TYPE, SOURCE_TYPE, pipeline_source, describe=_describe_source)


def sql_completions(config: dict[str, Any], inputs: dict[str, Any]) -> dict[str, Any] | None:
    """
    The table and column names of the wired source, completed in the SQL
    field while typing. Columns come from the schemas the source stored, or
    are read once per table otherwise.
    """
    try:
        source = merge(inputs.get("source"))
    except ValueError:
        return None
    if not isinstance(source, Source) or is_failure(source):
        return None
    tables = authorized_tables(source)
    stored = source._get_schema_cache() or {}
    types: dict[str, str] = dict.fromkeys(tables, "table")
    words = list(tables)
    for table in tables:
        schema = stored.get(table)
        if not isinstance(schema, dict):
            try:
                schema = source.get_schema(table)
            except Exception:
                continue
        for column, spec in schema.items():
            if column == "__len__" or column in types:
                continue
            words.append(column)
            types[column] = spec.get("type", "") if isinstance(spec, dict) else ""
    return {"sql": Choices(words, restrict=False, types=types)}


@register(
    component=True, page=False, title="Lumen SQL", icon="code",
    description=(
        "A read-only SQL query run by the source. Its `result` feeds what it is connected to in the "
        "form the input takes: a Lumen view or transform reads the query, a table its rows, a KPI its "
        "number when it is one row of one number such as SELECT SUM(x) FROM t, and another SQL node's "
        "`source` the source plus the result as table `table`. Connect several results of one source "
        "to `source` to join them."
    ),
    config=["sql", "table", "limit"],
    check_config=check_sql_config,
    requires=[{"key": "source", "type": SOURCE_TYPE, "required": True, "multiple": True}],
    provides=[{"key": "result", "type": PIPELINE_TYPE, "label": "Result"}],
    port_aliases=RESULT_FORMS,
    config_completions=sql_completions,
)
class SQLNode(GlobalFilterTarget, LumenNode):

    _reads_source = True

    source = param.Parameter(doc="""
        The upstream source, or several sources or earlier results of one
        source, whose result tables the query can join.""")

    sql = param.String(
        default="",
        label="SQL",
        doc="One read-only SELECT or WITH query.",
        metadata={"flowdash": {"widget": "code", "language": "sql"}},
    )

    table = param.String(default="", doc="Name of the result table; derived from the SQL if empty.")

    limit = param.Integer(default=None, bounds=(1, None), allow_None=True, doc="""
        Rows of the result to show, at most the host's row ceiling,
        which is also the default.""")

    @param.depends("source", "sql", "table", "limit", watch=True, on_init=True)
    def _refresh(self, *events):
        if self._input is None or not self.sql.strip() or self._primed():
            super()._refresh()
        else:
            self._refresh_off_loop()

    @property
    def _input(self) -> Any:
        """The node's inputs merged into one source, or None if they cannot be (``_resolve`` says why)."""
        inputs = list(self.source) if isinstance(self.source, (list, tuple)) else [self.source]
        cached, merged = getattr(self, "_merged", (None, None))
        if cached is None or len(cached) != len(inputs) or any(a is not b for a, b in zip(cached, inputs, strict=True)):
            try:
                merged = merge(self.source)
            except ValueError:
                merged = None
            self._merged = (inputs, merged)
        return merged

    def _source_edge(self, index: int) -> str | None:
        """The output, as ``node.port``, connected to the node's ``index``-th source input, if the editor tells."""
        try:
            from panel_flowdash.agent import own_name

            node = self.node_id()
            edges = self.editor.node_inputs(node, "source")
            return f"{own_name(edges[index]['source'])}.{edges[index]['source_port']}"
        except Exception:
            return None

    def _primed(self) -> bool:
        """Whether the caller already ran the query, so resolving it is quick and its result is read at once."""
        if not isinstance(self._input, BaseSQLSource):
            return True
        limit = effective_limit(self.editor, self.limit)
        try:
            root, statement = expand(self.sql, self._input)
            return (id(root), sql_node_statement(root, statement, limit)) in (_PRIMED.get() or {})
        except Exception:
            return True

    def _resolve(self) -> Pipeline | None:
        if not self.sql.strip():
            return None
        inputs = self.source if isinstance(self.source, (list, tuple)) else [self.source]
        for index, value in enumerate(inputs):
            if is_failure(value):
                raise ValueError(f"The source failed: {failure_text(value)}")
            if value is not None and not isinstance(value, BaseSQLSource):
                raise ValueError(not_a_source(value, self._source_edge(index)))
        merge(self.source)
        if self._input is None:
            return None
        if not can_access_source(self._input, self._context):
            raise PermissionError(access_denied_source(self._input.name))
        if denied := sql_access_denied(self.sql, self._input, self._context):
            raise PermissionError(denied)
        limit = effective_limit(self.editor, self.limit)
        return compile_sql(
            self._input, self.sql, self.table or default_table(self.sql), limit,
            context=self._context, node=self.node_id(),
        )

    def _error_text(self, exc: Exception) -> str:
        """The error as one readable message, with the line and column of the query it concerns."""
        diagnostic = getattr(exc, "diagnostic", None)
        if diagnostic is None and isinstance(self._input, BaseSQLSource) and not isinstance(
            exc, (ValueError, PermissionError, QueryTimeoutError)
        ):
            limit = effective_limit(self.editor, self.limit)
            try:
                root, statement = expand(self.sql, self._input)
            except Exception:
                root, statement = self._input, self.sql
            diagnostic = _engine_error(
                exc, sql_node_statement(root, statement, limit), self.sql, dialect=_read(self._input.dialect)
            )
        text = ANSI_ESCAPE.sub("", str(diagnostic if diagnostic is not None else exc)).strip()
        line, column = getattr(diagnostic, "line", None), getattr(diagnostic, "column", None)
        if line and column:
            return f"Line {line}, column {column}: {text}"
        return f"Line {line}: {text}" if line else text

    @param.output(param.Parameter)
    @param.depends("_object", "_error")
    def result(self):
        return self._value()

    def _body(self):
        pipeline = self._object
        if pipeline is None:
            return pn.ui.Markdown("Waiting for a source and a query")
        data = fetch(self._shown(pipeline), row_ceiling(self.editor)) if self._global_filters else pipeline.data
        return data_table(data)

    def __flowdash_preview__(self, output: str | None = None) -> Any:
        if self._error is not None or self._object is None:
            return None
        if self._denied():
            return None
        data = self._object.data
        return _pipeline_preview(self, self._object) if data is None else data

    def __flowdash_provenance__(self, via: Sequence[Mapping[str, Any]] = ()) -> dict[str, str] | None:
        """
        The "Custom query" label of the views reading the node's data, saying how
        its query computes their numbers and that no metric was used, and
        through an edge that aggregates its rows how it does so too. Rows a
        query only picks are not labelled unless they are one row or an edge
        aggregates them, nor data the node only controls, e.g. through a
        filter's ``value``.
        """
        if not self.sql.strip() or self._error is not None or self._object is None:
            return None
        if not reads_as_data(self.editor, via):
            return None
        from .save_metric import (
            ADHOC_LABEL, aggregating_step, describe_adhoc_reading,
            describe_query, picks_rows,
        )

        dialect = _read(getattr(self._input, "dialect", None))
        aggregated = any(step.get("op") == "aggregate" for edge in via for step in edge.get("transform") or [])
        picks = picks_rows(self.sql, dialect)
        rows = None
        if aggregated or picks:
            data = self._object.data
            rows = len(data) if isinstance(data, pd.DataFrame) else None
        step = aggregating_step(via, rows) if aggregated else None
        if picks and step is None and rows != 1:
            return None
        detail = describe_query(self.sql, dialect)
        if step is not None:
            detail = describe_adhoc_reading(*step, detail)
        return {"label": ADHOC_LABEL, "detail": detail, "kind": "ad hoc"}

    @param.depends("_object", "_error", watch=True)
    def _provenance_changed(self):
        # The label reads the result, which changes when the query runs rather than on an edit.
        refresh_provenance(self)

class PipelineNode(GlobalFilterTarget, LumenNode):
    """A node whose output is a lazy pipeline, previewed only when its view is shown."""

    __abstract = True

    _waiting = ""

    def _apply(self, obj: Any, error: str | None) -> None:
        old = self._object
        super()._apply(obj, error)
        # Drop the replaced pipeline's SQL entry so toggling a filter value back re-runs fresh SQL.
        if isinstance(old, Pipeline) and old is not self._object and old is not getattr(self, "pipeline", None):
            _forget_pipeline_sql(old)

    def _body(self):
        pipeline = self._object
        if pipeline is None:
            return markdown_pane(escape_markdown(self._waiting))
        preview = fetch(self._shown(pipeline), PREVIEW_ROWS)
        return data_table(preview)

    def __panel__(self):
        return pn.ui.ParamMethod(self._render, lazy=True, sizing_mode="stretch_both")


@register(
    component=True, page=False, title="Lumen Table", icon="table_chart",
    description=(
        "A table of an app source, picked by the source's ref and the table's name. Its pipeline "
        "fetches nothing itself: filters and the limit join the source's query. A connected source node "
        "is read instead of ref, to share one."
    ),
    config=["ref", "table", "limit"],
    check_config=check_table_config,
    contract=SourceContract(),
    config_choices=table_choices,
    requires=[{"key": "source", "type": SOURCE_TYPE, "required": False}],
    provides=[{"key": "pipeline", "type": PIPELINE_TYPE}],
    **palette_presets(table_presets),
)
class TableNode(PipelineNode):

    _reads_source = True

    source = param.Parameter(doc="A source node's output, read instead of ref while connected.")

    ref = param.String(default="", doc="Name of a source the host provides, read when no source is connected.")

    table = param.String(default="", doc="Name of a table of the source.")

    limit = param.Integer(default=None, bounds=(1, None), allow_None=True, doc="""
        Rows the source returns at most, at most the host's row ceiling,
        which is also the default. It caps the rows after the filters of
        filter nodes downstream, which become part of the same query, so
        it is not a sample the filters then narrow.""")

    _waiting = "Pick a source and a table"

    def __init__(self, **params):
        super().__init__(**params)
        _track_ref(self)

    @param.depends("source", "ref", "table", "limit", watch=True, on_init=True)
    def _refresh(self, *events):
        super()._refresh()

    def _read_source(self) -> Any:
        if self.source is not None:
            return self.source
        try:
            return _ref_source(self.ref, self._context)
        except (ValueError, PermissionError):
            return None

    def _resolve(self) -> Pipeline | None:
        source = self.source if self.source is not None else _ref_source(self.ref, self._context)
        if source is None or not self.table:
            return None
        if not can_access_table(source, self.table, self._context):
            # A table the session may not read is reported like one the source lacks
            raise ValueError(missing_table(source, self.table, self._context))
        return table_pipeline(source, self.table, effective_limit(self.editor, self.limit), context=self._context)

    @param.output(param.Parameter)
    @param.depends("_object", "_error")
    def pipeline(self):
        return self._value()


@register(
    component=True, page=False, title="Lumen Filter", icon="filter_alt",
    description=(
        "Keeps a pipeline's rows whose field matches value: one value, a list or a (start, end) range; "
        "empty keeps all. Or the selection input takes a chart's selection, field optional. A SQL "
        "source filters in its query, before the limit."
    ),
    config=["field"],
    check_config=check_filter_config,
    config_choices=filter_choices,
    requires=[
        {"key": "pipeline", "type": PIPELINE_TYPE, "required": True},
        {"key": "value", "required": False, "blocking": False},
        {"key": "selection", "type": SELECTION_TYPE, "required": False, "blocking": False},
    ],
    provides=[{"key": "filtered", "type": PIPELINE_TYPE}],
)
class FilterNode(PipelineNode):

    pipeline = param.Parameter(doc="The upstream pipeline.")

    value = param.Parameter(doc="The value to keep, e.g. a widget's selection.")

    selection = param.ClassSelector(class_=Selection, default=None, allow_None=True, doc="""
        A plot selection; each of its predicates becomes a condition.""")

    field = param.String(
        default="", doc="The column to filter on.",
        metadata={"flowdash": {"choices": "columns", "of": "pipeline"}},
    )

    _waiting = "Waiting for a pipeline and a field"

    def __init__(self, **params):
        self.matched_values: list[tuple[str, str]] = []
        super().__init__(**params)

    @param.depends("pipeline", "value", "selection", "field", watch=True, on_init=True)
    def _refresh(self, *events):
        super()._refresh()

    def _resolve(self) -> Pipeline | None:
        if self.pipeline is None or not (self.field or self.selection is not None):
            self.matched_values = []
            return None
        limit = row_ceiling(self.editor)
        pipeline = self.pipeline
        self.matched_values = []
        if self.field:
            value = self.value
            if filter_value(value) and (isinstance(value, str) or (isinstance(value, list) and any(isinstance(v, str) for v in value))):
                from .choices import match_filter_value

                value, matched = match_filter_value(
                    pipeline, self.field, value, context=self._context, allow_live=False,
                )
                self.matched_values = matched
            pipeline = filtered_pipeline(pipeline, self.field, value, limit)
        if self.selection is not None and not self.selection.empty:
            selection = self.selection
            shapes = [p for p in selection.predicates if p.op == "within"]
            if shapes:
                single = tuple(p for p in selection.predicates if p.op != "within")
                selection = dataclasses.replace(selection, predicates=single)
            pipeline = conditioned_pipeline(pipeline, selection_conditions(selection), limit, buckets=True)
            if shapes:
                selected, missed = pipeline_queryable(pipeline, self).apply_filters(shapes)
                if missed:
                    raise ValueError(" ".join(f"Cannot filter on {u.column!r}: {u.reason}." for u in missed))
                pipeline = selected._pipeline
        return pipeline

    @param.output(param.Parameter)
    @param.depends("_object", "_error")
    def filtered(self):
        return self._value()


def _read_tables(sql: str, source: BaseSQLSource) -> dict[str, list[str]]:
    """
    The columns of each of ``source``'s tables in the FROM and JOINs of
    ``sql``'s outermost query, which a filter on a SQL metric may filter
    inside it (see ``OuterRelations``); a table a subquery or a CTE reads,
    or a CTE of the table's name, is left alone, so a filter never changes,
    say, a total a share is taken of.
    """
    parsed = sqlglot.parse_one(sql, read=None if source.dialect == "any" else source.dialect)
    read: dict[str, list[str]] = {}
    for arm in OuterRelations(parsed, dict.fromkeys(source.get_tables(), ())).arms:
        for table, _ in arm:
            if table not in read:
                read[table] = list(table_columns(source, table))
    return read


def _metric_schema_refs(caches: tuple) -> tuple | None:
    try:
        return tuple(None if cache is None else weakref.ref(cache) for cache in caches)
    except TypeError:
        return None


def _same_metric_caches(refs: tuple, caches: tuple) -> bool:
    return len(refs) == len(caches) and all(
        (cache is None) if ref is None else ref() is cache for ref, cache in zip(refs, caches, strict=True)
    )


def _decorate_metric_schema(schema: dict[str, Any], metric: Metric) -> dict[str, Any]:
    for name, spec in schema.items():
        field = metric.measures.get(name) or metric.dimensions.get(name)
        if field is None:
            continue
        if field.format:
            spec["d3_format"] = field.format
        if field.description:
            spec["description"] = field.description
    return schema


def _metric_schema(
    metric: Metric,
    query: Query,
    pipeline: Pipeline,
    timeout: float,
    *,
    cache_source: Source | None = None,
    cache_sql: str | None = None,
) -> dict[str, Any]:
    """
    The schema of a metric pipeline's columns, from the engine's answer to
    its query without rows, with each measure's and dimension's ``d3_format``
    and ``description``.
    """
    plan = None
    if cache_sql is None:
        plan = sql_plan(pipeline)
        if plan is None:
            raise ValueError(f"The pipeline of metric {metric.name!r} does not compile to one SQL statement.")
    target_source = cache_source if cache_source is not None else root_of(query_source_of(pipeline.source))
    cache_key: tuple | None = None
    refs: tuple | None = None
    state = None
    if (
        document_read(pipeline.source) is None
        and not getattr(pipeline.source, "table_params", None)
        and not (_PRIMED.get() or {})
        and (state := source_token(target_source)) is not None
        and (refs := _metric_schema_refs(state[1])) is not None
    ):
        revision = target_source._revision() if hasattr(target_source, "_revision") else None
        if cache_sql is not None:
            sql_key: Any = cache_sql
        elif pipeline.source is target_source:
            sql_key = plan.sql
        else:
            tables = getattr(pipeline.source, "tables", None)
            sql_key = (plan.sql, tables.get(pipeline.table) if isinstance(tables, dict) else None)
        candidate = (state[0], revision, sql_key, _temporal(pipeline))
        try:
            hash(candidate)
        except TypeError:
            cache_key = None
        else:
            cache_key = candidate
    if cache_key is not None and state is not None:
        with _SOURCE_CACHE_LOCK:
            cached = _METRIC_SCHEMAS.get(target_source)
            entry = cached.get(cache_key) if cached is not None else None
            if entry is not None and _same_metric_caches(entry[0], state[1]):
                cached.move_to_end(cache_key)
                return _decorate_metric_schema(copy.deepcopy(entry[1]), metric)
    if plan is None:
        plan = sql_plan(pipeline)
        if plan is None:
            raise ValueError(f"The pipeline of metric {metric.name!r} does not compile to one SQL statement.")
    frame = execute(pipeline.source, SQLLimit(limit=0, write=pipeline.source.dialect).apply(plan.sql), timeout)
    raw_schema = get_dataframe_schema(_parse_temporal(pipeline, frame))["items"]["properties"]
    if cache_key is not None and refs is not None:
        with _SOURCE_CACHE_LOCK:
            # Store only if the source did not change while the LIMIT 0 query ran.
            now_state = _cache_state(target_source)
            now_rev = target_source._revision() if hasattr(target_source, "_revision") else None
            if (
                now_state is not None
                and tuple((g, t) for g, _, t in now_state) == cache_key[0]
                and now_rev == cache_key[1]
                and _same_metric_caches(refs, tuple(c for _, c, _ in now_state))
            ):
                cached = _METRIC_SCHEMAS.setdefault(target_source, OrderedDict())
                _bounded_set(cached, cache_key, (refs, copy.deepcopy(raw_schema)), _METRIC_SCHEMA_CACHE_SIZE)
    return _decorate_metric_schema(raw_schema, metric)


def metric_pipeline(metric: Metric, source: Source, query: Query, limit: int = RESULT_LIMIT,
                    timeout: float = NODE_TIMEOUT, table: str | None = None, *,
                    context: Mapping[str, Any] | None = None) -> Pipeline:
    """
    A pipeline of ``metric`` for ``query`` on ``source``, capped at
    ``limit`` rows, that fetches nothing until its data is read; only the
    engine's answer to its query without rows is asked for, for the
    columns. The compiled query passes ``check_query``. A filter node
    downstream filters a structured metric's rows before they are
    aggregated, and a SQL metric's tables inside its query, see
    ``conditioned_pipeline``. Its whole result is ``result_source``'s
    table ``table``, by default the metric's name. Raises ``MetricError``
    or ``ValueError``.
    """
    if is_failure(source):
        raise ValueError(f"The source failed: {failure_text(source)}")
    if not isinstance(source, BaseSQLSource):
        raise MetricError(f"Metric {metric.name!r} needs a SQL source; {type(source).__name__} does not run SQL.")
    context = dashboard_context() if context is None else context
    if document_read(source) or document_project(context):
        if not can_access_source(source, context) or not can_access_metric(metric, context):
            raise PermissionError(access_denied_metric(metric.name))
    original = source
    if policy := document_read(source):
        def permitted():
            return host_metrics(context).get(metric.name) == metric and can_access_metric(metric, context)

        source = source.create_sql_expr_source({}, read=policy.narrow(permitted))
    query, values = prepare(metric, query)
    dialect = source.dialect
    read = None if dialect == "any" else dialect
    if metric.form == "structured":
        if metric.table not in source.get_tables():
            raise MetricError(f"The source {metric.source!r} has no table {metric.table!r}.")
        columns = table_columns(source, metric.table)
        values = coerce_dimension_values(metric, values, columns)
        transform = aggregate(metric, query, values, dialect)
        transform.columns = list(columns)
        result = checked = transform.apply(table_sql(metric.table, read))
        if query.limit is not None and query.limit > limit:
            query = dataclasses.replace(query, limit=limit)
            transform = aggregate(metric, query, values, dialect)
            transform.columns = list(columns)
            checked = transform.apply(table_sql(metric.table, read))
        check_query(checked, source)
        pipeline = make_pipeline(
            source=source, table=metric.table, schema={}, name=metric.name,
            sql_transforms=[transform, SQLLimit(limit=limit, write=dialect)],
        )
        _METRIC_DIMENSIONS[pipeline] = {
            name: (dimension.column, column_kind(columns[dimension.column]))
            for name, dimension in metric.dimensions.items() if dimension.column in columns
        }
    else:
        sql = bind_sql(metric, values, dialect)
        check_query(sql, source)
        name = _free_table(source, metric.name)
        kwargs = {"materialize": False} if isinstance(source, DuckDBSource) else {}
        query_source = source.create_sql_expr_source({name: sql}, **kwargs)
        reads_from(query_source, source)
        prefilter = MetricPreFilter(
            tables=_read_tables(sql, source), write=dialect,
            boolean_literals=dialect not in NO_BOOLEAN_LITERALS,
        )
        cap = limit if query.limit is None else min(query.limit, limit)
        pipeline = make_pipeline(
            source=query_source, table=name, schema={}, name=metric.name,
            sql_transforms=[prefilter, SQLLimit(limit=cap, write=dialect)],
        )
        result = sql if query.limit is None else SQLLimit(limit=query.limit, write=dialect).apply(sql)
    pipeline.schema = _metric_schema(
        metric, query, pipeline, timeout,
        cache_source=original,
        cache_sql=checked if metric.form == "structured" else sql,
    )
    # The metric's whole result, not capped at ``limit``, for a SQL node to read.
    _set_result_entry(pipeline, [(original, _free_table(source, table or metric.name), result, pipeline.schema), None])
    return pipeline


def metric_query(config: Mapping[str, Any], parameters: Any = None) -> Query:
    """The ``Query`` a ``Lumen/metric`` node's config and ``parameters`` input ask for."""
    return Query(
        measures=list(dict.fromkeys(config.get("measures") or [])),
        dimensions=list(dict.fromkeys(config.get("dimensions") or [])),
        grain=config.get("grain") or None, order_by=list(dict.fromkeys(config.get("order_by") or [])),
        limit=config.get("limit"), parameters=merged_parameters(parameters),
    )


def merged_parameters(parameters: Any) -> dict[str, Any]:
    """
    The values a ``Lumen/metric`` node's ``parameters`` input holds: one
    mapping, or the mappings of the nodes wired to it, later ones winning.
    """
    if parameters is None:
        return {}
    items = [parameters] if isinstance(parameters, Mapping) else parameters
    if not isinstance(items, (list, tuple)) or not all(isinstance(item, Mapping) for item in items if item is not None):
        raise MetricError(
            "The parameters input takes a mapping of parameter names to values, e.g. {\"n\": 5}, or the "
            "outputs of Lumen Parameter nodes; wire a widget to a Lumen Parameter node first.", "parameters",
        )
    merged: dict[str, Any] = {}
    for item in items:
        merged.update(item or {})
    return merged


def check_metric_config(config: dict[str, Any], inputs: dict[str, Any]) -> Any:
    """
    Check a ``Lumen/metric`` config without running its query: the metric
    must exist, the picked measures, dimensions, grain and order belong to
    it and the values of the parameters input match their types, bounds and
    options.
    """
    name = config.get("metric")
    if not name:
        return None
    metrics = host_metrics()
    metric = metrics.get(name)
    if metric is not None and not can_access_metric(metric):
        # Reported like a metric that does not exist
        return CheckDiagnostic(missing_metric(name, authorized_metrics()), field="metric")
    if metric is None:
        failure = getattr(metrics, "failures", {}).get(name)
        if failure is not None:
            return CheckDiagnostic(failure.message, field="metric")
        return CheckDiagnostic(missing_metric(name, authorized_metrics()), field="metric")
    try:
        prepare(metric, metric_query(config, inputs.get("parameters")))
    except MetricError as exc:
        return CheckDiagnostic(str(exc), field=exc.field if exc.field in config else None)
    wired = inputs.get("parameters")
    if isinstance(wired, (list, tuple)):
        names = [name for item in wired if isinstance(item, Mapping) for name in item]
        twice = sorted({name for name in names if names.count(name) > 1})
        if twice:
            return _unverified(
                f"More than one Lumen Parameter node sets {', '.join(map(repr, twice))}; the one wired last wins."
            )
    return None


@register(
    component=True, page=False, title="Lumen Metric", icon="functions", tags=["transform"],
    description=(
        "An app metric, a named query over a source: pick measures, dimensions and a time grain; "
        "parameters takes parameter values and dimension filters, e.g. {\"n\": 5}. A filter downstream "
        "applies before aggregation. Its `result` feeds a view, a table or a KPI as they take it, and "
        "a SQL node's `source` as the source plus the metric's rows as a table named after the node."
    ),
    config=["metric", "measures", "dimensions", "grain", "order_by", "limit"],
    check_config=check_metric_config,
    config_choices=metric_choices,
    requires=[{"key": "parameters", "required": False, "blocking": False, "multiple": True}],
    provides=[{"key": "result", "type": PIPELINE_TYPE, "label": "Result"}],
    port_aliases=RESULT_FORMS,
    **palette_presets(metric_presets),
)
class MetricNode(PipelineNode):

    _reads_source = True

    def __init__(self, **params):
        super().__init__(**params)
        editor, doc = self.editor, _session_doc()
        # A node made outside a session, e.g. while a dashboard is loaded in a thread, keeps the editor's document.
        if editor is not None and (doc is not None or editor not in _METRIC_EDITORS):
            _METRIC_EDITORS[editor] = doc

    metric = param.String(default="", doc="Name of a metric the app defines.")

    measures = param.List(default=[], item_type=str, doc="The measures to compute.")

    dimensions = param.List(default=[], item_type=str, doc="The dimensions to group by.")

    grain = param.String(default="", doc="""
        What to truncate the time dimensions among the dimensions to, e.g.
        ``year``; empty keeps their values.""")

    order_by = param.List(default=[], item_type=str, doc="""
        Columns to sort by; a leading ``-`` sorts one descending, e.g.
        ``["-capacity_mw"]``.""")

    limit = param.Integer(default=None, bounds=(1, None), allow_None=True, doc="""
        Rows the metric returns at most, e.g. the top 10 with ``order_by``,
        at most the host's row ceiling, which is also the default.""")

    parameters = param.Parameter(default=None, doc="""
        Values of the metric's parameters by name, over their defaults, and
        of dimensions to filter by, e.g. ``{"n": 5, "state": ["TX", "IA"]}``:
        a mapping, or the outputs of the Lumen Parameter nodes wired to it.
        A value of None takes the default.""")

    _waiting = "Pick a metric"

    _source: Source | None = None

    @param.depends("metric", "measures", "dimensions", "grain", "order_by", "limit", "parameters",
                   watch=True, on_init=True)
    def _refresh(self, *events):
        # Building the pipeline asks the engine for its columns, a query that may be slow.
        if self.metric:
            self._refresh_off_loop()
        else:
            super()._refresh()

    @property
    def source(self) -> Source | None:
        return self._source

    def _config(self) -> dict[str, Any]:
        return {key: getattr(self, key) for key in ("measures", "dimensions", "grain", "order_by", "limit")}

    def _resolve_result(self, resolve: Callable[[], Any] | None = None) -> tuple[Any, ...]:
        # The run's source goes with its result, so only the run that is applied, not one it superseded, sets it.
        found: dict[str, Source] = {}
        result, error = super()._resolve_result(resolve or (lambda: self._resolve(found)))
        return result, error, found.get("source")

    def _apply(self, obj: Any, error: str | None, source: Source | None = None) -> None:
        self._source = source
        super()._apply(obj, error)

    def _resolve(self, found: dict[str, Source] | None = None) -> Pipeline | None:
        """The metric's pipeline; puts the source it reads in ``found``, even if the pipeline then fails."""
        if not self.metric:
            return None
        metrics = host_metrics(self._context)
        metric = metrics.get(self.metric)
        # A metric the session may not use is reported like one that does not exist
        if metric is not None and not can_access_metric(metric, self._context):
            raise ValueError(missing_metric(self.metric, authorized_metrics(self._context)))
        if metric is None:
            failure = getattr(metrics, "failures", {}).get(self.metric)
            if failure is not None:
                raise ValueError(failure.message)
            raise ValueError(missing_metric(self.metric, authorized_metrics(self._context)))
        source = lookup_source(metric.source, self._context)
        if source is None:
            raise ValueError(missing_source(metric.source, host_sources(self._context)))
        if found is not None:
            found["source"] = source
        query = metric_query(self._config(), self.parameters)
        return metric_pipeline(metric, source, query, row_ceiling(self.editor), table=self._result_name(),
                               context=self._context)

    def _result_name(self) -> str | None:
        """
        The node's name on its dashboard, which names its result table, so
        that two nodes of one metric a SQL node joins hold different tables,
        the way SQL nodes the assistant places are named; None off a dashboard.
        """
        editor, node_id = self.editor, self.node_id()
        if editor is None or node_id is None:
            return None
        try:
            return editor.node_name(node_id)
        except Exception:
            return None

    @param.output(param.Parameter)
    @param.depends("_object", "_error")
    def result(self):
        return self._value()

    def __flowdash_provenance__(self, via: Sequence[Mapping[str, Any]] = ()) -> dict[str, str] | None:
        """
        The "Metric: <name>" label of the views reading the node, with the
        metric's description. A view reading it through an edge that
        aggregates its rows into another number, e.g. the mean of per-state
        sums or the last of several groups, is labelled "Derived" with the
        aggregation instead, and a metric the project no longer defines
        says so.
        """
        if not self.metric or not reads_as_data(self.editor, via):
            return None
        metrics = host_metrics(self._context)
        metric = metrics.get(self.metric)
        if metric is None and (failure := getattr(metrics, "failures", {}).get(self.metric)) is not None:
            # The project defines it, but it does not run: say why, as the Metrics page does.
            return {"label": f"Metric: {self.metric}", "kind": "missing", "icon": "error_outline",
                    "detail": f"{failure.message} An admin can fix its definition in {metrics_page()}."}
        if metric is None:
            return {"label": f"Missing metric: {self.metric}", "kind": "missing", "icon": "error_outline",
                    "detail": f"The project no longer defines the {self.metric} metric, so this number cannot "
                              f"be computed. Pick another metric or define it again in {metrics_page()}."}
        if not can_access_metric(metric, self._context):
            return None
        from .save_metric import (
            aggregating_step, derived_label, describe_reading,
        )

        rows = self._rows(metric)
        step = aggregating_step(via, rows)
        if step is not None:
            how, column = step
            label, kind, detail = derived_label(how, self.metric), "derived", describe_reading(how, column, self.metric)
        else:
            label, kind = f"Metric: {self.metric}", "metric"
            detail = metric.description or f"The {self.metric} metric the project defines."
        if (cut := self._cut(metric, rows)) is None:
            return {"label": label, "detail": detail, "kind": kind}
        limit, why = cut
        return {"label": f"{label}, first {limit:,} rows", "kind": kind, "icon": "warning", "level": "warning",
                "detail": f"{detail.rstrip()} Its results stop at {why} of {limit:,} rows, so any rows "
                          "past those are left out."}

    def _cut(self, metric: Metric, rows: int | None) -> tuple[int, str] | None:
        """
        The row count the node's results stopped at, and why, when nobody
        asked for it: the metric's own limit (``default_limit``) or the
        host's row ceiling. None when they did not stop there, or stopped at
        a limit the node's config or parameters gave.
        """
        if rows is None:
            return None
        ceiling = row_ceiling(self.editor)
        own = default_limit(metric, metric_query(self._config(), self.parameters), getattr(self._source, "dialect", None))
        if own is not None and own[0] < ceiling and rows >= own[0]:
            return own[0], "the metric's limit"
        if rows >= ceiling:
            return ceiling, "the app's row ceiling"
        return None

    def _rows(self, metric: Metric) -> int | None:
        """How many rows the node gives: as fetched, else one for a structured metric without dimensions."""
        if isinstance(self._object, Pipeline) and (rows := fetched_rows(self._object)) is not None:
            return rows
        if metric.form == "structured" and not self.dimensions:
            return 1
        return None


def check_parameter_config(config: dict[str, Any], inputs: dict[str, Any]) -> Any:
    """Check a ``Lumen/parameter`` config: the name must be one some metric the host defines takes."""
    name = config.get("parameter")
    names = metric_parameter_names(host_metrics())
    if not name or not names or name in names:
        return None
    return CheckDiagnostic(
        f"No metric takes a parameter {name!r}; the metrics take: {', '.join(names)}.", field="parameter",
    )


def metric_parameter_names(metrics: Mapping[str, Metric]) -> list[str]:
    """What the metrics' ``parameters`` inputs take, by name: parameters, column dimensions, ``limit`` and ``order_by``."""
    return list(dict.fromkeys(
        name for metric in metrics.values() for name in [*metric.parameters, *metric._filterable(), *metric.knobs()]
    ))


@register(
    component=True, page=False, title="Lumen Parameter", icon="tune", tags=["transform"],
    description=(
        "Names a value as a metric parameter, e.g. a slider's as n, for Lumen Metric parameters inputs; "
        "empty takes the default."
    ),
    config=["parameter"],
    check_config=check_parameter_config,
    config_choices=parameter_choices,
    requires=[{"key": "value", "required": False, "blocking": False}],
    provides=[{"key": "parameters"}],
)
class ParameterNode(LumenNode):

    parameter = param.String(default="", doc="The name of the metric parameter or dimension the value is for.")

    value = param.Parameter(default=None, doc="The value, e.g. a widget's.")

    @param.depends("parameter", "value", watch=True, on_init=True)
    def _refresh(self, *events):
        super()._refresh()

    def _resolve(self) -> dict[str, Any] | None:
        if not self.parameter:
            return None
        value = self.value
        if is_failure(value):
            raise ValueError(f"The input failed: {failure_text(value)}")
        return {self.parameter: python_value(value)}

    @param.output(param.Parameter)
    @param.depends("_object", "_error")
    def parameters(self):
        return self._value()

    def _body(self):
        if self._object is None:
            return pn.ui.Markdown("Pick a parameter")
        return markdown_pane(", ".join(f"{code_span(k)} = {escape_markdown(repr(v))}" for k, v in self._object.items()))


@register(
    component=True, page=False, title="Lumen Data", icon="table_rows",
    description=(
        "A pipeline's rows as a DataFrame, up to the host's row ceiling."
    ),
    requires=[{"key": "pipeline", "type": PIPELINE_TYPE, "required": True}],
    provides=[{"key": "data", "type": "DataFrame"}],
)
class DataNode(GlobalFilterTarget, LumenNode):

    pipeline = param.Parameter(doc="The upstream pipeline.")

    _filter_inputs = ("pipeline",)

    def _filter_pipeline(self) -> Any:
        return self.pipeline

    @param.depends("pipeline", watch=True, on_init=True)
    def _refresh(self, *events):
        super()._refresh()

    def _resolve(self):
        if self.pipeline is None:
            return None
        if is_failure(self.pipeline):
            raise ValueError(f"The input failed: {failure_text(self.pipeline)}")
        return fetch(self.pipeline, row_ceiling(self.editor))

    @param.output(param.DataFrame)
    @param.depends("_object", "_error")
    def data(self):
        return self._value()

    def _body(self):
        if self._object is None:
            return pn.ui.Markdown("Waiting for a pipeline")
        data = fetch(self._shown(self.pipeline), row_ceiling(self.editor)) if self._global_filters else self._object
        return data_table(data)


# Use lumen.flowdash.COMPONENTS for the full library, including transforms and analyses.
COMPONENTS = {
    SOURCE_ID: SourceNode, TABLE_ID: TableNode, FILTER_ID: FilterNode, SQL_ID: SQLNode,
    DATA_ID: DataNode, METRIC_ID: MetricNode, PARAMETER_ID: ParameterNode,
}
