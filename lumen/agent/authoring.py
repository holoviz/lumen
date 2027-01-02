"""Tools that validate a query, chart, table or map before placing it on the dashboard as a node."""
from __future__ import annotations

import asyncio
import dataclasses
import functools
import json
import math
import re

from collections.abc import Mapping
from typing import Any, Literal

import pandas as pd
import sqlglot

from panel_flowdash.agent import ExplorationOps, FlowDashDeps, OperationError
from panel_flowdash.views.chart_design import derived_title, has_title
from panel_flowdash.views.deckgl import (
    fit_view_state, layer_type, map_summary, position_columns,
)
from pydantic_ai import (
    FunctionToolset, ModelRetry, RunContext, Tool,
)
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ToolReturn

from ..data.sql import Disclosure
from ..data.utils import clean_sql, format_error, model_error
from ..flowdash import (
    ANALYSIS_ID, DECKGL_ID, GRID_ID, METRIC_ID, QUERY_TIMEOUT, SQL_ID,
    TABLE_ID, TABLE_VIEW_ID, VIEW_ID, CheckDiagnostic, check_query,
    check_sql_config, effective_limit, fetch, pipeline_columns, primed_result,
    row_ceiling, selection_warnings,
)
from ..flowdash.access import access_denied_source, can_access_source
from ..flowdash.analysis import (
    _bounded_pipeline, build_analysis, missing_columns,
)
from ..flowdash.chart_design import chart_notes
from ..flowdash.home import Scope, scope_of
from ..flowdash.metrics import MetricError, default_limit, prepare
from ..flowdash.nodes import (
    default_table, metric_query, result_table, sql_node_statement,
)
from ..flowdash.results import expand, merge, root_of
from ..pipeline import Pipeline
from ..sources.base import Source
from ..transforms.sql import SQLLimit
from ..util import as_pandas
from . import _graph
from ._graph import (
    DIVIDER_ID, EMBED_ID, HEADING_ID, MARKDOWN_ID, TEXT_FIELDS, _Placed,
)
from ._tools import clone_tools
from .data import (
    _sources_by_name, lineage_refusal, looked_at, metric_shown, name_problems,
    node_disclosure, node_shown, prepare_metric, prepare_node, prepare_shown,
    preview, read_refusal, resolve_source, result_notes, review_once, shown_of,
    source_output, table_node_source, table_refusal,
)
from .edits import (
    PATCH_DEPTH, changed_layers, depth, kind, merge_chart_layers, merge_patch,
    name_notes, patch_problem, unrelated, view_summary,
)
from .facts import answer_notes
from .notices import refused


def _place(ops, component: str, name: str, config: dict[str, Any], source: str, target: str) -> None:
    try:
        ops.add_node(component, config, name=name)
    except OperationError as exc:
        raise ModelRetry(str(exc)) from exc
    try:
        ops.connect(source, target)
    except OperationError as exc:
        ops.remove_node(name)
        raise ModelRetry(str(exc)) from exc


def _taken(ops, name: str, component: str) -> bool:
    """
    Whether a node of ``component`` is already called ``name``, which an
    add tool then changes; ``ModelRetry`` when a node of another kind is.
    """
    if name not in _graph.nodes(ops):
        return False
    if (other := _graph.component_of(ops, name)) != component:
        raise ModelRetry(
            f"{name!r} is already a {kind(other)} node, so no {kind(component)} can take its name; "
            f"pick another name, or change {name!r} with the tool that placed it."
        )
    return True


def _rewire(ops, ports: list[str], target: str) -> None:
    """Connect the input ``target`` to the outputs ``ports`` instead of what feeds it now."""
    current = _graph.feeding_all(ops, target)
    if current == ports:
        return
    for port in current:
        ops.disconnect(port, target)
    for port in ports:
        ops.connect(port, target)


def _notes(notes: list[str]) -> str:
    return "".join(f"\nNote: {note}" for note in notes)


def _marks(spec: dict[str, Any]) -> list[str]:
    marks = []
    for layer in spec.get("layer", [spec]):
        mark = layer.get("mark") if isinstance(layer, dict) else None
        mark = mark.get("type") if isinstance(mark, dict) else mark
        if isinstance(mark, str):
            marks.append(mark)
    return marks


async def _test_run(
    src, sql: str, limit: int, context: Mapping[str, Any] | None = None, seen: set[str] | None = None,
    scope: Scope | None = None, ops: Any = None,
) -> tuple[str, str, Any]:
    """
    Clean, check and run ``sql`` as a SQL node with ``limit`` rows would,
    returning the cleaned query, the statement run (on a result source, the
    expanded statement, run on the root) and its result; any problem is
    raised as ``ModelRetry`` with the engine's error as ``model_error``
    renders it. Every caller is an agent tool, so names the assistant can't
    read stay out of the check's hints. With ``context``, the editor's, a
    query reading a table the user can't access or the catalog turns off is
    refused; with ``seen``, one reading a table outside it, see ``looked_at``; with
    ``scope``, the chat's, one reading a table outside the chat's data;
    with ``ops``, the SQL review's findings are raised once per query, see
    ``review_once``.
    """
    try:
        sql = clean_sql(str(sql).strip(), src.dialect, prettify=True)
        check_query(sql, src, context, assistant=True)
        if context is not None and not can_access_source(src, context):
            raise ModelRetry(refused(access_denied_source(src.name), "access", src.name, source=src, context=context))
        if refusal := read_refusal(src, sql, src.name, context, scope):
            raise ModelRetry(refusal)
        if problems := name_problems(sql, src, seen):
            raise ModelRetry(problems)
        root, statement = expand(sql, src)
    except (ValueError, sqlglot.errors.SqlglotError) as exc:
        raise ModelRetry(format_error(exc)) from exc
    if ops is not None and (review := await review_once(ops, root, statement)):
        raise ModelRetry(review)
    try:
        statement = sql_node_statement(root, statement, limit)
    except (ValueError, sqlglot.errors.SqlglotError) as exc:
        raise ModelRetry(format_error(exc)) from exc
    try:
        frame = await root.execute_with_timeout(statement, QUERY_TIMEOUT)
    except Exception as exc:
        raise ModelRetry(model_error(exc)) from exc
    return sql, statement, frame


def _result_input(ops, source: str | list[str]) -> tuple[list[str], Any] | None:
    """
    The upstream SQL nodes and their results merged into one source when
    ``source`` names an earlier SQL node, or a list of them to join. Some
    models write the list as a JSON string, which counts as the list.
    """
    if isinstance(source, str) and source.strip().startswith("["):
        try:
            source = [str(name) for name in json.loads(source)]
        except (ValueError, TypeError):
            pass
    names = list(dict.fromkeys(source)) if isinstance(source, list) else [source]
    if not names:
        raise ModelRetry("Pass a source, an earlier SQL node, or a list of earlier SQL nodes to join.")
    try:
        ports = [_graph.input_port(ops, name) for name in names]
        if not isinstance(source, list) and ports[0] is None:
            return None
        if missing := [name for name, port in zip(names, ports, strict=True) if port is None]:
            raise ModelRetry(f"To join, pass earlier SQL nodes; {', '.join(map(repr, missing))} is not one.")
        return names, merge([_graph.source_of(ops, port) for port in ports])
    except (OperationError, ValueError) as exc:
        raise ModelRetry(str(exc)) from exc


def _merged_input(ops, name: str) -> Any:
    """The source the SQL node ``name`` queries: its inputs merged; ``OperationError`` if one has no value."""
    return merge([_graph.source_of(ops, port) for port in _graph.feeding_all(ops, f"{name}.source")])


async def _count(src: Any, table: str) -> int | None:
    """The rows of result table ``table`` of the result source ``src``, or None if counting fails."""
    count = sqlglot.select("COUNT(*)").from_(sqlglot.exp.Table(this=sqlglot.exp.to_identifier(table)))
    try:
        root, statement = expand(count.sql(dialect=src.dialect), src)
        frame = await root.execute_with_timeout(statement, QUERY_TIMEOUT)
        return int(as_pandas(frame).iloc[0, 0])
    except Exception:
        return None


async def _capped_note(ops, src: Any, upstream: str) -> str:
    """What a query reading ``upstream``'s result should know when its tile shows fewer rows than the result has."""
    shown = _graph.output(ops, upstream, "data")
    rows = _graph.config_of(ops, upstream).get("limit")
    if shown is None or len(shown) < effective_limit(ops.editor, rows if isinstance(rows, int) else None):
        return ""
    total = await _count(src, _graph.output(ops, upstream, "pipeline").table)
    if total is None or total <= len(shown):
        return ""
    return f" It reads all {total} rows of {upstream!r}; its tile shows the first {len(shown)}."


async def _add_follower(ops, upstreams: list[str], src: Any, name: str, sql: str) -> str:
    """Place a SQL node reading the results of ``upstreams``, joined if several, as ``add_sql`` places one on a source."""
    limit = effective_limit(ops.editor, None)
    sql, statement, frame = await _test_run(src, sql, limit, ops.editor.context, scope=scope_of(ops), ops=ops)
    with primed_result(src, statement, frame):
        _place(ops, SQL_ID, name, {"sql": sql, "table": name}, f"{upstreams[0]}.result", f"{name}.source")
        try:
            for upstream in upstreams[1:]:
                ops.connect(f"{upstream}.result", f"{name}.source")
        except OperationError as exc:
            ops.remove_node(name)
            raise ModelRetry(str(exc)) from exc
    try:
        await _graph.settled(ops, name)
        frame = _graph.output(ops, name, "data")
        pipeline = _graph.output(ops, name, "pipeline")
        notes = "".join([await _capped_note(ops, src, upstream) for upstream in upstreams])
    except OperationError as exc:
        ops.remove_node(name)
        raise ModelRetry(str(exc)) from exc
    capped = f" (capped at {limit} rows)" if len(frame) >= limit else ""
    read = " and ".join(repr(upstream) for upstream in upstreams)
    samples = await prepare_shown(ops, src, sql)
    shown = shown_of(src, sql, frame, samples, pipeline=pipeline)
    return (
        f"Placed SQL node {name!r} on the result{'s' * (len(upstreams) > 1)} of {read}{capped}.{notes} "
        f"{preview(frame, shown)}"
    ) + _notes(await result_notes(src, sql, frame, shown, context=ops.editor.context)) + _sql_notes(ops, name, shown)


def _view_columns(ops, data: str | None, pipeline) -> list[str] | None:
    if isinstance(pipeline, Pipeline):
        return pipeline_columns(pipeline)
    if data and _graph.component_of(ops, data) == EMBED_ID:
        return _projected_columns(ops, data)
    return None


def _checked_spec(ops, data: str | None, view, spec: dict[str, Any], columns: list[str] | None) -> dict[str, Any]:
    """
    ``view.check_spec`` of ``spec`` against node ``data``'s ``columns``.
    When data sharing withholds those columns, a refusal names only the
    fields of the spec that ``data`` lacks, never the columns it has.
    """
    if view.view_type == "table" and isinstance(spec, dict):
        frozen = spec.get("frozen_columns")
        if type(frozen) is int and frozen >= 0:
            # The stored spec and update_chart's reply would name the columns.
            if frozen and (columns is None or not data or not node_disclosure(ops, data).labels):
                raise ValueError("Cannot expand frozen_columns without visible column names.")
            spec = {**spec, "frozen_columns": columns[:frozen] if columns is not None else []}
    if columns is None:
        # Spec fields suffice for structural checks, but cannot tell us the order of the data's columns.
        columns = sorted(view.spec_fields(spec))
    try:
        return view.check_spec(spec, columns)
    except ValueError:
        if data is None or node_disclosure(ops, data).labels:
            raise
        unknown = sorted(field for field in view.spec_fields(spec) if field not in columns)
        lacks = f" It has no field {', '.join(map(repr, unknown))}." if unknown else ""
        raise ValueError(
            f"The spec does not fit {data!r}, whose columns data sharing withholds, so they cannot be listed.{lacks}"
        ) from None


def _view_problems(ops, name: str, shown: Disclosure | None = None) -> list[str]:
    """
    What the charts, tables and maps reading node ``name``'s rows now
    refuse, checked against its new columns; only which ones when
    ``shown`` withholds the columns.
    """
    try:
        columns = pipeline_columns(_graph.output(ops, name, "pipeline"))
    except (OperationError, AttributeError):
        return []
    readers = list(dict.fromkeys(
        reader for port in ("pipeline", "data") for reader in _graph.reading(ops, f"{name}.{port}")
    ))
    problems = []
    for reader in readers:
        if (view := _graph.view_kind(_graph.component_of(ops, reader))) is None:
            continue
        try:
            view.check_spec(_graph.config_of(ops, reader).get("spec") or {}, columns)
        except ValueError as exc:
            why = f" {exc}" if shown is None or shown.labels else ""
            problems.append(f"View {reader!r} now fails:{why} Change it with update_chart, or the query back.")
    return problems


async def _follower_problems(ops, name: str, shown: Disclosure | None = None) -> list[str]:
    """
    What the SQL nodes reading ``name``'s result directly and the views
    showing its rows now refuse, checked against its new result. A node
    reading one of those in turn is not checked: it fails, and reports it,
    once that one does. A follower's error goes as ``model_error`` renders
    it, and only which views fail when ``shown`` withholds the columns.
    """
    followers = [f for f in _graph.reading(ops, f"{name}.result") if _graph.component_of(ops, f) == SQL_ID]
    problems = _view_problems(ops, name, shown)
    for follower in followers:
        try:
            result = _merged_input(ops, follower)
        except (OperationError, ValueError):
            continue
        problem = await check_sql_config({"sql": _graph.config_of(ops, follower).get("sql") or ""}, {"source": result})
        if isinstance(problem, CheckDiagnostic):
            problems.append(f"Follower {follower!r} now fails: {model_error(str(problem))}")
    return problems


async def add_sql(ctx: RunContext[FlowDashDeps], source: str | list[str], name: str, sql: str) -> str:
    """Place a SQL node with a read-only query and return a preview of its result; errors come back to fix.

    To build on an earlier answer, pass its SQL node as source: the query then reads that
    result by its table name, as list_tables shows it, and runs again when that node changes.
    To join earlier answers, pass their SQL nodes as a list.

    Args:
        source: Source name from list_tables.
        name: snake_case name saying what the node holds; a SQL node of this name is changed instead.
        sql: One SELECT or WITH query.
    """
    ops = ctx.deps.ops
    if _taken(ops, name, SQL_ID):
        return await _change_sql(ctx, source, name, sql)
    if (upstream := _result_input(ctx.deps.ops, source)) is not None:
        return await _add_follower(ctx.deps.ops, *upstream, name, sql)
    _, src = resolve_source(ctx.deps, source)
    limit = effective_limit(ops.editor, None)
    sql, statement, frame = await _test_run(src, sql, limit, ops.editor.context, looked_at(ctx, src), scope_of(ops), ops)
    port, src, placed = source_output(ctx.deps, source)
    try:
        with primed_result(src, statement, frame):
            _place(ops, SQL_ID, name, {"sql": sql, "table": name}, port, f"{name}.source")
        try:
            await _graph.settled(ops, name)
            frame = _graph.output(ops, name, "data")
            pipeline = _graph.output(ops, name, "pipeline")
        except OperationError as exc:
            ops.remove_node(name)
            raise ModelRetry(str(exc)) from exc
    except ModelRetry:
        if placed is not None:
            ops.remove_node(placed)
        raise
    capped = f" (capped at {limit} rows)" if len(frame) >= limit else ""
    samples = await prepare_shown(ops, src, sql)
    shown = shown_of(src, sql, frame, samples, pipeline=pipeline)
    return (f"Placed SQL node {name!r}{capped}: {preview(frame, shown)}"
            + _notes(await result_notes(src, sql, frame, shown, context=ops.editor.context)) + _sql_notes(ops, name, shown))


def _sql_notes(ops, name: str, shown: Disclosure) -> str:
    """Notes on the names of SQL node ``name`` and of the columns its query computes, unless ``shown`` withholds them."""
    if not shown.labels:
        return ""
    try:
        frame = _graph.output(ops, name, "data")
        dialect = getattr(_graph.output(ops, name, "pipeline").source, "dialect", None)
    except (OperationError, AttributeError):
        return ""
    columns = [str(column) for column in getattr(frame, "columns", [])]
    return _notes(name_notes(name, columns, _graph.config_of(ops, name).get("sql") or "", dialect))


def _copy_note(ops, name: str, target: str) -> str:
    """
    Where a change of ``name`` that went to its copy ``target`` leaves the
    copy's result: a copy keeps the table name of its original, so the
    queries it and its followers run read the same tables as before.
    """
    if target == name:
        return ""
    if _graph.shadowed(ops, target):
        return f"\n\n{target!r} is a copy of {name!r}. {_graph.shadow_refusal(ops, target)}"
    try:
        table = result_table(_graph.output(ops, target, "pipeline"))
    except OperationError:
        return ""
    if not table or table == target:
        return ""
    return (
        f"\n\n{target!r} is a copy of {name!r} and keeps its result table: a query passing "
        f"{target!r} as source reads it as table {table!r}, not {target!r}."
    )


async def _change_sql(ctx: RunContext[FlowDashDeps], source: str | list[str], name: str, sql: str) -> str:
    """
    Change the query of SQL node ``name``, and what it reads when
    ``source`` names other inputs, as ``add_sql`` would place it; its
    tile, followers and table name stay.
    """
    ops = ctx.deps.ops
    upstream = _result_input(ops, source)
    placed_source = None
    if upstream is not None:
        names, src = upstream
        if name in names:
            raise ModelRetry(f"{name!r} cannot read its own result; pass the source or SQL nodes it reads.")
        ports = [f"{n}.result" for n in names]
    else:
        _, src = resolve_source(ctx.deps, source)
    before, wired = _graph.config_of(ops, name), _graph.feeding_all(ops, f"{name}.source")
    rows = before.get("limit")
    limit = effective_limit(ops.editor, rows if isinstance(rows, int) else None)
    sql, statement, frame = await _test_run(src, sql, limit, ops.editor.context, looked_at(ctx, src), scope_of(ops), ops)
    if upstream is None:
        port, src, placed_source = source_output(ctx.deps, source)
        ports = [port]
    existing = set(_graph.nodes(ops))
    target = name
    try:
        with primed_result(src, statement, frame):
            # Rewired first, since the new query is checked against what the node reads.
            _rewire(ops, ports, f"{name}.source")
            ops.set_config(name, {"sql": sql})
            target = _graph.edited(ops, name, existing)
        await _graph.settled(ops, target)
        frame = _graph.output(ops, target, "data")
        pipeline = _graph.output(ops, target, "pipeline")
    except (OperationError, ValueError) as exc:
        if target in _graph.nodes(ops):
            ops.set_config(target, {"sql": before.get("sql", "")})
            _rewire(ops, wired, f"{target}.source")
        if placed_source is not None:
            ops.remove_node(placed_source)
        raise ModelRetry(str(exc)) from exc
    capped = f" (capped at {limit} rows)" if len(frame) >= limit else ""
    samples = await prepare_shown(ops, src, sql)
    shown = shown_of(src, sql, frame, samples, pipeline=pipeline)
    problems = "".join(f"\n\n{problem}" for problem in await _follower_problems(ops, target, shown))
    return (f"Changed SQL node {target!r}{capped}: {preview(frame, shown)}"
            f"{problems}{_copy_note(ops, name, target)}"
            + _notes(await result_notes(src, sql, frame, shown, context=ops.editor.context))
            + _sql_notes(ops, target, shown))


def place_view(ctx: RunContext[FlowDashDeps], component: str, data: str, name: str,
               config: dict[str, Any], change: bool = False) -> tuple[str, dict[str, Any]]:
    """
    Place the view ``component`` on the pipeline of node ``data``
    with ``config``, its spec checked by the view's ``check_spec`` against
    the pipeline's columns first, and return its name and the config placed.
    With ``change``, the view node ``name`` gets ``config`` and shows
    ``data`` instead, keeping its tile; in Explore, an earlier answer's
    view is changed in a copy, whose name is returned. A problem comes
    back as ``ModelRetry`` for the model to fix.
    """
    ops = ctx.deps.ops
    port = _upstream_port(ctx.deps, data)
    if refusal := lineage_refusal(ops, data):
        raise ModelRetry(refusal)
    try:
        pipeline = _graph.output(ops, data, port)
    except OperationError as exc:
        raise ModelRetry(str(exc)) from exc
    if not isinstance(pipeline, Pipeline):
        raise ModelRetry(f"{data!r} has no Lumen pipeline output to show; pass the name of a SQL, metric, table or filter node.")
    view = _graph.view_kind(component)
    try:
        config = {**config, "spec": _checked_spec(ops, data, view, config.get("spec") or {}, pipeline_columns(pipeline))}
    except ValueError as exc:
        raise ModelRetry(str(exc)) from exc
    if not change:
        _place(ops, component, name, config, f"{data}.{port}", f"{name}.data")
        return name, config
    before, wired, existing = _graph.config_of(ops, name), _graph.feeding_all(ops, f"{name}.data"), set(_graph.nodes(ops))
    target = name
    try:
        # Rewired first, since the new spec is checked against the data the view shows.
        _rewire(ops, [f"{data}.{port}"], f"{name}.data")
        ops.set_config(name, config)
        target = _graph.edited(ops, name, existing)
    except OperationError as exc:
        if target in _graph.nodes(ops):
            ops.set_config(target, {key: before.get(key) for key in config})
            _rewire(ops, wired, f"{target}.data")
        raise ModelRetry(str(exc)) from exc
    return target, config


async def add_metric(
    ctx: RunContext[FlowDashDeps], metric: str, name: str, measures: list[str] | None = None,
    dimensions: list[str] | None = None, grain: str | None = None, parameters: dict[str, Any] | None = None,
    order_by: list[str] | None = None, limit: int | None = None,
) -> str:
    """Place one of the app's metrics, as list_tables lists them, and return a preview of its result.

    It only places a metric the app defines and cannot create one: compute a new number with add_sql.

    Args:
        metric: Metric name from list_tables.
        name: Descriptive snake_case node name; a metric node of this name is changed instead.
        measures: Measures to compute; a SQL metric has none.
        dimensions: Dimensions to group by.
        grain: Time grain of the time dimensions picked, e.g. year; left out when none is picked.
        parameters: Parameter values, and column dimensions to filter by with a value or a list.
        order_by: Columns to sort by; a leading - sorts descending.
        limit: Rows at most, e.g. 10 for a top 10.
    """
    ops = ctx.deps.ops
    metrics = _graph.metrics(ops)
    if not metrics:
        return "Refused: this app defines no metrics, so there is none to place. Compute the number with add_sql."
    if metric not in metrics:
        raise ModelRetry(f"No metric {metric!r}. The metrics are: {', '.join(metrics)}; compute anything else with add_sql.")
    known = metrics[metric]
    if known.form != "sql":
        for key, value in (parameters or {}).items():
            dimension = known.dimensions.get(key) if key not in known.parameters else None
            if dimension is not None and dimension.time and isinstance(value, (list, tuple)):
                raise ModelRetry(
                    f"Filter {key!r} of metric {metric!r} is a time dimension: a list keeps only the rows at exactly "
                    "those times, not the period between them. For a period, e.g. June to August, compute the "
                    "number with add_sql."
                )
    ungrained = ""
    if known.form == "sql" and (picked := [key for key, value in
                                           (("measures", measures), ("dimensions", dimensions), ("grain", grain)) if value]):
        # Its query returns its own columns, e.g. one row per group already.
        ungrained = (f"\n\nLeft out {' and '.join(picked)}: metric {metric!r} is a SQL query, so it returns the "
                     "columns of its query and takes only parameters.")
        measures = dimensions = grain = None
    if grain and known.form != "sql" and dimensions and all(
            d in known.dimensions and not known.dimensions[d].time for d in dimensions):
        # E.g. a year dimension holding integers: it groups by year already, and the grain has nothing to apply to.
        ungrained = (f"\n\nLeft out grain {grain!r}: none of {', '.join(map(repr, dimensions))} is a time dimension, "
                     "so the rows are grouped by their values.")
        grain = None
    config = {"metric": metric, "measures": measures or [], "dimensions": dimensions or [], "grain": grain or "",
              "order_by": order_by or [], "limit": limit}
    try:
        query = metric_query(config, parameters)
        prepare(metrics[metric], query)
    except MetricError as exc:
        raise ModelRetry(str(exc)) from exc
    renamed = ""
    if name in _graph.nodes(ops) and _graph.component_of(ops, name) != METRIC_ID:
        # The name is another kind of node's, e.g. an earlier answer's query, which a metric can't replace.
        free = _graph.free_name(ops, name)
        renamed = (f"\n\n{name!r} is the {_graph.component_label(ops, name)} node of that name, so the metric "
                   f"went in as {free!r}; pass name={free!r} to change it.")
        name = free
    existing = name in _graph.nodes(ops)
    before = (_graph.config_of(ops, name), _graph.inputs_of(ops, name).get("parameters")) if existing else None
    placed = set(_graph.nodes(ops))
    target = name
    try:
        if existing:
            ops.set_config(name, config)
            # An edit of an earlier answer in Explore goes to a copy of it.
            target = _graph.edited(ops, name, placed)
        else:
            ops.add_node(METRIC_ID, config, name=name)
        ops.set_inputs(target, {"parameters": parameters or None})
        await _graph.settled(ops, target)
        frame = _graph.output(ops, target, "data")
    except PermissionError as exc:
        raise PermissionError(f"{exc} Place a metric node of your own under another name instead.") from exc
    except OperationError as exc:
        if before is None:
            if name in _graph.nodes(ops):
                ops.remove_node(name)
        else:
            ops.set_config(target, before[0])
            ops.set_inputs(target, {"parameters": before[1]})
        raise ModelRetry(str(exc)) from exc
    ceiling = effective_limit(ops.editor, None)
    own = default_limit(metrics[metric], query)
    cut = own is not None and own[0] < ceiling and len(frame) >= own[0]
    verb = "Changed" if existing else "Placed"
    pipeline = _graph.output(ops, target, "pipeline")
    samples = await prepare_metric(ops, pipeline)
    shown = metric_shown(metrics[metric], frame, pipeline, samples)
    if not shown.labels:
        # Only the row count, a lower bound when the rows were cut, and why the rest is withheld; the node is named, but without the rename advice
        return f"{verb} metric node {target!r}: {preview(frame, shown, capped=cut or len(frame) >= ceiling)}"
    if cut:
        more = ("; pass limit for more" if metrics[metric].form == "structured"
                else f"; set its parameter {own[1]} for more" if own[1] else "")
        capped = f" (cut at the metric's own limit of {own[0]} rows, there may be more{more})"
    else:
        capped = f" (capped at {ceiling} rows)" if len(frame) >= ceiling else ""
    return (f"{verb} metric node {target!r}{capped}: {preview(frame, shown)}"
            + _notes(answer_notes(frame, shown)) + ungrained + renamed)


def _check_analysis(ops, analysis: str, entry, params, data: str | None, columns: list | None) -> None:
    """
    Check that ``analysis`` with ``params`` fits the columns of node
    ``data``, refusing without naming a column or value when data sharing
    withholds the node's columns, e.g. the headings of a pivot.
    """
    listed = data is not None and node_disclosure(ops, data).labels
    if columns is not None and (missing := missing_columns(entry, columns)):
        have = f"'s columns ({', '.join(columns) or 'none'})" if listed else ", whose columns data sharing withholds"
        raise ModelRetry(f"Analysis {analysis!r} requires column(s) {', '.join(missing)}, not in {data!r}{have}.")
    try:
        build_analysis(entry, params, name=analysis, columns=columns)
    except ValueError as exc:
        if not listed:
            raise ModelRetry(
                f"Analysis {analysis!r} does not fit {data!r} with these params, whose columns data sharing withholds."
            ) from None
        raise ModelRetry(str(exc)) from exc


async def add_analysis(
    ctx: RunContext[FlowDashDeps],
    data: str,
    analysis: str,
    name: str,
    params: dict[str, Any] | None = None,
) -> str:
    """Run one of the app's custom analyses (from list_tables) on a data node's pipeline.

    Returns a preview of its result rows when the analysis outputs a pipeline or DataFrame,
    or confirms the rendered view when the analysis outputs a view.

    Args:
        data: Name of the SQL, metric, table, filter, transform or analysis node to feed in.
        analysis: Analysis name from list_tables.
        name: Descriptive snake_case node name; an analysis node of this name is changed instead.
        params: Optional parameter values for the analysis, matching the params shown in list_tables.
    """
    ops = ctx.deps.ops
    available = _graph.analyses(ops)
    if not available:
        return "Refused: this app defines no analyses, so there is none to place."
    if analysis not in available:
        raise ModelRetry(
            f"No analysis {analysis!r}. The analyses are: {', '.join(sorted(available))}."
        )
    entry = available[analysis]
    port = _upstream_port(ctx.deps, data)
    if refusal := lineage_refusal(ops, data):
        raise ModelRetry(refusal)
    try:
        pipeline = _graph.output(ops, data, port)
    except OperationError as exc:
        raise ModelRetry(str(exc)) from exc
    if not isinstance(pipeline, Pipeline):
        raise ModelRetry(
            f"{data!r} has no Lumen pipeline output to analyze; pass the name of a SQL, metric, table, "
            "filter or analysis node that outputs a pipeline."
        )
    _check_analysis(ops, analysis, entry, params, data, pipeline_columns(pipeline))
    # The node checks that the analysis applies when it runs, so only the input's size is read here.
    limit = row_ceiling(ops.editor)
    try:
        bounded = _bounded_pipeline(pipeline, limit, QUERY_TIMEOUT)
    except Exception as exc:
        raise ModelRetry(model_error(exc)) from exc
    on = f"the first {limit} rows of {data!r}" if len(bounded.data) >= limit else repr(data)

    change = _taken(ops, name, ANALYSIS_ID)
    config: dict[str, Any] = {"analysis": analysis, "params": dict(params or {})}
    before = _graph.config_of(ops, name) if change else None
    wired = _graph.feeding_all(ops, f"{name}.pipeline") if change else []
    existing = set(_graph.nodes(ops))
    target = name
    try:
        if change:
            _rewire(ops, [f"{data}.{port}"], f"{name}.pipeline")
            ops.set_config(name, config)
            target = _graph.edited(ops, name, existing)
        else:
            _place(ops, ANALYSIS_ID, name, config, f"{data}.{port}", f"{name}.pipeline")
        await _graph.settled(ops, target)
        view = _graph.output(ops, target, "view")
        frame = _graph.output(ops, target, "data")
    except PermissionError as exc:
        raise PermissionError(f"{exc} Place an analysis node of your own under another name instead.") from exc
    except (OperationError, ValueError) as exc:
        if not change:
            if name in _graph.nodes(ops):
                ops.remove_node(name)
        elif target in _graph.nodes(ops):
            ops.set_config(target, {key: before.get(key) for key in config})
            _rewire(ops, wired, f"{target}.pipeline")
        raise ModelRetry(str(exc)) from exc

    verb = "Changed" if change else "Placed"
    if view is not None:
        if not isinstance(ops, ExplorationOps):
            try:
                ops.place_tile(target, visible=True)
            except OperationError:
                pass
        return f"{verb} analysis node {target!r} ({analysis}) on {on}: view ({type(view).__name__})."
    if frame is not None:
        ceiling = effective_limit(ops.editor, None)
        capped = f" (capped at {ceiling} rows)" if len(frame) >= ceiling else ""
        samples = await prepare_node(ops, target)
        return (
            f"{verb} analysis node {target!r} ({analysis}) on {on}{capped}: "
            f"{preview(frame, node_shown(ops, target, frame, samples=samples))}"
        )
    return f"{verb} analysis node {target!r} ({analysis}) on {on}."


def add_chart(ctx: RunContext[FlowDashDeps], data: str, name: str, spec: dict[str, Any]) -> str:
    """Place a Vega-Lite chart of a SQL, metric, table or filter node's rows.

    Args:
        data: SQL, metric, table or filter node to chart.
        name: snake_case name saying what the chart shows; a chart of this name is replaced
            by this one in its tile.
        spec: Vega-Lite spec using the node's columns, without data or URLs. Leave out
            width and height so the chart fills its tile and follows resizes; set
            them only when the user asks for a fixed size.
    """
    change = _taken(ctx.deps.ops, name, VIEW_ID)
    title = None
    if isinstance(spec, dict) and not has_title(spec) and (title := derived_title(spec)):
        spec = {**spec, "title": title}
    target, config = place_view(ctx, VIEW_ID, data, name, {"spec": spec}, change=change)
    spec = config["spec"]
    verb = "Changed" if change else "Placed"
    placed = f"{verb} chart {target!r} ({', '.join(_marks(spec)) or 'composite'}) of {data!r}."
    notes = selection_warnings(spec) + chart_notes(spec, _chart_rows(ctx.deps.ops, data))
    if title:
        notes.append(f"The spec had no title, so the chart is titled {title!r} after its fields.")
    notes += _chart_name_notes(ctx.deps.ops, name, data, spec)
    return placed + _notes(notes)


def _chart_rows(ops, data: str | None) -> Any:
    """The rows a chart of node ``data`` is drawn from, as a DataFrame, or None where they cannot be read."""
    if not data:
        return None
    try:
        pipeline = _graph.output(ops, data, _graph.pipeline_port(ops, data))
        return as_pandas(fetch(pipeline, row_ceiling(ops.editor))) if isinstance(pipeline, Pipeline) else None
    except Exception:
        return None


def _chart_name_notes(ops, name: str, data: str, spec: dict[str, Any]) -> list[str]:
    """A note when a chart's name shares no word with its data node, fields or title."""
    fields = [value["field"] for layer in [spec, *(spec.get("layer") or [])] if isinstance(layer, dict)
              for value in (layer.get("encoding") or {}).values() if isinstance(value, dict) and isinstance(value.get("field"), str)]
    title = spec.get("title") if isinstance(spec.get("title"), str) else ""
    if not unrelated(name, data, title, *fields):
        return []
    return [f"the name {name!r} shares no word with its data {data!r} or fields ({', '.join(dict.fromkeys(fields))}); "
            "name a chart after what it shows."]


TableFormatter = Literal["number", "money", "plaintext", "textarea", "progress", "star", "tickCross", "traffic", "color"]


def add_table(ctx: RunContext[FlowDashDeps], data: str, name: str, spec: dict[str, Any] | None = None,
              formatters: dict[str, TableFormatter | dict[str, Any]] | None = None) -> str:
    """Place a table showing a SQL, table or filter node's rows, when the user asks to see rows rather than a chart.

    Args:
        data: Name of the SQL, table or filter node to show (a node name, not a source table).
        name: snake_case name saying what the table shows; a table of this name is replaced
            by this one in its tile.
        spec: Optional table options naming the node's columns: page_size, layout,
            show_index, header_filters, frozen_columns (column names or a count from the left),
            hidden_columns, sorters ([{"field": ..., "dir": "desc"}], dir defaults to "asc"), titles and widths.
        formatters: How to draw a column's cells, a name or {"type": name, ...params}:
            "number" with thousands separators and "decimals" (default 0 for whole numbers,
            else 2), "money" ("symbol", "decimals"), "progress" ("min", "max"), "star",
            "tickCross", "traffic", "color", "plaintext" or "textarea" (no params). Leave a year
            column unformatted. E.g. {"capacity_mw": {"type": "number", "decimals": 1}}.
    """
    if formatters:
        spec = {**(spec or {}), "formatters": {**((spec or {}).get("formatters") or {}), **formatters}}
    change = _taken(ctx.deps.ops, name, TABLE_VIEW_ID)
    target, config = place_view(ctx, TABLE_VIEW_ID, data, name, {"spec": spec or {}}, change=change)
    options = ", ".join(sorted(config["spec"])) or "default options"
    return f"{'Changed' if change else 'Placed'} table {target!r} of {data!r} ({options})."


def add_map(ctx: RunContext[FlowDashDeps], data: str, name: str, spec: dict[str, Any]) -> str:
    """Place a deck.gl map of a SQL, table or filter node's rows with longitude and latitude columns.

    Args:
        data: SQL, table or filter node to map, not a source table: place a SQL node first.
        name: snake_case name saying what the map shows; a map of this name is replaced by
            this one in its tile.
        spec: deck.gl JSON spec without data: each layer draws the node's rows, has an
            "@@type" and reads columns in "@@=" expressions with arithmetic, comparisons
            and ?: only, no function calls, URLs or "@@function". Pick ScatterplotLayer
            for points (sized or coloured by a value), HexagonLayer or GridLayer to bin
            many points ("extruded": true for 3D), ColumnLayer for 3D bars at points,
            HeatmapLayer for density, ArcLayer for origin-destination pairs. Radii are
            metres unless "radiusUnits": "pixels"; to size points by a value use pixels
            with getRadius scaled to about 2 to 20. Leave out mapStyle, initialViewState
            and colours to follow the page's theme, fit the rows and take the dashboard's
            colours. A fixed colour is an RGBA list. E.g. {"layers": [{"@@type":
            "ScatterplotLayer", "getPosition": "@@=[lon, lat]", "radiusUnits": "pixels",
            "getRadius": "@@=2 + capacity / 200", "pickable": true}], "tooltip": {"text":
            "{name}: {capacity}"}} or {"layers": [{"@@type": "HexagonLayer",
            "getPosition": "@@=[lon, lat]", "radius": 20000, "extruded": true,
            "elevationScale": 50, "pickable": true}]}.
    """
    ops = ctx.deps.ops
    change = _taken(ops, name, DECKGL_ID)
    before = _graph.config_of(ops, name) if change else None
    target, config = place_view(ctx, DECKGL_ID, data, name, {"spec": spec}, change=change)
    spec = config["spec"]
    try:
        # The map fetched the same rows to draw them, so this reads them without a query.
        rows = fetch(_graph.output(ops, data, _graph.pipeline_port(ops, data)), row_ceiling(ops.editor))
    except Exception as exc:
        if before is None:
            ops.remove_node(name)
        else:
            ops.set_config(target, {"spec": before.get("spec")})
        raise ModelRetry(model_error(exc)) from exc
    placed = f"{'Changed' if change else 'Placed'} map {target!r} of {data!r}: {map_summary(spec, rows)}."
    view = spec.get("initialViewState")
    notes = []
    if view is None:
        # Where the map fits its rows reads their positions, e.g. a single row's own coordinates
        shown = node_disclosure(ops, data)
        lon_lat = position_columns(spec)
        if not shown.values or (shown.masked and (lon_lat is None or set(lon_lat) & set(map(str, shown.masked)))):
            return placed
    if view is None and (view := fit_view_state(spec, rows)) is not None:
        placed += f" Fitted to the rows at longitude {view['longitude']}, latitude {view['latitude']}, zoom {view['zoom']}."
    elif view is None and len(rows) and (lon_lat := position_columns(spec)) is not None:
        notes.append(
            f"no row has a longitude in -180..180 and a latitude in -90..90 in [{', '.join(lon_lat)}], "
            "so the map shows the whole world; getPosition takes [longitude, latitude]."
        )
    if view is not None and (note := _radius_note(spec, view)):
        notes.append(note)
    return placed + "".join(f"\nNote: {note}" for note in notes)


GridKind = Literal["auto", "image", "quadmesh", "contourf", "line"]


def gridded(src: Any) -> bool:
    """Whether ``src`` is a gridded source, e.g. ``XArraySQLSource``, whose query results a grid view draws."""
    return callable(getattr(src, "to_dataset_sql", None)) and getattr(src, "dataset", None) is not None


def grid_sources(deps: FlowDashDeps) -> list[str]:
    """
    The names of the gridded sources the agent can read, as add_sql takes
    them; none where it cannot list the sources, e.g. for someone who may
    not read the dashboard's outputs.
    """
    try:
        found = _sources_by_name(deps)
    except Exception:
        return []
    return [name for name, (_, src) in found.items() if gridded(src)]


async def _grid_cells(pipeline: Pipeline, dims: list[str]) -> tuple[int, int] | None:
    """
    How many rows ``pipeline``'s unbounded query has and the most of them
    any one cell of ``dims`` has, or None if counting fails.
    """
    src = pipeline.source
    sql = pipeline.compiled_sql(include_limit=False)
    if sql is None:
        return None
    dialect = src.dialect
    by = ", ".join(sqlglot.exp.to_identifier(dim, quoted=True).sql(dialect=dialect) for dim in dims)
    query = (f'SELECT SUM(n) AS "rows", MAX(n) AS most FROM '
             f'(SELECT COUNT(*) AS n FROM ({sql}) AS r GROUP BY {by}) AS c')
    try:
        frame = as_pandas(await src.execute_with_timeout(query, QUERY_TIMEOUT))
        rows, most = frame.iloc[0, 0], frame.iloc[0, 1]
    except Exception:
        return None
    return (0, 0) if pd.isna(rows) else (int(rows), int(most))


async def _grid_shape(pipeline: Any, data: str, spec: dict[str, Any], labels: bool = True) -> list[str]:
    """
    Notes on what a grid of ``data``'s result misses; ``ModelRetry`` saying
    what to change when the result is no grid: not of a gridded source,
    without its dimension columns or with several rows in a cell. Without ``labels``, as when data sharing
    withholds ``data``'s columns, a message names no column.
    """
    if not isinstance(pipeline, Pipeline) or not gridded(pipeline.source):
        raise ModelRetry(
            f"{data!r} does not read a gridded source, so it has no grid to draw; show it with add_chart or "
            "add_table, or place a SQL node on a gridded source."
        )
    columns = pipeline_columns(pipeline)
    dims = [str(dim) for dim in pipeline.source.dataset.dims]
    kept = [dim for dim in dims if dim in columns]
    dropped = [dim for dim in dims if dim not in kept]

    def listed(names: list[str]) -> str:
        return ", ".join(names) if labels else "the dimension columns"

    if not kept:
        raise ModelRetry(
            f"The result of {data!r} keeps none of the grid's dimension columns"
            f"{f' ({listed(dims)})' if labels else ''}, so it is a table, not a grid. Select them in its SQL, "
            "and GROUP BY them where it aggregates."
        )
    if spec["variable"] in dims:
        raise ModelRetry(f"variable {spec['variable']!r} is a dimension; pick one of the other columns of {data!r}.")
    for axis in ("x", "y"):
        if (dim := spec.get(axis)) is not None and dim in dropped:
            raise ModelRetry(
                f"{axis} {dim!r} cannot be an axis of {data!r}: its SQL leaves the dimension out. Select it too"
                + (f"; the result keeps {listed(kept)}." if labels else ".")
            )
    notes = []
    counted = await _grid_cells(pipeline, kept)
    if counted is not None:
        rows, most = counted
        if most > 1:
            fix = (
                f" Its SQL leaves out {', '.join(dropped)}: select {'it' if len(dropped) == 1 else 'them'} too, or, "
                f"only if the user asked for it, aggregate over {'it' if len(dropped) == 1 else 'them'} "
                f"with GROUP BY {', '.join(kept)}."
                if dropped else f" Aggregate the rows of a cell with GROUP BY {', '.join(kept)}."
            )
            raise ModelRetry(
                f"{data!r} has up to {most} rows for one cell of ({listed(kept)}), and a grid holds one value "
                f"per cell.{fix if labels else ' Select every dimension column, or aggregate the rows of a cell.'}"
            )
        limit = next((t.limit for t in pipeline.sql_transforms if isinstance(t, SQLLimit)), None)
        if limit is not None and rows > limit:
            notes.append(
                f"{data!r} has {rows} cells, more than the {limit} rows it reads, so the grid misses some; "
                "select fewer in its SQL, e.g. a smaller area or period."
            )
    return notes


async def add_grid(
    ctx: RunContext[FlowDashDeps], data: str, name: str, variable: str, x: str | None = None,
    y: str | None = None, kind: GridKind = "auto", cmap: str | None = None,
    clim: tuple[float, float] | None = None, slices: dict[str, float | int | str] | None = None,
    title: str | None = None,
) -> str:
    """Place a grid view of a gridded source's variable: an image, mesh or filled contours over two dimensions, or a line over one.

    Args:
        data: SQL node on a gridded source whose result keeps the dimension columns, one row per cell.
        name: snake_case name saying what the grid shows; a grid of this name is replaced by this one
            in its tile.
        variable: The column the cells show, e.g. "t2m".
        x: The dimension on the x axis, e.g. "lon"; by default the last one of the result.
        y: The dimension on the y axis, e.g. "lat"; by default the one before x. Leave out for a line.
        kind: "auto" draws an image of a regular grid, else a quadmesh; "contourf" fills contours,
            "line" plots the variable along x.
        cmap: Colormap name, e.g. "viridis", "coolwarm", "RdBu_r" or "turbo".
        clim: The [low, high] range the colours span; by default the data's.
        slices: The value to show of each dimension that is on no axis, e.g. {"time": "2020-01-03"}.
        title: What the grid shows; by default the variable's long name.
    """
    ops = ctx.deps.ops
    change = _taken(ops, name, GRID_ID)
    spec = {
        key: value for key, value in {
            "variable": variable, "x": x, "y": y, "kind": kind, "cmap": cmap,
            "clim": list(clim) if clim is not None else None, "slices": slices or None, "title": title,
        }.items() if value is not None
    }
    port = _upstream_port(ctx.deps, data)
    if refusal := lineage_refusal(ops, data):
        raise ModelRetry(refusal)
    try:
        pipeline = _graph.output(ops, data, port)
    except OperationError as exc:
        raise ModelRetry(str(exc)) from exc
    labels = node_disclosure(ops, data).labels
    notes = await _grid_shape(pipeline, data, spec, labels)
    try:
        _checked_spec(ops, data, _graph.view_kind(GRID_ID), spec, _view_columns(ops, data, pipeline))
    except ValueError as exc:
        raise ModelRetry(str(exc)) from exc
    try:
        dataset = await asyncio.to_thread(pipeline.to_dataset)
    except Exception as exc:
        raise ModelRetry(model_error(exc)) from exc
    if dataset is None or variable not in dataset.data_vars:
        raise ModelRetry(f"{data!r} gives no grid of {variable!r}; keep it and the dimension columns in its SQL.")
    sizes = {str(dim): int(size) for dim, size in dataset[variable].sizes.items()}
    x = x or (list(sizes)[-1] if sizes else None)
    if kind == "line":
        y = None
    elif y is None:
        y = next((dim for dim in reversed(sizes) if dim != x), None)
    target, _ = place_view(ctx, GRID_ID, data, name, {"spec": spec}, change=change)
    verb = "Changed" if change else "Placed"
    if not labels:
        # The axes and dimensions it picked would name columns data sharing withholds.
        return f"{verb} grid {target!r} of {variable!r} from {data!r}." + _notes(notes)
    axes = " over " + (f"{x} and {y}" if y else f"{x}") if x else ""
    placed = f"{verb} grid {target!r} of {variable!r} from {data!r}{axes}"
    placed += f" ({' x '.join(f'{sizes[d]} {d}' for d in (x, y) if d in sizes)})." if x in sizes else "."
    if others := [dim for dim in sizes if dim not in (x, y)]:
        shown = ", ".join(
            f"{dim} ({sizes[dim]} values" + (f", showing {slices[dim]!r})" if slices and dim in slices else ")")
            for dim in others
        )
        placed += f" The grid shows one value at a time of the dimensions on no axis: {shown}."
    if kind != "line" and y is None:
        notes.append(f"{data!r} keeps only the dimension {x!r}, so the grid draws a line.")
    return placed + _notes(notes)


# Metres per pixel at the equator at zoom 0, where deck.gl draws the world 512 pixels wide.
_EQUATOR_METRES_PER_PIXEL = 40_075_016.686 / 512

_ROW_MAP_SAMPLE_BOUNDS = (1, 50_000)
_ROW_MAP_DEFAULT_SAMPLE_SIZE = 10_000
_ROW_MAP_METHODS = ("auto", "pca", "umap")
_ROW_MAP_CONFIG_DEFAULTS: dict[str, Any] = {
    "columns": [],
    "text_columns": [],
    "row_key": "",
    "method": "auto",
    "sample_size": _ROW_MAP_DEFAULT_SAMPLE_SIZE,
}
_ROW_MAP_MAX_CATEGORIES = 12
_ROW_MAP_MAX_ONE_HOT = 32
_ROW_MAP_MAX_AUTO_COLUMNS = 20
_ID_COLUMN = re.compile(r"(?:^|_)(?:id|uuid|guid|key|index|row_key)$", re.IGNORECASE)


def has_row_map(ops: Any = None) -> bool:
    """
    Whether the installed FlowDash (and, when given, ``ops``'s editor)
    offers ``Data/EmbedAndProject`` and ``Views/DeckGL`` for row maps.
    """
    if ops is None:
        try:
            from panel_flowdash.widgets import BUILTIN_COMPONENTS
        except ImportError:
            return False
        return EMBED_ID in BUILTIN_COMPONENTS and DECKGL_ID in BUILTIN_COMPONENTS
    if hasattr(ops, "_placeable_specs"):
        ids = {spec.component_id for spec in ops._placeable_specs(components=(EMBED_ID, DECKGL_ID))}
        return EMBED_ID in ids and DECKGL_ID in ids
    specs = getattr(getattr(ops, "editor", None), "component_specs", None) or {}
    return EMBED_ID in specs and DECKGL_ID in specs


def _check_sample_size(sample_size: Any) -> None:
    if (
        isinstance(sample_size, bool)
        or not isinstance(sample_size, int)
        or not (_ROW_MAP_SAMPLE_BOUNDS[0] <= sample_size <= _ROW_MAP_SAMPLE_BOUNDS[1])
    ):
        lo, hi = _ROW_MAP_SAMPLE_BOUNDS
        raise ModelRetry(f"sample_size must be an integer between {lo} and {hi:,}.")


def _is_datetime_series(series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series) or pd.api.types.is_timedelta64_dtype(series):
        return True
    if isinstance(series.dtype, pd.PeriodDtype):
        return True
    if series.dtype == object:
        sample = series.dropna().head(5)
        if len(sample) and all(hasattr(v, "year") and hasattr(v, "month") and hasattr(v, "day") for v in sample):
            return True
    return False


def _sensible_columns(
    frame: pd.DataFrame, *, row_key: str | None = None, category: str | None = None,
    masked: frozenset[str] = frozenset(),
) -> list[str]:
    """
    Pick informative feature columns for ``Data/EmbedAndProject`` when none
    were named: numeric and low-cardinality categorical columns, skipping
    masked PII columns, constant columns, datetimes, high-cardinality text,
    unhashable nested columns, obvious unique IDs and ``row_key`` (and
    ``category`` when other features exist, so clusters are not trivially
    separated by the colour label).
    """
    excluded = {c for c in (row_key,) if c} | set(masked)
    numeric: list[str] = []
    categorical: list[tuple[int, str]] = []
    fallback: list[str] = []
    hashable: list[str] = []
    for col in frame.columns:
        if col in excluded:
            continue
        series = frame[col]
        non_null = int(series.notna().sum())
        if non_null == 0:
            continue
        try:
            nunique = int(series.nunique(dropna=True))
        except TypeError:
            continue
        hashable.append(col)
        if nunique <= 1:
            continue
        if col != category:
            fallback.append(col)
        if _is_datetime_series(series):
            continue
        if _ID_COLUMN.search(str(col)) and nunique >= max(2, int(0.9 * non_null)):
            continue
        if col == category:
            continue
        if pd.api.types.is_numeric_dtype(series):
            numeric.append(col)
        elif nunique <= _ROW_MAP_MAX_ONE_HOT:
            categorical.append((nunique, col))
    if numeric or categorical:
        ordered = [*numeric, *(col for _, col in sorted(categorical))]
        chosen_set = set(ordered[:_ROW_MAP_MAX_AUTO_COLUMNS])
        return [c for c in frame.columns if c in chosen_set]
    return (fallback or hashable)[:_ROW_MAP_MAX_AUTO_COLUMNS]


def _projected_columns(ops, name: str) -> list[str] | None:
    """The column names of a ``Data/EmbedAndProject`` node's ``projected`` output, or None."""
    try:
        projected = _graph.output(ops, name, "projected")
    except OperationError:
        return None
    if projected is None or not hasattr(projected, "schema"):
        return None
    try:
        return [c for c in projected.schema() if c != "__len__"]
    except Exception:
        return None


async def add_row_map(
    ctx: RunContext[FlowDashDeps],
    data: str,
    name: str,
    columns: list[str] | None = None,
    text_columns: list[str] | None = None,
    category: str | None = None,
    row_key: str | None = None,
    method: Literal["auto", "pca", "umap"] = "auto",
    sample_size: int | None = None,
) -> str:
    """Place an Embed and project node and its datashaded row map to explore table structure, clusters or outliers.

    Standardizes numeric columns and encodes categorical columns (with optional local text
    embeddings via text_columns), projects rows into 2D (UMAP when installed, else PCA), and
    connects the projected output to a Cartesian DatashaderLayer DeckGL map that joins FlowDash's
    linked selections.

    Args:
        data: SQL, metric, table or filter node whose rows to project (not a source table).
        name: snake_case name for the row map view; a map of this name is updated in place.
        columns: Feature columns to project. Omit to automatically pick informative numeric and
            low-cardinality categorical columns, skipping IDs, constants and datetimes.
        text_columns: Optional free-text columns to embed with model2vec instead of one-hot
            encoding (requires panel-flowdash[embeddings]).
        category: Optional low-cardinality column (at most 12 distinct values) to colour points
            and show a clickable legend, e.g. species or region.
        row_key: Optional unique, non-null column identifying each row so brushes link to other
            views of the original data; leave empty to generate row numbers.
        method: Projection method: "auto" (UMAP when installed, else PCA), "pca" or "umap".
        sample_size: Maximum rows to project (1 to 50,000; default 10,000).
    """
    ops = ctx.deps.ops
    if not has_row_map(ops):
        return "Not available: this FlowDash does not offer Embed and project for a row map."
    category = category or None
    row_key = row_key or None
    if sample_size is not None:
        _check_sample_size(sample_size)
    port = _upstream_port(ctx.deps, data)
    if refusal := lineage_refusal(ops, data):
        raise ModelRetry(refusal)
    try:
        pipeline = _graph.output(ops, data, port)
    except OperationError as exc:
        raise ModelRetry(str(exc)) from exc
    if not isinstance(pipeline, Pipeline):
        raise ModelRetry(
            f"{data!r} has no Lumen pipeline output to project; pass the name of a SQL, metric, table or filter node."
        )
    available = pipeline_columns(pipeline)
    shown = node_disclosure(ops, data)
    requested_cols = list(dict.fromkeys(columns or []))
    requested_text = list(dict.fromkeys(text_columns or []))
    referenced = [*requested_cols, *requested_text, *([category] if category else []), *([row_key] if row_key else [])]
    if missing := sorted(set(referenced) - set(available)):
        have = f" Available columns: {', '.join(available)}." if shown.labels else ""
        raise ModelRetry(f"Unknown column(s) {', '.join(map(repr, missing))} on {data!r}.{have}")

    frame: pd.DataFrame | None = None
    if category is not None or not (requested_cols or requested_text):
        limit = row_ceiling(ops.editor)
        source = getattr(pipeline, "source", None)
        root = root_of(source) if source is not None else None
        try:
            if getattr(source, "_thread_bound", False) or getattr(root, "_thread_bound", False):
                raw = fetch(pipeline, limit)
            else:
                raw = await asyncio.to_thread(fetch, pipeline, limit)
            frame = as_pandas(raw)
        except Exception as exc:
            raise ModelRetry(model_error(exc)) from exc

    if category is not None and frame is not None and len(frame):
        try:
            n_cats = int(frame[category].dropna().nunique())
        except TypeError as exc:
            raise ModelRetry(
                f"category {category!r} holds unhashable values (such as lists or structs); "
                "pick a scalar column or omit category."
            ) from exc
        if n_cats < 1 or n_cats > _ROW_MAP_MAX_CATEGORIES:
            detail = (
                f"has {n_cats} distinct values" if shown.values and category not in shown.masked
                else "has too many or no distinct values"
            )
            raise ModelRetry(
                f"category {category!r} {detail}; a datashaded row map supports 1 to {_ROW_MAP_MAX_CATEGORIES} "
                "distinct categories. Pick a lower-cardinality column or omit category."
            )

    if requested_cols or requested_text:
        chosen_cols = requested_cols or requested_text
    else:
        assert frame is not None
        chosen_cols = _sensible_columns(frame, row_key=row_key, category=category, masked=shown.masked)
        if not chosen_cols:
            raise ModelRetry(
                f"{data!r} has no suitable feature columns to project; select columns with add_sql or pass columns."
            )

    change = _taken(ops, name, DECKGL_ID)
    proj_config: dict[str, Any] = {
        "columns": chosen_cols,
        "text_columns": requested_text,
        "row_key": row_key or "",
        "method": method,
        "sample_size": _ROW_MAP_DEFAULT_SAMPLE_SIZE if sample_size is None else sample_size,
    }

    existing_proj = None
    if change:
        upstream = _graph.upstream(ops, name)
        if upstream is not None and _graph.component_of(ops, upstream) == EMBED_ID:
            readers = _graph.reading(ops, f"{upstream}.projected")
            if readers == [name] or isinstance(ops, ExplorationOps):
                existing_proj = upstream

    placed = _Placed(ops)
    proj_target = existing_proj or _graph.free_name(ops, f"{name}_projection")
    try:
        if existing_proj is not None:
            proj_before = _graph.config_of(ops, existing_proj)
            restore_proj = {k: proj_before.get(k, _ROW_MAP_CONFIG_DEFAULTS[k]) for k in proj_config}
            proj_target = placed.edit(existing_proj, "data", [f"{data}.{port}"], proj_config, restore_proj)
        else:
            placed.node(EMBED_ID, proj_config, proj_target)
            placed.connect(f"{data}.{port}", f"{proj_target}.data")

        await _graph.settled(ops, proj_target)
        projected = _graph.output(ops, proj_target, "projected")
        if projected is None:
            raise OperationError(f"{proj_target!r} produced no projection.")
        projection = getattr(projected, "projection", None)
        x_col, y_col = projection.position if projection is not None else ("x", "y")
        projected_cols = [c for c in projected.schema() if c != "__len__"]

        layer: dict[str, Any] = {
            "@@type": "DatashaderLayer",
            "coordinates": "cartesian",
            "getPosition": f"@@=[{x_col}, {y_col}]",
        }
        if category is not None:
            layer["category"] = category
        spec = _checked_spec(ops, data, _graph.view_kind(DECKGL_ID), {"layers": [layer]}, projected_cols)

        if change:
            map_before = _graph.config_of(ops, name)
            target = placed.edit(
                name, "data", [f"{proj_target}.projected"], {"spec": spec}, {"spec": map_before.get("spec", {})},
            )
        else:
            placed.node(DECKGL_ID, {"spec": spec}, name)
            placed.connect(f"{proj_target}.projected", f"{name}.data")
            target = name
    except PermissionError:
        placed.rollback()
        raise
    except (OperationError, ValueError, ImportError) as exc:
        placed.rollback()
        message = str(exc)
        if not shown.labels:
            message = "Could not build the row map with these settings."
        elif "panel-flowdash[umap]" in message:
            message = f"{message} Retry with method='pca' or method='auto'."
        elif "panel-flowdash[embeddings]" in message:
            message = f"{message} Omit text_columns to project without model2vec embeddings."
        raise ModelRetry(message) from exc
    except BaseException:
        placed.rollback()
        raise

    verb = "Changed" if change else "Placed"
    note = getattr(projection, "note", "Exploratory: distances and cluster sizes are not meaningful.")
    if not shown.labels:
        return f"{verb} row map {target!r} (via projection {proj_target!r}) of {data!r}. {note}"

    used = list(dict.fromkeys([*chosen_cols, *requested_text]))
    details = [f"columns {', '.join(used)}"]
    if requested_text:
        details.append(f"text embeddings on {', '.join(requested_text)}")
    if category:
        details.append(f"coloured by {category}")
    if row_key:
        details.append(f"row key {row_key}")
    result = (
        f"{verb} row map {target!r} (via projection {proj_target!r}) of {data!r} using {'; '.join(details)}. "
        f"{note} Tell the user which columns were used and that the map is exploratory."
    )
    return result


def _radius_note(spec: dict[str, Any], view: dict[str, Any]) -> str | None:
    """
    A note when a scatterplot sizes its points in metres, which at the
    view's zoom may all fall under ``radiusMinPixels`` and look alike.
    """
    zoom, latitude = view.get("zoom"), view.get("latitude", 0)
    if not isinstance(zoom, (int, float)) or not isinstance(latitude, (int, float)):
        return None
    for layer in spec.get("layers", []):
        radius = layer.get("getRadius")
        if (layer_type(layer) != "ScatterplotLayer" or layer.get("radiusUnits", "meters") != "meters"
                or not isinstance(radius, str)):
            continue
        metres = _EQUATOR_METRES_PER_PIXEL * math.cos(math.radians(latitude)) / 2 ** zoom
        smallest = metres * max(layer.get("radiusMinPixels", 0), 1)
        return (
            f"getRadius is in metres; at zoom {zoom} a pixel is about {metres:,.0f} m, so radii under "
            f"{smallest:,.0f} m all draw at the minimum size. To size points by a value, set "
            '"radiusUnits": "pixels" and scale getRadius to about 2 to 20.'
        )
    return None


def _upstream_port(deps: FlowDashDeps, data: str) -> str:
    ops = deps.ops
    if data not in _graph.nodes(ops):
        shown = [node for node in _graph.nodes(ops) if _graph.pipeline_port(ops, node)]
        hint = f" The SQL, table and filter nodes are: {', '.join(shown)}." if shown else ""
        if any(data in _source_tables(deps, source) for source in _sources_by_name(deps)):
            raise ModelRetry(
                f"No node {data!r}: {data!r} is a source table. Place a SQL node on it with add_sql "
                f"first and pass that node's name.{hint}"
            )
        raise ModelRetry(f"No node {data!r}.{hint or ' Place a SQL node with add_sql first.'}")
    port = _graph.pipeline_port(ops, data)
    if port is None:
        raise ModelRetry(f"{data!r} has no Lumen pipeline output to show; pass the name of a SQL, metric, table or filter node.")
    return port


TEXT_IDS = {"heading": HEADING_ID, "markdown": MARKDOWN_ID, "divider": DIVIDER_ID}
# The most characters each text field may hold; prose longer than this belongs in several tiles.
TEXT_LIMITS = {
    (HEADING_ID, "text"): 200, (HEADING_ID, "subtitle"): 400,
    (MARKDOWN_ID, "text"): 4000, (DIVIDER_ID, "label"): 100,
}
_PLACEHOLDER = "{{"


def check_text(ops, component: str, config: dict[str, Any], name: str | None = None) -> None:
    """
    Raise ``ModelRetry`` when a text component's ``config`` has a text
    field that is not a string, is too long, or uses a placeholder while
    nothing feeds the node's value input.
    """
    for (cid, field), limit in TEXT_LIMITS.items():
        if cid != component or field not in config:
            continue
        value = config[field]
        if not isinstance(value, str):
            raise ModelRetry(f"{field} must be a string.")
        if len(value) > limit:
            raise ModelRetry(f"{field} has {len(value)} characters; keep it to {limit}.")
        if _PLACEHOLDER in value and (name is None or _graph.upstream(ops, name) is None):
            raise ModelRetry(
                f"{field} uses a {{{{ value }}}} placeholder, but nothing is connected to the node's value "
                "input; write the text itself, with numbers as a node shows them."
            )


def add_text(
    ctx: RunContext[FlowDashDeps], kind: Literal["heading", "markdown", "divider"], name: str, text: str = "",
    subtitle: str = "", size: Literal["Title", "Heading", "Subheading", "Section"] | None = None,
    position: Literal["top", "bottom"] | None = None, before: str | None = None, after: str | None = None,
) -> str:
    """Place a heading, Markdown prose or a divider with the text you write for it.

    Returns the layout as it is now, row by row. A "Title" heading leads the dashboard by itself.

    Args:
        kind: "heading" for a title, "markdown" for prose, "divider" for a rule between groups of tiles.
        name: Descriptive snake_case node name; a text node of this kind and name gets this text instead.
        text: The heading's text, the Markdown (at most 4000 characters) or the divider's optional label.
        subtitle: Smaller text below a heading.
        size: A heading's size; "Title" for the dashboard's title.
        position: "top" or "bottom" of the dashboard; without it, before or after, the text goes
            where the layout puts it.
        before: Put the text in front of this node's tile, e.g. a section heading above its chart.
        after: Put the text after this node's tile.
    """
    ops = ctx.deps.ops
    component = TEXT_IDS[kind]
    if kind != "divider" and not text.strip():
        raise ModelRetry(f"Write the {kind}'s text.")
    # Explore shows each answer in its feed, which has no layout to place text in.
    explore = isinstance(ops, ExplorationOps)
    if not explore and any(p is not None for p in (position, before, after)):
        _check_placement(ops, kind, position, before, after)
    config: dict[str, Any] = {TEXT_FIELDS[component]: text} if text else {}
    if kind == "heading":
        if subtitle:
            config["subtitle"] = subtitle
        if size:
            config["size"] = size
    elif subtitle or size:
        raise ModelRetry("Only a heading takes a subtitle or a size.")
    changed = _taken(ops, name, component)
    if changed:
        check_text(ops, component, config, name)
        existing = set(_graph.nodes(ops))
        try:
            ops.set_config(name, config)
        except OperationError as exc:
            raise ModelRetry(str(exc)) from exc
        placed = f"Changed {kind} {_graph.edited(ops, name, existing)!r}"
    else:
        check_text(ops, component, config)
        try:
            ops.add_node(component, config, name=name)
        except OperationError as exc:
            raise ModelRetry(str(exc)) from exc
        placed = f"Placed {kind} {name!r}"
    if explore:
        return f"{placed}." + (" Explore shows it in the feed, so position, before and after do not apply."
                               if any(p is not None for p in (position, before, after)) else "")
    # A changed text stays where it is unless it is moved, and only a position asked for moves a tile:
    # moving one turns off FlowDash's automatic arrangement of the tiles placed after it, which
    # already puts a Title first.
    try:
        if before is not None or after is not None:
            ops.place_tile(name, before=before, after=after)
            placed += f" {'before' if before else 'after'} {before or after!r}"
        elif position is not None:
            ops.place_tile(name, index=0 if position == "top" else len(_graph.nodes(ops)))
            placed += f" at the {position}"
    except OperationError as exc:
        placed += f", but not moved: {exc}"
    return f"{placed}.\nLayout now:\n{ops.describe_layout()}"


def _check_placement(ops, kind: str, position: str | None, before: str | None, after: str | None) -> None:
    """Retry a position, before or after that cannot apply, before the text is placed."""
    if sum(p is not None for p in (position, before, after)) > 1:
        raise ModelRetry("Pass one of position, before and after.")
    for other in (before, after):
        if other is not None and other not in _graph.nodes(ops):
            raise ModelRetry(f"No node {other!r} to place the {kind} beside.")
    hidden = ops.hidden_tiles()
    for other in (before, after):
        if other in hidden:
            raise ModelRetry(
                f"{other!r} has no tile on the dashboard (it is hidden, e.g. a SQL node), so "
                f"nothing can go beside it; place the {kind} beside a tile that is shown."
            )


def update_chart(ctx: RunContext[FlowDashDeps], name: str, changes: dict[str, Any] | None = None,
                 add_layers: list[dict[str, Any]] | None = None, layer: int | None = None) -> str:
    """Change part of a chart's Vega-Lite spec, or of a table's options or a map's spec, keeping the rest and its tile.

    changes merges into the spec: a key you give replaces that key, an object merges key by key and
    null removes a key, e.g. {"mark": "line"}, {"encoding": {"y": {"title": "GW"}}},
    {"encoding": {"color": null}}, {"title": "Sales by region"} or a table's {"formatters": {...}}.
    A channel given another field drops the old field's title and format; swapping x and y swaps
    them. On a layered chart a mark changes its main data layer, and a channel changes in the
    layers that show the same field there.

    Args:
        name: The chart, table or map node.
        changes: Part of a spec to merge into the node's spec.
        add_layers: Vega-Lite layers to draw over a chart, e.g. a rolling average line or a rule;
            they share the chart's x and y unless they set their own.
        layer: Apply changes to this layer of the chart only, numbered from 0.
    """
    ops = ctx.deps.ops
    if name not in _graph.nodes(ops):
        views = [n for n in _graph.nodes(ops) if _graph.view_kind(_graph.component_of(ops, n)) is not None]
        raise ModelRetry(f"No node {name!r}." + (f" The charts, tables and maps are: {', '.join(views)}." if views else ""))
    component = _graph.component_of(ops, name)
    if (view := _graph.view_kind(component)) is None:
        raise ModelRetry(f"{name!r} is a {kind(component)} node; update_chart changes charts, tables and maps.")
    if (add_layers or layer is not None) and component != VIEW_ID:
        raise ModelRetry("Only a chart takes add_layers or layer.")
    if not changes and not add_layers:
        raise ModelRetry("Pass the changes to make, or add_layers.")
    if problem := patch_problem({"changes": changes, "add_layers": add_layers}):
        return f"Refused: {problem} Nothing was changed."
    before = _graph.config_of(ops, name).get("spec") or {}
    try:
        if component == VIEW_ID:
            spec, added = merge_chart_layers(before, changes, add_layers, layer)
        else:
            spec, added = merge_patch(before, changes), []
    except ValueError as exc:
        raise ModelRetry(f"{exc} Nothing was changed.") from exc
    except RecursionError:
        return "Refused: the changes nest too deeply to merge. Nothing was changed."
    data = _graph.upstream(ops, name)
    if data and (refusal := lineage_refusal(ops, data)):
        raise ModelRetry(refusal)
    port = _graph.pipeline_port(ops, data) if data else None
    try:
        pipeline = _graph.output(ops, data, port) if port else None
    except OperationError as exc:
        raise ModelRetry(str(exc)) from exc
    columns = _view_columns(ops, data, pipeline)
    try:
        spec = _checked_spec(ops, data, view, spec, columns)
    except ValueError as exc:
        hint = " To show another node's columns, call add_chart with this name and that node as data." if component == VIEW_ID else ""
        raise ModelRetry(f"{exc}{hint} The spec after your changes: {json.dumps(spec)}") from exc
    # Someone may have edited the node while the patched spec was checked; their edit wins.
    if (_graph.config_of(ops, name).get("spec") or {}) != before:
        return (f"Refused: {name!r} changed meanwhile, e.g. by the user, so nothing was changed. "
                "Read it again in the dashboard state or with list_tables and retry the change.")
    existing = set(_graph.nodes(ops))
    try:
        ops.set_config(name, {"spec": spec})
    except OperationError as exc:
        raise ModelRetry(str(exc)) from exc
    target = _graph.edited(ops, name, existing)
    notes = selection_warnings(spec) + chart_notes(spec, _chart_rows(ops, data)) if component == VIEW_ID else []
    if component == VIEW_ID and not has_title(spec):
        suggested = derived_title(spec)
        example = f", e.g. {json.dumps({'title': suggested})}" if suggested else ""
        notes.append(f"The chart has no title; give it one saying what it shows{example}.")
    layers = changed_layers(before, spec, added) if component == VIEW_ID else ""
    return (f"Changed {kind(component)} {target!r} of {data!r}{f' ({layers})' if layers else ''}: "
            f"{view_summary(component, spec)}" + _notes(notes))


def _source_tables(deps: FlowDashDeps, source: str) -> list[str]:
    try:
        return resolve_source(deps, source)[1].get_tables()
    except ModelRetry:
        return []


def _keep_followers_table(ops, name: str, before: dict[str, Any], config: dict[str, Any]) -> None:
    """Refuse a change to the table name of a SQL node whose result other SQL nodes query by that name."""
    def table(cfg):
        return cfg.get("table") or default_table(cfg.get("sql") or "")

    if table({**before, **config}) == table(before) or not (followers := _graph.reading(ops, f"{name}.result")):
        return
    raise ModelRetry(
        f"{', '.join(repr(f) for f in followers)} query {name!r}'s result as table {table(before)!r}; "
        f"keep `table` as {table(before)!r}."
    )


async def _offer_row_map(ctx: RunContext[FlowDashDeps], tool_def):
    return tool_def if has_row_map(ctx.deps.ops) else None


async def _offer_grid(ctx: RunContext[FlowDashDeps], tool_def):
    # Only an app with a gridded source sees add_grid, so the others' requests stay as they were.
    return tool_def if grid_sources(ctx.deps) else None


_AUTHORING_TOOL_FUNCS = (
    add_sql, add_metric, add_analysis, add_chart, add_table, add_map, add_text, update_chart,
)
AUTHORING_TOOL_NAMES = frozenset({*(fn.__name__ for fn in _AUTHORING_TOOL_FUNCS), add_row_map.__name__, add_grid.__name__})


@functools.lru_cache(maxsize=1)
def _authoring_tools() -> tuple[Tool[FlowDashDeps], ...]:
    tools = FunctionToolset[FlowDashDeps](
        list(_AUTHORING_TOOL_FUNCS),
        max_retries=3, sequential=True,
    )
    tools.add_function(add_row_map, prepare=_offer_row_map)
    tools.add_function(add_grid, prepare=_offer_grid)
    return tuple(tools.tools.values())


def authoring_toolset() -> FunctionToolset[FlowDashDeps]:
    """
    The authoring tools: add_sql, add_metric, add_analysis, add_chart, add_table,
    add_map, add_row_map (when FlowDash offers Embed and project), add_grid
    (when the app has a gridded source), add_text and update_chart. Each runs alone, as the calls of one response change the same
    graph: e.g. update_chart waits for an add_sql adding the column a new layer
    shows, and two add_sql calls do not place a source node at once. The data
    tools, which only read, still run in parallel.
    """
    return FunctionToolset[FlowDashDeps](clone_tools(_authoring_tools()), max_retries=3, sequential=True)


def _refused(result: Any) -> bool:
    """Whether a FlowDash tool's ``result`` says it changed nothing, e.g. a refusal of Explore."""
    text = result.return_value if isinstance(result, ToolReturn) else result
    return isinstance(text, str) and text.startswith(("Refused:", "Not available:"))


def _check_wiring(ops, output: Any, target: Any) -> None:
    """
    Raise ``ModelRetry`` when connecting ``output`` to ``target`` would run
    a SQL node's query on a source it may not read, as add_sql refuses it:
    a query written while the node was not connected, which ``set_config``
    could not check against a source.
    """
    if not isinstance(output, str) or not isinstance(target, str) or "." not in target:
        return
    name, _, port = target.rpartition(".")
    if name not in _graph.nodes(ops):
        return
    component = _graph.component_of(ops, name)
    spec = ops.editor.component_specs.get(component)
    resolved_port = spec.resolve_name(port) if spec is not None else port
    if component == EMBED_ID and resolved_port == "data":
        src_node = output.rsplit(".", 1)[0]
        if src_node in _graph.nodes(ops) and (refusal := lineage_refusal(ops, src_node)):
            raise ModelRetry(refusal)
        return
    if component not in (SQL_ID, TABLE_ID) or resolved_port != "source":
        return
    if component == TABLE_ID:
        if not (table := _graph.config_of(ops, name).get("table")):
            return
        try:
            src = _graph.source_of(ops, output)
        except (OperationError, ValueError) as exc:
            raise ModelRetry(f"{name!r} cannot read {output}: {format_error(exc)}") from exc
        if isinstance(src, Source) and (refusal := table_refusal(ops, name, src, str(table))):
            raise ModelRetry(refusal)
        return
    sql = _graph.config_of(ops, name).get("sql")
    if not sql:
        return
    try:
        ports = [*_graph.feeding_all(ops, target), output]
        src = merge([_graph.source_of(ops, port) for port in dict.fromkeys(ports)])
        sql = clean_sql(str(sql).strip(), src.dialect)
        check_query(sql, src, ops.editor.context, assistant=True)
        if not can_access_source(src, ops.editor.context):
            raise ModelRetry(access_denied_source(name))
        if refusal := read_refusal(src, sql, name, ops.editor.context, scope_of(ops)):
            raise ModelRetry(refusal)
    except (OperationError, ValueError, sqlglot.errors.SqlglotError) as exc:
        raise ModelRetry(f"{name!r} cannot read {output}: {format_error(exc)}") from exc


def _check_embed_config(ops, name: str, config: dict[str, Any]) -> None:
    """
    Check ``set_config`` on a ``Data/EmbedAndProject`` node: refuse when its
    upstream reads data kept from the assistant, validate ``sample_size``,
    ``method``, and column field types, and check referenced columns against
    upstream columns while respecting ``node_disclosure``.
    """
    upstream = _graph.upstream(ops, name)
    if upstream and (refusal := lineage_refusal(ops, upstream)):
        raise ModelRetry(refusal)
    if "sample_size" in config:
        _check_sample_size(config["sample_size"])
    if "method" in config and config["method"] not in _ROW_MAP_METHODS:
        raise ModelRetry(f"method must be one of {', '.join(map(repr, _ROW_MAP_METHODS))}.")
    referenced: list[str] = []
    for key in ("columns", "text_columns"):
        if key not in config:
            continue
        val = config[key]
        if not isinstance(val, list) or not all(isinstance(c, str) for c in val):
            raise ModelRetry(f"{key} must be a list of column names.")
        referenced.extend(val)
    if "row_key" in config:
        rk = config["row_key"]
        if rk is not None and not isinstance(rk, str):
            raise ModelRetry("row_key must be a column name string.")
        if rk:
            referenced.append(rk)
    if not referenced or not upstream:
        return
    port = _graph.pipeline_port(ops, upstream)
    try:
        pipeline = _graph.output(ops, upstream, port) if port else None
    except OperationError:
        pipeline = None
    if not isinstance(pipeline, Pipeline):
        return
    available = pipeline_columns(pipeline)
    shown = node_disclosure(ops, upstream)
    if missing := sorted(set(referenced) - set(available)):
        have = f" Available columns: {', '.join(available)}." if shown.labels else ""
        raise ModelRetry(f"Unknown column(s) {', '.join(map(repr, missing))} on {upstream!r}.{have}")


class CheckedConfig(AbstractCapability[FlowDashDeps]):
    """
    Checks what ``set_config`` gives a Lumen SQL or view node as add_sql and
    add_chart check it, before the node changes: SQL is cleaned, checked and
    run, a view's spec is checked by its ``check_spec`` against its data's
    columns, and the text of a heading, Markdown or divider as add_text
    checks it. A table or metric node only takes a table or metric the
    assistant may read, and no node's config is checked against data it
    may not. A problem comes back for the model to fix, and a changed
    query reports its result and which SQL nodes reading its result
    directly its change breaks.
    """

    async def wrap_tool_execute(self, ctx, *, call, tool_def, args, handler):
        if tool_def.name == "connect":
            _check_wiring(ctx.deps.ops, args.get("source"), args.get("target"))
            return await handler(args)
        config = args.get("config") if tool_def.name == "set_config" else None
        if not isinstance(config, dict):
            return await handler(args)
        if depth(config) > PATCH_DEPTH:
            return f"Refused: the config nests more than {PATCH_DEPTH} levels deep; a config needs only a few."
        ops, name = ctx.deps.ops, args.get("name")
        component = next((node["component"] for node in ops.nodes() if node["name"] == name), None)
        if component in TEXT_FIELDS:
            check_text(ops, component, config, name)
            return await handler(args)
        if (view := _graph.view_kind(component)) is not None and "spec" in config:
            data = _graph.upstream(ops, name)
            if data and (refusal := lineage_refusal(ops, data)):
                raise ModelRetry(refusal)
            port = _graph.pipeline_port(ops, data) if data else None
            try:
                pipeline = _graph.output(ops, data, port) if port else None
            except OperationError:
                pipeline = None
            columns = _view_columns(ops, data, pipeline)
            if columns is not None or view.view_type == "table":
                try:
                    config = {**config, "spec": _checked_spec(ops, data, view, config["spec"], columns)}
                except ValueError as exc:
                    raise ModelRetry(str(exc)) from exc
            return await handler({**args, "config": config})
        if component == EMBED_ID:
            _check_embed_config(ops, name, config)
            return await handler(args)
        if component == ANALYSIS_ID:
            merged = {**_graph.config_of(ops, name), **config}
            analysis_name = merged.get("analysis")
            if analysis_name:
                available = _graph.analyses(ops)
                if analysis_name not in available:
                    raise ModelRetry(
                        f"No analysis {analysis_name!r}. The analyses are: {', '.join(sorted(available)) or 'none'}."
                    )
                upstream = _graph.upstream(ops, name)
                if upstream and (refusal := lineage_refusal(ops, upstream)):
                    raise ModelRetry(refusal)
                port = _graph.pipeline_port(ops, upstream) if upstream else None
                try:
                    pipeline = _graph.output(ops, upstream, port) if port else None
                except OperationError:
                    pipeline = None
                columns = pipeline_columns(pipeline) if isinstance(pipeline, Pipeline) else None
                _check_analysis(ops, analysis_name, available[analysis_name], merged.get("params"), upstream, columns)
            return await handler(args)
        if component == TABLE_ID:
            merged = {**_graph.config_of(ops, name), **config}
            if table := merged.get("table"):
                try:
                    src = table_node_source(ops, name, merged.get("ref"))
                except OperationError as exc:
                    raise ModelRetry(str(exc)) from exc
                if isinstance(src, Source) and (refusal := table_refusal(ops, name, src, str(table))):
                    raise ModelRetry(refusal)
            return await handler(args)
        if component == METRIC_ID:
            metric = {**_graph.config_of(ops, name), **config}.get("metric")
            if metric and metric not in (available := _graph.metrics(ops)):
                raise ModelRetry(f"No metric {metric!r}. The metrics are: {', '.join(sorted(available)) or 'none'}.")
            return await handler(args)
        if component != SQL_ID:
            return await handler(args)
        before = _graph.config_of(ops, name)
        _keep_followers_table(ops, name, before, config)
        if "sql" not in config or not _graph.feeding_all(ops, f"{name}.source"):
            return await handler(args)
        try:
            src = _merged_input(ops, name)
        except (OperationError, ValueError) as exc:
            raise ModelRetry(str(exc)) from exc
        rows = config.get("limit", before.get("limit"))
        limit = effective_limit(ops.editor, int(rows) if isinstance(rows, int) else None)
        sql, statement, frame = await _test_run(src, config["sql"], limit, ops.editor.context, scope=scope_of(ops), ops=ops)
        config = {**config, "sql": sql}
        placed = set(_graph.nodes(ops))
        with primed_result(src, statement, frame):
            result = await handler({**args, "config": config})
        if _refused(result):
            return result
        # An edit of an earlier answer in Explore goes to a copy of it, which the preview shows.
        target = _graph.edited(ops, name, placed)
        try:
            frame = _graph.output(ops, target, "data")
            pipeline = _graph.output(ops, target, "pipeline")
        except OperationError as exc:
            ops.set_config(target, {key: before[key] for key in config if key in before})
            copied = f" The change went to {target!r}, a copy of {name!r}, which is back as it was." if target != name else ""
            raise ModelRetry(f"{exc}{copied}") from exc
        capped = f" (capped at {limit} rows)" if len(frame) >= limit else ""
        samples = await prepare_shown(ops, src, sql)
        shown = shown_of(src, sql, frame, samples, pipeline=pipeline)
        text = f"\n\nResult{capped}: {preview(frame, shown)}"
        text += _notes(await result_notes(src, sql, frame, shown))
        text += "".join(f"\n\n{problem}" for problem in await _follower_problems(ops, target, shown))
        if isinstance(result, str):
            return result + text
        if isinstance(result, ToolReturn) and isinstance(result.return_value, str):
            return dataclasses.replace(result, return_value=result.return_value + text)
        return result
