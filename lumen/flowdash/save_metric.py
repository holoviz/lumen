"""
Save as metric: turn the query behind a KPI, a Lumen SQL node or an
aggregate into a metric of the project file, then point the node at it.

An admin picks "Save as metric…" in the node menu of such a node. The
dialog starts from a definition derived from the node's query
(``derive_draft``): the structured form (a table, measures and dimensions)
where the query maps onto it cleanly, else the SQL form with a note on what
to adjust. Before saving it shows what the node shows now beside what the
metric gives (``preview_metric``) and the SQL the metric runs, so the two
can be compared. ``save_metric`` writes the metric as the admin Metrics
section does, under the project file's lock with ``Project.set``, which
checks the whole section against the sources before writing the file
atomically, and refuses anyone who is no admin. ``point_at_metric`` then
replaces the node's query by a ``Lumen/metric`` node wired the same, keeping
its tile, as one edit that undo reverts.

The provenance labels follow from the nodes: a metric node reports
"Metric: <name>" and a SQL or aggregate node "Custom query" (``ADHOC_LABEL``),
with how its number is computed (``describe_query``), which FlowDash shows on the views that read
them, see ``panel_flowdash.node_actions``. A number aggregated from a
metric's rows on the dashboard, by an aggregate node or an edge's
``aggregate`` step, is "Derived: <how> of <name>" instead (``derived_label``),
since the metric does not define it.
"""
from __future__ import annotations

import functools
import logging
import re

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import dropwhile
from typing import Any

import pandas as pd
import panel as pn
import param
import sqlglot
import yaml

from panel.viewable import Viewer
from panel_flowdash.node_actions import NodeAction, register_node_action
from sqlglot import exp
from sqlglot.dialects.bigquery import BigQuery
from sqlglot.dialects.dialect import Dialect
from sqlglot.optimizer.normalize_identifiers import normalize_identifiers

from ..data.relations import listed_table, written_name
from ..sources.base import BaseSQLSource
from .contracts import DATA_ID, METRIC_ID, SQL_ID
from .metrics import (
    METRICS_KEY, SECTION, MetricSet, Query, check_expression, metrics_page,
    read_metrics, table_sql,
)
from .project import Project, ProjectError, parse_project
from .transforms import (
    AGGREGATE_ID, COUNT_COLUMN, METHODS, SQLAggregate,
)

logger = logging.getLogger(__name__)

ACTION_KEY = "lumen.save_as_metric"

KPI_ID = "Widgets/KPI"

# The nodes whose query a metric can be derived from.
QUERY_NODES = (SQL_ID, AGGREGATE_ID)

# How far up a view's inputs the query it shows is looked for.
DEPTH = 4

# Rows of a result the preview shows at most.
PREVIEW_ROWS = 5

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_USERINFO = re.compile(r"(\w+://)[^/\s@]+@")

GENERIC = "Computed by its own SQL query; no metric was used."

_METHOD_WORDS = {"SUM": "Sum", "AVG": "Average", "MIN": "Lowest", "MAX": "Highest", "COUNT": "Count"}


# ---------------------------------------------------------------------------
# Describing a node's query, for the "Custom query" label

# The label of a number a node's own query computes, rather than a metric of the project.
ADHOC_LABEL = "Custom query"

@functools.lru_cache(maxsize=256)
def describe_query(sql: str, dialect: str | None = None) -> str:
    """
    How a query computes its numbers in a few words, e.g. "Sum of p_cap
    over all rows of turbines" or "Sum of p_cap by t_state over turbines",
    or a generic sentence for a query it cannot put that way.
    """
    try:
        parsed = sqlglot.parse_one(sql, read=dialect)
    except sqlglot.errors.SqlglotError:
        return GENERIC
    if not isinstance(parsed, exp.Select):
        return GENERIC
    aggregates = [a for a in parsed.expressions if a.find(exp.AggFunc) is not None]
    source = parsed.args.get("from_") or parsed.args.get("from")
    table = source.this.name if source is not None and isinstance(source.this, exp.Table) else None
    if not aggregates:
        return f"Rows of {table} picked by its own SQL query; no metric was used." if table else GENERIC
    parts = [_describe_aggregate(a) for a in aggregates[:2]]
    text = " and ".join(parts) + (" and more" if len(aggregates) > 2 else "")
    group = parsed.args.get("group")
    keys = [k.sql() for k in group.expressions] if group is not None else []
    if keys:
        text += f" by {', '.join(keys)}"
    if parsed.args.get("where") is not None:
        text += " of the rows it filters"
    elif not keys:
        text += " over all rows"
    if table:
        text += f" of {table}"
    if parsed.args.get("joins"):
        text += " with joins"
    return f"{text}, computed by its own SQL query; no metric was used."


@functools.lru_cache(maxsize=256)
def picks_rows(sql: str, dialect: str | None = None) -> bool:
    """Whether a query only picks rows of a table, computing no aggregate, e.g. "SELECT * FROM turbines"."""
    try:
        parsed = sqlglot.parse_one(sql, read=dialect)
    except sqlglot.errors.SqlglotError:
        return False
    return isinstance(parsed, exp.Select) and not any(a.find(exp.AggFunc) is not None for a in parsed.expressions)


def adhoc_caption(detail: str) -> str:
    """The caption of an ad hoc number, e.g. "Custom query: Sum of p_cap over all rows of turbines; no metric was used"."""
    return f"{ADHOC_LABEL}: {detail}"


def _describe_aggregate(expression: exp.Expression) -> str:
    inner = expression.this if isinstance(expression, exp.Alias) else expression
    if isinstance(inner, exp.AggFunc) and not inner.find(exp.Window):
        word = _METHOD_WORDS.get(inner.sql_name().upper(), inner.sql_name().capitalize())
        argument = inner.this
        if isinstance(argument, exp.Star) or argument is None:
            return "Count of rows"
        if isinstance(argument, exp.Distinct):
            return f"{word} of distinct {', '.join(e.sql() for e in argument.expressions)}"
        return f"{word} of {argument.sql()}"
    return inner.sql()


def describe_aggregate(method: str, columns: list[str], by: list[str], metric: str | None = None,
                       source: str | None = None) -> str:
    """
    How an aggregate node computes its numbers, e.g. "Sum of p_cap over all
    rows of its input", of ``source``, e.g. "Sum of mw by region of
    state_capacity (Sum of t_cap by t_state of turbines, computed by its own
    SQL query)", or with ``metric`` the metric whose rows it aggregates,
    e.g. "Sum of mw over metric state_mw".
    """
    word = _METHOD_WORDS[METHODS[method]]
    what = "Count of rows" if not columns else f"{word} of {', '.join(columns)}"
    if metric is not None:
        return (f"{what} {'by ' + ', '.join(by) + ' ' if by else ''}over metric {metric}, aggregated on the "
                f"dashboard; the metric itself does not define this number.")
    return f"{what} {'by ' + ', '.join(by) if by else 'over all rows'} of {source or 'its input'}; no metric was used."


# How an edge's ``aggregate`` step or an aggregate node reduces rows, in a label.
_HOW_WORDS = {
    "sum": "sum", "mean": "average", "min": "lowest", "max": "highest", "count": "count",
    "nunique": "distinct count",
}

# The steps that give a one-row result's value unchanged.
_SAME_ON_ONE_ROW = ("sum", "mean", "min", "max", "last")


def derived_label(how: str, metric: str) -> str:
    """The label of a number aggregated from a metric's rows on the dashboard, e.g. "Derived: average of state_mw"."""
    if how == "last":
        return f"Derived: last row of {metric}"
    return f"Derived: {_HOW_WORDS.get(how, how)} of {metric}"


def aggregating_step(via: Sequence[Mapping[str, Any]], rows: int | None) -> tuple[str, str | None] | None:
    """
    The first ``aggregate`` step on the edges ``via`` (see
    ``panel_flowdash.node_actions``) that turns the rows of a node giving
    ``rows`` rows (None when not known) into a number the metric does not
    give, as ``(how, column)``: any step over more than one row, ``last``
    included, which shows one arbitrary row, and over one row those that
    change its value; ``last`` over rows not counted yet is given the
    benefit of the doubt. None when the edges show the metric's own value.
    """
    for edge in via:
        column = None
        for step in edge.get("transform") or []:
            if step.get("op") == "column":
                column = step.get("column")
            elif step.get("op") == "aggregate":
                how = step.get("how") or "sum"
                if (rows == 1 and how in _SAME_ON_ONE_ROW) or (rows is None and how == "last"):
                    continue
                return how, column
    return None


def describe_reading(how: str, column: str | None, metric: str) -> str:
    """How a view's number is aggregated from a metric's rows by an edge, e.g. "Average of mw over metric state_mw"."""
    if how == "last":
        what = f"The {column} of" if column else "One row of"
        return (f"{what} the last row of metric {metric}, one group's value of several; the metric itself "
                "does not define this number.")
    word = _HOW_WORDS.get(how, how)
    what = f"{word.capitalize()} of {column}" if column else word.capitalize()
    return (f"{what} over the rows of metric {metric}, aggregated on the dashboard; the metric itself does "
            "not define this number.")


def describe_adhoc_reading(how: str, column: str | None, detail: str) -> str:
    """
    How a view's number is aggregated by an edge from the rows of an ad hoc
    query described by ``detail``, e.g. "Average of mw over the rows of:
    Sum of p_cap by t_state of turbines, computed by its own SQL query; no
    metric was used."
    """
    word = _HOW_WORDS.get(how, how)
    if how == "last":
        what = f"The {column} of the last row" if column else "The last row"
    else:
        what = f"{word.capitalize()} of {column}" if column else word.capitalize()
    return f"{what}, taken on the dashboard over the rows of: {detail}"


# ---------------------------------------------------------------------------
# Deriving a definition from a node
#
# Everything below reads and changes the dashboard through panel-flowdash's
# NodeActionContext (``ctx``), with nodes named as in the dashboard YAML.

@dataclass
class MetricDraft:
    """A metric definition derived from a node's query, and what the node shows now."""

    name: str
    definition: dict[str, Any]
    node: str
    """The SQL or aggregate node the definition is derived from."""
    target: str
    """The node the action was opened on, e.g. a KPI reading ``node``."""
    measure: str | None = None
    """The column the target shows, e.g. the KPI's; None shows them all."""
    dimensions: list[str] = field(default_factory=list)
    structured: bool = False
    notes: list[str] = field(default_factory=list)
    current: Any = None
    """What the target shows now: a number, or rows."""


def _node(ref: str) -> str:
    return ref.rsplit(".", 1)[0]


def _port(ref: str) -> str:
    return ref.rsplit(".", 1)[1]


def _input_type(ctx: Any, ref: str) -> str | None:
    """The type the input ``ref``, as ``node.port``, takes, None if it does not say."""
    component = ctx.component(_node(ref))
    for schema in ctx.ops.list_components(component or ""):
        if schema["component"] == component:
            return next((p["type"] for p in schema["inputs"] if p["name"] == _port(ref)), None)
    return None


def _is_type(port_type: str | None, of: str) -> bool:
    from panel_flowdash import normalize_port_type

    return port_type is not None and normalize_port_type(port_type) == normalize_port_type(of)


def _column_of(transform: list[dict[str, Any]] | None) -> str | None:
    return next((step.get("column") for step in transform or [] if step.get("op") == "column"), None)


def _output(ctx: Any, ref: str) -> Any:
    try:
        return ctx.output(_port(ref), _node(ref))
    except Exception:
        return None


def query_node(ctx: Any, name: str | None = None) -> tuple[str, str | None] | None:
    """
    The SQL or aggregate node a node's numbers come from: the node itself,
    or the nearest one up its inputs through data nodes, with the column
    the edge into the node picks; None when there is none or a metric node
    comes first.
    """
    name = name or ctx.node
    component = ctx.component(name)
    if component in QUERY_NODES:
        return name, None
    if component in (METRIC_ID, None):
        return None
    frontier: list[tuple[str, str | None]] = [(name, None)]
    for _ in range(DEPTH):
        nxt = []
        for node, column in frontier:
            for edge in ctx.inputs(node):
                upstream = _node(edge["from"])
                kind = ctx.component(upstream)
                picked = column or _column_of(edge["transform"])
                if kind in QUERY_NODES:
                    return upstream, picked
                if kind == DATA_ID:
                    nxt.append((upstream, picked))
        frontier = nxt
    return None


def _ref_of(source: Any, context: Mapping[str, Any]) -> str | None:
    from .nodes import host_sources

    return next((ref for ref, s in host_sources(context).items() if s is source), None)


def _dialect(source: Any) -> str | None:
    dialect = getattr(source, "dialect", None)
    return None if dialect in (None, "any") else dialect


def _statement(ctx: Any, name: str) -> tuple[BaseSQLSource, str]:
    """The root source of a SQL node and its query as one statement on it, see ``results.expand``."""
    from .results import expand, merge

    sql = ctx.config(name).get("sql") or ""
    inputs = [_output(ctx, e["from"]) for e in ctx.inputs(name) if _port(e["to"]) == "source"]
    try:
        source = merge(inputs[0] if len(inputs) == 1 else inputs)
    except ValueError:
        source = None
    if not isinstance(source, BaseSQLSource) or not sql.strip():
        raise ValueError("the SQL node has no source or query yet")
    return expand(sql, source)


def _base(ctx: Any, name: str) -> tuple[str, str | None, str, list[str]]:
    """
    What a pipeline input reads, as ``(ref, table, sql, notes)``: the source
    ref, the table when it is a plain table node, else None, and the full
    query on the source. Raises ``ValueError`` for an input a metric cannot
    say.
    """
    from .contracts import FILTER_ID, TABLE_ID
    from .nodes import lookup_source

    component, config = ctx.component(name), ctx.config(name)
    if component == TABLE_ID:
        wired = [_output(ctx, e["from"]) for e in ctx.inputs(name) if _port(e["to"]) == "source"]
        source = wired[0] if wired else lookup_source(config.get("ref") or "", ctx.context)
        ref, table = _ref_of(source, ctx.context), config.get("table")
        if ref is None or not table:
            raise ValueError("its table node reads no source the app serves")
        sql = table_sql(table, _dialect(source))
        limit = config.get("limit")
        notes = [f"The table node's limit of {limit:,} rows is left out, so the metric reads every row of "
                 f"{table}."] if isinstance(limit, int) and not isinstance(limit, bool) else []
        return ref, table, sql, notes
    if component == SQL_ID:
        root, statement = _statement(ctx, name)
        ref = _ref_of(root, ctx.context)
        if ref is None:
            raise ValueError("its SQL node reads no source the app serves")
        return ref, None, statement, []
    if component == FILTER_ID:
        upstream = next((_node(e["from"]) for e in ctx.inputs(name) if _port(e["to"]) == "pipeline"), None)
        if upstream is None:
            raise ValueError("its filter node has no input")
        ref, table, sql, notes = _base(ctx, upstream)
        field_ = config.get("field")
        return ref, table, sql, [*notes, f"The filter on {field_!r} is left out; add it as a parameter or a "
                                         "dimension to filter by."]
    raise ValueError(f"it reads a {component} node, which a metric cannot say")


def _filtered_by(ctx: Any, names: list[str]) -> list[str]:
    """The columns of the dashboard's global filters that filter any of the nodes ``names``."""
    try:
        columns = [f["column"] for f in ctx.ops.filters() if f.get("column")]
    except Exception:
        return []
    filtered = []
    for column in columns:
        try:
            applies, _ = ctx.ops.filter_reach(column)
        except Exception:
            continue
        if any(name in applies for name in names):
            filtered.append(column)
    return filtered


def _filter_note(columns: list[str]) -> list[str]:
    if not columns:
        return []
    many = len(columns) > 1
    return [f"The dashboard's global filter{'s' * many} on {', '.join(columns)} {'are' if many else 'is'} left "
            f"out; add {'them' if many else 'it'} as dimensions to filter by."]


# Why a SELECT with each clause does not map to a structured metric; one with any clause
# but its columns, FROM and GROUP BY does not map either.
_UNSTRUCTURED = {
    "with": "it uses a WITH clause", "with_": "it uses a WITH clause", "joins": "it joins tables",
    "where": "it filters rows with WHERE", "having": "it filters groups with HAVING",
    "qualify": "it filters rows with QUALIFY", "order": "it sorts its rows", "limit": "it limits its rows",
    "offset": "it skips rows with OFFSET", "distinct": "it selects DISTINCT rows",
}
_STRUCTURED_ARGS = frozenset({"expressions", "from", "from_", "group"})


def structured_form(
    sql: str, dialect: str | None = None, tables: Sequence[str] | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """
    ``sql`` as the table, measures and dimensions of a structured metric,
    or None and why it does not map: only ``SELECT <columns>, <aggregates>
    FROM <table> GROUP BY <columns>`` does, each aggregate named and each
    column one of the table's. The table is the one of ``tables``, the
    source's, with the same catalog, schema and name; without ``tables``
    it is the name as written, with its schema.
    """
    try:
        parsed = sqlglot.parse_one(sql, read=dialect)
    except sqlglot.errors.SqlglotError:
        return None, "the query does not parse"
    if not isinstance(parsed, exp.Select):
        return None, "it is not one SELECT"
    for key, why in _UNSTRUCTURED.items():
        if parsed.args.get(key):
            return None, why
    if other := next((key for key, value in parsed.args.items() if value and key not in _STRUCTURED_ARGS), None):
        return None, f"it uses {other.rstrip('_').upper()}"
    source = parsed.args.get("from_") or parsed.args.get("from")
    if source is None or not isinstance(source.this, exp.Table) or not isinstance(source.this.this, exp.Identifier):
        return None, "it reads a subquery rather than a table"
    if any(value for key, value in source.this.args.items() if key not in ("this", "db", "catalog", "alias")):
        return None, f"it reads {source.this.sql(dialect=dialect)} rather than a plain table"
    if (alias := source.this.args.get("alias")) is not None and alias.columns:
        return None, "it renames the columns of its table"
    if written_name(source.this) is None:
        return None, "its table's name has a dot in it, which a metric's table cannot tell from a schema"
    group = parsed.args.get("group")
    if group is not None and any(value for key, value in group.args.items() if key != "expressions"):
        return None, "it groups by ROLLUP, CUBE or GROUPING SETS"
    owner = source.this.alias_or_name.lower()
    keys = {k.name for k in (group.expressions if group is not None else []) if _table_column(k, owner)}
    if group is not None and len(keys) != len(group.expressions):
        return None, "it groups by an expression or a path into a column"
    measures: dict[str, Any] = {}
    dimensions: dict[str, Any] = {}
    for item in parsed.expressions:
        inner = item.this if isinstance(item, exp.Alias) else item
        name = item.alias_or_name
        if _table_column(inner, owner) and inner.name in keys:
            if not _NAME.fullmatch(name):
                return None, f"column {name!r} is not a plain name"
            dimensions[name] = inner.name if name == inner.name else {"column": inner.name}
            continue
        if inner.find(exp.AggFunc) is None or inner.find(exp.Window) is not None:
            return None, f"{item.sql(dialect=dialect)} is neither a grouped column nor an aggregate"
        if not isinstance(item, exp.Alias) or not _NAME.fullmatch(name):
            return None, f"the aggregate {inner.sql(dialect=dialect)} has no plain name; give it one with AS"
        expr = inner.sql(dialect=dialect)
        try:
            check_expression(expr, aggregate=True, dialect=dialect)
        except ValueError as exc:
            return None, f"measure {name!r} {exc}"
        measures[name] = expr
    if not measures:
        return None, "it computes no aggregate"
    if set(keys) - {d if isinstance(d, str) else d["column"] for d in dimensions.values()}:
        return None, "it groups by a column it does not select"
    table = _metric_table(source.this, dialect, tables)
    if table is None:
        written = source.this.sql(dialect=dialect)
        if tables is not None:
            return None, f"the source lists no table that is exactly {written}, so a metric's table cannot read the same table"
        return None, f"a metric's table cannot name {written} so that it reads the same table"
    return {"table": table, "measures": measures, **({"dimensions": dimensions} if dimensions else {})}, None


def _table_column(node: exp.Expression, owner: str) -> bool:
    """
    Whether ``node`` names a column of the table read as ``owner``: bare,
    or qualified by ``owner`` alone. ``payload.id`` or ``main.sales.id``
    may be a path into a struct column, which a dimension cannot keep.
    """
    return (
        isinstance(node, exp.Column) and isinstance(node.this, exp.Identifier)
        and not node.args.get("db") and not node.args.get("catalog") and node.table.lower() in ("", owner)
    )


def _read_as(table: exp.Table, dialect: str | None) -> tuple[str, str, str]:
    """
    The catalog, schema and name ``table`` reads in ``dialect``, each slot
    in its place and empty where left out. BigQuery's table names are case
    sensitive, though SQLGlot folds an unqualified one as it would a CTE's,
    so they are kept as written there.
    """
    table = exp.Table(**{k: table.args[k].copy() for k in ("this", "db", "catalog") if table.args.get(k)})
    if not isinstance(Dialect.get_or_raise(dialect), BigQuery):
        table = normalize_identifiers(table, dialect=dialect)
    return table.catalog, table.db, table.name


def _metric_table(table: exp.Table, dialect: str | None, tables: Sequence[str] | None) -> str | None:
    """
    The name a structured metric gives the table ``table`` reads, which
    ``table_sql`` reads it by: the one of ``tables``, when given, with the
    same catalog, schema and name in ``dialect``, slot for slot, else the
    name as written when ``table_sql`` reads it back the same. None when
    that cannot be told, e.g. no listed table or two match, or the schema
    is left out between a catalog and a name, as in Snowflake's
    ``ANALYTICS..ORDERS``. A listed ``sales`` never stands in for
    ``main.sales``, which a temporary table of that name may shadow.
    """
    key = _read_as(table, dialect)
    if tables is not None:
        listed = [t for t in tables if _read_as(listed_table(t), dialect) == key]
        return listed[0] if len(listed) == 1 else None
    written = [table.catalog, table.db, table.name]
    for parts in (written, list(key)):
        name = ".".join(dropwhile(lambda part: not part, parts))
        if _read_as(listed_table(name), dialect) == key:
            return name
    return None


def _slug(text: str) -> str:
    slug = re.sub(r"\W+", "_", str(text)).strip("_").lower()
    if not slug or not _NAME.fullmatch(slug):
        slug = f"metric_{slug}" if slug else "metric"
    return slug[:64]


def _title(ctx: Any, name: str) -> str:
    config = ctx.config(name)
    for key in ("label", "title"):
        if isinstance(config.get(key), str) and config[key].strip():
            return config[key]
    return name


def current_value(ctx: Any, name: str | None = None) -> Any:
    """What a node shows now: a KPI's number, a SQL node's one value, or its rows."""
    from .nodes import single_number

    name = name or ctx.node
    component = ctx.component(name)
    if component == KPI_ID:
        return ctx.input_value("value", name)
    if component == SQL_ID:
        data = _output(ctx, f"{name}.data")
        if isinstance(data, pd.DataFrame):
            try:
                return single_number(data)
            except ValueError:
                return data
        return None
    pipeline = _output(ctx, f"{name}.result")
    data = getattr(pipeline, "data", None)
    return data if isinstance(data, pd.DataFrame) else None


def derive_draft(ctx: Any) -> MetricDraft:
    """
    A metric definition derived from the query behind the context's node,
    see the module docstring. Raises ``ValueError`` when there is no query
    to derive one from.
    """
    from .nodes import lookup_source

    found = query_node(ctx)
    if found is None:
        raise ValueError("Its numbers do not come from a Lumen SQL or aggregate node.")
    node, column = found
    notes: list[str] = []
    definition: dict[str, Any]
    dimensions: list[str] = []
    structured = False
    upstream = None
    if ctx.component(node) == SQL_ID:
        try:
            root, statement = _statement(ctx, node)
        except ValueError as exc:
            raise ValueError(f"Its SQL node cannot be saved as a metric: {exc}.") from None
        ref = _ref_of(root, ctx.context)
        if ref is None:
            raise ValueError("Its SQL node reads no source the app serves.")
        shape, why = structured_form(statement, _dialect(root), root.get_tables())
        if shape is not None:
            definition, structured = {"source": ref, **shape}, True
            dimensions = list(shape.get("dimensions", {}))
        else:
            definition = {"source": ref, "sql": statement}
            notes.append(f"The query does not map to measures and dimensions: {why}. It is kept as a SQL "
                         "metric; adjust its query here, e.g. to count each entity once.")
    else:
        config = ctx.config(node)
        upstream = next((_node(e["from"]) for e in ctx.inputs(node) if _port(e["to"]) == "pipeline"), None)
        if upstream is None:
            raise ValueError("Its aggregate node has no input.")
        try:
            ref, table, sql, notes = _base(ctx, upstream)
        except ValueError as exc:
            raise ValueError(f"Its aggregate node cannot be saved as a metric: {exc}.") from None
        method, by, columns = config.get("method") or "sum", list(config.get("by") or []), list(config.get("columns") or [])
        dimensions = by
        # Written in the source's dialect, which the metric is read in.
        dialect = _dialect(lookup_source(ref, ctx.context))
        if table is not None:
            measures = {
                c: "COUNT(*)" if not columns else exp.func(METHODS[method], exp.column(c, quoted=True)).sql(dialect)
                for c in columns or [COUNT_COLUMN]
            }
            definition = {"source": ref, "table": table, "measures": measures}
            if by:
                definition["dimensions"] = {d: d for d in by}
            structured = True
        else:
            aggregate = SQLAggregate(by=by, columns=columns, method=method, read=dialect, write=dialect)
            definition = {"source": ref, "sql": aggregate.apply(sql)}
            notes.append("It aggregates the result of a SQL node, so it is kept as a SQL metric over that query.")
    filtered = [node, *([upstream] if upstream else [])]
    notes += _filter_note(_filtered_by(ctx, filtered))
    if structured and column is None and len(definition.get("measures", {})) == 1:
        column = next(iter(definition["measures"]))
    return MetricDraft(
        name=_slug(_title(ctx, ctx.node)), definition=definition, node=node, target=ctx.node,
        measure=column, dimensions=dimensions, structured=structured, notes=notes, current=current_value(ctx),
    )


# ---------------------------------------------------------------------------
# Previewing and saving

@dataclass
class MetricPreview:
    """What a metric definition gives: its rows, the column compared, the SQL it runs, or what is wrong."""

    sql: str = ""
    data: pd.DataFrame | None = None
    column: str | None = None
    value: Any = None
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems and self.data is not None


def scrub(text: str) -> str:
    """``text`` without the user and password a connection URI in it may carry."""
    return _USERINFO.sub(r"\1***@", str(text))


def check_definition(name: str, definition: Mapping[str, Any], context: Mapping[str, Any]) -> MetricSet:
    """
    The metric ``name`` of ``definition`` read and checked as the
    ``metrics:`` section reads and checks the project file's, against the
    sources of ``context``. Raises ``ProjectError`` with every problem.
    """
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ProjectError([_problem(f"The metric's name {name!r} must be letters, digits and underscores.")])
    text = yaml.safe_dump({SECTION: {name: dict(definition)}}, sort_keys=False)
    project = parse_project(text, context=context)
    metrics = read_metrics(project)
    if name not in metrics:
        # A metric over a source the app does not serve is left out with a warning.
        warnings = "; ".join(str(w) for w in project.warnings) or f"The metric {name!r} was left out."
        raise ProjectError([_problem(warnings)])
    return metrics


def _problem(message: str) -> Any:
    from .project import Problem

    return Problem(message)


def preview_metric(name: str, definition: Mapping[str, Any], context: Mapping[str, Any],
                   measure: str | None = None, dimensions: list[str] | None = None) -> MetricPreview:
    """
    What the metric ``name`` of ``definition`` gives for ``measure`` (all
    measures when None) grouped by ``dimensions``, the SQL it runs and,
    for one row, the number to compare: one query, after the checks a save
    makes short of asking the engine to plan it (see
    ``metrics_edit.preview_metric``). A problem is reported, never raised.
    """
    from . import metrics_edit
    from .nodes import NODE_TIMEOUT, lookup_source

    if (problem := metrics_edit.name_problem(name)) is not None:
        return MetricPreview(problems=[problem.message])
    query = Query(measures=[measure] if measure else [], dimensions=list(dimensions or []))
    problems, results = metrics_edit.preview_metric(
        Project(None, {}, {}, context), name, dict(definition), limit=PREVIEW_ROWS, timeout=NODE_TIMEOUT,
        query=query,
    )
    if problems:
        return MetricPreview(problems=[p.message for p in problems])
    result = results[0]
    if result.error:
        return MetricPreview(problems=[scrub(result.error)])
    dialect = _dialect(lookup_source(definition.get("source"), context))
    try:
        sql = sqlglot.transpile(result.statement, read=dialect, write=dialect, pretty=True)[0]
    except sqlglot.errors.SqlglotError:
        sql = result.statement
    data = result.frame
    numeric = [c for c in data.columns if pd.api.types.is_numeric_dtype(data[c])]
    column = measure if measure in data.columns else numeric[0] if len(numeric) == 1 else None
    value = _value(data[column].iloc[-1]) if column is not None and len(data) == 1 else None
    return MetricPreview(sql=sql, data=data, column=column, value=value)


def _value(value: Any) -> Any:
    if pd.isna(value):
        return None
    return value.item() if hasattr(value, "item") else value


def agree(current: Any, metric: Any) -> bool | None:
    """Whether two numbers agree to about six significant digits; None if either is not a number."""
    numbers = (int, float)
    if any(not isinstance(value, numbers) or isinstance(value, bool) for value in (current, metric)):
        return None
    scale = max(abs(current), abs(metric), 1e-12)
    return abs(current - metric) / scale < 1e-6


def project_of(ctx: Any) -> Project | None:
    """The project file metrics are saved to: the app's, or the one the app's metrics are read from."""
    project = ctx.project or getattr(ctx.context.get(METRICS_KEY), "project", None)
    return project if isinstance(project, Project) and project.path is not None else None


class _Admin:
    """The admin check ``metrics_edit.save_metric`` asks before writing, answered by the node action's context."""

    def __init__(self, ctx: Any):
        from .access import session_identity

        self._ctx = ctx
        # The person saving, so the save is attributed to them and an access: rule cannot lock them out.
        self.identity = session_identity(dict(ctx.context))

    def still_admin(self) -> bool:
        return self._ctx.is_admin()


def save_metric(ctx: Any, name: str, definition: Mapping[str, Any]) -> None:
    """
    Write the metric ``name`` of ``definition`` to the project file, as the
    Metrics view saves one (``metrics_edit.save_metric``): under
    the project file's lock, keeping every other metric as the file has it
    now, checked against the sources before the file is written atomically,
    and only for someone still admin. Its SQL is written as a block.

    Raises
    ------
    PermissionError
        Unless the person is still an admin of the project.
    ValueError
        Without a project file.
    ProjectError
        With the problems that stopped it, e.g. a taken name or a column the table lacks.
    """
    from . import metrics_edit

    project = project_of(ctx)
    if project is None:
        raise ValueError("The app has no project file to save metrics to.")
    problems = metrics_edit.save_metric(project, name, metrics_edit.literal_blocks(dict(definition)), app=_Admin(ctx))
    if problems and problems[0].message == metrics_edit.NOT_ADMIN:
        raise PermissionError("Only an admin of the project may save a metric.")
    if problems:
        raise ProjectError(problems)


# ---------------------------------------------------------------------------
# Pointing the node at the metric

def _free_name(ctx: Any, stem: str) -> str:
    taken = set(ctx.nodes())
    name, n = stem[:60], 2
    while name in taken:
        name, n = f"{stem[:56]}_{n}", n + 1
    return name


def _metric_config(metric: Any, draft: MetricDraft, column: str | None) -> dict[str, Any]:
    config: dict[str, Any] = {"metric": metric.name}
    if metric.form == "structured":
        config["measures"] = [column] if column in metric.measures else list(metric.measures)
        config["dimensions"] = [d for d in draft.dimensions if d in metric.dimensions]
    return config


def _reading(transform: list[dict[str, Any]] | None, column: str | None) -> list[dict[str, Any]] | None:
    """An edge's transform with the column it picks renamed to the metric's ``column``."""
    if column is None:
        return transform
    steps = [dict(step) for step in transform or []]
    picked = next((s for s in steps if s.get("op") == "column"), None)
    if picked is None:
        return [{"op": "column", "column": column}, {"op": "aggregate", "how": "last"}, *steps]
    picked["column"] = column
    return steps


def _chain(ctx: Any, target: str, node: str) -> list[str]:
    """The nodes from ``target``'s inputs up to ``node``, nearest first: the helpers a KPI's number goes through."""
    chain, frontier = [], [_node(e["from"]) for e in ctx.inputs(target)]
    for _ in range(DEPTH):
        nxt = []
        for upstream in frontier:
            if upstream == node:
                chain.append(upstream)
            elif ctx.component(upstream) == DATA_ID and (query_node(ctx, upstream) or (None,))[0] == node:
                chain.append(upstream)
                nxt += [_node(e["from"]) for e in ctx.inputs(upstream)]
        frontier = nxt
    return chain


def point_at_metric(ctx: Any, draft: MetricDraft, metric_name: str, column: str | None = None) -> str:
    """
    Replace the query ``draft`` was derived from by a ``Lumen/metric``
    node of ``metric_name`` and return its name. The node nearest the
    target on the way to the query (the query itself, or the data node a
    KPI reads) is replaced, wired to everything it fed, in its tile slot; a
    KPI then reads the metric's ``column``. The helper nodes left reading
    nothing are removed. One step of the edit history, which one undo
    reverts; the metric stays saved.

    Raises ``ValueError`` when the metric is unknown or a node reads the
    SQL node as a source, which a metric node is not.
    """
    from .nodes import SOURCE_TYPE, host_metrics

    metric = host_metrics(ctx.context).get(metric_name)
    if metric is None:
        raise ValueError(f"No metric {metric_name!r}.")
    chain = [draft.node] if draft.target == draft.node else _chain(ctx, draft.target, draft.node)
    if not chain:
        raise ValueError(f"{draft.target!r} no longer reads {draft.node!r}.")

    def rewire(edge: dict[str, Any]) -> tuple[str, list[dict[str, Any]] | None]:
        takes = _input_type(ctx, edge["to"])
        if ctx.component(_node(edge["from"])) == SQL_ID and _is_type(takes, SOURCE_TYPE):
            raise ValueError(f"{_node(edge['to'])!r} reads the SQL node as a source, which a metric node is not.")
        if _is_type(takes, "Number") or _column_of(edge["transform"]) is not None:
            return "result", _reading(edge["transform"], column)
        return "result", edge["transform"]

    with ctx.edit():
        name = ctx.replace_node(chain[0], METRIC_ID, _metric_config(metric, draft, column),
                                new_name=_free_name(ctx, f"{metric_name}_metric"), rewire=rewire)
        for helper in chain[1:]:
            if helper in ctx.nodes() and not ctx.outputs(helper) and ctx.tile(helper) is None:
                ctx.ops.remove_node(helper)
    return name


# ---------------------------------------------------------------------------
# The node action and its dialog

def can_save_from(ctx: Any) -> bool:
    """Whether "Save as metric…" applies to a node: its numbers come from a SQL or aggregate node."""
    return project_of(ctx) is not None and query_node(ctx) is not None


def _shown(value: Any) -> str:
    if value is None:
        return "nothing yet"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        if abs(value) >= 1e15 or (value and abs(value) < 1e-3):
            return f"{value:.6g}"
        return f"{value:,.2f}".rstrip("0").rstrip(".")
    if isinstance(value, pd.DataFrame):
        return f"{len(value):,} row{'s' * (len(value) != 1)}"
    return str(value)


class SaveMetricDialog(Viewer):
    """The dialog of "Save as metric…": the definition, the two numbers compared, the SQL and Save."""

    metric_name = param.String(default="", doc="The new metric's name.")

    description = param.String(default="", doc="What the metric measures, shown on its label.")

    definition = param.String(default="", doc="The metric's definition as YAML, without its description.")

    def __init__(self, ctx: Any, draft: MetricDraft, **params):
        definition = dict(draft.definition)
        super().__init__(metric_name=draft.name, description=definition.pop("description", ""),
                         definition=yaml.safe_dump(definition, sort_keys=False), **params)
        self.ctx, self.draft = ctx, draft
        self.preview: MetricPreview | None = None
        self.saved: str | None = None
        # Counts the previews and saves started, so only the latest one shows its outcome.
        self._runs = 0
        self._name = pn.ui.TextInput.from_param(
            self.param.metric_name, label="Name", sizing_mode="stretch_width", css_classes=["lumen-save-metric-name"])
        self._description = pn.ui.TextInput.from_param(
            self.param.description, label="Description", placeholder="What it measures, e.g. capacity counted once per project",
            sizing_mode="stretch_width")
        self._code = pn.ui.CodeEditor.from_param(
            self.param.definition, language="yaml", height=170, sizing_mode="stretch_width",
            theme="github_dark" if _dark() else "github_light_default",
        )
        self._notes = pn.ui.Alert(
            object=_literal(" ".join(draft.notes)), severity="info", visible=bool(draft.notes), sizing_mode="stretch_width",
            css_classes=["lumen-save-metric-notes"],
        )
        self._now = _stat("The node shows now", _shown(draft.current), "lumen-save-metric-now")
        self._metric = _stat("The metric gives", "…", "lumen-save-metric-value")
        self._verdict = pn.ui.Typography("", variant="body2", margin=(4, 0), css_classes=["lumen-save-metric-verdict"])
        self._sql = pn.ui.CodeEditor(
            value="", language="sql", readonly=True, height=150, sizing_mode="stretch_width",
            theme="github_dark" if _dark() else "github_light_default",
        )
        self._rows = pn.ui.DataFrame(None, max_rows=PREVIEW_ROWS, visible=False, sizing_mode="stretch_width")
        self._message = pn.ui.Alert(object="", severity="error", visible=False, sizing_mode="stretch_width",
                                   css_classes=["lumen-save-metric-message"])
        self._preview_button = pn.ui.Button(label="Preview", icon="play_arrow", variant="outlined",
                                           css_classes=["lumen-save-metric-preview"])
        self._save = pn.ui.Button(label="Save metric", icon="save", variant="contained", disabled=True,
                                 css_classes=["lumen-save-metric-save"])
        self._point = pn.ui.Button(label="Point the node at it", icon="swap_horiz", variant="contained",
                                  visible=False, css_classes=["lumen-save-metric-point"])
        self._close = pn.ui.Button(label="Cancel", variant="text", css_classes=["lumen-save-metric-close"])
        self._preview_button.on_click(lambda _event: self.run_preview())
        self._save.on_click(lambda _event: self.save())
        self._point.on_click(lambda _event: self.point())
        self._close.on_click(lambda _event: self.close())
        self.param.watch(lambda _event: self._stale(), ["metric_name", "definition"])
        self._layout = pn.ui.Column(
            self._name, self._description, self._notes,
            pn.ui.Typography("Definition", variant="subtitle2", margin=(8, 0, 0, 0)), self._code,
            pn.ui.Row(self._now, self._metric, sizing_mode="stretch_width"), self._verdict, self._rows,
            pn.ui.Typography("SQL the metric runs", variant="subtitle2", margin=(8, 0, 0, 0)), self._sql,
            self._message,
            pn.ui.Row(self._preview_button, pn.ui.HSpacer(), self._close, self._save, self._point, sizing_mode="stretch_width"),
            sizing_mode="stretch_width", css_classes=["lumen-save-metric"], min_width=520,
        )
        self.run_preview()

    def _definition(self) -> dict[str, Any]:
        from .metrics_admin import _yaml_refusal

        if (refusal := _yaml_refusal(self.definition)) is not None:
            raise ValueError(refusal)
        try:
            value = yaml.safe_load(self.definition) or {}
        except yaml.YAMLError as exc:
            raise ValueError(f"The definition is not YAML: {str(exc).splitlines()[0]}") from None
        if not isinstance(value, dict):
            raise ValueError("The definition must be a mapping, e.g. source, table and measures.")
        if self.description.strip():
            value = {"description": self.description.strip(), **value}
        return value

    def _stale(self):
        # A preview still running shows the definition as it was, so it is dropped.
        self._runs += 1
        self._save.disabled = True
        self._metric[1].object = "…"
        self._verdict.object = "Preview the changed definition before saving."

    def run_preview(self) -> MetricPreview | None:
        """
        Preview the definition off the event loop and show it; returns the
        preview once shown, at once outside a served session.
        """
        from .nodes import in_background

        self._message.visible = False
        if not self.ctx.is_admin():
            message = "Only an admin of the project may preview a metric."
            self._fail(message)
            return MetricPreview(problems=[message])
        try:
            definition = self._definition()
        except ValueError as exc:
            self._fail(str(exc))
            return MetricPreview(problems=[str(exc)])
        name, context, run = self.metric_name, self.ctx.context, self._runs + 1
        self._runs = run
        result: list[MetricPreview] = []
        self._preview_button.loading = True

        def work():
            result.append(preview_metric(name, definition, context, self.draft.measure, self.draft.dimensions))

        def done():
            self._preview_button.loading = False
            if run != self._runs:
                return
            self._show(result[0] if result else MetricPreview(problems=["The preview did not finish."]))

        in_background(work, done)
        return self.preview if result and run == self._runs else None

    def _show(self, preview: MetricPreview) -> None:
        self.preview = preview
        if not preview.ok:
            self._fail(" ".join(preview.problems))
            return preview
        self._sql.value = preview.sql
        multi = preview.value is None and preview.data is not None
        self._rows.param.update(object=preview.data.head(PREVIEW_ROWS) if multi else None, visible=multi)
        self._metric[1].object = _literal(_shown(preview.value if not multi else preview.data))
        same = agree(self.draft.current, preview.value)
        self._verdict.object = (
            "They agree." if same else
            "They differ: check the definition counts what the node should show." if same is False else
            "Compare the rows below with the node."
        )
        self._save.disabled = False

    def _fail(self, message: str):
        self._message.param.update(object=_literal(message), severity="error", visible=True)
        self._save.disabled = True
        self._metric[1].object = "-"
        self._verdict.object = ""

    def save(self) -> bool | None:
        """
        Save the definition off the event loop and show the outcome; returns
        whether it was saved once shown, at once outside a served session.
        """
        from .nodes import in_background

        try:
            definition = self._definition()
        except ValueError as exc:
            self._fail(scrub(exc))
            return False
        name = self.metric_name
        outcome: list[str | None] = []
        self._save.loading = True

        def work():
            try:
                save_metric(self.ctx, name, definition)
            except PermissionError as exc:
                outcome.append(str(exc))
            except ProjectError as exc:
                outcome.append(" ".join(scrub(getattr(p, "message", p)) for p in exc.problems))
            except ValueError as exc:
                outcome.append(scrub(exc))
            else:
                outcome.append(None)

        def done():
            self._save.loading = False
            if not outcome:
                self._fail("The metric was not saved.")
            elif outcome[0] is not None:
                self._fail(outcome[0])
            else:
                self._saved(name)

        in_background(work, done)
        return (outcome[0] is None) if outcome else None

    def _saved(self, name: str) -> None:
        self.saved = name
        self._message.param.update(
            object=_literal(f"Saved the metric {name} to the project file."), severity="success",
            visible=True)
        self._save.visible = False
        self._preview_button.visible = False
        self._close.label = "Done"
        self._point.visible = self.ctx.mode == "edit"

    def point(self) -> str | None:
        if self.saved is None:
            return None
        column = self.preview.column if self.preview is not None else self.draft.measure
        try:
            name = point_at_metric(self.ctx, self.draft, self.saved, column)
        except Exception as exc:
            self._fail(scrub(exc))
            return None
        self.close()
        self.ctx.notify("success", (
            f"{self.draft.target} now reads the metric {self.saved}. Undo points it back as before; "
            f"the metric {self.saved} stays saved in {metrics_page()}."
        ))
        return name

    def close(self):
        self.ctx.close_dialog()

    def __panel__(self):
        return self._layout


def _stat(label: str, value: str, css: str):
    return pn.ui.Column(
        pn.ui.Typography(_literal(label), variant="caption", margin=0, sx={"color": "text.secondary"}),
        pn.ui.Typography(_literal(value), variant="h5", margin=0),
        margin=(8, 24, 0, 0), css_classes=[css],
    )


def _literal(text: str) -> str:
    """``text`` shown as it is by a Markdown pane or an alert, whatever a metric's name or an error holds."""
    from panel_flowdash.ui import escape_markdown

    return escape_markdown(text)


def _dark() -> bool:
    try:
        return pn.config.theme == "dark"
    except Exception:
        return False


def open_save_dialog(ctx: Any) -> SaveMetricDialog | None:
    """Open "Save as metric…" for the context's node, or say why its query cannot be saved."""
    try:
        draft = derive_draft(ctx)
    except ValueError as exc:
        ctx.notify("error", f"Cannot save this as a metric: {exc}")
        return None
    dialog = SaveMetricDialog(ctx, draft)
    ctx.open_dialog("Save as metric", dialog, width="md")
    return dialog


def register_action() -> None:
    """Offer "Save as metric…" in FlowDash's node menus, to admins only, in edit mode."""
    register_node_action(NodeAction(
        ACTION_KEY, "Save as metric…", run=open_save_dialog, applies=can_save_from, icon="functions",
        admin_only=True,
    ))
