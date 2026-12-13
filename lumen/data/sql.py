"""
Model-free helpers for running model-written SQL against Lumen sources:
read-only validation, bounded exploration queries, distinct-value listings
and the compact text previews a language model reads back.
"""
import asyncio
import math
import re
import typing as t
import weakref

from dataclasses import dataclass

import narwhals.stable.v2 as nw
import pandas as pd
import sqlglot

from sqlglot import exp
from sqlglot.dialects.tsql import TSQL
from sqlglot.lineage import Node, lineage

from ..config import SOURCE_TABLE_SEPARATOR
from ..sources.base import BaseSQLSource
from ..transforms.sql import SQLLimit
from ..util import as_narwhals, as_pandas, is_lazyframe
from .catalog import Metaset, resolve_table_slug
from .sharing import (
    MASK, looks_like_pii, masked, shares_values, sharing,
)
from .sql_review import in_memory_schemas
from .stats import get_stats_store
from .utils import (
    clean_sql, format_error, format_unknown_name, model_error,
    normalize_object_dtypes, truncate_to_tokens,
)

if t.TYPE_CHECKING:
    from narwhals.stable.v2.typing import Frame, IntoFrame

# Rows/columns shown by format_exploration_result. Exploration reveals a frame's
# shape, dtypes and value domains; a handful of rows does that, and the previous
# 50-row aligned dump cost ~3.4k tokens for a 53x7 frame — 8x this one.
EXPLORATION_PREVIEW_ROWS = 5
EXPLORATION_PREVIEW_COLS = 25
EXPLORATION_MAX_TOKENS = 1200
EXPLORATION_MAX_ROWS = 1000
DISTINCT_VALUES_LIMIT = 50
# Schema YAML is dense (nested keys, enum lists) and tokenizes near 2.5
# chars/token, so the previous 12k-character cap admitted ~4.5k tokens.
SCHEMA_MAX_TOKENS = 3000
# Tables the data summary lists by name only, after the described ones. The
# catalog browsing tool is only worth offering when the catalog exceeds both.
PROMPT_OTHER_TABLES = 25


def validate_read_only_sql(sql_query: str, dialect: str) -> None:
    # A comment after the final ";" parses as an empty Semicolon statement.
    statements = [
        statement for statement in sqlglot.parse(sql_query, read=None if dialect == "any" else dialect)
        if statement is not None and not isinstance(statement, sqlglot.exp.Semicolon)
    ]
    # DuckDB's top-level PIVOT/UNPIVOT parses as a Pivot rather than a Query.
    if len(statements) != 1 or not isinstance(statements[0], (sqlglot.exp.Query, sqlglot.exp.Pivot)) or any(
        statements[0].find(kind) for kind in (
            sqlglot.exp.Insert, sqlglot.exp.Update, sqlglot.exp.Delete,
            sqlglot.exp.Create, sqlglot.exp.Drop, sqlglot.exp.Command, sqlglot.exp.Into,
        )
    ):
        raise ValueError("Only one read-only SELECT query is allowed.")


def _with_of(query: sqlglot.exp.Expression) -> sqlglot.exp.With | None:
    return next((arg for arg in query.iter_expressions() if isinstance(arg, sqlglot.exp.With)), None)


def _binding(table: sqlglot.exp.Table) -> sqlglot.exp.CTE | None:
    """The CTE that ``table`` reads, following SQL's scoping: a CTE sees the ones before it, a recursive one itself too."""
    name = table.name.lower()
    child, node = table, table.parent
    while node is not None:
        if isinstance(node, sqlglot.exp.With):
            index = node.expressions.index(child)
            visible = node.expressions[:index + 1] if node.args.get("recursive") else node.expressions[:index]
            if cte := next((c for c in visible if c.alias_or_name.lower() == name), None):
                return cte
            # The query owning the WITH clause is skipped: its body's scope does not reach into the clause.
            child, node = node.parent, node.parent.parent if node.parent is not None else None
            continue
        if (with_ := _with_of(node)) is not None and child is not with_:
            if cte := next((c for c in with_.expressions if c.alias_or_name.lower() == name), None):
                return cte
        child, node = node, node.parent
    return None


def _table_refs(tree: sqlglot.exp.Expression) -> list[tuple[sqlglot.exp.Table, sqlglot.exp.CTE | None]]:
    """Each unqualified table name ``tree`` reads, with the CTE it is bound to, if any."""
    return [
        (table, _binding(table)) for table in tree.find_all(sqlglot.exp.Table)
        if isinstance(table.this, sqlglot.exp.Identifier) and not table.args.get("db") and not table.args.get("catalog")
    ]


def _rename_ref(table: sqlglot.exp.Table, name: sqlglot.exp.Identifier) -> None:
    if table.name == name.name and bool(table.this.quoted) == bool(name.quoted):
        return
    if not table.alias:
        # Columns qualified with the old name keep resolving.
        table.set("alias", sqlglot.exp.TableAlias(this=table.this.copy()))
    table.set("this", name.copy())


def _legal_order(query: sqlglot.exp.Expression, dialect: str | None) -> None:
    """
    Make the ORDER BY of a query that will be a CTE legal on SQL Server,
    which refuses one there unless TOP, OFFSET or FETCH depends on it, by
    adding ``OFFSET 0 ROWS``. The ORDER BY itself is kept everywhere, since
    DISTINCT ON, QUALIFY and order-sensitive aggregates can depend on it.
    """
    if dialect is None or not query.args.get("order"):
        return
    # SQL Server sources may name the dialect 'mssql', an alias Lumen registers for T-SQL.
    try:
        sql_server = isinstance(sqlglot.Dialect.get_or_raise(dialect), TSQL)
    except ValueError:
        sql_server = False
    if not sql_server:
        return
    if not any(query.args.get(key) for key in ("limit", "offset", "fetch")):
        query.set("offset", sqlglot.exp.Offset(expression=sqlglot.exp.Literal.number(0)))


def _unique(name: str, taken: set[str]) -> str:
    candidate, n = name, 1
    while candidate.lower() in taken:
        candidate, n = f"{name}_{n}", n + 1
    taken.add(candidate.lower())
    return candidate


def inline_tables(sql: str, tables: t.Mapping[str, str], dialect: str | None = None, *, pretty: bool = False) -> str:
    """
    Rewrite ``sql`` into one self-contained statement by defining each table
    of ``tables`` it reads, directly or through another of them, as a CTE.

    ``tables`` maps a table name to the query that defines it, which may
    read other tables of ``tables``. The CTEs come in dependency order,
    before the query's own. A definition's own WITH clause is hoisted into
    the statement's, since not every engine accepts a WITH inside a CTE.
    Names that would collide, with the query's own CTEs, another
    definition's CTEs or a table the statement reads, are renamed, and a
    renamed table keeps its old name as its alias. A name bound to a CTE
    of the query, or qualified with a schema, is never inlined, and a
    definition that reads its own name reads the table of that name. A
    CTE's alias is quoted when any reference to it is. On SQL Server, a
    CTE's ORDER BY without TOP or OFFSET gets ``OFFSET 0 ROWS``, which makes
    it legal there. A CTE keeps no row order, so order the query itself.

    Returns ``sql`` unchanged when it reads none of ``tables``; raises
    ``ValueError`` when the definitions read each other in a cycle.
    """
    read = None if dialect in (None, "any") else dialect
    definitions = {name.lower(): (name, text) for name, text in tables.items()}

    def parse(text: str) -> sqlglot.exp.Expression:
        tree = sqlglot.parse_one(text, read=read)
        if not isinstance(tree, sqlglot.exp.Query):
            # DuckDB's top-level PIVOT takes no WITH clause; as a subquery it can follow one.
            tree = sqlglot.select("*").from_(exp.Subquery(this=tree))
        return tree

    # References in a definition to its own name, which read the table of that name.
    base_refs: set[int] = set()

    def inlined(table, cte) -> bool:
        return cte is None and table.name.lower() in definitions and id(table) not in base_refs

    query = parse(sql)
    query_refs = _table_refs(query)
    if not any(inlined(table, cte) for table, cte in query_refs):
        return sql

    trees: dict[str, sqlglot.exp.Expression] = {}
    refs: dict[str, list] = {}
    order: list[str] = []
    active: list[str] = []

    def visit(key: str) -> None:
        if key in trees:
            if key in active:
                cycle = [definitions[k][0] for k in active[active.index(key):] + [key]]
                raise ValueError(f"The tables read each other in a cycle: {' -> '.join(cycle)}.")
            return
        active.append(key)
        trees[key] = parse(definitions[key][1])
        refs[key] = _table_refs(trees[key])
        base_refs.update(id(table) for table, cte in refs[key] if cte is None and table.name.lower() == key)
        for table, cte in refs[key]:
            if inlined(table, cte):
                visit(table.name.lower())
        active.pop()
        order.append(key)

    for table, cte in query_refs:
        if inlined(table, cte):
            visit(table.name.lower())

    own = _with_of(query)
    taken = {cte.alias_or_name.lower() for cte in (own.expressions if own else [])}
    taken |= {
        table.name.lower()
        for found in [query_refs, *refs.values()] for table, cte in found
        if cte is None and not inlined(table, cte)
    }
    quoted = {
        table.name.lower()
        for found in [query_refs, *refs.values()] for table, cte in found
        if inlined(table, cte) and table.this.quoted
    }
    names = {
        key: sqlglot.exp.to_identifier(_unique(definitions[key][0], taken), quoted=key in quoted or None)
        for key in order
    }

    ctes, recursive = [], bool(own and own.args.get("recursive"))
    for key in order:
        tree, with_ = trees[key], _with_of(trees[key])
        hoisted = {}
        if with_ is not None:
            recursive = recursive or bool(with_.args.get("recursive"))
            for cte in with_.expressions:
                original = cte.args["alias"].this
                hoisted[id(cte)] = sqlglot.exp.to_identifier(
                    _unique(cte.alias_or_name, taken), quoted=original.quoted or None
                )
        for table, cte in refs[key]:
            if inlined(table, cte):
                _rename_ref(table, names[table.name.lower()])
            elif cte is not None and id(cte) in hoisted:
                _rename_ref(table, hoisted[id(cte)])
        if with_ is not None:
            for cte in list(with_.expressions):
                cte.args["alias"].set("this", hoisted[id(cte)].copy())
                _legal_order(cte.this, read)
                ctes.append(cte.pop())
            with_.pop()
        _legal_order(tree, read)
        alias = sqlglot.exp.TableAlias(this=names[key].copy())
        ctes.append(sqlglot.exp.CTE(this=tree, alias=alias))

    for table, cte in query_refs:
        if inlined(table, cte):
            _rename_ref(table, names[table.name.lower()])
    if own is not None:
        ctes.extend(cte.pop() for cte in list(own.expressions))
        own.pop()
    key = "with_" if "with_" in query.arg_types else "with"
    query.set(key, sqlglot.exp.With(expressions=ctes, recursive=recursive))
    return query.sql(dialect=read, pretty=pretty)


# The shape ``format_exploration_result`` opens with, e.g. "at least 50 rows x 3 columns",
# or only the rows, e.g. "50 rows", when the columns are withheld.
EXPLORATION_SHAPE = "{least}{rows} rows x {columns} columns"
EXPLORATION_ROWS = "{least}{rows} rows"
_EXPLORATION_SHAPE = re.compile(r"(at least )?(\d+) rows x (\d+) columns")
_EXPLORATION_ROWS = re.compile(r"(?:^|: |\. )(at least )?(\d+) rows()$", re.MULTILINE)


def exploration_shape(text: str) -> tuple[int, int | None, bool] | None:
    """
    The rows, columns and whether the rows were capped, as
    ``format_exploration_result`` reports them in ``text``; the columns are
    None when the result withheld them.
    """
    if (found := _EXPLORATION_SHAPE.search(text) or _EXPLORATION_ROWS.search(text)) is None:
        return None
    columns = found.group(3) or None
    return int(found.group(2)), None if columns is None else int(columns), bool(found.group(1))


@dataclass(frozen=True)
class Disclosure:
    """
    What of a query's result the model may read, as :func:`disclosure`
    decides it from :data:`lumen.data.sharing.sharing` and the query.
    """

    #: Whether its column names and types may be shown
    labels: bool = True
    #: Whether any row values may be shown
    values: bool = True
    #: The columns whose values are masked, when values are shown
    masked: frozenset = frozenset()

    def shares(self, column: t.Any) -> bool:
        """Whether the values of ``column`` may be shown."""
        return self.values and column not in self.masked


def _table_columns(source: t.Any, table: str) -> dict[str, str] | None:
    """The columns of ``source``'s ``table`` known without a query: its cached stats or schema."""
    try:
        if (stats := get_stats_store().get(source, table)) is not None:
            return {col.name: col.type or "TEXT" for col in stats.columns}
        # A source bound to one thread reads its cache from disk on the caller's thread
        cached = in_memory_schemas(source) if getattr(source, "_thread_bound", False) else source._get_schema_cache() or {}
    except Exception:
        return None
    if isinstance(schema := cached.get(table), dict):
        return {col: "TEXT" for col in schema if col != "__len__"}
    return None


def _counted(node: Node) -> bool:
    expression = node.expression.unalias() if isinstance(node.expression, exp.Expression) else None
    return isinstance(expression, (exp.Count, exp.ApproxDistinct))


def _selects(tree: exp.Expression) -> bool:
    """Whether ``tree`` picks columns by pattern, e.g. DuckDB's ``COLUMNS('name')``, which lineage cannot trace."""
    return tree.find(exp.Columns) is not None


def _branches(tree: exp.Expression) -> list[list[exp.Expression]]:
    """The select lists of every branch of a set operation, or of ``tree`` itself."""
    if isinstance(tree, exp.SetOperation):
        return _branches(tree.left) + _branches(tree.right)
    return [tree.selects] if isinstance(tree, exp.Query) else []


def _personal(node: Node, leaf: t.Callable[[Node], bool]) -> bool:
    """
    Whether the lineage ``node`` reads a column that looks like personal
    data, as ``leaf`` decides for a source column, other than to count it,
    or picks its columns by a pattern.
    """
    if isinstance(node.expression, exp.Expression) and _selects(node.expression):
        return True
    if isinstance(node.source, exp.SetOperation):
        # The node of a UNION carries its first branch's expression; each branch decides
        return any(_personal(found, leaf) for found in node.downstream)
    if _counted(node):
        return False
    if not node.downstream:
        return leaf(node)
    return any(_personal(found, leaf) for found in node.downstream)


_SAMPLES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()

#: Seconds a query's tables are sampled for before the result is formatted
SAMPLE_TIMEOUT = 5


def _samples_of(source: t.Any) -> dict[str, dict[str, list]]:
    """
    The samples read of ``source``'s tables since it last dropped its
    cached data: a refresh, which replaces the dict its cache lives in,
    forgets them.
    """
    revision = getattr(source, "_cache", None)
    try:
        held = _SAMPLES.get(source)
        if held is None or held[0] is not revision:
            held = _SAMPLES[source] = (revision, {})
    except TypeError:
        return {}
    return held[1]


def _read_sample(source: t.Any, table: str) -> dict[str, list] | None:
    """
    The columns of ``source``'s ``table`` in order, each with up to 50 of
    its values, queried now and remembered; None, remembered as nothing,
    when it cannot be read.
    """
    cache = _samples_of(source)
    try:
        sql = SQLLimit(limit=50, read=getattr(source, "dialect", None)).apply(source.get_sql_expr(table))
        frame = as_pandas(source.execute(sql))
        sample = {str(col): frame[col].dropna().tolist() for col in frame.columns}
    except Exception:
        return None
    cache[table] = sample
    return sample


def _table_sample(source: t.Any, table: str) -> dict[str, list] | None:
    """
    The sample of ``source``'s ``table`` that was read, None when none was:
    this runs no query, so a result is formatted without waiting on one.
    """
    return _samples_of(source).get(table)


def _read_tables(tree: exp.Expression) -> list[str]:
    ctes = {cte.alias_or_name for cte in tree.find_all(exp.CTE)}
    return sorted({table.name for table in tree.find_all(exp.Table) if table.name and table.name not in ctes})


async def prepare_disclosure(sql: str | None, source: t.Any, timeout: float = SAMPLE_TIMEOUT) -> None:
    """
    Sample the tables ``sql`` reads on ``source``, off the event loop and
    for at most ``timeout`` seconds in all, so that :func:`disclosure` can
    tell which of its columns carry personal data without running a query.
    Only when masking is on; a source bound to one thread cannot be queried
    off the loop and is not sampled, nor is a table that cannot be read in
    time, and what :func:`disclosure` cannot resolve it masks.
    """
    if sharing.share != "sample" or not sharing.mask_pii or not sql or source is None:
        return
    if getattr(source, "_thread_bound", False):
        return
    dialect = getattr(source, "dialect", None)
    try:
        tree = sqlglot.parse_one(sql, read=None if dialect in (None, "any") else dialect)
        missing = [table for table in _read_tables(tree) if _table_sample(source, table) is None]
    except Exception:
        return
    if not missing:
        return
    reads = asyncio.gather(*(asyncio.to_thread(_read_sample, source, table) for table in missing), return_exceptions=True)
    try:
        await asyncio.wait_for(reads, timeout)
    except Exception:
        pass


def _identifier(name: str) -> str:
    """The column a lineage leaf's rendered name, e.g. ``mails."contact"``, ends in, unquoted."""
    return name.rsplit(".", 1)[-1].strip("\"`[]'").lower()


def _source_leaf(samples: dict[str, dict[str, list]], unread: frozenset = frozenset()) -> t.Callable[[Node], bool]:
    """
    Whether a lineage leaf, a column of a table the query reads, holds
    personal data by its name or its sampled values. A table alias that
    renames its columns, e.g. ``contacts AS c(area, ident)``, is resolved
    by position to the table's own columns; a leaf that cannot be resolved,
    or of a table that was not sampled (``unread``), counts as personal.
    """
    personal = {
        table.lower(): {col.lower() for col, values in sample.items() if looks_like_pii(col, values)}
        for table, sample in samples.items()
    }
    order = {table.lower(): [col.lower() for col in sample] for table, sample in samples.items()}

    def leaf(node: Node) -> bool:
        column = _identifier(node.name)
        table = node.source if isinstance(node.source, exp.Table) else None
        if table is not None and table.name.lower() in unread:
            return True
        alias = node.source.args.get("alias") if isinstance(node.source, exp.Expression) else None
        if alias is not None and alias.columns:
            names = [col.name.lower() for col in alias.columns]
            columns = order.get(table.name.lower()) if table is not None else None
            if columns is None or column not in names or names.index(column) >= len(columns):
                return True
            column = columns[names.index(column)]
        return looks_like_pii(column) or (table is not None and column in personal.get(table.name.lower(), ()))

    return leaf


def _personal_outputs(tree: exp.Expression, columns: list, source: t.Any, dialect: str | None) -> set | None:
    """
    The ``columns`` of ``tree``'s result that carry the values of a column
    that looks like personal data, by its name or its own sampled values,
    under another name, e.g. ``full_name AS person`` or ``email || ''``;
    None when a pivot turns them into column names. Columns whose origin
    cannot be traced while the query reads personal data count as personal.
    """
    ctes = {cte.alias_or_name for cte in tree.find_all(exp.CTE)}
    tables = {table.name for table in tree.find_all(exp.Table) if table.name not in ctes}
    samples = {table: sample for table in tables if (sample := _table_sample(source, table)) is not None}
    # Without a source there is nothing to sample; with one, a table not sampled is not known to be safe
    unread = frozenset(table.lower() for table in tables if table not in samples) if source is not None else frozenset()
    leaf = _source_leaf(samples, unread)
    refs = bool(unread) or any(looks_like_pii(col.name) for col in tree.find_all(exp.Column)) or any(
        looks_like_pii(col, values) for sample in samples.values() for col, values in sample.items()
    )
    renamed = any(alias.columns for alias in tree.find_all(exp.TableAlias))
    selects = _selects(tree)
    if _value_headings(tree) and (
        _personal_headings(tree, ctes, samples, refs) or selects
        or any(looks_like_pii("heading", [str(c)]) for c in columns)
    ):
        return None
    if not refs and not renamed and not selects:
        return set()
    schema = {}
    for table in tables:
        if (found := _table_columns(source, table)) is not None:
            schema[table] = found
        elif table in samples:
            schema[table] = dict.fromkeys(samples[table], "TEXT")
    try:
        traced = lineage(None, tree, schema=schema, dialect=dialect)
    except Exception:
        traced = {}
    traced = {str(name).lower(): node for name, node in traced.items()}
    branches = _branches(tree)
    positional = bool(branches) and all(
        len(selects) == len(columns) and not any(isinstance(sel, exp.Star) or sel.is_star for sel in selects)
        for selects in branches
    )
    personal = set()
    for i, column in enumerate(columns):
        # A count is exempt only when every branch of a UNION counts in its place
        if positional and all(
            isinstance(selects[i].unalias(), (exp.Count, exp.ApproxDistinct)) and not _selects(selects[i])
            for selects in branches
        ):
            continue
        node = traced.get(str(column).lower())
        if node is None or _personal(node, leaf):
            personal.add(column)
    return personal


def _personal_headings(tree: exp.Expression, ctes: set, samples: dict[str, dict[str, list]], refs: bool) -> bool:
    """
    Whether a pivot of ``tree`` makes column names of the values of a
    column that looks like personal data, by its name or its sampled
    values. A pivot of anything but a table, e.g. of a CTE that renames its
    columns, counts as personal when the query reads personal data at all
    (``refs``).
    """
    personal = {col.lower() for sample in samples.values() for col, values in sample.items() if looks_like_pii(col, values)}
    for pivot in tree.find_all(exp.Pivot):
        if pivot.args.get("unpivot"):
            continue
        simplified = "using" in pivot.args
        table = pivot.this if simplified else pivot.parent
        alias = table.args.get("alias") if isinstance(table, exp.Table) else None
        if not isinstance(table, exp.Table) or table.name in ctes or (alias is not None and alias.columns):
            if refs:
                return True
            continue
        headings = pivot.expressions if simplified else pivot.args.get("fields") or []
        names = [col.name for heading in headings for col in heading.find_all(exp.Column)]
        if not names or any(looks_like_pii(name) or name.lower() in personal for name in names):
            return True
    return False


def _value_headings(tree: exp.Expression) -> bool:
    """Whether ``tree`` pivots, so that row values become its column names."""
    return any(not pivot.args.get("unpivot") for pivot in tree.find_all(exp.Pivot))


_PIVOT = re.compile(r"\bpivot\b", re.IGNORECASE)


def disclosure(frame: t.Any = None, sql: str | None = None, source: t.Any = None) -> Disclosure:
    """
    What of the result ``frame`` of the query ``sql`` on ``source`` the
    model may read. At "none" nothing but its row count; at "schema" its
    columns but no values, unless a pivot makes values its column names;
    at "sample" everything unless ``mask_pii`` is on, which masks the
    columns whose name or values look like personal data and those the
    query computes from such columns under another name, and withholds
    the columns of a pivot over them or over values that look like
    personal data. A query that does not parse is taken to read personal
    data in every column, and to pivot when it says PIVOT.
    """
    if sharing.share == "none":
        return Disclosure(labels=False, values=False)
    dialect = getattr(source, "dialect", None)
    tree = None
    if sql:
        try:
            tree = sqlglot.parse_one(sql, read=None if dialect in (None, "any") else dialect)
        except Exception:
            tree = None
    unparsed = bool(sql) and tree is None
    if unparsed and _PIVOT.search(sql) and (sharing.share == "schema" or sharing.mask_pii):
        return Disclosure(labels=False, values=False)
    if sharing.share == "schema":
        return Disclosure(labels=tree is None or not _value_headings(tree), values=False)
    if not sharing.mask_pii:
        return Disclosure()
    columns, labels = [], set()
    if frame is not None:
        frame = as_narwhals(frame)
        if is_lazyframe(frame):
            frame = frame.head(50).collect()
        columns = list(frame.columns)
        sample = as_pandas(frame.head(50))
        labels = set(masked(sample)[1])
    if unparsed:
        labels |= set(columns)
    elif tree is not None:
        if (personal := _personal_outputs(tree, columns, source, dialect)) is None:
            return Disclosure(labels=False, values=False)
        labels |= personal
    return Disclosure(masked=frozenset(labels))


def withheld_note(shown: Disclosure | None = None) -> str | None:
    """
    What the model is told when its result's values are withheld, so it
    neither guesses them nor reports numbers it never saw; None when they
    are shared. It does not say whether the user sees the result: a check
    of the model's own is shown to nobody.
    """
    shown = shown or Disclosure(labels=sharing.share != "none", values=sharing.share == "sample")
    if shown.values:
        return None
    if sharing.share == "sample":
        reason = "Personal-data masking is on and its column names come from personal data"
    else:
        reason = f"Data sharing is set to {sharing.share!r}"
    kept = "its row values are" if shown.labels else "its columns and values are"
    return (f"{reason}, so {kept} withheld from you. Do not guess, invent or state values from it. Only a table "
            "or chart shows the user the numbers: place one if they need to see this result.")


def format_exploration_result(
    df: "IntoFrame | Frame", *, capped: bool = False, shown: Disclosure | None = None,
) -> str:
    """
    Render an exploration query result as a compact preview for the LLM.

    Reports the fetched row count (or a lower bound if capped), column dtypes,
    and a few example rows. Markdown omits index and alignment padding.

    What it shows follows ``shown``, by default :func:`disclosure` of the
    result alone: at "schema" the row count and column types but no rows,
    at "none" the row count only, and with ``mask_pii`` the values of
    columns that look like personal data masked.

    Only the handful of cells actually rendered is converted to pandas, so a
    polars or pyarrow result reaches the model without the whole frame being
    copied. The dtypes reported are the preview's for that reason, which is
    also what keeps a pandas caller's output exactly as it was.
    """
    frame = as_narwhals(df)
    if is_lazyframe(frame):
        frame = frame.collect()
    shown = shown or disclosure(frame)
    n_rows, n_cols = frame.shape
    least = "at least " if capped else ""
    if not shown.labels:
        return "\n\n".join([EXPLORATION_ROWS.format(least=least, rows=n_rows), withheld_note(shown)])
    parts = [EXPLORATION_SHAPE.format(least=least, rows=n_rows, columns=n_cols)]

    # Normalised because which columns land on object varies by library:
    # pandas converts a DECIMAL to float itself, polars and pyarrow keep it,
    # and an object column is reported as str by the dtype line below.
    names = frame.columns[:EXPLORATION_PREVIEW_COLS]
    selected = frame.select(*[nw.col(name) for name in names])
    preview = normalize_object_dtypes(as_pandas(selected.head(EXPLORATION_PREVIEW_ROWS)))
    if n_cols > EXPLORATION_PREVIEW_COLS:
        parts[0] += f" (showing the first {EXPLORATION_PREVIEW_COLS} columns)"

    def _dtype_name(dtype):
        return "str" if pd.api.types.is_string_dtype(dtype) else str(dtype)

    dtypes = ", ".join(f"{col}: {_dtype_name(dtype)}" for col, dtype in preview.dtypes.items())
    parts.append(f"Columns — {dtypes}")

    if not n_rows:
        parts.append("The query returned no rows.")
    elif not shown.values:
        parts.append(withheld_note(shown))
    else:
        shown_rows = min(n_rows, EXPLORATION_PREVIEW_ROWS)
        label = "all rows" if shown_rows == n_rows else f"first {shown_rows} of {n_rows} rows"
        preview, hidden = masked(preview, also=shown.masked)
        if hidden:
            label += (f"; masked columns: {', '.join(map(str, hidden))}, whose values are withheld as personal "
                      f"data and shown as {MASK}; do not guess them")
        parts.append(f"Sample ({label}):\n" + preview.to_markdown(index=False))

    return truncate_to_tokens("\n\n".join(parts), EXPLORATION_MAX_TOKENS)


def _source_slugs(sources: dict[tuple[str, str], BaseSQLSource]) -> dict[str, tuple[str, str]]:
    return {f"{source}{SOURCE_TABLE_SEPARATOR}{table}": (source, table) for source, table in sources}


def resolve_source_table(
    reference: str, sources: dict[tuple[str, str], BaseSQLSource]
) -> tuple[BaseSQLSource, str]:
    """Resolve a model-supplied table reference to its source and table name (see :func:`resolve_table_slug`)."""
    slugs = _source_slugs(sources)
    key = slugs[resolve_table_slug(reference, slugs)]
    return sources[key], key[1]


def resolve_exploration_source(
    source: str | None, sources: dict[tuple[str, str], BaseSQLSource]
) -> BaseSQLSource:
    """
    Resolve the ``source`` argument of an exploration tool call.

    Weak models often pass a table name, a generic ``source/<table>`` or a
    differently cased name instead of the source name, so any reference that
    identifies one source unambiguously is accepted.
    """
    names = sorted({s for s, _ in sources})
    if len(names) == 1 and (not source or source.strip().lower() in {"source", names[0].lower()}):
        return next(iter(sources.values()))
    if not source:
        raise ValueError(f"Several sources are available; pass `source` as one of: {', '.join(names)}.")
    by_name = {name.lower(): name for name in names}
    if (name := by_name.get(source.strip().lower())) is not None:
        return next(obj for (s, _), obj in sources.items() if s == name)
    try:
        return resolve_source_table(source, sources)[0]
    except ValueError:
        if len(names) == 1:
            return next(iter(sources.values()))
    raise ValueError(format_unknown_name("source", source, names))


class ExplorationError(Exception):
    """What the model reads in place of a result: the SQL did not parse, was not read-only or failed to run."""


async def fetch_exploration_result(
    source: str | None,
    sql_query: str,
    *,
    sources: dict[tuple[str, str], BaseSQLSource],
    timeout: float | None = None,
) -> "tuple[Frame, bool]":
    """
    Run a read-only SQL statement as :func:`execute_exploration_sql` does
    and return its first ``EXPLORATION_MAX_ROWS`` rows and whether it has
    more, raising :class:`ExplorationError` with the message the model
    should read instead.
    """
    try:
        base = resolve_exploration_source(source, sources)
    except ValueError as e:
        raise ExplorationError(f"{e} Tables: {', '.join(sorted({t for _, t in sources}))}.") from e

    try:
        sql_clean = clean_sql(sql_query.strip(), base.dialect, prettify=False)
        validate_read_only_sql(sql_clean, base.dialect)
        limited = SQLLimit(limit=EXPLORATION_MAX_ROWS + 1, write=base.dialect).apply(sql_clean)
    except (ValueError, sqlglot.errors.ParseError, sqlglot.errors.TokenError) as e:
        raise ExplorationError(f"SQL parse/clean error: {format_error(e)}") from e

    try:
        df = await base.execute_with_timeout(limited, timeout, fetch=True)
    except Exception as e:
        raise ExplorationError(model_error(e)) from e

    # A pyarrow Table has no .head(); narwhals gives every backend one.
    frame = as_narwhals(df)
    capped = len(frame) > EXPLORATION_MAX_ROWS
    return (frame.head(EXPLORATION_MAX_ROWS) if capped else frame), capped


async def execute_exploration_sql(
    source: str | None,
    sql_query: str,
    *,
    sources: dict[tuple[str, str], BaseSQLSource],
    timeout: float | None = None,
) -> str:
    """
    Run a read-only SQL statement on the named Lumen source and return a text preview of results.

    Intended for LLM tool calls: the model supplies the logical ``source`` name and ``sql_query``;
    the ``sources`` map must be provided by the caller (e.g. closed over when building the tool).

    Parameters
    ----------
    source : str | None
        Name of the data source (key prefix before the source/table separator in slugs).
        May be omitted when there is a single source.
    sql_query : str
        SQL to execute (SELECT or WITH only).
    sources : dict[tuple[str, str], Source]
        Mapping from ``(source_name, table_name)`` to :class:`~lumen.sources.base.Source` instances.
    timeout : float, optional
        Seconds after which the query is abandoned and reported as an error.

    Returns
    -------
    str
        Tabular preview, or an error message string if execution fails.
    """
    try:
        frame, capped = await fetch_exploration_result(source, sql_query, sources=sources, timeout=timeout)
    except ExplorationError as e:
        return str(e)
    return format_exploration_result(frame, capped=capped)


def _known_columns(metaset: Metaset | None, source: BaseSQLSource, table: str) -> list[str]:
    slug = f"{source.name}{SOURCE_TABLE_SEPARATOR}{table}"
    entry = metaset.catalog.get(slug) if metaset is not None else None
    if entry is not None and entry.columns:
        return [col.name for col in entry.columns]
    schema = (metaset.schemas or {}).get(slug) if metaset is not None else None
    return [key for key in (schema or {}) if key != "__len__"]


def build_distinct_values_sql(
    table_expr: str, column: str, dialect: str, like: str | None = None, limit: int = DISTINCT_VALUES_LIMIT
) -> str:
    """Top ``limit + 1`` values of ``column`` by frequency; the extra row reveals truncation."""
    read = None if dialect == "any" else dialect
    col = sqlglot.exp.column(column, quoted=True)
    count = sqlglot.exp.Count(this=sqlglot.exp.Star())
    query = (
        sqlglot.select(col.as_("value", quoted=True), count.as_("count", quoted=True))
        .from_(sqlglot.parse_one(table_expr, read=read).subquery("_t"))
        .group_by(col.copy())
        .order_by(
            sqlglot.exp.Ordered(this=sqlglot.exp.column("count", quoted=True), desc=True),
            sqlglot.exp.Ordered(this=sqlglot.exp.column("value", quoted=True)),
        )
        .limit(limit + 1)
    )
    if like:
        text = sqlglot.exp.Cast(this=col.copy(), to=sqlglot.exp.DataType.build("text"))
        query = query.where(sqlglot.exp.ILike(this=text, expression=sqlglot.exp.Literal.string(f"%{like}%")))
    return query.sql(dialect=read)


def _format_value(value: t.Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "NULL"
    # repr keeps padding and quotes visible, which is what the model needs to copy.
    return repr(value) if isinstance(value, str) else str(value)


async def execute_distinct_values(
    table: str,
    column: str,
    like: str | None = None,
    *,
    sources: dict[tuple[str, str], BaseSQLSource],
    metaset: Metaset | None = None,
    limit: int = DISTINCT_VALUES_LIMIT,
    timeout: float | None = None,
    on_query: t.Callable[[], t.Any] | None = None,
) -> str:
    """
    The most frequent values of ``column`` in ``table``, as text for the
    model, or why there are none to show. ``on_query`` is called once the
    query has run, and not when the call is refused or the query fails.
    """
    try:
        source, table_name = resolve_source_table(table, sources)
    except ValueError as e:
        return str(e)
    known = _known_columns(metaset, source, table_name)
    if known and column not in known:
        matches = [name for name in known if name.lower() == column.strip().strip('"').lower()]
        if len(matches) != 1:
            return format_unknown_name("column", column, known)
        column = matches[0]
    withheld = f"The values of {column!r} are withheld: the column looks like personal data."
    if not shares_values(column):
        return withheld
    try:
        expr = source.get_sql_expr(table_name)
        if like and sharing.mask_pii:
            # Judge the column by its own values, not the ones matching like,
            # or "no values" against "withheld" would tell what it contains
            sample = as_pandas(await source.execute_with_timeout(
                build_distinct_values_sql(expr, column, source.dialect, None, limit), timeout
            ))
            if not shares_values(column, sample.iloc[:, 0].tolist()):
                return withheld
        sql = build_distinct_values_sql(expr, column, source.dialect, like, limit)
        df = as_pandas(await source.execute_with_timeout(sql, timeout))
    except Exception as e:
        return model_error(e)
    if on_query is not None:
        on_query()
    rows = list(df.itertuples(index=False, name=None))
    if not shares_values(column, [value for value, _ in rows]):
        return withheld
    truncated = len(rows) > limit
    rows = rows[:limit]
    matching = f" containing {like!r}" if like else ""
    if not rows:
        return f"No values of {column!r} in {table_name!r}{matching}."
    lines = [f"Values of {column!r} in {table_name!r}{matching}, most frequent first (value: rows):"]
    lines += [f"- {_format_value(value)}: {n}" for value, n in rows]
    if truncated:
        lines.append(f"More than {limit} values match; pass `like` to narrow the list.")
    return "\n".join(lines)
