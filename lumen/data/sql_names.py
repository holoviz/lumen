"""
Checks the table and column names of model-written SQL against a catalog
before the query runs, so a misspelt name comes back with the nearest real
one instead of costing an engine round trip and a rewrite.

Names are compared ignoring case in every dialect: a name is only reported
when no table or column of that name exists in any case. Whatever the check
cannot be sure of passes, and the engine still reports it.
"""
from __future__ import annotations

import re
import typing as t

from collections.abc import Collection, Mapping
from dataclasses import dataclass

import sqlglot

from sqlglot import exp
from sqlglot.dialects.dialect import Dialect
from sqlglot.optimizer.scope import Scope, traverse_scope

from ..sources.base import BaseSQLSource
from .sql import _binding
from .stats import get_stats_store
from .utils import closest_names

# Columns engines provide on every table without listing them in its schema.
PSEUDO_COLUMNS = frozenset({
    "rowid", "_rowid_", "oid", "ctid", "xmin", "xmax", "cmin", "cmax", "tableoid", "rownum",
    "filename", "file_row_number", "file_index",
})

# Schemas every engine of their kind provides without listing them as tables.
SYSTEM_SCHEMAS = frozenset({"information_schema", "pg_catalog"})

# A double-quoted name compared with something, as in ``region = "EU"``, where a string was meant.
COMPARISONS = (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Like, exp.ILike, exp.In)


@dataclass(frozen=True)
class NameProblem:
    """A name a query uses that the catalog does not have, or a table it may not read yet."""

    kind: t.Literal["table", "column", "unseen", "function"]
    name: str
    table: str | None = None
    suggestion: str | None = None
    hint: str | None = None

    @property
    def message(self) -> str:
        hint = f" Did you mean {self.suggestion!r}?" if self.suggestion else ""
        if self.hint:
            hint += f" {self.hint}"
        if self.kind == "table":
            return f"There is no table {self.name!r}.{hint}"
        if self.kind == "column" and self.table:
            return f"{self.table} has no column {self.name!r}.{hint}"
        if self.kind == "column":
            return f"No table the query reads has a column {self.name!r}.{hint}"
        if self.kind == "function":
            return f"The query may not read {self.name}."
        return f"The query reads {self.name!r}, which has not been looked at in this conversation."


def nearest(name: str, candidates: Collection[str]) -> str | None:
    """The real name closest to ``name`` among ``candidates``, ignoring case, if any is close."""
    close = closest_names(name, candidates, n=1)
    return close[0] if close else None


def _read_names(sql: str, dialect: str | None) -> set[str] | None:
    """The bare names, lower-cased, of the tables ``sql`` reads, or None if it does not parse."""
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except sqlglot.errors.SqlglotError:
        return None
    return {table.name.lower() for table in tree.find_all(exp.Table)} if tree is not None else None


def source_schema(
    source: BaseSQLSource, sql: str | None = None, *, stats_of: t.Callable[[str], t.Any] | None = None,
) -> dict[str, list[str] | None]:
    """
    The tables of ``source`` with the column names of their stored schema
    or cached statistics, or None for a table with neither. With ``sql``,
    only the tables it reads get their columns, so a large catalog is not
    looked through for every query. Nothing is asked of the engine.
    """
    dialect = None if source.dialect == "any" else source.dialect
    reads = None if sql is None else _read_names(sql, dialect) or set()
    get_stats = stats_of if stats_of is not None else lambda table: get_stats_store().get(source, table)
    stored = {str(key).lower(): value for key, value in (source._get_schema_cache() or {}).items()}
    schema: dict[str, list[str] | None] = {}
    for table in source.get_tables():
        schema[table] = None
        if reads is not None and str(table).lower() not in reads and str(table).rsplit(".", 1)[-1].lower() not in reads:
            continue
        columns = stored.get(str(table).lower())
        if isinstance(columns, dict):
            schema[table] = [str(col) for col in columns if col != "__len__"]
        elif (stats := get_stats(table)) is not None and stats.columns:
            schema[table] = [col.name for col in stats.columns]
    return schema


def describe(problems: list[NameProblem]) -> str:
    """The refusal text for ``problems``."""
    if not problems:
        return ""
    if len(problems) == 1:
        return problems[0].message
    return "The query has names that need fixing:\n" + "\n".join(f"- {p.message}" for p in problems)


class _Names:
    """The keys of a schema by lower-cased name, built once per check."""

    def __init__(self, schema: Mapping[str, t.Any]):
        self.by_lower = {str(key).lower(): key for key in schema}
        self.by_bare: dict[str, list[str]] = {}
        for lower, key in self.by_lower.items():
            self.by_bare.setdefault(lower.rsplit(".", 1)[-1], []).append(key)

    def lookup(self, table: exp.Table) -> str | None:
        """The key that ``table`` names, bare or qualified, ignoring case."""
        dotted = ".".join(part.name for part in table.parts).lower()
        if (key := self.by_lower.get(dotted) or self.by_lower.get(table.name.lower())) is not None:
            return key
        # A catalog may list its tables qualified, e.g. ``db.schema.orders``, while the query names ``orders``.
        found = self.by_bare.get(table.name.lower(), [])
        return found[0] if len(found) == 1 else None

    def ambiguous(self, table: exp.Table) -> bool:
        return bool(self.by_bare.get(table.name.lower()))


def _system(table: exp.Table) -> bool:
    """Whether ``table`` is a system catalog, e.g. ``information_schema.tables``, which a catalog never lists."""
    return table.db.lower() in SYSTEM_SCHEMAS


def _file_path(table: exp.Table) -> bool:
    """Whether ``table`` is a quoted file path, as DuckDB reads in ``FROM 'orders.csv'``."""
    name = table.this
    return isinstance(name, exp.Identifier) and name.quoted and (
        "/" in name.name or "\\" in name.name or re.search(r"\.\w+$", name.name) is not None
    )


def _quotes_identifiers(dialect: str | None) -> bool:
    """Whether ``dialect`` reads ``"x"`` as a name rather than a string."""
    try:
        identifiers = Dialect.get_or_raise(dialect).tokenizer_class.IDENTIFIERS
    except Exception:
        return False
    return any(quote == '"' or (isinstance(quote, tuple) and quote[0] == '"') for quote in identifiers)


def _alias_columns(scope: Scope) -> list[str] | None:
    """The column names a derived table or CTE renames its columns to, as in ``AS t(a, b)``."""
    for node in (scope.expression, scope.expression.parent):
        alias = node.args.get("alias") if node is not None else None
        if isinstance(alias, exp.TableAlias) and alias.columns:
            return [col.name for col in alias.columns]
    return None


def _scope_columns(scope: Scope) -> list[str] | None:
    """The output columns of a derived table, CTE or set operation, or None if unknown."""
    if (renamed := _alias_columns(scope)) is not None:
        return renamed
    query = scope.expression
    while isinstance(query, exp.SetOperation):
        query = query.left
    if not isinstance(query, exp.Select):
        return None
    # ``*`` and an unaliased expression, whose name the engine makes up, e.g. ``"sum(amount)"``.
    if not all((isinstance(sel, exp.Column) and not isinstance(sel.this, exp.Star)) or isinstance(sel, exp.Alias)
               for sel in query.selects):
        return None
    return list(query.named_selects)


class _Resolver:

    def __init__(self, schema: Mapping[str, Collection[str] | None], names: _Names):
        self.schema = schema
        self.names = names

    def columns_of(self, source: exp.Expression | Scope) -> tuple[str | None, list[str] | None]:
        """The table a source of a scope reads, and its columns, or None where unknown."""
        if isinstance(source, Scope):
            return None, _scope_columns(source)
        if isinstance(source, exp.Table) and isinstance(source.this, exp.Identifier) and not _system(source):
            key = self.names.lookup(source)
            if key is None:
                return None, None
            columns = self.schema[key]
            # PIVOT and UNPIVOT give the table new columns, named by their values.
            if columns is None or source.args.get("pivots"):
                return key, None
            return key, list(columns)
        return None, None

    def find_source(self, scope: Scope, name: str) -> exp.Expression | Scope | None:
        current: Scope | None = scope
        while current is not None:
            for key, source in current.sources.items():
                if key.lower() == name.lower():
                    return source
            current = current.parent
        return None


def _in_lambda(column: exp.Column) -> bool:
    node = column.parent
    while node is not None:
        if isinstance(node, exp.Lambda):
            return True
        node = node.parent
    return False


def _string_hint(column: exp.Column, dialect: str | None) -> str | None:
    if column.this.quoted and isinstance(column.parent, COMPARISONS) and _quotes_identifiers(dialect):
        return f"Double quotes name a column; use single quotes for text: '{column.name}'."
    return None


def _column_problems(
    tree: exp.Expression, schema: Mapping[str, Collection[str] | None], names: _Names, dialect: str | None,
) -> list[NameProblem]:
    try:
        scopes = traverse_scope(tree)
    except Exception:
        return []
    resolver = _Resolver(schema, names)
    problems: list[NameProblem] = []
    for scope in scopes:
        projected = {
            sel.alias.lower() for sel in getattr(scope.expression, "selects", []) if isinstance(sel, exp.Alias)
        }
        for column in scope.columns:
            if (not isinstance(column.this, exp.Identifier) or _in_lambda(column) or "$" in column.name
                    or column.name.lower() in PSEUDO_COLUMNS):
                continue
            # A scope also lists the outer references of its subqueries, which their own scope checks.
            if column.find_ancestor(exp.Query) is not scope.expression:
                continue
            name = column.name
            if column.table:
                source = resolver.find_source(scope, column.table)
                if source is None:
                    # A struct field, or a name sqlglot cannot place.
                    continue
                table, columns = resolver.columns_of(source)
                if columns is None or name.lower() in {c.lower() for c in columns}:
                    continue
                problems.append(NameProblem("column", name, table or column.table, nearest(name, columns)))
                continue
            if name.lower() in projected:
                continue
            available: list[str] = []
            readers: list[str | None] = []
            current: Scope | None = scope
            known = True
            while current is not None and known:
                for source in current.sources.values():
                    table, columns = resolver.columns_of(source)
                    if columns is None:
                        known = False
                        break
                    available += columns
                    readers.append(table)
                current = current.parent
            if not known or not available or name.lower() in {c.lower() for c in available}:
                continue
            table = readers[0] if len(readers) == 1 else None
            problems.append(NameProblem("column", name, table, nearest(name, available), _string_hint(column, dialect)))
    return list(dict.fromkeys(problems))


def check_names(
    sql: str,
    schema: Mapping[str, Collection[str] | None],
    dialect: str | None = None,
    *,
    seen: Collection[str] | None = None,
    functions: Collection[str] | None = None,
    check_tables: bool = True,
) -> list[NameProblem]:
    """
    The names in ``sql`` that ``schema`` does not have, each with the
    nearest real name if one is close, without running anything.

    Arguments
    ---------
    sql: str
        One query; SQL that does not parse has no problems here, its parse
        error is left to the caller's other checks.
    schema: Mapping[str, Collection[str] | None]
        The tables the query may read, with their column names, or None
        where the columns are unknown, so only the table name is checked.
    dialect: str | None
        The dialect to parse ``sql`` in.
    seen: Collection[str] | None
        The tables the model has looked at; reading another table of
        ``schema`` is a problem. None turns the rule off.
    functions: Collection[str] | None
        The table function calls, as SQL in ``dialect``, the query may read
        from, e.g. ``read_parquet('orders.parquet')``. None does not judge
        table functions.
    check_tables: bool
        Whether to report tables ``schema`` does not have, for callers
        whose own check already does.
    """
    dialect = None if dialect == "any" else dialect
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except sqlglot.errors.SqlglotError:
        return []
    if tree is None:
        return []
    problems: list[NameProblem] = []
    names = _Names(schema)
    seen_lower = None if seen is None else {str(name).lower() for name in seen}
    for table in tree.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            call = table.this.sql(dialect=dialect)
            if functions is not None and call not in functions:
                problems.append(NameProblem("function", call))
            continue
        if (not table.db and not table.catalog and _binding(table) is not None) or _system(table):
            continue
        key = names.lookup(table)
        if key is None:
            # Several qualified tables of that name: which one is meant is the engine's to tell.
            if check_tables and not names.ambiguous(table) and not _file_path(table):
                problems.append(NameProblem("table", table.name, suggestion=nearest(table.name, list(schema))))
            continue
        if seen_lower is not None and str(key).lower() not in seen_lower:
            problems.append(NameProblem("unseen", str(key)))
    problems = list(dict.fromkeys(problems))
    return problems + _column_problems(tree, schema, names, dialect)
