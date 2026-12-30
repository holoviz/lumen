"""
Facts the data tools state next to what they return, so the agent judges a
number with the shape of the data in view: what one row of a table is and
which columns hold one value per group of rows, the span of its dates, and
for a query's result, when it holds no rows or only zeros, which text values
its filters miss, and the latest date that "last month" and the like are read
from. They describe the data and never refuse a query: whether a sum over
repeated values is wrong is the agent's call.
"""
from __future__ import annotations

import asyncio
import difflib
import math
import re
import weakref

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import pandas as pd
import sqlglot

from sqlglot import exp
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.scope import Scope, traverse_scope

from ..data.relations import listed_reads
from ..data.sharing import shares_values, sharing
from ..data.sql import Disclosure
from ..data.stats import (
    EXACT, SCHEMA, ColumnStats, TableStats, format_name, format_value,
    get_adapter, get_stats_store, quote_identifier,
)
from ..documents.value_index import match_value_candidates
from ..sources.base import Source
from ..util import as_pandas

# Seconds each query behind these facts may run.
FACTS_TIMEOUT = 10
# Columns tested as the group a table's rows repeat in, most distinct values first.
GROUPS_TESTED = 2
# Pairs of columns tested as a key when no single column is unique.
PAIRS_TESTED = 3
# Columns tested for holding one value per group, and number columns whose per-group sums
# the numbers among them are compared with; a table wider than WIDE_TABLE columns has only
# one group tested, which bounds the statement on tables of a hundred columns and more.
DEPENDENTS_TESTED = 24
SUMS_TESTED = 8
WIDE_TABLE = 60
# Column names a note lists before summarising the rest.
NAMES_SHOWN = 10
# Stored values read to check a filter's text against, and the closest of them shown; the
# columns of one query whose filters are checked.
VALUES_READ = 1000
FILTERED_COLUMNS = 4
CLOSEST_SHOWN = 4
# Rows of values a missed-values note gives as examples.
EXAMPLES_SHOWN = 2
# Dialects whose LIKE ignores case, and those whose = also ignores case and trailing spaces by default.
CASELESS_LIKE = frozenset({"sqlite", "mysql", "tsql", "mssql"})
CASELESS_TEXT = frozenset({"mysql", "tsql", "mssql"})

_ID_NAME = re.compile(r"(?:^|_)(?:id|key|code|uuid)$", re.IGNORECASE)
_CAMEL_ID = re.compile(r"[a-z0-9]I[dD]$")
_YEAR_NAME = re.compile(r"year|(?:^|_)yr(?:$|_)", re.IGNORECASE)
_WORD_RE = re.compile(r"\w+")
_ABBREV_RE = re.compile(r"[A-Z]{2,3}")
_ABBREV_WORD_RE = re.compile(r"(?<!\w)[A-Z]{2,3}(?!\w)")
_ALPHA_WORD_RE = re.compile(r"[a-z]+")
_NOW_TYPES = tuple(getattr(exp, name) for name in (
    "CurrentDate", "CurrentTimestamp", "CurrentDatetime", "CurrentTime", "Localtimestamp", "Localtime",
    "CurrentTimestampLTZ",
) if hasattr(exp, name))
_NOW_FUNCTIONS = frozenset({
    "NOW", "TODAY", "GETDATE", "GETUTCDATE", "GET_CURRENT_TIMESTAMP", "SYSDATETIME", "CURDATE", "CURTIME",
    "SYSDATE", "SYSTIMESTAMP", "UTC_DATE", "UTC_TIMESTAMP", "CURRENT_DATE", "CURRENT_TIMESTAMP",
})

_GRAINS: weakref.WeakKeyDictionary[Source, dict[tuple[str, Any], str | None]] = weakref.WeakKeyDictionary()


def today() -> date:
    """The date relative periods would be read from, as a function so tests can fix it."""
    return date.today()


def _join(names: list[str]) -> str:
    names = [format_name(name) for name in names]
    if len(names) > NAMES_SHOWN:
        names = [*names[:NAMES_SHOWN - 1], f"{len(names) - NAMES_SHOWN + 1} more"]
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _integer(col: ColumnStats) -> bool:
    return col.kind == "numeric" and "INT" in (col.type or "").upper()


def _unique(stats: TableStats, col: ColumnStats) -> bool:
    return col.kind != "other" and not col.nulls and col.distinct == stats.rows


def _id_like(name: str) -> bool:
    return bool(_ID_NAME.search(name) or _CAMEL_ID.search(name))


def _key_rank(col: ColumnStats) -> tuple:
    """Keys first, then id-like names, then text before whole numbers, which may be unique measures, before dates."""
    return (not col.primary_key, not _id_like(col.name), 0 if col.kind == "string" else 1 if _integer(col) else 2)


# -- what one row of a table is ---------------------------------------------------------------------


@dataclass
class Group:
    """A column whose values repeat over rows, and the columns holding one value per value of it."""
    column: str
    values: int
    low: int
    high: int
    fixed: list[str]
    totals: list[str] = field(default_factory=list)
    """Of ``fixed``, the number columns that total the group, as ``"<column> is its row count"`` or ``"<column> is its SUM of <other>"``."""


@dataclass
class Grain:
    key: list[str] = field(default_factory=list)
    unique: list[str] = field(default_factory=list)
    """Other columns unique on their own."""
    groups: list[Group] = field(default_factory=list)


def _plan(stats: TableStats) -> tuple[list[ColumnStats], list[tuple[ColumnStats, ColumnStats]],
                                     list[tuple[ColumnStats, list[ColumnStats]]], list[ColumnStats]]:
    """
    The unique columns of a table with exact statistics, best key first, the
    pairs of columns to test as a key when none is unique, the columns to
    test as the group rows repeat in, each with the columns to test for one
    value per group: no more distinct values than the group has, and the
    number columns whose sums per group a number holding one value per
    group may total.
    """
    rows = stats.rows or 0
    columns = [c for c in stats.columns if c.kind != "other" and c.distinct is not None]
    # A unique measure, e.g. a float that never repeats, says nothing about what a row is.
    unique = sorted((c for c in columns if _unique(stats, c) and (c.kind in ("string", "temporal") or _integer(c))),
                    key=_key_rank)
    pairs = []
    if not unique:
        keyable = [c for c in columns if not c.nulls and c.distinct >= 2
                   and (c.kind in ("string", "boolean", "temporal") or _integer(c))]
        pairs = sorted(
            ((a, b) for i, a in enumerate(keyable) for b in keyable[i + 1:] if a.distinct * b.distinct >= rows),
            key=lambda pair: pair[0].distinct * pair[1].distinct,
        )[:PAIRS_TESTED]
    candidates = sorted(
        (c for c in columns if not _unique(stats, c) and 2 <= c.distinct
         and 2 * c.distinct <= rows * (1 - (c.nulls or 0)) and (c.kind == "string" or (_integer(c) and _id_like(c.name)))),
        key=lambda c: -c.distinct,
    )[:GROUPS_TESTED if len(stats.columns) <= WIDE_TABLE else 1]
    groups = []
    for group in candidates:
        # MIN and MAX of a boolean fail on some engines, e.g. Postgres.
        dependents = [c for c in columns if c is not group and c.kind != "boolean" and not _unique(stats, c)
                      and 2 <= c.distinct <= group.distinct]
        if dependents:
            groups.append((group, dependents[:DEPENDENTS_TESTED]))
    summed = [c for c in columns if c.kind == "numeric" and not _unique(stats, c)][:SUMS_TESTED]
    return unique, pairs, groups, summed


def _grain_sql(adapter, relation: str, pairs, groups, summed) -> str | None:
    """
    One statement answering every test of ``_plan``: one single-row
    subquery per pair and group, cross joined. A column holds one value per
    group when, in every group, its MIN is its MAX and it is NULL on all of
    the group's rows or on none, since a value on one row and NULL on the
    others is not repeated. A number column totals the group when its value
    is the same multiple of the group's row count, or of another column's
    sum over the group, in every group.
    """
    def q(name: str) -> str:
        return quote_identifier(name, adapter.dialect)

    parts = []
    for i, (a, b) in enumerate(pairs):
        inner = f"SELECT COUNT(*) AS lumen_n FROM {relation} GROUP BY {q(a.name)}, {q(b.name)}"
        parts.append(f"SELECT MAX(lumen_n) AS lumen_p{i}_hi FROM ({inner}) {adapter.alias('lumen_g')}")
    for i, (group, dependents) in enumerate(groups):
        p = f"lumen_g{i}_"
        inner = ["COUNT(*) AS lumen_n"]
        outer = [f"COUNT(*) AS {p}n", f"MIN(lumen_n) AS {p}lo", f"MAX(lumen_n) AS {p}hi"]
        inner += [f"SUM({q(col.name)}) AS lumen_s{k}" for k, col in enumerate(summed)]
        for j, col in enumerate(dependents):
            inner += [f"MIN({q(col.name)}) AS lumen_lo{j}", f"MAX({q(col.name)}) AS lumen_hi{j}",
                      f"COUNT({q(col.name)}) AS lumen_c{j}"]
            outer.append(f"SUM(CASE WHEN lumen_lo{j} <> lumen_hi{j} OR (lumen_c{j} > 0 AND lumen_c{j} < lumen_n) "
                         f"THEN 1 ELSE 0 END) AS {p}v{j}")
            if col.kind != "numeric":
                continue
            if _integer(col):
                outer.append(f"SUM(CASE WHEN lumen_lo{j} = lumen_n THEN 1 ELSE 0 END) AS {p}r{j}")
            for k, other in enumerate(summed):
                if other is not col:
                    ratio = f"lumen_lo{j} * 1.0 / NULLIF(lumen_s{k}, 0)"
                    outer += [f"MIN({ratio}) AS {p}a{j}_{k}", f"MAX({ratio}) AS {p}b{j}_{k}"]
        sub = (f"SELECT {', '.join(inner)} FROM {relation} WHERE {q(group.name)} IS NOT NULL "
               f"GROUP BY {q(group.name)}")
        parts.append(f"SELECT {', '.join(outer)} FROM ({sub}) {adapter.alias('lumen_g')}")
    if not parts:
        return None
    return "SELECT * FROM " + " CROSS JOIN ".join(
        f"({part}) {adapter.alias(f'lumen_q{i}')}" for i, part in enumerate(parts)
    )


async def _run(adapter, sql: str, params) -> pd.DataFrame:
    if adapter.thread_bound:
        return adapter.execute(sql, params, FACTS_TIMEOUT)
    return await asyncio.to_thread(adapter.execute, sql, params, FACTS_TIMEOUT)


async def table_grain(source: Source, table: str, stats: TableStats) -> Grain | None:
    """
    What one row of ``table`` is, from its exact statistics and one query:
    its key, a single unique column or a unique pair, and the columns its
    rows repeat in with the columns holding one value per group. None when
    the query fails or the statistics are not exact, i.e. the table was too
    large for the profile to read in full.
    """
    if stats.method != EXACT or not stats.rows or stats.rows < 2:
        return None
    unique, pairs, groups, summed = _plan(stats)
    grain = Grain(key=[unique[0].name] if unique else [],
                  unique=[c.name for c in unique[1:] if c.kind == "string" or _id_like(c.name)])
    adapter = _adapter(source)
    sql = _grain_sql(adapter, adapter.relation(table), pairs, groups, summed)
    if sql is None:
        return grain
    try:
        frame = await _run(adapter, sql, adapter.params(table))
        row = {str(k).lower(): frame[k].iloc[0] for k in frame.columns}
    except Exception:
        return None

    def number(name: str) -> int:
        value = row.get(name)
        return 0 if value is None or pd.isna(value) else int(value)

    if not grain.key:
        grain.key = next(([a.name, b.name] for i, (a, b) in enumerate(pairs) if number(f"lumen_p{i}_hi") == 1), [])
    for i, (group, dependents) in enumerate(groups):
        p = f"lumen_g{i}_"
        values = number(f"{p}n")
        fixed = [c for j, c in enumerate(dependents) if number(f"{p}v{j}") == 0]
        if not values or not fixed:
            continue
        low, high = number(f"{p}lo"), number(f"{p}hi")
        totals = []
        for j, col in enumerate(dependents):
            # With few groups, or groups of one size, a column matches a row count or a multiple of
            # another column holding one value per group by chance.
            if col not in fixed or col.kind != "numeric" or values < 3 or low == high:
                continue
            if f"{p}r{j}" in row and number(f"{p}r{j}") == values:
                totals.append(f"{format_name(col.name)} is its row count")
            else:
                total = next((f"{format_name(col.name)} is its SUM of {format_name(other.name)}{scale}"
                              for k, other in enumerate(summed) if (scale := _scale(row, f"{p}a{j}_{k}", f"{p}b{j}_{k}"))
                              is not None), None)
                if total:
                    totals.append(total)
        grain.groups.append(Group(group.name, values, low, high, [c.name for c in fixed], totals))
    return grain


def _scale(row: dict[str, Any], low: str, high: str) -> str | None:
    """How a ratio found in every group scales a sum, e.g. " / 1000", when it is one power of ten throughout."""
    a, b = row.get(low), row.get(high)
    if a is None or b is None or pd.isna(a) or pd.isna(b) or a <= 0 or abs(b - a) > 1e-9 * a:
        return None
    power = round(math.log10(a))
    if abs(power) > 9 or abs(a / 10 ** power - 1) > 1e-6:
        return None
    return "" if power == 0 else f" * {10 ** power}" if power > 0 else f" / {10 ** -power}"


def grain_note(grain: Grain) -> str | None:
    """A grain as a line under its table's header, or None when there is nothing to say."""
    sentences = []
    if grain.key:
        key = format_name(grain.key[0]) if len(grain.key) == 1 else f"({', '.join(map(format_name, grain.key))})"
        text = f"one row per {key}"
        if grain.unique:
            text += f"; {_join(grain.unique)} {'is' if len(grain.unique) == 1 else 'are'} unique too"
        sentences.append(text)
    for group in grain.groups:
        name = format_name(group.column)
        verb = "holds" if len(group.fixed) == 1 else "hold"
        sentences.append(
            f"{name} repeats, {group.values} values on {group.low} to {group.high} rows each; "
            f"{_join(group.fixed)} {verb} one value per {name}, repeated on each of its rows"
        )
        if group.totals:
            totals = group.totals if len(group.totals) == 1 else [*group.totals[:-1], f"and {group.totals[-1]}"]
            sentences.append(
                f"Per {name}, {', '.join(totals) if len(totals) > 2 else ' '.join(totals)}: totals that a SUM over "
                f"rows multiplies by the {name}'s row count"
            )
    if not sentences:
        return None
    return "grain: " + ". ".join(sentences) + "."


# -- the span of a table's dates --------------------------------------------------------------------


def _year_like(col: ColumnStats) -> bool:
    return (
        _integer(col) and bool(_YEAR_NAME.search(col.name)) and isinstance(col.min, int | float)
        and isinstance(col.max, int | float) and 1000 <= col.min <= col.max <= 2200
    )


def _dated(stats: TableStats) -> list[ColumnStats]:
    """The date, time and year columns of ``stats`` whose exact range may be shown."""
    if not stats.ranges_exact:
        return []
    return [
        col for col in stats.columns
        if col.min is not None and col.max is not None and (col.kind == "temporal" or _year_like(col))
        and shares_values(col.name)
    ]


def _span(col: ColumnStats) -> tuple[str, str]:
    if col.kind != "temporal":
        return str(int(col.min)), str(int(col.max))
    return format_value(col.min, "temporal", sql_type=col.type), format_value(col.max, "temporal", sql_type=col.type)


def _ends_before(cols: list[ColumnStats], day: date) -> bool:
    """Whether the latest of ``cols``, its dates if it has any, else its years, is before ``day``."""
    temporal = [c for c in cols if c.kind == "temporal"]
    try:
        if temporal:
            return max(pd.Timestamp(c.max).date() for c in temporal) < day
        return bool(cols) and max(int(c.max) for c in cols) < day.year
    except Exception:
        return False


def _latest_periods(cols: list[ColumnStats]) -> str:
    """What "last month" and "this year" mean in data ending with the latest of ``cols``: its latest month and year."""
    temporal = [c for c in cols if c.kind == "temporal"]
    try:
        if temporal:
            day = max(pd.Timestamp(c.max) for c in temporal)
            partial = "" if day.is_month_end else f", which it covers only through {day:%Y-%m-%d}"
            return (f"last month and this month mean its latest month, {day:%B %Y}{partial}, and this year and "
                    f"last year its latest year, {day.year}")
        return f"this year and last year mean its latest year, {max(int(c.max) for c in cols)}"
    except Exception:
        return ""


def _anchor(latest: str, cols: list[ColumnStats]) -> str:
    periods = _latest_periods(cols)
    return (f"read last month, this year and the like from {latest}, not from today"
            + (f": {periods}." if periods else ".") + " Say which dates you used")


def dates_note(stats: TableStats, day: date | None = None) -> str | None:
    """The span of a table's date, time and year columns as a line under its header, with what relative periods are read from."""
    cols = _dated(stats)
    if not cols:
        return None
    spans = ", ".join(f"{format_name(c.name)} {lo} to {hi}" for c in cols for lo, hi in [_span(c)])
    if _ends_before(cols, day or today()):
        return (f"dates: {spans}. The data ends before today: unless the user asked about calendar dates, "
                f"{_anchor('its latest date', cols)}.")
    return f"dates: {spans}."


async def table_notes(source: Source, table: str, stats: TableStats | None) -> list[str]:
    """
    The lines list_tables and describe_table show under a table's header:
    its grain, computed once per profile of the table, and its dates.
    Nothing without exact statistics, or when the sharing level shows names
    only.
    """
    if stats is None or stats.method != EXACT or sharing.share == "none":
        return []
    cache = _GRAINS.setdefault(source, {})
    key = (table, stats.fingerprint or stats.computed_at)
    if key not in cache:
        grain = await table_grain(source, table, stats)
        cache[key] = grain_note(grain) if grain is not None else None
    return [note for note in (cache[key], dates_note(stats)) if note]


# -- what a query's result answers ------------------------------------------------------------------


def _number(value: Any) -> str:
    return "NULL" if pd.isna(value) else format_value(value, "numeric")


def answer_notes(frame: Any, shown: Disclosure | None = None) -> list[str]:
    """
    A plain statement when a result answers nothing as it stands: it has no
    rows, its one row holds only zeros or NULLs, or a number column of
    several rows is all zero or NULL, or every number column holds one value.
    Only the columns whose values ``shown`` shares are checked; when it
    withholds values, a column counts as empty when it is all NULL, which
    reveals no value, and no number is named.
    """
    df = as_pandas(frame)
    shown = shown or Disclosure(values=shares_values())
    if not shown.labels:
        return []
    if df.empty:
        return ["The query returned no rows, so this is not an answer yet: check its filters, dates and joins "
                "against the data before presenting it."]
    numbers = df.select_dtypes(include="number")
    numbers = numbers[[c for c in numbers.columns if c not in shown.masked]]
    if numbers.empty:
        return []
    if shown.values:
        empty = [str(c) for c in numbers.columns if (numbers[c].fillna(0) == 0).all()]
        nothing = "zero or NULL"
    else:
        empty = [str(c) for c in numbers.columns if numbers[c].isna().all()]
        nothing = "NULL"
    if len(df) == 1:
        if len(empty) < len(numbers.columns):
            return []
        values = f" ({', '.join(f'{c} = {_number(numbers[c].iloc[0])}' for c in empty)})" if shown.values else ""
        return [f"The result's only numbers are {nothing}{values}, which usually means its filters or dates "
                "matched no rows: check them before presenting this as the answer."]
    if empty:
        facts = f"{_join(empty)} {'is' if len(empty) == 1 else 'are'} {nothing} in all {len(df)} rows"
    elif all(numbers[c].nunique(dropna=False) == 1 for c in numbers.columns):
        values = (f" ({', '.join(f'{c} = {_number(numbers[c].iloc[0])}' for c in numbers.columns)})"
                  if shown.values else "")
        facts = f"all {len(df)} rows hold the same numbers{values}"
    else:
        return []
    return [f"In this result, {facts}, which usually means a filter, date range or join matched less than "
            "meant: check them before presenting this as the answer."]


def _listed(source: Source) -> list[str]:
    """The tables ``source`` lists, none when it cannot list them."""
    try:
        return list(source.get_tables())
    except Exception:
        return []


def _read_tables(tree: exp.Expression, listed: list[str]) -> dict[str, str]:
    """The tables of ``listed`` that ``tree`` reads, as listed, by the lowercased names that read them; not a name a CTE binds."""
    return {name: table for table, names in listed_reads(tree, listed).items() for name in names}


def _traced(scope: Scope, column: exp.Column) -> tuple[str, str] | None:
    """
    The table and column whose values a column reference in ``scope``
    reads unchanged: directly, or through CTEs and subqueries that select
    the column itself, renamed or not. None for a derived column, e.g. a
    CASE, UPPER or sum named like a column of the table.
    """
    source = scope.sources.get(column.table)
    if isinstance(source, exp.Table):
        return source.name, column.name
    if not isinstance(source, Scope) or not isinstance(source.expression, exp.Select):
        return None
    projection = next((p for p in source.expression.selects if p.alias_or_name == column.name), None)
    inner = projection.unalias() if projection is not None else None
    return _traced(source, inner) if isinstance(inner, exp.Column) else None


class Lineage:
    """
    The scopes of a query, qualified against the columns of the source
    tables it reads, to tell which table column a reference reads unchanged.
    A query sqlglot cannot qualify has no scopes, so nothing in it resolves.
    """

    def __init__(
        self, tree: exp.Expression, source: Source, stats: dict[str, TableStats], dialect: str | None,
        tables: dict[str, str] | None = None,
    ):
        self.tables = _read_tables(tree, _listed(source)) if tables is None else tables
        self.stats = stats
        schema = {table: {col.name: "TEXT" for col in found.columns} for table, found in stats.items()}
        try:
            qualified = qualify(tree.copy(), schema=schema, dialect=dialect, validate_qualify_columns=False,
                                quote_identifiers=False)
            self.scopes = list(traverse_scope(qualified))
        except Exception:
            self.scopes = []

    def find_all(self, *types: type[exp.Expression]):
        """Each node of ``types`` with the scope it belongs to."""
        for scope in self.scopes:
            for node in scope.find_all(*types):
                yield scope, node

    def resolve(self, scope: Scope, column: exp.Column) -> tuple[str, ColumnStats] | None:
        """The table and the statistics of the column a reference reads unchanged, if any."""
        traced = _traced(scope, column)
        if traced is None or (table := self.tables.get(traced[0].lower())) is None:
            return None
        found = self.stats.get(table)
        col = next((c for c in found.columns if c.name.lower() == traced[1].lower()), None) if found else None
        return (table, col) if col is not None else None


def _reads_today(tree: exp.Expression) -> bool:
    for node in tree.walk():
        if isinstance(node, _NOW_TYPES):
            return True
        if isinstance(node, exp.Anonymous) and str(node.name).upper() in _NOW_FUNCTIONS:
            return True
        if (isinstance(node, exp.Literal) and node.is_string and node.this.strip().lower() in ("now", "today")
                and isinstance(node.parent, exp.Func | exp.Cast)):
            return True
    return False


def relative_date_notes(tree: exp.Expression, lineage: Lineage, day: date | None = None) -> list[str]:
    """
    When a query reads today's date and the dates it reads end before
    today, where they end, and that relative periods are read from there.
    """
    if not _reads_today(tree):
        return []
    dated = {table: _dated(found) for table, found in lineage.stats.items()}
    used = []
    for scope, column in lineage.find_all(exp.Column):
        resolved = lineage.resolve(scope, column)
        if resolved is not None and resolved[1] in dated.get(resolved[0], []) and resolved not in used:
            used.append(resolved)
    if not used:
        used = [(table, col) for table, cols in dated.items() for col in cols if col.kind == "temporal"]
    day = day or today()
    ended = [(table, col) for table, col in used if _ends_before([col], day)]
    if not ended:
        return []
    ends = ", ".join(f"{table}.{format_name(col.name)} ends at {_span(col)[1]}" for table, col in ended)
    return [f"The query reads today's date, but {ends}, before today. Unless the user asked about calendar "
            f"dates, {_anchor('that latest date', [col for _, col in ended])}."]


def span_notes(lineage: Lineage) -> list[str]:
    """The span of each date, time or year column a query compares with a value, for a result that answers nothing."""
    dated = {table: _dated(found) for table, found in lineage.stats.items()}
    spans = []
    for scope, node in lineage.find_all(exp.GT, exp.GTE, exp.LT, exp.LTE, exp.EQ, exp.Between):
        for column in node.find_all(exp.Column):
            resolved = lineage.resolve(scope, column)
            if resolved is None or resolved[1] not in dated.get(resolved[0], []):
                continue
            table, col = resolved
            lo, hi = _span(col)
            span = f"{table}.{format_name(col.name)} runs from {lo} to {hi}"
            if span not in spans:
                spans.append(span)
    return [f"The data it filters on: {'; '.join(spans)}."] if spans else []


@dataclass
class TextFilter:
    table: str
    column: ColumnStats
    op: str
    """``=`` (also for IN), ``LIKE`` or ``ILIKE``."""
    text: str
    caseless: bool
    padded: bool = False
    """Whether ``=`` ignores trailing spaces, as SQL Server and MySQL compare text."""


def _filtered_column(node: exp.Expression) -> tuple[exp.Column, bool] | None:
    """The column a filter compares, through LOWER, UPPER and TRIM, and whether case is ignored."""
    caseless = False
    while isinstance(node, exp.Lower | exp.Upper | exp.Trim):
        caseless |= not isinstance(node, exp.Trim)
        node = node.this
    return (node, caseless) if isinstance(node, exp.Column) else None


def _string(node: exp.Expression) -> str | None:
    return node.this if isinstance(node, exp.Literal) and node.is_string else None


def text_filters(tree: exp.Expression, lineage: Lineage, dialect: str | None) -> list[TextFilter]:
    """
    The comparisons, not negated, of a text column with a text value: =,
    IN, LIKE and ILIKE on a column of a source table, or on one a CTE or
    subquery passes through unchanged. A derived column of the same name
    is no column of the table, so its filters are left out.
    """
    found = []

    def add(scope, column_node, op, values):
        if (target := _filtered_column(column_node)) is None:
            return
        column, caseless = target
        resolved = lineage.resolve(scope, column)
        if resolved is None or resolved[1].kind != "string":
            return
        padded = op == "=" and dialect in CASELESS_TEXT
        caseless = caseless or padded or op == "ILIKE" or (op == "LIKE" and dialect in CASELESS_LIKE)
        for value in values:
            found.append(TextFilter(resolved[0], resolved[1], op, value, caseless, padded))

    for scope, node in lineage.find_all(exp.EQ, exp.In, exp.Like, exp.ILike):
        if isinstance(node.parent, exp.Not):
            continue
        if isinstance(node, exp.EQ):
            for side, other in ((node.this, node.expression), (node.expression, node.this)):
                if (value := _string(other)) is not None:
                    add(scope, side, "=", [value])
        elif isinstance(node, exp.In):
            values = [_string(v) for v in node.expressions]
            if values and None not in values:
                add(scope, node.this, "=", values)
        elif (pattern := _string(node.expression)) is not None:
            add(scope, node.this, "ILIKE" if isinstance(node, exp.ILike) else "LIKE", [pattern])
    return found


def _like_regex(pattern: str, caseless: bool) -> re.Pattern:
    body = "".join(".*" if ch == "%" else "." if ch == "_" else re.escape(ch) for ch in pattern)
    return re.compile(body, re.IGNORECASE | re.DOTALL if caseless else re.DOTALL)


def _abbreviates(short: str, long: str) -> bool:
    """
    Whether ``short`` could abbreviate ``long``: the initials of its words,
    as NY does New York, or of one word, its letters in order from the
    first, as TX does Texas.
    """
    short, long = short.lower(), long.lower()
    if not (2 <= len(short) <= 4 and short.isalpha() and len(long) > len(short) and short[0] == long[0]):
        return False
    words = [word for word in _ALPHA_WORD_RE.findall(long) if word not in ("of", "the", "and")]
    if len(words) > 1:
        return short == "".join(word[0] for word in words)
    rest = iter(long)
    return all(ch in rest for ch in short)


def closest(text: str, values: list[str], n: int = CLOSEST_SHOWN) -> list[str]:
    """The stored values ``text`` most likely means: exact, alias, abbreviation, locality, part or near spelling."""
    text = text.strip()
    if not text or not values:
        return []
    result = match_value_candidates(text, values, limit=n)
    picked = [m.value for m in result.matches]
    if len(picked) < n:
        low = text.lower()
        stripped = [(v, v.strip(), v.strip().lower()) for v in values]
        by_lower = {s: v for v, _, s in reversed(stripped)}
        for candidate in (
            *[v for v, s, _ in stripped if _abbreviates(s, text) or _abbreviates(text, s)],
            *[v for v, _, s in stripped if low in s or (len(s) > 2 and s in low)],
            *[by_lower[m] for m in difflib.get_close_matches(low, [s for _, _, s in stripped], n=n, cutoff=0.75)],
        ):
            if candidate not in picked:
                picked.append(candidate)
                if len(picked) >= n:
                    break
    return picked[:n]


def _quoted(value: str) -> str:
    return format_value(value, "string", quote=True)


def _counted(values: list[tuple[str, int]]) -> str:
    return ", ".join(f"{_quoted(v)} ({n} rows)" for v, n in values)


def _key(found: TextFilter) -> Callable[[str], str]:
    """How ``=`` compares a stored value with the filter's text."""
    def key(value: str) -> str:
        value = value.rstrip(" ") if found.padded else value
        return value.lower() if found.caseless else value
    return key


def _matches(found: TextFilter) -> Callable[[str], bool]:
    if found.op != "=":
        return _like_regex(found.text, found.caseless).fullmatch
    key = _key(found)
    text = key(found.text)
    return lambda value: key(value) == text


def _any_of(matchers: list[Callable[[str], bool]]) -> Callable[[str], bool]:
    return lambda value: any(match(value) for match in matchers)


# What a pattern filter that misses another case or an abbreviation of its text is told to do.
WIDEN = ("These name the same thing in another form: unless the user asked for that exact text, widen the filter "
         "to match them too, e.g. with OR, and run or place the query again.")


def filter_notes(found: TextFilter, stored: list[tuple[str, int]], complete: bool,
                 covered: Callable[[str], bool] | None = None) -> list[str]:
    """
    What a text filter misses, checked against the column's stored values
    and their row counts, all of them when ``complete``, else the most
    frequent: a value no row holds, with the closest stored ones, or for a
    pattern, the rows it misses that hold its text in another case or an
    abbreviation of it. ``covered`` tells the values the query's other
    filters on the column match, which a pattern does not miss. Nothing
    for a column whose values may not be shown, as distinct_values withholds
    them.
    """
    if not shares_values(found.column.name, [v for v, _ in stored]):
        return []
    name = format_name(found.column.name)
    counts = dict(stored)
    if found.op == "=":
        if not complete or any(_matches(found)(v) for v in counts):
            return []
        how = ", ignoring case and trailing spaces" if found.padded else ", ignoring case" if found.caseless else ""
        note = f"No row of {found.table} has {name} = {_quoted(found.text)}{how}."
        if near := closest(found.text, list(counts)):
            return [f"{note} The closest stored values: {_counted([(v, counts[v]) for v in near])}."]
        top = sorted(stored, key=lambda item: -item[1])[:CLOSEST_SHOWN]
        return [f"{note} Its most frequent values: {_counted(top)}; distinct_values lists more."]
    regex = _like_regex(found.text, found.caseless)
    matched = sum(n for v, n in stored if regex.fullmatch(v))
    missed = [(v, n) for v, n in stored if not regex.fullmatch(v) and not (covered and covered(v))]
    clause = f"{name} {found.op} {_quoted(found.text)}"
    core = found.text.strip("%_")
    kinds = []
    if not found.caseless:
        loose = _like_regex(found.text, True)
        if cased := [(v, n) for v, n in missed if loose.fullmatch(v)]:
            kinds.append(("that match it ignoring case", cased))
    kinds += [(f"with {_quoted(token)} as a word", rows) for token, rows in _pattern_abbreviations(found, missed).items()]
    if not kinds:
        if matched or not complete:
            return []
        note = f"No row of {found.table} has {clause}."
        if near := closest(core, list(counts)):
            note += f" The closest stored values: {_counted([(v, counts[v]) for v in near])}."
        return [note]
    return [_widen_note(found.table, clause, matched, kinds, complete)]


def _widen_note(table: str, clause: str, matched: int, kinds: list[tuple[str, list[tuple[str, int]]]],
                complete: bool) -> str:
    """The note telling a filter which kinds of rows holding its text in another form it misses."""
    misses = []
    for what, rows in kinds:
        examples = sorted(rows, key=lambda item: -item[1])[:EXAMPLES_SHOWN]
        misses.append(f"{sum(n for _, n in rows)} rows {what}, e.g. {', '.join(_quoted(v) for v, _ in examples)}")
    if complete:
        return f"{clause} matches {matched} rows of {table}, not the {'; nor the '.join(misses)}. {WIDEN}"
    # Counted over the most frequent values only, so what it matches is unknown and what it misses a minimum.
    return f"In {table}, {clause} misses at least {'; and at least '.join(misses)}. {WIDEN}"


def _abbreviation_rows(rows: list[tuple[str, int]],
                       stands_for: Callable[[str, list[str], int], bool]) -> dict[str, list[tuple[str, int]]]:
    """
    The rows holding a two or three letter upper case word that
    ``stands_for`` accepts, given the row's words and its place among them,
    by that word.
    """
    tokens: dict[str, list[tuple[str, int]]] = {}
    for v, n in rows:
        if not _ABBREV_WORD_RE.search(v):
            continue
        parts = _WORD_RE.findall(v)
        places: dict[str, list[int]] = {}
        for i, part in enumerate(parts):
            if _ABBREV_RE.fullmatch(part):
                places.setdefault(part, []).append(i)
        for token, at in places.items():
            if any(stands_for(token, parts, i) for i in at):
                tokens.setdefault(token, []).append((v, n))
    return tokens


def _pattern_abbreviations(found: TextFilter, rows: list[tuple[str, int]]) -> dict[str, list[tuple[str, int]]]:
    """The rows holding an abbreviation of a pattern's text, when that text is one long enough word."""
    core = found.text.strip("%_")
    if found.op == "=" or not (core.isalpha() and len(core) > 4):
        return {}
    tokens: dict[str, list[tuple[str, int]]] = {}
    matches: dict[str, bool] = {}
    for v, n in rows:
        candidates = _ABBREV_WORD_RE.findall(v)
        if not candidates:
            continue
        seen: set[str] = set()
        for token in candidates:
            if token in seen:
                continue
            ok = matches.get(token)
            if ok is None:
                ok = matches[token] = _abbreviates(token, core)
            if ok:
                seen.add(token)
                tokens.setdefault(token, []).append((v, n))
    return tokens


def _in_place_of(token: str, parts: list[str], i: int, words: list[str], at: int) -> bool:
    """
    Whether ``token``, word ``i`` of a stored value's ``parts``, stands for
    word ``at`` of a filter value's ``words``: it abbreviates that word and
    either both end their values, as 'Ridgecrest, CA' does 'Northern
    California', or it replaces just that word, as 'NE California' does.
    """
    if not (words[at].isalpha() and len(words[at]) > 4 and _abbreviates(token, words[at])):
        return False
    if at == len(words) - 1 and i == len(parts) - 1:
        return True
    low = [w.lower() for w in parts]
    return low[:i] == [w.lower() for w in words[:at]] and low[i + 1:] == [w.lower() for w in words[at + 1:]]


def equal_notes(filters: list[TextFilter], stored: list[tuple[str, int]], complete: bool,
                covered: Callable[[str], bool] | None = None) -> list[str]:
    """
    What the ``=`` and IN filters on one column miss: the rows that hold
    an abbreviation of a word of a value they match in that word's place,
    either at the end of both or with every other word the same (see
    ``_in_place_of``). Holding the place keeps out short words that merely
    share letters with one, like the NE of '11 km NE of Ridgecrest' for
    Northern or the GE of 'GE Wind' for Gamesa. Rows ``covered`` by the
    query's other filters on the column are not missed.
    """
    equal = [found for found in filters if found.op == "="]
    if not equal or not shares_values(equal[0].column.name, [v for v, _ in stored]):
        return []
    match = _any_of([_matches(found) for found in equal])
    texts = list(dict.fromkeys(found.text for found in equal if any(_matches(found)(v) for v, _ in stored)))
    words = [_WORD_RE.findall(text) for text in texts]
    places = [(ws, at) for ws in words for at in range(len(ws))]
    rows = [(v, n) for v, n in stored if not (match(v) or (covered and covered(v)))]
    tokens = _abbreviation_rows(rows, lambda token, parts, i: any(
        _in_place_of(token, parts, i, ws, at) for ws, at in places
    ))
    if not tokens:
        return []
    found = equal[0]
    shown = [_quoted(text) for text in texts[:CLOSEST_SHOWN]]
    if len(texts) > CLOSEST_SHOWN:
        shown.append(f"and {len(texts) - CLOSEST_SHOWN} more")
    name = format_name(found.column.name)
    clause = f"{name} = {shown[0]}" if len(texts) == 1 else f"{name} IN ({', '.join(shown)})"
    kinds = [(f"with {_quoted(token)} as a word", rows) for token, rows in tokens.items()]
    return [_widen_note(found.table, clause, sum(n for v, n in stored if match(v)), kinds, complete)]


def _adapter(source: Source):
    """The statistics adapter of ``source``, with the profiler's cap on the bytes a BigQuery query may bill."""
    return get_adapter(source, get_stats_store().profiler.max_bytes_billed)


_VALUES: weakref.WeakKeyDictionary[Source, dict[tuple[str, str, Any], tuple[list[tuple[str, int]], bool] | None]] = (
    weakref.WeakKeyDictionary()
)


async def stored_values(source: Source, table: str, column: ColumnStats,
                        stats: TableStats | None = None) -> tuple[list[tuple[str, int]], bool] | None:
    """
    A text column's stored values with their row counts, most frequent
    first, and whether that is all of them: the profile's list when it is
    complete, else up to ``VALUES_READ`` read by one query, cached per
    profile of the table.
    """
    if column.values and column.values_complete and all(isinstance(n, int) for _, n in column.values):
        return [(str(v), int(n)) for v, n in column.values], True
    cache = _VALUES.setdefault(source, {})
    key = (table, column.name, (stats.fingerprint or stats.computed_at) if stats else None)
    if key in cache:
        return cache[key]
    adapter = _adapter(source)
    q = quote_identifier(column.name, adapter.dialect)
    sql = adapter.limit(
        f"SELECT {q} AS lumen_v, COUNT(*) AS lumen_n FROM {adapter.relation(table)} WHERE {q} IS NOT NULL "
        f"GROUP BY {q} ORDER BY lumen_n DESC, lumen_v", VALUES_READ + 1,
    )
    try:
        frame = await _run(adapter, sql, adapter.params(table))
        values = [(str(v), int(n)) for v, n in zip(frame.iloc[:, 0], frame.iloc[:, 1], strict=False)]
        cache[key] = values[:VALUES_READ], len(values) <= VALUES_READ
    except Exception:
        cache[key] = None
    return cache[key]


@dataclass(frozen=True)
class MissedValueMatch:
    """A text filter value that matched no rows, along with matched real stored value(s)."""

    table: str
    column: str
    query_value: str
    matched_value: str | None
    reason: str
    count: int
    candidates: tuple[tuple[str, int], ...] = ()


def _value_index(source: Source, table: str, context: Mapping[str, Any] | None) -> tuple[Any, str, list[str]] | None:
    """
    The project's table cards, ``source``'s ref and the cards the session
    may read, or None unless it may read ``table`` and the index is fresh
    for ``source``.
    """
    if not context:
        return None
    from ..flowdash.access import can_access_source, can_access_table
    from ..flowdash.nodes import SOURCES_KEY
    from ..flowdash.table_cards import TABLE_CARDS_KEY, ProjectTableCards

    manager = context.get(TABLE_CARDS_KEY)
    if not isinstance(manager, ProjectTableCards):
        return None
    sources = context.get(SOURCES_KEY) or {}
    source_ref = next((ref for ref, src in sources.items() if src is source), None)
    if source_ref is None:
        return None
    if not (can_access_source(source, context) and can_access_table(source, table, context)):
        return None
    if not manager.is_source_fresh(source_ref, source, context):
        return None
    allowed = manager.allowed_cards_for(context, source_filter=source_ref, assistant=True, include_documents=False)
    return manager, source_ref, allowed


def _indexed_values(
    source: Source,
    table: str,
    column: str,
    context: Mapping[str, Any] | None,
) -> tuple[list[tuple[str, int]], bool, Any] | None:
    """The categorical values of ``column`` indexed in the project's ``ValueIndex``, when they may be shared."""
    if (found := _value_index(source, table, context)) is None:
        return None
    manager, source_ref, allowed = found
    entry = manager.values.get_values(source_ref, table, column, allowed_cards=allowed)
    if entry is None:
        return None
    values, complete, _ = entry
    if not shares_values(column, [v for v, _ in values[:25]]):
        return None
    return values, complete, manager.index.semantic


def _fallback_table_stats(source: Source, table: str, context: Mapping[str, Any] | None = None) -> TableStats | None:
    """
    Schema-only ``TableStats`` for an unprofiled table, so its text filters
    can be checked against indexed values: from the schema ``source``
    already holds in memory, else from the columns the ``ValueIndex`` has
    values for. It never queries the source, and its ``SCHEMA`` method
    keeps it from passing as an exact profile.
    """
    schema = (getattr(source, "_schema_cache", None) or {}).get(table)
    if not isinstance(schema, Mapping):
        found = _value_index(source, table, context)
        if found is None:
            return None
        manager, source_ref, allowed = found
        schema = {name: {"type": "string"} for name in manager.values.indexed_columns(source_ref, table, allowed_cards=allowed)}
    cols = []
    for name, spec in schema.items():
        if name == "__len__" or not isinstance(spec, Mapping):
            continue
        raw_type = str(spec.get("type") or "")
        low = raw_type.lower()
        kind = (
            "string" if low in ("string", "enum", "object", "category") or any(h in low for h in ("char", "text"))
            else "numeric" if low in ("integer", "number") or any(h in low for h in ("int", "float", "double", "dec"))
            else "other"
        )
        cols.append(ColumnStats(name=str(name), kind=kind, type=raw_type))
    return TableStats(table=table, method=SCHEMA, columns=cols) if cols else None


async def _value_exists(source: Source, table: str, column: str, found: TextFilter) -> bool | None:
    """Bounded existence probe for an equality filter when the indexed value list is incomplete.

    Returns ``True`` if at least one row matches ``found``, ``False`` if confirmed absent,
    or ``None`` if the probe cannot run (caller must fail safe and skip auto-retry).
    """
    if found.op != "=":
        return None
    adapter = _adapter(source)
    dialect = None if adapter.dialect in (None, "any") else adapter.dialect
    q = quote_identifier(column, adapter.dialect)
    lit = exp.Literal.string(found.text).sql(dialect=dialect)
    lhs = f"RTRIM({q})" if found.padded else q
    rhs = f"RTRIM({lit})" if found.padded else lit
    if found.caseless:
        lhs = f"LOWER({lhs})"
        rhs = f"LOWER({rhs})"
    sql = adapter.limit(f"SELECT 1 FROM {adapter.relation(table)} WHERE {lhs} = {rhs}", 1)
    try:
        frame = await _run(adapter, sql, adapter.params(table))
        return bool(frame is not None and len(frame) > 0)
    except Exception:
        return None


async def find_value_mismatches(
    source: Source,
    sql: str,
    frame: Any,
    stats_of: Callable[[str], TableStats | None],
    shown: Disclosure | None = None,
    *,
    context: Mapping[str, Any] | None = None,
) -> list[MissedValueMatch]:
    """Identify text filter mismatches on an empty/zero result and match them to stored values."""
    if not shares_values() or (shown is not None and not (shown.labels and shown.values)):
        return []
    if not answer_notes(frame, shown):
        return []
    dialect = getattr(source, "dialect", None)
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except Exception:
        return []
    if tree is None:
        return []
    thread_bound = getattr(source, "_thread_bound", False)
    listed = _listed(source) if thread_bound else await asyncio.to_thread(_listed, source)
    tables = _read_tables(tree, listed)
    if context is not None:
        from ..flowdash.access import can_access_table
    stats: dict[str, TableStats] = {}
    for table in set(tables.values()):
        if context is not None and not can_access_table(source, table, context):
            return []
        found = stats_of(table)
        if found is None:
            found = await asyncio.to_thread(_fallback_table_stats, source, table, context)
        if found is not None:
            stats[table] = found
    if not stats:
        return []
    lineage = Lineage(tree, source, stats, dialect, tables=tables)
    by_column: dict[tuple[str, str], list[TextFilter]] = {}
    for found in text_filters(tree, lineage, dialect):
        if found.op in ("=", "LIKE", "ILIKE") and shares_values(found.column.name):
            by_column.setdefault((found.table, found.column.name), []).append(found)

    mismatches: list[MissedValueMatch] = []
    for (table, col_name), filters in list(by_column.items())[:FILTERED_COLUMNS]:
        semantic = None
        indexed = await asyncio.to_thread(_indexed_values, source, table, col_name, context) if context else None
        if indexed is not None:
            values, complete, semantic = indexed
        elif stats[table].method == EXACT:
            loaded = await stored_values(source, table, filters[0].column, stats[table])
            if loaded is None:
                continue
            values, complete = loaded
        else:
            continue
        if not values or not shares_values(col_name, [v for v, _ in values]):
            continue
        counts = dict(values)
        for found in filters:
            if any(_matches(found)(v) for v in counts):
                continue
            if not complete:
                # When the distinct-value list is capped (>500 values), verify the filtered value
                # is truly absent in the table before suggesting a replacement.
                exists = await _value_exists(source, table, col_name, found)
                if exists is not False:
                    continue
            query_text = found.text.strip("%_") if found.op != "=" else found.text
            if not query_text.strip():
                continue
            res = await asyncio.to_thread(
                match_value_candidates,
                query_text,
                values,
                limit=CLOSEST_SHOWN,
                semantic=semantic,
                complete=complete,
            )
            if not res.matches:
                continue
            best = res.best
            candidates = tuple((m.value, m.count) for m in res.matches)
            mismatches.append(MissedValueMatch(
                table=table,
                column=col_name,
                query_value=found.text,
                matched_value=best.value if best is not None else None,
                reason=best.reason if best is not None else res.matches[0].reason,
                count=best.count if best is not None else res.matches[0].count,
                candidates=candidates,
            ))
    return mismatches


def _has_text_filter_candidate(tree: exp.Expression) -> bool:
    """Whether ``tree`` has any non-negated =, IN, LIKE or ILIKE comparing against a string literal."""
    for node in tree.find_all(exp.EQ, exp.In, exp.Like, exp.ILike):
        if isinstance(node.parent, exp.Not):
            continue
        if isinstance(node, exp.EQ):
            if _string(node.this) is not None or _string(node.expression) is not None:
                return True
        elif isinstance(node, exp.In):
            if node.expressions and all(_string(v) is not None for v in node.expressions):
                return True
        elif _string(node.expression) is not None:
            return True
    return False


async def query_notes(source: Source, sql: str, frame: Any,
                      stats_of: Callable[[str], TableStats | None], shown: Disclosure | None = None,
                      *, context: Mapping[str, Any] | None = None,
                      _answer_empty: bool | None = None) -> list[str]:
    """
    The facts a query's result is reported with, beyond ``answer_notes``:
    where the dates it reads end, when it reads today's date, and which of
    its text filters miss stored values. Text filters are checked on tables
    small enough to have exact statistics or indexed categorical values, on
    at most ``FILTERED_COLUMNS`` columns, with at most one cached query each.
    Every note quotes values, so while ``shown`` or data sharing withholds
    them the query is neither parsed nor its source asked for its tables,
    which it lists off the event loop.
    """
    if not shares_values() or (shown is not None and not (shown.labels and shown.values)):
        return []
    dialect = getattr(source, "dialect", None)
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except Exception:
        return []
    if tree is None:
        return []
    reads_today = _reads_today(tree)
    has_text = _has_text_filter_candidate(tree)
    is_empty = bool(answer_notes(frame, shown)) if _answer_empty is None else _answer_empty
    if not (reads_today or has_text or is_empty):
        return []
    thread_bound = getattr(source, "_thread_bound", False)
    listed = _listed(source) if thread_bound else await asyncio.to_thread(_listed, source)
    tables = _read_tables(tree, listed)
    stats: dict[str, TableStats] = {}
    has_profile: set[str] = set()
    for table in set(tables.values()):
        found = stats_of(table)
        if found is not None:
            stats[table] = found
            has_profile.add(table)
        elif context is not None:
            fallback = await asyncio.to_thread(_fallback_table_stats, source, table, context)
            if fallback is not None:
                stats[table] = fallback
    lineage = Lineage(tree, source, stats, dialect, tables=tables)
    notes = []
    if reads_today:
        notes += relative_date_notes(tree, lineage)
    if not notes and is_empty:
        notes += span_notes(lineage)
    if not has_text:
        return list(dict.fromkeys(notes))
    by_column: dict[tuple[str, str], list[TextFilter]] = {}
    indexed_cache: dict[tuple[str, str], tuple[list[tuple[str, int]], bool, Any] | None] = {}
    for found in text_filters(tree, lineage, dialect):
        tstats = stats[found.table]
        if not shares_values(found.column.name):
            continue
        col_key = (found.table, found.column.name)
        if found.table in has_profile and tstats.method == EXACT:
            by_column.setdefault(col_key, []).append(found)
        elif context is not None:
            if col_key not in indexed_cache:
                indexed_cache[col_key] = await asyncio.to_thread(_indexed_values, source, found.table, found.column.name, context)
            if indexed_cache[col_key] is not None:
                by_column.setdefault(col_key, []).append(found)
    for (table, col_name), filters in list(by_column.items())[:FILTERED_COLUMNS]:
        col_key = (table, col_name)
        if col_key not in indexed_cache and context is not None:
            indexed_cache[col_key] = await asyncio.to_thread(_indexed_values, source, table, col_name, context)
        indexed = indexed_cache.get(col_key)
        if indexed is not None:
            values = (indexed[0], indexed[1])
        else:
            values = await stored_values(source, table, filters[0].column, stats[table])
        if values is None:
            continue
        covered = _any_of([_matches(found) for found in filters])
        for found in filters:
            notes += filter_notes(found, *values, covered=covered)
        if any(found.op == "=" for found in filters):
            # Rows a pattern on the column is already told it misses are not reported again for its = filters.
            widened = {v for found in filters for rows in _pattern_abbreviations(found, values[0]).values() for v, _ in rows}
            notes += equal_notes(filters, *values, covered=_any_of([covered, widened.__contains__]))
    return list(dict.fromkeys(notes))
