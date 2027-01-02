from __future__ import annotations

import datetime as dt
import math
import pathlib
import re

from copy import deepcopy
from functools import lru_cache
from typing import ClassVar

import numpy as np
import pandas as pd
import param  # type: ignore
import sqlglot

from sqlglot import parse
from sqlglot.dialects.dialect import Dialect
from sqlglot.expressions import (
    LT, Alias, ArrayAgg, Boolean, Column, Count, Distinct, Expression, Func,
    Identifier, Limit, Literal as SQLLiteral, Max, Min, Null, Ordered, Pivot,
    ReadCSV, Select, Semicolon, Star, Subquery, Table, TableAlias, TableSample,
    Var, and_, func, or_, replace_placeholders, select, to_identifier,
)

from ..config import SOURCE_TABLE_SEPARATOR
from ..util import detect_file_encoding
from .base import (
    Range, Transform, _is_missing, _is_range, parse_conditions,
    spec_conditions,
)

# Register into _classes when available so accessing Dialect.classes does not
# eagerly import every sqlglot dialect (and sqlglot.optimizer.annotate_types).
_dialect_classes = getattr(Dialect, '_classes', None)
if _dialect_classes is None:
    _dialect_classes = Dialect.classes
_dialect_classes['postgresql'] = Dialect.get('postgres')
_dialect_classes['mssql'] = Dialect.get('tsql')

#: Dialects known to support aggregating distinct values into an array, i.e.
#: `ARRAY_AGG(DISTINCT col)`, which `SQLSchemaStats` depends on.
#:
#: Deliberately an allowlist rather than a try/except: sqlglot's default
#: `unsupported_level` only warns, so an unsupported dialect may emit SQL that
#: is silently wrong rather than raising. MySQL and SQLite have no array
#: aggregate at all (only `GROUP_CONCAT`); Redshift has only `LISTAGG` but
#: sqlglot emits `ARRAY_AGG` for it regardless; and BigQuery's `ARRAY_AGG`
#: raises at runtime on NULL input unless `IGNORE NULLS` is given.
ARRAY_AGG_DISTINCT_DIALECTS = frozenset({
    'duckdb',
    'postgres',
    'postgresql',
    'presto',
    'snowflake',
    'trino',
})


class SQLTransform(Transform):
    """
    Base class for SQL transforms using sqlglot.
    """

    comments = param.Boolean(
        default=False, doc="Whether to include comments in the output SQL")

    error_level = param.ClassSelector(
        class_=sqlglot.ErrorLevel,
        default=sqlglot.ErrorLevel.RAISE,
        doc="Error level for parsing",
    )

    identify = param.Boolean(default=False, doc="""
        Delimit all identifiers, e.g. turn `FROM database.table` into `FROM "database"."table"`.
        This is useful for dialects that don't support unquoted identifiers.""")

    optimize = param.Boolean(
        default=False, doc="""
        Whether to optimize the generated SQL query; may produce invalid results, especially with
        duckdb's read_* functions.""")

    pretty = param.Boolean(default=False, doc="Prettify output SQL, i.e. add newlines and indentation")

    read = param.String(default=None, doc="Source dialect for parsing; if None, automatically detects")

    unsupported_level = param.ClassSelector(
        class_=sqlglot.ErrorLevel,
        default=sqlglot.ErrorLevel.WARN,
        doc="When using `to_sql`, how to handle unsupported dialect features.",
    )

    write = param.String(
        default=None, doc="Target dialect for output; if None, defaults to read dialect"
    )

    __abstract = True

    def __init__(self, **params):
        for key in ["read", "write"]:
            if params.get(key) == "any":
                params[key] = None

        if params.get("read") and not params.get("write"):
            params["write"] = params["read"]
        elif not params.get("read") and params.get("write"):
            params["read"] = params["write"]
        super().__init__(**params)

    @classmethod
    def apply_to(cls, sql_in: str, **kwargs) -> str:
        """
        Calls the apply method based on keyword arguments passed to define transform.

        Parameters
        ----------
        sql_in: SQL Select statement to input to transformation.

        Returns
        -------
        SQL statement after application of transformation.
        """
        return cls(**kwargs).apply(sql_in)

    def apply(self, sql_in: str) -> str:
        """
        Given an SQL statement, manipulate it, and return a new SQL statement.

        Parameters
        ----------
        sql_in: string
            The initial SQL query to be manipulated.

        Returns
        -------
        string
            New SQL query derived from the above query.
        """
        return self.to_sql(self.parse_sql(sql_in))

    def parse_sql(self, sql_in: str) -> Expression:
        """
        Parse SQL string into sqlglot AST.

        Parameters
        ----------
        sql_in: string
            SQL string to parse

        Returns
        -------
        sqlglot.Expression
            Parsed SQL expression
        """
        try:
            expressions = parse(
                sql_in,
                read=self.read,
                error_level=self.error_level,
            )
        except sqlglot.ParseError:
            # Find table name after FROM and quote it if it contains special characters
            pattern = r'FROM\s+([a-zA-Z0-9_\-\.]+)'
            quoted_sql_in = re.sub(
                pattern, lambda m: f'FROM "{m.group(1)}"', sql_in, flags=re.IGNORECASE
            )
            expressions = parse(
                quoted_sql_in,
                read=self.read,
                error_level=self.error_level,
            )

        # A comment after the final ";" parses as an empty Semicolon statement.
        expressions = [expr for expr in expressions if not isinstance(expr, Semicolon)]
        if len(expressions) > 1:
            raise ValueError(
                "Multiple SQL statements found. Please provide only a single SQL statement."
            )
        expression = expressions[0]
        return expression

    def _add_encoding_to_read_csv(self, expression: Expression) -> Expression:
        """
        Add file encoding when reading CSV files using DuckDB.

        Parameters
        ----------
        expression : Expression
            An sqlglot expression object.

        Returns
        -------
        Expression
            A modified expression that includes the file encoding.
        """
        if not isinstance(expression, ReadCSV):
            return expression
        literal = expression.find(SQLLiteral) or SQLLiteral()
        if pathlib.Path(literal.this).suffix.lower() != ".csv" or "encoding" in literal.this:
            return expression
        expr = deepcopy(expression)
        encoding = detect_file_encoding(file_obj=literal.this)
        expr.find(ReadCSV).find(SQLLiteral).replace(
            Identifier(this=f"'{literal.this}', encoding='{encoding}'", is_string=literal.is_string)
        )
        return expr

    def _to_subquery(self, expression: Expression, alias: str = "subquery") -> Expression:
        """
        Convert an expression to a subquery, handling Alias expressions that don't have .subquery().

        Parameters
        ----------
        expression : Expression
            The expression to convert to a subquery
        alias : str, optional
            Alias for the subquery. Always aliased by default because SQL Server
            rejects a derived table in FROM that carries no alias.

        Returns
        -------
        Expression
            A subquery expression
        """
        if isinstance(expression, Alias):
            # Alias expressions are already suitable for use as subqueries
            return expression
        if isinstance(expression, Pivot):
            # DuckDB's top-level PIVOT/UNPIVOT statement is not a Query and has no .subquery().
            return Subquery(this=expression, alias=TableAlias(this=to_identifier(alias)))
        return expression.subquery(alias)

    def to_sql(self, expression: Expression) -> str:
        """
        Convert sqlglot expression back to SQL string.

        Parameters
        ----------
        expression: sqlglot.Expression
            Expression to convert to SQL

        Returns
        -------
        string
            SQL string representation
        """
        if self.optimize:
            from sqlglot.optimizer import optimize

            # No schema is available here, and sqlglot >= 30.22 raises on any
            # column it cannot resolve without one.
            expression = optimize(
                expression, dialect=self.read, validate_qualify_columns=False
            )

        expression = self._add_encoding_to_read_csv(expression=expression)

        return expression.sql(
            comments=self.comments,
            dialect=self.write,
            identify=self.identify,
            pretty=self.pretty,
            unsupported_level=self.unsupported_level,
        )


class SQLFormat(SQLTransform):
    """
    Format SQL expressions with parameterized replacements.

    This transform allows for replacing placeholders in SQL queries using
    either Python string format-style placeholders {name} or sqlglot-style
    placeholders :name.
    """

    parameters = param.Dict(default={}, doc="""
        Dictionary of parameter names and values to replace in the SQL template.""")

    transform_type: ClassVar[str] = 'sql_format'

    def apply(self, sql_in: str) -> str:
        """
        Apply the formatting to the input SQL, replacing placeholders with values.

        Parameters
        ----------
        sql_in : str
            The input SQL query to format. This is used as a base query that will
            have the formatted sql_expr applied to it, typically as a subquery.

        Returns
        -------
        str
            The formatted SQL query with all placeholders replaced.
        """
        sql_template = re.sub(r'\{(\w+)\}', r':\1', sql_in)
        expression = self.parse_sql(sql_template)
        if self.parameters:
            parameters = {}
            for k, v in self.parameters.items():
                if isinstance(v, str):
                    parameters[k] = Identifier(this=v, quoted=self.identify)
                else:
                    parameters[k] = v
            replaced_expression = replace_placeholders(expression, **parameters)
        else:
            replaced_expression = expression
        return self.to_sql(replaced_expression,)


def _alias(name: str) -> Identifier | None:
    # An empty Identifier renders as AS "" under identify=True, which is invalid SQL
    return Identifier(this=name) if name else None


class SQLSelectFrom(SQLFormat):

    sql_expr = param.String(
        default="SELECT * FROM {table}",
        doc="""
        The SQL expression to use if the sql_in does NOT
        already contain a SELECT statement.""",
    )

    tables = param.ClassSelector(
        default=None,
        class_=(list, dict),
        doc="""
        Dictionary of tables to replace or use in the SQL expression.
        If None, the original table will be used.""",
    )

    transform_type: ClassVar[str] = "sql_select_from"

    def apply(self, sql_in: str) -> str:
        try:
            expression = self.parse_sql(sql_in)
        except sqlglot.ParseError:
            # The expression has no SELECT statement, and invalid characters
            # e.g. read_parquet("/path/to/file.parquet"); so we need to quote
            expression = Table(this=Identifier(this=sql_in, quoted=True))

        # A bare table name that does not round-trip was mis-parsed as an
        # expression, e.g. 'data/life-expectancy.csv' becomes
        # 'data / life-expectancy.csv' and '2014_sales' becomes '2014 AS _sales'.
        # A table function is exempt because keyword arguments are reprinted
        # with spaces, e.g. nullstr='NA' becomes nullstr = 'NA'.
        if (
            not list(expression.find_all(Select))
            and not isinstance(expression, Func)
            and expression.sql().strip().lower() != sql_in.strip().lower()
        ):
            expression = Table(this=Identifier(this=sql_in, quoted=True))

        tables = {}

        # one word table names may be classified as a Column
        existing_tables = list(expression.find_all(Table)) or expression.find_all(
            Column
        )
        if isinstance(self.tables, list):
            for existing_table, renamed_table in zip(existing_tables, self.tables, strict=False):
                if isinstance(renamed_table, Table):
                    tables[existing_table] = renamed_table
                else:
                    tables[existing_table] = Table(
                        this=Identifier(this=renamed_table),
                        alias=_alias(existing_table.alias),
                    )

        else:
            for renamed_key, renamed_value in (self.tables or {}).items():
                if isinstance(renamed_key, Table) and isinstance(renamed_value, Table):
                    tables[renamed_key] = renamed_value
                elif isinstance(renamed_key, Table):
                    tables[renamed_key] = Table(
                        Identifier(this=renamed_value),
                        alias=_alias(renamed_key.alias),
                    )
                elif isinstance(renamed_value, Table):
                    tables[
                        Table(
                            this=renamed_key, alias=_alias(renamed_value.alias)
                        )
                    ] = renamed_value
                else:
                    alias = next(
                        (
                            existing_table.alias
                            for existing_table in existing_tables
                            if renamed_key == str(existing_table.this)
                        ),
                        "",
                    )
                    key_table = Table(
                        this=Identifier(this=renamed_key),
                        alias=_alias(alias),
                    )
                    # Try to parse renamed_value as SQL if it looks like a SQL expression
                    value_expr = None
                    if isinstance(renamed_value, str) and (
                        renamed_value.strip().upper().startswith('SELECT') or
                        ' FROM ' in renamed_value.upper()
                    ):
                        try:
                            value_expr = self.parse_sql(renamed_value).subquery(alias=alias or renamed_key)
                        except Exception:
                            pass
                    # Default: treat as table name
                    if value_expr is None:
                        value_expr = Table(
                            this=Identifier(this=renamed_value),
                            alias=_alias(alias),
                        )
                    tables[key_table] = value_expr

        if expression.find(Select) is not None:
            # if no tables to replace, just return the SQL
            if not tables:
                return sql_in
            # if Select is found, replace tables
            name_mapping = {key.name: value for key, value in tables.items()}
            replaced_expression = expression.transform(
                lambda node: name_mapping[node.name] if isinstance(node, Table) and node.name in name_mapping else node
            )
            return self.to_sql(replaced_expression)

        # if Select is NOT found, use the default sql_expr
        # and if tables are provided, use that table
        # else use the sql_in turned into expression (which should be a table)
        table = next(iter(tables.values()), expression)
        self.parameters = {"table": table}
        return super().apply(self.sql_expr)


class SQLGroupBy(SQLTransform):
    """
    Performs a Group-By and aggregation
    """

    by = param.List(doc="Columns to group by.")

    aggregates = param.Dict(doc="""
        Mapping of aggregate functions to use to which column(s) to use them on,
        e.g. {"AVG": "col1", "SUM": ["col1", "col2"]}.""")

    transform_type: ClassVar[str] = 'sql_group_by'

    def apply(self, sql_in: str) -> str:
        if not self.aggregates:
            raise ValueError(
                'SQLGroupBy transform requires at least one aggregate function to be specified.'
            )
        elif not self.by:
            return sql_in

        subquery = self._to_subquery(self.parse_sql(sql_in))
        aggs = []
        for agg, cols in self.aggregates.items():
            for col in [cols] if isinstance(cols, str) else cols:
                aggs.append(f'{agg}({col}) AS {col}')
        expression = select(*self.by, *aggs).from_(subquery).group_by(*self.by)
        return self.to_sql(expression)


@lru_cache(maxsize=1024)
def _parsed_expression(text: str, dialect: str | None) -> Expression:
    """
    A metric's measure, dimension or condition parsed, shared by every
    aggregation that uses it: copy it before changing it.
    """
    return sqlglot.parse_one(text, read=dialect)


def _metric_aggregate_key(
    transform: MetricAggregate, sql_in: str,
) -> tuple | None:
    if type(transform) is not MetricAggregate:
        return None
    try:
        key = (
            sql_in,
            transform.read,
            transform.write,
            transform.identify,
            transform.pretty,
            transform.comments,
            transform.optimize,
            transform.unsupported_level,
            transform.error_level,
            tuple((name, expr) for name, expr in transform.dimensions),
            tuple((name, expr) for name, expr in transform.measures),
            tuple(transform.where),
            tuple((name, bool(desc)) for name, desc in transform.order_by),
            transform.limit,
        )
        hash(key)
    except (TypeError, ValueError):
        return None
    return key


@lru_cache(maxsize=1024)
def _compile_metric_aggregate(
    sql_in: str,
    read: str | None,
    write: str | None,
    identify: bool,
    pretty: bool,
    comments: bool,
    optimize_flag: bool,
    unsupported_level: sqlglot.ErrorLevel,
    error_level: sqlglot.ErrorLevel,
    dimensions: tuple[tuple[str, str], ...],
    measures: tuple[tuple[str, str], ...],
    where: tuple[str, ...],
    order_by: tuple[tuple[str, bool], ...],
    limit: int | None,
) -> str:
    transform = MetricAggregate(
        read=read, write=write, identify=identify, pretty=pretty,
        comments=comments, optimize=optimize_flag,
        unsupported_level=unsupported_level, error_level=error_level,
    )
    return transform._compile(sql_in, dimensions, measures, where, order_by, limit)


class MetricAggregate(SQLTransform):
    """
    Aggregates the input query by named expressions, as a metric defines
    them: ``SELECT <dimensions>, <measures> FROM (<input>) WHERE <where>
    GROUP BY <dimensions> ORDER BY ... LIMIT n``. Unlike ``SQLGroupBy`` an
    output column may be any expression, e.g. ``SUM(t_cap) / 1000 AS
    capacity_mw``.

    The expressions and conditions are SQL in the ``read`` dialect, built
    by the caller from parsed expressions and typed literals, never from
    text a request supplied.
    """

    dimensions = param.List(default=[], doc="""
        ``[name, expression]`` of each column grouped by, in output order.""")

    measures = param.List(default=[], doc="""
        ``[name, expression]`` of each aggregate column, after the dimensions.""")

    where = param.List(default=[], doc="Conditions on the input's rows, combined with AND.")

    order_by = param.List(default=[], doc="``[name, descending]`` of each output column sorted by.")

    limit = param.Integer(default=None, allow_None=True, doc="Rows returned at most.")

    columns = param.List(default=[], doc="""
        The columns of the input, which conditions added before this
        transform may filter on although the output does not have them.""")

    temporal = param.List(default=[], doc="""
        The output columns holding truncated dates or times, which an engine
        without a timestamp type, such as SQLite, returns as text.""")

    transform_type: ClassVar[str] = 'sql_metric_aggregate'

    def _compile(
        self, sql_in: str, dimensions, measures, where, order_by, limit: int | None,
    ) -> str:
        def parsed(text: str) -> Expression:
            return _parsed_expression(text, self.read).copy()

        subquery = self._to_subquery(self.parse_sql(sql_in), "metric_base")
        selects = [parsed(expr).as_(name, quoted=True, copy=False) for name, expr in (*dimensions, *measures)]
        expression = select(*selects, copy=False).from_(subquery, copy=False)
        if where:
            expression = expression.where(and_(*(parsed(condition) for condition in where), copy=False), copy=False)
        if dimensions:
            expression = expression.group_by(*(parsed(expr) for _, expr in dimensions), copy=False)
        if order_by:
            expression = expression.order_by(*(
                Ordered(this=Column(this=Identifier(this=name, quoted=True)), desc=bool(desc), nulls_first=False)
                for name, desc in order_by
            ), copy=False)
        if limit is not None:
            expression = expression.limit(limit, copy=False)
        return self.to_sql(expression)

    def apply(self, sql_in: str) -> str:
        if not (self.dimensions or self.measures):
            raise ValueError("MetricAggregate needs at least one dimension or measure.")
        if (key := _metric_aggregate_key(self, sql_in)) is not None:
            return _compile_metric_aggregate(*key)
        return self._compile(sql_in, self.dimensions, self.measures, self.where, self.order_by, self.limit)

    def input_rows(self, field: str, sql_in: str) -> str | None:
        """
        The rows of the input the conditions keep, which hold ``field`` when
        it is one of the input's ``columns``, e.g. to read the values a
        filter before the aggregation can match; None for any other field.
        """
        if field not in self.columns:
            return None
        expression = select("*").from_(self._to_subquery(self.parse_sql(sql_in), "metric_base"))
        if self.where:
            expression = expression.where(and_(*(sqlglot.parse_one(c, read=self.read) for c in self.where)))
        return self.to_sql(expression)


class SQLLimit(SQLTransform):
    """
    Performs a LIMIT SQL operation on the query.
    If the query already has a LIMIT clause, it will only be applied if the
    existing limit is less than the new limit.
    """

    limit = param.Integer(default=1000, allow_None=True, doc="Limit on the number of rows to return")

    transform_type: ClassVar[str] = 'sql_limit'

    def apply(self, sql_in: str) -> str:
        if self.limit is None:
            return sql_in
        return self.apply_parsed(self.parse_sql(sql_in), sql_in)

    def apply_parsed(self, parsed_expression: Expression, sql_in: str) -> str:
        """``apply`` on ``sql_in`` already parsed, for a caller that reads the parsed statement too."""
        if self.limit is None:
            return sql_in
        existing_limit = parsed_expression.args.get("limit")
        if existing_limit is not None:
            limit_expr = existing_limit.expression
            if isinstance(limit_expr, SQLLiteral) and limit_expr.is_int:
                if int(limit_expr.this) < self.limit:
                    # if existing limit is less than the new limit
                    # do not modify the original query
                    return sql_in
            elif not (isinstance(limit_expr, (Column, Var)) and limit_expr.name.upper() == "ALL"):
                # Non-literal dynamic limits (e.g. LIMIT ?, LIMIT 5 + 5) may be
                # smaller at runtime than self.limit; wrap so the smaller cap holds.
                subquery = self._to_subquery(parsed_expression)
                expression = select("*").from_(subquery).limit(self.limit)
                return self.to_sql(expression)

        # Limiting in place keeps the query engines quote in error messages
        # identical to the one that was written.
        if isinstance(parsed_expression, Select) and (existing_limit is None or isinstance(existing_limit, Limit)):
            return self.to_sql(parsed_expression.limit(self.limit))

        subquery = self._to_subquery(parsed_expression)
        expression = select("*", copy=False).from_(subquery, copy=False).limit(self.limit, copy=False)
        return self.to_sql(expression)


class SQLDistinct(SQLTransform):

    columns = param.List(default=[], doc="Columns to return distinct values for.")

    transform_type: ClassVar[str] = 'sql_distinct'

    def apply(self, sql_in: str) -> str:
        if not self.columns:
            return sql_in

        subquery = self._to_subquery(self.parse_sql(sql_in))
        expression = select(
            *[Identifier(this=col, quoted=True) for col in self.columns], copy=False
        ).from_(subquery, copy=False).distinct(copy=False)
        return self.to_sql(expression)


class SQLCount(SQLTransform):

    transform_type: ClassVar[str] = 'sql_count'

    def apply(self, sql_in: str) -> str:
        subquery = self._to_subquery(self.parse_sql(sql_in))
        expression = select("COUNT(*) as count", copy=False).from_(subquery, copy=False)
        return self.to_sql(expression)


class SQLMinMax(SQLTransform):

    columns = param.List(default=[], doc="Columns to return min/max values for.")

    transform_type: ClassVar[str] = 'sql_minmax'

    def apply(self, sql_in: str) -> str:
        if not self.columns:
            return sql_in

        subquery = self._to_subquery(self.parse_sql(sql_in))
        minmax = []
        for col in self.columns:
            quoted = self.identify or bool(re.search(r'\W', col))
            for agg_func in (Min, Max):
                alias = Identifier(this=(col + f"_{agg_func.__name__.lower()}"), quoted=quoted)
                minmax.append(
                    agg_func(this=Column(this=Identifier(this=col, quoted=quoted))).as_(alias, copy=False)
                )
        expression = select(*minmax, copy=False).from_(subquery, copy=False)
        return self.to_sql(expression)


class SQLSchemaStats(SQLTransform):
    """
    Computes every statistic required to describe a table in one query.

    `BaseSQLSource.get_schema` otherwise issues one `SELECT DISTINCT` per
    categorical column plus separate count and min/max queries, so a wide
    table costs one round trip per column. Folding them into a single
    aggregate SELECT reduces that to one round trip and one scan, which
    matters most for remote backends where each query is network latency
    (and, on metered warehouses, billed separately).

    Aliases are positional (`__enum_0`, `__min_0`, ...) rather than derived
    from column names, so they can neither collide with a real column nor
    exceed a dialect's identifier length limit.

    Requires a dialect that supports aggregating distinct values into an
    array; see `ARRAY_AGG_DISTINCT_DIALECTS`.
    """

    enum_columns = param.List(default=[], doc="""
        Columns to collect the distinct values of.""")

    minmax_columns = param.List(default=[], doc="""
        Columns to compute the minimum and maximum of.""")

    transform_type: ClassVar[str] = 'sql_schema_stats'

    count_alias: ClassVar[str] = '__count'

    def apply(self, sql_in: str) -> str:
        subquery = self._to_subquery(self.parse_sql(sql_in))
        aggregates: list[Expression] = [
            Count(this=Star()).as_(Identifier(this=self.count_alias, quoted=True), copy=False)
        ]
        for i, col in enumerate(self.enum_columns):
            column = Column(this=Identifier(this=col, quoted=True))
            aggregates.append(
                ArrayAgg(this=Distinct(expressions=[column])).as_(
                    Identifier(this=self.enum_alias(i), quoted=True), copy=False
                )
            )
            # Dialects disagree on whether an array aggregate retains NULLs
            # (and BigQuery rejects them outright), so count the non-null
            # values instead and reinstate NULL from the row count.
            aggregates.append(
                Count(this=column.copy()).as_(
                    Identifier(this=self.nonnull_alias(i), quoted=True), copy=False
                )
            )
        for i, col in enumerate(self.minmax_columns):
            column = Column(this=Identifier(this=col, quoted=True))
            aggregates.append(
                Min(this=column).as_(Identifier(this=self.min_alias(i), quoted=True), copy=False)
            )
            aggregates.append(
                Max(this=column.copy()).as_(Identifier(this=self.max_alias(i), quoted=True), copy=False)
            )
        expression = select(*aggregates, copy=False).from_(subquery, copy=False)
        return self.to_sql(expression)

    @classmethod
    def enum_alias(cls, index: int) -> str:
        return f'__enum_{index}'

    @classmethod
    def nonnull_alias(cls, index: int) -> str:
        return f'__nonnull_{index}'

    @classmethod
    def min_alias(cls, index: int) -> str:
        return f'__min_{index}'

    @classmethod
    def max_alias(cls, index: int) -> str:
        return f'__max_{index}'


class SQLColumns(SQLTransform):

    columns = param.List(default=[], doc="Columns to return.")

    transform_type: ClassVar[str] = 'sql_columns'

    def apply(self, sql_in: str) -> str:
        if not self.columns:
            return sql_in

        subquery = self._to_subquery(self.parse_sql(sql_in))
        expression = select(*self.columns).from_(subquery)
        return self.to_sql(expression)


class SQLSort(SQLTransform):
    """
    Performs an ORDER BY on the query.

    Null and NaN placement follows the database engine, which does not always
    agree with `lumen.transforms.base.Sort`: pandas puts both last whichever
    way the sort runs, while DuckDB orders NaN above every value on a
    descending sort. Reach for this to have the engine do the ordering, e.g.
    ahead of an `SQLLimit` to get a real top-N query, rather than as a
    drop-in for the pandas transform.
    """

    by = param.List(default=[], doc="Columns to sort by.")

    ascending = param.ClassSelector(default=True, class_=(bool, list), doc="""
        Sort ascending vs. descending. Specify a list to give each column in
        `by` its own direction.""")

    transform_type: ClassVar[str] = 'sql_sort'

    def apply(self, sql_in: str) -> str:
        if not self.by:
            return sql_in

        ascending = (
            self.ascending if isinstance(self.ascending, list)
            else [self.ascending] * len(self.by)
        )
        subquery = self._to_subquery(self.parse_sql(sql_in))
        order = []
        for col, asc in zip(self.by, ascending, strict=True):
            quoted = self.identify or bool(re.search(r'\W', col))
            column = Column(this=Identifier(this=col, quoted=quoted)).sql(dialect=self.write)
            order.append(f'{column} {"ASC" if asc else "DESC"}')
        expression = select("*").from_(subquery).order_by(*order)
        return self.to_sql(expression)


# Aggregation methods by the name ``SQLAggregate`` takes, as SQL functions.
AGGREGATE_METHODS = {"count": "COUNT", "sum": "SUM", "mean": "AVG", "min": "MIN", "max": "MAX"}

# The output column of a count without columns, which counts rows.
COUNT_COLUMN = "count"


def _quoted_column(name: str) -> Column:
    # Names come from the input's schema, which has them as the engine spells them.
    return Column(this=to_identifier(name, quoted=True))


def _named(expression: Expression, name: str) -> Alias:
    return Alias(this=expression, alias=to_identifier(name, quoted=True))


class SQLAggregate(SQLTransform):
    """
    Groups the rows by ``by`` and aggregates ``columns`` with ``method``,
    each keeping its name, ordered by the groups. Without ``by`` the whole
    table is one group; a count without ``columns`` counts rows into a
    ``count`` column. ``size`` counts every row of a group, including those
    whose column is null, into each of ``columns``.
    """

    by = param.List(default=[], item_type=str)

    columns = param.List(default=[], item_type=str)

    method = param.Selector(default="sum", objects=[*AGGREGATE_METHODS, "size"])

    drop_null_keys = param.Boolean(default=False, doc="""
        Whether to leave out the rows whose ``by`` columns are null, as
        pandas' ``groupby`` does, rather than group them together.""")

    transform_type: ClassVar[str] = "sql_aggregate"

    def apply(self, sql_in: str) -> str:
        if self.method == "size":
            aggregates = [_named(Count(this=Star()), column) for column in self.columns or [COUNT_COLUMN]]
        elif self.columns:
            function = AGGREGATE_METHODS[self.method]
            aggregates = [_named(func(function, _quoted_column(column)), column) for column in self.columns]
        else:
            aggregates = [_named(Count(this=Star()), COUNT_COLUMN)]
        keys = [_quoted_column(column) for column in self.by]
        expression = select(*keys, *aggregates).from_(self._to_subquery(self.parse_sql(sql_in)))
        if keys and self.drop_null_keys:
            expression = expression.where(and_(*(key.copy().is_(Null()).not_() for key in keys)))
        if keys:
            expression = expression.group_by(*keys).order_by(
                *(Ordered(this=key.copy(), nulls_first=False) for key in keys)
            )
        return self.to_sql(expression)


class SQLOrder(SQLTransform):
    """
    Sorts the rows by ``by`` and keeps the first ``limit`` of them, if set.
    Unlike ``SQLLimit`` the limit is a step of the chain, so a filter added
    later filters the rows it kept rather than being placed before it.
    """

    by = param.List(default=[], item_type=str)

    descending = param.ClassSelector(default=False, class_=(bool, list), doc="""
        Whether to sort descending; a list gives each column of ``by`` its own direction.""")

    limit = param.Integer(default=None, allow_None=True)

    nulls_last = param.Boolean(default=False, doc="""
        Whether nulls sort last whichever way a column is sorted, as in
        pandas, rather than where the engine puts them.""")

    transform_type: ClassVar[str] = "sql_order"

    def apply(self, sql_in: str) -> str:
        expression = select("*").from_(self._to_subquery(self.parse_sql(sql_in)))
        if self.by:
            directions = (
                self.descending if isinstance(self.descending, list) else [self.descending] * len(self.by)
            )
            nulls = {"nulls_first": False} if self.nulls_last else {}
            expression = expression.order_by(*(
                Ordered(this=_quoted_column(column), desc=bool(desc), **nulls)
                for column, desc in zip(self.by, directions, strict=True)
            ))
        if self.limit is not None:
            expression = expression.limit(self.limit)
        return self.to_sql(expression)


class SQLSelect(SQLTransform):
    """Keeps ``columns``, in that order."""

    columns = param.List(default=[], item_type=str)

    transform_type: ClassVar[str] = "sql_select"

    def apply(self, sql_in: str) -> str:
        subquery = self._to_subquery(self.parse_sql(sql_in))
        return self.to_sql(select(*map(_quoted_column, self.columns)).from_(subquery))


# Dialects, by their SQLAlchemy or sqlglot names, without TRUE and FALSE literals.
NO_BOOLEAN_LITERALS = frozenset({"mssql", "tsql", "oracle"})


def _python_value(value):
    """
    A numpy scalar as the equivalent Python value. datetime64 and
    timedelta64 go through pandas, since ``.item()`` turns nanosecond
    precision into an integer; NaT becomes None.
    """
    if isinstance(value, (np.datetime64, np.timedelta64)):
        if np.isnat(value):
            return None
        if isinstance(value, np.datetime64):
            return pd.Timestamp(value).to_pydatetime(warn=False)
        return pd.Timedelta(value).to_pytimedelta()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _is_number(value) -> bool:
    """Whether a value has a SQL number literal, which inf and NaN do not."""
    if isinstance(value, float):
        return math.isfinite(value)
    return isinstance(value, int) and not isinstance(value, bool)


def _literal(value) -> Expression:
    """
    A filter value as a SQL literal. A number is left unquoted: DuckDB casts
    the string '2.5' to an INTEGER column's type, rounding it to 3, and SQLite
    never finds the number an aggregate returns equal to a string.
    """
    return SQLLiteral.number(value) if _is_number(value) else SQLLiteral.string(str(value))


class SQLFilterBase(SQLTransform):
    """
    Base class for SQL filtering transforms that provides common filtering logic.
    """

    boolean_literals = param.Boolean(default=True, doc="""
        Whether the engine has TRUE and FALSE literals; without them (SQL
        Server, Oracle before 23ai) boolean conditions compare with 1 and 0.""")

    def __init__(self, **params):
        if "conditions" in params:
            params["conditions"] = self._parse_conditions(params["conditions"])
        super().__init__(**params)

    @staticmethod
    def _parse_conditions(conditions: list) -> list:
        return parse_conditions(conditions)

    @staticmethod
    def _spec_conditions(conditions: list) -> list:
        return spec_conditions(conditions)

    def to_spec(self, context: dict | None = None) -> dict:
        spec = super().to_spec(context=context)
        if "conditions" in spec:
            spec["conditions"] = self._spec_conditions(spec["conditions"])
        return spec

    @staticmethod
    def _range_value_condition(column_expr: Column, value: Range) -> Expression | None:
        """Build the condition of a ``Range``; a date bound stands for its whole day."""
        if value.matches_nothing:
            return column_expr.eq(Null())
        start, start_in, end, end_in = value.bounds(temporal=True)
        lower = upper = None
        if start is not None:
            literal = _literal(start)
            lower = column_expr >= literal if start_in else column_expr > literal
        if end is not None:
            literal = _literal(end)
            upper = column_expr <= literal if end_in else column_expr < literal
        if lower is not None and upper is not None:
            if start_in and end_in:
                return column_expr.between(_literal(start), _literal(end))
            return and_(lower, upper)
        return lower if lower is not None else upper

    def _boolean(self, value: bool) -> Expression:
        return Boolean(this=value) if self.boolean_literals else SQLLiteral.number(int(value))

    @staticmethod
    def _range_condition(column_expr: Column, start, end) -> Expression | None:
        """Build a range condition where a None bound leaves that side open."""
        if start is None and end is None:
            return None
        if isinstance(start, dt.date) and not isinstance(start, dt.datetime):
            start = f"{start} 00:00:00"
        if isinstance(end, dt.date) and not isinstance(end, dt.datetime):
            end = f"{end} 23:59:59"
        if start is None:
            return column_expr <= _literal(end)
        if end is None:
            return column_expr >= _literal(start)
        return column_expr.between(_literal(start), _literal(end))

    def _build_filter_conditions(self, conditions: list) -> list:
        """
        Build sqlglot filter expressions from condition tuples.

        Parameters
        ----------
        conditions : list
            List of (column, value) tuples for filtering

        Returns
        -------
        list
            List of sqlglot filter expressions
        """
        filters = []

        for col, val in conditions:
            column_expr = Column(this=Identifier(this=col, quoted=True))

            # NumPy scalars are filtered like the equivalent Python values
            if isinstance(val, np.datetime64) and np.isnat(val):
                # NaT never compares equal, so it matches no rows (like Filter)
                filters.append(column_expr.eq(Null()))
                continue
            val = _python_value(val)
            if isinstance(val, (tuple, list)):
                # numpy booleans are left to the boolean list handling below
                val = type(val)(v if isinstance(v, np.bool_) else _python_value(v) for v in val)

            if isinstance(val, bool):
                filters.append(column_expr.eq(self._boolean(val)))
            elif _is_missing(val):
                # NaN is a missing value here, as in Filter; written out it is not valid SQL
                filters.append(column_expr.is_(Null()))
            elif isinstance(val, (int, float)):
                filters.append(column_expr.eq(SQLLiteral.number(val)))
            elif isinstance(val, str):
                filters.append(column_expr.eq(SQLLiteral.string(val)))
            elif isinstance(val, dt.datetime):
                filters.append(column_expr.eq(SQLLiteral.string(str(val))))
            elif isinstance(val, dt.date):
                start = SQLLiteral.string(f"{val} 00:00:00")
                end = SQLLiteral.string(f"{val} 23:59:59")
                filters.append(column_expr.between(start, end))
            elif isinstance(val, tuple) and len(val) == 2:
                range_filter = self._range_condition(column_expr, *val)
                if range_filter is not None:
                    filters.append(range_filter)
            elif isinstance(val, Range):
                range_filter = self._range_value_condition(column_expr, val)
                if range_filter is not None:
                    filters.append(range_filter)
            elif isinstance(val, list) and val and all(isinstance(v, (bool, np.bool_)) for v in val):
                filters.append(column_expr.isin(*[self._boolean(bool(v)) for v in val]))
            elif isinstance(val, list):
                # Booleans mixed with other values have no single SQL type, so skip them
                if any(isinstance(v, (bool, np.bool_)) for v in val):
                    self.param.warning(f"Boolean values in list condition on {col!r} column not supported. Filter query will not be applied.")
                    continue

                if any(isinstance(v, Range) for v in val) and not all(_is_range(v) for v in val):
                    self.param.warning(
                        f"Condition {val!r} on {col!r} column mixes ranges with other values. "
                        "Filter query will not be applied."
                    )
                    continue
                if all(_is_range(v) for v in val):
                    range_filters = [
                        f for f in (
                            self._range_value_condition(column_expr, v) if isinstance(v, Range)
                            else self._range_condition(column_expr, *v) for v in val
                        )
                        if f is not None
                    ]
                    if range_filters:
                        filters.append(or_(*range_filters))
                else:
                    # Handle missing values (None or NaN) separately in lists
                    non_none_values = [v for v in val if not _is_missing(v)]
                    has_none = len(non_none_values) != len(val)
                    # Numbers listed with strings are for a text column, so they stay quoted
                    numeric = all(_is_number(v) for v in non_none_values)
                    literals = [_literal(v if numeric else str(v)) for v in non_none_values]

                    if has_none and not non_none_values:
                        # All values are None
                        filters.append(column_expr.is_(Null()))
                    elif has_none:
                        # Mix of None and non-None values
                        none_filter = column_expr.is_(Null())
                        in_filter = column_expr.isin(*literals)
                        filters.append(or_(none_filter, in_filter))
                    else:
                        # No None values
                        filters.append(column_expr.isin(*literals))
            elif isinstance(val, slice):
                range_filter = self._range_condition(column_expr, val.start, val.stop)
                if range_filter is not None:
                    filters.append(range_filter)
            else:
                self.param.warning(f"Condition {val!r} on {col!r} column not understood. Filter query will not be applied.")
                continue

        return filters


class SQLFilter(SQLFilterBase):
    """
    Apply WHERE clause filtering to the entire query result.

    This transform wraps the input query in a subquery and applies filters
    to the result set.
    """

    conditions = param.List(doc="""
      List of filter conditions expressed as tuples of the column
      name and the filter value.""")

    transform_type: ClassVar[str] = 'sql_filter'

    def apply(self, sql_in: str) -> str:
        if not self.conditions:
            return sql_in

        subquery = self._to_subquery(self.parse_sql(sql_in))
        filters = self._build_filter_conditions(self.conditions)

        if not filters:
            return sql_in

        expression = select("*").from_(subquery).where(and_(*filters))
        return self.to_sql(expression)


class SQLPreFilter(SQLFilterBase):
    """
    Apply filtering conditions to source tables before executing the main query.

    This transform wraps source tables in subqueries with WHERE clauses,
    allowing filtering to be applied even when the main query doesn't select
    the filter columns.

    For example:
    Input: "SELECT n_genes FROM obs"
    With conditions: [("obs", [("obs_id", ["cell1", "cell2"])])]
    Output: "SELECT n_genes FROM (SELECT * FROM obs WHERE obs_id IN ('cell1', 'cell2'))"
    """

    conditions = param.List(doc="""
        List of filter conditions expressed as tuples of (table_name, filter_conditions)
        where filter_conditions is a list of (column_name, filter_value) tuples.
        Example: [("obs", [("obs_id", ["cell1", "cell2"])])]""")

    transform_type: ClassVar[str] = 'sql_prefilter'

    @property
    def prefilter_tables(self) -> dict[str, list[str]]:
        """
        The columns of each table the query reads, which filters on columns
        its result does not have can be pushed into. Empty unless a subclass
        knows them.
        """
        return {}

    def prefilter_where(self, table: str) -> Expression | None:
        """
        The condition this transform's own filters put on the rows of
        ``table``, one of ``prefilter_tables``, which a filter pushed into
        the same table is combined with.
        """
        return None

    @staticmethod
    def _parse_conditions(conditions: list) -> list:
        return [
            (c[0], parse_conditions(c[1])) if isinstance(c, (list, tuple)) and len(c) == 2
            and isinstance(c[1], list) else c
            for c in conditions
        ]

    @staticmethod
    def _spec_conditions(conditions: list) -> list:
        return [
            [c[0], spec_conditions(c[1])] if isinstance(c, (list, tuple)) and len(c) == 2
            and isinstance(c[1], list) else c
            for c in conditions
        ]

    def apply(self, sql_in: str) -> str:
        if not self.conditions:
            return sql_in

        try:
            expression = self.parse_sql(sql_in)

            # Build mapping of table names to filter conditions
            table_conditions = {}
            for table_name, filter_conditions in self.conditions:
                if filter_conditions:  # Only add if there are actual conditions
                    table_conditions[table_name] = filter_conditions

            if not table_conditions:
                return sql_in

            # Use transform() to replace Table nodes with filtered subqueries.
            # replace_tables() cannot handle Subquery replacements, so we walk
            # the AST directly instead.
            # Imported here: importing ``lumen.data`` loads ``lumen.sources.base``, which imports this module.
            from ..data.relations import filtered_relation

            def _replace_matching_tables(node):
                if isinstance(node, Table):
                    name = str(node.this).strip('"\'')
                    if name in table_conditions:
                        filters = self._build_filter_conditions(table_conditions[name])
                        return filtered_relation(node, and_(*filters) if filters else None)
                return node

            replaced_expression = expression.transform(_replace_matching_tables)
            return self.to_sql(replaced_expression)

        except Exception as e:
            # If transformation fails, return original SQL
            self.param.warning(f"SQLPreFilter failed to apply: {e}")
            return sql_in


class SQLOverride(SQLTransform):

    override = param.String()

    def apply(self, sql_in: str) -> str:
        return self.override


class SQLSample(SQLTransform):
    """
    Samples rows from a SQL query using TABLESAMPLE or similar functionality,
    depending on the dialect's support.
    """

    percent = param.Number(default=10.0, bounds=(0.0, 100.0), doc="""
        percent of rows to sample. Must be between 0 and 100.""")

    seed = param.Integer(default=None, allow_None=True, doc="""
        Random seed for reproducible sampling.""")

    size = param.Integer(default=None, allow_None=True, doc="""
        Absolute number of rows to sample. If specified, takes precedence over percent.""")

    sample_kwargs = param.Dict(default={}, doc="""
        Other keyword arguments, like method, bucket_numerator, bucket_denominator, bucket_field.""")

    transform_type: ClassVar[str] = 'sql_sample'

    def apply(self, sql_in: str) -> str:
        if (self.percent <= 0 or self.percent >= 100) and self.size is None:
            return sql_in

        expression = self.parse_sql(sql_in)
        dialect = self.write or self.read

        if dialect in ('sqlserver', 'duckdb') or (dialect in ('postgres', 'redshift', 'snowflake', 'bigquery')):
            return self._apply_tablesample_dialect(expression)
        elif dialect in ('mysql', 'mariadb'):
            return self._apply_mysql_dialect(expression)
        else:
            return self._apply_generic_dialect(expression)

    def _apply_tablesample_dialect(self, expression: Expression) -> str:
        subquery = self._to_subquery(expression, "subquery")

        if self.size is not None:
            sample_clause = TableSample(size=SQLLiteral(this=str(self.size), is_string=False))
        else:
            sample_clause = TableSample(percent=SQLLiteral(this=str(self.percent), is_string=False))

        if self.seed is not None:
            sample_clause.args["seed"] = SQLLiteral(this=str(self.seed), is_string=False)

        if "method" in self.sample_kwargs:
            sample_clause.args["method"] = self.sample_kwargs["method"]

        if "bucket_numerator" in self.sample_kwargs:
            sample_clause.args["bucket_numerator"] = SQLLiteral(this=str(self.sample_kwargs["bucket_numerator"]), is_string=False)

        if "bucket_denominator" in self.sample_kwargs:
            sample_clause.args["bucket_denominator"] = SQLLiteral(this=str(self.sample_kwargs["bucket_denominator"]), is_string=False)

        if "bucket_field" in self.sample_kwargs:
            sample_clause.args["bucket_field"] = Column(this=self.sample_kwargs["bucket_field"], is_string=True)

        sample_expression = Select(
            sample=sample_clause,
        ).select("*").from_(subquery)
        return self.to_sql(sample_expression)

    def _apply_mysql_dialect(self, expression: Expression) -> str:
        """Handle MySQL sampling using ORDER BY RAND() with an indexed random column."""
        subquery = self._to_subquery(expression, "subquery")

        if self.size is not None:
            rand_low = func("RAND")
            rand_high = rand_low + SQLLiteral.number(3 * self.size / 1000000)

            sample_expression = (
                select("*")
                .from_(subquery)
                .where(func("frozen_rand").between(rand_low, rand_high))
                .order_by(func("RAND"))
                .limit(self.size)
            )
        else:
            sample_expression = (
                select("*")
                .from_(subquery)
                .order_by(func("RAND"))
                .limit(
                    func("FLOOR",
                        func("COUNT", Star()) * (self.percent / 100.0)
                    )
                )
            )

        return self.to_sql(sample_expression)

    def _apply_generic_dialect(self, expression: Expression) -> str:
        """Handle sampling for generic SQL dialects."""
        subquery = self._to_subquery(expression, "subquery")

        if self.seed is not None:
            rand_func = func("RAND", SQLLiteral.number(self.seed))
        else:
            rand_func = func("RAND")

        if self.size is not None:
            sample_expression = (
                select("*")
                .from_(subquery)
                .order_by(rand_func)
                .limit(self.size)
            )
        else:
            filter_expr = LT(
                this=rand_func,
                expression=SQLLiteral.number(self.percent / 100.0)
            )
            sample_expression = (
                select("*")
                .from_(subquery)
                .where(filter_expr)
            )

        return self.to_sql(sample_expression)


class SQLRemoveSourceSeparator(SQLTransform):
    """
    Class to exclude the source and separator.
    """

    separator = param.String(default=SOURCE_TABLE_SEPARATOR, doc="""
        Separator used to split the source and table name in the SQL query.""")

    def apply(self, sql_in: str) -> str:
        """
        Exclude the source and separator from the SQL query.

        Parameters
        ----------
        sql_in: string
            The initial SQL query to be manipulated.

        Returns
        -------
        string
            New SQL query derived from the above query.
        """
        if self.separator not in sql_in:
            return sql_in

        # Simple regex approach: find all occurrences of source__@__filename and replace with filename
        # This pattern matches:
        # - Optional quotes (captured in group 1)
        # - Any non-quote/space characters followed by separator (source__@__)
        # - The filename (captured in group 2)
        # - Optional closing quote (captured in group 3)
        pattern = r'(["\']?)\b[^\s"\']*?\s*' + re.escape(self.separator) + r'\s*([^\s"\']+)(["\']?)'

        def replacer(match):
            quote_start = match.group(1)
            filename = match.group(2)
            quote_end = match.group(3)

            # If the filename contains dots and wasn't originally quoted, quote it
            if '.' in filename and not quote_start:
                return f'"{filename}"'
            else:
                return f'{quote_start}{filename}{quote_end}'

        return self.to_sql(self.parse_sql(re.sub(pattern, replacer, sql_in)))




__all__ = [name for name, obj in locals().items() if isinstance(obj, type) and issubclass(obj, SQLTransform)]
