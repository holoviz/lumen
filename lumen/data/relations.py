"""
Which relations a parsed SQL query reads, following SQL's scoping of
CTEs; shared by the access checks, the sampling that classifies a result,
the review of a query before it runs and the filters pushed into the
tables a query reads.
"""
from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping

from sqlglot import exp


def with_of(query: exp.Expression) -> exp.With | None:
    return next((arg for arg in query.iter_expressions() if isinstance(arg, exp.With)), None)


def cte_binding(table: exp.Table) -> exp.CTE | None:
    """The CTE that ``table`` reads, following SQL's scoping: a CTE sees the ones before it, a recursive one itself too."""
    name = table.name.lower()
    child, node = table, table.parent
    while node is not None:
        if isinstance(node, exp.With):
            index = node.expressions.index(child)
            visible = node.expressions[:index + 1] if node.args.get("recursive") else node.expressions[:index]
            if cte := next((c for c in visible if c.alias_or_name.lower() == name), None):
                return cte
            # The query owning the WITH clause is skipped: its body's scope does not reach into the clause.
            child, node = node.parent, node.parent.parent if node.parent is not None else None
            continue
        if (with_ := with_of(node)) is not None and child is not with_:
            if cte := next((c for c in with_.expressions if c.alias_or_name.lower() == name), None):
                return cte
        child, node = node, node.parent
    return None


def physical_tables(tree: exp.Expression) -> list[exp.Table]:
    """
    The references to stored tables in ``tree``: not a table function, nor
    a name a CTE binds in its scope. A table read inside the definition of
    a CTE of the same name is one.
    """
    return [
        table for table in tree.find_all(exp.Table)
        if isinstance(table.this, exp.Identifier) and (table.db or cte_binding(table) is None)
    ]


def written_parts(table: exp.Table) -> list[str]:
    """
    The catalog, schema and name ``table`` is written with, lowercased and
    empty where left out, as in Snowflake's ``ANALYTICS..ORDERS``.
    """
    written = [part.name for part in table.parts] if len(table.parts) > 3 else [table.catalog, table.db, table.name]
    return [part.lower() for part in written]


def may_name(parts: list[str], listed: list[str]) -> bool:
    """
    Whether a table written with ``parts`` may be the table listed with the
    parts ``listed``, both lower case: their names match and so does every
    qualifier both give, compared from the name back, an empty one matching
    any. A name qualified less than the listing reads it through the
    connection's defaults (``ORDERS`` or ``PUBLIC.ORDERS`` for
    ``ANALYTICS.PUBLIC.ORDERS``) and one qualified more reads a table listed
    by its bare name (``ANALYTICS.PUBLIC.ORDERS`` for ``ORDERS``). Access
    is refused for a table it may not read, so a doubt counts as a match.
    """
    return all(not written or written == name for written, name in zip(reversed(parts), reversed(listed), strict=False))


def listed_reads(
    tree: exp.Expression, listed: Iterable[str], skip: Collection[str] = (),
) -> dict[str, list[str]]:
    """
    The tables of ``listed`` that ``tree`` reads, each as listed, with the
    lowercased bare names of the references that may name it, following
    SQL's scoping of CTEs and comparing qualified names as :func:`may_name`
    does. An unqualified reference to a name in ``skip``, e.g. an earlier
    result, reads no listed table.
    """
    by_key = {table.lower(): table for table in listed}
    found: dict[str, list[str]] = {}
    for table in physical_tables(tree):
        name = table.name.lower()
        if not table.db and name in skip:
            continue
        parts = written_parts(table)
        qualified = ".".join(part for part in parts if part)
        for key, table_name in by_key.items():
            if key == qualified or may_name(parts, key.split(".")):
                names = found.setdefault(table_name, [])
                if name not in names:
                    names.append(name)
    return found


def outermost_selects(parsed: exp.Expression) -> list[exp.Select]:
    """
    The SELECTs whose rows are the result of ``parsed``: the query itself,
    each branch of a UNION, and the left side of an EXCEPT or INTERSECT,
    where a filter narrows the result as it would on its own. A subquery,
    a CTE and the right side of EXCEPT are never among them.
    """
    if isinstance(parsed, exp.Select):
        return [parsed]
    if isinstance(parsed, exp.Union):
        return [*outermost_selects(parsed.this), *outermost_selects(parsed.expression)]
    if isinstance(parsed, (exp.Except, exp.Intersect)):
        return outermost_selects(parsed.this)
    if isinstance(parsed, exp.Subquery):
        return outermost_selects(parsed.this)
    return []


# The parts of a table reference a filtered subquery of it keeps; one with anything else
# (a sample, a pivot, a time travel clause) is never rewritten.
_WRAPPABLE_ARGS = frozenset({"this", "db", "catalog", "alias"})


def listed_table(name: str) -> exp.Table:
    """
    A reference to the table a source lists as ``name``, its dotted parts
    as catalog, schema and name, as a SQL source reads it: ``analytics.orders``
    is table ``orders`` of schema ``analytics``. Each part is quoted.
    """
    parts = name.split(".")
    if len(parts) > 3 or not all(parts):
        return exp.Table(this=exp.Identifier(this=name, quoted=True))
    return exp.table_(*reversed(parts), quoted=True)


def written_name(table: exp.Table) -> str | None:
    """
    The name ``table`` is written with, qualifiers included and lowercased,
    e.g. ``west.sales``; None when a part has a dot in it, as the quoted
    ``"west.sales"`` does, which a dotted name cannot tell from table
    ``sales`` of schema ``west``.
    """
    parts = [part.name for part in table.parts]
    if any("." in part for part in parts):
        return None
    return ".".join(parts).lower()


def listed_name(table: exp.Table, by_name: Mapping[str, str]) -> str | None:
    """
    The listed table ``table`` reads, of ``by_name``, the listed tables by
    their lowercased names: the one listed by the whole name it is written
    with, or by its bare name when it is qualified at most with the default
    ``main`` schema and ``memory`` catalog, as ``check_query`` accepts it.
    ``west.sales`` never reads a table listed as ``sales``, and a name with
    a dot in one of its parts reads none (see ``written_name``).
    """
    if (written := written_name(table)) is None:
        return None
    if (name := by_name.get(written)) is not None:
        return name
    if table.db.lower() in ("", "main") and table.catalog.lower() in ("", "memory"):
        return by_name.get(table.name.lower())
    return None


def _plain_table(table: exp.Table) -> bool:
    """Whether ``table`` is a plain name, with an alias at most, which a filtered subquery of it can stand in for."""
    return not any(value for key, value in table.args.items() if key not in _WRAPPABLE_ARGS)


# A binding of a qualified column that cannot be proven, e.g. ``main.orders.id`` read where ``FROM orders`` is in scope.
_UNKNOWN = object()


def _sources(select: exp.Select) -> list[exp.Expression]:
    return [
        source.this for source in [select.args.get("from_", select.args.get("from")), *(select.args.get("joins") or [])]
        if source is not None
    ]


class OuterRelations:
    """
    The references to the tables of ``tables``, each listed with its
    columns, in the FROM and JOINs of each of ``parsed``'s
    ``outermost_selects``, with the table as listed (see ``listed_name``),
    found once per query. A name a CTE binds in its scope and a subquery
    are not among them, so a filter never changes a total the query reads
    in a subquery, a CTE or the right side of an EXCEPT.

    A reference without an alias is wrapped under its bare name, so the
    columns naming it with its schema, e.g. ``main.orders.id``, lose their
    schema and catalog. A reference is only filtered when every such column
    in the query provably names it or another table (see ``_binding``):
    one that may name it or may be a field of a struct column, that sits
    where no SELECT reads the table, e.g. the ORDER BY of a UNION, or that
    a table of the same bare name in a nearer scope would capture once its
    schema is stripped, e.g. ``main.sales.id`` in a subquery reading
    ``west.sales``, leaves it unfiltered rather than rewritten into a
    different column.
    """

    def __init__(self, parsed: exp.Expression, tables: Mapping[str, Collection[str]]):
        self._by_name = {table.lower(): table for table in tables}
        self.tables = tables
        self.arms: list[list[tuple[str, exp.Table]]] = []
        for select in outermost_selects(parsed):
            arm = []
            for node in _sources(select):
                if (
                    isinstance(node, exp.Table) and isinstance(node.this, exp.Identifier)
                    and (node.db or cte_binding(node) is None)
                    and (name := listed_name(node, self._by_name)) is not None
                ):
                    arm.append((name, node))
            self.arms.append(arm)
        # Resolved before any reference is wrapped, since wrapping one moves the tables the others' columns bind to.
        names = {table.name.lower() for arm in self.arms for _, table in arm if table.args.get("alias") is None}
        bindings = [
            (column, self._binding(column)) for column in parsed.find_all(exp.Column)
            if column.args.get("db") and column.table.lower() in names
        ]
        self._rebound: dict[int, list[exp.Column] | None] = {}
        for arm in self.arms:
            for _, table in arm:
                if table.args.get("alias") is not None:
                    self._rebound[id(table)] = []
                    continue
                name = table.name.lower()
                named = [(column, bound) for column, bound in bindings if column.table.lower() == name]
                self._rebound[id(table)] = (
                    None if any(bound is _UNKNOWN for _, bound in named)
                    else [column for column, bound in named if bound is table]
                )

    def _binding(self, column: exp.Column) -> exp.Table | None | object:
        """
        The table reference ``column``, written with a schema, reads from
        the innermost SELECT in its scope reading a table of its name: one
        written with the same schema, and the same catalog where both give
        one, the default schema ``main`` and catalog ``memory`` standing in
        for those left out (see ``listed_name``). None when it is a
        field of a struct column of that table, as ``payload.orders.id`` is
        when ``FROM orders`` has a column ``payload``, and ``_UNKNOWN`` when
        that cannot be told.
        """
        name, schema, catalog = column.table.lower(), column.db.lower(), column.catalog.lower()
        # A table of the same bare name passed on the way, in the column's SELECT or one around
        # it, would capture the column once its schema is stripped, so it cannot be rebound.
        passed = False
        node = column.parent
        while node is not None:
            if isinstance(node, exp.CTE) or (isinstance(node, exp.Subquery) and isinstance(node.parent, (exp.From, exp.Join))):
                return _UNKNOWN
            if isinstance(node, exp.Select):
                named = [source for source in _sources(node) if source.alias_or_name.lower() == name]
                for source in named:
                    if not isinstance(source, exp.Table) or not isinstance(source.this, exp.Identifier) or source.args.get("alias") is not None:
                        return _UNKNOWN
                    listed = listed_name(source, self._by_name)
                    field = listed is not None and schema in {str(c).lower() for c in self.tables[listed]}
                    if not source.db:
                        default = schema == "main" and catalog in ("", "memory")
                        if default != field:
                            return None if field else _UNKNOWN if passed or len(named) > 1 else source
                        return _UNKNOWN
                    if schema != source.db.lower():
                        if field:
                            return None
                        passed = True
                        continue
                    if catalog and catalog != source.catalog.lower():
                        if source.catalog:
                            passed = True
                            continue
                        if catalog != "memory":
                            return _UNKNOWN
                    return _UNKNOWN if passed or len(named) > 1 else source
            node = node.parent
        return _UNKNOWN

    def _wrappable(self, table: exp.Table) -> bool:
        return _plain_table(table) and self._rebound.get(id(table)) is not None

    def references(self, tables: Collection[str] | None = None) -> list[tuple[str, exp.Table]]:
        """The references to ``tables``, else to any table, which a filter can narrow (see ``wrap``)."""
        return [
            (name, table) for arm in self.arms for name, table in arm
            if self._wrappable(table) and (tables is None or name in tables)
        ]

    def owners(self, column: str) -> list[tuple[str, exp.Table]] | None:
        """
        The references a filter on ``column`` narrows, one in each outermost
        SELECT. Empty unless each of them reads exactly one table with
        ``column`` and a filter can narrow it (see ``references``), since a
        SELECT left unfiltered, e.g. a UNION arm reading a sample, keeps
        rows the filter drops. None when one reads two, e.g. a table joined
        to itself, since which of them the filter means is ambiguous.
        """
        owners, complete = [], True
        for arm in self.arms:
            found = [(name, table) for name, table in arm if column in self.tables[name]]
            if len(found) > 1:
                return None
            if found and self._wrappable(found[0][1]):
                owners.append(found[0])
            else:
                complete = False
        return owners if complete else []

    def wrap(self, table: exp.Table, where: exp.Expression | None) -> None:
        """
        Replaces ``table``, one of ``references``, in its query with
        ``filtered_relation(table, where)``, the columns naming it with its
        schema bound to the bare name it is wrapped under.
        """
        for column in self._rebound[id(table)] or ():
            column.set("db", None)
            column.set("catalog", None)
        table.replace(filtered_relation(table, where))


def filtered_relation(table: exp.Table, where: exp.Expression | None) -> exp.Subquery:
    """
    ``table`` as a subquery of the rows of the same table that ``where``
    keeps, under ``table``'s alias, or its name where it has none, written
    as it was, so the query around it reads it as before.
    """
    inner = table.copy()
    alias = inner.args.get("alias")
    inner.set("alias", None)
    if alias is None:
        alias = exp.TableAlias(this=table.this.copy())
    query = exp.select("*").from_(inner)
    if where is not None:
        query = query.where(where)
    subquery = exp.Subquery(this=query)
    subquery.set("alias", alias)
    return subquery
