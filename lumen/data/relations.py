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


def written_name(table: exp.Table) -> str:
    """The name ``table`` is written with, qualifiers included and lowercased, e.g. ``west.sales``."""
    return ".".join(part.name for part in table.parts).lower()


def listed_name(table: exp.Table, by_name: Mapping[str, str]) -> str | None:
    """
    The listed table ``table`` reads, of ``by_name``, the listed tables by
    their lowercased names: the one listed by the whole name it is written
    with, or by its bare name when it is qualified at most with the default
    ``main`` schema and ``memory`` catalog, as ``check_query`` accepts it.
    ``west.sales`` never reads a table listed as ``sales``.
    """
    if (name := by_name.get(written_name(table))) is not None:
        return name
    if table.db.lower() in ("", "main") and table.catalog.lower() in ("", "memory"):
        return by_name.get(table.name.lower())
    return None


def _stored_table(node: exp.Expression | None) -> exp.Table | None:
    """
    The stored table ``node`` reads all the columns of: a reference to it,
    or a subquery of its rows like ``filtered_relation`` makes, which a
    further filter on its columns narrows just the same.
    """
    if isinstance(node, exp.Subquery) and isinstance(select := node.this, exp.Select):
        source = select.args.get("from_", select.args.get("from"))
        if (
            source is not None and [type(e) for e in select.expressions] == [exp.Star]
            and not any(value for key, value in select.args.items() if key not in ("expressions", "from_", "from", "where"))
        ):
            node = source.this
    if (
        not isinstance(node, exp.Table) or not isinstance(node.this, exp.Identifier)
        or any(value for key, value in node.args.items() if key not in _WRAPPABLE_ARGS)
        or (not node.db and cte_binding(node) is not None)
    ):
        return None
    return node


def outer_relations(parsed: exp.Expression, listed: Iterable[str]) -> list[list[tuple[str, exp.Table]]]:
    """
    For each of ``parsed``'s ``outermost_selects``, the references in its
    FROM and JOINs to a table of ``listed``, each with the table as listed
    (see ``listed_name`` and ``_stored_table``). A name a CTE binds in
    its scope, any other subquery and a reference with more than a name and
    an alias, e.g. a sample, are left out, so a filter never changes a
    total the query reads elsewhere.
    """
    by_name = {table.lower(): table for table in listed}
    found = []
    for select in outermost_selects(parsed):
        sources = [select.args.get("from_", select.args.get("from")), *(select.args.get("joins") or [])]
        relations = []
        for source in sources:
            table = _stored_table(source.this if source is not None else None)
            if table is not None and (name := listed_name(table, by_name)) is not None:
                relations.append((name, table))
        found.append(relations)
    return found


def column_owners(
    parsed: exp.Expression, tables: Mapping[str, Collection[str]], column: str,
) -> list[tuple[str, exp.Table]] | None:
    """
    The references, see ``outer_relations``, to the tables of ``tables``
    (each listed with its columns) that have ``column``, where a filter on
    it narrows the result: at most one in each outermost SELECT. None when
    one SELECT reads two, e.g. a table joined to itself, since which of
    them the filter means is ambiguous.
    """
    owners = []
    for relations in outer_relations(parsed, tables):
        found = [(name, table) for name, table in relations if column in tables[name]]
        if len(found) > 1:
            return None
        owners += found
    return owners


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
