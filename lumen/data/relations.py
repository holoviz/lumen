"""
Which relations a parsed SQL query reads, following SQL's scoping of
CTEs; shared by the access checks, the sampling that classifies a result
and the review of a query before it runs.
"""
from __future__ import annotations

from collections.abc import Collection, Iterable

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
        if isinstance(table.this, exp.Identifier) and (table.db or table.catalog or cte_binding(table) is None)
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
        if not table.db and not table.catalog and name in skip:
            continue
        parts = written_parts(table)
        qualified = ".".join(part for part in parts if part)
        for key, table_name in by_key.items():
            if key == qualified or may_name(parts, key.split(".")):
                names = found.setdefault(table_name, [])
                if name not in names:
                    names.append(name)
    return found
