"""
Which relations a parsed SQL query reads, following SQL's scoping of
CTEs; shared by the sampling that classifies a result and the review of
a query before it runs.
"""
from __future__ import annotations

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
