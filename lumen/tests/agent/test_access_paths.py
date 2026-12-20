"""Table authorization, assistant: false and chat scope on the agent's indirect read paths."""

from __future__ import annotations

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("panel_flowdash")

from panel_flowdash.auth import Identity

from lumen.agent.data import distinct_values

from .test_access_agent import _session

FINANCE = Identity("bob", groups=frozenset({"finance"}))


@pytest.mark.parametrize("table", [
    "hr/salaries", "any/salaries", "'salaries'", "`salaries`", "hr.salaries", "hr :: salaries",
])
async def test_distinct_values_refuses_restricted_table_under_any_spelling(table):
    session, ctx = _session(FINANCE)
    try:
        text = await distinct_values(ctx, table, "salary", source="hr")
        assert "120000" not in text and "95000" not in text
    finally:
        session.close()


@pytest.mark.parametrize("table", ["hr/notes", "'notes'", "`NOTES`"])
async def test_distinct_values_refuses_turned_off_table_under_any_spelling(table):
    session, ctx = _session(FINANCE)
    try:
        text = await distinct_values(ctx, table, "note", source="hr")
        assert "'ok'" not in text
    finally:
        session.close()


async def test_distinct_values_on_unknown_table_lists_only_readable_tables():
    session, ctx = _session(FINANCE)
    try:
        text = await distinct_values(ctx, "nope", "x", source="hr")
        assert "employees" in text
        assert "salaries" not in text and "notes" not in text
    finally:
        session.close()


@pytest.mark.parametrize("table", ["employees", "hr/employees", "'employees'", "EMPLOYEES"])
async def test_distinct_values_resolves_readable_table_spellings(table):
    session, ctx = _session(FINANCE)
    try:
        text = await distinct_values(ctx, table, "dept", source="hr")
        assert "'eng'" in text and "'sales'" in text
    finally:
        session.close()
