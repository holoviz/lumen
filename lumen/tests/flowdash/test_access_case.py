"""Table rules in the catalog apply whatever case the source lists its tables in."""

from __future__ import annotations

import asyncio
import weakref

import pytest
import yaml

pytest.importorskip("duckdb")
pytest.importorskip("panel_flowdash")

from panel_flowdash import FlowDash
from panel_flowdash.agent import DashboardOps
from panel_flowdash.auth import Identity
from panel_flowdash.editor import _current

from lumen.flowdash import (
    CATALOG_KEY, COMPONENTS, SOURCE_ID, SOURCES_KEY, ProjectCatalog,
    authorized_tables,
)
from lumen.flowdash.access import bind_identity, restricted_tables
from lumen.flowdash.catalog import assistant_tables, hidden_tables
from lumen.flowdash.choices import source_presets, table_choices, table_presets
from lumen.flowdash.home import _picked_tables, chip_id
from lumen.flowdash.nodes import sql_completions
from lumen.flowdash.project import PROJECT_FILE, parse_project
from lumen.sources.duckdb import DuckDBSource

# As Snowflake lists them, while the catalog below names them in lowercase.
UPPER_TABLES = ["EMPLOYEES", "SALARIES", "NOTES"]

PROJECT_YAML = """\
catalog:
  hr:
    access:
      allow_groups: [hr, finance]
    tables:
      salaries:
        access:
          allow_groups: [hr]
      notes:
        assistant: false
"""

FINANCE = Identity("bob", groups=frozenset({"finance"}))
HR = Identity("alice", groups=frozenset({"hr"}))


@pytest.fixture
def editor():
    hr = DuckDBSource(
        uri=":memory:", tables=UPPER_TABLES,
        initializers=[f'CREATE TABLE "{table}" AS SELECT 1 AS id' for table in UPPER_TABLES],
    )
    context = {SOURCES_KEY: {"hr": hr}}
    context[CATALOG_KEY] = ProjectCatalog(parse_project(PROJECT_YAML, PROJECT_FILE, context))
    editor = FlowDash(components=COMPONENTS, notifications=False, history=False, context=dict(context))
    bind_identity(editor, FINANCE)
    yield editor, hr
    editor.dispose()


def test_restricted_and_hidden_tables_match_listed_names_in_any_case(editor):
    editor, hr = editor
    assert "SALARIES" in restricted_tables(hr, editor.context)
    assert "NOTES" in hidden_tables(hr, editor.context)
    assert authorized_tables(hr, editor.context) == ["EMPLOYEES", "NOTES"]
    assert assistant_tables(hr, editor.context) == ["EMPLOYEES"]


def test_choices_and_presets_leave_out_restricted_tables_in_any_case(editor):
    editor, _ = editor
    with _current(weakref.ref(editor)):
        assert "SALARIES" not in table_choices({"ref": "hr"}, {})["table"]
    assert "SALARIES" not in [p["config"]["table"] for p in table_presets(editor.context)]
    hr_preset = next(p for p in source_presets(editor.context) if p["config"]["ref"] == "hr")
    assert "SALARIES" not in hr_preset["tooltip"] and "SALARIES" not in hr_preset["tags"]


def test_source_definition_leaves_out_restricted_tables_in_any_case(editor):
    editor, _ = editor
    ops = DashboardOps(editor)
    ops.add_node(SOURCE_ID, {"ref": "hr"}, name="hr")
    _, text = editor.node_component(ops.instance_id("hr")).__flowdash_definition__()
    assert list(yaml.safe_load(text)["tables"]) == ["EMPLOYEES", "NOTES"]

    bind_identity(editor, HR)
    _, text = editor.node_component(ops.instance_id("hr")).__flowdash_definition__()
    assert list(yaml.safe_load(text)["tables"]) == UPPER_TABLES


def test_sql_completions_read_no_schema_of_a_restricted_table_in_any_case(editor, monkeypatch):
    editor, hr = editor
    read = []
    schema = hr.get_schema
    monkeypatch.setattr(hr, "get_schema", lambda table, *a, **k: read.append(table) or schema(table, *a, **k))
    with _current(weakref.ref(editor)):
        completions = sql_completions({}, {"source": hr})
    assert "SALARIES" not in read and "EMPLOYEES" in read
    assert "SALARIES" not in completions["sql"].types


def test_ask_home_chips_keep_only_listed_tables_the_session_may_read_in_any_case(editor):
    editor, _ = editor
    chips = [{"id": chip_id("hr", table)} for table in ("SALARIES", "salaries", "EMPLOYEES", "NOTES")]
    picked = asyncio.run(_picked_tables(chips, editor.context, FINANCE))
    assert [table for _, _, table in picked] == ["EMPLOYEES"]
