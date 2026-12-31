import argparse
import asyncio
import inspect
import io
import logging
import sqlite3
import subprocess
import sys
import tempfile

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import bokeh.command.subcommands.serve as bokeh_serve
import duckdb
import numpy as np
import pandas as pd
import pytest
import requests

try:
    import lumen.ai  # noqa
except ModuleNotFoundError:
    pytest.skip("lumen.ai could not be imported, skipping tests.", allow_module_level=True)

try:
    import xarray as xr

    from lumen.sources.xarray_sql import XArraySQLSource
    HAS_XARRAY = True
except ImportError:
    HAS_XARRAY = False

from panel.command import Serve
from panel.layout import Column, Row
from panel.tests.util import async_wait_until
from panel.util import edit_readonly
from panel_material_ui import Container
from panel_splitjs import VSplit

from lumen import __version__
from lumen.ai.agents.chat import ChatAgent
from lumen.ai.agents.sql import SQLAgent, make_sql_model
from lumen.ai.agents.vega_lite import (
    ChartSpec, VegaLiteAgent, VegaLiteSpec, VegaLiteSpecUpdate,
)
from lumen.ai.config import PROVIDED_SOURCE_NAME
from lumen.ai.coordinator import Plan
from lumen.ai.editors import MultiChartEditor, SQLEditor
from lumen.ai.llm import (
    PROVIDER_ENV_VARS, ClaudeCode, CopilotCli, Groq, Kilo, LlamaCpp, OpenAI,
)
from lumen.ai.models import ErrorDescription
from lumen.ai.report import ActorTask
from lumen.ai.schemas import get_metaset
from lumen.ai.ui import UI, Exploration, ExplorerUI
from lumen.command.ai import LumenAIServe, main
from lumen.config import SOURCE_TABLE_SEPARATOR, dump_yaml, load_yaml
from lumen.pipeline import Pipeline
from lumen.sources.data import read, resolve_data
from lumen.sources.duckdb import DuckDBSource
from lumen.sources.sqlalchemy import SQLAlchemySource


@pytest.fixture
def test_source():
    """Create a test DuckDB source with sample data."""
    return DuckDBSource(
        uri=':memory:',
        tables={
            'test_table': """
                SELECT * FROM (
                  VALUES (1, 'A', 10.5),
                         (2, 'B', 20.0),
                         (3, 'A', 7.5),
                         (4, 'C', 15.0)
                ) AS t(id, category, value)
            """
        }
    )


@pytest.fixture
def sqlite_db_path():
    """Create a temporary SQLite database file."""
    with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as tmp:
        db_path = Path(tmp.name)

    conn = sqlite3.connect(str(db_path))
    conn.execute('CREATE TABLE test (id INTEGER)')
    conn.commit()
    conn.close()

    yield db_path

    # Cleanup
    if db_path.exists():
        db_path.unlink()


@pytest.fixture
async def explorer_ui(llm, test_source):
    """Create an ExplorerUI instance with test data."""
    slug = f"{test_source.name}{SOURCE_TABLE_SEPARATOR}test_table"
    metaset = await get_metaset([test_source], [slug])
    context = {
        "source": test_source,
        "sources": [test_source],
        "metaset": metaset,
        "visible_slugs": {slug}
    }

    ui = ExplorerUI(data=test_source, llm=llm)
    ui.context = context
    await asyncio.sleep(0.1)
    yield ui
    await asyncio.sleep(0.1)

@pytest.fixture
async def explorer_ui_with_error(explorer_ui):
    def raise_exception():
        raise Exception("foo")

    # Create the proper SQL model with tables field for single source
    test_source = explorer_ui.context["source"]
    SQLQueryWithTables = make_sql_model([(test_source.name, "test_table")])
    explorer_ui.llm.set_responses([
        SQLQueryWithTables(
            query="SELECT SUM(value) as value_sum FROM test_table",
            table_slug="test_sql_agg",
            tables=["test_table"]
        ),
        raise_exception,
        ErrorDescription(explanation="bar")
    ])

    sql_agent = SQLAgent(llm=explorer_ui.llm)
    chat_agent = ChatAgent(llm=explorer_ui.llm)

    plan = Plan(
        ActorTask(sql_agent),
        ActorTask(chat_agent),
        history=[{"content": "Sum value column", "role": "user"}],
        title="Sum of value",
        context=explorer_ui.context
    )

    await explorer_ui._execute_plan(plan)

    yield explorer_ui

async def test_unanswerable_plan_is_not_executed_in_the_chat_ui(explorer_ui):
    plan = Plan(title="Elevation", unanswerable="No table holds elevation.", context=explorer_ui.context)
    explorer_ui._coordinator.respond = AsyncMock(return_value=plan)
    explorer_ui._execute_plan = AsyncMock()
    await explorer_ui._chat_invoke("How high?", "User", explorer_ui.interface)
    explorer_ui._execute_plan.assert_not_awaited()


async def test_explorer_ui_initialization(explorer_ui):
    """Test that ExplorerUI initializes correctly."""
    assert explorer_ui is not None
    assert explorer_ui._home is not None
    assert explorer_ui._home.title == 'Home'
    assert len(explorer_ui._explorations.items) == 1
    assert explorer_ui._explorations.items[0]['label'] == 'New Exploration'


async def test_explorer_ui_shows_avatar_for_single_agent(explorer_ui):
    """The first Planner message should render its avatar before other agents respond."""
    explorer_ui.interface.send("Question", user="User", respond=False)
    message = explorer_ui.interface.stream("Planning...", user="Planner")

    assert message.show_avatar is True
    assert message._internal_state.multi_user is False


async def test_exploration_ui_error(explorer_ui_with_error):
    ui = explorer_ui_with_error
    exploration = ui._exploration['view']

    assert exploration.title == "Sum of value"
    assert exploration.plan.status == "error"
    assert exploration.plan._current == 1
    assert len(exploration.conversation) == 2

    assert len(ui._explorations.items) == 2
    assert ui._explorations.value is ui._exploration
    assert ui._explorations.value["label"] == "Sum of value"

    # Ensure error output is correct
    tabs = exploration.view[0]
    assert len(tabs) == 3
    assert tabs[-1].object == "❌ **Unable to complete your request**\n\nbar"

    # Check Interface contents
    assert len(ui.interface) == 2
    assert len(ui.interface[1].footer_objects) == 2 # Rerun buttons

async def test_llm_failure_alert_points_to_ai_model_settings(explorer_ui):
    explorer_ui.llm.initialize = AsyncMock(side_effect=RuntimeError("no API key"))
    await explorer_ui._initialize_new_llm()
    message = explorer_ui._error_alert.object
    assert "Settings > Configure AI Models" in message
    assert "Kilo" in message


async def test_ui_without_provider_explains_options_instead_of_failing(monkeypatch):
    for env_var in PROVIDER_ENV_VARS.values():
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setattr("lumen.ai.llm.requests.get", MagicMock(side_effect=requests.ConnectionError))
    monkeypatch.setattr("lumen.ai.llm.local_cli_providers", lambda: {ClaudeCode: True})
    ui = ExplorerUI()
    ui.llm.initialize = AsyncMock()
    await ui._initialize_new_llm()

    ui.llm.initialize.assert_not_called()
    assert ui._chat_input.disabled
    message = ui._error_alert.object
    assert "No LLM provider found" in message
    assert "Kilo" in message and "Claude Code CLI" in message
    assert "no LLM provider is configured" in ui._get_status_text()

    ui._on_llm_change(Kilo())
    assert ui._no_llm_message is None


async def test_sync_sources_survives_partial_init(explorer_ui):
    """_sync_sources can run before _render_page has set up _exploration/_cta,
    e.g. when __init__ aborted partway through _configure_context (#1780)."""
    ui = explorer_ui
    ui._exploration = None
    ui._cta = None

    await ui._sync_sources(global_context=ui.context)

    assert ui._exploration is None
    assert ui._cta is None


async def test_sync_sources_keeps_source_and_sources_in_sync(explorer_ui):
    ui = explorer_ui
    previous_sources = list(ui.context["sources"])
    new_source = DuckDBSource(uri=":memory:", tables={"new_table": "SELECT 1 as id"})

    await ui._sync_sources(SimpleNamespace(new={"source": new_source}))

    assert ui.context["source"] is new_source
    assert new_source in ui.context["sources"]
    for source in previous_sources:
        assert source in ui.context["sources"]

async def test_exploration_ui_error_rerun(explorer_ui_with_error):
    ui = explorer_ui_with_error
    exploration = ui._exploration['view']

    ui.llm.set_responses([
        "foo"
    ])

    await ui._execute_plan(exploration.plan, rerun=True)

    assert exploration.plan.status == "success"
    assert exploration.plan._current == 2
    assert len(ui._explorations.items) == 2

    assert len(exploration.conversation) == 4
    assert exploration.conversation[3].object == "foo"

    # Check Interface contents
    assert len(ui.interface) == 4
    assert len(ui.interface[1].footer_objects) == 0 # No rerun buttons

    tabs = exploration.view[0]
    assert len(tabs) == 2

async def test_exploration_ui_error_replan(explorer_ui_with_error):
    ui = explorer_ui_with_error
    exploration = ui._exploration['view']

    # Create the proper SQL model with tables field for single source
    test_source = ui.context["source"]
    SQLQueryWithTables = make_sql_model([(test_source.name, "test_table")])
    ui.llm.set_responses([
        SQLQueryWithTables(
            query="SELECT SUM(value) as value_sum FROM test_table",
            table_slug="test_sql_agg",
            tables=["test_table"]
        ),
        "foo"
    ])

    # Reset and rerun
    steps = list(exploration.plan)
    exploration.plan.remove(steps)
    ui._reset_error(exploration.plan, exploration, replan=True)
    new_plan = Plan(
        *steps,
        history=[{"content": "Sum value column", "role": "user"}],
        title="Sum of value",
        context=ui.context
    )
    await ui._execute_plan(new_plan, replan=True)

    assert exploration.plan.status == "success"
    assert exploration.plan._current == 2
    assert len(ui._explorations.items) == 2

    assert len(exploration.conversation) == 5
    assert exploration.conversation[4].object == "foo"

    # Check Interface contents
    assert len(ui.interface) == 5
    assert len(ui.interface[1].footer_objects) == 0 # No rerun buttons

    tabs = exploration.view[0]
    assert len(tabs) == 2

async def test_switching_exploration_mid_run_keeps_conversations(explorer_ui):
    ui = explorer_ui
    test_source = ui.context["source"]
    SQLQueryWithTables = make_sql_model([(test_source.name, "test_table")])

    async def ask(text, title, slug):
        ui.interface.send(text, user="User", respond=False)
        ui.interface.send(f"Planning {title}", user="Planner", respond=False)
        ui.llm.set_responses([
            SQLQueryWithTables(query="SELECT * FROM test_table", table_slug=slug, tables=["test_table"]),
            f"Answer {title}",
        ])
        exploration = ui._exploration["view"]
        plan = Plan(
            ActorTask(SQLAgent(llm=ui.llm)),
            ActorTask(ChatAgent(llm=ui.llm)),
            history=[{"content": text, "role": "user"}],
            title=title,
            context=ui.context if exploration is ui._home else dict(exploration.context),
        )
        with ui._busy():
            await ui._execute_plan(plan)

    await ask("read this", "Read CSV", "first")

    invoke = ui.llm.invoke

    async def slow_invoke(*args, **kwargs):
        await asyncio.sleep(0.2)
        return await invoke(*args, **kwargs)

    ui.llm.invoke = slow_invoke
    task = asyncio.ensure_future(ask("plot me", "SST Anomaly", "second"))
    await async_wait_until(lambda: ui._explorations.value["label"] == "SST Anomaly")
    ui._explorations.active = (1,)
    await task

    first, second = (item["view"] for item in ui._explorations.items[1:])
    assert first.conversation[0].object == "read this"
    assert second.conversation[0].object == "plot me"


async def test_add_exploration_from_explorer(explorer_ui):
    """Test creating an exploration from the table explorer."""
    # Set up the explorer to have a table selected
    explorer_ui._explorer.param.update(table_slug="test_table")

    # Add exploration
    await explorer_ui._add_exploration_from_explorer()

    # Check that a new exploration was added
    await async_wait_until(lambda: len(explorer_ui._explorations.items) > 1)
    assert len(explorer_ui._explorations.items) == 2

    # Check that the exploration has the correct structure
    exploration_item = explorer_ui._explorations.items[1]
    assert exploration_item['label'] == 'Explore test_table'
    assert exploration_item['view'] is not None
    assert isinstance(exploration_item['view'], Exploration)
    assert exploration_item['view'].plan is not None
    assert exploration_item['view'].plan.title == 'Explore test_table'

    # Check that the interface received a message
    assert len(explorer_ui.interface.objects) > 0


async def test_add_exploration_from_explorer_no_table(explorer_ui):
    """Test that _add_exploration_from_explorer returns early if no table is selected."""
    explorer_ui._explorer.param.update(table_slug=None)

    initial_count = len(explorer_ui._explorations.items)
    await explorer_ui._add_exploration_from_explorer()

    # Should not have added any exploration
    assert len(explorer_ui._explorations.items) == initial_count


async def test_exploration_pop_out(explorer_ui):
    """Test the pop-out functionality for exploration views."""
    # First create an exploration
    explorer_ui._explorer.param.update(table_slug="test_table")
    await explorer_ui._add_exploration_from_explorer()

    await async_wait_until(lambda: len(explorer_ui._explorations.items) > 1)
    exploration = explorer_ui._explorations.items[1]['view']

    # Get the first view (should be a SQLEditor)
    await async_wait_until(lambda: len(exploration.plan.views) > 0)
    views = [v for v in exploration.plan.views if isinstance(v, SQLEditor)]
    assert len(views) > 0

    sql_output = views[0]

    # Get the tabs container
    tabs = exploration.view[0]
    initial_tab_count = len(tabs)

    assert initial_tab_count == 2

    # Check that the view is in tabs
    view = tabs[1]
    title = tabs._names[1]
    assert isinstance(view, Column)
    assert len(view) == 2
    controls, vsplit = view
    assert isinstance(controls, Row)
    assert isinstance(vsplit, VSplit)

    # Create pop-out button
    pop_button = explorer_ui._render_pop_out(exploration, view, title)

    # Trigger the pop-out callback directly
    pop_button.param.trigger("clicks")

    # Wait for the view to be removed from tabs
    await async_wait_until(lambda: view not in tabs, timeout=5.0)

    # Check that view was removed from tabs
    assert view not in tabs
    assert len(tabs) == initial_tab_count - 1

    # Check that standalone view was added to exploration.view
    assert len(exploration.view) > 1
    standalone = exploration.view[-1]
    assert isinstance(standalone, Column)

    # Check button description changed
    assert pop_button.description == "Close split view"
    assert pop_button.icon == "close_fullscreen"
    pop_button.param.trigger("clicks")

    # Wait for the view to be back in tabs
    await async_wait_until(lambda: view in tabs, timeout=5.0)

    # Check that view is back in tabs
    assert view in tabs
    assert len(tabs) == initial_tab_count

    # Check button description changed back
    assert pop_button.description == "Open this tab in a split view"
    assert pop_button.icon == "vertical_split"


async def test_sync_active(explorer_ui):
    """Test syncing active exploration."""
    # Create an exploration
    explorer_ui._explorer.table_slug = "test_table"
    await explorer_ui._add_exploration_from_explorer()

    await async_wait_until(lambda: len(explorer_ui._explorations.items) > 1)

    # Get the exploration item
    exploration_item = explorer_ui._explorations.items[1]

    # Create a mock event
    event = type('Event', (), {'new': exploration_item})()

    # Sync active
    explorer_ui._sync_active(event)

    # Check that _exploration was updated
    assert explorer_ui._exploration is exploration_item


async def test_find_view_in_tabs(explorer_ui):
    """Test finding a view in tabs."""
    # Create an exploration
    explorer_ui._explorer.param.update(table_slug="test_table")
    await explorer_ui._add_exploration_from_explorer()

    await async_wait_until(lambda: len(explorer_ui._explorations.items) > 1)
    exploration = explorer_ui._explorations.items[1]['view']

    # Wait for views to be added
    await async_wait_until(lambda: len(exploration.plan.views) > 0)
    views = [v for v in exploration.plan.views if isinstance(v, SQLEditor)]
    assert len(views) > 0

    sql_output = views[0]

    # Render the view
    title, view = explorer_ui._render_view(exploration, sql_output)

    # Find the view in tabs
    tab_idx = explorer_ui._find_view_in_tabs(exploration, sql_output)

    # Should find it (if it's in tabs)
    tabs = exploration.view[0]
    if view in tabs:
        assert tab_idx is not None
        assert tab_idx >= 0


async def test_multichart_all_tab_last_and_editable(explorer_ui):
    """A multi-chart response renders one editable tab per chart plus an 'All'
    overview that is placed last, opened by default, and exposes every chart's
    spec as an editor sub-tab."""
    ui = explorer_ui
    test_source = ui.context["source"]
    SQLQueryWithTables = make_sql_model([(test_source.name, "test_table")])

    spec_bar = {
        "mark": "bar",
        "encoding": {
            "x": {"field": "category", "type": "nominal"},
            "y": {"field": "value", "type": "quantitative"},
        },
    }
    spec_line = {
        "mark": "line",
        "encoding": {
            "x": {"field": "value", "type": "quantitative"},
            "y": {"field": "value", "type": "quantitative"},
        },
    }
    ui.llm.set_responses([
        SQLQueryWithTables(
            query="SELECT category, value FROM test_table",
            table_slug="cat_vals",
            tables=["test_table"],
        ),
        VegaLiteSpec(
            chain_of_thought="two charts",
            charts=[
                ChartSpec(title="By category", yaml_spec=dump_yaml(spec_bar)),
                ChartSpec(title="Value line", yaml_spec=dump_yaml(spec_line)),
            ],
            insufficient_context=False,
            insufficient_context_reason="none",
        ),
        VegaLiteSpecUpdate(chain_of_thought="ok", yaml_update=""),
        VegaLiteSpecUpdate(chain_of_thought="ok", yaml_update=""),
    ])

    plan = Plan(
        ActorTask(SQLAgent(llm=ui.llm)),
        ActorTask(VegaLiteAgent(llm=ui.llm, code_execution="disabled")),
        history=[{"content": "two charts of value", "role": "user"}],
        title="Two charts",
        context=ui.context,
    )
    await ui._execute_plan(plan)

    exploration = ui._exploration["view"]
    # The multi-chart output includes the "All" overview.
    overview = next(v for v in exploration.plan.views if isinstance(v, MultiChartEditor))

    tabs = exploration.view[0]
    # "All" is the last tab and is opened by default.
    assert tabs._names[-1] == "All"
    assert tabs.active == len(tabs) - 1

    # The "All" tab lays out exactly like a chart tab: same editor/plot split,
    # same proportions, and nothing pinning a pane open (which would stop the
    # divider being dragged).
    overview_split = next(child for child in tabs[-1] if isinstance(child, VSplit))
    chart_split = next(child for child in tabs[-2] if isinstance(child, VSplit))
    assert overview_split.sizes == chart_split.sizes
    assert overview_split.min_size == chart_split.min_size

    # The overview's editor pane is one sub-tab per chart, and editing a sub-tab
    # writes through to that chart's own spec.
    sub_tabs = overview.editor
    assert sub_tabs._names == ["By category", "Value line"]
    edited = dump_yaml({**load_yaml(overview.chart_editors[1].spec), "mark": "point"})
    sub_tabs[1].value = edited
    assert overview.chart_editors[1].spec == edited
    assert overview.chart_editors[1].component.spec["mark"] == "point"
    # The chart's own tab shows the same edit, not a stale copy.
    assert overview.chart_editors[1]._editor.value == edited

    # The overview wraps its view to scroll the stacked plots; pop-out and rerun
    # must still locate it through that wrapper.
    assert ui._find_view_in_tabs(exploration, overview) == len(tabs) - 1


async def test_find_view_in_popped_out(explorer_ui):
    """Test finding a view in popped out views."""
    # Create an exploration
    explorer_ui._explorer.param.update(table_slug="test_table")
    await explorer_ui._add_exploration_from_explorer()

    await async_wait_until(lambda: len(explorer_ui._explorations.items) > 1)
    exploration = explorer_ui._explorations.items[1]['view']

    # Wait for views
    await async_wait_until(lambda: len(exploration.plan.views) > 0)
    views = [v for v in exploration.plan.views if isinstance(v, SQLEditor)]
    assert len(views) > 0

    sql_output = views[0]

    # Render and pop out
    tabs = exploration.view[0]
    title = tabs._names[1]
    view = tabs[1]
    pop_button = explorer_ui._render_pop_out(exploration, view, title)

    # Trigger pop out by calling the callback directly
    pop_button.param.trigger("clicks")

    # Wait for pop out
    await async_wait_until(lambda: len(exploration.view) > 1, timeout=5.0)

    # Find the popped out view
    popped_idx = explorer_ui._find_view_in_popped_out(exploration, sql_output)

    # Should find it
    assert popped_idx is not None
    assert popped_idx >= 1  # Index 0 is tabs


async def test_vsplit_has_view_finds_view_under_filter_split(explorer_ui):
    """Pop-out helpers locate the table view whether or not a filter pane wraps
    the editor/table split one level deeper."""
    table = Column()
    editor_table = VSplit(Column(), table)
    with_filters = VSplit(Column(), editor_table)

    assert explorer_ui._vsplit_has_view(editor_table, table)   # no filters
    assert explorer_ui._vsplit_has_view(with_filters, table)   # filters active
    assert not explorer_ui._vsplit_has_view(VSplit(Column(), Column()), table)


async def test_exploration_context_isolation(explorer_ui):
    """Test that different explorations maintain separate contexts."""
    # Create first exploration
    explorer_ui._explorer.param.update(table_slug="test_table")
    await explorer_ui._add_exploration_from_explorer()

    await async_wait_until(lambda: len(explorer_ui._explorations.items) > 1)
    exploration1 = explorer_ui._explorations.items[1]['view']

    # Create second exploration
    explorer_ui._explorer.param.update(table_slug="test_table")
    await explorer_ui._add_exploration_from_explorer()
    await async_wait_until(lambda: len(explorer_ui._explorations.items) > 2)
    exploration2 = explorer_ui._explorations.items[2]['view']

    # Check that they have separate contexts
    assert exploration1.context is not exploration2.context
    assert id(exploration1.context) != id(exploration2.context)


async def test_exploration_parent_relationship(explorer_ui):
    """Test that explorations maintain correct parent relationships."""
    # Create an exploration from home
    explorer_ui._explorer.param.update(table_slug="test_table")
    await explorer_ui._add_exploration_from_explorer()

    await async_wait_until(lambda: len(explorer_ui._explorations.items) > 1)
    exploration = explorer_ui._explorations.items[1]['view']

    # Check that parent is home
    assert exploration.parent is explorer_ui._home
    assert exploration.parent.title == 'Home'


async def test_exploration_sets_provenance_chain(explorer_ui):
    explorer_ui._explorer.param.update(table_slug="test_table")
    await explorer_ui._add_exploration_from_explorer()
    await async_wait_until(lambda: len(explorer_ui._explorations.items) > 1)
    exploration = explorer_ui._explorations.items[1]['view']
    provenance_chain = exploration.context.get("provenance_chain")
    assert isinstance(provenance_chain, list)
    assert provenance_chain[0] == "global"
    assert len(provenance_chain) == 2


async def test_followup_exploration_extends_provenance_chain(explorer_ui):
    explorer_ui._explorer.param.update(table_slug="test_table")
    await explorer_ui._add_exploration_from_explorer()
    await async_wait_until(lambda: len(explorer_ui._explorations.items) > 1)
    parent_item = explorer_ui._explorations.items[1]
    parent_exploration = parent_item['view']
    parent_chain = list(parent_exploration.context["provenance_chain"])

    sql_agent = SQLAgent(llm=explorer_ui.llm)
    child_plan = Plan(
        ActorTask(sql_agent),
        history=[{"content": "Show first 5 rows", "role": "user"}],
        title="First 5 rows",
        context=parent_exploration.context,
        is_followup=True
    )

    await explorer_ui._add_exploration(child_plan, parent_exploration)
    child_item = explorer_ui._explorations.items[1]['items'][0]
    child_exploration = child_item['view']
    child_chain = child_exploration.context["provenance_chain"]

    assert child_chain[:len(parent_chain)] == parent_chain
    assert len(child_chain) == len(parent_chain) + 1


async def test_chat_upload_flow_processes_files_directly(explorer_ui, monkeypatch):
    """Test that file uploads via chat are processed directly without opening a dialog."""
    ui = explorer_ui
    old_sources = list(ui.context.get("sources", []))

    execute_plan = AsyncMock()
    respond = AsyncMock(return_value=object())
    monkeypatch.setattr(ui, "_execute_plan", execute_plan)
    monkeypatch.setattr(ui._coordinator, "respond", respond)

    with edit_readonly(ui._chat_input):
        ui._chat_input.value_input = "Show me the uploaded data"

    with patch("panel.state.add_periodic_callback", lambda *a, **kw: None):
        with edit_readonly(ui._chat_input):
            ui._chat_input.pending_uploads = 1
            ui._chat_input.value_uploaded = {}
            ui._on_submit()

    assert ui._pending_query == "Show me the uploaded data"

    with edit_readonly(ui._chat_input):
        ui._chat_input.pending_uploads = 0
        ui._chat_input.value_uploaded = {
            "uploaded.csv": {"value": b"id,value\n1,2\n"}
        }
    ui._on_submit(wait=True)

    # Files should be processed directly without opening the dialog
    assert ui._sources_dialog_content.open is False

    # Sources should be added
    await async_wait_until(lambda: len(ui.context.get("sources", [])) > len(old_sources))

    new_sources = [src for src in ui.context["sources"] if src not in old_sources]
    assert len(new_sources) == 1
    assert "uploaded" in new_sources[0].get_tables()

    # The query should be sent to the interface
    assert ui._nav_content[0] is ui.interface
    assert ui._nav_content[0][0].object == "Show me the uploaded data"


# Tests for view transition states

async def test_initial_state_shows_splash(explorer_ui):
    """Test 1: On start the user sees just the self._splash in main."""
    # _main holds the always-mounted navigation drawer; the splash is its content pane
    assert len(explorer_ui._main) == 1
    assert explorer_ui._main[0] is explorer_ui._nav_split
    assert explorer_ui._nav_split[0] is explorer_ui._nav_drawer
    assert explorer_ui._nav_drawer[0] is explorer_ui._navigation
    assert explorer_ui._nav_content[0] is explorer_ui._splash
    # Navigation drawer starts closed
    assert explorer_ui._nav_drawer.open is False

    # Should be on home
    assert explorer_ui._explorations.value['view'] is explorer_ui._home
    assert len(explorer_ui._explorations.items) == 1  # Only home


async def test_closed_nav_drawer_reserves_toggle_gutter(explorer_ui):
    """The closed drawer's 24px toggle tab must not float over the content."""
    assert explorer_ui._nav_drawer.open is False
    assert explorer_ui._nav_drawer.min_width == 24


async def test_exploration_launch_transitions_to_split(explorer_ui):
    """Test 2: When an exploration is launched we switch from splash to split view."""
    # Initially showing splash
    assert explorer_ui._nav_content[0] is explorer_ui._splash

    # Create an exploration
    explorer_ui._explorer.param.update(table_slug="test_table")
    await explorer_ui._add_exploration_from_explorer()

    # Wait for exploration to be created
    await async_wait_until(lambda: len(explorer_ui._explorations.items) > 1)

    # After exploration is created, the content pane should transition to the split
    await async_wait_until(lambda: explorer_ui._nav_content[0] is explorer_ui._split)

    # Content pane now shows the interface/output split
    assert len(explorer_ui._main) == 1
    assert explorer_ui._main[0] is explorer_ui._nav_split
    assert explorer_ui._nav_split[0] is explorer_ui._nav_drawer
    assert explorer_ui._nav_drawer[0] is explorer_ui._navigation
    assert explorer_ui._nav_content[0] is explorer_ui._split

    # Should not be showing splash anymore
    assert explorer_ui._splash not in explorer_ui._nav_content


async def test_new_exploration_without_outputs_keeps_chat_view(explorer_ui):
    """A new exploration without outputs should not expand the split output pane."""
    explorer_ui.llm.set_responses(["No output yet"])
    chat_agent = ChatAgent(llm=explorer_ui.llm)
    plan = Plan(
        ActorTask(chat_agent),
        history=[{"content": "Just answer in chat", "role": "user"}],
        title="Chat only",
        context=explorer_ui.context
    )

    await explorer_ui._execute_plan(plan)

    assert len(explorer_ui._explorations.items) > 1
    assert explorer_ui._nav_content[0] is explorer_ui.interface
    assert explorer_ui._split not in explorer_ui._nav_content


async def test_exploration_with_pipeline_data_shows_split(explorer_ui):
    """Test 2b: When plan produces data, should show split view with navigation."""
    # Create an exploration with pipeline data
    explorer_ui._explorer.param.update(table_slug="test_table")
    await explorer_ui._add_exploration_from_explorer()

    await async_wait_until(lambda: len(explorer_ui._explorations.items) > 1)
    exploration = explorer_ui._explorations.items[1]['view']

    # Wait for views to be added (pipeline data)
    await async_wait_until(lambda: len(exploration.plan.views) > 0, timeout=5.0)

    # Should show split view; navigation is the split's left pane
    assert len(explorer_ui._main) == 1
    assert explorer_ui._main[0] is explorer_ui._nav_split
    assert explorer_ui._nav_split[0] is explorer_ui._nav_drawer
    assert explorer_ui._nav_drawer[0] is explorer_ui._navigation
    assert explorer_ui._nav_content[0] is explorer_ui._split

    # Output should contain the exploration
    assert len(explorer_ui._output) > 1
    assert explorer_ui._output[1] is exploration.view


async def test_delete_exploration_switches_to_home(explorer_ui):
    """Test 3: When deleting an exploration, switch to home if no parent exploration."""
    # Create an exploration
    explorer_ui._explorer.param.update(table_slug="test_table")
    await explorer_ui._add_exploration_from_explorer()

    await async_wait_until(lambda: len(explorer_ui._explorations.items) > 1)
    exploration_item = explorer_ui._explorations.items[1]

    # Delete the exploration
    await explorer_ui._delete_exploration(exploration_item)
    await asyncio.sleep(0.1)

    # Should switch back to home (splash view)
    assert len(explorer_ui._explorations.items) == 1
    assert explorer_ui._explorations.value['view'] is explorer_ui._home
    assert explorer_ui._main[0] is explorer_ui._nav_split
    assert explorer_ui._nav_split[0] is explorer_ui._nav_drawer
    assert explorer_ui._nav_drawer[0] is explorer_ui._navigation
    assert explorer_ui._nav_content[0] is explorer_ui._splash


async def test_delete_exploration_switches_to_parent(explorer_ui):
    """Test 3b: When deleting a child exploration, switch to parent if available."""
    # Create first exploration
    explorer_ui._explorer.param.update(table_slug="test_table")
    await explorer_ui._add_exploration_from_explorer()
    await async_wait_until(lambda: len(explorer_ui._explorations.items) > 1)
    parent_item = explorer_ui._explorations.items[1]
    parent_exploration = parent_item['view']

    sql_agent = SQLAgent(llm=explorer_ui.llm)
    test_source = explorer_ui.context["source"]
    SQLQueryWithTables = make_sql_model([(test_source.name, "test_table")])
    explorer_ui.llm.set_responses([
        SQLQueryWithTables(
            query="SELECT * FROM test_table LIMIT 5",
            table_slug="test_limit",
            tables=["test_table"]
        )
    ])

    child_plan = Plan(
        ActorTask(sql_agent),
        history=[{"content": "Show first 5 rows", "role": "user"}],
        title="First 5 rows",
        context=explorer_ui._explorations.value["view"].context,
        is_followup=True
    )

    await explorer_ui._add_exploration(child_plan, parent_exploration)

    await asyncio.sleep(0.1)

    # Verify we're currently on the child
    child_item = explorer_ui._explorations.items[1]['items'][0]  # First child of first exploration
    assert explorer_ui._explorations.value is child_item

    # Delete the child exploration
    await explorer_ui._delete_exploration(child_item)

    # Should switch back to parent exploration
    assert explorer_ui._explorations.value is explorer_ui._explorations.items[1]
    assert explorer_ui._explorations.value['view'] is parent_exploration


async def test_switch_to_report_mode_with_no_explorations(explorer_ui):
    """Test 4: When switching to report mode with no explorations, show placeholder."""
    # Initially no explorations (only home)
    assert len(explorer_ui._explorations.items) == 1

    # Switch to report mode
    explorer_ui._toggle_report_mode(True)

    # Should show placeholder message
    assert len(explorer_ui._main) == 1
    main_content = explorer_ui._nav_content[0]
    assert isinstance(main_content, Column)
    # Should contain the "No Explorations Yet" message
    assert len(main_content) >= 1

    # Navigation should show "Report"
    assert explorer_ui._current_mode == "Report"


async def test_switch_to_report_mode_with_explorations(explorer_ui):
    """Test 4b: When switching to report mode with explorations, show Report."""
    # Create an exploration
    explorer_ui._explorer.param.update(table_slug="test_table")
    await explorer_ui._add_exploration_from_explorer()
    await async_wait_until(lambda: len(explorer_ui._explorations.items) > 1)

    # Wait for views to be added
    exploration = explorer_ui._explorations.items[1]['view']
    await async_wait_until(lambda: len(exploration.plan.views) > 0, timeout=5.0)

    # Switch to report mode
    explorer_ui._handle_sidebar_event(explorer_ui._sidebar_menu.items[1])

    # Should show Report component; navigation is the split's left pane
    assert len(explorer_ui._main) == 1
    assert explorer_ui._main[0] is explorer_ui._nav_split
    assert explorer_ui._nav_split[0] is explorer_ui._nav_drawer
    assert explorer_ui._nav_drawer[0] is explorer_ui._navigation

    # Main content should be a Report instance
    assert isinstance(explorer_ui._nav_content[0], Container)
    assert len(explorer_ui._nav_content[0]) == 2

    # Navigation should show "Report"
    assert explorer_ui._current_mode == "Report"


async def test_switch_back_from_report_to_exploration(explorer_ui):
    """Test 5: When switching back from report to exploration, show selected exploration."""
    # Create an exploration
    explorer_ui._explorer.param.update(table_slug="test_table")
    await explorer_ui._add_exploration_from_explorer()
    await async_wait_until(lambda: len(explorer_ui._explorations.items) > 1)

    exploration_item = explorer_ui._explorations.items[1]
    exploration = exploration_item['view']

    # Wait for views to be added
    await async_wait_until(lambda: len(exploration.plan.views) > 0, timeout=5.0)

    # Switch to report mode
    explorer_ui._handle_sidebar_event(explorer_ui._sidebar_menu.items[1])
    assert isinstance(explorer_ui._nav_content[0], Container)

    # Switch back to exploration mode
    explorer_ui._handle_sidebar_event(explorer_ui._sidebar_menu.items[0])

    # Should show split view with the selected exploration
    assert len(explorer_ui._main) == 1
    assert explorer_ui._main[0] is explorer_ui._nav_split
    assert explorer_ui._nav_content[0] is explorer_ui._split

    # Output should contain the exploration
    assert explorer_ui._output[1] is exploration.view

    # Navigation should show "Exploration"
    assert explorer_ui._current_mode == "Exploration"


async def _add_followup(explorer_ui, title):
    """Add a followup exploration below whichever one is currently selected."""
    test_source = explorer_ui.context["source"]
    SQLQueryWithTables = make_sql_model([(test_source.name, "test_table")])
    explorer_ui.llm.set_responses([
        SQLQueryWithTables(
            query="SELECT * FROM test_table LIMIT 5",
            table_slug=f"test_{title}",
            tables=["test_table"]
        )
    ])
    parent = explorer_ui._explorations.value["view"]
    plan = Plan(
        ActorTask(SQLAgent(llm=explorer_ui.llm)),
        history=[{"content": title, "role": "user"}],
        title=title,
        context=parent.context,
        is_followup=True,
    )
    await explorer_ui._add_exploration(plan, parent)
    await asyncio.sleep(0.1)
    return plan


async def _add_root_exploration(explorer_ui):
    """Add a top level exploration and wait for it to render its views."""
    explorer_ui._explorer.param.update(table_slug="test_table")
    await explorer_ui._add_exploration_from_explorer()
    await async_wait_until(lambda: len(explorer_ui._explorations.items) > 1)
    item = explorer_ui._explorations.items[1]
    await async_wait_until(lambda: len(item['view'].plan.views) > 0, timeout=5.0)
    return item


async def test_report_includes_deeply_nested_followups(explorer_ui):
    """Followups nest arbitrarily deep, so the report must walk the whole tree."""
    root = await _add_root_exploration(explorer_ui)
    child = await _add_followup(explorer_ui, "child")
    grandchild = await _add_followup(explorer_ui, "grandchild")

    explorer_ui._handle_sidebar_event(explorer_ui._sidebar_menu.items[1])

    assert len(explorer_ui._report) == 1
    assert list(explorer_ui._report[0]) == [root['view'].plan, child, grandchild]


async def test_report_survives_a_trip_back_to_the_chat(explorer_ui):
    """The report, and any story written on it, is kept when leaving report mode."""
    await _add_root_exploration(explorer_ui)

    explorer_ui._handle_sidebar_event(explorer_ui._sidebar_menu.items[1])
    report = explorer_ui._report
    report._story.title = "Story"
    report._story.blocks = [("prose", "Some prose")]
    report._render_story()
    assert len(report._tabs) == 2

    explorer_ui._handle_sidebar_event(explorer_ui._sidebar_menu.items[0])
    explorer_ui._handle_sidebar_event(explorer_ui._sidebar_menu.items[1])

    assert explorer_ui._report is report
    assert len(report._tabs) == 2


async def test_new_exploration_rebuilds_the_report(explorer_ui):
    """A report built before a new exploration exists is out of date."""
    await _add_root_exploration(explorer_ui)

    explorer_ui._handle_sidebar_event(explorer_ui._sidebar_menu.items[1])
    report = explorer_ui._report

    explorer_ui._handle_sidebar_event(explorer_ui._sidebar_menu.items[0])
    await _add_followup(explorer_ui, "child")
    explorer_ui._handle_sidebar_event(explorer_ui._sidebar_menu.items[1])

    assert explorer_ui._report is not report
    assert len(explorer_ui._report[0]) == 2


async def test_explore_menu_item_keeps_its_icon_in_report_mode(explorer_ui):
    """Report mode owns the active state, so Explore stays inactive and outlined."""
    await _add_root_exploration(explorer_ui)
    explorer_ui._handle_sidebar_event(explorer_ui._sidebar_menu.items[1])

    explorer_ui._update_home()

    explore, report = explorer_ui._sidebar_menu.items[:2]
    assert report["active"] is True
    assert explore["active"] is False
    assert explore["icon"] == "insert_chart_outlined"


async def test_selecting_an_exploration_leaves_report_mode(explorer_ui):
    """Picking an exploration in the navigation returns to the chat."""
    item = await _add_root_exploration(explorer_ui)
    explorer_ui._handle_sidebar_event(explorer_ui._sidebar_menu.items[1])
    assert explorer_ui._current_mode == "Report"

    explorer_ui._select_exploration(item)

    assert explorer_ui._current_mode == "Exploration"
    assert explorer_ui._nav_content[0] is explorer_ui._split


async def test_navigation_pane_always_mounted(explorer_ui):
    """Navigation lives in the always-mounted drawer. It starts closed and is
    auto-opened once, when the first exploration is created."""
    # Always mounted as the left item of the row, drawer closed by default
    assert len(explorer_ui._main) == 1
    assert explorer_ui._main[0] is explorer_ui._nav_split
    assert explorer_ui._nav_split[0] is explorer_ui._nav_drawer
    assert explorer_ui._nav_drawer[0] is explorer_ui._navigation
    assert explorer_ui._nav_drawer.open is False

    # Create the first exploration
    explorer_ui._explorer.param.update(table_slug="test_table")
    await explorer_ui._add_exploration_from_explorer()
    await async_wait_until(lambda: len(explorer_ui._explorations.items) > 1)

    # Creating the first exploration reveals (opens) the navigation drawer
    await async_wait_until(lambda: explorer_ui._nav_drawer.open is True)
    explorer_ui._update_main_view()
    assert len(explorer_ui._main) == 1
    assert explorer_ui._main[0] is explorer_ui._nav_split
    assert explorer_ui._nav_split[0] is explorer_ui._nav_drawer
    assert explorer_ui._nav_drawer[0] is explorer_ui._navigation

    # Delete exploration — structure still intact
    exploration_item = explorer_ui._explorations.items[1]
    await explorer_ui._delete_exploration(exploration_item)
    assert len(explorer_ui._main) == 1
    assert explorer_ui._main[0] is explorer_ui._nav_split


class TestResolveData:

    def test_resolve_data_none(self):
        """Test that None returns an empty list."""
        result = resolve_data(None)
        assert result == []

    def test_resolve_data_single_source(self, test_source):
        """Test resolving a single Source instance."""
        result = resolve_data(test_source)
        assert len(result) == 1
        assert result[0] is test_source

    def test_resolve_data_list_of_sources(self, test_source):
        """Test resolving a list of Source instances."""
        source2 = DuckDBSource(
            uri=':memory:',
            tables={'other_table': 'SELECT 1 as id'}
        )
        result = resolve_data([test_source, source2])
        assert len(result) == 2
        assert result[0] is test_source
        assert result[1] is source2

    def test_resolve_data_dataframe(self):
        """A DataFrame becomes a queryable table instead of being dropped."""
        df = pd.DataFrame({'a': [1, 2, 3]})
        result = resolve_data(df)
        assert len(result) == 1
        assert result[0].get_tables() == ['data']
        pd.testing.assert_frame_equal(result[0].get('data'), df)

    def test_resolve_data_named_dataframes(self):
        df = pd.DataFrame({'a': [1, 2, 3]})
        result = resolve_data({'penguins': df, 'birds': df})
        assert len(result) == 1
        assert result[0].get_tables() == ['penguins', 'birds']
        pd.testing.assert_frame_equal(result[0].get('birds'), df)

    def test_resolve_data_unnamed_dataframes(self):
        df = pd.DataFrame({'a': [1, 2, 3]})
        result = resolve_data([df, df])
        assert result[0].get_tables() == ['data_0', 'data_1']

    def test_resolve_data_named_source(self, test_source):
        assert resolve_data({'sales': test_source}) == [test_source]

    def test_resolve_data_unsupported_type_raises(self):
        with pytest.raises(TypeError, match="Cannot load data of type object"):
            resolve_data(object())

    def test_resolve_data_csv_file_string(self):
        """Test resolving a CSV file path string."""
        result = resolve_data('data.csv')
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        assert source.name == PROVIDED_SOURCE_NAME
        # Table key is sanitized (dots replaced with underscores)
        assert 'data_csv' in source.tables
        # Table value is a SQL query
        assert 'READ_CSV' in source.tables['data_csv']

    def test_resolve_data_parquet_file_string(self):
        """Test resolving a Parquet file path string."""
        result = resolve_data('test_data.parquet')
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        # Table key is sanitized
        assert 'test_data_parquet' in source.tables
        assert 'READ_PARQUET' in source.tables['test_data_parquet']

    def test_resolve_data_json_file_string(self):
        """Test resolving a JSON file path string."""
        result = resolve_data('data.json')
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        assert 'data_json' in source.tables
        assert 'READ_JSON' in source.tables['data_json']

    def test_resolve_data_jsonl_file_string(self):
        """Test resolving a JSONL (newline-delimited JSON) file path string."""
        result = resolve_data('data.jsonl')
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        assert 'data_jsonl' in source.tables
        assert 'READ_JSON' in source.tables['data_jsonl']

    def test_resolve_data_ndjson_file_string(self):
        """Test resolving a NDJSON file path string."""
        result = resolve_data('data.ndjson')
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        assert 'data_ndjson' in source.tables
        assert 'READ_JSON' in source.tables['data_ndjson']

    def test_resolve_data_tsv_file_string(self):
        """Test resolving a TSV file path string."""
        result = resolve_data('data.tsv')
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        assert 'data_tsv' in source.tables
        assert 'READ_CSV' in source.tables['data_tsv']

    def test_resolve_data_parq_file_string(self):
        """Test resolving a .parq file path string."""
        result = resolve_data('data.parq')
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        assert 'data_parq' in source.tables

    def test_resolve_data_tuple_with_alias(self):
        """Test resolving a tuple of (alias, path)."""
        result = resolve_data([('my_data', 'path/to/data.csv')])
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        # The alias becomes the table key
        assert 'my_data' in source.tables
        # The value is a SQL query referencing the file
        assert 'path/to/data.csv' in source.tables['my_data']

    def test_resolve_data_remote_http_url(self):
        """Test resolving a remote HTTP URL (enables httpfs)."""
        result = resolve_data('http://example.com/data.csv')
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        # HTTP URLs should enable httpfs
        assert 'INSTALL httpfs;' in source.initializers
        assert 'LOAD httpfs;' in source.initializers

    def test_resolve_data_remote_https_url(self):
        """Test resolving a remote HTTPS URL (enables httpfs)."""
        result = resolve_data('https://example.com/data.parquet')
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        assert 'INSTALL httpfs;' in source.initializers
        assert 'LOAD httpfs;' in source.initializers

    def test_resolve_data_no_data_special_case(self):
        """Test that 'no_data' special case is handled correctly."""
        result = resolve_data('no_data')
        assert result == []

    def test_resolve_data_no_data_in_list(self):
        """Test that 'no_data' in a list is skipped but other items are processed."""
        result = resolve_data(['no_data', 'data.csv'])
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        assert 'data_csv' in source.tables

    def test_resolve_data_multiple_file_types(self):
        """Test resolving multiple file types creates single DuckDBSource."""
        result = resolve_data(['data1.csv', 'data2.parquet', 'data3.json'])
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        # Table keys are sanitized
        assert 'data1_csv' in source.tables
        assert 'data2_parquet' in source.tables
        assert 'data3_json' in source.tables

    def test_resolve_data_mixed_sources_and_files(self, test_source):
        """Test resolving a mix of Source instances and file paths."""
        result = resolve_data([test_source, 'data.csv'])
        assert len(result) == 2
        assert result[0] is test_source
        assert isinstance(result[1], DuckDBSource)
        assert 'data_csv' in result[1].tables

    def test_resolve_data_pipeline(self):
        """Test resolving a Pipeline instance creates mirror."""
        # Create a simple pipeline
        source = DuckDBSource(
            uri=':memory:',
            tables={'pipe_table': 'SELECT 1 as id'}
        )
        pipeline = Pipeline(source=source, table='pipe_table')

        result = resolve_data(pipeline)
        assert len(result) == 1
        resolved_source = result[0]
        assert isinstance(resolved_source, DuckDBSource)
        assert pipeline.name in resolved_source.mirrors
        assert resolved_source.mirrors[pipeline.name] is pipeline

    def test_resolve_data_path_object(self):
        """Test resolving a Path object."""
        path = Path('data/test.csv')
        result = resolve_data(path)
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        # Path is converted to string and sanitized for table key
        assert 'data_test_csv' in source.tables

    def test_resolve_data_duckdb_connection_string(self):
        """Test resolving a DuckDB connection string."""
        # Create a proper DuckDB file
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            db_path = Path(tmpdir) / 'test.duckdb'
            conn = duckdb.connect(str(db_path))
            conn.execute('CREATE TABLE test (id INTEGER)')
            conn.close()

            result = resolve_data(f'duckdb:///{db_path}')
            assert len(result) == 1
            source = result[0]
            assert isinstance(source, DuckDBSource)

            # Close the DuckDB connection to release file locks (required on Windows)
            source.close()

    def test_resolve_data_db_file_duckdb(self):
        """Test resolving a .db file that is actually DuckDB."""
        # Create a proper DuckDB file
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            db_path = Path(tmpdir) / 'test.db'
            conn = duckdb.connect(str(db_path))
            conn.execute('CREATE TABLE test (id INTEGER)')
            conn.close()

            result = resolve_data(str(db_path))
            assert len(result) == 1
            source = result[0]
            assert isinstance(source, DuckDBSource)

            # Close the DuckDB connection to release file locks (required on Windows)
            source.close()

    def test_resolve_data_db_file_not_found(self):
        """Test that resolving a non-existent .db file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match="Database file not found"):
            resolve_data('/nonexistent/path/to/database.db')

    def test_resolve_data_unsupported_file_type(self):
        """Test that resolving an unsupported file type raises ValueError."""
        with pytest.raises(ValueError, match="Could not determine how to load"):
            resolve_data('data.xyz')

    def test_resolve_data_dict_with_file_paths(self):
        """Test that dict with file paths uses keys as aliases."""
        result = resolve_data({'alias1': 'data1.csv', 'alias2': 'data2.parquet'})
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        # The dict keys should become the table aliases
        assert 'alias1' in source.tables
        assert 'alias2' in source.tables
        # Values are SQL queries referencing the files
        assert 'data1.csv' in source.tables['alias1']
        assert 'data2.parquet' in source.tables['alias2']

    def test_resolve_data_local_files_no_httpfs(self):
        """Test that local files don't enable httpfs."""
        result = resolve_data(['data.csv', 'data.parquet'])
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        # Local files should not have httpfs initializers
        assert source.initializers == []

    def test_resolve_data_mixed_local_and_remote(self):
        """Test resolving a mix of local and remote files."""
        result = resolve_data(['local.csv', 'https://example.com/remote.csv'])
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        # Should have httpfs because of remote file
        assert 'INSTALL httpfs;' in source.initializers
        assert 'LOAD httpfs;' in source.initializers
        # Table keys are sanitized
        assert 'local_csv' in source.tables
        assert 'https_example_com_remote_csv' in source.tables

    def test_resolve_data_db_file_sqlite(self, sqlite_db_path):
        """Test resolving a .db file that is actually SQLite."""
        result = resolve_data(str(sqlite_db_path))
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, SQLAlchemySource)

    def test_resolve_data_sqlite_connection_string(self, sqlite_db_path):
        """Test resolving a SQLite connection string."""
        result = resolve_data(f'sqlite:///{sqlite_db_path}')
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, SQLAlchemySource)

    def test_resolve_data_empty_list(self):
        """Test that an empty list returns an empty list."""
        result = resolve_data([])
        assert result == []

    def test_resolve_data_empty_dict(self):
        """Test that an empty dict returns an empty list."""
        result = resolve_data({})
        assert result == []

    def test_resolve_data_source_memory_uri(self):
        """Test that the created DuckDBSource uses memory URI."""
        result = resolve_data('data.csv')
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        assert source.uri == ':memory:'

    def test_resolve_data_provided_source_name(self):
        """Test that created DuckDBSource has the PROVIDED_SOURCE_NAME."""
        result = resolve_data('data.csv')
        assert len(result) == 1
        source = result[0]
        assert source.name == PROVIDED_SOURCE_NAME

    def test_resolve_data_multiple_pipelines(self):
        """Test resolving multiple Pipeline instances."""
        source1 = DuckDBSource(
            uri=':memory:',
            tables={'table1': 'SELECT 1 as id'}
        )
        source2 = DuckDBSource(
            uri=':memory:',
            tables={'table2': 'SELECT 2 as id'}
        )
        pipeline1 = Pipeline(source=source1, table='table1')
        pipeline2 = Pipeline(source=source2, table='table2')

        result = resolve_data([pipeline1, pipeline2])
        assert len(result) == 1
        source = result[0]
        assert isinstance(source, DuckDBSource)
        assert pipeline1.name in source.mirrors
        assert pipeline2.name in source.mirrors

    def test_resolve_data_pipeline_and_files(self):
        """Test resolving a mix of Pipeline and file paths."""
        source = DuckDBSource(
            uri=':memory:',
            tables={'pipe_table': 'SELECT 1 as id'}
        )
        pipeline = Pipeline(source=source, table='pipe_table')

        result = resolve_data([pipeline, 'data.csv'])
        assert len(result) == 1
        duckdb_source = result[0]
        assert isinstance(duckdb_source, DuckDBSource)
        assert pipeline.name in duckdb_source.mirrors
        # Table key is sanitized
        assert 'data_csv' in duckdb_source.tables

    @pytest.mark.skipif(not HAS_XARRAY, reason="xarray not installed")
    def test_resolve_data_netcdf_file(self):
        """Test resolving a NetCDF file creates XArraySQLSource."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            nc_path = Path(tmpdir) / 'test.nc'
            ds = xr.Dataset({'temperature': (('lat', 'lon'), np.random.rand(3, 4))})
            try:
                ds.to_netcdf(nc_path)
            except Exception:
                pytest.skip("NetCDF write backend unavailable")
            result = resolve_data(str(nc_path))
            assert len(result) == 1
            assert isinstance(result[0], XArraySQLSource)
            assert 'temperature' in result[0].get_tables()

    def test_resolve_data_xarray_import_error(self):
        """Test graceful error when xarray-sql not installed."""
        with patch('lumen.sources.xarray_sql.try_import_xarray', return_value=None):
            with pytest.raises(ImportError, match="xarray"):
                resolve_data('data.nc')

    @pytest.mark.skipif(not HAS_XARRAY, reason="xarray not installed")
    def test_resolve_data_mixed_xarray_and_csv(self):
        """Test that .nc creates separate source while .csv goes to DuckDB."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            nc_path = Path(tmpdir) / 'test.nc'
            ds = xr.Dataset({'temp': (('x',), np.array([1.0, 2.0]))})
            try:
                ds.to_netcdf(nc_path)
            except Exception:
                pytest.skip("NetCDF write backend unavailable")
            result = resolve_data([str(nc_path), 'data.csv'])
            assert len(result) == 2
            xarray_sources = [s for s in result if isinstance(s, XArraySQLSource)]
            duckdb_sources = [s for s in result if isinstance(s, DuckDBSource)]
            assert len(xarray_sources) == 1
            assert len(duckdb_sources) == 1


def _frames():
    data = {'a': [1, 2, 3]}
    yield 'pandas', lambda: pd.DataFrame(data)
    yield 'polars', lambda: pytest.importorskip('polars').DataFrame(data)
    yield 'pyarrow', lambda: pytest.importorskip('pyarrow').table(data)
    yield 'relation', lambda: duckdb.sql('SELECT * FROM range(1, 4) t(a)')


@pytest.mark.parametrize('make', [m for _, m in _frames()], ids=[n for n, _ in _frames()])
def test_read_frame(make):
    source = read(make())
    assert source.get_tables() == ['data']
    assert list(source.get('data')['a']) == [1, 2, 3]


def test_read_loads_extensions():
    source = read(pd.DataFrame({'a': [1]}), extensions=['json'])
    assert isinstance(source, DuckDBSource)
    assert source.initializers[-2:] == ['INSTALL json;', 'LOAD json;']
    assert source.execute("SELECT json_extract('{\"a\": 1}', '$.a') AS a").iloc[0, 0] == '1'


def test_read_extensions_into_a_non_duckdb_source_raises():
    xr = pytest.importorskip('xarray')
    pytest.importorskip('xarray_sql')
    grid = xr.Dataset({'t': (('x',), [1.0, 2.0])})
    with pytest.raises(ValueError, match='extensions load into DuckDB'):
        read(grid, extensions=['json'])


def test_read_mixed_dict_is_one_source(tmp_path):
    pl = pytest.importorskip('polars')
    csv = tmp_path / 'orders.csv'
    pd.DataFrame({'amount': [10, 20]}).to_csv(csv, index=False)
    source = read({'people': pd.DataFrame({'name': ['a', 'b']}), 'scores': pl.DataFrame({'s': [1.5]}), 'orders': str(csv)})
    assert sorted(source.get_tables()) == ['orders', 'people', 'scores']
    totals = source.execute('SELECT (SELECT COUNT(*) FROM people) AS p, (SELECT SUM(amount) FROM orders) AS o')
    assert totals.to_dict('records') == [{'p': 2, 'o': 30.0}]


def test_read_mixed_dict_joins_a_frame_a_grid_and_a_connection(tmp_path):
    xr = pytest.importorskip('xarray')
    pytest.importorskip('xarray_sql')
    conn = duckdb.connect(str(tmp_path / 'user.duckdb'))
    conn.execute("CREATE TABLE orders AS SELECT * FROM (VALUES ('A', 10), ('B', 20)) t(species, amount)")
    grid = xr.Dataset({'temp': (('species', 'day'), [[9.0, 11.0], [19.0, 21.0]])}, coords={'species': ['A', 'B'], 'day': [1, 2]})
    source = read({'people': pd.DataFrame({'species': ['A', 'B'], 'mass': [3700, 5000]}), 'climate': grid, 'shop': conn})

    assert sorted(source.get_tables()) == ['climate', 'orders', 'people']
    joined = source.execute(
        'SELECT p.species, o.amount, AVG(c.temp) AS temp FROM people p '
        'JOIN orders o USING (species) JOIN climate c USING (species) GROUP BY ALL ORDER BY 1'
    )
    assert joined.values.tolist() == [['A', 10, 10.0], ['B', 20, 20.0]]
    # The user's database only ever had its own table
    assert conn.execute('SELECT table_name FROM information_schema.tables').fetchall() == [('orders',)]


def test_read_mixed_connection_table_clashing_with_a_frame_raises():
    conn = duckdb.connect()
    conn.execute('CREATE TABLE people AS SELECT 1 AS a')
    with pytest.raises(ValueError, match="'people' has the same name"):
        read({'people': pd.DataFrame({'a': [2]}), 'shop': conn})


def test_read_mixed_connection_table_clashing_with_an_unnamed_frame_raises():
    conn = duckdb.connect()
    conn.execute('CREATE TABLE data AS SELECT 1 AS a')
    with pytest.raises(ValueError, match="'data' has the same name"):
        read([pd.DataFrame({'a': [2]}), conn])


def test_read_two_grids_share_one_source():
    xr = pytest.importorskip('xarray')
    pytest.importorskip('xarray_sql')
    a = xr.Dataset({'t': ('x', [1.0, 2.0])}, coords={'x': [0, 1]})
    b = xr.Dataset({'u': ('x', [3.0, 4.0])}, coords={'x': [0, 1]})
    source = read({'a': a, 'b': b})
    assert source.execute('SELECT SUM(t + u) AS s FROM a JOIN b USING (x)').iloc[0, 0] == 10.0


def _view_sql(source, name):
    """The SQL of a DuckDB view; a table copied into DuckDB has none."""
    rows = source._connection.execute('SELECT sql FROM duckdb_views() WHERE view_name = ?', [name]).fetchall()
    return rows[0][0] if rows else ''


def test_read_glob_stays_a_scan_over_the_files(tmp_path):
    for i in range(2):
        pd.DataFrame({'a': range(i * 5, i * 5 + 5)}).to_parquet(tmp_path / f'part{i}.parquet')
    source = read({'parts': str(tmp_path / '*.parquet')})
    # A view reading the files on each query, not a table copied into DuckDB
    assert 'parquet' in _view_sql(source, 'parts').lower()
    assert source.execute('SELECT COUNT(*) AS n, MAX(a) AS m FROM parts').values.tolist() == [[10, 9]]


def test_read_url_is_queried_over_http(tmp_path):
    import functools
    import http.server
    import threading
    try:
        duckdb.connect().execute('LOAD httpfs')
    except duckdb.Error:
        pytest.skip('DuckDB httpfs extension is not available')
    pd.DataFrame({'a': [1, 2, 3]}).to_parquet(tmp_path / 'remote.parquet')
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(tmp_path))
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f'http://127.0.0.1:{server.server_port}/remote.parquet'
        source = read({'remote': url})
        assert url in _view_sql(source, 'remote')
        assert source.execute('SELECT SUM(a) AS s FROM remote').iloc[0, 0] == 6
    finally:
        server.shutdown()


def test_read_keeps_a_chunked_dataset_lazy():
    xr = pytest.importorskip('xarray')
    pytest.importorskip('xarray_sql')
    pytest.importorskip('dask')
    ds = xr.Dataset({'t': (('x', 'y'), np.arange(400.0).reshape(20, 20))}).chunk({'x': 5})
    source = read(ds)
    assert source.execute('SELECT COUNT(*) AS n FROM t WHERE x < 5').iloc[0, 0] == 100
    # Still dask-backed after the query, so nothing was loaded whole
    assert source._dataset.t.chunks is not None


def test_read_geojson_names_its_crs_on_the_column_type(tmp_path):
    gpd = pytest.importorskip('geopandas')
    from shapely.geometry import Point
    gpd.GeoDataFrame({'n': ['a']}, geometry=[Point(13.4, 52.5)], crs='EPSG:4326').to_file(tmp_path / 'p.geojson')
    source = read(str(tmp_path / 'p.geojson'))
    table = source.get_tables()[0]
    types = dict((row[0], row[1]) for row in source._connection.execute(f'DESCRIBE "{table}"').fetchall())
    assert types['geometry'] == "GEOMETRY('EPSG:4326')"


def test_read_duckdb_connection():
    conn = duckdb.connect()
    conn.execute('CREATE TABLE t AS SELECT * FROM range(3) r(a)')
    source = read(conn)
    assert source.get_tables() == ['t']
    assert len(source.get('t')) == 3


@pytest.mark.parametrize('as_array', [False, True], ids=['dataset', 'dataarray'])
def test_read_xarray(as_array):
    xr = pytest.importorskip('xarray')
    pytest.importorskip('xarray_sql')
    da = xr.DataArray(np.arange(3.0), dims='x', coords={'x': [0, 1, 2]}, name='temp')
    source = read(da if as_array else da.to_dataset())
    assert isinstance(source, XArraySQLSource)
    assert source.get_tables() == ['temp']
    assert list(source.get('temp').sort_values('x')['temp']) == [0.0, 1.0, 2.0]


def test_read_names_a_dataarray_from_its_key():
    xr = pytest.importorskip('xarray')
    pytest.importorskip('xarray_sql')
    da = xr.DataArray(np.arange(3.0), dims='x', coords={'x': [0, 1, 2]})
    assert read({'temp': da}).get_tables() == ['temp']


def test_read_several_sources_raises():
    # Ready-made Sources stay as they are, so two of them cannot be one source
    first, second = DuckDBSource(uri=':memory:', tables={}), DuckDBSource(uri=':memory:', tables={})
    with pytest.raises(ValueError, match='resolved to 2 sources'):
        read([first, second])


def test_read_duckdb_connection_leaves_it_open():
    conn = duckdb.connect()
    conn.execute('CREATE TABLE t AS SELECT 1 AS a')
    read(conn).close()
    assert conn.execute('SELECT a FROM t').fetchone() == (1,)


def test_read_pipeline_lists_its_table():
    pipeline = Pipeline(source=DuckDBSource.from_df({'t': pd.DataFrame({'a': [1, 2]})}), table='t')
    source = read({'t': pipeline})
    assert source.get_tables() == ['t']
    assert list(source.get('t')['a']) == [1, 2]
    assert len(read(pipeline).get(pipeline.name)) == 2


def test_lumen_read_does_not_import_lumen_ai():
    code = (
        "import sys, lumen, pandas as pd; lumen.read(pd.DataFrame({'a': [1]})); "
        "assert 'lumen.ai' not in sys.modules"
    )
    subprocess.run([sys.executable, '-c', code], check=True)


def test_lumen_read_is_exposed():
    import lumen
    assert lumen.read(pd.DataFrame({'a': [1]})).get_tables() == ['data']


class TestCLIPathValidation:
    """Tests for CLI path validation in command/ai.py."""

    def test_zarr_directory_accepted(self):
        """Test that .zarr directories pass validation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            zarr_path = Path(tmpdir) / 'test.zarr'
            zarr_path.mkdir()
            # Validation should not raise for .zarr directories
            path = Path(str(zarr_path))
            assert path.exists()
            assert path.is_dir()
            assert str(zarr_path).endswith('.zarr')

    def test_random_directory_rejected(self):
        """Test that non-zarr directories are rejected by validation logic."""
        with tempfile.TemporaryDirectory() as tmpdir:
            dir_path = Path(tmpdir) / 'not_zarr'
            dir_path.mkdir()
            path = Path(str(dir_path))
            # Should be rejected: is a directory but not .zarr
            assert path.is_dir()
            assert not str(dir_path).endswith('.zarr')


class TestLumenAIServeYamlRouting:
    """A YAML dashboard spec (`lumen serve app.yaml`) needs no LLM provider
    and must be handled by the base Serve command, not routed into the
    AIHandler machinery that only understands data files (#1780)."""

    def _build_args(self, *files):
        parser = argparse.ArgumentParser()
        sub = parser.add_subparsers()
        LumenAIServe(sub.add_parser("serve"))
        return parser.parse_args(["serve", *files])

    def test_yaml_files_skip_aihandler_routing(self):
        args = self._build_args("app.yaml")
        original = bokeh_serve.build_single_handler_applications
        try:
            with patch.object(Serve, "invoke", return_value=True) as base_invoke:
                result = LumenAIServe(argparse.ArgumentParser()).invoke(args)
            assert result is True
            assert base_invoke.called
            # The AIHandler route must never have been installed for a pure
            # yaml spec, since it is what feeds the path into
            # resolve_data() and raises "Could not determine how to load".
            assert bokeh_serve.build_single_handler_applications is original
        finally:
            bokeh_serve.build_single_handler_applications = original

    def test_data_files_still_use_aihandler_routing(self):
        args = self._build_args("data.csv")
        original = bokeh_serve.build_single_handler_applications
        try:
            with patch.object(Serve, "invoke", return_value=True):
                with patch("lumen.command.ai.get_available_llm", return_value=OpenAI):
                    LumenAIServe(argparse.ArgumentParser()).invoke(args)
            # A real data file must still go through the AIHandler-backed
            # build_single_handler_applications override.
            assert bokeh_serve.build_single_handler_applications is not original
        finally:
            bokeh_serve.build_single_handler_applications = original

    def test_uppercase_yaml_suffix_skips_aihandler_routing(self):
        """A case-differing suffix (Windows/macOS default filesystems are
        case-insensitive) must route the same as a lowercase one, not fall
        through to the AIHandler branch (#1780)."""
        args = self._build_args("app.YAML")
        original = bokeh_serve.build_single_handler_applications
        try:
            with patch.object(Serve, "invoke", return_value=True) as base_invoke:
                result = LumenAIServe(argparse.ArgumentParser()).invoke(args)
            assert result is True
            assert base_invoke.called
            assert bokeh_serve.build_single_handler_applications is original
        finally:
            bokeh_serve.build_single_handler_applications = original

    def test_llm_model_url_configures_llamacpp(self):
        url = "https://huggingface.co/org/repo-GGUF/blob/main/model.gguf?chat_format=chatml"
        parser = argparse.ArgumentParser()
        sub = parser.add_subparsers()
        LumenAIServe(sub.add_parser("serve"))
        args = parser.parse_args(["serve", "data.csv", "--llm-model-url", url])
        original = bokeh_serve.build_single_handler_applications
        try:
            with patch.object(Serve, "invoke", return_value=True):
                with patch("lumen.ai.llm.LlamaCpp.warmup") as warmup:
                    LumenAIServe(argparse.ArgumentParser()).invoke(args)
            warmup.assert_called_once_with({
                "default": {"repo_id": "org/repo-GGUF", "filename": "model.gguf", "chat_format": "chatml"}
            })
        finally:
            bokeh_serve.build_single_handler_applications = original

    def test_yaml_route_resets_stale_aihandler_override(self):
        """A prior in-process invoke() call for a data file leaves the
        AIHandler-backed closure installed; a later yaml-only invoke() call
        must restore the original before delegating, not reuse it (#1780)."""
        original = bokeh_serve.build_single_handler_applications
        try:
            data_args = self._build_args("data.csv")
            with patch.object(Serve, "invoke", return_value=True):
                with patch("lumen.command.ai.get_available_llm", return_value=OpenAI):
                    LumenAIServe(argparse.ArgumentParser()).invoke(data_args)
            stale_closure = bokeh_serve.build_single_handler_applications
            assert stale_closure is not original

            yaml_args = self._build_args("app.yaml")
            with patch.object(Serve, "invoke", return_value=True):
                LumenAIServe(argparse.ArgumentParser()).invoke(yaml_args)
            assert bokeh_serve.build_single_handler_applications is original
        finally:
            bokeh_serve.build_single_handler_applications = original


def _invoke_serve(*argv, data="data.csv", build=False):
    """Run ``lumen-ai serve`` without starting a server, optionally building the app."""
    parser = argparse.ArgumentParser()
    LumenAIServe(parser.add_subparsers().add_parser("serve"))
    args = parser.parse_args(["serve", data, *argv])
    original = bokeh_serve.build_single_handler_applications
    try:
        with patch.object(Serve, "invoke", return_value=True):
            LumenAIServe(argparse.ArgumentParser()).invoke(args)
        if build:
            bokeh_serve.build_single_handler_applications([data])
    finally:
        bokeh_serve.build_single_handler_applications = original


def test_ui_detects_llm_when_created_not_when_imported(monkeypatch):
    """A key set after ``import lumen.ai`` is still picked up, as in a notebook."""
    for env_var in PROVIDER_ENV_VARS.values():
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    assert isinstance(ExplorerUI().llm, Groq)


def test_serve_passes_detected_provider_to_app(capsys, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    data = str(Path(__file__).parents[1] / "sources" / "test.csv")
    with patch("lumen.command.ai.get_available_llm", return_value=Groq):
        _invoke_serve(data=data, build=True)
    out = capsys.readouterr().out
    assert "Using Groq because GROQ_API_KEY is set" in out
    assert "llm = lmai.llm.Groq()" in out


def test_serve_llm_model_url_uses_llama_cpp():
    with patch.object(LlamaCpp, "warmup") as warmup:
        _invoke_serve("--llm-model-url", "https://huggingface.co/org/repo/blob/main/model.gguf")
    assert warmup.call_args.args[0]["default"]["filename"] == "model.gguf"


@pytest.mark.parametrize("argv, quiet", [([], True), (["--log-level", "debug"], False)])
def test_serve_quiets_instructor_retry_log(monkeypatch, argv, quiet):
    """Lumen sends one attempt and handles the error itself, so instructor's
    per-attempt error log only duplicates it, except when debugging."""
    logger = logging.getLogger("instructor.v2.retry")
    monkeypatch.setattr(logger, "level", logging.NOTSET)
    _invoke_serve("--provider", "openai", *argv)
    assert (logger.level == logging.CRITICAL) is quiet


def test_serve_cli_provider_missing_from_path_exits(capsys):
    with patch("lumen.command.ai.shutil.which", return_value=None), pytest.raises(SystemExit):
        _invoke_serve("--provider", "claude-code")
    assert "`claude` was not found on your PATH" in capsys.readouterr().err


def test_serve_cli_provider_signed_out_exits(capsys):
    with (
        patch("lumen.command.ai.shutil.which", return_value="/usr/bin/claude"),
        patch.object(ClaudeCode, "signed_in", return_value=False),
        pytest.raises(SystemExit),
    ):
        _invoke_serve("--provider", "claude-code")
    assert "Claude Code CLI reports no signed-in user" in capsys.readouterr().err


@pytest.mark.parametrize("pulled, argv, warning", [
    (None, [], "Could not reach Ollama at http://localhost:11434"),
    (None, ["--provider-endpoint", "http://gpu:11434/v1"], "Could not reach Ollama at http://gpu:11434/v1"),
    (["qwen3.5:9b"], ["--model", "gemma4:26b"], "`ollama pull gemma4:26b`, or use --model qwen3.5:9b"),
    (["qwen3.5:latest"], ["--model", "qwen3.5"], None),
    (["qwen3.5:9b"], ["--model", "qwen3.5:9b"], None),
])
def test_serve_ollama_preflight_warns(capsys, pulled, argv, warning):
    with patch("lumen.command.ai.ollama_models", return_value=pulled) as models:
        _invoke_serve("--provider", "ollama", *argv)
    out = capsys.readouterr().out
    if warning:
        assert warning in out
    else:
        assert "Warning" not in out
    assert models.call_args.args[0] == (argv[1] if argv[:1] == ["--provider-endpoint"] else None)


@pytest.mark.parametrize("pulled, ollama_hint", [
    (None, "install Ollama, then `ollama pull"),
    ([], "Ollama is running with no models: `ollama pull"),
    (["qwen3.5:9b"], "--provider ollama --model qwen3.5:9b"),
])
def test_serve_without_provider_lists_keyless_options(capsys, pulled, ollama_hint):
    with (
        patch("lumen.command.ai.get_available_llm", return_value=None),
        patch("lumen.command.ai.ollama_models", return_value=pulled),
        patch("lumen.command.ai.local_cli_providers", return_value={ClaudeCode: True, CopilotCli: None}),
        pytest.raises(SystemExit),
    ):
        _invoke_serve()
    message = capsys.readouterr().err
    assert "--provider kilo" in message
    assert "signed in to: --provider claude-code" in message
    assert "Sign in to one of these coding CLIs first: --provider copilot-cli" in message
    assert ollama_hint in message
    assert "OPENAI_API_KEY" in message


@pytest.mark.skipif(not HAS_XARRAY, reason="xarray not installed")
class TestXarrayUploadHandler:
    """Tests for the xarray upload handler."""

    def test_upload_handler_returns_dict(self):
        """Upload handlers should be returned for all xarray extensions."""
        handlers = UI._get_xarray_upload_handlers()
        assert isinstance(handlers, dict)
        for ext in ('nc', 'nc4', 'netcdf', 'h5', 'hdf5', 'he5', 'zarr',
                    'grib', 'grib2', 'grb', 'grb2'):
            assert ext in handlers

    def test_upload_handler_creates_source_from_nc(self):
        """Upload handler should create XArraySQLSource from NetCDF bytes."""
        # Create a NetCDF file in memory
        ds = xr.Dataset({'temp': (('x',), np.array([1.0, 2.0, 3.0]))})
        buf = io.BytesIO()
        try:
            ds.to_netcdf(buf)
        except Exception:
            pytest.skip("NetCDF write backend unavailable")
        buf.seek(0)

        handlers = UI._get_xarray_upload_handlers()
        source = handlers['nc'](context={}, file_obj=buf, alias='test_data', filename='test')

        assert isinstance(source, XArraySQLSource)
        assert 'temp' in source.get_tables()
        assert source.name == 'test_data'

    def test_upload_handler_returns_empty_without_xarray(self):
        """Upload handlers should be empty if xarray-sql not installed."""
        with patch('lumen.ai.ui.try_import_xarray', return_value=None):
            handlers = UI._get_xarray_upload_handlers()
            assert handlers == {}


# --- Tests for on_edit callback ---

async def test_edit_message_truncates_and_resends(explorer_ui):
    """Test that editing a message removes it and all subsequent messages,
    then re-sends the edited content."""
    ui = explorer_ui

    # Populate interface with some messages
    ui.interface.send("Original question", user="User", respond=False)
    ui.interface.send("Here is the answer", user="Assistant", respond=False)
    ui.interface.send("Follow-up question", user="User", respond=False)
    ui.interface.send("Follow-up answer", user="Assistant", respond=False)
    assert len(ui.interface.objects) == 4

    # Replace callback with a no-op to prevent actual LLM calls
    async def noop_callback(contents, user, instance):
        return

    ui.interface.callback = noop_callback

    # Trigger the edit callback on the first message (index 0)
    await ui.interface.edit_callback("Edited question", 0, ui.interface)

    # All 4 original messages should be removed, replaced by the edited one
    assert len(ui.interface.objects) == 1
    assert ui.interface.objects[0].object == "Edited question"


async def test_edit_last_message_resends(explorer_ui):
    """Test editing the last (most recent) user message."""
    ui = explorer_ui

    ui.interface.send("Only question", user="User", respond=False)
    assert len(ui.interface.objects) == 1

    async def noop_callback(contents, user, instance):
        return

    ui.interface.callback = noop_callback

    await ui.interface.edit_callback("Better question", 0, ui.interface)

    assert len(ui.interface.objects) == 1
    assert ui.interface.objects[0].object == "Better question"


async def test_edit_middle_message_removes_subsequent(explorer_ui):
    """Test editing a middle message removes only messages after it."""
    ui = explorer_ui

    ui.interface.send("First question", user="User", respond=False)
    ui.interface.send("First answer", user="Assistant", respond=False)
    ui.interface.send("Second question", user="User", respond=False)
    ui.interface.send("Second answer", user="Assistant", respond=False)
    assert len(ui.interface.objects) == 4

    async def noop_callback(contents, user, instance):
        return

    ui.interface.callback = noop_callback

    # Edit the third message (index 2) — should keep messages 0,1 and remove 2,3
    await ui.interface.edit_callback("Revised second question", 2, ui.interface)

    assert len(ui.interface.objects) == 3
    assert ui.interface.objects[0].object == "First question"
    assert ui.interface.objects[1].object == "First answer"
    assert ui.interface.objects[2].object == "Revised second question"


async def test_edit_blocked_while_busy(explorer_ui):
    """Test that editing is blocked when the assistant is responding."""
    ui = explorer_ui

    ui.interface.send("A question", user="User", respond=False)
    ui.interface.send("An answer", user="Assistant", respond=False)
    assert len(ui.interface.objects) == 2

    async def noop_callback(contents, user, instance):
        return

    ui.interface.callback = noop_callback

    # Simulate busy state
    ui._idle.clear()

    await ui.interface.edit_callback("Edited while busy", 0, ui.interface)

    # Nothing should have changed — edit was blocked
    assert len(ui.interface.objects) == 2
    assert ui.interface.objects[0].object == "A question"
    assert ui.interface.objects[1].object == "An answer"

    # Restore idle state
    ui._idle.set()


async def test_edit_updates_logs(explorer_ui, tmp_path):
    """Test that editing marks removed messages in the logs."""
    ui = explorer_ui

    # Set up a mock for _logs
    mock_logs = MagicMock()
    ui._logs = mock_logs

    ui.interface.send("Question", user="User", respond=False)
    ui.interface.send("Answer", user="Assistant", respond=False)

    msg0_id = id(ui.interface.objects[0])
    msg1_id = id(ui.interface.objects[1])

    async def noop_callback(contents, user, instance):
        return

    ui.interface.callback = noop_callback

    await ui.interface.edit_callback("New question", 0, ui.interface)

    # Both original messages should be marked as removed
    removed_ids = {
        call.kwargs.get('message_id') or call.args[0]
        for call in mock_logs.update_status.call_args_list
    }
    assert msg0_id in removed_ids
    assert msg1_id in removed_ids

    # All calls should have removed=True
    for call in mock_logs.update_status.call_args_list:
        assert call.kwargs.get('removed') is True


async def test_edit_works_without_logs(explorer_ui):
    """Test that editing works when logging is disabled (_logs is None)."""
    ui = explorer_ui
    ui._logs = None

    ui.interface.send("Question", user="User", respond=False)
    ui.interface.send("Answer", user="Assistant", respond=False)

    async def noop_callback(contents, user, instance):
        return

    ui.interface.callback = noop_callback

    # Should not raise even though _logs is None
    await ui.interface.edit_callback("Edited question", 0, ui.interface)

    assert len(ui.interface.objects) == 1
    assert ui.interface.objects[0].object == "Edited question"


async def test_edit_callback_is_set_on_interface(explorer_ui):
    """Test that edit_callback is properly wired to the ChatInterface."""
    ui = explorer_ui
    assert ui.interface.edit_callback is not None
    assert inspect.iscoroutinefunction(ui.interface.edit_callback)


# --- Tests for on_edit exploration lifecycle ---

async def _create_successful_exploration(ui):
    """Helper: execute a plan with SQLAgent + ChatAgent to create an exploration."""
    test_source = ui.context["source"]
    SQLQueryWithTables = make_sql_model([(test_source.name, "test_table")])
    ui.llm.set_responses([
        SQLQueryWithTables(
            query="SELECT SUM(value) as value_sum FROM test_table",
            table_slug="test_sql_agg",
            tables=["test_table"]
        ),
        "Summary of results"
    ])
    sql_agent = SQLAgent(llm=ui.llm)
    chat_agent = ChatAgent(llm=ui.llm)
    plan = Plan(
        ActorTask(sql_agent),
        ActorTask(chat_agent),
        history=[{"content": "Sum value column", "role": "user"}],
        title="Sum of value",
        context=ui.context
    )
    await ui._execute_plan(plan)


async def test_edit_on_exploration_removes_old_and_switches_to_home(explorer_ui):
    """Editing on a non-Home exploration should remove it and switch to Home
    so re-send creates a fresh exploration instead of a duplicate."""
    ui = explorer_ui
    await _create_successful_exploration(ui)

    # Verify exploration was created
    assert len(ui._explorations.items) == 2
    old_exploration = ui._exploration['view']
    assert old_exploration.plan is not None
    old_context = old_exploration.context

    # Replace callback with noop to isolate the cleanup logic
    async def noop_callback(contents, user, instance):
        return

    ui.interface.callback = noop_callback

    # Edit a message
    await ui.interface.edit_callback("Edited query", 0, ui.interface)

    # Old exploration should be removed, back on Home
    assert len(ui._explorations.items) == 1
    assert ui._explorations.value['view'] is ui._home
    assert ui._exploration['view'] is ui._home
    assert ui._last_synced is ui._home

    # Old exploration context should be cleared
    assert len(old_context) == 0


async def test_edit_on_home_preserves_behavior(explorer_ui):
    """Editing on Home (no exploration) should just truncate and resend,
    without any exploration manipulation."""
    ui = explorer_ui

    # We're on Home — no exploration created
    assert len(ui._explorations.items) == 1
    assert ui._exploration['view'] is ui._home

    ui.interface.send("Question", user="User", respond=False)
    ui.interface.send("Answer", user="Assistant", respond=False)

    async def noop_callback(contents, user, instance):
        return

    ui.interface.callback = noop_callback

    await ui.interface.edit_callback("Edited question", 0, ui.interface)

    # Still on Home, no explorations added or removed
    assert len(ui._explorations.items) == 1
    assert ui._exploration['view'] is ui._home
    assert len(ui.interface.objects) == 1
    assert ui.interface.objects[0].object == "Edited question"


async def test_edit_on_exploration_does_not_duplicate_tabs(explorer_ui):
    """After editing on an exploration, the old exploration should be removed
    so re-send cannot create a duplicate alongside it."""
    ui = explorer_ui
    await _create_successful_exploration(ui)

    assert len(ui._explorations.items) == 2
    old_exploration = ui._exploration['view']
    old_plan = old_exploration.plan

    # Replace callback with noop to isolate cleanup behavior
    async def noop_callback(contents, user, instance):
        return

    ui.interface.callback = noop_callback

    # Trigger edit - removes old exploration, re-sends through noop
    await ui.interface.edit_callback("Show me the average", 0, ui.interface)

    # Old exploration must be gone - at most Home + possibly new (never 3)
    assert len(ui._explorations.items) <= 2

    # Old exploration must not appear anywhere in the tree
    for item in ui._explorations.items:
        assert item['view'] is not old_exploration
        for child in item.get('items', []):
            assert child['view'] is not old_exploration

    # Old plan was cleaned up (watchers unwatched)
    assert old_plan._current == 0  # reset by cleanup()


async def test_edit_on_parent_exploration_removes_children(explorer_ui):
    """Editing on a parent exploration should also remove its child
    (followup) explorations and clean up their plans."""
    ui = explorer_ui
    await _create_successful_exploration(ui)

    assert len(ui._explorations.items) == 2
    parent_item = ui._explorations.items[1]
    parent_exploration = parent_item['view']

    # Create a child (followup) exploration under the parent
    test_source = ui.context["source"]
    SQLQueryWithTables = make_sql_model([(test_source.name, "test_table")])
    ui.llm.set_responses([
        SQLQueryWithTables(
            query="SELECT * FROM test_table LIMIT 5",
            table_slug="test_limit",
            tables=["test_table"]
        )
    ])
    sql_agent = SQLAgent(llm=ui.llm)
    child_plan = Plan(
        ActorTask(sql_agent),
        history=[{"content": "Show first 5 rows", "role": "user"}],
        title="First 5 rows",
        context=parent_exploration.context,
        is_followup=True
    )
    await ui._add_exploration(child_plan, parent_exploration)
    await asyncio.sleep(0.1)

    # Re-fetch parent_item after _add_exploration may have updated it
    parent_item = ui._explorations.items[1]

    # Verify child was created under parent
    assert len(parent_item.get('items', [])) == 1
    child_item = parent_item['items'][0]
    child_context = child_item['view'].context

    # Switch back to parent for the edit
    ui._explorations.value = ui._exploration = parent_item

    async def noop_callback(contents, user, instance):
        return

    ui.interface.callback = noop_callback

    # Edit on the parent - should remove parent AND child
    await ui.interface.edit_callback("Edited query", 0, ui.interface)

    # Back to Home, parent removed (child goes with it)
    assert len(ui._explorations.items) == 1
    assert ui._exploration['view'] is ui._home

    # Child context should be cleared
    assert len(child_context) == 0


async def test_edit_on_second_exploration_preserves_first(explorer_ui):
    """When two consecutive explorations exist and the user edits on the
    second one, only the second exploration (sql_2 + spec_2) should be
    removed. The first exploration (sql_1 + spec_1) must remain intact."""
    ui = explorer_ui
    test_source = ui.context["source"]
    SQLQueryWithTables = make_sql_model([(test_source.name, "test_table")])

    # --- Create exploration 1 (sql_1 + spec_1) ---
    ui.llm.set_responses([
        SQLQueryWithTables(
            query="SELECT category, SUM(value) as total FROM test_table GROUP BY category",
            table_slug="test_cat_agg",
            tables=["test_table"]
        ),
        "Revenue by category summary"
    ])
    sql_agent_1 = SQLAgent(llm=ui.llm)
    chat_agent_1 = ChatAgent(llm=ui.llm)
    plan_1 = Plan(
        ActorTask(sql_agent_1),
        ActorTask(chat_agent_1),
        history=[{"content": "Show revenue by category", "role": "user"}],
        title="Revenue by Category",
        context=ui.context
    )
    await ui._execute_plan(plan_1)

    assert len(ui._explorations.items) == 2
    exploration_1_item = ui._explorations.items[1]
    exploration_1 = exploration_1_item['view']
    exploration_1_context = dict(exploration_1.context)  # snapshot

    # Switch back to Home to create a second exploration
    home_item = ui._explorations.items[0]
    ui._explorations.value = ui._exploration = home_item
    ui._last_synced = ui._home

    # --- Create exploration 2 (sql_2 + spec_2) ---
    ui.llm.set_responses([
        SQLQueryWithTables(
            query="SELECT id, value FROM test_table ORDER BY value DESC",
            table_slug="test_top_values",
            tables=["test_table"]
        ),
        "Top values summary"
    ])
    sql_agent_2 = SQLAgent(llm=ui.llm)
    chat_agent_2 = ChatAgent(llm=ui.llm)
    plan_2 = Plan(
        ActorTask(sql_agent_2),
        ActorTask(chat_agent_2),
        history=[{"content": "Show top values", "role": "user"}],
        title="Top Values",
        context=ui.context
    )
    await ui._execute_plan(plan_2)

    assert len(ui._explorations.items) == 3  # Home + exp1 + exp2
    exploration_2_item = ui._explorations.items[2]
    exploration_2 = exploration_2_item['view']
    exploration_2_context = exploration_2.context

    # Navigate to exploration 2
    ui._explorations.value = ui._exploration = exploration_2_item

    # Replace callback with noop to isolate cleanup behavior
    async def noop_callback(contents, user, instance):
        return

    ui.interface.callback = noop_callback

    # --- Edit on exploration 2 ---
    await ui.interface.edit_callback("Edited query", 0, ui.interface)

    # Exploration 2 should be removed
    assert len(ui._explorations.items) == 2  # Home + exp1 only
    assert ui._exploration['view'] is ui._home

    # Exploration 2 context should be cleared
    assert len(exploration_2_context) == 0

    # Exploration 1 must still exist with its sql and context intact
    assert ui._explorations.items[1] is exploration_1_item
    assert exploration_1_item['view'] is exploration_1
    assert exploration_1.plan is not None
    assert "pipeline" in exploration_1.context
    assert "table" in exploration_1.context
    assert "sql" in exploration_1.context


async def test_edit_on_child_exploration_switches_to_parent(explorer_ui):
    """Editing on a nested (followup) exploration should remove only that
    child and switch to the parent, not all the way back to Home."""
    ui = explorer_ui
    await _create_successful_exploration(ui)

    assert len(ui._explorations.items) == 2
    parent_item = ui._explorations.items[1]
    parent_exploration = parent_item['view']

    # Create a child (followup) exploration under the parent
    test_source = ui.context["source"]
    SQLQueryWithTables = make_sql_model([(test_source.name, "test_table")])
    ui.llm.set_responses([
        SQLQueryWithTables(
            query="SELECT * FROM test_table LIMIT 5",
            table_slug="test_limit",
            tables=["test_table"]
        )
    ])
    sql_agent = SQLAgent(llm=ui.llm)
    child_plan = Plan(
        ActorTask(sql_agent),
        history=[{"content": "Show first 5 rows", "role": "user"}],
        title="First 5 rows",
        context=parent_exploration.context,
        is_followup=True
    )
    await ui._add_exploration(child_plan, parent_exploration)
    await asyncio.sleep(0.1)

    # Re-fetch parent_item after _add_exploration may have updated it
    parent_item = ui._explorations.items[1]

    # Verify child was created and switch to it
    assert len(parent_item.get('items', [])) == 1
    child_item = parent_item['items'][0]
    child_context = child_item['view'].context
    ui._explorations.value = ui._exploration = child_item

    async def noop_callback(contents, user, instance):
        return

    ui.interface.callback = noop_callback

    # Edit on the child -- should remove child and switch to parent
    await ui.interface.edit_callback("Edited followup", 0, ui.interface)

    # Should be on parent, not Home
    assert ui._exploration['view'] is parent_exploration
    assert ui._exploration['view'] is not ui._home
    assert ui._last_synced is parent_exploration

    # Child should be removed from parent's items
    assert len(ui._exploration.get('items', [])) == 0
    assert len(child_context) == 0

    # Parent and Home still intact
    assert len(ui._explorations.items) == 2
    assert parent_exploration.plan is not None


def test_resolve_data_geojson_startup(tmp_path):
    """A .geojson path at startup loads via read_geo_file instead of raising (gh-1900)."""
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Polygon

    gdf = gpd.GeoDataFrame(
        {"county": ["A", "B"], "population": [10, 20]},
        geometry=[
            Polygon([(0, 0), (1, 0), (1, 1)]),
            Polygon([(1, 1), (2, 1), (2, 2)]),
        ],
        crs="EPSG:4326",
    )
    path = tmp_path / "counties.geojson"
    gdf.to_file(path, driver="GeoJSON")

    sources = resolve_data([str(path)])

    assert len(sources) == 1
    source = sources[0]
    assert "counties" in source.get_tables()
    # geometry is registered as a real GEOMETRY column; ST_AsText returns text so
    # this verifies loading without needing the GEOMETRY fetch fix from #1903
    wkt = source.execute("SELECT ST_AsText(geometry) AS wkt FROM counties LIMIT 1")
    assert wkt["wkt"].iloc[0].startswith("POLYGON")


def test_resolve_data_geojson_startup_keeps_crs(tmp_path):
    """The CRS read_geo_file captures must reach the source, so the fetched
    geometry comes back geographic instead of CRS-less."""
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Polygon

    gdf = gpd.GeoDataFrame(
        {"county": ["A"]},
        geometry=[Polygon([(0, 0), (1, 0), (1, 1)])],
        crs="EPSG:4326",
    )
    path = tmp_path / "counties.geojson"
    gdf.to_file(path, driver="GeoJSON")

    (source,) = resolve_data([str(path)])

    assert source.geometry_crs == "EPSG:4326"
    result = source.get("counties")
    assert result.crs is not None
    assert result.crs.to_epsg() == 4326


# ---------------------------------------------------------------------------
# Resolved model footer label (issue #2043)
# ---------------------------------------------------------------------------

def test_ensure_model_label_adds_label(explorer_ui):
    """_ensure_model_label appends model name to timestamp_format when
    the LLM has a resolved model name."""
    ui = explorer_ui
    ui.llm._resolved_model = "gpt-test"
    message = type('Message', (), {'timestamp_format': '%H:%M'})()
    ui._ensure_model_label(message)
    assert "(used gpt-test)" in message.timestamp_format
    assert message.timestamp_format.startswith('%H:%M')


def test_ensure_model_label_no_duplicate(explorer_ui):
    """_ensure_model_label does not add a second label if one already exists."""
    ui = explorer_ui
    ui.llm._resolved_model = "gpt-test"
    message = type('Message', (), {'timestamp_format': '%H:%M'})()
    ui._ensure_model_label(message)
    ui._ensure_model_label(message)
    assert message.timestamp_format.count("(used gpt-test)") == 1


def test_ensure_model_label_skips_when_no_model(explorer_ui):
    """_ensure_model_label is a no-op when _resolved_model is None."""
    ui = explorer_ui
    ui.llm._resolved_model = None
    message = type('Message', (), {'timestamp_format': '%H:%M'})()
    ui._ensure_model_label(message)
    assert message.timestamp_format == '%H:%M'


def test_cli_code_execution_choices_match_explorer_ui():
    """Every --code-execution value the CLI accepts has to be one ExplorerUI accepts."""
    parser = argparse.ArgumentParser()
    LumenAIServe(parser)
    choices = next(a.choices for a in parser._actions if a.dest == "code_execution")

    assert choices == ExplorerUI.param.code_execution.objects
    assert parser.parse_args(["--code-execution", "allow"]).code_execution == "allow"


def test_cli_version_reports_the_installed_version(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["lumen-ai", "--version"])
    with pytest.raises(SystemExit):
        main()

    assert capsys.readouterr().out.strip() == f"Lumen AI {__version__}"


def _bar_editor(source):
    from lumen.ai.editors import VegaLiteEditor
    from lumen.pipeline import Pipeline
    from lumen.views.base import VegaLiteView
    table = source.get_tables()[0]
    data = source.get(table)
    column = next(c for c in data.columns if not pd.api.types.is_numeric_dtype(data[c]))
    view = VegaLiteView(
        pipeline=Pipeline(source=source, table=table),
        spec={"mark": "bar", "encoding": {"x": {"field": column, "type": "nominal"}}},
    )
    return VegaLiteEditor(component=view), column, data


async def test_a_click_in_an_exploration_chart_asks_the_chat_about_it(explorer_ui, monkeypatch):
    from lumen.ai.selection import CLICK
    editor, column, data = _bar_editor(explorer_ui.context["source"])
    sent = []
    monkeypatch.setattr(explorer_ui.interface, "send", lambda message, **kwargs: sent.append((message, kwargs)))
    box = explorer_ui._ask_box(editor)
    assert not box.visible and "params" not in editor.component.spec

    value = data[column].iloc[0]
    editor.component._panel.selection.param.update(**{CLICK: [{column: value}]})
    assert box.visible
    _selected, (question, ask), _answers = box
    question.value_input = "What is this?"
    ask.clicks += 1
    await async_wait_until(lambda: len(sent) == 1)
    message, kwargs = sent[0]
    assert kwargs == {"respond": True}
    assert message.startswith("What is this?\n\nThis is about") and str(value) in message


async def test_an_exploration_chart_tab_ends_with_the_ask_box(explorer_ui, monkeypatch):
    editor, _column, _data = _bar_editor(explorer_ui.context["source"])
    exploration = SimpleNamespace(plan=[SimpleNamespace(views=[editor])])
    monkeypatch.setattr(explorer_ui, "_render_pop_out", lambda *args: Row())
    _title, tab = explorer_ui._render_view(exploration, editor)
    assert isinstance(tab[1], VSplit) and not tab[-1].visible and len(tab) == 3


async def test_an_exploration_table_tab_has_no_ask_box(explorer_ui):
    explorer_ui._explorer.param.update(table_slug="test_table")
    await explorer_ui._add_exploration_from_explorer()
    await async_wait_until(lambda: len(explorer_ui._explorations.items) > 1)
    exploration = explorer_ui._explorations.items[1]['view']
    await async_wait_until(lambda: len(exploration.plan.views) > 0)
    sql_output = next(v for v in exploration.plan.views if isinstance(v, SQLEditor))
    _title, tab = explorer_ui._render_view(exploration, sql_output)
    assert len(tab) == 2


async def test_a_click_on_a_point_in_an_exploration_finds_its_row_by_number(explorer_ui):
    from lumen.ai.editors import VegaLiteEditor
    from lumen.ai.selection import CLICK, Selected, watch_clicks
    from lumen.pipeline import Pipeline
    from lumen.views.base import VegaLiteView
    source = read({"birds": pd.DataFrame({"bill": [58.0, 46.5], "flipper": [181.0, 207.0], "species": ["A", "B"]})})
    view = VegaLiteView(pipeline=Pipeline(source=source, table="birds"), spec={"mark": "point", "encoding": {
        "x": {"field": "flipper", "type": "quantitative"}, "y": {"field": "bill", "type": "quantitative"},
        "color": {"field": "species", "type": "nominal"}}})
    editor = VegaLiteEditor(component=view)
    box = explorer_ui._ask_box(editor)
    # Vega-Lite sends whole floats as JSON integers
    editor.component._panel.selection.param.update(**{CLICK: [{"bill": 58}, {"flipper": 181}, {"species": "A"}]})
    assert box.visible and box[0].object == "**Selected:** bill: 58, flipper: 181, species: A"


async def test_explorer_ui_initial_document_sources_dicts(llm, test_source):
    """Initial document dicts with text/metadata are indexed and linked to initial tables (gh-949)."""
    from lumen.ai.agents.document_list import DocumentListAgent
    from lumen.ai.tools.document_llm_tools import make_document_vector_llm_tools
    from lumen.ai.tools.metadata_lookup import MetadataLookup

    ui = ExplorerUI(
        data=test_source,
        document_sources=[
            {
                "text": "Fiscal year starts in April and excludes tax.",
                "metadata": {"source": "docs/sales_metadata.txt", "owner": "analytics"},
            }
        ],
        llm=llm,
    )
    await ui._sync_document_sources()

    assert [m["filename"] for m in ui._source_catalog._available_metadata] == ["sales_metadata.txt"]
    assert ui._source_catalog._available_metadata[0]["metadata"]["owner"] == "analytics"
    assert ui.context["visible_docs"] == {"sales_metadata.txt"}
    assert test_source.metadata["test_table"]["docs"] == ["sales_metadata.txt"]

    stored = ui.document_vector_store.filter_by({"filename": "sales_metadata.txt", "type": "document"})
    assert len(stored) == 1
    assert stored[0]["metadata"]["owner"] == "analytics"

    lookup = MetadataLookup(
        vector_store=ui.vector_store,
        document_vector_store=ui.document_vector_store,
    )
    chunks = await lookup._query_documents("fiscal year", ui.context)
    assert [c.filename for c in chunks] == ["sales_metadata.txt"]

    doc_tools = make_document_vector_llm_tools(ui.context)
    assert len(doc_tools) == 2
    assert "sales_metadata.txt" in doc_tools[0].function()
    assert DocumentListAgent()._get_items({"metaset": SimpleNamespace(has_docs=True, docs=chunks)}) == {
        "Documents": ["sales_metadata.txt"]
    }


async def test_explorer_ui_initial_document_sources_glob_mapping_and_dedup(llm, test_source, tmp_path):
    """Initial document_sources support glob patterns, explicit dict mappings, duplicate filenames, and a dedicated store."""
    from lumen.ai.embeddings import NumpyEmbeddings
    from lumen.ai.vector_store import NumpyVectorStore

    first = tmp_path / "a_metadata.txt"
    first.write_text("Alpha policy notes", encoding="utf-8")
    second = tmp_path / "b_metadata.txt"
    second.write_text("Beta policy notes", encoding="utf-8")
    guide = tmp_path / "guide.md"
    guide.write_text("# Guide\nColumn definitions", encoding="utf-8")
    dup_dir = tmp_path / "nested"
    dup_dir.mkdir()
    dup_guide = dup_dir / "guide.md"
    dup_guide.write_text("# Nested Guide", encoding="utf-8")

    doc_store = NumpyVectorStore(embeddings=NumpyEmbeddings())
    main_store = NumpyVectorStore(embeddings=NumpyEmbeddings())
    ui = ExplorerUI(
        data=test_source,
        document_sources=[
            str(tmp_path / "*_metadata.txt"),
            guide,
            dup_guide,
            {"custom_notes.md": first},
        ],
        vector_store=main_store,
        document_vector_store=doc_store,
        llm=llm,
    )
    await ui._sync_document_sources()

    filenames = [m["filename"] for m in ui._source_catalog._available_metadata]
    assert filenames == ["a_metadata.txt", "b_metadata.txt", "guide.md", "guide_1.md", "custom_notes.md"]
    assert len(doc_store.filter_by({"type": "document"})) == 5
    assert main_store.filter_by({"type": "document"}) == []


async def test_explorer_ui_initial_document_sources_without_data(llm, tmp_path):
    """ExplorerUI accepts document_sources without initial tabular data."""
    from lumen.ai.tools.metadata_lookup import MetadataLookup

    doc = tmp_path / "notes.md"
    doc.write_text("Standalone documentation note", encoding="utf-8")

    ui = ExplorerUI(document_sources=doc, llm=llm)
    await ui._sync_document_sources()

    assert ui.context["sources"] == []
    assert [m["filename"] for m in ui._source_catalog._available_metadata] == ["notes.md"]
    lookup = MetadataLookup(
        vector_store=ui.vector_store,
        document_vector_store=ui.document_vector_store,
    )
    chunks = await lookup._query_documents("standalone note", ui.context)
    assert [c.filename for c in chunks] == ["notes.md"]


async def test_explorer_ui_initial_document_sources_url_async(llm):
    """URL document_sources are converted asynchronously via markitdown rather than blocking __init__."""
    mock_mdit = MagicMock()
    mock_mdit.convert_url.return_value = SimpleNamespace(text_content="Remote doc body")

    with patch("lumen.ai.ui.get_markitdown", return_value=mock_mdit):
        ui = ExplorerUI(document_sources="https://example.com/manual.md", llm=llm)
        mock_mdit.convert_url.assert_not_called()
        await ui._sync_document_sources()

    mock_mdit.convert_url.assert_called_once_with("https://example.com/manual.md")
    assert [m["filename"] for m in ui._source_catalog._available_metadata] == ["manual.md"]
    assert ui._source_catalog._available_metadata[0]["content"] == "Remote doc body"


@pytest.mark.parametrize(
    ("bad_source", "exc_type"),
    [
        ("nonexistent_document_file.md", FileNotFoundError),
        ("", ValueError),
        ("   ", ValueError),
        ({"": "doc.md"}, ValueError),
        ({"filename": "only_name.md"}, ValueError),
        ({"text": None}, ValueError),
        (12345, TypeError),
    ],
)
def test_explorer_ui_invalid_document_sources_raise(llm, bad_source, exc_type):
    with pytest.raises(exc_type):
        ExplorerUI(document_sources=bad_source, llm=llm)


def test_explorer_ui_directory_document_source_raises(llm, tmp_path):
    with pytest.raises(ValueError, match="directory"):
        ExplorerUI(document_sources=tmp_path, llm=llm)


async def test_explorer_ui_initial_document_sources_pdf_and_non_utf8(llm, tmp_path):
    """PDF raw_bytes and non-UTF-8 text files are preserved cleanly across catalog and document store."""
    pdf_path = tmp_path / "manual.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%test")
    latin1_path = tmp_path / "latin1.txt"
    latin1_path.write_bytes("Café résumé notes".encode("latin-1"))

    mock_mdit = MagicMock()
    mock_mdit.convert_stream.return_value = SimpleNamespace(text_content="Extracted PDF text")
    with patch("lumen.ai.config.get_markitdown", return_value=mock_mdit):
        ui = ExplorerUI(document_sources=[pdf_path, latin1_path], llm=llm)
        await ui._sync_document_sources()

    entries = {m["filename"]: m for m in ui._source_catalog._available_metadata}
    assert entries["manual.pdf"]["content"] == "Extracted PDF text"
    assert entries["manual.pdf"]["raw_bytes"] == b"%PDF-1.4\n%test"
    assert "notes" in entries["latin1.txt"]["content"]


async def test_explorer_ui_initial_document_sources_url_failure_does_not_abort(llm):
    """A failing URL document logs a warning without preventing other document sources from indexing."""
    mock_mdit = MagicMock()
    mock_mdit.convert_url.side_effect = RuntimeError("network down")

    with patch("lumen.ai.ui.get_markitdown", return_value=mock_mdit):
        ui = ExplorerUI(
            document_sources=["https://example.com/guide", {"text": "Local fallback", "metadata": {"filename": "local.md"}}],
            llm=llm,
        )
        await ui._sync_document_sources()

    assert [m["filename"] for m in ui._source_catalog._available_metadata] == ["local.md"]
    assert len(ui.document_vector_store.filter_by({"filename": "local.md", "type": "document"})) == 1


async def test_explorer_ui_doc_only_metadata_lookup_respond_does_not_keyerror(llm, tmp_path):
    """MetadataLookup.respond works cleanly on doc-only UI context without tables_metadata."""
    from lumen.ai.tools.metadata_lookup import MetadataLookup

    doc = tmp_path / "policy.md"
    doc.write_text("Refund window is 30 days.", encoding="utf-8")

    ui = ExplorerUI(document_sources=doc, llm=llm)
    await ui._sync_document_sources()
    ctx = {
        "sources": [],
        "source_catalog": ui._source_catalog,
        "vector_store": ui.vector_store,
        "document_vector_store": ui.document_vector_store,
    }
    lookup = MetadataLookup(vector_store=ui.vector_store, document_vector_store=ui.document_vector_store)
    _, out = await lookup.respond([{"role": "user", "content": "refund window"}], ctx)
    assert out["metaset"].has_docs
    assert out["metaset"].docs[0].filename == "policy.md"


async def test_explorer_ui_late_source_associates_initial_documents(llm, test_source, tmp_path):
    """Uploading/syncing a table after doc-only startup associates initial docs with the new table."""
    doc = tmp_path / "guide.md"
    doc.write_text("Late association guide.", encoding="utf-8")

    ui = ExplorerUI(document_sources=doc, llm=llm)
    await ui._sync_document_sources()
    assert ui.context["sources"] == []

    await ui._sync_sources(SimpleNamespace(new={"source": test_source}))
    assert "guide.md" in ui.context["visible_docs"]
    assert test_source.metadata["test_table"]["docs"] == ["guide.md"]
