import datetime as dt
import io
import json
import logging
import re

from typing import NotRequired, get_args
from unittest.mock import AsyncMock, patch

import pandas as pd
import param
import pytest

try:
    import lumen.ai  # noqa
except ModuleNotFoundError:
    pytest.skip("lumen.ai could not be imported, skipping tests.", allow_module_level=True)

from instructor.dsl.partial import Partial
from panel.pane import Image
from panel.tests.util import async_wait_until
from panel_material_ui import (
    Card, ChatFeed, ChatMessage, ChatStep, Column, Typography,
)
from pydantic import ValidationError

from lumen.ai.agents import (
    ChatAgent, SourceAgent, SQLAgent, ValidationAgent,
)
from lumen.ai.agents.sql import make_sql_model
from lumen.ai.config import PROMPTS_DIR
from lumen.ai.context import ContextModel
from lumen.ai.controls.ingest import (
    BaseSourceControls, FileSourceControls, UploadedFileRow,
)
from lumen.ai.coordinator import (
    Coordinator, DependencyResolver, Plan, Planner,
)
from lumen.ai.coordinator.base import Checklist
from lumen.ai.coordinator.dependency import make_agent_model
from lumen.ai.coordinator.planner import make_plan_model
from lumen.ai.editors import SQLEditor
from lumen.ai.models import ReplaceLine, RetrySpec, ThinkingYesNo
from lumen.ai.report import ActorTask
from lumen.ai.schemas import get_metaset
from lumen.ai.tools import FunctionTool, define_tool
from lumen.ai.utils import content_to_text, render_template
from lumen.config import SOURCE_TABLE_SEPARATOR
from lumen.sources.duckdb import DuckDBSource


async def test_planner_instantiate():
    Planner()


def _add_one(value: int) -> int:
    return value + 1


@define_tool(
    requires=["value"],
    provides=["result"],
    purpose="Add one to a value",
    render_output=True,
)
def _add_one_from_context(value: int) -> int:
    return value + 1


async def test_coordinator_instantiates_function_tools(llm):
    coordinator = Coordinator(llm=llm, tools=[_add_one])
    tool = coordinator._tools["main"][0]
    assert isinstance(tool, FunctionTool)
    assert tool.function is _add_one
    assert tool.llm is llm


async def test_coordinator_instantiates_annotated_function_tools(llm):
    coordinator = Coordinator(llm=llm, tools=[_add_one_from_context])
    tool = coordinator._tools["main"][0]
    assert isinstance(tool, FunctionTool)
    assert tool.function is _add_one_from_context
    assert tool.requires == ["value"]
    assert tool.provides == ["result"]
    assert tool.purpose == "Add one to a value"
    assert tool.render_output is True


async def test_planner_empty_plan(llm):
    plan_model = make_plan_model(["ChatAgent"], [])

    llm.set_responses([
        ThinkingYesNo(chain_of_thought="Simple greeting", yes=False),
        plan_model(chain_of_thought="Say Hello", title="Hello!", steps=[])
    ])

    planner = Planner(llm=llm)

    plan = await planner.respond([{'role': 'user', 'content': 'Hello?'}], {})

    assert isinstance(plan, Plan)
    assert plan.title == "Hello!"
    assert len(plan) == 0

    assert len(planner.interface) == 1
    isinstance(planner.interface[0].object, Card)
    title, todos = planner.interface[0].object.header

    assert title.object == "🧾 Checklist ready..."
    assert todos.object == ""


async def test_planner_headless_answers_without_interface(llm, caplog):
    PlanModel = make_plan_model(["ChatAgent"], [])
    (StepModel,) = get_args(PlanModel.__annotations__['steps'])

    llm.set_responses([
        PlanModel(
            chain_of_thought="Just use ChatAgent",
            title="Hello!",
            steps=[StepModel(actor="ChatAgent", instruction="Say Hello!", title="Hello Reply")]
        ),
        "Hello there!",
    ])

    planner = Planner(llm=llm, headless=True)
    planner._check_clarification_needed = AsyncMock()
    with caplog.at_level(logging.INFO, logger="lumen"):
        plan = await planner.respond([{'role': 'user', 'content': 'Hello?'}], {})
        outputs, _ = await plan.execute()

    assert planner.interface is None
    assert planner.steps_layout is None
    assert plan.status == "success"
    assert outputs[-1].object == "Hello there!"
    assert "Hello Reply..." in caplog.messages
    planner._check_clarification_needed.assert_not_awaited()
    with pytest.raises(RuntimeError, match="headless"):
        planner.__panel__()


def test_actor_step_without_interface_logs_its_title(caplog):
    with caplog.at_level(logging.INFO, logger="lumen"):
        with ChatAgent(interface=None)._add_step(title="Loading data", success_title="Loaded data") as step:
            step.stream("ignored")
    assert caplog.messages == ["Loading data", "Loaded data"]


def test_actor_step_without_interface_logs_failure_as_warning(caplog):
    with caplog.at_level(logging.INFO, logger="lumen"), pytest.raises(RuntimeError):
        with ChatAgent(interface=None)._add_step(title="Loading data") as step:
            step.failed_title = "Could not load data"
            raise RuntimeError("boom")
    assert [(r.levelno, r.message) for r in caplog.records] == [
        (logging.INFO, "Loading data"), (logging.WARNING, "Could not load data"),
    ]


def test_coordinator_headless_rejects_an_interface():
    with pytest.raises(ValueError, match="headless"):
        Planner(headless=True, interface=ChatFeed())


def test_coordinator_headless_subclass_default():
    class HeadlessPlanner(Planner):
        headless = param.Boolean(default=True, constant=True)

    assert HeadlessPlanner().interface is None


async def test_planner_headless_raises_planning_errors(llm):
    def fail():
        raise RuntimeError("LLM unavailable")

    llm.set_responses([fail])
    planner = Planner(llm=llm, headless=True)
    with pytest.raises(RuntimeError, match="LLM unavailable"):
        await planner.respond([{'role': 'user', 'content': 'Hello?'}], {})


async def test_dependency_resolver_headless_raises_agent_errors(llm):
    resolver = DependencyResolver(llm=llm, agents=[ChatAgent(), SQLAgent()], headless=True)
    resolver._pre_plan = AsyncMock(side_effect=lambda m, c, agents, tools: (agents, tools, {}))
    resolver._choose_agent = AsyncMock(side_effect=RuntimeError("LLM unavailable"))
    with pytest.raises(RuntimeError, match="LLM unavailable"):
        await resolver.respond([{'role': 'user', 'content': 'Hello?'}], {})


async def test_dependency_resolver_plans_single_agent_without_choosing(llm):
    agent = ChatAgent()
    resolver = DependencyResolver(llm=llm, agents=[agent], headless=True)
    resolver._choose_agent = AsyncMock(side_effect=AssertionError("no choice needed"))
    plan = await resolver._compute_plan([{'role': 'user', 'content': 'Hello?'}], {}, {"ChatAgent": agent}, {}, {})
    assert [task.actor for task in plan] == [agent]


class _RowsOutputs(ContextModel):

    rows: list


class _RowsInputs(ContextModel):

    rows: list

    note: NotRequired[str]


class _RowsProvider(ChatAgent):

    purpose = param.String(default="Loads rows.")

    output_schema = _RowsOutputs


class _OtherRowsProvider(_RowsProvider):

    purpose = param.String(default="Loads other rows.")


class _RowsConsumer(ChatAgent):

    purpose = param.String(default="Summarizes rows.")

    input_schema = _RowsInputs


def _choice(names, choice, primary=False):
    return make_agent_model(names, primary=primary)(chain_of_thought=f"Use {choice}.", agent_or_tool=choice)


async def test_dependency_resolver_plans_a_provider_for_a_required_input(llm):
    consumer, provider = _RowsConsumer(), _RowsProvider()
    resolver = DependencyResolver(llm=llm, agents=[ChatAgent(), consumer, provider], headless=True)
    names = ["ChatAgent", "_RowsConsumer", "_RowsProvider"]
    llm.set_responses([_choice(names, "_RowsConsumer", primary=True)])
    plan = await resolver.respond([{'role': 'user', 'content': 'Summarize the rows'}], {})
    assert [task.actor for task in plan] == [provider, consumer]


async def test_dependency_resolver_chooses_between_providers(llm):
    consumer, provider, other = _RowsConsumer(), _RowsProvider(), _OtherRowsProvider()
    resolver = DependencyResolver(llm=llm, agents=[consumer, provider, other], headless=True)
    llm.set_responses([
        _choice(["_RowsConsumer", "_RowsProvider", "_OtherRowsProvider"], "_RowsConsumer", primary=True),
        _choice(["_RowsProvider", "_OtherRowsProvider"], "_OtherRowsProvider"),
    ])
    with patch.object(resolver, "_fill_model", wraps=resolver._fill_model) as fill:
        plan = await resolver.respond([{'role': 'user', 'content': 'Summarize the rows'}], {})
    assert [task.actor for task in plan] == [other, consumer]
    system = fill.call_args.args[1]
    assert "`_OtherRowsProvider`\n  Provides: ['rows']" in system
    assert "('rows',)" in system


async def test_dependency_resolver_reports_a_dependency_nothing_provides(llm):
    resolver = DependencyResolver(llm=llm, agents=[ChatAgent(), _RowsConsumer()], headless=True)
    llm.set_responses([_choice(["ChatAgent", "_RowsConsumer"], "_RowsConsumer", primary=True)])
    with pytest.raises(ValueError, match="No agent or tool can provide rows"):
        await resolver.respond([{'role': 'user', 'content': 'Summarize the rows'}], {})


async def test_dependency_resolver_skips_optional_inputs(llm):
    consumer = _RowsConsumer()
    resolver = DependencyResolver(llm=llm, agents=[ChatAgent(), consumer], headless=True)
    llm.set_responses([_choice(["ChatAgent", "_RowsConsumer"], "_RowsConsumer", primary=True)])
    plan = await resolver.respond([{'role': 'user', 'content': 'Summarize the rows'}], {"rows": []})
    assert [task.actor for task in plan] == [consumer]


async def test_dependency_resolver_offers_actors_by_the_names_it_keys_them_by(llm, monkeypatch):
    monkeypatch.setattr(param.parameterized, "object_count", 100_000)
    resolver = DependencyResolver(llm=llm, agents=[ChatAgent()], tools=[_add_one], headless=True)
    with patch.object(resolver, "_get_model", side_effect=RuntimeError("stop")) as get_model:
        with pytest.raises(RuntimeError, match="stop"):
            await resolver._choose_agent([{'role': 'user', 'content': 'Hello?'}], {})

    names = get_model.call_args.kwargs["agent_names"]
    assert {"ChatAgent", "_add_one"} <= set(names)
    assert not any(re.search(r"\d{5}$", name) for name in names)


async def test_planner_unanswerable_plan_tells_the_chat_why(llm):
    plan_model = make_plan_model(["ChatAgent"], [])
    reason = "No table has an elevation column."
    llm.set_responses([
        ThinkingYesNo(chain_of_thought="Clear", yes=False),
        plan_model(chain_of_thought="No elevation", title="No data", steps=[], unanswerable=reason),
    ])
    planner = Planner(llm=llm)

    plan = await planner.respond([{'role': 'user', 'content': 'Elevation of Berlin?'}], {})

    assert plan.unanswerable == reason and len(plan) == 0
    assert any(str(message.object) == reason for message in planner.interface.objects)

    await plan.execute()
    assert plan.steps_layout.header[0].object == "ℹ️ The data cannot answer 'No data'"


async def test_planner_empty_plan_with_validation(llm):
    plan_model = make_plan_model(["ChatAgent"], [])

    llm.set_responses([
        ThinkingYesNo(chain_of_thought="Nothing to plan", yes=False),
        plan_model(chain_of_thought="Nothing to do", title="Empty", steps=[])
    ])

    planner = Planner(llm=llm, agents=[ChatAgent(), ValidationAgent()], validation_enabled=True)

    plan = await planner.respond([{'role': 'user', 'content': 'How many rows?'}], {})

    assert isinstance(plan, Plan)
    assert plan.title == "Empty"
    assert len(plan) == 0


async def test_planner_simple_plan(llm):
    PlanModel = make_plan_model(["ChatAgent"], [])

    (StepModel,) = get_args(PlanModel.__annotations__['steps'])

    llm.set_responses([
        ThinkingYesNo(chain_of_thought="Simple greeting", yes=False),
        PlanModel(
            chain_of_thought="Just use ChatAgent",
            title="Hello!",
            steps=[
            StepModel(
                actor="ChatAgent",
                instruction="Say Hello!",
                title="Hello Reply"
            )
        ])
    ])

    planner = Planner(llm=llm)

    plan = await planner.respond([{'role': 'user', 'content': 'Hello?'}], {})

    assert len(planner.interface) == 1
    steps_layout = planner.interface[0].object
    isinstance(steps_layout, Card)
    assert len(steps_layout) == 2
    reasoning_step = steps_layout[1]
    isinstance(reasoning_step, Card)
    assert reasoning_step.title == "Plan with 1 steps created"
    assert len(reasoning_step) == 1
    assert reasoning_step[0].object == "Just use ChatAgent"
    title, todos = steps_layout.header
    assert title.object == "🧾 Checklist ready..."
    assert todos.object == "- ⚪ Say Hello!"

    assert isinstance(plan, Plan)
    assert plan.title == "Hello!"
    assert plan.steps_layout is steps_layout
    assert len(plan) == 1
    assert isinstance(plan[0], ActorTask)
    assert plan[0].instruction == "Say Hello!"
    assert plan[0].title == "Hello Reply"
    assert isinstance(plan[0].actor, ChatAgent)


async def test_planner_error(llm):
    PlanModel = make_plan_model(["ChatAgent"], [])

    (StepModel,) = get_args(PlanModel.__annotations__['steps'])

    def invalid_plan():
        return PlanModel(
            chain_of_thought="Just use ChatAgent",
            title="Hello!",
            steps=[
                StepModel(
                    actor="Invalid",
                    instruction="Say Hello!",
                    title="Hello Reply"
                )
            ])

    # Planning reasks once, so both attempts must fail
    llm.set_responses([
        ThinkingYesNo(chain_of_thought="Invalid plan", yes=False),
        invalid_plan,
        invalid_plan,
    ])

    planner = Planner(llm=llm)
    planner.interface.callback_exception = "verbose"

    plan = await planner.respond([{'role': 'user', 'content': 'Hello?'}], {})

    assert plan is None

    assert len(planner.interface) == 1
    steps_layout = planner.interface[0].object
    isinstance(steps_layout, Card)
    assert len(steps_layout) == 2
    reasoning_step = steps_layout[1]
    isinstance(reasoning_step, Card)
    assert reasoning_step.title == "Internal execution error during planning stage."
    title, todos = steps_layout.header
    assert title.object == "Planner could not settle on a plan of action to perform the requested query. Please restate your request."
    assert todos.object is None


@pytest.mark.parametrize("text, instruction", [
    ("Use SQLAgent to calculate the total.", "Use SQLAgent to calculate the total."),
    ("SQLAgent: calculate the total", "calculate the total"),
    ("`SQLAgent`: calculate the total", "calculate the total"),
    ("`SQLAgent` to calculate the total", "`SQLAgent` to calculate the total"),
])
def test_plan_model_coerces_string_steps(text, instruction):
    PlanModel = make_plan_model(["SQLAgent", "ChatAgent"], [])
    plan = PlanModel(chain_of_thought="", title="Total", steps=[text])
    assert plan.steps[0].actor == "SQLAgent"
    assert plan.steps[0].instruction == instruction


def test_plan_model_coerces_string_steps_while_streaming():
    PlanModel = make_plan_model(["SQLAgent", "ChatAgent"], [])
    plan = Partial[PlanModel].model_validate({"chain_of_thought": "", "title": "", "steps": ["ChatAgent: summarize"]})
    assert plan.steps[0].actor == "ChatAgent"


@pytest.mark.parametrize("text", [
    "Calculate the total",
    "After SQLAgent returns, have ChatAgent summarize",
])
def test_plan_model_rejects_string_step_without_single_actor(text):
    PlanModel = make_plan_model(["SQLAgent", "ChatAgent"], [])
    with pytest.raises(ValidationError):
        PlanModel(chain_of_thought="", title="Total", steps=[text])


def test_plan_model_schema_has_no_refs():
    # Streaming sends the Partial model's schema, not the plan model's.
    schema = json.dumps(Partial[make_plan_model(["SQLAgent"], ["MetadataLookup"])].model_json_schema())
    assert "$ref" not in schema
    assert "$defs" not in schema
    assert '"enum": ["SQLAgent", "MetadataLookup"]' in schema


async def test_planner_finds_its_agents_past_99999_objects(llm, monkeypatch):
    # param counts the objects a process makes, so a long-running server names agents e.g. ChatAgent100000.
    monkeypatch.setattr(param.parameterized, "object_count", 100_000)
    PlanModel = make_plan_model(["ChatAgent"], [])
    (StepModel,) = get_args(PlanModel.__annotations__['steps'])
    llm.set_responses([
        PlanModel(chain_of_thought="", title="Hello!", steps=[StepModel(actor="ChatAgent", instruction="Say Hello!")]),
        "Hello there!",
    ])
    planner = Planner(llm=llm, headless=True)

    plan = await planner.respond([{'role': 'user', 'content': 'Hello?'}], {})
    outputs, _ = await plan.execute()

    assert re.fullmatch(r"ChatAgent\d{6}", planner.agents[0].name)
    assert plan.status == "success"
    assert outputs[-1].object == "Hello there!"


async def test_planner_prompt_names_each_actor_as_a_plan_step_does(llm):
    plan_model = make_plan_model(["ChatAgent"], ["_add_one"])
    llm.set_responses([
        ThinkingYesNo(chain_of_thought="Simple greeting", yes=False),
        plan_model(chain_of_thought="", title="Hello!", steps=[]),
    ])
    with patch.object(llm, "invoke", wraps=llm.invoke) as invoke:
        await Planner(llm=llm, tools=[_add_one]).respond([{'role': 'user', 'content': 'Hello?'}], {})

    system = invoke.call_args.kwargs["system"]
    assert "### `_add_one`" in system and "### `ChatAgent`" in system
    assert "FunctionTool" not in system


async def test_planner_reasks_after_invalid_plan(llm):
    PlanModel = make_plan_model(["ChatAgent"], [])
    (StepModel,) = get_args(PlanModel.__annotations__['steps'])

    def invalid_plan():
        return PlanModel(chain_of_thought="", title="Hello!", steps=[{"instruction": "Say Hello!"}])

    llm.set_responses([
        ThinkingYesNo(chain_of_thought="Simple greeting", yes=False),
        invalid_plan,
        PlanModel(chain_of_thought="", title="Hello!", steps=[StepModel(actor="ChatAgent", instruction="Say Hello!")]),
    ])
    with patch.object(llm, "invoke", wraps=llm.invoke) as invoke:
        plan = await Planner(llm=llm).respond([{'role': 'user', 'content': 'Hello?'}], {})

    assert len(plan) == 1
    assert "Your previous plan was rejected" in invoke.call_args.kwargs["system"]


async def test_planner_retries_empty_completion(llm):
    PlanModel = make_plan_model(["ChatAgent"], [])
    (StepModel,) = get_args(PlanModel.__annotations__['steps'])

    def empty_completion():
        raise RuntimeError("No tool calls or function call found in response (mode: TOOLS)")

    llm.set_responses([
        ThinkingYesNo(chain_of_thought="Simple greeting", yes=False),
        empty_completion,
        PlanModel(chain_of_thought="", title="Hello!", steps=[StepModel(actor="ChatAgent", instruction="Say Hello!")]),
    ])
    plan = await Planner(llm=llm).respond([{'role': 'user', 'content': 'Hello?'}], {})

    assert len(plan) == 1


@pytest.fixture
async def sql_plan(llm, tiny_source):
    sql_agent = SQLAgent()
    chat_agent = ChatAgent()

    slug = f"{tiny_source.name}{SOURCE_TABLE_SEPARATOR}tiny"
    metaset = await get_metaset([tiny_source], [slug])
    context = {
        "source": tiny_source,
        "sources": [tiny_source],
        "metaset": metaset,
        "visible_slugs": [slug]
    }

    # Create the proper SQL model with tables field for single source
    SQLQueryWithTables = make_sql_model([(tiny_source.name, "tiny")])
    llm.set_responses([
        SQLQueryWithTables(
            query="SELECT SUM(value) as value_sum FROM tiny",
            table_slug="tiny_agg",
            tables=["tiny"]
        ),
        lambda: f"Result: {plan[0].out_context['pipeline'].data.iloc[0, 0]}"
    ])

    plan = Plan(
        ActorTask(sql_agent, title="Aggregate"),
        ActorTask(chat_agent, title="Analyze"),
        context=context,
        history=[{"role": "user", "content": "Aggregate and Analyze"}],
        llm=llm
    )
    await plan.execute()
    return plan


async def test_plan_execute(sql_plan):
    assert sql_plan.status == "success"
    assert "sql" in sql_plan.out_context
    assert sql_plan.out_context["sql"] == (
        "SELECT\n"
        "  SUM(value) AS value_sum\n"
        "FROM tiny"
    )
    assert "pipeline" in sql_plan.out_context
    pd.testing.assert_frame_equal(
        sql_plan.out_context["pipeline"].data,
        pd.DataFrame([38.], columns=["value_sum"])
    )

    assert len(sql_plan.views) == 4
    v1, v2, v3, v4 = sql_plan.views
    assert isinstance(v1, Typography)
    assert v1.object == "### Aggregate"
    assert isinstance(v2, SQLEditor)
    assert v2.spec == (
        "SELECT\n"
        "  SUM(value) AS value_sum\n"
        "FROM tiny"
    )
    assert isinstance(v3, Typography)
    assert v3.object == "### Analyze"
    assert isinstance(v4, ChatMessage)
    assert v4.object == "Result: 38.0"


async def test_plan_edit(sql_plan):
    assert sql_plan.status == "success"
    sql_plan.llm.set_responses([
        lambda: f"Result: {sql_plan[0].out_context['pipeline'].data.iloc[0, 0]}"
    ])

    sql_plan.views[1].spec = "SELECT value as value_sum FROM tiny LIMIT 1"

    await async_wait_until(lambda: sql_plan.out_context["sql"] == "SELECT value as value_sum FROM tiny LIMIT 1")
    assert sql_plan.status == "success"
    assert "pipeline" in sql_plan.out_context
    pd.testing.assert_frame_equal(
        sql_plan.out_context["pipeline"].data,
        pd.DataFrame([10.5], columns=["value_sum"])
    )
    await async_wait_until(lambda: len(sql_plan.views) == 4)
    assert sql_plan.views[3].object == "Result: 10.5"


async def test_plan_revise(sql_plan):
    sql_plan.llm.set_responses([
        RetrySpec(chain_of_thought="Select first row", edits=[
            ReplaceLine(line_no=2, line="value AS value_sum"),
            ReplaceLine(line_no=3, line="FROM tiny LIMIT 1")
        ]),
        lambda: f"Result: {sql_plan[0].out_context['pipeline'].data.iloc[0, 0]}"
    ])

    sql_task = sql_plan[0]
    with sql_task.actor.param.update(llm=sql_plan.llm):
        sql_plan.views[1].spec = await sql_task.actor.revise(
            "Update to limit to 1 row", sql_task.history, sql_task.out_context, sql_plan.views[1]
        )

    await async_wait_until(lambda: sql_plan.out_context["sql"] == (
        "SELECT\n"
        "  value AS value_sum\n"
        "FROM tiny\n"
        "LIMIT 1"
    ))
    assert sql_plan.status == "success"
    assert "pipeline" in sql_plan.out_context
    pd.testing.assert_frame_equal(
        sql_plan.out_context["pipeline"].data,
        pd.DataFrame([10.5], columns=["value_sum"])
    )
    await async_wait_until(lambda: len(sql_plan.views) == 4)
    assert sql_plan.views[3].object == "Result: 10.5"


# -------------------------------------------------------------------
# Tests for chat file upload fix (reuse ephemeral source + MetadataLookup tracking)
# -------------------------------------------------------------------

async def test_reuse_ephemeral_source_across_uploads():
    """
    When an ephemeral DuckDBSource already exists in outputs,
    subsequent uploads should reuse it instead of creating a new one.
    """

    controls = BaseSourceControls()

    # Simulate first upload creating an ephemeral source
    source1 = DuckDBSource(uri=":memory:", ephemeral=True, name="UploadedSource000000", tables={})
    controls._register_source_output(source1)

    # Verify the lookup logic finds the existing ephemeral source
    existing_sources = controls.outputs.get("sources", [])
    found = None
    for existing in existing_sources:
        if isinstance(existing, DuckDBSource) and existing.ephemeral:
            found = existing
            break

    assert found is source1


async def test_metadata_lookup_skips_unchanged_source():
    """
    Calling _update_vector_store twice with the same source (unchanged tables)
    should skip re-processing on the second call — vector store entry count
    stays the same.
    """
    from lumen.ai.tools.metadata_lookup import MetadataLookup

    source = DuckDBSource(tables={
        'my_table': "SELECT 1 AS x",
    })

    lookup = MetadataLookup(include_metadata=False)
    context = {"sources": [source], "tables_metadata": {}}

    # First call — should process the source and upsert 1 entry
    await lookup._update_vector_store(context)
    entries_after_first = len(lookup.vector_store.texts)

    assert entries_after_first == 1
    assert lookup._ready is True

    # Second call with same source, same tables — should skip
    await lookup._update_vector_store(context)
    entries_after_second = len(lookup.vector_store.texts)

    assert entries_after_second == entries_after_first  # No new entries
    assert lookup._ready is True


# -------------------------------------------------------------------
# Integration test: _process_files() with real UploadedFileRow cards
# -------------------------------------------------------------------

async def test_process_files_reuses_ephemeral_source():
    """
    Calling _process_files() twice (simulating two separate chat uploads)
    should reuse the same DuckDBSource so all tables share one connection.
    """

    controls = FileSourceControls()

    # First upload: one CSV
    csv1 = io.BytesIO(b"name,salary\nAlice,100\nBob,200\n")
    card1 = UploadedFileRow(file_obj=csv1, filename="employees.csv")
    controls._file_cards = [card1]
    n_tables_1, _, _ = controls._process_files()
    assert n_tables_1 == 1

    sources_after_first = controls.outputs.get("sources", [])
    assert len(sources_after_first) == 1
    first_source = sources_after_first[0]
    assert isinstance(first_source, DuckDBSource)
    assert first_source.ephemeral is True
    assert "employees" in first_source.tables

    # Second upload: another CSV
    csv2 = io.BytesIO(b"product,revenue\nWidget,500\nGizmo,300\n")
    card2 = UploadedFileRow(file_obj=csv2, filename="sales.csv")
    controls._file_cards = [card2]
    n_tables_2, _, _ = controls._process_files()
    assert n_tables_2 == 1

    # Should reuse the same source, not create a new one
    sources_after_second = controls.outputs.get("sources", [])
    assert len(sources_after_second) == 1
    assert sources_after_second[0] is first_source

    # Both tables accessible from the same DuckDB connection
    assert "employees" in first_source.tables
    assert "sales" in first_source.tables

    df_employees = first_source.get("employees")
    assert len(df_employees) == 2
    assert list(df_employees.columns) == ["name", "salary"]

    df_sales = first_source.get("sales")
    assert len(df_sales) == 2
    assert list(df_sales.columns) == ["product", "revenue"]


async def test_process_files_creates_new_source_when_none_exists():
    """
    First call to _process_files() should create a new DuckDBSource
    and increment _count.
    """

    controls = FileSourceControls()
    assert controls._count == 0

    csv = io.BytesIO(b"x,y\n1,2\n3,4\n")
    card = UploadedFileRow(file_obj=csv, filename="data.csv")
    controls._file_cards = [card]
    controls._process_files()

    assert controls._count == 1
    sources = controls.outputs.get("sources", [])
    assert len(sources) == 1
    assert sources[0].name == f"{controls.source_name_prefix}000000"


# -------------------------------------------------------------------
# Readiness wait tests (pending task based)
# -------------------------------------------------------------------

async def test_metadata_lookup_respond_waits_for_pending_updates(monkeypatch):
    """
    respond() should wait for in-flight tracked update tasks
    before calling _gather_info.
    """
    import asyncio

    from lumen.ai.tools.metadata_lookup import MetadataLookup

    lookup = MetadataLookup()

    update_completed = asyncio.Event()
    gather_called_after_update = False

    async def _slow_update():
        await asyncio.sleep(0.2)
        update_completed.set()

    async def _mock_gather_info(messages, context):
        nonlocal gather_called_after_update
        gather_called_after_update = update_completed.is_set()
        return {"metaset": None}

    lookup._track_update_task(asyncio.create_task(_slow_update()))
    monkeypatch.setattr(lookup, "_gather_info", _mock_gather_info)

    await lookup.respond([{"role": "user", "content": "test"}], {})

    assert gather_called_after_update is True


async def test_metadata_lookup_pending_updates_timeout(monkeypatch):
    """
    If pending update tasks do not complete in time,
    _wait_for_pending_updates should timeout gracefully.
    """
    import asyncio

    from lumen.ai.tools.metadata_lookup import MetadataLookup

    lookup = MetadataLookup()
    long_running_task = asyncio.create_task(asyncio.sleep(0.2))
    lookup._track_update_task(long_running_task)

    async def _mock_wait_for(*args, **kwargs):
        raise TimeoutError

    monkeypatch.setattr("lumen.ai.tools.metadata_lookup.asyncio.wait_for", _mock_wait_for)

    # Verify timeout handling does not raise even when wait_for times out.
    await lookup._wait_for_pending_updates(timeout=0.05)
    await long_running_task


async def test_metadata_lookup_no_pending_updates_initially():
    """
    A freshly created MetadataLookup should have no pending update tasks.
    """
    from lumen.ai.tools.metadata_lookup import MetadataLookup

    lookup = MetadataLookup()
    assert lookup._pending_update_tasks == set()


# -------------------------------------------------------------------
# Edge case tests
# -------------------------------------------------------------------

async def test_process_files_partial_failure():
    """
    If one file fails during _process_files() (unsupported format),
    other valid files should still be processed successfully.
    """

    controls = FileSourceControls()

    good_csv = io.BytesIO(b"a,b\n1,2\n")
    bad_file = io.BytesIO(b"not a valid file")

    card_good = UploadedFileRow(file_obj=good_csv, filename="valid.csv")
    card_bad = UploadedFileRow(file_obj=bad_file, filename="broken.xyz")

    controls._file_cards = [card_good, card_bad]
    n_tables, _, _ = controls._process_files()

    # Good file processed, bad file skipped
    assert n_tables == 1
    sources = controls.outputs.get("sources", [])
    assert len(sources) == 1
    assert "valid" in sources[0].tables


async def test_process_files_concurrent_uploads_same_source():
    """
    Multiple sequential _process_files() calls should all write to
    the same DuckDBSource without conflicts.
    """

    controls = FileSourceControls()

    for i in range(3):
        csv = io.BytesIO(f"col_{i}\n{i}\n".encode())
        card = UploadedFileRow(file_obj=csv, filename=f"file_{i}.csv")
        controls._file_cards = [card]
        controls._process_files()

    # All 3 tables in one source
    sources = controls.outputs.get("sources", [])
    assert len(sources) == 1
    source = sources[0]
    assert isinstance(source, DuckDBSource)
    assert len(source.tables) == 3
    for i in range(3):
        assert f"file_{i}" in source.tables
        df = source.get(f"file_{i}")
        assert len(df) == 1


async def test_process_files_duplicate_table_name():
    """
    Uploading a file with the same table name twice should overwrite
    the table data, not error out.
    """

    controls = FileSourceControls()

    # First upload
    csv1 = io.BytesIO(b"val\n10\n")
    card1 = UploadedFileRow(file_obj=csv1, filename="data.csv")
    controls._file_cards = [card1]
    controls._process_files()

    # Second upload with same name but different data
    csv2 = io.BytesIO(b"val\n99\n")
    card2 = UploadedFileRow(file_obj=csv2, filename="data.csv")
    controls._file_cards = [card2]
    controls._process_files()

    sources = controls.outputs.get("sources", [])
    assert len(sources) == 1
    df = sources[0].get("data")
    # Should have the latest data
    assert df.iloc[0, 0] == 99


# -------------------------------------------------------------------
# _serialize — image propagation
# -------------------------------------------------------------------

class TestSerializeImagePropagation:

    def _make_coordinator(self, llm):
        return Coordinator(llm=llm)

    def test_serialize_string_passthrough(self, llm):
        coord = self._make_coordinator(llm)
        assert coord._serialize("hello") == "hello"

    def test_serialize_image_preserved_in_list(self, llm):
        coord = self._make_coordinator(llm)
        img = Image("https://example.com/img.png")
        result = coord._serialize([img])
        assert isinstance(result, list)
        assert img in result

    def test_serialize_mixed_list_text_and_image(self, llm):
        from panel.pane import Markdown
        coord = self._make_coordinator(llm)
        img = Image("https://example.com/img.png")
        md = Markdown("hello world")
        result = coord._serialize([md, img])
        assert isinstance(result, list)
        assert img in result
        assert any(isinstance(item, str) and "hello" in item for item in result)

    def test_serialize_chat_step_dropped(self, llm):
        coord = self._make_coordinator(llm)
        step = ChatStep()
        img = Image("https://example.com/img.png")
        result = coord._serialize([step, img, "text"])
        assert isinstance(result, list)
        assert img in result
        assert "text" in result
        assert step not in result

    def test_serialize_password_stripped_from_pane(self, llm):
        from panel.pane import HTML as HTMLPane
        coord = self._make_coordinator(llm)
        pane = HTMLPane("password: secret123\nvisible text")
        result = coord._serialize(pane)
        assert "secret" not in str(result)
        assert "visible text" in str(result)

    def test_serialize_password_stripped_from_list(self, llm):
        coord = self._make_coordinator(llm)
        from panel.pane import HTML as HTMLPane
        img = Image("https://example.com/img.png")
        pane = HTMLPane("password: secret\nmore text")
        result = coord._serialize([pane, img])
        assert isinstance(result, list)
        assert img in result
        text_parts = [item for item in result if isinstance(item, str)]
        for part in text_parts:
            assert "secret" not in part

    def test_serialize_nested_column(self, llm):
        from panel.layout import Column
        coord = self._make_coordinator(llm)
        img = Image("https://example.com/img.png")
        col = Column("some text", img)
        result = coord._serialize(col)
        assert isinstance(result, list)
        assert img in result


# -------------------------------------------------------------------
# Plan.render_task_history — multimodal content
# -------------------------------------------------------------------

class TestRenderTaskHistoryMultimodal:

    def test_plain_string_content(self, llm):
        task = ActorTask(ChatAgent(), instruction="say hi", title="Greet")
        plan = Plan(
            task,
            history=[{"role": "user", "content": "Hello"}],
            llm=llm,
        )
        rendered, todos = plan.render_task_history(0)
        user_msg = next(m for m in rendered if m["role"] == "user")
        assert isinstance(user_msg["content"], str)
        assert "Hello" in user_msg["content"]
        assert "🟡 say hi" in todos

    def test_multimodal_content_preserves_image(self, llm):
        img = object()
        task = ActorTask(ChatAgent(), instruction="describe", title="Describe")
        plan = Plan(
            task,
            history=[{"role": "user", "content": ["What is this?", img]}],
            llm=llm,
        )
        rendered, todos = plan.render_task_history(0)
        user_msg = next(m for m in rendered if m["role"] == "user")
        # Should be a list with formatted text + original image
        assert isinstance(user_msg["content"], list)
        assert img in user_msg["content"]
        text = content_to_text(user_msg["content"])
        assert "What is this?" in text
        assert "🟡 describe" in todos

    def test_multimodal_multiple_tasks(self, llm):
        img = object()
        tasks = [
            ActorTask(ChatAgent(), instruction="step 1", title="First"),
            ActorTask(ChatAgent(), instruction="step 2", title="Second"),
        ]
        plan = Plan(
            *tasks,
            history=[{"role": "user", "content": ["do both", img]}],
            llm=llm,
        )
        rendered, todos = plan.render_task_history(0)
        user_msg = next(m for m in rendered if m["role"] == "user")
        assert isinstance(user_msg["content"], list)
        assert img in user_msg["content"]
        text = content_to_text(user_msg["content"])
        assert "🟡 step 1" in todos
        assert "⚪ step 2" in todos

    def test_assistant_messages_unchanged(self, llm):
        task = ActorTask(ChatAgent(), instruction="reply", title="Reply")
        assistant_msg = {"role": "assistant", "content": "I helped"}
        plan = Plan(
            task,
            history=[
                {"role": "user", "content": "help"},
                assistant_msg,
            ],
            llm=llm,
        )
        rendered, _ = plan.render_task_history(0)
        assert assistant_msg in rendered


# -------------------------------------------------------------------
# Planner with multimodal user messages
# -------------------------------------------------------------------

async def test_planner_multimodal_user_message(llm):
    """Planner should handle multimodal (text + image) user messages."""
    PlanModel = make_plan_model(["ChatAgent"], [])
    (StepModel,) = get_args(PlanModel.__annotations__['steps'])

    llm.set_responses([
        ThinkingYesNo(chain_of_thought="Multimodal query", yes=False),
        PlanModel(
            chain_of_thought="Describe the Image",
            title="Image Q&A",
            steps=[
            StepModel(
                actor="ChatAgent",
                instruction="Describe the uploaded image",
                title="Describe Image"
            )
        ])
    ])

    planner = Planner(llm=llm)
    img = object()
    plan = await planner.respond(
        [{'role': 'user', 'content': ['What is in this image?', img]}], {}
    )

    assert isinstance(plan, Plan)
    assert plan.title == "Image Q&A"
    assert len(plan) == 1


def test_checklist_renders_status_indicators():
    todos = "- 🟢 Done\n- 🟡 Current\n- ⚪ Pending\n- 🔴 Failed"
    checklist = Checklist(todos)
    html = checklist._transform_object(todos)["object"]
    assert checklist.object == todos
    for status in ("done", "current", "pending", "failed"):
        assert f"todo-status todo-{status}" in html
    assert not any(emoji in html for emoji in "🟢🟡⚪🔴")


def test_checklist_status_is_centered_on_first_line_of_label():
    sx = Checklist().sx
    status = sx["& .todo-status"]
    # Half of the free space in the first line box, so it holds at any font size.
    assert status["mt"] == f"calc((1lh - {status['height']}) / 2)"


def test_checklist_ignores_status_markers_inside_instruction(llm):
    task = ActorTask(ChatAgent(), instruction="step one\n- 🟢 this is literal text", title="First")
    plan = Plan(task, history=[{"role": "user", "content": "go"}], llm=llm)
    _, todos = plan.render_task_history(0)
    assert todos == "- 🟡 step one\n  - 🟢 this is literal text"
    html = Checklist(todos)._transform_object(todos)["object"]
    assert html.count("todo-status") == 1
    assert "todo-current" in html
    assert "🟢 this is literal text" in html


async def test_retry_from_provider_renders_checklist(llm):
    tasks = [
        ActorTask(ChatAgent(), instruction=f"step {i}", title=f"Step {i}")
        for i in range(3)
    ]
    plan = Plan(*tasks, history=[{"role": "user", "content": "go"}], llm=llm)
    plan.steps_layout = Card(header=Column(Typography(), Checklist()))
    shown = []

    async def run_task(i, task, context, **kwargs):
        return [], {}

    async def execute(context, **kwargs):
        shown.append(plan.steps_layout.header[1].object)
        return [], {}

    with patch.object(plan, "_run_task", run_task), patch.object(tasks[1], "execute", execute):
        await plan._retry_from_provider(0, 1, "missing pipeline", {})

    assert shown == ["- 🟢 step 0\n- 🟡 step 1\n- ⚪ step 2"]
    html = Checklist(shown[0])._transform_object(shown[0])["object"]
    for status in ("done", "current", "pending"):
        assert f"todo-status todo-{status}" in html
@pytest.mark.parametrize("actions, query, excluded", [
    (None, "Show totals", False),
    ({}, "Show totals", True),
    ({"Fetch URL": {"parameters": {"url": {}}}}, "Show totals", True),
    ({"Fetch URL": {"parameters": {"url": {}}}}, "Load https://example.com/a.csv", False),
    ({"Weather": {"parameters": {"city": {}}}}, "Weather in Berlin", False),
])
def test_planner_excludes_inapplicable_actors(actions, query, excluded):
    context = {} if actions is None else {"source_actions": actions}
    result = Planner._excluded_actors([{"role": "user", "content": query}], context)
    assert "ValidationAgent" in result
    assert ("SourceAgent" in result) is excluded


def _render_planner(**overrides):
    context = dict(
        agents=[ChatAgent()], tools=[], llm_tools=[], memory={}, previous_plans=[],
        unmet_dependencies=set(), candidates=[], previous_actors=[], follow_up_type="new",
        current_datetime=dt.datetime(2026, 1, 1),
    )
    context.update(overrides)
    return render_template(PROMPTS_DIR / "Planner" / "main.jinja2", **context)


def test_planner_prompt_omits_inapplicable_sections():
    prompt = _render_planner(memory={"source_actions": {"Fetch URL": {"description": "Fetch.\n\nMore"}}})
    assert "## Tool Usage" not in prompt
    assert "## Available documents" not in prompt
    # Without SourceAgent there is nobody to run the configured actions.
    assert "Configured external data sources" not in prompt


def test_planner_prompt_lists_full_action_summary():
    description = "Download data from a URL and load it into the database.\nSupports CSV and Parquet files.\n\nParameters\n----------"
    prompt = _render_planner(
        agents=[ChatAgent(), SourceAgent()],
        memory={"source_actions": {"Fetch URL": {"description": description}}},
    )
    assert "- Fetch URL: Download data from a URL and load it into the database. Supports CSV and Parquet files.\n" in prompt


def test_follow_up_prompt_lists_derived_and_external_tables():
    source = DuckDBSource(uri=":memory:", metadata={
        "weather": {"source_action": "Forecast"},
        "by_day": {"derived_from": [f"src{SOURCE_TABLE_SEPARATOR}weather"], "created_order": 1},
        "top_day": {"derived_from": [f"src{SOURCE_TABLE_SEPARATOR}by_day"], "created_order": 2},
    })
    prompt = render_template(
        PROMPTS_DIR / "Planner" / "follow_up.jinja2",
        memory={"source": source, "data": "x"}, current_datetime=dt.datetime(2026, 1, 1),
    )
    assert "Note: `weather` loaded from an external API" in prompt
    assert "Derived tables:\n- top_day (from by_day) ★\n- by_day (from weather)\n" in prompt


async def test_follow_up_prompt_shows_table_stats():
    source = DuckDBSource(uri=":memory:")
    source._connection.execute("CREATE TABLE top_result AS SELECT 'Ada' AS name, 42 AS total")
    source.tables = ["top_result"]
    metaset = await get_metaset([source], ["top_result"])
    prompt = render_template(
        PROMPTS_DIR / "Planner" / "follow_up.jinja2",
        memory={"metaset": metaset}, current_datetime=dt.datetime(2026, 1, 1),
    )
    # The row count is what marks a one-row derived table as a dead end.
    assert "top_result (1 rows)" in prompt
    assert "total INTEGER 42" in prompt


async def test_planner_history_excludes_validation_messages(llm, monkeypatch):
    planner = Planner(llm=llm, agents=[ChatAgent(), ValidationAgent()])
    planner.interface.send("Show totals", user="User", respond=False)
    planner.interface.stream("**Query Validation: ✗ Incomplete** - missing column", user="Validation")
    planner.interface.send("Now plot them", user="User", respond=False)
    captured = {}

    async def pre_plan(messages, context, agents, tools):
        captured["messages"] = messages
        raise RuntimeError("stop")

    monkeypatch.setattr(planner, "_pre_plan", pre_plan)
    with pytest.raises(RuntimeError, match="stop"):
        await planner.respond([{"role": "user", "content": "Now plot them"}], {})
    assert "Query Validation" not in str(captured["messages"])
    assert "Show totals" in str(captured["messages"])


def test_chat_steps_shrink_with_a_narrow_chat_column():
    """Steps line up by filling the chat column, so they shrink with it rather than overflow."""
    with ChatFeed().add_step(title="Plan") as step:
        pass

    assert step.min_width is None
    assert step.sizing_mode == "stretch_width"


async def test_planner_keeps_its_reasoning_on_the_plan(llm):
    plan_model = make_plan_model(["ChatAgent"], [])
    llm.set_responses([
        ThinkingYesNo(chain_of_thought="Clear", yes=False),
        plan_model(chain_of_thought="A greeting, so chat back.", title="Hello", steps=[
            {"actor": "ChatAgent", "instruction": "Say hello", "title": "Hello"},
        ]),
    ])
    plan = await Planner(llm=llm).respond([{'role': 'user', 'content': 'Hello?'}], {})
    assert plan.reasoning == "A greeting, so chat back."


def test_plan_unwraps_wrapped_field_values():
    plan_model = make_plan_model(["SQLAgent", "hvPlotAgent"], [])
    plan = plan_model.model_validate({
        "chain_of_thought": ["Query then plot."],
        "title": {"type": "text", "text": "Air Temp"},
        "steps": [{
            "actor": [{"type": "text", "text": "SQLAgent"}],
            "instruction": ["Aggregate daily mean temperature."],
            "title": {"Query": "Query"},
        }],
    })
    assert plan.chain_of_thought == "Query then plot."
    assert plan.title == "Air Temp"
    assert plan.steps[0].actor == "SQLAgent"
    assert plan.steps[0].instruction == "Aggregate daily mean temperature."
    assert plan.steps[0].title == "Query"


def test_plan_validate_rejects_plan_ending_with_tool():
    from lumen.ai.context import ContextError
    from lumen.ai.tools import FunctionTool

    tool = FunctionTool(_add_one)
    plan_ending_with_tool = Plan(ActorTask(tool, instruction="Add one", title="Add"))
    with pytest.raises(ContextError, match="Plan cannot end with tool '_add_one'"):
        plan_ending_with_tool.validate()

    plan_with_validation_only = Plan(
        ActorTask(tool, instruction="Add one", title="Add"),
        ActorTask(ValidationAgent(), instruction="Validate", title="Validate"),
    )
    with pytest.raises(ContextError, match="Plan cannot end with tool '_add_one'"):
        plan_with_validation_only.validate()

    valid_plan = Plan(
        ActorTask(tool, instruction="Add one", title="Add"),
        ActorTask(ChatAgent(), instruction="Summarize", title="Summarize"),
    )
    issues, _ = valid_plan.validate()
    assert issues == []


async def test_planner_appends_chat_agent_when_plan_ends_with_tool(llm):
    from lumen.ai.tools import Tool

    PlanModel = make_plan_model(["ChatAgent"], ["_add_one"])
    (StepModel,) = get_args(PlanModel.__annotations__["steps"])

    llm.set_responses([
        PlanModel(
            chain_of_thought="Run _add_one",
            title="Add One",
            steps=[StepModel(actor="_add_one", instruction="Add one to 2", title="Add")],
        ),
    ])
    planner = Planner(llm=llm, tools=[_add_one], headless=True)
    plan = await planner.respond([{"role": "user", "content": "Add 1 to 2"}], {})

    assert len(plan) == 2
    assert isinstance(plan[0].actor, Tool)
    assert isinstance(plan[1].actor, ChatAgent)


async def test_planner_uses_fallback_agent_when_chat_agent_absent(llm):
    from lumen.ai.agents import Agent
    from lumen.ai.tools import Tool

    class SummaryAgent(Agent):
        async def respond(self, messages, context, **kwargs):
            return ["Done"], {}

    PlanModel = make_plan_model(["SummaryAgent"], ["_add_one"])
    (StepModel,) = get_args(PlanModel.__annotations__["steps"])

    llm.set_responses([
        PlanModel(
            chain_of_thought="Run _add_one",
            title="Add One",
            steps=[StepModel(actor="_add_one", instruction="Add one to 2", title="Add")],
        ),
    ])
    planner = Planner(llm=llm, agents=[SummaryAgent()], tools=[_add_one], headless=True)
    plan = await planner.respond([{"role": "user", "content": "Add 1 to 2"}], {})

    assert len(plan) == 2
    assert isinstance(plan[0].actor, Tool)
    assert isinstance(plan[1].actor, SummaryAgent)


async def test_planner_reasks_when_plan_ends_with_tool_without_supporting_agent(llm):
    PlanModel = make_plan_model(["SQLAgent"], ["_add_one"])
    (StepModel,) = get_args(PlanModel.__annotations__["steps"])

    bad_plan = PlanModel(
        chain_of_thought="Only run tool",
        title="Add One",
        steps=[StepModel(actor="_add_one", instruction="Add one to 2", title="Add")],
    )
    llm.set_responses([bad_plan] * 6)
    planner = Planner(llm=llm, agents=[SQLAgent()], tools=[_add_one], headless=True)
    with pytest.raises(RuntimeError, match="Planner failed to come up with viable plan"):
        await planner.respond([{"role": "user", "content": "Add 1 to 2"}], {})


async def test_dependency_resolver_primary_excludes_tools(llm):
    resolver = DependencyResolver(llm=llm, agents=[ChatAgent(), SQLAgent()], tools=[_add_one], headless=True)
    with patch.object(resolver, "_get_model", side_effect=RuntimeError("stop")) as get_model:
        with pytest.raises(RuntimeError, match="stop"):
            await resolver._choose_agent([{"role": "user", "content": "Hello?"}], {}, primary=True)

    names = get_model.call_args.kwargs["agent_names"]
    assert set(names) == {"ChatAgent", "SQLAgent"}
    assert "_add_one" not in names
