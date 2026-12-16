from __future__ import annotations

import asyncio
import re
import traceback

from functools import partial
from typing import (
    TYPE_CHECKING, Any, ClassVar, Literal,
)

import param

from panel.io.state import state
from panel_material_ui import ChatStep
from pydantic import (
    BaseModel, Field, ValidationError, create_model, field_validator,
    model_validator,
)
from pydantic.fields import FieldInfo

from ..actor import _merge_prompt_tools
from ..agents import Agent, SourceAgent, SQLAgent
from ..config import PROMPTS_DIR
from ..context import (
    LWW, ContextError, TContext, merge_contexts,
)
from ..decisions import Choice, Noul
from ..llm import Message
from ..models import FollowUpClassification, ThinkingYesNo
from ..report import ActorTask
from ..sharing import shares_values
from ..tools import MetadataLookup, SourceLookup, Tool
from ..tools.clarification_llm_tool import make_clarification_llm_tool
from ..utils import (
    content_to_text, get_root_exception, inline_schema_defs, log_debug,
    mutate_user_message, print_task_exception, truncate_string, wrap_logfire,
)
from .base import Coordinator, Plan, format_todo

if TYPE_CHECKING:
    from panel.chat.step import ChatStep

_URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)

# Keeps the clarification decision state small; the table list is only there
# to show whether the data settles an ambiguity.
CLARIFICATION_TABLES_MAX_CHARS = 2000



def plan_retry_feedback(error: BaseException) -> str | None:
    """
    System prompt addition for retrying a failed plan generation, or None
    when the failure is not one a second attempt can fix.
    """
    root = get_root_exception(error)
    # instructor's ResponseParsingError for a completion without a tool call
    if "No tool calls or function call found" in str(root):
        return ""
    # instructor's retry exception carries the pydantic message, not the error
    if not isinstance(root, ValidationError) and "validation error for" not in str(root):
        return None
    return (
        f"\n\nYour previous plan was rejected:\n{str(root)[:2000]}\n"
        "Return every step as an object with `actor` and `instruction` fields."
    )


def _coerce_string_step(step: str, actors: tuple[str, ...]) -> dict[str, str] | str:
    """
    Turn a step written as a string, e.g. ``"SQLAgent: ..."`` or
    ``"`SQLAgent` to ..."``, into a step dict for the actor it names.
    Strings naming no actor or several are returned unchanged, so they
    fail validation and the retry explains the expected format.
    """
    named = [actor for actor in actors if re.search(rf"\b{re.escape(actor)}\b", step)]
    if len(named) != 1:
        return step
    actor = named[0]
    prefix = re.match(rf"^\s*`?{re.escape(actor)}`?\s*:\s*", step)
    instruction = (step[prefix.end():] if prefix else step).strip() or step.strip()
    log_debug(f"Coerced plan step string {step!r} to a {actor} step.")
    return {"actor": actor, "instruction": instruction}


class RawStep(BaseModel):
    actor: str
    instruction: str = Field(
        description="""
        Concise instruction capturing user intent at the right altitude.
        Reflect exactly what the user asked for, nothing more and nothing less,
        i.e. if details/numbers are provided by the user, include them;
        if not, do not randomly add arbitrary numbers or details.
        Do include any clarifications.

        - Too low (avoid): implementation details (SQL syntax, chart specs)
        - Too high (avoid): vague ("handle this", "process data")
        - Leaking (avoid): mentioning downstream purpose ("for plotting", "for the chart")
        - Just right: what THIS actor should do, nothing about why
        """,
        examples=[
            "Query top 5 countries by sales # only if user requested the top 5, otherwise just query all countries",
            "Get wind, temperature, dewpoint, and precipitation data for Seattle on Jan 1, 2020",
            "Plot a line chart of sales over time.",
        ],
    )
    title: str = Field(
        default="",
        description="Optional short label for this step; derived from the instruction if omitted.",
    )

    @model_validator(mode="after")
    def _default_title(self) -> RawStep:
        # The per-step title is display-only, and smaller models routinely omit
        # it — which used to fail plan validation and crash the planner over a
        # cosmetic field. Fall back to the instruction (trimmed to a reasonable
        # length) so an otherwise-valid plan is accepted with a readable label.
        if not self.title.strip():
            instruction = self.instruction.strip()
            self.title = (
                instruction if len(instruction) <= 60
                else instruction[:59].rstrip() + "…"
            )
        return self


class RawPlan(BaseModel):
    chain_of_thought: str = Field(description="Summarize the user's goal and categorize the question type in 1-2 sentences.")
    title: str = Field(description="A title that describes this plan, up to three words.")
    unanswerable: str | None = Field(default=None, description="""
        Only when the Current Data Context shows that no table has the
        columns, rows or period the question needs, the reason in one
        sentence, with no steps. Otherwise null.""")
    steps: list[RawStep] = Field(
        description="""
        The sequence of steps to resolve the user's query.
        Ensure no two consecutive steps use the same actor.

        Adhere to separation of concerns:
        - Each step's instruction should be limited to that actor's task.
        - Do not include downstream objectives in upstream instructions.
        """
    )

    # Actor names a step may use; make_plan_model fills these in.
    actors: ClassVar[tuple[str, ...]] = ()

    @field_validator("steps", mode="before")
    @classmethod
    def _coerce_string_steps(cls, steps: Any) -> Any:
        # Some models (e.g. Gemini) return steps as prose like
        # "Use SQLAgent to ..." instead of objects.
        if not isinstance(steps, list):
            return steps
        return [_coerce_string_step(step, cls.actors) if isinstance(step, str) else step for step in steps]

    @classmethod
    def model_json_schema(cls, *args, **kwargs) -> dict[str, Any]:
        # Weaker models follow a flat schema more reliably than $ref indirection.
        return inline_schema_defs(super().model_json_schema(*args, **kwargs))


def make_plan_model(agents: list[str], tools: list[str]) -> type[RawPlan]:
    step = create_model(
        "Step",
        __base__=RawStep,
        actor=(Literal[tuple(agents+tools)], FieldInfo(description="The name of the actor to assign a task to.")),
    )
    plan = create_model(
        "Plan",
        __base__=RawPlan,
        steps=(list[step], RawPlan.model_fields["steps"]),
    )
    plan.actors = tuple(agents + tools)
    return plan


class Planner(Coordinator):
    """
    The Planner develops a plan to solve the user query step-by-step
    and then executes it.
    """

    planner_tools = param.List(
        default=[MetadataLookup],
        doc="""
        List of tools to use to provide context for the planner prior
        to making a plan.""",
    )

    prompts = param.Dict(
        default={
            "main": {
                "template": PROMPTS_DIR / "Planner" / "main.jinja2",
                "response_model": make_plan_model,
            },
            "follow_up": {
                "template": PROMPTS_DIR / "Planner" / "follow_up.jinja2",
                "response_model": FollowUpClassification,
            },
            "clarification_check": {
                "template": PROMPTS_DIR / "Planner" / "clarification_check.jinja2",
                "response_model": ThinkingYesNo,
            },
        }
    )

    def __init__(self, **params):
        # Extract planner_tools before super().__init__ to prevent premature setting
        planner_tools_input = params.pop("planner_tools", self.param.planner_tools.default)

        # Initialize coordinator first so self.vector_store is available
        super().__init__(**params)

        # Auto-add SourceLookup to planner_tools if SourceAgent is present
        has_source_agent = any(
            isinstance(a, SourceAgent) for a in self.agents
        )
        planner_tool_types = {t if isinstance(t, type) else type(t) for t in planner_tools_input}
        if has_source_agent and SourceLookup not in planner_tool_types:
            planner_tools_input = list(planner_tools_input) + [SourceLookup]

        # Now initialize planner_tools, reusing instances from _tools["main"] where possible
        if planner_tools_input:
            self.planner_tools = self._initialize_planner_tools(planner_tools_input, **params)

            # Prepare planner_tools (only those not already in _tools["main"])
            main_tool_ids = {id(tool) for tool in self._tools.get("main", [])}
            for tool in self.planner_tools:
                if id(tool) not in main_tool_ids:
                    state.execute(partial(tool.prepare, self.context))

    def _initialize_planner_tools(self, planner_tools_input: list, **params) -> list:
        """
        Initialize planner tools, reusing instances from _tools["main"] where possible.
        """
        # Build a mapping of tool types to instances from _tools["main"]
        main_tools_by_type = {}
        for tool in self._tools.get("main", []):
            tool_type = type(tool)
            if tool_type not in main_tools_by_type:
                main_tools_by_type[tool_type] = tool

        instantiated_tools = []
        for tool in planner_tools_input:
            if isinstance(tool, Tool):
                # Already instantiated - use as is
                instantiated_tools.append(tool)
            elif isinstance(tool, type):
                # Check if we already have an instance of this type in _tools["main"]
                if tool in main_tools_by_type:
                    # Reuse the existing instance
                    instantiated_tools.append(main_tools_by_type[tool])
                else:
                    # Initialize a new instance
                    init_params = {**params, "vector_store": self.vector_store}
                    tool_kwargs = self._get_tool_kwargs(tool, instantiated_tools, **init_params)
                    instantiated_tools.append(tool(**tool_kwargs))
            else:
                # Handle other cases (e.g., functions)
                init_params = {**params, "vector_store": self.vector_store}
                new_tools = self._initialize_tools_for_prompt([tool], **init_params)
                instantiated_tools.extend(new_tools)

        return instantiated_tools

    async def sync(self, context: TContext | None):
        """Sync both main tools and planner tools."""
        context = context or self.context
        synced_tools = set()

        # Sync main tools
        for tools in self._tools.values():
            for tool in tools:
                if id(tool) not in synced_tools:
                    await tool.sync(context)
                    synced_tools.add(id(tool))

        # Sync planner tools (skipping already synced ones)
        for tool in self.planner_tools:
            if id(tool) not in synced_tools:
                await tool.sync(context)
                synced_tools.add(id(tool))

    @staticmethod
    def _excluded_actors(messages: list[Message], context: TContext) -> set[str]:
        """
        Actors to leave out of the planner prompt and the plan's actor enum.

        ValidationAgent is appended by the planner itself. SourceAgent is only
        offered when SourceLookup found an action for this query, and a
        URL-only action needs a URL in the query.
        """
        excluded = {"ValidationAgent"}
        actions = context.get("source_actions")
        if actions is not None:
            query = content_to_text(next(
                (m["content"] for m in reversed(messages) if m.get("role") == "user"), ""
            ))
            # An action taking nothing but a URL has nothing to fetch unless
            # the user supplied one.
            url_only = all(set(info.get("parameters") or {}) == {"url"} for info in actions.values())
            if not actions or (url_only and not _URL_RE.search(query)):
                excluded.add("SourceAgent")
        return excluded

    async def _check_follow_up_question(self, messages: list[Message], context: TContext) -> str:
        """
        Classify the user's query as a follow-up type.

        Returns
        -------
        str
            One of "direct", "derived", or "new".
        """
        # Only check if data is in memory
        if "data" not in context:
            return "new"

        async def fallback():
            result = await self._invoke_prompt("follow_up", messages, context)
            return result.follow_up_type

        if self.decision_model is None:
            follow_up_type = await fallback()
        else:
            user_content = next((m.get("content") for m in reversed(messages) if m.get("role") == "user"), None)
            user_text = user_content if isinstance(user_content, str) else ""
            if not user_text:
                follow_up_type = await fallback()
            else:
                metaset = context.get("metaset")
                if (not isinstance(context["data"], str) or not isinstance(context.get("sql") or "", str)
                    or (metaset is not None and not hasattr(metaset, "table_context"))):
                    follow_up_type = await fallback()
                else:
                    # The same provenance the follow_up prompt reads, so both routes see the same facts.
                    source = context.get("source")
                    source_meta = {
                        table: meta for table, meta in ((getattr(source, "metadata", None) or {}).items())
                        if isinstance(meta, dict)
                    }
                    decision_state = {
                        "user_request": user_text, "previous_sql": context.get("sql") or "",
                        "data_summary": context["data"],
                        "external_api_tables": sorted(t for t, m in source_meta.items() if m.get("source_action")),
                        "derived_tables": sorted(t for t, m in source_meta.items() if m.get("derived_from")),
                        "available_tables": metaset.table_context(include_metadata=False) if metaset else "",
                    }
                    question = Choice(
                        instructions="Does the request use data already in memory (direct), filter a previously derived table (derived), or require a fresh query/fetch (new)? A narrow API fetch cannot be expanded without a new fetch.",
                        criteria={
                            "direct": "Existing in-memory data answers without querying again.",
                            "derived": "Filter or subset an existing derived table; no recomputation from raw sources.",
                            "new": "Requires new computation, data beyond a narrow fetch, or a different topic.",
                        },
                    )
                    follow_up_type = await self._decide_or_fallback("planner.follow_up", decision_state, question, fallback)
        if follow_up_type == "new":
            context.pop("pipeline", None)

        return follow_up_type

    async def _check_clarification_needed(
        self, messages: list[Message], context: TContext, follow_up_type: str | None = None
    ) -> bool:
        """
        Lightweight pre-check: does the user's query need clarification?

        Returns True only if the query is genuinely ambiguous.
        """
        try:
            async def fallback():
                result = await self._invoke_prompt("clarification_check", messages, context)
                log_debug(
                    f"Clarification check: needs_clarification={result.yes} "
                    f"({result.chain_of_thought})",
                    prefix="[clarification]",
                )
                return result.yes

            # The decision only sees the latest message, so a follow-up such as
            # "now by month" needs the LLM, which reads the conversation.
            if self.decision_model is None or follow_up_type in ("direct", "derived"):
                return await fallback()
            user_content = next((m.get("content") for m in reversed(messages) if m.get("role") == "user"), None)
            user_text = user_content if isinstance(user_content, str) else ""
            if not user_text:
                return await fallback()
            decision_state = {"user_request": user_text}
            # Without the tables, Jev rates plain requests like "total amount by
            # category" as ambiguous (p ~0.6); with them it drops to ~0.15.
            if (metaset := context.get("metaset")) is not None and hasattr(metaset, "table_context"):
                decision_state["available_tables"] = truncate_string(
                    metaset.table_context(include_metadata=False), CLARIFICATION_TABLES_MAX_CHARS
                )
            return await self._decide_or_fallback(
                "planner.clarification", decision_state,
                Noul(
                    instructions="Must the assistant ask the user a clarifying question before it can act on this request?",
                    criteria={
                        "true": ("Several readings would lead to fundamentally different actions, none is the obvious "
                                 "default, and the available tables cannot settle it."),
                        "false": ("There is an obvious default reading, or the available tables settle what the user "
                                  "means. Most data requests are like this."),
                    },
                ), fallback,
            )
        except Exception:
            return False  # On failure, default to not clarifying

    async def _execute_planner_tools(self, messages: list[Message], context: TContext):
        """Execute planner tools to gather context before planning."""
        if not self.planner_tools:
            return

        # Extract user query text, handling multimodal content (list with images)
        user_content = next((msg["content"] for msg in reversed(messages) if msg.get("role") == "user"), "")
        user_query = content_to_text(user_content)

        with self._add_step(title="Gathering context for planning...", steps_layout=self.steps_layout) as step:
            # Collect all output contexts for proper merging
            collected_contexts = []

            for tool in self.planner_tools:
                if not await tool.applies(context):
                    continue

                if tool.always_use:
                    is_relevant = True
                else:
                    is_relevant = await self._check_tool_relevance(tool, "", self, f"Gather context for planning to answer {user_query}", messages, context)

                if not is_relevant:
                    continue

                tool_name = getattr(tool, "name", type(tool).__name__)
                step.stream(f"Using {tool_name} to gather planning context...")
                task = ActorTask(
                    tool,
                    interface=self.interface,
                    instruction=user_query,
                    title=f"Gathering context with {tool_name}",
                    steps_layout=self.steps_layout,
                )
                _outputs, out_context = await task.execute(context)
                if task.status == "error":
                    step.stream(f"\n\n✗ Failed to gather context from {tool_name}")
                    continue

                # Collect the output context
                collected_contexts.append(out_context)
                step.stream(f"\n\n✓ Collected {', '.join(f'`{k}`' for k in out_context)} from {tool_name}")

            # Merge all collected contexts using LWW (last-write-wins) strategy
            if collected_contexts:
                merged = merge_contexts(LWW, collected_contexts)
                context.update(merged)
                step.stream(f"\n\nMerged context keys: {', '.join(f'`{k}`' for k in merged)}")

    async def _pre_plan(
        self,
        messages: list[Message],
        context: TContext,
        agents: dict[str, Agent],
        tools: dict[str, Tool],
    ) -> tuple[dict[str, Agent], dict[str, Tool], dict[str, Any]]:
        follow_up_type = await self._check_follow_up_question(messages, context)
        # Clarifying needs someone to answer, so a headless planner skips the check
        self._clarification_enabled = (
            self.interface is not None
            and await self._check_clarification_needed(messages, context, follow_up_type)
        )
        await self._execute_planner_tools(messages, context)
        agents, tools, pre_plan_output = await super()._pre_plan(messages, context, agents, tools)
        pre_plan_output["follow_up_type"] = follow_up_type
        return agents, tools, pre_plan_output

    def _render_partial_todos(self, raw_plan: RawPlan | None) -> str:
        """Render partial todos from a streaming RawPlan."""
        if raw_plan is None or raw_plan.steps is None:
            return ""

        todos_list = []
        for step in raw_plan.steps:
            if isinstance(step, dict):
                instruction = step.get("instruction", "...")
            else:
                instruction = step.instruction or '...'
            if instruction:
                todos_list.append(format_todo("⚪", instruction))

        return "\n".join(todos_list)

    @wrap_logfire(span_name="Make Plan", extract_args=["messages", "previous_plans", "follow_up_type"])
    async def _make_plan(
        self,
        messages: list[Message],
        context: TContext,
        agents: dict[str, Agent],
        tools: dict[str, Tool],
        unmet_dependencies: set[str],
        previous_actors: list[str],
        previous_plans: list[str],
        plan_model: type[RawPlan],
        step: ChatStep,
        follow_up_type: str = "new",
    ) -> BaseModel:
        agents = list(agents.values())
        tools = list(tools.values())
        all_provides = set()
        for provider in agents + tools:
            all_provides |= set(provider.output_schema.__annotations__)
        all_provides |= set(context)

        # filter agents using applies
        agents = [agent for agent in agents if await agent.applies(context)]

        # ensure these candidates are satisfiable
        # e.g. DbtslAgent is unsatisfiable if DbtslLookup was used in planning
        # but did not provide dbtsl_metaset
        # also filter out agents where excluded keys exist in context
        excluded = self._excluded_actors(messages, context)
        agents = [
            agent for agent in agents
            if len(set(agent.input_schema.__required_keys__) - all_provides) == 0
            and type(agent).__name__ not in excluded
        ]
        tools = [tool for tool in tools if len(set(tool.input_schema.__required_keys__) - all_provides) == 0]
        llm_tools = list(_merge_prompt_tools(self.llm_tools, None, context) or [])
        if self._clarification_enabled:
            llm_tools.append(make_clarification_llm_tool(self.interface, context))

        # candidates = agents and tools that can provide
        # the unmet dependencies
        agent_candidates = [agent for agent in agents if not unmet_dependencies or set(agent.output_schema.__annotations__) & unmet_dependencies]
        tool_candidates = [tool for tool in tools if not unmet_dependencies or set(tool.output_schema.__annotations__) & unmet_dependencies]
        model_spec = self.prompts["main"].get("llm_spec", self.llm_spec_key)
        system = await self._render_prompt(
            "main",
            messages,
            context,
            model_spec=model_spec,
            response_model=plan_model,
            agents=agents,
            tools=tools,
            llm_tools=llm_tools,
            unmet_dependencies=unmet_dependencies,
            candidates=agent_candidates + tool_candidates,
            previous_actors=previous_actors,
            previous_plans=previous_plans,
            follow_up_type=follow_up_type,
            values_visible=shares_values(),
        )
        stream_plan = partial(
            self._stream_plan, messages, model_spec=model_spec, plan_model=plan_model, llm_tools=llm_tools, step=step
        )
        # Streamed structured output bypasses instructor's retries, so an empty
        # completion or an invalid plan gets one more attempt here.
        try:
            return await stream_plan(system)
        except Exception as e:
            if (feedback := plan_retry_feedback(e)) is None:
                raise
            log_debug(f"Retrying plan generation after: {e}")
        return await stream_plan(system + feedback)

    async def _stream_plan(
        self,
        messages: list[Message],
        system: str,
        *,
        model_spec: str,
        plan_model: type[RawPlan],
        llm_tools: list,
        step: ChatStep,
    ) -> RawPlan | None:
        """Stream a plan from the LLM, rendering the partial checklist as it arrives."""
        raw_plan = None
        try:
            async for raw_plan in self.llm.stream(
                messages=messages,
                system=system,
                model_spec=model_spec,
                response_model=plan_model,
                max_retries=3,
                tools=llm_tools,
            ):
                if raw_plan.chain_of_thought:
                    step.stream(raw_plan.chain_of_thought, replace=True)
                partial_todos = self._render_partial_todos(raw_plan)
                if partial_todos and self.steps_layout is not None:
                    self._todos_title.object = "📋 Building checklist..."
                    self.steps_layout.header[1].object = partial_todos
        except Exception:
            # A retry must not start from the rejected plan's checklist.
            if self.steps_layout is not None:
                self.steps_layout.header[1].object = None
            raise
        return raw_plan

    async def _resolve_plan(
        self,
        raw_plan: RawPlan,
        agents: dict[str, Agent],
        tools: dict[str, Tool],
        messages: list[Message],
        context: TContext,
        previous_actors: list[str],
        is_followup: bool = False
    ) -> tuple[Plan, list[str]]:
        table_provided = False
        tasks = []
        provided = set(context)
        unmet_dependencies = set()
        steps = []
        actors = []
        actors_in_graph = set()

        # Check for consecutive agents of the same type and merge them
        merged_steps = []
        i = 0
        while i < len(raw_plan.steps):
            current_step = raw_plan.steps[i]

            # Look ahead to see if there are consecutive steps with the same actor
            consecutive_steps = [current_step]
            j = i + 1
            while j < len(raw_plan.steps) and raw_plan.steps[j].actor == current_step.actor:
                consecutive_steps.append(raw_plan.steps[j])
                j += 1

            if len(consecutive_steps) > 1:
                # Join the consecutive steps into one
                combined_instruction = f"{current_step.instruction} Additionally: " + ". ".join(step.instruction for step in consecutive_steps[1:])
                combined_title = f"{current_step.title} (combined {len(consecutive_steps)} steps)"

                # Create a new step with combined instruction
                merged_step = type(current_step)(
                    actor=current_step.actor,
                    instruction=combined_instruction,
                    title=combined_title,
                )
                merged_steps.append(merged_step)
            else:
                merged_steps.append(current_step)

            i = j

        # Update the raw_plan with merged steps
        raw_plan.steps = merged_steps

        for step in raw_plan.steps:
            key = step.actor
            actors.append(key)
            if key in agents:
                subagent = agents[key]
            elif key in tools:
                subagent = tools[key]
            else:
                # Skip if the agent or tool doesn't exist
                log_debug(f"Warning: Agent or tool '{key}' not found in available agents/tools")
                continue

            requires = set(await subagent.requirements(messages))
            provided |= set(subagent.output_schema.__annotations__)
            unmet_dependencies = (unmet_dependencies | requires) - provided
            has_table_lookup = any(isinstance(task.actor, MetadataLookup) for task in tasks)
            if "table" in unmet_dependencies and not table_provided and "SQLAgent" in agents and has_table_lookup:
                provided |= set(agents["SQLAgent"].output_schema.__annotations__)
                sql_step = type(step)(
                    actor="SQLAgent",
                    instruction="Load the table",
                    title="Loading table",
                )
                tasks.append(ActorTask(agents["SQLAgent"], instruction=sql_step.instruction, title=sql_step.title))
                steps.append(sql_step)
                table_provided = True
                unmet_dependencies -= provided
                actors_in_graph.add("SQLAgent")
            tasks.append(ActorTask(subagent, instruction=step.instruction, title=step.title))
            steps.append(step)
            actors_in_graph.add(key)

        last_task = tasks[-1] if tasks else None
        not_with = getattr(agents["ChatAgent"], "not_with", [])
        conflicts = [actor for actor in actors_in_graph if actor in not_with]
        if last_task and isinstance(last_task.actor, (SourceAgent, SQLAgent, Tool)) and not conflicts:
            summarize_step = type(step)(
                actor="ChatAgent",
                instruction="Summarize the results.",
                title="Summarizing results",
            )
            steps.append(summarize_step)
            tasks.append(
                ActorTask(
                    agents["ChatAgent"],
                    instruction=summarize_step.instruction,
                    title=summarize_step.title,
                )
            )
            actors_in_graph.add("ChatAgent")

        # An empty plan has nothing to validate
        if (
            tasks and
            "ValidationAgent" in agents and
            self.validation_enabled and
            "ValidationAgent" not in actors_in_graph
        ):
            # Not validated: ValidationAgent is kept out of the actor enum so
            # the model cannot plan it, but the planner still appends it.
            validation_step = type(step).model_construct(
                actor="ValidationAgent",
                instruction="Validate whether the executed plan fully answered the user's original query.",
                title="Validating results",
            )
            steps.append(validation_step)
            tasks.append(
                ActorTask(
                    agents["ValidationAgent"],
                    instruction=validation_step.instruction,
                    title=validation_step.title
                )
            )
            actors_in_graph.add("ValidationAgent")

        raw_plan.steps = steps

        plan = Plan(
            *tasks,
            title=raw_plan.title,
            history=messages,
            context=context,
            coordinator=self,
            steps_layout=self.steps_layout,
            is_followup=is_followup,
            planner_actors=actors,
        )
        return plan, actors

    async def _compute_plan(
        self, messages: list[Message], context: TContext, agents: dict[str, Agent], tools: dict[str, Tool], pre_plan_output: dict[str, Any]
    ) -> Plan:
        tool_names = list(tools)
        excluded = self._excluded_actors(messages, context)
        agent_names = [name for name, agent in agents.items() if type(agent).__name__ not in excluded]
        plan_model = self._get_model("main", agents=agent_names, tools=tool_names)
        follow_up_type = pre_plan_output.get("follow_up_type", "new")
        is_followup = follow_up_type in ("direct", "derived")

        planned = False
        unmet_dependencies = set()
        previous_plans, previous_actors = [], []
        attempts = 0
        plan = None
        with self._add_step(title="Planning how to solve user query...", user="Planner", steps_layout=self.steps_layout) as istep:
            await asyncio.sleep(0.1)
            while not planned:
                if attempts > 0:
                    log_debug(f"\033[91m!! Attempt {attempts}\033[0m")
                plan = None
                try:
                    raw_plan = await self._make_plan(
                        messages,
                        context,
                        agents,
                        tools,
                        unmet_dependencies,
                        previous_actors,
                        previous_plans,
                        plan_model,
                        istep,
                        follow_up_type=follow_up_type,
                    )
                except asyncio.CancelledError as e:
                    self._todos_title.object = istep.failed_title = "Planning was cancelled, please try again."
                    traceback.print_exception(e)
                    raise e
                except Exception as e:
                    istep.failed_title = "Internal execution error during planning stage."
                    self._todos_title.object = "Planner could not settle on a plan of action to perform the requested query. Please restate your request."
                    print_task_exception(e)
                    raise
                if raw_plan.unanswerable and not raw_plan.steps:
                    # Nothing to resolve or validate: the answer is the reason
                    plan = Plan(
                        title=raw_plan.title, history=messages, context=context, coordinator=self,
                        steps_layout=self.steps_layout, unanswerable=raw_plan.unanswerable,
                    )
                    break
                # Inject clarifications into messages so downstream agents see the clarified intent
                clarifications = context.get("clarifications")
                if clarifications:
                    last_user = next((m for m in reversed(messages) if m.get("role") == "user"), None)
                    if last_user and "[For Clarity]" not in content_to_text(last_user.get("content", "")):
                        suffix = "\n" + "\n".join(
                            f"[For Clarity]: {c}" for c in clarifications
                        )
                        mutate_user_message(suffix, messages, wrap=False)
                plan, previous_actors = await self._resolve_plan(
                    raw_plan, agents, tools, messages, context, previous_actors, is_followup=is_followup
                )
                plan.follow_up_type = follow_up_type
                try:
                    plan.validate()
                except ContextError as e:
                    istep.stream(str(e), replace=True)
                    attempts += 1
                else:
                    planned = True
                if attempts > 5:
                    istep.failed_title = "Planning failed to come up with viable plan, please restate the problem and try again."
                    self._todos_title.object = "❌ Planning failed"
                    e = RuntimeError("Planner failed to come up with viable plan after 5 attempts.")
                    print_task_exception(e)
                    raise e

            # Store the todo message reference for later updates
            if plan.unanswerable:
                istep.success_title = "The data cannot answer this question"
            elif attempts > 0:
                istep.success_title = f"Plan with {len(raw_plan.steps)} steps created after {attempts + 1} attempts"
            else:
                istep.success_title = f"Plan with {len(raw_plan.steps)} steps created"
        if plan is not None:
            plan.reasoning = raw_plan.chain_of_thought
        return plan
