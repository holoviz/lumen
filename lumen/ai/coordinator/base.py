from __future__ import annotations

import asyncio
import math
import re
import time

from collections.abc import Callable
from contextlib import nullcontext
from functools import partial
from textwrap import dedent, indent
from types import FunctionType
from typing import (
    TYPE_CHECKING, Any, Self, get_type_hints,
)

import param

from panel.chat import ChatFeed
from panel.io.state import state
from panel.layout.base import ListLike, NamedListLike
from panel.pane import HTML, Image
from panel.viewable import Viewer
from panel.widgets import Tabulator
from panel_material_ui import (
    Card, ChatInterface, ChatStep, Column, Tabs, Typography,
)

from ..actor import Actor
from ..agents import (
    Agent, AnalysisAgent, ChatAgent, SourceAgent, ValidationAgent,
)
from ..config import PROMPTS_DIR, ROADMAP_TAG, MissingContextError
from ..context import TContext
from ..decision_gate import DecisionUser
from ..decisions import Noul
from ..llm import LlamaCpp, Llm, Message
from ..models import ThinkingYesNo
from ..report import ActorTask, Section, TaskGroup
from ..tools import (
    MetadataLookup, SourceLookup, Tool, VectorLookupToolUser,
)
from ..tools.document_llm_tools import make_document_vector_llm_tools
from ..tools.metaset_docs_llm_tools import make_load_metaset_relevant_docs_tool
from ..tools.monty import make_monty_llm_tool
from ..usage import capture_usage
from ..utils import (
    describe_data_sync, fuse_messages, get_root_exception, log_debug,
    mutate_user_message, normalized_name, print_task_exception,
    truncate_to_tokens, wrap_logfire,
)
from ..vector_store import NumpyVectorStore

if TYPE_CHECKING:
    from panel.chat.step import ChatStep

    from .vector_store import VectorStore


class Plan(Section):
    """
    A Plan is a Task that is a collection of other Tasks.
    """

    abort_on_error = param.Boolean(
        default=True,
        doc="""
        If True, the report will abort if an error occurs.""",
    )

    agents = param.List(item_type=Actor, default=[])

    coordinator = param.ClassSelector(class_=param.Parameterized)

    interface = param.ClassSelector(class_=ChatFeed)

    is_followup = param.Boolean(default=False)

    follow_up_type = param.Selector(default="new", objects=["new", "direct", "derived"])

    planner_actors = param.List(item_type=str, default=[])

    unanswerable = param.String(default=None, allow_None=True, doc="""
        Why the data cannot answer the question, when the planner found
        that it cannot; the plan then has no steps.""")

    reasoning = param.String(default="", doc="""
        The planner's account of the question, which led to these steps.""")

    _tasks = param.List(item_type=ActorTask)

    # For each step run: (seconds, LLM calls), by the step's index
    _runs = param.Dict(default={})

    def merge(self, other):
        super().merge(other)
        self.follow_up_type = other.follow_up_type
        self.planner_actors = list(other.planner_actors)
        return self

    def _edges(self) -> list[tuple[int, int, str]]:
        """graph's edges by step index, which stay apart when titles repeat."""
        edges = []
        tasks = list(self)
        for j, task in enumerate(tasks):
            for key in sorted(task.input_schema.__required_keys__ | task.input_schema.__optional_keys__):
                provider = next((
                    i for i in reversed(range(j))
                    if key in tasks[i].output_schema.__required_keys__ | tasks[i].output_schema.__optional_keys__
                ), None)
                if provider is not None:
                    edges.append((provider, j, key))
        return edges

    def graph(self) -> list[tuple[str, str, str]]:
        """
        How the steps feed each other, as (from step, to step, key) edges:
        a step that needs or can use a key gets it from the latest step
        before it that provides it.
        """
        tasks = list(self)
        return [(tasks[i].title, tasks[j].title, key) for i, j, key in self._edges()]

    def to_mermaid(self) -> str:
        """The steps and how they feed each other, as a Mermaid flowchart."""
        # Inside a quoted label only a quote or a line break ends it early
        labels = [" ".join(task.title.split()).replace('"', "#quot;") for task in self]
        lines = ["graph TD"] + [f'    s{i}["{label}"]' for i, label in enumerate(labels)]
        lines += [f"    s{i} -->|{key}| s{j}" for i, j, key in self._edges()]
        return "\n".join(lines)

    def render_task_history(self, i: int | None = None, failed: bool = False) -> tuple[list[Message], str]:
        i = self._current if i is None else i

        user_query = None
        for msg in reversed(self.history):
            if msg.get("role") == "user":
                user_query = msg
                break

        todos_list = []
        for idx, task in enumerate(self):
            instruction = task.instruction
            if failed and idx == i:
                status = "🔴"
            elif idx < i:
                status = "🟢"
            elif i == idx:
                status = "🟡"
            else:
                status = "⚪"
            todos_list.append(format_todo(status, instruction))
        todos = "\n".join(todos_list)

        roadmap_system = (
            f"{ROADMAP_TAG}\n{indent(todos, '  ')}\n</roadmap>\n"
            "Tasks marked 🟢 are completed, ⚪ are pending, 🟡 is current."
        )
        if user_query is None:
            rendered_history = list(self.history)
            rendered_history.append(
                {"role": "system", "content": roadmap_system}
            )
        else:
            rendered_history = []
            for msg in self.history:
                rendered_history.append(msg)
                if msg is user_query:
                    rendered_history.append(
                        {"role": "system", "content": roadmap_system}
                    )
        return rendered_history, todos

    async def _run_task(self, i: int, task: Self | Actor, context: TContext, **kwargs):
        if task.status == "success":
            # A rerun, e.g. from explore, skips the step, so its timing stands
            return await self._run_actor_task(i, task, context, **kwargs)
        start = time.monotonic()
        # The agent's own LLM is the one it calls, set by the coordinator
        llm = task.actor.llm or task.llm or self.llm
        with capture_usage(llm) if llm is not None else nullcontext() as usage:
            try:
                return await self._run_actor_task(i, task, context, **kwargs)
            finally:
                calls = None if usage is None else len(usage.records)
                self._runs = {**self._runs, i: (time.monotonic() - start, calls)}

    async def _run_actor_task(self, i: int, task: Self | Actor, context: TContext, **kwargs):
        if task.status == "success":
            return task.views, task.out_context

        outputs = []
        with self._add_step(title=f"{task.title}...", user="Runner", layout_params={"title": "🏗️ Running "}, steps_layout=self.steps_layout, context_exception="raise") as step:
            history, todos = self.render_task_history(i)
            subcontext = self._get_context(i, context, task)
            if self.steps_layout is not None:
                self.steps_layout.header[0].object = f"⚙️ Working on task {task.title!r}..."
                self.steps_layout.header[1].object = todos
            step.stream(task.instruction)
            try:
                kwargs = {"agents": self.agents} if "agents" in task.param else {}
                with task.param.update(
                    interface=self.interface, llm=task.llm or self.llm, steps_layout=self.steps_layout[-1] if self.steps_layout else None, history=history, **kwargs
                ):
                    outputs, task_context = await task.execute(subcontext, **kwargs)
            except Exception as e:
                outputs, task_context = await self._handle_task_execution_error(e, task, context, step, i)

            # Check if task errored before validating context to have richer error info
            if task.status == "error":
                # Get the error message from context if available
                error_msg = task_context.get("__error__", "unknown error")
                step.failed_title = f"{task.title} errored during execution."
                raise RuntimeError(error_msg)

            unprovided = [p for p in task.output_schema.__required_keys__ if p not in task_context]
            if unprovided:
                step.failed_title = f"{task.title!r} failed to provide declared context values {', '.join(unprovided)}. Aborting the plan."
                raise RuntimeError(f"{task.title!r} task failed to provide declared context.")

            context_keys = ", ".join(f"`{k}`" for k in task_context)
            step.stream(f"\n\nGenerated {len(outputs)} outputs and provided {context_keys}.")
            step.success_title = f"Task {task.title!r} successfully completed"
            log_debug(f"\033[96mCompleted: {task.title}\033[0m", show_length=False)
        return outputs, task_context

    async def _handle_task_execution_error(self, e: Exception, task: Self | Actor, context: TContext, step: ChatStep, i: int) -> tuple[list[Any], TContext]:
        """
        Handle exceptions that occur during task execution.
        Returns outputs if the error was handled successfully, None if the error should be re-raised.
        """
        # Check if this is a MissingContextError (possibly wrapped)
        root_exception = get_root_exception(e, exceptions=(MissingContextError,))

        if isinstance(root_exception, MissingContextError):
            # Handle missing context by finding and re-running the provider
            step.failed_title = f"{task.title} - Missing context, retrying..."
            log_debug(f"\033[93mMissing context detected: {root_exception!s}\033[0m")

            # Find which agent provided the pipeline or relevant context
            provider_index = self._find_context_provider(i, context)
            if provider_index is not None:
                # Re-run from the provider with the error as feedback
                outputs, out_context = await self._retry_from_provider(provider_index, i, str(root_exception), context)
                step.success_title = f"{task.title!r} task successfully completed after retry"
                return outputs, out_context  # Return after successful retry
            else:
                # If we can't find a provider, this error is unrecoverable
                # Show it clearly to the user instead of re-raising
                error_msg = str(root_exception)
                step.failed_title = f"{task.title!r} failed: {error_msg}"
                step.stream(f"\n\n❌ **{error_msg}**")
                task.status = "error"
                task.out_context["__error__"] = error_msg
                return [], {"__error__": error_msg}  # Return with error message in context
        elif isinstance(e, asyncio.CancelledError):
            print_task_exception(e)
            step.failed_title = f"{task.title!r} task was cancelled"
            raise e
        else:
            print_task_exception(e)
            step.failed_title = f"{task.title!r} task failed due to an internal error"
            raise e

    def _find_context_provider(self, failed_index: int, context: TContext) -> int | None:
        """
        Find the task that provided the pipeline or other relevant context.
        Search backwards from the failed task.
        """
        pipeline_exists = "pipeline" in context
        if not pipeline_exists:
            return

        for idx in reversed(range(failed_index)):
            task = self._tasks[idx]
            # Check if this task provides pipeline or other relevant context
            if isinstance(task, ActorTask):
                if "pipeline" in task.output_schema.__annotations__:
                    return idx
            elif isinstance(task, TaskGroup):
                for subtask in task:
                    if isinstance(subtask, ActorTask) and "pipeline" in subtask.output_schema.__annotations__:
                        return idx
        return

    async def _retry_from_provider(self, provider_index: int, failed_index: int, error_message: str, context: TContext) -> tuple[list[Any], TContext]:
        """
        Re-run the plan from the provider task with additional feedback about the error.
        """

        outputs = []
        # Create feedback suffix to add to user message
        feedback_suffix = f"Be mindful of: {self._tasks[failed_index].title!r}Previously, it was reported that: {error_message!r}. Try a different approach."
        # Re-run from the provider until the failed task
        for idx in range(provider_index, failed_index + 1):
            task = self[idx]
            task.reset()
            if idx < failed_index:
                out, out_context = await self._run_task(idx, task, context)
                outputs += out
                continue

            # For the provider task, mutate the user message to include feedback
            retry_history = mutate_user_message(feedback_suffix, self.history.copy())
            # Show retry in UI
            with self._add_step(title=f"🔄 Retrying {task.title} with feedback...", user="Runner", steps_layout=self.steps_layout) as retry_step:
                retry_step.stream(f"Retrying with feedback about: {error_message}")

                # Update todos to show retry
                if self.steps_layout is not None:
                    _, todos = self.render_task_history(idx)
                    self.steps_layout.header[1].object = todos

                # Run with mutated history
                kwargs = {"agents": self.agents} if "agents" in task.param else {}
                subcontext = self._get_context(idx, context, task)
                with task.param.update(interface=self.interface, steps_layout=self.steps_layout, history=retry_history, **kwargs):
                    out, out_context = await task.execute(subcontext, **kwargs)
                outputs += out
                retry_step.success_title = f"✅ {task.title} successfully completed on retry"
        return outputs, out_context

    async def execute(self, context: TContext = None, **kwargs) -> tuple[list[Any], TContext]:
        context = context or self.context
        if "__error__" in context:
            del context["__error__"]
        context.pop("__exception__", None)
        context["plan"] = self
        outputs, out_context = await super().execute(context, **kwargs)
        _, todos = self.render_task_history(failed=self.status == "error")
        if self.steps_layout is not None:
            steps_title, todo_list = self.steps_layout.header
            todo_list.object = todos
            if self.unanswerable:
                # \u2139 is the information emoji, escaped since it looks like an i
                steps_title.object = f"\u2139\ufe0f The data cannot answer {self.title!r}"
            elif self.status == "success":
                steps_title.object = f"✅ Successfully completed {self.title!r}"
            else:
                steps_title.object = f"❌ Failed to execute {self.title!r}"
            self.steps_layout.collapsed = True
        log_debug("\033[92mCompleted: Plan\033[0m", show_sep="below")
        return outputs, out_context


_TODO_STATUS = {"🟢": "done", "🟡": "current", "⚪": "pending", "🔴": "failed"}

# Anchored at column 0: format_todo indents continuation lines, so text inside
# an instruction can never be mistaken for a status line.
_TODO_PATTERN = re.compile(rf"^- ({'|'.join(_TODO_STATUS)}) ", re.MULTILINE)


def format_todo(status: str, instruction: str) -> str:
    """
    Formats a checklist line in the form `Checklist` parses.
    """
    first, *rest = instruction.split("\n")
    return "\n".join([f"- {status} {first}", *(f"  {line}" if line.strip() else line for line in rest)])


_TODO_SX = {
    "& ul": {"listStyle": "none", "pl": 0, "my": 0.5},
    "& li": {"display": "flex", "alignItems": "flex-start", "gap": "10px", "py": "2px"},
    "& li:has(> .todo-done)": {"color": "text.secondary"},
    "& .todo-status": {
        "flex": "0 0 auto", "position": "relative", "boxSizing": "border-box",
        "width": "14px", "height": "14px", "mt": "calc((1lh - 14px) / 2)", "borderRadius": "50%",
    },
    "& .todo-pending": {"border": "1.5px solid", "borderColor": "text.disabled"},
    "& .todo-current": {
        "border": "2px solid", "borderColor": "primary.main", "borderTopColor": "transparent",
        "animation": "lumen-todo-spin 0.9s linear infinite",
        "@media (prefers-reduced-motion: reduce)": {"animation": "none"},
    },
    "@keyframes lumen-todo-spin": {"to": {"transform": "rotate(360deg)"}},
    "& .todo-done": {"bgcolor": "success.main"},
    "& .todo-done::after": {
        "content": '""', "position": "absolute", "left": "5.5px", "top": "3.5px", "width": "3px", "height": "6px",
        "border": "solid white", "borderWidth": "0 1.5px 1.5px 0", "transform": "rotate(45deg)",
    },
    "& .todo-failed": {"bgcolor": "error.main"},
    "& .todo-failed::after": {
        "content": '"\\00d7"', "position": "absolute", "inset": 0, "display": "flex", "alignItems": "center",
        "justifyContent": "center", "color": "white", "fontSize": "12px", "lineHeight": 1,
    },
}


class Checklist(Typography):
    """
    Renders the status emoji of a checklist, as produced by
    `Plan.render_task_history`, as themed status indicators.

    The object stays the plain markdown checklist the LLM sees in its roadmap.
    """

    def __init__(self, object=None, **params):
        params.setdefault("sx", _TODO_SX)
        super().__init__(object, **params)

    def _transform_object(self, obj):
        if isinstance(obj, str):
            obj = _TODO_PATTERN.sub(
                lambda m: f'- <span class="todo-status todo-{_TODO_STATUS[m.group(1)]}"></span>', obj
            )
        return super()._transform_object(obj)


class Coordinator(Viewer, VectorLookupToolUser, DecisionUser):
    """
    A Coordinator is responsible for coordinating the actions
    of a number of agents towards the user defined query by
    computing an execution graph and then executing each
    step along the graph.
    """

    agents = param.List(
        default=[ChatAgent],
        doc="""
        List of agents to coordinate.""",
    )

    context = param.Dict(default={})

    history = param.Integer(
        default=3,
        doc="""
        Number of previous user-assistant interactions to include in the chat history.""",
    )

    llm_tools = param.List(
        default=[make_load_metaset_relevant_docs_tool, make_document_vector_llm_tools, make_monty_llm_tool],
        doc="""
        List of tools for the Planner to make available to the LLM. The tools are also
        made available to the agents.""",
    )

    prompts = param.Dict(
        default={
            # No template here: the base Coordinator never renders "main" — each
            # subclass supplies its own, and _lookup_prompt_key walks the MRO to
            # find it. The key exists so _process_prompts can attach tools to it.
            "main": {},
            "tool_relevance": {
                "template": PROMPTS_DIR / "Coordinator" / "tool_relevance.jinja2",
                "response_model": ThinkingYesNo,
            },
        },
    )

    verbose = param.Boolean(
        default=False,
        allow_refs=True,
        doc="""
        Whether to show verbose output.""",
    )

    headless = param.Boolean(
        default=False,
        constant=True,
        doc="""
        Whether to run without a ChatInterface, e.g. from a notebook or a
        script. Step titles are then logged to the ``lumen`` logger instead
        of being rendered: start and success at INFO, failure at WARNING.
        ``interface`` cannot be given at the same time.""",
    )

    within_ui = param.Boolean(
        default=False,
        constant=True,
        doc="""
        Whether this coordinator is being used within the UI.""",
    )

    validation_enabled = param.Boolean(
        default=False,
        allow_refs=True,
        doc="""
        Whether to enable the ValidationAgent in the planning process.""",
    )

    __abstract = True

    def __init__(
        self,
        llm: Llm | None = None,
        interface: ChatFeed | None = None,
        agents: list[Agent | type[Agent]] | None = None,
        tools: list[Tool | type[Tool]] | None = None,
        llm_tools: list[Tool | type[Tool] | Callable[[TContext], list[Tool]]] | None = None,
        context: TContext | None = None,
        vector_store: VectorStore | None = None,
        document_vector_store: VectorStore | None = None,
        **params,
    ):
        if context is None:
            context = {}
        if llm_tools is None:
            llm_tools = []

        thresholds = params.get("decision_thresholds") or {}
        for site, threshold in thresholds.items():
            if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
                raise ValueError(f"Decision threshold for {site!r} must be between 0 and 1.")

        headless = params.get("headless", self.param.headless.default)
        if headless and interface is not None:
            raise ValueError("A headless Coordinator takes no interface; pass one or the other.")
        if interface is None and not headless:
            interface = ChatInterface(
                callback=self._chat_invoke, callback_exception="raise", load_buffer=5, show_button_tooltips=True, show_button_name=False, sizing_mode="stretch_both"
            )

        # Create default vector stores if not provided
        if vector_store is None:
            vector_store = NumpyVectorStore()
        # Use the same vector_store for documents if not explicitly provided
        if document_vector_store is None:
            document_vector_store = vector_store

        # Expose vector stores on working memory so LLM tools (see document_llm_tools) can use them.
        context["vector_store"] = vector_store
        context["document_vector_store"] = document_vector_store

        llm = llm or self.llm
        instantiated = []
        self._analyses = []
        for agent in agents or self.agents:
            if not isinstance(agent, Agent):
                agent = agent()
            if isinstance(agent, AnalysisAgent):
                analyses = indent("\n".join(
                    f"- `{analysis.__name__}`:\n{indent(dedent(analysis.__doc__ or '').strip(), ' ' * 4)} (required cols: {', '.join(analysis.columns)})"
                    for analysis in agent.analyses if analysis._callable_by_llm
                ), " " * 4)
                agent.conditions.append(
                    f"The following analyses can be performed by AnalysisAgent:\n {analyses}\n"
                )
                self._analyses.extend(agent.analyses)
            # must use the same interface or else nothing shows
            if agent.llm is None:
                agent.llm = llm
            if agent.decision_model is None and params.get("decision_model") is not None:
                agent.param.update(
                    decision_model=params["decision_model"], decision_thresholds=thresholds,
                    **({"decision_timeout": params["decision_timeout"]} if "decision_timeout" in params else {}),
                )

            for tool in llm_tools:
                if tool not in agent.llm_tools:
                    agent.llm_tools.append(tool)

            instantiated.append(agent)

        params["tools"] = tools = self._process_tools(tools)
        params["prompts"] = self._process_prompts(params.get("prompts"), tools)

        super().__init__(
            llm=llm, agents=instantiated, interface=interface, vector_store=vector_store,
            document_vector_store=document_vector_store, context=context, llm_tools=llm_tools, **params
        )
        for tools in self._tools.values():
            for tool in tools:
                state.execute(partial(tool.prepare, context))

    @wrap_logfire(span_name="Chat Invoke")
    async def _chat_invoke(self, contents: list | str, user: str, instance: ChatInterface) -> Plan:
        log_debug(f"New Message: \033[91m{contents!r}\033[0m", show_sep="above")
        return await self.respond(contents, self.context)

    def _process_tools(self, tools: list[type[Tool] | Tool] | None) -> list[type[Tool] | Tool | FunctionType]:
        tools = list(tools) if tools else []

        def _schema_provides(tool, key: str) -> bool:
            """Check if a tool's output_schema provides a given key,
            using get_type_hints to handle inheritance correctly."""
            schema = getattr(tool, 'output_schema', None)
            if schema is None:
                return False
            try:
                return key in get_type_hints(schema)
            except Exception:
                return key in getattr(schema, '__annotations__', {})

        # If none of the tools provide metaset, add MetadataLookup
        provides_metaset = any(
            _schema_provides(tool, "metaset") for tool in tools
            if isinstance(tool, Tool) or (isinstance(tool, type) and issubclass(tool, Tool))
        )
        if not provides_metaset:
            # Add both tools - they will share the same vector store through VectorLookupToolUser
            # Both need to be added as classes, not instances, for proper initialization
            tools += [MetadataLookup]

        # If any agent is a SourceAgent and no tool provides source_actions, add SourceLookup
        has_source_agent = any(
            (isinstance(a, SourceAgent) if isinstance(a, Agent) else (isinstance(a, type) and issubclass(a, SourceAgent)))
            for a in self.agents
        )
        provides_source_actions = any(
            _schema_provides(tool, "source_actions") for tool in tools
            if isinstance(tool, Tool) or (isinstance(tool, type) and issubclass(tool, Tool))
        )
        if has_source_agent and not provides_source_actions:
            tools += [SourceLookup]
        return tools

    def _process_prompts(self, prompts: dict[str, dict[str, Any]], tools: list[type[Tool] | Tool]) -> dict[str, dict[str, Any]]:
        # Add user-provided tools to the list of tools of the coordinator
        if prompts is None:
            prompts = {}

        if "main" not in prompts:
            prompts["main"] = {}

        if "tools" not in prompts["main"]:
            prompts["main"]["tools"] = []
        prompts["main"]["tools"] += [tool for tool in tools]
        return prompts

    async def _fill_model(self, messages, system, agent_model):
        model_spec = self.prompts["main"].get("llm_spec", self.llm_spec_key)
        out = await self.llm.invoke(
            messages=messages,
            system=system,
            model_spec=model_spec,
            response_model=agent_model,
        )
        return out

    async def _pre_plan(
        self, messages: list[Message], context: TContext, agents: dict[str, Agent], tools: dict[str, Tool]
    ) -> tuple[dict[str, Agent], dict[str, Tool], dict[str, Any]]:
        """
        Pre-plan step to prepare the agents and tools for the execution graph.
        This is where we can modify the agents and tools based on the messages.
        """
        # Filter agents by exclusions and applies
        agents = {agent_name: agent for agent_name, agent in agents.items() if not any(excluded_key in context for excluded_key in agent.exclusions)}
        applies = await asyncio.gather(*[agent.applies(context) for agent in agents.values()])
        agents = {agent_name: agent for (agent_name, agent), aapply in zip(agents.items(), applies, strict=False) if aapply}

        # Filter tools by exclusions and applies
        tools = {tool_name: tool for tool_name, tool in tools.items() if not any(excluded_key in context for excluded_key in tool.exclusions)}
        applies = await asyncio.gather(*[tool.applies(context) for tool in tools.values()])
        tools = {tool_name: tool for (tool_name, tool), tapply in zip(tools.items(), applies, strict=False) if tapply}
        return agents, tools, {}

    async def _compute_plan(self, messages: list[Message], context: TContext, agents: dict[str, Agent], tools: dict[str, Tool], pre_plan_output: dict) -> Plan:
        """
        Compute the execution graph for the given messages and agents.
        The graph is a list of ExecutionNode objects that represent
        the actions to be taken by the agents.
        """

    def _serialize(self, obj: Any, exclude_passwords: bool = True) -> str | list:
        if isinstance(obj, str):
            return obj

        if isinstance(obj, Tabs):
            return "\n".join(
                f"## {name}\n{self._serialize(content, exclude_passwords=exclude_passwords)}"
                for name, content in zip(obj._names, obj, strict=False)
            )

        if isinstance(obj, (ListLike, NamedListLike)):
            return self._serialize(list(obj), exclude_passwords=exclude_passwords)

        if isinstance(obj, list):
            contents = []
            for o in obj:
                if isinstance(o, ChatStep):
                    # Drop context from steps; should be irrelevant now
                    continue
                if isinstance(o, Image):
                    contents.append(o)
                    continue
                result = self._serialize(o, exclude_passwords=exclude_passwords)
                if isinstance(result, list):
                    contents.extend(result)
                else:
                    contents.append(result)
            return contents

        if isinstance(obj, HTML) and "catalog" in obj.tags:
            return f"Summarized table listing: {obj.object[:30]}"

        # Handle Tabulator widgets - serialize using describe_data_sync for rich summary
        if isinstance(obj, Tabulator):
            df = obj.value
            if len(df.columns) == 1:
                # Do not waste tokens with a summary if just one column
                col_name = df.columns[0]
                return f"{col_name}(s): {truncate_to_tokens('`, `'.join(df[col_name].tolist()), max_tokens=1500)}"
            if df is not None and not df.empty:
                return describe_data_sync(df)
            return "[Empty table]"

        if hasattr(obj, "object"):
            obj = obj.object
        elif hasattr(obj, "value"):
            obj = obj.value

        if exclude_passwords:
            if isinstance(obj, str):
                obj = re.sub(r"password:.*\n", "", obj)
            elif isinstance(obj, list):
                obj = [re.sub(r"password:.*\n", "", item) if isinstance(item, str) else item for item in obj]
        return obj

    async def respond(self, messages: list[Message], context: TContext, **kwargs: dict[str, Any]) -> Plan | None:
        """
        Plan a response to the conversation.

        With an interface the history comes from it. Headless, the planner
        only sees ``messages``, so a follow-up needs the earlier turns in
        ``messages`` and the earlier plan as ``context["prev_plan"]``.
        """
        context = {"agent_tool_contexts": [], **context}
        headless = self.interface is None
        with nullcontext() if headless else self.interface.param.update(loading=True):
            if isinstance(self.llm, LlamaCpp):
                with self._add_step(success_title="Using the cached LlamaCpp model", title="Loading LlamaCpp model...", user="Lumen") as step:
                    default_kwargs = self.llm.model_kwargs["default"]
                    if "repo_id" in default_kwargs and "filename" in default_kwargs:
                        step.stream(f"Model: `{default_kwargs['repo_id']}/{default_kwargs['filename']}`")
                    elif "model_path" in default_kwargs:
                        step.stream(f"Model: `{default_kwargs['model_path']}`")
                    await self.llm.get_client("default")  # caches the model for future use
            # Validation verdicts are about a previous plan, not part of the
            # conversation, and read as instructions if left in the history.
            exclude_users = ["help"] + [a.user for a in self.agents if isinstance(a, ValidationAgent)]
            serialized = None if headless else self.interface.serialize(
                exclude_users=exclude_users, custom_serializer=self._serialize, limit=10
            )
            messages = fuse_messages(serialized or messages, max_user_messages=self.history)

            # the master dict of agents / tools to be used downstream
            # change this for filling models' literals
            agents = {normalized_name(agent): agent for agent in self.agents}
            tools = {normalized_name(tool): tool for tool in self._tools["main"]}

            # Planner reports planning failures on the title, headless or not
            self._todos_title = Typography("📋 Building checklist...", css_classes=["todos-title"], margin=0, styles={"font-weight": "normal", "font-size": "1.1em"})
            if not headless:
                todos = Checklist(css_classes=["todos"], margin=0, styles={"font-weight": "normal"})
                todos_layout = Column(self._todos_title, todos, stylesheets=[".markdown { padding-inline: unset; }"])
                self.steps_layout = Card(
                    header=todos_layout, collapsed=not self.verbose, variant="outlined",
                    sx={"bgcolor": "transparent"},
                )
                self.interface.stream(self.steps_layout, user="Planner")
            agents, tools, pre_plan_output = await self._pre_plan(messages, context, agents, tools)
            plan = await self._compute_plan(messages, context, agents, tools, pre_plan_output)
        if plan is not None and plan.unanswerable and not headless:
            self.interface.stream(plan.unanswerable, user="Planner")
        if plan is not None and self.steps_layout is not None:
            # \u2139 is the information emoji, escaped since it looks like an i
            self.steps_layout.header[0].object = (
                f"\u2139\ufe0f The data cannot answer {plan.title!r}" if plan.unanswerable else "🧾 Checklist ready..."
            )
            _, todos = plan.render_task_history(-1)
            self.steps_layout.header[1].object = todos
        return plan

    async def _check_tool_relevance(self, tool: Tool, tool_output: str, actor: Actor, actor_task: str, messages: list[Message], context: TContext) -> bool:
        async def fallback():
            result = await self._invoke_prompt(
                "tool_relevance",
                messages,
                context,
                tool_name=tool.name,
                tool_purpose=getattr(tool, "purpose", ""),
                tool_output=tool_output,
                actor_name=actor.name,
                actor_purpose=getattr(actor, "purpose", actor.__doc__),
                actor_task=actor_task,
            )
            return result.yes

        if self.decision_model is None:
            return await fallback()
        user_content = next((m.get("content") for m in reversed(messages) if m.get("role") == "user"), None)
        user_text = user_content if isinstance(user_content, str) else ""
        if not user_text:
            return await fallback()
        tool_purpose = getattr(tool, "purpose", "")
        actor_purpose = getattr(actor, "purpose", "")
        if not isinstance(tool_purpose, str) or not isinstance(actor_purpose, str) or not isinstance(tool_output, str) or not isinstance(actor_task, str):
            return await fallback()
        return await self._decide_or_fallback(
            "coordinator.tool_relevance",
            {"user_request": user_text, "task": actor_task, "actor": actor.name,
             "actor_purpose": actor_purpose, "tool": tool.name,
             "tool_purpose": tool_purpose, "tool_output": tool_output or ""},
            Noul(instructions="Will this tool help the actor complete its task? Consider its purpose, output, and user request."),
            fallback,
        )

    def __panel__(self):
        if self.interface is None:
            raise RuntimeError("A headless Coordinator has no interface to display.")
        return self.interface

    async def sync(self, context: TContext | None):
        context = context or self.context
        synced_tools = set()
        for tools in self._tools.values():
            for tool in tools:
                if id(tool) not in synced_tools:
                    await tool.sync(context)
                    synced_tools.add(id(tool))
