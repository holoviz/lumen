from __future__ import annotations

import asyncio

from typing import Any, Literal

import param

from pydantic import create_model
from pydantic.fields import FieldInfo

from ..agents import Agent
from ..config import PROMPTS_DIR
from ..context import TContext
from ..llm import Message
from ..report import ActorTask
from ..tools import Tool
from ..utils import log_debug, normalized_name
from .base import Coordinator, Plan


def make_agent_model(agent_names: list[str], primary: bool = False):
    if primary:
        description = "The agent that will provide the output the user requested, e.g. a plot or a table. This should be the FINAL step in your chain of thought."
    else:
        description = "The most relevant agent to use."
    return create_model(
        "Agent",
        chain_of_thought=(
            str,
            FieldInfo(
                description="Describe what this agent should do."
            ),
        ),
        agent_or_tool=(
            Literal[tuple(agent_names)],
            FieldInfo(default=..., description=description)
        ),
    )



def _required_keys(actor: Agent | Tool) -> set[str]:
    return set(getattr(actor.input_schema, "__required_keys__", ()))


def _provided_keys(actor: Agent | Tool) -> set[str]:
    return set(actor.output_schema.__annotations__)


class DependencyResolver(Coordinator):
    """
    DependencyResolver is a type of Coordinator that chooses the agent
    to answer the query and then recursively resolves all the
    information required for that agent until the answer is available.
    """

    prompts = param.Dict(
        default={
            "main": {
                "template": PROMPTS_DIR / "DependencyResolver" / "main.jinja2",
                "response_model": make_agent_model,
            },
        },
    )

    async def _choose_agent(
        self, messages: list[Message], context: TContext, agents: list[Agent] | None = None, primary: bool = False, unmet_dependencies: tuple[str, ...] | None = None
    ):
        if agents is None:
            agents = self.agents
        applies = await asyncio.gather(*[agent.applies(context) for agent in agents])
        agents = [agent for agent, aapply in zip(agents, applies, strict=False) if aapply]
        if primary:
            tools = []
        else:
            tools = self._tools["main"]
            if unmet_dependencies:
                tools = [tool for tool in tools if _provided_keys(tool) & set(unmet_dependencies)]
            applies = await asyncio.gather(*[tool.applies(context) for tool in tools])
            tools = [tool for tool, tapply in zip(tools, applies, strict=False) if tapply]

        agent_names = tuple(normalized_name(actor) for actor in [*agents, *tools])
        if len(agent_names) == 0:
            if unmet_dependencies:
                raise ValueError(f"No agent or tool can provide {', '.join(unmet_dependencies)}.")
            raise ValueError("No agents available to choose from.")
        agent_model = self._get_model("main", agent_names=agent_names, primary=primary)
        if len(agent_names) == 1:
            return agent_model(agent_or_tool=agent_names[0], chain_of_thought="")
        actors = [*agents, *tools]
        system = await self._render_prompt(
            "main", messages, context, agents=agents, tools=tools, primary=primary, unmet_dependencies=unmet_dependencies,
            provides={normalized_name(actor): sorted(_provided_keys(actor)) for actor in actors},
            requires={normalized_name(actor): sorted(_required_keys(actor)) for actor in actors},
        )
        return await self._fill_model(messages, system, agent_model)

    async def _compute_plan(
        self, messages: list[Message], context: TContext, agents: dict[str, Agent], tools: dict[str, Tool], pre_plan_output: dict[str, Any]
    ) -> Plan | None:
        if len(agents) == 1:
            agent = next(iter(agents.values()))
            cot = ""
        else:
            agent = None
            with self._add_step(title="Selecting primary agent...", user="Lumen") as step:
                try:
                    output = await self._choose_agent(messages, context, self.agents, primary=True)
                except Exception as e:
                    if self.interface is not None and self.interface.callback_exception not in ("raise", "verbose"):
                        step.failed_title = "Failed to select main agent..."
                        step.stream(str(e), replace=True)
                        return None
                    else:
                        raise e
                step.stream(output.chain_of_thought, replace=True)
                step.success_title = f"Selected {output.agent_or_tool}"
                if output.agent_or_tool in tools:
                    agent = tools[output.agent_or_tool]
                else:
                    agent = agents[output.agent_or_tool]
                cot = output.chain_of_thought

        if agent is None:
            return None

        provided = set(context)
        pending: list[Agent | Tool] = [agent]
        tasks = []
        while pending:
            actor = pending.pop()
            required = _required_keys(actor)
            unmet_dependencies = tuple(
                r for r in await actor.requirements(messages) if r in required and r not in provided
            )
            if not unmet_dependencies:
                continue
            with self._add_step(title="Resolving dependencies...", user="Lumen") as step:
                step.stream(f"Found {len(unmet_dependencies)} unmet dependencies: {', '.join(unmet_dependencies)}")
                log_debug(f"\033[91m### Unmet dependencies: {unmet_dependencies}\033[0m")
                candidates = [
                    candidate for candidate in agents.values()
                    if _provided_keys(candidate) & set(unmet_dependencies)
                ]
                output = await self._choose_agent(messages, context, candidates, unmet_dependencies=unmet_dependencies)
                if output.agent_or_tool in tools:
                    subagent = tools[output.agent_or_tool]
                else:
                    subagent = agents[output.agent_or_tool]
                tasks.append(ActorTask(subagent, instruction=output.chain_of_thought, title=output.agent_or_tool))
                provided |= _provided_keys(subagent)
                step.success_title = f"Solved a dependency with {output.agent_or_tool}"
            pending += [actor, subagent]
        tasks = tasks[::-1] + [ActorTask(agent, instruction=cot)]
        plan = Plan(*tasks, history=messages, context=context, coordinator=self)
        plan.validate()
        return plan
