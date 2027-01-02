# Customize the assistant

<div class="lumen-meta" markdown>
<span class="lumen-chip">:material-account-outline: Developer</span>
<span class="lumen-chip">:material-file-code-outline: Python</span>
</div>

<p class="lead">Add domain instructions, choose which dashboard tools the assistant receives, customize the Explore agent or drive Lumen's agent headlessly from Python.</p>

!!! note "Before you start"
    Lumen 2.0 replaces the 1.x `lumen.ai` agents, coordinators and prompt templates with a single [pydantic-ai](https://ai.pydantic.dev) agent built by `lumen.agent.create_agent` and `lumen.agent.create_explore_agent`.

## Add domain instructions without a custom factory

For most projects, you do not need to replace Lumen's agent factory. Pass `agent_instructions` (and optionally `agent_toolsets`) directly to `build_routes`. FlowDash appends them to both the dashboard assistant and the Explore agent across every model in the picker:

```python
from lumen.flowdash.app import build_routes

routes = build_routes(
    ["data/flights", "data/weather.db"],
    project="flowdash.yaml",
    agent_model="openrouter:openai/gpt-6-luna",
    agent_instructions=(
        "Fiscal years run July 1 through June 30. "
        "Report delays in minutes and rates as percentages to one decimal place."
    ),
)
```

## Build a customized agent with `create_agent`

When you need to change `dashboard_tools`, `model_settings`, `shape_check`, `review` or pydantic-ai `capabilities`, call `lumen.agent.create_agent` directly:

```python
from lumen.agent import create_agent

agent = create_agent(
    "openrouter:openai/gpt-6-luna",
    instructions="Prefer the departures metric over raw SQL whenever it answers the question.",
    dashboard_tools="layout",
    shape_check=True,
    review=True,
)
```

Key options on `create_agent`:

- `instructions`: appended to Lumen's built-in SQL, chart design and node-authoring instructions. Pass `base_instructions=...` only if you want to replace Lumen's base prompt altogether.
- `dashboard_tools`: selects which FlowDash dashboard tools the agent gets alongside Lumen's data (`list_tables`, `describe_table`, `distinct_values`, `run_sql`) and authoring (`add_sql`, `add_metric`, `add_analysis`, `add_chart`, `add_table`, `add_map`, `add_text`, `update_chart`, and `add_grid` in an app with a gridded source such as NetCDF or Zarr read through `XArraySQLSource`) tools:
  - `"data"` (default): adds `set_config` and `remove_node`. Suited to headless Q&A sessions.
  - `"layout"`: adds FlowDash's layout tools (`place_tile`, `arrange_tiles`, `add_kpi`, `add_filter_control`, and so on). This is what `lumen serve` gives the dashboard drawer assistant.
  - A collection of tool names (for example `("set_config",)`): restricts FlowDash tools to that exact list.
  - `None`: offers every FlowDash dashboard tool plus FlowDash's full component catalog and instructions (`dashboard_instructions=True` by default).
- `tool_bundles`: the tools the agent offers on demand rather than in every request. By default maps (`add_map`, `add_row_map`), text (`add_text`), metrics (`add_metric`, `add_analysis`) and KPIs are listed by name, and the agent calls `load_tools` with a bundle's name before it uses one, which keeps every request smaller. Bundles cover Lumen's own tools: one naming a tool the agent doesn't have, such as a tool left out with `omit_tools` or one from `toolsets`, isn't deferred, and its other tools are offered in every request. Pass `{}` to offer every tool up front, for example to a model that handles a long tool list better than an extra call.
- `inline_tables`: puts the table listing in a question's first request when the project has a single source whose listing is small, so the agent does not need a `list_tables` call for it (on by default). Access rules apply to it as they do to `list_tables`.
- `model_settings`: overrides Lumen's per-provider defaults (`model_settings_for`, which keeps reasoning off or low and caps degenerate output at `MAX_TOKENS`, raising it automatically for models that always reason).
- `shape_check`: asks the agent once to verify that a newly placed SQL node's columns match the question (off by default).
- `review`: runs `TurnGuard` to check placed dashboard edits against every part of the user's request before returning the final answer (off by default).
- `instrument`: `False` by default so global `Agent.instrument_all()` does not accidentally trace schemas, SQL or sample rows. Pass `instrument=True` explicitly if you want OpenTelemetry spans.

## Customize the Explore agent and wire factories into `build_routes`

In the app, two agents run on different surfaces:

- The **dashboard assistant** (`agent_factory`) edits the open dashboard or report in place and defaults to `lumen.flowdash.app.lumen_agent` (`create_agent(..., dashboard_tools="layout")`).
- The **Explore agent** (`explore_agent_factory`) answers questions in Home and Chats without modifying the open dashboard and defaults to `lumen.flowdash.app.lumen_explore_agent` (`create_explore_agent`, which uses `EXPLORE_INSTRUCTIONS` and `dashboard_tools=("set_config",)`).

Pass custom factories to `build_routes` so every model a user picks from the model switcher gets your customization:

```python
from lumen.agent import create_agent, create_explore_agent
from lumen.flowdash.app import build_routes


def my_agent_factory(model, choice=None, **kwargs):
    return create_agent(
        model,
        dashboard_tools="layout",
        instructions="Always include a short data-quality caveat when NULLs exceed 5%.",
        **kwargs,
    )


def my_explore_factory(model, choice=None, *, documents=False, **kwargs):
    if documents:
        from lumen.agent.assistant import create_document_agent

        return create_document_agent(model)
    return create_explore_agent(
        model,
        instructions="Keep answers under three sentences unless asked for a breakdown.",
        **kwargs,
    )


routes = build_routes(
    ["data/flights", "data/weather.db"],
    project="flowdash.yaml",
    agent_model="openrouter:openai/gpt-6-luna",
    agent_factory=my_agent_factory,
    explore_agent_factory=my_explore_factory,
)
```

If you pass several `agent_model` entries, wrap your custom factories with `functools.partial(..., defer_model_check=True)` (as `build_routes` does for the default factories) so an unusable default model does not fail at session start.

## Run the agent headlessly in Python

To test custom instructions, metrics or analyses without launching a browser, run `lumen.agent.AgentSession` against any `Source` and pydantic-ai model (including `pydantic_ai.models.test.TestModel` or `FunctionModel` in tests):

```python
import asyncio

from contextlib import closing

import pandas as pd

from pydantic_ai.models.function import FunctionModel
from pydantic_ai.messages import ModelResponse, TextPart

from lumen.agent import AgentSession
from lumen.sources.base import InMemorySource


async def run():
    source = InMemorySource(tables={
        "sales": pd.DataFrame({"region": ["North", "South"], "revenue": [120, 95]}),
    })
    model = FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart("North leads with 120.")]))
    with closing(AgentSession(source, model, instructions="Answer in one sentence.")) as session:
        turn = await session.ask("Which region leads?")
        print(turn.output)


asyncio.run(run())
```

`AgentSession` also accepts `agent=`, `metrics=`, `analyses=`, `analysis_access=`, `trace="trace.jsonl"` and an `approve(tool_name, args)` callback for automated runs.

## See also

- [Give the assistant tools](tools.md) for MCP servers, `agent_toolsets` and approval rules.
- [Write an analysis](analyses.md) for adding deterministic Python analyses the assistant can invoke with `add_analysis`.

!!! flowdash "In FlowDash's docs"
    Model pickers, prompt sharing modes, spend limits and agent audit logs are covered in FlowDash's docs. See [Enable the AI Agent](https://panel-extensions.github.io/panel-flowdash/how-to/enable-the-agent/) and [The Agent and Its Limits](https://panel-extensions.github.io/panel-flowdash/concepts/agent/).
