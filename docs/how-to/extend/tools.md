# Give the assistant tools

<div class="lumen-meta" markdown>
<span class="lumen-chip">:material-account-outline: Admin · Developer</span>
<span class="lumen-chip">:material-file-code-outline: flowdash.yaml · Python</span>
</div>

<p class="lead">Connect Model Context Protocol (MCP) servers, wire FlowDash Tool nodes to Lumen data and control which tools require human approval.</p>

!!! note "Before you start"
    Install the MCP client extra (`pip install 'lumen[mcp]'`) if you connect MCP servers. Make sure your app has at least one `--agent-model` (or `ai:` section) configured.

## Connect an MCP server in `flowdash.yaml`

Declare MCP servers under `mcp: servers:` in `flowdash.yaml`. FlowDash connects them for the assistant, Explore and Tool nodes, while Lumen surfaces them in **Data > Integrations** (`/data/integrations`).

```yaml title="examples/flowdash/nyc_flights/flowdash.yaml (mcp excerpt)"
mcp:
  servers:
    airports:
      transport: stdio
      command: python
      args: [mcp_server.py]
      description: Airport facts and great-circle distances by FAA code
      auto_approve: [airport_info, route_distance]
```

For `stdio` servers, the server operator must allowlist the exact command in `FLOWDASH_MCP_STDIO_COMMANDS` (comma-separated command prefixes) or pass `mcp_stdio_commands` to `build_routes`. Otherwise FlowDash refuses to launch the subprocess:

```bash
export FLOWDASH_MCP_STDIO_COMMANDS="python mcp_server.py"
lumen serve data/flights data/weather.db --project flowdash.yaml \
  --agent-model openrouter:openai/gpt-6-luna
```

For remote HTTP/SSE MCP servers, configure `transport: streamable-http` (or `sse`), `url`, optional `headers` with `${VARIABLE}` references and `access:` rules in `flowdash.yaml`, or add them in the browser from **Data > Integrations**.

<figure class="lumen-figure" markdown>
![Data Integrations page listing the airports MCP server with its stdio transport, description, auto-approved tools and Manage actions](../../assets/images/extend/mcp-integrations-light.webp#only-light){ .lumen-shot }
![Data Integrations page listing the airports MCP server with its stdio transport, description, auto-approved tools and Manage actions](../../assets/images/extend/mcp-integrations-dark.webp#only-dark){ .lumen-shot }
<figcaption><strong>Data &gt; Integrations</strong> lists every configured MCP server, its transport, access rule and approval policy. Admins can add, test and edit servers here.</figcaption>
</figure>

Admins see every configured server (including disabled servers or ones whose `access:` rule restricts them). Non-admins only see enabled servers they are authorized to call.

## Call tools from dashboard Tool nodes

FlowDash's built-in **Tool** node (`Tools/Tool`) lets dashboards call an MCP tool or a registered Python tool deterministically whenever upstream inputs change, without involving the assistant.

Wire an upstream node into one of the Tool node's inputs (`value`, `context`, or `data`) and reference it in `arguments` with `{{ value }}`, `{{ context }}`, `{{ data }}` (the table from a `Lumen/sql`, `Lumen/table` or `Lumen/metric` `result` port) or `{{ data.<column> }}` (a column as a list). For example, wire a `Widgets/Select` picker into `lookup_airport.value` to call the `airports` MCP server's `airport_info` tool:

```yaml title="Tool node calling an MCP tool"
nodes:
  airport_picker:
    component: Widgets/Select
    config:
      label: Airport
      default_options: [JFK, EWR, LGA]
  lookup_airport:
    component: Tools/Tool
    config:
      tool: mcp_airports__airport_info
      refresh: on_change
      arguments:
        code: "{{ value }}"
edges:
  - {from: airport_picker.selected, to: lookup_airport.value}
```

Set `offered_to: [assistant, explore]` on an MCP server in `flowdash.yaml` if you want to make its tools available to the assistant without offering them in Tool nodes. By default `offered_to` includes `assistant`, `explore` and `nodes`.

## Control approvals

Tool calls with side effects or sensitive changes wait for explicit user approval in the chat or on the Tool node:

- **MCP tools:** every MCP tool asks for approval by default unless the server's `auto_approve` list names it.
- **Lumen's built-in authoring tools:** placing `Lumen/source`, `Lumen/table`, `Lumen/sql` or `Lumen/metric` needs no approval by default because they can only read sources and metrics the session is already authorized to see.
- **Sensitive components:** listing a component ID in `agent_sensitive_components` holds back both FlowDash's `add_node` and Lumen's shorthand tool that places it (for example, `"Lumen/analysis"` holds back `add_analysis`, `"Lumen/sql"` holds back `add_sql`, and `"Lumen/metric"` holds back `add_metric`).

```python
from lumen.flowdash.app import build_routes

routes = build_routes(
    ["data/flights", "data/weather.db"],
    project="flowdash.yaml",
    agent_model="openrouter:openai/gpt-6-luna",
    agent_sensitive_components=["Lumen/analysis"],
)
```

You can also add fine-grained rules in `flowdash.yaml` under `permissions: approval_rules:` or pass `agent_approval_rules` to `build_routes`.

## Add Python toolsets to Lumen's agent

To give the assistant custom Python tools without running an MCP server, pass a `pydantic_ai.FunctionToolset` (or `panel_flowdash.agent.AgentTools`) through `agent_toolsets` in `build_routes`. FlowDash attaches it to both the dashboard assistant and the Explore agent:

```python
from panel_flowdash.agent import AgentTools, FlowDashDeps
from pydantic_ai import FunctionToolset, RunContext

from lumen.flowdash.app import build_routes

glossary = FunctionToolset()


@glossary.tool
def lookup_kpi_definition(ctx: RunContext[FlowDashDeps], term: str) -> str:
    """Look up the official definition of an internal operations term."""
    definitions = {
        "on_time": "US DOT definition: departed within 15 minutes of schedule.",
        "cancelled": "Scheduled departure that never left the gate.",
    }
    return definitions.get(term.lower(), f"No internal definition for {term!r}.")


routes = build_routes(
    ["data/flights"],
    agent_model="openrouter:openai/gpt-6-luna",
    agent_toolsets=[
        AgentTools(
            toolset=glossary,
            instructions="Call lookup_kpi_definition when the user asks about internal terminology.",
        )
    ],
)
```

If you are shipping a reusable FlowDash component library, you can also export `__flowdash_agent_tools__` from your library module so any Lumen app that loads it gets those tools automatically (see [Add your own components](components.md#ship-agent-tools-with-your-library)).

## See also

- [Customize the assistant](assistant.md) for custom instructions, `create_agent` and headless sessions.
- [Write an analysis](analyses.md) when you want a deterministic Python calculation wired into dashboards as a node.

!!! flowdash "In FlowDash's docs"
    OAuth MCP authentication, Tool node configuration, approval rules and audit logging are covered in FlowDash's docs. See [Connect an OAuth MCP Server](https://panel-extensions.github.io/panel-flowdash/how-to/connect-oauth-mcp/), [Tool Nodes](https://panel-extensions.github.io/panel-flowdash/how-to/tool-nodes/) and [Enable the AI Agent](https://panel-extensions.github.io/panel-flowdash/how-to/enable-the-agent/).
