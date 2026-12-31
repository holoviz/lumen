# Add your own components

<div class="lumen-meta" markdown>
<span class="lumen-chip">:material-account-outline: Developer</span>
<span class="lumen-chip">:material-file-code-outline: Python</span>
</div>

<p class="lead">Combine Lumen's data and SQL nodes with your own FlowDash components, expose library agent tools and package extensions for reuse.</p>

!!! note "Before you start"
    You have a FlowDash component decorated with `@panel_flowdash.register` (or plan to write one) and want to use it alongside Lumen's nodes in one app.

## Use Lumen nodes inside a `flowdash serve` project

Lumen's nodes are packaged as the `lumen.flowdash` FlowDash component library. In any `flowdash serve` project, load the library in the project's `__init__.py` (or pass `--component-library lumen.flowdash` on the CLI) and provide sources under `"lumen.sources"` in `editor_options["context"]`:

```python title="my_project/__init__.py"
from lumen.sources.duckdb import DuckDBSource

component_libraries = ["lumen.flowdash"]
editor_options = {
    "context": {
        "lumen.sources": {
            "warehouse": DuckDBSource(uri="warehouse.duckdb"),
        },
    }
}
```

Each session's editor copies the `lumen.sources` dict, so adding or removing a source in one session does not affect another, while the underlying `Source` objects are shared. Without `"lumen.sources"`, a `Lumen/source` node tells the builder how to supply them.

To also expose metrics from `flowdash.yaml` inside a `flowdash serve` project, load them into `"lumen.metrics"`:

```python title="my_project/__init__.py"
from lumen.flowdash.metrics import read_metrics
from lumen.flowdash.project import load_project
from lumen.sources.duckdb import DuckDBSource

sources = {"warehouse": DuckDBSource(uri="warehouse.duckdb")}
project = load_project("flowdash.yaml", context={"lumen.sources": sources})
metrics = read_metrics(project)

component_libraries = ["lumen.flowdash"]
editor_options = {
    "context": {
        "lumen.sources": sources,
        "lumen.metrics": metrics,
    }
}
```

## Load your component library inside a Lumen app

Going the other direction, when your app starts from `build_routes` (with Lumen's Data section, Ask home, metrics and catalog), pass your own component libraries through `component_libraries`:

```python title="my_components.py"
import panel as pn
import param

from panel_flowdash import register


@register(
    component=True,
    page=False,
    title="Summary Banner",
    icon="campaign",
    requires=[{"key": "data", "type": "DataFrame", "label": "Data"}],
    config=["prefix"],
)
class SummaryBanner(pn.viewable.Viewer):
    data = param.Parameter()
    prefix = param.String(default="Rows loaded")

    def __panel__(self):
        count = len(self.data) if self.data is not None else 0
        return pn.ui.Alert(f"{self.prefix}: {count:,}", severity="info")


__flowdash_components__ = {"Custom/summary_banner": SummaryBanner}
```

Register the module with `build_routes`:

```python
import panel as pn

from lumen.flowdash.app import build_routes

routes = build_routes(
    ["penguins.csv"],
    component_libraries=["my_components"],
    db_path="dashboards.db",
)
pn.serve(routes, port=5077, show=False)
```

`build_routes` always includes `"lumen.flowdash"` first and appends any libraries you pass, so your components appear in the palette right beside `Lumen/source`, `Lumen/table`, `Lumen/sql` and `Lumen/metric`. Because Lumen's SQL and metric `result` outputs convert automatically to a `DataFrame` when wired into a `DataFrame` input port, your custom components can connect straight to Lumen nodes without an intermediate `Lumen/data` node.

## Ship agent tools with your library

To expose library-specific placing tools to Lumen's assistant and Explore agent without importing `pydantic-ai` at library import time, define `__flowdash_agent_tools__` as a zero-argument function returning `AgentTools`. Make tools that mutate the dashboard `async def` so they run on the Bokeh event loop, and map each tool name in `places` to its component ID so `agent_sensitive_components` holds back your shorthand tool for approval just like `add_node`:

```python title="my_components.py"
def __flowdash_agent_tools__():
    from panel_flowdash.agent import AgentTools, FlowDashDeps
    from pydantic_ai import FunctionToolset, RunContext

    banner_tools = FunctionToolset()

    @banner_tools.tool
    async def add_summary_banner(
        ctx: RunContext[FlowDashDeps], name: str, upstream: str, prefix: str = "Rows"
    ) -> str:
        """Place a SummaryBanner wired to an upstream SQL or table node."""
        ctx.deps.ops.add_node("Custom/summary_banner", {"prefix": prefix}, name=name)
        ctx.deps.ops.connect(f"{upstream}.result", f"{name}.data")
        return f"Placed {name} reading {upstream}."

    return AgentTools(
        toolset=banner_tools,
        instructions="Use add_summary_banner when the user asks for a row-count banner.",
        places={"add_summary_banner": "Custom/summary_banner"},
    )
```

For full library toolset options, see FlowDash's [Register Components](https://panel-extensions.github.io/panel-flowdash/how-to/register-components/#components-from-an-installed-library) guide.

## Package your extension for reuse

When you want to distribute custom Lumen sources, analyses, upload handlers or FlowDash components as an installable Python package, scaffold it with the [Panel Extension Copier Template](https://github.com/panel-extensions/copier-template-panel-extension). It sets up pytest, Pixi environments, Zensical + mkdocstrings docs and GitHub Actions CI/CD:

```bash
pixi exec --spec copier --spec ruamel.yaml -- \
  copier copy --trust \
  https://github.com/panel-extensions/copier-template-panel-extension \
  lumen-my-extension
```

Choose **Lumen** as the extension type when prompted and pick `py312` or higher as the minimum Python version.

## See also

- [Embed Lumen in your app](embed.md) for serving `build_routes` and `build_project_routes` in Python.
- [Add a source type](sources.md) for custom `Source` subclasses, admin connectors and `lumen.upload_handlers` entry points.

!!! flowdash "In FlowDash's docs"
    Component registration, typed ports and project discovery are covered in FlowDash's docs. See [Register Components](https://panel-extensions.github.io/panel-flowdash/how-to/register-components/), [Define Ports](https://panel-extensions.github.io/panel-flowdash/how-to/define-ports/) and [Serve a Project](https://panel-extensions.github.io/panel-flowdash/how-to/serve-project/).
