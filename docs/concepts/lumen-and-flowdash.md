# Lumen and FlowDash

<div class="lumen-meta" markdown>
<span class="lumen-chip">:material-lightbulb-outline: Concept</span>
<span class="lumen-chip">:material-account-outline: Analyst · Builder · Admin · Developer</span>
</div>

<p class="lead">FlowDash is the app and the editor; Lumen adds the data, SQL, metrics, the assistant's knowledge of your data and documents.</p>

[FlowDash](https://panel-extensions.github.io/panel-flowdash/) is a general app for dashboards, reports and chats built as graphs of nodes. It knows how to lay out tiles, wire nodes together, draw charts, sign people in and run an AI agent, but nothing about where your data lives. Lumen is the data layer for it. `lumen serve` starts a FlowDash app whose nodes read your files, databases and warehouses, and whose assistant knows your tables, metrics and documents.

The split keeps each project focused. FlowDash can serve any component library, so the same editor, sharing and agent work for apps that have nothing to do with SQL. Lumen can concentrate on getting the right rows out of the right engine, checking every query before it runs and telling the model only what it needs. When you wonder where a feature is documented, ask whether it would make sense without a database behind it: if it would, it is FlowDash's.

## Who owns what

| FlowDash | Lumen |
| --- | --- |
| The app shell: Home, Chats, Explore, dashboards and reports, and the database they are saved in | `lumen serve`, `lumen run` and `build_routes`, which build that app over your data |
| The canvas editor, layout, tiles, text blocks and widgets | The Lumen nodes: source, table, filter, SQL, data, metric, analysis and parameter, plus the aggregate, sort, select and derive steps |
| Views: Vega-Lite charts, tables, deck.gl maps (including the `DatashaderLayer`) and grids | Lumen's chart design on top of FlowDash's views, and the query each view runs |
| The dashboard filter bar and linked selections | Turning those filters into the source's `WHERE` clauses and `SELECT DISTINCT` choices |
| Users, groups, sign-in, asset permissions and the audit log | `access:` rules on sources, tables, metrics and analyses, and the queries Lumen adds to FlowDash's audit log |
| The agent's chat, model picker, approvals, spend limits and dashboard editing tools | The assistant's data tools and instructions (`lumen.agent.create_agent`): listing tables, running checked SQL, placing queries, metrics and analyses |
| | The **Data** section: the catalog, uploads, admin-connected sources and metrics |
| | Documents: PDFs and Office files, citations and the tables read from them |
| | The notebook API, `lumen.read(...).ask(...)` |

The assistant is the one place where both projects meet inside a single feature. FlowDash runs the conversation: the chat, the model, the step list, approvals and spend. Lumen gives the agent its tools for the data and decides what of the data the model may read, which [Queries run where the data lives](queries.md#what-the-assistant-sees) explains.

## What changed from 1.x

Lumen 1.x had two front ends: dashboards declared in YAML specs and served with `lumen serve spec.yaml`, and the Lumen AI explorer started with `lumen-ai serve`. Each had its own layout system, its own way of wiring widgets to queries and its own agents.

Lumen 2.0 replaces both with one FlowDash app. A dashboard is a graph you build in the editor or by asking the assistant, rather than a spec you write, and the same app answers questions, builds dashboards and writes reports. The assistant is a single [pydantic-ai](https://ai.pydantic.dev) agent rather than a set of agents and coordinators. The data layer underneath stays: sources, pipelines and SQL transforms work as before, and they are what the nodes are made of.

## What's removed in 2.0

Lumen 2.0 drops the 1.x dashboard runtime and the pieces only it used. There is no converter for 1.x YAML specs: rebuild a dashboard in the FlowDash editor, or with Lumen's agent. The Python data APIs (`Source`, `Pipeline`, the SQL transforms, `ConstantFilter`, `WidgetFilter`, `ParamFilter`, `Columns`, `Iloc`, `Range` and the views) stay. The Lumen AI explorer and its `lumen-ai serve` command are removed too: ask questions in the FlowDash app's Ask or with the notebook API.

| Removed | Replacement |
| --- | --- |
| YAML dashboard specs (`sources`, `pipelines`, `layouts`, `variables`, `defaults`, `config`, `auth`), `lumen.Dashboard`, `lumen.Layout`, `lumen serve spec.yaml`, `lumen-spec`, the dashboard builder and the gallery | FlowDash dashboards served by `lumen serve` and saved in its database; `lumen run` runs a dashboard's graph YAML without a server. |
| Layout trees (rows, columns, grids, tabs, accordions) and `Facet` cards per value combination | FlowDash tiles, groups and text blocks. A chart can facet itself with Vega-Lite; there are no generated cards per facet. |
| Templates, logos, themes, loading and traceback settings in `config:` | Branding and appearance only: the title, logo, favicon, color scheme and colors go in the project file's `theme:` section, and workspace options in `general:`. Classic templates, the loading switches and the traceback settings have no project-file equivalent. |
| YAML session hooks (`on_session_created`, `on_session_destroyed`, `on_loaded`, `on_error`, `on_update`) | None in the project file. In your own app use Panel's `pn.state.on_session_created` and `on_session_destroyed`. |
| `auth:` specs, claim mapping (`YamlAuthMapperPlugin`, `case_sensitive`) | FlowDash users, groups and permissions, and `allow_users`, `allow_groups`, `deny_users`, `deny_groups` on catalog sources, tables, metrics and analyses. Claims are not mapped automatically; set up permissions before serving data, since empty rules allow access. |
| `$variables` references and the `Constant`, `Widget`, `Parameter` and `EnvVariable` variables | FlowDash parameters and widget nodes wired to the nodes that use them, and `${NAME}` environment expansion in the project file. |
| The `URLQuery`, `Cookie`, `Header` and `UserInfo` session variables | None. |
| `DateFilter`, `DatetimeFilter`, `BinFilter` and `FacetFilter` | Filter nodes and the dashboard's global filters (select, range and date range). There is no facet expansion. |
| The pandas transforms `Aggregate`, `Astype`, `Compute`, `Corr`, `Count`, `DropNA`, `Eval`, `HistoryTransform`, `Melt`, `Pivot`, `PivotTable`, `Query`, `Rename`, `RenameAxis`, `ResetIndex`, `Sample`, `SetIndex`, `Sort`, `Stack`, `Sum`, `Unstack` and `project_lnglat` | Lumen's Select, Sort, Aggregate, Derive and Filter nodes, SQL nodes, or an [analysis](../how-to/extend/analyses.md) for the rest. |
| `Pipeline.precache` | None. Source caching (`cache_dir`, `cache_per_query`) stays. |
| Full-table downloads in a dashboard (`Download` in a layout, CSV, JSON, XLSX and Parquet) | A node's data preview downloads its rows as CSV; [reports](../how-to/dashboards/reports.md) export to HTML, PDF, DOCX, Markdown and notebooks. |
| The REST provider (`panel serve --rest-provider lumen`, `lumen.rest.publish`) | None. |
| The Lumen AI explorer: the `lumen-ai serve` command and its options (`--provider`, `--api-key`, `--model`, `--agents` and the rest), `ExplorerUI`, `ChatUI`, and the `lumen.ai` agents, coordinators, tools, source controls, reports, stories, embeddings and vector stores | Ask in the FlowDash app served by `lumen serve`, whose agent takes its models from `--agent-model` or the project file's `ai:` section, and the notebook API (`lumen.read(...).ask(...)`). |
| `IntakeSource`, `IntakeSQLSource`, `IntakeDremioSource` and `IntakeDremioSQLSource` | None. Materialize the data to files or a database Lumen reads (DuckDB, SQLAlchemy, Snowflake, BigQuery). |

## See also

- [Command line](../reference/cli.md) and [Lumen nodes](../reference/nodes.md): `lumen serve`'s options and the nodes it offers.
- [Queries run where the data lives](queries.md): how the nodes and the assistant query your data.
- [Embed Lumen in your app](../how-to/extend/embed.md) and [Add your own components](../how-to/extend/components.md): use Lumen's nodes and routes outside `lumen serve`.

!!! flowdash "In FlowDash's docs"
    The editor, views, sharing and the agent's limits are FlowDash's. See [Wire the Dataflow](https://panel-extensions.github.io/panel-flowdash/how-to/wire-dataflow/), [The Agent and Its Limits](https://panel-extensions.github.io/panel-flowdash/concepts/agent/) and [Spend and Audit](https://panel-extensions.github.io/panel-flowdash/concepts/spend-and-audit/).
