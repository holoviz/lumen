# :material-graph: FlowDash app

`lumen serve` serves your data in a [FlowDash](https://github.com/panel-extensions/panel-flowdash) app. Dashboards in it are graphs of Lumen nodes: a source, tables, filters, SQL queries, data tables and Vega-Lite charts, wired to each other and to FlowDash's widgets.

## Launch

``` bash
lumen serve penguins.csv
lumen serve flowdash.yaml penguins.csv  # with a project file
```

The data arguments are files, folders, URLs, `duckdb://` and SQLAlchemy connection strings. A YAML path is the app's project file. The usual Panel serve options such as `--port` and `--show` apply.

| Option | Meaning |
| --- | --- |
| `--db-path PATH` | The SQLite database dashboards are saved in; `dashboards.db` in the working directory by default. |
| `--project FILE` | The project file whose sections configure the app, e.g. its [metrics](../how-to/data/metrics.md); the same as giving it as a YAML path. Without either, `flowdash.yaml` next to the data files, or else in the working directory, is read if there is one. |
| `--agent-model MODEL[=LABEL]` | A pydantic-ai model, e.g. `openai:gpt-6-luna`, for Lumen's FlowDash agent. Repeat it to let people pick the model below the chat's input; the first is the default and `=LABEL` names it in the picker. Without it, or models in the project file's `ai:` section, the app has no agent. |

Ask can show a headline number as a KPI in a chat or in Explore. The card stays in the answer until you add it to a dashboard or report. In Edit, Ask puts KPIs in the dashboard's top bar or in the report as blocks. Filter controls are available only when editing a dashboard.

The Lumen AI explorer of Lumen 1.x and its `lumen-ai serve` command are removed; `lumen serve` refuses their options (`--provider`, `--api-key`, `--model`, `--temperature` and the like). Lumen 1.x YAML dashboards are no longer served; [What's removed in 2.0](#whats-removed-in-20) lists what went with them.

## Documents

For adding PDFs and Office files, checking citations, reading PDF tables and using documents from Python, see [Add PDFs to a project](../how-to/chat/add-pdfs.md), [Check a citation](../how-to/chat/check-a-citation.md), [Read tables from PDFs](../how-to/chat/read-pdf-tables.md) and [Ask about documents from Python](../how-to/chat/documents-in-python.md). For multi-user libraries with uploads, sync and access control, see [Enable documents for signed-in users](../how-to/share/signed-in-documents.md).

## Nodes

| Node | Inputs | Config | Outputs |
| --- | --- | --- | --- |
| Lumen Source (`Lumen/source`) | | `ref` | `source` |
| Lumen Table (`Lumen/table`) | `source` (optional) | `ref`, `table`, `limit` | `pipeline` |
| Lumen Filter (`Lumen/filter`) | `pipeline`, `value`, `selection` | `field` | `filtered` |
| Lumen SQL (`Lumen/sql`) | `source` | `sql`, `table`, `limit` | `result` |
| Lumen Data (`Lumen/data`) | `pipeline` | | `data` |
| Lumen Metric (`Lumen/metric`) | `parameters` | `metric`, `measures`, `dimensions`, `grain`, `order_by`, `limit` | `result` |
| Lumen Parameter (`Lumen/parameter`) | `value` | `parameter` | `parameters` |

A source node's preview lists its tables with their row and column counts and column names. Reading a table's schema counts its rows, so in the app a background worker reads each schema the source has not stored yet, for at most 20 tables, and the preview fills in when they are there. A schema read this way is remembered for two minutes. Headless use and agent tools see only what is already known and never query for it.

Selecting a source node shows its spec as YAML, read only, in the code panel under the canvas (with a panel-flowdash that supports it). The spec is redacted by allowlist: it keeps its structure and shows only values known to be safe, such as `type`, `port`, `schema`, table names, locations rebuilt from their scheme, host, port and path (user info and query dropped), and SQL as written with every string literal hidden unless it is a file or URL and every `SET`, `PRAGMA` or `CREATE SECRET` statement reduced to its keyword. Everything else, any shown word that looks like a token, and anything matching an environment variable's value reads `***`. This errs on hiding too much, but treat it as a safeguard rather than a guarantee, and keep credentials in environment variables or secret stores rather than in source specs.

A SQL or metric node has one output, its `result`, and FlowDash converts it to what each input it feeds takes: a Lumen node gets the query as a pipeline, a component that takes a DataFrame gets its rows, one that takes a number, such as a KPI, gets the value of a result of one row of one number, and another SQL node's `source` gets the source plus the result as one more table. The node's output panel shows the result, with one line per connected input saying what it gets, e.g. *kpi gets 42*. Dashboards saved with the former outputs `pipeline`, `data` and `value` still load: their edges are read from `result`, converted to the form the old output had.

Charts, tables, maps and grids are FlowDash's own views (`Views/VegaLite`, `Views/Table`, `Views/DeckGL`, `Views/Grid`), which take any node's output on their `data` input; Lumen adds its chart design to theirs. `lumen serve` rewrites the dashboards, reports and chats its store saved with Lumen's former views (`Lumen/view`, `Lumen/table_view`, `Lumen/deckgl`) to the built-in views when it starts, with their `pipeline` input as `data`, and `lumen run` does the same for a dashboard file it loads.

Edges between Lumen nodes carry a Lumen pipeline rather than a table of rows, so the work happens in the source's engine. A table node fetches nothing by itself. A filter node fed by a widget, say a Select on `species`, adds `WHERE "species" = 'Adelie'` and the row limit to the query the source runs, rather than Lumen filtering all rows after fetching them. A filter's value can be a single value, a list (from a MultiChoice) or a `(start, end)` range; an empty value keeps every row.

Rows are fetched where they are needed: by a **Lumen Data** node, which outputs a DataFrame for any FlowDash component that takes one, by a chart, or by a node's own preview when it is shown. Every query is capped at 100,000 rows; a table or SQL node's `limit` can lower that.

### Querying an earlier result

Wired to another SQL node's `source`, a SQL node's `result` arrives as its source plus one more table, named by the node's `table`, holding the node's result, so that query can read the result by name next to the source's own tables, `SELECT region, SUM(amount) FROM paid_orders GROUP BY region`, or a table node can show it. Editing the first query runs the second again.

The result table is the first node's full query, not the rows its tile shows, so a follow-up counts every row even when the first node is capped. Lumen runs the follow-up as one statement on the original source, with each earlier query it reads written in as a CTE (`WITH paid_orders AS (...) SELECT ...`), so it works on every SQL source, not only DuckDB. Since SQL does not promise that a CTE keeps its `ORDER BY`, order the follow-up itself.

### Brushing a chart

A chart can filter the rest of the dashboard. Give its spec a selection param, such as an interval brush, `"params": [{"name": "brush", "select": {"type": "interval", "encodings": ["x"]}}]`, and wire its `selection` output to a filter node's `selection` input. Feed the chart and the filter from the same table or SQL node, and the KPIs, tables and other charts from the filter:

```
table --> chart (selection) --> filter <-- table
                                   |
                                   +--> data, KPIs, other charts
```

The chart keeps showing all its rows with the brush highlighted, and the filter adds the brushed predicates to the source's query: `WHERE "category" IN ('A', 'B')` for a brush across bars, `"price" BETWEEN ...` for a range, and `"date" >= ... AND "date" < ...` for the whole months a `yearmonth` brush covers. Clearing the brush restores every row. The chart reports a drag once it pauses for `debounce` milliseconds, 150 by default, so a drag runs one query rather than one per mouse move. Feeding the chart from the filter it drives would be a cycle, which the editor refuses.

The chart's check warns about selections a filter cannot apply exactly: a brush on bins without a fixed `step`, a brush on a repeating time unit such as `month`, and a point selection without `fields`.

### Global filters

With a panel-flowdash that has the dashboard filter bar, its filters reach the Lumen charts, tables and SQL results a dashboard shows, matched by column name, with no wiring. Each node adds the filters to the query of what it shows, as a filter node would: `WHERE "state" IN ('TX', 'OK')` or `"amount" BETWEEN ...`, with values written as quoted literals of the source's dialect. Only what the node shows is filtered; its outputs keep every row, so nodes downstream are not filtered twice. A select filter offers the column's distinct values, at most 1000, which the source computes with `SELECT DISTINCT` rather than by fetching rows, and a range filter its minimum and maximum. A chart fed by an aggregate without the column, say totals by category under a filter on state, is left unfiltered and says *Not filtered by State*, and a view can opt out of a filter in its **Tile** settings.

### Checks

Each node's config is checked before it is applied, whether it is typed in the editor's inspector or code panel, or set by an agent, and again when a dashboard is validated. A change that fails is refused and the node keeps its last config. Source and table nodes may only name a source the app provides, table nodes a table of their source, filter nodes a column of their input, and charts only columns of their input, with no data or URLs of their own.

SQL nodes accept one read-only `SELECT` or `WITH` query, checked in steps:

- Before a source is connected, the query must parse in the dialect of one of the app's sources and be read-only.
- Once a source is connected, it may only read the source's own tables.
- On DuckDB and Snowflake, which can stop a running statement, the engine then binds the query with `LIMIT 0`, so a misspelled column is refused without running the query. If the engine does not answer within 3 seconds the change is applied with the warning "Could not verify the query" (panel-flowdash releases without check warnings apply it silently), and the node reports any error when it runs the query.
- Other sources are never asked, since a slow check could not be stopped. There the query's columns are compared with the table schemas Lumen already read, when it has them, ignoring case, so a column is only refused when no column of that name exists.

A query placed before its source is connected is checked against the source when the node runs; the node reports what the engine refused, and validating the dashboard lists it.

## In your own app

The nodes are a FlowDash component library, so any FlowDash app can offer them:

``` python
from lumen.flowdash.app import build_routes
import panel as pn

pn.serve(build_routes(["penguins.csv"], db_path="dashboards.db"))
```

In a `flowdash serve` project, set `component_libraries = ["lumen.flowdash"]` in its `__init__.py` (or pass `--component-library lumen.flowdash`) and give the editor its sources under the `lumen.sources` key of its context:

``` python
from lumen.sources.duckdb import DuckDBSource

component_libraries = ["lumen.flowdash"]
editor_options = {"context": {"lumen.sources": {"data": DuckDBSource(uri="warehouse.duckdb")}}}
```

Each session's editor copies the `lumen.sources` dict, so adding or removing a source in one session does not reach another; the source objects themselves are shared. Without sources, a source node says how to provide them.

Lumen's agent reads every source the app provides by its ref, also on a dashboard with no source node yet, and its `add_sql` places a source node for a source when no node shows it. Placing or re-pointing a source or table node with the dashboard tools (`add_node`, `set_config`) needs no approval, since a `ref` can only name a source the app already lets the agent read. A project that wants approval for them can still list them in `agent_sensitive_components`.

The agent's `list_tables` lists the app's metrics with their descriptions, formats and parameters, and `add_metric` places a metric node, which needs no approval since it only names a metric the app defines. The agent prefers a metric that answers the question to writing SQL. A project sets the metrics under the `lumen.metrics` key of the context, e.g. `read_metrics(load_project("flowdash.yaml", context={"lumen.sources": sources}))` from `lumen.flowdash.metrics` and `lumen.flowdash.project`, which checks them against `sources`; `build_routes(project=...)` does that for you.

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
| The pandas transforms `Aggregate`, `Astype`, `Compute`, `Corr`, `Count`, `DropNA`, `Eval`, `HistoryTransform`, `Melt`, `Pivot`, `PivotTable`, `Query`, `Rename`, `RenameAxis`, `ResetIndex`, `Sample`, `SetIndex`, `Sort`, `Stack`, `Sum`, `Unstack` and `project_lnglat` | FlowDash's Select, Sort, Aggregate, Derive and Filter transform nodes, SQL nodes, or an [analysis](analyses.md) for the rest. |
| `Pipeline.precache` | None. Source caching (`cache_dir`, `cache_per_query`) stays. |
| Full-table downloads in a dashboard (`Download` in a layout, CSV, JSON, XLSX and Parquet) | A node's data preview downloads its rows as CSV; reports export to HTML, PDF, DOCX, Markdown and notebooks. |
| The REST provider (`panel serve --rest-provider lumen`, `lumen.rest.publish`) | None. |
| The Lumen AI explorer: the `lumen-ai serve` command and its options (`--provider`, `--api-key`, `--model`, `--agents` and the rest), `ExplorerUI`, `ChatUI`, and the `lumen.ai` agents, coordinators, tools, source controls, reports, stories, embeddings and vector stores | Ask in the FlowDash app served by `lumen serve`, whose agent takes its models from `--agent-model` or the project file's `ai:` section, and the notebook API (`lumen.read(...).ask(...)`). |
| `IntakeSource`, `IntakeSQLSource`, `IntakeDremioSource` and `IntakeDremioSQLSource` | None. Materialize the data to files or a database Lumen reads (DuckDB, SQLAlchemy, Snowflake, BigQuery). |
