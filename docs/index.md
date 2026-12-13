---
hide:
  - toc
---

# Ask your data, check the answer, build the dashboard

**Lumen is the data and AI layer for [FlowDash](https://panel-extensions.github.io/panel-flowdash/).** It connects to your sources, runs SQL where the data lives and works with the LLM you choose. Ask a question in plain words, look at the chart, the rows and the SQL behind the answer, and add it to a dashboard or a report.

[Get started](#quickstart){ .md-button .md-button--primary }
[Examples](examples/gallery/index.md){ .md-button }

![Explore answering 'Which states added the most wind capacity since 2010?' with a bar chart of the top 10 states, with Chart, Data and SQL tabs and an Add to button](assets/images/lumen-explore-light.webp#only-light){ .lumen-shot }
![Explore answering 'Which states added the most wind capacity since 2010?' with a bar chart of the top 10 states, with Chart, Data and SQL tabs and an Add to button](assets/images/lumen-explore-dark.webp#only-dark){ .lumen-shot }

!!! note "Lumen 2.0"
    This page describes Lumen 2.0, which is not released yet. Until it is, run it from the `branch_2.0` branch as the [Quickstart](#quickstart) shows. The [Lumen AI explorer](getting_started/using_lumen_ai.md) of Lumen 1.x is still served by `lumen serve` without `--flowdash`.

## What you can do

<div class="grid cards" markdown>

-   :material-chat-question-outline:{ .lg .middle } **Ask in plain words**

    ---

    ![The Ask home page with a question box, a wind_turbines data chip, suggested questions and a Your data card](assets/images/lumen-home-light.webp#only-light){ .lumen-shot }
    ![The Ask home page with a question box, a wind_turbines data chip, suggested questions and a Your data card](assets/images/lumen-home-dark.webp#only-dark){ .lumen-shot }

    Explore suggests questions from your tables. Each answer shows its chart or table, the rows behind it, the SQL it ran and the steps the agent took, and is kept as a chat.

    [:octicons-arrow-right-24: The FlowDash app](configuration/flowdash.md)

-   :material-view-dashboard-outline:{ .lg .middle } **Turn answers into dashboards**

    ---

    ![A dashboard made from four answers: turbine count and capacity KPIs, two bar charts and a table of the largest projects](assets/images/lumen-dashboard-light.webp#only-light){ .lumen-shot }
    ![A dashboard made from four answers: turbine count and capacity KPIs, two bar charts and a table of the largest projects](assets/images/lumen-dashboard-dark.webp#only-dark){ .lumen-shot }

    Add an answer to a dashboard or a report, or make one from a whole chat. The assistant edits a dashboard from a request, such as "show the totals as KPIs at the top".

    [:octicons-arrow-right-24: Dashboards and reports in FlowDash](https://panel-extensions.github.io/panel-flowdash/)

-   :material-graph-outline:{ .lg .middle } **Edit the graph behind it**

    ---

    ![The same dashboard in edit mode: a graph of Lumen Source, SQL, Vega-Lite, Aggregate and KPI nodes](assets/images/lumen-editor-light.webp#only-light){ .lumen-shot }
    ![The same dashboard in edit mode: a graph of Lumen Source, SQL, Vega-Lite, Aggregate and KPI nodes](assets/images/lumen-editor-dark.webp#only-dark){ .lumen-shot }

    A dashboard is a graph of Lumen nodes: sources, tables, filters, SQL, metrics and charts. Filters and aggregations run in the source's own engine, and every SQL node is checked before it runs.

    [:octicons-arrow-right-24: Nodes](configuration/flowdash.md#nodes)

-   :material-database-outline:{ .lg .middle } **Share one set of definitions**

    ---

    ![The Data section listing two metrics from flowdash.yaml with their measures, dimensions, parameters and a Valid check](assets/images/lumen-data-light.webp#only-light){ .lumen-shot }
    ![The Data section listing two metrics from flowdash.yaml with their measures, dimensions, parameters and a Valid check](assets/images/lumen-data-dark.webp#only-dark){ .lumen-shot }

    Metrics are named queries in `flowdash.yaml`, checked against the data when the app starts, and used by every dashboard and the agent. Analyses are plain Python.

    [:octicons-arrow-right-24: Metrics](configuration/flowdash.md#metrics)

</div>

## Quickstart

Lumen 2.0 needs an unreleased FlowDash, so for now run it from a clone with [pixi](https://pixi.sh):

```bash
git clone -b branch_2.0 https://github.com/holoviz/lumen
cd lumen
pixi run -e test-314 install
```

Then serve your data with `pixi run -e test-314 lumen serve ...`. Once Lumen 2.0 is released, `pip install lumen` is enough. Pick your model and your data:

=== "OpenAI"

    ```bash
    export OPENAI_API_KEY=sk-...
    lumen serve https://datasets.holoviz.org/penguins/v1/penguins.csv \
      --flowdash --agent-model openai:gpt-6-luna --show
    ```

=== "Anthropic"

    ```bash
    pip install anthropic
    export ANTHROPIC_API_KEY=sk-ant-...
    lumen serve penguins.csv --flowdash --agent-model anthropic:claude-sonnet-5-5
    ```

=== "OpenRouter"

    ```bash
    export OPENROUTER_API_KEY=sk-or-...
    lumen serve penguins.csv --flowdash --agent-model openrouter:openai/gpt-6-luna
    ```

=== "Local (Ollama)"

    ```bash
    ollama pull gpt-oss:20b
    lumen serve penguins.csv --flowdash --agent-model ollama:gpt-oss:20b
    ```

    No data leaves your machine. See [Running with local models](configuration/local_models.md) for the context size the assistant needs and how well each model does.

=== "Several"

    ```bash
    lumen serve penguins.csv --flowdash \
      --agent-model openai:gpt-6-luna=Luna \
      --agent-model ollama:gpt-oss:20b=Local
    ```

    People pick the model below the chat's input. Without `--agent-model` the app serves dashboards and the data views without an agent.

The data arguments take files, folders, URLs and connection strings:

=== "Files"

    ```bash
    lumen serve sales.csv orders.parquet --flowdash
    lumen serve data/ --flowdash  # every CSV, Parquet and JSON file in a folder
    ```

    The files go into one DuckDB source, and each file is a table named after it.

=== "DuckDB or SQLite"

    ```bash
    lumen serve warehouse.db --flowdash          # detects DuckDB or SQLite
    lumen serve duckdb:///warehouse.db --flowdash
    ```

=== "PostgreSQL and SQLAlchemy"

    ```bash
    pip install sqlalchemy psycopg2-binary
    lumen serve postgresql://user:pass@localhost:5432/shop --flowdash
    ```

    Any database SQLAlchemy supports, such as MySQL, Oracle or SQL Server.

=== "Snowflake and BigQuery"

    An admin connects them under **Admin, Sources**, with the credentials stored encrypted. From Python, pass the source to `build_routes`:

    ```python
    import panel as pn
    from lumen.flowdash.app import build_routes
    from lumen.sources.snowflake import SnowflakeSource

    source = SnowflakeSource(account="...", database="...", authenticator="externalbrowser")
    pn.serve(build_routes([source], agent_model="openai:gpt-6-luna"))
    ```

    See [Data sources](configuration/sources.md) for every source and its options.

## Who it's for

<div class="grid cards" markdown>

-   **Analysts**

    Ask questions, check the SQL and keep the answers that matter on a dashboard or in a report. Start with the [FlowDash app](configuration/flowdash.md).

-   **Data teams**

    Connect the [sources](configuration/sources.md), define [metrics](configuration/flowdash.md#metrics) once and choose which tables the assistant may read.

-   **Developers**

    Write [analyses](configuration/analyses.md) in Python and embed the app in your own with [`build_routes`](configuration/flowdash.md#in-your-own-app).

-   **Notebook users**

    Ask from a notebook and get code that rebuilds the result without an LLM: [Lumen in notebooks](getting_started/lumen_in_notebooks.md).

</div>

## More

<div class="grid cards" markdown>

-   :material-graph-outline: **[FlowDash](https://panel-extensions.github.io/panel-flowdash/)**

    The UI underneath: a [Panel](https://panel.holoviz.org) framework and app for dashboards, reports and Explore, whose components are plain Python with typed ports.

-   :fontawesome-brands-github: **[GitHub](https://github.com/holoviz/lumen)**

    Source, issues and [release notes](releases.md). Ask questions on the [HoloViz Discourse](https://discourse.holoviz.org/c/lumen/) or [Discord](https://discord.com/invite/rb6gPXbdAr), and read the [contributing guide](contributing.md).

</div>
