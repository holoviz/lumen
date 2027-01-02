# Lumen <img src="https://raw.githubusercontent.com/holoviz/lumen/main/docs/assets/logo.png" width="40" alt="">

[![CI](https://img.shields.io/github/actions/workflow/status/holoviz/lumen/test.yaml?style=flat-square&branch=branch_2.0&label=tests)](https://github.com/holoviz/lumen/actions/workflows/test.yaml)
[![pypi-version](https://img.shields.io/pypi/v/lumen.svg?logo=pypi&logoColor=white&style=flat-square)](https://pypi.org/project/lumen)
[![conda-forge](https://img.shields.io/conda/vn/conda-forge/lumen?logo=conda-forge&logoColor=white&style=flat-square)](https://anaconda.org/conda-forge/lumen)
[![docs](https://img.shields.io/badge/docs-lumen.holoviz.org-1976D2?style=flat-square)](https://lumen.holoviz.org/en/docs/latest/)
[![license](https://img.shields.io/badge/license-BSD--3-blue?style=flat-square)](LICENSE)
[![discourse](https://img.shields.io/badge/discourse-lumen-orange?style=flat-square)](https://discourse.holoviz.org/c/lumen/)

**Ask questions about your data in plain words, check the SQL behind each answer, and turn the answers into dashboards and reports.**

Lumen is the data and AI layer for [FlowDash](https://github.com/panel-extensions/panel-flowdash). It connects to your sources, runs SQL where the data lives and works with the LLM you choose. `lumen serve` opens Explore over your data: answers come back as charts and tables, and you can add them to a dashboard or a report.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/holoviz/lumen/f48c57738cac86f3cdde10e0c228b7214b0e29fb/docs/assets/images/lumen-explore-dark.webp">
  <img alt="Explore answering 'Which states added the most wind capacity since 2010?' with a bar chart of the top 10 states, with Chart, Data and SQL tabs and an Add to button" src="https://raw.githubusercontent.com/holoviz/lumen/f48c57738cac86f3cdde10e0c228b7214b0e29fb/docs/assets/images/lumen-explore-light.webp">
</picture>

## Why Lumen

- **Answers you can check.** Each answer shows its chart or table, the rows behind it, the SQL it ran and the steps the agent took.
- **From answers to dashboards.** Add an answer to a dashboard or a report, or make one from a whole chat. A dashboard is a graph of Lumen nodes you can open and edit on the canvas.
- **Your data stays where it is.** DuckDB, Snowflake, BigQuery, PostgreSQL and other SQLAlchemy databases, or plain CSV and Parquet files. Filters and aggregations run in the source's own engine.
- **Your model.** Any model pydantic-ai supports: OpenAI, Anthropic, OpenRouter, or a local model through Ollama. Without a model you still get dashboards and the data views.
- **Open and inspectable.** Metrics are named queries in a YAML file, checked when the app starts. Analyses are plain Python, and the agent's evaluation suites replay recorded sessions.

## Install

```bash
pip install lumen
```

Lumen needs Python 3.12 or newer. Lumen 2.0, which this README describes, is not released yet and needs an unreleased FlowDash. Until both are out, run it from a clone of the `branch_2.0` branch with [pixi](https://pixi.sh), which installs FlowDash from its main branch:

```bash
git clone -b branch_2.0 https://github.com/holoviz/lumen
cd lumen
pixi run -e test-314 install
pixi run -e test-314 lumen serve ...  # the quickstart command below
```

## Quickstart

Serve a CSV file with an OpenAI model and open the browser:

```bash
export OPENAI_API_KEY=sk-...
lumen serve https://datasets.holoviz.org/penguins/v1/penguins.csv \
  --agent-model openai:gpt-6-luna --show
```

Pass files, folders, URLs or connection strings such as `postgresql://user:pass@host/db`. Repeat `--agent-model` to offer several models, e.g. `anthropic:claude-sonnet-5-5` (with the `anthropic` package installed) or `ollama:gpt-oss:20b` for a model on your own machine.

From Python, `build_routes` gives the same app for `panel.serve`:

```python
import panel as pn
from lumen.flowdash.app import build_routes

pn.serve(build_routes(["penguins.csv"], agent_model="openai:gpt-6-luna"))
```

You can also [ask from a notebook](https://github.com/holoviz/lumen/blob/branch_2.0/docs/get-started/notebook.md). The same FlowDash agent uses a pydantic-ai model and records its tool calls in the answer:

```python
import lumen

source = lumen.read("penguins.csv")
answer = source.ask("Which species is heaviest on average?", llm="openai:gpt-6-luna")
print(answer.sql)
answer
```

## A closer look

<table>
  <tr>
    <td width="50%"><img alt="A dashboard made from four answers: turbine count and capacity KPIs, two bar charts and a table of the largest projects" src="https://raw.githubusercontent.com/holoviz/lumen/f48c57738cac86f3cdde10e0c228b7214b0e29fb/docs/assets/images/lumen-dashboard-light.webp"><br><b>Dashboards</b> made from answers in a chat.</td>
    <td width="50%"><img alt="The same dashboard in edit mode: a graph of Lumen Source, SQL, Vega-Lite, Aggregate and KPI nodes" src="https://raw.githubusercontent.com/holoviz/lumen/f48c57738cac86f3cdde10e0c228b7214b0e29fb/docs/assets/images/lumen-editor-light.webp"><br><b>Edit</b> the graph of Lumen nodes behind each dashboard.</td>
  </tr>
  <tr>
    <td width="50%"><img alt="The Data section listing two metrics from flowdash.yaml with their measures, dimensions, parameters and a Valid check" src="https://raw.githubusercontent.com/holoviz/lumen/f48c57738cac86f3cdde10e0c228b7214b0e29fb/docs/assets/images/lumen-data-light.webp"><br><b>Data</b>: sources, tables and the metrics everyone shares.</td>
    <td width="50%"><img alt="The Ask home page with a question box, a wind_turbines data chip, suggested questions and a Your data card" src="https://raw.githubusercontent.com/holoviz/lumen/f48c57738cac86f3cdde10e0c228b7214b0e29fb/docs/assets/images/lumen-home-light.webp"><br><b>Ask</b> from the home page, with questions suggested from your tables.</td>
  </tr>
</table>

## Learn more

- [Documentation](https://lumen.holoviz.org/en/docs/latest/) and the [examples](https://lumen.holoviz.org/en/docs/latest/examples/)
- [Command line](https://github.com/holoviz/lumen/blob/branch_2.0/docs/reference/cli.md) and [Lumen nodes](https://github.com/holoviz/lumen/blob/branch_2.0/docs/reference/nodes.md): `lumen serve` and `lumen run` options, and the nodes dashboards are built from
- [Run on local models](https://github.com/holoviz/lumen/blob/branch_2.0/docs/how-to/models/local-models.md) through Ollama
- Questions and ideas on [Discourse](https://discourse.holoviz.org/c/lumen/) and [Discord](https://discord.com/invite/rb6gPXbdAr)

[FlowDash](https://github.com/panel-extensions/panel-flowdash) is the UI underneath: a [Panel](https://panel.holoviz.org) framework and app for dashboards, reports and Explore, whose components are plain Python with typed ports.

## Contributing

Contributions are welcome. Clone the repository and run the tests with [pixi](https://pixi.sh):

```bash
git clone https://github.com/holoviz/lumen
cd lumen
pixi run -e test-314 test-unit
```

The [contributing guide](https://lumen.holoviz.org/en/docs/latest/contributing/) covers the development setup. Lumen is BSD-3 licensed and part of the [HoloViz](https://holoviz.org) ecosystem.
