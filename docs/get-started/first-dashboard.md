# Your first answer and dashboard

<div class="lumen-meta" markdown>
<span class="lumen-chip lumen-chip--primary">:material-clock-outline: 15 minutes</span>
<span class="lumen-chip">:material-key-outline: Needs a model API key</span>
<span class="lumen-chip">:material-account-outline: Analyst · Builder</span>
</div>

<p class="lead">You will serve the NYC flight operations example, ask it a question, check how the answer was found and keep it on a dashboard. Along the way you will see the graph of Lumen nodes behind every tile.</p>

<figure class="lumen-figure" markdown>
![The Airport operations dashboard showing four headline KPI cards, an on-time rate line chart by month, scheduled departures by airport and mean departure delay by hour](../assets/images/get-started/nyc-dashboard-light.webp#only-light){ .lumen-shot }
![The Airport operations dashboard showing four headline KPI cards, an on-time rate line chart by month, scheduled departures by airport and mean departure delay by hour](../assets/images/get-started/nyc-dashboard-dark.webp#only-dark){ .lumen-shot }
<figcaption>What you will have at the end: the Airport operations dashboard over every New York departure of 2013.</figcaption>
</figure>

## Serve the example { .step }

The example ships with Lumen's repository under [`examples/flowdash/nyc_flights`](https://github.com/holoviz/lumen/tree/branch_2.0/examples/flowdash/nyc_flights): 336,776 departures as Parquet files in `data/flights/` and 26,115 hourly weather observations in `data/weather.db` (SQLite).

Import its three starter dashboards into `dashboards.db` once, then serve both sources with the project file and a model for the assistant:

```bash
cd examples/flowdash/nyc_flights
python seed.py   # imports dashboards/*.yaml into dashboards.db
export OPENROUTER_API_KEY="sk-or-..."
lumen serve data/flights data/weather.db --project flowdash.yaml \
  --basic-auth demo_users.json \
  --cookie-secret "$(python -c 'import secrets; print(secrets.token_urlsafe(32))')" \
  --agent-model openrouter:openai/gpt-6-luna --show
```

Sign in as `ana` with password `ana-demo` (the throwaway analyst account from `demo_users.json`) so you can see both sources and edit dashboards. If `PANEL_COOKIE_SECRET` is already set in your shell, omit `--cookie-secret`. On Windows, `lumen serve` names the weather source after its full path, so *Weather and fleet* cannot find it; run `python serve.py` instead.

<figure class="lumen-figure" markdown>
![The NYC Flight Operations Ask home page showing flights and weather data chips, suggested questions and Your data](../assets/images/get-started/nyc-home-light.webp#only-light){ .lumen-shot }
![The NYC Flight Operations Ask home page showing flights and weather data chips, suggested questions and Your data](../assets/images/get-started/nyc-home-dark.webp#only-dark){ .lumen-shot }
<figcaption>Home lists the served sources, suggested questions drawn from your tables and recent chats.</figcaption>
</figure>

## Ask a question { .step }

On **Home**, type a question the way you would ask a colleague. The assistant picks the tables, prefers a shared metric when one fits and writes SQL when none does.

```text
Which airline had the worst on-time departure rate at LaGuardia in July 2013,
and how does that compare with its rate across the whole year?
```

Lumen opens a chat, runs its queries in DuckDB and returns an answer card with its own **Data** and **SQL** tabs.

<figure class="lumen-figure" markdown>
![The chat answer card showing Frontier Airlines Inc. (F9) with a 0.448 July on-time rate over 58 flights versus 0.718 over 685 annual flights, with Data and SQL tabs and an Add to button](../assets/images/get-started/nyc-answer-light.webp#only-light){ .lumen-shot }
![The chat answer card showing Frontier Airlines Inc. (F9) with a 0.448 July on-time rate over 58 flights versus 0.718 over 685 annual flights, with Data and SQL tabs and an Add to button](../assets/images/get-started/nyc-answer-dark.webp#only-dark){ .lumen-shot }
<figcaption>The answer is a table with its own Data and SQL tabs, kept as a chat you can reopen under Chats.</figcaption>
</figure>

## Check how it was answered { .step }

Open the step summary above the answer. Each line shows what the assistant did (checking metrics, inspecting tables, running SQL), how long it took and whether any query had to be retried before producing the card.

<figure class="lumen-figure" markdown>
![Expanded steps above the answer card listing each tool call, its timing, the SQL query and links to Show model calls and Open the trace](../assets/images/get-started/nyc-steps-light.webp#only-light){ .lumen-shot }
![Expanded steps above the answer card listing each tool call, its timing, the SQL query and links to Show model calls and Open the trace](../assets/images/get-started/nyc-steps-dark.webp#only-dark){ .lumen-shot }
<figcaption>Expand the steps to inspect every tool call, timing and SQL statement behind the numbers.</figcaption>
</figure>

!!! tip "Read the SQL, not just the sentence"
    Switch the answer card from **Data** to **SQL** to inspect the exact query that ran. If a filter or grouping is off, choose **Refine** to send a correction while keeping both answers in the chat.

## Add it to a dashboard { .step }

Select **Add to…** on the answer card and pick **Airport operations** (or choose **Make a dashboard** in the top bar to turn an entire chat into a new dashboard). The new tile runs the same query, so the dashboard's filter bar and airport picker narrow it alongside every other tile.

Open **Dashboards > Airport operations** to see your tile next to the seeded KPIs, monthly on-time trend, airport bar chart and delay-by-hour chart.

## Open the graph behind it { .step }

Select **Edit** in the top bar, then switch to **Dataflow**. Every dashboard is a graph of typed nodes: Lumen sources, shared metrics, SQL queries, filters and FlowDash views. Edges between Lumen nodes carry queries (pipelines), not copied rows, so filters and aggregations run in DuckDB or SQLite.

<figure class="lumen-figure" markdown>
![The Airport operations dataflow graph in the editor showing 20 components and 18 connections grouped into Headline numbers, Airports and hours and Where the flights go](../assets/images/get-started/nyc-graph-light.webp#only-light){ .lumen-shot }
![The Airport operations dataflow graph in the editor showing 20 components and 18 connections grouped into Headline numbers, Airports and hours and Where the flights go](../assets/images/get-started/nyc-graph-dark.webp#only-dark){ .lumen-shot }
<figcaption>Airport operations in the editor: 20 components and 18 connections, grouped into headline numbers, airports and hours, and where the flights go.</figcaption>
</figure>

Press **Done** when you finish exploring to return to the live dashboard view.

!!! flowdash "In FlowDash's docs"
    The canvas editor, layout grid, filter bar and Explore drawer are FlowDash's. See [Wire the Dataflow](https://panel-extensions.github.io/panel-flowdash/how-to/wire-dataflow/), [Layout & Sizing](https://panel-extensions.github.io/panel-flowdash/how-to/layout-and-sizing/), [Filter Dashboards](https://panel-extensions.github.io/panel-flowdash/how-to/filter-dashboards/) and [The Agent and Its Limits](https://panel-extensions.github.io/panel-flowdash/concepts/agent/).
