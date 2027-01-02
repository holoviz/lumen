# Write a report with live numbers

<div class="lumen-meta" markdown>
<span class="lumen-chip">:material-account-outline: Builder · Admin</span>
<span class="lumen-chip">:material-file-document-outline: dashboard YAML · flowdash.yaml</span>
</div>

<p class="lead">A report is a dashboard read as a document: headings and prose around its charts and tables. Fill the prose from Lumen's SQL and metric nodes so the numbers follow the data, then export it or send it on a schedule.</p>

!!! info "Before you start"
    Run the NYC flights example from [Your first answer and dashboard](../../get-started/first-dashboard.md) and sign in as `ana` (password `ana-demo`), its admin. The report below reads its `departures` metric and `flights` source.

    ```bash
    cd examples/flowdash/nyc_flights
    python seed.py
    lumen serve data/flights data/weather.db --project flowdash.yaml \
      --basic-auth demo_users.json --cookie-secret "$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
    ```

## Write the report

A report's text blocks hold `{{ node.port }}` placeholders that show the current value of a node's output. Point them at the `result` of a **Lumen SQL** or **Lumen Metric** node:

- `{{ late.result }}` shows the number when the result is one row of one number, such as `SELECT COUNT(*) ...`.
- `{{ totals.result.flights }}` shows one column of a result of one row, such as a metric without dimensions.
- `{{#each by_origin.result}} ... {{/each}}` repeats its text for each row, with `{{ .origin }}` for a column. Add `limit=5` after the output to stop after five rows.
- A format spec after a colon formats a number: `{{ totals.result.on_time_rate:.1% }}` shows `78.5%`.

A table node's `pipeline` gives the table's raw rows, and `{{ node.pipeline }}` on its own prints `Pipeline` rather than a number. Add a SQL node or a metric node for each total, share or ranking the prose needs. Save this dashboard as `departures-brief.yaml`:

```yaml title="departures-brief.yaml"
flowdash: 1
title: Departures in brief
nodes:
  flights:
    component: Lumen/source
    config: {ref: flights}
  totals:
    component: Lumen/metric
    config: {metric: departures, measures: [flights, on_time_rate]}
  late:
    component: Lumen/sql
    config:
      table: late
      sql: SELECT COUNT(*) AS late FROM flights WHERE dep_delay > 60
  by_origin:
    component: Lumen/metric
    config: {metric: departures, measures: [flights, on_time_rate], dimensions: [origin], order_by: [origin]}
  origin_chart:
    component: Views/VegaLite
    config:
      spec:
        title: On-time departures by airport
        mark: {type: bar, tooltip: true}
        encoding:
          x: {field: origin, type: nominal, title: Airport}
          y: {field: on_time_rate, type: quantitative, title: On time, axis: {format: "%"}}
edges:
  - {from: flights.source, to: late.source}
  - {from: by_origin.result, to: origin_chart.data}
report:
  title: Departures in brief
  blocks:
    - heading: Summary
    - text: |
        New York's three airports scheduled {{ totals.result.flights:,.0f }} departures in 2013
        and {{ totals.result.on_time_rate:.1% }} of them left within 15 minutes of schedule.
        {{ late.result:,.0f }} left more than an hour late.
    - node: origin_chart
    - text: |
        {{#each by_origin.result}}
        - **{{ .origin }}**: {{ .flights:,.0f }} departures, {{ .on_time_rate:.1% }} on time
        {{/each}}
```

Open **Dashboards**, choose **Import a file** under the arrow beside **New dashboard** and pick the file. Then choose **More actions**, **Create report from this dashboard** and **Create report**. The report, *Departures in brief report*, opens under **Reports** with the `report:` blocks as its text and its own copy of the dashboard's nodes, so later changes to one don't change the other:

<figure class="lumen-figure" markdown>
![Report view of Departures in brief report with a Summary heading, prose whose numbers 336,776, 78.5% and 26,581 are highlighted as live values, and the on-time departures by airport chart below](../../assets/images/dashboards/report-view-light.webp#only-light){ .lumen-shot }
![Report view of Departures in brief report with a Summary heading, prose whose numbers 336,776, 78.5% and 26,581 are highlighted as live values, and the on-time departures by airport chart below](../../assets/images/dashboards/report-view-dark.webp#only-dark){ .lumen-shot }
<figcaption>The highlighted numbers are live: they come from the <code>totals</code> and <code>late</code> nodes and change when the data does.</figcaption>
</figure>

In the Report view, the **+** between blocks inserts a **Heading**, **Text**, a **Node** (a chart, table, map or KPI as its tile shows it) or a **Group**, and the handle beside each block moves it. A dashboard without a `report:` section starts from its groups and tiles. Every block type and key is in FlowDash's [dashboard YAML reference](https://panel-extensions.github.io/panel-flowdash/reference/dashboard-yaml/#report).

With an [agent model](../models/providers.md), **Ask** between blocks writes text and places nodes at that position. Lumen tells the agent what each chart, table and map shows and which definition is behind each metric node, and to cite numbers from a SQL or metric result of one number.

## Export it

**Export** in the Report view saves the report as a web page (HTML), PDF, Word, Markdown or a Jupyter notebook, with the values as they are at that moment and the filters and control values they depend on at the top. Charts become images, and tables show their first 50 rows. Lumen installs what HTML, Markdown and notebooks need. Word needs `python-docx`, and PDF needs WeasyPrint or Playwright with Chromium. FlowDash's extras install both:

```bash
pip install "panel-flowdash[export,pdf]"
```

## Send it on a schedule

Schedules send a dashboard or report by email or webhook, or when a value crosses a threshold. Set up a channel by adding a `delivery:` section to the example's `flowdash.yaml`, next to its `permissions:` and `metrics:`. A webhook's URL must come from an environment variable whose name starts with `FLOWDASH_WEBHOOK_`:

```yaml title="flowdash.yaml"
delivery:
  base_url: https://flights.example.com
  webhooks:
    ops: {url: '${FLOWDASH_WEBHOOK_OPS}'}
```

```bash
export FLOWDASH_WEBHOOK_OPS=https://hooks.example.com/reports
```

Restart the app with the variable set, open **Admin**, **Schedules** and choose **New schedule**. Pick the report, how often and when, **Webhook ops** under **Send by**, and optionally an HTML, PDF, Word or Markdown attachment. The send button on its row sends it now:

<figure class="lumen-figure" markdown>
![Admin Schedules page listing a weekly schedule for Departures in brief report sent to Webhook ops, with its delivery history showing one delivery sent now by ana](../../assets/images/dashboards/report-schedules-light.webp#only-light){ .lumen-shot }
![Admin Schedules page listing a weekly schedule for Departures in brief report sent to Webhook ops, with its delivery history showing one delivery sent now by ana](../../assets/images/dashboards/report-schedules-dark.webp#only-dark){ .lumen-shot }
<figcaption>Each run computes the report afresh from the data and records the delivery in the history below.</figcaption>
</figure>

The webhook receives one JSON post with the report as Markdown and a link to it, rendered as the schedule's owner. Email is rendered for each recipient with their own rights: someone who may not open the report gets nothing, and nodes they may not use are left out of their copy. An **Alert on a value** schedule sends only when a node's output crosses a threshold.

`lumen serve` starts running schedules when the first person opens the app after the server starts. After a restart, open the app once so no run is missed.

## See also

- [Define shared metrics](../data/metrics.md): the metrics a report's numbers come from.
- [Control who sees which data](../share/access-rules.md): the rules each recipient's copy follows.
- [Plot hundreds of millions of points](large-point-maps.md): a map and counts to describe in a report.

!!! flowdash "In FlowDash's docs"
    Report blocks, placeholders, exports and schedules are covered in FlowDash's docs. See the [dashboard YAML reference](https://panel-extensions.github.io/panel-flowdash/reference/dashboard-yaml/#report), [Schedule Reports and Alerts](https://panel-extensions.github.io/panel-flowdash/how-to/schedule-reports/) and [Enable the Agent](https://panel-extensions.github.io/panel-flowdash/how-to/enable-the-agent/#report).
