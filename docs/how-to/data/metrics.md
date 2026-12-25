# Define shared metrics

<div class="lumen-meta" markdown>
<span class="lumen-chip">:material-account-outline: Builder · Admin</span>
<span class="lumen-chip">:material-file-document-outline: flowdash.yaml</span>
</div>

<p class="lead">A metric is a named, described query over one of your sources. Define it once in <code>flowdash.yaml</code> and every dashboard and the assistant use the same numbers.</p>

!!! info "Before you start"
    You serve a source with `lumen serve` and have a `flowdash.yaml` next to it, or pass one with `--project`.

## Add a metric

A metric takes either the **structured form** (a `table`, `measures`, `dimensions` and optional `parameters`, so a **Lumen Metric** node can pick any combination of measures, dimensions and time grains) or the **SQL form** (one read-only `sql` query with `:name` parameter placeholders for rankings, windows and joins).

=== "Measures and dimensions"

    ```yaml title="flowdash.yaml"
    metrics:
      departures:
        description: Departures from New York's three airports in 2013, and how late they left.
        source: flights                  # the source's ref
        table: flights
        measures:
          flights: {expr: "COUNT(*)", format: ",d", description: Scheduled departures}
          avg_dep_delay: {expr: "AVG(dep_delay)", format: ".1f", description: Mean departure delay in minutes}
          on_time_rate:
            expr: "AVG(CASE WHEN dep_delay IS NULL THEN NULL WHEN dep_delay <= 15 THEN 1.0 ELSE 0.0 END)"
            format: ".1%"
            description: Share leaving within 15 minutes of schedule
        dimensions:
          origin: {column: origin, description: New York departure airport}
          carrier: {column: carrier, description: Two-letter airline code}
          date: {column: flight_date, type: time, grains: [year, quarter, month, week, day]}
        parameters:
          min_distance: {type: integer, default: 0, bounds: [0, 5000], column: distance, op: ">="}
          limit: {type: integer, default: 500, bounds: [1, 5000]}
    ```

=== "SQL metric"

    ```yaml title="flowdash.yaml"
    metrics:
      busiest_routes:
        description: Destinations ranked by departures from New York.
        source: flights
        sql: |
          SELECT f.dest, COALESCE(ap.name, f.dest) AS airport,
                 COUNT(*) AS flights,
                 AVG(f.arr_delay) AS avg_arr_delay
          FROM flights AS f
          LEFT JOIN airports AS ap ON f.dest = ap.faa
          WHERE f.origin IN (:origins)
          GROUP BY f.dest, ap.name
          ORDER BY flights DESC
          LIMIT :n
        parameters:
          origins: {type: "list[string]", default: [EWR, JFK, LGA], options: [EWR, JFK, LGA]}
          n: {type: integer, default: 25, bounds: [1, 105]}
        access: {allow_groups: [analysts]}  # optional
    ```

Key fields and rules:

- **`measures`:** Each measure maps a name to an aggregate SQL string (such as `"COUNT(*)"`) or `{expr, format, description}`. `format` is a [d3-format](https://d3js.org/d3-format) string carried in the pipeline schema.
- **`dimensions`:** Each dimension names a `column` or SQL `expr`, plus optional `description` and `format`. A time dimension sets `type: time` and lists allowed `grains` from `year`, `quarter`, `month`, `week`, `day` and `hour`.
- **`parameters`:** Supported types are `string`, `number`, `integer`, `boolean`, `date`, `datetime`, `list[<type>]` and `range[<type>]`, with optional `default`, `required`, `bounds`, `options`, `description`, and (in structured metrics) `column` and `op` (`=`, `!=`, `>`, `>=`, `<`, `<=`, `in`, `between`). In structured metrics, `limit` and `order_by` (columns, prefixed with `-` for descending) are also parameters you can declare with defaults and bounds. In SQL metrics, every `:name` placeholder needs a `default` or `required: true`.
- **Type safety and empty values:** Values are coerced to the declared type, checked against `bounds` and `options`, and compiled as SQL literals (never interpolated as raw text). `None` falls back to the parameter's `default`. An empty list filters nothing: in a SQL metric, its `IN` or `NOT IN` condition is dropped only when ANDed directly into the `WHERE` or `HAVING` of an outer `SELECT` (or `UNION` branch); anywhere else (under `OR`, in a subquery, CTE, `NOT EXISTS`, join or aggregate `FILTER`), an empty list is refused.

!!! note "Bounds and options are validation, not access control"
    `bounds` and `options` check what a dashboard or widget asks for. Anyone who can edit a dashboard can also write SQL against the same source, so use `access:` rules on metrics, sources or tables to restrict who can read sensitive data.

## Restart and read the check

Lumen checks every metric against its source when the app starts: column names, the query with its default parameters and every declared time grain. A problem reports the exact file, line, column and suggestion, and leaves only the broken metric out:

```text
flowdash.yaml:14:7: Metric 'departures' is left out: Unknown column 'originn' in dimension 'origin'. Did you mean 'origin'?
```

A metric whose `source` is not served by the app is left out with a warning.

Open **Data > Metrics** (`/data/metrics`) to inspect every metric's measures, dimensions, parameters, `Valid` check and how many dashboards use it. Admins can also add, edit, preview and delete metrics directly from **Data > Metrics**, or promote an existing KPI, SQL or aggregate node in the dashboard editor using **Save as metric…** in the node's menu.

<figure class="lumen-figure" markdown>
![Data Metrics view listing defined metrics with their source, measures, dimensions, parameters, Valid badge and dashboard usage](../../assets/images/connect-data/data-metrics-light.webp#only-light){ .lumen-shot }
![Data Metrics view listing defined metrics with their source, measures, dimensions, parameters, Valid badge and dashboard usage](../../assets/images/connect-data/data-metrics-dark.webp#only-dark){ .lumen-shot }
<figcaption>Data &gt; Metrics lists each metric with its measures, dimensions, parameters, validation status and dashboard usage.</figcaption>
</figure>

!!! tip "The assistant prefers metrics"
    When a defined metric answers a question, the assistant places a **Lumen Metric** node instead of writing ad-hoc SQL, so chat answers match your dashboards.

## Wire parameters and filters in dashboards

A **Lumen Metric** node accepts parameter values either as a mapping in the inspector (for example, `{"min_distance": 500}` or `{"origin": ["JFK", "LGA"]}` to filter a column dimension by name) or from one or more **Lumen Parameter** nodes wired to its `parameters` input. Wire a slider, select or date widget into a **Lumen Parameter** node's `value` input and connect its `parameters` output to the metric.

How filters behave on metrics:

- **Pre-aggregation vs post-aggregation:** A filter on a source column filters rows before aggregation; a filter on a measure filters the aggregated result.
- **Time dimensions:** A date range on a `column` time dimension filters the rows' own timestamps (so a weekly series starting on a Wednesday includes rows from Wednesday onward), and global range filters span the rows' first and last timestamps. A single date, a list of dates, a chart brush, a time dimension defined by `expr`, or a range on a metric whose rows cannot be read apart from the aggregation (such as one over a table that takes parameters) selects whole buckets.
- **SQL metrics:** A filter on a column belonging to a table in the query's outer `FROM` or `JOIN` filters that table inside the query; tables inside subqueries or CTEs are left untouched so shares keep their denominator totals.

## See also

- [Use dbt Semantic Layer metrics](dbt-metrics.md): inherit metrics from dbt Cloud instead of writing them by hand.
- [Set up a project for your team](../../get-started/project-setup.md): full worked example of `flowdash.yaml` metrics and `check.py`.
- [Choose what the assistant may read](catalog.md): curate which tables the assistant sees alongside your metrics.

!!! flowdash "In FlowDash's docs"
    Project file sections, node configuration and dashboard filtering are covered in FlowDash's docs. See [Add a Project File Section](https://panel-extensions.github.io/panel-flowdash/how-to/project-sections/), [Configure Nodes](https://panel-extensions.github.io/panel-flowdash/how-to/configure-nodes/) and [Filter Dashboards](https://panel-extensions.github.io/panel-flowdash/how-to/filter-dashboards/).
