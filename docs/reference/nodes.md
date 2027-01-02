# Lumen nodes

<div class="lumen-meta" markdown>
<span class="lumen-chip">:material-book-outline: Reference</span>
<span class="lumen-chip">:material-account-outline: Builder · Admin</span>
</div>

<p class="lead">The FlowDash components Lumen adds to the app that <code>lumen serve</code> opens: their ports and config, how they query the source, and the checks every config passes.</p>

A FlowDash dashboard is a graph of nodes. Lumen's nodes read your sources and pass pipelines, descriptions of queries, along their edges, so the work happens in the source's engine. [Queries run where the data lives](../concepts/queries.md) explains the model; this page lists the nodes and what they accept.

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
| Lumen Aggregate (`Lumen/aggregate`) | `pipeline` | `by`, `columns`, `method` | `result` |
| Lumen Sort (`Lumen/sort`) | `pipeline` | `by`, `descending`, `limit` | `result` |
| Lumen Select (`Lumen/select`) | `pipeline` | `columns` | `result` |
| Lumen Derived column (`Lumen/derive`) | `pipeline` | `column`, `expression` | `result` |
| Lumen Analysis (`Lumen/analysis`) | `pipeline` | `analysis`, `params` | `result`, `object`, `view` |

A source or table node names a source by its `ref`; [Serve files and folders](../how-to/data/files-and-folders.md#how-sources-and-tables-are-named) says how `lumen serve` names them. A table node with a source wired to its `source` input reads that source instead of its `ref`. Metric and parameter nodes read the project file's [metrics](../how-to/data/metrics.md), and analysis nodes run an [analysis](../how-to/extend/analyses.md) the app was given.

The aggregate, sort, select and derived column nodes each add one step to their input's query. Aggregate groups by `by` and aggregates `columns` with one `method` (`count`, `sum`, `mean`, `min` or `max`); without `by` it gives one row, and a count without `columns` counts rows. Sort orders by `by`, from the highest value with `descending`, and `limit` keeps the first rows. Select keeps `columns` in the order given. A derived column adds `column`, or replaces the column of that name, with a SQL `expression` over the row, such as `"amount" / 1000`, in the source's dialect.

Charts, tables, maps and grids are FlowDash's own views (`Views/VegaLite`, `Views/Table`, `Views/DeckGL`, `Views/Grid`), which take any node's output on their `data` input; Lumen adds its chart design to theirs. `lumen serve` rewrites the dashboards, reports and chats its store saved with Lumen's former views (`Lumen/view`, `Lumen/table_view`, `Lumen/deckgl`) to the built-in views when it starts, with their `pipeline` input as `data`, and `lumen run` does the same for a dashboard file it loads.

## Previews

A source node's preview lists its tables with their row and column counts and column names. Reading a table's schema counts its rows, so in the app a background worker reads each schema the source has not stored yet, for at most 20 tables, and the preview fills in when they are there. A schema read this way is remembered for two minutes. Headless use and agent tools see only what is already known and never query for it.

Selecting a source node shows its spec as YAML, read only, in the code panel under the canvas. The spec is redacted by allowlist: it keeps its structure and shows only values known to be safe, such as `type`, `port`, `schema`, table names, locations rebuilt from their scheme, host, port and path (user info and query dropped), and SQL as written with every string literal hidden unless it is a file or URL and every `SET`, `PRAGMA` or `CREATE SECRET` statement reduced to its keyword. Everything else, any shown word that looks like a token, and anything matching an environment variable's value reads `***`. This errs on hiding too much, but treat it as a safeguard rather than a guarantee, and keep credentials in environment variables or secret stores rather than in source specs.

## What an output carries

Edges between Lumen nodes carry a Lumen pipeline rather than a table of rows. A table node fetches nothing by itself. A filter node fed by a widget, say a Select on `species`, adds `WHERE "species" = 'Adelie'` and the row limit to the query the source runs, rather than Lumen filtering all rows after fetching them. A filter's value can be a single value, a list (from a MultiChoice) or a `(start, end)` range; an empty value keeps every row.

Rows are fetched where they are needed: by a **Lumen Data** node, which outputs a DataFrame for any FlowDash component that takes one, by a chart, or by a node's own preview when it is shown. Every query is capped at 100,000 rows; a table or SQL node's `limit` can lower that. A map that must draw every row of a larger table reads it another way, see [Plot hundreds of millions of points](../how-to/dashboards/large-point-maps.md). A map that must draw every row of a larger table reads it another way, see [Plot hundreds of millions of points](../how-to/dashboards/large-point-maps.md).

A SQL or metric node's `result` is converted to what each input it feeds takes: a Lumen node gets the query as a pipeline, a component that takes a DataFrame gets its rows, one that takes a number, such as a KPI, gets the value of a result of one row of one number, and another SQL node's `source` gets the source plus the result as one more table. The node's output panel shows the result, with one line per connected input saying what it gets, e.g. *kpi gets 42*. Dashboards saved with a SQL node's former outputs `pipeline`, `data` and `value` still load: their edges are read from `result`, converted to the form the old output had.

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

The dashboard filter bar's filters reach the Lumen charts, tables and SQL results a dashboard shows, matched by column name, with no wiring. Each node adds the filters to the query of what it shows, as a filter node would: `WHERE "state" IN ('TX', 'OK')` or `"amount" BETWEEN ...`, with values written as quoted literals of the source's dialect. Only what the node shows is filtered; its outputs keep every row, so nodes downstream are not filtered twice. A select filter offers the column's distinct values, at most 1000, which the source computes with `SELECT DISTINCT` rather than by fetching rows, and a range filter its minimum and maximum. A chart fed by an aggregate without the column, say totals by category under a filter on state, is left unfiltered and says *Not filtered by State*, and a view can opt out of a filter in its **Tile** settings.

## Checks

Each node's config is checked before it is applied, whether it is typed in the editor's inspector or code panel, or set by an agent, and again when a dashboard is validated. A change that fails is refused and the node keeps its last config. Source and table nodes may only name a source the app provides, table nodes a table of their source, filter and transform nodes columns of their input, and charts only columns of their input, with no data or URLs of their own.

SQL nodes accept one read-only `SELECT` or `WITH` query, checked in steps:

- Before a source is connected, the query must parse in the dialect of one of the app's sources and be read-only.
- Once a source is connected, it may only read the source's own tables.
- On DuckDB, Snowflake and SQLite through Python's standard driver, which can stop a running statement, the engine then binds the query with `LIMIT 0`, so a misspelled column is refused without running the query. If the engine does not answer within 3 seconds the change is applied with the warning "Could not verify the query", and the node reports any error when it runs the query.
- Other sources are never asked, since a slow check could not be stopped. There the query's columns are compared with the table schemas Lumen already read, when it has them, ignoring case, so a column is only refused when no column of that name exists.

A query placed before its source is connected is checked against the source when the node runs; the node reports what the engine refused, and validating the dashboard lists it.

## In your own app

The nodes are a FlowDash component library. To offer them in a `flowdash serve` project, or to serve Lumen's routes from your own Panel app, see [Add your own components](../how-to/extend/components.md) and [Embed Lumen in your app](../how-to/extend/embed.md).

!!! flowdash "In FlowDash's docs"
    Wiring nodes, configuring them and the dashboard file they are saved in are covered in FlowDash's docs. See [Wire the Dataflow](https://panel-extensions.github.io/panel-flowdash/how-to/wire-dataflow/), [Configure Nodes](https://panel-extensions.github.io/panel-flowdash/how-to/configure-nodes/) and [Dashboard YAML Format](https://panel-extensions.github.io/panel-flowdash/reference/dashboard-yaml/).
