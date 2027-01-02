# Queries run where the data lives

<div class="lumen-meta" markdown>
<span class="lumen-chip">:material-lightbulb-outline: Concept</span>
<span class="lumen-chip">:material-account-outline: Analyst · Builder · Admin</span>
</div>

<p class="lead">Lumen turns a dashboard's nodes and the assistant's questions into queries that the source's own engine runs, fetches only the rows something shows, and puts a time limit on every query.</p>

A warehouse table can hold more rows than a Python process can hold in memory, and the engine that stores it is usually the fastest place to filter, join and aggregate it. So Lumen leaves the data where it is and sends the work there. This page explains what that means for dashboards, for the assistant and for the people running the app. For the nodes themselves, see [FlowDash app](../configuration/flowdash.md#nodes).

## A dashboard is one query per view

An edge between two Lumen nodes carries a pipeline, a description of a query, rather than a table of rows. A table node fetches nothing by itself. A filter node fed by a widget adds a `WHERE` clause, and an aggregate, sort, select or derive node adds its step to the same statement. On a table read from a SQL source, or on a SQL node's result, every step becomes part of the one query the source runs. Global filters from the dashboard's filter bar are added the same way, matched by column name.

A SQL node that reads another SQL node's result does not copy that result either. Lumen runs the second query as one statement on the original source, with the first written in as a CTE (`WITH paid_orders AS (...) SELECT ...`), so it works on every SQL source and counts every row of the first result, not only the rows its tile shows.

Where a step cannot be written into the source's query, for example on a custom source that does not speak SQL or on a pipeline chained to another pipeline, the same SQL runs in DuckDB on the fetched rows. A step means the same thing either way; only where it runs changes.

## When rows are fetched

Rows are fetched only where something needs them: a chart, a table view, a **Lumen Data** node that hands a DataFrame to a FlowDash component, a node's own preview (50 rows) when it is shown, or the assistant's query. A view fetches only the columns its spec reads.

Every dashboard query is capped at 100,000 rows, and the queries the assistant runs to check its work at 1,000. The cap protects the server and the browser from a query that accidentally returns a whole table; an app can raise it, a node's `limit` can lower it, and an aggregate below the cap still reads every row, since the cap is applied after the aggregation. Queries ask for one row past the cap, so a view can say that its result was cut.

Filter choices work the same way. A select filter offers a column's distinct values, which the source computes with `SELECT DISTINCT`, and a range filter asks for the minimum and maximum.

## Large point maps

A point map needs every row, not an aggregate of them. A map with FlowDash's `DatashaderLayer` loads the point columns it draws into the server's memory once, past the map view's own 50,000-row limit, and aggregates them into pixels. Fed from a Lumen node it still gets at most the node's row cap; a relation the app shares with FlowDash has no cap. Up to 16 MiB of coordinates and category codes go to the browser, which aggregates them on the GPU with WebGPU, or in WebAssembly otherwise; above that, only the pixel aggregates travel. Brushing the map filters the rest of the dashboard by the same predicates, so the cards and charts next to it still run their own queries in the source. FlowDash's [Brush a large point map](https://panel-extensions.github.io/panel-flowdash/how-to/link-selections/#brush-a-large-point-map) covers the memory budget and how maps share data, and [Plot hundreds of millions of points](../how-to/dashboards/large-point-maps.md) shows it on a Lumen dashboard.

## Caching

Within a session, a pipeline reuses its largest fetch until a request needs more rows, and pipelines that run the same statement on the same source share one result, up to 64 MiB per source. Changing a node builds a new pipeline, so an edit runs its query again.

A source's schemas are read once and remembered. In the app, a background worker reads the schemas a source has not stored yet, for at most 20 tables, and remembers each for two minutes. Table statistics, which the assistant uses to write accurate SQL, are cached in memory and on disk; [Table statistics and caching](../how-to/data/sql-databases.md#table-statistics-and-caching) says where and for how long. A source can also keep query results across sessions with `cache_dir`, which the [Sources reference](../reference/api/sources.md) documents and [Add a source type](../how-to/extend/sources.md) enables with `@cached`.

## Time limits

A slow query should fail with a message rather than hold a worker forever, so every query has a deadline:

| Query | Limit |
| --- | --- |
| A query while the assistant runs or places it | 30 seconds |
| A dashboard view or node fetching its query, on load, after a config change or when a filter changes | 5 seconds |
| The check of a SQL node's query on DuckDB, Snowflake or SQLite (`LIMIT 0`) | 3 seconds |
| A filter's distinct values | 5 seconds |
| A table statistics query | 30 seconds, and 300 seconds per database per hour |

A deadline only helps if the engine stops the statement. DuckDB interrupts it, Snowflake and BigQuery cancel it, and SQLite through Python's standard driver is stopped by a progress handler on the connection running it, so the connection stays usable; on a file-backed database other queries keep running. PostgreSQL gets a `statement_timeout`, so the server stops the statement at the deadline. On other SQLAlchemy dialects and custom sources Lumen stops waiting at the deadline, but the statement runs on in the engine until it finishes.

This is also why the editor asks only some engines to check a query before it runs. DuckDB, Snowflake and SQLite can stop a probe that takes too long, so they bind the query with `LIMIT 0` and refuse a misspelled column at once. Other sources are checked against the schemas Lumen has already read.

## What the assistant sees

The assistant writes SQL; the source runs it. Answers, tables and charts are computed from the full data in the source, and the model only reads what it needs to write the next query and explain the result:

- **The tables it may read.** Access rules, tables turned off in the catalog and a chat narrowed to some sources decide which tables exist for the assistant at all. The same checks apply to every query it writes, which must be one read-only `SELECT` or `WITH`. See [Choose what the assistant may read](../how-to/data/catalog.md) and [Control who sees which data](../how-to/share/access-rules.md).
- **Schemas and statistics.** When a project has one non-document source whose table listing is small (up to 16,000 characters), the listing goes into the question's first request, marked as data, so the model can write SQL without first asking for the tables. Otherwise it lists and describes tables with tools. Either way the listing is built by the same code, under the same rules.
- **Query results.** When it runs a query for its own checks, it reads the row count, the column types and the first five rows, not the whole result.
- **Data sharing.** `LUMEN_AI_SHARE` sets how much of this may contain values: `sample` (the default) sends row values, value counts and ranges; `schema` sends names, types, row counts and null fractions; `none` sends names and row counts only. `LUMEN_AI_MASK_PII` withholds the values of columns that look like personal data. What the assistant reads changes; the answers computed in the source do not. The notebook reference lists [what goes to the LLM provider](../reference/notebook.md#what-goes-to-the-llm-provider).

Tools the assistant rarely needs, such as maps, text, KPIs, metrics and analyses, are not sent with every request. The assistant loads them by name when a question calls for them, which keeps each request small. [Customize the assistant](../how-to/extend/assistant.md) shows how to change both behaviours.

## See also

- [FlowDash app](../configuration/flowdash.md#nodes): the Lumen nodes, their checks and how filters reach the query.
- [Connect a SQL database](../how-to/data/sql-databases.md): sources, DuckDB initializers and table statistics.
- [Lumen and FlowDash](lumen-and-flowdash.md): which part of the app each project owns.

!!! flowdash "In FlowDash's docs"
    Views, global filters and linked selections are FlowDash's. See [Wire the Dataflow](https://panel-extensions.github.io/panel-flowdash/how-to/wire-dataflow/), [Filter Dashboards](https://panel-extensions.github.io/panel-flowdash/how-to/filter-dashboards/) and [Data Handling](https://panel-extensions.github.io/panel-flowdash/trust/data-handling/).
