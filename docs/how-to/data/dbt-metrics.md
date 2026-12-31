# Use dbt Semantic Layer metrics

<div class="lumen-meta" markdown>
<span class="lumen-chip">:material-account-outline: Admin</span>
<span class="lumen-chip">:material-file-document-outline: flowdash.yaml · lumen[dbt]</span>
</div>

<p class="lead">Inherit metrics from a dbt Cloud Semantic Layer under <code>metrics: dbt:</code> so dashboards and the assistant run dbt's compiled SQL directly on your served source.</p>

!!! info "Before you start"
    1. Install the dbt extra: `pip install 'lumen[dbt]'` (`dbt-sl-sdk` currently requires Python < 3.14).
    2. Serve or connect the SQL database that your dbt models materialize into.
    3. Create a dbt Cloud service token with **Semantic Layer Only** and **Metadata Only** permissions.

## Configure `metrics: dbt:` in `flowdash.yaml`

Add a `dbt:` entry under `metrics:` pointing at your served SQL `source` and dbt Cloud `environment_id`:

```yaml title="flowdash.yaml"
metrics:
  dbt:
    source: warehouse                           # ref of a SQL source the app serves
    environment_id: 12345
    host: semantic-layer.cloud.getdbt.com       # optional (this is the default)
    auth_token: ${DBT_AUTH_TOKEN}               # optional; defaults to DBT_AUTH_TOKEN env var
    tables:                                     # optional: map simple dbt metrics to source tables
      revenue: orders
    metrics: [revenue, order_count]             # optional allowlist of dbt metric names
```

Each inherited metric becomes a standard Lumen metric (with `origin="dbt"`), so **Lumen Metric** nodes, **Data > Metrics** and the assistant use it the same way as hand-written metrics.

### Connect from the browser instead

Admins can also configure `metrics: dbt:` without editing YAML:

1. Connect the underlying SQL source first (via `lumen serve`, Python or **Admin > Sources**).
2. Open **Add data** (in **Data > Tables**) or **Admin > Sources > Connect a source**, and pick **dbt Semantic Layer** under **Semantic layers**.
3. Enter your environment ID, service token (or `${FLOWDASH_CONNECTOR_DBT_TOKEN}`), optional host, target SQL source and optional metric allowlist.
4. Preview the inherited metrics and save. Lumen writes the `metrics: dbt:` block to `flowdash.yaml` (preserving any existing `tables:` map for the same source) and encrypts literal tokens with panel-flowdash's secret store.

## Compiled SQL vs structured metrics

The dbt Semantic Layer API does not expose every semantic model filter or join, so Lumen stays conservative when converting dbt metrics:

- **Compiled SQL (default):** Every dbt metric is compiled with dbt's `compile_sql` and registered as a read-only SQL metric without extra dimensions or time grains.
- **Structured metric (sliceable by dimension and grain):** A dbt metric becomes a structured Lumen metric only when all of these hold:
  - Its dbt type is `SIMPLE` with one plain-aggregate measure (`SUM`, `COUNT`, `COUNT_DISTINCT`, `AVERAGE`, `MIN`, `MAX` or `SUM_BOOLEAN`).
  - Neither the metric nor its measure declares a filter, type parameters or an offset window.
  - Its name is mapped to a served table under `tables:`.
  - The SQL dbt compiles for it (and for each kept dimension) scans only that table, with no `JOIN`, `WHERE`, `HAVING`, `QUALIFY`, window functions or set operations.

Whenever anything is uncertain, Lumen falls back to dbt's compiled SQL rather than risking different numbers.

## Caching, timeouts and outbound rules

- **Caching:** Fetched metrics are cached per configuration for 300 seconds, so saving a local metric in `flowdash.yaml` does not refetch from dbt; upstream dbt changes appear once the cache expires. A single metric that fails to convert is cached as a failure for 60 seconds so it does not trigger full refetches.
- **Timeout:** Listing and compiling metrics times out after 30 seconds.
- **Allowed hosts:** By default, `host` must match `*.getdbt.com` or `*.dbt.com`. For a single-tenant or custom host, allow it on the server with `FLOWDASH_CONNECTOR_ALLOWED_HOSTS`.
- **Token environment variables:** `auth_token` may reference `DBT_*` environment variables in addition to `FLOWDASH_CONNECTOR_*` (and any patterns in `FLOWDASH_CONNECTOR_SECRET_ENV_VARS`).

## See also

- [Define shared metrics](metrics.md): write structured and SQL metrics directly in `flowdash.yaml`.
- [Let admins connect sources in the app](admin-sources.md): connect warehouses and configure `FLOWDASH_SECRET_KEY` and `FLOWDASH_CONNECTOR_ALLOWED_HOSTS`.

!!! flowdash "In FlowDash's docs"
    Project file sections and admin source connections are covered in FlowDash's docs. See [Add a Project File Section](https://panel-extensions.github.io/panel-flowdash/how-to/project-sections/) and [Let Admins Connect Data Sources](https://panel-extensions.github.io/panel-flowdash/how-to/connect-sources/).
