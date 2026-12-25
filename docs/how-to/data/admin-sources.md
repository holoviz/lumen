# Let admins connect sources in the app

<div class="lumen-meta" markdown>
<span class="lumen-chip">:material-account-outline: Admin</span>
<span class="lumen-chip">:material-shield-key-outline: Admin &gt; Sources · Add data</span>
</div>

<p class="lead">Let admins connect SQL databases, cloud warehouses, object storage and files directly from the browser with encrypted credentials and no server restart.</p>

!!! info "Before you start"
    You are signed in as an admin of a Lumen FlowDash app (listed under `general.admins` or `permissions.admin_groups` in `flowdash.yaml`, or running without sign-in). When sign-in is enabled, set `FLOWDASH_SECRET_KEY` on the server so Lumen can encrypt saved credentials, or reference server environment variables matching `${FLOWDASH_CONNECTOR_...}`.

## Connect a source from Admin > Sources

Open **Admin > Sources** (`/admin/data_sources`) to see every source the app serves, or click **Add data** in **Data > Tables** (`/data`).

1. Choose **Connect a source** and pick a connector tile.
2. Fill in the connection fields and optionally restrict the tables or schemas to expose.
3. Click **Test** or **Connect**. Lumen tests the connection before saving it.

Once connected, the source's tables appear immediately in **Data > Tables**, the Ask home chips and the component palette across every open session without restarting the server.

Connected sources are persisted in `uploads/manifest.json` (in `--upload-dir`, or `uploads/` beside `flowdash.yaml`) and reconnected automatically on startup. Sources passed on the command line or through `build_routes` also appear in **Admin > Sources** marked as defined in code: admins can check them to refresh their table listing, but cannot edit or disconnect them from the UI.

<figure class="lumen-figure" markdown>
![Admin Sources view listing served and connected sources with status and the Connect a source button](../../assets/images/connect-data/admin-sources-light.webp#only-light){ .lumen-shot }
![Admin Sources view listing served and connected sources with status and the Connect a source button](../../assets/images/connect-data/admin-sources-dark.webp#only-dark){ .lumen-shot }
<figcaption>Admin &gt; Sources lists every source in the app and lets admins test, add, edit or disconnect sources without restarting.</figcaption>
</figure>

## Supported connectors

Lumen registers 18 built-in connectors grouped by category. Connectors whose Python driver is not installed on the server still appear muted with the `pip install` extra they need:

| Group | Connectors | Install extra |
| --- | --- | --- |
| Files and URLs | File, URL or connection string | Included (plus `lumen[sql]` for SQLAlchemy URLs) |
| Warehouses | Snowflake | `lumen[snowflake]` |
| Warehouses | BigQuery | `lumen[bigquery]` |
| Warehouses | Databricks | `lumen[databricks]` |
| Warehouses | Amazon Redshift | `lumen[redshift]` |
| Warehouses | ClickHouse | `lumen[clickhouse]` |
| Warehouses | Azure Synapse SQL | `lumen[azure-sql]` |
| Warehouses | Trino or Starburst | `lumen[trino]` |
| Warehouses | MotherDuck | Included (`duckdb`) |
| Databases | PostgreSQL | `lumen[sql]` + `psycopg2` or `psycopg` |
| Databases | MySQL or MariaDB | `lumen[mysql]` |
| Databases | SQL Server | `lumen[sqlserver]` |
| Databases | Azure SQL Database | `lumen[azure-sql]` |
| Lakes and object storage | S3 (Parquet or CSV), Azure Blob Storage or ADLS Gen2 (Parquet, CSV or Delta), Google Cloud Storage (Parquet or CSV) | Included (`duckdb`) |
| Semantic layers | dbt Semantic Layer | `lumen[dbt]` |

## Store credentials safely

Non-secret fields (host, port, database, schema, bucket paths) are saved in `uploads/manifest.json`. Secret fields (passwords, access tokens, PEM private keys, BigQuery service account JSON, storage keys) are never written in plain text:

- **Encrypted secret store:** By default, secrets are encrypted together with panel-flowdash's secret store (the same store **Admin > AI** uses for provider keys). When sign-in is enabled, the server requires `FLOWDASH_SECRET_KEY` to encrypt and decrypt them.
- **Environment variable references:** Instead of typing a secret into the browser, write `${FLOWDASH_CONNECTOR_PG_PASSWORD}` (or any name matching `FLOWDASH_CONNECTOR_*`) in a secret field or connection string. Lumen stores the reference and expands it from the server's environment when connecting.

To allow additional environment variable names or glob patterns, set `FLOWDASH_CONNECTOR_SECRET_ENV_VARS` on the server:

```bash
export FLOWDASH_CONNECTOR_SECRET_ENV_VARS="FLOWDASH_CONNECTOR_*,WAREHOUSE_RO_*"
```

!!! note "Re-entering secrets on destination changes"
    When editing an existing connection, leaving a secret field blank reuses the saved secret only if the destination fields (such as host, port, database, account or endpoint) stay unchanged. Changing where a connection points requires entering its credentials again.

## Restrict outbound hosts and local paths

In a signed-in app, an app admin is not necessarily the server's operator. To prevent server-side request forgery or reading host files, Lumen checks every connection target before connecting:

- **Private network hosts:** Hosts that resolve to loopback, link-local, private or reserved addresses (including cloud metadata IPs) are refused unless the server operator allows them in `FLOWDASH_CONNECTOR_ALLOWED_HOSTS` (comma-separated host names, glob patterns or CIDR networks):

  ```bash
  export FLOWDASH_CONNECTOR_ALLOWED_HOSTS="db.internal,*.corp.example,10.0.0.0/8"
  ```

- **Local files and folders:** Connecting a file or folder path on the server is refused in signed-in apps unless it lies inside a directory listed in `FLOWDASH_CONNECTOR_PATHS` (separated by `:` on Linux/macOS or `;` on Windows):

  ```bash
  export FLOWDASH_CONNECTOR_PATHS="/srv/shared-data:/mnt/exports"
  ```

Without sign-in, the person running the server administers it and these outbound checks are not enforced.

## See also

- [Connect a SQL database](sql-databases.md): define sources in code or pass connection strings to `lumen serve`.
- [Use dbt Semantic Layer metrics](dbt-metrics.md): connect a dbt Semantic Layer from `flowdash.yaml` or **Add data**.
- [Let people upload tables](uploads.md): configure `--upload-dir` and file uploads in **Add data**.

!!! flowdash "In FlowDash's docs"
    FlowDash's admin source view, secret store and connector lifecycle are documented in FlowDash's docs. See [Let Admins Connect Data Sources](https://panel-extensions.github.io/panel-flowdash/how-to/connect-sources/) and [Serve a Project](https://panel-extensions.github.io/panel-flowdash/how-to/serve-project/).
