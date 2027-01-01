# Connect a SQL database

<div class="lumen-meta" markdown>
<span class="lumen-chip">:material-account-outline: Admin</span>
<span class="lumen-chip">:material-database-outline: lumen serve · Python</span>
</div>

<p class="lead">Connect DuckDB, SQLite, PostgreSQL, Snowflake, BigQuery and other SQL databases from the command line or Python, configure DuckDB initializers and manage table statistics.</p>

!!! info "Before you start"
    Base Lumen includes DuckDB (`duckdb`). Install the extra for your database engine before connecting:

    | Database or warehouse | Extra |
    | --- | --- |
    | SQLite, PostgreSQL and generic SQLAlchemy URLs | `pip install 'lumen[sql]'` (plus `psycopg2` for `lumen serve` and `postgresql://` URLs; `psycopg` also works in Python with `postgresql+psycopg` and in **Admin > Sources**) |
    | MySQL / MariaDB | `pip install 'lumen[mysql]'` |
    | SQL Server | `pip install 'lumen[sqlserver]'` |
    | Azure SQL Database / Azure Synapse SQL | `pip install 'lumen[azure-sql]'` |
    | Snowflake | `pip install 'lumen[snowflake]'` |
    | BigQuery | `pip install 'lumen[bigquery]'` |
    | Databricks | `pip install 'lumen[databricks]'` |
    | Amazon Redshift | `pip install 'lumen[redshift]'` |
    | ClickHouse | `pip install 'lumen[clickhouse]'` |
    | Trino / Starburst | `pip install 'lumen[trino]'` |

## Connect from the command line or Python

Pass a database file or connection string directly to `lumen serve`, or construct a `Source` in Python and pass it to `build_routes`:

=== "DuckDB"

    ```bash
    lumen serve warehouse.db
    lumen serve duckdb:///warehouse.duckdb
    ```

    ```python
    from lumen.flowdash.app import build_routes
    from lumen.sources.duckdb import DuckDBSource

    source = DuckDBSource(uri="warehouse.duckdb")
    routes = build_routes([source], db_path="dashboards.db")
    ```

=== "SQLite"

    ```bash
    lumen serve sqlite:///data.db
    ```

    ```python
    from lumen.flowdash.app import build_routes
    from lumen.sources.sqlalchemy import SQLAlchemySource

    source = SQLAlchemySource(url="sqlite:///data.db")
    routes = build_routes([source], db_path="dashboards.db")
    ```

=== "PostgreSQL"

    ```bash
    lumen serve postgresql://user:password@localhost:5432/mydb
    ```

    ```python
    from lumen.flowdash.app import build_routes
    from lumen.sources.sqlalchemy import SQLAlchemySource

    source = SQLAlchemySource(
        drivername="postgresql+psycopg2",  # or "postgresql+psycopg" for psycopg 3
        username="user",
        password="password",
        host="localhost",
        port=5432,
        database="mydb",
        schema="public",
        tables=["orders", "customers"],
    )
    routes = build_routes([source], db_path="dashboards.db")
    ```

=== "MySQL"

    ```python
    from lumen.flowdash.app import build_routes
    from lumen.sources.sqlalchemy import SQLAlchemySource

    source = SQLAlchemySource(url="mysql+pymysql://user:password@localhost:3306/mydb")
    routes = build_routes([source], db_path="dashboards.db")
    ```

=== "Snowflake"

    ```python
    from lumen.flowdash.app import build_routes
    from lumen.sources.snowflake import SnowflakeSource

    source = SnowflakeSource(
        account="myorg-myaccount",
        user="LUMEN_SERVICE",
        database="ANALYTICS",
        schema="PUBLIC",
        warehouse="COMPUTE_WH",
        authenticator="externalbrowser",  # or "snowflake" with password=, "oauth" with token=, "SNOWFLAKE_JWT" with private_key=
        tables=["CUSTOMERS", "ORDERS"],
    )
    routes = build_routes([source], db_path="dashboards.db")
    ```

=== "BigQuery"

    Authenticate with `gcloud auth application-default login` or set `GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account.json` (or pass `service_account_info={...}`):

    ```python
    from lumen.flowdash.app import build_routes
    from lumen.sources.bigquery import BigQuerySource

    source = BigQuerySource(
        project_id="my-gcp-project",
        datasets=["sales"],
    )
    routes = build_routes([source], db_path="dashboards.db")
    ```

=== "Databricks"

    ```python
    from lumen.flowdash.app import build_routes
    from lumen.sources.sqlalchemy import SQLAlchemySource

    source = SQLAlchemySource(
        url="databricks://token:<access-token>@dbc-a1b2c3d4-e5f6.cloud.databricks.com?http_path=/sql/1.0/warehouses/abc123&catalog=main&schema=default",
        schema="default",
    )
    routes = build_routes([source], db_path="dashboards.db")
    ```

To serve any `routes` dictionary from Python, pass it to `panel.serve`:

```python
import panel as pn

from lumen.flowdash.app import build_routes
from lumen.sources.duckdb import DuckDBSource

warehouse = DuckDBSource(name="warehouse", uri="warehouse.duckdb")
local = DuckDBSource(name="local", tables={"penguins": "penguins.csv"})

pn.serve(build_routes([warehouse, local], db_path="dashboards.db"), port=5006, show=True)
```

Pass `tables=[...]` (or `excluded_tables=[...]` on `SQLAlchemySource` and `SnowflakeSource`) to expose only the tables your dashboards and assistant need.

## Configure DuckDB initializers and joined tables

`DuckDBSource` lets you name files, run SQL expressions over files, load DuckDB extensions and join multiple files into a virtual table.

Each entry in `initializers` runs on its own DuckDB cursor before `DuckDBSource` opens its tables, and queries run on separate cursors. Use `SET GLOBAL` for settings that later initializers or queries must see:

```python
from lumen.sources.duckdb import DuckDBSource

source = DuckDBSource(
    initializers=["SET GLOBAL TimeZone = 'Europe/Copenhagen'"],
    tables={
        "orders": "orders.csv",
        "regions": "regions.csv",
        "sales_by_region": """
            SELECT region, SUM(amount) AS total
            FROM orders JOIN regions USING (region_id)
            GROUP BY region
        """,
    },
)
source.get("sales_by_region")
source.execute("SELECT current_setting('TimeZone')")
```

To read remote HTTP or S3 files with `DuckDBSource`, load `httpfs` in `initializers`:

```python
from lumen.sources.duckdb import DuckDBSource

source = DuckDBSource(
    initializers=["INSTALL httpfs;", "LOAD httpfs;"],
    tables={"penguins": "https://datasets.holoviz.org/penguins/v1/penguins.csv"},
)
```

### Azure Blob Storage with DuckDB

If only `/tmp` is writable on your host, run `SET GLOBAL home_directory = '/tmp'` before `INSTALL` so DuckDB writes extensions under `/tmp/.duckdb/extensions` (or use `SET GLOBAL extension_directory = '/tmp/extensions'` to move only extensions). `LOAD` and `CREATE SECRET` apply to the whole DuckDB instance, while extension settings such as `azure_transport_option_type` need `SET GLOBAL`:

```python
from lumen.sources.duckdb import DuckDBSource

source = DuckDBSource(
    initializers=[
        "SET GLOBAL home_directory = '/tmp'",
        "INSTALL azure",
        "LOAD azure",
        "SET GLOBAL azure_transport_option_type = 'curl'",
        "CREATE SECRET (TYPE azure, PROVIDER credential_chain, ACCOUNT_NAME 'myaccount')",
    ],
    tables={"orders": "az://mycontainer/orders.parquet"},
)
```

`SET GLOBAL home_directory` requires DuckDB 1.5 or later. On earlier versions, combine the first three entries into one string so they run on the same cursor: `"SET home_directory = '/tmp'; INSTALL azure; LOAD azure"`.

## Table statistics and caching

To help the assistant write accurate SQL, Lumen profiles each table in the background with SQL types, keys, value ranges, null shares and frequent values using the cheapest accurate method the engine offers:

- Engine metadata where free: PostgreSQL `pg_stats`, Parquet footers, Snowflake metadata-served aggregates, PostgreSQL and SQLite row estimates.
- One exact aggregate pass for tables up to 1,000,000 rows.
- A seeded engine-side sample of 10,000 rows above 1,000,000 rows (or the first 10,000 rows where the engine cannot sample randomly).

On BigQuery, where `LIMIT` does not reduce bytes billed, tables defined by a SQL expression are not sampled and each statistics query is capped at 10 GB billed. Each database may spend 300 seconds per hour on statistics, with a 30-second timeout per query; tables profiled after the budget is spent show column names and types only and are retried later.

Statistics are cached in memory and, for databases with a stable identity (database files, SQLAlchemy URLs, Snowflake and BigQuery accounts), on disk under the user cache directory (for example `~/Library/Caches/lumen/table_stats` on macOS). A cached entry is invalidated when columns or the source's modification token change, or after seven days on engines without a modification token.

!!! warning "The on-disk cache stores sample values"
    Cached statistics include value ranges, frequent values and example strings from your tables. On Linux and macOS the files are readable only by the current user, and Snowflake entries are keyed by user and role. Set `LUMEN_TABLE_STATS_CACHE=""` to keep statistics in memory only, or set it to a directory path to move the cache:

    ```bash
    export LUMEN_TABLE_STATS_CACHE=""
    ```

## Troubleshooting

- **"Table not found":** Table names are case-sensitive on many engines. Check the exact table name in **Data > Tables** or with `source.get_tables()`.
- **"Connection failed":** Verify credentials, firewall rules, TLS settings (`sslmode`) and that the required driver extra is installed.
- **Slow queries:** Lumen pushes filters and SQL to your database engine; slow queries usually come from missing database indexes, unpartitioned scans or network latency.

## See also

- [Serve files and folders](files-and-folders.md): load CSV, Parquet, JSON, geospatial files and xarray grids.
- [Let admins connect sources in the app](admin-sources.md): connect databases and warehouses from the browser with encrypted credentials.
- [Choose what the assistant may read](catalog.md): restrict tables, edit descriptions and refresh metadata.

!!! flowdash "In FlowDash's docs"
    Embedding routes and managing server configuration are covered in FlowDash's docs. See [Serve a Project](https://panel-extensions.github.io/panel-flowdash/how-to/serve-project/) and [Embed the Editor](https://panel-extensions.github.io/panel-flowdash/how-to/embed-the-editor/).
