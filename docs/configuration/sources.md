# :material-database: Data Sources

Connect Lumen to files, databases, or data warehouses.

**See also:** [Navigating the UI](../getting_started/navigating_the_ui.md) — Learn how to manage data sources from the interface.

## Quick start

``` bash title="Load a file"
lumen-ai serve penguins.csv
```

Works with CSV, Parquet, JSON, and URLs.

``` bash title="Multiple files"
lumen-ai serve penguins.csv earthquakes.parquet
```

``` py title="In Python"
import lumen.ai as lmai

ui = lmai.ExplorerUI(data=['penguins.csv', 'earthquakes.parquet'])
ui.servable()
```

### In-memory data

`ExplorerUI` and `lumen.read` also take data you already have in Python. A dict key names the table.

``` py title="DataFrames and datasets"
import hvsampledata
import lumen
import lumen.ai as lmai

df = hvsampledata.penguins("pandas")
source = lumen.read({"penguins": df})  # (1)!
source.get("penguins")

ui = lmai.ExplorerUI(data=[
    lumen.read({
        "penguins": df,
        "states": hvsampledata.us_states("geopandas"),  # a GeoDataFrame
    }),
    hvsampledata.air_temperature("xarray"),  # an xarray Dataset, kept apart as a grid (2)
])
```

1. `lumen.read` returns one Source. It accepts pandas, polars and GeoPandas DataFrames, pyarrow Tables, xarray Datasets and DataArrays, DuckDB connections and relations, plus the paths and URLs above.
2. Xarray data in the same dict as other tables is joined into DuckDB, which loses the gridded source that `answer.ds` and the gridded tools rely on. Passing it as its own list item keeps it a gridded source.

### Ask from a notebook

A Source or Pipeline can answer questions directly with `source.ask(...)`, without the chat UI. See [Lumen in notebooks](../getting_started/lumen_in_notebooks.md).

A dict passed to `lumen.read` can mix DataFrames, files, Pipelines, xarray data and a DuckDB connection; they become named tables of one source, so a question can join them. xarray data is read lazily (joined this way it loses its gridded source, see note 2 above), and a connection's tables are copied in so your database is never written to.

## Supported sources

| Source | Use for |
|--------|---------|
| Files | CSV, TSV, Parquet, JSON, JSONL and NDJSON (local or URL); Excel and HTML tables when uploaded in the UI |
| In-memory data | pandas, polars and GeoPandas DataFrames, pyarrow Tables, xarray objects, DuckDB connections |
| DuckDB | Local SQL queries on files |
| xarray | N-dimensional scientific data (NetCDF, Zarr, HDF5, GRIB) |
| Geospatial files | GeoJSON, WKT and zipped shapefiles |
| Snowflake | Cloud data warehouse |
| BigQuery | Google's data warehouse |
| PostgreSQL | PostgreSQL via SQLAlchemy |
| MySQL | MySQL via SQLAlchemy |
| SQLite | SQLite via SQLAlchemy |
| Oracle | Oracle via SQLAlchemy |
| MSSQL | Microsoft SQL Server via SQLAlchemy |
| Intake | Data catalogs |

## Connecting from the admin view

In a Lumen FlowDash app an admin can connect a source without YAML or code: **Admin, Sources** lists the sources connected there or from the Add data dialog, and **Connect a source** asks for a file, URL or connection string, PostgreSQL, S3 (Parquet or CSV files read by DuckDB), Snowflake or BigQuery. A kind whose package is not installed is listed with the package it needs. The connection is tested before it is saved, and once connected its tables appear in Data, the Ask chips and the catalog in every open session, without a restart.

Passwords, keys and service account files are stored encrypted with panel-flowdash's secret store (set `FLOWDASH_SECRET_KEY` when people sign in), never in the project file. A secret may instead be written as `${FLOWDASH_CONNECTOR_...}` to read it from the server's environment; `FLOWDASH_CONNECTOR_SECRET_ENV_VARS` changes which variables may be read. The connections are kept in the uploads folder's manifest and connected again when the app starts.

## Database connections

### Snowflake

``` py title="Snowflake with SSO"
from lumen.sources.snowflake import SnowflakeSource
import lumen.ai as lmai

source = SnowflakeSource(
    account='your-account',
    database='your-database',
    authenticator='externalbrowser',  # SSO
)

ui = lmai.ExplorerUI(data=source)
ui.servable()
```

**Authentication options:**

- `authenticator='externalbrowser'` - SSO (recommended)
- `authenticator='snowflake'` - Username/password (needs `password=`)
- `authenticator='oauth'` - OAuth token (needs `token=`)

**Select specific tables:**

``` py hl_lines="4"
source = SnowflakeSource(
    account='your-account',
    database='your-database',
    tables=['CUSTOMERS', 'ORDERS']
)
```

### BigQuery

``` py title="BigQuery connection"
from lumen.sources.bigquery import BigQuerySource

source = BigQuerySource(
    project_id='your-project-id',
    tables=['dataset.table1', 'dataset.table2']
)

ui = lmai.ExplorerUI(data=source)
ui.servable()
```

**Authentication:**

``` bash
gcloud auth application-default login
```

Or set service account:

``` bash
export GOOGLE_APPLICATION_CREDENTIALS="/path/to/service-account.json"
```

### PostgreSQL

``` py title="PostgreSQL via SQLAlchemy"
from lumen.sources.sqlalchemy import SQLAlchemySource

source = SQLAlchemySource(
    url='postgresql://user:password@localhost:5432/database'
)

ui = lmai.ExplorerUI(data=source)
ui.servable()
```

Or use individual parameters:

``` py
source = SQLAlchemySource(
    drivername='postgresql+psycopg2',
    username='user',
    password='password',
    host='localhost',
    port=5432,
    database='mydb'
)
```

### MySQL

``` py title="MySQL connection"
from lumen.sources.sqlalchemy import SQLAlchemySource

source = SQLAlchemySource(
    url='mysql+pymysql://user:password@localhost:3306/database'
)
```

### SQLite

``` py title="SQLite file"
from lumen.sources.sqlalchemy import SQLAlchemySource

source = SQLAlchemySource(url='sqlite:///data.db')
```

## Advanced file handling

### DuckDB for SQL on files

Run SQL directly on CSV/Parquet files:

``` py title="SQL on files"
from lumen.sources.duckdb import DuckDBSource

source = DuckDBSource(
    tables={
        'penguins': 'penguins.csv',
        'quakes': "read_csv('https://earthquake.usgs.gov/data.csv')",
    }
)
```

**Load remote files:**

``` py title="Remote files with DuckDB" hl_lines="3-6"
source = DuckDBSource(
    tables=['https://datasets.holoviz.org/penguins/v1/penguins.csv'],
    initializers=[
        'INSTALL httpfs;',
        'LOAD httpfs;'
    ]  # (1)!
)
```

1. Required for HTTP/S3 access

### Configure DuckDB and query a join

Pass SQL statements in `initializers` to configure DuckDB before
`DuckDBSource` opens its tables. The source uses separate DuckDB cursors to
initialize the connection and run queries. Use `SET GLOBAL` for supported
settings that must also apply to the query cursors, such as `TimeZone` and
`home_directory`.

Give each input file a name in `tables`, then add a SQL query that uses those
names. Lumen registers the file views before creating the query view.
This example creates two small CSVs and exposes their joined totals as
`sales_by_region`.

``` py title="Configure a local DuckDB source"
from pathlib import Path
from tempfile import TemporaryDirectory

from lumen.sources.duckdb import DuckDBSource

with TemporaryDirectory() as directory:
    root = Path(directory)
    (root / "orders.csv").write_text(
        "region_id,amount\n1,40\n2,25\n1,60\n", encoding="utf-8"
    )
    (root / "regions.csv").write_text(
        "region_id,region\n1,North\n2,South\n", encoding="utf-8"
    )
    home = root.as_posix().replace("'", "''")
    source = DuckDBSource(
        initializers=[
            "SET GLOBAL TimeZone = 'Europe/Copenhagen'",
            f"SET GLOBAL home_directory = '{home}'",
        ],
        tables={
            "orders": str(root / "orders.csv"),
            "regions": str(root / "regions.csv"),
            "sales_by_region": """
                SELECT regions.region, SUM(orders.amount)::BIGINT AS total
                FROM orders JOIN regions USING (region_id)
                GROUP BY regions.region
            """,
        },
    )
    try:
        print(source.get("sales_by_region").sort_values("region").to_string(index=False))
        settings = source.execute(
            "SELECT current_setting('TimeZone') AS timezone, "
            "current_setting('home_directory') AS home_directory"
        )
        timezone, home_directory = settings.iloc[0]
        print(f"Time zone: {timezone}")
        print(f"Home directory: {home_directory}")
    finally:
        source.close()
```

The totals are `100` for North and `25` for South. The settings query shows
`Europe/Copenhagen` and the temporary directory used as DuckDB's home.
The full example was verified with DuckDB 1.5.0 and 1.5.6. DuckDB 1.2.2 and
1.4.5 accept the time zone initializer but reject `SET GLOBAL home_directory`.
On those versions, omit the home directory initializer to run the join with
the configured time zone.

For Azure Blob Storage, add `INSTALL azure` and `LOAD azure` to
`initializers`, followed by the `CREATE SECRET` statement for your account.
Then use the Azure file URI in `tables`. See the
[DuckDB Azure guide](https://duckdb.org/docs/stable/extensions/azure) for
authentication through the credential chain. If the default extension
directory is not writable, set a writable
[extension directory](https://duckdb.org/docs/stable/extensions/installing_extensions)
before installing extensions. The `home_directory` setting does not move
the extension files.

### xarray for scientific data

Query N-dimensional scientific datasets (NetCDF, Zarr, HDF5, GRIB) with SQL via Apache DataFusion:

``` bash title="Install dependencies"
pip install 'lumen[xarray]'
pip install 'lumen[xarray-grib]'  # GRIB files too
```

``` bash title="From the command line"
lumen-ai serve air_temperature.nc
lumen-ai serve forecast.zarr
```

``` py title="Query a NetCDF file"
from lumen.sources.xarray_sql import XArraySQLSource
import lumen.ai as lmai

source = XArraySQLSource(uri='air_temperature.nc')

ui = lmai.ExplorerUI(data=source)
ui.servable()
```

Each data variable in the dataset becomes a separate SQL table with coordinate columns. To try it without a file, read the sample air temperature grid:

``` py title="Direct SQL queries"
import hvsampledata
import lumen

source = lumen.read({"air": hvsampledata.air_temperature("xarray")})
source.get_tables()  # ['air']

df = source.execute(
    "SELECT lat, lon, AVG(air) as avg_temp "
    "FROM air GROUP BY lat, lon"
)
```

**Select specific variables:**

``` py hl_lines="3"
source = XArraySQLSource(
    uri='climate_data.nc',
    variables=['temperature', 'pressure']
)
```

### Geospatial files

Load GeoJSON, WKT and zipped shapefiles. Their geometry column is kept, along with its coordinate reference system, and charts of it render as maps with Vega-Lite or Deck.gl.

``` bash title="Install dependencies"
pip install 'lumen[geo]'
```

``` bash title="From the command line"
lumen-ai serve countries.geojson
lumen-ai serve parcels.zip  # a zipped shapefile
```

You can also upload these files in the UI. From the command line they have to be local paths.

### Multiple sources

``` py title="Mix sources"
from lumen.sources.snowflake import SnowflakeSource
from lumen.sources.duckdb import DuckDBSource

snowflake = SnowflakeSource(account='...', database='...')
local = DuckDBSource(tables=['local.csv'])

ui = lmai.ExplorerUI(data=[snowflake, local])
ui.servable()
```

### Custom table names

``` py title="Rename tables" hl_lines="3-4"
source = DuckDBSource(
    tables={
        'customers': 'customer_data.csv',  # (1)!
        'orders': 'order_history.parquet',
    }
)
```

1. Use 'customers' instead of 'customer_data.csv' in queries

## Table statistics

Lumen AI describes each table to the model with SQL types, keys, value ranges, null shares and frequent values. It computes these per table, starting in the background when a source is first indexed, using the cheapest accurate method the engine offers:

- Engine metadata where it is free: Postgres `pg_stats`, Parquet footers, Snowflake metadata-served aggregates, Postgres and SQLite row estimates.
- One exact aggregate pass for tables up to 1M rows.
- A seeded engine-side sample of 10,000 rows above that.

The prompt says which method was used, for example `(1056320 rows; stats from a 10000-row sample)`, or `stats from the first 10000 rows` where the engine cannot sample randomly. On BigQuery, where `LIMIT` does not reduce the bytes billed, tables defined by a SQL expression are not sampled at all, and each statistics query is capped at 10 GB billed.

Each database may spend 300 seconds per hour on statistics, and a single query may run for 30 seconds before it is cancelled. Tables profiled after the budget is spent show names and types only and are retried later. `SQLAgent` waits up to `stats_wait` seconds (default 10) for statistics before answering, and the schema block is capped at `schema_max_tokens` (default 4000) across at most `schema_tables_shown` tables (default 25):

``` py title="Tune statistics in the SQL prompt"
from lumen.ai.agents import SQLAgent

agent = SQLAgent(stats_wait=30, schema_max_tokens=6000, schema_tables_shown=40)
```

### Statistics cache

Statistics are cached in memory and, for databases with a stable identity (database files, SQLAlchemy URLs, Snowflake and BigQuery accounts), on disk under the user cache directory, for example `~/Library/Caches/lumen/table_stats` on macOS. A cached entry is discarded when the table's columns change or its modification token changes (the modification time of the file or database and its write-ahead log, BigQuery `modified`, the DuckDB catalog entry), and after seven days on engines that expose no such token. An `UPDATE` to a table in an in-memory DuckDB database is not detected; the entry is dropped with the connection.

!!! warning "The cache contains data values"

    Cached entries include value ranges, frequent values and example strings from your tables. On Linux and macOS the files are created readable by the current user only; on Windows the default location is inside the user profile, which only that user can read. Snowflake entries are keyed by user and role so stats computed under one role are not served to another. To keep statistics in memory only, set `LUMEN_TABLE_STATS_CACHE` to an empty string; set it to a path to move the cache.

``` bash title="Disable the on-disk cache"
export LUMEN_TABLE_STATS_CACHE=""
```

## Troubleshooting

**"Table not found"** - Table names are case-sensitive. Check exact names.

**"Connection failed"** - Verify credentials and network access.

**"File not found"** - Use absolute paths or URLs. Relative paths are relative to where you run the command.

**Slow queries** - If using DuckDB on files, it's fast. Slowness usually comes from the database or network, not Lumen.

## Best practices

**Start with files** for development. Move to databases for production.

**Use URLs** for shared datasets that don't change often.

**Limit tables** when possible - faster planning and lower LLM costs.

**Name tables clearly** - Use meaningful names instead of generic file names.
