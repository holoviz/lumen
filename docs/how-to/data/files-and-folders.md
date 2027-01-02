# Serve files and folders

<div class="lumen-meta" markdown>
<span class="lumen-chip">:material-account-outline: Builder · Admin</span>
<span class="lumen-chip">:material-console: lumen serve</span>
</div>

<p class="lead">Serve local data files, folders, URLs, geospatial files and xarray grids with <code>lumen serve</code>, or load in-memory frames in Python, while keeping source and table names predictable for saved dashboards.</p>

!!! info "Before you start"
    Install Lumen (`pip install lumen`). Add `lumen[geo]` for GeoJSON, WKT and zipped shapefiles, or `lumen[xarray]` for NetCDF, Zarr and HDF5 (`lumen[xarray-grib]` for GRIB).

## Serve files, folders and URLs

Pass one or more files, folders or URLs directly to `lumen serve`:

```bash
lumen serve penguins.csv
lumen serve sales.csv customers.parquet
lumen serve data/
lumen serve https://datasets.holoviz.org/penguins/v1/penguins.csv
```

All tabular data files you pass (and every data file inside a served folder) are loaded into one DuckDB source, so SQL nodes and the assistant can join across them.

| Kind | Extensions or inputs | Extra |
| --- | --- | --- |
| Tabular files and URLs | `.csv`, `.tsv`, `.parquet`, `.parq`, `.json`, `.jsonl`, `.ndjson` | Included |
| Geospatial files | `.geojson`, `.wkt`, zipped shapefile `.zip` (local paths) | `lumen[geo]` |
| Scientific grids | `.nc`, `.zarr`, `.h5`, `.hdf5`, `.grib` | `lumen[xarray]`, `lumen[xarray-grib]` |
| In-memory data (Python) | pandas, polars, GeoPandas DataFrames, pyarrow Tables, xarray Datasets/DataArrays, DuckDB connections and relations | Included (plus `geo` or `xarray` as needed) |

## How sources and tables are named

A dashboard never opens connections on its own. The app exposes the data you served, and nodes reference each source by its `ref`. A **Lumen Table** node picks a source by `ref` and one of its tables; a **Lumen Source** node exposes the source to SQL nodes or to several table nodes wired from its output (a table node with a source connected reads that source instead of its `ref`).

`lumen serve` names sources and tables deterministically from the arguments you pass:

| What you serve | Source `ref` | Table names |
| --- | --- | --- |
| One data file (`lumen serve turbines.csv`) | `turbines` (file stem) | `turbines` |
| One folder (`lumen serve data/`) | `data` (folder name) | Each file's stem without extension |
| Several local files (`lumen serve a.csv b.parquet`) | `local` | `a`, `b` |
| Several files including a URL | `data` | Each file's stem |
| Database file or connection (`lumen serve shop.db`) | `shop` (file or database name) | The database's tables |

When two sources or two data files share a name, the first one listed keeps the name and later ones get `_2`, `_3` and so on in command-line order:

- `lumen serve 2025/sales.csv 2026/sales.csv` produces tables `sales` and `sales_2`.
- `lumen serve shop.db shop.csv` produces sources `shop` and `shop_2`.

Whenever file names clash, `lumen serve` logs which file each numbered table reads (for example, `sales: 2025/sales.csv, sales_2: 2026/sales.csv`).

!!! tip "Append new files at the end"
    Add new files at the end of your `lumen serve` command so existing names never shift. Putting a new file with the same stem before an older one renumbers the older file and changes what saved dashboards read.

A `Source` object passed to `build_routes([source])` from Python keeps its own `name`, and its node displays that `ref`.

### Compatibility with earlier names

Dashboards saved with earlier source or table names keep working wherever the name is unambiguous:

- **Source refs:** `data` names the first source and `data_2`, `data_3` and so on the next ones, in the order earlier releases read them (database files and connections first, then the data files); `files`, `local`, a served folder's name, each file's stem and tagged names such as `shop_db` or `turbines_files` still resolve.
- **Table names:** earlier names such as `turbines_csv` or the path form (`x_sales_csv` for `x/sales.csv`) still work in queries, even though only the new names are listed.

If an older name could match two sources or two files, it resolves to neither and the node reports an error rather than reading the wrong data. A source's own `ref` always wins over an alias.

## Serve geospatial and xarray datasets

=== "Geospatial files"

    Install the spatial extra and serve local GeoJSON, WKT or zipped shapefile paths:

    ```bash
    pip install 'lumen[geo]'
    lumen serve countries.geojson
    lumen serve parcels.zip
    ```

    Geometry columns and their coordinate reference systems are preserved so charts render as maps with Vega-Lite or Deck.gl.

=== "xarray grids"

    Install the xarray extra to query NetCDF, Zarr, HDF5 or GRIB datasets with SQL via Apache DataFusion:

    ```bash
    pip install 'lumen[xarray]'
    lumen serve air_temperature.nc
    lumen serve forecast.zarr
    ```

    Each data variable becomes a SQL table with coordinate columns. To restrict variables in Python, use `XArraySQLSource`:

    ```python
    from lumen.sources.xarray_sql import XArraySQLSource

    source = XArraySQLSource(uri="air_temperature.nc", variables=["air"])
    ```

## Load in-memory data and public remote datasets in Python

Use `lumen.read(...)` to turn DataFrames, pyarrow Tables, xarray objects, DuckDB connections or public URLs into a `Source` for notebooks or `build_routes`:

```python
import pandas as pd
import panel as pn

import lumen
from lumen.flowdash.app import build_routes

df = pd.DataFrame({"species": ["Adelie", "Gentoo"], "mass_g": [3700, 5076]})
source = lumen.read({"penguins": df})
source.get("penguins")

routes = build_routes([source], db_path="dashboards.db")
# pn.serve(routes)
```

A dict passed to `lumen.read` can mix DataFrames, files, Pipelines, xarray objects and a DuckDB connection into one DuckDB source so queries can join them (tables from a DuckDB connection are copied in so your database is never written to). Keep an `xarray.Dataset` as its own `lumen.read(ds)` call (not mixed into a dict with tabular data) if you want to preserve the gridded `XArraySQLSource`.

For large public remote datasets on `https://`, `s3://` or `gs://`:

- Cut a remote Zarr store before SQL sees it with `variables=` and `sel=`:

  ```python
  source = lumen.read(
      "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",
      variables=["2m_temperature"],
      sel={"time": "2020-07-01T12:00"},
  )
  ```

- Cut a remote GeoParquet file or glob to a longitude/latitude bounding box `(west, south, east, north)` with `bbox=` (Overture removes older releases over time, so substitute the latest release tag if needed):

  ```python
  source = lumen.read(
      "s3://overturemaps-us-west-2/release/2026-12-16.0/theme=places/type=place/*",
      bbox=(-74.05, 40.68, -73.90, 40.82),
  )
  ```

### Load DuckDB extensions

Pass `extensions=` to install and load DuckDB extensions into the source, so its SQL, and the assistant's, can use their functions. Extensions DuckDB ships (`spatial`, `json`, `httpfs` and the rest) come from its default repository; any other name, such as `h3`, comes from the [community repository](https://duckdb.org/community_extensions/):

```python
source = lumen.read("trips.parquet", extensions=["h3"])
source.execute("SELECT h3_latlng_to_cell(lat, lon, 7) AS cell, COUNT(*) AS n FROM trips GROUP BY cell")
```

The data must read into a DuckDB source; `lumen.read` raises for data that stays its own source, such as an `xarray.Dataset`. On a source you already have, call `source.load_extension("h3")`. Either way the `INSTALL` and `LOAD` statements are kept in the source's `initializers`, so a source rebuilt from its spec, or derived from it, loads the extensions again.

Only code you run, or a source spec you write, can choose an extension. Files uploaded in the app and the connections users add there take no extension list: they load only the core extensions their kind of data needs, such as `httpfs` or `spatial`. An upload's connection is also locked down (`DuckDBSource.lock_down`): it refuses community and unsigned extensions, network access and configuration changes, and `load_extension` on a locked-down source raises rather than lifting the lock. Load extensions before you lock a source down.

## See also

- [Connect a SQL database](sql-databases.md): connect DuckDB, SQLite, PostgreSQL, Snowflake, BigQuery and other SQL engines.
- [Let people upload tables](uploads.md): allow users to upload CSV, Parquet, JSON and Excel files in the browser.
- [Ask questions in a notebook](../../get-started/notebook.md): query `lumen.read(...)` directly with `.ask(...)`.

!!! flowdash "In FlowDash's docs"
    Server options, project structure and node configuration are covered in FlowDash's docs. See [Serve a Project](https://panel-extensions.github.io/panel-flowdash/how-to/serve-project/) and [Configure Nodes](https://panel-extensions.github.io/panel-flowdash/how-to/configure-nodes/).
