# Add a source type

<div class="lumen-meta" markdown>
<span class="lumen-chip">:material-account-outline: Developer</span>
<span class="lumen-chip">:material-file-code-outline: Python</span>
</div>

<p class="lead">Subclass <code>Source</code> or <code>BaseSQLSource</code> for a custom data backend, and optionally register an admin connector or file upload handler so teams can connect it from the app.</p>

!!! note "Before you start"
    You know how to serve existing files and databases with Lumen. Check [Connect a SQL database](../data/sql-databases.md) first: DuckDB, SQLAlchemy, Snowflake, BigQuery, S3, MotherDuck, Databricks, ClickHouse and Trino are already built in.

## Subclass `Source`

For a non-SQL data backend (an HTTP API, an object store format or a computed dataset), subclass `lumen.sources.base.Source`, set a unique `source_type`, and implement `get_tables()` and `get(table, **query)`. Decorate `get` with `@cached` to enable Lumen's memory and optional `cache_dir` caching.

```python title="my_source.py"
import pandas as pd
import param

from lumen.sources.base import Source, cached


class MetricsAPISource(Source):
    """Read summary tables from an internal JSON endpoint or local store."""

    endpoint = param.String(default="https://metrics.example.internal", doc="Base URL.")

    api_token = param.String(default="", doc="Bearer token for the endpoint.")

    source_type = "metrics_api"

    def get_tables(self) -> list[str]:
        return ["daily_active", "signups"]

    @cached
    def get(self, table: str, **query) -> pd.DataFrame:
        if table == "daily_active":
            return pd.DataFrame({
                "day": pd.to_datetime(["2026-01-01", "2026-01-02"]),
                "users": [1240, 1315],
            })
        if table == "signups":
            return pd.DataFrame({
                "day": pd.to_datetime(["2026-01-01", "2026-01-02"]),
                "count": [48, 63],
            })
        raise KeyError(f"Unknown table {table!r}")
```

Optional overrides for richer metadata and faster schema inspection:

- `_load_schema(self, table, limit, shuffle)`: return `{col: json_schema_dict}` without fetching the whole table when your backend can inspect types cheaply.
- `_get_table_metadata(self, tables)`: return `{table: {"description": ..., "columns": {col: {"description": ...}}}}` so the assistant and **Data > Tables** show table and column descriptions automatically.

## Subclass `BaseSQLSource` for SQL engines

When your backend speaks SQL, subclass `lumen.sources.base.BaseSQLSource` instead so Lumen can push filters, SQL nodes, metrics and schema queries directly into the engine.

Set `dialect` to the [sqlglot](https://sqlglot.com) dialect name (such as `"duckdb"`, `"postgres"`, `"snowflake"` or `"bigquery"`), and implement `get_tables()`, `execute()`, `get_sql_expr()`, `create_sql_expr_source()` and `get()`:

```python title="my_sql_source.py"
import sqlite3

from pathlib import Path

import pandas as pd
import param

from lumen.sources.base import BaseSQLSource, cached
from lumen.transforms.sql import SQLFilter


class ReadOnlySQLiteSource(BaseSQLSource):
    """Minimal read-only SQL source over a local SQLite database file."""

    path = param.String(doc="Path to the SQLite database file.")

    tables = param.ClassSelector(default=None, class_=(list, dict))

    dialect = "sqlite"

    source_type = "readonly_sqlite"

    def __init__(self, **params):
        super().__init__(**params)
        uri = f"{Path(self.path).resolve().as_uri()}?mode=ro"
        self._conn = sqlite3.connect(uri, uri=True, check_same_thread=False)

    def get_tables(self) -> list[str]:
        if isinstance(self.tables, dict):
            return list(self.tables)
        if isinstance(self.tables, list):
            return list(self.tables)
        rows = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') ORDER BY name"
        ).fetchall()
        return [name for (name,) in rows]

    def execute(self, sql_query: str, params=None, *args, **kwargs) -> pd.DataFrame:
        return pd.read_sql_query(sql_query, self._conn, params=params)

    def get_sql_expr(self, table: str | dict) -> str:
        if isinstance(self.tables, dict) and table in self.tables:
            return self.tables[table]
        return f'SELECT * FROM "{table}"'

    def create_sql_expr_source(self, tables: dict[str, str], params=None, **kwargs):
        return type(self)(
            path=self.path,
            tables=tables,
            table_params=params or {},
            **kwargs,
        )

    @cached
    def get(self, table: str, **query) -> pd.DataFrame:
        query.pop("__dask", None)
        sql_expr = self.get_sql_expr(table)
        sql_transforms = query.pop("sql_transforms", [])
        if query:
            sql_transforms = [SQLFilter(conditions=list(query.items()))] + sql_transforms
        for transform in sql_transforms:
            sql_expr = transform.apply(sql_expr)
        return self.fetch(sql_expr, self.table_params.get(table))
```

If your engine can cancel a running query on timeout, set `cancels_queries = True` and override `execute_with_timeout(self, sql_query, timeout, fetch=False)`. Lumen then uses `LIMIT 0` probes to validate SQL node queries live in the editor.

## Register and serve the source

Importing the class registers its `source_type` automatically with `Source.from_spec({"type": "metrics_api", ...})` via `param.concrete_descendents`.

To serve the source in a FlowDash app, pass an instance to `build_routes`, put it in `editor_options["context"]["lumen.sources"]`, or bind it dynamically with `bind_source`:

=== "`build_routes`"

    ```python
    import panel as pn

    from lumen.flowdash.app import build_routes
    from my_source import MetricsAPISource

    source = MetricsAPISource(name="metrics_api")
    routes = build_routes([source], db_path="dashboards.db")
    pn.serve(routes, port=5077, show=False)
    ```

=== "`bind_source`"

    ```python
    from lumen.flowdash import bind_source, unbind_source

    bind_source(editor, MetricsAPISource(), "metrics_api")
    # Remove it later:
    unbind_source(editor, "metrics_api")
    ```

## Register an admin connector

To let admins connect your source from **Data > Tables > Add data** without writing Python, register a `Connector` with `lumen.flowdash.connectors.register_connector`.

```python title="my_connector.py"
from lumen.flowdash.connectors import Connector, Field, register_connector
from my_source import MetricsAPISource


def _build_metrics_api(values: dict[str, str]) -> MetricsAPISource:
    return MetricsAPISource(endpoint=values["endpoint"], api_token=values["api_token"])


def _describe_metrics_api(values: dict[str, str]) -> str:
    return values.get("endpoint", "")


METRICS_API = register_connector(Connector(
    name="metrics_api",
    label="Metrics API",
    fields=(
        Field("endpoint", "Endpoint URL", required=True, placeholder="https://metrics.example.internal"),
        Field("api_token", "API token", secret=True, required=True),
    ),
    build=_build_metrics_api,
    describe=_describe_metrics_api,
    location_fields=("endpoint",),
    hosts=("endpoint",),
    group="APIs",
    hint="The API token is stored encrypted, or write ${FLOWDASH_CONNECTOR_...} to read it from the environment.",
))
```

`Connector` handles credential safety for you:

- Fields with `secret=True` are encrypted with FlowDash's secret store (requiring `FLOWDASH_SECRET_KEY` on signed-in servers) or kept as `${VARIABLE}` references matching `FLOWDASH_CONNECTOR_SECRET_ENV_VARS` (default `FLOWDASH_CONNECTOR_*`).
- `location_fields` ensures stored secrets are never reused silently if an admin changes where the connector points.
- `hosts` runs FlowDash's outbound host check on signed-in servers before connecting.
- `requires` and `extra` check optional driver imports and show an install hint when missing.

## Add a custom file upload handler

To let users upload a custom file format (such as `.h5ad` or a domain binary format) through **Add data**, register an upload handler returning a `Source`:

```python
from lumen.flowdash.uploads import register_upload_handler
from lumen.sources.base import InMemorySource


def read_tsv_custom(context, file, alias, filename):
    import pandas as pd

    df = pd.read_csv(context["path"], sep="\t")
    return InMemorySource(tables={alias: df})


register_upload_handler("dat", read_tsv_custom, label="Custom DAT")
```

For an installable package, advertise the handler via the `lumen.upload_handlers` entry point group in `pyproject.toml`:

```toml title="pyproject.toml"
[project.entry-points."lumen.upload_handlers"]
dat = "my_lumen_ext.uploads:read_tsv_custom"
```

You can also pass per-app handlers directly with `build_routes(..., upload_handlers={"dat": read_tsv_custom})`.

## See also

- [Add your own components](components.md) to package custom sources, connectors and upload handlers with the Panel Extension Copier Template.
- [Embed Lumen in your app](embed.md) for serving `build_routes` in Python.

!!! flowdash "In FlowDash's docs"
    Connecting sources through the admin UI and storing encrypted secrets are shared with FlowDash. See [Let Admins Connect Data Sources](https://panel-extensions.github.io/panel-flowdash/how-to/connect-sources/) and [Project File Reference](https://panel-extensions.github.io/panel-flowdash/reference/project-file/).
