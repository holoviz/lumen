# Let people upload tables

<div class="lumen-meta" markdown>
<span class="lumen-chip">:material-account-outline: Admin</span>
<span class="lumen-chip">:material-file-upload-outline: flowdash.yaml · --upload-dir</span>
</div>

<p class="lead">Let authorized users upload CSV, Parquet, JSON and Excel files through the <strong>Add data</strong> dialog, control file limits and storage, and register custom upload handlers in Python.</p>

!!! info "Before you start"
    You serve a Lumen FlowDash app with a `flowdash.yaml` project file (or pass `--project`). Non-admin uploads are off by default until an admin enables them; admins can always add data.

## Enable uploads in `flowdash.yaml` or Admin > Uploads

Add an `uploads:` section to `flowdash.yaml`, or toggle the same settings in **Admin > Uploads** (`/admin/uploads`) and click **Save**:

```yaml title="flowdash.yaml"
uploads:
  enabled: true
  groups: [analysts]         # empty or omitted: everyone who can open the app
  formats: [csv, parquet, xlsx]  # omitted: every registered available format
  max_mb: 100                # maximum file size in MB (default: 100)
```

| Key | Default | Meaning |
| --- | --- | --- |
| `enabled` | `false` | Shows the **Add data** button to allowed users in the dashboard bar, Ask home and **Data > Tables**. |
| `groups` | `[]` | Group names allowed to upload (admins can always upload). Leave empty to allow everyone who can open the app. |
| `formats` | All available | List of file extensions (without dots) accepted in the upload form. |
| `max_mb` | `100` | Maximum size per uploaded file in megabytes. |

## Choose where uploads are stored

By default, uploaded files and connected-source metadata are stored in an `uploads/` folder next to `flowdash.yaml` (or in the working directory). Pass `--upload-dir` to `lumen serve` (or `upload_dir=` to `build_routes`) to place it on a persistent volume:

```bash
lumen serve flowdash.yaml --upload-dir /var/lib/lumen/uploads
```

Each upload is saved in its own stable-ID directory as `data.<ext>` (never using the raw uploaded filename on disk), alongside `manifest.json` recording who uploaded it, when, and its checksum. Uploads are reloaded automatically whenever the app restarts.

Deleting an upload (permitted for its uploader or any admin) moves its folder to `uploads/.trash` for 30 days so recent backups stay consistent and accidental deletes can be recovered by an admin with `Uploads.recover`.

## Upload a file with Add data

When uploads are enabled, authorized users see an **Add data** button in the dashboard bar, on Ask home and in **Data > Tables** (`/data?add=1`).

1. Click **Choose a file** and pick a file from disk. For `.xlsx` workbooks, pick a single sheet or **All sheets, a table each**.
2. Set the **Table name** (this also becomes the source's `ref`) and optionally turn off **The assistant can use it** if the assistant should not read the table.
3. Inspect the preview of detected columns, types and sample values, then click **Add**.

The uploaded table appears immediately in **Data > Tables**, the component palette, Ask chips and every open session without a restart.

<figure class="lumen-figure" markdown>
![The Add data dialog showing file upload, table naming and data source options](../../assets/images/connect-data/add-data-dialog-light.webp#only-light){ .lumen-shot }
![The Add data dialog showing file upload, table naming and data source options](../../assets/images/connect-data/add-data-dialog-dark.webp#only-dark){ .lumen-shot }
<figcaption>The Add data dialog lets authorized users preview columns and sample values before adding a table to the app.</figcaption>
</figure>

## Supported formats and custom upload handlers

Lumen registers six built-in upload formats:

| Format | Extension | Notes |
| --- | --- | --- |
| CSV | `.csv` | Read directly by DuckDB |
| TSV | `.tsv` | Read directly by DuckDB |
| Parquet | `.parquet` | Read directly by DuckDB |
| JSON | `.json` | Parsed into tables and saved as Parquet in the upload directory |
| JSON Lines | `.jsonl` | Read directly by DuckDB |
| Excel | `.xlsx` | Requires `openpyxl`; one sheet or one table per sheet, saved as Parquet |

### Register a custom upload handler

To accept additional file types, write a handler with the signature `handler(context: dict, file: BinaryIO, alias: str, filename: str) -> Source | None`. `context` provides `path` (the stored `data.<ext>` path), `directory` (the upload's own directory for derived files) and `sheet` (for Excel).

Register it for one app with `build_routes(..., upload_handlers=...)`, for the whole process with `register_upload_handler`, or from an installed package via the `lumen.upload_handlers` entry point group:

=== "Per app (`build_routes`)"

    ```python
    from lumen.flowdash.app import build_routes
    from lumen.sources.duckdb import DuckDBSource

    def read_pipe_csv(context, file, alias, filename):
        path = str(context["path"]).replace("'", "''")
        return DuckDBSource(
            uri=":memory:",
            tables={alias: f"SELECT * FROM read_csv('{path}', delim='|')"},
        )

    routes = build_routes(
        db_path="dashboards.db",
        upload_handlers={"psv": read_pipe_csv},
    )
    ```

=== "Process-wide (`register_upload_handler`)"

    ```python
    from lumen.flowdash.uploads import register_upload_handler

    register_upload_handler(
        "psv",
        read_pipe_csv,
        label="Pipe-separated",
        requires=("duckdb",),
    )
    ```

=== "Package entry point (`pyproject.toml`)"

    ```toml
    [project.entry-points."lumen.upload_handlers"]
    psv = "my_package.uploads:read_pipe_csv"
    ```

Handlers passed to `build_routes(upload_handlers=...)` take precedence over entry points, which take precedence over built-in handlers. Any format whose `requires` modules are not installed is automatically omitted from the UI.

## See also

- [Let admins connect sources in the app](admin-sources.md): connect external databases and warehouses from **Add data** or **Admin > Sources**.
- [Choose what the assistant may read](catalog.md): manage assistant access and descriptions for uploaded tables.
- [Serve files and folders](files-and-folders.md): serve local files from the command line.

!!! flowdash "In FlowDash's docs"
    Group permissions and project file structure are covered in FlowDash's docs. See [Manage Permissions](https://panel-extensions.github.io/panel-flowdash/how-to/manage-permissions/) and [Project File Reference](https://panel-extensions.github.io/panel-flowdash/reference/project-file/).
