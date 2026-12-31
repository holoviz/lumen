# Choose what the assistant may read

<div class="lumen-meta" markdown>
<span class="lumen-chip">:material-account-outline: Admin</span>
<span class="lumen-chip">:material-file-document-outline: flowdash.yaml · Data &gt; Tables</span>
</div>

<p class="lead">Control which tables the assistant can see and query, edit table and column descriptions and enrich them with an LLM from <strong>Data &gt; Tables</strong> or <code>flowdash.yaml</code>.</p>

!!! info "Before you start"
    You serve one or more sources with `lumen serve` and have a `flowdash.yaml` next to your data, or pass one with `--project`. Only admins can toggle assistant access, edit descriptions, refresh metadata or run LLM enrichment.

## Hide tables from the assistant in `flowdash.yaml`

Add a `catalog:` section keyed by source `ref`. Set `assistant: false` on any table the assistant should not list, describe or query:

```yaml title="flowdash.yaml"
catalog:
  flights:
    tables:
      planes:
        assistant: false
      raw_staging:
        assistant: false
```

Turning a table off in the catalog:

- Removes it from what the assistant lists and describes.
- Refuses any SQL the assistant tries to write against that table (including legacy table aliases and underlying stored tables read by a view definition).
- Still allows dashboards, manual Lumen nodes and the editor's component palette to read the table.

To hide a source or table from specific users or groups altogether (in dashboards as well as the assistant), add an `access:` rule under the source or table in `catalog:`. See [Control who sees which data](../share/access-rules.md).

If `catalog:` names a source or table the app does not currently serve, Lumen logs a warning at startup and preserves the entry in `flowdash.yaml`.

## Toggle tables in Data > Tables

Open **Data > Tables** (`/data`) in the sidebar. Every served source and table appears with its row count, column count, access badges and an **Assistant** switch.

Flip a table's **Assistant** switch in the table list or inside the table's detail drawer. Lumen writes the change to `flowdash.yaml` atomically and applies it to every open session immediately. Non-admins see the same catalog read-only (with chips showing whether assistant access is on or off).

<figure class="lumen-figure" markdown>
![Data Tables view showing sources, access badges, row and column counts and per-table Assistant switches](../../assets/images/connect-data/data-tables-light.webp#only-light){ .lumen-shot }
![Data Tables view showing sources, access badges, row and column counts and per-table Assistant switches](../../assets/images/connect-data/data-tables-dark.webp#only-dark){ .lumen-shot }
<figcaption>Data &gt; Tables shows every served source, access badges, row and column counts and per-table Assistant switches.</figcaption>
</figure>

## Add descriptions and enrich with an LLM

Good table and column descriptions help both analysts browsing **Data > Tables** and the assistant writing SQL.

1. Click a table row to open its drawer, or open the row's **⋮** menu.
2. Choose **Edit descriptions** to write a plain-language summary of what one row represents and describe individual columns, then save.
3. Choose **Enrich with LLM** (requires an agent model configured for the app and assistant access for the admin) to draft table and column descriptions automatically from the table's schema, statistics, existing descriptions and (when data sharing permits values) up to five sample rows. Review and edit the generated text before saving.
4. Choose **Refresh metadata** to drop cached table listings, schemas and statistics for a table or source after upstream schema changes.

Saved descriptions are stored in `uploads/descriptions.json` (beside `uploads/manifest.json`) rather than cluttering `flowdash.yaml`. They reload onto each source on startup and immediately invalidate the assistant's cached schema metadata and search cards so the next question sees the updated descriptions.

## See also

- [Set up a project for your team](../../get-started/project-setup.md): walkthrough of `flowdash.yaml` with `catalog:`, `metrics:` and personas.
- [Control who sees which data](../share/access-rules.md): restrict sources, tables, metrics and analyses by user or group.
- [Define shared metrics](metrics.md): give the assistant agreed definitions to prefer over ad-hoc SQL.

!!! flowdash "In FlowDash's docs"
    Group definitions, admin roles and project file structure are covered in FlowDash's docs. See [Manage Permissions](https://panel-extensions.github.io/panel-flowdash/how-to/manage-permissions/) and [Project File Reference](https://panel-extensions.github.io/panel-flowdash/reference/project-file/).
