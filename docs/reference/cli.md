# Command line

<div class="lumen-meta" markdown>
<span class="lumen-chip">:material-book-outline: Reference</span>
<span class="lumen-chip">:material-console: lumen serve · lumen run</span>
</div>

<p class="lead">The <code>lumen</code> command serves data in the FlowDash app with <code>lumen serve</code> and runs a saved dashboard without a server with <code>lumen run</code>.</p>

| Command | What it does |
| --- | --- |
| `lumen serve` | Serves data files, folders, URLs and connection strings, and a project file, in a FlowDash app. `lumen` on its own runs `lumen serve`. |
| `lumen run` | Runs a dashboard file without a page or a model and reports each node. |
| `lumen --version` | Prints Lumen's version. |

`lumen <command> --help` lists every option of a command.

## lumen serve

``` bash
lumen serve [OPTIONS] [DATA-OR-PROJECT ...]
```

``` bash
lumen serve penguins.csv
lumen serve flowdash.yaml penguins.csv --agent-model openai:gpt-6-luna --show
```

The arguments are data files, folders, URLs, `duckdb://` and SQLAlchemy connection strings, and at most one project file. A `.yaml` or `.yml` argument is the project file. Without data the app serves the project's catalog, saved dashboards and uploads. [Serve files and folders](../how-to/data/files-and-folders.md) and [Connect a SQL database](../how-to/data/sql-databases.md) cover what each kind of argument becomes.

The server listens on `localhost:5006` unless you pass `--port` or `--address`. When no project file names an admin, it prints a one-time link that makes whoever opens it the project's admin.

### Lumen options

| Option | What it does |
| --- | --- |
| `--project FILE` | The project file (`flowdash.yaml`) whose sections configure the app: its catalog, metrics, analyses, access rules and models. Giving it as a YAML argument does the same. Without either, `flowdash.yaml` next to the data files, or else in the working directory, is read if there is one. Serve one project file at a time. |
| `--agent-model MODEL[=LABEL]` | A pydantic-ai model for Lumen's agent, e.g. `openai:gpt-6-luna`. Repeat it, or separate models with commas, to let people pick the model in the chat; the first is the default and `=LABEL` names a model in the picker. Without it, or models in the project file's `ai:` section, the app has no agent. See [Choose models and providers](../how-to/models/providers.md). |
| `--db-path DB_PATH` | The SQLite database dashboards, reports and chats are saved in. Defaults to `dashboards.db` in the working directory. |
| `--upload-dir DIR` | Where files people upload are kept. Defaults to an `uploads` folder next to the project file, or in the working directory without one. Uploads stay off until an admin turns them on; see [Let people upload tables](../how-to/data/uploads.md). |
| `--analysis MODULE[:NAME]` | An analysis dashboards and the agent may run, as `module:Name` or `path/to/file.py:Name`, or a module or file alone for every analysis it defines. Repeat it for more. See [Write an analysis](../how-to/extend/analyses.md). |
| `--documents DIR` | Serves a locked-down chat about the PDFs in one trusted local folder instead of the app. It needs exactly one `--agent-model`, runs on `127.0.0.1` and accepts no other option than `--port` and `--show`, and refuses to start in a directory with a `flowdash.yaml`. See [Chat with a folder of PDFs](../get-started/documents.md). |

### Server options

`lumen serve` takes Panel's server options too. These are the ones Lumen's guides use:

| Option | What it does |
| --- | --- |
| `--port PORT` | The port to listen on, 5006 by default. |
| `--address ADDRESS` | The address to listen on. |
| `--show` | Opens the app in a browser. |
| `--prefix PREFIX` | Serves the app and its endpoints below a URL prefix. |
| `--num-procs N` | Runs the server in N worker processes. |
| `--basic-auth BASIC_AUTH` | Asks for a password, or the users and passwords in a file; see [Sign in and share](../how-to/share/sign-in.md#basic-auth-for-trials-and-demos). |
| `--oauth-provider OAUTH_PROVIDER`, `--oauth-redirect-uri OAUTH_REDIRECT_URI` | Signs people in with an OAuth provider; see [Sign in and share](../how-to/share/sign-in.md#oauth-for-teams). |
| `--cookie-secret COOKIE_SECRET` | Signs the session cookies, needed with sign-in. |
| `--use-xheaders`, `--allow-websocket-origin HOST[:PORT]` | Trust a proxy's forwarded headers and accept the app's public host, behind a load balancer; see [Deploy to a cloud host](../how-to/share/deploy.md). |
| `--log-level LOG-LEVEL` | How much the server logs, e.g. `debug`. |

[Panel's `panel serve` reference](https://panel.holoviz.org/how_to/server/commandline.html) describes the rest.

The Lumen AI explorer of Lumen 1.x and its `lumen-ai serve` command are removed. `lumen serve` refuses the explorer's options (`--provider`, `--api-key`, `--provider-endpoint`, `--model`, `--model-kwargs`, `--temperature`, `--agents` and the rest) with a message naming them, and never prints the values given with them. [What's removed in 2.0](../concepts/lumen-and-flowdash.md#whats-removed-in-20) lists what went with them.

## lumen run

``` bash
lumen run [--param NAME=VALUE] [--source REF=DATA] [--json] [--rows ROWS] DASHBOARD
```

`lumen run` loads a dashboard file in FlowDash's YAML format, the file a dashboard's **Download** writes, binds its data, checks the data against the dashboard's schema contracts and computes every node, with no server, page or model. Use it in CI or a scheduled job to check that a dashboard still works on today's data.

| Option | What it does |
| --- | --- |
| `DASHBOARD` | The dashboard file. |
| `--param NAME=VALUE` | Binds a parameter the dashboard declares. A source parameter takes a file, folder, URL or connection string, or `table=path` entries separated by commas. Repeat it for more. |
| `--source REF=DATA` | Gives the source and table nodes naming `REF` the data `DATA`, read like a source parameter. Repeat it for more. |
| `--json` | Writes the report as JSON instead of text. |
| `--rows ROWS` | How many rows of each output the JSON report shows, 5 by default. |

A dashboard with one source node and one SQL node, saved as `mass.yaml`:

``` yaml title="mass.yaml"
flowdash: 4
nodes:
  penguins:
    component: Lumen/source
    config: {ref: penguins}
  by_species:
    component: Lumen/sql
    config:
      table: by_species
      sql: |
        SELECT species, AVG(body_mass_g) AS mass
        FROM penguins GROUP BY species ORDER BY species
edges:
  - {from: penguins.source, to: by_species.source}
```

``` bash
lumen run mass.yaml --source penguins=penguins.csv
```

``` text
penguins    ok
by_species  ok  result: 3 rows x 2 columns
```

With `--json` the report has a `status` and, per node, its component, status and outputs: a table's row count, column types and first `--rows` rows. The exit code says how the run went:

| Exit code | Status | Meaning |
| --- | --- | --- |
| 0 | `ok` | Every node computed. |
| 1 | `failed` | At least one node failed; the report says which and why. |
| 2 | `contract` | The data does not match what the dashboard was built on, e.g. a missing column. The report lists the problems and the questions of the turns that made the affected nodes, to ask again of the new data. |
| 3 | `usage` | The file is not a dashboard, a value is malformed, or a source is not bound, e.g. `Bind the data of the dashboard's sources: --source penguins=<data>.` |

[Set up a project for your team](../get-started/project-setup.md#verify-every-dashboard-headlessly-with-checkpy) validates a project's dashboards headlessly from Python, as each persona.

!!! flowdash "In FlowDash's docs"
    The dashboard file format, parameters and `flowdash serve` are covered in FlowDash's docs. See [Dashboard YAML Format](https://panel-extensions.github.io/panel-flowdash/reference/dashboard-yaml/) and [Serve a Project](https://panel-extensions.github.io/panel-flowdash/how-to/serve-project/).
