# Install and run Lumen

<div class="lumen-meta" markdown>
<span class="lumen-chip lumen-chip--primary">:material-clock-outline: 5 minutes</span>
<span class="lumen-chip">:material-key-outline: Needs Python 3.12+ and a model key (or Ollama)</span>
<span class="lumen-chip">:material-account-outline: All</span>
</div>

<p class="lead">Install Lumen, pick a model provider, serve a dataset from the command line and ask your first question in the browser.</p>

## Install Lumen { .step }

Lumen requires Python 3.12 or newer on Linux, macOS or Windows.

=== "pip"

    ```bash
    pip install lumen
    ```

=== "conda"

    ```bash
    conda install -c conda-forge lumen
    ```

!!! info "Installing the 2.0 pre-release"
    Until Lumen 2.0 is released, both `pip install lumen` and `conda install -c conda-forge lumen` install 1.x. Lumen 2.0 also requires an unreleased `panel-flowdash` whose frontend bundles build with `esbuild`, so install both from git with Node.js and `esbuild` on your `PATH`:

    ```bash
    pip install "panel-flowdash[agent] @ git+https://github.com/panel-extensions/panel-flowdash@b64ec738b07e88d8e6e92a2b714bb6f8412f15c5" \
      "lumen @ git+https://github.com/holoviz/lumen@branch_2.0"
    ```

    Or clone the repository and use [pixi](https://pixi.sh), which installs all dependencies together:

    ```bash
    git clone -b branch_2.0 https://github.com/holoviz/lumen
    cd lumen
    pixi run -e test-314 install
    ```

!!! note "Free-threaded Python"
    Free-threaded Python deployments (such as Python 3.14t) require `lxml >= 7.0.0b1` (currently a beta, which declares free-threading support; earlier 6.x releases re-enable the GIL) and `ruamel.yaml >= 0.19` without `ruamel.yaml.clib`. PyPI `ruamel.yaml` 0.19+ omits `ruamel.yaml.clib` by default, while conda-forge's `ruamel.yaml` package still pulls it:

    ```bash
    pip install --pre 'lxml>=7.0.0b1' 'ruamel.yaml>=0.19'
    ```

Add optional extras for extra databases, document chat, spatial formats or model SDKs:

| Extra | Adds |
| --- | --- |
| `sql` | SQLAlchemy for PostgreSQL, MySQL, SQLite and other SQL databases |
| `snowflake`, `bigquery`, `databricks`, `azure-sql` | Cloud data warehouse connectors |
| `xarray` | NetCDF, Zarr and HDF5 through xarray |
| `geo` | GeoJSON, GeoParquet, shapefiles and datashader |
| `docs` | Local and project PDF reading (`pypdfium2`, `pypdf`, `panel-pdf`) |
| `docs-tables` | Ruled table extraction from PDFs (`pdfplumber`) |
| `docs-ml` | Optional local ML second pass for borderless or merged PDF tables (`docling-slim`) |
| `mcp` | MCP server integration (`fastmcp`) |
| `ai-anthropic`, `ai-google`, `ai-mistralai`, `ai-ollama`, `ai-bedrock` | Provider SDKs beyond OpenAI and OpenAI-compatible endpoints |

```bash
pip install 'lumen[sql,docs]'
```

## Verify the installation { .step }

Check the installed version and subcommands from your terminal:

```bash
lumen --version
lumen serve --help
```

## Choose a model provider { .step }

Lumen's assistant runs through [pydantic-ai](https://ai.pydantic.dev) and uses `--agent-model provider:model`. OpenAI and OpenAI-compatible routers such as OpenRouter work with the base install; other providers need their SDK extra and API key.

=== "OpenAI"

    ```bash
    export OPENAI_API_KEY="sk-..."
    ```

    Model string: `openai:gpt-6-luna`

=== "Anthropic"

    ```bash
    pip install 'lumen[ai-anthropic]'
    export ANTHROPIC_API_KEY="sk-ant-..."
    ```

    Model string: `anthropic:claude-sonnet-5-5`

=== "OpenRouter"

    ```bash
    export OPENROUTER_API_KEY="sk-or-..."
    ```

    Model string: `openrouter:openai/gpt-6-luna`

=== "Google Gemini"

    ```bash
    pip install 'lumen[ai-google]'
    export GOOGLE_API_KEY="..."
    ```

    Model string: `google-gla:gemini-3.8-flash`

=== "Local (Ollama)"

    ```bash
    pip install 'lumen[ai-ollama]'
    ollama pull gpt-oss:20b
    ```

    Model string: `ollama:gpt-oss:20b` (no API key needed; see [Run on local models](../configuration/local_models.md))

Repeat `--agent-model` to show a model picker under the chat input, using `id=label` to give each entry a short name (the first one is the default). Leave `--agent-model` out to serve dashboards and the Data views without an assistant.

## Serve a dataset and open Ask { .step }

Point `lumen serve` at a file, folder, URL or database connection string and pass `--show` to open the browser:

=== "OpenAI"

    ```bash
    export OPENAI_API_KEY="sk-..."
    lumen serve https://datasets.holoviz.org/penguins/v1/penguins.csv \
      --agent-model openai:gpt-6-luna --show
    ```

=== "Anthropic"

    ```bash
    export ANTHROPIC_API_KEY="sk-ant-..."
    lumen serve https://datasets.holoviz.org/penguins/v1/penguins.csv \
      --agent-model anthropic:claude-sonnet-5-5 --show
    ```

=== "OpenRouter"

    ```bash
    export OPENROUTER_API_KEY="sk-or-..."
    lumen serve https://datasets.holoviz.org/penguins/v1/penguins.csv \
      --agent-model openrouter:openai/gpt-6-luna --show
    ```

=== "Local (Ollama)"

    ```bash
    lumen serve https://datasets.holoviz.org/penguins/v1/penguins.csv \
      --agent-model ollama:gpt-oss:20b --show
    ```

If a browser tab does not open automatically, visit `http://localhost:5006`.

<figure class="lumen-figure" markdown>
![The Ask home page serving penguins.csv with a question input, the penguins data chip and a Your data summary](../assets/images/get-started/ask-home-light.webp#only-light){ .lumen-shot }
![The Ask home page serving penguins.csv with a question input, the penguins data chip and a Your data summary](../assets/images/get-started/ask-home-dark.webp#only-dark){ .lumen-shot }
<figcaption>Ask opens on your served dataset, ready for plain-language questions.</figcaption>
</figure>

Try serving your own files or databases with the same command:

```bash
lumen serve sales.csv customers.parquet --agent-model openai:gpt-6-luna --show
lumen serve data/ --agent-model openai:gpt-6-luna --show
lumen serve sqlite:///warehouse.db --agent-model openai:gpt-6-luna --show
lumen serve postgresql://user:pass@localhost:5432/mydb --agent-model openai:gpt-6-luna --show
```

## Next steps

- [Your first answer and dashboard](first-dashboard.md): walk through the NYC flight operations example, check the SQL behind an answer and inspect the dataflow graph.
- [Set up a project for your team](project-setup.md): define shared metrics, catalog access rules and personas in `flowdash.yaml`.
- [Ask questions in a notebook](notebook.md): query data and inspect answers directly in Jupyter or Python.
- [Chat with a folder of PDFs](documents.md): ask questions about local PDFs with verified citations.
- [Choose models and providers](../configuration/llm_providers.md): configure multiple models, provider options and local servers.

!!! flowdash "In FlowDash's docs"
    Lumen runs on FlowDash for its app shell, editor and server options. See [Quickstart](https://panel-extensions.github.io/panel-flowdash/quickstart/) and [Serve a Project](https://panel-extensions.github.io/panel-flowdash/how-to/serve-project/).
