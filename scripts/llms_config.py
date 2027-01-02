"""
The llms.txt index of the Lumen docs, its markdown mirror, and the files
that go with it.

`python -m nbsite build-llms --config scripts/llms_config.py` writes the
mirror and llms.txt. `python scripts/llms_config.py` then adds the
Examples and the Optional links to llms.txt, and writes api-list.txt (the
public API, one line each), llms-small.txt (the essentials) and
llms-full.txt (the indexed pages joined), for tools that read one file.
"""

import inspect
import re
import tomllib

from pathlib import Path

from nbsite.scripts import LlmsBuildConfig, LlmsSection, MarkdownSource

ROOT = Path(__file__).parent.parent
DOCS_DIR = ROOT / "docs"
BUILTDOCS_DIR = ROOT / "builtdocs"
OUTPUT_DIR = BUILTDOCS_DIR / "markdown"

# Absolute, so the links work wherever the index is read from; the dev
# deploy rewrites site_url to the staging site before building
SITE_URL = tomllib.loads((ROOT / "zensical.toml").read_text(encoding="utf-8"))["project"]["site_url"]
MARKDOWN_URL = f"{SITE_URL}markdown"
RAW_URL = "https://raw.githubusercontent.com/holoviz/lumen/main"

SUMMARY = f"""\
> HoloViz Lumen answers questions about your data in plain English from Python. It writes the SQL, runs it locally on DuckDB, xarray or your database, and returns the answer with its data, SQL and a chart or map. It works with any LLM, including local models, and every step is shown and editable.

```python
import lumen
answer = lumen.read("sales.csv").ask("Which region grew fastest last quarter?")
answer.value, answer.sql, answer.data, answer.chart
```

Things to remember when writing code with Lumen:

- `ask` needs an LLM: pass `llm=`, set a provider key such as `OPENAI_API_KEY`, or call `lumen.notebook.configure(llm=...)`. `lumen.ai.llm.Kilo()` serves free models with no account. Without any of these, `ask` raises "No LLM provider found".
- `pip install lumen` covers OpenAI and OpenAI-compatible providers (Ollama, OpenRouter, Kilo); Groq needs `pydantic-ai-slim[groq]`. Anthropic, Google and Mistral need `lumen[ai-anthropic]`, `lumen[ai-google]` or `lumen[ai-mistralai]`; xarray, NetCDF and Zarr data need `lumen[xarray]`; maps want `lumen[geo]`.
- `lumen.read` takes paths, URLs, DataFrames, pyarrow Tables, xarray Datasets, GeoDataFrames and DuckDB connections. A dict names the tables and puts them in one source, so a question can join them; a ready-made Source cannot go in the dict.
- Check `answer.status` before using the result: "success" or "error" (`answer.error` says why).
- Queries run locally; prompts get schema and sample values. `lumen.notebook.configure(share="schema")` or `"none"` sends less, and `mask_pii=True` withholds personal-data columns.
- An answer holds at most 1,000,000 rows; `answer.truncated_at` says when it was cut, and `lumen.notebook.configure(max_rows=...)` changes the cap.
- In code that already runs an event loop, use `await source.aask(...)`. Follow-ups that build on earlier answers use `chat = source.chat()` and `chat.ask(...)`.
- `answer.code` is Lumen code that rebuilds the answer with no LLM.
- `lumen serve data.csv` (or `lumen serve flowdash.yaml data.csv`) opens the data in a FlowDash app.

## Agent quick start

- [Lumen for LLMs]({MARKDOWN_URL}/reference/lumen_for_llms.md): the smallest working example, the API at a glance and the errors people hit with their fixes
- [API list]({SITE_URL}api-list.txt): every public function, method and attribute of the notebook API, one line each
- [Essentials]({SITE_URL}llms-small.txt): this summary, the cheat sheet and the API list in one file
- [Complete documentation]({SITE_URL}llms-full.txt): every page indexed here except the optional ones, in one file"""

#: Section title, its description, and its pages as path -> (label, what the page is for).
#: nbsite sorts a section's links by path, so a page that must come first gets its own section.
#: The API reference pages are mkdocstrings directives with no text of their own, so they are
#: left out; api-list.txt gives the notebook API instead.
SECTIONS = {
    ("Start here", "Install Lumen, run the app, build your first dashboard, or ask from a notebook or PDF folder."): {
        "get-started/install.md": ("Install and run Lumen", "install Lumen, pick a model provider and open Ask"),
        "get-started/first-dashboard.md": (
            "Your first answer and dashboard",
            "serve NYC flights, ask a question, check its steps and SQL, add to a dashboard and inspect the graph",
        ),
        "get-started/project-setup.md": (
            "Set up a project for your team",
            "flowdash.yaml metrics, catalog access rules, personas, seed.py and headless check.py",
        ),
        "get-started/notebook.md": (
            "Ask questions in a notebook",
            "lumen.read(...).ask(...): answers, SQL, data, charts, follow-up chats and data sharing settings",
        ),
        "get-started/documents.md": (
            "Chat with a folder of PDFs",
            "lumen serve --documents with verified quotes, numbered sources and citation inspection",
        ),
        "reference/notebook.md": (
            "Notebook API",
            "source.overview, ask_many, source.check, cassettes, spatial/gridded queries, front ends and data sharing",
        ),
    },
    ("Set up", "Pick an LLM and connect your data sources."): {
        "how-to/models/providers.md": (
            "Choose models and providers",
            "configure pydantic-ai models with --agent-model, the model picker, flowdash.yaml ai: and Python",
        ),
        "how-to/models/local-models.md": (
            "Run on local models",
            "run Lumen's assistant on Ollama, configure context length and review local model benchmarks",
        ),
        "how-to/models/evaluate.md": (
            "Evaluate the assistant",
            "replay dashboard scenarios, run SQL eval suites and check offline document retrieval and citations",
        ),
        "how-to/data/files-and-folders.md": (
            "Serve files and folders", "CSV, Parquet, JSON, folders, URLs, geospatial files, xarray grids, lumen.read and source/table naming",
        ),
        "how-to/data/sql-databases.md": (
            "Connect a SQL database", "DuckDB, SQLite, PostgreSQL, MySQL, Snowflake, BigQuery, Databricks, DuckDB initializers and table statistics",
        ),
        "how-to/data/admin-sources.md": (
            "Let admins connect sources in the app", "Admin > Sources connectors, encrypted credentials and outbound host/path rules",
        ),
        "how-to/data/catalog.md": (
            "Choose what the assistant may read", "catalog: section, per-table assistant switches, descriptions and LLM enrichment",
        ),
        "how-to/data/metrics.md": (
            "Define shared metrics", "metrics: section with measures, dimensions, grains, parameters, SQL metrics and startup checks",
        ),
        "how-to/data/dbt-metrics.md": (
            "Use dbt Semantic Layer metrics", "metrics: dbt: configuration, compiled SQL vs structured metrics and caching",
        ),
        "how-to/data/uploads.md": (
            "Let people upload tables", "uploads: section, --upload-dir, Add data dialog and custom upload handlers",
        ),
    },
    ("Chat with data and documents", "Ask, check answers and citations, and work with documents."): {
        "how-to/chat/check-an-answer.md": (
            "Ask and check an answer", "Home and Explore, steps and retries, SQL and trace, refining, KPI cards and ratings",
        ),
        "how-to/chat/add-pdfs.md": ("Add PDFs to a project", "uploads, local folders and remote stores, background syncs, local OCR and semantic search"),
        "how-to/chat/check-a-citation.md": ("Check a citation", "inline source numbers, the citation popover, the split PDF inspector and report comparisons"),
        "how-to/chat/read-pdf-tables.md": ("Read tables from PDFs", "PDFTables extraction, verified cell citations, review and publishing tables to Data"),
        "how-to/chat/documents-in-python.md": ("Ask about documents from Python", "DocumentAgentSession, JobQueue publishing, SyncJob and IndexedLibrary"),
        "how-to/chat/decisions.md": ("Decide over the rows of a table", "yes/no, multiple-choice and scored questions per row with decide_rows or a Decide node"),
    },
    ("Dashboards and reports", "Build dashboards and reports from Lumen's nodes."): {
        "how-to/dashboards/large-point-maps.md": (
            "Plot hundreds of millions of points", "DatashaderLayer maps of every row and brushing them to filter the dashboard",
        ),
        "how-to/dashboards/reports.md": ("Write a report with live numbers", "prose filled from SQL and metric nodes, exports and scheduled sends"),
    },
    ("Share, permissions and deploy", "Access control, sign-in, hosted documents and cloud deployment."): {
        "how-to/share/access-rules.md": (
            "Control who sees which data",
            "access: rules on catalog sources, tables, metrics and analyses, inheritance, SQL guardrails and check.py",
        ),
        "how-to/share/sign-in.md": (
            "Sign in and share",
            "basic auth for trials, OAuth for teams, cookie secrets and naming the first admin",
        ),
        "how-to/share/signed-in-documents.md": (
            "Enable documents for signed-in users",
            "documents: section in flowdash.yaml, roots, uploads, collection access, trash and retention",
        ),
        "how-to/share/hosted-pdf-queue.md": (
            "Run a hosted PDF queue",
            "rootless Podman parser image, PodmanLauncher limits, PDF byte-range endpoint and OutboundPolicy",
        ),
        "how-to/share/deploy.md": (
            "Deploy to a cloud host",
            "container image with Litestream SQLite replication, secrets, OAuth redirect and Cloud Run deploy",
        ),
    },
    ("Customize and extend", "Add analyses, sources, tools, custom agents, components and embedded servers."): {
        "how-to/extend/analyses.md": ("Write an analysis", "Analysis subclasses, --analysis, Lumen/analysis nodes and access rules"),
        "how-to/extend/sources.md": ("Add a source type", "Source and BaseSQLSource subclasses, admin connectors and upload handlers"),
        "how-to/extend/tools.md": ("Give the assistant tools", "MCP servers, Data Integrations, Tool nodes, approvals and agent_toolsets"),
        "how-to/extend/assistant.md": ("Customize the assistant", "agent_instructions, create_agent, dashboard_tools, Explore agent and AgentSession"),
        "how-to/extend/components.md": ("Add your own components", "component_libraries, __flowdash_agent_tools__ and the extension Copier template"),
        "how-to/extend/embed.md": ("Embed Lumen in your app", "build_routes, build_project_routes, url_prefix, mount and hosted PDF range routes"),
    },
    ("Concepts", "How Lumen relates to FlowDash and where queries run."): {
        "concepts/lumen-and-flowdash.md": (
            "Lumen and FlowDash", "what FlowDash provides, what Lumen adds, and what 2.0 removed from 1.x",
        ),
        "concepts/queries.md": ("Queries run where the data lives", "one query per view in the source's engine, when rows are fetched, row caps and query time limits"),
    },
    ("Reference", "The lumen command and the nodes dashboards are built from."): {
        "reference/cli.md": ("Command line", "lumen serve and lumen run: every Lumen option, the common server options and exit codes"),
        "reference/nodes.md": ("Lumen nodes", "every Lumen node's ports and config, previews, brushing, global filters and config checks"),
    },
    ("Optional", "Background and contribution docs, safe to skip."): {
        "faq.md": ("FAQ", "common questions"),
        "examples/index.md": ("Examples", "example projects and what they show"),
        "contributing.md": ("Contributing", "repository setup and workflow for changing Lumen itself"),
    },
}

#: Runnable examples, raw so an agent can read them whole
EXAMPLES = {
    "examples/notebooks/ask_in_a_notebook.ipynb": "read data, ask, follow up, chat and export, on the penguins data",
    "examples/notebooks/maps_and_grids.ipynb": "maps, gridded xarray data and spatial questions",
}

#: Links outside the docs tree for the Optional section
OPTIONAL_LINKS = {
    "Release notes": ("https://github.com/holoviz/lumen/releases", "what changed in each version"),
    "What reaches the model": (
        f"{MARKDOWN_URL}/reference/notebook.md",
        "its sharing section: what prompts contain, and the share and mask_pii settings that limit it",
    ),
}


def _section(title: str, description: str, pages: dict[str, tuple[str, str]]) -> LlmsSection:
    pages = {Path(path): page for path, page in pages.items()}
    return LlmsSection(
        title=title,
        description=description,
        path_prefix=Path("."),
        path_filter=pages.__contains__,
        label_builder=lambda path: pages[path][0],
        description_builder=lambda path: pages[path][1],
    )


CONFIG = LlmsBuildConfig(
    project_title="HoloViz Lumen",
    project_description=SUMMARY,
    markdown_root=OUTPUT_DIR,
    llms_output_path=BUILTDOCS_DIR / "llms.txt",
    markdown_base_url=MARKDOWN_URL,
    sources=(MarkdownSource(source_dir=DOCS_DIR, output_dir=OUTPUT_DIR, exclude_files=(Path("releases.md"),)),),
    sections=tuple(_section(title, description, pages) for (title, description), pages in SECTIONS.items()),
)


def _first_paragraph(doc: str | None) -> str:
    text = " ".join(inspect.cleandoc(doc or "").split("\n\n")[0].split())
    # Sphinx roles such as :func:`chat` read as plain code
    return re.sub(r":\w+:`([^`]+)`", r"`\1`", text)


def _signature(obj) -> str:
    # Annotations come quoted, and an unset default prints its object address
    return re.sub(r"<object object at 0x[0-9a-f]+>", "unset", str(inspect.signature(obj)).replace("'", ""))


def api_list() -> str:
    """The notebook API, one line per function, method or attribute, from its docstrings."""
    # Deferred: the build-llms step reads this module without needing Lumen importable
    import param

    import lumen
    import lumen.notebook

    from lumen.notebook import Answer, Chat
    from lumen.pipeline import Pipeline
    from lumen.sources import Source

    def entry(owner: str, name: str, obj) -> str:
        if isinstance(obj, property):
            return f"- `{owner}.{name}`: {_first_paragraph(obj.__doc__)}"
        return f"- `{owner}.{name}{_signature(obj)}`: {_first_paragraph(obj.__doc__)}"

    lines = ["# HoloViz Lumen: notebook API", "", "Each public function, method and attribute, from its docstring.", ""]
    groups = {
        "lumen": (lumen, ["read"]),
        "lumen.notebook": (lumen.notebook, ["ask", "aask", "ask_many", "aask_many", "chat", "configure", "clear_cache"]),
        "Source": (Source, ["ask", "aask", "ask_many", "aask_many", "chat", "check", "describe", "overview"]),
        "Pipeline": (Pipeline, ["ask", "aask", "ask_many", "aask_many"]),
        "Chat": (Chat, ["ask", "aask", "to_html", "to_notebook"]),
    }
    for owner, (obj, names) in groups.items():
        lines += [f"## {owner}", ""] + [entry(owner, name, inspect.getattr_static(obj, name)) for name in names] + [""]
    lines += ["## Answer", ""]
    lines += [f"- `Answer.{name}`: {_first_paragraph(Answer.param[name].doc)}" for name in sorted(Answer.param) if name != "name"]
    methods = sorted({
        name for cls in Answer.__mro__[:Answer.__mro__.index(param.Parameterized)]
        for name, obj in vars(cls).items()
        if not name.startswith("_") and (isinstance(obj, property) or inspect.isfunction(obj))
    })
    lines += [entry("Answer", name, inspect.getattr_static(Answer, name)) for name in methods]
    return "\n".join(lines) + "\n"


def write_extras() -> None:
    """Add the Examples and the Optional links to llms.txt, and write api-list.txt, llms-small.txt and llms-full.txt."""
    llms = CONFIG.llms_output_path
    examples = ["## Examples", "", "Runnable notebooks.", ""] + [
        f"- [{Path(path).stem.replace('_', ' ').capitalize()}]({RAW_URL}/{path}): {description}"
        for path, description in EXAMPLES.items()
    ]
    optional = [f"- [{label}]({url}): {description}" for label, (url, description) in OPTIONAL_LINKS.items()]
    text = llms.read_text(encoding="utf-8").replace(
        f"All documentation is available as markdown files under {MARKDOWN_URL}/.",
        f"Every page below is markdown. Any other docs page is too: take its path under {SITE_URL} "
        f"and fetch it under {MARKDOWN_URL}/ ending in `.md`.",
    )
    head, optional_section = text.split("## Optional", 1)
    llms.write_text(
        head + "\n".join(examples) + "\n\n## Optional" + optional_section.rstrip("\n") + "\n" + "\n".join(optional) + "\n",
        encoding="utf-8",
    )
    print(f"Added examples and optional links to {llms}")

    api = api_list()
    (BUILTDOCS_DIR / "api-list.txt").write_text(api, encoding="utf-8")
    cheat_sheet = (OUTPUT_DIR / "reference" / "lumen_for_llms.md").read_text(encoding="utf-8").strip()
    (BUILTDOCS_DIR / "llms-small.txt").write_text(
        f"# {CONFIG.project_title}\n\n{SUMMARY}\n\n---\n\n{cheat_sheet}\n\n---\n\n{api}", encoding="utf-8",
    )

    parts = [f"# {CONFIG.project_title}\n\n{SUMMARY}\n"]
    for (title, _), pages in SECTIONS.items():
        if title == "Optional":
            continue
        for path in pages:
            page = OUTPUT_DIR / path
            parts.append(f"\n---\n\nSource: {MARKDOWN_URL}/{path}\n\n{page.read_text(encoding='utf-8').strip()}\n")
    (BUILTDOCS_DIR / "llms-full.txt").write_text("".join(parts), encoding="utf-8")
    print(f"Generated api-list.txt, llms-small.txt and llms-full.txt in {BUILTDOCS_DIR}")


if __name__ == "__main__":
    write_extras()
