# :material-graph: FlowDash app

`lumen serve` serves your data in a [FlowDash](https://github.com/panel-extensions/panel-flowdash) app. Dashboards in it are graphs of Lumen nodes: a source, tables, filters, SQL queries, data tables and Vega-Lite charts, wired to each other and to FlowDash's widgets.

## Launch

``` bash
lumen serve penguins.csv
lumen serve flowdash.yaml penguins.csv  # with a project file
```

The data arguments are files, folders, URLs, `duckdb://` and SQLAlchemy connection strings. A YAML path is the app's project file. The usual Panel serve options such as `--port` and `--show` apply.

| Option | Meaning |
| --- | --- |
| `--db-path PATH` | The SQLite database dashboards are saved in; `dashboards.db` in the working directory by default. |
| `--project FILE` | The project file whose sections configure the app, e.g. its [metrics](#metrics); the same as giving it as a YAML path. Without either, `flowdash.yaml` next to the data files, or else in the working directory, is read if there is one. |
| `--agent-model MODEL[=LABEL]` | A pydantic-ai model, e.g. `openai:gpt-6-luna`, for Lumen's FlowDash agent. Repeat it to let people pick the model below the chat's input; the first is the default and `=LABEL` names it in the picker. Without it, or models in the project file's `ai:` section, the app has no agent. |

Ask can show a headline number as a KPI in a chat or in Explore. The card stays in the answer until you add it to a dashboard or report. In Edit, Ask puts KPIs in the dashboard's top bar or in the report as blocks. Filter controls are available only when editing a dashboard.

With two models Ask shows a model picker, and the browser remembers the pick:

``` bash
lumen serve penguins.csv \
  --agent-model openrouter:openai/gpt-6-luna=Luna \
  --agent-model anthropic:claude-haiku-4-5=Haiku
```

A model whose provider package or API key is missing is listed disabled. With one model there is no picker. To run Ask on a model on your own machine, see [Running with local models](local_models.md).

The Lumen AI explorer of Lumen 1.x and its `lumen-ai serve` command are removed; `lumen serve` refuses their options (`--provider`, `--api-key`, `--model`, `--temperature` and the like). Lumen 1.x YAML dashboards are no longer served; [What's removed in 2.0](#whats-removed-in-20) lists what went with them.

## Sources

A dashboard cannot open connections of its own. The app hands the editor the data you served, and a node names a source by `ref`, the source's name. A **Lumen Table** node picks a source by `ref` and one of its tables, so reading a table takes one node; the component list offers each table of each source as an entry such as "turbines (local)" with both filled in. A **Lumen Source** node is for SQL nodes, which query a source, and for several table nodes that share one source node through its output; a table node with a source connected reads that source instead of its `ref`. All CSV, Parquet and JSON files, and those in a folder you serve, go into one DuckDB source named after the data: the file's stem for one file (`lumen serve turbines.csv` gives `turbines`), the folder's name for a folder (`lumen serve data/` gives `data`), and `local` for several files (`data` when some are URLs). Each file's table is its stem without the extension: `turbines.csv` gives `turbines`, in any directory. A database file or connection is named by its file or database name (`shop.db` gives `shop`).

Names that clash get `_2`, `_3` and so on in the order you list the data, for tables and sources alike: `lumen serve 2025/sales.csv 2026/sales.csv` gives the tables `sales` and `sales_2`, and `shop.db shop.csv` the sources `shop` and `shop_2`. The first one listed keeps the name, so add new data at the end: a file added later never takes over a name a saved dashboard reads. Listing a file of the same name before one a dashboard already reads does renumber them, and that dashboard then reads the new file; `lumen serve` logs which file each numbered table reads (`sales: y/sales.csv, sales_2: x/sales.csv`) whenever file names clash. Each source `lumen serve` reads is named by its ref, so a source node shows the name a dashboard uses; a source passed to `build_routes` from Python keeps its own name, and its node shows the ref.

Dashboards saved with earlier names keep working where the name is unambiguous. Refs: `data` names the first source and `data_2`, `data_3` and so on the next ones, in the order earlier releases read them (database files and connections first, then the data files), and `files`, `local`, the name of a served folder, each file's stem and the tagged names `shop_db` and `turbines_files` also resolve, so a dashboard saved on a folder keeps its source when files are served beside it. Tables: the earlier `turbines_csv` and the path as given (`x_sales_csv` for `x/sales.csv`) still work in queries, though only the new names are listed. A name two files or two sources had resolves to neither, so the query or source node reports it rather than reading the wrong data, and a source's own ref always wins over an earlier name.

## Ask about a PDF folder in Python

Install `lumen[docs]` alongside the FlowDash agent dependencies. On a POSIX machine, put up to ten trusted PDFs (10 MiB total) in `reports/`. This example uses a [local Ollama model](local_models.md) and needs no SQL source.

``` python
import asyncio

from contextlib import closing

from lumen.agent import DocumentAgentSession
from lumen.documents import DocumentLibrary


async def ask():
    with DocumentLibrary.from_folder("reports") as library, closing(
        DocumentAgentSession("ollama:gpt-oss:20b", library, allow_document_text=True)
    ) as session:
        turn = await session.ask("What final value does the report give on page 8?")
        print(turn.error or turn.output)
        for number, source in enumerate(turn.citations, 1):
            print(number, source.title, source.page, source.quote)


asyncio.run(ask())
```

The library stays on your machine, but `allow_document_text=True` lets this model receive filenames and excerpts. Leave it off unless you trust the model provider. Lumen also requires `sharing.share == "sample"` and `sharing.mask_pii == False` because it cannot yet mask personal information in prose. Document sessions are read-only, build no dashboard and do not record raw model traces.

Direct search scans five pages at a time. Search ignores case, accents and ligature differences, but the citation quotes the extracted text. For two-column pages Lumen looks for a repeated gap between columns and reads down the left column first, restarting at headings that span the gap. Running headers, footers and page numbers remain on the page but don't contribute search hits when detected.

A figure citation supports **only the caption**. When `source.figure` is present, `source.figure.region` gives the nearby image or vector bounds as `(left, bottom, right, top)` in the original, unrotated PDF coordinates. The region is `None` if the match is ambiguous or missing. Check the original figure for values that don't appear in the caption.

Reprocess local PDFs published under the earlier parser profile to use layout-aware search. The new reading order can change offsets. Old citations remain tied to the original extraction.

Page text leaves out text a reader cannot see: invisible text (render mode 3), unless it lies over an upright, unclipped scan covering at least half the page, as OCR tools produce; transparent text; and pale, translucent or clip-only text that doesn't stand out from what is painted under or through it, where pale means any colour that renders within 40 grey levels of white and isn't strongly saturated, so pure yellow is kept. Words hyphenated across a line break are joined, which also joins a compound word split at its hyphen, so `eighty-` at a line end followed by `five` reads `eightyfive`. These changes come with a new parser profile. The next sync reprocesses previously published PDFs, and until then reads of those documents ask for a sync and search leaves them out with a partial result. Lumen only compares pale, translucent and clip-only text with its surroundings, so dark text on an equally dark background is kept, and so is text hidden under later paint, by an unrelated clip path, or by a blend mode or soft mask.

A partial search, a scan that needs OCR or an unreadable PDF can leave evidence missing. Lumen verifies the quoted text and numbers against the cited passages, not the model's interpretation. Each citation includes the file version and PDF quads for the exact text. A follow-up gets the previous question and cited passages only after Lumen checks access and reopens the current versions.

### Run a local PDF queue without a browser

Use `lumen[docs]` on a POSIX host with a private local state directory outside every static root. Keep the SQLite WAL database and blobs on the same host. This example validates a trusted local PDF and publishes it for on-demand page reads. It doesn't grant the assistant access or build a search index.

```python
import asyncio
from pathlib import Path

from lumen.documents import DocumentLibrary
from lumen.documents.jobs import JobQueue
from lumen.documents.policy import Access
from lumen.documents.store import SQLiteStore
from lumen.documents.worker import DocumentWorker

store = SQLiteStore(Path.home() / ".lumen-documents", "reports", lambda *_: Access("local", write=True))
collection = store.create_collection()  # Save this ID for subsequent updates.
queue = JobQueue(store)
target = store.prepare(collection, "annual-report")
with open("reports/annual.pdf", "rb") as source:
    job = queue.enqueue(target, source, title="Annual report", profile=DocumentLibrary.parser_profile(), trusted=True)
asyncio.run(DocumentWorker(queue).drain())
print(queue.progress(job))
```

For a service, construct the worker **after fork**, once per project owner, with a thread-safe callback that checks live permissions. Never use the example's fixed grant for a shared service. Call `worker.start()` in the running event loop, supervise its task and `await worker.stop()` at shutdown. Use `await worker.enqueue(...)` to bound staging I/O. Run synchronous store and queue calls with `asyncio.to_thread` and schedule `store.cleanup()` periodically. Don't start workers in browser sessions.

`drain()` stops when no eligible jobs remain. Run it again for delayed retries and leases left by a stopped or crashed worker. Leases default to 30 seconds. Transient errors get up to four attempts. Use `queue.pause(job)`, `queue.resume(job)` or `queue.cancel(job)` to control a job across restarts. A higher `priority` goes first. A failed replacement leaves the previous version readable while access still permits it.

Only set `trusted=True` for operator-trusted files. The process group limits the lifetime of a parser, **not its access to the host**. Uploads and remote files require a no-network sandbox with OS resource limits. Without a supported launcher, untrusted jobs fail with `containment_required`.

By default a worker runs up to two parsers, one per collection, and four concurrent input transfers. `Limits` defaults to 10 MiB per file, 500 pages, 40 million pixels per page at 72 dpi, 60 seconds, 512 MiB RSS and 8 MiB of output. The parent samples process-group RSS and each parser checks its peak before returning. Local indexing batches up to five pages under the same output limit. These are local safeguards, not hard isolation.

### Sync a local or mounted document folder

Project sync and uploads accept PDFs, UTF-8 Markdown (`.md`, `.markdown`), HTML (`.html`, `.htm`), plain text (`.txt`) and, with `lumen[docs-office]`, Office Open XML documents (`.docx`, `.pptx`, `.xlsx`). **Check existing folder connections**: an empty filename filter now includes these text and Office files. Set `*.pdf, *.PDF` to keep a folder limited to PDFs. The separate direct reader, `DocumentLibrary.from_folder`, still reads PDFs only.

Text files can contain up to 4 MiB, 10,000 sections and 50,000 characters per section, subject to the worker and index limits. Split longer paragraphs with blank lines. Lumen reads HTML 4 and XHTML exports as HTML, recovering visible text from mismatched tags. It doesn't load scripts, images or external resources. Remove XML entity declarations and flatten nested tables before syncing. HTML tables and Markdown pipe tables retain their physical cells for citations, without creating SQL tables.

Office files (`.docx`, `.pptx`, `.xlsx`) are validated before extraction: archives with unsafe paths, symlinks, duplicate entries, macros, ActiveX controls, external relationships, XML DTD/entity declarations, excessive XML nesting, excessive sheet dimensions or zip-bomb expansion ratios are rejected without leaving active artifacts. Formulas are never executed; XLSX cells with cached values use those values, while formulas without cached results carry an `uncached_formula` review warning. Hidden runs, hidden slides, hidden shapes, hidden sheets, hidden rows and hidden columns are excluded by default, and slide speaker notes are labeled separately. Word sections/paragraphs (`docx:s1/p1`), PowerPoint slides/shapes/notes (`pptx:slide-2/shape-1`, `pptx:slide-2/notes`), and Excel sheet ranges (`xlsx:Summary!A1:D5`) keep native structural locators with no page guesses or raw Office rendering. Native Office tables and XLSX sheet-range blocks emit `TableCandidate` entries for explicit review and publication through `session.tables`, separate from ordinary Excel table uploads in **Add data**.

For a folder that changes, use a dedicated collection and keep its ID for the next run. The folder can be a POSIX network mount with stable device and inode numbers. Keep the database and blobs on local disk. This example uses the trusted local `store` and `queue` above and explicitly grants the assistant access.

```python
from lumen.documents.connectors.local import LocalConnector
from lumen.documents.policy import Policy
from lumen.documents.retrieval import IndexedLibrary
from lumen.documents.sync import SyncJob

collection = store.create_collection(Policy(assistant=True))
with LocalConnector("reports") as folder:
    job = SyncJob(queue, collection, folder, trusted=True)
    print(asyncio.run(job.run()))
    with IndexedLibrary(job.index) as library:
        print(asyncio.run(library.list()))
```

Pass `library` to `DocumentAgentSession` as in the first example. In a service, bind `PassageIndex` to the reader's session store instead of sharing the owner's index. For untrusted inputs pass `launcher=launcher` instead of `trusted=True`.

If discovery pauses because the folder exceeds 10,000 files or 25 GiB, review `job.progress()` and call `await job.run(confirm=True)` to continue. Each file becomes searchable as soon as its pages or sections commit. The `ready` count includes new or restored publications, while `unchanged` includes renames with the same content. Check `partial` before concluding that a search found nothing. A failed replacement leaves the previous version readable, but a permission denial hides it immediately. Only a successful scan removes missing files. If the mount identity changes, verify the location and use a new collection.

Call `await job.run(interval=3600)` from a scheduler tick to sync at most hourly. Early and overlapping ticks return `None`. When a provider asks for a retry, `job.progress().retry_at` gives the earliest retry time in Unix seconds. Cancel the task to resume from its checkpoint later. Use `job.cancel()` to abandon a scan, `job.boost(external_id)` to move a queued file ahead of others and `await job.run()` to rescan after failures.

For PDFs already published to a project store, `await reader.prepare_search(index, pages=pages, tokens=tokens, remaining=remaining)` returns a tier and a library. Use a `DocumentLibrary` and `PassageIndex` bound to the same owner store. Pass upper bounds for the whole selection and repeat after additions. `ReadPolicy` defaults to direct reads for local files and uploads through ten files, 10 MiB and the smaller of 32,000 tokens or a quarter of remaining context. Larger selections through 200 files, 500 MiB and 5,000 pages reuse cached pages to index on add. If neither bound is known to fit, or for synced remote collections, run the sync job in the background. The returned indexed reader searches committed files while it runs.

### Check PDF tables against the page

Install `lumen[docs-tables]` to look for ruled tables and simple rows separated by horizontal rules. `PDFTables` uses a separate parser profile and never creates a SQL source. Use `PassageIndex.publish` only for **trusted local files**. It bypasses queue validation and lease checks. The hosted queue does not publish tables.

FlowDash keeps SQL access separate from document search. In a document session, every SQL source must use a private in-memory DuckDB connection locked down with `source.lock_down([])`. This includes sources unrelated to the documents, since an open connection could read the same files. Projects without documents don't require locked connections.

Detection alone never creates a source. A document manager can review extracted tables beside the original page in **Data > Documents**, check warnings and cell coordinates, override headers, column types and the table name, and explicitly click **Publish to Data** (or **Unpublish**). Published tables appear immediately in **Data > Tables**, dashboards, SQL nodes, Lumen analyses and FlowDash charts for authorized sessions, and the table drawer's **View source document** action jumps back to the original PDF region or structural locator. In a document session the assistant cannot read these SQL sources or inspect the dashboard, even if you can.

![Extracted Tables review beside the source PDF with warnings and highlighted cell](../assets/configuration/document-table-review.png)

![Published document table drawer in Data with provenance action](../assets/configuration/document-table-drawer.png)

![Saved FlowDash chart and analysis over a published document table](../assets/configuration/document-table-chart.png)

Each pipeline read checks the parent document version and permissions, including when it returns cached rows. Revoking access blocks new reads, but cannot recall DataFrames or numbers already delivered to other nodes. An analysis on a document table must return a frame or a pipeline over the same document rather than a view or an arbitrary object.

Use the `store` from the local queue example and grant assistant access only if you intend to search these documents:

```python
from lumen.documents.index import PassageIndex
from lumen.documents.jobs import PDFTables
from lumen.documents.policy import Policy
from lumen.documents.tables import stitch

index = PassageIndex(store)
extract = PDFTables()
collection = store.create_collection(Policy(assistant=True))
with open("reports/annual.pdf", "rb") as source:
    version = index.publish(store.prepare(collection, "annual"), source, title="Annual report",
                            parser_profile=extract.profile, extract=extract)

first = index.read(version.document_id, 1)
pages = (index.read(version.document_id, n) for n in range(1, first.page_count + 1))
for table in stitch(t for page in pages for t in page.tables):
    print(table.caption, table.pages, table.headers, table.confidence, table.warnings)
    for row in table.data_rows:
        print([(cell.raw, cell.suggested_value, cell.warnings) for cell in row])
```

Use `IndexedLibrary(index)` to search tables and verify cell citations. Direct reads through `DocumentLibrary` return the page text without table metadata, so they cannot verify a cell citation. `prepare_search` reuses the saved cells when it selects the index. Search ranks groups of rows with their column headings, but quotes only the original text. On a table hit, `hit.cell` identifies the page, zero-based row and column, and the cell's unrotated PDF quad. `hit.quads` locates the quoted glyphs. A long row can have several search entries. `stitch` keeps each page's header cells in `rows` and leaves them out of `data_rows`.

Check the original before using the suggestions. Confidence is a heuristic, not a probability. A sparse grid can be a diagram, a heading can span columns, and `1,234` may have more than one interpretation. The detector skips borderless prose and limits each page to 16 grids, each with at most 64 columns and 4,096 positions. A page failure sets `page.table_error` and marks search coverage partial. The prose stays readable. A missing detector dependency stops publication with an installation hint.

PDFium reads the text and a separate pdfplumber process finds the grids. Locally, both read up to five pages per batch. In one quick run on Apple silicon with Python 3.14, extraction took 2.92 seconds for a generated 40-page PDF with one six-row table per page (73 ms per page, excluding indexing).

The optional `PDFTables(launcher=...)` helper is only for reprocessing files that already passed the hosted queue. It needs `pdfplumber>=0.11.7,<0.12` and `/opt/parser/pdf_tables.py` in the pinned image. Never send an upload directly to `PassageIndex.publish`.

#### Optional local ML table second pass

Where ruled and horizontal detection miss a borderless or merged table, an administrator can opt in to a local second pass through the Python API using `ExtractorRegistry` and `DoclingTableAdapter`. Base `lumen`, `lumen[docs]` and `lumen[docs-tables]` stay light. Install the separate `lumen[docs-ml]` extra (which uses the minimal permissive `docling-slim[convert-core,format-pdf-pypdfium2,models-local]` subset with `PyPdfiumDocumentBackend`) and preprovision local Docling model weights (`docling-project/docling-models`, licensed under `CDLA-Permissive-2.0` and `Apache-2.0`) in an absolute read-only directory. On Linux, default PyPI `torch` wheels pull proprietary NVIDIA CUDA packages, so permissive-only Linux deployments should install CPU-only PyTorch wheels (or conda-forge `pytorch-cpu`) alongside `docling-slim`.

```python
from pathlib import Path
from lumen.documents.extractors.ml_tables import (
    create_default_registry,
    explain_ml_error,
)
from lumen.documents.jobs import PDFTables

registry = create_default_registry(Path("/opt/models/docling"), enable_docling=True)
extract = PDFTables(
    ml_registry=registry,
    ml_extractor="docling",
    ml_pages={3, 8},
)
```

Optional ML extractors are disabled by default, selected only through the Python/operator API (never from document content or entry points), and confined to explicitly requested low-confidence pages (at most 25 pages per document) under the existing process, time, memory and pixel budgets (`12,000,000` pixels at 144 dpi). The helper sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`, disables remote services and OCR/enrichment downloads, audits code and weight licenses against a permissive SPDX allowlist, and blocks copyleft PDF/layout imports.

Returned boxes map into the common `TableCandidate` record with `method="ml:<name>"` and an `ml_second_pass` warning. When model text disagrees with PDFium glyphs or an overlapping pass-1 candidate, Lumen keeps the authoritative PDF text, suppresses automatic numeric coercion, and flags `conflicting_numbers`, `text_disagreement` or `uncertain_cell`. When cell-level coordinates are missing, the cell cites the table region quad with `region_citation` and empty glyph ranges. Missing weights or inference failures preserve pass-1 candidates, record an `ml_*` code on `page.table_error` (`explain_ml_error(page.table_error)`), and never auto-publish tables.

Before enabling `docs-ml` for users, measure cell F1, runtime, peak memory and diagram false positives on held-out borderless fixtures with `compare_table_fixtures` and `meets_enablement_gate` (or run `LUMEN_TEST_DOCLING_WEIGHTS=/abs/path/to/weights pixi run -e docs-ml pytest lumen/tests/documents/test_ml_tables.py -k live_docling`).

### Publish a reviewed table to FlowDash

For a document indexed with the project's `PDFTables(launcher=...)` profile, get the session from `editor.context[DOCUMENT_SESSION]`. Review the original cells and warnings before approving a schema. This example assumes one candidate with two columns:

```python
from lumen.flowdash.project import DOCUMENT_SESSION

session = editor.context[DOCUMENT_SESSION]
review, = session.tables.candidates(document_id)
print(review.candidate.headers, review.candidate.warnings)
for row in review.candidate.data_rows:
    print([(cell.page, cell.raw) for cell in row])

# Only after checking the values and the document's sharing rules:
publication = session.tables.publish(review, 'Sales 2026', [('Account', 'text'), ('Amount', 'decimal')])
print(publication.ref, publication.table, publication.columns)
```

Use the returned ref for `Lumen/source` and the SQL name `sales_2026` in `SELECT SUM(amount) FROM sales_2026`. Each ref identifies one approval, even when two documents use the same table name. The private document database stores the Parquet bytes, reviewed schema and cell evidence together. The dashboard saves the ref, not the data or a file path. After binding, `session.tables.lineage(publication.ref).data_rows` gives the original cells in publication order, before SQL sorting or aggregation.

Give every column a label and a type: `text`, signed 64-bit `integer`, `decimal` (up to 38 digits, stored and aggregated exactly in DuckDB, but SQL node and analysis results use 64-bit floats with about 15 significant digits) or `date` (`YYYY-MM-DD`). Blank non-text cells become null. Publication rejects incomplete or merged data rows, ambiguous conversions such as `1,234`, and names that collide after normalization. SQL names use lowercase ASCII letters, digits and underscores. Names starting with a digit and names DuckDB or the SQL node's parser treat as keywords get a `t_` prefix. For example, `Left` becomes `t_left` and `Force` becomes `t_force`, so you can query them without quotes.

Only people who can read the parent and pass the source and table rules get a binding. Each analysis can impose additional access rules. To withdraw a table, call `session.tables.unpublish(publication.ref)`. Changing the stored collection or document sharing policy, replacing the document, deleting it or losing it during sync also withdraws the affected approvals. Restoring a document does not revive old dashboard refs. Review and publish again to get a new ref.

Folder sync preserves the indexed cells when the PDF and text parser are unchanged. In FlowDash, **Needs OCR** can also mean that table detection failed on a page. Check `page.table_error` before deciding whether the scan needs OCR.

### Recognize scanned PDF pages

OCR is off by default. In **Data > Documents**, open a PDF marked **Needs OCR**. If you have write access, check the page estimate, select the language and choose **Run OCR**. To recognize new and changed PDFs in a folder, select **Run local OCR on scans during sync** when connecting it. In Python, pass `ocr_language="eng"` to `SyncJob` for each sync, or call `await run_ocr(job.index, document_id, version, "eng", trusted=True)` from `lumen.documents.sync` for one trusted local publication. Use `launcher=launcher` instead of `trusted=True` for hosted files.

Install Tesseract 5 and the language packs yourself. For trusted local use, put `tesseract` on PATH. For hosted use, install them in the parser image below. Install language packs in Tesseract's default data directory because the worker does not inherit `TESSDATA_PREFIX`. Lumen never downloads language data or sends images to a model. The same sharing rules apply to recognized text as to other passages.

PDFium renders only pages with little text and substantial image coverage or unreadable encoding. Pages with no content skip OCR. If a scanned blank or photo yields no new words, Lumen keeps any native text and continues with the other pages. The index stores word boxes in original PDF coordinates. Check numbers and names against the original: `citation.ocr_confidence` gives the lowest Tesseract word score in the quote (0 to 100, not a probability), or `None` for native text.

When the optional `panel-pdf` viewer supports on-demand OCR layers, the FlowDash citation inspector and **Data > Documents** preview load only the visible scanned page's OCR words after rechecking the live session, sharing policy, version and extraction, instead of sending the whole document's OCR sidecar to the browser. Switching pages or sources cancels in-flight fetches and clears previous page layers; losing access clears the viewer, any pending selection and further OCR delivery. Selecting OCR words on a rotated or zoomed page shows the OCR method and lowest word confidence, and **Ask about selection** re-resolves the exact span on the server before attaching it to a follow-up. Native PDF pages continue to use the native text layer, and older viewer versions without `ocr_text_layers` still show the authorized text excerpt.

Folder sync recognizes the first 25 pages that need OCR per PDF and leaves the rest marked **Needs OCR**. For **Run OCR**, split larger files into PDFs with at most 25 such pages each. Lumen renders at 216 dpi with a limit of 12 million pixels per page, subject to the worker's lower limits and per-page timeout (60 seconds by default). If processing fails or you cancel before publication, the previous text stays searchable. Check the language pack or replace a poor scan and retry.

**Upgrading:** The parser profile changed to detect scans and unreadable text, so the next sync reprocesses all previously published PDFs, even with OCR off. Rebuild the hosted parser image and update its ID before syncing.

### Run a hosted PDF queue on Linux

Keep uploads and remote downloads out of trusted folders. Run a separate queue for hosted documents with `PodmanLauncher` and the default `trusted=False`. Only the operator can choose the trust setting, launcher path and image ID. `SQLiteStore.publish()` is for trusted inputs only. Rebuild the parser image with the text reader below. The startup check requires it even for PDF-only folders.

Install rootless Podman 5.6 or later on the Linux host and use a dedicated unprivileged service account. Give it subordinate UID/GID ranges, a systemd user session with `/run/user/<uid>`, and cgroup v2 with CPU, memory, swap and PID controls delegated. Keep Podman local, with its default seccomp profile, no automatic host mounts, secrets, hooks or remote connections. The service doesn't need a privileged container socket. Trust the launcher, its configuration and the image as part of your deployment.

Build the image as that account from the matching Lumen checkout. Pin the base image digest and parser wheel versions in production. Don't put credentials or application state in the build context.

```bash
podman build -t localhost/lumen-pdf -f - lumen/documents <<'EOF'
FROM docker.io/library/python:3.14-slim
RUN python -m pip install --no-cache-dir 'pypdf>=6.8' 'pypdfium2>=5' markdown-it-py lxml
# Optional for Office (.docx, .pptx, .xlsx) extraction:
RUN python -m pip install --no-cache-dir 'python-docx>=1.1' 'python-pptx>=1.0' 'openpyxl>=3.1'
# Optional for English OCR. Install other language packs here as needed.
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng && rm -rf /var/lib/apt/lists/*
COPY --chmod=0555 isolation.py extractors/pdf.py extractors/ocr.py extractors/text.py extractors/archives.py extractors/office.py /opt/parser/
EOF
export LUMEN_TEST_PARSER_IMAGE=$(podman image inspect --format '{{.Id}}' localhost/lumen-pdf)
# Omit LUMEN_TEST_TESSERACT if the image lacks English OCR.
LUMEN_TEST_TESSERACT=1 pytest --timeout=90 lumen/tests/documents/test_isolation.py -k linux
```

Run the integration tests under the service account before enabling uploads. Configure the full 64-character image ID in your service. Lumen never pulls an image. Reprocess the documents when you change images: a stored version names the image required to read its pages.

```python
import asyncio

from lumen.documents.isolation import PodmanLauncher
from lumen.documents.worker import DocumentWorker


async def ingest(queue, target, source, image_id):
    launcher = PodmanLauncher(image_id)
    worker = DocumentWorker(queue, launcher=launcher)
    await launcher.check()  # Check at service startup before accepting uploads.
    job = await worker.enqueue(target, source, title="Report", profile=launcher.profile)
    await worker.drain()
    return await asyncio.to_thread(queue.progress, job)
```

For a running service, reuse the launcher and pass it to `DocumentLibrary(session_store, launcher=launcher)` for each authorized session. `start()` and `drain()` probe the profile before claiming jobs. If the check fails, keep ingestion disabled and check Podman, the image, the mount configuration and cgroup delegation. A missing launcher never selects a local parser for a hosted version.

Each invocation gets a read-only runtime and one read-only file at `/input`, a private 64 MiB `/tmp`, and no external network. The parser runs as a non-root user without host credentials or extra descriptors. The default limits per container are one CPU, 60 seconds, 16 tasks, 512 MiB of memory with no swap and 64 open descriptors per process. The host accepts at most 1 KiB of validation output or 8 MiB per page and checks the JSON before publication or caching. Use `PodmanLauncher(image_id, limits=Limits(...))` to change the document, time, memory and output limits. `Limits.rss` sets the container memory limit. The page reader also caps its data segment (`RLIMIT_DATA`) at 512 MiB, even if you raise the container limit.

Cancellation removes the container, including descendants, and deletes the staged file. After a host crash, check for leftover `lumen-parser-*` containers and staging directories under `/tmp` as the service account while workers are stopped. The container runtime enforces its own deadline even if the worker exits.

### Enable documents in a signed-in project

By default a project has no document library. To enable one, use a dedicated Linux process with the contained worker above. Configure Panel sign-in with individual accounts and stable, unique user IDs. A shared password, a local system account or an admin link alone cannot identify a document owner. For single-user access without sign-in, keep using the separate `lumen serve --documents` command with trusted PDFs.

Add this section to `flowdash.yaml`, replacing the paths, accounts and image ID. Keep the file and roots under operator control. Use a unique `project_id` for each library and put `storage` on private local disk outside every input folder and static mount, including those served by a reverse proxy.

```yaml
general:
  admins: ["auth:alice"]
documents:
  project_id: reports
  storage: /var/lib/lumen/private
  image: "<64 lowercase hex characters from podman image inspect>"
  roots:
    annual: /mnt/approved/reports
  limits: {max_bytes: 10485760, pages: 500}
  access:
    allow_users: [alice]
    allow_groups: [finance]
    deny_users: [former-account]
  uploads: false
  retention_days: 30
  assistant_models: []
```

Run `lumen serve flowdash.yaml` with your Panel sign-in options and a single Tornado process. The server checks Podman at startup and refuses session reuse, warmup, reload, extra threads, Panel's admin dashboard, session history, REST endpoints and plugins. Only `general`, `permissions`, `theme` and `users` can accompany `documents`, so serve data sources, table uploads and SQL components separately. Document uploads are off by default and separate from table uploads.

When `app.editor.context["lumen.document_session"]` is present, server-side integrations can call `list()` on it to get the file metadata visible to that session. An admin can call `create_collection()` to get a private collection ID, but cannot read another person's private files. Use `create_collection(delegated=True)` for delegated credentials. These collections always stay owner-only. Use `set_policy(collection_id, Policy(readers=frozenset({"bob"})))` with `lumen.documents.policy.Policy` to invite a reader to an ordinary collection. `for_assistant(model, consent=True)` also requires a listed model, assistant permission and `assistant=True` on every applicable stored policy.

Open **Data > Documents** (`/data/documents`) to browse the files you can read. Filter by name, collection, type or status. **Direct** means the file has no saved index. Open a **Ready** PDF to read the indexed text by page, with its version and character offsets. With the optional viewer and [PDF range endpoint](#serve-pdf-ranges-to-a-viewer), Data also shows the original PDF. While a replacement is indexing or if it fails, you can still read the last good version unless access was withdrawn.

As a named admin, choose **Connect folder**, an approved root alias and optionally a relative subfolder. Enter comma-separated filename patterns such as `Report*.pdf, Summary*.PDF` to narrow the recursive scan. **Estimate** counts matching files and bytes without downloading files. Choose a manual, hourly, daily or weekly schedule and select **Start sync**. Each connection creates a private collection. Discovery pauses for confirmation above 10,000 files or 25 GiB. You can cancel instead and connect a smaller folder.

Only the collection's admin owner sees the queue and can pause, resume, cancel or retry it. Opening a queued file prioritizes it. **Retry failed** retries only the failed files from that scan. Use **Sync now** instead if files have changed. Pausing keeps the checkpoint across restarts. Closing the page stops progress updates, not the sync.

#### Sync a PDF from a URL

Set `FLOWDASH_SECRET_KEY` and list the approved HTTPS origins in the server environment before starting the [signed-in project](#enable-documents-in-a-signed-in-project). Separate origins with spaces and include each redirect destination. For example:

```bash
export LUMEN_DOCUMENT_HTTPS_ORIGINS="https://files.example.org https://cdn.example.org"
```

The default is no remote access. To allow a public file over plain HTTP, list its origin separately in `LUMEN_DOCUMENT_PUBLIC_HTTP_ORIGINS`. Plain HTTP accepts neither credentials nor query strings. Never use it for private files. See [outbound policy](#connect-a-remote-document-worker) for the network checks.

As a named admin, open **Data > Documents > Connect remote**. Enter one PDF URL and, for HTTPS, an optional bearer token. Choose a size limit and a manual, hourly, daily or weekly schedule. The server must return an uncompressed `application/pdf` response.

For HTTPS, **Test connection** requests the first byte with GET so you can use a URL signed for GET. Lumen reads the total size from `Content-Range` or, if the server ignores the range, from `Content-Length` when available. For plain HTTP, it uses HEAD instead. In both cases Lumen closes the connection after reading the headers. The smaller of the chosen limit, the worker limit and 64 MiB applies even if the server doesn't report a size.

If the [connection is blocked](../assets/images/web-pdf-blocked.png), check the approved origins, public address, credentials and server key. Once you see the [transfer estimate](../assets/images/web-pdf-estimate.png), choose **Save and sync** to create a private collection with assistant access off by default. Lumen stores the URL and credentials encrypted and lists the [synced file](../assets/images/web-pdf-sync.png) as `Remote document.pdf`. It doesn't follow links in the file.

Use **Edit connection** to change the schedule or replace the token. A blank token keeps the saved one. A different URL or size limit requires a new connection.

**Sync now** checks the file immediately. For direct HTTPS downloads, Lumen sends the previous ETag or last modification date when available. A `304 Not Modified` skips the download and parsing for an indexed file. For redirects, public HTTP and files without validators, Lumen compares the downloaded bytes. A failed transfer or parse leaves the last good version available. If sync receives 401, 403, 404 or 410, it hides the file until a successful sync.

#### Sync an S3 or S3-compatible prefix

Install the optional cloud connector extra on the POSIX server:

```bash
pip install 'lumen[docs-cloud]'
```

Set `FLOWDASH_SECRET_KEY` and list each approved HTTPS endpoint profile in `LUMEN_DOCUMENT_S3_PROFILES` before starting the signed-in project. Every profile must use an exact public HTTPS origin; arbitrary endpoints are not accepted in the form. For example:

```bash
export LUMEN_DOCUMENT_S3_PROFILES='{
  "aws-east": {
    "label": "AWS S3 (us-east-1)",
    "endpoint": "https://s3.us-east-1.amazonaws.com",
    "region": "us-east-1"
  },
  "corp-s3": {
    "label": "Corp Object Store",
    "endpoint": "https://objects.example.org",
    "region": "us-east-1",
    "virtual_hosted_style": false
  }
}'
```

The default is no S3 access. Lumen never reads `AWS_*` or proxy environment variables as a credential or endpoint fallback; provide explicit credentials in the form (or `${FLOWDASH_CONNECTOR_*}` references allowed by `FLOWDASH_CONNECTOR_SECRET_ENV_VARS`), or attach an operator `identity` callback in server code.

As a named admin, open **Data > Documents > Connect remote** and choose **Amazon S3 / S3-compatible**. Pick an operator endpoint profile, enter the bucket, optional key prefix, optional comma-separated filename globs (such as `*.pdf, *.md`), explicit credentials, a per-file size limit and a schedule. Choose **Test connection** to estimate matching files and total bytes without downloading object bodies. Prefixes above 10,000 files or 25 GiB pause for confirmation after discovery.

![S3 prefix estimate in the Connect remote dialog](../assets/configuration/s3-prefix-estimate.png)

Choose **Save and sync** to create a private collection with assistant access off by default. Object keys stay opaque (never interpreted as filesystem paths) and are encrypted in private checkpoints. Sync indexes each object individually so completed files are readable and searchable immediately while remaining objects are queued or awaiting retry.

![Partial S3 prefix indexing with completed files and a retryable failure](../assets/configuration/s3-partial-retry.png)

Repeat sync compares ETag (including multipart ETags), version ID and byte size rather than treating an ETag as a content hash, skipping unchanged objects without downloading bytes. Conditional reads (`If-Match` and version ID when available) catch objects modified during download. Deletions are inferred only after a complete listing; a failed page preserves existing publications. A 401 or 403 response suspends the connection and hides its publications until a successful sync. Editing the endpoint profile, bucket, prefix, filters or size limit requires entering credentials again.

#### Upload private documents

Set `documents.uploads: true` for admins only. To set byte limits or allow specific groups, use a mapping under `documents`. Omit `groups` to keep uploads admin-only. If you list groups, even admins must belong to one. The project access rules still apply.

```yaml
  uploads:
    groups: [finance]
    max_bytes: 4194304
    quota_bytes: 104857600
```

In **Data > Documents**, choose **Upload documents**. Check the destination before dropping files or opening the file picker. A drop starts the upload immediately. The default creates one private collection with assistant access off. You can also choose a collection you own, except for delegated collections and connected sources. New files inherit that collection's readers and assistant settings. Uploading never sends text to a model or grants model consent.

After each upload processing step, every open session rechecks access to each published table on the server event loop. When sizing a deployment, allow for the number of open sessions times the number of published tables.

Each drop accepts up to 10 files and buffers at most 8 MiB in the browser. `uploads.max_bytes` defaults to 4 MiB and cannot exceed it. A lower `limits.max_bytes` still applies. The default 100 MiB per-user quota counts pending uploads and retained versions in upload collections, including trash. Synced folders and connected sources do not count. The dialog reports failures per file so you can retry just those files.

A second drop creates new files even if the names match. To update a file, choose **Replace** on its row and drop one file. A failed replacement leaves the current version readable. Files appear as **Queued** or **Indexing** until processing finishes. If you disconnect, reopen **Documents** with the same account to resume pending work after the previous worker's lease expires.

For text and Office documents, use **Next section** and **Previous section** to browse the extracted passages. The inspector shows the heading, slide or sheet path and a unique structural locator even when headings or slide titles repeat, and previews table candidates with their locator and review warnings. Links and markup stay inactive. Choose **Open in Data** on a chat citation to see the quoted passage.

![Chat citation showing section html:4 under Annual results](../assets/configuration/document-section.png)

![The same passage in Data, with its section ID and character range](../assets/configuration/document-section-data.png)

![Chat citation showing a PowerPoint slide passage with its slide/shape locator](../assets/configuration/office-slide-citation.png)

![Data inspector showing an Excel sheet-range table candidate with its locator and review warnings](../assets/configuration/office-sheet-range.png)

Character offsets start at zero within the extracted section and exclude the end position. In Python, `section.raw_range(start, end)` maps them to the extracted block before newline normalization and removal of invisible controls. For Markdown and plain text, `section.source_range` identifies the original lines in the decoded file by character offsets. For HTML, `section.path` identifies the DOM element.

#### Ask about signed-in documents

To enable private chat, list each approved model under `documents.assistant_models` and pass its ID to `--agent-model` at startup. For example, set `assistant_models: ["ollama:gemma3"]` and run `lumen serve flowdash.yaml --agent-model ollama:gemma3` with your sign-in options. If a model can't load, check its ID and provider credentials. Without compatible FlowDash private chat hooks, the library remains available but chat stays off.

Turn on **Allow assistant access** for the collection. Ask lists only documents you and the assistant can read. Pick a collection or individual document before asking. Match each document to its collection by the first eight characters of the collection ID. Admins who manage a connected folder also see its root alias.

Check the model and coverage, then choose **Allow this question** to send your question, filenames and excerpts. The prompt tells you when it will also send your last question and verified passages. Lumen can reuse them only if the model, selection and permissions still match. You can change the selection in Explore or use **Documents for this chat** in the dashboard drawer. Document questions can't run SQL or edit a dashboard. Schema-only sharing and personal data masking disable document chat.

Small unindexed selections use direct page reads. For an indexed selection, search covers the published index and marks partial coverage if some files or pages are missing. As indexing finishes, the coverage count updates without rerunning your question. Check the numbered passages under **Sources**. A change to the selected files or their permissions clears the answer and selection. Changes to other collections leave the chat open.

#### Reopen a private answer

In **Chats**, reopen the conversation and select a citation number to inspect the passage. Choose **Follow up** to select the same documents, then ask your question. Check the model and approve the request again. The model gets the earlier question and the verified passages with new citation markers, not the earlier answer or tool history.

FlowDash saves only a reference in the chat. Lumen keeps the question, verified answer and source locations in private project storage. Only the original reader can reopen them with the same model and access to the full selection. If you select different documents, earlier answers stay hidden until you return to the original selection.

If a selected file changes or loses assistant access, even an uncited one, the answer and follow-ups that used it become unavailable. Deleting the chat removes its private records. Revocation can't recall copies already sent to a model, browser or download.

If the chat fails to save, you can still inspect citations in this session. Look for **Private · Not saved** on session-only answers. These include answers in the dashboard drawer, answers without citations and chats on older FlowDash hosts without protected history. Lumen also skips saving if it detects a URL or credentials in the question or answer.

#### Enable local semantic search

Indexed project documents use SQLite FTS5 by default. To include related passages even when the wording differs, install one of the extras below on the POSIX server. Set `LUMEN_DOCUMENT_MODEL` to the absolute path of a trusted, read-only directory outside the project inputs and static roots. Copy the files below into that directory before starting the server, since the encoder never downloads weights.

| `LUMEN_DOCUMENT_ENCODER` | Install | Model | Files in `LUMEN_DOCUMENT_MODEL` |
| --- | --- | --- | --- |
| `static` (default when enabled) | `lumen[docs-embed]` | `minishlab/potion-base-8M` | `tokenizer.json` and `model.safetensors` |
| `bge` | `lumen[docs-onnx]` | `BAAI/bge-small-en-v1.5` | `tokenizer.json` and `onnx/model.onnx` copied as `model.onnx` |

Restart after changing the files or settings. Unset `LUMEN_DOCUMENT_MODEL` and restart to disable semantic search. Each project with a `documents:` store runs one local encoder process. Every 30 seconds (and when table cards change) the scheduler checks for new chunks and table cards and builds vectors from stored text in batches of 32 in the background so search never blocks; projects without a document store use SQLite FTS5 lexical table search by default. If the worker can't start, check the server log. It retries after ten minutes.

To also rerank fused passage and table-card candidates with a local ONNX cross-encoder in a documents project, set `LUMEN_DOCUMENT_RERANKER` to the absolute path of a read-only directory containing `tokenizer.json` and `model.onnx` (requires `lumen[docs-onnx]`). The search tool reports `hybrid+rerank` when reranking succeeds and falls back to `hybrid` on timeout or error.

The search tool reports `hybrid` when it combines lexical and cosine ranks for the selected, authorized documents. It reports a `lexical:` fallback reason while the index is incomplete, if the encoder fails, if vectors and chunk IDs exceed 256 MiB per project or if semantic search takes more than two seconds. Direct PDF reads and chat model permissions don't change.

Both encoders returned passages for every unanswerable question in the [offline evaluation](https://github.com/holoviz/lumen/blob/branch_2.0/tests/evals/README.md#optional-local-semantic-search). Check questions with no answer in your own documents before enabling this option.

#### Attach a PDF in Explore

Choose **Attach PDF** in a signed-in chat. Check who can read the destination, confirm the choice, then drop one PDF or use the file picker. The same upload groups, byte limits and quota apply as in **Data > Documents**. Choose a collection you own with assistant access already on. An admin can instead opt in to assistant access for a new private collection. You still approve each question separately.

Wait for **Ready** before asking about the file. Only that upload joins the chat, even if other files have the same name. If the destination was already in scope as a collection, the chat keeps its current files as individual choices. Choose **Try again** after a failure. Click a file chip to remove it from this chat without deleting the library copy. Leaving during processing keeps the upload in the library but doesn't attach it to the next chat.

#### Compare reports

Select the reports and ask, for example, “Compare guidance and capex in Q1, Q2 and Q3.” FlowDash searches each report separately. Choose up to eight reports and eight short topics per question. All cells share the turn's context budget and a 30-second search deadline, with at most four reads at once.

![Quarterly reports with guidance in all three rows and no capex match for Q3](../assets/flowdash/comparison.png)

Each value is an exact extract. Focus its numbered button to preview the passage, then press Enter to inspect the source.

![Source 4 shows the Q2 capex on page 2 in the inspector](../assets/flowdash/inspector.png)

**Not found** means the search found no match for that term. **Not indexed yet**, **Read failed**, **Incomplete search** and **Context limit** mean the search could not establish that. **No verified value** means a passage matched but the answer supplied no supported value. None of these means zero.

Ask “Compare only their guidance” to narrow the last comparison without changing the selected files. Put identifiers such as “ITS-09/b” in quotes to preserve case, even if you omit the quotes in a follow-up. FlowDash checks access again and searches for the requested fields rather than sending the previous matrix back to the model. Check the passages for differences in units or reporting periods. The comparison doesn't calculate totals.

#### Share and remove files

Only current admins with read access can change sharing or manage assistant access. An owner who loses the admin role keeps their stored read grant but can no longer change these settings. Select a collection or open a file, then choose **Collection access**. Enter one exact sign-in ID per line. An admin can't remove their own grant while editing. To restrict one file, open **Document access**, clear **Use collection settings** and choose a subset of the collection readers. Leaving the list empty makes the file private. The project rules below still apply.

**Allow assistant access** starts off. A document can turn it off even if the collection allows it. Readers can still preview the file. Saving a change stops outstanding work under the previous permissions and refreshes other open tabs. The scheduler restarts interrupted folder scans under the new permissions, including manual scans. If the new scan exceeds the file or size limit, choose **Confirm large sync** again. A change cannot recall content a reader already received.

Admins with read access can remove files. Group uploaders can also remove files from their own upload destinations and use **Trash > Purge** to free space. Choose **Remove** and confirm to withdraw a file, including its indexed text. The original in a connected folder stays in place. Sync compares the file's contents with the bytes on disk at removal, even after trash expires. Renaming the file, changing its permissions or touching its timestamps won't bring it back. If you edit the contents after removal, sync imports a new document under the collection settings. You can purge the old copy but can't restore it over the replacement. If the file was unreadable at removal or an older database has no digest, the first successful scan records the contents without importing the file.

Admins with access can use **Trash** to **Restore privately** or **Purge** a file. Only admins can restore files. If the owner is a different user, they must still be a named admin whose access can be verified without group claims. Restoring a synced file requires the same readable upstream file and bytes. It creates a private version with assistant access off. Old citations stay unavailable. Sync the folder again to rebuild its index.

Set `documents.retention_days` to change the 30-day recovery period for future removals and replacements. Zero disables recovery. Reopen the session after changing this setting. Existing recovery deadlines stay the same. The server cleans up unreferenced files on startup and every five minutes.

#### Restrict access and schedule sync

For an existing collection, add entries like these under `documents` using the actual IDs:

```yaml
  collections:
    "0123456789abcdef0123456789abcdef": {allow_groups: [finance]}
  documents:
    "fedcba9876543210fedcba9876543210": {deny_users: [bob]}
  schedule:
    "0123456789abcdef0123456789abcdef": {root: annual, seconds: 3600}
```

The project, collection and document rules all apply. Explicit denials take precedence over admin access. Reopen the session after a policy or group change. Changing storage, input paths, parser settings or the project ID requires a restart.

The server checks schedules every 30 seconds and continues folder sync after the tab closes. The owner must be named as `auth:` in `general.admins`. A detached job cannot verify that its owner is outside a denied group, so both scheduled and manual syncs require rules without group denials. Call `sync(collection_id)` on the server event loop and use `progress(collection_id)` or `cancel(collection_id)` on the owner's handle. Cancellation stops the current scan without disabling future scheduled scans.

If you embed the app, pass all static directories as `static_roots` to `build_project_routes`. After forking, call `await service.start()` on the server loop and `await service.close()` on shutdown, where `service = project.context["lumen.document_service"]`. Don't share sessions or mount an unrestricted query engine alongside this app.

#### Check a citation

In a signed-in chat, hover over a source number or focus it with Tab to read the exact passage and see how Lumen extracted it. Click, tap or press Enter to inspect it. Use **Previous source** and **Next source** to compare passages across files, or expand **Sources** under the answer to pick one. Closing the inspector takes you back to the answer. **Open in Data** opens that version in the document library. If the file changes or you lose access, ask again rather than following an old citation to a new version.

To highlight the cited occurrence on its original page, install a wheel from [panel-pdf](https://github.com/panel-extensions/panel-pdf) alongside Lumen, for example `python -m pip install 'lumen[docs]' /path/to/panel_pdf-*.whl`, and enable the range endpoint below. If the viewer is missing or the PDF fails to load, you can still read the passage as plain text while you have access.

In Explore, select a short line in the PDF, check the quoted text and choose **Ask about selection**. Lumen matches up to 512 characters against the indexed page and the position of the text. If it can't identify one occurrence, select a more distinctive phrase. The chip previews the passage without pasting it into your draft or submitting a question. Click the chip to drop it. You can attach another PDF to compare before sending the question. After a cited answer, **Return to selected passage** reopens the highlight at the same zoom and rotation.

#### Serve PDF ranges to a viewer

`lumen serve` registers a same-origin PDF endpoint for hosted document projects. It requires a version of panel-flowdash with `RequestIdentityResolver`, Panel OAuth with a cookie secret unique to the deployment, and a live app session for that browser login. Use signed Bokeh sessions. Basic auth, admin links and custom authorization callbacks cannot grant access to this endpoint.

If you embed the app, register the handler separately from the page routes, before opening any sessions:

```python
from lumen.flowdash.app import build_project_routes
from lumen.flowdash.documents_routes import document_patterns

prefix = "/team"
routes, project = build_project_routes(project="flowdash.yaml", url_prefix=prefix)
service = project.context["lumen.document_service"]
patterns = document_patterns(service)
```

Pass `routes`, `subpaths=True`, `prefix=prefix` and `extra_patterns=patterns` to your Panel server, keeping the startup and shutdown hooks above. Bokeh adds the prefix once. To serve the app below the prefix, for example next to other FlowDash apps in the same server, pass `mount="/a"` to `build_project_routes`: each project's PDF route is then admitted by the sign-in of its own mount, and the content URL becomes `/team/a/lumen/documents/...`. A loaded documents project can be served on one mount only. Have the reverse proxy forward the prefix, original host and scheme, cookies and `Range` header. Disable proxy caching and buffering for this endpoint.

Call `content_url(document_id, version)` on the document session and give the viewer the returned URL, which looks like `/team/lumen/documents/<id>/versions/<version>/content`. If you omit `version`, Lumen selects the current publication. Keep the text preview if the method returns `None` or the viewer cannot load the PDF. Never mount the blob directory as static files.

`HEAD` returns the full length. `GET` accepts one byte range (`206`), including suffix and open-ended ranges. Invalid, multiple or unsatisfiable ranges return `416`. The URL grants no access: missing, replaced, deleted and unauthorized versions all return `404`. The server rechecks access between 256 KiB chunks and closes an interrupted stream. Revocation cannot recall bytes already delivered.

### Connect a remote document worker

Remote providers are a server-side extension point. The project file and Data dialog don't register providers. Give each provider a dedicated collection and use the owner's scoped `SQLiteStore`, so a connection ID alone never grants access.

For example, to allow a download host and its redirect target, share one policy across the worker's jobs:

```python
from lumen.documents.connectors.transport import OutboundPolicy

policy = OutboundPolicy(https=["https://files.example.org", "https://cdn.example.org"])
```

The default policy allows no destinations. Origins match the scheme, host and port exactly. Each request starts on the connection's origin. The worker checks every DNS answer on every hop, connects directly to a checked public address and verifies TLS against the hostname. It ignores proxy environment variables and drops caller headers on an origin change. Only list an origin under `public_http` for public files without credentials, query strings or custom headers. HTTPS cannot redirect to HTTP.

The defaults are 120 requests per minute per policy (including redirects), three redirects, 30 seconds from DNS through the last byte and 64 MiB per response. The transport accepts uncompressed GET and HEAD responses. For an SDK that opens its own sockets, pass explicit, nonblank credentials to `transport.sdk(credentials)`. The operator must install an `sdk_egress` factory for that exact HTTPS origin and enforce the destination with a network policy. The factory must disable redirects, proxies and default credential discovery, honor `timeout` and `max_bytes`, and call `before_request()` for each request. Leave the mapping empty if you cannot enforce these constraints.

For a server integration, construct `lumen.flowdash.document_connections.DocumentConnections(store, project, connector, policy)` with a `lumen.flowdash.connectors.Connector` whose fields include `endpoint` and whose `build` accepts a `RemoteConnection`. Resolve credentials with `connection.credentials()` at request time and stream the body with `async for chunk in response.chunks()` inside `async with connection.transport().open("GET", url) as response`. Use only the plain display label in titles and keep provider metadata and responses out of logs.

Set `FLOWDASH_SECRET_KEY` on the signed-in server. Call `save(collection, values)` on a worker thread and keep only the returned reference in configuration. `describe(collection, ref)` returns the public card; pass `bind(collection, ref)` to `SyncJob`. Locations and checkpoints are encrypted in private project storage. `${VARIABLE}` credentials follow `FLOWDASH_CONNECTOR_SECRET_ENV_VARS` and are checked again at use. There is no ambient cloud login. To switch to operator identity, supply a location-specific `identity` callback, leave credential fields blank and pass `use_identity=True` on save. This discards the saved credentials.

For a remote provider, set `RemoteItem.content_hash` to a stable content checksum such as S3 ChecksumSHA256, Azure Content-MD5 or Google Drive md5Checksum. Use an ETag only when it identifies the bytes. Sync compares this value with the last indexed checksum after removal. If the provider has no checksum, set `changed_at` to its modification time in Unix seconds. Sync then compares size and modification time, so touching a timestamp can count as a replacement. Without either value the file stays excluded.

When editing with `replaces=ref`, blank secrets retain their values only if every location field is unchanged. Once you have bound a sync job, use a new collection for a different destination. Raise `PermissionError` from `stat` or `stream` to hide just that item. A `ConnectionDenied` error, including an HTTP 401 or 403 from the transport, hides the whole collection until a successful resync. A timeout or rate limit keeps the previous authorized versions available for retry.

### Authorize private Google Drive and Microsoft connections

Signed-in users can connect operator-registered Google Drive or Microsoft OneDrive and SharePoint applications using OAuth 2.0 with PKCE (`S256`). Each connection creates a strictly owner-only delegated collection (`delegated=True`) with assistant access off by default. Project admins cannot list, search, preview or share another person's delegated collection, and detached background jobs never inherit delegated user credentials.

Register the OAuth client in Google Cloud or Microsoft Entra ID as an operator-owned application and configure the server environment alongside `FLOWDASH_SECRET_KEY` and `RequestIdentityResolver` (via `document_patterns(service)`):

| Environment variable | Meaning |
| --- | --- |
| `LUMEN_DOCUMENT_GOOGLE_CLIENT_ID` | Operator-owned Google OAuth client ID. Enables Google Drive authorization. |
| `LUMEN_DOCUMENT_GOOGLE_CLIENT_SECRET` | Optional Google client secret for confidential web applications. |
| `LUMEN_DOCUMENT_GOOGLE_MODE` | `recursive` (default, requests `drive.readonly`) or `picker` (requests `drive.file` only). |
| `LUMEN_DOCUMENT_GOOGLE_HOSTED_DOMAIN` | Optional Google Workspace domain (`hd`) required on the verified account. |
| `LUMEN_DOCUMENT_MICROSOFT_CLIENT_ID` | Operator-owned Microsoft Entra client ID. Requires `LUMEN_DOCUMENT_MICROSOFT_TENANT`. |
| `LUMEN_DOCUMENT_MICROSOFT_TENANT` | Pinned Microsoft Entra tenant GUID (UUID) or `organizations` (`common`, `consumers`, domain names and the consumer MSA tenant are refused). |
| `LUMEN_DOCUMENT_MICROSOFT_CLIENT_SECRET` | Optional Microsoft client secret for confidential web applications. |
| `LUMEN_DOCUMENT_MICROSOFT_MODE` | `recursive` (default, requests `Files.Read`) or `picker` (`Files.SelectedOperations.Selected`). |
| `LUMEN_DOCUMENT_MICROSOFT_SHAREPOINT` | Set to `true` to include `Sites.Read.All` alongside `Files.Read` in `recursive` mode. |
| `LUMEN_DOCUMENT_OAUTH_CALLBACK_ORIGINS` | Optional space-separated allowlist of exact HTTPS callback origins (for example `https://docs.example.org`). |

Register the exact redirect URI with each provider, matching the server prefix and mount:

```text
https://<host><prefix><mount>/lumen/documents/oauth/google/callback
https://<host><prefix><mount>/lumen/documents/oauth/microsoft/callback
```

Lumen binds each short-lived, one-use `state` and PKCE verifier to the project, live sign-in session, provider, connection reference and exact callback URL. Callbacks validate the OIDC `id_token` (`nonce`, `aud`, `azp`, `iss`, `sub` and tenant/domain) against `userinfo`, scrub query parameters from Tornado access logs, and reject write or unrecognized scopes. Each grant stores its approved capability set (`recursive` or `picker`): when only picker-selected files are approved, discovery and sync stay constrained to the selected items and folder-wide operations (`folder_sync`, `recursive_listing`, `change_feed`) are disabled.

Token refreshes are serialized across coroutines and workers via a SQLite lease and rotated atomically in encrypted storage so concurrent refreshes issue one request. Disconnecting, receiving `invalid_grant` or losing provider permission immediately closes access to the collection's documents, cancels active reads and syncs, and purges stored credentials. A revoked connection stays unavailable until the same owner completes a verified reconnect to the exact same provider account, tenant and client ID.

## Metrics

A metric is a named, described query over one of the app's sources, defined once in the `metrics:` section of the project file, `flowdash.yaml`, and shared by every dashboard and the agent. The file is panel-flowdash's project file: Lumen registers its `metrics:` section, and sections nothing registered are ignored with a warning, so the app's other settings live in the same file.

``` yaml
metrics:
  capacity:
    description: Installed wind capacity.
    source: turbines                 # the source's ref
    table: turbines
    measures:
      capacity_mw: {expr: "SUM(t_cap) / 1000.0", format: ",.1f", description: Rated capacity in MW}
      turbines: "COUNT(*)"
    dimensions:
      state: {column: t_state, description: Two-letter state code}
      online: {column: online, type: time, grains: [year, quarter, month]}
    parameters:
      since: {type: integer, default: 2005, column: p_year, op: ">="}

  top_projects:
    description: Projects ranked by installed capacity.
    source: turbines
    sql: SELECT p_name, SUM(t_cap) AS kw FROM turbines GROUP BY p_name ORDER BY kw DESC LIMIT :n
    parameters:
      n: {type: integer, default: 10, bounds: [1, 50]}
```

A metric with a `table` lets a **Lumen Metric** node pick its measures and the dimensions to group by, and truncate a time dimension to a `grain`. Its `limit` and `order_by` (columns, `-` first for descending) are parameters too, so a widget can set a top N; declare `limit: {type: integer, default: 10, bounds: [1, 50]}` to give them a default and bounds, and the node's config is the default otherwise. A metric with `sql` is one fixed read-only query, for rankings, windows and joins, whose `:name` placeholders are its parameters; each needs a `default` or `required: true`. Parameter types are `string`, `number`, `integer`, `boolean`, `date`, `datetime`, `list[<type>]` and `range[<type>]`, with an optional `default`, `required`, `bounds` and `options`. `options` and `bounds` check what a dashboard asks for; they are not access control, since anyone who can edit a dashboard can also write SQL on the same source. `format` is a [d3-format](https://d3js.org/d3-format) string, carried in the pipeline's schema with each description.

The node's `parameters` input takes a mapping of parameter values set in the inspector, e.g. `{"since": 2010}`, or the outputs of **Lumen Parameter** nodes wired to it, any number of them. A Lumen Parameter node names a value, such as a slider's, as one parameter: wire the slider to its `value` and its `parameters` output to the metric. The mapping also filters a column dimension by its name, e.g. `{"state": ["TX", "CA"]}`, with the value converted to the column's type. Values are converted to the declared type and refused outside the bounds or options, and enter the query as SQL literals, never as text. A value of None, such as an empty widget, takes the parameter's default, and an empty list filters nothing. In a SQL metric that means its `IN` or `NOT IN` condition is dropped when it is ANDed into the `WHERE` or `HAVING` of the query's outer `SELECT` (or of a `UNION` branch), and other items of the same `IN` are kept; anywhere else, such as under `OR`, in a subquery, a CTE, `NOT EXISTS`, a join or an aggregate's `FILTER`, an empty list is refused, since dropping the condition there could filter everything.

A filter node on a metric filters the rows before they are aggregated, so a filter on `t_state` feeds a chart of capacity by year; a filter on a measure filters the result. A date range on a time dimension that groups a `column` at a grain filters the rows' own times, so a weekly series filtered from a Wednesday keeps that week's rows from Wednesday on, and a global range filter on that dimension spans the rows' first and last times. A single date or a list of dates, such as a clicked bar, picks whole buckets, and so does a range brushed on a chart, which keeps the bars it highlights. A filter on a time dimension defined by an `expr` always picks whole buckets, and so does a range on a metric whose rows can't be read apart from the aggregation, such as one over a table that takes parameters. On a SQL metric, a filter on a column of a table the query's outer `FROM` or `JOIN` reads filters that table inside the query; tables read by a subquery or a CTE are left alone, so a share keeps its total.

The file is checked when the app starts: each metric's columns, its query with the defaults and every grain must work on its source, and a problem is reported with its line and column, e.g. `flowdash.yaml:10:7: Unknown column 't_sate' in dimension 'state'. Did you mean 't_state'?`. A metric over a source the app does not serve is left out with a warning.

A source node's preview lists its tables with their row and column counts and column names. Reading a table's schema counts its rows, so in the app a background worker reads each schema the source has not stored yet, for at most 20 tables, and the preview fills in when they are there. A schema read this way is remembered for two minutes. Headless use and agent tools see only what is already known and never query for it.

Selecting a source node shows its spec as YAML, read only, in the code panel under the canvas (with a panel-flowdash that supports it). The spec is redacted by allowlist: it keeps its structure and shows only values known to be safe, such as `type`, `port`, `schema`, table names, locations rebuilt from their scheme, host, port and path (user info and query dropped), and SQL as written with every string literal hidden unless it is a file or URL and every `SET`, `PRAGMA` or `CREATE SECRET` statement reduced to its keyword. Everything else, any shown word that looks like a token, and anything matching an environment variable's value reads `***`. This errs on hiding too much, but treat it as a safeguard rather than a guarantee, and keep credentials in environment variables or secret stores rather than in source specs.

## Nodes

| Node | Inputs | Config | Outputs |
| --- | --- | --- | --- |
| Lumen Source (`Lumen/source`) | | `ref` | `source` |
| Lumen Table (`Lumen/table`) | `source` (optional) | `ref`, `table`, `limit` | `pipeline` |
| Lumen Filter (`Lumen/filter`) | `pipeline`, `value`, `selection` | `field` | `filtered` |
| Lumen SQL (`Lumen/sql`) | `source` | `sql`, `table`, `limit` | `result` |
| Lumen Data (`Lumen/data`) | `pipeline` | | `data` |
| Lumen Metric (`Lumen/metric`) | `parameters` | `metric`, `measures`, `dimensions`, `grain`, `order_by`, `limit` | `result` |
| Lumen Parameter (`Lumen/parameter`) | `value` | `parameter` | `parameters` |

A SQL or metric node has one output, its `result`, and FlowDash converts it to what each input it feeds takes: a Lumen node gets the query as a pipeline, a component that takes a DataFrame gets its rows, one that takes a number, such as a KPI, gets the value of a result of one row of one number, and another SQL node's `source` gets the source plus the result as one more table. The node's output panel shows the result, with one line per connected input saying what it gets, e.g. *kpi gets 42*. Dashboards saved with the former outputs `pipeline`, `data` and `value` still load: their edges are read from `result`, converted to the form the old output had.

Charts, tables, maps and grids are FlowDash's own views (`Views/VegaLite`, `Views/Table`, `Views/DeckGL`, `Views/Grid`), which take any node's output on their `data` input; Lumen adds its chart design to theirs. `lumen serve` rewrites the dashboards, reports and chats its store saved with Lumen's former views (`Lumen/view`, `Lumen/table_view`, `Lumen/deckgl`) to the built-in views when it starts, with their `pipeline` input as `data`, and `lumen run` does the same for a dashboard file it loads.

Edges between Lumen nodes carry a Lumen pipeline rather than a table of rows, so the work happens in the source's engine. A table node fetches nothing by itself. A filter node fed by a widget, say a Select on `species`, adds `WHERE "species" = 'Adelie'` and the row limit to the query the source runs, rather than Lumen filtering all rows after fetching them. A filter's value can be a single value, a list (from a MultiChoice) or a `(start, end)` range; an empty value keeps every row.

Rows are fetched where they are needed: by a **Lumen Data** node, which outputs a DataFrame for any FlowDash component that takes one, by a chart, or by a node's own preview when it is shown. Every query is capped at 100,000 rows; a table or SQL node's `limit` can lower that.

### Querying an earlier result

Wired to another SQL node's `source`, a SQL node's `result` arrives as its source plus one more table, named by the node's `table`, holding the node's result, so that query can read the result by name next to the source's own tables, `SELECT region, SUM(amount) FROM paid_orders GROUP BY region`, or a table node can show it. Editing the first query runs the second again.

The result table is the first node's full query, not the rows its tile shows, so a follow-up counts every row even when the first node is capped. Lumen runs the follow-up as one statement on the original source, with each earlier query it reads written in as a CTE (`WITH paid_orders AS (...) SELECT ...`), so it works on every SQL source, not only DuckDB. Since SQL does not promise that a CTE keeps its `ORDER BY`, order the follow-up itself.

### Brushing a chart

A chart can filter the rest of the dashboard. Give its spec a selection param, such as an interval brush, `"params": [{"name": "brush", "select": {"type": "interval", "encodings": ["x"]}}]`, and wire its `selection` output to a filter node's `selection` input. Feed the chart and the filter from the same table or SQL node, and the KPIs, tables and other charts from the filter:

```
table --> chart (selection) --> filter <-- table
                                   |
                                   +--> data, KPIs, other charts
```

The chart keeps showing all its rows with the brush highlighted, and the filter adds the brushed predicates to the source's query: `WHERE "category" IN ('A', 'B')` for a brush across bars, `"price" BETWEEN ...` for a range, and `"date" >= ... AND "date" < ...` for the whole months a `yearmonth` brush covers. Clearing the brush restores every row. The chart reports a drag once it pauses for `debounce` milliseconds, 150 by default, so a drag runs one query rather than one per mouse move. Feeding the chart from the filter it drives would be a cycle, which the editor refuses.

The chart's check warns about selections a filter cannot apply exactly: a brush on bins without a fixed `step`, a brush on a repeating time unit such as `month`, and a point selection without `fields`.

### Global filters

With a panel-flowdash that has the dashboard filter bar, its filters reach the Lumen charts, tables and SQL results a dashboard shows, matched by column name, with no wiring. Each node adds the filters to the query of what it shows, as a filter node would: `WHERE "state" IN ('TX', 'OK')` or `"amount" BETWEEN ...`, with values written as quoted literals of the source's dialect. Only what the node shows is filtered; its outputs keep every row, so nodes downstream are not filtered twice. A select filter offers the column's distinct values, at most 1000, which the source computes with `SELECT DISTINCT` rather than by fetching rows, and a range filter its minimum and maximum. A chart fed by an aggregate without the column, say totals by category under a filter on state, is left unfiltered and says *Not filtered by State*, and a view can opt out of a filter in its **Tile** settings.

### Checks

Each node's config is checked before it is applied, whether it is typed in the editor's inspector or code panel, or set by an agent, and again when a dashboard is validated. A change that fails is refused and the node keeps its last config. Source and table nodes may only name a source the app provides, table nodes a table of their source, filter nodes a column of their input, and charts only columns of their input, with no data or URLs of their own.

SQL nodes accept one read-only `SELECT` or `WITH` query, checked in steps:

- Before a source is connected, the query must parse in the dialect of one of the app's sources and be read-only.
- Once a source is connected, it may only read the source's own tables.
- On DuckDB and Snowflake, which can stop a running statement, the engine then binds the query with `LIMIT 0`, so a misspelled column is refused without running the query. If the engine does not answer within 3 seconds the change is applied with the warning "Could not verify the query" (panel-flowdash releases without check warnings apply it silently), and the node reports any error when it runs the query.
- Other sources are never asked, since a slow check could not be stopped. There the query's columns are compared with the table schemas Lumen already read, when it has them, ignoring case, so a column is only refused when no column of that name exists.

A query placed before its source is connected is checked against the source when the node runs; the node reports what the engine refused, and validating the dashboard lists it.

## In your own app

The nodes are a FlowDash component library, so any FlowDash app can offer them:

``` python
from lumen.flowdash.app import build_routes
import panel as pn

pn.serve(build_routes(["penguins.csv"], db_path="dashboards.db"))
```

In a `flowdash serve` project, set `component_libraries = ["lumen.flowdash"]` in its `__init__.py` (or pass `--component-library lumen.flowdash`) and give the editor its sources under the `lumen.sources` key of its context:

``` python
from lumen.sources.duckdb import DuckDBSource

component_libraries = ["lumen.flowdash"]
editor_options = {"context": {"lumen.sources": {"data": DuckDBSource(uri="warehouse.duckdb")}}}
```

Each session's editor copies the `lumen.sources` dict, so adding or removing a source in one session does not reach another; the source objects themselves are shared. Without sources, a source node says how to provide them.

Lumen's agent reads every source the app provides by its ref, also on a dashboard with no source node yet, and its `add_sql` places a source node for a source when no node shows it. Placing or re-pointing a source or table node with the dashboard tools (`add_node`, `set_config`) needs no approval, since a `ref` can only name a source the app already lets the agent read. A project that wants approval for them can still list them in `agent_sensitive_components`.

The agent's `list_tables` lists the app's metrics with their descriptions, formats and parameters, and `add_metric` places a metric node, which needs no approval since it only names a metric the app defines. The agent prefers a metric that answers the question to writing SQL. A project sets the metrics under the `lumen.metrics` key of the context, e.g. `read_metrics(load_project("flowdash.yaml", context={"lumen.sources": sources}))` from `lumen.flowdash.metrics` and `lumen.flowdash.project`, which checks them against `sources`; `build_routes(project=...)` does that for you.

## What's removed in 2.0

Lumen 2.0 drops the 1.x dashboard runtime and the pieces only it used. There is no converter for 1.x YAML specs: rebuild a dashboard in the FlowDash editor, or with Lumen's agent. The Python data APIs (`Source`, `Pipeline`, the SQL transforms, `ConstantFilter`, `WidgetFilter`, `ParamFilter`, `Columns`, `Iloc`, `Range` and the views) stay. The Lumen AI explorer and its `lumen-ai serve` command are removed too: ask questions in the FlowDash app's Ask or with the notebook API.

| Removed | Replacement |
| --- | --- |
| YAML dashboard specs (`sources`, `pipelines`, `layouts`, `variables`, `defaults`, `config`, `auth`), `lumen.Dashboard`, `lumen.Layout`, `lumen serve spec.yaml`, `lumen-spec`, the dashboard builder and the gallery | FlowDash dashboards served by `lumen serve` and saved in its database; `lumen run` runs a dashboard's graph YAML without a server. |
| Layout trees (rows, columns, grids, tabs, accordions) and `Facet` cards per value combination | FlowDash tiles, groups and text blocks. A chart can facet itself with Vega-Lite; there are no generated cards per facet. |
| Templates, logos, themes, loading and traceback settings in `config:` | Branding and appearance only: the title, logo, favicon, color scheme and colors go in the project file's `theme:` section, and workspace options in `general:`. Classic templates, the loading switches and the traceback settings have no project-file equivalent. |
| YAML session hooks (`on_session_created`, `on_session_destroyed`, `on_loaded`, `on_error`, `on_update`) | None in the project file. In your own app use Panel's `pn.state.on_session_created` and `on_session_destroyed`. |
| `auth:` specs, claim mapping (`YamlAuthMapperPlugin`, `case_sensitive`) | FlowDash users, groups and permissions, and `allow_users`, `allow_groups`, `deny_users`, `deny_groups` on catalog sources, tables, metrics and analyses. Claims are not mapped automatically; set up permissions before serving data, since empty rules allow access. |
| `$variables` references and the `Constant`, `Widget`, `Parameter` and `EnvVariable` variables | FlowDash parameters and widget nodes wired to the nodes that use them, and `${NAME}` environment expansion in the project file. |
| The `URLQuery`, `Cookie`, `Header` and `UserInfo` session variables | None. |
| `DateFilter`, `DatetimeFilter`, `BinFilter` and `FacetFilter` | Filter nodes and the dashboard's global filters (select, range and date range). There is no facet expansion. |
| The pandas transforms `Aggregate`, `Astype`, `Compute`, `Corr`, `Count`, `DropNA`, `Eval`, `HistoryTransform`, `Melt`, `Pivot`, `PivotTable`, `Query`, `Rename`, `RenameAxis`, `ResetIndex`, `Sample`, `SetIndex`, `Sort`, `Stack`, `Sum`, `Unstack` and `project_lnglat` | FlowDash's Select, Sort, Aggregate, Derive and Filter transform nodes, SQL nodes, or an [analysis](analyses.md) for the rest. |
| `Pipeline.precache` | None. Source caching (`cache_dir`, `cache_per_query`) stays. |
| Full-table downloads in a dashboard (`Download` in a layout, CSV, JSON, XLSX and Parquet) | A node's data preview downloads its rows as CSV; reports export to HTML, PDF, DOCX, Markdown and notebooks. |
| The REST provider (`panel serve --rest-provider lumen`, `lumen.rest.publish`) | None. |
| The Lumen AI explorer: the `lumen-ai serve` command and its options (`--provider`, `--api-key`, `--model`, `--agents` and the rest), `ExplorerUI`, `ChatUI`, and the `lumen.ai` agents, coordinators, tools, source controls, reports, stories, embeddings and vector stores | Ask in the FlowDash app served by `lumen serve`, whose agent takes its models from `--agent-model` or the project file's `ai:` section, and the notebook API (`lumen.read(...).ask(...)`). |
| `IntakeSource`, `IntakeSQLSource`, `IntakeDremioSource` and `IntakeDremioSQLSource` | None. Materialize the data to files or a database Lumen reads (DuckDB, SQLAlchemy, Snowflake, BigQuery). |
