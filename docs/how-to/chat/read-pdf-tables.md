# Read tables from PDFs

<div class="lumen-meta" markdown>
<span class="lumen-chip">:material-account-outline: Developer · Builder</span>
<span class="lumen-chip">:material-package-variant: lumen[docs-tables]</span>
</div>

<p class="lead">Extract ruled and horizontal tables from PDFs with <code>PDFTables</code>, search verified cell citations, review candidates beside the original page and explicitly publish approved tables to Data.</p>

!!! note "Before you start"
    You are on a POSIX machine with `pip install 'lumen[docs,docs-tables]'` installed (or a hosted parser image that includes `pdfplumber>=0.11.7,<0.12` and `/opt/parser/pdf_tables.py`).

## Extract tables from a trusted local PDF

`PDFTables` detects ruled grids and rows separated by horizontal rules using a separate parser profile. Detection never creates a SQL source automatically, and the hosted upload queue does not publish tables without review.

!!! warning "Trusted local files only"
    `PassageIndex.publish` bypasses queue validation and lease checks, so use it only on operator-trusted local files. Never pass an untrusted upload directly to `PassageIndex.publish`; for files that already passed the hosted queue, use `PDFTables(launcher=...)` instead.

This example indexes a trusted local PDF containing a ruled or horizontally separated table, extracts every table candidate and stitches multi-page tables back together:

```python
import tempfile
from pathlib import Path

from lumen.documents.index import PassageIndex
from lumen.documents.jobs import PDFTables
from lumen.documents.policy import Access, Policy
from lumen.documents.store import SQLiteStore
from lumen.documents.tables import stitch

with tempfile.TemporaryDirectory() as tmp:
    store = SQLiteStore(Path(tmp), "reports", lambda *_: Access("local", write=True))
    index = PassageIndex(store)
    extract = PDFTables()
    collection = store.create_collection(Policy(assistant=True))
    with open("reports/annual.pdf", "rb") as source:
        version = index.publish(
            store.prepare(collection, "annual"),
            source,
            title="Annual report",
            parser_profile=extract.profile,
            extract=extract,
        )

    first = index.read(version.document_id, 1)
    pages = (index.read(version.document_id, n) for n in range(1, first.page_count + 1))
    for table in stitch(t for page in pages for t in page.tables):
        print("Pages:", table.pages, "Confidence:", round(table.confidence, 2), "Warnings:", table.warnings)
        print("Headers:", table.headers)
        for row in table.data_rows[:3]:
            print([(cell.raw, cell.suggested_value, cell.warnings) for cell in row])
```

PDFium reads the page text while a separate `pdfplumber` process finds the table grids, batching up to five pages at a time locally. `stitch` keeps each page's header cells in `table.rows` and omits them from `table.data_rows`. Borderless tables without rules return no pass-1 candidates; see [Optional local ML second pass for borderless tables](#optional-local-ml-second-pass-for-borderless-tables) below.

## Search tables and verify cell citations

Wrap the index in `IndexedLibrary(index)` to search extracted tables and verify cell citations. Direct reads through `DocumentLibrary` return page text without table metadata and cannot verify a cell citation. `prepare_search` reuses saved cells when it selects the index.

Search ranks groups of rows alongside their column headings, but citations always quote the original extracted text. On a table hit:

- `hit.cell` gives the page, zero-based row and column, and the cell's unrotated PDF quad.
- `hit.quads` locates the quoted glyphs on the page.
- A long row may produce several search entries.

FlowDash keeps SQL access separate from document search. In a document session, every SQL source must use a private in-memory DuckDB connection locked down with `source.lock_down([])` (even sources unrelated to the documents, since an open connection could read local files). Projects without documents do not require locked connections.

## Understand confidence scores, warnings and limits

Check the original page before trusting suggested types or values:

- `table.confidence` is a heuristic, not a probability.
- A sparse grid can be a diagram (`possible_diagram`), headings can span columns (`merged_header`), and values such as `1,234` can be locale-ambiguous (`ambiguous_number`, kept as text by default).
- The detector skips borderless prose and caps each page at 16 grids, 64 columns and 4,096 cell positions.
- If table detection fails on a page, Lumen records the error on `page.table_error` and marks search coverage partial while keeping the page prose readable. A missing `pdfplumber` dependency stops publication with an installation hint.
- In FlowDash, **Needs OCR** can also mean table detection failed on a page; inspect `page.table_error` before assuming the page is a scan.

## Review and publish a table to Data

A document manager can review extracted tables (from PDFs or Office files) beside the source page in **Data > Documents**, check warnings and highlighted cell coordinates, override column headers, column types and the table name, and explicitly click **Publish to Data** (or **Unpublish**).

<figure class="lumen-figure" markdown>
![Extracted Tables review beside the source PDF with warnings and highlighted cell](../../assets/configuration/document-table-review.png){ .lumen-shot }
<figcaption>Review headers, normalized cell values, warnings and highlighted coordinates beside the source PDF before publishing.</figcaption>
</figure>

Published tables appear immediately in **Data > Tables**, dashboards, SQL nodes, Lumen analyses and FlowDash charts for authorized sessions. The table drawer's **View source document** action jumps straight back to the original PDF region or structural locator.

## Combine quoted cells and computed SQL in chat

In chat, Lumen separates direct cell evidence from SQL calculations. Read-only `list_document_tables`, `preview_document_table` and `quote_document_cell` tools inspect extracted tables within the turn budget and bind each quoted value to its exact `cell_id`, page and glyph coordinates, so direct cell quotes require no SQL. When a table has not been reviewed and published to Data, the assistant cannot compute sums or aggregates from it and shows a review-needed notice; only users with document management permission see the **Review in Data** action, and agents never have a table publish tool.

When a published document table whose parent document and collection allow assistant access is selected in scope, either alone or in a mixed scope alongside permitted confined SQL sources, the assistant runs queries with `add_sql` (preserving `answered_from_run_sql` so raw `run_sql` cannot answer without placement) and can chart the result with `add_chart`. SQL answers show the SQL node name, query and contributing table and version provenance rather than a fabricated cell ID. Assistant flags, sharing policy, catalog ACLs, SQL scope and engine confinement are checked at execution time. Persistent edits derived from document evidence require explicit user confirmation and refuse free-text or secret-bearing copies, while protected chat turns record both document and SQL table dependencies so revoking access or unpublishing a table invalidates replay immediately.

![Quoted cell answer with cell ID and highlighted PDF region](../../assets/configuration/document-sql-quoted-cell.png)

![SQL-backed result card with chart and table/version provenance](../../assets/configuration/document-sql-provenance-card.png)

![Review-needed notice with permission-gated Review in Data action](../../assets/configuration/document-sql-review-needed.png)

<figure class="lumen-figure" markdown>
![Published document table drawer in Data with View source document provenance action](../../assets/configuration/document-table-drawer.png){ .lumen-shot }
<figcaption>Published document tables appear in Data &gt; Tables with a direct link back to the source passage.</figcaption>
</figure>

<figure class="lumen-figure" markdown>
![Saved FlowDash chart and analysis over a published document table](../../assets/configuration/document-table-chart.png){ .lumen-shot }
<figcaption>Once published, dashboards, SQL nodes and analyses query the table like any other Lumen source.</figcaption>
</figure>

### Publish from Python

For a document indexed with the project's `PDFTables(launcher=...)` profile, inspect candidates and publish through `editor.context[DOCUMENT_SESSION]` after checking every cell and warning:

```python
from lumen.flowdash.project import DOCUMENT_SESSION

session = editor.context[DOCUMENT_SESSION]
(review,) = session.tables.candidates(document_id)
print(review.candidate.headers, review.candidate.warnings)
for row in review.candidate.data_rows:
    print([(cell.page, cell.raw) for cell in row])

# Only after verifying the values and the document's sharing rules:
publication = session.tables.publish(
    review, "Sales 2026", [("Account", "text"), ("Amount", "decimal")]
)
print(publication.ref, publication.table, publication.columns)
```

Use `publication.ref` on a `Lumen/source` node and the normalized SQL table name (for example `sales_2026`) in `SELECT SUM(amount) FROM sales_2026`. Each ref identifies one approval even when two documents share a table name. The private document database stores the Parquet bytes, reviewed schema and cell evidence together; the dashboard saves only the ref. After binding, `session.tables.lineage(publication.ref).data_rows` returns the original cells in publication order before SQL sorting or aggregation.

Every column requires a label and one of four types:

| Type | Storage and behavior |
| --- | --- |
| `text` | UTF-8 string. |
| `integer` | Signed 64-bit integer; blank cells become `NULL`. |
| `decimal` | Up to 38 digits stored and aggregated exactly in DuckDB (SQL node and analysis results convert to 64-bit floats with ~15 significant digits); blank cells become `NULL`. |
| `date` | ISO `YYYY-MM-DD`; blank cells become `NULL`. |

Publication rejects incomplete or merged data rows, ambiguous conversions such as `1,234`, and column names that collide after normalization. SQL names use lowercase ASCII letters, digits and underscores; names starting with a digit or matching a DuckDB/SQL keyword receive a `t_` prefix (`Left` becomes `t_left`, `Force` becomes `t_force`) so they work without quotes.

Each pipeline read rechecks the parent document version and permissions, even on cached rows. Revoking access blocks future reads (though it cannot recall DataFrames already handed to downstream nodes). An analysis over a document table must return a DataFrame or a pipeline over the same document rather than an arbitrary object or view.

To withdraw a table, call `session.tables.unpublish(publication.ref)`. Changing the collection or document sharing policy, replacing the document, deleting it or losing it during sync also withdraws affected approvals. Restoring a deleted document does not revive old dashboard refs; review and publish again to issue a new ref. Folder sync preserves indexed cells whenever the PDF and text parser are unchanged.

## Optional local ML second pass for borderless tables

When ruled and horizontal detection miss a borderless or merged table, an administrator can opt in to a local second pass through the Python API with `ExtractorRegistry` and `DoclingTableAdapter`. Base `lumen`, `lumen[docs]` and `lumen[docs-tables]` stay light.

Install `lumen[docs-ml]` (which pulls the minimal permissive `docling-slim[convert-core,format-pdf-pypdfium2,models-local]` subset with `PyPdfiumDocumentBackend`) and preprovision local Docling model weights (`docling-project/docling-models`, licensed under `CDLA-Permissive-2.0` and `Apache-2.0`) in an absolute read-only directory. On Linux, default PyPI `torch` wheels include proprietary NVIDIA CUDA packages, so permissive-only Linux deployments should install CPU-only PyTorch wheels (or conda-forge `pytorch-cpu`) alongside `docling-slim`.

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

Optional ML extractors are off by default, selected only through the Python/operator API (never from document content or entry points), and restricted to explicitly requested low-confidence pages (at most 25 pages per document) under the existing process, time, memory and pixel budgets (`12,000,000` pixels at 144 dpi). The helper sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`, disables remote services and OCR/enrichment downloads, audits code and weight licenses against a permissive SPDX allowlist, and blocks copyleft PDF/layout imports.

Returned boxes map to `TableCandidate` with `method="ml:<name>"` and an `ml_second_pass` warning. Whenever model text disagrees with PDFium glyphs or an overlapping pass-1 candidate, Lumen keeps the authoritative PDF text, suppresses automatic numeric coercion, and flags `conflicting_numbers`, `text_disagreement` or `uncertain_cell`. If cell-level coordinates are missing, the cell cites the table region quad with `region_citation` and empty glyph ranges. Missing weights or inference errors preserve pass-1 candidates, record an `ml_*` code on `page.table_error` (readable via `explain_ml_error(page.table_error)`), and never auto-publish tables.

Before enabling `docs-ml` for users, measure cell F1, runtime, peak memory and diagram false positives on held-out borderless fixtures with `compare_table_fixtures` and `meets_enablement_gate`, or run:

```bash
LUMEN_TEST_DOCLING_WEIGHTS=/abs/path/to/weights pixi run -e docs-ml \
  pytest lumen/tests/documents/test_ml_tables.py -k live_docling
```

## See also

- [Ask about documents from Python](documents-in-python.md) for local queues, `SyncJob` and `IndexedLibrary`.
- [Add PDFs to a project](add-pdfs.md) for uploading files and syncing folders.
- [Check a citation](check-a-citation.md) for inspecting cited cells and passages.

!!! flowdash "In FlowDash's docs"
    Published document tables use FlowDash's provenance actions and session security boundaries. See [Node Actions and Provenance](https://panel-extensions.github.io/panel-flowdash/how-to/node-actions/) and [Security Model](https://panel-extensions.github.io/panel-flowdash/trust/security-model/).
