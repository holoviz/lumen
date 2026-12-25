# Ask about documents from Python

<div class="lumen-meta" markdown>
<span class="lumen-chip">:material-account-outline: Developer</span>
<span class="lumen-chip">:material-package-variant: lumen[docs]</span>
</div>

<p class="lead">Run read-only document Q&amp;A from Python with <code>DocumentAgentSession</code>, publish local PDFs through a <code>JobQueue</code>, and index changing folders with <code>SyncJob</code> and <code>IndexedLibrary</code>.</p>

!!! note "Before you start"
    You are on a POSIX machine with `pip install 'lumen[docs]'` installed and a configured model (local Ollama or an API key for OpenAI, Anthropic or OpenRouter). To ask about PDFs interactively in a notebook, see [Chat with a folder of PDFs](../../get-started/documents.md).

## Ask about a folder of PDFs with `DocumentAgentSession`

Put up to ten trusted PDFs (10 MiB total) in a local folder, or use Lumen's sample folder `examples/documents/`. Pass the library to `DocumentAgentSession` with `allow_document_text=True` and close both when finished:

```python
import asyncio
from contextlib import closing

from lumen.agent import DocumentAgentSession
from lumen.documents import DocumentLibrary


async def ask():
    with DocumentLibrary.from_folder("examples/documents") as library, closing(
        DocumentAgentSession("openrouter:openai/gpt-6-luna", library, allow_document_text=True)
    ) as session:
        turn = await session.ask(
            "According to page 1 of usgs-mcs2025-rare-earths.pdf, "
            "what was U.S. domestic production in 2024? Quote the exact sentence."
        )
        print(turn.error or turn.output)
        for number, source in enumerate(turn.citations, 1):
            print(number, source.title, source.page, source.quote)


asyncio.run(ask())
```

Replace the model string with a [local Ollama model](../../configuration/local_models.md) such as `"ollama:gpt-oss:20b"` to keep all document text on your machine.

The library stays local, but `allow_document_text=True` authorizes that model to receive filenames and excerpts; leave it `False` unless you trust the provider. Lumen also requires `sharing.share == "sample"` and `sharing.mask_pii == False` because it does not mask personal information in free-form prose. Document sessions are read-only, build no dashboard and withhold raw model traces and tool payloads.

### How PDF text extraction and verification work

Direct search scans five pages at a time, ignoring case, accents and ligatures while quoting the extracted text verbatim.

On two-column pages, Lumen detects repeated gaps between columns, reads down the left column first and restarts at headings spanning the gap. Running headers, footers and page numbers remain on the page without contributing search hits.

Page text leaves out invisible text (PDF render mode 3, except OCR text over an upright, unclipped scan covering at least half the page), transparent text, and pale, translucent or clip-only text that does not stand out from its background (within 40 grey levels of white and low saturation, so pure yellow is kept). Dark text on a dark background, text painted over later, unrelated clip paths and blend modes or soft masks stay intact. Words hyphenated across a line break are joined (`eighty-` followed by `five` reads `eightyfive`).

A figure citation supports **only the caption**. When `source.figure` is present, `source.figure.region` gives `(left, bottom, right, top)` in unrotated PDF coordinates (or `None` if ambiguous or missing). Check the original figure for values not written in the caption.

Lumen verifies quoted text and numbers against the cited passages rather than the model's interpretation, recording the file version and PDF quads for the exact glyphs. Follow-up turns receive the previous question and cited passages only after Lumen rechecks access and reopens the current versions.

Reprocess local PDFs published under an earlier parser profile to pick up layout-aware reading order and hidden-text filtering; old citations stay bound to their original extraction.

## Run a local PDF queue without a browser

For background ingestion on a POSIX host, store the SQLite WAL database and blobs in a private local directory outside every static root. This example validates a trusted local PDF and publishes it for on-demand page reads without building a search index or granting assistant access:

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
target = store.prepare(collection, "rare-earths")
with open("examples/documents/usgs-mcs2025-rare-earths.pdf", "rb") as source:
    job = queue.enqueue(
        target,
        source,
        title="usgs-mcs2025-rare-earths.pdf",
        profile=DocumentLibrary.parser_profile(),
        trusted=True,
    )
asyncio.run(DocumentWorker(queue).drain())
print(queue.progress(job))
```

!!! warning "Trust and containment"
    Pass `trusted=True` only for operator-trusted local files. The worker's process group bounds a parser's lifetime, **not its access to the host**. Uploads and remote files require a contained launcher (`PodmanLauncher`); without one, untrusted jobs fail with `containment_required`. See [Run a hosted PDF queue on Linux](../../configuration/flowdash.md#run-a-hosted-pdf-queue-on-linux).

In a server, construct `DocumentWorker` **after fork**, once per project owner, with a thread-safe permission callback that checks live permissions (never a fixed grant). Start it on the running event loop with `worker.start()`, supervise its task, `await worker.stop()` at shutdown, call `await worker.enqueue(...)` to bound staging I/O, offload synchronous store and queue calls via `asyncio.to_thread`, and schedule `store.cleanup()` periodically. Never start workers inside browser sessions.

`drain()` exits when no eligible jobs remain; run it again for delayed retries or leases left by a stopped worker. Leases default to 30 seconds and transient errors retry up to four times. Control jobs across restarts with `queue.pause(job)`, `queue.resume(job)` and `queue.cancel(job)`; higher `priority` runs first. A failed replacement keeps the previous version readable.

By default a worker runs up to two parsers (one per collection) and four concurrent input transfers. `Limits` defaults to 10 MiB per file, 500 pages, 40 million pixels per page at 72 dpi, 60 seconds, 512 MiB RSS and 8 MiB of output. Local indexing batches up to five pages under the same output limit.

## Sync a folder and query with `IndexedLibrary`

For a local folder or POSIX network mount (with stable device and inode numbers) that changes over time, dedicate one collection and keep its ID across runs. Keep the SQLite database and blobs on local disk:

```python
import asyncio
from pathlib import Path

from lumen.documents.connectors.local import LocalConnector
from lumen.documents.jobs import JobQueue
from lumen.documents.policy import Access, Policy
from lumen.documents.retrieval import IndexedLibrary
from lumen.documents.store import SQLiteStore
from lumen.documents.sync import SyncJob

store = SQLiteStore(Path.home() / ".lumen-documents", "reports", lambda *_: Access("local", write=True))
queue = JobQueue(store)
collection = store.create_collection(Policy(assistant=True))

with LocalConnector("examples/documents") as folder:
    job = SyncJob(queue, collection, folder, trusted=True)
    print(asyncio.run(job.run()))
    with IndexedLibrary(job.index) as library:
        print(asyncio.run(library.list()))
```

Pass `library` to `DocumentAgentSession` just as with `DocumentLibrary`. In a multi-user service, bind `PassageIndex` to each reader's session store rather than sharing the owner's index, and pass `launcher=launcher` instead of `trusted=True` for untrusted files.

To recognize scanned PDFs from Python, pass `ocr_language="eng"` to `SyncJob`, or run OCR on one trusted local publication with `await run_ocr(job.index, document_id, version, "eng", trusted=True)` from `lumen.documents.sync` (with Tesseract 5 and language packs on `PATH`, or `launcher=launcher` for hosted files).

### Handle large scans, schedules and checkpoints

If discovery exceeds 10,000 files or 25 GiB, sync pauses so you can inspect `job.progress()` and continue with `await job.run(confirm=True)`. Each file becomes searchable as soon as its pages or sections commit: `ready` counts new or restored publications, while `unchanged` includes content-identical renames. Always check `partial` before concluding a search found nothing.

Call `await job.run(interval=3600)` on a scheduler tick to sync at most hourly (early or overlapping ticks return `None`). When a provider asks to back off, `job.progress().retry_at` gives the earliest retry timestamp in Unix seconds. Cancel the task to resume from its checkpoint later, call `job.cancel()` to abandon a scan, `job.boost(external_id)` to prioritize a queued file, and `await job.run()` to rescan after failures.

Only a complete scan removes missing files; a failed replacement leaves the previous version readable, while a permission denial hides it immediately. If a network mount's identity changes, verify the path and create a new collection.

## Choose between direct reads and indexing with `prepare_search`

For PDFs already published to a project store, let Lumen pick between direct reads and indexed search for a given selection:

```python
tier, library = await reader.prepare_search(
    index,
    pages=pages,
    tokens=tokens,
    remaining=remaining,
)
```

Use a `DocumentLibrary` (`reader`) and `PassageIndex` (`index`) bound to the same owner store, pass upper bounds for the whole selection and repeat after additions. `ReadPolicy` defaults to:

1. **Direct reads** for local files and uploads up to 10 files, 10 MiB and the smaller of 32,000 tokens or one quarter of `remaining` context.
2. **Index on add** (reusing cached pages) up to 200 files, 500 MiB and 5,000 pages.
3. **Background sync** when neither bound fits or for synced remote collections; the returned `IndexedLibrary` searches committed files while sync continues.

For text and Office sections, character offsets are zero-based and end-exclusive within the extracted section: `section.raw_range(start, end)` maps offsets back to the extracted block before newline normalization and control-character stripping, `section.source_range` gives original line offsets for Markdown and plain text, and `section.path` identifies the DOM element for HTML.

## See also

- [Chat with a folder of PDFs](../../get-started/documents.md) for the CLI and notebook tutorial.
- [Read tables from PDFs](read-pdf-tables.md) for table extraction and cell citations.
- [Run a hosted PDF queue on Linux](../../configuration/flowdash.md#run-a-hosted-pdf-queue-on-linux) and [Connect a remote document worker](../../configuration/flowdash.md#connect-a-remote-document-worker) for production containment and remote connectors.

!!! flowdash "In FlowDash's docs"
    Document privacy rules align with FlowDash's data-handling and security model. See [Data Handling](https://panel-extensions.github.io/panel-flowdash/trust/data-handling/) and [Security Model](https://panel-extensions.github.io/panel-flowdash/trust/security-model/).
