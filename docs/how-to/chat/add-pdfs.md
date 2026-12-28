# Add PDFs to a project

<div class="lumen-meta" markdown>
<span class="lumen-chip">:material-account-outline: Admin</span>
<span class="lumen-chip">:material-file-document-multiple-outline: Data &gt; Documents</span>
</div>

<p class="lead">Upload files, connect local folders or remote stores, schedule background syncs, run local OCR on scanned PDFs and optionally enable local semantic search in a signed-in Lumen project.</p>

!!! note "Before you start"
    You have a signed-in Lumen project with `documents:` configured in `flowdash.yaml` and a running parser image. See [Enable documents in a signed-in project](../share/signed-in-documents.md) and [Run a hosted PDF queue on Linux](../share/hosted-pdf-queue.md). For single-user chat over a local PDF folder without sign-in, use [Chat with a folder of PDFs](../../get-started/documents.md).

## Browse the documents list

Open **Data > Documents** (`/data/documents`) to see every document you can read. Filter by filename (**Find by name**), **Collection**, **Type** or **Status** (`Direct`, `Queued`, `Indexing`, `Ready`, `Needs OCR`, `Failed`). **Direct** means the file has no saved search index.

<figure class="lumen-figure" markdown>
![Data Documents view showing the three USGS PDFs with filter controls and Upload documents button](../../assets/images/chat/documents-list-light.webp#only-light){ .lumen-shot }
![Data Documents view showing the three USGS PDFs with filter controls and Upload documents button](../../assets/images/chat/documents-list-dark.webp#only-dark){ .lumen-shot }
<figcaption>Data &gt; Documents lists every file you can read, its status, collection and management actions.</figcaption>
</figure>

Project sync and uploads accept PDFs, UTF-8 Markdown (`.md`, `.markdown`), HTML (`.html`, `.htm`), plain text (`.txt`) and, with `lumen[docs-office]`, Office Open XML documents (`.docx`, `.pptx`, `.xlsx`).

!!! warning "Filename filters on existing folder connections"
    An empty filename filter includes PDF, Markdown, HTML, plain text and Office files. Set `*.pdf, *.PDF` to limit a connected folder to PDFs only. The direct reader `DocumentLibrary.from_folder` still reads PDFs only.

Text files can contain up to 4 MiB, 10,000 sections and 50,000 characters per section, subject to the worker and index limits. Split longer paragraphs with blank lines. Lumen reads HTML 4 and XHTML exports as HTML, recovering visible text from mismatched tags without loading scripts, images or external resources; remove XML entity declarations and flatten nested tables before syncing. HTML tables and Markdown pipe tables keep their physical cells for citations without creating SQL tables.

Office files (`.docx`, `.pptx`, `.xlsx`) are validated before extraction: archives with unsafe paths, symlinks, duplicate entries, macros, ActiveX controls, external relationships, XML DTD/entity declarations, excessive XML nesting, excessive sheet dimensions or zip-bomb expansion ratios are rejected without leaving active artifacts. Formulas are never executed; XLSX cells with cached values use those values, while formulas without cached results carry an `uncached_formula` review warning. Hidden runs, hidden slides, hidden shapes, hidden sheets, hidden rows and hidden columns are excluded by default, and slide speaker notes are labeled separately.

Open any **Ready** file to read its indexed pages or sections with version and character offsets. With `panel-pdf` and the [PDF range endpoint](../share/hosted-pdf-queue.md#serve-pdf-ranges-to-a-viewer), Data also previews the original PDF. While a replacement is indexing or if it fails, the last good version stays readable unless access was withdrawn.

## Upload documents

Uploads are off by default and separate from table uploads. Set `documents.uploads: true` in `flowdash.yaml` to allow admins to upload, or supply a mapping to set byte limits or allow specific groups (omitting `groups` keeps uploads admin-only; if you list `groups`, even admins must belong to one):

```yaml title="flowdash.yaml (excerpt)"
documents:
  uploads:
    groups: [finance]
    max_bytes: 4194304
    quota_bytes: 104857600
```

In **Data > Documents**, choose **Upload documents**. Check the **Destination** before dropping files or opening the file picker because a drop starts uploading immediately. The default creates a **New private collection** with assistant access off. You can also choose a collection you own, except delegated collections and connected sources; new files inherit that collection's readers and assistant setting. Uploading never sends text to a model or grants model consent.

<figure class="lumen-figure" markdown>
![Upload documents dialog showing the Destination picker, privacy and assistant access notice, and drag-and-drop zone](../../assets/images/chat/upload-dialog-light.webp#only-light){ .lumen-shot }
![Upload documents dialog showing the Destination picker, privacy and assistant access notice, and drag-and-drop zone](../../assets/images/chat/upload-dialog-dark.webp#only-dark){ .lumen-shot }
<figcaption>Check the destination and privacy notice before dropping files into the Upload documents dialog.</figcaption>
</figure>

Each drop accepts up to 10 files and buffers at most 8 MiB in the browser. `uploads.max_bytes` defaults to 4 MiB and cannot exceed it; a lower `limits.max_bytes` still applies. The default 100 MiB per-user quota counts pending uploads and retained versions in upload collections, including trash, while synced folders and connected sources do not count. The dialog reports failures per file so you can retry only the files that failed.

A second drop creates new files even when filenames match. To update an existing file, select **Replace** on its row and drop one file; a failed replacement leaves the current version readable. Files show **Queued** or **Indexing** until processing finishes. If you disconnect mid-upload, reopen **Documents** with the same account to resume pending work after the previous worker's lease expires.

After each upload processing step, every open session rechecks access to each published document table on the server event loop. When sizing a deployment, account for open sessions times published tables.

### Attach a PDF directly in Explore

Users with upload permission can also select **Attach PDF** inside a signed-in chat. Check who can read the destination, confirm, then drop one PDF or pick a file. Choose a collection you own with assistant access already on, or as an admin opt in to assistant access for a new private collection (each question still asks for approval separately).

Wait for **Ready** before asking about the attached file. Only that upload joins the chat, even if other files share the name; if the destination was already in scope as a collection, the chat keeps its existing files as individual choices. Click a file chip to remove it from the chat without deleting the library copy. Leaving during processing keeps the upload in the library without attaching it to the next chat.

## Connect a local folder and schedule syncs

As a named admin, select **Connect folder** in **Data > Documents**, pick an approved root alias from `documents.roots` and optionally enter a relative subfolder. Enter comma-separated filename patterns such as `Report*.pdf, Summary*.PDF` to narrow the recursive scan.

Select **Estimate** to count matching files and bytes without copying files. Choose a **Manual**, **Hourly**, **Daily** or **Weekly** schedule, optionally turn on **Run local OCR on scans during sync**, and select **Start sync**. Each connection creates a private collection with assistant access off by default.

Discovery pauses for confirmation above 10,000 files or 25 GiB; choose **Confirm large sync** to continue, or **Cancel** and narrow the folder or patterns. Only the collection's admin owner sees the scan card and can **Pause**, **Resume**, **Cancel**, **Retry failed** or **Sync now**:

- Opening a queued file moves it ahead in the queue.
- **Retry failed** retries only the failed files from that scan; use **Sync now** when source files have changed.
- Pausing keeps the checkpoint across server restarts, and closing the page stops UI progress updates without stopping the background sync.

You can also declare folder schedules in `flowdash.yaml` under `documents.schedule:`; see [Restrict access and schedule sync](../share/signed-in-documents.md#restrict-collections-and-schedule-sync-in-yaml).

## Connect a remote PDF URL or S3 prefix

Both remote connectors require `FLOWDASH_SECRET_KEY` in the server environment so URLs, checkpoints and credentials stay encrypted in private project storage. Remote access is off by default until you allowlist exact origins or endpoint profiles.

=== "PDF URL"

    Allowlist approved HTTPS origins (including every redirect destination) in `LUMEN_DOCUMENT_HTTPS_ORIGINS`, separated by spaces:

    ```bash
    export LUMEN_DOCUMENT_HTTPS_ORIGINS="https://files.example.org https://cdn.example.org"
    ```

    To allow a public file over plain HTTP, list its origin separately in `LUMEN_DOCUMENT_PUBLIC_HTTP_ORIGINS`. Plain HTTP accepts neither credentials nor query strings; never use it for private files. See [Connect a remote document worker](../share/hosted-pdf-queue.md#outbound-policy-for-remote-workers) for outbound transport checks.

    As a named admin, open **Data > Documents > Connect remote**, enter one PDF URL, an optional bearer token (HTTPS only), a size limit and a sync schedule. The server must return an uncompressed `application/pdf` response.

    Select **Test connection** to check headers (a first-byte `GET` for HTTPS so GET-signed URLs work, or `HEAD` for plain HTTP) and read the size estimate from `Content-Range`, falling back to `Content-Length` if the server ignores the range. The smaller of the chosen limit, the worker limit and 64 MiB applies even when the server omits a size.

    If the [connection is blocked](../../assets/images/web-pdf-blocked.png), check the approved origins, public address, credentials and server key. Once the [transfer estimate](../../assets/images/web-pdf-estimate.png) appears, select **Save and sync** to create a private collection with assistant access off. Lumen lists the [synced file](../../assets/images/web-pdf-sync.png) as `Remote document.pdf` and does not follow links inside it.

    Use **Edit connection** to change the schedule or replace the token (leaving the token blank keeps the saved one; changing the URL or size limit requires a new connection). **Sync now** sends the previous `ETag` or `Last-Modified` header on direct HTTPS downloads so a `304 Not Modified` skips re-downloading; redirects, public HTTP and unvalidated responses compare downloaded bytes. A failed transfer or parse keeps the last good version readable, while HTTP 401, 403, 404 or 410 hides the file until a successful sync.

=== "Amazon S3 / S3-compatible"

    Install the cloud connector extra on the POSIX server:

    ```bash
    pip install 'lumen[docs-cloud]'
    ```

    Define each approved public HTTPS endpoint profile in `LUMEN_DOCUMENT_S3_PROFILES` before starting the project (arbitrary endpoints are rejected):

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

    Lumen never reads `AWS_*` or proxy environment variables as credential or endpoint fallbacks. Enter explicit credentials in the form (or `${FLOWDASH_CONNECTOR_*}` references allowed by `FLOWDASH_CONNECTOR_SECRET_ENV_VARS`), or attach an operator `identity` callback in server code.

    Open **Data > Documents > Connect remote** and choose **Amazon S3 / S3-compatible**. Pick an endpoint profile, enter the bucket, optional key prefix, optional comma-separated filename globs (such as `*.pdf, *.md`), credentials, a per-file size limit and a schedule. Select **Test connection** to estimate matching files and bytes without downloading object bodies; prefixes above 10,000 files or 25 GiB pause for confirmation after discovery.

    <figure class="lumen-figure" markdown>
    ![S3 prefix estimate in the Connect remote dialog](../../assets/configuration/s3-prefix-estimate.png){ .lumen-shot }
    <figcaption>Test connection counts matching objects and total bytes before saving or downloading.</figcaption>
    </figure>

    Select **Save and sync** to create a private collection with assistant access off. Object keys stay opaque and are encrypted in private checkpoints. Each object is indexed individually so finished files become searchable while remaining objects queue or retry.

    <figure class="lumen-figure" markdown>
    ![Partial S3 prefix indexing with completed files and a retryable failure](../../assets/configuration/s3-partial-retry.png){ .lumen-shot }
    <figcaption>Completed files become readable immediately while failed or queued objects can be retried independently.</figcaption>
    </figure>

    Repeat syncs compare ETag (including multipart ETags), version ID and byte size to skip unchanged objects without downloading bytes, and use conditional reads (`If-Match` and version ID when available) to catch objects modified mid-download. Deletions are inferred only after a complete listing. A 401 or 403 suspends the connection and hides its publications until a successful sync. Editing the profile, bucket, prefix, filters or size limit requires re-entering credentials.

    **Azure Blob, ADLS Gen2 and GCS.**

    With `lumen[docs-cloud]` installed and `FLOWDASH_SECRET_KEY` set, configure operator-approved HTTPS profiles in `LUMEN_DOCUMENT_AZURE_PROFILES` and `LUMEN_DOCUMENT_GCS_PROFILES`:

    ```bash
    export LUMEN_DOCUMENT_AZURE_PROFILES='{
      "corp-blob": {
        "label": "Azure Blob (contoso)",
        "endpoint": "https://contosostorage.blob.core.windows.net",
        "namespace": "blob"
      },
      "corp-adls": {
        "label": "ADLS Gen2 (contoso)",
        "endpoint": "https://contosostorage.dfs.core.windows.net",
        "namespace": "adls"
      }
    }'
    export LUMEN_DOCUMENT_GCS_PROFILES='{
      "gcp-main": {
        "label": "Google Cloud Storage",
        "endpoint": "https://storage.googleapis.com"
      }
    }'
    ```

    Azure Blob profiles use `obstore`'s `AzureStore` with explicit credentials (`bearer_token`, `sas_token` or `account_key`). ADLS Gen2 profiles (`"namespace": "adls"`) use a guarded DFS REST adapter that normalizes hierarchical directory markers, enforces directory path boundaries, resumes via `x-ms-continuation` tokens and treats per-file POSIX ACL 403 responses separately from account-level denials. GCS profiles use a guarded JSON API adapter with `nextPageToken` pagination, explicit OAuth2 access tokens or service account JSON keys (minted only against the profile's approved `token_uri`), and generation-pinned conditional reads.

    Lumen never reads ambient `AZURE_*`, `GOOGLE_*` or proxy environment variables as a credential or endpoint fallback, and never displays SAS tokens or credentials in URLs, labels, checkpoints or logs. Editing the endpoint profile, storage account, container/filesystem, GCP project, bucket, prefix, filters or size limit invalidates saved credentials and requires entering them again.

    As a named admin, open **Data > Documents > Connect remote** and choose **Azure Blob / ADLS Gen2** or **Google Cloud Storage**. Use **Test connection** to estimate matching files and bytes without downloading object bodies, then **Save and sync** to run background indexing through the shared queue and remediation cards.

    ![Azure ADLS Gen2 directory configuration with masked SAS field](../../assets/configuration/azure-directory-config.png){ .lumen-shot }

    ![Azure and GCS collection status with masked connection edit fields](../../assets/configuration/gcs-collection-status.png){ .lumen-shot }

    Same-name objects in different directories stay separate documents. Repeat sync validates ETag, version or generation and size, skipping unchanged objects. A failed listing page preserves existing publications and resumes from the saved continuation token. Per-file 403 denials hide only the denied file without implying deletion of other files; confirmed 401 or listing denials suspend the collection and hide stale previews until a successful sync.

## Recognize scanned PDF pages with OCR

OCR is off by default. Install Tesseract 5 and its language packs in the parser image (or on `PATH` for trusted local Python jobs) inside Tesseract's default data directory, because the worker does not inherit `TESSDATA_PREFIX`. Lumen never downloads language packs or sends page images to a model, and recognized text follows the same sharing rules as native text.

In **Data > Documents**, open a PDF marked **Needs OCR**. With write access, review the page estimate, choose the language and select **Run OCR**. To recognize new and changed PDFs automatically during folder sync, enable **Run local OCR on scans during sync** when connecting the folder.

PDFium renders only pages with little text and substantial image coverage or unreadable encoding, skipping blank pages. Folder sync recognizes at most the first 25 scanned pages per PDF and leaves the rest marked **Needs OCR**; for **Run OCR**, split larger scanned files into PDFs of at most 25 such pages each. Lumen renders at 216 dpi with a 12 million pixel cap per page, subject to the worker's lower limits and per-page timeout (60 seconds by default). If OCR fails or is cancelled before publication, the previous text stays searchable.

Every OCR citation records `citation.ocr_confidence` (the lowest Tesseract word score in the quote, 0 to 100, not a probability), or `None` for native text. Check numbers and names against the original page. When `panel-pdf` supports on-demand OCR layers (`ocr_text_layers`), the preview and citation inspector load only the visible page's OCR words after rechecking live permissions, version and extraction, and clear them immediately on page change or access loss.

## Enable optional local semantic search

Indexed project documents search with SQLite FTS5 by default. To also surface related passages when wording differs, install one of the extras below on the POSIX server and point `LUMEN_DOCUMENT_MODEL` at the absolute path of a trusted, read-only directory outside project inputs and static roots. Copy the weight files there before starting the server; the encoder never downloads weights.

| `LUMEN_DOCUMENT_ENCODER` | Install | Model | Files in `LUMEN_DOCUMENT_MODEL` |
| --- | --- | --- | --- |
| `static` (default when enabled) | `lumen[docs-embed]` | `minishlab/potion-base-8M` | `tokenizer.json` and `model.safetensors` |
| `bge` | `lumen[docs-onnx]` | `BAAI/bge-small-en-v1.5` | `tokenizer.json` and `onnx/model.onnx` copied as `model.onnx` |

Restart after changing the files or environment variables; unset `LUMEN_DOCUMENT_MODEL` and restart to turn semantic search off. Each project with a `documents:` store runs one local encoder process that checks every 30 seconds (and when table cards change) for new chunks and table cards and embeds them in batches of 32 in the background so search never blocks. If the worker fails to start, check the server log; it retries after ten minutes.

To rerank fused passage and table-card candidates with a local ONNX cross-encoder, also set `LUMEN_DOCUMENT_RERANKER` to the absolute path of a read-only directory containing `tokenizer.json` and `model.onnx` (requires `lumen[docs-onnx]`). The search tool reports `hybrid+rerank` when reranking succeeds, `hybrid` when combining lexical and cosine ranks, or a `lexical:` fallback reason while the index is incomplete, if the encoder fails, if vectors and chunk IDs exceed 256 MiB per project, or if semantic search takes more than two seconds.

!!! tip "Test unanswerable questions before enabling"
    Both encoders returned passages for every unanswerable question in the [offline evaluation](https://github.com/holoviz/lumen/blob/branch_2.0/tests/evals/README.md#optional-local-semantic-search). Check questions that have no answer in your documents before turning semantic search on.

## See also

- [Check a citation](check-a-citation.md) to preview source numbers, inspect PDFs and compare reports.
- [Read tables from PDFs](read-pdf-tables.md) to review extracted tables and publish them to Data.
- [Enable documents in a signed-in project](../share/signed-in-documents.md) and [Share and remove files](../share/signed-in-documents.md#share-collections-and-individual-files) for collection access, trash and retention.

!!! flowdash "In FlowDash's docs"
    Document libraries rely on FlowDash sign-in, private sessions and access controls. See [Data Handling](https://panel-extensions.github.io/panel-flowdash/trust/data-handling/), [Security Model](https://panel-extensions.github.io/panel-flowdash/trust/security-model/) and [Manage Permissions](https://panel-extensions.github.io/panel-flowdash/how-to/manage-permissions/).
