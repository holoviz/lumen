# Chat with a folder of PDFs

<div class="lumen-meta" markdown>
<span class="lumen-chip lumen-chip--primary">:material-clock-outline: 10 minutes</span>
<span class="lumen-chip">:material-key-outline: Needs lumen[docs] and a model key (or Ollama)</span>
<span class="lumen-chip">:material-account-outline: Analyst</span>
</div>

<p class="lead">Point Lumen at a local folder of PDFs, ask questions in plain words, check the numbered sources under each answer and inspect a citation against the original page.</p>

## Install the document extras and get the sample PDFs { .step }

Install the `docs` extra, which adds `pypdfium2`, `pypdf` and `panel-pdf`:

```bash
pip install 'lumen[docs]'
```

Lumen's repository includes three small public-domain PDFs in [`examples/documents/`](https://github.com/holoviz/lumen/tree/branch_2.0/examples/documents): two-page chapters on cobalt, lithium and rare earths from the U.S. Geological Survey's *Mineral Commodity Summaries 2025* (2.2 MB total, U.S. Government works in the public domain under 17 U.S.C. § 105). You can also point `--documents` at any local folder of up to 10 trusted PDFs (10 MiB total).

## Serve the folder { .step }

Run `lumen serve --documents` on a trusted, single-user macOS or Linux machine from a directory that has **no** `flowdash.yaml`:

=== "OpenRouter"

    ```bash
    export OPENROUTER_API_KEY="sk-or-..."
    lumen serve --documents examples/documents \
      --agent-model openrouter:openai/gpt-6-luna --show
    ```

=== "OpenAI"

    ```bash
    export OPENAI_API_KEY="sk-..."
    lumen serve --documents examples/documents \
      --agent-model openai:gpt-6-luna --show
    ```

=== "Local (Ollama)"

    ```bash
    ollama pull gpt-oss:20b
    lumen serve --documents examples/documents \
      --agent-model ollama:gpt-oss:20b --show
    ```

!!! warning "Single-user loopback mode"
    Anyone who can reach this server can read the PDFs. Lumen binds to `127.0.0.1` only: do not forward the port or put a reverse proxy in front of it. `--documents` runs one process and one model separately from FlowDash projects, SQL sources and saved dashboards, with no sign-in or sharing.

## Review the model and enable document chat { .step }

Before Lumen opens the folder, the page shows the **Ask about local PDFs** consent screen naming the model that will receive your questions, PDF filenames and quoted passages.

Check the model name, then select **Enable document chat**. Lumen reads files locally and keeps the conversation in memory for this session only. Document chat refuses to start if `LUMEN_AI_SHARE` is set to `schema` or `none`, or if `LUMEN_AI_MASK_PII` is enabled, because Lumen does not mask personal information inside free-form prose.

## Ask a question and read the numbered sources { .step }

Type a question in the chat box:

```text
According to page 1 of usgs-mcs2025-rare-earths.pdf, what was U.S. domestic production
in 2024? Quote the exact sentence.
```

Each answer cites its passages with inline numbers such as `[1]` and lists every verified source under **Sources**, with the filename, page number and exact extracted excerpt. Expand the step summary above the answer to see which document tools ran (`Listed the documents`, `read a passage`, `searched the documents`).

<figure class="lumen-figure" markdown>
![Local PDF chat answering a question about 2024 U.S. rare earth production with inline citation [1] and the Sources block showing usgs-mcs2025-rare-earths.pdf, page 1 and the verified quote](../assets/images/get-started/docs-local-answer-light.webp#only-light){ .lumen-shot }
![Local PDF chat answering a question about 2024 U.S. rare earth production with inline citation [1] and the Sources block showing usgs-mcs2025-rare-earths.pdf, page 1 and the verified quote](../assets/images/get-started/docs-local-answer-dark.webp#only-dark){ .lumen-shot }
<figcaption>Local PDF chat verifies quoted text and numbers against the extracted page text before showing the answer.</figcaption>
</figure>

Lumen checks the quoted text and numbers against the cited passages, not the model's interpretation. Direct search scans five pages at a time and matches literal text, so a partial search or a scanned page that needs OCR does not rule out an answer. Follow-up questions can reuse the earlier question and verified passages after Lumen rechecks the files on disk.

## Inspect a citation on the original page { .step }

`lumen serve --documents` lists verified quotes under **Sources**. To highlight a citation directly on the original PDF page against the same folder, open `examples/documents/` from a notebook with `DocumentLibrary.from_folder` and call `answer.open_citation(0)` (pass a pydantic-ai `Model` object from `infer_model` so `open_citation` can verify the approved model):

```python
from pathlib import Path
from pydantic_ai.models import infer_model
from lumen.documents import DocumentLibrary
from lumen.notebook import aask

library = DocumentLibrary.from_folder(Path("examples/documents").resolve())
model = infer_model("openrouter:openai/gpt-6-luna")
answer = await aask(
    "According to page 1 of usgs-mcs2025-rare-earths.pdf, what was U.S. domestic production in 2024? Quote the exact sentence.",
    llm=model,
    documents=library,
    allow_document_text=True,
)
[(c.title, c.page, c.start, c.end) for c in answer.citations]
```

```text
[('usgs-mcs2025-rare-earths.pdf', 1, 209, 298)]
```

Display `answer.open_citation(0)` in the next cell while `library` is still open. With `panel-pdf` installed (`lumen[docs]`), it returns a `PDFViewer` scrolled to page 1 with **Citation 1** highlighted over the exact quoted sentence (without `panel-pdf`, it shows the verified quote text). Call `library.close()` when you finish inspecting citations.

### Citation popover and inspector in a signed-in project

In a signed-in document project (configured under `documents:` in `flowdash.yaml` with the PDF range endpoint enabled), every `[1]` marker in the web app is an interactive badge:

- Hover over `[1]` or focus it with <kbd>Tab</kbd> to open the citation popover with the document name, collection ID, page number and exact verified excerpt.

<figure class="lumen-figure" markdown>
![Citation popover on a signed-in document chat showing the verified quote from usgs-mcs2025-rare-earths.pdf, page 1](../assets/images/get-started/docs-citation-popover-light.webp#only-light){ .lumen-shot }
![Citation popover on a signed-in document chat showing the verified quote from usgs-mcs2025-rare-earths.pdf, page 1](../assets/images/get-started/docs-citation-popover-dark.webp#only-dark){ .lumen-shot }
<figcaption>Hover or focus a citation badge to preview the exact passage and extraction method.</figcaption>
</figure>

- Click the badge or press <kbd>Enter</kbd> to open the citation inspector beside the answer. With `panel-pdf` installed, the inspector highlights the exact cited text on the original PDF page, lets you move with **Previous source** and **Next source**, and opens the document in **Data** via **Open in Data**.

<figure class="lumen-figure" markdown>
![Citation inspector displaying the rendered page of usgs-mcs2025-rare-earths.pdf with Citation 1 highlighted on the exact quoted sentence](../assets/images/get-started/docs-citation-inspector-light.webp#only-light){ .lumen-shot }
![Citation inspector displaying the rendered page of usgs-mcs2025-rare-earths.pdf with Citation 1 highlighted on the exact quoted sentence](../assets/images/get-started/docs-citation-inspector-dark.webp#only-dark){ .lumen-shot }
<figcaption>The citation inspector highlights the verified occurrence on the original PDF page.</figcaption>
</figure>

To set up a multi-user document library with uploads, folder sync, OCR and per-collection access control, see [Enable documents in a signed-in project](../configuration/flowdash.md#enable-documents-in-a-signed-in-project), [Add PDFs to a project](../how-to/chat/add-pdfs.md) and [Check a citation](../how-to/chat/check-a-citation.md).

!!! flowdash "In FlowDash's docs"
    Document chat in signed-in projects builds on FlowDash's sign-in and private chat boundaries. See [Data Handling](https://panel-extensions.github.io/panel-flowdash/trust/data-handling/) and [Security Model](https://panel-extensions.github.io/panel-flowdash/trust/security-model/).
