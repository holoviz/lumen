# Check a citation

<div class="lumen-meta" markdown>
<span class="lumen-chip">:material-account-outline: Analyst</span>
<span class="lumen-chip">:material-format-quote-close: Chats · Explore · panel-pdf</span>
</div>

<p class="lead">Verify every document answer against its original page or section using inline source numbers, the citation popover, the split PDF inspector and side-by-side report comparisons.</p>

!!! note "Before you start"
    You have documents indexed in a signed-in Lumen project with an approved model listed under `documents.assistant_models` (see [Add PDFs to a project](add-pdfs.md)), or a local PDF folder served with `lumen serve --documents` (see [Chat with a folder of PDFs](../../get-started/documents.md)).

## Select documents and approve a question

To enable private document chat in a signed-in project, list each approved model under `documents.assistant_models` in `flowdash.yaml`, pass its ID to `--agent-model` at startup and turn on **Allow assistant access** on the collection. For example, set `assistant_models: ["ollama:gemma3"]` and run `lumen serve flowdash.yaml --agent-model ollama:gemma3` with your sign-in options. If a model can't load, check its ID and provider credentials. Without compatible FlowDash private chat hooks, the library remains available but chat stays off.

In Ask, only documents that both you and the assistant may read appear in the scope chips. Pick a collection or individual files before asking (match each file to its collection by the first eight characters of the collection ID; admins who manage a connected folder also see its root alias). Inside a dashboard drawer, use **Documents for this chat** to change the selection.

Before sending your question, check the model name and index coverage, then choose **Allow this question** to send the question, filenames and excerpts to that model. The consent prompt tells you when it will also resend your previous question and verified passages. Document questions cannot run SQL or edit a dashboard, and schema-only sharing (`LUMEN_AI_SHARE=schema`) or PII masking (`LUMEN_AI_MASK_PII=1`) disables document chat.

Small unindexed selections use direct page reads; indexed selections search the published index and flag partial coverage if any files or pages are missing. As indexing completes, coverage updates without rerunning your question. If any selected file changes or loses access, Lumen clears the answer and selection while leaving chats on other collections open.

## Preview a source number

Every verified claim ends with a numbered source badge (`1`, `2`, and so on). Hover over a badge with the mouse or focus it with <kbd>Tab</kbd> to open the citation popover. The popover displays the document title, collection ID, page number or structural locator, extraction method (`PDF text`, OCR method and minimum word confidence, or text section) and exact verified quote. Press <kbd>Esc</kbd> to dismiss it.

<figure class="lumen-figure" markdown>
![Citation popover over source badge 1 showing usgs-mcs2025-rare-earths.pdf, collection ID, Page 1, PDF text and the exact verified quote](../../assets/images/chat/citation-popover-light.webp#only-light){ .lumen-shot }
![Citation popover over source badge 1 showing usgs-mcs2025-rare-earths.pdf, collection ID, Page 1, PDF text and the exact verified quote](../../assets/images/chat/citation-popover-dark.webp#only-dark){ .lumen-shot }
<figcaption>Hover or focus a source badge to preview the document, location, extraction method and exact verified quote.</figcaption>
</figure>

## Open the citation inspector

Click a source badge, press <kbd>Enter</kbd> while it is focused, or expand **Sources** under the answer and pick a source to open the split inspector beside the chat (or a dialog inside the dashboard drawer):

- Use **Previous source** and **Next source** to step across cited passages from different pages or files.
- Select **Open in Data** to open that exact document version in **Data > Documents**.
- Close the inspector to return to the chat. If the file changes or you lose access, ask again rather than following an old citation to a newer version.

<figure class="lumen-figure" markdown>
![Split citation inspector showing Source 1 of 1 with Open in Data, verified quote and the rendered PDF page highlighting Citation 1](../../assets/images/chat/citation-inspector-light.webp#only-light){ .lumen-shot }
![Split citation inspector showing Source 1 of 1 with Open in Data, verified quote and the rendered PDF page highlighting Citation 1](../../assets/images/chat/citation-inspector-dark.webp#only-dark){ .lumen-shot }
<figcaption>The citation inspector highlights the exact cited text on the original PDF page beside the answer.</figcaption>
</figure>

### Highlight PDF pages with `panel-pdf`

To render the original PDF and highlight the exact occurrence, install `panel-pdf` alongside Lumen (`pip install 'lumen[docs]'` or a wheel from [panel-pdf](https://github.com/panel-extensions/panel-pdf)) and enable the [PDF range endpoint](../../configuration/flowdash.md#serve-pdf-ranges-to-a-viewer). When `panel-pdf` is missing or the PDF fails to load, the inspector falls back to the verified plain-text passage while you still have access.

For scanned PDFs, when `panel-pdf` supports on-demand OCR layers (`ocr_text_layers`), the inspector loads only the visible page's OCR words after rechecking live permissions, version and extraction. Switching pages clears previous layers and cancels in-flight requests; losing access clears the viewer immediately.

### Inspect Markdown, HTML, text and Office citations

For Markdown, HTML, plain text and Office documents (`.docx`, `.pptx`, `.xlsx`), there are no PDF page numbers. Instead, the inspector shows the heading, slide or sheet path and a unique structural locator (`html:4`, `docx:s1/p1`, `pptx:slide-2/shape-1`, `pptx:slide-2/notes`, `xlsx:Summary!A1:D5`) even when headings or slide titles repeat, while keeping links and markup inactive. Select **Open in Data** to inspect the passage with **Next section** and **Previous section** and its character offsets.

<figure class="lumen-figure" markdown>
![Chat citation showing section html:4 under Annual results](../../assets/configuration/document-section.png){ .lumen-shot }
<figcaption>HTML, Markdown and plain-text citations show their section locator and heading path.</figcaption>
</figure>

<figure class="lumen-figure" markdown>
![The same passage in Data with its section ID and character range](../../assets/configuration/document-section-data.png){ .lumen-shot }
<figcaption>Open in Data jumps to the exact section ID and zero-based character range.</figcaption>
</figure>

<figure class="lumen-figure" markdown>
![Chat citation showing a PowerPoint slide passage with its slide and shape locator](../../assets/configuration/office-slide-citation.png){ .lumen-shot }
<figcaption>PowerPoint citations carry native slide, shape and speaker-note locators.</figcaption>
</figure>

<figure class="lumen-figure" markdown>
![Data inspector showing an Excel sheet-range table candidate with its locator and review warnings](../../assets/configuration/office-sheet-range.png){ .lumen-shot }
<figcaption>Excel workbooks preserve sheet-range locators and surface table candidates for review.</figcaption>
</figure>

## Ask about a selected passage

In **Explore**, highlight a short line in the PDF inspector (native text or an on-demand OCR layer), check the previewed quote (and OCR confidence on scanned pages), and choose **Ask about selection**.

Lumen resolves up to 512 characters on the server against the indexed page and position. If it cannot identify a single occurrence, select a more distinctive phrase. The selection appears as a removable chip above the composer without pasting text into your draft or submitting immediately, so you can attach another PDF before asking. After the cited answer arrives, select **Return to selected passage** to reopen the highlight at the same zoom and rotation.

## Compare reports side by side

Select up to eight reports and ask a comparison question, for example: `Compare guidance and capex in Q1, Q2 and Q3.` Lumen searches each report separately across up to eight short topics within a shared context budget and 30-second search deadline (at most four concurrent reads).

<figure class="lumen-figure" markdown>
![Comparison table showing quarterly reports with guidance in all three rows and no capex match for Q3](../../assets/flowdash/comparison.png){ .lumen-shot }
<figcaption>Each populated cell holds an exact extracted value with its own numbered source badge.</figcaption>
</figure>

Focus any cell's numbered button to preview the passage and press <kbd>Enter</kbd> to open it in the inspector.

<figure class="lumen-figure" markdown>
![Citation inspector showing Source 4 for Q2 capex on page 2](../../assets/flowdash/inspector.png){ .lumen-shot }
<figcaption>Source 4 opens Q2 capex directly on page 2 in the split inspector.</figcaption>
</figure>

Empty cells distinguish why no value was shown; none of these statuses means zero:

| Status | Meaning |
| --- | --- |
| **Not found** | Search completed and found no match for the topic. |
| **Not indexed yet** | The document has not finished indexing. |
| **Read failed** | Reading the document raised an error. |
| **Incomplete search** | Search hit a timeout or partial-coverage boundary before finishing. |
| **Context limit** | The turn's context budget was reached before checking this cell. |
| **No verified value** | A passage matched, but the answer provided no verifiable value. |

Ask a follow-up such as `Compare only their guidance` to narrow the previous comparison without changing your selected files. Put case-sensitive identifiers such as `"ITS-09/b"` in quotes to preserve case even across follow-ups. Lumen rechecks access and searches again rather than sending the prior table back to the model. Check passages for differences in units or reporting periods; comparisons do not calculate totals.

## Reopen a private answer

Open any saved document conversation under **Chats** and select a citation number to inspect its passage again. Choose **Follow up** to reselect the same documents, type your next question, review the model and approve the request. The model receives only the earlier question and reverified passages with fresh markers, never the prior answer text or tool history.

FlowDash stores only a reference in the chat record; Lumen keeps the question, verified answer and source locations in private project storage. Only the original reader can reopen them with the same model and access to the entire selection. Switching to different documents hides earlier answers until you return to the original selection.

If any selected file changes or loses assistant access, even an uncited file, the saved answer and its follow-ups become unavailable. Deleting the chat removes its private records (revocation cannot recall copies already sent to a model, browser or download).

Look for **Private · Not saved** on session-only answers that you can still inspect while the tab stays open. This applies to dashboard-drawer answers, answers without citations, chats on older FlowDash hosts without protected history, and turns where Lumen detects a URL or credentials in the question or answer.

## See also

- [Add PDFs to a project](add-pdfs.md) for uploading files, folder sync and OCR.
- [Ask and check an answer](check-an-answer.md) for checking SQL answers, steps and traces.
- [Read tables from PDFs](read-pdf-tables.md) for extracting and publishing tabular data from PDFs.
- [Serve PDF ranges to a viewer](../../configuration/flowdash.md#serve-pdf-ranges-to-a-viewer) for configuring the same-origin PDF range endpoint.

!!! flowdash "In FlowDash's docs"
    Signed-in chats, private history boundaries and data-handling guarantees come from FlowDash. See [Data Handling](https://panel-extensions.github.io/panel-flowdash/trust/data-handling/) and [Security Model](https://panel-extensions.github.io/panel-flowdash/trust/security-model/).
