"""Show a published page or an exact passage with an optional, versioned PDF."""

from math import isfinite

import panel as pn
import param

# panel.ui has no component for observing a child viewer's load failure.
from panel.custom import Child, JSComponent
from panel_flowdash.ui.text import escape_markdown

from ..documents._pdf_viewer import citation_highlight
from ..documents.chunking import Section
from ..documents.extractors import ocr
from ..documents.models import Page
from ..documents.retrieval import cuts_number


def selected_anchor(page, detail):
    """Match one short visible PDF line by text and PDF-space glyph positions."""
    if (not isinstance(detail, dict) or type(detail.get('page')) is not int or
            detail['page'] != page.page or not isinstance(detail.get('text'), str)):
        return None
    text = detail['text'].strip()
    quads = detail.get('quads')
    if not (1 <= len(text) <= 512 and text.isprintable() and isinstance(quads, list) and 1 <= len(quads) <= 16):
        return None
    boxes = []
    for quad in quads:
        if (not isinstance(quad, list) or len(quad) != 8 or
                not all(type(n) in (float, int) and abs(n) <= 1e7 and isfinite(n) for n in quad)):
            return None
        xs, ys = quad[::2], quad[1::2]
        if len(set(xs)) != 2 or len(set(ys)) != 2 or len(set(zip(xs, ys, strict=True))) != 4:
            return None
        boxes.append((min(xs), min(ys), max(xs), max(ys)))

    def matches(start):
        used = set()
        for i, char in enumerate(text, start):
            if char.isspace():
                continue
            glyph = page.quads[i]
            if not glyph:
                return False
            xs, ys = zip(*glyph, strict=True)
            x, y = sum(xs) / 4, sum(ys) / 4
            for box in boxes:
                left, bottom, right, top = box
                if left <= x <= right and bottom <= y <= top:
                    used.add(box)
                    break
            else:
                return False
        return len(used) == len(boxes)

    offset = None
    start = page.text.find(text)
    while start >= 0:
        if matches(start):
            if offset is not None:
                return None
            offset = start
        start = page.text.find(text, start + 1)
    if offset is None:
        return None
    anchor = page.resolve(page.text[offset:offset + len(text)], start=offset)
    return None if cuts_number(page, anchor) else anchor


def _chip_text(text, limit):
    # Chip interprets colon-delimited icon names, including in file titles.
    short = text if len(text) <= limit else text[:limit - 1] + '…'
    return short.replace(':', '\uff1a')


def plain_text(text=""):
    return pn.ui.Str(
        text, margin=0, sizing_mode="stretch_width", min_width=0,
        stylesheets=["pre { white-space: pre-wrap; overflow-wrap: anywhere; font: inherit; margin: 0; }"],
    )


def ocr_language():
    return pn.ui.Select(label="OCR language", size="small", width=180, options={
        "English": "eng", "French": "fra", "German": "deu", "Italian": "ita", "Portuguese": "por",
        "Spanish": "spa", "Chinese (simplified)": "chi_sim", "Japanese": "jpn",
    })


def _build_highlights(Highlight, citation, number, highlights, active_highlight):
    if citation:
        region = citation_highlight(Highlight, citation, number)
        if region is None:
            return None
        return [region], region.id
    if not highlights:
        return [], None
    built = []
    for spec in highlights:
        if not spec.quads:
            continue
        try:
            built.append(Highlight(
                spec.id, spec.page, quads=list(spec.quads),
                color=spec.color, opacity=spec.opacity, label=spec.label,
            ))
        except ValueError:  # cleanup: ignore[silent-except] Skip degenerate quads rather than dropping the viewer.
            continue
    active = active_highlight if any(h.id == active_highlight for h in built) else (built[0].id if built else None)
    return built, active


class PDFGuard(JSComponent):
    """Fallback for viewers without a load-error callback (panel-extensions/panel-pdf#7)."""

    reader = Child(doc="""The viewer for this publication only.""")

    url = param.String(doc="""Same-origin URL of this viewer's range requests.""")

    _esm = """
    export function render({model, el}) {
      const controller = new AbortController()
      const reader = model.get_child('reader')
      el.appendChild(reader)
      const root = reader.shadowRoot || reader
      const observer = new MutationObserver(check)
      async function check() {
        if (root.querySelector('.pdf-reader nav output')?.textContent === 'Could not open PDF') {
          observer.disconnect()
          // The browser login can expire independently of the Bokeh session.
          const response = await fetch(model.url, {
            method: 'HEAD', mode: 'same-origin', redirect: 'error', cache: 'no-store',
            signal: AbortSignal.any([controller.signal, AbortSignal.timeout(5000)]),
          }).catch(() => null)
          if (!controller.signal.aborted) {
            model.send_event('failed', new CustomEvent('failed', {detail: response?.status ?? null}))
          }
        }
      }
      observer.observe(root, {subtree: true, childList: true, characterData: true})
      model.on('remove', () => { observer.disconnect(); controller.abort() })
      check()
    }
    """


class SourcePreview:
    """Keep the literal passage readable even without a range endpoint or viewer."""

    def __init__(self, failed, page_changed=None, text_selected=None):
        self._text_selected = text_selected
        self._failed = failed
        self._page_changed = page_changed
        self._reader = None
        self._key = None
        self.text = plain_text()
        self.layout = pn.ui.Column(
            self.text, sizing_mode="stretch_width", min_width=0, sx={"gap": 1},
        )

    def _drop_reader(self):
        reader, self._reader = self._reader, None
        if reader is not None:
            reader.object = None

    def clear(self):
        self._key = None
        self._drop_reader()
        self.layout[:] = [self.text]
        self.text.object = ""

    def fallback(self):
        # Keep the key so a library refresh doesn't retry the same broken PDF.
        self._drop_reader()
        self.layout[:] = [self.text, plain_text("Couldn't display the PDF.")]

    def update_highlights(self, pdf, page, highlights, active_highlight):
        if self._reader is None or not pdf or not self._key or self._key[0] != pdf[0]:
            return
        built = _build_highlights(pdf[2], None, None, highlights, active_highlight)
        if built is not None:
            regions, active = built
            self._reader.param.update(page=page, highlights=regions, active_highlight=active)

    def show(self, text, pdf, page, citation=None, number=None, viewport=None,
             highlights=None, active_highlight=None):
        key = (pdf[0], number) if pdf else None
        if key == self._key:
            self.text.object = text
            if self._reader is not None and pdf:
                built = _build_highlights(pdf[2], citation, number, highlights, active_highlight)
                if built is not None:
                    regions, active = built
                    self._reader.param.update(page=page, highlights=regions, active_highlight=active)
                else:
                    self._reader.page = page
            return
        self.clear()
        self._key = key
        self.text.object = text
        if not pdf:
            self.text.styles = {}
            return
        self.text.styles = {"max-height": "96px", "overflow-y": "auto"}
        url, PDFViewer, Highlight = pdf
        params = dict(viewport or {})
        built = _build_highlights(Highlight, citation, number, highlights, active_highlight)
        if built is None:
            return
        regions, active = built
        if regions:
            params.update(highlights=regions, active_highlight=active)
        if citation:
            # Outlining every glyph separately obscures small type at fit width.
            params["stylesheets"] = [".pdf-highlight-layer g.active { stroke: none; }"]
        reader = self._reader = PDFViewer(object=url, page=page, height=480, **params)

        def failed(status):
            if self._reader is reader:
                self._failed(number, status in (401, 403, 404))

        def changed(event):
            if self._reader is reader:
                self._page_changed(event.new)

        def selected(event):
            if self._reader is reader:
                self._text_selected(number, reader, event.data.get('detail'))

        if self._page_changed:
            reader.param.watch(changed, "page")
        if (self._text_selected and callable(getattr(reader, 'on_event', None)) and
                {'document_generation', 'rotation', 'zoom'} <= set(reader.param)):
            reader.on_event('text_select', selected)
        if callable(on_error := getattr(reader, "on_load_error", None)):
            on_error(failed)
            self.layout.append(reader)
        else:
            guard = PDFGuard(reader=reader, url=url, sizing_mode="stretch_width", height=480, margin=0)
            guard.on_event("failed", lambda event: failed(event.data.get("detail")))
            self.layout.append(guard)


class DocumentDetail(pn.viewable.Viewer):

    def __init__(self, back, turn, recognize, cancel, failed, page_changed, beside=None):
        super().__init__()
        close = pn.ui.Button(label="Back to documents", icon="arrow_back", variant="text", margin=0)
        close.on_click(lambda _: back())
        self.previous = pn.ui.Button(label="Previous page", size="small", variant="outlined")
        self.next = pn.ui.Button(label="Next page", size="small", variant="outlined")
        self.previous.on_click(lambda _: turn(-1))
        self.next.on_click(lambda _: turn(1))
        self.title = plain_text()
        self.version = plain_text()
        self.note = pn.ui.Typography("", variant="body2", color="warning", margin=0)
        self.preview = SourcePreview(failed, page_changed)
        self.text = self.preview.text
        self.item = None
        self._pdf = None
        self.language = ocr_language()
        self.run = pn.ui.Button(label="Run OCR", icon="document_scanner", size="small")
        self.cancel = pn.ui.Button(label="Cancel OCR", variant="outlined", size="small", visible=False)
        self.run.on_click(recognize)
        self.cancel.on_click(cancel)
        self.progress = pn.ui.Typography("", variant="body2", margin=0, align="center")
        self.ocr = pn.ui.FlexBox(self.language, self.run, self.cancel, self.progress, visible=False,
                                 sizing_mode="stretch_width", sx={"alignItems": "center", "gap": 1})
        self.pager = pn.ui.FlexBox(self.previous, self.next, margin=0, sizing_mode="stretch_width")
        source_paper = pn.ui.Paper(
            self.preview.layout, variant="outlined", margin=0, sizing_mode="stretch_width", sx={"p": 2},
        )
        if beside is None:
            body_items = [source_paper, self.pager]
        else:
            source_col = pn.ui.Column(
                source_paper, self.pager, margin=0, sizing_mode="stretch_width", min_width=0,
                styles={"flex": "1 1 460px", "min-width": "0"}, sx={"gap": 2},
            )
            body_items = [pn.ui.FlexBox(
                source_col, beside, margin=0, sizing_mode="stretch_width", min_width=0,
                sx={"gap": 2, "alignItems": "flex-start"},
            )]
        self._layout = pn.ui.Column(
            close, self.title, self.version, self.note, self.ocr, *body_items,
            margin=0, sizing_mode="stretch_width", min_width=0, sx={"gap": 2},
        )

    def set_highlights(self, page, highlights, active_highlight):
        self.preview.update_highlights(self._pdf, page, highlights, active_highlight)

    def update(self, item, page, pdf=None, target=None, highlights=None, active_highlight=None, provenance=None):
        if self.item and item and self.item.revision != item.revision:
            self.preview.clear()
        self.item = item
        self._pdf = pdf
        self.ocr.visible = bool(item and item.ocr_pages)
        if self.ocr.visible and not self.cancel.visible:
            self.run.disabled = self.language.disabled = item.ocr_limited
            count = item.ocr_pages
            self.progress.object = f"{count:,d} page{'s' if count != 1 else ''} · Local Tesseract"
            if item.ocr_limited:
                self.progress.object += f" · Split the PDF into files with at most {ocr.MAX_PAGES} scanned pages each."
        self.title.object = item.title if item else "Document unavailable"
        self.note.object = ""
        if item and item.status in ("Queued", "Indexing", "Failed"):
            self.note.object = escape_markdown(item.status) + (". Showing the last good version." if item.version else "")
        self.version.object = f"Version {item.version}" if item and item.version else ""
        unit = 'section' if isinstance(page, Section) else 'page'
        self.previous.label = f'Previous {unit}'
        self.next.label = f'Next {unit}'
        self.pager.visible = isinstance(page, Page) and page.page_count > 1
        if isinstance(page, Page):
            self.version.object += f"\nPage {page.page} of {page.page_count} · Characters 0:{len(page.text)}"
            if provenance and provenance.caption:
                self.version.object += f"\nSource table: {provenance.caption}"
            if page.status == "needs_ocr":
                why = "Unreadable text encoding" if page.ocr_reason == "encoding" else "Scanned image"
                self.note.object += f" {why} · Needs OCR"
            elif page.ocr_words:
                lowest = min(w.confidence for w in page.ocr_words)
                self.note.object += f" OCR · Lowest word confidence {lowest:.0f}/100. Check against the original PDF."
            text = page.text or "No text on this page."
            self.previous.disabled = page.page == 1
            self.next.disabled = page.page == page.page_count
        elif isinstance(page, Section):
            self.pager.visible = page.count > 1
            self.previous.disabled = page.position == 1
            self.next.disabled = page.position == page.count
            start, end = (target[0].start, target[0].end) if target else (0, len(page.text))
            self.version.object += f"\nSection {page.locator} · Characters {start}:{end}"
            if page.lines:
                self.version.object += f" · Lines {page.lines[0]}:{page.lines[1]} · {page.kind}"
            if target and target[0].cell:
                cell = target[0].cell
                self.version.object += f" · Row {cell.row + 1}, column {cell.column + 1}"
            if provenance and provenance.caption:
                self.version.object += f"\nSource table: {provenance.caption}"
            if page.headings:
                self.version.object += "\n" + " / ".join(page.headings)
            self.preview.show(page.text[start:end], None, None)
            return
        else:
            text = "No indexed text available."
        citation, number = target if target else (None, None)
        location = page.page if page else 1
        if citation and citation.page == location:
            text = citation.quote
        self.preview.show(
            text, pdf, location, citation, number,
            highlights=highlights if not citation else None,
            active_highlight=active_highlight if not citation else None,
        )

    def __panel__(self):
        return self._layout
