"""Show a published page or an exact passage with an optional, versioned PDF."""

import panel as pn

# panel.ui has no component for observing a child viewer's load failure.
from panel.custom import Child, JSComponent

from ..documents.chunking import Section
from ..documents.extractors import ocr
from ..documents.models import Page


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


def pdf_components():
    """Register optional Bokeh model types before the session's initial document."""
    try:
        from panel_pdf import Highlight, PDFViewer
    except ImportError:
        return None  # cleanup: ignore[silent-except] Text is always available without panel-pdf.
    if {"highlights", "active_highlight", "page", "object"}.issubset(getattr(PDFViewer, "param", ())):
        return PDFViewer, Highlight
    return None


class PDFGuard(JSComponent):
    """panel-pdf clears failed loads locally but doesn't yet emit a failure event."""

    reader = Child(doc="""The viewer for this publication only.""")

    _esm = """
    export function render({model, el}) {
      const reader = model.get_child('reader')
      el.appendChild(reader)
      const root = reader.shadowRoot || reader
      const observer = new MutationObserver(check)
      function check() {
        if (root.querySelector('.pdf-reader nav output')?.textContent === 'Could not open PDF') {
          observer.disconnect()
          model.send_event('failed', new CustomEvent('failed'))
        }
      }
      observer.observe(root, {subtree: true, childList: true, characterData: true})
      model.on('remove', () => observer.disconnect())
      check()
    }
    """


class SourcePreview:
    """Keep the literal passage readable even without a range endpoint or viewer."""

    def __init__(self, failed):
        self._failed = failed
        self._reader = None
        self._key = None
        self.text = plain_text()
        self.layout = pn.ui.Column(
            self.text, sizing_mode="stretch_width", min_width=0, sx={"gap": 1},
        )

    def clear(self):
        self._key = None
        if self._reader is not None:
            self._reader.object = None
            self._reader = None
            self.layout[:] = [self.text]
        self.text.object = ""

    def show(self, text, pdf, page, citation=None, number=None):
        key = (pdf, page, number, text)
        if key == self._key:
            return
        self.clear()
        self._key = key
        self.text.object = text
        if not pdf:
            return
        url, PDFViewer, Highlight = pdf
        params = {}
        if citation:
            quads = [tuple(n for point in quad for n in point) for quad in dict.fromkeys(citation.quads)]
            try:
                region = Highlight(f"citation-{number}", page, quads=quads, label=f"Citation {number}")
            except ValueError:
                # Never substitute a text search for an unrepresentable glyph.
                return
            # Outlining every glyph separately obscures small type at fit width.
            params.update(highlights=[region], active_highlight=region.id,
                          stylesheets=[".pdf-highlight-layer g.active { stroke: none; }"])
        reader = self._reader = PDFViewer(object=url, page=page, height=480, **params)
        guard = PDFGuard(reader=reader, sizing_mode="stretch_width", height=480, margin=0)

        def failed(_):
            if self._reader is reader:
                self.clear()
                self._failed()

        guard.on_event("failed", failed)
        self.layout.append(guard)


class DocumentDetail(pn.viewable.Viewer):

    def __init__(self, back, turn, recognize, cancel, failed):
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
        self.preview = SourcePreview(failed)
        self.text = self.preview.text
        self.item = None
        self.language = ocr_language()
        self.run = pn.ui.Button(label="Run OCR", icon="document_scanner", size="small")
        self.cancel = pn.ui.Button(label="Cancel OCR", variant="outlined", size="small", visible=False)
        self.run.on_click(recognize)
        self.cancel.on_click(cancel)
        self.progress = pn.ui.Typography("", variant="body2", margin=0, align="center")
        self.ocr = pn.ui.FlexBox(self.language, self.run, self.cancel, self.progress, visible=False,
                                 sizing_mode="stretch_width", sx={"alignItems": "center", "gap": 1})
        self.pager = pn.ui.FlexBox(self.previous, self.next, margin=0, sizing_mode="stretch_width")
        self._layout = pn.ui.Column(
            close, self.title, self.version, self.note, self.ocr,
            pn.ui.Paper(self.preview.layout, variant="outlined", margin=0, sizing_mode="stretch_width", sx={"p": 2}),
            self.pager, margin=0, sizing_mode="stretch_width", min_width=0, sx={"gap": 2},
        )

    def update(self, item, page, pdf=None, target=None):
        if self.item and item and self.item.revision != item.revision:
            self.preview.clear()
        self.item = item
        self.ocr.visible = bool(item and item.ocr_pages)
        if self.ocr.visible and not self.cancel.visible:
            self.run.disabled = self.language.disabled = item.ocr_limited
            count = item.ocr_pages
            self.progress.object = f"{count} page{'s' if count != 1 else ''} · Local Tesseract"
            if item.ocr_limited:
                self.progress.object += f" · Split the PDF into files with at most {ocr.MAX_PAGES} scanned pages each."
        self.title.object = item.title if item else "Document unavailable"
        self.note.object = ""
        if item and item.status in ("Queued", "Indexing", "Failed"):
            self.note.object = item.status + (". Showing the last good version." if item.version else "")
        self.version.object = f"Version {item.version}" if item and item.version else ""
        self.pager.visible = isinstance(page, Page) and page.page_count > 1
        if isinstance(page, Page):
            self.version.object += f"\nPage {page.page} of {page.page_count} · Characters 0:{len(page.text)}"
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
            self.version.object += f"\nSection {page.locator} · Characters 0:{len(page.text)}"
            self.preview.show(page.text, None, None)
            return
        else:
            text = "No indexed text available."
        citation, number = target if target else (None, None)
        if citation:
            text = citation.quote
        location = citation.page if citation else page.page if page else 1
        self.preview.show(text, pdf, location, citation, number)

    def __panel__(self):
        return self._layout
