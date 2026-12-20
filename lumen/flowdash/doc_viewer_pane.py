"""Read a published page as literal text, without a browser URL for the file."""

import panel as pn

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


class DocumentDetail(pn.viewable.Viewer):

    def __init__(self, back, turn, recognize, cancel):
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
        self.text = plain_text()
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
            pn.ui.Paper(self.text, variant="outlined", margin=0, sizing_mode="stretch_width", sx={"p": 2}),
            self.pager, margin=0, sizing_mode="stretch_width", min_width=0, sx={"gap": 2},
        )

    def update(self, item, page):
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
            self.text.object = page.text or "No text on this page."
            self.previous.disabled = page.page == 1
            self.next.disabled = page.page == page.page_count
        else:
            self.text.object = "No indexed text available."

    def __panel__(self):
        return self._layout
