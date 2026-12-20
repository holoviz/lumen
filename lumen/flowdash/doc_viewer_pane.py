"""Read a published page as literal text, without a browser URL for the file."""

import panel as pn

from ..documents.models import Page


def plain_text(text=""):
    return pn.ui.Str(
        text, margin=0, sizing_mode="stretch_width", min_width=0,
        stylesheets=["pre { white-space: pre-wrap; overflow-wrap: anywhere; font: inherit; margin: 0; }"],
    )


class DocumentDetail(pn.viewable.Viewer):

    def __init__(self, back, turn):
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
        self.pager = pn.ui.FlexBox(self.previous, self.next, margin=0, sizing_mode="stretch_width")
        self._layout = pn.ui.Column(
            close, self.title, self.version, self.note,
            pn.ui.Paper(self.text, variant="outlined", margin=0, sizing_mode="stretch_width", sx={"p": 2}),
            self.pager, margin=0, sizing_mode="stretch_width", min_width=0, sx={"gap": 2},
        )

    def update(self, item, page):
        self.title.object = item.title if item else "Document unavailable"
        self.note.object = ""
        if item and item.status in ("Indexing", "Failed"):
            self.note.object = item.status + (". Showing the last good version." if item.version else "")
        self.version.object = f"Version {item.version}" if item and item.version else ""
        self.pager.visible = isinstance(page, Page) and page.page_count > 1
        if isinstance(page, Page):
            self.version.object += f"\nPage {page.page} of {page.page_count} · Characters 0:{len(page.text)}"
            self.text.object = page.text or "No text on this page."
            self.previous.disabled = page.page == 1
            self.next.disabled = page.page == page.page_count
        else:
            self.text.object = "No indexed text available."

    def __panel__(self):
        return self._layout
