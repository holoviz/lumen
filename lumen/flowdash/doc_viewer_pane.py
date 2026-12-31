"""Show a published page or an exact passage with an optional, versioned PDF."""

import asyncio
import re

from bisect import bisect_right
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

_SECTION_KINDS = {
    'notes': 'Speaker notes',
    'table': 'Table candidate',
    'heading': 'Heading',
    'caption': 'Caption',
    'code': 'Code',
    'paragraph': 'Paragraph',
}

_OCR_MAX_WORDS = 4096
_OCR_MAX_CHARS = 65536
_OCR_MAX_WORD_CHARS = 256
_OCR_FORBIDDEN = re.compile(r'[\x00-\x1f\x7f\ud800-\udfff]')
_MAX_SELECTION_QUADS = 64


def _convex_quad(quad):
    """Validate four finite PDF-space corners in perimeter order around a convex quad."""
    if (not isinstance(quad, (list, tuple)) or len(quad) != 8 or
            not all(type(n) in (float, int) and abs(n) <= 1e7 and isfinite(n) for n in quad)):
        return None
    points = tuple(zip(quad[::2], quad[1::2], strict=True))
    turns = []
    for i, (x, y) in enumerate(points):
        x1, y1 = points[i - 1]
        x2, y2 = points[(i + 1) % 4]
        turns.append((x - x1) * (y2 - y1) - (y - y1) * (x2 - x1))
    if not all(map(isfinite, turns)) or not (min(turns) > 0 or max(turns) < 0):
        return None
    return points


def _point_in_quad(x, y, points):
    """Whether (x, y) lies inside or on the boundary of convex quad ``points``."""
    sign = 0
    for i in range(4):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % 4]
        cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
        if cross == 0:
            continue
        step = 1 if cross > 0 else -1
        if sign and step != sign:
            return False
        sign = step
    return True


def _clockwise_ocr_quad(quad):
    """Flatten a Lumen Quad for panel-pdf's clockwise top-left OCR contract."""
    if not quad or len(quad) != 4:
        return None
    flat = tuple(float(c) for point in quad for c in point)
    if _convex_quad(flat) is None:
        return None
    x, y, right, top, _, _, left, bottom = flat
    if (right - x) * (bottom - y) >= (top - y) * (left - x):
        return None
    return flat


def supports_ocr_layers(reader) -> bool:
    """Feature-detect panel-pdf's on-demand OCR text layer API."""
    return (
        callable(getattr(reader, 'on_event', None))
        and {'document_generation', 'ocr_text_layers'} <= set(getattr(reader, 'param', ()))
    )


def ocr_layer_words(page: Page) -> list[dict]:
    """Build bounded panel-pdf OCR word records for one authorized page."""
    if not isinstance(page, Page) or not page.ocr_words:
        return []
    words = []
    chars = 0
    for item in sorted(page.ocr_words, key=lambda word: word.start):
        if len(words) >= _OCR_MAX_WORDS:
            break
        if not (0 <= item.start < item.end <= len(page.text)):
            continue
        text = page.text[item.start:item.end]
        if (not 1 <= len(text) <= _OCR_MAX_WORD_CHARS or not text.strip() or
                _OCR_FORBIDDEN.search(text)):
            continue
        if chars + len(text) > _OCR_MAX_CHARS:
            break
        confidence = item.confidence
        if type(confidence) not in (int, float) or not isfinite(confidence) or not 0 <= confidence <= 100:
            continue
        quad = _clockwise_ocr_quad(page.quads[item.start])
        if quad is None:
            continue
        words.append(dict(text=text, quad=quad, confidence=confidence / 100.0))
        chars += len(text)
    return words


def _selection_candidates(page, text):
    if page.ocr_words and ' ' in text:
        pattern = re.compile(r'(?: |\r\n)'.join(map(re.escape, text.split(' '))))
        pos = 0
        while match := pattern.search(page.text, pos):
            yield match.start(), match.end()
            pos = match.start() + 1
        return
    start = page.text.find(text)
    while start >= 0:
        yield start, start + len(text)
        start = page.text.find(text, start + 1)


def selected_anchor(page, detail):
    """Match one short visible PDF line by text and PDF-space glyph positions."""
    if (not isinstance(detail, dict) or type(detail.get('page')) is not int or
            detail['page'] != page.page or not isinstance(detail.get('text'), str)):
        return None
    text = detail['text'].strip()
    quads = detail.get('quads')
    if not (1 <= len(text) <= 512 and text.isprintable() and isinstance(quads, list) and
            1 <= len(quads) <= _MAX_SELECTION_QUADS):
        return None
    regions = []
    for quad in quads:
        if not isinstance(quad, list) or (points := _convex_quad(quad)) is None:
            return None
        xs, ys = zip(*points, strict=True)
        regions.append((points, (sum(xs) / 4, sum(ys) / 4)))

    ocr_starts, ocr_ends = [], []
    for w in sorted(page.ocr_words, key=lambda word: (word.start, word.end)):
        if ocr_ends and w.start <= ocr_ends[-1]:
            ocr_ends[-1] = max(ocr_ends[-1], w.end)
        else:
            ocr_starts.append(w.start)
            ocr_ends.append(w.end)

    def matches(start, end):
        used = set()
        for i in range(start, end):
            if page.text[i].isspace():
                continue
            glyph = page.quads[i]
            if not glyph:
                return False
            xs, ys = zip(*glyph, strict=True)
            gx, gy = sum(xs) / 4, sum(ys) / 4
            pos = bisect_right(ocr_starts, i) - 1
            ocr_char = pos >= 0 and i < ocr_ends[pos]
            for idx, (points, (sx, sy)) in enumerate(regions):
                if _point_in_quad(gx, gy, points) or (ocr_char and _point_in_quad(sx, sy, glyph)):
                    used.add(idx)
                    break
            else:
                return False
        return len(used) == len(regions)

    match = None
    for start, end in _selection_candidates(page, text):
        if matches(start, end):
            if match is not None:
                return None
            match = start, end
    if match is None:
        return None
    offset, offset_end = match
    anchor = page.resolve(page.text[offset:offset_end], start=offset)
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


def _table_preview(section: Section) -> list:
    cards = []
    for table in section.tables:
        header_line = ' | '.join(h or '(blank)' for h in table.headers)
        lines = [header_line, '-' * min(max(len(header_line), 3), 80)]
        for row in table.data_rows[:25]:
            cells = []
            for cell in row:
                if cell.raw:
                    cells.append(cell.raw.replace('\n', ' '))
                elif 'uncached_formula' in cell.warnings:
                    cells.append('(uncached formula)')
                else:
                    cells.append('')
            lines.append(' | '.join(cells))
        if len(table.data_rows) > 25:
            lines.append(f'… ({len(table.data_rows) - 25} more rows)')
        summary = (
            f'Table candidate · {section.locator} · '
            f'{len(table.data_rows)} data row{"s" if len(table.data_rows) != 1 else ""} x '
            f'{len(table.headers)} column{"s" if len(table.headers) != 1 else ""}'
        )
        items = [plain_text(summary)]
        if table.warnings:
            items.append(pn.ui.Typography(
                escape_markdown('Review warnings: ' + ', '.join(table.warnings)),
                variant='body2', color='warning', margin=0,
            ))
        items.append(plain_text('\n'.join(lines)))
        cards.append(pn.ui.Paper(
            *items, variant='outlined', margin=0, sizing_mode='stretch_width', sx={'p': 1.5, 'gap': 1},
        ))
    return cards


class PDFGuard(JSComponent):
    """Fallback for viewers without a load-error callback (panel-extensions/panel-pdf#7)."""

    reader = Child(doc="""The viewer for this publication only.""")

    url = param.String(doc="""Same-origin URL of this viewer's range requests.""")

    _esm = """
    export function render({model, el}) {
      const controller = new AbortController()
      const reader = model.get_child('reader')
      el.style.cssText = 'display:flex;flex-direction:column;width:100%;height:100%;min-height:0'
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

    def __init__(self, failed, page_changed=None, text_selected=None, ocr_requested=None,
                 *, fill_height=False, hide_quote_with_pdf=False):
        self._text_selected = text_selected
        self._ocr_requested = ocr_requested
        self._failed = failed
        self._page_changed = page_changed
        self._fill_height = fill_height
        self._hide_quote_with_pdf = hide_quote_with_pdf
        self._reader = None
        self._key = None
        self._ocr_task = None
        self._ocr_token = 0
        self.text = plain_text()
        layout_kwargs = (
            dict(sizing_mode="stretch_width", min_width=0, min_height=0, margin=0, sx={"gap": 1})
            if fill_height
            else dict(sizing_mode="stretch_width", min_width=0, sx={"gap": 1})
        )
        self.layout = pn.ui.Column(self.text, **layout_kwargs)

    @property
    def showing_pdf(self) -> bool:
        return self._reader is not None

    def _cancel_ocr(self):
        self._ocr_token += 1
        task, self._ocr_task = self._ocr_task, None
        if task is not None and not task.done():
            task.cancel()

    @staticmethod
    def _clear_ocr(reader):
        if reader is not None and supports_ocr_layers(reader) and reader.ocr_text_layers:
            reader.ocr_text_layers = {}

    def _drop_reader(self):
        self._cancel_ocr()
        reader, self._reader = self._reader, None
        if reader is not None:
            self._clear_ocr(reader)
            reader.object = None

    def clear(self):
        self._key = None
        self._drop_reader()
        self.layout.sizing_mode = "stretch_width"
        self.layout[:] = [self.text]
        self.text.object = ""
        self.text.styles = {}

    def fallback(self):
        # Keep the key so a library refresh doesn't retry the same broken PDF.
        self._drop_reader()
        self.layout.sizing_mode = "stretch_width"
        self.text.styles = {}
        self.layout[:] = [self.text, plain_text("Couldn't display the PDF.")]

    def update_highlights(self, pdf, page, highlights, active_highlight):
        if self._reader is None or not pdf or not self._key or self._key[0] != pdf[0]:
            return
        built = _build_highlights(pdf[2], None, None, highlights, active_highlight)
        if built is not None:
            regions, active = built
            self._reader.param.update(page=page, highlights=regions, active_highlight=active)

    def show(self, text, pdf, page, citation=None, number=None, viewport=None,
             highlights=None, active_highlight=None, *, extraction_id=None):
        key = (pdf[0], number, extraction_id) if pdf else None
        if key == self._key:
            self.text.object = text
            if self._reader is not None:
                if not citation and pdf:
                    built = _build_highlights(pdf[2], None, None, highlights, active_highlight)
                    if built is not None:
                        regions, active = built
                        self._reader.param.update(page=page, highlights=regions, active_highlight=active)
                    else:
                        self._reader.page = page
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
            self.text.styles = {}
            return
        regions, active = built
        if regions:
            params.update(highlights=regions, active_highlight=active)
        if citation:
            # Outlining every glyph separately obscures small type at fit width.
            params["stylesheets"] = [".pdf-highlight-layer g.active { stroke: none; }"]
        viewer_size = (
            dict(sizing_mode="stretch_both", min_height=0, margin=0)
            if self._fill_height
            else dict(height=480)
        )
        reader = self._reader = PDFViewer(object=url, page=page, **viewer_size, **params)
        ocr_supported = bool(self._ocr_requested and supports_ocr_layers(reader))

        def failed(status):
            if self._reader is reader:
                self._failed(number, status in (401, 403, 404))

        def changed(event):
            if self._reader is not reader:
                return
            self._cancel_ocr()
            self._clear_ocr(reader)
            if self._page_changed:
                self._page_changed(event.new)

        def selected(event):
            if self._reader is reader:
                self._text_selected(number, reader, event.data.get('detail'))

        async def requested(event):
            if self._reader is not reader:
                return
            detail = event.data.get('detail') if isinstance(event.data, dict) else None
            if (not isinstance(detail, dict) or
                    type(detail.get('page')) is not int or
                    type(detail.get('generation')) is not int):
                return
            page_num = detail['page']
            generation = detail['generation']
            if (not 1 <= page_num <= 2**31 - 1 or
                    generation != reader.document_generation or
                    page_num != reader.page):
                return
            self._cancel_ocr()
            token = self._ocr_token
            task = asyncio.current_task()
            self._ocr_task = task
            try:
                words = await self._ocr_requested(number, reader, page_num, generation)
            except asyncio.CancelledError:
                return
            finally:
                if self._ocr_task is task:
                    self._ocr_task = None
            if words is None:
                return

            def deliver():
                if (self._ocr_token != token or
                        self._reader is not reader or
                        reader.document_generation != generation or
                        reader.page != page_num):
                    return
                # Deliver only the bounded current visible page.
                reader.ocr_text_layers = {page_num: dict(generation=generation, words=words)}

            # This coroutine runs without the document lock. A model change made here can
            # race a locked callback and never reach the browser, which requests each page's
            # words only once, so apply the words in a locked, scheduled update instead.
            pn.state.execute(deliver, schedule=True)

        if self._page_changed or ocr_supported:
            reader.param.watch(changed, "page")
        if (self._text_selected and callable(getattr(reader, 'on_event', None)) and
                {'document_generation', 'rotation', 'zoom'} <= set(reader.param)):
            reader.on_event('text_select', selected)
        if ocr_supported:
            reader.on_event('ocr_request', requested)
        if callable(on_error := getattr(reader, "on_load_error", None)):
            on_error(failed)
            viewer = reader
        else:
            guard_size = (
                dict(sizing_mode="stretch_both", min_height=0, margin=0)
                if self._fill_height
                else dict(sizing_mode="stretch_width", height=480, margin=0)
            )
            guard = PDFGuard(reader=reader, url=url, **guard_size)
            guard.on_event("failed", lambda event: failed(event.data.get("detail")))
            viewer = guard
        if self._fill_height:
            self.layout.sizing_mode = "stretch_both"
        if self._hide_quote_with_pdf and regions:
            self.layout[:] = [viewer]
        else:
            self.layout.append(viewer)


class DocumentDetail(pn.viewable.Viewer):

    def __init__(self, back, turn, recognize, cancel, failed, page_changed, ocr_requested=None, beside=None):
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
        self.preview = SourcePreview(failed, page_changed, ocr_requested=ocr_requested)
        self.text = self.preview.text
        self.item = None
        self._pdf = None
        self._extraction_id = None
        self.language = ocr_language()
        self.run = pn.ui.Button(label="Run OCR", icon="document_scanner", size="small")
        self.cancel = pn.ui.Button(label="Cancel OCR", variant="outlined", size="small", visible=False)
        self.run.on_click(recognize)
        self.cancel.on_click(cancel)
        self.progress = pn.ui.Typography("", variant="body2", margin=0, align="center")
        self.ocr = pn.ui.FlexBox(self.language, self.run, self.cancel, self.progress, visible=False,
                                 sizing_mode="stretch_width", sx={"alignItems": "center", "gap": 1})
        self.tables = pn.ui.Column(margin=0, sizing_mode="stretch_width", visible=False, sx={"gap": 1})
        self.pager = pn.ui.FlexBox(self.previous, self.next, margin=0, sizing_mode="stretch_width")
        source_paper = pn.ui.Paper(
            self.preview.layout, variant="outlined", margin=0, sizing_mode="stretch_width", sx={"p": 2},
        )
        if beside is None:
            body_items = [source_paper, self.tables, self.pager]
        else:
            source_col = pn.ui.Column(
                source_paper, self.tables, self.pager, margin=0, sizing_mode="stretch_width", min_width=0,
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
        self._extraction_id = page.extraction_id if isinstance(page, Page) else None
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
        self.tables.visible = False
        self.tables.objects = []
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
            else:
                self.version.object += f" · {_SECTION_KINDS.get(page.kind, page.kind)}"
            if target and target[0].cell:
                cell = target[0].cell
                self.version.object += f" · Row {cell.row + 1}, column {cell.column + 1}"
            if provenance and provenance.caption:
                self.version.object += f"\nSource table: {provenance.caption}"
            if page.headings:
                self.version.object += "\n" + " / ".join(page.headings)
            if page.tables:
                self.tables.objects = _table_preview(page)
                self.tables.visible = True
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
            extraction_id=self._extraction_id,
        )

    def __panel__(self):
        return self._layout
