"""Live notebook views for verified passages. Never render document text as Markdown."""

from __future__ import annotations

import asyncio
import html

from functools import partial
from typing import TYPE_CHECKING

import panel as pn

from ..agent.documents import STALE
from ..documents import DocumentError
from .answer import _on_loop

if TYPE_CHECKING:
    from ..agent.citations import Citation
    from ..documents import DocumentLibrary
    from .answer import Answer


# panel-pdf's limit for in-memory documents. Never fall back to a public URL.
_MAX_BYTES = 8 * 1024**2


def _text(value: str):
    return pn.ui.HTML(
        html.escape(value), styles={"white-space": "pre-wrap", "overflow-wrap": "anywhere"}, sizing_mode="stretch_width",
    )


def _viewer_types():
    try:
        from panel_pdf import Highlight, PDFViewer
    except ImportError:
        return None  # cleanup: ignore[silent-except] The optional viewer has a text fallback.
    if not {"active_highlight", "highlights"}.issubset(getattr(PDFViewer, "param", ())):
        return None
    return PDFViewer, Highlight


async def _snapshot(library: DocumentLibrary, citation: Citation) -> bytes:
    current, data = await asyncio.to_thread(library._lookup, citation.document_id)
    if (current.version, current.extraction_id) != (citation.version, citation.extraction_id):
        raise PermissionError(STALE)
    if data is None:
        snapshot = await asyncio.to_thread(library._folder.snapshot, citation.document_id, assistant=True)
        if snapshot.version != current:
            raise PermissionError(STALE)
        data = snapshot.data
    return data


async def _evidence(answer: Answer, index: int, viewer_types):
    citation = answer.citations[index]
    access = answer._document_access
    if access is None or not access.permits(answer._llm):
        raise PermissionError(STALE)
    library = access.library
    data = None
    try:
        documents = await library.list()
        document = next((doc for doc in documents if doc.document_id == citation.document_id), None)
        if document is None or document.title != citation.title:
            raise PermissionError(STALE)
        if viewer_types and document.size <= _MAX_BYTES:
            data = await _snapshot(library, citation)
        if not await citation.verify(library) or not access.permits(answer._llm):
            raise PermissionError(STALE)
    except DocumentError:
        raise PermissionError(STALE) from None
    if data is None or len(data) > _MAX_BYTES:
        return None

    _, Highlight = viewer_types
    quads = [tuple(n for point in quad for n in point) for quad in citation.quads]
    try:
        highlight = Highlight(f"citation-{index + 1}", citation.page, quads=quads, label=f"Citation {index + 1}")
    except ValueError:
        # A zero-width glyph cannot form a convex highlight. Do not guess its location.
        return None  # cleanup: ignore[silent-except] Show the verified text instead.
    return dict(object=data, highlights=[highlight], active_highlight=highlight.id)


async def citation_view(answer: Answer, index: int):
    types = _viewer_types()
    params = await _evidence(answer, index, types)
    if params is None:
        return _text(answer.citations[index].quote)
    PDFViewer, _ = types
    return PDFViewer(**params, height=440)


def document_parts(answer: Answer) -> list:
    parts = [_text(answer.value)]
    if not answer.citations:
        return parts
    # Jupyter comm patches cannot introduce new Bokeh model types. Register
    # the viewer in the initial output, but send no PDF until the click.
    types = _viewer_types()
    viewer = types[0](visible=False, height=440) if types else None
    preview = _text("")
    preview.visible = False
    request = 0

    async def show(index, event):
        nonlocal request
        request += 1
        current = request
        with pn.io.hold():
            preview.param.update(visible=False, object="")
            if viewer is not None:
                viewer.param.update(visible=False, object=None)
        try:
            params = await _on_loop(_evidence(answer, index, types))
        except PermissionError:
            params, text = None, STALE
        else:
            text = html.escape(answer.citations[index].quote)
        if current != request:
            return
        if params is None:
            preview.param.update(object=text, visible=True)
        else:
            viewer.param.update(**params, visible=True)

    for index, citation in enumerate(answer.citations):
        label = f"[{index + 1}] {citation.title}, page {citation.page}"
        button = pn.ui.Button(label=label, variant="outlined", color="primary")
        button.on_click(partial(show, index))
        parts.append(button)
    parts.append(preview)
    if viewer is not None:
        parts.append(viewer)
    return parts
