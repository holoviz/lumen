"""Optional panel-pdf support for notebook and FlowDash citations."""


def pdf_components():
    """Register optional Bokeh models before the initial document is sent."""
    try:
        from panel_pdf import Highlight, PDFViewer
    except ImportError:  # cleanup: ignore[silent-except] The optional viewer has a text fallback.
        return None
    if {"highlights", "active_highlight", "page", "object"}.issubset(getattr(PDFViewer, "param", ())):
        return PDFViewer, Highlight
    return None


def citation_highlight(Highlight, citation, number):
    quads = [tuple(n for point in quad for n in point) for quad in dict.fromkeys(citation.quads)]
    try:
        return Highlight(f"citation-{number}", citation.page, quads=quads, label=f"Citation {number}")
    except ValueError:  # cleanup: ignore[silent-except] Show text rather than guessing a degenerate glyph location.
        return None
