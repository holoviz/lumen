"""
FlowDash's helpers for showing untrusted text in Markdown panes, imported
on first use: importing lumen.ai must not import panel_flowdash.
"""
from __future__ import annotations

from typing import Any


def escape_markdown(text: Any) -> str:
    from panel_flowdash.ui.text import escape_markdown
    return escape_markdown(text)


def markdown_pane(object: Any = "", **params):
    from panel_flowdash.ui.text import markdown_pane
    return markdown_pane(object, **params)


def text_alert(text: Any, **params):
    from panel_flowdash.ui.text import text_alert
    return text_alert(text, **params)
