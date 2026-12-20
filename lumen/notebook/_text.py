"""
FlowDash's helpers for showing untrusted text in Markdown panes, imported
on first use: importing lumen.notebook must not import panel_flowdash.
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


def code_block(text: Any, language: str = "") -> str:
    """``text`` as a fenced code block in ``language`` that no backtick run in it can close."""
    from panel_flowdash.ui.text import code_block
    fence, rest = code_block(text).split("\n", 1)
    return f"{fence}{language}\n{rest}"
