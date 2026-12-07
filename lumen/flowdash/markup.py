"""Escaping for the HTML Lumen's admin sections build with panel-flowdash's admin kit."""
from __future__ import annotations

import html
import typing as t


def esc(value: t.Any) -> str:
    """``value`` as text escaped for HTML, quotes included."""
    return html.escape(str(value), quote=True)


__all__ = ["esc"]
