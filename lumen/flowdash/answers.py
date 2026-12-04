"""
What Lumen gives the answers of FlowDash's chats: headers in words for the
columns of an answer's table, from the catalog's column descriptions, and
the navigation the notices under an answer use to open a table in Data.

Lumen has no SQL editor of its own in FlowDash, so a card's SQL tab offers
Copy SQL only (``ExploreFeed.open_sql`` stays unset).
"""
from __future__ import annotations

import logging
import re
import typing as t

from collections.abc import Mapping

logger = logging.getLogger(__name__)

# A description reads as a column's label when it is a short phrase, e.g. "Capacity (kW)".
LABEL_WORDS = 6
LABEL_CHARS = 40

_SENTENCE_END = re.compile(r"(?<=[^\s.])\.(\s|$)")


def _label_from(entry: t.Any) -> str | None:
    """The label a catalog column entry gives: its ``label``, or its description when that is a short phrase."""
    if isinstance(entry, str):
        entry = {"description": entry}
    if not isinstance(entry, Mapping):
        return None
    if isinstance(label := entry.get("label"), str) and label.strip():
        return label.strip()
    description = entry.get("description")
    if not isinstance(description, str) or not (text := description.strip()):
        return None
    if _SENTENCE_END.search(text.rstrip(".")) or ";" in text:
        return None
    text = text.rstrip(".").strip()
    if len(text) > LABEL_CHARS or len(text.split()) > LABEL_WORDS:
        return None
    return text[:1].upper() + text[1:]


def _column_entries(source: t.Any) -> t.Iterator[tuple[str, t.Any]]:
    """Each described column of ``source`` with its catalog entry, set descriptions before the source's metadata."""
    for attr in ("descriptions", "metadata"):
        tables = getattr(source, attr, None) or {}
        if not isinstance(tables, Mapping):
            continue
        for table in tables.values():
            columns = table.get("columns") if isinstance(table, Mapping) else None
            if isinstance(columns, Mapping):
                yield from columns.items()


def column_labels(context: Mapping[str, t.Any] | None, identity: t.Any = None) -> dict[str, str]:
    """
    The labels of the columns of the sources the session whose editor
    context is ``context`` may access, by column name. A column described
    differently in two tables gets none, as its label would be a guess.
    """
    from .access import authorized_sources

    kwargs = {} if identity is None else {"identity": identity}
    found: dict[str, str | None] = {}
    for source in authorized_sources(context, **kwargs).values():
        for column, entry in _column_entries(source):
            if (label := _label_from(entry)) is not None:
                found[column] = label if found.get(column, label) == label else None
    return {column: label for column, label in found.items() if label is not None}


def column_label(context: Mapping[str, t.Any] | None, column: str) -> str | None:
    """The label of ``column`` from the catalog's descriptions, or None to keep panel-flowdash's."""
    try:
        return column_labels(context).get(str(column))
    except Exception as exc:
        logger.debug("Could not label the column %r: %s", column, exc)
        return None


def attach_answers(app: t.Any) -> None:
    """Give ``app``'s chats Lumen's column labels, and its notices a way to open a table in Data."""
    editor = getattr(app, "editor", None)
    context = getattr(editor, "context", None)
    feed = getattr(editor, "explore_feed", None) if isinstance(context, Mapping) else None
    if feed is None or not hasattr(feed.param, "column_labels"):
        return
    if feed.column_labels is None:
        feed.column_labels = lambda column: column_label(context, column)
    if callable(navigate := getattr(app, "navigate", None)):
        feed.page_actions.setdefault("navigate", navigate)
