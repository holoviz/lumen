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
import time
import typing as t

from collections.abc import Mapping

logger = logging.getLogger(__name__)

# A description reads as a column's label when it is a short phrase, e.g. "Capacity (kW)".
LABEL_WORDS = 6
LABEL_CHARS = 40
# Seconds a card keeps the labels it read, long enough to render one table.
LABELS_TTL = 1.0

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


def _column_entries(source: t.Any, skip: t.Collection[str] = ()) -> t.Iterator[tuple[str, t.Any]]:
    """
    Each described column of ``source`` with its catalog entry, set
    descriptions before the source's metadata, leaving out the tables in
    ``skip``.
    """
    skipped = {str(table).lower() for table in skip}
    for attr in ("descriptions", "metadata"):
        tables = getattr(source, attr, None) or {}
        if not isinstance(tables, Mapping):
            continue
        for name, table in tables.items():
            if str(name).lower() in skipped:
                continue
            columns = table.get("columns") if isinstance(table, Mapping) else None
            if isinstance(columns, Mapping):
                yield from columns.items()


def column_labels(context: Mapping[str, t.Any] | None, identity: t.Any = None) -> dict[str, str]:
    """
    The labels of the columns of the tables the session whose editor
    context is ``context`` may access and the catalog leaves on, by column
    name. A column described differently in two tables gets none, as its
    label would be a guess.
    """
    from .access import authorized_sources, restricted_tables
    from .catalog import hidden_tables

    kwargs = {} if identity is None else {"identity": identity}
    found: dict[str, str | None] = {}
    for source in authorized_sources(context, **kwargs).values():
        skip = restricted_tables(source, context, **kwargs) | hidden_tables(source, context)
        for column, entry in _column_entries(source, skip):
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


class _Labeller:
    """
    Labels the columns of the answers in ``context``'s chats from the labels
    read once per ``LABELS_TTL`` seconds, so a card's table reads the catalog
    once rather than once per column.
    """

    def __init__(self, context: Mapping[str, t.Any]):
        self.context = context
        self._labels: dict[str, str] = {}
        self._read = -LABELS_TTL

    def __call__(self, column: str) -> str | None:
        if (now := time.monotonic()) - self._read >= LABELS_TTL:
            try:
                self._labels = column_labels(self.context)
            except Exception as exc:
                logger.debug("Could not label the columns: %s", exc)
                self._labels = {}
            self._read = now
        return self._labels.get(str(column))


def attach_answers(app: t.Any) -> None:
    """Give ``app``'s views and chats Lumen's column labels, and its notices a way to open a table in Data."""
    editor = getattr(app, "editor", None)
    context = getattr(editor, "context", None)
    if not isinstance(context, Mapping):
        return
    if "column_labels" in editor.param and editor.column_labels is None:
        editor.column_labels = _Labeller(context)
    feed = getattr(editor, "explore_feed", None)
    if feed is not None and callable(navigate := getattr(app, "navigate", None)):
        feed.page_actions.setdefault("navigate", navigate)
