"""
The queries Lumen runs for a FlowDash session, in FlowDash's audit log.

Each entry names the source and the tables a query reads, as sqlglot finds
them in the statement run, and FlowDash adds the person and the asset open
in the session. Neither the statement nor its rows are logged, so no value
the query filters on and no result reaches the log.
"""

from __future__ import annotations

import logging

from collections.abc import Callable, Iterable, Mapping
from contextvars import ContextVar
from typing import Any

import panel as pn

from panel_flowdash.audit import record_data_access

from .data import sql_tables

logger = logging.getLogger(__name__)

# The document of the session a worker thread queries for, which `in_session` sets.
_DOCUMENT: ContextVar[Any] = ContextVar("lumen_flowdash_audit_document", default=None)


def in_session(work: Callable[..., Any]) -> Callable[..., Any]:
    """
    ``work`` run in the current session as far as ``record_query`` is
    concerned, for a worker thread, where Panel has no current document.
    """
    doc = _DOCUMENT.get() or pn.state.curdoc
    if doc is None:
        return work

    def bound(*args, **kwargs):
        token = _DOCUMENT.set(doc)
        try:
            return work(*args, **kwargs)
        finally:
            _DOCUMENT.reset(token)

    return bound


def source_name(source: Any, context: Mapping[str, Any] | None = None) -> str:
    """
    The name the app gives ``source``: the ref it is bound to in
    ``context`` (or the current dashboard's), for a SQL node's result the
    ref of the source it derives from, or else the source's own name.
    """
    from .nodes import host_sources
    from .results import root_of

    try:
        root = root_of(source)
    except Exception:
        root = source
    try:
        for ref, bound in host_sources(context).items():
            if bound is root:
                return ref
    except Exception:
        pass
    return getattr(root, "name", None) or type(root).__name__


def record_query(
    source: Any,
    sql: str | None = None,
    *,
    tables: Iterable[str] | None = None,
    context: Mapping[str, Any] | None = None,
    **details: Any,
) -> dict | None:
    """
    Log that the current session read ``tables`` of ``source``, or the
    tables ``sql``, the statement run on it, reads by name. ``details``
    (e.g. ``node`` or ``tool``) go into the entry; pass names, never rows.
    Returns the entry, or None outside a FlowDash session. Logging never
    fails the query.
    """
    try:
        if tables is None:
            tables = sql_tables(sql, getattr(source, "dialect", None)) if sql else []
        table = ", ".join(dict.fromkeys(tables)) or None
        details = {key: value for key, value in details.items() if value is not None}
        return record_data_access(
            source_name(source, context), table, document=_DOCUMENT.get(), **details
        )
    except Exception:
        logger.exception("Could not log a query in the audit log")
        return None
