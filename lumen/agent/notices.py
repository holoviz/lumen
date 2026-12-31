"""
Notices under a chat's answer for what the assistant was refused: a table
outside the chat's data, one an admin turned off for the assistant, or one
the person may not access.

The tools refuse with a message to the model. Each refusal is recorded with
what it refused (``refused``) as it is made, under the ids of the run and
tool call making it, and a notice is looked up by those ids, so neither
another session's refusal with the same text or a provider's reused call id
nor data that quotes a refusal raises one.
"""
from __future__ import annotations

import re
import sqlite3
import threading

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from panel_agents import current_run_id, current_tool_call_id
from panel_flowdash.agent import (
    ChatNotice, NoticeAction, register_chat_notice, register_notice_action,
)

from ..flowdash.home import chip_id

Kind = Literal["scope", "turned_off", "access"]
_PATH_SEGMENT = re.compile(r"^[A-Za-z0-9._-]+$")

# Joins a source and its table, as in "windfarm > manufacturers" with a single right-pointing angle quote.
IN = "\u203a"

# Refusals kept for their notices, by run and tool call, the latest last; a chat shows the notices of its latest runs.
MAX_REFUSALS = 512


@dataclass(frozen=True)
class Refusal:
    """What a tool refused: ``kind``, of the source ``ref``, and the ``tables`` refused, none for all of it."""

    kind: Kind
    ref: str | None
    tables: tuple[str, ...] = ()


_REFUSALS: OrderedDict[tuple[str | None, str], tuple[str, Refusal]] = OrderedDict()
_LOCK = threading.Lock()


def source_ref(source: Any, context: Mapping[str, Any] | None) -> str | None:
    """The ref the app knows ``source``, or the source a SQL node's result derives from, by; None if none."""
    from ..flowdash.access import authorized_sources
    from ..flowdash.results import root_of

    try:
        root = root_of(source)
        return next((ref for ref, value in authorized_sources(context).items() if value is root), None)
    except Exception:
        return None


def refused(
    message: str, kind: Kind, ref: str | None, tables: Sequence[str] = (), *,
    source: Any = None, context: Mapping[str, Any] | None = None,
) -> str:
    """
    Record ``message``, a tool's refusal, as the current run's tool call's,
    refusing ``tables`` of the source ``ref``, or of ``source`` by the ref
    ``context`` knows it by, and return it. Outside a tool call nothing is
    recorded, as no notice could be raised for it.
    """
    if (call := current_tool_call_id()) is None:
        return message
    if source is not None:
        ref = source_ref(source, context) or ref
    key = (current_run_id(), call)
    with _LOCK:
        _REFUSALS[key] = (message, Refusal(kind, ref, tuple(str(table) for table in tables)))
        _REFUSALS.move_to_end(key)
        while len(_REFUSALS) > MAX_REFUSALS:
            _REFUSALS.popitem(last=False)
    return message


def refusal_of(result: Any, tool_call_id: str | None, run_id: str | None = None) -> Refusal | None:
    """
    The refusal the tool call ``tool_call_id`` of the run ``run_id``
    recorded, when its ``result`` is that refusal, or None. Providers that
    number their calls reuse ids across runs, so the run is part of the
    key. A refusal raised for the model to retry comes back wrapped in
    pydantic-ai's retry text, so a result holding the recorded message
    counts too.
    """
    if not tool_call_id or not isinstance(result, str) or not result:
        return None
    with _LOCK:
        found = _REFUSALS.get((run_id, tool_call_id))
    if found is None:
        return None
    message, refusal = found
    return refusal if message in result else None


def _chips(ref: str, tables: tuple[str, ...]) -> list[dict[str, str]]:
    """A scope chip for each of ``tables`` of the source ``ref``, or one for all of it when none are named."""
    if not tables:
        return [{"id": chip_id(ref), "label": ref, "group": ref}]
    return [{"id": chip_id(ref, table), "label": table, "group": ref} for table in tables]


def _named(ref: str | None, tables: tuple[str, ...]) -> str:
    if not tables:
        return ref or "that data"
    names = ", ".join(tables)
    return f"{ref} {IN} {names}" if ref else names


def notice(refusal: Refusal) -> ChatNotice:
    """The notice saying what ``refusal`` refused, with what to do about it."""
    ref, tables = refusal.ref, refusal.tables
    where = _named(ref, tables)
    if refusal.kind == "scope":
        actions: tuple[NoticeAction, ...] = ()
        if ref:
            chips = _chips(ref, tables)
            actions = (
                *(
                    NoticeAction(
                        f"Add {chip['label']} to this chat", "add_to_scope", {"chip": chip},
                        icon="add", primary=i == 0,
                    )
                    for i, chip in enumerate(chips)
                ),
                NoticeAction("Ask in a new chat", "new_chat", {"chips": chips}),
            )
        return ChatNotice(
            "info", f"Needs {where}, outside this chat",
            f"This chat only reads the data picked for it, so I didn't look at {where}.",
            actions=actions, highlight_scope=True,
        )
    if refusal.kind == "turned_off":
        table = tables[0] if tables else where
        actions = ()
        if ref and tables:
            arguments = {"ref": ref, "table": table}
            actions = (
                NoticeAction(f"Open {table} in Data", "lumen.open_table", arguments, icon="table_view"),
                NoticeAction("Why is it off?", "lumen.why_turned_off", arguments, quiet=True),
            )
        return ChatNotice(
            "warning", f"{', '.join(tables) or where} {'are' if len(tables) > 1 else 'is'} switched off for the assistant",
            f"An admin turned off {where} for asking, so I can't query it here. "
            "Dashboards that already show it are not affected.",
            actions=actions,
        )
    return ChatNotice(
        "warning", f"You don't have access to {where}",
        "Your access rules don't include it, so I can't read it. An admin can give you access.",
    )


def review_needed_notice(target: Any) -> ChatNotice:
    """Notice asking for Data table review instead of computing with the model.

    Only includes the ``Review in Data`` action when ``target.can_review`` is True.
    """
    label = f"{target.title} ({target.caption})" if getattr(target, "caption", "") else target.title
    actions: tuple[NoticeAction, ...] = ()
    if getattr(target, "can_review", False):
        actions = (
            NoticeAction(
                "Review in Data", "lumen.review_document_table",
                {
                    "document_id": target.document_id,
                    "version": target.version,
                    "candidate_id": getattr(target, "candidate_id", None),
                },
                icon="rate_review", primary=True,
            ),
        )
        body = (
            f"The extracted table in {label} hasn't been reviewed and published to Data yet, "
            "so I cannot calculate totals or aggregates from it. Open it in Data to review and publish."
        )
    else:
        body = (
            f"The extracted table in {label} hasn't been reviewed and published to Data yet, "
            "so I cannot calculate totals or aggregates from it. Ask a document manager to review and publish it in Data."
        )
    return ChatNotice("info", f"Review required: {target.title}", body, actions=actions)


def refusal_notice(
    _args: Mapping[str, Any], result: Any, tool_call_id: str | None = None, run_id: str | None = None,
) -> ChatNotice | None:
    """The notice for the tool call ``tool_call_id`` of the run ``run_id`` when its ``result`` is the refusal it recorded."""
    refusal = refusal_of(result, tool_call_id, run_id)
    return notice(refusal) if refusal is not None else None


def _navigate(feed: Any, url: str) -> bool:
    navigate = getattr(feed, "page_actions", {}).get("navigate")
    if navigate is None:
        return False
    navigate(url)
    return True


def open_table(arguments: Mapping[str, Any], picked: Any = None, run_id: str | None = None, feed: Any = None) -> None:
    """Open the table of a notice in the Data section."""
    from ..flowdash.data_section import table_url

    if arguments.get("ref") and arguments.get("table"):
        _navigate(feed, table_url(arguments["ref"], arguments["table"]))


def why_turned_off(arguments: Mapping[str, Any], picked: Any = None, run_id: str | None = None, feed: Any = None) -> None:
    """Say why a table is switched off for the assistant, offering to open it in Data."""
    table, ref = arguments.get("table"), arguments.get("ref")
    snackbar = getattr(feed, "snackbar", None)
    if snackbar is None or not table:
        return
    on_open = None
    if ref and getattr(feed, "page_actions", {}).get("navigate") is not None:
        def on_open():
            open_table(arguments, feed=feed)
    snackbar.show(
        f"An admin switched {table} off for the assistant in the Data section's catalog, which keeps the "
        "assistant from reading it in any chat. An admin can switch it back on there.",
        on_open=on_open, open_label="Open in Data",
    )


def review_document_table(
    arguments: Mapping[str, Any], picked: Any = None, run_id: str | None = None, feed: Any = None,
) -> None:
    """Open the document's Data review page only if the live session may open the review UI."""
    from ..documents.models import DocumentError
    from ..flowdash.project import DOCUMENT_SESSION

    document_id = arguments.get("document_id")
    version = arguments.get("version")
    if (
        not isinstance(document_id, str)
        or not isinstance(version, str)
        or document_id in (".", "..")
        or version in (".", "..")
        or not _PATH_SEGMENT.fullmatch(document_id)
        or not _PATH_SEGMENT.fullmatch(version)
    ):
        return
    editor = getattr(feed, "editor", None)
    context = getattr(editor, "context", None) if editor is not None else None
    session = context.get(DOCUMENT_SESSION) if isinstance(context, Mapping) else None
    if session is None or not session.tables.can_review(document_id):
        return
    try:
        session._store.resolve(document_id, version=version)
    except (DocumentError, sqlite3.Error):
        return
    _navigate(feed, f"/data/documents/{document_id}/{version}")


#: The tools whose refusals raise a notice: those that read a table or a source.
REFUSING_TOOLS = (
    "list_tables", "find_tables", "suggest_joins", "describe_table", "distinct_values",
    "match_values", "run_sql", "add_sql", "add_metric", "add_analysis",
)


def register() -> None:
    """Raise Lumen's refusals as notices under a chat's answers, and carry out their actions."""
    for tool in REFUSING_TOOLS:
        register_chat_notice(tool, refusal_notice)
    register_notice_action("lumen.open_table", open_table)
    register_notice_action("lumen.why_turned_off", why_turned_off)
    register_notice_action("lumen.review_document_table", review_document_table)
