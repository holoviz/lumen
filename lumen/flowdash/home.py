"""
Lumen's side of panel-flowdash's Ask home (``FlowDashApp(home="explore")``):
the data chips it offers, the scope a chat started there keeps the agent to,
the questions it suggests and its "Your data" card.

A table chip names a table the session may give the assistant, grouped by its
source. Its id is the source's ref and the table joined by
``CHIP_SEPARATOR``; an id that is only a ref stands for all of that source's
tables. A chat keeps the chips picked as its scope, and Lumen's agent tools
read it (``FlowDashDeps.scope``) through ``scope_of``.
"""
from __future__ import annotations

import asyncio
import logging
import re
import threading
import typing as t

from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from functools import cache

from .access import (
    authorized_sources, authorized_tables, can_access_table, session_identity,
)
from .catalog import hidden_tables, table_description

if t.TYPE_CHECKING:
    from panel_flowdash.auth import Identity

    from ..sources.base import Source

logger = logging.getLogger(__name__)

CHIP_SEPARATOR = "::"
# An empty SQL ref is reserved. Never infer the type from a browser-supplied label.
DOCUMENT_PREFIX = "::document:"
COLLECTION_PREFIX = "::collection:"

#: The tables whose columns ``suggest_questions`` looks at when no chip is picked.
SUGGEST_TABLES = 3
#: The rows read to tell a table's columns apart.
SAMPLE_ROWS = 100
#: A table with at most this many rows gets "Show <table>".
FEW_ROWS = 50
#: A text column with at most this many values in the sample counts as a category.
CATEGORY_VALUES = 30
#: The tables of a source the "Your data" card lists before "+N more".
OVERVIEW_TABLES = 5
#: The seconds a source gets to list its tables, and again to sample them, before its suggestions are dropped.
SOURCE_TIMEOUT = 10

# The reads still running, by what they read, so a later call waits on the
# same read rather than starting another one beside it.
_IN_FLIGHT: dict[tuple[t.Any, ...], Future] = {}
_IN_FLIGHT_LOCK = threading.Lock()

# A source keeps what ``suggest_questions`` learned of its tables' columns on this attribute,
# as the agent keeps its metaset, so the cache goes with the source.
_COLUMNS = "_home_columns"

_TIME_NAME = re.compile(r"(^|_)(date|time|timestamp|datetime|year|month|day|week|quarter|period)s?($|_)", re.I)
_NOT_MEASURE = re.compile(
    r"(^|_)(id|uuid|key|code|zip|zipcode|postcode|fips|lat|latitude|lon|lng|longitude|year|month|day|index)($|_)",
    re.I,
)
_LABEL_NAME = re.compile(r"(^|_)(name|title|label|description|comment|note)s?($|_)", re.I)


def chip_id(ref: str, table: str | None = None) -> str:
    """The id of the chip for ``table`` of the source ``ref``, or for all of the source."""
    return ref if table is None else f"{ref}{CHIP_SEPARATOR}{table}"


def parse_chip_id(value: str) -> tuple[str, str | None]:
    """The source ref and table, None for the whole source, a chip id names."""
    ref, sep, table = value.partition(CHIP_SEPARATOR)
    return (ref, table) if sep and table else (ref, None)


def chip_tables(source: Source, context: Mapping[str, t.Any], identity: t.Any = None) -> list[str]:
    """
    The tables of ``source`` the session may give the assistant: accessible
    and not turned off. Those the catalog listed before, if it did, so the
    Ask home draws its chips without listing a slow source again.
    """
    from .catalog import (
        catalog_pool, known_tables, list_tables_quietly, listing_due,
    )
    from .nodes import in_background

    kwargs = {} if identity is None else {"identity": identity}
    hidden = hidden_tables(source, context)
    listed = known_tables(source)
    if listed is not None and listing_due(source):
        # List a stale source again for the next draw, so a dropped table does not stay a chip.
        in_background(lambda: list_tables_quietly(source), lambda: None, pool=catalog_pool())
    return [table for table in authorized_tables(source, context, listed=listed, **kwargs) if table not in hidden]


def count_text(count: int, noun: str) -> str:
    """``count`` of ``noun`` in a few characters, e.g. "1 row", "950 rows" or "14k rows"."""
    if count < 1_000:
        return _plural(count, noun)
    for size, suffix in ((1_000, "k"), (1_000_000, "M"), (1_000_000_000, "B")):
        value = count / size
        # 14k, but 1.2M: one decimal only while it says something.
        shown = f"{value:.1f}".removesuffix(".0") if value < 10 else f"{value:.0f}"
        # Compared once rounded, so 999,999 reads "1M", not "1000k".
        if float(shown) < 1_000:
            return f"{shown}{suffix} {noun}s"
    return f"{shown}B {noun}s"


def _plural(count: int, noun: str) -> str:
    """``count`` of ``noun`` in full, e.g. "1 row" or "72,357 rows"."""
    return f"{count:,} {noun}{'' if count == 1 else 's'}"


def known_rows(source: Source, table: str) -> int | None:
    """The rows of ``table`` the catalog already knows, without reading it, or None."""
    from .catalog import known_info

    info = known_info(source, table)
    if info is not None and info.rows is not None:
        return info.rows
    rows = vars(source).get(_COLUMNS, {}).get(table, {}).get("rows")
    return rows if isinstance(rows, int) else None


def chip_description(source: Source, table: str) -> str:
    """
    What the chip of ``table`` says on hover: the table's description from
    the catalog, else the source's own, without reading the table.
    """
    if description := table_description(source, table):
        return description
    text = getattr(source, "description", None)
    return text.strip() if isinstance(text, str) else ""


def _document_table_chips(context: Mapping[str, t.Any], identity: t.Any) -> list[dict[str, str]]:
    """Published document table chips permitted for the assistant under current sharing and catalog rules."""
    from ..data.sharing import sharing
    from .project import DOCUMENT_SESSION

    session = context.get(DOCUMENT_SESSION)
    if (
        session is None or not session._rights.assistant
        or sharing.share != "sample" or sharing.mask_pii
        or not session._rights.settings.models
    ):
        return []
    if identity is not None and identity != session._rights.identity:
        return []
    try:
        publications = session.tables.assistant_published()
    except Exception:
        return []
    if not publications:
        return []
    titles = {}
    try:
        titles = {d.document_id: d.title for d in session._store.list(assistant=True)}
    except Exception:
        pass
    chips = []
    for pub in publications:
        title = " ".join(titles.get(pub.document_id, "").split())
        detail = f"{title} · published table" if title else "Published document table"
        chips.append({
            "id": chip_id(pub.ref, pub.table),
            "label": pub.table,
            "group": "Document tables",
            "kind": "document_table",
            "detail": detail,
        })
    return chips


def data_chips(context: Mapping[str, t.Any], identity: Identity | None = None) -> list[dict[str, str]]:
    """
    The Ask home's chips for the session whose editor context is
    ``context``: each table of each source it may access that is not turned
    off for the assistant, grouped by the source's ref, with its rows as
    the chip's detail where the catalog knows them and its description on
    hover.
    """
    from .documents_tables import document_read

    identity = identity if identity is not None else session_identity(context)
    chips = []
    for ref, source in authorized_sources(context, identity=identity).items():
        if document_read(source):
            continue
        try:
            tables = chip_tables(source, context, identity)
        except Exception as exc:
            logger.warning("Could not list the tables of %r for the Ask home: %s", ref, exc)
            continue
        for table in tables:
            chip = {"id": chip_id(ref, table), "label": table, "group": ref}
            if (rows := known_rows(source, table)) is not None:
                chip["detail"] = count_text(rows, "row")
            if description := chip_description(source, table):
                chip["description"] = description
            chips.append(chip)
    chips.extend(_document_table_chips(context, identity))
    if chat := _document_chat(context):
        chips.extend(chat.chips(identity))
    return chips


def _document_chat(context):
    from .project import DOCUMENT_SESSION

    session = context.get(DOCUMENT_SESSION)
    return session.chat if session is not None else None


def _chip_value(chip: t.Any, key: str) -> t.Any:
    return chip.get(key) if isinstance(chip, Mapping) else getattr(chip, key, None)


class Scope:
    """
    The tables a chat's chips keep Lumen's agent to, resolved against the
    session's sources. Built with ``Scope.of``, which gives None for no
    chips: then the agent may use all authorized tables but no documents.
    An empty document selection is distinct from a table-only scope.
    """

    def __init__(
        self, entries: Mapping[int, tuple[str, frozenset[str] | None]], labels: Sequence[str],
        documents=None, *, document_refs: frozenset[str] = frozenset(),
        ordinary_refs: frozenset[str] = frozenset(), denied: tuple[str, ...] = (),
    ):
        self._entries = dict(entries)
        self.labels = list(labels)
        self.documents = documents
        self.document_refs = document_refs
        self.ordinary_refs = ordinary_refs
        self.denied = denied

    @property
    def mixed(self) -> bool:
        """Whether this scope combines document evidence or published document refs with ordinary sources."""
        return bool((self.documents or self.document_refs) and self.ordinary_refs)

    @classmethod
    def of(cls, chips: Sequence[t.Any] | None, context: Mapping[str, t.Any]) -> Scope | None:
        """The scope of ``chips``, a chat's ``DataChip``s or their ids, or None when there are none."""
        if not chips:
            return None
        from .access import can_access_source
        from .catalog import CATALOG_KEY
        from .documents_tables import confined, document_project, document_read
        from .nodes import lookup_source
        from .project import DOCUMENT_SESSION

        identity = session_identity(context)
        is_doc_project = document_project(context)
        catalog = context.get(CATALOG_KEY)
        hidden_by_ref = getattr(catalog, "hidden", None) or {}
        tables: dict[int, tuple[str, set[str] | None]] = {}
        labels = []
        requested = set()
        explicit_doc_refs: set[str] = set()
        explicit_doc_ids: set[str] = set()
        ordinary_refs: set[str] = set()
        denied: list[str] = []

        def _catalog_hidden(src, src_ref, tbl):
            if tbl is None or not hidden_by_ref:
                return False
            key = tbl.strip().lower()
            return any(
                (r == src_ref or lookup_source(r, context) is src)
                and any(str(name).strip().lower() == key for name in names)
                for r, names in hidden_by_ref.items()
            )

        for chip in chips:
            value = chip if isinstance(chip, str) else _chip_value(chip, "id")
            if not isinstance(value, str) or not value:
                continue
            if value.startswith(CHIP_SEPARATOR):
                requested.add(value)
                continue
            ref, table = parse_chip_id(value)
            labels.append(f"{ref}.{table}" if table else ref)
            source = lookup_source(ref, context)
            if source is None:
                continue
            if read := document_read(source):
                target_table = table or read.table
                if (
                    target_table.strip().lower() != read.table.lower()
                    or not read.assistant_allows(context, identity)
                    or _catalog_hidden(source, read.ref, read.table)
                ):
                    denied.append(value)
                    continue
                explicit_doc_refs.add(read.ref)
                if read.document_id:
                    explicit_doc_ids.add(read.document_id)
            else:
                ordinary_denied = (
                    (is_doc_project and not confined(source))
                    or not can_access_source(source, context, identity=identity)
                    or (table is not None and not can_access_table(source, table, context, identity=identity))
                    or _catalog_hidden(source, ref, table)
                )
                if ordinary_denied:
                    denied.append(value)
                    if is_doc_project:
                        continue
                else:
                    ordinary_refs.add(ref)
            _, found = tables.setdefault(id(source), (ref, set()))
            if found is None:
                continue
            if table is None:
                tables[id(source)] = (ref, None)
            else:
                found.add(table)

        documents = None
        doc_refs = set(explicit_doc_refs)
        if requested:
            chat = _document_chat(context)
            documents = chat.select(requested) if chat else ()
            if not documents:
                denied.extend(sorted(requested))
            labels.append(count_text(len(documents), "document"))
            session = context.get(DOCUMENT_SESSION)
            if documents and session is not None:
                selected_ids = {d.document_id for d in documents}
                for pub in session.tables.assistant_published():
                    if pub.document_id not in selected_ids or pub.document_id in explicit_doc_ids:
                        continue
                    source = lookup_source(pub.ref, context)
                    if source is None or _catalog_hidden(source, pub.ref, pub.table):
                        continue
                    doc_refs.add(pub.ref)
                    _, found = tables.setdefault(id(source), (pub.ref, set()))
                    if found is not None:
                        found.add(pub.table)

        entries = {key: (ref, None if found is None else frozenset(found)) for key, (ref, found) in tables.items()}
        return cls(
            entries, labels, documents,
            document_refs=frozenset(doc_refs),
            ordinary_refs=frozenset(ordinary_refs),
            denied=tuple(denied),
        )

    @staticmethod
    def _root(source: Source) -> Source:
        from .results import is_derived, root_of

        return root_of(source) if is_derived(source) else source

    def _joined_allowed(self, source: Source) -> bool:
        from .documents_tables import _Read, document_read

        read = document_read(source)
        if not read or not read.contributors:
            return False
        for contributor in read.contributors:
            if isinstance(contributor, _Read):
                if contributor.ref not in self.document_refs:
                    return False
            elif isinstance(contributor, tuple):
                src, tables = contributor[0], contributor[1]
                if not self.allows_source(src) or any(not self.allows_table(src, t) for t in tables):
                    return False
        return True

    def allows_source(self, source: Source) -> bool:
        """Whether a chip picks ``source``, or a table of it."""
        root = self._root(source)
        return id(root) in self._entries or self._joined_allowed(root)

    def tables(self, source: Source) -> frozenset[str] | None:
        """The tables of ``source`` in scope: None for all of them, empty for none."""
        root = self._root(source)
        entry = self._entries.get(id(root))
        if entry is None:
            return None if self._joined_allowed(root) else frozenset()
        return entry[1]

    def allows_table(self, source: Source, table: str) -> bool:
        """Whether ``table`` of ``source`` is in scope."""
        tables = self.tables(source)
        return tables is None or table.strip().lower() in {name.lower() for name in tables}

    def filter(self, source: Source, tables: Sequence[str]) -> list[str]:
        """The ``tables`` of ``source`` in scope, in their order."""
        return [table for table in tables if self.allows_table(source, table)]

    def outside(self, source: Source) -> frozenset[str]:
        """
        The tables of ``source`` that are out of scope, for refusing queries
        that read them. Raises what ``source.get_tables()`` raises.

        Scope is enforced as a blocklist of the tables the source lists, so
        a query reading something it does not list (a DuckDB table function,
        a table in another schema) is not refused here, except the stored
        tables an out-of-scope table is defined over; the agent refuses
        table functions and files while a scope is set.
        """
        from .catalog import _with_legacy_names

        root = self._root(source)
        outside = {table for table in root.get_tables() if not self.allows_table(root, table)}
        return _with_legacy_names(root, outside) if outside else frozenset()

    def refuse_reads(self, sql: str, source: Source) -> str | None:
        """
        The refusal for ``sql`` run on ``source`` when it reads tables outside
        the chat's data, else None. When the source's tables cannot be listed
        the query is refused, since it cannot be checked.
        """
        from .catalog import hidden_reads

        try:
            outside = self.outside(source)
        except Exception as exc:
            return f"Could not check this query against this chat's data ({self.describe()}): {exc}"
        if not (read := hidden_reads(sql, source, outside)):
            return None
        return self.refusal(f"Table{'s' * (len(read) > 1)} {', '.join(map(repr, read))}", len(read) > 1)

    def describe(self) -> str:
        """The chat's data, as told to the model."""
        return ", ".join(self.labels)

    def refusal(self, what: str, plural: bool = False) -> str:
        """The message a tool returns when ``what`` is outside the chat's data."""
        return (
            f"{what} {'are' if plural else 'is'} outside this chat's data ({self.describe()}). Answer from that data, or tell the user "
            "to start a new chat with the data they need picked."
        )


def scope_of(ops: t.Any) -> Scope | None:
    """
    The ``Scope`` of the chat ``ops``, an agent's dashboard operations, work
    on, as ``FlowDashDeps.scope`` reads it, or None when it is not scoped,
    e.g. on a dashboard.
    """
    from panel_flowdash.agent import open_model
    from panel_flowdash.home import chat_scope

    context = ops.editor.context
    chat = _document_chat(context)
    asset = open_model(ops)
    chips = chat.turns.scope(asset) if chat else chat_scope(asset)
    return Scope.of(chips, context)


# ---------------------------------------------------------------------------
# Suggested questions


def _words(name: str) -> str:
    return " ".join(part for part in re.split(r"[_\s]+", str(name)) if part)


def _is_time(name: str, column: Mapping[str, t.Any]) -> bool:
    return column.get("format") in ("datetime", "date", "date-time") or bool(_TIME_NAME.search(str(name)))


def _is_measure(name: str, column: Mapping[str, t.Any]) -> bool:
    return column.get("type") in ("number", "integer") and not _NOT_MEASURE.search(str(name))


def _is_category(name: str, column: Mapping[str, t.Any]) -> bool:
    enum = column.get("enum")
    return (
        column.get("type") == "string" and isinstance(enum, list) and 1 < len(enum) <= CATEGORY_VALUES
        and not _is_time(name, column)
    )


def forget_columns(source: Source) -> None:
    """Drop what ``suggest_questions`` remembered of ``source``'s tables, e.g. once they changed."""
    vars(source).pop(_COLUMNS, None)


def table_columns(source: Source, table: str) -> dict[str, t.Any]:
    """
    What the suggestions need of ``table``: its time, measure and category
    columns and its row count, from a sample of its rows, remembered on the
    source. Blocks while it reads the sample, so call it off the event loop.
    """
    cache = vars(source).setdefault(_COLUMNS, {})
    if table in cache:
        return cache[table]
    schema = dict(source.get_schema(table, limit=SAMPLE_ROWS))
    rows = schema.pop("__len__", None)
    found = {
        "time": [name for name, col in schema.items() if isinstance(col, Mapping) and _is_time(name, col)],
        "measures": [name for name, col in schema.items() if isinstance(col, Mapping) and _is_measure(name, col)],
        # Grouping by a name or label rarely says much, and fewer groups read better.
        "categories": sorted(
            (name for name, col in schema.items() if isinstance(col, Mapping) and _is_category(name, col)),
            key=lambda name: (bool(_LABEL_NAME.search(name)), len(schema[name]["enum"])),
        ),
        "rows": rows if isinstance(rows, int) else None,
        "columns": list(schema),
    }
    cache[table] = found
    return found


#: The Material icon of each kind of suggested question.
ICONS = {"time": "show_chart", "breakdown": "bar_chart", "distribution": "area_chart", "table": "table_rows"}


def _question(text: str, kind: str, *columns: str) -> dict[str, t.Any]:
    return {"text": text, "columns": list(columns), "icon": ICONS[kind]}


def table_questions(table: str, columns: Mapping[str, t.Any], named: bool = False) -> list[dict[str, t.Any]]:
    """
    The heuristic questions about ``table``, ``named`` in them when several
    tables are offered, each with the columns it uses and the icon of its
    kind: a time series, a breakdown, a distribution or the table itself.
    """
    suffix = f" in {_words(table)}" if named else ""
    questions = []
    measure = columns["measures"][0] if columns["measures"] else None
    if measure and columns["time"]:
        time = columns["time"][0]
        questions.append(_question(f"{_words(measure).capitalize()} over time{suffix}", "time", time, measure))
    if measure and columns["categories"]:
        category = columns["categories"][0]
        questions.append(_question(
            f"{_words(measure).capitalize()} by {_words(category)}{suffix}", "breakdown", category, measure
        ))
    if measure:
        questions.append(_question(f"Distribution of {_words(measure)}{suffix}", "distribution", measure))
    if columns["rows"] is not None and columns["rows"] <= FEW_ROWS:
        questions.append(_question(f"Show {_words(table)}", "table"))
    return questions


def _source_tables(
    source: Source, tables: Sequence[str | None], context: Mapping[str, t.Any], identity: t.Any
) -> list[str]:
    """
    The tables named by a source's chips, a None standing for all the
    session may give the assistant, which alone a chip may name, as the
    source lists them: the chip ids come from the browser. A source whose
    tables cannot be listed keeps the tables picked by name that the
    session may give the assistant.
    """
    try:
        allowed: list[str] | None = chip_tables(source, context, identity)
    except Exception as exc:
        logger.warning("Could not list the tables of %r for suggested questions: %s", source.name, exc)
        allowed = None
    kwargs = {} if identity is None else {"identity": identity}
    found: list[str] = []
    for table in tables:
        if allowed is not None:
            names = allowed if not table else [table] if table in allowed else []
        elif table and can_access_table(source, table, context, **kwargs) and table not in hidden_tables(source, context):
            names = [table]
        else:
            names = []
        found.extend(name for name in names if name not in found)
    return found


def _source_columns(source: Source, tables: Sequence[str]) -> dict[str, t.Any]:
    """The columns of each of ``tables`` of ``source``, leaving out those it cannot read."""
    found = {}
    for table in tables:
        try:
            found[table] = table_columns(source, table)
        except Exception as exc:
            logger.warning("Could not read the columns of %r for suggested questions: %s", table, exc)
    return found


@cache
def _executor() -> ThreadPoolExecutor:
    # Slow source reads must not fill the event loop's default pool.
    return ThreadPoolExecutor(max_workers=4, thread_name_prefix="lumen-suggest")


def _forget(key: tuple[t.Any, ...], future: Future) -> None:
    with _IN_FLIGHT_LOCK:
        if _IN_FLIGHT.get(key) is future:
            del _IN_FLIGHT[key]


async def _off_loop(
    what: str, ref: str, key: tuple[t.Any, ...], func: t.Callable[..., t.Any], *args: t.Any
) -> t.Any:
    """
    ``func(*args)`` run on the suggestions' own pool, or None when it fails
    or takes longer than ``SOURCE_TIMEOUT``, so one source cannot hold up
    the others. A read that times out keeps going, and a later call with the
    same ``key`` waits on it instead of starting another, so a source that
    hangs ties up at most one thread per read.
    """
    with _IN_FLIGHT_LOCK:
        future = _IN_FLIGHT.get(key)
        started = future is None
        if started:
            future = _IN_FLIGHT[key] = _executor().submit(func, *args)
    if started:
        # Outside the lock: a read that has already finished runs the callback at once.
        future.add_done_callback(lambda done: _forget(key, done))
    try:
        return await asyncio.wait_for(asyncio.shield(asyncio.wrap_future(future)), SOURCE_TIMEOUT)
    except TimeoutError:
        logger.warning("Gave up on %s of %r for suggested questions after %ss", what, ref, SOURCE_TIMEOUT)
    except Exception as exc:
        logger.warning("Could not read %s of %r for suggested questions: %s", what, ref, exc)
    return None


async def _picked_tables(
    chips: Sequence[t.Any], context: Mapping[str, t.Any], identity: t.Any = None
) -> list[tuple[str, Source, str]]:
    from .nodes import lookup_source

    # Chips grouped by source, in the order picked; a None table stands for the whole source.
    wanted: dict[int, tuple[str, Source, list[str | None]]] = {}
    if chips:
        for chip in chips:
            value = _chip_value(chip, "id")
            if not isinstance(value, str) or value.startswith(CHIP_SEPARATOR):
                continue
            ref, table = parse_chip_id(value)
            if (source := lookup_source(ref, context)) is not None:
                wanted.setdefault(id(source), (ref, source, []))[2].append(table)
    else:
        for ref, source in authorized_sources(context, identity=identity).items():
            wanted.setdefault(id(source), (ref, source, [None]))
    # Listing depends on who asks, so only a session's own calls share a listing.
    listed = await asyncio.gather(*(
        _off_loop(
            "the tables", ref, ("tables", id(context), id(source), tuple(tables)),
            _source_tables, source, tables, context, identity,
        )
        for ref, source, tables in wanted.values()
    ))
    return [
        (ref, source, table) for (ref, source, _), tables in zip(wanted.values(), listed, strict=True)
        for table in tables or []
    ]


async def heuristic_questions(
    chips: Sequence[t.Any], context: Mapping[str, t.Any], identity: t.Any = None
) -> list[dict[str, t.Any]]:
    """
    A few questions about the tables of ``chips``, or of the first
    accessible tables when none is picked, from their columns alone: a time
    column and a measure give "X over time", a category and a measure
    "X by Y", a measure "Distribution of X", and a small table
    "Show <table>". No model is asked. Each is a mapping with its ``text``,
    the ``columns`` it uses and an ``icon``, as panel-flowdash's
    ``suggest_questions`` hook takes them.

    Sources are read on threads, side by side, so a slow or failing source
    only loses its own tables' questions.
    """
    identity = identity if identity is not None else session_identity(context)
    picked = (await _picked_tables(chips, context, identity))[:SUGGEST_TABLES]
    by_source: dict[int, tuple[str, Source, list[str]]] = {}
    for ref, source, table in picked:
        by_source.setdefault(id(source), (ref, source, []))[2].append(table)
    described = await asyncio.gather(*(
        _off_loop("the columns", ref, ("columns", id(source), tuple(tables)), _source_columns, source, tables)
        for ref, source, tables in by_source.values()
    ))
    columns = {
        (key, table): found
        for key, read in zip(by_source, described, strict=True)
        for table, found in (read or {}).items()
    }
    named = len(picked) > 1
    per_table = [
        table_questions(table, columns[id(source), table], named)
        for _, source, table in picked if (id(source), table) in columns
    ]
    # One question from each table before a second from any, so each picked table is asked about.
    questions: list[dict[str, t.Any]] = []
    for rank in range(max((len(q) for q in per_table), default=0)):
        questions.extend(q[rank] for q in per_table if rank < len(q))
    return questions


# ---------------------------------------------------------------------------
# Your data


_OVERVIEW_CSS = """
:host { min-width: 0; display: block; overflow: hidden; }
.source { display: flex; align-items: baseline; gap: 4px 8px; flex-wrap: wrap; margin-top: 4px; min-width: 0; }
.source .muted { min-width: 0; overflow-wrap: anywhere; }
.name { font-family: "Roboto Mono", ui-monospace, monospace; font-weight: 500; color: var(--mui-palette-text-primary);
  overflow-wrap: anywhere; }
.muted, .counts, .about, .more { color: var(--mui-palette-text-secondary); font-size: 0.8125rem; }
.tables { list-style: none; margin: 4px 0 8px 0; padding: 0 0 0 16px; min-width: 0; }
.tables li { padding: 4px 0; min-width: 0; }
.line { display: flex; align-items: baseline; gap: 4px 8px; flex-wrap: wrap; min-width: 0; }
.table { font-family: "Roboto Mono", ui-monospace, monospace; font-size: 0.875rem; color: var(--mui-palette-text-primary);
  min-width: 0; max-width: 100%; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.counts { white-space: nowrap; }
.line .chip { margin: 0; color: var(--mui-palette-text-secondary); }
.about { margin-top: 2px; display: -webkit-box; -webkit-box-orient: vertical; -webkit-line-clamp: 2; line-clamp: 2;
  overflow: hidden; overflow-wrap: anywhere; }
.more { padding-left: 16px; }
.open { display: block; margin-top: 8px; color: var(--mui-palette-primary-main); font-size: 0.875rem; font-weight: 500;
  text-decoration: none; }
"""


def _files_text(files: Sequence[str]) -> str:
    """One file by its name, several as "11 Parquet files" (or "3 files" when their kinds differ)."""
    if len(files) <= 1:
        return "".join(files)
    kinds = {name.rsplit(".", 1)[-1].lower() if "." in name else "" for name in files}
    kind = kinds.pop() if len(kinds) == 1 else ""
    label = {"csv": "CSV", "tsv": "TSV", "json": "JSON", "xlsx": "Excel", "xls": "Excel"}.get(kind, kind.capitalize())
    return f"{len(files)} {label} files" if label else f"{len(files)} files"


def _table_line(info: t.Any) -> str:
    parts = []
    if info is not None and info.rows is not None:
        parts.append(_plural(info.rows, "row"))
    if info is not None and info.columns:
        parts.append(_plural(len(info.columns), "column"))
    return " · ".join(parts)


def overview_html(
    context: Mapping[str, t.Any], identity: t.Any = None, data_route: str | None = None,
    tables: Sequence[t.Any] | None = None,
) -> str | None:
    """
    The "Your data" card's content for the session whose editor context is
    ``context``: each source it may access with its type, files and when it
    was added, and its tables with the rows, columns and description the
    catalog already knows. None when the session has no data. Without
    ``tables`` (``catalog.CatalogTable`` entries) it lists the sources'
    tables, which may query a source, so then call it off the event loop.
    """
    from panel_flowdash.admin import chip

    from .access import can_access_source
    from .catalog import TableInfo, catalog_tables, known_info
    from .data import source_summaries
    from .markup import esc

    identity = identity if identity is not None else session_identity(context)
    if tables is None:
        tables, _ = catalog_tables(context)
    tables = [
        entry for entry in tables if can_access_table(entry.source, entry.table, context, identity=identity)
    ]
    by_ref: dict[str, list[t.Any]] = {}
    for entry in tables:
        by_ref.setdefault(entry.ref, []).append(entry)
    parts = []
    for summary in source_summaries(context, tables):
        entries = by_ref.get(summary.ref, [])
        if summary.problem or not entries or not can_access_source(summary.ref, context, identity=identity):
            continue
        hidden = hidden_tables(entries[0].source, context)
        files = _files_text(summary.files)
        what = " · ".join(part for part in (summary.kind, files) if part)
        title = f' title="{esc(chr(10).join(summary.files))}"' if len(summary.files) > 1 else ""
        parts.append(
            f'<div class="source"><span class="name">{esc(summary.ref)}</span>'
            f'<span class="muted"{title}>{esc(what)}</span><span class="muted">{esc(summary.origin)}</span></div>'
        )
        rows = []
        for entry in entries[:OVERVIEW_TABLES]:
            info = known_info(entry.source, entry.table)
            if info is None and (sample := vars(entry.source).get(_COLUMNS, {}).get(entry.table)):
                info = TableInfo(
                    rows=sample["rows"], columns=sample["columns"],
                    description=table_description(entry.source, entry.table),
                )
            about = info.description if info is not None and info.description else ""
            line = _table_line(info)
            status = chip("Off for the assistant", "outlined") if entry.table in hidden else ""
            rows.append(
                f'<li><div class="line"><span class="table" title="{esc(entry.table)}">{esc(entry.table)}</span>'
                + (f'<span class="counts">{esc(line)}</span>' if line else "")
                + status + '</div>'
                + (f'<div class="about" title="{esc(about)}">{esc(about)}</div>' if about else "")
                + '</li>'
            )
        if rows:
            parts.append(f'<ul class="tables">{"".join(rows)}</ul>')
        if len(entries) > OVERVIEW_TABLES:
            parts.append(f'<div class="more">+{len(entries) - OVERVIEW_TABLES} more tables</div>')
    if not parts:
        return None
    if data_route:
        parts.append(f'<a class="open" href="{esc(data_route)}">Open Data</a>')
    return "".join(parts)


async def data_overview(
    context: Mapping[str, t.Any], identity: t.Any = None, data_route: str | None = None
) -> t.Any:
    """
    The "Your data" card for ``identity``'s session: None, which leaves
    the card out, when there is no data or the catalog cannot be listed
    within ``SOURCE_TIMEOUT``. The tables are listed once per context on the
    suggestions' own pool, shared by every session waiting on them; only
    the access checks and the cached table details are read per identity.
    """
    from .catalog import catalog_tables

    listed = await _off_loop(
        "the tables", "Your data", ("overview", id(context)), lambda: catalog_tables(context)[0]
    )
    if listed is None:
        return None
    try:
        html = overview_html(context, identity, data_route, listed)
    except Exception as exc:
        logger.warning("Could not describe the data for the Ask home: %s", exc)
        return None
    if html is None:
        return None
    from panel_flowdash.admin import cell

    return cell(html, stylesheets=[_OVERVIEW_CSS], css_classes=["lumen-home-overview"])


def attach_home(app: t.Any, add_data: t.Any = None, data_route: str | None = None) -> None:
    """
    Give ``app``'s session its Ask home hooks over its own editor context:
    its data chips, its suggested questions, its "Your data" card, linking
    to ``data_route`` when given, and, when given, ``add_data``.
    """
    editor = getattr(app, "editor", None)
    context = getattr(editor, "context", None)
    if not isinstance(context, Mapping) or app.home != "explore":
        return
    updates: dict[str, t.Any] = {}
    if app.data_chips is None:
        updates["data_chips"] = lambda identity: data_chips(context, identity)
    if app.suggest_questions is None:
        async def suggest_questions(chips: Sequence[t.Any]) -> list[dict[str, t.Any]]:
            return await heuristic_questions(chips, context, session_identity(context))

        updates["suggest_questions"] = suggest_questions
    if app.data_overview is None:
        async def overview(identity: t.Any) -> t.Any:
            return await data_overview(context, identity, data_route)

        updates["data_overview"] = overview
    if add_data is not None and app.add_data is None:
        updates["add_data"] = add_data
    app.param.update(updates)
