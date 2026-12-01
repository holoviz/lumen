"""
Lumen's side of panel-flowdash's Ask home (``FlowDashApp(home="explore")``):
the data chips it offers, the scope a chat started there keeps the agent to,
and the questions it suggests.

A chip is one table the session may give the assistant, grouped by its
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

from .access import authorized_sources, authorized_tables, session_identity
from .catalog import hidden_tables

if t.TYPE_CHECKING:
    from panel_flowdash.auth import Identity

    from ..sources.base import Source

logger = logging.getLogger(__name__)

CHIP_SEPARATOR = "::"

#: The tables whose columns ``suggest_questions`` looks at when no chip is picked.
SUGGEST_TABLES = 3
#: The rows read to tell a table's columns apart.
SAMPLE_ROWS = 100
#: A table with at most this many rows gets "Show <table>".
FEW_ROWS = 50
#: A text column with at most this many values in the sample counts as a category.
CATEGORY_VALUES = 30
#: The seconds a source gets to list its tables, and again to sample them, before its suggestions are dropped.
SOURCE_TIMEOUT = 10

# Sources are read on a pool of their own, so reads of a source that hangs
# cannot fill the loop's default executor that the rest of the server uses.
_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="lumen-suggest")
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
    """The tables of ``source`` the session may give the assistant: accessible and not turned off."""
    kwargs = {} if identity is None else {"identity": identity}
    hidden = hidden_tables(source, context)
    return [table for table in authorized_tables(source, context, **kwargs) if table not in hidden]


def data_chips(context: Mapping[str, t.Any], identity: Identity | None = None) -> list[dict[str, str]]:
    """
    The Ask home's chips for the session whose editor context is
    ``context``: each table of each source it may access that is not turned
    off for the assistant, grouped by the source's ref.
    """
    identity = identity if identity is not None else session_identity(context)
    chips = []
    for ref, source in authorized_sources(context, identity=identity).items():
        try:
            tables = chip_tables(source, context, identity)
        except Exception as exc:
            logger.warning("Could not list the tables of %r for the Ask home: %s", ref, exc)
            continue
        chips.extend({"id": chip_id(ref, table), "label": table, "group": ref} for table in tables)
    return chips


def _chip_value(chip: t.Any, key: str) -> t.Any:
    return chip.get(key) if isinstance(chip, Mapping) else getattr(chip, key, None)


class Scope:
    """
    The tables a chat's chips keep Lumen's agent to, resolved against the
    session's sources. Built with ``Scope.of``, which gives None for no
    chips: then the agent may use everything the session may access.
    """

    def __init__(self, entries: Mapping[int, tuple[str, frozenset[str] | None]], labels: Sequence[str]):
        self._entries = dict(entries)
        self.labels = list(labels)

    @classmethod
    def of(cls, chips: Sequence[t.Any] | None, context: Mapping[str, t.Any]) -> Scope | None:
        """The scope of ``chips``, a chat's ``DataChip``s or their ids, or None when there are none."""
        if not chips:
            return None
        from .nodes import lookup_source

        tables: dict[int, tuple[str, set[str] | None]] = {}
        labels = []
        for chip in chips:
            value = chip if isinstance(chip, str) else _chip_value(chip, "id")
            if not isinstance(value, str) or not value:
                continue
            ref, table = parse_chip_id(value)
            labels.append(f"{ref}.{table}" if table else ref)
            source = lookup_source(ref, context)
            if source is None:
                continue
            _, found = tables.setdefault(id(source), (ref, set()))
            if found is None:
                continue
            if table is None:
                tables[id(source)] = (ref, None)
            else:
                found.add(table)
        entries = {key: (ref, None if found is None else frozenset(found)) for key, (ref, found) in tables.items()}
        return cls(entries, labels)

    @staticmethod
    def _root(source: Source) -> Source:
        from .results import is_derived, root_of

        return root_of(source) if is_derived(source) else source

    def allows_source(self, source: Source) -> bool:
        """Whether a chip picks ``source``, or a table of it."""
        return id(self._root(source)) in self._entries

    def tables(self, source: Source) -> frozenset[str] | None:
        """The tables of ``source`` in scope: None for all of them, empty for none."""
        entry = self._entries.get(id(self._root(source)))
        if entry is None:
            return frozenset()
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
        a table in another schema) is not refused here. That is enough
        because a scope only narrows what the session may access: the
        access checks (``sql_access_denied``) still run on every query.
        """
        root = self._root(source)
        return frozenset(table for table in root.get_tables() if not self.allows_table(root, table))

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
    from panel_flowdash.agent.tools import open_model
    from panel_flowdash.home import chat_scope

    chips = chat_scope(open_model(ops))
    if not chips:
        return None
    return Scope.of(chips, ops.editor.context)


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
    }
    cache[table] = found
    return found


def table_questions(table: str, columns: Mapping[str, t.Any], named: bool = False) -> list[str]:
    """The heuristic questions about ``table``, ``named`` in them when several tables are offered."""
    suffix = f" in {_words(table)}" if named else ""
    questions = []
    measure = columns["measures"][0] if columns["measures"] else None
    if measure and columns["time"]:
        questions.append(f"{_words(measure).capitalize()} over time{suffix}")
    if measure and columns["categories"]:
        questions.append(f"{_words(measure).capitalize()} by {_words(columns['categories'][0])}{suffix}")
    if columns["rows"] is not None and columns["rows"] <= FEW_ROWS:
        questions.append(f"Show {_words(table)}")
    return questions


def _source_tables(
    source: Source, tables: Sequence[str | None], context: Mapping[str, t.Any], identity: t.Any
) -> list[str]:
    """
    The tables named by a source's chips, a None standing for all the
    session may give the assistant. A whole-source chip whose tables cannot
    be listed is left out, keeping the tables picked by name.
    """
    found: list[str] = []
    for table in tables:
        if table:
            names = [table]
        else:
            try:
                names = chip_tables(source, context, identity)
            except Exception as exc:
                logger.warning("Could not list the tables of %r for suggested questions: %s", source.name, exc)
                continue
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
            future = _IN_FLIGHT[key] = _EXECUTOR.submit(func, *args)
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
            ref, table = parse_chip_id(_chip_value(chip, "id") or "")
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
) -> list[str]:
    """
    A few questions about the tables of ``chips``, or of the first
    accessible tables when none is picked, from their columns alone: a time
    column and a measure give "X over time", a category and a measure
    "X by Y", and a small table "Show <table>". No model is asked.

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
    questions: list[str] = []
    for rank in range(max((len(q) for q in per_table), default=0)):
        questions.extend(q[rank] for q in per_table if rank < len(q))
    return questions


def attach_home(app: t.Any, add_data: t.Any = None) -> None:
    """
    Give ``app``'s session its Ask home hooks over its own editor context:
    its data chips, its suggested questions and, when given, ``add_data``.
    """
    editor = getattr(app, "editor", None)
    context = getattr(editor, "context", None)
    if not isinstance(context, Mapping) or app.home != "explore":
        return
    updates: dict[str, t.Any] = {}
    if app.data_chips is None:
        updates["data_chips"] = lambda identity: data_chips(context, identity)
    if app.suggest_questions is None:
        async def suggest_questions(chips: Sequence[t.Any]) -> list[str]:
            return await heuristic_questions(chips, context, session_identity(context))

        updates["suggest_questions"] = suggest_questions
    if add_data is not None and app.add_data is None:
        updates["add_data"] = add_data
    app.param.update(updates)
