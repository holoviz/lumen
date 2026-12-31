"""Reading nodes, their config, live outputs and wiring through ``DashboardOps``."""
from __future__ import annotations

import asyncio
import contextlib
import contextvars
import dataclasses
import logging
import re
import weakref

from collections.abc import Collection, Iterator
from typing import Any

from panel_flowdash.agent import (
    DashboardOps, DashboardSnapshot, OperationError, OutputUnavailable,
)
from panel_flowdash.editor import MAX_NAME_LENGTH

from ..data.utils import model_error
from ..flowdash import (
    ANALYSIS_ID, METRIC_ID, SOURCE_ALIASES_KEY, bound_sources, host_analyses,
    host_metrics, view_kind,
)
from ..flowdash.access import (
    authorized_sources, can_access_analysis, can_access_metric,
)
from ..flowdash.data import hidden_reads_of, metric_tables
from ..flowdash.documents_tables import document_read
from ..flowdash.home import scope_of
from ..flowdash.metrics import table_sql
from ..flowdash.nodes import _raw_source, lookup_source, resolving
from ..pipeline import Pipeline
from ..transforms.sql import MetricAggregate

logger = logging.getLogger(__name__)


def metrics(ops: DashboardOps) -> dict[str, Any]:
    """
    The app's metrics by name, copied once into a plain dict. The host's
    mapping may re-read its project file on every access, so a caller reads
    this snapshot instead of the live view: a metric removed while it is
    read is left out, and when the mapping cannot be read at all there are
    none. A failure is logged by its type only, as its message may quote
    the project file. A metric computed from a table the catalog turns off
    for the assistant is left out, as the table is.
    """
    snapshot: dict[str, Any] = {}
    try:
        live = host_metrics(ops.editor.context)
        names = list(live)
    except Exception as exc:
        logger.warning("Could not read the app's metrics (%s).", type(exc).__name__)
        return snapshot
    for name in names:
        try:
            snapshot[name] = live[name]
        except KeyError:
            continue
        except Exception as exc:
            logger.warning("Could not read the app's metric %r (%s).", name, type(exc).__name__)
    # A metric the session cannot access or computed from a table turned off for the assistant is left
    # out, and so is one whose check fails: these are access checks, so they fail closed.
    # In a chat scoped to some data, so is one computed from a table outside it.
    scope = scope_of(ops)
    allowed: dict[str, Any] = {}
    for name, metric in snapshot.items():
        try:
            if (
                can_access_metric(metric, ops.editor.context)
                and not document_read(_raw_source(metric.source, ops.editor.context))
                and not hidden_reads_of(metric, ops.editor.context)
                and (scope is None or _in_scope(metric, scope, ops.editor.context))
            ):
                allowed[name] = metric
        except Exception as exc:
            logger.warning("Could not check access to the app's metric %r (%s).", name, type(exc).__name__)
    return allowed


def _in_scope(metric: Any, scope: Any, context: Any) -> bool:
    """Whether every table ``metric`` is computed from is in ``scope``; one whose tables are not known is not."""
    tables = metric_tables(metric, context)
    if not tables:
        return False
    for ref, table in tables:
        source = lookup_source(ref, context)
        if source is None or not scope.allows_table(source, table):
            return False
    return True


def analyses(ops: DashboardOps) -> dict[str, Any]:
    """
    The host-registered ``Analysis`` classes or instances the agent may invoke
    in the current session, by name: those in ``lumen.analyses`` whose
    ``_callable_by_llm`` is true and whose ``access:`` rule permits the
    session. Access checks fail closed per analysis.
    """
    try:
        live = host_analyses(ops.editor.context)
    except Exception as exc:
        logger.warning("Could not read the app's analyses (%s).", type(exc).__name__)
        return {}
    allowed: dict[str, Any] = {}
    for name, entry in live.items():
        if not getattr(entry, "_callable_by_llm", True):
            continue
        try:
            if can_access_analysis(name, ops.editor.context):
                allowed[name] = entry
        except Exception as exc:
            logger.warning("Could not check access to the app's analysis %r (%s).", name, type(exc).__name__)
    return allowed


@dataclasses.dataclass
class _Read:
    """The operations a ``one_read`` block reads and their snapshot, taken on first use."""

    ops: DashboardOps
    snapshot: DashboardSnapshot | None = None


_READ: contextvars.ContextVar[_Read | None] = contextvars.ContextVar("lumen_dashboard_read", default=None)


@contextlib.contextmanager
def one_read(ops: DashboardOps) -> Iterator[None]:
    """
    Read ``ops``'s dashboard at most once for the helpers below called in
    the block, e.g. for a listing that looks up the component, inputs and
    wiring of every node. Use it only around synchronous code that makes no
    edit: the read is not updated, so an edit or ``await`` in the block
    would leave the helpers reading the dashboard as it was. Outside such a
    block each helper reads the dashboard itself.
    """
    current = _READ.get()
    if current is not None and current.ops is ops:
        yield
        return
    token = _READ.set(_Read(ops))
    try:
        yield
    finally:
        _READ.reset(token)


def snapshot(ops: DashboardOps) -> DashboardSnapshot:
    """
    The dashboard's nodes and wiring, read once per ``one_read`` block.
    Like ``ops.get_dashboard()`` it needs an open dashboard and raises
    ``PermissionError`` when the dashboard hides its definition.
    """
    if not ops.has_open_dashboard:
        ops.get_dashboard()  # raises the operations' error naming the tools that open one
    current = _READ.get()
    if current is None or current.ops is not ops:
        return ops.snapshot()
    if current.snapshot is None:
        current.snapshot = ops.snapshot()
    return current.snapshot


def _scoped(ops: DashboardOps) -> DashboardSnapshot | None:
    """The ``one_read`` block's read of ``ops``'s dashboard, None outside one or without an open dashboard."""
    current = _READ.get()
    if current is None or current.ops is not ops or not ops.has_open_dashboard:
        return None
    return snapshot(ops)


def nodes(ops: DashboardOps, component: str | None = None) -> list[str]:
    """Names of the nodes in the order they were placed, optionally of one component."""
    read = _scoped(ops)
    return [node["name"] for node in (read.nodes(component) if read is not None else ops.nodes(component))]


def component_of(ops: DashboardOps, name: str) -> str:
    if (read := _scoped(ops)) is not None:
        if (component := read.component(name)) is None:
            raise StopIteration(name)
        return component
    return next(node["component"] for node in ops.nodes() if node["name"] == name)


def component_label(ops: DashboardOps, name: str) -> str:
    """What the node ``name`` is, as its component's title says, e.g. ``"SQL"``."""
    component = component_of(ops, name)
    spec = ops.editor.component_specs.get(component)
    return spec.title if spec is not None and spec.title else component.split("/")[-1]


def free_name(ops: DashboardOps, stem: str, *suffixes: str) -> str:
    """
    ``stem``, or ``stem_2``, ``stem_3`` and so on, whichever no node has,
    cut so it stays a valid node name: at most ``MAX_NAME_LENGTH``
    characters and no ``__``. With ``suffixes`` the derived names must be free too.
    """
    taken = set(nodes(ops))
    name = stem
    n = 2
    while name in taken or any(name + suffix in taken for suffix in suffixes):
        suffix = f"_{n}"
        name = f"{stem[:MAX_NAME_LENGTH - len(suffix)].rstrip('_') or 'node'}{suffix}"
        n += 1
    return name


def config_of(ops: DashboardOps, name: str) -> dict[str, Any]:
    return ops.node_config(name)


def output(ops: DashboardOps, name: str, port: str) -> Any:
    """
    The current value of a node's output port. A node that is waiting or
    failed raises ``OperationError`` with the reason, which the authoring
    tools pass to the model to fix; a failure's message, or the error of
    a converter that runs the node's query on read, as ``model_error``
    renders it.
    """
    try:
        return ops.node_output(f"{name}.{port}")
    except OutputUnavailable as exc:
        if getattr(exc, "status", None) == "failed":
            # The node's error can be an engine message quoting row values
            raise OperationError(f"{exc.name!r} has failed: {model_error(exc.message)}") from exc
        raise OperationError(str(exc)) from exc
    except (OperationError, PermissionError):
        raise
    except Exception as exc:
        # A converter running the node's query on read, e.g. a SQL metric's failing cast
        raise OperationError(f"{name!r} has failed: {model_error(exc)}") from exc


def _feeding(ops: DashboardOps, name: str) -> set[str]:
    """The names of node ``name`` and of the nodes upstream of it."""
    inputs: dict[str, set[str]] = {}
    for edge in snapshot(ops).edges():
        inputs.setdefault(edge["to"].split(".")[0], set()).add(edge["from"].split(".")[0])
    found, pending = {name}, [name]
    while pending:
        for node in inputs.get(pending.pop(), ()):
            if node not in found:
                found.add(node)
                pending.append(node)
    return found


async def settled(ops: DashboardOps, name: str) -> None:
    """
    Wait until node ``name`` and what feeds it have finished computing, so
    an edit's outputs are read once they are current; the views it feeds
    may still be computing. The result of the wait is not checked: a node
    still computing at the timeout makes ``output`` raise
    ``OperationError`` saying it is pending, which the tool passes on.
    In a served session Lumen nodes resolve on a worker, which FlowDash
    does not track, so the runs of ``name`` and the nodes feeding it are
    waited for too.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + ops.settle_timeout
    feeding = _feeding(ops, name)
    while True:
        await ops.settled(names=[name], timeout=max(deadline - loop.time(), 0))
        editor = ops.editor
        running = resolving(
            editor.node_component(node) for node, node_name in editor.node_names().items() if node_name in feeding
        )
        remaining = deadline - loop.time()
        if not running or remaining <= 0:
            return
        await asyncio.wait([asyncio.wrap_future(future) for future in running], timeout=remaining)


def provenance(ops: DashboardOps, name: str) -> Any:
    """
    The provenance a node's numbers have, its own or the nearest upstream
    node's, e.g. the "Custom query" label of a chart of a SQL node's rows, or None
    when no node reports one.
    """
    found = ops.editor.node_provenance(ops.instance_id(name))
    return found[0] if found else None


def inputs_of(ops: DashboardOps, name: str) -> dict[str, Any]:
    """The literal values set on a node's unconnected inputs."""
    return snapshot(ops).inputs(name)


def _incoming(ops: DashboardOps, name: str) -> list[dict[str, str]]:
    """The edges into node ``name``, as the YAML writes them, in connection order."""
    return snapshot(ops).incoming(name)


def _outgoing(ops: DashboardOps, name: str) -> list[dict[str, str]]:
    """The edges out of node ``name``, as the YAML writes them, in connection order."""
    return snapshot(ops).outgoing(name)


#: The inputs a node reads its rows from, as opposed to e.g. a filter's value or a SQL node's parameters
ROW_PORTS = ("pipeline", "data", "source")


def upstream(ops: DashboardOps, name: str) -> str | None:
    """
    The node feeding ``name``'s rows: the one connected to its pipeline,
    data or source input whatever order the edges were connected in, e.g.
    a filter's pipeline rather than the control setting its value. A node
    with such an input that nothing feeds has none; one without such an
    input has the node feeding its first connected input.
    """
    edges = _incoming(ops, name)
    try:
        spec = ops.editor.component_specs.get(component_of(ops, name))
    except Exception:
        spec = None
    resolve = spec.resolve_name if spec is not None else str
    for edge in edges:
        port = edge["to"].partition(".")[2]
        if not port or resolve(port) in ROW_PORTS:
            return edge["from"].split(".")[0]
    if spec is not None and {port.name for port in spec.inputs} & set(ROW_PORTS):
        return None
    return edges[0]["from"].split(".")[0] if edges else None


def input_status(ops: DashboardOps, name: str) -> str | None:
    """
    What keeps node ``name`` from showing anything, as list_tables says it:
    a required input with nothing connected, or one whose node has no value
    yet, e.g. a query still running or failing. None when every required
    input has a value.
    """
    spec = ops.editor.component_specs.get(component_of(ops, name))
    state = ops.editor.graph.get_state(ops.instance_id(name))
    if spec is None or state is None:
        return None
    read = snapshot(ops)
    literals = {spec.resolve_name(key) for key in read.inputs(name)}
    edges = read.incoming(name)
    # FlowDash's views take an optional input, drawing an empty state without one.
    viewed = {"data"} if view_kind(component_of(ops, name)) else set()
    for port in spec.inputs:
        value = getattr(state, port.name, None)
        # A port taking several connections holds an empty list when none has a value.
        empty = value is None or (isinstance(value, list) and not value)
        if not (port.required or port.name in viewed) or port.name in literals or not empty:
            continue
        sources = [edge["from"] for edge in edges if edge["to"] in (f"{name}.{port.name}", name)]
        if not sources:
            return f"input {port.name} is not connected, so it shows nothing"
        return f"input {port.name} waits for {', '.join(sources)}, which has no value yet"
    return None


def feeding(ops: DashboardOps, target: str) -> str | None:
    """The output port, as ``node.port``, connected to the input port ``target`` (``node.port``)."""
    return next(iter(feeding_all(ops, target)), None)


def feeding_all(ops: DashboardOps, target: str) -> list[str]:
    """Every output port, as ``node.port``, connected to the input port ``target``, in connection order."""
    return [edge["from"] for edge in _incoming(ops, target.split(".", maxsplit=1)[0]) if edge["to"] == target]


def _resolved(ops: DashboardOps, output: str) -> str:
    """``output`` (``node.port``) under its port's current name, e.g. a SQL node's former ``data`` as ``result``."""
    name, _, port = output.rpartition(".")
    try:
        spec = ops.editor.component_specs[component_of(ops, name)]
    except Exception:
        return output
    return f"{name}.{spec.resolve_name(port)}"


def reading(ops: DashboardOps, output: str) -> list[str]:
    """The nodes whose inputs read the output port ``output`` (``node.port``)."""
    output = _resolved(ops, output)
    edges = _outgoing(ops, output.split(".")[0])
    return list(dict.fromkeys(edge["to"].split(".")[0] for edge in edges if edge["from"] == output))


def source_of(ops: DashboardOps, ref: str) -> Any:
    """
    The output ``ref`` (``node.port``) as a SQL node's ``source`` input
    receives it: a SQL or metric node's result as its source plus the
    result as a table, a source as it is.
    """
    from lumen.flowdash.nodes import pipeline_source
    from lumen.pipeline import Pipeline

    value = output(ops, *ref.rsplit(".", 1))
    if not isinstance(value, Pipeline):
        return value
    try:
        return pipeline_source(value)
    except ValueError as exc:
        raise OperationError(str(exc)) from exc


def copied(ops: DashboardOps, name: str) -> bool:
    """
    Whether SQL or metric node ``name`` is a copy an edit made of an earlier
    node of the same chat or dashboard, which keeps its original's result
    table: the node's ``copied_from`` provenance points at the open asset,
    or an edit copied it in this run. It holds while the copy is pending,
    failed or unwired.
    """
    if component_of(ops, name) not in ("Lumen/sql", METRIC_ID):
        return False
    from panel_agents import current_run_id
    from panel_flowdash.agent.tools import open_model

    asset = getattr(open_model(ops), "asset_id", None)
    if asset:
        instance = next((iid for iid, n in ops.editor.node_names().items() if n == name), None)
        item = ops.editor.to_model().node(instance) if instance is not None else None
        if item is not None and (item.copied_from or {}).get("asset") == asset:
            return True
    entry = _COPIES.get(ops)
    return entry is not None and entry[0] == current_run_id() and name in entry[1].values()


def shadowed(ops: DashboardOps, name: str) -> bool:
    """
    Whether ``name`` is both a source the app provides and a copied SQL or
    metric node, so the bare name could mean either and reads neither.
    """
    return name in bound_sources(ops.editor) and name in nodes(ops) and copied(ops, name)


def host_aliases(ops: DashboardOps) -> dict[str, str]:
    """
    The name the agent reads each source the app provides under when a node
    has its ref, by ref: ``app:<ref>``, or ``app2:<ref>`` and so on when the
    app provides a source, or configures a source alias, under that name too.
    It depends only on the refs and configured aliases, including those of
    sources the session may not read, so an alias keeps naming one source
    wherever source nodes are placed and whoever reads it; ``host_shown``
    says which the agent may mention.
    """
    refs = bound_sources(ops.editor)
    taken = set(refs) | set(ops.editor.context.get(SOURCE_ALIASES_KEY) or {})
    aliases = {}
    for ref in sorted(refs):
        alias, n = f"app:{ref}", 1
        while alias in taken:
            n += 1
            alias = f"app{n}:{ref}"
        aliases[ref] = alias
        taken.add(alias)
    return aliases


def host_ref(ops: DashboardOps, name: str) -> str:
    """The ref of the app's source ``name`` is the alias of, or ``name`` itself."""
    return next((ref for ref, alias in host_aliases(ops).items() if alias == name), name)


def host_shown(ops: DashboardOps, ref: str) -> bool:
    """Whether the app's source ``ref`` is one the agent may read in this chat or dashboard, as ``app:<ref>``."""
    value = authorized_sources(ops.editor.context).get(ref)
    scope = scope_of(ops)
    return value is not None and not document_read(value) and (scope is None or scope.allows_source(value))


def shadow_refusal(ops: DashboardOps, name: str) -> str:
    """
    Why the copied node ``name`` that ``shadowed`` holds for cannot be
    passed as a source. The app's source of that name is mentioned only
    when the agent may read it.
    """
    label = component_of(ops, name)
    if host_shown(ops, name):
        return (
            f"{name!r} names both a source the app provides and a copied {label} node, so it is "
            f"ambiguous as a source; pass {host_aliases(ops)[name]!r} to read that source, or query a node reading the copy."
        )
    return f"{name!r} is a copied {label} node that cannot be passed as a source; query a node reading it instead."


def input_port(ops: DashboardOps, name: str) -> str | None:
    """
    The output a new SQL node reading node ``name`` connects to: an earlier
    SQL or metric node's ``result``. A name the app provides a source under
    names that source, unless a copied SQL or metric node has it, which is
    refused with ``OperationError``. None for a source node or a name that
    is no node; ``OperationError`` for any other node.
    """
    if name not in nodes(ops):
        return None
    if shadowed(ops, name):
        raise OperationError(shadow_refusal(ops, name))
    if name in bound_sources(ops.editor):
        return None
    component = component_of(ops, name)
    if component in ("Lumen/sql", METRIC_ID):
        return f"{name}.result"
    if component == "Lumen/source":
        return None
    raise OperationError(f"{name!r} is a {component} node; pass a source or an earlier SQL or metric node.")


# The output port that carries a Lumen pipeline, by component.
PIPELINE_PORTS = {
    "Lumen/table": "pipeline", "Lumen/filter": "filtered", "Lumen/sql": "result", "Lumen/metric": "result",
    "Lumen/aggregate": "result", "Lumen/sort": "result", "Lumen/select": "result", "Lumen/derive": "result",
    ANALYSIS_ID: "result",
}


def pipeline_port(ops: DashboardOps, name: str) -> str | None:
    """The port of node ``name`` that outputs a Lumen pipeline, if it has one."""
    return PIPELINE_PORTS.get(component_of(ops, name))


# FlowDash's built-in text components and the config field holding each one's text.
HEADING_ID, MARKDOWN_ID, DIVIDER_ID = "Text/Heading", "Text/Markdown", "Text/Divider"
TEXT_FIELDS = {HEADING_ID: "text", MARKDOWN_ID: "text", DIVIDER_ID: "label"}
# FlowDash's Embed and project node, feature-detected from the installed FlowDash.
EMBED_ID = "Data/EmbedAndProject"


class _Placed:
    """The nodes, edges and edits a tool applied so far, undone in reverse order when a later step fails."""

    def __init__(self, ops):
        self.ops = ops
        self.undo: list[Any] = []

    def node(self, component: str, config: dict[str, Any], name: str) -> str:
        self.ops.add_node(component, config, name=name)
        self.undo.append(lambda: self.ops.remove_node(name))
        return name

    def connect(self, source: str, target: str, transform: list[dict[str, Any]] | None = None) -> None:
        self.ops.connect(source, target, transform)
        self.undo.append(lambda: self.ops.disconnect(source, target))

    def rewire(self, source: str, target: str, new: str) -> None:
        self.ops.disconnect(source, target)
        self.undo.append(lambda: self.ops.connect(source, target))
        self.connect(new, target)

    def edit(
        self,
        name: str,
        port: str,
        sources: list[str],
        config: dict[str, Any],
        restore: dict[str, Any],
    ) -> str:
        """
        Rewire ``name.port`` to ``sources`` and apply ``config``, returning the edited
        node (``name``, or the copy ``ExplorationOps`` made of an earlier answer).
        Registers rollback before mutating so a failure mid-rewire, in ``set_config``,
        or in a later step removes any copies made or restores wiring before config.
        """
        before_nodes = set(nodes(self.ops))
        before_wired = feeding_all(self.ops, f"{name}.{port}")
        state: dict[str, Any] = {"target": name, "config_changed": False}

        def _undo() -> None:
            created = [n for n in nodes(self.ops) if n not in before_nodes]
            if created:
                for copy_name in reversed(created):
                    if copy_name not in nodes(self.ops):
                        continue
                    try:
                        copy_iid = self.ops.instance_id(copy_name)
                    except (OperationError, KeyError, AttributeError):
                        copy_iid = copy_name
                    self.ops.remove_node(copy_name)
                    for mapping in getattr(self.ops, "_copies", {}).values():
                        for orig, copy_id in list(mapping.items()):
                            if copy_id in (copy_name, copy_iid):
                                mapping.pop(orig, None)
                return
            target = state["target"]
            current = feeding_all(self.ops, f"{target}.{port}")
            if current != before_wired:
                for p in current:
                    self.ops.disconnect(p, f"{target}.{port}")
                for p in before_wired:
                    self.ops.connect(p, f"{target}.{port}")
            if state["config_changed"]:
                self.ops.set_config(target, restore)

        self.undo.append(_undo)
        current = feeding_all(self.ops, f"{name}.{port}")
        if current != sources:
            for p in current:
                self.ops.disconnect(p, f"{name}.{port}")
            for p in sources:
                self.ops.connect(p, f"{name}.{port}")
            state["target"] = edited(self.ops, name, before_nodes)
        self.ops.set_config(name, config)
        state["config_changed"] = True
        target = edited(self.ops, name, before_nodes)
        state["target"] = target
        return target

    def rollback(self) -> None:
        for step in reversed(self.undo):
            try:
                step()
            except (OperationError, KeyError, ValueError):
                pass
        self.undo.clear()


# The run of the operations' latest edit and the copies panel-flowdash's ``ExplorationOps``
# made of earlier answers' nodes in it, by the original's name, which later edits in the run reach.
_COPIES: weakref.WeakKeyDictionary[Any, tuple[str | None, dict[str, str]]] = weakref.WeakKeyDictionary()


def edited(ops: DashboardOps, name: str, before: Collection[str]) -> str:
    """
    The node an edit of node ``name`` changed: ``name``, or the copy of it
    the edit reached, as panel-flowdash's ``ExplorationOps`` copies an
    earlier answer's node to change it, once per run. A copy the edit
    placed is one of the nodes not in ``before``, named after the original
    with a number, e.g. ``totals_2``; a later edit in the same run by the
    original's name reaches that copy again.
    """
    from panel_agents import current_run_id

    run = current_run_id()
    if (entry := _COPIES.get(ops)) is None or entry[0] != run:
        entry = _COPIES[ops] = (run, {})
    copies = entry[1]
    base = re.escape(re.sub(r"_\d+$", "", name))
    copy = re.compile(base + r"_\d+")
    component = component_of(ops, name)
    placed = next(
        (n for n in nodes(ops) if n not in before and copy.fullmatch(n) and component_of(ops, n) == component), None,
    )
    if placed is not None:
        copies[name] = placed
        return placed
    earlier = copies.get(name)
    return earlier if earlier is not None and earlier in nodes(ops) else name


def node_sql(ops: Any, name: str) -> str | None:
    """
    The SQL of a SQL node, or the query a metric node compiles to: over its
    table by name for a structured metric, as a SQL node would write it.
    """
    config = config_of(ops, name)
    if "sql" in config:
        return config["sql"]
    try:
        pipeline = output(ops, name, "pipeline")
    except Exception:
        return None
    if not isinstance(pipeline, Pipeline):
        return None
    structured = any(isinstance(t, MetricAggregate) for t in pipeline.sql_transforms)
    dialect = None if pipeline.source.dialect == "any" else pipeline.source.dialect
    sql = table_sql(pipeline.table, dialect) if structured else pipeline.source.get_sql_expr(pipeline.table)
    for transform in pipeline.sql_transforms:
        sql = transform.apply(sql)
    return sql
