"""The steps of Lumen's tools as the assistant's chat names them, as FlowDash names its own."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any


def _quoted(value: Any, default: str) -> str:
    return str(value) if value not in (None, "") else default


def _node(args: dict) -> str:
    return _quoted(args.get("name"), "a node")


TOOL_LABELS: dict[str, str | Callable[[dict], str]] = {
    "list_tables": lambda a: f"Look at {a['node']}" if a.get("node") else "Look at the tables",
    "describe_table": lambda a: f"Describe {_quoted(a.get('table'), 'a table')}",
    "distinct_values": lambda a: (
        f"Look up the values of {_quoted(a.get('column'), 'a column')}"
        + (f" in {a['table']}" if a.get("table") else "")
    ),
    "run_sql": "Check the data with a query",
    "add_sql": lambda a: f"Query {_node(a)}",
    "add_metric": lambda a: f"Add {_node(a)} from " + (f"the metric {a['metric']}" if a.get("metric") else "a metric"),
    "add_analysis": lambda a: f"Run {_quoted(a.get('analysis'), 'an analysis')} as {_node(a)}",
    "add_chart": lambda a: f"Chart {_node(a)}",
    "add_table": lambda a: f"Show the table {_node(a)}",
    "add_map": lambda a: f"Map {_node(a)}",
    "add_text": lambda a: f"Write {_node(a)}",
    "update_chart": lambda a: f"Change the chart {_node(a)}",
    "add_kpi": lambda a: f"Add the KPI {_quoted(a.get('label'), _node(a))}",
    "add_filter_control": lambda a: f"Add a filter on {_quoted(a.get('label') or a.get('column'), 'a column')}",
}


def register_tool_labels():
    """
    Name Lumen's tools in the assistant's steps, with panel-flowdash's
    ``register_tool_labels`` where it has one, else in its ``TOOL_LABELS``.
    """
    try:
        from panel_flowdash.agent import register_tool_labels as register
    except ImportError:
        try:
            from panel_flowdash.agent.chrome import TOOL_LABELS as labels
        except ImportError:
            return
        labels.update(TOOL_LABELS)
        return
    register(TOOL_LABELS)
