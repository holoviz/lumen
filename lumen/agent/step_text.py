"""
Lumen's tools in plain words for the "What I did" of a chat's answer, as
panel-flowdash describes its own: what each step did, what it touched and a
fragment for the answer's one-line summary. Steps that place a query carry
its SQL, which links the step to the SQL tab of the answer's card.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from panel_flowdash.agent import StepText, register_step_text

from ..data.sql import exploration_shape

TIMES = "\u00d7"

# Vega-Lite marks in words, for "Drew a line chart".
_MARKS = {
    "line": "a line chart",
    "trail": "a line chart",
    "bar": "a bar chart",
    "area": "an area chart",
    "point": "a scatter plot",
    "circle": "a scatter plot",
    "square": "a scatter plot",
    "arc": "a pie chart",
    "rect": "a heatmap",
    "boxplot": "a box plot",
    "errorbar": "an error bar chart",
    "tick": "a strip plot",
    "rule": "a chart",
    "text": "a chart",
    "geoshape": "a map",
}


def _name(value: Any, default: str) -> str:
    return str(value) if isinstance(value, (str, int, float)) and str(value) != "" else default


def _count(n: int, noun: str) -> str:
    return f"{n:,} {noun}{'' if n == 1 else 's'}"


def _shape(result: Any) -> tuple[str, str]:
    """The rows of a query's ``result`` and its rows and columns, e.g. ("13 rows", "13 rows × 3 columns")."""  # noqa: RUF002
    if not isinstance(result, str) or (shape := exploration_shape(result)) is None:
        return "", ""
    n_rows, n_cols, capped = shape
    rows = f"{'at least ' if capped else ''}{_count(n_rows, 'row')}"
    return rows, rows if n_cols is None else f"{rows} {TIMES} {_count(n_cols, 'column')}"


def _joined(names: Sequence[Any]) -> str:
    names = [str(name) for name in names]
    if len(names) < 3:
        return " and ".join(names)
    return ", ".join(names[:-1]) + f" and {names[-1]}"


def list_tables(args: Mapping[str, Any], _result: Any) -> StepText:
    if node := args.get("node"):
        return StepText(
            f"Looked at {node}", summary=f"looked at {node}", running=f"Looking at {node}",
            failed=f"Couldn't look at {node}",
        )
    return StepText(
        "Looked at the tables", _name(args.get("source"), ""), "looked at the tables",
        running="Looking at the tables", failed="Couldn't look at the tables",
    )


def find_tables(args: Mapping[str, Any], _result: Any) -> StepText:
    query = _name(args.get("query"), "")
    return StepText(
        "Searched the tables", query, "searched the tables",
        running="Searching the tables", failed="Couldn't search the tables",
    )


def suggest_joins(args: Mapping[str, Any], _result: Any) -> StepText:
    tables = [t for t in args.get("tables") or [] if isinstance(t, str)]
    detail = ", ".join(tables)
    return StepText(
        "Checked join suggestions", detail, "checked join suggestions",
        running="Checking join suggestions", failed="Couldn't check join suggestions",
    )


def match_values(args: Mapping[str, Any], _result: Any) -> StepText:
    column = _name(args.get("column"), "a column")
    where = f" in {args['table']}" if args.get("table") else ""
    detail = f"for {args['query']!r}" if args.get("query") else ""
    return StepText(
        f"Matched values of {column}{where}", detail, "matched values",
        running=f"Matching values of {column}", failed=f"Couldn't match values of {column}",
    )


def describe_table(args: Mapping[str, Any], _result: Any) -> StepText:
    table = _name(args.get("table"), "a table")
    columns = [c for c in args.get("columns") or [] if isinstance(c, str)]
    if not columns:
        title = f"Read {table}"
    elif len(columns) == 1:
        title = f"Read {columns[0]} of {table}"
    else:
        title = f"Read {len(columns)} columns of {table}"
    return StepText(
        title, ", ".join(columns) if len(columns) > 1 else "", f"looked at {table}", running=f"Reading {table}",
        failed=f"Couldn't read {table}",
    )


def distinct_values(args: Mapping[str, Any], _result: Any) -> StepText:
    column = _name(args.get("column"), "a column")
    where = f" in {args['table']}" if args.get("table") else ""
    detail = f"containing {args['like']!r}" if args.get("like") else ""
    return StepText(
        f"Looked up the values of {column}{where}", detail, "looked up values",
        running=f"Looking up the values of {column}", failed=f"Couldn't look up the values of {column}",
    )


def run_sql(args: Mapping[str, Any], result: Any) -> StepText:
    # A check of the agent's own: its query is on no card, so the step does not link to one.
    rows, _ = _shape(result)
    return StepText(
        "Ran a query to check the data", rows, "checked the data", running="Checking the data",
        failed="Couldn't check the data",
    )


def add_sql(args: Mapping[str, Any], result: Any) -> StepText:
    name = _name(args.get("name"), "")
    _, shape = _shape(result)
    detail = f"{name}: {shape}" if name and shape else name or shape
    sql = args.get("sql") if isinstance(args.get("sql"), str) else ""
    return StepText("Ran a query", detail, running="Running a query", sql=sql or "", failed="Couldn't run the query")


def _fields(spec: Any) -> tuple[str, str]:
    """The fields a chart's ``spec`` puts on y and x, of its first layer that has them."""
    layers = [spec, *(spec.get("layer") or [])] if isinstance(spec, dict) else []
    for layer in layers:
        encoding = layer.get("encoding") if isinstance(layer, dict) else None
        if not isinstance(encoding, dict):
            continue
        y, x = (
            (encoding.get(channel) or {}).get("field") if isinstance(encoding.get(channel), dict) else None
            for channel in ("y", "x")
        )
        if y or x:
            return str(y or ""), str(x or "")
    return "", ""


def _mark(spec: Any) -> str:
    if not isinstance(spec, dict):
        return "a chart"
    mark = spec.get("mark")
    if mark is None and isinstance(spec.get("layer"), list):
        marks = {_mark(layer) for layer in spec["layer"] if isinstance(layer, dict) and "mark" in layer}
        marks.discard("a chart")
        return marks.pop() if len(marks) == 1 else "a chart"
    if isinstance(mark, dict):
        mark = mark.get("type")
    return _MARKS.get(str(mark), "a chart")


def add_chart(args: Mapping[str, Any], _result: Any) -> StepText:
    spec = args.get("spec")
    y, x = _fields(spec)
    detail = f"{y} by {x}" if y and x else y or x or _name(args.get("name"), "")
    return StepText(
        f"Drew {_mark(spec)}", detail, "drew a chart", running="Drawing a chart", failed=f"Couldn't draw {_mark(spec)}",
    )


def add_table(args: Mapping[str, Any], _result: Any) -> StepText:
    return StepText(
        "Showed a table", f"of {args['data']}" if args.get("data") else "", "showed a table",
        running="Making a table", failed="Couldn't make the table",
    )


def add_map(args: Mapping[str, Any], _result: Any) -> StepText:
    return StepText(
        "Drew a map", f"of {args['data']}" if args.get("data") else "", "drew a map", running="Drawing a map",
        failed="Couldn't draw the map",
    )


def add_grid(args: Mapping[str, Any], _result: Any) -> StepText:
    variable = args.get("variable")
    return StepText(
        "Drew a grid", f"of {variable}" if variable else (f"of {args['data']}" if args.get("data") else ""),
        "drew a grid", running="Drawing a grid", failed="Couldn't draw the grid",
    )


def add_row_map(args: Mapping[str, Any], _result: Any) -> StepText:
    return StepText(
        "Mapped rows", f"of {args['data']}" if args.get("data") else "", "mapped rows", running="Mapping rows",
        failed="Couldn't map the rows",
    )


def add_text(args: Mapping[str, Any], _result: Any) -> StepText:
    kind = args.get("kind")
    if kind == "divider":
        return StepText("Added a divider", running="Adding a divider", failed="Couldn't add a divider")
    what = "a heading" if kind == "heading" else "a note"
    return StepText(
        f"Wrote {what}", _name(args.get("text"), "")[:60], f"wrote {what}", running=f"Writing {what}",
        failed=f"Couldn't write {what}",
    )


def update_chart(args: Mapping[str, Any], _result: Any) -> StepText:
    name = _name(args.get("name"), "the chart")
    return StepText(
        f"Changed {name}", summary="changed the chart", running=f"Changing {name}", failed=f"Couldn't change {name}",
    )


def add_metric(args: Mapping[str, Any], _result: Any) -> StepText:
    metric = _name(args.get("metric"), "a metric")
    dimensions = [d for d in args.get("dimensions") or [] if isinstance(d, str)]
    detail = f"by {_joined(dimensions)}" if dimensions else ""
    return StepText(
        f"Used the metric {metric}", detail, "used a metric", running=f"Reading the metric {metric}",
        failed=f"Couldn't read the metric {metric}",
    )


def add_analysis(args: Mapping[str, Any], _result: Any) -> StepText:
    analysis = _name(args.get("analysis"), "an analysis")
    detail = f"on {args['data']}" if args.get("data") else ""
    return StepText(f"Ran {analysis}", detail, "ran an analysis", running=f"Running {analysis}", failed=f"Couldn't run {analysis}")


def add_kpi(args: Mapping[str, Any], _result: Any) -> StepText:
    node_id = args.get("node_id") or args.get("name")
    label = _name(args.get("label"), "") or _name(args.get("column"), "") or _name(node_id, "")
    return StepText(
        f"Added the KPI {label}" if label else "Added a KPI", summary="added a KPI", running="Adding a KPI",
        failed=f"Couldn't add the KPI {label}" if label else "Couldn't add a KPI",
    )


def add_filter_control(args: Mapping[str, Any], _result: Any) -> StepText:
    if chart := args.get("chart"):
        return StepText(
            f"Made {chart} filter by clicking", summary="added a filter", failed=f"Couldn't make {chart} filter by clicking",
        )
    column = _name(args.get("label"), "") or _name(args.get("column"), "a column")
    return StepText(
        f"Added a filter on {column}", summary="added a filter", running="Adding a filter",
        failed=f"Couldn't add a filter on {column}",
    )


def check_data(args: Mapping[str, Any], _result: Any) -> StepText:
    node = _name(args.get("node"), "the data")
    return StepText(
        f"Checked {node} for problems", summary="checked the data", running="Checking the data",
        failed=f"Couldn't check {node} for problems",
    )


DOCUMENT_STEPS = {
    "list_documents": StepText(
        "Listed the documents", running="Listing documents", summary="listed the documents",
        failed="Couldn't list the documents",
    ),
    "search_documents": StepText(
        "Searched the documents", running="Searching documents", summary="searched the documents",
        failed="Couldn't search the documents",
    ),
    "read_passage": StepText(
        "Read a passage", running="Reading a passage", summary="read a passage", failed="Couldn't read a passage",
    ),
    "compare_documents": StepText(
        "Compared documents", running="Comparing documents", summary="compared documents", failed="Couldn't compare documents",
    ),
    "quote_passage": StepText(
        "Checked a quote", running="Checking a quote", summary="checked a quote", failed="Couldn't check a quote",
    ),
    "list_document_tables": StepText(
        "Listed document tables", running="Listing document tables", summary="listed document tables",
        failed="Couldn't list document tables",
    ),
    "preview_document_table": StepText(
        "Previewed a document table", running="Previewing a document table", summary="previewed a document table",
        failed="Couldn't preview a document table",
    ),
    "quote_document_cell": StepText(
        "Quoted a table cell", running="Quoting a table cell", summary="quoted a table cell",
        failed="Couldn't quote a table cell",
    ),
}

STEP_TEXT = {
    **DOCUMENT_STEPS,
    "list_tables": list_tables,
    "find_tables": find_tables,
    "suggest_joins": suggest_joins,
    "describe_table": describe_table,
    "distinct_values": distinct_values,
    "match_values": match_values,
    "run_sql": run_sql,
    "check_data": check_data,
    "add_sql": add_sql,
    "add_metric": add_metric,
    "add_analysis": add_analysis,
    "add_chart": add_chart,
    "add_table": add_table,
    "add_map": add_map,
    "add_grid": add_grid,
    "add_row_map": add_row_map,
    "add_text": add_text,
    "update_chart": update_chart,
    "add_kpi": add_kpi,
    "add_filter_control": add_filter_control,
}


def register() -> None:
    """Describe Lumen's tools in the "What I did" of a chat's answers."""
    register_step_text(STEP_TEXT)
