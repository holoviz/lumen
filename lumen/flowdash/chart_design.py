"""
What Lumen adds to FlowDash's chart design: the agent's notes on a chart's
data and the capping of bars FlowDash does not fold. FlowDash draws the
chart (tooltips, number formats, years and months, a bar of ``OTHER`` for
a sum or count); ``capped_bars`` in ``lumen.flowdash.views`` runs after
it, for a mean or other measure that does not add up.
"""
from __future__ import annotations

import copy
import re

from typing import Any

import pandas as pd

from panel_flowdash.views.chart_design import has_title

from .defaults import TOP_CATEGORIES, field_column

# The label of the bar summing the categories a bar chart leaves out.
OTHER = "Other"

# More colours than this are hard to tell apart in a legend.
MAX_COLORS = 10

_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}(:\d{2}(\.\d+)?)?)?")


def _views(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """The views of a single or layered chart that encode fields; none for a concat, facet or repeat."""
    if any(key in spec for key in ("concat", "hconcat", "vconcat", "facet", "repeat")):
        return []
    views = [spec] if "mark" in spec else []
    views += [layer for layer in spec.get("layer") or [] if isinstance(layer, dict) and "mark" in layer]
    return views


def _mark(view: dict[str, Any]) -> str | None:
    mark = view.get("mark")
    mark = mark.get("type") if isinstance(mark, dict) else mark
    return mark if isinstance(mark, str) else None


def _channel(view: dict[str, Any], name: str, spec: dict[str, Any]) -> dict[str, Any] | None:
    """The channel ``name`` of ``view``, or of the layered spec's shared encoding."""
    for encoding in (view.get("encoding"), spec.get("encoding") if view is not spec else None):
        if isinstance(encoding, dict) and isinstance(encoding.get(name), dict):
            return encoding[name]
    return None


def _field(channel: dict[str, Any] | None) -> str | None:
    if not isinstance(channel, dict) or not isinstance(channel.get("field"), str):
        return None
    return field_column(channel["field"])


def _column(rows: Any, field: str | None) -> pd.Series | None:
    if field is None or not isinstance(rows, pd.DataFrame) or field not in rows.columns:
        return None
    column = rows[field]
    return column if isinstance(column, pd.Series) else None


def is_date(column: pd.Series | None) -> bool:
    """Whether a column holds dates or times, as datetimes or ISO text."""
    if column is None:
        return False
    if pd.api.types.is_datetime64_any_dtype(column):
        return True
    if pd.api.types.is_numeric_dtype(column) or pd.api.types.is_bool_dtype(column):
        return False
    values = column.dropna()
    if values.empty:
        return False
    head = values.head(50)
    return bool(head.map(lambda v: hasattr(v, "year") and hasattr(v, "month")).all()) or bool(
        head.astype(str).str.strip().map(lambda v: bool(_ISO_DATE.fullmatch(v))).all()
    )


def _is_category(channel: dict[str, Any] | None, column: pd.Series | None) -> bool:
    if channel is None or channel.get("type") not in ("nominal", "ordinal") or column is None:
        return False
    return not (pd.api.types.is_numeric_dtype(column) or is_date(column))


# Vega-Lite aggregates a bar chart's measure can use, as pandas names them.
_AGGREGATES = {
    "sum": "sum", "count": "count", "valid": "count", "mean": "mean", "average": "mean", "median": "median",
    "min": "min", "max": "max", "distinct": "nunique", "stdev": "std", "variance": "var",
}


def _encoding(spec: dict[str, Any], view: dict[str, Any]) -> dict[str, Any]:
    """The channels of ``view``, a layer of ``spec`` or ``spec`` itself, over those ``spec`` shares with its layers."""
    if view is spec:
        return view.get("encoding") or {}
    return {**(spec.get("encoding") or {}), **(view.get("encoding") or {})}


def _bars(spec: dict[str, Any], rows: Any) -> tuple[str, dict[str, Any], dict[str, Any]] | None:
    """
    The category, its channel and the measure's channel of a bar chart with
    one category and one measure, which can be cut to its first bars; None
    for any other chart.
    """
    views = _views(spec)
    if len(views) != 1 or spec.get("params") or views[0].get("params") or spec.get("transform") \
            or views[0].get("transform") or _mark(views[0]) != "bar":
        return None
    encoding = _encoding(spec, views[0])
    x, y = encoding.get("x"), encoding.get("y")
    for category, measure in ((x, y), (y, x)):
        field = _field(category)
        if not (isinstance(measure, dict) and measure.get("type") == "quantitative") \
                or not _is_category(category, _column(rows, field)):
            continue
        aggregate = measure.get("aggregate")
        if (aggregate is not None and aggregate not in _AGGREGATES) or (aggregate != "count" and _field(measure) is None):
            return None
        fields = {_field(channel) for channel in encoding.values() if isinstance(channel, dict)} - {None}
        if not fields <= {field, _field(measure)} or category.get("bin") or category.get("timeUnit"):
            return None
        return field, category, measure
    return None


def _folds(measure: dict[str, Any]) -> bool:
    """Whether FlowDash folds the bars left out of this measure's chart into one bar of ``OTHER``: a count or a sum."""
    return measure.get("aggregate") in (None, "count", "sum")


def _totals(rows: Any, field: str, measure: dict[str, Any]) -> pd.Series:
    """The measure of each category as the chart draws it; rows of a bar with no aggregate stack, so they sum."""
    values = rows[field]
    aggregate = measure.get("aggregate")
    if aggregate == "count":
        return values.value_counts(dropna=True)
    numbers = pd.to_numeric(rows[_field(measure)], errors="coerce")
    return numbers.groupby(values, dropna=True).agg(_AGGREGATES.get(aggregate, "sum"))


def _by_measure(sort: Any, measure: str) -> bool | None:
    """Whether ``sort`` orders the bars by the measure descending, ascending (False), or not by the measure (None)."""
    order = sort.get("order") if isinstance(sort, dict) else None
    if (isinstance(sort, str) and sort.lstrip("-") in ("x", "y")) or (isinstance(sort, dict) and sort.get("field") in (None, measure)):
        return (isinstance(sort, str) and sort.startswith("-")) or order == "descending"
    return None


def _ordered(sort: Any, totals: pd.Series, measure: str) -> list[Any]:
    """The categories in the order ``sort`` asks for, by their totals or by name."""
    names = list(totals.index)
    if (descending := _by_measure(sort, measure)) is not None:
        return list(totals.sort_values(ascending=not descending, kind="stable").index)
    if isinstance(sort, list):
        # An explicit order, the categories it leaves out after it by name as Vega-Lite draws them.
        listed = [name for name in dict.fromkeys(sort) if name in totals.index]
        return listed + sorted((name for name in names if name not in listed), key=str)
    if sort == "descending":
        return sorted(names, key=str, reverse=True)
    return sorted(names, key=str)


def _keeps_sort_order(sort: Any, measure: str) -> bool:
    """Whether a chart that cannot fold its extra bars keeps the first of its ``sort``: one on the measure or an explicit list."""
    return isinstance(sort, list) or _by_measure(sort, measure) is not None


def _first(sort: Any, totals: pd.Series, measure: str, limit: int) -> list[Any]:
    """
    The ``limit`` bars a chart that cannot fold the rest keeps: the first by
    a sort on the measure or an explicit order, otherwise those furthest
    from zero.
    """
    if _keeps_sort_order(sort, measure):
        return _ordered(sort, totals, measure)[:limit]
    return list(totals.abs().sort_values(ascending=False, kind="stable").index[:limit])


def not_shown(count: int) -> str:
    """The caption of a bar chart that leaves ``count`` bars out."""
    return f"{count} more not shown"


def _captioned(spec: dict[str, Any], caption: str) -> None:
    """
    Puts ``caption`` under the title of ``spec``, after any subtitle it has;
    a chart with no title, whose subtitle Vega would not draw, gets it as one.
    """
    title = spec.get("title")
    title = dict(title) if isinstance(title, dict) else {"text": title}
    if not has_title(spec):
        spec["title"] = {**title, "text": caption, "fontWeight": "normal"}
        return
    subtitle = title.get("subtitle")
    lines = subtitle if isinstance(subtitle, list) else [subtitle] if isinstance(subtitle, str) and subtitle else []
    title["subtitle"] = [*lines, caption] if lines else caption
    spec["title"] = title


def may_cap_bars(spec: dict[str, Any]) -> bool:
    """
    Whether ``top_categories`` may cut the bars of ``spec``: bars of a
    measure that does not add up, e.g. a mean, which FlowDash does not fold;
    a cheap check before reading any rows.
    """
    for view in _views(spec):
        if _mark(view) != "bar":
            continue
        encoding = _encoding(spec, view)
        for channel in (encoding.get("x"), encoding.get("y")):
            if isinstance(channel, dict) and channel.get("type") == "quantitative" and not _folds(channel):
                return True
    return False


def top_categories(spec: dict[str, Any], rows: Any, limit: int = TOP_CATEGORIES) -> tuple[dict[str, Any], Any]:
    """
    ``spec`` and ``rows`` of a bar chart of a measure that does not add up,
    e.g. a mean, drawing at most ``limit`` bars: the first ``limit`` (see
    ``_first``), saying how many more are not shown under its title. Any
    other chart, one FlowDash folds into a bar of ``OTHER``, or one with
    fewer categories, comes back as it is.
    """
    bars = _bars(spec, rows)
    if bars is None or _folds(bars[2]):
        return spec, rows
    field, category, measure = bars
    values = rows[field]
    if values.nunique(dropna=True) <= limit:
        return spec, rows
    totals = _totals(rows, field, measure)
    kept = _first(category.get("sort"), totals, _field(measure) or "", limit)
    spec = copy.deepcopy(spec)
    _captioned(spec, not_shown(len(totals) - len(kept)))
    return spec, rows[values.isin(kept) | values.isna()]


def bars_drawn(spec: dict[str, Any], rows: Any) -> int | None:
    """How many bars a bar chart of one category and one measure draws of ``rows``; None for another chart."""
    if not isinstance(spec, dict) or not isinstance(rows, pd.DataFrame) or (bars := _bars(spec, rows)) is None:
        return None
    if _folds(bars[2]):
        return min(int(rows[bars[0]].nunique(dropna=True)), TOP_CATEGORIES)
    return int(top_categories(spec, rows)[1][bars[0]].nunique(dropna=True))


def _kept_as(bars: tuple[str, dict[str, Any], dict[str, Any]]) -> str:
    """Which bars a chart that cannot fold the rest keeps, as ``chart_notes`` names them."""
    if not _keeps_sort_order(bars[1].get("sort"), _field(bars[2]) or ""):
        return f"{TOP_CATEGORIES} furthest from zero"
    return f"first {TOP_CATEGORIES} in its sort order"


def chart_notes(spec: dict[str, Any], rows: Any) -> list[str]:
    """What the agent is told about a chart of ``rows``: categories too many to read, and dates typed as numbers."""
    if not isinstance(spec, dict) or not isinstance(rows, pd.DataFrame):
        return []
    notes = []
    bars = _bars(spec, rows)
    for view in _views(spec):
        mark = _mark(view)
        for name in ("x", "y", "color"):
            channel = _channel(view, name, spec)
            field = _field(channel)
            column = _column(rows, field)
            if column is None:
                continue
            if channel.get("type") == "quantitative" and not channel.get("aggregate") and is_date(column):
                notes.append(f"{field!r} holds dates but {name} types it quantitative; type it temporal.")
            if not _is_category(channel, column):
                continue
            count = column.nunique(dropna=True)
            if name == "color" and count > MAX_COLORS:
                notes.append(
                    f"{field!r} has {count} values, too many colours to tell apart; colour only the few largest, "
                    f"e.g. rank them in the SQL and group the rest as '{OTHER}', or drop the colour."
                )
            elif name in ("x", "y") and mark == "bar" and count > TOP_CATEGORIES:
                if bars is not None and bars[0] == field and not _folds(bars[2]):
                    notes.append(
                        f"{field!r} has {count} values, so the chart draws the {_kept_as(bars)} and says "
                        f"'{not_shown(count - TOP_CATEGORIES)}': its values don't add up to one '{OTHER}' bar. To show "
                        "another cut, rank and LIMIT the SQL and say so in the title, or draw points (a dot plot)."
                    )
                elif bars is not None and bars[0] == field:
                    notes.append(
                        f"{field!r} has {count} values, so the chart draws the {TOP_CATEGORIES - 1} largest and one "
                        f"'{OTHER}' bar summing the other {count - TOP_CATEGORIES + 1}. To show another cut, e.g. a "
                        "top 10, rank and LIMIT the SQL and say so in the title."
                    )
                else:
                    notes.append(
                        f"{field!r} has {count} values, more bars than can be read; rank and LIMIT the SQL to at most "
                        f"{TOP_CATEGORIES}, e.g. a top 10 said in the title."
                    )
    return list(dict.fromkeys(notes))
