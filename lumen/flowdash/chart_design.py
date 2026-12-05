"""
Chart design defaults for Lumen's Vega-Lite view, done in code so the
agent's prompt and the spec a user edits stay short.

``drawn`` is applied each time a chart is drawn and leaves the stored spec
as it is: tooltips, number formats, years and months, and the largest
categories with an "Other" bar, or the first ones and a caption, when a bar
chart has too many.
``derived_title`` is the title a chart without one is given when it is
placed, and ``chart_notes`` what the agent is told about a chart's data.
"""
from __future__ import annotations

import copy
import re

from typing import Any

import pandas as pd

from .defaults import (
    TOP_CATEGORIES, YEARS, field_column, vega_field,
)

# The label of the bar summing the categories a bar chart leaves out.
OTHER = "Other"

# More colours than this are hard to tell apart in a legend.
MAX_COLORS = 10

# Marks drawn as a band per value, where a year is a category rather than a point in time.
_DISCRETE_MARKS = ("bar", "rect", "boxplot", "tick")

# Marks a tooltip adds nothing to.
_NO_TOOLTIP = ("text", "rule")

# The default format of numbers on axes, in tooltips and in text marks: thousands
# separators, no scientific notation and no trailing zeros.
NUMBER_FORMAT = ",.2~f"

_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
_MONTH_NAMES = {
    name.lower(): index for index, names in enumerate(zip(
        _MONTHS, ["January", "February", "March", "April", "May", "June", "July", "August",
                  "September", "October", "November", "December"], strict=True,
    )) for name in names
}
_MONTH_LABELS = f"{_MONTHS}[datum.value - 1]".replace("'", '"')

# Words of a field name written in capitals in a title.
_UPPER = {"id", "mw", "gw", "kw", "mwh", "gwh", "kwh", "tw", "twh", "usd", "eur", "gbp", "co2", "gdp", "us", "uk", "eu"}

_SEPARATORS = re.compile(r"[_\s]+")

_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}(:\d{2}(\.\d+)?)?)?")


def _views(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """The views of a single or layered chart that encode fields; none for a concat, facet or repeat."""
    if any(key in spec for key in ("concat", "hconcat", "vconcat", "facet", "repeat")):
        return []
    views = [spec] if "mark" in spec else []
    views += [layer for layer in spec.get("layer") or [] if isinstance(layer, dict) and "mark" in layer]
    return views


def _channels(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Every channel of a spec and its layers, the entries of a tooltip list included."""
    channels = []
    for owner in [spec, *(layer for layer in spec.get("layer") or [] if isinstance(layer, dict))]:
        encoding = owner.get("encoding")
        for value in (encoding.values() if isinstance(encoding, dict) else []):
            channels += [channel for channel in (value if isinstance(value, list) else [value]) if isinstance(channel, dict)]
    return channels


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


def _year_name(name: str) -> bool:
    lowered = name.lower()
    return lowered in ("year", "yr") or lowered.endswith(("_year", "_yr", " year")) or lowered.startswith("year_")


def is_year(name: str, column: pd.Series | None) -> bool:
    """Whether a column named ``name`` holds years as whole numbers, e.g. ``p_year``."""
    if not _year_name(name) or column is None or not pd.api.types.is_numeric_dtype(column) \
            or pd.api.types.is_bool_dtype(column):
        return False
    values = column.dropna()
    return values.empty or bool(((values % 1 == 0) & values.between(*YEARS)).all())


def _month_name(name: str) -> bool:
    lowered = name.lower()
    return lowered in ("month", "mon", "month_num", "month_number") or lowered.endswith("_month")


def is_month_number(name: str, column: pd.Series | None) -> bool:
    """Whether a column named ``name`` holds months as the numbers 1 to 12."""
    if not _month_name(name) or column is None or not pd.api.types.is_numeric_dtype(column) \
            or pd.api.types.is_bool_dtype(column):
        return False
    values = column.dropna()
    return not values.empty and bool(((values % 1 == 0) & values.between(1, 12)).all())


def is_month_text(column: pd.Series | None) -> bool:
    """Whether a column holds month names, e.g. ``Jan`` or ``February``."""
    if column is None or pd.api.types.is_numeric_dtype(column):
        return False
    values = column.dropna().astype(str).str.strip().str.lower()
    return not values.empty and bool(values.isin(list(_MONTH_NAMES)).all())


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


def humanize(field: str) -> str:
    """A field name as words for a title, e.g. ``capacity_mw`` as ``capacity MW``."""
    words = [word for word in _SEPARATORS.split(field_column(field)) if word]
    return " ".join(word.upper() if word.lower() in _UPPER else word for word in words) or field


def _label(channel: dict[str, Any] | None) -> str | None:
    if not isinstance(channel, dict):
        return None
    title = channel.get("title")
    if isinstance(title, str) and title.strip():
        return title.strip()
    if channel.get("aggregate") == "count" and not channel.get("field"):
        return "count"
    field = _field(channel)
    return humanize(field) if field else None


def _capitalized(text: str) -> str:
    return text[:1].upper() + text[1:]


def derived_title(spec: dict[str, Any]) -> str | None:
    """
    A title for a chart that has none, from the fields it shows: the measure
    by the category or time it is plotted over, e.g. "Capacity MW by state",
    a histogram's "Distribution of magnitude", a scatter's "Price vs size".
    None for a spec with no single view to read it from.
    """
    views = _views(spec)
    if not views:
        return None
    view = views[0]
    x, y = _channel(view, "x", spec), _channel(view, "y", spec)
    color = _channel(view, "color", spec)
    if _mark(view) == "arc":
        measure, by = _label(_channel(view, "theta", spec)), _label(color)
    elif x is not None and x.get("bin") and y is not None and y.get("aggregate") == "count":
        return _capitalized(f"distribution of {_label(x)}") if _label(x) else None
    elif _mark(view) in ("point", "circle", "square") and (x or {}).get("type") == "quantitative" \
            and (y or {}).get("type") == "quantitative" and not (x or {}).get("aggregate") \
            and not (y or {}).get("aggregate") and not _year_name(_field(x) or ""):
        if _label(x) and _label(y):
            return _capitalized(f"{_label(y)} vs {_label(x)}")
        return None
    elif (x or {}).get("type") == "quantitative" and not _year_name(_field(x) or "") and (
            (y or {}).get("type") != "quantitative" or _year_name(_field(y) or "")):
        measure, by = _label(x), _label(y)
    else:
        measure, by = _label(y), _label(x)
    if not measure:
        return None
    title = f"{measure} by {by}" if by and by != measure else measure
    split = _label(color) if _mark(view) != "arc" else None
    if split and split not in (measure, by):
        title += f" and {split}"
    return _capitalized(title)


def has_title(spec: dict[str, Any]) -> bool:
    title = spec.get("title")
    if isinstance(title, dict):
        title = title.get("text")
    if isinstance(title, list):
        title = " ".join(str(part) for part in title)
    return isinstance(title, str) and bool(title.strip())


def _with_tooltip(view: dict[str, Any], spec: dict[str, Any]) -> None:
    mark = view.get("mark")
    name = _mark(view)
    if name is None or name in _NO_TOOLTIP or (isinstance(mark, dict) and "tooltip" in mark):
        return
    encoding = view.get("encoding") if isinstance(view.get("encoding"), dict) else {}
    shared = spec.get("encoding") if isinstance(spec.get("encoding"), dict) else {}
    if "tooltip" in encoding or "tooltip" in shared:
        return
    view["mark"] = {**mark, "tooltip": True} if isinstance(mark, dict) else {"type": name, "tooltip": True}


def _quantities(spec: dict[str, Any], rows: Any) -> list[pd.Series]:
    columns = []
    for channel in (_channels(spec) if _views(spec) else []):
        if channel.get("type") == "quantitative":
            column = _column(rows, _field(channel))
            if column is not None and pd.api.types.is_numeric_dtype(column) \
                    and not pd.api.types.is_bool_dtype(column):
                columns.append(column)
    return columns


def _number_format(spec: dict[str, Any], rows: Any) -> None:
    """Thousands separators and at most two decimals, unless the chart's numbers are all small fractions."""
    config = spec.get("config", {})
    if not isinstance(config, dict) or "numberFormat" in config:
        return
    if any(not column.dropna().empty and column.abs().max() >= 1 for column in _quantities(spec, rows)):
        spec["config"] = {**config, "numberFormat": NUMBER_FORMAT}


def _formatted_year(channel: dict[str, Any]) -> None:
    if "axis" not in channel:
        channel["axis"] = {"format": "d"}
    elif isinstance(channel["axis"], dict) and "format" not in channel["axis"]:
        channel["axis"] = {**channel["axis"], "format": "d"}


def _years(spec: dict[str, Any], rows: Any) -> None:
    """
    Draw a year column as years: a category on bars, a date on lines and
    points, so its ticks read 2020 and never 2,020. A year is drawn as a
    date only where nothing else reads the field, since the date replaces
    the number in the data: no transform, selection or other channel. A
    year a selection reads, one with a scale of its own or one drawn both
    ways in layers keeps it a number, only formatted.
    """
    years: dict[int, tuple[dict[str, Any], str, bool]] = {}
    for view in _views(spec):
        discrete = _mark(view) in _DISCRETE_MARKS
        for name in ("x", "y"):
            channel = _channel(view, name, spec)
            field = _field(channel)
            if field is None or channel.get("type") != "quantitative" or channel.get("timeUnit") \
                    or channel.get("aggregate") or channel.get("bin") or not is_year(field, _column(rows, field)):
                continue
            seen = years.get(id(channel))
            years[id(channel)] = (channel, field, discrete or (seen is not None and seen[2]))
    if not years:
        return
    selects = bool(spec.get("params")) or any(view.get("params") for view in _views(spec))
    transforms = bool(spec.get("transform")) or any(view.get("transform") for view in _views(spec))
    readers: dict[str, list[dict[str, Any]]] = {}
    for channel in _channels(spec):
        if isinstance(channel.get("field"), str):
            readers.setdefault(field_column(channel["field"]), []).append(channel)
    by_field: dict[str, list[tuple[dict[str, Any], bool]]] = {}
    for channel, field, discrete in years.values():
        by_field.setdefault(field, []).append((channel, discrete))
    converted: set[str] = set()
    for field, channels in by_field.items():
        if selects or any("scale" in channel for channel, _ in channels):
            mode = "number"
        elif all(discrete for _, discrete in channels):
            mode = "ordinal"
        elif not transforms and not any(discrete for _, discrete in channels) \
                and all(id(other) in years for other in readers[field]):
            mode = "temporal"
        else:
            mode = "number"
        for channel, _ in channels:
            if mode == "ordinal":
                channel["type"] = "ordinal"
            elif mode == "temporal":
                channel.update(type="temporal", timeUnit="year")
                converted.add(field)
            else:
                _formatted_year(channel)
    if converted:
        dates = [{"calculate": f"datetime(datum[{field!r}], 0, 1)".replace("'", '"'), "as": vega_field(field)}
                 for field in sorted(converted)]
        spec["transform"] = dates


def _months(spec: dict[str, Any], rows: Any) -> None:
    """Months as the numbers 1 to 12 drawn as Jan to Dec, and month names sorted in calendar order."""
    # An interval selection or a scale of its own needs the numbers to stay quantitative.
    selects = bool(spec.get("params")) or any(view.get("params") for view in _views(spec))
    for view in _views(spec):
        for name in ("x", "y", "color", "column", "row"):
            channel = _channel(view, name, spec)
            field = _field(channel)
            if field is None or channel.get("timeUnit") or channel.get("aggregate"):
                continue
            column = _column(rows, field)
            if channel.get("type") in ("quantitative", "ordinal") and is_month_number(field, column) \
                    and not (channel.get("type") == "quantitative" and (selects or "scale" in channel)):
                channel["type"] = "ordinal"
                if name in ("x", "y") and "axis" not in channel:
                    channel["axis"] = {"labelExpr": _MONTH_LABELS}
                elif name in ("x", "y") and isinstance(channel["axis"], dict) and "labelExpr" not in channel["axis"]:
                    channel["axis"] = {**channel["axis"], "labelExpr": _MONTH_LABELS}
            elif channel.get("type") in ("nominal", "ordinal") and "sort" not in channel and is_month_text(column):
                present = column.dropna().astype(str).unique()
                channel["sort"] = sorted(present, key=lambda value: _MONTH_NAMES[value.strip().lower()])


def _dates(spec: dict[str, Any], rows: Any) -> None:
    """A date column typed as a number is drawn on a time axis instead of as nothing."""
    for view in _views(spec):
        for name in ("x", "y"):
            channel = _channel(view, name, spec)
            field = _field(channel)
            if field is not None and channel.get("type") == "quantitative" and not channel.get("aggregate") \
                    and is_date(_column(rows, field)):
                channel["type"] = "temporal"


# Vega-Lite aggregates a bar chart's measure can use, as pandas names them.
_AGGREGATES = {
    "sum": "sum", "count": "count", "valid": "count", "mean": "mean", "average": "mean", "median": "median",
    "min": "min", "max": "max", "distinct": "nunique", "stdev": "std", "variance": "var",
}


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
    view = views[0]
    encoding = {**(spec.get("encoding") or {}), **(view.get("encoding") or {})} if view is not spec \
        else (view.get("encoding") or {})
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


def _folds(measure: dict[str, Any], rows: Any) -> bool:
    """
    Whether the bars left out of a bar chart add up to one bar of ``OTHER``:
    a count, or a sum of values none of which is negative. An average, a
    minimum or a sum of negative values has no such total.
    """
    aggregate = measure.get("aggregate")
    if aggregate in ("count", "valid"):
        return True
    if aggregate not in (None, "sum"):
        return False
    values = pd.to_numeric(rows[_field(measure)], errors="coerce")
    return not bool((values < 0).any())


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


def top_categories(spec: dict[str, Any], rows: Any, limit: int = TOP_CATEGORIES) -> tuple[dict[str, Any], Any]:
    """
    ``spec`` and ``rows`` of a bar chart drawing at most ``limit`` bars. With
    more categories, a count or a sum of non-negative values draws the
    ``limit - 1`` largest and one bar of ``OTHER`` for the rest, placed last;
    any other measure draws the first ``limit`` (see ``_first``) and says how
    many more are not shown under its title. Any other chart, or one with
    fewer categories, comes back as it is.
    """
    bars = _bars(spec, rows)
    if bars is None:
        return spec, rows
    field, category, measure = bars
    values = rows[field]
    if values.nunique(dropna=True) <= limit:
        return spec, rows
    measure_field = _field(measure)
    totals = _totals(rows, field, measure)
    if not _folds(measure, rows):
        kept = _first(category.get("sort"), totals, measure_field or "", limit)
        spec = copy.deepcopy(spec)
        _captioned(spec, not_shown(len(totals) - len(kept)))
        return spec, rows[values.isin(kept) | values.isna()]
    kept = list(totals.sort_values(ascending=False, kind="stable").index[:limit - 1])
    label = OTHER if OTHER not in kept else f"{OTHER} ({len(totals) - len(kept)})"
    rows = rows.copy()
    rows[field] = values.astype(object).where(values.isin(kept) | values.isna(), label)
    if measure.get("aggregate") is None:
        rows = rows.groupby(field, dropna=True, sort=False, as_index=False)[measure_field].sum()
    order = [name for name in _ordered(category.get("sort"), totals, measure_field or "") if name in kept]
    spec = copy.deepcopy(spec)
    for view in _views(spec):
        for channel in [*(view.get("encoding") or {}).values(), *((spec.get("encoding") or {}).values())]:
            if isinstance(channel, dict) and _field(channel) == field and channel.get("type") in ("nominal", "ordinal"):
                channel["sort"] = [*order, label]
    return spec, rows


def bars_drawn(spec: dict[str, Any], rows: Any) -> int | None:
    """How many bars a bar chart of one category and one measure draws of ``rows``; None for another chart."""
    if not isinstance(spec, dict) or not isinstance(rows, pd.DataFrame) or (bars := _bars(spec, rows)) is None:
        return None
    return int(top_categories(spec, rows)[1][bars[0]].nunique(dropna=True))


def drawn(spec: dict[str, Any], rows: Any) -> tuple[dict[str, Any], Any]:
    """
    The spec and rows a chart is drawn with: tooltips on its marks, numbers
    with thousands separators, years and months drawn as such, dates typed as
    numbers on a time axis, and at most ``TOP_CATEGORIES`` bars (see
    ``top_categories``). What the spec sets itself is kept; the stored spec
    is not changed.
    """
    if not isinstance(spec, dict):
        return spec, rows
    if isinstance(rows, pd.DataFrame):
        spec, rows = top_categories(spec, rows)
    spec = copy.deepcopy(spec)
    for view in _views(spec):
        _with_tooltip(view, spec)
    if isinstance(rows, pd.DataFrame):
        _dates(spec, rows)
        _years(spec, rows)
        _months(spec, rows)
        _number_format(spec, rows)
    return spec, rows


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
                if bars is not None and bars[0] == field and not _folds(bars[2], rows):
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
