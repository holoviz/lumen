"""
A review of the SQL an LLM writes against maps and grids, for the mistakes
that run without error and give a wrong answer: distances and areas in
degrees, spatial joins without a spatial predicate, temperatures compared in
the wrong unit, and coordinate filters outside a grid's range or off its
regular axis values.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import (
    UTC, date, datetime, timedelta,
)
from math import ceil, isfinite
from typing import Any, Literal

import numpy as np
import sqlglot

from sqlglot import exp

#: Functions whose result is in the units of the geometry's CRS
_MEASURES = {"ST_AREA", "ST_LENGTH", "ST_PERIMETER", "ST_DISTANCE"}

#: Functions whose distance argument is in the units of the geometry's CRS
_DISTANCES = {"ST_BUFFER", "ST_DWITHIN"}

#: Functions that read points as (lat, lon), so lon/lat geometry has to be flipped first
_LAT_LON = {
    "ST_AREA_SPHEROID", "ST_LENGTH_SPHEROID", "ST_PERIMETER_SPHEROID", "ST_DISTANCE_SPHEROID",
    "ST_DISTANCE_SPHERE", "ST_DWITHIN_SPHEROID",
}

#: Predicates that relate two geometries in a join
_PREDICATES = {
    "ST_INTERSECTS", "ST_CONTAINS", "ST_WITHIN", "ST_DWITHIN", "ST_TOUCHES", "ST_OVERLAPS",
    "ST_COVERS", "ST_COVEREDBY", "ST_CROSSES", "ST_DISJOINT", "ST_EQUALS", "ST_DWITHIN_SPHEROID",
}

#: How the functions above are usually written, for the findings
_SPELLING = {
    "ST_AREA": "ST_Area", "ST_LENGTH": "ST_Length", "ST_PERIMETER": "ST_Perimeter",
    "ST_DISTANCE": "ST_Distance", "ST_BUFFER": "ST_Buffer", "ST_DWITHIN": "ST_DWithin",
}

_KELVIN = {"k", "degk", "kelvin", "kelvins", "deg_k"}
_CELSIUS = {"degc", "celsius", "deg_c", "c", "°c", "degree_celsius", "degrees_celsius"}
_LON_UNITS = {"degrees_east", "degree_east", "degrees_e", "deg_e"}
_LON_NAMES = {"lon", "longitude"}

_DAY_US = 86_400_000_000
_HOUR_US = 3_600_000_000
_MINUTE_US = 60_000_000
_SECOND_US = 1_000_000


@dataclass(frozen=True)
class CoordinateAxis:
    """Bounds and optional regular spacing of a 1D coordinate axis."""

    low: Any
    high: Any
    step: Any = None
    kind: Literal["number", "datetime"] | None = None


@dataclass
class TableFacts:
    """What the review needs to know about one table's columns."""

    #: Geometry columns and whether their CRS is geographic (degrees)
    geometry: dict[str, bool] = field(default_factory=dict)
    #: CF units of the columns that declare them
    units: dict[str, str] = field(default_factory=dict)
    #: Coordinate axis bounds and regular grid spacing for gridded dimensions
    coordinates: dict[str, CoordinateAxis] = field(default_factory=dict)


def geographic_crs(column_type: str) -> bool:
    """
    Whether a geometry column type such as GEOMETRY('EPSG:4326') has a
    geographic CRS, in degrees. False when it names no CRS or one that is
    not geographic.
    """
    start, end = column_type.find("("), column_type.rfind(")")
    if start == -1 or end <= start:
        return False
    try:
        # Deferred: pyproj comes with geopandas, which plain tables do without
        from pyproj import CRS
        return CRS.from_user_input(column_type[start + 1:end].strip("'\" ")).is_geographic
    except Exception:
        return False


def _name(node: exp.Expression) -> str:
    if isinstance(node, exp.StDistance):
        return "ST_DISTANCE"
    return node.name.upper() if isinstance(node, exp.Anonymous) else ""


def _args(node: exp.Expression) -> list[exp.Expression]:
    if isinstance(node, exp.StDistance):
        return [node.this, node.expression]
    return list(node.expressions)


def _geographic_column(arg: exp.Expression, geographic: set[str]) -> str | None:
    """The geographic geometry column an argument is, as it is, not transformed."""
    return arg.name if isinstance(arg, exp.Column) and arg.name in geographic else None


def _unwrap_cast(node: exp.Expression | None) -> exp.Expression | None:
    while isinstance(node, (exp.Cast, exp.TryCast, exp.Paren)):
        node = node.this
    return node


def _number(node: exp.Expression | None) -> float | None:
    node = _unwrap_cast(node)
    if isinstance(node, exp.Neg) and isinstance(node.this, exp.Literal) and node.this.is_number:
        value = -float(node.this.this)
        return value if isfinite(value) else None
    if isinstance(node, exp.Literal) and node.is_number:
        value = float(node.this)
        return value if isfinite(value) else None
    return None


def _parse_iso_us(raw: Any) -> int | None:
    if isinstance(raw, np.datetime64):
        if np.isnat(raw):
            return None
        return int(raw.astype("datetime64[us]").astype("int64"))
    if isinstance(raw, datetime):
        dt = raw.astimezone(UTC).replace(tzinfo=None) if raw.tzinfo is not None else raw
        return int(np.datetime64(dt, "us").astype("int64"))
    if isinstance(raw, date):
        return int(np.datetime64(datetime(raw.year, raw.month, raw.day), "us").astype("int64"))
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if len(text) < 10 or text[4:5] != "-" or text[7:8] != "-":
        return None
    try:
        if "T" in text or " " in text or len(text) > 10:
            dt = datetime.fromisoformat(text)
            if dt.tzinfo is not None:
                dt = dt.astimezone(UTC).replace(tzinfo=None)
        else:
            d = date.fromisoformat(text)
            dt = datetime(d.year, d.month, d.day)
    except ValueError:
        return None
    return int(np.datetime64(dt, "us").astype("int64"))


def _datetime_us(node: exp.Expression | None) -> tuple[int, str] | None:
    inner = _unwrap_cast(node)
    if isinstance(inner, exp.Literal) and inner.is_string:
        us = _parse_iso_us(inner.this)
        if us is not None:
            return us, f"'{inner.this}'"
    return None


def _step_us(step: Any) -> int | None:
    if step is None or isinstance(step, bool):
        return None
    if isinstance(step, np.timedelta64):
        if np.isnat(step):
            return None
        val = int(step.astype("timedelta64[us]").astype("int64"))
        return val if val > 0 else None
    if isinstance(step, timedelta):
        val = int(step // timedelta(microseconds=1))
        return val if val > 0 else None
    return None


def _fmt_num(value: float) -> str:
    if value == 0:
        return "0"
    if abs(value) < 1e-6 or abs(value) >= 1e15:
        return f"{value:g}"
    rounded = round(value, 10)
    if rounded.is_integer():
        return str(int(rounded))
    return f"{rounded:.10f}".rstrip("0").rstrip(".")


def _fmt_dt(us: int) -> str:
    if us % _DAY_US == 0:
        return str(np.datetime_as_string(np.datetime64(us, "us"), unit="D"))
    if us % _SECOND_US == 0:
        return str(np.datetime_as_string(np.datetime64(us, "us"), unit="s"))
    return str(np.datetime_as_string(np.datetime64(us, "us"), unit="us")).rstrip("0").rstrip(".")


def _fmt_step_dt(us: int) -> str:
    for unit_us, singular, plural in (
        (_DAY_US, "day", "days"),
        (_HOUR_US, "hour", "hours"),
        (_MINUTE_US, "minute", "minutes"),
        (_SECOND_US, "second", "seconds"),
    ):
        if us % unit_us == 0:
            count = us // unit_us
            return f"{count} {singular if count == 1 else plural}"
    return f"{us} microseconds"


@dataclass(frozen=True)
class _NormalizedAxis:
    kind: Literal["number", "datetime"]
    low: float | int
    high: float | int
    step: float | int | None


def _normalize_axis(axis: Any) -> _NormalizedAxis | None:
    if isinstance(axis, dict):
        axis = CoordinateAxis(
            low=axis.get("low"),
            high=axis.get("high"),
            step=axis.get("step"),
            kind=axis.get("kind"),
        )
    if not isinstance(axis, CoordinateAxis) or axis.low is None or axis.high is None:
        return None
    kind = axis.kind
    if kind is None:
        if isinstance(axis.low, (str, date, datetime, np.datetime64)) or isinstance(
            axis.high, (str, date, datetime, np.datetime64)
        ):
            kind = "datetime"
        elif isinstance(axis.low, (int, float, np.number)) and not isinstance(axis.low, bool):
            kind = "number"
        else:
            return None
    if kind == "datetime":
        low_us = _parse_iso_us(axis.low)
        high_us = _parse_iso_us(axis.high)
        if low_us is None or high_us is None or low_us > high_us:
            return None
        step_val = _step_us(axis.step) if axis.step is not None else None
        if axis.step is not None and step_val is None:
            return None
        if low_us == high_us or (step_val is not None and (high_us - low_us) % step_val != 0):
            step_val = None
        return _NormalizedAxis(kind="datetime", low=low_us, high=high_us, step=step_val)
    if kind == "number":
        if isinstance(axis.low, bool) or isinstance(axis.high, bool):
            return None
        try:
            low_f, high_f = float(axis.low), float(axis.high)
        except (TypeError, ValueError):
            return None
        if not (isfinite(low_f) and isfinite(high_f)) or low_f > high_f:
            return None
        step_f: float | None = None
        if axis.step is not None:
            if isinstance(axis.step, bool):
                return None
            try:
                candidate = float(axis.step)
            except (TypeError, ValueError):
                return None
            if not isfinite(candidate) or candidate <= 0:
                return None
            if low_f < high_f:
                spans = (high_f - low_f) / candidate
                if spans >= 1 - 1e-3 and abs(spans - round(spans)) <= 1e-3:
                    step_f = candidate
        return _NormalizedAxis(kind="number", low=low_f, high=high_f, step=step_f)
    return None


def review_sql(sql: str, tables: dict[str, TableFacts], dialect: str | None = "duckdb") -> list[str]:
    """
    The problems found in a query, each as a sentence the LLM can act on:
    a buffer or distance in degrees on longitude and latitude, an area or
    length that comes out in degrees, a join of two geometry tables with no
    spatial predicate, a Kelvin column compared with what looks like a
    Celsius value or the other way round, and a gridded coordinate filter
    outside the axis's range or off its regular grid. Empty when nothing is
    found or the query does not parse.
    """
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except sqlglot.errors.ParseError:
        return []
    geographic = {col for facts in tables.values() for col, is_geo in facts.geometry.items() if is_geo}
    findings: list[str] = []
    for node in tree.find_all(exp.Anonymous, exp.StDistance):
        name = _name(node)
        args = _args(node)
        if name in _DISTANCES and len(args) >= 2 and (col := _geographic_column(args[0], geographic)):
            # The distance is the last argument: ST_Buffer(g, d), ST_DWithin(g1, g2, d)
            distance = _number(args[-1])
            if distance is not None and distance > 1:
                findings.append(
                    f"{_SPELLING[name]}({col}, ..., {args[-1].sql()}) works in degrees: {col} is in longitude and latitude, so "
                    f"{args[-1].sql()} means {args[-1].sql()} degrees, not metres. Buffer in a projected CRS in "
                    f"metres, e.g. ST_Transform({col}, 'EPSG:4326', 'EPSG:6933', always_xy := true) or a local UTM "
                    "zone (not EPSG:3857, whose metres shrink away from the equator), or filter on "
                    f"ST_Distance_Sphere(ST_FlipCoordinates({col}), ST_FlipCoordinates(other)) <= metres."
                )
        elif name in _MEASURES and args and (col := _geographic_column(args[0], geographic)):
            unit = "square degrees" if name == "ST_AREA" else "degrees"
            # The sphere and spheroid functions read (lat, lon), so lon/lat
            # geometry is flipped first; unflipped the result looks right but is not
            fix = {
                "ST_AREA": f"ST_Area(ST_Transform({col}, 'EPSG:4326', 'EPSG:6933', always_xy := true))",
                "ST_LENGTH": f"ST_Length_Spheroid(ST_FlipCoordinates({col}))",
                "ST_PERIMETER": f"ST_Perimeter_Spheroid(ST_FlipCoordinates({col}))",
                "ST_DISTANCE": f"ST_Distance_Sphere(ST_FlipCoordinates({col}), ST_FlipCoordinates(other))",
            }[name]
            findings.append(
                f"{_SPELLING[name]}({col}) returns {unit}, since {col} is in longitude and latitude. Use "
                f"{fix} for metres."
            )
        elif name in _LAT_LON and args and (col := _geographic_column(args[0], geographic)):
            findings.append(
                f"{node.name}({col}) reads points as (latitude, longitude), but {col} is longitude first, "
                f"so the result is wrong though it looks plausible. Flip it: {node.name}(ST_FlipCoordinates({col}), ...)."
            )
    findings += _unpredicated_joins(tree, tables)
    findings += _unit_mismatches(tree, tables)
    findings += _coordinate_mismatches(tree, tables)
    return findings


def _spatial(condition: exp.Expression | None) -> bool:
    """Whether a join condition relates geometries: a spatial predicate, or a distance compared with a threshold."""
    if condition is None:
        return False
    if any(_name(f) in _PREDICATES for f in condition.find_all(exp.Anonymous)):
        return True
    # e.g. ST_Distance_Sphere(a, b) <= 750000, the within-distance join
    return any(
        _name(f).startswith(("ST_DISTANCE", "ST_DWITHIN"))
        for comparison in condition.find_all(exp.LT, exp.LTE, exp.GT, exp.GTE)
        for f in comparison.find_all(exp.Anonymous, exp.StDistance)
    )


def _unpredicated_joins(tree: exp.Expression, tables: dict[str, TableFacts]) -> list[str]:
    """Joins of two tables that both have geometry, with neither a key nor a spatial predicate."""
    with_geometry = {name for name, facts in tables.items() if facts.geometry}
    findings = []
    for select in tree.find_all(exp.Select):
        joins = select.args.get("joins") or []
        # sqlglot 26 and later call it from_
        from_ = select.args.get("from_") or select.args.get("from")
        if not joins or from_ is None:
            continue
        first = from_.this
        if not isinstance(first, exp.Table) or first.name not in with_geometry:
            continue
        where = select.args.get("where")
        spatial_where = _spatial(where)
        for join in joins:
            other = join.this
            if not isinstance(other, exp.Table) or other.name not in with_geometry:
                continue
            on, using = join.args.get("on"), join.args.get("using")
            spatial_on = _spatial(on)
            if spatial_on or spatial_where or using or (on is not None and not spatial_on and on.find(exp.EQ)):
                continue
            findings.append(
                f"{first.name} and {other.name} both have geometry but are joined without a spatial "
                "predicate, which pairs every row with every row. Join ON ST_Intersects, ST_Within or "
                "ST_Contains of their geometries."
            )
    return findings


def _unit_mismatches(tree: exp.Expression, tables: dict[str, TableFacts]) -> list[str]:
    """A Kelvin column compared with a value that looks like Celsius, or the other way round."""
    # str: a units attribute need not be a string
    units = {col: str(unit).lower() for facts in tables.values() for col, unit in facts.units.items()}
    findings = []
    seen = set()
    for comparison in tree.find_all(exp.GT, exp.GTE, exp.LT, exp.LTE, exp.EQ, exp.NEQ):
        column, value = comparison.this, _number(comparison.expression)
        if not isinstance(column, exp.Column):
            # Written the other way round, e.g. 25 < air
            column, value = comparison.expression, _number(comparison.this)
        if not isinstance(column, exp.Column) or value is None or column.name not in units:
            continue
        unit = units[column.name]
        if unit in _KELVIN and -90 <= value <= 60 and column.name not in seen:
            seen.add(column.name)
            findings.append(
                f"{column.name} is in {unit}, so {value:g} looks like degrees Celsius ({value + 273.15:g} K). "
                f"Compare with {value + 273.15:g}, or convert the column with {column.name} - 273.15."
            )
        elif unit in _CELSIUS and value > 150 and column.name not in seen:
            seen.add(column.name)
            findings.append(
                f"{column.name} is in {unit}, so {value:g} looks like Kelvin ({value - 273.15:g} °C). "
                f"Compare with {value - 273.15:g} instead."
            )
    return findings


def _conjuncts(node: exp.Expression | None) -> list[exp.Expression]:
    """Mandatory top-level AND conjuncts of a WHERE expression (stopping at OR and NOT)."""
    if node is None:
        return []
    if isinstance(node, exp.Paren):
        return _conjuncts(node.this)
    if isinstance(node, exp.And):
        return _conjuncts(node.this) + _conjuncts(node.expression)
    return [node]


def _lookup_table(name: str, tables: dict[str, TableFacts]) -> tuple[str, TableFacts] | None:
    if name in tables:
        return name, tables[name]
    lower = name.lower()
    matches = [(k, v) for k, v in tables.items() if k.lower() == lower]
    return matches[0] if len(matches) == 1 else None


def _select_aliases(
    select: exp.Select, tables: dict[str, TableFacts], cte_names: set[str]
) -> dict[str, tuple[str, TableFacts | None]]:
    """Map relation aliases in ``select``'s FROM/JOIN clauses to ``(table_name, TableFacts | None)``."""
    from_ = select.args.get("from_") or select.args.get("from")
    if from_ is None:
        return {}
    relations = [from_.this, *(join.this for join in (select.args.get("joins") or []))]
    aliases: dict[str, tuple[str, TableFacts | None]] = {}
    for rel in relations:
        if not isinstance(rel, exp.Table) or not rel.name:
            continue
        if not rel.db and not rel.catalog and rel.name.lower() in cte_names:
            aliases[rel.alias_or_name.lower()] = (rel.name, None)
            continue
        found = _lookup_table(rel.name, tables)
        canonical, facts = found if found is not None else (rel.name, None)
        aliases[rel.alias_or_name.lower()] = (canonical, facts)
        aliases.setdefault(rel.name.lower(), (canonical, facts))
    return aliases


def _resolve_axis(
    column: exp.Column,
    aliases: dict[str, tuple[str, TableFacts | None]],
) -> tuple[str, str, _NormalizedAxis, str | None] | None:
    """Resolve ``column`` to ``(table_name, col_name, axis, unit)`` when unambiguous."""
    col_name = column.name
    if not col_name:
        return None
    if column.table:
        target = aliases.get(column.table.lower())
        if target is None or target[1] is None:
            return None
        table_name, facts = target
        axis_raw = facts.coordinates.get(col_name)
        if axis_raw is None:
            lower_col = col_name.lower()
            matches = [(k, v) for k, v in facts.coordinates.items() if k.lower() == lower_col]
            if len(matches) != 1:
                return None
            col_name, axis_raw = matches[0]
        norm = _normalize_axis(axis_raw)
        if norm is None:
            return None
        return table_name, col_name, norm, facts.units.get(col_name)

    candidates: dict[str, tuple[str, _NormalizedAxis, str | None]] = {}
    for table_name, facts in aliases.values():
        if facts is None or table_name in candidates:
            continue
        axis_raw = facts.coordinates.get(col_name)
        matched_col = col_name
        if axis_raw is None:
            lower_col = col_name.lower()
            matches = [(k, v) for k, v in facts.coordinates.items() if k.lower() == lower_col]
            if len(matches) == 1:
                matched_col, axis_raw = matches[0]
        if axis_raw is not None:
            norm = _normalize_axis(axis_raw)
            if norm is not None:
                candidates[table_name] = (matched_col, norm, facts.units.get(matched_col))
    if len(candidates) != 1:
        return None
    table_name, (matched_col, norm, unit) = next(iter(candidates.items()))
    return table_name, matched_col, norm, unit


def _nearest_number(low: float, high: float, step: float, val: float) -> float:
    n_steps = max(1, round((high - low) / step))
    k = max(0, min(n_steps, round((val - low) / step)))
    return low + k * step


def _nearest_dt(low_us: int, high_us: int, step_us: int, val_us: int) -> int:
    n_steps = max(1, (high_us - low_us) // step_us)
    k = max(0, min(n_steps, round((val_us - low_us) / step_us)))
    return low_us + k * step_us


def _is_lon_axis(col_name: str, unit: str | None) -> bool:
    if col_name.lower() in _LON_NAMES:
        return True
    return bool(unit and str(unit).lower() in _LON_UNITS)


def _lon_wrap_hint(
    col_name: str, unit: str | None, low: float, high: float, step: float | None, val: float
) -> str:
    if not _is_lon_axis(col_name, unit):
        return ""
    if -180.0 <= val < 0.0 and low >= 0.0 and 180.0 < high <= 360.0:
        shifted = val + 360.0
        if low <= shifted <= high:
            if step is not None:
                nearest = _nearest_number(low, high, step, shifted)
                tol = max(1e-4 * step, 1e-9)
                if abs(shifted - nearest) > tol:
                    return (
                        f"; on this 0-360 longitude axis {_fmt_num(val)}° corresponds to "
                        f"{_fmt_num(shifted)}, nearest grid value {_fmt_num(nearest)}"
                    )
            return f"; on this 0-360 longitude axis {_fmt_num(val)}° corresponds to {_fmt_num(shifted)}"
    if 180.0 < val <= 360.0 and -180.0 <= low < 0.0 and high <= 180.0:
        shifted = val - 360.0
        if low <= shifted <= high:
            if step is not None:
                nearest = _nearest_number(low, high, step, shifted)
                tol = max(1e-4 * step, 1e-9)
                if abs(shifted - nearest) > tol:
                    return (
                        f"; on this -180 to 180 longitude axis {_fmt_num(val)}° corresponds to "
                        f"{_fmt_num(shifted)}, nearest grid value {_fmt_num(nearest)}"
                    )
            return f"; on this -180 to 180 longitude axis {_fmt_num(val)}° corresponds to {_fmt_num(shifted)}"
    return ""


def _coverage_label(axis: _NormalizedAxis) -> str:
    if axis.kind == "datetime":
        low_s, high_s = _fmt_dt(int(axis.low)), _fmt_dt(int(axis.high))
        return f"only value {low_s}" if low_s == high_s else f"{low_s} to {high_s}"
    low_s, high_s = _fmt_num(float(axis.low)), _fmt_num(float(axis.high))
    return f"only value {low_s}" if axis.low == axis.high else f"{low_s} to {high_s}"


def _check_scalar_comparison(
    table_name: str,
    col_name: str,
    op: str,
    rhs: exp.Expression,
    axis: _NormalizedAxis,
    unit: str | None,
) -> str | None:
    dont_rewrite = "Do not change a location or time the user asked for to fit the dataset."
    coverage = _coverage_label(axis)

    if axis.kind == "number":
        val = _number(rhs)
        if val is None:
            return None
        low, high = float(axis.low), float(axis.high)
        val_s = _fmt_num(val)
        if op == "=":
            if val < low or val > high:
                hint = _lon_wrap_hint(col_name, unit, low, high, axis.step, val)
                return (
                    f"{col_name} = {val_s} is outside {table_name}'s {col_name} coverage "
                    f"({coverage}{hint}). {dont_rewrite}"
                )
            if axis.step is not None:
                step = float(axis.step)
                nearest = _nearest_number(low, high, step, val)
                if abs(val - nearest) > max(1e-4 * step, 1e-9):
                    return (
                        f"{col_name} = {val_s} is not on {table_name}'s regular {col_name} grid "
                        f"({coverage}, step {_fmt_num(step)}; nearest grid value is {_fmt_num(nearest)}). "
                        f"Use {col_name} = {_fmt_num(nearest)} or a range when matching this grid cell, "
                        f"or {dont_rewrite[0].lower() + dont_rewrite[1:]}"
                    )
        elif (
            (op == "<" and val <= low)
            or (op == "<=" and val < low)
            or (op == ">" and val >= high)
            or (op == ">=" and val > high)
        ):
            return (
                f"{col_name} {op} {val_s} is outside {table_name}'s {col_name} coverage "
                f"({coverage}). {dont_rewrite}"
            )
        return None

    parsed = _datetime_us(rhs)
    if parsed is None:
        return None
    val_us, literal_sql = parsed
    low_us, high_us = int(axis.low), int(axis.high)
    if op == "=":
        if val_us < low_us:
            return (
                f"{col_name} = {literal_sql} is outside {table_name}'s {col_name} coverage "
                f"(before {_fmt_dt(low_us)}; valid range {coverage}). {dont_rewrite}"
            )
        if val_us > high_us:
            return (
                f"{col_name} = {literal_sql} is outside {table_name}'s {col_name} coverage "
                f"(after {_fmt_dt(high_us)}; valid range {coverage}). {dont_rewrite}"
            )
        if axis.step is not None:
            step_u = int(axis.step)
            nearest_us = _nearest_dt(low_us, high_us, step_u, val_us)
            if val_us != nearest_us:
                return (
                    f"{col_name} = {literal_sql} is not on {table_name}'s regular {col_name} grid "
                    f"({coverage}, step {_fmt_step_dt(step_u)}; nearest grid value is {_fmt_dt(nearest_us)}). "
                    f"{dont_rewrite}"
                )
    elif (op == "<" and val_us <= low_us) or (op == "<=" and val_us < low_us):
        return (
            f"{col_name} {op} {literal_sql} is outside {table_name}'s {col_name} coverage "
            f"(before {_fmt_dt(low_us)}; valid range {coverage}). {dont_rewrite}"
        )
    elif (op == ">" and val_us >= high_us) or (op == ">=" and val_us > high_us):
        return (
            f"{col_name} {op} {literal_sql} is outside {table_name}'s {col_name} coverage "
            f"(after {_fmt_dt(high_us)}; valid range {coverage}). {dont_rewrite}"
        )
    return None


def _check_between(
    table_name: str,
    col_name: str,
    low_expr: exp.Expression,
    high_expr: exp.Expression,
    axis: _NormalizedAxis,
) -> str | None:
    dont_rewrite = "Do not change a location or time the user asked for to fit the dataset."
    coverage = _coverage_label(axis)

    if axis.kind == "number":
        lo, hi = _number(low_expr), _number(high_expr)
        if lo is None or hi is None:
            return None
        low, high = float(axis.low), float(axis.high)
        lo_s, hi_s = _fmt_num(lo), _fmt_num(hi)
        if lo > hi:
            reversed_msg = (
                f"{col_name} BETWEEN {lo_s} AND {hi_s} never matches because SQL BETWEEN "
                f"requires the lower bound first: write {col_name} BETWEEN {hi_s} AND {lo_s}."
            )
            swapped = _check_between(table_name, col_name, high_expr, low_expr, axis)
            return f"{reversed_msg} {swapped}" if swapped else reversed_msg
        if hi < low or lo > high:
            return (
                f"{col_name} BETWEEN {lo_s} AND {hi_s} is outside {table_name}'s {col_name} coverage "
                f"({coverage}). {dont_rewrite}"
            )
        if axis.step is not None:
            step = float(axis.step)
            tol = max(1e-4 * step, 1e-9)
            n_steps = max(1, round((high - low) / step))
            first_k = max(0, ceil((lo - low - tol) / step))
            first_grid = low + first_k * step
            if first_k > n_steps or first_grid > hi + tol:
                nearest = _nearest_number(low, high, step, 0.5 * (lo + hi))
                return (
                    f"{col_name} BETWEEN {lo_s} AND {hi_s} misses every point on {table_name}'s "
                    f"regular {col_name} grid ({coverage}, step {_fmt_num(step)}; nearest grid value is "
                    f"{_fmt_num(nearest)}). {dont_rewrite}"
                )
        return None

    p_lo, p_hi = _datetime_us(low_expr), _datetime_us(high_expr)
    if p_lo is None or p_hi is None:
        return None
    lo_us, lo_sql = p_lo
    hi_us, hi_sql = p_hi
    low_us, high_us = int(axis.low), int(axis.high)
    if lo_us > hi_us:
        reversed_msg = (
            f"{col_name} BETWEEN {lo_sql} AND {hi_sql} never matches because SQL BETWEEN "
            f"requires the earlier timestamp first: write {col_name} BETWEEN {hi_sql} AND {lo_sql}."
        )
        swapped = _check_between(table_name, col_name, high_expr, low_expr, axis)
        return f"{reversed_msg} {swapped}" if swapped else reversed_msg
    if hi_us < low_us or lo_us > high_us:
        side = f"before {_fmt_dt(low_us)}; " if hi_us < low_us else f"after {_fmt_dt(high_us)}; "
        return (
            f"{col_name} BETWEEN {lo_sql} AND {hi_sql} is outside {table_name}'s {col_name} coverage "
            f"({side}valid range {coverage}). {dont_rewrite}"
        )
    if axis.step is not None:
        step_u = int(axis.step)
        n_steps = max(1, (high_us - low_us) // step_u)
        offset = max(0, lo_us - low_us)
        first_k = (offset + step_u - 1) // step_u
        first_grid = low_us + first_k * step_u
        if first_k > n_steps or first_grid > hi_us:
            nearest_us = _nearest_dt(low_us, high_us, step_u, (lo_us + hi_us) // 2)
            return (
                f"{col_name} BETWEEN {lo_sql} AND {hi_sql} misses every point on {table_name}'s "
                f"regular {col_name} grid ({coverage}, step {_fmt_step_dt(step_u)}; nearest grid value is "
                f"{_fmt_dt(nearest_us)}). {dont_rewrite}"
            )
    return None


_COMPARISON_OPS: tuple[tuple[type[exp.Expression], str, str], ...] = (
    (exp.EQ, "=", "="),
    (exp.LT, "<", ">"),
    (exp.LTE, "<=", ">="),
    (exp.GT, ">", "<"),
    (exp.GTE, ">=", "<="),
)


def _coordinate_mismatches(tree: exp.Expression, tables: dict[str, TableFacts]) -> list[str]:
    """Filters in WHERE clauses that lie outside a gridded coordinate's range or off its regular grid."""
    if not any(facts.coordinates for facts in tables.values()):
        return []
    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE) if cte.alias_or_name}
    findings: list[str] = []
    seen: set[str] = set()

    def record(msg: str | None) -> None:
        if msg and msg not in seen:
            seen.add(msg)
            findings.append(msg)

    for select in tree.find_all(exp.Select):
        if select.find_ancestor(exp.Not, exp.Or) is not None:
            continue
        where = select.args.get("where")
        if where is None:
            continue
        aliases = _select_aliases(select, tables, cte_names)
        if not aliases:
            continue
        for cond in _conjuncts(where.this):
            for cls, forward_op, reverse_op in _COMPARISON_OPS:
                if isinstance(cond, cls):
                    if isinstance(cond.this, exp.Column):
                        resolved = _resolve_axis(cond.this, aliases)
                        if resolved is not None:
                            tname, cname, axis, unit = resolved
                            record(_check_scalar_comparison(tname, cname, forward_op, cond.expression, axis, unit))
                    elif isinstance(cond.expression, exp.Column):
                        resolved = _resolve_axis(cond.expression, aliases)
                        if resolved is not None:
                            tname, cname, axis, unit = resolved
                            record(_check_scalar_comparison(tname, cname, reverse_op, cond.this, axis, unit))
                    break
            else:
                if isinstance(cond, exp.Between) and isinstance(cond.this, exp.Column):
                    resolved = _resolve_axis(cond.this, aliases)
                    if resolved is not None:
                        tname, cname, axis, _ = resolved
                        record(_check_between(tname, cname, cond.args["low"], cond.args["high"], axis))
                elif isinstance(cond, exp.In) and isinstance(cond.this, exp.Column) and cond.expressions:
                    resolved = _resolve_axis(cond.this, aliases)
                    if resolved is not None:
                        tname, cname, axis, unit = resolved
                        for item in cond.expressions:
                            record(_check_scalar_comparison(tname, cname, "=", item, axis, unit))
    return findings
