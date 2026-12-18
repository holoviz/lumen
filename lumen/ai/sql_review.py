"""
A review of the SQL an LLM writes against maps and grids, for the mistakes
that run without error and give a wrong answer: distances and areas in
degrees, spatial joins without a spatial predicate, temperatures compared in
the wrong unit, and coordinate filters outside a grid's range or off its
regular axis values.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from math import ceil, isfinite
from typing import Literal, TypeVar

import numpy as np
import pandas as pd
import sqlglot

from sqlglot import exp

from ..data.sharing import shares_values
from ..data.stats import get_stats_store
from ..sources.base import BaseSQLSource
from ..sources.xarray_sql import CoordinateAxis, XArraySQLSource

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

_DONT_REWRITE = "Do not change a location or time the user asked for to fit the dataset."


@dataclass
class TableFacts:
    """What the review needs to know about one table's columns."""

    #: Geometry columns and whether their CRS is geographic (degrees)
    geometry: dict[str, bool] = field(default_factory=dict)
    #: CF units of the columns that declare them
    units: dict[str, str] = field(default_factory=dict)
    #: Coordinate axis bounds and regular grid spacing for gridded dimensions
    coordinates: dict[str, CoordinateAxis] = field(default_factory=dict)


def referenced_tables(sql: str, source: BaseSQLSource) -> list[str]:
    """Sorted table names from ``source`` referenced in ``sql``."""
    read = None if source.dialect == "any" else source.dialect
    try:
        tree = sqlglot.parse_one(sql, read=read)
    except sqlglot.errors.ParseError:
        return []
    available = set(source.get_tables())
    return sorted({
        source.normalize_table(table.name)
        for table in tree.find_all(exp.Table)
        if table.name
    } & available)


def table_facts(source: BaseSQLSource, tables: list[str]) -> dict[str, TableFacts]:
    """The geometry CRSs, CF units, and grid coordinate axes the SQL review checks against."""
    facts: dict[str, TableFacts] = {}
    for table in tables:
        stats = get_stats_store().get(source, table)
        if stats is not None:
            # Cached, so the review costs no query: GEOMETRY('EPSG:4326') and the like
            geometry = {
                column.name: geographic_crs(column.type) for column in stats.columns
                if (column.type or "").upper().startswith("GEOMETRY")
            }
        else:
            try:
                # One row is enough for the CRS; the full schema would scan the table
                schema = source.get_schema(table, limit=1)
            except Exception:
                # The review is advice; a table it cannot describe is skipped
                continue
            geometry = {
                column: bool(props.get("geographic")) for column, props in schema.items()
                if isinstance(props, dict) and props.get("format") == "geometry"
            }
        if isinstance(source, XArraySQLSource):
            units = source.column_units(table)
            coordinates = source.column_coordinates(table) if shares_values() else {}
        else:
            units, coordinates = {}, {}
        facts[table] = TableFacts(geometry=geometry, units=units, coordinates=coordinates)
    return facts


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


def _parse_iso_us(raw: str) -> int | None:
    text = raw.strip()
    if len(text) < 10 or text[4:5] != "-" or text[7:8] != "-":
        return None
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(UTC).replace(tzinfo=None)
    return int(np.datetime64(dt, "us").astype("int64"))


def _parse_literal(
    node: exp.Expression | None, kind: Literal["number", "datetime"]
) -> tuple[float | int, str] | None:
    if kind == "number":
        val = _number(node)
        return (val, _fmt_value(val, "number")) if val is not None else None
    inner = _unwrap_cast(node)
    if isinstance(inner, exp.Literal) and inner.is_string:
        us = _parse_iso_us(inner.this)
        if us is not None:
            return us, f"'{inner.this}'"
    return None


def _fmt_value(value: float | int, kind: Literal["number", "datetime"]) -> str:
    if kind == "number":
        return f"{value:.10g}"
    ts = pd.Timestamp(int(value), unit="us")
    return ts.date().isoformat() if ts == ts.normalize() else ts.isoformat()


def _fmt_step(step: float | int, kind: Literal["number", "datetime"]) -> str:
    return str(pd.Timedelta(int(step), unit="us")) if kind == "datetime" else f"{step:.10g}"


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


_UNIT_PRESERVING = (
    exp.Avg, exp.Min, exp.Max, exp.Median, exp.Quantile, exp.PercentileCont, exp.PercentileDisc,
)
# Parsed as anonymous functions outside duckdb
_UNIT_PRESERVING_FUNCS = {"quantile_cont", "quantile_disc"}


def _unit_column(node: exp.Expression | None) -> exp.Column | None:
    """The column whose unit `node` carries: a bare column, or one under
    rounding, casts, windows and unit-preserving aggregates, e.g.
    ROUND(AVG(air), 1). Anything else (arithmetic, COUNT, ...) returns None,
    so converted values are never flagged."""
    while isinstance(node, (exp.Paren, exp.Cast, exp.Round, exp.Window)):
        node = node.this
    if isinstance(node, exp.Column):
        return node
    if isinstance(node, _UNIT_PRESERVING):
        return _unit_column(node.this)
    if isinstance(node, exp.Anonymous) and node.name.lower() in _UNIT_PRESERVING_FUNCS and node.expressions:
        return _unit_column(node.expressions[0])
    return None


def _with_alias_units(tree: exp.Expression, units: dict[str, str]) -> dict[str, str]:
    """Extend `units` with aliases that carry a unit, e.g. AVG(air) AS mean_air.

    Repeats until nothing changes so chained aliases (a CTE built on another
    CTE) resolve too. Aliases are matched by name, not scope, so a name defined
    with different units, e.g. AVG(air) AS v in one CTE and COUNT(*) AS v in
    another, or AVG(air) - 273.15 AS air, is dropped rather than guessed."""
    units = dict(units)
    aliases = list(tree.find_all(exp.Alias))

    def alias_units() -> dict[str, set[str | None]]:
        found: dict[str, set[str | None]] = {}
        for alias in aliases:
            column = _unit_column(alias.this)
            found.setdefault(alias.alias, set()).add(None if column is None else units.get(column.name))
        return found

    # Before resolving, so no alias copies the unit of a name that is then dropped
    for name, found in alias_units().items():
        if name in units and found != {units[name]}:
            del units[name]
    changed = True
    while changed:
        changed = False
        for name, found in alias_units().items():
            if name not in units and len(found) == 1 and None not in found:
                units[name] = found.pop()
                changed = True
    return units


def _unit_mismatches(tree: exp.Expression, tables: dict[str, TableFacts]) -> list[str]:
    """A Kelvin column compared with a value that looks like Celsius, or the other way round."""
    # str: a units attribute need not be a string
    units = {col: str(unit).lower() for facts in tables.values() for col, unit in facts.units.items()}
    units = _with_alias_units(tree, units)
    pairs = []
    for comparison in tree.find_all(exp.GT, exp.GTE, exp.LT, exp.LTE, exp.EQ, exp.NEQ):
        column, value = _unit_column(comparison.this), _number(comparison.expression)
        if column is None:
            # Written the other way round, e.g. 25 < air
            column, value = _unit_column(comparison.expression), _number(comparison.this)
        pairs.append((column, value))
    for between in tree.find_all(exp.Between):
        column = _unit_column(between.this)
        pairs += [(column, _number(between.args["low"])), (column, _number(between.args["high"]))]
    findings = []
    seen = set()
    for column, value in pairs:
        if column is None or value is None or column.name not in units:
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


def _conjuncts(node: exp.Expression) -> list[exp.Expression]:
    """Mandatory top-level AND conjuncts of a WHERE expression (stopping at OR and NOT)."""
    if isinstance(node, exp.Paren):
        return _conjuncts(node.this)
    if isinstance(node, exp.And):
        return _conjuncts(node.this) + _conjuncts(node.expression)
    return [node]


_T = TypeVar("_T")


def _lookup_ci(mapping: dict[str, _T], name: str) -> tuple[str, _T] | None:
    if name in mapping:
        return name, mapping[name]
    lower = name.lower()
    matches = [(k, v) for k, v in mapping.items() if k.lower() == lower]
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
        found = _lookup_ci(tables, rel.name)
        canonical, facts = found if found is not None else (rel.name, None)
        aliases[rel.alias_or_name.lower()] = (canonical, facts)
        aliases.setdefault(rel.name.lower(), (canonical, facts))
    return aliases


def _resolve_axis(
    column: exp.Column,
    aliases: dict[str, tuple[str, TableFacts | None]],
) -> tuple[str, str, CoordinateAxis, str | None] | None:
    """Resolve ``column`` to ``(table_name, col_name, axis, unit)`` when unambiguous."""
    col_name = column.name
    if column.table:
        target = aliases.get(column.table.lower())
        if target is None or target[1] is None:
            return None
        table_name, facts = target
        found = _lookup_ci(facts.coordinates, col_name)
        if found is None:
            return None
        matched_col, axis = found
        return table_name, matched_col, axis, facts.units.get(matched_col)

    candidates: dict[str, tuple[str, CoordinateAxis, str | None]] = {}
    for table_name, facts in aliases.values():
        if facts is None or table_name in candidates:
            continue
        found = _lookup_ci(facts.coordinates, col_name)
        if found is not None:
            matched_col, axis = found
            candidates[table_name] = (matched_col, axis, facts.units.get(matched_col))
    if len(candidates) != 1:
        return None
    table_name, (matched_col, axis, unit) = next(iter(candidates.items()))
    return table_name, matched_col, axis, unit


def _grid_tol(kind: Literal["number", "datetime"], step: float | int) -> float:
    return 0.0 if kind == "datetime" else max(1e-4 * float(step), 1e-9)


def _n_steps(axis: CoordinateAxis, step: float | int) -> int:
    span = axis.high - axis.low
    return max(0, int(span // step) if axis.kind == "datetime" else round(span / step))


def _nearest(axis: CoordinateAxis, step: float | int, val: float | int) -> float | int:
    k = max(0, min(_n_steps(axis, step), round((val - axis.low) / step)))
    return axis.low + k * step


def _range_misses_grid(
    axis: CoordinateAxis, step: float | int, lo: float | int, hi: float | int
) -> bool:
    tol = _grid_tol(axis.kind, step)
    if axis.kind == "datetime":
        first_k = (max(0, int(lo - axis.low)) + int(step) - 1) // int(step)
    else:
        first_k = max(0, ceil((lo - axis.low - tol) / step))
    return first_k > _n_steps(axis, step) or axis.low + first_k * step > hi + tol


def _is_lon_axis(col_name: str, unit: str | None) -> bool:
    return col_name.lower() in _LON_NAMES or bool(unit and str(unit).lower() in _LON_UNITS)


def _lon_wrap_hint(col_name: str, unit: str | None, axis: CoordinateAxis, val: float) -> str:
    if not _is_lon_axis(col_name, unit):
        return ""
    low, high = float(axis.low), float(axis.high)
    if -180.0 <= val < 0.0 and low >= 0.0 and 180.0 < high <= 360.0:
        shifted, label = val + 360.0, "0-360"
    elif 180.0 < val <= 360.0 and -180.0 <= low < 0.0 and high <= 180.0:
        shifted, label = val - 360.0, "-180 to 180"
    else:
        return ""
    if not (low <= shifted <= high):
        return ""
    nearest_hint = ""
    if axis.step is not None:
        nearest = _nearest(axis, axis.step, shifted)
        if abs(shifted - nearest) > _grid_tol("number", axis.step):
            nearest_hint = f", nearest grid value {_fmt_value(nearest, 'number')}"
    return f"; on this {label} longitude axis {_fmt_value(val, 'number')}° corresponds to {_fmt_value(shifted, 'number')}{nearest_hint}"


def _coverage_label(axis: CoordinateAxis) -> str:
    low_s, high_s = _fmt_value(axis.low, axis.kind), _fmt_value(axis.high, axis.kind)
    return f"only value {low_s}" if axis.low == axis.high else f"{low_s} to {high_s}"


def _coverage_detail(axis: CoordinateAxis, coverage: str, below: bool, hint: str = "") -> str:
    if axis.kind == "datetime":
        edge = _fmt_value(axis.low if below else axis.high, axis.kind)
        return f"{'before' if below else 'after'} {edge}; valid range {coverage}"
    return f"{coverage}{hint}"


def _check_scalar_comparison(
    table_name: str,
    col_name: str,
    op: str,
    rhs: exp.Expression,
    axis: CoordinateAxis,
    unit: str | None,
) -> str | None:
    parsed = _parse_literal(rhs, axis.kind)
    if parsed is None:
        return None
    val, val_s = parsed
    coverage = _coverage_label(axis)

    below = (op == "=" and val < axis.low) or (op == "<" and val <= axis.low) or (op == "<=" and val < axis.low)
    above = (op == "=" and val > axis.high) or (op == ">" and val >= axis.high) or (op == ">=" and val > axis.high)
    if below or above:
        hint = _lon_wrap_hint(col_name, unit, axis, float(val)) if axis.kind == "number" and op == "=" else ""
        detail = _coverage_detail(axis, coverage, below, hint)
        return (
            f"{col_name} {op} {val_s} is outside {table_name}'s {col_name} coverage "
            f"({detail}). {_DONT_REWRITE}"
        )

    if op == "=" and axis.step is not None:
        nearest = _nearest(axis, axis.step, val)
        if abs(val - nearest) > _grid_tol(axis.kind, axis.step):
            nearest_s = _fmt_value(nearest, axis.kind)
            step_s = _fmt_step(axis.step, axis.kind)
            tail = (
                f"Use {col_name} = {nearest_s} or a range when matching this grid cell, "
                f"or {_DONT_REWRITE[0].lower()}{_DONT_REWRITE[1:]}"
                if axis.kind == "number"
                else _DONT_REWRITE
            )
            return (
                f"{col_name} = {val_s} is not on {table_name}'s regular {col_name} grid "
                f"({coverage}, step {step_s}; nearest grid value is {nearest_s}). {tail}"
            )
    return None


def _check_between(
    table_name: str,
    col_name: str,
    low_expr: exp.Expression,
    high_expr: exp.Expression,
    axis: CoordinateAxis,
) -> str | None:
    p_lo, p_hi = _parse_literal(low_expr, axis.kind), _parse_literal(high_expr, axis.kind)
    if p_lo is None or p_hi is None:
        return None
    lo, lo_s = p_lo
    hi, hi_s = p_hi
    coverage = _coverage_label(axis)

    if lo > hi:
        bound = "earlier timestamp" if axis.kind == "datetime" else "lower bound"
        reversed_msg = (
            f"{col_name} BETWEEN {lo_s} AND {hi_s} never matches because SQL BETWEEN "
            f"requires the {bound} first: write {col_name} BETWEEN {hi_s} AND {lo_s}."
        )
        swapped = _check_between(table_name, col_name, high_expr, low_expr, axis)
        return f"{reversed_msg} {swapped}" if swapped else reversed_msg

    if hi < axis.low or lo > axis.high:
        detail = _coverage_detail(axis, coverage, below=hi < axis.low)
        return (
            f"{col_name} BETWEEN {lo_s} AND {hi_s} is outside {table_name}'s {col_name} coverage "
            f"({detail}). {_DONT_REWRITE}"
        )

    return _grid_miss(table_name, col_name, f"{col_name} BETWEEN {lo_s} AND {hi_s}", lo, hi, axis)


def _grid_miss(
    table_name: str, col_name: str, text: str, lo: float | int, hi: float | int, axis: CoordinateAxis
) -> str | None:
    """A range inside the axis's coverage that falls between two of its grid points, or None."""
    if axis.step is None or not _range_misses_grid(axis, axis.step, lo, hi):
        return None
    mid = (lo + hi) // 2 if axis.kind == "datetime" else 0.5 * (lo + hi)
    nearest_s = _fmt_value(_nearest(axis, axis.step, mid), axis.kind)
    return (
        f"{text} misses every point on {table_name}'s regular {col_name} grid "
        f"({_coverage_label(axis)}, step {_fmt_step(axis.step, axis.kind)}; nearest grid value is "
        f"{nearest_s}). {_DONT_REWRITE}"
    )


_COMPARISON_OPS: dict[type[exp.Expression], tuple[str, str]] = {
    exp.EQ: ("=", "="),
    exp.LT: ("<", ">"),
    exp.LTE: ("<=", ">="),
    exp.GT: (">", "<"),
    exp.GTE: (">=", "<="),
}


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
        if where is None or where.this is None:
            continue
        aliases = _select_aliases(select, tables, cte_names)
        if not aliases:
            continue
        # A column's tightest lower and upper bound, as in time >= a AND time < b
        bounds: dict[tuple[str, str], list] = {}
        for cond in _conjuncts(where.this):
            if ops := _COMPARISON_OPS.get(type(cond)):
                if isinstance(cond.this, exp.Column):
                    col, op, rhs = cond.this, ops[0], cond.expression
                elif isinstance(cond.expression, exp.Column):
                    col, op, rhs = cond.expression, ops[1], cond.this
                else:
                    continue
                if resolved := _resolve_axis(col, aliases):
                    tname, cname, axis, unit = resolved
                    if (finding := _check_scalar_comparison(tname, cname, op, rhs, axis, unit)):
                        record(finding)
                    elif op != "=" and (parsed := _parse_literal(rhs, axis.kind)):
                        # [axis, (low, text), (high, text)]
                        entry = bounds.setdefault((tname, cname), [axis, None, None])
                        side = 1 if op.startswith(">") else 2
                        current = entry[side]
                        if current is None or (parsed[0] > current[0] if side == 1 else parsed[0] < current[0]):
                            entry[side] = (parsed[0], f"{cname} {op} {parsed[1]}")
            elif isinstance(cond, exp.Between) and isinstance(cond.this, exp.Column):
                if resolved := _resolve_axis(cond.this, aliases):
                    tname, cname, axis, _ = resolved
                    record(_check_between(tname, cname, cond.args["low"], cond.args["high"], axis))
            elif isinstance(cond, exp.In) and isinstance(cond.this, exp.Column) and cond.expressions:
                if resolved := _resolve_axis(cond.this, aliases):
                    tname, cname, axis, unit = resolved
                    for item in cond.expressions:
                        record(_check_scalar_comparison(tname, cname, "=", item, axis, unit))
        for (tname, cname), (axis, low, high) in bounds.items():
            if low is not None and high is not None and low[0] <= high[0]:
                # Both ends taken as inclusive, so a strict bound on a grid point is not flagged
                record(_grid_miss(tname, cname, f"{low[1]} AND {high[1]}", low[0], high[0], axis))
    return findings
