"""
A review of the SQL an LLM writes against maps and grids, for the mistakes
that run without error and give a wrong answer: distances and areas in
degrees, spatial joins without a spatial predicate, and temperatures
compared in the wrong unit.
"""
from __future__ import annotations

from dataclasses import dataclass, field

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


@dataclass
class TableFacts:
    """What the review needs to know about one table's columns."""

    #: Geometry columns and whether their CRS is geographic (degrees)
    geometry: dict[str, bool] = field(default_factory=dict)
    #: CF units of the columns that declare them
    units: dict[str, str] = field(default_factory=dict)
    #: (min, max) of each longitude column of a grid
    lon_range: dict[str, tuple[float, float]] = field(default_factory=dict)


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


def _number(node: exp.Expression | None) -> float | None:
    if isinstance(node, exp.Neg) and isinstance(node.this, exp.Literal) and node.this.is_number:
        return -float(node.this.this)
    if isinstance(node, exp.Literal) and node.is_number:
        return float(node.this)
    return None


def review_sql(sql: str, tables: dict[str, TableFacts], dialect: str | None = "duckdb") -> list[str]:
    """
    The problems found in a query, each as a sentence the LLM can act on:
    a buffer or distance in degrees on longitude and latitude, an area or
    length that comes out in degrees, a join of two geometry tables with no
    spatial predicate, and a Kelvin column compared with what looks like a
    Celsius value or the other way round. Empty when nothing is found or the
    query does not parse.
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
    findings += _unshifted_longitudes(tree, tables)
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


#: Functions that build a point, longitude first
_POINTS = ("ST_POINT", "STPOINT", "ST_MAKEPOINT", "ST_POINT2D", "ST_POINT3D", "ST_POINT4D")


def _unshifted_longitudes(tree: exp.Expression, tables: dict[str, TableFacts]) -> list[str]:
    """
    A point or cell envelope built from a 0 to 360 grid longitude and used
    against lon/lat geometry, which then matches nothing: the query returns
    no rows instead of failing.
    """
    aliases = {table.alias_or_name: table.name for table in tree.find_all(exp.Table)}
    # A CTE that passes a grid's longitude through unshifted counts as that grid
    for cte in tree.find_all(exp.CTE):
        sources = {table.name for table in cte.this.find_all(exp.Table)}
        if "360" not in cte.this.sql() and sources & set(tables):
            aliases[cte.alias] = next(iter(sources & set(tables)))
    aliases.update({name: aliases[target] for name, target in list(aliases.items()) if target in aliases and target != name})
    if not any(tables[name].geometry for name in set(aliases.values()) if name in tables):
        # Without geometry in the query a 0 to 360 point is fine
        return []
    wrapped = {
        (name, col) for name, facts in tables.items()
        for col, (_, high) in facts.lon_range.items() if high > 180
    }
    lons = []
    for node in tree.find_all(exp.Func):
        # Newer sqlglot parses ST_Point into its own expression (key stpoint), older as Anonymous
        name = _name(node) or node.key.upper()
        if name in _POINTS:
            # Longitude is the first argument
            lons.append(node.expressions[0] if isinstance(node, exp.Anonymous) else node.this)
        elif name == "ST_MAKEENVELOPE":
            # (min_lon, min_lat, max_lon, max_lat)
            lons += _args(node)[::2]
        elif name in ("ST_XMIN", "ST_XMAX") and isinstance(node.parent, (exp.Between, exp.Binary)):
            # A box test against a geometry's extent, e.g. lon BETWEEN ST_XMin(geom) AND ST_XMax(geom)
            lons += [side for side in node.parent.iter_expressions() if side is not node]
    findings, seen = [], set()
    for arg in lons:
        if "360" in arg.sql():
            continue
        for column in arg.find_all(exp.Column):
            table = aliases.get(column.table) if column.table else None
            hit = [(t, c) for t, c in wrapped if c == column.name and (table is None or t == table)]
            if hit and column.name not in seen and not (column.table and table is None):
                seen.add(column.name)
                findings.append(
                    f"{hit[0][0]}.{column.name} runs from 0 to 360 but the geometry uses -180 to 180, so this "
                    f"point or cell matches no polygon and the query returns no rows. Use CASE WHEN {column.name} > 180 "
                    f"THEN {column.name} - 360 ELSE {column.name} END in place of {column.name}."
                )
    return findings
