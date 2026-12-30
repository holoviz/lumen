"""
A review of the SQL an LLM writes against maps and grids, for the mistakes
that run without error and give a wrong answer: distances and areas in
degrees, spatial joins without a spatial predicate, and temperatures
compared in the wrong unit.
"""
from __future__ import annotations

import asyncio

from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from typing import Any

import sqlglot

from sqlglot import exp

from ..transforms.sql import SQLLimit
from ..util import get_dataframe_schema
from .relations import (
    cte_binding, listed_reads, may_name, written_parts,
)
from .stats import get_stats_store
from .utils import results_by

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


#: Seconds a review waits for the columns of the tables it has no cached facts on
REVIEW_TIMEOUT = 5


def _schema_geometry(schema: dict[str, Any]) -> dict[str, bool]:
    return {
        column: bool(props.get("geographic")) for column, props in schema.items()
        if isinstance(props, dict) and props.get("format") == "geometry"
    }


def _cached_geometry(source: Any, table: str) -> dict[str, bool] | None:
    """
    The geometry columns of ``source``'s ``table`` and whether their CRS is
    geographic, from its cached stats or schema, so it costs no query; None
    when neither is cached.
    """
    stats = get_stats_store().get(source, table)
    if stats is not None:
        # GEOMETRY('EPSG:4326') and the like
        return {
            column.name: geographic_crs(column.type) for column in stats.columns
            if (column.type or "").upper().startswith("GEOMETRY")
        }
    try:
        schema = (source._get_schema_cache() or {}).get(table)
    except Exception:
        schema = None
    return _schema_geometry(schema) if isinstance(schema, dict) else None


def _units(source: Any, table: str) -> dict[str, str]:
    # Only gridded sources (XArraySQLSource) know their columns' CF units
    column_units = getattr(source, "column_units", None)
    return column_units(table) if callable(column_units) else {}


def table_facts(source: Any, tables: list[str]) -> dict[str, TableFacts]:
    """The geometry CRSs and CF units of ``source``'s ``tables`` that :func:`review_sql` checks a query against."""
    facts = {}
    for table in tables:
        geometry = _cached_geometry(source, table)
        if geometry is None:
            try:
                # One row is enough for the CRS; the full schema would scan the table
                geometry = _schema_geometry(source.get_schema(table, limit=1))
            except Exception:
                # The review is advice; a table it cannot describe is skipped
                continue
        facts[table] = TableFacts(geometry=geometry, units=_units(source, table))
    return facts


async def _probed_geometry(source: Any, sql: str, timeout: float) -> dict[str, bool]:
    """The geometry columns read from the first row that ``sql``, a one-row query of a table, returns."""
    frame = await source.execute_with_timeout(sql, timeout)
    # Describing the frame's columns reads its geometries, which may take a while
    schema = await asyncio.to_thread(get_dataframe_schema, frame)
    return _schema_geometry(schema["items"]["properties"])


def _known_facts(
    source: Any, tables: list[str],
) -> tuple[dict[str, dict | None], dict[str, str], dict[str, dict[str, str]]]:
    """
    The cached geometry of ``tables``, None for a table with none cached,
    the one-row query that reads the geometry of each of those, and the
    units of every table's columns. All may ask the source for its tables'
    SQL or read its cache from disk, so this runs off the event loop.
    """
    geometry, probes = {}, {}
    units = {table: _units(source, table) for table in tables}
    for table in tables:
        geometry[table] = _cached_geometry(source, table)
        if geometry[table] is None:
            try:
                probes[table] = SQLLimit(limit=1, read=source.dialect).apply(source.get_sql_expr(table))
            except Exception:
                continue
    return geometry, probes, units


async def source_table_facts(
    source: Any, tables: list[str], timeout: float = REVIEW_TIMEOUT,
) -> dict[str, TableFacts]:
    """
    :func:`table_facts` without blocking the event loop, for at most
    ``timeout`` seconds in all: cached stats and schemas are read and the
    tables without them probed, one row each, off the loop. A table not
    described in time is reviewed by its units alone. A source bound to one
    thread can only query inline, so only its cached schema is read.
    """
    if getattr(source, "_thread_bound", False):
        return _materialized_facts(source, tables)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    try:
        geometry, probes, units = await asyncio.wait_for(asyncio.to_thread(_known_facts, source, tables), timeout)
    except Exception:
        geometry, probes, units = dict.fromkeys(tables), {}, {}
    if probes and deadline > loop.time():
        found = await results_by(
            {table: _probed_geometry(source, sql, deadline - loop.time()) for table, sql in probes.items()}, deadline,
        )
        for table in probes:
            geometry[table] = found[table] if isinstance(found.get(table), dict) else None
    return {
        table: TableFacts(geometry=found or {}, units=units.get(table, {}))
        for table, found in geometry.items()
    }


def in_memory_schemas(source: Any) -> dict[str, Any]:
    """The schemas ``source`` holds in memory, which costs no query and reads no file."""
    cached = getattr(source, "_schema_cache", None)
    return cached if isinstance(cached, dict) else {}


def _materialized_facts(source: Any, tables: list[str]) -> dict[str, TableFacts]:
    """The geometry ``source``'s in-memory schemas hold on ``tables``, without asking the source anything else."""
    cached = in_memory_schemas(source)
    return {
        table: TableFacts(geometry=_schema_geometry(cached[table]), units={})
        for table in tables if isinstance(cached.get(table), dict)
    }


def _has_unpredicated_join(tree: exp.Expression) -> bool:
    """Whether any SELECT has a join without USING, an equality ON, or a spatial predicate."""
    for select in tree.find_all(exp.Select):
        joins = select.args.get("joins") or []
        from_ = select.args.get("from_") or select.args.get("from")
        if not joins or from_ is None or _spatial(select.args.get("where")):
            continue
        for join in joins:
            on, using = join.args.get("on"), join.args.get("using")
            if using or _spatial(on) or (on is not None and on.find(exp.EQ)):
                continue
            return True
    return False


def _review_shape(sql: str, source: Any) -> tuple[exp.Expression, str | None] | None:
    """
    ``sql`` parsed in the dialect to review it in, or None when the review
    could find nothing: the query does not parse, or calls no spatial
    function, has no unpredicated join and ``source`` knows no column units.
    It lists no tables, so it costs no query.
    """
    dialect = getattr(source, "dialect", None)
    read = None if dialect in (None, "any") else dialect
    try:
        tree = sqlglot.parse_one(sql, read=read)
    except Exception:
        return None
    spatial = any(
        (node.name if isinstance(node, exp.Anonymous) else node.sql_name()).upper().startswith("ST_")
        for node in tree.find_all(exp.Func)
    )
    if not (spatial or _has_unpredicated_join(tree) or callable(getattr(source, "column_units", None))):
        return None
    return tree, read


def _read_tables(tree: exp.Expression, tables: list[str], allowed: Collection[str] | None = None) -> list[str]:
    """
    Which of a source's ``tables`` the query ``tree`` reads, other than
    through a CTE that binds the name, of those in ``allowed``, lowercased,
    when given.
    """
    if allowed is not None:
        allowed = {name.lower() for name in allowed}
        tables = [table for table in tables if table.lower() in allowed]
    return sorted(listed_reads(tree, tables))


def _review_plan(sql: str, source: Any) -> tuple[exp.Expression, list[str], str | None] | None:
    """The parsed query, tables of ``source`` that ``sql`` reads and dialect, or None when the review could find nothing."""
    if (shape := _review_shape(sql, source)) is None:
        return None
    tree, read = shape
    try:
        read_tables = _read_tables(tree, source.get_tables())
    except Exception:
        return None
    return (tree, read_tables, read) if read_tables else None


def review_source_sql(sql: str, source: Any) -> list[str]:
    """
    :func:`review_sql` of a query against the tables it reads from
    ``source``; empty when it does not parse. Tables are only described
    when the review could find something: the query calls a spatial
    function or joins tables, or the source knows its columns' units.
    """
    if (plan := _review_plan(sql, source)) is None:
        return []
    tree, tables, _ = plan
    return _review_tree(tree, table_facts(source, tables))


async def areview_source_sql(
    sql: str, source: Any, timeout: float = REVIEW_TIMEOUT,
    allowed: Collection[str] | Callable[[list[str]], Collection[str]] | None = None,
    list_tables: Callable[[Any], list[str]] | None = None,
) -> list[str]:
    """
    :func:`review_source_sql` without blocking the event loop: the source's
    tables are listed once off the loop, e.g. by inspecting a database,
    with ``list_tables`` when given, and their columns read as
    :func:`source_table_facts` does, within one ``timeout`` for both. A
    query the review could find nothing in lists nothing. A source bound
    to one thread can only query inline, so it is reviewed against the
    tables its cached schema holds. Only the tables in ``allowed``,
    lowercased, are described when given: those the caller's session may
    read, or a function giving them of the listed tables.
    """
    if (shape := _review_shape(sql, source)) is None:
        return []
    tree, _ = shape
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    try:
        if getattr(source, "_thread_bound", False):
            listed = list(in_memory_schemas(source))
        else:
            listing = asyncio.to_thread(list_tables, source) if list_tables else asyncio.to_thread(source.get_tables)
            listed = await asyncio.wait_for(listing, timeout)
        if callable(allowed):
            allowed = allowed(listed)
    except Exception:
        return []
    if not (tables := _read_tables(tree, listed, allowed)):
        return []
    return _review_tree(tree, await source_table_facts(source, tables, max(deadline - loop.time(), 0)))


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
    return _review_tree(tree, tables)


def _review_tree(tree: exp.Expression, tables: dict[str, TableFacts]) -> list[str]:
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
    with_geometry = [name.lower() for name, facts in tables.items() if facts.geometry]

    def stored(table: exp.Expression) -> bool:
        # A table function, e.g. range(4), has no name to match a table by
        if not isinstance(table, exp.Table) or not isinstance(table.this, exp.Identifier):
            return False
        if not table.db and cte_binding(table) is not None:
            return False
        # A table listed qualified, e.g. geo.places, as listed_reads matches it
        parts = written_parts(table)
        qualified = ".".join(part for part in parts if part)
        return any(key == qualified or may_name(parts, key.split(".")) for key in with_geometry)

    findings = []
    for select in tree.find_all(exp.Select):
        joins = select.args.get("joins") or []
        # sqlglot 26 and later call it from_
        from_ = select.args.get("from_") or select.args.get("from")
        if not joins or from_ is None:
            continue
        first = from_.this
        if not stored(first):
            continue
        where = select.args.get("where")
        spatial_where = _spatial(where)
        for join in joins:
            other = join.this
            if not stored(other):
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
