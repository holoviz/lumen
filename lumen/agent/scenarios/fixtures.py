"""
Small synthetic tables the scenarios run on, generated deterministically so
nothing large is committed. Each one keeps the trap a playtest fell into on
the real data: a project-level column repeated on every turbine row, place
names stored as ``, CA`` rather than ``California``, and a date column whose
last month is not the current one. The gridded fixtures are small xarray
datasets, read through ``XArraySQLSource`` as an app reads NetCDF or Zarr.
"""
from __future__ import annotations

import functools

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from ...sources.base import Source
from ...sources.duckdb import DuckDBSource

STATES = [
    ("TX", "Texas", "South"), ("IA", "Iowa", "Midwest"), ("OK", "Oklahoma", "South"),
    ("KS", "Kansas", "Midwest"), ("IL", "Illinois", "Midwest"), ("CA", "California", "West"),
    ("MN", "Minnesota", "Midwest"), ("CO", "Colorado", "West"), ("WY", "Wyoming", "West"),
    ("OR", "Oregon", "West"), ("WA", "Washington", "West"), ("IN", "Indiana", "Midwest"),
    ("ND", "North Dakota", "Midwest"), ("NM", "New Mexico", "West"), ("NY", "New York", "Northeast"),
    ("PA", "Pennsylvania", "Northeast"), ("ME", "Maine", "Northeast"), ("SD", "South Dakota", "Midwest"),
    ("NE", "Nebraska", "Midwest"), ("MT", "Montana", "West"), ("ID", "Idaho", "West"),
    ("MI", "Michigan", "Midwest"), ("OH", "Ohio", "Midwest"), ("VT", "Vermont", "Northeast"),
]
MANUFACTURERS = [
    "GE Wind", "Vestas", "Siemens", "Gamesa", "Nordex", "Suzlon", "Mitsubishi", "Acciona", "Clipper",
    "REpower", "Goldwind", "Senvion", "Enercon", "Bonus", "NEG Micon", "Zond", "DeWind", "Kenetech",
]
# Centroids the turbine coordinates scatter around, by state.
CENTROIDS = {
    "TX": (-99.3, 31.5), "IA": (-93.5, 42.0), "OK": (-97.5, 35.6), "KS": (-98.4, 38.5), "IL": (-89.2, 40.0),
    "CA": (-119.5, 36.5), "MN": (-94.3, 46.0), "CO": (-105.5, 39.0), "WY": (-107.5, 43.0), "OR": (-120.5, 44.0),
    "WA": (-120.5, 47.4), "IN": (-86.3, 40.0), "ND": (-100.5, 47.5), "NM": (-106.1, 34.4), "NY": (-75.5, 42.9),
    "PA": (-77.6, 40.9), "ME": (-69.2, 45.3), "SD": (-100.2, 44.4), "NE": (-99.8, 41.5), "MT": (-109.6, 47.0),
    "ID": (-114.6, 44.4), "MI": (-84.7, 43.6), "OH": (-82.8, 40.3), "VT": (-72.7, 44.0),
}


@functools.cache
def turbines() -> pd.DataFrame:
    """
    One row per turbine, like the USGS wind turbine database. ``p_cap`` is
    the project's capacity in MW, the same on every turbine row of the
    project, so summing it over rows overcounts by the project's turbine
    count; ``t_cap`` is the turbine's own capacity in kW.
    """
    rng = np.random.default_rng(7)
    rows = []
    case_id = 3000000
    weights = np.linspace(3.0, 0.4, len(STATES))
    weights /= weights.sum()
    for project in range(90):
        state = STATES[rng.choice(len(STATES), p=weights)][0]
        year = int(rng.integers(1999, 2023))
        count = int(rng.integers(3, 18))
        t_cap = int(rng.choice([1000, 1500, 1650, 2000, 2300, 2500, 3000]))
        manufacturer = MANUFACTURERS[int(rng.integers(0, len(MANUFACTURERS)))]
        hub = round(float(rng.uniform(60, 110)), 1)
        x0, y0 = CENTROIDS[state]
        x0, y0 = x0 + rng.uniform(-1.5, 1.5), y0 + rng.uniform(-1.0, 1.0)
        name = f"{['North', 'South', 'East', 'West', 'Big', 'High', 'Red', 'Blue', 'Lone'][project % 9]} " \
               f"{['Ridge', 'Mesa', 'Prairie', 'Creek', 'Hills', 'Plains', 'Valley', 'Peak', 'Flats', 'Bluff'][project // 9]}"
        for _ in range(count):
            case_id += int(rng.integers(1, 40))
            rows.append({
                "case_id": case_id, "t_state": state, "p_name": name, "p_year": year, "p_tnum": count,
                "p_cap": count * t_cap / 1000, "t_manu": manufacturer, "t_cap": t_cap, "t_hh": hub,
                "xlong": round(x0 + float(rng.normal(0, 0.05)), 4), "ylat": round(y0 + float(rng.normal(0, 0.05)), 4),
            })
    return pd.DataFrame(rows)


@functools.cache
def states() -> pd.DataFrame:
    """US states with their census region, for joins to the turbines."""
    return pd.DataFrame(STATES, columns=["state", "name", "region"])


@functools.cache
def penguins() -> pd.DataFrame:
    """Palmer-penguins-like measurements; a few rows miss their sex or body mass, which a count must keep."""
    rng = np.random.default_rng(11)
    shapes = {
        "Adelie": (50, ["Torgersen", "Biscoe", "Dream"], 38.8, 18.3, 190, 3700),
        "Gentoo": (40, ["Biscoe"], 47.5, 15.0, 217, 5080),
        "Chinstrap": (30, ["Dream"], 48.8, 18.4, 196, 3730),
    }
    rows = []
    for species, (count, islands, bill, depth, flipper, mass) in shapes.items():
        for i in range(count):
            sex = "male" if i % 2 else "female"
            shift = 1 if sex == "male" else -1
            rows.append({
                "species": species, "island": islands[i % len(islands)],
                "bill_length_mm": round(bill + shift + float(rng.normal(0, 2.0)), 1),
                "bill_depth_mm": round(depth + shift * 0.6 + float(rng.normal(0, 0.8)), 1),
                "flipper_length_mm": float(round(flipper + shift * 3 + float(rng.normal(0, 5)))),
                "body_mass_g": float(round(mass + shift * 300 + float(rng.normal(0, 250)), -1)),
                "sex": sex, "year": 2007 + i % 3,
            })
    frame = pd.DataFrame(rows)
    frame.loc[[3, 61, 100], "sex"] = None
    frame.loc[[17, 88], ["body_mass_g", "flipper_length_mm"]] = np.nan
    return frame


PLACES = [
    ("{d} km NE of Ridgecrest, CA", 0.13), ("{d} km W of Petrolia, CA", 0.05), ("{d} km SE of Anza, CA", 0.05),
    ("Northern California", 0.01), ("offshore Northern California", 0.01),
    ("{d} km S of Adak, Alaska", 0.18), ("{d} km NW of Anchorage, Alaska", 0.07),
    ("{d} km N of Pahala, Hawaii", 0.08), ("{d} km E of Hawthorne, NV", 0.06),
    ("Puerto Rico region", 0.06), ("{d} km SW of Tonopah, Nevada", 0.05),
    ("{d} km WNW of Ferndale, CA", 0.04), ("{d} km S of Volcano, Hawaii", 0.05),
    ("Fiji region", 0.06), ("{d} km ESE of Lima, Peru", 0.04), ("south of the Kermadec Islands", 0.06),
]
NETWORKS = {"CA": "ci", "California": "nc", "Alaska": "ak", "Hawaii": "hv", "NV": "nn", "Nevada": "nn"}


@functools.cache
def quakes() -> pd.DataFrame:
    """
    Earthquakes of 2024 and 2025 with USGS-style place strings: most
    California events are stored as ``..., CA``, a few as ``California``;
    the last event is on 2025-12-31.
    """
    rng = np.random.default_rng(23)
    weights = np.array([w for _, w in PLACES])
    weights /= weights.sum()
    start = datetime(2024, 1, 1)
    span = (datetime(2025, 12, 31, 23, 0) - start).total_seconds()
    rows = []
    for i in range(900):
        template = PLACES[rng.choice(len(PLACES), p=weights)][0]
        place = template.format(d=int(rng.integers(2, 80)))
        at = start + timedelta(seconds=float(rng.uniform(0, span)))
        net = next((code for key, code in NETWORKS.items() if place.endswith(key) or key in place), "us")
        roll = rng.random()
        kind = "earthquake" if roll < 0.94 else ("quarry blast" if roll < 0.98 else "explosion")
        rows.append({
            "time": at.replace(microsecond=0), "latitude": round(float(rng.uniform(-30, 62)), 3),
            "longitude": round(float(rng.uniform(-180, -60)), 3), "depth": round(float(rng.gamma(2.0, 12.0)), 2),
            "mag": round(4.0 + float(rng.exponential(0.45)), 2), "net": net, "place": place, "type": kind,
            "id": f"{net}{70000000 + i}",
        })
    rows.append({**rows[-1], "time": datetime(2025, 12, 31, 22, 15), "id": "us79999999"})
    frame = pd.DataFrame(rows).sort_values("time", ignore_index=True)
    frame["time"] = pd.to_datetime(frame["time"]).astype("datetime64[us]")
    return frame


AIRPORTS = [("EWR", "Newark Liberty Intl"), ("JFK", "John F Kennedy Intl"), ("LGA", "La Guardia")]
# Departures per destination from each origin, in order. JFK's fifth busiest, SJU, is missing from
# the airports table, so a ranking that joins it inner drops it.
DESTINATIONS = {
    "EWR": {"ORD": 160, "ATL": 150, "SFO": 140, "LAX": 120, "BOS": 110, "MCO": 100, "IAH": 90, "DFW": 80},
    "JFK": {"LAX": 170, "SFO": 150, "BOS": 130, "MCO": 120, "SJU": 110, "FLL": 100, "ATL": 60, "ORD": 50},
    "LGA": {"ATL": 70, "ORD": 60, "DFW": 40, "MIA": 30, "BOS": 20},
}
DEST_NAMES = {
    "ORD": "Chicago Ohare Intl", "ATL": "Hartsfield Jackson Atlanta Intl", "SFO": "San Francisco Intl",
    "LAX": "Los Angeles Intl", "BOS": "General Edward Lawrence Logan Intl", "MCO": "Orlando Intl",
    "IAH": "George Bush Intercontinental", "DFW": "Dallas Fort Worth Intl", "FLL": "Fort Lauderdale Hollywood Intl",
    "MIA": "Miami Intl",
}
# Mean departure delay in minutes by origin; summer flights are later.
ORIGIN_DELAY = {"EWR": 14.0, "JFK": 11.0, "LGA": 32.0}
CARRIERS = {"UA": ("United Air Lines Inc.", 5.0), "B6": ("JetBlue Airways", 3.0), "DL": ("Delta Air Lines Inc.", 0.0),
            "AA": ("American Airlines Inc.", 1.0), "EV": ("ExpressJet Airlines Inc.", 8.0),
            "OO": ("SkyWest Airlines Inc.", 0.0)}


@functools.cache
def flights() -> pd.DataFrame:
    """
    Departures from the three New York airports in 2013, like nycflights13:
    the airports differ in volume and delay, so the mean over flights is not
    the mean of the airports' means; summer (June to August) runs later than
    the year; SkyWest (OO) flew six summer flights with long delays, the
    highest mean of any airline but from too few flights to rank it. A cancelled
    flight has no delay.
    """
    rng = np.random.default_rng(31)
    rows = []
    volume = [c for c in CARRIERS if c != "OO"]
    for origin, destinations in DESTINATIONS.items():
        for dest, count in destinations.items():
            for _ in range(count):
                day = datetime(2013, 1, 1) + timedelta(days=int(rng.integers(0, 365)))
                summer = day.month in (6, 7, 8)
                carrier = volume[int(rng.integers(0, len(volume)))]
                delay = ORIGIN_DELAY[origin] + CARRIERS[carrier][1] + (12.0 if summer else 0.0) + float(rng.normal(0, 9))
                cancelled = bool(rng.random() < 0.02)
                rows.append({"flight_date": day.date(), "origin": origin, "dest": dest, "carrier": carrier,
                             "dep_delay": np.nan if cancelled else round(delay), "cancelled": cancelled})
    for i, delay in enumerate([41, 95, 58, 77, 36, 71]):
        rows.append({"flight_date": datetime(2013, 7, 3 + 5 * i).date(), "origin": "EWR", "dest": "ORD",
                     "carrier": "OO", "dep_delay": delay, "cancelled": False})
    frame = pd.DataFrame(rows).sort_values(["flight_date", "origin", "dest"], ignore_index=True)
    frame["flight_date"] = pd.to_datetime(frame["flight_date"]).astype("datetime64[us]").dt.normalize()
    frame["dep_delay"] = frame["dep_delay"].astype(float)
    return frame


@functools.cache
def airports() -> pd.DataFrame:
    """The airports by FAA code, without the Caribbean ones (SJU), as nycflights13's airports table."""
    names = dict(AIRPORTS) | DEST_NAMES
    return pd.DataFrame(sorted(names.items()), columns=["faa", "name"])


@functools.cache
def carriers() -> pd.DataFrame:
    return pd.DataFrame([(code, name) for code, (name, _) in CARRIERS.items()], columns=["carrier", "name"])


@functools.cache
def temperature_grid():
    """
    Daily 2 m temperature in °C over four days on a one-degree grid, 6
    latitudes by 8 longitudes: colder to the north, with a warm spot that
    moves a degree east each day, so each day's field differs from the
    mean over the days.
    """
    import xarray as xr

    times = pd.date_range("2024-07-01", periods=4, freq="D")
    lats = np.arange(40.0, 46.0)
    lons = np.arange(0.0, 8.0)
    day, lat, lon = np.meshgrid(np.arange(len(times)), lats, lons, indexing="ij")
    warm = 6.0 * np.exp(-((lon - 1.0 - day) ** 2 + (lat - 42.0) ** 2) / 2.0)
    t2m = np.round(24.0 - 0.8 * (lat - 40.0) + warm, 1)
    return xr.Dataset(
        {"t2m": (("time", "lat", "lon"), t2m, {"long_name": "2 m temperature", "units": "degC"})},
        coords={
            "time": times,
            "lat": ("lat", lats, {"units": "degrees_north"}),
            "lon": ("lon", lons, {"units": "degrees_east"}),
        },
    )


# Gridded fixtures, each a dataset whose variables are its tables.
GRIDDED = {"temperature": temperature_grid}

# Each fixture's tables, by table name.
FIXTURES = {
    "turbines": lambda: {"turbines": turbines()},
    "turbines_states": lambda: {"turbines": turbines(), "states": states()},
    "penguins": lambda: {"penguins": penguins()},
    "quakes": lambda: {"quakes": quakes()},
    "flights": lambda: {"flights": flights(), "airports": airports(), "carriers": carriers()},
}

# The turbines' metrics, as a FlowDash project file declares them; the session's source node is ``data``.
TURBINE_METRICS = """\
metrics:
  capacity:
    description: Installed wind capacity, from the turbine table.
    source: data
    table: turbines
    measures:
      capacity_mw: {expr: "SUM(t_cap) / 1000.0", format: ",.1f", description: Rated capacity in MW}
      turbines: {expr: "COUNT(*)", format: ",", description: Number of turbines}
    dimensions:
      state: {column: t_state, description: Two-letter state code}
      year: {column: p_year, description: Year the project came online}
"""
# The project file of the metrics scenarios: the share of capacity by state, capacity by year
# (``capacity`` above) and capacity by census region, which joins the states table.
CAPACITY_SHARE_SQL = (
    "SELECT state, capacity_share FROM (SELECT t_state AS state, SUM(t_cap) / SUM(SUM(t_cap)) OVER () AS capacity_share "
    "FROM turbines GROUP BY t_state) AS shares WHERE :state = '' OR state = :state"
)
REGIONAL_CAPACITY_SQL = (
    "SELECT region, SUM(t_cap) / 1000.0 AS capacity_mw FROM turbines JOIN states ON turbines.t_state = states.state "
    "GROUP BY region"
)
WIND_METRICS = TURBINE_METRICS + f"""\
  capacity_share:
    description: Each state's share of the national installed wind capacity, as a fraction of 1.
    source: data
    sql: {CAPACITY_SHARE_SQL}
    parameters:
      state: {{type: string, default: "", description: Two-letter state code; empty for every state}}
  regional_capacity:
    description: Installed wind capacity in MW by US census region.
    source: data
    sql: {REGIONAL_CAPACITY_SQL}
"""
# The flights' metrics as demo Y's project file had them when the assistant fell into its traps:
# the only date handle is a time dimension, and the routes ranking joins the airports inner.
BUSIEST_ROUTES_SQL = (
    "SELECT f.dest, a.name AS destination, COUNT(*) AS flights FROM flights AS f JOIN airports AS a ON f.dest = a.faa "
    "WHERE f.origin = :origin GROUP BY f.dest, a.name ORDER BY flights DESC"
)
FLIGHT_METRICS = f"""\
metrics:
  departures:
    description: Departures from the New York airports in 2013.
    source: data
    table: flights
    measures:
      flights: {{expr: "COUNT(*)", format: ",", description: Number of departures}}
      mean_delay: {{expr: "AVG(dep_delay)", format: ",.1f", description: Mean departure delay in minutes}}
    dimensions:
      origin: {{column: origin, description: Origin airport code}}
      carrier: {{column: carrier, description: Two-letter airline code}}
      date: {{column: flight_date, type: time, grains: [day, month]}}
  busiest_routes:
    description: Destinations by number of departures from an origin airport.
    source: data
    sql: {BUSIEST_ROUTES_SQL}
    parameters:
      origin: {{type: string, default: JFK, description: Origin airport code}}
"""
METRICS = {"turbines": TURBINE_METRICS, "wind": WIND_METRICS, "flights": FLIGHT_METRICS}


def fixture_source(name: str) -> Source:
    """
    A fresh in-memory DuckDB source holding the fixture's tables, or for a
    gridded fixture an ``XArraySQLSource`` of its dataset on DuckDB,
    single-threaded so row order is stable.
    """
    if name in GRIDDED:
        from ...sources.xarray_sql import XArraySQLSource

        source = XArraySQLSource.from_dataset(GRIDDED[name](), sql_engine="duckdb")
        source._ctx._connection.execute("SET threads TO 1")
        return source
    try:
        tables = FIXTURES[name]()
    except KeyError:
        raise ValueError(f"Unknown scenario fixture {name!r}; one of {sorted([*FIXTURES, *GRIDDED])}") from None
    source = DuckDBSource.from_df({table: frame.copy() for table, frame in tables.items()})
    source._connection.execute("SET threads TO 1")
    return source


def fixture_metrics(name: str | None) -> object | None:
    """The metrics of a project file in ``METRICS``, by name, or None."""
    if name is None:
        return None
    from ...flowdash.metrics import read_metrics
    from ...flowdash.project import parse_project

    return read_metrics(parse_project(METRICS[name], "flowdash.yaml"))
