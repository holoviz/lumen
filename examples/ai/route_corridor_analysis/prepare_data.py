"""Generate lightweight, self-contained geospatial route & hub datasets for Lumen AI."""

import csv
import json
from pathlib import Path

DATA_DIR = Path(__file__).parent

ROUTES = [
    {
        "route_id": "R01",
        "route_name": "West Coast Freight Corridor",
        "corridor_type": "Highway",
        "region": "West",
        "status": "Active",
        "coordinates": [
            [-122.3321, 47.6062],  # Seattle
            [-122.6765, 45.5152],  # Portland
            [-122.4194, 37.7749],  # San Francisco
            [-118.2437, 34.0522],  # Los Angeles
        ],
    },
    {
        "route_id": "R02",
        "route_name": "Southwest Express Line",
        "corridor_type": "Rail",
        "region": "Southwest",
        "status": "Active",
        "coordinates": [
            [-118.2437, 34.0522],  # Los Angeles
            [-112.0740, 33.4484],  # Phoenix
            [-106.4850, 31.7619],  # El Paso
            [-96.7970, 32.7767],   # Dallas
        ],
    },
    {
        "route_id": "R03",
        "route_name": "Midwest Distribution Spine",
        "corridor_type": "Highway",
        "region": "Midwest",
        "status": "Active",
        "coordinates": [
            [-96.7970, 32.7767],   # Dallas
            [-94.5786, 39.0997],   # Kansas City
            [-87.6298, 41.8781],   # Chicago
            [-83.0458, 42.3314],   # Detroit
        ],
    },
    {
        "route_id": "R04",
        "route_name": "Northeast Atlantic Corridor",
        "corridor_type": "Rail",
        "region": "Northeast",
        "status": "Active",
        "coordinates": [
            [-77.0369, 38.9072],   # Washington DC
            [-75.1652, 39.9526],   # Philadelphia
            [-74.0060, 40.7128],   # New York
            [-71.0589, 42.3601],   # Boston
        ],
    },
    {
        "route_id": "R05",
        "route_name": "Trans-Continental Link",
        "corridor_type": "Rail",
        "region": "Cross-Country",
        "status": "Active",
        "coordinates": [
            [-122.4194, 37.7749],  # San Francisco
            [-104.9903, 39.7392],  # Denver
            [-87.6298, 41.8781],   # Chicago
            [-74.0060, 40.7128],   # New York
        ],
    },
    {
        "route_id": "R06",
        "route_name": "Southeast Gulf Route",
        "corridor_type": "Highway",
        "region": "Southeast",
        "status": "Maintenance",
        "coordinates": [
            [-95.3698, 29.7604],   # Houston
            [-90.0715, 29.9511],   # New Orleans
            [-84.3880, 33.7490],   # Atlanta
            [-80.1918, 25.7617],   # Miami
        ],
    },
]

HUBS = [
    {"hub_id": "H01", "hub_name": "Seattle Port Hub", "city": "Seattle", "capacity_tons": 18000, "coords": [-122.3321, 47.6062]},
    {"hub_id": "H02", "hub_name": "Bay Area Terminal", "city": "San Francisco", "capacity_tons": 22000, "coords": [-122.4194, 37.7749]},
    {"hub_id": "H03", "hub_name": "LA Intermodal Center", "city": "Los Angeles", "capacity_tons": 31000, "coords": [-118.2437, 34.0522]},
    {"hub_id": "H04", "hub_name": "Denver Mountain Depot", "city": "Denver", "capacity_tons": 14500, "coords": [-104.9903, 39.7392]},
    {"hub_id": "H05", "hub_name": "Dallas Central Hub", "city": "Dallas", "capacity_tons": 26000, "coords": [-96.7970, 32.7767]},
    {"hub_id": "H06", "hub_name": "Chicago Freight Nexus", "city": "Chicago", "capacity_tons": 34000, "coords": [-87.6298, 41.8781]},
    {"hub_id": "H07", "hub_name": "Atlanta Logistics Park", "city": "Atlanta", "capacity_tons": 24000, "coords": [-84.3880, 33.7490]},
    {"hub_id": "H08", "hub_name": "NY Metro Terminal", "city": "New York", "capacity_tons": 29500, "coords": [-74.0060, 40.7128]},
]

METRICS = [
    {"route_id": "R01", "daily_shipments": 420, "avg_transit_hours": 22.5, "cost_per_km_usd": 2.45, "on_time_pct": 94.2},
    {"route_id": "R02", "daily_shipments": 310, "avg_transit_hours": 28.0, "cost_per_km_usd": 1.95, "on_time_pct": 96.5},
    {"route_id": "R03", "daily_shipments": 510, "avg_transit_hours": 19.5, "cost_per_km_usd": 2.30, "on_time_pct": 91.8},
    {"route_id": "R04", "daily_shipments": 640, "avg_transit_hours": 9.0,  "cost_per_km_usd": 2.85, "on_time_pct": 97.1},
    {"route_id": "R05", "daily_shipments": 275, "avg_transit_hours": 54.0, "cost_per_km_usd": 1.70, "on_time_pct": 93.4},
    {"route_id": "R06", "daily_shipments": 230, "avg_transit_hours": 26.5, "cost_per_km_usd": 2.55, "on_time_pct": 86.0},
]


def write_routes_geojson() -> None:
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "route_id": r["route_id"],
                    "route_name": r["route_name"],
                    "corridor_type": r["corridor_type"],
                    "region": r["region"],
                    "status": r["status"],
                },
                "geometry": {
                    "type": "LineString",
                    "coordinates": r["coordinates"],
                },
            }
            for r in ROUTES
        ],
    }
    (DATA_DIR / "routes.geojson").write_text(json.dumps(geojson, indent=2), encoding="utf-8")


def write_hubs_geojson() -> None:
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "hub_id": h["hub_id"],
                    "hub_name": h["hub_name"],
                    "city": h["city"],
                    "capacity_tons": h["capacity_tons"],
                },
                "geometry": {
                    "type": "Point",
                    "coordinates": h["coords"],
                },
            }
            for h in HUBS
        ],
    }
    (DATA_DIR / "hubs.geojson").write_text(json.dumps(geojson, indent=2), encoding="utf-8")


def write_metrics_csv() -> None:
    with (DATA_DIR / "route_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["route_id", "daily_shipments", "avg_transit_hours", "cost_per_km_usd", "on_time_pct"],
        )
        writer.writeheader()
        writer.writerows(METRICS)


if __name__ == "__main__":
    write_routes_geojson()
    write_hubs_geojson()
    write_metrics_csv()
    print(f"Generated routes.geojson, hubs.geojson, and route_metrics.csv in {DATA_DIR}")