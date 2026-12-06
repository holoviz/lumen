# Route & Corridor Geospatial Analysis

This example demonstrates how to use **Lumen AI** with geospatial data (`LineString` and `Point` geometries) alongside tabular operational metrics for freight route and logistics hub analysis.

## Dataset

- **`routes.geojson`** — Freight corridor routes represented as GeoJSON `LineString` features (`route_id`, `corridor_type`, etc.).
- **`hubs.geojson`** — Logistics hubs represented as GeoJSON `Point` features.
- **`route_metrics.csv`** — Operational performance metrics per route (`route_id`, `daily_shipments`, `cost_per_km`, `on_time_pct`, `status`, etc.) for joining with spatial data.

## Prerequisites

Install `geopandas` so Lumen AI can load `.geojson` files:

```bash
pip install geopandas
```

## How to Run

Launch Lumen AI with all three files:

```bash
lumen-ai serve examples/ai/route_corridor_analysis/routes.geojson \
  examples/ai/route_corridor_analysis/hubs.geojson \
  examples/ai/route_corridor_analysis/route_metrics.csv \
  --provider kilo --show
```

*(You can replace `--provider kilo` with any configured LLM provider such as `openai`, `anthropic`, or `groq`.)*

## Sample Prompts

Try these prompts in the Lumen AI chat interface:

1. `Show a bar chart of daily_shipments by route_id`
2. `Plot routes on a map colored by corridor_type`
3. `Plot hubs on a map`
4. `Join routes and route_metrics on route_id`