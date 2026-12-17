# Global Transport Corridor & Hub Geospatial Analysis

This example demonstrates how to use **Lumen AI** with real-world, publicly hosted geospatial datasets (`LineString` rail corridors and `Point` airport hubs) joined with large-scale tabular operational metadata.

## Datasets (Public Domain)

All datasets are fetched automatically from public URLs via `download_data.py` (not committed to the repository):

- **`railroads.geojson`** ([Natural Earth 1:10m Railroads](https://github.com/nvkelso/natural-earth-vector)) — Global rail corridor networks represented as `LineString` geometries (25,413 features).
- **`airports_hubs.geojson`** ([Natural Earth 1:10m Airports](https://github.com/nvkelso/natural-earth-vector)) — Major global airport hubs represented as `Point` geometries (893 features) with `iata_code`, `type`, `name`, and `scalerank`.
- **`airports_metrics.csv`** ([OurAirports Open Data](https://ourairports.com/data/)) — Tabular airport operational metadata (86,517 rows) including `iata_code`, `elevation_ft`, `iso_country`, `continent`, `type`, and `name`, joinable with `airports_hubs.geojson` on `iata_code`.

## Prerequisites

Install `geopandas` so Lumen AI can load `.geojson` files:

```bash
pip install geopandas
```

## How to Run

1. Download the public datasets into the local `data/` directory:

```bash
python examples/ai/route_corridor_analysis/download_data.py
```

2. Launch Lumen AI with all three datasets:

```bash
lumen-ai serve examples/ai/route_corridor_analysis/data/railroads.geojson \
  examples/ai/route_corridor_analysis/data/airports_hubs.geojson \
  examples/ai/route_corridor_analysis/data/airports_metrics.csv \
  --provider kilo --show
```

*(You can replace `--provider kilo` with any configured LLM provider such as `openai`, `anthropic`, or `groq`.)*

## Sample Prompts

Try these prompts in the Lumen AI chat interface (start a **New Exploration** for each prompt):

1. `Show a bar chart of the top 10 countries by total number of airports in airports_metrics`
2. `Plot airports_hubs on a map colored by type`
3. `Plot a sample of 2000 railroads on a map colored by category`
4. `Join airports_hubs and airports_metrics on iata_code and show the top 15 highest-elevation airports`
