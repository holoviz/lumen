# Regional Choropleth Example (`lumen-ai`)

A self-contained geospatial example demonstrating how to explore regional polygon boundaries and tabular metrics in **Lumen AI** using natural-language prompts and choropleth maps—without external API dependencies.

## Files

- `regions.geojson`: Lightweight illustrative regional polygon boundaries (`region_name`, `geometry`).
- `state_metrics.csv`: Sample regional metrics (`region_name`, `literacy_rate`, `population_millions`).
- `prepare_data.py`: Validates join keys and merges `regions.geojson` and `state_metrics.csv` into `regional_literacy.geojson`.
- `regional_literacy.geojson`: Combined GeoJSON containing both polygon geometries and regional metrics.

> **Note:** Both the polygon geometries and regional metric values in this sample dataset are illustrative figures provided for local testing.

## Why Merge Into a Single GeoJSON?

`prepare_data.py` joins the tabular CSV metrics into `regions.geojson` upfront so geometries and attributes live in a single data source, avoiding multi-source SQL catalog synchronization issues during choropleth generation.

## Quickstart

1. **Generate the merged GeoJSON:**

   ```bash
   python examples/ai/regional_choropleth/prepare_data.py
   ```

2. **Start Lumen AI:**

   ```bash
   lumen-ai serve examples/ai/regional_choropleth/regional_literacy.geojson --show
   ```

## Example Prompts

- **Base choropleth:** `Create a choropleth map of regional_literacy colored by literacy_rate, showing region_name and population_millions on hover.`
- **Threshold filter:** `Show a choropleth map of regions where literacy_rate is above 80.`
- **Population choropleth:** `Create a choropleth map colored by population_millions with region_name and literacy_rate in the tooltip.`
- **Top-N ranking:** `Which 3 regions have the highest literacy_rate? Show them in a table.`
- **Summary comparison:** `Compare the lowest literacy_rate regions against the overall average literacy_rate.`