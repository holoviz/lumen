# Regional Choropleth Example

Generates a choropleth map from regional boundary geometries (`regions.geojson`) and regional metrics (`state_metrics.csv`).

## 1. Prepare the Merged Dataset

```powershell
python examples\ai\regional_choropleth\prepare_data.py
```

This joins `regions.geojson` and `state_metrics.csv` on `region_name` into `regional_literacy.geojson` so attributes and geometry travel together in one geospatial source.

## 2. Launch Lumen AI

```powershell
lumen-ai serve examples\ai\regional_choropleth\regional_literacy.geojson --provider kilo --show
```

## 3. Prompt Example

Once the UI shows **1 source connected**, send:

```text
Create a choropleth map of regional_literacy colored by literacy_rate, showing region_name on hover.
```