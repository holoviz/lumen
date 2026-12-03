from pathlib import Path
import geopandas as gpd
import pandas as pd


def build_merged_geojson() -> Path:
    base_dir = Path(__file__).resolve().parent
    regions_path = base_dir / "regions.geojson"
    metrics_path = base_dir / "state_metrics.csv"
    output_path = base_dir / "regional_literacy.geojson"

    regions = gpd.read_file(regions_path)
    metrics = pd.read_csv(metrics_path)
    merged = regions.merge(metrics, on="region_name")
    merged.to_file(output_path, driver="GeoJSON")
    return output_path


if __name__ == "__main__":
    out = build_merged_geojson()
    print(f"Wrote merged GeoJSON to {out}")