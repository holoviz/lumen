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

    regions["_join_key"] = regions["region_name"].astype(str).str.strip().str.lower()
    metrics["_join_key"] = metrics["region_name"].astype(str).str.strip().str.lower()

    missing_in_metrics = set(regions["_join_key"]) - set(metrics["_join_key"])
    missing_in_regions = set(metrics["_join_key"]) - set(regions["_join_key"])
    if missing_in_metrics or missing_in_regions:
        raise ValueError(
            f"Region key mismatch — missing in CSV: {sorted(missing_in_metrics)}, "
            f"missing in GeoJSON: {sorted(missing_in_regions)}"
        )

    metrics_trimmed = metrics.drop(columns=["region_name"])
    merged = regions.merge(metrics_trimmed, on="_join_key", how="inner").drop(columns=["_join_key"])
    merged.to_file(output_path, driver="GeoJSON")
    return output_path


if __name__ == "__main__":
    out = build_merged_geojson()
    print(f"Wrote merged GeoJSON to {out}")
