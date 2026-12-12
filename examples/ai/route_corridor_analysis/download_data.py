"""Download public geospatial and tabular datasets for the Lumen AI example."""

from pathlib import Path
from urllib.request import urlretrieve

DATASETS = {
    "railroads.geojson": (
        "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/"
        "master/geojson/ne_10m_railroads.geojson"
    ),
    "airports_hubs.geojson": (
        "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/"
        "master/geojson/ne_10m_airports.geojson"
    ),
    "airports_metrics.csv": (
        "https://davidmegginson.github.io/ourairports-data/airports.csv"
    ),
}


def download_datasets(output_dir: Path) -> None:
    """Fetch datasets from verified public URLs if not already cached locally."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, url in DATASETS.items():
        destination = output_dir / filename
        if destination.exists():
            size_mb = destination.stat().st_size / (1024 * 1024)
            print(f"[skip] {destination} already exists ({size_mb:.2f} MB)")
            continue
        print(f"[downloading] {filename} from {url} ...")
        urlretrieve(url, destination)
        size_mb = destination.stat().st_size / (1024 * 1024)
        print(f"[done] Saved {destination} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parent / "data"
    download_datasets(data_dir)
