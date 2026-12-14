"""
Rebuild the Parquet files in data/flights and the SQLite file data/weather.db from the nycflights13 R package (CC0).

The committed files were made with this script; run it only to rebuild them:

    pip install rdata pandas pyarrow
    python prepare_data.py
"""
import sqlite3
import sys
import tempfile
import urllib.request

from pathlib import Path

import pandas as pd

BASE = "https://github.com/tidyverse/nycflights13/raw/main/data/{}.rda"
HERE = Path(__file__).parent
NA_INT = -(2**31)


def read_rda(name: str, folder: Path) -> pd.DataFrame:
    import rdata

    path = folder / f"{name}.rda"
    urllib.request.urlretrieve(BASE.format(name), path)
    try:
        return rdata.read_rda(path)[name]
    except AttributeError:
        return rdata.conversion.convert(rdata.parser.parse_file(path))[name]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame(df).reset_index(drop=True).drop(columns=["time_hour"], errors="ignore")
    for column in df.columns:
        if pd.api.types.is_integer_dtype(df[column]):
            df[column] = df[column].astype("Int64").mask(df[column] == NA_INT)
    return df


def local_time(df: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(dict(year=df.year, month=df.month, day=df.day, hour=df.hour))


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        flights = clean(read_rda("flights", folder))
        flights["hour"] = flights["hour"].astype("Int64")
        flights["minute"] = flights["minute"].astype("Int64")
        flights.insert(3, "flight_date", pd.to_datetime(flights[["year", "month", "day"]]).dt.date)
        flights.insert(4, "scheduled_departure", local_time(flights) + pd.to_timedelta(flights.minute, unit="m"))
        flights["cancelled"] = flights["dep_time"].isna()
        flights.to_parquet(HERE / "data/flights/flights.parquet", compression="zstd", index=False)

        for name in ("airlines", "airports", "planes"):
            frame = clean(read_rda(name, folder))
            frame.to_parquet(HERE / f"data/flights/{name}.parquet", compression="zstd", index=False)

        weather = clean(read_rda("weather", folder))
        weather["hour"] = weather["hour"].astype("Int64")
        weather.insert(1, "observed_at", local_time(weather))
        weather["observed_at"] = weather["observed_at"].dt.strftime("%Y-%m-%d %H:%M:%S")
        path = HERE / "data/weather.db"
        path.unlink(missing_ok=True)
        with sqlite3.connect(path) as connection:
            weather.to_sql("weather", connection, index=False)
            connection.execute("CREATE INDEX weather_origin_time ON weather (origin, observed_at)")


if __name__ == "__main__":
    sys.exit(main())
