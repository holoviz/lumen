"""Rectilinear grids in the rows a notebook question returned."""
from __future__ import annotations

import importlib.util
import math

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd

from ..pipeline import Pipeline
from ..sources.base import InMemorySource
from ..util import as_pandas
from ..views import hvPlotView

#: Above this many cells in one frame, rasterize rather than send a glyph per cell.
GRID_RASTERIZE_CELLS = 250_000


def large_grid(rows: int, steps: int) -> bool:
    return rows > GRID_RASTERIZE_CELLS * steps


def _calendar_dates(dataset, name: str, column: pd.Series) -> dict:
    """Look up CF dates by the timestamps or offsets xarray-sql gave the engine."""
    import xarray as xr

    times = dataset.indexes.get(name)
    if not isinstance(times, xr.CFTimeIndex) or not times.is_unique:
        return {}
    from xarray_sql import cftime

    units, calendar = cftime.encoding(dataset, name)
    if cftime.is_gregorian_like(calendar):
        keys = pd.to_datetime(cftime.to_microseconds(times.values), unit="us")
    else:
        keys = cftime.to_offsets(times.values, units, calendar)
    dates = dict(zip(keys, times, strict=True))
    # A query may have reused the coordinate's name for a derived key.
    return dates if column.isin(dates).all() else {}


@dataclass
class Grid:
    frame: pd.DataFrame
    x: str
    y: str
    time: str | None
    dates: dict

    @classmethod
    def from_pipeline(cls, pipeline: Pipeline) -> Grid | None:
        frame = as_pandas(pipeline.data)
        dims = {d.lower(): d for d in pipeline.source.dataset.dims if d in frame}
        for x, y in (("lon", "lat"), ("longitude", "latitude"), ("x", "y")):
            if x in dims and y in dims:
                x, y = dims[x], dims[y]
                break
        else:
            return None
        # SQL can replace time with a key such as CAST(time AS DATE) AS day.
        time = None
        candidates = frame.columns.drop([x, y])
        if len(candidates) > 1:  # Leave at least one column for the cell values.
            for name in candidates:
                kind = pd.api.types.infer_dtype(frame[name])
                if kind == "date":
                    frame = frame.assign(**{name: pd.to_datetime(frame[name])})
                if kind in ("date", "datetime", "datetime64") or name.lower() in ("time", "valid_time", "date", "day", "month", "year"):
                    time = name
                    break
        if set(dims.values()) - {x, y, time}:
            # Keep higher-dimensional results on the source's native dataset path.
            return None
        dates = _calendar_dates(pipeline.source.dataset, time, frame[time]) if time else {}
        return cls(frame, x, y, time, dates)

    @property
    def index(self) -> list[str]:
        return ([self.time] if self.time else []) + [self.y, self.x]

    @cached_property
    def sizes(self) -> dict[str, int]:
        return {name: self.frame[name].nunique() for name in self.index}

    def complete(self) -> bool:
        keys = self.frame[self.index]
        return (
            len(keys) > 0 and math.prod(self.sizes.values()) == len(keys)
            and not keys.isna().any().any() and not keys.duplicated().any()
        )

    def dataset(self):
        ds = self.frame.set_index(self.index).to_xarray()
        if self.dates:
            ds = ds.assign_coords({self.time: ds.indexes[self.time].map(self.dates)})
        return ds

    def view(self) -> hvPlotView | None:
        measures = self.frame.columns.difference(self.index)
        if len(measures) != 1 or not all(pd.api.types.is_numeric_dtype(self.frame[c]) for c in [self.x, self.y, *measures]):
            return None
        if any(self.sizes[c] < 2 or not np.isfinite(self.frame[c]).all() for c in (self.x, self.y)):
            return None
        steps = self.sizes[self.time] if self.time else 1
        frame = self.frame
        if self.dates:
            # A date such as February 30 has no equivalent on a browser date axis.
            labels = {key: str(date) for key, date in self.dates.items()}
            frame = frame.assign(**{self.time: frame[self.time].map(labels)})
        # Pivot the answer's exact rows, including derived axes. Re-running the
        # source SQL can collapse dates that weren't dimensions of the input.
        pipeline = Pipeline(source=InMemorySource(tables={"grid": frame}), table="grid")
        rasterize = large_grid(len(frame), steps) and importlib.util.find_spec("datashader") is not None
        return hvPlotView(
            pipeline=pipeline, kind="quadmesh", x=self.x, y=self.y, z=measures[0],
            groupby=[self.time] if steps > 1 else [], rasterize=rasterize, height=400, responsive=True,
        )
