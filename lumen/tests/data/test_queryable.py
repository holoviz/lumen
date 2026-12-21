import datetime as dt

from types import SimpleNamespace

import narwhals as nw
import numpy as np
import pandas as pd
import pytest

from lumen.data.queryable import (
    parse_temporal_frame, snap_nearest_coord, source_query_cache,
)
from lumen.sources.base import InMemorySource
from lumen.transforms.sql import MetricAggregate


def test_cached_frames_are_private_to_the_source_and_the_reader():
    source = InMemorySource()
    cache = source_query_cache(source)
    key = ("sales", "total")
    frame = pd.DataFrame({"n": [1]})
    cache.set(key, nw.from_native(frame), 0)
    frame.iloc[0, 0] = 2

    hit, result = source_query_cache(source).get(key, 0)
    assert hit and result.item() == 1
    result.to_native().iloc[0, 0] = 3
    assert cache.get(key, 0)[1].item() == 1
    assert source_query_cache(InMemorySource()).get(key, 0) == (False, None)
    assert cache.get(key, 1) == (False, None)
    assert cache.nbytes == 0


def test_cache_evicts_the_least_recently_read_entry():
    source = InMemorySource()
    cache = source_query_cache(source)
    cache.max_entries = 2
    a, b, c = [("sales", name) for name in "abc"]
    cache.set(a, 1, 0)
    cache.set(b, 2, 0)
    assert cache.get(a, 0) == (True, 1)
    cache.set(c, 3, 0)
    assert cache.get(b, 0) == (False, None)
    assert cache.get(a, 0) == (True, 1)
    assert cache.get(c, 0) == (True, 3)


@pytest.mark.parametrize("coords, targets, expected", [
    ([10, 4, -2], (None, 5, 6, 12, 1, -8), (4, 10, -2)),
    ([], (4, 5), (4, 5)),
    (np.array(["2025-01-01", "2025-01-10"], dtype="datetime64[D]"),
     ("2025-01-09", dt.date(2025, 1, 2), dt.datetime(2025, 1, 10)),
     (dt.datetime(2025, 1, 10), dt.datetime(2025, 1, 1))),
])
def test_snap_keeps_first_match_order_without_duplicate_coordinates(coords, targets, expected):
    ds = SimpleNamespace(coords={"x": SimpleNamespace(values=coords)})
    assert snap_nearest_coord(ds, "x", targets) == expected


def test_only_truncated_metric_dates_are_parsed_and_the_input_is_unchanged():
    step = MetricAggregate(temporal=["month", "missing"])
    data = pd.DataFrame({"month": ["2025-01-01", None], "label": ["2025-01-01", "other"]})
    parsed = parse_temporal_frame([step], data)
    assert parsed.month[0] == pd.Timestamp("2025-01-01")
    assert pd.isna(parsed.month[1])
    assert parsed.label.equals(data.label)
    assert data.month[0] == "2025-01-01"
    assert parse_temporal_frame([], data) is data
    assert parse_temporal_frame([step], parsed) is parsed
