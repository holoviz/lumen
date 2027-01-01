import runpy

import holoviews as hv
import numpy as np
import pandas as pd
import pytest
import yaml

xr = pytest.importorskip("xarray")
pytest.importorskip("xarray_sql")
pytest.importorskip("pydantic_ai")

from pydantic_ai.messages import TextPart, ToolCallPart

from lumen import read
from lumen.tests.notebook._scripted import Scripted


@pytest.fixture
def air():
    return xr.Dataset(
        {"air": (("time", "lat", "lon"), np.arange(36.).reshape(3, 3, 4))},
        coords={"time": pd.date_range("2014-01-01", periods=3), "lat": [60, 40, 20], "lon": [200, 220, 240, 260]},
    )


def _ask(grid, *queries):
    calls = [[ToolCallPart("describe_table", {"table": "air"})]]
    for i, sql in enumerate(queries):
        calls.extend([
            [ToolCallPart("add_sql", {"source": "data", "name": f"temperatures_{i}", "sql": sql})],
            [TextPart("Air temperature.")],
        ])
    return read(grid).ask("Map the mean air temperature", llm=Scripted(*calls).model)


def test_mean_grid_preserves_cells_and_refines_to_daily_frames(air, tmp_path):
    answer = _ask(
        air, "SELECT lat, lon, AVG(air) AS mean_air FROM air GROUP BY lat, lon",
        "SELECT lat, lon, CAST(time AS DATE) AS day, AVG(air) AS mean_air FROM air "
        "GROUP BY lat, lon, CAST(time AS DATE)",
    )
    assert answer.status == "success", answer.error
    plot = answer.chart
    assert isinstance(plot, hv.QuadMesh)
    assert [dim.name for dim in plot.kdims] == ["lon", "lat"]
    expected = air.sortby("lat").air.mean("time")
    xr.testing.assert_equal(answer.ds.mean_air, expected.rename("mean_air"))
    np.testing.assert_array_equal(plot.dimension_values(0, expanded=False), air.lon)
    np.testing.assert_array_equal(plot.dimension_values(2, flat=False), expected)
    spec = yaml.safe_load(answer._chart_spec()[1])
    edited = answer.with_spec({**spec, "cmap": "plasma"})
    assert edited.view.cmap == "plasma" and isinstance(edited.chart, hv.QuadMesh)
    daily = edited.refine("Map each day's mean with a slider")
    assert daily.status == "success", daily.error
    assert daily.ds.sizes == {"day": 3, "lat": 3, "lon": 4}
    assert daily.view.groupby == ["day"]
    assert "3 day steps" in daily._cap_note
    chart = daily.chart
    assert isinstance(chart, hv.DynamicMap)
    np.testing.assert_array_equal(chart[chart.kdims[0].values[-1]].dimension_values(2, flat=False), air.air[-1, ::-1])
    bundle = daily._static_bundle(daily._chart_bundle())
    assert "data:image/png;base64," in bundle["text/html"]
    assert "2014-01-01" in bundle["text/html"]
    rebuilt = runpy.run_path(str(daily.export(tmp_path)))["view"]
    replay = rebuilt.get_panel().object
    assert isinstance(replay, hv.DynamicMap) and len(replay.kdims[0].values) == 3
    np.testing.assert_array_equal(replay[replay.kdims[0].values[-1]].dimension_values(2, flat=False), air.air[-1, ::-1])


@pytest.mark.parametrize("sql", [
    "SELECT * FROM air WHERE air <> 2",
    "SELECT lat, lon, air FROM air",
    "SELECT * FROM air WHERE air < 0",
])
def test_incomplete_empty_or_duplicate_grid_is_not_drawn(air, sql):
    answer = _ask(air, sql)
    assert answer.chart is None and answer.ds is None
    assert "grid" in answer._text.lower()


@pytest.mark.parametrize("cap", [12, 36])
def test_cap_that_cuts_exactly_between_frames_still_blocks_a_map(air, cap, monkeypatch):
    import lumen.notebook.answer as answers

    monkeypatch.setitem(answers._settings, "max_rows", cap)
    answer = _ask(air, "SELECT * FROM air ORDER BY time, lat, lon")
    if cap < air.air.size:
        assert answer.truncated_at == cap and answer.chart is None and answer.ds is None
        assert "first 12 rows" in answer._text and "No grid drawn" in answer._text
    else:
        assert answer.truncated_at is None and isinstance(answer.chart, hv.DynamicMap)


@pytest.mark.parametrize("calendar", ["noleap", "360_day"])
def test_calendar_and_single_step(air, calendar):
    times = xr.date_range("2000-02-28", periods=3, calendar=calendar, use_cftime=True)
    grid = air.assign_coords(time=times).rename(lat="latitude", lon="longitude")
    answer = _ask(grid, "SELECT * FROM air")
    assert isinstance(answer.chart, hv.DynamicMap)
    assert answer.ds.indexes["time"].equals(times)
    answer.__panel__().get_root()
    assert str(times[-1]) in answer.chart.kdims[0].values
    single = _ask(grid.isel(time=[0]), "SELECT * FROM air")
    assert isinstance(single.chart, hv.QuadMesh)
    assert single.ds.sizes["time"] == 1 and "slider" not in single._text


def test_rasterization_counts_cells_per_frame_and_keeps_all_rows(air, monkeypatch):
    from lumen.notebook import _grid

    pytest.importorskip("datashader")
    monkeypatch.setattr(_grid, "GRID_RASTERIZE_CELLS", 12)
    answer = _ask(air, "SELECT * FROM air")
    assert not answer.view.kwargs.get("rasterize")
    monkeypatch.setattr(_grid, "GRID_RASTERIZE_CELLS", 11)
    answer = _ask(air, "SELECT * FROM air")
    assert answer.view.kwargs["rasterize"] and "screen resolution" in answer._text
    assert isinstance(answer.chart, hv.DynamicMap)
    answer.__panel__().get_root()
    assert answer._chart_bundle()["image/png"]
    xr.testing.assert_equal(answer.ds, air.sortby("lat"))
