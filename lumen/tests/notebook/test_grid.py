import runpy
import sys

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
from lumen.notebook import Answer, chat
from lumen.pipeline import Pipeline
from lumen.tests.notebook._scripted import Scripted
from lumen.views import hvPlotView


@pytest.fixture
def air():
    return xr.Dataset(
        {"air": (("time", "lat", "lon"), np.arange(36.).reshape(3, 3, 4))},
        coords={"time": pd.date_range("2014-01-01", periods=3), "lat": [60, 40, 20], "lon": [200, 220, 240, 260]},
    )


def _model(*queries):
    calls = [[ToolCallPart("describe_table", {"table": "air"})]]
    for i, sql in enumerate(queries):
        calls.extend([
            [ToolCallPart("add_sql", {"source": "data", "name": f"temperatures_{i}", "sql": sql})],
            [TextPart("Air temperature.")],
        ])
    return Scripted(*calls).model


def _ask(grid, *queries):
    return read(grid).ask("Map the mean air temperature", llm=_model(*queries))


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


def test_grid_card_ignores_missing_slider_dimension(air):
    pipeline = Pipeline(source=read(air.isel(time=0, drop=True)), table="air")
    view = hvPlotView(pipeline=pipeline, kind="quadmesh", x="lon", y="lat", z="air")
    answer = Answer(question="Map air", view=view, status="success")
    spec = yaml.safe_load(answer._chart_spec()[1])
    edited = answer.with_spec({**spec, "groupby": ["missing"]})
    edited.__panel__().get_root()
    assert isinstance(edited.chart, hv.QuadMesh)


def test_grid_tweak_explores_the_query_result(air):
    answer = _ask(air, "SELECT lat, lon, time, air - 5 AS change FROM air")
    explorer = answer.tweak()
    assert (explorer.kind, explorer.x, explorer.y) == ("quadmesh", "lon", "lat")
    chart = explorer.hvplot()
    assert isinstance(chart, hv.DynamicMap)
    last = chart[chart.kdims[0].values[-1]]
    np.testing.assert_array_equal(last.dimension_values(2, flat=False), air.air[-1, ::-1] - 5)


def test_chat_notebook_rebuilds_grid(air):
    nbformat = pytest.importorskip("nbformat")
    conversation = chat(air, llm=_model("SELECT lat, lon, AVG(air) AS mean_air FROM air GROUP BY lat, lon"))
    answer = conversation.ask("Map mean air")
    assert isinstance(answer.chart, hv.QuadMesh)
    notebook = nbformat.reads(conversation.to_notebook(), as_version=4)
    namespace = {}
    for cell in notebook.cells:
        if cell.cell_type == "code":
            exec(cell.source, namespace)
    chart = namespace["view"].get_panel().object
    assert isinstance(chart, hv.QuadMesh)
    np.testing.assert_array_equal(chart.dimension_values(2, flat=False), air.air.mean("time")[::-1])


@pytest.mark.parametrize("name", ["year", "month", "day", "date"])
def test_only_measure_is_not_a_time_axis(air, name):
    answer = _ask(air, f'SELECT lat, lon, 2020 AS "{name}" FROM air GROUP BY lat, lon')
    assert isinstance(answer.chart, hv.QuadMesh)
    assert answer.ds[name].dims == ("lat", "lon")
    np.testing.assert_array_equal(answer.ds[name], 2020)


def test_static_grid_without_matplotlib_keeps_the_answer(air, monkeypatch):
    answer = _ask(air, "SELECT * FROM air")
    renderer = hv.renderer

    def without_matplotlib(backend):
        if backend == "matplotlib":
            raise ImportError("No Matplotlib renderer")
        return renderer(backend)

    monkeypatch.setattr(hv, "renderer", without_matplotlib)
    bundle = answer._repr_mimebundle_()
    assert "image/png" not in bundle
    assert "Air temperature." in bundle["text/html"]


@pytest.mark.parametrize("overlay", [{"coastline": True}, {"tiles": "OSM"}])
def test_static_grid_with_map_overlay(air, monkeypatch, overlay):
    pytest.importorskip("geoviews")
    from cartopy.feature import NaturalEarthFeature
    from cartopy.io.img_tiles import GoogleTiles

    # Keep the test offline and ensure the PNG doesn't request web tiles.
    monkeypatch.setattr(NaturalEarthFeature, "geometries", lambda self: iter(()))
    monkeypatch.setattr(GoogleTiles, "image_for_domain", lambda *args: pytest.fail("requested tiles"))
    answer = _ask(air, "SELECT lat, lon, AVG(air) AS mean_air FROM air GROUP BY lat, lon")
    spec = yaml.safe_load(answer._chart_spec()[1])
    edited = answer.with_spec({**spec, "geo": True, **overlay})
    assert isinstance(edited.chart, hv.Overlay)
    assert edited._chart_bundle()["image/png"]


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


def test_large_grid_without_datashader_explains_how_to_rasterize(air, monkeypatch):
    from lumen.notebook import _grid

    monkeypatch.setitem(sys.modules, "datashader", None)
    monkeypatch.setattr(_grid, "GRID_RASTERIZE_CELLS", 11)
    answer = _ask(air, "SELECT * FROM air")
    assert not answer.view.kwargs["rasterize"]
    assert "Install datashader" in answer._cap_note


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
