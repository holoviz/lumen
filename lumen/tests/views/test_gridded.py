
import holoviews as hv
import numpy as np
import pandas as pd
import panel as pn
import pytest

from hvplot.ui import hvDataFrameExplorer, hvGridExplorer

xr = pytest.importorskip("xarray")
pytest.importorskip("xarray_sql")

from lumen.notebook.answer import Answer
from lumen.pipeline import Pipeline
from lumen.sources.base import InMemorySource
from lumen.sources.xarray_sql import XArraySQLSource
from lumen.transforms.base import Columns
from lumen.util import try_import_xarray
from lumen.views.base import hvPlotUIView, hvPlotView

pytestmark = pytest.mark.skipif(
    try_import_xarray() is None, reason="xarray not installed"
)


# ---- Fixtures ----

@pytest.fixture
def simple_dataset():
    lats = np.array([0.0, 1.0, 2.0])
    lons = np.array([10.0, 20.0, 30.0, 40.0])
    air = np.arange(12, dtype=float).reshape(3, 4)
    return xr.Dataset(
        {"air": (["lat", "lon"], air)},
        coords={"lat": lats, "lon": lons},
    )


@pytest.fixture
def xarray_source(simple_dataset):
    return XArraySQLSource(_dataset=simple_dataset)


@pytest.fixture
def xarray_pipeline(xarray_source):
    return Pipeline(source=xarray_source, table="air")


@pytest.fixture
def simple_dataset_3d():
    lats = np.array([0.0, 1.0, 2.0])
    lons = np.array([10.0, 20.0, 30.0, 40.0])
    times = np.array([0, 1], dtype="datetime64[D]")
    air = np.arange(24, dtype=float).reshape(2, 3, 4)
    return xr.Dataset(
        {"air": (["time", "lat", "lon"], air)},
        coords={"time": times, "lat": lats, "lon": lons},
    )


@pytest.fixture
def simple_dataset_3d_pipeline(simple_dataset_3d):
    return Pipeline(source=XArraySQLSource(_dataset=simple_dataset_3d), table="air")


@pytest.fixture
def tabular_pipeline():
    df = pd.DataFrame({"x": [1, 2, 3], "y": [4, 5, 6]})
    source = InMemorySource(tables={"data": df})
    return Pipeline(source=source, table="data")


# ---- get_gridded_metadata tests ----


# ---- Prompt rendering tests ----

def test_hvplot_line_from_gridded_not_pivoted(simple_dataset_3d_pipeline):
    """A line kind renders from the long-form frame; the gridded pivot is only for
    the 2D field kinds, so line/time-series plots work off an xarray grid."""
    view = hvPlotView(
        pipeline=simple_dataset_3d_pipeline,
        kind="line", x="time", y="air", groupby=["lat", "lon"],
    )
    df = view.get_data()
    # long-form frame, not pivoted to an xarray object
    assert isinstance(df, pd.DataFrame)
    assert {"time", "lat", "lon", "air"} <= set(df.columns)
    # renders without raising or forcing a gridded pivot
    plot = view.get_plot(df)
    assert type(plot).__name__ in ("DynamicMap", "Curve", "NdOverlay")


# ---- Pipeline.get_dataset + gridded view rendering from to_dataset ----

def test_pipeline_get_dataset_returns_gridded(simple_dataset_3d_pipeline):
    """A plain xarray-backed pipeline yields a compact gridded Dataset."""
    ds = simple_dataset_3d_pipeline.get_dataset()
    assert isinstance(ds, xr.Dataset)
    assert set(ds.dims) >= {"time", "lat", "lon"}
    assert "air" in ds.data_vars


def test_pipeline_get_dataset_none_for_tabular(tabular_pipeline):
    """A non-xarray source has no to_dataset, so get_dataset returns None."""
    assert tabular_pipeline.get_dataset() is None


def test_pipeline_get_dataset_none_with_python_transform(simple_dataset_3d):
    """A Python transform means the pipeline can't defer to the source's
    gridded to_dataset, so get_dataset returns None (callers use the frame)."""
    source = XArraySQLSource(_dataset=simple_dataset_3d)
    pipeline = Pipeline(
        source=source, table="air", transforms=[Columns(columns=["lat", "lon", "air"])]
    )
    assert pipeline.get_dataset() is None


def test_hvplotview_renders_gridded_from_source_dataset(simple_dataset_3d_pipeline):
    """hvPlotView renders an image from the source's gridded Dataset (paging the
    extra time dim), not by pivoting the long-form frame."""
    view = hvPlotView(
        pipeline=simple_dataset_3d_pipeline,
        kind="image", x="lon", y="lat", z="air", groupby="time",
    )
    plot = view.get_plot(view.get_data())
    assert isinstance(plot, (hv.DynamicMap, hv.HoloMap))


def test_hvplotuiview_uses_grid_explorer_for_gridded(simple_dataset_3d_pipeline):
    """The AI explorer view (hvPlotUIView) renders a gridded 'image' via hvPlot's
    grid explorer over the compact Dataset -- the long-form dataframe explorer
    would raise 'image requires gridded data'."""
    view = hvPlotUIView(
        pipeline=simple_dataset_3d_pipeline,
        kind="image", x="lon", y="lat", z="air", groupby="time",
    )
    panel = view.get_panel()
    assert isinstance(panel, hvGridExplorer)
    pn.panel(panel).get_root()  # must not raise


def test_hvplotuiview_uses_dataframe_explorer_for_tabular(tabular_pipeline):
    """A non-xarray pipeline still uses the dataframe explorer."""
    view = hvPlotUIView(pipeline=tabular_pipeline, kind="scatter", x="x", y="y")
    assert isinstance(view.get_panel(), hvDataFrameExplorer)


def test_tweak_opens_a_gridded_answer_in_the_grid_explorer(xarray_pipeline):
    view = hvPlotView(pipeline=xarray_pipeline, kind="quadmesh", x="lon", y="lat", z="air", cmap="fire", grid=True)
    explorer = Answer(question="?", view=view, status="success").tweak()
    assert isinstance(explorer, hvGridExplorer)
    assert (explorer.kind, explorer.x, explorer.y) == ("quadmesh", "lon", "lat")
    assert explorer.colormapping.cmap == "fire"
    assert isinstance(explorer.hvplot(), hv.QuadMesh)


def test_the_explorer_opens_on_the_variable_the_chart_shows(xarray_source):
    source = xarray_source.create_sql_expr_source({"derived": "SELECT lat, lon, air AS first_air, air - 5 AS air_change FROM air"})
    pipeline = Pipeline(source=source, table="derived")
    assert set(pipeline.get_dataset().data_vars) == {"first_air", "air_change"}
    explorer = hvPlotUIView(pipeline=pipeline, kind="quadmesh", x="lon", y="lat", z="air_change").get_panel()
    assert explorer.hvplot().vdims[0].name == "air_change"


def test_tweak_frames_a_map_on_its_data(xarray_pipeline):
    view = hvPlotView(pipeline=xarray_pipeline, kind="quadmesh", x="lon", y="lat", z="air", geo=True, coastline=True)
    settings = Answer(question="?", view=view, status="success").tweak().settings()
    assert settings["projection"] == "PlateCarree"
    assert settings.get("global_extent") in (None, False)


@pytest.mark.parametrize("dim_name,sql", [
    (
        "date",
        "SELECT lat, lon, CAST(time AS DATE) AS date, AVG(air) AS air "
        "FROM air GROUP BY lat, lon, CAST(time AS DATE)",
    ),
    (
        "timestamp",
        "SELECT time AS timestamp, lat, lon, air FROM air",
    ),
], ids=["derived-date", "aliased-time"])
def test_hvplotview_renders_derived_and_aliased_time_axis(simple_dataset_3d, dim_name, sql):
    """hvPlotView renders a DynamicMap slider over derived/aliased time dims (#2443)."""
    source = XArraySQLSource(_dataset=simple_dataset_3d, sql_engine="duckdb").create_sql_expr_source({
        "derived": sql,
    })
    pipeline = Pipeline(source=source, table="derived")
    view = hvPlotView(
        pipeline=pipeline, kind="quadmesh", x="lon", y="lat", z="air", groupby=[dim_name],
    )
    plot = view.get_plot(view.get_data())
    assert isinstance(plot, (hv.DynamicMap, hv.HoloMap))
    assert [d.name for d in plot.kdims] == [dim_name]
    assert len(plot.kdims[0].values) == simple_dataset_3d.sizes["time"]
    assert isinstance(plot[plot.kdims[0].values[0]], hv.QuadMesh)


def test_hvplotview_falls_back_to_frame_when_groupby_missing_from_dataset(simple_dataset_3d):
    """If the source Dataset keeps original dims (e.g. time) while the frame also
    carries another groupby column, hvPlotView pivots the frame rather than crashing."""
    source = XArraySQLSource(_dataset=simple_dataset_3d, sql_engine="duckdb").create_sql_expr_source({
        "with_step": "SELECT time, lat, lon, CAST(time AS VARCHAR) AS step_label, air FROM air",
    })
    pipeline = Pipeline(source=source, table="with_step")
    view = hvPlotView(
        pipeline=pipeline, kind="quadmesh", x="lon", y="lat", z="air", groupby=["step_label"],
    )
    plot = view.get_plot(view.get_data())
    assert isinstance(plot, (hv.DynamicMap, hv.HoloMap))
    assert [d.name for d in plot.kdims] == ["step_label"]
