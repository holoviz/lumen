import importlib.util
import json

from pathlib import Path

import pandas as pd
import panel as pn
import pytest

from bokeh.core.serialization import Serializer

from lumen.panel import DownloadButton
from lumen.pipeline import Pipeline
from lumen.sources.base import FileSource, InMemorySource
from lumen.state import state
from lumen.tests.utils import Polygon, gpd, requires_geopandas
from lumen.variables.base import Variables
from lumen.views.base import (
    DeckGLView, Panel, Table, VegaLiteView, View, hvOverlayView, hvPlotView,
)

# duckdb is a core dependency but the minimal test-core env omits it, and the
# geometry tests skip on their own via the DuckDBSource(...) guard below.
try:
    from lumen.sources.duckdb import DuckDBSource
except ImportError:
    DuckDBSource = None

# geoviews is checked without importing it: importing geoviews (-> matplotlib)
# at collection under xdist can deadlock the font cache on macOS. hvplot imports
# it lazily when the geometry plot is actually rendered.
requires_geoviews = pytest.mark.skipif(
    importlib.util.find_spec("geoviews") is None, reason="geoviews not installed"
)


def test_resolve_module_type():
    assert View._get_type('lumen.views.base.View') is View


def test_view_hvplot_limit(set_root):
    set_root(str(Path(__file__).parent.parent))
    source = FileSource(tables={'test': 'sources/test.csv'})
    view = {
        'type': 'hvplot',
        'table': 'test',
        'x': 'A',
        'y': 'B',
        'kind': 'scatter',
        'limit': 2
    }

    view = View.from_spec(view, source, [])
    data = view.get_data()
    assert data.shape == (2, 4)


def test_view_hvplot_basis(set_root):
    set_root(str(Path(__file__).parent.parent))
    source = FileSource(tables={'test': 'sources/test.csv'})
    view = {
        'type': 'hvplot',
        'table': 'test',
        'x': 'A',
        'y': 'B',
        'kind': 'scatter',
    }

    view = View.from_spec(view, source, [])

    assert isinstance(view, hvPlotView)
    assert view.kind == 'scatter'
    assert view.pipeline.source is source
    assert view.pipeline.table == 'test'
    assert view.pipeline.filters == []
    assert view.pipeline.transforms == []
    assert view.controls == []

    df = view.get_data()

    assert isinstance(df, pd.DataFrame)
    assert df.shape == (5, 4)

    plot = view.get_plot(df)

    assert plot.kdims == ['A']
    assert plot.vdims == ['B']


def test_view_hvplot_variable(set_root):
    set_root(str(Path(__file__).parent.parent))
    source = FileSource(tables={'test': 'sources/test.csv'})
    state._variable = vars = Variables.from_spec({'y': 'B'})
    view = {
        'type': 'hvplot',
        'table': 'test',
        'x': 'A',
        'y': '$variables.y',
        'kind': 'scatter',
    }

    view = View.from_spec(view, source, [])

    assert view.y == 'B'

    df = view.get_data()
    plot = view.get_plot(df)

    assert plot.vdims == ['B']

    vars._vars['y'].value = 'C'

    plot = view.get_plot(df)

    assert plot.vdims == ['C']


def test_view_hvplot_download(set_root):
    set_root(str(Path(__file__).parent.parent))
    source = FileSource(tables={'test': 'sources/test.csv'})
    view = {
        'type': 'hvplot',
        'table': 'test',
        'x': 'A',
        'y': 'B',
        'kind': 'scatter',
        'download': 'csv'
    }

    view = View.from_spec(view, source)

    button = view.panel[0]
    assert isinstance(button, DownloadButton)

    button._on_click()
    assert button.data.startswith('data:text/plain;charset=UTF-8;base64')

def test_view_to_spec(set_root):
    set_root(str(Path(__file__).parent.parent))
    source = FileSource(tables={'test': 'sources/test.csv'})
    view = {
        'type': 'table',
        'table': 'test',
    }

    view = View.from_spec(view, source, [])
    assert view.to_spec() == {
        'pipeline': {
            'source': {
                'tables': {'test': 'sources/test.csv'},
                'type': 'file'
            },
            'table': 'test'
        },
        'type': 'table',
    }

def test_view_to_spec_with_context(set_root):
    set_root(str(Path(__file__).parent.parent))
    source = FileSource(tables={'test': 'sources/test.csv'})
    view = {
        'type': 'table',
        'table': 'test',
    }

    view = View.from_spec(view, source, [])
    context = {}
    spec = view.to_spec(context=context)
    assert context == {
        'sources': {
            source.name: {
                'tables': {'test': 'sources/test.csv'},
                'type': 'file'
            },
        },
        'pipelines': {
            view.pipeline.name: {
                'source': source.name,
                'table': 'test'
            }
        },
    }
    assert spec == {
        'pipeline': view.pipeline.name,
        'type': 'table'
    }

def test_view_to_spec_with_context_existing_context(set_root):
    set_root(str(Path(__file__).parent.parent))
    source = FileSource(tables={'test': 'sources/test.csv'})
    view = {
        'type': 'table',
        'table': 'test',
    }

    view = View.from_spec(view, source, [])
    context = {}
    view.pipeline.to_spec(context=context)
    assert context == {
        'sources': {
            source.name: {
                'tables': {'test': 'sources/test.csv'},
                'type': 'file'
            },
        },
        'pipelines': {
            view.pipeline.name: {
                'source': source.name,
                'table': 'test'
            }
        },
    }
    spec = view.to_spec(context=context)
    assert spec == {
        'pipeline': view.pipeline.name,
        'type': 'table'
    }

def test_hvplot_view_to_spec(set_root):
    set_root(str(Path(__file__).parent.parent))
    source = FileSource(tables={'test': 'sources/test.csv'})
    view = {
        'type': 'hvplot',
        'table': 'test',
        'x': 'A',
        'y': 'B',
        'alpha': 0.3
    }
    view = View.from_spec(view, source, [])
    assert view.to_spec() == {
        'pipeline': {
            'source': {
                'tables': {'test': 'sources/test.csv'},
                'type': 'file'
            },
            'table': 'test'
        },
        'type': 'hvplot',
        'x': 'A',
        'y': 'B',
        'alpha': 0.3
    }

def test_table_layout_defaults(set_root):
    set_root(str(Path(__file__).parent.parent))
    source = FileSource(tables={'test': 'sources/test.csv'})
    view = View.from_spec({'type': 'table', 'table': 'test'}, source, [])
    panel = view.get_panel()
    assert panel.sizing_mode == 'stretch_width'
    assert panel.layout == 'fit_data_stretch'
    assert panel._configuration.get('columnDefaults', {}).get('maxInitialWidth') == 300


def test_table_user_configuration_merges(set_root):
    set_root(str(Path(__file__).parent.parent))
    source = FileSource(tables={'test': 'sources/test.csv'})
    table = Table(
        pipeline=Pipeline(source=source, table='test'),
        configuration={'columnDefaults': {'maxInitialWidth': 500, 'headerSort': False}},
    )
    panel = table.get_panel()
    config = panel._configuration
    assert config['columnDefaults']['maxInitialWidth'] == 500
    assert config['columnDefaults']['headerSort'] is False


@pytest.mark.parametrize("view_type", ("table", "hvplot"))
def test_view_title(set_root, view_type):
    set_root(str(Path(__file__).parent.parent))
    source = FileSource(tables={'test': 'sources/test.csv'})
    view = {
        'type': view_type,
        'table': 'test',
        'title': 'Test title',
    }

    view = View.from_spec(view, source)

    title = view.panel[0]
    assert isinstance(title, pn.pane.HTML)


@pytest.mark.parametrize("view_type", ("table", "hvplot"))
def test_view_title_download(set_root, view_type):
    set_root(str(Path(__file__).parent.parent))
    source = FileSource(tables={'test': 'sources/test.csv'})
    view = {
        'type': view_type,
        'table': 'test',
        'title': 'Test title',
        'download': 'csv',
    }

    view = View.from_spec(view, source)

    title = view.panel[0][0]
    assert isinstance(title, pn.pane.HTML)

    button = view.panel[0][1]
    assert isinstance(button, DownloadButton)

    button._on_click()
    assert button.data.startswith('data:text/plain;charset=UTF-8;base64')

    assert view.download.filename is None
    assert view.download.format == 'csv'


@pytest.mark.parametrize("view_type", ("table", "hvplot"))
def test_view_title_download_filename(set_root, view_type):
    set_root(str(Path(__file__).parent.parent))
    source = FileSource(tables={'test': 'sources/test.csv'})
    view = {
        'type': view_type,
        'table': 'test',
        'title': 'Test title',
        'download': 'example.csv',
    }

    view = View.from_spec(view, source)

    title = view.panel[0][0]
    assert isinstance(title, pn.pane.HTML)

    button = view.panel[0][1]
    assert isinstance(button, DownloadButton)

    button._on_click()
    assert button.data.startswith('data:text/plain;charset=UTF-8;base64')

    assert view.download.filename == 'example'
    assert view.download.format == 'csv'


def test_view_list_param_function_roundtrip(set_root):
    set_root(str(Path(__file__).parent.parent))
    original_spec = {
        "layers": [
            {
                "kind": "line",
                "operations": [
                    {
                        "rolling_window": 3,
                        "type": "holoviews.operation.timeseries.rolling",
                    },
                    {
                        "rolling_window": 3,
                        "sigma": 0.1,
                        "type": "holoviews.operation.timeseries.rolling_outlier_std",
                    },
                ],
                "pipeline": {
                    "source": {'tables': {'test': 'sources/test.csv'}, 'type': 'file'},
                    "table": "test",
                    "transforms": [{"type": "columns", "columns": ["A", "B"]}]
                },
                "x": "A",
                "y": "B",
                "type": "hvplot",
            },
        ],
        "type": "hv_overlay",
    }
    view = View.from_spec(original_spec)
    assert isinstance(view, hvOverlayView)
    assert view.to_spec() == original_spec


def test_vega_datasets(set_root):
    set_root(str(Path(__file__).parent.parent))
    source = FileSource(tables={'test': 'sources/test.csv'})
    pipeline = Pipeline(source=source, table="test")

    spec = {
        "$schema": "https://vega.github.io/schema/vega-lite/v6.json",
        "width": 700,
        "height": 400,
        "title": {"text": "US States Map"},
        "data": {"url": "https://cdn.jsdelivr.net/npm/us-atlas@3/states-10m.json", "format": {"type": "topojson", "feature": "states"}},
        "projection": {"type": "albersUsa"},
        "mark": "geoshape",
        "encoding": {"color": {"value": "#ccc"}, "tooltip": {"field": "properties.name", "type": "nominal"}},
    }
    final_spec = VegaLiteView(spec=spec, pipeline=pipeline).get_panel().object
    assert final_spec["data"]["url"] == "https://cdn.jsdelivr.net/npm/us-atlas@3/states-10m.json"
    pd.testing.assert_frame_equal(final_spec["datasets"]["test"], pipeline.data)


def _choropleth_spec(dataset_name):
    """A choropleth joining the table onto US state outlines via a lookup."""
    return {
        "data": {
            "url": "https://cdn.jsdelivr.net/npm/us-atlas@3/states-10m.json",
            "format": {"type": "topojson", "feature": "states"},
        },
        "transform": [{
            "lookup": "properties.name",
            "from": {"data": {"name": dataset_name}, "key": "A", "fields": ["B"]},
        }],
        "mark": "geoshape",
        "projection": {"type": "albersUsa"},
        "encoding": {"color": {"field": "B", "type": "quantitative"}},
    }


def test_vega_lookup_dataset_name_is_preserved_when_correct(set_root):
    set_root(str(Path(__file__).parent.parent))
    pipeline = Pipeline(source=FileSource(tables={'test': 'sources/test.csv'}), table="test")

    final_spec = VegaLiteView(spec=_choropleth_spec("test"), pipeline=pipeline).get_panel().object

    assert final_spec["transform"][0]["from"]["data"]["name"] == "test"


def test_vega_lookup_naming_another_registered_dataset_is_left_alone(set_root):
    """A spec may declare its own datasets; a lookup resolving to one of those is
    already correct and must not be dragged onto the pipeline table."""
    set_root(str(Path(__file__).parent.parent))
    pipeline = Pipeline(source=FileSource(tables={'test': 'sources/test.csv'}), table="test")
    spec = _choropleth_spec("populations")
    spec["datasets"] = {"populations": [{"A": "a", "B": 1}]}

    final_spec = VegaLiteView(spec=spec, pipeline=pipeline).get_panel().object

    assert final_spec["transform"][0]["from"]["data"]["name"] == "populations"
    assert set(final_spec["datasets"]) == {"populations", "test"}


def test_vega_lookup_dataset_name_is_repointed_when_wrong(set_root):
    """A lookup naming a dataset that was never registered renders an empty map
    and raises nothing, so the only correct table name is substituted in."""
    set_root(str(Path(__file__).parent.parent))
    pipeline = Pipeline(source=FileSource(tables={'test': 'sources/test.csv'}), table="test")
    spec = _choropleth_spec("some_table_that_was_never_registered")

    final_spec = VegaLiteView(spec=spec, pipeline=pipeline).get_panel().object

    assert final_spec["transform"][0]["from"]["data"]["name"] == "test"
    assert "test" in final_spec["datasets"]
    # the caller's spec must not be edited underneath them
    assert spec["transform"][0]["from"]["data"]["name"] == "some_table_that_was_never_registered"


def test_vega_lookup_with_its_own_data_is_left_alone(set_root):
    """A lookup carrying inline values is self-contained and must not be repointed."""
    set_root(str(Path(__file__).parent.parent))
    pipeline = Pipeline(source=FileSource(tables={'test': 'sources/test.csv'}), table="test")
    spec = _choropleth_spec("irrelevant")
    spec["transform"][0]["from"]["data"] = {"values": [{"A": 1, "B": 2}]}

    final_spec = VegaLiteView(spec=spec, pipeline=pipeline).get_panel().object

    assert final_spec["transform"][0]["from"]["data"] == {"values": [{"A": 1, "B": 2}]}


def test_vega_datasets_are_not_accumulated_across_renders(set_root):
    """self.spec is reused between renders, so registering into its own datasets
    dict would leave a DataFrame behind on the caller's spec."""
    set_root(str(Path(__file__).parent.parent))
    pipeline = Pipeline(source=FileSource(tables={'test': 'sources/test.csv'}), table="test")
    spec = _choropleth_spec("test")
    spec["datasets"] = {"populations": [{"A": "a", "B": 1}]}
    view = VegaLiteView(spec=spec, pipeline=pipeline)

    view.get_panel()
    view.get_panel()

    assert set(view.spec["datasets"]) == {"populations"}


def test_vega_layered_choropleth_registers_the_named_dataset(set_root):
    """A layered choropleth carries the boundary url on each layer, not at the top
    level, so registration has to look deeper or the lookup joins nothing."""
    set_root(str(Path(__file__).parent.parent))
    pipeline = Pipeline(source=FileSource(tables={'test': 'sources/test.csv'}), table="test")
    boundaries = {
        "url": "https://cdn.jsdelivr.net/npm/us-atlas@3/states-10m.json",
        "format": {"type": "topojson", "feature": "states"},
    }
    spec = {
        "projection": {"type": "albersUsa"},
        "layer": [
            {"data": boundaries, "mark": {"type": "geoshape", "fill": None}},
            {
                "data": boundaries,
                "transform": [{
                    "lookup": "properties.name",
                    "from": {"data": {"name": "test"}, "key": "A", "fields": ["B"]},
                }],
                "mark": "geoshape",
                "encoding": {"color": {"field": "B", "type": "quantitative"}},
            },
        ],
    }

    final_spec = VegaLiteView(spec=spec, pipeline=pipeline).get_panel().object

    assert "test" in final_spec["datasets"]
    # the table must not also replace the boundaries as primary data
    assert "data" not in final_spec


def test_vega_layer_registers_name_only_dataset(set_root):
    """A name-only layer must resolve to the pipeline rows it names."""
    set_root(str(Path(__file__).parent.parent))
    pipeline = Pipeline(source=FileSource(tables={'test': 'sources/test.csv'}), table="test")
    spec = {
        "layer": [
            {"data": {"name": "airports"}, "mark": "point"},
        ],
    }

    final_spec = VegaLiteView(spec=spec, pipeline=pipeline).get_panel().object

    assert final_spec["layer"][0]["data"] == {"name": "airports"}
    pd.testing.assert_frame_equal(final_spec["datasets"]["airports"], pipeline.data)


def test_vega_layer_registers_name_only_dataset_with_external_data(set_root):
    """A named layer gets pipeline rows even when another layer owns the data URL."""
    set_root(str(Path(__file__).parent.parent))
    pipeline = Pipeline(source=FileSource(tables={'test': 'sources/test.csv'}), table="test")
    spec = {
        "data": {"url": "https://example.com/boundaries.json"},
        "layer": [{"data": {"name": "airports"}, "mark": "point"}],
    }

    final_spec = VegaLiteView(spec=spec, pipeline=pipeline).get_panel().object

    assert final_spec["data"] == spec["data"]
    assert final_spec["layer"][0]["data"] == {"name": "airports"}
    pd.testing.assert_frame_equal(final_spec["datasets"]["airports"], pipeline.data)


def test_vega_layer_without_data_uses_pipeline_beside_external_layer(set_root):
    """A layer without data inherits the pipeline table beside a URL layer."""
    set_root(str(Path(__file__).parent.parent))
    pipeline = Pipeline(source=FileSource(tables={'test': 'sources/test.csv'}), table="test")
    spec = {
        "layer": [
            {"data": {"url": "https://example.com/boundaries.json"}, "mark": "geoshape"},
            {"mark": "point", "encoding": {"x": {"field": "A"}}},
        ],
    }

    final_spec = VegaLiteView(spec=spec, pipeline=pipeline)._get_params()["object"]

    assert final_spec["data"] == {"name": "test"}
    pd.testing.assert_frame_equal(final_spec["datasets"]["test"], pipeline.data)


def test_vega_named_data_sources_excludes_self_contained_data():
    spec = {
        "layer": [
            {"data": {"name": "pipeline"}},
            {"data": {"name": "remote", "url": "https://example.com/data.json"}},
            {"data": {"name": "inline", "values": [{"x": 1}]}},
        ],
    }

    assert VegaLiteView._named_data_sources(spec) == {"pipeline"}
    assert VegaLiteView._named_data_sources("not a spec") == set()


def test_vega_registers_name_only_dataset_for_geojson_layers(monkeypatch):
    """Named datasets in the GeoJSON path work without the optional GeoPandas dep."""
    pipeline = Pipeline(
        source=InMemorySource(tables={"geo": pd.DataFrame({"x": [1]})}),
        table="geo",
    )
    features = [{"type": "Feature", "properties": {"x": 1}, "geometry": None}]
    monkeypatch.setattr("lumen.views.base.is_geodataframe", lambda data: True)
    monkeypatch.setattr(
        "lumen.views.base.geometry_to_geojson",
        lambda data: {"features": features},
    )

    spec = {"layer": [{"data": {"name": "named_geo"}, "mark": "point"}]}
    encoded = VegaLiteView(pipeline=pipeline, spec=spec)._get_params()["object"]

    assert encoded["data"] == {"name": "geo"}
    assert encoded["datasets"]["named_geo"] == features


def test_vega_geojson_keeps_caller_named_dataset(monkeypatch):
    """Register pipeline features without overwriting a dataset from the spec."""
    pipeline = Pipeline(
        source=InMemorySource(tables={"geo": pd.DataFrame({"x": [1]})}),
        table="geo",
    )
    features = [{"type": "Feature", "properties": {"x": 1}, "geometry": None}]
    caller_dataset = [{"x": 99}]
    monkeypatch.setattr("lumen.views.base.is_geodataframe", lambda data: True)
    monkeypatch.setattr(
        "lumen.views.base.geometry_to_geojson",
        lambda data: {"features": features},
    )

    spec = {
        "datasets": {"named_geo": caller_dataset},
        "layer": [{"data": {"name": "named_geo"}, "mark": "point"}],
    }
    encoded = VegaLiteView(pipeline=pipeline, spec=spec)._get_params()["object"]

    assert encoded["datasets"]["named_geo"] == caller_dataset
    assert encoded["datasets"]["geo"] == features


def test_vega_defaults_schema(set_root):
    set_root(str(Path(__file__).parent.parent))
    source = FileSource(tables={'test': 'sources/test.csv'})
    pipeline = Pipeline(source=source, table="test")
    spec = {
        "mark": "bar",
        "encoding": {
            "x": {"field": "A", "type": "nominal"},
            "y": {"field": "B", "type": "quantitative"},
        },
    }

    final_spec = VegaLiteView(spec=spec, pipeline=pipeline).get_panel().object

    assert final_spec["$schema"] == "https://vega.github.io/schema/vega-lite/v5.json"


@requires_geopandas
@requires_geoviews
def test_view_hvplot_geometry_auto_kind():
    """A GeoDataFrame view renders its geometry with an auto-selected kind."""
    try:
        source = DuckDBSource(
            uri=':memory:',
            initializers=["INSTALL spatial;", "LOAD spatial;"],
            tables={'geo': 'SELECT * FROM geo_tbl'},
        )
    except Exception as e:  # pragma: no cover - environment dependent
        pytest.skip(f"duckdb spatial extension unavailable: {e}")
    gdf = gpd.GeoDataFrame(
        {
            'pop': [1, 2],
            'geometry': [
                Polygon([(0, 0), (1, 0), (1, 1)]),
                Polygon([(2, 0), (3, 0), (3, 1)]),
            ],
        },
        crs='EPSG:4326',
    )
    tmp = pd.DataFrame({'pop': gdf['pop'], 'geometry': gdf['geometry'].to_wkb()})
    source._connection.register('geo_temp', tmp)
    source._connection.execute(
        'CREATE TABLE geo_tbl AS '
        'SELECT pop, ST_GeomFromWKB(geometry) AS geometry FROM geo_temp'
    )
    pipeline = Pipeline(source=source, table='geo')
    view = hvPlotView(pipeline=pipeline)  # no kind, no geo passed
    df = view.get_data()
    assert isinstance(df, gpd.GeoDataFrame)
    plot = view.get_plot(df)
    # Polygon geometry -> a Polygons element rather than an empty/failed plot
    assert type(plot).__name__ == 'Polygons'


@requires_geopandas
def test_table_view_geometry_rendered_as_wkt():
    """Table view converts geometry columns to WKT so Bokeh can serialize them."""
    try:
        source = DuckDBSource(
            uri=':memory:',
            initializers=["INSTALL spatial;", "LOAD spatial;"],
            tables={'geo': 'SELECT * FROM geo_tbl'},
        )
    except Exception as e:  # pragma: no cover - environment dependent
        pytest.skip(f"duckdb spatial extension unavailable: {e}")
    gdf = gpd.GeoDataFrame(
        {'pop': [1, 2], 'geometry': [
            Polygon([(0, 0), (1, 0), (1, 1)]), Polygon([(2, 0), (3, 0), (3, 1)])]},
        crs='EPSG:4326',
    )
    tmp = pd.DataFrame({'pop': gdf['pop'], 'geometry': gdf['geometry'].to_wkb()})
    source._connection.register('geo_temp', tmp)
    source._connection.execute(
        'CREATE TABLE geo_tbl AS SELECT pop, ST_GeomFromWKB(geometry) AS geometry FROM geo_temp'
    )
    pipeline = Pipeline(source=source, table='geo')
    view = Table(pipeline=pipeline)
    value = view._get_params()['value']
    # geometry column is now WKT text, no shapely objects
    assert not isinstance(value, gpd.GeoDataFrame)
    assert all(isinstance(v, str) and v.startswith('POLYGON') for v in value['geometry'])
    # panel builds without raising
    view.get_panel()


@requires_geopandas
def test_deckgl_view_geometry_as_geojson():
    """DeckGLView emits a GeoDataFrame as a GeoJSON FeatureCollection for layers."""
    try:
        source = DuckDBSource(
            uri=':memory:',
            initializers=["INSTALL spatial;", "LOAD spatial;"],
            tables={'geo': 'SELECT * FROM geo_tbl'},
        )
    except Exception as e:  # pragma: no cover - environment dependent
        pytest.skip(f"duckdb spatial extension unavailable: {e}")
    gdf = gpd.GeoDataFrame(
        {'pop': [1, 2], 'geometry': [
            Polygon([(0, 0), (1, 0), (1, 1)]), Polygon([(2, 0), (3, 0), (3, 1)])]},
        crs='EPSG:4326',
    )
    tmp = pd.DataFrame({'pop': gdf['pop'], 'geometry': gdf['geometry'].to_wkb()})
    source._connection.register('geo_temp', tmp)
    source._connection.execute(
        'CREATE TABLE geo_tbl AS SELECT pop, ST_GeomFromWKB(geometry) AS geometry FROM geo_temp'
    )
    pipeline = Pipeline(source=source, table='geo')
    spec = {'initialViewState': {'latitude': 0, 'longitude': 0, 'zoom': 6},
            'layers': [{'@@type': 'GeoJsonLayer'}]}
    view = DeckGLView(pipeline=pipeline, spec=spec)
    data = view._get_params()['object']['layers'][0]['data']
    assert data['type'] == 'FeatureCollection'
    assert len(data['features']) == 2
    assert data['features'][0]['geometry']['type'] == 'Polygon'
    json.dumps(data)  # must be serializable


def _geo_pipeline():
    gdf = gpd.GeoDataFrame(
        {'name': ['a', 'b'], 'pop': [1, 2],
         'date': [pd.Timestamp('2026-06-15'), pd.Timestamp('2026-06-15')],
         'geometry': [
             Polygon([(0, 0), (1, 0), (1, 1)]), Polygon([(2, 0), (3, 0), (3, 1)])]},
        crs='EPSG:4326',
    )
    return Pipeline(source=InMemorySource(tables={'geo': gdf}), table='geo')


def _serialize(view):
    return Serializer().encode(view.get_panel().get_root())


@requires_geopandas
def test_vegalite_view_geometry_as_geoshape_data():
    """VegaLiteView hands a GeoDataFrame to the Vega pane as a list of GeoJSON
    features, the one geometry form the pane passes through untouched."""
    spec = {
        'layer': [{'data': {'name': 'named_geo'}, 'mark': 'geoshape'}],
        'encoding': {'color': {'field': 'properties.pop', 'type': 'quantitative'}},
    }
    view = VegaLiteView(pipeline=_geo_pipeline(), spec=spec)
    obj = view._get_params()['object']

    assert obj['data'] == {'name': 'geo'}
    assert len(obj['datasets']['geo']) == 2
    assert obj['datasets']['named_geo'] == obj['datasets']['geo']
    assert obj['datasets']['geo'][0]['properties']['pop'] == 1
    json.dumps(obj['datasets'])
    _serialize(view)


@requires_geopandas
def test_vegalite_view_geometry_joined_to_external_boundaries():
    """A spec that brings its own boundaries receives the table without its
    shapely geometry column, which Bokeh cannot send to the browser."""
    spec = {
        'data': {'url': 'https://example.com/boundaries.json',
                 'format': {'type': 'topojson', 'feature': 'regions'}},
        'transform': [{'lookup': 'properties.name',
                       'from': {'data': {'name': 'geo'}, 'key': 'name', 'fields': ['pop']}}],
        'mark': 'geoshape',
        'encoding': {'color': {'field': 'pop', 'type': 'quantitative'}},
    }
    view = VegaLiteView(pipeline=_geo_pipeline(), spec=spec)
    dataset = view._get_params()['object']['datasets']['geo']

    assert dataset['geometry'].tolist() == ['POLYGON ((0 0, 1 0, 1 1, 0 0))', 'POLYGON ((2 0, 3 0, 3 1, 2 0))']
    _serialize(view)


@requires_geopandas
def test_vegalite_view_plain_frame_unchanged():
    """A non-geometry frame still goes through as data.values records."""
    df = pd.DataFrame({'x': [1, 2], 'y': [3, 4]})
    pipeline = Pipeline(source=InMemorySource(tables={'plain': df}), table='plain')
    spec = {'mark': 'point', 'encoding': {'x': {'field': 'x'}}}
    data = VegaLiteView(pipeline=pipeline, spec=spec)._get_params()['object']['data']

    assert 'format' not in data
    assert data['values'].equals(df)


def test_vegalite_view_escapes_dotted_column_fields():
    df = pd.DataFrame({'date': [1, 2], 'nino3.4_anom': [0.5, 1.5]})
    pipeline = Pipeline(source=InMemorySource(tables={'nino': df}), table='nino')
    spec = {'transform': [{'fold': ['nino3.4_anom'], 'as': ['region', 'anomaly']}], 'layer': [{
        'mark': 'line',
        'encoding': {
            'x': {'field': 'date'},
            'y': {'field': 'nino3.4_anom'},
            'tooltip': [{'field': 'nino3.4_anom'}, {'field': 'not.a.column'}],
        },
    }]}
    view = VegaLiteView(pipeline=pipeline, spec=spec)
    encoding = view._get_params()['object']['layer'][0]['encoding']

    assert encoding['x']['field'] == 'date'
    assert encoding['y']['field'] == 'nino3\\.4_anom'
    assert encoding['tooltip'] == [{'field': 'nino3\\.4_anom'}, {'field': 'not.a.column'}]
    assert view.spec['layer'][0]['encoding']['y']['field'] == 'nino3.4_anom'
    assert view._get_params()['object']['transform'][0]['fold'] == ['nino3\\.4_anom']


@requires_geopandas
def test_deckgl_view_geometry_with_datetime_column():
    """A datetime column alongside geometry must not break serialization."""
    gdf = gpd.GeoDataFrame(
        {'date': [pd.Timestamp('2026-06-15')],
         'geometry': [Polygon([(0, 0), (1, 0), (1, 1)])]},
        crs='EPSG:4326',
    )
    data = DeckGLView._layer_data(gdf)
    assert data['features'][0]['properties']['date'].startswith('2026-06-15')
    json.dumps(data)  # must be serializable


def test_deckgl_geojson_layer_without_geometry_raises(set_root):
    """A GeoJsonLayer handed plain records draws an empty basemap and reports
    nothing, so the mismatch has to surface as an error instead."""
    set_root(str(Path(__file__).parent.parent))
    pipeline = Pipeline(source=FileSource(tables={'test': 'sources/test.csv'}), table="test")
    spec = {
        "layers": [{"@@type": "GeoJsonLayer", "id": "choropleth"}],
        "initialViewState": {"latitude": 39.5, "longitude": -98.35, "zoom": 3},
    }

    with pytest.raises(ValueError, match="needs geometry"):
        DeckGLView(pipeline=pipeline, spec=spec)._get_params()


def test_deckgl_non_geojson_layers_still_receive_records(set_root):
    """Only GeoJsonLayer needs geometry; other layers take records as before."""
    set_root(str(Path(__file__).parent.parent))
    pipeline = Pipeline(source=FileSource(tables={'test': 'sources/test.csv'}), table="test")
    spec = {
        "layers": [{"@@type": "ScatterplotLayer", "id": "points"}],
        "initialViewState": {"latitude": 39.5, "longitude": -98.35, "zoom": 3},
    }

    params = DeckGLView(pipeline=pipeline, spec=spec)._get_params()

    assert params["object"]["layers"][0]["data"] == pipeline.data.to_dict(orient="records")


def test_deckgl_geojson_layer_with_its_own_data_is_left_alone(set_root):
    """A layer that already carries data is not the injection path."""
    set_root(str(Path(__file__).parent.parent))
    pipeline = Pipeline(source=FileSource(tables={'test': 'sources/test.csv'}), table="test")
    spec = {
        "layers": [{"@@type": "GeoJsonLayer", "id": "boundaries", "data": "https://example.com/x.json"}],
        "initialViewState": {"latitude": 39.5, "longitude": -98.35, "zoom": 3},
    }

    params = DeckGLView(pipeline=pipeline, spec=spec)._get_params()

    assert params["object"]["layers"][0]["data"] == "https://example.com/x.json"


def test_vega_point_map_layers_get_the_table(set_root):
    """The basemap layer added to lat/lon maps brings its own url; the point
    layers beside it have no data and must inherit the table, or they draw nothing."""
    set_root(str(Path(__file__).parent.parent))
    pipeline = Pipeline(source=FileSource(tables={'test': 'sources/test.csv'}), table="test")
    spec = {
        "projection": {"type": "mercator"},
        "layer": [
            {
                "data": {"url": "https://vega.github.io/vega-datasets/data/world-110m.json",
                         "format": {"type": "topojson", "feature": "countries"}},
                "mark": {"type": "geoshape", "fill": None},
            },
            {
                "mark": "circle",
                "encoding": {
                    "longitude": {"field": "A", "type": "quantitative"},
                    "latitude": {"field": "B", "type": "quantitative"},
                },
            },
        ],
    }

    final_spec = VegaLiteView(spec=spec, pipeline=pipeline).get_panel().object

    assert final_spec["data"] == {"name": "test"}
    assert "test" in final_spec["datasets"]
