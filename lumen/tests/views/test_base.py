import asyncio
import importlib.util
import itertools
import json
import pickle

from operator import itemgetter
from pathlib import Path

import pandas as pd
import panel as pn
import param
import pytest

from bokeh.core.serialization import Serializer
from holoviews import Dataset

from lumen.panel import DownloadButton
from lumen.pipeline import Pipeline
from lumen.sources.base import FileSource, InMemorySource
from lumen.state import state
from lumen.tests.utils import Polygon, gpd, requires_geopandas
from lumen.variables.base import Variables
from lumen.views.base import (
    DeckGLView, Table, VegaLiteView, View, _force_light_theme, hvOverlayView,
    hvPlotView,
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


class _DataPanel(param.Parameterized):
    value = param.DataFrame()
    array = param.Array()


class _DataView(View):
    _panel_type = _DataPanel


# Panel 1.12 declares Tabulator.value as a DataFrameLike, whose deserializer
# compares its input to 'null' and reads a string as a file path.
requires_dataframelike_tabulator = pytest.mark.skipif(
    not isinstance(pn.widgets.Tabulator.param['value'], getattr(param, 'DataFrameLike', ())),
    reason="Tabulator.value is not a DataFrameLike before Panel 1.12",
)

_RECORDS = [{'A': 1, 'B': 'x'}, {'A': 2, 'B': 'y'}]


def _test_source(set_root):
    set_root(str(Path(__file__).parent.parent))
    return FileSource(tables={'test': 'sources/test.csv'})


@pytest.fixture
def data_file(tmp_path, request):
    marker = tmp_path / 'PWNED'

    class Payload:
        def __reduce__(self):
            return (Path.touch, (marker,))

    path = tmp_path / f'data{request.param}'
    if request.param == '.pkl':
        path.write_bytes(pickle.dumps(Payload()))
    else:
        path.write_text('secret\n42\n')
    return path, marker


def test_table_passes_its_data_to_tabulator_without_deserializing_it(set_root):
    table = Table(pipeline=Pipeline(source=_test_source(set_root), table='test'))
    df = table.get_data()
    params = table._normalize_params({'value': df, 'page_size': 10})
    assert params['value'] is df and params['page_size'] == 10
    assert table.get_panel().value.equals(df)


def test_view_deserializes_json_values_from_a_spec(set_root):
    view = _DataView(pipeline=Pipeline(source=_test_source(set_root), table='test'))
    params = view._normalize_params({'value': _RECORDS})
    assert isinstance(params['value'], pd.DataFrame)
    assert params['value'].to_dict('records') == _RECORDS


@requires_dataframelike_tabulator
def test_table_deserializes_json_values_from_a_spec(set_root):
    table = Table(pipeline=Pipeline(source=_test_source(set_root), table='test'))
    params = table._normalize_params({'value': _RECORDS})
    assert isinstance(params['value'], pd.DataFrame)
    assert params['value'].to_dict('records') == _RECORDS


@pytest.mark.parametrize('data_file', ['.csv', '.pkl'], indirect=True)
def test_view_refuses_a_file_path_as_its_data_value(set_root, data_file):
    path, marker = data_file
    view = _DataView(pipeline=Pipeline(source=_test_source(set_root), table='test'))
    for pname in ('value', 'array'):
        with pytest.raises(ValueError, match=f"cannot read '{pname}' from a file path"):
            view._normalize_params({pname: str(path)})
    assert not marker.exists()


@requires_dataframelike_tabulator
@pytest.mark.parametrize('data_file', ['.csv', '.pkl'], indirect=True)
def test_table_refuses_a_file_path_as_its_value(set_root, data_file):
    path, marker = data_file
    source = _test_source(set_root)
    view = View.from_spec({'type': 'table', 'table': 'test', 'value': str(path)}, source)
    with pytest.raises(ValueError, match="cannot read 'value' from a file path"):
        view.get_panel()
    assert not marker.exists()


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


def _layered_spec(layer_data):
    return {"layer": [{"data": layer_data, "mark": "bar", "encoding": {"x": {"field": "A", "type": "quantitative"}}}]}


def test_vega_layer_naming_an_unknown_dataset_gets_the_table(set_root):
    """A layer naming a dataset that was never registered draws nothing and
    raises nothing, so it is left to inherit the table's data."""
    set_root(str(Path(__file__).parent.parent))
    pipeline = Pipeline(source=FileSource(tables={'test': 'sources/test.csv'}), table="test")
    spec = _layered_spec({"name": "avg_by_group"})

    final_spec = VegaLiteView(spec=spec, pipeline=pipeline).get_panel().object

    assert "data" not in final_spec["layer"][0]
    assert len(final_spec["data"]["values"]) == len(pipeline.data)
    assert spec["layer"][0]["data"] == {"name": "avg_by_group"}


@pytest.mark.parametrize("layer_data", [
    {"name": "populations"},
    {"values": [{"A": 1}]},
    {"sphere": True},
], ids=["registered-name", "inline-values", "generator"])
def test_vega_layer_with_resolvable_data_is_left_alone(set_root, layer_data):
    set_root(str(Path(__file__).parent.parent))
    pipeline = Pipeline(source=FileSource(tables={'test': 'sources/test.csv'}), table="test")
    spec = dict(_layered_spec(layer_data), datasets={"populations": [{"A": 1}]})

    final_spec = VegaLiteView(spec=spec, pipeline=pipeline).get_panel().object

    assert final_spec["layer"][0]["data"] == layer_data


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


def _vega_theme_view(**params):
    pipeline = Pipeline(
        source=InMemorySource(tables={'test': pd.DataFrame({'A': [1, 2], 'B': [3, 4]})}),
        table='test',
    )
    spec = {
        "mark": "bar",
        "encoding": {
            "x": {"field": "A", "type": "nominal"},
            "y": {"field": "B", "type": "quantitative"},
        },
    }
    return VegaLiteView(spec=spec, pipeline=pipeline, **params)


def test_vegalite_auto_theme_defaults_to_light():
    """With no theme selected the Vega pane keeps its light default."""
    assert _vega_theme_view().get_panel().theme is None


def test_vegalite_auto_theme_follows_dark_config():
    """The chart is themed at render time, so a dark session gets the Vega
    dark theme without the spec having to carry any colors."""
    view = _vega_theme_view()

    with pn.config.set(theme='dark'):
        assert view.get_panel().theme == 'dark'


def test_vegalite_auto_theme_follows_dark_template(monkeypatch):
    """A served dashboard carries its theme on the registered template rather
    than on pn.config.theme, so the template has to be consulted too."""
    class _Doc:
        session_context = None
        _session_context = None

    template = pn.template.MaterialTemplate(theme='dark')
    doc = _Doc()
    monkeypatch.setattr(pn.state, 'curdoc', doc)
    monkeypatch.setattr(pn.state, '_templates', {doc: template})

    assert _vega_theme_view().get_panel().theme == 'dark'


def test_vegalite_explicit_theme_overrides_dark_config():
    """An explicit light theme wins over the active dark session."""
    view = _vega_theme_view(theme='light')

    with pn.config.set(theme='dark'):
        assert view.get_panel().theme is None


def test_vegalite_explicit_dark_theme():
    assert _vega_theme_view(theme='dark').get_panel().theme == 'dark'


def test_vegalite_explicit_theme_roundtrip():
    spec = _vega_theme_view(theme='dark').to_spec()

    assert View.from_spec(spec).theme == 'dark'


def test_vegalite_dark_theme_sets_readable_text_marks():
    """Vega's dark theme leaves text marks black; default them to white at
    render time, without writing the color into the spec."""
    view = _vega_theme_view()

    with pn.config.set(theme='dark'):
        pane = view.get_panel()

    assert pane.object['config']['text']['color'] == '#ffffff'
    assert 'config' not in view.spec
    assert 'config' not in view.to_spec()['spec']


def test_vegalite_dark_theme_keeps_explicit_text_color():
    view = _vega_theme_view()
    view.spec = dict(view.spec, config={'text': {'color': 'red'}})

    with pn.config.set(theme='dark'):
        pane = view.get_panel()

    assert pane.object['config']['text']['color'] == 'red'


def test_vegalite_rerenders_when_config_theme_changes(monkeypatch):
    """Existing charts follow a dark-mode toggle instead of staying on the
    theme they were first rendered with."""
    # A server document defers theme updates until Panel's hidden config
    # parameter has finished validating and config.theme is settled.
    class _Request:
        arguments = {}

    class _SessionContext:
        session = None
        request = _Request()

    class _Doc:
        session_context = _SessionContext()
        _session_context = None

        def __init__(self):
            self.callbacks = []

        def add_next_tick_callback(self, callback):
            self.callbacks.append(callback)

    doc = _Doc()
    monkeypatch.setattr(pn.state, 'curdoc', doc)
    view = _vega_theme_view()
    assert view.panel is not None

    def flush():
        while doc.callbacks:
            doc.callbacks.pop(0)()

    assert view._panel.theme is None

    pn.config.theme = 'dark'
    flush()

    assert view._panel.theme == 'dark'
    assert view._panel.object['config']['text']['color'] == '#ffffff'

    pn.config.theme = 'default'
    flush()

    assert view._panel.theme is None
    assert 'config' not in view._panel.object


def test_vegalite_rerenders_on_theme_change_without_session(monkeypatch):
    """A notebook has no session, but its event loop lets the update wait for
    config.theme to settle."""
    monkeypatch.setattr(pn.config, '_theme_', None)
    view = _vega_theme_view()
    assert view.panel is not None

    async def toggle(theme):
        pn.config.theme = theme
        await asyncio.sleep(0)
        return view._panel.theme

    assert asyncio.run(toggle('dark')) == 'dark'
    assert asyncio.run(toggle('default')) is None


def test_vegalite_exports_force_light_theme():
    """A chart pinned to dark still exports light."""
    view = _vega_theme_view(theme='dark')

    with _force_light_theme():
        pane = view.get_panel()

    assert pane.theme is None
    assert 'config' not in pane.object


def test_vegalite_auto_theme_is_not_serialized():
    """Theme is a property of the viewer, not the chart, so it must stay out of
    an exported spec until someone explicitly pins one."""
    view = _vega_theme_view()

    assert 'theme' not in view.to_spec()

    view.theme = 'dark'

    assert view.to_spec()['theme'] == 'dark'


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


def test_hvplot_view_sizes_points_by_a_column():
    view = _points_view(size="lat")
    size = view.get_plot(view.get_data()).opts.get().kwargs["size"]
    assert size.dimension.name == "lat"
    # Scaled, so a column of large numbers still gives markers a few pixels wide
    assert size.apply(Dataset(view.get_data())).max() == 24


def test_hvplot_view_gives_a_constant_size_column_one_size():
    from lumen.sources.base import InMemorySource
    df = pd.DataFrame({"lon": [13.4, 2.3], "lat": [52.5, 48.9], "n": [7, 7]})
    pipeline = Pipeline(source=InMemorySource(tables={"pts": df}), table="pts")
    view = hvPlotView(pipeline=pipeline, kind="points", x="lon", y="lat", size="n")
    # hvPlot's size is the square root of the area s=12 asked for
    assert view.get_plot(view.get_data()).opts.get().kwargs["size"] == pytest.approx(12 ** 0.5)


@requires_geopandas
@pytest.mark.parametrize("version", ["2.2.0", "2.0.7"])
def test_geometry_to_geojson_winds_clockwise_only_when_asked(monkeypatch, version):
    import shapely

    from lumen.util import geometry_to_geojson
    ccw = Polygon([(0, 0), (1, 0), (1, 1)])
    gdf = gpd.GeoDataFrame({"geometry": [ccw]}, crs="EPSG:4326")
    monkeypatch.setattr(shapely, "__version__", version)
    if version == "2.0.7":
        monkeypatch.delattr(shapely, "orient_polygons", raising=False)

    def ring(frame, **kw):
        coords = geometry_to_geojson(frame, **kw)["features"][0]["geometry"]["coordinates"][0]
        return shapely.geometry.LinearRing(coords)

    assert ring(gdf).is_ccw and not ring(gdf, clockwise=True).is_ccw


def test_hvplot_view_colours_points_by_z():
    view = _points_view(z="lat")
    plot = view.get_plot(view.get_data())
    assert plot.opts.get().kwargs['color'] == 'lat'


@requires_geopandas
def test_hvplot_view_colours_geometry_by_z():
    view = hvPlotView(pipeline=_geo_pipeline(), z='pop')
    plot = view.get_plot(view.get_data())
    assert plot.opts.get().kwargs['color'].dimension.name == 'pop'


@requires_geopandas
def test_vegalite_view_geometry_as_geoshape_data():
    """VegaLiteView hands a GeoDataFrame to the Vega pane as a list of GeoJSON
    features, the one geometry form the pane passes through untouched."""
    spec = {'mark': 'geoshape',
            'encoding': {'color': {'field': 'properties.pop', 'type': 'quantitative'}}}
    view = VegaLiteView(pipeline=_geo_pipeline(), spec=spec)
    obj = view._get_params()['object']

    assert obj['data'] == {'name': 'geo'}
    assert len(obj['datasets']['geo']) == 2
    assert obj['datasets']['geo'][0]['properties']['pop'] == 1
    # Clockwise, or Vega fills everything outside the polygon
    ring = obj['datasets']['geo'][0]['geometry']['coordinates'][0]
    assert sum((x2 - x1) * (y2 + y1) for (x1, y1), (x2, y2) in itertools.pairwise(ring)) > 0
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


@pytest.fixture
def vegalite_sort_pipeline():
    df = pd.DataFrame({'station': ['B', 'A', 'C'], 'Average PM2.5 Annual Mean': [6, 4, 1]})
    df['pm25_sort'] = df['Average PM2.5 Annual Mean']
    return Pipeline(source=InMemorySource(tables={'readings': df}), table='readings')


def _vegalite_scene_marks(spec):
    vl_convert = pytest.importorskip('vl_convert')
    spec['data']['values'] = spec['data']['values'].to_dict(orient='records')
    return vl_convert.vegalite_to_scenegraph(spec)['scenegraph']['items'][0]['items']


def _station_order(mark):
    # Vega's mark list follows input row order. The x positions reflect the sort.
    return [
        item['description'].split(';')[0].removeprefix('station: ')
        for item in sorted(mark['items'], key=itemgetter('x'))
    ]


@pytest.mark.parametrize(
    'sort_field',
    ['pm25_sort', 'Average PM2.5 Annual Mean', r'Average PM2\.5 Annual Mean'],
    ids=['plain-alias', 'dotted-field', 'escaped-field'],
)
def test_vegalite_view_sorts_bars_by_field(vegalite_sort_pipeline, sort_field):
    measure = 'Average PM2.5 Annual Mean'
    view = VegaLiteView(pipeline=vegalite_sort_pipeline, spec={
        'mark': 'bar',
        'transform': [{'calculate': 'datum.pm25_sort', 'as': '_lumen_sort_0'}],
        'encoding': {
            'x': {
                'field': 'station', 'type': 'nominal',
                'sort': {'field': sort_field, 'order': 'ascending'},
            },
            'y': {'field': measure, 'type': 'quantitative'},
        },
    })
    spec = view.get_panel().object
    marks = next(item for item in _vegalite_scene_marks(spec) if item.get('role') == 'mark')
    assert _station_order(marks) == ['C', 'A', 'B']
    exported = view.to_spec()['spec']
    assert exported['encoding']['x']['sort']['field'] == sort_field
    assert exported['transform'] == [{'calculate': 'datum.pm25_sort', 'as': '_lumen_sort_0'}]
    aliases = [transform['as'] for transform in spec['transform']]
    assert len(aliases) == len(set(aliases))


def test_vegalite_view_sorts_shared_layer_scale(vegalite_sort_pipeline):
    measure = 'Average PM2.5 Annual Mean'
    encoding = {'x': {'field': 'station', 'type': 'nominal', 'sort': {'field': measure}}}
    view = VegaLiteView(pipeline=vegalite_sort_pipeline, spec={
        'layer': [{'mark': mark, 'encoding': encoding} for mark in ('bar', 'point')],
    })
    marks = _vegalite_scene_marks(view.get_panel().object)
    assert [_station_order(m) for m in marks if m.get('role') == 'mark'] == [['C', 'A', 'B']] * 2


def test_vegalite_view_sorts_layer_with_own_data(vegalite_sort_pipeline):
    measure = 'Average PM2.5 Annual Mean'
    rows = [{'station': 'A', measure: 6}, {'station': 'B', measure: 1}, {'station': 'C', measure: 4}]
    view = VegaLiteView(pipeline=vegalite_sort_pipeline, spec={
        'encoding': {'x': {'field': 'station', 'type': 'nominal', 'sort': {'field': measure}}},
        'resolve': {'scale': {'x': 'independent'}},
        'layer': [{'mark': 'bar'}, {'mark': 'point', 'data': {'values': rows}}],
    })
    marks = _vegalite_scene_marks(view.get_panel().object)
    assert [_station_order(m) for m in marks if m.get('role') == 'mark'] == [['C', 'A', 'B'], ['B', 'C', 'A']]


@pytest.mark.parametrize('channel', ['facet', 'row', 'column'])
def test_vegalite_view_sorts_facets(vegalite_sort_pipeline, channel):
    facet = {'field': 'station', 'type': 'nominal', 'sort': {'field': 'Average PM2.5 Annual Mean'}}
    view = VegaLiteView(pipeline=vegalite_sort_pipeline, spec={
        'facet': facet if channel == 'facet' else {channel: facet},
        'spec': {'mark': 'text', 'encoding': {'text': {'field': 'station', 'type': 'nominal'}}},
    })
    marks = _vegalite_scene_marks(view.get_panel().object)
    cells = next(mark['items'] for mark in marks if mark.get('name') == 'cell')
    ordered = sorted(cells, key=itemgetter('y' if channel == 'row' else 'x'))
    assert [cell['items'][0]['items'][0]['text'] for cell in ordered] == ['C', 'A', 'B']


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


def _points_view(**params):
    from lumen.sources.base import InMemorySource
    from lumen.views.base import hvPlotView
    df = pd.DataFrame({"lon": [13.4, 2.3], "lat": [52.5, 48.9]})
    pipeline = Pipeline(source=InMemorySource(tables={"pts": df}), table="pts")
    return hvPlotView(pipeline=pipeline, kind="points", x="lon", y="lat", **params)


def test_hvplot_view_draws_tiles_under_a_geo_plot():
    pytest.importorskip("geoviews")
    plot = _points_view(geo=True, tiles="OSM").get_plot(_points_view().get_data())
    assert any("Tiles" in type(el).__name__ or "WMTS" in type(el).__name__ for el in plot)
    # geo reaches hvPlot, so the points are projected geoviews points, not plain ones
    points = [el for el in plot if type(el).__name__ == "Points"]
    assert points and type(points[0]).__module__.startswith("geoviews")


@pytest.mark.parametrize("tiles", ["true", "True"])
def test_hvplot_view_reads_tiles_given_as_a_string(tiles):
    pytest.importorskip("geoviews")
    plot = _points_view(geo=True, tiles=tiles).get_plot(_points_view().get_data())
    assert any("Tiles" in type(el).__name__ or "WMTS" in type(el).__name__ for el in plot)


def test_hvplot_view_without_geoviews_draws_plain_axes(monkeypatch, caplog):
    import importlib.util
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "geoviews" else real(name, *a))
    view = _points_view(geo=True, tiles="OSM", coastline=True)
    plot = view.get_plot(view.get_data())
    assert type(plot).__name__ == "Points"
    assert "needs geoviews" in caplog.text
