"""
Parameters declared with ``serializable=False`` stay out of a component's
specification: ``to_spec`` leaves them out, and ``validate`` and
``from_spec`` refuse them.
"""
import holoviews as hv
import pandas as pd
import panel.ui as pui
import param
import pytest

from lumen.base import Component
from lumen.downloads import Download
from lumen.filters.base import Filter, WidgetFilter
from lumen.pipeline import Pipeline
from lumen.sources.base import InMemorySource, Source
from lumen.transforms.base import Transform
from lumen.validation import ValidationError
from lumen.views.base import (
    DownloadView, HoloViews, View, hvPlotView,
)


class Settings(Component):

    value = param.Integer(default=0)

    cache = param.Dict(default={}, serializable=False)

    _valid_keys = 'params'


class CachedMarkdown(pui.Markdown):

    cache = param.Integer(default=0, serializable=False)

    # A subclass takes part in pn.panel's dispatch, where it would render other tests'
    # strings; None still lets the specs construct it by name
    @classmethod
    def applies(cls, obj):
        return None


class CachedOperation(param.ParameterizedFunction):

    cache = param.Integer(default=0, serializable=False)

    def __call__(self, obj, **params):
        return obj


class SchemaView(hvPlotView):

    schema = param.Dict(default={})

    view_type = 'test_schema_hvplot'


class DataView(hvPlotView):

    data = param.Dict(default={})

    view_type = 'test_data_hvplot'


class CachedTransform(Transform):

    cache = param.Dict(default={}, serializable=False)

    scale = param.Number(default=1)

    transform_type = 'test_cached'

    def apply(self, table):
        return table


@pytest.mark.parametrize('cls, internal', [
    (Download, ['name', 'view']),
    (Filter, ['name', 'schema']),
    (WidgetFilter, ['name', 'schema']),
    (Pipeline, ['name', 'data', 'schema', 'predicates', '_stale']),
    (Source, ['name', 'root']),
    (View, ['name', 'rerender']),
])
def test_runtime_parameters_are_internal(cls, internal):
    assert sorted(cls._internal_params) == sorted(internal)
    # None means any key is accepted; test_validate_refuses_runtime_keys_with_open_key_sets
    # covers those classes
    valid_keys = cls._valid_keys_ or []
    for p in internal:
        if p != 'name':
            assert p not in valid_keys


def test_to_spec_leaves_out_unserializable_parameters():
    obj = Settings(value=2, cache={'hits': 1})
    assert obj.to_spec() == {'value': 2}
    assert 'cache' in Settings._internal_params


def test_to_spec_honours_instance_level_trait():
    obj = Settings(value=2)
    obj.param.value.serializable = False
    assert obj.to_spec() == {}
    assert Settings(value=2).to_spec() == {'value': 2}


def test_validate_refuses_unserializable_key():
    assert Settings.validate({'value': 1}) == {'value': 1}
    with pytest.raises(ValidationError, match="unknown key 'cache'"):
        Settings.validate({'value': 1, 'cache': {}})


def test_multi_type_validate_refuses_unserializable_key():
    spec = {'type': 'test_cached', 'scale': 2}
    assert Transform.validate(spec) == spec
    with pytest.raises(ValidationError, match="unknown key 'cache'"):
        Transform.validate(dict(spec, cache={}))


def test_multi_type_to_spec_round_trips_without_unserializable_parameters():
    transform = CachedTransform(scale=2, cache={'hits': 1})
    spec = transform.to_spec()
    assert spec == {'type': 'test_cached', 'scale': 2}
    assert Transform.validate(spec) == spec
    assert Transform.from_spec(spec).cache == {}


def test_pipeline_spec_leaves_out_runtime_state():
    source = InMemorySource(tables={'t': pd.DataFrame({'a': [1, 2]})})
    pipeline = Pipeline(source=source, table='t')
    assert pipeline.data is not None
    spec = pipeline.to_spec()
    assert not {'data', 'schema', 'predicates', '_stale', 'name'} & set(spec)
    assert spec['table'] == 't'


@pytest.fixture
def source():
    return InMemorySource(tables={'t': pd.DataFrame({'a': [1, 2], 'b': ['x', 'y']})})


@pytest.mark.parametrize('cls, spec, key', [
    (Download, {'format': 'csv', 'view': 'sample'}, 'view'),
    (View, {'type': 'panel', 'rerender': True}, 'rerender'),
    (View, {'type': 'hvplot', 'rerender': True}, 'rerender'),
    (View, {'type': 'hvplot', 'table': 't', 'data': {}}, 'data'),
    (View, {'type': 'table', 'table': 't', 'predicates': []}, 'predicates'),
    (Source, {'type': 'file', 'tables': {}, 'root': '.'}, 'root'),
    (Filter, {'type': 'widget', 'field': 'a', 'schema': {}}, 'schema'),
    (Pipeline, {'source': 'src', 'table': 't', 'data': {}}, 'data'),
])
def test_validate_refuses_runtime_keys_with_open_key_sets(cls, spec, key):
    with pytest.raises(ValidationError, match=f"unknown key '{key}'"):
        cls.validate(spec, {'sources': {'src': {}}})


@pytest.mark.parametrize('spec', [
    {'type': 'hvplot', 'kind': 'line', 'line_width': 3},
    {'type': 'panel', 'sizing_mode': 'stretch_width'},
])
def test_validate_keeps_extra_view_options(spec):
    assert View.validate(spec) == spec


@pytest.mark.parametrize('spec, key', [
    ({'type': 'table', 'table': 't', 'rerender': True}, 'rerender'),
    ({'type': 'table', 'table': 't', 'data': pd.DataFrame()}, 'data'),
    ({'type': 'hvplot', 'table': 't', 'schema': {}}, 'schema'),
])
def test_view_from_spec_refuses_runtime_keys(source, spec, key):
    with pytest.raises(ValidationError, match=f"unknown key '{key}'"):
        View.from_spec(spec, source)


def test_view_from_spec_keeps_extra_plot_options(source):
    view = View.from_spec({'type': 'hvplot', 'table': 't', 'kind': 'line', 'line_width': 3}, source)
    assert view.to_spec()['line_width'] == 3


@pytest.mark.parametrize('load, key', [
    (lambda src: Source.from_spec({'type': 'file', 'tables': {}, 'root': '.'}), 'root'),
    (lambda src: Settings.from_spec({'value': 1, 'cache': {'hits': 1}}), 'cache'),
    (lambda src: Transform.from_spec({'type': 'test_cached', 'cache': {'hits': 1}}), 'cache'),
    (lambda src: Pipeline.from_spec({'table': 't', 'data': pd.DataFrame()}, source=src), 'data'),
    (lambda src: Pipeline.from_spec({'table': 't', '_stale': True}, source=src), '_stale'),
    (lambda src: Filter.from_spec({'type': 'widget', 'field': 'a', 'schema': {}}, src.get_schema()), 'schema'),
    (lambda src: Download.from_spec({'format': 'csv', 'view': 'sample'}), 'view'),
])
def test_from_spec_refuses_runtime_keys(source, load, key):
    with pytest.raises(ValidationError, match=f"unknown key '{key}'"):
        load(source)


def test_filter_from_spec_still_takes_the_source_schema(source):
    filt = Filter.from_spec({'type': 'widget', 'field': 'a'}, source.get_schema())
    assert filt.schema == {'a': source.get_schema('t')['a']}


def test_to_spec_leaves_out_references_of_unserializable_parameters():
    obj = Settings(value='$source.t', cache={'table': '$source.table'})
    assert obj.to_spec(context={}) == {'value': '$source.t'}
    obj.param.value.serializable = False
    assert obj.to_spec(context={}) == {}


def test_panel_view_to_spec_honours_disabled_object(source):
    spec = {'type': 'panel', 'table': 't', 'spec': {'type': 'panel.ui.Markdown', 'object': 'hi'}}
    view = View.from_spec(spec, source)
    assert view.to_spec()['object']['object'] == 'hi'
    view.object.param.object.serializable = False
    assert 'object' not in view.to_spec()['object']
    view.param.object.serializable = False
    assert 'object' not in view.to_spec()


def test_widget_filter_to_spec_honours_disabled_widget(source):
    filt = Filter.from_spec({'type': 'widget', 'field': 'a'}, source.get_schema())
    assert isinstance(filt, WidgetFilter)
    filt.param.widget.serializable = False
    assert filt.to_spec() == {'type': 'widget', 'field': 'a'}


@pytest.mark.parametrize('view_type, key', [
    ('test_schema_hvplot', 'schema'),
    ('test_data_hvplot', 'data'),
])
def test_view_keys_routed_to_pipeline_are_checked_on_pipeline(source, view_type, key):
    # The view declares the key, but a spec without a pipeline hands it
    # to the pipeline the view builds, where it is runtime state.
    spec = {'type': view_type, 'table': 't', key: {'other': {'type': 'integer'}}}
    with pytest.raises(ValidationError, match=f"unknown key '{key}'"):
        View.validate(spec)
    with pytest.raises(ValidationError, match=f"unknown key '{key}'"):
        View.from_spec(spec, source)


_MARKDOWN = f'{__name__}.CachedMarkdown'
_OPERATION = f'{__name__}.CachedOperation'


@pytest.mark.parametrize('spec', [
    {'type': 'panel', 'table': 't', 'spec': {'type': _MARKDOWN, 'object': 'hi', 'cache': 42}},
    {'type': 'panel', 'table': 't', 'spec': {
        'type': 'panel.ui.Column', 'objects': [{'type': _MARKDOWN, 'object': 'hi', 'cache': 42}]
    }},
    {'type': 'hvplot', 'table': 't', 'operations': [{'type': _OPERATION, 'cache': 42}]},
], ids=['panel', 'panel-child', 'hvplot-operation'])
def test_view_from_spec_refuses_nested_runtime_keys(source, spec):
    with pytest.raises(ValidationError, match="unknown key 'cache'"):
        View.from_spec(spec, source)


@pytest.mark.parametrize('spec', [
    {'type': 'panel', 'table': 't', 'spec': {'type': _MARKDOWN, 'object': 'hi'}},
    {'type': 'hvplot', 'table': 't', 'operations': [{'type': _OPERATION}]},
], ids=['panel', 'hvplot-operation'])
def test_view_from_spec_loads_nested_objects_without_runtime_keys(source, spec):
    View.from_spec(spec, source)


@pytest.mark.parametrize('use_subclass', [False, True], ids=['Source', 'DuckDBSource'])
def test_duckdb_refuses_root_before_loading_mirrors(monkeypatch, use_subclass):
    pytest.importorskip('duckdb')
    from lumen.sources.duckdb import DuckDBSource
    load = DuckDBSource.from_spec if use_subclass else Source.from_spec
    def fail(*args, **kwargs):
        raise AssertionError('mirror loaded')
    monkeypatch.setattr(Pipeline, 'from_spec', fail)
    spec = {'type': 'duckdb', 'root': '.', 'mirrors': {'t': {'source': 'missing'}}}
    with pytest.raises(ValidationError, match="unknown key 'root'"):
        load(spec)
    assert 'mirrors' in spec


def test_holoviews_view_to_spec_honours_disabled_parameters():
    curve = hv.Curve([1, 2], kdims=[hv.Dimension('x', unit='m')])
    view = HoloViews(object=HoloViews._panel_type(curve))
    obj_spec = view.to_spec()['object']
    assert 'vdims' in obj_spec
    assert obj_spec['kdims'][0]['unit'] == 'm'

    curve.param.vdims.serializable = False
    curve.kdims[0].param.unit.serializable = False
    obj_spec = view.to_spec()['object']
    assert 'vdims' not in obj_spec
    assert 'unit' not in obj_spec['kdims'][0]

    view.object.param.object.serializable = False
    assert 'object' not in view.to_spec()


def test_download_view_kwargs_parameter_is_not_flattened(source):
    pipeline = Pipeline(source=source, table='t')
    view = DownloadView(pipeline=pipeline, format='csv', kwargs={'sep': ';'})
    spec = view.to_spec()
    assert spec['kwargs'] == {'sep': ';'}
    assert 'sep' not in spec

    view.param.kwargs.serializable = False
    spec = view.to_spec()
    assert 'kwargs' not in spec
    assert 'sep' not in spec


def test_download_view_kwargs_round_trip(source):
    pipeline = Pipeline(source=source, table='t')
    view = DownloadView(pipeline=pipeline, format='csv', kwargs={'sep': ';'})
    spec = view.to_spec()
    View.validate(dict(spec, table='t'))
    loaded = View.from_spec(dict(spec, pipeline=pipeline))
    assert isinstance(loaded, DownloadView)
    assert loaded.kwargs == {'sep': ';'}
    assert loaded.to_spec() == spec


def test_download_view_loads_spec_with_flattened_kwargs(source):
    pipeline = Pipeline(source=source, table='t')
    # Specs written before kwargs was serialized as one key also carry
    # its entries flattened next to it.
    spec = {'type': 'download', 'format': 'csv', 'kwargs': {'sep': ';'}, 'sep': ';'}
    loaded = View.from_spec(dict(spec, pipeline=pipeline))
    assert loaded.kwargs == {'sep': ';'}
    assert 'sep' not in loaded.to_spec()


def test_assigned_internal_params_list_is_left_out_of_spec():
    class ListedSettings(Settings):
        _internal_params = ['name', 'value']

    spec = ListedSettings(value=2, cache={'hits': 1}).to_spec()
    assert 'value' not in spec
    assert 'cache' not in spec


@pytest.mark.parametrize('load, prefix', [
    (lambda: Settings.validate({'value': 1, 'cache': {}}), 'Settings'),
    (lambda: View._materialize_dimension({'name': 'x', 'cache': 1}), 'CachedDimension'),
])
def test_unserializable_key_errors_share_one_format(monkeypatch, load, prefix):
    class CachedDimension(hv.Dimension):
        cache = param.Integer(default=0, serializable=False)

    monkeypatch.setattr('lumen.views.base.Dimension', CachedDimension)
    with pytest.raises(ValidationError, match=f"^{prefix} component specification contained unknown key 'cache'"):
        load()
