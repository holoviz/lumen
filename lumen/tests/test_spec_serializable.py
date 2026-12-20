"""
Parameters declared with ``serializable=False`` stay out of a component's
specification: ``to_spec`` leaves them out, and ``validate`` and
``from_spec`` refuse them.
"""
import pandas as pd
import param
import pytest

from lumen.base import Component
from lumen.downloads import Download
from lumen.filters.base import Filter, WidgetFilter
from lumen.pipeline import Pipeline
from lumen.sources.base import InMemorySource, Source
from lumen.transforms.base import Transform
from lumen.validation import ValidationError
from lumen.views.base import View


class Settings(Component):

    value = param.Integer(default=0)

    cache = param.Dict(default={}, serializable=False)

    _valid_keys = 'params'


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
    spec = {'type': 'panel', 'table': 't', 'spec': {'type': 'panel.pane.Markdown', 'object': 'hi'}}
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
