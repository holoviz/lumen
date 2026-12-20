"""
Parameters declared with ``serializable=False`` stay out of a component's
specification: ``to_spec`` leaves them out and ``validate`` refuses them.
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
    for p in internal:
        if p != 'name':
            assert p not in (cls._valid_keys_ or [])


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
