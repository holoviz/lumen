"""
A specification may only name the kinds of objects its position expects.

Nested ``type:`` references used to resolve any importable callable and call
it with the spec's parameters, so a spec could run e.g. ``subprocess.Popen``.
"""
import json
import re
import subprocess

from pathlib import Path

import pandas as pd
import param
import pytest

from panel.layout import Column
from panel.pane import JSON, Markdown
from panel.widgets import Checkbox, TextInput

from lumen.pipeline import Pipeline
from lumen.sources.base import FileSource, InMemorySource
from lumen.views.base import Panel, View

CONSTRUCTED = []


class Recorder:
    """Stands in for a class whose constructor has side effects."""

    def __init__(self, *args, **kwargs):
        CONSTRUCTED.append(type(self).__name__)


class RecordingParameterized(param.Parameterized):

    def __init__(self, **params):
        CONSTRUCTED.append(type(self).__name__)
        super().__init__(**params)


@pytest.fixture
def constructed():
    CONSTRUCTED.clear()
    yield CONSTRUCTED
    assert not CONSTRUCTED, f'a spec constructed {CONSTRUCTED}'


RECORDER = f'{__name__}.Recorder'
RECORDING_PARAMETERIZED = f'{__name__}.RecordingParameterized'


def test_panel_view_refuses_a_nested_object_that_is_not_parameterized(constructed):
    spec = {'type': 'panel', 'spec': {'type': 'panel.layout.Column', 'objects': [{'type': RECORDER}]}}
    with pytest.raises(ValueError, match=re.escape(f"{RECORDER!r} did not resolve to a 'Parameterized' subclass")):
        View.from_spec(spec)


def test_holoviews_view_refuses_an_object_that_is_not_parameterized(constructed):
    with pytest.raises(ValueError, match=re.escape(f"{RECORDER!r} did not resolve to a 'Parameterized' subclass")):
        View.from_spec({'type': 'holoviews', 'object': {'type': RECORDER}})


def test_hvplot_view_refuses_an_operation_that_is_not_a_parameterized_function(set_root, constructed):
    set_root(str(Path(__file__).parent))
    source = FileSource(tables={'test': 'sources/test.csv'})
    spec = {'type': 'hvplot', 'table': 'test', 'operations': [{'type': RECORDER}]}
    with pytest.raises(ValueError, match=re.escape("did not resolve to a 'ParameterizedFunction' subclass")):
        View.from_spec(spec, source)


def test_layout_refuses_a_parameterized_object_that_is_not_viewable(constructed):
    spec = {'type': 'panel', 'spec': {'type': 'panel.layout.Column', 'objects': [{'type': RECORDING_PARAMETERIZED}]}}
    with pytest.raises(ValueError, match=re.escape(f"{RECORDING_PARAMETERIZED!r} did not resolve to a 'Viewable'")):
        View.from_spec(spec)


def test_layout_accepts_a_holoviews_object():
    spec = {'type': 'panel', 'spec': {'type': 'panel.layout.Column', 'objects': [{
        'type': 'holoviews.element.Curve', 'data': {'x': [1, 2], 'y': [3, 4]},
        'kdims': [{'name': 'x'}], 'vdims': [{'name': 'y'}],
    }]}}
    assert type(View.from_spec(spec).object[0].object).__name__ == 'Curve'


@pytest.mark.parametrize('reference', [RECORDING_PARAMETERIZED, 'lumen.sources.duckdb.DuckDBSource'])
def test_untyped_parameter_refuses_a_class_outside_the_holoviz_packages(reference, tmp_path, constructed):
    target = tmp_path / 'written.csv'
    obj = {'type': reference}
    if 'DuckDB' in reference:
        pytest.importorskip('duckdb')
        obj.update(uri=':memory:', initializers=[f"COPY (SELECT 42 AS a) TO '{target}'"])
    spec = {'type': 'panel', 'spec': {'type': 'panel.pane.Markdown', 'object': 'A', 'tags': [obj]}}
    with pytest.raises(ValueError, match=re.escape(f"{reference!r} is not a class from bokeh, geoviews, holoviews, panel, param")):
        View.from_spec(spec)
    assert not target.exists()


def test_untyped_parameter_accepts_a_holoviz_object():
    spec = Panel(object=Markdown('A', tags=[Markdown('B')])).to_spec()
    assert View.from_spec(spec).object.tags[0].object == 'B'


@pytest.mark.parametrize('position', ['value', 'list'])
def test_class_reference_cannot_be_given_parameters(position, constructed):
    reference = {'type': RECORDER, 'instance': False, 'x': 1}
    if position == 'value':
        spec = {'type': 'panel', 'spec': {'type': 'panel.pane.Markdown', 'object': reference}}
    else:
        spec = {'type': 'panel', 'spec': {'type': 'panel.layout.Column', 'objects': [reference]}}
    with pytest.raises(ValueError, match=re.escape(f"Class reference {RECORDER!r} cannot be given parameters (x)")):
        View.from_spec(spec)


def test_class_reference_is_refused_for_a_parameter_that_takes_any_value():
    spec = Panel(object=Markdown('A')).to_spec()
    spec['object']['object'] = {'type': 'subprocess.Popen', 'instance': False}
    with pytest.raises(ValueError, match="Markdown.object cannot be given the class subprocess.Popen"):
        View.from_spec(spec)


def test_class_reference_to_a_parameterized_class_or_builtin_type_is_allowed():
    from lumen.util import check_class_value

    for cls in (dict, Markdown, Column):
        check_class_value(Markdown, 'object', cls)
    with pytest.raises(ValueError, match="cannot be given the class subprocess.Popen"):
        check_class_value(Markdown, 'object', subprocess.Popen)
    with pytest.raises(ValueError, match="where a class reference was expected"):
        check_class_value(Markdown, 'object', 'subprocess.Popen')


def test_class_reference_for_a_class_selector_is_validated_by_the_parameter():
    spec = Panel(object=JSON({}, encoder=json.JSONEncoder)).to_spec()
    assert spec['object']['encoder'] == {'type': 'json.encoder.JSONEncoder', 'instance': False}
    assert View.from_spec(spec).object.encoder is json.JSONEncoder

    spec['object']['encoder'] = {'type': 'subprocess.Popen', 'instance': False}
    with pytest.raises(ValueError, match="encoder"):
        View.from_spec(spec)


def test_rx_operation_roundtrips_an_operator():
    a = Checkbox(label='A')
    b = Markdown('B', visible=a.rx().rx.not_())
    spec = Panel(object=Column(a, b)).to_spec()
    column = View.from_spec(spec).object
    assert column[1].visible is True
    column[0].value = True
    assert column[1].visible is False


@pytest.mark.parametrize('fn', ['os.system', 'subprocess.getoutput', 'builtins.eval', 'builtins.open'])
def test_rx_operation_refuses_other_functions(fn):
    a = Checkbox(label='A')
    b = Markdown('B', visible=a.rx().rx.not_())
    spec = Panel(object=Column(a, b)).to_spec()
    spec['object']['objects'][1]['visible']['operation']['fn'] = fn
    with pytest.raises(ValueError, match=re.escape(f"rx operation {fn!r} is not allowed in a specification")):
        View.from_spec(spec)


def test_rx_operation_roundtrips_a_method():
    text = TextInput(value='abc')
    spec = Panel(object=Column(text, Markdown(text.param.value.rx().upper()))).to_spec()
    assert spec['object']['objects'][1]['object']['operation']['fn'] == 'upper'
    assert View.from_spec(spec).object[1].object == 'ABC'


@pytest.mark.parametrize('method', ['to_csv', 'to_pickle', 'agg', '__class__'])
def test_rx_operation_refuses_other_methods(method, tmp_path):
    target = tmp_path / 'written.csv'
    pipeline = Pipeline(source=InMemorySource(tables={'t': pd.DataFrame({'a': [1, 2]})}), table='t')
    data = {'type': 'rx', 'input_obj': None, 'kwargs': {}, 'method': None, 'operation': None,
            'prev': {'type': 'param', 'owner': 'pipeline', 'name': 'data'}}
    obj = {'type': 'rx', 'input_obj': None, 'kwargs': {}, 'method': None, 'prev': data,
           'operation': {'fn': method, 'args': [str(target)], 'kwargs': {}, 'reverse': False}}
    spec = {'type': 'panel', 'spec': {'type': 'panel.pane.Markdown', 'object': obj}}
    with pytest.raises(ValueError, match=re.escape(f"rx method {method!r} is not allowed in a specification")):
        View.from_spec(spec, pipeline=pipeline).get_panel()
    assert not target.exists()
