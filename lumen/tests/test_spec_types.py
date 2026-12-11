"""
A specification may only name the kinds of objects its position expects.

Nested ``type:`` references used to resolve any importable callable and call
it with the spec's parameters, so a spec could run e.g. ``subprocess.Popen``.
"""
import json
import subprocess

from pathlib import Path

import pytest

from panel.layout import Column
from panel.pane import JSON, Markdown
from panel.widgets import Checkbox

from lumen.sources.base import FileSource
from lumen.util import check_class_value
from lumen.views.base import Panel, View


@pytest.fixture
def marker(tmp_path):
    marker = tmp_path / 'PWNED'
    yield marker
    assert not marker.exists()


def _popen(marker):
    return {'type': 'subprocess.Popen', 'args': ['touch', str(marker)]}


def test_panel_view_refuses_a_nested_object_that_is_not_parameterized(marker):
    spec = {'type': 'panel', 'spec': {'type': 'panel.layout.Column', 'objects': [_popen(marker)]}}
    with pytest.raises(ValueError, match="'subprocess.Popen' did not resolve to a 'Parameterized' subclass"):
        View.from_spec(spec)


def test_holoviews_view_refuses_an_object_that_is_not_parameterized(marker):
    with pytest.raises(ValueError, match="'subprocess.Popen' did not resolve to a 'Parameterized' subclass"):
        View.from_spec({'type': 'holoviews', 'object': _popen(marker)})


def test_hvplot_view_refuses_an_operation_that_is_not_a_parameterized_function(set_root, marker):
    set_root(str(Path(__file__).parent))
    source = FileSource(tables={'test': 'sources/test.csv'})
    spec = {'type': 'hvplot', 'table': 'test', 'operations': [_popen(marker)]}
    with pytest.raises(ValueError, match="did not resolve to a 'ParameterizedFunction' subclass"):
        View.from_spec(spec, source)


def test_class_reference_is_refused_for_a_parameter_that_takes_any_value():
    spec = Panel(object=Markdown('A')).to_spec()
    spec['object']['object'] = {'type': 'subprocess.Popen', 'instance': False}
    with pytest.raises(ValueError, match="Markdown.object cannot be given the class subprocess.Popen"):
        View.from_spec(spec)


def test_class_reference_to_a_parameterized_class_or_builtin_type_is_allowed():
    for cls in (dict, Markdown, Column):
        check_class_value(Markdown, 'object', cls)
    with pytest.raises(ValueError, match="cannot be given the class subprocess.Popen"):
        check_class_value(Markdown, 'object', subprocess.Popen)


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
    with pytest.raises(ValueError, match=f"rx operation '{fn}' is not allowed in a specification"):
        View.from_spec(spec)
