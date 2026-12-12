"""
A specification may only name the kinds of objects its position expects.

Nested ``type:`` references used to resolve any importable callable and call
it with the spec's parameters, so a spec could run e.g. ``subprocess.Popen``.
"""
import json
import re
import subprocess

from pathlib import Path

import pytest

from panel.layout import Column
from panel.pane import JSON, Markdown
from panel.widgets import Checkbox, TextInput

from lumen.sources.base import FileSource
from lumen.util import (
    _set_backend_opts, check_class_value, resolve_class_reference,
)
from lumen.views.base import Panel, View

CONSTRUCTED = []


class KwargsGadget:
    """A class whose constructor accepts any parameter a spec might pass."""

    def __init__(self, **kwargs):
        CONSTRUCTED.append(kwargs)


MODULE_LEVEL_MARKDOWN = Markdown('instance')


@pytest.fixture
def constructed():
    CONSTRUCTED.clear()
    yield CONSTRUCTED
    assert not CONSTRUCTED, f'a spec constructed {CONSTRUCTED}'


@pytest.fixture
def popen(monkeypatch):
    """Replace subprocess.Popen with a class recording whether it was constructed."""
    calls = []

    class Popen:
        def __init__(self, *args, **kwargs):
            calls.append((args, kwargs))

    Popen.__module__, Popen.__qualname__ = 'subprocess', 'Popen'
    monkeypatch.setattr(subprocess, 'Popen', Popen)
    yield {'type': 'subprocess.Popen', 'args': ['true']}
    assert not calls, f'subprocess.Popen was constructed: {calls}'


def _markdown_with(obj):
    return {'type': 'panel', 'spec': {'type': 'panel.layout.Column', 'objects': [
        {'type': 'panel.pane.Markdown', 'object': obj}
    ]}}


def test_panel_view_refuses_a_nested_object_that_is_not_parameterized(popen):
    spec = {'type': 'panel', 'spec': {'type': 'panel.layout.Column', 'objects': [popen]}}
    with pytest.raises(ValueError, match=re.escape("'subprocess.Popen' did not resolve to a 'Parameterized' subclass")):
        View.from_spec(spec)


def test_panel_view_refuses_a_nested_parameterized_instance():
    spec = _markdown_with({'type': f'{__name__}.MODULE_LEVEL_MARKDOWN', 'object': 'B'})
    with pytest.raises(ValueError, match=re.escape(f"'{__name__}.MODULE_LEVEL_MARKDOWN' did not resolve to a class")):
        View.from_spec(spec)


def test_holoviews_view_refuses_an_object_that_is_not_parameterized(popen):
    with pytest.raises(ValueError, match=re.escape("'subprocess.Popen' did not resolve to a 'Parameterized' subclass")):
        View.from_spec({'type': 'holoviews', 'object': popen})


def test_hvplot_view_refuses_an_operation_that_is_not_a_parameterized_function(set_root, popen):
    set_root(str(Path(__file__).parent))
    source = FileSource(tables={'test': 'sources/test.csv'})
    spec = {'type': 'hvplot', 'table': 'test', 'operations': [popen]}
    with pytest.raises(ValueError, match="did not resolve to a 'ParameterizedFunction' subclass"):
        View.from_spec(spec, source)


def test_class_reference_with_parameters_is_never_constructed(constructed):
    gadget = {'type': f'{__name__}.KwargsGadget', 'instance': False, 'x': 1}
    with pytest.raises(ValueError, match=re.escape(f"Class reference '{__name__}.KwargsGadget' cannot take parameters: ['x']")):
        View.from_spec(_markdown_with(gadget))


def test_class_reference_with_parameters_in_a_list_is_never_constructed(constructed):
    gadget = {'type': f'{__name__}.KwargsGadget', 'instance': False, 'x': 1}
    spec = {'type': 'panel', 'spec': {'type': 'panel.layout.Column', 'objects': [gadget]}}
    with pytest.raises(ValueError, match="cannot take parameters"):
        View.from_spec(spec)


def test_holoviews_class_reference_with_parameters_is_never_constructed(constructed):
    gadget = {'type': 'holoviews.element.Curve', 'instance': False, 'data': [1, 2]}
    with pytest.raises(ValueError, match="cannot take parameters"):
        View.from_spec({'type': 'holoviews', 'object': gadget})


def test_class_reference_resolves_only_classes_and_lumen_serialized_functions():
    assert resolve_class_reference('lumen.util._set_backend_opts') is _set_backend_opts
    with pytest.raises(ValueError, match=re.escape("'os.system' did not resolve to a class")):
        resolve_class_reference('os.system')


def test_class_reference_is_refused_for_a_parameter_that_takes_any_value(popen):
    spec = Panel(object=Markdown('A')).to_spec()
    spec['object']['object'] = {'type': 'subprocess.Popen', 'instance': False}
    with pytest.raises(ValueError, match=re.escape("Markdown.object cannot be given the class subprocess.Popen")):
        View.from_spec(spec)


def test_class_reference_is_refused_in_a_list(popen):
    spec = {'type': 'panel', 'spec': {'type': 'panel.layout.Column', 'objects': [
        {'type': 'subprocess.Popen', 'instance': False}
    ]}}
    with pytest.raises(ValueError, match=re.escape("Column.objects cannot be given the class subprocess.Popen")):
        View.from_spec(spec)


def test_class_reference_to_a_parameterized_class_or_builtin_type_is_allowed():
    for cls in (dict, Markdown, Column):
        check_class_value('Markdown', 'object', Markdown.param.object, cls)
    with pytest.raises(ValueError, match=re.escape("cannot be given the class subprocess.Popen")):
        check_class_value('Markdown', 'object', Markdown.param.object, subprocess.Popen)


def test_class_reference_for_a_class_selector_is_validated_by_the_parameter(popen):
    spec = Panel(object=JSON({}, encoder=json.JSONEncoder)).to_spec()
    assert spec['object']['encoder'] == {'type': 'json.encoder.JSONEncoder', 'instance': False}
    assert View.from_spec(spec).object.encoder is json.JSONEncoder

    spec['object']['encoder'] = {'type': 'subprocess.Popen', 'instance': False}
    with pytest.raises(ValueError, match=re.escape("'JSON.encoder' value must be a subclass of JSONEncoder, not <class 'subprocess.Popen'>")):
        View.from_spec(spec)


def test_rx_operation_roundtrips_an_operator():
    a = Checkbox(label='A')
    b = Markdown('B', visible=a.rx().rx.not_())
    spec = Panel(object=Column(a, b)).to_spec()
    column = View.from_spec(spec).object
    assert column[1].visible is True
    column[0].value = True
    assert column[1].visible is False


def test_rx_operation_roundtrips_a_method_of_a_builtin_value():
    a = TextInput(value='a')
    b = Markdown(a.param.value.rx().upper())
    spec = Panel(object=Column(a, b)).to_spec()
    assert spec['object']['objects'][1]['object']['operation']['fn'] == 'upper'
    column = View.from_spec(spec).object
    assert column[1].object == 'A'
    column[0].value = 'b'
    assert column[1].object == 'B'


@pytest.mark.parametrize('fn', [
    'os.system', 'subprocess.getoutput', 'builtins.eval', 'builtins.open',
    'operator.methodcaller', 'operator.call', 'operator.setitem', '_operator.attrgetter',
])
def test_rx_operation_refuses_other_functions(fn):
    a = Checkbox(label='A')
    b = Markdown('B', visible=a.rx().rx.not_())
    spec = Panel(object=Column(a, b)).to_spec()
    spec['object']['objects'][1]['visible']['operation']['fn'] = fn
    with pytest.raises(ValueError, match=re.escape(f"rx operation '{fn}' is not allowed in a specification")):
        View.from_spec(spec)


def _column_objects():
    """An rx expression of the objects of the Column named 'col'."""
    column = {'type': 'param', 'owner': 'col', 'name': 'objects'}
    return {'type': 'rx', 'prev': column, 'operation': None}


def test_rx_method_on_a_component_is_refused(tmp_path):
    target = tmp_path / 'out.html'
    getitem = {'type': 'rx', 'prev': _column_objects(), 'operation': {
        'fn': '__getitem__', 'args': [0], 'kwargs': {}, 'reverse': False
    }}
    save = {'type': 'rx', 'prev': getitem, 'operation': {
        'fn': 'save', 'args': [str(target)], 'kwargs': {}, 'reverse': False
    }}
    spec = {'type': 'panel', 'spec': {'type': 'panel.layout.Column', 'name': 'col', 'objects': [
        {'type': 'panel.pane.Markdown', 'object': 'A'},
        {'type': 'panel.pane.Markdown', 'object': save},
    ]}}
    with pytest.raises(ValueError, match=re.escape("rx method '__getitem__' on a list is not allowed")):
        View.from_spec(spec)
    assert not target.exists()

    getitem['operation']['fn'] = 'operator.getitem'
    with pytest.raises(ValueError, match=re.escape("rx method 'save' on a Markdown is not allowed")):
        View.from_spec(spec)
    assert not target.exists()


@pytest.mark.parametrize('method', ['append', 'clear', 'pop'])
def test_rx_method_that_mutates_a_value_is_refused(method):
    op = {'type': 'rx', 'prev': _column_objects(), 'operation': {
        'fn': method, 'args': [], 'kwargs': {}, 'reverse': False
    }}
    spec = {'type': 'panel', 'spec': {'type': 'panel.layout.Column', 'name': 'col', 'objects': [
        {'type': 'panel.pane.Markdown', 'object': 'A'},
        {'type': 'panel.pane.Markdown', 'object': op},
    ]}}
    with pytest.raises(ValueError, match=re.escape(f"rx method '{method}' on a list is not allowed")):
        View.from_spec(spec)
