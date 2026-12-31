"""
Spec values must never make a Param deserializer read a file from the server.

param.DataFrame, param.DataFrameLike and param.Array deserialize a string by
loading it as a path, including with pandas.read_pickle and numpy.load.
"""
import json
import pickle

from pathlib import Path

import numpy as np
import pandas as pd
import param
import pytest

from panel.widgets import Widget

from lumen.util import refuse_file_path
from lumen.variables.base import Variable
from lumen.views.base import View


class DataWidget(Widget):

    value = param.DataFrame()

    array = param.Array()


class _Payload:

    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (Path.touch, (self.marker,))


@pytest.fixture
def payloads(tmp_path, monkeypatch):
    """
    A pickle and an .npy file whose loading would touch a marker file.

    The loaders are patched to record calls, which is what the tests check;
    the marker only fires if a loader is reached some other way.
    """
    marker = tmp_path / 'PWNED'
    pkl = tmp_path / 'data.pkl'
    pkl.write_bytes(pickle.dumps(_Payload(marker)))
    npy = tmp_path / 'data.npy'
    np.save(npy, np.array([_Payload(marker)], dtype=object), allow_pickle=True)
    loads = []
    monkeypatch.setattr(pd, 'read_pickle', lambda *a, **k: loads.append(a))
    monkeypatch.setattr(np, 'load', lambda *a, **k: loads.append(a))
    yield {'value': str(pkl), 'array': str(npy)}
    assert not loads, f'a spec value was loaded from a file: {loads}'
    assert not marker.exists()


@pytest.mark.parametrize('pname', ['value', 'array'])
def test_widget_variable_refuses_a_file_path(payloads, pname):
    spec = {'type': 'widget', 'name': 'data', 'kind': f'{__name__}.DataWidget', pname: payloads[pname]}
    with pytest.raises(ValueError, match=f"Widget variable 'data' cannot read '{pname}' from a file path"):
        Variable.from_spec(spec)


def test_widget_variable_refuses_a_file_path_as_default(payloads):
    spec = {'type': 'widget', 'name': 'data', 'kind': f'{__name__}.DataWidget', 'default': payloads['value']}
    with pytest.raises(ValueError, match="cannot read 'value' from a file path"):
        Variable.from_spec(spec)


def test_widget_variable_deserializes_inline_records():
    records = [{'A': 1, 'B': 'x'}, {'A': 2, 'B': 'y'}]
    var = Variable.from_spec({'type': 'widget', 'kind': f'{__name__}.DataWidget', 'value': records})
    assert isinstance(var.value, pd.DataFrame)
    assert var.value.to_dict('records') == records


@pytest.mark.parametrize('pname', ['value', 'array'])
def test_panel_view_refuses_a_file_path_in_a_nested_object(payloads, pname):
    spec = {
        'type': 'panel',
        'spec': {
            'type': 'panel.layout.Column',
            'objects': [{'type': f'{__name__}.DataWidget', pname: json.dumps(payloads[pname])}],
        },
    }
    with pytest.raises(ValueError, match=f"DataWidget cannot read '{pname}' from a file path"):
        View.from_spec(spec)


def test_panel_view_deserializes_inline_json_records():
    records = [{'A': 1}, {'A': 2}]
    spec = {
        'type': 'panel',
        'spec': {
            'type': 'panel.layout.Column',
            'objects': [{'type': f'{__name__}.DataWidget', 'value': json.dumps(records)}],
        },
    }
    view = View.from_spec(spec)
    assert view.object[0].value.to_dict('records') == records


@pytest.mark.parametrize('ptype', [param.DataFrame, param.Array, getattr(param, 'DataFrameLike', param.DataFrame)])
def test_refuse_file_path_only_refuses_strings_for_file_loading_parameters(ptype):
    with pytest.raises(ValueError, match="Owner cannot read 'p' from a file path"):
        refuse_file_path('Owner', 'p', ptype(), '/tmp/data.pkl')
    refuse_file_path('Owner', 'p', ptype(), [{'A': 1}])
    refuse_file_path('Owner', 'p', ptype(), None)
    refuse_file_path('Owner', 'p', param.String(), '/tmp/data.pkl')
    refuse_file_path('Owner', 'p', param.Path(), '/tmp/data.pkl')
