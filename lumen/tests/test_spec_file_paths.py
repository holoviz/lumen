"""
Spec values must never read local files from the server.

param.DataFrame, param.DataFrameLike and param.Array deserialize a string by
loading it as a path (including with pandas.read_pickle and numpy.load), and
Panel's FileDownload widget and media/image/document panes open local paths
passed via their ``file`` or ``object`` parameters.
"""
import io
import json
import pickle
import struct
import sys
import zlib

from pathlib import Path

import numpy as np
import pandas as pd
import panel as pn
import param
import pytest

from panel.widgets import Widget

from lumen.pipeline import Pipeline
from lumen.sources.base import Source
from lumen.state import state
from lumen.util import refuse_file_path
from lumen.variables.base import Variable, Variables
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
    """A pickle and an .npy file whose loading would touch a marker file."""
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


def _minimal_png_bytes() -> bytes:
    def chunk(ctype: bytes, data: bytes) -> bytes:
        c = ctype + data
        return struct.pack('>I', len(data)) + c + struct.pack('>I', zlib.crc32(c) & 0xFFFFFFFF)

    ihdr = struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(b'\x00\xff\x00\x00')
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', ihdr) + chunk(b'IDAT', idat) + chunk(b'IEND', b'')


class _InlineSource(Source):

    def get(self, table, **query):
        return pd.DataFrame({'a': [1, 2]})

    def get_tables(self):
        return ['t']


_PNG_BYTES = _minimal_png_bytes()
_JPG_BYTES = b'\xff\xd8\xff\xc0\x00\x0b\x08\x00\x01\x00\x01\x01\x01\x11\x00\xff\xd9'
_GIF_BYTES = b'GIF89a\x01\x00\x01\x00\x00\x00\x00;'
_ICO_BYTES = b'\x00\x00\x01\x00\x01\x00\x01\x01'
_WEBP_BYTES = b'RIFF\x18\x00\x00\x00WEBPVP8L\x0c\x00\x00\x00\x2f\x00\x00\x00\x00'
_AVIF_BYTES = b'\x00\x00\x00\x10ftypavif\x00\x00\x00\x00ispe\x00\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00\x01'
_SVG_STR = '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"></svg>'
_XML_SVG_STR = '<?xml version="1.0" encoding="UTF-8"?>\n' + _SVG_STR
_PDF_BYTES = b'%PDF-1.4\n%%EOF\n'
_AUDIO_BYTES = b'ID3'
_VIDEO_BYTES = b'\x00\x00\x00\x18ftypmp42'

MEDIA_PANES = [
    ('panel.pane.Image', 'img.png', 'https://example.com/img.png', _PNG_BYTES),
    ('panel.pane.PNG', 'img.png', 'https://example.com/img.png', _PNG_BYTES),
    ('panel.pane.JPG', 'img.jpg', 'https://example.com/img.jpg', _JPG_BYTES),
    ('panel.pane.GIF', 'img.gif', 'https://example.com/img.gif', _GIF_BYTES),
    ('panel.pane.ICO', 'img.ico', 'https://example.com/img.ico', _ICO_BYTES),
    ('panel.pane.WebP', 'img.webp', 'https://example.com/img.webp', _WEBP_BYTES),
    ('panel.pane.AVIF', 'img.avif', 'https://example.com/img.avif', _AVIF_BYTES),
    ('panel.pane.SVG', 'img.svg', 'https://example.com/img.svg', _SVG_STR),
    ('panel.pane.PDF', 'doc.pdf', 'https://example.com/doc.pdf', _PDF_BYTES),
    ('panel.pane.Video', 'clip.mp4', 'https://example.com/clip.mp4', _VIDEO_BYTES),
    ('panel.pane.Audio', 'clip.mp3', 'https://example.com/clip.mp3', _AUDIO_BYTES),
]


@pytest.mark.parametrize('embed', [True, False])
def test_file_download_refuses_local_file_path(tmp_path, embed):
    secret = tmp_path / 'secret.txt'
    secret.write_text('TOP_SECRET')
    spec = {
        'type': 'panel',
        'spec': {
            'type': 'panel.widgets.FileDownload',
            'file': str(secret),
            'embed': embed,
        },
    }
    with pytest.raises(ValueError, match="FileDownload cannot read 'file' from a file path"):
        View.from_spec(spec)


@pytest.mark.parametrize('widget_type', ['panel.widgets.FileDownload', 'panel_material_ui.FileDownload'])
def test_file_download_refuses_json_quoted_and_path_values(tmp_path, widget_type):
    if widget_type.startswith('panel_material_ui'):
        pytest.importorskip('panel_material_ui')
    secret = tmp_path / 'secret.txt'
    secret.write_text('TOP_SECRET')
    for value in (json.dumps(str(secret)), secret, 'https://example.com/a.txt'):
        spec = {'type': 'panel', 'spec': {'type': widget_type, 'file': value, 'embed': True}}
        with pytest.raises(ValueError, match="FileDownload cannot read 'file' from a file path"):
            View.from_spec(spec)


def test_file_download_allows_inline_bytesio_and_none():
    view = View.from_spec({
        'type': 'panel',
        'spec': {
            'type': 'panel.widgets.FileDownload',
            'file': io.BytesIO(b'hello'),
            'filename': 'hello.txt',
            'embed': True,
        },
    })
    assert view.object.data is not None
    assert view.object.filename == 'hello.txt'

    empty = View.from_spec({'type': 'panel', 'spec': {'type': 'panel.widgets.FileDownload', 'file': None}})
    assert empty.object.file is None


def test_widget_variable_and_download_view_refuse_file_download_path(tmp_path):
    secret = tmp_path / 'secret.txt'
    secret.write_text('TOP_SECRET')
    with pytest.raises(ValueError, match="Widget variable 'dl' cannot read 'file' from a file path"):
        Variable.from_spec({
            'type': 'widget', 'name': 'dl', 'kind': 'FileDownload', 'file': str(secret), 'embed': True,
        })

    pipeline = Pipeline(source=_InlineSource(), table='t')
    view = View.from_spec(
        {'type': 'download', 'format': 'csv', 'kwargs': {'file': str(secret), 'embed': True}},
        pipeline=pipeline,
    )
    with pytest.raises(ValueError, match="DownloadView cannot read 'file' from a file path"):
        view.get_panel()


@pytest.mark.parametrize('pane_type,filename,url,inline', MEDIA_PANES)
def test_media_pane_refuses_local_file_path(tmp_path, pane_type, filename, url, inline):
    local = tmp_path / filename
    local.write_bytes(inline.encode() if isinstance(inline, str) else inline)
    cls_name = pane_type.rsplit('.', 1)[-1]
    for bad in (str(local), json.dumps(str(local)), local, f'file://{local}', filename):
        spec = {'type': 'panel', 'spec': {'type': pane_type, 'object': bad}}
        with pytest.raises(ValueError, match=f"{cls_name} cannot read 'object' from a file path"):
            View.from_spec(spec)


@pytest.mark.parametrize('pane_type,filename,url,inline', MEDIA_PANES)
def test_media_pane_allows_url_and_inline_data(pane_type, filename, url, inline):
    url_view = View.from_spec({'type': 'panel', 'spec': {'type': pane_type, 'object': url}})
    assert url_view.object.object == url

    inline_view = View.from_spec({'type': 'panel', 'spec': {'type': pane_type, 'object': inline}})
    assert inline_view.object.object == inline


def test_svg_and_image_allow_inline_svg_and_bytesio():
    img = View.from_spec({'type': 'panel', 'spec': {'type': 'panel.pane.Image', 'object': _SVG_STR}})
    assert img.object.object == _SVG_STR

    svg = View.from_spec({'type': 'panel', 'spec': {'type': 'panel.pane.SVG', 'object': io.BytesIO(_SVG_STR.encode())}})
    assert isinstance(svg.object.object, io.BytesIO)


def test_audio_and_video_allow_bytesio_and_empty():
    for pane_type, data in (('panel.pane.Audio', _AUDIO_BYTES), ('panel.pane.Video', _VIDEO_BYTES)):
        buf = io.BytesIO(data)
        view = View.from_spec({'type': 'panel', 'spec': {'type': pane_type, 'object': buf}})
        assert view.object.object is buf

        empty = View.from_spec({'type': 'panel', 'spec': {'type': pane_type, 'object': None}})
        assert empty.object.object is None


def test_vtkjs_pane_refuses_local_path_and_url_and_allows_bytesio(tmp_path):
    local = tmp_path / 'scene.vtkjs'
    local.write_bytes(b'PK\x03\x04')
    with pytest.raises(ValueError, match="VTKJS cannot read 'object' from a file path"):
        View.from_spec({'type': 'panel', 'spec': {'type': 'panel.pane.vtk.vtk.VTKJS', 'object': str(local)}})

    url = 'https://example.com/scene.vtkjs'
    with pytest.raises(ValueError, match="VTKJS cannot fetch 'object' from a URL on the server"):
        View.from_spec({'type': 'panel', 'spec': {'type': 'panel.pane.vtk.vtk.VTKJS', 'object': url}})
    with pytest.raises(ValueError, match="Column cannot fetch 'objects' from a URL on the server"):
        View.from_spec({'type': 'panel', 'spec': {'type': 'panel.layout.Column', 'objects': [url]}})

    buf = io.BytesIO(b'PK\x03\x04')
    buf_view = View.from_spec({'type': 'panel', 'spec': {'type': 'panel.pane.vtk.vtk.VTKJS', 'object': buf}})
    assert buf_view.object.object is buf


@pytest.mark.parametrize('pane_type,url', [
    ('panel.pane.Image', 'http://127.0.0.1:9/a.png'),
    ('panel.pane.PNG', 'http://127.0.0.1:9/a.png'),
    ('panel.pane.SVG', 'http://127.0.0.1:9/a.svg'),
    ('panel.pane.PDF', 'http://127.0.0.1:9/a.pdf'),
])
def test_file_reading_panes_refuse_embed(pane_type, url):
    cls_name = pane_type.rsplit('.', 1)[-1]
    for bad_embed in (
        True,
        'true',
        1,
        {'type': 'rx', 'input_obj': False},
        {'type': 'panel.widgets.Checkbox', 'value': True},
        {'type': 'panel.widgets.Checkbox', 'value': False},
    ):
        spec = {'type': 'panel', 'spec': {'type': pane_type, 'object': url, 'embed': bad_embed}}
        with pytest.raises(ValueError, match=f"{cls_name} cannot fetch 'embed' from a URL on the server"):
            View.from_spec(spec)

    ok = View.from_spec({'type': 'panel', 'spec': {'type': pane_type, 'object': url, 'embed': False}})
    assert ok.object.object == url
    assert ok.object.embed is False


def test_layout_children_refuse_auto_dispatched_local_paths(tmp_path):
    svg = tmp_path / 'secret.svg'
    svg.write_text('SECRET')
    pdf = tmp_path / 'secret.pdf'
    pdf.write_bytes(_PDF_BYTES)
    mp3 = tmp_path / 'secret.mp3'
    mp3.write_bytes(_AUDIO_BYTES)

    for path in (svg, pdf, mp3):
        with pytest.raises(ValueError, match="Column cannot read 'objects' from a file path"):
            View.from_spec({'type': 'panel', 'spec': {'type': 'panel.layout.Column', 'objects': [str(path)]}})

    with pytest.raises(ValueError, match="Tabs cannot read 'objects' from a file path"):
        View.from_spec({'type': 'panel', 'spec': {'type': 'panel.layout.Tabs', 'objects': [('T', str(svg))]}})

    with pytest.raises(ValueError, match="Card cannot read 'header' from a file path"):
        View.from_spec({'type': 'panel', 'spec': {'type': 'panel.layout.Card', 'header': str(svg)}})

    ok = View.from_spec({
        'type': 'panel',
        'spec': {'type': 'panel.layout.Column', 'objects': ['Hello world', 'https://example.com/a.png', _SVG_STR]},
    })
    assert len(ok.object) == 3


def test_variable_reference_cannot_bypass_file_path_check(tmp_path):
    secret = tmp_path / 'secret.txt'
    secret.write_text('TOP_SECRET')
    old_var = state._variable
    try:
        state._variable = Variables.from_spec({'secret_path': {'type': 'constant', 'default': str(secret)}})
        with pytest.raises(ValueError, match="FileDownload cannot read 'file' from a file path"):
            View.from_spec({
                'type': 'panel',
                'spec': {'type': 'panel.widgets.FileDownload', 'file': '$variables.secret_path', 'embed': True},
            })
        with pytest.raises(ValueError, match="SVG cannot read 'object' from a file path"):
            View.from_spec({
                'type': 'panel',
                'spec': {'type': 'panel.pane.SVG', 'object': '$variables.secret_path'},
            })
    finally:
        state._variable = old_var


def _column(*objects):
    return {'type': 'panel.layout.Column', 'objects': list(objects)}


def _text_input(label, value):
    return {'type': 'panel.widgets.TextInput', 'label': label, 'value': value}


def _param_ref(owner):
    return {'type': 'param', 'owner': owner, 'name': 'value'}


REF_BYPASS_CASES = [
    pytest.param(
        lambda txt, svg: {'type': 'panel.widgets.FileDownload', 'file': {'type': 'rx', 'input_obj': txt}, 'embed': True},
        "FileDownload cannot read 'file'", id='rx-file-download',
    ),
    pytest.param(
        lambda txt, svg: {'type': 'panel.pane.SVG', 'object': {'type': 'rx', 'input_obj': svg}},
        "SVG cannot read 'object'", id='rx-svg',
    ),
    pytest.param(
        lambda txt, svg: {'type': 'panel.layout.Column', 'objects': {'type': 'rx', 'input_obj': [svg]}},
        "Column cannot read 'objects'", id='rx-column-objects',
    ),
    pytest.param(
        lambda txt, svg: _column({'type': 'rx', 'input_obj': svg}),
        "Column cannot read 'objects'", id='rx-column-item',
    ),
    pytest.param(
        lambda txt, svg: {'type': 'panel.param.ParamRef', 'object': {'type': 'rx', 'input_obj': svg}},
        "ParamRef cannot read 'object'", id='rx-param-ref',
    ),
    pytest.param(
        lambda txt, svg: {'type': 'panel.param.ReactiveExpr', 'object': {'type': 'rx', 'input_obj': svg}},
        "ReactiveExpr cannot read 'object'", id='rx-reactive-expr',
    ),
    pytest.param(
        lambda txt, svg: _column(
            _text_input('inp', txt),
            {'type': 'panel.widgets.FileDownload', 'file': _param_ref('inp'), 'embed': True},
        ),
        "FileDownload cannot read 'file'", id='backward-param-file-download',
    ),
    pytest.param(
        lambda txt, svg: _column(
            {'type': 'panel.pane.SVG', 'object': _param_ref('inp2')}, _text_input('inp2', svg),
        ),
        "SVG cannot read 'object'", id='forward-param-svg',
    ),
    pytest.param(
        lambda txt, svg: _column(
            {'type': 'panel.widgets.FileDownload', 'file': _param_ref('inp3'), 'embed': False},
            _text_input('inp3', txt),
        ),
        "FileDownload cannot read 'file'", id='forward-param-file-download',
    ),
    pytest.param(
        lambda txt, svg: {
            'type': 'panel.widgets.FileDownload',
            'file': {'type': 'panel.widgets.TextInput', 'value': txt}, 'embed': True,
        },
        "FileDownload cannot read 'file'", id='widget-file-download',
    ),
    pytest.param(
        lambda txt, svg: {'type': 'panel.pane.SVG', 'object': {'type': 'panel.widgets.TextInput', 'value': svg}},
        "SVG cannot read 'object'", id='widget-svg',
    ),
    pytest.param(
        lambda txt, svg: {
            'type': 'panel.chat.ChatMessage', 'object': 'hi',
            'avatar': {'type': 'rx', 'input_obj': svg},
        },
        "ChatMessage cannot read 'avatar'", id='rx-chat-avatar',
    ),
]


@pytest.mark.parametrize('make_spec,match', REF_BYPASS_CASES)
def test_rx_and_param_refs_cannot_bypass_file_path_check(tmp_path, make_spec, match):
    secret_txt = tmp_path / 'secret.txt'
    secret_txt.write_text('TOP_SECRET')
    secret_svg = tmp_path / 'secret.svg'
    secret_svg.write_text(_SVG_STR)
    spec = make_spec(str(secret_txt), str(secret_svg))
    with pytest.raises(ValueError, match=match):
        View.from_spec({'type': 'panel', 'spec': spec})


def test_widget_reference_cannot_bypass_avatar_check(tmp_path):
    secret_svg = tmp_path / 'secret.svg'
    secret_svg.write_text(_SVG_STR)
    with pytest.raises(ValueError, match="ChatMessage cannot read 'avatar' from a file path"):
        refuse_file_path(
            'ChatMessage', 'avatar', pn.chat.ChatMessage.param['avatar'],
            pn.widgets.TextInput(value=str(secret_svg)), owner_type=pn.chat.ChatMessage,
        )


def test_gridspec_and_placeholder_refuse_auto_dispatched_local_paths(tmp_path):
    svg = tmp_path / 'secret.svg'
    svg.write_text(_SVG_STR)

    with pytest.raises(ValueError, match="GridSpec cannot read 'objects' from a file path"):
        View.from_spec({
            'type': 'panel',
            'spec': {'type': 'panel.layout.GridSpec', 'objects': {(0, 0, 1, 1): str(svg)}},
        })

    with pytest.raises(ValueError, match="GridSpec cannot read 'objects' from a file path"):
        View.from_spec({
            'type': 'panel',
            'spec': {'type': 'panel.layout.GridSpec', 'objects': {'type': 'rx', 'input_obj': {(0, 0, 1, 1): str(svg)}}},
        })

    ok_grid = View.from_spec({
        'type': 'panel',
        'spec': {'type': 'panel.layout.GridSpec', 'objects': {(0, 0, 1, 1): 'Hello grid'}},
    })
    assert len(ok_grid.object.objects) == 1

    with pytest.raises(ValueError, match="Placeholder cannot read 'object' from a file path"):
        View.from_spec({
            'type': 'panel',
            'spec': {'type': 'panel.pane.Placeholder', 'object': str(svg)},
        })

    with pytest.raises(ValueError, match="Placeholder cannot read 'object' from a file path"):
        View.from_spec({
            'type': 'panel',
            'spec': {'type': 'panel.pane.Placeholder', 'object': {'type': 'rx', 'input_obj': str(svg)}},
        })

    ok_placeholder = View.from_spec({
        'type': 'panel',
        'spec': {
            'type': 'panel.pane.Placeholder',
            'object': {'type': 'panel.widgets.TextInput', 'value': str(svg)},
        },
    })
    assert isinstance(ok_placeholder.object.object, pn.widgets.TextInput)


@pytest.mark.parametrize('chat_type', ['panel.chat.ChatMessage', 'panel_material_ui.ChatMessage'])
def test_chat_message_refuses_local_paths_in_object_and_avatar(tmp_path, monkeypatch, chat_type):
    if chat_type.startswith('panel_material_ui'):
        pytest.importorskip('panel_material_ui')
    import requests
    monkeypatch.setattr(requests, 'request', lambda *a, **k: pytest.fail(f'unexpected server fetch: {a} {k}'))

    svg = tmp_path / 'secret.svg'
    svg.write_text(_SVG_STR)
    png = tmp_path / 'secret.png'
    png.write_bytes(_PNG_BYTES)

    with pytest.raises(ValueError, match="ChatMessage cannot read 'object' from a file path"):
        View.from_spec({'type': 'panel', 'spec': {'type': chat_type, 'object': str(svg)}})

    for bad_avatar in (str(svg), str(png), png, f'file://{svg}'):
        with pytest.raises(ValueError, match="ChatMessage cannot read 'avatar' from a file path"):
            View.from_spec({'type': 'panel', 'spec': {'type': chat_type, 'object': 'hi', 'avatar': bad_avatar}})
        with pytest.raises(ValueError, match="ChatMessage cannot read 'default_avatars' from a file path"):
            View.from_spec({
                'type': 'panel',
                'spec': {'type': chat_type, 'object': 'hi', 'default_avatars': {'user': bad_avatar}},
            })

    ok = View.from_spec({
        'type': 'panel',
        'spec': {'type': chat_type, 'object': 'Hello chat', 'avatar': '🤖'},
    })
    assert ok.object.avatar == '🤖'

    url = 'https://example.com/avatar.png'
    if chat_type.startswith('panel_material_ui'):
        # panel-material-ui ChatMessage fetches URL avatars server-side unconditionally.
        with pytest.raises(ValueError, match="ChatMessage cannot fetch 'avatar' from a URL on the server"):
            View.from_spec({'type': 'panel', 'spec': {'type': chat_type, 'object': 'hi', 'avatar': url}})
        with pytest.raises(ValueError, match="ChatMessage cannot fetch 'avatar' from a URL on the server"):
            View.from_spec({
                'type': 'panel',
                'spec': {
                    'type': chat_type, 'object': 'hi',
                    'avatar': {'type': 'panel.pane.PNG', 'object': url},
                },
            })
        with pytest.raises(ValueError, match="ChatMessage cannot fetch 'default_avatars' from a URL on the server"):
            View.from_spec({
                'type': 'panel',
                'spec': {'type': chat_type, 'object': 'hi', 'default_avatars': {'user': url}},
            })
        ok_svg = View.from_spec({
            'type': 'panel',
            'spec': {'type': chat_type, 'object': 'Hello chat', 'avatar': _SVG_STR},
        })
        assert ok_svg.object.avatar == _SVG_STR
    else:
        ok_url = View.from_spec({
            'type': 'panel',
            'spec': {'type': chat_type, 'object': 'Hello chat', 'avatar': url},
        })
        assert ok_url.object.avatar == url


def test_chat_feed_and_interface_refuse_local_paths_in_avatar_and_message_params(tmp_path):
    svg = tmp_path / 'secret.svg'
    svg.write_text(_SVG_STR)

    with pytest.raises(ValueError, match="ChatFeed cannot read 'message_params' from a file path"):
        View.from_spec({
            'type': 'panel',
            'spec': {'type': 'panel.chat.ChatFeed', 'message_params': {'avatar': str(svg)}},
        })
    with pytest.raises(ValueError, match="ChatFeed cannot read 'message_params' from a file path"):
        View.from_spec({
            'type': 'panel',
            'spec': {'type': 'panel.chat.ChatFeed', 'message_params': {'default_avatars': {'user': str(svg)}}},
        })
    with pytest.raises(ValueError, match="ChatFeed cannot fetch 'message_params' from a URL on the server"):
        View.from_spec({
            'type': 'panel',
            'spec': {'type': 'panel.chat.ChatFeed', 'message_params': {'embed': True}},
        })
    with pytest.raises(ValueError, match="ChatFeed cannot read 'message_params' from a file path"):
        View.from_spec({
            'type': 'panel',
            'spec': {'type': 'panel.chat.ChatFeed', 'message_params': {'object': str(svg)}},
        })
    with pytest.raises(ValueError, match="ChatFeed cannot read 'callback_avatar' from a file path"):
        View.from_spec({
            'type': 'panel',
            'spec': {'type': 'panel.chat.ChatFeed', 'callback_avatar': str(svg)},
        })
    # ChatFeed forwards unknown kwargs into message_params at init time.
    with pytest.raises(ValueError, match="ChatFeed cannot read 'avatar' from a file path"):
        View.from_spec({
            'type': 'panel',
            'spec': {'type': 'panel.chat.ChatFeed', 'avatar': str(svg)},
        })
    with pytest.raises(ValueError, match="ChatFeed cannot read 'default_avatars' from a file path"):
        View.from_spec({
            'type': 'panel',
            'spec': {'type': 'panel.chat.ChatFeed', 'default_avatars': {'user': str(svg)}},
        })
    with pytest.raises(ValueError, match="ChatFeed cannot fetch 'embed' from a URL on the server"):
        View.from_spec({
            'type': 'panel',
            'spec': {'type': 'panel.chat.ChatFeed', 'embed': True},
        })
    with pytest.raises(ValueError, match="ChatInterface cannot read 'avatar' from a file path"):
        View.from_spec({
            'type': 'panel',
            'spec': {'type': 'panel.chat.ChatInterface', 'avatar': str(svg)},
        })

    ok_feed = View.from_spec({
        'type': 'panel',
        'spec': {
            'type': 'panel.chat.ChatFeed',
            'callback_avatar': 'Bot',
            'message_params': {'avatar': 'https://example.com/a.png'},
        },
    })
    assert ok_feed.object.callback_avatar == 'Bot'


def test_panel_ui_chat_refuses_url_avatar_without_legacy_module(monkeypatch):
    chat = pn.ui.ChatMessage
    monkeypatch.delitem(sys.modules, 'panel_material_ui', raising=False)
    with pytest.raises(ValueError, match="ChatMessage cannot fetch 'avatar' from a URL on the server"):
        refuse_file_path('ChatMessage', 'avatar', chat.param.avatar, 'https://example.com/avatar.png', owner_type=chat)


def test_pmui_chat_feed_and_interface_refuse_url_avatars():
    pytest.importorskip('panel_material_ui')
    url = 'https://example.com/avatar.png'
    with pytest.raises(ValueError, match="ChatFeed cannot fetch 'callback_avatar' from a URL on the server"):
        View.from_spec({'type': 'panel', 'spec': {'type': 'panel_material_ui.ChatFeed', 'callback_avatar': url}})
    with pytest.raises(ValueError, match="ChatFeed cannot fetch 'avatar' from a URL on the server"):
        View.from_spec({'type': 'panel', 'spec': {'type': 'panel_material_ui.ChatFeed', 'avatar': url}})
    with pytest.raises(ValueError, match="ChatFeed cannot fetch 'default_avatars' from a URL on the server"):
        View.from_spec({
            'type': 'panel',
            'spec': {'type': 'panel_material_ui.ChatFeed', 'default_avatars': {'user': url}},
        })
    with pytest.raises(ValueError, match="ChatFeed cannot fetch 'message_params' from a URL on the server"):
        View.from_spec({
            'type': 'panel',
            'spec': {'type': 'panel_material_ui.ChatFeed', 'message_params': {'avatar': url}},
        })
    with pytest.raises(ValueError, match="ChatInterface cannot fetch 'avatar' from a URL on the server"):
        View.from_spec({'type': 'panel', 'spec': {'type': 'panel_material_ui.ChatInterface', 'avatar': url}})


def test_inline_svg_with_xml_prolog_and_data_uri_edge_cases():
    refuse_file_path('SVG', 'object', pn.pane.SVG.param['object'], _XML_SVG_STR, owner_type=pn.pane.SVG)
    refuse_file_path('Image', 'object', pn.pane.Image.param['object'], _XML_SVG_STR, owner_type=pn.pane.Image)
    refuse_file_path('Column', 'objects', pn.Column.param['objects'], [_XML_SVG_STR], owner_type=pn.Column)
    refuse_file_path(
        'ChatMessage', 'avatar', pn.chat.ChatMessage.param['avatar'], _XML_SVG_STR,
        owner_type=pn.chat.ChatMessage,
    )

    # Unclosed <?xml prolog or data:-prefixed file-like strings are still refused.
    for bad in ('<?xml version="1.0"<svg></svg>', 'data:image/png,secret.png'):
        with pytest.raises(ValueError, match="SVG cannot read 'object' from a file path"):
            refuse_file_path('SVG', 'object', pn.pane.SVG.param['object'], bad, owner_type=pn.pane.SVG)


def test_download_view_drops_unknown_spec_keys(tmp_path):
    pipeline = Pipeline(source=_InlineSource(), table='t')
    view = View.from_spec({'type': 'download', 'format': 'csv', 'sep': ';'}, pipeline=pipeline)
    assert view.kwargs == {}
    view.get_panel()

    explicit = View.from_spec(
        {'type': 'download', 'format': 'csv', 'kwargs': {'index': False}}, pipeline=pipeline,
    )
    assert explicit.kwargs == {'index': False}


@pytest.mark.parametrize('pname,make_value', [
    ('template', str),
    ('template', lambda path: "{{ self.__init__.__globals__.__builtins__.__import__('os').getpid() }}"),
    ('logo', str),
    ('logo', lambda path: {'default': 'https://example.com/logo.png', 'sm': str(path)}),
    ('favicon', str),
    ('meta', lambda path: {'type': 'panel_material_ui.template.base.Meta', 'icon': str(path)}),
    ('meta', lambda path: {'type': 'panel_material_ui.template.base.Meta', 'apple_touch_icon': str(path)}),
], ids=['template-path', 'template-jinja', 'logo', 'logo-breakpoint', 'favicon', 'meta-icon', 'meta-apple-touch-icon'])
def test_material_page_refuses_template_and_local_icons(tmp_path, pname, make_value):
    pytest.importorskip('panel_material_ui')
    secret = tmp_path / 'secret.png'
    secret.write_bytes(_PNG_BYTES)
    page = {'type': 'panel_material_ui.Page', pname: make_value(secret)}
    with pytest.raises(ValueError, match=f"Page cannot read '{pname}' from a file path"):
        View.from_spec({'type': 'panel', 'spec': page})
    with pytest.raises(ValueError, match=f"Page cannot read '{pname}' from a file path"):
        View.from_spec({'type': 'panel', 'spec': _column(page)})


def test_material_page_allows_url_icons_and_no_template():
    pytest.importorskip('panel_material_ui')
    view = View.from_spec({'type': 'panel', 'spec': {
        'type': 'panel_material_ui.Page',
        'title': 'Report',
        'logo': 'https://example.com/logo.png',
        'favicon': 'https://example.com/favicon.ico',
        'meta': {'type': 'panel_material_ui.template.base.Meta', 'icon': 'https://example.com/icon.png'},
    }})
    assert view.object.logo == 'https://example.com/logo.png'


@pytest.mark.parametrize('widget_type', ['panel.widgets.FileSelector', 'panel_material_ui.FileSelector'])
def test_file_selector_is_refused_in_panel_spec(tmp_path, widget_type):
    with pytest.raises(ValueError, match='spec components may not browse files on the server'):
        View.from_spec({'type': 'panel', 'spec': {'type': widget_type}})
    with pytest.raises(ValueError, match='spec components may not browse files on the server'):
        View.from_spec({'type': 'panel', 'spec': _column({'type': widget_type, 'directory': str(tmp_path)})})


@pytest.mark.parametrize('kind', ['FileSelector', 'panel_material_ui.FileSelector'])
def test_file_selector_is_refused_as_widget_variable(tmp_path, kind):
    with pytest.raises(ValueError, match="Widget variable 'files' cannot use FileSelector"):
        Variable.from_spec({'type': 'widget', 'name': 'files', 'kind': kind, 'directory': str(tmp_path)})
