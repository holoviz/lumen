import panel as pn
import pytest

from panel.util import edit_readonly
from panel.widgets import RangeSlider

from lumen.filters.base import Filter
from lumen.state import Config, state


def test_resolve_module_type():
    assert Filter._get_type('lumen.filters.base.Filter') is Filter


@pytest.mark.parametrize('app_sync, filter_sync, expected_city, expected_url', [
    (True, True, 'Paris', 'Rome'),
    (False, True, 'Berlin', 'Paris'),
    (True, False, 'Berlin', 'Paris'),
])
def test_widget_filter_sync_with_url(document, app_sync, filter_sync, expected_city, expected_url):
    state.config = Config(sync_with_url=app_sync)
    location = pn.state.location
    location.search = '?city=Paris'

    wfilter = Filter.from_spec(
        {'type': 'widget', 'field': 'city', 'default': 'Berlin', 'sync_with_url': filter_sync},
        {'example': {'city': {'type': 'string'}}}
    )
    assert wfilter.value == expected_city

    wfilter.panel.value = 'Rome'
    assert location.query_params['city'] == expected_url


def test_widget_filter_link_unthrottled():
    wfilter = Filter.from_spec(
        {'type': 'widget', 'field': 'test', 'throttled': False},
        {'example': {
            'test': {
                'type': 'integer',
                'inclusiveMinimum': 0,
                'inclusiveMaximum': 2
            }
        }}
    )
    widget = wfilter.panel

    assert wfilter.query is None
    assert widget.value == (0, 2)

    widget.value = (1, 2)

    assert wfilter.value == (1, 2)

    wfilter.value = (2, 2)

    assert widget.value == (2, 2)

    widget.visible = False

    assert wfilter.visible == False

    widget.disabled = False

    assert widget.disabled == False


def test_widget_filter_link_throttled():
    wfilter = Filter.from_spec(
        {'type': 'widget', 'field': 'test'},
        {'example': {
            'test': {
                'type': 'integer',
                'inclusiveMinimum': 0,
                'inclusiveMaximum': 2
            }
        }}
    )
    widget = wfilter.panel

    assert wfilter.query is None
    assert widget.value == (0, 2)

    with edit_readonly(widget):
        widget.value_throttled = (1, 2)

    assert wfilter.value == (1, 2)

    wfilter.value = (2, 2)

    assert widget.value == (2, 2)


def test_widget_filter_explicit_widget():
    wfilter = Filter.from_spec(
        {'type': 'widget', 'field': 'test', 'widget': 'panel.widgets.RangeSlider'},
        {'example': {
            'test': {
                'type': 'integer',
                'inclusiveMinimum': 1,
                'inclusiveMaximum': 3
            }
        }}
    )
    assert isinstance(wfilter.widget, RangeSlider)
    assert wfilter.widget.start == 1
    assert wfilter.widget.end == 3
    assert wfilter.query is None


def test_widget_filter_explicit_widget_to_spec():
    wfilter = Filter.from_spec(
        {'type': 'widget', 'field': 'test', 'widget': 'panel.widgets.RangeSlider'},
        {'example': {
            'test': {
                'type': 'integer',
                'inclusiveMinimum': 1,
                'inclusiveMaximum': 3
            }
        }}
    )
    assert wfilter.to_spec() == {'type': 'widget', 'field': 'test', 'widget': 'panel.widgets.slider.RangeSlider'}
