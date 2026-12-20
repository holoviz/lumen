"""Browser hints do not supply PDF evidence or offsets."""

import pytest

from lumen.documents.models import Version
from lumen.flowdash.doc_viewer_pane import selected_anchor
from lumen.tests.documents.test_index import page


@pytest.fixture
def report():
    return page(Version('doc', 'version', 'extraction', 'profile'), '28.4 then 28.4')


def test_match_the_second_identical_quote_by_its_position(report):
    detail = dict(page=1, text='28.4', quads=[[10, 1, 14, 1, 14, 2, 10, 2]])
    assert selected_anchor(report, detail) == report.resolve('28.4', start=10)


@pytest.mark.parametrize('change', [
    {'page': True}, {'page': 2}, {'text': 'not in this file'}, {'text': '28.4\u202e'},
    {'text': '8.4'}, {'text': ' '}, {'text': None}, {'quads': []}, {'quads': [None]},
    {'quads': [[0, 1, 14, 1, 14, 2, 0, 2]]},  # Both copies.
    {'quads': [[0, 5, 4, 5, 4, 6, 0, 6]]},  # Neither copy.
    {'quads': [[0, 1, 4, 1, 4, 2, 0, float('nan')]]},
    {'quads': [[10, 1, 14, 1, 14, 2, 10, 2], [40, 1, 44, 1, 44, 2, 40, 2]]},
])
def test_refuse_tampered_ambiguous_or_partial_number_selections(report, change):
    detail = dict(page=1, text='28.4', quads=[[10, 1, 14, 1, 14, 2, 10, 2]])
    assert selected_anchor(report, detail | change) is None
