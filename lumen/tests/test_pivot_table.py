import pandas as pd
import pytest

from lumen.transforms.base import PivotTable


@pytest.mark.parametrize(
    ('params', 'values', 'columns'),
    [
        ({'values': ['sales']}, 'sales', None),
        ({'columns': ['quarter']}, None, 'quarter'),
        ({'values': ['sales'], 'columns': ['quarter']}, 'sales', 'quarter'),
    ],
    ids=['no-column-grouping', 'all-value-columns', 'explicit-values-and-columns'],
)
def test_pivot_table_optional_selectors(params, values, columns):
    table = pd.DataFrame({
        'store': ['A', 'A', 'B', 'B'],
        'quarter': [1, 2, 1, 2],
        'sales': [4, 8, 16, 32],
    })
    expected = pd.pivot_table(table, index=['store'], values=values, columns=columns)

    result = PivotTable(index=['store'], **params).apply(table)

    pd.testing.assert_frame_equal(result, expected)
