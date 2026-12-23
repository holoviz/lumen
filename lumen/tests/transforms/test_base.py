import datetime as dt
import json
import os
import pathlib

from unittest.mock import patch

import numpy as np
import pandas as pd
import param  # type: ignore
import pytest
import yaml

from lumen.transforms.base import (
    Aggregate, Columns, Count, DropNA, Eval, Filter, Range, SetIndex, Sort,
    Sum, Transform, project_lnglat,
)


class CustomTransform(Transform):

    value = param.Selector()

    transform_type = 'test'


def test_resolve_module_type():
    assert Transform._get_type('lumen.transforms.base.Transform') is Transform


def test_transform_control_options(make_filesource):
    root = os.path.dirname(__file__)
    make_filesource(root)

    transform = Transform.from_spec({
        'type': 'test',
        'controls': [{
            'name': 'value',
            'options': ['A', 'B', 'C']
        }]
    })
    assert transform.param.value.objects == ['A', 'B', 'C']


def test_transform_control_options_by_reference(make_filesource):
    root = pathlib.Path(__file__).parent / '..' / 'sources'
    make_filesource(str(root))

    transform = Transform.from_spec({
        'type': 'test',
        'controls': [{
            'name': 'value',
            'options': '$original.test.C'
        }]
    })
    assert transform.param.value.objects == ['foo1', 'foo2', 'foo3', 'foo4', 'foo5']


def test_count_transform(mixed_df):
    count_df = Count.apply_to(mixed_df)

    pd.testing.assert_frame_equal(count_df, mixed_df.count().to_frame().T)


def test_sum_transform(mixed_df):
    df = mixed_df[['A']]

    sum_df = Sum.apply_to(df)

    pd.testing.assert_frame_equal(sum_df, df.sum().to_frame().T)


def test_eval_transform(mixed_df):
    df = mixed_df[['A']]

    eval_df = Eval.apply_to(df, expr='B = table.A * 2')

    df2 = df.copy()
    df2['B'] = df.A * 2

    pd.testing.assert_frame_equal(eval_df, df2)


def test_dropna_transform(mixed_df):
    mixed_df.loc[1, 'A'] = float('NaN')

    assert len(DropNA.apply_to(mixed_df)) == 4
    assert len(DropNA.apply_to(mixed_df, how='all')) == 5
    assert len(DropNA.apply_to(mixed_df, axis=1).columns) == 3
    assert len(DropNA.apply_to(mixed_df, axis=1, how='all').columns) == 4


def test_dropna_transform_with_thresh():
    df = pd.DataFrame({
        'a': [1.0, None, 3.0],
        'b': [1.0, 2.0, None],
    })

    result = DropNA.apply_to(df, thresh=2)

    pd.testing.assert_frame_equal(result, df.dropna(thresh=2))


def test_project_lnglat_default_params():
    """Regression test: latitude default was 'longitude' (copy-paste bug)."""
    transform = project_lnglat()
    assert transform.longitude == 'longitude'
    assert transform.latitude == 'latitude'


def test_filter_invalid_condition_warns(caplog):
    df = pd.DataFrame({'A': [1, 2]})

    result = Filter(conditions=[('A', {'unexpected': True})]).apply(df)

    pd.testing.assert_frame_equal(result, df)
    assert (
        "Condition {'unexpected': True} on 'A' column not understood. "
        "Filter query will not be applied."
    ) in caplog.text


@pytest.mark.parametrize(
    ("ranges", "expected"),
    [
        ([(None, 0), (None, None), (4, None)], [0, 4]),
        ([(None, None), (4, None)], [4]),
        ([(None, 1), (3, None)], [0, 1, 3, 4]),
        ([(None, None)], [0, 1, 2, 3, 4]),
    ],
    ids=["unbounded_in_middle", "unbounded_first", "half_open", "only_unbounded"],
)
def test_filter_range_list_with_open_bounds(ranges, expected):
    """A None bound leaves that side of a range open and (None, None) adds no range."""
    df = pd.DataFrame({'A': [0, 1, 2, 3, 4]})

    result = Filter.apply_to(df, conditions=[('A', ranges)])

    assert result['A'].tolist() == expected


def test_requires_columns_defaults_to_unknown():
    """The default has to be the safe answer, since a subclass may read anything."""
    assert Transform().requires_columns() is None
    assert DropNA().requires_columns() is None


def test_requires_columns_reports_declared_columns():
    assert Sort(by=['a', 'b']).requires_columns() == {'a', 'b'}
    assert Columns(columns=['a']).requires_columns() == {'a'}
    assert SetIndex(keys='a').requires_columns() == {'a'}
    assert SetIndex(keys=['a', 'b']).requires_columns() == {'a', 'b'}
    assert Aggregate(by=['a'], columns=['b']).requires_columns() == {'a', 'b'}


def test_requires_columns_is_unknown_for_open_ended_parameters():
    """A parameter that means "all the rest" has to report None, not a subset."""
    assert Aggregate(by=['a']).requires_columns() is None
    assert SetIndex().requires_columns() is None
    assert Sort().requires_columns() == set()


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (Range(1, 3), [1, 2, 3]),
        (Range(1, 3, closed="left"), [1, 2]),
        (Range(None, 2, closed="left"), [0, 1]),
        (Range(3, None, closed="left"), [3, 4]),
        (Range(None, None, closed="left"), [0, 1, 2, 3, 4]),
    ],
)
def test_filter_range_value(value, expected):
    df = pd.DataFrame({'A': [0, 1, 2, 3, 4]})

    assert Filter.apply_to(df, conditions=[('A', value)])['A'].tolist() == expected


def test_filter_range_value_on_dates_leaves_out_the_end_day():
    df = pd.DataFrame({'A': pd.date_range('2017-01-31', periods=4)})

    left = Filter.apply_to(df, conditions=[('A', Range(dt.date(2017, 2, 1), dt.date(2017, 2, 3), closed="left"))])
    both = Filter.apply_to(df, conditions=[('A', Range(dt.date(2017, 2, 1), dt.date(2017, 2, 3)))])

    assert left['A'].dt.day.tolist() == [1, 2]
    assert both['A'].dt.day.tolist() == [1, 2, 3]


def test_range_value_checks_closed():
    with pytest.raises(ValueError, match="must be one of 'both', 'left', 'right', 'neither'"):
        Range(1, 2, closed="middle")


def test_consecutive_left_closed_ranges_split_rows_without_overlap():
    df = pd.DataFrame({'A': [0.0, 0.5, 1.0, 1.5, 2.0]})
    first = Filter.apply_to(df, conditions=[('A', Range(0, 1, closed="left"))])
    second = Filter.apply_to(df, conditions=[('A', Range(1, 2, closed="left"))])
    assert first['A'].tolist() + second['A'].tolist() == [0.0, 0.5, 1.0, 1.5]


def test_filter_range_value_without_narwhals():
    column = pd.Series([0, 1, 2, 3])
    assert column[Filter._range_value_mask(column, Range(1, 3, closed="left"))].tolist() == [1, 2]
    assert column[Filter._range_value_mask(column, Range(None, 1, closed="left"))].tolist() == [0]
    assert column[Filter._range_value_mask(column, Range(2, None, closed="left"))].tolist() == [2, 3]
    assert column[Filter._range_value_mask(column, Range(1, 3, closed="neither"))].tolist() == [2]


@pytest.mark.parametrize("value", [
    Range(1, 3, closed="left"),
    Range(None, None, closed="neither"),
    Range(dt.date(2017, 1, 1), dt.date(2017, 1, 2), closed="right"),
    Range(dt.datetime(2017, 1, 1, 12, 30), None),
    Range(pd.Timestamp("2017-01-01 12:00", tz="UTC"), None, closed="neither"),
    Range(np.datetime64("2017-01-01T06:00"), np.float64(2.5)),
    Range("a", "c", closed="left"),
])
def test_range_spec_round_trips_through_yaml_and_json(value):
    spec = value.to_spec()
    assert Range.is_spec(spec)
    for text in (yaml.safe_dump(spec), json.dumps(spec)):
        restored = Range.from_spec(yaml.safe_load(text))
        assert restored.bounds(True) == value.bounds(True)
        assert restored.closed == value.closed


def test_filter_with_range_values_round_trips_through_a_spec():
    conditions = [("A", Range(1, 3, closed="left")), ("B", [Range(0, 1), Range(2, 3)]), ("C", "x")]
    spec = Filter(conditions=conditions).to_spec()
    for text in (yaml.safe_dump(spec), json.dumps(spec)):
        restored = Filter.from_spec(yaml.safe_load(text))
        assert [tuple(c) for c in restored.conditions] == conditions


@pytest.mark.parametrize("closed, expected", [
    ("both", [1, 2, 3]), ("left", [1, 2]), ("right", [2, 3]), ("neither", [2]),
])
def test_filter_range_value_closed(closed, expected):
    df = pd.DataFrame({'A': [0, 1, 2, 3, 4]})
    assert Filter.apply_to(df, conditions=[('A', Range(1, 3, closed=closed))])['A'].tolist() == expected


@pytest.mark.parametrize("closed, expected", [
    ("both", [1, 2]), ("left", [1]), ("right", [2]), ("neither", []),
])
def test_filter_range_value_date_bounds_stand_for_whole_days(closed, expected):
    df = pd.DataFrame({'A': pd.date_range('2017-01-31 12:00', periods=4)})
    value = Range(dt.date(2017, 2, 1), dt.date(2017, 2, 2), closed=closed)
    assert Filter.apply_to(df, conditions=[('A', value)])['A'].dt.day.tolist() == expected


def test_filter_list_of_range_values_keeps_rows_in_any():
    df = pd.DataFrame({'A': [0, 1, 2, 3, 4, 5]})
    value = [Range(0, 2, closed="left"), (4, 5)]
    assert Filter.apply_to(df, conditions=[('A', value)])['A'].tolist() == [0, 1, 4, 5]


@pytest.mark.parametrize("bound", [np.datetime64("NaT", "ns"), pd.NaT])
def test_filter_nat_range_bound_matches_nothing(bound):
    df = pd.DataFrame({'A': pd.date_range('2017-01-01', periods=3)})
    assert Filter.apply_to(df, conditions=[('A', Range(bound, None))]).empty
    assert Filter._range_value_mask(df['A'], Range(None, bound)).sum() == 0


def test_filter_naive_range_bounds_are_read_in_the_columns_timezone():
    df = pd.DataFrame({'A': pd.date_range('2017-01-01', periods=4, freq='h', tz='America/New_York')})
    value = Range(dt.datetime(2017, 1, 1, 1), dt.datetime(2017, 1, 1, 3), closed="left")
    assert Filter.apply_to(df, conditions=[('A', value)])['A'].dt.hour.tolist() == [1, 2]
    assert df['A'][Filter._range_value_mask(df['A'], value)].dt.hour.tolist() == [1, 2]


def test_range_spec_keeps_the_kind_of_each_bound():
    value = Range(dt.date(2017, 1, 1), dt.datetime(2017, 1, 3, 12), closed="neither")
    spec = value.to_spec()
    assert spec["type"] == {"start": "date", "end": "datetime"}
    for text in (yaml.safe_dump(spec), json.dumps(spec)):
        assert Range.from_spec(yaml.safe_load(text)) == value


def test_filter_list_mixing_a_range_and_a_tuple_round_trips_through_a_spec():
    df = pd.DataFrame({'A': [0, 1, 2, 3, 4, 5]})
    conditions = [('A', [Range(0, 2, closed="left"), (3, 4)])]
    spec = Filter(conditions=conditions).to_spec()
    for text in (yaml.safe_dump(spec), json.dumps(spec)):
        restored = Filter.from_spec(yaml.safe_load(text))
        assert restored.apply(df)['A'].tolist() == [0, 1, 3, 4]


def test_filter_list_mixing_ranges_with_values_is_not_applied():
    df = pd.DataFrame({'A': [0, 1, 2, 3]})
    assert Filter.apply_to(df, conditions=[('A', [Range(0, 1), 3])])['A'].tolist() == [0, 1, 2, 3]


def _day_frames():
    df = pd.DataFrame({
        "ts": pd.to_datetime(["2024-01-01 00:00", "2024-01-01 10:00", "2024-01-01 23:59:59.5",
                              "2024-01-02 00:00"], format="ISO8601"),
        "i": [0, 1, 2, 3],
    })
    yield "pandas", lambda: df.copy()
    yield "polars", lambda: pytest.importorskip("polars").from_pandas(df)


_DAY = dt.date(2024, 1, 1)


@pytest.mark.parametrize("make", [m for _, m in _day_frames()], ids=[n for n, _ in _day_frames()])
@pytest.mark.parametrize("value, expected", [
    (_DAY, [0, 1, 2]),
    ((_DAY, _DAY), [0, 1, 2]),
    (slice(_DAY, _DAY), [0, 1, 2]),
    ([_DAY], [0, 1, 2]),
    (Range(_DAY, _DAY), [0, 1, 2]),
    ((_DAY, None), [0, 1, 2, 3]),
    ((None, _DAY), [0, 1, 2]),
    ((_DAY, dt.datetime(2024, 1, 1, 12)), [0, 1]),          # a datetime bound is kept as it is
    ([_DAY, dt.datetime(2024, 1, 2)], [0, 1, 2, 3]),          # a datetime in the list matches exactly
    ([dt.date(2023, 12, 31), dt.date(2024, 1, 2)], [3]),
], ids=["date", "tuple", "slice", "list", "Range", "open-end", "open-start", "datetime-end",
        "list-with-datetime", "list-of-days"])
def test_filter_date_on_a_datetime_column_stands_for_its_whole_day(make, value, expected):
    out = Filter.apply_to(make(), conditions=[("ts", value)])
    assert list(out["i"]) == expected


def test_filter_date_whole_day_without_narwhals():
    df = next(_day_frames())[1]()
    with patch.object(Filter, "_apply_narwhals", side_effect=TypeError):
        for value in (_DAY, (_DAY, _DAY), slice(_DAY, _DAY), [_DAY]):
            assert list(Filter.apply_to(df, conditions=[("ts", value)])["i"]) == [0, 1, 2], value


def test_filter_date_whole_day_keeps_the_column_timezone():
    df = pd.DataFrame({"ts": pd.date_range("2024-01-01 22:00", periods=4, freq="h", tz="Asia/Kolkata")})
    out = Filter.apply_to(df, conditions=[("ts", _DAY)])
    assert out["ts"].dt.hour.tolist() == [22, 23]


def test_filter_date_on_a_date_column_is_unchanged():
    pl = pytest.importorskip("polars")
    df = pl.DataFrame({"d": [dt.date(2024, 1, 1), dt.date(2024, 1, 2)], "i": [0, 1]})
    for value in (_DAY, (_DAY, _DAY), [_DAY]):
        assert list(Filter.apply_to(df, conditions=[("d", value)])["i"]) == [0], value


def test_filter_slice_on_a_number_column_is_a_range():
    df = pd.DataFrame({"A": [0, 1, 2, 3, 4]})
    assert Filter.apply_to(df, conditions=[("A", slice(1, 3))])["A"].tolist() == [1, 2, 3]
