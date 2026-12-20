import pandas as pd
import pytest

from lumen.sources.duckdb import DuckDBSource


def values(enum):
    # Dialects and pandas versions differ in returning NULL as None or NaN
    return {value if isinstance(value, str) else None for value in enum}


@pytest.fixture
def wide_source():
    source = DuckDBSource(uri=':memory:', ephemeral=True)
    df = pd.DataFrame({
        'many': [f'value {i}' for i in range(30)],
        'few': [None, *(['a', 'b', 'c'] * 9), 'a', 'b'],
        'n': range(30),
    })
    source._connection.from_df(df).to_view('wide')
    source.max_enum_values = 10
    return source


@pytest.mark.parametrize('batch', [True, False])
def test_schema_stats_skip_the_values_of_a_high_cardinality_column(wide_source, batch):
    sql_expr = wide_source.get_sql_expr('wide')
    executed = []
    execute = wide_source.execute
    wide_source.execute = lambda sql, *args, **kwargs: executed.append(sql) or execute(sql, *args, **kwargs)
    count, enums, minmax = wide_source._get_schema_stats(sql_expr, [], ['many', 'few'], ['n'], batch=batch)
    assert count == 30
    assert enums['many'] is None
    assert values(enums['few']) == {None, 'a', 'b', 'c'}
    assert minmax['n'] == (0, 29)
    if not batch:
        assert any('LIMIT 11' in sql for sql in executed)


def test_full_schema_lists_no_enum_for_a_high_cardinality_column(wide_source):
    schema = wide_source.get_schema('wide')
    assert schema['many'] == {'type': 'string'}
    assert values(schema['few']['enum']) == {None, 'a', 'b', 'c'}


def test_a_column_at_the_cap_keeps_its_enum(wide_source):
    wide_source.max_enum_values = 30
    for batch in (True, False):
        _, enums, _ = wide_source._get_schema_stats(
            wide_source.get_sql_expr('wide'), [], ['many'], [], batch=batch
        )
        assert len(enums['many']) == 30


def test_query_cache_drops_the_least_recently_used_result():
    source = DuckDBSource(uri=':memory:', ephemeral=True)
    source._connection.from_df(pd.DataFrame({'a': range(10)})).to_view('t')
    source.max_cached_queries = 3
    for value in range(3):
        source.get('t', a=value)
    first = source._get_key('t', a=0)
    # A hit keeps a result, so the oldest unread one goes first
    assert source._get_cache('t', a=0)[0] is not None
    source.get('t', a=3)
    assert len(source._cache) == 3
    assert first in source._cache
    assert source._get_key('t', a=1) not in source._cache
    assert source._get_cache('t', a=1)[0] is None
    assert list(source.get('t', a=1)['a']) == [1]


def test_schema_stats_query_collects_values_only_up_to_the_limit():
    from lumen.transforms.sql import SQLSchemaStats
    unlimited = SQLSchemaStats.apply_to('SELECT * FROM t', enum_columns=['A'])
    assert 'ARRAY_AGG(DISTINCT "A") AS "__enum_0"' in unlimited and '__distinct_0' not in unlimited
    limited = SQLSchemaStats.apply_to('SELECT * FROM t', enum_columns=['A'], enum_limit=5)
    assert 'COUNT(DISTINCT "A") AS "__distinct_0"' in limited
    assert 'CASE WHEN COUNT(DISTINCT "A") <= 5 THEN ARRAY_AGG(DISTINCT "A") END AS "__enum_0"' in limited
