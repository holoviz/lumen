import asyncio
import datetime as dt
import os
import threading
import weakref

from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from lumen.sources.base import (
    FileSource, InMemorySource, JoinedSource, Source, cached,
)
from lumen.tests.utils import makeMixedDataFrame
from lumen.transforms.sql import SQLLimit


def assert_df_equal(df1, df2):
    pd.testing.assert_frame_equal(df1, df2, check_dtype=False)

@pytest.fixture
def source(make_filesource):
    root = os.path.dirname(__file__)
    return make_filesource(root)

@pytest.fixture
def expected_df(mixed_df, column_value_type):
    df = mixed_df
    column, value, type = column_value_type

    if type == 'single_value':
        return df[df[column] == value]

    elif type == 'range':
        begin, end = value
        return df[(df[column] >= begin) & (df[column] <= end)]

    elif type == 'range_list':
        conditions = False
        for range in value:
            begin, end = range
            conditions |= ((df[column] >= begin) & (df[column] <= end))
        return df[conditions]

    elif type == 'list':
        return df[df[column].isin(value)]

    elif type == 'date':
        return df[df[column] == pd.to_datetime(value)]

    elif type == 'date_range':
        begin, end = value
        return df[(df[column] >= pd.to_datetime(begin)) & (df[column] <= pd.to_datetime(end))]

    return df


def test_source_resolve_module_type():
    assert Source._get_type('lumen.sources.base.Source') is Source


@pytest.mark.parametrize('cache_per_query', [True, False])
@pytest.mark.parametrize('region, expected', [('East', [101, 103]), ('North', [])])
def test_joined_source_filters_joined_rows(cache_per_query, region, expected):
    orders = pd.DataFrame({'order': [101, 102, 103], 'buyer': [1, 2, 1]})
    customers = pd.DataFrame({'id': [1, 2], 'region': ['East', 'West']})
    source = JoinedSource(
        cache_per_query=cache_per_query,
        sources={'shop': InMemorySource(tables={'orders': orders, 'customers': customers})},
        tables={'sales': [
            {'source': 'shop', 'table': 'orders', 'index': 'buyer'},
            {'source': 'shop', 'table': 'customers', 'index': 'id'},
        ]},
    )

    sales = source.get('sales', region=region)
    assert sorted(sales['order']) == expected


@pytest.mark.parametrize("filter_col_A", [314, (13, 314), ['A', 314, 'def']])
@pytest.mark.parametrize("filter_col_B", [(3, 15.9)])
@pytest.mark.parametrize("filter_col_C", [[1, 'A', 'def']])
@pytest.mark.parametrize("sql_transforms", [(None, None), (SQLLimit(limit=100), SQLLimit(limit=100))])
def test_file_source_table_cache_key(source, filter_col_A, filter_col_B, filter_col_C, sql_transforms):
    t1, t2 = sql_transforms
    kwargs1 = {}
    kwargs2 = {}
    if t1 is not None:
        kwargs1['sql_transforms'] = [t1]
    if t2 is not None:
        kwargs2['sql_transforms'] = [t2]
    key1 = source._get_key('test', A=filter_col_A, B=filter_col_B, C=filter_col_C, **kwargs1)
    key2 = source._get_key('test', A=filter_col_A, B=filter_col_B, C=filter_col_C, **kwargs2)
    assert key1 == key2


@pytest.mark.parametrize(
    "column_value_type", [
        ('A', 1, 'single_value'),
        ('A', (1, 3), 'range'),
        ('A', (1, 2), 'range'),
        ('A', [(0, 1), (3, 4)], 'range_list'),
        ('C', 'foo2', 'single_value'),
        ('C', ['foo1', 'foo3'], 'list'),
        ('D', dt.datetime(2009, 1, 2), 'single_value'),
        ('D', (dt.datetime(2009, 1, 2), dt.datetime(2009, 1, 5)), 'range'),
        ('D', [dt.datetime(2009, 1, 2), dt.datetime(2009, 1, 5)], 'list'),
        ('D', dt.datetime(2009, 1, 2), 'date'),
        ('D', (dt.date(2009, 1, 2), dt.date(2009, 1, 5)), 'date_range'),
    ]
)
@pytest.mark.parametrize("dask", [True, False])
def test_file_source_filter(source, column_value_type, dask, expected_df):
    column, value, _ = column_value_type
    kwargs = {column: value, '__dask': dask}
    filtered = source.get('test', **kwargs)
    assert_df_equal(filtered, expected_df)


@pytest.mark.parametrize(
    "column_value_type", [
        ('A', 1, 'single_value'),
        ('A', (1, 3), 'range'),
        ('A', (1, 2), 'range'),
        ('A', [(0, 1), (3, 4)], 'range_list'),
        ('C', 'foo2', 'single_value'),
        ('C', ['foo1', 'foo3'], 'list'),
        ('D', dt.datetime(2009, 1, 2), 'single_value'),
        ('D', (dt.datetime(2009, 1, 2), dt.datetime(2009, 1, 5)), 'range'),
        ('D', [dt.datetime(2009, 1, 2), dt.datetime(2009, 1, 5)], 'list'),
        ('D', dt.datetime(2009, 1, 2), 'date'),
        ('D', (dt.date(2009, 1, 2), dt.date(2009, 1, 5)), 'date_range'),
    ]
)
@pytest.mark.parametrize("dask", [True, False])
def test_file_source_get_query_cache(source, column_value_type, dask, expected_df):
    column, value, _ = column_value_type
    kwargs = {column: value}
    source.get('test', __dask=dask, **kwargs)
    cache_key = source._get_key('test', **kwargs)
    assert cache_key in source._cache
    cached_df = source._cache[cache_key]
    if dask:
        cached_df = cached_df.compute()
    assert_df_equal(cached_df, expected_df)
    cache_key = source._get_key('test', **kwargs)
    assert cache_key in source._cache


@pytest.mark.parametrize(
    "column_value_type", [
        ('A', 1, 'single_value'),
        ('A', [(0, 1), (3, 4)], 'range_list'),
        ('C', ['foo1', 'foo3'], 'list'),
        ('D', (dt.datetime(2009, 1, 2), dt.datetime(2009, 1, 5)), 'range'),
        ('D', dt.datetime(2009, 1, 2), 'date'),
    ]
)
@pytest.mark.parametrize("dask", [True, False])
def test_file_source_clear_cache(source, column_value_type, dask):
    column, value, _ = column_value_type
    kwargs = {column: value}
    source.get('test', __dask=dask, **kwargs)
    cache_key = source._get_key('test', **kwargs)
    assert cache_key in source._cache
    source.clear_cache()
    assert len(source._cache) == 0


def test_file_source_get_query_cache_to_file(make_filesource, cachedir):
    root = os.path.dirname(__file__)
    source = make_filesource(root, cache_dir=cachedir)
    source.get('test', A=(1, 2))

    cache_path, = Path(cachedir).glob('*.parq')
    df = pd.read_parquet(cache_path)
    assert_df_equal(
        df,
        makeMixedDataFrame().iloc[1:3]
    )


@pytest.mark.parametrize('query', [{}, {'id': 1}])
def test_shared_cache_separates_relative_files_and_clears_only_its_own(tmp_path, query):
    cache = tmp_path / 'cache'
    cache.mkdir()
    sources = []
    for value in ('first', 'second'):
        root = tmp_path / value
        root.mkdir()
        (root / 'data.csv').write_text(f'id,value\n1,{value}\n2,other\n')
        source = FileSource(
            name='same', tables={'t': 'data.csv'}, root=root, cache_dir=str(cache), use_dask=False
        )
        assert source.get('t', **query)['value'].iloc[0] == value
        source.get_schema('t')
        sources.append(source)

    first, second = sources
    first.clear_cache()
    second._cache.clear()
    second._schema_cache.clear()
    with patch.object(second, '_load_table', side_effect=AssertionError('evicted peer')):
        assert second.get('t', **query)['value'].iloc[0] == 'second'
        with patch.object(second, 'get', side_effect=AssertionError('evicted peer schema')):
            assert second.get_schema('t')
    with patch.object(first, '_load_table', wraps=first._load_table) as load:
        first.get('t', **query)
        load.assert_called_once()


@pytest.mark.parametrize('dask', [False, True])
def test_selecting_a_warm_cache_reuses_the_query(tmp_path, dask):
    if dask:
        pytest.importorskip('dask.dataframe')
    (tmp_path / 'data.csv').write_text('id\n1\n2\n')
    params = dict(root=tmp_path, tables={'t': 'data.csv'}, use_dask=dask, dask=dask)
    first = FileSource(**params, cache_dir='cache')
    cold = first.get('t', id=1)
    first.get('t', id=2)
    reopened = FileSource(**params)
    reopened.cache_dir = 'cache'
    with patch.object(reopened, '_load_table', side_effect=AssertionError('unexpected load')):
        for value in (1, 2):
            rows = reopened.get('t', id=value)
            assert type(rows) is type(cold)
            if dask:
                rows = rows.compute()
            assert rows['id'].tolist() == [value]
    reopened.clear_cache()
    assert not list((tmp_path / 'cache').iterdir())


@pytest.mark.parametrize('backend', ['duckdb', 'sqlite', 'memory'])
def test_instance_caches_never_write_to_disk(tmp_path, backend):
    """Closing a session or changing its tables must not strand cache files."""
    for value in (1, 2):
        with ExitStack() as stack:
            if backend == 'duckdb':
                duckdb = pytest.importorskip('lumen.sources.duckdb')
                source = duckdb.DuckDBSource(uri=':memory:')
                stack.callback(source.close)
            elif backend == 'sqlite':
                # lumen.sources.sqlalchemy raises a plain ImportError, which importorskip does not catch.
                pytest.importorskip('sqlalchemy')
                sqlalchemy = pytest.importorskip('lumen.sources.sqlalchemy')
                source = sqlalchemy.SQLAlchemySource(url='sqlite:///:memory:')
                stack.callback(source.close)
            else:
                source = InMemorySource()
            source.cache_dir = str(tmp_path)
            rows = pd.DataFrame({'id': [value]})
            source._set_cache(rows, 't')
            source._set_schema_cache({'t': {}})
            source._set_metadata_cache({'t': {}})
            assert source._get_cache('t')[0] is rows
            assert not list(tmp_path.iterdir())
            source.tables = {'other': 'SELECT 1'}
            source.clear_cache()
    assert not list(tmp_path.iterdir())


def test_row_cache_ignores_unscoped_files(tmp_path):
    old = tmp_path / 't.parq'
    pd.DataFrame({'id': [0]}).to_parquet(old)
    (tmp_path / 'data.csv').write_text('id\n1\n')
    source = FileSource(root=tmp_path, cache_dir='.', tables={'t': 'data.csv'}, use_dask=False)
    assert source.get('t')['id'].tolist() == [1]
    source.clear_cache()
    assert old.is_file()
    assert (tmp_path / 'data.csv').is_file()


def test_cache_data_off_bypasses_warm_disk_cache(tmp_path):
    path = tmp_path / 'data.csv'
    params = dict(root=tmp_path, cache_dir='cache', tables={'t': 'data.csv'}, use_dask=False)
    path.write_text('id\n1\n')
    assert FileSource(**params).get('t')['id'].tolist() == [1]
    uncached = FileSource(**params, cache_data=False)
    for value in (2, 3):
        path.write_text(f'id\n{value}\n')
        assert uncached.get('t')['id'].tolist() == [value]
    assert FileSource(**params).get('t')['id'].tolist() == [1]


def test_file_source_get_tables(source):
    tables = source.get_tables()
    assert tables == ['test']


def test_extension_of_comlicated_url(source):
    url = "https://api.tfl.gov.uk/Occupancy/BikePoints/@{stations.stations.id}?app_key=random_numbers"
    source.tables["test"] = url
    assert source._named_files["test"][1] is None


def test_cached_reuses_per_table_lock(source):
    """Test that the cached decorator reuses the same per-table lock.

    Regression test: the per-table lock lookup in cached() previously
    checked `if table in locks` (the WeakKeyDictionary keyed by Source
    instances) instead of `if table in locks[self]` (the per-source dict).
    Since a string key can never exist in a WeakKeyDictionary, this caused
    a new RLock to be created on every call, defeating per-table locking.
    """
    locks = weakref.WeakKeyDictionary()

    def mock_get(self, table, **query):
        return pd.DataFrame({'A': [1]})

    wrapped = cached(mock_get, locks=locks)

    # First call — creates the per-source dict and per-table lock
    source.clear_cache()
    wrapped(source, 'test')

    assert source in locks
    assert 'test' in locks[source]
    lock_first = locks[source]['test']
    assert isinstance(lock_first, type(threading.RLock()))

    # Second call — should reuse the same lock, not create a new one
    source.clear_cache()
    wrapped(source, 'test')

    lock_second = locks[source]['test']
    assert lock_first is lock_second, (
        "Per-table lock was not reused; a new lock was created on each call"
    )


# Async tests for base source methods
@pytest.mark.asyncio
async def test_source_get_async_default_implementation(source):
    """Test that the default get_async implementation works using asyncio.to_thread"""
    # Test basic async functionality
    result = await source.get_async('test')
    expected = source.get('test')
    assert_df_equal(result, expected)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "column_value_type", [
        ('A', 1, 'single_value'),
        ('A', (1, 3), 'range'),
        ('C', 'foo2', 'single_value'),
        ('C', ['foo1', 'foo3'], 'list'),
        ('D', dt.datetime(2009, 1, 2), 'single_value'),
    ]
)
async def test_source_get_async_with_filters(source, column_value_type, expected_df):
    """Test that get_async works with various filters"""
    column, value, _ = column_value_type
    kwargs = {column: value}

    # Test async version
    result_async = await source.get_async('test', **kwargs)

    # Compare with sync version
    result_sync = source.get('test', **kwargs)

    assert_df_equal(result_async, result_sync)


@pytest.mark.asyncio
async def test_source_get_async_multiple_concurrent_calls(source):
    """Test that multiple concurrent async calls work correctly"""
    # Make multiple concurrent async calls
    tasks = [
        source.get_async('test', A=1),
        source.get_async('test', A=2),
        source.get_async('test', C='foo1'),
    ]

    results = await asyncio.gather(*tasks)

    # Compare with sync versions
    expected_results = [
        source.get('test', A=1),
        source.get('test', A=2),
        source.get('test', C='foo1'),
    ]

    for result, expected in zip(results, expected_results, strict=False):
        assert_df_equal(result, expected)


# Test BaseSQLSource async methods
@pytest.mark.asyncio
async def test_base_sql_source_execute_async():
    """Test BaseSQLSource execute_async method using a mock implementation"""
    from lumen.sources.base import BaseSQLSource

    class MockSQLSource(BaseSQLSource):
        """Mock SQL source for testing async functionality"""

        def __init__(self):
            self.tables = {'test_table': 'test_table'}
            self._cache = {}

        def execute(self, sql_query, *args, **kwargs):
            # Mock execute that returns a simple DataFrame
            return pd.DataFrame({
                'id': [1, 2, 3],
                'name': ['Alice', 'Bob', 'Charlie'],
                'value': [10, 20, 30]
            })

        def get_tables(self):
            return list(self.tables.keys())

        def get_sql_expr(self, table):
            return f"SELECT * FROM {table}"

    # Create mock source and test execute_async
    mock_source = MockSQLSource()

    # Test that execute_async returns the same result as execute
    sql_query = "SELECT * FROM test_table"
    result_async = await mock_source.execute_async(sql_query)
    result_sync = mock_source.execute(sql_query)

    assert_df_equal(result_async, result_sync)


@pytest.mark.asyncio
async def test_base_sql_source_get_async():
    """Test BaseSQLSource get_async method using a mock implementation"""
    from lumen.sources.base import BaseSQLSource

    class MockSQLSource(BaseSQLSource):
        """Mock SQL source for testing async functionality"""

        def __init__(self):
            self.tables = {'test_table': 'test_table'}
            self._cache = {}

        def execute(self, sql_query, *args, **kwargs):
            # Mock execute that filters based on the SQL query
            df = pd.DataFrame({
                'id': [1, 2, 3, 4, 5],
                'name': ['Alice', 'Bob', 'Charlie', 'David', 'Eve'],
                'category': ['A', 'B', 'A', 'C', 'B']
            })

            # Simple mock filtering based on SQL content
            if 'WHERE' in sql_query.upper():
                if "category = 'A'" in sql_query:
                    return df[df['category'] == 'A']
                elif "id = 1" in sql_query:
                    return df[df['id'] == 1]
            return df

        def get_tables(self):
            return list(self.tables.keys())

        def get_sql_expr(self, table):
            return f"SELECT * FROM {table}"

    # Create mock source and test get_async
    mock_source = MockSQLSource()

    # Test basic get_async (no filters)
    result_async = await mock_source.get_async('test_table')
    expected = mock_source.execute("SELECT * FROM test_table")
    assert_df_equal(result_async, expected)

    # Test get_async with conditions (this will test SQL filter application)
    result_async_filtered = await mock_source.get_async('test_table', category='A')
    # The base implementation should build and execute a filtered query
    assert len(result_async_filtered) <= len(expected)  # Should be filtered


def test_fetch_default_delegates_to_execute():
    """A subclass that only implements execute keeps working through fetch.

    The signature here is the one an out-of-tree subclass is likely to have:
    no params argument at all. fetch has to pass params in a way that such a
    subclass swallows rather than rejects.
    """
    from lumen.sources.base import BaseSQLSource

    class MockSQLSource(BaseSQLSource):

        def __init__(self, **params):
            super().__init__(**params)
            self.tables = {'test_table': 'test_table'}

        def execute(self, sql_query, *args, **kwargs):
            return pd.DataFrame({'id': [1, 2, 3]})

        def get_tables(self):
            return list(self.tables)

        def get_sql_expr(self, table):
            return f"SELECT * FROM {table}"

    source = MockSQLSource()
    assert source.dataframe_backend is None
    fetched = source.fetch("SELECT * FROM test_table")
    assert isinstance(fetched, pd.DataFrame)
    assert_df_equal(fetched, source.execute("SELECT * FROM test_table"))


def test_set_schema_cache_respects_cache_schema_flag(make_filesource):
    """Test that _set_schema_cache checks cache_schema, not cache_metadata.

    Regression test: _set_schema_cache previously checked self.cache_metadata
    instead of self.cache_schema, so setting cache_schema=False had no effect
    and setting cache_schema=True with cache_metadata=False would skip caching.
    """
    root = os.path.dirname(__file__)

    schema = {'test': {'A': {'type': 'integer'}}}

    # cache_schema=False should NOT cache schema
    src = make_filesource(root, cache_schema=False, cache_metadata=True)
    src._set_schema_cache(schema)
    assert src._schema_cache == {}, (
        "_set_schema_cache should not cache when cache_schema=False"
    )

    # cache_schema=True should cache schema
    src2 = make_filesource(root, cache_schema=True, cache_metadata=False)
    src2._set_schema_cache(schema)
    assert src2._schema_cache == schema, (
        "_set_schema_cache should cache when cache_schema=True"
    )


def test_joined_source_matches_each_table_on_its_own_key():
    customers = pd.DataFrame({'id': [1, 2, 3], 'name': ['Ada', 'Ben', 'Cam']})
    orders = pd.DataFrame({'customer_id': [2, 1, 2], 'item': ['pen', 'book', 'ink']})
    regions = pd.DataFrame({'customer': [3, 2, 1], 'region': ['east', 'west', 'north']})
    source = JoinedSource(
        sources={
            'shop': InMemorySource(tables={'customers': customers, 'orders': orders}),
            'directory': InMemorySource(tables={'regions': regions}),
        },
        tables={'purchases': [
            {'source': 'shop', 'table': 'customers', 'index': 'id'},
            {'source': 'shop', 'table': 'orders', 'index': 'customer_id'},
            {'source': 'directory', 'table': 'regions', 'index': 'customer'},
        ]},
    )

    rows = source.get('purchases').sort_values(['name', 'item'])
    expected = pd.DataFrame({
        'name': ['Ada', 'Ben', 'Ben', 'Cam'],
        'item': ['book', 'ink', 'pen', None],
        'region': ['north', 'west', 'west', 'east'],
    })
    pd.testing.assert_frame_equal(rows[expected.columns].reset_index(drop=True), expected)
