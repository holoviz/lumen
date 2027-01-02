import asyncio
import datetime as dt
import json
import os
import re
import tempfile
import threading
import time

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import yaml

from lumen.pipeline import Pipeline
from lumen.tests.utils import Polygon, gpd
from lumen.transforms.sql import SQLGroupBy

try:
    import duckdb

    from lumen.sources.base import JoinedSource, QueryTimeoutError
    from lumen.sources.duckdb import DuckDBSource
    pytestmark = pytest.mark.xdist_group("duckdb")
except ImportError:
    pytestmark = pytest.mark.skip(reason="Duckdb is not installed")


@pytest.fixture
def duckdb_file_source():
    """
    Create a temporary DuckDB database file with a test table.

    Yields the DuckDBSource and cleans up after the test.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / 'test.duckdb'
        conn = duckdb.connect(str(db_path))
        conn.execute('CREATE TABLE test (id INTEGER, name VARCHAR)')
        conn.execute("INSERT INTO test VALUES (1, 'Alice'), (2, 'Bob'), (3, 'Charlie')")
        conn.close()

        source = DuckDBSource(
            uri=str(db_path),
            tables=['test'],
        )
        yield source
        source.close()

@pytest.fixture
def duckdb_source():
    root = os.path.dirname(__file__)
    duckdb_source = DuckDBSource(
        initializers=[
            "INSTALL sqlite;",
            "LOAD sqlite;",
            f"SET home_directory='{root}';"
        ],
        root=root,
        sql_expr="SELECT A, B, C, D::TIMESTAMP_NS AS D FROM {table}",
        tables={
            'test_sql': f"sqlite_scan('{root + '/test.db'}', 'mixed')",
            'test_sql_with_none': f"sqlite_scan('{root + '/test.db'}', 'mixed_none')",
        }
    )
    return duckdb_source


@pytest.fixture
def duckdb_memory_source(mixed_df):
    source = DuckDBSource(uri=':memory:', ephemeral=True)
    # Convert pyarrow string dtype to object for DuckDB compatibility if necessary
    df = mixed_df.copy()
    for col in df.select_dtypes(include=['string']).columns:
        df[col] = df[col].astype(object)
    source._connection.from_df(df).to_view('mixed')
    return source


def test_duckdb_resolve_module_type():
    assert DuckDBSource._get_type('lumen.sources.duckdb.DuckDBSource') is DuckDBSource
    assert DuckDBSource.source_type == 'duckdb'


def test_duckdb_initializer_loads_extension_after_windows_install_lock(monkeypatch):
    class MockCursor:
        def __init__(self):
            self.calls = []

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def execute(self, sql):
            self.calls.append(sql)
            if sql == "INSTALL httpfs;":
                raise duckdb.IOException("IO Error: Could not move file: Access is denied.")

    class MockConnection:
        def __init__(self):
            self.cursor_instance = MockCursor()

        def cursor(self):
            return self.cursor_instance

    connection = MockConnection()
    monkeypatch.setattr("lumen.sources.duckdb.sys.platform", "win32")

    with patch("lumen.sources.duckdb.duckdb.connect", return_value=connection):
        DuckDBSource(uri=":memory:", tables={}, initializers=["INSTALL httpfs;", "LOAD httpfs;"])

    assert connection.cursor_instance.calls == [
        "INSTALL httpfs;",
        "LOAD httpfs;",
        "LOAD httpfs;",
    ]


@pytest.mark.parametrize("install, load", [
    ("INSTALL h3 FROM community;", "LOAD h3;"),
    ('INSTALL "h3" FROM community;', 'LOAD "h3";'),
])
def test_duckdb_initializer_loads_community_extension_after_windows_install_lock(monkeypatch, install, load):
    class MockCursor:
        def __init__(self):
            self.calls = []

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def execute(self, sql):
            self.calls.append(sql)
            if sql == install:
                raise duckdb.IOException("IO Error: Could not move file: Access is denied.")

    class MockConnection:
        def __init__(self):
            self.cursor_instance = MockCursor()

        def cursor(self):
            return self.cursor_instance

    connection = MockConnection()
    monkeypatch.setattr("lumen.sources.duckdb.sys.platform", "win32")

    with patch("lumen.sources.duckdb.duckdb.connect", return_value=connection):
        DuckDBSource(uri=":memory:", tables={}, initializers=[install, load])

    assert connection.cursor_instance.calls == [install, "LOAD h3;", load]


def test_duckdb_load_core_extension():
    source = DuckDBSource(uri=":memory:", tables={})
    source.load_extension("json")
    assert source.initializers == ['INSTALL "json";', 'LOAD "json";']
    assert source.execute("SELECT json_extract('{\"a\": 1}', '$.a') AS a").iloc[0, 0] == "1"


@pytest.mark.parametrize("name", ["postgres", "sqlite3", "S3"])
def test_duckdb_load_extension_alias_is_core(name):
    source = DuckDBSource(uri=":memory:", tables={})
    assert source._is_core_extension(name)


def test_duckdb_load_community_extension_installs_from_community():
    source = DuckDBSource(uri=":memory:", tables={})
    with patch.object(DuckDBSource, "_run_initializer") as run:
        source.load_extension("h3")
    assert [c.args[0] for c in run.call_args_list] == ['INSTALL "h3" FROM community;', 'LOAD "h3";']
    assert source.initializers == ['INSTALL "h3" FROM community;', 'LOAD "h3";']


def test_duckdb_load_extension_twice_is_a_noop():
    source = DuckDBSource(uri=":memory:", tables={})
    source.load_extension("json")
    with patch.object(DuckDBSource, "_run_initializer") as run:
        source.load_extension("json")
    run.assert_not_called()
    assert source.initializers == ['INSTALL "json";', 'LOAD "json";']


@pytest.mark.parametrize("name", ["h3; DROP TABLE t", "", "1abc", "h3 FROM community", 'h3"', "h-3", None])
def test_duckdb_load_extension_rejects_invalid_name(name):
    source = DuckDBSource(uri=":memory:", tables={})
    with patch.object(DuckDBSource, "_run_initializer") as run:
        with pytest.raises(ValueError, match="is not a DuckDB extension name"):
            source.load_extension(name)
    run.assert_not_called()
    assert source.initializers == []


def test_duckdb_load_extension_skips_one_an_initializer_loads():
    source = DuckDBSource(uri=":memory:", tables={}, initializers=["INSTALL json;", "LOAD json;"])
    with patch.object(DuckDBSource, "_run_initializer") as run:
        source.load_extension("JSON")
    run.assert_not_called()
    assert source.initializers == ["INSTALL json;", "LOAD json;"]


@pytest.mark.parametrize("name", ["json", "h3"])
def test_duckdb_load_extension_after_lock_down_raises(tmp_path, name):
    source = DuckDBSource(uri=":memory:", tables={})
    source.lock_down([tmp_path])
    with patch.object(DuckDBSource, "_run_initializer") as run:
        with pytest.raises(RuntimeError, match="locked down. Load extensions before lock_down"):
            source.load_extension(name)
    run.assert_not_called()
    assert source.initializers == []
    settings = source.execute(
        "SELECT current_setting('allow_community_extensions') AS community, "
        "current_setting('allow_unsigned_extensions') AS unsigned, "
        "current_setting('enable_external_access') AS external, "
        "current_setting('lock_configuration') AS locked"
    ).iloc[0].tolist()
    assert settings == [False, False, False, True]


def test_duckdb_load_extension_on_a_derived_source_after_lock_down_raises(tmp_path, duckdb_source):
    table = duckdb_source.get_tables()[0]
    derived = duckdb_source.create_sql_expr_source({"derived": f"SELECT * FROM {table}"})
    duckdb_source.lock_down([tmp_path])
    with pytest.raises(RuntimeError, match="locked down"):
        derived.load_extension("json")


def test_duckdb_loaded_extension_survives_lock_down(tmp_path):
    source = DuckDBSource(uri=":memory:", tables={})
    source.load_extension("json")
    source.lock_down([tmp_path])
    assert source.execute("SELECT json_extract('{\"a\": 1}', '$.a') AS a").iloc[0, 0] == "1"


def test_duckdb_loaded_extension_is_kept_by_a_source_on_a_new_connection(duckdb_source):
    duckdb_source.load_extension("json")
    derived = duckdb_source.create_sql_expr_source(
        {"derived": "SELECT 1 AS a"}, initializers=[*duckdb_source.initializers]
    )
    assert derived._connection is not duckdb_source._connection
    assert derived.execute("SELECT json_extract('{\"a\": 1}', '$.a') AS a").iloc[0, 0] == "1"


def test_duckdb_loaded_extension_round_trips_through_spec():
    source = DuckDBSource(uri=":memory:", tables={})
    source.load_extension("json")
    restored = DuckDBSource.from_spec(source.to_spec())
    assert restored.initializers == ['INSTALL "json";', 'LOAD "json";']
    assert restored.execute("SELECT json_extract('{\"a\": 1}', '$.a') AS a").iloc[0, 0] == "1"


def test_duckdb_loaded_extension_is_kept_by_sql_expr_source(duckdb_source):
    duckdb_source.load_extension("json")
    table = duckdb_source.get_tables()[0]
    derived = duckdb_source.create_sql_expr_source({"derived": f"SELECT * FROM {table}"})
    assert derived.initializers[-2:] == ['INSTALL "json";', 'LOAD "json";']


def test_duckdb_load_h3_extension_from_community():
    source = DuckDBSource(uri=":memory:", tables={})
    try:
        source.load_extension("h3")
    except (duckdb.IOException, duckdb.HTTPException) as e:
        pytest.skip(f"DuckDB community extensions are unreachable: {e}")
    cell = source.execute("SELECT h3_latlng_to_cell(37.77, -122.41, 7) AS cell").iloc[0, 0]
    assert cell == 608692970719281151


def test_duckdb_get_tables(duckdb_source, source_tables):
    tables = duckdb_source.get_tables()
    assert not len(set(tables) - set(source_tables.keys()))
    for table in tables:
        pd.testing.assert_frame_equal(
            duckdb_source.get(table),
            source_tables[table],
            check_dtype=False
        )


def test_duckdb_get_schema(duckdb_source):
    expected_sql = {
        'A': {'inclusiveMaximum': 4.0, 'inclusiveMinimum': 0.0, 'type': 'number'},
        'B': {'inclusiveMaximum': 1.0, 'inclusiveMinimum': 0.0, 'type': 'number'},
        'C': {'enum': ['foo1', 'foo2', 'foo3', 'foo4', 'foo5'], 'type': 'string'},
        'D': {
            'format': 'datetime',
            'inclusiveMaximum': '2009-01-07 00:00:00',
            'inclusiveMinimum': '2009-01-01 00:00:00',
            'type': 'string'
        },
        '__len__': 5
    }
    source = duckdb_source.get_schema('test_sql')
    source["C"]["enum"].sort()
    assert source == expected_sql
    assert list(duckdb_source._schema_cache.keys()) == ['test_sql']


def test_duckdb_get_schema_with_limit(duckdb_source):
    expected_sql = {
        'A': {'inclusiveMaximum': 0.0, 'inclusiveMinimum': 0.0, 'type': 'number'},
        'B': {'inclusiveMaximum': 0.0, 'inclusiveMinimum': 0.0, 'type': 'number'},
        'C': {'enum': ['foo1'], 'type': 'string'},
        'D': {
            'format': 'datetime',
            'inclusiveMaximum': '2009-01-01T00:00:00',
            'inclusiveMinimum': '2009-01-01T00:00:00',
            'type': 'string'
        },
        '__len__': 5
    }
    source = duckdb_source.get_schema('test_sql', limit=1)
    source["C"]["enum"].sort()
    assert source == expected_sql
    assert not duckdb_source._schema_cache


@pytest.mark.parametrize('sample_first', [True, False])
@pytest.mark.parametrize('shuffle', [True, False])
def test_sample_and_full_schema_are_independent(duckdb_file_source, sample_first, shuffle):
    source = duckdb_file_source
    if not sample_first:
        full = source.get_schema('test')
    sample = source.get_schema('test', limit=2, shuffle=shuffle)
    if sample_first:
        full = source.get_schema('test')

    assert sample['__len__'] == full['__len__'] == 3
    assert len(sample['name']['enum']) == 2
    assert full['id']['inclusiveMaximum'] == 3
    assert set(full['name']['enum']) == {'Alice', 'Bob', 'Charlie'}
    assert source.get_schema('test') is full


def test_shuffle_alone_bypasses_schema_cache(duckdb_file_source):
    source = duckdb_file_source
    source.get_schema(shuffle=True)
    assert not source._schema_cache
    full = source.get_schema('test')
    assert source.get_schema(shuffle=True)['test'] is not full
    assert source.get_schema('test') is full


def test_only_full_schema_round_trips_on_disk(duckdb_file_source, tmp_path):
    source = duckdb_file_source
    source.cache_dir = str(tmp_path / 'cache')
    source.get_schema('test', limit=1)
    assert not list((tmp_path / 'cache').glob('*.json'))
    full = source.get_schema('test')
    source._schema_cache.clear()
    assert len(source.get_schema('test', limit=2)['name']['enum']) == 2
    assert not source._schema_cache
    with patch.object(source, 'execute', side_effect=AssertionError('unexpected query')):
        assert source.get_schema('test') == full
    assert source._schema_cache['test'] == full


def test_disk_schema_preserves_scalar_types_and_datetime_bounds(duckdb_file_source, tmp_path):
    source = duckdb_file_source
    source.cache_dir = str(tmp_path / 'cache')
    schema = {
        '__len__': np.int64(2),
        'value': {'inclusiveMinimum': np.float32(0.5)},
        'active': {'enum': [np.bool_(True), np.bool_(False)]},
        'date': {
            'format': 'datetime',
            'inclusiveMinimum': pd.Timestamp('2026-01-01'),
            'inclusiveMaximum': pd.Timestamp('2026-01-02'),
        },
    }
    source._set_schema_cache({'test': schema})
    source._schema_cache.clear()
    restored = source.get_schema('test')
    assert restored == schema
    assert restored['active']['enum'][0] is True


def test_ignore_disk_schema_that_may_have_been_sampled(duckdb_file_source, tmp_path):
    source = duckdb_file_source
    source.cache_dir = str(tmp_path / 'cache')
    path = tmp_path / 'cache' / f'{source.name}_{source._get_source_hash()}.json'
    path.parent.mkdir()
    path.write_text(json.dumps({'test': {'id': {'inclusiveMaximum': 1}}}))
    assert source.get_schema('test')['id']['inclusiveMaximum'] == 3


@pytest.mark.parametrize('disk', [False, True])
def test_warm_schema_and_metadata_skip_source_hash(duckdb_file_source, tmp_path, disk):
    source = duckdb_file_source
    if disk:
        source.cache_dir = str(tmp_path / 'cache')
    source.get_schema('test')
    source.get_metadata('test')
    with patch.object(source, '_get_source_hash', wraps=source._get_source_hash) as source_hash:
        source.get_schema('test')
        source.get_metadata('test')
        source_hash.assert_not_called()


@pytest.mark.parametrize(('getter', 'loader'), [
    ('get_schema', '_get_schema_stats'), ('get_metadata', '_get_table_metadata'),
])
def test_concurrent_cold_tables_preserve_both_entries(tmp_path, getter, loader):
    tables = {'a': 'SELECT 1 AS x', 'b': 'SELECT 2 AS y'}
    source = DuckDBSource(uri=str(tmp_path / 'data.db'), read_only=False, tables=tables, cache_dir=str(tmp_path))
    load = getattr(source, loader)
    get = getattr(source, getter)
    barrier = Barrier(2, timeout=10)

    def synchronized_load(*args, **kwargs):
        barrier.wait()
        return load(*args, **kwargs)

    try:
        with patch.object(source, loader, synchronized_load), ThreadPoolExecutor(2) as pool:
            entries = dict(zip(tables, pool.map(get, tables), strict=True))
        with patch.object(source, 'execute', side_effect=AssertionError('unexpected query')):
            assert get() == entries
            source._schema_cache.clear()
            source._metadata_cache.clear()
            assert get() == entries
    finally:
        source.close()


@pytest.mark.parametrize(('getter', 'loader'), [
    ('get_schema', '_load_schema'), ('get_metadata', '_get_table_metadata'),
])
def test_clear_cache_during_load_discards_in_flight_result(duckdb_file_source, getter, loader):
    source = duckdb_file_source
    load = getattr(source, loader)

    def clear_before_return(*args, **kwargs):
        result = load(*args, **kwargs)
        source.clear_cache()
        return result

    with patch.object(source, loader, clear_before_return):
        assert getattr(source, getter)('test')
    assert not source._schema_cache
    assert not source._metadata_cache


def test_duckdb_get_schema_with_none(duckdb_source):
    enum = ['foo1', None, 'foo3', 'foo5']
    expected_sql = {
        'A': {'inclusiveMaximum': 4.0, 'inclusiveMinimum': 0.0, 'type': 'number'},
        'B': {'inclusiveMaximum': 1.0, 'inclusiveMinimum': 0.0, 'type': 'number'},
        'C': {'enum': enum, 'type': 'string'},
        'D': {
            'format': 'datetime',
            'inclusiveMaximum': '2009-01-07 00:00:00',
            'inclusiveMinimum': '2009-01-01 00:00:00',
            'type': 'string'
        },
        '__len__': 5
    }
    source = duckdb_source.get_schema('test_sql_with_none')
    source["C"]["enum"] = [None if pd.isna(e) else e for e in source["C"]["enum"]]
    source["C"]["enum"].sort(key=enum.index)
    assert source == expected_sql
    assert list(duckdb_source._schema_cache.keys()) == ['test_sql_with_none']


def test_duckdb_get_schema_cache(duckdb_source):
    duckdb_source.get_schema('test_sql')
    assert 'test_sql' in duckdb_source._schema_cache


@pytest.mark.parametrize(
    "table_column_value_type", [
        ('test_sql', 'A', 1, 'single_value'),
        ('test_sql', 'A', (1, 3), 'range'),
        ('test_sql', 'A', [(0, 1), (3, 4)], 'range_list'),
        ('test_sql', 'C', 'foo2', 'single_value'),
        ('test_sql', 'C', ['foo1', 'foo3'], 'list'),
        ('test_sql', 'D', dt.datetime(2009, 1, 2), 'single_value'),
        ('test_sql', 'D', (dt.datetime(2009, 1, 2), dt.datetime(2009, 1, 5)), 'range'),
        ('test_sql', 'D', dt.date(2009, 1, 2), 'date'),
        ('test_sql', 'D', (dt.date(2009, 1, 2), dt.date(2009, 1, 5)), 'date_range'),
        ('test_sql_with_none', 'C', None, 'single_value'),
        ('test_sql_with_none', 'C', [None, 'foo5'], 'list'),
    ]
)
@pytest.mark.parametrize("dask", [True, False])
def test_duckdb_filter(duckdb_source, table_column_value_type, dask, expected_filtered_df):
    table, column, value, _ = table_column_value_type
    kwargs = {column: value}
    filtered = duckdb_source.get(table, __dask=dask, **kwargs)

    expected = expected_filtered_df.reset_index(drop=True)
    if 'C' in filtered.columns and 'C' in expected.columns:
        filtered['C'] = [None if pd.isna(v) else v for v in filtered['C']]
        expected['C'] = [None if pd.isna(v) else v for v in expected['C']]

    # check_dtype=False because DuckDB may return strings as object dtype
    # while the original DataFrame might use the Arrow-backed StringDtype
    pd.testing.assert_frame_equal(filtered, expected, check_dtype=False)


def test_duckdb_transforms(duckdb_source, source_tables):
    df_test_sql = source_tables['test_sql']
    transforms = [SQLGroupBy(by=['B'], aggregates={'SUM': 'A'})]
    transformed = duckdb_source.get('test_sql', sql_transforms=transforms)
    expected = df_test_sql.groupby('B')['A'].sum().reset_index()

    pd.testing.assert_frame_equal(
        transformed.sort_values("B").reset_index(drop=True),
        expected.sort_values("B").reset_index(drop=True)
    )


@pytest.mark.flaky(reruns=3)
def test_duckdb_transforms_cache(duckdb_source, source_tables):
    df_test_sql = source_tables['test_sql']
    transforms = [SQLGroupBy(by=['B'], aggregates={'SUM': 'A'})]

    duckdb_source.get('test_sql', sql_transforms=transforms)
    cache_key = duckdb_source._get_key('test_sql', sql_transforms=transforms)
    assert cache_key in duckdb_source._cache

    expected = df_test_sql.groupby('B')['A'].sum().reset_index()
    # DuckDB GROUP BY returns rows in a nondeterministic order; sort by the
    # group key before comparing against pandas' sorted groupby output.
    actual = duckdb_source._cache[cache_key].sort_values('B').reset_index(drop=True)
    pd.testing.assert_frame_equal(actual, expected)

    cache_key = duckdb_source._get_key('test_sql', sql_transforms=transforms)
    assert cache_key in duckdb_source._cache


@pytest.mark.parametrize('query', [{}, {'id': (0, 1)}])
def test_in_memory_databases_never_share_rows(tmp_path, query):
    for value in (0, 1):
        source = DuckDBSource(name='same', uri=':memory:', tables=['t'], cache_dir=str(tmp_path))
        try:
            source.execute(f'CREATE TABLE t AS SELECT {value} AS id')
            assert source.get('t', **query)['id'].tolist() == [value]
        finally:
            source.close()


@pytest.mark.parametrize('uri', ['md:warehouse', 's3://bucket/data.db'])
def test_remote_database_cache_is_independent_of_cwd(uri, tmp_path, monkeypatch):
    with patch('lumen.sources.duckdb.duckdb.connect'):
        params = dict(uri=uri, tables=['t'], root=tmp_path, cache_dir='cache')
        first = DuckDBSource(**params)
        first._set_cache(pd.DataFrame({'id': [1]}), 't')
        monkeypatch.chdir(tmp_path)
        second = DuckDBSource(**params)
        with patch.object(second, 'fetch', side_effect=AssertionError('unexpected fetch')):
            assert second.get('t')['id'].tolist() == [1]


def test_persistent_row_cache_includes_bindings(duckdb_file_source, tmp_path):
    params = dict(
        uri=duckdb_file_source.uri, tables=['test'], cache_dir=str(tmp_path),
        sql_expr='SELECT * FROM {table} WHERE id = ?',
    )
    for value in (1, 2):
        source = DuckDBSource(**params, table_params={'test': [value]})
        try:
            assert source.get('test')['id'].tolist() == [value]
        finally:
            source.close()
    reopened = DuckDBSource(**params, table_params={'test': [1]})
    try:
        with patch.object(reopened, 'fetch', side_effect=AssertionError('unexpected fetch')):
            assert reopened.get('test')['id'].tolist() == [1]
    finally:
        reopened.close()


def test_duckdb_clear_cache(duckdb_source):
    duckdb_source.get('test_sql')
    duckdb_source.get_schema('test_sql')
    assert len(duckdb_source._cache) == 1
    assert len(duckdb_source._schema_cache) == 1
    duckdb_source.clear_cache()
    assert len(duckdb_source._cache) == 0
    assert len(duckdb_source._schema_cache) == 0


def test_duckdb_source_ephemeral_roundtrips(duckdb_memory_source, mixed_df):
    source = DuckDBSource.from_spec(duckdb_memory_source.to_spec())
    df = source.get('mixed')
    # Use pd.testing to handle NA/None consistently
    # and check_dtype=False because DuckDB may return strings as object dtype
    expected = mixed_df.copy()
    pd.testing.assert_frame_equal(df, expected, check_dtype=False)


def test_duckdb_source_mirrors_source(duckdb_source):
    mirrored = DuckDBSource(uri=':memory:', mirrors={'mixed': (duckdb_source, 'test_sql')})
    pd.testing.assert_frame_equal(duckdb_source.get('test_sql'), mirrored.get('mixed'), check_dtype=False)


def test_duckdb_get_metadata_applies_user_descriptions():
    source = DuckDBSource.from_df(tables={'cells': pd.DataFrame({'area': [1.0], 'label': ['a']})})
    source.metadata = {'cells': {
        'description': 'One row per cell',
        'columns': {
            'area': {'description': 'Area in um^2'},
            'label': 'Cell label',
            'missing': {'description': 'Not a column of the table'},
        },
    }}
    meta = source.get_metadata('cells')
    assert meta['description'] == 'One row per cell'
    assert meta['columns']['area'] == {'data_type': 'float64', 'description': 'Area in um^2'}
    assert meta['columns']['label']['description'] == 'Cell label'
    assert 'missing' not in meta['columns']


def test_duckdb_get_metadata_keeps_non_empty_generated_values():
    source = DuckDBSource.from_df(
        tables={'cells': pd.DataFrame({'area': [1.0]})},
        metadata_func=lambda tables: {t: {
            'description': 'Generated', 'columns': {'area': {'description': 'Generated area'}}
        } for t in tables},
    )
    source.metadata = {'cells': {
        'description': 'User', 'columns': {'area': {'description': 'User area', 'unit': 'um^2'}},
    }}
    meta = source.get_metadata('cells')
    assert meta['description'] == 'Generated'
    assert meta['columns']['area'] == {'description': 'Generated area', 'unit': 'um^2'}


def test_duckdb_get_metadata_fills_empty_generated_columns():
    source = DuckDBSource.from_df(
        tables={'cells': pd.DataFrame({'area': [1.0], 'label': ['a'], 'count': [1]})},
        metadata_func=lambda tables: {t: {
            'description': None, 'columns': {'area': '', 'label': {}, 'count': None}
        } for t in tables},
    )
    source.metadata = {'cells': {
        'description': 'One row per cell',
        'columns': {
            'area': {'description': 'Area in um^2'},
            'label': 'Cell label',
            'count': {'description': 'Number of cells'},
        },
    }}
    meta = source.get_metadata('cells')
    assert meta['description'] == 'One row per cell'
    assert meta['columns']['area'] == {'description': 'Area in um^2'}
    assert meta['columns']['label'] == {'description': 'Cell label'}
    assert meta['columns']['count'] == {'description': 'Number of cells'}


def test_duckdb_get_metadata_normalizes_columns_without_generated_columns():
    source = DuckDBSource.from_df(
        tables={'cells': pd.DataFrame({'area': [1.0], 'label': ['a']})},
        metadata_func=lambda tables: {t: {'description': 'Generated'} for t in tables},
    )
    user_area = {'description': 'Area in um^2'}
    source.metadata = {'cells': {'columns': {'area': user_area, 'label': 'Cell label'}}}
    meta = source.get_metadata('cells')
    assert meta['description'] == 'Generated'
    assert meta['columns'] == {
        'area': {'description': 'Area in um^2'},
        'label': {'description': 'Cell label'},
    }
    assert meta['columns']['area'] is not user_area


def test_duckdb_get_metadata_applies_user_descriptions_to_multiple_tables():
    source = DuckDBSource.from_df(tables={
        'cells': pd.DataFrame({'area': [1.0]}),
        'samples': pd.DataFrame({'name': ['a']}),
        'plates': pd.DataFrame({'well': ['A1']}),
    })
    source.metadata = {
        'cells': {'description': 'One row per cell', 'columns': {'area': 'Area in um^2'}},
        'samples': {'description': 'One row per sample', 'columns': {'name': {'description': 'Sample name'}}},
    }
    meta = source.get_metadata(['cells', 'samples', 'plates'])
    assert set(meta) == {'cells', 'samples', 'plates'}
    assert meta['cells']['description'] == 'One row per cell'
    assert meta['cells']['columns']['area'] == {'data_type': 'float64', 'description': 'Area in um^2'}
    assert meta['samples']['description'] == 'One row per sample'
    assert meta['samples']['columns']['name']['description'] == 'Sample name'
    assert meta['plates']['description'] == ''
    assert meta['plates']['columns']['well']['description'] == ''


def test_joined_source_get_schema_merges_sql_tables():
    lhs = DuckDBSource.from_df({'lhs': pd.DataFrame({'id': [1, 2, 3], 'x': [0.5, 1.5, 2.5]})})
    rhs = DuckDBSource.from_df({'rhs': pd.DataFrame({'id': [2, 3, 4], 'y': [10, 20, 30]})})
    source = JoinedSource(
        sources={'lhs': lhs, 'rhs': rhs},
        tables={'joined': [
            {'source': 'lhs', 'table': 'lhs', 'index': 'id'},
            {'source': 'rhs', 'table': 'rhs', 'index': 'id'},
        ]},
    )
    with (
        patch.object(lhs, 'get_schema', wraps=lhs.get_schema) as left,
        patch.object(rhs, 'get_schema', wraps=rhs.get_schema) as right,
    ):
        source.get_schema('joined', limit=2, shuffle=True)
        left.assert_called_once_with('lhs', limit=2, shuffle=True)
        right.assert_called_once_with('rhs', limit=2, shuffle=True)
    schema = source.get_schema('joined')
    assert schema == {
        'id': {'type': 'integer', 'inclusiveMinimum': 1, 'inclusiveMaximum': 4},
        'x': {'type': 'number', 'inclusiveMinimum': 0.5, 'inclusiveMaximum': 2.5},
        'y': {'type': 'integer', 'inclusiveMinimum': 10, 'inclusiveMaximum': 30},
    }


@pytest.fixture
def sample_csv_files():
    """Create temporary CSV files for testing."""
    test_dir = tempfile.mkdtemp()

    # Sample data
    customers_data = pd.DataFrame({
        'id': [1, 2, 3],
        'name': ['Alice', 'Bob', 'Charlie'],
        'city': ['NYC', 'LA', 'Chicago']
    })

    orders_data = pd.DataFrame({
        'id': [101, 102, 103],
        'customer_id': [1, 2, 1],
        'total': [250.5, 150.75, 300.0]
    })

    # Save to CSV files
    customers_path = os.path.join(test_dir, 'customers.csv')
    orders_path = os.path.join(test_dir, 'orders.csv')
    test_path = os.path.join(test_dir, 'test.csv')
    test2_path = os.path.join(test_dir, 'test2.csv')

    customers_data.to_csv(customers_path, index=False)
    orders_data.to_csv(orders_path, index=False)
    customers_data.to_csv(test_path, index=False)  # For user's examples
    orders_data.to_csv(test2_path, index=False)   # For user's examples

    files_dict = {
        'dir': test_dir,
        'customers': customers_path,
        'orders': orders_path,
        'test': test_path,
        'test2': test2_path,
        'customers_data': customers_data,
        'orders_data': orders_data
    }

    yield files_dict

    # Cleanup
    import shutil
    shutil.rmtree(test_dir, ignore_errors=True)


def test_file_path_detection():
    """Test the _is_file_path method with various inputs."""
    source = DuckDBSource(uri=':memory:', tables={})

    # Should detect as file paths
    assert source._is_file_path('customers.csv') == True
    assert source._is_file_path('data/orders.parquet') == True
    assert source._is_file_path('products.json') == True
    assert source._is_file_path('/absolute/path/data.csv') == True

    # Should detect as SQL
    assert source._is_file_path('SELECT * FROM customers') == False
    assert source._is_file_path('SELECT * FROM READ_CSV(\'data.csv\')') == False
    assert source._is_file_path('WITH cte AS (SELECT * FROM orders) SELECT * FROM cte') == False
    assert source._is_file_path('INSERT INTO customers VALUES (1, \'John\')') == False

    # Edge cases - these could go either way depending on SQLGlot parsing
    # Just ensure they don't crash
    try:
        source._is_file_path('customers')
        source._is_file_path('data')
        source._is_file_path('')
    except Exception as e:
        pytest.fail(f"_is_file_path should handle edge cases gracefully: {e}")


def test_automatic_csv_view_creation(sample_csv_files):
    """Test automatic view creation from CSV file paths."""
    files = sample_csv_files

    # Change to test directory so relative paths work
    original_cwd = os.getcwd()
    try:
        os.chdir(files['dir'])

        # Test automatic file detection - your simplified syntax
        source = DuckDBSource(
            uri=':memory:',
            tables={
                'customers': 'customers.csv',  # File path -> automatic view
                'orders': 'orders.csv'         # File path -> automatic view
            }
        )

        # Check tables are available
        tables = source.get_tables()
        assert 'customers' in tables
        assert 'orders' in tables

        # Test querying the views
        customers_result = source.execute("SELECT * FROM customers")
        orders_result = source.execute("SELECT * FROM orders")

        # Verify data matches
        pd.testing.assert_frame_equal(
            customers_result.sort_values('id').reset_index(drop=True),
            files['customers_data'].sort_values('id').reset_index(drop=True)
        )
        pd.testing.assert_frame_equal(
            orders_result.sort_values('id').reset_index(drop=True),
            files['orders_data'].sort_values('id').reset_index(drop=True)
        )

    finally:
        os.chdir(original_cwd)


def test_create_sql_expr_source_preserves_original_sql(sample_csv_files):
    """Test that create_sql_expr_source preserves original SQL expressions, not generic SELECT * FROM."""
    files = sample_csv_files
    original_cwd = os.getcwd()
    
    try:
        os.chdir(files['dir'])
        
        # Create initial source with CSV files
        source = DuckDBSource(
            uri=':memory:',
            tables={
                'customers': 'customers.csv',
                'orders': 'orders.csv'
            }
        )
        
        # Create a new source with SQL expressions
        new_tables = {
            'filtered_customers': 'SELECT * FROM customers WHERE id > 1',
            'order_summary': 'SELECT customer_id, COUNT(*) as order_count, SUM(total) as total_amount FROM orders GROUP BY customer_id'
        }
        
        new_source = source.create_sql_expr_source(new_tables)
        
        # Check that the new source has the tables
        tables = new_source.get_tables()
        assert 'filtered_customers' in tables
        assert 'order_summary' in tables
        
        # Most importantly: check that the stored SQL expressions are the original ones,
        # not generic "SELECT * FROM table_name"
        assert new_source.tables['filtered_customers'] == 'SELECT * FROM customers WHERE id > 1'
        assert new_source.tables['order_summary'] == 'SELECT customer_id, COUNT(*) as order_count, SUM(total) as total_amount FROM orders GROUP BY customer_id'
        
        # Verify the SQL expressions actually work
        filtered_result = new_source.get('filtered_customers')
        assert len(filtered_result) == 2  # Only customers with id > 1 (Bob and Charlie)
        assert all(filtered_result['id'] > 1)
        
        summary_result = new_source.get('order_summary')
        assert len(summary_result) == 2  # 2 unique customer_ids
        assert 'order_count' in summary_result.columns
        assert 'total_amount' in summary_result.columns
        
    finally:
        os.chdir(original_cwd)


def test_user_examples(sample_csv_files):
    """Test the exact examples from the user's code."""
    files = sample_csv_files
    original_cwd = os.getcwd()

    try:
        os.chdir(files['dir'])

        # Example 1: Traditional approach (still works)
        source1 = DuckDBSource(
            uri=':memory:',
            tables={
                "test": "SELECT * FROM READ_CSV('test.csv')",
                "test2": "SELECT * FROM READ_CSV('test2.csv')",
                "test 3": "SELECT * FROM READ_CSV('test.csv')",  # Space in name
            }
        )

        # Example 2: New simplified approach
        source2 = DuckDBSource(
            uri=':memory:',
            tables={
                "test": "test.csv",    # File path detected -> creates view
                "test2": "test2.csv",  # File path detected -> creates view
                "test_3": "test.csv",  # Space in name -> creates view
            }
        )

        # All should work and produce same results
        result1_test = source1.execute("SELECT * FROM test")
        result1_test2 = source1.execute("SELECT * FROM test2")
        result1_test3 = source1.execute("SELECT * FROM 'test_3'")  # Space in name

        result2_test = source2.execute("SELECT * FROM test")
        result2_test2 = source2.execute("SELECT * FROM test2")
        result2_test3 = source2.execute("SELECT * FROM 'test_3'")

        # Compare results (should be identical)
        pd.testing.assert_frame_equal(
            result1_test.sort_values('id').reset_index(drop=True),
            result2_test.sort_values('id').reset_index(drop=True)
        )
        pd.testing.assert_frame_equal(
            result1_test2.sort_values('id').reset_index(drop=True),
            result2_test2.sort_values('id').reset_index(drop=True)
        )
        pd.testing.assert_frame_equal(
            result1_test3.sort_values('id').reset_index(drop=True),
            result2_test3.sort_values('id').reset_index(drop=True)
        )
    finally:
        os.chdir(original_cwd)


def test_mixed_file_paths_and_sql(sample_csv_files):
    """Test mixing file paths with SQL expressions."""
    files = sample_csv_files
    original_cwd = os.getcwd()

    try:
        os.chdir(files['dir'])

        source = DuckDBSource(
            uri=':memory:',
            tables={
                # File paths - should create views
                'customers': 'customers.csv',
                'orders': 'orders.csv',

                # SQL expressions - should be processed normally
                'high_value_orders': 'SELECT * FROM orders WHERE total > 200',
                'customer_count': 'SELECT COUNT(*) as count FROM customers',

                # Complex SQL
                'customer_orders': '''
                    SELECT c.name, COUNT(o.id) as order_count
                    FROM customers c
                    LEFT JOIN orders o ON c.id = o.customer_id
                    GROUP BY c.name
                '''
            }
        )

        # Test all table types work
        tables = source.get_tables()
        expected_tables = {'customers', 'orders', 'high_value_orders', 'customer_count', 'customer_orders'}
        assert set(tables) == expected_tables

        # Test file-based views
        customers = source.execute("SELECT * FROM customers")
        assert len(customers) == 3

        # Test SQL-based tables
        high_value = source.execute("SELECT * FROM high_value_orders")
        assert len(high_value) == 2  # Orders with total > 200

        count_result = source.execute("SELECT * FROM customer_count")
        assert count_result.iloc[0, 0] == 3  # 3 customers

        # Test complex join
        customer_orders = source.execute("SELECT * FROM customer_orders ORDER BY name")
        assert len(customer_orders) == 3  # 3 customers

    finally:
        os.chdir(original_cwd)


def test_fallback_behavior_missing_files():
    """Test fallback behavior when files don't exist."""
    source = DuckDBSource(
        uri=':memory:',
        tables={
            'missing_file': 'nonexistent.csv',  # Should fallback to SQL expression
            'valid_sql': 'SELECT 1 as test_col'  # Should work normally
        }
    )

    # Valid SQL should work
    result = source.execute("SELECT * FROM valid_sql")
    assert result.iloc[0, 0] == 1

    # Missing file handling depends on implementation details
    # At minimum, it shouldn't crash the entire source creation
    tables = source.get_tables()
    assert 'valid_sql' in tables


def test_different_file_extensions():
    """Test detection of different file extensions."""
    source = DuckDBSource(uri=':memory:', tables={})

    # Test various extensions are detected as file paths
    file_extensions = [
        'data.csv',
        'data.parquet',
        'data.json',
        'data.jsonl',
        'data.ndjson'
    ]

    for file_path in file_extensions:
        assert source._is_file_path(file_path) == True, f"{file_path} should be detected as file path"


def test_table_key_naming():
    """Test that dict keys become table names correctly."""
    # Test with sample data since we can't rely on external files
    df = pd.DataFrame({'col1': [1, 2, 3], 'col2': ['a', 'b', 'c']})

    source = DuckDBSource.from_df({'my_custom_table_name': df})

    tables = source.get_tables()
    assert 'my_custom_table_name' in tables

    result = source.execute("SELECT * FROM my_custom_table_name")
    # check_dtype=False because DuckDB may return strings as object dtype
    # while the original DataFrame might use the Arrow-backed StringDtype
    pd.testing.assert_frame_equal(result, df, check_dtype=False)


def test_absolute_vs_relative_paths(sample_csv_files):
    """Test handling of absolute vs relative file paths."""
    files = sample_csv_files
    original_cwd = os.getcwd()

    try:
        os.chdir(files['dir'])

        source = DuckDBSource(
            uri=':memory:',
            tables={
                'relative_path': 'customers.csv',              # Relative path
                'absolute_path': files['customers'],           # Absolute path
            }
        )

        # Both should work and give same results
        result_relative = source.execute("SELECT * FROM relative_path")
        result_absolute = source.execute("SELECT * FROM absolute_path")

        pd.testing.assert_frame_equal(
            result_relative.sort_values('id').reset_index(drop=True),
            result_absolute.sort_values('id').reset_index(drop=True)
        )

    finally:
        os.chdir(original_cwd)

def test_mirrors_not_in_tables_from_spec():
    """Test that mirrors are not included in the tables from_spec."""
    spec = DuckDBSource(tables={"obs": "SELECT * FROM obs"}).to_spec()
    source = DuckDBSource.from_spec(spec)
    assert "mirrors" not in source.tables
    assert source.mirrors == {}


def test_to_spec_without_tables(tmp_path):
    uri = str(tmp_path / 'test.db')
    with duckdb.connect(uri) as connection:
        connection.execute("CREATE TABLE penguins AS SELECT 1 AS a")
    source = DuckDBSource(uri=uri)
    assert source.get_tables() == ['penguins']

    spec = source.to_spec()

    assert 'tables' not in spec
    restored = DuckDBSource.from_spec(spec)
    assert restored.get_tables() == ['penguins']


def test_create_sql_expr_source_with_params(sample_csv_files):
    """Test that create_sql_expr_source accepts and uses params correctly."""
    files = sample_csv_files
    original_cwd = os.getcwd()

    try:
        os.chdir(files['dir'])

        # Create initial source with CSV files
        source = DuckDBSource(
            uri=':memory:',
            tables={
                'customers': 'customers.csv',
                'orders': 'orders.csv'
            }
        )

        # Create a new source with parameterized SQL expressions
        new_tables = {
            'filtered_customers': 'SELECT * FROM customers WHERE id > ?',
            'high_value_orders': 'SELECT * FROM orders WHERE total > ? AND customer_id = ?'
        }

        # Define parameters for each table
        params = {
            'filtered_customers': [1],  # id > 1
            'high_value_orders': [200, 1]  # total > 200 AND customer_id = 1
        }

        new_source = source.create_sql_expr_source(new_tables, params=params)

        # Check that the new source has the tables
        tables = new_source.get_tables()
        assert 'filtered_customers' in tables
        assert 'high_value_orders' in tables

        # Verify the parameterized queries work correctly
        filtered_result = new_source.get('filtered_customers')
        assert len(filtered_result) == 2  # Only customers with id > 1 (Bob and Charlie)
        assert all(filtered_result['id'] > 1)
        assert set(filtered_result['name']) == {'Bob', 'Charlie'}

        high_value_result = new_source.get('high_value_orders')
        assert len(high_value_result) == 2  # Two orders match: customer_id=1 and total > 200
        assert all(high_value_result['customer_id'] == 1)
        assert all(high_value_result['total'] > 200)
        # Check specific values
        assert set(high_value_result['total']) == {250.5, 300.0}

    finally:
        os.chdir(original_cwd)


def test_table_params_parameter(sample_csv_files):
    """Test using table_params as a public parameter directly in constructor."""
    files = sample_csv_files
    original_cwd = os.getcwd()

    try:
        os.chdir(files['dir'])

        # Create source with table_params directly
        source = DuckDBSource(
            uri=':memory:',
            tables={
                'customers': 'customers.csv',
                'filtered_customers': 'SELECT * FROM customers WHERE city = ?'
            },
            table_params={
                'filtered_customers': ['NYC']
            }
        )

        # Query the parameterized table
        result = source.get('filtered_customers')
        assert len(result) == 1
        assert result.iloc[0]['name'] == 'Alice'
        assert result.iloc[0]['city'] == 'NYC'

        # Regular table should still work
        all_customers = source.get('customers')
        assert len(all_customers) == 3

    finally:
        os.chdir(original_cwd)


def test_create_sql_expr_source_without_params(sample_csv_files):
    """Test that create_sql_expr_source works without params (backward compatibility)."""
    files = sample_csv_files
    original_cwd = os.getcwd()

    try:
        os.chdir(files['dir'])

        source = DuckDBSource(
            uri=':memory:',
            tables={
                'customers': 'customers.csv',
                'orders': 'orders.csv'
            }
        )

        # Create a new source WITHOUT params - should work as before
        new_tables = {
            'all_customers': 'SELECT * FROM customers',
            'all_orders': 'SELECT * FROM orders'
        }

        new_source = source.create_sql_expr_source(new_tables)

        # Verify tables work without params
        customers_result = new_source.get('all_customers')
        assert len(customers_result) == 3

        orders_result = new_source.get('all_orders')
        assert len(orders_result) == 3

    finally:
        os.chdir(original_cwd)


def test_create_sql_expr_source_mixed_params(sample_csv_files):
    """Test create_sql_expr_source with some tables having params and others not."""
    files = sample_csv_files
    original_cwd = os.getcwd()

    try:
        os.chdir(files['dir'])

        source = DuckDBSource(
            uri=':memory:',
            tables={
                'customers': 'customers.csv',
                'orders': 'orders.csv'
            }
        )

        # Mix of parameterized and non-parameterized queries
        new_tables = {
            'filtered_customers': 'SELECT * FROM customers WHERE id = ?',  # Has params
            'all_orders': 'SELECT * FROM orders'  # No params
        }

        params = {
            'filtered_customers': [2]  # Only customer with id=2 (Bob)
        }

        new_source = source.create_sql_expr_source(new_tables, params=params)

        # Verify parameterized query
        filtered_result = new_source.get('filtered_customers')
        assert len(filtered_result) == 1
        assert filtered_result.iloc[0]['id'] == 2
        assert filtered_result.iloc[0]['name'] == 'Bob'

        # Verify non-parameterized query
        orders_result = new_source.get('all_orders')
        assert len(orders_result) == 3

    finally:
        os.chdir(original_cwd)


def test_detour_roundtrip(sample_csv_files):
    """
    Test that creating a SQL expression source from an existing source
    preserves the original SQL file-based tables so that it can
    be re-serialized without error.
    """
    files = sample_csv_files
    original_cwd = os.getcwd()
    
    try:
        os.chdir(files['dir'])
        
        # Create source with file-based tables
        source = DuckDBSource(
            uri=':memory:',
            tables={
                'customers': 'customers.csv',
                'orders': 'orders.csv'
            }
        )
        df = source.get("customers")
        
        # Create a derived source with a new SQL expression
        new_source = source.create_sql_expr_source(
            tables={"limited_customers": 'SELECT * FROM customers LIMIT 1'}
        )
        limited_df = new_source.get("limited_customers")
        assert len(limited_df) == 1
        assert limited_df.iloc[[0]].equals(df.iloc[[0]])

        # Serialize and deserialize
        spec = new_source.to_spec()
        
        read_source = DuckDBSource.from_spec(spec)
        read_df = read_source.get("limited_customers")
        assert len(read_df) == 1
        assert read_df.iloc[[0]].equals(df.iloc[[0]])
        assert read_source.tables["limited_customers"] == 'SELECT * FROM customers LIMIT 1'
        assert "customers" in read_source.tables
        assert "orders" in read_source.tables
    finally:
        os.chdir(original_cwd)


def test_table_params_basic(sample_csv_files):
    """Test table_params with single and multiple parameters."""
    files = sample_csv_files
    original_cwd = os.getcwd()

    try:
        os.chdir(files['dir'])
        source = DuckDBSource(
            uri=':memory:',
            tables={
                'customers': 'customers.csv',
                'orders': 'orders.csv',
                'by_name': 'SELECT * FROM customers WHERE name = ?',
                'by_customer_total': 'SELECT * FROM orders WHERE customer_id = ? AND total > ?'
            },
            table_params={
                'by_name': ['Alice'],
                'by_customer_total': [1, 200]
            }
        )

        # Single parameter
        result = source.get('by_name')
        assert len(result) == 1
        assert result.iloc[0]['name'] == 'Alice'

        # Multiple parameters
        result = source.get('by_customer_total')
        assert len(result) == 2
        assert all(result['customer_id'] == 1)
        assert all(result['total'] > 200)
    finally:
        os.chdir(original_cwd)


def test_table_params_data_types(sample_csv_files):
    """Test table_params with various data types and SQL patterns."""
    files = sample_csv_files
    original_cwd = os.getcwd()

    try:
        os.chdir(files['dir'])
        source = DuckDBSource(
            uri=':memory:',
            tables={
                'customers': 'customers.csv',
                'orders': 'orders.csv',
                'by_int': 'SELECT * FROM orders WHERE customer_id = ?',
                'by_float': 'SELECT * FROM orders WHERE total > ?',
                'by_like': 'SELECT * FROM customers WHERE name LIKE ?',
                'by_in': 'SELECT * FROM customers WHERE city IN (?, ?)'
            },
            table_params={
                'by_int': [2],
                'by_float': [200.5],
                'by_like': ['%li%'],
                'by_in': ['NYC', 'LA']
            }
        )

        assert source.get('by_int').iloc[0]['customer_id'] == 2
        assert len(source.get('by_float')) == 2
        assert set(source.get('by_like')['name']) == {'Alice', 'Charlie'}
        assert len(source.get('by_in')) == 2
    finally:
        os.chdir(original_cwd)


def test_table_params_complex_queries(sample_csv_files):
    """Test table_params with JOINs, aggregations, CTEs, and subqueries."""
    files = sample_csv_files
    original_cwd = os.getcwd()

    try:
        os.chdir(files['dir'])
        source = DuckDBSource(
            uri=':memory:',
            tables={
                'customers': 'customers.csv',
                'orders': 'orders.csv',
                'join_query': 'SELECT c.name, o.total FROM customers c JOIN orders o ON c.id = o.customer_id WHERE c.name = ?',
                'agg_query': 'SELECT customer_id, COUNT(*) as cnt, SUM(total) as sum FROM orders WHERE customer_id = ? GROUP BY customer_id',
                'cte_query': 'WITH totals AS (SELECT customer_id, SUM(total) as spent FROM orders GROUP BY customer_id) SELECT c.name, t.spent FROM customers c JOIN totals t ON c.id = t.customer_id WHERE t.spent > ?',
                'subquery': 'SELECT * FROM customers WHERE id IN (SELECT customer_id FROM orders WHERE total > ?)'
            },
            table_params={
                'join_query': ['Alice'],
                'agg_query': [1],
                'cte_query': [200],
                'subquery': [200]
            }
        )

        # JOIN
        join_result = source.get('join_query')
        assert len(join_result) == 2
        assert all(join_result['name'] == 'Alice')

        # Aggregation
        agg_result = source.get('agg_query')
        assert agg_result.iloc[0]['cnt'] == 2
        assert agg_result.iloc[0]['sum'] == 550.5

        # CTE
        cte_result = source.get('cte_query')
        assert cte_result.iloc[0]['name'] == 'Alice'

        # Subquery
        subquery_result = source.get('subquery')
        assert subquery_result.iloc[0]['name'] == 'Alice'
    finally:
        os.chdir(original_cwd)


def test_table_params_in_create_sql_expr_source(sample_csv_files):
    """Test params in create_sql_expr_source and propagation."""
    files = sample_csv_files
    original_cwd = os.getcwd()

    try:
        os.chdir(files['dir'])
        base_source = DuckDBSource(
            uri=':memory:',
            tables={'customers': 'customers.csv'},
            table_params={'base_filter': [1]}
        )

        # Create new source with params
        new_source = base_source.create_sql_expr_source(
            tables={'new_filter': 'SELECT * FROM customers WHERE city = ?'},
            params={'new_filter': ['LA']}
        )

        result = new_source.get('new_filter')
        assert len(result) == 1
        assert result.iloc[0]['city'] == 'LA'
    finally:
        os.chdir(original_cwd)


def test_table_params_edge_cases(sample_csv_files):
    """Test edge cases: empty params, mismatched counts, multiple tables."""
    df = pd.DataFrame({'col1': [1, 2, 3], 'col2': ['a', 'b', 'c']})

    # Empty params should work fine
    source1 = DuckDBSource.from_df({'test': df}, table_params={})
    pd.testing.assert_frame_equal(source1.get('test'), df, check_dtype=False)

    # Mismatched parameter count - need to create source directly, not from_df
    source2 = DuckDBSource(
        uri=':memory:',
        ephemeral=True,
        tables={
            'test': 'SELECT * FROM test',
            'bad': 'SELECT * FROM test WHERE col1 > ? AND col1 < ?'
        },
        table_params={'bad': [1]}  # Missing second parameter
    )
    # First load the test table
    source2._connection.from_df(df).to_view('test')
    
    # Now try to query with mismatched params
    with pytest.raises(Exception):  # DuckDB will raise an error about bind parameter count
        source2.get('bad')

    # Multiple tables with different params
    files = sample_csv_files
    original_cwd = os.getcwd()
    try:
        os.chdir(files['dir'])
        source3 = DuckDBSource(
            uri=':memory:',
            tables={
                'customers': 'customers.csv',
                'by_city': 'SELECT * FROM customers WHERE city = ?',
                'by_id': 'SELECT * FROM customers WHERE id = ?'
            },
            table_params={'by_city': ['NYC'], 'by_id': [2]}
        )
        assert source3.get('by_city').iloc[0]['city'] == 'NYC'
        assert source3.get('by_id').iloc[0]['id'] == 2
    finally:
        os.chdir(original_cwd)


def test_table_params_serialization(sample_csv_files):
    """Test that params survive to_spec/from_spec roundtrip."""
    files = sample_csv_files
    original_cwd = os.getcwd()

    try:
        os.chdir(files['dir'])
        original = DuckDBSource(
            uri=':memory:',
            tables={
                'customers': 'customers.csv',
                'filtered': 'SELECT * FROM customers WHERE id = ?'
            },
            table_params={'filtered': [2]}
        )

        # Get the original result before serialization
        original_result = original.get('filtered')
        assert len(original_result) == 1
        assert original_result.iloc[0]['id'] == 2

        # Serialize to spec
        spec = original.to_spec()
        
        # For ephemeral in-memory sources with CSV files, we need to stay in the same directory
        # or use absolute paths for the restored source to find the files
        spec['tables'] = {
            'customers': files['customers'],
            'filtered': 'SELECT * FROM customers WHERE id = ?'
        }
        
        restored = DuckDBSource.from_spec(spec)
        restored_result = restored.get('filtered')
        
        pd.testing.assert_frame_equal(original_result, restored_result)
        assert len(restored_result) == 1
        assert restored_result.iloc[0]['id'] == 2
    finally:
        os.chdir(original_cwd)


def test_create_sql_expr_source_preserves_all_existing_tables(sample_csv_files):
    """Test that create_sql_expr_source preserves ALL existing tables (upsert behavior)."""
    files = sample_csv_files
    original_cwd = os.getcwd()

    try:
        os.chdir(files['dir'])

        # Create initial source with multiple tables
        source = DuckDBSource(
            uri=':memory:',
            tables={
                'customers': 'customers.csv',
                'orders': 'orders.csv',
                'existing_view': 'SELECT * FROM customers WHERE id > 1'
            }
        )

        # Verify initial state
        assert set(source.get_tables()) == {'customers', 'orders', 'existing_view'}

        # Create new source with additional tables - should preserve ALL existing ones
        new_tables = {
            'new_table': 'SELECT * FROM orders WHERE total > 200'
        }

        new_source = source.create_sql_expr_source(new_tables)

        # ALL tables should be present: original + new
        expected_tables = {'customers', 'orders', 'existing_view', 'new_table'}
        assert set(new_source.get_tables()) == expected_tables

        # Verify all tables are accessible and work correctly
        assert len(new_source.get('customers')) == 3
        assert len(new_source.get('orders')) == 3
        assert len(new_source.get('existing_view')) == 2  # id > 1
        assert len(new_source.get('new_table')) == 2  # total > 200

    finally:
        os.chdir(original_cwd)


def test_create_sql_expr_source_upserts_existing_tables(sample_csv_files):
    """Test that create_sql_expr_source overwrites tables with same name (upsert behavior)."""
    files = sample_csv_files
    original_cwd = os.getcwd()

    try:
        os.chdir(files['dir'])

        # Create initial source
        source = DuckDBSource(
            uri=':memory:',
            tables={
                'customers': 'customers.csv',
                'orders': 'orders.csv',
                'filtered_customers': 'SELECT * FROM customers WHERE id = 1'  # Original: just Alice
            }
        )

        # Verify initial state
        initial_result = source.get('filtered_customers')
        assert len(initial_result) == 1
        assert initial_result.iloc[0]['name'] == 'Alice'

        # Create new source that OVERWRITES filtered_customers but keeps others
        new_tables = {
            'filtered_customers': 'SELECT * FROM customers WHERE id > 1',  # New: Bob and Charlie
            'new_table': 'SELECT * FROM orders WHERE total > 200'
        }

        new_source = source.create_sql_expr_source(new_tables)

        # Should have all tables
        expected_tables = {'customers', 'orders', 'filtered_customers', 'new_table'}
        assert set(new_source.get_tables()) == expected_tables

        # filtered_customers should have NEW definition (id > 1, not id = 1)
        updated_result = new_source.get('filtered_customers')
        assert len(updated_result) == 2
        assert set(updated_result['name']) == {'Bob', 'Charlie'}

        # Original tables should still work
        assert len(new_source.get('customers')) == 3
        assert len(new_source.get('orders')) == 3
        assert len(new_source.get('new_table')) == 2

    finally:
        os.chdir(original_cwd)


def test_create_sql_expr_source_new_connection_only_new_tables(sample_csv_files):
    """Test that create_sql_expr_source with new connection only includes new tables."""
    files = sample_csv_files
    original_cwd = os.getcwd()

    try:
        os.chdir(files['dir'])

        # Create initial source with multiple tables
        source = DuckDBSource(
            uri=':memory:',
            tables={
                'customers': 'customers.csv',
                'orders': 'orders.csv',
                'existing_view': 'SELECT * FROM customers WHERE id > 1'
            }
        )

        # Verify initial state
        assert set(source.get_tables()) == {'customers', 'orders', 'existing_view'}

        # Create new source with a DIFFERENT URI - should NOT preserve old tables
        new_tables = {
            'products': files['customers']  # Reusing customers.csv as "products"
        }

        new_source = source.create_sql_expr_source(new_tables, uri=':memory:')

        # Should ONLY have the new table, not the old ones
        assert set(new_source.get_tables()) == {'products'}

        # Old tables should NOT be accessible
        assert 'customers' not in new_source.get_tables()
        assert 'orders' not in new_source.get_tables()
        assert 'existing_view' not in new_source.get_tables()

    finally:
        os.chdir(original_cwd)


def test_create_sql_expr_source_new_connection_includes_file_dependencies(sample_csv_files):
    """Test that new connection includes file-based tables referenced in SQL."""
    files = sample_csv_files
    original_cwd = os.getcwd()

    try:
        os.chdir(files['dir'])

        # Create initial source with file-based tables
        source = DuckDBSource(
            uri=':memory:',
            tables={
                'customers': 'customers.csv',
                'orders': 'orders.csv',
            }
        )

        # Create new source with new connection that REFERENCES file-based tables
        new_tables = {
            'summary': 'SELECT c.name, COUNT(o.id) as order_count FROM customers c LEFT JOIN orders o ON c.id = o.customer_id GROUP BY c.name'
        }

        new_source = source.create_sql_expr_source(new_tables, uri=':memory:')

        # Should have the new table AND the file-based dependencies
        expected_tables = {'summary', 'customers', 'orders'}
        assert set(new_source.get_tables()) == expected_tables

        # The summary query should actually work (dependencies are present)
        result = new_source.get('summary')
        assert len(result) == 3  # 3 customers
        assert 'order_count' in result.columns

        # File-based tables should be accessible
        assert len(new_source.get('customers')) == 3
        assert len(new_source.get('orders')) == 3

    finally:
        os.chdir(original_cwd)


def test_create_sql_expr_source_with_list_tables():
    """Test that create_sql_expr_source works when self.tables is a list."""
    # Create an in-memory source with actual data
    df = pd.DataFrame({
        'A': [0, 1, 2, 3, 4],
        'B': [0, 0, 1, 1, 1],
        'C': ['foo1', 'foo2', 'foo3', 'foo4', 'foo5']
    })
    for col in df.select_dtypes(include=['string']).columns:
        df[col] = df[col].astype(object)
    
    # Use from_df which creates dict-based tables, then manually convert to list
    source = DuckDBSource.from_df({'test_table': df})
    # Simulate a list-based source (though unusual in practice)
    source.tables = ['test_table']  # Override with list
    
    # Verify it's a list
    assert isinstance(source.tables, list)
    
    # Create new source with SQL expressions
    new_tables = {
        'filtered': 'SELECT * FROM test_table WHERE A > 2'
    }
    
    new_source = source.create_sql_expr_source(new_tables)
    
    # Should only have the new table (list-based tables don't get preserved)
    assert 'filtered' in new_source.get_tables()
    assert isinstance(new_source.tables, dict)
    assert 'filtered' in new_source.tables
    
    # The new table should work
    result = new_source.get('filtered')
    assert len(result) == 2  # A values 3 and 4
    assert all(result['A'] > 2)


def test_create_sql_expr_source_reuse_connection_with_list_tables():
    """Test that reusing connection with list tables preserves them as dict entries."""
    # Create an in-memory source with actual data
    df = pd.DataFrame({
        'A': [0, 1, 2, 3, 4],
        'B': [0, 0, 1, 1, 1],
        'C': ['foo1', 'foo2', 'foo3', 'foo4', 'foo5']
    })
    for col in df.select_dtypes(include=['string']).columns:
        df[col] = df[col].astype(object)

    source = DuckDBSource.from_df({'test_table': df})
    # Simulate a list-based source
    source.tables = ['test_table']  # Override with list

    # Create new source reusing connection
    new_tables = {
        'filtered': 'SELECT * FROM test_table WHERE A > 2'
    }

    # No uri or initializers provided - reusing connection
    new_source = source.create_sql_expr_source(new_tables)

    # Should have both the original table (converted from list) and the new table
    assert set(new_source.get_tables()) == {'test_table', 'filtered'}

    # Original table should still be queryable
    result = new_source.get('test_table')
    assert len(result) == 5

    # New filtered table should work
    filtered_result = new_source.get('filtered')
    assert len(filtered_result) == 2  # A values 3 and 4


def test_read_only_create_sql_expr_source_expands_tables(duckdb_file_source):
    """
    Test that create_sql_expr_source expands tables when not in read-only mode.

    This verifies that with read_only=False, new tables can be created and
    the existing tables are preserved.
    """
    source = duckdb_file_source

    # Verify initial state - should have the 'test' table
    initial_tables = source.get_tables()
    assert 'test' in initial_tables

    # Create new source with additional tables using create_sql_expr_source
    new_tables = {
        'filtered_test': 'SELECT * FROM test WHERE id > 1',
        'count_test': 'SELECT COUNT(*) as cnt FROM test'
    }

    new_source = source.create_sql_expr_source(new_tables)

    # Verify tables expanded - should have original + new tables
    expanded_tables = new_source.get_tables()
    assert 'test' in expanded_tables
    assert 'filtered_test' in expanded_tables
    assert 'count_test' in expanded_tables

    # Verify the new tables work correctly
    filtered_result = new_source.get('filtered_test')
    assert len(filtered_result) == 2  # id > 1 means Bob and Charlie

    count_result = new_source.get('count_test')
    assert count_result.iloc[0]['cnt'] == 3  # 3 total rows

    # Ensure read only
    assert source.read_only
    assert new_source.read_only

    # Ensure new tables did NOT modify the original source
    assert source.execute("SHOW TABLES").shape[0] == 1  # Only 'test' table in original source


def _spatial_source():
    """Build an in-memory DuckDBSource holding a native GEOMETRY table.

    Mirrors the ingest flow: WKB bytes -> ST_GeomFromWKB -> GEOMETRY column.
    Skips if the duckdb spatial extension cannot be loaded (needs network on
    first install).
    """
    if gpd is None:
        pytest.skip("geopandas is not installed")
    try:
        source = DuckDBSource(
            uri=':memory:',
            initializers=["INSTALL spatial;", "LOAD spatial;"],
            tables={'geo': 'SELECT * FROM geo_tbl'},
        )
    except Exception as e:  # pragma: no cover - environment dependent
        pytest.skip(f"duckdb spatial extension unavailable: {e}")
    gdf = gpd.GeoDataFrame(
        {
            'name': ['a', 'b'],
            'pop': [1, 2],
            'geometry': [
                Polygon([(0, 0), (1, 0), (1, 1)]),
                Polygon([(2, 0), (3, 0), (3, 1)]),
            ],
        },
        crs='EPSG:4326',
    )
    tmp = pd.DataFrame(
        {'name': gdf['name'], 'pop': gdf['pop'], 'geometry': gdf['geometry'].to_wkb()}
    )
    source._connection.register('geo_temp', tmp)
    source._connection.execute(
        'CREATE TABLE geo_tbl AS '
        'SELECT name, pop, ST_GeomFromWKB(geometry) AS geometry FROM geo_temp'
    )
    return source, gpd


def test_duckdb_geometry_returns_geodataframe():
    """A native GEOMETRY column round-trips to a GeoDataFrame without crashing."""
    source, gpd = _spatial_source()
    result = source.get('geo')
    assert isinstance(result, gpd.GeoDataFrame)
    assert 'geometry' in result.columns
    assert len(result) == 2
    assert result.geometry.notna().all()
    assert str(result.geometry.dtype) == 'geometry'


def _backend_source():
    return DuckDBSource(
        uri=':memory:',
        initializers=[
            "CREATE TABLE t AS SELECT i::BIGINT AS n, (i * 1.5) AS amount, "
            "(DATE '2020-01-01' + i::INTEGER) AS day, "
            "('c' || (i % 3)::VARCHAR) AS g FROM range(20) tbl(i)"
        ],
        tables={'t': 'SELECT * FROM t'},
    )


def test_native_fetch_builds_an_arrow_table_not_a_reader():
    """arrow() answers with a Table up to duckdb 1.3 and a RecordBatchReader
    from 1.4, and Pipeline.data takes only the Table."""
    pa = pytest.importorskip("pyarrow")

    source = _backend_source()
    source.dataframe_backend = 'pyarrow'
    fetched = source.fetch("SELECT * FROM t")
    assert isinstance(fetched, pa.Table)
    assert fetched.num_rows == 20


@pytest.mark.parametrize("backend", ["polars", "pyarrow"])
def test_native_fetch_matches_pandas(backend):
    """A frame DuckDB builds natively must hold what the pandas one holds."""
    pytest.importorskip(backend)
    from lumen.util import as_narwhals, as_pandas

    query = "SELECT * FROM t"
    native = _backend_source()
    native.dataframe_backend = backend
    fetched = native.fetch(query)
    assert as_narwhals(fetched).implementation.name.lower() == backend

    expected = _backend_source().fetch(query)
    # check_dtype is off on purpose. DuckDB types i*1.5 as DECIMAL, which
    # fetch_df widens to float64 while arrow and polars keep it a Decimal, and
    # a DATE comes back as datetime.date through arrow but datetime64 through
    # polars. The values are the same either way, which is what is asserted.
    pd.testing.assert_frame_equal(
        as_pandas(fetched).astype({'day': 'datetime64[us]'}),
        expected.astype({'day': 'datetime64[us]'}),
        check_dtype=False,
    )


@pytest.mark.parametrize("backend", ["polars", "pyarrow"])
def test_native_fetch_keeps_date_a_date(backend):
    """A DATE must stay a date, not silently become a string or a number.

    get fetches with date_as_object, so the pandas path yields datetime.date.
    DuckDB's own frames type the column Date and date32 respectively; both are
    real date types, and both have to carry the same days.
    """
    pytest.importorskip(backend)
    import narwhals.stable.v2 as nw

    native = _backend_source()
    native.dataframe_backend = backend
    frame = nw.from_native(native.fetch("SELECT * FROM t"))
    assert isinstance(frame.collect_schema()['day'], (nw.Date, nw.Datetime))

    expected = _backend_source().fetch("SELECT * FROM t")['day']
    assert [d.year for d in expected] == [2020] * 20
    days = frame.get_column('day').to_list()
    assert [dt.date(d.year, d.month, d.day) for d in days] == list(expected)


@pytest.mark.parametrize("backend", ["polars", "pyarrow"])
def test_from_df_native_frame_keeps_dtypes(backend):
    """A polars or Arrow frame goes in without a pandas detour."""
    pytest.importorskip(backend)
    import narwhals.stable.v2 as nw

    data = {
        'i': [1, 2, None], 'f': [0.5, None, 2.5], 's': ['a', None, 'c'],
        'b': [True, False, None], 'd': [dt.date(2020, 1, d) for d in (1, 2, 3)],
    }
    frame = nw.from_dict(data, backend=backend)
    source = DuckDBSource.from_df({'t': frame.to_native()})
    source.dataframe_backend = backend

    fetched = nw.from_native(source.fetch("SELECT * FROM t"))
    assert fetched.collect_schema() == frame.collect_schema()
    assert fetched.rows() == frame.rows()


def test_from_spec_restores_frame_and_pipeline_mirrors():
    base = DuckDBSource.from_df({'base': pd.DataFrame({'x': [1, 2, 3]})})
    source = DuckDBSource(
        uri=':memory:',
        mirrors={'people': pd.DataFrame({'name': ['a', 'b']}), 'piped': Pipeline(source=base, table='base')},
        tables={'people': 'SELECT * FROM people', 'piped': 'SELECT * FROM piped'},
    )
    restored = DuckDBSource.from_spec(yaml.safe_load(yaml.dump(source.to_spec())))
    assert list(restored.get('people')['name']) == ['a', 'b']
    assert list(restored.get('piped')['x']) == [1, 2, 3]


def test_from_spec_restores_a_source_table_mirror():
    # JSON turns the (source, table) tuple into a list, as YAML does
    base = DuckDBSource.from_df({'base': pd.DataFrame({'x': [1, 2, 3]})})
    source = DuckDBSource(uri=':memory:', mirrors={'copy': (base, 'base')}, tables={'copy': 'SELECT * FROM copy'})
    restored = DuckDBSource.from_spec(json.loads(json.dumps(source.to_spec())))
    assert list(restored.get('copy')['x']) == [1, 2, 3]


def _sql_geometry_source():
    """A GEOMETRY table built in SQL alone, so no geopandas is needed.

    The geopandas-backed _spatial_source skips wherever geopandas is absent,
    which is every environment in pixi.toml, so a test written against it
    never runs. The rule under test here holds without it.
    """
    try:
        return DuckDBSource(
            uri=':memory:',
            initializers=[
                "INSTALL spatial;", "LOAD spatial;",
                "CREATE TABLE geo_tbl AS SELECT 'a' AS name, ST_Point(0, 0) AS geometry "
                "UNION ALL SELECT 'b', ST_Point(1, 1)",
            ],
            tables={'geo': 'SELECT * FROM geo_tbl'},
        )
    except Exception as e:  # pragma: no cover - needs network on first install
        pytest.skip(f"duckdb spatial extension unavailable: {e}")


@pytest.mark.parametrize("backend", ["polars", "pyarrow"])
def test_native_fetch_geometry_stays_pandas(backend):
    """Geometry has no narwhals dtype, so it must not leave pandas at all.

    Not merely 'is not fetched natively': converting the pandas frame after
    fetching it is just as bad, because the column comes out the far side as
    opaque bytes, drops from the schema, and renders a blank map with nothing
    raising.
    """
    pytest.importorskip(backend)
    source = _sql_geometry_source()
    source.dataframe_backend = backend
    result = source.get('geo')
    assert isinstance(result, pd.DataFrame)
    assert 'geometry' in result.columns
    assert 'geometry' in source.get_schema('geo')


def test_native_fetch_geometry_returns_geodataframe():
    """With geopandas present the geometry column is still a real geometry."""
    pytest.importorskip("polars")
    source, gpd = _spatial_source()
    source.dataframe_backend = 'polars'
    result = source.get('geo')
    assert isinstance(result, gpd.GeoDataFrame)
    assert str(result.geometry.dtype) == 'geometry'


def test_duckdb_geometry_crs_read_from_column_type(tmp_path):
    """ST_Read reports a CRS-carrying column as GEOMETRY('EPSG:4326'), so the
    type must be matched by prefix and the CRS taken from it."""
    if gpd is None:
        pytest.skip("geopandas is not installed")
    path = tmp_path / 'shapes.geojson'
    gpd.GeoDataFrame(
        {'name': ['a']},
        geometry=[Polygon([(0, 0), (1, 0), (1, 1)])],
        crs='EPSG:4326',
    ).to_file(path, driver='GeoJSON')
    try:
        source = DuckDBSource(
            uri=':memory:',
            initializers=["INSTALL spatial;", "LOAD spatial;"],
            tables={'geo': f"SELECT * FROM ST_Read('{path}')"},
        )
    except Exception as e:  # pragma: no cover - environment dependent
        pytest.skip(f"duckdb spatial extension unavailable: {e}")

    result = source.get('geo')
    assert isinstance(result, gpd.GeoDataFrame)
    assert result.crs.to_epsg() == 4326


def test_duckdb_geometry_crs_none_by_default():
    """Without geometry_crs set the CRS stays None (WKB carries none); no regression."""
    source, gpd = _spatial_source()
    assert source.get('geo').crs is None


def test_duckdb_geometry_crs_preserved():
    """geometry_crs is reapplied when rebuilding the GeoDataFrame."""
    source, gpd = _spatial_source()
    source.geometry_crs = 'EPSG:4326'
    result = source.get('geo')
    assert result.crs is not None
    assert result.crs.to_epsg() == 4326


def test_duckdb_geometry_crs_propagates_to_derived_source():
    """A source created via create_sql_expr_source keeps geometry_crs."""
    source, gpd = _spatial_source()
    source.geometry_crs = 'EPSG:4326'
    derived = source.create_sql_expr_source(
        {'geo2': 'SELECT * FROM geo'}, materialize=False
    )
    assert derived.geometry_crs == 'EPSG:4326'
    assert derived.get('geo').crs.to_epsg() == 4326


def _geo_frame():
    if gpd is None:
        pytest.skip("geopandas is not installed")
    return gpd.GeoDataFrame(
        {'name': ['a', 'b']},
        geometry=[
            Polygon([(0, 0), (1, 0), (1, 1)]),
            Polygon([(2, 0), (3, 0), (3, 1)]),
        ],
        crs='EPSG:4326',
    )


def _skip_if_spatial_unavailable(e: Exception):
    # pragma: no cover - needs network on first install
    if 'spatial' in str(e).lower():
        pytest.skip(f"duckdb spatial extension unavailable: {e}")
    raise e


def test_duckdb_from_df_geodataframe_keeps_crs():
    """A GeoDataFrame handed to from_df lands as a native GEOMETRY table and
    keeps its CRS through the WKB roundtrip. DuckDB's pandas scanner rejects
    the geometry dtype outright, so this previously raised."""
    gdf = _geo_frame()
    try:
        source = DuckDBSource.from_df(tables={'geo': gdf})
    except duckdb.Error as e:
        _skip_if_spatial_unavailable(e)
    result = source.get('geo')
    assert isinstance(result, gpd.GeoDataFrame)
    # the CRS travels on the GEOMETRY('EPSG:4326') column type, not the
    # source-wide fallback param
    assert source.geometry_crs is None
    assert result.crs.to_epsg() == 4326


def test_duckdb_from_df_geodataframes_keep_distinct_crs():
    """Each ingested table records its own CRS on the column type, so two
    tables with different CRS do not share one source-wide label."""
    gdf = _geo_frame()
    try:
        source = DuckDBSource.from_df(
            tables={'wgs': gdf, 'mercator': gdf.to_crs('EPSG:3857')}
        )
    except duckdb.Error as e:
        _skip_if_spatial_unavailable(e)
    assert source.get('wgs').crs.to_epsg() == 4326
    assert source.get('mercator').crs.to_epsg() == 3857


def test_duckdb_ingest_flips_between_geometry_and_plain():
    """Re-ingesting under the same name may flip between the view a plain
    frame gets and the table a geometry frame needs (e.g. a mirrored Pipeline
    update gaining or losing geometry); neither direction may raise."""
    gdf = _geo_frame()
    try:
        source = DuckDBSource.from_df(tables={'geo': gdf})
    except duckdb.Error as e:
        _skip_if_spatial_unavailable(e)
    source._ingest_table('geo', pd.DataFrame({'name': ['a']}))  # table -> view
    assert list(source.execute('SELECT * FROM geo').columns) == ['name']
    source._ingest_table('geo', gdf)  # view -> table
    assert source.execute('SELECT * FROM geo').crs.to_epsg() == 4326


def test_duckdb_geometry_ingest_quotes_identifiers():
    """Identifiers with embedded quotes survive the ingest SQL."""
    gdf = _geo_frame().rename(columns={'name': 'na"me'})
    try:
        source = DuckDBSource.from_df(tables={'geo': gdf})
    except duckdb.Error as e:
        _skip_if_spatial_unavailable(e)
    result = source.get('geo')
    assert 'na"me' in result.columns
    assert result.crs.to_epsg() == 4326


def test_duckdb_geodataframe_mirror_keeps_crs():
    """A GeoDataFrame mirror lands as a native GEOMETRY table and keeps its
    CRS."""
    gdf = _geo_frame()
    try:
        source = DuckDBSource(
            uri=':memory:', mirrors={'geo': gdf}, tables={'geo': 'SELECT * FROM geo'}
        )
    except duckdb.Error as e:
        _skip_if_spatial_unavailable(e)
    result = source.get('geo')
    assert isinstance(result, gpd.GeoDataFrame)
    assert result.crs.to_epsg() == 4326


def test_duckdb_get_schema_geometry_no_distinct():
    """get_schema on a geometry table returns a geospatial marker and does not
    run DISTINCT/min-max on the geometry column."""
    source, gpd = _spatial_source()
    schema = source.get_schema('geo')
    assert schema['geometry']['format'] == 'geometry'
    assert 'enum' not in schema['geometry']
    assert 'inclusiveMinimum' not in schema['geometry']
    # non-geometry columns still summarised as usual
    assert schema['pop']['inclusiveMinimum'] == 1
    assert schema['pop']['inclusiveMaximum'] == 2


def test_file_table_key_survives_normalization(tmp_path):
    """A registered file-based table must be findable by its own name.

    File-based keys were normalized with a bare non-word substitution while
    every lookup goes through ``normalize_table``, which also strips leading
    and trailing underscores. An absolute path starts with a separator and so
    produced a leading underscore, leaving the source unable to resolve the
    table it had just registered. That broke ``lumen-ai serve /abs/path.csv``
    for any absolute path.
    """
    csv = tmp_path / "sales.csv"
    pd.DataFrame({"region": ["North", "South"], "revenue": [10, 20]}).to_csv(csv, index=False)

    source = DuckDBSource(tables={str(csv): str(csv)}, uri=":memory:")

    (table,) = source.get_tables()
    assert not table.startswith("_")
    assert source.normalize_table(table) in source.tables
    assert len(source.get(table)) == 2


@pytest.fixture
def table_function_source(tmp_path):
    orders, refunds = tmp_path / "orders.csv", tmp_path / "refunds.json"
    pd.DataFrame({"order_id": [1, 2, 3], "status": ["paid", "paid", "cancelled"]}).to_csv(orders, index=False)
    refunds.write_text('[{"order_id": 1, "refund": 5}, {"order_id": 3, "refund": 7}]')
    return DuckDBSource(uri=":memory:", tables={
        "orders": f"read_csv('{orders}')",
        "refunds": f"read_json_auto('{refunds}')",
    })


def test_table_function_expression_is_queryable_by_name(table_function_source):
    assert table_function_source.tables["orders"].startswith("read_csv(")
    result = table_function_source.execute("SELECT COUNT(*) AS n FROM orders WHERE status = 'paid'")
    assert result["n"].tolist() == [2]


def test_table_function_with_keyword_arguments_is_read(tmp_path):
    path = tmp_path / "orders.csv"
    path.write_text("order_id,amount\n1,10\n2,NA\n")
    source = DuckDBSource(uri=":memory:", tables={"orders": f"read_csv('{path}', nullstr='NA')"})
    result = source.get("orders")
    assert result["amount"].isna().tolist() == [False, True]
    assert list(source.get_metadata("orders")["columns"]) == ["order_id", "amount"]


def test_sql_expr_source_joins_table_functions_by_name(table_function_source):
    sql = "SELECT o.order_id, r.refund FROM orders o JOIN refunds r USING (order_id) ORDER BY o.order_id"
    derived = table_function_source.create_sql_expr_source({"joined": sql})
    assert derived.get("joined").values.tolist() == [[1, 5], [3, 7]]


def test_missing_table_outside_the_source_raises_original_error(table_function_source):
    with pytest.raises(duckdb.CatalogException, match="nope"):
        table_function_source.create_sql_expr_source({"bad": "SELECT * FROM nope JOIN orders USING (order_id)"})


def test_failed_view_creation_is_logged(tmp_path, caplog):
    DuckDBSource(uri=":memory:", tables={"orders": f"read_csv('{tmp_path / 'missing.csv'}')"})
    assert "could not create a view for table 'orders'" in caplog.text


def test_missing_table_resolves_case_insensitively():
    source = DuckDBSource(uri=":memory:", tables={"orders": "SELECT 1 AS id"})
    source._connection.execute("DROP VIEW orders")
    with pytest.raises(duckdb.CatalogException) as excinfo:
        source.execute("SELECT * FROM ORDERS")
    assert source.missing_table(excinfo.value) == "orders"
    assert source.missing_table(ValueError("Table with name orders does not exist!")) is None


@pytest.mark.parametrize("timeout", [0, 0.1])
async def test_execute_with_timeout_interrupts_the_query(timeout):
    source = DuckDBSource(uri=":memory:")
    connection, cursors = source._connection, []

    class RecordingConnection:
        def cursor(self):
            cursors.append(connection.cursor())
            return cursors[-1]

    source._connection = RecordingConnection()
    slow = "SELECT COUNT(*) AS n FROM range(100000000) a, range(100000000) b"
    with pytest.raises(QueryTimeoutError, match=f"{timeout} seconds"):
        await source.execute_with_timeout(slow, timeout)
    # The worker has returned and closed every cursor it opened. A worker
    # starting after its deadline opens none, which a zero timeout always is.
    for cursor in cursors:
        with pytest.raises(duckdb.ConnectionException):
            cursor.execute("SELECT 1")
    if timeout == 0:
        assert cursors == []
    assert (await source.execute_with_timeout("SELECT 1 AS n", 1, fetch=True))["n"].tolist() == [1]


async def test_cancelling_a_query_waits_for_the_worker_still_opening_its_cursor():
    source = DuckDBSource(uri=":memory:")
    bind, binding, cursors = source._bind_definitions, threading.Event(), []

    def slow_bind(cursor, sql, reused=False):
        cursors.append(cursor)
        binding.set()
        time.sleep(0.1)
        return bind(cursor, sql, reused)

    source._bind_definitions = slow_bind
    query = asyncio.ensure_future(source.execute_with_timeout("SELECT 1 AS n", None))
    assert await asyncio.to_thread(binding.wait, 10)
    query.cancel()
    with pytest.raises(asyncio.CancelledError):
        await query
    with pytest.raises(duckdb.ConnectionException):
        cursors[0].execute("SELECT 1")


def _crs_source(crs="EPSG:4326"):
    if gpd is None:
        pytest.skip("geopandas is not installed")
    from shapely.geometry import Point
    places = gpd.GeoDataFrame({"name": ["a"]}, geometry=[Point(13.4, 52.5)], crs=crs)
    return DuckDBSource.from_df({"places": places})


@pytest.mark.parametrize("query, epsg", [
    # DuckDB drops the CRS through ST_Transform, so the target stands in
    ("SELECT ST_Transform(geometry, 'EPSG:4326', 'EPSG:3857', always_xy := true) AS geometry FROM places", 3857),
    ("SELECT * FROM (SELECT ST_Transform(geometry, 'EPSG:4326', 'EPSG:6933', always_xy := true) AS geometry FROM places)", 6933),
    # A built geometry takes the one CRS the source's geometry shares
    ("SELECT ST_Point(10, 50) AS geometry", 4326),
    ("SELECT ST_Buffer(geometry, 1) AS geometry FROM places", 4326),
], ids=["transform", "transform-in-subquery", "constructed", "kept"])
def test_result_geometry_keeps_a_crs(query, epsg):
    assert _crs_source().execute(query).crs.to_epsg() == epsg


def test_result_geometry_crs_is_left_unset_when_ambiguous():
    source = _crs_source()
    query = (
        "SELECT * FROM (SELECT ST_Transform(geometry, 'EPSG:4326', 'EPSG:3857', always_xy := true) AS geometry FROM places "
        "UNION ALL SELECT ST_Transform(geometry, 'EPSG:4326', 'EPSG:6933', always_xy := true) FROM places)"
    )
    assert source.execute(query).crs is None


def test_spheroid_functions_run_on_a_spatial_source_whatever_the_duckdb_version():
    # DuckDB 2.0 raises from them until the axis order is set; Lumen keeps (lat, lon)
    source = DuckDBSource(uri=":memory:", initializers=["INSTALL spatial;", "LOAD spatial;"])
    triangle = "ST_GeomFromText('POLYGON((13 52, 14 52, 14 53, 13 52))')"
    area = source.execute(f"SELECT ST_Area_Spheroid(ST_FlipCoordinates({triangle})) AS a")["a"].iloc[0]
    assert 3.70e9 < area < 3.86e9


@pytest.fixture
def described_source():
    return DuckDBSource.from_df({"orders": pd.DataFrame({"amount": [1.0, 2.0], "status": ["paid", "open"]})})


def test_describe_sets_table_and_column_descriptions(described_source):
    assert described_source.describe("orders", "One row per order", columns={"amount": "Order value in EUR"}) is described_source
    metadata = described_source.get_metadata("orders")
    assert metadata["description"] == "One row per order"
    assert metadata["columns"]["amount"]["description"] == "Order value in EUR"
    assert metadata["columns"]["amount"]["data_type"]  # the generated keys stay


def test_describe_again_replaces_the_text(described_source):
    described_source.describe("orders", columns={"amount": "Old"})
    described_source.describe("orders", columns={"amount": {"description": "New"}})
    assert described_source.get_metadata("orders")["columns"]["amount"]["description"] == "New"


def test_describe_rejects_unknown_tables_and_columns(described_source):
    with pytest.raises(ValueError, match="the tables are"):
        described_source.describe("missing", "x")
    with pytest.raises(ValueError, match=r"No column \['amnt'\] in 'orders'; it has \['amount', 'status'\]"):
        described_source.describe("orders", columns={"amnt": "x"})


def test_describe_wins_over_a_description_the_database_has(described_source):
    generated = described_source.get_metadata("orders")
    generated["description"] = "From the database"
    with patch.object(type(described_source), "_get_table_metadata", return_value={"orders": generated}):
        described_source._metadata_cache = {}
        described_source.describe("orders", "Mine")
        assert described_source.get_metadata("orders")["description"] == "Mine"


@pytest.mark.parametrize('disk', [False, True])
def test_describe_keeps_the_data_cache(duckdb_file_source, tmp_path, disk):
    source = duckdb_file_source
    if disk:
        source.cache_dir = str(tmp_path)
    with patch.object(source, 'fetch', wraps=source.fetch) as fetch:
        rows = source.get('test', name='Alice')
        schema = source.get_schema('test')
        source.describe('test', 'Customers')
        if disk:
            source._cache.clear()
            source._schema_cache.clear()
        pd.testing.assert_frame_equal(source.get('test', name='Alice'), rows)
        fetch.assert_called_once()
        with patch.object(source, '_get_schema_stats', side_effect=AssertionError('unexpected schema load')):
            assert source.get_schema('test') == schema
    assert source.get_metadata('test')['description'] == 'Customers'


def test_annotation_assignment_replaces_disk_metadata(duckdb_file_source, tmp_path):
    source = duckdb_file_source
    source.cache_dir = str(tmp_path)
    source.get_metadata('test')
    source.descriptions = {'test': {'description': 'Customers'}}
    assert source.get_metadata('test')['description'] == 'Customers'
    assert len(list(tmp_path.glob('*_metadata.json'))) == 1

    source.param.update(descriptions={}, metadata={'test': {'description': 'Contacts'}})
    assert source.get_metadata('test')['description'] == 'Contacts'
    assert len(list(tmp_path.glob('*_metadata.json'))) == 1


def test_describe_survives_a_round_trip_through_the_spec(described_source):
    generated = described_source.get_metadata("orders")
    generated["description"] = "From the database"
    described_source.describe("orders", "Mine", columns={"amount": "Order value in EUR"})
    restored = DuckDBSource.from_spec(described_source.to_spec())
    with patch.object(DuckDBSource, "_get_table_metadata", return_value={"orders": generated}):
        metadata = restored.get_metadata("orders")
    assert metadata["description"] == "Mine"
    assert metadata["columns"]["amount"]["description"] == "Order value in EUR"


def test_sources_sharing_a_connection_create_its_views_once(caplog):
    from concurrent.futures import ThreadPoolExecutor

    source = DuckDBSource(uri=":memory:", tables={"orders": "SELECT * FROM (VALUES (1), (2)) AS t(amount)"})

    def derive(i):
        derived = source.create_sql_expr_source({"big": "SELECT * FROM orders WHERE amount > 1"}, materialize=False)
        return derived.execute('SELECT COUNT(*) FROM "big"').iloc[0, 0]

    with caplog.at_level("WARNING"), ThreadPoolExecutor(8) as pool:
        assert set(pool.map(derive, range(64))) == {1}
    assert "could not create a view" not in caplog.text
    own = DuckDBSource(uri=":memory:", tables={"orders": "SELECT 1 AS amount"})
    assert source.create_sql_expr_source({})._views is source._views
    assert own._views is not source._views


def test_duckdb_source_lock_down_confines_queries_to_its_directories(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "own").mkdir()
    (tmp_path / "own" / "sales.csv").write_text("region,revenue\nNorth,1\n")
    (tmp_path / "private.csv").write_text("secret\nyes\n")
    source = DuckDBSource(uri=":memory:", tables={"sales": "own/sales.csv"})
    source.lock_down(["own"])
    derived = source.create_sql_expr_source({"north": "SELECT * FROM sales WHERE region = 'North'"})

    assert source.get("sales")["revenue"].tolist() == [1]
    assert derived.get("north")["region"].tolist() == ["North"]
    for sql in (
        "SELECT * FROM read_csv('private.csv')",
        f"SELECT * FROM read_csv('{tmp_path / 'private.csv'}')",
        "SELECT * FROM read_csv('own/../private.csv')",
        f"ATTACH '{tmp_path / 'other.db'}'",
        "LOAD httpfs",
        "SET allowed_directories = ['/']",
    ):
        with pytest.raises((duckdb.PermissionException, duckdb.InvalidInputException)):
            derived.execute(sql)


def test_duckdb_source_lock_down_keeps_the_temp_directory_closed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "own").mkdir()
    (tmp_path / ".tmp").mkdir()
    (tmp_path / ".tmp" / "secret.csv").write_text("secret\nyes\n")
    source = DuckDBSource(uri=":memory:", tables={"x": "SELECT 1 AS a"})
    source.lock_down(["own"])
    for sql in ("SELECT * FROM read_csv('.tmp/secret.csv')", "COPY (SELECT 1 AS x) TO '.tmp/out.csv'"):
        with pytest.raises(duckdb.PermissionException):
            source.execute(sql)
    assert not (tmp_path / ".tmp" / "out.csv").exists()


@pytest.mark.parametrize("directories", ["own", b"own", Path("own")])
def test_duckdb_source_lock_down_refuses_a_single_path(directories):
    with pytest.raises(TypeError, match="list of directories"):
        DuckDBSource(uri=":memory:").lock_down(directories)


@pytest.mark.parametrize("directory", ["", "  "])
def test_duckdb_source_lock_down_refuses_an_empty_path(directory):
    with pytest.raises(ValueError, match="empty directory"):
        DuckDBSource(uri=":memory:").lock_down([directory])


def _views_on(source):
    with source._connection.cursor() as cursor:
        return sorted(name for (name,) in cursor.execute("SELECT view_name FROM duckdb_views() WHERE NOT internal").fetchall())


@pytest.mark.parametrize("materialize", [False, True])
def test_derived_sources_add_nothing_to_the_connection(materialize):
    import gc
    source = DuckDBSource(uri=":memory:", tables={"orders": "SELECT * FROM range(10) AS t(id)"})
    for i in range(5):
        derived = source.create_sql_expr_source(
            {f"answer{'_result' * i}": f"SELECT id FROM orders WHERE id > {i}"}, materialize=materialize
        )
        # A query naming the derived table reads it directly
        assert derived.execute(f"SELECT COUNT(*) AS n FROM answer{'_result' * i}")["n"].tolist() == [9 - i]
        del derived
    gc.collect()
    assert _views_on(source) == ["orders"]
    with source._connection.cursor() as cursor:
        assert cursor.execute("SHOW TABLES").fetchall() == [("orders",)]


def test_sibling_results_of_one_name_read_their_own_definitions():
    source = DuckDBSource(uri=":memory:", tables={"orders": "SELECT * FROM range(10) AS t(id)"})
    first = source.create_sql_expr_source({"answer": "SELECT 1 AS v"}, materialize=False)
    second = source.create_sql_expr_source({"answer": "SELECT 2 AS v"}, materialize=False)
    barrier = Barrier(8)

    def read(i):
        barrier.wait()
        sibling = (first, second)[i % 2]
        return i % 2, sibling.execute("SELECT v FROM answer")["v"].tolist(), sibling.get("answer")["v"].tolist()

    with ThreadPoolExecutor(8) as pool:
        for which, named, got in pool.map(read, range(64)):
            assert named == got == [which + 1]


def test_derived_results_chain_through_named_reads():
    source = DuckDBSource(uri=":memory:", tables={"orders": "SELECT * FROM range(10) AS t(id)"})
    first = source.create_sql_expr_source({"big": "SELECT id FROM orders WHERE id > 4"}, materialize=False)
    second = first.create_sql_expr_source({"bigger": "SELECT id FROM big WHERE id > 7"}, materialize=False)
    assert second.execute("SELECT COUNT(*) AS n FROM bigger")["n"].tolist() == [2]
    assert second.get("big")["id"].tolist() == [5, 6, 7, 8, 9]
    # A result redefining a table of the source reads the table it replaces
    narrowed = first.create_sql_expr_source({"orders": "SELECT id FROM orders WHERE id < 2"}, materialize=False)
    assert narrowed.execute("SELECT COUNT(*) AS n FROM orders")["n"].tolist() == [2]
    assert source.execute("SELECT COUNT(*) AS n FROM orders")["n"].tolist() == [10]


def test_materialized_result_is_a_stable_snapshot():
    source = DuckDBSource(uri=":memory:")
    source._connection.execute("CREATE TABLE base AS SELECT * FROM range(3) AS t(id)")
    source.tables = {"base": "SELECT * FROM base"}
    derived = source.create_sql_expr_source({
        "sample": "SELECT random() AS r", "counted": "SELECT COUNT(*) AS n FROM base",
    })
    first = derived.execute("SELECT r FROM sample")["r"].tolist()
    assert derived.execute("SELECT r FROM sample")["r"].tolist() == first
    assert derived.get("sample")["r"].tolist() == first
    source._connection.execute("INSERT INTO base VALUES (3), (4)")
    assert derived.get("counted")["n"].tolist() == [3]
    assert derived.execute("SELECT n FROM counted")["n"].tolist() == [3]
    # A source derived from it reads the same snapshot, unless it redefines the table
    assert derived.create_sql_expr_source({}, materialize=False).get("sample")["r"].tolist() == first
    redefined = derived.create_sql_expr_source({"counted": "SELECT COUNT(*) AS n FROM base"}, materialize=False)
    assert redefined.get("counted")["n"].tolist() == [5]


def test_materialized_result_on_a_read_only_database(duckdb_file_source):
    derived = duckdb_file_source.create_sql_expr_source({"named": "SELECT name FROM test WHERE id > 1"})
    assert derived.get("named")["name"].tolist() == ["Bob", "Charlie"]
    assert derived.execute("SELECT COUNT(*) AS n FROM named")["n"].tolist() == [2]
    assert duckdb_file_source.execute("SHOW TABLES").shape[0] == 1


def test_derived_source_on_a_user_supplied_connection_leaves_it_open_and_unchanged():
    connection = duckdb.connect()
    connection.execute("CREATE TABLE base AS SELECT * FROM range(4) AS t(id)")
    source = DuckDBSource(_connection=connection, tables={"base": "SELECT * FROM base"})
    derived = source.create_sql_expr_source({"odd": "SELECT id FROM base WHERE id % 2 = 1"}, materialize=False)
    assert derived.get("odd")["id"].tolist() == [1, 3]
    derived.close()
    source.close()
    assert connection.execute("SELECT view_name FROM duckdb_views() WHERE NOT internal").fetchall() == []
    assert connection.execute("SELECT COUNT(*) FROM base").fetchone() == (4,)


def test_derived_source_reads_file_views(sample_csv_files):
    source = DuckDBSource(uri=":memory:", tables={"customers": os.path.join(sample_csv_files["dir"], "customers.csv")})
    derived = source.create_sql_expr_source({"names": "SELECT name FROM customers WHERE id > 1"}, materialize=False)
    assert derived.execute("SELECT COUNT(*) AS n FROM names")["n"].tolist() == [2]
    assert _views_on(source) == ["customers"]


def test_derived_sources_share_one_mirror_subscription():
    import gc
    pipe = Pipeline(source=DuckDBSource.from_df({"t": pd.DataFrame({"a": [1, 2, 3]})}), table="t")
    mirror = DuckDBSource(uri=":memory:", tables={"t": "SELECT * FROM t"}, mirrors={"t": pipe})
    watchers = len(pipe.param.watchers["data"]["value"])
    children = [
        mirror.create_sql_expr_source({"result": f"SELECT * FROM t LIMIT {i}"}, materialize=False) for i in range(8)
    ]
    kept = children[0]
    del children
    gc.collect()
    assert len(pipe.param.watchers["data"]["value"]) == watchers
    with patch.object(DuckDBSource, "_ingest_table", wraps=mirror._ingest_table) as ingest:
        pipe.data = pd.DataFrame({"a": [4, 5]})
    assert ingest.call_count == 1
    assert kept.get("t")["a"].tolist() == [4, 5]
    assert kept.execute("SELECT COUNT(*) AS n FROM result")["n"].tolist() == [0]
    kept.close()
    mirror.close()
    assert len(pipe.param.watchers["data"]["value"]) == watchers - 1


@pytest.mark.parametrize("materialize", [False, True])
def test_derived_table_named_in_another_case_is_read_by_any_spelling(materialize):
    source = DuckDBSource(uri=":memory:", tables={"orders": "SELECT * FROM range(3) AS t(id)"})
    derived = source.create_sql_expr_source({"Big_Orders": "SELECT id FROM orders WHERE id > 0"}, materialize=materialize)
    assert derived.execute("SELECT COUNT(*) AS n FROM big_orders")["n"].tolist() == [2]
    assert derived.execute('SELECT COUNT(*) AS n FROM "BIG_ORDERS"')["n"].tolist() == [2]
    assert _views_on(source) == ["orders"]


SLOW_DUCKDB_QUERY = "SELECT COUNT(*) AS n FROM range(100000000) a, range(100000000) b"


@pytest.mark.parametrize("timeout", [0, 0.05])
def test_execute_with_deadline_interrupts_in_the_calling_thread(timeout):
    source = DuckDBSource(uri=":memory:")
    started = threading.active_count()
    begin = time.monotonic()
    with pytest.raises(QueryTimeoutError, match=re.escape(f"{timeout} seconds")):
        source.execute_with_deadline(SLOW_DUCKDB_QUERY, timeout)
    assert time.monotonic() - begin < 1
    # One interrupt thread for the process at most, none per query
    for _ in range(5):
        with pytest.raises(QueryTimeoutError):
            source.execute_with_deadline(SLOW_DUCKDB_QUERY, 0.01)
    assert threading.active_count() <= started + 1
    assert source.execute_with_deadline("SELECT 1 AS n", 1)["n"].tolist() == [1]


def test_execute_with_deadline_leaves_concurrent_queries_running():
    source = DuckDBSource(uri=":memory:", tables={"t": "SELECT * FROM range(1000) AS r(i)"})
    barrier = Barrier(4)

    def run(i):
        barrier.wait()
        if i == 0:
            with pytest.raises(QueryTimeoutError):
                source.execute_with_deadline(SLOW_DUCKDB_QUERY, 0.05)
            return None
        time.sleep(0.02)
        return source.execute_with_deadline("SELECT COUNT(*) AS n FROM t, range(2000)", 30)["n"].tolist()

    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(run, range(4)))[1:] == [[2000000]] * 3


async def test_cancelling_execute_with_timeout_interrupts_the_query():
    source = DuckDBSource(uri=":memory:")
    task = asyncio.ensure_future(source.execute_with_timeout(SLOW_DUCKDB_QUERY, None))
    await asyncio.sleep(0.1)
    begin = time.monotonic()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # The worker returns soon after, freeing its thread and cursor
    assert (await source.execute_with_timeout("SELECT 1 AS n", 1))["n"].tolist() == [1]
    assert time.monotonic() - begin < 1


@pytest.mark.parametrize("derived", [False, True])
def test_close_interrupts_statements_still_running_on_the_connection(derived):
    source = DuckDBSource(uri=":memory:")
    reader = source.create_sql_expr_source({}, materialize=False) if derived else source
    errors = []

    def run():
        try:
            reader.execute(SLOW_DUCKDB_QUERY)
        except Exception as e:
            errors.append(e)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    time.sleep(0.2)
    begin = time.monotonic()
    source.close()
    assert time.monotonic() - begin < 1
    thread.join(5)
    assert not thread.is_alive()
    assert len(errors) == 1 and isinstance(errors[0], duckdb.Error)


@pytest.mark.parametrize("dtype, value, snapshot", [
    ("INTEGER", "1", True),
    ("DECIMAL(10,2)", "1.5", True),
    ("TIMESTAMP WITH TIME ZONE", "'2020-01-01'", True),
    ("INTERVAL", "'1 day'", True),
    ("STRUCT(x INTEGER, y VARCHAR[])", "{'x': 1, 'y': ['a']}", True),
    ("INTEGER[2]", "[1, 2]", True),
    ("MAP(VARCHAR, INTEGER)", "MAP {'k': 1}", True),
    ("HUGEINT", "1", False),
    ("UUID", "'00000000-0000-0000-0000-000000000001'", False),
    ("JSON", "'{}'", False),
    ("ENUM('b', 'a')", "'a'", False),
    ("TIME WITH TIME ZONE", "'10:00:00+01'", False),
    ("BIT", "'101'", False),
    ("STRUCT(x HUGEINT)", "{'x': 1}", False),
])
def test_materialized_result_keeps_column_types(dtype, value, snapshot):
    source = DuckDBSource(uri=":memory:")
    derived = source.create_sql_expr_source({"answer": f"SELECT {value}::{dtype} AS c"})
    # A type Arrow would change leaves the table read from its query
    assert ("answer" in derived._snapshots) is snapshot
    expected = source.execute(f"SELECT typeof({value}::{dtype}) AS t")["t"].tolist()
    assert derived.execute("SELECT typeof(c) AS t FROM answer")["t"].tolist() == expected


def test_materialized_geometry_result_stays_a_geodataframe():
    source, gpd = _spatial_source()
    derived = source.create_sql_expr_source({"answer": "SELECT name, geometry FROM geo_tbl WHERE pop > 1"})
    assert derived.execute("SELECT typeof(geometry) AS t FROM answer")["t"].str.startswith("GEOMETRY").all()
    assert isinstance(derived.get("answer"), gpd.GeoDataFrame)


@pytest.mark.parametrize("materialize", [False, True])
def test_relation_reads_derived_tables(materialize):
    source = DuckDBSource(uri=":memory:", tables={"orders": "SELECT * FROM range(10) AS t(id)"})
    first = source.create_sql_expr_source({"big": "SELECT id FROM orders WHERE id > 4"}, materialize=materialize)
    second = first.create_sql_expr_source({"bigger": "SELECT id FROM big WHERE id > 7"}, materialize=materialize)
    for derived, table, expected in [(first, "big", [5, 6, 7, 8, 9]), (second, "bigger", [8, 9]), (second, "big", [5, 6, 7, 8, 9])]:
        relation = derived.relation(derived.get_sql_expr(table))
        assert sorted(relation.df()["id"].tolist()) == expected
    assert _views_on(source) == ["orders"]


def test_relation_reads_the_current_definitions():
    source = DuckDBSource(uri=":memory:", tables={"orders": "SELECT * FROM range(10) AS t(id)"})

    def counts(reader, table):
        sql = f"SELECT COUNT(*) AS n FROM {table}"
        return reader.relation(sql).limit(1).fetchall()[0][0], reader.execute(sql)["n"][0]

    assert counts(source, "orders") == (10, 10)
    source.tables = {"orders": "SELECT * FROM range(5) AS t(id)"}
    assert counts(source, "orders") == (5, 5)
    derived = source.create_sql_expr_source({"big": "SELECT id FROM orders WHERE id > 2"}, materialize=False)
    assert counts(derived, "big") == (2, 2)
    # The view bound for an earlier relation does not outlive its definition
    source.tables = {"orders": "SELECT * FROM range(10) AS t(id)"}
    assert counts(source, "orders") == (10, 10)


def test_graphic_walker_reads_a_materialized_derived_table():
    from lumen.views.base import GraphicWalker
    source = DuckDBSource(uri=":memory:", tables={"orders": "SELECT * FROM range(10) AS t(id)"})
    derived = source.create_sql_expr_source({"answer": "SELECT id FROM orders WHERE id > 7"})
    view = GraphicWalker(pipeline=Pipeline(source=derived, table="answer"))
    assert sorted(view._get_params()["object"].df()["id"].tolist()) == [8, 9]


def _edit_in_place(pipeline):
    pipeline.data.loc[0, 'amount'] = 1
    pipeline.param.trigger('data')


def _restore(pipeline):
    original = pipeline.data
    edited = original.copy()
    edited['amount'] = 1
    pipeline.data = edited
    pipeline.data = original


@pytest.mark.parametrize('update', [
    _edit_in_place,
    _restore,
    lambda pipeline: setattr(pipeline, 'data', pd.DataFrame({'amount': pd.Series([10, 20, 5], dtype=object)})),
    lambda pipeline: setattr(pipeline, 'data', pd.DataFrame({'amount': [10, 20, 5]}, dtype='int32')),
], ids=['trigger', 'restore', 'object', 'retyped'])
def test_a_mirrored_pipeline_is_read_as_it_is_now(update):
    upstream = DuckDBSource(uri=':memory:', tables={'orders': 'SELECT * FROM (VALUES (10), (20), (5)) AS t(amount)'})
    pipeline = Pipeline(source=upstream, table='orders')
    mirror = DuckDBSource(uri=':memory:', mirrors={'orders': pipeline}, tables={'orders': 'SELECT * FROM orders'})
    update(pipeline)
    expected = pd.to_numeric(pipeline.data['amount']).sum()
    assert mirror.execute('SELECT SUM(amount::INTEGER) AS total FROM orders')['total'][0] == expected


def test_categorical_mirror_keeps_its_current_category_order():
    upstream = DuckDBSource(uri=':memory:', tables={'orders': "SELECT * FROM (VALUES ('a'), ('b')) AS t(region)"})
    pipeline = Pipeline(source=upstream, table='orders')
    mirror = DuckDBSource(uri=':memory:', mirrors={'orders': pipeline}, tables={'orders': 'SELECT * FROM orders'})
    pipeline.data = pd.DataFrame({'region': pd.Categorical(['a', 'b'], categories=['b', 'a'])})
    assert mirror.execute('SELECT region FROM orders ORDER BY region')['region'].tolist() == ['b', 'a']


def test_a_derived_table_is_read_through_its_snapshot_and_the_current_definitions():
    source = DuckDBSource(uri=":memory:", tables={"orders": "SELECT * FROM range(10) AS t(id)"})
    derived = source.create_sql_expr_source({"answer": "SELECT id FROM orders WHERE id > 7"})
    assert derived.execute("SELECT id FROM answer ORDER BY id")["id"].tolist() == [8, 9]
    source.tables = {"orders": "SELECT * FROM range(5) AS t(id)"}
    assert source.execute("SELECT COUNT(*) AS n FROM orders")["n"][0] == 5
    assert derived.execute("SELECT id FROM answer ORDER BY id")["id"].tolist() == [8, 9]


@pytest.mark.parametrize("date_as_object", [False, True])
@pytest.mark.parametrize("mode", ["non_null", "with_null", "all_null", "empty"])
def test_arrow_fetch_df_matches_duckdb_fetch_df_across_scalar_types(date_as_object, mode):
    pytest.importorskip("pyarrow")
    source = DuckDBSource(uri=":memory:")
    base = (
        "SELECT "
        "1::TINYINT AS i8, 2::SMALLINT AS i16, 3::INTEGER AS i32, 4::BIGINT AS i64, "
        "1::UTINYINT AS u8, 2::USMALLINT AS u16, 3::UINTEGER AS u32, 4::UBIGINT AS u64, "
        "1.5::FLOAT AS f32, 2.5::DOUBLE AS f64, TRUE::BOOLEAN AS b, 'abc'::VARCHAR AS s, "
        "DATE '2024-01-02' AS d, TIMESTAMP '2024-01-02 03:04:05' AS ts, "
        "TIMESTAMP_S '2024-01-02 03:04:05' AS ts_s, TIMESTAMP_MS '2024-01-02 03:04:05' AS ts_ms, "
        "TIMESTAMP_NS '2024-01-02 03:04:05' AS ts_ns"
    )
    if mode == "with_null":
        sql = f"{base} UNION ALL SELECT " + ", ".join(["NULL"] * 17)
    elif mode == "all_null":
        sql = f"SELECT * FROM ({base} UNION ALL SELECT " + ", ".join(["NULL"] * 17) + ") WHERE i8 IS NULL"
    elif mode == "empty":
        sql = f"SELECT * FROM ({base}) LIMIT 0"
    else:
        sql = base
    expected = source._connection.execute(sql).fetch_df(date_as_object=date_as_object)
    actual = source.fetch(sql) if date_as_object else source.execute(sql)
    assert list(actual.dtypes) == list(expected.dtypes)
    assert actual.equals(expected)
    single = source.execute(f"SELECT d FROM ({sql})")
    for df in (actual, single):
        for name in df.columns:
            values = df[name].array
            arr = getattr(values, "_ndarray", values)
            if hasattr(arr, "flags"):
                assert arr.flags.writeable, name


@pytest.mark.parametrize("config", [{}, {"produce_arrow_string_view": True}])
def test_all_null_varchar_matches_fetch_df_and_keeps_schema_json_safe(config):
    pytest.importorskip("pyarrow")
    source = DuckDBSource(uri=":memory:", config=config, tables={"t": "SELECT NULL::VARCHAR AS cat"})
    sql = "SELECT NULL::VARCHAR AS cat, 'x'::VARCHAR AS s"
    expected = source._connection.execute(sql).fetch_df()
    actual = source.execute(sql)
    assert list(actual.dtypes) == list(expected.dtypes)
    assert actual["cat"].tolist() == [None]
    schema = source.get_schema("t")
    assert schema["cat"]["enum"] == [None]
    json.dumps(schema, allow_nan=False)
    described = source.execute("DESCRIBE SELECT 1 AS a")
    assert described["key"].dtype == object and described["key"].tolist() == [None]


def test_parquet_schema_stats_ignores_nested_fields_named_like_a_column(tmp_path):
    path = tmp_path / "nested.parquet"
    con = duckdb.connect(":memory:")
    con.execute(
        f"COPY (SELECT 9007199254740993::BIGINT AS x, {{'x': 1.5::DOUBLE}} AS s "
        f"UNION ALL SELECT 9007199254740995::BIGINT, {{'x': 2.5::DOUBLE}}) TO '{path}' (FORMAT PARQUET)"
    )
    con.close()
    source = DuckDBSource(tables={"t": str(path)})
    assert source._parquet_schema_stats(str(path), ["x"]) == (2, {"x": (9007199254740993, 9007199254740995)})
    source.close()


def test_parquet_schema_stats_falls_back_for_a_file_without_row_groups(tmp_path):
    path = tmp_path / "empty.parquet"
    con = duckdb.connect(":memory:")
    con.execute(f"COPY (SELECT 1::BIGINT AS x LIMIT 0) TO '{path}' (FORMAT PARQUET)")
    con.close()
    source = DuckDBSource(tables={"t": str(path)})
    assert source._parquet_schema_stats(str(path), ["x"]) is None
    assert source.get_schema("t")["__len__"] == 0
    source.close()


def test_parquet_footer_stats_are_not_used_after_the_view_is_replaced(tmp_path):
    path = tmp_path / "data.parquet"
    con = duckdb.connect(":memory:")
    con.execute(f"COPY (SELECT * FROM range(1, 4) AS r(x)) TO '{path}' (FORMAT PARQUET)")
    con.close()
    source = DuckDBSource(tables={"t": str(path)})
    sql_expr = source.get_sql_expr("t")
    assert source._parquet_file_for(sql_expr) is not None
    assert source.get_schema("t")["__len__"] == 3
    source.execute('CREATE OR REPLACE VIEW "t" AS SELECT 100::BIGINT AS x')
    source.clear_cache()
    assert source._parquet_file_for(sql_expr) is None
    schema = source.get_schema("t")
    assert schema["__len__"] == 1
    assert schema["x"]["inclusiveMinimum"] == schema["x"]["inclusiveMaximum"] == 100
    source.close()


def test_parquet_schema_stats_matches_sql_scan_and_falls_back_on_nan(tmp_path):
    clean = tmp_path / "clean.parquet"
    with_nan = tmp_path / "with_nan.parquet"
    con = duckdb.connect(":memory:")
    con.execute(
        f"COPY ("
        f"SELECT 1::BIGINT AS id, -2.5::DOUBLE AS val, 'a'::VARCHAR AS cat, "
        f"DATE '2024-01-01' AS d, TIMESTAMP '2024-01-01 05:00:00' AS ts "
        f"UNION ALL "
        f"SELECT 10::BIGINT, 7.5::DOUBLE, 'b'::VARCHAR, DATE '2024-12-31', TIMESTAMP '2024-12-31 23:00:00'"
        f") TO '{clean}' (FORMAT PARQUET)"
    )
    con.execute(
        f"COPY (SELECT 1.0::DOUBLE AS x UNION ALL SELECT 'nan'::DOUBLE UNION ALL SELECT 2.0::DOUBLE) "
        f"TO '{with_nan}' (FORMAT PARQUET)"
    )
    con.close()

    src_fast = DuckDBSource(tables={"clean": str(clean), "with_nan": str(with_nan)})
    sql_clean = src_fast.get_sql_expr("clean")
    fast_stats = src_fast._get_schema_stats(sql_clean, [], ["cat"], ["id", "val", "d", "ts"], batch=True)
    scan_stats = src_fast._get_schema_stats(sql_clean, [], ["cat"], ["id", "val", "d", "ts"], batch=False)
    assert fast_stats[0] == scan_stats[0] == 2
    assert set(fast_stats[1]["cat"]) == set(scan_stats[1]["cat"])
    assert fast_stats[2] == scan_stats[2]

    # Full get_schema produces identical dicts between Parquet footer and SQL scan.
    src_scan = DuckDBSource(tables={"clean": str(clean)})
    with patch.object(src_scan, "_parquet_file_for", return_value=None):
        assert src_fast.get_schema("clean") == src_scan.get_schema("clean")
    src_scan.close()

    # NaN in float column causes parquet_metadata stats to be incomplete and fall back cleanly.
    assert src_fast._parquet_schema_stats(str(with_nan), ["x"]) is None
    schema_nan = src_fast.get_schema("with_nan")
    assert schema_nan["__len__"] == 3
    src_fast.close()
