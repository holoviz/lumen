"""Sources shared by concurrent sessions, hammered from several threads."""
import importlib
import sys
import threading
import types

from unittest.mock import MagicMock

import pandas as pd
import pytest

from lumen.sources.base import FileSource, InMemorySource, cached
from lumen.tests.threads import hammer


class GatedSource(InMemorySource):
    """Blocks in its query until released, to refresh it while a query runs."""

    def __init__(self, **params):
        super().__init__(**params)
        self.entered = threading.Event()
        self.release = threading.Event()

    @cached
    def get(self, table, **query):
        self.entered.set()
        self.release.wait(10)
        return self.tables[table]


def test_a_refresh_while_a_query_runs_keeps_its_stale_result_out_of_the_cache():
    source = GatedSource(tables={'t': pd.DataFrame({'a': [1]})})
    reader = threading.Thread(target=source.get, args=('t',))
    reader.start()
    assert source.entered.wait(10)
    source.clear_cache()
    source.release.set()
    reader.join(10)

    assert not source._cache

    source.entered.clear()
    source.get('t')
    assert source._cache


def test_sessions_sharing_a_disk_cache_never_read_a_partial_file(tmp_path):
    pytest.importorskip('pyarrow')
    csv = tmp_path / 'test.csv'
    df = pd.DataFrame({'a': range(20_000), 'b': ['x' * 20] * 20_000})
    df.to_csv(csv, index=False)
    kwargs = dict(tables={'test': str(csv)}, cache_dir=str(tmp_path / 'cache'), root=tmp_path)
    writer, reader = FileSource(**kwargs), FileSource(**kwargs)
    assert writer._get_key('test') == reader._get_key('test')

    def write_or_read(index, round_):
        if index % 2:
            writer._set_cache(df, 'test')
        else:
            reader._cache.clear()
            data, _ = reader._get_cache('test')
            assert data is None or len(data) == len(df)

    hammer(write_or_read, rounds=40)
    assert not [path for path in (tmp_path / 'cache').iterdir() if path.name.endswith('.tmp')]


@pytest.fixture
def snowflake_source_type(monkeypatch):
    """SnowflakeSource with the connector stubbed out, which most test environments lack."""
    pytest.importorskip('cryptography')
    connector = types.ModuleType('snowflake.connector')
    connector.connect = MagicMock()
    connector.errors = types.SimpleNamespace(ProgrammingError=RuntimeError)
    constants = types.ModuleType('snowflake.connector.constants')
    constants.QueryStatus = types.SimpleNamespace(
        SUCCESS='SUCCESS', FAILED_WITH_ERROR='FAILED', ABORTED='ABORTED', FAILED_WITH_INCIDENT='INCIDENT',
    )
    snowflake = types.ModuleType('snowflake')
    snowflake.connector = connector
    connector.constants = constants
    for name, module in [('snowflake', snowflake), ('snowflake.connector', connector),
                         ('snowflake.connector.constants', constants)]:
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, 'lumen.sources.snowflake', raising=False)
    module = importlib.import_module('lumen.sources.snowflake')
    yield module.SnowflakeSource
    sys.modules.pop('lumen.sources.snowflake', None)


class FakeCursor:
    """A Snowflake cursor whose result is the query it last ran."""

    def __init__(self):
        self._query = None

    def execute(self, sql, *args, **kwargs):
        self._query = sql
        return self

    def fetch_pandas_all(self):
        return pd.DataFrame({'query': [self._query]})

    def close(self):
        pass


def test_snowflake_queries_from_concurrent_sessions_get_their_own_rows(snowflake_source_type):
    conn = MagicMock()
    conn.cursor.side_effect = FakeCursor
    source = snowflake_source_type(conn=conn, database='DB')

    def query(index, round_):
        sql = f'SELECT {index}, {round_}'
        assert source.execute(sql)['query'].iloc[0] == sql

    hammer(query)


def test_object_strings_leaves_the_callers_frame_alone():
    duckdb = pytest.importorskip('duckdb')  # noqa: F841
    from lumen.sources.duckdb import DuckDBSource
    df = pd.DataFrame({'a': pd.array(['x', 'y'], dtype='string'), 'b': [1, 2]})

    source = DuckDBSource.from_df({'t': df})

    assert df['a'].dtype == 'string'
    assert source.execute('SELECT a FROM t ORDER BY a')['a'].tolist() == ['x', 'y']


def test_concurrent_writes_to_a_duckdb_database_are_all_counted():
    pytest.importorskip('duckdb')
    from lumen.sources import duckdb as lumen_duckdb
    source = lumen_duckdb.DuckDBSource(uri=':memory:')
    writes, key = source._write_counts()
    before = writes.get(key, 0)

    hammer(lambda index, round_: source._record_write())

    assert writes[key] == before + 8 * 200
