import asyncio
import importlib
import sys
import types

from unittest.mock import MagicMock, PropertyMock, patch

import pandas as pd
import pytest

from lumen.sources.base import QueryTimeoutError
from lumen.sources.sqlalchemy import SQLAlchemySource


@pytest.fixture
def bigquery_source_type(monkeypatch):
    """BigQuerySource with the Google client libraries stubbed out, which the test environments lack."""
    modules = {
        'google.auth': {'default': MagicMock()},
        'google.auth.credentials': {'Credentials': object},
        'google.auth.exceptions': {'DefaultCredentialsError': Exception},
        'google.cloud': {},
        'google.cloud.bigquery': {'Client': MagicMock()},
        'google.cloud.bigquery.client': {'Client': object},
        'google.cloud.exceptions': {'ClientError': Exception},
    }
    for name, attrs in modules.items():
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules['google.cloud'].bigquery = sys.modules['google.cloud.bigquery']
    sys.modules['google.cloud'].exceptions = sys.modules['google.cloud.exceptions']
    monkeypatch.delitem(sys.modules, 'lumen.sources.bigquery', raising=False)
    module = importlib.import_module('lumen.sources.bigquery')
    yield module.BigQuerySource
    sys.modules.pop('lumen.sources.bigquery', None)


def bigquery_job(finishes: bool):
    job = MagicMock()
    job.done.return_value = finishes
    job.to_dataframe.return_value = pd.DataFrame({'a': [1]})
    return job


async def test_bigquery_cancels_a_job_that_times_out(bigquery_source_type):
    source = bigquery_source_type(project_id='p')
    job = bigquery_job(finishes=False)
    client = MagicMock()
    client.query.return_value = job
    with patch.object(bigquery_source_type, '_sql_client', new_callable=PropertyMock, return_value=client):
        with pytest.raises(QueryTimeoutError):
            await source.execute_with_timeout('SELECT 1', 0.2)
    job.cancel.assert_called_once_with()


async def test_bigquery_cancels_the_job_of_a_cancelled_query(bigquery_source_type):
    source = bigquery_source_type(project_id='p')
    job = bigquery_job(finishes=False)
    client = MagicMock()
    client.query.return_value = job
    with patch.object(bigquery_source_type, '_sql_client', new_callable=PropertyMock, return_value=client):
        task = asyncio.ensure_future(source.execute_async('SELECT 1'))
        await asyncio.sleep(0.15)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    job.cancel.assert_called_once_with()


@pytest.mark.parametrize('fetch', [False, True])
async def test_bigquery_returns_a_job_that_finishes_in_time(bigquery_source_type, fetch):
    source = bigquery_source_type(project_id='p')
    job = bigquery_job(finishes=True)
    client = MagicMock()
    client.query.return_value = job
    with patch.object(bigquery_source_type, '_sql_client', new_callable=PropertyMock, return_value=client):
        df = await source.execute_with_timeout('SELECT 1', 5, fetch=fetch)
    assert list(df['a']) == [1]
    job.cancel.assert_not_called()


def recording_connection():
    connection = MagicMock()
    connection.__enter__.return_value = connection
    connection.execute.return_value.fetchall.return_value = [(1,)]
    connection.execute.return_value.keys.return_value = ['a']
    return connection


@pytest.mark.parametrize('fetch', [False, True])
async def test_postgres_queries_get_a_transaction_scoped_statement_timeout(tmp_path, fetch):
    source = SQLAlchemySource(url=f"sqlite:///{tmp_path / 'db.sqlite'}")
    connection = recording_connection()
    with (
        patch.object(SQLAlchemySource, 'dialect', new_callable=PropertyMock, return_value='postgresql'),
        patch.object(SQLAlchemySource, '_connection', new_callable=PropertyMock, return_value=connection),
    ):
        df = await source.execute_with_timeout('SELECT 1 AS a', 2.5, fetch=fetch)
        # Outside execute_with_timeout a query runs without one
        source.execute('SELECT 1 AS a')
    assert list(df['a']) == [1]
    assert [call.args[0] for call in connection.exec_driver_sql.call_args_list] == [
        'SET LOCAL statement_timeout = 2500'
    ]


async def test_other_dialects_run_with_the_timeout_unchanged(tmp_path):
    source = SQLAlchemySource(url=f"sqlite:///{tmp_path / 'db.sqlite'}")
    assert source._statement_timeout_sql() is None
    df = await source.execute_with_timeout('SELECT 1 AS a', 2.5)
    assert list(df['a']) == [1]
