import asyncio
import importlib
import os
import sys
import threading
import time
import types

from unittest.mock import (
    AsyncMock, MagicMock, PropertyMock, patch,
)

import pandas as pd
import pytest

pytest.importorskip("sqlalchemy")

from lumen.sources.base import QueryTimeoutError
from lumen.sources.sqlalchemy import _STATEMENT_TIMEOUT, SQLAlchemySource


@pytest.fixture
def bigquery_source_type(monkeypatch):
    """BigQuerySource with the Google client libraries stubbed out, which the test environments lack."""
    modules = {
        'google': {},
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
    sys.modules['google'].auth = sys.modules['google.auth']
    sys.modules['google'].cloud = sys.modules['google.cloud']
    sys.modules['google.cloud'].bigquery = sys.modules['google.cloud.bigquery']
    sys.modules['google.cloud'].exceptions = sys.modules['google.cloud.exceptions']
    monkeypatch.delitem(sys.modules, 'lumen.sources.bigquery', raising=False)
    module = importlib.import_module('lumen.sources.bigquery')
    yield module.BigQuerySource
    sys.modules.pop('lumen.sources.bigquery', None)


def block(delay: float | threading.Event) -> None:
    """Block the calling thread for ``delay`` seconds, or until the gate is opened (at most 10 seconds)."""
    if isinstance(delay, threading.Event):
        delay.wait(10)
    else:
        time.sleep(delay)


def bigquery_job(finishes: bool, done_delay: float | threading.Event = 0, download_delay: float | threading.Event = 0, done_error: Exception | None = None):
    def done(**kwargs):
        block(done_delay)
        if done_error is not None:
            raise done_error
        return finishes

    def to_dataframe():
        block(download_delay)
        return pd.DataFrame({'a': [1]})

    job = MagicMock()
    job.done.side_effect = done
    job.to_dataframe.side_effect = to_dataframe
    # The mock records a call before running its side effect, so once this is set
    # the call is fully recorded; polling ``job.cancel.called`` can catch it halfway.
    job.cancelled = threading.Event()
    job.cancel.side_effect = lambda: job.cancelled.set()
    return job


def bigquery_client(job, submit_delay: float | threading.Event = 0):
    def query(*args, **kwargs):
        block(submit_delay)
        return job

    client = MagicMock()
    client.query.side_effect = query
    return client


async def cancelled(job) -> bool:
    """Whether the job is cancelled, which happens in a worker thread, within a second."""
    for _ in range(100):
        if job.cancelled.is_set():
            return True
        await asyncio.sleep(0.01)
    return False


async def test_bigquery_cancels_a_job_that_times_out(bigquery_source_type):
    source = bigquery_source_type(project_id='p')
    job = bigquery_job(finishes=False)
    with patch.object(bigquery_source_type, '_sql_client', new_callable=PropertyMock, return_value=bigquery_client(job)):
        with pytest.raises(QueryTimeoutError):
            await source.execute_with_timeout('SELECT 1', 0.2)
    assert await cancelled(job)
    job.cancel.assert_called_once_with()


async def test_bigquery_cancels_the_job_of_a_cancelled_query(bigquery_source_type):
    source = bigquery_source_type(project_id='p')
    job = bigquery_job(finishes=False)
    with patch.object(bigquery_source_type, '_sql_client', new_callable=PropertyMock, return_value=bigquery_client(job)):
        task = asyncio.ensure_future(source.execute_async('SELECT 1'))
        await asyncio.sleep(0.15)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert await cancelled(job)


@pytest.mark.parametrize('fetch', [False, True])
async def test_bigquery_returns_a_job_that_finishes_in_time(bigquery_source_type, fetch):
    source = bigquery_source_type(project_id='p')
    job = bigquery_job(finishes=True)
    client = bigquery_client(job)
    with patch.object(bigquery_source_type, '_sql_client', new_callable=PropertyMock, return_value=client):
        df = await source.execute_with_timeout('SELECT 1', 5, fetch=fetch)
    assert list(df['a']) == [1]
    # Each request gets the time left, never more than the whole timeout
    assert 0 < client.query.call_args.kwargs['timeout'] <= 5
    assert 0 < job.done.call_args.kwargs['timeout'] <= 5
    assert not await cancelled(job)


@pytest.mark.parametrize('fetch', [False, True])
@pytest.mark.parametrize('delay', ['submit', 'done', 'download'])
async def test_a_slow_bigquery_client_neither_blocks_the_loop_nor_outlasts_the_timeout(bigquery_source_type, fetch, delay):
    source = bigquery_source_type(project_id='p')
    # The slow call stays blocked until the test opens the gate, so the checks
    # below don't depend on how fast the runner is.
    gate = threading.Event()
    job = bigquery_job(
        finishes=True, done_delay=gate if delay == 'done' else 0, download_delay=gate if delay == 'download' else 0,
    )
    client = bigquery_client(job, submit_delay=gate if delay == 'submit' else 0)
    serviced = False

    async def concurrent_task():
        nonlocal serviced
        await asyncio.sleep(0)
        serviced = True

    with patch.object(bigquery_source_type, '_sql_client', new_callable=PropertyMock, return_value=client):
        try:
            task = asyncio.ensure_future(concurrent_task())
            start = time.monotonic()
            with pytest.raises(QueryTimeoutError):
                await source.execute_with_timeout('SELECT 1', 0.05, fetch=fetch)
            elapsed = time.monotonic() - start
            # The loop ran another task while the client was blocked, and the timeout
            # fired long before the gate would have released the client
            assert not gate.is_set()
            assert task.done() and serviced
            assert elapsed < 5
        finally:
            gate.set()
    # Also a job whose submission returns after the timeout is cancelled
    assert await cancelled(job)


@pytest.mark.parametrize('fetch', [False, True])
@pytest.mark.parametrize('error', [TimeoutError('poll timed out'), ConnectionError('poll failed')], ids=['timeout', 'rpc'])
async def test_bigquery_cancels_a_job_whose_poll_raises(bigquery_source_type, fetch, error):
    source = bigquery_source_type(project_id='p')
    job = bigquery_job(finishes=False, done_error=error)
    with patch.object(bigquery_source_type, '_sql_client', new_callable=PropertyMock, return_value=bigquery_client(job)):
        with pytest.raises(QueryTimeoutError if isinstance(error, TimeoutError) else type(error)):
            await source.execute_with_timeout('SELECT 1', 5, fetch=fetch)
    assert await cancelled(job)


async def test_the_event_loop_runs_while_a_bigquery_job_is_submitted(bigquery_source_type):
    source = bigquery_source_type(project_id='p')
    gate = threading.Event()
    client = bigquery_client(bigquery_job(finishes=True), submit_delay=gate)

    async def other_coroutine():
        await asyncio.sleep(0)
        return 'ran'

    with patch.object(bigquery_source_type, '_sql_client', new_callable=PropertyMock, return_value=client):
        query = asyncio.ensure_future(source.execute_with_timeout('SELECT 1', 5))
        try:
            assert await asyncio.wait_for(other_coroutine(), 1) == 'ran'
            assert not gate.is_set() and not query.done()
        finally:
            gate.set()
        df = await asyncio.wait_for(query, 5)
    assert list(df['a']) == [1]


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


async def test_async_drivers_get_the_statement_timeout_on_their_connection(tmp_path):
    source = SQLAlchemySource(url=f"sqlite:///{tmp_path / 'db.sqlite'}")
    connection = MagicMock()
    connection.exec_driver_sql = AsyncMock()
    result = MagicMock()
    result.fetchall.return_value = [(1,)]
    result.keys.return_value = ['a']
    connection.execute = AsyncMock(return_value=result)
    engine = MagicMock()
    engine.connect.return_value.__aenter__ = AsyncMock(return_value=connection)
    engine.connect.return_value.__aexit__ = AsyncMock(return_value=False)
    source._driver_is_async = True
    with (
        patch.object(SQLAlchemySource, 'dialect', new_callable=PropertyMock, return_value='postgresql'),
        patch.object(source, '_engine', engine),
    ):
        df = await source.execute_with_timeout('SELECT 1 AS a', 0.5)
        await source.execute_async('SELECT 1 AS a')
    assert list(df['a']) == [1]
    assert [call.args[0] for call in connection.exec_driver_sql.await_args_list] == [
        'SET LOCAL statement_timeout = 500'
    ]


@pytest.mark.parametrize('fetch', [False, True])
async def test_a_postgres_query_past_the_timeout_raises_a_query_timeout(tmp_path, fetch):
    source = SQLAlchemySource(url=f"sqlite:///{tmp_path / 'db.sqlite'}")
    connection = recording_connection()
    connection.execute.side_effect = lambda *args, **kwargs: time.sleep(1)
    with (
        patch.object(SQLAlchemySource, 'dialect', new_callable=PropertyMock, return_value='postgresql'),
        patch.object(SQLAlchemySource, '_connection', new_callable=PropertyMock, return_value=connection),
        pytest.raises(QueryTimeoutError, match=r'0\.1 seconds'),
    ):
        await source.execute_with_timeout('SELECT 1 AS a', 0.1, fetch=fetch)
    assert connection.exec_driver_sql.call_args.args[0] == 'SET LOCAL statement_timeout = 100'


@pytest.mark.skipif(not os.environ.get('LUMEN_TEST_POSTGRES_URL'), reason='Set LUMEN_TEST_POSTGRES_URL to a PostgreSQL database')
async def test_postgres_applies_the_statement_timeout_only_to_the_query_it_limits():
    # A single pooled connection, so every query below runs on the same backend
    source = SQLAlchemySource(
        url=os.environ['LUMEN_TEST_POSTGRES_URL'], engine_kwargs={'pool_size': 1, 'max_overflow': 0},
    )
    probe = "SELECT pg_backend_pid() AS pid, current_setting('statement_timeout') AS timeout"
    before = source.execute(probe).iloc[0]
    during = (await source.execute_with_timeout(probe, 2.5)).iloc[0]
    assert during['pid'] == before['pid'] and during['timeout'] == '2500ms'
    # The server timeout is shorter than the wait around it, so only PostgreSQL can stop the statement
    token = _STATEMENT_TIMEOUT.set(0.2)
    try:
        with pytest.raises(Exception, match='statement timeout'):
            await asyncio.wait_for(asyncio.to_thread(source.execute, 'SELECT pg_sleep(5)'), 3)
    finally:
        _STATEMENT_TIMEOUT.reset(token)
    after = source.execute(probe).iloc[0]
    assert after['pid'] == before['pid'] and after['timeout'] == before['timeout']
