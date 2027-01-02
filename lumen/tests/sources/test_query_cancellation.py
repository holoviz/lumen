import asyncio
import os
import subprocess
import sys
import textwrap
import threading
import time

from unittest.mock import (
    AsyncMock, MagicMock, PropertyMock, patch,
)

import pandas as pd
import pytest

pytest.importorskip("sqlalchemy")

from sqlalchemy import event

from lumen.sources.base import QueryTimeoutError
from lumen.sources.sqlalchemy import (
    _STATEMENT_STOP, _STATEMENT_TIMEOUT, SQLAlchemySource, _Stop,
)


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


# Counts to infinity, calling tick() for every row, so a test sees whether it is still running
ENDLESS = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE tick()) SELECT COUNT(*) FROM n"


class Ticks:

    def __init__(self):
        self.count = 0

    def __call__(self):
        self.count += 1
        return 1

    async def started(self) -> bool:
        for _ in range(500):
            if self.count:
                return True
            await asyncio.sleep(0.01)
        return False

    async def stopped(self) -> bool:
        """Whether the statement stops calling tick() within a second."""
        for _ in range(20):
            before = self.count
            await asyncio.sleep(0.05)
            if self.count == before:
                return True
        return False

    def stopped_sync(self) -> bool:
        """Whether the statement stops calling tick() within a second, from sync code."""
        for _ in range(20):
            before = self.count
            time.sleep(0.05)
            if self.count == before:
                return True
        return False


def sqlite_source(url: str, functions: dict) -> SQLAlchemySource:
    # One pooled connection, so the query after an interrupted one reuses its connection
    kwargs = {} if url == 'sqlite://' else {'engine_kwargs': {'pool_size': 1, 'max_overflow': 0}}
    source = SQLAlchemySource(url=url, **kwargs)

    @event.listens_for(source._engine, 'connect')
    def register(connection, record):
        for name, function in functions.items():
            connection.create_function(name, 0, function)

    return source


@pytest.mark.parametrize('fetch', [False, True])
@pytest.mark.parametrize('database', ['file', 'memory'])
async def test_sqlite_stops_a_statement_that_times_out(tmp_path, fetch, database):
    ticks = Ticks()
    url = f"sqlite:///{tmp_path / 'db.sqlite'}" if database == 'file' else 'sqlite://'
    source = sqlite_source(url, {'tick': ticks})
    start = time.monotonic()
    with pytest.raises(QueryTimeoutError, match=r'0\.2 seconds'):
        await source.execute_with_timeout(ENDLESS, 0.2, fetch=fetch)
    assert time.monotonic() - start < 5
    assert ticks.count and await ticks.stopped()
    df = await source.execute_with_timeout('SELECT 1 AS a', 5)
    assert list(df['a']) == [1]
    assert source.cancels_queries


@pytest.mark.parametrize('database', ['file', 'memory'])
def test_sqlite_stops_a_statement_past_its_deadline_from_sync_code(tmp_path, database):
    ticks = Ticks()
    url = f"sqlite:///{tmp_path / 'db.sqlite'}" if database == 'file' else 'sqlite://'
    source = sqlite_source(url, {'tick': ticks})
    with pytest.raises(QueryTimeoutError):
        source.execute_with_deadline(ENDLESS, 0.2)
    assert ticks.count and ticks.stopped_sync()
    assert list(source.execute('SELECT 1 AS a')['a']) == [1]


def test_sqlite_passes_other_errors_through(tmp_path):
    source = SQLAlchemySource(url=f"sqlite:///{tmp_path / 'db.sqlite'}")
    with pytest.raises(Exception, match='no such table') as info:
        source.execute_with_deadline('SELECT * FROM missing', 5)
    assert not isinstance(info.value, QueryTimeoutError)


def test_a_connection_closed_while_stoppable_keeps_the_original_error(tmp_path):
    source = SQLAlchemySource(url=f"sqlite:///{tmp_path / 'db.sqlite'}")
    token = _STATEMENT_STOP.set(_Stop(5))
    try:
        with source._engine.connect() as connection:
            with pytest.raises(ValueError, match='original'):
                with source._stoppable(connection):
                    connection.connection.driver_connection.close()
                    raise ValueError('original')
            connection.invalidate()
    finally:
        _STATEMENT_STOP.reset(token)


def test_only_a_pysqlite_source_cancels_queries(tmp_path):
    source = SQLAlchemySource(url=f"sqlite:///{tmp_path / 'db.sqlite'}")
    assert source.cancels_queries
    with patch.object(source._engine.dialect, 'driver', 'aiosqlite'):
        assert not source.cancels_queries
    source.close()
    assert not source.cancels_queries


async def test_sqlite_stops_the_statement_of_a_cancelled_query(tmp_path):
    ticks = Ticks()
    source = sqlite_source(f"sqlite:///{tmp_path / 'db.sqlite'}", {'tick': ticks})
    task = asyncio.ensure_future(source.execute_with_timeout(ENDLESS, None))
    assert await ticks.started()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert await ticks.stopped()
    df = await source.execute_with_timeout('SELECT 1 AS a', 5)
    assert list(df['a']) == [1]


async def test_stopping_a_sqlite_statement_leaves_a_parallel_query_running(tmp_path):
    ticks, gate, started = Ticks(), threading.Event(), threading.Event()
    source = SQLAlchemySource(url=f"sqlite:///{tmp_path / 'db.sqlite'}")

    @event.listens_for(source._engine, 'connect')
    def register(connection, record):
        connection.create_function('tick', 0, ticks)
        connection.create_function('gate', 0, lambda: started.set() or gate.wait(10))

    # Waits inside the statement until the other query has been stopped, then runs on
    parallel = asyncio.ensure_future(source.execute_with_timeout(
        "WITH RECURSIVE n(i) AS (SELECT gate() UNION ALL SELECT i + 1 FROM n WHERE i < 100000) SELECT COUNT(*) AS c FROM n",
        30,
    ))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        with pytest.raises(QueryTimeoutError):
            await source.execute_with_timeout(ENDLESS, 0.2)
        assert await ticks.stopped()
        assert not parallel.done()
    finally:
        gate.set()
    df = await asyncio.wait_for(parallel, 30)
    assert list(df['c']) == [100000]


def test_a_process_whose_sqlite_query_timed_out_exits(tmp_path):
    script = textwrap.dedent(f"""
        import asyncio
        from lumen.sources.base import QueryTimeoutError
        from lumen.sources.sqlalchemy import SQLAlchemySource
        from sqlalchemy import event

        source = SQLAlchemySource(url={f"sqlite:///{tmp_path / 'db.sqlite'}"!r})
        event.listen(source._engine, 'connect', lambda c, r: c.create_function('tick', 0, lambda: 1))

        async def main():
            try:
                await source.execute_with_timeout({ENDLESS!r}, 0.2)
            except QueryTimeoutError:
                print('timed out')

        asyncio.run(main())
    """)
    # Without stopping the statement, asyncio.run waits for its worker thread forever
    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert 'timed out' in result.stdout
