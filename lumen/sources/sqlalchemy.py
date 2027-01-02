from __future__ import annotations

import asyncio
import math
import os
import re
import sqlite3
import threading
import time

from contextlib import contextmanager, suppress
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

import pandas as pd
import param

try:
    from sqlalchemy import create_engine, inspect, text
    from sqlalchemy.engine.url import URL, make_url
    from sqlalchemy.exc import OperationalError
    from sqlalchemy.pool import SingletonThreadPool
except ImportError as e:
    raise ImportError(
        "SQLAlchemySource requires the 'sqlalchemy' package. "
        "Install it with: pip install lumen[sql]"
    ) from e

from ..transforms.base import Filter
from ..transforms.sql import NO_BOOLEAN_LITERALS, SQLFilter
from .base import BaseSQLSource, QueryTimeoutError, cached

if TYPE_CHECKING:
    from sqlalchemy.engine import Connection

    DataFrame = pd.DataFrame

# How each dialect's driver reports a table it cannot find
MISSING_TABLE_PATTERNS = {
    "sqlite": re.compile(r"no such table:\s*\"?([^\s\"]+)\"?"),
    "postgresql": re.compile(r"relation\s+\"([^\"]+)\"\s+does not exist"),
    "mysql": re.compile(r"Table\s+'(?:[^'.]+\.)?([^'.]+)'\s+doesn't exist"),
}

# SQLAlchemy dialects sqlglot knows by another name, e.g. ClickHouse Connect's clickhousedb://
SQLGLOT_DIALECTS = {"clickhousedb": "clickhouse"}


# Seconds a statement may run, set while execute_with_timeout runs one
_STATEMENT_TIMEOUT: ContextVar[float | None] = ContextVar('_STATEMENT_TIMEOUT', default=None)

# SQLite virtual machine steps between checks of whether a statement should stop
_SQLITE_PROGRESS_STEPS = 1000


class _Stop:
    """
    When the statement execute_with_timeout runs should stop: once
    ``deadline`` passes, or once ``event`` is set because the caller gave
    up on it or was cancelled.
    """

    def __init__(self, timeout: float | None):
        self.deadline = math.inf if timeout is None else time.monotonic() + timeout
        self.event = threading.Event()

    def __call__(self) -> bool:
        return self.event.is_set() or time.monotonic() >= self.deadline


# Set while execute_with_timeout runs a statement an engine can stop itself
_STATEMENT_STOP: ContextVar[_Stop | None] = ContextVar('_STATEMENT_STOP', default=None)

# What ``text()`` reads as a bind parameter, e.g. ``:name``, but not ``::cast``.
_BIND_PARAM = re.compile(r"(?<![:\w\\]):(\w+)(?!:)")


def _text(sql: str, params: Any) -> Any:
    """
    ``sql`` as a ``text()`` clause; without parameters every ``:name`` in
    it, e.g. in a string literal or a comment, is escaped, so it is sent as
    written rather than refused as a bind parameter without a value. A
    query that names a parameter it does not pass then gets the driver's
    error rather than SQLAlchemy's.
    """
    if not params:
        # text() turns an escaped \:name into :name, so a backslash written before one is doubled to keep it.
        sql = _BIND_PARAM.sub(r"\\:\1", re.sub(r"\\(?=:\w)", r"\\\\", sql))
    return text(sql)


class SQLAlchemySource(BaseSQLSource):
    """
    SQLAlchemySource uses SQLAlchemy to connect to various SQL databases.

    Supports both synchronous and asynchronous database drivers through SQLAlchemy's
    engine system. Can connect to PostgreSQL, MySQL, SQLite, Oracle, MSSQL, and more.
    """

    # Connection string or URL
    url = param.String(default=None, doc="""
        SQLAlchemy database URL string (e.g., 'postgresql://user:pass@host:port/db').""")

    # Connection components (alternative to URL)
    drivername = param.String(default=None, doc="""
        The driver name (e.g., 'postgresql+psycopg2', 'mysql+pymysql', 'sqlite').""")

    username = param.String(default=None, doc="""
        The username for database authentication.""")

    password = param.String(default=None, doc="""
        The password for database authentication.""")

    host = param.String(default=None, doc="""
        The database host address.""")

    port = param.Integer(default=None, doc="""
        The database port number.""")

    database = param.String(default=None, doc="""
        The database name to connect to.""")

    query_params = param.Dict(default=None, doc="""
        Additional query parameters for the connection URL.""")

    # Connection configuration
    connect_args = param.Dict(default={}, doc="""
        Additional keyword arguments passed to the DBAPI's connect() method.""")

    engine_kwargs = param.Dict(default={}, doc="""
        Additional keyword arguments passed to create_engine().""")

    # Schema and table configuration
    schema = param.String(default=None, doc="""
        The default schema to use for queries.""")

    tables = param.ClassSelector(class_=(list, dict), doc="""
        List or dictionary of tables to expose.""")

    excluded_tables = param.List(default=[], doc="""
        List of table name patterns to exclude from the results.
        Supports wildcards (e.g., 'schema.table*', 'temp_*').""")

    # Query configuration
    filter_in_sql = param.Boolean(default=True, doc="""
        Whether to apply filters in SQL or in-memory.""")

    sql_expr = param.String(default='SELECT * FROM {table}', doc="""
        The SQL expression template to execute.""")

    schema_timeout_seconds = param.Integer(default=600, doc="""
        Timeout in seconds for schema retrieval operations.""")

    source_type = 'sqlalchemy'

    async_drivers = {
        'postgresql+asyncpg',
        'mysql+asyncmy',
        'mysql+aiomysql',
        'sqlite+aiosqlite',
        'oracle+oracledb_async',
    }

    # Catalog schemas that describe the database itself, skipped when
    # discovering tables across all schemas
    _system_schemas = frozenset({'information_schema'})

    def __init__(self, **params):
        engine = params.pop('engine', None)
        super().__init__(**params)

        # Build the connection URL
        if self.url:
            self._url = make_url(self.url)
        elif self.drivername:
            url_params = {}
            if self.drivername:
                url_params['drivername'] = self.drivername
            if self.username:
                url_params['username'] = self.username
            if self.password:
                url_params['password'] = self.password
            if self.host:
                url_params['host'] = self.host
            if self.port:
                url_params['port'] = self.port
            if self.database:
                url_params['database'] = self.database
            if self.query_params:
                url_params['query'] = self.query_params
            self._url = URL.create(**url_params)
        else:
            raise ValueError(
                "Either 'url' or 'drivername' must be provided to create a connection."
            )

        if engine is None:
            database = self._url.database
            if self._url.get_backend_name() not in ('sqlite', 'duckdb'):
                self._cache_by_params = True
            elif database and not database.startswith((':memory:', 'file:')):
                self._cache_scope = os.path.abspath(database)

        # Detect if driver is async
        self._driver_is_async = self._is_async_driver(self._url.drivername)

        # Create the engine
        if engine:
            self._engine = engine
        else:
            engine_kwargs = dict(
                connect_args=self.connect_args or {},
                **self.engine_kwargs
            )

            if self._driver_is_async:
                from sqlalchemy.ext.asyncio import create_async_engine
                self._engine = create_async_engine(self._url, **engine_kwargs)
            else:
                self._engine = create_engine(self._url, **engine_kwargs)

        self._inspector_cache = None

    @classmethod
    def _is_async_driver(cls, drivername: str) -> bool:
        """Check if the driver is asynchronous."""
        return drivername in cls.async_drivers or 'async' in drivername

    @staticmethod
    def _convert_params(sql_query: str, params: list | dict | None = None) -> tuple[str, dict]:
        """
        Convert parameters to SQLAlchemy-compatible format.

        Converts positional parameters (list) to named parameters (dict) and
        updates the SQL query accordingly.

        Arguments
        ---------
        sql_query : str
            The SQL query string
        params : list | dict | None
            Parameters to convert:
            - list: Positional parameters for placeholder (?) syntax
            - dict: Named parameters for :name, %(name)s, etc. syntax
            - None: No parameters

        Returns
        -------
        tuple[str, dict]
            The updated SQL query and converted parameters dict
        """
        if params is None or isinstance(params, dict):
            return sql_query, params or {}

        # Convert list params to dict
        params_dict = {f'param_{i}': v for i, v in enumerate(params)}
        # Replace ? with :param_0, :param_1, etc.
        for i in range(len(params)):
            sql_query = sql_query.replace('?', f':param_{i}', 1)
        return sql_query, params_dict

    @property
    def _connection(self) -> Connection:
        """Get or create a database connection."""
        if self._driver_is_async:
            raise RuntimeError(
                f"Driver {self._url.drivername} is asynchronous. "
                "Use execute_async() instead of execute()."
            )
        # Don't cache connection - create new one each time to avoid transaction issues
        return self._engine.connect()

    @property
    def _thread_bound(self) -> bool:
        """
        Whether each thread gets its own connection, so a query run in a worker
        thread does not see the caller's data (e.g. an in-memory SQLite
        database, which SQLAlchemy pools per thread).
        """
        return not self._driver_is_async and isinstance(self._engine.pool, SingletonThreadPool)

    @property
    def _inspector(self):
        """Get or create a SQLAlchemy inspector for metadata operations."""
        if self._engine is None:
            return None
        if self._inspector_cache is None:
            self._inspector_cache = inspect(self._engine)
        return self._inspector_cache

    @property
    def dialect(self) -> str:
        """Detect and return the database dialect name."""
        try:
            name = self._url.get_dialect().name
        except Exception:
            # Fallback to dialect-agnostic (None) if detection fails.
            return None
        return SQLGLOT_DIALECTS.get(name, name)

    def missing_table(self, error: Exception) -> str | None:
        pattern = MISSING_TABLE_PATTERNS.get(self.dialect)
        if pattern is None or not (match := pattern.search(str(error))):
            return None
        return match.group(1)

    def create_sql_expr_source(self, tables: dict[str, str], params: dict[str, list | dict] | None = None, **kwargs):
        """
        Creates a new SQL Source given a set of table names and
        corresponding SQL expressions.

        Arguments
        ---------
        tables: dict[str, str]
            Mapping from table name to SQL expression.
        params: dict[str, list | dict] | None
            Optional mapping from table name to parameters:
            - list: Positional parameters for placeholder (?) syntax
            - dict: Named parameters for :name, %(name)s, etc. syntax
        kwargs: any
            Additional keyword arguments.

        Returns
        -------
        source: SQLAlchemySource
        """
        params_dict = dict(self.param.values(), **kwargs)
        params_dict.pop("name", None)

        params_dict['tables'] = tables
        if params is not None:
            params_dict['table_params'] = params
        params_dict['engine'] = self._engine
        return SQLAlchemySource(**params_dict)

    def execute(self, sql_query: str, params: list | dict | None = None, *args, **kwargs) -> pd.DataFrame:
        """
        Executes a SQL query and returns the result as a DataFrame.

        Arguments
        ---------
        sql_query : str
            The SQL Query to execute
        params : list | dict | None
            Parameters to use in the SQL query:
            - list: Positional parameters for placeholder (?) syntax
            - dict: Named parameters for :name, %(name)s, etc. syntax
            - None: No parameters
        *args : list
            Additional positional arguments to pass to the SQL query
        **kwargs : dict
            Keyword arguments to pass to the SQL query

        Returns
        -------
        pd.DataFrame
            The result as a pandas DataFrame
        """
        if self._driver_is_async:
            raise RuntimeError(
                f"Driver {self._url.drivername} is asynchronous. "
                "Use execute_async() instead."
            )

        sql_query, params = self._convert_params(sql_query, params)

        # Use context manager to ensure connection is closed
        with self._connection as connection, self._stoppable(connection):
            if limit := self._statement_timeout_sql():
                connection.exec_driver_sql(limit)
            result = connection.execute(_text(sql_query, params), params, *args, **kwargs)
            df = pd.DataFrame(result.fetchall(), columns=result.keys())
            return self._cast_to_supported_dtypes(df)

    @property
    def cancels_queries(self) -> bool:
        """
        Whether execute_with_timeout stops the statement at its deadline:
        only SQLite through the standard library driver does. File-backed
        databases also stop when the call is cancelled; an in-memory one
        runs on the calling thread, so it only stops at the deadline.
        """
        return self._engine is not None and self._engine.dialect.driver == 'pysqlite'

    @contextmanager
    def _stoppable(self, connection: Connection):
        """
        Stop the statement run on ``connection`` in the block when the
        execute_with_timeout call running it times out or is cancelled,
        where the driver can: SQLite checks a progress handler of this
        connection only, so no other query is affected. The interrupted
        statement raises QueryTimeoutError and the connection stays usable.
        """
        stop = _STATEMENT_STOP.get()
        driver = None if stop is None else getattr(getattr(connection, 'connection', None), 'driver_connection', None)
        if stop is None or not isinstance(driver, sqlite3.Connection):
            yield
            return
        driver.set_progress_handler(stop, _SQLITE_PROGRESS_STEPS)
        try:
            yield
        except OperationalError as e:
            if isinstance(e.orig, sqlite3.OperationalError) and str(e.orig) == 'interrupted' and stop():
                raise QueryTimeoutError("The query was stopped at its deadline.") from e
            raise
        finally:
            # The connection may have been closed in the block; its error must not hide the block's
            with suppress(sqlite3.Error):
                driver.set_progress_handler(None, 0)

    async def execute_async(self, sql_query: str, params: list | dict | None = None, *args, **kwargs) -> pd.DataFrame:
        """
        Executes a SQL query asynchronously and returns the result as a DataFrame.

        This default implementation runs the synchronous execute() method in a thread
        to avoid blocking the event loop. Subclasses can override this method
        to provide truly asynchronous implementations.

        Arguments
        ---------
        sql_query : str
            The SQL Query to execute
        params : list | dict | None
            Parameters to use in the SQL query:
            - list: Positional parameters for placeholder (?) syntax
            - dict: Named parameters for :name, %(name)s, etc. syntax
            - None: No parameters
        *args : list
            Additional positional arguments to pass to the SQL query
        **kwargs : dict
            Keyword arguments to pass to the SQL query

        Returns
        -------
        pd.DataFrame
            The result as a pandas DataFrame
        """
        if self._thread_bound:
            return self.execute(sql_query, params, *args, **kwargs)
        if not self._driver_is_async:
            # Fall back to running sync in thread
            return await asyncio.to_thread(self.execute, sql_query, params, *args, **kwargs)

        sql_query, params = self._convert_params(sql_query, params)

        async with self._engine.connect() as connection:
            if limit := self._statement_timeout_sql():
                await connection.exec_driver_sql(limit)
            result = await connection.execute(_text(sql_query, params), params, *args, **kwargs)
            rows = result.fetchall()
            df = pd.DataFrame(rows, columns=result.keys())
            return self._cast_to_supported_dtypes(df)

    async def execute_with_timeout(
        self, sql_query: str, timeout: float | None, fetch: bool = False
    ) -> DataFrame:
        if self._thread_bound:
            # Running inline is the only way to reach the data; only the engine can apply the timeout.
            return self._run_inline(sql_query, timeout, fetch)
        stop = _Stop(timeout)
        # The worker thread inherits the context, so the engine stops the statement too where it can
        tokens = _STATEMENT_TIMEOUT.set(timeout), _STATEMENT_STOP.set(stop)
        try:
            return await super().execute_with_timeout(sql_query, timeout, fetch)
        finally:
            # A worker thread can outlive the wait, so its statement is stopped there
            stop.event.set()
            _STATEMENT_STOP.reset(tokens[1])
            _STATEMENT_TIMEOUT.reset(tokens[0])

    def execute_with_deadline(self, sql_query: str, timeout: float | None, fetch: bool = False) -> DataFrame:
        if self._thread_bound:
            # Only the calling thread reaches its data; only the engine can apply the timeout.
            return self._run_inline(sql_query, timeout, fetch)
        return super().execute_with_deadline(sql_query, timeout, fetch)

    def _run_inline(self, sql_query: str, timeout: float | None, fetch: bool) -> DataFrame:
        token = _STATEMENT_STOP.set(_Stop(timeout))
        try:
            return self.fetch(sql_query) if fetch else self.execute(sql_query)
        except QueryTimeoutError as e:
            raise QueryTimeoutError(f"The query did not finish within {timeout} seconds.") from e
        finally:
            _STATEMENT_STOP.reset(token)

    def _statement_timeout_sql(self) -> str | None:
        """
        The statement that makes the engine stop this transaction's query
        after the timeout execute_with_timeout gives it, on dialects that
        support a transaction-scoped timeout; None elsewhere.
        """
        timeout = _STATEMENT_TIMEOUT.get()
        if timeout is None or self.dialect != 'postgresql':
            return None
        # SET LOCAL ends with the transaction, so a pooled connection does not keep it
        return f"SET LOCAL statement_timeout = {max(1, math.ceil(timeout * 1000))}"

    def get_tables(self) -> list[str]:
        """Return the list of available tables."""
        # If specific tables were provided, use those
        if isinstance(self.tables, (dict, list)):
            return [
                t for t in list(self.tables)
                if not self._is_table_excluded(t)
            ]

        # Otherwise, inspect the database
        inspector = self._inspector
        schema_name = self.schema

        tables = []
        if schema_name:
            # Get tables from specific schema
            table_names = inspector.get_table_names(schema=schema_name)
            tables.extend([f"{schema_name}.{t}" for t in table_names])
        else:
            # Get tables from all schemas
            for schema in inspector.get_schema_names():
                if schema.lower() in self._system_schemas:
                    continue
                table_names = inspector.get_table_names(schema=schema)
                for table in table_names:
                    # For SQLite, skip the schema prefix if it's 'main'
                    if schema == 'main' and self.dialect == 'sqlite':
                        full_name = table
                    else:
                        full_name = f"{schema}.{table}" if schema else table
                    tables.append(full_name)

        # Filter out excluded tables
        return [t for t in tables if not self._is_table_excluded(t)]

    @cached
    def get(self, table: str, **query):
        """Retrieve data from a table with optional filtering."""
        query.pop('__dask', None)
        sql_expr = self.get_sql_expr(table)
        sql_transforms = query.pop('sql_transforms', [])
        conditions = list(query.items())

        if self.filter_in_sql:
            sql_transforms = [SQLFilter(conditions=conditions, read=self.dialect, boolean_literals=self.dialect not in NO_BOOLEAN_LITERALS)] + sql_transforms

        for st in sql_transforms:
            sql_expr = self._in_dialect(st).apply(sql_expr)

        params = self.table_params.get(table, None)
        df = self.fetch(sql_expr, params)
        if not self.filter_in_sql:
            df = Filter.apply_to(df, conditions=conditions)
        return df

    async def get_async(self, table: str, **query):
        """
        Return a table asynchronously; optionally filtered by the given query.

        Parameters
        ----------
        table : str
             The name of the table to query
        query : dict
             A dictionary containing all the query parameters

        Returns
        -------
        DataFrame
            A DataFrame containing the queried table.
        """
        query.pop('__dask', None)
        sql_expr = self.get_sql_expr(table)
        sql_transforms = query.pop('sql_transforms', [])
        conditions = list(query.items())

        if self.filter_in_sql:
            sql_transforms = [SQLFilter(conditions=conditions, read=self.dialect, boolean_literals=self.dialect not in NO_BOOLEAN_LITERALS)] + sql_transforms

        for st in sql_transforms:
            sql_expr = self._in_dialect(st).apply(sql_expr)

        params = self.table_params.get(table, None)
        return await self.execute_async(sql_expr, params)

    def _load_schema(self, table: str, limit: int | None, shuffle: bool) -> dict[str, Any]:
        try:
            return super()._load_schema(table, limit, shuffle)
        except Exception as e:
            self.param.warning(f"Schema retrieval failed: {e}")
            return {}

    def _get_table_metadata(self, tables: list[str]) -> dict[str, Any]:
        """
        Generate metadata for tables using SQLAlchemy's inspector.

        Parameters
        ----------
        tables : list[str]
            List of table names to get metadata for

        Returns
        -------
        dict
            Dictionary mapping table names to their metadata
        """
        inspector = self._inspector
        metadata = {}

        for table_name in tables:
            # Parse schema and table name
            parts = table_name.split('.')
            if len(parts) == 2:
                schema_name, table_only = parts
            else:
                schema_name = self.schema
                table_only = table_name

            try:
                # Get column information
                columns = inspector.get_columns(table_only, schema=schema_name)
                column_metadata = {}
                for col in columns:
                    column_metadata[col['name']] = {
                        'description': col.get('comment', ''),
                        'data_type': str(col['type']),
                    }

                # Get table comment if available
                table_comment = ''
                try:
                    table_info = inspector.get_table_comment(
                        table_only, schema=schema_name
                    )
                    table_comment = table_info.get('text', '')
                except Exception:
                    pass

                # Try to get row count (not all databases support this efficiently)
                row_count = None
                try:
                    count_sql = f"SELECT COUNT(*) FROM {table_name}"
                    params = self.table_params.get(table_name, None)
                    count_df = self.execute(count_sql, params)
                    row_count = int(count_df.iloc[0, 0])
                except Exception:
                    pass

                metadata[table_name] = {
                    'description': table_comment,
                    'columns': column_metadata,
                    'rows': row_count,
                    'updated_at': None,
                    'created_at': None,
                }

            except Exception as e:
                self.param.warning(
                    f"Failed to get metadata for table {table_name}: {e}"
                )
                metadata[table_name] = {
                    'description': '',
                    'columns': {},
                    'rows': None,
                    'updated_at': None,
                    'created_at': None,
                }

        return metadata

    def close(self):
        """
        Close the database connection and dispose of the engine.

        This method should be called when the source is no longer needed to prevent
        connection leaks and properly clean up server-side resources.
        """
        if self._engine is not None:
            self._engine.dispose()
            self._engine = None

        self._inspector_cache = None
