from __future__ import annotations

import asyncio
import contextlib
import datetime
import json
import threading

from typing import Any

import pandas as pd
import param

try:
    import google.auth

    from google.auth.credentials import Credentials
    from google.auth.exceptions import DefaultCredentialsError
    from google.cloud import bigquery, exceptions
    from google.cloud.bigquery.client import Client
except ImportError as e:
    raise ImportError(
        "BigQuerySource requires the 'google-cloud-bigquery' package. "
        "Install it with: pip install lumen[bigquery]"
    ) from e

from tqdm import tqdm

from ..transforms.sql import SQLFilter, SQLMinMax
from ..util import to_backend
from .base import BaseSQLSource, QueryTimeoutError, cached


def _cancel_job(job) -> None:
    with contextlib.suppress(Exception):
        job.cancel()


class BigQuerySource(BaseSQLSource):
    """
    BigQuerySource provides access to a Google BigQuery project.
    """

    datasets = param.List(default=None, doc="List of datasets to include")

    filter_in_sql = param.Boolean(default=True, doc="Whether to apply filters in SQL or in-memory.")

    location = param.String(doc="Location where the project resides.")

    project_id = param.String(doc="The Google Cloud's project ID.")

    service_account_info = param.Dict(default=None, precedence=-1, doc="""
       A service account key, the JSON Google Cloud gives for it read into a dict,
       to sign in with instead of the environment's default credentials.""")

    tables = param.ClassSelector(class_=(list, dict), doc="""
       A list of tables or a dictionary mapping from table name to a SQL query.""")

    dialect = "bigquery"

    _cache_by_params = True

    # Mapping from Python types to BigQuery parameter types
    _BQ_TYPE_MAPPING = {
        bool: "BOOL",
        int: "INT64",
        float: "FLOAT64",
        str: "STRING",
        bytes: "BYTES",
        datetime.date: "DATE",
        datetime.datetime: "TIMESTAMP",
        pd.Timestamp: "TIMESTAMP",
    }

    def __init__(self, **params) -> None:
        self._metadata__client: Client | None = None
        self._sql__client: Client | None = None
        self._credentials: Credentials | None = None
        self._cached_tables: list[str] | None = None
        self._metadata_lock = threading.Lock()
        # Creates each client once; one per access leaked its HTTP pool.
        # Reentrant because authorizing can fill in project_id, whose watcher
        # resets the clients from inside the lazy getters.
        self._client_lock = threading.RLock()
        super().__init__(**params)

    def _create_client(
        self,
        project_id: str | None = None,
        location: str | None = None,
    ) -> Client | None:
        client = None
        kwargs = {"credentials": self._credentials}
        if project_id is not None:
            kwargs["project"] = project_id
        if location is not None:
            kwargs["location"] = location
        try:
            client = bigquery.Client(**kwargs)
        except Exception as e:
            msg = "Unable to create a BigQuery client."
            raise exceptions.ClientError(msg) from e

        return client

    @property
    def _sql_client(self):
        with self._client_lock:
            if self._sql__client is None:
                if not self._credentials:
                    self._authorize()
                self._sql__client = self._create_client(location=self.location)
            return self._sql__client

    @property
    def _metadata_client(self):
        with self._client_lock:
            if self._metadata__client is None:
                if not self._credentials:
                    self._authorize()
                self._metadata__client = self._create_client(project_id=self.project_id, location=self.location)
            return self._metadata__client

    @param.depends('location', 'project_id', watch=True)
    def _reset_clients(self):
        self._take_clients()

    def _take_clients(self, *, credentials: bool = False) -> None:
        """Swap the clients out under the lock and close them once it is released."""
        with self._client_lock:
            clients = (self._sql__client, self._metadata__client)
            self._sql__client = self._metadata__client = None
            if credentials:
                self._credentials = None
        for client in clients:
            if client is not None:
                client.close()

    def _filter_dataset(self, dataset: str):
        return False

    def _authorize(self) -> None:
        """Get the default credentials for the current environment.

        To enable application default credentials with the Cloud SDK for the first time, run the
        following manually.

            gcloud init

        To manually enable authentication, run the following.

            gcloud auth application-default login

        This method will attempt to connect to Google Cloud using the SDK after you have run
        `gcloud init`.

        Returns
        -------
        None

        Raises
        ------
        DefaultCredentialsError
            This error is raised if no default credentials can be found. To prevent this in the
            future, you will need to run `gcloud init` at least once.
        """
        if self.service_account_info:
            from google.oauth2 import service_account

            self._credentials = service_account.Credentials.from_service_account_info(
                self.service_account_info, scopes=["https://www.googleapis.com/auth/cloud-platform"],
            )
            if not self.project_id:
                self.project_id = self.service_account_info.get("project_id") or ""
            return
        try:
            self._credentials, project_id = google.auth.default()  # pyright: ignore [reportAttributeAccessIssue]
        except DefaultCredentialsError as exc:
            msg = (
                "No default credentials can be found. Please run `gcloud init` at least once "
                "to create default credentials to your Google Cloud project."
            )
            raise DefaultCredentialsError(msg) from exc

        if self.project_id == "":
            self.project_id = project_id

    def _get_bq_param_type(self, value: Any) -> str:
        """
        Determine the BigQuery parameter type from a Python value.

        Parameters
        ----------
        value : Any
            The parameter value

        Returns
        -------
        str
            The BigQuery type string (e.g., 'STRING', 'INT64', 'FLOAT64', etc.)
        """
        # Direct type lookup (handles most cases)
        value_type = type(value)
        if value_type in self._BQ_TYPE_MAPPING:
            return self._BQ_TYPE_MAPPING[value_type]

        # Check MRO (Method Resolution Order) for subclasses
        # This handles subclasses of datetime, custom date types, etc.
        for base_type in value_type.__mro__[1:]:
            if base_type in self._BQ_TYPE_MAPPING:
                return self._BQ_TYPE_MAPPING[base_type]

        # Default to STRING for unknown types
        return "STRING"

    def _build_query_config(self, params: list | dict) -> bigquery.QueryJobConfig:
        """
        Build a BigQuery QueryJobConfig with the appropriate query parameters.

        Parameters
        ----------
        params : list | dict
            Either a list of positional parameters or dict of named parameters

        Returns
        -------
        bigquery.QueryJobConfig
            Configuration object with query parameters set
        """
        if isinstance(params, list):
            # Positional parameters (? placeholders)
            query_parameters = [
                bigquery.ScalarQueryParameter(None, self._get_bq_param_type(param), param)
                for param in params
            ]
        else:
            # Named parameters (@name placeholders)
            query_parameters = [
                bigquery.ScalarQueryParameter(name, self._get_bq_param_type(value), value)
                for name, value in params.items()
            ]

        return bigquery.QueryJobConfig(query_parameters=query_parameters)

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
        if params:
            kwargs['job_config'] = self._build_query_config(params)
        return self._sql_client.query_and_wait(sql_query, *args, **kwargs).to_dataframe()

    async def execute_async(self, sql_query: str, params: list | dict | None = None, *args, **kwargs) -> pd.DataFrame:
        """
        Executes a SQL query asynchronously and returns the result as a DataFrame.

        This implementation runs queries asynchronously using BigQuery's job API.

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
        if params:
            kwargs['job_config'] = self._build_query_config(params)
        return await self._run_job(sql_query, None, *args, **kwargs)

    async def _run_job(self, sql_query: str, deadline: float | None, *args, **kwargs) -> pd.DataFrame:
        """
        Runs a query job and downloads its result. Every client call runs
        in a worker thread, so a slow request does not hold up the event
        loop, and gets the time left until the loop time `deadline`. A job
        given up on, or whose polling fails, is cancelled, also when its
        submission completes later.
        """
        loop = asyncio.get_running_loop()

        def remaining() -> dict[str, float]:
            return {} if deadline is None else {'timeout': max(deadline - loop.time(), 0.001)}

        def cancel(job) -> None:
            # A job left running keeps using, and billing, warehouse slots after the caller gave up
            try:
                loop.run_in_executor(None, _cancel_job, job)
            except RuntimeError:
                # The loop is closing, so its executor takes no more work
                _cancel_job(job)

        def cancel_submitted(submitted: asyncio.Future) -> None:
            if not submitted.cancelled() and submitted.exception() is None:
                cancel(submitted.result())

        def submit_job():
            return self._sql_client.query(sql_query, *args, **kwargs, **remaining())

        submit = loop.run_in_executor(None, submit_job)
        try:
            job = await asyncio.shield(submit)
        except asyncio.CancelledError:
            submit.add_done_callback(cancel_submitted)
            raise
        try:
            while not await asyncio.to_thread(lambda: job.done(**remaining())):
                await asyncio.sleep(0.1)
            return await asyncio.to_thread(job.to_dataframe)
        except BaseException:
            # Also a poll that times out or fails leaves the job running otherwise
            cancel(job)
            raise

    async def execute_with_timeout(self, sql_query: str, timeout: float | None, fetch: bool = False):
        """
        Executes a SQL query as a BigQuery job, cancelling the job if it
        does not finish, including downloading and converting its result,
        within `timeout` seconds.
        """
        loop = asyncio.get_running_loop()
        deadline = None if timeout is None else loop.time() + timeout

        async def run():
            df = await self._run_job(sql_query, deadline)
            return await asyncio.to_thread(to_backend, df, self.dataframe_backend) if fetch else df

        try:
            return await asyncio.wait_for(run(), timeout)
        except TimeoutError as e:
            raise QueryTimeoutError(f"The query did not finish within {timeout} seconds.") from e

    def get_tables(self) -> list[str]:
        """Get a list of available tables for the project.

        Returns
        -------
        list[str]
            Table names are composed of f"{project_id}.{dataset_id}.{table_id}".
        """
        if self.tables:
            return list(self.tables)
        elif self._cached_tables:
            return self._cached_tables

        table_references = []
        project_id = self._metadata_client.project
        dataset_records = list(self._metadata_client.list_datasets())
        for dataset_record in tqdm(dataset_records):
            dataset_id = dataset_record.dataset_id
            if (self.datasets is not None and dataset_id not in self.datasets) or self._filter_dataset(dataset_id):
                continue
            table_records = self._metadata_client.list_tables(dataset=dataset_id)
            table_ids = [
                table_record.table_id
                for table_record in table_records
                if table_record.table_id is not None
            ]
            for table_id in table_ids:
                table_references.append(f"{project_id}.{dataset_id}.{table_id}")

        self._cached_tables = table_references
        return table_references

    def get_sql_expr(self, table: str) -> str:
        if isinstance(self.tables, dict):
            if table not in self.tables:
                raise KeyError(f"Table {table!r} not found in {list(self.tables)}.")
            return self.tables[table]
        return f"SELECT * FROM {table}"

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
        source: BigQuerySource
        """
        if params is None:
            params = {}
        source_params = dict(self.param.values(), **kwargs)
        source_params.pop("name", None)
        source_params["tables"] = tables
        if params:
            source_params["table_params"] = params
        return type(self)(**source_params)

    def _get_dataset_metadata(self, datasets: list[str] | None = None) -> dict:
        """Get metadata for all available datasets in the project.

        Parameters
        ----------
        datasets: list[str] | None

        Returns
        -------
        dict
        """
        data = {}
        for record in self._metadata_client.list_datasets():
            dataset_id = record.dataset_id
            if (datasets is not None and dataset_id not in datasets):
                continue
            project_id = record.project
            dataset = self._metadata_client.get_dataset(dataset_ref=f"{project_id}.{dataset_id}")
            data[dataset_id] = {
                "friendly_name": dataset.friendly_name,
                "description": dataset.description,
                "created": str(dataset.created),
                "modified": str(dataset.modified),
            }
        return data

    def _get_tables_metadata(self, project_id: str, dataset_id: str, tables: list[str] | None = None) -> dict:
        """Get metadata for all tables associated with the given dataset.

        Parameters
        ----------
        project_id : str
            The BigQuery project ID.
        dataset_id : str
            The dataset ID within the given project.

        Returns
        -------
        dict
        """
        data = {}
        for record in self._metadata_client.list_tables(dataset=dataset_id):
            table_id = record.table_id
            table_reference = f"{project_id}.{dataset_id}.{table_id}"
            if tables and table_reference not in tables:
                continue
            table = self._metadata_client.get_table(table=table_reference)
            table_clustering_fields = json.dumps(table.clustering_fields)
            if table_clustering_fields == "null":
                table_clustering_fields = None
            table_labels = json.dumps(table.labels)
            if table_labels == "null":
                table_labels = None

            columns = {}
            for column in table.schema:
                column_fields = []
                for column_field in column.fields:
                    field_datum = column_field.__dict__["_properties"]
                    column_fields.append(field_datum)
                if column_fields:
                    column_fields = json.dumps(column_fields)
                else:
                    column_fields = None
                columns[column.name] = {
                    "type": column.field_type,
                    "description": column.description,
                    "fields": column_fields,
                }
            data[table_reference] = {
                "columns": columns,
                "friendly_name": table.friendly_name,
                "description": table.description,
                "created": str(table.created),
                "modified": str(table.modified),
                "num_rows": table.num_rows,
                "clustering_fields": table_clustering_fields,
                "labels": table_labels,
            }
        return data

    def _get_table_metadata(self, tables: list[str]) -> dict:
        if self.datasets is None:
            datasets = [record.dataset_id for record in self._metadata_client.list_datasets()]
        else:
            datasets = self.datasets
        metadata = {}
        for dataset in datasets:
            if self.datasets is None or dataset in self.datasets:
                metadata.update(self._get_tables_metadata(self.project_id, dataset, tables))
        return metadata

    def _get_table(self, table: str):
        with self._metadata_lock:
            return self._metadata_client.get_table(table=table)

    def _get_table_schema(
        self,
        table: str,
        limit: int | None = None,
        shuffle: bool = False,
    ) -> dict[str, dict[str, Any]] | dict[str, Any]:
        schema = {}
        bq_table = self._get_table(table)
        enums = []
        min_maxes = []
        for column in bq_table.schema:
            column_name = column.name
            if column_name in schema:
                continue
            column_type = column.field_type

            if column_type == "STRING":
                schema[column_name] = {"type": "string", "enum": []}
                enums.append(column_name)
            elif column_type in ["TIMESTAMP", "DATE"]:
                schema[column_name] = {
                    "type": "str",
                    "format": "datetime",
                    "min": "",
                    "max": "",
                }
                min_maxes.append(column_name)
            elif column_type in ["FLOAT", "INTEGER"]:
                schema[column_name] = {
                    "type": "integer" if column_type == "INTEGER" else "number",
                }
                min_maxes.append(column_name)
            elif column_type == "BOOLEAN":
                schema[column_name] = {"type": column_type.lower()}
            elif column_type == "RECORD":
                print(f"{column_name} is of type {column_type}, which we currently ignore.")  # noqa: T201
                continue

        sql_expr = self.get_sql_expr(table)
        for col in enums:
            distinct_expr = f"SELECT DISTINCT {col} FROM {sql_expr} LIMIT 1000"
            distinct = self.execute(distinct_expr)
            schema[col]['enum'] = distinct[col].tolist()

        if not min_maxes:
            return schema

        minmax_expr = SQLMinMax(columns=min_maxes, read=self.dialect).apply(sql_expr)
        minmax_expr = ' '.join(minmax_expr.splitlines())
        minmax_data = self.execute(minmax_expr)
        for col in min_maxes:
            kind = minmax_data[col].dtype.kind
            if kind in 'iu':
                cast = int
            elif kind == 'f':
                cast = float
            elif kind == 'M':
                cast = str
            else:
                cast = lambda v: v

            # some dialects, like snowflake output column names to UPPERCASE regardless of input case
            min_col = f'{col}_min' if f'{col}_min' in minmax_data else f'{col}_MIN'
            min_data = minmax_data[min_col].iloc[0]
            max_col = f'{col}_max' if f'{col}_max' in minmax_data else f'{col}_MAX'
            max_data = minmax_data[max_col].iloc[0]
            schema[col]['inclusiveMinimum'] = min_data if pd.isna(min_data) else cast(min_data)
            schema[col]['inclusiveMaximum'] = max_data if pd.isna(max_data) else cast(max_data)
        return schema

    def _load_schema(self, table: str, limit: int | None, shuffle: bool) -> dict[str, Any]:
        if isinstance(self.tables, dict) or limit:
            # BigQuery sampling is extremely slow, so we don't shuffle.
            return super()._load_schema(table, limit, shuffle=False)
        return self._get_table_schema(table)

    @cached
    def get(self, table, **query):
        query.pop("__dask", None)
        sql_expr = self.get_sql_expr(table)
        sql_transforms = query.pop("sql_transforms", [])
        conditions = list(query.items())
        filter_in_sql = bool(self.filter_in_sql)
        if filter_in_sql:
            sql_transforms = [SQLFilter(conditions=conditions, read=self.dialect)] + sql_transforms
        for st in sql_transforms:
            sql_expr = self._in_dialect(st).apply(sql_expr)
        return self.fetch(sql_expr, self.table_params.get(table, []))

    async def get_async(self, table, **query):
        """
        Retrieve a table from BigQuery asynchronously with optional filtering.

        Parameters
        ----------
        table : str
            The table name to query
        **query : dict
            Query parameters and filters to apply

        Returns
        -------
        pd.DataFrame
            The filtered table data as a pandas DataFrame
        """
        query.pop("__dask", None)
        sql_expr = self.get_sql_expr(table)
        sql_transforms = query.pop("sql_transforms", [])
        conditions = list(query.items())
        filter_in_sql = bool(self.filter_in_sql)
        if filter_in_sql:
            sql_transforms = [SQLFilter(conditions=conditions, read=self.dialect)] + sql_transforms
        for st in sql_transforms:
            sql_expr = self._in_dialect(st).apply(sql_expr)
        return await self.execute_async(sql_expr, self.table_params.get(table, []))

    def close(self):
        """
        Close the BigQuery client connections, releasing associated resources.

        This method should be called when the source is no longer needed to prevent
        connection leaks and properly clean up resources.
        """
        self._take_clients(credentials=True)
        self._cached_tables = None
