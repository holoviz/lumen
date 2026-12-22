"""
The Databricks, Azure SQL, Synapse, Azure Blob Storage and Google Cloud
Storage connectors: the sources and connection arguments they build, and
their dialects under the query check and access rules. No live service is
reached; the SQL Server drivers are replaced at their connect call.
"""
import sys
import types

from pathlib import Path

import param
import pytest

pytest.importorskip("duckdb")

from lumen.data.stats import (
    SQLAlchemyStatsAdapter, StatsAdapter, get_adapter, quote_identifier,
)
from lumen.flowdash import connectors as connectors_module
from lumen.flowdash.access import file_reads
from lumen.flowdash.checks import check_query
from lumen.flowdash.connectors import (
    AZURE_SQL, AZURE_STORAGE, DATABRICKS, GCS, SYNAPSE, ConnectorError,
    connectors, stored_values,
)
from lumen.sources.base import BaseSQLSource

STATIC = Path(connectors_module.__file__).parent / "static" / "connectors"

HOST = "dbc-a1b2c3d4-e5f6.cloud.databricks.com"


@pytest.fixture
def sqlalchemy_source(monkeypatch):
    """The parameters the connectors build their SQLAlchemySource with."""
    built = []

    def source(**params):
        built.append(params)
        return params

    monkeypatch.setattr("lumen.sources.sqlalchemy.SQLAlchemySource", source)
    return built


@pytest.fixture
def duckdb_source(monkeypatch):
    """The parameters the connectors build their DuckDBSource with, without installing extensions."""
    built = []

    def source(**params):
        built.append(params)
        return types.SimpleNamespace(**params)

    monkeypatch.setattr("lumen.sources.duckdb.DuckDBSource", source)
    return built


# ---------------------------------------------------------------------------
# The connectors and their tiles


def test_each_connector_names_its_group_icon_and_secret_fields():
    assert {
        name: (c.group, c.icon, [f.name for f in c.fields if f.secret])
        for name, c in connectors().items() if c in (DATABRICKS, AZURE_SQL, SYNAPSE, AZURE_STORAGE, GCS)
    } == {
        "databricks": ("Warehouses", "databricks.svg", ["token", "client_secret"]),
        "azure_sql": ("Databases", "", ["password", "client_secret"]),
        "synapse": ("Warehouses", "", ["password", "client_secret"]),
        "azure_storage": ("Lakes and object storage", "", ["account_key", "client_secret"]),
        "gcs": ("Lakes and object storage", "googlecloudstorage.svg", ["secret"]),
    }
    for connector in connectors().values():
        assert connector.group in (
            "Files and URLs", "Warehouses", "Databases", "Lakes and object storage", "Semantic layers", "Other",
        )
        if connector.icon:
            svg = (STATIC / connector.icon).read_text()
            assert svg.startswith("<svg") and connector.icon in (STATIC / "README.md").read_text()


def test_the_connectors_check_the_hosts_they_connect_to_and_bind_secrets_to_them():
    assert (DATABRICKS.hosts, AZURE_SQL.hosts, SYNAPSE.hosts) == (("server_hostname",),) + (("server",),) * 2
    assert DATABRICKS.location_fields == ("server_hostname", "http_path")
    assert AZURE_SQL.location_fields == ("server", "port", "database")
    # The storage account and GCS hosts are Azure's and Google's own, made from the account and bucket.
    assert (AZURE_STORAGE.hosts, GCS.hosts) == ((), ())
    assert AZURE_STORAGE.location_fields == ("account", "tenant_id")


def test_missing_drivers_name_the_extra_that_installs_them(monkeypatch):
    monkeypatch.setattr(connectors_module, "_importable", lambda *modules: False)
    assert DATABRICKS.missing() == (
        "Connecting Databricks needs sqlalchemy, databricks.sqlalchemy, which this server does not have. "
        "Install it with `pip install 'lumen[databricks]'`."
    )
    assert AZURE_SQL.missing().endswith("needs sqlalchemy, pymssql or pyodbc, which this server does not have. "
                                        "Install it with `pip install 'lumen[azure-sql]'`.")


@pytest.mark.parametrize(("connector", "values"), [
    (DATABRICKS, {"server_hostname": HOST, "http_path": "/sql/1.0/warehouses/abc", "token": "dapi-secret-1"}),
    (DATABRICKS, {"server_hostname": HOST, "http_path": "/sql/1.0/warehouses/abc", "auth": "oauth",
                  "client_id": "sp-id", "client_secret": "dose-secret-1"}),
    (AZURE_SQL, {"server": "s.database.windows.net", "database": "db", "user": "ana", "password": "pw-secret-1"}),
    (SYNAPSE, {"server": "w.sql.azuresynapse.net", "database": "db", "auth": "service_principal",
               "client_id": "app-id", "client_secret": "sp-secret-1"}),
    (AZURE_STORAGE, {"account": "acct", "paths": "az://sales/x.parquet", "account_key": "a2V5LXNlY3JldA=="}),
    (AZURE_STORAGE, {"account": "acct", "paths": "az://sales/x.parquet", "auth": "service_principal",
                     "tenant_id": "t", "client_id": "c", "client_secret": "sp-secret-2"}),
    (GCS, {"paths": "gs://b/x.parquet", "key_id": "GOOG1", "secret": "hmac-secret-1"}),
])
def test_secrets_are_kept_encrypted_and_never_in_the_options(secret_key, connector, values):
    options, secret = stored_values(connector, values)
    secrets = {f.name for f in connector.fields if f.secret}
    assert secret is not None and not secrets & set(options)
    assert not any(values[name] in str(options) or values[name] in str(secret) for name in secrets & set(values))
    assert connector.problems(values) == []
    assert not any(values[name] in connector.describe(values) for name in secrets & set(values))


# ---------------------------------------------------------------------------
# Databricks


def test_databricks_signs_in_with_a_personal_access_token(sqlalchemy_source):
    pytest.importorskip("sqlalchemy")
    DATABRICKS.build({
        "server_hostname": f"https://{HOST}/", "http_path": "/sql/1.0/warehouses/abc123", "token": "dapi/1+2",
        "catalog": "main", "schema": "sales", "tables": "orders, customers",
    })
    from sqlalchemy.engine import make_url

    url = make_url(sqlalchemy_source[-1]["url"])
    assert (url.drivername, url.username, url.password, url.host) == ("databricks", "token", "dapi/1+2", HOST)
    assert dict(url.query) == {"http_path": "/sql/1.0/warehouses/abc123", "catalog": "main", "schema": "sales"}
    assert (sqlalchemy_source[-1]["schema"], sqlalchemy_source[-1]["tables"]) == ("sales", ["orders", "customers"])
    assert DATABRICKS.describe({"server_hostname": f"https://{HOST}/", "catalog": "main", "schema": "sales"}) == (
        f"databricks://{HOST}/main/sales"
    )


@pytest.mark.parametrize(("field", "value", "error"), [
    ("server_hostname", f"{HOST}/sql/1.0", "server hostname is a host name"),
    ("server_hostname", f"user@{HOST}", "server hostname is a host name"),
    ("server_hostname", f"ftp://{HOST}", "server hostname is a host name"),
    ("server_hostname", f"http://{HOST}", "server hostname is a host name"),
    ("server_hostname", f"{HOST}:8443", "server hostname is a host name"),
    ("http_path", "/sql/1.0/warehouses/abc?x=1", "HTTP path is the warehouse's path"),
    ("http_path", "/sql/1.0/warehouses/abc#x", "HTTP path is the warehouse's path"),
    ("http_path", "/sql//warehouses", "HTTP path is the warehouse's path"),
])
def test_databricks_refuses_a_host_or_http_path_carrying_other_url_parts(sqlalchemy_source, field, value, error):
    pytest.importorskip("sqlalchemy")
    values = {"server_hostname": HOST, "http_path": "/sql/1.0/warehouses/abc", "token": "t", field: value}
    with pytest.raises(ConnectorError, match=error):
        DATABRICKS.build(values)


class _Response:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


def test_databricks_oauth_fetches_a_token_from_the_workspace_and_reuses_it_until_it_expires(
    sqlalchemy_source, monkeypatch,
):
    pytest.importorskip("sqlalchemy")
    requests = pytest.importorskip("requests")
    posts = []
    now = [1000.0]
    tokens = iter(["tok-1", "tok-2"])

    def post(url, **kwargs):
        posts.append((url, kwargs))
        return _Response(200, {"access_token": next(tokens), "expires_in": 3600})

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr("time.monotonic", lambda: now[0])
    DATABRICKS.build({
        "server_hostname": HOST, "http_path": "/sql/1.0/warehouses/abc", "auth": "oauth",
        "client_id": "sp-id", "client_secret": "sp-secret",
    })
    params = sqlalchemy_source[-1]
    from sqlalchemy.engine import make_url

    url = make_url(params["url"])
    assert (url.username, url.password) == (None, None)
    headers = params["connect_args"]["credentials_provider"]()
    assert headers() == {"Authorization": "Bearer tok-1"}
    assert headers() == {"Authorization": "Bearer tok-1"}
    assert posts == [(f"https://{HOST}/oidc/v1/token", {
        "data": {"grant_type": "client_credentials", "scope": "all-apis"}, "auth": ("sp-id", "sp-secret"),
        "timeout": 30, "allow_redirects": False,
    })]
    now[0] += 3600 - 30
    assert headers() == {"Authorization": "Bearer tok-2"} and len(posts) == 2


def test_databricks_oauth_says_the_credentials_were_refused_without_quoting_them(sqlalchemy_source, monkeypatch):
    pytest.importorskip("sqlalchemy")
    requests = pytest.importorskip("requests")
    monkeypatch.setattr(requests, "post", lambda url, **kwargs: _Response(401, {"error": "invalid_client"}))
    DATABRICKS.build({
        "server_hostname": HOST, "http_path": "/sql/1.0/warehouses/abc", "auth": "oauth",
        "client_id": "sp-id", "client_secret": "sp-secret",
    })
    headers = sqlalchemy_source[-1]["connect_args"]["credentials_provider"]()
    with pytest.raises(ConnectorError, match=r"refused the service principal's client ID and secret \(HTTP 401\)") as e:
        headers()
    assert "sp-secret" not in str(e.value)


@pytest.mark.parametrize("response", [
    _Response(200, {"token_type": "Bearer"}),
    _Response(200, ["not", "an", "object"]),
])
def test_databricks_oauth_refuses_an_answer_without_an_access_token(sqlalchemy_source, monkeypatch, response):
    pytest.importorskip("sqlalchemy")
    requests = pytest.importorskip("requests")
    monkeypatch.setattr(requests, "post", lambda url, **kwargs: response)
    DATABRICKS.build({
        "server_hostname": HOST, "http_path": "/sql/1.0/warehouses/abc", "auth": "oauth",
        "client_id": "sp-id", "client_secret": "sp-secret",
    })
    with pytest.raises(ConnectorError, match="without an access token"):
        sqlalchemy_source[-1]["connect_args"]["credentials_provider"]()()


def test_databricks_oauth_answer_that_is_not_json_is_refused(sqlalchemy_source, monkeypatch):
    pytest.importorskip("sqlalchemy")
    requests = pytest.importorskip("requests")

    class Html(_Response):
        def json(self):
            raise ValueError("not json")

    monkeypatch.setattr(requests, "post", lambda url, **kwargs: Html(200, None))
    DATABRICKS.build({
        "server_hostname": HOST, "http_path": "/sql/1.0/warehouses/abc", "auth": "oauth",
        "client_id": "sp-id", "client_secret": "sp-secret",
    })
    with pytest.raises(ConnectorError, match="without an access token"):
        sqlalchemy_source[-1]["connect_args"]["credentials_provider"]()()


def test_two_builds_of_one_databricks_connection_share_a_repr_without_the_secret(sqlalchemy_source):
    pytest.importorskip("sqlalchemy")
    values = {
        "server_hostname": HOST, "http_path": "/sql/1.0/warehouses/abc", "auth": "oauth",
        "client_id": "sp-id", "client_secret": "sp-secret",
    }
    DATABRICKS.build(values)
    DATABRICKS.build(values)
    first, second = (repr(p["connect_args"]["credentials_provider"]) for p in sqlalchemy_source[-2:])
    assert first == second and "sp-id" in first and "sp-secret" not in first


def test_an_upper_case_https_scheme_is_accepted_on_a_host(sqlalchemy_source):
    pytest.importorskip("sqlalchemy")
    DATABRICKS.build({"server_hostname": f"HTTPS://{HOST}/", "http_path": "/sql/1.0/warehouses/abc", "token": "t"})
    assert HOST in sqlalchemy_source[-1]["url"]


# ---------------------------------------------------------------------------
# Azure SQL and Synapse


@pytest.fixture
def fake_driver(monkeypatch):
    """Install a stand-in DB-API module ``name`` whose connect records its arguments and refuses the login."""
    calls = []

    class LoginFailed(Exception):
        pass

    def install(name, **attrs):
        module = types.ModuleType(name)

        def connect(*args, **kwargs):
            calls.append((args, kwargs))
            raise LoginFailed("Login failed")

        module.connect = connect
        module.Error = LoginFailed
        module.paramstyle = "pyformat" if name == "pymssql" else "qmark"
        for key, value in attrs.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)
        return module

    install.calls = calls
    return install


def _connect(source):
    with pytest.raises(Exception, match="Login failed"):
        source._engine.connect()


def test_azure_sql_signs_in_with_a_sql_login_through_pymssql_with_encryption(fake_driver, monkeypatch):
    pytest.importorskip("sqlalchemy")
    fake_driver("pymssql", __version__="2.4.8")
    monkeypatch.setattr(connectors_module, "_importable", lambda *m: "pymssql" in m)
    source = AZURE_SQL.build({
        "server": "https://myserver.database.windows.net/", "database": "sales", "user": "ana",
        "password": "p;w@d/1}", "schema": "mart", "tables": "orders",
    })
    assert (source.dialect, source.schema, source.tables) == ("mssql", "mart", ["orders"])
    _connect(source)
    assert fake_driver.calls == [((), {
        "host": "myserver.database.windows.net:1433", "database": "sales", "user": "ana", "password": "p;w@d/1}",
        "encryption": "require",
    })]


def test_a_service_principal_signs_in_through_the_odbc_driver(fake_driver, monkeypatch):
    """The ODBC connection string SQLAlchemy hands pyodbc's connect, with the secret quoted."""
    pytest.importorskip("sqlalchemy")
    fake_driver("pyodbc", version="5.5.0", drivers=lambda: ["ODBC Driver 18 for SQL Server"], SQL_WVARCHAR=-9,
                Cursor=type("Cursor", (), {}))
    monkeypatch.setattr(connectors_module, "_importable", lambda *m: "pyodbc" in m)
    source = SYNAPSE.build({
        "server": "myworkspace.sql.azuresynapse.net", "port": "1444", "database": "dw", "auth": "service_principal",
        "client_id": "app-id", "client_secret": "s;e}cret",
    })
    engine = source._engine
    (odbc,), _ = engine.dialect.create_connect_args(engine.url)
    login = "UID=app-id;PWD={s;e}}cret};"
    assert odbc.startswith(
        "DRIVER={ODBC Driver 18 for SQL Server};Server=myworkspace.sql.azuresynapse.net,1444;Database=dw;" + login
    )
    # SQLAlchemy orders the options it was given differently from one version to the next.
    assert set(odbc.removeprefix(odbc[:odbc.index(login) + len(login)]).split(";")) == {
        "Encrypt=yes", "Authentication=ActiveDirectoryServicePrincipal",
    }


def test_a_service_principal_without_the_odbc_driver_is_refused_with_why(monkeypatch, sqlalchemy_source):
    pytest.importorskip("sqlalchemy")
    monkeypatch.setattr(connectors_module, "_odbc_driver", lambda: None)
    with pytest.raises(ConnectorError, match="needs pyodbc and Microsoft's ODBC Driver 18 for SQL Server"):
        AZURE_SQL.build({
            "server": "s.database.windows.net", "database": "db", "auth": "service_principal",
            "client_id": "app-id", "client_secret": "secret",
        })
    assert sqlalchemy_source == []


def test_a_sql_login_uses_the_odbc_driver_where_pymssql_is_missing(monkeypatch, sqlalchemy_source):
    pytest.importorskip("sqlalchemy")
    monkeypatch.setattr(connectors_module, "_importable", lambda *m: False)
    monkeypatch.setattr(connectors_module, "_odbc_driver", lambda: "ODBC Driver 17 for SQL Server")
    AZURE_SQL.build({"server": "s.database.windows.net", "database": "db", "user": "ana", "password": "pw"})
    from sqlalchemy.engine import make_url

    url = make_url(sqlalchemy_source[-1]["url"])
    assert (url.drivername, url.username, url.password) == ("mssql+pyodbc", "ana", "pw")
    assert dict(url.query) == {"driver": "ODBC Driver 17 for SQL Server", "Encrypt": "yes"}


def test_a_sql_login_without_pymssql_or_the_odbc_driver_is_refused_with_why(monkeypatch, sqlalchemy_source):
    pytest.importorskip("sqlalchemy")
    monkeypatch.setattr(connectors_module, "_importable", lambda *m: False)
    monkeypatch.setattr(connectors_module, "_odbc_driver", lambda: None)
    with pytest.raises(ConnectorError, match="needs pymssql, or pyodbc with Microsoft's ODBC Driver 18"):
        AZURE_SQL.build({"server": "s.database.windows.net", "database": "db", "user": "ana", "password": "pw"})
    assert sqlalchemy_source == []


def test_a_sql_login_prefers_the_odbc_driver_which_verifies_the_certificate_over_pymssql(monkeypatch, sqlalchemy_source):
    pytest.importorskip("sqlalchemy")
    monkeypatch.setattr(connectors_module, "_importable", lambda *m: True)
    monkeypatch.setattr(connectors_module, "_odbc_driver", lambda: "ODBC Driver 18 for SQL Server")
    AZURE_SQL.build({"server": "s.database.windows.net", "database": "db", "user": "ana", "password": "pw"})
    from sqlalchemy.engine import make_url

    assert make_url(sqlalchemy_source[-1]["url"]).drivername == "mssql+pyodbc"


@pytest.mark.parametrize(("field", "value", "error"), [
    ("server", "s.database.windows.net/db", "server is a host name"),
    ("server", "s.database.windows.net;Database=other", "server is a host name"),
    ("server", "ana@s.database.windows.net", "server is a host name"),
    ("server", "tcp:s.database.windows.net,1433", "server is a host name"),
    ("server", "s.database.windows.net:1444", "server is a host name"),
    ("database", "db;Server=other", "database is a name"),
    ("database", "db?charset=x", "database is a name"),
    ("database", "{db}", "database is a name"),
    ("port", "x", "port is not a number"),
    ("port", "70000", "not a port number"),
])
def test_azure_sql_refuses_fields_carrying_other_connection_options(sqlalchemy_source, field, value, error):
    pytest.importorskip("sqlalchemy")
    values = {"server": "s.database.windows.net", "database": "db", "user": "ana", "password": "pw", field: value}
    with pytest.raises(ConnectorError, match=error):
        AZURE_SQL.build(values)
    assert sqlalchemy_source == []


def test_azure_sql_describes_its_location_without_the_password():
    values = {"server": "s.database.windows.net", "port": "1444", "database": "db", "user": "ana", "password": "pw"}
    assert AZURE_SQL.describe(values) == "mssql://ana@s.database.windows.net:1444/db"
    assert SYNAPSE.describe({
        "server": "w.sql.azuresynapse.net", "database": "dw", "auth": "service_principal", "client_id": "app",
    }) == "mssql://app@w.sql.azuresynapse.net/dw"


# ---------------------------------------------------------------------------
# Azure Blob Storage and ADLS Gen2


def test_azure_storage_reads_files_and_delta_tables_with_the_account_key_as_a_duckdb_secret(duckdb_source):
    source = AZURE_STORAGE.build({
        "account": "mystorage", "account_key": "a2V5+/==",
        "paths": "az://sales/orders.parquet\nabfss://lake/raw/customers-*.csv\naz://lake/gold/revenue/",
    })
    assert source.tables == {
        "orders": "SELECT * FROM read_parquet('az://sales/orders.parquet')",
        "customers": "SELECT * FROM read_csv_auto('abfss://lake/raw/customers-*.csv')",
        "revenue": "SELECT * FROM delta_scan('az://lake/gold/revenue/')",
    }
    assert source.initializers == [
        "INSTALL azure;", "LOAD azure;", "INSTALL delta;", "LOAD delta;",
        "CREATE OR REPLACE SECRET (TYPE azure, CONNECTION_STRING 'DefaultEndpointsProtocol=https;"
        "AccountName=mystorage;AccountKey=a2V5+/==;EndpointSuffix=core.windows.net');",
    ]
    assert AZURE_STORAGE.describe({"account": "mystorage", "paths": "az://a/x.parquet az://a/y.parquet"}) == (
        "az://a/x.parquet and 1 more in mystorage"
    )


def test_azure_storage_signs_in_with_a_service_principal_or_reads_a_public_container(duckdb_source):
    source = AZURE_STORAGE.build({
        "account": "mystorage", "paths": "az://sales/orders.parquet", "auth": "service_principal",
        "tenant_id": "contoso.onmicrosoft.com", "client_id": "0000-1111", "client_secret": "it's-secret",
    })
    assert source.initializers == [
        "INSTALL azure;", "LOAD azure;",
        "CREATE OR REPLACE SECRET (TYPE azure, PROVIDER service_principal, TENANT_ID 'contoso.onmicrosoft.com', "
        "CLIENT_ID '0000-1111', CLIENT_SECRET 'it''s-secret', ACCOUNT_NAME 'mystorage');",
    ]
    source = AZURE_STORAGE.build({"account": "mystorage", "paths": "az://open/x.csv", "auth": "none"})
    assert source.initializers[-1] == "CREATE OR REPLACE SECRET (TYPE azure, PROVIDER config, ACCOUNT_NAME 'mystorage');"


@pytest.mark.parametrize(("values", "error"), [
    # Paths naming a host, another account or another scheme: the account is the Storage account field.
    ({"paths": "az://other.blob.core.windows.net/c/x.parquet"}, "is not an az://container/path"),
    ({"paths": "abfss://c@other.dfs.core.windows.net/x.parquet"}, "is not an az://container/path"),
    ({"paths": "https://mystorage.blob.core.windows.net/c/x.parquet"}, "is not an az://container/path"),
    ({"paths": "s3://bucket/x.parquet"}, "is not an az://container/path"),
    ({"paths": "az://sales/"}, "is not an az://container/path"),
    ({"paths": "az://-c-/x.parquet"}, "is not an az://container/path"),
    ({"paths": "az://sales/x.json"}, "is not a Parquet or CSV file or a Delta table"),
    ({"paths": "az://sales/*/"}, "is not a Parquet or CSV file or a Delta table"),
    # Fields written into the secret, which must not add another endpoint or option to it.
    ({"account_key": "a2V5;BlobEndpoint=http://169.254.169.254/"}, "not a storage account key"),
    ({"account": "my.storage"}, "storage account is its name"),
    ({"account": "MyStorage"}, "storage account is its name"),
    ({"auth": "service_principal", "tenant_id": "t/../x", "client_id": "c", "client_secret": "s"}, "tenant ID is an ID"),
    ({"auth": "service_principal", "tenant_id": "t", "client_id": "c'x", "client_secret": "s"}, "client ID is an ID"),
])
def test_azure_storage_only_builds_paths_and_secrets_of_the_one_account(duckdb_source, values, error):
    base = {"account": "mystorage", "account_key": "a2V5", "paths": "az://sales/x.parquet"}
    with pytest.raises(ConnectorError, match=error):
        AZURE_STORAGE.build({**base, **values})
    assert duckdb_source == []


# ---------------------------------------------------------------------------
# Google Cloud Storage


def test_gcs_reads_each_file_as_a_table_with_its_hmac_key_as_a_duckdb_secret(duckdb_source):
    source = GCS.build({
        "paths": "gs://bucket/sales/orders.parquet gcs://bucket/raw/customers.csv", "key_id": "GOOG1",
        "secret": "it's-secret",
    })
    assert source.tables == {
        "orders": "SELECT * FROM read_parquet('gs://bucket/sales/orders.parquet')",
        "customers": "SELECT * FROM read_csv_auto('gcs://bucket/raw/customers.csv')",
    }
    assert source.initializers == [
        "INSTALL httpfs;", "LOAD httpfs;", "CREATE OR REPLACE SECRET (TYPE gcs, KEY_ID 'GOOG1', SECRET 'it''s-secret');",
    ]
    assert GCS.build({"paths": "gs://public/x.parquet"}).initializers == ["INSTALL httpfs;", "LOAD httpfs;"]
    with pytest.raises(ConnectorError, match="is not a gs:// path"):
        GCS.build({"paths": "s3://bucket/x.parquet"})
    with pytest.raises(ConnectorError, match="Parquet or CSV"):
        GCS.build({"paths": "gs://bucket/table/"})
    assert GCS.problems({"paths": "gs://b/x.parquet", "key_id": "GOOG1"}) == [
        "HMAC access key and HMAC secret go together: give both or neither."
    ]


def _extension(name):
    import duckdb

    try:
        duckdb.connect().execute(f"INSTALL {name}; LOAD {name};")
    except duckdb.Error as exc:
        pytest.skip(f"the DuckDB {name} extension can't be installed here: {exc}")


@pytest.mark.parametrize(("connector", "values", "kind", "shown"), [
    (AZURE_STORAGE, {"account": "mystorage", "account_key": "a2V5LXNlY3JldA==", "paths": "az://sales/x.parquet"},
     "azure", "connection_string=redacted"),
    (AZURE_STORAGE, {"account": "mystorage", "auth": "service_principal", "tenant_id": "t", "client_id": "c",
                     "client_secret": "sp-secret", "paths": "az://sales/x.parquet"}, "azure", "client_secret=redacted"),
    (GCS, {"paths": "gs://b/x.parquet", "key_id": "GOOG1", "secret": "hmac-secret"}, "gcs", "secret=redacted"),
])
def test_duckdb_creates_the_secret_each_storage_connector_writes(request, connector, values, kind, shown):
    _extension("azure" if kind == "azure" else "httpfs")
    source = connector.build(values)
    request.addfinalizer(source.close)
    secrets = source._connection.execute("SELECT type, secret_string FROM duckdb_secrets()").fetchall()
    assert len(secrets) == 1 and secrets[0][0] == kind and shown in secrets[0][1]
    assert not any(value in secrets[0][1] for value in ("a2V5LXNlY3JldA==", "sp-secret", "hmac-secret"))


# ---------------------------------------------------------------------------
# Dialects: the query check, access rules and column statistics


class _Listed(BaseSQLSource):
    """A source listing its tables as the connector's source would; nothing is run."""

    tables = param.List()

    dialect = "databricks"

    def get_tables(self):
        return list(self.tables)

    def get_sql_expr(self, table):
        return f"SELECT * FROM {table}"


class _AzureSQL(_Listed):
    dialect = "mssql"


DB = ["main.sales.orders", "main.sales.customers"]
MS = ["dbo.orders", "dbo.customers"]


@pytest.mark.parametrize(("cls", "tables", "sql"), [
    (_Listed, DB, "SELECT * FROM main.sales.orders"),
    (_Listed, DB, "SELECT * FROM `main`.`sales`.`orders` o JOIN main.sales.customers c ON o.id = c.id"),
    (_AzureSQL, MS, "SELECT TOP 10 * FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT * FROM [dbo].[orders] o JOIN dbo.customers c ON o.id = c.id"),
])
def test_queries_of_the_listed_tables_pass(cls, tables, sql):
    source = cls(tables=tables)
    check_query(sql, source)
    assert file_reads(sql, source) == []


@pytest.mark.parametrize(("cls", "tables", "sql", "reads"), [
    (_Listed, DB, "SELECT * FROM system.query.history", ["system.query.history"]),
    (_Listed, DB, "SELECT * FROM main.sales.orders, system.access.audit a", ["system.access.audit"]),
    (_Listed, DB, "SELECT * FROM main.information_schema.tables", ["main.information_schema.tables"]),
    (_Listed, DB, "SELECT * FROM read_files('s3://bucket/x')", ["read_files"]),
    (_Listed, DB, "SELECT * FROM parquet.`s3://bucket/x.parquet`", ["s3://bucket/x.parquet"]),
    (_AzureSQL, MS, "SELECT * FROM sys.dm_exec_requests", ["sys.dm_exec_requests"]),
    (_AzureSQL, MS, "SELECT * FROM master.sys.sql_logins", ["master.sys.sql_logins"]),
    (_AzureSQL, MS, "SELECT * FROM OPENQUERY(other, 'SELECT 1')", ["openquery"]),
])
def test_other_data_is_refused_and_counts_as_a_file_read_under_access_rules(cls, tables, sql, reads):
    source = cls(tables=tables)
    with pytest.raises(ValueError, match=r"queries may only read the source.s tables|not a table of this source"):
        check_query(sql, source)
    assert file_reads(sql, source) == reads


class _Snowflake(_Listed):
    dialect = "snowflake"


class _PG(_Listed):
    dialect = "postgres"


@pytest.mark.parametrize(("cls", "tables", "sql", "reads"), [
    (_Listed, DB, "SELECT * FROM main.sales.orders, LATERAL read_files('s3://b/x') r", ["read_files"]),
    (_AzureSQL, MS, "SELECT * FROM dbo.orders o CROSS APPLY OPENQUERY(other, 'SELECT 1') q", ["openquery"]),
    (_AzureSQL, MS, "SELECT * FROM dbo.orders o OUTER APPLY OPENROWSET('SQLNCLI', 'Server=x;', 'SELECT 1') q", ["openrowset"]),
    (_AzureSQL, MS, "SELECT * FROM dbo.orders o CROSS APPLY sys.fn_get_audit_file('https://x', default, default) q",
     ["fn_get_audit_file"]),
    (_Snowflake, ["orders"], "SELECT * FROM orders, LATERAL RESULT_SCAN(LAST_QUERY_ID())", ["result_scan"]),
    (_AzureSQL, MS, "SELECT * FROM dbo.orders o CROSS APPLY dbo.payroll q", ["dbo.payroll"]),
    (_AzureSQL, MS, "SELECT * FROM dbo.orders o CROSS APPLY payroll q", ["payroll"]),
    (_AzureSQL, MS, "SELECT * FROM dbo.orders o OUTER APPLY [dbo].[payroll]", ["dbo.payroll"]),
    (_AzureSQL, MS, "SELECT * FROM dbo.orders o CROSS APPLY OPENDATASOURCE('SQLNCLI', 'Data Source=x').db.dbo.t q",
     ["opendatasource"]),
    (_Listed, DB, "SELECT * FROM main.sales.orders, LATERAL other.cat.tbl r", ["other.cat.tbl"]),
])
def test_table_functions_after_lateral_and_apply_are_refused_like_those_in_from(cls, tables, sql, reads):
    source = cls(tables=tables)
    with pytest.raises(ValueError, match=r"queries may only read the source.s tables"):
        check_query(sql, source)
    assert file_reads(sql, source) == reads


@pytest.mark.parametrize(("cls", "tables", "sql"), [
    (_Snowflake, ["orders"], "SELECT * FROM orders, LATERAL FLATTEN(input => orders.tags) f"),
    (_Listed, DB, "SELECT * FROM main.sales.orders, LATERAL explode(tags) t"),
    (_Listed, DB, "SELECT * FROM main.sales.orders LATERAL VIEW OUTER posexplode(tags) t AS pos, tag"),
    (_Listed, DB, "SELECT * FROM main.sales.orders o, LATERAL (SELECT * FROM main.sales.customers c WHERE c.id = o.id) x"),
    (_AzureSQL, MS, "SELECT * FROM dbo.orders o CROSS APPLY (SELECT TOP 1 * FROM dbo.customers c WHERE c.id = o.id) x"),
    (_AzureSQL, MS, "SELECT * FROM dbo.orders o CROSS APPLY (VALUES (1), (2)) v(n)"),
    (_AzureSQL, MS, "SELECT * FROM dbo.orders o CROSS APPLY STRING_SPLIT(o.tags, ',')"),
    (_AzureSQL, MS, "SELECT * FROM dbo.orders o CROSS APPLY OPENJSON(o.payload)"),
    (_PG, ["orders"], "SELECT * FROM orders o, LATERAL jsonb_array_elements(o.j) e"),
    (_PG, ["orders"], "SELECT * FROM orders o, LATERAL generate_series(1, 3) g"),
])
def test_lateral_value_functions_and_subqueries_of_the_listed_tables_pass(cls, tables, sql):
    source = cls(tables=tables)
    check_query(sql, source)
    assert file_reads(sql, source) == []


@pytest.mark.parametrize(("cls", "tables", "sql"), [
    (_Listed, DB, "SELECT secret('scope', 'key') FROM main.sales.orders"),
    (_Listed, DB, "SELECT http_request(conn => 'c', method => 'GET', path => '/') FROM main.sales.orders"),
    (_Listed, DB, "SELECT ai_query('endpoint', id) FROM main.sales.orders"),
    (_Listed, DB, "SELECT ai_classify(id, ARRAY('a', 'b')) FROM main.sales.orders"),
    (_Listed, DB, "SELECT current_metastore() FROM main.sales.orders"),
    (_Listed, DB, "SELECT try_secret('scope', 'key') FROM main.sales.orders"),
    (_Listed, DB, "SELECT current_version() FROM main.sales.orders"),
    (_Listed, DB, "SELECT is_member('admins') FROM main.sales.orders"),
    (_Listed, DB, "SELECT is_account_group_member('x') FROM main.sales.orders"),
    (_Listed, DB, "SELECT reflect('java.lang.System', 'getenv', 'HOME') FROM main.sales.orders"),
    (_Listed, DB, "SELECT try_reflect('java.lang.System', 'getenv', 'HOME') FROM main.sales.orders"),
    (_Listed, DB, "SELECT java_method('java.lang.System', 'getProperty', 'user.name') FROM main.sales.orders"),
    (_Listed, DB, "SELECT input_file_name() FROM main.sales.orders"),
    (_Listed, DB, "SELECT input_file_block_start() FROM main.sales.orders"),
    (_Listed, DB, "SELECT input_file_block_length() FROM main.sales.orders"),
    (_Listed, DB, "SELECT current_recipient('k') FROM main.sales.orders"),
    (_Listed, DB, "SELECT current_timezone() FROM main.sales.orders"),
    (_Listed, DB, "SELECT from_avro(id, '{}', map('schemaRegistryAddress', 'https://r')) FROM main.sales.orders"),
    (_Listed, DB, "SELECT to_avro(id) FROM main.sales.orders"),
    (_Listed, DB, "SELECT from_protobuf(id, 'M', '/Volumes/x/desc.pb') FROM main.sales.orders"),
    (_Listed, DB, "SELECT to_protobuf(id, 'M', '/Volumes/x/desc.pb') FROM main.sales.orders"),
    (_AzureSQL, MS, "SELECT USER_NAME() FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT APP_NAME() FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT CONNECTIONPROPERTY('client_net_address') FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT SESSION_CONTEXT(N'k') FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT IS_SRVROLEMEMBER('sysadmin') FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT IS_ROLEMEMBER('db_owner') FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT OBJECT_NAME(5) FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT OBJECT_SCHEMA_NAME(5) FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT USER_ID() FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT SUSER_ID() FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT OBJECT_DEFINITION(OBJECT_ID('dbo.v')) FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT DB_NAME() FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT SERVERPROPERTY('ProductVersion') FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT DATABASEPROPERTYEX('db', 'Edition') FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT HOST_NAME(), ORIGINAL_LOGIN() FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT HAS_PERMS_BY_NAME(NULL, NULL, 'VIEW SERVER STATE') FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT OBJECT_ID('dbo.payroll') FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT SCHEMA_ID() FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT COL_NAME(5, 1) FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT COL_LENGTH('dbo.payroll', 'salary') FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT INDEX_COL('dbo.payroll', 1, 1) FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT IDENT_CURRENT('dbo.payroll') FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT STATS_DATE(5, 1) FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT FILE_NAME(1) FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT FILE_ID('data') FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT FILEGROUP_NAME(1) FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT DB_ID() FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT ORIGINAL_DB_NAME() FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT DATABASE_PRINCIPAL_ID() FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT HOST_ID() FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT HAS_DBACCESS('master') FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT PERMISSIONS() FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT CURRENT_REQUEST_ID() FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT CERTENCODED(CERT_ID('c')) FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT CERTPRIVATEKEY(CERT_ID('c'), 'p') FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT KEY_ID('k') FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT KEY_GUID('k') FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT KEY_NAME(0x01) FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT ASYMKEY_ID('a') FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT SIGNBYCERT(1, 'x') FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT PWDCOMPARE('x', 0x01) FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT PWDENCRYPT('x') FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT @@VERSION FROM dbo.orders"),
    (_AzureSQL, MS, "SELECT id FROM dbo.orders WHERE @@SPID > 1"),
])
def test_functions_reading_the_engines_settings_or_secrets_are_refused(cls, tables, sql):
    with pytest.raises(ValueError, match=r"which reads|reads the engine.s|reads @@"):
        check_query(sql, cls(tables=tables))


@pytest.mark.parametrize("call", [
    "list_secrets()", "read_files('/Volumes/x')", "read_kafka(bootstrapServers => 'h:9092')",
    "read_kinesis(streamName => 's')", "read_statestore('/x')", "read_state_metadata('/x')",
    "cloud_files_state('/x')", "event_log('pipeline')", "vector_search('i', 'q', 5)",
])
def test_databricks_table_functions_are_refused_in_subqueries_too(call):
    sql = f"SELECT * FROM main.sales.orders WHERE id IN (SELECT id FROM {call})"
    with pytest.raises(ValueError, match=r"queries may only read the source.s tables"):
        check_query(sql, _Listed(tables=DB))


@pytest.mark.parametrize("call", [
    "SUSER_SID()", "SUSER_SNAME()", "SUSER_NAME()", "SUSER_ID()",
    "SERVERPROPERTY('ProductVersion')", "LOGINPROPERTY('sa', 'PasswordHash')", "SESSIONPROPERTY('ANSI_NULLS')",
    "OBJECTPROPERTY(5, 'IsTable')", "OBJECTPROPERTYEX(5, 'BaseType')", "COLUMNPROPERTY(5, 'c', 'Precision')",
    "TYPEPROPERTY('int', 'Precision')", "FILEPROPERTY('data', 'SpaceUsed')", "CONNECTIONPROPERTY('net_transport')",
    "DATABASEPROPERTYEX('db', 'Edition')", "DECRYPTBYKEY(id)", "DECRYPTBYCERT(1, id)", "DECRYPTBYKEYAUTOCERT(1, NULL, id)",
])
def test_the_tsql_login_property_and_decryption_families_are_refused(call):
    with pytest.raises(ValueError, match="which reads"):
        check_query(f"SELECT {call} FROM dbo.orders", _AzureSQL(tables=MS))


@pytest.mark.parametrize(("cls", "tables", "sql"), [
    (_AzureSQL, MS, "SELECT UPPER(name), LEN(name), DATEADD(day, 1, created) FROM dbo.orders"),
    (_Listed, DB, "SELECT upper(name), date_add(created, 1), current_date() FROM main.sales.orders"),
])
def test_ordinary_functions_still_pass(cls, tables, sql):
    check_query(sql, cls(tables=tables))


@pytest.mark.parametrize("sql", ["SELECT @@version FROM orders", "SELECT @@session.sql_mode FROM orders"])
def test_mysql_session_variables_are_refused(sql):
    class _MySQL(_Listed):
        dialect = "mysql"

    with pytest.raises(ValueError, match="reads @@"):
        check_query(sql, _MySQL(tables=["orders"]))


def test_reading_storage_files_directly_counts_as_a_file_read_under_access_rules():
    source = types.SimpleNamespace(dialect="duckdb")
    assert file_reads("SELECT * FROM delta_scan('az://lake/gold/revenue')", source) == ["delta_scan"]
    assert file_reads("SELECT * FROM read_parquet('gs://b/x.parquet')", source) == ["read_parquet"]
    assert file_reads("SELECT * FROM 'abfss://lake/x.parquet'", source) == ["abfss://lake/x.parquet"]


@pytest.mark.parametrize(("dialect", "quoted", "limited"), [
    ("databricks", "`order`", "SELECT * FROM t LIMIT 5"),
    ("mssql", "[order]", "SELECT TOP 5 * FROM t"),
])
def test_column_statistics_use_the_sqlalchemy_adapter_in_each_dialect(dialect, quoted, limited):
    source = types.SimpleNamespace(dialect=dialect, _engine=None, _url=None)
    adapter = get_adapter(source)
    assert type(adapter) is SQLAlchemyStatsAdapter and isinstance(adapter, StatsAdapter)
    assert quote_identifier("order", dialect) == quoted
    assert adapter.limit("SELECT * FROM t", 5) == limited
