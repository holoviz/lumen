"""
The database and warehouse connectors reached through SQLAlchemy (MySQL,
SQL Server, Redshift, ClickHouse, Trino) and MotherDuck, tested without a
live service: each driver is stopped at its ``connect`` with the arguments
it would have connected with.
"""
import ssl

from pathlib import Path

import param
import pytest

pytest.importorskip("duckdb")
pytest.importorskip("sqlalchemy")

from lumen.data.sql_names import check_names
from lumen.data.stats import SQLAlchemyStatsAdapter, get_adapter
from lumen.flowdash import SOURCES_KEY
from lumen.flowdash.access import file_reads
from lumen.flowdash.checks import check_query
from lumen.flowdash.connectors import (
    CLICKHOUSE, MOTHERDUCK, MYSQL, REDSHIFT, SQLSERVER, TRINO, ConnectorError,
    connectors, masked, stored_values,
)
from lumen.flowdash.project import PROJECT_FILE, load_project
from lumen.flowdash.uploads import UPLOADS_KEY, Uploads
from lumen.sources.base import BaseSQLSource
from lumen.tests.flowdash._helpers import Admin

PASSWORD = "p@ss/word"

SERVER = {"host": "db.example.com", "database": "sales", "user": "lumen", "password": PASSWORD}

NEW = (MYSQL, SQLSERVER, REDSHIFT, CLICKHOUSE, TRINO, MOTHERDUCK)


class _Connected(Exception):
    """Raised by a driver's connect in place of connecting, with what it was given."""

    def __init__(self, args, kwargs):
        super().__init__("connected")
        self.args_, self.kwargs = args, kwargs


def _connect_args(source, monkeypatch) -> dict:
    """The keyword arguments ``source``'s driver is called with to connect."""
    dbapi = source._engine.dialect.loaded_dbapi

    def connect(*args, **kwargs):
        raise _Connected(args, kwargs)

    monkeypatch.setattr(dbapi, "connect", connect)
    with pytest.raises(_Connected) as connected:
        source._engine.connect()
    return connected.value.kwargs


# ---------------------------------------------------------------------------
# The forms


def test_each_connector_is_offered_in_its_group_with_a_logo_from_simple_icons():
    assert [name for name in connectors() if name in {c.name for c in NEW}] == [
        "mysql", "sqlserver", "redshift", "clickhouse", "trino", "motherduck",
    ]
    assert {c.name: c.group for c in NEW} == {
        "mysql": "Databases", "sqlserver": "Databases", "redshift": "Warehouses", "clickhouse": "Warehouses",
        "trino": "Warehouses", "motherduck": "Warehouses",
    }
    static = Path(__file__).parents[2] / "flowdash" / "static" / "connectors"
    readme = (static / "README.md").read_text()
    for connector in NEW:
        if connector.icon:
            assert (static / connector.icon).read_text().startswith("<svg") and connector.icon in readme
    assert (SQLSERVER.icon, REDSHIFT.icon, MOTHERDUCK.icon) == ("", "", "")


@pytest.mark.parametrize(("connector", "secrets", "location"), [
    (MYSQL, ["password"], ("host", "port", "database", "sslmode")),
    (SQLSERVER, ["password"], ("host", "port", "database", "encryption")),
    (REDSHIFT, ["password"], ("host", "port", "database", "sslmode")),
    (CLICKHOUSE, ["password"], ("host", "port", "database", "secure")),
    (TRINO, ["password", "token"], ("host", "port", "catalog", "http_scheme")),
    (MOTHERDUCK, ["token"], ("database",)),
])
def test_each_connector_names_its_secrets_and_where_it_connects(connector, secrets, location):
    assert [f.name for f in connector.fields if f.secret] == secrets
    assert connector.location_fields == location
    assert connector.hosts == (("host",) if connector is not MOTHERDUCK else ())


@pytest.mark.parametrize(("connector", "values", "described"), [
    (MYSQL, {**SERVER, "port": "3307"}, "mysql://lumen@db.example.com:3307/sales"),
    (SQLSERVER, SERVER, "mssql://lumen@db.example.com/sales"),
    (REDSHIFT, {**SERVER, "port": "5439"}, "redshift://lumen@db.example.com/sales"),
    (CLICKHOUSE, {"host": "ch.example.com"}, "clickhouse://default@ch.example.com/default"),
    (TRINO, {"host": "t.example.com", "user": "ana", "catalog": "hive", "schema": "web"}, "trino://ana@t.example.com/hive/web"),
    (MOTHERDUCK, {"database": "my_db", "token": "secret"}, "md:my_db"),
])
def test_a_source_card_shows_where_it_connects_without_the_secret(connector, values, described):
    assert connector.describe(values) == described


def test_the_secrets_are_encrypted_and_never_filled_in_again(secret_key):
    values = {**SERVER, "catalog": "hive", "auth": "jwt", "token": "eyJ.secret"}
    kept, secret = stored_values(TRINO, values)
    assert "token" not in kept and "password" not in kept and secret
    assert masked(TRINO, values).get("token") is None
    kept, secret = stored_values(MOTHERDUCK, {"database": "my_db", "token": "${FLOWDASH_CONNECTOR_MD_TOKEN}"})
    assert kept["token"] == "${FLOWDASH_CONNECTOR_MD_TOKEN}" and secret is None


@pytest.mark.parametrize("connector", [MYSQL, SQLSERVER, REDSHIFT, CLICKHOUSE, TRINO])
@pytest.mark.parametrize(("change", "error"), [
    ({"host": "db.example.com/other?x=1"}, "The host is a host name or address"),
    ({"host": "db.example.com,evil.example.com"}, "The host is a host name or address"),
    ({"host": "db example.com"}, "The host is a host name or address"),
    ({"port": "x"}, "The port is not a number"),
    ({"port": "70000"}, "The port is not a port number"),
])
def test_a_host_or_port_that_would_add_to_the_url_is_refused(connector, change, error):
    with pytest.raises(ConnectorError, match=error):
        connector.build({**SERVER, "catalog": "hive", **change})


@pytest.mark.parametrize(("connector", "name"), [
    (MYSQL, "database"), (SQLSERVER, "database"), (REDSHIFT, "database"), (CLICKHOUSE, "database"),
    (TRINO, "catalog"), (TRINO, "schema"),
])
def test_a_name_that_would_add_options_to_the_url_is_refused(connector, name):
    with pytest.raises(ConnectorError, match=f"The {name} is a name"):
        connector.build({**SERVER, "catalog": "hive", name: "sales?local_infile=1"})


@pytest.mark.parametrize("name", ["hive%2Fother", "a+b"])
def test_a_trino_catalog_the_driver_would_decode_is_refused(name):
    with pytest.raises(ConnectorError, match="without % or \\+"):
        TRINO.build({**SERVER, "catalog": name})


@pytest.mark.parametrize("auth", ["password", "jwt"])
def test_trino_never_sends_a_password_or_token_over_http(auth):
    with pytest.raises(ConnectorError, match="only accepts a password or token over HTTPS"):
        TRINO.build({**SERVER, "catalog": "hive", "auth": auth, "token": "t", "http_scheme": "http"})


def test_trino_asks_for_the_password_or_the_token_it_signs_in_with():
    values = {"host": "t.example.com", "user": "ana", "catalog": "hive"}
    assert TRINO.problems(values) == ["Password is required."]
    assert TRINO.problems({**values, "auth": "jwt"}) == ["JWT token is required."]
    assert TRINO.problems({**values, "auth": "none"}) == []


@pytest.mark.parametrize("database", ["my_db?saas_mode=false", "my_db&motherduck_token=x", "", "../db", "_share/x"])
def test_a_motherduck_database_is_only_a_name(database):
    with pytest.raises(ConnectorError, match="MotherDuck database name"):
        MOTHERDUCK.build({"database": database or " ", "token": "t"})


@pytest.mark.parametrize(("connector", "needs", "extra"), [
    (MYSQL, "sqlalchemy, pymysql", "mysql"),
    (SQLSERVER, "sqlalchemy, pymssql", "sqlserver"),
    (REDSHIFT, "sqlalchemy, sqlalchemy_redshift, redshift_connector", "redshift"),
    (CLICKHOUSE, "sqlalchemy, clickhouse_connect", "clickhouse"),
    (TRINO, "sqlalchemy, trino", "trino"),
])
def test_a_connector_without_its_driver_says_which_extra_installs_it(connector, needs, extra, monkeypatch):
    monkeypatch.setattr("lumen.flowdash.connectors._importable", lambda *modules: False)
    assert connector.missing() == (
        f"Connecting {connector.label} needs {needs}, which this server does not have. "
        f"Install it with `pip install 'lumen[{extra}]'`."
    )


# ---------------------------------------------------------------------------
# What each driver is called with


def test_mysql_connects_over_tls_to_its_database_and_lists_only_its_tables(monkeypatch):
    pytest.importorskip("pymysql")
    source = MYSQL.build({**SERVER, "tables": "orders, customers"})
    assert source.url == "mysql+pymysql://lumen:p%40ss%2Fword@db.example.com:3306/sales?charset=utf8mb4"
    assert (source.dialect, source.schema, source.tables) == ("mysql", "sales", ["orders", "customers"])
    kwargs = _connect_args(source, monkeypatch)
    assert {k: kwargs[k] for k in ("host", "port", "database", "user", "password")} == {
        "host": "db.example.com", "port": 3306, "database": "sales", "user": "lumen", "password": PASSWORD,
    }
    context = kwargs["ssl"]
    assert isinstance(context, ssl.SSLContext) and context.verify_mode == ssl.CERT_NONE
    verified = _connect_args(MYSQL.build({**SERVER, "sslmode": "verify-full"}), monkeypatch)["ssl"]
    assert verified.verify_mode == ssl.CERT_REQUIRED and verified.check_hostname
    off = _connect_args(MYSQL.build({**SERVER, "sslmode": "disable"}), monkeypatch)
    assert off["ssl_disabled"] is True and "ssl" not in off


def test_sql_server_connects_with_pymssql_and_requires_encryption(monkeypatch):
    pytest.importorskip("pymssql")
    source = SQLSERVER.build({**SERVER, "port": "14330", "schema": "dbo"})
    assert (source.dialect, source.schema) == ("mssql", "dbo")
    kwargs = _connect_args(source, monkeypatch)
    assert kwargs == {
        "host": "db.example.com:14330", "database": "sales", "user": "lumen", "password": PASSWORD,
        "encryption": "require",
    }
    assert _connect_args(SQLSERVER.build({**SERVER, "encryption": "off"}), monkeypatch)["encryption"] == "off"


def test_redshift_verifies_the_certificate_and_host_by_default(monkeypatch):
    pytest.importorskip("sqlalchemy_redshift")
    pytest.importorskip("redshift_connector")
    source = REDSHIFT.build({**SERVER, "schema": "public"})
    assert (source.dialect, source.schema) == ("redshift", "public")
    kwargs = _connect_args(source, monkeypatch)
    assert {k: kwargs[k] for k in ("host", "port", "database", "user", "password", "sslmode", "ssl")} == {
        "host": "db.example.com", "port": 5439, "database": "sales", "user": "lumen", "password": PASSWORD,
        "sslmode": "verify-full", "ssl": True,
    }
    assert _connect_args(REDSHIFT.build({**SERVER, "sslmode": "verify-ca"}), monkeypatch)["sslmode"] == "verify-ca"
    assert _connect_args(REDSHIFT.build({**SERVER, "sslmode": "disable"}), monkeypatch)["ssl"] is False


def test_clickhouse_connects_over_https_and_reads_as_the_clickhouse_dialect(monkeypatch):
    pytest.importorskip("clickhouse_connect")
    source = CLICKHOUSE.build({"host": "ch.example.com", "password": PASSWORD})
    assert (source.dialect, source.schema) == ("clickhouse", "default")
    kwargs = _connect_args(source, monkeypatch)
    assert kwargs == {
        "host": "ch.example.com", "port": 8443, "database": "default", "username": "default", "password": PASSWORD,
        "secure": True, "verify": True,
    }
    plain = _connect_args(CLICKHOUSE.build({"host": "ch.local", "secure": "off"}), monkeypatch)
    assert (plain["port"], plain["secure"]) == (8123, False)
    assert _connect_args(CLICKHOUSE.build({"host": "ch.local", "secure": "unverified"}), monkeypatch)["verify"] is False


def test_trino_signs_in_with_a_password_or_a_jwt_over_https(monkeypatch):
    pytest.importorskip("trino.sqlalchemy")
    from trino.auth import BasicAuthentication, JWTAuthentication

    values = {"host": "acme.trino.galaxy.starburst.io", "user": "ana@example.com/accountadmin", "catalog": "hive"}
    source = TRINO.build({**values, "schema": "web", "password": PASSWORD})
    assert (source.dialect, source.schema) == ("trino", "web")
    kwargs = _connect_args(source, monkeypatch)
    assert {k: kwargs[k] for k in ("host", "port", "catalog", "schema", "user", "http_scheme")} == {
        "host": "acme.trino.galaxy.starburst.io", "port": 443, "catalog": "hive", "schema": "web",
        "user": "ana@example.com/accountadmin", "http_scheme": "https",
    }
    assert isinstance(kwargs["auth"], BasicAuthentication) and kwargs["auth"]._password == PASSWORD

    jwt = TRINO.build({**values, "auth": "jwt", "token": "eyJ.token"})
    assert "eyJ" not in jwt.url
    kwargs = _connect_args(jwt, monkeypatch)
    assert isinstance(kwargs["auth"], JWTAuthentication) and kwargs["auth"].token == "eyJ.token"

    plain = _connect_args(TRINO.build({**values, "auth": "none", "http_scheme": "http"}), monkeypatch)
    assert (plain["port"], plain["http_scheme"], plain.get("auth")) == (8080, "http", None)


@pytest.mark.parametrize("connector", [MYSQL, SQLSERVER, REDSHIFT, CLICKHOUSE, TRINO])
def test_each_source_is_profiled_by_the_sqlalchemy_stats_adapter(connector):
    if (missing := connector.missing()) is not None:
        pytest.skip(missing)
    source = connector.build({**SERVER, "catalog": "hive"})
    adapter = get_adapter(source)
    assert type(adapter) is SQLAlchemyStatsAdapter and adapter.dialect == source.dialect
    assert "p@ss" not in adapter.identity() and PASSWORD not in adapter.identity()


# ---------------------------------------------------------------------------
# MotherDuck, through DuckDB


@pytest.fixture
def motherduck(monkeypatch):
    """``duckdb.connect`` recording what MotherDuck is opened with and giving a local database in its place."""
    import duckdb

    opened = []
    real = duckdb.connect

    def connect(uri, read_only=False, config=None):
        opened.append({"uri": uri, "read_only": read_only, "config": dict(config or {})})
        connection = real(":memory:")
        connection.execute("CREATE TABLE orders AS SELECT 1 AS id, 30 AS amount")
        connection.execute("CREATE TABLE customers AS SELECT 1 AS id, 'Ana' AS name")
        return connection

    monkeypatch.setattr("lumen.sources.duckdb.duckdb.connect", connect)
    return opened


def test_motherduck_opens_its_database_with_the_token_in_saas_mode(motherduck):
    source = MOTHERDUCK.build({"database": "my_db", "token": " md-token "})
    try:
        assert motherduck == [{
            "uri": "md:my_db", "read_only": False,
            "config": {
                "motherduck_token": "md-token", "motherduck_attach_mode": "single", "motherduck_saas_mode": "true",
            },
        }]
        assert sorted(source.get_tables()) == ["customers", "orders"]
        assert source.get("orders").to_dict("records") == [{"id": 1, "amount": 30}]
        assert "md-token" not in source.uri
    finally:
        source.close()
    listed = MOTHERDUCK.build({"database": "my_db", "token": "t", "tables": "orders"})
    try:
        assert listed.get_tables() == ["orders"]
    finally:
        listed.close()


def test_motherduck_is_connected_and_previewed_from_the_add_data_dialog(tmp_path, secret_key, motherduck):
    path = tmp_path / PROJECT_FILE
    path.write_text("uploads:\n  enabled: true\n")
    project = load_project(path, {SOURCES_KEY: {}})
    uploads = project.context[UPLOADS_KEY] = Uploads(
        tmp_path / "uploads", project.context[SOURCES_KEY], project=project,
    )
    preview, source = uploads.read_connector("motherduck", {"database": "my_db", "token": "md-token"}, app=Admin())
    try:
        assert preview.ref == "my_db" and sorted(preview.tables) == ["customers", "orders"]
    finally:
        source.close()


def test_helper_views_on_a_writable_connection_leave_the_database_unchanged(motherduck):
    source = MOTHERDUCK.build({"database": "my_db", "token": "t", "tables": "orders"})
    try:
        source._connection.execute("CREATE VIEW report AS SELECT 42 AS answer")
        stored = "SELECT view_name, sql FROM duckdb_views() WHERE NOT temporary AND NOT internal"
        before = source._connection.execute(stored).fetchall()
        derived = source.create_sql_expr_source({"report": "SELECT id FROM orders"}, materialize=False)
        assert derived.get("report").to_dict("records") == [{"id": 1}]
        assert before and source._connection.execute(stored).fetchall() == before
    finally:
        source.close()


# ---------------------------------------------------------------------------
# Dialects: the query check, access rules and the name check


class _Database(BaseSQLSource):
    """A source of a dialect listing its tables; nothing is run."""

    tables = param.List()

    dialect = param.String()

    def get_tables(self):
        return list(self.tables)

    def get_sql_expr(self, table):
        return f"SELECT * FROM {table}"


TABLES = {
    "mysql": ["sales.orders", "sales.customers"],
    "mssql": ["dbo.orders", "dbo.customers"],
    "redshift": ["public.orders", "public.customers"],
    "clickhouse": ["default.orders", "default.customers"],
    "trino": ["web.orders", "web.customers"],
    "duckdb": ["orders", "customers"],
}


@pytest.mark.parametrize(("dialect", "sql"), [
    ("mysql", "SELECT `o`.`id` FROM sales.orders AS o JOIN sales.customers c ON o.id = c.id LIMIT 5"),
    ("mssql", "SELECT TOP 5 o.id FROM dbo.orders o JOIN [dbo].[customers] c ON o.id = c.id"),
    ("redshift", "SELECT id, LISTAGG(id, ',') FROM public.orders GROUP BY id"),
    ("clickhouse", "SELECT id, uniqExact(id) FROM default.orders GROUP BY id"),
    ("clickhouse", "SELECT * FROM default.orders FINAL"),
    ("trino", "SELECT o.id FROM web.orders o CROSS JOIN UNNEST(ARRAY[1, 2]) AS t(x)"),
    ("duckdb", "SELECT * FROM orders JOIN customers USING (id)"),
])
def test_queries_of_the_listed_tables_pass(dialect, sql):
    source = _Database(tables=TABLES[dialect], dialect=dialect)
    check_query(sql, source)
    assert file_reads(sql, source) == []
    assert check_names(sql, {table: ["id"] for table in TABLES[dialect]}, dialect) == []


@pytest.mark.parametrize(("dialect", "sql", "reads"), [
    ("mysql", "SELECT * FROM mysql.user", ["mysql.user"]),
    ("mysql", "SELECT * FROM performance_schema.events_statements_history", ["performance_schema.events_statements_history"]),
    ("mysql", "SELECT * FROM sales.orders, sys.processlist p", ["sys.processlist"]),
    ("mssql", "SELECT * FROM sys.sql_logins", ["sys.sql_logins"]),
    ("mssql", "SELECT * FROM msdb.dbo.backupset", ["msdb.dbo.backupset"]),
    ("mssql", "SELECT * FROM OPENQUERY(linked, 'SELECT 1')", ["openquery"]),
    ("clickhouse", "SELECT * FROM system.query_log", ["system.query_log"]),
    ("clickhouse", "SELECT * FROM file('/etc/passwd', 'LineAsString')", ["file"]),
    ("clickhouse", "SELECT * FROM url('http://169.254.169.254/', 'LineAsString')", ["url"]),
    ("clickhouse", "SELECT * FROM remote('other:9000', default.orders)", ["remote"]),
    ("clickhouse", "SELECT * FROM s3('https://bucket.s3.amazonaws.com/data.csv')", ["s3"]),
    ("trino", "SELECT * FROM system.runtime.queries", ["system.runtime.queries"]),
    ("trino", "SELECT * FROM TABLE(system.query(query => 'SELECT 1'))", ["table", "query"]),
    ("redshift", "SELECT * FROM pg_catalog.stl_query", ["pg_catalog.stl_query"]),
    ("duckdb", "SELECT * FROM md_information_schema.databases", ["md_information_schema.databases"]),
    ("duckdb", "SELECT * FROM md_list_shares()", ["md_list_shares"]),
])
def test_other_data_is_refused_and_counts_as_a_file_read_under_access_rules(dialect, sql, reads):
    source = _Database(tables=TABLES[dialect], dialect=dialect)
    with pytest.raises(ValueError, match=r"not a table of this source|queries may only read the source.s tables|reads the engine"):
        check_query(sql, source)
    assert file_reads(sql, source) == reads


@pytest.mark.parametrize(("dialect", "sql"), [
    ("mysql", "SELECT LOAD_FILE('/etc/passwd') FROM sales.orders"),
    ("mysql", "SELECT CONNECTION_ID(), SYSTEM_USER() FROM sales.orders"),
    ("mssql", "SELECT DB_NAME() FROM dbo.orders"),
    ("mssql", "SELECT HOST_NAME() FROM dbo.orders"),
    ("mssql", "SELECT OBJECT_DEFINITION(1) FROM dbo.orders"),
    ("clickhouse", "SELECT currentUser() FROM default.orders"),
    ("clickhouse", "SELECT getSetting('max_threads') FROM default.orders"),
    ("clickhouse", "SELECT dictGetString('users', 'email', id) FROM default.orders"),
    ("clickhouse", "SELECT joinGet('accounts', 'balance', id) FROM default.orders"),
    ("clickhouse", "SELECT file('secret.txt') FROM default.orders"),
    ("clickhouse", "SELECT hostName() FROM default.orders"),
    ("clickhouse", "SELECT getServerSetting('path') FROM default.orders"),
    ("clickhouse", "SELECT getMergeTreeSetting('index_granularity') FROM default.orders"),
    ("clickhouse", "SELECT hasColumnInTable('system', 'users', 'name') FROM default.orders"),
    ("mssql", "SELECT OBJECT_NAME(1) FROM dbo.orders"),
    ("mssql", "SELECT OBJECT_ID('dbo.secret') FROM dbo.orders"),
    ("mssql", "SELECT COL_NAME(1, 1) FROM dbo.orders"),
    ("mssql", "SELECT SCHEMA_NAME() FROM dbo.orders"),
    ("mssql", "SELECT OBJECTPROPERTY(1, 'IsTable') FROM dbo.orders"),
])
def test_engine_functions_that_read_the_session_server_or_other_data_are_refused(dialect, sql):
    with pytest.raises(ValueError, match="reads the engine's settings, environment, files or tables"):
        check_query(sql, _Database(tables=TABLES[dialect], dialect=dialect))


@pytest.mark.parametrize(("dialect", "sql"), [
    ("mysql", "SELECT @@datadir FROM sales.orders"),
    ("mysql", "SELECT @@global.secure_file_priv FROM sales.orders"),
    ("mssql", "SELECT @@VERSION FROM dbo.orders"),
    ("mssql", "SELECT @@SERVERNAME FROM dbo.orders"),
])
def test_engine_variables_are_refused(dialect, sql):
    with pytest.raises(ValueError, match="a setting or variable of the engine"):
        check_query(sql, _Database(tables=TABLES[dialect], dialect=dialect))


def test_a_query_changing_clickhouse_settings_is_refused():
    with pytest.raises(ValueError, match="changes the engine's settings"):
        check_query("SELECT * FROM default.orders SETTINGS max_execution_time = 0", _Database(
            tables=TABLES["clickhouse"], dialect="clickhouse",
        ))


@pytest.mark.parametrize("sql", [
    "SELECT id /*!, LOAD_FILE('/etc/passwd') */ FROM sales.orders LIMIT 3",
    "SELECT id /*!50000, (SELECT authentication_string FROM mysql.user LIMIT 1) */ FROM sales.orders LIMIT 3",
    "SELECT id /*M!, LOAD_FILE('/etc/passwd') */ FROM sales.orders LIMIT 3",
    "SELECT id /*m!, LOAD_FILE('/etc/passwd') */ FROM sales.orders LIMIT 3",
    "SELECT /*+ SET_VAR(max_execution_time=0) */ id FROM sales.orders LIMIT 3",
    "SELECT id FROM sales.orders /* ! x */ LIMIT 3",
])
def test_a_comment_mysql_executes_is_refused(sql):
    with pytest.raises(ValueError, match="comment MySQL executes"):
        check_query(sql, _Database(tables=TABLES["mysql"], dialect="mysql"))


def test_an_ordinary_comment_is_allowed():
    check_query("SELECT id /* the id */ FROM sales.orders -- all\nLIMIT 3", _Database(tables=TABLES["mysql"], dialect="mysql"))


@pytest.mark.parametrize(("dialect", "sql", "match"), [
    ("clickhouse", "SELECT * FROM default.orders FORMAT JSON", "output format"),
    ("mysql", "SELECT * FROM sales.orders FOR UPDATE", "locks rows"),
])
def test_clauses_that_change_the_output_or_lock_rows_are_refused(dialect, sql, match):
    with pytest.raises(ValueError, match=match):
        check_query(sql, _Database(tables=TABLES[dialect], dialect=dialect))


@pytest.mark.parametrize(("dialect", "kept"), [
    ("mysql", "`status`"), ("bigquery", "`status`"), ("clickhouse", "`status`"), ("spark", "`status`"),
    ("postgres", '"status"'), ("duckdb", '"status"'), (None, '"status"'),
    ("awsathena", '"status"'), ("cockroachdb", '"status"'),
])
def test_backticks_become_double_quotes_only_where_those_quote_identifiers(dialect, kept):
    from lumen.data.utils import clean_sql

    assert clean_sql("SELECT `status` FROM t", dialect) == f"SELECT {kept} FROM t"


@pytest.mark.parametrize("sql", [
    "SELECT OBJECT_AGG(k, v) FROM db.orders",
    "SELECT OBJECT_INSERT(payload, 'k', 1) FROM db.orders",
    "SELECT OBJECT_PICK(payload, 'a') FROM db.orders",
])
def test_snowflake_object_functions_are_not_mistaken_for_sql_server_metadata(sql):
    check_query(sql, _Database(tables=["db.orders"], dialect="snowflake"))


def test_a_local_variable_or_bind_parameter_is_not_an_engine_variable():
    check_query("SELECT * FROM dbo.orders WHERE id = @id", _Database(tables=TABLES["mssql"], dialect="mssql"))
    check_query("SELECT * FROM orders WHERE id = $1", _Database(tables=TABLES["duckdb"], dialect="duckdb"))
