import json

import param
import pytest

pytest.importorskip("duckdb")

from panel_flowdash.auth import Identity

from lumen.data.sql_names import check_names
from lumen.data.stats import (
    _ADAPTERS as STATS_ADAPTERS, BigQueryStatsAdapter, SnowflakeStatsAdapter,
    StatsAdapter, get_adapter, register_stats_adapter,
)
from lumen.flowdash import SOURCES_KEY, connectors as connectors_module
from lumen.flowdash.access import file_reads
from lumen.flowdash.add_data import AddDataDialog
from lumen.flowdash.catalog import hidden_reads
from lumen.flowdash.checks import check_query
from lumen.flowdash.connectors import (
    BIGQUERY, LOCATION, SECRET_ENV_VARS_ENV, SNOWFLAKE, Connector,
    ConnectorError, Field, connectors, masked, register_connector,
    resolved_values, stored_values,
)
from lumen.flowdash.project import PROJECT_FILE, load_project
from lumen.flowdash.uploads import (
    UPLOADS_KEY, Connection, UploadError, Uploads,
)
from lumen.sources.base import BaseSQLSource
from lumen.sources.duckdb import DuckDBSource

PASSWORD = "hunter2-very-secret"


class Admin:
    _identity = Identity("ana")

    def __init__(self, admin=True):
        self.admin = admin

    def _still_admin(self):
        return self.admin


@pytest.fixture
def secret_key(monkeypatch):
    from panel_flowdash.secret_store import (
        KEY_ENV, encryption_available, fernet_key,
    )

    if not encryption_available():
        pytest.skip("needs cryptography")
    monkeypatch.setenv(KEY_ENV, fernet_key())


@pytest.fixture
def warehouse(monkeypatch):
    """A connector, like Snowflake's, whose source is a small DuckDB database, recording the values it is built with."""
    built = []

    def build(values):
        built.append(dict(values))
        if values.get("password") != PASSWORD:
            raise RuntimeError(f"Login failed for {values.get('user')} with password {values.get('password')}")
        return DuckDBSource(uri=":memory:", tables={"orders": "SELECT 1 AS id, 30 AS amount"})

    connector = Connector(
        name="warehouse", label="Warehouse",
        fields=(
            Field("account", "Account", required=True),
            Field("user", "User", required=True),
            Field("password", "Password", secret=True, required=True),
            Field("database", "Database"),
        ),
        build=build, describe=lambda v: f"warehouse://{v.get('user', '')}@{v.get('account', '')}",
    )
    monkeypatch.setattr(connectors_module, "_CONNECTORS", dict(connectors_module._CONNECTORS))
    register_connector(connector)
    object.__setattr__(connector, "built", built)
    return connector


@pytest.fixture
def project(tmp_path):
    path = tmp_path / PROJECT_FILE
    path.write_text("uploads:\n  enabled: true\n")
    project = load_project(path, {SOURCES_KEY: {}})
    project.context[UPLOADS_KEY] = Uploads(tmp_path / "uploads", project.context[SOURCES_KEY], project=project)
    return project


VALUES = {"account": "acme-prod", "user": "LUMEN", "password": PASSWORD, "database": "ANALYTICS"}


# ---------------------------------------------------------------------------
# The connectors and their fields


def test_location_comes_first_then_snowflake_and_bigquery():
    assert list(connectors())[:3] == ["location", "snowflake", "bigquery"]
    assert LOCATION.fields[0].name == "location"


def test_snowflake_asks_for_a_password_or_a_key_pair():
    names = lambda values: [f.name for f in SNOWFLAKE.active(values)]
    assert "password" in names({}) and "private_key" not in names({})
    assert {"private_key", "private_key_password"} <= set(names({"auth": "key_pair"}))
    assert "password" not in names({"auth": "key_pair"})
    assert SNOWFLAKE.problems({"account": "a", "user": "u", "database": "d"}) == ["Password is required."]
    assert SNOWFLAKE.problems({"account": "a", "user": "u", "database": "d", "auth": "key_pair"}) == [
        "Private key (PEM) is required."
    ]
    secret = {f.name for f in SNOWFLAKE.fields if f.secret}
    assert secret == {"password", "private_key", "private_key_password"}
    assert {f.name for f in BIGQUERY.fields if f.secret} == {"service_account"}


def test_a_connector_without_its_driver_says_what_to_install(monkeypatch):
    connector = Connector("x", "X", (), build=lambda v: None, describe=lambda v: "", requires=("no_such_driver",),
                          extra="x")
    assert not connector.available()
    assert connector.missing() == (
        "Connecting X needs no_such_driver, which this server does not have. Install it with `pip install 'lumen[x]'`."
    )


# ---------------------------------------------------------------------------
# Secrets


def test_secrets_are_encrypted_together_and_never_kept_in_plain_text(secret_key):
    options, secret = stored_values(SNOWFLAKE, {**VALUES, "private_key": "unused while signing in by password"})
    assert options == {"account": "acme-prod", "user": "LUMEN", "database": "ANALYTICS"}
    assert set(secret) == {"encrypted", "key_id"} and PASSWORD not in json.dumps(secret)
    assert resolved_values(SNOWFLAKE, options, secret) == {**options, "password": PASSWORD}


def test_a_secret_written_as_a_reference_is_kept_as_written(monkeypatch):
    values = {**VALUES, "password": "${FLOWDASH_CONNECTOR_SF_PASSWORD}"}
    options, secret = stored_values(SNOWFLAKE, values)
    assert secret is None and options["password"] == "${FLOWDASH_CONNECTOR_SF_PASSWORD}"
    monkeypatch.setenv("FLOWDASH_CONNECTOR_SF_PASSWORD", PASSWORD)
    assert resolved_values(SNOWFLAKE, options, None) == {**VALUES}
    monkeypatch.delenv("FLOWDASH_CONNECTOR_SF_PASSWORD")
    with pytest.raises(ConnectorError, match=r"credentials can.t be read.*FLOWDASH_CONNECTOR_SF_PASSWORD is not set"):
        resolved_values(SNOWFLAKE, options, None)


def test_a_reference_may_only_name_a_variable_the_operator_allows(monkeypatch):
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-secret-value")
    stolen = {**VALUES, "password": "${AWS_SECRET_ACCESS_KEY}"}
    with pytest.raises(ConnectorError, match=r"AWS_SECRET_ACCESS_KEY\} is not read.*FLOWDASH_CONNECTOR_\*"):
        stored_values(SNOWFLAKE, stolen)
    with pytest.raises(ConnectorError, match="AWS_SECRET_ACCESS_KEY"):
        resolved_values(SNOWFLAKE, {"password": "${AWS_SECRET_ACCESS_KEY}"}, None)
    monkeypatch.setenv(SECRET_ENV_VARS_ENV, "AWS_*")
    assert resolved_values(SNOWFLAKE, {"password": "${AWS_SECRET_ACCESS_KEY}"}, None)["password"] == "aws-secret-value"
    monkeypatch.setenv(SECRET_ENV_VARS_ENV, "")
    with pytest.raises(ConnectorError, match="allows no environment variables"):
        stored_values(SNOWFLAKE, {**VALUES, "password": "${FLOWDASH_CONNECTOR_SF_PASSWORD}"})


def test_a_field_that_is_not_secret_is_never_read_from_the_environment(monkeypatch):
    # A BigQuery project or a Snowflake account is shown on the source card, in its tables' names and in driver
    # errors, so a reference there would show the variable's value to everyone.
    monkeypatch.setenv("FLOWDASH_CONNECTOR_SF_ACCOUNT", "aws-secret-value")
    options = {**VALUES, "account": "${FLOWDASH_CONNECTOR_SF_ACCOUNT}"}
    assert resolved_values(SNOWFLAKE, options, None)["account"] == "${FLOWDASH_CONNECTOR_SF_ACCOUNT}"


def test_a_decrypted_secret_is_not_read_as_a_reference(secret_key):
    options, secret = stored_values(SNOWFLAKE, {**VALUES, "password": "pa${ss}word"})
    assert resolved_values(SNOWFLAKE, options, secret)["password"] == "pa${ss}word"


def test_without_encryption_a_written_secret_is_refused(monkeypatch):
    from panel_flowdash import secret_store

    monkeypatch.setattr(secret_store, "encryption_available", lambda: False)
    with pytest.raises(ConnectorError, match=r"panel-flowdash\[secrets\].*\$\{FLOWDASH_CONNECTOR_SNOWFLAKE_PASSWORD\}"):
        stored_values(SNOWFLAKE, VALUES)
    assert stored_values(SNOWFLAKE, {**VALUES, "password": "${FLOWDASH_CONNECTOR_SF_PASSWORD}"})[1] is None


def test_filling_a_form_in_again_leaves_out_the_secrets_written_out():
    assert masked(SNOWFLAKE, {**VALUES, "private_key_password": "${KEY_PASS}"}) == {
        "account": "acme-prod", "user": "LUMEN", "database": "ANALYTICS", "private_key_password": "${KEY_PASS}",
    }


# ---------------------------------------------------------------------------
# Connecting


def test_connecting_keeps_the_fields_but_not_the_secret_and_a_restart_connects_again(
    project, tmp_path, secret_key, warehouse,
):
    uploads = project.context[UPLOADS_KEY]
    preview, source = uploads.read_connector("warehouse", VALUES, "sales", app=Admin())
    assert (preview.ref, preview.tables) == ("sales", ["orders"])
    connection = uploads.connect(name="sales", app=Admin(), source=source, connector="warehouse", values=VALUES)
    assert (connection.connector, connection.location) == ("warehouse", "warehouse://LUMEN@acme-prod")
    assert connection.options == {"account": "acme-prod", "user": "LUMEN", "database": "ANALYTICS"}
    manifest = (uploads.directory / "manifest.json").read_text()
    assert PASSWORD not in manifest and json.loads(manifest)["sources"][0]["connector"] == "warehouse"
    assert project.context[SOURCES_KEY]["sales"] is source

    restored = Uploads(tmp_path / "uploads", {}, project=project)
    restored.restore()
    assert "sales" in restored.sources and restored.connection_problem("sales") is None
    assert warehouse.built[-1] == VALUES and restored.sources["sales"].name == "sales"


def test_a_connector_source_whose_key_is_gone_stays_listed(project, tmp_path, secret_key, warehouse, monkeypatch):
    from panel_flowdash.secret_store import KEY_ENV, fernet_key

    from lumen.flowdash.data import source_summaries

    uploads = project.context[UPLOADS_KEY]
    uploads.connect(name="sales", app=Admin(), connector="warehouse", values=VALUES)
    monkeypatch.setenv(KEY_ENV, fernet_key())
    restored = Uploads(tmp_path / "uploads", {}, project=project)
    restored.restore()
    problem = restored.connection_problem("sales")
    assert "sales" not in restored.sources and "credentials can't be read" in problem and PASSWORD not in problem
    summary = source_summaries({SOURCES_KEY: {}, UPLOADS_KEY: restored})[-1]
    assert (summary.ref, summary.kind, summary.files) == ("sales", "Warehouse", ("warehouse://LUMEN@acme-prod",))


def test_a_failed_login_never_shows_the_password(project, warehouse):
    uploads = project.context[UPLOADS_KEY]
    with pytest.raises(UploadError) as info:
        uploads.read_connector("warehouse", {**VALUES, "password": "wrong-password-123"}, app=Admin())
    assert "wrong-password-123" not in str(info.value) and "Login failed for LUMEN" in str(info.value)


def test_reading_a_connector_never_reads_a_variable_that_is_not_allowed(project, warehouse, monkeypatch):
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", PASSWORD)
    uploads = project.context[UPLOADS_KEY]
    with pytest.raises(UploadError, match="AWS_SECRET_ACCESS_KEY") as info:
        uploads.read_connector("warehouse", {**VALUES, "password": "${AWS_SECRET_ACCESS_KEY}"}, app=Admin())
    assert PASSWORD not in str(info.value) and warehouse.built == []
    with pytest.raises(UploadError, match="AWS_SECRET_ACCESS_KEY"):
        uploads.connect(app=Admin(), connector="warehouse", values={**VALUES, "password": "${AWS_SECRET_ACCESS_KEY}"})
    assert warehouse.built == [] and uploads.connections() == []


def test_a_restored_connection_with_a_reference_no_longer_allowed_stays_listed(project, tmp_path, warehouse, monkeypatch):
    monkeypatch.setenv("FLOWDASH_CONNECTOR_SF_PASSWORD", PASSWORD)
    uploads = project.context[UPLOADS_KEY]
    uploads.connect(name="sales", app=Admin(), connector="warehouse",
                    values={**VALUES, "password": "${FLOWDASH_CONNECTOR_SF_PASSWORD}"})
    monkeypatch.setenv(SECRET_ENV_VARS_ENV, "OTHER_*")
    restored = Uploads(tmp_path / "uploads", {}, project=project)
    restored.restore()
    assert "sales" not in restored.sources
    assert "FLOWDASH_CONNECTOR_SF_PASSWORD} is not read" in restored.connection_problem("sales")


def test_a_missing_field_or_a_non_admin_is_refused(project, warehouse):
    uploads = project.context[UPLOADS_KEY]
    with pytest.raises(UploadError, match="Account is required"):
        uploads.read_connector("warehouse", {**VALUES, "account": ""}, app=Admin())
    with pytest.raises(UploadError, match="Only admins"):
        uploads.read_connector("warehouse", VALUES, app=Admin(admin=False))
    with pytest.raises(UploadError, match="Only admins"):
        uploads.connect(app=Admin(admin=False), connector="warehouse", values=VALUES)
    with pytest.raises(UploadError, match="No connector 'nope'"):
        uploads.read_connector("nope", VALUES, app=Admin())


def test_a_manifest_written_before_connectors_still_reads(project, tmp_path):
    entry = {"ref": "plant", "location": "/data/plant.db", "added_by": "ana", "added_at": ""}
    assert Connection(**entry).connector == "" and Connection(**entry).options is None


# ---------------------------------------------------------------------------
# The dialog


def _dialog(project, connector):
    dialog = AddDataDialog(project.context[UPLOADS_KEY], Admin())
    dialog.open("connect")
    dialog._connector.value = connector
    return dialog


def test_the_dialog_shows_the_fields_of_the_source_type_picked(project):
    dialog = _dialog(project, "snowflake")
    shown = lambda: [w.label for w in dialog._form if w.visible]
    assert "Password" in shown() and "Private key (PEM)" not in shown()
    assert type(dialog._fields["snowflake"]["password"]).__name__ == "PasswordInput"
    dialog._fields["snowflake"]["auth"].value = "key_pair"
    assert "Private key (PEM)" in shown() and "Password" not in shown()
    assert "Private key passphrase (optional)" in shown()
    dialog._connector.value = "location"
    assert [w.label for w in dialog._form] == ["File, URL or connection string"]


def test_the_dialog_reads_and_connects_a_connector_source(project, secret_key, warehouse):
    dialog = _dialog(project, "warehouse")
    for name, value in VALUES.items():
        dialog._fields["warehouse"][name].value = value
    dialog._ref.value = "sales"
    uploads = project.context[UPLOADS_KEY]
    dialog._preview, dialog._source = uploads.read_connector("warehouse", dialog.values(), "sales", app=Admin())
    added = dialog.submit()
    assert isinstance(added, Connection) and added.connector == "warehouse" and "sales" in uploads.sources
    assert PASSWORD not in (uploads.directory / "manifest.json").read_text()


def test_the_dialog_reads_again_when_a_field_changed_after_the_preview(project, secret_key, warehouse):
    dialog = _dialog(project, "warehouse")
    for name, value in VALUES.items():
        dialog._fields["warehouse"][name].value = value
    dialog._refresh_preview()
    assert dialog._source is not None and len(warehouse.built) == 1
    dialog._fields["warehouse"]["account"].value = "acme-other"
    added = dialog.submit()
    assert added.options["account"] == "acme-other"
    assert warehouse.built[-1]["account"] == "acme-other" and len(warehouse.built) == 2


def test_the_dialog_says_which_fields_are_missing_before_reading(project, warehouse):
    dialog = _dialog(project, "warehouse")
    dialog._fields["warehouse"]["account"].value = "acme"
    dialog._refresh_preview()
    assert dialog._alert.visible and dialog._alert.object == "User is required. Password is required."


def test_the_dialog_says_when_a_driver_is_missing(project, monkeypatch):
    monkeypatch.setattr(connectors_module, "_CONNECTORS", dict(connectors_module._CONNECTORS))
    register_connector(Connector("nodriver", "No driver", (Field("x", "X"),), build=lambda v: None,
                                 describe=lambda v: "", requires=("no_such_driver",)))
    dialog = AddDataDialog(project.context[UPLOADS_KEY], Admin())
    dialog.open("connect")
    dialog._connector.value = "nodriver"
    assert dialog._read.disabled and "no_such_driver" in dialog._alert.object and dialog._alert.visible


def test_reopening_fills_the_connector_fields_in_again(project):
    dialog = AddDataDialog(project.context[UPLOADS_KEY], Admin())
    dialog.open("connect", name="sales", connector="snowflake", values={"account": "acme", "auth": "key_pair"})
    assert dialog._connector.value == "snowflake" and dialog._ref.value == "sales"
    assert dialog.values()["account"] == "acme" and dialog.values()["private_key"] == ""
    assert dialog._fields["snowflake"]["private_key"].visible
    dialog.open("connect", location="plant.db")
    assert dialog._connector.value == "location" and dialog._location.value == "plant.db"


# ---------------------------------------------------------------------------
# Snowflake and BigQuery sources, built from the form


def _pem(passphrase: bytes | None = None) -> str:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    encryption = (serialization.BestAvailableEncryption(passphrase) if passphrase
                  else serialization.NoEncryption())
    return key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, encryption).decode()


@pytest.fixture
def snowflake_connect(monkeypatch):
    snowflake = pytest.importorskip("snowflake.connector")
    calls = []

    class Connection:
        def cursor(self):
            return None

    def connect(**kwargs):
        # The driver's own parsing of the connection arguments, which runs before it goes to the network.
        try:
            from snowflake.connector._internal.connection.connection import (
                ConnectionConfig,
            )
        except ImportError:
            ConnectionConfig = None
        if ConnectionConfig is not None:
            config = ConnectionConfig.from_connection_args(**kwargs)
            assert (config.account, config.user, config.authenticator) == (
                kwargs["account"], kwargs["user"], kwargs["authenticator"])
            assert config.role == kwargs.get("role")
        calls.append(kwargs)
        return Connection()

    monkeypatch.setattr(snowflake, "connect", connect)
    return calls


def test_snowflake_signs_in_with_a_password(snowflake_connect):
    source = SNOWFLAKE.build({**VALUES, "schema": "PUBLIC", "warehouse": "WH", "role": "ANALYST", "tables": "ORDERS, ITEMS"})
    (kwargs,) = snowflake_connect
    assert kwargs["password"] == PASSWORD and kwargs["authenticator"] == "snowflake" and kwargs["role"] == "ANALYST"
    assert (kwargs["account"], kwargs["user"], kwargs["database"], kwargs["schema"]) == (
        "acme-prod", "LUMEN", "ANALYTICS", "PUBLIC")
    assert source.dialect == "snowflake" and source.get_tables() == ["ORDERS", "ITEMS"]


def test_snowflake_signs_in_with_a_pasted_encrypted_private_key(snowflake_connect):
    from cryptography.hazmat.primitives.serialization import (
        load_der_private_key,
    )

    pem = _pem(b"passphrase")
    SNOWFLAKE.build({**VALUES, "password": "", "auth": "key_pair", "private_key": pem,
                     "private_key_password": "passphrase"})
    (kwargs,) = snowflake_connect
    assert kwargs["authenticator"] == "SNOWFLAKE_JWT" and "password" not in kwargs
    assert load_der_private_key(kwargs["private_key"], password=None).key_size == 2048


def test_snowflake_never_reads_a_private_key_from_a_file_named_in_the_form(snowflake_connect, tmp_path):
    key = tmp_path / "server.p8"
    key.write_text(_pem())
    with pytest.raises(ConnectorError, match="not a PEM key"):
        SNOWFLAKE.build({**VALUES, "auth": "key_pair", "private_key": str(key)})
    assert snowflake_connect == []


def _service_account():
    return {
        "type": "service_account", "project_id": "acme-analytics", "private_key_id": "abc123",
        "private_key": _pem(), "client_email": "lumen@acme-analytics.iam.gserviceaccount.com",
        "client_id": "1", "token_uri": "https://oauth2.googleapis.com/token",
    }


def test_bigquery_signs_in_with_a_service_account_key():
    pytest.importorskip("google.cloud.bigquery")
    info = _service_account()
    source = BIGQUERY.build({"service_account": json.dumps(info), "datasets": "sales, marketing"})
    assert (source.project_id, source.datasets, source.dialect) == ("acme-analytics", ["sales", "marketing"], "bigquery")
    source._authorize()
    assert source._credentials.service_account_email == info["client_email"]
    assert get_adapter(source).identity() == "bigquery:acme-analytics/lumen@acme-analytics.iam.gserviceaccount.com"
    assert BIGQUERY.describe({"service_account": json.dumps(info), "datasets": "sales"}) == "bigquery://acme-analytics/sales"


def test_bigquery_lists_every_dataset_through_the_real_client_when_none_are_given(monkeypatch):
    """
    The client signs in with the key and lists the tables, against
    responses shaped as the OAuth token endpoint and BigQuery's REST API
    (datasets.list, tables.list) give them, so only the network is replaced.
    """
    pytest.importorskip("google.cloud.bigquery")
    jwt = pytest.importorskip("jwt")
    from urllib.parse import parse_qs

    import requests

    info = _service_account()
    calls = []

    def request(self, method, url, data=None, headers=None, **kwargs):
        calls.append((method, url.split("?")[0], data, dict(headers or {})))
        path = url.split("?")[0]
        if path == info["token_uri"]:
            body = {"access_token": "ya29.token", "expires_in": 3600, "token_type": "Bearer"}
        elif path.endswith("/projects/acme-analytics/datasets"):
            body = {"kind": "bigquery#datasetList", "datasets": [
                {"kind": "bigquery#dataset", "id": f"acme-analytics:{name}", "location": "US",
                 "datasetReference": {"datasetId": name, "projectId": "acme-analytics"}}
                for name in ("sales", "marketing")
            ]}
        elif path.endswith("/tables"):
            dataset = path.split("/datasets/")[1].split("/")[0]
            body = {"kind": "bigquery#tableList", "totalItems": 1, "tables": [{
                "kind": "bigquery#table", "id": f"acme-analytics:{dataset}.orders", "type": "TABLE",
                "tableReference": {"projectId": "acme-analytics", "datasetId": dataset, "tableId": "orders"},
            }]}
        else:
            raise AssertionError(f"Unexpected request {method} {url}")
        response = requests.Response()
        response.status_code, response.url = 200, url
        response.headers["content-type"] = "application/json"
        response._content = json.dumps(body).encode()
        return response

    monkeypatch.setattr(requests.Session, "request", request)
    source = BIGQUERY.build({"service_account": json.dumps(info)})
    assert source.get_tables() == ["acme-analytics.sales.orders", "acme-analytics.marketing.orders"]
    (token, *listing) = calls
    body = token[2].decode() if isinstance(token[2], bytes) else token[2]
    (assertion,) = parse_qs(body)["assertion"]
    from cryptography.hazmat.primitives.serialization import (
        load_pem_private_key,
    )

    public = load_pem_private_key(info["private_key"].encode(), password=None).public_key()
    claims = jwt.decode(assertion, public, algorithms=["RS256"], audience=info["token_uri"])
    assert claims["iss"] == info["client_email"]
    assert all(headers.get("authorization", headers.get("Authorization")) == "Bearer ya29.token"
               for *_rest, headers in listing)


def test_bigquery_refuses_what_is_not_a_service_account_key():
    with pytest.raises(ConnectorError, match="not JSON"):
        connectors_module._service_account("not json")
    with pytest.raises(ConnectorError, match="not a service account key"):
        connectors_module._service_account('{"type": "authorized_user"}')


# ---------------------------------------------------------------------------
# Dialects: the query check, access rules and the name check


class _Warehouse(BaseSQLSource):
    """A source listing its tables qualified, as Snowflake and BigQuery do; nothing is run."""

    tables = param.List()

    dialect = "snowflake"

    def get_tables(self):
        return list(self.tables)

    def get_sql_expr(self, table):
        return f"SELECT * FROM {table}"


class _BigQuery(_Warehouse):
    dialect = "bigquery"


SF = ["ANALYTICS.PUBLIC.ORDERS", "ANALYTICS.PUBLIC.CUSTOMERS"]
BQ = ["proj.sales.orders", "proj.sales.customers"]


@pytest.mark.parametrize(("cls", "tables", "sql"), [
    (_Warehouse, SF, "SELECT * FROM ANALYTICS.PUBLIC.ORDERS"),
    (_Warehouse, SF, "SELECT * FROM analytics.public.orders o JOIN ANALYTICS.PUBLIC.CUSTOMERS c ON o.id = c.id"),
    (_Warehouse, SF, "SELECT * FROM ANALYTICS.PUBLIC.ORDERS o, TABLE(FLATTEN(input => o.items)) f"),
    (_BigQuery, BQ, "SELECT * FROM `proj.sales.orders`"),
    (_BigQuery, BQ, "SELECT * FROM `proj`.sales.orders FOR SYSTEM_TIME AS OF CURRENT_TIMESTAMP()"),
])
def test_queries_of_the_listed_tables_pass(cls, tables, sql):
    source = cls(tables=tables)
    check_query(sql, source)
    assert file_reads(sql, source) == []
    assert check_names(sql, {table: ["id", "items"] for table in tables}, source.dialect) == []


@pytest.mark.parametrize(("cls", "tables", "sql", "reads"), [
    (_Warehouse, SF, "SELECT * FROM ANALYTICS.PUBLIC.ORDERS JOIN TABLE(RESULT_SCAN(LAST_QUERY_ID())) r ON 1 = 1",
     ["result_scan"]),
    (_Warehouse, SF, "SELECT $1 FROM @stage/orders.csv", ["@stage/orders.csv"]),
    (_Warehouse, SF, "SELECT * FROM ANALYTICS.PUBLIC.ORDERS, TABLE(ANALYTICS.INFORMATION_SCHEMA.QUERY_HISTORY()) q",
     ["query_history"]),
    (_BigQuery, BQ, 'SELECT * FROM EXTERNAL_QUERY("conn", "SELECT 1")', ["external_query"]),
    # sqlglot names the call identifier, or dynamic_identifier from 28 on.
    (_Warehouse, SF, "SELECT * FROM IDENTIFIER('ANALYTICS.PUBLIC.ORDERS')", [{"identifier", "dynamic_identifier"}]),
    (_Warehouse, SF, "SELECT * FROM TABLE('ANALYTICS.PUBLIC.ORDERS')", ["literal"]),
    (_Warehouse, SF, "SELECT * FROM ANALYTICS.PUBLIC.ORDERS, SNOWFLAKE.ACCOUNT_USAGE.QUERY_HISTORY q",
     ["SNOWFLAKE.ACCOUNT_USAGE.QUERY_HISTORY"]),
    (_Warehouse, SF, "SELECT * FROM ANALYTICS.PUBLIC.ORDERS, ANALYTICS.INFORMATION_SCHEMA.TABLES t",
     ["ANALYTICS.INFORMATION_SCHEMA.TABLES"]),
    (_BigQuery, BQ, "SELECT * FROM `proj.sales.orders`, `region-us`.INFORMATION_SCHEMA.JOBS",
     ["INFORMATION_SCHEMA.JOBS"]),
])
def test_other_data_is_refused_and_counts_as_a_file_read_under_access_rules(cls, tables, sql, reads):
    source = cls(tables=tables)
    with pytest.raises(ValueError, match=r"queries may only read the source.s tables|not a table of this source|reads no table"):
        check_query(sql, source)
    found = file_reads(sql, source)
    assert len(found) == len(reads)
    assert all(read in want if isinstance(want, set) else read == want for read, want in zip(found, reads))


@pytest.mark.parametrize(("cls", "tables", "sql", "hidden"), [
    (_Warehouse, SF, "SELECT * FROM ORDERS", "ANALYTICS.PUBLIC.ORDERS"),
    (_Warehouse, SF, "SELECT * FROM public.orders", "ANALYTICS.PUBLIC.ORDERS"),
    (_Warehouse, SF, "SELECT * FROM ANALYTICS.PUBLIC.ORDERS", "ANALYTICS.PUBLIC.ORDERS"),
    (_BigQuery, BQ, "SELECT * FROM sales.orders", "proj.sales.orders"),
    (_BigQuery, BQ, "SELECT * FROM `proj.sales.orders`", "proj.sales.orders"),
    (_BigQuery, BQ, "SELECT * FROM `proj`.`sales`.`orders`", "proj.sales.orders"),
    (_BigQuery, BQ, "SELECT * FROM `PROJ.SALES.ORDERS`", "proj.sales.orders"),
    (_Warehouse, SF, 'SELECT * FROM "ANALYTICS"."PUBLIC"."ORDERS"', "ANALYTICS.PUBLIC.ORDERS"),
    (_Warehouse, SF, "SELECT * FROM ANALYTICS..ORDERS", "ANALYTICS.PUBLIC.ORDERS"),
    # Tables listed by their bare names, as the Tables field of the form lists them.
    (_Warehouse, ["ORDERS", "CUSTOMERS"], "SELECT * FROM PUBLIC.ORDERS", "ORDERS"),
    (_Warehouse, ["ORDERS", "CUSTOMERS"], "SELECT * FROM ANALYTICS.PUBLIC.ORDERS", "ORDERS"),
    (_Warehouse, ["ORDERS", "CUSTOMERS"], 'SELECT * FROM "ANALYTICS"."PUBLIC"."ORDERS"', "ORDERS"),
    (_BigQuery, ["sales.orders", "sales.customers"], "SELECT * FROM `proj.sales.orders`", "sales.orders"),
])
def test_a_restricted_table_is_found_however_it_is_qualified(cls, tables, sql, hidden):
    source = cls(tables=tables)
    assert hidden_reads(sql, source, frozenset({hidden})) == [hidden]
    assert hidden_reads(sql, source, frozenset({tables[1]})) == []


def test_a_name_qualified_differently_from_a_restricted_table_is_another_table():
    source = _Warehouse(tables=SF)
    assert hidden_reads("SELECT * FROM OTHER.PUBLIC.ORDERS", source, frozenset({SF[0]})) == []
    assert hidden_reads("SELECT * FROM ANALYTICS.STAGING.ORDERS", source, frozenset({SF[0]})) == []


def test_a_bare_name_of_a_table_listed_qualified_is_refused_with_its_name():
    with pytest.raises(ValueError, match="Did you mean 'proj.sales.orders'"):
        check_query("SELECT * FROM sales.orders", _BigQuery(tables=BQ))


# ---------------------------------------------------------------------------
# Column statistics


def test_the_stats_adapter_is_picked_by_the_source_class_or_a_parent(monkeypatch):
    monkeypatch.setattr("lumen.data.stats._ADAPTERS", dict(STATS_ADAPTERS))

    class SnowflakeSource(_Warehouse):
        pass

    class BigQuerySource(_BigQuery):
        project_id = param.String()

    class Custom(SnowflakeSource):
        pass

    assert type(get_adapter(SnowflakeSource(tables=SF))) is SnowflakeStatsAdapter
    assert type(get_adapter(Custom(tables=SF))) is SnowflakeStatsAdapter
    adapter = get_adapter(BigQuerySource(tables=BQ), max_bytes_billed=10)
    assert type(adapter) is BigQueryStatsAdapter and adapter.max_bytes_billed == 10
    assert type(get_adapter(_Warehouse(tables=SF))) is StatsAdapter

    class MineAdapter(StatsAdapter):
        pass

    register_stats_adapter("_Warehouse", lambda source, _max_bytes: MineAdapter(source))
    assert type(get_adapter(_BigQuery(tables=BQ))) is MineAdapter


def test_closing_the_dialog_forgets_the_secrets_typed(project):
    dialog = _dialog(project, "snowflake")
    dialog._fields["snowflake"]["account"].value = "acme"
    from panel.util import edit_readonly

    password = dialog._fields["snowflake"]["password"]
    with edit_readonly(password):
        password.value_input = PASSWORD
    assert dialog.values()["password"] == PASSWORD
    dialog.close()
    assert dialog.values()["password"] == "" and dialog.values()["account"] == "acme"


def test_closing_the_dialog_from_the_browser_forgets_the_secrets_typed(project):
    dialog = _dialog(project, "snowflake")
    dialog._fields["snowflake"]["auth"].value = "key_pair"
    dialog._fields["snowflake"]["private_key"].value = _pem()
    dialog._location.value = "postgresql://ana:hunter2@db/fleet"
    dialog._dialog.open = False
    assert dialog.values()["private_key"] == "" and dialog._location.value == ""
