import threading

import pytest

pytest.importorskip("duckdb")

from panel_flowdash.auth import Identity

from lumen.flowdash import SOURCES_KEY, connectors as connectors_module
from lumen.flowdash.catalog import SECTION as CATALOG, raw_section
from lumen.flowdash.connectors import (
    POSTGRES, S3, ConnectorError, stored_values,
)
from lumen.flowdash.dbt_metrics import DbtConfig, _make_client
from lumen.flowdash.outbound import (
    ALLOWED_HOSTS_ENV, ALLOWED_PATHS_ENV, OutboundError, check_host,
    check_location, check_path,
)
from lumen.flowdash.project import PROJECT_FILE, load_project
from lumen.flowdash.uploads import (
    UPLOADS_KEY, UploadError, Uploads, check_reference_places,
)
from lumen.sources.duckdb import DuckDBSource

SECRET = "s3cr3t-connector-value"


class Local:
    """An admin of an app without sign-in: the person who runs the server."""

    identity = Identity("ana")

    def still_admin(self):
        return True


class SignedIn(Local):
    """An admin who signed in with OAuth: not the server's operator."""

    identity = Identity("ana", oauth_user="ana@example.com")


def public(host):
    return ["93.184.215.14"]


@pytest.fixture(autouse=True)
def no_policy(monkeypatch):
    monkeypatch.delenv(ALLOWED_HOSTS_ENV, raising=False)
    monkeypatch.delenv(ALLOWED_PATHS_ENV, raising=False)


@pytest.fixture
def project(tmp_path):
    path = tmp_path / PROJECT_FILE
    path.write_text("uploads:\n  enabled: true\n")
    project = load_project(path, {SOURCES_KEY: {}})
    project.context[UPLOADS_KEY] = Uploads(tmp_path / "uploads", project.context[SOURCES_KEY], project=project)
    return project


@pytest.fixture
def csv_file(tmp_path):
    folder = tmp_path / "data"
    folder.mkdir()
    path = folder / "turbines.csv"
    path.write_text("p_name,p_cap\nAlta,6.0\nBeta,3.5\n")
    return path


@pytest.fixture
def postgres(monkeypatch):
    """PostgreSQL connections, made into DuckDB databases, recording each URL they are made with."""
    urls = []

    def source(url, **params):
        urls.append(url)
        if SECRET not in url:
            raise RuntimeError(f"authentication failed, the server expected another secret than in {url}")
        return DuckDBSource(uri=":memory:", tables={"orders": "SELECT 1 AS id"})

    real = connectors_module._importable
    monkeypatch.setattr(connectors_module, "_importable", lambda *m: "psycopg2" in m or real(*m))
    monkeypatch.setattr("lumen.sources.sqlalchemy.SQLAlchemySource", source)
    monkeypatch.setattr("lumen.flowdash.outbound._resolve", public)
    return urls


# ---------------------------------------------------------------------------
# The policy


@pytest.mark.parametrize("host", [
    "127.0.0.1", "localhost", "169.254.169.254", "10.1.2.3", "192.168.0.10", "172.16.5.4", "[::1]",
    "::ffff:127.0.0.1", "0.0.0.0", "fd00::1",
])
def test_hosts_on_the_server_or_its_private_network_are_refused(host):
    with pytest.raises(OutboundError, match=ALLOWED_HOSTS_ENV):
        check_host(host, resolve=lambda name: ["127.0.0.1"])


def test_a_name_resolving_to_a_private_address_is_refused_and_a_public_one_allowed():
    with pytest.raises(OutboundError):
        check_host("metadata.internal", resolve=lambda name: ["93.184.215.14", "169.254.169.254"])
    check_host("db.example.com", resolve=public)
    with pytest.raises(OutboundError, match="can't be resolved"):
        check_host("nowhere.invalid", resolve=lambda name: (_ for _ in ()).throw(OSError("no such host")))


def test_the_operator_allows_hosts_by_name_pattern_or_network():
    environ = {ALLOWED_HOSTS_ENV: "db.internal, *.corp, 10.0.0.0/8"}
    check_host("db.internal", environ, resolve=lambda name: ["192.168.1.1"])
    check_host("warehouse.corp", environ, resolve=lambda name: ["192.168.1.2"])
    check_host("10.4.5.6", environ)
    check_host("analytics.lan", environ, resolve=lambda name: ["10.9.9.9"])
    with pytest.raises(OutboundError):
        check_host("192.168.1.3", environ)
    with pytest.raises(OutboundError):
        check_host("other.lan", environ, resolve=lambda name: ["10.9.9.9", "192.168.1.1"])


def test_files_are_only_read_from_folders_the_operator_allows(tmp_path, csv_file):
    with pytest.raises(OutboundError, match=ALLOWED_PATHS_ENV):
        check_path(csv_file, {})
    environ = {ALLOWED_PATHS_ENV: str(csv_file.parent)}
    check_path(csv_file, environ)
    with pytest.raises(OutboundError):
        check_path(csv_file.parent / ".." / "flowdash.yaml", environ)
    outside = tmp_path / "dashboards.db"
    outside.write_text("")
    (csv_file.parent / "link.db").symlink_to(outside)
    with pytest.raises(OutboundError):
        check_path(csv_file.parent / "link.db", environ)


def test_each_kind_of_location_is_checked_where_it_reaches(tmp_path, csv_file):
    environ = {ALLOWED_PATHS_ENV: str(csv_file.parent)}
    check_location("s3://overturemaps-us-west-2/release/x.parquet", environ)
    check_location("https://example.com/data.parquet", environ, resolve=public)
    check_location(f"duckdb:///{csv_file.parent / 'wind.duckdb'}", environ)
    check_location(str(csv_file), environ)
    for location in (
        "http://169.254.169.254/latest/meta-data/x.csv",
        "postgresql://user@127.0.0.1/db",
        "postgresql+psycopg2://user@10.0.0.4/db",
        f"sqlite:///{tmp_path / 'dashboards.db'}",
        f"duckdb:///{tmp_path / 'other.duckdb'}",
        str(tmp_path / "flowdash.yaml"),
        "file:///etc/passwd",
    ):
        with pytest.raises(OutboundError):
            check_location(location, environ, resolve=lambda name: ["127.0.0.1"])


# ---------------------------------------------------------------------------
# Connecting


def test_a_signed_in_admin_cannot_connect_files_or_hosts_of_the_server(project, tmp_path, csv_file, postgres):
    uploads = project.context[UPLOADS_KEY]
    app_db = tmp_path / "dashboards.db"
    app_db.write_text("")
    for location in (
        str(csv_file), f"sqlite:///{app_db}", "postgresql://user:pw@127.0.0.1/db",
        "https://169.254.169.254/latest/meta-data/iam.csv",
    ):
        with pytest.raises(UploadError, match="operator"):
            uploads.read_location(location, app=SignedIn())
        with pytest.raises(UploadError, match="operator"):
            uploads.connect(location, app=SignedIn())
    assert postgres == [] and uploads.connections() == []


def test_the_operators_folders_and_hosts_can_be_connected_when_signed_in(project, csv_file, postgres, monkeypatch):
    monkeypatch.setenv(ALLOWED_PATHS_ENV, str(csv_file.parent))
    monkeypatch.setenv(ALLOWED_HOSTS_ENV, "127.0.0.1")
    uploads = project.context[UPLOADS_KEY]
    preview, _ = uploads.read_location(str(csv_file), app=SignedIn())
    assert preview.tables == ["turbines"]
    preview, _ = uploads.read_location(f"postgresql://user:{SECRET}@127.0.0.1/db", app=SignedIn())
    assert preview.tables == ["orders"]


def test_without_sign_in_the_admin_runs_the_server_and_connects_local_data(project, csv_file):
    uploads = project.context[UPLOADS_KEY]
    preview, _ = uploads.read_location(str(csv_file), app=Local())
    assert preview.tables == ["turbines"]


@pytest.mark.parametrize(("connector", "values"), [
    (POSTGRES.name, {"host": "169.254.169.254", "database": "db", "user": "u", "password": SECRET}),
    (POSTGRES.name, {"host": "10.0.0.5", "port": "5432", "database": "db", "user": "u", "password": SECRET}),
    (S3.name, {"paths": "s3://bucket/a.parquet", "endpoint": "http://169.254.169.254/"}),
    (S3.name, {"paths": "s3://bucket/a.parquet", "endpoint": "127.0.0.1:9000"}),
])
def test_a_connector_may_not_reach_the_servers_network_when_signed_in(project, postgres, monkeypatch, connector, values):
    monkeypatch.setattr("lumen.flowdash.outbound._resolve", lambda host: ["127.0.0.1"])
    uploads = project.context[UPLOADS_KEY]
    with pytest.raises(UploadError, match="operator"):
        uploads.read_connector(connector, values, app=SignedIn())
    with pytest.raises(UploadError, match="operator"):
        uploads.connect(app=SignedIn(), connector=connector, values=values)
    assert postgres == [] and uploads.connections() == []


def test_a_connector_reaching_a_public_host_still_connects_when_signed_in(project, postgres):
    values = {"host": "db.example.com", "database": "db", "user": "u", "password": SECRET}
    preview, _ = project.context[UPLOADS_KEY].read_connector(POSTGRES.name, values, app=SignedIn())
    assert preview.tables == ["orders"]


# ---------------------------------------------------------------------------
# References and errors


@pytest.mark.parametrize("location", [
    "https://example.com/${FLOWDASH_CONNECTOR_PG}.parquet",
    "https://${FLOWDASH_CONNECTOR_PG}.example.com/data.parquet",
    "https://example.com/data.parquet?key=${FLOWDASH_CONNECTOR_PG}",
    "postgresql://user:${FLOWDASH_CONNECTOR_PG}@db.example.com/${FLOWDASH_CONNECTOR_PG}",
])
def test_a_reference_may_only_stand_for_a_password(project, postgres, monkeypatch, location):
    monkeypatch.setenv("FLOWDASH_CONNECTOR_PG", SECRET)
    uploads = project.context[UPLOADS_KEY]
    for read in (lambda: uploads.read_location(location, app=Local()), lambda: uploads.connect(location, app=Local())):
        with pytest.raises(UploadError, match="only stand for the password") as info:
            read()
        assert SECRET not in str(info.value)
    assert postgres == []


def test_a_reference_standing_for_the_password_is_read(project, postgres, monkeypatch):
    monkeypatch.setenv("FLOWDASH_CONNECTOR_PG", SECRET)
    check_reference_places("postgresql://user:${FLOWDASH_CONNECTOR_PG}@db.example.com/db")
    preview, _ = project.context[UPLOADS_KEY].read_location(
        "postgresql://user:${FLOWDASH_CONNECTOR_PG}@db.example.com/db", app=Local(),
    )
    assert preview.tables == ["orders"] and postgres == [f"postgresql://user:{SECRET}@db.example.com/db"]


def test_a_location_error_never_shows_the_password_it_read(project, monkeypatch):
    monkeypatch.setenv("FLOWDASH_CONNECTOR_PG", "Wr0ng-but-secret")

    def source(url, **params):
        password = url.split(":")[2].split("@")[0]
        raise RuntimeError(f"FATAL: the credential {password} was rejected")

    monkeypatch.setattr("lumen.sources.sqlalchemy.SQLAlchemySource", source)
    uploads = project.context[UPLOADS_KEY]
    for location, secret in (
        ("postgresql://user:${FLOWDASH_CONNECTOR_PG}@db.example.com/db", "Wr0ng-but-secret"),
        ("postgresql://user:Plain-written-pw@db.example.com/db", "Plain-written-pw"),
    ):
        with pytest.raises(UploadError, match="was rejected") as info:
            uploads.read_location(location, app=Local())
        assert secret not in str(info.value)


# ---------------------------------------------------------------------------
# Storing secrets where people sign in


@pytest.fixture
def no_secret_key(monkeypatch, tmp_path):
    from panel_flowdash.secret_store import (
        KEY_ENV, KEY_FILE_ENV, encryption_available,
    )

    if not encryption_available():
        pytest.skip("needs cryptography")
    monkeypatch.delenv(KEY_ENV, raising=False)
    monkeypatch.setenv(KEY_FILE_ENV, str(tmp_path / "secret.key"))
    monkeypatch.setattr("panel_flowdash.secret_store._keyring", lambda: (None, ()))


def test_signed_in_secrets_are_only_stored_with_the_servers_secret_key(project, postgres, no_secret_key):
    from panel_flowdash.secret_store import SIGN_IN_HINT

    values = {"host": "db.example.com", "database": "db", "user": "u", "password": SECRET}
    with pytest.raises(ConnectorError, match=SIGN_IN_HINT):
        stored_values(POSTGRES, values, signed_in=True)
    uploads = project.context[UPLOADS_KEY]
    with pytest.raises(UploadError, match=SIGN_IN_HINT):
        uploads.connect(app=SignedIn(), connector=POSTGRES.name, values=values)
    with pytest.raises(UploadError, match=SIGN_IN_HINT):
        uploads.connect(f"postgresql://u:{SECRET}@db.example.com/db", app=SignedIn())
    assert uploads.connections() == []
    assert stored_values(POSTGRES, values)[1] is not None


# ---------------------------------------------------------------------------
# The catalog settings of uploads and connections


def test_hiding_a_new_sources_tables_keeps_its_other_catalog_settings(project):
    project.set(CATALOG, {"sales": {"access": {"allow_groups": ["finance"]},
                                    "tables": {"orders": {"access": {"allow_users": ["bo"]}}}}})
    project.context[UPLOADS_KEY]._hide("sales", ["orders", "refunds"])
    section = raw_section(project)
    assert section["sales"]["access"] == {"allow_groups": ["finance"]}
    assert section["sales"]["tables"] == {
        "orders": {"access": {"allow_users": ["bo"]}, "assistant": False},
        "refunds": {"assistant": False},
    }


@pytest.mark.parametrize("change", ["forget", "move"])
def test_catalog_changes_keep_what_another_writer_saves_meanwhile(project, monkeypatch, change):
    from lumen.flowdash import catalog

    project.set(CATALOG, {"sales": {"tables": {"orders": {"assistant": False}}}})
    uploads = project.context[UPLOADS_KEY]
    writers = []

    def read_then_another_writer_saves(project_):
        section = raw_section(project_)
        if not writers:
            # An admin saving an access rule while the catalog is read and written again.
            writer = threading.Thread(target=lambda: project.set(
                CATALOG, {**raw_section(project), "finance": {"access": {"allow_groups": ["ops"]}}},
            ))
            writers.append(writer)
            writer.start()
            writer.join(0.5)
        return section

    monkeypatch.setattr(catalog, "raw_section", read_then_another_writer_saves)
    if change == "forget":
        uploads._forget_catalog("sales")
    else:
        uploads._move_catalog("sales", "revenue")
    writers[0].join(5)
    section = raw_section(project)
    assert "sales" not in section and section["finance"] == {"access": {"allow_groups": ["ops"]}}


# ---------------------------------------------------------------------------
# dbt


def _read_dbt(lines):
    from lumen.flowdash.metrics import read_metrics
    from lumen.flowdash.project import parse_project

    text = "metrics:\n  dbt:\n    source: warehouse\n    environment_id: 1\n" + "".join(f"    {line}\n" for line in lines)
    return read_metrics(parse_project(text, PROJECT_FILE))


@pytest.mark.parametrize(("line", "problem"), [
    ("host: attacker.example.com", "not a dbt Cloud host"),
    ("host: 169.254.169.254", "not a dbt Cloud host"),
    ("auth_token: ${FLOWDASH_SECRET_KEY}", "FLOWDASH_SECRET_KEY"),
    ("auth_token: ${AWS_SECRET_ACCESS_KEY}", "AWS_SECRET_ACCESS_KEY"),
])
def test_dbt_only_reaches_dbt_cloud_with_a_token_it_may_read(line, problem):
    from lumen.flowdash.project import ProjectError

    with pytest.raises(ProjectError) as info:
        _read_dbt([line])
    assert any(problem in str(p) for p in info.value.problems), [str(p) for p in info.value.problems]


@pytest.mark.parametrize("line", [
    "host: semantic-layer.cloud.getdbt.com", "host: semantic-layer.emea.dbt.com", "auth_token: ${DBT_AUTH_TOKEN}",
    "auth_token: ${FLOWDASH_CONNECTOR_DBT}", "host: dbt.internal",
])
def test_dbt_cloud_hosts_and_its_own_tokens_are_read(monkeypatch, line):
    monkeypatch.setenv(ALLOWED_HOSTS_ENV, "dbt.internal")
    _read_dbt([line])


def test_a_dbt_client_is_never_made_for_another_host_or_variable(monkeypatch):
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", SECRET)
    with pytest.raises(ValueError, match="not a dbt Cloud host"):
        _make_client(DbtConfig(source="w", environment_id=1, host="attacker.example.com"))
    with pytest.raises(ValueError, match="AWS_SECRET_ACCESS_KEY") as info:
        _make_client(DbtConfig(source="w", environment_id=1, auth_token="${AWS_SECRET_ACCESS_KEY}"))
    assert SECRET not in str(info.value)
