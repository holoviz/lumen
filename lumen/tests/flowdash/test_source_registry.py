import json

from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("duckdb")

from panel_flowdash import AssetItem, FlowDash, MemoryAssetStore
from panel_flowdash.auth import Identity
from panel_flowdash.sources import SourceError, SourceRequest, form_fields

from lumen.flowdash import (
    COMPONENTS, SOURCES_KEY, connectors as connectors_module,
)
from lumen.flowdash.connectors import SNOWFLAKE
from lumen.flowdash.contracts import SOURCE_ID
from lumen.flowdash.project import PROJECT_FILE, load_project
from lumen.flowdash.source_registry import (
    SourceRegistry, attach_source_registry, lineage_reads, schema,
)
from lumen.flowdash.uploads import UPLOADS_KEY, Uploads
from lumen.sources.duckdb import DuckDBSource

PASSWORD = "pg-password-never-in-the-manifest"


class App:
    def __init__(self, admin=True, editor=None, store=None):
        self.identity = Identity("ana")
        self.admin = admin
        self.editor = editor
        self.store = store

    def still_admin(self):
        return self.admin

    _still_admin = still_admin


@pytest.fixture
def secret_key(monkeypatch):
    from panel_flowdash.secret_store import (
        KEY_ENV, encryption_available, fernet_key,
    )

    if not encryption_available():
        pytest.skip("needs cryptography")
    monkeypatch.setenv(KEY_ENV, fernet_key())
    monkeypatch.setattr("panel_flowdash.secret_store._keyring", lambda: (None, ()))


@pytest.fixture
def uploads(tmp_path):
    path = tmp_path / PROJECT_FILE
    path.write_text("uploads:\n  enabled: true\n")
    project = load_project(path, {SOURCES_KEY: {}})
    uploads = Uploads(tmp_path / "uploads", project.context[SOURCES_KEY], project=project)
    project.context[UPLOADS_KEY] = uploads
    return uploads


@pytest.fixture
def csv_file(tmp_path):
    path = tmp_path / "turbines.csv"
    path.write_text("p_name,p_cap\nAlta,6.0\nBeta,3.5\n")
    return path


@pytest.fixture
def postgres(monkeypatch):
    """PostgreSQL with a driver, whose SQLAlchemySource is a DuckDB database that checks the password."""
    built = []

    def source(url, **params):
        built.append({"url": url, **params})
        if PASSWORD not in url:
            raise RuntimeError(f"password authentication failed for {url}")
        return DuckDBSource(uri=":memory:", tables={"orders": "SELECT 1 AS id, 30 AS amount"})

    real = connectors_module._importable
    monkeypatch.setattr(connectors_module, "_importable", lambda *m: "psycopg2" in m or real(*m))
    monkeypatch.setattr("lumen.sources.sqlalchemy.SQLAlchemySource", source)
    return built


PG = {"host": "db.example.com", "database": "sales", "user": "lumen", "password": PASSWORD}


def _request(kind, name, values, replaces=None):
    return SourceRequest(kind, name, values, person="ana", replaces=replaces)


# ---------------------------------------------------------------------------
# The kinds


def test_each_connector_is_a_kind_whose_form_is_its_fields(uploads):
    kinds = {k.name: k for k in SourceRegistry(uploads, App()).kinds()}
    assert list(kinds)[:5] == ["location", "snowflake", "bigquery", "postgres", "s3"]
    fields = {f.name: f for f in form_fields(schema(SNOWFLAKE))}
    assert {n for n, f in fields.items() if f.secret} == {"password", "private_key", "private_key_password"}
    assert fields["private_key"].multiline and fields["private_key"].when == {"auth": "key_pair"}
    assert fields["auth"].options == {"Password": "password", "Key pair": "key_pair"}
    assert fields["account"].required and fields["account"].description == "e.g. myorg-myaccount"


def test_connections_may_reference_the_connector_environment_variables(uploads, monkeypatch):
    from panel_flowdash.sources import reference_problems

    from lumen.flowdash.connectors import SECRET_ENV_VARS_ENV, get_connector

    registry = SourceRegistry(uploads, App())
    postgres = schema(get_connector("postgres"))
    assert reference_problems(postgres, {"password": "${FLOWDASH_CONNECTOR_PG_PASSWORD}"}, registry.allowed_env) == []
    assert reference_problems(postgres, {"password": "${HOME}"}, registry.allowed_env)
    monkeypatch.setenv(SECRET_ENV_VARS_ENV, "WAREHOUSE_*")
    assert registry.allowed_env == ("WAREHOUSE_*",)


# ---------------------------------------------------------------------------
# A file, read by DuckDB


def test_a_file_is_tested_connected_listed_and_kept(uploads, csv_file, tmp_path):
    registry = SourceRegistry(uploads, App())
    check = registry.test(_request("location", "turbines", {"location": str(csv_file)}))
    assert check.ok and check.tables == ("turbines",)
    assert "turbines" not in uploads.sources

    source = registry.connect(_request("location", "turbines", {"location": str(csv_file)}))
    assert (source.name, source.kind, source.status, source.tables) == ("turbines", "location", "connected", ("turbines",))
    assert source.added_by == "ana" and source.values == {"location": str(csv_file)}
    assert [s.name for s in registry.sources()] == ["turbines"]

    restored = Uploads(tmp_path / "uploads", {}, project=uploads.project)
    restored.restore()
    assert "turbines" in restored.sources


def test_a_source_whose_credentials_cannot_be_read_fails_the_test(uploads, csv_file, monkeypatch):
    from lumen.flowdash import source_registry
    from lumen.flowdash.uploads import UploadError

    registry = SourceRegistry(uploads, App())
    registry.connect(_request("location", "turbines", {"location": str(csv_file)}))

    def unreadable(connection):
        raise UploadError("Its credentials can't be read, so it is not connected.")

    monkeypatch.setattr(source_registry, "resolved_location", unreadable)
    shown = uploads.connection("turbines").shown
    check = registry.test(_request("location", "turbines", {"location": shown}, replaces="turbines"))
    assert not check.ok and "credentials can't be read" in check.message


def test_a_connected_source_reaches_every_open_session(uploads, csv_file):
    sessions = [App(editor=FlowDash(components=COMPONENTS, context={SOURCES_KEY: {}})) for _ in range(2)]
    with ThreadPoolExecutor(1) as pool:
        for app in sessions:
            pool.submit(uploads.attach, app).result()
    registry = SourceRegistry(uploads, sessions[0])
    registry.connect(_request("location", "turbines", {"location": str(csv_file)}))
    assert all("turbines" in app.editor.context[SOURCES_KEY] for app in sessions)
    registry.disconnect("turbines", "ana")
    assert all("turbines" not in app.editor.context[SOURCES_KEY] for app in sessions)
    assert registry.sources() == []


def test_a_file_that_is_not_there_fails_the_test(uploads, tmp_path):
    check = SourceRegistry(uploads, App()).test(_request("location", "x", {"location": str(tmp_path / "nope.csv")}))
    assert not check.ok and check.message


def test_only_an_admin_may_test_or_connect(uploads, csv_file):
    registry = SourceRegistry(uploads, App(admin=False))
    assert "Only admins" in registry.test(_request("location", "t", {"location": str(csv_file)})).message


# ---------------------------------------------------------------------------
# PostgreSQL, mocked


def test_postgres_is_built_from_its_fields_and_keeps_its_password_encrypted(uploads, secret_key, postgres):
    registry = SourceRegistry(uploads, App())
    assert not registry.test(_request("postgres", "sales", {**PG, "password": "wrong"})).ok
    check = registry.test(_request("postgres", "sales", {**PG, "port": "6543", "sslmode": "require"}))
    assert check.ok and check.tables == ("orders",)
    assert postgres[-1]["url"] == f"postgresql+psycopg2://lumen:{PASSWORD}@db.example.com:6543/sales?sslmode=require"

    source = registry.connect(_request("postgres", "sales", PG))
    assert source.location == "postgresql://lumen@db.example.com/sales"
    assert "password" not in source.values and source.values["host"] == "db.example.com"
    manifest = (uploads.directory / "manifest.json").read_text()
    assert PASSWORD not in manifest and json.loads(manifest)["sources"][0]["connector"] == "postgres"


def test_editing_postgres_keeps_the_password_unless_a_new_one_is_given(uploads, secret_key, postgres):
    registry = SourceRegistry(uploads, App())
    registry.connect(_request("postgres", "sales", PG))
    before = uploads.connection("sales")

    edited = {k: v for k, v in PG.items() if k != "password"} | {"schema": "mart"}
    source = registry.connect(_request("postgres", "sales", edited, replaces="sales"))
    assert PASSWORD in postgres[-1]["url"] and postgres[-1]["schema"] == "mart"
    assert source.name == "sales" and source.values["schema"] == "mart"
    after = uploads.connection("sales")
    assert (after.id, after.added_at) == (before.id, before.added_at)
    assert [s.name for s in registry.sources()] == ["sales"]

    assert not registry.test(_request("postgres", "sales", {**edited, "password": "rotated"}, replaces="sales")).ok


@pytest.mark.parametrize("moved", [
    {"host": "evil.example.com"}, {"port": "6543"}, {"database": "other"}, {"sslmode": "disable"},
])
def test_a_stored_password_is_never_sent_to_another_place(uploads, secret_key, postgres, moved):
    registry = SourceRegistry(uploads, App())
    registry.connect(_request("postgres", "sales", PG))
    built = len(postgres)
    edited = {k: v for k, v in PG.items() if k != "password"} | moved
    check = registry.test(_request("postgres", "sales", edited, replaces="sales"))
    assert not check.ok and check.message == "Enter the password again when you change where it connects."
    assert len(postgres) == built
    assert registry.connect(_request("postgres", "sales", {**PG, **moved}, replaces="sales")).name == "sales"


def test_the_stored_password_is_kept_when_the_ssl_mode_stays_the_same(uploads, secret_key, postgres):
    registry = SourceRegistry(uploads, App())
    registry.connect(_request("postgres", "sales", {**PG, "sslmode": "verify-full"}))
    edited = {k: v for k, v in PG.items() if k != "password"}
    assert not registry.test(_request("postgres", "sales", edited | {"sslmode": "disable"}, replaces="sales")).ok
    assert registry.test(_request("postgres", "sales", edited | {"sslmode": "verify-full"}, replaces="sales")).ok
    registry.connect(_request("postgres", "other", PG))
    assert registry.test(_request("postgres", "other", edited | {"sslmode": "prefer"}, replaces="other")).ok


def test_renaming_a_source_frees_its_old_name(uploads, secret_key, postgres):
    registry = SourceRegistry(uploads, App(store=MemoryAssetStore()))
    registry.connect(_request("postgres", "sales", PG))
    registry.connect(_request("postgres", "revenue", PG, replaces="sales"))
    assert [s.name for s in registry.sources()] == ["revenue"]
    assert "sales" not in uploads.sources and "revenue" in uploads.sources


def test_a_source_a_dashboard_reads_keeps_its_name(uploads, secret_key, postgres):
    store = MemoryAssetStore()
    dashboard = store.create_asset("ana", "Sales overview")
    dashboard.items.append(AssetItem("n1", SOURCE_ID, config={"ref": "sales"}))
    store.save_asset(dashboard)
    registry = SourceRegistry(uploads, App(store=store))
    registry.connect(_request("postgres", "sales", PG))
    with pytest.raises(SourceError, match="Sales overview reads 'sales', so it keeps its name"):
        registry.connect(_request("postgres", "revenue", PG, replaces="sales"))
    assert [s.name for s in registry.sources()] == ["sales"]
    assert registry.connect(_request("postgres", "sales", {**PG, "schema": "mart"}, replaces="sales")).name == "sales"


# ---------------------------------------------------------------------------
# Listing connected sources never queries them


def test_listing_sources_never_queries_them_and_keeps_what_a_check_found(uploads, csv_file, tmp_path, monkeypatch):
    registry = SourceRegistry(uploads, App())
    registry.connect(_request("location", "turbines", {"location": str(csv_file)}))
    monkeypatch.setattr(Uploads, "_list_in_background", lambda self, refs: None)
    restored = Uploads(tmp_path / "uploads", {}, project=uploads.project)
    restored.restore()
    registry = SourceRegistry(restored, App())
    calls = []

    def fail(source):
        calls.append(source)
        raise RuntimeError("connection timed out")

    monkeypatch.setattr("lumen.flowdash.nodes.listed_tables", fail)
    for _ in range(3):
        (source,) = registry.sources()
        assert (source.status, source.tables, source.checked_at) == ("unknown", (), None)
    assert calls == []

    check = registry.check("turbines")
    assert not check.ok and "connection timed out" in check.message
    for _ in range(3):
        (source,) = registry.sources()
        assert (source.status, source.message) == ("error", check.message) and source.checked_at
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# Sources served without an admin connecting them

def test_a_source_given_in_code_is_listed_locked_and_checked(uploads, csv_file, monkeypatch):
    uploads.sources["warehouse"] = DuckDBSource(uri=":memory:", tables={"orders": "SELECT 1 AS id"})
    registry = SourceRegistry(uploads, App())
    registry.connect(_request("location", "turbines", {"location": str(csv_file)}))
    calls = []
    monkeypatch.setattr("lumen.flowdash.nodes.listed_tables", lambda source: calls.append(source) or ["orders"])

    connected, served = registry.sources()
    assert (connected.name, connected.defined_in, connected.locked) == ("turbines", None, False)
    assert (served.name, served.kind, served.defined_in, served.locked) == ("warehouse", "DuckDB", "code", True)
    assert (served.status, served.tables, served.checked_at) == ("unknown", (), None)
    assert served.can_check and not served.can_refresh
    assert calls == []

    check = registry.check("warehouse")
    assert check.ok and check.tables == ("orders",)
    (_, served) = registry.sources()
    assert (served.status, served.tables) == ("connected", ("orders",)) and served.checked_at
    assert len(calls) == 1


def test_a_failed_check_of_a_source_given_in_code_shows_no_credential(uploads, monkeypatch):
    uploads.sources["warehouse"] = DuckDBSource(uri=":memory:", tables={"orders": "SELECT 1 AS id"})
    registry = SourceRegistry(uploads, App())

    def fail(source):
        raise RuntimeError("could not connect to postgresql://u:hunter2@h/db\nat /srv/app/driver.py")

    monkeypatch.setattr("lumen.flowdash.nodes.listed_tables", fail)
    check = registry.check("warehouse")
    assert not check.ok and "hunter2" not in check.message and "/srv" not in check.message
    (served,) = registry.sources()
    assert (served.status, served.tables) == ("error", ()) and served.checked_at
    assert "hunter2" not in served.message and served.message in check.message


def test_the_location_of_a_source_given_in_code_shows_no_credential(uploads):
    source = DuckDBSource(uri=":memory:", tables={"orders": "SELECT 1 AS id"})
    uploads.sources["warehouse"] = source
    source.uri = "md:analytics?motherduck_token=SECRET123"
    (served,) = SourceRegistry(uploads, App()).sources()
    assert served.location.startswith("md:analytics") and "SECRET123" not in served.location


def test_an_upload_is_listed_locked_as_defined_in_data(uploads):
    uploads.add(b"region,revenue\nNorth,1\n", "sales.csv", app=App())
    (source,) = SourceRegistry(uploads, App()).sources()
    assert (source.name, source.kind, source.location) == ("sales", "Upload", "sales.csv")
    assert (source.defined_in, source.added_by, source.tables) == ("Data", "ana", ("sales",))


def test_a_served_lumen_app_lists_the_sources_it_was_given(tmp_path, monkeypatch, csv_file):
    from lumen.flowdash.app import build_routes

    monkeypatch.chdir(tmp_path)
    (tmp_path / PROJECT_FILE).write_text("uploads:\n  enabled: true\n")
    routes = build_routes([str(csv_file)], db_path=tmp_path / "dash.db", project=tmp_path / PROJECT_FILE)
    registry = routes["/"]().source_registry
    # The admin page asks for a live admin before a check
    registry.app.still_admin = lambda: True
    (source,) = registry.sources()
    assert (source.name, source.defined_in) == ("turbines", "code")
    assert registry.check("turbines").ok
    (source,) = registry.sources()
    assert (source.tables, source.location) == (("turbines",), "turbines.csv")


# ---------------------------------------------------------------------------
# The rest


def test_used_by_names_the_dashboards_reading_the_source(uploads):
    store = MemoryAssetStore()
    dashboard = store.create_asset("ana", "Sales overview")
    dashboard.items.append(AssetItem("n1", SOURCE_ID, config={"ref": "sales"}))
    store.save_asset(dashboard)
    store.create_asset("ana", "Empty")
    assert SourceRegistry(uploads, App(store=store)).used_by("sales") == ["Sales overview"]


def test_lineage_reads_the_ref_of_each_lumen_node(uploads):
    from panel_flowdash.lineage import DataRead

    store = MemoryAssetStore()
    dashboard = store.create_asset("ana", "Sales overview")
    dashboard.items += [
        AssetItem("n1", SOURCE_ID, config={"ref": "sales"}),
        AssetItem("n2", "Lumen/table", config={"ref": "sales", "table": "orders"}),
        AssetItem("n3", "Other/reader", config={"source": "files", "table": "a.csv"}),
    ]
    assert lineage_reads(dashboard) == [
        DataRead("sales", None, "n1"), DataRead("sales", "orders", "n2"), DataRead("files", "a.csv", "n3"),
    ]


def test_a_check_lists_the_tables_again(uploads, csv_file):
    registry = SourceRegistry(uploads, App())
    registry.connect(_request("location", "turbines", {"location": str(csv_file)}))
    check = registry.check("turbines")
    assert check.ok and check.tables == ("turbines",)
    assert not registry.check("gone").ok


def test_a_lumen_session_gets_a_registry(uploads, tmp_path):
    from panel_flowdash.app import FlowDashApp

    app = FlowDashApp(registry={}, project_dir=tmp_path, store=MemoryAssetStore(), notifications=False,
                      include_builtin_components=False)
    registry = attach_source_registry(app, uploads)
    assert app.source_registry is registry and registry.uploads is uploads
    assert attach_source_registry(app, None) is None


def test_a_served_lumen_app_offers_its_sources_in_admin(tmp_path, monkeypatch, csv_file):
    from lumen.flowdash.app import build_routes

    monkeypatch.chdir(tmp_path)
    (tmp_path / PROJECT_FILE).write_text("uploads:\n  enabled: true\n")
    routes = build_routes([str(csv_file)], db_path=tmp_path / "dash.db", project=tmp_path / PROJECT_FILE)
    app = routes["/"]()
    assert isinstance(app.source_registry, SourceRegistry)
    assert app.source_registry.uploads is app.editor.context[UPLOADS_KEY]
    assert app.lineage_reads is lineage_reads
