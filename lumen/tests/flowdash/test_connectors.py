import json
import logging

from dataclasses import replace

import param
import pytest

pytest.importorskip("duckdb")


from lumen.data.sql_names import check_names
from lumen.data.stats import (
    _ADAPTERS as STATS_ADAPTERS, BigQueryStatsAdapter, SnowflakeStatsAdapter,
    StatsAdapter, get_adapter, register_stats_adapter,
)
from lumen.flowdash import SOURCES_KEY, connectors as connectors_module, nodes
from lumen.flowdash.access import file_reads
from lumen.flowdash.add_data import (
    TILE_FILTER_THRESHOLD, AddDataDialog, _groups,
)
from lumen.flowdash.catalog import hidden_reads
from lumen.flowdash.checks import check_query
from lumen.flowdash.connectors import (
    BIGQUERY, LOCATION, POSTGRES, S3, SECRET_ENV_VARS_ENV, SNOWFLAKE,
    Connector, ConnectorError, Field, connectors, masked, register_connector,
    resolved_values, stored_values,
)
from lumen.flowdash.project import PROJECT_FILE, load_project
from lumen.flowdash.uploads import (
    UPLOADS_KEY, Connection, UploadError, Uploads,
)
from lumen.sources.base import BaseSQLSource
from lumen.sources.duckdb import DuckDBSource
from lumen.tests.flowdash._helpers import Admin

PASSWORD = "hunter2-very-secret"


@pytest.fixture
def warehouse(monkeypatch, request):
    """A connector, like Snowflake's, whose source is a small DuckDB database, recording the values it is built with."""
    built = []

    def build(values):
        built.append(dict(values))
        if values.get("password") != PASSWORD:
            raise RuntimeError(f"Login failed for {values.get('user')} with password {values.get('password')}")
        db = DuckDBSource(uri=":memory:", tables={"orders": "SELECT 1 AS id, 30 AS amount"})
        request.addfinalizer(db.close)
        return db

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

    restored = Uploads(tmp_path / "uploads", {}, project=project, project_dir=tmp_path)
    restored.restore()
    assert "sales" in restored.sources and restored.connection_problem("sales") is None
    assert restored.sources["sales"].root == tmp_path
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
    dialog.pick(connector)
    return dialog


def test_the_dialog_shows_the_fields_of_the_source_type_picked(project):
    dialog = _dialog(project, "snowflake")
    shown = lambda: [w.label for w in dialog._form if w.visible]
    assert "Password" in shown() and "Private key (PEM)" not in shown()
    assert type(dialog._fields["snowflake"]["password"]).__name__ == "PasswordInput"
    dialog._fields["snowflake"]["auth"].value = "key_pair"
    assert "Private key (PEM)" in shown() and "Password" not in shown()
    assert "Private key passphrase (optional)" in shown()
    dialog.pick("location")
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


_SECRET_FIELDS = [("location", "location")] + [
    (name, f.name) for name, connector in connectors().items() for f in connector.fields if f.secret
]


def _logged(widget, caplog, value):
    """What Panel's debug log records when the browser sends ``value`` to ``widget``."""
    # Panel's logger does not propagate, so listen to it directly.
    caplog.set_level(logging.DEBUG, logger=widget._logger.name)
    widget._logger.addHandler(caplog.handler)
    try:
        widget._process_events({"value_input": value})
        widget._process_events({"value": value})
    finally:
        widget._logger.removeHandler(caplog.handler)
    return caplog.text


@pytest.mark.parametrize(("connector", "field"), _SECRET_FIELDS, ids=lambda v: v)
def test_the_dialog_keeps_secret_fields_out_of_the_debug_log(project, caplog, connector, field):
    dialog = _dialog(project, connector)
    logged = _logged(dialog._fields[connector][field], caplog, "postgresql://ana:hunter2-typed@db/fleet")
    assert "received events" in logged and "hunter2-typed" not in logged
    assert dialog._fields[connector][field].value == "postgresql://ana:hunter2-typed@db/fleet"


def test_the_dialog_still_logs_fields_that_are_not_secret(project, caplog):
    dialog = _dialog(project, "snowflake")
    assert "acme-prod" in _logged(dialog._fields["snowflake"]["account"], caplog, "acme-prod")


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
    dialog.pick("nodriver")
    assert dialog._read.disabled and "no_such_driver" in dialog._alert.object and dialog._alert.visible


def _tile_names(dialog):
    return [
        [tile.css_classes[-1].removeprefix("flowdash-connector-tile-") for tile in group[1]]
        for group in dialog._tiles_grid
    ]


def test_connecting_shows_a_tile_per_connector_grouped(project):
    dialog = AddDataDialog(project.context[UPLOADS_KEY], Admin())
    dialog.open("connect")
    assert dialog.picking and dialog._tiles_pane.visible and not dialog._form_pane.visible
    headings = [group[0].object for group in dialog._tiles_grid]
    expected = _groups(connectors().values())
    assert headings == list(expected)
    assert headings.index("Files and URLs") == 0
    assert _tile_names(dialog) == [[c.name for c in members] for members in expected.values()]
    assert {"snowflake", "bigquery"} <= set(_tile_names(dialog)[headings.index("Warehouses")])
    assert dialog._filter.visible == (len(connectors()) > TILE_FILTER_THRESHOLD) and dialog._submit.disabled


def _read_while_picking_back(project, monkeypatch, back):
    pending = []
    monkeypatch.setattr(nodes, "in_background", lambda work, done, pool=None: pending.append((work, done)))
    dialog = _dialog(project, "warehouse")
    for name, value in VALUES.items():
        dialog._fields["warehouse"][name].value = value
    dialog._refresh_preview()
    assert dialog._previewing.visible
    back(dialog)
    for work, done in pending:
        work()
        done()
    return dialog


@pytest.mark.parametrize("back", [
    lambda dialog: dialog.pick(None),
    lambda dialog: dialog.pick("location"),
    lambda dialog: dialog.pick("postgres"),
], ids=["tiles", "form", "other-tile"])
def test_a_read_finishing_after_the_connector_changed_is_dropped(project, secret_key, warehouse, monkeypatch, back):
    dialog = _read_while_picking_back(project, monkeypatch, back)
    uploads = project.context[UPLOADS_KEY]
    before = dict(uploads.sources)
    assert dialog._preview is None and dialog._source is None and not dialog._preview_pane.object
    assert dialog._submit.disabled and not dialog._previewing.visible
    assert dialog.submit() is None and uploads.sources == before


def test_adding_while_picking_a_connector_adds_nothing(project):
    dialog = AddDataDialog(project.context[UPLOADS_KEY], Admin())
    dialog.open("connect")
    uploads = project.context[UPLOADS_KEY]
    before = dict(uploads.sources)
    dialog._preview = object()
    with pytest.raises(UploadError, match="Pick a source"):
        dialog._add()
    assert dialog.submit() is None and uploads.sources == before


def test_the_tiles_follow_a_connector_registered_again_under_the_same_name(project, monkeypatch):
    monkeypatch.setattr(connectors_module, "_CONNECTORS", dict(connectors_module._CONNECTORS))
    dialog = AddDataDialog(project.context[UPLOADS_KEY], Admin())
    dialog.open("connect")
    register_connector(replace(connectors()["postgres"], label="Postgres, renamed"))
    dialog.pick(None)
    assert "Postgres, renamed" in dialog._tiles["postgres"].object.object


def test_picking_a_tile_shows_its_form_and_back_shows_the_tiles(project):
    dialog = AddDataDialog(project.context[UPLOADS_KEY], Admin())
    dialog.open("connect")
    dialog._tiles["postgres"].clicks += 1
    assert dialog.connector.name == "postgres" and dialog._form_pane.visible and not dialog._tiles_pane.visible
    assert "PostgreSQL" in dialog._heading.object and "<svg" in dialog._heading.object
    assert "Host" in [w.label for w in dialog._form]
    dialog._back.param.trigger("clicks")
    assert dialog.picking and dialog._tiles_pane.visible and not dialog._form_pane.visible


@pytest.mark.parametrize("name", ["snowflake", "bigquery", "postgres"])
def test_a_connector_tile_shows_its_vendored_logo(name):
    from lumen.flowdash.add_data import LOGOS, connector_logo

    connector = connectors()[name]
    assert (LOGOS / connector.icon).is_file()
    svg = connector_logo(connector)
    assert svg.startswith('<svg aria-hidden="true"') and "<title>" not in svg and "<path" in svg


EXPECTED_TILES = {
    "Files and URLs": {"location"},
    "Warehouses": {"snowflake", "bigquery", "databricks", "synapse", "redshift", "clickhouse", "trino", "motherduck"},
    "Databases": {"postgres", "mysql", "sqlserver", "azure_sql"},
    "Lakes and object storage": {"s3", "azure_storage", "gcs"},
    "Semantic layers": {"dbt"},
}


def test_every_connector_on_branch_2_0_is_a_tile_in_its_group_with_a_search_field(project):
    from lumen.flowdash.add_data import BRAND_COLOURS, connector_logo

    dialog = AddDataDialog(project.context[UPLOADS_KEY], Admin())
    dialog.open("connect")
    tiles = dict(zip([group[0].object for group in dialog._tiles_grid], _tile_names(dialog), strict=True))
    for group, names in EXPECTED_TILES.items():
        assert names <= set(tiles[group])
        for name in names:
            connector = connectors()[name]
            assert connector_logo(connector).startswith("<svg") and connector.icon in {"", *BRAND_COLOURS}
    assert dialog._filter.visible and "Snowflake or BigQuery" not in dialog._limits.object
    assert "semantic layer" in dialog._limits.object


@pytest.mark.parametrize(("icon", "on"), [("postgresql.svg", "#FFFFFF"), ("clickhouse.svg", "#000000"),
                                          ("googlecloudstorage.svg", "#000000"), ("mysql.svg", "#FFFFFF")])
def test_a_vendored_logo_sits_on_its_brand_colour_with_the_mark_that_contrasts_more(icon, on):
    from lumen.flowdash.add_data import BRAND_COLOURS, logo_chip

    connector = Connector("x", "X", (), build=lambda v: None, describe=lambda v: "", icon=icon)
    assert f'style="--brand: {BRAND_COLOURS[icon]}; --on-brand: {on}"' in logo_chip(connector)


def test_every_vendored_logo_has_a_brand_colour():
    from lumen.flowdash.add_data import BRAND_COLOURS, LOGOS

    assert {path.name for path in LOGOS.glob("*.svg")} == set(BRAND_COLOURS)


def test_a_glyph_sits_on_a_neutral_chip():
    from lumen.flowdash.add_data import logo_chip

    connector = Connector("x", "X", (), build=lambda v: None, describe=lambda v: "", icon="missing.svg")
    assert logo_chip(connector).startswith('<span class="logo"><svg')


@pytest.mark.parametrize("icon", ["", "missing.svg", "../connectors.py", "snowflake.png", "/etc/passwd"])
def test_a_connector_without_a_vendored_logo_gets_its_group_glyph(icon):
    from lumen.flowdash.add_data import connector_logo

    connector = Connector("x", "X", (), build=lambda v: None, describe=lambda v: "", group="Warehouses", icon=icon)
    assert connector_logo(connector).startswith('<svg aria-hidden="true" focusable="false" viewBox="0 0 24 24"')


def test_a_tile_whose_driver_is_missing_stays_and_says_what_to_install(project, monkeypatch):
    from lumen.flowdash.add_data import tile_html

    monkeypatch.setattr(connectors_module, "_CONNECTORS", dict(connectors_module._CONNECTORS))
    register_connector(Connector("nodriver", "No driver", (Field("x", "X"),), build=lambda v: None,
                                 describe=lambda v: "", requires=("no_such_driver",), extra="nodriver"))
    html = tile_html(connectors()["nodriver"])
    assert 'class="tile muted"' in html and "Needs lumen[nodriver]" in html
    assert "pip install &#x27;lumen[nodriver]&#x27;" in html
    assert 'class="tile"' in tile_html(connectors()["location"]) and "Needs" not in tile_html(connectors()["location"])
    dialog = AddDataDialog(project.context[UPLOADS_KEY], Admin())
    dialog.open("connect")
    assert _tile_names(dialog)[-1] == ["nodriver"] and dialog._tile_groups["Other"].visible
    assert dialog._tiles["nodriver"].sx["border"] == "1px dashed" and dialog._tiles["location"].sx["border"] == "1px solid"
    dialog._tiles["nodriver"].clicks += 1
    assert dialog._read.disabled and "no_such_driver" in dialog._alert.object and dialog._alert.visible
    assert 'class="heading muted"' in dialog._heading.object


def test_many_connectors_get_a_search_field(project, monkeypatch):
    monkeypatch.setattr(connectors_module, "_CONNECTORS", dict(connectors_module._CONNECTORS))
    for n in range(10):
        register_connector(Connector(f"db{n}", f"Database {n}", (), build=lambda v: None, describe=lambda v: "",
                                     group="Databases"))
    dialog = AddDataDialog(project.context[UPLOADS_KEY], Admin())
    dialog.open("connect")
    assert dialog._filter.visible
    dialog._filter._process_events({"value_input": "snow"})
    assert [name for name, tile in dialog._tiles.items() if tile.visible] == ["snowflake"]
    assert [group for group, column in dialog._tile_groups.items() if column.visible] == ["Warehouses"]
    dialog._filter._process_events({"value_input": "databases"})
    assert dialog._tile_groups["Databases"].visible and not dialog._tile_groups["Warehouses"].visible


def test_reopening_fills_the_connector_fields_in_again(project):
    dialog = AddDataDialog(project.context[UPLOADS_KEY], Admin())
    dialog.open("connect", name="sales", connector="snowflake", values={"account": "acme", "auth": "key_pair"})
    assert dialog.connector.name == "snowflake" and dialog._ref.value == "sales"
    assert dialog.values()["account"] == "acme" and dialog.values()["private_key"] == ""
    assert dialog._fields["snowflake"]["private_key"].visible
    dialog.open("connect", location="plant.db")
    assert dialog.connector.name == "location" and dialog._location.value == "plant.db"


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


# ---------------------------------------------------------------------------
# PostgreSQL and S3


@pytest.fixture
def sqlalchemy_source(monkeypatch, request):
    """The URLs and parameters PostgreSQL builds its SQLAlchemySource with, given a psycopg2 driver."""
    built = []

    def source(url, **params):
        built.append({"url": url, **params})
        db = DuckDBSource(uri=":memory:", tables={"orders": "SELECT 1 AS id"})
        request.addfinalizer(db.close)
        return db

    real = connectors_module._importable
    monkeypatch.setattr(connectors_module, "_importable", lambda *m: "psycopg2" in m or real(*m))
    monkeypatch.setattr("lumen.sources.sqlalchemy.SQLAlchemySource", source)
    return built


def test_postgres_builds_its_url_from_its_fields(sqlalchemy_source):
    pytest.importorskip("sqlalchemy")
    values = {"host": "db.example.com", "port": "6543", "database": "sales", "user": "lumen", "password": "p@ss/word"}
    POSTGRES.build({**values, "sslmode": "require", "schema": "mart", "tables": "orders, customers"})
    assert sqlalchemy_source[-1] == {
        "url": "postgresql+psycopg2://lumen:p%40ss%2Fword@db.example.com:6543/sales?sslmode=require",
        "schema": "mart", "tables": ["orders", "customers"],
    }
    POSTGRES.build({k: v for k, v in values.items() if k not in ("port", "password")})
    assert sqlalchemy_source[-1] == {"url": "postgresql+psycopg2://lumen@db.example.com:5432/sales"}
    with pytest.raises(ConnectorError, match="port is not a number"):
        POSTGRES.build({**values, "port": "x"})
    assert POSTGRES.describe(values) == "postgresql://lumen@db.example.com:6543/sales"
    assert POSTGRES.problems({"host": "h", "database": "d", "user": "u"}) == []


def test_postgres_names_either_driver_when_neither_is_installed(monkeypatch):
    monkeypatch.setattr(connectors_module, "_importable", lambda *modules: False)
    assert POSTGRES.missing() == (
        "Connecting PostgreSQL needs sqlalchemy, psycopg2 or psycopg, which this server does not have."
    )


@pytest.fixture
def offline_s3(monkeypatch):
    """
    S3 sources whose initializers run for real, without the views that would
    read the bucket. The table SQL is only parsed, not bound. ``INSTALL httpfs``
    still downloads the extension when DuckDB has not cached it.
    """
    from types import SimpleNamespace

    duckdb = pytest.importorskip("duckdb")
    duckdb_sources = pytest.importorskip("lumen.sources.duckdb")
    source = duckdb_sources.DuckDBSource

    def build(*, tables, **kwargs):
        for sql in tables.values():
            duckdb.extract_statements(sql)
        source(tables={}, **kwargs).close()
        return SimpleNamespace(tables=tables, **kwargs)

    monkeypatch.setattr(duckdb_sources, "DuckDBSource", build)


def test_s3_reads_each_file_as_a_table_with_its_key_as_a_duckdb_secret(offline_s3):
    source = S3.build({
        "paths": "s3://bucket/sales/orders.parquet\ns3://bucket/raw/customers-*.csv",
        "region": "eu-central-1", "access_key_id": "AKIA123", "secret_access_key": "it's-secret",
        "endpoint": "http://minio.local:9000",
    })
    assert source.tables == {
        "orders": "SELECT * FROM read_parquet('s3://bucket/sales/orders.parquet')",
        "customers": "SELECT * FROM read_csv_auto('s3://bucket/raw/customers-*.csv')",
    }
    assert source.initializers[-1] == (
        "CREATE OR REPLACE SECRET (TYPE s3, KEY_ID 'AKIA123', SECRET 'it''s-secret', REGION 'eu-central-1', "
        "ENDPOINT 'minio.local:9000', URL_STYLE 'path', USE_SSL false);"
    )
    assert S3.describe({"paths": "s3://a/x.parquet s3://a/y.parquet"}) == "s3://a/x.parquet and 1 more"
    with pytest.raises(ConnectorError, match="Parquet or CSV"):
        S3.build({"paths": "s3://bucket/data.json"})


def test_s3_files_of_one_name_are_numbered_in_turn(offline_s3):
    source = S3.build({"paths": "s3://a/orders.parquet s3://b/orders.parquet s3://c/orders.parquet"})
    assert list(source.tables) == ["orders", "orders_2", "orders_3"]


def test_s3_wants_the_access_key_id_and_its_secret_together():
    together = ["Access key ID and Secret access key go together: give both or neither."]
    assert S3.problems({"paths": "s3://a/x.parquet", "access_key_id": "AKIA123"}) == together
    assert S3.problems({"paths": "s3://a/x.parquet", "secret_access_key": "s"}) == together
    assert S3.problems({"paths": "s3://a/x.parquet"}) == []


def test_postgres_and_s3_name_their_secret_and_location_fields():
    assert [f.name for f in POSTGRES.fields if f.secret] == ["password"]
    assert [f.name for f in S3.fields if f.secret] == ["secret_access_key"]
    assert POSTGRES.location_fields == ("host", "port", "database", "sslmode")
    assert (POSTGRES.hosts, S3.hosts) == (("host",), ("endpoint",))
    assert (S3.location_fields, SNOWFLAKE.location_fields, BIGQUERY.location_fields) == (
        ("endpoint",), ("account",), ("project_id",)
    )


# ---------------------------------------------------------------------------
# Editing a connected source


def test_a_source_put_in_the_place_of_another_keeps_its_record_and_gets_the_new_secret(project, secret_key, warehouse):
    uploads = project.context[UPLOADS_KEY]
    before = uploads.connect(name="sales", app=Admin(), connector="warehouse", values=VALUES)
    after = uploads.connect(
        name="sales", app=Admin(), connector="warehouse", values={**VALUES, "user": "LUMEN2"}, replaces="sales",
    )
    assert (after.ref, after.id, after.added_by, after.added_at) == ("sales", before.id, "ana", before.added_at)
    assert after.secret != before.secret and after.options["user"] == "LUMEN2"
    assert [c.ref for c in uploads.connections()] == ["sales"]
    with pytest.raises(UploadError, match="no connected source 'gone'"):
        uploads.connect(name="x", app=Admin(), connector="warehouse", values=VALUES, replaces="gone")


def test_a_source_put_in_the_place_of_another_without_a_name_keeps_its_name(project, secret_key, warehouse):
    uploads = project.context[UPLOADS_KEY]
    before = uploads.connect(app=Admin(), connector="warehouse", values=VALUES)
    assert before.ref == "analytics"
    after = uploads.connect(app=Admin(), connector="warehouse", values={**VALUES, "user": "LUMEN2"}, replaces="analytics")
    assert (after.ref, after.id) == ("analytics", before.id)
    assert uploads.sources["analytics"].name == "analytics"
    assert [c.ref for c in uploads.connections()] == ["analytics"] and "analytics_2" not in uploads.sources
    # A new connection under the same name still gets a name of its own.
    assert uploads.connect(app=Admin(), connector="warehouse", values=VALUES).ref == "analytics_2"


def test_a_renamed_source_keeps_its_catalog_settings_and_descriptions(project, secret_key, warehouse):
    from lumen.flowdash.catalog import raw_section

    uploads = project.context[UPLOADS_KEY]
    uploads.connect(name="sales", app=Admin(), connector="warehouse", values=VALUES, assistant=False)
    uploads.descriptions.save("sales", "orders", "One row per order", {}, check_admin=False)
    assert "sales" in raw_section(project)
    uploads.connect(name="revenue", app=Admin(), connector="warehouse", values=VALUES, replaces="sales")
    assert "sales" not in raw_section(project) and "revenue" in raw_section(project)
    assert uploads.descriptions.get("revenue", "orders").description == "One row per order"
    assert uploads.descriptions.get("sales", "orders") is None


# ---------------------------------------------------------------------------
# The tables a connected source listed


def test_the_tables_listed_are_kept_and_a_failure_with_its_secret_redacted(project, warehouse, monkeypatch):
    uploads = project.context[UPLOADS_KEY]
    monkeypatch.setattr(Uploads, "_list_in_background", lambda self, refs: None)
    uploads.connect(name="sales", app=Admin(), connector="warehouse", values=VALUES)
    assert uploads.listing("sales") is None
    assert uploads.list_tables("sales").tables == ("orders",)
    assert uploads.listing("sales").tables == ("orders",) and uploads.listing("sales").error is None

    def fail(source):
        raise RuntimeError(f"could not reach postgresql://lumen:{PASSWORD}@db/sales")

    monkeypatch.setattr("lumen.flowdash.nodes.listed_tables", fail)
    listing = uploads.list_tables("sales")
    assert listing.tables == () and listing.error.startswith("Could not read it") and PASSWORD not in listing.error
    assert uploads.listing("sales") == listing
    assert uploads.list_tables("gone") is None
    uploads.disconnect("sales", app=Admin())
    assert uploads.listing("sales") is None


def test_a_restored_source_lists_its_tables_in_a_thread(project, tmp_path, warehouse):
    import time

    uploads = project.context[UPLOADS_KEY]
    uploads.connect(name="sales", app=Admin(), connector="warehouse", values=VALUES, tables=["orders"])
    assert uploads.listing("sales").tables == ("orders",)
    restored = Uploads(tmp_path / "uploads", {}, project=project)
    restored.restore()
    deadline = time.monotonic() + 10
    while restored.listing("sales") is None and time.monotonic() < deadline:
        time.sleep(0.05)
    assert restored.listing("sales").tables == ("orders",)


def _enter(widget, typed=None):
    """Press Enter in ``widget`` the way its browser model does: Enter first, then the text typed is committed."""
    from panel.util import edit_readonly

    if typed is not None:
        with edit_readonly(widget):
            widget.value_input = typed
    widget.param.trigger("enter_pressed")


@pytest.mark.parametrize("revisit", [False, True], ids=["first", "after-switching-back"])
def test_enter_in_a_connector_field_connects_once_read(project, secret_key, warehouse, revisit):
    dialog = _dialog(project, "warehouse")
    if revisit:
        dialog.pick(None)
        dialog.pick("warehouse")
    fields = dialog._fields["warehouse"]
    for name, value in VALUES.items():
        fields[name].value = value
    clicks = dialog._submit.clicks
    _enter(fields["account"])
    assert dialog._submit.clicks == clicks, "Enter before a read adds nothing"
    dialog._refresh_preview()
    assert not dialog._submit.disabled
    for name in ("account", "user", "password"):
        _enter(fields[name])
    assert dialog._submit.clicks == clicks + 3


@pytest.mark.parametrize("revisit", [False, True], ids=["first", "after-switching-back"])
def test_enter_in_the_location_connects_once_read(project, tmp_path, revisit):
    data = tmp_path / "plant.csv"
    data.write_text("x\n1\n")
    dialog = _dialog(project, "location")
    if revisit:
        dialog.pick(None)
        dialog.pick("location")
    dialog._location.value = str(data)
    dialog._refresh_preview()
    assert not dialog._submit.disabled, dialog._alert.object
    clicks = dialog._submit.clicks
    _enter(dialog._location)
    assert dialog._submit.clicks == clicks + 1
