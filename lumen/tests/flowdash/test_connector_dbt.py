"""
The dbt Semantic Layer connector of the Add data dialog: checking the
token and environment with one call, and writing the ``metrics: dbt:``
entry the loader in ``lumen.flowdash.dbt_metrics`` reads.
"""
from pathlib import Path

import pytest

pytest.importorskip("duckdb")

from lumen.flowdash import SOURCES_KEY, connectors as connectors_module
from lumen.flowdash.add_data import AddDataDialog
from lumen.flowdash.connectors import (
    DBT, Configured, ConnectorError, connectors,
)
from lumen.flowdash.data import metric_statuses
from lumen.flowdash.dbt_metrics import check_connection, clear_dbt_cache
from lumen.flowdash.metrics import METRICS_KEY, ProjectMetrics
from lumen.flowdash.metrics_edit import raw_section
from lumen.flowdash.project import PROJECT_FILE, load_project
from lumen.flowdash.uploads import UPLOADS_KEY, UploadError, Uploads
from lumen.sources.base import Source
from lumen.sources.duckdb import DuckDBSource
from lumen.tests.flowdash._helpers import Admin

from .dbt_fakes import FakeSemanticLayer, measure, metric

TOKEN = "dbtc_very-secret-service-token"


def _layer() -> FakeSemanticLayer:
    return FakeSemanticLayer(
        [
            metric("revenue", measures=[measure("amount", "SUM", "amount")], description="Revenue"),
            metric("order_count", measures=[measure("orders", "COUNT", "1")]),
        ],
        {
            "revenue": "SELECT SUM(amount) AS revenue FROM orders",
            "order_count": "SELECT COUNT(*) AS order_count FROM orders",
        },
    )


@pytest.fixture
def dbt_client(monkeypatch):
    """The dbt clients made, as ``(environment_id, host, token, client)``, each a fake answering like dbt."""
    from lumen.flowdash import dbt_metrics

    made = []

    def client(environment_id, host, token):
        layer = _layer()
        made.append((environment_id, host, token, layer))
        return layer

    monkeypatch.setattr(dbt_metrics, "_client", client)
    # dbt-sl-sdk does not install on every Python the tests run on; the fake stands in for it.
    monkeypatch.setattr(connectors_module, "_importable", lambda *modules: True)
    clear_dbt_cache()
    yield made
    clear_dbt_cache()


class _Api(Source):
    """A source that is not SQL, which dbt's compiled SQL cannot run on."""

    source_type = "test_api"

    def get_tables(self):
        return ["items"]


@pytest.fixture
def project(tmp_path, request):
    orders = DuckDBSource(
        uri=":memory:", name="orders",
        tables={"orders": "SELECT * FROM (VALUES ('North', 120), ('South', 50)) AS t(region, amount)"},
    )
    request.addfinalizer(orders.close)
    sources = {"orders": orders, "api": _Api(name="api")}
    path = tmp_path / PROJECT_FILE
    path.write_text("uploads:\n  enabled: true\n")
    project = load_project(path, {SOURCES_KEY: sources})
    project.context[UPLOADS_KEY] = Uploads(tmp_path / "uploads", sources, project=project)
    return project


VALUES = {"environment_id": "12345", "auth_token": TOKEN, "source": "orders"}


def test_dbt_is_a_semantic_layer_tile_with_a_vendored_logo():
    assert connectors()["dbt"] is DBT
    assert DBT.group == "Semantic layers" and DBT.configure is not None
    assert (Path(connectors_module.__file__).parent / "static" / "connectors" / DBT.icon).is_file()
    assert {f.name for f in DBT.fields if f.secret} == {"auth_token"}
    assert [f.name for f in DBT.fields if f.sources] == ["source"]
    assert DBT.problems({}) == [
        "Environment ID is required.", "Service token is required.", "Runs on the source is required.",
    ]
    assert TOKEN not in DBT.describe(VALUES) and DBT.describe(VALUES) == "dbt://semantic-layer.cloud.getdbt.com/12345"


def test_checking_lists_the_metrics_with_one_call(dbt_client):
    checked = check_connection({**VALUES, "host": "https://emea.semantic-layer.getdbt.com/"})
    assert checked.names == ("revenue", "order_count")
    assert "orders" in checked.summary
    ((environment_id, host, token, layer),) = dbt_client
    assert (environment_id, host, token) == (12345, "emea.semantic-layer.getdbt.com", TOKEN)
    assert layer.metric_calls == 1 and layer.compile_calls == []


def test_checking_keeps_the_metrics_allowed_and_refuses_one_dbt_does_not_have(dbt_client):
    assert check_connection({**VALUES, "metrics": "order_count"}).names == ("order_count",)
    with pytest.raises(ConnectorError, match=r"no metric margin in this environment\. It has revenue, order_count"):
        check_connection({**VALUES, "metrics": "revenue, margin"})


@pytest.mark.parametrize(("values", "message"), [
    ({"environment_id": "abc"}, "The environment ID is a number"),
    ({"environment_id": "0"}, "The environment ID is a number"),
    ({"host": "dbt.example.com"}, "is not a dbt Cloud host"),
    ({"host": "https://semantic-layer.cloud.getdbt.com/api?x=1"}, "is not a host or an http"),
    ({"metrics": "revenue; DROP"}, "is not a metric name"),
])
def test_checking_refuses_values_before_asking_dbt(dbt_client, values, message):
    with pytest.raises(ConnectorError, match=message):
        check_connection({**VALUES, **values})
    assert dbt_client == []


def test_a_refused_token_never_shows_in_the_error(monkeypatch):
    from lumen.flowdash import dbt_metrics

    class Refusing(FakeSemanticLayer):
        async def metrics(self):
            raise RuntimeError(f"401 Unauthorized: invalid token {TOKEN}")

    monkeypatch.setattr(dbt_metrics, "_client", lambda *args: Refusing([]))
    with pytest.raises(ConnectorError) as info:
        check_connection(VALUES)
    assert "401 Unauthorized" in str(info.value) and TOKEN not in str(info.value)


def test_reading_runs_only_for_an_admin_on_a_sql_source(project, dbt_client):
    uploads = project.context[UPLOADS_KEY]
    assert uploads.sql_sources() == ["orders"]
    with pytest.raises(UploadError, match="Only admins"):
        uploads.read_configured("dbt", VALUES, app=Admin(admin=False))
    for source in ("api", "nowhere"):
        with pytest.raises(UploadError, match=f"no SQL source '{source}'"):
            uploads.read_configured("dbt", {**VALUES, "source": source}, app=Admin())
        with pytest.raises(UploadError, match=f"no SQL source '{source}'"):
            uploads.configure("dbt", {**VALUES, "source": source}, app=Admin(), checked=Configured("", (), ""))
    with pytest.raises(UploadError, match="Only admins"):
        uploads.configure("dbt", VALUES, app=Admin(admin=False), checked=Configured("", (), ""))
    assert dbt_client == [] and "dbt" not in raw_section(project)
    assert uploads.read_configured("dbt", VALUES, app=Admin()).names == ("revenue", "order_count")


def test_adding_writes_the_entry_the_loader_reads_with_the_token_encrypted(project, dbt_client, secret_key):
    uploads = project.context[UPLOADS_KEY]
    checked = uploads.configure("dbt", {**VALUES, "metrics": "revenue"}, app=Admin())
    assert checked.names == ("revenue",)
    text = Path(project.path).read_text()
    assert TOKEN not in text
    entry = raw_section(project)["dbt"]
    assert entry["source"] == "orders" and entry["environment_id"] == 12345 and entry["metrics"] == ["revenue"]
    assert set(entry["auth_token"]) == {"encrypted", "key_id"} and "host" not in entry
    # The loader signs in with the token decrypted again.
    reloaded = load_project(project.path, project.context)
    assert reloaded.get("metrics").dbt_config.environment_id == 12345
    assert dbt_client[-1][2] == TOKEN


def test_a_token_written_as_a_reference_is_read_for_the_check_and_kept_as_written(project, dbt_client, monkeypatch):
    monkeypatch.setenv("FLOWDASH_CONNECTOR_DBT_TOKEN", TOKEN)
    uploads = project.context[UPLOADS_KEY]
    uploads.configure("dbt", {**VALUES, "auth_token": "${FLOWDASH_CONNECTOR_DBT_TOKEN}"}, app=Admin())
    assert dbt_client[0][2] == TOKEN
    assert raw_section(project)["dbt"]["auth_token"] == "${FLOWDASH_CONNECTOR_DBT_TOKEN}"
    with pytest.raises(UploadError, match="is not read"):
        uploads.configure("dbt", {**VALUES, "auth_token": "${AWS_SECRET_ACCESS_KEY}"}, app=Admin())


def test_adding_again_replaces_the_entry_and_keeps_its_table_map_for_the_same_source(project, dbt_client, monkeypatch):
    monkeypatch.setenv("FLOWDASH_CONNECTOR_DBT_TOKEN", TOKEN)
    Path(project.path).write_text(
        "uploads:\n  enabled: true\nmetrics:\n  dbt:\n    source: orders\n    environment_id: 1\n"
        "    tables:\n      revenue: orders\n  local_count:\n    source: orders\n    table: orders\n"
        "    measures:\n      local_count: COUNT(*)\n"
    )
    project = load_project(project.path, project.context)
    project.context[UPLOADS_KEY].project = project
    values = {**VALUES, "auth_token": "${FLOWDASH_CONNECTOR_DBT_TOKEN}"}
    project.context[UPLOADS_KEY].configure("dbt", values, app=Admin())
    section = raw_section(project)
    assert list(section) == ["dbt", "local_count"]
    assert section["dbt"]["environment_id"] == 12345 and section["dbt"]["tables"] == {"revenue": "orders"}


def test_the_data_view_lists_the_inherited_metrics_once_added(project, dbt_client, monkeypatch):
    monkeypatch.setenv("FLOWDASH_CONNECTOR_DBT_TOKEN", TOKEN)
    project.context[METRICS_KEY] = ProjectMetrics(project)
    project.context[UPLOADS_KEY].configure(
        "dbt", {**VALUES, "auth_token": "${FLOWDASH_CONNECTOR_DBT_TOKEN}"}, app=Admin(),
    )
    statuses, problems = metric_statuses(project)
    by_name = {s.name: s for s in statuses}
    assert {"revenue", "order_count"} <= set(by_name) and problems == []
    assert by_name["revenue"].origin == "dbt"


def test_without_encryption_a_token_written_out_is_refused(project, dbt_client, monkeypatch):
    monkeypatch.setattr("panel_flowdash.secret_store.encryption_available", lambda: False)
    with pytest.raises(UploadError, match="FLOWDASH_CONNECTOR_DBT_TOKEN"):
        project.context[UPLOADS_KEY].configure("dbt", VALUES, app=Admin())
    assert "dbt" not in raw_section(project)


# ---------------------------------------------------------------------------
# The dialog


def _dbt_dialog(project, **kwargs):
    dialog = AddDataDialog(project.context[UPLOADS_KEY], Admin(), **kwargs)
    dialog.open("connect", connector="dbt")
    return dialog


def test_the_dialog_offers_the_sql_sources_and_hides_what_only_a_source_has(project, dbt_client):
    dialog = _dbt_dialog(project)
    fields = dialog._fields["dbt"]
    assert fields["source"].options == ["orders"] and fields["source"].value == "orders"
    assert fields["auth_token"].__class__.__name__ == "PasswordInput"
    assert not dialog._ref.visible and not dialog._assistant_row.visible
    dialog._connector.value = "location"
    assert dialog._ref.visible and dialog._assistant_row.visible


def test_the_dialog_previews_the_metrics_and_adds_them(project, dbt_client, secret_key):
    added = []
    dialog = _dbt_dialog(project, on_added=added.append)
    dialog._fields["dbt"]["environment_id"].value = "12345"
    dialog._fields["dbt"]["auth_token"].value = TOKEN
    dialog._refresh_preview()
    assert isinstance(dialog._preview, Configured) and not dialog._submit.disabled
    assert "<code>revenue</code>" in dialog._preview_pane.object and "metrics section" in dialog._note.object
    result = dialog.submit()
    assert isinstance(result, Configured) and added == [result]
    # One check, reused by Add; writing the entry then has the loader fetch and compile the metrics.
    checks = [layer for *_, layer in dbt_client if not layer.compile_calls]
    assert len(checks) == 1 and len(dbt_client) == 2
    assert raw_section(project)["dbt"]["environment_id"] == 12345
    # Closing forgot the token typed.
    assert dialog._fields["dbt"]["auth_token"].value == ""


def test_the_dialog_checks_again_when_a_field_changed_after_the_preview(project, dbt_client, secret_key):
    dialog = _dbt_dialog(project)
    dialog._fields["dbt"]["environment_id"].value = "12345"
    dialog._fields["dbt"]["auth_token"].value = TOKEN
    dialog._refresh_preview()
    dialog._fields["dbt"]["environment_id"].value = "777"
    dialog.submit()
    # Checked for the preview and again for the changed field, then fetched by the loader.
    assert [made[0] for made in dbt_client] == [12345, 777, 777]
    assert dbt_client[2][3].compile_calls and not dbt_client[1][3].compile_calls
    assert raw_section(project)["dbt"]["environment_id"] == 777


def test_reopening_on_dbt_keeps_a_source_that_is_still_served(project, dbt_client):
    dialog = _dbt_dialog(project)
    dialog.open("connect", connector="dbt", values={"environment_id": "1", "source": "gone"})
    assert dialog._fields["dbt"]["source"].value == "orders"
    assert dialog._fields["dbt"]["environment_id"].value == "1"


def test_the_dialog_shows_why_dbt_refused(project, dbt_client):
    dialog = _dbt_dialog(project)
    dialog._fields["dbt"]["environment_id"].value = "12345"
    dialog._fields["dbt"]["auth_token"].value = TOKEN
    dialog._fields["dbt"]["metrics"].value = "margin"
    dialog._refresh_preview()
    assert dialog._preview is None and dialog._alert.visible
    assert "no metric margin" in dialog._alert.object
