"""
Explicit schema/metadata refresh, TableStatsStore column stats in the table
drawer, admin-only LLM enrichment with review/edit, and persistence across
restarts (Data view item 1).
"""

from __future__ import annotations

import json
import time

from pathlib import Path

import pytest

pytest.importorskip("duckdb")

from panel_flowdash.admin import using_app
from panel_flowdash.auth import AuthConfig, Identity
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from lumen.agent.data import _METASET, metaset
from lumen.config import SOURCE_TABLE_SEPARATOR
from lumen.data.sharing import sharing
from lumen.data.stats import (
    TableStats, TableStatsStore, get_stats_store, set_stats_store,
)
from lumen.flowdash import DESCRIPTIONS_KEY, SOURCES_KEY
from lumen.flowdash.app import build_routes
from lumen.flowdash.catalog import ColumnInfo, table_detail
from lumen.flowdash.catalog_admin import CatalogSettings, _columns_html
from lumen.flowdash.data_section import DataPage
from lumen.flowdash.metadata import (
    DESCRIPTIONS_FILE, NO_MODEL, NOT_ADMIN_ENRICH, NOT_ADMIN_REFRESH,
    apply_descriptions, build_enrichment_prompt, configured_model,
    description_store, enrich_table, invalidate_source, invalidate_table,
    refresh_source, refresh_table,
)
from lumen.flowdash.nodes import _SCHEMAS_READ, _read_schemas
from lumen.flowdash.project import PROJECT_FILE
from lumen.flowdash.uploads import UPLOADS_KEY
from lumen.sources.duckdb import DuckDBSource
from lumen.tests.flowdash._helpers import (
    MetadataSession as Session, make_project,
)

TABLES = {
    "orders": (
        "SELECT * FROM (VALUES "
        "(1, 'paid', 30, '2026-01-01'), "
        "(2, 'paid', 20, '2026-01-02'), "
        "(3, 'open', NULL, '2026-01-03'), "
        "(4, 'open', 40, '2026-01-04')"
        ") AS t(order_id, status, amount, ordered_on)"
    ),
    "customers": "SELECT * FROM (VALUES (1, 'Ada'), (2, 'Bo')) AS t(customer_id, name)",
}


def _fake_model(description: str = "Customer orders with payment status and amount.", columns: dict[str, str] | None = None):
    """A deterministic offline pydantic-ai FunctionModel returning a TableEnrichment tool call."""
    payload = {
        "description": description,
        "columns": columns
        if columns is not None
        else {
            "order_id": "Unique identifier for each order",
            "status": "Order payment status (paid or open)",
            "amount": "Order total in USD",
            "ordered_on": "ISO date when the order was placed",
            "nonexistent_col": "Should be filtered out",
        },
    }

    def respond(messages, info: AgentInfo) -> ModelResponse:
        tool = info.output_tools[0]
        return ModelResponse(parts=[ToolCallPart(tool_name=tool.name, args=payload)])

    return FunctionModel(respond)


@pytest.fixture(autouse=True)
def isolated_stats_store(tmp_path):
    """Keep TableStatsStore isolated per test so disk caches never leak across tests."""
    store = TableStatsStore(cache_dir=tmp_path / "stats_cache")
    set_stats_store(store)
    yield store
    set_stats_store(None)


@pytest.fixture
def source():
    source = DuckDBSource(uri=":memory:", tables=dict(TABLES), name="shop")
    yield source
    source.close()


@pytest.fixture
def project(tmp_path, source):
    project = make_project(tmp_path, "general:\n  admins: [ana]\n", source)
    project.context[DESCRIPTIONS_KEY] = project.context[UPLOADS_KEY].descriptions
    return project


@pytest.fixture
def disk_source(tmp_path):
    source = DuckDBSource(
        uri=str(tmp_path / "shop.db"), read_only=False, tables=dict(TABLES), cache_dir=str(tmp_path / "cache"),
    )
    yield source
    source.close()


@pytest.mark.parametrize("whole_source", [False, True])
def test_invalidation_removes_schema_and_metadata_from_disk(disk_source, tmp_path, whole_source):
    source = disk_source
    source.get_schema("orders")
    source.get_metadata("orders")
    assert len(list((tmp_path / "cache").glob("*.json"))) == 2

    if whole_source:
        invalidate_source(source)
    else:
        invalidate_table(source, "orders")

    assert not list((tmp_path / "cache").glob("*.json"))
    assert not source._schema_cache
    assert not source._metadata_cache


def test_disk_eviction_failure_does_not_stop_invalidation(disk_source, monkeypatch):
    source = disk_source
    _read_schemas(source, ["orders"])
    source.get_metadata("orders")
    metadata_path = source._schema_cache_path("metadata")
    assert metadata_path.is_file()
    unlink = Path.unlink

    def fail_metadata_unlink(path, **kwargs):
        if path == metadata_path:
            raise PermissionError("cannot remove metadata")
        return unlink(path, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", fail_metadata_unlink)
        invalidate_table(source, "orders")

    assert "orders" not in _SCHEMAS_READ.get(source, {})
    assert not source._get_schema_cache()
    assert not source._get_metadata_cache()


@pytest.mark.parametrize("error", [TypeError, ValueError])
def test_description_change_survives_cache_key_failure(disk_source, monkeypatch, error):
    source = disk_source
    source.get_metadata("orders")
    revision = source._metadata_revision

    def fail_hash():
        raise error("cannot hash source")

    monkeypatch.setattr(source, "_get_source_hash", fail_hash)
    apply_descriptions(source, "orders", "Orders by customer")
    assert source._metadata_revision == revision + 1
    assert source.get_metadata("orders")["description"] == "Orders by customer"


def test_apply_descriptions_removes_previous_metadata_file(disk_source):
    source = disk_source
    source.get_metadata("orders")
    old_path = source._schema_cache_path("metadata")
    assert old_path.is_file()

    apply_descriptions(source, "orders", "Orders by customer")

    assert not old_path.exists()
    assert source.get_metadata("orders")["description"] == "Orders by customer"


def test_refresh_table_invalidates_all_caches_and_reads_fresh_data(source):
    # Warm schema, metadata, overview schema and TableStatsStore caches.
    detail1 = table_detail(source, "orders")
    assert detail1.rows == 4
    _read_schemas(source, ["orders"])
    assert "orders" in _SCHEMAS_READ.get(source, {})
    assert get_stats_store().get(source, "orders") is not None

    # Mutate underlying table definition so row count and columns change.
    source.tables["orders"] = (
        "SELECT * FROM (VALUES (1, 'paid', 30, '2026-01-01', 'US'), (2, 'paid', 20, '2026-01-02', 'DE')) AS t(order_id, status, amount, ordered_on, country)"
    )

    # Passive read still sees stale cached schema/metadata.
    assert source.get_metadata("orders")["rows"] == 4

    # Explicit refresh invalidates all caches and returns the updated schema, metadata and stats.
    detail2 = refresh_table(source, "orders")
    assert detail2.rows == 2
    assert [c.name for c in detail2.columns] == ["order_id", "status", "amount", "ordered_on", "country"]
    assert detail2.stats is not None and detail2.stats.rows == 2
    assert "orders" not in _SCHEMAS_READ.get(source, {})


def test_refresh_source_invalidates_and_fetches_every_table(source):
    table_detail(source, "orders")
    table_detail(source, "customers")
    source.tables["invoices"] = "SELECT 1 AS invoice_id, 99.5 AS total"

    infos, error = refresh_source(source)
    assert error is None
    assert set(infos) == {"orders", "customers", "invoices"}
    assert infos["invoices"].rows == 1
    assert infos["invoices"].columns == ["invoice_id", "total"]
    assert get_stats_store().get(source, "invoices") is not None


def test_refresh_source_reads_and_profiles_a_capped_number_of_tables(source, monkeypatch):
    for i in range(4):
        source.tables[f"extra_{i}"] = f"SELECT {i} AS n"
    profiled = []
    store = get_stats_store()
    compute = store.compute
    monkeypatch.setattr(store, "compute", lambda src, table: profiled.append(table) or compute(src, table))

    infos, error = refresh_source(source, limit=3, profile=1)

    assert error is None
    assert len(infos) == 3
    assert profiled == [next(iter(infos))]


def _menu(view):
    return [item["action"] for item in view._drawer_menu.items] if view._drawer_menu.visible else []


def _refresh_buttons(page):
    return [o for o in page.__panel__().select() if "lumen-data-source-refresh" in getattr(o, "css_classes", [])]


def test_catalog_and_data_page_explicit_refresh_actions(project, source):
    session = Session(project, admin=True)
    page = DataPage(session, project, admin=True, navigate=lambda _url: None)
    assert len(_refresh_buttons(page)) == 1

    # Mutate table and click per-source refresh.
    source.tables["customers"] = "SELECT * FROM (VALUES (1, 'Ada'), (2, 'Bo'), (3, 'Cy')) AS t(customer_id, name)"
    page.refresh_source("shop")
    assert page.catalog._infos[("shop", "customers")].rows == 3
    assert any("Refreshed metadata for shop" in msg for _, msg in session.notified)

    # Open drawer and test per-table refresh.
    page.catalog.open_table("shop", "customers")
    assert page.catalog._detail is not None and page.catalog._detail.rows == 3
    source.tables["customers"] = "SELECT * FROM (VALUES (1, 'Ada')) AS t(customer_id, name)"
    page.catalog.refresh_selected()
    assert page.catalog._detail.rows == 1
    assert page.catalog._infos[("shop", "customers")].rows == 1
    assert any("Refreshed metadata for customers" in msg for _, msg in session.notified)


def test_viewers_cannot_refresh_metadata(project, source):
    viewer = Session(project, admin=False)
    page = DataPage(viewer, project, admin=False, navigate=lambda _url: None)
    assert _refresh_buttons(page) == []
    page.catalog.open_table("shop", "orders")
    assert not page.catalog._drawer_menu.visible

    table_detail(source, "orders")
    page.refresh_source("shop")
    page.catalog.refresh_table("shop", "orders")
    assert get_stats_store().get(source, "orders") is not None

    # An admin view whose session lost its admin rights is refused too.
    revoked = Session(project, admin=False)
    view = CatalogSettings(project, editable=True, app=revoked)
    view.refresh_source("shop")
    assert NOT_ADMIN_REFRESH in view._alert.object
    assert get_stats_store().get(source, "orders") is not None


def test_table_stats_store_invalidate_removes_memory_and_disk_entries(tmp_path, isolated_stats_store):
    db_file = tmp_path / "shop.duckdb"
    import duckdb

    conn = duckdb.connect(str(db_file))
    conn.execute("CREATE TABLE items AS SELECT 1 AS id, 'a' AS label")
    conn.close()
    src = DuckDBSource(uri=str(db_file), name="file_shop")
    stats = isolated_stats_store.compute(src, "items")
    assert stats.rows == 1
    assert isolated_stats_store.get(src, "items") is not None
    assert list((tmp_path / "stats_cache").glob("*.json"))

    isolated_stats_store.invalidate(src, "items")
    assert isolated_stats_store.get(src, "items") is None
    assert not list((tmp_path / "stats_cache").glob("*.json"))


def test_table_stats_store_invalidate_whole_source_names_its_disk_entries(tmp_path, isolated_stats_store):
    import duckdb

    db_file = tmp_path / "shop.duckdb"
    conn = duckdb.connect(str(db_file))
    conn.execute("CREATE TABLE items AS SELECT 1 AS id")
    conn.execute("CREATE TABLE tags AS SELECT 'a' AS label")
    conn.close()
    src = DuckDBSource(uri=str(db_file), name="file_shop")
    isolated_stats_store.compute(src, "items")
    isolated_stats_store.compute(src, "tags")
    assert len(list((tmp_path / "stats_cache").glob("*.json"))) == 2

    # A new store has the entries on disk only, as after a restart, and drops just the tables it is given.
    fresh = TableStatsStore(cache_dir=tmp_path / "stats_cache")
    fresh.invalidate(src, tables=["items"])
    assert len(list((tmp_path / "stats_cache").glob("*.json"))) == 1
    isolated_stats_store.invalidate(src)
    assert isolated_stats_store.get(src, "tags") is None
    assert not list((tmp_path / "stats_cache").glob("*.json"))


class _Drawer:
    """
    A drawer whose background work is queued and run step by step, with
    statistics the store computes only once `release` is set and the
    drawer does not wait for.
    """

    def __init__(self, project, monkeypatch):
        import threading

        self.store = store = get_stats_store()
        self.release = threading.Event()
        self.profiles = []
        original, within = store.profiler.profile, store.compute_within

        def profile(*args, **kwargs):
            self.profiles.append(args[1])
            assert self.release.wait(10)
            return original(*args, **kwargs)

        monkeypatch.setattr(store.profiler, "profile", profile)
        monkeypatch.setattr(store, "compute_within", lambda src, table, timeout: within(src, table, 0))
        self.view = CatalogSettings(project, editable=True, app=Session(project, admin=True))
        self.queued = []
        monkeypatch.setattr(self.view, "_schedule", lambda work, done: self.queued.append((work, done)))

    def run(self, index=0):
        work, done = self.queued.pop(index)
        work()
        done()

    def finish(self):
        """Let the statistics the opening waits for arrive, and draw them."""
        pending = self.view._detail.stats_pending
        self.release.set()
        pending.result(10)
        self.run(0)


def _bind_orders(source, high):
    source.tables = {**source.tables, "orders": TABLES["orders"] + " WHERE order_id <= ?"}
    source.table_params = {"orders": [high]}


def test_drawer_shows_stats_that_take_longer_than_it_waits(project, source, monkeypatch):
    drawer = _Drawer(project, monkeypatch)
    drawer.view.open_table("shop", "orders")
    drawer.run(0)
    assert drawer.view._detail.stats is None and drawer.view._detail.stats_pending is not None
    drawer.finish()
    assert drawer.view._detail.stats.rows == 4
    assert "<th>Nulls</th>" in drawer.view._columns.object


def test_drawer_shows_the_awaited_stats_without_computing_them_again(project, source, monkeypatch):
    # A bound query's statistics are not cached, so only the awaited result has them.
    _bind_orders(source, 3)
    drawer = _Drawer(project, monkeypatch)
    drawer.view.open_table("shop", "orders")
    drawer.run(0)
    drawer.finish()
    assert drawer.view._detail.stats.rows == 3
    assert drawer.profiles == ["orders"]


@pytest.mark.parametrize("change", ["rebind", "refresh"])
def test_drawer_drops_stats_of_a_query_that_changed_meanwhile(project, source, monkeypatch, change):
    if change == "rebind":
        _bind_orders(source, 4)
    drawer = _Drawer(project, monkeypatch)
    drawer.view.open_table("shop", "orders")
    drawer.run(0)
    if change == "rebind":
        source.table_params = {"orders": [2]}
    # Refreshed outside the drawer, after the statistics were started.
    invalidate_table(source, "orders")
    drawer.finish()
    assert drawer.view._detail.stats is None


@pytest.mark.parametrize("match, before, after", [
    ("1", [1], [1.0]),
    ("1", [1], [True]),
    ("0.0", [0.0], [-0.0]),
], ids=["int-float", "int-bool", "signed-zero"])
def test_drawer_drops_stats_when_rebound_to_python_equal_sql_distinct_value(
    project, source, monkeypatch, match, before, after,
):
    source.tables = {
        **source.tables,
        "orders": TABLES["orders"] + f" WHERE order_id <= CASE WHEN CAST(? AS VARCHAR) = '{match}' THEN 4 ELSE 2 END",
    }
    source.table_params = {"orders": before}
    drawer = _Drawer(project, monkeypatch)
    drawer.view.open_table("shop", "orders")
    drawer.run(0)
    assert drawer.view._detail.rows == 4 and drawer.view._detail.stats is None
    # Rebind to a Python-equal but SQL-distinct value and clear only the source
    # schema cache (no store invalidation).
    source.table_params = {"orders": after}
    source.clear_cache()
    drawer.finish()
    assert drawer.view._detail.stats is None


def test_drawer_revalidates_awaited_unbound_stats_after_table_replacement(tmp_path, monkeypatch):
    source = DuckDBSource(uri=":memory:", name="shop")
    source._connection.execute(f"CREATE TABLE orders AS {TABLES['orders']}")
    source.tables = {"orders": "SELECT * FROM orders"}
    project = make_project(tmp_path, "general:\n  admins: [ana]\n", source)
    project.context[DESCRIPTIONS_KEY] = project.context[UPLOADS_KEY].descriptions
    try:
        store = get_stats_store()
        real_compute_within = store.compute_within
        drawer = _Drawer(project, monkeypatch)
        drawer.view.open_table("shop", "orders")
        drawer.run(0)
        assert drawer.view._detail.rows == 4 and drawer.view._detail.stats is None
        pending = drawer.view._detail.stats_pending
        drawer.release.set()
        assert pending.result(10).rows == 4

        # Replace the physical table and clear only the schema cache (no store invalidation).
        # Leave the stale 4-row profile in the store so _await_stats itself must validate it.
        source._connection.execute("CREATE OR REPLACE TABLE orders AS SELECT * FROM orders WHERE order_id <= 2")
        source.clear_cache()
        assert len(store._memory) == 1

        # Restore normal timeout so the callback's validated lookup recomputes cleanly.
        monkeypatch.setattr(store, "compute_within", real_compute_within)
        drawer.run(0)
        assert drawer.view._detail.rows == 2
        assert drawer.view._detail.stats is not None
        assert drawer.view._detail.stats.rows == 2
        assert drawer.profiles == ["orders", "orders"]
    finally:
        source.close()


def test_drawer_reawaits_slow_recompute_after_table_replacement(tmp_path, monkeypatch):
    source = DuckDBSource(uri=":memory:", name="shop")
    source._connection.execute(f"CREATE TABLE orders AS {TABLES['orders']}")
    source.tables = {"orders": "SELECT * FROM orders"}
    project = make_project(tmp_path, "general:\n  admins: [ana]\n", source)
    project.context[DESCRIPTIONS_KEY] = project.context[UPLOADS_KEY].descriptions
    try:
        store = get_stats_store()
        drawer = _Drawer(project, monkeypatch)
        drawer.view.open_table("shop", "orders")
        drawer.run(0)
        assert drawer.view._detail.rows == 4 and drawer.view._detail.stats is None
        pending = drawer.view._detail.stats_pending
        drawer.release.set()
        assert pending.result(10).rows == 4

        # Replace the physical table without invalidating the stats store and hold the
        # recompute past the drawer's timeout so _await_stats receives a new pending future.
        source._connection.execute("CREATE OR REPLACE TABLE orders AS SELECT * FROM orders WHERE order_id <= 2")
        source.clear_cache()
        assert len(store._memory) == 1

        drawer.release.clear()
        drawer.run(0)
        assert drawer.view._detail.rows == 2
        assert drawer.view._detail.stats is None
        assert drawer.view._detail.stats_pending is not None
        assert drawer.view._detail.stats_pending is not pending
        assert len(drawer.queued) == 1

        drawer.finish()
        assert drawer.view._detail.stats is not None
        assert drawer.view._detail.stats.rows == 2
        assert drawer.view._detail.stats_pending is None
        assert drawer.queued == []
        assert drawer.profiles == ["orders", "orders"]
    finally:
        source.close()


def test_drawer_does_not_reprofile_a_failed_awaited_profile(project, source, monkeypatch):
    drawer = _Drawer(project, monkeypatch)

    def failing(src, table, *args, **kwargs):
        drawer.profiles.append(table)
        assert drawer.release.wait(10)
        return TableStats(table=table, computed_at=time.time())

    monkeypatch.setattr(drawer.store.profiler, "profile", failing)
    drawer.view.open_table("shop", "orders")
    drawer.run(0)
    assert drawer.view._detail.stats_pending is not None
    drawer.finish()
    assert drawer.view._detail.stats_pending is None
    assert drawer.queued == []
    assert drawer.profiles == ["orders"]


def test_drawer_refresh_supersedes_an_unfinished_opening(project, source, monkeypatch):
    drawer = _Drawer(project, monkeypatch)
    drawer.view.open_table("shop", "orders")
    opening = drawer.queued.pop(0)
    opening[0]()
    drawer.release.set()
    drawer.view.refresh_table("shop", "orders")
    drawer.run(-1)
    refreshed = drawer.view._detail
    assert refreshed.stats.rows == 4
    # The opening read the table before the refresh and finishes after it.
    opening[1]()
    assert drawer.view._detail is refreshed and not drawer.queued


@pytest.mark.parametrize("then", ["refresh", "reopen"])
def test_drawer_ignores_stats_awaited_by_an_earlier_opening(project, source, monkeypatch, then):
    drawer = _Drawer(project, monkeypatch)
    drawer.view.open_table("shop", "orders")
    drawer.run(0)
    first = drawer.view._detail.stats_pending
    assert first is not None and len(drawer.queued) == 1
    source.tables = {**source.tables, "orders": TABLES["orders"].replace(
        ", (3, 'open', NULL, '2026-01-03'), (4, 'open', 40, '2026-01-04')", ""
    )}
    if then == "refresh":
        drawer.release.set()
        drawer.view.refresh_table("shop", "orders")
    else:
        drawer.view.open_table("shop", "orders")
    # The refresh or the second opening, queued after the first opening's wait.
    drawer.run(-1)
    current = drawer.view._detail
    assert current is not None and current.rows == 2
    # The first opening's statistics, of 4 rows, arrive last and are dropped.
    drawer.release.set()
    assert first.result(10).rows == 4
    drawer.run(0)
    assert drawer.view._detail is current and (current.stats is None or current.stats.rows == 2)


def test_table_detail_and_drawer_show_table_stats_store_metrics(project, source):
    detail = table_detail(source, "orders")
    assert detail.stats is not None
    assert detail.stats_note == "Exact"
    cols = {c.name: c for c in detail.columns}
    assert cols["amount"].nulls == "25%"
    assert cols["order_id"].nulls == "0%"
    assert "unique" in cols["order_id"].distinct
    assert cols["status"].distinct == "2"
    assert "paid (2)" in cols["status"].stats_summary
    assert "open (2)" in cols["status"].stats_summary
    # Backward compatibility of existing ColumnInfo fields.
    assert cols["amount"].type == "integer"
    assert cols["amount"].values == "20 to 40"

    session = Session(project, admin=True)
    with using_app(session):
        view = CatalogSettings(project, editable=True, app=session)
    view.open_table("shop", "orders")
    assert "<dt>Stats</dt><dd>Exact</dd>" in view._details.object
    assert "<th>Nulls</th>" in view._columns.object
    assert "<th>Distinct</th>" in view._columns.object
    assert "25%" in view._columns.object
    assert "paid (2)" in view._columns.object


def test_columns_html_renders_pk_and_fk_and_escapes_values():
    html = _columns_html(
        [
            ColumnInfo(
                name="id",
                type="integer",
                values="1 to 10",
                nulls="0%",
                distinct="10 (unique)",
                primary_key=True,
                references="users.<script>",
            ),
        ]
    )
    assert '<span class="badge">PK</span>' in html
    assert "users.&lt;script&gt;" in html and "<script>" not in html


def test_columns_html_puts_each_columns_type_icon_before_its_name():
    html = _columns_html([
        ColumnInfo(name="id", type="integer"),
        ColumnInfo(name="geom", type="", sql_type="GEOMETRY"),
        ColumnInfo(name="when", type="datetime"),
    ])
    assert 'aria-label="Number" title="Number">numbers</span>id' in html
    assert 'aria-label="Geometry" title="Geometry">public</span>geom' in html
    assert 'aria-label="Date and time" title="Date and time">event</span>when' in html


def _real_app(tmp_path, monkeypatch, ai: str = "", **kwargs):
    from panel_flowdash.ai import ledger_for

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("panel_flowdash.app.resolve_identity", lambda _c: Identity(user="ana"))
    monkeypatch.delenv("FLOWDASH_AGENT_MODEL", raising=False)
    monkeypatch.delenv("FLOWDASH_AGENT_MODELS", raising=False)
    (tmp_path / "orders.csv").write_text("order_id,amount\n1,30\n2,20\n")
    (tmp_path / PROJECT_FILE).write_text("general:\n  admins: [ana]\n" + ai)
    app = build_routes(
        ["orders.csv"], db_path=tmp_path / "dash.db", project=tmp_path / PROJECT_FILE, auth_config=AuthConfig(),
        **kwargs,
    )["/"]()
    return app, ledger_for(tmp_path)


def test_configured_model_is_none_without_an_assistant(tmp_path, monkeypatch):
    monkeypatch.setenv("FLOWDASH_AGENT_MODEL", "test")
    assert configured_model(None) is None
    app, _ = _real_app(tmp_path, monkeypatch)
    assert app.agent_session is None
    assert configured_model(app) is None


async def test_enrichment_follows_the_apps_model_policy(tmp_path, monkeypatch):
    from panel_agents import ModelChoice

    main = _fake_model()
    app, ledger = _real_app(
        tmp_path, monkeypatch, "ai:\n  models:\n    - id: fn:main\n      monthly_limit: 1\n",
        agent_model=["test"], agent_models=[ModelChoice("test", model="test"), ModelChoice("fn:main", model=main)],
    )
    source = app.editor.context[SOURCES_KEY]["orders"]
    # The model picked in the assistant's drawer is the one enrichment runs on.
    app.agent_session.runner.model = main
    monkeypatch.setattr(app, "_still_admin", lambda: True)
    model = configured_model(app)
    assert model.model_id == "fn:main" and model.ledger is ledger

    draft = await enrich_table(source, "orders", ref="orders", app=app)
    assert draft.description == "Customer orders with payment status and amount."
    # The request counts against the model's monthly spend, as the assistant's do.
    assert ledger.month("fn:main")[1] == 1

    # Over its monthly limit with no fallback, enrichment is refused as the assistant's requests are.
    ledger.add("fn:main", 5.0)
    with pytest.raises(ValueError, match="monthly limit"):
        await enrich_table(source, "orders", ref="orders", app=app)


async def test_enrich_table_uses_model_filters_unknown_columns_and_respects_sharing(project, source):
    admin = Session(project, admin=True, agent_model=_fake_model())
    draft = await enrich_table(source, "orders", ref="shop", app=admin)
    assert draft.description == "Customer orders with payment status and amount."
    assert set(draft.columns) == {"order_id", "status", "amount", "ordered_on"}
    assert "nonexistent_col" not in draft.columns

    # Non-admin is rejected before calling any model.
    viewer = Session(project, admin=False, agent_model=_fake_model())
    with pytest.raises(PermissionError, match="Only admins"):
        await enrich_table(source, "orders", ref="shop", app=viewer)

    # Prompt respects lumen.data.sharing=none (no sample rows or literal values).
    detail = table_detail(source, "orders")
    with sharing.param.update(share="none"):
        prompt = build_enrichment_prompt("shop", "orders", detail, source=source)
    assert "Sample rows" not in prompt
    assert "paid" not in prompt


async def test_drawer_enrich_review_edit_save_and_assistant_metaset_sync(project, source):
    # Warm the agent's cached Metaset BEFORE enrichment.
    meta_before = await metaset(source)
    slug = f"{source.name}{SOURCE_TABLE_SEPARATOR}orders"
    assert not meta_before.catalog[slug].description
    assert getattr(source, _METASET, None) is not None

    admin = Session(project, admin=True, user="ana", agent_model=_fake_model())
    view = CatalogSettings(project, editable=True, app=admin)
    view.open_table("shop", "orders")
    assert "enrich" in _menu(view)

    # Generate draft: opens review panel, does NOT save yet.
    assert view.start_enrich()
    assert view._enrich_panel.visible
    assert view._enrich_table_input.value == "Customer orders with payment status and amount."
    assert view._enrich_col_inputs["amount"].value == "Order total in USD"
    assert not source.descriptions
    assert not description_store(project).path.exists()

    # Edit draft in review panel before saving.
    view._enrich_table_input.value = "Reviewed orders table description."
    view._enrich_col_inputs["amount"].value = "Reviewed order value in EUR."
    assert view.save_descriptions()
    assert not view._enrich_panel.visible

    # Drawer, table list and source.get_metadata() immediately reflect the saved descriptions.
    assert "Reviewed orders table description." in view._details.object
    assert "Reviewed order value in EUR." in view._columns.object
    md = source.get_metadata("orders")
    assert md["description"] == "Reviewed orders table description."
    assert md["columns"]["amount"]["description"] == "Reviewed order value in EUR."

    # Assistant's Metaset invalidates and shows the saved descriptions.
    meta_after = await metaset(source)
    assert meta_after is not meta_before
    assert meta_after.catalog[slug].description == "Reviewed orders table description."
    assert "Reviewed orders table description." in meta_after.compact_context()
    assert "Reviewed order value in EUR." in meta_after.table_detail(slug)

    # Calling get_metadata() again still retains column descriptions (no in-place pop bug).
    md_again = source.get_metadata("orders")
    assert md_again["columns"]["amount"]["description"] == "Reviewed order value in EUR."


def test_viewer_and_revoked_admin_cannot_enrich_or_save_descriptions(project, source):
    viewer = Session(project, admin=False, agent_model=_fake_model())
    viewer_view = CatalogSettings(project, editable=False, app=viewer)
    viewer_view.open_table("shop", "orders")
    assert not viewer_view._drawer_menu.visible
    assert not viewer_view._edit_desc_btn.visible
    assert not viewer_view.start_enrich()
    assert not viewer_view.open_descriptions_editor()

    # Admin whose rights were revoked mid-session is refused server-side on both enrich and save.
    revoked = Session(project, admin=False, agent_model=_fake_model())
    view = CatalogSettings(project, editable=True, app=revoked)
    view.open_table("shop", "orders")
    assert not view.start_enrich()
    assert NOT_ADMIN_ENRICH in view._enrich_alert.object

    # Even if the editor was opened while admin, revoking admin before save stops the write.
    revoked.admin = True
    assert view.open_descriptions_editor()
    view._enrich_table_input.value = "Should not save"
    revoked.admin = False
    assert not view.save_descriptions()
    assert NOT_ADMIN_ENRICH in view._enrich_alert.object
    assert not source.descriptions
    assert not description_store(project).path.exists()


def test_descriptions_editor_waits_for_the_drawer_to_load(project, source):
    store = description_store(project)
    admin = Session(project, admin=True, agent_model=_fake_model())
    assert store.save("shop", "orders", "Orders", {"amount": "Order total"}, source=source, app=admin) == []
    view = CatalogSettings(project, editable=True, app=admin)
    view.selected = ("shop", "orders")
    view._detail = None
    view._render_head()

    assert view._edit_desc_btn.disabled and "enrich" not in _menu(view)
    assert not view.open_descriptions_editor()
    assert not view.start_enrich()
    assert not view.save_descriptions()
    assert store.get("shop", "orders").columns == {"amount": "Order total"}
    assert source.descriptions["orders"]["columns"]["amount"] == {"description": "Order total"}

    view.open_table("shop", "orders")
    assert not view._edit_desc_btn.disabled and "enrich" in _menu(view)
    assert view.open_descriptions_editor()
    assert view._enrich_col_inputs["amount"].value == "Order total"


def test_enrich_explains_a_missing_model(project, monkeypatch):
    admin = Session(project, admin=True, agent_model=None)
    view = CatalogSettings(project, editable=True, app=admin)
    view.open_table("shop", "orders")
    enrich = next(item for item in view._drawer_menu.items if item["action"] == "enrich")
    assert enrich["tooltip"] == NO_MODEL
    assert not view.start_enrich()
    assert NO_MODEL in view._enrich_alert.object


async def test_descriptions_persist_beside_uploads_manifest_and_survive_restart(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "turbines.csv").write_text("p_name,t_state,p_cap\nAlta,CA,6.0\nRoscoe,TX,4.5\n")
    (tmp_path / PROJECT_FILE).write_text("general:\n  admins: [ana]\n")

    # First run: save descriptions through the app's DescriptionStore.
    app1 = build_routes(["turbines.csv"], db_path=tmp_path / "dash.db", project=tmp_path / PROJECT_FILE)["/"]()
    ctx1 = app1.editor.context
    store1 = ctx1[DESCRIPTIONS_KEY]
    src1 = ctx1[SOURCES_KEY]["turbines"]
    assert store1.path == tmp_path / "uploads" / DESCRIPTIONS_FILE

    admin = Session(app1.settings_project(), admin=True, user="ana")
    problems = store1.save(
        "turbines",
        "turbines",
        "Wind turbine installations with rated capacity.",
        {"p_name": "Wind project name", "p_cap": "Project capacity in MW"},
        source=src1,
        app=admin,
        origin="llm",
    )
    assert problems == []
    assert store1.path.is_file()
    raw = json.loads(store1.path.read_text(encoding="utf-8"))
    assert raw["version"] == 1
    assert raw["sources"]["turbines"]["turbines"]["origin"] == "llm"
    assert raw["sources"]["turbines"]["turbines"]["updated_by"] == "ana"

    # Simulate restart: fresh build_routes() on the same project folder.
    app2 = build_routes(["turbines.csv"], db_path=tmp_path / "dash.db", project=tmp_path / PROJECT_FILE)["/"]()
    src2 = app2.editor.context[SOURCES_KEY]["turbines"]
    assert src2 is not src1
    md = src2.get_metadata("turbines")
    assert md["description"] == "Wind turbine installations with rated capacity."
    assert md["columns"]["p_cap"]["description"] == "Project capacity in MW"

    # Fresh assistant Metaset also sees the persisted descriptions immediately after restart.
    meta = await metaset(src2)
    assert "Wind turbine installations with rated capacity." in meta.compact_context()
    assert "Project capacity in MW" in meta.table_detail(f"turbines{SOURCE_TABLE_SEPARATOR}turbines")

    # Clearing descriptions removes the entry from descriptions.json and source.descriptions.
    assert store1.save("turbines", "turbines", "", {}, source=src2, app=admin) == []
    assert not src2.descriptions
    assert json.loads(store1.path.read_text(encoding="utf-8"))["sources"] == {}


def test_apply_descriptions_does_not_query_source(source, monkeypatch):
    def boom(*_args, **_kwargs):
        raise AssertionError("Startup restore must not query the source")

    monkeypatch.setattr(source, "get_tables", boom)
    monkeypatch.setattr(source, "get_metadata", boom)
    apply_descriptions(source, "orders", "Orders table", {"amount": "Order amount"})
    assert source.descriptions["orders"]["description"] == "Orders table"
    assert source.descriptions["orders"]["columns"]["amount"] == {"description": "Order amount"}


def test_upload_descriptions_follow_the_upload(tmp_path, project):
    uploads = project.context[UPLOADS_KEY]
    store = uploads.descriptions
    admin = Session(project, admin=True)
    upload = uploads.add(b"id,amount\n1,30\n", "sales.csv", app=admin)
    source = uploads.sources[upload.ref]
    assert store.save(upload.ref, "sales", "Sales", {"amount": "Total"}, source=source, app=admin) == []

    # Deleting the upload takes its descriptions with it into the trash...
    assert uploads.delete(upload.ref, app=admin) == []
    assert store.get(upload.ref, "sales") is None

    # ...so a different file uploaded under the same name starts without them, now and after a restart.
    other = uploads.add(b"id,price\n1,9\n", "sales.csv", app=admin)
    assert other.ref == upload.ref
    assert "sales" not in uploads.sources[other.ref].descriptions
    assert store.get(other.ref, "sales") is None
    assert uploads.delete(other.ref, app=admin) == []

    # Bringing the first upload back brings its descriptions back.
    recovered = uploads.recover(upload.id, app=admin)
    assert store.get(recovered.ref, "sales").description == "Sales"
    assert uploads.sources[recovered.ref].descriptions["sales"]["description"] == "Sales"


def test_descriptions_apply_to_a_source_added_while_the_app_runs(project):
    uploads = project.context[UPLOADS_KEY]
    uploads.descriptions.put("sales", {"sales": {"description": "Saved before"}})
    upload = uploads.add(b"id,amount\n1,30\n", "sales.csv", app=Session(project, admin=True))
    assert uploads.sources[upload.ref].get_metadata("sales")["description"] == "Saved before"


def test_the_description_store_reads_its_file_again_only_once_it_changed(tmp_path, monkeypatch):
    import json
    import os

    from lumen.flowdash.metadata import DescriptionStore

    store = DescriptionStore(tmp_path / "descriptions.json")
    assert store.get("shop", "orders") is None
    assert store.save("shop", "orders", "Orders", {"id": "Key"}, check_admin=False) == []
    reads = []
    read = store._read_raw
    monkeypatch.setattr(store, "_read_raw", lambda: reads.append(1) or read())
    assert store.get("shop", "orders").description == "Orders"
    assert store.get("shop", "orders").columns == {"id": "Key"} and len(reads) == 1
    # Changed by another process: read again.
    data = json.loads(store.path.read_text())
    data["sources"]["shop"]["orders"]["description"] = "All the orders"
    store.path.write_text(json.dumps(data))
    stat = store.path.stat()
    os.utime(store.path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    assert store.get("shop", "orders").description == "All the orders" and len(reads) == 2
    # Saved here, or removed: read again too.
    assert store.save("shop", "orders", "", {}, check_admin=False) == []
    assert store.get("shop", "orders") is None
    store.path.unlink()
    assert store.load() == {}


def test_the_description_store_reads_a_same_size_replacement_with_the_old_mtime(tmp_path):
    import os

    from lumen.flowdash.metadata import DescriptionStore

    store = DescriptionStore(tmp_path / "descriptions.json")
    assert store.save("shop", "orders", "Orders", {}, check_admin=False) == []
    assert store.get("shop", "orders").description == "Orders"
    # Another worker replaces the file within the filesystem's mtime granularity.
    stat = store.path.stat()
    replacement = tmp_path / "replacement.json"
    replacement.write_text(store.path.read_text().replace('"Orders"', '"Orderz"'))
    os.replace(replacement, store.path)
    os.utime(store.path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert store.path.stat().st_size == stat.st_size
    assert store.get("shop", "orders").description == "Orderz"
