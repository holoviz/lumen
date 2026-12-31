"""Lumen's Ask home: the data chips it offers, a chat's scope and the questions it suggests."""
import inspect

from contextlib import closing
from html import escape

import panel as pn
import pytest

pytest.importorskip("duckdb")

from bokeh.document import Document
from panel.io.document import set_curdoc
from panel_flowdash import users as flowdash_users
from panel_flowdash.auth import Identity, Permission
from panel_flowdash.home import DataAction, read_chips, read_questions

from lumen.flowdash import CATALOG_KEY, Catalog
from lumen.flowdash.access import ADMIN_KEY, IDENTITY_KEY
from lumen.flowdash.app import build_routes
from lumen.flowdash.home import (
    Scope, chip_id, count_text, data_chips, data_overview, heuristic_questions,
    overview_html, parse_chip_id, table_columns, table_questions,
)
from lumen.flowdash.nodes import SOURCES_KEY
from lumen.sources.duckdb import DuckDBSource

FLEET = (
    "SELECT * FROM (VALUES ('Alta', 'CA', DATE '2010-01-01', 6.0), ('Roscoe', 'TX', DATE '2012-01-01', 4.5), "
    "('Bison', 'ND', DATE '2014-01-01', 3.0)) AS t(plant_name, state, built, capacity_mw)"
)
CODES = "SELECT * FROM (VALUES ('CA', 'California'), ('TX', 'Texas')) AS t(code, name)"


@pytest.fixture
def context():
    energy = DuckDBSource(uri=":memory:", tables={"fleet": FLEET, "codes": CODES, "secret": "SELECT 1 AS x"})
    other = DuckDBSource(uri=":memory:", tables={"sales": "SELECT 1 AS amount"})
    yield {
        SOURCES_KEY: {"energy": energy, "shop": other},
        CATALOG_KEY: Catalog(
            hidden={"energy": frozenset({"secret"})},
            table_access={"shop": {"sales": Permission(allow_users=frozenset({"alice"}))}},
        ),
        IDENTITY_KEY: Identity("bob"),
        ADMIN_KEY: False,
    }
    energy.close()
    other.close()


def texts(questions):
    return [question["text"] for question in questions]


def test_chip_ids_name_a_source_and_its_table():
    assert parse_chip_id(chip_id("energy", "fleet")) == ("energy", "fleet")
    assert parse_chip_id(chip_id("energy")) == ("energy", None)


def test_chips_are_the_tables_the_person_may_give_the_assistant_grouped_by_source(context):
    chips = data_chips(context, Identity("bob"))
    assert chips == [
        {"id": "energy::fleet", "label": "fleet", "group": "energy"},
        {"id": "energy::codes", "label": "codes", "group": "energy"},
    ]
    assert [c.id for c in read_chips(chips)] == ["energy::fleet", "energy::codes"]
    assert "shop::sales" in {c["id"] for c in data_chips(context, Identity("alice"))}


def test_chips_use_the_tables_the_catalog_listed_without_listing_them_again(context, monkeypatch):
    from lumen.flowdash.catalog import list_tables

    for source in context[SOURCES_KEY].values():
        list_tables(source)
    calls = []
    get_tables = DuckDBSource.get_tables
    monkeypatch.setattr(DuckDBSource, "get_tables", lambda self: calls.append(1) or get_tables(self))
    assert [c["id"] for c in data_chips(context, Identity("alice"))] == ["energy::fleet", "energy::codes", "shop::sales"]
    assert calls == []


def test_a_chip_describes_its_table_from_the_catalog_else_its_source(context, monkeypatch):
    energy = context[SOURCES_KEY]["energy"]
    energy.descriptions = {"fleet": {"description": " The turbines in service. "}}
    energy.metadata = {"codes": {"description": "Status codes", "columns": {}}}
    chips = {chip["id"]: chip for chip in data_chips(context, Identity("bob"))}
    assert chips["energy::fleet"]["description"] == "The turbines in service."
    assert chips["energy::codes"]["description"] == "Status codes"
    assert read_chips(list(chips.values()))[0].description == "The turbines in service."

    energy.metadata = {}
    monkeypatch.setattr(energy, "description", "Wind fleet warehouse", raising=False)
    chips = {chip["id"]: chip for chip in data_chips(context, Identity("bob"))}
    assert chips["energy::codes"]["description"] == "Wind fleet warehouse"
    assert chips["energy::fleet"]["description"] == "The turbines in service."


def test_overview_uses_only_table_descriptions_before_and_after_full_read(context, monkeypatch):
    energy = context[SOURCES_KEY]["energy"]
    monkeypatch.setattr(energy, "description", "Wind fleet warehouse", raising=False)
    energy.descriptions = {"fleet": {"description": "Turbines in service"}}
    for table in ("fleet", "codes"):
        table_columns(energy, table)
    sampled = overview_html(context, Identity("bob"))
    assert "Turbines in service" in sampled
    assert "Wind fleet warehouse" not in sampled

    for table in ("fleet", "codes"):
        energy.get_schema(table)
    assert overview_html(context, Identity("bob")) == sampled


def test_a_chip_without_a_description_has_none(context):
    assert all("description" not in chip for chip in data_chips(context, Identity("bob")))


def test_a_scope_resolves_chips_against_the_sessions_sources(context):
    energy, shop = context[SOURCES_KEY]["energy"], context[SOURCES_KEY]["shop"]
    assert Scope.of([], context) is None
    scope = Scope.of([{"id": "energy::fleet", "label": "fleet"}, "shop"], context)
    assert scope.allows_source(energy) and scope.allows_source(shop)
    assert scope.allows_table(energy, "FLEET") and not scope.allows_table(energy, "codes")
    assert scope.tables(shop) is None
    assert scope.outside(energy) == {"codes", "secret"}
    assert scope.describe() == "energy.fleet, shop"
    only = Scope.of(["energy::codes"], context)
    assert not only.allows_source(shop) and only.outside(shop) == {"sales"}


def test_questions_come_from_a_tables_time_measure_and_category_columns(context):
    energy = context[SOURCES_KEY]["energy"]
    columns = table_columns(energy, "fleet")
    assert columns["time"] == ["built"] and columns["measures"] == ["capacity_mw"]
    assert columns["categories"] == ["state", "plant_name"] and columns["rows"] == 3
    assert table_questions("fleet", columns) == [
        {"text": "Capacity mw over time", "columns": ["built", "capacity_mw"], "icon": "show_chart"},
        {"text": "Capacity mw by state", "columns": ["state", "capacity_mw"], "icon": "bar_chart"},
        {"text": "Distribution of capacity mw", "columns": ["capacity_mw"], "icon": "area_chart"},
        {"text": "Show fleet", "columns": [], "icon": "table_rows"},
    ]
    assert table_columns(energy, "fleet") is columns
    assert "3 rows · 4 columns" in overview_html(context, Identity("bob"))
    assert "fleet" not in energy._schema_cache


async def test_suggestions_ask_about_each_picked_table_first(context):
    questions = await heuristic_questions([{"id": "energy::fleet"}, {"id": "energy::codes"}], context)
    assert texts(questions)[:2] == ["Capacity mw over time in fleet", "Show codes"]
    read = read_questions(questions)
    assert [q.text for q in read] == texts(questions)[:4]
    assert read[0].columns == ("built", "capacity_mw") and read[0].icon == "show_chart"
    assert texts(await heuristic_questions([{"id": "energy::codes"}], context)) == ["Show codes"]


async def test_suggestions_without_chips_use_the_first_tables_offered(context):
    assert texts(await heuristic_questions([], context))[0] == "Capacity mw over time in fleet"


async def test_lumen_serve_opens_on_ask_with_the_sessions_chips_and_suggestions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "turbines.csv").write_text("p_name,t_state,p_year,p_cap\nAlta,CA,2010,6\nRoscoe,TX,2012,4\n")
    app = build_routes(["turbines.csv"], db_path=tmp_path / "dash.db")["/"]()
    assert app.home == "explore" and app.chats
    assert app.data_chips(app.identity) == [{"id": "turbines::turbines", "label": "turbines", "group": "turbines"}]
    assert inspect.iscoroutinefunction(app.suggest_questions)
    assert texts(await app.suggest_questions([])) == [
        "P cap over time", "P cap by t state", "Distribution of p cap", "Show turbines",
    ]
    # The sample the suggestions read tells the chip its rows.
    assert app.data_chips(app.identity)[0]["detail"] == "2 rows"
    assert inspect.iscoroutinefunction(app.data_overview)
    overview = (await app.data_overview(app.identity)).object
    assert "turbines.csv" in overview and "2 rows · 4 columns" in overview and 'href="/data"' in overview


@pytest.mark.skipif(not hasattr(flowdash_users, "set_session_mount"), reason="Needs FlowDash's mounts")
async def test_the_data_link_follows_the_server_prefix_and_the_mount(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pn.config, "authorize_callback", None)
    (tmp_path / "turbines.csv").write_text("p_name,t_state,p_year,p_cap\nAlta,CA,2010,6\n")
    routes = build_routes(["turbines.csv"], db_path=tmp_path / "dash.db", url_prefix="/x", mount="/a")
    doc = Document()
    monkeypatch.setitem(pn.state._base_urls, doc, "/x/")
    with set_curdoc(doc):
        app = routes["/a"]()
    overview = (await app.data_overview(app.identity)).object
    assert 'href="/x/a/data"' in overview


def test_a_host_keeps_its_own_home(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "t.csv").write_text("a\n1\n")
    app = build_routes(["t.csv"], db_path=tmp_path / "dash.db", home="launcher")["/"]()
    assert app.home == "launcher" and app.data_chips is None


def test_add_data_opens_the_data_sections_dialog_for_someone_who_may_add(tmp_path, monkeypatch):
    from lumen.flowdash import app as lumen_app

    class Uploads:
        def __init__(self, offered):
            self._offered = offered

        def offered(self, app, *, admin=None):
            return self._offered

    class App:
        def __init__(self, admin=False):
            self.is_admin = self.admin = admin

        def still_admin(self):
            return self.admin

    assert lumen_app._add_data_action(App(), None) is None
    assert lumen_app._add_data_action(App(), Uploads(False)) is None
    action = lumen_app._add_data_action(App(), Uploads(True))
    assert isinstance(action, DataAction) and action.action == "/data?add=1"
    assert lumen_app._add_data_action(App(admin=True), Uploads(False)).action == "/data?add=1"
    assert lumen_app._add_data_action(App(admin=True), None) is None


def test_a_scope_refuses_queries_it_cannot_check(context):
    energy = context[SOURCES_KEY]["energy"]
    scope = Scope.of(["energy::fleet"], context)
    assert scope.refuse_reads("SELECT * FROM fleet", energy) is None
    assert "Table 'codes' is outside" in scope.refuse_reads("SELECT * FROM codes", energy)

    def broken():
        raise RuntimeError("connection lost")

    energy.get_tables = broken
    with pytest.raises(RuntimeError):
        scope.outside(energy)
    refusal = scope.refuse_reads("SELECT * FROM fleet", energy)
    assert refusal.startswith("Could not check this query against this chat's data") and "connection lost" in refusal


async def test_suggestions_sample_a_source_that_is_not_duckdb(context, tmp_path):
    pytest.importorskip("sqlalchemy")
    import sqlite3

    from lumen.sources.sqlalchemy import SQLAlchemySource

    path = tmp_path / "plants.db"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE plants (state TEXT, capacity_mw REAL)")
        conn.executemany("INSERT INTO plants VALUES (?, ?)", [("CA", 6.0), ("TX", 4.5), ("CA", 1.0)])
    context[SOURCES_KEY]["warehouse"] = SQLAlchemySource(url=f"sqlite:///{path}")
    assert texts(await heuristic_questions([{"id": "warehouse::plants"}], context)) == [
        "Capacity mw by state", "Distribution of capacity mw", "Show plants",
    ]


async def test_a_failing_or_slow_source_drops_only_its_own_suggestions(context, monkeypatch):
    import threading

    from lumen.flowdash import home

    shop = context[SOURCES_KEY]["shop"]
    # Only alice may read shop's sales
    context[IDENTITY_KEY] = Identity("alice")
    def down(*args, **kwargs):
        raise RuntimeError("warehouse down")

    monkeypatch.setattr(shop, "get_schema", down)
    chips = [{"id": "shop::sales"}, {"id": "energy::codes"}]
    assert texts(await heuristic_questions(chips, context)) == ["Show codes"]

    release, entered = threading.Event(), threading.Event()
    calls = []

    def slow(*args, **kwargs):
        calls.append(args)
        entered.set()
        release.wait(30)
        return {"amount": {"type": "integer"}, "__len__": 1}

    monkeypatch.setattr(shop, "get_schema", slow)
    off_loop, read = home._off_loop, ("columns", id(shop), ("sales",))

    async def impatient(what, ref, key, func, *args):
        # Only give up early on the held read: a loaded runner can take longer
        # than any short timeout to start the reads which should succeed.
        # Swapping the global per call is safe because _off_loop reads
        # SOURCE_TIMEOUT before its first await.
        monkeypatch.setattr(home, "SOURCE_TIMEOUT", 0.1 if key == read and not release.is_set() else 30)
        return await off_loop(what, ref, key, func, *args)

    monkeypatch.setattr(home, "_off_loop", impatient)
    try:
        assert texts(await heuristic_questions(chips, context)) == ["Show codes"]
        assert texts(await heuristic_questions(chips, context)) == ["Show codes"]
        assert entered.wait(10)
        assert len(calls) == 1
        parked = home._IN_FLIGHT[read]
    finally:
        release.set()
    parked.result(5)
    assert texts(await heuristic_questions(chips, context)) == ["Distribution of amount in sales", "Show codes", "Show sales"]
    assert len(calls) == 1


def test_changed_metadata_drops_the_remembered_columns(context):
    from lumen.flowdash.metadata import invalidate_source

    energy = context[SOURCES_KEY]["energy"]
    table_columns(energy, "fleet")
    invalidate_source(energy, ["fleet"])
    assert "_home_columns" not in vars(energy)


async def test_a_source_whose_tables_cannot_be_listed_gives_no_suggestions(context, monkeypatch):
    from lumen.flowdash import home

    def broken(*args, **kwargs):
        raise RuntimeError("no access check")

    monkeypatch.setattr(home, "chip_tables", broken)
    assert texts(await heuristic_questions([{"id": "shop"}, {"id": "energy::codes"}], context)) == ["Show codes"]


async def test_a_source_that_cannot_be_listed_keeps_its_tables_picked_by_name(context, monkeypatch):
    from lumen.flowdash import home

    def broken(*args, **kwargs):
        raise RuntimeError("no access check")

    monkeypatch.setattr(home, "chip_tables", broken)
    chips = [{"id": "energy"}, {"id": "energy::codes"}]
    assert texts(await heuristic_questions(chips, context)) == ["Show codes"]


def test_counts_read_in_a_few_characters():
    assert [count_text(n, "row") for n in (1, 950, 14_200, 999_999, 1_234_567, 25_000_000)] == [
        "1 row", "950 rows", "14k rows", "1M rows", "1.2M rows", "25M rows",
    ]
    assert count_text(2, "table") == "2 tables"


def test_a_chip_carries_the_rows_the_catalog_knows_without_reading_the_table(context, monkeypatch):
    energy = context[SOURCES_KEY]["energy"]
    reads = []
    monkeypatch.setattr(energy, "get_schema", lambda *args, **kwargs: reads.append(args))
    assert all("detail" not in chip for chip in data_chips(context, Identity("bob")))
    monkeypatch.setattr(energy, "_get_schema_cache", lambda: {"fleet": {"__len__": 14_200, "state": {}}})
    chips = {chip["id"]: chip for chip in data_chips(context, Identity("bob"))}
    assert chips["energy::fleet"]["detail"] == "14k rows" and "detail" not in chips["energy::codes"]
    assert read_chips(list(chips.values()))[0].detail == "14k rows"
    assert reads == []


def test_your_data_lists_the_sources_and_tables_the_person_may_access(context, monkeypatch):
    from lumen.flowdash import home

    energy = context[SOURCES_KEY]["energy"]
    monkeypatch.setattr(energy, "_get_schema_cache", lambda: {"fleet": {"__len__": 72_357, "a": {}, "b": {}}})
    html = overview_html(context, Identity("bob"), "/data")
    assert "energy" in html and "DuckDB" in html and "Served by the app" in html
    assert "72,357 rows · 2 columns" in html and "codes" in html
    assert "Off for the assistant" in html and 'href="/data"' in html
    assert "sales" not in html
    assert "sales" in overview_html(context, Identity("alice"))
    assert "href" not in overview_html(context, Identity("alice"))

    monkeypatch.setattr(home, "OVERVIEW_TABLES", 1)
    assert "+2 more tables" in overview_html(context, Identity("bob"))
    assert overview_html({**context, SOURCES_KEY: {}}, Identity("bob")) is None


def test_your_data_lays_each_table_out_on_two_lines(context, monkeypatch):
    energy = context[SOURCES_KEY]["energy"]
    monkeypatch.setattr(energy, "_get_schema_cache", lambda: {"fleet": {"__len__": 10, "a": {}}})
    about = " ".join(["Every turbine in the fleet, with <its> capacity"] * 5)
    energy.descriptions = {"fleet": {"description": about}}
    html = overview_html(context, Identity("bob"))
    fleet = html[html.index('title="fleet"'):html.index('title="codes"')]
    assert '<span class="counts">10 rows · 1 column</span>' in fleet
    assert f'<div class="about" title="{escape(about)}">' in fleet
    secret = html[html.index('title="secret"'):]
    assert '<span class="chip outlined">Off for the assistant</span></div></li>' in secret


def test_your_data_summarises_a_source_s_files():
    from lumen.flowdash.home import _files_text

    assert _files_text([]) == ""
    assert _files_text(["cells.parquet"]) == "cells.parquet"
    assert _files_text([f"t{i}.parquet" for i in range(11)]) == "11 Parquet files"
    assert _files_text(["a.csv", "b.CSV"]) == "2 CSV files"
    assert _files_text(["a.csv", "b.parquet", "c"]) == "3 files"


async def test_your_data_never_holds_up_the_page(context, monkeypatch):
    import threading

    from lumen.flowdash import catalog, home

    release, entered = threading.Event(), threading.Event()
    calls = []

    def slow(*args, **kwargs):
        calls.append(args)
        entered.set()
        release.wait(30)
        return [], {}

    monkeypatch.setattr(catalog, "catalog_tables", slow)
    monkeypatch.setattr(home, "SOURCE_TIMEOUT", 0.1)
    try:
        assert await data_overview(context, Identity("bob")) is None
        assert await data_overview(context, Identity("alice")) is None
        assert entered.wait(10)
        assert len(calls) == 1
        parked = home._IN_FLIGHT[("overview", id(context))]
    finally:
        release.set()
    parked.result(5)

    def broken(*args, **kwargs):
        raise RuntimeError("catalog down")

    monkeypatch.setattr(catalog, "catalog_tables", broken)
    assert await data_overview(context, Identity("bob")) is None


def test_lumen_serve_without_a_model_has_no_chat_features(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "t.csv").write_text("a\n1\n")
    app = build_routes(["t.csv"], db_path=tmp_path / "dash.db")["/"]()
    assert app.home == "explore" and not app.agent_model
