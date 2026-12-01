"""Lumen's Ask home: the data chips it offers, a chat's scope and the questions it suggests."""
import inspect

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("panel_flowdash.home")

from panel_flowdash.auth import Identity, Permission
from panel_flowdash.home import DataAction, read_chips, read_questions

from lumen.flowdash import CATALOG_KEY, Catalog
from lumen.flowdash.access import ADMIN_KEY, IDENTITY_KEY
from lumen.flowdash.app import build_routes
from lumen.flowdash.home import (
    Scope, chip_id, data_chips, heuristic_questions, parse_chip_id,
    table_columns, table_questions,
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
    return {
        SOURCES_KEY: {"energy": energy, "shop": other},
        CATALOG_KEY: Catalog(
            hidden={"energy": frozenset({"secret"})},
            table_access={"shop": {"sales": Permission(allow_users=frozenset({"alice"}))}},
        ),
        IDENTITY_KEY: Identity("bob"),
        ADMIN_KEY: False,
    }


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
    assert table_questions("fleet", columns) == ["Capacity mw over time", "Capacity mw by state", "Show fleet"]
    assert table_columns(energy, "fleet") is columns


async def test_suggestions_ask_about_each_picked_table_first(context):
    questions = await heuristic_questions([{"id": "energy::fleet"}, {"id": "energy::codes"}], context)
    assert questions[:2] == ["Capacity mw over time in fleet", "Show codes"]
    assert read_questions(questions) == questions[:4]
    assert await heuristic_questions([{"id": "energy::codes"}], context) == ["Show codes"]


async def test_suggestions_without_chips_use_the_first_tables_offered(context):
    assert (await heuristic_questions([], context))[0] == "Capacity mw over time in fleet"


async def test_lumen_serve_opens_on_ask_with_the_sessions_chips_and_suggestions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "turbines.csv").write_text("p_name,t_state,p_year,p_cap\nAlta,CA,2010,6\nRoscoe,TX,2012,4\n")
    app = build_routes(["turbines.csv"], db_path=tmp_path / "dash.db")["/"]()
    assert app.home == "explore" and app.chats
    assert app.data_chips(app._identity) == [{"id": "turbines::turbines", "label": "turbines", "group": "turbines"}]
    assert inspect.iscoroutinefunction(app.suggest_questions)
    assert await app.suggest_questions([]) == ["P cap over time", "P cap by t state", "Show turbines"]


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

        def offered(self, app):
            return self._offered

    class App:
        def __init__(self, admin=False):
            self.admin = admin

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
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE plants (state TEXT, capacity_mw REAL)")
        conn.executemany("INSERT INTO plants VALUES (?, ?)", [("CA", 6.0), ("TX", 4.5), ("CA", 1.0)])
    context[SOURCES_KEY]["warehouse"] = SQLAlchemySource(url=f"sqlite:///{path}")
    assert await heuristic_questions([{"id": "warehouse::plants"}], context) == [
        "Capacity mw by state", "Show plants",
    ]


async def test_a_failing_or_slow_source_drops_only_its_own_suggestions(context, monkeypatch):
    import threading

    from lumen.flowdash import home

    shop = context[SOURCES_KEY]["shop"]
    def down(*args, **kwargs):
        raise RuntimeError("warehouse down")

    monkeypatch.setattr(shop, "get_schema", down)
    chips = [{"id": "shop::sales"}, {"id": "energy::codes"}]
    assert await heuristic_questions(chips, context) == ["Show codes"]

    release = threading.Event()
    calls = []

    def slow(*args, **kwargs):
        calls.append(args)
        release.wait(5)
        return {"amount": {"type": "integer"}, "__len__": 1}

    monkeypatch.setattr(shop, "get_schema", slow)
    monkeypatch.setattr(home, "SOURCE_TIMEOUT", 0.2)
    try:
        assert await heuristic_questions(chips, context) == ["Show codes"]
        assert await heuristic_questions(chips, context) == ["Show codes"]
        assert len(calls) == 1
        parked = home._IN_FLIGHT[("columns", id(shop), ("sales",))]
    finally:
        release.set()
    parked.result(5)
    assert await heuristic_questions(chips, context) == ["Show sales", "Show codes"]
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
    assert await heuristic_questions([{"id": "shop"}, {"id": "energy::codes"}], context) == ["Show codes"]


async def test_a_source_that_cannot_be_listed_keeps_its_tables_picked_by_name(context, monkeypatch):
    from lumen.flowdash import home

    def broken(*args, **kwargs):
        raise RuntimeError("no access check")

    monkeypatch.setattr(home, "chip_tables", broken)
    chips = [{"id": "energy"}, {"id": "energy::codes"}]
    assert await heuristic_questions(chips, context) == ["Show codes"]
