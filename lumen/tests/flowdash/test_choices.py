import asyncio
import datetime as dt
import time

import pandas as pd
import pytest

pytest.importorskip("duckdb")

import panel as pn

from panel_flowdash import FlowDash, columns_of, config_choices
from panel_flowdash.agent import DashboardOps
from panel_flowdash.ui.status_bar import select_on_canvas

from lumen.flowdash import (
    COMPONENTS, FILTER_ID, PIPELINE_TYPE, SOURCE_ALIASES_KEY, SOURCE_ID,
    SOURCES_KEY, SQL_ID, TABLE_ID, choices as lumen_choices,
)
from lumen.flowdash.choices import (
    pipeline_column_types, source_presets, table_presets,
)
from lumen.flowdash.nodes import table_pipeline
from lumen.sources.base import InMemorySource
from lumen.sources.duckdb import DuckDBSource
from lumen.tests.offloop import Gate, returns_while_held, runs_off_the_loop
from lumen.transforms.sql import SQLGroupBy, SQLLimit

from .util import wait_for

TABLES = {
    "sales": (
        "SELECT * FROM (VALUES ('A', 10, 1.5, TRUE, TIMESTAMP '2020-01-01', DATE '2020-01-02')) "
        "AS t(category, amount, price, paid, sold_at, sold_on)"
    ),
    "regions": "SELECT * FROM (VALUES ('A', 'North')) AS t(category, region)",
}


@pytest.fixture
def source():
    source = DuckDBSource(uri=":memory:", tables=TABLES)
    yield source
    source.close()


def dashboard(source, *sources):
    refs = {"data": source, **{f"data_{i + 2}": s for i, s in enumerate(sources)}}
    editor = FlowDash(components=COMPONENTS, context={SOURCES_KEY: refs}, notifications=False)
    ops = DashboardOps(editor)
    ops.add_node(SOURCE_ID, {"ref": "data"}, name="data")
    ops.add_node(TABLE_ID, {}, name="table")
    ops.connect("data.source", "table.source")
    return ops


def test_pipeline_columns_have_types_without_fetching_rows(source):
    pipeline = table_pipeline(source, "sales")
    assert pipeline_column_types(pipeline) == {
        "category": "string", "amount": "integer", "price": "number", "paid": "boolean",
        "sold_at": "datetime", "sold_on": "datetime",
    }
    assert columns_of(pipeline, PIPELINE_TYPE)[0] == ("category", "string")


async def test_source_node_offers_the_host_refs(source):
    ops = dashboard(source, DuckDBSource(uri=":memory:", tables=TABLES))
    choices = await config_choices.node_choices(ops.editor, ops.instance_id("data"))
    assert choices["ref"].values() == ["data", "data_2"]


async def test_source_node_offers_the_alias_it_names_a_source_by(source):
    context = {SOURCES_KEY: {"sales": source}, SOURCE_ALIASES_KEY: {"data": "sales"}}
    ops = DashboardOps(FlowDash(components=COMPONENTS, context=context, notifications=False))
    ops.add_node(SOURCE_ID, {"ref": "data"}, name="old")
    ops.add_node(SOURCE_ID, {"ref": "sales"}, name="new")
    old = await config_choices.node_choices(ops.editor, ops.instance_id("old"))
    new = await config_choices.node_choices(ops.editor, ops.instance_id("new"))
    assert old["ref"].values() == ["sales", "data"]
    assert new["ref"].values() == ["sales"]


async def test_table_node_offers_the_tables_of_its_source(source):
    ops = dashboard(source)
    choices = await config_choices.node_choices(ops.editor, ops.instance_id("table"))
    assert choices["table"].values() == ["regions", "sales"]


async def test_table_node_offers_only_the_refs_without_a_source(source):
    ops = dashboard(source)
    ops.disconnect("data.source", "table.source")
    choices = await config_choices.node_choices(ops.editor, ops.instance_id("table"))
    assert list(choices) == ["ref"]
    assert choices["ref"].values() == ["data"]


async def test_table_node_offers_the_tables_of_the_source_its_ref_names(source):
    other = DuckDBSource(uri=":memory:", tables={"plants": "SELECT 1 AS x"})
    editor = FlowDash(components=COMPONENTS, context={SOURCES_KEY: {"shop": source, "energy": other}},
                      notifications=False)
    ops = DashboardOps(editor)
    ops.add_node(TABLE_ID, {"ref": "energy"}, name="table")
    choices = await config_choices.node_choices(editor, ops.instance_id("table"))
    assert choices["ref"].values() == ["energy", "shop"]
    assert choices["table"].values() == ["plants"]


async def test_filter_node_offers_the_columns_of_its_pipeline(source):
    ops = dashboard(source)
    ops.set_config("table", {"table": "sales"})
    ops.add_node(FILTER_ID, {}, name="filter")
    ops.connect("table.pipeline", "filter.pipeline")
    choices = await config_choices.node_choices(ops.editor, ops.instance_id("filter"))
    assert choices["field"].values() == ["category", "amount", "price", "paid", "sold_at", "sold_on"]
    assert choices["field"].types == {
        "category": "string", "amount": "integer", "price": "number",
        "paid": "boolean", "sold_at": "datetime", "sold_on": "datetime",
    }


async def test_inspector_shows_the_tables_as_a_dropdown(source):
    ops = dashboard(source)
    editor = ops.editor
    node = ops.instance_id("table")
    select_on_canvas(editor._flow, node_id=node)
    table = await wait_for(lambda: next((
        widget for widget in pn.ui.Column(*editor._inspector._body).select(pn.ui.Select)
        if widget.label == "Table"
    ), None))
    assert list(table.options.values()) == ["", "regions", "sales"]
    table.value = "sales"
    await wait_for(lambda: editor.node_component(node).table == "sales")


def test_presets_list_each_source_and_table(source):
    other = DuckDBSource(uri=":memory:", tables={"plants": "SELECT 1 AS x"})
    context = {SOURCES_KEY: {"shop": source, "energy": other}}
    assert [p["title"] for p in source_presets(context)] == ["shop (source)", "energy (source)"]
    assert source_presets(context)[0]["config"] == {"ref": "shop"}
    assert source_presets(context)[0]["tooltip"] == "Source shop: regions, sales"
    tables = table_presets(context)
    assert [p["title"] for p in tables] == ["regions (shop)", "sales (shop)", "plants (energy)"]
    assert tables[1]["config"] == {"ref": "shop", "table": "sales"}
    assert tables[1]["tooltip"] == "Source shop, table sales"
    assert source_presets({}) == table_presets({}) == []


def test_a_table_preset_places_one_working_node(source):
    editor = FlowDash(components=COMPONENTS, context={SOURCES_KEY: {"shop": source}}, notifications=False)
    items = {item["label"]: item for group in editor._palette.items for item in group["items"]}
    assert items["sales (shop)"]["tooltip"] == "Source shop, table sales"

    editor._on_palette_clicked(items["sales (shop)"])
    ops = DashboardOps(editor)
    (table_node,) = (node["name"] for node in ops.nodes())
    assert ops.node_config(table_node) == {"ref": "shop", "table": "sales"}
    pipeline = ops.node_output(f"{table_node}.pipeline")
    assert pipeline.source is source and pipeline.table == "sales"


def test_a_table_preset_wired_to_a_source_node_reads_it(source):
    editor = FlowDash(components=COMPONENTS, context={SOURCES_KEY: {"shop": source}}, notifications=False)
    items = {item["label"]: item for group in editor._palette.items for item in group["items"]}

    editor._on_palette_clicked(items["shop (source)"])
    editor._on_palette_clicked(items["sales (shop)"])
    ops = DashboardOps(editor)
    source_node, table_node = (node["name"] for node in ops.nodes())
    assert ops.node_config(source_node) == {"ref": "shop"}
    ops.connect(f"{source_node}.source", f"{table_node}.source")
    assert ops.node_output(f"{source_node}.source") is source
    assert ops.node_output(f"{table_node}.pipeline").table == "sales"


def test_presets_read_each_sources_tables_once_until_it_reloads(source, monkeypatch):
    calls = []
    get_tables = DuckDBSource.get_tables
    monkeypatch.setattr(DuckDBSource, "get_tables", lambda self: calls.append(1) or get_tables(self))
    context = {SOURCES_KEY: {"shop": source}}
    for _ in range(3):
        table_presets(context)
        source_presets(context)
    assert len(calls) == 1
    # Reading a schema replaces the source's schema cache, which is no reload.
    source.get_schema("sales")
    read = len(calls)
    table_presets(context)
    assert len(calls) == read
    source.clear_cache()
    table_presets(context)
    assert len(calls) == read + 1
    source.tables = {**source.tables, "extra": "SELECT 1 AS x"}
    assert "extra (shop)" in [p["title"] for p in table_presets(context)]


def test_presets_name_tables_after_the_served_source(tmp_path, monkeypatch):
    from lumen.flowdash.app import resolve_sources, source_refs

    monkeypatch.chdir(tmp_path)
    (tmp_path / "turbines.csv").write_text("turbine,mw\na,1\n")
    (tmp_path / "plants.csv").write_text("plant,mw\nx,1\n")
    context = {SOURCES_KEY: source_refs(resolve_sources(["turbines.csv", "plants.csv"]))}
    assert [p["title"] for p in source_presets(context)] == ["local (source)"]
    assert source_presets(context)[0]["tooltip"] == "Source local: plants, turbines"
    assert [p["title"] for p in table_presets(context)] == ["plants (local)", "turbines (local)"]


def test_table_presets_name_the_file_a_numbered_table_reads(tmp_path, monkeypatch):
    from lumen.flowdash.app import resolve_sources, source_refs

    monkeypatch.chdir(tmp_path)
    for folder in ("x", "y"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "plants.csv").write_text("plant\nq\n")
    context = {SOURCES_KEY: source_refs(resolve_sources(["y/plants.csv", "x/plants.csv"]))}
    tooltips = {p["title"]: p["tooltip"] for p in table_presets(context)}
    assert tooltips == {
        "plants (local)": "Source local, table plants, file y/plants.csv",
        "plants_2 (local)": "Source local, table plants_2, file x/plants.csv",
    }


async def test_table_node_shows_its_ref_as_ignored_while_a_source_is_connected(source):
    ops = dashboard(source)
    choices = await config_choices.node_choices(ops.editor, ops.instance_id("table"))
    assert list(choices) == ["table"]
    ops.editor._apply_config_patch(ops.instance_id("table"), {"ref": "data"})
    choices = await config_choices.node_choices(ops.editor, ops.instance_id("table"))
    assert choices["ref"].labelled() == {"data (ignored while a source is connected)": "data"}
    assert choices["table"].values() == ["regions", "sales"]


ORDERS = (
    "SELECT * FROM (VALUES ('B', 1, TRUE, DATE '2020-01-01'), ('A', 2, FALSE, DATE '2020-01-02'), "
    "('B', 3, TRUE, DATE '2020-01-03'), (NULL, 2, NULL, NULL)) AS t(category, amount, paid, sold_on)"
)


class SlowSource(DuckDBSource):
    """A DuckDB source whose queries, once it has a ``gate``, block the thread they run on until it opens."""

    gate = None

    async def execute_with_timeout(self, sql_query, timeout, fetch=False):
        if self.gate:
            self.gate.hold()
        return await super().execute_with_timeout(sql_query, timeout, fetch)


def filter_dashboard(source, limit=None):
    ops = dashboard(source)
    ops.set_config("table", {"table": "orders", "limit": limit} if limit else {"table": "orders"})
    ops.add_node(FILTER_ID, {"field": "category"}, name="filter")
    ops.connect("table.pipeline", "filter.pipeline")
    return ops


@pytest.fixture
def orders():
    source = DuckDBSource(uri=":memory:", tables={"orders": ORDERS})
    yield source
    source.close()


async def value_choices(ops, name="filter", **kwargs):
    choices = await config_choices.node_choices(ops.editor, ops.instance_id(name), **kwargs)
    return choices["value"].values() if "value" in choices else None


async def test_filter_node_offers_the_distinct_values_of_its_field(orders):
    ops = filter_dashboard(orders, limit=1)
    assert await value_choices(ops) == ["A", "B"]
    ops.set_config("filter", {"field": "amount"})
    assert await value_choices(ops) == [1, 2, 3]
    ops.set_config("filter", {"field": "paid"})
    assert await value_choices(ops) == [False, True]


async def test_filter_value_choices_follow_upstream_filters(orders):
    ops = filter_dashboard(orders)
    ops.add_node(FILTER_ID, {"field": "amount"}, name="amount")
    ops.set_inputs("amount", {"value": [1, 3]})
    ops.disconnect("table.pipeline", "filter.pipeline")
    ops.connect("table.pipeline", "amount.pipeline")
    ops.connect("amount.filtered", "filter.pipeline")
    assert await value_choices(ops) == ["B"]


async def test_filter_offers_no_values_for_dates_or_too_many(orders, monkeypatch):
    ops = filter_dashboard(orders)
    ops.set_config("filter", {"field": "sold_on"})
    assert await value_choices(ops) is None
    monkeypatch.setattr(lumen_choices, "DISTINCT_LIMIT", 2)
    ops.set_config("filter", {"field": "amount"})
    assert await value_choices(ops) is None
    ops.set_config("filter", {"field": "category"})
    assert await value_choices(ops) == ["A", "B"]


async def test_filter_value_choices_are_read_once_per_pipeline(orders, monkeypatch):
    from lumen.flowdash import nodes

    ops = filter_dashboard(orders)
    calls = []
    execute = nodes.execute
    monkeypatch.setattr(nodes, "execute", lambda *args, **kw: calls.append(args[1]) or execute(*args, **kw))
    assert await value_choices(ops) == ["A", "B"]
    assert await value_choices(ops) == ["A", "B"]
    assert len(calls) == 1 and "DISTINCT" in calls[0]


async def test_filter_value_choices_from_rows_of_a_source_without_sql():
    frame = pd.DataFrame({"category": ["B", "A", None, "B"], "amount": [1, 2, 3, 4]})
    ops = filter_dashboard(InMemorySource(tables={"orders": frame}))
    assert await value_choices(ops) == ["A", "B"]


async def test_filter_value_choices_of_a_sql_result(orders):
    ops = dashboard(orders)
    ops.add_node(SQL_ID, {"sql": "SELECT category FROM orders WHERE amount > 1"}, name="query")
    ops.connect("data.source", "query.source")
    ops.add_node(FILTER_ID, {"field": "category"}, name="filter")
    ops.connect("query.pipeline", "filter.pipeline")
    assert await value_choices(ops) == ["A", "B"]


class TotalByPaid(SQLGroupBy):
    """A group-by whose input rows hold the columns its result lacks, as a metric's aggregation has."""

    def input_rows(self, field, sql_in):
        return sql_in if field in ("category", "amount", "paid") else None


async def test_filter_value_choices_of_a_field_only_the_aggregated_rows_have(orders):
    from lumen.pipeline import Pipeline

    # The result's schema, as a metric pipeline declares it.
    schema = {"paid": {"type": "boolean"}, "amount": {"type": "number"}}
    grouped = Pipeline(
        source=orders, table="orders", schema=schema, sql_transforms=[
            TotalByPaid(by=["paid"], aggregates={"SUM": "amount"}), SQLLimit(limit=1),
        ],
    )
    assert lumen_choices.distinct_values(grouped, "category") == ["A", "B"]
    assert lumen_choices.distinct_values(grouped, "unknown") is None
    plain = Pipeline(
        source=orders, table="orders", schema=schema,
        sql_transforms=[SQLGroupBy(by=["paid"], aggregates={"SUM": "amount"})],
    )
    assert lumen_choices.distinct_values(plain, "category") is None
    assert lumen_choices._read_distinct(grouped, "category", None) == ["A", "B"]


async def test_filter_value_choices_keep_the_event_loop_free():
    source = SlowSource(uri=":memory:", tables={"orders": ORDERS})
    ops = filter_dashboard(source)
    source.gate = gate = Gate()
    assert await runs_off_the_loop(value_choices(ops), gate) == ["A", "B"]


async def test_filter_value_choices_finish_after_the_inspector_stops_waiting():
    source = SlowSource(uri=":memory:", tables={"orders": ORDERS})
    ops = filter_dashboard(source)
    source.gate = gate = Gate()
    assert await returns_while_held(value_choices(ops, timeout=0.5), gate) is None
    deadline = time.monotonic() + 15
    while (values := await value_choices(ops, timeout=0.05)) is None:
        assert time.monotonic() < deadline, "the background read never finished"
        await asyncio.sleep(0.05)
    assert values == ["A", "B"]
    # A gate that never opens: the finished read is answered without querying again
    source.gate = held = Gate()
    assert await returns_while_held(value_choices(ops, timeout=0.05), held, entered=False) == ["A", "B"]
    assert held.threads == []


async def test_inspector_offers_the_filter_values_as_a_dropdown(orders):
    ops = filter_dashboard(orders)
    editor = ops.editor
    node = ops.instance_id("filter")
    select_on_canvas(editor._flow, node_id=node)
    await wait_for(lambda: [
        w for w in pn.ui.Column(*editor._inspector._body).select(pn.ui.Select)
        if list(w.options.values())[-2:] == ["A", "B"]
    ])


async def test_filter_value_choices_sort_text_naturally():
    frame = pd.DataFrame({"category": ["region_10", "Region_2", "region_1"], "amount": [1, 2, 3]})
    ops = filter_dashboard(InMemorySource(tables={"orders": frame}))
    assert await value_choices(ops) == ["region_1", "Region_2", "region_10"]


async def test_filter_offers_no_values_for_an_object_column_of_dates():
    frame = pd.DataFrame({"category": [dt.date(2020, 1, 2), dt.date(2020, 1, 1)], "amount": [1, 2]}, dtype=object)
    ops = filter_dashboard(InMemorySource(tables={"orders": frame}))
    assert await value_choices(ops) is None
