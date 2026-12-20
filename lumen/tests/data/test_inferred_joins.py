import asyncio

import pytest

pytest.importorskip("duckdb")

from lumen.config import SOURCE_TABLE_SEPARATOR
from lumen.data.catalog import Metaset, TableCatalogEntry
from lumen.data.stats import (
    ColumnStats, DuckDBStatsAdapter, TableStats, get_adapter, infer_references,
    render_column,
)
from lumen.sources.duckdb import DuckDBSource


@pytest.fixture
def shop():
    """Tables related only by naming convention: no foreign key is declared."""
    source = DuckDBSource(uri=":memory:")
    conn = source._connection
    conn.execute("CREATE TABLE customers AS SELECT i AS id, 'c' || i AS name, ['east', 'west'][1 + i % 2] AS region FROM range(1, 51) t(i)")
    conn.execute("CREATE TABLE products AS SELECT 'P' || i AS code, 'product ' || i AS title FROM range(1, 21) t(i)")
    conn.execute("CREATE TABLE coupons AS SELECT 'K' || i AS code FROM range(1, 6) t(i)")
    conn.execute("CREATE TABLE stores AS SELECT i AS id, ['east', 'west', 'north'][1 + i % 3] AS region FROM range(1, 10) t(i)")
    conn.execute("""
        CREATE TABLE orders AS SELECT
            i AS id, 1 + i % 50 AS customer_id, 'P' || (1 + i % 20) AS product_code,
            'K' || (1 + i % 10) AS coupon_code, 1 + i % 9 AS quantity, 2000 + i % 20 AS year
        FROM range(1, 401) t(i)
    """)
    source.tables = {t: f"SELECT * FROM {t}" for t in ("customers", "products", "coupons", "stores", "orders")}
    yield source
    source.close()


def computed(store, source):
    return {table: store.compute(source, table) for table in source.tables}


def refs(stats):
    return {
        f"{table}.{col.name}": (col.references, col.references_inferred)
        for table, s in stats.items() for col in s.columns if col.references
    }


def test_joins_are_inferred_from_names_and_confirmed_by_values(shop, table_stats_store):
    stats = computed(table_stats_store, shop)
    found = table_stats_store.infer_references(shop, list(shop.tables))
    assert refs(stats) == {
        "orders.customer_id": ("customers.id", True),
        "orders.product_code": ("products.code", True),
    }
    assert {(r.table, r.column): r.containment for r in found} == {
        ("orders", "customer_id"): 1.0, ("orders", "product_code"): 1.0,
    }


def test_no_join_from_a_table_own_id_low_containment_or_to_a_repeated_column(shop, table_stats_store):
    stats = computed(table_stats_store, shop)
    table_stats_store.infer_references(shop, list(shop.tables))
    orders = stats["orders"]
    # Half of the coupon codes are not coupons.
    assert orders.column("coupon_code").references is None
    # orders.id and stores.id are dense 1..N integers inside customers.id.
    assert orders.column("id").references is None
    assert stats["stores"].column("id").references is None
    # A shared name to a column that repeats its values is no key.
    assert stats["customers"].column("region").references is None
    assert stats["stores"].column("region").references is None


def test_a_declared_reference_is_never_replaced(shop, table_stats_store):
    stats = computed(table_stats_store, shop)
    col = stats["orders"].column("customer_id")
    col.references = "accounts.id"
    table_stats_store.infer_references(shop, list(shop.tables))
    assert (col.references, col.references_inferred) == ("accounts.id", False)


def test_an_inferred_reference_that_no_longer_holds_is_cleared(shop, table_stats_store):
    stats = computed(table_stats_store, shop)
    col = stats["orders"].column("coupon_code")
    col.references, col.references_inferred = "coupons.code", True
    table_stats_store.infer_references(shop, list(shop.tables))
    assert (col.references, col.references_inferred) == (None, False)


def test_an_inferred_reference_to_a_table_no_longer_cached_is_cleared(shop, table_stats_store):
    stats = computed(table_stats_store, shop)
    table_stats_store.infer_references(shop, list(shop.tables))
    table_stats_store.invalidate(shop, "customers")
    table_stats_store.infer_references(shop, ["orders"])
    col = stats["orders"].column("customer_id")
    assert (col.references, col.references_inferred) == (None, False)
    assert stats["orders"].column("product_code").references == "products.code"
    for table in ("products", "coupons", "stores"):
        table_stats_store.invalidate(shop, table)
    table_stats_store.infer_references(shop, ["orders"])
    assert stats["orders"].column("product_code").references is None


def test_checks_are_cached_across_calls(shop, table_stats_store):
    stats = computed(table_stats_store, shop)
    adapter = get_adapter(shop)
    calls = []
    execute = adapter.execute
    adapter.execute = lambda sql, params=None, timeout=None: calls.append(sql) or execute(sql, params, timeout)
    checked = {}
    first = infer_references(adapter, stats, checked=checked)
    n = len(calls)
    assert n > 0
    assert infer_references(adapter, stats, checked=checked) == first
    assert len(calls) == n


def test_peers_are_the_cached_tables_of_the_source(shop, table_stats_store):
    stats = computed(table_stats_store, shop)
    # Asked about one table, it still finds the join to another cached one.
    table_stats_store.infer_references(shop, ["orders"])
    assert stats["orders"].column("customer_id").references == "customers.id"


def test_ensure_infers_joins(shop, table_stats_store):
    async def run():
        return await table_stats_store.ensure(shop, list(shop.tables), timeout=30)

    stats = asyncio.run(run())
    assert stats["orders"].column("product_code").references == "products.code"
    assert stats["orders"].column("product_code").references_inferred


def test_remote_engines_run_no_join_checks(shop, table_stats_store, monkeypatch):
    stats = computed(table_stats_store, shop)
    monkeypatch.setattr(DuckDBStatsAdapter, "local", False)
    monkeypatch.setattr(DuckDBStatsAdapter, "execute", lambda *args, **kwargs: pytest.fail("queried a remote engine"))
    assert table_stats_store.infer_references(shop, list(shop.tables)) == []
    assert asyncio.run(table_stats_store.ensure(shop, list(shop.tables), timeout=30)).keys() == stats.keys()
    assert refs(stats) == {}


def test_a_call_that_does_not_wait_returns_while_another_runs(shop, table_stats_store):
    stats = computed(table_stats_store, shop)
    table_stats_store.infer_references(shop, ["orders"])
    lock = next(iter(table_stats_store._join_locks.values()))
    with lock:
        assert table_stats_store.infer_references(shop, ["orders"], wait=False) == []
    assert table_stats_store.infer_references(shop, ["orders"], wait=False)
    assert stats["orders"].column("customer_id").references == "customers.id"


def test_the_prompt_and_drawer_name_no_join_to_a_table_the_reader_cannot_see(shop, table_stats_store):
    pytest.importorskip("panel_flowdash")
    from lumen.flowdash.catalog import table_detail

    computed(table_stats_store, shop)
    table_stats_store.infer_references(shop, list(shop.tables))

    def listing(*tables):
        catalog = {
            f"shop{SOURCE_TABLE_SEPARATOR}{t}": TableCatalogEntry(f"shop{SOURCE_TABLE_SEPARATOR}{t}", 1.0, [], source=shop)
            for t in tables
        }
        meta = Metaset(query=None, catalog=catalog)
        meta.stats = {slug: table_stats_store.get(shop, slug_table) for slug, slug_table in zip(catalog, tables, strict=True)}
        return meta.table_detail(f"shop{SOURCE_TABLE_SEPARATOR}orders")

    assert "-> customers.id (inferred)" in listing("orders", "customers")
    assert "customers" not in listing("orders", "products")
    assert "-> products.code (inferred)" in listing("orders", "products")

    def drawer(visible):
        detail = table_detail(shop, "orders", include_sample=False, visible=visible)
        return {c.name: (c.references, c.references_inferred) for c in detail.columns if c.references}

    assert drawer(None) == {"customer_id": ("customers.id", True), "product_code": ("products.code", True)}
    assert drawer({"orders", "products"}) == {"product_code": ("products.code", True)}


def test_the_prompt_and_drawer_name_no_declared_join_to_a_table_the_reader_cannot_see(shop, table_stats_store):
    pytest.importorskip("panel_flowdash")
    from lumen.flowdash.catalog import table_detail

    stats = computed(table_stats_store, shop)
    stats["orders"].column("customer_id").references = "customers.id"
    catalog = {
        f"shop{SOURCE_TABLE_SEPARATOR}orders": TableCatalogEntry(f"shop{SOURCE_TABLE_SEPARATOR}orders", 1.0, [], source=shop)
    }
    meta = Metaset(query=None, catalog=catalog)
    meta.stats = {f"shop{SOURCE_TABLE_SEPARATOR}orders": table_stats_store.get(shop, "orders")}
    assert "customers" not in meta.table_detail(f"shop{SOURCE_TABLE_SEPARATOR}orders")

    def drawer(visible):
        detail = table_detail(shop, "orders", include_sample=False, visible=visible)
        return {c.name: c.references for c in detail.columns if c.name == "customer_id" and c.references}

    assert drawer(None) == {"customer_id": "customers.id"}
    assert drawer({"orders", "CUSTOMERS"}) == {"customer_id": "customers.id"}
    assert drawer({"orders", "products"}) == {}


@pytest.fixture
def airports():
    source = DuckDBSource(uri=":memory:")
    conn = source._connection
    conn.execute("CREATE TABLE airports AS SELECT * FROM (VALUES ('EWR', 'Newark'), ('JFK', 'Kennedy'), ('LGA', 'LaGuardia'), ('BOS', 'Logan')) t(faa, name)")
    conn.execute("CREATE TABLE flights AS SELECT ['EWR', 'JFK', 'LGA'][1 + i % 3] AS origin, ['BOS', 'JFK', 'SFO'][1 + i % 3] AS dest FROM range(30) t(i)")
    source.tables = {t: f"SELECT * FROM {t}" for t in ("airports", "flights")}
    yield source
    source.close()


def test_text_columns_join_by_their_values_on_local_engines(airports, table_stats_store):
    stats = computed(table_stats_store, airports)
    table_stats_store.infer_references(airports, list(airports.tables))
    # Two of three destinations are airports, too few to infer a join.
    assert refs(stats) == {"flights.origin": ("airports.faa", True)}


def test_text_columns_are_not_probed_by_value_on_remote_engines(airports, table_stats_store):
    stats = computed(table_stats_store, airports)
    adapter = get_adapter(airports)
    adapter.local = False
    assert infer_references(adapter, stats) == []


def test_plural_and_compound_table_names():
    def table(name, *columns, rows=100):
        return TableStats(table=name, rows=rows, columns=list(columns))

    customer_id = ColumnStats("CustomerID", type="INTEGER", kind="numeric")
    item_no = ColumnStats("item_no", type="INTEGER", kind="numeric")
    stats = {
        "sales": table("sales", customer_id, item_no),
        "Customers.csv": table("Customers.csv", ColumnStats("id", type="INTEGER", kind="numeric", primary_key=True)),
        "order_items": table("order_items", ColumnStats("item_no", type="INTEGER", kind="numeric", primary_key=True)),
    }

    class Adapter:
        dialect = "duckdb"
        local = False

        def params(self, table):
            return None

        def relation(self, table):
            return table

        def limit(self, sql, rows):
            return f"{sql} LIMIT {rows}"

        def alias(self, name):
            return f"AS {name}"

        def execute(self, sql, params=None, timeout=None):
            import pandas as pd
            return pd.DataFrame({"n": [10], "hits": [10]})

    infer_references(Adapter(), stats)
    assert (customer_id.references, item_no.references) == ("Customers.csv.id", "order_items.item_no")


def test_inferred_references_are_marked_in_the_prompt_and_the_drawer():
    pytest.importorskip("panel_flowdash")
    from lumen.flowdash.catalog import ColumnInfo
    from lumen.flowdash.catalog_admin import _columns_html

    col = ColumnStats("customer_id", type="INTEGER", references="customers.id", references_inferred=True)
    assert render_column(col, detail="types") == "customer_id INTEGER -> customers.id (inferred)"
    declared = ColumnStats("customer_id", type="INTEGER", references="customers.id")
    assert render_column(declared, detail="types") == "customer_id INTEGER -> customers.id"
    html = _columns_html([
        ColumnInfo("customer_id", references="customers.id", references_inferred=True),
        ColumnInfo("store_id", references="stores.id"),
    ])
    assert html.count('class="badge inferred"') == 1
