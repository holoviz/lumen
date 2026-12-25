"""Agent tests for find_tables(query), threshold switching, source types, access rules and 5,000-table recall."""

from __future__ import annotations

import os

from io import BytesIO
from types import SimpleNamespace

import pytest
import yaml

from panel_flowdash import AssetModel, FlowDash
from panel_flowdash.agent import DashboardOps
from panel_flowdash.auth import Identity, Permission
from panel_flowdash.home import DataChip, set_chat_scope
from pydantic_ai.messages import (
    ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart,
)
from pydantic_ai.models.function import FunctionModel

from lumen.agent import AgentSession, create_agent
from lumen.agent.data import (
    FIND_TABLES_INSTRUCTIONS, LOOKING_TOOLS, TABLE_SEARCH_THRESHOLD,
    data_toolset, find_tables, list_tables,
)
from lumen.agent.history import LOOKUP_TOOLS, SUPERSEDED
from lumen.agent.labels import TOOL_LABELS
from lumen.agent.notices import REFUSING_TOOLS
from lumen.agent.step_text import STEP_TEXT
from lumen.data.sharing import sharing
from lumen.documents.coords import quad
from lumen.documents.embeddings import SemanticIndex
from lumen.documents.index import PassageIndex
from lumen.documents.jobs import PDFTables
from lumen.documents.models import Page, PageGeometry
from lumen.documents.policy import Policy
from lumen.documents.table_cards import TableCardIndex, make_card_id
from lumen.documents.tables import annotate
from lumen.flowdash import (
    CATALOG_KEY, COMPONENTS, SOURCES_KEY, Catalog, bind_source,
)
from lumen.flowdash.access import IDENTITY_KEY, attach_access
from lumen.flowdash.documents import ProjectDocuments
from lumen.flowdash.home import chip_id
from lumen.flowdash.metadata import apply_descriptions
from lumen.flowdash.project import DOCUMENT_SESSION, load_project
from lumen.flowdash.table_cards import (
    TABLE_CARDS_KEY, TABLE_SEARCH_THRESHOLD_KEY, ProjectTableCards,
    build_source_table_cards, project_table_cards,
)
from lumen.flowdash.uploads import UPLOADS_KEY, Connection, Upload
from lumen.sources.base import Source
from lumen.sources.duckdb import DuckDBSource
from tests.evals.benchmark_table_cards import (
    ConceptCrossReranker, ConceptSpaceEncoder, build_synthetic_5000_project,
    evaluate_index,
)


def _ctx_for(editor: FlowDash):
    ops = DashboardOps(editor)
    return SimpleNamespace(deps=SimpleNamespace(ops=ops))


class _FakeWarehouseSource(Source):
    """Lightweight Source simulating a cloud warehouse with rich metadata."""

    source_type = 'snowflake'
    dialect = 'snowflake'
    account = 'acme-eu'
    database = 'ANALYTICS'
    schema = 'PUBLIC'

    def __init__(self, tables_meta: dict[str, dict], **params):
        super().__init__(metadata=tables_meta, **params)
        self._table_names = list(tables_meta)

    def get_tables(self):
        return list(self._table_names)

    def get(self, table, **query):
        raise NotImplementedError


def test_find_tables_registered_across_agent_metadata():
    assert 'find_tables' in data_toolset().tools
    assert 'find_tables' in LOOKING_TOOLS
    assert 'find_tables' in LOOKUP_TOOLS
    assert 'find_tables' in TOOL_LABELS
    assert 'find_tables' in STEP_TEXT
    assert 'find_tables' in REFUSING_TOOLS
    assert TOOL_LABELS['find_tables']({'query': 'power outages'}) == 'Search tables for power outages'
    assert STEP_TEXT['find_tables']({'query': 'power outages'}, '').title == 'Searched the tables'


def test_source_cards_cover_database_warehouse_upload_and_web_origins():
    db = DuckDBSource(
        uri=':memory:',
        tables={
            'orders': "SELECT 1 AS order_id, 49.50 AS total_usd, 'paid' AS status",
        },
    )
    wh = _FakeWarehouseSource({
        'grid_outages': {
            'description': 'Utility substation blackouts and restoration times',
            'rows': 4200,
            'columns': {
                'utility_code': {'data_type': 'VARCHAR', 'description': 'Provider code', 'samples': ['PGE', 'CONED']},
                'outage_minutes': {'data_type': 'DOUBLE', 'unit': 'min', 'description': 'Outage duration', 'stats': '1..900'},
            },
        },
    })
    upload_src = DuckDBSource(uri=':memory:', tables={'q4_travel': "SELECT 'FRA-JFK' AS route, 620.0 AS fare_eur"})
    web_src = DuckDBSource(
        uri=':memory:',
        tables={'lithium_output': "SELECT 'Chile' AS country, 44000 AS output_tonnes"},
        metadata={'lithium_output': {'url': 'https://user:pw@minerals.usgs.gov/lithium.html?key=secret'}},
    )

    uploads_stub = SimpleNamespace(
        uploads=[Upload(ref='travel_up', filename='Q4_Travel.xlsx', format='xlsx', tables=['q4_travel'], uploaded_at='2026-01-01', size=1024, sheet='Airfare')],
        connections=[Connection(ref='web_usgs', location='https://user:pw@minerals.usgs.gov/lithium.html?key=secret', added_by='alice', added_at='2026-01-01')],
    )
    context = {UPLOADS_KEY: uploads_stub}

    db_card, = build_source_table_cards(db, 'db', context=context)
    assert db_card.origin.kind == 'database'
    assert any(c.name == 'total_usd' and c.unit == 'USD' for c in db_card.columns)
    assert any(c.name == 'status' and 'paid' in c.samples for c in db_card.columns)

    wh_card, = build_source_table_cards(wh, 'wh', context=context)
    assert wh_card.origin.kind == 'warehouse'
    assert 'snowflake/acme-eu/ANALYTICS/PUBLIC' in wh_card.origin.connection
    assert wh_card.columns[1].unit == 'min'
    assert 'PGE' in wh_card.columns[0].samples

    up_card, = build_source_table_cards(upload_src, 'travel_up', context=context)
    assert up_card.origin.kind == 'upload'
    assert up_card.origin.file == 'Q4_Travel.xlsx'
    assert 'Airfare' in up_card.origin.label

    web_card, = build_source_table_cards(web_src, 'web_usgs', context=context)
    assert web_card.origin.kind == 'web'
    assert web_card.origin.url == 'https://minerals.usgs.gov/lithium.html'
    assert 'secret' not in web_card.origin.url and 'pw' not in web_card.origin.url

    db.close()
    upload_src.close()
    web_src.close()


async def test_find_tables_refreshes_on_schema_and_description_changes():
    source = DuckDBSource(uri=':memory:')
    source.connection.execute("CREATE TABLE shipments (id INTEGER, weight_kg DOUBLE, carrier VARCHAR)")
    source.connection.execute("INSERT INTO shipments VALUES (1, 42.5, 'DHL')")
    editor = FlowDash(components=COMPONENTS, notifications=False, history=False)
    bind_source(editor, source, 'ops')
    ctx = _ctx_for(editor)
    try:
        r1 = await find_tables(ctx, 'cargo weight kg')
        assert 'shipments' in r1 and 'unit=kg' in r1

        # Add a new table -> refreshed automatically on next find_tables call.
        source.connection.execute("CREATE TABLE solar_inverters (site VARCHAR, peak_mw DOUBLE)")
        source.connection.execute("INSERT INTO solar_inverters VALUES ('Mojave', 120.5)")
        source.clear_cache()
        r2 = await find_tables(ctx, 'solar inverter MW')
        assert 'solar_inverters' in r2 and 'unit=MW' in r2

        # Add a new column -> schema change detected and indexed.
        source.connection.execute("ALTER TABLE solar_inverters ADD COLUMN curtailment_mwh DOUBLE")
        source.clear_cache()
        r3 = await find_tables(ctx, 'curtailment MWh')
        assert 'solar_inverters' in r3

        # Update description via apply_descriptions -> refreshed immediately.
        apply_descriptions(source, 'shipments', 'Cold chain refrigerated vaccine freight consignments')
        r4 = await find_tables(ctx, 'refrigerated vaccine freight')
        assert 'shipments' in r4

        # Drop table -> removed from search results.
        source.connection.execute('DROP TABLE solar_inverters')
        source.clear_cache()
        r5 = await find_tables(ctx, 'solar inverter curtailment')
        assert 'solar_inverters' not in r5
    finally:
        editor.dispose()
        source.close()


async def test_find_tables_enforces_access_catalog_scope_and_sharing(monkeypatch):
    public_src = DuckDBSource(
        uri=':memory:',
        tables={
            'orders': "SELECT 1 AS id, 50.0 AS amount_usd, 'alice@example.com' AS customer_email",
            'salaries': "SELECT 1 AS emp_id, 180000 AS salary_usd, 'exec' AS band",
            'hidden_audit': "SELECT 1 AS id, 'audit_token' AS event",
        },
    )
    secret_src = DuckDBSource(uri=':memory:', tables={'board_compensation': "SELECT 1 AS id, 950000 AS bonus_usd"})

    catalog = Catalog(
        source_access={'secret': Permission.from_spec(allow_users=['alice'])},
        table_access={'public': {'salaries': Permission.from_spec(allow_users=['alice'])}},
        hidden={'public': frozenset({'hidden_audit'})},
    )

    def make_editor(user: str):
        ed = FlowDash(components=COMPONENTS, notifications=False, history=False)
        ed.context[CATALOG_KEY] = catalog
        ed.context[IDENTITY_KEY] = Identity(user=user)
        bind_source(ed, public_src, 'public')
        bind_source(ed, secret_src, 'secret')
        return ed

    alice_ed = make_editor('alice')
    bob_ed = make_editor('bob')
    try:
        # Share the same ProjectTableCards index across both sessions to prove per-user filtering!
        shared_cards = project_table_cards(alice_ed.context)
        bob_ed.context[TABLE_CARDS_KEY] = shared_cards

        alice_res = await find_tables(_ctx_for(alice_ed), 'salary bonus compensation USD')
        assert 'salaries' in alice_res and 'board_compensation' in alice_res
        # Turned-off catalog table is never returned to the assistant even for alice.
        assert 'hidden_audit' not in await find_tables(_ctx_for(alice_ed), 'hidden audit event')

        # Bob cannot see salaries or board_compensation even though both are in the shared index!
        bob_res = await find_tables(_ctx_for(bob_ed), 'salary bonus compensation USD')
        assert 'salaries' not in bob_res and 'board_compensation' not in bob_res

        # Chat scope restricts find_tables strictly to scoped tables.
        bob_ed.dashboard = AssetModel(asset_id='chat', user_id='bob', title='Orders', kind='chat')
        set_chat_scope(bob_ed.dashboard, [DataChip(id=chip_id('public', 'orders'), label='orders')])
        bob_ops = DashboardOps(bob_ed)
        scoped = await find_tables(SimpleNamespace(deps=SimpleNamespace(ops=bob_ops)), 'orders amount USD')
        assert 'orders' in scoped and 'salaries' not in scoped

        # Data sharing: mask_pii hides email sample values; share='none' hides all samples.
        monkeypatch.setattr(sharing, 'mask_pii', True)
        masked = await find_tables(_ctx_for(alice_ed), 'orders customer email')
        assert 'alice@example.com' not in masked

        monkeypatch.setattr(sharing, 'share', 'none')
        no_samples = await find_tables(_ctx_for(alice_ed), 'orders amount')
        assert 'e.g.' not in no_samples
    finally:
        alice_ed.dispose()
        bob_ed.dispose()
        public_src.close()
        secret_src.close()


async def test_find_tables_includes_authorized_dx33_document_tables(tmp_path):
    if os.name != 'posix':
        pytest.skip('Document storage requires POSIX')
    from lumen.tests.flowdash.test_documents import app as make_app

    root = tmp_path / 'docs'
    root.mkdir()
    cfg = tmp_path / 'flowdash.yaml'
    cfg.write_text(yaml.safe_dump({
        'general': {'admins': ['auth:alice']},
        'documents': {
            'project_id': 'docsearch', 'storage': str(tmp_path / 'private'), 'image': 'b' * 64,
            'access': {'allow_users': ['alice', 'bob', 'carol']}, 'roots': {'docs': str(root)},
        },
    }))
    service = ProjectDocuments(load_project(cfg))

    def connect(user):
        host = make_app(user, admin=user == 'alice')
        host.editor = FlowDash(components=COMPONENTS, notifications=False, history=False)
        host.editor.context[SOURCES_KEY] = {}
        attach_access(host)
        service.attach(host, None)
        return host

    alice = connect('alice')
    bob = connect('bob')
    carol = connect('carol')
    try:
        col = alice.editor.context[DOCUMENT_SESSION].create_collection()
        # Grant bob + assistant access; carol has NO access.
        alice.editor.context[DOCUMENT_SESSION].set_policy(col, Policy(frozenset({'bob'}), assistant=True))
        index = PassageIndex(alice.editor.context[DOCUMENT_SESSION]._store)
        profile = PDFTables(launcher=alice.editor.context[DOCUMENT_SESSION]._rights.settings.launcher).profile

        def extract(stream, version):
            geom = PageGeometry((0, 0, 400, 200), (0, 0, 400, 200), 0, 1)
            heading = 'Battery Cobalt Refinery Capacity\r\n'
            rows = (('Region', 'Capacity (kt)'), ('Finland', '18.5'), ('Canada', '12.0'))
            text = heading
            glyphs = [quad((10 + i, 180, 11 + i, 190)) for i in range(len(heading))]
            grid = []
            for r_i, row in enumerate(rows):
                for c_i, val in enumerate(row):
                    x, y = 100 * c_i, 40 + 30 * r_i
                    grid.append([x, y, x + 100, y + 30])
                    text += val + ' '
                    glyphs.extend(quad((x + k, 180 - y, x + k + 1, 185 - y)) for k in range(len(val)))
                    glyphs.append(None)
            page = Page(version.document_id, version.version, version.extraction_id, 1, 1, geom, 'ok', text, tuple(glyphs))
            yield annotate(page, {'method': 'ruled', 'grids': [grid]})

        version = index.publish(
            alice.editor.context[DOCUMENT_SESSION]._store.prepare(col, 'cobalt.pdf'),
            BytesIO(b'%PDF'), title='Cobalt-2025.pdf', parser_profile=profile, extract=extract,
        )
        review, = alice.editor.context[DOCUMENT_SESSION].tables.candidates(version.document_id)
        pub = alice.editor.context[DOCUMENT_SESSION].tables.publish(
            review, 'Cobalt Smelters', (('Region', 'text'), ('Capacity (kt)', 'decimal')),
        )

        # Bob (authorized + assistant=True) finds the published document table via its heading & PDF origin!
        bob_res = await find_tables(_ctx_for(bob.editor), 'battery cobalt refinery kt')
        assert 'cobalt_smelters' in bob_res
        assert 'Cobalt-2025.pdf' in bob_res
        assert 'Battery Cobalt Refinery Capacity' in bob_res

        # Carol (not in readers) gets ZERO hits!
        carol_res = await find_tables(_ctx_for(carol.editor), 'battery cobalt refinery kt')
        assert 'cobalt_smelters' not in carol_res

        # Turning assistant=False hides the card from the assistant even for bob!
        alice.editor.context[DOCUMENT_SESSION].set_policy(col, Policy(frozenset({'bob'}), assistant=False))
        # Note: changing policy withdraws document_tables via trigger too!
        bob_after = await find_tables(_ctx_for(bob.editor), 'battery cobalt refinery kt')
        assert 'cobalt_smelters' not in bob_after
        assert pub.ref not in bob.editor.context[SOURCES_KEY]
    finally:
        for h in (alice, bob, carol):
            h.editor.context[DOCUMENT_SESSION].close()
            h.editor.dispose()


async def test_agent_threshold_switches_from_list_tables_to_find_tables():
    """Below threshold: no find_tables tool or prompt overhead. Above threshold: find_tables offered and list_tables stays compact."""
    small = DuckDBSource(uri=':memory:', tables={f't_{i}': f'SELECT {i} AS x' for i in range(TABLE_SEARCH_THRESHOLD)})
    large = DuckDBSource(
        uri=':memory:',
        tables={
            **{f'metric_{i:02d}': f'SELECT {i} AS val' for i in range(TABLE_SEARCH_THRESHOLD)},
            'grid_outages': "SELECT 'PGE' AS utility, 42.5 AS outage_minutes",
        },
        metadata={'grid_outages': {'description': 'Electric utility blackout durations in minutes'}},
    )

    small_seen = []

    def small_respond(messages, info):
        small_seen.append((info.instructions, sorted(t.name for t in info.function_tools)))
        return ModelResponse(parts=[TextPart('ok')])

    s_session = AgentSession(small, FunctionModel(small_respond))
    try:
        await s_session.ask('List what we have')
    finally:
        s_session.close()
        small.close()

    assert 'find_tables' not in small_seen[0][1]
    assert 'find_tables(query)' not in small_seen[0][0]

    # Large project (26 > 25 tables): find_tables offered, instructions guide to find_tables,
    # list_tables refuses to dump all 26 tables, and find_tables satisfies REQUIRE_LOOKING!
    large_seen = []
    calls = iter([
        ToolCallPart('list_tables', {}, tool_call_id='c1'),
        ToolCallPart('find_tables', {'query': 'electric blackout duration'}, tool_call_id='c2'),
        ToolCallPart('add_sql', {
            'source': 'data',
            'name': 'avg_outage',
            'sql': 'SELECT AVG(outage_minutes) AS avg_min FROM grid_outages',
        }, tool_call_id='c3'),
        TextPart('Average outage is 42.5 minutes.'),
    ])

    def large_respond(messages, info):
        large_seen.append((info.instructions, sorted(t.name for t in info.function_tools), messages))
        return ModelResponse(parts=[next(calls)])

    l_session = AgentSession(large, FunctionModel(large_respond))
    try:
        turn1 = await l_session.ask('Average electric blackout duration?')
        assert turn1.error is None
        assert 'find_tables' in large_seen[0][1]
        assert FIND_TABLES_INSTRUCTIONS.format(count=TABLE_SEARCH_THRESHOLD + 1) in large_seen[0][0]
        # list_tables returned compact summary instead of dumping all 26 table names.
        list_out = next(v for k, v in turn1.tool_results.items() if 'too many to list' in v)
        assert 'find_tables(query)' in list_out
        assert 'metric_15' not in list_out
        # add_sql succeeded directly after find_tables (LOOKING_TOOLS satisfied!).
        assert 'avg_outage' in turn1.nodes

        # Turn 2: superseded find_tables output is stubbed by stub_superseded_lookups!
        calls = iter([TextPart('Done.')])
        await l_session.ask('Thanks')
        turn2_msgs = large_seen[-1][2]
        find_returns = [
            p.content for m in turn2_msgs if isinstance(m, ModelRequest)
            for p in m.parts if isinstance(p, ToolReturnPart) and p.tool_name == 'find_tables'
        ]
        assert find_returns == [SUPERSEDED]
    finally:
        l_session.close()
        large.close()


async def test_5000_table_synthetic_project_paraphrased_recall_and_agent_search():
    """5,000 synthetic tables + 25 denied decoys: verify high paraphrased recall, zero leaks, and fast find_tables."""
    authorized, denied, cases = build_synthetic_5000_project(5000)
    allowed_ids = [c.card_id for c in authorized]
    denied_ids = {c.card_id for c in denied}

    index = TableCardIndex()
    try:
        added, _ = index.upsert([*authorized, *denied])
        assert added == 5025

        # 1. FTS5 scoped BM25 across all 5,000 tables.
        fts = evaluate_index(index, allowed_ids, denied_ids, cases)
        assert fts['denied_leaks'] == 0
        # Non-semantic-only paraphrases (25 cases across warehouse, db, upload, web, pdf) have high FTS5 recall!
        non_sem = [c for c in cases if c.kind != 'semantic_only']
        fts_non_sem = evaluate_index(index, allowed_ids, denied_ids, non_sem)
        assert fts_non_sem['recall_at_5'] >= 0.90, fts_non_sem
        assert fts_non_sem['denied_leaks'] == 0

        # 2. Hybrid FTS5 + DX47 semantic embeddings lifts semantic-only paraphrases too!
        encoder = ConceptSpaceEncoder(cases, authorized, tier='static')
        semantic = SemanticIndex(encoder, batch_size=64)
        index.semantic = semantic
        assert index.backfill_vectors() == 'ready'
        hybrid = evaluate_index(index, allowed_ids, denied_ids, cases)
        assert hybrid['denied_leaks'] == 0
        assert hybrid['recall_at_5'] >= 0.95, hybrid
        assert hybrid['recall_at_1'] >= 0.85, hybrid
        assert hybrid['mrr_at_10'] >= 0.90, hybrid

        # 3. Hybrid + cross-encoder reranker achieves top precision!
        semantic.reranker = ConceptCrossReranker(encoder)
        reranked = evaluate_index(index, allowed_ids, denied_ids, cases)
        assert reranked['denied_leaks'] == 0
        assert reranked['strategies'] == ['hybrid+rerank']
        assert reranked['recall_at_5'] >= 0.95, reranked
        assert reranked['recall_at_1'] >= 0.90, reranked

        # 4. Wire into a FlowDash editor context and verify agent find_tables + list_tables threshold!
        wh_tables = {c.name: {'description': c.caption} for c in authorized[:50]}
        wh_source = _FakeWarehouseSource(wh_tables)
        editor = FlowDash(components=COMPONENTS, notifications=False, history=False)
        editor.context[TABLE_CARDS_KEY] = ProjectTableCards(index)
        editor.context[TABLE_SEARCH_THRESHOLD_KEY] = TABLE_SEARCH_THRESHOLD
        bind_source(editor, wh_source, 'warehouse')
        try:
            ctx = _ctx_for(editor)
            listing = await list_tables(ctx)
            assert 'too many to list' in listing and 'find_tables(query)' in listing
            res = await find_tables(ctx, 'electricity blackouts utility providers')
            assert 'grid_interruption_log' in res
            assert 'restricted_vault' not in res
        finally:
            editor.dispose()
    finally:
        index.close()
