"""Agent, filter-widget, and scenario tests for DX53 column & value semantic matching."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

pytest.importorskip('duckdb')
pytest.importorskip('pydantic_ai')

from panel_flowdash import AssetModel, FlowDash
from panel_flowdash.agent import DashboardOps
from panel_flowdash.auth import Identity, Permission
from panel_flowdash.home import DataChip, set_chat_scope
from pydantic_ai.messages import (
    ModelResponse, RetryPromptPart, TextPart, ToolCallPart, UserPromptPart,
)
from pydantic_ai.models.function import FunctionModel

from lumen.agent import AgentSession, _graph
from lumen.agent.assistant import VALUE_MISMATCH_RETRY_MARK, create_agent
from lumen.agent.controls import add_filter_control
from lumen.agent.data import (
    LOOKING_TOOLS, data_toolset, distinct_values, match_values, suggest_joins,
)
from lumen.agent.facts import rewrite_sql_values
from lumen.agent.history import LOOKUP_TOOLS
from lumen.agent.labels import TOOL_LABELS
from lumen.agent.notices import REFUSING_TOOLS
from lumen.agent.step_text import STEP_TEXT
from lumen.data.sharing import sharing
from lumen.filters.base import SemanticFilter, WidgetFilter
from lumen.flowdash import (
    CATALOG_KEY, COMPONENTS, FILTER_ID, SOURCES_KEY, TABLE_ID, VIEW_ID,
    Catalog, bind_source,
)
from lumen.flowdash.access import IDENTITY_KEY
from lumen.flowdash.choices import match_filter_value, suggest_filter_values
from lumen.flowdash.home import chip_id
from lumen.flowdash.table_cards import TABLE_CARDS_KEY, project_table_cards
from lumen.sources.duckdb import DuckDBSource


def _ctx_for(editor: FlowDash):
    ops = DashboardOps(editor)
    return SimpleNamespace(deps=SimpleNamespace(ops=ops))


def _messy_sales_source() -> DuckDBSource:
    orders = pd.DataFrame({
        'order_id': [1, 2, 3, 4, 5, 6, 7],
        'city': [
            'New York, NY', 'New York, NY', 'San Francisco, CA',
            'Los Angeles, CA', 'Chicago, IL', 'Boston, MA', 'New York, NY',
        ],
        'state': ['New York', 'New York', 'California', 'California', 'Illinois', 'Massachusetts', 'New York'],
        'country': ['United States', 'United States', 'United States', 'United Kingdom', 'Germany', 'United Kingdom', 'Japan'],
        'revenue_usd': [150.0, 200.0, 320.0, 180.0, 240.0, 95.0, 100.0],
        'order_date': ['2025-01-05', '2025-01-08', '2025-01-10', '2025-01-12', '2025-01-15', '2025-01-18', '2025-01-20'],
    })
    macro = pd.DataFrame({
        'iso3': ['USA', 'GBR', 'DEU', 'JPN', 'FRA'],
        'gdp_billion_usd': [27000.0, 3300.0, 4400.0, 4200.0, 3000.0],
        'grid_capacity_mw': [1200.0, 110.0, 250.0, 320.0, 145.0],
    })
    eu_orders = pd.DataFrame({
        'nation': ['DE', 'GB', 'JP', 'FR'],
        'sales_eur': [210.0, 175.0, 130.0, 160.0],
        'sale_date': ['2025-01-06', '2025-01-09', '2025-01-11', '2025-01-14'],
    })
    plants = pd.DataFrame({
        'nation': ['US', 'GB', 'DE', 'JP'],
        'plant_capacity_kw': [4500.0, 2200.0, 3100.0, 2800.0],
    })
    return DuckDBSource.from_df({
        'orders': orders,
        'macro': macro,
        'eu_orders': eu_orders,
        'plants': plants,
    })


def test_dx53_tools_registered_across_agent_metadata():
    tools = data_toolset().tools
    for name in ('suggest_joins', 'match_values'):
        assert name in tools
        assert name in LOOKING_TOOLS
        assert name in LOOKUP_TOOLS
        assert name in TOOL_LABELS
        assert name in STEP_TEXT
        assert name in REFUSING_TOOLS
    assert TOOL_LABELS['suggest_joins']({'tables': ['orders', 'macro']}) == 'Suggest joins for orders, macro'
    assert TOOL_LABELS['match_values']({'column': 'city', 'query': 'NYC'}) == "Match 'NYC' in city"
    assert STEP_TEXT['suggest_joins']({'tables': ['orders']}, '').title == 'Checked join suggestions'
    assert STEP_TEXT['match_values']({'table': 'orders', 'column': 'city', 'query': 'NYC'}, '').title == 'Matched values of city in orders'


async def test_suggest_joins_finds_country_iso3_nation_joins_unions_and_unit_mismatches():
    source = _messy_sales_source()
    editor = FlowDash(components=COMPONENTS, notifications=False, history=False)
    bind_source(editor, source, 'analytics')
    try:
        ctx = _ctx_for(editor)
        text = await suggest_joins(ctx)
        assert 'suggestions only' in text.lower() and 'run_sql' in text
        # country <-> iso3 with mapped-code overlap warning.
        assert 'orders.country <-> macro.iso3' in text or 'macro.iso3 <-> orders.country' in text
        assert 'mapped-code overlap' in text
        assert 'normalize/map values before joining' in text
        # Unit mismatches flagged for USD vs EUR and MW vs kW.
        assert 'USD' in text and 'EUR' in text
        assert 'MW' in text and 'kW' in text
        # Union suggestion aligns orders and eu_orders.
        union_only = await suggest_joins(ctx, tables=['orders', 'eu_orders'], kind='union')
        assert 'UNION ALL' in union_only
        assert 'UNIT MISMATCH' in union_only
    finally:
        editor.dispose()
        source.close()


async def test_suggest_joins_and_match_values_enforce_access_scope_and_pii(monkeypatch):
    public_src = _messy_sales_source()
    secret_src = DuckDBSource.from_df({
        'exec_comp': pd.DataFrame({
            'country': ['United States', 'Germany'],
            'bonus_usd': [900000.0, 750000.0],
        }),
    })
    pii_src = DuckDBSource.from_df({
        'users': pd.DataFrame({
            'email': ['alice@example.com', 'bob@example.com', 'carol@example.com'],
            'city': ['New York, NY', 'Boston, MA', 'Chicago, IL'],
        }),
    })
    catalog = Catalog(
        source_access={'secret': Permission.from_spec(allow_users=['alice'])},
        table_access={'public': {'macro': Permission.from_spec(allow_users=['alice'])}},
        hidden={'public': frozenset({'plants'})},
    )

    def make_editor(user: str):
        ed = FlowDash(components=COMPONENTS, notifications=False, history=False)
        ed.context[CATALOG_KEY] = catalog
        ed.context[IDENTITY_KEY] = Identity(user=user)
        bind_source(ed, public_src, 'public')
        bind_source(ed, secret_src, 'secret')
        bind_source(ed, pii_src, 'pii')
        return ed

    alice_ed = make_editor('alice')
    bob_ed = make_editor('bob')
    try:
        shared = project_table_cards(alice_ed.context)
        bob_ed.context[TABLE_CARDS_KEY] = shared

        # Alice sees secret + macro, never turned-off plants.
        alice_joins = await suggest_joins(_ctx_for(alice_ed))
        assert 'macro' in alice_joins and 'exec_comp' in alice_joins
        assert 'plants' not in alice_joins

        # Bob never sees macro, exec_comp or plants even on the shared index.
        bob_joins = await suggest_joins(_ctx_for(bob_ed))
        assert 'macro' not in bob_joins and 'exec_comp' not in bob_joins and 'plants' not in bob_joins

        # Bob is refused match_values on restricted table macro.
        refused_msg = await match_values(_ctx_for(bob_ed), 'macro', 'iso3', 'US', source='public')
        assert 'USA' not in refused_msg

        # Chat scope restricts suggest_joins to scoped tables only.
        bob_ed.dashboard = AssetModel(asset_id='chat', user_id='bob', title='Orders', kind='chat')
        set_chat_scope(bob_ed.dashboard, [DataChip(id=chip_id('public', 'orders'), label='orders')])
        bob_ops = DashboardOps(bob_ed)
        scoped = await suggest_joins(SimpleNamespace(deps=SimpleNamespace(ops=bob_ops)))
        assert 'eu_orders' not in scoped and 'macro' not in scoped

        # PII masking hides email values in match_values.
        monkeypatch.setattr(sharing, 'mask_pii', True)
        email_msg = await match_values(_ctx_for(alice_ed), 'users', 'email', 'alice', source='pii')
        assert 'alice@example.com' not in email_msg

        # share='none' hides all value matching.
        monkeypatch.setattr(sharing, 'share', 'none')
        hidden_msg = await match_values(_ctx_for(alice_ed), 'orders', 'city', 'NYC', source='public')
        assert 'New York, NY' not in hidden_msg
    finally:
        alice_ed.dispose()
        bob_ed.dispose()
        public_src.close()
        secret_src.close()
        pii_src.close()


async def test_match_values_and_distinct_values_fallback_and_source_refresh():
    source = DuckDBSource(uri=':memory:')
    source.connection.execute("CREATE TABLE shipments (city VARCHAR, status VARCHAR)")
    source.connection.execute(
        "INSERT INTO shipments VALUES ('New York, NY', 'delivered'), ('San Francisco, CA', 'pending'), ('United Kingdom', 'delivered')"
    )
    editor = FlowDash(components=COMPONENTS, notifications=False, history=False)
    bind_source(editor, source, 'ops')
    ctx = _ctx_for(editor)
    try:
        r1 = await match_values(ctx, 'shipments', 'city', 'NYC')
        assert "'New York, NY'" in r1 and 'alias' in r1

        r2 = await match_values(ctx, 'shipments', 'city', 'San Fransisco')
        assert "'San Francisco, CA'" in r2 and 'typo' in r2

        # distinct_values with like='NYC' falls back to matched real values instead of empty message alone.
        dv = await distinct_values(ctx, 'shipments', 'city', like='NYC')
        assert "'New York, NY'" in dv and 'Closest matched values' in dv

        # Source refresh picks up newly added values automatically.
        source.connection.execute("INSERT INTO shipments VALUES ('Philadelphia, PA', 'delivered')")
        source.clear_cache()
        r3 = await match_values(ctx, 'shipments', 'city', 'Philly')
        assert "'Philadelphia, PA'" in r3
    finally:
        editor.dispose()
        source.close()


# -- Filter widgets: FilterNode, WidgetFilter, SemanticFilter & add_filter_control -----------------


def test_filter_node_and_choices_resolve_fuzzy_values():
    source = _messy_sales_source()
    editor = FlowDash(components=COMPONENTS, context={SOURCES_KEY: {'sales': source}}, notifications=False, history=False)
    ops = DashboardOps(editor)
    try:
        # Sync value index into editor context.
        project_table_cards(editor.context).sync(editor.context)
        ops.add_node(TABLE_ID, {'ref': 'sales', 'table': 'orders'}, name='orders_tbl')
        ops.add_node(FILTER_ID, {'field': 'city'}, name='city_filter')
        ops.connect('orders_tbl.pipeline', 'city_filter.pipeline')

        # Typing 'NYC' into FilterNode filters to 'New York, NY' rows instead of empty!
        filter_node = editor.node_component(ops.instance_id('city_filter'))
        filter_node.value = 'NYC'
        filtered = ops.node_output('city_filter.filtered')
        df = filtered.data
        assert len(df) == 3
        assert set(df['city']) == {'New York, NY'}
        assert filter_node.matched_values == [('NYC', 'New York, NY')]

        # Multi-value list with typos and abbreviations also resolves cleanly.
        filter_node.value = ['NYC', 'San Fransisco']
        df_multi = ops.node_output('city_filter.filtered').data
        assert set(df_multi['city']) == {'New York, NY', 'San Francisco, CA'}
        assert len(df_multi) == 4

        # Unrelated value stays untouched (returns 0 rows, never hallucinates a match).
        filter_node.value = 'Atlantis'
        assert len(ops.node_output('city_filter.filtered').data) == 0

        # Direct helper functions match_filter_value & suggest_filter_values.
        pipeline = ops.node_output('orders_tbl.pipeline')
        resolved, pairs = match_filter_value(pipeline, 'state', 'Californa', context=editor.context)
        assert resolved == 'California' and pairs == [('Californa', 'California')]
        suggested = suggest_filter_values(pipeline, 'country', 'UK', context=editor.context)
        assert suggested.best is not None and suggested.best.value == 'United Kingdom'
    finally:
        editor.dispose()
        source.close()


def test_widget_filter_and_semantic_filter_match_messy_values():
    schema = {'city': {'type': 'enum', 'enum': ['New York, NY', 'San Francisco, CA', 'Los Angeles, CA', 'Chicago, IL']}}
    wf = WidgetFilter(field='city', schema=schema, multi=False)
    wf.widget.options = [*wf.widget.options, 'NYC']
    wf.widget.value = 'NYC'
    assert wf.query == 'New York, NY'

    sf = SemanticFilter(field='city', schema=schema, label='City')
    sf.value = 'NYC'
    assert sf.query == 'New York, NY'
    assert "Matched 'NYC' to 'New York, NY'" in sf.matched_note
    assert sf.panel is not None

    sf.value = 'San Fransisco'
    assert sf.query == 'San Francisco, CA'
    assert "Matched 'San Fransisco' to 'San Francisco, CA'" in sf.matched_note


def test_add_filter_control_resolves_fuzzy_starting_value():
    source = _messy_sales_source()
    model = FunctionModel(lambda m, i: ModelResponse([TextPart('')]))
    session = AgentSession(source, model, agent=create_agent(model, dashboard_tools='layout'))
    try:
        session.add_sql('orders_q', 'SELECT city, revenue_usd FROM orders')
        session.ops.add_node(VIEW_ID, {'spec': {
            'mark': 'bar',
            'encoding': {'x': {'field': 'city', 'type': 'nominal'}, 'y': {'field': 'revenue_usd', 'type': 'quantitative'}},
        }}, name='orders_chart')
        session.ops.connect('orders_q.pipeline', 'orders_chart.data')
        ctx = SimpleNamespace(deps=session.deps)

        reply = add_filter_control(ctx, 'orders_q', 'city', 'city_pick', control='select', value='NYC')
        assert "starting on 'New York, NY' (matched from 'NYC')" in reply
        cfg = _graph.config_of(session.ops, 'city_pick')
        assert cfg['default_options'][0] == 'New York, NY'
    finally:
        session.close()
        source.close()


def test_rewrite_sql_values_only_updates_string_literals():
    sql = "SELECT city, SUM(revenue_usd) AS total FROM orders WHERE city = 'NYC' GROUP BY city"
    rewritten = rewrite_sql_values(sql, {'NYC': 'New York, NY'}, dialect='duckdb')
    assert "'New York, NY'" in rewritten and "'NYC'" not in rewritten
    assert 'city' in rewritten


# -- Agent scenario tests: fuzzy value used to give an empty answer --------------------------------


@pytest.mark.parametrize(('user_prompt', 'col', 'fuzzy_val', 'real_val', 'expected_total'), [
    ('What is total revenue in NYC?', 'city', 'NYC', 'New York, NY', '450'),
    ('What is total revenue in Californa?', 'state', 'Californa', 'California', '500'),
    ('What is total revenue in the UK?', 'country', 'UK', 'United Kingdom', '275'),
], ids=['nyc-alias', 'californa-typo', 'uk-abbreviation'])
async def test_agent_scenario_empty_answer_retried_with_matched_value_and_says_so(
    user_prompt, col, fuzzy_val, real_val, expected_total,
):
    """Scenario test: a naive model first queries with the fuzzy value and tries to give an empty answer.

    DX53's output validator intercepts the empty answer, supplies the matched real value from
    the categorical ValueIndex, forces a retry, and verifies the final answer has the real total
    and explicitly states the matched value.
    """
    source = _messy_sales_source()
    step = {'n': 0}
    validator_prompts: list[str] = []

    def scripted_model(messages, info):
        for msg in messages:
            for part in getattr(msg, 'parts', ()):
                if isinstance(part, (RetryPromptPart, UserPromptPart)) and VALUE_MISMATCH_RETRY_MARK in str(part.content):
                    validator_prompts.append(str(part.content))
        step['n'] += 1
        if step['n'] == 1:
            return ModelResponse([ToolCallPart('list_tables', {})])
        if step['n'] == 2:
            # Step 2: Model places SQL using the raw fuzzy user string (used to yield empty/NULL!).
            return ModelResponse([ToolCallPart(
                'add_sql',
                {
                    'source': 'data',
                    'name': 'filtered_rev',
                    'sql': f"SELECT SUM(revenue_usd) AS total_usd FROM orders WHERE {col} = '{fuzzy_val}'",
                },
            )])
        if step['n'] == 3:
            # Step 3: Naive model ignores the passive note and tries to return an empty answer!
            return ModelResponse([TextPart(f'There are no orders matching {fuzzy_val}.')])
        if step['n'] == 4:
            # Step 4: After DX53's validator retry, model updates the SQL with the matched real value.
            assert validator_prompts, 'Expected output validator to trigger retry on empty value mismatch'
            assert real_val in validator_prompts[-1]
            return ModelResponse([ToolCallPart(
                'add_sql',
                {
                    'source': 'data',
                    'name': 'filtered_rev',
                    'sql': f"SELECT SUM(revenue_usd) AS total_usd FROM orders WHERE {col} = '{real_val}'",
                },
            )])
        # Step 5: Model gives the real non-empty answer and says it matched fuzzy_val -> real_val.
        return ModelResponse([TextPart(
            f'Total revenue is ${expected_total} (matched {fuzzy_val!r} to {real_val!r}).'
        )])

    session = AgentSession(source, FunctionModel(scripted_model))
    try:
        # Index categorical values into the session's editor context.
        project_table_cards(session.ops.editor.context).sync(session.ops.editor.context)
        turn = await session.ask(user_prompt)
        answer = turn.output or ''
        assert expected_total in answer
        assert real_val in answer
        assert fuzzy_val in answer
        # Placed SQL node on the dashboard now holds the real non-empty result!
        df = _graph.output(session.ops, 'filtered_rev', 'data')
        assert float(df['total_usd'].iloc[0]) == float(expected_total)
        assert validator_prompts
    finally:
        session.close()
        source.close()


async def test_agent_scenario_no_value_mismatch_retry_when_sharing_withholds_values(monkeypatch):
    source = _messy_sales_source()
    step = {'n': 0}

    def scripted_model(messages, info):
        step['n'] += 1
        if step['n'] == 1:
            return ModelResponse([ToolCallPart('list_tables', {})])
        if step['n'] == 2:
            return ModelResponse([ToolCallPart(
                'add_sql',
                {
                    'source': 'data',
                    'name': 'nyc_rev',
                    'sql': "SELECT SUM(revenue_usd) AS total_usd FROM orders WHERE city = 'NYC'",
                },
            )])
        return ModelResponse([TextPart('No matching rows were returned.')])

    monkeypatch.setattr(sharing, 'share', 'none')
    session = AgentSession(source, FunctionModel(scripted_model))
    try:
        turn = await session.ask('Total revenue for NYC?')
        assert 'No matching rows' in (turn.output or '')
        # Validator must NOT retry or leak 'New York, NY' when sharing is 'none'.
        assert step['n'] == 3
    finally:
        session.close()
        source.close()


async def test_agent_scenario_suggest_joins_confirmed_with_run_sql_before_placing():
    """Agent uses suggest_joins to find country <-> iso3, confirms with run_sql, then places add_sql."""
    source = _messy_sales_source()
    step = {'n': 0}
    seen_returns: list[str] = []

    def scripted_model(messages, info):
        for msg in messages:
            for part in getattr(msg, 'parts', ()):
                content = getattr(part, 'content', None)
                if isinstance(content, str) and 'Suggested cross-table relationships' in content:
                    seen_returns.append(content)
        step['n'] += 1
        if step['n'] == 1:
            return ModelResponse([ToolCallPart('suggest_joins', {'tables': ['orders', 'macro']})])
        if step['n'] == 2:
            # Confirm join mapping with run_sql before placing the final query.
            return ModelResponse([ToolCallPart(
                'run_sql',
                {
                    'source': 'data',
                    'sql': (
                        "SELECT o.country, m.iso3, COUNT(*) AS n "
                        "FROM orders o LEFT JOIN macro m ON ("
                        "CASE o.country WHEN 'United States' THEN 'USA' WHEN 'United Kingdom' THEN 'GBR' "
                        "WHEN 'Germany' THEN 'DEU' WHEN 'Japan' THEN 'JPN' END) = m.iso3 "
                        "GROUP BY 1, 2"
                    ),
                },
            )])
        if step['n'] == 3:
            return ModelResponse([ToolCallPart(
                'add_sql',
                {
                    'source': 'data',
                    'name': 'rev_vs_gdp',
                    'sql': (
                        "SELECT o.country, m.iso3, SUM(o.revenue_usd) AS rev_usd, MAX(m.gdp_billion_usd) AS gdp_b "
                        "FROM orders o JOIN macro m ON ("
                        "CASE o.country WHEN 'United States' THEN 'USA' WHEN 'United Kingdom' THEN 'GBR' "
                        "WHEN 'Germany' THEN 'DEU' WHEN 'Japan' THEN 'JPN' END) = m.iso3 "
                        "GROUP BY 1, 2"
                    ),
                },
            )])
        return ModelResponse([TextPart('Confirmed country-to-iso3 mapping with run_sql and joined orders with macro.')])

    session = AgentSession(source, FunctionModel(scripted_model))
    try:
        turn = await session.ask('Join orders revenue with macro GDP by country.')
        assert seen_returns and 'confirm' in seen_returns[0].lower() and 'mapped-code overlap' in seen_returns[0]
        assert 'Confirmed' in (turn.output or '')
        df = _graph.output(session.ops, 'rev_vs_gdp', 'data')
        assert len(df) == 4
        assert set(df['iso3']) == {'USA', 'GBR', 'DEU', 'JPN'}
    finally:
        session.close()
        source.close()
