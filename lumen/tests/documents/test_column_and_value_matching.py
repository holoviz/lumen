"""Unit and integration tests for ColumnCardIndex, ValueIndex, unit mismatches, joins/unions and embeddings."""

from __future__ import annotations

import numpy as np
import pytest

from lumen.documents.column_cards import (
    ColumnCardIndex, canonical_unit, column_cards_from_table,
    detect_unit_mismatch, format_column_suggestions, measure_key_overlap,
)
from lumen.documents.embeddings import Profile, SemanticIndex
from lumen.documents.table_cards import (
    ColumnCard, TableCard, TableCardIndex, TableOrigin, make_card_id,
)
from lumen.documents.value_index import (
    ValueIndex, canonical_entity_keys, match_value_candidates,
    score_value_pair,
)


class FakeColumnEncoder:
    """In-process deterministic encoder for column cards and categorical values."""

    def __init__(self, revision: str = 'v1'):
        self.profile = Profile('static', f'fake-col/{revision}', 5)
        self.fingerprint = f'col-{revision}-' + '0' * (64 - len(f'col-{revision}-'))
        self.calls: list[list[str]] = []

    def start(self):
        return None

    def close(self):
        return None

    def encode(self, texts, fingerprint, timeout):
        assert fingerprint == self.fingerprint
        self.calls.append(list(texts))
        vecs = np.zeros((len(texts), 5), dtype='<f4')
        for i, raw in enumerate(texts):
            low = raw.lower()
            if any(w in low for w in ('country', 'iso3', 'nation', 'united states', 'germany', 'usa', 'deu')):
                vecs[i, 0] = 1.0
            if any(w in low for w in ('revenue', 'sales', 'usd', 'eur', 'turnover')):
                vecs[i, 1] = 1.0
            if any(w in low for w in ('capacity', 'power', 'kw', 'mw')):
                vecs[i, 2] = 1.0
            if any(w in low for w in ('automobile', 'passenger car', 'sedan', 'vehicle')):
                vecs[i, 3] = 1.0
            if any(w in low for w in ('date', 'order_date', 'sale_date', 'period')):
                vecs[i, 4] = 1.0
        return vecs


# -- Unit normalization & mismatch detection -------------------------------------------------------


@pytest.mark.parametrize(('unit_a', 'unit_b', 'should_flag', 'dim'), [
    ('USD', 'EUR', True, 'currency'),
    ('$', 'USD', False, ''),
    ('kW', 'MW', True, 'power'),
    ('°C', 'Celsius', False, ''),
    ('C', 'F', True, 'temperature'),
    ('km', 'mi', True, 'length'),
    ('kg', 'lb', True, 'mass'),
    ('MW', 'MWh', True, 'power/energy'),
    ('s', 'ms', True, 'time'),
])
def test_detect_unit_mismatch_matrix(unit_a, unit_b, should_flag, dim):
    card_a = TableCard(
        make_card_id('s', 't1'), 's', 't1',
        columns=(ColumnCard('metric_a', 'DOUBLE', unit_a),),
    )
    card_b = TableCard(
        make_card_id('s', 't2'), 's', 't2',
        columns=(ColumnCard('metric_b', 'DOUBLE', unit_b),),
    )
    rec_a, = column_cards_from_table(card_a)
    rec_b, = column_cards_from_table(card_b)
    mm = detect_unit_mismatch(rec_a, rec_b)
    if should_flag:
        assert mm is not None
        assert mm.dimension == dim
    else:
        assert mm is None


def test_canonical_unit_recognizes_common_symbols():
    assert canonical_unit('$') == ('currency', 'USD')
    assert canonical_unit('€') == ('currency', 'EUR')
    assert canonical_unit('°C') == ('temperature', 'C')
    assert canonical_unit('kilograms') == ('mass', 'kg')
    assert canonical_unit('') is None


# -- Key overlap measurement -----------------------------------------------------------------------


def test_measure_key_overlap_across_country_iso3_and_nation():
    names = ['United States', 'Germany', 'Japan', 'United Kingdom', 'France']
    iso3 = ['USA', 'DEU', 'JPN', 'GBR', 'FRA']
    iso2 = ['US', 'DE', 'JP', 'GB', 'FR']

    ov_name_iso3 = measure_key_overlap(names, iso3)
    assert ov_name_iso3.exact_matches == 0
    assert ov_name_iso3.canonical_matches == 5
    assert ov_name_iso3.canonical_ratio == 1.0
    assert ov_name_iso3.match_mode == 'mapped_codes'
    assert ov_name_iso3.needs_normalization is True
    assert ('United States', 'USA') in ov_name_iso3.sample_matches

    ov_iso3_iso2 = measure_key_overlap(iso3, iso2)
    assert ov_iso3_iso2.exact_matches == 0
    assert ov_iso3_iso2.canonical_ratio == 1.0
    assert ov_iso3_iso2.match_mode == 'mapped_codes'

    ov_exact = measure_key_overlap(['C001', 'C002', 'C003', 'C004'], ['C002', 'C003', 'C004', 'C999'])
    assert ov_exact.exact_matches == 3
    assert ov_exact.exact_ratio == 0.75
    assert ov_exact.match_mode == 'exact'
    assert ov_exact.needs_normalization is False

    ov_case = measure_key_overlap(['North', 'South', 'East'], ['north', 'SOUTH', 'east'])
    assert ov_case.exact_matches == 0
    assert ov_case.normalized_ratio == 1.0
    assert ov_case.match_mode == 'case_insensitive'
    assert ov_case.needs_normalization is True


# -- Column card index: embeddings, joins, unions & unit mismatches --------------------------------


def test_column_card_index_suggests_joins_unions_and_flags_units_with_embeddings():
    encoder = FakeColumnEncoder()
    semantic = SemanticIndex(encoder)
    table_index = TableCardIndex(semantic=semantic)
    col_index = ColumnCardIndex(table_index._db, semantic=semantic)
    try:
        orders = TableCard(
            make_card_id('wh', 'orders'), 'wh', 'orders',
            caption='Customer orders by country',
            origin=TableOrigin('warehouse', 'warehouse: wh', 'wh'),
            columns=(
                ColumnCard('country', 'VARCHAR', '', 'Buyer country', ('United States', 'Germany', 'Japan', 'United Kingdom')),
                ColumnCard('revenue_usd', 'DOUBLE', 'USD', 'Order revenue', ('120.5', '450.0')),
                ColumnCard('order_date', 'DATE', '', 'Order date', ('2025-01-10',)),
            ),
        )
        gdp = TableCard(
            make_card_id('wh', 'macro_gdp'), 'wh', 'macro_gdp',
            caption='National GDP and installed power capacity',
            origin=TableOrigin('warehouse', 'warehouse: wh', 'wh'),
            columns=(
                ColumnCard('iso3', 'VARCHAR', '', 'ISO-3 country code', ('USA', 'DEU', 'JPN', 'GBR')),
                ColumnCard('gdp_usd', 'DOUBLE', 'USD', 'Gross domestic product', ('25e12',)),
                ColumnCard('grid_capacity_mw', 'DOUBLE', 'MW', 'Power capacity', ('1200',)),
            ),
        )
        eu_sales = TableCard(
            make_card_id('wh', 'eu_sales'), 'wh', 'eu_sales',
            caption='European regional sales ledger',
            origin=TableOrigin('warehouse', 'warehouse: wh', 'wh'),
            columns=(
                ColumnCard('nation', 'VARCHAR', '', 'Country code', ('DE', 'FR', 'GB', 'JP')),
                ColumnCard('sales_eur', 'DOUBLE', 'EUR', 'Regional sales revenue', ('310.0', '520.0')),
                ColumnCard('sale_date', 'DATE', '', 'Transaction date', ('2025-01-11',)),
            ),
        )
        plants = TableCard(
            make_card_id('wh', 'power_plants'), 'wh', 'power_plants',
            caption='Generator capacity by site',
            origin=TableOrigin('warehouse', 'warehouse: wh', 'wh'),
            columns=(
                ColumnCard('nation', 'VARCHAR', '', 'Host country', ('US', 'DE', 'JP', 'GB')),
                ColumnCard('plant_capacity_kw', 'DOUBLE', 'kW', 'Generator power capacity', ('4500',)),
            ),
        )
        secret = TableCard(
            make_card_id('secret', 'exec_pay'), 'secret', 'exec_pay',
            columns=(
                ColumnCard('country', 'VARCHAR', '', 'Country', ('United States', 'Germany')),
                ColumnCard('bonus_usd', 'DOUBLE', 'USD', 'Executive bonus'),
            ),
        )

        cards = [orders, gdp, eu_sales, plants]
        table_index.sync_source('wh', cards)
        col_index.sync_source('wh', cards)
        table_index.sync_source('secret', [secret])
        col_index.sync_source('secret', [secret])

        assert semantic.backfill(table_index._db) == 'ready'
        assert col_index.count('wh') == 11

        actual_values = {
            ('wh', 'orders', 'country'): ['United States', 'Germany', 'Japan', 'United Kingdom'],
            ('wh', 'macro_gdp', 'iso3'): ['USA', 'DEU', 'JPN', 'GBR'],
            ('wh', 'eu_sales', 'nation'): ['DE', 'FR', 'GB', 'JP'],
            ('wh', 'power_plants', 'nation'): ['US', 'DE', 'JP', 'GB'],
        }
        allowed = [c.card_id for c in cards]
        res = col_index.suggest(
            allowed_cards=allowed,
            value_provider=lambda s, t, c: actual_values.get((s, t, c)),
        )
        assert res.strategy == 'hybrid'
        # Unauthorized secret table never appears in suggestions.
        assert all(j.left_table != 'exec_pay' and j.right_table != 'exec_pay' for j in res.joins)
        assert all(u.left_table != 'exec_pay' and u.right_table != 'exec_pay' for u in res.unions)

        # Country vs iso3 join is discovered with measured canonical overlap and normalization warning.
        country_iso3 = next(
            (j for j in res.joins if {j.left_table, j.right_table} == {'orders', 'macro_gdp'}
             and {j.left_column, j.right_column} == {'country', 'iso3'}),
            None,
        )
        assert country_iso3 is not None
        assert country_iso3.overlap.match_mode == 'mapped_codes'
        assert country_iso3.overlap.canonical_ratio == 1.0
        assert country_iso3.overlap.needs_normalization is True

        # Union suggestion aligns orders and eu_sales and flags EUR vs USD mismatch!
        sales_union = next(
            (u for u in res.unions if {u.left_table, u.right_table} == {'orders', 'eu_sales'}),
            None,
        )
        assert sales_union is not None
        aligned_pairs = {(a.left_column, a.right_column) for a in sales_union.alignments}
        assert ('country', 'nation') in aligned_pairs or ('nation', 'country') in aligned_pairs
        assert any(mm.dimension == 'currency' and {mm.left_unit, mm.right_unit} == {'USD', 'EUR'} for mm in sales_union.unit_mismatches)

        # Power unit mismatch (MW vs kW) flagged between macro_gdp and power_plants.
        assert any(
            mm.dimension == 'power' and {mm.left_unit, mm.right_unit} == {'MW', 'kW'}
            for mm in res.unit_mismatches
        )

        # Formatted output explicitly tells the agent to confirm with run_sql.
        rendered = format_column_suggestions(res)
        assert 'confirm' in rendered.lower() and 'run_sql' in rendered
        assert 'EUR' in rendered and 'USD' in rendered
    finally:
        table_index.close()


# -- Value index: aliases, abbreviations, typos, ambiguity, bounds & semantic matching -------------


@pytest.mark.parametrize(('query', 'values', 'expected_top', 'expected_reason'), [
    ('NYC', ['New York, NY', 'Boston, MA', 'Chicago, IL'], 'New York, NY', 'alias'),
    ('LA', ['Los Angeles, CA', 'Seattle, WA', 'Denver, CO'], 'Los Angeles, CA', 'alias'),
    ('SF', ['San Francisco, CA', 'Seattle, WA', 'Austin, TX'], 'San Francisco, CA', 'alias'),
    ('San Fran', ['San Francisco, CA', 'San Diego, CA', 'Seattle, WA'], 'San Francisco, CA', 'alias'),
    ('San Fransisco', ['San Francisco, CA', 'San Diego, CA', 'Seattle, WA'], 'San Francisco, CA', 'typo'),
    ('New Yrok', ['New York, NY', 'Newark, NJ', 'Boston, MA'], 'New York, NY', 'typo'),
    ('Californa', ['California', 'Colorado', 'Nevada'], 'California', 'typo'),
    ('UK', ['United Kingdom', 'United States', 'Germany'], 'United Kingdom', 'alias'),
    ('USA', ['United States', 'Canada', 'Mexico'], 'United States', 'alias'),
    ('GE', ['General Electric', 'Siemens', 'Vestas'], 'General Electric', 'abbreviation'),
    ('General Electric', ['GE', 'SI', 'VE'], 'GE', 'abbreviation'),
    ('Philly', ['Philadelphia, PA', 'Phoenix, AZ', 'Pittsburgh, PA'], 'Philadelphia, PA', 'alias'),
])
def test_value_matching_messy_inputs(query, values, expected_top, expected_reason):
    res = match_value_candidates(query, values)
    assert res.best is not None, f'Expected clear match for {query!r}, got {res.matches}'
    assert res.best.value == expected_top
    assert res.best.reason == expected_reason


def test_value_matching_handles_ambiguity_and_non_matches():
    ambig = match_value_candidates('Springfield', ['Springfield, IL', 'Springfield, MA', 'Boston, MA'])
    assert len(ambig.matches) == 2
    assert ambig.ambiguous is True
    assert ambig.best is None

    none_res = match_value_candidates('Mars', ['New York, NY', 'Boston, MA', 'TX', 'CA'])
    assert none_res.matches == ()
    assert none_res.best is None


def test_canonical_entity_keys_disambiguate_shared_two_letter_codes():
    ca_keys = canonical_entity_keys('CA')
    assert 'country:ca' in ca_keys and 'us_state:ca' in ca_keys
    # In a country column, CA matches Canada; in a US state column, CA matches California.
    assert match_value_candidates('CA', ['Canada', 'Mexico', 'Brazil']).best.value == 'Canada'
    assert match_value_candidates('CA', ['California', 'Texas', 'Nevada']).best.value == 'California'
    assert score_value_pair('NYC', 'New York, NY')[0] >= 0.90


def test_value_index_bounds_eviction_scoping_and_semantic_fallback():
    encoder = FakeColumnEncoder()
    semantic = SemanticIndex(encoder)
    semantic.status = 'ready'
    idx = ValueIndex(max_values_per_column=3, max_total_values=5, semantic=semantic)
    try:
        # Per-column cap keeps only top 3 values.
        assert idx.upsert_column(
            's', 'cities', 'city',
            [('New York, NY', 50), ('Boston, MA', 30), ('Chicago, IL', 20), ('Miami, FL', 10)],
            total_distinct=4, complete=True,
        )
        vals, complete, total = idx.get_values('s', 'cities', 'city')
        assert len(vals) == 3 and complete is False and total == 4

        # Access scoping blocks unauthorized tables.
        assert idx.match('s', 'cities', 'city', 'NYC', allowed_cards=[]) is None
        hit = idx.match('s', 'cities', 'city', 'NYC', allowed_cards=[make_card_id('s', 'cities')])
        assert hit is not None and hit.best is not None and hit.best.value == 'New York, NY'

        # Semantic encoder fallback matches 'automobile' -> 'Passenger Car'.
        idx.upsert_column('s', 'fleet', 'vehicle_type', [('Passenger Car', 40), ('Cargo Ship', 15)])
        sem_hit = idx.match('s', 'fleet', 'vehicle_type', 'automobile', allowed_cards=[make_card_id('s', 'fleet')])
        assert sem_hit is not None and sem_hit.best is not None
        assert sem_hit.best.value == 'Passenger Car'
        assert sem_hit.best.reason == 'semantic'

        # Adding a third column triggers project-wide max_total_values eviction of oldest column.
        idx.upsert_column('s', 'extra', 'tag', [('Alpha', 5), ('Beta', 4), ('Gamma', 3)])
        stats = idx.stats()
        assert stats['values'] <= 5
        assert idx.get_values('s', 'cities', 'city') is None
    finally:
        idx.close()
