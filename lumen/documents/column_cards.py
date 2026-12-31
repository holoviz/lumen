"""Column cards, unit-mismatch checks, and join/union suggestions across tables.

Builds one ``ColumnCardRecord`` per column of each ``TableCard`` (capturing name,
description, sample values, type, unit, and parent table context), stores them
in SQLite alongside ``TableCardIndex`` with optional DX47 dense embeddings via
``SemanticIndex``, and suggests cross-table joins and unions with measured value
overlap and explicit unit-mismatch warnings.

Every suggestion is presented to the agent as a hypothesis it must confirm with
a query (cardinality, fan-out, unmatched keys, and units) before relying on it.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time

from collections.abc import (
    Callable, Collection, Iterable, Mapping, Sequence,
)
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from .chunking import fold
from .table_cards import (
    TableCard, _StandaloneDB, _tokenize, extract_unit,
)
from .value_index import canonical_entity_keys, normalize_text

if TYPE_CHECKING:
    from .embeddings import SemanticIndex
    from .store import SQLiteStore

# Maximum tables scanned when ``suggest()`` is called without ``focus_cards``.
MAX_UNSCOPED_TABLES = 80
# Maximum dense neighbors retrieved per column when prefiltering with embeddings.
_GENERIC_BUCKET_MIN = 32
_DENSE_TOP_K = 24
_CANDIDATE_MIN_SIM = 0.45

_SCHEMA = (
    '''CREATE TABLE IF NOT EXISTS column_cards (
        id INTEGER PRIMARY KEY,
        col_id TEXT UNIQUE NOT NULL,
        card_id TEXT NOT NULL,
        source_ref TEXT NOT NULL,
        table_name TEXT NOT NULL,
        column_name TEXT NOT NULL,
        fingerprint TEXT NOT NULL,
        updated_at REAL NOT NULL,
        card_json TEXT NOT NULL,
        literal TEXT NOT NULL
    )''',
    'CREATE INDEX IF NOT EXISTS column_cards_by_source ON column_cards(source_ref)',
    'CREATE INDEX IF NOT EXISTS column_cards_by_card ON column_cards(card_id)',
)

# ---------------------------------------------------------------------------
# Canonical unit taxonomy and mismatch detection
# ---------------------------------------------------------------------------

# Maps lowercase normalized unit string -> (dimension, canonical_symbol)
_CANONICAL_UNITS: Mapping[str, tuple[str, str]] = {
    # Currency
    '$': ('currency', 'USD'), 'usd': ('currency', 'USD'), 'us$': ('currency', 'USD'), 'dollars': ('currency', 'USD'),
    '€': ('currency', 'EUR'), 'eur': ('currency', 'EUR'), 'euros': ('currency', 'EUR'),
    '£': ('currency', 'GBP'), 'gbp': ('currency', 'GBP'), 'pounds': ('currency', 'GBP'),
    '¥': ('currency', 'JPY'), 'jpy': ('currency', 'JPY'), 'yen': ('currency', 'JPY'),
    'cad': ('currency', 'CAD'), 'aud': ('currency', 'AUD'), 'chf': ('currency', 'CHF'),
    'cents': ('currency', 'cents'),
    # Power
    'w': ('power', 'W'), 'watts': ('power', 'W'),
    'kw': ('power', 'kW'), 'kilowatts': ('power', 'kW'),
    'mw': ('power', 'MW'), 'megawatts': ('power', 'MW'),
    'gw': ('power', 'GW'), 'gigawatts': ('power', 'GW'),
    # Energy
    'wh': ('energy', 'Wh'), 'kwh': ('energy', 'kWh'), 'mwh': ('energy', 'MWh'), 'gwh': ('energy', 'GWh'),
    # Length / distance
    'mm': ('length', 'mm'), 'millimeters': ('length', 'mm'), 'millimetres': ('length', 'mm'),
    'cm': ('length', 'cm'), 'centimeters': ('length', 'cm'), 'centimetres': ('length', 'cm'),
    'm': ('length', 'm'), 'meters': ('length', 'm'), 'metres': ('length', 'm'),
    'km': ('length', 'km'), 'kilometers': ('length', 'km'), 'kilometres': ('length', 'km'),
    'ft': ('length', 'ft'), 'feet': ('length', 'ft'),
    'mi': ('length', 'mi'), 'miles': ('length', 'mi'),
    # Mass / weight
    'ug': ('mass', 'ug'), 'mg': ('mass', 'mg'),
    'g': ('mass', 'g'), 'grams': ('mass', 'g'),
    'kg': ('mass', 'kg'), 'kilograms': ('mass', 'kg'),
    'lb': ('mass', 'lb'), 'lbs': ('mass', 'lb'),
    't': ('mass', 't'), 'tonnes': ('mass', 't'), 'tons': ('mass', 't'), 'kt': ('mass', 'kt'), 'mt': ('mass', 'Mt'),
    # Emissions
    'tco2': ('emissions', 'tCO2e'), 'tco2e': ('emissions', 'tCO2e'), 'co2e': ('emissions', 'tCO2e'),
    # Temperature
    'c': ('temperature', 'C'), '°c': ('temperature', 'C'), 'degc': ('temperature', 'C'), 'celsius': ('temperature', 'C'),
    'f': ('temperature', 'F'), '°f': ('temperature', 'F'), 'degf': ('temperature', 'F'), 'fahrenheit': ('temperature', 'F'),
    'k': ('temperature', 'K'), 'degk': ('temperature', 'K'), 'kelvin': ('temperature', 'K'),
    # Time / duration
    'ms': ('time', 'ms'), 'msec': ('time', 'ms'), 'milliseconds': ('time', 'ms'),
    's': ('time', 's'), 'sec': ('time', 's'), 'secs': ('time', 's'), 'seconds': ('time', 's'),
    'min': ('time', 'min'), 'mins': ('time', 'min'), 'minutes': ('time', 'min'),
    'h': ('time', 'h'), 'hr': ('time', 'h'), 'hrs': ('time', 'h'), 'hours': ('time', 'h'),
    'd': ('time', 'days'), 'day': ('time', 'days'), 'days': ('time', 'days'),
    'month': ('time', 'months'), 'months': ('time', 'months'),
    'yr': ('time', 'years'), 'year': ('time', 'years'), 'years': ('time', 'years'),
    # Speed
    'mph': ('speed', 'mph'), 'km/h': ('speed', 'km/h'), 'kph': ('speed', 'km/h'),
    'kn': ('speed', 'kn'), 'knots': ('speed', 'kn'), 'm/s': ('speed', 'm/s'),
    # Area
    'sq ft': ('area', 'sq ft'), 'sqft': ('area', 'sq ft'),
    'sq m': ('area', 'sq m'), 'sqm': ('area', 'sq m'), 'm2': ('area', 'sq m'),
    # Volume
    'ml': ('volume', 'mL'), 'l': ('volume', 'L'), 'liters': ('volume', 'L'), 'litres': ('volume', 'L'),
    'gal': ('volume', 'gal'), 'gallons': ('volume', 'gal'),
    # Data size
    'bytes': ('data_size', 'bytes'), 'kb': ('data_size', 'KB'), 'mb': ('data_size', 'MB'),
    'gb': ('data_size', 'GB'), 'tb': ('data_size', 'TB'),
    'megabytes': ('data_size', 'MB'), 'gigabytes': ('data_size', 'GB'), 'terabytes': ('data_size', 'TB'),
    # Ratio
    '%': ('ratio', '%'), 'pct': ('ratio', '%'), 'percent': ('ratio', '%'), 'percentage': ('ratio', '%'),
    'bps': ('ratio', 'bps'), 'basis points': ('ratio', 'bps'),
    'ppm': ('ratio', 'ppm'), 'ppb': ('ratio', 'ppb'),
    # Pressure
    'pa': ('pressure', 'Pa'), 'kpa': ('pressure', 'kPa'), 'bar': ('pressure', 'bar'), 'psi': ('pressure', 'psi'),
    # Frequency
    'hz': ('frequency', 'Hz'), 'khz': ('frequency', 'kHz'), 'mhz': ('frequency', 'MHz'),
}

# Semantic concept families for lexical column matching when no dense encoder is active.
_CONCEPT_FAMILIES: Mapping[str, frozenset[str]] = {
    'country': frozenset({
        'country', 'nation', 'iso', 'iso2', 'iso3', 'iso_2', 'iso_3', 'alpha2', 'alpha3',
        'country_code', 'nation_code', 'cc', 'cntry', 'ctry', 'sovereign', 'jurisdiction',
    }),
    'state': frozenset({
        'state', 'province', 'state_code', 't_state', 'st', 'prefecture', 'territory',
    }),
    'city': frozenset({
        'city', 'metro', 'municipality', 'town', 'locality', 'location', 'hub',
    }),
    'region': frozenset({
        'region', 'area', 'zone', 'division', 'market', 'geo', 'geography',
    }),
    'postal': frozenset({'zip', 'zipcode', 'postal', 'postcode', 'postal_code'}),
    'customer': frozenset({'customer', 'client', 'buyer', 'account', 'subscriber', 'member', 'patron'}),
    'company': frozenset({'company', 'org', 'organization', 'firm', 'vendor', 'supplier', 'merchant', 'issuer', 'manufacturer', 'manu'}),
    'product': frozenset({'product', 'sku', 'item', 'part', 'commodity', 'model', 'asset', 'service'}),
    'order': frozenset({'order', 'invoice', 'transaction', 'txn', 'shipment', 'consignment', 'booking'}),
    'employee': frozenset({'employee', 'emp', 'staff', 'worker', 'person', 'user', 'agent'}),
    'airport': frozenset({'airport', 'faa', 'iata', 'icao', 'origin', 'dest', 'destination'}),
    'date': frozenset({'date', 'day', 'timestamp', 'time', 'created', 'updated', 'period', 'month', 'quarter', 'year', 'yr'}),
    'revenue': frozenset({'revenue', 'sales', 'income', 'turnover', 'proceeds', 'amount', 'total', 'value', 'gross', 'net', 'price', 'fare'}),
    'cost': frozenset({'cost', 'expense', 'spend', 'expenditure', 'fee', 'budget', 'capex', 'opex'}),
    'power': frozenset({'capacity', 'cap', 'power', 'output', 'load', 'generation', 'demand', 'mw', 'kw', 'gw'}),
    'energy': frozenset({'energy', 'consumption', 'usage', 'curtailment', 'kwh', 'mwh', 'gwh'}),
    'temperature': frozenset({'temp', 'temperature', 't2m', 'heat', 'thermal'}),
    'distance': frozenset({'distance', 'dist', 'length', 'height', 'width', 'depth', 'altitude', 'elevation', 'radius'}),
    'mass': frozenset({'weight', 'mass', 'tonnage', 'load', 'emissions', 'co2'}),
    'duration': frozenset({'duration', 'latency', 'delay', 'elapsed', 'runtime', 'downtime', 'outage'}),
    'population': frozenset({'population', 'pop', 'headcount', 'inhabitants', 'residents', 'count', 'users'}),
    'rate': frozenset({'rate', 'ratio', 'share', 'pct', 'percent', 'margin', 'yield', 'growth', 'churn'}),
}

_UNIT_SUFFIX_STRIP = frozenset({
    'usd', 'eur', 'gbp', 'jpy', 'cad', 'aud', 'chf', 'cents',
    'mw', 'kw', 'gw', 'kwh', 'mwh', 'gwh', 'ms', 'sec', 'min', 'hr', 'hrs', 'hours', 'days',
    'pct', 'percent', 'bps', 'ppm', 'ppb', 'kg', 'mg', 'g', 'lb', 'lbs', 'tonnes', 'tons', 'kt', 'kn',
    'km', 'mi', 'miles', 'm', 'cm', 'mm', 'ft', 'c', 'f', 'k', 'celsius', 'fahrenheit', 'kelvin',
    'mb', 'gb', 'tb', 'kb', 'bytes', 'hz', 'khz', 'mhz', 'mph', 'kph', 'l', 'ml', 'gal',
})

_NUMERIC_HINTS = ('int', 'float', 'double', 'dec', 'num', 'real', 'bigint', 'smallint', 'tinyint', 'hugeint')
_INT_HINTS = ('int', 'bigint', 'smallint', 'tinyint', 'hugeint', 'serial')
_STRING_HINTS = ('char', 'text', 'str', 'string', 'enum', 'uuid', 'varchar', 'nvarchar', 'clob', 'object', 'category')
_TEMPORAL_HINTS = ('date', 'time', 'timestamp')
_BOOL_HINTS = ('bool', 'bit')

_ID_TOKEN_RE = re.compile(r'(?:^|_)(?:id|key|code|iso\d*|sku|faa|iata|uuid|num|no|ref)$', re.IGNORECASE)


def make_column_card_id(source_ref: str, table_name: str, column_name: str) -> str:
    return f'{source_ref}\0{table_name}\0{column_name}'


def canonical_unit(unit: str) -> tuple[str, str] | None:
    """Return ``(dimension, canonical_symbol)`` for a recognized unit, or None."""
    if not unit or not unit.strip():
        return None
    raw = unit.strip()
    key = re.sub(r'\s+', ' ', raw.lower())
    if key in _CANONICAL_UNITS:
        return _CANONICAL_UNITS[key]
    cleaned = key.lstrip('°').strip()
    if cleaned in _CANONICAL_UNITS:
        return _CANONICAL_UNITS[cleaned]
    return ('custom', raw)


def coarse_type(dtype: str) -> str:
    low = (dtype or '').strip().lower()
    if not low:
        return 'unknown'
    if any(h in low for h in _BOOL_HINTS):
        return 'boolean'
    if any(h in low for h in _TEMPORAL_HINTS):
        return 'temporal'
    if any(h in low for h in _INT_HINTS):
        return 'integer'
    if any(h in low for h in _NUMERIC_HINTS):
        return 'number'
    if any(h in low for h in _STRING_HINTS):
        return 'string'
    return 'other'


def types_compatible(type_a: str, type_b: str, *, for_join: bool = False) -> bool:
    ca, cb = coarse_type(type_a), coarse_type(type_b)
    if 'unknown' in (ca, cb):
        return True
    if ca == cb:
        return True
    if not for_join and {ca, cb} <= {'integer', 'number'}:
        return True
    if for_join and {ca, cb} <= {'integer', 'number'}:
        # Integers can join integers; avoid joining floats with strings/dates.
        return False
    return False


def column_cards_from_table(card: TableCard) -> list[ColumnCardRecord]:
    """Expand a ``TableCard`` into one ``ColumnCardRecord`` per column."""
    records: list[ColumnCardRecord] = []
    for col in card.columns:
        unit = col.unit or extract_unit(col.name, col.description)
        records.append(ColumnCardRecord(
            col_id=make_column_card_id(card.source_ref, card.name, col.name),
            card_id=card.card_id,
            source_ref=card.source_ref,
            table_name=card.name,
            name=col.name,
            type=col.type,
            unit=unit,
            description=col.description,
            samples=col.samples,
            stats=col.stats,
            table_caption=card.caption,
        ).with_fingerprint())
    return records


def column_record_from_dict(data: Mapping[str, Any]) -> ColumnCardRecord:
    return ColumnCardRecord(
        col_id=str(data['col_id']),
        card_id=str(data['card_id']),
        source_ref=str(data['source_ref']),
        table_name=str(data['table_name']),
        name=str(data['name']),
        type=str(data.get('type', '')),
        unit=str(data.get('unit', '')),
        description=str(data.get('description', '')),
        samples=tuple(str(v) for v in (data.get('samples') or ())),
        stats=str(data.get('stats', '')),
        table_caption=str(data.get('table_caption', '')),
        fingerprint=str(data.get('fingerprint', '')),
    )


def column_card_literal(col: ColumnCardRecord) -> str:
    """Build the text representation of ``col`` embedded by DX47 ``SemanticIndex``."""
    meta_parts = []
    if col.description:
        meta_parts.append(col.description)
    if col.type:
        meta_parts.append(f'type {col.type}')
    if col.effective_unit:
        meta_parts.append(f'unit {col.effective_unit}')
    if col.table_name:
        meta_parts.append(f'table {col.table_name}')
    if col.table_caption:
        meta_parts.append(col.table_caption)
    if col.stats:
        meta_parts.append(col.stats)
    sample_text = ', '.join(col.samples[:8]) if col.samples else ''
    meta_text = ' | '.join(p for p in meta_parts if p)
    literal_parts = [f'{col.table_name}.{col.name}', meta_text]
    if sample_text:
        literal_parts.append(f'samples: {sample_text}')
    literal = fold(' | '.join(p for p in literal_parts if p)).replace('\r\n', ' ').replace('\n', ' ')
    return literal[:1200]


def detect_unit_mismatch(col_a: ColumnCardRecord, col_b: ColumnCardRecord) -> UnitMismatch | None:
    """Flag a unit mismatch between two semantically comparable columns."""
    ua_raw = col_a.effective_unit
    ub_raw = col_b.effective_unit
    if not ua_raw or not ub_raw:
        return None
    ca = canonical_unit(ua_raw)
    cb = canonical_unit(ub_raw)
    if ca is None or cb is None:
        return None
    dim_a, sym_a = ca
    dim_b, sym_b = cb
    if dim_a == dim_b and sym_a.lower() == sym_b.lower():
        return None
    cross_source = col_a.source_ref != col_b.source_ref
    left_ref = f'{col_a.source_ref}:{col_a.table_name}.{col_a.name}' if cross_source else f'{col_a.table_name}.{col_a.name}'
    right_ref = f'{col_b.source_ref}:{col_b.table_name}.{col_b.name}' if cross_source else f'{col_b.table_name}.{col_b.name}'
    if dim_a == dim_b and dim_a != 'custom':
        msg = (
            f'{dim_a} unit mismatch: {left_ref} ({sym_a}) vs '
            f'{right_ref} ({sym_b}); convert units before combining or comparing'
        )
        return UnitMismatch(
            left_source=col_a.source_ref,
            left_table=col_a.table_name,
            left_column=col_a.name,
            left_unit=sym_a,
            right_source=col_b.source_ref,
            right_table=col_b.table_name,
            right_column=col_b.name,
            right_unit=sym_b,
            dimension=dim_a,
            message=msg,
        )
    msg = (
        f'incompatible units: {left_ref} ({sym_a}, {dim_a}) vs '
        f'{right_ref} ({sym_b}, {dim_b})'
    )
    return UnitMismatch(
        left_source=col_a.source_ref,
        left_table=col_a.table_name,
        left_column=col_a.name,
        left_unit=sym_a,
        right_source=col_b.source_ref,
        right_table=col_b.table_name,
        right_column=col_b.name,
        right_unit=sym_b,
        dimension=f'{dim_a}/{dim_b}',
        message=msg,
    )


def _column_concept_tags(col: ColumnCardRecord, *, use_samples: bool = True) -> frozenset[str]:
    """Infer coarse semantic concept families from column name, description, and optional sample values."""
    tags: set[str] = set()
    name_norm = normalize_text(col.name)
    name_tokens = set(_tokenize(col.name, include_stems=True))
    desc_tokens = set(_tokenize(col.description, include_stems=True))
    # Strip unit tokens from name tokens so e.g. revenue_usd and revenue_eur keep concept 'revenue'.
    core_tokens = {t for t in name_tokens if t not in _UNIT_SUFFIX_STRIP}
    all_tokens = core_tokens | desc_tokens | {name_norm}
    for family, vocab in _CONCEPT_FAMILIES.items():
        if all_tokens & vocab:
            tags.add(family)
    # Inspect sample values for geographic entity signals (ISO codes, country/state/city names).
    if use_samples and col.samples:
        sample_prefixes: dict[str, int] = {}
        for sample in col.samples[:8]:
            for key in canonical_entity_keys(sample):
                prefix = key.split(':', 1)[0]
                sample_prefixes[prefix] = sample_prefixes.get(prefix, 0) + 1
        threshold = max(1, min(2, len(col.samples)))
        if sample_prefixes.get('country', 0) >= threshold:
            tags.add('country')
        if sample_prefixes.get('us_state', 0) >= threshold:
            tags.add('state')
        if sample_prefixes.get('city', 0) >= threshold:
            tags.add('city')
    return frozenset(tags)


def _build_column_features(col: ColumnCardRecord, *, use_samples: bool = True) -> _ColumnFeatures:
    """Precompute lexical, concept, unit and sample features once per column."""
    norm_name = normalize_text(col.name)
    name_tokens = _tokenize(col.name, include_stems=True)
    core_tokens = frozenset(t for t in name_tokens if t not in _UNIT_SUFFIX_STRIP)
    desc_tokens = core_tokens | frozenset(_tokenize(col.description, include_stems=True))
    concepts = _column_concept_tags(col, use_samples=use_samples)
    unit = canonical_unit(col.effective_unit)
    if use_samples and col.samples:
        sample_norms = frozenset(s for raw in col.samples if (s := normalize_text(raw)))
        sample_canon = frozenset(k for raw in col.samples for k in canonical_entity_keys(raw))
    else:
        sample_norms = frozenset()
        sample_canon = frozenset()
    return _ColumnFeatures(
        norm_name=norm_name,
        core_tokens=core_tokens,
        desc_tokens=desc_tokens,
        concepts=concepts,
        unit=unit,
        sample_norms=sample_norms,
        sample_canon=sample_canon,
    )


def _feature_similarity(fa: _ColumnFeatures, fb: _ColumnFeatures) -> float:
    """Fast deterministic semantic similarity between two precomputed ``_ColumnFeatures``."""
    if fa.norm_name and fa.norm_name == fb.norm_name:
        return 1.0
    if fa.core_tokens and fb.core_tokens and fa.core_tokens == fb.core_tokens:
        return 0.94

    name_jac = (
        len(fa.core_tokens & fb.core_tokens) / len(fa.core_tokens | fb.core_tokens)
        if (fa.core_tokens and fb.core_tokens)
        else 0.0
    )
    desc_jac = (
        len(fa.desc_tokens & fb.desc_tokens) / len(fa.desc_tokens | fb.desc_tokens)
        if (fa.desc_tokens and fb.desc_tokens)
        else 0.0
    )

    concept_score = 0.0
    if fa.concepts and fb.concepts:
        shared = fa.concepts & fb.concepts
        if shared:
            concept_score = 0.78 + 0.14 * (len(shared) / len(fa.concepts | fb.concepts))

    unit_score = 0.0
    if fa.unit and fb.unit and fa.unit[0] == fb.unit[0] and fa.unit[0] != 'custom':
        unit_score = 0.62 if fa.unit[1] != fb.unit[1] else 0.68

    sample_score = 0.0
    if fa.sample_norms and fb.sample_norms:
        direct = len(fa.sample_norms & fb.sample_norms) / min(len(fa.sample_norms), len(fb.sample_norms))
        sample_score = max(sample_score, 0.85 * direct)
    if fa.sample_canon and fb.sample_canon:
        canon = len(fa.sample_canon & fb.sample_canon) / min(len(fa.sample_canon), len(fb.sample_canon))
        sample_score = max(sample_score, 0.82 * canon)

    return min(1.0, max(name_jac * 0.92, desc_jac * 0.82, concept_score, unit_score, sample_score))


def _lexical_column_similarity(
    col_a: ColumnCardRecord,
    col_b: ColumnCardRecord,
    *,
    use_samples_a: bool = True,
    use_samples_b: bool = True,
) -> float:
    """Deterministic semantic similarity between two columns using names, descriptions, units, samples, and concepts."""
    return _feature_similarity(
        _build_column_features(col_a, use_samples=use_samples_a),
        _build_column_features(col_b, use_samples=use_samples_b),
    )


def measure_key_overlap(
    left_values: Sequence[str],
    right_values: Sequence[str],
    *,
    include_samples: bool = True,
) -> OverlapStats:
    """Measure exact, normalized, and canonical/code overlap between two columns' distinct values."""
    left = list(dict.fromkeys(str(v).strip() for v in left_values if v is not None and str(v).strip()))
    right = list(dict.fromkeys(str(v).strip() for v in right_values if v is not None and str(v).strip()))
    if not left or not right:
        return OverlapStats(left_distinct=len(left), right_distinct=len(right), match_mode='unmeasured')

    denom = min(len(left), len(right))
    right_set = set(right)
    exact_pairs = [(v, v) for v in left if v in right_set]
    exact_matches = len(exact_pairs)
    exact_ratio = exact_matches / denom

    right_by_norm: dict[str, str] = {}
    for v in right:
        right_by_norm.setdefault(normalize_text(v), v)
    norm_pairs: list[tuple[str, str]] = []
    for v in left:
        nv = normalize_text(v)
        if nv and nv in right_by_norm:
            norm_pairs.append((v, right_by_norm[nv]))
    norm_matches = len(norm_pairs)
    norm_ratio = norm_matches / denom

    right_by_canon: dict[str, list[str]] = {}
    for v in right:
        for key in canonical_entity_keys(v):
            right_by_canon.setdefault(key, []).append(v)
    canon_pairs: list[tuple[str, str]] = []
    matched_right_canon: set[str] = set()
    for v in left:
        nv = normalize_text(v)
        if nv and nv in right_by_norm:
            canon_pairs.append((v, right_by_norm[nv]))
            matched_right_canon.add(right_by_norm[nv])
            continue
        hit: str | None = None
        for key in canonical_entity_keys(v):
            candidates = right_by_canon.get(key)
            if candidates:
                hit = next((c for c in candidates if c not in matched_right_canon), candidates[0])
                break
        if hit is not None:
            canon_pairs.append((v, hit))
            matched_right_canon.add(hit)
    canon_matches = len(canon_pairs)
    canon_ratio = canon_matches / denom

    if exact_ratio >= 0.25 and exact_ratio >= max(norm_ratio, canon_ratio) - 0.15:
        mode: Literal['exact', 'case_insensitive', 'mapped_codes', 'low_overlap', 'unmeasured'] = 'exact'
        chosen_pairs = exact_pairs
        needs_norm = False
    elif norm_ratio >= 0.25 and norm_ratio >= canon_ratio - 0.10:
        mode = 'case_insensitive'
        chosen_pairs = norm_pairs
        needs_norm = True
    elif canon_ratio >= 0.25:
        mode = 'mapped_codes'
        chosen_pairs = canon_pairs
        needs_norm = True
    else:
        mode = 'low_overlap'
        chosen_pairs = exact_pairs or norm_pairs or canon_pairs
        needs_norm = canon_ratio > exact_ratio

    samples = tuple(chosen_pairs[:5]) if include_samples else ()
    return OverlapStats(
        left_distinct=len(left),
        right_distinct=len(right),
        exact_matches=exact_matches,
        exact_ratio=round(exact_ratio, 4),
        normalized_matches=norm_matches,
        normalized_ratio=round(norm_ratio, 4),
        canonical_matches=canon_matches,
        canonical_ratio=round(canon_ratio, 4),
        match_mode=mode,
        sample_matches=samples,
        needs_normalization=needs_norm,
    )


def _is_join_key_candidate(col: ColumnCardRecord) -> bool:
    """Filter out obvious continuous float measures from join key suggestions."""
    ctype = coarse_type(col.type)
    if ctype in ('boolean',):
        return False
    if ctype == 'number':
        # Continuous floats (especially with units like USD, MW, kg, C) are measures, not join keys.
        if col.effective_unit or not _ID_TOKEN_RE.search(col.name):
            return False
    return True


def _installed(db: sqlite3.Connection) -> bool:
    return db.execute("SELECT 1 FROM sqlite_master WHERE name = 'column_cards'").fetchone() is not None


def format_column_suggestions(
    result: ColumnSuggestionsResult,
    *,
    include_samples: bool = True,
) -> str:
    """Render join/union suggestions and unit warnings for the agent."""
    missing_note = ''
    if result.missing_tables:
        missing_note = (
            'Requested table(s) not found or not accessible: '
            + ', '.join(repr(t) for t in result.missing_tables)
            + '.'
        )

    if not result.joins and not result.unions and not result.unit_mismatches:
        base = (
            f'No join or union suggestions found across {result.tables_considered} accessible table(s). '
            'Check column descriptions with describe_table or inspect keys directly with run_sql.'
        )
        return f'{missing_note}\n{base}' if missing_note else base

    lines: list[str] = [
        f'Suggested cross-table relationships ({result.strategy}, {result.tables_considered} table(s)):',
        'These are suggestions only: confirm join cardinality, unmatched rows, and units with run_sql before relying on them.',
    ]
    if missing_note:
        lines.append(missing_note)
    if result.truncated and result.total_tables > result.tables_considered:
        lines.append(
            f'Note: scanned {result.tables_considered} of {result.total_tables} accessible tables; '
            'pass tables=[...] to focus on specific tables.'
        )
    if result.joins:
        lines.append('\nSuggested joins:')
        for j in result.joins:
            left_ref = f'{j.left_table}.{j.left_column}'
            right_ref = f'{j.right_table}.{j.right_column}'
            if j.left_source != j.right_source:
                left_ref = f'{j.left_source}:{left_ref}'
                right_ref = f'{j.right_source}:{right_ref}'
            line = f'- {left_ref} <-> {right_ref} (score={j.score:.2f}; {j.reason})'
            lines.append(line)
            if include_samples and j.overlap.sample_matches:
                pairs_txt = ', '.join(
                    f'{a!r} = {b!r}' if a == b else f'{a!r} <-> {b!r}'
                    for a, b in j.overlap.sample_matches[:4]
                )
                lines.append(f'  sample key matches: {pairs_txt}')
            if j.overlap.needs_normalization:
                lines.append('  warning: key formats differ; normalize/map values before joining and verify with run_sql.')
            for mm in j.unit_mismatches:
                lines.append(f'  unit mismatch: {mm.message}')

    if result.unions:
        lines.append('\nSuggested unions (stackable tables):')
        for u in result.unions:
            left_ref = f'{u.left_source}:{u.left_table}' if u.left_source != u.right_source else u.left_table
            right_ref = f'{u.right_source}:{u.right_table}' if u.left_source != u.right_source else u.right_table
            lines.append(
                f'- {left_ref} UNION ALL {right_ref} (score={u.score:.2f}, {len(u.alignments)} aligned columns, '
                f'{u.coverage:.0%} schema coverage)'
            )
            col_map = ', '.join(
                f'{a.left_column} <-> {a.right_column}' + (
                    f' [UNIT MISMATCH: {a.unit_mismatch.left_unit} vs {a.unit_mismatch.right_unit}]'
                    if a.unit_mismatch else ''
                )
                for a in u.alignments
            )
            lines.append(f'  column alignment: {col_map}')
            if u.unmatched_left or u.unmatched_right:
                extra = []
                if u.unmatched_left:
                    extra.append(f'{u.left_table} only: {", ".join(u.unmatched_left)}')
                if u.unmatched_right:
                    extra.append(f'{u.right_table} only: {", ".join(u.unmatched_right)}')
                lines.append(f'  unmatched columns: {"; ".join(extra)}')
            for mm in u.unit_mismatches:
                lines.append(f'  unit mismatch: {mm.message}')

    if result.unit_mismatches and not (result.joins or result.unions):
        lines.append('\nUnit mismatches flagged:')
        for mm in result.unit_mismatches:
            lines.append(f'- {mm.message}')

    return '\n'.join(lines)


@dataclass(frozen=True, slots=True)
class _ColumnFeatures:
    norm_name: str
    core_tokens: frozenset[str]
    desc_tokens: frozenset[str]
    concepts: frozenset[str]
    unit: tuple[str, str] | None
    sample_norms: frozenset[str]
    sample_canon: frozenset[str]


@dataclass(frozen=True, slots=True)
class ColumnCardRecord:
    col_id: str
    card_id: str
    source_ref: str
    table_name: str
    name: str
    type: str = ''
    unit: str = ''
    description: str = ''
    samples: tuple[str, ...] = ()
    stats: str = ''
    table_caption: str = ''
    fingerprint: str = ''

    def with_fingerprint(self) -> ColumnCardRecord:
        if self.fingerprint:
            return self
        payload = asdict(self)
        payload.pop('fingerprint', None)
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode('utf-8')
        return replace(self, fingerprint=hashlib.sha256(raw).hexdigest())

    @property
    def effective_unit(self) -> str:
        return self.unit or extract_unit(self.name, self.description)


@dataclass(frozen=True, slots=True)
class UnitMismatch:
    left_source: str
    left_table: str
    left_column: str
    left_unit: str
    right_source: str
    right_table: str
    right_column: str
    right_unit: str
    dimension: str
    message: str


@dataclass(frozen=True, slots=True)
class OverlapStats:
    left_distinct: int = 0
    right_distinct: int = 0
    exact_matches: int = 0
    exact_ratio: float = 0.0
    normalized_matches: int = 0
    normalized_ratio: float = 0.0
    canonical_matches: int = 0
    canonical_ratio: float = 0.0
    match_mode: Literal['exact', 'case_insensitive', 'mapped_codes', 'low_overlap', 'unmeasured'] = 'unmeasured'
    sample_matches: tuple[tuple[str, str], ...] = ()
    needs_normalization: bool = False

    @property
    def best_ratio(self) -> float:
        return max(self.exact_ratio, self.normalized_ratio, self.canonical_ratio)


@dataclass(frozen=True, slots=True)
class JoinSuggestion:
    left_source: str
    left_table: str
    left_column: str
    right_source: str
    right_table: str
    right_column: str
    score: float
    similarity: float
    overlap: OverlapStats
    strategy: str = 'lexical'
    unit_mismatches: tuple[UnitMismatch, ...] = ()
    reason: str = ''


@dataclass(frozen=True, slots=True)
class ColumnAlignment:
    left_column: str
    right_column: str
    similarity: float
    type_compatible: bool
    unit_mismatch: UnitMismatch | None = None


@dataclass(frozen=True, slots=True)
class UnionSuggestion:
    left_source: str
    left_table: str
    right_source: str
    right_table: str
    score: float
    coverage: float
    alignments: tuple[ColumnAlignment, ...]
    unmatched_left: tuple[str, ...] = ()
    unmatched_right: tuple[str, ...] = ()
    unit_mismatches: tuple[UnitMismatch, ...] = ()


@dataclass(frozen=True, slots=True)
class ColumnSuggestionsResult:
    joins: tuple[JoinSuggestion, ...] = ()
    unions: tuple[UnionSuggestion, ...] = ()
    unit_mismatches: tuple[UnitMismatch, ...] = ()
    strategy: str = 'lexical'
    tables_considered: int = 0
    total_tables: int = 0
    truncated: bool = False
    missing_tables: tuple[str, ...] = ()


class ColumnCardIndex:
    """SQLite + optional DX47 dense vector index over ``ColumnCardRecord``s."""

    def __init__(
        self,
        store: SQLiteStore | Path | str | None = None,
        *,
        semantic: SemanticIndex | None = None,
    ):
        self._owns_db = not hasattr(store, 'transaction')
        self._db: Any = _StandaloneDB(store) if self._owns_db else store
        self.semantic = semantic
        self.available = True
        with self._db.transaction() as db:
            if _installed(db):
                return
        self.initialize()

    def close(self) -> None:
        if self._owns_db:
            self._db.close()

    def initialize(self) -> None:
        with self._db.transaction(write=True) as db:
            for statement in _SCHEMA:
                db.execute(statement)

    def upsert(self, records: Iterable[ColumnCardRecord]) -> tuple[int, int]:
        prepared = [rec.with_fingerprint() for rec in records]
        if not prepared:
            return 0, 0
        now = time.time()
        added = updated = 0
        with self._db.transaction(write=True) as db:
            if not _installed(db):
                for statement in _SCHEMA:
                    db.execute(statement)
            has_vectors = db.execute("SELECT 1 FROM sqlite_master WHERE name='column_card_vectors'").fetchone() is not None
            existing = {
                row['col_id']: (row['id'], row['fingerprint'])
                for row in db.execute(
                    'SELECT id, col_id, fingerprint FROM column_cards WHERE col_id IN (SELECT value FROM json_each(?))',
                    (json.dumps([r.col_id for r in prepared]),),
                )
            }
            inserts = []
            updates = []
            stale_vector_ids = []
            for rec in prepared:
                prev = existing.get(rec.col_id)
                if prev is not None and prev[1] == rec.fingerprint:
                    continue
                literal = column_card_literal(rec)
                blob = json.dumps(asdict(rec), ensure_ascii=False)
                if prev is None:
                    inserts.append((
                        rec.col_id, rec.card_id, rec.source_ref, rec.table_name, rec.name,
                        rec.fingerprint, now, blob, literal,
                    ))
                    added += 1
                else:
                    row_id = prev[0]
                    updates.append((
                        rec.card_id, rec.source_ref, rec.table_name, rec.name,
                        rec.fingerprint, now, blob, literal, row_id,
                    ))
                    stale_vector_ids.append((row_id,))
                    updated += 1
            if inserts:
                db.executemany(
                    '''INSERT INTO column_cards(
                        col_id, card_id, source_ref, table_name, column_name, fingerprint, updated_at,
                        card_json, literal
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                    inserts,
                )
            if updates:
                db.executemany(
                    '''UPDATE column_cards SET
                        card_id=?, source_ref=?, table_name=?, column_name=?, fingerprint=?, updated_at=?,
                        card_json=?, literal=?
                    WHERE id=?''',
                    updates,
                )
                if has_vectors:
                    db.executemany('DELETE FROM column_card_vectors WHERE col_row_id=?', stale_vector_ids)
        return added, updated

    def sync_source(self, source_ref: str, cards: Iterable[TableCard]) -> tuple[int, int, int]:
        """Reconcile all column cards for ``source_ref`` from its ``TableCard``s."""
        records = [rec for card in cards for rec in column_cards_from_table(card)]
        keep = {r.col_id for r in records}
        added, updated = self.upsert(records)
        removed = 0
        with self._db.transaction(write=True) as db:
            if not _installed(db):
                return added, updated, 0
            existing = [
                row['col_id'] for row in db.execute(
                    'SELECT col_id FROM column_cards WHERE source_ref = ?', (source_ref,),
                )
            ]
            stale = [(cid,) for cid in existing if cid not in keep]
            if stale:
                db.executemany('DELETE FROM column_cards WHERE col_id = ?', stale)
                removed = len(stale)
        return added, updated, removed

    def remove_source(self, source_ref: str) -> int:
        with self._db.transaction(write=True) as db:
            if not _installed(db):
                return 0
            return db.execute('DELETE FROM column_cards WHERE source_ref = ?', (source_ref,)).rowcount

    def count(self, source_ref: str | None = None) -> int:
        with self._db.transaction() as db:
            if not _installed(db):
                return 0
            if source_ref is None:
                return db.execute('SELECT count(*) FROM column_cards').fetchone()[0]
            return db.execute('SELECT count(*) FROM column_cards WHERE source_ref = ?', (source_ref,)).fetchone()[0]

    def _load_scoped(
        self,
        db: sqlite3.Connection,
        allowed_cards: Sequence[str],
    ) -> tuple[list[tuple[int, ColumnCardRecord]], dict[int, np.ndarray], str]:
        if not allowed_cards or not _installed(db):
            return [], {}, 'lexical'
        rows: list[sqlite3.Row] = []
        for i in range(0, len(allowed_cards), 500):
            chunk = allowed_cards[i:i + 500]
            rows.extend(db.execute(
                'SELECT id, card_json FROM column_cards WHERE card_id IN (SELECT value FROM json_each(?)) ORDER BY source_ref, table_name, id',
                (json.dumps(chunk),),
            ).fetchall())
        records = [(int(r['id']), column_record_from_dict(json.loads(r['card_json']))) for r in rows]
        vectors: dict[int, np.ndarray] = {}
        strategy = 'lexical'
        if self.semantic is not None and self.semantic.status == 'ready' and records:
            fingerprint = getattr(self.semantic.encoder, 'fingerprint', None)
            has_dense = db.execute("SELECT 1 FROM sqlite_master WHERE name='column_card_dense'").fetchone() is not None
            if fingerprint and has_dense:
                head = db.execute('SELECT generation, profile FROM column_card_dense').fetchone()
                if head and head[1] == fingerprint:
                    dims = self.semantic.encoder.profile.dimensions
                    ids = [row_id for row_id, _ in records]
                    for i in range(0, len(ids), 500):
                        for vrow in db.execute(
                            'SELECT col_row_id, vector FROM column_card_vectors WHERE col_row_id IN (SELECT value FROM json_each(?))',
                            (json.dumps(ids[i:i + 500]),),
                        ).fetchall():
                            vec = np.frombuffer(vrow['vector'], dtype='<f4')
                            if len(vec) == dims:
                                vectors[int(vrow['col_row_id'])] = vec
                    if len(vectors) == len(records):
                        strategy = 'hybrid'
        return records, vectors, strategy

    def suggest(
        self,
        *,
        allowed_cards: Iterable[str],
        focus_cards: Collection[str] | None = None,
        kind: Literal['all', 'join', 'union'] = 'all',
        value_provider: Callable[[str, str, str], Sequence[str] | None] | None = None,
        allow_column_values: Callable[[ColumnCardRecord], bool] | None = None,
        include_samples: bool = True,
        limit: int = 8,
        max_unscoped_tables: int = MAX_UNSCOPED_TABLES,
    ) -> ColumnSuggestionsResult:
        """Suggest cross-table joins, unions, and unit mismatches strictly within ``allowed_cards``."""
        allowed = list(dict.fromkeys(allowed_cards))
        if not allowed:
            return ColumnSuggestionsResult()
        focus = set(focus_cards) if focus_cards else None

        # Cap unscoped scans before loading column cards so large projects stay fast.
        total_tables = len(allowed)
        truncated = False
        if focus is None and max_unscoped_tables > 0 and len(allowed) > max_unscoped_tables:
            allowed = allowed[:max_unscoped_tables]
            truncated = True
        elif focus is not None and len(focus) >= 2:
            # When comparing >=2 named focus tables, only those tables can participate.
            allowed = [cid for cid in allowed if cid in focus]

        with self._db.transaction() as db:
            records, vectors, strategy = self._load_scoped(db, allowed)
        if not records:
            return ColumnSuggestionsResult(strategy=strategy, total_tables=total_tables, truncated=truncated)

        by_table: dict[str, list[tuple[int, ColumnCardRecord]]] = {}
        for row_id, rec in records:
            by_table.setdefault(rec.card_id, []).append((row_id, rec))

        table_ids = list(by_table)
        if len(table_ids) < 2:
            return ColumnSuggestionsResult(
                strategy=strategy,
                tables_considered=len(table_ids),
                total_tables=total_tables,
                truncated=truncated,
            )

        # Precompute per-column value permission and lexical features once: O(T * C).
        col_items: list[tuple[int, ColumnCardRecord]] = []
        col_allow_vals: list[bool] = []
        col_features: list[_ColumnFeatures] = []
        col_table_idx: list[int] = []
        table_index_map = {tid: idx for idx, tid in enumerate(table_ids)}
        for tid in table_ids:
            t_idx = table_index_map[tid]
            for item in by_table[tid]:
                rec = item[1]
                allowed_vals = bool(include_samples) and (
                    allow_column_values is None or bool(allow_column_values(rec))
                )
                col_items.append(item)
                col_allow_vals.append(allowed_vals)
                col_features.append(_build_column_features(rec, use_samples=allowed_vals))
                col_table_idx.append(t_idx)

        focus_t_indices: set[int] | None = (
            {table_index_map[tid] for tid in focus if tid in table_index_map}
            if focus is not None
            else None
        )

        # Inverted posting indices prefilter candidate cross-table column pairs in near-linear time.
        postings: dict[tuple[str, str], list[int]] = {}
        for idx, feat in enumerate(col_features):
            if feat.norm_name:
                postings.setdefault(('n', feat.norm_name), []).append(idx)
            for tok in feat.desc_tokens:
                postings.setdefault(('t', tok), []).append(idx)
            for concept in feat.concepts:
                postings.setdefault(('c', concept), []).append(idx)
            if feat.unit and feat.unit[0] != 'custom':
                postings.setdefault(('u', feat.unit[0]), []).append(idx)
            for sn in feat.sample_norms:
                postings.setdefault(('sn', sn), []).append(idx)
            for sc in feat.sample_canon:
                postings.setdefault(('sc', sc), []).append(idx)

        def pair_allowed(ia: int, ib: int) -> bool:
            ta, tb = col_table_idx[ia], col_table_idx[ib]
            if ta == tb:
                return False
            if focus_t_indices is not None:
                if len(focus_t_indices) == 1:
                    if ta not in focus_t_indices and tb not in focus_t_indices:
                        return False
                elif ta not in focus_t_indices or tb not in focus_t_indices:
                    return False
            return True

        # A description token, unit or sample shared by many columns says little and would
        # cost a quadratic number of pairs, so unscoped scans skip such buckets; exact
        # names and concepts always count.
        max_generic = max(_GENERIC_BUCKET_MIN, len(table_ids) // 2)
        candidate_pairs: set[tuple[int, int]] = set()
        for (signal, _), bucket in postings.items():
            if len(bucket) < 2:
                continue
            if focus_t_indices is not None and len(focus_t_indices) == 1:
                focus_bucket = [i for i in bucket if col_table_idx[i] in focus_t_indices]
                if not focus_bucket:
                    continue
                for ia in focus_bucket:
                    ta = col_table_idx[ia]
                    for ib in bucket:
                        if col_table_idx[ib] != ta:
                            candidate_pairs.add((ia, ib) if ia < ib else (ib, ia))
            else:
                if signal not in ('n', 'c') and len(bucket) > max_generic:
                    continue
                for pos, ia in enumerate(bucket):
                    ta = col_table_idx[ia]
                    for ib in bucket[pos + 1:]:
                        if col_table_idx[ib] != ta and pair_allowed(ia, ib):
                            candidate_pairs.add((ia, ib))

        # Batched dense vector candidate generation when embeddings are available.
        dense_cos: dict[tuple[int, int], float] = {}
        if vectors:
            vec_indices = [i for i, (row_id, _) in enumerate(col_items) if row_id in vectors]
            if len(vec_indices) >= 2:
                mat = np.stack([vectors[col_items[i][0]] for i in vec_indices], axis=0)
                if focus_t_indices is not None and len(focus_t_indices) == 1:
                    q_pos = [p for p, i in enumerate(vec_indices) if col_table_idx[i] in focus_t_indices]
                    if q_pos:
                        sims = mat[q_pos] @ mat.T
                        for row_idx, qp in enumerate(q_pos):
                            ia = vec_indices[qp]
                            row_sims = sims[row_idx]
                            hits = np.flatnonzero(row_sims >= _CANDIDATE_MIN_SIM)
                            if len(hits) > _DENSE_TOP_K:
                                top_idx = np.argpartition(row_sims[hits], -_DENSE_TOP_K)[-_DENSE_TOP_K:]
                                hits = hits[top_idx]
                            for hp in hits:
                                ib = vec_indices[int(hp)]
                                if pair_allowed(ia, ib):
                                    key = (ia, ib) if ia < ib else (ib, ia)
                                    val = float(row_sims[int(hp)])
                                    if math.isfinite(val):
                                        dense_cos[key] = val
                                        candidate_pairs.add(key)
                else:
                    sims = mat @ mat.T
                    n_vec = len(vec_indices)
                    for qp in range(n_vec):
                        ia = vec_indices[qp]
                        row_sims = sims[qp, qp + 1:]
                        hits = np.flatnonzero(row_sims >= _CANDIDATE_MIN_SIM)
                        if len(hits) > _DENSE_TOP_K:
                            top_idx = np.argpartition(row_sims[hits], -_DENSE_TOP_K)[-_DENSE_TOP_K:]
                            hits = hits[top_idx]
                        for rel in hits:
                            ib = vec_indices[qp + 1 + int(rel)]
                            if pair_allowed(ia, ib):
                                key = (ia, ib)
                                val = float(row_sims[int(rel)])
                                if math.isfinite(val):
                                    dense_cos[key] = val
                                    candidate_pairs.add(key)

        # Score only candidate cross-table column pairs and group by table pair.
        by_table_pair: dict[tuple[str, str], list[tuple[float, int, int]]] = {}
        for ia, ib in candidate_pairs:
            ta, tb = col_table_idx[ia], col_table_idx[ib]
            if ta > tb:
                ia, ib = ib, ia
                ta, tb = tb, ta
            lex = _feature_similarity(col_features[ia], col_features[ib])
            sim = lex
            cos = dense_cos.get((ia, ib) if ia < ib else (ib, ia))
            if cos is None:
                id_a, id_b = col_items[ia][0], col_items[ib][0]
                if id_a in vectors and id_b in vectors:
                    raw_cos = float(np.dot(vectors[id_a], vectors[id_b]))
                    if math.isfinite(raw_cos) and raw_cos > 0:
                        cos = raw_cos
            if cos is not None and cos > 0:
                sim = min(1.0, max(lex, 0.55 * cos + 0.45 * lex, cos * 0.92))
            if sim < _CANDIDATE_MIN_SIM:
                continue
            tpair = (table_ids[ta], table_ids[tb])
            by_table_pair.setdefault(tpair, []).append((sim, ia, ib))

        value_cache: dict[tuple[str, str, str], list[str]] = {}

        def values_for(idx: int) -> list[str]:
            if not col_allow_vals[idx]:
                return []
            rec = col_items[idx][1]
            key = (rec.source_ref, rec.table_name, rec.name)
            if key in value_cache:
                return value_cache[key]
            vals: list[str] = []
            if value_provider is not None:
                provided = value_provider(rec.source_ref, rec.table_name, rec.name)
                if provided is not None:
                    vals = [str(v) for v in provided if v is not None and str(v).strip()]
                # Never fall back to rec.samples when value_provider returned None (withheld/unavailable).
            elif rec.samples:
                vals = list(rec.samples)
            value_cache[key] = vals
            return vals

        joins: list[JoinSuggestion] = []
        unions: list[UnionSuggestion] = []
        all_mismatches: dict[tuple[str, str, str, str, str, str], UnitMismatch] = {}

        for (tid_a, tid_b), scored_pairs in by_table_pair.items():
            cols_a = by_table[tid_a]
            cols_b = by_table[tid_b]
            scored_pairs.sort(key=lambda x: -x[0])

            # 1. Detect unit mismatches across comparable columns of this table pair.
            table_mismatches: list[UnitMismatch] = []
            for sim, ia, ib in scored_pairs:
                if sim < 0.55:
                    break
                rec_a, rec_b = col_items[ia][1], col_items[ib][1]
                if mm := detect_unit_mismatch(rec_a, rec_b):
                    table_mismatches.append(mm)
                    mk = (mm.left_source, mm.left_table, mm.left_column, mm.right_source, mm.right_table, mm.right_column)
                    all_mismatches.setdefault(mk, mm)

            # 2. Join candidates: compatible key types, strong semantic similarity or value overlap.
            if kind in ('all', 'join'):
                for sim, ia, ib in scored_pairs:
                    rec_a, rec_b = col_items[ia][1], col_items[ib][1]
                    if not (_is_join_key_candidate(rec_a) and _is_join_key_candidate(rec_b)):
                        continue
                    if not types_compatible(rec_a.type, rec_b.type, for_join=True):
                        continue
                    vals_a = values_for(ia)
                    vals_b = values_for(ib)
                    pair_show_samples = include_samples and col_allow_vals[ia] and col_allow_vals[ib]
                    overlap = measure_key_overlap(vals_a, vals_b, include_samples=pair_show_samples)
                    if overlap.match_mode == 'low_overlap' and sim < 0.72:
                        continue
                    if overlap.match_mode == 'unmeasured' and sim < 0.65:
                        continue
                    if overlap.match_mode == 'unmeasured':
                        score = sim * 0.75
                    elif overlap.match_mode == 'low_overlap':
                        score = sim * 0.45 + overlap.best_ratio * 0.35
                    else:
                        score = 0.45 * sim + 0.55 * overlap.best_ratio
                    reason_parts = []
                    if rec_a.name.lower() == rec_b.name.lower():
                        reason_parts.append('same column name')
                    elif strategy == 'hybrid':
                        reason_parts.append('embedded column card match')
                    else:
                        reason_parts.append('semantic column match')
                    if overlap.match_mode == 'exact':
                        reason_parts.append(f'{overlap.exact_ratio:.0%} exact key overlap ({overlap.exact_matches}/{min(overlap.left_distinct, overlap.right_distinct)})')
                    elif overlap.match_mode == 'case_insensitive':
                        reason_parts.append(f'{overlap.normalized_ratio:.0%} case-folded overlap (normalize case/whitespace)')
                    elif overlap.match_mode == 'mapped_codes':
                        reason_parts.append(
                            f'{overlap.exact_ratio:.0%} exact / {overlap.canonical_ratio:.0%} mapped-code overlap '
                            '(code normalization required)'
                        )
                    elif overlap.match_mode == 'low_overlap':
                        reason_parts.append(f'low measured value overlap ({overlap.best_ratio:.0%})')
                    else:
                        reason_parts.append('key overlap not measured')
                    joins.append(JoinSuggestion(
                        left_source=rec_a.source_ref,
                        left_table=rec_a.table_name,
                        left_column=rec_a.name,
                        right_source=rec_b.source_ref,
                        right_table=rec_b.table_name,
                        right_column=rec_b.name,
                        score=round(score, 4),
                        similarity=round(sim, 4),
                        overlap=overlap,
                        strategy=strategy,
                        unit_mismatches=tuple(table_mismatches),
                        reason='; '.join(reason_parts),
                    ))

            # 3. Union candidates: greedy 1-to-1 column alignment across both tables.
            if kind in ('all', 'union') and len(cols_a) >= 2 and len(cols_b) >= 2 and len(scored_pairs) >= 2:
                used_a: set[str] = set()
                used_b: set[str] = set()
                alignments: list[ColumnAlignment] = []
                union_mismatches: list[UnitMismatch] = []
                for sim, ia, ib in scored_pairs:
                    if sim < 0.55:
                        break
                    rec_a, rec_b = col_items[ia][1], col_items[ib][1]
                    if rec_a.name in used_a or rec_b.name in used_b:
                        continue
                    compat = types_compatible(rec_a.type, rec_b.type, for_join=False)
                    if not compat:
                        continue
                    used_a.add(rec_a.name)
                    used_b.add(rec_b.name)
                    mm = detect_unit_mismatch(rec_a, rec_b)
                    if mm is not None:
                        union_mismatches.append(mm)
                        mk = (mm.left_source, mm.left_table, mm.left_column, mm.right_source, mm.right_table, mm.right_column)
                        all_mismatches.setdefault(mk, mm)
                    alignments.append(ColumnAlignment(
                        left_column=rec_a.name,
                        right_column=rec_b.name,
                        similarity=round(sim, 4),
                        type_compatible=compat,
                        unit_mismatch=mm,
                    ))
                min_cols = min(len(cols_a), len(cols_b))
                max_cols = max(len(cols_a), len(cols_b))
                coverage = len(alignments) / max_cols if max_cols else 0.0
                min_coverage = len(alignments) / min_cols if min_cols else 0.0
                if len(alignments) >= 2 and min_coverage >= 0.6 and coverage >= 0.5:
                    mean_sim = sum(a.similarity for a in alignments) / len(alignments)
                    union_score = round(0.55 * mean_sim + 0.45 * coverage, 4)
                    unmatched_a = tuple(rec.name for _, rec in cols_a if rec.name not in used_a)
                    unmatched_b = tuple(rec.name for _, rec in cols_b if rec.name not in used_b)
                    unions.append(UnionSuggestion(
                        left_source=cols_a[0][1].source_ref,
                        left_table=cols_a[0][1].table_name,
                        right_source=cols_b[0][1].source_ref,
                        right_table=cols_b[0][1].table_name,
                        score=union_score,
                        coverage=round(coverage, 4),
                        alignments=tuple(alignments),
                        unmatched_left=unmatched_a,
                        unmatched_right=unmatched_b,
                        unit_mismatches=tuple(union_mismatches),
                    ))

        joins.sort(key=lambda j: (-j.score, -j.overlap.best_ratio, j.left_table, j.right_table))
        unions.sort(key=lambda u: (-u.score, -u.coverage, u.left_table, u.right_table))
        return ColumnSuggestionsResult(
            joins=tuple(joins[:limit]),
            unions=tuple(unions[:limit]),
            unit_mismatches=tuple(all_mismatches.values()),
            strategy=strategy,
            tables_considered=len(table_ids),
            total_tables=total_tables,
            truncated=truncated,
        )
