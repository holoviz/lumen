"""Bounded categorical distinct-value index and fuzzy/alias/semantic value matcher.

Stores distinct values of categorical columns inside the same SQLite WAL
database as ``TableCardIndex`` (or a standalone WAL/in-memory DB), with strict
per-column and project-wide size bounds. Supports exact, normalized, alias
(countries, ISO-2/ISO-3, US states, major city/metro abbreviations, common
business abbreviations), acronym/abbreviation, token/substring, typo
(Damerau-Levenshtein), and optional DX47 dense semantic matching.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
import unicodedata

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .table_cards import _StandaloneDB, make_card_id

if TYPE_CHECKING:
    from .embeddings import SemanticIndex
    from .store import SQLiteStore

MAX_VALUES_PER_COLUMN = 500
MAX_TOTAL_VALUES = 50_000
MAX_VALUE_CHARS = 160
MAX_CARDINALITY_INDEX = 5_000

# Thresholds for unambiguous automatic matching (e.g. empty-query retry and filter resolution).
AUTO_MATCH_MIN_SCORE = 0.80
AUTO_MATCH_MARGIN = 0.08
DEFAULT_MATCH_MIN_SCORE = 0.62

_WS_RE = re.compile(r'\s+')
_PUNCT_RE = re.compile(r'[^a-z0-9\s]+')
_TOKEN_RE = re.compile(r'[a-z0-9]+')
_ACRONYM_RAW_RE = re.compile(r'^[A-Za-z](?:[.\s]?[A-Za-z]){1,4}\.?$')
_STOP_INITIALS = frozenset({'of', 'the', 'and', 'for', 'in', 'de', 'la', 'le', 'du'})
# Null/missing sentinels must only match exact/normalized forms, never fuzzy aliases or acronyms.
_NULL_SENTINELS = frozenset({'na', 'n/a', 'n.a', 'n.a.', 'null', 'none', 'nan', 'nil'})
# Common two-letter words that should not auto-match multi-word initialisms when written in lowercase/titlecase.
_COMMON_TWO_LETTER_WORDS = frozenset({
    'am', 'an', 'as', 'at', 'be', 'by', 'do', 'go', 'he', 'if',
    'in', 'is', 'it', 'me', 'my', 'na', 'no', 'of', 'on', 'or',
    'so', 'to', 'up', 'we',
})

_SCHEMA = (
    '''CREATE TABLE IF NOT EXISTS categorical_columns (
        id INTEGER PRIMARY KEY,
        col_key TEXT UNIQUE NOT NULL,
        card_id TEXT NOT NULL,
        source_ref TEXT NOT NULL,
        table_name TEXT NOT NULL,
        column_name TEXT NOT NULL,
        fingerprint TEXT NOT NULL,
        total_distinct INTEGER NOT NULL,
        complete INTEGER NOT NULL,
        updated_at REAL NOT NULL
    )''',
    'CREATE INDEX IF NOT EXISTS categorical_columns_by_source ON categorical_columns(source_ref)',
    'CREATE INDEX IF NOT EXISTS categorical_columns_by_card ON categorical_columns(card_id)',
    '''CREATE TABLE IF NOT EXISTS categorical_values (
        id INTEGER PRIMARY KEY,
        col_row_id INTEGER NOT NULL REFERENCES categorical_columns(id) ON DELETE CASCADE,
        value TEXT NOT NULL,
        folded TEXT NOT NULL,
        canonical TEXT NOT NULL,
        row_count INTEGER NOT NULL,
        UNIQUE(col_row_id, value)
    )''',
    'CREATE INDEX IF NOT EXISTS categorical_values_by_col ON categorical_values(col_row_id, row_count DESC)',
)

# ---------------------------------------------------------------------------
# Compact canonical entity / alias tables (countries, US states, cities, orgs)
# ---------------------------------------------------------------------------

_COUNTRY_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ('us', ('us', 'usa', 'u s', 'u s a', 'united states', 'united states of america', 'america')),
    ('gb', ('gb', 'gbr', 'uk', 'u k', 'united kingdom', 'great britain', 'britain')),
    ('ca', ('ca', 'can', 'canada')),
    ('de', ('de', 'deu', 'ger', 'germany', 'deutschland')),
    ('fr', ('fr', 'fra', 'france')),
    ('it', ('it', 'ita', 'italy', 'italia')),
    ('es', ('es', 'esp', 'spain', 'espana')),
    ('nl', ('nl', 'nld', 'netherlands', 'the netherlands', 'holland')),
    ('be', ('be', 'bel', 'belgium')),
    ('ch', ('ch', 'che', 'switzerland', 'swiss')),
    ('at', ('at', 'aut', 'austria')),
    ('se', ('se', 'swe', 'sweden')),
    ('no', ('no', 'nor', 'norway')),
    ('dk', ('dk', 'dnk', 'denmark')),
    ('fi', ('fi', 'fin', 'finland')),
    ('ie', ('ie', 'irl', 'ireland')),
    ('pt', ('pt', 'prt', 'portugal')),
    ('pl', ('pl', 'pol', 'poland')),
    ('cz', ('cz', 'cze', 'czechia', 'czech republic')),
    ('gr', ('gr', 'grc', 'greece')),
    ('hu', ('hu', 'hun', 'hungary')),
    ('ro', ('ro', 'rou', 'romania')),
    ('ua', ('ua', 'ukr', 'ukraine')),
    ('ru', ('ru', 'rus', 'russia', 'russian federation')),
    ('tr', ('tr', 'tur', 'turkey', 'turkiye')),
    ('jp', ('jp', 'jpn', 'japan')),
    ('cn', ('cn', 'chn', 'prc', 'china', 'peoples republic of china')),
    ('kr', ('kr', 'kor', 'south korea', 'republic of korea', 'korea')),
    ('in', ('in', 'ind', 'india')),
    ('au', ('au', 'aus', 'australia')),
    ('nz', ('nz', 'nzl', 'new zealand')),
    ('sg', ('sg', 'sgp', 'singapore')),
    ('hk', ('hk', 'hkg', 'hong kong')),
    ('tw', ('tw', 'twn', 'taiwan')),
    ('id', ('id', 'idn', 'indonesia')),
    ('my', ('my', 'mys', 'malaysia')),
    ('th', ('th', 'tha', 'thailand')),
    ('vn', ('vn', 'vnm', 'vietnam', 'viet nam')),
    ('ph', ('ph', 'phl', 'philippines')),
    ('mx', ('mx', 'mex', 'mexico')),
    ('br', ('br', 'bra', 'brazil', 'brasil')),
    ('ar', ('ar', 'arg', 'argentina')),
    ('cl', ('cl', 'chl', 'chile')),
    ('co', ('co', 'col', 'colombia')),
    ('pe', ('pe', 'per', 'peru')),
    ('za', ('za', 'zaf', 'south africa')),
    ('eg', ('eg', 'egy', 'egypt')),
    ('ng', ('ng', 'nga', 'nigeria')),
    ('ke', ('ke', 'ken', 'kenya')),
    ('ma', ('ma', 'mar', 'morocco')),
    ('sa', ('sa', 'sau', 'saudi arabia', 'ksa')),
    ('ae', ('ae', 'are', 'uae', 'united arab emirates')),
    ('il', ('il', 'isr', 'israel')),
    ('qa', ('qa', 'qat', 'qatar')),
    ('pk', ('pk', 'pak', 'pakistan')),
    ('bd', ('bd', 'bgd', 'bangladesh')),
    ('is', ('is', 'isl', 'iceland')),
    ('lu', ('lu', 'lux', 'luxembourg')),
    ('sk', ('sk', 'svk', 'slovakia')),
    ('si', ('si', 'svn', 'slovenia')),
    ('hr', ('hr', 'hrv', 'croatia')),
    ('bg', ('bg', 'bgr', 'bulgaria')),
    ('ee', ('ee', 'est', 'estonia')),
    ('lv', ('lv', 'lva', 'latvia')),
    ('lt', ('lt', 'ltu', 'lithuania')),
)

_US_STATE_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ('al', ('al', 'alabama')),
    ('ak', ('ak', 'alaska')),
    ('az', ('az', 'arizona')),
    ('ar', ('ar', 'arkansas')),
    ('ca', ('ca', 'california', 'cali')),
    ('co', ('co', 'colorado')),
    ('ct', ('ct', 'connecticut')),
    ('de', ('de', 'delaware')),
    ('dc', ('dc', 'd c', 'district of columbia', 'washington dc', 'washington d c')),
    ('fl', ('fl', 'florida')),
    ('ga', ('ga', 'georgia')),
    ('hi', ('hi', 'hawaii')),
    ('id', ('id', 'idaho')),
    ('il', ('il', 'illinois')),
    ('in', ('in', 'indiana')),
    ('ia', ('ia', 'iowa')),
    ('ks', ('ks', 'kansas')),
    ('ky', ('ky', 'kentucky')),
    ('la', ('la', 'louisiana')),
    ('me', ('me', 'maine')),
    ('md', ('md', 'maryland')),
    ('ma', ('ma', 'massachusetts', 'mass')),
    ('mi', ('mi', 'michigan')),
    ('mn', ('mn', 'minnesota')),
    ('ms', ('ms', 'mississippi')),
    ('mo', ('mo', 'missouri')),
    ('mt', ('mt', 'montana')),
    ('ne', ('ne', 'nebraska')),
    ('nv', ('nv', 'nevada')),
    ('nh', ('nh', 'new hampshire')),
    ('nj', ('nj', 'new jersey')),
    ('nm', ('nm', 'new mexico')),
    ('ny', ('ny', 'new york')),
    ('nc', ('nc', 'north carolina')),
    ('nd', ('nd', 'north dakota')),
    ('oh', ('oh', 'ohio')),
    ('ok', ('ok', 'oklahoma')),
    ('or', ('or', 'oregon')),
    ('pa', ('pa', 'pennsylvania', 'penn')),
    ('pr', ('pr', 'puerto rico')),
    ('ri', ('ri', 'rhode island')),
    ('sc', ('sc', 'south carolina')),
    ('sd', ('sd', 'south dakota')),
    ('tn', ('tn', 'tennessee')),
    ('tx', ('tx', 'texas')),
    ('ut', ('ut', 'utah')),
    ('vt', ('vt', 'vermont')),
    ('va', ('va', 'virginia')),
    ('wa', ('wa', 'washington')),
    ('wv', ('wv', 'west virginia')),
    ('wi', ('wi', 'wisconsin')),
    ('wy', ('wy', 'wyoming')),
)

_CITY_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ('nyc', ('nyc', 'n y c', 'new york city', 'new york ny', 'new york')),
    ('la', ('la', 'l a', 'los angeles', 'los angeles ca')),
    ('sf', ('sf', 's f', 'san fran', 'san francisco', 'san francisco ca', 'bay area')),
    ('dc', ('dc', 'd c', 'washington dc', 'washington d c', 'district of columbia')),
    ('chi', ('chi', 'chicago', 'chicago il')),
    ('phl', ('philly', 'philadelphia', 'philadelphia pa')),
    ('bos', ('bos', 'boston', 'boston ma')),
    ('sea', ('sea', 'seattle', 'seattle wa')),
    ('atl', ('atl', 'atlanta', 'atlanta ga')),
    ('mia', ('mia', 'miami', 'miami fl')),
    ('dal', ('dal', 'dfw', 'dallas', 'dallas tx')),
    ('hou', ('hou', 'houston', 'houston tx')),
    ('den', ('den', 'denver', 'denver co')),
    ('phx', ('phx', 'phoenix', 'phoenix az')),
    ('las', ('vegas', 'las vegas', 'las vegas nv')),
    ('nola', ('nola', 'new orleans', 'new orleans la')),
    ('pdx', ('pdx', 'portland', 'portland or')),
    ('aus', ('atx', 'austin', 'austin tx')),
    ('sd', ('sd', 'san diego', 'san diego ca')),
    ('msp', ('msp', 'minneapolis', 'minneapolis mn', 'twin cities')),
    ('det', ('det', 'detroit', 'detroit mi')),
    ('slc', ('slc', 'salt lake city', 'salt lake city ut')),
    ('stl', ('stl', 'st louis', 'saint louis', 'st louis mo')),
    ('ldn', ('ldn', 'london', 'london uk')),
    ('par', ('par', 'paris', 'paris fr', 'paris france')),
    ('ber', ('ber', 'berlin', 'berlin de', 'berlin germany')),
    ('tyo', ('tyo', 'tokyo', 'tokyo jp', 'tokyo japan')),
    ('syd', ('syd', 'sydney', 'sydney au', 'sydney australia')),
    ('tor', ('tor', 'yyz', 'toronto', 'toronto on', 'toronto canada')),
    ('ams', ('ams', 'amsterdam', 'amsterdam nl')),
    ('dxb', ('dxb', 'dubai', 'dubai uae')),
)

_DOMAIN_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ('jan', ('jan', 'january')),
    ('feb', ('feb', 'february')),
    ('mar', ('mar', 'march')),
    ('apr', ('apr', 'april')),
    ('may', ('may',)),
    ('jun', ('jun', 'june')),
    ('jul', ('jul', 'july')),
    ('aug', ('aug', 'august')),
    ('sep', ('sep', 'sept', 'september')),
    ('oct', ('oct', 'october')),
    ('nov', ('nov', 'november')),
    ('dec', ('dec', 'december')),
    ('north_america', ('nam', 'north america')),
    ('latin_america', ('latam', 'latin america')),
    ('europe', ('eu', 'eur', 'europe', 'european union')),
    ('emea', ('emea', 'europe middle east africa', 'europe middle east and africa')),
    ('apac', ('apac', 'asia pacific')),
    ('manufacturing', ('mfg', 'manufacturing')),
    ('technology', ('tech', 'technology')),
    ('engineering', ('eng', 'engg', 'engineering')),
    ('operations', ('ops', 'operations')),
    ('finance', ('fin', 'finance')),
    ('healthcare', ('health', 'healthcare', 'health care')),
    ('government', ('gov', 'govt', 'government')),
    ('education', ('edu', 'education')),
    ('international', ('intl', 'international')),
    ('enterprise', ('ent', 'enterprise')),
    ('smb', ('smb', 'small and medium business', 'small medium business')),
)


def _build_alias_lookup() -> dict[str, frozenset[str]]:
    table: dict[str, set[str]] = {}
    groups = (
        ('country', _COUNTRY_ALIASES),
        ('us_state', _US_STATE_ALIASES),
        ('city', _CITY_ALIASES),
        ('domain', _DOMAIN_ALIASES),
    )
    for prefix, entries in groups:
        for code, aliases in entries:
            key = f'{prefix}:{code}'
            for alias in aliases:
                table.setdefault(alias, set()).add(key)
    return {k: frozenset(v) for k, v in table.items()}


_ALIAS_LOOKUP: dict[str, frozenset[str]] = _build_alias_lookup()


def make_value_col_key(source_ref: str, table_name: str, column_name: str) -> str:
    return f'{source_ref}\0{table_name}\0{column_name}'


def normalize_text(text: str) -> str:
    """Accent-fold, lowercase, strip punctuation, and collapse whitespace."""
    if not text:
        return ''
    decomposed = unicodedata.normalize('NFKD', text)
    ascii_text = ''.join(ch for ch in decomposed if not unicodedata.combining(ch))
    cleaned = _PUNCT_RE.sub(' ', ascii_text.lower())
    return _WS_RE.sub(' ', cleaned).strip()


def _primary_head(text: str) -> str:
    """Leading locality/entity segment before a comma or parenthetical qualifier."""
    head = text.split(',', 1)[0]
    head = head.split('(', 1)[0]
    return normalize_text(head)


def canonical_entity_keys(text: str) -> frozenset[str]:
    """Return canonical entity keys for ``text`` (country, US state, city, domain aliases)."""
    norm = normalize_text(text)
    if not norm:
        return frozenset()
    keys = set(_ALIAS_LOOKUP.get(norm, ()))
    head = _primary_head(text)
    if head and head != norm:
        # For "City, ST" or "City, Country", keep city/domain aliases from the locality head
        # so "NYC" matches "New York, NY", without letting "New York, NY" pretend to be a country.
        for key in _ALIAS_LOOKUP.get(head, ()):
            if key.startswith(('city:', 'domain:')):
                keys.add(key)
    return frozenset(keys)


def _abbreviates(short_raw: str, long_raw: str) -> bool:
    """Whether ``short_raw`` is a multi-word initialism of ``long_raw`` (e.g. ``'GE' <-> 'General Electric'``)."""
    raw = short_raw.strip()
    if not raw or not _ACRONYM_RAW_RE.fullmatch(raw):
        return False
    short = normalize_text(raw).replace(' ', '')
    if not (2 <= len(short) <= 5 and short.isalpha()):
        return False
    if len(short) == 2 and not raw.isupper() and short in _COMMON_TWO_LETTER_WORDS:
        return False
    words = [w for w in _TOKEN_RE.findall(normalize_text(long_raw)) if w.isalpha() and w not in _STOP_INITIALS]
    if len(words) < 2:
        return False
    initials = ''.join(w[0] for w in words)
    return short == initials


def _damerau_levenshtein(a: str, b: str) -> int:
    """Optimal string alignment edit distance (handles adjacent character transpositions as 1 edit)."""
    la, lb = len(a), len(b)
    if a == b:
        return 0
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev2 = list(range(lb + 1))
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        curr = [i] + [0] * lb
        ai = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            best = min(
                prev[j] + 1,       # deletion
                curr[j - 1] + 1,   # insertion
                prev[j - 1] + cost,  # substitution
            )
            if i > 1 and j > 1 and ai == b[j - 2] and a[i - 2] == b[j - 1]:
                best = min(best, prev2[j - 2] + 1)  # transposition
            curr[j] = best
        prev2, prev = prev, curr
    return prev[lb]


def _edit_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    max_len = max(len(a), len(b))
    # Fast bound check before computing full DP matrix.
    if abs(len(a) - len(b)) > max(2, int(max_len * 0.4)):
        return 0.0
    dist = _damerau_levenshtein(a, b)
    return max(0.0, 1.0 - dist / max_len)


def _token_jaccard(a_tokens: Sequence[str], b_tokens: Sequence[str]) -> float:
    sa, sb = set(a_tokens), set(b_tokens)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def score_value_pair(query: str, candidate: str) -> tuple[float, str]:
    """Score how well user-supplied ``query`` matches stored value ``candidate``.

    Returns ``(score, reason)`` where ``score`` is in ``[0.0, 1.0]``.
    """
    q_strip = query.strip()
    c_strip = candidate.strip()
    if not q_strip or not c_strip:
        return 0.0, ''
    if q_strip == c_strip:
        return 1.0, 'exact'

    q_norm = normalize_text(q_strip)
    c_norm = normalize_text(c_strip)
    if not q_norm or not c_norm:
        return 0.0, ''
    if q_norm == c_norm:
        return 0.98, 'normalized'

    # Null/missing sentinels (e.g. 'N/A', 'None', 'null') must never fuzzy-match unrelated real values.
    if q_strip.lower() in _NULL_SENTINELS or c_strip.lower() in _NULL_SENTINELS:
        return 0.0, ''

    c_head = _primary_head(c_strip)
    q_head = _primary_head(q_strip)
    if c_head and q_norm == c_head:
        return 0.95, 'locality'
    if q_head and q_head == c_norm:
        return 0.93, 'locality'

    q_keys = canonical_entity_keys(q_strip)
    c_keys = canonical_entity_keys(c_strip)
    if q_keys and c_keys and (q_keys & c_keys):
        # Prefer city/country/state match over generic overlap.
        return 0.94, 'alias'

    if _abbreviates(q_strip, c_strip) or _abbreviates(c_strip, q_strip):
        return 0.88, 'abbreviation'
    if c_head and (_abbreviates(q_strip, c_head) or _abbreviates(c_head, q_strip)):
        return 0.87, 'abbreviation'

    q_tokens = _TOKEN_RE.findall(q_norm)
    c_tokens = _TOKEN_RE.findall(c_norm)
    c_head_tokens = _TOKEN_RE.findall(c_head) if c_head else c_tokens

    # Exact prefix / multi-token containment (e.g. "San Fran" -> "San Francisco, CA"). The
    # score reaches AUTO_MATCH_MIN_SCORE only once the query covers half of the candidate
    # (or 60% for containment), so "India" only suggests "Indianapolis".
    if len(q_norm) >= 3:
        if c_head and c_head.startswith(q_norm):
            ratio = len(q_norm) / max(len(c_head), 1)
            return round(0.70 + 0.20 * ratio, 4), 'prefix'
        if c_norm.startswith(q_norm):
            ratio = len(q_norm) / max(len(c_norm), 1)
            return round(0.69 + 0.20 * ratio, 4), 'prefix'
        if q_tokens and all(
            any(ct.startswith(qt) for ct in c_head_tokens) for qt in q_tokens
        ):
            coverage = sum(map(len, q_tokens)) / max(sum(map(len, c_head_tokens)), 1)
            return round(0.68 + 0.20 * coverage, 4), 'prefix'

    # Whole-word containment (e.g. "Northern California" inside "offshore Northern California").
    if len(q_norm) >= 3 and re.search(rf'(?<!\w){re.escape(q_norm)}(?!\w)', c_norm):
        coverage = len(q_norm) / max(len(c_norm), 1)
        return round(0.68 + 0.20 * coverage, 4), 'substring'
    if len(c_norm) >= 4 and re.search(rf'(?<!\w){re.escape(c_norm)}(?!\w)', q_norm):
        coverage = len(c_norm) / max(len(q_norm), 1)
        return round(0.67 + 0.20 * coverage, 4), 'substring'

    # Typo / edit distance against both full normalized text and primary head.
    best_edit = _edit_similarity(q_norm, c_norm)
    if c_head and c_head != c_norm:
        best_edit = max(best_edit, _edit_similarity(q_norm, c_head))
    # Require >= 4 chars on at least one side for typo matching so short 2-3 letter codes don't collide.
    if max(len(q_norm), len(c_head or c_norm)) >= 4 and min(len(q_norm), len(c_head or c_norm)) >= 3:
        if best_edit >= 0.72:
            # Slightly penalize distance so aliases/exact matches outrank typos.
            return round(min(0.91, best_edit * 0.96), 4), 'typo'

    # Token-level fuzzy overlap for multi-word strings with a typo in one word (e.g. "San Fransisco").
    if len(q_tokens) >= 2 and len(c_head_tokens) >= 2:
        matched_scores = []
        for qt in q_tokens:
            best_t = max((_edit_similarity(qt, ct) for ct in c_head_tokens), default=0.0)
            matched_scores.append(best_t)
        avg_tok = sum(matched_scores) / len(matched_scores)
        len_ratio = min(len(q_tokens), len(c_head_tokens)) / max(len(q_tokens), len(c_head_tokens))
        combined = avg_tok * (0.7 + 0.3 * len_ratio)
        if combined >= 0.74:
            return round(min(0.89, combined * 0.95), 4), 'typo'

    jac = _token_jaccard(q_tokens, c_tokens)
    if jac >= 0.5:
        return round(0.65 + 0.18 * jac, 4), 'token'

    return 0.0, ''


def _semantic_scores(
    query: str,
    candidates: Sequence[tuple[str, int]],
    semantic: SemanticIndex | None,
) -> dict[str, float]:
    """Optional DX47 local encoder cosine similarity for value disambiguation."""
    if semantic is None or semantic.status != 'ready' or not candidates:
        return {}
    fingerprint = getattr(semantic.encoder, 'fingerprint', None)
    if not fingerprint:
        return {}
    profile = semantic.encoder.profile
    capped = list(candidates[:128])
    try:
        q_raw = semantic.encoder.encode([profile.query_prefix + query], fingerprint, min(semantic.timeout, 1.5))
        q_vec = np.asarray(q_raw, dtype='<f4').reshape(1, profile.dimensions)
        q_norm = np.linalg.norm(q_vec, axis=1, keepdims=True)
        q_vec = (q_vec / np.where(q_norm > 0, q_norm, 1.0))[0]
        vals = [profile.passage_prefix + v for v, _ in capped]
        v_raw = semantic.encoder.encode(vals, fingerprint, min(semantic.timeout, 1.5))
        v_mat = np.asarray(v_raw, dtype='<f4').reshape(len(vals), profile.dimensions)
        v_norms = np.linalg.norm(v_mat, axis=1, keepdims=True)
        v_mat = v_mat / np.where(v_norms > 0, v_norms, 1.0)
        sims = v_mat @ q_vec
        return {
            v: float(s) for (v, _), s in zip(capped, sims, strict=True)
            if math.isfinite(float(s)) and float(s) >= 0.55
        }
    except Exception:  # cleanup: ignore[blind-except] Fail open to lexical/alias/fuzzy matching.
        return {}


def match_value_candidates(
    query: str,
    stored: Sequence[tuple[str, int]] | Sequence[str],
    *,
    limit: int = 8,
    min_score: float = DEFAULT_MATCH_MIN_SCORE,
    semantic: SemanticIndex | None = None,
    complete: bool = True,
    total_distinct: int | None = None,
) -> ValueMatchResult:
    """Match ``query`` against stored categorical values, ranked by confidence and frequency."""
    pairs: list[tuple[str, int]] = [
        (item[0], int(item[1])) if isinstance(item, tuple) else (str(item), 1)
        for item in stored
    ]
    total = len(pairs) if total_distinct is None else total_distinct
    if not query or not query.strip() or not pairs:
        return ValueMatchResult(query=query, matches=(), complete=complete, total_distinct=total)

    counts = dict(pairs)
    scored: dict[str, tuple[float, str, int]] = {}
    for val, count in pairs:
        score, reason = score_value_pair(query, val)
        if score >= min_score:
            scored[val] = (score, reason, count)

    # Consult optional local semantic encoder when lexical/alias matching found no high-confidence hit.
    top_lexical = max((item[0] for item in scored.values()), default=0.0)
    if semantic is not None and top_lexical < AUTO_MATCH_MIN_SCORE and query.strip().lower() not in _NULL_SENTINELS:
        for val, sim in _semantic_scores(query, pairs, semantic).items():
            # Map cosine similarity [0.55, 1.0] into [0.68, 0.90] so true semantic synonyms surface cleanly.
            sem_score = round(min(0.90, 0.68 + 0.48 * (sim - 0.55)), 4)
            prev = scored.get(val)
            count = counts.get(val, 1)
            if prev is None or sem_score > prev[0]:
                scored[val] = (sem_score, 'semantic', count)

    ranked = sorted(
        (ValueMatch(value=v, score=s, reason=r, count=c) for v, (s, r, c) in scored.items()),
        key=lambda m: (-round(m.score, 4), -m.count, len(m.value), m.value.lower()),
    )
    return ValueMatchResult(
        query=query,
        matches=tuple(ranked[:limit]),
        complete=complete,
        total_distinct=total,
    )


def _installed(db: sqlite3.Connection) -> bool:
    return db.execute("SELECT 1 FROM sqlite_master WHERE name = 'categorical_columns'").fetchone() is not None


@dataclass(frozen=True, slots=True)
class ValueMatch:
    value: str
    score: float
    reason: str
    count: int = 0


@dataclass(frozen=True, slots=True)
class ValueMatchResult:
    query: str
    matches: tuple[ValueMatch, ...] = ()
    complete: bool = True
    total_distinct: int = 0

    @property
    def best(self) -> ValueMatch | None:
        """Top match when it is high-confidence and unambiguous; else None."""
        if not self.matches:
            return None
        top = self.matches[0]
        if top.score < AUTO_MATCH_MIN_SCORE:
            return None
        if len(self.matches) > 1:
            second = self.matches[1]
            if top.score - second.score < AUTO_MATCH_MARGIN and second.score >= AUTO_MATCH_MIN_SCORE:
                return None
        return top

    @property
    def ambiguous(self) -> bool:
        if len(self.matches) < 2:
            return False
        top, second = self.matches[0], self.matches[1]
        return top.score >= DEFAULT_MATCH_MIN_SCORE and (top.score - second.score) < AUTO_MATCH_MARGIN


class ValueIndex:
    """Bounded SQLite index of distinct categorical values for fuzzy/alias/semantic matching."""

    def __init__(
        self,
        store: SQLiteStore | Path | str | None = None,
        *,
        max_values_per_column: int = MAX_VALUES_PER_COLUMN,
        max_total_values: int = MAX_TOTAL_VALUES,
        semantic: SemanticIndex | None = None,
    ):
        self._owns_db = not hasattr(store, 'transaction')
        self._db: Any = _StandaloneDB(store) if self._owns_db else store
        self.max_values_per_column = max(1, int(max_values_per_column))
        self.max_total_values = max(self.max_values_per_column, int(max_total_values))
        self.semantic = semantic
        self.initialize()

    def close(self) -> None:
        if self._owns_db:
            self._db.close()

    def initialize(self) -> None:
        with self._db.transaction(write=True) as db:
            for statement in _SCHEMA:
                db.execute(statement)

    def _evict_if_needed(self, db: sqlite3.Connection, incoming: int, protect_col_key: str) -> None:
        # Exclude the column being refreshed because its old rows are replaced in this transaction.
        current = db.execute(
            '''SELECT count(*)
               FROM categorical_values v
               JOIN categorical_columns c ON c.id = v.col_row_id
               WHERE c.col_key != ?''',
            (protect_col_key,),
        ).fetchone()[0]
        if current + incoming <= self.max_total_values:
            return
        rows = db.execute(
            '''SELECT c.id, c.col_key, count(v.id) AS n
               FROM categorical_columns c
               LEFT JOIN categorical_values v ON v.col_row_id = c.id
               WHERE c.col_key != ?
               GROUP BY c.id
               ORDER BY c.updated_at ASC, c.id ASC''',
            (protect_col_key,),
        ).fetchall()
        for row in rows:
            if current + incoming <= self.max_total_values:
                break
            db.execute('DELETE FROM categorical_columns WHERE id = ?', (row['id'],))
            current -= int(row['n'])

    def upsert_column(
        self,
        source_ref: str,
        table_name: str,
        column_name: str,
        values: Sequence[tuple[str, int]],
        *,
        total_distinct: int | None = None,
        complete: bool = True,
        fingerprint: str = '',
    ) -> bool:
        """Store or refresh bounded distinct values for one categorical column. Returns True if written."""
        cleaned: list[tuple[str, int]] = []
        seen: set[str] = set()
        dropped = False
        for raw_val, raw_count in values:
            text = str(raw_val).strip()
            if not text or text in seen:
                continue
            if len(text) > MAX_VALUE_CHARS or len(cleaned) >= self.max_values_per_column:
                dropped = True
                if len(cleaned) >= self.max_values_per_column:
                    break
                continue
            seen.add(text)
            cleaned.append((text, max(0, int(raw_count))))
        if not cleaned:
            self.remove_column(source_ref, table_name, column_name)
            return False

        # A list missing any stored value is not exhaustive, whatever the caller said.
        is_complete = bool(complete) and not dropped and (total_distinct is None or total_distinct <= len(cleaned))
        distinct_total = len(cleaned) if total_distinct is None else max(len(cleaned), int(total_distinct))
        fp = fingerprint or hashlib.sha256(
            json.dumps([distinct_total, is_complete, cleaned], ensure_ascii=False).encode('utf-8')
        ).hexdigest()
        col_key = make_value_col_key(source_ref, table_name, column_name)
        card_id = make_card_id(source_ref, table_name)
        now = time.time()

        with self._db.transaction(write=True) as db:
            if not _installed(db):
                for statement in _SCHEMA:
                    db.execute(statement)
            prev = db.execute(
                'SELECT id, fingerprint FROM categorical_columns WHERE col_key = ?',
                (col_key,),
            ).fetchone()
            if prev is not None and prev['fingerprint'] == fp:
                return False
            self._evict_if_needed(db, len(cleaned), col_key)
            if prev is None:
                cur = db.execute(
                    '''INSERT INTO categorical_columns(
                        col_key, card_id, source_ref, table_name, column_name,
                        fingerprint, total_distinct, complete, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                    (col_key, card_id, source_ref, table_name, column_name, fp, distinct_total, int(is_complete), now),
                )
                col_row_id = cur.lastrowid
            else:
                col_row_id = prev['id']
                db.execute(
                    '''UPDATE categorical_columns
                       SET fingerprint=?, total_distinct=?, complete=?, updated_at=?
                       WHERE id=?''',
                    (fp, distinct_total, int(is_complete), now, col_row_id),
                )
                db.execute('DELETE FROM categorical_values WHERE col_row_id = ?', (col_row_id,))
            db.executemany(
                '''INSERT INTO categorical_values(col_row_id, value, folded, canonical, row_count)
                   VALUES (?, ?, ?, ?, ?)''',
                [
                    (
                        col_row_id,
                        val,
                        normalize_text(val),
                        ','.join(sorted(canonical_entity_keys(val))),
                        cnt,
                    )
                    for val, cnt in cleaned
                ],
            )
        return True

    def remove_column(self, source_ref: str, table_name: str, column_name: str) -> int:
        col_key = make_value_col_key(source_ref, table_name, column_name)
        with self._db.transaction(write=True) as db:
            if not _installed(db):
                return 0
            return db.execute('DELETE FROM categorical_columns WHERE col_key = ?', (col_key,)).rowcount

    def remove_table(self, source_ref: str, table_name: str) -> int:
        card_id = make_card_id(source_ref, table_name)
        with self._db.transaction(write=True) as db:
            if not _installed(db):
                return 0
            return db.execute('DELETE FROM categorical_columns WHERE card_id = ?', (card_id,)).rowcount

    def remove_source(self, source_ref: str) -> int:
        with self._db.transaction(write=True) as db:
            if not _installed(db):
                return 0
            return db.execute('DELETE FROM categorical_columns WHERE source_ref = ?', (source_ref,)).rowcount

    def prune_source_tables(self, source_ref: str, keep_card_ids: Collection[str]) -> int:
        keep = set(keep_card_ids)
        with self._db.transaction(write=True) as db:
            if not _installed(db):
                return 0
            rows = db.execute(
                'SELECT id, card_id FROM categorical_columns WHERE source_ref = ?',
                (source_ref,),
            ).fetchall()
            stale = [(row['id'],) for row in rows if row['card_id'] not in keep]
            if not stale:
                return 0
            db.executemany('DELETE FROM categorical_columns WHERE id = ?', stale)
            return len(stale)

    def get_values(
        self,
        source_ref: str,
        table_name: str,
        column_name: str,
        *,
        allowed_cards: Collection[str] | None = None,
    ) -> tuple[list[tuple[str, int]], bool, int] | None:
        """Return ``(values_with_counts, complete, total_distinct)`` if indexed and authorized."""
        card_id = make_card_id(source_ref, table_name)
        if allowed_cards is not None and card_id not in allowed_cards:
            return None
        col_key = make_value_col_key(source_ref, table_name, column_name)
        with self._db.transaction() as db:
            if not _installed(db):
                return None
            meta = db.execute(
                'SELECT id, complete, total_distinct FROM categorical_columns WHERE col_key = ?',
                (col_key,),
            ).fetchone()
            if meta is None:
                return None
            rows = db.execute(
                'SELECT value, row_count FROM categorical_values WHERE col_row_id = ? ORDER BY row_count DESC, value ASC',
                (meta['id'],),
            ).fetchall()
            return [(str(r['value']), int(r['row_count'])) for r in rows], bool(meta['complete']), int(meta['total_distinct'])

    def indexed_columns(
        self,
        source_ref: str,
        table_name: str,
        *,
        allowed_cards: Collection[str] | None = None,
    ) -> list[str]:
        """The columns of ``table_name`` with indexed values, if authorized."""
        if allowed_cards is not None and make_card_id(source_ref, table_name) not in allowed_cards:
            return []
        with self._db.transaction() as db:
            if not _installed(db):
                return []
            rows = db.execute(
                'SELECT column_name FROM categorical_columns WHERE source_ref = ? AND table_name = ? ORDER BY column_name',
                (source_ref, table_name),
            ).fetchall()
        return [str(r['column_name']) for r in rows]

    def match(
        self,
        source_ref: str,
        table_name: str,
        column_name: str,
        query: str,
        *,
        allowed_cards: Collection[str] | None = None,
        limit: int = 8,
        min_score: float = DEFAULT_MATCH_MIN_SCORE,
    ) -> ValueMatchResult | None:
        """Match ``query`` against the indexed categorical values of ``(source_ref, table_name, column_name)``."""
        entry = self.get_values(source_ref, table_name, column_name, allowed_cards=allowed_cards)
        if entry is None:
            return None
        values, complete, total_distinct = entry
        return match_value_candidates(
            query,
            values,
            limit=limit,
            min_score=min_score,
            semantic=self.semantic,
            complete=complete,
            total_distinct=total_distinct,
        )

    def stats(self) -> dict[str, int]:
        with self._db.transaction() as db:
            if not _installed(db):
                return {'columns': 0, 'values': 0}
            cols = db.execute('SELECT count(*) FROM categorical_columns').fetchone()[0]
            vals = db.execute('SELECT count(*) FROM categorical_values').fetchone()[0]
            return {'columns': int(cols), 'values': int(vals)}
