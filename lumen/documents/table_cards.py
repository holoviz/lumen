"""Table cards and hybrid search in the same SQLite WAL index as document passages.

A ``TableCard`` captures the meaning of any table Lumen can see: its name,
caption, origin (connection, file, PDF page, URL), columns with types and units,
sample values, basic statistics, and for published document tables, the
surrounding heading and prose.

``TableCardIndex`` stores cards in SQLite FTS5 alongside ``PassageIndex`` (or in
a standalone SQLite database when a project has no document store), computes
scoped BM25 strictly over the caller's authorized tables, fuses with DX47 dense
embeddings via ``SemanticIndex``, and optionally applies a cross-encoder
reranker. Callers must always pass the exact set of authorized card IDs for the
current user so unauthorized tables never leak hits or corpus statistics.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
import time
import weakref

from collections.abc import (
    Callable, Iterable, Iterator, Mapping, Sequence,
)
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit, urlunsplit

from .chunking import WORD, Section, fold
from .extractors.pdf import CAPTION
from .index import _fts5, _read, _terms
from .models import DocumentError, Page, TableCandidate

if TYPE_CHECKING:
    from .embeddings import SemanticIndex
    from .publications import Publication, Publications
    from .store import SQLiteStore

OriginKind = Literal['database', 'warehouse', 'upload', 'document', 'web', 'file', 'source']

_SCHEMA = (
    '''CREATE TABLE IF NOT EXISTS table_cards (
        id INTEGER PRIMARY KEY,
        card_id TEXT UNIQUE NOT NULL,
        source_ref TEXT NOT NULL,
        table_name TEXT NOT NULL,
        fingerprint TEXT NOT NULL,
        updated_at REAL NOT NULL,
        card_json TEXT NOT NULL,
        literal TEXT NOT NULL,
        title_terms TEXT NOT NULL,
        columns_terms TEXT NOT NULL,
        body_terms TEXT NOT NULL,
        tokens INTEGER NOT NULL
    )''',
    'CREATE INDEX IF NOT EXISTS table_cards_by_source ON table_cards(source_ref)',
    '''CREATE VIRTUAL TABLE IF NOT EXISTS table_card_fts USING fts5(
        title_terms, columns_terms, body_terms,
        content='table_cards', content_rowid='id', tokenize='ascii'
    )''',
    '''CREATE TRIGGER IF NOT EXISTS table_card_insert AFTER INSERT ON table_cards BEGIN
        INSERT INTO table_card_fts(rowid, title_terms, columns_terms, body_terms)
        VALUES (new.id, new.title_terms, new.columns_terms, new.body_terms);
    END''',
    '''CREATE TRIGGER IF NOT EXISTS table_card_delete AFTER DELETE ON table_cards BEGIN
        INSERT INTO table_card_fts(table_card_fts, rowid, title_terms, columns_terms, body_terms)
        VALUES ('delete', old.id, old.title_terms, old.columns_terms, old.body_terms);
    END''',
    '''CREATE TRIGGER IF NOT EXISTS table_card_update AFTER UPDATE OF title_terms, columns_terms, body_terms ON table_cards BEGIN
        INSERT INTO table_card_fts(table_card_fts, rowid, title_terms, columns_terms, body_terms)
        VALUES ('delete', old.id, old.title_terms, old.columns_terms, old.body_terms);
        INSERT INTO table_card_fts(rowid, title_terms, columns_terms, body_terms)
        VALUES (new.id, new.title_terms, new.columns_terms, new.body_terms);
    END''',
)

# Scoped BM25 strictly over table_scope (authorized cards only). Never uses global
# FTS5 corpus statistics so denied tables cannot affect IDF or scores.
_RANK_CARDS = '''
    WITH corpus AS (
        SELECT count(*) AS n, sum(c.tokens) * 1.0 / count(*) AS avg_len
        FROM table_scope s JOIN table_cards c ON c.id = s.id
    ), hits AS MATERIALIZED (
        SELECT c.id, term.value, c.tokens,
               (2.5 * (length(c.title_terms) - length(replace(c.title_terms, ' ' || term.value || ' ', ''))) +
                1.5 * (length(c.columns_terms) - length(replace(c.columns_terms, ' ' || term.value || ' ', ''))) +
                1.0 * (length(c.body_terms) - length(replace(c.body_terms, ' ' || term.value || ' ', ''))))
                / (length(term.value) + 2) AS tf
        FROM json_each(:terms) term CROSS JOIN table_card_fts f
        JOIN table_cards c ON c.id = f.rowid
        JOIN table_scope s ON s.id = c.id
        WHERE table_card_fts MATCH ('"' || replace(term.value, '"', '""') || '"')
    ), frequencies AS (
        SELECT *, count(*) OVER (PARTITION BY value) AS df FROM hits
    ), scores AS (
        SELECT id, sum(ln(1 + (n - df + 0.5) / (df + 0.5)) *
               tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * tokens / avg_len))) AS score
        FROM frequencies CROSS JOIN corpus GROUP BY id
    )
    SELECT c.*, scores.score AS rank_score
    FROM scores JOIN table_cards c USING (id)
    ORDER BY instr(c.literal, :phrase) > 0 DESC,
             CASE WHEN :boost THEN identifier_hits(c.literal) END DESC,
             scores.score DESC, c.source_ref, c.table_name
    LIMIT 64
'''

_STOPWORDS = frozenset({
    'a', 'about', 'all', 'an', 'and', 'any', 'are', 'as', 'at', 'be', 'by', 'can',
    'data', 'do', 'does', 'each', 'find', 'for', 'from', 'get', 'has', 'have', 'how',
    'in', 'is', 'it', 'its', 'list', 'many', 'me', 'most', 'much', 'of', 'on', 'or',
    'our', 'per', 'show', 'some', 'table', 'tables', 'that', 'the', 'their', 'there',
    'these', 'this', 'those', 'to', 'what', 'when', 'where', 'which', 'who', 'with',
})

_CAMEL_RE = re.compile(r'([a-z0-9])([A-Z])|([A-Z]+)([A-Z][a-z])')
_IDENT_SPLIT_RE = re.compile(r'[_\-./:\\]+')

# Recognised unit suffixes on column names (lowercase, after final underscore).
_SUFFIX_UNITS: Mapping[str, str] = {
    'usd': 'USD', 'eur': 'EUR', 'gbp': 'GBP', 'jpy': 'JPY', 'cad': 'CAD', 'aud': 'AUD', 'chf': 'CHF',
    'cents': 'cents', 'mw': 'MW', 'kw': 'kW', 'gw': 'GW', 'kwh': 'kWh', 'mwh': 'MWh', 'gwh': 'GWh',
    'ms': 'ms', 'msec': 'ms', 'sec': 's', 'secs': 's', 'seconds': 's', 'min': 'min', 'mins': 'min',
    'minutes': 'min', 'hr': 'h', 'hrs': 'h', 'hours': 'h', 'days': 'days', 'months': 'months', 'years': 'years',
    'pct': '%', 'percent': '%', 'percentage': '%', 'bps': 'bps', 'ppm': 'ppm', 'ppb': 'ppb',
    'kg': 'kg', 'mg': 'mg', 'ug': 'ug', 'grams': 'g', 'g': 'g', 'lb': 'lb', 'lbs': 'lb', 'tonnes': 't', 'tons': 't',
    'km': 'km', 'mi': 'mi', 'miles': 'mi', 'meters': 'm', 'metres': 'm', 'cm': 'cm', 'mm': 'mm', 'ft': 'ft',
    'celsius': 'C', 'fahrenheit': 'F', 'kelvin': 'K', 'degc': 'C', 'degf': 'F',
    'mb': 'MB', 'gb': 'GB', 'tb': 'TB', 'kb': 'KB', 'bytes': 'bytes', 'hz': 'Hz', 'khz': 'kHz', 'mhz': 'MHz',
    'mph': 'mph', 'kph': 'km/h', 'knots': 'kt', 'bar': 'bar', 'psi': 'psi', 'pa': 'Pa', 'kpa': 'kPa',
    'liters': 'L', 'litres': 'L', 'ml': 'mL', 'gal': 'gal', 'sqft': 'sq ft', 'sqm': 'sq m',
}

_PAREN_UNIT_RE = re.compile(
    r'[\(\[]\s*('
    r'(?:[$€£¥%]|'
    r'USD|EUR|GBP|JPY|CAD|AUD|CHF|MW|kW|GW|kWh|MWh|GWh|ms|sec|min|hr|hrs|days|pct|bps|ppm|ppb|'
    r'kg|mg|g|lb|lbs|tonnes|tons|km|mi|cm|mm|ft|m|L|mL|gal|MB|GB|TB|KB|bytes|Hz|kHz|MHz|mph|km/h|'
    r'°?C|°?F|K|bar|psi|Pa|kPa|sq\s*ft|sq\s*m|tCO2e?|CO2e|kWh/m2|MW/h|mg/dL|mmol/L|mmHg|bpm|'
    r'kt|Mt|users|rows|units|items|cases|beds|flights|orders|vehicles|patients|incidents|hours|minutes|seconds|months|years)'
    r'(?:\s*/\s*[A-Za-z0-9]+)?'
    r')\s*[\)\]]'
)
_TABLE_CAPTION_RE = re.compile(r'^(?:table|tab\.|figure|fig\.)\s+\w', re.IGNORECASE)
_IN_UNIT_RE = re.compile(
    r'\bin\s+(USD|EUR|GBP|JPY|MW|kW|GW|kWh|MWh|milliseconds|seconds|minutes|hours|days|'
    r'percent|percentage|kilograms|grams|pounds|tonnes|kilometers|miles|meters|celsius|fahrenheit|kelvin|'
    r'megabytes|gigabytes|terabytes|bytes|liters|gallons|basis\s+points)\b',
    re.IGNORECASE,
)


def extract_unit(name: str, description: str = '', metadata: Mapping[str, Any] | None = None) -> str:
    """Infer a measurement unit from column metadata, label/description parentheses, or common suffixes."""
    if metadata:
        for key in ('unit', 'units'):
            val = metadata.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()[:32]
    for text in (name, description):
        if not text:
            continue
        if match := _PAREN_UNIT_RE.search(text):
            return match.group(1).strip()
    if description and (match := _IN_UNIT_RE.search(description)):
        return match.group(1).strip()
    parts = [p.lower() for p in _IDENT_SPLIT_RE.split(name.strip()) if p]
    if len(parts) >= 2 and parts[-1] in _SUFFIX_UNITS:
        return _SUFFIX_UNITS[parts[-1]]
    return ''


def sanitize_url(url: str) -> str:
    """Keep scheme, host, port and path of a URL, stripping credentials, query strings and fragments."""
    try:
        parsed = urlsplit(url.strip())
    except ValueError:
        return ''
    if not parsed.scheme or not parsed.hostname:
        return ''
    host = parsed.hostname
    if ':' in host:
        host = f'[{host}]'
    netloc = f'{host}:{parsed.port}' if parsed.port else host
    return urlunsplit((parsed.scheme.lower(), netloc, parsed.path, '', ''))


def make_card_id(source_ref: str, table_name: str) -> str:
    """Stable unique key for one table in one source."""
    return f'{source_ref}\0{table_name}'


def _stem(word: str) -> str:
    """Lightweight deterministic singular/base stem so plural/verb paraphrases match in FTS5."""
    if len(word) <= 3 or not word.isalpha():
        return word
    if word.endswith('ies') and len(word) > 4:
        return word[:-3] + 'y'
    if word.endswith(('ches', 'shes', 'sses', 'xes', 'zes')) and len(word) > 5:
        return word[:-2]
    if word.endswith('ing') and len(word) > 5:
        base = word[:-3]
        if len(base) >= 3 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if word.endswith('ed') and len(word) > 4 and not word.endswith('eed'):
        base = word[:-2]
        if len(base) >= 3 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if word.endswith('s') and not word.endswith(('ss', 'us', 'is', 'os')):
        return word[:-1]
    return word


def _tokenize(text: str, *, include_stems: bool = True) -> list[str]:
    """Fold text, split camelCase/snake_case identifiers, and optionally emit light stems."""
    if not text:
        return []
    expanded = _CAMEL_RE.sub(r'\1\3 \2\4', text)
    folded = fold(expanded)
    tokens: list[str] = []
    for raw in WORD.findall(folded):
        tokens.append(raw)
        if include_stems:
            st = _stem(raw)
            if st != raw:
                tokens.append(st)
    return tokens


def _query_terms(query: str) -> tuple[str, list[str]]:
    """Normalized phrase and up to 32 distinct search terms for scoped BM25."""
    phrase = fold(query.strip()).replace('\r\n', ' ')
    raw_words = _tokenize(query, include_stems=True)
    # Prefer content terms; keep stopwords only if the entire query consists of stopwords.
    content = [w for w in raw_words if w not in _STOPWORDS]
    chosen = content if content else raw_words
    return phrase, list(dict.fromkeys(chosen))[:32]


@dataclass(frozen=True, slots=True)
class ColumnCard:
    name: str
    type: str = ''
    unit: str = ''
    description: str = ''
    samples: tuple[str, ...] = ()
    stats: str = ''


@dataclass(frozen=True, slots=True)
class TableOrigin:
    kind: OriginKind = 'source'
    label: str = ''
    source_ref: str = ''
    connection: str = ''
    file: str = ''
    page: int | None = None
    pages: tuple[int, ...] = ()
    locator: str = ''
    url: str = ''
    document_id: str = ''
    publication_ref: str = ''


@dataclass(frozen=True, slots=True)
class TableCard:
    card_id: str
    source_ref: str
    name: str
    caption: str = ''
    origin: TableOrigin = TableOrigin()
    columns: tuple[ColumnCard, ...] = ()
    row_count: int | None = None
    stats_summary: str = ''
    surrounding_heading: str = ''
    surrounding_text: str = ''
    dialect: str = ''
    schema_fingerprint: str = ''

    def with_fingerprint(self) -> TableCard:
        if self.schema_fingerprint:
            return self
        return replace(self, schema_fingerprint=compute_card_fingerprint(self))


@dataclass(frozen=True, slots=True)
class TableCardHit:
    card: TableCard
    score: float
    rank: int


@dataclass(frozen=True, slots=True)
class TableSearchResult:
    status: Literal['ok', 'not_found', 'index_unavailable']
    hits: tuple[TableCardHit, ...] = ()
    strategy: str = 'lexical'
    total_scoped: int = 0
    truncated: bool = False


def card_to_dict(card: TableCard) -> dict[str, Any]:
    return asdict(card)


def card_from_dict(data: Mapping[str, Any]) -> TableCard:
    origin_data = dict(data.get('origin') or {})
    if 'pages' in origin_data and origin_data['pages'] is not None:
        origin_data['pages'] = tuple(int(p) for p in origin_data['pages'])
    columns = tuple(
        ColumnCard(
            name=str(col.get('name', '')),
            type=str(col.get('type', '')),
            unit=str(col.get('unit', '')),
            description=str(col.get('description', '')),
            samples=tuple(str(v) for v in (col.get('samples') or ())),
            stats=str(col.get('stats', '')),
        )
        for col in (data.get('columns') or ())
    )
    return TableCard(
        card_id=str(data['card_id']),
        source_ref=str(data['source_ref']),
        name=str(data['name']),
        caption=str(data.get('caption', '')),
        origin=TableOrigin(**origin_data),
        columns=columns,
        row_count=data.get('row_count'),
        stats_summary=str(data.get('stats_summary', '')),
        surrounding_heading=str(data.get('surrounding_heading', '')),
        surrounding_text=str(data.get('surrounding_text', '')),
        dialect=str(data.get('dialect', '')),
        schema_fingerprint=str(data.get('schema_fingerprint', '')),
    )


def compute_card_fingerprint(card: TableCard) -> str:
    payload = card_to_dict(card)
    payload.pop('schema_fingerprint', None)
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def card_search_fields(card: TableCard) -> tuple[str, str, str, str, int]:
    """Build ``(literal, title_terms, columns_terms, body_terms, token_count)`` for FTS5 and dense encoding."""
    title_parts = [card.name]
    if card.caption:
        title_parts.append(card.caption)
    if card.surrounding_heading:
        title_parts.append(card.surrounding_heading)

    col_parts = []
    sample_parts = []
    for col in card.columns:
        pieces = [col.name]
        if col.type:
            pieces.append(col.type)
        if col.unit:
            pieces.append(col.unit)
        if col.description:
            pieces.append(col.description)
        col_parts.append(' '.join(pieces))
        if col.samples:
            sample_parts.append(' '.join(col.samples[:6]))
        if col.stats:
            sample_parts.append(col.stats)

    body_parts = []
    origin = card.origin
    for value in (origin.label, origin.kind, origin.connection, origin.file, origin.url, origin.locator):
        if value:
            body_parts.append(value)
    if origin.pages:
        body_parts.append(' '.join(f'page {p}' for p in origin.pages[:6]))
    elif origin.page is not None:
        body_parts.append(f'page {origin.page}')
    if card.stats_summary:
        body_parts.append(card.stats_summary)
    body_parts.extend(sample_parts)
    if card.surrounding_text:
        body_parts.append(card.surrounding_text)

    title_text = ' | '.join(p for p in title_parts if p)
    columns_text = ', '.join(p for p in col_parts if p)
    body_text = ' | '.join(p for p in body_parts if p)

    title_tokens = _tokenize(title_text)
    col_tokens = _tokenize(columns_text)
    body_tokens = _tokenize(body_text)
    token_count = max(1, len(title_tokens) + len(col_tokens) + len(body_tokens))

    literal_parts = [p for p in (title_text, columns_text, body_text) if p]
    literal = fold(' | '.join(literal_parts)).replace('\r\n', ' ').replace('\n', ' ')
    return (
        literal[:4000],
        _terms(title_tokens),
        _terms(col_tokens),
        _terms(body_tokens),
        token_count,
    )


def format_table_card(
    card: TableCard,
    *,
    include_samples: bool = True,
    masked_columns: frozenset[str] = frozenset(),
    max_columns: int = 16,
) -> str:
    """Compact prompt-ready rendering of one table card for the agent."""
    header = f'- {card.name} (source: {card.source_ref}'
    if card.dialect:
        header += f', {card.dialect} SQL'
    if card.row_count is not None:
        header += f', {card.row_count:,} rows'
    header += ')'
    lines = [header]
    if card.caption:
        lines.append(f'  caption: {card.caption}')
    origin_desc = card.origin.label or card.origin.connection or card.origin.url or card.origin.file
    if origin_desc:
        lines.append(f'  origin: {origin_desc}')
    if card.surrounding_heading:
        lines.append(f'  heading: {card.surrounding_heading}')
    if card.surrounding_text:
        snippet = ' '.join(card.surrounding_text.split())
        if len(snippet) > 220:
            snippet = snippet[:220].rstrip() + '...'
        lines.append(f'  context: {snippet}')
    if card.stats_summary:
        lines.append(f'  stats: {card.stats_summary}')
    if card.columns:
        rendered_cols = []
        masked = {c.lower() for c in masked_columns}
        for col in card.columns[:max_columns]:
            piece = col.name
            meta = []
            if col.type:
                meta.append(col.type)
            if col.unit:
                meta.append(f'unit={col.unit}')
            if col.description:
                desc = col.description if len(col.description) <= 60 else col.description[:57].rstrip() + '...'
                meta.append(desc)
            if col.stats and include_samples and col.name.lower() not in masked:
                meta.append(col.stats)
            if include_samples and col.samples and col.name.lower() not in masked:
                sample_str = ', '.join(col.samples[:3])
                meta.append(f'e.g. {sample_str}')
            if meta:
                piece += f' ({"; ".join(meta)})'
            rendered_cols.append(piece)
        more = f', ... (+{len(card.columns) - max_columns} more)' if len(card.columns) > max_columns else ''
        lines.append(f'  columns: {", ".join(rendered_cols)}{more}')
    return '\n'.join(lines)


def _close_connection(conn: sqlite3.Connection) -> None:
    try:
        conn.close()
    except sqlite3.Error:
        pass


def _installed(db: sqlite3.Connection) -> bool:
    return db.execute("SELECT 1 FROM sqlite_master WHERE name = 'table_card_fts'").fetchone() is not None


def _surrounding_pdf_context(page: Page, candidate: TableCandidate) -> tuple[str, str, str]:
    """Extract ``(heading, surrounding_text, fallback_caption)`` around a PDF table, excluding table cells."""
    cell_spans = [
        (start, end)
        for row in candidate.rows for cell in row
        if cell.page == page.page
        for start, end in cell.ranges
    ]
    if cell_spans:
        table_start = min(start for start, _ in cell_spans)
        table_end = max(end for _, end in cell_spans)
    else:
        table_start, table_end = 0, len(page.text)

    before_lines: list[str] = []
    after_lines: list[str] = []
    for block in page.blocks:
        if block.layout and block.layout.kind in ('header', 'footer', 'table'):
            continue
        if any(not (block.end <= s or block.start >= e) for s, e in cell_spans):
            continue
        line = ' '.join(block.text.split())
        if not line:
            continue
        if block.end <= table_start:
            before_lines.append(line)
        elif block.start >= table_end:
            after_lines.append(line)

    heading = ''
    fallback_caption = ''
    cand_caption = ' '.join(candidate.caption.split()) if candidate.caption else ''
    for line in reversed(before_lines[-6:]):
        if cand_caption and line == cand_caption:
            continue
        if CAPTION.match(line) or _TABLE_CAPTION_RE.match(line):
            if not fallback_caption:
                fallback_caption = line
            continue
        if len(line) <= 120 and not line.endswith('.'):
            heading = line
            break
    skip = {line for line in (heading, cand_caption, fallback_caption) if line}
    prose_before = [line for line in before_lines[-4:] if line not in skip]
    prose_after = after_lines[:3]
    surrounding = ' '.join([*prose_before, *prose_after]).strip()
    if len(surrounding) > 500:
        surrounding = surrounding[:497].rstrip() + '...'
    return heading, surrounding, fallback_caption


def _surrounding_section_context(db: sqlite3.Connection, build: str, locator: str, section: Section) -> tuple[str, str]:
    """Extract heading and surrounding prose around a structural document table."""
    heading = ' > '.join(h.strip() for h in section.headings if h.strip())
    rows = db.execute(
        '''SELECT locator, blocks, headings, glyphs FROM passage_sources
           WHERE build = ? AND geometry IS NULL
           ORDER BY coalesce(json_extract(glyphs, '$.position'), rowid)''',
        (build,),
    ).fetchall()
    locators = [r['locator'] for r in rows]
    snippets: list[str] = []
    if locator in locators:
        idx = locators.index(locator)
        for neighbor in (*rows[max(0, idx - 2):idx], *rows[idx + 1:idx + 3]):
            meta = json.loads(neighbor['glyphs'] or '{}')
            if meta.get('kind') == 'table':
                continue
            text = ' '.join(''.join(line for _, line in json.loads(neighbor['blocks'])).split())
            if not text:
                continue
            if not heading and meta.get('kind') == 'heading':
                heading = text[:120]
            elif text:
                snippets.append(text)
    surrounding = ' '.join(snippets).strip()
    if len(surrounding) > 500:
        surrounding = surrounding[:497].rstrip() + '...'
    return heading, surrounding


def _arrow_column_card(
    name: str,
    declared_type: str,
    header_label: str,
    array: Any,
    *,
    include_samples: bool,
    mask_column: Callable[[str, Sequence[str]], bool] | None = None,
) -> ColumnCard:
    unit = extract_unit(header_label) or extract_unit(name)
    total = len(array)
    nulls = int(array.null_count) if total else 0
    non_null = [v for v in array.to_pylist() if v is not None]
    sample_candidates = [str(v).strip() for v in non_null[:20] if str(v).strip()]
    is_masked = mask_column is not None and (
        mask_column(name, sample_candidates)
        or (bool(header_label) and mask_column(header_label, sample_candidates))
    )
    allow_vals = include_samples and not is_masked
    samples: tuple[str, ...] = ()
    if allow_vals and non_null:
        seen = []
        for val in non_null:
            text = str(val).strip()
            if text and text not in seen:
                seen.append(text[:60])
                if len(seen) >= 4:
                    break
        samples = tuple(seen)
    stat_parts = []
    if total and nulls:
        stat_parts.append(f'nulls={nulls / total:.0%}')
    if non_null:
        distinct = len({str(v) for v in non_null})
        if allow_vals and declared_type in ('integer', 'decimal', 'date'):
            try:
                lo, hi = min(non_null), max(non_null)
                stat_parts.append(f'{lo}..{hi}')
            except TypeError:
                pass
        stat_parts.append(f'distinct={distinct}')
    desc = header_label if header_label and header_label.lower() != name.lower() else ''
    return ColumnCard(
        name=name,
        type=declared_type,
        unit=unit,
        description=desc,
        samples=samples,
        stats=', '.join(stat_parts),
    )


def build_document_table_card(
    store: SQLiteStore,
    publication: Publication,
    *,
    publications: Publications,
    source_ref: str | None = None,
    include_samples: bool = True,
    mask_column: Callable[[str, Sequence[str]], bool] | None = None,
) -> TableCard:
    """Build a ``TableCard`` for a DX33 published document table, including page/heading/text context."""
    ref = source_ref or publication.ref
    candidate, _ = publications.provenance(publication.ref)
    arrow_table = publications.read(publication)
    heading = ''
    surrounding = ''
    fallback_caption = ''
    doc_title = ''
    locator = ''
    with store.transaction() as db:
        parent = store._current(db, publication.document_id, version=publication.version)
        doc_title = parent['title']
        row = db.execute(
            'SELECT v.*, b.build FROM versions v JOIN passage_builds b USING (extraction_id) WHERE v.version = ?',
            (publication.version,),
        ).fetchone()
        if row is not None:
            if candidate.pages:
                source = _read(db, row, candidate.pages[0])
                if isinstance(source, Page):
                    heading, surrounding, fallback_caption = _surrounding_pdf_context(source, candidate)
            else:
                first_loc = next(
                    (cell.locator for r in candidate.rows for cell in r if cell.locator),
                    candidate.caption_locator,
                )
                if first_loc:
                    locator = first_loc
                    source = _read(db, row, first_loc)
                    if isinstance(source, Section):
                        heading, surrounding = _surrounding_section_context(db, row['build'], first_loc, source)

    pages = candidate.pages
    first_page = pages[0] if pages else None
    if pages:
        page_label = f'page {pages[0]}' if len(pages) == 1 else f'pages {pages[0]}-{pages[-1]}'
        origin_label = f'PDF: {doc_title} ({page_label})' if doc_title else f'PDF ({page_label})'
    elif locator:
        origin_label = f'Document: {doc_title} ({locator})' if doc_title else f'Document ({locator})'
    else:
        origin_label = f'Document: {doc_title}' if doc_title else 'Published document table'

    origin = TableOrigin(
        kind='document',
        label=origin_label,
        source_ref=ref,
        file=doc_title,
        page=first_page,
        pages=pages,
        locator=locator,
        document_id=publication.document_id,
        publication_ref=publication.ref,
    )
    columns = []
    for i, (col_name, col_type) in enumerate(publication.columns):
        header_label = candidate.headers[i] if i < len(candidate.headers) else ''
        arr = arrow_table.column(col_name) if col_name in arrow_table.column_names else None
        if arr is not None:
            columns.append(_arrow_column_card(
                col_name, col_type, header_label, arr,
                include_samples=include_samples,
                mask_column=mask_column,
            ))
        else:
            columns.append(ColumnCard(
                name=col_name,
                type=col_type,
                unit=extract_unit(header_label) or extract_unit(col_name),
                description=header_label if header_label.lower() != col_name.lower() else '',
            ))

    row_count = int(arrow_table.num_rows)
    caption = (candidate.caption.strip() if candidate.caption else '') or fallback_caption
    return TableCard(
        card_id=make_card_id(ref, publication.table),
        source_ref=ref,
        name=publication.table,
        caption=caption,
        origin=origin,
        columns=tuple(columns),
        row_count=row_count,
        stats_summary=f'{row_count:,} rows (published document table)',
        surrounding_heading=heading,
        surrounding_text=surrounding,
        dialect='duckdb',
    ).with_fingerprint()


class _StandaloneDB:
    """Thin WAL/in-memory SQLite transaction adapter matching ``SQLiteStore.transaction``."""

    def __init__(self, path: Path | str | None = None):
        self._path = ':memory:' if path is None else str(path)
        self._memory = self._path == ':memory:'
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self._finalizer: weakref.finalize | None = None
        if self._memory:
            self._conn = self._open()
            self._finalizer = weakref.finalize(self, _close_connection, self._conn)
        else:
            Path(self._path).parent.mkdir(parents=True, exist_ok=True)
            with self.transaction(write=True) as db:
                db.execute('PRAGMA journal_mode = WAL')

    def _open(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._path, isolation_level=None, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute('PRAGMA foreign_keys = ON')
        conn.execute('PRAGMA secure_delete = ON')
        return conn

    @contextmanager
    def transaction(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        if self._memory:
            with self._lock:
                if self._conn is None:
                    raise RuntimeError('Table card index is closed.')
                with self._conn:
                    self._conn.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
                    yield self._conn
            return
        with closing(self._open()) as db:
            with db:
                db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
                yield db

    def close(self) -> None:
        with self._lock:
            if self._finalizer is not None:
                self._finalizer.detach()
                self._finalizer = None
            if self._conn is not None:
                _close_connection(self._conn)
                self._conn = None


class TableCardIndex:
    """Hybrid FTS5 + DX47 semantic + reranker index for Lumen table cards.

    Pass a ``SQLiteStore`` to store cards inside the same SQLite WAL database as
    ``PassageIndex``, or pass a ``Path`` / ``None`` (in-memory) for projects
    without a document store.
    """

    def __init__(
        self,
        store: SQLiteStore | Path | str | None = None,
        *,
        semantic: SemanticIndex | None = None,
        reranker: Any | None = None,
        rerank_limit: int = 24,
    ):
        self._owns_db = not hasattr(store, 'transaction')
        self._db: Any = _StandaloneDB(store) if self._owns_db else store
        self.semantic = semantic
        self.reranker = reranker
        self.rerank_limit = rerank_limit
        with self._db.transaction() as db:
            self.available = _fts5(db)
            if not self.available or _installed(db):
                return
        self.initialize()

    def close(self) -> None:
        if self._owns_db:
            self._db.close()

    def initialize(self) -> None:
        if not self.available:
            raise DocumentError('index_unavailable', 'SQLite FTS5 is unavailable.')
        with self._db.transaction(write=True) as db:
            for statement in _SCHEMA:
                db.execute(statement)

    def _require(self) -> None:
        if not self.available:
            raise DocumentError('index_unavailable', 'SQLite FTS5 is unavailable.')

    def upsert(self, cards: Iterable[TableCard]) -> tuple[int, int]:
        """Insert or update cards whose fingerprint changed. Returns ``(added, updated)``."""
        self._require()
        prepared = [card.with_fingerprint() for card in cards]
        if not prepared:
            return 0, 0
        now = time.time()
        added = updated = 0
        with self._db.transaction(write=True) as db:
            if not _installed(db):
                for statement in _SCHEMA:
                    db.execute(statement)
            has_vectors = db.execute("SELECT 1 FROM sqlite_master WHERE name='table_card_vectors'").fetchone() is not None
            existing = {
                row['card_id']: (row['id'], row['fingerprint'])
                for row in db.execute(
                    'SELECT id, card_id, fingerprint FROM table_cards WHERE card_id IN (SELECT value FROM json_each(?))',
                    (json.dumps([c.card_id for c in prepared]),),
                )
            }
            inserts = []
            updates = []
            stale_vector_ids = []
            for card in prepared:
                prev = existing.get(card.card_id)
                if prev is not None and prev[1] == card.schema_fingerprint:
                    continue
                literal, title_t, col_t, body_t, tokens = card_search_fields(card)
                blob = json.dumps(card_to_dict(card), ensure_ascii=False)
                if prev is None:
                    inserts.append((
                        card.card_id, card.source_ref, card.name, card.schema_fingerprint,
                        now, blob, literal, title_t, col_t, body_t, tokens,
                    ))
                    added += 1
                else:
                    row_id = prev[0]
                    updates.append((
                        card.source_ref, card.name, card.schema_fingerprint, now, blob,
                        literal, title_t, col_t, body_t, tokens, row_id,
                    ))
                    stale_vector_ids.append((row_id,))
                    updated += 1
            if inserts:
                db.executemany(
                    '''INSERT INTO table_cards(
                        card_id, source_ref, table_name, fingerprint, updated_at,
                        card_json, literal, title_terms, columns_terms, body_terms, tokens
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                    inserts,
                )
            if updates:
                db.executemany(
                    '''UPDATE table_cards SET
                        source_ref=?, table_name=?, fingerprint=?, updated_at=?, card_json=?,
                        literal=?, title_terms=?, columns_terms=?, body_terms=?, tokens=?
                    WHERE id=?''',
                    updates,
                )
                if has_vectors:
                    db.executemany('DELETE FROM table_card_vectors WHERE card_row_id=?', stale_vector_ids)
        return added, updated

    def sync_source(self, source_ref: str, cards: Iterable[TableCard]) -> tuple[int, int, int]:
        """Reconcile all indexed cards for ``source_ref``. Returns ``(added, updated, removed)``."""
        self._require()
        prepared = [card.with_fingerprint() for card in cards]
        keep = {c.card_id for c in prepared}
        added, updated = self.upsert(prepared)
        removed = 0
        with self._db.transaction(write=True) as db:
            if not _installed(db):
                return added, updated, 0
            existing = [
                row['card_id'] for row in db.execute(
                    'SELECT card_id FROM table_cards WHERE source_ref = ?', (source_ref,),
                )
            ]
            stale = [(cid,) for cid in existing if cid not in keep]
            if stale:
                db.executemany('DELETE FROM table_cards WHERE card_id = ?', stale)
                removed = len(stale)
        return added, updated, removed

    def remove_source(self, source_ref: str) -> int:
        self._require()
        with self._db.transaction(write=True) as db:
            if not _installed(db):
                return 0
            return db.execute('DELETE FROM table_cards WHERE source_ref = ?', (source_ref,)).rowcount

    def remove_cards(self, card_ids: Iterable[str]) -> int:
        self._require()
        ids = list(dict.fromkeys(card_ids))
        if not ids:
            return 0
        with self._db.transaction(write=True) as db:
            if not _installed(db):
                return 0
            cur = db.executemany('DELETE FROM table_cards WHERE card_id = ?', [(cid,) for cid in ids])
            return cur.rowcount

    def count(self, source_ref: str | None = None) -> int:
        with self._db.transaction() as db:
            if not _installed(db):
                return 0
            if source_ref is None:
                return db.execute('SELECT count(*) FROM table_cards').fetchone()[0]
            return db.execute('SELECT count(*) FROM table_cards WHERE source_ref = ?', (source_ref,)).fetchone()[0]

    def card_ids(self, source_ref: str | None = None) -> set[str]:
        with self._db.transaction() as db:
            if not _installed(db):
                return set()
            if source_ref is None:
                return {row[0] for row in db.execute('SELECT card_id FROM table_cards')}
            return {row[0] for row in db.execute('SELECT card_id FROM table_cards WHERE source_ref = ?', (source_ref,))}

    def get(self, card_id: str) -> TableCard | None:
        with self._db.transaction() as db:
            if not _installed(db):
                return None
            row = db.execute('SELECT card_json FROM table_cards WHERE card_id = ?', (card_id,)).fetchone()
            return card_from_dict(json.loads(row['card_json'])) if row else None

    def backfill_vectors(self, *, timeout: float = 1800) -> str:
        """Backfill DX47 dense vectors for indexed table cards via ``self.semantic``."""
        if self.semantic is None:
            return 'disabled'
        return self.semantic.backfill(self._db, timeout=timeout)

    def _rerank_standalone(
        self, query: str, scored_rows: list[tuple[sqlite3.Row, float]],
    ) -> tuple[list[tuple[sqlite3.Row, float]], bool]:
        if self.reranker is None or not scored_rows:
            return scored_rows, False
        top = scored_rows[:self.rerank_limit]
        texts = [row['literal'] for row, _ in top]
        try:
            if hasattr(self.reranker, 'start'):
                self.reranker.start()
            if hasattr(self.reranker, 'score'):
                raw = self.reranker.score(query, texts, None, 2.0)
            else:
                raw = self.reranker(query, texts)
            scores = [float(s) for s in raw]
            if len(scores) != len(top) or not all(math.isfinite(s) for s in scores):
                return scored_rows, False
        except Exception:  # cleanup: ignore[blind-except] Fail open to lexical/hybrid rank.
            return scored_rows, False
        ranked = sorted(
            ((score, -i, row) for i, (score, (row, _)) in enumerate(zip(scores, top, strict=True))),
            reverse=True,
        )
        ordered = [(row, score) for score, _, row in ranked]
        tail = scored_rows[self.rerank_limit:]
        if tail and ordered:
            floor = ordered[-1][1] - 1.0
            tail = [(row, floor - idx * 1e-4) for idx, (row, _) in enumerate(tail, 1)]
        return [*ordered, *tail], True

    def search(
        self,
        query: str,
        *,
        allowed_cards: Iterable[str],
        limit: int = 8,
    ) -> TableSearchResult:
        """Search indexed table cards strictly within ``allowed_cards``."""
        if not self.available:
            return TableSearchResult('index_unavailable')
        if not isinstance(query, str) or not query.strip() or len(query) > 512:
            raise ValueError('Use a nonblank query of at most 512 characters.')
        if type(limit) is not int or not 1 <= limit <= 64:
            raise ValueError('Use an integer limit between 1 and 64.')
        allowed = list(dict.fromkeys(allowed_cards))
        if not allowed:
            # Never touch shared FTS5 postings or dense vectors when nothing is authorized.
            return TableSearchResult('not_found', total_scoped=0)
        phrase, terms = _query_terms(query)
        identifiers = {
            word for word in phrase.split() if WORD.search(word) and any(c.isdigit() or c in '-_/' for c in word)
        }
        with self._db.transaction() as db:
            if not _installed(db):
                return TableSearchResult('index_unavailable')
            db.execute('CREATE TEMP TABLE IF NOT EXISTS table_scope (id INTEGER PRIMARY KEY)')
            db.execute('DELETE FROM table_scope')
            # Resolve only authorized card IDs in chunks so large scopes stay fast and bounded.
            for i in range(0, len(allowed), 500):
                db.execute(
                    '''INSERT OR IGNORE INTO table_scope(id)
                       SELECT id FROM table_cards WHERE card_id IN (SELECT value FROM json_each(?))''',
                    (json.dumps(allowed[i:i + 500]),),
                )
            total_scoped = db.execute('SELECT count(*) FROM table_scope').fetchone()[0]
            if not total_scoped:
                return TableSearchResult('not_found', total_scoped=0)
            if not db.execute("SELECT sqlite_compileoption_used('ENABLE_MATH_FUNCTIONS')").fetchone()[0]:
                db.create_function('ln', 1, math.log)
            db.create_function('identifier_hits', 1, lambda text: sum(w in text for w in identifiers))
            lexical = list(db.execute(
                _RANK_CARDS,
                {'terms': json.dumps(terms), 'phrase': phrase, 'boost': bool(identifiers)},
            ).fetchall()) if terms else []
            scored_rows: list[tuple[sqlite3.Row, float]] = [
                (row, float(row['rank_score'])) for row in lexical
            ]
            strategy = 'lexical'
            if self.semantic is not None and terms:
                scored_rows, strategy = self.semantic.rank_table_cards(db, query, lexical)
            if self.reranker is not None and not strategy.endswith('+rerank') and scored_rows:
                scored_rows, ok = self._rerank_standalone(query, scored_rows)
                if ok:
                    strategy = f'{strategy}+rerank'
            truncated = len(scored_rows) > limit
            hits = tuple(
                TableCardHit(
                    card=card_from_dict(json.loads(row['card_json'])),
                    score=float(score),
                    rank=rank,
                )
                for rank, (row, score) in enumerate(scored_rows[:limit], 1)
            )
            return TableSearchResult(
                status='ok' if hits else 'not_found',
                hits=hits,
                strategy=strategy,
                total_scoped=total_scoped,
                truncated=truncated,
            )
