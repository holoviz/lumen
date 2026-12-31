"""Build, refresh and authorize table cards across every Lumen FlowDash source.

Supports database and warehouse sources, uploaded files, web tables (URL/HTTP
sources and ingested HTML tables), and DX33 published document tables. When a
FlowDash project has a ``ProjectDocuments`` store, table cards live in that same
SQLite WAL database and share its DX47 ``SemanticIndex`` (and optional reranker)
with ``PassageIndex``.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import sqlite3
import threading
import time
import weakref

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

from panel_flowdash.value_text import redact_secrets

from ..data.sharing import looks_like_pii, shares_values, sharing
from ..data.stats import (
    ColumnStats, TableStats, get_adapter, get_stats_store, quote_identifier,
)
from ..documents.column_cards import (
    ColumnCardIndex, ColumnCardRecord, ColumnSuggestionsResult, coarse_type,
)
from ..documents.models import DocumentError
from ..documents.table_cards import (
    ColumnCard, TableCard, TableCardIndex, TableOrigin, TableSearchResult,
    build_document_table_card, extract_unit, make_card_id, sanitize_url,
)
from ..documents.value_index import (
    MAX_CARDINALITY_INDEX, MAX_VALUE_CHARS, MAX_VALUES_PER_COLUMN, ValueIndex,
    ValueMatchResult, match_value_candidates,
)
from ..sources.base import (
    BaseSQLSource, FileSource, RESTSource, Source,
)
from ..sources.duckdb import DuckDBSource
from .access import (
    authorized_sources, authorized_tables, can_access_source, can_access_table,
    session_identity,
)
from .catalog import assistant_tables, list_tables as listed_tables
from .documents_tables import document_read
from .home import scope_of
from .project import DOCUMENT_SERVICE, DOCUMENT_SESSION
from .uploads import UPLOADS_KEY

logger = logging.getLogger(__name__)

# Editor context keys.
TABLE_CARDS_KEY = 'lumen.table_cards'
TABLE_SEARCH_THRESHOLD_KEY = 'lumen.table_search_threshold'

_WAREHOUSE_DIALECTS = frozenset({'bigquery', 'snowflake', 'databricks', 'redshift', 'clickhouse', 'trino', 'athena'})
_WAREHOUSE_TYPES = frozenset({'bigquery', 'snowflake'})
_URL_RE = re.compile(r'https?://[^\s\'"<>)\]]+', re.IGNORECASE)
_FILE_EXPR_RE = re.compile(r"""read_\w+\s*\(\s*\[?\s*['"]([^'"]+)['"]""", re.IGNORECASE)

# Beyond this many tables in one source, avoid per-table SQL sampling/schema queries
# during indexing and rely on bulk information_schema, metadata, descriptions and cached stats.
_BULK_THRESHOLD = 60

# Maximum newly added/updated cards to embed inline when no background scheduler is running.
_INLINE_BACKFILL_MAX = 32
_INLINE_BACKFILL_TIMEOUT = 2.0

# Categorical value indexing limits per table during incremental sync.
_VALUE_SYNC_MAX_COLS = 12
_VALUE_QUERY_TIMEOUT = 10.0

# Bump when a source's schema or metadata is explicitly invalidated.
_DIRTY_REVISIONS: weakref.WeakKeyDictionary[Source, int] = weakref.WeakKeyDictionary()
_DIRTY_LOCK = threading.Lock()


def mark_table_cards_dirty(source: Source) -> None:
    """Signal that ``source``'s schema or metadata changed so its table cards refresh on next search."""
    with _DIRTY_LOCK:
        _DIRTY_REVISIONS[source] = _DIRTY_REVISIONS.get(source, 0) + 1


def _dirty_revision(source: Source) -> int:
    with _DIRTY_LOCK:
        return _DIRTY_REVISIONS.get(source, 0)


def _redact_connection(text: str) -> str:
    if not text:
        return ''
    if text.startswith(('http://', 'https://')):
        return sanitize_url(text)
    # Strip embedded credentials from URI-style strings like postgresql://user:pw@host/db.
    cleaned = re.sub(r'([a-zA-Z][a-zA-Z0-9+.-]*://)([^/@\s]+@)', r'\1', text.strip())
    return redact_secrets(cleaned)


def _table_expr(source: Source, table: str) -> str:
    tables = getattr(source, 'tables', None)
    if isinstance(tables, Mapping):
        val = tables.get(table)
        if isinstance(val, str):
            return val
    return ''


def _extract_url(source: Source, table: str, metadata: Mapping[str, Any] | None) -> str:
    if metadata:
        for key in ('url', 'source_url', 'web_url', 'href'):
            val = metadata.get(key)
            if isinstance(val, str) and val.strip().startswith(('http://', 'https://')):
                return sanitize_url(val)
    if isinstance(source, RESTSource) and getattr(source, 'url', None):
        return sanitize_url(str(source.url))
    urls = getattr(source, 'urls', None)
    if isinstance(urls, Sequence) and not isinstance(urls, str) and urls:
        return sanitize_url(str(urls[0]))
    expr = _table_expr(source, table)
    if expr and (match := _URL_RE.search(expr)):
        return sanitize_url(match.group(0))
    uri = getattr(source, 'uri', None)
    if isinstance(uri, str) and uri.startswith(('http://', 'https://')):
        return sanitize_url(uri)
    return ''


def source_origin(
    source: Source,
    source_ref: str,
    table: str,
    *,
    context: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> TableOrigin:
    """Build a sanitized ``TableOrigin`` describing where ``table`` in ``source`` comes from."""
    uploads = context.get(UPLOADS_KEY) if context else None
    if uploads is not None:
        upload = next((u for u in getattr(uploads, 'uploads', ()) if u.ref == source_ref), None)
        if upload is not None:
            sheet = f' (sheet {upload.sheet})' if upload.sheet else ''
            url = _extract_url(source, table, metadata)
            if url:
                return TableOrigin(
                    kind='web',
                    label=f'web: {url} ({upload.filename})',
                    source_ref=source_ref,
                    file=upload.filename,
                    url=url,
                )
            return TableOrigin(
                kind='upload',
                label=f'upload: {upload.filename}{sheet}',
                source_ref=source_ref,
                file=upload.filename,
            )
        conn = next((c for c in getattr(uploads, 'connections', ()) if c.ref == source_ref), None)
        if conn is not None:
            if conn.location.strip().startswith(('http://', 'https://')):
                url = sanitize_url(conn.location)
                return TableOrigin(kind='web', label=f'web: {url}', source_ref=source_ref, url=url)
            shown = conn.shown
            dialect = str(getattr(source, 'dialect', '') or '').lower()
            kind = 'warehouse' if (dialect in _WAREHOUSE_DIALECTS or getattr(source, 'source_type', '') in _WAREHOUSE_TYPES) else 'database'
            return TableOrigin(
                kind=kind,
                label=f'{kind}: {shown}',
                source_ref=source_ref,
                connection=shown,
            )

    if url := _extract_url(source, table, metadata):
        return TableOrigin(kind='web', label=f'web: {url}', source_ref=source_ref, url=url)

    source_type = str(getattr(source, 'source_type', '') or '').lower()
    dialect = str(getattr(source, 'dialect', '') or '').lower()

    if source_type in _WAREHOUSE_TYPES or dialect in _WAREHOUSE_DIALECTS:
        parts = [dialect or source_type]
        for attr in ('project_id', 'account', 'database', 'schema'):
            val = getattr(source, attr, None)
            if isinstance(val, str) and val.strip():
                parts.append(val.strip())
        conn_label = '/'.join(parts)
        return TableOrigin(
            kind='warehouse',
            label=f'warehouse: {conn_label}',
            source_ref=source_ref,
            connection=conn_label,
        )

    expr = _table_expr(source, table)
    if isinstance(source, FileSource):
        filename = Path(expr).name if expr else table
        return TableOrigin(kind='file', label=f'file: {filename}', source_ref=source_ref, file=filename)
    if expr and (match := _FILE_EXPR_RE.search(expr)):
        filename = Path(match.group(1)).name
        return TableOrigin(kind='file', label=f'file: {filename}', source_ref=source_ref, file=filename)

    uri = getattr(source, 'uri', None)
    if isinstance(uri, str) and uri.strip():
        if uri.strip() == ':memory:':
            conn_label = f'{dialect or source_type or "sql"} ({source_ref})'
        else:
            conn_label = _redact_connection(uri)
        return TableOrigin(
            kind='database',
            label=f'database: {conn_label}',
            source_ref=source_ref,
            connection=conn_label,
        )

    label = f'{dialect or source_type or type(source).__name__}: {source_ref}'
    return TableOrigin(kind='source', label=label, source_ref=source_ref, connection=source_ref)


def _format_sample(value: Any) -> str:
    text = str(value).strip()
    if len(text) > 60:
        return text[:57].rstrip() + '...'
    return text


def _column_samples_and_stats(
    col_name: str,
    col_stats: ColumnStats | None,
    schema_spec: Mapping[str, Any] | None,
    col_meta: Mapping[str, Any] | None,
    *,
    include_samples: bool,
) -> tuple[tuple[str, ...], str]:
    is_pii = sharing.mask_pii and looks_like_pii(col_name, [])
    allow_vals = include_samples and shares_values() and not is_pii

    samples: list[str] = []
    stat_parts: list[str] = []

    if col_stats is not None:
        raw_vals = [v[0] for v in (col_stats.values or ()) if v and v[0] is not None]
        if not raw_vals and col_stats.examples:
            raw_vals = [v for v in col_stats.examples if v is not None]
        bound_vals = [v for v in (col_stats.min, col_stats.max) if v is not None]
        if sharing.mask_pii and not is_pii:
            check_vals = [str(v) for v in (*raw_vals, *bound_vals)]
            if check_vals and looks_like_pii(col_name, check_vals):
                is_pii = True
                allow_vals = False
        if col_stats.primary_key:
            stat_parts.append('PK')
        if col_stats.nulls is not None and col_stats.nulls > 0:
            stat_parts.append(f'nulls={col_stats.nulls:.0%}')
        if (col_stats.min is not None or col_stats.max is not None) and allow_vals:
            lo = '' if col_stats.min is None else _format_sample(col_stats.min)
            hi = '' if col_stats.max is None else _format_sample(col_stats.max)
            stat_parts.append(f'{lo}..{hi}')
        if col_stats.distinct is not None:
            stat_parts.append(f'distinct={col_stats.distinct:,}')
        if allow_vals:
            for v in raw_vals:
                s = _format_sample(v)
                if s and s not in samples:
                    samples.append(s)
                    if len(samples) >= 4:
                        break
    elif isinstance(schema_spec, Mapping):
        lo = schema_spec.get('min', schema_spec.get('inclusiveMinimum'))
        hi = schema_spec.get('max', schema_spec.get('inclusiveMaximum'))
        enum = schema_spec.get('enum')
        enum_vals = [v for v in enum if v is not None and v != '...'] if enum else []
        bound_vals = [v for v in (lo, hi) if v is not None]
        if sharing.mask_pii and not is_pii:
            check_vals = [str(v) for v in (*enum_vals, *bound_vals)]
            if check_vals and looks_like_pii(col_name, check_vals):
                is_pii = True
                allow_vals = False
        if (lo is not None or hi is not None) and allow_vals:
            stat_parts.append(f'{lo}..{hi}')
        if allow_vals and enum_vals:
            for v in enum_vals[:4]:
                s = _format_sample(v)
                if s and s not in samples:
                    samples.append(s)

    if allow_vals and not samples and isinstance(col_meta, Mapping):
        raw_samples = col_meta.get('samples') or col_meta.get('examples')
        if isinstance(raw_samples, Sequence) and not isinstance(raw_samples, (str, bytes)):
            vals = [v for v in raw_samples if v is not None]
            if not (sharing.mask_pii and looks_like_pii(col_name, [str(v) for v in vals])):
                for v in vals[:4]:
                    s = _format_sample(v)
                    if s and s not in samples:
                        samples.append(s)

    if allow_vals and not stat_parts and isinstance(col_meta, Mapping) and isinstance(col_meta.get('stats'), str):
        stat_parts.append(col_meta['stats'].strip())

    return tuple(samples), ', '.join(stat_parts)


def _bulk_duckdb_columns(source: DuckDBSource) -> dict[str, list[tuple[str, str]]]:
    """Read all DuckDB table/view columns in one query rather than N round-trips."""
    if getattr(source, 'connection', None) is None:
        return {}
    try:
        df = source.execute(
            '''SELECT table_name, column_name, data_type
               FROM information_schema.columns
               WHERE table_schema = current_schema()
               ORDER BY table_name, ordinal_position'''
        )
    except Exception:  # cleanup: ignore[blind-except] Fall back to per-table metadata/schema on driver errors.
        return {}
    result: dict[str, list[tuple[str, str]]] = {}
    for tbl, col, dtype in df.itertuples(index=False, name=None):
        result.setdefault(str(tbl), []).append((str(col), str(dtype)))
    return result


def _sample_rows_for_table(source: BaseSQLSource, table: str, limit: int = 3) -> dict[str, list[str]]:
    """Fetch a few sample values per column for a small source without cached stats."""
    if not shares_values() or limit <= 0:
        return {}
    try:
        sql_expr = source.get_sql_expr(table)
        df = source.execute(f'SELECT * FROM ({sql_expr}) AS _lumen_card_sample LIMIT {int(limit)}')
    except Exception:  # cleanup: ignore[blind-except] Sampling is best-effort across arbitrary SQL backends.
        return {}
    out: dict[str, list[str]] = {}
    for col in df.columns:
        vals = [v for v in df[col].dropna().tolist()]
        if not vals:
            continue
        str_vals = [_format_sample(v) for v in vals]
        if sharing.mask_pii and looks_like_pii(str(col), str_vals):
            continue
        out[str(col)] = list(dict.fromkeys(s for s in str_vals if s))[:limit]
    return out


def _table_stats_summary(stats: TableStats | None, row_count: int | None, metadata: Mapping[str, Any] | None) -> str:
    parts = []
    if row_count is not None:
        qualifier = ''
        if stats is not None and not stats.rows_exact:
            qualifier = ' (est.)'
        parts.append(f'{row_count:,} rows{qualifier}')
    if stats is not None:
        for col in stats.columns:
            if col.kind == 'temporal' and col.min is not None and col.max is not None:
                parts.append(f'{col.name} {col.min}..{col.max}')
                break
    elif isinstance(metadata, Mapping) and isinstance(metadata.get('stats_summary'), str) and metadata['stats_summary'].strip():
        parts.append(metadata['stats_summary'].strip())
    return '; '.join(parts)


def build_source_table_cards(
    source: Source,
    source_ref: str,
    tables: Sequence[str] | None = None,
    *,
    context: Mapping[str, Any] | None = None,
    include_samples: bool = True,
    sample_rows: int = 3,
) -> list[TableCard]:
    """Build ``TableCard`` records for ``tables`` (default: all listed tables) of ``source``."""
    table_list = list(listed_tables(source) if tables is None else tables)
    if not table_list:
        return []

    stats_store = get_stats_store()
    bulk_mode = len(table_list) > _BULK_THRESHOLD
    duckdb_cols = _bulk_duckdb_columns(source) if (bulk_mode and isinstance(source, DuckDBSource)) else {}

    # Read declared metadata + descriptions without firing N SQL queries in bulk mode.
    raw_meta_map: dict[str, dict[str, Any]] = {}
    if bulk_mode:
        src_meta = getattr(source, 'metadata', None) or {}
        src_desc = getattr(source, 'descriptions', None) or {}
        for t in table_list:
            merged: dict[str, Any] = {}
            if isinstance(src_meta.get(t), Mapping):
                merged.update(src_meta[t])
            if isinstance(src_desc.get(t), Mapping):
                desc_entry = src_desc[t]
                if desc_entry.get('description'):
                    merged['description'] = desc_entry['description']
                if isinstance(desc_entry.get('columns'), Mapping):
                    cols = {k: dict(v) if isinstance(v, Mapping) else {} for k, v in (merged.get('columns') or {}).items()}
                    for col, cmeta in desc_entry['columns'].items():
                        if isinstance(cmeta, Mapping):
                            cols.setdefault(col, {}).update(cmeta)
                    merged['columns'] = cols
            raw_meta_map[t] = merged
    else:
        try:
            fetched = source.get_metadata(table_list)
            if isinstance(fetched, Mapping):
                raw_meta_map = {str(k): dict(v) for k, v in fetched.items() if isinstance(v, Mapping)}
        except Exception:  # cleanup: ignore[blind-except] Fall back to declared metadata on driver errors.
            src_meta = getattr(source, 'metadata', None) or {}
            src_desc = getattr(source, 'descriptions', None) or {}
            for t in table_list:
                merged = dict(src_meta.get(t) or {})
                if isinstance(src_desc.get(t), Mapping):
                    merged.update(src_desc[t])
                raw_meta_map[t] = merged

    dialect = str(getattr(source, 'dialect', '') or '')
    cards: list[TableCard] = []
    for table in table_list:
        tmeta = raw_meta_map.get(table) or {}
        try:
            tstats = stats_store.get(source, table)
        except Exception:  # cleanup: ignore[blind-except] Cached stats lookup is best-effort.
            tstats = None

        schema: Mapping[str, Any] = {}
        if tstats is None and not bulk_mode and not (tmeta.get('columns')):
            try:
                got = source.get_schema(table)
                if isinstance(got, Mapping):
                    schema = got
            except Exception:  # cleanup: ignore[blind-except] Schema fallback is best-effort across backends.
                schema = {}

        meta_cols = tmeta.get('columns') if isinstance(tmeta.get('columns'), Mapping) else {}
        col_order: list[str] = []
        col_types: dict[str, str] = {}
        stats_by_col: dict[str, ColumnStats] = {}

        if tstats is not None:
            for cs in tstats.columns:
                col_order.append(cs.name)
                if cs.type:
                    col_types[cs.name] = cs.type
                stats_by_col[cs.name] = cs
        if table in duckdb_cols:
            for cname, dtype in duckdb_cols[table]:
                if cname not in col_order:
                    col_order.append(cname)
                col_types.setdefault(cname, dtype)
        for cname, cmeta in meta_cols.items():
            cname_s = str(cname)
            if cname_s not in col_order:
                col_order.append(cname_s)
            if isinstance(cmeta, Mapping):
                dtype = cmeta.get('data_type') or cmeta.get('type') or ''
                if dtype:
                    col_types.setdefault(cname_s, str(dtype))
        for cname, spec in schema.items():
            if cname == '__len__':
                continue
            cname_s = str(cname)
            if cname_s not in col_order:
                col_order.append(cname_s)
            if isinstance(spec, Mapping) and spec.get('type'):
                col_types.setdefault(cname_s, str(spec['type']))

        # For small sources without cached stats, grab a few sample values if value sharing allows.
        live_samples: dict[str, list[str]] = {}
        if (
            include_samples
            and not bulk_mode
            and tstats is None
            and sample_rows > 0
            and isinstance(source, BaseSQLSource)
            and not any(isinstance(meta_cols.get(c), Mapping) and (meta_cols[c].get('samples') or meta_cols[c].get('examples')) for c in col_order)
        ):
            live_samples = _sample_rows_for_table(source, table, limit=sample_rows)

        col_cards: list[ColumnCard] = []
        for cname in col_order:
            cmeta = meta_cols.get(cname) if isinstance(meta_cols.get(cname), Mapping) else {}
            cdesc = str(cmeta.get('description') or '').strip()
            ctype = col_types.get(cname, '')
            cunit = extract_unit(cname, cdesc, cmeta)
            samples, cstats_str = _column_samples_and_stats(
                cname,
                stats_by_col.get(cname),
                schema.get(cname) if isinstance(schema, Mapping) else None,
                cmeta,
                include_samples=include_samples,
            )
            if not samples and cname in live_samples:
                samples = tuple(live_samples[cname])
            col_cards.append(ColumnCard(
                name=cname,
                type=ctype,
                unit=cunit,
                description=cdesc,
                samples=samples,
                stats=cstats_str,
            ))

        row_count: int | None = None
        if tstats is not None and tstats.rows is not None:
            row_count = int(tstats.rows)
        elif isinstance(tmeta.get('rows'), (int, float)):
            row_count = int(tmeta['rows'])
        elif isinstance(schema.get('__len__'), (int, float)):
            row_count = int(schema['__len__'])

        caption = str(tmeta.get('caption') or tmeta.get('description') or '').strip()
        heading = str(tmeta.get('surrounding_heading') or tmeta.get('heading') or '').strip()
        surrounding = str(tmeta.get('surrounding_text') or '').strip()
        origin = source_origin(source, source_ref, table, context=context, metadata=tmeta)
        cards.append(TableCard(
            card_id=make_card_id(source_ref, table),
            source_ref=source_ref,
            name=table,
            caption=caption,
            origin=origin,
            columns=tuple(col_cards),
            row_count=row_count,
            stats_summary=_table_stats_summary(tstats, row_count, tmeta),
            surrounding_heading=heading,
            surrounding_text=surrounding,
            dialect=dialect,
        ).with_fingerprint())

    return cards


def _source_version_token(source: Source, tables: Sequence[str], context: Mapping[str, Any] | None) -> str:
    """Cheap deterministic token that changes whenever a source's tables, schema or metadata change."""
    uploads = context.get(UPLOADS_KEY) if context else None
    upload_sig = ''
    if uploads is not None:
        upload_sig = f'{len(getattr(uploads, "uploads", ()))}:{len(getattr(uploads, "connections", ()))}'
    raw = (
        f'{id(source)}|{getattr(source, "_metadata_revision", 0)}|'
        f'{getattr(source, "_schema_generation", 0)}|{getattr(source, "_cache_generation", 0)}|'
        f'{_dirty_revision(source)}|{upload_sig}|{sharing.share}|{sharing.mask_pii}|'
        + '\0'.join(tables)
    )
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()


def _document_publication_allowed(store, publication, *, assistant: bool) -> bool:
    """Verify the calling session's store allows reading this publication (and assistant use if requested)."""
    try:
        with store.transaction() as db:
            store._current(db, publication.document_id, version=publication.version, assistant=assistant)
        return True
    except (DocumentError, sqlite3.Error):
        return False


def _kick_service_backfill(service: Any) -> None:
    """Ask ``ProjectDocuments``' running event loop to backfill table-card vectors asynchronously."""
    loop = getattr(service, '_loop', None)
    semantic = getattr(service, '_semantic', None)
    store = getattr(service, '_store', None)
    if loop is None or semantic is None or store is None or getattr(service, '_closed', False):
        return
    if not loop.is_running():
        return

    def _start() -> None:
        if getattr(service, '_closed', False):
            return
        current = getattr(service, '_backfill', None)
        if current is None or current.done():
            service._backfill = asyncio.create_task(asyncio.to_thread(semantic.backfill, store))

    try:
        loop.call_soon_threadsafe(_start)
    except RuntimeError:
        pass


def project_table_cards(context: dict[str, Any]) -> ProjectTableCards:
    """Return the ``ProjectTableCards`` bound to ``context``, sharing the project's document store if present."""
    existing = context.get(TABLE_CARDS_KEY)
    if isinstance(existing, ProjectTableCards):
        return existing
    doc_service = context.get(DOCUMENT_SERVICE)
    doc_session = context.get(DOCUMENT_SESSION)
    service = doc_service if doc_service is not None else (
        getattr(doc_session, '_service', None) if doc_session is not None else None
    )
    store = getattr(service, '_store', None) if service is not None else None
    semantic = getattr(service, '_semantic', None) if service is not None else None
    kick = partial(_kick_service_backfill, service) if service is not None else None
    manager = ProjectTableCards(TableCardIndex(store, semantic=semantic), kick_backfill=kick)
    context[TABLE_CARDS_KEY] = manager
    return manager


def _fetch_distinct_column_values(
    source: Source,
    table: str,
    column: str,
    *,
    limit: int = MAX_VALUES_PER_COLUMN,
    stale_before: float | None = None,
    allow_live: bool = True,
) -> tuple[list[tuple[str, int]], bool, int] | None:
    """
    Read bounded distinct values and row counts for one column from cached
    stats or SQL. On a SQL source, stats computed before ``stale_before``
    (the source's last refresh) are ignored in favour of a live read.
    """
    if not shares_values(column):
        return None
    if not isinstance(source, BaseSQLSource):
        stale_before = None
    stats_store = get_stats_store()
    try:
        tstats = stats_store.get(source, table)
    except Exception:  # cleanup: ignore[blind-except] Best-effort cached stats lookup.
        tstats = None
    if tstats is not None and (stale_before is None or tstats.computed_at >= stale_before):
        cstats = next((c for c in tstats.columns if c.name == column), None)
        if cstats is not None:
            if cstats.distinct is not None and cstats.distinct > MAX_CARDINALITY_INDEX:
                return None
            if cstats.values and all(isinstance(n, int) for _, n in cstats.values):
                pairs = [
                    (str(v).strip(), int(n))
                    for v, n in cstats.values
                    if v is not None and str(v).strip() and len(str(v).strip()) <= MAX_VALUE_CHARS
                ]
                if not pairs:
                    return None
                if sharing.mask_pii and looks_like_pii(column, [v for v, _ in pairs[:25]]):
                    return None
                complete = bool(cstats.values_complete) and len(pairs) <= limit
                total = int(cstats.distinct) if cstats.distinct is not None else len(pairs)
                return pairs[:limit], complete, total

    if allow_live and isinstance(source, BaseSQLSource):
        try:
            adapter = get_adapter(source, get_stats_store().profiler.max_bytes_billed)
            qcol = quote_identifier(column, adapter.dialect)
            query = adapter.limit(
                f'SELECT {qcol} AS lumen_v, COUNT(*) AS lumen_n '
                f'FROM {adapter.relation(table)} '
                f'WHERE {qcol} IS NOT NULL '
                f'GROUP BY {qcol} '
                f'ORDER BY lumen_n DESC, lumen_v',
                int(limit) + 1,
            )
            df = adapter.execute(query, adapter.params(table), _VALUE_QUERY_TIMEOUT)
        except Exception:  # cleanup: ignore[blind-except] Distinct indexing is best-effort across SQL drivers.
            return None
        if df is None or len(df) == 0:
            return None
        raw_pairs = [
            (str(v).strip(), int(n))
            for v, n in zip(df.iloc[:, 0].tolist(), df.iloc[:, 1].tolist(), strict=False)
            if v is not None and str(v).strip()
        ]
        if not raw_pairs:
            return None
        # Skip free-text columns with long prose values.
        avg_len = sum(len(v) for v, _ in raw_pairs[:50]) / min(len(raw_pairs), 50)
        if avg_len > 100:
            return None
        filtered = [(v, n) for v, n in raw_pairs if len(v) <= MAX_VALUE_CHARS]
        if not filtered:
            return None
        if sharing.mask_pii and looks_like_pii(column, [v for v, _ in filtered[:25]]):
            return None
        complete = len(raw_pairs) <= limit
        return filtered[:limit], complete, len(raw_pairs)

    return None


def _is_categorical_column(col: ColumnCard) -> bool:
    ctype = coarse_type(col.type)
    if ctype == 'string':
        return True
    if ctype == 'unknown' and col.samples:
        return any(not s.replace('.', '', 1).replace('-', '', 1).isdigit() for s in col.samples)
    return False


class ProjectTableCards:
    """Project-scoped manager that keeps table cards, column cards and categorical values synchronized."""

    def __init__(self, index: TableCardIndex, *, kick_backfill: Callable[[], None] | None = None):
        self.index = index
        self.columns = ColumnCardIndex(index._db, semantic=index.semantic)
        self.values = ValueIndex(index._db, semantic=index.semantic)
        self._versions: dict[str, str] = {}
        self._refreshed_sources: dict[str, float] = {}
        self._lock = threading.RLock()
        self._kick_backfill = kick_backfill

    def is_source_fresh(self, source_ref: str, source: Source, context: Mapping[str, Any] | None) -> bool:
        """Return True when ``source_ref`` has been synced and its version token still matches."""
        expected = self._versions.get(source_ref)
        if expected is None:
            return False
        try:
            tables = list(listed_tables(source))
        except Exception:  # cleanup: ignore[blind-except] Fail closed when tables cannot be listed.
            return False
        return _source_version_token(source, tables, context) == expected

    def close(self) -> None:
        self.index.close()

    def _sources_in_context(
        self,
        context: Mapping[str, Any],
        sources: Mapping[str, Source] | None = None,
    ) -> dict[str, Source]:
        if sources is not None:
            return {ref: src for ref, src in sources.items() if isinstance(src, Source) and not document_read(src)}
        from .nodes import SOURCES_KEY

        raw = context.get(SOURCES_KEY) or {}
        return {ref: src for ref, src in raw.items() if isinstance(src, Source) and not document_read(src)}

    def _sync_source_values(
        self, source: Source, source_ref: str, cards: Sequence[TableCard], *, refreshed: bool = False,
    ) -> None:
        """Seed categorical values from cached stats and invalidate stale rows on source refresh.

        Live SQL ``GROUP BY`` queries are never run inside ``sync()`` under ``self._lock``;
        uncached columns are populated lazily on demand when ``match_values`` or ``suggest_joins``
        inspects them.
        """
        if not shares_values():
            self.values.remove_source(source_ref)
            self._refreshed_sources.pop(source_ref, None)
            return
        if refreshed:
            self.values.remove_source(source_ref)
            self._refreshed_sources[source_ref] = time.time()
            return
        self.values.prune_source_tables(source_ref, [c.card_id for c in cards])
        if len(cards) > _BULK_THRESHOLD:
            return
        for card in cards:
            indexed_cols = 0
            for col in card.columns:
                if indexed_cols >= _VALUE_SYNC_MAX_COLS:
                    break
                if not _is_categorical_column(col):
                    continue
                fetched = _fetch_distinct_column_values(
                    source, card.name, col.name, allow_live=False,
                )
                if fetched is None:
                    continue
                pairs, complete, total_distinct = fetched
                self.values.upsert_column(
                    source_ref,
                    card.name,
                    col.name,
                    pairs,
                    total_distinct=total_distinct,
                    complete=complete,
                )
                indexed_cols += 1

    def sync(
        self,
        context: Mapping[str, Any],
        *,
        sources: Mapping[str, Source] | None = None,
        force: bool = False,
        include_documents: bool = True,
    ) -> tuple[int, int, int]:
        """Incrementally refresh cards, column cards and categorical values for changed sources."""
        from .nodes import SOURCES_KEY

        with self._lock:
            added = updated = removed = 0
            active_refs: set[str] = set()
            live_sources = self._sources_in_context(context, sources)
            all_bound_refs = set((context.get(SOURCES_KEY) or {}).keys())

            for ref, src in live_sources.items():
                active_refs.add(ref)
                try:
                    tables = list(listed_tables(src))
                except Exception:  # cleanup: ignore[blind-except] Skip unreadable sources during incremental sync.
                    continue
                token = _source_version_token(src, tables, context)
                if not force and self._versions.get(ref) == token:
                    continue
                was_synced = ref in self._versions
                cards = build_source_table_cards(src, ref, tables, context=context)
                a, u, r = self.index.sync_source(ref, cards)
                self.columns.sync_source(ref, cards)
                self._sync_source_values(src, ref, cards, refreshed=was_synced)
                added += a
                updated += u
                removed += r
                self._versions[ref] = token

            # Sync DX33 published document tables visible to this session.
            doc_session = context.get(DOCUMENT_SESSION) if include_documents else None
            if doc_session is not None and hasattr(doc_session, 'tables'):
                try:
                    if hasattr(doc_session, '_check'):
                        doc_session._check()
                    pubs = doc_session.tables.available()
                except (DocumentError, sqlite3.Error):
                    pubs = ()
                mask_fn = looks_like_pii if sharing.mask_pii else None
                for pub in pubs:
                    active_refs.add(pub.ref)
                    token = f'doc:{pub.version}:{pub.candidate_id}:{pub.revision}:{sharing.share}:{sharing.mask_pii}'
                    if not force and self._versions.get(pub.ref) == token:
                        continue
                    try:
                        card = build_document_table_card(
                            doc_session._store,
                            pub,
                            publications=doc_session.tables._publications,
                            source_ref=pub.ref,
                            include_samples=shares_values(),
                            mask_column=mask_fn,
                        )
                    except (DocumentError, sqlite3.Error):
                        continue
                    a, u, r = self.index.sync_source(pub.ref, [card])
                    self.columns.sync_source(pub.ref, [card])
                    added += a
                    updated += u
                    removed += r
                    self._versions[pub.ref] = token

            # Only drop a non-document source when it is no longer bound in the editor's
            # full SOURCES_KEY (never simply because it was absent from one user's subset).
            keep_refs = active_refs | all_bound_refs
            for old_ref in list(self._versions):
                if old_ref not in keep_refs and not old_ref.startswith('document_'):
                    removed += self.index.remove_source(old_ref)
                    self.columns.remove_source(old_ref)
                    self.values.remove_source(old_ref)
                    self._refreshed_sources.pop(old_ref, None)
                    del self._versions[old_ref]

        if (added or updated or removed) and self.index.semantic is not None:
            if self._kick_backfill is not None:
                self._kick_backfill()
            elif (
                self.index.semantic.status == 'ready'
                and 0 < (added + updated) <= _INLINE_BACKFILL_MAX
            ):
                self.index.backfill_vectors(timeout=_INLINE_BACKFILL_TIMEOUT)

        return added, updated, removed

    def allowed_cards_for(
        self,
        context: Mapping[str, Any],
        *,
        ops: Any | None = None,
        sources: Mapping[str, Source] | None = None,
        source_filter: str | None = None,
        assistant: bool = True,
        include_documents: bool = True,
        assistant_model: str | None = None,
    ) -> list[str]:
        """Compute the exact list of ``card_id``s the current session is authorized to read."""
        allowed: list[str] = []
        scope = scope_of(ops) if ops is not None else None
        if sources is not None:
            permitted_sources = {
                ref: src for ref, src in sources.items()
                if isinstance(src, Source) and not document_read(src) and can_access_source(src, context)
            }
        else:
            permitted_sources = {
                ref: src for ref, src in authorized_sources(context).items()
                if not document_read(src)
            }

        for ref, src in permitted_sources.items():
            if source_filter is not None and ref != source_filter:
                continue
            if scope is not None and not scope.allows_source(src):
                continue
            try:
                tables = assistant_tables(src, context) if assistant else authorized_tables(src, context)
            except Exception:  # cleanup: ignore[blind-except] Fail closed on sources that cannot be listed.
                continue
            if scope is not None:
                tables = scope.filter(src, tables)
            for table in tables:
                allowed.append(make_card_id(ref, table))

        doc_session = context.get(DOCUMENT_SESSION) if include_documents else None
        if doc_session is not None and hasattr(doc_session, 'tables'):
            allowed.extend(self._allowed_document_cards(
                doc_session,
                context,
                scope=scope,
                source_filter=source_filter,
                assistant=assistant,
                assistant_model=assistant_model,
            ))

        return allowed

    @staticmethod
    def _allowed_document_cards(
        doc_session: Any,
        context: Mapping[str, Any],
        *,
        scope: Any | None,
        source_filter: str | None,
        assistant: bool,
        assistant_model: str | None,
    ) -> list[str]:
        """Authorize DX33 published document tables fail-closed against session, catalog, and scope."""
        try:
            if hasattr(doc_session, '_check'):
                doc_session._check()
        except (DocumentError, sqlite3.Error):
            return []
        rights = getattr(doc_session, '_rights', None)
        if rights is None:
            return []
        if assistant:
            if not getattr(rights, 'assistant', False):
                return []
            if assistant_model is not None and assistant_model not in rights.settings.models:
                return []
        identity = session_identity(context)
        if identity is None or identity != getattr(rights, 'identity', None):
            return []
        try:
            pubs = doc_session.tables.available()
        except (DocumentError, sqlite3.Error):
            return []
        bound = getattr(doc_session.tables, '_bound', {})
        allowed: list[str] = []
        for pub in pubs:
            if source_filter is not None and pub.ref != source_filter:
                continue
            doc_src = bound.get(pub.ref)
            if doc_src is None:
                # Fail closed when a catalog rule or alias prevented binding this publication.
                continue
            if not doc_src._read.allows(context, identity):
                continue
            if not can_access_table(doc_src, pub.table, context):
                continue
            if scope is not None and (not scope.allows_source(doc_src) or not scope.allows_table(doc_src, pub.table)):
                continue
            if not _document_publication_allowed(doc_session._store, pub, assistant=assistant):
                continue
            allowed.append(make_card_id(pub.ref, pub.table))
        return allowed

    def search(
        self,
        query: str,
        context: Mapping[str, Any],
        *,
        ops: Any | None = None,
        sources: Mapping[str, Source] | None = None,
        source_filter: str | None = None,
        limit: int = 8,
        assistant: bool = True,
        include_documents: bool = True,
        assistant_model: str | None = None,
        sync: bool = True,
    ) -> TableSearchResult:
        """Sync changed schemas, search strictly within the caller's authorized cards, and recheck before delivery."""
        if sync:
            self.sync(context, sources=sources, include_documents=include_documents)
        allowed = self.allowed_cards_for(
            context,
            ops=ops,
            sources=sources,
            source_filter=source_filter,
            assistant=assistant,
            include_documents=include_documents,
            assistant_model=assistant_model,
        )
        result = self.index.search(query, allowed_cards=allowed, limit=limit)
        if not result.hits:
            return result
        # Recheck authorization before delivery (fail closed on concurrent revocation).
        still_allowed = set(self.allowed_cards_for(
            context,
            ops=ops,
            sources=sources,
            source_filter=source_filter,
            assistant=assistant,
            include_documents=include_documents,
            assistant_model=assistant_model,
        ))
        checked = tuple(hit for hit in result.hits if hit.card.card_id in still_allowed)
        return TableSearchResult(
            status='ok' if checked else 'not_found',
            hits=checked,
            strategy=result.strategy,
            total_scoped=result.total_scoped,
            truncated=result.truncated,
        )

    def suggest_joins(
        self,
        context: Mapping[str, Any],
        *,
        ops: Any | None = None,
        sources: Mapping[str, Source] | None = None,
        tables: Sequence[str] | None = None,
        source_filter: str | None = None,
        kind: str = 'all',
        limit: int = 8,
        assistant: bool = True,
        include_documents: bool = True,
        assistant_model: str | None = None,
        sync: bool = True,
    ) -> ColumnSuggestionsResult:
        """Suggest cross-table joins, unions and unit mismatches strictly within authorized tables."""
        if sync:
            self.sync(context, sources=sources, include_documents=include_documents)
        allowed = self.allowed_cards_for(
            context,
            ops=ops,
            sources=sources,
            source_filter=source_filter,
            assistant=assistant,
            include_documents=include_documents,
            assistant_model=assistant_model,
        )
        if not allowed:
            return ColumnSuggestionsResult()
        allowed_set = set(allowed)
        focus_cards: list[str] | None = None
        missing_tables: list[str] = []
        if tables:
            requested = [t.strip() for t in tables if isinstance(t, str) and t.strip()]
            focus_set: list[str] = []
            for req in requested:
                low = req.lower()
                matched = [
                    cid for cid in allowed
                    if cid.split('\0', 1)[1].lower() == low or cid.replace('\0', '.').lower() == low
                ]
                if matched:
                    for cid in matched:
                        if cid not in focus_set:
                            focus_set.append(cid)
                else:
                    missing_tables.append(req)
            matched_requests = len(requested) - len(missing_tables)
            if not focus_set or (len(requested) >= 2 and missing_tables and matched_requests < 2):
                return ColumnSuggestionsResult(missing_tables=tuple(missing_tables))
            focus_cards = focus_set

        live_sources = self._sources_in_context(context, sources)
        allow_vals = shares_values()

        def allow_column_values(rec: ColumnCardRecord) -> bool:
            if not allow_vals or rec.card_id not in allowed_set:
                return False
            return shares_values(rec.name, list(rec.samples[:25]))

        def value_provider(source_ref: str, table_name: str, column_name: str) -> list[str] | None:
            cid = make_card_id(source_ref, table_name)
            if cid not in allowed_set or not shares_values(column_name):
                return None
            cached = self.values.get_values(source_ref, table_name, column_name, allowed_cards=allowed_set)
            if cached is not None:
                vals = [v for v, _ in cached[0]]
                if not shares_values(column_name, vals[:25]):
                    return None
                return vals
            src = live_sources.get(source_ref)
            if src is None:
                return None
            fetched = _fetch_distinct_column_values(
                src, table_name, column_name, stale_before=self._refreshed_sources.get(source_ref),
            )
            if fetched is None:
                return None
            pairs, complete, total_distinct = fetched
            vals = [v for v, _ in pairs]
            if not shares_values(column_name, vals[:25]):
                return None
            with self._lock:
                self.values.upsert_column(
                    source_ref, table_name, column_name, pairs,
                    total_distinct=total_distinct, complete=complete,
                )
            return vals

        result = self.columns.suggest(
            allowed_cards=allowed,
            focus_cards=focus_cards,
            kind=kind,  # type: ignore[arg-type]
            value_provider=value_provider if allow_vals else None,
            allow_column_values=allow_column_values,
            include_samples=allow_vals,
            limit=limit,
        )
        # Recheck authorization before delivery (fail closed on concurrent revocation).
        still_allowed = set(self.allowed_cards_for(
            context,
            ops=ops,
            sources=sources,
            source_filter=source_filter,
            assistant=assistant,
            include_documents=include_documents,
            assistant_model=assistant_model,
        ))
        checked_joins = tuple(
            j for j in result.joins
            if make_card_id(j.left_source, j.left_table) in still_allowed
            and make_card_id(j.right_source, j.right_table) in still_allowed
        )
        checked_unions = tuple(
            u for u in result.unions
            if make_card_id(u.left_source, u.left_table) in still_allowed
            and make_card_id(u.right_source, u.right_table) in still_allowed
        )
        checked_mismatches = tuple(
            mm for mm in result.unit_mismatches
            if make_card_id(mm.left_source, mm.left_table) in still_allowed
            and make_card_id(mm.right_source, mm.right_table) in still_allowed
        )
        return ColumnSuggestionsResult(
            joins=checked_joins,
            unions=checked_unions,
            unit_mismatches=checked_mismatches,
            strategy=result.strategy,
            tables_considered=result.tables_considered,
            total_tables=result.total_tables,
            truncated=result.truncated,
            missing_tables=tuple(missing_tables),
        )

    def match_values(
        self,
        source_ref: str,
        table: str,
        column: str,
        query: str,
        context: Mapping[str, Any],
        *,
        ops: Any | None = None,
        sources: Mapping[str, Source] | None = None,
        limit: int = 8,
        assistant: bool = True,
        sync: bool = True,
    ) -> ValueMatchResult | None:
        """Match a user-supplied string against indexed distinct values of an authorized categorical column."""
        if not shares_values(column):
            return None
        if sync:
            self.sync(context, sources=sources, include_documents=False)
        allowed = set(self.allowed_cards_for(
            context,
            ops=ops,
            sources=sources,
            source_filter=source_ref,
            assistant=assistant,
            include_documents=False,
        ))
        card_id = make_card_id(source_ref, table)
        if card_id not in allowed:
            return None
        entry = self.values.get_values(source_ref, table, column, allowed_cards=allowed)
        if entry is None:
            live_sources = self._sources_in_context(context, sources)
            src = live_sources.get(source_ref)
            if src is not None:
                fetched = _fetch_distinct_column_values(
                    src, table, column, stale_before=self._refreshed_sources.get(source_ref),
                )
                if fetched is not None:
                    pairs, complete, total_distinct = fetched
                    with self._lock:
                        self.values.upsert_column(
                            source_ref, table, column, pairs,
                            total_distinct=total_distinct, complete=complete,
                        )
                    entry = (pairs, complete, total_distinct)
        if entry is None:
            return None
        pairs, complete, total_distinct = entry
        if not shares_values(column, [v for v, _ in pairs[:25]]):
            return None
        result = match_value_candidates(
            query,
            pairs,
            limit=limit,
            semantic=self.index.semantic,
            complete=complete,
            total_distinct=total_distinct,
        )
        # Recheck authorization before delivery (fail closed on concurrent revocation).
        still_allowed = set(self.allowed_cards_for(
            context,
            ops=ops,
            sources=sources,
            source_filter=source_ref,
            assistant=assistant,
            include_documents=False,
        ))
        if card_id not in still_allowed or not shares_values(column, [v for v, _ in pairs[:25]]):
            return None
        return result
