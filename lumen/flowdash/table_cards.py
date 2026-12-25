"""Build, refresh and authorize table cards across every Lumen FlowDash source.

Supports database and warehouse sources, uploaded files, web tables (URL/HTTP
sources and ingested HTML tables), and DX33 published document tables. When a
FlowDash project has a ``ProjectDocuments`` store, table cards live in that same
SQLite WAL database and share its DX47 ``SemanticIndex`` (and optional reranker)
with ``PassageIndex``.
"""

from __future__ import annotations

import hashlib
import logging
import re
import sqlite3
import threading

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from panel_flowdash.value_text import redact_secrets

from ..data.sharing import looks_like_pii, shares_values, sharing
from ..data.stats import ColumnStats, TableStats, get_stats_store
from ..documents.models import DocumentError
from ..documents.table_cards import (
    ColumnCard, TableCard, TableCardIndex, TableOrigin, TableSearchResult,
    build_document_table_card, extract_unit, make_card_id, sanitize_url,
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

# Bump when a source's schema or metadata is explicitly invalidated.
_DIRTY_REVISIONS: dict[int, int] = {}
_DIRTY_LOCK = threading.Lock()


def mark_table_cards_dirty(source: Source) -> None:
    """Signal that ``source``'s schema or metadata changed so its table cards refresh on next search."""
    key = id(source)
    with _DIRTY_LOCK:
        _DIRTY_REVISIONS[key] = _DIRTY_REVISIONS.get(key, 0) + 1


def _dirty_revision(source: Source) -> int:
    with _DIRTY_LOCK:
        return _DIRTY_REVISIONS.get(id(source), 0)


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
    allow_vals = include_samples and shares_values()
    if allow_vals and sharing.mask_pii and looks_like_pii(col_name, []):
        allow_vals = False

    samples: list[str] = []
    stat_parts: list[str] = []

    if col_stats is not None:
        if col_stats.primary_key:
            stat_parts.append('PK')
        if col_stats.nulls is not None and col_stats.nulls > 0:
            stat_parts.append(f'nulls={col_stats.nulls:.0%}')
        if col_stats.min is not None or col_stats.max is not None:
            if allow_vals or col_stats.kind in ('numeric', 'temporal'):
                lo = '' if col_stats.min is None else _format_sample(col_stats.min)
                hi = '' if col_stats.max is None else _format_sample(col_stats.max)
                stat_parts.append(f'{lo}..{hi}')
        if col_stats.distinct is not None:
            stat_parts.append(f'distinct={col_stats.distinct:,}')
        if allow_vals:
            raw_vals = [v[0] for v in (col_stats.values or ()) if v and v[0] is not None]
            if not raw_vals and col_stats.examples:
                raw_vals = [v for v in col_stats.examples if v is not None]
            if sharing.mask_pii and raw_vals and looks_like_pii(col_name, [str(v) for v in raw_vals]):
                allow_vals = False
            else:
                for v in raw_vals:
                    s = _format_sample(v)
                    if s and s not in samples:
                        samples.append(s)
                        if len(samples) >= 4:
                            break
    elif isinstance(schema_spec, Mapping):
        lo = schema_spec.get('min', schema_spec.get('inclusiveMinimum'))
        hi = schema_spec.get('max', schema_spec.get('inclusiveMaximum'))
        if lo is not None or hi is not None:
            stat_parts.append(f'{lo}..{hi}')
        if allow_vals and (enum := schema_spec.get('enum')):
            raw_vals = [v for v in enum if v is not None and v != '...']
            if not (sharing.mask_pii and looks_like_pii(col_name, [str(v) for v in raw_vals])):
                for v in raw_vals[:4]:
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

    if not stat_parts and isinstance(col_meta, Mapping) and isinstance(col_meta.get('stats'), str):
        stat_parts.append(col_meta['stats'].strip())

    return tuple(samples), ', '.join(stat_parts)


def _bulk_duckdb_columns(source: DuckDBSource) -> dict[str, list[tuple[str, str]]]:
    """Read all DuckDB table/view columns in one query rather than N round-trips."""
    conn = getattr(source, 'connection', None)
    if conn is None:
        return {}
    try:
        with conn.cursor() as cur:
            rows = cur.execute(
                '''SELECT table_name, column_name, data_type
                   FROM information_schema.columns
                   WHERE table_schema = current_schema()
                   ORDER BY table_name, ordinal_position'''
            ).fetchall()
    except Exception:
        return {}
    result: dict[str, list[tuple[str, str]]] = {}
    for tbl, col, dtype in rows:
        result.setdefault(str(tbl), []).append((str(col), str(dtype)))
    return result


def _sample_rows_for_table(source: BaseSQLSource, table: str, limit: int = 3) -> dict[str, list[str]]:
    """Fetch a few sample values per column for a small source without cached stats."""
    if not shares_values() or limit <= 0:
        return {}
    try:
        sql_expr = source.get_sql_expr(table)
        df = source.execute(f'SELECT * FROM ({sql_expr}) AS _lumen_card_sample LIMIT {int(limit)}')
    except Exception:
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
        except Exception:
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
        except Exception:
            tstats = None

        schema: Mapping[str, Any] = {}
        if tstats is None and not bulk_mode and not (tmeta.get('columns')):
            try:
                got = source.get_schema(table)
                if isinstance(got, Mapping):
                    schema = got
            except Exception:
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
    schema_cols_sig = ''
    if isinstance(source, DuckDBSource) and len(tables) <= _BULK_THRESHOLD:
        conn = getattr(source, 'connection', None)
        if conn is not None:
            try:
                with conn.cursor() as cur:
                    rows = cur.execute(
                        'SELECT table_name, column_name, data_type FROM information_schema.columns '
                        'WHERE table_schema = current_schema() ORDER BY table_name, ordinal_position'
                    ).fetchall()
                schema_cols_sig = hashlib.sha256(repr(rows).encode()).hexdigest()[:16]
            except Exception:
                pass
    raw = (
        f'{id(source)}|{getattr(source, "_metadata_revision", 0)}|'
        f'{getattr(source, "_schema_generation", 0)}|{_dirty_revision(source)}|'
        f'{upload_sig}|{schema_cols_sig}|{sharing.share}|{sharing.mask_pii}|'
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


class ProjectTableCards:
    """Project-scoped manager that keeps ``TableCardIndex`` synchronized and enforces live per-user access."""

    def __init__(self, index: TableCardIndex):
        self.index = index
        self._versions: dict[str, str] = {}
        self._lock = threading.RLock()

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

    def sync(
        self,
        context: Mapping[str, Any],
        *,
        sources: Mapping[str, Source] | None = None,
        force: bool = False,
        include_documents: bool = True,
    ) -> tuple[int, int, int]:
        """Incrementally refresh cards for any source whose schema, metadata or publications changed."""
        with self._lock:
            added = updated = removed = 0
            active_refs: set[str] = set()
            live_sources = self._sources_in_context(context, sources)

            for ref, src in live_sources.items():
                active_refs.add(ref)
                try:
                    tables = list(listed_tables(src))
                except Exception:
                    continue
                token = _source_version_token(src, tables, context)
                if not force and self._versions.get(ref) == token:
                    continue
                cards = build_source_table_cards(src, ref, tables, context=context)
                a, u, r = self.index.sync_source(ref, cards)
                added += a
                updated += u
                removed += r
                self._versions[ref] = token

            # Sync DX33 published document tables visible to this session.
            doc_session = context.get(DOCUMENT_SESSION) if include_documents else None
            if doc_session is not None and hasattr(doc_session, 'tables'):
                try:
                    pubs = doc_session.tables.available()
                except (DocumentError, sqlite3.Error):
                    pubs = ()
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
                        )
                    except (DocumentError, sqlite3.Error):
                        continue
                    a, u, r = self.index.sync_source(pub.ref, [card])
                    added += a
                    updated += u
                    removed += r
                    self._versions[pub.ref] = token

            # Remove cards for unbound regular sources (never drop other users' document cards from a shared store).
            for old_ref in list(self._versions):
                if old_ref not in active_refs and not old_ref.startswith('document_'):
                    removed += self.index.remove_source(old_ref)
                    del self._versions[old_ref]

            if (added or updated or removed) and self.index.semantic is not None:
                # Keep vectors current if the semantic index is already active.
                if self.index.semantic.status == 'ready':
                    self.index.backfill_vectors()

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
            except Exception:
                continue
            if scope is not None:
                tables = scope.filter(src, tables)
            for table in tables:
                allowed.append(make_card_id(ref, table))

        doc_session = context.get(DOCUMENT_SESSION) if include_documents else None
        if doc_session is not None and hasattr(doc_session, 'tables'):
            identity = session_identity(context)
            session_ident = getattr(getattr(doc_session, '_rights', None), 'identity', None)
            if session_ident is None or identity == session_ident:
                try:
                    pubs = doc_session.tables.available()
                except (DocumentError, sqlite3.Error):
                    pubs = ()
                bound = getattr(doc_session.tables, '_bound', {})
                for pub in pubs:
                    if source_filter is not None and pub.ref != source_filter:
                        continue
                    if not _document_publication_allowed(doc_session._store, pub, assistant=assistant):
                        continue
                    doc_src = bound.get(pub.ref)
                    if doc_src is not None:
                        if not doc_src._read.allows(context, identity):
                            continue
                        if not can_access_table(doc_src, pub.table, context):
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
        ))
        checked = tuple(hit for hit in result.hits if hit.card.card_id in still_allowed)
        return TableSearchResult(
            status='ok' if checked else 'not_found',
            hits=checked,
            strategy=result.strategy,
            total_scoped=result.total_scoped,
            truncated=result.truncated,
        )


def project_table_cards(context: dict[str, Any]) -> ProjectTableCards:
    """Return the ``ProjectTableCards`` bound to ``context``, sharing the project's document store if present."""
    existing = context.get(TABLE_CARDS_KEY)
    if isinstance(existing, ProjectTableCards):
        return existing
    doc_service = context.get(DOCUMENT_SERVICE)
    doc_session = context.get(DOCUMENT_SESSION)
    store = None
    semantic = None
    if doc_service is not None:
        store = getattr(doc_service, '_store', None)
        semantic = getattr(doc_service, '_semantic', None)
    elif doc_session is not None:
        service = getattr(doc_session, '_service', None)
        store = getattr(doc_session, '_store', None)
        semantic = getattr(service, '_semantic', None) if service is not None else None
    manager = ProjectTableCards(TableCardIndex(store, semantic=semantic))
    context[TABLE_CARDS_KEY] = manager
    return manager
