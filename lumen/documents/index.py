"""Incremental lexical search in the project store's WAL database.

Use ``PassageIndex(store).publish`` instead of publishing bytes first. The
trusted extractor receives a binary stream and the proposed Version. Yield
all Pages in order, or Sections with unique locators. Raise on cancellation
or failure. ``add`` promotes an existing extraction without reading the blob.
Both accept a short ``check(db)`` fence, including in the activation transaction.

For assistant reads bind the index to ``store.with_access(...)``. Pass the
chat's document IDs to ``search``; None means all authorized documents. These
are synchronous worker operations. ``IndexedLibrary`` in retrieval provides
async PDF reads. A host without FTS5 can still use DocumentLibrary directly.
"""

import json
import math
import sqlite3
import sys
import time
import zlib

from array import array
from collections.abc import (
    Callable, Iterable, Iterator, Sequence,
)
from contextlib import contextmanager
from dataclasses import replace
from itertools import batched, islice
from typing import TYPE_CHECKING, BinaryIO
from uuid import uuid4

from .chunking import (
    WORD, Section, Source, fold, source_windows,
)
from .coords import PageGeometry, Quad
from .extractors.pdf import outdated_profile
from .models import (
    DocumentError, LayoutSpan, OCRWord, Page, TableCandidate, TableCell,
    Version,
)
from .policy import unavailable
from .retrieval import SearchResult, ranked_passages

if TYPE_CHECKING:
    from .embeddings import SemanticIndex
    from .store import SQLiteStore, Target

type Check = Callable[[sqlite3.Connection], None]

# About 400 dense pages. Each indexed character is stored several times over, with its glyph.
MAX_INDEXED_CHARS = 2_000_000
_GLYPHS = b'G1'
_MISSING = float('nan')

_SCHEMA = (
    # Only the activation transaction sets extraction_id. Staged chunks cannot join scope.
    '''CREATE TABLE IF NOT EXISTS passage_builds (
        build TEXT PRIMARY KEY, extraction_id TEXT UNIQUE, touched REAL, partial INTEGER,
        chunks INTEGER, tokens INTEGER
    )''',
    '''CREATE TABLE IF NOT EXISTS passage_sources (
        build TEXT REFERENCES passage_builds ON DELETE CASCADE, locator NOT NULL,
        blocks TEXT, headings TEXT, geometry TEXT, glyphs TEXT, PRIMARY KEY (build, locator)
    )''',
    '''CREATE TABLE IF NOT EXISTS passage_chunks (
        id INTEGER PRIMARY KEY, build TEXT REFERENCES passage_builds ON DELETE CASCADE,
        locator NOT NULL, start INTEGER, end INTEGER, literal TEXT, body TEXT, heading TEXT, tokens INTEGER
    )''',
    'CREATE INDEX IF NOT EXISTS chunks_by_build ON passage_chunks(build)',
    '''CREATE VIRTUAL TABLE IF NOT EXISTS passage_fts USING fts5(
        body, heading, content='passage_chunks', content_rowid='id', tokenize='ascii'
    )''',
    '''CREATE TRIGGER IF NOT EXISTS passage_insert AFTER INSERT ON passage_chunks BEGIN
        INSERT INTO passage_fts(rowid, body, heading) VALUES (new.id, new.body, new.heading);
    END''',
    '''CREATE TRIGGER IF NOT EXISTS passage_delete AFTER DELETE ON passage_chunks BEGIN
        INSERT INTO passage_fts(passage_fts, rowid, body, heading) VALUES ('delete', old.id, old.body, old.heading);
    END''',
)

# FTS5's built-in bm25 uses global corpus statistics, including denied and
# staged rows. Compute BM25 on the scoped postings instead (k1=1.2, b=0.75).
_RANK = '''
    WITH corpus AS (
        SELECT sum(chunks) AS n, sum(tokens) * 1.0 / sum(chunks) AS avg_len
        FROM scope JOIN passage_builds USING (extraction_id)
    ), hits AS MATERIALIZED (
        SELECT c.id, term.value, c.tokens,
               (length(c.body) - length(replace(c.body, ' ' || term.value || ' ', '')) +
                0.5 * (length(c.heading) - length(replace(c.heading, ' ' || term.value || ' ', ''))))
                / (length(term.value) + 2) AS tf
        FROM json_each(:terms) term CROSS JOIN passage_fts f
        JOIN passage_chunks c ON c.id = f.rowid
        JOIN passage_builds b USING (build) JOIN scope USING (extraction_id)
        WHERE passage_fts MATCH ('"' || replace(term.value, '"', '""') || '"')
    ), frequencies AS (
        SELECT *, count(*) OVER (PARTITION BY value) AS df FROM hits
    ), scores AS (
        SELECT id, sum(ln(1 + (n - df + 0.5) / (df + 0.5)) *
               tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * tokens / avg_len))) AS score
        FROM frequencies CROSS JOIN corpus GROUP BY id
    )
    SELECT s.*, c.id, c.build, c.locator, c.start, c.end, 0 AS semantic_only
    FROM scores JOIN passage_chunks c USING (id)
    JOIN passage_builds b USING (build) JOIN scope s USING (extraction_id)
    ORDER BY instr(c.literal, :phrase) > 0 DESC, CASE WHEN :boost THEN identifier_hits(c.literal) END DESC,
             score DESC, s.document_id, c.locator, c.start LIMIT 64
'''


def _fts5(db):
    return db.execute("SELECT 1 FROM pragma_module_list WHERE name = 'fts5'").fetchone() is not None


def _installed(db):
    return db.execute("SELECT 1 FROM sqlite_master WHERE name = 'passage_fts'").fetchone() is not None


def cleanup_index(db: sqlite3.Connection, now: float) -> None:
    """Sweep stale text independently of trash retention. Allow an hour between staging writes."""
    if _installed(db) and _fts5(db):
        db.execute('''
            DELETE FROM passage_builds WHERE
                (extraction_id IS NULL AND touched < ?) OR
                (extraction_id IS NOT NULL AND extraction_id NOT IN (
                    SELECT v.extraction_id FROM documents d JOIN versions v ON d.current_version = v.version
                    WHERE d.deleted_at IS NULL
                ))
        ''', (now - 3600,))
    if (
        _fts5(db)
        and db.execute("SELECT 1 FROM sqlite_master WHERE name = 'table_cards'").fetchone()
        and db.execute("SELECT 1 FROM sqlite_master WHERE name = 'document_tables'").fetchone()
    ):
        db.execute('''
            DELETE FROM table_cards
            WHERE source_ref LIKE 'document_%'
              AND source_ref NOT IN (SELECT ref FROM document_tables)
        ''')
    if (
        db.execute("SELECT 1 FROM sqlite_master WHERE name = 'column_cards'").fetchone()
        and db.execute("SELECT 1 FROM sqlite_master WHERE name = 'document_tables'").fetchone()
    ):
        db.execute('''
            DELETE FROM column_cards
            WHERE source_ref LIKE 'document_%'
              AND source_ref NOT IN (SELECT ref FROM document_tables)
        ''')
    if (
        db.execute("SELECT 1 FROM sqlite_master WHERE name = 'categorical_columns'").fetchone()
        and db.execute("SELECT 1 FROM sqlite_master WHERE name = 'document_tables'").fetchone()
    ):
        db.execute('''
            DELETE FROM categorical_columns
            WHERE source_ref LIKE 'document_%'
              AND source_ref NOT IN (SELECT ref FROM document_tables)
        ''')


class Glyphs(Sequence):
    """Page quads decoded on access from compressed little-endian doubles, eight per glyph.

    A search reads several candidate pages but keeps at most eight spans, so it
    must not build a tuple of tuples for every character on each page.
    """

    __slots__ = ('_data', '_length', '_values')

    def __init__(self, data: bytes):
        if data[:2] != _GLYPHS or len(data) < 6:
            raise DocumentError('corrupt', 'Unsupported glyph encoding.')
        self._data = data
        self._values = None
        self._length = int.from_bytes(data[2:6], 'little')

    @staticmethod
    def pack(quads: Sequence[Quad | None]) -> bytes:
        if isinstance(quads, Glyphs):
            return quads._data
        flat = []
        extend = flat.extend
        missing = (_MISSING,) * 8
        for q in quads:
            if q is None:
                extend(missing)
            else:
                (x0, y0), (x1, y1), (x2, y2), (x3, y3) = q
                extend((x0, y0, x1, y1, x2, y2, x3, y3))
        values = array('d', flat)
        if sys.byteorder != 'little':
            values.byteswap()
        return _GLYPHS + len(quads).to_bytes(4, 'little') + zlib.compress(values.tobytes(), 1)

    def _decoded(self):
        if self._values is None:
            try:
                values = array('d', zlib.decompress(self._data[6:]))
            except (zlib.error, ValueError) as exc:
                raise DocumentError('corrupt', 'Glyph data cannot be decoded.') from exc
            if sys.byteorder != 'little':
                values.byteswap()
            if len(values) != 8 * self._length:
                raise DocumentError('corrupt', 'Glyph data does not match the page text.')
            self._values = values
        return self._values

    def _quad(self, i):
        v = self._values
        base = 8 * i
        x0 = v[base]
        if math.isnan(x0):
            return None
        return (x0, v[base + 1]), (v[base + 2], v[base + 3]), (v[base + 4], v[base + 5]), (v[base + 6], v[base + 7])

    def has_any(self, start: int, end: int) -> bool:
        v = self._decoded()
        start = max(0, start)
        end = min(self._length, end)
        for base in range(8 * start, 8 * end, 8):
            x0 = v[base]
            if not math.isnan(x0):
                return True
        return False

    def non_none(self, start: int, end: int) -> tuple[Quad, ...]:
        v = self._decoded()
        start = max(0, start)
        end = min(self._length, end)
        out = []
        append = out.append
        for base in range(8 * start, 8 * end, 8):
            x0 = v[base]
            if not math.isnan(x0):
                append(((x0, v[base + 1]), (v[base + 2], v[base + 3]),
                        (v[base + 4], v[base + 5]), (v[base + 6], v[base + 7])))
        return tuple(out)

    def __len__(self):
        return self._length

    def __getitem__(self, key):
        v = self._decoded()
        if isinstance(key, slice):
            out = []
            append = out.append
            for i in range(*key.indices(self._length)):
                base = 8 * i
                x0 = v[base]
                if math.isnan(x0):
                    append(None)
                else:
                    append(((x0, v[base + 1]), (v[base + 2], v[base + 3]),
                            (v[base + 4], v[base + 5]), (v[base + 6], v[base + 7])))
            return tuple(out)
        if key < 0:
            key += self._length
        if not 0 <= key < self._length:
            raise IndexError('Glyph index out of range.')
        return self._quad(key)

    def __eq__(self, other):
        # Like a tuple, so equal values hash alike.
        if isinstance(other, (Glyphs, tuple)):
            return len(self) == len(other) and tuple(self) == tuple(other)
        return NotImplemented

    def __hash__(self):
        return hash(tuple(self))

    def __repr__(self):
        return f'Glyphs({self._length})'


# Fields of the page geometry JSON array, in order. SQL readers address them by position.
_GEOMETRY = ('media_box', 'crop_box', 'rotation', 'user_unit', 'page_count', 'status',
             'layout', 'words', 'ocr_reason', 'tables', 'table_error')


def geometry_path(field):
    return f'$[{_GEOMETRY.index(field)}]'


def _cell_dict(cell: TableCell) -> dict:
    return {
        'row': cell.row,
        'column': cell.column,
        'raw': cell.raw,
        'ranges': cell.ranges,
        'page': cell.page,
        'quad': cell.quad,
        'locator': cell.locator,
        'rowspan': cell.rowspan,
        'colspan': cell.colspan,
        'suggested_type': cell.suggested_type,
        'suggested_value': cell.suggested_value,
        'warnings': cell.warnings,
    }


def _table_dict(table: TableCandidate) -> dict:
    return {
        'candidate_id': table.candidate_id,
        'document_id': table.document_id,
        'version': table.version,
        'extraction_id': table.extraction_id,
        'method': table.method,
        'caption': table.caption,
        'headers': table.headers,
        'rows': [[_cell_dict(c) for c in row] for row in table.rows],
        'confidence': table.confidence,
        'warnings': table.warnings,
        'header_rows': table.header_rows,
        'pages': table.pages,
        'columns': table.columns,
        'caption_locator': table.caption_locator,
    }


def _encode(build, source):
    geometry = glyphs = None
    headings = ()
    if isinstance(source, Page):
        locator = source.page
        g = source.geometry
        layout = [(s.start, s.end, s.kind, s.region) for s in source.layout]
        words = [(w.start, w.end, w.confidence) for w in source.ocr_words]
        tables = [_table_dict(table) for table in source.tables]
        fields = dict(media_box=g.media_box, crop_box=g.crop_box, rotation=g.rotation, user_unit=g.user_unit,
                      page_count=source.page_count, status=source.status, layout=layout, words=words,
                      ocr_reason=source.ocr_reason, tables=tables, table_error=source.table_error)
        geometry = json.dumps([fields[f] for f in _GEOMETRY])
        glyphs = Glyphs.pack(source.quads)
    else:
        locator = source.locator
        headings = source.headings
        # Sections use the auxiliary column for source positions rather than PDF glyphs.
        glyphs = json.dumps(dict(kind=source.kind, lines=source.lines, source_range=source.source_range,
                                 path=source.path, raw_text=source.raw_text, position=source.position,
                                 count=source.count, tables=[_table_dict(t) for t in source.tables]))
    blocks = json.dumps([(b.start, b.text) for b in source.blocks], ensure_ascii=False)
    return build, locator, blocks, json.dumps(headings), geometry, glyphs


def _table(record):
    def cell(data):
        if data['quad'] is not None:
            data['quad'] = tuple(map(tuple, data['quad']))
        data['ranges'] = tuple(map(tuple, data['ranges']))
        data['warnings'] = tuple(data['warnings'])
        return TableCell(**data)

    for field in ('headers', 'pages', 'columns', 'warnings'):
        record[field] = tuple(record[field])
    record['rows'] = tuple(tuple(map(cell, row)) for row in record['rows'])
    return TableCandidate(**record)


def ocr_count(db, build):
    return db.execute("""SELECT count(*) FROM passage_sources WHERE build=?
                         AND json_extract(geometry, ?)='needs_ocr'""", (build, geometry_path('status'))).fetchone()[0]


def _read(db, row, locator) -> Source:
    data = db.execute(
        'SELECT * FROM passage_sources WHERE build = ? AND locator = ?', (row['build'], locator),
    ).fetchone()
    if not data:
        raise DocumentError('invalid_page', 'No such page or section.')
    text = ''.join(line for _, line in json.loads(data['blocks']))
    if data['geometry'] is None:
        metadata = json.loads(data['glyphs'] or '{}')
        for key in ('lines', 'source_range'):
            metadata[key] = tuple(metadata.get(key, ()))
        metadata['tables'] = tuple(map(_table, metadata.get('tables', ())))
        return Section(locator, text, tuple(json.loads(data['headings'])), **metadata)
    media, crop, rotation, unit, count, status, *annotations = json.loads(data['geometry'])
    # Each extraction feature appends its annotations to the page geometry.
    spans = annotations[0] if annotations else ()
    words, reason = annotations[1:3] or ((), None)
    tables, table_error = annotations[3:] or ((), None)
    layout = tuple(LayoutSpan(a, b, kind, tuple(region) if region else None) for a, b, kind, region in spans)
    geometry = PageGeometry(tuple(media), tuple(crop), rotation, unit)
    if isinstance(data['glyphs'], bytes):
        glyphs = Glyphs(data['glyphs'])
    else:
        # Indexes built before the compact encoding stored JSON.
        glyphs = tuple(tuple(map(tuple, q)) if q else None for q in json.loads(data['glyphs']))
    if len(glyphs) != len(text):
        raise DocumentError('corrupt', 'Glyph data does not match the page text.')
    return Page(row['document_id'], row['version'], row['extraction_id'], locator, count, geometry, status, text,
                glyphs, layout, tuple(OCRWord(*w) for w in words), reason,
                tables=tuple(map(_table, tables)), table_error=table_error)


def _terms(words):
    # Replacing a whole word must leave both boundaries of its neighbors intact.
    return ' ' + '  '.join(words) + ' '


def _rows(build, version, sources, max_chars=MAX_INDEXED_CHARS):
    pages = number = chars = 0
    expected = None
    locators = set()
    for number, source in enumerate(sources, 1):
        chars += len(source.text)
        if chars > max_chars:
            raise DocumentError('output_limit', 'Document exceeds the indexed text limit.')
        if isinstance(source, Page):
            pages += 1
            expected = source.page_count if expected is None else expected
            if (
                source.page != number or pages != number or source.page_count != expected or
                (source.document_id, source.version, source.extraction_id) != (
                    version.document_id, version.version, version.extraction_id
                ) or len(source.quads) != len(source.text)
            ):
                raise DocumentError('invalid_page', 'Inconsistent page sequence or glyphs.')
        else:
            if pages or not isinstance(source.locator, str) or not source.locator.strip():
                raise ValueError('Provide only pages or only named sections.')
            if source.locator in locators:
                raise ValueError('Section locators must be unique.')
            locators.add(source.locator)
            for table in source.tables:
                if ((table.document_id, table.version, table.extraction_id) != (
                    version.document_id, version.version, version.extraction_id
                ) or any(cell.locator != source.locator or cell.page is not None for row in table.rows for cell in row)):
                    raise ValueError('Table does not belong to this section.')

        data = _encode(build, source)
        partial = isinstance(source, Page) and (source.status == 'needs_ocr' or source.table_error is not None)
        locator = data[1]
        for start, end, text, headings in source_windows(source):
            heading = _terms(WORD.findall(fold(' '.join(headings)))) if headings else ''
            literal = fold(text).replace('\r\n', ' ')
            words = WORD.findall(literal)
            chunk = build, locator, start, end, literal, _terms(words), heading, max(1, len(words))
            yield data, chunk, partial
            data = None
        if data:
            yield data, None, partial
    if not number or (pages and pages != expected):
        raise DocumentError('incomplete', 'Expected a complete extraction.')


def _rank(db, phrase, terms):
    if not terms:
        return ()
    identifiers = {
        word for word in phrase.split() if WORD.search(word) and any(c.isdigit() or c in '-_/' for c in word)
    }
    if not db.execute("SELECT sqlite_compileoption_used('ENABLE_MATH_FUNCTIONS')").fetchone()[0]:
        db.create_function('ln', 1, math.log)
    db.create_function('identifier_hits', 1, lambda text: sum(w in text for w in identifiers))
    return db.execute(_RANK, {'terms': json.dumps(terms), 'phrase': phrase, 'boost': bool(identifiers)})


class PassageIndex:
    """Session-bound project index. No query or authorization survives a search."""

    def __init__(
        self, store: 'SQLiteStore', *, max_chars: int = MAX_INDEXED_CHARS, semantic: 'SemanticIndex | None' = None,
    ):
        if type(max_chars) is not int or max_chars < 1:
            raise ValueError('Specify a positive indexed text limit.')
        self.store = store
        self.max_chars = max_chars
        self.semantic = semantic
        with store.transaction() as db:
            self.available = _fts5(db)
            if not self.available or _installed(db):
                return
        self.rebuild()

    def _require(self):
        if not self.available:
            raise DocumentError('index_unavailable', 'SQLite FTS5 is unavailable.')

    def rebuild(self) -> None:
        """Recreate postings from stored chunk text in a maintenance transaction."""
        self._require()
        with self.store.transaction(write=True) as db:
            for statement in _SCHEMA:
                db.execute(statement)
            db.execute("INSERT INTO passage_fts(passage_fts) VALUES ('rebuild')")

    def publish(
        self, target: 'Target', source: BinaryIO, *, title: str, parser_profile: str,
        extract: Callable[[BinaryIO, Version], Iterable[Source]], check: Check | None = None,
    ) -> Version:
        """Publish the blob and complete search index in one compare-and-swap."""
        self._require()
        with self.store._staging(target, source, title, parser_profile) as staged:
            candidate = self.store._candidate(target, staged, parser_profile)
            with staged.path.open('rb') as stream, self._stage(candidate, lambda: extract(stream, candidate), check) as db:
                result = self.store._publish(db, target, staged, title, parser_profile, candidate=candidate)
                if result != candidate:
                    raise DocumentError('changed', 'Another update has already been published.')
                return result

    def add(self, version: Version, sources: Iterable[Source], *, check: Check | None = None) -> None:
        """Index cached pages of a current extraction. Never replace immutable evidence."""
        def current_revision(db):
            row = self.store._current(
                db, version.document_id, version=version.version, extraction_id=version.extraction_id, write=True,
            )
            if row['parser_profile'] != version.parser_profile:
                raise unavailable()
            return row['policy_revision']

        with self.store.transaction() as db:
            revision = current_revision(db)
        with self._stage(version, lambda: sources, check) as db:
            if current_revision(db) != revision:
                raise unavailable()

    @contextmanager
    def _stage(self, version, extract, check) -> Iterator[sqlite3.Connection]:
        self._require()
        build = uuid4().hex
        with self.store.transaction() as db:
            if check:
                check(db)
            existing = db.execute(
                'SELECT 1 FROM passage_builds WHERE extraction_id = ?', (version.extraction_id,),
            ).fetchone()
        if existing:
            with self.store.transaction(write=True) as db:
                if check:
                    check(db)
                if db.execute(
                    'SELECT 1 FROM passage_builds WHERE extraction_id = ?', (version.extraction_id,),
                ).fetchone():
                    yield db
                    return
        staged = False
        committed = False
        try:
            rows = iter(_rows(build, version, extract(), self.max_chars))
            first = list(islice(rows, 32))
            if len(first) < 32:
                # Commit small documents in a single transaction without an intermediate staging row.
                records = [row for row, _, _ in first if row]
                chunks = [chunk for _, chunk, _ in first if chunk]
                partial = any(missing for _, _, missing in first)
                count = len(chunks)
                tokens = sum(chunk[-1] for chunk in chunks)
                with self.store.transaction(write=True) as db:
                    if check:
                        check(db)
                    if db.execute(
                        'SELECT 1 FROM passage_builds WHERE extraction_id = ?', (version.extraction_id,),
                    ).fetchone():
                        yield db
                        committed = True
                        return
                    db.execute(
                        'INSERT INTO passage_builds(build, touched) VALUES (?, ?)',
                        (build, time.time()),
                    )
                    if records:
                        db.executemany('INSERT INTO passage_sources VALUES (?, ?, ?, ?, ?, ?)', records)
                    if chunks:
                        db.executemany('INSERT INTO passage_chunks VALUES (NULL, ?, ?, ?, ?, ?, ?, ?, ?)', chunks)
                    yield db
                    changed = db.execute('''
                        UPDATE OR IGNORE passage_builds SET extraction_id = ?, partial = ?, chunks = ?, tokens = ?
                        WHERE build = ?
                    ''', (version.extraction_id, partial, count, tokens, build))
                    if not changed.rowcount:
                        raise DocumentError('changed', 'Index stage expired or was superseded.')
                committed = True
                return

            partial, count, tokens = self._write_initial(build, first, check)
            staged = True
            tail_records, tail_chunks, partial, count, tokens = self._write_rest(
                build, rows, check, partial, count, tokens,
            )
            with self.store.transaction(write=True) as db:
                if tail_records or tail_chunks:
                    touched = db.execute('UPDATE passage_builds SET touched = ? WHERE build = ?', (time.time(), build))
                    if not touched.rowcount:
                        raise DocumentError('changed', 'Index stage expired or was superseded.')
                    if tail_records:
                        db.executemany('INSERT INTO passage_sources VALUES (?, ?, ?, ?, ?, ?)', tail_records)
                    if tail_chunks:
                        db.executemany('INSERT INTO passage_chunks VALUES (NULL, ?, ?, ?, ?, ?, ?, ?, ?)', tail_chunks)
                if check:
                    check(db)
                yield db
                changed = db.execute('''
                    UPDATE OR IGNORE passage_builds SET extraction_id = ?, partial = ?, chunks = ?, tokens = ?
                    WHERE build = ?
                ''', (version.extraction_id, partial, count, tokens, build))
                if not changed.rowcount:
                    raise DocumentError('changed', 'Index stage expired or was superseded.')
            committed = True
        finally:
            if staged and not committed:
                with self.store.transaction(write=True) as db:
                    db.execute('DELETE FROM passage_builds WHERE build = ? AND extraction_id IS NULL', (build,))

    def _write_initial(self, build, batch, check):
        records = [row for row, _, _ in batch if row]
        chunks = [chunk for _, chunk, _ in batch if chunk]
        partial = any(missing for _, _, missing in batch)
        count = len(chunks)
        tokens = sum(chunk[-1] for chunk in chunks)
        with self.store.transaction(write=True) as db:
            if check:
                check(db)
            db.execute('INSERT INTO passage_builds(build, touched) VALUES (?, ?)', (build, time.time()))
            if records:
                db.executemany('INSERT INTO passage_sources VALUES (?, ?, ?, ?, ?, ?)', records)
            if chunks:
                db.executemany('INSERT INTO passage_chunks VALUES (NULL, ?, ?, ?, ?, ?, ?, ?, ?)', chunks)
        return partial, count, tokens

    def _write_rest(self, build, rows, check, partial, count, tokens):
        # Pull parser output and serialize glyphs before taking the writer lock.
        pending = None
        for batch in batched(rows, 256):
            if pending is not None:
                self._flush_batch(build, pending, check)
            records = [row for row, _, _ in batch if row]
            chunks = [chunk for _, chunk, _ in batch if chunk]
            partial |= any(missing for _, _, missing in batch)
            count += len(chunks)
            tokens += sum(chunk[-1] for chunk in chunks)
            pending = (records, chunks)
        if pending is None:
            return [], [], partial, count, tokens
        return pending[0], pending[1], partial, count, tokens

    def _flush_batch(self, build, pending, check):
        records, chunks = pending
        with self.store.transaction(write=True) as db:
            if check:
                check(db)
            touched = db.execute('UPDATE passage_builds SET touched = ? WHERE build = ?', (time.time(), build))
            if not touched.rowcount:
                raise DocumentError('changed', 'Index stage expired or was superseded.')
            if records:
                db.executemany('INSERT INTO passage_sources VALUES (?, ?, ?, ?, ?, ?)', records)
            if chunks:
                db.executemany('INSERT INTO passage_chunks VALUES (NULL, ?, ?, ?, ?, ?, ?, ?, ?)', chunks)

    def read(self, document_id: str, page: int | str = 1) -> Source:
        """Read an authorized page or structural locator without reopening the original."""
        self._require()
        if not isinstance(page, str) and (type(page) is not int or page < 1):
            raise DocumentError('invalid_page', 'Provide a positive page number or section locator.')
        with self.store.transaction() as db:
            current = self.store._current(db, document_id, assistant=True)
            row = db.execute(
                'SELECT * FROM versions JOIN passage_builds USING (extraction_id) WHERE version = ?',
                (current['version'],),
            ).fetchone()
            if not row:
                raise unavailable()
            if outdated_profile(row['parser_profile']):
                raise DocumentError('changed', 'Reprocess this document with the installed parser before reading it.')
            result = _read(db, row, page)
        self.store.resolve(document_id, extraction_id=row['extraction_id'], assistant=True)
        return result

    def _syncing(self, db, documents: tuple[str, ...] | None) -> bool:
        """Whether an unfinished sync in this reader's authorized scope can still add matches."""
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='sync_jobs'").fetchone():
            return False
        if documents is None:
            # Discovery and the first publication have no document rows yet.
            collections = db.execute('''
                SELECT c.*, NULL AS document_id, NULL AS restriction
                FROM collections c JOIN sync_jobs s USING (collection_id)
                WHERE c.project=? AND s.state NOT IN ('idle', 'complete')
            ''', (self.store.project,))
            return any(self.store._allowed(row, assistant=True) for row in collections)
        return bool(db.execute('''
            SELECT 1 FROM scope JOIN documents USING (document_id) JOIN sync_jobs USING (collection_id)
            WHERE sync_jobs.state NOT IN ('idle', 'complete') LIMIT 1
        ''').fetchone())

    def search(self, query: str, documents: tuple[str, ...] | None = None, *, budget: int = 4096) -> SearchResult:
        """Rank up to 32 distinct literal terms and return up to eight spans.

        ``budget`` counts Unicode characters of verbatim context. Truncating
        the query or searching an unfinished collection reports partial coverage.
        """
        if not self.available:
            return SearchResult('index_unavailable')
        if not isinstance(query, str) or not query.strip() or len(query) > 512:
            raise ValueError('Use a nonblank query of at most 512 characters.')
        if type(budget) is not int or budget < 1:
            raise ValueError('Use a positive integer budget.')
        phrase = fold(query.strip()).replace('\r\n', ' ')
        words = list(dict.fromkeys(WORD.findall(phrase)))
        terms = words[:32]
        with self.store.transaction() as db:
            if not _installed(db):
                return SearchResult('index_unavailable')
            self.store._search_scope(db, documents)
            outdated = [
                (row['extraction_id'],) for row in db.execute(
                    'SELECT extraction_id, parser_profile FROM scope JOIN versions USING (extraction_id)'
                ) if outdated_profile(row['parser_profile'])
            ]
            # Extractions by an earlier page reader wait for the next sync, so their absence is not a miss.
            db.executemany('DELETE FROM scope WHERE extraction_id = ?', outdated)
            if not db.execute('SELECT 1 FROM scope LIMIT 1').fetchone():
                # Never touch the shared postings without a readable document: their cost reveals other text.
                return SearchResult('partial' if outdated or self._syncing(db, documents) else 'not_found')
            missing = db.execute('''
                SELECT build FROM scope LEFT JOIN passage_builds USING (extraction_id)
                WHERE build IS NULL OR partial LIMIT 1
            ''').fetchone()
            if documents and len(documents) == 1 and missing and missing['build'] is None:
                return SearchResult('partial', not_indexed=True)
            partial = bool(outdated) or len(words) > len(terms) or bool(missing) or self._syncing(db, documents)
            rows = _rank(db, phrase, terms)
            strategy = 'lexical'
            if self.semantic is not None and terms:
                rows, strategy = self.semantic.rank(db, query, list(rows))
            result = ranked_passages(rows, phrase, set(terms), budget, partial, lambda r: _read(db, r, r['locator']))
            if strategy != 'lexical':
                result = replace(result, strategy=strategy)
        self.store.check_delivery(result.hits)
        return result
