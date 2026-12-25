"""Private, version-bound publication records for reviewed document tables."""

from __future__ import annotations

import hashlib
import json
import re

from dataclasses import asdict, dataclass
from functools import cache
from io import BytesIO
from uuid import uuid4

import duckdb
import pyarrow.parquet as pq
import sqlglot

from sqlglot import exp

from .extractors.base import office_reader
from .index import _installed, _table, geometry_path
from .jobs import HOSTED_PROFILE, PDFTables
from .models import DocumentError, TableCandidate
from .policy import unavailable
from .store import SQLiteStore
from .tables import reviewed_table, stitch


@dataclass(frozen=True)
class TableReview:
    candidate: TableCandidate
    build: str
    revision: int


@dataclass(frozen=True)
class Publication:
    ref: str
    table: str
    columns: tuple[tuple[str, str], ...]
    document_id: str
    version: str
    candidate_id: str
    revision: str


def _identifier(label, keywords):
    if not isinstance(label, str) or not label.isprintable():
        raise ValueError('Specify a printable SQL name.')
    name = re.sub('[^a-z0-9]+', '_', label.lower()).strip('_')
    if not name or len(name) > 60:
        raise ValueError('Use a name with 1 to 60 ASCII letters, digits or separators.')
    if name[0].isdigit() or name in keywords or not _plain(name):
        name = f't_{name}'
    return name


@cache
def _plain(name):
    """Whether the SQL node's parser (sqlglot) reads ``name`` unquoted as a plain identifier."""
    query = f'SELECT {name} FROM {name} WHERE {name} > 0 GROUP BY {name} ORDER BY {name}'
    try:
        parsed = sqlglot.parse_one(query, read='duckdb')
    except sqlglot.errors.SqlglotError:
        return False
    columns = list(parsed.find_all(exp.Column))
    return (parsed.sql('duckdb') == query and len(columns) == 4 and all(c.name == name for c in columns)
            and [t.name for t in parsed.find_all(exp.Table)] == [name])


@cache
def _restricted_keywords():
    with duckdb.connect(config={'enable_external_access': False}) as connection:
        return frozenset(row[0] for row in connection.execute(
            "SELECT keyword_name FROM duckdb_keywords() WHERE keyword_category != 'unreserved'"
        ).fetchall())


def _fence(parent):
    # Every change to these deletes the approval, so the value never repeats for
    # a ref. Unlike the collection's policy_revision, deleting, restoring or
    # restricting a sibling document leaves it alone.
    key = [parent['version'], parent['extraction_id'], parent['policy'], parent['restriction']]
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()


def reviewed_schema(name, columns):
    """Use the same SQL spellings for review, Parquet, DuckDB and table permissions."""
    keywords = _restricted_keywords()
    table = _identifier(name, keywords)
    schema = tuple((_identifier(label, keywords), kind) for label, kind in columns)
    if len({key for key, _ in schema}) != len(schema):
        raise ValueError('Column names collide after conversion to SQL names.')
    return table, schema


class Publications:
    """A session's scoped store checks live project access at both transaction boundaries."""

    def __init__(self, store: SQLiteStore, profile: str):
        self.store = store
        self.profile = profile

    @staticmethod
    def initialize(db):
        # Keeping Parquet in the same private database as its approval avoids a
        # second commit point, orphan files and any path a SQL reader could open.
        db.execute('''CREATE TABLE IF NOT EXISTS document_tables (
            ref TEXT PRIMARY KEY, version TEXT NOT NULL REFERENCES versions ON DELETE CASCADE,
            build TEXT NOT NULL, candidate_id TEXT NOT NULL, name TEXT NOT NULL, columns TEXT NOT NULL,
            lineage TEXT NOT NULL, parquet BLOB NOT NULL, approved_by TEXT NOT NULL,
            UNIQUE(version, candidate_id))''')
        # A provider suspension can retain the current version. Even if it
        # returns before the next read, the previous approval must stay gone.
        db.execute('''CREATE TRIGGER IF NOT EXISTS withdraw_document_tables
            AFTER UPDATE OF current_version, deleted_at, restriction ON documents
            WHEN OLD.current_version IS NOT NEW.current_version OR NEW.deleted_at IS NOT NULL
                 OR OLD.restriction IS NOT NEW.restriction BEGIN
                DELETE FROM document_tables WHERE version=OLD.current_version;
            END''')
        db.execute('''CREATE TRIGGER IF NOT EXISTS withdraw_collection_tables
            AFTER UPDATE OF policy ON collections WHEN OLD.policy IS NOT NEW.policy BEGIN
                DELETE FROM document_tables WHERE version IN
                    (SELECT current_version FROM documents WHERE collection_id=OLD.collection_id);
            END''')

    def _matches_profile(self, parser_profile: str) -> bool:
        if PDFTables.matches(parser_profile, self.profile):
            return True
        reader = office_reader(parser_profile)
        if not reader:
            return False
        if self.profile.startswith(HOSTED_PROFILE):
            return parser_profile == f'{self.profile}:office-v1:{reader}'
        return parser_profile == self.profile or parser_profile.startswith(f'{self.profile}:office-v1:')

    def _build(self, db, parent):
        if not self._matches_profile(parent['parser_profile']) or not _installed(db):
            return None
        build = db.execute('SELECT build FROM passage_builds WHERE extraction_id=?',
                           (parent['extraction_id'],)).fetchone()
        return build[0] if build else None

    @staticmethod
    def _candidates(db, build):
        # Read only table annotations, not the glyphs and text of every page.
        pages = db.execute("""SELECT json_extract(geometry, ?) FROM passage_sources
                              WHERE build=? AND geometry IS NOT NULL ORDER BY locator""", (geometry_path('tables'), build))
        pdf_tables = [_table(t) for (tables,) in pages if tables for t in json.loads(tables)]
        if pdf_tables:
            return stitch(pdf_tables)
        blocks = db.execute("""SELECT json_extract(glyphs, '$.tables') FROM passage_sources
                               WHERE build=? AND geometry IS NULL ORDER BY rowid""", (build,))
        return iter([_table(t) for (tables,) in blocks if tables for t in json.loads(tables)])

    def candidates(self, document_id: str) -> tuple[TableReview, ...]:
        with self.store.transaction() as db:
            parent = self.store._current(db, document_id)
            self.store._manager(parent)
            if not (build := self._build(db, parent)):
                return ()
            reviews = tuple(TableReview(t, build, parent['policy_revision']) for t in self._candidates(db, build))
        # The read snapshot cannot see a deletion or policy change during stitching.
        if reviews:
            with self.store.transaction() as db:
                self._reviewer(db, reviews[0])
        return reviews

    def _reviewer(self, db, review):
        candidate = review.candidate
        parent = self.store._current(db, candidate.document_id, version=candidate.version,
                                     extraction_id=candidate.extraction_id)
        if not review.build or self._build(db, parent) != review.build or parent['policy_revision'] != review.revision:
            raise unavailable()
        return parent, self.store._manager(parent)

    def publish(self, review: TableReview, name: str, columns) -> Publication:
        with self.store.transaction() as db:
            self._reviewer(db, review)
            candidate = next((t for t in self._candidates(db, review.build) if t == review.candidate), None)
            if candidate is None:
                raise unavailable()
        table, schema = reviewed_schema(name, columns)
        data = BytesIO()
        pq.write_table(reviewed_table(candidate, schema), data)
        lineage = json.dumps(asdict(candidate))
        ref = f'document_{uuid4().hex}'
        with self.store.transaction(write=True) as db:
            parent, reviewer = self._reviewer(db, review)
            result = db.execute('''INSERT INTO document_tables VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                                   ON CONFLICT(version, candidate_id) DO NOTHING''', (
                ref, candidate.version, review.build, candidate.candidate_id, table,
                json.dumps(schema), lineage, data.getvalue(), reviewer,
            ))
            if not result.rowcount:
                raise DocumentError('published', 'This table is already published.')
        return Publication(ref, table, schema, candidate.document_id, candidate.version,
                           candidate.candidate_id, _fence(parent))

    def _current(self, db, ref):
        row = db.execute('''SELECT ref, name, columns, document_id, version, candidate_id, build
                            FROM document_tables JOIN versions USING (version) WHERE ref=?''', (ref,)).fetchone()
        if not row:
            raise unavailable()
        parent = self.store._current(db, row['document_id'], version=row['version'])
        if row['build'] != self._build(db, parent):
            raise unavailable()
        return parent, row

    def revision(self, ref: str, version: str) -> str:
        with self.store.transaction() as db:
            parent, _ = self._current(db, ref)
            if parent['version'] != version:
                raise unavailable()
            return _fence(parent)

    def available(self) -> tuple[Publication, ...]:
        with self.store.transaction() as db:
            items = []
            for (ref,) in db.execute('SELECT ref FROM document_tables'):
                try:
                    parent, row = self._current(db, ref)
                except DocumentError:
                    continue
                items.append(Publication(ref, row['name'], tuple(map(tuple, json.loads(row['columns']))),
                                         row['document_id'], row['version'], row['candidate_id'], _fence(parent)))
            return tuple(items)

    def read(self, publication: Publication):
        with self.store.transaction() as db:
            parent, _ = self._current(db, publication.ref)
            if _fence(parent) != publication.revision:
                raise unavailable()
            data, = db.execute('SELECT parquet FROM document_tables WHERE ref=?', (publication.ref,)).fetchone()
        return pq.ParquetFile(BytesIO(data)).read()

    def lineage(self, ref: str) -> TableCandidate:
        with self.store.transaction() as db:
            self._current(db, ref)
            data, = db.execute('SELECT lineage FROM document_tables WHERE ref=?', (ref,)).fetchone()
            return _table(json.loads(data))

    def unpublish(self, ref: str):
        with self.store.transaction(write=True) as db:
            parent, _ = self._current(db, ref)
            self.store._manager(parent)
            db.execute('DELETE FROM document_tables WHERE ref=?', (ref,))
