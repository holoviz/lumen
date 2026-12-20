"""One SQLite WAL database per project, shared by local sessions and workers.

Use a trusted, operator-owned local state root, never a network mount. Pass all
static roots served by the host. Open the store once per project, then use
``with_access`` for each verified session. For trusted offline use, supply an
explicit local identity. The access callback must be fast and work on worker
threads. A missing grant always denies access.

Capture ``prepare`` before fetching a provider item. Pass that same target to
``publish`` on retry, not a fresh target for old bytes. The external ID is a
stable provider key or a fresh upload ID, never the display name. Only publish
completed, trusted results. A validator can reject the staged input before the
pointer changes. Schedule ``cleanup`` periodically as well as on startup.
"""

import hashlib
import json
import sqlite3
import time

from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4

from . import blobs
from .connectors.local import MAX_BYTES
from .models import (
    Document, DocumentError, Snapshot, Version, strip_hidden,
)
from .policy import Authorize, Policy, unavailable

_SCHEMA = (
    """CREATE TABLE collections (
        collection_id TEXT PRIMARY KEY, project TEXT NOT NULL, owner TEXT NOT NULL,
        policy TEXT NOT NULL, policy_revision INTEGER NOT NULL DEFAULT 1
    )""",
    """CREATE TABLE documents (
        document_id TEXT PRIMARY KEY, collection_id TEXT NOT NULL REFERENCES collections,
        external_id TEXT NOT NULL, title TEXT NOT NULL, restriction TEXT,
        current_version TEXT, generation INTEGER NOT NULL DEFAULT 0, deleted_at REAL, expires_at REAL,
        UNIQUE (collection_id, external_id),
        FOREIGN KEY (document_id, current_version) REFERENCES versions(document_id, version)
    )""",
    """CREATE TABLE versions (
        version TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents ON DELETE CASCADE,
        extraction_id TEXT NOT NULL UNIQUE, parser_profile TEXT NOT NULL,
        blob_key TEXT NOT NULL, digest TEXT NOT NULL, size INTEGER NOT NULL,
        expires_at REAL, UNIQUE (document_id, version)
    )""",
    'CREATE INDEX version_blobs ON versions(blob_key)',
    'CREATE INDEX document_content ON versions(document_id, digest)',
)
# Additive to schema 1. A job owns its input until the same transaction either
# transfers the blob to a version or drops the reference.
_JOB_SCHEMA = (
    """CREATE TABLE jobs (
        id TEXT PRIMARY KEY, collection_id TEXT NOT NULL REFERENCES collections,
        external_id TEXT NOT NULL, expected TEXT, generation INTEGER NOT NULL,
        policy_revision INTEGER NOT NULL, stage TEXT NOT NULL, profile TEXT NOT NULL,
        title TEXT NOT NULL, trusted INTEGER NOT NULL, blob_key TEXT, digest TEXT NOT NULL,
        size INTEGER NOT NULL, priority INTEGER NOT NULL, state TEXT NOT NULL,
        attempt INTEGER NOT NULL DEFAULT 0, token TEXT, expires REAL, error TEXT,
        ready REAL NOT NULL, turn INTEGER NOT NULL DEFAULT 0,
        completed INTEGER NOT NULL DEFAULT 0, total INTEGER NOT NULL DEFAULT 0
    )""",
    """CREATE UNIQUE INDEX active_job ON jobs(collection_id, external_id, stage, profile)
        WHERE blob_key IS NOT NULL""",
    'CREATE INDEX job_inputs ON jobs(blob_key)',
    'CREATE INDEX job_schedule ON jobs(state, ready)',
    'CREATE INDEX job_turn ON jobs(turn)',
    'CREATE INDEX collection_turn ON jobs(collection_id, turn)',
    """CREATE TRIGGER revoke_jobs AFTER UPDATE OF policy_revision ON collections BEGIN
        UPDATE jobs SET state='cancelled', error='unavailable', token=NULL, expires=NULL, blob_key=NULL
        WHERE collection_id=NEW.collection_id AND blob_key IS NOT NULL;
    END""",
)
_CURRENT = """
    SELECT c.*, d.restriction, d.title, d.generation, v.*
    FROM collections c JOIN documents d USING (collection_id)
    JOIN versions v ON d.current_version = v.version
    WHERE c.project = ? AND d.deleted_at IS NULL
"""


def _encode(policy: Policy) -> str:
    if not isinstance(policy, Policy):
        raise TypeError('Expected a Policy instance.')
    return json.dumps({'readers': sorted(policy.readers), 'assistant': policy.assistant})


def _decode(value: str) -> Policy:
    data = json.loads(value)
    return Policy(frozenset(data['readers']), data['assistant'])


def _version(row: sqlite3.Row) -> Version:
    return Version(row['document_id'], row['version'], row['extraction_id'], row['parser_profile'])


@dataclass(frozen=True, slots=True)
class Target:
    """The policy and pointer observed before starting work, not an access grant."""

    collection_id: str
    external_id: str
    policy_revision: int
    expected: Version | None
    generation: int


class SQLiteStore:
    """Synchronous repository. Use DocumentLibrary for async assistant reads."""

    def __init__(
        self, root: Path, project: str, access: Authorize, *, static_roots: tuple[Path, ...] = (),
        max_bytes: int = MAX_BYTES, retention_days: int = 30,
    ):
        if type(max_bytes) is not int or max_bytes <= 0 or type(retention_days) is not int or retention_days < 0:
            raise ValueError('Specify a positive byte limit and nonnegative retention.')
        self.project = project
        self._access = access
        self._max_bytes = max_bytes
        self._retention = retention_days * 86400
        directory = blobs.project_directory(Path(root), project, static_roots)
        self._directory = directory / 'blobs'
        self._database = directory / 'documents.sqlite3'
        with self.transaction() as db:
            initialized = (
                db.execute('PRAGMA user_version').fetchone()[0] == 1 and
                db.execute('PRAGMA journal_mode').fetchone()[0] == 'wal' and
                db.execute("SELECT 1 FROM sqlite_master WHERE name='jobs'").fetchone() is not None
            )
        if not initialized:
            self._initialize(directory)
        self.cleanup()

    def with_access(self, access: Authorize) -> 'SQLiteStore':
        """Bind a live session callback without reopening or sweeping the project."""
        session = copy(self)
        session._access = access
        return session

    def _initialize(self, directory: Path) -> None:
        with blobs.initializing(directory), self.transaction(write=True, initialize=True) as db:
            version = db.execute('PRAGMA user_version').fetchone()[0]
            if version == 0:
                for statement in _SCHEMA:
                    db.execute(statement)
                db.execute('PRAGMA user_version = 1')
            elif version != 1:
                raise DocumentError('schema', 'Unsupported document database version.')
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='jobs'").fetchone():
                for statement in _JOB_SCHEMA:
                    db.execute(statement)

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self._database, isolation_level=None)) as db:
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA foreign_keys = ON')
            # Overwrite deleted text and evidence rather than leaving it in free pages.
            db.execute('PRAGMA secure_delete = ON')
            db.execute('PRAGMA synchronous = FULL')
            yield db

    @contextmanager
    def transaction(self, *, write: bool = False, initialize: bool = False) -> Iterator[sqlite3.Connection]:
        """Internal transaction for trusted workers and indexes, never a client API."""
        with self._connection() as db:
            if initialize and db.execute('PRAGMA journal_mode = WAL').fetchone()[0] != 'wal':
                raise DocumentError('storage', 'Document storage requires SQLite WAL.')
            with db:
                db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
                yield db

    def create_collection(self, policy: Policy | None = None) -> str:
        if policy is None:
            policy = Policy()
        collection_id = uuid4().hex
        with self.transaction(write=True) as db:
            access = self._access(self.project, None, None)
            if not access or not access.identified or access.write is not True:
                raise unavailable()
            db.execute(
                'INSERT INTO collections(collection_id, project, owner, policy) VALUES (?, ?, ?, ?)',
                (collection_id, self.project, access.principal, _encode(policy)),
            )
        return collection_id

    def _allowed(self, row, *, write=False, assistant=False) -> bool:
        access = self._access(self.project, row['collection_id'], row['document_id'])
        return _decode(row['policy']).allows(
            access, row['owner'], write=write, assistant=assistant,
            restriction=_decode(row['restriction']) if row['restriction'] else None,
        )

    def _collection(self, db, collection_id):
        row = db.execute(
            'SELECT *, NULL AS document_id, NULL AS restriction FROM collections '
            'WHERE project = ? AND collection_id = ?', (self.project, collection_id),
        ).fetchone()
        if not row or not self._allowed(row, write=True):
            raise unavailable()
        return row

    def _current(self, db, document_id, *, version=None, extraction_id=None, assistant=False, write=False):
        row = db.execute(_CURRENT + ' AND d.document_id = ?', (self.project, document_id)).fetchone()
        if (
            row is None or (version is not None and version != row['version']) or
            (extraction_id is not None and extraction_id != row['extraction_id']) or
            not self._allowed(row, assistant=assistant, write=write)
        ):
            raise unavailable()
        return row

    def _search_scope(self, db, documents: tuple[str, ...] | None) -> None:
        """Materialize allowed current extractions only for this connection and read snapshot."""
        if isinstance(documents, (str, bytes)):
            raise TypeError('Pass documents as a collection of document IDs.')
        requested = None if documents is None else set(documents)
        db.execute('CREATE TEMP TABLE scope (extraction_id TEXT PRIMARY KEY, document_id TEXT, version TEXT)')
        rows = db.execute(_CURRENT, (self.project,))
        db.executemany(
            'INSERT INTO scope VALUES (?, ?, ?)',
            ((row['extraction_id'], row['document_id'], row['version']) for row in rows
             if (requested is None or row['document_id'] in requested) and self._allowed(row, assistant=True)),
        )

    def list(self, *, assistant: bool = False) -> tuple[Document, ...]:
        with self.transaction() as db:
            rows = db.execute(_CURRENT + ' ORDER BY d.title, d.document_id', (self.project,))
            return tuple(
                Document(row['document_id'], row['title'], row['size'])
                for row in rows if self._allowed(row, assistant=assistant)
            )

    def resolve(
        self, document_id: str, *, version: str | None = None, extraction_id: str | None = None,
        assistant: bool = False,
    ) -> Version:
        """Resolve only the current extraction, including when checking a saved anchor."""
        with self.transaction() as db:
            return _version(self._current(
                db, document_id, version=version, extraction_id=extraction_id, assistant=assistant,
            ))

    def snapshot(
        self, document_id: str, *, version: str | None = None, extraction_id: str | None = None,
        assistant: bool = False,
    ) -> Snapshot:
        with self.transaction() as db:
            row = self._current(db, document_id, version=version, extraction_id=extraction_id, assistant=assistant)
        if row['size'] > self._max_bytes:
            raise DocumentError('limit', 'Document exceeds the configured byte limit.')
        data = self._read_blob(row)
        current = self.resolve(document_id, version=row['version'], assistant=assistant)
        return Snapshot(current, data)

    def _read_blob(self, row) -> bytes:
        try:
            with (self._directory / row['blob_key']).open('rb') as stream:
                data = stream.read(row['size'] + 1)
        except FileNotFoundError:
            raise unavailable() from None
        if len(data) != row['size'] or hashlib.sha256(data).hexdigest() != row['digest']:
            raise unavailable()
        return data

    def _item(self, db, collection_id, external_id):
        row = db.execute(
            'SELECT document_id FROM documents WHERE collection_id = ? AND external_id = ?',
            (collection_id, external_id),
        ).fetchone()
        return self._current(db, row[0], write=True) if row else None

    def prepare(self, collection_id: str, external_id: str) -> Target:
        if not isinstance(external_id, str) or not external_id.strip():
            raise ValueError('A stable external ID is required.')
        with self.transaction() as db:
            return self._prepare(db, collection_id, external_id)

    def _prepare(self, db, collection_id, external_id):
        collection = self._collection(db, collection_id)
        current = self._item(db, collection_id, external_id)
        return Target(
            collection_id, external_id, collection['policy_revision'],
            _version(current) if current else None, current['generation'] if current else 0,
        )

    def publish(
        self, target: Target, source: BinaryIO, *, title: str, parser_profile: str,
        validate: Callable[[BinaryIO], None] | None = None,
    ) -> Version:
        """Stage and validate outside the writer transaction. Exceptions abort publication."""
        with self._staging(target, source, title, parser_profile) as staged:
            if validate is not None:
                with staged.path.open('rb') as stream:
                    validate(stream)
            with self.transaction(write=True) as db:
                return self._publish(db, target, staged, title, parser_profile)

    @contextmanager
    def _staging(self, target, source, title, parser_profile):
        if isinstance(title, str):
            title = strip_hidden(title)
        if not isinstance(title, str) or not title.strip():
            raise ValueError('A document title is required.')
        if not isinstance(parser_profile, str) or not parser_profile.strip():
            raise ValueError('A parser profile is required.')
        if self.prepare(target.collection_id, target.external_id).policy_revision != target.policy_revision:
            raise unavailable()
        with blobs.stage(self._directory, source, self._max_bytes) as staged:
            yield staged
        if not self._retention:
            self.cleanup()

    def _candidate(self, target, staged, profile) -> Version:
        """Assign evidence IDs before extraction. A retry may already be current."""
        with self.transaction() as db:
            current = self._item(db, target.collection_id, target.external_id)
            if current and current['digest'] == staged.digest and current['parser_profile'] == profile:
                return _version(current)
            document_id = current['document_id'] if current else uuid4().hex
            return Version(document_id, uuid4().hex, uuid4().hex, profile)

    def _publish(
        self, db, target, staged, title, profile, *, installed_key=None, candidate: Version | None = None,
    ):
        title = strip_hidden(title)
        if not title.strip():
            raise ValueError('A document title is required.')
        collection = self._collection(db, target.collection_id)
        if target.policy_revision != collection['policy_revision']:
            raise unavailable()
        current = self._item(db, target.collection_id, target.external_id)
        unchanged = current and current['digest'] == staged.digest and current['parser_profile'] == profile
        if unchanged and current['title'] == title:
            return _version(current)
        if (
            target.expected != (_version(current) if current else None) or
            target.generation != (current['generation'] if current else 0)
        ):
            raise DocumentError('changed', 'Another update has already been published.')
        if unchanged:
            db.execute(
                'UPDATE documents SET title = ?, generation = generation + 1 WHERE document_id = ?',
                (title, current['document_id']),
            )
            return _version(current)

        if current:
            document_id = current['document_id']
            db.execute(
                'UPDATE versions SET expires_at = ? WHERE version = ?',
                (time.time() + self._retention, current['version']),
            )
        else:
            document_id = candidate.document_id if candidate else uuid4().hex
            access = self._access(self.project, target.collection_id, document_id)
            if not _decode(collection['policy']).allows(access, collection['owner'], write=True):
                raise unavailable()
            db.execute(
                'INSERT INTO documents(document_id, collection_id, external_id, title) VALUES (?, ?, ?, ?)',
                (document_id, target.collection_id, target.external_id, title),
            )

        # A document is the smallest policy domain: overrides can diverge even within a collection.
        match = db.execute(
            'SELECT blob_key FROM versions WHERE document_id = ? AND digest = ? LIMIT 1',
            (document_id, staged.digest),
        ).fetchone()
        key = match[0] if match else installed_key or staged.install()
        result = candidate or Version(document_id, uuid4().hex, uuid4().hex, profile)
        db.execute(
            'INSERT INTO versions(version, document_id, extraction_id, parser_profile, blob_key, digest, size) '
            'VALUES (?, ?, ?, ?, ?, ?, ?)',
            (result.version, document_id, result.extraction_id, profile, key, staged.digest, staged.size),
        )
        db.execute(
            'UPDATE documents SET current_version = ?, title = ?, generation = generation + 1 WHERE document_id = ?',
            (result.version, title, document_id),
        )
        if current:
            # The replaced version's text stops being searchable now, as on delete().
            from .index import cleanup_index
            cleanup_index(db, time.time())
        return result

    def set_policy(self, collection_id: str, policy: Policy, *, document_id: str | None = None) -> None:
        """Document grants can only narrow collection grants. Invalidate outstanding work."""
        with self.transaction(write=True) as db:
            self._collection(db, collection_id)
            if document_id is not None:
                row = self._current(db, document_id, write=True)
                if row['collection_id'] != collection_id:
                    raise unavailable()
                db.execute('UPDATE documents SET restriction = ? WHERE document_id = ?', (_encode(policy), document_id))
            else:
                db.execute('UPDATE collections SET policy = ? WHERE collection_id = ?', (_encode(policy), collection_id))
            db.execute(
                'UPDATE collections SET policy_revision = policy_revision + 1 WHERE collection_id = ?', (collection_id,),
            )

    def delete(self, document_id: str) -> None:
        """Tombstone now. Expiry never extends a superseded version's lifetime."""
        with self.transaction(write=True) as db:
            row = self._current(db, document_id, write=True)
            now = time.time()
            db.execute(
                'UPDATE documents SET current_version = NULL, deleted_at = ?, expires_at = ? WHERE document_id = ?',
                (now, now + self._retention, document_id),
            )
            db.execute(
                'UPDATE collections SET policy_revision = policy_revision + 1 WHERE collection_id = ?',
                (row['collection_id'],),
            )
            # Remove searchable text now. Retention only keeps the blob until it expires.
            from .index import cleanup_index
            cleanup_index(db, now)
        if not self._retention:
            self.cleanup()

    def cleanup(self) -> None:
        """Commit expiry before unlinking, so a crash can leave only unreachable files."""
        # Index retrieval subclasses DocumentLibrary, which imports this store through worker jobs.
        from .index import cleanup_index

        now = time.time()
        with self.transaction(write=True) as db:
            db.execute('DELETE FROM documents WHERE expires_at <= ?', (now,))
            db.execute('DELETE FROM versions WHERE expires_at <= ?', (now,))
            cleanup_index(db, now)
        with self._connection() as db:
            def referenced(key):
                return db.execute(
                    'SELECT 1 FROM versions WHERE blob_key = ? UNION ALL SELECT 1 FROM jobs WHERE blob_key = ? LIMIT 1',
                    (key, key),
                ).fetchone() is not None

            blobs.sweep(self._directory, referenced)
