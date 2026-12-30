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
import threading
import time

from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4

from . import blobs
from .connectors.local import MAX_BYTES, LocalConnector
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
    SELECT c.*, d.restriction, d.title, d.external_id, d.generation, v.*
    FROM collections c JOIN documents d USING (collection_id)
    JOIN versions v ON d.current_version = v.version
    WHERE c.project = ? AND d.deleted_at IS NULL
"""
_TRASH = """
    SELECT c.*, d.restriction, d.title, d.external_id, d.generation, d.expires_at AS deadline, v.*,
           e.source, d.displaced
    FROM collections c JOIN documents d USING (collection_id)
    JOIN versions v ON v.document_id=d.document_id AND v.expires_at IS NULL
    LEFT JOIN sync_exclusions e USING (collection_id, external_id)
    WHERE c.project=? AND d.deleted_at IS NOT NULL AND d.current_version IS NULL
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
class Sharing:
    collection_id: str
    owner: str
    principal: str
    revision: int
    delegated: bool
    collection: Policy
    restriction: Policy | None


@dataclass(frozen=True, slots=True)
class Deleted:
    document_id: str
    title: str
    deadline: float
    version: str
    displaced: bool


@dataclass(frozen=True, slots=True)
class Target:
    """The policy and pointer observed before starting work, not an access grant."""

    collection_id: str
    external_id: str
    policy_revision: int
    expected: Version | None
    generation: int


class _TransactionConnection:
    """Transaction-scoped proxy that rejects operations after the transaction exits."""

    __slots__ = ('_conn', '_functions', '_has_temp')

    def __init__(self, conn: sqlite3.Connection):
        self._conn = conn
        self._has_temp = False
        self._functions: list[tuple[str, int]] = []

    def _live(self) -> sqlite3.Connection:
        conn = self._conn
        if conn is None:
            raise sqlite3.ProgrammingError('Cannot operate on a closed database.')
        return conn

    def _invalidate(self) -> None:
        self._conn = None

    def execute(self, sql: str, parameters=()):
        if 'TEMP TABLE' in sql or 'temp.' in sql:
            self._has_temp = True
        return self._live().execute(sql, parameters)

    def executemany(self, sql: str, seq_of_parameters):
        return self._live().executemany(sql, seq_of_parameters)

    def executescript(self, sql_script: str):
        self._has_temp = True
        return self._live().executescript(sql_script)

    def create_function(self, name: str, num_params: int, func, *args, **kwargs):
        self._functions.append((name, num_params))
        return self._live().create_function(name, num_params, func, *args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._live(), name)


class _ConnectionPool:
    """Thread-safe pool of configured SQLite connections shared across session clones."""

    def __init__(self, database: Path, *, max_idle: int = 8):
        self._database = database
        self._max_idle = max_idle
        self._lock = threading.Lock()
        self._idle: list[sqlite3.Connection] = []

    def acquire(self) -> sqlite3.Connection:
        with self._lock:
            if self._idle:
                return self._idle.pop()
        db = sqlite3.connect(self._database, isolation_level=None, check_same_thread=False)
        try:
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA foreign_keys = ON')
            # Overwrite deleted text and evidence rather than leaving it in free pages.
            db.execute('PRAGMA secure_delete = ON')
            db.execute('PRAGMA synchronous = FULL')
            db.execute('PRAGMA temp_store = MEMORY')
        except BaseException:
            db.close()
            raise
        return db

    def release(
        self, db: sqlite3.Connection, *, broken: bool = False, has_temp: bool = False,
        functions: list[tuple[str, int]] = (),
    ) -> None:
        if broken:
            with suppress(sqlite3.Error):
                db.close()
            return
        try:
            if db.in_transaction:
                db.rollback()
            if has_temp:
                rows = db.execute("SELECT name FROM sqlite_temp_master WHERE type='table'").fetchall()
                for (name,) in rows:
                    db.execute(f'DROP TABLE IF EXISTS temp."{name.replace(chr(34), chr(34) * 2)}"')
            for name, num_params in functions:
                db.create_function(name, num_params, None)
        except sqlite3.Error:
            with suppress(sqlite3.Error):
                db.close()
            return
        with self._lock:
            if len(self._idle) < self._max_idle:
                self._idle.append(db)
                return
        with suppress(sqlite3.Error):
            db.close()

    def close(self) -> None:
        with self._lock:
            conns = self._idle[:]
            self._idle.clear()
        for db in conns:
            with suppress(sqlite3.Error):
                db.close()

    def __del__(self):
        self.close()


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
        self._local_sources: dict[str, LocalConnector] = {}
        directory = blobs.project_directory(Path(root), project, static_roots)
        self._directory = directory / 'blobs'
        self._database = directory / 'documents.sqlite3'
        self._pool = _ConnectionPool(self._database)
        with self.transaction() as db:
            initialized = (
                db.execute('PRAGMA user_version').fetchone()[0] == 1 and
                db.execute('PRAGMA journal_mode').fetchone()[0] == 'wal' and
                db.execute("SELECT 1 FROM sqlite_master WHERE name='jobs'").fetchone() and
                {'content_digest', 'validator'} <= {r['name'] for r in db.execute('PRAGMA table_info(sync_exclusions)')}
            )
        created_fresh = False
        if not initialized:
            created_fresh = self._initialize(directory)
        if not (created_fresh and not any(self._directory.iterdir())):
            self.cleanup()

    def close(self) -> None:
        """Close idle pooled SQLite connections."""
        self._pool.close()

    def with_access(self, access: Authorize) -> 'SQLiteStore':
        """Bind a live session callback without reopening or sweeping the project."""
        session = copy(self)
        session._access = access
        return session

    def _initialize(self, directory: Path) -> bool:
        with blobs.initializing(directory), self.transaction(write=True, initialize=True) as db:
            version = db.execute('PRAGMA user_version').fetchone()[0]
            created_fresh = version == 0
            if version == 0:
                for statement in _SCHEMA:
                    db.execute(statement)
                db.execute('PRAGMA user_version = 1')
            elif version != 1:
                raise DocumentError('schema', 'Unsupported document database version.')
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='jobs'").fetchone():
                for statement in _JOB_SCHEMA:
                    db.execute(statement)
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='sync_exclusions'").fetchone():
                db.execute('ALTER TABLE collections ADD COLUMN delegated INTEGER NOT NULL DEFAULT 0')
                # Exclusions outlive even a hard purge. Provider suspensions retain a pointer
                # and must remain eligible for automatic recovery by the connector.
                db.execute('''CREATE TABLE sync_exclusions (
                    collection_id TEXT REFERENCES collections, external_id TEXT, source TEXT NOT NULL,
                    PRIMARY KEY(collection_id, external_id))''')
                if db.execute("SELECT 1 FROM sqlite_master WHERE name='sync_jobs'").fetchone():
                    db.execute('''INSERT INTO sync_exclusions SELECT collection_id, external_id, source
                                  FROM documents JOIN sync_jobs USING (collection_id)
                                  WHERE deleted_at IS NOT NULL AND current_version IS NULL''')
                    db.execute('''DELETE FROM sync_work WHERE (collection_id, external_id) IN
                                  (SELECT collection_id, external_id FROM sync_exclusions)''')
            if not db.execute("SELECT 1 FROM pragma_table_info('documents') WHERE name='displaced'").fetchone():
                db.execute('ALTER TABLE documents ADD COLUMN displaced INTEGER NOT NULL DEFAULT 0')
            exclusions = {r['name'] for r in db.execute('PRAGMA table_info(sync_exclusions)')}
            if 'validator' not in exclusions:
                db.execute('ALTER TABLE sync_exclusions ADD COLUMN validator TEXT')
            if 'content_digest' not in exclusions:
                # The indexed copy may predate removal. Use the first live scan for older exclusions.
                db.execute('ALTER TABLE sync_exclusions ADD COLUMN content_digest TEXT')
                columns = {r['name'] for r in db.execute('PRAGMA table_info(sync_manifest)')}
                if columns and 'content_digest' not in columns:
                    db.execute('ALTER TABLE sync_manifest ADD COLUMN content_digest TEXT')
            return created_fresh

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        db = self._pool.acquire()
        proxy = _TransactionConnection(db)
        broken = False
        try:
            yield proxy
        except sqlite3.Error:
            broken = True
            raise
        finally:
            has_temp = proxy._has_temp
            functions = proxy._functions
            proxy._invalidate()
            self._pool.release(db, broken=broken, has_temp=has_temp, functions=functions)

    @contextmanager
    def transaction(self, *, write: bool = False, initialize: bool = False) -> Iterator[sqlite3.Connection]:
        """Internal transaction for trusted workers and indexes, never a client API."""
        db = self._pool.acquire()
        proxy = _TransactionConnection(db)
        broken = False
        try:
            if initialize and db.execute('PRAGMA journal_mode = WAL').fetchone()[0] != 'wal':
                raise DocumentError('storage', 'Document storage requires SQLite WAL.')
            db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
            try:
                yield proxy
            except BaseException:
                if db.in_transaction:
                    db.rollback()
                raise
            else:
                if db.in_transaction:
                    db.commit()
        except sqlite3.Error:
            broken = True
            raise
        finally:
            has_temp = proxy._has_temp
            functions = proxy._functions
            proxy._invalidate()
            self._pool.release(db, broken=broken, has_temp=has_temp, functions=functions)

    def create_collection(self, policy: Policy | None = None, *, delegated: bool = False) -> str:
        with self.transaction(write=True) as db:
            return self._create_collection(db, policy, delegated=delegated)

    def _create_collection(self, db, policy, *, delegated=False):
        if policy is None:
            policy = Policy()
        if type(delegated) is not bool or (delegated and policy.readers):
            raise unavailable()
        collection_id = uuid4().hex
        access = self._access(self.project, None, None)
        if not access or not access.identified or access.write is not True:
            raise unavailable()
        db.execute(
            'INSERT INTO collections(collection_id, project, owner, policy, delegated) VALUES (?, ?, ?, ?, ?)',
            (collection_id, self.project, access.principal, _encode(policy), delegated),
        )
        return collection_id

    def _allowed(self, row, *, write=False, assistant=False) -> bool:
        access = self._access(self.project, row['collection_id'], row['document_id'])
        return self._permits(row, access, write=write, assistant=assistant)

    @staticmethod
    def _permits(row, access, *, write=False, assistant=False):
        if row['delegated'] and (not access or access.principal != row['owner']):
            return False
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

    def check_delivery(self, hits) -> None:
        """Recheck all ranked hits in a fresh snapshot before delivering their text."""
        expected = {(hit.document_id, hit.extraction_id) for hit in hits}
        if not expected:
            return
        with self.transaction() as db:
            rows = db.execute(_CURRENT + ' AND d.document_id IN (SELECT value FROM json_each(?))',
                              (self.project, json.dumps([key for key, _ in expected])))
            if {(r['document_id'], r['extraction_id']) for r in rows if self._allowed(r, assistant=True)} != expected:
                raise unavailable()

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
        if db.execute('SELECT 1 FROM sync_exclusions WHERE collection_id=? AND external_id=?',
                      (collection_id, external_id)).fetchone():
            raise unavailable()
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

    def _manager(self, row, *, admin=False):
        if not row:
            raise unavailable()
        access = self._access(self.project, row['collection_id'], row['document_id'])
        if not self._permits(row, access):
            raise unavailable()
        if access.admin is not True and (admin or access.principal != row['owner'] or access.write is not True):
            raise unavailable()
        return access.principal

    def _sharing(self, db, collection_id, document_id=None):
        row = db.execute('SELECT *, NULL AS document_id, NULL AS restriction FROM collections '
                         'WHERE project=? AND collection_id=?', (self.project, collection_id)).fetchone()
        principal = self._manager(row)
        if document_id is not None:
            row = self._current(db, document_id)
            if row['collection_id'] != collection_id or self._manager(row) != principal:
                raise unavailable()
        return Sharing(collection_id, row['owner'], principal, row['policy_revision'], bool(row['delegated']),
                       _decode(row['policy']), _decode(row['restriction']) if row['restriction'] else None)

    def sharing(self, collection_id: str, document_id: str | None = None) -> Sharing:
        with self.transaction() as db:
            return self._sharing(db, collection_id, document_id)

    @staticmethod
    def _invalidate(db, collection):
        # Fence the old lease. The revision mismatch forces fresh discovery on
        # the next tick, even for manual scans or a recently synced folder.
        db.execute('UPDATE collections SET policy_revision=policy_revision+1 WHERE collection_id=?', (collection,))
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='sync_jobs'").fetchone():
            db.execute("UPDATE sync_jobs SET state='discovering', token=NULL, expires=NULL, retry_at=NULL, finished=NULL "
                       "WHERE collection_id=? AND state IN ('discovering','indexing')", (collection,))

    def set_policy(
        self, collection_id: str, policy: Policy | None, *, document_id: str | None = None, revision: int | None = None,
    ) -> None:
        """Document rules intersect the parent. None resumes inheritance for a document."""
        if policy is None and document_id is None:
            raise ValueError('A collection needs a policy.')
        with self.transaction(write=True) as db:
            current = self._sharing(db, collection_id, document_id)
            encoded = None if policy is None else _encode(policy)
            if revision is not None and revision != current.revision:
                raise DocumentError('changed', 'Access has changed. Reopen the editor.')
            if policy and current.delegated and policy.readers:
                raise unavailable()
            if policy and current.principal != current.owner and current.principal not in policy.readers:
                raise DocumentError('lockout', 'This change would remove your access.')
            if document_id is not None:
                db.execute('UPDATE documents SET restriction=? WHERE document_id=?', (encoded, document_id))
            else:
                db.execute('UPDATE collections SET policy=? WHERE collection_id=?', (encoded, collection_id))
            self._invalidate(db, collection_id)

    @staticmethod
    def _sync_source(db, row):
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='sync_jobs'").fetchone():
            return db.execute('''SELECT source, content_digest FROM sync_jobs LEFT JOIN sync_manifest
                                 ON document_id=? AND publication=? WHERE collection_id=?''',
                              (row['document_id'], row['version'], row['collection_id'])).fetchone()
        return None

    def _local_source(self, collection):
        return self._local_sources.get(collection)

    def _source_fingerprint(self, collection, source, external_id):
        try:
            folder = self._local_source(collection)
            if folder and folder.source_id == source:
                return folder.content_fingerprint(external_id, self._max_bytes)
        except (OSError, DocumentError):  # Allow removal but not recovery.
            return None, None
        return None, None

    def _check_removal(self, db, row):
        self._sharing(db, row['collection_id'], row['document_id'])

    def delete(self, document_id: str, *, version: str | None = None) -> str:
        """Tombstone now. Expiry never extends a superseded version's lifetime."""
        from .index import cleanup_index

        with self.transaction() as db:
            row = self._current(db, document_id, version=version)
            collection = row['collection_id']
            self._check_removal(db, row)
            connected = self._sync_source(db, row)
        if connected:
            source, digest = connected
            validator = None
            if source.startswith('local:'):
                live, validator = self._source_fingerprint(collection, source, row['external_id'])
                digest = f'sha256:{live}' if live else None
        with self.transaction(write=True) as db:
            current = self._current(db, document_id, version=row['version'])
            self._check_removal(db, current)
            if self._sync_source(db, current) != connected:
                raise unavailable()
            now = time.time()
            db.execute('''UPDATE documents SET current_version=NULL, deleted_at=?, expires_at=?, generation=generation+1
                          WHERE document_id=?''', (now, now + self._retention, document_id))
            self._invalidate(db, collection)
            if connected:
                db.execute('''INSERT INTO sync_exclusions(collection_id, external_id, source, content_digest, validator)
                              VALUES (?, ?, ?, ?, ?)''', (collection, row['external_id'], source, digest, validator))
                db.execute('DELETE FROM sync_work WHERE collection_id=? AND external_id=?',
                           (collection, row['external_id']))
            db.execute("UPDATE jobs SET title='', digest='' WHERE collection_id=? AND external_id=?",
                       (collection, row['external_id']))
            cleanup_index(db, now)
        if not self._retention:
            self.cleanup()
        return collection

    def _recoverable(self, row):
        principal = self._manager(row, admin=True)
        parent = self._access(self.project, row['collection_id'], None)
        if not parent or parent.admin is not True or parent.principal != principal:
            raise unavailable()

    @contextmanager
    def _recovery_transaction(self, *, write=False):
        with self.transaction(write=write) as db:
            yield db, self._recoverable

    def trash(self) -> tuple[Deleted, ...]:
        with self._recovery_transaction() as (db, check):
            rows = db.execute(_TRASH + ' AND d.expires_at>? ORDER BY d.deleted_at DESC, d.document_id', (self.project, time.time()))
            items = []
            for row in rows:
                try:
                    check(row)
                except DocumentError:
                    continue
                items.append(Deleted(row['document_id'], row['title'], row['deadline'], row['version'], bool(row['displaced'])))
            return tuple(items)

    def _deleted(self, db, check, document_id, version):
        row = db.execute(_TRASH + ' AND d.document_id=?', (self.project, document_id)).fetchone()
        if not row or (version is not None and version != row['version']):
            raise unavailable()
        check(row)
        return row

    def restore(self, document_id: str, *, version: str | None = None) -> Version:
        """Restore privately with new evidence IDs, never reactivating old links or indexes."""
        with self._recovery_transaction() as (db, check):
            row = self._deleted(db, check, document_id, version)
        if row['displaced'] or row['deadline'] <= time.time() or row['size'] > self._max_bytes:
            raise unavailable()
        self._read_blob(row)
        if row['source'] is not None:
            live, _ = self._source_fingerprint(row['collection_id'], row['source'], row['external_id'])
            if live != row['digest']:
                raise unavailable()
        with self._recovery_transaction(write=True) as (db, check):
            if self._deleted(db, check, document_id, row['version']) != row or row['deadline'] <= time.time():
                raise unavailable()
            collection = row['collection_id']
            result = Version(document_id, uuid4().hex, uuid4().hex, row['parser_profile'])
            db.execute('''INSERT INTO versions(version, document_id, extraction_id, parser_profile, blob_key, digest, size)
                          VALUES (?,?,?,?,?,?,?)''', (result.version, document_id, result.extraction_id,
                          result.parser_profile, row['blob_key'], row['digest'], row['size']))
            db.execute('''UPDATE documents SET current_version=?, restriction=?, generation=generation+1,
                          deleted_at=NULL, expires_at=NULL WHERE document_id=?''',
                       (result.version, _encode(Policy()), document_id))
            db.execute('DELETE FROM versions WHERE version=?', (row['version'],))
            if row['source'] is not None:
                db.execute('DELETE FROM sync_exclusions WHERE collection_id=? AND external_id=?',
                           (collection, row['external_id']))
                db.execute('UPDATE sync_manifest SET publication=? WHERE document_id=?', (result.version, document_id))
            self._invalidate(db, collection)
            return result

    def _can_purge(self):
        access = self._access(self.project, None, None)
        return access and access.identified and access.admin is True

    def purge(self, document_id: str, *, version: str | None = None) -> None:
        with self._recovery_transaction(write=True) as (db, check):
            if not self._can_purge():
                raise unavailable()
            if db.execute('SELECT 1 FROM documents WHERE document_id=?', (document_id,)).fetchone():
                self._deleted(db, check, document_id, version)
                db.execute('DELETE FROM documents WHERE document_id=?', (document_id,))
        self.cleanup()

    def cleanup(self) -> int:
        """Return the number of expired documents. Commit before unlinking unreachable files."""
        # Index retrieval subclasses DocumentLibrary, which imports this store through worker jobs.
        from .index import cleanup_index

        now = time.time()
        with self.transaction(write=True) as db:
            expired = db.execute('DELETE FROM documents WHERE expires_at <= ?', (now,)).rowcount
            db.execute('DELETE FROM versions WHERE expires_at <= ?', (now,))
            cleanup_index(db, now)
        if any(self._directory.iterdir()):
            with self._connection() as db:
                live = {r[0] for r in db.execute(
                    'SELECT blob_key FROM versions UNION ALL SELECT blob_key FROM jobs WHERE blob_key IS NOT NULL'
                )}

                def referenced(key):
                    return db.execute(
                        'SELECT 1 FROM versions WHERE blob_key = ? UNION ALL SELECT 1 FROM jobs WHERE blob_key = ? LIMIT 1',
                        (key, key),
                    ).fetchone() is not None

                blobs.sweep(self._directory, live, referenced)
        return expired
