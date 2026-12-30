"""One leased, resumable discovery and indexing job per dedicated collection.

A listing cursor and its work commit together. The job consumes one file at a
time, outside the writer transaction. Only the activation transaction marks
it ready. Run synchronous controls on a worker thread.
"""

import asyncio
import hashlib
import json
import math
import os
import sqlite3
import time

from contextlib import aclosing, contextmanager
from dataclasses import asdict, replace
from functools import partial
from importlib.metadata import PackageNotFoundError, version as package_version
from io import BytesIO
from threading import Lock
from uuid import uuid4

from . import blobs, worker
from .connectors.base import (
    ConnectionDenied, Listing, RemoteItem, StorageConnector,
)
from .connectors.local import LocalConnector
from .extractors import ocr
from .extractors.base import (
    OFFICE_MIMES, OFFICE_PACKAGES, READERS, mime_type, office_reader,
    profile_for, sections, text_reader,
)
from .index import PassageIndex, _read, ocr_count
from .isolation import PodmanLauncher
from .jobs import HOSTED_PROFILE, JobQueue, TransientError
from .library import DocumentLibrary, compatible_profile, pdf_pages
from .models import DocumentError, Version
from .policy import unavailable
from .progress import Failure, SyncProgress
from .store import Target
from .strategy import ReadPolicy

_SCHEMA = (
    '''CREATE TABLE IF NOT EXISTS sync_jobs (
        collection_id TEXT PRIMARY KEY REFERENCES collections, source TEXT, revision INTEGER, profile TEXT,
        state TEXT, cursor TEXT, confirmed INTEGER, token TEXT, expires REAL, finished REAL,
        attempt INTEGER DEFAULT 0, retry_at REAL
    )''',
    '''CREATE TABLE IF NOT EXISTS sync_cursors (
        collection_id TEXT REFERENCES sync_jobs, cursor TEXT, PRIMARY KEY(collection_id, cursor)
    )''',
    '''CREATE TABLE IF NOT EXISTS sync_work (
        collection_id TEXT REFERENCES sync_jobs, external_id TEXT, item TEXT, size INTEGER,
        state TEXT DEFAULT 'queued', priority INTEGER DEFAULT 0, extraction_id TEXT,
        PRIMARY KEY(collection_id, external_id)
    )''',
    'CREATE INDEX IF NOT EXISTS sync_order ON sync_work(collection_id, state, priority DESC)',
    '''CREATE TABLE IF NOT EXISTS sync_manifest (
        document_id TEXT PRIMARY KEY REFERENCES documents ON DELETE CASCADE, publication TEXT,
        validator TEXT, provider_version TEXT, content_digest TEXT
    )''',
)

# Pending content checks count only once publication releases the exclusion.
VISIBLE_WORK = '''SELECT w.* FROM sync_work w LEFT JOIN sync_exclusions e USING (collection_id, external_id)
                  WHERE e.external_id IS NULL'''


def prioritize(db, collection, external_id):
    db.execute("UPDATE sync_work SET priority=1 WHERE collection_id=? AND external_id=? AND state='queued'",
               (collection, external_id))


async def _recognize_batch(parser, batch, data, language, launcher):
    slots = asyncio.Semaphore(min(4, os.cpu_count() or 1))

    async def one(page):
        async with slots:
            return await parser.call(ocr.recognize, data, page, language, launcher)

    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(one(page)) for page in batch]
    except* BaseException as errors:
        raise errors.exceptions[0] from None
    return [task.result() for task in tasks]


def _recognize(parser, pages, data, language, launcher, progress=None):
    """Recognize scanned pages a few at a time while yielding every page in order."""
    done = 0
    window = max(1, min(4, os.cpu_count() or 1))
    with asyncio.Runner() as runner:
        pending, scans = [], []

        def flush():
            nonlocal done
            if scans:
                batch = [pending[i] for i in scans]
                results = runner.run(_recognize_batch(parser, batch, data, language, launcher))
                for i, page in zip(scans, results, strict=True):
                    pending[i] = page
                    done += 1
                    if progress:
                        progress(done)
            yield from pending
            pending.clear()
            scans.clear()

        for page in pages:
            if page.status == 'needs_ocr' and done + len(scans) < ocr.MAX_PAGES:
                scans.append(len(pending))
            elif not scans:
                yield page
                continue
            pending.append(page)
            # Bound the pages held back behind a scan that waits for more scans to share its window.
            if len(scans) >= window or len(pending) >= 4 * window:
                yield from flush()
        yield from flush()


def _reindex(parser, index, document_id, version, base, language, launcher, progress):
    store = index.store
    with store.transaction() as db:
        row = store._current(db, document_id, version=version, write=True)
        if row['parser_profile'] != base:
            raise DocumentError('changed', 'Sync with the current parser before running OCR.')
        source = db.execute('''SELECT d.external_id, v.*, b.build FROM documents d JOIN versions v
                               ON d.current_version=v.version JOIN passage_builds b USING (extraction_id)
                               WHERE v.version=?''', (version,)).fetchone()
        count = ocr_count(db, source['build']) if source else 0
        if not count:
            raise unavailable()
        if count > ocr.MAX_PAGES:
            raise DocumentError('page_limit', 'Split the PDF into smaller OCR jobs.')
        target = store._prepare(db, row['collection_id'], source['external_id'])
    profile = ocr.profile(base, language)
    data = store.snapshot(document_id, version=version).data
    candidate = Version(document_id, uuid4().hex, uuid4().hex, profile)

    def check(db):
        parser.check()
        if store._prepare(db, target.collection_id, target.external_id) != target:
            raise unavailable()

    def pages():
        number = 1
        while True:
            with store.transaction() as db:
                check(db)
                page = _read(db, source, number)
            yield replace(page, version=candidate.version, extraction_id=candidate.extraction_id)
            if number == page.page_count:
                return
            number += 1

    def extract():
        found = False
        for page in _recognize(parser, pages(), data, language, launcher, progress):
            found |= bool(page.ocr_words)
            yield page
        if not found:
            raise DocumentError('ocr_empty', 'No new text recognized. Check the language or use a clearer scan.')

    with store._staging(target, BytesIO(data), row['title'], profile) as staged, index._stage(candidate, extract, check) as db:
        store._publish(db, target, staged, row['title'], profile, candidate=candidate)
        # The connector still owns these bytes. Preserve its validator and deletion fence.
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='sync_manifest'").fetchone():
            db.execute('UPDATE sync_manifest SET publication=? WHERE document_id=? AND publication=?',
                       (candidate.version, document_id, version))
            db.execute('UPDATE sync_work SET extraction_id=? WHERE extraction_id=?',
                       (candidate.extraction_id, source['extraction_id']))
        parser.check()
    return candidate


async def run_ocr(index, document_id, version, language, *, launcher=None, trusted=False, progress=None):
    """Reindex one current PDF. Progress is called on the index writer thread."""
    if (launcher is None and trusted is not True) or (launcher is not None and trusted is not False):
        raise DocumentError('containment_required', 'Use a contained launcher or explicitly trust local inputs.')
    base = launcher.profile if launcher is not None else DocumentLibrary.parser_profile()
    return await _Parser().publish(_reindex, index, document_id, version, base, language, launcher, progress)


class _Parser:
    """Forward cancellation to the parser running in the synchronous index writer's thread."""

    def __init__(self):
        self._lock = Lock()
        self._cancelled = False
        self._tasks: set[asyncio.Task] = set()

    async def call(self, operation, *args):
        task = asyncio.current_task()
        with self._lock:
            if self._cancelled:
                raise asyncio.CancelledError
            if task is not None:
                self._tasks.add(task)
        try:
            return await operation(*args)
        finally:
            with self._lock:
                if task is not None:
                    self._tasks.discard(task)

    def text(self, launcher, data, candidate):
        read = launcher.read_text if launcher is not None else worker.read_text
        payload = asyncio.run(self.call(read, data, text_reader(candidate.parser_profile)))
        return sections(payload, candidate)

    def office(self, launcher, data, candidate):
        read = launcher.read_office if launcher is not None else worker.read_office
        payload = asyncio.run(self.call(read, data, office_reader(candidate.parser_profile)))
        return sections(payload, candidate)

    async def publish(self, func, *args):
        task = asyncio.create_task(asyncio.to_thread(func, self, *args))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            self.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise

    def check(self):
        with self._lock:
            if self._cancelled:
                raise asyncio.CancelledError

    def cancel(self):
        with self._lock:
            self._cancelled = True
            for task in list(self._tasks):
                task.get_loop().call_soon_threadsafe(task.cancel)


class SyncJob:
    """Use a JobQueue bound to the owner, never a browser session.

    Call run() manually or run(interval=seconds) from a scheduler tick. A
    concurrent or early tick returns None. Cancel the asyncio task to leave
    resumable work; cancel() discards the scan on the next manual run.
    """

    def __init__(
        self, queue: JobQueue, collection: str, connector: StorageConnector, *,
        trusted=False, launcher: PodmanLauncher | None = None, policy: ReadPolicy | None = None, page_size=256,
        ocr_language: str | None = None,
    ):
        if not isinstance(connector.source_id, str) or not connector.source_id.strip():
            raise ValueError('Specify a nonblank source ID.')
        if type(page_size) is not int or not 1 <= page_size <= 1000:
            raise ValueError('Specify a page size between 1 and 1000.')
        hosted = launcher is not None and isinstance(launcher.profile, str) and launcher.profile.startswith(HOSTED_PROFILE)
        if not ((trusted is True and launcher is None) or (trusted is False and hosted)):
            raise DocumentError('containment_required', 'Use a contained launcher or explicitly trust local inputs.')
        self.queue = queue
        self.store = queue.store
        self.collection = collection
        self.connector = connector
        self.launcher = launcher
        self.policy = policy or ReadPolicy()
        self.page_size = page_size
        if launcher is not None:
            base = self._text_base = launcher.profile
        else:
            self._text_base = f"local:lxml-{package_version('lxml')}:markdown-it-{package_version('markdown-it-py')}"
            try:
                base = DocumentLibrary.parser_profile()
            except DocumentError as exc:
                if exc.code != 'missing_extra':
                    raise
                # The validator reports missing PDF extras per file, not for the whole folder.
                base = 'local:no-pdf'
        self.ocr_language = ocr_language
        self.profile = ocr.profile(base, ocr_language) if ocr_language is not None else base
        limits = launcher.limits if launcher is not None else worker.Limits()
        self.limit = min(self.store._max_bytes, limits.max_bytes)
        self.index = PassageIndex(self.store)
        self.index._require()
        with self.store.transaction(write=True) as db:
            self.store._collection(db, collection)
            for statement in _SCHEMA:
                db.execute(statement)
            if not any(r['name'] == 'failure' for r in db.execute('PRAGMA table_info(sync_work)')):
                db.execute('ALTER TABLE sync_work ADD COLUMN failure TEXT')
            db.execute('INSERT OR IGNORE INTO sync_jobs(collection_id, source, state) VALUES (?, ?, ?)',
                       (collection, connector.source_id, 'idle'))
            self._job(db)
        if isinstance(connector, LocalConnector):
            self.store._local_sources[collection] = connector

    def _job(self, db, token=None):
        collection = self.store._collection(db, self.collection)
        row = db.execute('SELECT * FROM sync_jobs WHERE collection_id=?', (self.collection,)).fetchone()
        if row['source'] != self.connector.source_id or collection['owner'] != self.queue.owner:
            raise unavailable()
        if token is not None:
            if row['token'] != token or row['state'] == 'cancelled' or row['expires'] <= self.queue.clock():
                raise DocumentError('lease_expired', 'Sync is no longer leased.')
            if row['revision'] != collection['policy_revision']:
                raise unavailable()
        return row

    @contextmanager
    def _write(self, token):
        with self.store.transaction(write=True) as db:
            self._job(db, token)
            yield db

    def _claim(self, interval, confirm):
        with self.store.transaction(write=True) as db:
            row = self._job(db)
            now = self.queue.clock()
            if row['token'] and row['expires'] > now:
                return None
            if row['retry_at'] is not None and row['retry_at'] > now:
                return None
            if row['state'].startswith('held_') or (row['state'] == 'paused' and not confirm):
                return None
            revision = self.store._collection(db, self.collection)['policy_revision']
            resume = (
                row['state'] in ('discovering', 'paused', 'indexing') and
                row['revision'] == revision and row['profile'] == self.profile
            )
            if not resume:
                if interval is not None and row['finished'] is not None and now < row['finished'] + interval:
                    return None
                db.execute('DELETE FROM sync_work WHERE collection_id=?', (self.collection,))
                db.execute('DELETE FROM sync_cursors WHERE collection_id=?', (self.collection,))
            token = uuid4().hex
            listed = row['state'] == 'indexing' or (row['state'] == 'paused' and row['cursor'] is None)
            state = 'indexing' if resume and listed else 'discovering'
            db.execute('''UPDATE sync_jobs SET token=?, expires=?, revision=?, state=?, cursor=?, confirmed=?,
                          attempt=?, profile=?, retry_at=NULL WHERE collection_id=?''', (
                token, now + self.queue.lease_seconds, revision, state, row['cursor'] if resume else None,
                confirm or (resume and row['confirmed']), row['attempt'] if resume else 0, self.profile, self.collection,
            ))
            return token

    def _release(self, token):
        with self.store.transaction(write=True) as db:
            db.execute('UPDATE sync_jobs SET token=NULL, expires=NULL WHERE collection_id=? AND token=?',
                       (self.collection, token))

    def _heartbeat(self, token):
        with self._write(token) as db:
            db.execute('UPDATE sync_jobs SET expires=? WHERE collection_id=?',
                       (self.queue.clock() + self.queue.lease_seconds, self.collection))

    def _progress(self, db):
        job = self._job(db)
        state = 'retrying' if job['retry_at'] is not None else job['state']
        row = db.execute(f'''SELECT count(*), coalesce(sum(size), 0), total(state='queued'), total(state='unchanged'),
                             total(state='ready'), total(state='failed'), max(partial)
                             FROM ({VISIBLE_WORK}) LEFT JOIN passage_builds USING (extraction_id)
                             WHERE collection_id=?''', (self.collection,)).fetchone()
        return SyncProgress(state, *map(int, row[:6]), state != 'complete' or bool(row[6]), job['retry_at'])

    def progress(self) -> SyncProgress:
        with self.store.transaction() as db:
            return self._progress(db)

    def boost(self, external_id: str):
        """Process a pending item next when the owner opens it."""
        with self.store.transaction(write=True) as db:
            self._job(db)
            prioritize(db, self.collection, external_id)

    def pause(self):
        """Fence the current lease without approving an over-cap discovery."""
        with self.store.transaction(write=True) as db:
            row = self._job(db)
            if row['state'] not in ('discovering', 'indexing'):
                raise unavailable()
            db.execute("UPDATE sync_jobs SET state='held_' || state, token=NULL, expires=NULL, retry_at=NULL "
                       "WHERE collection_id=?", (self.collection,))

    def resume(self):
        with self.store.transaction(write=True) as db:
            row = self._job(db)
            if not row['state'].startswith('held_'):
                raise unavailable()
            db.execute('UPDATE sync_jobs SET state=?, retry_at=NULL WHERE collection_id=?',
                       (row['state'].removeprefix('held_'), self.collection))

    def retry_failed(self):
        """Retry this scan's failed files, never a partial listing or a stale grant."""
        with self.store.transaction(write=True) as db:
            row = self._job(db)
            if (row['state'] != 'failed' or row['cursor'] or row['token'] or row['profile'] != self.profile or
                    row['revision'] != self.store._collection(db, self.collection)['policy_revision']):
                raise unavailable()
            if not db.execute("UPDATE sync_work SET state='queued', failure=NULL "
                              "WHERE collection_id=? AND state='failed'", (self.collection,)).rowcount:
                raise unavailable()
            db.execute("UPDATE sync_jobs SET state='indexing' WHERE collection_id=?", (self.collection,))

    def cancel(self):
        with self.store.transaction(write=True) as db:
            self._job(db)
            db.execute("UPDATE sync_jobs SET retry_at=NULL, state='cancelled', finished=? "
                       "WHERE collection_id=?", (self.queue.clock(), self.collection))

    def _checkpoint(self, token, page: Listing):
        if (len(page.items) > self.page_size or page.complete != (page.cursor is None) or page.cursor == ''):
            raise DocumentError('incomplete', 'Incomplete folder listing.')
        with self._write(token) as db:
            try:
                if page.cursor is not None:
                    db.execute('INSERT INTO sync_cursors VALUES (?, ?)', (self.collection, page.cursor))
                # Only a local snapshot pins a validator to the bytes checked at removal.
                db.executemany('''INSERT INTO sync_work(collection_id, external_id, item, size)
                                  SELECT ?1, ?2, ?3, ?4 WHERE NOT EXISTS (
                                      SELECT 1 FROM sync_exclusions
                                      WHERE collection_id=?1 AND external_id=?2 AND validator=?5)''',
                               ((self.collection, i.external_id, json.dumps(asdict(i)), i.size, i.validator)
                                for i in page.items))
            except sqlite3.IntegrityError as exc:
                raise DocumentError('incomplete', 'Repeated cursor or item.') from exc
            state = 'indexing' if page.complete else 'discovering'
            if not self._job(db)['confirmed']:
                counts = self._progress(db)
                if counts.discovered > self.policy.confirm_files or counts.size > self.policy.confirm_bytes:
                    state = 'paused'
            db.execute('UPDATE sync_jobs SET state=?, cursor=?, attempt=0 WHERE collection_id=?',
                       (state, page.cursor, self.collection))

    def _next(self, token):
        with self.store.transaction() as db:
            job = self._job(db, token)
            if job['state'] != 'indexing':
                return job['state'], job['cursor'], None
            row = db.execute('''SELECT w.item, e.external_id, e.content_digest FROM sync_work w
                                LEFT JOIN sync_exclusions e USING (collection_id, external_id)
                                WHERE w.collection_id=? AND w.state='queued'
                                ORDER BY w.priority DESC, w.rowid LIMIT 1''', (self.collection,)).fetchone()
            if not row:
                return 'indexing', None, None
            return 'indexing', RemoteItem(**json.loads(row['item'])), row if row['external_id'] else None

    def _mark(self, db, item, state, version=None):
        db.execute('UPDATE sync_jobs SET attempt=0 WHERE collection_id=? AND attempt>0', (self.collection,))
        if version:
            db.execute('INSERT OR REPLACE INTO sync_manifest VALUES (?,?,?,?,?)',
                       (version.document_id, version.version, item.validator, item.version, item.fingerprint))
        db.execute('UPDATE sync_work SET state=?, extraction_id=? WHERE collection_id=? AND external_id=?',
                   (state, version.extraction_id if version else None, self.collection, item.external_id))

    def _restore(self, db, item):
        # Only a provider suspension retains a current pointer. A user deletion never does.
        return db.execute('''
            UPDATE documents SET deleted_at=NULL, expires_at=NULL
            WHERE collection_id=? AND external_id=? AND deleted_at IS NOT NULL AND EXISTS (
                SELECT 1 FROM sync_manifest m WHERE m.document_id=documents.document_id
                AND m.publication=documents.current_version)
        ''', (self.collection, item.external_id)).rowcount

    def _office_base(self, reader):
        if self.launcher is not None:
            return self.launcher.profile
        package = OFFICE_PACKAGES[reader]
        try:
            return f'local:{package}-{package_version(package)}'
        except PackageNotFoundError:
            # The extractor reports missing_extra per file rather than failing the whole folder.
            return 'local:no-office'

    def _profile(self, item):
        mime = mime_type(item.label, item.mime)
        if mime == 'application/pdf':
            return profile_for(self.profile, mime)
        if mime in OFFICE_MIMES:
            return profile_for(self._office_base(READERS[mime]), mime)
        return profile_for(self._text_base, mime)

    def _prepare(self, token, item, exclusion, content_digest):
        if exclusion:
            with self._write(token) as db:
                previous = exclusion['content_digest']
                local = isinstance(self.connector, LocalConnector)
                if content_digest and (previous is None or (local and previous == content_digest)):
                    db.execute('''UPDATE sync_exclusions SET content_digest=?, validator=?
                                  WHERE collection_id=? AND external_id=?''',
                               (content_digest, item.validator if local else None, self.collection, item.external_id))
                # Only compare like fingerprints. Missing evidence never releases a removed item.
                if (previous and content_digest and previous != content_digest and
                        previous.partition(':')[0] == content_digest.partition(':')[0]):
                    revision = self._job(db, token)['revision']
                    return Target(self.collection, item.external_id, revision, None, 0), previous
                db.execute('DELETE FROM sync_work WHERE collection_id=? AND external_id=?',
                           (self.collection, item.external_id))
                return None

        # Avoid taking a write lock on the common path where no metadata needs updating.
        needs_write = False
        with self.store.transaction() as db:
            self._job(db, token)
            row = db.execute('''SELECT d.*, v.digest, v.size, m.*, b.build FROM documents d
                                JOIN versions v ON v.version=d.current_version
                                LEFT JOIN sync_manifest m ON m.document_id=d.document_id AND m.publication=v.version
                                LEFT JOIN passage_builds b USING (extraction_id)
                                WHERE d.collection_id=? AND d.external_id=?''',
                             (self.collection, item.external_id)).fetchone()
            if row and row['deleted_at'] is not None:
                needs_write = True
            else:
                target = self.store._prepare(db, self.collection, item.external_id)
                if row and row['build'] and compatible_profile(target.expected.parser_profile, self._profile(item)) and (
                    row['validator'], row['provider_version'], row['size'], row['content_digest']
                ) == (item.validator, item.version, item.size, item.fingerprint):
                    needs_write = True
                else:
                    return target, row['digest'] if row else None

        if needs_write:
            with self._write(token) as db:
                row = db.execute('''SELECT d.*, v.digest, v.size, m.*, b.build FROM documents d
                                    JOIN versions v ON v.version=d.current_version
                                    LEFT JOIN sync_manifest m ON m.document_id=d.document_id AND m.publication=v.version
                                    LEFT JOIN passage_builds b USING (extraction_id)
                                    WHERE d.collection_id=? AND d.external_id=?''',
                                 (self.collection, item.external_id)).fetchone()
                if row and row['deleted_at'] is not None:
                    # Probe the normal write checks without making a suspended version visible.
                    db.execute('SAVEPOINT probe')
                    self._restore(db, item)
                    target = self.store._prepare(db, self.collection, item.external_id)
                    db.execute('ROLLBACK TO probe')
                    db.execute('RELEASE probe')
                    return target, row['digest']
                target = self.store._prepare(db, self.collection, item.external_id)
                if row and row['build'] and compatible_profile(target.expected.parser_profile, self._profile(item)) and (
                    row['validator'], row['provider_version'], row['size'], row['content_digest']
                ) == (item.validator, item.version, item.size, item.fingerprint):
                    if row['title'] != item.label:
                        db.execute('UPDATE documents SET title=?, generation=generation+1 WHERE document_id=?',
                                   (item.label, row['document_id']))
                    self._mark(db, item, 'unchanged', target.expected)
                    return None
                return target, row['digest'] if row else None
        return None

    def _publish(self, parser, token, item, data, target, digest):
        def check(db):
            parser.check()
            self._job(db, token)

        def active():
            with self.store.transaction() as db:
                check(db)

        with blobs.stage(self.store._directory, BytesIO(data), self.limit) as staged:
            old = target.expected
            profile = self._profile(item)
            if old and digest == staged.digest and compatible_profile(old.parser_profile, profile):
                candidate = old
            else:
                candidate = Version(old.document_id if old else uuid4().hex, uuid4().hex, uuid4().hex, profile)

            rebuilt = False

            def extract():
                nonlocal rebuilt
                rebuilt = True
                if text_reader(profile):
                    return parser.text(self.launcher, data, candidate)
                if office_reader(profile):
                    return parser.office(self.launcher, data, candidate)
                if self.launcher is not None:
                    count = asyncio.run(parser.call(self.launcher.validate, data))
                    reader = self.launcher.read_page
                    pages = pdf_pages(candidate, lambda: data, partial(parser.call, reader), {}, active, None,
                                      count=count)
                else:
                    batch_reader = partial(parser.call, worker.read_pages)
                    pages = pdf_pages(candidate, lambda: data, partial(parser.call, worker.read_page), {}, active,
                                      batch_reader, validate=True)
                if self.ocr_language:
                    return _recognize(parser, pages, data, self.ocr_language, self.launcher)
                return pages

            with self.index._stage(candidate, extract, check) as db:
                if old is None and digest and db.execute(
                    'DELETE FROM sync_exclusions WHERE collection_id=? AND external_id=? AND content_digest=?',
                    (self.collection, item.external_id, digest),
                ).rowcount:
                    # Release the unique provider key, but keep the old trash item
                    # purgeable and never let restore overwrite its replacement.
                    db.execute('''UPDATE documents SET external_id=?, displaced=1
                                  WHERE collection_id=? AND external_id=? AND current_version IS NULL''',
                               (uuid4().hex, self.collection, item.external_id))
                restored = self._restore(db, item)
                if self.store._prepare(db, self.collection, item.external_id) != target:
                    raise DocumentError('changed', 'The sync target changed.')
                result = self.store._publish(db, target, staged, item.label, candidate.parser_profile, candidate=candidate)
                self._mark(db, item, 'ready' if restored or rebuilt or result != old else 'unchanged', result)
                check(db)
        if not self.store._retention:
            self.store.cleanup()

    def _hide(self, db, condition, args):
        now = time.time()
        db.execute(f'''UPDATE documents SET deleted_at=?, expires_at=?, generation=generation+1
                       WHERE collection_id=? AND deleted_at IS NULL AND EXISTS (
                           SELECT 1 FROM sync_manifest m WHERE m.document_id=documents.document_id
                           AND m.publication=documents.current_version) AND ({condition})''',
                   (now, now + self.store._retention, self.collection, *args))

    def _failure(self, token, item, exc):
        with self._write(token) as db:
            if isinstance(exc, TransientError):
                attempt = self._job(db)['attempt'] + 1
                retry = self.queue.retry_at(attempt, exc)
                if retry is not None:
                    db.execute('UPDATE sync_jobs SET attempt=?, retry_at=? WHERE collection_id=?',
                               (attempt, retry, self.collection))
                    return self._progress(db)
            if isinstance(exc, ConnectionDenied):
                item = None
            if isinstance(exc, PermissionError):
                if item:
                    self._hide(db, 'external_id=?', (item.external_id,))
                else:
                    self._hide(db, '1', ())
            if item:
                code = exc.code if isinstance(exc, DocumentError) else Failure.UNAVAILABLE
                failure = Failure(code) if isinstance(code, str) and code in Failure else Failure.FAILED
                self._mark(db, item, 'failed')
                db.execute("UPDATE sync_work SET failure=? WHERE collection_id=? AND external_id=?",
                           (failure, self.collection, item.external_id))
            else:
                db.execute("UPDATE sync_jobs SET state='failed', finished=? WHERE collection_id=?",
                           (self.queue.clock(), self.collection))
            result = None if item else self._progress(db)
        if isinstance(exc, PermissionError) and not self.store._retention:
            self.store.cleanup()
        return result

    def _finish(self, token):
        with self._write(token) as db:
            state = 'failed' if self._progress(db).failed else 'complete'
            if state == 'complete':
                self._hide(db, '''NOT EXISTS (SELECT 1 FROM sync_work w WHERE w.collection_id=documents.collection_id
                                               AND w.external_id=documents.external_id)''', ())
            db.execute('UPDATE sync_jobs SET state=?, finished=? WHERE collection_id=?',
                       (state, self.queue.clock(), self.collection))
            result = self._progress(db)
        if not self.store._retention:
            self.store.cleanup()
        return result

    async def _download(self, item):
        if item.size > self.limit:
            raise DocumentError('limit', 'File exceeds the configured byte limit.')
        data = bytearray()
        async with aclosing(self.connector.stream(item, self.limit)) as chunks:
            async for chunk in chunks:
                if len(data) + len(chunk) > item.size:
                    raise DocumentError('changed', 'File grew during download.')
                data.extend(chunk)
        if len(data) != item.size or await self.connector.stat(item) != item:
            raise DocumentError('changed', 'File changed during download.')
        return bytes(data)

    async def _process(self, token, item, exclusion):
        data = None
        content_digest = item.fingerprint
        try:
            if await self.connector.stat(item) != item:
                raise DocumentError('changed', 'File changed after discovery.')
            if exclusion and isinstance(self.connector, LocalConnector):
                # Reuse the exact bytes checked for publication.
                data = await self._download(item)
                content_digest = 'sha256:' + hashlib.sha256(data).hexdigest()
        except ConnectionDenied:
            raise
        except (OSError, DocumentError):
            if not exclusion:
                raise
            content_digest = None
        prepared = await asyncio.to_thread(self._prepare, token, item, exclusion, content_digest)
        if not prepared:
            return
        if data is None:
            data = await self._download(item)
        try:
            await _Parser().publish(self._publish, token, item, data, *prepared)
        except PermissionError as exc:
            # A local staging or parser failure is not a provider revocation.
            raise DocumentError('unavailable', 'Cannot stage or process the file.') from exc

    async def _drive(self, token):
        while True:
            state, work, exclusion = await asyncio.to_thread(self._next, token)
            if state == 'paused':
                return await asyncio.to_thread(self.progress)
            item = work if state == 'indexing' else None
            try:
                if state == 'indexing' and item is None:
                    if isinstance(self.connector, LocalConnector):
                        await asyncio.to_thread(self.connector.check_mount)
                    return await asyncio.to_thread(self._finish, token)
                if item:
                    await self._process(token, item, exclusion)
                else:
                    page = await self.connector.list_page(work, self.page_size)
                    await asyncio.to_thread(self._checkpoint, token, page)
            except (OSError, DocumentError, TransientError) as exc:
                if exclusion and isinstance(exc, TransientError):
                    # Exhausted provider retries fail the scan, not the hidden file.
                    item = None
                result = await asyncio.to_thread(self._failure, token, item, exc)
                if result:
                    return result

    async def run(self, *, confirm=False, interval=None) -> SyncProgress | None:
        if type(confirm) is not bool:
            raise ValueError('Confirmation must be explicit.')
        if interval is not None and (type(interval) not in (int, float) or not math.isfinite(interval) or interval <= 0):
            raise ValueError('Specify a positive schedule interval in seconds.')
        if self.launcher is not None:
            await self.launcher.check()
        token = await asyncio.to_thread(self._claim, interval, confirm)
        if not token:
            return None
        task = asyncio.create_task(self._drive(token))
        try:
            while not task.done():
                await asyncio.wait([task], timeout=self.queue.lease_seconds / 3)
                if not task.done():
                    await asyncio.to_thread(self._heartbeat, token)
            return task.result()
        finally:
            async def cleanup():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                if isinstance(self.connector, LocalConnector):
                    await asyncio.to_thread(self.connector.close)
                await asyncio.to_thread(self._release, token)

            await worker._finish_cleanup(cleanup())
