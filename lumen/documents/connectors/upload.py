"""Private browser uploads. The caller supplies live owner access, never a path."""

import asyncio
import json
import re
import sqlite3

from dataclasses import dataclass
from functools import partial
from io import BytesIO
from uuid import uuid4

from .. import blobs
from ..extractors.base import (
    OFFICE_MIMES, READERS, mime_type, office_reader, profile_for, text_reader,
)
from ..index import PassageIndex
from ..jobs import JobQueue
from ..library import pdf_pages
from ..models import DocumentError
from ..policy import Policy, unavailable
from ..store import _decode, _encode
from ..sync import _Parser

MAX_FILES = 10
MAX_BATCH = 8 * 1024**2
MAX_FILE = 4 * 1024**2


@dataclass(frozen=True, repr=False)
class UploadPolicy:
    groups: frozenset[str] = frozenset()
    max_bytes: int = MAX_FILE
    quota_bytes: int = 100 * 1024**2


@dataclass(frozen=True)
class Destination:
    collection: str
    revision: int
    shared: bool
    assistant: bool


@dataclass(frozen=True)
class Receipt:
    title: str
    job: str = ''
    error: str = ''


def display_name(name):
    if not isinstance(name, str) or len(name) > 1024 or '://' in name:
        return 'Document'
    basename = name.replace('\\', '/').rsplit('/', 1)[-1]
    stem, dot, suffix = basename.rpartition('.')
    if not dot or not suffix.isalnum() or len(suffix) > 10:
        return 'Document'
    stem = ''.join(c if c.isalnum() or c in ' -_.' else ' ' for c in stem)
    stem = ' '.join(stem.split()).strip(' .')[:100] or 'Document'
    return stem + '.' + suffix.lower()


def sniff(name, data):
    mime = mime_type(name)
    if mime is None:
        return None
    if mime == 'application/pdf':
        return mime if data.startswith(b'%PDF-') else None
    if mime in OFFICE_MIMES:
        return mime if data.startswith(b'PK\x03\x04') else None
    return None if data.startswith(b'%PDF-') else mime


class UploadQueue(JobQueue):
    """One receipt per request slot, even across a lost acknowledgement or restart."""

    def __init__(self, store, launcher, policy, scheduled, *, new_assistant=False):
        super().__init__(store, lease_seconds=max(30, launcher.limits.seconds * 2))
        self.launcher = launcher
        self.limit = min(MAX_FILE, policy.max_bytes, launcher.limits.max_bytes)
        self.quota = policy.quota_bytes
        self.scheduled = scheduled
        self.new_assistant = new_assistant

    @staticmethod
    def initialize(db):
        db.execute('''CREATE TABLE IF NOT EXISTS upload_receipts (
            owner TEXT, request TEXT, slot INTEGER, destination TEXT, job TEXT REFERENCES jobs,
            PRIMARY KEY(owner, request, slot))''')

    def _collections(self, db):
        # A mirror sync removes items absent upstream. Never mix uploads into one.
        sql = '''SELECT * FROM collections
                 WHERE project=? AND owner=? AND NOT delegated
                 AND collection_id NOT IN (SELECT value FROM json_each(?))'''
        args = [self.store.project, self.owner, json.dumps(list(self.scheduled))]
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for table in ('folder_syncs', 'sync_jobs', 'document_connections'):
            if table in tables:
                sql += f' AND NOT EXISTS (SELECT 1 FROM {table} s WHERE s.collection_id=collections.collection_id)'
        return sql, args

    def destinations(self, db, collection=None):
        sql, args = self._collections(db)
        if collection is not None:
            sql += ' AND collection_id=?'
            args.append(collection)
        result = {}
        for row in db.execute(f'SELECT *, NULL AS document_id, NULL AS restriction FROM ({sql})', args):
            key = row['collection_id']
            if self.store._allowed(row, write=True):
                policy = _decode(row['policy'])
                result[key] = Destination(key, row['policy_revision'], bool(policy.readers), policy.assistant)
        return result

    def _destination(self, db, request, destination):
        previous = db.execute('''SELECT destination, collection_id FROM upload_receipts r JOIN jobs j ON j.id=r.job
                                 WHERE owner=? AND request=? LIMIT 1''', (self.owner, request)).fetchone()
        if previous and previous['destination'] != (destination.collection if destination else ''):
            raise unavailable()
        if destination or previous:
            expected = destination or Destination(previous['collection_id'], 1, False, self.new_assistant)
            key = expected.collection
            if self.destinations(db, key).get(key) != expected:
                raise unavailable()
            return key, False
        key = uuid4().hex
        db.execute('INSERT INTO collections(collection_id, project, owner, policy) VALUES (?,?,?,?)',
                   (key, self.store.project, self.owner, _encode(Policy(assistant=self.new_assistant))))
        return key, True

    def _stage(self, db, staged, title, request, slot, destination, replace):
        key, created = self._destination(db, request, destination)
        old = db.execute('SELECT job FROM upload_receipts WHERE owner=? AND request=? AND slot=?',
                         (self.owner, request, slot)).fetchone()
        external, version = uuid4().hex, None
        if replace is not None:
            document, version = replace
            if not version:
                raise unavailable()
            row = self.store._current(db, document, write=True)
            if row['collection_id'] != key or (not old and row['version'] != version):
                raise unavailable()
            external = row['external_id']
        if old:
            job = self._job(db, old[0])
            if (job['digest'] != staged.digest or job['title'] != title or
                    job['expected'] != version or (replace and job['external_id'] != external)):
                raise unavailable()
            return old[0], None
        target = self.store._prepare(db, key, external)
        if db.execute('SELECT 1 FROM jobs WHERE collection_id=? AND external_id=? AND blob_key IS NOT NULL',
                      (key, external)).fetchone():
            raise DocumentError('busy', 'A replacement is already queued.')
        # Count retained originals too. The writer lock covers both the reservation and enqueue.
        sql, args = self._collections(db)
        used = db.execute(f'''WITH eligible AS ({sql}) SELECT coalesce(sum(size),0) FROM (
            SELECT size FROM versions JOIN documents USING(document_id) JOIN eligible USING(collection_id)
            UNION ALL
            SELECT size FROM jobs JOIN eligible USING(collection_id) WHERE stage='upload' AND blob_key IS NOT NULL
        )''', args).fetchone()[0]
        if used + staged.size > self.quota:
            raise DocumentError('quota', 'Storage quota exceeded.')
        profile = profile_for(self.launcher.profile, mime_type(title))
        job = self._insert(db, target, staged, title, 'upload', profile, False, 0)
        db.execute('INSERT INTO upload_receipts VALUES (?,?,?,?,?)',
                   (self.owner, request, slot, key if destination else '', job))
        return job, key if created else None

    def submit(self, request, files, destination=None, replace=None, *, on_create=None):
        if (not isinstance(request, str) or not re.fullmatch('[a-f0-9]{32}', request) or
                not 1 <= len(files) <= MAX_FILES or (replace is not None and (not destination or len(files) != 1))):
            raise unavailable()
        total = 0
        results = []
        for slot, (name, data) in enumerate(files):
            title = display_name(name)
            if data is False:
                results.append(Receipt(title, error='read'))
                continue
            if not isinstance(data, bytes) or len(data) > self.limit or total + len(data) > MAX_BATCH:
                results.append(Receipt(title, error='limit'))
                continue
            total += len(data)
            if not sniff(title, data):
                results.append(Receipt(title, error='format'))
                continue
            try:
                with blobs.stage(self.store._directory, BytesIO(data), self.limit) as staged:
                    with self.store.transaction(write=True) as db:
                        job, created = self._stage(db, staged, title, request, slot, destination, replace)
            except DocumentError as exc:
                results.append(Receipt(title, error=exc.code))
            except (OSError, sqlite3.Error):
                results.append(Receipt(title, error='failed'))
            else:
                if created and on_create:
                    on_create(created)
                results.append(Receipt(title, job))
        return results

    def _target(self, db, row):
        if not self.destinations(db, row['collection_id']):
            raise unavailable()
        return super()._target(db, row)

    def _publish(self, parser, lease):
        def check(db):
            parser.check()
            self._target(db, self._leased(db, lease))

        def stage_index(candidate):
            data = self.read(lease, self.limit)

            def extract():
                if text_reader(candidate.parser_profile):
                    return parser.text(self.launcher, data, candidate)
                if office_reader(candidate.parser_profile):
                    return parser.office(self.launcher, data, candidate)
                count = asyncio.run(parser.call(self.launcher.validate, data))
                return pdf_pages(candidate, lambda: data, partial(parser.call, self.launcher.read_page), {},
                                 partial(self.heartbeat, lease), count=count)

            return PassageIndex(self.store)._stage(candidate, extract, check)

        if lease.profile not in {profile_for(self.launcher.profile, mime) for mime in READERS}:
            raise DocumentError('containment_required', 'Upload requires the matching parser image.')
        self._complete(lease, contained_profile=lease.profile, stage_index=stage_index)

    async def process(self):
        lease = await asyncio.to_thread(self.claim, 'upload')
        if not lease:
            return False
        try:
            await _Parser().publish(self._publish, lease)
        except Exception as exc:  # cleanup: ignore[blind-except] JobQueue persists only recognized error codes.
            await asyncio.to_thread(self.fail, lease, exc)
        return True
