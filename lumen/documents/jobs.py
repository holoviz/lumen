"""Durable staged jobs for one project owner. Call from worker threads, not Tornado."""

import asyncio
import math
import random
import time

from collections.abc import Iterable
from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError, version as package_version
from itertools import batched
from typing import TYPE_CHECKING, BinaryIO
from uuid import uuid4

from . import blobs
from .extractors.base import (
    HOSTED_PROFILE, ML_PROFILE_TAG_RE, ExtractorRegistry,
)
from .extractors.ml_tables import (
    MAX_ML_PAGES, ML_TABLES_SUFFIX, MLPageOutcome, run_second_pass,
)
from .models import DocumentError, Page, Version
from .policy import unavailable
from .progress import Failure, Progress
from .store import SQLiteStore, Target
from .tables import annotate

if TYPE_CHECKING:
    from .isolation import PodmanLauncher

TABLES_SUFFIX = ':tables-v1'
TABLES_HINT = 'Install lumen[docs-tables] to detect PDF tables.'
_MAX_ATTEMPTS = 4
_NEXT = """
    SELECT j.* FROM jobs j JOIN collections c USING (collection_id)
    WHERE c.owner=? AND j.stage=? AND j.state='queued' AND j.ready<=?
      AND (SELECT count(*) FROM jobs r WHERE r.collection_id=j.collection_id AND r.state='running') < ?
    ORDER BY j.priority DESC,
        (SELECT max(turn) FROM jobs t WHERE t.collection_id=j.collection_id), j.rowid
    LIMIT 1
"""


def _finish(db, job_id, state, error=None):
    db.execute(
        'UPDATE jobs SET state=?, error=?, blob_key=NULL, token=NULL, expires=NULL WHERE id=?',
        (state, error, job_id),
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class PDFTables:
    """Extract tables from trusted PDFs. A launcher requires prior validation by the hosted queue."""

    launcher: 'PodmanLauncher | None' = None
    ml_registry: ExtractorRegistry | None = None
    ml_extractor: str | None = None
    ml_pages: Iterable[int] | None = None
    ml_confidence_threshold: float = 0.5

    def __post_init__(self):
        if (
            isinstance(self.ml_confidence_threshold, bool) or
            not isinstance(self.ml_confidence_threshold, (int, float)) or
            not math.isfinite(self.ml_confidence_threshold) or
            not 0.0 < self.ml_confidence_threshold <= 1.0
        ):
            raise ValueError('Specify ml_confidence_threshold in (0, 1].')
        if self.ml_extractor is None:
            if self.ml_pages is not None:
                raise ValueError('Specify ml_extractor when setting ml_pages.')
            return
        if self.launcher is not None:
            raise DocumentError(
                'containment_required',
                'Hosted ML table extraction requires a matching contained parser image.',
            )
        if not isinstance(self.ml_registry, ExtractorRegistry):
            raise DocumentError(
                'extractor_disabled',
                'Provide an administrator-approved ExtractorRegistry to enable ML table extraction.',
            )
        if self.ml_pages is None:
            raise ValueError('Specify explicit 1-based ml_pages for the optional ML second pass.')
        if isinstance(self.ml_pages, (str, bytes)):
            raise ValueError('Specify ml_pages as a collection of positive page integers.')
        pages = frozenset(self.ml_pages)
        if not pages:
            raise ValueError('Specify at least one 1-based page in ml_pages.')
        if any(type(n) is not int or n < 1 for n in pages):
            raise ValueError('ml_pages must contain positive 1-based page integers.')
        if len(pages) > MAX_ML_PAGES:
            raise DocumentError('limit', f'Request at most {MAX_ML_PAGES} pages for ML table extraction.')
        object.__setattr__(self, 'ml_pages', pages)

    @property
    def profile(self) -> str:
        # The library and worker depend on the queue defined in this module.
        from .library import DocumentLibrary

        if self.launcher is not None:
            base = self.launcher.profile + TABLES_SUFFIX
        else:
            try:
                detector = package_version('pdfplumber')
            except PackageNotFoundError as exc:
                raise DocumentError('missing_extra', TABLES_HINT) from exc
            base = f'{DocumentLibrary.parser_profile()}{TABLES_SUFFIX}:pdfplumber-{detector}'
        if self.ml_extractor is not None:
            assert self.ml_registry is not None
            plugin = self.ml_registry.resolve(self.ml_extractor)
            return f'{base}{ML_TABLES_SUFFIX}{plugin.resolved_tag()}'
        return base

    @staticmethod
    def matches(current: str, base: str) -> bool:
        """Direct reads need the same text parser, not the optional table detector."""
        profile = base + TABLES_SUFFIX
        if base.startswith(HOSTED_PROFILE):
            return current == profile
        head, sep, ml_tag = current.partition(ML_TABLES_SUFFIX)
        if sep:
            if not ML_PROFILE_TAG_RE.fullmatch(ml_tag):
                return False
            current = head
        prefix, _, detector = current.partition(':pdfplumber-')
        return prefix == profile and bool(detector) and ':' not in detector

    @staticmethod
    def _annotate(page, payload):
        from . import worker  # The worker imports JobQueue from this module.

        try:
            return annotate(page, worker.table_result(payload))
        except DocumentError as exc:
            if exc.code == 'missing_extra':
                raise
            return replace(page, table_error=exc.code)
        except (ValueError, KeyError, TypeError, RecursionError, OverflowError):
            return replace(page, table_error='invalid_grid')

    async def _detect(self, pages, data, limits):
        from . import worker

        numbers = [page.page for page in pages if page.status == 'ok']
        if not numbers:
            return pages
        try:
            if self.launcher is None:
                payload = await worker.detect_tables(data, numbers, limits)
            else:
                payload = await self.launcher.detect_tables(data, numbers)
            lines = payload.splitlines()
            if len(lines) != len(numbers):
                if len(lines) == 1:
                    # A document-level refusal precedes the individual page responses.
                    worker.table_result(lines[0])
                raise DocumentError('invalid_grid', 'Expected one table result per page.')
            results = dict(zip(numbers, lines, strict=True))
            return [self._annotate(page, results[page.page]) if page.page in results else page for page in pages]
        except DocumentError as exc:
            if exc.code == 'missing_extra':
                raise DocumentError(exc.code, TABLES_HINT) from exc
            if exc.code == 'containment_required':
                raise
            return [replace(page, table_error=exc.code) if page.page in numbers else page for page in pages]

    def _extract_batches(self, stream: BinaryIO, version: Version, outcomes: list[MLPageOutcome] | None = None):
        from . import worker
        from .library import pdf_pages

        if version.parser_profile != self.profile:
            raise DocumentError('changed', 'Use the matching table extraction profile.')
        limits = self.launcher.limits if self.launcher is not None else worker.Limits()
        data = stream.read(limits.max_bytes + 1)
        if len(data) > limits.max_bytes:
            raise DocumentError('limit', 'Input exceeds the worker byte limit.')
        reader = self.launcher.read_page if self.launcher is not None else worker.read_page
        batch_reader = None if self.launcher is not None else worker.read_pages
        pages = pdf_pages(version, lambda: data, reader, {}, lambda: None, batch_reader)
        prior_fatal: str | None = None
        with asyncio.Runner() as runner:
            if self.launcher is not None:
                runner.run(self.launcher.check(tables=True))
            for batch in batched(pages, worker.TABLE_BATCH):
                detected = runner.run(self._detect(batch, data, limits))
                if self.ml_extractor is not None:
                    assert self.ml_registry is not None and isinstance(self.ml_pages, frozenset)
                    detected, batch_outcomes = runner.run(run_second_pass(
                        detected,
                        data,
                        registry=self.ml_registry,
                        extractor_name=self.ml_extractor,
                        requested_pages=self.ml_pages,
                        limits=limits,
                        confidence_threshold=self.ml_confidence_threshold,
                        prior_fatal=prior_fatal,
                    ))
                    for item in batch_outcomes:
                        if item.reason_code in ('ml_missing_weights', 'ml_missing_extra', 'ml_copyleft_blocked'):
                            prior_fatal = item.reason_code
                    if outcomes is not None:
                        outcomes.extend(batch_outcomes)
                yield from detected

    def extract_with_outcomes(
        self, stream: BinaryIO, version: Version,
    ) -> tuple[tuple[Page, ...], tuple[MLPageOutcome, ...]]:
        """Extract tables and return structured ML second-pass diagnostics alongside pages."""
        outcomes: list[MLPageOutcome] = []
        pages = tuple(self._extract_batches(stream, version, outcomes))
        return pages, tuple(outcomes)

    def __call__(self, stream: BinaryIO, version: Version):
        yield from self._extract_batches(stream, version)


@dataclass(frozen=True, slots=True)
class Lease:
    id: str
    token: str
    attempt: int
    trusted: bool
    profile: str


class TransientError(Exception):
    """A provider may supply Retry-After as a delay in seconds."""

    def __init__(self, retry_after: float = 0):
        if isinstance(retry_after, bool) or not math.isfinite(retry_after) or retry_after < 0:
            raise ValueError('Specify a nonnegative delay.')
        self.retry_after = retry_after


class JobQueue:
    """Internal API. Bind a live, thread-safe owner callback independent of any session."""

    def __init__(self, store: SQLiteStore, *, lease_seconds=30, per_collection=1, clock=time.time):
        if (
            isinstance(lease_seconds, bool) or not math.isfinite(lease_seconds) or lease_seconds <= 0 or
            type(per_collection) is not int or per_collection < 1
        ):
            raise ValueError('Specify positive lease and concurrency limits.')
        access = store._access(store.project, None, None)
        if not access or not access.identified or access.write is not True:
            raise unavailable()
        self.store = store
        self.owner = access.principal
        self.lease_seconds = lease_seconds
        self.per_collection = per_collection
        self.clock = clock

    def enqueue(
        self, target: Target, source: BinaryIO, *, title: str, profile: str, stage='validate',
        priority: int = 0, trusted: bool = False, max_bytes: int | None = None,
    ) -> str:
        """A newer input supersedes the active attempt for the same item, stage and profile."""
        if not all(isinstance(s, str) and s.strip() for s in (title, stage, profile, target.external_id)):
            raise ValueError('Specify the item, title, stage and profile.')
        if type(trusted) is not bool or type(priority) is not int:
            raise ValueError('Specify a boolean trust decision and integer priority.')
        store = self.store
        if store.prepare(target.collection_id, target.external_id) != target:
            raise unavailable()
        if max_bytes is not None and (type(max_bytes) is not int or max_bytes <= 0):
            raise ValueError('Specify a positive byte limit.')
        limit = store._max_bytes if max_bytes is None else min(store._max_bytes, max_bytes)
        with blobs.stage(store._directory, source, limit) as staged, store.transaction(write=True) as db:
            if store._prepare(db, target.collection_id, target.external_id) != target:
                raise unavailable()
            key = (target.collection_id, target.external_id, stage, profile)
            old = db.execute(
                'SELECT * FROM jobs WHERE collection_id=? AND external_id=? AND stage=? AND profile=? '
                'AND blob_key IS NOT NULL', key,
            ).fetchone()
            if old:
                if (old['digest'], old['generation'], old['title'], old['trusted']) == (
                    staged.digest, target.generation, title, trusted,
                ):
                    db.execute('UPDATE jobs SET priority=max(priority, ?) WHERE id=?', (priority, old['id']))
                    return old['id']
                _finish(db, old['id'], 'cancelled', Failure.CHANGED)
            job_id = self._insert(db, target, staged, title, stage, profile, trusted, priority)
        if old:
            self._discard(old)
        return job_id

    def _insert(self, db, target, staged, title, stage, profile, trusted, priority):
        job_id = uuid4().hex
        db.execute(
            'INSERT INTO jobs(collection_id,external_id,stage,profile,id,expected,generation,policy_revision,'
            'title,trusted,blob_key,digest,size,priority,state,ready) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
            (target.collection_id, target.external_id, stage, profile, job_id,
             target.expected.version if target.expected else None, target.generation,
             target.policy_revision, title, trusted, staged.install(), staged.digest, staged.size,
             priority, 'queued', self.clock()),
        )
        return job_id

    def _discard(self, row):
        (self.store._directory / row['blob_key']).unlink(missing_ok=True)

    def _target(self, db, row):
        target = self.store._prepare(db, row['collection_id'], row['external_id'])
        expected = target.expected.version if target.expected else None
        if (target.policy_revision, target.generation, expected) != (
            row['policy_revision'], row['generation'], row['expected'],
        ):
            raise DocumentError('changed', 'The document changed during processing.')
        return target

    def _job(self, db, job_id):
        row = db.execute('SELECT * FROM jobs WHERE id=?', (job_id,)).fetchone()
        if not row:
            raise unavailable()
        self.store._collection(db, row['collection_id'])
        # The document's own access too, which a host may withdraw for one document of a collection,
        # even once it is deleted, when its jobs still read as cancelled
        document = db.execute(
            'SELECT c.*, d.document_id, d.restriction FROM collections c JOIN documents d USING (collection_id) '
            'WHERE c.project = ? AND d.collection_id = ? AND d.external_id = ?',
            (self.store.project, row['collection_id'], row['external_id']),
        ).fetchone()
        if document is not None and not self.store._allowed(document, write=True):
            raise unavailable()
        return row

    def _check_owner(self):
        """Raise unless the queue's owner may still write, as when the queue was made."""
        access = self.store._access(self.store.project, None, None)
        if not access or not access.identified or access.write is not True or access.principal != self.owner:
            raise unavailable()

    def progress(self, job_id: str) -> Progress:
        with self.store.transaction() as db:
            return Progress.from_row(self._job(db, job_id))

    def pause(self, job_id: str) -> None:
        with self.store.transaction(write=True) as db:
            self._job(db, job_id)
            db.execute(
                "UPDATE jobs SET attempt=attempt-(state='running'), state='paused', token=NULL, expires=NULL "
                "WHERE id=? AND state IN ('running','queued')", (job_id,),
            )

    def resume(self, job_id: str) -> None:
        with self.store.transaction(write=True) as db:
            self._job(db, job_id)
            db.execute("UPDATE jobs SET state='queued' WHERE id=? AND state='paused'", (job_id,))

    def cancel(self, job_id: str) -> None:
        with self.store.transaction(write=True) as db:
            row = self._job(db, job_id)
            if not row['blob_key']:
                return
            _finish(db, job_id, 'cancelled')
        self._discard(row)

    def _reap(self, db, now):
        expired = db.execute(
            'SELECT id, attempt, blob_key FROM jobs JOIN collections USING (collection_id) '
            "WHERE owner=? AND state='running' AND expires<=?", (self.owner, now),
        ).fetchall()
        failed = []
        for row in expired:
            if row['attempt'] >= _MAX_ATTEMPTS:
                _finish(db, row['id'], 'failed', Failure.EXPIRED)
                failed.append(row)
            else:
                db.execute(
                    "UPDATE jobs SET state='queued', error=?, token=NULL, expires=NULL WHERE id=?",
                    (Failure.EXPIRED, row['id']),
                )
        return failed

    def _claim(self, db, row, now):
        self._target(db, row)
        token = uuid4().hex
        db.execute(
            "UPDATE jobs SET state='running', attempt=attempt+1, token=?, expires=?, error=NULL, "
            'completed=0, total=0, turn=(SELECT max(turn)+1 FROM jobs) WHERE id=?',
            (token, now + self.lease_seconds, row['id']),
        )
        return Lease(row['id'], token, row['attempt'] + 1, bool(row['trusted']), row['profile'])

    def claim(self, stage='validate') -> Lease | None:
        """Serialize selection with reaping and assignment, never with parsing or I/O."""
        while True:
            self._check_owner()
            with self.store.transaction(write=True) as db:
                now = self.clock()
                failed = self._reap(db, now)
                row = db.execute(_NEXT, (self.owner, stage, now, self.per_collection)).fetchone()
                try:
                    lease = self._claim(db, row, now) if row else None
                except DocumentError as exc:
                    code = Failure(exc.code) if exc.code in Failure else Failure.UNAVAILABLE
                    _finish(db, row['id'], 'cancelled', code)
                    lease = None
            for stale in failed:
                self._discard(stale)
            if not row or lease:
                return lease
            self._discard(row)

    def _leased(self, db, lease):
        row = db.execute(
            "SELECT * FROM jobs WHERE id=? AND state='running' AND token=? AND expires>?",
            (lease.id, lease.token, self.clock()),
        ).fetchone()
        if not row:
            raise DocumentError('lease_expired', 'Job is no longer leased.')
        return row

    def heartbeat(self, lease: Lease, *, counts: tuple[int, int] | None = None) -> None:
        with self.store.transaction(write=True) as db:
            row = self._leased(db, lease)
            self._target(db, row)
            done, total = counts if counts is not None else (row['completed'], row['total'])
            if type(done) is not int or type(total) is not int or not row['completed'] <= done <= total:
                raise ValueError('Invalid progress counts.')
            db.execute(
                'UPDATE jobs SET completed=?, total=?, expires=? WHERE id=?',
                (done, total, self.clock() + self.lease_seconds, lease.id),
            )

    def read(self, lease: Lease, max_bytes: int) -> bytes:
        with self.store.transaction() as db:
            row = self._leased(db, lease)
            self._target(db, row)
        if row['size'] > min(self.store._max_bytes, max_bytes):
            raise DocumentError('limit', 'Input exceeds the worker byte limit.')
        return self.store._read_blob(row)

    def complete(self, lease: Lease) -> Version:
        """Publish a validated trusted input and release its lease atomically."""
        return self._complete(lease, contained_profile=None)

    def _publication(self, db, lease, contained_profile):
        row = self._leased(db, lease)
        target = self._target(db, row)
        if row['trusted']:
            valid = contained_profile is None
        else:
            valid = row['profile'] == contained_profile and row['profile'].startswith(HOSTED_PROFILE)
        if not valid:
            raise DocumentError(Failure.CONTAINMENT, 'Job requires the matching parser and trust profile.')
        staged = blobs.StagedBlob(self.store._directory / row['blob_key'], row['digest'], row['size'])
        return row, target, staged

    def _complete(self, lease: Lease, *, contained_profile: str | None, stage_index=None) -> Version:
        candidate = None
        if stage_index is None:
            transaction = self.store.transaction(write=True)
        else:
            # Extract outside the writer lock. The index hands back its final transaction
            # so the evidence, current version and job status become visible together.
            with self.store.transaction() as db:
                row, target, staged = self._publication(db, lease, contained_profile)
            candidate = self.store._candidate(target, staged, row['profile'])
            transaction = stage_index(candidate)
        with transaction as db:
            row, target, staged = self._publication(db, lease, contained_profile)
            key = row['blob_key']
            version = self.store._publish(db, target, staged, row['title'], row['profile'],
                                          installed_key=key, candidate=candidate)
            self._leased(db, lease)
            _finish(db, lease.id, 'succeeded')
            reused = db.execute('SELECT blob_key FROM versions WHERE version=?', (version.version,)).fetchone()[0] != key
        if reused:
            self._discard(row)
        if not self.store._retention:
            self.store.cleanup()
        return version

    def retry_at(self, attempt: int, error: Exception) -> float | None:
        """Share bounded backoff and provider Retry-After with folder scans."""
        if attempt >= _MAX_ATTEMPTS:
            return None
        delay = random.uniform(0.5, 1) * 2 ** (attempt - 1)
        if isinstance(error, TransientError):
            delay = max(delay, error.retry_after)
        return self.clock() + delay

    def fail(self, lease: Lease, error: Exception) -> None:
        code = Failure.FAILED
        if isinstance(error, TransientError):
            code = Failure.TRANSIENT
        elif isinstance(error, DocumentError) and isinstance(error.code, str) and error.code in Failure:
            code = Failure(error.code)
        with self.store.transaction(write=True) as db:
            row = self._leased(db, lease)
            retry = self.retry_at(row['attempt'], error) if code in (Failure.TRANSIENT, Failure.PARSER) else None
            if retry is not None:
                db.execute(
                    "UPDATE jobs SET state='queued', ready=?, error=?, token=NULL, expires=NULL WHERE id=?",
                    (retry, code, lease.id),
                )
                return
            _finish(db, lease.id, 'failed', code)
        self._discard(row)
