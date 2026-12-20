import os
import sqlite3

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from io import BytesIO
from threading import Barrier
from unittest.mock import Mock

import pytest

from lumen.documents import DocumentError
from lumen.documents.jobs import JobQueue, TransientError
from lumen.documents.policy import Access, Policy
from lumen.documents.progress import Failure
from lumen.documents.store import SQLiteStore

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')


def owner(*_):
    return Access('Alice', write=True)


@pytest.fixture
def queue(tmp_path):
    return JobQueue(SQLiteStore(tmp_path, 'reports', owner), clock=Mock(return_value=100))


@pytest.fixture
def target(queue):
    return queue.store.prepare(queue.store.create_collection(), 'file')


def submit(queue, target, data=b'pdf', **kwargs):
    return queue.enqueue(target, BytesIO(data), title='Report', profile='pdf-1', trusted=True, **kwargs)


def test_add_jobs_to_existing_schema(tmp_path, queue, target):
    with closing(sqlite3.connect(queue.store._database)) as db:
        db.execute('DROP TRIGGER revoke_jobs')
        db.execute('DROP TABLE jobs')
    reopened = JobQueue(SQLiteStore(tmp_path, 'reports', owner))
    assert reopened.claim() is None
    assert submit(reopened, target) == reopened.claim().id


def test_atomic_claim_and_recovery_after_restart(tmp_path, queue, target):
    job = submit(queue, target)
    barrier = Barrier(2)

    def claim(_):
        other = JobQueue(SQLiteStore(tmp_path, 'reports', owner), clock=queue.clock)
        barrier.wait()
        return other.claim()

    with ThreadPoolExecutor(2) as pool:
        claims = list(pool.map(claim, range(2)))
    first, = filter(None, claims)
    assert first.id == job
    queue.clock.return_value += 20
    queue.heartbeat(first, counts=(2, 5))
    queue.clock.return_value += 10
    reopened = JobQueue(SQLiteStore(tmp_path, 'reports', owner), clock=queue.clock)
    assert reopened.claim() is None
    progress = reopened.progress(job)
    assert (progress.stage, progress.completed, progress.total, progress.expires) == ('validate', 2, 5, 150)
    queue.clock.return_value = progress.expires
    with pytest.raises(DocumentError):
        queue.complete(first)
    second = reopened.claim()
    assert second.id == job and second.attempt == 2
    for action in (queue.heartbeat, queue.complete, lambda lease: queue.fail(lease, TransientError())):
        with pytest.raises(DocumentError):
            action(first)
    assert reopened.read(second, 3) == b'pdf'
    version = reopened.complete(second)
    assert queue.store.snapshot(version.document_id).data == b'pdf'
    assert queue.progress(job).state == 'succeeded'
    assert queue.claim() is None


def test_only_owner_can_reap_an_expired_lease(queue, target):
    other = JobQueue(queue.store.with_access(lambda *_: Access('Bob', write=True)), clock=queue.clock)
    job = submit(queue, target)
    for attempt in range(1, 5):
        assert queue.claim().attempt == attempt
        running = queue.progress(job)
        queue.clock.return_value = running.expires
        assert other.claim() is None
        assert queue.progress(job) == running
    assert queue.claim() is None
    assert queue.progress(job).error is Failure.EXPIRED
    assert not list(queue.store._directory.iterdir())


def test_changed_while_queued(queue, target):
    job = submit(queue, target)
    queue.store.publish(target, BytesIO(b'new'), title='Other', parser_profile='two')
    assert queue.claim() is None
    assert queue.progress(job).error is Failure.CHANGED


def test_missing_staged_input_is_unavailable(queue, target):
    job = submit(queue, target)
    lease = queue.claim()
    blob, = queue.store._directory.iterdir()
    blob.unlink()
    with pytest.raises(DocumentError) as error:
        queue.read(lease, 3)
    queue.fail(lease, error.value)
    assert queue.progress(job).error is Failure.UNAVAILABLE
    assert str(blob) not in str(error.value)


def test_cannot_publish_untrusted_job_directly(queue, target):
    queue.enqueue(target, BytesIO(b'pdf'), title='Report', profile='pdf-1')
    with pytest.raises(DocumentError) as error:
        queue.complete(queue.claim())
    assert error.value.code == 'containment_required'
    assert not queue.store.list()


def test_boolean_delays_are_invalid(queue):
    with pytest.raises(ValueError):
        JobQueue(queue.store, lease_seconds=True)
    with pytest.raises(ValueError):
        TransientError(retry_after=False)


def test_paused_and_cancelled_jobs_fence_active_attempts(tmp_path, queue, target):
    job = submit(queue, target)
    first = queue.claim()
    queue.pause(job)
    restarted = JobQueue(SQLiteStore(tmp_path, 'reports', owner), clock=queue.clock)
    assert restarted.progress(job).state == 'paused'
    assert restarted.claim() is None
    restarted.resume(job)
    second = restarted.claim()
    assert second.token != first.token
    with pytest.raises(DocumentError):
        queue.complete(first)
    queue.cancel(job)
    with pytest.raises(DocumentError):
        restarted.complete(second)
    restarted.resume(job)
    assert restarted.progress(job).state == 'cancelled'
    assert not list(queue.store._directory.iterdir())
    assert not queue.store.list()


def test_supersede_and_deduplicate_inputs(queue, target):
    first = submit(queue, target)
    stale = queue.claim()
    assert submit(queue, target) == first
    second = submit(queue, target, b'new')
    assert first != second
    assert queue.progress(first).state == 'cancelled'
    with pytest.raises(DocumentError):
        queue.complete(stale)
    current = queue.complete(queue.claim())
    assert queue.store.snapshot(current.document_id).data == b'new'
    submit(queue, queue.store.prepare(target.collection_id, 'file'), b'new')
    assert queue.complete(queue.claim()) == current
    assert len(list(queue.store._directory.iterdir())) == 1


def test_expiry_during_publish_rolls_back(queue, target, monkeypatch):
    job = submit(queue, target)
    lease = queue.claim()
    publish = queue.store._publish

    def expire(*args, **kwargs):
        version = publish(*args, **kwargs)
        queue.clock.return_value += 31
        return version

    monkeypatch.setattr(queue.store, '_publish', expire)
    with pytest.raises(DocumentError):
        queue.complete(lease)
    assert queue.store.list() == ()
    assert queue.claim().id == job


@pytest.mark.parametrize('change', ['deny', 'delete', 'grant', 'replace'])
def test_live_fences_protect_published_version(queue, target, change):
    store = queue.store
    original = store.publish(target, BytesIO(b'ok'), title='Original', parser_profile='one')
    update = store.prepare(target.collection_id, 'file')
    job = submit(queue, update)
    lease = queue.claim()
    if change == 'deny':
        store._access = lambda project, collection, document: None if document else owner()
    elif change == 'delete':
        store.delete(original.document_id)
    elif change == 'grant':
        store.set_policy(target.collection_id, Policy(assistant=True))
    else:
        store.publish(update, BytesIO(b'other'), title='Other', parser_profile='two')
    with pytest.raises(DocumentError):
        queue.complete(lease)
    if change in ('delete', 'grant'):
        assert queue.progress(job).state == 'cancelled'
    store._access = owner
    if change == 'delete':
        assert store.list() == ()
    else:
        assert store.snapshot(original.document_id).data == (b'other' if change == 'replace' else b'ok')


def test_urgent_before_bulk_and_round_robin_between_collections(queue, target):
    bulk = [submit(queue, queue.store.prepare(target.collection_id, str(i))) for i in range(100)]
    other = queue.store.prepare(queue.store.create_collection(), 'other')
    small = submit(queue, other)
    urgent = submit(queue, target, priority=10)
    first = queue.claim()
    assert first.id == urgent
    queue.complete(first)
    assert queue.claim().id == small
    assert queue.claim().id == bulk[0]
    assert queue.claim() is None


@pytest.mark.parametrize('cause', ['crash', 'transient'])
def test_four_attempt_limit(queue, target, cause):
    job = submit(queue, target)
    for i in range(4):
        lease = queue.claim()
        assert lease.attempt == i + 1
        if cause == 'crash':
            queue.clock.return_value += 30
            continue
        queue.fail(lease, TransientError(retry_after=10 if i == 0 else 0))
        assert queue.claim() is None
        if i < 3:
            delay = queue.progress(job).ready - queue.clock.return_value
            if i == 0:
                assert delay == 10
            else:
                assert 0.5 * 2**i <= delay <= 2**i
            queue.clock.return_value += delay
    assert queue.claim() is None
    snapshot = queue.progress(job)
    assert snapshot.state == 'failed' and snapshot.attempt == 4
    assert snapshot.error is (Failure.EXPIRED if cause == 'crash' else Failure.TRANSIENT)
    assert not list(queue.store._directory.iterdir())


def test_no_cross_owner_claims_or_raw_errors(queue, target):
    job = submit(queue, target)
    other = JobQueue(queue.store.with_access(lambda *_: Access('Bob', write=True)))
    assert other.claim() is None
    with pytest.raises(DocumentError):
        other.progress(job)
    queue.fail(queue.claim(), DocumentError('private token', 'private path'))
    assert queue.progress(job).error is Failure.FAILED
    with queue.store.transaction() as db:
        assert 'private' not in repr(tuple(db.execute('SELECT * FROM jobs').fetchone()))


def test_a_job_for_a_document_the_session_lost_is_unavailable(tmp_path):
    denied = set()

    def access(project, collection_id, document_id):
        return None if document_id in denied else Access('Alice', write=True)

    queue = JobQueue(SQLiteStore(tmp_path, 'reports', access), clock=Mock(return_value=100))
    target = queue.store.prepare(queue.store.create_collection(), 'file')
    lease = queue.claim() if submit(queue, target) else None
    version = queue.complete(lease)
    job = submit(queue, queue.store.prepare(target.collection_id, 'file'), data=b'pdf v2')
    assert queue.progress(job).state == 'queued'

    denied.add(version.document_id)
    for action in (queue.progress, queue.pause, queue.resume, queue.cancel):
        with pytest.raises(DocumentError):
            action(job)


def test_a_job_for_a_deleted_document_the_session_lost_is_unavailable(tmp_path):
    denied = set()

    def access(project, collection_id, document_id):
        return None if document_id in denied else Access('Alice', write=True)

    queue = JobQueue(SQLiteStore(tmp_path, 'reports', access), clock=Mock(return_value=100))
    target = queue.store.prepare(queue.store.create_collection(), 'file')
    version = queue.complete(queue.claim()) if submit(queue, target) else None
    job = submit(queue, queue.store.prepare(target.collection_id, 'file'), data=b'pdf v2')
    queue.store.delete(version.document_id)
    assert queue.progress(job).state == 'cancelled'
    denied.add(version.document_id)
    for action in (queue.progress, queue.pause, queue.resume, queue.cancel):
        with pytest.raises(DocumentError):
            action(job)


def test_a_queue_whose_owner_lost_write_access_does_not_reap(tmp_path):
    revoked = []

    def access(project, collection_id, document_id):
        return Access('Alice', write=not revoked)

    queue = JobQueue(SQLiteStore(tmp_path, 'reports', access), clock=Mock(return_value=100))
    job = submit(queue, queue.store.prepare(queue.store.create_collection(), 'file'))
    running = queue.claim()
    assert running is not None
    revoked.append(True)
    queue.clock = Mock(return_value=10_000)
    with pytest.raises(DocumentError):
        queue.claim()
    revoked.clear()
    assert queue.progress(job).state == 'running'
