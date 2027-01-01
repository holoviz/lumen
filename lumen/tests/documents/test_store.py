import os
import sqlite3

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from io import BytesIO
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from lumen.documents import (
    DocumentError, DocumentLibrary, blobs, library, store, worker,
)
from lumen.documents.policy import Access, Policy
from lumen.documents.store import SQLiteStore

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')


def owner(project, collection_id, document_id):
    return Access('Alice', write=True)


@pytest.fixture
def repository(tmp_path):
    return SQLiteStore(tmp_path, 'reports', owner)


def publish(repository, target, data=b'first', profile='pdf-1', **kwargs):
    return repository.publish(target, BytesIO(data), title='Report.pdf', parser_profile=profile, **kwargs)


def test_database_per_project_and_reopen(tmp_path, repository):
    collection = repository.create_collection()
    first = publish(repository, repository.prepare(collection, 'file-1'))
    with repository.transaction() as db:
        assert db.execute('PRAGMA journal_mode').fetchone()[0] == 'wal'
        assert db.execute('PRAGMA foreign_keys').fetchone()[0] == 1
        assert db.execute('PRAGMA user_version').fetchone()[0] == 1
    with pytest.raises(sqlite3.ProgrammingError):
        db.execute('SELECT 1')
    unrelated = SQLiteStore(tmp_path, 'other', owner)
    assert unrelated.list() == ()
    with pytest.raises(DocumentError):
        unrelated.snapshot(first.document_id)
    reopened = SQLiteStore(tmp_path, 'reports', owner)
    assert reopened.prepare(collection, 'file-1').expected == first
    assert reopened.snapshot(first.document_id).data == b'first'
    with reopened.transaction(write=True) as db:
        db.execute('PRAGMA user_version = 99')
    with pytest.raises(DocumentError, match='version'):
        SQLiteStore(tmp_path, 'reports', owner)


def test_reopen_restores_wal_for_an_existing_schema(tmp_path, repository):
    database, = tmp_path.glob('*/documents.sqlite3')
    repository.close()
    with closing(sqlite3.connect(database)) as db:
        assert db.execute('PRAGMA journal_mode = DELETE').fetchone()[0] == 'delete'
    reopened = SQLiteStore(tmp_path, 'reports', owner)
    with reopened.transaction() as db:
        assert db.execute('PRAGMA journal_mode').fetchone()[0] == 'wal'


def test_reopen_skips_schema_lock_and_session_binding_skips_cleanup(tmp_path, repository, monkeypatch):
    first = publish(repository, repository.prepare(repository.create_collection(), 'file'))
    monkeypatch.setattr(blobs, 'initializing', Mock(side_effect=AssertionError('already initialized')))
    reopened = SQLiteStore(tmp_path, 'reports', owner)
    monkeypatch.setattr(SQLiteStore, 'cleanup', Mock(side_effect=AssertionError('unexpected cleanup')))
    session = reopened.with_access(lambda *args: Access('Bob'))
    assert session.list() == ()
    assert reopened.resolve(first.document_id) == first


@pytest.mark.parametrize('invalid', ['', '  ', 123])
def test_publication_requires_nonblank_strings(repository, invalid):
    collection = repository.create_collection()
    with pytest.raises(ValueError, match='external ID'):
        repository.prepare(collection, invalid)
    target = repository.prepare(collection, 'file')
    with pytest.raises(ValueError, match='title'):
        repository.publish(target, BytesIO(b'ok'), title=invalid, parser_profile='pdf-1')
    with pytest.raises(ValueError, match='parser profile'):
        publish(repository, target, profile=invalid)
    assert repository.list() == ()


def test_only_policy_objects_can_set_grants(repository):
    with pytest.raises(TypeError, match='Policy'):
        repository.create_collection({'assistant': True})
    collection = repository.create_collection()
    with pytest.raises(TypeError, match='Policy'):
        repository.set_policy(collection, True)


def test_simultaneous_first_open(tmp_path):
    start = Barrier(8, timeout=10)

    def initialize(index):
        start.wait()
        store = SQLiteStore(tmp_path, 'reports', owner)
        return store.create_collection()

    with ThreadPoolExecutor(max_workers=8) as pool:
        collections = set(pool.map(initialize, range(8)))
    assert len(collections) == 8
    reopened = SQLiteStore(tmp_path, 'reports', owner)
    for key in collections:
        assert reopened.prepare(key, 'new').expected is None


def test_retry_unchanged_content_and_same_title(repository):
    collection = repository.create_collection()
    target = repository.prepare(collection, 'upload-1')
    first = publish(repository, target)
    assert publish(repository, target) == first
    assert publish(repository, repository.prepare(collection, 'upload-1')) == first
    second = publish(repository, repository.prepare(collection, 'upload-2'))
    third = publish(repository, repository.prepare(repository.create_collection(), 'upload-1'))
    assert len({first.document_id, second.document_id, third.document_id}) == 3
    assert [doc.title for doc in repository.list()] == ['Report.pdf'] * 3
    with repository.transaction() as db:
        assert db.execute('SELECT count(*) FROM versions').fetchone()[0] == 3


def test_rename_reuses_extraction_but_fences_late_metadata(repository):
    collection = repository.create_collection()
    first = publish(repository, repository.prepare(collection, 'file'))
    target = repository.prepare(collection, 'file')
    for _ in range(2):
        assert repository.publish(target, BytesIO(b'first'), title='New', parser_profile='pdf-1') == first
    with pytest.raises(DocumentError, match='already been published'):
        publish(repository, target)
    assert repository.list()[0].title == 'New'


def test_replacement_and_parser_change_invalidate_old_anchors(repository):
    collection = repository.create_collection()
    first = publish(repository, repository.prepare(collection, 'file'))
    doc = first.document_id
    second = publish(repository, repository.prepare(collection, 'file'), profile='pdf-2')
    third = publish(repository, repository.prepare(collection, 'file'), b'new', profile='pdf-2')
    assert doc == second.document_id == third.document_id
    with repository.transaction() as db:
        rows = db.execute('SELECT version, blob_key FROM versions').fetchall()
        keys = dict(rows)
        assert keys[first.version] == keys[second.version] != keys[third.version]
    for old in (first, second):
        with pytest.raises(DocumentError):
            repository.resolve(doc, version=old.version)
        with pytest.raises(DocumentError):
            repository.snapshot(doc, extraction_id=old.extraction_id)
    assert repository.snapshot(doc, version=third.version, extraction_id=third.extraction_id).data == b'new'
    restored = publish(repository, repository.prepare(collection, 'file'))
    assert restored != first
    with pytest.raises(DocumentError):
        repository.resolve(doc, extraction_id=first.extraction_id)


def test_failed_and_late_work_cannot_replace_current(repository):
    collection = repository.create_collection()
    initial = repository.prepare(collection, 'file')
    first = publish(repository, initial)
    target = repository.prepare(collection, 'file')

    def reject(stream):
        assert stream.read() == b'corrupt'
        raise DocumentError('corrupt', 'Parser refused replacement.')

    with pytest.raises(DocumentError, match='refused'):
        publish(repository, target, b'corrupt', validate=reject)
    assert repository.snapshot(first.document_id).version == first
    replacement = publish(repository, target, b'replacement')
    assert publish(repository, target, b'replacement') == replacement
    for late in (initial, target):
        with pytest.raises(DocumentError, match='already been published'):
            publish(repository, late, b'late')
    assert repository.snapshot(first.document_id).data == b'replacement'


@pytest.mark.parametrize('existing', [False, True])
def test_two_writers_compare_and_swap_after_staging(tmp_path, repository, existing):
    collection = repository.create_collection()
    if existing:
        publish(repository, repository.prepare(collection, 'file'))
    other = SQLiteStore(tmp_path, 'reports', owner)
    ready = Barrier(2, timeout=10)

    def update(repo, data):
        target = repo.prepare(collection, 'file')
        try:
            return publish(repo, target, data, validate=lambda stream: ready.wait())
        except DocumentError as exc:
            return exc.code

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(update, (repository, other), (b'left', b'right')))
    assert results.count('changed') == 1
    doc, = repository.list()
    winner = repository.resolve(doc.document_id)
    assert winner in results
    assert repository.snapshot(doc.document_id).data == (b'left', b'right')[results.index(winner)]


def test_tombstone_fences_old_work_and_expires_on_restart(tmp_path, repository, monkeypatch):
    now = 100.0
    monkeypatch.setattr(store, 'time', SimpleNamespace(time=lambda: now))
    collection = repository.create_collection()
    initial = repository.prepare(collection, 'item')
    first = publish(repository, initial)
    pending = repository.prepare(collection, 'item')
    repository.delete(first.document_id)
    assert repository.list() == ()
    with pytest.raises(DocumentError):
        repository.prepare(collection, 'item')
    with pytest.raises(DocumentError):
        repository.snapshot(first.document_id)
    with pytest.raises(DocumentError):
        publish(repository, pending, b'late')
    now += 30 * 86400 - 1
    repository.cleanup()
    assert len(list(tmp_path.glob('*/blobs/*'))) == 1
    now += 1
    reopened = SQLiteStore(tmp_path, 'reports', owner)
    assert not list(tmp_path.glob('*/blobs/*'))
    with pytest.raises(DocumentError):
        publish(reopened, initial)
    fresh = publish(reopened, reopened.prepare(collection, 'item'))
    assert fresh.document_id != first.document_id


def test_expiry_keeps_blob_shared_with_current_parser(tmp_path):
    repository = SQLiteStore(tmp_path, 'reports', owner, retention_days=0)
    collection = repository.create_collection()
    publish(repository, repository.prepare(collection, 'file'))
    second = publish(repository, repository.prepare(collection, 'file'), profile='pdf-2')
    assert repository.snapshot(second.document_id).data == b'first'
    with repository.transaction() as db:
        assert db.execute('SELECT count(*) FROM versions').fetchone()[0] == 1
    repository.delete(second.document_id)
    assert not list(tmp_path.glob('*/blobs/*'))


async def test_library_resolves_a_quote_from_a_published_pdf(repository):
    pytest.importorskip('pypdfium2')
    pytest.importorskip('pypdf')
    from lumen.tests.documents.pdfs import line, make_pdf

    collection = repository.create_collection(Policy(assistant=True))
    first = publish(
        repository, repository.prepare(collection, 'file'), make_pdf(line('Revenue 28.4')),
        profile=DocumentLibrary.parser_profile(),
    )
    with DocumentLibrary(repository) as documents:
        page = await documents.read(first.document_id)
    anchor = page.resolve('28.4')
    assert (anchor.page, anchor.start, anchor.end) == (1, 8, 12)
    assert anchor.quads
    assert repository.resolve(
        anchor.document_id, version=anchor.version, extraction_id=anchor.extraction_id, assistant=True,
    ) == first


async def test_assistant_rechecks_policy_on_cache_hits_and_after_parsing(repository, monkeypatch):
    collection = repository.create_collection()
    first = publish(repository, repository.prepare(collection, 'file'))
    doc = first.document_id
    monkeypatch.setattr(library, '_profile', lambda: 'pdf-1')
    result = SimpleNamespace(text='found')
    parser = AsyncMock(return_value=result)
    monkeypatch.setattr(worker, 'read_page', parser)
    with DocumentLibrary(repository) as documents:
        assert await documents.list() == ()
        repository.set_policy(collection, Policy(assistant=True))
        assert await documents.list() == repository.list()
        snapshot = Mock(wraps=repository.snapshot)
        monkeypatch.setattr(repository, 'snapshot', snapshot)
        assert await documents.read(doc) is result
        assert await documents.read(doc) is result
        snapshot.assert_called_once_with(doc, assistant=True)
        parser.assert_awaited_once_with(b'first', doc, first.version, first.extraction_id, 1)
        repository.set_policy(collection, Policy())
        with pytest.raises(DocumentError):
            await documents.read(doc)
        snapshot.assert_called_once_with(doc, assistant=True)
        repository.set_policy(collection, Policy(assistant=True))
        parser.side_effect = lambda *args: repository.delete(doc)
        with pytest.raises(DocumentError):
            await documents.read(doc, 2)


async def test_library_rechecks_profile_if_replaced_before_snapshot(repository, monkeypatch):
    collection = repository.create_collection(Policy(assistant=True))
    first = publish(repository, repository.prepare(collection, 'file'))
    monkeypatch.setattr(library, '_profile', lambda: 'pdf-1')
    snapshot = repository.snapshot

    def replace_before_read(document_id, **kwargs):
        publish(repository, repository.prepare(collection, 'file'), profile='pdf-2')
        return snapshot(document_id, **kwargs)

    monkeypatch.setattr(repository, 'snapshot', replace_before_read)
    with DocumentLibrary(repository) as documents, pytest.raises(DocumentError) as error:
        await documents.read(first.document_id)
    assert error.value.code == 'changed'


async def test_library_never_relabels_a_different_parser(repository, monkeypatch):
    collection = repository.create_collection(Policy(assistant=True))
    first = publish(repository, repository.prepare(collection, 'file'))
    monkeypatch.setattr(library, '_profile', lambda: 'different')
    with DocumentLibrary(repository) as documents, pytest.raises(DocumentError, match='Reprocess'):
        await documents.read(first.document_id)


def test_transaction_handle_is_unusable_after_exit(repository):
    with repository.transaction() as db:
        db.execute('SELECT 1')
    with pytest.raises(sqlite3.ProgrammingError):
        db.execute('SELECT 1')


@pytest.mark.parametrize('statements', [
    ['CREATE TEMP TABLE scratch (x)'],
    ['create temporary table scratch (x)'],
    ['create temp view scratch as select 1'],
    ['create temp table base (x)', 'create temp trigger scratch after insert on base begin select 1; end'],
    ['cursor:CREATE TEMP TABLE scratch (x)'],
])
def test_pooled_connection_is_reset_between_transactions(repository, statements):
    with repository.transaction() as db:
        first = db._conn
        for sql in statements:
            if sql.startswith('cursor:'):
                db.cursor().execute(sql.removeprefix('cursor:'))
            else:
                db.execute(sql)
        db.create_function('leaked', 0, lambda: 1)
    with repository.transaction() as db:
        assert db._conn is first
        assert db.execute('SELECT name FROM sqlite_temp_master').fetchall() == []
        with pytest.raises(sqlite3.OperationalError):
            db.execute('SELECT leaked()')


def test_broken_connection_is_not_reused(repository):
    with pytest.raises(sqlite3.OperationalError):
        with repository.transaction() as db:
            broken = db._conn
            db.execute('SELECT * FROM missing_table')
    with repository.transaction() as db:
        assert db._conn is not broken
    with pytest.raises(sqlite3.ProgrammingError):
        broken.execute('SELECT 1')
