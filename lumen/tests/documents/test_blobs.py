import os
import sqlite3

from io import BytesIO
from pathlib import Path
from uuid import uuid4

import pytest

from lumen.documents import DocumentError, blobs
from lumen.documents.policy import Access
from lumen.documents.store import SQLiteStore

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')


def owner(*args):
    return Access('Alice', True)


def test_scoped_private_paths_never_use_display_names_or_provider_keys(tmp_path):
    with pytest.raises(ValueError, match='static'):
        SQLiteStore(tmp_path / 'public' / 'state', 'project', owner, static_roots=(tmp_path / 'public',))
    with pytest.raises(ValueError, match='absolute local'):
        SQLiteStore('s3://bucket', 'project', owner)
    store = SQLiteStore(tmp_path, '../project', owner)
    target = store.prepare(store.create_collection(), '../../external')
    store.publish(target, BytesIO(b'ok'), title='../../name', parser_profile='pdf-1')
    path, = tmp_path.glob('*/blobs/*')
    project = path.parent.parent
    for private in (project, project / 'initialize.lock', path.parent, path):
        assert private.stat().st_mode & 0o077 == 0
    assert path.read_bytes() == b'ok'
    assert len(path.name) == 32
    path.parent.chmod(0o755)
    with pytest.raises(ValueError, match='private'):
        SQLiteStore(tmp_path, '../project', owner)


@pytest.mark.parametrize('static_roots', ['static', b'static', Path('static')])
def test_static_roots_requires_a_collection(tmp_path, static_roots):
    with pytest.raises(TypeError, match='static_roots'):
        SQLiteStore(tmp_path, 'reports', owner, static_roots=static_roots)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('project', [None, 42, '  '])
def test_project_requires_a_nonblank_name(tmp_path, project):
    with pytest.raises(ValueError, match='project'):
        SQLiteStore(tmp_path, project, owner)


@pytest.mark.parametrize('component', ['.', 'blobs'])
def test_private_directories_cannot_be_symlinks(tmp_path, component):
    directory = blobs.project_directory(tmp_path, 'reports', ()) / component
    moved = directory.rename(tmp_path / 'moved')
    directory.symlink_to(moved, target_is_directory=True)
    with pytest.raises(ValueError, match='private'):
        SQLiteStore(tmp_path, 'reports', owner)


@pytest.mark.parametrize(('payload', 'code'), [(b'', 'empty'), (b'x' * 100, 'limit')])
def test_bounded_streaming_discards_failed_staging(tmp_path, payload, code):
    store = SQLiteStore(tmp_path, 'reports', owner, max_bytes=4)
    source = BytesIO(payload)
    target = store.prepare(store.create_collection(), 'file')
    with pytest.raises(DocumentError) as exc:
        store.publish(target, source, title='report', parser_profile='pdf-1')
    assert exc.value.code == code
    assert source.tell() <= 5
    assert store.list() == ()
    assert not list(tmp_path.glob('*/blobs/*'))


def test_incomplete_stream_cannot_publish_partial_bytes(tmp_path):
    class Interrupted(BytesIO):
        def read(self, size):
            return super().read(size) or None

    store = SQLiteStore(tmp_path, 'reports', owner)
    target = store.prepare(store.create_collection(), 'file')
    with pytest.raises(BlockingIOError):
        store.publish(target, Interrupted(b'partial'), title='partial', parser_profile='pdf-1')
    assert not store.list()
    assert not list(tmp_path.glob('*/blobs/*'))


def test_damaged_blob_cannot_resolve_as_the_original_bytes(tmp_path):
    store = SQLiteStore(tmp_path, 'reports', owner)
    target = store.prepare(store.create_collection(), 'file')
    first = store.publish(target, BytesIO(b'ok'), title='report', parser_profile='pdf-1')
    path, = tmp_path.glob('*/blobs/*')
    path.write_bytes(b'no')
    with pytest.raises(DocumentError):
        store.snapshot(first.document_id)


def test_restart_after_rename_before_pointer_commit(tmp_path):
    store = SQLiteStore(tmp_path, 'reports', owner)
    collection = store.create_collection()
    first = store.publish(store.prepare(collection, 'file'), BytesIO(b'ok'), title='old', parser_profile='pdf-1')
    with store.transaction(write=True) as db:
        db.execute("""
            CREATE TRIGGER interrupt BEFORE UPDATE OF current_version ON documents
            BEGIN SELECT RAISE(ABORT, 'interrupted'); END
        """)
    with pytest.raises(sqlite3.IntegrityError, match='interrupted'):
        store.publish(store.prepare(collection, 'file'), BytesIO(b'new'), title='new', parser_profile='pdf-1')
    assert sorted(p.read_bytes() for p in tmp_path.glob('*/blobs/*')) == [b'new', b'ok']
    reopened = SQLiteStore(tmp_path, 'reports', owner)
    assert [p.read_bytes() for p in tmp_path.glob('*/blobs/*')] == [b'ok']
    assert reopened.snapshot(first.document_id).version == first
    assert reopened.list()[0].title == 'old'


def test_restart_sweeps_abandoned_staging_but_not_inflight_rename(tmp_path):
    SQLiteStore(tmp_path, 'reports', owner)
    directory, = tmp_path.glob('*/blobs')
    abandoned = directory / f'{uuid4().hex}.part'
    abandoned.touch()
    unrelated = directory / 'other'
    unrelated.touch()
    with blobs.stage(directory, BytesIO(b'active'), 6) as staged:
        SQLiteStore(tmp_path, 'reports', owner)
        assert not abandoned.exists()
        assert staged.path.read_bytes() == b'active'
        installed = directory / staged.install()
        SQLiteStore(tmp_path, 'reports', owner)
        assert installed.read_bytes() == b'active'
    SQLiteStore(tmp_path, 'reports', owner)
    assert not installed.exists()
    assert unrelated.exists()
