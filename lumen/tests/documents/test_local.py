import asyncio
import os

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lumen.documents import (
    DocumentError, DocumentLibrary, library, worker,
)
from lumen.documents.connectors import local

requires_posix = pytest.mark.skipif(os.name != 'posix', reason='Requires descriptor-relative directory opens')


def test_non_posix_fails_closed(monkeypatch, tmp_path):
    monkeypatch.setattr(local, 'os', SimpleNamespace(name='nt'))
    with pytest.raises(NotImplementedError, match='POSIX'):
        DocumentLibrary.from_folder(tmp_path)


@requires_posix
async def test_subfolder_globs_resume_across_pages(tmp_path):
    folder = tmp_path / 'reports'
    folder.mkdir()
    (tmp_path / 'a.pdf').touch()
    for name in ('a.pdf', 'b.pdf', 'c.pdf', 'd.PDF', 'e.txt'):
        (folder / name).touch()
    options = dict(subfolder='reports', globs=('[ac]*.pdf', '*.PDF'))
    with local.LocalConnector(tmp_path, **options) as source:
        first = await source.list_page(None, 1)
        assert [item.label for item in first.items] == ['a.pdf']
    with local.LocalConnector(tmp_path, **options) as reopened:
        last = await reopened.list_page(first.cursor, 2)
        assert last.complete and [item.label for item in last.items] == ['c.pdf', 'd.PDF']
        folder.rename(tmp_path / 'original')
        folder.mkdir()
        with pytest.raises(DocumentError, match='selected folder changed'):
            reopened.check_mount()


@requires_posix
def test_subfolder_rejects_a_nested_mount(tmp_path, monkeypatch):
    folder = tmp_path / 'reports'
    folder.mkdir()
    inode = folder.stat().st_ino
    stat = os.fstat

    def mounted(fd):
        info = stat(fd)
        return SimpleNamespace(st_dev=info.st_dev + 1) if info.st_ino == inode else info

    monkeypatch.setattr(local.os, 'fstat', mounted)
    with pytest.raises(DocumentError, match='nested mounts'):
        local.LocalConnector(tmp_path, subfolder='reports')


@requires_posix
async def test_cold_discovery_is_private_and_needs_no_parser(tmp_path, monkeypatch):
    for folder in ('draft', 'final'):
        directory = tmp_path / folder
        directory.mkdir()
        (directory / 'report.PDF').write_bytes(b'not yet parsed')
    (tmp_path / 'notes.txt').touch()

    def missing(name):
        raise library.PackageNotFoundError(name)

    monkeypatch.setattr(library, 'version', missing)
    with DocumentLibrary.from_folder(tmp_path) as first, DocumentLibrary.from_folder(tmp_path) as second:
        with monkeypatch.context() as patch:
            patch.setattr(os, 'fdopen', lambda *args: pytest.fail('Opened a PDF during discovery'))
            a, b = await first.list()
        assert a.title == b.title == 'report.PDF'
        assert a.document_id != b.document_id
        assert 'draft' not in repr(a)
        assert (a, b) == await first.list()
        with pytest.raises(DocumentError, match=r'lumen\[docs\]') as error:
            await first.read(a.document_id)
        assert error.value.code == 'missing_extra'
        for invalid in [a.document_id, '../draft/report.PDF', str(tmp_path / 'final/report.PDF'), 'https://example.org/a.pdf']:
            with pytest.raises(DocumentError) as error:
                await second.read(invalid)
            assert error.value.code == 'unavailable'
    first.close()
    with pytest.raises(DocumentError, match='closed'):
        await first.list()
    with pytest.raises(DocumentError, match='closed'):
        await first.read(a.document_id)
    with pytest.raises(DocumentError, match='closed'):
        await first.read(a.document_id, page=0)


@requires_posix
async def test_links_and_special_files_are_not_documents(tmp_path):
    outside = tmp_path / 'outside'
    outside.mkdir()
    pdf = outside / 'report.pdf'
    pdf.touch()
    root = tmp_path / 'root'
    root.mkdir()
    (root / 'dir').symlink_to(outside, target_is_directory=True)
    (root / 'file.pdf').symlink_to(pdf)
    (root / 'hard.pdf').hardlink_to(pdf)
    os.mkfifo(root / 'fifo.pdf')
    with DocumentLibrary.from_folder(root) as documents:
        assert await documents.list() == ()
    with pytest.raises(OSError):
        DocumentLibrary.from_folder(root / 'dir')
    with pytest.raises(ValueError):
        DocumentLibrary.from_folder(root / '..')


@requires_posix
@pytest.mark.parametrize('component', ['file', 'directory', 'fifo'])
async def test_swap_between_discovery_and_open_fails_closed(tmp_path, monkeypatch, component):
    root = tmp_path / 'root'
    inner = root / 'inner'
    inner.mkdir(parents=True)
    path = inner / 'report.pdf'
    path.write_bytes(b'local')
    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'report.pdf').write_bytes(b'other')
    snapshot = local._snapshot

    def swap(directory, parts, expected):
        monkeypatch.setattr(local, '_snapshot', snapshot)
        path.unlink()
        if component == 'directory':
            inner.rmdir()
            inner.symlink_to(outside, target_is_directory=True)
        elif component == 'file':
            path.symlink_to(outside / 'report.pdf')
        else:
            os.mkfifo(path)
        return snapshot(directory, parts, expected)

    monkeypatch.setattr(local, '_snapshot', swap)
    with DocumentLibrary.from_folder(root) as documents:
        doc, = await documents.list()
        with pytest.raises(DocumentError) as error:
            await documents.read(doc.document_id)
        assert error.value.code in ('changed', 'unavailable')


@requires_posix
async def test_library_stays_with_pinned_root(tmp_path):
    root = tmp_path / 'reports'
    root.mkdir()
    (root / 'first.pdf').touch()
    with DocumentLibrary.from_folder(root) as documents:
        root.rename(tmp_path / 'original')
        root.mkdir()
        (root / 'replacement.pdf').touch()
        doc, = await documents.list()
        assert doc.title == 'first.pdf'


@requires_posix
async def test_folder_limits_are_aggregate_and_rechecked_on_read(tmp_path):
    for i in range(10):
        with (tmp_path / f'{i}.pdf').open('wb') as stream:
            stream.truncate(1024 * 1024)
    with DocumentLibrary.from_folder(tmp_path) as documents:
        docs = await documents.list()
        assert len(docs) == 10
        with (tmp_path / '9.pdf').open('ab') as stream:
            stream.write(b'x')
        with pytest.raises(DocumentError, match='10 MiB'):
            await documents.read(docs[0].document_id)
        (tmp_path / '9.pdf').write_bytes(b'')
        (tmp_path / 'extra.pdf').touch()
        with pytest.raises(DocumentError, match='10 PDFs'):
            await documents.list()


@requires_posix
async def test_eviction_and_minimal_helper_environment(tmp_path, monkeypatch):
    helper = tmp_path / 'probe.py'
    helper.write_text(
        'import json, os, sys\n'
        'assert "LUMEN_TEST_PRIVATE" not in os.environ and sys.flags.isolated\n'
        'assert sys.stdin.buffer.read() == b"input"\n'
        'print(json.dumps(dict(page_count=17, media_box=[0,0,1,1], crop_box=[0,0,1,1], '
        'rotation=0, user_unit=1, text="", boxes=[], status="empty")))\n'
    )
    monkeypatch.setenv('LUMEN_TEST_PRIVATE', 'do not inherit')
    monkeypatch.setattr(worker, '_HELPER', helper)
    monkeypatch.setattr(library, '_profile', lambda: 'test')
    (tmp_path / 'report.pdf').write_bytes(b'input')
    with DocumentLibrary.from_folder(tmp_path) as documents:
        doc, = await documents.list()
        first = await documents.read(doc.document_id)
        for number in range(2, 18):
            await documents.read(doc.document_id, number)
        reloaded = await documents.read(doc.document_id)
        assert reloaded == first and reloaded is not first


@requires_posix
async def test_character_budget_evicts_least_recently_read_page(tmp_path, monkeypatch):
    (tmp_path / 'report.pdf').write_bytes(b'input')
    monkeypatch.setattr(library, '_profile', lambda: 'test')
    read_page = AsyncMock(return_value=SimpleNamespace(text='x' * 50_000))
    monkeypatch.setattr(worker, 'read_page', read_page)
    with DocumentLibrary.from_folder(tmp_path) as documents:
        doc, = await documents.list()
        for number in [1, 2, 1, 3, 1, 2]:
            await documents.read(doc.document_id, number)
    assert [call.args[-1] for call in read_page.await_args_list] == [1, 2, 3, 2]


@requires_posix
@pytest.mark.parametrize('action', ['cancel', 'timeout', 'overflow', 'close'])
async def test_reap_helper(tmp_path, monkeypatch, action):
    helper = tmp_path / 'slow.py'
    helper.write_text(
        'import sys, time\nsys.stdin.buffer.read()\n'
        + ('sys.stdout.buffer.write(b"x" * 1000000)\n' if action == 'overflow' else '')
        + 'time.sleep(120)\n'
    )
    (tmp_path / 'report.pdf').write_bytes(b'input')
    monkeypatch.setattr(worker, '_HELPER', helper)
    monkeypatch.setattr(worker, '_MAX_OUTPUT', 1024)
    monkeypatch.setattr(worker, '_TIMEOUT', 0.1 if action == 'timeout' else 5)
    monkeypatch.setattr(library, '_profile', lambda: 'test')
    spawned = asyncio.get_running_loop().create_future()
    create = asyncio.create_subprocess_exec

    async def record(*args, **kwargs):
        process = await create(*args, **kwargs)
        read = process.stdout.read

        async def bounded_read(n=-1):
            assert 0 < n <= 65536
            return await read(n)

        monkeypatch.setattr(process.stdout, 'read', bounded_read)
        spawned.set_result(process)
        return process

    monkeypatch.setattr(asyncio, 'create_subprocess_exec', record)
    with DocumentLibrary.from_folder(tmp_path) as documents:
        doc, = await documents.list()
        task = asyncio.create_task(documents.read(doc.document_id))
        process = await spawned
        if action in ('cancel', 'close'):
            if action == 'cancel':
                waiting = asyncio.Event()
                resume = asyncio.Event()
                reaped = asyncio.Event()
                wait = process.wait

                async def wait_for_exit():
                    waiting.set()
                    await resume.wait()
                    code = await wait()
                    reaped.set()
                    return code

                monkeypatch.setattr(process, 'wait', wait_for_exit)
                task.cancel()
                await asyncio.wait_for(waiting.wait(), timeout=5)
                task.cancel()
                resume.set()
            else:
                documents.close()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            with pytest.raises(DocumentError) as error:
                await task
            assert error.value.code == ('output_limit' if action == 'overflow' else 'timeout')
        assert process.returncode is not None
        if action == 'cancel':
            assert reaped.is_set()
            monkeypatch.setattr(asyncio, 'create_subprocess_exec', create)
            helper.write_text(
                'import json, sys\nsys.stdin.buffer.read()\n'
                'print(json.dumps(dict(page_count=1, media_box=[0,0,1,1], crop_box=[0,0,1,1], '
                'rotation=0, user_unit=1, text="A", boxes=[[0,0,1,1]], status="ok")))\n'
            )
            assert (await documents.read(doc.document_id)).text == 'A'
