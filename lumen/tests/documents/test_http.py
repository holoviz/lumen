import os

from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("duckdb")

from lumen.documents import DocumentError, worker
from lumen.documents.connectors.base import ConnectionDenied, RemoteConnection
from lumen.documents.connectors.http import HTTPConnector
from lumen.documents.connectors.transport import OutboundPolicy, Transport
from lumen.documents.jobs import JobQueue, TransientError
from lumen.documents.sync import SyncJob
from lumen.flowdash import document_connections
from lumen.flowdash.add_documents import AddRemote
from lumen.flowdash.document_connections import (
    HTTP, PROVIDERS, DocumentConnections, RemoteCollection, RemoteSetup,
)
from lumen.flowdash.documents import ProjectDocuments, Scan
from lumen.flowdash.documents_ui import _ScanCard
from lumen.tests.documents.test_transport import (
    CDN, ORIGIN, PUBLIC, Wire,
)
from lumen.tests.flowdash import test_document_connections
from lumen.tests.flowdash._documents import (  # noqa: F401 (pytest fixtures)
    app, document_project, document_spec,
)

indexing = test_document_connections.indexing
setup = test_document_connections.setup

URL = ORIGIN + '/download?signature=private-canary'
PDF = 'Content-Type: application/pdf\r\n'
ETAG = 'ETag: "first"\r\n'
DATE = 'Last-Modified: Wed, 21 Oct 2015 07:28:00 GMT\r\n'


@pytest.fixture
def wire():
    return Wire()


@pytest.fixture
def approved(wire, monkeypatch):
    monkeypatch.setenv('LUMEN_DOCUMENT_HTTPS_ORIGINS', ORIGIN)
    monkeypatch.setattr(document_connections, 'OutboundPolicy', partial(
        OutboundPolicy, resolve=wire.resolve, connect=wire.connect,
    ))
    return wire


def source(wire, url=URL, *, token='', **options):
    policy = wire.policy(**options)
    return HTTPConnector(RemoteConnection(
        'id', {'endpoint': url}, lambda: {'token': token} if token else {}, lambda: policy.transport(url),
    ))


@pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')
async def test_conditional_sync_across_restarts_replaces_only_after_validation(wire, setup, indexing):
    def service():
        return DocumentConnections(setup.store, SimpleNamespace(directory=setup.path), HTTP, wire.policy())

    ref = service().save(setup.collection, {'endpoint': URL, 'token': 'private-canary'})
    clock = 0

    async def sync():
        connector = service().bind(setup.collection, ref)
        queue = JobQueue(setup.store, clock=lambda: clock)
        return await SyncJob(queue, setup.collection, connector, trusted=True).run()

    wire.reply(headers=PDF + ETAG + DATE, body=b'%PDF-old')
    assert (await sync()).ready == 1
    doc, = setup.store.list()
    assert doc.title == 'Remote document.pdf'
    assert not setup.store.list(assistant=True)
    assert b'Authorization: Bearer private-canary' in wire.request()
    old = setup.store.snapshot(doc.document_id)
    wire.reply('304 Not Modified')
    assert (await sync()).unchanged == 1
    assert b'If-None-Match: "first"' in wire.request(1)
    assert b'If-Modified-Since: Wed, 21 Oct 2015' in wire.request(1)
    assert worker.read_pages.await_count == 1
    wire.reply(headers='Content-Type: text/html\r\n', body=b'<img src="https://files.example.org">')
    assert (await sync()).state == 'failed'
    assert len(wire.writers) == 3
    assert setup.store.snapshot(doc.document_id) == old
    wire.reply(headers=PDF + 'Content-Length: 99\r\n', body=b'%PDF-interrupted')
    assert (await sync()).state == 'retrying'
    assert setup.store.snapshot(doc.document_id) == old
    clock += 300
    wire.reply(headers=PDF + DATE, body=b'%PDF-new')
    assert (await sync()).ready == 1
    assert setup.store.snapshot(doc.document_id).data == b'%PDF-new'
    with pytest.raises(DocumentError):
        setup.store.resolve(doc.document_id, version=old.version.version)
    wire.reply('304 Not Modified')
    assert (await sync()).unchanged == 1
    assert b'If-Modified-Since:' in wire.request(5) and b'If-None-Match:' not in wire.request(5)
    assert worker.read_pages.await_count == 2
    wire.reply('403 Forbidden')
    assert (await sync()).state == 'failed'
    assert not setup.store.list()
    with setup.store.transaction() as db:
        dump = '\n'.join(db.iterdump())
    assert all(value not in dump for value in (ORIGIN, 'private-canary', 'Wed, 21 Oct'))


@pytest.mark.parametrize('url', ['file:///report.pdf', 'ftp://files.example.org', PUBLIC, PUBLIC + '?signed=yes'])
async def test_no_credentials_to_blocked_or_public_origins(wire, url):
    with pytest.raises(ConnectionDenied):
        await source(wire, url, token='private', public_http=[PUBLIC]).list_page(None, 1)
    wire.connect.assert_not_called()


async def test_public_http_has_no_credentials_or_query(wire):
    connector = source(wire, PUBLIC, public_http=[PUBLIC])
    for _ in range(2):
        wire.reply(headers=PDF + ETAG, body=b'%PDF-public')
        await connector.list_page(None, 1)
    assert b'Authorization' not in wire.request(1) and b'If-None-Match' not in wire.request(1)


async def test_same_origin_redirect_drops_validators_and_refuses_304(wire):
    connector = source(wire)
    wire.reply(headers=PDF + ETAG + DATE, body=b'%PDF-test')
    await connector.list_page(None, 1)
    wire.reply('302 Found', 'Location: /other\r\n')
    wire.reply('304 Not Modified')
    with pytest.raises(DocumentError, match='complete PDF'):
        await connector.list_page(None, 1)
    assert wire.request(2).startswith(b'GET /other ')
    for header in (b'if-none-match:', b'if-modified-since:'):
        assert header in wire.request(1).lower()
        assert header not in wire.request(2).lower()


@pytest.mark.parametrize('modified', ['invalid', 'Wed, 21 Oct 2015 07:28:00 PST', 'Wed, 21 Oct 2015 07:28:00'])
async def test_only_utc_http_dates_are_reused(wire, modified):
    connector = source(wire)
    wire.reply(headers=PDF + f'Last-Modified: {modified}\r\n', body=b'%PDF-test')
    await connector.list_page(None, 1)
    wire.reply(headers=PDF, body=b'%PDF-test')
    await connector.list_page(None, 1)
    assert b'If-Modified-Since:' not in wire.request(1)


async def test_304_checks_type_but_ignores_length(wire):
    connector = source(wire)
    wire.reply(headers=PDF + ETAG, body=b'%PDF-test')
    first = await connector.list_page(None, 1)
    wire.reply('304 Not Modified', PDF + 'Content-Length: 0\r\n')
    assert await connector.list_page(None, 1) == first
    wire.reply('304 Not Modified', 'Content-Type: text/html\r\n')
    with pytest.raises(DocumentError, match='application/pdf'):
        await connector.list_page(None, 1)


async def test_redirect_is_guarded_and_never_adopts_another_resources_validator(wire):
    connector = source(wire, token='private')
    wire.reply('302 Found', f'Location: {CDN}/file\r\n')
    wire.reply(headers=PDF + ETAG, body=b'%PDF-test')
    await connector.list_page(None, 1)
    assert b'private' not in wire.request(1)
    wire.reply('302 Found', 'Location: https://unapproved.example.org/\r\n')
    with pytest.raises(ConnectionDenied):
        await connector.list_page(None, 1)
    assert b'If-None-Match' not in wire.request(2)
    assert len(wire.writers) == 3


@pytest.mark.parametrize(('status', 'headers', 'body', 'error'), [
    ('304 Not Modified', '', b'', DocumentError),
    ('206 Partial Content', PDF, b'%PDF-', DocumentError),
    ('404 Not Found', '', b'', ConnectionDenied),
    ('410 Gone', '', b'', ConnectionDenied),
    ('503 Busy', '', b'', TransientError),
    ('200 OK', PDF + 'Content-Length: 50\r\n', b'', DocumentError),
    ('200 OK', PDF + 'Content-Encoding: gzip\r\n', b'%PDF-', DocumentError),
    ('200 OK', PDF, b'%PDF-too-long', DocumentError),
    ('200 OK', PDF, b'not PDF', DocumentError),
    ('200 OK', PDF + 'Content-Length: 10\r\n', b'%PDF-', TransientError),
])
async def test_refuse_incomplete_over_limit_or_unexpected_responses(wire, status, headers, body, error):
    wire.reply(status, headers, body)
    with pytest.raises(error):
        await source(wire, max_bytes=10).list_page(None, 1)
    wire.writers[0].close.assert_called_once()


async def test_preflight_accepts_a_url_signed_only_for_get(wire, monkeypatch):
    original = Transport.open

    def signed(transport, method, url, **kwargs):
        if method == 'GET' and kwargs['headers'].get('Range') == 'bytes=0-0':
            wire.reply('206 Partial Content', PDF + 'Content-Range: bytes 0-0/10\r\nContent-Length: 1\r\n')
        else:
            wire.reply('403 Forbidden')
        return original(transport, method, url, **kwargs)

    monkeypatch.setattr(Transport, 'open', signed)
    assert await source(wire, max_bytes=10).estimate() == (1, 10)
    assert wire.request().startswith(b'GET /download?signature=private-canary ')
    wire.writers[0].close.assert_called_once()


@pytest.mark.parametrize('content_range', ['', 'bytes 1-1/9', 'bytes 0-0/*', 'bytes 0-0/0', 'bytes 0-0/11'])
async def test_preflight_requires_a_bounded_total_for_the_requested_range(wire, content_range):
    wire.reply('206 Partial Content', PDF + f'Content-Range: {content_range}\r\nContent-Length: 1\r\n')
    with pytest.raises(DocumentError):
        await source(wire, max_bytes=10).estimate()


@pytest.mark.parametrize('url', [URL, PUBLIC])
async def test_preflight_reads_only_headers_and_applies_limit(wire, url):
    connector = source(wire, url, public_http=[PUBLIC], max_bytes=10)
    wire.reply(headers=PDF + 'Content-Length: 10\r\n')
    assert await connector.estimate() == (1, 10)
    if url == PUBLIC:
        assert wire.request().startswith(b'HEAD ') and b'Range:' not in wire.request()
    else:
        assert wire.request().startswith(b'GET ') and b'Range: bytes=0-0' in wire.request()
    wire.reply(headers=PDF + 'Content-Length: 11\r\n')
    with pytest.raises(DocumentError) as error:
        await connector.estimate()
    assert error.value.code == 'limit'


@pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')
async def test_setup_requires_current_owner_and_fresh_estimate(project, setup, approved):
    wire = approved
    service = ProjectDocuments(project)
    reader = service.session(app('bob', admin=False, groups=('staff',)))
    assert not reader.library().providers
    denied = RemoteSetup(reader, 'http', {'endpoint': URL})
    with pytest.raises(ConnectionDenied):
        await denied.estimate()
    admin = app()
    owner = service.session(admin)
    for kind, values in [('unknown', {}), ('http', {'endpoint': URL, 'max_bytes': '9999999999'})]:
        with pytest.raises(ConnectionDenied):
            await RemoteSetup(owner, kind, values).estimate()
    draft = RemoteSetup(owner, 'http', {'endpoint': URL})
    with pytest.raises(ConnectionDenied):
        draft.save(0, False)
    wire.connect.assert_not_called()
    wire.reply(headers=PDF)
    assert await draft.estimate() == (1, None)
    admin.still_admin = lambda: False
    with pytest.raises(ConnectionDenied):
        draft.save(0, False)
    assert not service.session(app()).library().collections


@pytest.mark.parametrize('status', ['404 Not Found', '410 Gone'])
async def test_preview_names_a_missing_document_but_sync_hides_it(wire, status):
    wire.reply(status)
    with pytest.raises(DocumentError) as error:
        await source(wire).estimate()
    assert error.value.code == 'missing'
    wire.reply(status)
    with pytest.raises(ConnectionDenied):
        await source(wire).list_page(None, 1)


@pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')
async def test_setup_preview_reports_a_missing_document(project, setup, approved):
    owner = ProjectDocuments(project).session(app())
    approved.reply('404 Not Found')
    with pytest.raises(DocumentError) as error:
        await RemoteSetup(owner, 'http', {'endpoint': URL}).estimate()
    assert error.value.code == 'missing' and 'signature' not in str(error.value)


@pytest.mark.parametrize(('state', 'running', 'editable'), [
    ('complete', False, True), ('held_indexing', False, False), ('held_discovering', False, False),
    ('indexing', True, False),
])
def test_edit_is_offered_only_when_saving_can_start_a_sync(state, running, editable):
    remote = AddRemote(SimpleNamespace(session=None))
    remote.update(SimpleNamespace(providers=list(PROVIDERS), scans=[]))
    connection = RemoteCollection('http', 'Web PDF', 'ref', 0, 1)
    scan = Scan('c' * 32, 'Web PDF', state, 1, 0, 9, {}, running, remote=connection)
    card = _ScanCard(scan, lambda *args: None, remote)
    card.update(scan)
    assert card.edit.disabled is not editable
    remote.open(scan)
    assert remote.dialog.open is editable
    idle = Scan('c' * 32, 'Web PDF', 'complete', 1, 0, 9, {}, False, remote=connection)
    remote.open(idle)
    remote.update(SimpleNamespace(providers=list(PROVIDERS), scans=[scan]))
    assert remote.dialog.open is editable


@pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')
async def test_failed_connection_save_rolls_back_new_collection(project, setup, approved):
    owner = ProjectDocuments(project).session(app())
    draft = RemoteSetup(owner, 'http', {'endpoint': URL})
    approved.reply(headers=PDF)
    await draft.estimate()
    with patch.object(document_connections, '_seal', side_effect=ValueError), pytest.raises(ConnectionDenied):
        draft.save(0, False)
    assert not owner.library().collections


@pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')
async def test_only_save_needs_a_write_transaction_and_bind_keeps_owner_checks(project, setup, approved):
    service = ProjectDocuments(project)
    admin = app()
    owner = service.session(admin)
    draft = RemoteSetup(owner, 'http', {'endpoint': URL})
    approved.reply(headers=PDF)
    with patch.object(owner._store, 'transaction', wraps=owner._store.transaction) as transaction:
        await draft.estimate()
        key = draft.save(0, False)
        scan, = owner.library().scans
        bound = service._remotes.bind(owner._store, key, scan.remote)
        assert sum(call.kwargs.get('write', False) for call in transaction.call_args_list) == 1
    admin.still_admin = lambda: False
    with pytest.raises(ConnectionDenied):
        await bound.list_page(None, 1)
    assert len(approved.writers) == 1


@pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')
async def test_saved_schedule_survives_restart_and_stale_edits_are_refused(project, setup, approved):
    wire = approved
    service = ProjectDocuments(project)
    owner = service.session(app())
    values = {'endpoint': URL, 'token': 'private-canary'}
    draft = RemoteSetup(owner, 'http', values)
    wire.reply(headers=PDF)
    await draft.estimate()
    values['endpoint'] = ORIGIN + '/different'
    key = draft.save(3600, False)
    restarted = ProjectDocuments(project)
    assert restarted._due()[1] == {key}
    owner = restarted.session(app())
    scan, = owner.library().scans
    edits = [RemoteSetup(owner, 'http', {}, key, scan.remote) for _ in range(2)]
    for edit in edits:
        wire.reply(headers=PDF)
        await edit.estimate()
    assert all(wire.request(n) == wire.request() for n in (1, 2))
    assert edits[0].save(0, False) == key
    with pytest.raises(ConnectionDenied):
        edits[1].save(3600, False)
    assert not restarted._due()[1]


@pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')
async def test_range_uses_only_the_sealed_validator_after_restart(wire, setup):
    service = DocumentConnections(setup.store, SimpleNamespace(directory=setup.path), HTTP, wire.policy())
    ref = service.save(setup.collection, {'endpoint': URL})
    wire.reply(headers=PDF + ETAG, body=b'%PDF-test')
    item, = (await service.bind(setup.collection, ref).list_page(None, 1)).items
    assert 'first' not in item.validator
    wire.reply('206 Partial Content', PDF + ETAG + 'Content-Range: bytes 5-8/9\r\n', b'test')
    source = service.bind(setup.collection, ref)
    assert [part async for part in source.read_range(item, 5, 9)] == [b'test']
    assert b'If-Match: "first"' in wire.request(1)


async def test_bounded_range_checks_validator_and_position(wire):
    connector = source(wire)
    wire.reply(headers=PDF + ETAG, body=b'%PDF-test')
    item, = (await connector.list_page(None, 1)).items
    for start, stop in ((-1, 3), (2, 2), (5, 10)):
        with pytest.raises(DocumentError):
            await anext(connector.read_range(item, start, stop))
    assert len(wire.writers) == 1
    interval = 'Content-Range: bytes 5-8/9\r\n'
    wire.reply('206 Partial Content', PDF + ETAG + interval, b'test')
    assert [part async for part in connector.read_range(item, 5, 9)] == [b'test']
    assert b'If-Match: "first"' in wire.request(1) and b'Range: bytes=5-8' in wire.request(1)
    for headers in (ETAG + 'Content-Range: bytes 4-7/9\r\n', 'ETag: "new"\r\n' + interval):
        wire.reply('206 Partial Content', PDF + headers, b'test')
        with pytest.raises(DocumentError):
            await anext(connector.read_range(item, 5, 9))
