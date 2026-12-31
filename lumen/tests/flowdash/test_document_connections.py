import json
import logging
import os
import traceback

from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from panel_flowdash import secret_store

from lumen.documents import library, worker
from lumen.documents.connectors.base import (
    ConnectionDenied, Listing, RemoteItem,
)
from lumen.documents.connectors.transport import OutboundPolicy
from lumen.documents.jobs import JobQueue, TransientError
from lumen.documents.models import DocumentError, Version
from lumen.documents.policy import Access
from lumen.documents.store import SQLiteStore
from lumen.documents.sync import SyncJob
from lumen.flowdash import audit
from lumen.flowdash.connectors import SECRET_ENV_VARS_ENV, Connector, Field
from lumen.flowdash.document_connections import DocumentConnections
from lumen.flowdash.redact import redact_spec
from lumen.tests.documents._helpers import Folder, page

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')
ORIGIN = 'https://files.example.org'
OTHER = 'https://other.example.org'
CANARY = 'private-canary'
ENV = 'FLOWDASH_CONNECTOR_DOCUMENT_TOKEN'
LOCATION = dict(host='host', bucket='bucket', account='account', tenant='tenant', endpoint=ORIGIN + '/' + CANARY)
VALUES = dict(LOCATION, token=CANARY)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    if not secret_store.encryption_available():
        pytest.skip('Requires cryptography')
    monkeypatch.setenv(secret_store.KEY_ENV, secret_store.fernet_key())
    monkeypatch.setenv(SECRET_ENV_VARS_ENV, 'FLOWDASH_CONNECTOR_*')
    trail = Mock()
    monkeypatch.setattr(audit, 'trail_for', lambda _: trail)
    store = SQLiteStore(tmp_path, 'project', lambda *_: Access('Alice', write=True))
    provider = Mock(side_effect=Provider)
    connector = Connector(
        'remote', 'Remote', tuple(Field(key, key) for key in LOCATION) + (Field('token', 'Token', secret=True),),
        provider, lambda _: 'Remote',
    )
    project = SimpleNamespace(directory=tmp_path)
    policy = OutboundPolicy(https=[ORIGIN, OTHER], public_http=['http://public.example.org'])

    def connections(repository=store, spec=connector, **kwargs):
        return DocumentConnections(repository, project, spec, policy, **kwargs)

    return SimpleNamespace(
        store=store, collection=store.create_collection(), connections=connections, spec=connector,
        provider=provider, trail=trail, path=tmp_path,
    )


@pytest.fixture
def indexing(setup, monkeypatch):
    with setup.store.transaction() as db:
        if not db.execute("SELECT 1 FROM pragma_module_list WHERE name='fts5'").fetchone():
            pytest.skip('SQLite lacks FTS5')

    async def read(data, doc, version, extraction, number):
        return page(Version(doc, version, extraction, 'test'), data.decode(), number)

    async def read_pages(data, doc, version, extraction, numbers=None):
        return [await read(data, doc, version, extraction, n) for n in (numbers or [1])]

    monkeypatch.setattr(library, '_profile', lambda: 'test')
    monkeypatch.setattr(worker, '_parse', AsyncMock(return_value=b'{"pages":1}'))
    monkeypatch.setattr(worker, 'read_page', read)
    monkeypatch.setattr(worker, 'read_pages', AsyncMock(side_effect=read_pages))


def test_save_requires_operator_key_and_allowed_references(setup, monkeypatch):
    service = setup.connections()
    with pytest.raises(ConnectionDenied):
        service.save(setup.collection, dict(VALUES, token='${DISALLOWED}'))
    monkeypatch.delenv(secret_store.KEY_ENV)
    with pytest.raises(ConnectionDenied):
        service.save(setup.collection, VALUES)
    setup.provider.assert_not_called()


@pytest.mark.parametrize('name', LOCATION)
def test_location_edit_cannot_reuse_credentials(setup, name):
    service = setup.connections()
    ref = service.save(setup.collection, VALUES)
    edited = dict(LOCATION, **{name: OTHER if name == 'endpoint' else 'new'})
    with pytest.raises(ConnectionDenied):
        service.save(setup.collection, edited, replaces=ref)
    replacement = service.save(setup.collection, dict(edited, token='replacement'), replaces=ref)
    assert replacement != ref
    with pytest.raises(ConnectionDenied):
        service.describe(setup.collection, ref)
    assert service.describe(setup.collection, replacement) == {'source_id': replacement, 'kind': 'remote'}


def test_wrong_connector_kind_is_refused_before_decryption(setup, monkeypatch):
    ref = setup.connections().save(setup.collection, VALUES)
    other = setup.connections(spec=replace(setup.spec, name='other'))
    decrypt = Mock()
    monkeypatch.setattr(secret_store, 'resolve_secret', decrypt)
    for lookup in (other.describe, other.bind):
        with pytest.raises(ConnectionDenied):
            lookup(setup.collection, ref)
    decrypt.assert_not_called()


async def test_location_uses_active_fields_and_choice_defaults(setup, indexing):
    fields = (
        *setup.spec.fields,
        Field('mode', 'Mode', options={'Default': 'default', 'Custom': 'custom'}),
        Field('region', 'Region', when=('mode', 'custom')),
    )
    service = setup.connections(spec=replace(setup.spec, fields=fields))
    ref = service.save(setup.collection, VALUES)
    SyncJob(JobQueue(setup.store), setup.collection, service.bind(setup.collection, ref), trusted=True)
    edit = dict(LOCATION, mode='default', region='inactive')
    assert service.save(setup.collection, edit, replaces=ref) == ref
    await service.bind(setup.collection, ref).list_page(None, 1)
    connection, = setup.provider.call_args.args
    assert connection.location == dict(LOCATION, mode='default')
    assert connection.credentials() == {'token': CANARY}
    with pytest.raises(ConnectionDenied):
        service.save(setup.collection, dict(edit, mode='custom'), replaces=ref)


async def test_environment_reference_survives_masked_edit_but_not_revocation(setup, monkeypatch):
    service = setup.connections()
    monkeypatch.setenv(ENV, 'first')
    ref = service.save(setup.collection, dict(LOCATION, token='${' + ENV + '}'))
    assert service.save(setup.collection, LOCATION, replaces=ref) == ref
    await service.bind(setup.collection, ref).list_page(None, 1)
    connection, = setup.provider.call_args.args
    assert connection.credentials() == {'token': 'first'}
    monkeypatch.setenv(ENV, 'second')
    assert connection.credentials() == {'token': 'second'}
    monkeypatch.setenv(ENV, '')
    with pytest.raises(ConnectionDenied):
        connection.credentials()
    monkeypatch.setenv(ENV, 'third')
    monkeypatch.setenv(SECRET_ENV_VARS_ENV, '')
    with pytest.raises(ConnectionDenied):
        connection.credentials()


async def test_restart_round_trip_only_opaque_handles_leave_the_worker(setup, indexing, caplog):
    caplog.set_level(logging.DEBUG)
    service = setup.connections()
    ref = service.save(setup.collection, VALUES)
    source = service.bind(setup.collection, ref)
    page = await source.list_page(None, 1)
    item, = page.items
    assert item.content_hash and CANARY not in item.content_hash
    connection, = setup.provider.call_args.args
    assert connection.location == LOCATION
    assert connection.credentials() == {'token': CANARY}
    assert connection.transport() is not None
    store = SQLiteStore(setup.path, 'project', lambda *_: Access('Alice', write=True))
    restarted = setup.connections(store)
    bound = restarted.bind(setup.collection, ref)
    assert (await bound.list_page(page.cursor, 1)).complete
    assert await bound.stat(item) == item
    assert [chunk async for chunk in bound.stream(item, 4)] == [b'data']
    assert setup.provider.call_args.args[0].credentials() == {'token': CANARY}
    card = restarted.describe(setup.collection, ref)
    assert card == {'kind': 'remote', 'source_id': ref}
    diagnostics = redact_spec({'nested': {'document_connections': {'url': LOCATION['endpoint'], 'token': CANARY}}})
    job = SyncJob(JobQueue(store), setup.collection, bound, trusted=True)
    assert (await job.run()).ready == 1
    with store.transaction() as db:
        for table in ('sync_work', 'sync_cursors', 'sync_manifest', 'documents'):
            assert db.execute(f'SELECT count(*) FROM {table}').fetchone()[0] == 1
        saved = list(db.iterdump())
    for sink in (json.dumps(card), repr(diagnostics), repr(job.progress()), repr(connection),
                 repr(bound), repr(asdict(page)), repr(saved), repr(setup.trail.mock_calls), caplog.text):
        assert CANARY not in sink and ORIGIN not in sink
    assert page.cursor not in repr(card) + repr(setup.trail.mock_calls)
    setup.trail.record.assert_called_once_with(
        'data_access', person=None, source='documents', action='connection_saved', resource_id=ref,
    )


async def test_secret_store_exception_is_private(setup, monkeypatch, caplog):
    service = setup.connections()
    ref = service.save(setup.collection, VALUES)
    monkeypatch.setattr(secret_store, 'resolve_secret', Mock(side_effect=secret_store.SecretError(CANARY)))
    with pytest.raises(ConnectionDenied) as err:
        await service.bind(setup.collection, ref).list_page(None, 1)
    assert err.value.__context__ is None
    assert CANARY not in caplog.text + ''.join(traceback.format_exception(err.value))
    setup.provider.assert_not_called()


async def test_lost_key_denies_the_job_instead_of_returning_empty_results(setup, monkeypatch):
    service = setup.connections()
    ref = service.save(setup.collection, VALUES)
    monkeypatch.setenv(secret_store.KEY_ENV, secret_store.fernet_key())
    source = service.bind(setup.collection, ref)
    with pytest.raises(ConnectionDenied):
        await source.list_page(None, 1)
    setup.provider.assert_not_called()


async def test_repeated_cursor_survives_restart_but_not_credential_rotation(setup):
    service = setup.connections()
    ref = service.save(setup.collection, VALUES)
    source = service.bind(setup.collection, ref)
    page = await source.list_page(None, 1)
    assert (await setup.connections().bind(setup.collection, ref).list_page(None, 1)).cursor == page.cursor
    service.save(setup.collection, dict(VALUES, token='new'), replaces=ref)
    with pytest.raises(ConnectionDenied):
        await service.bind(setup.collection, ref).list_page(page.cursor, 1)


@pytest.mark.parametrize('label', [
    LOCATION['endpoint'], 'report.pdf?token=' + CANARY, 'report.pdf#token=' + CANARY, 'report.pdf#path/' + CANARY,
])
async def test_provider_link_is_never_an_assistant_title(setup, label):
    service = setup.connections()
    ref = service.save(setup.collection, VALUES)

    class Links(Provider):
        async def list_page(self, cursor, limit):
            return Listing((RemoteItem('id', label, 4, 'application/pdf', 'v1'),), complete=True)

    setup.provider.side_effect = Links
    page = await service.bind(setup.collection, ref).list_page(None, 1)
    assert page.items[0].label == 'Document'


async def test_owner_access_and_configuration_checked_again_at_use(setup):
    service = setup.connections()
    ref = service.save(setup.collection, VALUES)
    other = setup.store.with_access(lambda *_: Access('Bob', write=True))
    with pytest.raises(ConnectionDenied):
        setup.connections(other).describe(setup.collection, ref)
    with pytest.raises(ConnectionDenied):
        service.describe(setup.store.create_collection(), ref)
    source = service.bind(setup.collection, ref)
    await source.list_page(None, 1)
    connection, = setup.provider.call_args.args
    service.save(setup.collection, dict(VALUES, token='rotated'), replaces=ref)
    with pytest.raises(ConnectionDenied):
        connection.credentials()
    with pytest.raises(ConnectionDenied):
        connection.transport()


async def test_no_default_identity_or_credentials_on_public_http(setup, monkeypatch):
    monkeypatch.setenv('AWS_ACCESS_KEY_ID', CANARY)
    service = setup.connections()
    with pytest.raises(ConnectionDenied):
        service.save(setup.collection, LOCATION, use_identity=True)
    with pytest.raises(ConnectionDenied):
        service.save(setup.collection, dict(VALUES, endpoint='http://public.example.org'))
    with pytest.raises(ConnectionDenied):
        service.save(setup.collection, dict(VALUES, endpoint='https://unapproved.example.org'))
    ref = service.save(setup.collection, LOCATION)
    await service.bind(setup.collection, ref).list_page(None, 1)
    assert setup.provider.call_args.args[0].credentials() == {}
    identity = Mock(return_value={'token': 'scoped'})
    allowed = setup.connections(identity=identity)
    ref = allowed.save(setup.collection, LOCATION, replaces=ref, use_identity=True)
    await allowed.bind(setup.collection, ref).list_page(None, 1)
    assert setup.provider.call_args.args[0].credentials() == {'token': 'scoped'}
    identity.assert_called_once_with(LOCATION)
    with pytest.raises(ConnectionDenied):
        await service.bind(setup.collection, ref).list_page(None, 1)


async def test_switch_from_stored_credentials_to_operator_identity(setup, indexing):
    service = setup.connections(identity=lambda _: {'token': 'scoped'})
    ref = service.save(setup.collection, VALUES)
    SyncJob(JobQueue(setup.store), setup.collection, service.bind(setup.collection, ref), trusted=True)
    with pytest.raises(ConnectionDenied):
        service.save(setup.collection, dict(LOCATION, bucket='other'), replaces=ref, use_identity=True)
    with pytest.raises(ConnectionDenied):
        service.save(setup.collection, VALUES, replaces=ref, use_identity=True)
    assert service.save(setup.collection, LOCATION, replaces=ref, use_identity=True) == ref
    await service.bind(setup.collection, ref).list_page(None, 1)
    assert setup.provider.call_args.args[0].credentials() == {'token': 'scoped'}


@pytest.mark.parametrize('where', ['stat', 'stream'])
@pytest.mark.parametrize('denial', [PermissionError, ConnectionDenied])
async def test_sync_hides_only_the_denied_scope(setup, indexing, where, denial):
    folder = Folder()
    folder.put('first', b'first')
    folder.put('second', b'second')
    setup.provider.side_effect = lambda _: folder
    service = setup.connections()
    ref = service.save(setup.collection, VALUES)
    bound = service.bind(setup.collection, ref)
    job = SyncJob(JobQueue(setup.store), setup.collection, bound, trusted=True)
    assert (await job.run()).ready == 2
    folder.put('first', b'changed', 'v2')
    error = PermissionError(CANARY) if denial is PermissionError else ConnectionDenied()
    if where == 'stat':
        folder.stat = AsyncMock(side_effect=[error, folder.items['second']])
    else:
        folder.failures['first'] = error
    result = await job.run()
    assert result.state == 'failed'
    if denial is PermissionError:
        assert result.unchanged == result.failed == 1
        assert [doc.title for doc in setup.store.list()] == ['second.pdf']
    else:
        assert not setup.store.list()


async def test_failed_build_does_not_pin_revision_or_look_like_item_denial(setup):
    service = setup.connections()
    ref = service.save(setup.collection, VALUES)
    item, = (await service.bind(setup.collection, ref).list_page(None, 1)).items
    bound = service.bind(setup.collection, ref)
    setup.provider.side_effect = PermissionError(CANARY)
    with pytest.raises(ConnectionDenied) as err:
        await bound.stat(item)
    assert err.value.__context__ is None
    service.save(setup.collection, dict(VALUES, token='new'), replaces=ref)
    setup.provider.side_effect = Provider
    await bound.list_page(None, 1)
    assert setup.provider.call_args.args[0].credentials() == {'token': 'new'}


async def test_item_errors_preserve_scope_and_limits_without_provider_details(setup, monkeypatch):
    service = setup.connections()
    bound = service.bind(setup.collection, service.save(setup.collection, VALUES))
    item, = (await bound.list_page(None, 1)).items
    monkeypatch.setattr(Provider, 'stat', AsyncMock(side_effect=PermissionError(CANARY)))
    with pytest.raises(PermissionError, match=r'^Document access denied.$') as err:
        await bound.stat(item)
    assert err.value.__context__ is None
    with pytest.raises(DocumentError) as limit:
        await anext(bound.stream(item, 3))
    assert limit.value.code == 'limit'
    monkeypatch.setattr(Provider, 'list_page', AsyncMock(side_effect=PermissionError(CANARY)))
    with pytest.raises(ConnectionDenied) as listing:
        await bound.list_page(None, 1)
    assert listing.value.__context__ is None


@pytest.mark.parametrize(('error', 'expected'), [
    (PermissionError(CANARY), ConnectionDenied), (RuntimeError(CANARY), DocumentError),
    (DocumentError(CANARY, CANARY), DocumentError), (TransientError(5), TransientError),
    (DocumentError('redirect', CANARY), DocumentError), (DocumentError('limit', CANARY), DocumentError),
])
async def test_untrusted_provider_exception_never_reaches_diagnostics(setup, error, expected, caplog):
    service = setup.connections()
    ref = service.save(setup.collection, VALUES)
    setup.provider.side_effect = error
    with pytest.raises(expected) as info:
        await service.bind(setup.collection, ref).list_page(None, 1)
    assert info.value.__context__ is None
    assert CANARY not in ''.join(traceback.format_exception(info.value)) + caplog.text + repr(setup.trail.mock_calls)
    if isinstance(error, TransientError):
        assert info.value.retry_after == 5
    if isinstance(error, DocumentError):
        assert info.value.code == ('unavailable' if error.code == CANARY else error.code)


class Provider:
    def __init__(self, connection):
        self.connection = connection
        self.source_id = connection.source_id

    async def list_page(self, cursor, limit):
        if cursor:
            assert cursor == 'cursor-' + CANARY
            return Listing((), complete=True)
        item = RemoteItem('id-' + CANARY, 'Report.pdf', 4, 'application/pdf', 'etag-' + CANARY,
                          locator=LOCATION['endpoint'], content_hash='hash-' + CANARY)
        return Listing((item,), 'cursor-' + CANARY)

    async def stat(self, item):
        assert item.locator == LOCATION['endpoint']
        return item

    async def stream(self, item, max_bytes):
        assert item.external_id == 'id-' + CANARY
        yield b'data'
