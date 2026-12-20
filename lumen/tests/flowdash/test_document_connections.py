import json
import logging
import os
import traceback

from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from panel_flowdash import secret_store

from lumen.documents.connectors.base import (
    ConnectionDenied, Listing, RemoteItem,
)
from lumen.documents.connectors.transport import OutboundPolicy
from lumen.documents.jobs import JobQueue, TransientError
from lumen.documents.models import DocumentError
from lumen.documents.policy import Access
from lumen.documents.store import SQLiteStore
from lumen.documents.sync import SyncJob
from lumen.flowdash import audit
from lumen.flowdash.connectors import SECRET_ENV_VARS_ENV, Connector, Field
from lumen.flowdash.document_connections import DocumentConnections
from lumen.flowdash.redact import redact_spec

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

    def connections(repository=store, **kwargs):
        return DocumentConnections(repository, project, connector, policy, **kwargs)

    return SimpleNamespace(
        store=store, collection=store.create_collection(), connections=connections,
        provider=provider, trail=trail, path=tmp_path,
    )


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


async def test_restart_round_trip_only_opaque_handles_leave_the_worker(setup, caplog):
    caplog.set_level(logging.DEBUG)
    service = setup.connections()
    ref = service.save(setup.collection, VALUES)
    source = service.bind(setup.collection, ref)
    page = await source.list_page(None, 1)
    item, = page.items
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
    with store.transaction() as db:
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


async def test_provider_link_is_never_an_assistant_title(setup):
    service = setup.connections()
    ref = service.save(setup.collection, VALUES)

    class Links(Provider):
        async def list_page(self, cursor, limit):
            return Listing((RemoteItem('id', LOCATION['endpoint'], 4, 'application/pdf', 'v1'),), complete=True)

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


@pytest.mark.parametrize(('error', 'expected'), [
    (PermissionError(CANARY), ConnectionDenied), (RuntimeError(CANARY), DocumentError),
    (DocumentError(CANARY, CANARY), DocumentError), (TransientError(5), TransientError),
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


class Provider:
    def __init__(self, connection):
        self.connection = connection
        self.source_id = connection.source_id

    async def list_page(self, cursor, limit):
        if cursor:
            assert cursor == 'cursor-' + CANARY
            return Listing((), complete=True)
        item = RemoteItem('id-' + CANARY, 'Report.pdf', 4, 'application/pdf', 'etag-' + CANARY, locator=LOCATION['endpoint'])
        return Listing((item,), 'cursor-' + CANARY)

    async def stat(self, item):
        assert item.locator == LOCATION['endpoint']
        return item

    async def stream(self, item, max_bytes):
        assert item.external_id == 'id-' + CANARY
        yield b'data'
