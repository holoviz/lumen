"""Server-only connections for owner-scoped document sync jobs.

Register a provider in server code, not in the table source registry. Its
Connector.build accepts a RemoteConnection and returns a StorageConnector.
Never put either object in an editor context, browser model or agent tool.
"""

import asyncio
import hashlib
import json
import sqlite3

from collections.abc import Callable, Mapping
from contextlib import aclosing
from dataclasses import asdict, replace
from functools import wraps
from types import MappingProxyType
from uuid import uuid4

from panel_flowdash import secret_store

from ..documents.connectors.base import (
    ConnectionDenied, Listing, RemoteConnection, RemoteItem, StorageConnector,
)
from ..documents.connectors.transport import OutboundPolicy
from ..documents.extractors.base import mime_type
from ..documents.jobs import TransientError
from ..documents.models import DocumentError
from ..documents.store import SQLiteStore
from .audit import record_document
from .connectors import (
    Connector, masked, resolved_values, reuse_secrets, stored_values,
)


def _private(operation):
    """Keep even __context__ free of secret store and identity provider errors."""
    @wraps(operation)
    def guarded(*args, **kwargs):
        try:
            return operation(*args, **kwargs)
        except sqlite3.OperationalError:
            error = TransientError()
        except Exception:  # cleanup: ignore[blind-except] No credential or policy diagnostics outside the worker.
            error = ConnectionDenied()
        raise error
    return guarded


def _provider_error(exc, *, item=False):
    if isinstance(exc, TransientError):
        return TransientError(exc.retry_after)
    if isinstance(exc, PermissionError):
        if item and not isinstance(exc, ConnectionDenied):
            return PermissionError('Document access denied.')
        return ConnectionDenied()
    if isinstance(exc, DocumentError):
        if exc.code == 'changed':
            return DocumentError('changed', 'Document changed during download.')
        if exc.code == 'limit':
            return DocumentError('limit', 'Document provider limit exceeded.')
        if exc.code == 'redirect':
            return DocumentError('redirect', 'Document redirect refused.')
    return DocumentError('unavailable', 'Document provider unavailable.')


def _seal(binding, payload):
    # Bind even a valid ciphertext to this project, collection and purpose.
    return json.dumps(secret_store.encrypt_secret(json.dumps([binding, payload]), signed_in=True))


def _open(binding, sealed):
    secret = json.loads(sealed)
    if not isinstance(secret, dict) or not secret_store.is_secret(secret):
        raise ConnectionDenied()
    expected, payload = json.loads(secret_store.resolve_secret(secret))
    if expected != binding:
        raise ConnectionDenied()
    return payload


def _handle(*parts):
    # Stable across restarts so SyncJob can detect duplicate keys and cursor loops.
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


class DocumentConnections:
    """Bind one installed provider to an owner-scoped store and an operator policy.

    All non-secret fields identify the destination. ``endpoint`` must be an
    absolute URL. An optional operator identity factory must authorize the
    exact location and return explicit, scoped credentials, or refuse.
    """

    def __init__(
        self, store: SQLiteStore, project, connector: Connector[RemoteConnection, StorageConnector],
        policy: OutboundPolicy, *, identity: Callable[[Mapping[str, str]], Mapping[str, str]] | None = None,
    ):
        self._store = store
        self._project = project
        self._policy = policy
        self._identity = identity
        locations = tuple(f.name for f in connector.fields if not f.secret)
        required = {'endpoint', 'host', 'account', 'tenant', 'bucket', *connector.location_fields}
        if 'endpoint' not in locations or any(f.secret and f.name in required for f in connector.fields):
            raise ValueError('Declare the endpoint and destination fields separately from credentials.')
        self._connector = replace(connector, location_fields=locations)
        with store.transaction(write=True) as db:
            db.execute('''CREATE TABLE IF NOT EXISTS document_connections (
                collection_id TEXT PRIMARY KEY REFERENCES collections, ref TEXT UNIQUE,
                kind TEXT NOT NULL, sealed TEXT NOT NULL
            )''')
            db.execute('''CREATE TABLE IF NOT EXISTS document_checkpoints (
                ref TEXT REFERENCES document_connections(ref) ON DELETE CASCADE,
                handle TEXT, sealed TEXT NOT NULL, PRIMARY KEY(ref, handle)
            )''')

    def _binding(self, collection, ref):
        return [self._store.project, collection, self._connector.name, ref]

    def _lookup(self, db, collection, ref):
        self._store._collection(db, collection)
        row = db.execute('SELECT sealed FROM document_connections WHERE collection_id=? AND ref=? AND kind=?',
                         (collection, ref, self._connector.name)).fetchone()
        if not row:
            raise ConnectionDenied()
        return row[0]

    def _read(self, db, collection, ref, revision=None):
        if secret_store.storage_blocked(signed_in=True):
            raise ConnectionDenied()
        record = _open(self._binding(collection, ref), self._lookup(db, collection, ref))
        if revision is not None and record['revision'] != revision:
            raise ConnectionDenied()
        if record['identity'] and self._identity is None:
            raise ConnectionDenied()
        return record

    @_private
    def save(self, collection: str, values: Mapping[str, str], *, replaces=None, use_identity=False) -> str:
        """Save from a trusted admin callback. Only return the opaque reference."""
        connector = self._connector
        with self._store.transaction(write=True) as db:
            self._store._collection(db, collection)
            if secret_store.storage_blocked(signed_in=True) or type(use_identity) is not bool:
                raise ConnectionDenied()
            if set(values) - {f.name for f in connector.fields} or (use_identity and self._identity is None):
                raise ConnectionDenied()
            values = {key: value.strip() for key, value in values.items() if value.strip()}
            location = connector.location(values)
            self._policy.transport(location['endpoint'])
            ref = uuid4().hex
            if replaces is not None:
                old = self._read(db, collection, replaces)
                options = old['options']
                if not use_identity:
                    # Preserve references, not a snapshot of the server environment.
                    stored = masked(connector, options) | resolved_values(connector, {}, old['secret'])
                    reuse_secrets(connector, values, stored, options)
                if location == connector.location(options):
                    ref = replaces
                elif db.execute("SELECT 1 FROM sqlite_master WHERE name='sync_jobs'").fetchone() and db.execute(
                    'SELECT 1 FROM sync_jobs WHERE collection_id=?', (collection,),
                ).fetchone():
                    # Never inherit publications or a resumable scan from another account.
                    raise ConnectionDenied()
                db.execute('DELETE FROM document_connections WHERE ref=?', (replaces,))
                db.execute('UPDATE collections SET policy_revision=policy_revision+1 WHERE collection_id=?', (collection,))
            supplied = any(f.secret and values.get(f.name) for f in connector.fields)
            if connector.problems(values) or (supplied and use_identity):
                raise ConnectionDenied()
            if (supplied or use_identity) and not location['endpoint'].lower().startswith('https://'):
                raise ConnectionDenied()
            options, secret = stored_values(connector, values, signed_in=True)
            record = dict(options=options, secret=secret, identity=use_identity, revision=uuid4().hex)
            sealed = _seal(self._binding(collection, ref), record)
            db.execute('INSERT INTO document_connections VALUES (?, ?, ?, ?)', (collection, ref, connector.name, sealed))
        record_document(self._project, 'connection_saved', ref)
        return ref

    @_private
    def describe(self, collection: str, ref: str) -> dict[str, str]:
        """The complete public representation, including for the owner."""
        with self._store.transaction() as db:
            self._lookup(db, collection, ref)
        return {'source_id': ref, 'kind': self._connector.name}

    def bind(self, collection: str, ref: str) -> StorageConnector:
        # Defer secret resolution until SyncJob can suspend publications on denial.
        self.describe(collection, ref)
        return _BoundConnector(self, collection, ref)


class _BoundConnector:
    def __init__(self, service, collection, ref):
        self.source_id = ref
        self._service = service
        self._collection = collection
        self._revision = None
        self._source = None

    def _read(self, db):
        return self._service._read(db, self._collection, self.source_id, self._revision)

    @_private
    def _current(self):
        with self._service._store.transaction() as db:
            return self._read(db)

    @_private
    def _credentials(self):
        service = self._service
        record = self._current()
        if record['identity']:
            credentials = service._identity(service._connector.location(record['options']))
            if not credentials:
                raise ConnectionDenied()
        else:
            values = resolved_values(service._connector, record['options'], record['secret'])
            credentials = {f.name: values[f.name] for f in service._connector.fields if f.secret and f.name in values}
        if not all(value.strip() for value in credentials.values()):
            raise ConnectionDenied()
        return credentials

    def _transport(self):
        location = self._service._connector.location(self._current()['options'])
        return self._service._policy.transport(location['endpoint'])

    def _provider(self):
        record = self._current()
        if self._source is None:
            connector = self._service._connector
            location = connector.location(record['options'])
            self._service._policy.transport(location['endpoint'])
            connection = RemoteConnection(self.source_id, MappingProxyType(location), self._credentials, self._transport)
            self._revision = record['revision']
            try:
                self._source = connector.build(connection)
            except PermissionError:
                raise ConnectionDenied() from None
            finally:
                if self._source is None:
                    self._revision = None
        return self._source

    @_private
    def _restore(self, handle, kind):
        with self._service._store.transaction() as db:
            self._read(db)
            row = db.execute('SELECT sealed FROM document_checkpoints WHERE ref=? AND handle=?',
                             (self.source_id, handle)).fetchone()
            return _open([self.source_id, self._revision, kind, handle], row[0])

    def _item(self, item):
        mime = mime_type(item.label, item.mime) or 'application/octet-stream'
        return RemoteItem(
            _handle(self.source_id, item.external_id), item.label, item.size, mime,
            _handle(self.source_id, item.validator, item.version), locator=_handle(self.source_id, asdict(item)),
            content_hash=_handle(self.source_id, item.content_hash) if item.content_hash else None,
            changed_at=item.changed_at if item.content_hash is None else None,
        )

    @_private
    def _checkpoint(self, page, first):
        items = tuple(self._item(item) for item in page.items)
        private = [(item.locator, 'item', asdict(raw)) for item, raw in zip(items, page.items, strict=True)]
        cursor = page.cursor
        if cursor:
            cursor = _handle(self.source_id, cursor)
            private.append((cursor, 'cursor', page.cursor))
        with self._service._store.transaction(write=True) as db:
            self._read(db)
            if first:
                db.execute('DELETE FROM document_checkpoints WHERE ref=?', (self.source_id,))
            db.executemany('INSERT OR REPLACE INTO document_checkpoints VALUES (?, ?, ?)', (
                (self.source_id, key, _seal([self.source_id, self._revision, kind, key], value))
                for key, kind, value in private
            ))
        return Listing(items, cursor, page.complete)

    async def list_page(self, cursor: str | None, limit: int) -> Listing:
        try:
            provider = await asyncio.to_thread(self._provider)
            raw = await asyncio.to_thread(self._restore, cursor, 'cursor') if cursor else None
            page = await provider.list_page(raw, limit)
            if len(page.items) > limit:
                raise DocumentError('limit', 'Listing exceeded the page size.')
            return await asyncio.to_thread(self._checkpoint, page, cursor is None)
        except Exception as exc:  # cleanup: ignore[blind-except] Never chain a provider exception.
            error = _provider_error(exc)
        raise error

    async def stat(self, item: RemoteItem) -> RemoteItem:
        try:
            provider = await asyncio.to_thread(self._provider)
            raw = await asyncio.to_thread(self._restore, item.locator, 'item')
            return self._item(await provider.stat(RemoteItem(**raw)))
        except Exception as exc:  # cleanup: ignore[blind-except] Never chain a provider exception.
            error = _provider_error(exc, item=True)
        raise error

    async def stream(self, item: RemoteItem, max_bytes: int):
        try:
            provider = await asyncio.to_thread(self._provider)
            raw = await asyncio.to_thread(self._restore, item.locator, 'item')
            async with aclosing(provider.stream(RemoteItem(**raw), max_bytes)) as chunks:
                async for chunk in chunks:
                    max_bytes -= len(chunk)
                    if max_bytes < 0:
                        raise DocumentError('limit', 'Document exceeds the transfer policy.')
                    yield chunk
            return
        except Exception as exc:  # cleanup: ignore[blind-except] Never chain a provider exception.
            error = _provider_error(exc, item=True)
        raise error
