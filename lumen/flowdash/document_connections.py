"""Server-only connections for owner-scoped document sync jobs.

Register a provider in server code, not in the table source registry. Its
Connector.build accepts a RemoteConnection and returns a StorageConnector.
Never put either object in an editor context, browser model or agent tool.
"""

import asyncio
import hashlib
import json
import os
import sqlite3

from collections.abc import Callable, Mapping, Sequence
from contextlib import aclosing
from copy import copy
from dataclasses import asdict, dataclass, replace
from functools import wraps
from types import MappingProxyType
from typing import ClassVar
from uuid import uuid4

from panel_flowdash import secret_store

from ..documents.connectors.azure import (
    AzureConnector, AzureProfile, azure_egress, load_azure_profiles,
)
from ..documents.connectors.base import (
    ConnectionDenied, Listing, RemoteConnection, RemoteItem, StorageConnector,
)
from ..documents.connectors.gcs import (
    GCSConnector, GCSProfile, gcs_egress, load_gcs_profiles,
)
from ..documents.connectors.http import HTTPConnector
from ..documents.connectors.object_store import (
    CLOUD_HINT, ObjectStoreConnector, S3Profile, _check_unique_profiles,
    _load_profile_specs, s3_egress,
)
from ..documents.connectors.transport import OutboundPolicy
from ..documents.extractors.base import mime_type
from ..documents.jobs import TransientError
from ..documents.models import DocumentError
from ..documents.policy import Policy
from ..documents.store import SQLiteStore
from .audit import record_document
from .connectors import (
    Connector, Field, masked, resolved_values, reuse_secrets, stored_values,
)

HTTP = Connector(
    'http', 'Web PDF', (
        Field('endpoint', 'Document URL', required=True),
        Field('token', 'Bearer token (optional)', secret=True),
        Field('max_bytes', 'PDF size limit', options={'Server limit': str(64 << 20), '4 MiB': str(4 << 20),
                                                     '1 MiB': str(1 << 20)}),
    ), HTTPConnector, lambda _: 'Web PDF',
)


def s3_connector(profiles: Sequence[S3Profile] = ()) -> Connector[RemoteConnection, ObjectStoreConnector]:
    options = {profile.label: profile.endpoint for profile in profiles}
    return Connector(
        's3', 'Amazon S3 / S3-compatible', (
            Field('endpoint', 'Endpoint profile', required=True, options=options or None),
            Field('bucket', 'Bucket', required=True, placeholder='company-reports'),
            Field('prefix', 'Prefix (optional)', placeholder='reports/2025/'),
            Field('filters', 'Filename globs (optional)', placeholder='*.pdf, *.md'),
            Field('access_key_id', 'Access key ID', secret=True),
            Field('secret_access_key', 'Secret access key', secret=True),
            Field('session_token', 'Session token (optional)', secret=True),
            Field('max_bytes', 'File size limit', options={
                'Server limit': str(64 << 20), '16 MiB': str(16 << 20), '4 MiB': str(4 << 20),
            }),
        ),
        ObjectStoreConnector,
        lambda _: 'Amazon S3 / S3-compatible',
        requires=('obstore',),
        extra='docs-cloud',
        together=(('access_key_id', 'secret_access_key'),),
    )


def azure_connector(profiles: Sequence[AzureProfile] = ()) -> Connector[RemoteConnection, AzureConnector]:
    options = {profile.label: profile.endpoint for profile in profiles}
    return Connector(
        'azure', 'Azure Blob / ADLS Gen2', (
            Field('endpoint', 'Endpoint profile', required=True, options=options or None),
            Field('account', 'Storage account', required=True, placeholder='contosostorage'),
            Field('container', 'Container or filesystem', required=True, placeholder='documents'),
            Field('prefix', 'Directory or prefix (optional)', placeholder='reports/2025/'),
            Field('filters', 'Filename globs (optional)', placeholder='*.pdf, *.md'),
            Field('bearer_token', 'Bearer token (optional)', secret=True, placeholder='Entra ID OAuth2 token'),
            Field('sas_token', 'SAS token (optional)', secret=True, placeholder='sv=...&sp=rl&sig=...'),
            Field('account_key', 'Account key (optional)', secret=True, placeholder='Base64 storage account key'),
            Field('max_bytes', 'File size limit', options={
                'Server limit': str(64 << 20), '16 MiB': str(16 << 20), '4 MiB': str(4 << 20),
            }),
        ),
        AzureConnector,
        lambda _: 'Azure Blob / ADLS Gen2',
        requires=('obstore',),
        extra='docs-cloud',
    )


def gcs_connector(profiles: Sequence[GCSProfile] = ()) -> Connector[RemoteConnection, GCSConnector]:
    options = {profile.label: profile.endpoint for profile in profiles}
    return Connector(
        'gcs', 'Google Cloud Storage', (
            Field('endpoint', 'Endpoint profile', required=True, options=options or None),
            Field('project', 'Project ID', required=True, placeholder='my-gcp-project'),
            Field('bucket', 'Bucket', required=True, placeholder='company-reports'),
            Field('prefix', 'Prefix (optional)', placeholder='reports/2025/'),
            Field('filters', 'Filename globs (optional)', placeholder='*.pdf, *.md'),
            Field('access_token', 'Access token (optional)', secret=True, placeholder='OAuth2 bearer token'),
            Field('service_account_key', 'Service account key JSON (optional)', secret=True,
                  placeholder='{"type":"service_account",...}'),
            Field('max_bytes', 'File size limit', options={
                'Server limit': str(64 << 20), '16 MiB': str(16 << 20), '4 MiB': str(4 << 20),
            }),
        ),
        GCSConnector,
        lambda _: 'Google Cloud Storage',
        requires=('obstore',),
        extra='docs-cloud',
    )


S3 = s3_connector()
AZURE = azure_connector()
GCS = gcs_connector()
PROVIDERS = {HTTP.name: HTTP, S3.name: S3, AZURE.name: AZURE, GCS.name: GCS}
SCHEDULE = {'Manual': 0, 'Hourly': 3600, 'Daily': 86400, 'Weekly': 604800}


def _is_object_store(connector: Connector) -> bool:
    return isinstance(connector.build, type) and issubclass(connector.build, ObjectStoreConnector)


def load_s3_profiles(raw: str | None = None) -> tuple[S3Profile, ...]:
    """Parse operator-approved S3 / S3-compatible endpoint profiles from JSON."""
    entries = _load_profile_specs(raw, 'LUMEN_DOCUMENT_S3_PROFILES')
    allowed = {'name', 'label', 'endpoint', 'region', 'virtual_hosted_style'}
    profiles: list[S3Profile] = []
    for spec in entries:
        if not set(spec) <= allowed or not {'name', 'label', 'endpoint', 'region'} <= set(spec):
            raise ConnectionDenied()
        profiles.append(S3Profile(
            name=spec['name'],
            label=spec['label'],
            endpoint=spec['endpoint'],
            region=spec['region'],
            virtual_hosted_style=spec.get('virtual_hosted_style', False),
        ))
    return _check_unique_profiles(profiles)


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
        if exc.code == 'range':
            return DocumentError('range', 'Document range unavailable.')
        if exc.code == 'missing_extra':
            return DocumentError('missing_extra', CLOUD_HINT)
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


async def _invalid_range():
    raise DocumentError('range', 'Document range unavailable.')
    yield b''  # pragma: no cover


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
            if not any(row[1] == 'seconds' for row in db.execute('PRAGMA table_info(document_connections)')):
                db.execute('ALTER TABLE document_connections ADD COLUMN seconds INTEGER')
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
    def save(self, collection: str, values: Mapping[str, str], *, replaces=None, use_identity=False,
             seconds=None, revision=None) -> str:
        """Save from a trusted admin callback. Only return the opaque reference."""
        _, ref = self._save(collection, values, replaces=replaces, use_identity=use_identity,
                            seconds=seconds, revision=revision)
        return ref

    def _save(self, collection, values, *, replaces=None, use_identity=False, seconds=None, revision=None,
              new_policy=None):
        connector = self._connector
        with self._store.transaction(write=True) as db:
            if new_policy is not None:
                collection = self._store._create_collection(db, new_policy)
            current = self._store._collection(db, collection)
            if revision is not None and current['policy_revision'] != revision:
                raise ConnectionDenied()
            if seconds is not None and seconds not in SCHEDULE.values():
                raise ConnectionDenied()
            if secret_store.storage_blocked(signed_in=True) or type(use_identity) is not bool:
                raise ConnectionDenied()
            if set(values) - {f.name for f in connector.fields} or (use_identity and self._identity is None):
                raise ConnectionDenied()
            values = {key: value.strip() for key, value in values.items() if value.strip()}
            location = connector.location(values)
            self._policy.transport(location['endpoint'])
            if _is_object_store(connector):
                connector.build.validate_location(location)
            ref = uuid4().hex
            if replaces is not None:
                old = self._read(db, collection, replaces)
                options = old['options']
                has_new_secrets = any(f.secret and values.get(f.name) for f in connector.fields)
                if not use_identity and (not _is_object_store(connector) or not has_new_secrets):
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
                self._store._invalidate(db, collection)
            supplied = any(f.secret and values.get(f.name) for f in connector.fields)
            if connector.problems(values) or (supplied and use_identity):
                raise ConnectionDenied()
            if _is_object_store(connector) and not use_identity:
                secret_vals = {f.name: values[f.name] for f in connector.fields if f.secret and f.name in values}
                connector.build.validate_credentials(secret_vals)
            if (supplied or use_identity) and not location['endpoint'].lower().startswith('https://'):
                raise ConnectionDenied()
            options, secret = stored_values(connector, values, signed_in=True)
            record = dict(options=options, secret=secret, identity=use_identity, revision=uuid4().hex)
            sealed = _seal(self._binding(collection, ref), record)
            db.execute('''INSERT INTO document_connections (collection_id, ref, kind, sealed, seconds)
                          VALUES (?, ?, ?, ?, ?)''', (collection, ref, connector.name, sealed, seconds))
        if new_policy is not None:
            record_document(self._project, 'create', collection)
        record_document(self._project, 'connection_saved', ref)
        return collection, ref

    @_private
    def describe(self, collection: str, ref: str) -> dict[str, str]:
        """The complete public representation, including for the owner."""
        with self._store.transaction() as db:
            self._lookup(db, collection, ref)
        return {'source_id': ref, 'kind': self._connector.name}

    def bind(self, collection: str, ref: str) -> StorageConnector:
        # Defer secret resolution until SyncJob can suspend publications on denial.
        self.describe(collection, ref)
        if self._connector.build is HTTPConnector:
            cls = _BoundHTTP
        elif _is_object_store(self._connector):
            cls = _BoundRange
        else:
            cls = _BoundConnector
        return cls(self, collection, ref)


@dataclass(frozen=True)
class RemoteCollection:
    kind: str
    alias: str
    ref: str
    seconds: int
    revision: int
    # The scheduler also accepts Folder, which can request OCR during sync.
    ocr_language: ClassVar[None] = None


class RemoteDocuments:
    """Only the operator can enable providers or approve destinations."""

    def __init__(self, store, project):
        max_bytes = min(store._max_bytes, 64 << 20)
        https = os.getenv('LUMEN_DOCUMENT_HTTPS_ORIGINS', '').split()
        public = os.getenv('LUMEN_DOCUMENT_PUBLIC_HTTP_ORIGINS', '').split()
        http_policy = OutboundPolicy(https=https, public_http=public, max_bytes=max_bytes)
        self._installed = {}
        self.providers = {}
        self._services = {}
        if HTTP.available():
            self._installed[HTTP.name] = HTTP
            self._services[HTTP.name] = DocumentConnections(store, project, HTTP, http_policy)
            if https or public:
                self.providers[HTTP.name] = HTTP
        profiles = load_s3_profiles()
        if S3.available():
            s3_spec = s3_connector(profiles)
            egress = {profile.endpoint: s3_egress(profile) for profile in profiles}
            s3_policy = OutboundPolicy(
                https=[profile.endpoint for profile in profiles],
                sdk_egress=egress,
                max_bytes=max_bytes,
            )
            self._installed[S3.name] = s3_spec
            self._services[S3.name] = DocumentConnections(store, project, s3_spec, s3_policy)
            if profiles:
                self.providers[S3.name] = s3_spec
        azure_profiles = load_azure_profiles()
        if AZURE.available():
            azure_spec = azure_connector(azure_profiles)
            azure_sdk = {profile.endpoint: azure_egress(profile) for profile in azure_profiles}
            azure_policy = OutboundPolicy(
                https=[profile.endpoint for profile in azure_profiles],
                sdk_egress=azure_sdk,
                max_bytes=max_bytes,
            )
            self._installed[AZURE.name] = azure_spec
            self._services[AZURE.name] = DocumentConnections(store, project, azure_spec, azure_policy)
            if azure_profiles:
                self.providers[AZURE.name] = azure_spec
        gcs_profiles = load_gcs_profiles()
        if GCS.available():
            gcs_spec = gcs_connector(gcs_profiles)
            gcs_sdk = {profile.endpoint: gcs_egress(profile) for profile in gcs_profiles}
            gcs_policy = OutboundPolicy(
                https=[profile.endpoint for profile in gcs_profiles],
                sdk_egress=gcs_sdk,
                max_bytes=max_bytes,
            )
            self._installed[GCS.name] = gcs_spec
            self._services[GCS.name] = DocumentConnections(store, project, gcs_spec, gcs_policy)
            if gcs_profiles:
                self.providers[GCS.name] = gcs_spec

    def _scoped(self, store, kind):
        # Each session and detached job has its own live authorization checks.
        service = copy(self._services[kind])
        service._store = store
        return service

    def collections(self, db):
        if not self._installed:
            return {}
        # A NULL interval belongs to an external worker, not the Data scheduler.
        rows = db.execute('''SELECT collection_id, kind, ref, seconds, policy_revision FROM document_connections
                             JOIN collections USING (collection_id) WHERE seconds IS NOT NULL''')
        return {key: RemoteCollection(kind, self._installed[kind].label, ref, seconds, revision)
                for key, kind, ref, seconds, revision in rows if kind in self._installed}

    def bind(self, store, collection, remote):
        return self._scoped(store, remote.kind).bind(collection, remote.ref)


class RemoteSetup:
    """A session-scoped form submission. No provider values cross back to the browser."""

    def __init__(self, session, kind, values, collection=None, remote=None):
        self._session = session
        self._kind = kind
        self._values = dict(values)
        self._collection = collection
        self._remote = remote
        self._tested = False
        self.over = False

    @_private
    def _prepare(self):
        session = self._session
        session._check()
        registry = session._service._remotes
        if (not session._rights.can_sync or self._kind not in registry.providers or
                secret_store.storage_blocked(signed_in=True)):
            raise ConnectionDenied()
        service = registry._scoped(session._store, self._kind)
        connector = service._connector
        if self._values.keys() - {f.name for f in connector.fields}:
            raise ConnectionDenied()
        values = {k: v.strip() for k, v in self._values.items() if v.strip()}
        use_identity = False
        if self._remote:
            with session._store.transaction() as db:
                current = registry.collections(db).get(self._collection)
                if current != self._remote or current.kind != self._kind:
                    raise ConnectionDenied()
                old = service._read(db, self._collection, current.ref)
            if set(values) - {f.name for f in connector.fields if f.secret}:
                raise ConnectionDenied()
            values.update(connector.location(old['options']))
            has_new_secrets = any(f.secret and values.get(f.name) for f in connector.fields)
            if old['identity'] and not has_new_secrets:
                use_identity = True
            elif not _is_object_store(connector) or not has_new_secrets:
                stored = masked(connector, old['options']) | resolved_values(connector, {}, old['secret'])
                reuse_secrets(connector, values, stored, old['options'])
        if connector.problems(values) or any(
            f.options and values.get(f.name, f.default) not in f.options.values() for f in connector.active(values)
        ):
            raise ConnectionDenied()
        if _is_object_store(connector):
            connector.build.validate_location(values)
            if not use_identity:
                secret_vals = {f.name: values[f.name] for f in connector.fields if f.secret and f.name in values}
                connector.build.validate_credentials(secret_vals)
        return service, values, use_identity

    @_private
    def _preview(self):
        service, values, use_identity = self._prepare()
        connector = service._connector
        location = connector.location(values)
        transport = service._policy.transport(location['endpoint'])
        options, secret = ({}, None) if use_identity else stored_values(connector, values, signed_in=True)

        def credentials():
            self._session._check()
            if use_identity:
                if service._identity is None:
                    raise ConnectionDenied()
                creds = service._identity(location)
                if not creds or not all(isinstance(v, str) and v.strip() for v in creds.values()):
                    raise ConnectionDenied()
                return creds
            data = resolved_values(connector, options, secret)
            return {f.name: data[f.name] for f in connector.fields if f.secret and f.name in data}

        return connector.build(RemoteConnection('preview', location, credentials, lambda: transport))

    async def estimate(self):
        self._tested = False
        self.over = False
        try:
            provider = await asyncio.to_thread(self._preview)
            result = await provider.estimate()
            await asyncio.to_thread(self._session._check)
            if len(result) == 3:
                count, size, over = result
            else:
                count, size = result
                over = False
            self.over = bool(over)
            self._tested = True
            return count, size
        except Exception as exc:  # cleanup: ignore[blind-except] Never expose a provider response to the form.
            if isinstance(exc, DocumentError) and exc.code == 'missing':
                message = {
                    's3': 'Bucket or prefix not found.',
                    'azure': 'Container or directory not found.',
                    'gcs': 'Bucket or prefix not found.',
                }.get(self._kind, 'Document not found.')
                error = DocumentError('missing', message)
            else:
                error = _provider_error(exc)
        raise error

    @_private
    def save(self, seconds, assistant):
        if not self._tested or type(seconds) is not int or seconds not in SCHEDULE.values():
            raise ConnectionDenied()
        self._tested = False
        service, values, use_identity = self._prepare()
        remote = self._remote
        collection, _ = service._save(
            self._collection, values, seconds=seconds, replaces=remote.ref if remote else None,
            use_identity=use_identity, revision=remote.revision if remote else None,
            new_policy=None if remote else Policy(assistant=assistant),
        )
        return collection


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

    def stream(self, item: RemoteItem, max_bytes: int):
        return self._chunks(item, max_bytes)

    async def _chunks(self, item, max_bytes, interval=None):
        try:
            provider = await asyncio.to_thread(self._provider)
            raw = RemoteItem(**await asyncio.to_thread(self._restore, item.locator, 'item'))
            source = provider.stream(raw, max_bytes) if interval is None else provider.read_range(raw, *interval)
            async with aclosing(source) as chunks:
                async for chunk in chunks:
                    max_bytes -= len(chunk)
                    if max_bytes < 0:
                        raise DocumentError('limit', 'Document exceeds the transfer policy.')
                    yield chunk
            return
        except Exception as exc:  # cleanup: ignore[blind-except] Never chain a provider exception.
            error = _provider_error(exc, item=True)
        raise error


class _BoundRange(_BoundConnector):
    def read_range(self, item: RemoteItem, start: int, stop: int):
        if type(start) is not int or type(stop) is not int or not 0 <= start < stop:
            return _invalid_range()
        return self._chunks(item, stop - start, (start, stop))


class _BoundHTTP(_BoundRange):
    def _provider(self):
        initial = self._source is None
        provider = super()._provider()
        if initial:
            # One URL has exactly one item checkpoint and no listing cursors.
            with self._service._store.transaction() as db:
                self._read(db)
                row = db.execute('SELECT handle FROM document_checkpoints WHERE ref=?', (self.source_id,)).fetchone()
            if row:
                provider.previous = RemoteItem(**self._restore(row[0], 'item'))
        return provider
