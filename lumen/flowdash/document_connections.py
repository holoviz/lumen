"""Server-only connections for owner-scoped document sync jobs.

Register a provider in server code, not in the table source registry. Its
Connector.build accepts a RemoteConnection and returns a StorageConnector.
Never put either object in an editor context, browser model or agent tool.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time
import weakref

from collections.abc import (
    Callable, Iterable, Mapping, Sequence,
)
from contextlib import aclosing, asynccontextmanager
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
from ..documents.connectors.oauth import (
    GOOGLE, MICROSOFT, MODE_RECURSIVE, REFRESH_SKEW, OAuthAccount,
    OAuthCapabilities, OAuthConnectorWrapper, OAuthProviderConfig,
    OAuthRevoked, OAuthStart, OAuthTokens, build_authorize_url, exchange_code,
    google_oauth_config, install_oauth_log_filter, microsoft_oauth_config,
    pkce_pair, refresh_tokens, revoke_token, validate_callback_origin,
)
from ..documents.connectors.object_store import (
    CLOUD_HINT, ObjectStoreConnector, S3Profile, _check_unique_profiles,
    _load_profile_specs, s3_egress,
)
from ..documents.connectors.transport import (
    OutboundPolicy, _origin, _UnauthorizedResponse, _url,
)
from ..documents.extractors.base import mime_type
from ..documents.index import cleanup_index
from ..documents.jobs import TransientError
from ..documents.models import DocumentError
from ..documents.policy import Policy
from ..documents.store import SQLiteStore
from .audit import record_document
from .connectors import (
    Connector, ConnectorError, Field, expanded_values, masked, resolved_values,
    reuse_secrets, stored_values,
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


def _validate_credentials(connector: Connector, values: Mapping[str, str]) -> None:
    # Check the value the connector will use, so ${FLOWDASH_CONNECTOR_...} references
    # are judged by what they expand to, the same way for every secret field.
    secret_vals = {f.name: values[f.name] for f in connector.fields if f.secret and f.name in values}
    try:
        expanded = expanded_values(connector, secret_vals)
    except ConnectorError:
        raise ConnectionDenied() from None
    connector.build.validate_credentials(expanded)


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
        except OAuthRevoked:
            error = OAuthRevoked()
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


def oauth_providers_from_env(environ: Mapping[str, str] | None = None) -> tuple[dict[str, OAuthProviderConfig], tuple[str, ...]]:
    """Read operator-owned Google and Microsoft OAuth applications from the server environment."""
    env = os.environ if environ is None else environ
    providers: dict[str, OAuthProviderConfig] = {}
    if google_id := env.get('LUMEN_DOCUMENT_GOOGLE_CLIENT_ID', '').strip():
        providers[GOOGLE] = google_oauth_config(
            google_id, env.get('LUMEN_DOCUMENT_GOOGLE_CLIENT_SECRET', '').strip() or None,
            mode=env.get('LUMEN_DOCUMENT_GOOGLE_MODE', MODE_RECURSIVE).strip() or MODE_RECURSIVE,
            hosted_domain=env.get('LUMEN_DOCUMENT_GOOGLE_HOSTED_DOMAIN', '').strip() or None,
        )
    ms_id, ms_tenant = env.get('LUMEN_DOCUMENT_MICROSOFT_CLIENT_ID', '').strip(), env.get('LUMEN_DOCUMENT_MICROSOFT_TENANT', '').strip()
    if ms_id or ms_tenant:
        if not (ms_id and ms_tenant):
            raise ValueError('Set both LUMEN_DOCUMENT_MICROSOFT_CLIENT_ID and LUMEN_DOCUMENT_MICROSOFT_TENANT.')
        providers[MICROSOFT] = microsoft_oauth_config(
            ms_id, ms_tenant, env.get('LUMEN_DOCUMENT_MICROSOFT_CLIENT_SECRET', '').strip() or None,
            mode=env.get('LUMEN_DOCUMENT_MICROSOFT_MODE', MODE_RECURSIVE).strip() or MODE_RECURSIVE,
            allow_sharepoint=env.get('LUMEN_DOCUMENT_MICROSOFT_SHAREPOINT', '').strip().lower() in ('1', 'true', 'yes'),
        )
    origins = tuple(validate_callback_origin(o) for o in env.get('LUMEN_DOCUMENT_OAUTH_CALLBACK_ORIGINS', '').split())
    return providers, origins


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
                _validate_credentials(connector, values)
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

    def __init__(self, store, project, *, on_oauth_revoke: Callable[[str], None] | None = None):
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
        for kind, load_profiles, make_spec, egress in (
            (S3, load_s3_profiles, s3_connector, s3_egress),
            (AZURE, load_azure_profiles, azure_connector, azure_egress),
            (GCS, load_gcs_profiles, gcs_connector, gcs_egress),
        ):
            profiles = load_profiles()
            if not kind.available():
                continue
            spec = make_spec(profiles)
            policy = OutboundPolicy(
                https=[profile.endpoint for profile in profiles],
                sdk_egress={profile.endpoint: egress(profile) for profile in profiles},
                max_bytes=max_bytes,
            )
            self._installed[kind.name] = spec
            self._services[kind.name] = DocumentConnections(store, project, spec, policy)
            if profiles:
                self.providers[kind.name] = spec
        self._store = store
        self._project = project
        self._on_oauth_revoke = on_oauth_revoke
        self.oauth: OAuthConnections | None = None
        oauth_providers, callback_origins = oauth_providers_from_env()
        if oauth_providers:
            origins: set[str] = set()
            for config in oauth_providers.values():
                origins.update(config.required_origins())
            oauth_policy = OutboundPolicy(https=sorted(origins), max_bytes=max_bytes)
            self.oauth = OAuthConnections(
                store, project, oauth_providers, oauth_policy,
                callback_origins=callback_origins, on_revoke=on_oauth_revoke,
            )

    @property
    def oauth_providers(self) -> tuple[str, ...]:
        return tuple(self.oauth.providers) if self.oauth else ()

    def configure_oauth(
        self,
        providers: Mapping[str, OAuthProviderConfig],
        policy: OutboundPolicy,
        *,
        callback_origins: Iterable[str] = (),
        allow_loopback_http: bool = False,
        clock: Callable[[], float] = time.time,
        refresh_lease_seconds: float = 30.0,
        refresh_poll_seconds: float = 0.02,
    ) -> OAuthConnections | None:
        if not providers:
            self.oauth = None
            return None
        self.oauth = OAuthConnections(
            self._store, self._project, providers, policy,
            callback_origins=callback_origins, allow_loopback_http=allow_loopback_http,
            clock=clock, refresh_lease_seconds=refresh_lease_seconds,
            refresh_poll_seconds=refresh_poll_seconds, on_revoke=self._on_oauth_revoke,
        )
        return self.oauth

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
                _validate_credentials(connector, values)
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


class OAuthConnections:
    """Encrypted, strictly owner-only OAuth 2.0 + PKCE grants for Google and Microsoft."""

    def __init__(
        self, store: SQLiteStore, project, providers: Mapping[str, OAuthProviderConfig], policy: OutboundPolicy, *,
        callback_origins: Iterable[str] = (), allow_loopback_http: bool = False,
        clock: Callable[[], float] = time.time, refresh_lease_seconds: float = 30.0,
        refresh_poll_seconds: float = 0.02, on_revoke: Callable[[str], None] | None = None,
    ):
        self._store, self._project, self._policy = store, project, policy
        self._allow_loopback_http, self._clock = bool(allow_loopback_http), clock
        self._refresh_lease_seconds, self._refresh_poll_seconds = float(refresh_lease_seconds), float(refresh_poll_seconds)
        self._on_revoke = on_revoke
        self._locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()
        self._readers: dict[str, set[asyncio.Task]] = {}
        install_oauth_log_filter()
        validated: dict[str, OAuthProviderConfig] = {}
        for key, config in providers.items():
            if not isinstance(config, OAuthProviderConfig) or key != config.provider:
                raise ValueError('Map each OAuth provider name to its matching OAuthProviderConfig.')
            for origin in config.required_origins():
                policy.transport(origin)
            validated[key] = config
        self.providers = MappingProxyType(validated)
        self._callback_origins = frozenset(
            validate_callback_origin(o, allow_loopback_http=self._allow_loopback_http) for o in callback_origins
        )
        with store.transaction(write=True) as db:
            db.execute('''CREATE TABLE IF NOT EXISTS document_oauth_states (
                state_hash TEXT PRIMARY KEY, ref TEXT NOT NULL, expires_at REAL NOT NULL, sealed TEXT NOT NULL
            )''')
            db.execute('''CREATE TABLE IF NOT EXISTS document_oauth_grants (
                collection_id TEXT PRIMARY KEY REFERENCES collections, ref TEXT UNIQUE NOT NULL,
                owner TEXT NOT NULL, provider TEXT NOT NULL, state TEXT NOT NULL,
                generation INTEGER NOT NULL DEFAULT 1, sealed TEXT, account_sealed TEXT NOT NULL,
                picker_sealed TEXT, refresh_owner TEXT, refresh_expires REAL, updated_at REAL NOT NULL
            )''')
            if not any(row[1] == 'picker_sealed' for row in db.execute('PRAGMA table_info(document_oauth_grants)')):
                db.execute('ALTER TABLE document_oauth_grants ADD COLUMN picker_sealed TEXT')

    def _binding(self, *parts) -> list:
        return [self._store.project, *parts]

    @staticmethod
    def _encode_tokens(tokens: OAuthTokens) -> dict:
        return {
            'access_token': tokens.access_token, 'expires_at': tokens.expires_at,
            'refresh_token': tokens.refresh_token, 'capabilities': tokens.capabilities.to_dict(),
            'account': tokens.account.to_dict(),
        }

    @staticmethod
    def _decode_tokens(payload: Mapping) -> OAuthTokens:
        return OAuthTokens(
            payload['access_token'], float(payload['expires_at']), payload.get('refresh_token'),
            OAuthCapabilities.from_dict(payload['capabilities']), OAuthAccount.from_dict(payload['account']),
        )

    @staticmethod
    def _describe_row(collection_id: str, ref: str, provider: str, state: str, caps: OAuthCapabilities | None) -> dict:
        return {
            'source_id': ref, 'collection_id': collection_id, 'provider': provider, 'state': state,
            'delegated': True, 'capabilities': caps.public_summary() if state == 'active' and caps else None,
        }

    def _open_grant(self, row, owner: str) -> OAuthTokens:
        binding = self._binding(row['collection_id'], owner, row['provider'], row['ref'], 'grant', int(row['generation']))
        tokens = self._decode_tokens(_open(binding, row['sealed']))
        if tokens.capabilities.picker_only and row['picker_sealed'] is not None:
            items = _open(self._binding(row['collection_id'], owner, row['provider'], row['ref'], 'picker'), row['picker_sealed'])
            tokens = replace(tokens, capabilities=tokens.capabilities.with_selected_items(items))
        return tokens

    def _seal_grant(self, collection_id: str, owner: str, provider: str, ref: str, generation: int, tokens: OAuthTokens) -> str:
        return _seal(self._binding(collection_id, owner, provider, ref, 'grant', generation), self._encode_tokens(tokens))

    def _seal_picker(self, collection_id: str, owner: str, provider: str, ref: str, item_ids: Iterable[str]) -> str:
        return _seal(self._binding(collection_id, owner, provider, ref, 'picker'), list(item_ids))

    def _owner_grant(self, db, store: SQLiteStore, collection_id: str, ref: str, *, provider: str | None = None):
        collection = store._collection(db, collection_id)
        if not collection['delegated']:
            raise ConnectionDenied()
        owner = collection['owner']
        row = db.execute(
            'SELECT * FROM document_oauth_grants WHERE collection_id=? AND ref=? AND owner=?',
            (collection_id, ref, owner),
        ).fetchone()
        if row is None or (provider is not None and row['provider'] != provider):
            raise ConnectionDenied()
        return row, owner

    def _cancel_readers(self, collection_id: str) -> None:
        for task in list(self._readers.get(collection_id, ())):
            if not task.done():
                try:
                    task.get_loop().call_soon_threadsafe(task.cancel)
                except RuntimeError:
                    pass

    @_private
    def begin(
        self, store: SQLiteStore, *, provider: str, user: str, session_id: str, session_fingerprint: str,
        origin: str, callback_path: str, collection: str | None = None, ref: str | None = None, mode: str | None = None,
    ) -> OAuthStart:
        """Bind a short-lived one-use PKCE state to project, session, provider and connection."""
        config = self.providers.get(provider)
        if secret_store.storage_blocked(signed_in=True) or config is None or not (user and session_id and session_fingerprint):
            raise ConnectionDenied()
        checked_origin = validate_callback_origin(origin, allow_loopback_http=self._allow_loopback_http)
        if self._callback_origins and checked_origin not in self._callback_origins:
            raise ConnectionDenied()
        suffix = f'/lumen/documents/oauth/{provider}/callback'
        if (not isinstance(callback_path, str) or not callback_path.startswith('/') or not callback_path.endswith(suffix) or
                '..' in callback_path or any(c in callback_path for c in ('?', '#', '\\', ' '))):
            raise ConnectionDenied()
        redirect_uri = checked_origin + callback_path
        with store.transaction(write=True) as db:
            if collection is not None or ref is not None:
                if not (collection and ref):
                    raise ConnectionDenied()
                row, owner = self._owner_grant(db, store, collection, ref, provider=provider)
                if not hmac.compare_digest(owner, user):
                    raise ConnectionDenied()
                connection_ref, target_collection = row['ref'], row['collection_id']
            else:
                access = store._access(store.project, None, None)
                if not access or not access.identified or not hmac.compare_digest(access.principal, user):
                    raise ConnectionDenied()
                connection_ref, target_collection = uuid4().hex, None
            state, nonce = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
            state_hash = _handle('oauth_state', state)
            verifier, challenge = pkce_pair()
            now = self._clock()
            expires_at = now + config.state_ttl
            url = build_authorize_url(config, redirect_uri=redirect_uri, state=state, code_challenge=challenge, nonce=nonce, mode=mode)
            payload = {
                'project_id': self._store.project, 'user': user, 'session_id': session_id,
                'session_fingerprint': session_fingerprint, 'provider': provider, 'connection_ref': connection_ref,
                'collection_id': target_collection, 'redirect_uri': redirect_uri, 'code_verifier': verifier,
                'nonce': nonce, 'mode': mode or config.mode, 'expires_at': expires_at,
            }
            sealed = _seal(self._binding('oauth_state', state_hash), payload)
            db.execute('DELETE FROM document_oauth_states WHERE expires_at<=?', (now,))
            db.execute('INSERT INTO document_oauth_states VALUES (?, ?, ?, ?)', (state_hash, connection_ref, expires_at, sealed))
        return OAuthStart(provider, connection_ref, url, expires_at)

    @_private
    def _consume_state(
        self, store: SQLiteStore, *, state: str, user: str, session_fingerprint: str,
        provider: str, callback_uri: str, check_session: Callable[[str, str, str], bool],
    ) -> dict:
        if (secret_store.storage_blocked(signed_in=True) or provider not in self.providers or
                not isinstance(state, str) or not state or len(state) > 512):
            raise ConnectionDenied()
        state_hash = _handle('oauth_state', state)
        with store.transaction(write=True) as db:
            now = self._clock()
            row = db.execute('SELECT expires_at, sealed FROM document_oauth_states WHERE state_hash=?', (state_hash,)).fetchone()
            db.execute('DELETE FROM document_oauth_states WHERE state_hash=? OR expires_at<=?', (state_hash, now))
        if row is None or float(row['expires_at']) <= now:
            raise ConnectionDenied()
        pending = _open(self._binding('oauth_state', state_hash), row['sealed'])
        if (
            pending.get('project_id') != self._store.project or pending.get('provider') != provider or
            float(pending.get('expires_at', 0)) <= now or
            not hmac.compare_digest(str(pending.get('user', '')), user) or
            not hmac.compare_digest(str(pending.get('session_fingerprint', '')), session_fingerprint) or
            not hmac.compare_digest(str(pending.get('redirect_uri', '')), callback_uri) or
            not check_session(pending.get('session_id', ''), user, session_fingerprint)
        ):
            raise ConnectionDenied()
        return pending

    @_private
    def _store_grant(
        self, store: SQLiteStore, user: str, pending: Mapping, tokens: OAuthTokens,
        check_session: Callable[[str, str, str], bool],
    ) -> tuple[dict, bool]:
        if secret_store.storage_blocked(signed_in=True):
            raise ConnectionDenied()
        provider, ref, collection_id, now = pending['provider'], pending['connection_ref'], pending['collection_id'], self._clock()
        with store.transaction(write=True) as db:
            if not check_session(pending['session_id'], user, pending['session_fingerprint']):
                raise ConnectionDenied()
            if collection_id is not None:
                row, owner = self._owner_grant(db, store, collection_id, ref, provider=provider)
                if not hmac.compare_digest(owner, user):
                    raise ConnectionDenied()
                pinned = OAuthAccount.from_dict(_open(self._binding(collection_id, owner, provider, ref, 'account'), row['account_sealed']))
                if not pinned.matches(tokens.account):
                    raise ConnectionDenied()
                generation = int(row['generation']) + 1
                sealed = self._seal_grant(collection_id, owner, provider, ref, generation, tokens)
                db.execute('''UPDATE document_oauth_grants SET state='active', generation=?, sealed=?,
                              picker_sealed=NULL, refresh_owner=NULL, refresh_expires=NULL, updated_at=?
                              WHERE collection_id=? AND ref=? AND owner=? AND provider=?''',
                           (generation, sealed, now, collection_id, ref, owner, provider))
                reconnected = True
            else:
                collection_id = store._create_collection(db, Policy(assistant=False), delegated=True)
                account_sealed = _seal(self._binding(collection_id, user, provider, ref, 'account'), tokens.account.to_dict())
                sealed = self._seal_grant(collection_id, user, provider, ref, 1, tokens)
                db.execute('''INSERT INTO document_oauth_grants (
                              collection_id, ref, owner, provider, state, generation, sealed, account_sealed,
                              picker_sealed, refresh_owner, refresh_expires, updated_at)
                              VALUES (?, ?, ?, ?, 'active', 1, ?, ?, NULL, NULL, NULL, ?)''',
                           (collection_id, ref, user, provider, sealed, account_sealed, now))
                reconnected = False
        return self._describe_row(collection_id, ref, provider, 'active', tokens.capabilities), reconnected

    async def complete(
        self, store: SQLiteStore, *, user: str, session_fingerprint: str, provider: str, callback_uri: str,
        state: str, code: str | None, check_session: Callable[[str, str, str], bool], error: str | None = None,
    ) -> dict:
        """Consume one-use state, exchange PKCE code, verify identity and store encrypted grant."""
        pending = await asyncio.to_thread(
            self._consume_state, store, state=state, user=user, session_fingerprint=session_fingerprint,
            provider=provider, callback_uri=callback_uri, check_session=check_session,
        )
        if error is not None or not isinstance(code, str) or not code or len(code) > 4096:
            raise ConnectionDenied()
        config = self.providers[provider]
        tokens = await exchange_code(
            config, self._policy, code=code, code_verifier=pending['code_verifier'],
            redirect_uri=pending['redirect_uri'], expected_nonce=pending['nonce'],
            requested_mode=pending['mode'], clock=self._clock,
        )
        try:
            card, reconnected = await asyncio.to_thread(self._store_grant, store, user, pending, tokens, check_session)
        except Exception:
            await revoke_token(config, self._policy, tokens.refresh_token or tokens.access_token)
            raise
        if not reconnected:
            record_document(self._project, 'create', card['collection_id'])
        record_document(self._project, 'oauth_reconnected' if reconnected else 'oauth_connected', card['source_id'])
        return card

    @_private
    def describe(self, store: SQLiteStore, collection_id: str, ref: str) -> dict:
        """Return safe owner-only metadata for one OAuth grant."""
        with store.transaction() as db:
            row, owner = self._owner_grant(db, store, collection_id, ref)
            caps = None
            if row['state'] == 'active' and row['sealed']:
                if secret_store.storage_blocked(signed_in=True):
                    raise ConnectionDenied()
                caps = self._open_grant(row, owner).capabilities
            return self._describe_row(collection_id, ref, row['provider'], row['state'], caps)

    @_private
    def list_grants(self, store: SQLiteStore, user: str) -> list[dict]:
        """List safe metadata for this user's own delegated OAuth collections only."""
        results = []
        with store.transaction() as db:
            rows = db.execute('''SELECT g.* FROM document_oauth_grants g JOIN collections c USING (collection_id)
                                 WHERE c.project=? AND c.delegated=1 AND g.owner=? ORDER BY g.updated_at DESC, g.ref''',
                              (self._store.project, user)).fetchall()
            for row in rows:
                try:
                    self._owner_grant(db, store, row['collection_id'], row['ref'])
                    caps = self._open_grant(row, row['owner']).capabilities if (
                        row['state'] == 'active' and row['sealed'] and not secret_store.storage_blocked(signed_in=True)
                    ) else None
                    results.append(self._describe_row(row['collection_id'], row['ref'], row['provider'], row['state'], caps))
                except (ConnectionDenied, DocumentError):
                    continue
        return results

    def set_picker_items(self, store: SQLiteStore, collection_id: str, ref: str, item_ids: Iterable[str]) -> dict:
        """Store explicitly approved item IDs on a picker-only grant without bumping token generation."""
        if secret_store.storage_blocked(signed_in=True):
            raise ConnectionDenied()
        with store.transaction(write=True) as db:
            try:
                row, owner = self._owner_grant(db, store, collection_id, ref)
            except DocumentError:
                raise ConnectionDenied() from None
            if row['state'] != 'active' or not row['sealed']:
                raise OAuthRevoked()
            tokens = self._open_grant(row, owner)
            updated_caps = tokens.capabilities.with_selected_items(list(item_ids))
            picker_sealed = self._seal_picker(collection_id, owner, row['provider'], ref, updated_caps.selected_items)
            db.execute('''UPDATE document_oauth_grants SET picker_sealed=?, updated_at=?
                          WHERE collection_id=? AND ref=? AND owner=? AND state='active' ''',
                       (picker_sealed, self._clock(), collection_id, ref, owner))
        return self._describe_row(collection_id, ref, row['provider'], 'active', updated_caps)

    @_private
    def _read_active(self, store: SQLiteStore, collection_id: str, ref: str) -> tuple[str, int, OAuthTokens]:
        if secret_store.storage_blocked(signed_in=True):
            raise ConnectionDenied()
        with store.transaction() as db:
            row, owner = self._owner_grant(db, store, collection_id, ref)
            if row['state'] != 'active' or not row['sealed']:
                raise OAuthRevoked()
            return row['provider'], int(row['generation']), self._open_grant(row, owner)

    @_private
    def _try_claim_refresh(
        self, store: SQLiteStore, collection_id: str, ref: str, observed_gen: int, observed_token: str, force_refresh: bool,
    ) -> tuple:
        if secret_store.storage_blocked(signed_in=True):
            raise ConnectionDenied()
        now = self._clock()
        with store.transaction(write=True) as db:
            row, owner = self._owner_grant(db, store, collection_id, ref)
            if row['state'] != 'active' or not row['sealed']:
                raise OAuthRevoked()
            generation, tokens = int(row['generation']), self._open_grant(row, owner)
            rotated_by_peer = generation != observed_gen and (not force_refresh or tokens.access_token != observed_token)
            if tokens.expires_at - now > REFRESH_SKEW and (not force_refresh or rotated_by_peer):
                return ('fresh', tokens.access_token, generation)
            if row['refresh_owner'] and row['refresh_expires'] and float(row['refresh_expires']) > now:
                return ('wait', None)
            lease = uuid4().hex
            db.execute('''UPDATE document_oauth_grants SET refresh_owner=?, refresh_expires=?
                          WHERE collection_id=? AND ref=? AND owner=? AND state='active' AND generation=?''',
                       (lease, now + self._refresh_lease_seconds, collection_id, ref, owner, generation))
            return ('claimed', lease, row['provider'], generation, tokens)

    @_private
    def _release_refresh(self, store: SQLiteStore, collection_id: str, ref: str, lease: str) -> None:
        with store.transaction(write=True) as db:
            _, owner = self._owner_grant(db, store, collection_id, ref)
            db.execute('''UPDATE document_oauth_grants SET refresh_owner=NULL, refresh_expires=NULL
                          WHERE collection_id=? AND ref=? AND owner=? AND refresh_owner=?''',
                       (collection_id, ref, owner, lease))

    @_private
    def _commit_rotation(
        self, store: SQLiteStore, collection_id: str, ref: str, lease: str, expected_gen: int, rotated: OAuthTokens,
    ) -> bool:
        if secret_store.storage_blocked(signed_in=True):
            raise ConnectionDenied()
        with store.transaction(write=True) as db:
            row, owner = self._owner_grant(db, store, collection_id, ref)
            if row['state'] != 'active' or int(row['generation']) != expected_gen or row['refresh_owner'] != lease:
                return False
            next_gen = expected_gen + 1
            sealed = self._seal_grant(collection_id, owner, row['provider'], ref, next_gen, rotated)
            cur = db.execute('''UPDATE document_oauth_grants SET sealed=?, generation=?, refresh_owner=NULL,
                                refresh_expires=NULL, updated_at=? WHERE collection_id=? AND ref=? AND owner=?
                                AND state='active' AND generation=? AND refresh_owner=?''',
                             (sealed, next_gen, self._clock(), collection_id, ref, owner, expected_gen, lease))
            return cur.rowcount == 1

    @_private
    def _revoke_local(
        self, store: SQLiteStore, collection_id: str, ref: str, *,
        state: str = 'revoked', expected_gen: int | None = None, lease: str | None = None,
    ) -> tuple[str | None, str | None]:
        now = self._clock()
        store_now = time.time()
        revoke_candidate = None
        with store.transaction(write=True) as db:
            row, owner = self._owner_grant(db, store, collection_id, ref)
            if expected_gen is not None and int(row['generation']) != expected_gen:
                return None, None
            if lease is not None and row['refresh_owner'] != lease:
                return None, None
            provider = row['provider']
            if row['sealed'] and not secret_store.storage_blocked(signed_in=True):
                try:
                    tokens = self._open_grant(row, owner)
                    revoke_candidate = tokens.refresh_token or tokens.access_token
                except Exception:  # cleanup: ignore[blind-except] Always purge local state even if decrypt fails.
                    revoke_candidate = None
            where = 'WHERE collection_id=? AND ref=? AND owner=?'
            params: list = [state, now, collection_id, ref, owner]
            if expected_gen is not None:
                where += ' AND generation=?'
                params.append(expected_gen)
            if lease is not None:
                where += ' AND refresh_owner=?'
                params.append(lease)
            cur = db.execute(
                f'''UPDATE document_oauth_grants SET state=?, sealed=NULL, picker_sealed=NULL,
                    refresh_owner=NULL, refresh_expires=NULL, generation=generation+1, updated_at=? {where}''',
                params,
            )
            if cur.rowcount != 1:
                return None, None
            db.execute('DELETE FROM document_oauth_states WHERE ref=?', (ref,))
            has_manifest = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='sync_manifest'").fetchone() is not None
            if has_manifest:
                db.execute('''UPDATE documents SET deleted_at=?, expires_at=?, generation=generation+1
                              WHERE collection_id=? AND deleted_at IS NULL AND EXISTS (
                                  SELECT 1 FROM sync_manifest m WHERE m.document_id=documents.document_id
                                  AND m.publication=documents.current_version)''',
                           (store_now, store_now + store._retention, collection_id))
                non_manifest = db.execute('''SELECT document_id FROM documents
                                             WHERE collection_id=? AND deleted_at IS NULL AND NOT EXISTS (
                                                 SELECT 1 FROM sync_manifest m WHERE m.document_id=documents.document_id
                                                 AND m.publication=documents.current_version)''',
                                          (collection_id,)).fetchall()
            else:
                non_manifest = db.execute(
                    'SELECT document_id FROM documents WHERE collection_id=? AND deleted_at IS NULL',
                    (collection_id,),
                ).fetchall()
            for (doc_id,) in non_manifest:
                db.execute('''UPDATE documents SET deleted_at=?, expires_at=?, generation=generation+1,
                              external_id=?, displaced=1 WHERE document_id=?''',
                           (store_now, store_now + store._retention, uuid4().hex, doc_id))
            cleanup_index(db, store_now)
            store._invalidate(db, collection_id)
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='sync_jobs'").fetchone():
                db.execute('''UPDATE sync_jobs SET state='cancelled', token=NULL, expires=NULL, retry_at=NULL,
                              finished=? WHERE collection_id=?''', (store_now, collection_id))
        if not store._retention:
            store.cleanup()
        self._cancel_readers(collection_id)
        if self._on_revoke is not None:
            self._on_revoke(collection_id)
        record_document(self._project, 'oauth_disconnected' if state == 'disconnected' else 'oauth_revoked', ref)
        return provider, revoke_candidate

    async def disconnect(self, store: SQLiteStore, collection_id: str, ref: str) -> None:
        """Close access, cancel work, purge encrypted credentials and revoke upstream best-effort."""
        provider, token = await asyncio.to_thread(self._revoke_local, store, collection_id, ref, state='disconnected')
        if provider and token and provider in self.providers:
            await revoke_token(self.providers[provider], self._policy, token)

    async def _access_token_with_gen(
        self, store: SQLiteStore, collection_id: str, ref: str, *, force_refresh: bool = False,
    ) -> tuple[str, int]:
        """Return ``(access_token, generation)``, serializing refresh and rotating credentials atomically."""
        provider, generation, tokens = await asyncio.to_thread(self._read_active, store, collection_id, ref)
        if not force_refresh and tokens.expires_at - self._clock() > REFRESH_SKEW:
            return tokens.access_token, generation
        observed_gen, observed_token = generation, tokens.access_token
        lock = self._locks.setdefault(ref, asyncio.Lock())
        async with lock:
            deadline = time.monotonic() + self._policy.timeout + self._refresh_lease_seconds
            while True:
                outcome = await asyncio.to_thread(
                    self._try_claim_refresh, store, collection_id, ref, observed_gen, observed_token, force_refresh,
                )
                if outcome[0] == 'fresh':
                    return outcome[1], outcome[2]
                if outcome[0] == 'claimed':
                    _, lease, provider, current_gen, current_tokens = outcome
                    break
                if time.monotonic() >= deadline:
                    raise TransientError()
                await asyncio.sleep(self._refresh_poll_seconds)
            config = self.providers.get(provider)
            if config is None:
                await asyncio.to_thread(
                    self._revoke_local, store, collection_id, ref,
                    state='revoked', expected_gen=current_gen, lease=lease,
                )
                raise OAuthRevoked()
            settled = False
            try:
                try:
                    rotated = await refresh_tokens(
                        config, self._policy, refresh_token=current_tokens.refresh_token or '',
                        current_capabilities=current_tokens.capabilities, account=current_tokens.account, clock=self._clock,
                    )
                except OAuthRevoked:
                    settled = True
                    await asyncio.to_thread(
                        self._revoke_local, store, collection_id, ref,
                        state='revoked', expected_gen=current_gen, lease=lease,
                    )
                    raise
                except TransientError:
                    settled = True
                    await asyncio.to_thread(self._release_refresh, store, collection_id, ref, lease)
                    raise
                except Exception:  # cleanup: ignore[blind-except] Never leak refresh errors.
                    settled = True
                    await asyncio.to_thread(self._release_refresh, store, collection_id, ref, lease)
                    raise ConnectionDenied() from None
                if not await asyncio.to_thread(self._commit_rotation, store, collection_id, ref, lease, current_gen, rotated):
                    settled = True
                    await revoke_token(config, self._policy, rotated.refresh_token or rotated.access_token)
                    raise OAuthRevoked()
                settled = True
                return rotated.access_token, current_gen + 1
            finally:
                if not settled:
                    # Shield cleanup on CancelledError so the SQLite refresh lease isn't stranded.
                    try:
                        await asyncio.shield(asyncio.to_thread(self._release_refresh, store, collection_id, ref, lease))
                    except (ConnectionDenied, TransientError, DocumentError, asyncio.CancelledError):
                        pass

    async def access_token(self, store: SQLiteStore, collection_id: str, ref: str, *, force_refresh: bool = False) -> str:
        """Return a fresh access token, serializing refresh and rotating credentials atomically."""
        token, _ = await self._access_token_with_gen(store, collection_id, ref, force_refresh=force_refresh)
        return token

    def bind(self, store: SQLiteStore, collection_id: str, ref: str) -> OAuthGrantHandle:
        self._read_active(store, collection_id, ref)
        return OAuthGrantHandle(self, store, collection_id, ref)


class OAuthGrantHandle:
    """Worker-only handle for reading from a single owner's delegated OAuth grant."""

    def __init__(self, manager: OAuthConnections, store: SQLiteStore, collection_id: str, ref: str):
        self._manager, self._store, self.collection_id, self.source_id = manager, store, collection_id, ref

    def __repr__(self) -> str:
        return f'OAuthGrantHandle(source_id={self.source_id!r})'

    def capabilities(self) -> OAuthCapabilities:
        return self._manager._read_active(self._store, self.collection_id, self.source_id)[2].capabilities

    def check_active(self) -> None:
        self._manager._read_active(self._store, self.collection_id, self.source_id)

    async def access_token(self, *, force_refresh: bool = False) -> str:
        return await self._manager.access_token(self._store, self.collection_id, self.source_id, force_refresh=force_refresh)

    def wrap(self, connector: StorageConnector) -> OAuthConnectorWrapper:
        return OAuthConnectorWrapper(connector, self.capabilities, self.check_active)

    @asynccontextmanager
    async def open(self, method: str, url: str, *, headers: Mapping[str, str] | None = None, max_bytes: int | None = None):
        """Stream an authorized provider response, stopping immediately on disconnect or revocation."""
        if method not in ('GET', 'HEAD') or any(k.lower() == 'authorization' for k in (headers or ())):
            raise ConnectionDenied()
        task = asyncio.current_task()
        if task is not None:
            self._manager._readers.setdefault(self.collection_id, set()).add(task)
        try:
            for attempt in range(2):
                token, used_gen = await self._manager._access_token_with_gen(
                    self._store, self.collection_id, self.source_id, force_refresh=attempt == 1,
                )
                provider, _, _ = await asyncio.to_thread(self._manager._read_active, self._store, self.collection_id, self.source_id)
                config = self._manager.providers.get(provider)
                if config is None:
                    raise OAuthRevoked()
                transport = self._manager._policy.transport(config.api_origin)
                if _origin(_url(url)) != _origin(_url(config.api_origin)):
                    raise ConnectionDenied()
                yielded = False
                try:
                    async with transport.open(
                        method, url, headers={**(headers or {}), 'Authorization': f'Bearer {token}'}, max_bytes=max_bytes,
                    ) as response:
                        await asyncio.to_thread(self.check_active)

                        async def checked_chunks():
                            async for chunk in response.chunks():
                                await asyncio.to_thread(self.check_active)
                                yield chunk
                            await asyncio.to_thread(self.check_active)

                        yielded = True
                        yield response.status, response.headers, checked_chunks()
                        return
                except _UnauthorizedResponse:
                    if yielded:
                        raise
                    if attempt == 0:
                        continue
                    await asyncio.to_thread(
                        self._manager._revoke_local, self._store, self.collection_id, self.source_id,
                        state='revoked', expected_gen=used_gen,
                    )
                    raise OAuthRevoked() from None
        except asyncio.CancelledError:
            try:
                await asyncio.to_thread(self.check_active)
            except (ConnectionDenied, DocumentError):
                raise OAuthRevoked() from None
            raise
        finally:
            if task is not None and (tasks := self._manager._readers.get(self.collection_id)) is not None:
                tasks.discard(task)
                if not tasks:
                    self._manager._readers.pop(self.collection_id, None)
