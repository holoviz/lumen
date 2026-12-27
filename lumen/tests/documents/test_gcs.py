"""Google Cloud Storage JSON API document sync tests."""

from __future__ import annotations

import asyncio
import json
import logging
import os

from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import format_datetime
from importlib.util import find_spec
from types import SimpleNamespace
from urllib.parse import parse_qs, unquote, urlsplit

import pytest

from lumen.documents import DocumentError
from lumen.documents.connectors import gcs as gcs_mod
from lumen.documents.connectors.base import ConnectionDenied, RemoteConnection
from lumen.documents.connectors.gcs import (
    DEFAULT_TOKEN_URI, GCSConnector, GCSJSONBackend, GCSProfile, gcs_egress,
    load_gcs_profiles, validate_gcp_project, validate_gcs_bucket,
    validate_gcs_credentials,
)
from lumen.documents.connectors.object_store import (
    CLOUD_HINT, obstore_available,
)
from lumen.documents.connectors.transport import OutboundPolicy
from lumen.documents.index import PassageIndex
from lumen.documents.jobs import JobQueue, TransientError
from lumen.documents.policy import Policy
from lumen.documents.strategy import ReadPolicy
from lumen.documents.sync import SyncJob
from lumen.flowdash import document_connections
from lumen.flowdash.document_connections import (
    GCS, DocumentConnections, RemoteSetup, gcs_connector,
)
from lumen.flowdash.redact import redact_spec
from lumen.tests.flowdash import test_document_connections
from lumen.tests.flowdash._documents import (  # noqa: F401 (pytest fixtures)
    app, document_project, document_spec,
)

indexing = test_document_connections.indexing
setup = test_document_connections.setup

GCS_ORIGIN = 'https://storage.googleapis.com'
ALT_GCS_ORIGIN = 'https://gcs.example.org'
PROJECT = 'acme-analytics-prod'
BUCKET = 'acme-reports-bucket'
GCS_PROFILE = GCSProfile('gcp-main', 'Google Cloud Storage', GCS_ORIGIN)
ALT_PROFILE = GCSProfile('gcp-alt', 'Corp GCS Proxy', ALT_GCS_ORIGIN, token_uri='https://auth.example.org/token')
ACCESS_TOKEN = 'ya29.canary-gcs-oauth-access-token'

BASE_GCS_VALUES = {
    'endpoint': GCS_ORIGIN,
    'project': PROJECT,
    'bucket': BUCKET,
    'prefix': 'reports/',
    'filters': '*.pdf, *.md',
    'access_token': ACCESS_TOKEN,
}


@dataclass
class StoredGCSObject:
    name: str
    body: bytes
    etag: str
    generation: str
    updated: float = 1735689600.0
    content_type: str = 'application/pdf'


class FakeGCSServer:
    """Faithful local GCS JSON API v1 server with pagination, generations, range reads and OAuth token exchange."""

    def __init__(self, bucket: str = BUCKET, *, page_limit: int = 2):
        self.bucket = bucket
        self.page_limit = page_limit
        self.objects: dict[str, StoredGCSObject] = {}
        self.requests: list[tuple[str, str, dict[str, str]]] = []
        self.token_exchanges = 0
        self.token_response_body: bytes | None = None
        self.list_calls = 0
        self.get_calls = 0
        self.stat_calls = 0
        self.auth_error: tuple[int, str] | None = None
        self.fail_second_page = False
        self.redirect_next = False
        self.deny_keys: dict[str, tuple[int, str]] = {}
        self.mutate_on_get: dict[str, StoredGCSObject] = {}
        self.override_get_etag: dict[str, str] = {}
        self.short_read_keys: set[str] = set()
        self._server = None
        self.url = ''

    def put(self, name: str, body: bytes, *, etag: str, generation: str,
            content_type: str = 'application/pdf'):
        self.objects[name] = StoredGCSObject(name, body, etag.strip('"'), generation, content_type=content_type)

    def delete(self, name: str):
        self.objects.pop(name, None)

    async def __aenter__(self):
        self._server = await asyncio.start_server(self._handle, '127.0.0.1', 0)
        port = self._server.sockets[0].getsockname()[1]
        self.url = f'http://127.0.0.1:{port}'
        return self

    async def __aexit__(self, *exc):
        self._server.close()
        await self._server.wait_closed()

    def egress(self):
        server_url = self.url
        token_url = f'{server_url}/oauth2/token'

        def factory(credentials, *, timeout, max_bytes, before_request):
            cred = validate_gcs_credentials(credentials, allowed_token_uri=token_url) if (
                'service_account_key' in credentials and token_url in credentials['service_account_key']
            ) else validate_gcs_credentials(credentials)

            def open_target(project: str, bucket: str):
                return GCSJSONBackend(
                    server_url, project, bucket, cred, token_uri=token_url,
                    timeout=timeout, max_bytes=max_bytes, before_request=before_request, allow_http=True,
                )

            return open_target

        return factory

    async def _send(self, writer, status: str, headers: dict[str, str], body: bytes = b''):
        lines = [f'HTTP/1.1 {status}']
        headers = {'Connection': 'close', 'Content-Length': str(len(body)), **headers}
        lines.extend(f'{k}: {v}' for k, v in headers.items())
        writer.write(('\r\n'.join(lines) + '\r\n\r\n').encode() + body)
        await writer.drain()

    async def _handle(self, reader, writer):
        try:
            raw = await reader.readuntil(b'\r\n\r\n')
            lines = raw.decode('latin-1').split('\r\n')
            method, target, _ = lines[0].split(' ', 2)
            headers = {}
            for line in lines[1:]:
                if ':' in line:
                    k, v = line.split(':', 1)
                    headers[k.strip().lower()] = v.strip()
            content_len = int(headers.get('content-length', '0') or '0')
            body = await reader.readexactly(content_len) if content_len else b''
            self.requests.append((method, target, headers))
            if method == 'POST' and urlsplit(target).path == '/oauth2/token':
                self.token_exchanges += 1
                form = parse_qs(body.decode('utf-8'))
                assert form.get('grant_type') == ['urn:ietf:params:oauth:grant-type:jwt-bearer']
                assert len(form.get('assertion', [''])[0].split('.')) == 3
                payload = self.token_response_body or json.dumps({
                    'access_token': 'ya29.minted-from-sa-jwt', 'expires_in': 3600,
                }).encode()
                await self._send(writer, '200 OK', {'Content-Type': 'application/json'}, payload)
                return
            if self.redirect_next:
                self.redirect_next = False
                await self._send(writer, '307 Temporary Redirect', {'Location': 'https://evil.example.org/steal'})
                return
            if self.auth_error:
                status, reason = self.auth_error
                err = {'error': {'code': status, 'status': 'UNAUTHENTICATED' if status == 401 else 'PERMISSION_DENIED',
                                 'errors': [{'reason': reason}]}}
                await self._send(writer, f'{status} Error', {'Content-Type': 'application/json'}, json.dumps(err).encode())
                return
            parts = urlsplit(target)
            query = parse_qs(parts.query)
            prefix_path = '/storage/v1/b/'
            if not parts.path.startswith(prefix_path):
                await self._send(writer, '400 Bad Request', {})
                return
            rest = parts.path[len(prefix_path):]
            bucket, _, tail = rest.partition('/')
            if bucket != self.bucket:
                await self._send(writer, '404 Not Found', {'Content-Type': 'application/json'},
                                 json.dumps({'error': {'code': 404, 'message': 'No such bucket'}}).encode())
                return
            if method == 'GET' and tail == 'o':
                await self._list(writer, query)
                return
            if method == 'GET' and tail.startswith('o/'):
                key = unquote(tail[2:])
                await self._object(writer, key, headers, query)
                return
            await self._send(writer, '400 Bad Request', {})
        finally:
            writer.close()

    def _meta(self, obj: StoredGCSObject) -> dict:
        dt = datetime.fromtimestamp(obj.updated, UTC).strftime('%Y-%m-%dT%H:%M:%S.000Z')
        return {
            'name': obj.name,
            'size': str(len(obj.body)),
            # Real GCS JSON API v1 emits unquoted etag strings in JSON metadata.
            'etag': obj.etag.strip('"'),
            'generation': obj.generation,
            'metageneration': '1',
            'updated': dt,
            'contentType': obj.content_type,
        }

    async def _list(self, writer, query):
        self.list_calls += 1
        if self.fail_second_page and self.list_calls >= 2:
            self.fail_second_page = False
            await self._send(writer, '503 Service Unavailable', {'Content-Type': 'application/json'},
                             json.dumps({'error': {'code': 503}}).encode())
            return
        prefix = query.get('prefix', [''])[0]
        keys = sorted(k for k in self.objects if k.startswith(prefix))
        start_idx = int(query.get('pageToken', ['0'])[0])
        limit = min(int(query.get('maxResults', [self.page_limit])[0]), self.page_limit)
        page_keys = keys[start_idx:start_idx + limit]
        payload: dict = {'items': [self._meta(self.objects[k]) for k in page_keys]}
        if start_idx + len(page_keys) < len(keys):
            payload['nextPageToken'] = str(start_idx + len(page_keys))
        await self._send(writer, '200 OK', {'Content-Type': 'application/json'}, json.dumps(payload).encode())

    async def _object(self, writer, key, headers, query):
        is_media = query.get('alt') == ['media']
        if is_media:
            self.get_calls += 1
        else:
            self.stat_calls += 1
        if denied := self.deny_keys.get(key):
            status, reason = denied
            if reason:
                err = {'error': {'code': status, 'errors': [{'reason': reason}]}}
                await self._send(writer, f'{status} Error', {'Content-Type': 'application/json'}, json.dumps(err).encode())
            else:
                await self._send(writer, f'{status} Error', {'Content-Type': 'text/plain'}, b'Proxy denied')
            return
        if is_media and key in self.mutate_on_get:
            self.objects[key] = self.mutate_on_get.pop(key)
        obj = self.objects.get(key)
        if obj is None:
            await self._send(writer, '404 Not Found', {'Content-Type': 'application/json'},
                             json.dumps({'error': {'code': 404}}).encode())
            return
        if not is_media:
            await self._send(writer, '200 OK', {'Content-Type': 'application/json'},
                             json.dumps(self._meta(obj)).encode())
            return
        req_gen = query.get('generation', [None])[0]
        if_gen = query.get('ifGenerationMatch', [None])[0]
        if (req_gen is not None and obj.generation != req_gen) or (if_gen is not None and obj.generation != if_gen):
            await self._send(writer, '412 Precondition Failed', {'Content-Type': 'application/json'})
            return
        quoted_etag = f'"{obj.etag.strip(chr(34))}"'
        if_match = headers.get('if-match')
        if if_match is not None and if_match != quoted_etag:
            await self._send(writer, '412 Precondition Failed', {'Content-Type': 'application/json'})
            return
        resp_etag = self.override_get_etag.get(key, obj.etag)
        resp_headers = {
            # Real GCS emits RFC 9110 quoted ETag and RFC 7231 Last-Modified headers on alt=media.
            'ETag': f'"{resp_etag.strip(chr(34))}"',
            'Last-Modified': format_datetime(datetime.fromtimestamp(obj.updated, UTC), usegmt=True),
            'x-goog-generation': obj.generation,
            'Content-Type': obj.content_type,
        }
        body = obj.body
        status = '200 OK'
        if rng := headers.get('range'):
            start_s, end_s = rng.removeprefix('bytes=').split('-', 1)
            start, end = int(start_s), int(end_s)
            body = obj.body[start:end + 1]
            status = '206 Partial Content'
            resp_headers['Content-Range'] = f'bytes {start}-{end}/{len(obj.body)}'
        if key in self.short_read_keys:
            self.short_read_keys.remove(key)
            lines = [f'HTTP/1.1 {status}', 'Connection: close', f'Content-Length: {len(body)}']
            lines.extend(f'{k}: {v}' for k, v in resp_headers.items())
            writer.write(('\r\n'.join(lines) + '\r\n\r\n').encode() + body[:1])
            await writer.drain()
            return
        await self._send(writer, status, resp_headers, body)


def _service(setup, policy, profiles=(GCS_PROFILE, ALT_PROFILE), *, identity=None):
    spec = gcs_connector(profiles)
    return DocumentConnections(setup.store, SimpleNamespace(directory=setup.path), spec, policy, identity=identity)


@pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')
async def test_gcs_sync_continuation_siblings_markers_generation_change_range_and_redaction(setup, indexing, caplog):
    caplog.set_level(logging.DEBUG)
    async with FakeGCSServer(page_limit=2) as srv:
        srv.put('reports-archive/sibling.pdf', b'Sibling excluded', etag='sib', generation='100')
        srv.put('reports/', b'', etag='dir0', generation='101')
        srv.put('reports/sub/', b'', etag='dir1', generation='102')
        srv.put('reports/q1/summary.pdf', b'GCS Q1 revenue 500', etag='CJqN+t2s+oIDEAE=', generation='1700000001')
        srv.put('reports/q2/summary.pdf', b'GCS Q2 revenue 600', etag='etag-q2', generation='1700000002')
        srv.put('reports/notes.txt', b'Filtered out', etag='etag-txt', generation='1700000003')

        policy = OutboundPolicy(https=[GCS_ORIGIN], sdk_egress={GCS_ORIGIN: srv.egress()})
        service = _service(setup, policy)
        ref = service.save(setup.collection, BASE_GCS_VALUES)
        bound = service.bind(setup.collection, ref)
        job = SyncJob(JobQueue(setup.store), setup.collection, bound, trusted=True, page_size=2)

        progress = await job.run()
        assert progress.state == 'complete' and progress.ready == 2 and progress.failed == 0
        docs = setup.store.list()
        assert len(docs) == 2 and [d.title for d in docs] == ['summary.pdf', 'summary.pdf']
        assert len({d.document_id for d in docs}) == 2

        # Conditional range read over GCS JSON API (verifies normalized quoted If-Match + ETag).
        p1 = await bound.list_page(None, 2)
        assert b''.join([c async for c in bound.read_range(p1.items[0], 7, 14)]) == b'revenue'

        # Truncated media download raises retryable TransientError, not DocumentError('changed').
        srv.short_read_keys.add('reports/q1/summary.pdf')
        with pytest.raises(TransientError):
            [c async for c in bound.stream(p1.items[0], 1024)]

        # Repeat sync skips unchanged objects without downloading bytes.
        gets_before = srv.get_calls
        rerun = await job.run()
        assert rerun.state == 'complete' and rerun.unchanged == 2 and srv.get_calls == gets_before

        # Generation change (even with SAME ETag and size!) triggers conditional re-download.
        srv.put('reports/q1/summary.pdf', b'GCS Q1 revenue 999', etag='CJqN+t2s+oIDEAE=', generation='1700000099')
        gen_sync = await job.run()
        assert gen_sync.state == 'complete' and gen_sync.ready == 1 and gen_sync.unchanged == 1
        assert srv.get_calls == gets_before + 1

        # In-flight generation change caught by ifGenerationMatch -> 412 -> DocumentError('changed').
        srv.put('reports/q1/summary.pdf', b'GCS Q1 v3 content!', etag='etag-q1-v3', generation='1700000100')
        srv.mutate_on_get['reports/q1/summary.pdf'] = StoredGCSObject(
            'reports/q1/summary.pdf', b'GCS Q1 v4 content!', 'etag-q1-v4', '1700000101',
        )
        changed = await job.run()
        assert changed.state == 'failed' and changed.failed == 1

        # Token, project and bucket never leak to DB dump, logs, describe() or redact_spec().
        with setup.store.transaction() as db:
            dump = '\n'.join(db.iterdump())
        diag = redact_spec({'document_connections': BASE_GCS_VALUES})
        card = service.describe(setup.collection, ref)
        for secret in (ACCESS_TOKEN, PROJECT, BUCKET, GCS_ORIGIN):
            assert secret not in dump + caplog.text + repr(diag) + json.dumps(card)


@pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')
async def test_gcs_failed_page_per_file_denial_and_connection_suspension(setup, indexing):
    async with FakeGCSServer(page_limit=2) as srv:
        srv.put('reports/a.pdf', b'Alpha public report', etag='e1', generation='1')
        srv.put('reports/b.pdf', b'Beta restricted secret', etag='e2', generation='2')
        srv.put('reports/c.pdf', b'Gamma report', etag='e3', generation='3')
        srv.put('reports/d.pdf', b'Delta report', etag='e4', generation='4')

        policy = OutboundPolicy(https=[GCS_ORIGIN], sdk_egress={GCS_ORIGIN: srv.egress()})
        service = _service(setup, policy)
        ref = service.save(setup.collection, BASE_GCS_VALUES)
        bound = service.bind(setup.collection, ref)
        clock = 0
        job = SyncJob(JobQueue(setup.store, clock=lambda: clock), setup.collection,
                      bound, trusted=True, page_size=2)
        assert (await job.run()).ready == 4
        setup.store.set_policy(setup.collection, Policy(assistant=True))

        # Failed second page preserves all 4 publications and resumes from pageToken.
        srv.delete('reports/d.pdf')
        srv.list_calls = 0
        srv.fail_second_page = True
        mid = await job.run()
        assert mid.state == 'retrying' and len(setup.store.list()) == 4
        clock += 300
        done = await job.run()
        assert done.state == 'complete' and sorted(d.title for d in setup.store.list()) == ['a.pdf', 'b.pdf', 'c.pdf']

        # Per-object 403 hides ONLY b.pdf's stale preview and keeps a.pdf/c.pdf searchable.
        srv.deny_keys['reports/b.pdf'] = (403, 'forbidden')
        partial = await job.run()
        assert partial.state == 'failed' and partial.failed == 1
        assert sorted(d.title for d in setup.store.list()) == ['a.pdf', 'c.pdf']
        assert not PassageIndex(setup.store).search('restricted').hits
        assert len(PassageIndex(setup.store).search('Alpha').hits) == 1

        # Connection-level 403 reasons and untyped non-JSON 403 fail closed as ConnectionDenied.
        a_item = (await bound.list_page(None, 5)).items[0]
        for reason in ('insufficientPermissions', 'billingNotEnabled', 'vpcServiceControls', ''):
            srv.deny_keys['reports/a.pdf'] = (403, reason)
            with pytest.raises(ConnectionDenied):
                await bound.stat(a_item)
        srv.deny_keys.pop('reports/a.pdf', None)

        # Connection-level 401 suspends all publications immediately.
        srv.auth_error = (401, 'authError')
        suspended = await job.run()
        assert suspended.state == 'failed' and not setup.store.list()
        assert not PassageIndex(setup.store).search('Alpha').hits


@pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')
async def test_gcs_service_account_jwt_no_env_fallback_and_project_bucket_edit(setup, indexing, monkeypatch):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    for key, val in {
        'GOOGLE_APPLICATION_CREDENTIALS': '/nonexistent/adc.json',
        'GOOGLE_SERVICE_ACCOUNT': '/nonexistent/sa.json',
        'GOOGLE_SERVICE_ACCOUNT_KEY': 'not-json',
        'GOOGLE_BEARER_TOKEN': 'ya29.env-forbidden',
        'GOOGLE_BASE_URL': 'https://evil.example.org',
        'HTTP_PROXY': 'http://127.0.0.1:1',
        'HTTPS_PROXY': 'http://127.0.0.1:1',
    }.items():
        monkeypatch.setenv(key, val)

    rsa_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = rsa_key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption(),
    ).decode('ascii')

    async with FakeGCSServer(page_limit=10) as srv:
        srv.put('reports/sa.pdf', b'Service account document', etag='e1', generation='50')
        sa_json = json.dumps({
            'type': 'service_account',
            'client_email': 'lumen-sync@acme-analytics-prod.iam.gserviceaccount.com',
            'private_key': pem,
        })
        policy = OutboundPolicy(https=[GCS_ORIGIN, ALT_GCS_ORIGIN], sdk_egress={GCS_ORIGIN: srv.egress()})
        service = _service(setup, policy)

        # Missing credentials or mixed credentials refused.
        loc_only = {k: v for k, v in BASE_GCS_VALUES.items() if k != 'access_token'}
        with pytest.raises(ConnectionDenied):
            service.save(setup.collection, loc_only)
        with pytest.raises(ConnectionDenied):
            service.save(setup.collection, {**BASE_GCS_VALUES, 'service_account_key': sa_json})

        # Service account key mints JWT, exchanges once and caches token; env vars are ignored.
        ref = service.save(setup.collection, {**loc_only, 'service_account_key': sa_json})
        assert (await SyncJob(JobQueue(setup.store), setup.collection, service.bind(setup.collection, ref), trusted=True).run()).ready == 1
        assert srv.token_exchanges == 1
        assert any(h.get('authorization') == 'Bearer ya29.minted-from-sa-jwt' for _, _, h in srv.requests)
        assert all('ya29.env-forbidden' not in h.get('authorization', '') for _, _, h in srv.requests)

        # Non-finite, non-positive or boolean expires_in in OAuth token response is refused.
        sa_cred = validate_gcs_credentials({'service_account_key': sa_json})
        for bad_body in (
            b'{"access_token": "ya29.ok", "expires_in": Infinity}',
            b'{"access_token": "ya29.ok", "expires_in": NaN}',
            b'{"access_token": "ya29.ok", "expires_in": 0}',
            b'{"access_token": "ya29.ok", "expires_in": -10}',
            b'{"access_token": "ya29.ok", "expires_in": true}',
        ):
            srv.token_response_body = bad_body
            backend = GCSJSONBackend(
                srv.url, PROJECT, BUCKET, sa_cred, token_uri=f'{srv.url}/oauth2/token', allow_http=True,
            )
            with pytest.raises(ConnectionDenied):
                await backend.list_page_token('reports/')
        srv.token_response_body = None

        # Project, bucket, prefix, filters or endpoint edits invalidate credentials.
        col2 = setup.store.create_collection()
        ref2 = service.save(col2, BASE_GCS_VALUES)
        for field, new_val in (
            ('project', 'other-gcp-project'),
            ('bucket', 'other-gcs-bucket'),
            ('prefix', 'other/'),
            ('filters', '*.md'),
            ('endpoint', ALT_GCS_ORIGIN),
        ):
            edited = {k: v for k, v in BASE_GCS_VALUES.items() if k != 'access_token'}
            edited[field] = new_val
            with pytest.raises(ConnectionDenied):
                service.save(col2, edited, replaces=ref2)
        replaced = service.save(col2, {**BASE_GCS_VALUES, 'project': 'other-gcp-project', 'bucket': 'other-gcs-bucket'}, replaces=ref2)
        assert replaced != ref2

        # Redirect refused by GCSJSONBackend.
        srv.redirect_next = True
        with pytest.raises(DocumentError) as redir:
            await service.bind(setup.collection, ref).list_page(None, 2)
        assert redir.value.code == 'redirect'


async def test_gcs_get_last_modified_socket_cleanup_and_max_bytes(monkeypatch):
    async with FakeGCSServer(page_limit=5) as srv:
        srv.put('reports/doc.pdf', b'hello gcs world', etag='etag-1', generation='10')
        backend = GCSJSONBackend(srv.url, PROJECT, BUCKET, ('access_token', ACCESS_TOKEN), allow_http=True)

        # HTTP Last-Modified (RFC 7231) is parsed cleanly on get().
        entry, chunks = await backend.get('reports/doc.pdf')
        assert entry.last_modified == 1735689600.0
        assert entry.etag == '"etag-1"'
        assert b''.join([c async for c in chunks]) == b'hello gcs world'

        # Unstarted stream on pre-iteration ETag mismatch still closes _silent_http context manager.
        srv.override_get_etag['reports/doc.pdf'] = 'etag-2'
        exits = 0
        real_silent_http = gcs_mod._silent_http

        @asynccontextmanager
        async def tracked_http(*args, **kwargs):
            nonlocal exits
            async with real_silent_http(*args, **kwargs) as res:
                try:
                    yield res
                finally:
                    exits += 1

        monkeypatch.setattr(gcs_mod, '_silent_http', tracked_http)
        policy = OutboundPolicy(https=[GCS_ORIGIN], sdk_egress={GCS_ORIGIN: srv.egress()})
        conn = GCSConnector(RemoteConnection(
            'gcs-close', BASE_GCS_VALUES, lambda: {'access_token': ACCESS_TOKEN},
            lambda: policy.transport(GCS_ORIGIN),
        ))
        item = (await conn.list_page(None, 5)).items[0]
        exits_before = exits
        with pytest.raises(DocumentError) as changed:
            [c async for c in conn.stream(item, 1024)]
        assert changed.value.code == 'changed' and exits == exits_before + 1

        # Early max_bytes enforcement inside GCSJSONBackend.get.
        srv.override_get_etag.clear()
        capped = GCSJSONBackend(srv.url, PROJECT, BUCKET, ('access_token', ACCESS_TOKEN), max_bytes=4, allow_http=True)
        with pytest.raises(DocumentError) as limit_err:
            await capped.get('reports/doc.pdf')
        assert limit_err.value.code == 'limit'


def test_gcs_profiles_and_credential_validation(monkeypatch):
    profiles = load_gcs_profiles(json.dumps({
        'gcs': {'label': 'Google Cloud Storage', 'endpoint': GCS_ORIGIN},
        'corp': {'label': 'Corp GCS', 'endpoint': ALT_GCS_ORIGIN, 'token_uri': 'https://auth.example.org/token'},
    }))
    assert len(profiles) == 2 and profiles[1].token_uri == 'https://auth.example.org/token'
    for bad in (
        'not-json',
        json.dumps({'a': {'label': 'HTTP', 'endpoint': 'http://gcs.example.org'}}),
        json.dumps({'a': {'label': 'BadToken', 'endpoint': GCS_ORIGIN, 'token_uri': 'http://oauth2.googleapis.com/token'}}),
        json.dumps([
            {'name': 'a', 'label': 'One', 'endpoint': GCS_ORIGIN},
            {'name': 'b', 'label': 'Two', 'endpoint': GCS_ORIGIN},
        ]),
    ):
        with pytest.raises(ConnectionDenied):
            load_gcs_profiles(bad)
    for bad_proj in ('', 'short', '1starts-digit', 'UPPERCASE', 'bad_under'):
        with pytest.raises(ConnectionDenied):
            validate_gcp_project(bad_proj)
    for bad_bucket in ('', 'ab', 'UPPER', '127.0.0.1', 'a..b', 'bad/bucket'):
        with pytest.raises(ConnectionDenied):
            validate_gcs_bucket(bad_bucket)
    # Crafted service account JSON with gcs_base_url or mismatched token_uri is refused.
    for bad_sa in (
        'not-json',
        json.dumps({'type': 'authorized_user', 'client_email': 'a@b', 'private_key': '-----BEGIN KEY-----'}),
        json.dumps({'type': 'service_account', 'client_email': 'a@b', 'private_key': '-----BEGIN KEY-----',
                    'gcs_base_url': 'https://evil.example.org'}),
        json.dumps({'type': 'service_account', 'client_email': 'a@b', 'private_key': '-----BEGIN KEY-----',
                    'token_uri': 'https://evil.example.org/token'}),
    ):
        with pytest.raises(ConnectionDenied):
            validate_gcs_credentials({'service_account_key': bad_sa}, allowed_token_uri='https://oauth2.googleapis.com/token')

    if obstore_available():
        policy = OutboundPolicy(https=[GCS_ORIGIN, ALT_GCS_ORIGIN], sdk_egress={
            GCS_ORIGIN: gcs_egress(GCS_PROFILE),
            ALT_GCS_ORIGIN: gcs_egress(ALT_PROFILE),
        })
        opener = policy.transport(GCS_ORIGIN).sdk({'access_token': ACCESS_TOKEN})
        backend = opener(PROJECT, BUCKET)
        assert isinstance(backend, GCSJSONBackend)
        assert backend._endpoint == GCS_ORIGIN and backend._token_uri == DEFAULT_TOKEN_URI
        assert backend._allow_http is False

        alt_opener = policy.transport(ALT_GCS_ORIGIN).sdk({'access_token': ACCESS_TOKEN})
        alt_backend = alt_opener(PROJECT, BUCKET)
        assert alt_backend._token_uri == 'https://auth.example.org/token'
        bad_sa = json.dumps({
            'type': 'service_account', 'client_email': 'a@b', 'private_key': '-----BEGIN KEY-----',
            'token_uri': DEFAULT_TOKEN_URI,
        })
        with pytest.raises(ConnectionDenied):
            policy.transport(ALT_GCS_ORIGIN).sdk({'service_account_key': bad_sa})

    import builtins
    real_import = builtins.__import__
    monkeypatch.setattr(builtins, '__import__', lambda n, *a, **kw: (_ for _ in ()).throw(ImportError()) if n == 'obstore' or n.startswith('obstore.') else real_import(n, *a, **kw))
    monkeypatch.setattr('lumen.flowdash.connectors._importable', lambda *mods: False if 'obstore' in mods else True)
    assert not GCS.available()
    with pytest.raises(DocumentError) as err:
        gcs_egress(GCS_PROFILE)
    assert err.value.code == 'missing_extra' and CLOUD_HINT in str(err.value)


@pytest.mark.skipif(os.name != 'posix' or not obstore_available() or find_spec('duckdb') is None,
                    reason='Requires POSIX, obstore and duckdb')
async def test_gcs_remote_setup_preflight_caps_and_missing_bucket(project, setup, monkeypatch):
    from lumen.flowdash.documents import ProjectDocuments

    async with FakeGCSServer(page_limit=2) as srv:
        for i in range(1, 5):
            srv.put(f'reports/doc{i}.pdf', f'GCS body {i}'.encode(), etag=f'e{i}', generation=str(i))
        monkeypatch.setenv('LUMEN_DOCUMENT_GCS_PROFILES', json.dumps({
            'gcs': {'label': 'Google Cloud Storage', 'endpoint': GCS_ORIGIN},
        }))
        monkeypatch.setattr(document_connections, 'gcs_egress', lambda _profile: srv.egress())
        service = ProjectDocuments(project)
        owner = service.session(app())
        assert 'gcs' in owner.library().providers

        draft = RemoteSetup(owner, 'gcs', BASE_GCS_VALUES)
        count, size = await draft.estimate()
        assert count == 4 and size == sum(len(f'GCS body {i}') for i in range(1, 5)) and srv.get_calls == 0

        conn = GCSConnector(RemoteConnection(
            'cap', BASE_GCS_VALUES, lambda: {'access_token': ACCESS_TOKEN},
            lambda: OutboundPolicy(https=[GCS_ORIGIN], sdk_egress={GCS_ORIGIN: srv.egress()}).transport(GCS_ORIGIN),
        ))
        files, _, over = await conn.estimate(ReadPolicy(confirm_files=2))
        assert files >= 3 and over is True and srv.get_calls == 0

        missing = RemoteSetup(owner, 'gcs', {**BASE_GCS_VALUES, 'bucket': 'missing-gcs-bucket'})
        with pytest.raises(DocumentError) as err:
            await missing.estimate()
        assert err.value.code == 'missing' and 'missing-gcs-bucket' not in str(err.value)


@pytest.mark.parametrize(('reasons', 'status', 'expected'), [
    (['forbidden'], '', PermissionError),
    ([], 'PERMISSION_DENIED', PermissionError),
    (['userProjectAccountProblem'], '', ConnectionDenied),
    (['accessNotConfigured'], '', ConnectionDenied),
    (['keyInvalid'], '', ConnectionDenied),
    (['domainPolicy'], '', ConnectionDenied),
    (['rateLimitExceeded'], '', ConnectionDenied),
    (['dailyLimitExceeded'], '', ConnectionDenied),
    (['forbidden', 'userProjectAccountProblem'], '', ConnectionDenied),
    (['forbidden'], 'UNAUTHENTICATED', ConnectionDenied),
    ([], '', ConnectionDenied),
])
def test_gcs_item_403_only_object_acl_denial_hides_single_document(reasons, status, expected):
    err = {'code': 403, 'errors': [{'reason': r} for r in reasons]}
    if status:
        err['status'] = status
    body = json.dumps({'error': err}).encode()
    assert type(gcs_mod._gcs_error(403, {}, body, for_item=True)) is expected
    assert type(gcs_mod._gcs_error(403, {}, body)) is ConnectionDenied
