"""S3 and S3-compatible prefix sync over optional obstore and fake object APIs."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import traceback

from dataclasses import dataclass, replace
from datetime import UTC, datetime
from email.utils import format_datetime
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.parse import parse_qs, unquote, urlsplit
from xml.sax.saxutils import escape

import pytest

from lumen.documents import DocumentError, worker
from lumen.documents.connectors.base import ConnectionDenied, RemoteConnection
from lumen.documents.connectors.object_store import (
    CLOUD_HINT, ObjectEntry, ObjectStoreConnector, ObstoreBackend, S3Profile,
    normalize_prefix, obstore_available, parse_filters, s3_egress,
    validate_bucket,
)
from lumen.documents.connectors.transport import OutboundPolicy
from lumen.documents.index import PassageIndex
from lumen.documents.jobs import JobQueue, TransientError
from lumen.documents.policy import Policy
from lumen.documents.strategy import ReadPolicy
from lumen.documents.sync import SyncJob
from lumen.flowdash import document_connections
from lumen.flowdash.document_connections import (
    S3, DocumentConnections, RemoteSetup, load_s3_profiles, s3_connector,
)
from lumen.flowdash.redact import redact_spec
from lumen.tests.flowdash import test_document_connections
from lumen.tests.flowdash._documents import (  # noqa: F401 (pytest fixtures)
    app, document_project, document_spec,
)

indexing = test_document_connections.indexing
setup = test_document_connections.setup

S3_ORIGIN = 'https://s3.us-east-1.amazonaws.com'
COMPAT_ORIGIN = 'https://objects.example.org'
PROFILE = S3Profile('aws-east', 'AWS S3 (us-east-1)', S3_ORIGIN, 'us-east-1')
COMPAT_PROFILE = S3Profile('corp-s3', 'Corp Object Store', COMPAT_ORIGIN, 'us-east-1')
CREDS = {'access_key_id': 'AKIAEXPLICIT123456', 'secret_access_key': 'secret-canary-value'}
BUCKET = 'company-reports'
BASE_VALUES = {
    'endpoint': S3_ORIGIN,
    'bucket': BUCKET,
    'prefix': 'reports/',
    'filters': '*.pdf, *.md',
    **CREDS,
}


@dataclass
class StoredObject:
    key: str
    body: bytes
    etag: str
    version: str | None = None
    last_modified: float = 1735689600.0  # 2025-01-01T00:00:00Z
    content_type: str = ''


class FakeS3Server:
    """Faithful local S3 HTTP/XML server supporting ListObjectsV2, HEAD, GET, Range and errors."""

    def __init__(self, bucket: str = BUCKET, *, page_limit: int = 2):
        self.bucket = bucket
        self.page_limit = page_limit
        self.objects: dict[str, StoredObject] = {}
        self.requests: list[tuple[str, str, dict[str, str]]] = []
        self.list_calls = 0
        self.get_calls = 0
        self.head_calls = 0
        self.forbidden = False
        self.fail_second_page = False
        self.mutate_on_get: dict[str, StoredObject] = {}
        self.short_read_keys: set[str] = set()
        self.fail_keys: dict[str, int] = {}
        self._server = None
        self.url = ''

    def put(self, key: str, body: bytes, *, etag: str, version: str | None = None,
            last_modified: float = 1735689600.0, content_type: str = ''):
        self.objects[key] = StoredObject(key, body, etag, version, last_modified, content_type)

    def delete(self, key: str):
        self.objects.pop(key, None)

    async def __aenter__(self):
        self._server = await asyncio.start_server(self._handle, '127.0.0.1', 0)
        port = self._server.sockets[0].getsockname()[1]
        self.url = f'http://127.0.0.1:{port}'
        return self

    async def __aexit__(self, *exc):
        self._server.close()
        await self._server.wait_closed()

    def egress(self):
        obstore = pytest.importorskip('obstore')
        server_url = self.url

        def factory(credentials, *, timeout, max_bytes, before_request):
            access_key = credentials['access_key_id']
            secret_key = credentials['secret_access_key']
            token = credentials.get('session_token')

            def provider():
                return {
                    'access_key_id': access_key,
                    'secret_access_key': secret_key,
                    'token': token,
                    'expires_at': None,
                }

            def open_bucket(bucket: str):
                store = obstore.store.S3Store(
                    validate_bucket(bucket),
                    region='us-east-1',
                    default_region='us-east-1',
                    endpoint=server_url,
                    aws_endpoint_url_s3=server_url,
                    virtual_hosted_style_request=False,
                    skip_signature=False,
                    credential_provider=provider,
                    client_options={
                        'allow_http': True,
                        'proxy_url': 'http://127.0.0.1:1',
                        'proxy_excludes': '127.0.0.1',
                    },
                    retry_config={'max_retries': 0},
                )
                return ObstoreBackend(store, before_request=before_request)

            return open_bucket

        return factory

    async def _send(self, writer, status: str, headers: dict[str, str], body: bytes = b''):
        lines = [f'HTTP/1.1 {status}']
        headers = {'Connection': 'close', 'Content-Length': str(len(body)), **headers}
        for key, value in headers.items():
            lines.append(f'{key}: {value}')
        writer.write(('\r\n'.join(lines) + '\r\n\r\n').encode() + body)
        await writer.drain()

    async def _handle(self, reader, writer):
        try:
            raw = await reader.readuntil(b'\r\n\r\n')
            head_lines = raw.decode('latin-1').split('\r\n')
            method, target, _ = head_lines[0].split(' ', 2)
            headers = {}
            for line in head_lines[1:]:
                if ':' in line:
                    k, v = line.split(':', 1)
                    headers[k.strip().lower()] = v.strip()
            self.requests.append((method, target, headers))
            if self.forbidden:
                await self._send(writer, '403 Forbidden', {'Content-Type': 'application/xml'},
                                 b'<Error><Code>AccessDenied</Code></Error>')
                return
            parts = urlsplit(target)
            path = parts.path.lstrip('/')
            query = parse_qs(parts.query)
            bucket, _, key = path.partition('/')
            key = unquote(key)
            if bucket != self.bucket:
                await self._send(writer, '404 Not Found', {'Content-Type': 'application/xml'},
                                 b'<Error><Code>NoSuchBucket</Code></Error>')
                return
            if method == 'GET' and not key and query.get('list-type') == ['2']:
                await self._list(writer, query)
                return
            if method in ('HEAD', 'GET') and key:
                await self._object(writer, method, key, headers, query)
                return
            await self._send(writer, '400 Bad Request', {})
        finally:
            writer.close()

    async def _list(self, writer, query):
        self.list_calls += 1
        if self.fail_second_page and self.list_calls >= 2:
            self.fail_second_page = False
            await self._send(writer, '503 Service Unavailable', {'Content-Type': 'application/xml'},
                             b'<Error><Code>SlowDown</Code></Error>')
            return
        prefix = query.get('prefix', [''])[0]
        start_after = query.get('start-after', [None])[0]
        token = query.get('continuation-token', [None])[0]
        anchor = token or start_after
        keys = sorted(k for k in self.objects if k.startswith(prefix) and (anchor is None or k > anchor))
        limit = min(int(query.get('max-keys', [self.page_limit])[0]), self.page_limit)
        page = keys[:limit]
        truncated = len(keys) > limit
        items = []
        for k in page:
            obj = self.objects[k]
            dt = datetime.fromtimestamp(obj.last_modified, UTC).strftime('%Y-%m-%dT%H:%M:%S.000Z')
            items.append(
                f'<Contents><Key>{escape(obj.key)}</Key><LastModified>{dt}</LastModified>'
                f'<ETag>{escape(obj.etag)}</ETag><Size>{len(obj.body)}</Size></Contents>'
            )
        next_xml = f'<NextContinuationToken>{escape(page[-1])}</NextContinuationToken>' if truncated else ''
        xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006/03/01/">'
            f'<Name>{escape(self.bucket)}</Name><Prefix>{escape(prefix)}</Prefix>'
            f'<KeyCount>{len(page)}</KeyCount><IsTruncated>{"true" if truncated else "false"}</IsTruncated>'
            f'{next_xml}{"".join(items)}</ListBucketResult>'
        ).encode()
        await self._send(writer, '200 OK', {'Content-Type': 'application/xml'}, xml)

    async def _object(self, writer, method, key, headers, query):
        if method == 'HEAD':
            self.head_calls += 1
        else:
            self.get_calls += 1
        if status := self.fail_keys.get(key):
            await self._send(writer, f'{status} Error', {})
            return
        if method == 'GET' and key in self.mutate_on_get:
            self.objects[key] = self.mutate_on_get.pop(key)
        obj = self.objects.get(key)
        if obj is None:
            await self._send(writer, '404 Not Found', {})
            return
        req_ver = query.get('versionId', [None])[0]
        if req_ver is not None and obj.version != req_ver:
            await self._send(writer, '404 Not Found', {})
            return
        if_match = headers.get('if-match')
        if if_match is not None and if_match != obj.etag:
            await self._send(writer, '412 Precondition Failed', {})
            return
        resp_headers = {
            'ETag': obj.etag,
            'Last-Modified': format_datetime(datetime.fromtimestamp(obj.last_modified, UTC), usegmt=True),
            'Content-Type': obj.content_type or 'application/octet-stream',
        }
        if obj.version:
            resp_headers['x-amz-version-id'] = obj.version
        if method == 'HEAD':
            lines = ['HTTP/1.1 200 OK', 'Connection: close', f'Content-Length: {len(obj.body)}']
            lines.extend(f'{k}: {v}' for k, v in resp_headers.items())
            writer.write(('\r\n'.join(lines) + '\r\n\r\n').encode())
            await writer.drain()
            return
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
            # Claim full length but close early after 1 byte.
            lines = [f'HTTP/1.1 {status}', 'Connection: close', f'Content-Length: {len(body)}']
            lines.extend(f'{k}: {v}' for k, v in resp_headers.items())
            writer.write(('\r\n'.join(lines) + '\r\n\r\n').encode() + body[:1])
            await writer.drain()
            return
        await self._send(writer, status, resp_headers, body)


class FakeObjectBackend:
    """In-memory ObjectBackend for testing no-cursor replay, opaque keys and missing wheel."""

    def __init__(self, entries: list[tuple[ObjectEntry, bytes]], *, supports_offset: bool = True, filter_prefix: bool = True):
        self.supports_offset = supports_offset
        self.filter_prefix = filter_prefix
        self.entries = list(entries)
        self.list_calls = 0
        self.get_calls = 0

    async def list_chunks(self, prefix: str, *, offset: str | None = None, chunk_size: int = 256,
                          for_estimate: bool = False):
        self.list_calls += 1
        items = [
            e for e, _ in self.entries
            if (not self.filter_prefix or e.key.startswith(prefix)) and (offset is None or e.key > offset)
        ]
        for i in range(0, len(items), chunk_size):
            yield items[i:i + chunk_size]

    async def head(self, key: str) -> ObjectEntry:
        for entry, _ in self.entries:
            if entry.key == key:
                return entry
        raise DocumentError('changed', 'Object disappeared.')

    async def get(self, key: str, *, if_match: str | None = None, version: str | None = None,
                  byte_range: tuple[int, int] | None = None):
        self.get_calls += 1
        for entry, data in self.entries:
            if entry.key == key:
                if if_match and entry.etag != if_match:
                    raise DocumentError('changed', 'ETag mismatch.')
                if version and entry.version != version:
                    raise DocumentError('changed', 'Version mismatch.')
                chunk = data[byte_range[0]:byte_range[1]] if byte_range else data

                async def _chunks():
                    yield chunk

                return entry, _chunks()
        raise DocumentError('changed', 'Object disappeared.')


def _service(setup, policy, profiles=(PROFILE, COMPAT_PROFILE), *, identity=None):
    spec = s3_connector(profiles)
    return DocumentConnections(setup.store, SimpleNamespace(directory=setup.path), spec, policy, identity=identity)


@pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')
async def test_s3_sync_pagination_multipart_etag_range_unchanged_and_delete(setup, indexing, caplog):
    pytest.importorskip('obstore')
    caplog.set_level(logging.DEBUG)
    async with FakeS3Server(page_limit=2) as srv:
        srv.put('outside/ignore.pdf', b'outside', etag='"out-1"')
        srv.put('reports/', b'', etag='"dir-0"')
        srv.put('reports/image.png', b'png', etag='"img-1"')
        srv.put('reports/01-alpha.pdf', b'Alpha revenue 100', etag='"d41d8cd98f00b204e9800998ecf8427e-3"', version='v1')
        srv.put('reports/02-beta.pdf', b'Beta revenue 200', etag='"beta-etag-2"', version='v1')
        srv.put('reports/nested/03-gamma.pdf', b'Gamma revenue 300', etag='"gamma-etag-1"', version='v1')

        policy = OutboundPolicy(https=[S3_ORIGIN], sdk_egress={S3_ORIGIN: srv.egress()})
        service = _service(setup, policy)
        ref = service.save(setup.collection, BASE_VALUES)
        bound = service.bind(setup.collection, ref)
        job = SyncJob(JobQueue(setup.store), setup.collection, bound, trusted=True, page_size=2)

        progress = await job.run()
        assert progress.state == 'complete'
        assert progress.ready == 3 and progress.failed == 0
        assert srv.get_calls == 3
        titles = sorted(doc.title for doc in setup.store.list())
        assert titles == ['01-alpha.pdf', '02-beta.pdf', '03-gamma.pdf']

        # Multipart ETag is never stored as content_hash (must use stat fingerprint, not hash:etag).
        raw_item = (await ObjectStoreConnector(RemoteConnection(
            'id', {'endpoint': S3_ORIGIN, 'bucket': BUCKET, 'prefix': 'reports/'},
            lambda: CREDS, lambda: policy.transport(S3_ORIGIN),
        )).list_page(None, 10)).items[0]
        assert raw_item.content_hash is None
        assert 'd41d8cd98f00b204e9800998ecf8427e-3' in raw_item.validator

        # Conditional range stream through bound RangeConnector.
        page1 = await bound.list_page(None, 2)
        alpha = page1.items[0]
        chunks = [part async for part in bound.read_range(alpha, 6, 13)]
        assert b''.join(chunks) == b'revenue'
        with pytest.raises(DocumentError) as bad_range:
            await anext(bound.read_range(alpha, 10, 5))
        assert bad_range.value.code == 'range'

        # Repeat sync skips unchanged objects without downloading bytes or re-parsing.
        gets_before = srv.get_calls
        parses_before = worker._parse.await_count
        rerun = await job.run()
        assert rerun.state == 'complete' and rerun.unchanged == 3 and rerun.ready == 0
        assert srv.get_calls == gets_before
        assert worker._parse.await_count == parses_before

        # Complete listing infers deletion of a removed object.
        srv.delete('reports/02-beta.pdf')
        after_delete = await job.run()
        assert after_delete.state == 'complete' and after_delete.unchanged == 2
        assert sorted(doc.title for doc in setup.store.list()) == ['01-alpha.pdf', '03-gamma.pdf']

        # No bucket, key, ETag, endpoint or credentials leak in DB, logs or redacted diagnostics.
        with setup.store.transaction() as db:
            dump = '\n'.join(db.iterdump())
        diag = redact_spec({'document_connections': BASE_VALUES})
        for secret in (CREDS['access_key_id'], CREDS['secret_access_key'], BUCKET, S3_ORIGIN, 'd41d8cd98f00b204e9800998ecf8427e-3'):
            assert secret not in dump + caplog.text + repr(diag)


@pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')
async def test_s3_failed_second_page_preserves_publications_and_resumes(setup, indexing):
    pytest.importorskip('obstore')
    async with FakeS3Server(page_limit=2) as srv:
        for i in range(1, 5):
            srv.put(f'reports/doc{i}.pdf', f'Document {i} content'.encode(), etag=f'"e{i}"')
        policy = OutboundPolicy(https=[S3_ORIGIN], sdk_egress={S3_ORIGIN: srv.egress()})
        service = _service(setup, policy)
        ref = service.save(setup.collection, BASE_VALUES)
        clock = 0
        job = SyncJob(JobQueue(setup.store, clock=lambda: clock), setup.collection,
                      service.bind(setup.collection, ref), trusted=True, page_size=2)
        assert (await job.run()).ready == 4

        # Remove doc4 and fail page 2 transiently: deletes must NOT be inferred on incomplete listing.
        srv.delete('reports/doc4.pdf')
        srv.list_calls = 0
        srv.fail_second_page = True
        mid = await job.run()
        assert mid.state == 'retrying'
        assert len(setup.store.list()) == 4

        # Advance clock past retry backoff: listing completes and only then infers deletion.
        clock += 300
        done = await job.run()
        assert done.state == 'complete' and done.unchanged == 3
        assert sorted(doc.title for doc in setup.store.list()) == ['doc1.pdf', 'doc2.pdf', 'doc3.pdf']


@pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')
async def test_s3_in_flight_change_detected_on_etag_version_and_short_read(setup, indexing):
    pytest.importorskip('obstore')
    async with FakeS3Server(page_limit=10) as srv:
        srv.put('reports/changing.pdf', b'Original content 1', etag='"v1"', version='ver-1')
        srv.put('reports/short.pdf', b'Full payload bytes', etag='"s1"', version='ver-1')
        policy = OutboundPolicy(https=[S3_ORIGIN], sdk_egress={S3_ORIGIN: srv.egress()})
        service = _service(setup, policy)
        ref = service.save(setup.collection, BASE_VALUES)
        bound = service.bind(setup.collection, ref)

        # Mutate ETag right when GET arrives -> 412 Precondition Failed -> DocumentError('changed').
        srv.mutate_on_get['reports/changing.pdf'] = StoredObject(
            'reports/changing.pdf', b'Modified content 2', '"v2"', 'ver-2',
        )
        srv.short_read_keys.add('reports/short.pdf')
        job = SyncJob(JobQueue(setup.store), setup.collection, bound, trusted=True)
        res = await job.run()
        assert res.state == 'failed' and res.failed == 2 and not setup.store.list()

        # Retry succeeds once objects stabilize.
        job.retry_failed()
        # Next full sync picks up the new ETag/version cleanly.
        srv.mutate_on_get.clear()
        srv.short_read_keys.clear()
        res2 = await job.run()
        # Note: changing.pdf still had old validator in retry_failed so it stays changed until full sync.
        assert res2.ready == 1 and res2.failed == 1
        res3 = await job.run()
        assert res3.state == 'complete' and res3.ready == 1 and res3.unchanged == 1


@pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')
async def test_s3_403_suspends_connection_and_hides_publications(setup, indexing):
    pytest.importorskip('obstore')
    async with FakeS3Server(page_limit=10) as srv:
        srv.put('reports/secret.pdf', b'Confidential 2025', etag='"e1"')
        policy = OutboundPolicy(https=[S3_ORIGIN], sdk_egress={S3_ORIGIN: srv.egress()})
        service = _service(setup, policy)
        ref = service.save(setup.collection, BASE_VALUES)
        job = SyncJob(JobQueue(setup.store), setup.collection, service.bind(setup.collection, ref), trusted=True)
        assert (await job.run()).ready == 1
        assert len(setup.store.list()) == 1

        srv.forbidden = True
        denied = await job.run()
        assert denied.state == 'failed'
        assert not setup.store.list()


@pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')
async def test_s3_staged_progress_partial_search_cancel_and_restart(setup, indexing):
    pytest.importorskip('obstore')
    async with FakeS3Server(page_limit=2) as srv:
        srv.put('reports/01.pdf', b'Glacier melting accelerated in 2025', etag='"e1"')
        srv.put('reports/02.pdf', b'Volcano eruption summary', etag='"e2"')
        srv.put('reports/03.pdf', b'Tundra carbon balance', etag='"e3"')
        policy = OutboundPolicy(https=[S3_ORIGIN], sdk_egress={S3_ORIGIN: srv.egress()})
        service = _service(setup, policy)
        ref = service.save(setup.collection, BASE_VALUES)

        # Confirmation cap pauses discovery once discovered count exceeds confirm_files.
        job = SyncJob(
            JobQueue(setup.store), setup.collection, service.bind(setup.collection, ref),
            trusted=True, page_size=2, policy=ReadPolicy(confirm_files=2),
        )
        paused = await job.run()
        assert paused.state == 'paused' and paused.discovered == 3 and paused.partial

        # Pause/restart mid-indexing: fail 02.pdf on first pass so 01 and 03 become searchable immediately.
        srv.fail_keys['reports/02.pdf'] = 404
        restarted_service = _service(setup, policy)
        job2 = SyncJob(
            JobQueue(setup.store), setup.collection, restarted_service.bind(setup.collection, ref),
            trusted=True, page_size=2, policy=ReadPolicy(confirm_files=2),
        )
        partial = await job2.run(confirm=True)
        assert partial.state == 'failed' and partial.ready == 2 and partial.failed == 1 and partial.partial

        # Partial search finds already-indexed 01.pdf immediately and flags partial coverage.
        setup.store.set_policy(setup.collection, Policy(assistant=True))
        result = PassageIndex(setup.store).search('Glacier')
        assert result.status == 'partial' and len(result.hits) == 1 and 'Glacier' in result.hits[0].quote

        # Cancel discards scan; next fresh run indexes all 3 after 02.pdf recovers.
        job2.cancel()
        assert job2.progress().state == 'cancelled'
        srv.fail_keys.clear()
        done = await job2.run(confirm=True)
        assert done.state == 'complete' and done.ready == 1 and done.unchanged == 2 and not done.partial
        complete_search = PassageIndex(setup.store).search('Volcano')
        assert complete_search.status == 'ok' and len(complete_search.hits) == 1


@pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')
async def test_s3_no_env_fallback_and_operator_identity_only(setup, indexing, monkeypatch):
    pytest.importorskip('obstore')
    monkeypatch.setenv('AWS_ACCESS_KEY_ID', 'AKIAENVFORBIDDEN')
    monkeypatch.setenv('AWS_SECRET_ACCESS_KEY', 'env-secret-forbidden')
    monkeypatch.setenv('AWS_SESSION_TOKEN', 'env-token-forbidden')
    monkeypatch.setenv('AWS_ENDPOINT_URL', 'https://evil.example.org')
    monkeypatch.setenv('AWS_ENDPOINT_URL_S3', 'https://evil.example.org')
    monkeypatch.setenv('AWS_REGION', 'ap-south-1')
    monkeypatch.setenv('HTTP_PROXY', 'http://127.0.0.1:1')
    monkeypatch.setenv('HTTPS_PROXY', 'http://127.0.0.1:1')

    async with FakeS3Server() as srv:
        srv.put('reports/doc.pdf', b'Explicit creds only', etag='"e1"')
        policy = OutboundPolicy(https=[S3_ORIGIN], sdk_egress={S3_ORIGIN: srv.egress()})
        no_identity = _service(setup, policy)

        # Saving without credentials and without operator identity is refused (no env fallback!).
        loc_only = {k: v for k, v in BASE_VALUES.items() if k not in CREDS}
        with pytest.raises(ConnectionDenied):
            no_identity.save(setup.collection, loc_only)
        with pytest.raises(ConnectionDenied):
            no_identity.save(setup.collection, loc_only, use_identity=True)
        with pytest.raises(ConnectionDenied):
            no_identity.save(setup.collection, {**loc_only, 'session_token': 'only-token'})

        # Explicit credentials succeed and never send env token or env key.
        ref = no_identity.save(setup.collection, BASE_VALUES)
        await SyncJob(JobQueue(setup.store), setup.collection, no_identity.bind(setup.collection, ref), trusted=True).run()
        assert srv.requests
        for _, _, headers in srv.requests:
            assert 'AKIAENVFORBIDDEN' not in headers.get('authorization', '')
            assert 'x-amz-security-token' not in headers
            assert CREDS['access_key_id'] in headers.get('authorization', '')

        # Operator-enabled identity works when explicitly installed.
        identity = Mock(return_value={'access_key_id': 'AKIAOPERATORID', 'secret_access_key': 'operator-secret'})
        with_id = _service(setup, policy, identity=identity)
        col2 = setup.store.create_collection()
        ref2 = with_id.save(col2, loc_only, use_identity=True)
        srv.requests.clear()
        await SyncJob(JobQueue(setup.store), col2, with_id.bind(col2, ref2), trusted=True).run()
        assert any('AKIAOPERATORID' in h.get('authorization', '') for _, _, h in srv.requests)


@pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')
@pytest.mark.parametrize('field,new_value', [
    ('endpoint', COMPAT_ORIGIN),
    ('bucket', 'other-bucket'),
    ('prefix', 'other-prefix/'),
    ('filters', '*.md'),
    ('max_bytes', str(4 << 20)),
])
def test_s3_location_edit_requires_new_secrets(setup, field, new_value):
    policy = OutboundPolicy(https=[S3_ORIGIN, COMPAT_ORIGIN])
    service = _service(setup, policy)
    ref = service.save(setup.collection, BASE_VALUES)
    edited_without_secrets = {k: v for k, v in BASE_VALUES.items() if k not in CREDS}
    edited_without_secrets[field] = new_value
    with pytest.raises(ConnectionDenied):
        service.save(setup.collection, edited_without_secrets, replaces=ref)
    replacement = service.save(setup.collection, {**edited_without_secrets, **CREDS}, replaces=ref)
    assert replacement != ref


def test_s3_profiles_and_validation_restrict_endpoints():
    profiles = load_s3_profiles(json.dumps({
        'aws': {'label': 'AWS', 'endpoint': S3_ORIGIN, 'region': 'us-east-1'},
        'corp': {'label': 'Corp S3', 'endpoint': COMPAT_ORIGIN, 'region': 'eu-west-1', 'virtual_hosted_style': False},
    }))
    assert len(profiles) == 2 and profiles[1].endpoint == COMPAT_ORIGIN
    for bad in (
        'not-json',
        json.dumps({'bad': {'label': 'HTTP', 'endpoint': 'http://objects.example.org', 'region': 'us-east-1'}}),
        json.dumps({'bad': {'label': 'Local', 'endpoint': 'https://127.0.0.1:9000', 'region': 'us-east-1'}}),
        json.dumps({'bad': {'label': 'Path', 'endpoint': COMPAT_ORIGIN + '/path', 'region': 'us-east-1'}}),
        json.dumps([
            {'name': 'a', 'label': 'One', 'endpoint': S3_ORIGIN, 'region': 'us-east-1'},
            {'name': 'b', 'label': 'Two', 'endpoint': S3_ORIGIN, 'region': 'us-west-2'},
        ]),
    ):
        with pytest.raises(ConnectionDenied):
            load_s3_profiles(bad)
    for bad_bucket in ('', 'ab', 'UPPER', '127.0.0.1', 'bad/bucket', 'a..b'):
        with pytest.raises(ConnectionDenied):
            validate_bucket(bad_bucket)
    for bad_prefix in ('/leading', '../escape', 'a//b', 'a\\b', 'a?x=1'):
        with pytest.raises(ConnectionDenied):
            normalize_prefix(bad_prefix)
    for bad_filter in ('../a.pdf', 'a/b.pdf', 'a\\b.pdf'):
        with pytest.raises(ConnectionDenied):
            parse_filters(bad_filter)


async def test_object_store_opaque_keys_and_no_stable_cursor_relist():
    entries = [
        (ObjectEntry('reports/..weird/a.pdf', 5, '"e1"', 'v1'), b'hello'),
        (ObjectEntry('reports/sub/b.md', 5, '"e2"', 'v1'), b'world'),
        (ObjectEntry('reports/sub/c.pdf', 5, '"e3"', 'v1'), b'three'),
    ]
    backend = FakeObjectBackend(entries, supports_offset=False)
    policy = OutboundPolicy(https=[COMPAT_ORIGIN], sdk_egress={COMPAT_ORIGIN: lambda *a, **kw: lambda _: backend})
    connector = ObjectStoreConnector(RemoteConnection(
        'src', {'endpoint': COMPAT_ORIGIN, 'bucket': BUCKET, 'prefix': 'reports/'},
        lambda: CREDS, lambda: policy.transport(COMPAT_ORIGIN),
    ))

    # Paginate safely via replay cursor when backend lacks stable offset cursors.
    p1 = await connector.list_page(None, 2)
    assert not p1.complete and len(p1.items) == 2
    assert p1.items[0].external_id == 'reports/..weird/a.pdf' and p1.items[0].label == 'a.pdf'
    p2 = await connector.list_page(p1.cursor, 2)
    assert p2.complete and [i.external_id for i in p2.items] == ['reports/sub/c.pdf']
    assert backend.list_calls == 2

    # If the listing shifts mid-scan without a stable cursor, fail safe with DocumentError('changed').
    backend.entries.insert(0, (ObjectEntry('reports/00-new.pdf', 3, '"e0"'), b'new'))
    with pytest.raises(DocumentError) as err:
        await connector.list_page(p1.cursor, 2)
    assert err.value.code == 'changed'

    # Keys escaping the configured prefix are rejected.
    backend.filter_prefix = False
    backend.entries = [(ObjectEntry('other/escaped.pdf', 3, '"e9"'), b'bad')]
    with pytest.raises(DocumentError) as escaped:
        await connector.list_page(None, 2)
    assert escaped.value.code == 'incomplete'


def test_missing_obstore_wheel_fails_cleanly_without_breaking_http(monkeypatch, tmp_path):
    monkeypatch.setattr('lumen.flowdash.connectors._importable', lambda *mods: False if 'obstore' in mods else True)
    assert not S3.available()
    assert 'docs-cloud' in (S3.missing() or '')

    import builtins
    real_import = builtins.__import__

    def block_obstore(name, *args, **kwargs):
        if name == 'obstore' or name.startswith('obstore.'):
            raise ImportError('No module named obstore')
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', block_obstore)
    with pytest.raises(DocumentError) as err:
        s3_egress(PROFILE)
    assert err.value.code == 'missing_extra' and CLOUD_HINT in str(err.value)
    with pytest.raises(DocumentError) as err2:
        ObstoreBackend(object())
    assert err2.value.code == 'missing_extra'


@pytest.mark.skipif(os.name != 'posix' or not obstore_available() or find_spec('duckdb') is None,
                    reason='Requires POSIX, obstore and duckdb')
async def test_s3_remote_setup_preflight_restricts_to_operator_profiles(project, setup, monkeypatch):
    from lumen.flowdash.documents import ProjectDocuments

    async with FakeS3Server() as srv:
        srv.put('reports/q1.pdf', b'%PDF-1.4 q1', etag='"e1"')
        srv.put('reports/notes.md', b'# Notes', etag='"e2"')
        srv.put('reports/skip.txt', b'ignored by glob', etag='"e3"')
        monkeypatch.setenv('LUMEN_DOCUMENT_S3_PROFILES', json.dumps({
            'corp': {'label': 'Corp Object Store', 'endpoint': COMPAT_ORIGIN, 'region': 'us-east-1'},
        }))
        monkeypatch.setattr(document_connections, 's3_egress', lambda _profile: srv.egress())
        service = ProjectDocuments(project)
        owner = service.session(app())
        assert 's3' in owner.library().providers

        # Arbitrary endpoint outside operator profiles is refused.
        with pytest.raises(ConnectionDenied):
            await RemoteSetup(owner, 's3', {
                'endpoint': 'https://arbitrary.example.org', 'bucket': BUCKET, **CREDS,
            }).estimate()

        # Approved operator profile estimates only matching files without downloading bytes.
        draft = RemoteSetup(owner, 's3', {
            'endpoint': COMPAT_ORIGIN, 'bucket': BUCKET, 'prefix': 'reports/', 'filters': '*.pdf, *.md', **CREDS,
        })
        count, size = await draft.estimate()
        assert count == 2 and size == len(b'%PDF-1.4 q1') + len(b'# Notes') and not draft.over
        assert srv.get_calls == 0

        # Non-existent bucket reports missing on preflight without leaking bucket name.
        missing = RemoteSetup(owner, 's3', {
            'endpoint': COMPAT_ORIGIN, 'bucket': 'missing-bucket', **CREDS,
        })
        with pytest.raises(DocumentError) as err:
            await missing.estimate()
        assert err.value.code == 'missing' and 'missing-bucket' not in str(err.value)


def test_s3_egress_locks_store_config_to_profile_and_explicit_creds():
    pytest.importorskip('obstore')
    factory = s3_egress(COMPAT_PROFILE)
    policy = OutboundPolicy(https=[COMPAT_ORIGIN], sdk_egress={COMPAT_ORIGIN: factory})
    transport = policy.transport(COMPAT_ORIGIN)
    opener = transport.sdk(CREDS)
    backend = opener(BUCKET)
    store = backend._store
    assert store.config['bucket'] == BUCKET
    assert store.config['endpoint'] == COMPAT_ORIGIN
    assert store.config['endpoint_url_s3'] == COMPAT_ORIGIN
    assert store.config['region'] == 'us-east-1'
    assert store.config['skip_signature'] in (False, 'false')
    assert store.client_options['allow_http'] in (False, 'false')
    assert store.client_options['proxy_excludes'] == 'objects.example.org'
    assert store.credential_provider() == {
        'access_key_id': CREDS['access_key_id'],
        'secret_access_key': CREDS['secret_access_key'],
        'token': None,
        'expires_at': None,
    }
    for bad_creds in ({}, {'access_key_id': 'only'}, {'access_key_id': 'a', 'secret_access_key': 'b', 'extra': 'c'}):
        with pytest.raises(ConnectionDenied):
            transport.sdk(bad_creds)
