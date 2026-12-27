"""Azure Blob (obstore) and ADLS Gen2 (hierarchical DFS) document sync tests."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import os
import ssl

from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import format_datetime
from importlib.util import find_spec
from types import SimpleNamespace
from urllib.parse import (
    parse_qs, parse_qsl, unquote, urlsplit,
)
from xml.sax.saxutils import escape

import pytest

from lumen.documents import DocumentError
from lumen.documents.connectors import (
    azure as azure_mod, object_store as os_mod,
)
from lumen.documents.connectors.azure import (
    ADLSBackend, AzureConnector, AzureProfile, azure_egress,
    load_azure_profiles, validate_azure_account, validate_azure_container,
    validate_azure_credentials, validate_sas_token,
)
from lumen.documents.connectors.base import ConnectionDenied, RemoteConnection
from lumen.documents.connectors.object_store import (
    _MAX_TOKEN_PAGES, CLOUD_HINT, ObjectEntry, ObstoreBackend, _normalize_etag,
    _silent_http, obstore_available,
)
from lumen.documents.connectors.transport import OutboundPolicy
from lumen.documents.index import PassageIndex
from lumen.documents.jobs import JobQueue, TransientError
from lumen.documents.policy import Policy
from lumen.documents.strategy import ReadPolicy
from lumen.documents.sync import SyncJob
from lumen.flowdash import document_connections
from lumen.flowdash.document_connections import (
    AZURE, DocumentConnections, RemoteSetup, azure_connector,
)
from lumen.flowdash.redact import redact_spec
from lumen.tests.flowdash import test_document_connections
from lumen.tests.flowdash._documents import (  # noqa: F401 (pytest fixtures)
    app, document_project, document_spec,
)

indexing = test_document_connections.indexing
setup = test_document_connections.setup

BLOB_ORIGIN = 'https://contosostorage.blob.core.windows.net'
ADLS_ORIGIN = 'https://contosostorage.dfs.core.windows.net'
CUSTOM_ORIGIN = 'https://azure.example.org'
ACCOUNT = 'contosostorage'
CONTAINER = 'corp-container'
BLOB_PROFILE = AzureProfile('az-blob', 'Azure Blob', BLOB_ORIGIN, 'blob')
ADLS_PROFILE = AzureProfile('az-adls', 'ADLS Gen2', ADLS_ORIGIN, 'adls')
CUSTOM_PROFILE = AzureProfile('az-custom', 'Corp Azure', CUSTOM_ORIGIN, 'blob')
SAS_TOKEN = 'sv=2023-11-03&ss=b&srt=co&sp=rl&sig=canarySasSig123456'
BEARER_TOKEN = 'eyJ-canary-entra-bearer-token-value'
ACCOUNT_KEY = base64.b64encode(b'k' * 64).decode('ascii')

BASE_BLOB_VALUES = {
    'endpoint': BLOB_ORIGIN,
    'account': ACCOUNT,
    'container': CONTAINER,
    'prefix': 'reports/',
    'filters': '*.pdf, *.md',
    'sas_token': SAS_TOKEN,
}
BASE_ADLS_VALUES = {
    'endpoint': ADLS_ORIGIN,
    'account': ACCOUNT,
    'container': CONTAINER,
    'prefix': 'reports/',
    'filters': '*.pdf, *.md',
    'bearer_token': BEARER_TOKEN,
}


def _expected_shared_key_auth(
    method: str, account: str, key_b64: str, target: str, headers: dict[str, str],
) -> str:
    """Independent Azure Storage SharedKey (2023-11-03) signature verifier."""
    parts = urlsplit(target)
    content_length = headers.get('content-length', '')
    if content_length == '0':
        content_length = ''
    ms_headers = '\n'.join(
        f'{k}:{v.strip()}'
        for k, v in sorted(headers.items())
        if k.startswith('x-ms-')
    )
    grouped: dict[str, list[str]] = {}
    for k, v in parse_qsl(parts.query, keep_blank_values=True):
        grouped.setdefault(k.lower(), []).append(v)
    canon_query = ''.join(f'\n{k}:{",".join(sorted(vs))}' for k, vs in sorted(grouped.items()))
    canon_resource = f'/{account}{parts.path}{canon_query}'
    # Spec lines 0..11: VERB, Content-Encoding, Content-Language, Content-Length,
    # Content-MD5, Content-Type, Date, If-Modified-Since, If-Match, If-None-Match,
    # If-Unmodified-Since, Range.
    string_to_sign = '\n'.join((
        method.upper(),
        headers.get('content-encoding', ''),
        headers.get('content-language', ''),
        content_length,
        headers.get('content-md5', ''),
        headers.get('content-type', ''),
        '' if 'x-ms-date' in headers else headers.get('date', ''),
        headers.get('if-modified-since', ''),
        headers.get('if-match', ''),
        headers.get('if-none-match', ''),
        headers.get('if-unmodified-since', ''),
        headers.get('range', ''),
        ms_headers,
        canon_resource,
    ))
    digest = hmac.new(base64.b64decode(key_b64), string_to_sign.encode('utf-8'), hashlib.sha256).digest()
    return f'SharedKey {account}:{base64.b64encode(digest).decode("ascii")}'


@dataclass
class StoredAzureItem:
    key: str
    body: bytes
    etag: str
    version: str | None = None
    last_modified: float = 1735689600.0
    content_type: str = 'application/pdf'
    is_directory: bool = False


class FakeAzureBlobServer:
    """Local Azure Blob REST/XML server for testing obstore.store.AzureStore."""

    def __init__(
        self, container: str = CONTAINER, *, page_limit: int = 2,
        expected_sas_sig: str | None = 'canarySasSig123456',
        expected_bearer: str | None = BEARER_TOKEN,
        expected_account_key: str | None = ACCOUNT_KEY,
    ):
        self.container = container
        self.page_limit = page_limit
        self.expected_sas_sig = expected_sas_sig
        self.expected_bearer = expected_bearer
        self.expected_account_key = expected_account_key
        self.items: dict[str, StoredAzureItem] = {}
        self.requests: list[tuple[str, str, dict[str, str]]] = []
        self.list_calls = 0
        self.get_calls = 0
        self.head_calls = 0
        self.auth_error: tuple[int, str] | None = None
        self.fail_second_page = False
        self.deny_keys: dict[str, tuple[int, str]] = {}
        self.mutate_on_get: dict[str, StoredAzureItem] = {}
        self.short_read_keys: set[str] = set()
        self._server = None
        self.url = ''

    def put(self, key: str, body: bytes, *, etag: str, version: str | None = None,
            content_type: str = 'application/pdf', is_directory: bool = False):
        self.items[key] = StoredAzureItem(key, body, etag, version, content_type=content_type, is_directory=is_directory)

    def delete(self, key: str):
        self.items.pop(key, None)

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
            kind, value = validate_azure_credentials(credentials)

            def provider():
                if kind == 'bearer_token':
                    return {'token': value, 'expires_at': None}
                if kind == 'sas_token':
                    return {'sas_token': value, 'expires_at': None}
                return {'access_key': value, 'expires_at': None}

            def open_target(account: str, container: str):
                store = obstore.store.AzureStore(
                    validate_azure_container(container),
                    account_name=validate_azure_account(account),
                    endpoint=server_url,
                    use_emulator=False,
                    use_azure_cli=False,
                    skip_signature=False,
                    credential_provider=provider,
                    client_options={
                        'allow_http': True,
                        'proxy_url': 'http://127.0.0.1:1',
                        'proxy_excludes': '127.0.0.1',
                    },
                    retry_config={'max_retries': 0},
                )
                return ObstoreBackend(store, before_request=before_request, allow_item_denial=True)

            return open_target

        return factory

    def _check_auth(self, method: str, target: str, headers: dict[str, str], query: dict[str, list[str]]) -> bool:
        auth = headers.get('authorization', '')
        if auth.startswith('Bearer '):
            return self.expected_bearer is not None and auth == f'Bearer {self.expected_bearer}'
        if auth.startswith('SharedKey '):
            if self.expected_account_key is None:
                return False
            expected = _expected_shared_key_auth(method, ACCOUNT, self.expected_account_key, target, headers)
            return hmac.compare_digest(auth, expected)
        if 'sig' in query:
            return self.expected_sas_sig is not None and query['sig'] == [self.expected_sas_sig]
        return False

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
            self.requests.append((method, target, headers))
            if self.auth_error:
                status, code = self.auth_error
                body = b'' if method == 'HEAD' else f'<Error><Code>{code}</Code></Error>'.encode()
                await self._send(writer, f'{status} Error', {'Content-Type': 'application/xml', 'x-ms-error-code': code}, body)
                return
            parts = urlsplit(target)
            path = parts.path.lstrip('/')
            query = parse_qs(parts.query)
            if not self._check_auth(method, target, headers, query):
                body = b'' if method == 'HEAD' else b'<Error><Code>AuthenticationFailed</Code></Error>'
                await self._send(writer, '403 Forbidden', {'Content-Type': 'application/xml', 'x-ms-error-code': 'AuthenticationFailed'}, body)
                return
            container, _, key = path.partition('/')
            key = unquote(key)
            if container != self.container:
                await self._send(writer, '404 Not Found', {'Content-Type': 'application/xml', 'x-ms-error-code': 'ContainerNotFound'},
                                 b'<Error><Code>ContainerNotFound</Code></Error>')
                return
            if method == 'GET' and not key and query.get('comp') == ['list']:
                await self._list(writer, query)
                return
            if method in ('HEAD', 'GET') and key:
                await self._blob(writer, method, key, headers, query)
                return
            await self._send(writer, '400 Bad Request', {})
        finally:
            writer.close()

    async def _list(self, writer, query):
        self.list_calls += 1
        if self.fail_second_page and self.list_calls >= 2:
            self.fail_second_page = False
            await self._send(writer, '503 Service Unavailable', {'x-ms-error-code': 'ServerBusy'},
                             b'<Error><Code>ServerBusy</Code></Error>')
            return
        prefix = query.get('prefix', [''])[0]
        anchor = query.get('marker', [None])[0] or query.get('startFrom', [None])[0]
        keys = sorted(k for k in self.items if k.startswith(prefix) and (anchor is None or k > anchor))
        page = keys[:self.page_limit]
        next_marker = page[-1] if len(keys) > self.page_limit else ''
        blobs = []
        for k in page:
            obj = self.items[k]
            dt = format_datetime(datetime.fromtimestamp(obj.last_modified, UTC), usegmt=True)
            res_type = '<ResourceType>directory</ResourceType>' if obj.is_directory else ''
            ver_xml = f'<VersionId>{escape(obj.version)}</VersionId>' if obj.version else ''
            blobs.append(
                f'<Blob><Name>{escape(obj.key)}</Name>{ver_xml}<Properties>'
                f'<Last-Modified>{dt}</Last-Modified><Etag>{escape(obj.etag.strip(chr(34)))}</Etag>'
                f'<Content-Length>{len(obj.body)}</Content-Length>'
                f'<Content-Type>{escape(obj.content_type)}</Content-Type>{res_type}'
                f'</Properties></Blob>'
            )
        marker_xml = f'<NextMarker>{escape(next_marker)}</NextMarker>' if next_marker else '<NextMarker />'
        xml = (
            '<?xml version="1.0" encoding="utf-8"?>'
            f'<EnumerationResults ContainerName="{escape(self.container)}">'
            f'<Blobs>{"".join(blobs)}</Blobs>{marker_xml}</EnumerationResults>'
        ).encode()
        await self._send(writer, '200 OK', {'Content-Type': 'application/xml'}, xml)

    async def _blob(self, writer, method, key, headers, query):
        if method == 'HEAD':
            self.head_calls += 1
        else:
            self.get_calls += 1
        if denied := self.deny_keys.get(key):
            status, code = denied
            body = b'' if method == 'HEAD' else f'<Error><Code>{code}</Code></Error>'.encode()
            await self._send(writer, f'{status} Error', {'Content-Type': 'application/xml', 'x-ms-error-code': code}, body)
            return
        if method == 'GET' and key in self.mutate_on_get:
            self.items[key] = self.mutate_on_get.pop(key)
        obj = self.items.get(key)
        if obj is None or obj.is_directory:
            await self._send(writer, '404 Not Found', {'x-ms-error-code': 'BlobNotFound'})
            return
        req_ver = query.get('versionid', [None])[0]
        if req_ver is not None and obj.version != req_ver:
            await self._send(writer, '404 Not Found', {'x-ms-error-code': 'BlobNotFound'})
            return
        if_match = headers.get('if-match')
        if if_match is not None and if_match != f'"{obj.etag.strip(chr(34))}"':
            await self._send(writer, '412 Precondition Failed', {'x-ms-error-code': 'ConditionNotMet'})
            return
        resp_headers = {
            'ETag': f'"{obj.etag.strip(chr(34))}"',
            'Last-Modified': format_datetime(datetime.fromtimestamp(obj.last_modified, UTC), usegmt=True),
            'Content-Type': obj.content_type,
        }
        if obj.version:
            resp_headers['x-ms-version-id'] = obj.version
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
            lines = [f'HTTP/1.1 {status}', 'Connection: close', f'Content-Length: {len(body)}']
            lines.extend(f'{k}: {v}' for k, v in resp_headers.items())
            writer.write(('\r\n'.join(lines) + '\r\n\r\n').encode() + body[:1])
            await writer.drain()
            return
        await self._send(writer, status, resp_headers, body)


class FakeADLSServer:
    """Distinct hierarchical ADLS Gen2 DFS REST API stub with continuation tokens and per-file ACLs."""

    def __init__(
        self, filesystem: str = CONTAINER, *, page_limit: int = 2,
        expected_account_key: str | None = None,
    ):
        self.filesystem = filesystem
        self.page_limit = page_limit
        self.expected_account_key = expected_account_key
        self.items: dict[str, StoredAzureItem] = {}
        self.requests: list[tuple[str, str, dict[str, str]]] = []
        self.list_calls = 0
        self.get_calls = 0
        self.head_calls = 0
        self.auth_error: tuple[int, str] | None = None
        self.fail_second_page = False
        self.redirect_next = False
        self.inject_raw_paths: list[dict] | None = None
        self.raw_pages: list[tuple[list[dict], str | None]] | None = None
        self.deny_keys: dict[str, tuple[int, str]] = {}
        self.mutate_on_get: dict[str, StoredAzureItem] = {}
        self.override_get_etag: dict[str, str] = {}
        self._server = None
        self.url = ''

    def put(self, key: str, body: bytes = b'', *, etag: str, version: str | None = None,
            content_type: str = 'application/pdf', is_directory: bool = False):
        self.items[key] = StoredAzureItem(key, body, etag, version, content_type=content_type, is_directory=is_directory)

    def delete(self, key: str):
        self.items.pop(key, None)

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

        def factory(credentials, *, timeout, max_bytes, before_request):
            cred = validate_azure_credentials(credentials)

            def open_target(account: str, container: str):
                return ADLSBackend(
                    server_url, account, container, cred,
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
            self.requests.append((method, target, headers))
            if self.redirect_next:
                self.redirect_next = False
                await self._send(writer, '307 Temporary Redirect', {'Location': 'https://evil.example.org/steal'})
                return
            if self.expected_account_key is not None and headers.get('authorization', '').startswith('SharedKey '):
                expected = _expected_shared_key_auth(method, ACCOUNT, self.expected_account_key, target, headers)
                if not hmac.compare_digest(headers['authorization'], expected):
                    await self._send(
                        writer, '403 Forbidden',
                        {'Content-Type': 'application/json', 'x-ms-error-code': 'AuthenticationFailed'},
                        json.dumps({'error': {'code': 'AuthenticationFailed'}}).encode(),
                    )
                    return
            if self.auth_error:
                status, code = self.auth_error
                out_headers = {'Content-Type': 'application/json'}
                if code:
                    out_headers['x-ms-error-code'] = code
                    body = json.dumps({'error': {'code': code, 'message': 'denied'}}).encode()
                else:
                    body = b'WAF denied'
                await self._send(writer, f'{status} Error', out_headers, b'' if method == 'HEAD' else body)
                return
            parts = urlsplit(target)
            path = parts.path.lstrip('/')
            query = parse_qs(parts.query)
            fs, _, key = path.partition('/')
            key = unquote(key)
            if fs != self.filesystem:
                await self._send(writer, '404 Not Found', {'x-ms-error-code': 'FilesystemNotFound'})
                return
            if method == 'GET' and not key and query.get('resource') == ['filesystem']:
                await self._list(writer, query)
                return
            if method in ('HEAD', 'GET') and key:
                await self._path(writer, method, key, headers, query)
                return
            await self._send(writer, '400 Bad Request', {})
        finally:
            writer.close()

    async def _list(self, writer, query):
        self.list_calls += 1
        if self.fail_second_page and self.list_calls >= 2:
            self.fail_second_page = False
            await self._send(writer, '503 Service Unavailable', {'x-ms-error-code': 'ServerBusy'})
            return
        if self.raw_pages is not None:
            idx = int(query.get('continuation', ['0'])[0])
            raw_paths, next_tok = self.raw_pages[idx]
            out_headers = {'Content-Type': 'application/json'}
            if next_tok is not None:
                out_headers['x-ms-continuation'] = next_tok
            await self._send(writer, '200 OK', out_headers, json.dumps({'paths': raw_paths}).encode())
            return
        if self.inject_raw_paths is not None:
            raw_paths = self.inject_raw_paths
            self.inject_raw_paths = None
            await self._send(writer, '200 OK', {'Content-Type': 'application/json'},
                             json.dumps({'paths': raw_paths}).encode())
            return
        directory = query.get('directory', [''])[0].strip('/')
        prefix = directory + '/' if directory else ''
        keys = sorted(
            k for k in self.items
            if not directory or k == directory or k.startswith(prefix)
        )
        start_idx = int(query.get('continuation', ['0'])[0])
        limit = min(int(query.get('maxResults', [self.page_limit])[0]), self.page_limit)
        page_keys = keys[start_idx:start_idx + limit]
        next_idx = start_idx + len(page_keys)
        out_headers = {'Content-Type': 'application/json'}
        if next_idx < len(keys):
            out_headers['x-ms-continuation'] = str(next_idx)
        paths = []
        for k in page_keys:
            obj = self.items[k]
            dt = format_datetime(datetime.fromtimestamp(obj.last_modified, UTC), usegmt=True)
            entry: dict = {
                'name': '/' + obj.key if obj.is_directory else obj.key,
                'contentLength': None if obj.is_directory else str(len(obj.body)),
                'etag': obj.etag.strip('"'),  # ADLS JSON often omits quotes around strong ETags
                'lastModified': dt,
            }
            if obj.is_directory:
                entry['isDirectory'] = 'true'
            if obj.version:
                entry['versionId'] = obj.version
            paths.append(entry)
        await self._send(writer, '200 OK', out_headers, json.dumps({'paths': paths}).encode())

    async def _path(self, writer, method, key, headers, query):
        if method == 'HEAD':
            self.head_calls += 1
        else:
            self.get_calls += 1
        if denied := self.deny_keys.get(key):
            status, code = denied
            out_headers = {'Content-Type': 'application/json'}
            if code:
                out_headers['x-ms-error-code'] = code
                body = json.dumps({'error': {'code': code}}).encode()
            else:
                body = b'Proxy denied'
            await self._send(writer, f'{status} Error', out_headers, b'' if method == 'HEAD' else body)
            return
        if method == 'GET' and key in self.mutate_on_get:
            self.items[key] = self.mutate_on_get.pop(key)
        obj = self.items.get(key)
        if obj is None:
            await self._send(writer, '404 Not Found', {'x-ms-error-code': 'PathNotFound'})
            return
        req_ver = query.get('versionid', [None])[0]
        if req_ver is not None and obj.version != req_ver:
            await self._send(writer, '404 Not Found', {'x-ms-error-code': 'PathNotFound'})
            return
        if_match = headers.get('if-match')
        if if_match is not None and if_match.strip('"') != obj.etag.strip('"'):
            await self._send(writer, '412 Precondition Failed', {'x-ms-error-code': 'ConditionNotMet'})
            return
        etag_out = self.override_get_etag.get(key, obj.etag) if method == 'GET' else obj.etag
        resp_headers = {
            'ETag': f'"{etag_out.strip(chr(34))}"',
            'Last-Modified': format_datetime(datetime.fromtimestamp(obj.last_modified, UTC), usegmt=True),
            'Content-Type': obj.content_type,
            'x-ms-resource-type': 'directory' if obj.is_directory else 'file',
        }
        if obj.version:
            resp_headers['x-ms-version-id'] = obj.version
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
        await self._send(writer, status, resp_headers, body)


def _service(setup, policy, profiles=(BLOB_PROFILE, ADLS_PROFILE, CUSTOM_PROFILE), *, identity=None):
    spec = azure_connector(profiles)
    return DocumentConnections(setup.store, SimpleNamespace(directory=setup.path), spec, policy, identity=identity)


@pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')
async def test_azure_blob_sync_same_name_markers_siblings_range_and_sas_redaction(setup, indexing, caplog):
    pytest.importorskip('obstore')
    caplog.set_level(logging.DEBUG)
    async with FakeAzureBlobServer(page_limit=2) as srv:
        srv.put('reports-archive/sibling.pdf', b'Sibling must be excluded', etag='"sib-1"')
        srv.put('reports/', b'', etag='"dir-0"')
        srv.put('reports/sub', b'', etag='"dir-hns"', is_directory=True)
        srv.put('reports/q1/summary.pdf', b'Quarter one revenue 100', etag='"0x8D01"', version='2025-01-01T00:00:00Z')
        srv.put('reports/q2/summary.pdf', b'Quarter two revenue 200', etag='"0x8D02"', version='2025-02-01T00:00:00Z')
        srv.put('reports/notes.txt', b'Ignored extension', etag='"0x8D03"')

        policy = OutboundPolicy(https=[BLOB_ORIGIN], sdk_egress={BLOB_ORIGIN: srv.egress()})
        service = _service(setup, policy)
        ref = service.save(setup.collection, BASE_BLOB_VALUES)
        bound = service.bind(setup.collection, ref)
        job = SyncJob(JobQueue(setup.store), setup.collection, bound, trusted=True, page_size=2)

        progress = await job.run()
        assert progress.state == 'complete' and progress.ready == 2 and progress.failed == 0
        # Same-name files in q1/ and q2/ stay separate documents.
        docs = setup.store.list()
        assert len(docs) == 2 and [d.title for d in docs] == ['summary.pdf', 'summary.pdf']
        assert len({d.document_id for d in docs}) == 2

        # Conditional range read over obstore AzureStore.
        page1 = await bound.list_page(None, 2)
        q1_item = page1.items[0]
        assert b''.join([c async for c in bound.read_range(q1_item, 12, 19)]) == b'revenue'

        # Repeat sync skips unchanged objects without re-downloading.
        gets_before = srv.get_calls
        rerun = await job.run()
        assert rerun.state == 'complete' and rerun.unchanged == 2 and srv.get_calls == gets_before

        # Truncated response from Azure Blob fails cleanly without corrupting stored doc.
        srv.short_read_keys.add('reports/q1/summary.pdf')
        with pytest.raises((TransientError, DocumentError)):
            [c async for c in bound.stream(q1_item, 1024)]

        # Complete listing infers deletion.
        srv.delete('reports/q2/summary.pdf')
        after_del = await job.run()
        assert after_del.state == 'complete' and len(setup.store.list()) == 1

        # Also exercise bearer_token and account_key (with exact SharedKey HMAC verification) on AzureStore.
        for cred in ({'bearer_token': BEARER_TOKEN}, {'account_key': ACCOUNT_KEY}):
            srv.requests.clear()
            conn = AzureConnector(RemoteConnection(
                'blob-auth', {
                    'endpoint': BLOB_ORIGIN, 'account': ACCOUNT, 'container': CONTAINER,
                    'prefix': 'reports/', 'filters': '*.pdf',
                },
                lambda c=cred: c, lambda: policy.transport(BLOB_ORIGIN),
            ))
            listed = await conn.list_page(None, 5)
            assert len(listed.items) == 1
            assert await conn.stat(listed.items[0]) == listed.items[0]
            assert b''.join([c async for c in conn.read_range(listed.items[0], 0, 7)]) == b'Quarter'

        # Connection-level 403 on HEAD (empty body) fails closed as ConnectionDenied, not per-item PermissionError.
        srv.auth_error = (403, 'AuthorizationFailure')
        with pytest.raises(ConnectionDenied):
            await bound.stat(q1_item)
        srv.auth_error = None

        # SAS token, account and container never leak to DB dump, logs, describe() or redact_spec().
        with setup.store.transaction() as db:
            dump = '\n'.join(db.iterdump())
        diag = redact_spec({'document_connections': BASE_BLOB_VALUES})
        card = service.describe(setup.collection, ref)
        for secret in (SAS_TOKEN, 'canarySasSig123456', BLOB_ORIGIN, ACCOUNT, CONTAINER):
            assert secret not in dump + caplog.text + repr(diag) + json.dumps(card)


@pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')
async def test_adls_gen2_hierarchical_continuation_markers_changes_and_failed_page(setup, indexing):
    async with FakeADLSServer(page_limit=2) as srv:
        srv.put('reports', b'', etag='0x8D00', is_directory=True)
        srv.put('reports/q1', b'', etag='0x8D01', is_directory=True)
        srv.put('reports/q1/summary.pdf', b'ADLS Q1 report', etag='0x8D11', version='v1')
        srv.put('reports/q2/summary.pdf', b'ADLS Q2 report', etag='0x8D22', version='v1')
        srv.put('reports/q3/outlook.pdf', b'ADLS Q3 outlook', etag='0x8D33', version='v1')
        srv.put('reports-archive/outside.pdf', b'Sibling directory', etag='0x8D99')

        policy = OutboundPolicy(https=[ADLS_ORIGIN], sdk_egress={ADLS_ORIGIN: srv.egress()})
        service = _service(setup, policy)
        ref = service.save(setup.collection, BASE_ADLS_VALUES)
        bound = service.bind(setup.collection, ref)
        clock = 0
        job = SyncJob(JobQueue(setup.store, clock=lambda: clock), setup.collection, bound, trusted=True, page_size=2)

        progress = await job.run()
        assert progress.state == 'complete' and progress.ready == 3
        assert sorted(d.title for d in setup.store.list()) == ['outlook.pdf', 'summary.pdf', 'summary.pdf']

        # Conditional range read on ADLS Gen2 DFS.
        p1 = await bound.list_page(None, 2)
        assert b''.join([c async for c in bound.read_range(p1.items[0], 5, 7)]) == b'Q1'

        # Failed second page preserves publications and resumes cleanly from continuation cursor.
        srv.delete('reports/q3/outlook.pdf')
        srv.list_calls = 0
        srv.fail_second_page = True
        mid = await job.run()
        assert mid.state == 'retrying'
        assert len(setup.store.list()) == 3

        clock += 300
        done = await job.run()
        assert done.state == 'complete' and len(setup.store.list()) == 2

        # In-flight ETag change caught by conditional If-Match -> 412 -> DocumentError('changed').
        srv.put('reports/q1/summary.pdf', b'ADLS Q1 v2', etag='0x8D12', version='v2')
        srv.mutate_on_get['reports/q1/summary.pdf'] = StoredAzureItem(
            'reports/q1/summary.pdf', b'ADLS Q1 v3', '0x8D13', 'v3',
        )
        changed = await job.run()
        assert changed.state == 'failed' and changed.failed == 1
        assert len(setup.store.list()) == 2  # Prior good version preserved

        # Redirect refused by ADLSBackend.
        srv.redirect_next = True
        with pytest.raises(DocumentError) as redir:
            await bound.list_page(None, 2)
        assert redir.value.code == 'redirect'

        # Sibling path or traversal path returned by a misbehaving ADLS server fails closed.
        for bad_name in ('reports-archive/escape.pdf', 'reports/../escape.pdf'):
            srv.inject_raw_paths = [{'name': bad_name, 'contentLength': '5', 'etag': '0x1'}]
            with pytest.raises(DocumentError) as err:
                await AzureConnector(RemoteConnection(
                    'adls', {'endpoint': ADLS_ORIGIN, 'account': ACCOUNT, 'container': CONTAINER, 'prefix': 'reports/'},
                    lambda: {'bearer_token': BEARER_TOKEN}, lambda: policy.transport(ADLS_ORIGIN),
                )).list_page(None, 2)
            assert err.value.code == 'incomplete'


@pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')
async def test_adls_per_file_denial_hides_only_denied_file_and_auth_denial_suspends_all(setup, indexing):
    async with FakeADLSServer(page_limit=10) as srv:
        srv.put('reports/public.pdf', b'Public earnings figures', etag='0x8D1')
        srv.put('reports/restricted.pdf', b'Confidential merger plan', etag='0x8D2')
        srv.put('reports/extra.pdf', b'Extra sibling report', etag='0x8D3')

        policy = OutboundPolicy(https=[ADLS_ORIGIN], sdk_egress={ADLS_ORIGIN: srv.egress()})
        service = _service(setup, policy)
        ref = service.save(setup.collection, BASE_ADLS_VALUES)
        bound = service.bind(setup.collection, ref)
        job = SyncJob(JobQueue(setup.store), setup.collection, bound, trusted=True)
        assert (await job.run()).ready == 3
        setup.store.set_policy(setup.collection, Policy(assistant=True))
        assert len(PassageIndex(setup.store).search('Confidential').hits) == 1

        # Per-file POSIX ACL 403 hides restricted.pdf immediately, keeps public.pdf readable,
        # and does NOT imply complete deletion of extra.pdf even if omitted on this partial failure.
        srv.deny_keys['reports/restricted.pdf'] = (403, 'AuthorizationPermissionMismatch')
        srv.delete('reports/extra.pdf')
        partial = await job.run()
        assert partial.state == 'failed' and partial.failed == 1
        remaining = sorted(d.title for d in setup.store.list())
        assert remaining == ['extra.pdf', 'public.pdf']
        assert not PassageIndex(setup.store).search('Confidential').hits
        assert len(PassageIndex(setup.store).search('Public').hits) == 1

        # Untyped 403 (e.g. WAF/proxy without x-ms-error-code) fails closed as ConnectionDenied.
        p1 = await bound.list_page(None, 10)
        pub_item = next(i for i in p1.items if i.label == 'public.pdf')
        srv.deny_keys['reports/public.pdf'] = (403, '')
        with pytest.raises(ConnectionDenied):
            await bound.stat(pub_item)
        srv.deny_keys.pop('reports/public.pdf', None)

        # Connection-level 401 / AuthenticationFailed suspends the entire collection and blocks all previews.
        srv.auth_error = (401, 'AuthenticationFailed')
        suspended = await job.run()
        assert suspended.state == 'failed'
        assert not setup.store.list()
        assert not PassageIndex(setup.store).search('Public').hits


@pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')
async def test_azure_no_env_fallback_shared_key_and_location_edit_invalidation(setup, indexing, monkeypatch):
    for key, val in {
        'AZURE_STORAGE_ACCOUNT_KEY': ACCOUNT_KEY,
        'AZURE_STORAGE_SAS_TOKEN': SAS_TOKEN,
        'AZURE_STORAGE_TOKEN': 'env-forbidden-token',
        'AZURE_CREDENTIAL_TYPE': 'managed_identity',
        'HTTP_PROXY': 'http://127.0.0.1:1',
        'HTTPS_PROXY': 'http://127.0.0.1:1',
    }.items():
        monkeypatch.setenv(key, val)

    async with FakeADLSServer(page_limit=10, expected_account_key=ACCOUNT_KEY) as srv:
        srv.put('reports/doc.pdf', b'Shared key content', etag='0x8D1')
        policy = OutboundPolicy(https=[ADLS_ORIGIN, CUSTOM_ORIGIN], sdk_egress={ADLS_ORIGIN: srv.egress()})
        service = _service(setup, policy)

        # Missing credentials or mixed credentials refused.
        loc_only = {k: v for k, v in BASE_ADLS_VALUES.items() if k != 'bearer_token'}
        with pytest.raises(ConnectionDenied):
            service.save(setup.collection, loc_only)
        with pytest.raises(ConnectionDenied):
            service.save(setup.collection, {**BASE_ADLS_VALUES, 'sas_token': SAS_TOKEN})

        # SharedKey auth signs list, HEAD, conditional GET (If-Match) and Range with exact HMAC.
        ref = service.save(setup.collection, {**loc_only, 'account_key': ACCOUNT_KEY})
        bound = service.bind(setup.collection, ref)
        assert (await SyncJob(JobQueue(setup.store), setup.collection, bound, trusted=True).run()).ready == 1
        listed = await bound.list_page(None, 5)
        assert await bound.stat(listed.items[0]) == listed.items[0]
        assert b''.join([c async for c in bound.read_range(listed.items[0], 0, 10)]) == b'Shared key'
        assert any(m == 'HEAD' for m, _, _ in srv.requests)
        assert any(m == 'GET' and 'if-match' in h and 'range' not in h for m, _, h in srv.requests)
        assert any(m == 'GET' and 'if-match' in h and 'range' in h for m, _, h in srv.requests)
        assert all(h.get('authorization', '').startswith(f'SharedKey {ACCOUNT}:') for _, _, h in srv.requests)
        assert all('env-forbidden-token' not in h.get('authorization', '') for _, _, h in srv.requests)

        # Rotating from account_key to bearer_token replaces cleanly without mixing secrets.
        assert service.save(setup.collection, {**loc_only, 'bearer_token': BEARER_TOKEN}, replaces=ref) == ref
        srv.requests.clear()
        await SyncJob(JobQueue(setup.store), setup.collection, service.bind(setup.collection, ref), trusted=True).run()
        assert all(h.get('authorization') == f'Bearer {BEARER_TOKEN}' for _, _, h in srv.requests)

        # Account, container, prefix, filters or endpoint edits invalidate credentials.
        col2 = setup.store.create_collection()
        base_custom = {
            'endpoint': CUSTOM_ORIGIN, 'account': ACCOUNT, 'container': CONTAINER,
            'prefix': 'reports/', 'filters': '*.pdf', 'bearer_token': BEARER_TOKEN,
        }
        ref2 = service.save(col2, base_custom)
        for field, new_val in (
            ('account', 'otheraccount'),
            ('container', 'other-container'),
            ('prefix', 'other/'),
            ('filters', '*.md'),
            ('endpoint', ADLS_ORIGIN),
        ):
            edited = {k: v for k, v in base_custom.items() if k != 'bearer_token'}
            edited[field] = new_val
            with pytest.raises(ConnectionDenied):
                service.save(col2, edited, replaces=ref2)
        new_ref = service.save(col2, {**base_custom, 'account': 'otheraccount', 'container': 'other-container'}, replaces=ref2)
        assert new_ref != ref2


async def test_adls_bounded_pagination_socket_cleanup_and_max_bytes(monkeypatch):
    async with FakeADLSServer(page_limit=2) as srv:
        # 25 directory-only / empty continuation pages must terminate within _MAX_TOKEN_PAGES.
        srv.raw_pages = [
            ([{'name': f'reports/d{i}', 'contentLength': None, 'isDirectory': True}] if i % 2 == 0 else [], str(i + 1))
            for i in range(25)
        ] + [([{'name': 'reports/final.pdf', 'contentLength': '4', 'etag': '0x9'}], None)]
        policy = OutboundPolicy(https=[ADLS_ORIGIN], sdk_egress={ADLS_ORIGIN: srv.egress()})
        conn = AzureConnector(RemoteConnection(
            'bounded', BASE_ADLS_VALUES, lambda: {'bearer_token': BEARER_TOKEN},
            lambda: policy.transport(ADLS_ORIGIN),
        ))
        first = await conn.list_page(None, 2)
        assert not first.complete and first.cursor is not None and srv.list_calls == _MAX_TOKEN_PAGES
        second = await conn.list_page(first.cursor, 2)
        assert second.complete and [i.label for i in second.items] == ['final.pdf']

        # Unstarted stream on pre-iteration ETag mismatch still closes _silent_http context manager.
        srv.raw_pages = None
        srv.put('reports/doc.pdf', b'hello world', etag='0x1')
        srv.override_get_etag['reports/doc.pdf'] = '0x2'
        exits = 0
        real_silent_http = azure_mod._silent_http

        @asynccontextmanager
        async def tracked_http(*args, **kwargs):
            nonlocal exits
            async with real_silent_http(*args, **kwargs) as res:
                try:
                    yield res
                finally:
                    exits += 1

        monkeypatch.setattr(azure_mod, '_silent_http', tracked_http)
        item = (await conn.list_page(None, 5)).items[0]
        exits_before = exits
        with pytest.raises(DocumentError) as changed:
            [c async for c in conn.stream(item, 1024)]
        assert changed.value.code == 'changed' and exits == exits_before + 1

        # Early max_bytes enforcement inside ADLSBackend.get.
        srv.override_get_etag.clear()
        backend = ADLSBackend(srv.url, ACCOUNT, CONTAINER, ('bearer_token', BEARER_TOKEN), max_bytes=4, allow_http=True)
        with pytest.raises(DocumentError) as limit_err:
            await backend.get('reports/doc.pdf')
        assert limit_err.value.code == 'limit'


async def test_offset_and_replay_bounded_on_directory_only_chunks():
    class _DirOnlyBackend:
        def __init__(self, *, supports_offset: bool, chunks):
            self.supports_offset = supports_offset
            self._chunks = chunks
            self.yielded = 0

        async def list_chunks(self, prefix: str, *, offset: str | None = None, chunk_size: int = 1000, for_estimate: bool = False):
            for chunk in self._chunks:
                self.yielded += 1
                yield chunk

    # Sorted distinct directory markers in offset mode stop at scan_budget and advance cursor cleanly.
    sorted_dirs = [(ObjectEntry(key=f'reports/d{i:04d}/', size=0, etag='"d"', is_directory=True),) for i in range(1500)]
    offset_backend = _DirOnlyBackend(supports_offset=True, chunks=sorted_dirs)
    policy = OutboundPolicy(https=[ADLS_ORIGIN], sdk_egress={ADLS_ORIGIN: lambda *a, **kw: lambda *_: offset_backend})
    conn = AzureConnector(RemoteConnection(
        'dir-offset', BASE_ADLS_VALUES, lambda: {'bearer_token': BEARER_TOKEN},
        lambda: policy.transport(ADLS_ORIGIN),
    ))
    page = await conn.list_page(None, 2)
    assert not page.complete and page.cursor is not None and offset_backend.yielded == 1000

    # Empty chunks (offset and replay) and repeated markers (replay) bound scanning and fail closed.
    for supports_offset, chunks in (
        (True, [() for _ in range(1500)]),
        (False, [(ObjectEntry(key='reports/same-dir/', size=0, etag='"d"', is_directory=True),) for _ in range(1500)]),
    ):
        backend = _DirOnlyBackend(supports_offset=supports_offset, chunks=chunks)
        p = OutboundPolicy(https=[ADLS_ORIGIN], sdk_egress={ADLS_ORIGIN: lambda *a, **kw: lambda *_: backend})
        c = AzureConnector(RemoteConnection(
            'dir-only', BASE_ADLS_VALUES, lambda: {'bearer_token': BEARER_TOKEN},
            lambda: p.transport(ADLS_ORIGIN),
        ))
        with pytest.raises(DocumentError) as err:
            await c.list_page(None, 2)
        assert err.value.code == 'incomplete' and backend.yielded == 1000


async def test_silent_http_security_truncated_body_duplicate_encoding_and_bad_headers(monkeypatch):
    # Rejects plain HTTP when allow_http=False.
    with pytest.raises(ConnectionDenied):
        async with _silent_http('GET', 'http://example.org/file', allow_http=False):
            pass

    # Rejects private / loopback / Azure metadata IPs.
    for addr in ('127.0.0.1', '10.0.0.1', '168.63.129.16'):
        async def _fake_resolve(_host, _addr=addr):
            return [_addr]
        monkeypatch.setattr(os_mod, '_resolve', _fake_resolve)
        with pytest.raises(ConnectionDenied):
            async with _silent_http('GET', 'https://example.org/file', allow_http=False):
                pass

    # DNS failure raises TransientError; TLS failure raises ConnectionDenied.
    async def _fail_dns(_host):
        raise OSError('dns failed')
    monkeypatch.setattr(os_mod, '_resolve', _fail_dns)
    with pytest.raises(TransientError):
        async with _silent_http('GET', 'https://example.org/file', allow_http=False):
            pass

    async def _public_resolve(_host):
        return ['93.184.216.34']
    async def _fail_tls(*args, **kwargs):
        raise ssl.SSLError('bad cert')
    monkeypatch.setattr(os_mod, '_resolve', _public_resolve)
    monkeypatch.setattr(asyncio, 'open_connection', _fail_tls)
    with pytest.raises(ConnectionDenied):
        async with _silent_http('GET', 'https://example.org/file', allow_http=False):
            pass

    # Restore real _resolve and open_connection for local raw-TCP tests.
    monkeypatch.undo()
    mode = {'kind': 'truncated'}

    async def _raw_server(reader, writer):
        try:
            await reader.readuntil(b'\r\n\r\n')
            if mode['kind'] == 'truncated':
                writer.write(
                    b'HTTP/1.1 200 OK\r\nContent-Length: 50\r\nConnection: close\r\n\r\n{"paths":[]}'
                )
            elif mode['kind'] == 'dup_encoding':
                writer.write(
                    b'HTTP/1.1 200 OK\r\nContent-Encoding: gzip\r\nContent-Encoding: identity\r\n'
                    b'Content-Length: 2\r\nConnection: close\r\n\r\n{}'
                )
            await writer.drain()
        finally:
            writer.close()

    srv = await asyncio.start_server(_raw_server, '127.0.0.1', 0)
    port = srv.sockets[0].getsockname()[1]
    url = f'http://127.0.0.1:{port}/test'
    try:
        # Truncated body raises TransientError instead of clean EOF.
        with pytest.raises(TransientError):
            async with _silent_http('GET', url, allow_http=True) as (_, _, body_iter):
                [c async for c in body_iter]

        # Duplicate Content-Encoding header cannot bypass compression refusal.
        mode['kind'] = 'dup_encoding'
        with pytest.raises(DocumentError) as comp:
            async with _silent_http('GET', url, allow_http=True):
                pass
        assert comp.value.code == 'limit'

        # Invalid request header (CR/LF or non-latin-1) raises DocumentError('unavailable').
        for bad_val in ('ok\r\nX-Injected: 1', 'bad-\u2603'):
            with pytest.raises(DocumentError) as hdr_err:
                async with _silent_http('GET', url, headers={'If-Match': bad_val}, allow_http=True):
                    pass
            assert hdr_err.value.code == 'unavailable'
    finally:
        srv.close()
        await srv.wait_closed()


def test_azure_profiles_validation_egress_and_missing_obstore(monkeypatch):
    profiles = load_azure_profiles(json.dumps({
        'blob': {'label': 'Azure Blob', 'endpoint': BLOB_ORIGIN, 'namespace': 'blob'},
        'adls': {'label': 'ADLS Gen2', 'endpoint': ADLS_ORIGIN, 'namespace': 'adls'},
    }))
    assert len(profiles) == 2 and profiles[1].namespace == 'adls'
    for bad in (
        'not-json',
        json.dumps({'a': {'label': 'HTTP', 'endpoint': 'http://azure.example.org'}}),
        json.dumps({'a': {'label': 'BadNS', 'endpoint': BLOB_ORIGIN, 'namespace': 'flat'}}),
        json.dumps([
            {'name': 'a', 'label': 'One', 'endpoint': BLOB_ORIGIN},
            {'name': 'b', 'label': 'Two', 'endpoint': BLOB_ORIGIN},
        ]),
    ):
        with pytest.raises(ConnectionDenied):
            load_azure_profiles(bad)
    for bad_acct in ('', 'ab', 'UPPER', 'bad-dash', 'a' * 25):
        with pytest.raises(ConnectionDenied):
            validate_azure_account(bad_acct)
    for bad_cont in ('', 'ab', 'UPPER', 'a--b', '-bad', 'bad/cont'):
        with pytest.raises(ConnectionDenied):
            validate_azure_container(bad_cont)
    for bad_sas in (
        '',
        'https://contoso.blob.core.windows.net/c?sig=abc',
        'sv=2023-11-03&sp=rl',
        'sig=a#frag',
        'sv=2023-11-03&sig=abc&directory=other',
        'sv=2023-11-03&sig=abc&recursive=false',
        'sv=2023-11-03&sig=abc&resource=account',
        'sv=2023-11-03&sig=abc&sig=def',
    ):
        with pytest.raises(ConnectionDenied):
            validate_sas_token(bad_sas)
    assert validate_sas_token('?' + SAS_TOKEN) == SAS_TOKEN
    assert _normalize_etag('bad\r\nX-Injected: 1') is None
    assert _normalize_etag('non-ascii-\u00e9') is None
    assert _normalize_etag('0x8D01') == '"0x8D01"'

    if obstore_available():
        policy = OutboundPolicy(https=[BLOB_ORIGIN], sdk_egress={BLOB_ORIGIN: azure_egress(BLOB_PROFILE)})
        opener = policy.transport(BLOB_ORIGIN).sdk({'sas_token': SAS_TOKEN})
        backend = opener(ACCOUNT, CONTAINER)
        assert backend._store.config['account_name'] == ACCOUNT
        assert backend._store.config['container_name'] == CONTAINER
        assert backend._store.client_options['allow_http'] in (False, 'false')
        assert backend._store.client_options['proxy_excludes'] == 'contosostorage.blob.core.windows.net'
        # Account must match *.blob.core.* host label.
        with pytest.raises(ConnectionDenied):
            opener('otheraccount', CONTAINER)

        adls_policy = OutboundPolicy(https=[ADLS_ORIGIN], sdk_egress={ADLS_ORIGIN: azure_egress(ADLS_PROFILE)})
        adls_opener = adls_policy.transport(ADLS_ORIGIN).sdk({'bearer_token': BEARER_TOKEN})
        adls_backend = adls_opener(ACCOUNT, CONTAINER)
        assert isinstance(adls_backend, ADLSBackend)
        assert adls_backend._endpoint == ADLS_ORIGIN and adls_backend._allow_http is False
        with pytest.raises(ConnectionDenied):
            adls_opener('otheraccount', CONTAINER)

    import builtins
    real_import = builtins.__import__
    monkeypatch.setattr(builtins, '__import__', lambda n, *a, **kw: (_ for _ in ()).throw(ImportError()) if n == 'obstore' or n.startswith('obstore.') else real_import(n, *a, **kw))
    monkeypatch.setattr('lumen.flowdash.connectors._importable', lambda *mods: False if 'obstore' in mods else True)
    assert not AZURE.available()
    with pytest.raises(DocumentError) as err:
        azure_egress(BLOB_PROFILE)
    assert err.value.code == 'missing_extra' and CLOUD_HINT in str(err.value)


@pytest.mark.skipif(os.name != 'posix' or not obstore_available() or find_spec('duckdb') is None,
                    reason='Requires POSIX, obstore and duckdb')
async def test_azure_remote_setup_preflight_caps_and_missing_container(project, setup, monkeypatch):
    from lumen.flowdash.documents import ProjectDocuments

    async with FakeADLSServer(page_limit=2) as srv:
        for i in range(1, 5):
            srv.put(f'reports/doc{i}.pdf', f'Body {i}'.encode(), etag=f'0x{i}')
        monkeypatch.setenv('LUMEN_DOCUMENT_AZURE_PROFILES', json.dumps({
            'adls': {'label': 'ADLS Gen2 (contoso)', 'endpoint': ADLS_ORIGIN, 'namespace': 'adls'},
        }))
        monkeypatch.setattr(document_connections, 'azure_egress', lambda _profile: srv.egress())
        service = ProjectDocuments(project)
        owner = service.session(app())
        assert 'azure' in owner.library().providers

        draft = RemoteSetup(owner, 'azure', BASE_ADLS_VALUES)
        count, size = await draft.estimate()
        assert count == 4 and size == sum(len(f'Body {i}') for i in range(1, 5)) and srv.get_calls == 0

        # Preflight cap triggers over=True without downloading bodies.
        conn = AzureConnector(RemoteConnection(
            'cap', BASE_ADLS_VALUES, lambda: {'bearer_token': BEARER_TOKEN},
            lambda: OutboundPolicy(https=[ADLS_ORIGIN], sdk_egress={ADLS_ORIGIN: srv.egress()}).transport(ADLS_ORIGIN),
        ))
        files, _, over = await conn.estimate(ReadPolicy(confirm_files=2))
        assert files >= 3 and over is True and srv.get_calls == 0

        # Missing container reports clean error without echoing container name.
        missing = RemoteSetup(owner, 'azure', {**BASE_ADLS_VALUES, 'container': 'missing-fs'})
        with pytest.raises(DocumentError) as err:
            await missing.estimate()
        assert err.value.code == 'missing' and 'missing-fs' not in str(err.value)


ENCODED_SAS_SIG = 'ab+cd/ef='
ENCODED_SAS_TOKEN = 'sv=2023-11-03&se=2030-01-01T00%3A00%3A00Z&sp=rl&sig=ab%2Bcd%2Fef%3D'


@pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')
async def test_azure_blob_failed_page_resumes_and_encoded_sas_survives_on_the_wire(setup, indexing):
    pytest.importorskip('obstore')
    async with FakeAzureBlobServer(page_limit=2, expected_sas_sig=ENCODED_SAS_SIG) as srv:
        srv.put('reports/a.pdf', b'Blob report A', etag='"0x8DA"')
        srv.put('reports/b.pdf', b'Blob report B', etag='"0x8DB"')
        srv.put('reports/c.pdf', b'Blob report C', etag='"0x8DC"')

        policy = OutboundPolicy(https=[BLOB_ORIGIN], sdk_egress={BLOB_ORIGIN: srv.egress()})
        service = _service(setup, policy)
        ref = service.save(setup.collection, {**BASE_BLOB_VALUES, 'sas_token': ENCODED_SAS_TOKEN})
        bound = service.bind(setup.collection, ref)
        clock = 0
        job = SyncJob(JobQueue(setup.store, clock=lambda: clock), setup.collection, bound, trusted=True, page_size=2)

        assert (await job.run()).ready == 3
        targets = [t for _, t, _ in srv.requests]
        assert targets and all('sig=ab%2Bcd%2Fef%3D' in t and '%25' not in t for t in targets)

        # A failed second list page keeps every publication and resumes from the marker.
        srv.delete('reports/c.pdf')
        srv.list_calls = 0
        srv.fail_second_page = True
        mid = await job.run()
        assert mid.state == 'retrying' and len(setup.store.list()) == 3
        clock += 300
        done = await job.run()
        assert done.state == 'complete' and sorted(d.title for d in setup.store.list()) == ['a.pdf', 'b.pdf']

    async with FakeADLSServer(page_limit=10) as adls:
        adls.put('reports/doc.pdf', b'ADLS SAS content', etag='0x8D1')
        backend = adls.egress()({'sas_token': ENCODED_SAS_TOKEN}, timeout=5, max_bytes=1 << 20,
                                before_request=lambda: None)(ACCOUNT, CONTAINER)
        entries, _ = await backend.list_page_token('reports/')
        assert [e.key for e in entries] == ['reports/doc.pdf']
        assert all(t.endswith(ENCODED_SAS_TOKEN) for _, t, _ in adls.requests)


def test_azure_blob_egress_ignores_ambient_azure_env(monkeypatch):
    pytest.importorskip('obstore')
    for key, val in {
        'AZURE_STORAGE_ACCOUNT_KEY': ACCOUNT_KEY,
        'AZURE_STORAGE_SAS_TOKEN': SAS_TOKEN,
        'AZURE_STORAGE_TOKEN': 'env-forbidden-token',
        'AZURE_STORAGE_USE_EMULATOR': 'true',
        'AZURE_STORAGE_ENDPOINT': 'http://127.0.0.1:1',
        'HTTPS_PROXY': 'http://127.0.0.1:2',
    }.items():
        monkeypatch.setenv(key, val)
    backend = azure_egress(BLOB_PROFILE)(
        {'bearer_token': BEARER_TOKEN}, timeout=5, max_bytes=1 << 20, before_request=lambda: None,
    )(ACCOUNT, CONTAINER)
    store = backend._store
    config = {k.lower(): v for k, v in store.config.items()}
    assert config.get('endpoint', BLOB_ORIGIN) == BLOB_ORIGIN
    assert not {'access_key', 'account_key', 'sas_key', 'sas_token', 'token', 'bearer_token'} & config.keys()
    assert str(config.get('use_emulator', 'false')).lower() == 'false'
    assert store.client_options['proxy_url'] == 'http://127.0.0.1:1'
    assert store.credential_provider()['token'] == BEARER_TOKEN


@pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')
@pytest.mark.parametrize('field', ['sas_token', 'bearer_token', 'account_key'])
async def test_azure_secret_env_references_validate_expanded_value(setup, indexing, monkeypatch, field):
    pytest.importorskip('obstore')
    secret = {'sas_token': SAS_TOKEN, 'bearer_token': BEARER_TOKEN, 'account_key': ACCOUNT_KEY}[field]
    location = {k: v for k, v in BASE_BLOB_VALUES.items() if k != 'sas_token'}
    ref_values = {**location, field: '${FLOWDASH_CONNECTOR_AZ_SECRET}'}
    async with FakeAzureBlobServer() as srv:
        srv.put('reports/a.pdf', b'Referenced secret report', etag='"0x8DA"')
        policy = OutboundPolicy(https=[BLOB_ORIGIN], sdk_egress={BLOB_ORIGIN: srv.egress()})
        service = _service(setup, policy)

        monkeypatch.delenv('FLOWDASH_CONNECTOR_AZ_SECRET', raising=False)
        with pytest.raises(ConnectionDenied):
            service.save(setup.collection, ref_values)
        monkeypatch.setenv('FLOWDASH_CONNECTOR_AZ_SECRET', 'not a valid secret\u00e9')
        with pytest.raises(ConnectionDenied):
            service.save(setup.collection, ref_values)

        monkeypatch.setenv('FLOWDASH_CONNECTOR_AZ_SECRET', secret)
        ref = service.save(setup.collection, ref_values)
        bound = service.bind(setup.collection, ref)
        assert (await SyncJob(JobQueue(setup.store), setup.collection, bound, trusted=True).run()).ready == 1
