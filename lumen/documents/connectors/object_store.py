"""Reusable object-store mapping and S3/S3-compatible egress over optional obstore.

Keys are treated as opaque identifiers, never file paths. Validators combine
ETag, version and size rather than treating an ETag as a content hash.
"""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import json
import math
import os
import re
import ssl

from collections.abc import (
    AsyncIterator, Callable, Mapping, Sequence,
)
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime
from fnmatch import fnmatchcase
from functools import cache
from importlib.util import find_spec
from typing import Protocol
from urllib.parse import urlsplit

import h11
import httpx

from .. import strategy
from ..extractors.base import mime_type
from ..jobs import TransientError
from ..models import DocumentError
from .base import (
    ConnectionDenied, Listing, RemoteConnection, RemoteItem,
)
from .transport import _origins, _public, _resolve

CLOUD_HINT = 'Install lumen[docs-cloud] to connect S3 and cloud object stores.'
MAX_PREFIX_LENGTH = 1024
MAX_FILTERS_LENGTH = 256
_MAX_ESTIMATE_SCANNED = 50_000
_MAX_PINNED_VERSIONS = 1024
_MAX_TOKEN_PAGES = 16

_BUCKET_RE = re.compile(r'^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$')
_IPV4_RE = re.compile(r'^\d+\.\d+\.\d+\.\d+$')
_PROFILE_NAME_RE = re.compile(r'^[a-z0-9][a-z0-9._-]{0,63}$')
_REGION_RE = re.compile(r'^[a-z0-9][a-z0-9-]{0,62}[a-z0-9]$')
_TOKEN_RE = re.compile(r'^[!-~]{1,8192}$')
_CONTENT_RANGE_RE = re.compile(r'^bytes (\d+)-(\d+)/(\d+)$')
_CREDENTIAL_KEYS = frozenset(('access_key_id', 'secret_access_key', 'session_token'))
_URI_FIELD_RE = re.compile(r'\b(?:uri:\s*Some\([^)]*\)|path:\s*"[^"]*")', re.DOTALL)
_REQ_TARGET_RE = re.compile(r'\bError performing [A-Z]+ \S+ in [0-9.]+(?:ns|µs|us|ms|s)\b')
_HTTP_STATUS_RE = re.compile(r'\bstatus(?:\s+code)?[:=\s]+(401|403|404|408|412|429|5\d\d)\b', re.IGNORECASE)
_S3_CODE_RE = re.compile(
    r'(?:<code[^>]*>\s*|["\']?code["\']?\s*[:=]\s*["\']?)'
    r'(accessdenied|invalidaccesskeyid|signaturedoesnotmatch|expiredtoken|'
    r'authenticationfailed|invalidauthenticationinfo|authorizationfailure|'
    r'authorizationsourceipmismatch|authorizationprotocolmismatch|'
    r'authorizationservicemismatch|authorizationresourcetypemismatch|'
    r'accountisdisabled|insufficientaccountpermissions|'
    r'authorizationpermissionmismatch|'
    r'nosuchbucket|nosuchkey|containernotfound|blobnotfound|pathnotfound|'
    r'preconditionfailed|conditionnotmet|slowdown|requesttimeout|'
    r'serverbusy|operationtimedout|serviceunavailable|internalerror)'
    r'(?:\s*</code>|["\']|\b)',
    re.IGNORECASE,
)
_AZURE_DENIED_CODES = frozenset((
    'authenticationfailed', 'invalidauthenticationinfo', 'authorizationfailure',
    'authorizationsourceipmismatch', 'authorizationprotocolmismatch',
    'authorizationservicemismatch', 'authorizationresourcetypemismatch',
    'accountisdisabled', 'insufficientaccountpermissions',
))
_DENIED_CODES = frozenset(('accessdenied', 'invalidaccesskeyid', 'signaturedoesnotmatch', 'expiredtoken')) | _AZURE_DENIED_CODES
_ITEM_DENIED_CODES = frozenset(('authorizationpermissionmismatch',))
_MISSING_CODES = frozenset(('nosuchbucket', 'nosuchkey', 'containernotfound', 'blobnotfound', 'pathnotfound'))
_PRECONDITION_CODES = frozenset(('preconditionfailed', 'conditionnotmet'))
_TRANSIENT_CODES = frozenset(('slowdown', 'requesttimeout', 'serverbusy', 'operationtimedout', 'serviceunavailable', 'internalerror'))
_TRANSIENT_PHRASES = (
    'http error: error sending request',
    'http error: operation timed out',
    'operation timed out',
    'connection reset',
    'connection refused',
    'connection closed',
    'broken pipe',
    'dns error',
    'unexpected eof',
)


def obstore_available() -> bool:
    return find_spec('obstore') is not None


def _require_obstore():
    try:
        import obstore
        import obstore.exceptions
        import obstore.store
    except ImportError:
        raise DocumentError('missing_extra', CLOUD_HINT) from None
    return obstore


def validate_bucket(bucket: str) -> str:
    if (not isinstance(bucket, str) or not _BUCKET_RE.fullmatch(bucket) or
            '..' in bucket or _IPV4_RE.fullmatch(bucket)):
        raise ConnectionDenied()
    return bucket


def normalize_prefix(prefix: str) -> str:
    if not isinstance(prefix, str):
        raise ConnectionDenied()
    if not prefix:
        return ''
    if (len(prefix) > MAX_PREFIX_LENGTH or prefix != prefix.strip() or
            any(ord(c) < 32 or ord(c) == 127 for c in prefix) or
            any(marker in prefix for marker in ('\\', '?', '#', '://', '//')) or
            prefix.startswith('/')):
        raise ConnectionDenied()
    parts = prefix.rstrip('/').split('/')
    if any(part in ('', '.', '..') for part in parts):
        raise ConnectionDenied()
    return prefix if prefix.endswith('/') else prefix + '/'


def parse_filters(patterns: str) -> tuple[str, ...]:
    if not isinstance(patterns, str) or len(patterns) > MAX_FILTERS_LENGTH:
        raise ConnectionDenied()
    globs = tuple(part.strip() for part in patterns.split(',') if part.strip())
    if any('/' in pattern or '\\' in pattern or any(ord(c) < 32 or ord(c) == 127 for c in pattern) for pattern in globs):
        raise ConnectionDenied()
    return globs


def validate_s3_credentials(credentials: Mapping[str, str]) -> tuple[str, str, str | None]:
    if not isinstance(credentials, Mapping) or not credentials:
        raise ConnectionDenied()
    keys = set(credentials)
    if not keys <= _CREDENTIAL_KEYS or not {'access_key_id', 'secret_access_key'} <= keys:
        raise ConnectionDenied()
    values = {}
    for key, value in credentials.items():
        if not isinstance(value, str) or not value.strip() or any(ord(c) < 32 or ord(c) == 127 for c in value):
            raise ConnectionDenied()
        values[key] = value
    return values['access_key_id'], values['secret_access_key'], values.get('session_token')


def _timestamp(value) -> float | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        ts = value.timestamp()
    elif type(value) in (int, float):
        ts = float(value)
    else:
        return None
    if not math.isfinite(ts):
        return None
    # S3 ListObjectsV2 reports milliseconds while HeadObject uses 1-second HTTP dates.
    return float(int(ts))


def _parse_time(value: str | None) -> float | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return _timestamp(parsedate_to_datetime(value))
    except (ValueError, TypeError, OverflowError):
        pass
    try:
        return _timestamp(datetime.fromisoformat(value.replace('Z', '+00:00')))
    except ValueError:
        return None


def _normalize_etag(etag: str | None) -> str | None:
    if not isinstance(etag, str):
        return None
    cleaned = etag.strip()
    if not cleaned or not cleaned.isascii() or any(ord(c) < 32 or ord(c) == 127 for c in cleaned):
        return None
    if cleaned.startswith(('W/"', '"')) and cleaned.endswith('"'):
        min_len = 5 if cleaned.startswith('W/"') else 3
        return cleaned if len(cleaned) >= min_len else None
    inner = cleaned.strip('"')
    return f'"{inner}"' if inner else None


def _validate_download_size(
    headers: Mapping[str, str], byte_range: tuple[int, int] | None, max_bytes: int, provider: str,
) -> int:
    if byte_range is not None:
        match = _CONTENT_RANGE_RE.fullmatch(headers.get('content-range', ''))
        if not match or int(match.group(1)) != byte_range[0] or int(match.group(2)) != byte_range[1] - 1:
            raise DocumentError('changed', f'{provider} returned an unexpected byte range.')
        if (byte_range[1] - byte_range[0]) > max_bytes:
            raise DocumentError('limit', 'Object exceeds the transfer policy.')
        return int(match.group(3))
    raw_len = headers.get('content-length', '')
    if not raw_len.isdecimal():
        raise DocumentError('unavailable', f'{provider} returned an invalid content length.')
    total_size = int(raw_len)
    if total_size > max_bytes:
        raise DocumentError('limit', 'Object exceeds the transfer policy.')
    return total_size


def _meta_to_entry(meta: Mapping, *, content_type: str = '') -> ObjectEntry:
    key = meta.get('path')
    size = meta.get('size')
    if not isinstance(key, str) or type(size) is not int or size < 0:
        raise DocumentError('unavailable', 'Object store returned invalid metadata.')
    etag = _normalize_etag(meta.get('e_tag'))
    version = meta.get('version')
    if version is not None and (not isinstance(version, str) or not version.strip()):
        version = None
    return ObjectEntry(
        key=key,
        size=size,
        etag=etag,
        version=version,
        last_modified=_timestamp(meta.get('last_modified')),
        content_type=content_type if isinstance(content_type, str) else '',
        content_hash=None,
    )


def _translate_obstore_error(
    exc: Exception, obstore, *, for_list: bool = False, for_estimate: bool = False,
    for_item: bool = False, allow_item_denial: bool = False,
) -> Exception:
    errors = obstore.exceptions
    cleaned = _REQ_TARGET_RE.sub('', _URI_FIELD_RE.sub('', str(exc)))
    lowered = cleaned.lower()
    status_codes = {int(match.group(1)) for match in _HTTP_STATUS_RE.finditer(cleaned)}
    s3_codes = {match.group(1).lower() for match in _S3_CODE_RE.finditer(cleaned)}
    if isinstance(exc, errors.UnauthenticatedError) or 401 in status_codes or s3_codes & _DENIED_CODES:
        return ConnectionDenied()
    if isinstance(exc, errors.PermissionDeniedError) or 403 in status_codes or s3_codes & _ITEM_DENIED_CODES:
        if for_item and allow_item_denial and (s3_codes & _ITEM_DENIED_CODES):
            return PermissionError('Document access denied.')
        return ConnectionDenied()
    if isinstance(exc, (errors.PreconditionError, errors.NotModifiedError)):
        return DocumentError('changed', 'Object changed during download.')
    if isinstance(exc, errors.NotFoundError):
        if for_estimate:
            return DocumentError('missing', 'Bucket or prefix not found.')
        if for_list:
            return ConnectionDenied()
        return DocumentError('changed', 'Object changed during download.')
    if isinstance(exc, errors.NotSupportedError):
        return DocumentError('unavailable', 'Object store operation unavailable.')
    if isinstance(exc, errors.InvalidPathError):
        return DocumentError('unavailable', 'Object key rejected by storage backend.')
    if 412 in status_codes or s3_codes & _PRECONDITION_CODES:
        return DocumentError('changed', 'Object changed during download.')
    if 404 in status_codes or s3_codes & _MISSING_CODES:
        if for_estimate:
            return DocumentError('missing', 'Bucket or prefix not found.')
        if for_list:
            return ConnectionDenied()
        return DocumentError('changed', 'Object changed during download.')
    if 'error following redirect' in lowered:
        return DocumentError('redirect', 'Object store redirect refused.')
    if (isinstance(exc, (TimeoutError, OSError)) or
            any(code in (408, 429) or code >= 500 for code in status_codes) or
            s3_codes & _TRANSIENT_CODES or
            any(phrase in lowered for phrase in _TRANSIENT_PHRASES)):
        return TransientError()
    return DocumentError('unavailable', 'Object store unavailable.')


def s3_egress(profile: S3Profile) -> Callable[..., Callable[[str], ObstoreBackend]]:
    """Build an OutboundPolicy sdk_egress factory bound strictly to one S3Profile.

    Disables environment credentials, IMDS, plain HTTP and environment proxies,
    and restricts direct egress to the approved profile host (or bucket-scoped
    virtual host) via a closed proxy fallback so cross-host redirects and
    HTTPS-to-HTTP downgrades fail closed. Same-host HTTPS redirects remain
    governed by the underlying obstore HTTP client.
    """
    obstore = _require_obstore()
    parsed = urlsplit(profile.endpoint)
    host = parsed.hostname
    if not host:
        raise ConnectionDenied()
    port = parsed.port

    def open_sdk(credentials: Mapping[str, str], *, timeout: float, max_bytes: int, before_request: Callable[[], None]):
        access_key, secret_key, session_token = validate_s3_credentials(credentials)

        def credential_provider():
            return {
                'access_key_id': access_key,
                'secret_access_key': secret_key,
                'token': session_token,
                'expires_at': None,
            }

        def open_bucket(bucket: str) -> ObstoreBackend:
            checked = validate_bucket(bucket)
            if profile.virtual_hosted_style:
                # Reject dots so single-label wildcard TLS certificates verify safely.
                if '.' in checked:
                    raise ConnectionDenied()
                target_host = f'{checked}.{host}'
                endpoint = f'https://{target_host}:{port}' if port else f'https://{target_host}'
            else:
                target_host = host
                endpoint = profile.endpoint
            client_options = {
                'allow_http': False,
                'timeout': timedelta(seconds=float(timeout)),
                'connect_timeout': timedelta(seconds=min(float(timeout), 10.0)),
                # Override env proxies (HTTP_PROXY/HTTPS_PROXY) while permitting direct egress to target_host only.
                'proxy_url': 'http://127.0.0.1:1',
                'proxy_excludes': target_host,
            }
            store = obstore.store.S3Store(
                checked,
                region=profile.region,
                default_region=profile.region,
                endpoint=endpoint,
                aws_endpoint_url_s3=endpoint,
                virtual_hosted_style_request=profile.virtual_hosted_style,
                skip_signature=False,
                request_payer=False,
                s3_express=False,
                imdsv1_fallback=False,
                unsigned_payload=False,
                credential_provider=credential_provider,
                client_options=client_options,
                retry_config={'max_retries': 0},
            )
            return ObstoreBackend(store, before_request=before_request)

        return open_bucket

    return open_sdk


def _load_profile_specs(raw: str | None, env_var: str) -> list[dict]:
    """Parse JSON profile entries from an explicit string or environment variable."""
    text = os.getenv(env_var, '') if raw is None else raw
    if not text.strip():
        return []
    try:
        parsed = json.loads(text)
    except ValueError:
        raise ConnectionDenied() from None
    entries: list[dict] = []
    if isinstance(parsed, dict):
        for name, spec in parsed.items():
            if not isinstance(spec, dict) or 'name' in spec:
                raise ConnectionDenied()
            entries.append({'name': name, **spec})
    elif isinstance(parsed, list):
        for spec in parsed:
            if not isinstance(spec, dict):
                raise ConnectionDenied()
            entries.append(spec)
    else:
        raise ConnectionDenied()
    return entries


def _check_unique_profiles(profiles: Sequence) -> tuple:
    names, labels, origins = set(), set(), set()
    for profile in profiles:
        origin, = _origins([profile.endpoint], 'https')
        if profile.name in names or profile.label in labels or origin in origins:
            raise ConnectionDenied()
        names.add(profile.name)
        labels.add(profile.label)
        origins.add(origin)
    return tuple(profiles)


@cache
def _tls_context() -> ssl.SSLContext:
    return ssl.create_default_context()


@asynccontextmanager
async def _silent_http(
    method: str, url_text: str, *, headers: Mapping[str, str] | None = None,
    body: bytes = b'', timeout: float = 30.0, allow_http: bool = False,
):
    """Guarded HTTP/1.1 exchange over h11 with zero request logging, proxies or redirects."""
    parts = urlsplit(url_text)
    host = parts.hostname
    if not host or (parts.scheme != 'https' and not (allow_http and parts.scheme == 'http')):
        raise ConnectionDenied()
    secure = parts.scheme == 'https'
    port = parts.port or (443 if secure else 80)
    deadline = asyncio.get_running_loop().time() + float(timeout)
    try:
        async with asyncio.timeout_at(deadline):
            addresses = await _resolve(host)
    except (TimeoutError, OSError):
        raise TransientError() from None
    if not addresses or (not allow_http and not all(_public(addr) for addr in addresses)):
        raise ConnectionDenied()
    tls = _tls_context() if secure else None
    writer = None
    for address in addresses:
        try:
            async with asyncio.timeout_at(deadline):
                reader, writer = await asyncio.open_connection(
                    address, port, ssl=tls, server_hostname=host if secure else None,
                )
            break
        except (ssl.SSLError, PermissionError):
            raise ConnectionDenied() from None
        except (TimeoutError, OSError):
            continue
    if writer is None:
        raise TransientError()
    try:
        wire = h11.Connection(h11.CLIENT)
        target = (parts.path or '/') + (f'?{parts.query}' if parts.query else '')
        host_name = f'[{host}]' if ':' in host else host
        host_header = f'{host_name}:{port}' if parts.port else host_name
        try:
            req_headers = [
                (b'host', host_header.encode('ascii')),
                (b'accept-encoding', b'identity'),
                (b'connection', b'close'),
            ]
            if body:
                req_headers.append((b'content-length', str(len(body)).encode('ascii')))
            for k, v in (headers or {}).items():
                if k.lower() in ('host', 'accept-encoding', 'connection', 'content-length'):
                    continue
                req_headers.append((k.encode('latin-1'), v.encode('latin-1')))
            writer.write(wire.send(h11.Request(
                method=method.encode('ascii'), target=target.encode('ascii'), headers=req_headers,
            )))
            if body:
                writer.write(wire.send(h11.Data(data=body)))
            writer.write(wire.send(h11.EndOfMessage()))
        except (UnicodeEncodeError, h11.LocalProtocolError):
            raise DocumentError('unavailable', 'Invalid object store request.') from None
        async with asyncio.timeout_at(deadline):
            await writer.drain()

        async def next_event():
            while (ev := wire.next_event()) is h11.NEED_DATA:
                async with asyncio.timeout_at(deadline):
                    chunk = await reader.read(65_536)
                wire.receive_data(chunk)
            return ev

        reply = await next_event()
        for _ in range(8):
            if not isinstance(reply, h11.InformationalResponse):
                break
            reply = await next_event()
        if not isinstance(reply, h11.Response):
            raise DocumentError('unavailable', 'Unexpected object store response.')
        resp_headers = httpx.Headers(reply.headers)
        encodings = [
            enc.strip().lower()
            for enc in resp_headers.get_list('content-encoding', split_commas=True)
            if enc.strip()
        ]
        if any(enc != 'identity' for enc in encodings):
            raise DocumentError('limit', 'Compressed object store response refused.')

        async def chunks() -> AsyncIterator[bytes]:
            if method == 'HEAD':
                return
            try:
                while isinstance(ev := await next_event(), h11.Data):
                    yield bytes(ev.data)
                if not isinstance(ev, h11.EndOfMessage):
                    raise TransientError()
            except h11.RemoteProtocolError:
                raise TransientError() from None
            except (ConnectionDenied, PermissionError, TransientError, DocumentError):
                raise
            except (TimeoutError, OSError):
                raise TransientError() from None

        yield reply.status_code, resp_headers, chunks()
    except (ConnectionDenied, PermissionError, TransientError, DocumentError):
        raise
    except (TimeoutError, OSError, h11.RemoteProtocolError):
        raise TransientError() from None
    finally:
        writer.close()


async def _read_bounded(chunks: AsyncIterator[bytes], limit: int) -> bytes:
    data = bytearray()
    async for chunk in chunks:
        if len(data) + len(chunk) > limit:
            raise DocumentError('limit', 'Object store response exceeded metadata limit.')
        data.extend(chunk)
    return bytes(data)


def _encode_validator(etag: str | None, version: str | None, size: int) -> str:
    return json.dumps([etag or '', version or '', size], separators=(',', ':'))


def _decode_validator(text: str) -> tuple[str, str, int]:
    try:
        etag, version, size = json.loads(text)
    except (ValueError, TypeError):
        raise DocumentError('changed', 'Invalid object validator.') from None
    if not isinstance(etag, str) or not isinstance(version, str) or type(size) is not int or size < 0:
        raise DocumentError('changed', 'Invalid object validator.')
    return etag, version, size


def _encode_cursor(mode: str, **fields) -> str:
    return json.dumps({'m': mode, **fields}, separators=(',', ':'))


def _decode_cursor(cursor: str) -> dict:
    try:
        parsed = json.loads(cursor)
    except (ValueError, TypeError):
        raise DocumentError('incomplete', 'Invalid listing cursor.') from None
    if not isinstance(parsed, dict) or parsed.get('m') not in ('offset', 'replay', 'token'):
        raise DocumentError('incomplete', 'Invalid listing cursor.')
    if parsed['m'] == 'offset':
        if not isinstance(parsed.get('k'), str) or not parsed['k']:
            raise DocumentError('incomplete', 'Invalid offset cursor.')
    elif parsed['m'] == 'token':
        if not isinstance(parsed.get('t'), str) or not parsed['t']:
            raise DocumentError('incomplete', 'Invalid continuation cursor.')
    elif (type(parsed.get('n')) is not int or parsed['n'] < 1 or
            not isinstance(parsed.get('h'), str) or len(parsed['h']) != 64):
        raise DocumentError('incomplete', 'Invalid replay cursor.')
    return parsed


@dataclass(frozen=True, slots=True)
class S3Profile:
    """Operator-approved S3 or S3-compatible endpoint profile with secure egress."""

    name: str
    label: str
    endpoint: str
    region: str
    virtual_hosted_style: bool = False

    def __post_init__(self):
        if not isinstance(self.name, str) or not _PROFILE_NAME_RE.fullmatch(self.name):
            raise ConnectionDenied()
        if (not isinstance(self.label, str) or not self.label.strip() or len(self.label) > 128 or
                any(not c.isprintable() for c in self.label)):
            raise ConnectionDenied()
        if not isinstance(self.region, str) or not _REGION_RE.fullmatch(self.region):
            raise ConnectionDenied()
        if type(self.virtual_hosted_style) is not bool:
            raise ConnectionDenied()
        _origins([self.endpoint], 'https')
        if self.virtual_hosted_style:
            host = urlsplit(self.endpoint).hostname or ''
            try:
                ipaddress.ip_address(host)
            except ValueError:
                pass
            else:
                raise ConnectionDenied()


@dataclass(frozen=True, slots=True)
class ObjectEntry:
    """Normalized provider object metadata. Never set content_hash from an ETag."""

    key: str
    size: int
    etag: str | None = None
    version: str | None = None
    last_modified: float | None = None
    content_type: str = ''
    content_hash: str | None = None
    is_directory: bool = False


class ObjectBackend(Protocol):
    """Minimal async object-store surface shared across S3, Azure and GCS backends."""

    supports_offset: bool

    def list_chunks(
        self, prefix: str, *, offset: str | None = None, chunk_size: int = 1000, for_estimate: bool = False,
    ) -> AsyncIterator[Sequence[ObjectEntry]]: ...

    async def head(self, key: str) -> ObjectEntry: ...

    async def get(
        self, key: str, *, if_match: str | None = None, version: str | None = None,
        byte_range: tuple[int, int] | None = None,
    ) -> tuple[ObjectEntry, AsyncIterator[bytes]]: ...


class _OffsetUnsupported(Exception):
    """Internal signal that the backend cannot resume from a key offset."""


class _ManagedByteStream:
    """Closeable async byte stream that exits its context manager even if never iterated."""

    def __init__(self, body_iter: AsyncIterator[bytes], cm):
        self._iter = body_iter
        self._cm = cm
        self._closed = False

    def __aiter__(self) -> AsyncIterator[bytes]:
        return self

    async def __anext__(self) -> bytes:
        if self._closed:
            raise StopAsyncIteration
        try:
            return await self._iter.__anext__()
        except BaseException:
            await self.aclose()
            raise

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        await self._cm.__aexit__(None, None, None)


class ObstoreBackend:
    """Async adapter over an obstore ObjectStore (S3Store, AzureStore, GCSStore)."""

    supports_offset = True

    def __init__(self, store, *, before_request: Callable[[], None] | None = None, allow_item_denial: bool = False):
        self._obstore = _require_obstore()
        self._store = store
        self._before_request = before_request
        self._allow_item_denial = allow_item_denial

    def _charge(self):
        if self._before_request is not None:
            self._before_request()

    async def list_chunks(
        self, prefix: str, *, offset: str | None = None, chunk_size: int = 1000, for_estimate: bool = False,
    ) -> AsyncIterator[Sequence[ObjectEntry]]:
        self._charge()
        kwargs = {'chunk_size': chunk_size}
        if offset is not None:
            kwargs['offset'] = offset
        try:
            stream = self._obstore.list(self._store, prefix=prefix or None, **kwargs)
            first = True
            async for batch in stream:
                if not first:
                    self._charge()
                first = False
                yield tuple(_meta_to_entry(meta) for meta in batch)
        except self._obstore.exceptions.NotSupportedError:
            if offset is not None:
                raise _OffsetUnsupported() from None
            raise DocumentError('unavailable', 'Object listing unsupported.') from None
        except (ConnectionDenied, TransientError, DocumentError):
            raise
        except Exception as exc:  # cleanup: ignore[blind-except] Never leak obstore URLs or headers.
            raise _translate_obstore_error(exc, self._obstore, for_list=True, for_estimate=for_estimate) from None

    async def head(self, key: str) -> ObjectEntry:
        self._charge()
        try:
            meta = await self._obstore.head_async(self._store, key)
        except (ConnectionDenied, PermissionError, TransientError, DocumentError):
            raise
        except Exception as exc:  # cleanup: ignore[blind-except] Never leak obstore URLs or headers.
            raise _translate_obstore_error(
                exc, self._obstore, for_item=True, allow_item_denial=self._allow_item_denial,
            ) from None
        return _meta_to_entry(meta)

    async def get(
        self, key: str, *, if_match: str | None = None, version: str | None = None,
        byte_range: tuple[int, int] | None = None,
    ) -> tuple[ObjectEntry, AsyncIterator[bytes]]:
        self._charge()
        options = {}
        if if_match:
            options['if_match'] = if_match
        if version:
            options['version'] = version
        if byte_range is not None:
            options['range'] = byte_range
        try:
            result = await self._obstore.get_async(self._store, key, options=options or None)
        except (ConnectionDenied, PermissionError, TransientError, DocumentError):
            raise
        except Exception as exc:  # cleanup: ignore[blind-except] Never leak obstore URLs or headers.
            raise _translate_obstore_error(
                exc, self._obstore, for_item=True, allow_item_denial=self._allow_item_denial,
            ) from None
        attrs = dict(getattr(result, 'attributes', {}) or {})
        content_type = ''
        for attr_key, attr_val in attrs.items():
            if str(attr_key).lower() == 'content-type':
                content_type = str(attr_val)
                break
        entry = _meta_to_entry(result.meta, content_type=content_type)

        async def _stream() -> AsyncIterator[bytes]:
            try:
                async for chunk in result.stream(min_chunk_size=65_536):
                    yield bytes(chunk)
            except (ConnectionDenied, PermissionError, TransientError, DocumentError):
                raise
            except Exception as exc:  # cleanup: ignore[blind-except] Never leak obstore URLs or headers.
                raise _translate_obstore_error(
                    exc, self._obstore, for_item=True, allow_item_denial=self._allow_item_denial,
                ) from None

        return entry, _stream()


class ObjectStoreConnector:
    """Reusable StorageConnector and RangeConnector over an ObjectBackend.

    Resolves transport and credentials on demand via RemoteConnection. Never
    falls back to ambient cloud environment variables.
    """

    @classmethod
    def validate_location(cls, location: Mapping[str, str]) -> None:
        validate_bucket(location.get('bucket', ''))
        normalize_prefix(location.get('prefix', ''))
        parse_filters(location.get('filters', ''))

    @classmethod
    def validate_credentials(cls, credentials: Mapping[str, str]) -> None:
        validate_s3_credentials(credentials)

    def __init__(self, connection: RemoteConnection):
        self.source_id = connection.source_id
        self._connection = connection
        self._endpoint = connection.location['endpoint']
        self._init_target(connection.location)
        self._prefix = normalize_prefix(connection.location.get('prefix', ''))
        self._filters = parse_filters(connection.location.get('filters', ''))
        # Construct the transport off the event loop (same contract as HTTPConnector).
        self._limit = min(connection.transport().max_bytes, int(connection.location.get('max_bytes', 64 << 20)))
        self._pinned_versions: dict[tuple[str, str, int], str] = {}
        self._cached_backend: tuple[tuple, ObjectBackend] | None = None

    def _init_target(self, location: Mapping[str, str]) -> None:
        self._bucket = validate_bucket(location['bucket'])

    def _open_target(self, client):
        return client(self._bucket) if callable(client) else client

    def _pin_version(self, pin: tuple[str, str, int], version: str) -> None:
        if pin not in self._pinned_versions and len(self._pinned_versions) >= _MAX_PINNED_VERSIONS:
            self._pinned_versions.pop(next(iter(self._pinned_versions)))
        self._pinned_versions[pin] = version

    def _open_backend(self) -> ObjectBackend:
        transport = self._connection.transport()
        credentials = self._connection.credentials()
        if not credentials:
            raise ConnectionDenied()
        policy = getattr(transport, '_policy', None)
        origin = getattr(transport, '_origin', None)
        cache_key = None
        if policy is not None:
            egress = getattr(policy, '_egress', {}).get(origin)
            digest = hashlib.sha256(json.dumps(sorted(credentials.items())).encode('utf-8')).hexdigest()
            cache_key = (id(policy), origin, id(egress), digest)
            if self._cached_backend is not None and self._cached_backend[0] == cache_key:
                return self._cached_backend[1]
        client = transport.sdk(credentials)
        backend = self._open_target(client)
        if cache_key is not None:
            self._cached_backend = (cache_key, backend)
        return backend

    async def _backend(self) -> ObjectBackend:
        return await asyncio.to_thread(self._open_backend)

    def _is_prefix_marker(self, entry: ObjectEntry) -> bool:
        if entry.is_directory:
            return True
        return entry.size == 0 and (entry.key.endswith('/') or (bool(self._prefix) and entry.key + '/' == self._prefix))

    def _entry_to_item(self, entry: ObjectEntry) -> RemoteItem | None:
        if not isinstance(entry.key, str) or not entry.key:
            raise DocumentError('incomplete', 'Object key escaped the configured prefix.')
        if self._is_prefix_marker(entry):
            return None
        if not entry.key.startswith(self._prefix):
            raise DocumentError('incomplete', 'Object key escaped the configured prefix.')
        label = entry.key.rsplit('/', 1)[-1]
        mime = mime_type(label, entry.content_type)
        if not mime:
            return None
        if self._filters and not any(fnmatchcase(label, pattern) for pattern in self._filters):
            return None
        if not entry.etag and not entry.version:
            raise DocumentError('incomplete', 'Object lacks an ETag or version validator.')
        return RemoteItem(
            external_id=entry.key,
            label=label,
            size=entry.size,
            mime=mime,
            validator=_encode_validator(entry.etag, entry.version, entry.size),
            version=entry.version,
            locator=entry.key,
            changed_at=entry.last_modified,
            content_hash=entry.content_hash,
        )

    def _check_entry(self, entry: ObjectEntry, seen_keys: set[str]) -> bool:
        if not isinstance(entry.key, str) or not entry.key:
            raise DocumentError('incomplete', 'Object key escaped the configured prefix.')
        if self._is_prefix_marker(entry):
            return False
        if not entry.key.startswith(self._prefix):
            raise DocumentError('incomplete', 'Object key escaped the configured prefix.')
        if entry.key in seen_keys:
            raise DocumentError('incomplete', 'Duplicate key in object listing.')
        seen_keys.add(entry.key)
        return True

    async def _list_offset(self, backend: ObjectBackend, start_after: str | None, limit: int, *, for_estimate: bool):
        matched, seen_keys = [], set()
        digest = hashlib.sha256()
        seen_count, scanned, prev_key, last_key, ordered, stopped = 0, 0, start_after, start_after, True, False
        scan_budget = 1000 if for_estimate else max(limit * 4, 1000)

        async with aclosing(backend.list_chunks(
            self._prefix, offset=start_after, chunk_size=min(limit, 1000), for_estimate=for_estimate,
        )) as chunks:
            async for chunk in chunks:
                if not chunk:
                    scanned += 1
                    if scanned >= scan_budget:
                        stopped = True
                        break
                    continue
                for entry in chunk:
                    scanned += 1
                    if not self._check_entry(entry, seen_keys):
                        if ordered and entry.key.startswith(self._prefix) and (prev_key is None or entry.key > prev_key):
                            prev_key = last_key = entry.key
                        if scanned >= scan_budget:
                            stopped = True
                            break
                        continue
                    if prev_key is not None and entry.key <= prev_key:
                        if start_after is not None:
                            raise DocumentError('incomplete', 'Out-of-order object listing after offset cursor.')
                        ordered = False
                    if ordered:
                        prev_key = entry.key
                    last_key = entry.key
                    seen_count += 1
                    digest.update(f'{entry.key}\0'.encode())
                    if item := self._entry_to_item(entry):
                        matched.append(item)
                    if len(matched) == limit or scanned >= scan_budget:
                        stopped = True
                        break
                if stopped:
                    break

        if not stopped:
            return Listing(tuple(matched), cursor=None, complete=True)
        if ordered and last_key is not None and last_key != start_after:
            return Listing(tuple(matched), cursor=_encode_cursor('offset', k=last_key), complete=False)
        if seen_count > 0:
            return Listing(tuple(matched), cursor=_encode_cursor('replay', n=seen_count, h=digest.hexdigest()), complete=False)
        raise DocumentError('incomplete', 'Object listing made no forward progress.')

    async def _list_replay(self, backend: ObjectBackend, target_n: int, target_h: str | None, limit: int, *, for_estimate: bool):
        matched, seen_keys = [], set()
        digest = hashlib.sha256()
        seen_count = scanned_after = skipped_before = 0
        scan_budget = 1000 if for_estimate else max(limit * 4, 1000)
        before_budget = max(scan_budget, target_n * 4)
        stopped = False

        async with aclosing(backend.list_chunks(
            self._prefix, offset=None, chunk_size=min(limit, 1000), for_estimate=for_estimate,
        )) as chunks:
            async for chunk in chunks:
                if not chunk:
                    if seen_count >= target_n:
                        scanned_after += 1
                        if scanned_after >= scan_budget:
                            stopped = True
                            break
                    else:
                        skipped_before += 1
                        if skipped_before >= before_budget:
                            raise DocumentError('incomplete', 'Object listing made no forward progress.')
                    continue
                for entry in chunk:
                    if not self._check_entry(entry, seen_keys):
                        if seen_count >= target_n:
                            scanned_after += 1
                            if scanned_after >= scan_budget:
                                stopped = True
                                break
                        else:
                            skipped_before += 1
                            if skipped_before >= before_budget:
                                raise DocumentError('incomplete', 'Object listing made no forward progress.')
                        continue
                    seen_count += 1
                    digest.update(f'{entry.key}\0'.encode())
                    if seen_count < target_n:
                        continue
                    if seen_count == target_n:
                        if digest.hexdigest() != target_h:
                            raise DocumentError('changed', 'Bucket listing changed since the checkpoint.')
                        continue
                    scanned_after += 1
                    if item := self._entry_to_item(entry):
                        matched.append(item)
                    if len(matched) == limit or scanned_after >= scan_budget:
                        stopped = True
                        break
                if stopped:
                    break

        if seen_count < target_n:
            raise DocumentError('changed', 'Bucket listing shrank since the checkpoint.')
        if not stopped:
            return Listing(tuple(matched), cursor=None, complete=True)
        if seen_count <= target_n:
            raise DocumentError('incomplete', 'Object listing made no forward progress.')
        return Listing(tuple(matched), cursor=_encode_cursor('replay', n=seen_count, h=digest.hexdigest()), complete=False)

    async def _list_token(self, backend, token: str | None, limit: int, *, for_estimate: bool):
        matched, seen_keys, seen_tokens = [], set(), set()
        if token is not None:
            seen_tokens.add(token)
        scan_budget = 1000 if for_estimate else max(limit * 4, 1000)
        scanned = pages = 0
        current = token
        while True:
            entries, next_token = await backend.list_page_token(
                self._prefix, token=current, limit=min(limit, 1000), for_estimate=for_estimate,
            )
            pages += 1
            next_token = next_token or None
            if next_token is not None:
                if next_token in seen_tokens:
                    raise DocumentError('incomplete', 'Repeated continuation token in object listing.')
                seen_tokens.add(next_token)
            if not entries:
                scanned += 1
            for entry in entries:
                scanned += 1
                if not self._check_entry(entry, seen_keys):
                    continue
                if item := self._entry_to_item(entry):
                    matched.append(item)
            if len(matched) > limit:
                raise DocumentError('incomplete', 'Object listing exceeded the requested page size.')
            if next_token is None:
                return Listing(tuple(matched), cursor=None, complete=True)
            if matched or scanned >= scan_budget or pages >= _MAX_TOKEN_PAGES:
                return Listing(tuple(matched), cursor=_encode_cursor('token', t=next_token), complete=False)
            current = next_token

    async def _list_page(self, cursor: str | None, limit: int, *, for_estimate: bool) -> Listing:
        if type(limit) is not int or limit < 1:
            raise DocumentError('incomplete', 'Specify a positive listing page size.')
        parsed = _decode_cursor(cursor) if cursor is not None else None
        backend = await self._backend()
        has_token = callable(getattr(backend, 'list_page_token', None))
        use_offset = bool(getattr(backend, 'supports_offset', False))
        if parsed is None:
            if has_token:
                return await self._list_token(backend, None, limit, for_estimate=for_estimate)
            if use_offset:
                return await self._list_offset(backend, None, limit, for_estimate=for_estimate)
            return await self._list_replay(backend, 0, None, limit, for_estimate=for_estimate)
        if parsed['m'] == 'token':
            if not has_token:
                raise DocumentError('changed', 'Object store no longer supports continuation tokens.')
            return await self._list_token(backend, parsed['t'], limit, for_estimate=for_estimate)
        if parsed['m'] == 'offset':
            if not use_offset:
                raise DocumentError('changed', 'Object store no longer supports offset resumption.')
            try:
                return await self._list_offset(backend, parsed['k'], limit, for_estimate=for_estimate)
            except _OffsetUnsupported:
                raise DocumentError('changed', 'Object store does not support offset resumption.') from None
        return await self._list_replay(backend, parsed['n'], parsed['h'], limit, for_estimate=for_estimate)

    async def list_page(self, cursor: str | None, limit: int) -> Listing:
        return await self._list_page(cursor, limit, for_estimate=False)

    async def estimate(self, policy: strategy.ReadPolicy | None = None) -> tuple[int, int, bool]:
        """Count matching objects and bytes up to confirmation limits without downloading bodies."""
        limits = policy or strategy.ReadPolicy()
        files = size = pages = 0
        cursor = None
        max_pages = max(1, _MAX_ESTIMATE_SCANNED // 1000)
        while True:
            page = await self._list_page(cursor, 1000, for_estimate=True)
            files += len(page.items)
            size += sum(item.size for item in page.items)
            pages += 1
            over = files > limits.confirm_files or size > limits.confirm_bytes
            if over or page.complete:
                return files, size, over
            if pages >= max_pages:
                return files, size, True
            cursor = page.cursor

    async def stat(self, item: RemoteItem) -> RemoteItem:
        expected_etag, expected_version, expected_size = _decode_validator(item.validator)
        backend = await self._backend()
        entry = await backend.head(item.locator)
        if entry.key != item.locator or not entry.key.startswith(self._prefix):
            raise DocumentError('changed', 'Object key changed after discovery.')
        pin = (item.locator, expected_etag, expected_size)
        if expected_version:
            if (entry.etag or '') == expected_etag and (entry.version or '') == expected_version and entry.size == expected_size:
                return item
            updated = self._entry_to_item(entry)
            if updated is None:
                raise DocumentError('changed', 'Object no longer matches the configured filter.')
            return updated
        if (entry.etag or '') == expected_etag and entry.size == expected_size:
            if entry.version:
                pinned = self._pinned_versions.get(pin)
                if pinned is None:
                    self._pin_version(pin, entry.version)
                elif pinned != entry.version:
                    self._pinned_versions.pop(pin, None)
                    updated = self._entry_to_item(entry)
                    if updated is None:
                        raise DocumentError('changed', 'Object version changed during read.')
                    return updated
            return item
        updated = self._entry_to_item(entry)
        if updated is None:
            raise DocumentError('changed', 'Object no longer matches the configured filter.')
        return updated

    async def _read_chunks(self, item: RemoteItem, expected: int, *, max_bytes: int, byte_range: tuple[int, int] | None):
        expected_etag, expected_version, expected_size = _decode_validator(item.validator)
        if expected_size != item.size or (not expected_etag and not expected_version):
            raise DocumentError('changed', 'Invalid object validator.')
        pin = (item.locator, expected_etag, expected_size)
        version = expected_version or self._pinned_versions.get(pin) or None
        backend = await self._backend()
        entry, chunks = await backend.get(
            item.locator, if_match=expected_etag or None, version=version, byte_range=byte_range,
        )
        async with aclosing(chunks) as source:
            if (entry.size != item.size or
                    (expected_etag and (entry.etag or '') != expected_etag) or
                    (version and (entry.version or '') != version)):
                raise DocumentError('changed', 'Object changed during download.')
            if byte_range is None and not expected_version and entry.version:
                self._pin_version(pin, entry.version)
            received = 0
            async for chunk in source:
                received += len(chunk)
                if received > expected:
                    raise DocumentError('changed', 'Object grew during download.')
                if received > max_bytes:
                    raise DocumentError('limit', 'Object exceeds the transfer policy.')
                yield chunk
        if received != expected:
            raise DocumentError('changed', 'Incomplete object download.')

    async def stream(self, item: RemoteItem, max_bytes: int):
        if item.size > min(max_bytes, self._limit):
            raise DocumentError('limit', 'Object exceeds the configured byte limit.')
        async for chunk in self._read_chunks(item, item.size, max_bytes=max_bytes, byte_range=None):
            yield chunk

    async def read_range(self, item: RemoteItem, start: int, stop: int):
        expected_etag, expected_version, expected_size = _decode_validator(item.validator)
        if (type(start) is not int or type(stop) is not int or
                not 0 <= start < stop <= min(item.size, self._limit) or
                expected_size != item.size or (not expected_etag and not expected_version)):
            raise DocumentError('range', 'Choose a bounded range with a verified object validator.')
        async for chunk in self._read_chunks(item, stop - start, max_bytes=stop - start, byte_range=(start, stop)):
            yield chunk
