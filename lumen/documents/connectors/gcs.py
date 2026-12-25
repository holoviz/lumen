"""Google Cloud Storage prefix connector over the GCS JSON API.

Uses operator-approved HTTPS profiles and explicit scoped credentials (OAuth2
access token or service account JSON key) without reading ambient GCP
environment variables or metadata servers. Maps generation, ETag and size to
opaque validators with conditional reads.
"""

from __future__ import annotations

import base64
import json
import re
import time

from collections.abc import (
    AsyncIterator, Callable, Mapping, Sequence,
)
from dataclasses import dataclass
from datetime import datetime
from urllib.parse import quote, urlencode, urlsplit

from ..jobs import TransientError
from ..models import DocumentError
from .base import ConnectionDenied
from .object_store import (
    _PROFILE_NAME_RE, ObjectEntry, ObjectStoreConnector,
    _check_unique_profiles, _load_profile_specs, _read_bounded,
    _require_obstore, _silent_http, _timestamp, normalize_prefix,
    parse_filters,
)
from .transport import _origins, _url

DEFAULT_TOKEN_URI = 'https://oauth2.googleapis.com/token'
GCS_READONLY_SCOPE = 'https://www.googleapis.com/auth/devstorage.read_only'

_PROJECT_RE = re.compile(r'^[a-z][a-z0-9-]{4,28}[a-z0-9]$')
_GCS_BUCKET_RE = re.compile(r'^[a-z0-9][a-z0-9._-]{1,61}[a-z0-9]$')
_IPV4_RE = re.compile(r'^\d+\.\d+\.\d+\.\d+$')
_TOKEN_RE = re.compile(r'^[!-~]{1,8192}$')
_CREDENTIAL_KEYS = frozenset(('access_token', 'service_account_key'))
_AUTH_REASONS = frozenset(('autherror', 'accountdisabled', 'unauthorized', 'invalidcredentials'))
_CONTENT_RANGE_RE = re.compile(r'^bytes (\d+)-(\d+)/(\d+)$')


def validate_gcp_project(project: str) -> str:
    if not isinstance(project, str) or not _PROJECT_RE.fullmatch(project):
        raise ConnectionDenied()
    return project


def validate_gcs_bucket(bucket: str) -> str:
    if (not isinstance(bucket, str) or not _GCS_BUCKET_RE.fullmatch(bucket) or
            '..' in bucket or _IPV4_RE.fullmatch(bucket)):
        raise ConnectionDenied()
    return bucket


def validate_gcs_credentials(
    credentials: Mapping[str, str], *, allowed_token_uri: str | None = None,
) -> tuple[str, str | dict[str, str]]:
    if not isinstance(credentials, Mapping) or len(credentials) != 1:
        raise ConnectionDenied()
    (kind, value), = credentials.items()
    if kind not in _CREDENTIAL_KEYS or not isinstance(value, str) or not value.strip():
        raise ConnectionDenied()
    cleaned = value.strip()
    if kind == 'access_token':
        if not _TOKEN_RE.fullmatch(cleaned):
            raise ConnectionDenied()
        return kind, cleaned
    if len(cleaned) > 16_384:
        raise ConnectionDenied()
    try:
        info = json.loads(cleaned)
    except ValueError:
        raise ConnectionDenied() from None
    if not isinstance(info, dict) or info.get('type') != 'service_account':
        raise ConnectionDenied()
    if 'gcs_base_url' in info or 'disable_oauth' in info:
        raise ConnectionDenied()
    email = info.get('client_email')
    private_key = info.get('private_key')
    if (not isinstance(email, str) or '@' not in email or not email.isascii() or
            any(ord(c) < 32 or ord(c) == 127 or c.isspace() for c in email)):
        raise ConnectionDenied()
    if not isinstance(private_key, str) or '-----BEGIN' not in private_key:
        raise ConnectionDenied()
    expected_uri = allowed_token_uri or DEFAULT_TOKEN_URI
    token_uri = info.get('token_uri')
    if token_uri is not None:
        if not isinstance(token_uri, str) or not token_uri.strip():
            raise ConnectionDenied()
        cleaned_uri = token_uri.strip()
        if allowed_token_uri is not None:
            if cleaned_uri != allowed_token_uri:
                raise ConnectionDenied()
        else:
            parsed_uri = _url(cleaned_uri)
            if parsed_uri.scheme != 'https':
                raise ConnectionDenied()
        expected_uri = cleaned_uri
    return kind, {'client_email': email, 'private_key': private_key, 'token_uri': expected_uri}


@dataclass(frozen=True, slots=True)
class GCSProfile:
    """Operator-approved Google Cloud Storage HTTPS endpoint profile."""

    name: str
    label: str
    endpoint: str
    token_uri: str = DEFAULT_TOKEN_URI

    def __post_init__(self):
        if not isinstance(self.name, str) or not _PROFILE_NAME_RE.fullmatch(self.name):
            raise ConnectionDenied()
        if (not isinstance(self.label, str) or not self.label.strip() or len(self.label) > 128 or
                any(not c.isprintable() for c in self.label)):
            raise ConnectionDenied()
        _origins([self.endpoint], 'https')
        parsed_token = _url(self.token_uri)
        if parsed_token.scheme != 'https':
            raise ConnectionDenied()


def load_gcs_profiles(raw: str | None = None) -> tuple[GCSProfile, ...]:
    """Parse operator-approved GCS endpoint profiles from JSON."""
    entries = _load_profile_specs(raw, 'LUMEN_DOCUMENT_GCS_PROFILES')
    allowed = {'name', 'label', 'endpoint', 'token_uri'}
    profiles: list[GCSProfile] = []
    for spec in entries:
        if not set(spec) <= allowed or not {'name', 'label', 'endpoint'} <= set(spec):
            raise ConnectionDenied()
        profiles.append(GCSProfile(
            name=spec['name'],
            label=spec['label'],
            endpoint=spec['endpoint'],
            token_uri=spec.get('token_uri', DEFAULT_TOKEN_URI),
        ))
    return _check_unique_profiles(profiles)


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b'=').decode('ascii')


def _mint_jwt(client_email: str, private_key_pem: str, token_uri: str) -> str:
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding

    now = int(time.time())
    header = _b64url(json.dumps({'alg': 'RS256', 'typ': 'JWT'}, separators=(',', ':')).encode('utf-8'))
    claims = _b64url(json.dumps({
        'iss': client_email,
        'scope': GCS_READONLY_SCOPE,
        'aud': token_uri,
        'iat': now,
        'exp': now + 3600,
    }, separators=(',', ':')).encode('utf-8'))
    signing_input = f'{header}.{claims}'.encode('ascii')
    try:
        key = serialization.load_pem_private_key(private_key_pem.encode('utf-8'), password=None)
        signature = key.sign(signing_input, padding.PKCS1v15(), hashes.SHA256())
    except Exception:  # cleanup: ignore[blind-except] Never expose private key material.
        raise ConnectionDenied() from None
    return f'{header}.{claims}.{_b64url(signature)}'


def _parse_rfc3339(value: str | None) -> float | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return _timestamp(datetime.fromisoformat(value.replace('Z', '+00:00')))
    except ValueError:
        return None


def _item_to_entry(item: Mapping) -> ObjectEntry:
    name = item.get('name')
    raw_size = item.get('size')
    if not isinstance(name, str) or not name:
        raise DocumentError('unavailable', 'GCS returned invalid object metadata.')
    try:
        size = int(raw_size)
    except (ValueError, TypeError):
        raise DocumentError('unavailable', 'GCS returned an invalid object size.') from None
    if size < 0:
        raise DocumentError('unavailable', 'GCS returned a negative object size.')
    etag = item.get('etag')
    if etag is not None and (not isinstance(etag, str) or not etag.strip()):
        etag = None
    generation = item.get('generation')
    version = str(generation).strip() if generation is not None and str(generation).strip() else None
    content_type = item.get('contentType', '')
    return ObjectEntry(
        key=name,
        size=size,
        etag=etag,
        version=version,
        last_modified=_parse_rfc3339(item.get('updated')),
        content_type=content_type if isinstance(content_type, str) else '',
        content_hash=None,
    )


def _gcs_error(
    status: int, headers: Mapping[str, str], body: bytes = b'', *,
    for_list: bool = False, for_estimate: bool = False, for_item: bool = False,
) -> Exception:
    reasons: set[str] = set()
    err_status = ''
    if body:
        try:
            payload = json.loads(body[:4096])
            err = payload.get('error') if isinstance(payload, dict) else None
            if isinstance(err, dict):
                err_status = str(err.get('status', '')).strip().upper()
                for detail in err.get('errors', ()) or ():
                    if isinstance(detail, dict) and isinstance(detail.get('reason'), str):
                        reasons.add(detail['reason'].strip().lower())
        except (ValueError, UnicodeDecodeError):
            pass
    if status == 401 or err_status == 'UNAUTHENTICATED' or reasons & _AUTH_REASONS:
        return ConnectionDenied()
    if status == 403:
        if for_item:
            return PermissionError('Document access denied.')
        return ConnectionDenied()
    if status == 412:
        return DocumentError('changed', 'Object changed during download.')
    if status == 404:
        if for_estimate:
            return DocumentError('missing', 'Bucket or prefix not found.')
        if for_list:
            return ConnectionDenied()
        return DocumentError('changed', 'Object changed during download.')
    if status in (301, 302, 303, 307, 308):
        return DocumentError('redirect', 'Object store redirect refused.')
    if status in (408, 429) or status >= 500:
        delay = headers.get('retry-after', '')
        return TransientError(int(delay) if delay.isdecimal() and len(delay) <= 6 else 0)
    return DocumentError('unavailable', 'Object store unavailable.')


class GCSJSONBackend:
    """Guarded GCS JSON API v1 adapter with generation validators and continuation tokens."""

    supports_offset = False

    def __init__(
        self, endpoint: str, project: str, bucket: str, credential: tuple[str, str | dict[str, str]], *,
        token_uri: str = DEFAULT_TOKEN_URI, timeout: float = 30.0, max_bytes: int = 64 << 20,
        before_request: Callable[[], None] | None = None, allow_http: bool = False,
    ):
        parts = urlsplit(endpoint)
        if not parts.hostname or (parts.scheme != 'https' and not (allow_http and parts.scheme == 'http')):
            raise ConnectionDenied()
        tok_parts = urlsplit(token_uri)
        if not tok_parts.hostname or (tok_parts.scheme != 'https' and not (allow_http and tok_parts.scheme == 'http')):
            raise ConnectionDenied()
        self._endpoint = endpoint.rstrip('/')
        self._token_uri = token_uri
        self._project = validate_gcp_project(project)
        self._bucket = validate_gcs_bucket(bucket)
        self._cred_kind, self._cred_value = credential
        self._timeout = float(timeout)
        self._max_bytes = max_bytes
        self._before_request = before_request
        self._allow_http = allow_http
        self._cached_token: tuple[str, float] | None = None

    def _charge(self) -> None:
        if self._before_request is not None:
            self._before_request()

    async def _bearer_token(self) -> str:
        if self._cred_kind == 'access_token':
            return str(self._cred_value)
        if self._cached_token is not None and time.monotonic() < self._cached_token[1]:
            return self._cached_token[0]
        self._charge()
        info = self._cred_value
        assert isinstance(info, dict)
        assertion = _mint_jwt(info['client_email'], info['private_key'], self._token_uri)
        form = urlencode({
            'grant_type': 'urn:ietf:params:oauth:grant-type:jwt-bearer',
            'assertion': assertion,
        }).encode('ascii')
        try:
            async with _silent_http(
                'POST', self._token_uri,
                headers={'Content-Type': 'application/x-www-form-urlencoded'},
                body=form, timeout=self._timeout, allow_http=self._allow_http,
            ) as (status, _, body_iter):
                body = await _read_bounded(body_iter, 65_536)
        except TransientError:
            raise
        except Exception:  # cleanup: ignore[blind-except] Never leak JWT or key details.
            raise ConnectionDenied() from None
        if status != 200:
            if status in (408, 429) or status >= 500:
                raise TransientError()
            raise ConnectionDenied()
        try:
            payload = json.loads(body)
            token = payload['access_token']
            expires_in = float(payload.get('expires_in', 3600))
        except (ValueError, KeyError, TypeError, UnicodeDecodeError):
            raise ConnectionDenied() from None
        if not isinstance(token, str) or not _TOKEN_RE.fullmatch(token):
            raise ConnectionDenied()
        self._cached_token = (token, time.monotonic() + max(0.0, expires_in - 60.0))
        return token

    async def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        token = await self._bearer_token()
        return {'Authorization': f'Bearer {token}', **(extra or {})}

    async def list_page_token(
        self, prefix: str, *, token: str | None = None, limit: int = 1000, for_estimate: bool = False,
    ) -> tuple[Sequence[ObjectEntry], str | None]:
        headers = await self._headers()
        self._charge()
        query = [('maxResults', str(min(limit, 1000)))]
        if prefix:
            query.append(('prefix', prefix))
        if token is not None:
            query.append(('pageToken', token))
        url = f'{self._endpoint}/storage/v1/b/{self._bucket}/o?{urlencode(query, quote_via=quote)}'
        async with _silent_http('GET', url, headers=headers, timeout=self._timeout, allow_http=self._allow_http) as (
            status, resp_headers, body_iter,
        ):
            body = await _read_bounded(body_iter, 16 << 20)
        if status != 200:
            raise _gcs_error(status, resp_headers, body, for_list=True, for_estimate=for_estimate)
        try:
            payload = json.loads(body)
            raw_items = payload.get('items', []) if isinstance(payload, dict) else None
        except (ValueError, UnicodeDecodeError):
            raw_items = None
        if not isinstance(raw_items, list):
            raise DocumentError('unavailable', 'GCS returned an invalid listing.')
        entries = tuple(_item_to_entry(item) for item in raw_items if isinstance(item, Mapping))
        if len(entries) != len(raw_items):
            raise DocumentError('unavailable', 'GCS returned invalid object metadata.')
        next_token = payload.get('nextPageToken')
        if next_token is not None and (not isinstance(next_token, str) or not next_token.strip()):
            next_token = None
        return entries, next_token

    async def head(self, key: str) -> ObjectEntry:
        headers = await self._headers()
        self._charge()
        url = f'{self._endpoint}/storage/v1/b/{self._bucket}/o/{quote(key, safe="")}'
        async with _silent_http('GET', url, headers=headers, timeout=self._timeout, allow_http=self._allow_http) as (
            status, resp_headers, body_iter,
        ):
            body = await _read_bounded(body_iter, 1 << 20)
        if status != 200:
            raise _gcs_error(status, resp_headers, body, for_item=True)
        try:
            payload = json.loads(body)
        except (ValueError, UnicodeDecodeError):
            raise DocumentError('unavailable', 'GCS returned invalid object metadata.') from None
        if not isinstance(payload, Mapping):
            raise DocumentError('unavailable', 'GCS returned invalid object metadata.')
        return _item_to_entry(payload)

    async def get(
        self, key: str, *, if_match: str | None = None, version: str | None = None,
        byte_range: tuple[int, int] | None = None,
    ) -> tuple[ObjectEntry, AsyncIterator[bytes]]:
        extra: dict[str, str] = {}
        if if_match:
            extra['If-Match'] = if_match
        if byte_range is not None:
            extra['Range'] = f'bytes={byte_range[0]}-{byte_range[1] - 1}'
        headers = await self._headers(extra)
        self._charge()
        query = [('alt', 'media')]
        if version:
            query.append(('generation', version))
            query.append(('ifGenerationMatch', version))
        url = (
            f'{self._endpoint}/storage/v1/b/{self._bucket}/o/{quote(key, safe="")}'
            f'?{urlencode(query, quote_via=quote)}'
        )
        stream_cm = _silent_http('GET', url, headers=headers, timeout=self._timeout, allow_http=self._allow_http)
        status, resp_headers, body_iter = await stream_cm.__aenter__()

        expected_status = 206 if byte_range is not None else 200
        if status != expected_status:
            try:
                body = await _read_bounded(body_iter, 65_536)
            except Exception:
                body = b''
            finally:
                await stream_cm.__aexit__(None, None, None)
            if status == 200 and byte_range is not None:
                raise DocumentError('changed', 'Server ignored byte range request.')
            raise _gcs_error(status, resp_headers, body, for_item=True)

        if byte_range is not None:
            match = _CONTENT_RANGE_RE.fullmatch(resp_headers.get('content-range', ''))
            if not match or int(match.group(1)) != byte_range[0] or int(match.group(2)) != byte_range[1] - 1:
                await stream_cm.__aexit__(None, None, None)
                raise DocumentError('changed', 'GCS returned an unexpected byte range.')
            total_size = int(match.group(3))
        else:
            raw_len = resp_headers.get('content-length', '')
            if not raw_len.isdecimal():
                await stream_cm.__aexit__(None, None, None)
                raise DocumentError('unavailable', 'GCS returned an invalid content length.')
            total_size = int(raw_len)

        resp_gen = resp_headers.get('x-goog-generation', '').strip() or None
        resp_etag = resp_headers.get('etag', '').strip() or None
        entry = ObjectEntry(
            key=key,
            size=total_size,
            etag=resp_etag,
            version=resp_gen,
            last_modified=_parse_rfc3339(resp_headers.get('last-modified')),
            content_type=resp_headers.get('content-type', ''),
            content_hash=None,
        )

        async def _chunks() -> AsyncIterator[bytes]:
            try:
                async for chunk in body_iter:
                    yield chunk
            finally:
                await stream_cm.__aexit__(None, None, None)

        return entry, _chunks()


def gcs_egress(profile: GCSProfile) -> Callable[..., Callable[[str, str], GCSJSONBackend]]:
    """Build an OutboundPolicy sdk_egress factory bound strictly to one GCSProfile."""
    _require_obstore()
    parsed = urlsplit(profile.endpoint)
    if not parsed.hostname:
        raise ConnectionDenied()

    def open_sdk(credentials: Mapping[str, str], *, timeout: float, max_bytes: int, before_request: Callable[[], None]):
        cred = validate_gcs_credentials(credentials, allowed_token_uri=profile.token_uri)

        def open_target(project: str, bucket: str) -> GCSJSONBackend:
            return GCSJSONBackend(
                profile.endpoint, project, bucket, cred, token_uri=profile.token_uri,
                timeout=timeout, max_bytes=max_bytes, before_request=before_request, allow_http=False,
            )

        return open_target

    return open_sdk


class GCSConnector(ObjectStoreConnector):
    """Google Cloud Storage prefix StorageConnector/RangeConnector."""

    @classmethod
    def validate_location(cls, location: Mapping[str, str]) -> None:
        validate_gcp_project(location.get('project', ''))
        validate_gcs_bucket(location.get('bucket', ''))
        normalize_prefix(location.get('prefix', ''))
        parse_filters(location.get('filters', ''))

    @classmethod
    def validate_credentials(cls, credentials: Mapping[str, str]) -> None:
        validate_gcs_credentials(credentials)

    def _init_target(self, location: Mapping[str, str]) -> None:
        self._project = validate_gcp_project(location['project'])
        self._bucket = validate_gcs_bucket(location['bucket'])

    def _open_target(self, client):
        return client(self._project, self._bucket) if callable(client) else client
