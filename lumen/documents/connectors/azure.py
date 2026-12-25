"""Azure Blob Storage and ADLS Gen2 (hierarchical namespace) connectors.

Azure Blob reuses obstore's AzureStore over explicit credentials and approved
HTTPS profiles. ADLS Gen2 uses a guarded DFS REST adapter to preserve directory
markers, continuation tokens, strict path boundaries and per-file ACL denials.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import re

from collections.abc import (
    AsyncIterator, Callable, Mapping, Sequence,
)
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime, parsedate_to_datetime
from urllib.parse import (
    parse_qsl, quote, urlencode, urlsplit,
)

from ..jobs import TransientError
from ..models import DocumentError
from .base import ConnectionDenied
from .object_store import (
    _PROFILE_NAME_RE, ObjectEntry, ObjectStoreConnector, ObstoreBackend,
    _check_unique_profiles, _load_profile_specs, _read_bounded,
    _require_obstore, _silent_http, _timestamp, normalize_prefix,
    parse_filters,
)
from .transport import _origins

_ACCOUNT_RE = re.compile(r'^[a-z0-9]{3,24}$')
_CONTAINER_RE = re.compile(r'^[a-z0-9][a-z0-9-]{1,61}[a-z0-9]$')
_AZURE_CORE_HOST_RE = re.compile(r'^([a-z0-9]{3,24})\.(?:blob|dfs)\.core\.')
_TOKEN_RE = re.compile(r'^[!-~]{1,8192}$')
_CREDENTIAL_KEYS = frozenset(('bearer_token', 'sas_token', 'account_key'))
_API_VERSION = '2023-11-03'
_AUTH_ERROR_CODES = frozenset((
    'authenticationfailed', 'invalidauthenticationinfo', 'authorizationfailure',
    'authorizationsourceipmismatch', 'authorizationprotocolmismatch',
    'authorizationservicemismatch', 'authorizationresourcetypemismatch',
    'accountisdisabled', 'insufficientaccountpermissions',
))
_CONTENT_RANGE_RE = re.compile(r'^bytes (\d+)-(\d+)/(\d+)$')


def validate_azure_account(account: str) -> str:
    if not isinstance(account, str) or not _ACCOUNT_RE.fullmatch(account):
        raise ConnectionDenied()
    return account


def validate_azure_container(container: str) -> str:
    if not isinstance(container, str) or not _CONTAINER_RE.fullmatch(container) or '--' in container:
        raise ConnectionDenied()
    return container


def validate_sas_token(token: str) -> str:
    if not isinstance(token, str):
        raise ConnectionDenied()
    cleaned = token.strip()
    if cleaned.startswith('?'):
        cleaned = cleaned[1:]
    if (not cleaned or len(cleaned) > 2048 or not cleaned.isascii() or not cleaned.isprintable() or
            any(marker in cleaned for marker in ('://', '#', '?', ' ', '\t', '\r', '\n'))):
        raise ConnectionDenied()
    try:
        pairs = parse_qsl(cleaned, keep_blank_values=False, strict_parsing=True)
    except ValueError:
        raise ConnectionDenied() from None
    if not pairs or not any(key == 'sig' and val for key, val in pairs):
        raise ConnectionDenied()
    return cleaned


def validate_azure_credentials(credentials: Mapping[str, str]) -> tuple[str, str]:
    if not isinstance(credentials, Mapping) or len(credentials) != 1:
        raise ConnectionDenied()
    (kind, value), = credentials.items()
    if kind not in _CREDENTIAL_KEYS or not isinstance(value, str) or not value.strip():
        raise ConnectionDenied()
    cleaned = value.strip()
    if kind == 'sas_token':
        return kind, validate_sas_token(cleaned)
    if kind == 'account_key':
        if len(cleaned) > 512 or not cleaned.isascii():
            raise ConnectionDenied()
        try:
            decoded = base64.b64decode(cleaned, validate=True)
        except (binascii.Error, ValueError):
            raise ConnectionDenied() from None
        if len(decoded) < 16:
            raise ConnectionDenied()
        return kind, cleaned
    if not _TOKEN_RE.fullmatch(cleaned):
        raise ConnectionDenied()
    return kind, cleaned


@dataclass(frozen=True, slots=True)
class AzureProfile:
    """Operator-approved Azure Blob or ADLS Gen2 HTTPS endpoint profile."""

    name: str
    label: str
    endpoint: str
    namespace: str = 'blob'

    def __post_init__(self):
        if not isinstance(self.name, str) or not _PROFILE_NAME_RE.fullmatch(self.name):
            raise ConnectionDenied()
        if (not isinstance(self.label, str) or not self.label.strip() or len(self.label) > 128 or
                any(not c.isprintable() for c in self.label)):
            raise ConnectionDenied()
        if self.namespace not in ('blob', 'adls'):
            raise ConnectionDenied()
        _origins([self.endpoint], 'https')


def load_azure_profiles(raw: str | None = None) -> tuple[AzureProfile, ...]:
    """Parse operator-approved Azure Blob / ADLS Gen2 profiles from JSON."""
    entries = _load_profile_specs(raw, 'LUMEN_DOCUMENT_AZURE_PROFILES')
    allowed = {'name', 'label', 'endpoint', 'namespace'}
    profiles: list[AzureProfile] = []
    for spec in entries:
        if not set(spec) <= allowed or not {'name', 'label', 'endpoint'} <= set(spec):
            raise ConnectionDenied()
        profiles.append(AzureProfile(
            name=spec['name'],
            label=spec['label'],
            endpoint=spec['endpoint'],
            namespace=spec.get('namespace', 'blob'),
        ))
    return _check_unique_profiles(profiles)


def _check_account_host(host: str, account: str) -> None:
    match = _AZURE_CORE_HOST_RE.match(host.lower())
    if match and match.group(1) != account:
        raise ConnectionDenied()


def _normalize_etag(etag: str | None) -> str | None:
    if not isinstance(etag, str) or not etag.strip():
        return None
    cleaned = etag.strip()
    if cleaned.startswith(('W/"', '"')) and cleaned.endswith('"'):
        return cleaned
    return f'"{cleaned.strip(chr(34))}"'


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


def _normalize_adls_path(path: str) -> str:
    if not isinstance(path, str):
        raise DocumentError('incomplete', 'ADLS returned an invalid path.')
    cleaned = path[1:] if path.startswith('/') else path
    if (not cleaned or any(ord(c) < 32 or ord(c) == 127 for c in cleaned) or
            any(marker in cleaned for marker in ('\\', '?', '#', '://', '//'))):
        raise DocumentError('incomplete', 'ADLS returned an invalid path.')
    if any(part in ('', '.', '..') for part in cleaned.rstrip('/').split('/')):
        raise DocumentError('incomplete', 'ADLS returned an invalid path.')
    return cleaned


def _shared_key_header(
    method: str, account: str, key_b64: str, path: str, query_params: list[tuple[str, str]],
    headers: dict[str, str],
) -> str:
    content_length = headers.get('Content-Length', '')
    if content_length == '0':
        content_length = ''
    ms_headers = '\n'.join(
        f'{k.lower()}:{v.strip()}'
        for k, v in sorted(headers.items(), key=lambda item: item[0].lower())
        if k.lower().startswith('x-ms-')
    )
    grouped: dict[str, list[str]] = {}
    for k, v in query_params:
        grouped.setdefault(k.lower(), []).append(v)
    canon_query = ''.join(f'\n{k}:{",".join(sorted(vs))}' for k, vs in sorted(grouped.items()))
    canon_resource = f'/{account}{path}{canon_query}'
    string_to_sign = '\n'.join((
        method.upper(), '', '', content_length, '', headers.get('Content-Type', ''),
        '', '', '', headers.get('If-Match', ''), '', headers.get('Range', ''),
        ms_headers, canon_resource,
    ))
    digest = hmac.new(base64.b64decode(key_b64), string_to_sign.encode('utf-8'), hashlib.sha256).digest()
    return f'SharedKey {account}:{base64.b64encode(digest).decode("ascii")}'


def _adls_error(
    status: int, headers: Mapping[str, str], body: bytes = b'', *,
    for_list: bool = False, for_estimate: bool = False, for_item: bool = False,
) -> Exception:
    code = headers.get('x-ms-error-code', '').strip().lower()
    if not code and body:
        try:
            payload = json.loads(body[:4096])
            if isinstance(payload, dict) and isinstance(payload.get('error'), dict):
                code = str(payload['error'].get('code', '')).strip().lower()
        except (ValueError, UnicodeDecodeError):
            pass
    if status == 401 or code in _AUTH_ERROR_CODES:
        return ConnectionDenied()
    if status == 403:
        if for_item:
            return PermissionError('Document access denied.')
        return ConnectionDenied()
    if status == 412 or code in ('conditionnotmet', 'preconditionfailed'):
        return DocumentError('changed', 'Object changed during download.')
    if status == 404:
        if for_estimate:
            return DocumentError('missing', 'Container or directory not found.')
        if for_list:
            return ConnectionDenied()
        return DocumentError('changed', 'Object changed during download.')
    if status in (301, 302, 303, 307, 308):
        return DocumentError('redirect', 'Object store redirect refused.')
    if status in (408, 429) or status >= 500:
        delay = headers.get('retry-after', '')
        return TransientError(int(delay) if delay.isdecimal() and len(delay) <= 6 else 0)
    return DocumentError('unavailable', 'Object store unavailable.')


class ADLSBackend:
    """Guarded ADLS Gen2 DFS REST API adapter with hierarchical namespace handling."""

    supports_offset = False

    def __init__(
        self, endpoint: str, account: str, filesystem: str, credential: tuple[str, str], *,
        timeout: float = 30.0, max_bytes: int = 64 << 20, before_request: Callable[[], None] | None = None,
        allow_http: bool = False,
    ):
        parts = urlsplit(endpoint)
        if not parts.hostname or (parts.scheme != 'https' and not (allow_http and parts.scheme == 'http')):
            raise ConnectionDenied()
        self._endpoint = endpoint.rstrip('/')
        self._account = validate_azure_account(account)
        self._filesystem = validate_azure_container(filesystem)
        self._cred_kind, self._cred_value = credential
        self._timeout = float(timeout)
        self._max_bytes = max_bytes
        self._before_request = before_request
        self._allow_http = allow_http

    def _charge(self) -> None:
        if self._before_request is not None:
            self._before_request()

    def _build_request(
        self, method: str, path: str, query: list[tuple[str, str]], extra_headers: dict[str, str] | None = None,
    ) -> tuple[str, dict[str, str]]:
        headers = {
            'x-ms-date': format_datetime(datetime.now(UTC), usegmt=True),
            'x-ms-version': _API_VERSION,
            **(extra_headers or {}),
        }
        encoded = urlencode(query, quote_via=lambda s, *_: quote(s, safe=''))
        if self._cred_kind == 'bearer_token':
            headers['Authorization'] = f'Bearer {self._cred_value}'
        elif self._cred_kind == 'sas_token':
            # Keep validated percent-encoding intact so base64 signatures stay untouched.
            encoded = f'{encoded}&{self._cred_value}' if encoded else self._cred_value
        elif self._cred_kind == 'account_key':
            headers['Authorization'] = _shared_key_header(
                method, self._account, self._cred_value, path, query, headers,
            )
        url = f'{self._endpoint}{path}' + (f'?{encoded}' if encoded else '')
        return url, headers

    async def list_page_token(
        self, prefix: str, *, token: str | None = None, limit: int = 1000, for_estimate: bool = False,
    ) -> tuple[Sequence[ObjectEntry], str | None]:
        self._charge()
        path = f'/{self._filesystem}'
        query = [('resource', 'filesystem'), ('recursive', 'true'), ('maxResults', str(min(limit, 1000)))]
        directory = prefix.rstrip('/')
        if directory:
            query.append(('directory', directory))
        if token is not None:
            query.append(('continuation', token))
        url, headers = self._build_request('GET', path, query)
        async with _silent_http('GET', url, headers=headers, timeout=self._timeout, allow_http=self._allow_http) as (
            status, resp_headers, body_iter,
        ):
            body = await _read_bounded(body_iter, 16 << 20)
        if status != 200:
            raise _adls_error(status, resp_headers, body, for_list=True, for_estimate=for_estimate)
        try:
            payload = json.loads(body)
            raw_paths = payload.get('paths', []) if isinstance(payload, dict) else None
        except (ValueError, UnicodeDecodeError):
            raw_paths = None
        if not isinstance(raw_paths, list):
            raise DocumentError('unavailable', 'ADLS returned an invalid listing.')
        entries: list[ObjectEntry] = []
        for item in raw_paths:
            if not isinstance(item, dict) or not isinstance(item.get('name'), str):
                raise DocumentError('unavailable', 'ADLS returned invalid path metadata.')
            key = _normalize_adls_path(item['name'])
            is_dir = item.get('isDirectory') in (True, 'true', 'True')
            raw_size = item.get('contentLength', 0)
            try:
                size = int(raw_size)
            except (ValueError, TypeError):
                raise DocumentError('unavailable', 'ADLS returned an invalid file size.') from None
            if size < 0:
                raise DocumentError('unavailable', 'ADLS returned a negative file size.')
            version = item.get('versionId')
            if version is not None and (not isinstance(version, str) or not version.strip()):
                version = None
            entries.append(ObjectEntry(
                key=key,
                size=0 if is_dir else size,
                etag=_normalize_etag(item.get('etag')),
                version=version,
                last_modified=_parse_time(item.get('lastModified')),
                content_type=item.get('contentType', '') if isinstance(item.get('contentType'), str) else '',
                content_hash=None,
                is_directory=is_dir,
            ))
        next_token = resp_headers.get('x-ms-continuation', '').strip() or None
        return tuple(entries), next_token

    async def head(self, key: str) -> ObjectEntry:
        self._charge()
        checked = _normalize_adls_path(key)
        path = f'/{self._filesystem}/{quote(checked, safe="/")}'
        url, headers = self._build_request('HEAD', path, [])
        async with _silent_http('HEAD', url, headers=headers, timeout=self._timeout, allow_http=self._allow_http) as (
            status, resp_headers, _,
        ):
            pass
        if status != 200:
            raise _adls_error(status, resp_headers, for_item=True)
        if resp_headers.get('x-ms-resource-type', '').lower() == 'directory':
            raise DocumentError('changed', 'Path is a directory.')
        raw_len = resp_headers.get('content-length', '')
        if not raw_len.isdecimal():
            raise DocumentError('unavailable', 'ADLS returned an invalid content length.')
        version = resp_headers.get('x-ms-version-id', '').strip() or None
        return ObjectEntry(
            key=checked,
            size=int(raw_len),
            etag=_normalize_etag(resp_headers.get('etag')),
            version=version,
            last_modified=_parse_time(resp_headers.get('last-modified')),
            content_type=resp_headers.get('content-type', ''),
            content_hash=None,
        )

    async def get(
        self, key: str, *, if_match: str | None = None, version: str | None = None,
        byte_range: tuple[int, int] | None = None,
    ) -> tuple[ObjectEntry, AsyncIterator[bytes]]:
        self._charge()
        checked = _normalize_adls_path(key)
        path = f'/{self._filesystem}/{quote(checked, safe="/")}'
        query = [('versionid', version)] if version else []
        extra: dict[str, str] = {}
        if if_match:
            extra['If-Match'] = if_match
        if byte_range is not None:
            extra['Range'] = f'bytes={byte_range[0]}-{byte_range[1] - 1}'
        url, headers = self._build_request('GET', path, query, extra)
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
            raise _adls_error(status, resp_headers, body, for_item=True)

        if resp_headers.get('x-ms-resource-type', '').lower() == 'directory':
            await stream_cm.__aexit__(None, None, None)
            raise DocumentError('changed', 'Path is a directory.')

        if byte_range is not None:
            match = _CONTENT_RANGE_RE.fullmatch(resp_headers.get('content-range', ''))
            if not match or int(match.group(1)) != byte_range[0] or int(match.group(2)) != byte_range[1] - 1:
                await stream_cm.__aexit__(None, None, None)
                raise DocumentError('changed', 'ADLS returned an unexpected byte range.')
            total_size = int(match.group(3))
        else:
            raw_len = resp_headers.get('content-length', '')
            if not raw_len.isdecimal():
                await stream_cm.__aexit__(None, None, None)
                raise DocumentError('unavailable', 'ADLS returned an invalid content length.')
            total_size = int(raw_len)

        resp_version = resp_headers.get('x-ms-version-id', '').strip() or None
        entry = ObjectEntry(
            key=checked,
            size=total_size,
            etag=_normalize_etag(resp_headers.get('etag')),
            version=resp_version,
            last_modified=_parse_time(resp_headers.get('last-modified')),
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


def azure_egress(profile: AzureProfile) -> Callable[..., Callable[[str, str], ObstoreBackend | ADLSBackend]]:
    """Build an OutboundPolicy sdk_egress factory bound strictly to one AzureProfile."""
    obstore = _require_obstore()
    parsed = urlsplit(profile.endpoint)
    host = parsed.hostname
    if not host:
        raise ConnectionDenied()

    def open_sdk(credentials: Mapping[str, str], *, timeout: float, max_bytes: int, before_request: Callable[[], None]):
        cred_kind, cred_value = validate_azure_credentials(credentials)

        def open_target(account: str, container: str):
            checked_account = validate_azure_account(account)
            checked_container = validate_azure_container(container)
            _check_account_host(host, checked_account)
            if profile.namespace == 'adls':
                return ADLSBackend(
                    profile.endpoint, checked_account, checked_container, (cred_kind, cred_value),
                    timeout=timeout, max_bytes=max_bytes, before_request=before_request, allow_http=False,
                )

            def credential_provider():
                if cred_kind == 'bearer_token':
                    return {'token': cred_value, 'expires_at': None}
                if cred_kind == 'sas_token':
                    return {'sas_token': cred_value, 'expires_at': None}
                return {'access_key': cred_value, 'expires_at': None}

            client_options = {
                'allow_http': False,
                'timeout': timedelta(seconds=float(timeout)),
                'connect_timeout': timedelta(seconds=min(float(timeout), 10.0)),
                'proxy_url': 'http://127.0.0.1:1',
                'proxy_excludes': host,
            }
            store = obstore.store.AzureStore(
                checked_container,
                account_name=checked_account,
                endpoint=profile.endpoint,
                use_emulator=False,
                use_azure_cli=False,
                skip_signature=False,
                credential_provider=credential_provider,
                client_options=client_options,
                retry_config={'max_retries': 0},
            )
            return ObstoreBackend(store, before_request=before_request, allow_item_denial=True)

        return open_target

    return open_sdk


class AzureConnector(ObjectStoreConnector):
    """Azure Blob container and ADLS Gen2 directory StorageConnector/RangeConnector."""

    @classmethod
    def validate_location(cls, location: Mapping[str, str]) -> None:
        validate_azure_account(location.get('account', ''))
        validate_azure_container(location.get('container', ''))
        normalize_prefix(location.get('prefix', ''))
        parse_filters(location.get('filters', ''))

    @classmethod
    def validate_credentials(cls, credentials: Mapping[str, str]) -> None:
        validate_azure_credentials(credentials)

    def _init_target(self, location: Mapping[str, str]) -> None:
        self._account = validate_azure_account(location['account'])
        self._container = validate_azure_container(location['container'])

    def _open_target(self, client):
        return client(self._account, self._container) if callable(client) else client
