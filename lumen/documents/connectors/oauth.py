"""Delegated OAuth 2.0 + PKCE helpers for operator-configured Google and Microsoft apps.

Never log authorization codes, PKCE verifiers, client secrets, tokens or raw
provider responses. Never import UI, FlowDash or agent modules here.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import math
import re
import secrets
import time

from collections.abc import (
    AsyncGenerator, AsyncIterator, Callable, Mapping,
)
from contextlib import aclosing
from dataclasses import asdict, dataclass, replace
from urllib.parse import urlencode, urlsplit

from ..jobs import TransientError
from ..models import DocumentError
from .base import (
    ConnectionDenied, Listing, RemoteItem, StorageConnector,
)
from .transport import OutboundPolicy, _origin, _url

GOOGLE, MICROSOFT = 'google', 'microsoft'
PROVIDERS = (GOOGLE, MICROSOFT)
MODE_RECURSIVE, MODE_PICKER = 'recursive', 'picker'
MODES = (MODE_RECURSIVE, MODE_PICKER)
STATE_TTL, MAX_STATE_TTL, REFRESH_SKEW = 300, 900, 60

GOOGLE_READONLY_SCOPE = 'https://www.googleapis.com/auth/drive.readonly'
GOOGLE_PICKER_SCOPE = 'https://www.googleapis.com/auth/drive.file'
_GOOGLE_IDENTITY = frozenset({
    'openid', 'email', 'profile',
    'https://www.googleapis.com/auth/userinfo.email', 'https://www.googleapis.com/auth/userinfo.profile',
})
MICROSOFT_READONLY_SCOPE, MICROSOFT_SHAREPOINT_SCOPE = 'Files.Read', 'Sites.Read.All'
MICROSOFT_PICKER_SCOPE = 'Files.SelectedOperations.Selected'
_MICROSOFT_CONSUMER_TENANT = '9188040d-6c67-4c5b-b112-36a304b66dad'
_MICROSOFT_IDENTITY = frozenset({'openid', 'profile', 'email', 'offline_access', 'User.Read'})
_MICROSOFT_SCOPES = {
    'openid': 'openid', 'profile': 'profile', 'email': 'email', 'offline_access': 'offline_access',
    'user.read': 'User.Read', 'files.read': MICROSOFT_READONLY_SCOPE,
    'sites.read.all': MICROSOFT_SHAREPOINT_SCOPE, 'files.selectedoperations.selected': MICROSOFT_PICKER_SCOPE,
}
_TENANT_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9.-]{0,127}$')
_UUID_RE = re.compile(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$', re.IGNORECASE)
_TOKEN_RE = re.compile(r'^[!-~]{1,8192}$')
_ITEM_ID_RE = re.compile(r'^[A-Za-z0-9._!:@/-]{1,512}$')
REVOKED_ERRORS = frozenset({'invalid_grant', 'unauthorized_client', 'invalid_client', 'access_denied'})
_SENSITIVE_QUERY = re.compile(
    r'([?&](?:code|state|code_verifier|access_token|refresh_token|id_token|client_secret|nonce)=)[^&\s"\']+', re.IGNORECASE,
)
_BEARER_HEADER = re.compile(r'(Bearer\s+)[A-Za-z0-9._~+/=-]+', re.IGNORECASE)
_TORNADO_LOGGERS = ('tornado.access', 'tornado.application', 'tornado.general')


def scrub_oauth_text(text: str) -> str:
    return _BEARER_HEADER.sub(r'\1***', _SENSITIVE_QUERY.sub(r'\1***', text))


def install_oauth_log_filter() -> None:
    """Attach OAuthLogFilter idempotently to Tornado loggers so query secrets never leak."""
    for name in _TORNADO_LOGGERS:
        logger = logging.getLogger(name)
        if not any(isinstance(flt, OAuthLogFilter) for flt in logger.filters):
            logger.addFilter(OAuthLogFilter())


def _origin_str(url: str) -> str:
    parsed = _url(url)
    if parsed.scheme != 'https':
        raise ConnectionDenied()
    scheme, host, port = _origin(parsed)
    return f'{scheme}://{host}' if port == 443 else f'{scheme}://{host}:{port}'


def _valid_microsoft_tenant(value: object, *, allow_organizations: bool) -> bool:
    if not isinstance(value, str):
        return False
    lower = value.lower()
    if allow_organizations and lower == 'organizations':
        return True
    return bool(_UUID_RE.fullmatch(value)) and lower != _MICROSOFT_CONSUMER_TENANT


def validate_callback_origin(origin: str, *, allow_loopback_http: bool = False) -> str:
    if (not isinstance(origin, str) or not origin or len(origin) > 512 or not origin.isascii() or
            not origin.isprintable() or any(c in origin for c in (' ', '\\', '#', '?', '@'))):
        raise ConnectionDenied()
    try:
        parts = urlsplit(origin)
        port = parts.port
    except ValueError:
        raise ConnectionDenied() from None
    if parts.path not in ('', '/') or parts.query or parts.fragment or not parts.hostname or port == 0:
        raise ConnectionDenied()
    host = parts.hostname.lower()
    if parts.scheme == 'http':
        if not allow_loopback_http or host not in ('localhost', '127.0.0.1'):
            raise ConnectionDenied()
        return f'http://{host}' if (port or 80) == 80 else f'http://{host}:{port}'
    if parts.scheme != 'https':
        raise ConnectionDenied()
    if host in ('localhost', '127.0.0.1'):
        return f'https://{host}' if (port or 443) == 443 else f'https://{host}:{port}'
    return _origin_str(origin)


def pkce_pair() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode('ascii')).digest()).rstrip(b'=').decode('ascii')
    return verifier, challenge


def google_oauth_config(
    client_id: str, client_secret: str | None = None, *, mode: str = MODE_RECURSIVE, hosted_domain: str | None = None,
    authorize_url: str = 'https://accounts.google.com/o/oauth2/v2/auth',
    token_url: str = 'https://oauth2.googleapis.com/token',
    userinfo_url: str = 'https://openidconnect.googleapis.com/v1/userinfo',
    revoke_url: str | None = 'https://oauth2.googleapis.com/revoke',
    api_origin: str = 'https://www.googleapis.com', issuer: str | None = 'https://accounts.google.com',
    state_ttl: int = STATE_TTL,
) -> OAuthProviderConfig:
    return OAuthProviderConfig(
        GOOGLE, client_id, authorize_url, token_url, userinfo_url, api_origin,
        client_secret=client_secret, revoke_url=revoke_url, issuer=issuer,
        hosted_domain=hosted_domain, mode=mode, state_ttl=state_ttl,
    )


def microsoft_oauth_config(
    client_id: str, tenant: str, client_secret: str | None = None, *, mode: str = MODE_RECURSIVE,
    allow_sharepoint: bool = False, authorize_url: str | None = None, token_url: str | None = None,
    userinfo_url: str = 'https://graph.microsoft.com/oidc/userinfo', revoke_url: str | None = None,
    api_origin: str = 'https://graph.microsoft.com', issuer: str | None = None, state_ttl: int = STATE_TTL,
) -> OAuthProviderConfig:
    norm_tenant = tenant.lower() if isinstance(tenant, str) else tenant
    base = f'https://login.microsoftonline.com/{norm_tenant}/oauth2/v2.0'
    return OAuthProviderConfig(
        MICROSOFT, client_id, authorize_url or f'{base}/authorize', token_url or f'{base}/token',
        userinfo_url, api_origin, client_secret=client_secret, revoke_url=revoke_url,
        issuer=issuer or f'https://login.microsoftonline.com/{norm_tenant}/v2.0', tenant=norm_tenant,
        mode=mode, allow_sharepoint=allow_sharepoint, state_ttl=state_ttl,
    )


def build_authorize_url(
    config: OAuthProviderConfig, *, redirect_uri: str, state: str, code_challenge: str, nonce: str, mode: str | None = None,
) -> str:
    if mode is not None and config.mode == MODE_PICKER and mode != MODE_PICKER:
        raise ConnectionDenied()
    eff = config if mode is None or mode == config.mode else replace(config, mode=mode)
    params = {
        'client_id': eff.client_id, 'redirect_uri': redirect_uri, 'response_type': 'code',
        'scope': ' '.join(eff.requested_scopes), 'state': state,
        'code_challenge': code_challenge, 'code_challenge_method': 'S256', 'nonce': nonce,
    }
    if eff.provider == GOOGLE:
        params.update({'access_type': 'offline', 'prompt': 'consent', 'include_granted_scopes': 'false'})
        if eff.hosted_domain:
            params['hd'] = eff.hosted_domain
    else:
        params.update({'response_mode': 'query', 'prompt': 'select_account'})
    return f"{eff.authorize_url}{'&' if '?' in eff.authorize_url else '?'}{urlencode(params)}"


def derive_capabilities(config: OAuthProviderConfig, granted_scope: str | None, *, requested_mode: str | None = None) -> OAuthCapabilities:
    mode = requested_mode or config.mode
    if config.mode == MODE_PICKER and mode != MODE_PICKER:
        raise ConnectionDenied()
    eff = config if mode == config.mode else replace(config, mode=mode)
    raw = tuple(s for s in (granted_scope.split() if isinstance(granted_scope, str) else eff.requested_scopes) if s)
    if not raw:
        raise ConnectionDenied()
    if config.provider == GOOGLE:
        allowed = set(_GOOGLE_IDENTITY) | {GOOGLE_PICKER_SCOPE} | ({GOOGLE_READONLY_SCOPE} if mode == MODE_RECURSIVE else set())
        if not set(raw) <= allowed:
            raise ConnectionDenied()
        scopes = tuple(sorted(set(raw)))
        if mode == MODE_RECURSIVE and GOOGLE_READONLY_SCOPE in scopes:
            return OAuthCapabilities(GOOGLE, MODE_RECURSIVE, scopes, True, True, True, False, True)
        if GOOGLE_PICKER_SCOPE in scopes:
            return OAuthCapabilities(GOOGLE, MODE_PICKER, scopes, True, False, False, True, False)
        raise ConnectionDenied()
    norm = tuple(sorted({_MICROSOFT_SCOPES.get(s.lower().removeprefix('https://graph.microsoft.com/'), s) for s in raw}))
    rec = {MICROSOFT_READONLY_SCOPE} | ({MICROSOFT_SHAREPOINT_SCOPE} if config.allow_sharepoint else set())
    if not set(norm) <= (set(_MICROSOFT_IDENTITY) | {MICROSOFT_PICKER_SCOPE} | (rec if mode == MODE_RECURSIVE else set())):
        raise ConnectionDenied()
    if mode == MODE_RECURSIVE and set(norm) & rec:
        return OAuthCapabilities(MICROSOFT, MODE_RECURSIVE, norm, True, True, True, False, True)
    if MICROSOFT_PICKER_SCOPE in norm:
        return OAuthCapabilities(MICROSOFT, MODE_PICKER, norm, True, False, False, True, False)
    raise ConnectionDenied()


def verify_id_token(config: OAuthProviderConfig, id_token: str, *, expected_nonce: str, now: float) -> OAuthAccount:
    parts = id_token.split('.') if isinstance(id_token, str) else ()
    if len(parts) != 3 or not all(parts):
        raise ConnectionDenied()
    try:
        claims = json.loads(base64.urlsafe_b64decode(parts[1] + '=' * (-len(parts[1]) % 4)))
    except (ValueError, UnicodeDecodeError):
        raise ConnectionDenied() from None
    if not isinstance(claims, dict):
        raise ConnectionDenied()
    nonce, aud, azp, exp, sub, iss = (claims.get(k) for k in ('nonce', 'aud', 'azp', 'exp', 'sub', 'iss'))
    aud_ok = (
        hmac.compare_digest(aud, config.client_id) if isinstance(aud, str) else
        isinstance(aud, list) and all(isinstance(v, str) for v in aud) and
        any(hmac.compare_digest(v, config.client_id) for v in aud) and
        (len(aud) == 1 or (isinstance(azp, str) and hmac.compare_digest(azp, config.client_id)))
    )
    if (not isinstance(nonce, str) or not hmac.compare_digest(nonce, expected_nonce) or not aud_ok or
            (azp is not None and (not isinstance(azp, str) or not hmac.compare_digest(azp, config.client_id))) or
            type(exp) not in (int, float) or not math.isfinite(exp) or exp <= now - 60 or
            not isinstance(sub, str) or not sub.strip() or len(sub) > 512 or not isinstance(iss, str) or not iss.strip()):
        raise ConnectionDenied()
    if config.provider == GOOGLE:
        allowed_iss = ({config.issuer} if config.issuer else {'https://accounts.google.com', 'accounts.google.com'}) | (
            {'accounts.google.com'} if config.issuer == 'https://accounts.google.com' else set()
        )
        hd = claims.get('hd')
        if iss not in allowed_iss or (hd is not None and (not isinstance(hd, str) or not hd.strip())):
            raise ConnectionDenied()
        if config.hosted_domain and (not hd or not hmac.compare_digest(hd.lower(), config.hosted_domain.lower())):
            raise ConnectionDenied()
        return OAuthAccount(GOOGLE, config.client_id, sub, hd.lower() if hd else None)
    tid = claims.get('tid')
    if not _valid_microsoft_tenant(tid, allow_organizations=False):
        raise ConnectionDenied()
    tid_lower = tid.lower()
    if config.tenant.lower() != 'organizations' and not hmac.compare_digest(tid_lower, config.tenant.lower()):
        raise ConnectionDenied()
    if config.issuer:
        expected_iss = config.issuer.replace('/organizations/', f'/{tid_lower}/') if config.tenant.lower() == 'organizations' else config.issuer
        if not hmac.compare_digest(iss.rstrip('/').lower(), expected_iss.rstrip('/').lower()):
            raise ConnectionDenied()
    return OAuthAccount(MICROSOFT, config.client_id, sub, tid_lower)


def _parse_token_reply(status: int, body: bytes) -> dict:
    try:
        data = json.loads(body) if body else {}
    except (ValueError, UnicodeDecodeError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    if status != 200:
        err = data.get('error', '')
        raise OAuthRevoked() if status in (401, 403) or (isinstance(err, str) and err.lower() in REVOKED_ERRORS) else ConnectionDenied()
    tt, at, rt, exp = data.get('token_type', ''), data.get('access_token', ''), data.get('refresh_token'), data.get('expires_in', 3600)
    if (not isinstance(tt, str) or tt.lower() != 'bearer' or not isinstance(at, str) or not _TOKEN_RE.fullmatch(at) or
            (rt is not None and (not isinstance(rt, str) or not _TOKEN_RE.fullmatch(rt))) or
            type(exp) not in (int, float) or not math.isfinite(exp) or not 1 <= exp <= 86400 * 30):
        raise ConnectionDenied()
    return data


async def exchange_code(
    config: OAuthProviderConfig, policy: OutboundPolicy, *, code: str, code_verifier: str,
    redirect_uri: str, expected_nonce: str, requested_mode: str | None = None, clock: Callable[[], float] = time.time,
) -> OAuthTokens:
    form = {'grant_type': 'authorization_code', 'client_id': config.client_id, 'code': code,
            'redirect_uri': redirect_uri, 'code_verifier': code_verifier}
    if config.client_secret:
        form['client_secret'] = config.client_secret
    status, _, body = await policy.transport(config.token_url).post(
        config.token_url, urlencode(form).encode('ascii'), headers={'Accept': 'application/json'},
        max_bytes=128 * 1024, allow_error_status=True,
    )
    data = _parse_token_reply(status, body)
    now = clock()
    if not isinstance(data.get('id_token'), str):
        raise ConnectionDenied()
    account = verify_id_token(config, data['id_token'], expected_nonce=expected_nonce, now=now)
    caps = derive_capabilities(config, data.get('scope'), requested_mode=requested_mode)
    async with policy.transport(config.userinfo_url).open(
        'GET', config.userinfo_url, headers={'Authorization': f"Bearer {data['access_token']}", 'Accept': 'application/json'},
        max_bytes=64 * 1024,
    ) as resp:
        if resp.status != 200:
            raise ConnectionDenied()
        raw = b''.join([chunk async for chunk in resp.chunks()])
    try:
        info = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        raise ConnectionDenied() from None
    if (not isinstance(info, dict) or not isinstance(info.get('sub'), str) or
            not hmac.compare_digest(info['sub'], account.subject) or info.get('email_verified') is False):
        raise ConnectionDenied()
    if config.provider == GOOGLE and config.hosted_domain and info.get('hd') is not None:
        if not isinstance(info['hd'], str) or not hmac.compare_digest(info['hd'].lower(), config.hosted_domain.lower()):
            raise ConnectionDenied()
    if config.provider == MICROSOFT and info.get('tid') is not None:
        if not isinstance(info['tid'], str) or not hmac.compare_digest(info['tid'].lower(), account.tenant or ''):
            raise ConnectionDenied()
    return OAuthTokens(data['access_token'], now + float(data.get('expires_in', 3600)), data.get('refresh_token'), caps, account)


async def refresh_tokens(
    config: OAuthProviderConfig, policy: OutboundPolicy, *, refresh_token: str,
    current_capabilities: OAuthCapabilities, account: OAuthAccount, clock: Callable[[], float] = time.time,
) -> OAuthTokens:
    if not refresh_token or not _TOKEN_RE.fullmatch(refresh_token):
        raise OAuthRevoked()
    form = {'grant_type': 'refresh_token', 'client_id': config.client_id, 'refresh_token': refresh_token}
    if config.client_secret:
        form['client_secret'] = config.client_secret
    status, _, body = await policy.transport(config.token_url).post(
        config.token_url, urlencode(form).encode('ascii'), headers={'Accept': 'application/json'},
        max_bytes=128 * 1024, allow_error_status=True,
    )
    data = _parse_token_reply(status, body)
    caps = current_capabilities
    if 'scope' in data:
        try:
            updated = derive_capabilities(config, data.get('scope'), requested_mode=current_capabilities.mode)
        except ConnectionDenied:
            raise OAuthRevoked() from None
        caps = replace(updated, selected_items=current_capabilities.selected_items) if updated.picker_only and current_capabilities.selected_items else updated
    return OAuthTokens(data['access_token'], clock() + float(data.get('expires_in', 3600)), data.get('refresh_token') or refresh_token, caps, account)


async def revoke_token(config: OAuthProviderConfig, policy: OutboundPolicy, token: str | None) -> None:
    if not config.revoke_url or not token or not _TOKEN_RE.fullmatch(token):
        return
    try:
        await policy.transport(config.revoke_url).post(
            config.revoke_url, urlencode({'token': token}).encode('ascii'), max_bytes=16 * 1024, allow_error_status=True,
        )
    except (ConnectionDenied, TransientError, DocumentError, OSError):
        return


class OAuthRevoked(ConnectionDenied):
    """The delegated OAuth grant was disconnected or revoked and must be reconnected."""


class OAuthLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # cleanup: ignore[blind-except] Keep logging safe on malformed records.
            return True
        if (scrubbed := scrub_oauth_text(message)) != message:
            record.msg, record.args = scrubbed, ()
        if isinstance(record.exc_text, str):
            record.exc_text = scrub_oauth_text(record.exc_text)
        return True


@dataclass(frozen=True, slots=True)
class OAuthCapabilities:
    """Approved capability set stored with each grant so adapters select mode without guessing."""

    provider: str
    mode: str
    scopes: tuple[str, ...]
    read_only: bool = True
    recursive_listing: bool = False
    folder_sync: bool = False
    picker_only: bool = False
    change_feed: bool = False
    selected_items: tuple[str, ...] = ()

    def __post_init__(self):
        if self.provider not in PROVIDERS or self.mode not in MODES or self.read_only is not True:
            raise ValueError('OAuth grants require a supported read-only provider and mode.')
        if self.mode == MODE_PICKER:
            if not self.picker_only or self.recursive_listing or self.folder_sync or self.change_feed:
                raise ValueError('Picker-only grants cannot enable folder-wide operations.')
        elif self.picker_only or not self.recursive_listing or not self.folder_sync:
            raise ValueError('Recursive grants require recursive listing and folder sync.')

    @property
    def disabled_operations(self) -> tuple[str, ...]:
        return ('folder_sync', 'recursive_listing', 'change_feed') if self.picker_only else ()

    def allows_item(self, item_id: str) -> bool:
        return True if not self.picker_only else isinstance(item_id, str) and item_id in self.selected_items

    def require(self, operation: str) -> None:
        if operation in self.disabled_operations:
            raise DocumentError('unsupported', f'Operation {operation!r} is disabled for picker-selected OAuth grants.')

    def with_selected_items(self, item_ids: tuple[str, ...] | list[str]) -> OAuthCapabilities:
        if not self.picker_only:
            raise DocumentError('unsupported', 'Picker item selection only applies to picker-only grants.')
        cleaned = []
        for item_id in item_ids:
            if not isinstance(item_id, str) or not _ITEM_ID_RE.fullmatch(item_id) or '..' in item_id:
                raise ValueError('Provide valid provider item identifiers.')
            if item_id not in cleaned:
                cleaned.append(item_id)
        return replace(self, selected_items=tuple(cleaned))

    def to_dict(self) -> dict:
        return {**asdict(self), 'scopes': list(self.scopes), 'selected_items': list(self.selected_items)}

    @classmethod
    def from_dict(cls, data: Mapping) -> OAuthCapabilities:
        return cls(
            data['provider'], data['mode'], tuple(data['scopes']), bool(data['read_only']),
            bool(data['recursive_listing']), bool(data['folder_sync']), bool(data['picker_only']),
            bool(data['change_feed']), tuple(data.get('selected_items', ())),
        )

    def public_summary(self) -> dict:
        return {
            'provider': self.provider, 'mode': self.mode, 'read_only': self.read_only,
            'recursive_listing': self.recursive_listing, 'folder_sync': self.folder_sync,
            'picker_only': self.picker_only, 'change_feed': self.change_feed,
            'disabled_operations': list(self.disabled_operations), 'selected_count': len(self.selected_items),
        }


@dataclass(frozen=True, slots=True, repr=False)
class OAuthProviderConfig:
    """Operator-owned OAuth 2.0 client configuration for Google or Microsoft."""

    provider: str
    client_id: str
    authorize_url: str
    token_url: str
    userinfo_url: str
    api_origin: str
    client_secret: str | None = None
    revoke_url: str | None = None
    issuer: str | None = None
    tenant: str | None = None
    hosted_domain: str | None = None
    mode: str = MODE_RECURSIVE
    allow_sharepoint: bool = False
    state_ttl: int = STATE_TTL

    def __post_init__(self):
        if self.provider not in PROVIDERS or self.mode not in MODES:
            raise ValueError('Specify a supported OAuth provider and mode.')
        if not isinstance(self.client_id, str) or not _TOKEN_RE.fullmatch(self.client_id):
            raise ValueError('Provide a valid operator OAuth client_id.')
        if self.client_secret is not None and (not isinstance(self.client_secret, str) or not _TOKEN_RE.fullmatch(self.client_secret)):
            raise ValueError('Provide a valid operator OAuth client_secret or omit it.')
        if type(self.state_ttl) is not int or not 1 <= self.state_ttl <= MAX_STATE_TTL:
            raise ValueError('Specify a state TTL between 1 and 900 seconds.')
        for url in (self.authorize_url, self.token_url, self.userinfo_url, self.api_origin, *([self.revoke_url] if self.revoke_url else [])):
            _origin_str(url)
        if self.provider == MICROSOFT:
            if not _valid_microsoft_tenant(self.tenant, allow_organizations=True):
                raise ValueError('Microsoft OAuth requires a pinned tenant GUID (UUID) or organizations.')
        elif self.hosted_domain is not None and (not isinstance(self.hosted_domain, str) or not _TENANT_RE.fullmatch(self.hosted_domain)):
            raise ValueError('Provide a valid Google Workspace hosted_domain.')

    @property
    def requested_scopes(self) -> tuple[str, ...]:
        if self.provider == GOOGLE:
            return ('openid', 'email', GOOGLE_PICKER_SCOPE if self.mode == MODE_PICKER else GOOGLE_READONLY_SCOPE)
        extra = (MICROSOFT_PICKER_SCOPE,) if self.mode == MODE_PICKER else (
            (MICROSOFT_READONLY_SCOPE, MICROSOFT_SHAREPOINT_SCOPE) if self.allow_sharepoint else (MICROSOFT_READONLY_SCOPE,)
        )
        return ('openid', 'profile', 'email', 'offline_access', *extra)

    def required_origins(self) -> frozenset[str]:
        urls = (self.token_url, self.userinfo_url, self.api_origin, *([self.revoke_url] if self.revoke_url else []))
        return frozenset(_origin_str(url) for url in urls)

    def __repr__(self) -> str:
        return f'OAuthProviderConfig(provider={self.provider!r}, mode={self.mode!r})'


@dataclass(frozen=True, slots=True, repr=False)
class OAuthAccount:
    provider: str
    client_id: str
    subject: str
    tenant: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping) -> OAuthAccount:
        return cls(data['provider'], data['client_id'], data['subject'], data.get('tenant'))

    def matches(self, other: OAuthAccount) -> bool:
        if self.provider != other.provider or (self.tenant is None) != (other.tenant is None):
            return False
        t_ok = True if self.tenant is None else hmac.compare_digest(self.tenant.lower(), other.tenant.lower())
        return hmac.compare_digest(self.client_id, other.client_id) and hmac.compare_digest(self.subject, other.subject) and t_ok

    def __repr__(self) -> str:
        return f'OAuthAccount(provider={self.provider!r})'


@dataclass(frozen=True, slots=True, repr=False)
class OAuthStart:
    provider: str
    connection_ref: str
    authorize_url: str
    expires_at: float

    def __repr__(self) -> str:
        return f'OAuthStart(provider={self.provider!r}, connection_ref={self.connection_ref!r})'


@dataclass(frozen=True, slots=True, repr=False)
class OAuthTokens:
    access_token: str
    expires_at: float
    refresh_token: str | None
    capabilities: OAuthCapabilities
    account: OAuthAccount

    def __repr__(self) -> str:
        return f'OAuthTokens(provider={self.account.provider!r}, mode={self.capabilities.mode!r})'


class OAuthConnectorWrapper:
    """Constrain a StorageConnector to the grant's stored capabilities and live state."""

    def __init__(self, connector: StorageConnector, capabilities: Callable[[], OAuthCapabilities], check_active: Callable[[], None]):
        self.source_id = connector.source_id
        self._connector, self._capabilities, self._check_active = connector, capabilities, check_active

    def require_folder_sync(self) -> None:
        self._check_active()
        self._capabilities().require('folder_sync')

    def require_recursive_listing(self) -> None:
        self._check_active()
        self._capabilities().require('recursive_listing')

    async def list_page(self, cursor: str | None, limit: int) -> Listing:
        await asyncio.to_thread(self._check_active)
        caps = await asyncio.to_thread(self._capabilities)
        if caps.picker_only:
            if cursor is not None:
                caps.require('recursive_listing')
            if not caps.selected_items:
                return Listing((), complete=True)
            page = await self._connector.list_page(None, limit)
            await asyncio.to_thread(self._check_active)
            return Listing(tuple(i for i in page.items if caps.allows_item(i.external_id)), cursor=None, complete=True)
        page = await self._connector.list_page(cursor, limit)
        await asyncio.to_thread(self._check_active)
        return page

    async def changes(self, cursor: str | None, limit: int) -> tuple[Listing, tuple[str, ...]]:
        await asyncio.to_thread(self._check_active)
        caps = await asyncio.to_thread(self._capabilities)
        caps.require('change_feed')
        if not hasattr(self._connector, 'changes'):
            raise DocumentError('unsupported', 'Change feed is unavailable for this connector.')
        result = await self._connector.changes(cursor, limit)
        await asyncio.to_thread(self._check_active)
        return result

    async def stat(self, item: RemoteItem) -> RemoteItem:
        await asyncio.to_thread(self._check_active)
        caps = await asyncio.to_thread(self._capabilities)
        if not caps.allows_item(item.external_id):
            raise PermissionError('Document access denied.')
        result = await self._connector.stat(item)
        await asyncio.to_thread(self._check_active)
        return result

    def stream(self, item: RemoteItem, max_bytes: int) -> AsyncGenerator[bytes, None]:
        return self._chunks(item, max_bytes)

    def read_range(self, item: RemoteItem, start: int, stop: int) -> AsyncIterator[bytes]:
        return self._chunks(item, stop - start, (start, stop))

    async def _chunks(self, item: RemoteItem, max_bytes: int, interval: tuple[int, int] | None = None):
        if type(max_bytes) is not int or max_bytes < 0:
            raise DocumentError('limit', 'Document exceeds the transfer policy.')
        await asyncio.to_thread(self._check_active)
        caps = await asyncio.to_thread(self._capabilities)
        if not caps.allows_item(item.external_id):
            raise PermissionError('Document access denied.')
        remaining = max_bytes
        source = self._connector.stream(item, max_bytes) if interval is None else self._connector.read_range(item, *interval)
        async with aclosing(source) as chunks:
            async for chunk in chunks:
                await asyncio.to_thread(self._check_active)
                remaining -= len(chunk)
                if remaining < 0:
                    raise DocumentError('limit', 'Document exceeds the transfer policy.')
                yield chunk
        await asyncio.to_thread(self._check_active)
