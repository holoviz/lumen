"""Outbound policy for remote document workers. Never log requests or provider replies."""

import asyncio
import ipaddress
import math
import re
import socket
import ssl
import time

from collections import deque
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass
from threading import Lock
from urllib.parse import urljoin, urlsplit

import h11
import httpx

from ..jobs import TransientError
from ..models import DocumentError
from .base import ConnectionDenied


async def _resolve(host):
    answers = await asyncio.get_running_loop().getaddrinfo(host, None, type=socket.SOCK_STREAM)
    return [address[0] for _, _, _, _, address in answers]


def _public(address):
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    # The Azure platform virtual address is reachable from VMs despite its public numbering.
    if str(ip) == '168.63.129.16':
        return False
    if not ip.is_global or ip.is_multicast or ip.is_reserved or ip.is_loopback or ip.is_link_local:
        return False
    if ip.version == 6:
        # Do not let transition mechanisms or scoped literals reinterpret a public address.
        return not (ip.scope_id or ip.is_site_local or ip.ipv4_mapped or ip.sixtofour or ip.teredo)
    return True


def _url(text: str) -> httpx.URL:
    try:
        if (len(text) > 8192 or not text.isascii() or not text.isprintable() or
                any(c in text for c in (' ', '\\', '#'))):
            raise ConnectionDenied()
        parts = urlsplit(text)
        if (parts.scheme not in ('https', 'http') or not parts.hostname or '@' in parts.netloc or
                '%' in parts.netloc or '::' in parts.path or parts.port == 0):
            raise ConnectionDenied()
        url = httpx.URL(text)
        host = url.host.removesuffix('.')
        if (url.host != parts.hostname or host.endswith(('.localhost', '.local', '.internal', '.home.arpa')) or
                ('.' not in host and ':' not in host)):
            raise ConnectionDenied()
        labels = host.split('.')
        if ':' in host or re.fullmatch(r'[0-9]+|0x[0-9a-f]+', labels[-1]):
            if not _public(host):
                raise ConnectionDenied()
        elif len(host) > 253 or not all(
            re.fullmatch(r'[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?', label) for label in labels
        ):
            raise ConnectionDenied()
        return url
    except (ValueError, httpx.InvalidURL):
        error = ConnectionDenied()
    raise error


def _origin(url):
    return url.scheme, url.host, url.port or (443 if url.scheme == 'https' else 80)


def _origins(entries, scheme):
    result = set()
    for entry in entries:
        url = _url(entry)
        if url.scheme != scheme or url.raw_path != b'/':
            raise ConnectionDenied()
        result.add(_origin(url))
    return frozenset(result)


async def _event(wire, reader):
    while (event := wire.next_event()) is h11.NEED_DATA:
        wire.receive_data(await reader.read(16384))
    return event


class _UnauthorizedResponse(ConnectionDenied):
    """HTTP 401 from an approved origin, distinct from 403 or local policy denials."""


def _check_response(status, fields, method, limit):
    if status == 401:
        raise _UnauthorizedResponse()
    if status == 403:
        raise ConnectionDenied()
    if status in (408, 429) or status >= 500:
        delay = fields.get('retry-after', '')
        raise TransientError(int(delay) if delay.isdecimal() and len(delay) <= 6 else 0)
    if status in (404, 410):
        raise DocumentError('missing', 'Remote document not found.')
    if status == 412:
        raise DocumentError('changed', 'Document changed during download.')
    if status not in (200, 206, 304):
        raise DocumentError('unavailable', 'Document request failed.')
    if fields.get('content-encoding', 'identity').lower() != 'identity' or (
        method != 'HEAD' and status != 304 and int(fields.get('content-length', 0)) > limit
    ):
        raise DocumentError('limit', 'Document exceeds the transfer policy.')


class OutboundPolicy:
    """Share one operator policy and request budget across jobs in a worker.

    ``sdk_egress`` maps exact HTTPS origins to operator-installed client
    factories running behind enforced network egress. Never accept these
    factories, the resolver or the socket opener from a project or a form.
    """

    def __init__(
        self, *, https=(), public_http=(), sdk_egress: Mapping[str, Callable] | None = None,
        timeout=30, redirects=3, per_minute=120, max_bytes=64 << 20,
        resolve=_resolve, connect=asyncio.open_connection,
    ):
        if (type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0 or
                type(redirects) is not int or redirects < 0 or type(per_minute) is not int or per_minute <= 0 or
                type(max_bytes) is not int or max_bytes <= 0):
            raise ValueError('Specify finite positive limits and a nonnegative redirect count.')
        self._allowed = _origins(https, 'https') | _origins(public_http, 'http')
        self._egress = {}
        for origin, factory in (sdk_egress or {}).items():
            key, = _origins([origin], 'https')
            if key not in self._allowed or not callable(factory):
                raise ConnectionDenied()
            self._egress[key] = factory
        self._requests = deque(maxlen=per_minute)
        self._lock = Lock()
        self._resolve = resolve
        self._connect = connect
        self._tls = ssl.create_default_context()
        self.timeout = timeout
        self.redirects = redirects
        self.max_bytes = max_bytes

    def _charge(self) -> None:
        with self._lock:
            now = time.monotonic()
            if len(self._requests) == self._requests.maxlen:
                delay = 60 - (now - self._requests[0])
                if delay > 0:
                    raise TransientError(delay)
            self._requests.append(now)

    def _check(self, url):
        if _origin(url) not in self._allowed or (url.scheme == 'http' and url.query):
            raise ConnectionDenied()

    def transport(self, endpoint: str) -> 'Transport':
        url = _url(endpoint)
        self._check(url)
        return Transport(self, _origin(url))


@dataclass(repr=False, slots=True)
class Response:
    """Private provider metadata. Consume the stream inside Transport.open."""

    status: int
    headers: httpx.Headers
    _events: AsyncIterator
    redirected: bool

    async def chunks(self) -> AsyncIterator[bytes]:
        async for chunk in self._events:
            yield chunk


class Transport:
    """One starting origin. A redirect may only visit other approved origins."""

    def __init__(self, policy, origin):
        self._policy = policy
        self._origin = origin

    @property
    def max_bytes(self):
        return self._policy.max_bytes

    def sdk(self, credentials: Mapping[str, str]):
        """Delegate to an isolated SDK client. Never construct a default client."""
        factory = self._policy._egress.get(self._origin)
        if factory is None or not credentials or not all(isinstance(v, str) and v.strip() for v in credentials.values()):
            raise ConnectionDenied()
        try:
            return factory(
                credentials, timeout=self._policy.timeout, max_bytes=self._policy.max_bytes,
                before_request=self._policy._charge,
            )
        except Exception:  # cleanup: ignore[blind-except] An SDK exception can include credentials.
            error = ConnectionDenied()
        raise error

    @asynccontextmanager
    async def open(self, method: str, url: str, *, headers: Mapping[str, str] | None = None, max_bytes=None):
        """Stream an uncompressed GET or HEAD. The deadline covers DNS through the final byte."""
        if method not in ('GET', 'HEAD') or (max_bytes is not None and (type(max_bytes) is not int or max_bytes < 0)):
            raise ConnectionDenied()
        limit = self._policy.max_bytes if max_bytes is None else min(max_bytes, self._policy.max_bytes)
        async with aclosing(self._events(method, url, headers or {}, limit)) as events:
            status, fields, redirected = await anext(events)
            yield Response(status, fields, events, redirected)

    async def _events(self, method, url, headers, limit):
        # Limit each await, not the consumer's task while it processes a chunk.
        deadline = asyncio.get_running_loop().time() + self._policy.timeout
        async with aclosing(self._request(method, url, headers, limit)) as events:
            while True:
                try:
                    if asyncio.get_running_loop().time() >= deadline:
                        raise TransientError()
                    async with asyncio.timeout_at(deadline):
                        event = await anext(events)
                except StopAsyncIteration:  # cleanup: ignore[silent-except] End of the checked body stream.
                    return
                except (ConnectionDenied, TransientError, DocumentError):
                    raise
                except Exception:  # cleanup: ignore[blind-except] Never chain a resolver, TLS or HTTP exception.
                    break
                yield event
        raise TransientError()

    @asynccontextmanager
    async def _exchange(self, method, url, headers, body: bytes | None = None):
        policy = self._policy
        policy._check(url)
        policy._charge()
        addresses = tuple(await policy._resolve(url.host))
        if not addresses or not all(_public(address) for address in addresses):
            raise ConnectionDenied()
        secure = url.scheme == 'https'
        # Dial the checked literal only. Keep the original authority for Host, SNI and verification.
        for address in addresses:
            try:
                reader, writer = await policy._connect(
                    address, _origin(url)[2], ssl=policy._tls if secure else None,
                    server_hostname=url.host if secure else None,
                )
                break
            except (ssl.SSLError, PermissionError):
                raise
            except OSError:
                continue
        else:
            raise TransientError()
        try:
            # No client pool, environment proxies, cookie jar or debug traces of response headers.
            wire = h11.Connection(h11.CLIENT)
            request_headers = {'Accept-Encoding': 'identity', 'Connection': 'close', **headers}
            if body is not None:
                request_headers['Content-Length'] = str(len(body))
            request = httpx.Request(method, url, headers=request_headers)
            writer.write(wire.send(h11.Request(method=method, target=url.raw_path, headers=request.headers.raw)))
            if body:
                writer.write(wire.send(h11.Data(data=body)))
            writer.write(wire.send(h11.EndOfMessage()))
            await writer.drain()
            reply = await _event(wire, reader)
            for _ in range(8):
                if not isinstance(reply, h11.InformationalResponse):
                    break
                reply = await _event(wire, reader)
            if not isinstance(reply, h11.Response):
                raise DocumentError('unavailable', 'Unexpected document response.')
            yield reply.status_code, httpx.Headers(reply.headers), wire, reader
        finally:
            writer.close()

    async def post(
        self, url: str, body: bytes, *, headers: Mapping[str, str] | None = None,
        content_type: str = 'application/x-www-form-urlencoded', max_bytes: int | None = None,
        allow_error_status: bool = False,
    ) -> tuple[int, httpx.Headers, bytes]:
        """Send one bounded HTTPS POST with zero redirects. Never log requests or replies."""
        if not isinstance(body, (bytes, bytearray)) or (max_bytes is not None and (type(max_bytes) is not int or max_bytes < 0)):
            raise ConnectionDenied()
        parsed = _url(url)
        if parsed.scheme != 'https' or _origin(parsed) != self._origin:
            raise ConnectionDenied()
        extra = dict(headers or {})
        if any(name.lower() in ('host', 'connection', 'content-length', 'transfer-encoding', 'accept-encoding',
                                'content-type', 'upgrade', 'te') or name.lower().startswith('proxy-') for name in extra):
            raise ConnectionDenied()
        extra['Content-Type'] = content_type
        limit = min(self._policy.max_bytes, 1 << 20 if max_bytes is None else max_bytes)
        deadline = asyncio.get_running_loop().time() + self._policy.timeout
        try:
            async with asyncio.timeout_at(deadline):
                async with self._exchange('POST', parsed, extra, bytes(body)) as (status, fields, wire, reader):
                    if status in (301, 302, 303, 307, 308):
                        raise DocumentError('redirect', 'Document redirect refused.')
                    if allow_error_status and status in (200, 400, 401, 403):
                        if fields.get('content-encoding', 'identity').lower() != 'identity' or (
                            int(fields.get('content-length', 0)) > limit
                        ):
                            raise DocumentError('limit', 'Document exceeds the transfer policy.')
                    else:
                        _check_response(status, fields, 'POST', limit)
                    data = bytearray()
                    while isinstance(chunk := await _event(wire, reader), h11.Data):
                        if len(data) + len(chunk.data) > limit:
                            raise DocumentError('limit', 'Document exceeds the transfer policy.')
                        data.extend(chunk.data)
                    if not isinstance(chunk, h11.EndOfMessage):
                        raise TransientError()
                    return status, fields, bytes(data)
        except (ConnectionDenied, TransientError, DocumentError):
            raise
        except Exception:  # cleanup: ignore[blind-except] Never chain a resolver, TLS or HTTP exception.
            error = TransientError()
        raise error

    async def _request(self, method, text, headers, limit):
        policy = self._policy
        url = _url(text)
        if _origin(url) != self._origin or (url.scheme == 'http' and headers):
            raise ConnectionDenied()
        if any(name.lower() in ('host', 'connection', 'content-length', 'transfer-encoding', 'accept-encoding',
                                'upgrade', 'te') or name.lower().startswith('proxy-') for name in headers):
            raise ConnectionDenied()
        for hop in range(policy.redirects + 1):
            async with self._exchange(method, url, headers) as (status, fields, wire, reader):
                if status in (301, 302, 303, 307, 308):
                    location = fields.get('location')
                    if not location or hop == policy.redirects:
                        raise DocumentError('redirect', 'Document redirect refused.')
                    target = _url(urljoin(str(url), location))
                    if url.scheme == 'https' and target.scheme != 'https':
                        raise ConnectionDenied()
                    if _origin(url) != _origin(target):
                        headers = {}
                    else:
                        # Validators belong to the requested URI, not a redirect target.
                        headers = {k: v for k, v in headers.items() if k.lower() not in ('if-none-match', 'if-modified-since')}
                    url = target
                    continue
                _check_response(status, fields, method, limit)
                yield status, fields, bool(hop)
                while isinstance(chunk := await _event(wire, reader), h11.Data):
                    limit -= len(chunk.data)
                    if limit < 0:
                        raise DocumentError('limit', 'Document exceeds the transfer policy.')
                    yield bytes(chunk.data)
                if not isinstance(chunk, h11.EndOfMessage):
                    raise TransientError()
                return
