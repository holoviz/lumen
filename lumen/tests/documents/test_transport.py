import asyncio
import logging
import ssl
import traceback

from unittest.mock import AsyncMock, Mock

import pytest

from lumen.documents.connectors.base import ConnectionDenied
from lumen.documents.connectors.transport import OutboundPolicy
from lumen.documents.jobs import TransientError
from lumen.documents.models import DocumentError

ORIGIN = 'https://files.example.org'
CDN = 'https://cdn.example.org:8443'
PUBLIC = 'http://public.example.org'
ADDRESS = '93.184.216.34'
CANARY = 'private-canary'


@pytest.fixture
def wire():
    return Wire()


async def fetch(client, url=ORIGIN, **kwargs):
    async with client.open('GET', url, **kwargs) as response:
        return b''.join([chunk async for chunk in response.chunks()])


@pytest.mark.parametrize('address', [
    '127.0.0.1', '10.0.0.1', '100.64.0.1', '169.254.169.254', '0.0.0.0', '224.0.0.1',
    '168.63.129.16', '192.0.2.1', '::1', '::ffff:127.0.0.1', 'fe80::1', 'fc00::1', 'ff02::1', '2002:7f00:1::',
    '64:ff9b::7f00:1', 'fec0::1', '2001:db8::1', 'not-an-address',
])
async def test_every_answer_must_be_public(wire, address):
    wire.resolve.return_value = [ADDRESS, address]
    with pytest.raises(ConnectionDenied):
        await fetch(wire.policy().transport(ORIGIN))
    wire.connect.assert_not_called()


@pytest.mark.parametrize('url', [
    'file:///etc/passwd', 'zip::' + ORIGIN, 'https://user:pass@files.example.org',
    'https://@files.example.org', ORIGIN + '/x::https://other.example.org',
    ORIGIN + '\\@other.example.org', ORIGIN + ':8443', ORIGIN + '/x#name', 'https://localhost',
    'https://files.example.org\n', PUBLIC, CDN,
])
async def test_initial_request_bound_to_one_origin(wire, url):
    with pytest.raises(ConnectionDenied):
        await fetch(wire.policy().transport(ORIGIN), url)
    wire.resolve.assert_not_called()
    wire.connect.assert_not_called()


@pytest.mark.parametrize('host', [
    '0x7f.0.0.1', '0x7f.0x0.0x0.0x1', 'example.123', 'files..org', '-files.org', 'files-.org',
    'a' * 64 + '.org', 'files.example.org..',
])
def test_invalid_origin_rejected_before_dns(host):
    with pytest.raises(ConnectionDenied):
        OutboundPolicy(https=['https://' + host])


async def test_unreachable_first_address_falls_back_to_checked_answer(wire):
    first = '2606:4700:4700::1111'
    wire.resolve.return_value = [first, ADDRESS]
    wire.reply(body=b'data')
    wire.connect.side_effect = [OSError('unreachable'), await wire.open()]
    assert await fetch(wire.policy().transport(ORIGIN)) == b'data'
    assert [call.args[0] for call in wire.connect.await_args_list] == [first, ADDRESS]
    assert wire.resolve.await_count == 1


async def test_pin_address_verify_hostname_and_ignore_proxy_environment(wire, monkeypatch):
    monkeypatch.setenv('HTTPS_PROXY', 'http://localhost:9000')
    wire.reply(body=b'abc')
    assert await fetch(wire.policy().transport(CDN), CDN + '/file?a=1') == b'abc'
    args, kwargs = wire.connect.call_args
    assert args == (ADDRESS, 8443)
    assert kwargs['server_hostname'] == 'cdn.example.org'
    assert kwargs['ssl'].check_hostname and kwargs['ssl'].verify_mode == ssl.CERT_REQUIRED
    assert b'GET /file?a=1 HTTP/1.1' in wire.request()
    assert b'host: cdn.example.org:8443' in wire.request().lower()
    wire.writers[0].close.assert_called_once()


async def test_cross_origin_redirect_never_forwards_or_restores_credentials(wire, caplog):
    caplog.set_level(logging.DEBUG)
    for url in (ORIGIN, CDN, ORIGIN):
        wire.reply('302 Found', f'Location: {url}/new?token={CANARY}\r\n')
    wire.reply(body=b'data')
    assert await fetch(wire.policy().transport(ORIGIN), headers={'X-Api-Key': CANARY}) == b'data'
    assert wire.resolve.await_count == 4
    assert all((CANARY.encode() in wire.request(i).split(b'\r\n', 1)[1]) == (i < 2) for i in range(4))
    assert CANARY not in caplog.text
    assert all(writer.close.called for writer in wire.writers)


async def test_same_host_redirect_rechecks_dns(wire):
    wire.resolve.side_effect = [[ADDRESS], ['127.0.0.1']]
    wire.reply('302 Found', 'Location: /file\r\n')
    with pytest.raises(ConnectionDenied):
        await fetch(wire.policy().transport(ORIGIN))
    assert wire.connect.await_count == 1


@pytest.mark.parametrize('location', [PUBLIC, 'https://other.example.org', 'ftp://example.org', '//user@files.example.org'])
async def test_unapproved_or_downgrade_redirect(wire, location):
    wire.reply('302 Found', f'Location: {location}\r\n')
    with pytest.raises(ConnectionDenied):
        await fetch(wire.policy(public_http=[PUBLIC]).transport(ORIGIN))
    assert wire.connect.await_count == 1


async def test_http_requires_explicit_public_origin_no_query_or_credentials(wire):
    with pytest.raises(ConnectionDenied):
        wire.policy().transport(PUBLIC)
    client = wire.policy(public_http=[PUBLIC]).transport(PUBLIC)
    with pytest.raises(ConnectionDenied):
        await fetch(client, PUBLIC + '?token=private')
    with pytest.raises(ConnectionDenied):
        await fetch(client, PUBLIC, headers={'Authorization': 'private'})
    wire.connect.assert_not_called()
    wire.reply(body=b'file')
    assert await fetch(client, PUBLIC) == b'file'
    assert wire.connect.call_args.kwargs['ssl'] is None


@pytest.mark.parametrize('name', ['Host', 'Proxy-Authorization', 'Transfer-Encoding', 'Connection'])
async def test_provider_cannot_override_routing(wire, name):
    with pytest.raises(ConnectionDenied):
        await fetch(wire.policy().transport(ORIGIN), headers={name: 'other'})
    wire.connect.assert_not_called()


@pytest.mark.parametrize('status', ['401 Unauthorized', '403 Forbidden'])
async def test_connection_denial_hides_provider_response(wire, status, caplog):
    wire.reply(status, f'Set-Cookie: {CANARY}\r\n', CANARY.encode())
    with pytest.raises(ConnectionDenied) as err:
        await fetch(wire.policy().transport(ORIGIN), ORIGIN + '/' + CANARY)
    assert CANARY not in caplog.text + ''.join(traceback.format_exception(err.value))


async def test_connection_exception_does_not_escape(wire, caplog):
    wire.connect.side_effect = OSError(CANARY)
    with pytest.raises(TransientError) as err:
        await fetch(wire.policy().transport(ORIGIN))
    assert err.value.__context__ is None
    assert CANARY not in caplog.text + ''.join(traceback.format_exception(err.value))


@pytest.mark.parametrize('headers', ['Content-Length: 4\r\n', '', 'Content-Encoding: gzip\r\n'])
async def test_body_limit_and_compression(wire, headers):
    wire.reply(headers=headers, body=b'abcd')
    with pytest.raises(DocumentError):
        await fetch(wire.policy(max_bytes=3).transport(ORIGIN), max_bytes=100)
    wire.writers[0].close.assert_called_once()


@pytest.mark.parametrize('body', [
    b'\r\ndata', b'Transfer-Encoding: chunked\r\n\r\n2\r\nda\r\n2\r\nta\r\n0\r\n\r\n',
], ids=['close-delimited', 'chunked'])
async def test_http_framing_over_tcp(body):
    requests = []

    async def serve(reader, writer):
        try:
            requests.append(await reader.readuntil(b'\r\n\r\n'))
            writer.write(b'HTTP/1.1 103 Early Hints\r\n\r\nHTTP/1.1 200 OK\r\n' + body)
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    async def connect(host, port, **kwargs):
        assert (host, port) == (ADDRESS, 80)
        return await asyncio.open_connection(*server.sockets[0].getsockname(), **kwargs)

    async with await asyncio.start_server(serve, '127.0.0.1', 0) as server:
        policy = OutboundPolicy(public_http=[PUBLIC], resolve=AsyncMock(return_value=[ADDRESS]), connect=connect)
        assert await fetch(policy.transport(PUBLIC), PUBLIC) == b'data'
    assert b'\r\nconnection: close\r\n' in requests[0].lower()


async def test_informational_responses_are_bounded(wire):
    wire.replies.append(b'HTTP/1.1 100 Continue\r\n\r\n' * 9 + b'HTTP/1.1 200 OK\r\n\r\n')
    with pytest.raises(DocumentError):
        await fetch(wire.policy().transport(ORIGIN))
    wire.writers[0].close.assert_called_once()


async def test_abandoned_body_and_interrupted_download_close_the_connection(wire):
    client = wire.policy().transport(ORIGIN)
    wire.reply(body=b'abc')
    async with client.open('GET', ORIGIN) as response:
        assert response.status == 200
    wire.writers[0].close.assert_called_once()
    wire.reply(headers='Content-Length: 4\r\n', body=b'abc')
    with pytest.raises(TransientError):
        await fetch(client)
    wire.writers[1].close.assert_called_once()


async def test_redirect_limit(wire):
    for _ in range(2):
        wire.reply('301 Moved', 'Location: /more\r\n')
    with pytest.raises(DocumentError):
        await fetch(wire.policy(redirects=1).transport(ORIGIN))
    assert wire.connect.await_count == 2


async def test_throttle_shared_across_clients_and_hops(wire, monkeypatch):
    # At this tick, adding 60 before subtracting the current time rounds the delay above 60.
    clock = Mock()
    clock.monotonic.return_value = 455.007
    monkeypatch.setattr('lumen.documents.connectors.transport.time', clock)
    policy = wire.policy(per_minute=2)
    wire.reply('302 Found', 'Location: /more\r\n')
    wire.reply('429 Slow', 'Retry-After: 30\r\n')
    with pytest.raises(TransientError) as err:
        await fetch(policy.transport(ORIGIN))
    assert err.value.retry_after == 30
    with pytest.raises(TransientError) as err:
        await fetch(policy.transport(ORIGIN))
    assert err.value.retry_after == 60
    assert wire.connect.await_count == 2
    clock.monotonic.return_value += 15
    with pytest.raises(TransientError) as err:
        await fetch(policy.transport(ORIGIN))
    assert err.value.retry_after == pytest.approx(45)
    clock.monotonic.return_value += 45
    wire.reply()
    await fetch(policy.transport(ORIGIN))
    assert wire.connect.await_count == 3


def test_sdk_needs_a_trusted_egress_factory_and_explicit_credentials(wire):
    with pytest.raises(ConnectionDenied):
        wire.policy().transport(ORIGIN).sdk({'key': CANARY})
    factory = Mock()
    policy = wire.policy(sdk_egress={ORIGIN: factory}, per_minute=1)
    for credentials in ({}, {'key': ''}, {'key': '  '}):
        with pytest.raises(ConnectionDenied):
            policy.transport(ORIGIN).sdk(credentials)
    with pytest.raises(ConnectionDenied):
        policy.transport(CDN).sdk({'key': CANARY})
    factory.assert_not_called()
    assert policy.transport(ORIGIN).sdk({'key': CANARY}) is factory.return_value
    before_request = factory.call_args.kwargs['before_request']
    before_request()
    with pytest.raises(TransientError):
        before_request()


async def test_timeout_includes_resolution(wire):
    async def slow(_):
        await asyncio.Event().wait()

    wire.resolve.side_effect = slow
    with pytest.raises(TransientError):
        await fetch(wire.policy(timeout=0.01).transport(ORIGIN))
    wire.connect.assert_not_called()


async def test_post_sends_bounded_https_form_and_returns_body(wire):
    wire.reply(headers='Content-Length: 10\r\n', body=b'{"ok": 1}\n')
    status, headers, body = await wire.policy().transport(ORIGIN).post(
        ORIGIN + '/token', b'grant_type=refresh_token', headers={'Accept': 'application/json'}, max_bytes=128,
    )
    assert status == 200 and headers['content-length'] == '10' and body == b'{"ok": 1}\n'
    req = wire.request().lower()
    assert req.startswith(b'post /token http/1.1\r\n')
    assert b'content-type: application/x-www-form-urlencoded\r\n' in req
    assert b'content-length: 24\r\n' in req
    assert req.endswith(b'\r\n\r\ngrant_type=refresh_token')
    wire.writers[0].close.assert_called_once()


async def test_post_refuses_http_cross_origin_and_bad_arguments(wire):
    http_client = wire.policy(public_http=[PUBLIC]).transport(PUBLIC)
    with pytest.raises(ConnectionDenied):
        await http_client.post(PUBLIC + '/token', b'a=1')
    https_client = wire.policy().transport(ORIGIN)
    with pytest.raises(ConnectionDenied):
        await https_client.post(CDN + '/token', b'a=1')
    with pytest.raises(ConnectionDenied):
        await https_client.post(ORIGIN + '/token', 'not-bytes')  # type: ignore[arg-type]
    for bad_limit in (-1, True):
        with pytest.raises(ConnectionDenied):
            await https_client.post(ORIGIN + '/token', b'a=1', max_bytes=bad_limit)
    wire.connect.assert_not_called()


@pytest.mark.parametrize('status', ['301 Moved', '302 Found', '303 See Other', '307 Temporary', '308 Permanent'])
async def test_post_refuses_redirects(wire, status):
    wire.reply(status, 'Location: /other\r\n')
    with pytest.raises(DocumentError) as err:
        await wire.policy().transport(ORIGIN).post(ORIGIN + '/token', b'a=1')
    assert err.value.code == 'redirect'
    assert wire.connect.await_count == 1
    wire.writers[0].close.assert_called_once()


@pytest.mark.parametrize('name', [
    'Host', 'Content-Type', 'Content-Length', 'Transfer-Encoding',
    'Accept-Encoding', 'Connection', 'Upgrade', 'TE', 'Proxy-Authorization',
])
async def test_post_refuses_forbidden_headers(wire, name):
    with pytest.raises(ConnectionDenied):
        await wire.policy().transport(ORIGIN).post(ORIGIN + '/token', b'a=1', headers={name: 'value'})
    wire.connect.assert_not_called()


@pytest.mark.parametrize('status,allow_error,headers,body', [
    ('200 OK', False, 'Content-Length: 4\r\n', b'abcd'),
    ('200 OK', False, '', b'abcd'),
    ('200 OK', False, 'Content-Encoding: gzip\r\n', b'ab'),
    ('400 Bad Request', True, 'Content-Length: 4\r\n', b'abcd'),
    ('400 Bad Request', True, '', b'abcd'),
    ('400 Bad Request', True, 'Content-Encoding: gzip\r\n', b'ab'),
    ('401 Unauthorized', True, 'Content-Encoding: gzip\r\n', b'ab'),
])
async def test_post_enforces_max_bytes_and_refuses_compression(wire, status, allow_error, headers, body):
    wire.reply(status, headers, body)
    with pytest.raises(DocumentError) as err:
        await wire.policy(max_bytes=3).transport(ORIGIN).post(
            ORIGIN + '/token', b'a=1', max_bytes=100, allow_error_status=allow_error,
        )
    assert err.value.code == 'limit'
    wire.writers[0].close.assert_called_once()


async def test_post_allow_error_status_vs_default(wire):
    client = wire.policy().transport(ORIGIN)
    for code, line in ((400, '400 Bad Request'), (401, '401 Unauthorized'), (403, '403 Forbidden')):
        wire.reply(line, 'Content-Length: 23\r\n', b'{"error":"invalid_req"}')
        status, _, body = await client.post(ORIGIN + '/token', b'a=1', allow_error_status=True)
        assert status == code and body == b'{"error":"invalid_req"}'
    wire.reply('400 Bad Request', 'Content-Length: 2\r\n', b'{}')
    with pytest.raises(DocumentError):
        await client.post(ORIGIN + '/token', b'a=1')
    for line in ('401 Unauthorized', '403 Forbidden'):
        wire.reply(line, 'Content-Length: 2\r\n', b'{}')
        with pytest.raises(ConnectionDenied):
            await client.post(ORIGIN + '/token', b'a=1')


class Wire:
    def __init__(self):
        self.replies = []
        self.writers = []
        self.resolve = AsyncMock(return_value=[ADDRESS])
        self.connect = AsyncMock(side_effect=self.open)

    def reply(self, status='200 OK', headers='', body=b''):
        self.replies.append(f'HTTP/1.1 {status}\r\n{headers}\r\n'.encode() + body)

    async def open(self, *args, **kwargs):
        reader = asyncio.StreamReader()
        reader.feed_data(self.replies.pop(0))
        reader.feed_eof()
        writer = Mock(drain=AsyncMock())
        self.writers.append(writer)
        return reader, writer

    def request(self, index=0):
        return b''.join(call.args[0] for call in self.writers[index].write.call_args_list)

    def policy(self, **kwargs):
        return OutboundPolicy(https=[ORIGIN, CDN], resolve=self.resolve, connect=self.connect, **kwargs)
