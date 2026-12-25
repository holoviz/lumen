"""Private Google and Microsoft OAuth 2.0 + PKCE connection tests with local fakes."""

import argparse
import asyncio
import base64
import hashlib
import json
import logging
import os
import time

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import parse_qs, urlsplit

import h11
import panel as pn
import panel_flowdash
import pytest
import yaml

from bokeh.application import Application
from bokeh.server.contexts import ApplicationContext
from bokeh.server.tornado import BokehTornado
from panel.auth import OAuthProvider
from panel.command import Serve
from panel.io.application import build_applications
from panel.io.document import set_curdoc
from panel.io.server import _match_subpath_routes_last
from panel_flowdash import secret_store, users as flowdash_users
from tornado.httputil import HTTPHeaders, HTTPServerRequest, RequestStartLine
from tornado.simple_httpclient import HTTPStreamClosedError
from tornado.testing import AsyncHTTPTestCase, gen_test

pytest.importorskip("duckdb")

from lumen.command.serve import LumenServe
from lumen.documents import DocumentError
from lumen.documents.connectors.base import (
    ConnectionDenied, Listing, RemoteItem,
)
from lumen.documents.connectors.oauth import (
    GOOGLE, GOOGLE_PICKER_SCOPE, MICROSOFT, MICROSOFT_READONLY_SCOPE,
    MICROSOFT_SHAREPOINT_SCOPE, MODE_PICKER, MODE_RECURSIVE, OAuthLogFilter,
    OAuthRevoked, google_oauth_config, microsoft_oauth_config,
    scrub_oauth_text, verify_id_token,
)
from lumen.documents.connectors.transport import OutboundPolicy
from lumen.documents.index import PassageIndex
from lumen.documents.jobs import TransientError
from lumen.documents.policy import Access, Policy
from lumen.documents.retrieval import IndexedLibrary
from lumen.documents.store import SQLiteStore
from lumen.flowdash import audit, documents_routes
from lumen.flowdash.app import build_project_routes
from lumen.flowdash.document_connections import (
    OAuthConnections, RemoteDocuments, oauth_providers_from_env,
)
from lumen.flowdash.documents import ProjectDocuments
from lumen.flowdash.documents_routes import document_patterns
from lumen.flowdash.project import (
    DOCUMENT_SERVICE, DOCUMENT_SESSION, ProjectError,
)
from lumen.flowdash.redact import redact_spec
from lumen.tests.documents._helpers import page
from lumen.tests.flowdash._documents import _login
from lumen.tests.flowdash._serve import parse

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Document storage requires POSIX")

_PREFIX, _ADDR = "/team/reports", "93.184.216.34"
_TENANT = "11111111-2222-3333-4444-555555555555"
_OTHER_TENANT = "99999999-8888-7777-6666-555555555555"
_CONSUMER_TENANT = "9188040d-6c67-4c5b-b112-36a304b66dad"
_PDF = b"%PDF-1.7\n" + b"Q4 confidential earnings 42.5\n" * 16384 + b"%%EOF"
_GOOGLE_SECRET, _MS_SECRET = "g-secret-canary-9988", "ms-secret-canary-7766"


def _jwt(claims: dict) -> str:
    hdr = base64.urlsafe_b64encode(b'{"alg":"RS256","typ":"JWT"}').rstrip(b"=").decode()
    body = base64.urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=").decode()
    return f"{hdr}.{body}.sig-canary-idtoken"


def _default_accounts() -> dict:
    return {
        GOOGLE: {"sub": "g-sub-alice", "hd": "example.org", "aud": "google-client-1", "iss": "https://accounts.google.com"},
        MICROSOFT: {"sub": "ms-sub-alice", "tid": _TENANT, "aud": "ms-client-1", "iss": f"https://login.microsoftonline.com/{_TENANT}/v2.0"},
    }


def _configs(*, google_mode=MODE_RECURSIVE, ms_mode=MODE_RECURSIVE, allow_sharepoint=True):
    return {
        GOOGLE: google_oauth_config("google-client-1", _GOOGLE_SECRET, mode=google_mode, hosted_domain="example.org"),
        MICROSOFT: microsoft_oauth_config("ms-client-1", _TENANT, _MS_SECRET, mode=ms_mode, allow_sharepoint=allow_sharepoint),
    }


def _destroy_served_sessions(case: AsyncHTTPTestCase, app: BokehTornado) -> None:
    # Requests that fall through to a served app (an unknown provider under the prefix) open
    # sessions that outlive the test and later receive Panel's busy events outside any document lock.
    def destroy():
        for context in app._applications.values():
            for session in list(context.sessions):
                if not session.destroyed:
                    session.destroy()

    case.addCleanup(destroy)


def _setup_panel_auth(case: AsyncHTTPTestCase) -> tuple[Path, str]:
    if not secret_store.encryption_available():
        pytest.skip("Requires cryptography")
    folder = TemporaryDirectory()
    case.addCleanup(folder.cleanup)
    case.patch = pytest.MonkeyPatch()
    case.addCleanup(case.patch.undo)
    case.patch.chdir(folder.name)
    secret = os.urandom(24).hex()
    case.patch.setenv(secret_store.KEY_ENV, secret_store.fernet_key())
    case.patch.setenv("PANEL_COOKIE_SECRET", secret)
    case.patch.setenv("PANEL_OAUTH_EXPIRY", "1")
    case.patch.setattr(pn.config, "authorize_callback", None)
    case.patch.setattr(pn.config, "oauth_provider", "github")
    case.patch.setattr(pn.state, "encryption", None)
    case.patch.setattr(pn.state, "_on_session_created_internal", [])
    case.patch.setattr(pn.state, "_on_session_destroyed", [])
    return Path(folder.name), secret


class FakeOAuthServer:
    """Stateful local Google & Microsoft OAuth + API fake wired through OutboundPolicy."""

    def __init__(self, clock):
        self.clock, self._seq = clock, 0
        self.codes, self.refresh_tokens, self.access_tokens, self.revoked = {}, {}, {}, []
        self.token_calls = self.refresh_calls = 0
        self.next_account = _default_accounts()
        self.next_scope: dict[str, str | None] = {GOOGLE: None, MICROSOFT: None}
        self.next_userinfo_sub: str | None = None
        self.next_refresh_error: tuple[int, dict] | None = None
        self.next_api_statuses: list[int] = []
        self.refresh_gate = self.stream_gate = None

    def authorize(self, authorize_url: str, *, provider: str, override_nonce: str | None = None) -> tuple[str, str]:
        q = {k: v[0] for k, v in parse_qs(urlsplit(authorize_url).query).items()}
        self._seq += 1
        code = f"code-canary-{self._seq}"
        self.codes[code] = {
            "provider": provider, "client_id": q["client_id"], "redirect_uri": q["redirect_uri"],
            "challenge": q["code_challenge"], "method": q["code_challenge_method"], "scope": q["scope"],
            "nonce": q["nonce"] if override_nonce is None else override_nonce,
            "account": dict(self.next_account[provider]), "granted_scope": self.next_scope[provider],
        }
        return code, q["state"]

    async def handle(self, method: str, target: str, headers: dict[str, str], body: bytes, reader: asyncio.StreamReader):
        path = urlsplit(target).path
        if method == "POST" and path.endswith("/token"):
            return await self._token(body, reader)
        if method == "POST" and path.endswith("/revoke"):
            self.revoked.append(parse_qs(body.decode()).get("token", [""])[0])
            return self._send(reader, 200, b"{}")
        token = headers.get("authorization", "").removeprefix("Bearer ")
        entry = self.access_tokens.get(token) if headers.get("authorization", "").startswith("Bearer ") else None
        if method == "GET" and path.endswith("/userinfo"):
            if not entry:
                return self._send(reader, 401, b'{"error":"invalid_token"}')
            info = {"sub": self.next_userinfo_sub or entry["account"]["sub"], "email_verified": True}
            for k in ("hd", "tid"):
                if entry["account"].get(k):
                    info[k] = entry["account"][k]
            return self._send(reader, 200, json.dumps(info).encode())
        if method == "GET" and path.startswith("/api/"):
            if self.next_api_statuses:
                forced = self.next_api_statuses.pop(0)
                if forced != 200:
                    return self._send(reader, forced, b'{"error":"denied"}')
            if not entry:
                return self._send(reader, 401, b'{"error":"invalid_token"}')
            if self.stream_gate is not None:
                started, release = self.stream_gate
                reader.feed_data(b"HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\n\r\nchunk-one-")
                started.set()
                await release.wait()
                reader.feed_data(b"chunk-two")
                reader.feed_eof()
                return
            return self._send(reader, 200, b"authorized-payload")
        return self._send(reader, 404, b"{}")

    async def _token(self, body: bytes, reader: asyncio.StreamReader):
        self.token_calls += 1
        form = {k: v[0] for k, v in parse_qs(body.decode()).items()}
        gt = form.get("grant_type")
        if gt == "authorization_code":
            rec = self.codes.pop(form.get("code", ""), None)
            verifier = form.get("code_verifier", "")
            expected = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
            if (not rec or form.get("client_id") != rec["client_id"] or form.get("redirect_uri") != rec["redirect_uri"] or
                    rec["method"] != "S256" or expected != rec["challenge"]):
                return self._send(reader, 400, b'{"error":"invalid_grant"}')
            self._seq += 1
            access, refresh, acct = f"access-canary-{self._seq}", f"refresh-canary-{self._seq}", rec["account"]
            claims = {k: acct[k] for k in ("iss", "aud", "sub", "hd", "tid", "azp") if k in acct}
            claims.update({"nonce": rec["nonce"], "exp": self.clock() + 3600})
            scope = rec["scope"] if rec["granted_scope"] is None else rec["granted_scope"]
            self.access_tokens[access] = {"account": acct, "scope": scope}
            self.refresh_tokens[refresh] = {"account": acct, "scope": scope, "client_id": rec["client_id"]}
            return self._send(reader, 200, json.dumps({
                "token_type": "Bearer", "access_token": access, "refresh_token": refresh,
                "expires_in": 3600, "scope": scope, "id_token": _jwt(claims),
            }).encode())
        if gt == "refresh_token":
            self.refresh_calls += 1
            if self.refresh_gate is not None:
                started, release = self.refresh_gate
                started.set()
                await release.wait()
            if self.next_refresh_error is not None:
                status, err = self.next_refresh_error
                self.next_refresh_error = None
                return self._send(reader, status, json.dumps(err).encode())
            entry = self.refresh_tokens.pop(form.get("refresh_token", ""), None)
            if not entry or form.get("client_id") != entry["client_id"]:
                return self._send(reader, 400, b'{"error":"invalid_grant"}')
            self._seq += 1
            access, refresh = f"access-canary-{self._seq}", f"refresh-canary-{self._seq}"
            self.access_tokens[access] = {"account": entry["account"], "scope": entry["scope"]}
            self.refresh_tokens[refresh] = dict(entry)
            return self._send(reader, 200, json.dumps({
                "token_type": "Bearer", "access_token": access, "refresh_token": refresh, "expires_in": 3600,
            }).encode())
        return self._send(reader, 400, b'{"error":"unsupported_grant_type"}')

    @staticmethod
    def _send(reader: asyncio.StreamReader, status: int, body: bytes):
        reason = {200: "OK", 400: "Bad Request", 401: "Unauthorized", 403: "Forbidden", 404: "Not Found", 503: "Unavailable"}.get(status, "Error")
        reader.feed_data(f"HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode() + body)
        reader.feed_eof()

    def policy(self, configs: dict) -> OutboundPolicy:
        origins = sorted({o for cfg in configs.values() for o in cfg.required_origins()})
        server = self

        async def connect(host, port, *, ssl=None, server_hostname=None):
            reader, wire, headers, body = asyncio.StreamReader(), h11.Connection(h11.SERVER), {}, bytearray()
            method = target = task = None

            class _Writer:
                def write(self, data):
                    wire.receive_data(data)

                async def drain(self):
                    nonlocal method, target, task
                    while True:
                        ev = wire.next_event()
                        if isinstance(ev, h11.Request):
                            method, target = ev.method.decode(), ev.target.decode()
                            headers.update({k.decode().lower(): v.decode() for k, v in ev.headers})
                        elif isinstance(ev, h11.Data):
                            body.extend(ev.data)
                        elif isinstance(ev, h11.EndOfMessage):
                            task = asyncio.create_task(server.handle(method, target, headers, bytes(body), reader))
                            return
                        else:
                            return

                def close(self):
                    if task is not None and not task.done():
                        task.cancel()

            return reader, _Writer()

        return OutboundPolicy(https=origins, resolve=AsyncMock(return_value=[_ADDR]), connect=connect)


@pytest.mark.skipif(not hasattr(panel_flowdash, "RequestIdentityResolver"), reason="Needs FlowDash HTTP identity adapter")
class TestDocumentOAuth(AsyncHTTPTestCase):
    def get_app(self):
        root, self.secret = _setup_panel_auth(self)
        self.path, self.now = root / "flowdash.yaml", 1_700_000_000.0
        self.trail = Mock()
        self.patch.setattr(audit, "trail_for", lambda _: self.trail)
        self.path.write_text(yaml.safe_dump({
            "general": {"admins": ["auth:alice"]},
            "documents": {"project_id": "reports", "storage": str(root / "private"), "image": "a" * 64,
                          "access": {"allow_users": ["alice", "bob"]}},
        }))
        self.routes, self.project = build_project_routes(project=self.path, url_prefix=_PREFIX)
        self.service = self.project.context[DOCUMENT_SERVICE]
        self.fake, self.configs = FakeOAuthServer(lambda: self.now), _configs()
        self.policy = self.fake.policy(self.configs)
        self.oauth = self.service.configure_oauth(self.configs, self.policy, allow_loopback_http=True, clock=lambda: self.now)
        command = LumenServe(argparse.ArgumentParser())
        command._documents = self.service
        args = parse(str(self.path), "--prefix", _PREFIX)
        with patch.object(Serve, "customize_kwargs", return_value={"extra_patterns": []}):
            patterns = command.customize_kwargs(args, {})["extra_patterns"]
        assert len(document_patterns(self.service)) == 2
        self.context = ApplicationContext(Application(), io_loop=self.io_loop)
        self.alice_cookie, self.alice = self.bind_user("alice")
        self.bob_cookie, self.bob = self.bind_user("bob")
        command._flowdash_apps = build_applications(self.routes)
        app = BokehTornado(command.customize_applications(args, {}), prefix=_PREFIX, cookie_secret=self.secret,
                           auth_provider=OAuthProvider(), extra_patterns=patterns)
        _match_subpath_routes_last(app)
        _destroy_served_sessions(self, app)
        return app

    def bind_user(self, user: str, *, key: str | None = None, age: int = 0):
        cookie = _login(user, self.secret, age=age)
        req = HTTPServerRequest(start_line=RequestStartLine("GET", f"{_PREFIX}/", "HTTP/1.1"), headers=HTTPHeaders({"Host": "localhost", "Cookie": cookie}))
        session = self.io_loop.run_sync(lambda: self.context.create_session_if_needed(key or user, req))
        self.addCleanup(lambda: None if session.destroyed else session.destroy())
        with set_curdoc(session.document):
            app = self.routes["/"]()
            self.addCleanup(app.store.close)
            self.addCleanup(app.editor.dispose)
        return cookie, app.editor.context[DOCUMENT_SESSION]

    def origin(self) -> str:
        return self.get_url("").rstrip("/")

    def callback_path(self, provider: str) -> str:
        return f"{_PREFIX}/lumen/documents/oauth/{provider}/callback"

    def connect(self, handle, cookie: str, provider: str, *, mode=None, collection=None, ref=None, override_nonce=None):
        start = handle.begin_oauth(provider, origin=self.origin(), mode=mode, collection=collection, ref=ref)
        code, state = self.fake.authorize(start.authorize_url, provider=provider, override_nonce=override_nonce)
        resp = self.fetch(f"{self.callback_path(provider)}?code={code}&state={state}", headers={"Cookie": cookie}, follow_redirects=False)
        return start, code, state, resp

    async def aconnect(self, handle, cookie: str, provider: str, *, collection=None, ref=None):
        start = handle.begin_oauth(provider, origin=self.origin(), collection=collection, ref=ref)
        code, state = self.fake.authorize(start.authorize_url, provider=provider)
        resp = await self.http_client.fetch(
            self.get_url(f"{self.callback_path(provider)}?code={code}&state={state}"),
            headers={"Cookie": cookie}, follow_redirects=False, raise_error=False,
        )
        return start, code, state, resp

    def test_google_and_microsoft_pkce_capabilities_and_log_scrub(self):
        records: list[str] = []

        class _Capture(logging.Handler):
            def emit(self, record):
                records.append(self.format(record))

        capture, loggers = _Capture(), [logging.getLogger(n) for n in ("", "tornado.access", "tornado.general", "tornado.application")]
        for log in loggers:
            log.addHandler(capture)
        self.addCleanup(lambda: [log.removeHandler(capture) for log in loggers])

        start_g, code_g, state_g, resp_g = self.connect(self.alice, self.alice_cookie, GOOGLE)
        assert resp_g.code == 303 and resp_g.headers["Location"] == f"{_PREFIX}/data/documents"
        assert resp_g.headers["Cache-Control"] == "private, no-store" and resp_g.headers["Referrer-Policy"] == "no-referrer"
        assert resp_g.headers["X-Content-Type-Options"] == "nosniff" and "frame-ancestors 'none'" in resp_g.headers["Content-Security-Policy"]
        start_ms, code_ms, state_ms, resp_ms = self.connect(self.alice, self.alice_cookie, MICROSOFT)
        assert resp_ms.code == 303

        grants = {g["provider"]: g for g in self.alice.oauth_grants()}
        assert grants[GOOGLE]["capabilities"]["mode"] == MODE_RECURSIVE and grants[GOOGLE]["capabilities"]["folder_sync"] is True
        assert grants[MICROSOFT]["capabilities"]["mode"] == MODE_RECURSIVE and grants[MICROSOFT]["capabilities"]["change_feed"] is True

        with self.service._store.transaction() as db:
            dump = "\n".join(db.iterdump())
        assert not hasattr(self.alice, "bind_oauth")
        handle = self.service.bind_oauth(self.alice, grants[GOOGLE]["collection_id"], grants[GOOGLE]["source_id"])
        token = self.io_loop.run_sync(handle.access_token)
        redacted = redact_spec({"document_oauth": {"access_token": token, "client_secret": _GOOGLE_SECRET}})
        sinks = "\n".join([*records, dump, json.dumps(grants), repr(start_g), repr(start_ms), repr(handle),
                           repr(self.configs[GOOGLE]), repr(self.trail.mock_calls), repr(redacted)])
        for val in (code_g, code_ms, state_g, state_ms, token, _GOOGLE_SECRET, _MS_SECRET, "g-sub-alice", "ms-sub-alice", "refresh-canary", "sig-canary-idtoken"):
            assert val not in sinks
        assert "secretcode" not in scrub_oauth_text("GET /cb?code=secretcode&state=secretstate Bearer tok123")
        rec = logging.LogRecord("x", logging.INFO, "", 0, "cb?code=%s Bearer %s", ("secretcode", "tok123"), None)
        assert OAuthLogFilter().filter(rec) and "secretcode" not in rec.getMessage() and "tok123" not in rec.getMessage()

    def test_picker_capability_constrains_discovery_and_disables_folder_ops(self):
        self.fake.next_scope[GOOGLE] = f"openid email {GOOGLE_PICKER_SCOPE}"
        assert self.connect(self.alice, self.alice_cookie, GOOGLE)[3].code == 303
        grant, = self.alice.oauth_grants()
        caps = grant["capabilities"]
        assert caps["mode"] == MODE_PICKER and caps["picker_only"] is True and caps["folder_sync"] is False
        assert set(caps["disabled_operations"]) == {"folder_sync", "recursive_listing", "change_feed"}
        assert self.alice.set_oauth_picker_items(grant["collection_id"], grant["source_id"], ["file-1"])["capabilities"]["selected_count"] == 1
        handle = self.service.bind_oauth(self.alice, grant["collection_id"], grant["source_id"])

        class _FakeDrive:
            source_id = grant["source_id"]

            async def list_page(self, cursor, limit):
                return Listing((RemoteItem("file-1", "Allowed.pdf", 4, "application/pdf", "v1"),
                                RemoteItem("file-2", "Unapproved.pdf", 4, "application/pdf", "v1")), cursor="next")

            async def stat(self, item):
                return item

            async def stream(self, item, max_bytes):
                yield b"data-too-long"

            async def changes(self, cursor, limit):
                return Listing((), complete=True), ()

        wrapped = handle.wrap(_FakeDrive())
        for check in (wrapped.require_folder_sync, wrapped.require_recursive_listing,
                      lambda: self.io_loop.run_sync(lambda: wrapped.changes(None, 10)),
                      lambda: self.io_loop.run_sync(lambda: wrapped.list_page("cursor-1", 10))):
            with pytest.raises(DocumentError, match="disabled"):
                check()
        listing = self.io_loop.run_sync(lambda: wrapped.list_page(None, 10))
        assert [i.external_id for i in listing.items] == ["file-1"] and listing.complete is True
        allowed = RemoteItem("file-1", "Allowed.pdf", 4, "application/pdf", "v1")
        with pytest.raises(DocumentError, match="transfer policy"):
            self.io_loop.run_sync(lambda: anext(wrapped.stream(allowed, 4)))
        unapproved = RemoteItem("file-2", "Unapproved.pdf", 4, "application/pdf", "v1")
        with pytest.raises(PermissionError):
            self.io_loop.run_sync(lambda: wrapped.stat(unapproved))
        with pytest.raises(PermissionError):
            self.io_loop.run_sync(lambda: anext(wrapped.stream(unapproved, 10)))

        # Write scopes are refused fail-closed.
        self.fake.next_scope[GOOGLE] = "openid email https://www.googleapis.com/auth/drive"
        assert self.connect(self.alice, self.alice_cookie, GOOGLE)[3].code == 403
        self.fake.next_scope[MICROSOFT] = "openid profile email offline_access Files.ReadWrite"
        assert self.connect(self.alice, self.alice_cookie, MICROSOFT)[3].code == 403

    def test_replay_expiry_wrong_session_provider_prefix_and_identity_switches(self):
        _, code, state, first = self.connect(self.alice, self.alice_cookie, GOOGLE)
        assert first.code == 303
        assert self.fetch(f"{self.callback_path(GOOGLE)}?code={code}&state={state}", headers={"Cookie": self.alice_cookie}).code == 403

        calls_before = self.fake.token_calls
        start = self.alice.begin_oauth(GOOGLE, origin=self.origin())
        code, state = self.fake.authorize(start.authorize_url, provider=GOOGLE)
        self.now += 600
        assert self.fetch(f"{self.callback_path(GOOGLE)}?code={code}&state={state}", headers={"Cookie": self.alice_cookie}).code == 403
        assert self.fake.token_calls == calls_before

        # Wrong user, different browser login cookie, and closed session all fail.
        alice2_cookie, _ = self.bind_user("alice", key="alice-2", age=10)
        for bad_cookie in (self.bob_cookie, alice2_cookie):
            s = self.alice.begin_oauth(GOOGLE, origin=self.origin())
            c, st = self.fake.authorize(s.authorize_url, provider=GOOGLE)
            assert self.fetch(f"{self.callback_path(GOOGLE)}?code={c}&state={st}", headers={"Cookie": bad_cookie}).code == 403
        alice3_cookie, alice3 = self.bind_user("alice", key="alice-3", age=20)
        s = alice3.begin_oauth(GOOGLE, origin=self.origin())
        c, st = self.fake.authorize(s.authorize_url, provider=GOOGLE)
        alice3.close()
        assert self.fetch(f"{self.callback_path(GOOGLE)}?code={c}&state={st}", headers={"Cookie": alice3_cookie}).code == 403

        # Wrong provider, missing/wrong prefix, spoofed Origin, duplicate params and unauthenticated.
        s = self.alice.begin_oauth(GOOGLE, origin=self.origin())
        c, st = self.fake.authorize(s.authorize_url, provider=GOOGLE)
        assert self.fetch(f"{self.callback_path(MICROSOFT)}?code={c}&state={st}", headers={"Cookie": self.alice_cookie}).code == 403
        assert self.fetch(f"/lumen/documents/oauth/google/callback?code={c}&state={st}", headers={"Cookie": self.alice_cookie}).code == 404
        assert self.fetch(f"/other/lumen/documents/oauth/google/callback?code={c}&state={st}", headers={"Cookie": self.alice_cookie}).code == 404
        assert self.fetch(f"{self.callback_path(GOOGLE)}?code={c}&state={st}", headers={"Cookie": self.alice_cookie, "Origin": "https://evil.invalid"}).code == 404
        assert self.fetch(f"{self.callback_path(GOOGLE)}?code={c}&state={st}&state=x", headers={"Cookie": self.alice_cookie}).code == 403
        assert self.fetch(f"{self.callback_path(GOOGLE)}?code={c}&state={st}").code == 404

        # Callbacks cannot switch app, tenant, issuer, hosted domain, userinfo subject or nonce.
        for provider, mutate in (
            (MICROSOFT, lambda: self.fake.next_account[MICROSOFT].update({"aud": "other-app"})),
            (MICROSOFT, lambda: self.fake.next_account[MICROSOFT].update({"tid": _OTHER_TENANT})),
            (MICROSOFT, lambda: self.fake.next_account[MICROSOFT].update({"iss": "https://evil.example.org/v2.0"})),
            (GOOGLE, lambda: self.fake.next_account[GOOGLE].update({"hd": "other.org"})),
            (GOOGLE, lambda: setattr(self.fake, "next_userinfo_sub", "someone-else")),
        ):
            self.fake.next_account, self.fake.next_userinfo_sub = _default_accounts(), None
            mutate()
            assert self.connect(self.alice, self.alice_cookie, provider)[3].code == 403
        self.fake.next_userinfo_sub = None
        assert self.connect(self.alice, self.alice_cookie, GOOGLE, override_nonce="wrong-nonce")[3].code == 403

    @gen_test(timeout=15)
    async def test_concurrent_refresh_and_rotation_race_across_workers(self):
        assert (await self.aconnect(self.alice, self.alice_cookie, MICROSOFT))[3].code == 303
        grant, = self.alice.oauth_grants()
        col, ref = grant["collection_id"], grant["source_id"]
        store_a = SQLiteStore(self.service._config.storage, "reports", lambda *_: Access("alice", write=True))
        store_b = SQLiteStore(self.service._config.storage, "reports", lambda *_: Access("alice", write=True))
        worker_a = OAuthConnections(store_a, self.project, self.configs, self.policy, allow_loopback_http=True, clock=lambda: self.now)
        worker_b = OAuthConnections(store_b, self.project, self.configs, self.policy, allow_loopback_http=True, clock=lambda: self.now)
        handle_a, handle_b = worker_a.bind(store_a, col, ref), worker_b.bind(store_b, col, ref)

        self.now += 4000
        started, release = asyncio.Event(), asyncio.Event()
        self.fake.refresh_gate = (started, release)
        task_a = asyncio.create_task(handle_a.access_token())
        await started.wait()
        task_b, task_a2 = asyncio.create_task(handle_b.access_token()), asyncio.create_task(handle_a.access_token())
        await asyncio.sleep(0.05)
        release.set()
        tokens = await asyncio.gather(task_a, task_b, task_a2)
        self.fake.refresh_gate = None
        assert self.fake.refresh_calls == 1 and len(set(tokens)) == 1

    @gen_test(timeout=15)
    async def test_refresh_failure_reconnect_mismatch_and_verified_reconnect(self):
        assert (await self.aconnect(self.alice, self.alice_cookie, MICROSOFT))[3].code == 303
        grant, = self.alice.oauth_grants()
        col, ref = grant["collection_id"], grant["source_id"]
        handle = self.service.bind_oauth(self.alice, col, ref)

        # Transient 503 preserves credentials; invalid_grant revokes and purges them.
        self.now += 4000
        self.fake.next_refresh_error = (503, {"error": "temporarily_unavailable"})
        with pytest.raises(TransientError):
            await handle.access_token()
        assert (await handle.access_token()).startswith("access-canary-")

        self.now += 4000
        self.fake.next_refresh_error = (400, {"error": "invalid_grant"})
        with pytest.raises(OAuthRevoked):
            await handle.access_token()
        assert self.alice.oauth_grants()[0]["state"] == "revoked"
        with self.service._store.transaction() as db:
            assert db.execute("SELECT sealed FROM document_oauth_grants WHERE ref=?", (ref,)).fetchone()[0] is None
        with pytest.raises(OAuthRevoked):
            await handle.access_token()

        # Reconnect mismatch (different subject or tenant) stays revoked; same account restores access.
        for bad in ({"sub": "ms-sub-other", "tid": _TENANT}, {"sub": "ms-sub-alice", "tid": _OTHER_TENANT}):
            self.fake.next_account[MICROSOFT].update(bad)
            assert (await self.aconnect(self.alice, self.alice_cookie, MICROSOFT, collection=col, ref=ref))[3].code == 403
            assert self.alice.oauth_grants()[0]["state"] == "revoked"
        self.fake.next_account[MICROSOFT].update({"sub": "ms-sub-alice", "tid": _TENANT})
        assert (await self.aconnect(self.alice, self.alice_cookie, MICROSOFT, collection=col, ref=ref))[3].code == 303
        assert self.alice.oauth_grants()[0]["state"] == "active" and (await handle.access_token()).startswith("access-canary-")

    @gen_test(timeout=15)
    async def test_disconnect_while_reading_and_during_in_flight_refresh(self):
        assert (await self.aconnect(self.alice, self.alice_cookie, GOOGLE))[3].code == 303
        grant, = self.alice.oauth_grants()
        col, ref = grant["collection_id"], grant["source_id"]
        handle = self.service.bind_oauth(self.alice, col, ref)

        started, release = asyncio.Event(), asyncio.Event()
        self.fake.stream_gate, received = (started, release), bytearray()

        async def read_stream():
            async with handle.open("GET", "https://www.googleapis.com/api/files/1") as (_, _, chunks):
                async for chunk in chunks:
                    received.extend(chunk)

        reader_task = asyncio.create_task(read_stream())
        await started.wait()
        await asyncio.sleep(0.02)
        await self.alice.disconnect_oauth(col, ref)
        release.set()
        with pytest.raises(OAuthRevoked):
            await reader_task
        self.fake.stream_gate = None
        assert b"chunk-two" not in received and self.fake.revoked

        assert (await self.aconnect(self.alice, self.alice_cookie, GOOGLE, collection=col, ref=ref))[3].code == 303
        self.now += 4000
        r_start, r_rel = asyncio.Event(), asyncio.Event()
        self.fake.refresh_gate = (r_start, r_rel)
        refresh_task = asyncio.create_task(handle.access_token())
        await r_start.wait()
        await self.alice.disconnect_oauth(col, ref)
        r_rel.set()
        with pytest.raises(OAuthRevoked):
            await refresh_task
        self.fake.refresh_gate = None
        with self.service._store.transaction() as db:
            row = db.execute("SELECT state, sealed FROM document_oauth_grants WHERE ref=?", (ref,)).fetchone()
            assert row["state"] == "disconnected" and row["sealed"] is None

    def test_cross_user_and_admin_list_search_pdf_denial_and_background_isolation(self):
        self.fake.next_account[GOOGLE]["sub"] = "g-sub-bob"
        assert self.connect(self.bob, self.bob_cookie, GOOGLE)[3].code == 303
        grant, = self.bob.oauth_grants()
        col, ref = grant["collection_id"], grant["source_id"]

        bob_store = self.bob._delegated_store()
        assert self.bob.access(col).delegated is True and self.bob.access(col).collection.assistant is False
        self.bob.set_policy(col, Policy(assistant=True))
        assert self.bob.access(col).collection.assistant is True
        with pytest.raises(DocumentError):
            self.bob.set_policy(col, Policy(readers=frozenset({"alice"}), assistant=True))
        with pytest.raises(DocumentError):
            self.alice.access(col)
        with pytest.raises(DocumentError):
            self.alice.set_policy(col, Policy(assistant=False))
        version = PassageIndex(bob_store).publish(
            bob_store.prepare(col, "drive-file-1"), BytesIO(_PDF), title="Bob Private Plan.pdf",
            parser_profile=self.service._config.launcher.profile,
            extract=lambda _data, ver: [page(ver, "Q4 confidential earnings 42.5", 1)],
        )

        # Admin Alice cannot list, search, read PDF ranges, inspect grants, bind or disconnect Bob's collection.
        assert [d.title for d in self.bob.list()] == ["Bob Private Plan.pdf"]
        assert self.alice.list() == () and self.alice.oauth_grants() == []
        with IndexedLibrary(PassageIndex(self.bob._store)) as bob_lib:
            assert self.io_loop.run_sync(lambda: bob_lib.search("confidential", None)).hits
        with IndexedLibrary(PassageIndex(self.alice._store)) as alice_lib:
            assert not self.io_loop.run_sync(lambda: alice_lib.search("confidential", None)).hits
            assert not self.io_loop.run_sync(lambda: alice_lib.search("confidential", (version.document_id,))).hits
        pdf_url = f"{_PREFIX}/lumen/documents/{version.document_id}/versions/{version.version}/content"
        assert self.fetch(pdf_url, headers={"Cookie": self.bob_cookie, "Range": "bytes=0-4"}).body == b"%PDF-"
        assert self.fetch(pdf_url, headers={"Cookie": self.alice_cookie, "Range": "bytes=0-4"}).code == 404
        for forbidden in (
            lambda: self.service.bind_oauth(self.alice, col, ref),
            lambda: self.io_loop.run_sync(lambda: self.alice.disconnect_oauth(col, ref)),
            lambda: self.alice.begin_oauth(GOOGLE, origin=self.origin(), collection=col, ref=ref),
        ):
            with pytest.raises(ConnectionDenied):
                forbidden()
        with pytest.raises(DocumentError):
            self.service._background_job(col, self.service._config)
        assert col not in self.service._due()[1]

        # Disconnect while reading PDF chunks immediately stops the stream and hides Bob's collection.
        reads, orig_read = [], documents_routes._read

        def slow_read(path, size, start, length):
            reads.append(length)
            if len(reads) == 2:
                self.oauth._revoke_local(bob_store, col, ref, state="disconnected")
            return orig_read(path, size, start, length)

        self.patch.setattr(documents_routes, "_read", slow_read)
        received = bytearray()
        with pytest.raises(HTTPStreamClosedError):
            self.fetch(pdf_url, headers={"Cookie": self.bob_cookie}, streaming_callback=received.extend)
        assert len(reads) == 2 and received == _PDF[:reads[0]]
        assert self.fetch(pdf_url, headers={"Cookie": self.bob_cookie}).code == 404 and self.bob.list() == ()
        with IndexedLibrary(PassageIndex(self.bob._store)) as bob_lib:
            assert not self.io_loop.run_sync(lambda: bob_lib.search("confidential", None)).hits

    @gen_test(timeout=15)
    async def test_concurrent_callback_replay_and_origin_allowlist(self):
        start = self.alice.begin_oauth(GOOGLE, origin=self.origin())
        code, state = self.fake.authorize(start.authorize_url, provider=GOOGLE)
        url = self.get_url(f"{self.callback_path(GOOGLE)}?code={code}&state={state}")
        r1, r2 = await asyncio.gather(
            self.http_client.fetch(url, headers={"Cookie": self.alice_cookie}, follow_redirects=False, raise_error=False),
            self.http_client.fetch(url, headers={"Cookie": self.alice_cookie}, follow_redirects=False, raise_error=False),
        )
        assert sorted([r1.code, r2.code]) == [303, 403]
        self.service.configure_oauth(self.configs, self.policy, callback_origins=["https://docs.example.org"], clock=lambda: self.now)
        with pytest.raises(ConnectionDenied):
            self.alice.begin_oauth(GOOGLE, origin="https://other.example.org")
        assert self.alice.begin_oauth(GOOGLE, origin="https://docs.example.org").provider == GOOGLE

    def test_malformed_host_port_wrong_prefix_and_callback_exception_never_leak_logs(self):
        records: list[str] = []

        class _Capture(logging.Handler):
            def emit(self, record):
                records.append(self.format(record))

        capture, loggers = _Capture(), [logging.getLogger(n) for n in ("", "tornado.access", "tornado.general", "tornado.application")]
        for log in loggers:
            log.addHandler(capture)
        self.addCleanup(lambda: [log.removeHandler(capture) for log in loggers])

        leaks = ("LEAKED_CODE_999", "LEAKED_STATE_999", "LEAKED_CODE_888", "LEAKED_STATE_888", "LEAKED_CODE_777", "LEAKED_STATE_777")
        for bad_host in ("localhost:99999", "localhost:abc"):
            resp = self.fetch(
                f"{self.callback_path(GOOGLE)}?code=LEAKED_CODE_999&state=LEAKED_STATE_999",
                headers={"Cookie": self.alice_cookie, "Host": bad_host},
            )
            assert resp.code == 404
        assert self.fetch(
            "/lumen/documents/oauth/google/callback?code=LEAKED_CODE_888&state=LEAKED_STATE_888",
            headers={"Cookie": self.alice_cookie},
        ).code == 404
        assert self.fetch(
            f"{_PREFIX}/lumen/documents/oauth/unknown/callback?code=LEAKED_CODE_888&state=LEAKED_STATE_888",
            headers={"Cookie": self.alice_cookie},
        ).code == 404

        with patch.object(self.service, "complete_oauth", side_effect=RuntimeError("boom")):
            resp = self.fetch(
                f"{self.callback_path(GOOGLE)}?code=LEAKED_CODE_777&state=LEAKED_STATE_777",
                headers={"Cookie": self.alice_cookie},
            )
            assert resp.code == 500
        logged = "\n".join(records)
        for canary in leaks:
            assert canary not in logged

    @gen_test(timeout=15)
    async def test_refresh_fencing_picker_update_stale_revocation_and_cancellation(self):
        # 1. Concurrent set_picker_items during an in-flight refresh keeps both rotated token and picker items.
        self.fake.next_scope[GOOGLE] = f"openid email {GOOGLE_PICKER_SCOPE}"
        assert (await self.aconnect(self.alice, self.alice_cookie, GOOGLE))[3].code == 303
        grant, = self.alice.oauth_grants()
        col, ref = grant["collection_id"], grant["source_id"]
        handle = self.service.bind_oauth(self.alice, col, ref)

        self.now += 4000
        r_start, r_rel = asyncio.Event(), asyncio.Event()
        self.fake.refresh_gate = (r_start, r_rel)
        refresh_task = asyncio.create_task(handle.access_token())
        await r_start.wait()
        assert self.alice.set_oauth_picker_items(col, ref, ["file-1", "file-2"])["capabilities"]["selected_count"] == 2
        r_rel.set()
        new_token = await refresh_task
        self.fake.refresh_gate = None
        assert new_token.startswith("access-canary-")
        assert handle.capabilities().selected_items == ("file-1", "file-2")
        with self.service._store.transaction() as db:
            row = db.execute("SELECT state, refresh_owner FROM document_oauth_grants WHERE ref=?", (ref,)).fetchone()
            assert row["state"] == "active" and row["refresh_owner"] is None

        # 2. Stale invalid_grant after disconnect + verified reconnect does not wipe the reconnected grant.
        self.now += 4000
        r_start2, r_rel2 = asyncio.Event(), asyncio.Event()
        self.fake.refresh_gate = (r_start2, r_rel2)
        self.fake.next_refresh_error = (400, {"error": "invalid_grant"})
        stale_task = asyncio.create_task(handle.access_token())
        await r_start2.wait()
        await self.alice.disconnect_oauth(col, ref)
        self.fake.next_scope[GOOGLE] = f"openid email {GOOGLE_PICKER_SCOPE}"
        assert (await self.aconnect(self.alice, self.alice_cookie, GOOGLE, collection=col, ref=ref))[3].code == 303
        r_rel2.set()
        with pytest.raises(OAuthRevoked):
            await stale_task
        self.fake.refresh_gate = None
        assert self.alice.oauth_grants()[0]["state"] == "active"
        assert (await handle.access_token()).startswith("access-canary-")

        # 3. CancelledError during refresh immediately releases the SQLite refresh lease.
        self.now += 4000
        r_start3, r_rel3 = asyncio.Event(), asyncio.Event()
        self.fake.refresh_gate = (r_start3, r_rel3)
        cancel_task = asyncio.create_task(handle.access_token())
        await r_start3.wait()
        cancel_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancel_task
        self.fake.refresh_gate = None
        with self.service._store.transaction() as db:
            row = db.execute("SELECT refresh_owner, refresh_expires FROM document_oauth_grants WHERE ref=?", (ref,)).fetchone()
            assert row["refresh_owner"] is None and row["refresh_expires"] is None
        assert (await handle.access_token()).startswith("access-canary-")

    @gen_test(timeout=15)
    async def test_grant_handle_open_401_retry_vs_403_and_invalid_args(self):
        assert (await self.aconnect(self.alice, self.alice_cookie, MICROSOFT))[3].code == 303
        grant, = self.alice.oauth_grants()
        col, ref = grant["collection_id"], grant["source_id"]
        handle = self.service.bind_oauth(self.alice, col, ref)
        url = "https://graph.microsoft.com/api/files/1"

        # Invalid method and case-insensitive Authorization headers are rejected without revoking or refreshing.
        calls_before = self.fake.refresh_calls
        for method, hdrs in (("POST", None), ("GET", {"authorization": "Bearer x"}), ("GET", {"Authorization": "Bearer x"})):
            with pytest.raises(ConnectionDenied):
                async with handle.open(method, url, headers=hdrs):
                    pass
        assert self.fake.refresh_calls == calls_before and self.alice.oauth_grants()[0]["state"] == "active"

        # Single-item 403 Forbidden raises ConnectionDenied without refreshing or revoking the grant.
        self.fake.next_api_statuses = [403]
        with pytest.raises(ConnectionDenied) as exc:
            async with handle.open("GET", url):
                pass
        assert not isinstance(exc.value, OAuthRevoked)
        assert self.fake.refresh_calls == calls_before and self.alice.oauth_grants()[0]["state"] == "active"

        # 401 -> force_refresh -> 200 succeeds with one refresh.
        self.fake.next_api_statuses = [401, 200]
        async with handle.open("GET", url) as (status, _, chunks):
            body = b"".join([c async for c in chunks])
        assert status == 200 and body == b"authorized-payload"
        assert self.fake.refresh_calls == calls_before + 1 and self.alice.oauth_grants()[0]["state"] == "active"

        # 401 -> force_refresh -> 401 revokes the grant.
        self.fake.next_api_statuses = [401, 401]
        with pytest.raises(OAuthRevoked):
            async with handle.open("GET", url):
                pass
        assert self.alice.oauth_grants()[0]["state"] == "revoked"

    @gen_test(timeout=15)
    async def test_reconnect_allows_republish_under_wall_clock_retention(self):
        self.now = time.time()
        self.fake.next_account[GOOGLE]["sub"] = "g-sub-bob"
        assert (await self.aconnect(self.bob, self.bob_cookie, GOOGLE))[3].code == 303
        grant, = self.bob.oauth_grants()
        col, ref = grant["collection_id"], grant["source_id"]
        self.bob.set_policy(col, Policy(assistant=True))
        bob_store = self.bob._delegated_store()
        PassageIndex(bob_store).publish(
            bob_store.prepare(col, "drive-file-1"), BytesIO(_PDF), title="Before Disconnect.pdf",
            parser_profile=self.service._config.launcher.profile,
            extract=lambda _data, ver: [page(ver, "before disconnect", 1)],
        )
        await self.bob.disconnect_oauth(col, ref)
        with self.service._store.transaction() as db:
            row = db.execute("SELECT deleted_at, expires_at FROM documents WHERE collection_id=?", (col,)).fetchone()
            assert row["deleted_at"] is not None and row["expires_at"] > time.time()
        assert (await self.aconnect(self.bob, self.bob_cookie, GOOGLE, collection=col, ref=ref))[3].code == 303
        republished = PassageIndex(bob_store).publish(
            bob_store.prepare(col, "drive-file-1"), BytesIO(_PDF), title="After Reconnect.pdf",
            parser_profile=self.service._config.launcher.profile,
            extract=lambda _data, ver: [page(ver, "after reconnect", 1)],
        )
        assert [d.title for d in self.bob.list()] == ["After Reconnect.pdf"]
        assert republished.document_id

    def test_feature_detection_without_resolver(self):
        self.patch.delattr(panel_flowdash, "RequestIdentityResolver")
        self.service.capture_gate(_PREFIX)
        assert document_patterns(self.service) == []
        _, session = self.bind_user("alice", key="no-resolver", age=30)
        assert session.oauth_providers == ()
        with pytest.raises(ConnectionDenied):
            session.begin_oauth(GOOGLE, origin=self.origin())


@pytest.mark.skipif(not hasattr(flowdash_users, "mount_gate"), reason="Needs FlowDash mounts")
class TestMountedDocumentOAuth(AsyncHTTPTestCase):
    """Wrong-project / cross-mount isolation for OAuth PKCE callbacks."""

    def get_app(self):
        root, self.secret = _setup_panel_auth(self)
        self.now, self.configs = 1_700_000_000.0, _configs()
        self.fake = FakeOAuthServer(lambda: self.now)
        self.policy, self.cookie = self.fake.policy(self.configs), _login("alice", self.secret)
        self.context = ApplicationContext(Application(), io_loop=self.io_loop)
        self.mounts, routes, patterns = {}, {}, []
        for mount in ("/a", "/b"):
            path = root / mount.strip("/") / "flowdash.yaml"
            path.parent.mkdir()
            path.write_text(yaml.safe_dump({
                "general": {"admins": ["auth:alice"]},
                "documents": {"project_id": path.parent.name, "storage": str(path.parent / "private"),
                              "image": "a" * 64, "access": {"allow_users": ["alice"]}},
            }))
            mounted, project = build_project_routes(project=path, url_prefix="/team", mount=mount)
            service = project.context[DOCUMENT_SERVICE]
            service.configure_oauth(self.configs, self.policy, allow_loopback_http=True, clock=lambda: self.now)
            routes.update(mounted)
            patterns.extend(document_patterns(service))
            req = HTTPServerRequest(start_line=RequestStartLine("GET", f"/team{mount}/", "HTTP/1.1"), headers=HTTPHeaders({"Host": "localhost", "Cookie": self.cookie}))
            sess = self.io_loop.run_sync(lambda m=mount, r=req: self.context.create_session_if_needed(f"alice-{m}", r))
            self.addCleanup(lambda s=sess: None if s.destroyed else s.destroy())
            with set_curdoc(sess.document):
                app = mounted[mount]()
                self.addCleanup(app.store.close)
                self.addCleanup(app.editor.dispose)
            self.mounts[mount] = app.editor.context[DOCUMENT_SESSION]
        command = LumenServe(argparse.ArgumentParser())
        command._flowdash_apps = build_applications(routes)
        app = BokehTornado(command.customize_applications(parse(str(root / "a" / "flowdash.yaml"), "--prefix", "/team"), {}),
                           prefix="/team", cookie_secret=self.secret, auth_provider=OAuthProvider(), extra_patterns=patterns)
        _match_subpath_routes_last(app)
        _destroy_served_sessions(self, app)
        return app

    def test_state_bound_to_project_and_mount(self):
        origin = self.get_url("").rstrip("/")
        start = self.mounts["/a"].begin_oauth(GOOGLE, origin=origin)
        code, state = self.fake.authorize(start.authorize_url, provider=GOOGLE)
        assert self.fetch(f"/team/b/lumen/documents/oauth/google/callback?code={code}&state={state}", headers={"Cookie": self.cookie}).code == 403
        start2 = self.mounts["/a"].begin_oauth(GOOGLE, origin=origin)
        code2, state2 = self.fake.authorize(start2.authorize_url, provider=GOOGLE)
        ok = self.fetch(f"/team/a/lumen/documents/oauth/google/callback?code={code2}&state={state2}", headers={"Cookie": self.cookie}, follow_redirects=False)
        assert ok.code == 303 and ok.headers["Location"] == "/team/a/data/documents"
        assert len(self.mounts["/a"].oauth_grants()) == 1 and self.mounts["/b"].oauth_grants() == []


def test_oauth_env_configuration_and_origin_validation(tmp_path, monkeypatch):
    providers, origins = oauth_providers_from_env({
        "LUMEN_DOCUMENT_GOOGLE_CLIENT_ID": "g-client", "LUMEN_DOCUMENT_GOOGLE_CLIENT_SECRET": "g-secret",
        "LUMEN_DOCUMENT_GOOGLE_MODE": MODE_PICKER, "LUMEN_DOCUMENT_MICROSOFT_CLIENT_ID": "ms-client",
        "LUMEN_DOCUMENT_MICROSOFT_TENANT": _TENANT, "LUMEN_DOCUMENT_MICROSOFT_SHAREPOINT": "true",
        "LUMEN_DOCUMENT_OAUTH_CALLBACK_ORIGINS": "https://docs.example.org",
    })
    assert providers[GOOGLE].mode == MODE_PICKER and GOOGLE_PICKER_SCOPE in providers[GOOGLE].requested_scopes
    assert {MICROSOFT_READONLY_SCOPE, MICROSOFT_SHAREPOINT_SCOPE} <= set(providers[MICROSOFT].requested_scopes)
    assert origins == ("https://docs.example.org",)
    with pytest.raises(ValueError):
        oauth_providers_from_env({"LUMEN_DOCUMENT_MICROSOFT_CLIENT_ID": "ms-client"})
    for bad_tenant in ("common", "consumers", "contoso.onmicrosoft.com", _CONSUMER_TENANT):
        with pytest.raises(ValueError):
            oauth_providers_from_env({"LUMEN_DOCUMENT_MICROSOFT_CLIENT_ID": "ms-client", "LUMEN_DOCUMENT_MICROSOFT_TENANT": bad_tenant})
    with pytest.raises(ConnectionDenied):
        oauth_providers_from_env({"LUMEN_DOCUMENT_OAUTH_CALLBACK_ORIGINS": "http://docs.example.org"})

    # Under organizations, consumer MSA tenant GUID is refused while a real org GUID succeeds.
    org_cfg = microsoft_oauth_config("ms-client", "organizations")
    now = 1_700_000_000.0
    consumer_jwt = _jwt({
        "nonce": "n1", "aud": "ms-client", "sub": "u1", "exp": now + 600,
        "tid": _CONSUMER_TENANT, "iss": f"https://login.microsoftonline.com/{_CONSUMER_TENANT}/v2.0",
    })
    with pytest.raises(ConnectionDenied):
        verify_id_token(org_cfg, consumer_jwt, expected_nonce="n1", now=now)
    org_jwt = _jwt({
        "nonce": "n1", "aud": "ms-client", "sub": "u1", "exp": now + 600,
        "tid": _TENANT, "iss": f"https://login.microsoftonline.com/{_TENANT}/v2.0",
    })
    assert verify_id_token(org_cfg, org_jwt, expected_nonce="n1", now=now).tenant == _TENANT

    # RemoteDocuments oauth_policy does not mix in Web PDF HTTPS origins.
    monkeypatch.setenv("LUMEN_DOCUMENT_HTTPS_ORIGINS", "https://pdf.example.org")
    monkeypatch.setenv("LUMEN_DOCUMENT_GOOGLE_CLIENT_ID", "g-client")
    monkeypatch.delenv("LUMEN_DOCUMENT_MICROSOFT_CLIENT_ID", raising=False)
    monkeypatch.delenv("LUMEN_DOCUMENT_MICROSOFT_TENANT", raising=False)
    store = SQLiteStore(tmp_path / "store", "proj", lambda *_: Access("alice", write=True))
    remotes = RemoteDocuments(store, Mock())
    assert remotes.oauth is not None
    with pytest.raises(ConnectionDenied):
        remotes.oauth._policy.transport("https://pdf.example.org")

    # Invalid OAuth env config surfaces an explicit OAuth environment problem on startup.
    monkeypatch.setenv("LUMEN_DOCUMENT_MICROSOFT_CLIENT_ID", "ms-client")
    monkeypatch.setenv("LUMEN_DOCUMENT_MICROSOFT_TENANT", "contoso.onmicrosoft.com")
    cfg_path = tmp_path / "flowdash.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "general": {"admins": ["auth:alice"]},
        "documents": {"project_id": "proj", "storage": str(tmp_path / "priv"), "image": "a" * 64,
                      "access": {"allow_users": ["alice"]}},
    }))
    from lumen.flowdash.documents import load_document_project
    from lumen.flowdash.project import parse_project

    proj = parse_project(cfg_path.read_text(), cfg_path, lazy=True)
    load_document_project(proj)
    with pytest.raises(ProjectError, match="OAuth environment"):
        ProjectDocuments(proj)
