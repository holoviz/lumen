"""Hosted PDF requests through Bokeh's prefixed Tornado routes."""

import argparse
import asyncio
import json
import os
import threading
import time

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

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
from panel.util import base64url_encode
from tornado.httputil import HTTPHeaders, HTTPServerRequest, RequestStartLine
from tornado.simple_httpclient import HTTPStreamClosedError
from tornado.testing import AsyncHTTPTestCase, gen_test
from tornado.web import create_signed_value

# lumen.flowdash.access imports duckdb, which the minimal test-core environment omits.
pytest.importorskip("duckdb")

from lumen.command.serve import LumenServe
from lumen.documents.jobs import PDFTables
from lumen.documents.policy import Access, Policy
from lumen.flowdash import documents_routes
from lumen.flowdash.app import build_project_routes
from lumen.flowdash.documents_routes import document_patterns
from lumen.flowdash.project import DOCUMENT_SERVICE, DOCUMENT_SESSION
from lumen.tests.flowdash.test_serve import parse

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Document storage requires POSIX")
_PREFIX = "/team/reports"
_PDF = b"%PDF-1.7\n" + bytes(range(256)) * 8192 + b"%%EOF"


def _login(user, secret, age=0):
    info = {"login": user, "email": f"{user}@example.org", "email_verified": True, "exp": int(time.time()) + 3600}
    values = {"user": user, "id_token": base64url_encode(json.dumps(info))}
    issued = time.time() - age
    cookies = [
        f"{key}={create_signed_value(secret, key, value, clock=lambda: issued).decode()}"
        for key, value in values.items()
    ]
    return "; ".join(cookies)


@pytest.mark.skipif(not hasattr(panel_flowdash, "RequestIdentityResolver"), reason="Needs FlowDash's HTTP identity adapter")
class TestDocumentRoutes(AsyncHTTPTestCase):
    def get_app(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.patch = pytest.MonkeyPatch()
        self.addCleanup(self.patch.undo)
        self.path = Path(folder.name) / "flowdash.yaml"
        self.patch.chdir(folder.name)
        self.settings = {
            "project_id": "reports", "storage": str(self.path.parent / "private"), "image": "a" * 64,
            "access": {"allow_users": ["alice", "bob"]},
        }
        self.save()
        self.secret = os.urandom(24).hex()
        self.patch.setenv("PANEL_COOKIE_SECRET", self.secret)
        self.patch.setenv("PANEL_OAUTH_EXPIRY", "1")
        self.patch.setattr(pn.config, "authorize_callback", None)
        self.patch.setattr(pn.config, "oauth_provider", "github")
        self.patch.setattr(pn.state, "encryption", None)
        self.patch.setattr(pn.state, "_on_session_created_internal", [])
        self.patch.setattr(pn.state, "_on_session_destroyed", [])
        self.routes, project = build_project_routes(project=self.path, url_prefix=_PREFIX)
        self.service = project.context[DOCUMENT_SERVICE]
        self.sessions = {}
        self.store = self.service._store.with_access(lambda *_: Access("alice", write=True))
        self.collection = self.store.create_collection()
        self.current = self.publish(_PDF)
        self.url = f"{_PREFIX}/lumen/documents/{self.current.document_id}/versions/{self.current.version}/content"
        command = LumenServe(argparse.ArgumentParser())
        command._documents = self.service
        args = parse(str(self.path), "--prefix", _PREFIX)
        with patch.object(Serve, "customize_kwargs", return_value={"extra_patterns": []}):
            patterns = command.customize_kwargs(args, {})["extra_patterns"]
        assert patterns[:1] == document_patterns(self.service)
        self.context = ApplicationContext(Application(), io_loop=self.io_loop)
        self.alice, self.handle = self.bind("alice")
        self.bob, _ = self.bind("bob")
        command._flowdash_apps = build_applications(self.routes)
        app = BokehTornado(
            command.customize_applications(args, {}), prefix=_PREFIX, cookie_secret=self.secret,
            auth_provider=OAuthProvider(), extra_patterns=patterns, compress_response=True,
        )
        # Panel's Server orders host handlers before the FlowDash catch-all.
        _match_subpath_routes_last(app)
        return app

    def save(self, **sections):
        data = {"general": {"admins": ["auth:alice"]}, "documents": self.settings, **sections}
        self.path.write_text(yaml.safe_dump(data))

    def publish(self, data, profile=None):
        return self.store.publish(
            self.store.prepare(self.collection, "external"), BytesIO(data), title="Private report",
            parser_profile=profile or self.service._config.launcher.profile,
        )

    def bind(self, user):
        cookie = _login(user, self.secret)
        request = HTTPServerRequest(
            start_line=RequestStartLine("GET", f"{_PREFIX}/", "HTTP/1.1"),
            headers=HTTPHeaders({"Host": "localhost", "Cookie": cookie}),
        )
        session = self.io_loop.run_sync(lambda: self.context.create_session_if_needed(user, request))
        self.sessions[user] = session
        self.addCleanup(lambda: None if session.destroyed else session.destroy())
        with set_curdoc(session.document):
            app = self.routes["/"]()
            self.addCleanup(app.store.close)
            self.addCleanup(app.editor.dispose)
        return cookie, app.editor.context[DOCUMENT_SESSION]

    def request_pdf(self, value=None, *, cookie=None, url=None, method="GET", **headers):
        if value is not None:
            headers["Range"] = value
        headers["Cookie"] = self.alice if cookie is None else cookie
        return self.fetch(url or self.url, method=method, headers=headers)

    def denied(self, **kwargs):
        response = self.request_pdf(**kwargs)
        assert response.code == 404
        assert response.body == b""
        assert response.headers["Content-Length"] == "0"
        assert response.headers["Cache-Control"] == "private, no-store"
        for key in ("Content-Range", "ETag", "Accept-Ranges", "Access-Control-Allow-Origin"):
            assert key not in response.headers

    def test_exact_ranges_and_headers(self):
        assert self.handle.content_url(self.current.document_id) == self.url
        assert self.url not in self.routes
        size = len(_PDF)
        for value, start, stop in [
            ("bytes=11-11", 11, 12), ("bytes=52-1234567", 52, 1234568), ("bytes=-17", size - 17, size),
            ("bytes=123-", 123, size), ("bytes=-99999999", 0, size), ("bytes=90-99999999", 90, size),
        ]:
            response = self.request_pdf(value)
            assert response.code == 206
            assert response.body == _PDF[start:stop]
            assert response.headers["Content-Range"] == f"bytes {start}-{stop - 1}/{size}"
            assert response.headers["Content-Length"] == str(stop - start)
        for method in ("GET", "HEAD"):
            response = self.request_pdf(method=method)
            assert response.code == 200
            assert response.body == (_PDF if method == "GET" else b"")
            headers = response.headers
            assert headers["Content-Length"] == str(size)
            assert headers["Content-Type"] == "application/pdf"
            assert headers["Cache-Control"] == "private, no-store"
            assert headers["Accept-Ranges"] == "bytes"
            assert headers["ETag"] == f'"{self.current.version}"'
            assert headers["X-Content-Type-Options"] == "nosniff"
            assert headers["Cross-Origin-Resource-Policy"] == "same-origin"
            assert "sandbox" in headers["Content-Security-Policy"]
            assert "Access-Control-Allow-Origin" not in headers
        assert self.request_pdf("bytes=1-3", **{"If-Range": '"old"'}).body == _PDF
        assert self.request_pdf("bytes=1-3", method="HEAD").code == 200

    def test_malformed_multiple_and_unsatisfiable_ranges(self):
        for value in ("bytes=", "bytes=-0", "pages=1-2", "bytes=4-1", "bytes=1-2,4-5", "bytes=a-b",
                      f"bytes={len(_PDF)}-", "bytes=" + "9" * 5000 + "-"):
            response = self.request_pdf(value)
            assert response.code == 416
            assert response.headers["Content-Range"] == f"bytes */{len(_PDF)}"
            assert response.body == b""

    def test_private_grants_and_live_host_restrictions(self):
        for method in ("GET", "HEAD"):
            for value in (None, "bytes=0-4", "bytes=99999999-"):
                self.denied(cookie=self.bob, method=method, value=value)
        self.store.set_policy(self.collection, Policy(readers=frozenset({"bob"})))
        assert self.request_pdf("bytes=-5", cookie=self.bob).body == b"%%EOF"
        for scope, key in [("collections", self.collection), ("documents", self.current.document_id)]:
            self.settings[scope] = {key: {"deny_users": ["alice", "bob"]}}
            self.save()
            self.denied(cookie=self.bob)
            self.denied()
            del self.settings[scope]
        self.save()
        self.store.set_policy(self.collection, Policy(), document_id=self.current.document_id)
        self.denied(cookie=self.bob)
        self.settings["access"]["deny_users"] = ["alice"]
        self.save()
        self.denied()

    def test_request_rechecks_group_membership_without_a_panel_document(self):
        self.store.set_policy(self.collection, Policy(readers=frozenset({"bob"})))
        self.settings["access"] = {"allow_groups": ["staff"]}
        self.save(permissions={"people": {"bob": {"groups": ["staff"]}}})
        assert self.request_pdf("bytes=0-4", cookie=self.bob).body == b"%PDF-"
        self.save()
        self.denied(cookie=self.bob)
        self.save(users={"access": "invited"})
        self.denied()

    def test_only_the_current_publication_in_this_project(self):
        self.denied(url=self.url.replace(self.current.document_id, "0" * 32))
        self.denied(url=self.url.replace(self.current.version, "0" * 32))
        self.settings["project_id"] = "other"
        self.save()
        self.denied()
        self.settings["project_id"] = "reports"
        self.save()
        replacement = self.publish(b"%PDF-1.7\nnew\n%%EOF")
        self.denied()
        url = self.handle.content_url(replacement.document_id, replacement.version)
        assert self.request_pdf("bytes=9-11", url=url).body == b"new"
        self.store.delete(replacement.document_id)
        self.denied(url=url)

    def test_reject_other_origins_and_query_arguments(self):
        self.denied(Origin="https://other.invalid")
        self.denied(**{"Sec-Fetch-Site": "same-site"})
        self.denied(url=self.url + "?user=alice")
        assert self.request_pdf("bytes=0-4", Origin=self.get_url("")).body == b"%PDF-"
        assert self.fetch(self.url.removeprefix(_PREFIX)).code == 404
        assert self.fetch(self.url, method="POST", body="").code == 405

    def test_table_publication_serves_the_original_pdf(self):
        profile = PDFTables(launcher=self.service._config.launcher).profile
        publication = self.publish(_PDF, profile)
        url = self.handle.content_url(publication.document_id, publication.version)
        assert url == self.url.replace(self.current.version, publication.version)
        assert self.request_pdf(url=url).body == _PDF

    def test_refuse_non_pdf_and_other_parser_profiles(self):
        for data, profile in [(b"not a PDF", None), (_PDF, "other")]:
            publication = self.publish(data, profile)
            self.denied(url=self.url.replace(self.current.version, publication.version))

    def test_read_only_requested_bytes_in_bounded_chunks_off_loop(self):
        calls = []
        loop_thread = threading.get_ident()

        def read(path, size, start, length):
            assert threading.get_ident() != loop_thread
            assert size == len(_PDF)
            calls.append((start, length))
            return _PDF[start:start + length]

        self.patch.setattr(documents_routes, "_read", read)
        assert self.request_pdf("bytes=-4").body == _PDF[-4:]
        assert calls == [(len(_PDF) - 4, 4)]
        calls.clear()
        assert self.request_pdf().body == _PDF
        assert max(length for _, length in calls) <= 256 * 1024
        assert sum(length for _, length in calls) == len(_PDF)

    def test_revoke_during_read_discards_in_flight_chunk_and_stops_stream(self):
        self.store.set_policy(self.collection, Policy(readers=frozenset({"bob"})))
        reads = []
        received = bytearray()

        def read(path, size, start, length):
            reads.append(length)
            if len(reads) == 2:
                self.store.set_policy(self.collection, Policy())
            return _PDF[start:start + length]

        self.patch.setattr(documents_routes, "_read", read)
        with pytest.raises(HTTPStreamClosedError):
            self.fetch(self.url, headers={"Cookie": self.bob}, streaming_callback=received.extend)
        assert len(reads) == 2
        assert received == _PDF[:reads[0]]
        self.denied(cookie=self.bob)
        assert len(reads) == 2

    @gen_test(timeout=15)
    async def test_disconnect_stops_after_the_pending_read(self):
        pending = asyncio.Event()
        disconnected = threading.Event()
        finished = asyncio.Event()
        reads = []
        handler = documents_routes._PDFHandler
        on_close = handler.on_connection_close

        def closed(request):
            on_close(request)
            disconnected.set()

        def read(path, size, start, length):
            reads.append(start)
            self.io_loop.add_callback(pending.set)
            assert disconnected.wait(timeout=5)
            return _PDF[start:start + length]

        self.patch.setattr(documents_routes, "_read", read)
        self.patch.setattr(handler, "on_connection_close", closed)
        self.patch.setattr(handler, "on_finish", lambda request: finished.set())
        _, writer = await asyncio.open_connection("127.0.0.1", self.get_http_port())
        try:
            writer.write(f"GET {self.url} HTTP/1.1\r\nHost: localhost\r\nCookie: {self.alice}\r\n\r\n".encode())
            await writer.drain()
            await pending.wait()
        finally:
            writer.close()
            await writer.wait_closed()
        await finished.wait()
        assert reads == [0]

    def test_real_page_session_binds_only_its_live_login(self):
        assert self.request_pdf("bytes=0-4").body == b"%PDF-"
        self.sessions["alice"].destroy()
        self.denied()

    def test_missing_expired_and_unbound_logins(self):
        self.denied(cookie="")
        self.denied(cookie=_login("alice", self.secret, age=2 * 86400))
        self.denied(cookie=_login("alice", self.secret, age=120))
        self.patch.setattr(pn.config, "oauth_provider", None)
        self.denied()

    def test_without_adapter_the_page_keeps_its_document_handle(self):
        self.patch.delattr(panel_flowdash, "RequestIdentityResolver")
        self.service.capture_gate(_PREFIX)
        assert document_patterns(self.service) == []
        self.settings["access"]["allow_users"].append("reader")
        self.save()
        self.store.set_policy(self.collection, Policy(readers=frozenset({"reader"})))
        _, session = self.bind("reader")
        assert session.content_url(self.current.document_id) is None
        assert session.list()[0].document_id == self.current.document_id
