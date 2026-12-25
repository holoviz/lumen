"""Private HTTP byte ranges and OAuth PKCE callbacks for hosted documents."""

from __future__ import annotations

import asyncio
import os
import re
import stat

from pathlib import Path
from urllib.parse import parse_qs

import panel_flowdash

from tornado.iostream import StreamClosedError
from tornado.log import app_log
from tornado.web import HTTPError, RequestHandler

from ..documents import DocumentError
from ..documents.connectors.base import ConnectionDenied
from ..documents.connectors.oauth import (
    install_oauth_log_filter, scrub_oauth_text, validate_callback_origin,
)
from ..documents.jobs import TransientError
from ..documents.policy import unavailable
from .documents import ProjectDocuments, request_session_fingerprint

_CHUNK_SIZE = 256 * 1024


def document_patterns(service: ProjectDocuments) -> list[tuple]:
    """Return Panel ``extra_patterns`` after ``build_project_routes``.

    Use the same prefix for both servers and page factories. Bokeh prepends
    it to the pattern, which is served under the app's mount, and the gate of
    that mount verifies the login on requests. Older FlowDash installations
    can still serve the pages without PDF access.
    """
    resolver = getattr(panel_flowdash, "RequestIdentityResolver", None)
    gate = service._gate
    if resolver is None or gate is None or gate.conflict:
        return []
    if service._resolver is None:
        service._resolver = resolver(gate, get_auth_config=service._auth_config)
    mount = re.escape(service._mount or "")
    patterns = [(
        mount + r"/lumen/documents/([0-9a-f]{32})/versions/([0-9a-f]{32})/content",
        _PDFHandler, {"service": service},
    )]
    if service.oauth_enabled:
        install_oauth_log_filter()
        patterns.append((
            mount + r"/lumen/documents/oauth/(google|microsoft)/callback",
            _OAuthCallbackHandler, {"service": service},
        ))
    return patterns


def _byte_range(value: str, size: int) -> tuple[int, int] | None:
    """Convert one inclusive byte range to a half-open interval, or refuse it."""
    match = re.fullmatch(r"bytes=([0-9]*)-([0-9]*)", value, re.IGNORECASE)
    if not match:
        return None
    first, last = match.groups()
    # Even SQLite's largest size fits in 19 digits. Don't convert unbounded integers.
    start, end = (int(part.lstrip("0")[:20] or "0") for part in (first, last))
    if not first:
        return (max(0, size - end), size) if end else None
    stop = min(size, end + 1) if last else size
    return (start, stop) if start < stop else None


def _read(path: Path, size: int, start: int, length: int) -> bytes:
    # An installed private blob is immutable. Never follow a link or open a
    # source file, and don't materialize SQLiteStore.snapshot for a range.
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size != size or os.pread(fd, 5, 0) != b"%PDF-":
            raise unavailable()
        data = os.pread(fd, length, start) if length else b""
        if len(data) != length:
            raise unavailable()
        return data
    finally:
        os.close(fd)


def _single_query_param(params: dict[str, list[str]], name: str) -> tuple[bool, str | None]:
    values = params.get(name)
    if values is None:
        return True, None
    if len(values) != 1:
        return False, None
    return True, values[0]


class _PDFHandler(RequestHandler):
    def initialize(self, service: ProjectDocuments):
        self._service = service
        self._disconnected = False

    def set_default_headers(self):
        self.set_header("Cache-Control", "private, no-store")
        self.set_header("X-Content-Type-Options", "nosniff")
        self.set_header("Content-Security-Policy", "sandbox; default-src 'none'; frame-ancestors 'self'")
        self.set_header("Cross-Origin-Resource-Policy", "same-origin")

    def on_connection_close(self):
        self._disconnected = True

    def _authorize(self, document_id, version):
        try:
            identity = self._service._resolver.resolve(self)
            if identity is None:
                raise unavailable()
            return self._service._pdf(identity, document_id, version)
        except Exception:  # Provider and directory errors can contain private claims.
            raise unavailable() from None

    def _chunk(self, document_id, version, blob, start, length):
        if self._authorize(document_id, version) != blob:
            raise unavailable()
        data = _read(*blob, start, length)
        # A revocation or replacement during a slow disk read also stops delivery.
        if self._authorize(document_id, version) != blob:
            raise unavailable()
        return data

    async def get(self, document_id: str, version: str):
        request = self.request
        origin = request.headers.get("Origin")
        if (
            request.query or request.headers.get("Sec-Fetch-Site") not in (None, "same-origin", "none") or
            (origin is not None and origin != f"{request.protocol}://{request.host}")
        ):
            self.set_status(404)
            return
        try:
            await self._serve(document_id, version)
        except (DocumentError, OSError, StreamClosedError):
            if self._headers_written:
                # A short response must not be completed with an error page or
                # more bytes on this keep-alive connection.
                self.request.connection.close()
            else:
                self.clear()
                self.set_status(404)

    head = get

    async def _serve(self, document_id: str, version: str):
        blob = await asyncio.to_thread(self._authorize, document_id, version)
        _, size = blob
        self.set_header("Accept-Ranges", "bytes")
        etag = f'"{version}"'
        self.set_header("ETag", etag)
        headers = self.request.headers
        head = self.request.method == "HEAD"
        start, stop = 0, size
        if not head and "Range" in headers and headers.get("If-Range", etag) == etag:
            interval = _byte_range(headers["Range"], size)
            if interval is None:
                await asyncio.to_thread(self._chunk, document_id, version, blob, 0, 0)
                self.set_status(416)
                self.set_header("Content-Range", f"bytes */{size}")
                return
            start, stop = interval
            self.set_status(206)
            self.set_header("Content-Range", f"bytes {start}-{stop - 1}/{size}")
        self.set_header("Content-Type", "application/pdf")
        self.set_header("Content-Length", stop - start)
        while not self._disconnected and start < stop:
            length = 0 if head else min(_CHUNK_SIZE, stop - start)
            data = await asyncio.to_thread(self._chunk, document_id, version, blob, start, length)
            if head or self._disconnected:
                return
            self.write(data)
            await self.flush()
            start += length


class _OAuthCallbackHandler(RequestHandler):
    """Prefix-aware OAuth 2.0 PKCE callback. Scrubs query strings from access logs."""

    def initialize(self, service: ProjectDocuments):
        self._service = service

    def set_default_headers(self):
        self.set_header("Cache-Control", "private, no-store")
        self.set_header("Pragma", "no-cache")
        self.set_header("Referrer-Policy", "no-referrer")
        self.set_header("X-Content-Type-Options", "nosniff")
        self.set_header("Content-Security-Policy", "default-src 'none'; frame-ancestors 'none'")
        self.set_header("Cross-Origin-Resource-Policy", "same-origin")

    def _request_summary(self) -> str:
        # Never let ?code=... or ?state=... enter tornado.access or error logs.
        return f"{self.request.method} {self.request.path} ({self.request.remote_ip})"

    def log_exception(self, typ, value, tb):
        # Never log repr(self.request) or raw query strings on unexpected failures.
        if isinstance(value, HTTPError):
            if value.log_message:
                app_log.warning("%d %s: %s", value.status_code, self._request_summary(), scrub_oauth_text(value.log_message))
        else:
            app_log.error("Uncaught exception %s (%s)", self._request_summary(), typ.__name__ if typ else "Exception")

    def write_error(self, status_code: int, **kwargs):
        self.clear()
        self.set_default_headers()
        self.set_status(status_code)
        self.finish()

    def _resolve(self):
        try:
            identity = self._service._resolver.resolve(self)
            fingerprint = request_session_fingerprint(self.request)
            if identity is None or not fingerprint:
                return None
            return identity, fingerprint
        except Exception:  # cleanup: ignore[blind-except] Keep provider errors private.
            return None

    def _deny(self, status: int = 403):
        self.clear()
        self.set_default_headers()
        self.set_status(status)
        if status == 403:
            self.set_header("Content-Type", "text/plain; charset=utf-8")
            self.finish("OAuth authorization unavailable.")
        else:
            self.finish()

    async def get(self, provider: str):
        request = self.request
        oauth = self._service._remotes.oauth
        if oauth is None:
            self._deny(404)
            return
        try:
            expected_origin = validate_callback_origin(
                f"{request.protocol}://{request.host}", allow_loopback_http=oauth._allow_loopback_http,
            )
        except ConnectionDenied:
            self._deny(404)
            return
        origin = request.headers.get("Origin")
        if (
            request.headers.get("Sec-Fetch-Dest") not in (None, "document") or
            (origin is not None and origin != expected_origin)
        ):
            self._deny(404)
            return
        resolved = await asyncio.to_thread(self._resolve)
        if resolved is None:
            self._deny(404)
            return
        identity, fingerprint = resolved
        params = parse_qs(request.query, keep_blank_values=True, strict_parsing=False)
        ok_state, state = _single_query_param(params, "state")
        ok_code, code = _single_query_param(params, "code")
        ok_error, error = _single_query_param(params, "error")
        if not (ok_state and ok_code and ok_error) or not state:
            self._deny(403)
            return
        callback_uri = f"{expected_origin}{request.path}"
        try:
            await self._service.complete_oauth(
                identity, fingerprint, provider, callback_uri, state, code, error=error,
            )
        except (ConnectionDenied, DocumentError, TransientError):
            self._deny(403)
            return
        gate = self._service._gate
        if gate is None:
            self._deny(404)
            return
        self.clear()
        self.set_default_headers()
        self.set_status(303)
        self.set_header("Location", f"{gate.url_prefix}/data/documents")
        self.finish()
