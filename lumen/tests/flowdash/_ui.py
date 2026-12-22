"""Serve the browser tests of one module from a single Tornado server.

Every UI test module gets a ``ModuleServer`` (see ``conftest.py``). Its server
starts the first time a test serves an app through ``serve_component`` and
stops when the module ends; each test serves its own app on it, so tests keep
building their projects, stores and monkeypatches per test while the module
starts one server instead of one per test. Between tests the sessions of the
previous test are destroyed and its app is dropped.
"""
from __future__ import annotations

import asyncio
import time
import uuid

from types import FunctionType, MethodType

from panel.io.state import state
from panel.tests.util import (
    _STYLESHEETS_SETTLED, serve_and_wait, serve_component as _serve_component,
    wait_until,
)

_CURRENT: ModuleServer | None = None


class ModuleServer:
    """A module's shared server, serving whatever app the running test gave it."""

    def __init__(self):
        self.app = None
        self.port = None
        self.server_id = f"module-{uuid.uuid4().hex}"

    def create(self):
        app = self.app
        # Like Panel, call factories on the server thread once per session.
        return app() if isinstance(app, (FunctionType, MethodType)) else app

    def serve(self, page, app, suffix, wait):
        if self.port is None:
            self.port = serve_and_wait(self.create, server_id=self.server_id, subpaths=True)
        self.app = app
        return _goto(page, f"http://127.0.0.1:{self.port}{suffix}", wait), self.port

    def reset(self, timeout=10):
        """Destroy the sessions the test opened once its pages have disconnected."""
        self.app = None
        entry = state._servers.get(self.server_id)
        if entry is None:
            return
        server = entry[0]
        contexts = list(server._tornado._applications.values())

        def connected():
            return any(
                session.connection_count for context in contexts for session in context.sessions
            )

        deadline = time.monotonic() + timeout
        while connected() and time.monotonic() < deadline:
            time.sleep(0.01)

        async def discard():
            for context in contexts:
                # A negative linger discards every session without a connection now.
                await context._cleanup_sessions(-1)

        asyncio.run_coroutine_threadsafe(discard(), server.io_loop.asyncio_loop).result(timeout)

    def stop(self):
        thread = state._threads.pop(self.server_id, None)
        entry = state._servers.pop(self.server_id, None)
        if thread is not None:
            thread.stop()
        elif entry is not None:
            entry[0].stop()
        self.port = None


def _goto(page, url, wait):
    # The same waits as Panel's serve_component.
    msgs = []
    page.on("console", lambda msg: msgs.append(msg))
    page.goto(url, wait_until="domcontentloaded")
    if wait:
        wait_until(lambda: any("Websocket connection 0 is now open" in str(msg) for msg in msgs), page, interval=10)
        page.wait_for_function("document.readyState === 'complete'", timeout=15000)
        wait_until(lambda: any(
            "items were rendered successfully" in str(msg) or "Error rendering Bokeh items" in str(msg)
            for msg in msgs
        ), page, interval=10)
        page.wait_for_function(_STYLESHEETS_SETTLED, timeout=15000)
    return msgs


def _shared_app(app, kwargs):
    """The app to serve on the module's server, or None when the test needs a server of its own.

    The module's server serves one app on every path. Routes mapping ``/`` (and
    any other paths) to the same app serve the same pages on it; routes with
    distinct handlers and server options such as a prefix or an auth provider
    need their own server, and so does ``subpaths=False`` to test a 404.
    """
    if isinstance(app, dict):
        if "/" not in app or len({id(value) for value in app.values()}) != 1:
            return None
        app = app["/"]
    if kwargs not in ({}, {"subpaths": True}):
        return None
    return app


def serve_component(page, app, suffix="", wait=True, **kwargs):
    """Panel's ``serve_component``, serving on the module's server where it can."""
    shared = _shared_app(app, kwargs) if _CURRENT is not None else None
    if shared is None:
        return _serve_component(page, app, suffix=suffix, wait=wait, **kwargs)
    return _CURRENT.serve(page, shared, suffix, wait)


def stop_test_servers():
    """Stop the servers the running test started, leaving the module's server running."""
    keep = _CURRENT.server_id if _CURRENT is not None else None
    server, thread = state._servers.pop(keep, None), state._threads.pop(keep, None)
    try:
        state.kill_all_servers()
    finally:
        if server is not None:
            state._servers[keep] = server
        if thread is not None:
            state._threads[keep] = thread


def using(server):
    """Serve the running test's apps on *server*."""
    global _CURRENT
    _CURRENT = server


def release(server):
    """Stop the test's own servers and destroy the sessions it opened on *server*."""
    global _CURRENT
    try:
        stop_test_servers()
    finally:
        _CURRENT = None
        server.reset()
