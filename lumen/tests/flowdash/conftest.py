import asyncio
import threading
import time

from unittest.mock import AsyncMock

import panel as pn
import pytest
import yaml

# Define TABLES to share a connection within the module. Never write to that connection.
from lumen.tests.data._fixtures import (  # noqa: F401
    duckdb_source, read_only_source,
)


def pytest_ignore_collect(collection_path, config):
    if collection_path.match("test_ui_*.py") and not config.getoption("--ui"):
        return True


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    for item in items:
        if item.path.match("flowdash/test_ui_*.py"):
            item.add_marker(pytest.mark.ui)
            # Explicit file arguments bypass pytest_ignore_collect.
            if not config.getoption("--ui"):
                item.add_marker(pytest.mark.skip(reason="Pass --ui to run browser tests"))


def pytest_configure(config):
    # Timestamps line the captured log up with the stall diagnostics and the browser's trace.
    if config.getoption("--ui") and config.option.log_format is None:
        config.option.log_format = "%(asctime)s.%(msecs)03d %(levelname)-8s %(name)s:%(filename)s:%(lineno)d %(message)s"
        config.option.log_date_format = "%H:%M:%S"


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    since = item.stash.get(_UI_STARTED, None)
    if since is not None and report.when == "call" and report.failed:
        from lumen.tests.flowdash._stall import diagnostics

        report.sections.append(("Captured stall diagnostics", diagnostics(since)))
    return report


_UI_STARTED = pytest.StashKey[float]()


@pytest.fixture(autouse=True)
def stop_servers(request):
    ui = request.node.get_closest_marker("ui") is not None
    if ui:
        from lumen.tests.flowdash._stall import WATCH, enabled

        if enabled():
            WATCH.reset()
            WATCH.start()
            request.node.stash[_UI_STARTED] = time.time()
    yield
    if ui:
        from lumen.tests.flowdash._helpers import stop_ui_servers

        stop_ui_servers()


@pytest.fixture(autouse=True)
def flowdash_key_file(tmp_path_factory, monkeypatch):
    """Give every test its own ready-made FlowDash key file.

    Otherwise tests share ~/.config/flowdash/secret.key, and two threads or workers creating it at
    the same moment fail with FileExistsError (fixed in panel-flowdash#726, not yet released).
    """
    from panel_flowdash import secret_store

    path = tmp_path_factory.mktemp("flowdash-key") / "secret.key"
    if secret_store.encryption_available():
        path.write_text(secret_store.fernet_key())
        path.chmod(0o600)
    monkeypatch.setenv(secret_store.KEY_FILE_ENV, str(path))


@pytest.fixture
def secret_key(monkeypatch):
    from panel_flowdash.secret_store import (
        KEY_ENV, encryption_available, fernet_key,
    )

    if not encryption_available():
        pytest.skip("needs cryptography")
    key = fernet_key()
    monkeypatch.setenv(KEY_ENV, key)
    return key


@pytest.fixture
def executed(monkeypatch):
    """The statements DuckDB sources fetch results for, whitespace collapsed."""
    duckdb_source = pytest.importorskip("lumen.sources.duckdb")
    queries = []
    fetch = duckdb_source.DuckDBSource._fetch_df

    def logged(self, cursor, sql, *args, **kwargs):
        queries.append(" ".join(str(sql).split()))
        return fetch(self, cursor, sql, *args, **kwargs)

    monkeypatch.setattr(duckdb_source.DuckDBSource, "_fetch_df", logged)
    return queries


@pytest.fixture
def reports(tmp_path, monkeypatch):
    from panel_flowdash.auth import Identity

    from lumen.documents import DocumentError
    from lumen.documents.connectors.local import LocalConnector
    from lumen.documents.isolation import PodmanLauncher
    from lumen.documents.models import Version
    from lumen.flowdash.app import build_project_routes
    from lumen.flowdash.documents import ProjectDocuments
    from lumen.flowdash.project import DOCUMENT_SERVICE, load_project
    from lumen.tests.documents._helpers import page as pdf_page

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pn.config, "authorize_callback", None)
    monkeypatch.setattr("panel_flowdash.app.resolve_identity", lambda *a, **kw: Identity("alice", oauth_user="alice"))
    root = tmp_path / "private-root"
    root.mkdir()
    for name in ("Annual report", "Budget", "Contract", "Forecast"):
        (root / f"{name}.pdf").write_bytes(name.encode())
    path = tmp_path / "flowdash.yaml"
    path.write_text(yaml.safe_dump({
        "general": {"admins": ["auth:alice"]},
        "documents": {
            "project_id": "reports", "storage": str(tmp_path / "private"), "image": "a" * 64,
            "roots": {"Finance": str(root)}, "access": {"allow_users": ["alice", "bob"]},
        },
    }))
    gate = threading.Event()
    stream = LocalConnector.stream
    attach = ProjectDocuments.attach

    def start(self, app, doc):
        attach(self, app, doc)
        if self._loop is None:
            doc.add_next_tick_callback(self.start)

    async def slow(self, item, limit):
        if item.label == "Budget.pdf":
            await asyncio.to_thread(gate.wait, 45)
        async for part in stream(self, item, limit):
            yield part

    failures = {b"Budget", b"Contract"}

    async def validate(self, data):
        if bytes(data) in failures:
            failures.remove(bytes(data))
            raise DocumentError("encrypted", "private-root must never be shown")
        return 1

    async def read_page(self, data, doc, version, extraction, number):
        return pdf_page(Version(doc, version, extraction, self.profile), "Annual revenue increased by 8%.\n<b>Summary</b>")

    monkeypatch.setattr(ProjectDocuments, "attach", start)
    monkeypatch.setattr(LocalConnector, "stream", slow)
    monkeypatch.setattr(PodmanLauncher, "check", AsyncMock())
    monkeypatch.setattr(PodmanLauncher, "validate", validate)
    monkeypatch.setattr(PodmanLauncher, "read_page", read_page)
    routes, project = build_project_routes(project=load_project(path), project_dir=tmp_path)
    service = project.context[DOCUMENT_SERVICE]
    try:
        yield routes, gate, service
    finally:
        gate.set()
        if service._loop and service._loop.is_running():
            asyncio.run_coroutine_threadsafe(service.close(), service._loop).result(10)
        pn.state.kill_all_servers()
