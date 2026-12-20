"""Exercise the hosted Data route with an approved local folder and no external worker."""

import asyncio
import os
import re
import threading

from unittest.mock import AsyncMock

import panel as pn
import pytest
import yaml

pytest.importorskip("pytest_playwright")

from panel.tests.util import serve_component
from panel_flowdash.auth import Identity
from playwright.sync_api import expect

from lumen.documents import DocumentError
from lumen.documents.connectors.local import LocalConnector
from lumen.documents.index import PassageIndex
from lumen.documents.isolation import PodmanLauncher
from lumen.documents.models import Version
from lumen.documents.policy import Policy
from lumen.flowdash.app import build_project_routes
from lumen.flowdash.documents import ProjectDocuments
from lumen.flowdash.project import DOCUMENT_SERVICE, load_project
from lumen.tests.documents.test_index import (
    page as pdf_page, publish as publish_pages,
)
from lumen.tests.flowdash.test_documents import app, publish

pytestmark = [
    pytest.mark.skipif(os.name != "posix", reason="Document storage requires POSIX"),
    pytest.mark.filterwarnings("ignore:reference already known"),
]


@pytest.fixture
def reports(tmp_path, monkeypatch):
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


def test_read_while_indexing_and_recover(page, reports):
    routes, gate, _ = reports
    page.set_viewport_size({"width": 1440, "height": 900})
    serve_component(page, routes, suffix="/data/documents", subpaths=True)
    connect = page.get_by_role("button", name="Connect folder")
    expect(connect).to_be_visible(timeout=15000)
    connect.click()
    page.get_by_role("button", name="Estimate").click()
    expect(page.get_by_text("4 PDFs", exact=False)).to_be_visible()
    page.get_by_role("button", name="Start sync").click()
    expect(page.get_by_text("3 indexing", exact=False)).to_be_visible(timeout=10000)
    page.get_by_role("button", name="Annual report.pdf").click()
    expect(page).to_have_url(re.compile(r"/data/documents/[0-9a-f]{32}$"))
    expect(page.get_by_text("<b>Summary</b>", exact=False)).to_be_visible()
    page.set_viewport_size({"width": 390, "height": 844})
    expect(page.get_by_text("Page 1 of 1", exact=False)).to_be_visible()
    gate.set()
    page.get_by_role("button", name="Back to documents").click()
    expect(page).to_have_url(re.compile(r"/data/documents$"))
    page.set_viewport_size({"width": 1440, "height": 900})
    expect(page.get_by_text("2 failed: Remove password protection", exact=False)).to_be_visible(timeout=10000)
    expect(page.get_by_role("button", name="Retry failed")).to_be_enabled()
    expect(page.locator("body")).not_to_contain_text("private-root")
    page.get_by_role("button", name="Retry failed").click()
    expect(page.get_by_text("4 ready", exact=False)).to_be_visible(timeout=10000)
    search = page.get_by_role("textbox", name="Find by name")
    search.fill("budget")
    search.press("Enter")
    expect(page.get_by_text("1 to 1 of 1")).to_be_visible()
    expect(page.get_by_role("button", name="Budget.pdf")).to_be_visible()


def test_folder_error_survives_refresh_until_navigation(page, reports):
    routes, _, service = reports
    owner = service.session(app())
    publish(service, owner.create_collection(), "Report.pdf")
    serve_component(page, routes, suffix="/data/documents", subpaths=True)
    page.get_by_role("button", name="Connect folder").click(timeout=15000)
    page.get_by_role("textbox", name="Relative subfolder").fill("../")
    page.get_by_role("button", name="Start sync").click()
    error = page.get_by_text("Cannot connect.", exact=False)
    expect(error).to_be_visible()
    search = page.get_by_role("textbox", name="Find by name")
    search.fill("missing")
    search.press("Enter")
    expect(page.get_by_text("No matching documents")).to_be_visible()
    expect(error).to_be_visible()
    search.clear()
    search.press("Enter")
    page.get_by_role("button", name="Report.pdf").click()
    expect(page.get_by_role("button", name="Back to documents")).to_be_visible()
    expect(error).to_be_hidden()


def test_page_turns_after_a_shorter_replacement(page, reports):
    routes, _, service = reports
    owner = service.session(app())
    collection = owner.create_collection()
    index = PassageIndex(owner._store)
    publish_pages(index, collection, "First|Second")
    serve_component(page, routes, suffix="/data/documents", subpaths=True)
    page.get_by_role("button", name="Report", exact=True).click(timeout=15000)
    next_page = page.get_by_role("button", name="Next page")
    previous = page.get_by_role("button", name="Previous page")
    next_page.click()
    expect(page.get_by_text("Second", exact=True)).to_be_visible()
    previous.click()
    expect(page.get_by_text("First", exact=True)).to_be_visible()
    next_page.click()
    expect(next_page).to_be_disabled()
    publish_pages(index, collection, "Replacement")
    service._notify()
    expect(page.get_by_text("Replacement", exact=True)).to_be_visible()
    expect(next_page).to_be_hidden()
    page.get_by_role("button", name="Back to documents").click()
    expect(page.get_by_role("button", name="Report", exact=True)).to_be_visible()


def test_reader_loses_shared_file_while_idle(page, reports, monkeypatch):
    routes, _, service = reports
    owner = service.session(app())
    key = owner.create_collection()
    publish(service, key, "Shared.pdf")
    private = publish(service, key, "Secret.pdf")
    owner.set_policy(key, Policy(readers=frozenset({"bob"})))
    owner.set_policy(key, Policy(), document_id=private)
    monkeypatch.setattr("panel_flowdash.app.resolve_identity", lambda *a, **kw: Identity("bob", oauth_user="bob"))
    serve_component(page, routes, suffix="/data/documents", subpaths=True)
    shared = page.get_by_role("button", name="Shared.pdf")
    expect(shared).to_be_visible(timeout=15000)
    expect(page.get_by_text("1 direct", exact=False)).to_be_visible()
    expect(page.get_by_role("button", name="Connect folder")).to_be_hidden()
    expect(page.locator("body")).not_to_contain_text("Secret.pdf")
    owner.set_policy(key, Policy())
    expect(shared).to_be_hidden()
    expect(page.get_by_text("No matching documents")).to_be_visible()
