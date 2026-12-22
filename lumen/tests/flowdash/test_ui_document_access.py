"""Manage the hosted library while another signed-in tab is reading it."""

import os

import pytest

pytest.importorskip("pytest_playwright")

from panel_flowdash.auth import Identity
from playwright.sync_api import expect

from lumen.documents.index import PassageIndex
from lumen.documents.policy import Policy
from lumen.tests.documents._helpers import publish
from lumen.tests.flowdash._documents import app
from lumen.tests.flowdash._ui import serve_component

pytestmark = [
    pytest.mark.skipif(os.name != "posix", reason="Document storage requires POSIX"),
    pytest.mark.filterwarnings("ignore:reference already known"),
]


def test_narrow_access_while_a_reader_has_the_page_open(page, reports, monkeypatch, tmp_path):
    routes, _, service = reports
    owner = service.session(app())
    collection = owner.create_collection()
    publish(PassageIndex(owner._store), collection, "Private annual forecast")
    page.set_viewport_size({"width": 1440, "height": 950})
    serve_component(page, routes, suffix="/data/documents", subpaths=True)
    page.get_by_role("button", name="Report", exact=True).click(timeout=15000)
    page.get_by_role("button", name="Collection access").click()
    page.get_by_role("textbox", name="Reader IDs").fill("bob")
    page.get_by_text("Allow assistant access", exact=True).click()
    expect(page.get_by_text("Readers: bob · Assistant: On")).to_be_visible()
    page.screenshot(path=tmp_path / "DX12-access.png")
    page.get_by_role("button", name="Save access").click()
    expect(page.get_by_text("Overview · 1 invited · Assistant: On")).to_be_visible()

    monkeypatch.setattr("panel_flowdash.app.resolve_identity", lambda *a, **kw: Identity("bob", oauth_user="bob"))
    reader = page.context.new_page()
    reader.goto(page.url)
    text = reader.get_by_text("Private annual forecast", exact=True)
    expect(text).to_be_visible(timeout=15000)
    expect(reader.get_by_role("button", name="Document access")).to_be_hidden()
    page.get_by_role("button", name="Document access").click()
    page.get_by_text("Use collection settings", exact=True).click()
    page.get_by_text("Allow assistant access", exact=True).click()
    page.get_by_role("button", name="Save access").click()
    expect(page.get_by_text("Overview · 1 invited · Assistant: Off")).to_be_visible()
    expect(text).to_be_visible()
    assert not owner._store.list(assistant=True)

    page.get_by_role("button", name="Collection access").click()
    page.get_by_role("textbox", name="Reader IDs").clear()
    page.get_by_role("button", name="Save access").click()
    expect(reader.get_by_text("Document unavailable", exact=True)).to_be_visible()
    expect(text).to_be_hidden()
    expect(reader.get_by_text("Report", exact=True)).to_be_hidden()
    reader.screenshot(path=tmp_path / "DX12-unavailable.png")
    reader.get_by_role("button", name="Back to documents").click()
    expect(reader.get_by_text("No matching documents")).to_be_visible()
    expect(reader.get_by_role("button", name="Trash")).to_be_hidden()
    reader.close()


def test_invited_admin_can_manage_an_empty_collection(page, reports):
    routes, _, service = reports
    owner = service.session(app("bob"))
    key = owner.create_collection()
    owner.set_policy(key, Policy(frozenset({"alice"})))
    doc = publish(PassageIndex(owner._store), key, "Forecast").document_id
    owner.delete(doc)
    serve_component(page, routes, suffix="/data/documents", subpaths=True)
    page.get_by_role("combobox", name="Collection").click(timeout=15000)
    page.get_by_role("option", name=key[:8]).click(timeout=5000)
    page.get_by_role("button", name="Collection access").click()
    expect(page.get_by_role("textbox", name="Reader IDs")).to_have_value("alice")


def test_replaced_file_can_only_be_purged(page, reports):
    routes, gate, service = reports
    root = service._config.roots["Finance"]
    budget = root / "Budget.pdf"
    budget.unlink()
    serve_component(page, routes, suffix="/data/documents", subpaths=True)
    page.get_by_role("button", name="Connect folder").click(timeout=15000)
    page.get_by_role("textbox", name="Filename globs").fill("Forecast.pdf, Budget.pdf")
    page.get_by_role("button", name="Start sync").click()
    ready = page.get_by_text("1 ready", exact=False)
    expect(ready).to_be_visible(timeout=10000)
    page.get_by_role("button", name="Forecast.pdf").click()
    page.get_by_role("button", name="Remove", exact=True).click()
    page.get_by_role("button", name="Confirm removal").click()
    expect(page.get_by_text("Document unavailable", exact=True)).to_be_visible()
    page.get_by_role("button", name="Back to documents").click()
    expect(page.get_by_text("No matching documents")).to_be_visible()
    forecast = root / "Forecast.pdf"
    forecast.rename(budget)
    os.utime(budget, (1, 1))
    page.get_by_role("button", name="Sync now").click()
    expect(page.get_by_text("· Indexing", exact=False)).to_be_visible(timeout=10000)
    expect(page.get_by_text("0 of 0 processed · 0 queued", exact=False)).to_be_visible()
    expect(page.get_by_text("No matching documents")).to_be_visible()
    gate.set()
    expect(page.get_by_role("button", name="Sync now")).to_be_enabled(timeout=10000)
    expect(page.get_by_text("No matching documents")).to_be_visible()
    budget.rename(forecast)
    forecast.write_bytes(b"Replacement")
    page.get_by_role("button", name="Sync now").click()
    expect(ready).to_be_visible(timeout=10000)
    page.get_by_role("button", name="Trash", exact=True).click()
    expect(page.get_by_text("Replaced by a newer file", exact=False)).to_be_visible()
    expect(page.get_by_role("button", name="Restore privately")).to_be_hidden()
    page.get_by_role("button", name="Purge").click()
    page.get_by_role("button", name="Delete permanently").click()
    expect(page.get_by_text("No deleted documents.")).to_be_visible()
    page.get_by_role("button", name="Back to documents").click()
    expect(page.get_by_role("button", name="Forecast.pdf")).to_be_visible()


def test_delete_confirm_restore_and_purge(page, reports, tmp_path):
    routes, _, service = reports
    owner = service.session(app())
    key = owner.create_collection()
    publish(PassageIndex(owner._store), key, "Private annual forecast")
    page.set_viewport_size({"width": 1440, "height": 900})
    serve_component(page, routes, suffix="/data/documents", subpaths=True)
    report = page.get_by_role("button", name="Report", exact=True)
    for action in ("Restore privately", "Purge"):
        report.click(timeout=15000)
        page.get_by_role("button", name="Remove", exact=True).click()
        expect(page.get_by_text("An administrator can restore", exact=False)).to_be_visible()
        page.screenshot(path=tmp_path / "DX12-removal.png")
        page.get_by_role("button", name="Confirm removal").click()
        expect(page.get_by_text("Document unavailable", exact=True)).to_be_visible()
        expect(page.get_by_text("Private annual forecast", exact=True)).to_be_hidden()
        page.get_by_role("button", name="Back to documents").click()
        expect(page.get_by_text("No matching documents")).to_be_visible()
        page.get_by_role("button", name="Trash", exact=True).click()
        page.get_by_role("button", name=action).click()
        if action == "Purge":
            page.get_by_role("button", name="Delete permanently").click()
        expect(page.get_by_text("No deleted documents.")).to_be_visible()
        page.get_by_role("button", name="Back to documents").click()
    expect(page.get_by_text("No matching documents")).to_be_visible()
    assert not owner.list() and not owner.trash()
