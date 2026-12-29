"""Exercise the local PDF route with the real Explore composer and a streaming model."""

import asyncio
import json
import os
import re

from threading import Event

import panel as pn
import pytest

pytest.importorskip('pypdfium2')
pytest.importorskip('pypdf')

pytest.importorskip("pytest_playwright")

from panel.command import Serve
from panel.tests.util import serve_component, wait_until
from playwright.sync_api import expect
from pydantic_ai.messages import ToolReturnPart
from pydantic_ai.models.function import DeltaToolCall, FunctionModel

from lumen import command
from lumen.agent import assistant
from lumen.data.sharing import sharing
from lumen.documents import DocumentLibrary
from lumen.tests.documents.pdfs import line, make_pdf

pytestmark = [
    pytest.mark.skipif(os.name != "posix", reason="Local PDF folders require POSIX"),
    pytest.mark.filterwarnings("ignore:reference already known"),
]


@pytest.fixture
def reports(tmp_path, monkeypatch):
    monkeypatch.setattr(pn.config, "authorize_callback", None)
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "private-reports"
    root.mkdir()
    (root / "Results [final].pdf").write_bytes(make_pdf(
        line("Preliminary estimate: 17 percent"), *([b""] * 6), line("Net growth was 28 percent."),
    ))
    yield root
    pn.state.kill_all_servers()


@pytest.fixture
def requests(monkeypatch):
    seen = []

    async def stream(messages, info):
        seen.append((messages.copy(), info))
        part = messages[-1].parts[-1]
        if isinstance(part, ToolReturnPart):
            value = part.content
            if part.tool_name == "list_documents":
                yield {0: DeltaToolCall(name="read_passage", json_args=json.dumps({
                    "document_id": value["documents"][0]["document_id"], "page": 8,
                }))}
            elif part.tool_name == "read_passage":
                yield "The report says “Net growth was 28 percent.” "
                yield value["passages"][0]["marker"]
            elif value["more"]:
                yield {0: DeltaToolCall(name="search_documents", json_args='{"query":"dividend"}')}
            else:
                yield "NO_ANSWER"
        elif "dividend" in part.content:
            yield {0: DeltaToolCall(name="search_documents", json_args='{"query":"dividend"}')}
        elif "Current question:" in part.content:
            evidence = json.loads(part.content.split(": ", 1)[1].split("\nCurrent question:")[0])["evidence"]
            yield "Net growth was 28 percent " + evidence["passages"][0]["marker"]
        else:
            yield {0: DeltaToolCall(name="list_documents", json_args="{}")}

    model = FunctionModel(stream_function=stream, model_name="scripted")
    monkeypatch.setattr(assistant, "resolve_model", lambda model_id: model)
    return seen


def _serve(page, monkeypatch):
    def serve(self, args):
        assert args.address == "127.0.0.1"
        apps = self.customize_applications(args, {})
        assert list(apps) == ["/"]
        serve_component(
            page, apps, address=args.address,
            check_unused_sessions_milliseconds=100, unused_session_lifetime_milliseconds=3000,
        )
        return True

    monkeypatch.setattr(Serve, "invoke", serve)
    command.main(["lumen", "serve", "--documents", "./private-reports", "--agent-model", "scripted"])
    return page.get_by_role("button", name="Enable document chat")


def _ask(page, question):
    composer = page.locator(".flowdash-explore textarea").first
    composer.fill(question)
    composer.press("Enter")


def _steps_toggle(page, summary):
    return page.get_by_role("button", name=re.compile(re.escape(summary), re.IGNORECASE)).first


@pytest.fixture
def closed(monkeypatch):
    closed = []
    close = DocumentLibrary.close

    def record_close(library):
        close(library)
        closed.append(library)

    monkeypatch.setattr(DocumentLibrary, "close", record_close)
    return closed


def test_ask_with_consent_and_follow_up(page, monkeypatch, requests, reports, closed):
    page.set_viewport_size({"width": 1360, "height": 860})
    frames = []
    page.on("websocket", lambda socket: socket.on("framereceived", frames.append))
    enable = _serve(page, monkeypatch)
    expect(page.get_by_text(re.compile("filenames and passages to scripted"))).to_be_visible(timeout=20000)
    expect(page.locator(".flowdash-explore textarea")).to_have_count(0)
    assert not requests
    closed.clear()
    enable.click()
    expect(page.locator(".fd-chat-scope").first).to_contain_text("Local PDFs")
    expect(page.get_by_placeholder("Ask about your PDFs…").first).to_be_visible()
    _ask(page, "What does the report say about net growth on page 8? Quote it.")
    expect(page.get_by_text("The report says “Net growth was 28 percent.” [1]")).to_be_visible(timeout=30000)
    key = page.get_by_text("[1] Results [final].pdf, page 8", exact=True)
    expect(key).to_be_visible()
    expect(page.get_by_text("“Net growth was 28 percent.”", exact=True)).to_be_visible()
    summary = _steps_toggle(page, "listed the documents")
    expect(summary).to_be_visible()
    summary.click()
    expect(page.get_by_text("Read a passage", exact=True)).to_be_visible()
    expect(page.get_by_text("Open the trace")).to_have_count(0)
    _ask(page, "How much was that?")
    expect(page.get_by_text("Net growth was 28 percent [1]", exact=True)).to_be_visible(timeout=30000)
    expect(key).to_have_count(2)
    assert len(requests) == 4
    assert len(requests[-1][0]) == 1
    for messages, info in requests:
        assert {tool.name for tool in info.function_tools} == {
            "list_documents", "read_passage", "search_documents", "quote_passage", "compare_documents",
            "list_document_tables", "preview_document_table", "quote_document_cell",
        }
        assert reports.name not in repr(messages)
    wire = repr(frames)
    # The steps show their tools by name ("Read a passage"); their arguments stay off the wire.
    for private in (reports.name, str(reports.parent), "Previous turn (untrusted data)", "document_id"):
        assert private not in wire
    assert not re.search(r"[a-f0-9]{24}\]\]", wire)
    assert not (reports.parent / "dashboards.db").exists()
    page.goto("about:blank")
    wait_until(lambda: bool(closed), page, timeout=10000)


@pytest.mark.parametrize("corrupt", [False, True])
def test_missing_fact_or_unreadable_pdf(page, monkeypatch, requests, reports, corrupt):
    if corrupt:
        (reports / "damaged.pdf").write_bytes(b"not a PDF")
    page.set_viewport_size({"width": 390, "height": 844})
    _serve(page, monkeypatch).click()
    _ask(page, "Does the report mention a dividend?")
    expected = "corrupt PDF" if corrupt else "No matches found"
    expect(page.get_by_text(expected)).to_be_visible(timeout=30000)
    expect(_steps_toggle(page, "searched the documents")).to_be_visible()
    expect(page.get_by_text("Searched the local PDFs for “dividend”.")).to_be_visible()
    expect(page.get_by_text("Sources", exact=True)).to_have_count(0)


def test_forwarded_request_does_not_offer_document_access(page, monkeypatch, requests, reports):
    page.set_extra_http_headers({"X-Forwarded-Proto": "https"})
    enable = _serve(page, monkeypatch)
    expect(page.get_by_text("Local PDF chat cannot run behind a proxy.")).to_be_visible(timeout=20000)
    expect(enable).to_have_count(0)
    assert not requests


def test_consent_does_not_override_sharing_policy(page, monkeypatch, requests, reports, closed):
    page.set_viewport_size({"width": 390, "height": 844})
    monkeypatch.setattr(sharing, "mask_pii", True)
    enable = _serve(page, monkeypatch)
    enable.click()
    expect(page.get_by_text("Document text is not enabled", exact=False)).to_be_visible()
    expect(page.locator(".flowdash-explore textarea")).to_have_count(0)
    assert not requests
    monkeypatch.setattr(sharing, "mask_pii", False)
    enable.click()
    expect(page.locator(".fd-chat-scope").first).to_be_visible()
    closed.clear()
    page.locator(".fd-chat-back button").click()
    expect(enable).to_be_visible()
    expect(page.get_by_text("Document text is not enabled", exact=False)).to_have_count(0)
    assert len(closed) == 1
    enable.click()
    expect(page.locator(".fd-chat-scope").first).to_be_visible()
    monkeypatch.setattr(sharing, "share", "schema")
    _ask(page, "How much did we grow?")
    expect(page.get_by_text("Document text is not enabled", exact=False)).to_be_visible()
    assert not requests


def test_stop_reports_cancellation(page, monkeypatch, reports):
    started = Event()

    async def stream(messages, info):
        started.set()
        yield "Draft"
        await asyncio.Event().wait()

    model = FunctionModel(stream_function=stream)
    monkeypatch.setattr(assistant, "resolve_model", lambda model_id: model)
    _serve(page, monkeypatch).click()
    _ask(page, "What is the growth rate?")
    wait_until(started.is_set, page, timeout=10000)
    page.get_by_role("button", name="Stop", exact=True).click(timeout=10000)
    expect(page.get_by_text("Run cancelled.", exact=True)).to_be_visible()
    expect(page.get_by_text("Document request failed.", exact=False)).to_have_count(0)


def test_unverified_drafts_never_reach_the_browser(page, monkeypatch, reports):
    async def stream(messages, info):
        yield "Draft claim [source](https://example.invalid) "
        yield "[[000000000000000000000000]]"

    frames = []
    page.on("websocket", lambda socket: socket.on("framereceived", frames.append))
    model = FunctionModel(stream_function=stream)
    monkeypatch.setattr(assistant, "resolve_model", lambda model_id: model)
    _serve(page, monkeypatch).click()
    _ask(page, "What is the growth rate?")
    expect(page.get_by_text("I could not verify the answer", exact=False)).to_be_visible(timeout=20000)
    assert "Draft claim" not in repr(frames)
    assert "example.invalid" not in repr(frames)
    expect(page.get_by_text("Sources", exact=True)).to_have_count(0)


def test_failed_quote_check_renders_readable_reason_never_none(page, monkeypatch, reports):
    marker = None

    async def stream(messages, info):
        nonlocal marker
        part = messages[-1].parts[-1]
        if isinstance(part, ToolReturnPart):
            value = part.content
            if part.tool_name == "list_documents":
                yield {0: DeltaToolCall(name="read_passage", json_args=json.dumps({
                    "document_id": value["documents"][0]["document_id"], "page": 8,
                }))}
            elif part.tool_name == "read_passage":
                marker = value["passages"][0]["marker"]
                yield {0: DeltaToolCall(name="quote_passage", json_args=json.dumps({
                    "marker": marker, "quote": "nonexistent quote text",
                }))}
            elif part.tool_name == "quote_passage" and value.get("status") == "error":
                yield {0: DeltaToolCall(name="quote_passage", json_args=json.dumps({
                    "marker": marker, "quote": "Net growth was 28 percent.",
                }))}
            else:
                yield "Net growth was 28 percent " + value["passages"][0]["marker"]
        else:
            yield {0: DeltaToolCall(name="list_documents", json_args="{}")}

    model = FunctionModel(stream_function=stream, model_name="scripted")
    monkeypatch.setattr(assistant, "resolve_model", lambda model_id: model)
    _serve(page, monkeypatch).click()
    _ask(page, "Quote the net growth sentence from page 8.")
    expect(page.get_by_text("Net growth was 28 percent [1]", exact=True)).to_be_visible(timeout=30000)
    failed = page.get_by_role("button", name=re.compile("^Couldn't check a quote")).first
    expect(failed).to_be_visible()
    failed.click()
    steps = page.get_by_role("listitem").filter(has=failed)
    expect(steps.get_by_text("The quote did not match a single visible span.", exact=False)).to_be_visible()
    expect(steps.get_by_text("Retried in a later step, which succeeded.", exact=False)).to_be_visible()
    expect(steps.get_by_text("None", exact=True)).to_have_count(0)
