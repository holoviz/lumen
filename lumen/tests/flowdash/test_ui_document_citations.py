"""Check the notebook answer with and without the optional PDF viewer."""

import json
import os
import shutil
import subprocess
import sys

from pathlib import Path
from urllib.parse import urlsplit

import panel as pn
import pytest

pytest.importorskip('pypdfium2')
pytest.importorskip('pypdf')

pytest.importorskip("pytest_playwright")

from panel.tests.util import wait_until
from playwright.sync_api import expect
from pydantic_ai.messages import (
    ModelResponse, TextPart, ToolCallPart, ToolReturnPart,
)
from pydantic_ai.models.function import FunctionModel

from lumen.documents import DocumentLibrary
from lumen.notebook import ask
from lumen.tests.documents.pdfs import line, make_pdf
from lumen.tests.flowdash._ui import serve_component, stop_test_servers

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Local PDF folders require POSIX")


@pytest.mark.parametrize("viewer", [False, True], ids=["text", "pdf"])
def test_citation_click_opens_passage_and_rechecks_access(page, tmp_path, monkeypatch, viewer):
    if viewer:
        pytest.importorskip("panel_pdf")
    else:
        monkeypatch.setitem(sys.modules, "panel_pdf", None)
    (tmp_path / "Survey.pdf").write_bytes(make_pdf(line("South <b>28.4</b>")))

    def respond(messages, info):
        part = messages[-1].parts[-1]
        if isinstance(part, ToolReturnPart):
            return ModelResponse([TextPart(f"South {part.content['passages'][0]['marker']}")])
        return ModelResponse([ToolCallPart("search_documents", {"query": "South"})])

    try:
        with DocumentLibrary.from_folder(tmp_path) as library:
            answer = ask("Where?", llm=FunctionModel(respond), documents=library, allow_document_text=True)
            serve_component(page, answer.__panel__())
            button = page.get_by_role("button", name="[1] Survey.pdf, page 1")
            reader = page.locator(".pdf-reader")
            quote = page.get_by_text("South <b>28.4</b>", exact=True)
            expect(button).to_be_visible()
            expect(reader).to_be_hidden()
            expect(quote).to_have_count(0)
            button.click()
            if viewer:
                highlight = reader.get_by_role("button", name="Citation 1")
                expect(highlight).to_be_visible(timeout=15000)
                expect(highlight).to_be_in_viewport()
            else:
                expect(quote).to_be_visible()
        button.click()
        expect(page.get_by_text("Document access or contents changed.", exact=False)).to_be_visible()
        expect(reader).to_be_hidden()
        expect(quote).to_have_count(0)
    finally:
        stop_test_servers()


def test_notebook_opens_verified_highlight_in_live_kernel(page, tmp_path, output_path):
    pytest.importorskip("jupyterlab")
    pytest.importorskip("panel_pdf")
    example = Path(__file__).parents[3] / "examples/notebooks/document_citations.ipynb"
    shutil.copy(example, tmp_path)
    runtime = tmp_path / ".runtime"
    env = dict(os.environ, JUPYTER_RUNTIME_DIR=str(runtime), JUPYTER_CONFIG_DIR=str(tmp_path / ".config"))
    server = subprocess.Popen(
        [sys.executable, "-m", "jupyterlab", "--no-browser", "--ServerApp.ip=127.0.0.1",
         "--LabApp.extension_manager=readonly"],
        cwd=tmp_path, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        info = runtime / f"jpserver-{server.pid}.json"
        wait_until(lambda: info.exists() or server.poll() is not None, page, timeout=30000)
        details = json.loads(info.read_text())
        page.context.route("**/*", lambda route: (
            route.continue_() if urlsplit(route.request.url).hostname == "127.0.0.1" else route.abort()
        ))
        page.set_viewport_size({"width": 1320, "height": 1060})
        page.goto(details["url"] + f"lab/tree/{example.name}")
        login = page.locator("input[name=password]").first
        login.fill(details["token"])
        login.press("Enter")
        expect(page.get_by_role("button", name="Python 3 (ipykernel) | Idle")).to_be_visible(timeout=30000)
        page.get_by_role("menuitem", name="Run", exact=True).click()
        page.get_by_text("Run All Cells", exact=True).click()
        citation = page.get_by_role("button", name="[1] Estuary survey.pdf, page 2")
        expect(citation).to_be_visible(timeout=40000)
        expect(page.locator(".pdf-reader")).to_be_hidden()
        citation.click()
        reader = page.locator(".pdf-reader")
        target = reader.get_by_role("button", name="Citation 1")
        expect(target).to_be_in_viewport(timeout=15000)
        expect(reader.locator(".textLayer")).to_contain_text("Tuesday: South basin reached 28.4")
        notification = page.get_by_role("button", name="Hide notification").first
        if notification.is_visible():
            notification.click()
        cell = page.locator(".jp-CodeCell").filter(has=citation)
        cell.scroll_into_view_if_needed()
        cell.screenshot(path=f"{output_path}/DX26-notebook.png", animations="disabled")
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
