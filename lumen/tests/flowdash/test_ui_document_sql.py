"""Browser tests for quoted cells, SQL-backed charts with provenance, review notices and denied mixed scopes."""

from __future__ import annotations

import json
import os
import re

from io import BytesIO
from pathlib import Path

import panel as pn
import panel_flowdash
import pytest
import yaml

pytest.importorskip("duckdb")
pytest.importorskip("pypdfium2")
pytest.importorskip("pypdf")
pytest.importorskip("pytest_playwright")

from panel.tests.util import serve_component
from panel_flowdash.auth import Permission
from panel_flowdash.home import DataChip
from playwright.sync_api import expect
from pydantic_ai.messages import ToolReturnPart
from pydantic_ai.models.function import DeltaToolCall, FunctionModel

from lumen.agent.documents import REVIEW_NEEDED
from lumen.documents.index import PassageIndex
from lumen.documents.jobs import PDFTables
from lumen.documents.policy import Policy
from lumen.flowdash import CATALOG_KEY, Catalog
from lumen.flowdash.app import build_project_routes
from lumen.flowdash.documents_routes import document_patterns
from lumen.flowdash.home import DOCUMENT_PREFIX, chip_id
from lumen.flowdash.nodes import bind_source
from lumen.flowdash.project import DOCUMENT_SERVICE
from lumen.sources.duckdb import DuckDBSource
from lumen.tests.documents._helpers import at
from lumen.tests.documents.pdfs import make_pdf
from lumen.tests.flowdash._documents import _login, app
from lumen.tests.flowdash.test_ui_document_tables import (
    _PAGE1_ROWS, _PAGE2_ROWS, _extract_ruled, _sheet,
)

pytestmark = [
    pytest.mark.skipif(os.name != "posix", reason="Local document storage requires POSIX"),
    pytest.mark.skipif(not hasattr(panel_flowdash, "RequestIdentityResolver"), reason="Requires HTTP identity adapter"),
    pytest.mark.filterwarnings("ignore:reference already known"),
]

_PREFIX = "/team/docsql"
_COLS = (("Order", "text"), ("Status", "text"), ("Date", "text"), ("Net Amount", "decimal"))


def _shot(page, name: str) -> None:
    if path := os.environ.get("LUMEN_SCREENSHOTS"):
        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=out / f"{name}.png", animations="disabled")


def _cookies(user: str, secret: str) -> list[dict[str, str]]:
    return [
        {"name": name, "value": value, "domain": "127.0.0.1", "path": "/"}
        for cookie in _login(user, secret).split("; ")
        for name, value in [cookie.split("=", 1)]
    ]


def _confined_crm() -> DuckDBSource:
    src = DuckDBSource(uri=":memory:", name="crm")
    src.connection.execute("CREATE TABLE secrets AS SELECT 'TOP_SECRET' AS secret")
    src.connection.execute("CREATE TABLE regions AS SELECT 'A101' AS t_order, 'North' AS region")
    src.tables = {
        "secrets": src.sql_expr.format(table="secrets"),
        "regions": src.sql_expr.format(table="regions"),
    }
    src.lock_down([])
    return src


@pytest.fixture
def doc_sql_server(tmp_path, monkeypatch, require_document_chat):
    monkeypatch.chdir(tmp_path)
    secret = os.urandom(24).hex()
    monkeypatch.setenv("PANEL_COOKIE_SECRET", secret)
    monkeypatch.setenv("PANEL_OAUTH_EXPIRY", "1")
    monkeypatch.setattr(pn.config, "authorize_callback", None)
    monkeypatch.setattr(pn.config, "oauth_provider", "github")
    monkeypatch.setattr(pn.state, "encryption", None)
    monkeypatch.setattr(pn.state, "_on_session_created_internal", [])
    monkeypatch.setattr(pn.state, "_on_session_destroyed", [])

    calls: list[list] = []
    state = {"pub": None, "doc_id": None}

    async def stream(messages, info):
        calls.append(messages.copy())
        part = messages[-1].parts[-1]
        question = ""
        for msg in messages:
            for p in msg.parts:
                if hasattr(p, "content") and isinstance(p.content, str) and not isinstance(p, ToolReturnPart):
                    question = p.content
        if isinstance(part, ToolReturnPart):
            content = part.content
            if part.tool_name == "list_document_tables":
                if "total" in question.lower() or "chart" in question.lower():
                    yield REVIEW_NEEDED
                else:
                    tbl = content["tables"][0]
                    yield {0: DeltaToolCall(name="quote_document_cell", json_args=json.dumps({
                        "document_id": tbl["document_id"],
                        "candidate_id": tbl["candidate_id"],
                        "row": 1,
                        "column": "Amount",
                    }))}
            elif part.tool_name == "quote_document_cell":
                yield f"The first order amount is 28.40 {content['cell']['marker']}"
            elif part.tool_name == "list_tables":
                pub = state["pub"]
                yield {0: DeltaToolCall(name="add_sql", json_args=json.dumps({
                    "source": pub.ref,
                    "name": "status_totals",
                    "sql": (
                        "SELECT status, SUM(net_amount) AS total "
                        f"FROM {pub.table} GROUP BY status ORDER BY status"
                    ),
                }))}
            elif part.tool_name == "add_sql":
                yield {0: DeltaToolCall(name="add_chart", json_args=json.dumps({
                    "data": "status_totals",
                    "name": "status_chart",
                    "spec": {
                        "width": 460,
                        "height": 180,
                        "title": "Orders total by status",
                        "mark": "bar",
                        "encoding": {
                            "x": {"field": "status", "type": "nominal"},
                            "y": {"field": "total", "type": "quantitative"},
                        },
                    },
                }))}
            elif part.tool_name == "add_chart":
                yield "Paid orders total 93.20 and cancelled orders total 90.00."
            else:
                yield "NO_ANSWER"
        elif ("chart" in question.lower() or "status" in question.lower()) and state["pub"] is not None:
            yield {0: DeltaToolCall(name="list_tables", json_args="{}")}
        else:
            yield {0: DeltaToolCall(name="list_document_tables", json_args="{}")}

    model = FunctionModel(stream_function=stream, model_name="scripted")
    monkeypatch.setattr("lumen.agent.local.resolve_model", lambda key: model)

    path = tmp_path / "flowdash.yaml"
    path.write_text(yaml.safe_dump({
        "general": {"admins": ["auth:alice"]},
        "documents": {
            "project_id": "reports",
            "storage": str(tmp_path / "private"),
            "image": "a" * 64,
            "access": {"allow_users": ["alice", "bob"]},
            "assistant_models": ["scripted"],
        },
    }))
    routes, project = build_project_routes(
        project=path, project_dir=tmp_path, db_path=tmp_path / "dashboards.db",
        url_prefix=_PREFIX, agent_model="scripted",
    )
    hosts: list = []
    wrapped = {}
    for route_path, factory in routes.items():
        if not callable(factory):
            wrapped[route_path] = factory
            continue

        def _wrap(*args, _factory=factory, **kwargs):
            host = _factory(*args, **kwargs)
            if getattr(host, "editor", None) is not None:
                crm = _confined_crm()
                bind_source(host.editor, crm, "crm")
                host.editor.context[CATALOG_KEY] = Catalog(
                    table_access={"crm": {"secrets": Permission.from_spec(deny_users=["bob"])}},
                )
                hosts.append(host)
            return host

        wrapped[route_path] = _wrap

    service = project.context[DOCUMENT_SERVICE]
    owner = service.session(app("alice", admin=True))
    collection = owner.create_collection()
    owner.set_policy(collection, Policy(readers=frozenset({"bob"}), assistant=True))
    pdf_bytes = make_pdf(
        at(40, 710, "Abstract 28.40") + _sheet(_PAGE1_ROWS),
        _sheet(_PAGE2_ROWS),
    )
    profile = PDFTables(launcher=owner._rights.settings.launcher).profile
    version = PassageIndex(owner._store).publish(
        owner._store.prepare(collection, "orders.pdf"),
        BytesIO(pdf_bytes),
        title="Orders report.pdf",
        parser_profile=profile,
        extract=_extract_ruled,
    )
    state["doc_id"] = version.document_id
    try:
        yield wrapped, service, owner, version, secret, calls, state, hosts
    finally:
        owner.close()
        pn.state.kill_all_servers()


def _ask_explore(page, question: str) -> None:
    composer = page.locator(".flowdash-explore textarea").filter(visible=True).first
    composer.fill(question)
    composer.press("Enter")


def test_quoted_cell_and_review_needed_notice_permission_gating(page, browser, doc_sql_server):
    routes, service, _owner, _version, secret, _calls, _state, _hosts = doc_sql_server
    page.set_viewport_size({"width": 1440, "height": 900})
    page.context.add_cookies(_cookies("alice", secret))
    serve_component(
        page, routes, subpaths=True, prefix=_PREFIX, suffix=_PREFIX,
        oauth_provider="github", extra_patterns=document_patterns(service),
    )
    base = page.url.split(_PREFIX)[0] + _PREFIX

    # 1. Manager alice picks Orders report.pdf and asks for a direct cell quote (no SQL!).
    chips = page.locator(".flowdash-home-chips")
    chips.get_by_role("button", name=re.compile(r"Orders report\.pdf")).first.click(timeout=20000)
    composer = page.locator(".flowdash-home-ask textarea").first
    composer.fill("What does row A101 say?")
    composer.press("Enter")
    page.get_by_role("button", name="Allow this question").click(timeout=15000)
    answer = page.locator(".fd-private-answer:visible")
    expect(answer).to_contain_text("The first order amount is 28.40", timeout=15000)
    expect(answer.locator(".lumen-sql-provenance-card")).to_have_count(0)
    answer.get_by_role("button", name="Inspect source 1").click()
    meta_line = page.locator(".lumen-citation-meta-line").first
    expect(meta_line).to_be_visible(timeout=10000)
    expect(meta_line).to_contain_text("table cell")
    expect(page.get_by_text("28.40", exact=True).first).to_be_visible()
    if page.locator(".pdf-reader").count():
        expect(page.locator(".pdf-reader").get_by_text("28.40").first).to_be_visible(timeout=15000)
    _shot(page, "DX35-quoted-cell")

    # 2. Asking for a total when no approved table exists renders review-needed notice WITH Review in Data for alice.
    _ask_explore(page, "What is the total amount?")
    page.get_by_role("button", name="Allow this question").click(timeout=15000)
    notice = page.locator(".lumen-review-needed-notice:visible")
    expect(notice).to_be_visible(timeout=15000)
    expect(notice).to_contain_text("Table review required")
    review_btn = notice.get_by_role("button", name="Review in Data")
    expect(review_btn).to_be_visible()
    _shot(page, "DX35-review-needed-notice")
    review_btn.click()
    expect(page.locator(".lumen-doc-tables-panel")).to_be_visible(timeout=20000)

    # 3. Reader bob sees the review-needed notice WITHOUT any Review in Data link!
    bob_ctx = browser.new_context(viewport={"width": 1440, "height": 900})
    try:
        bob_ctx.add_cookies(_cookies("bob", secret))
        bob_page = bob_ctx.new_page()
        bob_page.goto(base)
        bob_page.locator(".flowdash-home-chips").get_by_role("button", name=re.compile(r"Orders report\.pdf")).first.click(timeout=20000)
        bob_composer = bob_page.locator(".flowdash-home-ask textarea").first
        bob_composer.fill("What is the total amount?")
        bob_composer.press("Enter")
        bob_page.get_by_role("button", name="Allow this question").click(timeout=15000)
        bob_notice = bob_page.locator(".lumen-review-needed-notice:visible")
        expect(bob_notice).to_be_visible(timeout=15000)
        expect(bob_notice).to_contain_text("Ask a document manager to review and publish")
        expect(bob_notice.get_by_role("button", name="Review in Data")).to_have_count(0)
    finally:
        bob_ctx.close()


def test_sql_backed_chart_values_provenance_and_denied_mixed_scope(page, doc_sql_server):
    routes, service, owner, version, secret, calls, state, hosts = doc_sql_server
    review, = owner.tables.candidates(version.document_id)
    pub = owner.tables.publish(review, "Orders 2025", _COLS)
    state["pub"] = pub

    page.set_viewport_size({"width": 1440, "height": 900})
    page.context.add_cookies(_cookies("bob", secret))
    serve_component(
        page, routes, subpaths=True, prefix=_PREFIX, suffix=_PREFIX,
        oauth_provider="github", extra_patterns=document_patterns(service),
    )

    # 1. Published document table chip appears for bob; asking for a total + chart runs add_sql + add_chart.
    chips = page.locator(".flowdash-home-chips")
    chips.get_by_text(re.compile(r"orders_2025")).first.click(timeout=20000)
    composer = page.locator(".flowdash-home-ask textarea").first
    composer.fill("What is the total by status? Show a chart.")
    composer.press("Enter")
    page.get_by_role("button", name="Allow this question").click(timeout=15000)

    prov_card = page.locator(".lumen-sql-provenance-card:visible")
    expect(prov_card).to_be_visible(timeout=60000)
    expect(prov_card).to_contain_text("Computed by SQL")
    expect(prov_card).to_contain_text("Node: status_totals")
    expect(prov_card).to_contain_text("orders_2025")
    expect(prov_card).to_contain_text("Orders report.pdf")
    expect(prov_card).to_contain_text(f"v{version.version[:8]}")
    expect(prov_card).not_to_contain_text(":r")

    # Verify the Vega chart rendered in the SQL result view and holds the exact computed SQL values.
    result_view = page.locator(".lumen-sql-result-view:visible")
    expect(result_view).to_be_visible(timeout=15000)
    expect(result_view.locator("canvas, svg").first).to_be_visible(timeout=15000)
    expect(page.locator(".fd-private-answer:visible")).to_contain_text("Paid orders total 93.20")
    expect(page.locator(".fd-private-answer:visible")).to_contain_text("cancelled orders total 90.00")
    result_view.scroll_into_view_if_needed()
    _shot(page, "DX35-sql-provenance-card")

    # Verify the actual underlying SQL node data in the live session matches exact values.
    bob_host = hosts[-1]
    selection = bob_host.document_chat._views["explore"]
    frame = selection.sql_ops.node_output("status_totals.data")
    totals = dict(zip(frame["status"].tolist(), [round(float(v), 2) for v in frame["total"].tolist()], strict=True))
    assert totals == {"Cancelled": 90.0, "Paid": 93.2}

    # 2. Denied mixed scope (published doc + ACL-denied ordinary table crm::secrets) is refused before calling model.
    calls_before = len(calls)
    bob_host.document_chat.set_scope([
        DataChip(id=DOCUMENT_PREFIX + version.document_id, label="Orders report.pdf"),
        DataChip(id=chip_id("crm", "secrets"), label="secrets"),
    ])
    _ask_explore(page, "Join orders with secrets.")
    expect(page.get_by_text("Selected data is unavailable in this scope.", exact=False)).to_be_visible(timeout=10000)
    assert len(calls) == calls_before
