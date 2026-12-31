"""Review extracted PDF and structural tables beside the source, publish to Data, chart and revoke."""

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
from panel_flowdash import AssetEdge, AssetItem, AssetStore
from playwright.sync_api import expect

from lumen.documents.extractors.base import profile_for, sections
from lumen.documents.extractors.pdf import _extract
from lumen.documents.index import PassageIndex
from lumen.documents.jobs import PDFTables
from lumen.documents.policy import Policy
from lumen.documents.tables import annotate
from lumen.documents.worker import _decode
from lumen.flowdash import (
    ANALYSES_KEY, SOURCE_ID, SQL_ID, TABLE_VIEW_ID, VIEW_ID,
)
from lumen.flowdash.analysis import ANALYSIS_ID
from lumen.flowdash.app import build_project_routes
from lumen.flowdash.documents_routes import document_patterns
from lumen.flowdash.project import DOCUMENT_SERVICE
from lumen.tests.documents._helpers import at
from lumen.tests.documents.pdfs import make_pdf
from lumen.tests.flowdash._documents import _login, app
from lumen.tests.flowdash.test_document_sources import Double

pytestmark = [
    pytest.mark.skipif(os.name != "posix", reason="Local document storage requires POSIX"),
    pytest.mark.skipif(not hasattr(panel_flowdash, "RequestIdentityResolver"), reason="Requires HTTP identity adapter"),
    pytest.mark.filterwarnings("ignore:reference already known"),
]

_PREFIX = "/team/tables"
_HEADERS = ("Order", "Status", "Date", "Amount")
_PAGE1_ROWS = (
    ("A101", "Paid", "2025-01-02", "28.40"),
    ("A102", "Cancelled", "2025-01-03", "90.00"),
    ("A103", "Paid", "2025-01-04", "14.10"),
)
_PAGE2_ROWS = (
    ("=A104", "Paid", "2 0 2 5 - 0 1 - 0 5", "28.40"),
    ("<b>A105</b>", "Paid", "2025-01-06", "12.30"),
    ("A106", "Paid", "2025-01-07", "10.00"),
)


def _shot(page, name: str) -> None:
    if path := os.environ.get("LUMEN_SCREENSHOTS"):
        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=out / f"{name}.png", animations="disabled")


def _sheet(rows, *, headers=_HEADERS):
    content = at(45, 670, "Table 1: Orders")
    lines = (headers, *rows)
    bottom = 650 - len(lines) * 30
    for i, row in enumerate(lines):
        for j, text in enumerate(row):
            content += at(45 + j * 120, 630 - i * 30, text, 10)
    for j in range(5):
        x = 40 + j * 120
        content += f"{x} {bottom} m {x} 650 l S\n".encode()
    for y in range(bottom, 651, 30):
        content += f"40 {y} m 520 {y} l S\n".encode()
    return content


def _grid_boxes(nrows: int, ncols: int = 4) -> list[list[float]]:
    # Coordinates in top-origin display space (media box 612 x 792 -> top = 792).
    boxes = []
    for i in range(nrows):
        top = 792 - (650 - i * 30)
        bottom = top + 30
        for j in range(ncols):
            left = 40 + j * 120
            boxes.append([left, top, left + 120, bottom])
    return boxes


def _extract_ruled(stream, version):
    data = stream.read()
    row_counts = (1 + len(_PAGE1_ROWS), 1 + len(_PAGE2_ROWS))
    number = 1
    while True:
        page = _decode(
            json.dumps(_extract(data, number)).encode(),
            version.document_id, version.version, version.extraction_id, number,
        )
        nrows = row_counts[number - 1] if number <= len(row_counts) else 2
        yield annotate(page, {"method": "ruled", "grids": [_grid_boxes(nrows)]})
        if number == page.page_count:
            break
        number += 1


def _cookies(user: str, secret: str) -> list[dict[str, str]]:
    return [
        {"name": name, "value": value, "domain": "127.0.0.1", "path": "/"}
        for cookie in _login(user, secret).split("; ")
        for name, value in [cookie.split("=", 1)]
    ]


@pytest.fixture
def tables_server(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    secret = os.urandom(24).hex()
    monkeypatch.setenv("PANEL_COOKIE_SECRET", secret)
    monkeypatch.setenv("PANEL_OAUTH_EXPIRY", "1")
    monkeypatch.setattr(pn.config, "authorize_callback", None)
    monkeypatch.setattr(pn.config, "oauth_provider", "github")
    monkeypatch.setattr(pn.state, "encryption", None)
    monkeypatch.setattr(pn.state, "_on_session_created_internal", [])
    monkeypatch.setattr(pn.state, "_on_session_destroyed", [])

    path = tmp_path / "flowdash.yaml"
    path.write_text(yaml.safe_dump({
        "general": {"admins": ["auth:alice"]},
        "documents": {
            "project_id": "reports", "storage": str(tmp_path / "private"), "image": "a" * 64,
            "access": {"allow_users": ["alice", "bob"]},
        },
    }))
    db_path = tmp_path / "dashboards.db"
    routes, project = build_project_routes(
        project=path, project_dir=tmp_path, db_path=db_path, url_prefix=_PREFIX,
    )
    # Register a test Lumen Analysis on each served session's editor context.
    wrapped = {}
    for route_path, factory in routes.items():
        if not callable(factory):
            wrapped[route_path] = factory
            continue

        def _with_analysis(*args, _factory=factory, **kwargs):
            host = _factory(*args, **kwargs)
            if getattr(host, "editor", None) is not None:
                host.editor.context[ANALYSES_KEY] = {"double": Double}
            return host

        wrapped[route_path] = _with_analysis

    service = project.context[DOCUMENT_SERVICE]
    owner = service.session(app("alice", admin=True))
    collection = owner.create_collection()
    owner.set_policy(collection, Policy(readers=frozenset({"bob"})))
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
    try:
        yield wrapped, service, owner, collection, version, secret, db_path, profile
    finally:
        owner.close()
        pn.state.kill_all_servers()


def _save_chart_dashboard(db_path: Path, owner_user: str, ref: str, table: str) -> str:
    store = AssetStore(str(db_path))
    try:
        model = store.create_asset(owner_user, "Orders Total Chart")
        model.items = [
            AssetItem(
                "chart", VIEW_ID,
                config={
                    "spec": {
                        "width": 520, "height": 280, "title": "Orders total by status",
                        "mark": "bar",
                        "encoding": {
                            "x": {"field": "status", "type": "nominal"},
                            "y": {"field": "total", "type": "quantitative"},
                        },
                    },
                },
            ),
            AssetItem("summary", TABLE_VIEW_ID, config={}),
            AssetItem("src", SOURCE_ID, config={"ref": ref}),
            AssetItem(
                "totals", SQL_ID,
                config={"sql": f"SELECT status, SUM(net_amount) AS total FROM {table} GROUP BY status ORDER BY status"},
            ),
            AssetItem("doubled", ANALYSIS_ID, config={"analysis": "double"}),
        ]
        model.edges = [
            AssetEdge("src", "source", "totals", "source"),
            AssetEdge("totals", "result", "doubled", "pipeline"),
            AssetEdge("totals", "result", "chart", "data"),
            AssetEdge("doubled", "result", "summary", "data"),
        ]
        store.save_asset(model)
        return model.asset_id
    finally:
        store.close()


def test_review_publish_chart_provenance_stale_and_revoke(page, browser, tables_server):
    pytest.importorskip("panel_pdf")
    routes, service, owner, collection, version, secret, db_path, profile = tables_server

    page.set_viewport_size({"width": 1440, "height": 960})
    page.context.add_cookies(_cookies("alice", secret))
    serve_component(
        page, routes, subpaths=True, prefix=_PREFIX,
        suffix=f"{_PREFIX}/data/documents/{version.document_id}",
        oauth_provider="github", extra_patterns=document_patterns(service),
    )
    base = page.url.split(_PREFIX)[0] + _PREFIX

    # Extracted Tables appears beside the PDF with warnings, readership, literal HTML/formula and invalid default date.
    panel = page.locator(".lumen-doc-tables-panel")
    expect(panel).to_be_visible(timeout=20000)
    expect(panel).to_contain_text("Table 1: Orders")
    expect(panel).to_contain_text("Confidence: 65% (Medium)")
    expect(panel).to_contain_text("Spaced characters detected in date")
    expect(panel).to_contain_text("Effective readership: Owner (alice) and bob")
    expect(panel).to_contain_text("=A104")
    expect(panel).to_contain_text("<b>A105</b>")
    expect(panel.locator("b")).to_have_count(0)
    expect(panel.locator(".lumen-doc-table-errors")).to_contain_text("cannot convert '2 0 2 5 - 0 1 - 0 5' to date")
    publish_btn = panel.get_by_role("button", name="Publish to Data")
    expect(publish_btn).to_be_disabled()

    # Toggle raw vs normalized values.
    norm_switch = panel.get_by_label("Show normalized values")
    norm_switch.click()
    expect(panel).to_contain_text("Invalid (date): 2 0 2 5 - 0 1 - 0 5")
    norm_switch.click()
    expect(panel).not_to_contain_text("Invalid (date): 2 0 2 5 - 0 1 - 0 5")

    # Select the SECOND repeated 28.40 cell -> jumps PDF to page 2 and highlights that exact cell.
    grid = panel.locator(".lumen-doc-table-grid")
    repeated = grid.get_by_role("button", name="28.40", exact=True)
    expect(repeated).to_have_count(2)
    repeated.nth(1).click()
    expect(panel).to_contain_text("Selected: Row 4, Amount · Page 2")
    reader = page.locator(".pdf-reader")
    cell_hl = reader.get_by_role("button", name=re.compile(r"Row 4, Amount: 28\.40"))
    expect(cell_hl).to_be_in_viewport(timeout=15000)
    expect(page.get_by_text("Page 2 of 2 · Characters", exact=False)).to_be_visible()
    target_text = reader.get_by_text("28.40", exact=True)
    expect(target_text).to_be_visible()
    hl_box, text_box = cell_hl.bounding_box(), target_text.bounding_box()
    assert hl_box and text_box
    assert hl_box["y"] <= text_box["y"] + text_box["height"] / 2 <= hl_box["y"] + hl_box["height"]
    panel.get_by_text("Extracted Tables").scroll_into_view_if_needed()
    _shot(page, "DX34-candidate-review")

    # Turning back to page 1 after selecting a page-2 cell stays on page 1 without page-2 cell highlight.
    page.get_by_role("button", name="Previous page").filter(has_text="Previous page").click()
    expect(page.get_by_text("Page 1 of 2 · Characters", exact=False)).to_be_visible(timeout=10000)
    expect(cell_hl).to_have_count(0)

    # Edit table name, edit Column 4 header, and fix Column 3 invalid type (Date -> Text).
    name_input = panel.get_by_role("textbox", name="Table name")
    name_input.fill("Orders 2025")
    name_input.press("Enter")
    col4_input = panel.get_by_role("textbox", name="Column 4 header")
    col4_input.fill("Net Amount")
    col4_input.press("Enter")
    panel.get_by_role("combobox", name="Column 3 type").click()
    page.get_by_role("option", name="Text", exact=True).click()
    expect(panel.locator(".lumen-doc-table-errors")).to_be_hidden(timeout=10000)
    expect(panel).to_contain_text("SQL target: orders_2025 (t_order (text), status (text), date (text), net_amount (decimal))")
    expect(publish_btn).to_be_enabled()

    # Publish explicitly to Data -> schema inputs lock while published.
    publish_btn.click()
    expect(panel).to_contain_text("Published to Data as orders_2025", timeout=15000)
    expect(name_input).to_be_disabled()
    expect(col4_input).to_be_disabled()
    pub, = owner.tables.available()
    assert pub.table == "orders_2025"

    # Open the published table in Data -> verify drawer and capture screenshot.
    panel.get_by_role("button", name="Open in Data").click()
    expect(page).to_have_url(re.compile(rf"/data\?table={re.escape(pub.ref)}\.orders_2025$"), timeout=15000)
    drawer = page.locator(".flowdash-admin-catalog-drawer")
    expect(drawer).to_be_visible(timeout=15000)
    expect(drawer).to_contain_text("orders_2025")
    expect(drawer).to_contain_text("net_amount", timeout=15000)
    expect(drawer).to_contain_text("Table 1: Orders")
    expect(drawer).to_contain_text("Pages 1-2")
    _shot(page, "DX34-data-drawer")

    # Jump back from Data table drawer to original document region.
    drawer.get_by_role("button", name="View source document").click()
    expect(page).to_have_url(re.compile(rf"/data/documents/{version.document_id}/{version.version}$"), timeout=15000)
    region_hl = reader.get_by_role("button", name="Table 1: Orders")
    expect(region_hl).to_be_visible(timeout=15000)
    region_hl.scroll_into_view_if_needed()
    expect(region_hl).to_be_in_viewport(timeout=10000)
    expect(page.get_by_text("Page 1 of 2 · Characters", exact=False)).to_be_visible()

    # Unpublish removes the table from Data and unlocks schema editing; re-publish for downstream checks.
    page.goto(f"{base}/data/documents/{version.document_id}")
    expect(panel).to_be_visible(timeout=20000)
    unpublish_btn = panel.get_by_role("button", name="Unpublish")
    expect(unpublish_btn).to_be_visible(timeout=10000)
    unpublish_btn.click()
    expect(panel).to_contain_text("Unpublished orders_2025 from Data", timeout=15000)
    expect(unpublish_btn).to_be_hidden()
    expect(panel.get_by_role("textbox", name="Table name")).to_be_enabled()
    assert not owner.tables.available()

    # Re-publish with the same reviewed schema for Bob's session checks.
    publish_btn.click()
    expect(panel).to_contain_text("Published to Data as orders_2025", timeout=15000)
    pub, = owner.tables.available()

    # Second authorized session (Bob): SQL total, Analysis and saved FlowDash chart render and reopen.
    asset_id = _save_chart_dashboard(db_path, "bob", pub.ref, pub.table)
    bob_ctx = browser.new_context(viewport={"width": 1440, "height": 900})
    bob_ctx.add_cookies(_cookies("bob", secret))
    bob_chart = bob_ctx.new_page()
    bob_data = bob_ctx.new_page()
    try:
        bob_chart.goto(f"{base}/asset/{asset_id}")
        canvas = bob_chart.locator(".vega-embed canvas, .vega-embed svg").first
        expect(canvas).to_be_visible(timeout=20000)
        # Analysis doubled Paid (93.2 -> 186.4) and Cancelled (90 -> 180) in the summary table.
        expect(bob_chart.locator(".tabulator-cell")).to_contain_text(["180", "186.4"], timeout=15000)
        canvas.scroll_into_view_if_needed()
        _shot(bob_chart, "DX34-chart")

        # Reopen the saved chart in the same authorized session.
        bob_chart.reload()
        expect(bob_chart.locator(".vega-embed canvas, .vega-embed svg").first).to_be_visible(timeout=20000)
        expect(bob_chart.locator(".tabulator-cell")).to_contain_text(["180", "186.4"], timeout=15000)

        # Bob also sees the published table in Data and can open its drawer.
        bob_data.goto(f"{base}/data?table={pub.ref}.{pub.table}")
        bob_drawer = bob_data.locator(".flowdash-admin-catalog-drawer")
        expect(bob_drawer).to_be_visible(timeout=15000)
        expect(bob_drawer).to_contain_text("net_amount", timeout=15000)

        # Revoke Bob's access from Alice's session -> blocks Bob's chart, analysis, Data drawer and back-link.
        owner.set_policy(collection, Policy())
        expect(bob_drawer).to_be_hidden(timeout=10000)
        expect(bob_data.get_by_text("No tables yet")).to_be_visible(timeout=10000)
        bob_data.goto(f"{base}/data/documents/{version.document_id}/{version.version}")
        expect(bob_data.get_by_text("Document unavailable", exact=False).or_(
            bob_data.get_by_text("Documents unavailable", exact=False)
        ).first).to_be_visible(timeout=15000)

        # Reopening Bob's saved chart must not render the revoked table's chart or analysis data.
        bob_chart.reload()
        expect(bob_chart.locator(".tabulator-cell", has_text="186.4")).to_have_count(0, timeout=10000)
        expect(bob_chart.locator(".vega-embed canvas, .vega-embed svg")).to_have_count(0, timeout=10000)
    finally:
        bob_chart.close()
        bob_data.close()
        bob_ctx.close()

    # Stale submit test: Alice opens a fresh candidate, edits it, then document version changes underneath.
    page.goto(f"{base}/data/documents/{version.document_id}")
    expect(panel).to_be_visible(timeout=20000)
    # After policy change earlier, the old publication was withdrawn by trigger; edit draft so it is dirty.
    panel.get_by_role("combobox", name="Column 3 type").click()
    page.get_by_role("option", name="Text", exact=True).click()
    name_input = panel.get_by_role("textbox", name="Table name")
    name_input.fill("Stale Orders")
    name_input.press("Enter")
    expect(publish_btn).to_be_enabled(timeout=10000)

    # Replace the document with a newer version while Alice still has the older draft open.
    new_pdf = make_pdf(
        at(40, 710, "Revised 28.40") + _sheet((("B201", "Paid", "2025-02-01", "55.00"),)),
    )
    PassageIndex(owner._store).publish(
        owner._store.prepare(collection, "orders.pdf"),
        BytesIO(new_pdf),
        title="Orders report.pdf",
        parser_profile=profile,
        extract=lambda stream, v: [annotate(
            _decode(json.dumps(_extract(stream.read(), 1)).encode(), v.document_id, v.version, v.extraction_id, 1),
            {"method": "ruled", "grids": [_grid_boxes(2)]},
        )],
    )
    service._notify()
    expect(panel).to_contain_text("changed since you opened this review", timeout=10000)
    publish_btn.click()
    expect(panel).to_contain_text("Cannot publish:", timeout=10000)
    assert not owner.tables.available()


def test_structural_locator_provenance_and_grid_pagination(page, reports):
    routes, _, service = reports
    owner = service.session(app("alice", admin=True))
    collection = owner.create_collection()

    html_rows = [[["Metric", 1, 1], ["Value", 1, 1]]]
    for i in range(1, 16):
        html_rows.append([[f"Item {i} <i>raw</i>", 1, 1], [str(i * 10), 1, 1]])
    html_payload = json.dumps({
        "sections": [
            ["caption", 0, 1, 1, "body/table[1]/caption", "Table 2: Metrics", [], []],
            ["table", 1, 2, 18, "body/table[1]", "", html_rows, []],
        ],
    })
    html_profile = profile_for(owner._rights.settings.launcher.profile, "text/html")
    html_version = PassageIndex(owner._store).publish(
        owner._store.prepare(collection, "metrics.html"),
        BytesIO(html_payload.encode()),
        title="Metrics.html",
        parser_profile=html_profile,
        extract=lambda stream, version: sections(stream.read().decode(), version),
    )

    md_rows = [[["Region", 1, 1], ["Count", 1, 1]], [["North", 1, 1], ["7", 1, 1]]]
    md_payload = json.dumps({
        "sections": [
            ["paragraph", 0, 1, 1, "doc/p[1]", "Intro paragraph", [], []],
            ["table", 1, 3, 6, "doc/table[1]", "", md_rows, []],
        ],
    })
    md_profile = profile_for(owner._rights.settings.launcher.profile, "text/markdown")
    md_version = PassageIndex(owner._store).publish(
        owner._store.prepare(collection, "summary.md"),
        BytesIO(md_payload.encode()),
        title="Summary.md",
        parser_profile=md_profile,
        extract=lambda stream, version: sections(stream.read().decode(), version),
    )

    page.set_viewport_size({"width": 1440, "height": 900})
    serve_component(page, routes, suffix=f"/data/documents/{html_version.document_id}", subpaths=True)
    base = page.url.split("/data/")[0]
    panel = page.locator(".lumen-doc-tables-panel")
    expect(panel).to_be_visible(timeout=20000)
    expect(panel).to_contain_text("html:2")
    expect(panel).to_contain_text("Rows 1-10 of 15")
    expect(panel).to_contain_text("Item 1 <i>raw</i>")
    expect(panel.locator("i")).to_have_count(0)
    panel.get_by_role("button", name="Next rows").click()
    expect(panel).to_contain_text("Rows 11-15 of 15")
    expect(panel).to_contain_text("Item 15 <i>raw</i>")

    # Captioned HTML table resolves the table section (html:2), not the caption section (html:1).
    panel.get_by_role("button", name="Publish to Data").click()
    expect(panel).to_contain_text("Published to Data as table_2_metrics", timeout=15000)
    panel.get_by_role("button", name="Open in Data").click()
    drawer = page.locator(".flowdash-admin-catalog-drawer")
    expect(drawer).to_be_visible(timeout=15000)
    expect(drawer).to_contain_text("Section html:2", timeout=15000)
    drawer.get_by_role("button", name="View source document").click()
    expect(page).to_have_url(re.compile(rf"/data/documents/{html_version.document_id}/{html_version.version}$"), timeout=15000)
    expect(page.get_by_text("Section html:2", exact=False)).to_be_visible(timeout=15000)
    expect(page.get_by_text("Item 1 <i>raw</i>", exact=False).first).to_be_visible()
    expect(page.locator("i")).to_have_count(0)

    # Captionless Markdown table resolves markdown:2 on initial open and via Data drawer provenance.
    page.goto(f"{base}/data/documents/{md_version.document_id}")
    expect(panel).to_be_visible(timeout=20000)
    expect(panel).to_contain_text("markdown:2")
    expect(page.get_by_text("Section markdown:2", exact=False)).to_be_visible(timeout=15000)
    panel.get_by_role("button", name="Publish to Data").click()
    expect(panel).to_contain_text("Published to Data as summary_1", timeout=15000)
    panel.get_by_role("button", name="Open in Data").click()
    expect(drawer).to_be_visible(timeout=15000)
    expect(drawer).to_contain_text("Section markdown:2", timeout=15000)
    drawer.get_by_role("button", name="View source document").click()
    expect(page).to_have_url(re.compile(rf"/data/documents/{md_version.document_id}/{md_version.version}$"), timeout=15000)
    expect(page.get_by_text("Section markdown:2", exact=False)).to_be_visible(timeout=15000)
