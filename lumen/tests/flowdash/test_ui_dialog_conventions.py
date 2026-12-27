"""
Lumen's FlowDash dialogs follow FlowDash's dialog conventions: a close
button at the top right, the primary action contained at the bottom right
with Cancel as text to its left, red when it destroys something, content
lined up with the title, Escape to cancel and focus on the first field.
"""
import re

from types import SimpleNamespace

import panel as pn
import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pytest_playwright")

from panel.tests.util import serve_component, wait_until
from panel_flowdash import MemoryAssetStore
from panel_flowdash.admin import using_app
from playwright.sync_api import expect

from lumen.flowdash import SOURCES_KEY, UPLOADS_KEY
from lumen.flowdash.add_data import AddDataDialog
from lumen.flowdash.add_documents import AddDocuments, AddRemote
from lumen.flowdash.catalog_admin import CatalogSettings
from lumen.flowdash.document_connections import PROVIDERS
from lumen.flowdash.metrics_admin import MetricsSettings
from lumen.flowdash.project import PROJECT_FILE, load_project
from lumen.flowdash.uploads import Uploads
from lumen.tests.flowdash.test_metrics_admin import YAML as METRICS_YAML, Admin
from lumen.tests.flowdash.test_uploads import CSV, ON, App

pytestmark = pytest.mark.filterwarnings("ignore:reference already known")

# Material UI's default error.main.
ERROR_COLOR = "rgb(211, 47, 47)"

_TEXT_LEFT = """(el) => {
  const range = document.createRange()
  range.selectNodeContents(el)
  return range.getBoundingClientRect().left
}"""

# The element that has the focus, looking through shadow roots.
_FOCUSED_TAG = """() => {
  let active = document.activeElement
  while (active && active.shadowRoot && active.shadowRoot.activeElement) active = active.shadowRoot.activeElement
  return active ? active.tagName.toLowerCase() : null
}"""


def _uploads(tmp_path):
    path = tmp_path / PROJECT_FILE
    path.write_text(ON + "general:\n  admins: [ana]\n")
    project = load_project(path, {SOURCES_KEY: {}})
    uploads = Uploads(tmp_path / "uploads", project.context[SOURCES_KEY], project=project)
    project.context[UPLOADS_KEY] = uploads
    return project, uploads


def _add_data(tmp_path):
    _, uploads = _uploads(tmp_path)
    dialog = AddDataDialog(uploads, App())
    return dialog, dialog._dialog, dialog.open


def _delete_upload(tmp_path):
    project, uploads = _uploads(tmp_path)
    uploads.add(CSV, "sales.csv", app=App())
    with using_app(App(admin=True)):
        view = CatalogSettings(project)
    return view._confirm_dialog, view._confirm_dialog, lambda: view.ask_delete("sales")


def _delete_metric(tmp_path):
    from lumen.sources.duckdb import DuckDBSource

    data = tmp_path / "turbines.csv"
    data.write_text("p_name,t_state,p_year,p_cap,t_cap\nAlta,TX,2010,6.0,2.0\n")
    source = DuckDBSource(uri=":memory:", tables={"turbines": f"SELECT * FROM read_csv_auto('{data}')"})
    path = tmp_path / PROJECT_FILE
    path.write_text(METRICS_YAML)
    project = load_project(path, {SOURCES_KEY: {"turbines": source}})
    with using_app(Admin(store=MemoryAssetStore())):
        view = MetricsSettings(project)
    return view._dialog, view._dialog, lambda: view.ask_delete("fleet")


def _connect_remote(tmp_path):
    remote = AddRemote(SimpleNamespace(session=None))
    remote.update(SimpleNamespace(providers={"http": PROVIDERS["http"]}, scans=[]))
    return remote.dialog, remote.dialog, remote.open


def _upload_documents(tmp_path):
    documents = AddDocuments(SimpleNamespace(session=None))
    documents._limit = 10 * 1024**2
    return documents.dialog, documents.dialog, documents.open


# name: (build, title, primary, cancel, destructive, text under the title, has a text field)
DIALOGS = {
    "add-data": (_add_data, "Add data", "Add table", "Cancel", False, "Everyone who can open the app", True),
    "delete-upload": (_delete_upload, "Delete upload?", "Delete upload", "Cancel", True, "are deleted for everyone",
                      False),
    "delete-metric": (_delete_metric, "Delete metric fleet?", "Delete metric", "Cancel", True, "be undone", False),
    "connect-remote": (_connect_remote, "Connect remote documents", "Save and sync", "Cancel", False,
                       "Private to you", True),
    "upload-documents": (_upload_documents, "Upload documents", None, "Done", False, "PDF, Markdown", False),
}


def _box(locator):
    box = locator.bounding_box()
    assert box is not None
    return box


def _open(page, tmp_path, name):
    build, title, *_ = DIALOGS[name]
    component, dialog, open_ = build(tmp_path)
    opener = pn.ui.Button(label="Open dialog")
    opener.on_click(lambda _event: open_())
    serve_component(page, pn.Column(opener, component))
    page.get_by_role("button", name="Open dialog").click()
    shown = page.get_by_role("dialog").filter(has_text=title)
    expect(shown).to_be_visible(timeout=15000)
    return dialog, shown


@pytest.mark.parametrize("name", list(DIALOGS))
def test_a_lumen_dialog_follows_the_footer_and_title_conventions(page, tmp_path, name):
    _, title, primary_name, cancel_name, destructive, text, _ = DIALOGS[name]
    _, shown = _open(page, tmp_path, name)

    paper = _box(shown)
    close = _box(shown.get_by_role("button", name="close"))
    cancel_button = shown.get_by_role("button", name=cancel_name, exact=True)
    expect(cancel_button).to_have_class(re.compile(r"\bMuiButton-text\b"))
    cancel = _box(cancel_button)
    right = cancel
    if primary_name is not None:
        primary_button = shown.get_by_role("button", name=primary_name, exact=True)
        expect(primary_button).to_have_class(re.compile(r"\bMuiButton-contained\b"))
        if destructive:
            assert primary_button.evaluate("(el) => getComputedStyle(el).backgroundColor") == ERROR_COLOR
        right = primary = _box(primary_button)
        assert cancel["x"] + cancel["width"] <= primary["x"] + 1
        assert abs((cancel["y"] + cancel["height"] / 2) - (primary["y"] + primary["height"] / 2)) <= 1
    assert 0 <= paper["x"] + paper["width"] - (right["x"] + right["width"]) <= 24
    assert right["y"] > close["y"] and close["x"] + close["width"] > right["x"]

    title_left = shown.get_by_text(title, exact=True).evaluate(_TEXT_LEFT)
    text_left = shown.get_by_text(text).first.evaluate(_TEXT_LEFT)
    assert abs(text_left - title_left) <= 1


@pytest.mark.parametrize("name", list(DIALOGS))
def test_escape_closes_a_lumen_dialog_and_its_first_field_has_the_focus(page, tmp_path, name):
    *_, has_field = DIALOGS[name]
    dialog, shown = _open(page, tmp_path, name)

    if has_field:
        wait_until(lambda: page.evaluate(_FOCUSED_TAG) in ("input", "textarea"), page)
    page.keyboard.press("Escape")

    expect(shown).to_be_hidden()
    wait_until(lambda: dialog.open is False, page)


def test_enter_in_the_table_name_adds_the_upload(page, tmp_path):
    _, uploads = _uploads(tmp_path)
    (tmp_path / "sales.csv").write_bytes(CSV)
    dialog = AddDataDialog(uploads, App())
    opener = pn.ui.Button(label="Open dialog")
    opener.on_click(lambda _event: dialog.open())
    serve_component(page, pn.Column(opener, dialog))
    page.get_by_role("button", name="Open dialog").click()
    shown = page.get_by_role("dialog").filter(has_text="Add data")
    page.locator(".flowdash-upload-file input[type=file]").set_input_files(str(tmp_path / "sales.csv"))
    name = shown.get_by_label("Table name")
    expect(name).to_have_value("sales", timeout=15000)
    expect(shown.get_by_role("button", name="Add table", exact=True)).to_be_enabled(timeout=15000)

    name.click()
    page.keyboard.press("Enter")

    expect(shown).to_be_hidden(timeout=15000)
    wait_until(lambda: [u.ref for u in uploads.uploads()] == ["sales"], page)


def test_connect_a_source_is_a_tab(page, tmp_path):
    _, uploads = _uploads(tmp_path)
    dialog = AddDataDialog(uploads, App(admin=True))
    opener = pn.ui.Button(label="Open dialog")
    opener.on_click(lambda _event: dialog.open())
    serve_component(page, pn.Column(opener, dialog))
    page.get_by_role("button", name="Open dialog").click()
    shown = page.get_by_role("dialog").filter(has_text="Add data")

    shown.get_by_role("tab", name="Connect a source").click()

    expect(shown.get_by_role("tab", name="Connect a source")).to_have_attribute("aria-selected", "true")
    wait_until(lambda: dialog.connecting, page)
    expect(shown.get_by_role("button", name="Connect source", exact=True)).to_be_disabled()
