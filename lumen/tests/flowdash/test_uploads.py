"""Uploading data files: the handler registry, the uploads: section, the store, the dialog and the catalog."""
import asyncio
import hashlib
import io
import json
import logging
import threading

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

pytest.importorskip("duckdb")

from panel.util import edit_readonly
from panel_flowdash import FlowDash
from panel_flowdash.admin import using_app
from panel_flowdash.agent import DashboardOps, FlowDashDeps
from panel_flowdash.auth import Identity
from panel_flowdash.ui import (
    EDIT_COMPACT_BREAKPOINT, ICON_ONLY_WHEN_COMPACT, icon_only_below,
)

from lumen.agent.data import list_tables
from lumen.flowdash import (
    CATALOG_KEY, COMPONENTS, SOURCES_KEY, ProjectCatalog, hidden_tables,
    uploads as uploads_module,
)
from lumen.flowdash.add_data import AddDataDialog
from lumen.flowdash.app import build_routes
from lumen.flowdash.catalog import raw_section
from lumen.flowdash.catalog_admin import CatalogSettings, set_assistant
from lumen.flowdash.project import PROJECT_FILE, ProjectError, load_project
from lumen.flowdash.uploads import (
    UPLOADS_KEY, UploadError, UploadFormat, Uploads, register_upload_handler,
    upload_formats, upload_settings,
)
from lumen.flowdash.uploads_admin import uploads_settings
from lumen.sources.duckdb import DuckDBSource
from lumen.tests.flowdash.util import (
    FILENAME_MARKUP, assert_shown_as_text, markdown_html,
)

CSV = b"region,revenue\nNorth,120.5\nSouth,98\n"

ON = "uploads:\n  enabled: true\n"


class App:
    """The parts of a FlowDash app's session an upload uses."""

    def __init__(self, user="ana", groups=(), admin=False, editor=None):
        self.identity = Identity(user=user, groups=frozenset(groups))
        self.admin = admin
        self.editor = editor
        self.notified = []

    def still_admin(self):
        return self.admin

    # FlowDash's own admin forms ask the app this.
    _still_admin = still_admin

    def notify(self, severity, message, duration=3000):
        self.notified.append((severity, message))


class AnonApp:
    """A session with no real identity, e.g. ``app.identity`` never resolved: what every such session shares."""

    def __init__(self, admin=False):
        self.identity = None
        self.admin = admin

    def still_admin(self):
        return self.admin


def read_notes(context, file, alias, filename):
    """A made-up format: ``key=value`` lines, one row each."""
    import pandas as pd

    rows = [line.split("=", 1) for line in file.read().decode().splitlines() if "=" in line]
    return DuckDBSource.from_df({alias: pd.DataFrame(rows, columns=["key", "value"])})


def await_(coroutine):
    import asyncio

    return asyncio.run(coroutine)


def _excel(**sheets):
    import pandas as pd

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer) as writer:
        for name, frame in sheets.items():
            pd.DataFrame(frame).to_excel(writer, sheet_name=name, index=False)
    return buffer.getvalue()


@pytest.fixture
def project(tmp_path):
    path = tmp_path / PROJECT_FILE
    path.write_text(ON)
    return load_project(path, {SOURCES_KEY: {}})


@pytest.fixture
def uploads(tmp_path, project):
    store = Uploads(tmp_path / "uploads", project.context[SOURCES_KEY], project=project)
    project.context[UPLOADS_KEY] = store
    return store


def _deletes(catalog):
    """Whether the open table's drawer menu offers to delete its upload."""
    return catalog._drawer_menu.visible and any(item["action"] == "delete" for item in catalog._drawer_menu.items)


def test_lumen_registers_its_file_types():
    formats = upload_formats()
    assert {"csv", "tsv", "parquet", "json", "jsonl"} <= set(formats)
    assert formats["csv"].label == "CSV" and formats["xlsx"].requires == ("openpyxl",)


def test_entry_points_and_app_handlers_add_file_types(monkeypatch):
    entry = SimpleNamespace(name=".notes", value="pkg:read_notes", load=lambda: read_notes)
    broken = SimpleNamespace(name="bad", value="pkg:missing", load=lambda: (_ for _ in ()).throw(ImportError()))
    monkeypatch.setattr("importlib.metadata.entry_points", lambda group: [entry, broken] if group == "lumen.upload_handlers" else [])
    uploads_module._entry_point_formats.cache_clear()
    try:
        formats = upload_formats({"CSV": read_notes, "h5": UploadFormat("h5", "HDF5", read_notes, ("no_such_module",))})
    finally:
        uploads_module._entry_point_formats.cache_clear()
    assert formats["notes"].handler is read_notes and "bad" not in formats
    assert formats["csv"].handler is read_notes and "h5" not in formats


def test_register_upload_handler_adds_a_type_for_every_app(monkeypatch):
    monkeypatch.setattr(uploads_module, "_FORMATS", dict(uploads_module._FORMATS))
    register_upload_handler(".Notes", read_notes, label="Notes")
    assert upload_formats()["notes"].label == "Notes"


def test_uploads_are_off_by_default(tmp_path):
    path = tmp_path / PROJECT_FILE
    path.write_text("")
    assert upload_settings(load_project(path, {})) == uploads_module.UploadSettings()
    path.write_text("uploads:\n  enabled: true\n  groups: [analysts]\n  formats: [.CSV, xlsx]\n  max_mb: 5\n")
    settings = upload_settings(load_project(path, {}))
    assert (settings.enabled, settings.groups, settings.formats, settings.max_mb) == (True, ("analysts",), ("csv", "xlsx"), 5)


@pytest.mark.parametrize(("text", "message"), [
    ("uploads:\n  enabled: sure\n", "true or false"),
    ("uploads:\n  max_mb: 0\n", "at least 1"),
    ("uploads:\n  formats: [csv, 'x y']\n", "lists extensions"),
    ("uploads:\n  folder: x\n", "Unknown setting 'folder'"),
])
def test_a_wrong_setting_is_reported(tmp_path, text, message):
    path = tmp_path / PROJECT_FILE
    path.write_text(text)
    with pytest.raises(ProjectError, match=message):
        load_project(path, {})


def test_who_may_upload(tmp_path, project, uploads):
    member, other, admin = App(groups=["analysts"]), App(user="bo"), App(user="cy", admin=True)
    assert uploads.offered(member) and uploads.offered(other)
    project.set("uploads", {"enabled": True, "groups": ["analysts"]})
    assert uploads.offered(member) and not uploads.offered(other) and uploads.offered(admin)
    project.set("uploads", {})
    assert not uploads.offered(admin) and uploads.may_upload(admin) and not uploads.may_upload(member)


def test_an_upload_becomes_a_source_with_who_uploaded_it(tmp_path, uploads):
    upload = uploads.add(CSV, "Regional Sales.csv", app=App())
    assert (upload.ref, upload.tables, upload.uploaded_by, upload.size) == ("regional_sales", ["regional_sales"], "ana", len(CSV))
    source = uploads.sources["regional_sales"]
    assert source.name == "regional_sales"
    assert source.get("regional_sales")["revenue"].tolist() == [120.5, 98.0]
    assert (tmp_path / "uploads" / upload.id / "data.csv").read_bytes() == CSV
    manifest = json.loads((tmp_path / "uploads" / "manifest.json").read_text())
    assert manifest["uploads"][0] == {
        "ref": "regional_sales", "filename": "Regional Sales.csv", "format": "csv", "tables": ["regional_sales"],
        "uploaded_by": "ana", "uploaded_at": upload.uploaded_at, "size": len(CSV), "sheet": None, "id": upload.id,
        "sha256": hashlib.sha256(CSV).hexdigest(),
    }
    assert uploads.add(CSV, "regional_sales.csv", app=App()).ref == "regional_sales_2"


def test_uploads_of_the_same_name_at_once_each_get_a_name_of_their_own(tmp_path, uploads, monkeypatch):
    both_reading = threading.Barrier(2, timeout=10)
    read = Uploads._read

    def slow_read(self, upload, content=None, directory=None):
        both_reading.wait()
        return read(self, upload, content, directory)

    monkeypatch.setattr(Uploads, "_read", slow_read)
    contents = [b"region,revenue\nNorth,1\n", b"region,revenue\nSouth,2\n"]
    with ThreadPoolExecutor(2) as pool:
        added = list(pool.map(lambda content: uploads.add(content, "sales.csv", app=App()), contents))
    assert sorted(u.ref for u in added) == ["sales", "sales_2"]
    assert sorted(u.ref for u in uploads.uploads()) == ["sales", "sales_2"]
    for upload, content in zip(added, contents, strict=True):
        assert uploads.sources[upload.ref].get(upload.tables[0])["revenue"].tolist() == [int(content[-2:-1])]
    manifest = json.loads((tmp_path / "uploads" / "manifest.json").read_text())
    assert sorted(entry["ref"] for entry in manifest["uploads"]) == ["sales", "sales_2"]


@pytest.mark.parametrize(
    ("error", "raised"),
    [(ValueError("unreadable"), UploadError), (KeyboardInterrupt(), KeyboardInterrupt),
     (asyncio.CancelledError(), asyncio.CancelledError)],
    ids=["error", "interrupt", "cancelled"],
)
def test_a_failed_upload_frees_its_name(tmp_path, uploads, monkeypatch, error, raised):
    def broken(self, upload, content=None, directory=None):
        raise error

    with monkeypatch.context() as patch:
        patch.setattr(Uploads, "_read", broken)
        with pytest.raises(raised):
            uploads.add(CSV, "sales.csv", app=App())
    assert not uploads._reserved and not [p for p in (tmp_path / "uploads").iterdir() if p.is_dir()]
    assert uploads.add(CSV, "sales.csv", app=App()).ref == "sales"


def test_picking_a_name_waits_for_an_upload_being_added(uploads):
    picked = []
    with uploads._lock:
        picking = threading.Thread(target=lambda: picked.append(uploads._ref("sales")))
        picking.start()
        picking.join(0.2)
        assert picking.is_alive()
        uploads._reserved.add("sales")
    picking.join(10)
    assert picked == ["sales_2"]


def test_excel_gives_a_table_per_sheet_or_the_sheet_picked(uploads):
    pytest.importorskip("openpyxl")
    content = _excel(Q1={"region": ["North"], "revenue": [1.5]}, Q2={"region": ["South"], "revenue": [2.5]})
    assert uploads.add(content, "sales.xlsx", app=App()).tables == ["sales_q1", "sales_q2"]
    upload = uploads.add(content, "sales.xlsx", "second quarter", app=App(), sheet="Q2")
    assert (upload.ref, upload.tables, upload.sheet) == ("second_quarter", ["second_quarter"], "Q2")
    assert uploads.sources["second_quarter"].get("second_quarter")["region"].tolist() == ["South"]


def test_json_and_parquet_uploads(tmp_path, uploads):
    import pandas as pd

    assert uploads.add(b'[{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]', "rows.json", app=App()).tables == ["rows"]
    pd.DataFrame({"a": [1, 2, 3]}).to_parquet(tmp_path / "f.parquet")
    upload = uploads.add((tmp_path / "f.parquet").read_bytes(), "f.parquet", app=App())
    assert len(uploads.sources[upload.ref].get(upload.ref)) == 3


@pytest.mark.parametrize(("settings", "app", "filename", "content", "message"), [
    ({}, App(), "a.csv", CSV, "turned off for you"),
    ({"enabled": True, "groups": ["analysts"]}, App(), "a.csv", CSV, "turned off for you"),
    ({"enabled": True, "formats": ["parquet"]}, App(), "a.csv", CSV, "Allowed: Parquet"),
    ({"enabled": True}, App(), "notes", CSV, "not a file type"),
    ({"enabled": True, "max_mb": 1}, App(), "a.csv", b"x" * (2**20 + 1), "larger than the 1 MB"),
    ({"enabled": True}, App(), "a.parquet", b"not parquet", "could not be read"),
])
def test_refused_uploads_leave_nothing_behind(tmp_path, project, uploads, settings, app, filename, content, message):
    project.set("uploads", settings)
    with pytest.raises(UploadError, match=message):
        uploads.add(content, filename, app=app)
    assert uploads.sources == {} and uploads.uploads() == []
    assert [p.name for p in (tmp_path / "uploads").glob("*") if p.is_dir()] == []


def test_file_contents_are_not_logged(uploads, caplog):
    secret = b"name,ssn\nAda,123-45-6789\n"
    with caplog.at_level(logging.DEBUG, logger="lumen"):
        uploads.add(secret, "people.csv", app=App())
        with pytest.raises(UploadError):
            uploads.add(b'"unclosed\n123-45-6789', "broken.json", app=App())
    assert "123-45-6789" not in caplog.text
    assert "people.csv" in caplog.text


def test_uploads_are_served_again_after_a_restart(tmp_path, uploads):
    uploads.add(CSV, "sales.csv", app=App())
    restored = Uploads(tmp_path / "uploads", {"turbines": DuckDBSource(uri=":memory:", tables={})})
    restored.restore()
    assert list(restored.sources) == ["turbines", "sales"]
    assert restored.get("sales").uploaded_by == "ana"
    taken = Uploads(tmp_path / "uploads", {"sales": DuckDBSource(uri=":memory:", tables={})})
    taken.restore()
    assert taken.get("sales") is None


def test_an_upload_is_kept_under_a_fixed_name_whatever_it_was_called(uploads):
    filename = "Q1 'final'; \"v2\" (copy).csv"
    preview = uploads.preview(CSV, filename, app=App())
    assert preview.tables == ["q1_final_v2_copy"]
    upload = uploads.add(CSV, filename, app=App())
    assert upload.filename == filename
    assert [p.name for p in uploads.folder(upload).iterdir()] == ["data.csv"]
    assert uploads.sources[upload.ref].get(upload.ref)["revenue"].tolist() == [120.5, 98.0]


def test_queries_on_an_upload_read_only_its_own_files(tmp_path, uploads):
    import duckdb

    outside = tmp_path / "private.csv"
    outside.write_text("secret\nyes\n")
    upload = uploads.add(CSV, "sales.csv", app=App())
    source = uploads.sources["sales"]
    assert source.execute("SELECT SUM(revenue) AS total FROM sales")["total"].tolist() == [218.5]
    sibling = uploads.folder(upload).parent / "other"
    sibling.mkdir()
    (sibling / "data.csv").write_bytes(CSV)
    for sql in (
        f"SELECT * FROM read_csv('{outside}')",
        f"SELECT * FROM read_csv('{sibling / 'data.csv'}')",
        f"SELECT * FROM read_csv('{uploads.folder(upload)}/../other/data.csv')",
        "SELECT * FROM read_csv('https://example.com/data.csv')",
        "INSTALL httpfs",
        "SET enable_external_access = true",
        "RESET lock_configuration",
    ):
        with pytest.raises((duckdb.PermissionException, duckdb.InvalidInputException)):
            source.execute(sql)


@pytest.mark.parametrize("sql", ['INSTALL "h3" FROM community', 'LOAD "h3"', "SET allow_community_extensions = true"])
def test_an_upload_cannot_install_an_extension(uploads, sql):
    import duckdb

    uploads.add(CSV, "sales.csv", app=App())
    source = uploads.sources["sales"]
    with pytest.raises(RuntimeError, match="locked down"):
        source.load_extension("h3")
    with pytest.raises((duckdb.PermissionException, duckdb.InvalidInputException)):
        source.execute(sql)
    assert source.initializers == []


def _frames_as(extension, tmp_path):
    import pandas as pd

    frame = pd.DataFrame({"region": ["North", "South"], "revenue": [120.5, 98.0]})
    if extension == "parquet":
        frame.to_parquet(tmp_path / "f.parquet")
        return (tmp_path / "f.parquet").read_bytes()
    if extension == "xlsx":
        pytest.importorskip("openpyxl")
        return _excel(Sheet1=frame)
    return frame.to_json(orient="records", lines=extension == "jsonl").encode()


@pytest.mark.parametrize("extension", ["parquet", "jsonl", "json", "xlsx"])
def test_every_upload_format_is_confined_to_its_own_folder(tmp_path, uploads, extension):
    import duckdb

    outside = tmp_path / "private.csv"
    outside.write_text("secret\nyes\n")
    upload = uploads.add(_frames_as(extension, tmp_path), f"sales.{extension}", app=App())
    source = uploads.sources[upload.ref]
    table = upload.tables[0]
    assert source.execute(f'SELECT SUM(revenue) AS total FROM "{table}"')["total"].tolist() == [218.5]
    with pytest.raises(duckdb.PermissionException):
        source.execute(f"SELECT * FROM read_csv('{outside}')")


def test_an_upload_whose_connection_cannot_be_confined_is_refused(tmp_path, uploads, monkeypatch):
    upload = uploads.add(CSV, "sales.csv", app=App())
    closed = []

    def fail(self, directories):
        raise RuntimeError("allowed_directories needs DuckDB 1.3")

    monkeypatch.setattr(DuckDBSource, "lock_down", fail)
    monkeypatch.setattr(DuckDBSource, "close", lambda self: closed.append(self))
    with pytest.raises(UploadError):
        uploads.add(CSV, "other.csv", app=App())
    assert "other" not in uploads.sources and closed
    restored = Uploads(tmp_path / "uploads", {})
    restored.restore()
    assert upload.ref not in restored.sources


def test_a_link_under_an_uploads_old_name_is_not_moved_to_its_stored_name(tmp_path, uploads):
    upload = uploads.add(CSV, "sales.csv", app=App())
    folder = uploads.folder(upload)
    (folder / "data.csv").unlink()
    secret = tmp_path / "secret.csv"
    secret.write_text("secret\nyes\n")
    (folder / "sales.csv").symlink_to(secret)
    restored = Uploads(tmp_path / "uploads", {})
    restored.restore()
    assert "sales" not in restored.sources
    assert not (folder / "data.csv").exists()


def test_an_upload_kept_under_its_uploaded_name_is_moved_to_its_stored_name(tmp_path, uploads):
    upload = uploads.add(CSV, "sales.csv", app=App())
    folder = uploads.folder(upload)
    (folder / "data.csv").rename(folder / "sales.csv")
    restored = Uploads(tmp_path / "uploads", {})
    restored.restore()
    assert restored.sources["sales"].get("sales")["revenue"].tolist() == [120.5, 98.0]
    assert [p.name for p in folder.iterdir()] == ["data.csv"]


def test_a_manifest_entry_from_before_uploaders_were_recorded_loads_fine(tmp_path, uploads):
    upload = uploads.add(CSV, "sales.csv", app=App(user="ana"))
    manifest_path = tmp_path / "uploads" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    del manifest["uploads"][0]["uploaded_by"]
    manifest_path.write_text(json.dumps(manifest))
    restored = Uploads(tmp_path / "uploads", {})
    restored.restore()
    restored_upload = restored.get(upload.ref)
    assert restored_upload is not None and restored_upload.uploaded_by == ""
    assert "Only admins" in restored.delete(upload.ref, app=App(user="ana"))[0].message
    assert restored.delete(upload.ref, app=App(admin=True)) == []


def test_every_session_gets_an_upload_and_loses_a_deleted_one(uploads):
    sessions = [App(editor=FlowDash(components=COMPONENTS, context={SOURCES_KEY: {}})) for _ in range(2)]
    # Attached outside any event loop, so changes reach them at once. Once a
    # Playwright test has run in this process, its loop runs on this thread,
    # and callbacks scheduled on it would never run during the test.
    with ThreadPoolExecutor(1) as pool:
        for app in sessions:
            pool.submit(uploads.attach, app).result()
    uploads.add(CSV, "sales.csv", app=sessions[0])
    assert all("sales" in app.editor.context[SOURCES_KEY] for app in sessions)
    assert "Only admins" in uploads.delete("sales", app=App(user="cy"))[0].message
    # sessions[0] uploaded it (as "ana", App's default user), so it, not just an admin, may delete it.
    assert uploads.delete("sales", app=sessions[0]) == []
    assert all("sales" not in app.editor.context[SOURCES_KEY] for app in sessions)
    assert uploads.uploads() == []


def test_the_uploader_may_delete_their_own_upload(uploads):
    upload = uploads.add(CSV, "sales.csv", app=App(user="ana"))
    assert uploads.delete(upload.ref, app=App(user="ana")) == []
    assert "sales" not in uploads.sources and uploads.uploads() == []


def test_a_non_admin_non_uploader_cannot_delete_someone_elses_upload(uploads):
    upload = uploads.add(CSV, "sales.csv", app=App(user="ana"))
    problems = uploads.delete(upload.ref, app=App(user="cy"))
    assert problems and "Only admins" in problems[0].message
    assert "sales" in uploads.sources


def test_an_admin_may_delete_anyones_upload(uploads):
    upload = uploads.add(CSV, "sales.csv", app=App(user="ana"))
    assert uploads.delete(upload.ref, app=App(user="cy", admin=True)) == []
    assert "sales" not in uploads.sources


def test_an_upload_with_no_recorded_uploader_is_only_an_admins_to_delete(uploads):
    import dataclasses

    upload = uploads.add(CSV, "sales.csv", app=App(user="ana"))
    # A record kept from before uploaded_by was recorded, simulated by clearing it.
    uploads._uploads[upload.ref] = dataclasses.replace(upload, uploaded_by="")
    problems = uploads.delete(upload.ref, app=App(user="ana"))
    assert problems and "Only admins" in problems[0].message
    assert uploads.delete(upload.ref, app=App(admin=True)) == []


def test_two_identity_less_sessions_cannot_delete_each_others_or_their_own_upload(uploads):
    """Two sessions that never resolved a real identity both record (and would both claim) "someone", so neither
    may delete the other's upload: only an admin may. This also means the very session that uploaded it cannot
    delete it either, since its own "identity" is just as unverified as the other session's — a deliberate
    tightening, since without it both sessions would look like the same "uploader"."""
    uploader, other = AnonApp(), AnonApp()
    upload = uploads.add(CSV, "sales.csv", app=uploader)
    assert upload.uploaded_by == "someone"

    problems = uploads.delete(upload.ref, app=other)
    assert problems and "Only admins" in problems[0].message
    assert "sales" in uploads.sources

    # Not even the uploading session may delete its own identity-less upload.
    problems = uploads.delete(upload.ref, app=uploader)
    assert problems and "Only admins" in problems[0].message
    assert "sales" in uploads.sources

    assert uploads.delete(upload.ref, app=AnonApp(admin=True)) == []
    assert "sales" not in uploads.sources


def test_a_deleted_upload_waits_in_the_trash_and_can_be_brought_back(uploads):
    import datetime as dt

    upload = uploads.add(CSV, "sales.csv", app=App())
    admin = App(user="cy", admin=True)
    assert uploads.delete("sales", app=admin) == []
    trash = uploads.directory / ".trash" / upload.id
    note = json.loads((trash / "upload.json").read_text())
    assert (trash / "data.csv").read_bytes() == CSV and note["deleted_by"] == "cy"
    assert not uploads.folder(upload).exists()

    uploads.add(CSV, "sales.csv", app=App())
    with pytest.raises(UploadError, match="Only admins"):
        uploads.recover(upload.id, app=App())
    recovered = uploads.recover(upload.id, app=admin)
    assert (recovered.ref, recovered.id, recovered.uploaded_by) == ("sales_2", upload.id, "ana")
    assert uploads.sources["sales_2"].get("sales_2")["revenue"].tolist() == [120.5, 98.0]

    uploads.delete("sales_2", app=admin)
    assert uploads.purge_trash(dt.datetime.now(dt.UTC) + dt.timedelta(days=29)) == []
    assert uploads.purge_trash(dt.datetime.now(dt.UTC) + dt.timedelta(days=31)) == [upload.id]
    assert not trash.exists()


def test_recover_cannot_be_made_to_read_outside_the_trash(tmp_path, uploads):
    admin = App(admin=True)
    # A real deleted upload, so the trash folder it lives beside actually exists.
    upload = uploads.add(CSV, "sales.csv", app=App())
    uploads.delete("sales", app=admin)

    outside = tmp_path / "secret"
    outside.mkdir()
    (outside / "upload.json").write_text(json.dumps({
        "ref": "evil", "id": "evil", "filename": "x", "format": "csv", "tables": [],
        "uploaded_by": "x", "uploaded_at": "2024-01-01T00:00:00", "size": 0,
    }))
    for upload_id in ("../../secret", "..", "../.."):
        with pytest.raises(UploadError, match="no deleted upload"):
            uploads.recover(upload_id, app=admin)
    assert outside.exists() and "evil" not in uploads.sources
    # The real deleted upload is still recoverable by its actual id.
    assert uploads.recover(upload.id, app=admin).ref == "sales"


def test_a_traversal_attempt_in_an_uploaded_filename_is_kept_to_its_own_folder(tmp_path, uploads):
    upload = uploads.add(CSV, "../../etc/notes.csv", app=App())
    assert upload.filename == "notes.csv"
    assert (uploads.folder(upload) / "data.csv").read_bytes() == CSV
    assert not (tmp_path / "etc").exists()
    with pytest.raises(UploadError, match="not a file type"):
        uploads.add(CSV, "..", app=App())


def test_the_add_data_button_shows_on_dashboards_for_someone_who_may_upload(project, uploads):
    app = App(editor=FlowDash(components=COMPONENTS, context={SOURCES_KEY: {}}))
    button = uploads.attach(app)
    assert button._layout in app.editor.toolbar_extra and button._layout.visible
    app.editor.editable = False
    # The label goes where the dashboard bar's own view and edit actions drop theirs.
    assert button._layout.visible and button.button.stylesheets == [ICON_ONLY_WHEN_COMPACT]
    app.editor.editable = True
    assert button._layout.visible and button.button.stylesheets == [icon_only_below(EDIT_COMPACT_BREAKPOINT)]
    project.set("uploads", {})
    button.sync()
    assert not button._layout.visible


def test_the_dialog_uploads_the_file_chosen(uploads):
    pytest.importorskip("openpyxl")
    app = App()
    dialog = AddDataDialog(uploads, app)
    dialog.open()
    dialog.choose(_excel(Q1={"x": [1]}, Q2={"x": [2]}), "Book 1.xlsx")
    assert dialog._name.value == "book_1" and dialog._sheet.visible
    assert list(dialog._sheet.options.values()) == ["", "Q1", "Q2"] and not dialog._submit.disabled
    dialog._sheet.value = "Q2"
    upload = dialog.submit()
    assert upload.tables == ["book_1"] and not dialog._dialog.open
    assert app.notified == [("success", "Added the table book_1 as source book_1; find it in the component list.")]
    dialog.open()
    dialog.choose(CSV, "notes.txt")
    assert dialog._submit.disabled and "not a file type" in dialog._alert.object


def test_the_dialog_refuses_a_file_before_reading_it(project, uploads, monkeypatch):
    from lumen.flowdash import add_data

    read = []
    monkeypatch.setattr(add_data, "excel_sheets", lambda content: read.append(content) or ["Q1"])
    project.set("uploads", {})
    dialog = AddDataDialog(uploads, App())
    dialog.choose(b"PK\x03\x04 not read", "Book 1.xlsx")
    assert read == [] and dialog._content is None and dialog._submit.disabled
    assert "turned off" in dialog._alert.object and dialog._alert.visible
    assert not dialog._sheet.visible


async def test_the_dialog_lists_sheets_off_the_event_loop_only_for_an_uploader(project, uploads, monkeypatch):
    import threading

    from lumen.flowdash import add_data

    pytest.importorskip("openpyxl")
    threads = []

    def sheets(content):
        threads.append(threading.current_thread())
        return ["Q1", "Q2"]

    monkeypatch.setattr(add_data, "excel_sheets", sheets)
    dialog = AddDataDialog(uploads, App())
    dialog.open()
    dialog._file.filename = "Book 1.xlsx"
    await dialog._on_file(SimpleNamespace(new=_excel(Q1={"x": [1]}, Q2={"x": [2]})))
    assert threads and threads[0] is not threading.main_thread()
    assert list(dialog._sheet.options.values()) == ["", "Q1", "Q2"] and dialog._name.value == "book_1"

    project.set("uploads", {})
    dialog._file.filename = "Book 2.xlsx"
    await dialog._on_file(SimpleNamespace(new=b"PK\x03\x04"))
    assert len(threads) == 1 and dialog._content is None and "turned off" in dialog._alert.object


async def test_closing_the_dialog_drops_a_sheet_listing_still_in_flight(uploads, monkeypatch):
    import threading

    from lumen.flowdash import add_data

    started, release = threading.Event(), threading.Event()

    def sheets(content):
        started.set()
        release.wait(5)
        return ["Q1", "Q2"]

    monkeypatch.setattr(add_data, "excel_sheets", sheets)
    dialog = AddDataDialog(uploads, App())
    dialog.open()
    dialog._file.filename = "Book 1.xlsx"
    picking = asyncio.create_task(dialog._on_file(SimpleNamespace(new=b"PK\x03\x04")))
    await asyncio.to_thread(started.wait, 5)
    dialog.close()
    dialog.open()
    release.set()
    await picking
    assert dialog._content is None and dialog._filename == "" and not dialog._sheet.visible
    assert dialog._chosen.object == "No file chosen" and not dialog._previewing.visible


def test_a_refused_file_clears_the_file_chosen_before(project, uploads):
    pytest.importorskip("openpyxl")
    dialog = AddDataDialog(uploads, App())
    dialog.open()
    dialog.choose(_excel(Q1={"x": [1]}, Q2={"x": [2]}), "Book 1.xlsx")
    assert dialog._sheet.visible and dialog._filename == "Book 1.xlsx"
    dialog._previewing.visible = True
    dialog.choose(CSV, "notes.txt")
    assert dialog._content is None and dialog._filename == "" and dialog._submit.disabled
    assert dialog._chosen.object == "No file chosen" and dialog._file.label == "Choose a file"
    assert not dialog._sheet.visible and list(dialog._sheet.options.values()) == [""]
    assert not dialog._previewing.visible and "not a file type" in dialog._alert.object


def test_the_add_data_button_has_no_file_input_until_someone_who_may_upload_opens_it(project, uploads):
    project.set("uploads", {})
    app = App(editor=FlowDash(components=COMPONENTS, context={SOURCES_KEY: {}}))
    button = uploads.attach(app)
    button.open()
    assert button.dialog is None and list(button._layout) == [button.button]
    project.set("uploads", {"enabled": True})
    button.sync()
    button.open()
    assert button.dialog is not None and button.dialog._dialog.open
    assert len(button._layout) == 2


def test_a_custom_handler_goes_through_the_whole_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "turbines.csv").write_text("p_name,p_cap\nAlta,6.0\n")
    (tmp_path / PROJECT_FILE).write_text(ON + "  formats: [csv, notes]\n")
    routes = build_routes(["turbines.csv"], db_path=tmp_path / "dash.db", project=tmp_path / PROJECT_FILE,
                          upload_handlers={".notes": read_notes})
    app = routes["/"]()
    context = app.editor.context
    uploads = context[UPLOADS_KEY]
    assert uploads.directory == tmp_path / "uploads"
    assert "notes" in uploads.allowed() and "json" not in uploads.allowed()

    upload = uploads.add(b"colour=blue\nsize=large\n", "settings.notes", app=App(editor=app.editor))
    assert upload.tables == ["settings"]
    assert context[SOURCES_KEY]["settings"].get("settings")["value"].tolist() == ["blue", "large"]
    assert "settings" in routes["/"]().editor.context[SOURCES_KEY]

    project = app.settings_project()
    with using_app(App(admin=True)):
        rows = {(r["ref"], r["table"]): r for r in CatalogSettings(project).rows()}
    assert rows[("settings", "settings")]["upload"].uploaded_by == "ana"

    deps = FlowDashDeps(DashboardOps(app.editor))
    assert "settings" in await_(list_tables(SimpleNamespace(deps=deps)))
    assert set_assistant(project, "settings", "settings", False, app=App(admin=True)) == []
    assert hidden_tables(context[SOURCES_KEY]["settings"], context) == {"settings"}

    restarted = build_routes(["turbines.csv"], db_path=tmp_path / "dash.db", project=tmp_path / PROJECT_FILE,
                             upload_handlers={"notes": read_notes})["/"]()
    assert restarted.editor.context[SOURCES_KEY]["settings"].get("settings")["key"].tolist() == ["colour", "size"]


def test_the_catalog_lists_uploads_and_an_admin_deletes_one(tmp_path, project, uploads):
    uploads.sources["served"] = DuckDBSource(uri=":memory:", tables={"t": "SELECT 1 AS x"}, name="served")
    uploads.add(CSV, "sales.csv", app=App())
    set_assistant(project, "sales", "sales", False, app=App(admin=True))
    with using_app(App(admin=True)):
        view = CatalogSettings(project)
    assert [c.label for c in view._chip_row] == ["All 2", "served 1", "sales 1", "Assistant off 1"]
    view.filter = "source:sales"
    assert [r["table"] for r in view.visible_rows()] == ["sales"]
    view.open_table("sales", "sales")
    assert _deletes(view) and "Uploaded by" in view._details.object and "<dd>ana</dd>" in view._details.object
    view.ask_delete()
    assert view._confirm_dialog.open and "sales.csv" in view._confirm_text.object
    assert view.delete_upload()
    assert "sales" not in uploads.sources and "sales" not in raw_section(project)
    assert [r["table"] for r in view.rows()] == ["t"]
    view.open_table("served", "t")
    assert not _deletes(view)


def test_the_catalog_upload_button_is_for_admins(project, uploads):
    project.set("uploads", {})
    with using_app(App(admin=True)):
        view = CatalogSettings(project)
    assert view._upload.visible
    view.add_data()
    view._upload_dialog.choose(CSV, "sales.csv")
    assert view._upload_dialog.submit() is not None
    assert [r["table"] for r in view.rows()] == ["sales"]


def test_the_uploads_form_saves_only_what_was_changed(project, uploads):
    with using_app(App(admin=True)):
        form = uploads_settings(project)
    assert form._widgets["formats"].value == list(uploads.formats) and not form.dirty
    form._widgets["formats"].value = ["csv", "xlsx"]
    form._widgets["max_mb"].value = 20
    assert form.dirty and form.save()
    assert load_project(project.path).raw("uploads") == {"enabled": True, "formats": ["csv", "xlsx"], "max_mb": 20}
    form._widgets["formats"].value = list(uploads.formats)
    form._widgets["enabled"].value = False
    assert form.save()
    assert load_project(project.path).raw("uploads") == {"max_mb": 20}


class GroupsApp(App):
    """A session whose app knows some groups, as FlowDash's offers them to its admin forms."""

    def _known_groups(self):
        return ["sales", "finance"]


def test_the_uploads_form_offers_the_known_groups_in_their_order(project, uploads):
    project.set("uploads", {"enabled": True, "groups": ["sales", "finance"]})
    with using_app(GroupsApp(admin=True)):
        form = uploads_settings(project)
    groups = form._widgets["groups"]
    assert list(groups.options.values()) == ["finance", "sales"] and groups.value == ["finance", "sales"]
    groups.value = ["sales", "finance"]
    assert not form.dirty
    groups.value = ["sales"]
    assert form.dirty and form.save()
    assert load_project(project.path).raw("uploads") == {"enabled": True, "groups": ["sales"]}


def test_the_uploads_form_reads_formats_left_out_as_all_and_types_as_their_extensions(project, uploads):
    with using_app(App(admin=True)):
        form = uploads_settings(project)
    formats = form._widgets["formats"]
    assert formats.value == list(uploads.formats) and set(formats.options.values()) == set(uploads.formats)
    project.set("uploads", {"enabled": True, "formats": [".XLSX", "csv"]})
    with using_app(App(admin=True)):
        form = uploads_settings(project)
    assert form._widgets["formats"].value == [e for e in uploads.formats if e in ("csv", "xlsx")]
    assert not form.dirty


def test_the_catalog_switch_applies_to_uploaded_tables(project, uploads):
    uploads.add(CSV, "sales.csv", app=App())
    context = {SOURCES_KEY: uploads.sources, CATALOG_KEY: ProjectCatalog(project)}
    set_assistant(project, "sales", "sales", False, app=App(admin=True))
    assert hidden_tables(uploads.sources["sales"], context) == {"sales"}


@pytest.mark.parametrize("name", ["C:\\Users\\me\\sales.csv", "/home/me/sales.csv", "..\\..\\sales.csv", "../../sales.csv"])
def test_a_chosen_files_directory_part_is_dropped_on_every_os(uploads, name):
    dialog = AddDataDialog(uploads, App())
    dialog.open()
    dialog.choose(CSV, name)
    assert dialog._filename == "sales.csv"


def test_the_dialog_shows_a_chosen_files_name_as_text(uploads):
    dialog = AddDataDialog(uploads, App())
    dialog.open()
    dialog.choose(CSV, f"{FILENAME_MARKUP}.csv")
    assert_shown_as_text(markdown_html(dialog._chosen))
    dialog.choose(CSV, f"{FILENAME_MARKUP}.txt")
    assert dialog._alert.visible
    assert_shown_as_text(markdown_html(dialog._alert))


class CountingAdmin(App):
    """A session that started as an admin, counting how often it is asked whether it still is one."""

    def __init__(self, user="ana", admin=True):
        super().__init__(user=user, admin=admin)
        self.is_admin = True
        self.checks = 0

    def still_admin(self):
        self.checks += 1
        return self.admin

    _still_admin = still_admin


def test_the_catalog_draws_its_upload_rows_without_asking_per_row_whether_the_session_is_admin(project, uploads):
    for i in range(5):
        uploads.add(CSV, f"t{i}.csv", app=App(user="cy"))
    app = CountingAdmin()
    with using_app(app):
        view = CatalogSettings(project)
    app.checks = 0
    view.refresh()
    assert app.checks <= 1
    rows = [row for row in view._table.object if row["id"].startswith("t")]
    assert len(rows) == 5 and all(any(item["action"] == "delete" for item in row["menu"]) for row in rows)


def test_a_session_no_longer_admin_cannot_delete_or_upload_though_its_page_still_offers_it(project, uploads):
    project.set("uploads", {"enabled": True, "groups": ["analysts"]})
    upload = uploads.add(CSV, "sales.csv", app=App(user="cy", admin=True))
    app = CountingAdmin()
    with using_app(app):
        view = CatalogSettings(project)
    # Demoted after its page was drawn: what the page shows follows the session's cached status ...
    app.admin = False
    row = next(row for row in view._table.object if row["id"] == "sales--sales")
    assert any(item["action"] == "delete" for item in row["menu"]) and view.may_add()
    # ... but each change asks again.
    app.checks = 0
    view.ask_delete("sales")
    assert not view.delete_upload() and "Only admins" in view._alert.object
    assert app.checks >= 1 and uploads.get(upload.ref) is not None
    problems = uploads.delete(upload.ref, app=app)
    assert problems and "Only admins" in problems[0].message
    assert uploads.get(upload.ref) is not None
    with pytest.raises(UploadError):
        uploads.add(CSV, "more.csv", app=app)
    assert not uploads.may_delete(upload, app) and not uploads.offered(app)


def _enter(widget, typed=None):
    """Press Enter in ``widget`` the way its browser model does: Enter first, then the text typed is committed."""
    from panel.util import edit_readonly

    if typed is not None:
        with edit_readonly(widget):
            widget.value_input = typed
    widget.param.trigger("enter_pressed")


async def test_enter_twice_during_one_add_adds_the_upload_once(uploads, monkeypatch):
    import threading

    started, release = threading.Event(), threading.Event()
    add = uploads.add
    calls = []

    def slow_add(*args, **kwargs):
        calls.append(args)
        started.set()
        release.wait(5)
        return add(*args, **kwargs)

    monkeypatch.setattr(uploads, "add", slow_add)
    dialog = AddDataDialog(uploads, App())
    dialog.open()
    dialog.choose(CSV, "sales.csv")
    adding = asyncio.create_task(dialog._on_submit())
    await asyncio.to_thread(started.wait, 5)
    assert dialog._submit.disabled and dialog._submit.loading
    clicks = dialog._submit.clicks
    _enter(dialog._name)
    await dialog._on_submit()
    assert dialog._submit.clicks == clicks and dialog.submit() is None
    release.set()
    await adding
    assert len(calls) == 1 and [u.ref for u in uploads.uploads()] == ["sales"]
    assert not dialog._submit.loading


@pytest.fixture
def deferred(monkeypatch):
    """Previews read later, as on a server, run with ``deferred.finish()``."""
    from lumen.flowdash import nodes

    queued = []

    def in_background(work, done, pool=None):
        queued.append((work, done))

    monkeypatch.setattr(nodes, "in_background", in_background)

    def finish():
        while queued:
            work, done = queued.pop(0)
            work()
            done()

    return SimpleNamespace(queued=queued, finish=finish)


def test_enter_after_typing_a_new_table_name_adds_it_once_its_preview_is_read(uploads, deferred):
    dialog = AddDataDialog(uploads, App())
    dialog.open()
    dialog.choose(CSV, "sales.csv")
    deferred.finish()
    assert not dialog._submit.disabled
    clicks = dialog._submit.clicks
    _enter(dialog._name, "renamed")
    assert dialog._name.value == "renamed" and dialog._submit.disabled
    assert dialog._submit.clicks == clicks
    deferred.finish()
    assert dialog._submit.clicks == clicks + 1 and dialog._preview.ref == "renamed"


@pytest.mark.parametrize("change", ["edit", "failure", "close", "mode"])
def test_a_pending_enter_is_dropped_when_its_preview_no_longer_applies(uploads, deferred, monkeypatch, change):
    dialog = AddDataDialog(uploads, App(admin=True))
    dialog.open()
    dialog.choose(CSV, "sales.csv")
    deferred.finish()
    clicks = dialog._submit.clicks
    preview = uploads.preview
    if change == "failure":
        monkeypatch.setattr(uploads, "preview", lambda *a, **k: (_ for _ in ()).throw(UploadError("nope")))
    _enter(dialog._name, "renamed")
    if change == "edit":
        dialog._name.value = "again"
    elif change == "failure":
        deferred.finish()
        assert dialog._alert.visible
        monkeypatch.setattr(uploads, "preview", preview)
    elif change == "close":
        dialog.close()
    else:
        dialog._mode.active = 1
        dialog._mode.active = 0
    deferred.finish()
    if change == "failure":
        # A failed read leaves the name: a later successful read must not add on the old Enter.
        dialog._refresh_preview()
        deferred.finish()
    assert dialog._submit.clicks == clicks


def test_enter_in_location_while_it_is_read_does_not_connect_what_is_typed_after(uploads, deferred, tmp_path, monkeypatch):
    (tmp_path / "sales.csv").write_bytes(CSV)
    (tmp_path / "other.csv").write_bytes(CSV)
    connected = []
    monkeypatch.setattr(uploads, "connect", lambda *a, **k: connected.append(a) or SimpleNamespace(ref="other"))
    dialog = AddDataDialog(uploads, App(admin=True))
    dialog.open("connect", location=str(tmp_path / "sales.csv"))
    dialog._refresh_preview()
    assert dialog._previewing.visible and dialog._submit.disabled
    clicks = dialog._submit.clicks
    _enter(dialog._location)
    with edit_readonly(dialog._location):
        dialog._location.value_input = str(tmp_path / "other.csv")
    deferred.finish()
    assert dialog._submit.clicks == clicks and not connected and dialog._dialog.open
    # A fresh Enter once the submit is enabled runs it.
    assert not dialog._submit.disabled
    _enter(dialog._location)
    assert dialog._submit.clicks == clicks + 1 and len(connected) == 1


def test_typing_after_enter_in_the_table_name_withdraws_it(uploads, deferred):
    dialog = AddDataDialog(uploads, App())
    dialog.open()
    dialog.choose(CSV, "sales.csv")
    deferred.finish()
    clicks = dialog._submit.clicks
    _enter(dialog._name, "renamed")
    assert dialog._pending_enter is not None
    # Live typing changes value_input only; value stays at the name the preview reads.
    with edit_readonly(dialog._name):
        dialog._name.value_input = "corrected"
    deferred.finish()
    assert dialog._name.value == "renamed" and dialog._submit.clicks == clicks
    assert dialog._dialog.open and uploads.uploads() == []


async def test_picking_a_new_file_stops_the_old_one_being_added(uploads, deferred, monkeypatch):
    from lumen.flowdash import add_data

    started, release = threading.Event(), threading.Event()

    def sheets(content):
        started.set()
        release.wait(5)
        return ["Q1", "Q2"]

    monkeypatch.setattr(add_data, "excel_sheets", sheets)
    dialog = AddDataDialog(uploads, App())
    dialog.open()
    dialog.choose(CSV, "sales.csv")
    _enter(dialog._name, "renamed")
    assert dialog._pending_enter is not None
    clicks = dialog._submit.clicks
    dialog._file.filename = "new.xlsx"
    picking = asyncio.create_task(dialog._on_file(SimpleNamespace(new=b"PK\x03\x04")))
    await asyncio.to_thread(started.wait, 5)
    # While the new file's sheets are listed, the old file can be added neither by Enter nor by a click.
    deferred.finish()
    assert dialog._submit.disabled and dialog._pending_enter is None and dialog._preview is None
    _enter(dialog._name)
    await dialog._on_submit()
    assert dialog._submit.clicks == clicks and uploads.uploads() == [] and dialog._dialog.open
    # Renaming starts no preview of the old file, so an Enter in the new name has nothing to add.
    assert dialog._content is None and dialog._file.label == "Choose a file"
    assert "sales.csv" not in dialog._chosen.object
    _enter(dialog._name, "replacement_table")
    deferred.finish()
    assert dialog._submit.clicks == clicks and uploads.uploads() == [] and dialog._dialog.open
    release.set()
    await picking
    assert dialog._filename == "new.xlsx"
