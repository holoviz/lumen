"""The signed-in session's Documents page in Data."""

from __future__ import annotations

import asyncio
import sqlite3

from contextlib import suppress
from datetime import UTC, datetime
from functools import partial

import panel as pn

from panel_flowdash.ui.text import escape_markdown

from ..documents import DocumentError
from ..documents.chunking import Section
from ..documents.index import _read
from ..documents.models import Page
from ..documents.policy import unavailable
from ..documents.text import TextEvidence
from .access_editor import document_access_editor
from .add_documents import AddDocuments, AddRemote
from .doc_tables_ui import (
    ExtractedTablesPanel, TableProvenance, provenance_highlights,
)
from .doc_viewer_pane import (
    DocumentDetail, ocr_language, ocr_layer_words, plain_text,
)
from .document_connections import SCHEDULE
from .documents import PAGE_SIZE, Folder

_ERRORS = (DocumentError, OSError, sqlite3.Error, ValueError)
_UNAVAILABLE = "Documents unavailable. Reopen the session to check your access."
_REMEDY = {
    "ocr_missing": "Install Tesseract and the selected language pack in the local parser image, then retry.",
    "ocr_failed": "Check the local Tesseract installation and language pack, then retry.",
    "ocr_empty": "No new text recognized. Check the language or use a clearer scan.",
    "timeout": "Processing timed out. Split the PDF and retry.",
    "page_limit": "Split the PDF into smaller files. OCR can process up to 25 scanned pages per file.",
    "pixel_limit": "Reduce the page dimensions and retry.",
    "memory_limit": "Reduce the size of the scan and retry.",
    "output_limit": "Reduce the amount of text per page and retry.",
    "encrypted": "Remove password protection and sync again.",
    "empty": "Replace empty files and sync again.",
    "encoding": "Save the file as UTF-8 and sync again.",
    "format": "Choose PDF, Markdown, HTML, text or Office (.docx, .pptx, .xlsx) files.",
    "missing_extra": "Install lumen[docs-office] or add Office readers to the parser image, then retry.",
    "corrupt": "Repair damaged files and sync again.",
    "limit": "Reduce the file size and sync again.",
    "changed": "Files changed during indexing. Sync again.",
    "unavailable": "Check folder access and retry.",
}
_ACTIONS = {
    "sync": "Sync now", "pause": "Pause", "resume": "Resume", "cancel": "Cancel",
    "retry": "Retry failed", "confirm": "Confirm large sync",
}
_BASE = "/data/documents"


def _bytes(size):
    if size < 1024:
        return f"{size:,} bytes"
    for unit in ("KiB", "MiB", "GiB"):
        size /= 1024
        if size < 1024:
            return f"{size:,.1f} {unit}"
    return f"{size / 1024:,.1f} TiB"


def _flex(*items):
    return pn.ui.FlexBox(*items, margin=0, sizing_mode="stretch_width", sx={"gap": 1, "alignItems": "center"})


def _button(label, callback, **kwargs):
    button = pn.ui.Button(label=label, margin=0, size="small", **kwargs)
    button.on_click(callback)
    return button


def _confirmation(title, question, button, note, action, cancel):
    async def submit(_):
        await action()

    return pn.ui.Paper(
        pn.ui.Typography(escape_markdown(question), variant="h6", margin=0), plain_text(title),
        pn.ui.Typography(escape_markdown(note), variant="body2", margin=0),
        _flex(_button(button, submit, color="error", variant="contained"), _button("Cancel", cancel, variant="text")),
        variant="outlined", sizing_mode="stretch_width", sx={"p": 2, "gap": 1.5},
    )


class _ScanCard:
    def __init__(self, scan, control, remote):
        self.remote = remote
        self.edit = _button("Edit connection", lambda _: remote.open(self.scan), variant="text", visible=False)
        self.heading = pn.ui.Typography("", variant="subtitle1", margin=0)
        self.summary = pn.ui.Typography("", variant="body2", margin=0)
        self.progress = pn.ui.LinearProgress(value=0, margin=0, sizing_mode="stretch_width")
        self.problems = pn.ui.Typography("", color="warning", variant="body2", margin=0)
        self.buttons = {key: _button(label, partial(control, scan.collection, key), variant="outlined")
                        for key, label in _ACTIONS.items()}
        self.layout = pn.ui.Paper(
            self.heading, self.summary, self.progress, self.problems, _flex(*self.buttons.values(), self.edit),
            variant="outlined", margin=0, sizing_mode="stretch_width", sx={"p": 2, "gap": 1},
        )

    def update(self, scan):
        self.scan = scan
        self.edit.visible = bool(scan.remote and scan.remote.kind in self.remote.providers)
        self.edit.disabled = not self.remote.editable(scan)
        state = scan.state
        held = state.startswith("held_")
        stage = "Paused" if held else "Awaiting confirmation" if state == "paused" else state.capitalize()
        done = scan.files - scan.queued
        self.summary.object = f"{done:,d} of {scan.files:,d} processed · {scan.queued:,d} queued · {escape_markdown(_bytes(scan.size))}"
        if scan.ocr_language:
            self.summary.object += f" · Local OCR ({scan.ocr_language})"
        self.progress.visible = bool(scan.files)
        self.progress.value = round(100 * done / max(scan.files, 1))
        problems = [f"{count} failed: {_REMEDY.get(code, 'Check the PDF and retry.')}" for code, count in scan.errors.items()]
        if state == "paused":
            if scan.remote:
                problems.append("This prefix exceeds the discovery limit. Confirm to continue, or cancel and narrow the prefix or filters.")
            else:
                problems.append("This folder exceeds the discovery limit. Confirm to continue, or cancel and narrow the folder.")
        elif state == "failed" and not problems:
            if scan.remote:
                problems.append("Check the destination, credentials, document type and size limit, then sync again.")
            else:
                problems.append("Discovery stopped. Check the mount and folder access, then sync again.")
        self.problems.object = "\n\n".join(map(escape_markdown, problems))
        self.problems.visible = bool(problems)
        if state == "paused":
            actions = {"confirm", "cancel"}
        elif held:
            actions = {"resume", "cancel"}
        elif state in ("indexing", "discovering", "retrying"):
            actions = {"pause", "cancel"}
        elif scan.running:
            stage = "Starting"
            actions = {"cancel"}
        else:
            actions = {"sync", "retry"} if scan.errors and state == "failed" else {"sync"}
        self.heading.object = f"**{escape_markdown(scan.alias)}** · {escape_markdown(scan.collection[:8])} · {escape_markdown(stage)}"
        for key, button in self.buttons.items():
            button.visible = key in actions
            button.disabled = scan.running and key not in ("pause", "cancel")


class _Management:
    """Keep a draft while paging, but never carry it across a grant or version change."""

    def __init__(self, view):
        self.view = view
        self.layout = pn.ui.Column(sizing_mode="stretch_width", sx={"gap": 1})
        self._target = None

    def clear(self):
        self._target = None
        self.layout.clear()

    def update(self, snapshot):
        item, sharing = snapshot.selected, snapshot.sharing
        upload = item and item.version and item.collection in snapshot.destinations
        if not sharing and not upload:
            self.clear()
            return
        key = sharing.collection_id if sharing else item.collection
        target = (key, item.key if item else None, item.version if item else None, sharing)
        if target == self._target:
            return
        self._target = target
        session = self.view.session
        panel = pn.ui.Column(sizing_mode="stretch_width")

        def cancel(_):
            panel.clear()

        def edit(document_id, _):
            async def submit(policy):
                await self.view._change(session.set_policy, key, policy, document_id=document_id,
                                        revision=sharing.revision)

            panel[:] = [document_access_editor(
                sharing, snapshot.rules, document=document_id is not None,
                on_save=submit, on_cancel=cancel,
            )]

        def confirm(_):
            days = session.retention_days
            if not days:
                note = "Retention is off. This cannot be undone."
            elif snapshot.admin:
                note = f"An administrator can restore it privately for {days} days."
            else:
                note = f"The file counts toward your quota for {days} days unless you purge it from Trash."
            effect = ("This removes the file from search." if upload else
                      "This stops processing and removes the file from search and sync. The source file stays in place.")
            panel[:] = [_confirmation(
                item.title, "Remove document?", "Confirm removal", f"{effect} {note}",
                partial(self.view._change, session.delete, item.key, version=item.version), cancel,
            )]

        buttons = []
        if sharing:
            buttons.append(_button("Collection access", partial(edit, None), variant="outlined", icon="folder_shared"))
            if item:
                buttons.append(_button("Document access", partial(edit, item.key), variant="outlined", icon="lock"))
        if item:
            buttons.append(_button("Remove", confirm, variant="text", color="error", icon="delete_outline"))
        if not sharing:
            self.layout.objects = [_flex(pn.ui.HSpacer(), *buttons), panel]
            return
        policy = sharing.restriction or sharing.collection
        readers = sharing.collection.readers & policy.readers
        audience = f"{len(readers)} invited" if readers else "Private"
        assistant = "On" if policy.assistant and sharing.collection.assistant else "Off"
        heading = pn.ui.Typography(f"Overview · {escape_markdown(audience)} · Assistant: {escape_markdown(assistant)}", variant="subtitle2", margin=0)
        self.layout.objects = [_flex(heading, pn.ui.HSpacer(), *buttons), panel]


class DocumentsView(pn.viewable.Viewer):
    """Keep the controls mounted. Only the server loop reads or updates widgets."""

    def __init__(self, session, navigate):
        super().__init__()
        self.session = session
        self._navigate = navigate
        self._active = False
        self._timer = self._task = self._watcher = self._tick = None
        self._generation = self._offset = self._next_read = 0
        self._cards = {}
        self._rows = {}
        self._items = {}
        self._admin = False
        self._selected = ""
        self._target = self._version = None
        self._trash = False
        self._deleted = None
        self._trash_offset = 0
        self.trash = _button("Trash", self._toggle_trash, icon="delete_outline", variant="text", visible=False)
        self.bin = pn.ui.Column(sizing_mode="stretch_width", sx={"gap": 2})
        self._collection_access = _Management(self)
        self._document_access = _Management(self)
        self._ocr_task = None
        self._table_highlights = ()
        self._table_active_highlight = None
        self._table_locator = None
        self._section_locator = None
        self._provenance_pending = False
        self.message = pn.ui.Typography("", variant="body2", color="warning", margin=0)
        self.summary = pn.ui.Typography("", variant="body2", margin=0)
        self.jobs = pn.ui.Column(margin=0, sizing_mode="stretch_width", sx={"gap": 1})
        self.rows = pn.ui.Column(margin=0, sizing_mode="stretch_width", sx={"gap": 1})
        self.upload = AddDocuments(self)
        self.remote = AddRemote(self)
        self.add = _button("Connect folder", self._toggle, icon="create_new_folder", visible=False)
        self._build_form()
        self.search = pn.ui.TextInput(label="Find by name", size="small", width=190)
        self.collection = pn.ui.Select(label="Collection", options={"All": ""}, size="small", width=165)
        self.kind = pn.ui.Select(label="Type", options={
            "All": "", "PDF": "pdf", "Markdown": "md", "HTML": "html", "Text": "txt",
            "Word": "docx", "PowerPoint": "pptx", "Excel": "xlsx",
        }, size="small", width=135)
        stages = ("Direct", "Queued", "Indexing", "Ready", "Needs OCR", "Failed")
        self.status = pn.ui.Select(label="Status", options={"All": "", **{k: k for k in stages}}, size="small", width=135)
        for widget in (self.search, self.collection, self.kind, self.status):
            widget.param.watch(self._filter, "value")
        self.previous = _button("Previous", partial(self._move, -PAGE_SIZE), variant="text")
        self.next = _button("Next", partial(self._move, PAGE_SIZE), variant="text")
        self.range = pn.ui.Typography("", variant="caption")
        self.library = pn.ui.Column(
            _flex(pn.ui.Typography("Documents", variant="h5", margin=0), pn.ui.HSpacer(), self.trash, self.add,
                  self.remote.button, self.upload.button),
            self.remote.dialog, self.upload.dialog, self.form, self.summary, self.jobs,
            _flex(self.search, self.collection, self.kind, self.status),
            self._collection_access.layout, self.rows, _flex(self.previous, self.range, self.next),
            margin=0, sizing_mode="stretch_width", min_width=0, sx={"gap": 2}, visible=False,
        )
        self.tables = ExtractedTablesPanel(session, navigate, self._on_table_highlight, self._refresh)
        self.detail = DocumentDetail(lambda: self._navigate(_BASE), self._turn, self._recognize, self._cancel_ocr,
                                     self._pdf_failed, self._go_to_page, self._ocr_requested, beside=self.tables)
        self._file = pn.ui.Column(self._document_access.layout, self.detail, sizing_mode="stretch_width", sx={"gap": 2})
        self._layout = pn.ui.Column(self.message, margin=0, sizing_mode="stretch_width", min_width=0)

    async def _change(self, operation, *args, **kwargs):
        self.message.object = ""
        try:
            await asyncio.to_thread(operation, *args, **kwargs)
        except _ERRORS:
            self.message.object = "Change unavailable. Check your access and the original file."
        self._refresh()

    def _toggle_trash(self, _):
        self._trash = not self._trash
        self._trash_offset = 0
        self._deleted = None
        self.message.object = ""
        self._refresh()

    def _trash_row(self, item):
        session = self.session
        panel = pn.ui.Column(sizing_mode="stretch_width")

        async def restore(_):
            await self._change(session.restore, item.document_id, version=item.version)

        def confirm(_):
            panel[:] = [_confirmation(
                item.title, "Permanently delete?", "Delete permanently", "This cannot be undone.",
                partial(self._change, session.purge, item.document_id, version=item.version), lambda _: panel.clear(),
            )]

        date = datetime.fromtimestamp(item.deadline, UTC).strftime("%Y-%m-%d %H:%M UTC")
        recovery = (
            pn.ui.Typography("Replaced by a newer file", variant="body2", margin=0) if item.displaced else
            _button("Restore privately", restore, variant="outlined", visible=self._admin)
        )
        return pn.ui.Paper(
            plain_text(item.title),
            _flex(pn.ui.Typography(f"Expires {escape_markdown(date)}", variant="body2", margin=0), pn.ui.HSpacer(), recovery,
                  _button("Purge", confirm, color="error", variant="text")), panel,
            variant="outlined", sizing_mode="stretch_width", sx={"p": 2, "gap": 1},
        )

    def _trash_page(self, delta, _):
        if self._trash and self._deleted is not None:
            self._trash_offset += delta
            self._update_trash(self._deleted[1])

    def _update_trash(self, items):
        last = max(0, (len(items) - 1) // PAGE_SIZE * PAGE_SIZE)
        offset = self._trash_offset = min(last, max(0, self._trash_offset))
        if self._deleted == (offset, items):
            return
        self._deleted = (offset, items)
        note = ("Restored files are private with assistant access off. Old links stay unavailable." if self._admin else
                "Purge a file to free space in your upload quota. This cannot be undone.")
        self.bin.objects = [
            _flex(pn.ui.Typography("Document trash", variant="h5", margin=0), pn.ui.HSpacer(),
                  _button("Back to documents", self._toggle_trash, icon="arrow_back", variant="text")),
            pn.ui.Typography(escape_markdown(note) if items else "No deleted documents.", variant="body2", margin=0),
            *(self._trash_row(item) for item in items[offset:offset + PAGE_SIZE]),
        ]
        if last:
            self.bin.append(_flex(
                _button("Previous", partial(self._trash_page, -PAGE_SIZE), disabled=not offset),
                _button("Next", partial(self._trash_page, PAGE_SIZE), disabled=offset == last),
            ))

    def _build_form(self):
        self.root = pn.ui.Select(label="Approved root", options=[], width=180, size="small")
        self.folder = pn.ui.TextInput(label="Relative subfolder", max_length=512, width=200, size="small")
        self.patterns = pn.ui.TextInput(label="Filename globs", placeholder="*.pdf, *.PDF", width=200, size="small")
        self.schedule = pn.ui.Select(label="Schedule", width=160, size="small", options=SCHEDULE)
        self.auto_ocr = pn.ui.Checkbox(label="Run local OCR on scans during sync")
        self.language = ocr_language()
        self.auto_ocr.link(self.language, value="visible")
        self.language.visible = self.auto_ocr.value
        self.estimate = pn.ui.Typography("", variant="body2")
        self.start = _button("Start sync", self._start)
        self.form = pn.ui.Paper(
            _flex(self.root, self.folder, self.patterns, self.schedule),
            _flex(self.auto_ocr, self.language),
            _flex(_button("Estimate", self._estimate, variant="outlined"), self.start, self.estimate),
            margin=0, sizing_mode="stretch_width", variant="outlined", visible=False, sx={"p": 2, "gap": 1},
        )

    def _toggle(self, event):
        self.estimate.object = ""
        self.form.visible = not self.form.visible

    def _folder(self):
        return Folder(self.root.value, self.folder.value, self.patterns.value, self.schedule.value,
                      self.language.value if self.auto_ocr.value else None)

    async def _estimate(self, event):
        choice = self._folder()
        try:
            count, size, over = await asyncio.to_thread(self.session.estimate, choice)
        except _ERRORS:
            message = "Check the folder and globs."
        else:
            suffix = " or more. Sync will pause for confirmation." if over else ""
            message = f"{count:,} files · {_bytes(size)}{suffix}"
        if choice == self._folder():
            self.estimate.object = escape_markdown(message)

    async def _start(self, event):
        if self.start.disabled:
            return
        self.message.object = ""
        self.start.disabled = True
        try:
            collection = await asyncio.to_thread(self.session.add_folder, self._folder())
        except _ERRORS:
            self.message.object = "Cannot connect. Check the approved folder and your access."
        else:
            self.form.visible = False
            self.auto_ocr.value = False
            await self._control(collection, "sync", event)
        finally:
            self.start.disabled = False

    async def _control(self, collection, action, event):
        self.message.object = ""
        try:
            await self.session.control(collection, action)
        except _ERRORS:
            if collection in self._cards and self._cards[collection].scan.remote:
                self.message.object = "Cannot change this sync. Check the connection and your access."
            else:
                self.message.object = "Cannot change this sync. Check the mount and your access."
        self._refresh()

    def _cancel_ocr(self, event=None):
        if self._ocr_task:
            self._ocr_task.cancel()

    async def _recognize(self, event):
        detail = self.detail
        item = detail.item
        if self._ocr_task or not self._active or not item or not item.ocr_pages or item.ocr_limited:
            return
        self._ocr_task = task = asyncio.current_task()

        def update(done):
            if self._ocr_task is task and self._active:
                detail.progress.object = f"Running OCR · {done} of {item.ocr_pages} pages"

        def progress(done):
            self._doc.add_next_tick_callback(partial(update, done))

        with pn.io.hold():
            self.message.object = ""
            detail.run.disabled = detail.language.disabled = detail.cancel.visible = True
            update(0)
        try:
            await self.session.recognize(item, detail.language.value, progress)
        except asyncio.CancelledError:
            if self._active:
                self.message.object = "OCR cancelled. Run OCR again to retry."
        except _ERRORS as exc:
            code = exc.code if isinstance(exc, DocumentError) else "unavailable"
            self.message.object = escape_markdown(_REMEDY.get(code, "Check the local parser image and your access, then retry OCR."))
        finally:
            self._ocr_task = None
            with pn.io.hold():
                detail.run.disabled = detail.language.disabled = detail.cancel.visible = False
            self._refresh()

    def _filter(self, event):
        self._offset = 0
        self._refresh()

    def _move(self, delta, event):
        self._offset = max(0, self._offset + delta)
        self._refresh()

    def _turn(self, delta):
        self._go_to_page(max(1, self._number + delta))

    def _go_to_page(self, number):
        if self._number != number:
            self._table_locator = None
            if self._target and isinstance(self._target[0], (TextEvidence, TableProvenance)):
                self._target = None
            self._number = number
            if self.tables.visible:
                self._table_highlights, self._table_active_highlight = self.tables.highlights_for_page(number)
            self._refresh()

    def _on_table_highlight(self, page_number, locator, specs, active, *, user_action=False):
        had_target = False
        if user_action and self._target is not None:
            self._target = None
            self._provenance_pending = False
            had_target = True
        self._table_highlights = specs
        self._table_active_highlight = active
        if locator is not None:
            self._table_locator = locator
            if had_target or locator != self._section_locator:
                self._refresh()
            return
        self._table_locator = None
        if page_number is not None and (page_number != self._number or had_target):
            self._number = page_number
            self._refresh()
        elif page_number is not None:
            self.detail.set_highlights(page_number, specs, active)

    async def _ocr_requested(self, _number, reader, page_num, generation):
        item = self.detail.item
        if not self._active or not item or not item.version:
            return None
        extraction_id = self.detail._extraction_id
        if not extraction_id:
            return []
        store = self.session._store

        def read():
            with store.transaction() as db:
                row = store._current(db, item.key, version=item.version, extraction_id=extraction_id)
                if row["policy_revision"] != item.revision:
                    raise unavailable()
                build = db.execute(
                    "SELECT * FROM versions JOIN passage_builds USING (extraction_id) WHERE version = ?",
                    (row["version"],),
                ).fetchone()
                if not build or build["extraction_id"] != extraction_id:
                    raise unavailable()
                return _read(db, build, page_num)

        try:
            page = await asyncio.to_thread(read)
        except _ERRORS as exc:
            if not self._active or self.detail.preview._reader is not reader or reader.document_generation != generation:
                return None
            if isinstance(exc, DocumentError) and exc.code == "invalid_page":
                return []
            self._unavailable_later()
            return None
        current_item = self.detail.item
        if (not self._active or
                self.detail.preview._reader is not reader or
                reader.document_generation != generation or
                reader.page != page_num or
                current_item is None or
                (current_item.key, current_item.version, current_item.revision) != (item.key, item.version, item.revision) or
                self.detail._extraction_id != extraction_id):
            return None
        try:
            with store.transaction() as db:
                row = store._current(db, item.key, version=item.version, extraction_id=extraction_id)
                if row["policy_revision"] != item.revision:
                    raise unavailable()
        except _ERRORS:
            self._unavailable_later()
            return None
        return ocr_layer_words(page)

    def _pdf_failed(self, _number, denied):
        item = self.detail.item
        store = self.session._store
        try:
            with store.transaction() as db:
                row = store._current(db, item.key, version=item.version,
                                     extraction_id=self._target[0].extraction_id if self._target else None)
        except _ERRORS:
            return self._unavailable()
        if denied or row["policy_revision"] != item.revision:
            self._unavailable()
        else:
            self.detail.preview.fallback()

    def _clear_detail(self):
        self.detail.update(None, None)
        self.tables.clear()
        self._table_highlights = ()
        self._table_active_highlight = None
        self._table_locator = None
        self._section_locator = None
        self._provenance_pending = False
        self._document_access.clear()
        self._target = None

    def _unavailable_later(self):
        # Called from the OCR request coroutine, which runs without the document lock.
        def apply():
            if self._active:
                self._unavailable()

        pn.state.execute(apply, schedule=True)

    def _unavailable(self):
        self._generation += 1
        self._clear_detail()
        self._collection_access.clear()
        self.upload.dialog.open = self.remote.dialog.open = False
        self.message.object = _UNAVAILABLE
        self._layout[:] = [self.message]

    def show(self, selected=""):
        selected, _, version = selected.partition("/")
        if not self._active or (selected, version) != (self._selected, self._version):
            self._clear_detail()
            self.message.object = ""
        self._trash = False
        self._selected, self._version, self._boost = selected, version, bool(selected)
        if version:
            if target := self.session.take_source_target(selected, version):
                self._target = target
                self._provenance_pending = isinstance(target[0], TableProvenance)
        if self._target and isinstance(self._target[0], TextEvidence):
            self._number = self._target[0].position
        else:
            self._number = self._target[0].page if self._target else 1
        if not self._active:
            self._doc = pn.state.curdoc
            self._loop = asyncio.get_running_loop()
            self._active = True
            self.session.on_change = self._invalidate
            self.session.on_close = self.stop
            self._location = pn.state.location
            if self._location is not None:
                self._watcher = self._location.param.watch(self._leave, "pathname")
        self._refresh()

    def _leave(self, event):
        if (event.new or "").rstrip("/") != (event.old or "").rstrip("/"):
            self.stop()

    def stop(self):
        if not self._active:
            return
        self._active = False
        self._clear_detail()
        self._collection_access.clear()
        self.upload.dialog.open = self.remote.dialog.open = False
        self._cancel_ocr()
        self._generation += 1
        self.session.on_change = self.session.on_close = None
        if self._watcher:
            self._location.param.unwatch(self._watcher)
            self._watcher = None
        for pending in (self._timer, self._task):
            if pending:
                pending.cancel()
        if self._tick is not None and self._doc is not None:
            with suppress(ValueError):  # Bokeh may have removed it during teardown.
                self._doc.remove_next_tick_callback(self._tick)
        self._timer = self._task = self._tick = None

    def _invalidate(self):
        if self._active and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._refresh)

    def _refresh(self):
        if not self._active:
            return
        self._generation += 1
        if not self._timer and not self._task and self._tick is None:
            self._timer = self._loop.call_at(max(self._loop.time(), self._next_read), self._begin)

    def _begin(self):
        self._timer = None
        self._next_read = self._loop.time() + 0.5
        query = dict(name=self.search.value or "", collection=self.collection.value, kind=self.kind.value,
                     status=self.status.value, offset=self._offset, selected=self._selected, number=self._number,
                     boost=self._boost, upload_ids=self.upload.jobs)
        if self._target and isinstance(self._target[0], (TextEvidence, TableProvenance)) and self._target[0].locator:
            query['section'] = self._target[0].locator
        elif self._table_locator:
            query['section'] = self._table_locator
        self._task = self._loop.create_task(self._read(self._generation, query))

    def _read_tables(self, item):
        if not item or not item.version:
            return (), ()
        try:
            reviews = self.session.tables.candidates(item.key)
        except _ERRORS:
            return (), ()
        if not reviews:
            return (), ()
        try:
            published = self.session.tables.available(item.key)
        except _ERRORS:
            published = ()
        return reviews, published

    async def _read(self, generation, query):
        reviews = published = ()
        try:
            if self._trash:
                snapshot = await asyncio.to_thread(self.session.trash)
            else:
                snapshot = await asyncio.to_thread(self.session.library, **query)
                if snapshot is not None and snapshot.selected is not None:
                    reviews, published = await asyncio.to_thread(self._read_tables, snapshot.selected)
        except _ERRORS:
            snapshot = None
        finally:
            if self._task is asyncio.current_task():
                self._task = None
        if self._active:
            self._tick = self._doc.add_next_tick_callback(partial(self._apply, generation, snapshot, reviews, published))

    def _apply(self, generation, snapshot, reviews=(), published=()):
        self._tick = None
        if not self._active:
            return
        if generation != self._generation:
            self._refresh()
            return
        if snapshot is None:
            self._unavailable()
            return
        self._boost = False
        with pn.io.hold():
            if self.message.object == _UNAVAILABLE:
                self.message.object = ""
            if self._trash:
                self._update_trash(snapshot)
                content = self.bin
            elif self._selected:
                item = snapshot.selected
                if self._version and (not item or item.version != self._version):
                    self._unavailable()
                    return
                target = None
                provenance = None
                select_candidate = None
                try:
                    pdf = None
                    if item and item.version and not isinstance(snapshot.page, Section):
                        pdf = self.session.viewer_source(item.key, item.version)
                    if self._target:
                        citation, number, revision = self._target
                        if isinstance(citation, TableProvenance):
                            if citation.locator and (
                                not isinstance(snapshot.page, Section) or snapshot.page.locator != citation.locator
                            ):
                                self._unavailable()
                                return
                            if revision != item.revision:
                                self._unavailable()
                                return
                            self.session._store.resolve(
                                item.key, version=item.version, extraction_id=citation.extraction_id,
                            )
                            provenance = citation
                            if self._provenance_pending:
                                select_candidate = number
                                self._provenance_pending = False
                        else:
                            if isinstance(citation, TextEvidence) and (
                                not isinstance(snapshot.page, Section) or snapshot.page.locator != citation.locator or
                                snapshot.page.text[citation.start:citation.end] != citation.quote
                            ):
                                self._unavailable()
                                return
                            if revision != item.revision:
                                self._unavailable()
                                return
                            self.session._store.resolve(
                                item.key, version=item.version, extraction_id=citation.extraction_id,
                            )
                            target = citation, number
                except _ERRORS:
                    return self._unavailable()
                self._document_access.update(snapshot)
                if isinstance(snapshot.page, Section):
                    self._number = snapshot.page.position
                    self._section_locator = snapshot.page.locator
                else:
                    self._number = snapshot.page.page if isinstance(snapshot.page, Page) else 1
                    self._section_locator = None
                self.tables.update(
                    item.key if item and item.version else None,
                    item.title if item else "",
                    reviews, published, snapshot.sharing, snapshot.rules,
                    select_candidate_id=select_candidate,
                    emit_highlight=target is None,
                )
                highlights, active_highlight = None, None
                if target is None:
                    if self.tables.visible and self._table_highlights:
                        highlights, active_highlight = self._table_highlights, self._table_active_highlight
                    elif provenance is not None:
                        highlights, active_highlight = provenance_highlights(provenance)
                self.detail.update(
                    item, snapshot.page, pdf, target,
                    highlights=highlights, active_highlight=active_highlight, provenance=provenance,
                )
                content = self._file
            else:
                self._update(snapshot)
                content = self.library
            if len(self._layout) != 2 or self._layout[1] is not content:
                self._layout[:] = [self.message, content]
        if not self._trash and (snapshot.uploads_pending or any(s.running for s in snapshot.scans)):
            self._refresh()

    def _replace(self, key, event):
        if item := self._items.get(key):
            self.upload.open(item)

    def _update(self, snapshot):
        self.library.visible = True
        self._admin = snapshot.admin
        self.trash.visible = snapshot.admin or bool(snapshot.destinations)
        self._collection_access.update(snapshot)
        self.upload.update(snapshot)
        self.remote.update(snapshot)
        self.add.visible = bool(snapshot.roots)
        if self.root.options != list(snapshot.roots):
            self.root.options = list(snapshot.roots)
        options = {"All": "", **{key[:8]: key for key in sorted(snapshot.collections)}}
        if options != self.collection.options:
            self.collection.options = options
        summary = [f"{snapshot.counts[k]:,} {k.lower()}" for k in ("Direct", "Indexing", "Ready", "Failed")]
        if snapshot.counts["Queued"]:
            summary.insert(0, f"{snapshot.counts['Queued']:,} queued")
        if snapshot.counts["Needs OCR"]:
            summary.append(f"{snapshot.counts['Needs OCR']:,} need OCR")
        self.summary.object = " · ".join(map(escape_markdown, summary))
        cards = {}
        for scan in snapshot.scans:
            card = cards[scan.collection] = self._cards.get(scan.collection) or _ScanCard(scan, self._control, self.remote)
            card.update(scan)
        if list(cards) != list(self._cards):
            self.jobs[:] = [card.layout for card in cards.values()]
        self._cards = cards
        rows = {}
        for item in snapshot.files:
            row = self._rows.get(item.key)
            if row is None:
                open_file = _button(item.title, lambda _, key=item.key: self._navigate(f"{_BASE}/{key}"),
                                    icon="description", variant="text", sx={"textTransform": "none", "overflowWrap": "anywhere"})
                replace = _button("Replace", partial(self._replace, item.key), variant="text")
                row = _flex(open_file, pn.ui.HSpacer(), replace, pn.ui.Typography("", variant="body2", margin=0))
            rows[item.key] = row
            row[0].label = item.title
            row[2].visible = bool(item.version and item.collection in snapshot.destinations)
            row[2].disabled = item.status in ("Queued", "Indexing")
            warning = " · Last good version" if item.version and item.status in ("Failed", "Queued", "Indexing") else ""
            row[-1].object = f"{item.collection[:8]} · {_bytes(item.size)} · **{item.status}**{warning}"
        if list(rows) != list(self._rows):
            self.rows[:] = list(rows.values())
        self._rows = rows
        self._items = {item.key: item for item in snapshot.files}
        total = snapshot.matches
        self.previous.disabled = self._offset == 0
        self.next.disabled = self._offset + len(rows) >= total
        self.range.object = f"{self._offset + 1:,d} to {self._offset + len(rows):,d} of {total:,d}" if rows else "No matching documents"

    def __panel__(self):
        return self._layout
