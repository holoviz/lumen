"""Drop bounded batches straight into the signed-in user's document queue."""

import asyncio
import sqlite3

from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import replace
from uuid import uuid4

import panel as pn
import param

# FileDropper keys by filename and FileInput rejects entire mixed-size batches.
from panel.custom import JSComponent
from panel.util import edit_readonly
from panel_flowdash.agent import ChatNotice
from panel_flowdash.home import DataChip
from panel_flowdash.ui.dialogs import (
    cancel_button, make_dialog, primary_button, submit_on_enter,
)
from panel_flowdash.ui.text import escape_markdown, text_typography

from ..documents import DocumentError
from ..documents.connectors.base import ConnectionDenied
from ..documents.connectors.upload import MAX_BATCH, MAX_FILE, MAX_FILES
from ..documents.extractors.base import FORMATS, mime_type
from ..documents.jobs import TransientError
from ..documents.policy import unavailable
from .add_data import AddDataDialog, _keep_out_of_log
from .doc_viewer_pane import _chip_text, plain_text
from .document_connections import PROVIDERS, SCHEDULE, RemoteSetup
from .home import COLLECTION_PREFIX, DOCUMENT_PREFIX

#: The id of the notice holding a chat's questions back while a PDF attached to it uploads.
UPLOAD_WAIT_ID = 'lumen.upload_wait'

_ERRORS = {
    'format': 'Choose a PDF, Markdown, HTML, text or Office (.docx, .pptx, .xlsx) file.',
    'encoding': 'Save the file as UTF-8 and retry.',
    'missing_extra': 'Install lumen[docs-office] to read Office documents.',
    'output_limit': 'Split the document into smaller sections.',
    'empty': 'Choose a file with readable text.',
    'limit': 'File or batch too large. Try a smaller upload.',
    'quota': 'Storage quota exceeded.',
    'read': 'Could not read the file. Choose it again.',
    'busy': 'Another replacement is in progress.',
    'encrypted': 'Remove password protection and try again.',
    'corrupt': 'Repair the file and try again.',
    'unavailable': 'Check your access and try again.',
}
_STATES = {'queued': 'Queued', 'running': 'Indexing', 'paused': 'Paused', 'cancelled': 'Cancelled',
           'Ready': 'Ready', 'Needs OCR': 'Needs OCR', 'Direct': 'Direct'}


class AddRemote:
    """Keep the submitted destination and credentials out of saved form models."""

    def __init__(self, view):
        self.view = view
        self.providers = {}
        self.button = pn.ui.Button(label='Connect remote', icon='cloud_download', size='small', margin=0, visible=False)
        self.button.on_click(lambda _: self.open())
        self.body = pn.ui.Column(sizing_mode='stretch_width', margin=0, sx={'gap': 1})
        self.test = pn.ui.Button(label='Test connection', variant='outlined', margin=0)
        self.submit = primary_button('Save and sync', disabled=True)
        cancel = cancel_button()
        self.test.on_click(self._estimate)
        self.submit.on_click(self._save)
        cancel.on_click(lambda _: setattr(self.dialog, 'open', False))
        self.dialog = make_dialog(
            self.body, title='Connect remote documents', size='medium', primary=self.submit, cancel=cancel,
            extra=[self.test], submit=False,
        )
        self.dialog.param.watch(self._toggle, 'open')
        self._scan = self._draft = None

    @staticmethod
    def editable(scan):
        # A held job ignores the sync request that saving an edit sends, so resume it first.
        return not scan.running and not scan.state.startswith('held_')

    def update(self, snapshot):
        if isinstance(snapshot.providers, Mapping):
            self.providers = dict(snapshot.providers)
        else:
            self.providers = {
                key: PROVIDERS[key] for key in snapshot.providers
                if key in PROVIDERS and (
                    key == 'http' or any(f.name == 'endpoint' and f.options for f in PROVIDERS[key].fields)
                )
            }
        self.button.visible = bool(self.providers)
        if self.dialog.open and (not self.providers or (self._scan and not any(
            s.collection == self._scan.collection and s.remote == self._scan.remote and self.editable(s)
            for s in snapshot.scans
        ))):
            self.dialog.open = False

    def _toggle(self, event):
        if not event.new and self.body.objects:
            with pn.io.hold():
                for widget in self._fields.values():
                    if isinstance(widget, (pn.ui.PasswordInput, pn.ui.TextInput)):
                        AddDataDialog._set(widget, '')
                self.body.objects = []
            self._draft = self._scan = None
            self._fields = {}

    def open(self, scan=None):
        if not self.providers or (scan and (scan.remote.kind not in self.providers or not self.editable(scan))):
            return
        self._scan = scan
        self.provider = pn.ui.Select(
            label='Provider', options={spec.label: key for key, spec in self.providers.items()},
            value=scan.remote.kind if scan else next(iter(self.providers)), disabled=bool(scan) or len(self.providers) == 1,
            sizing_mode='stretch_width', size='small', margin=0,
        )
        self.schedule = pn.ui.Select(label='Sync schedule', options=SCHEDULE, value=scan.remote.seconds if scan else 0,
                                     sizing_mode='stretch_width', size='small', margin=0)
        self.assistant = pn.ui.Switch(label='Allow assistant access', visible=not scan, margin=0)
        policy = ('Leave credentials blank to keep them. To change the destination or limits, create a new connection. '
                  'Manage access on the collection.' if scan else
                  'Private to you. You can invite readers in collection access after sync.')
        self.notice = pn.ui.Typography('', variant='body2', margin=0)
        self._footer = [self.schedule, text_typography(policy, variant='body2', margin=0), self.assistant, self.notice]
        self.provider.param.watch(self._build, 'value')
        with pn.io.hold():
            self.dialog.title = f'Edit connection · {scan.collection[:8]}' if scan else 'Connect remote documents'
            self._build()
            self.dialog.open = True

    def _build(self, event=None):
        self._fields = {}
        for field in self.providers[self.provider.value].fields:
            options = dict(label=field.label, sizing_mode='stretch_width', size='small', margin=0)
            if field.options:
                if self._scan:
                    continue
                widget = pn.ui.Select(options=dict(field.options), value=field.default, **options)
                widget.param.watch(self._reset, 'value')
            else:
                fixed = bool(self._scan and not field.secret)
                control = pn.ui.PasswordInput if field.secret or field.name == 'endpoint' else pn.ui.TextInput
                widget = _keep_out_of_log(control(
                    **options, disabled=fixed, placeholder='Saved destination' if fixed else field.placeholder,
                    max_length=16384 if field.secret else 8192,
                ))
                widget.param.watch(self._reset, 'value_input')
            self._fields[field.name] = widget
        # The fields are direct children of the body, rendered in the same pass as the
        # Selects around them: in a nested column they could render after the Sync
        # schedule Select, so the dialog focused that instead of the first field.
        fields = list(self._fields.values())
        self.body.objects = [self.provider, *fields, *self._footer]
        submit_on_enter(self.submit, *fields)
        self._reset()

    def _reset(self, event=None):
        self._draft = None
        with pn.io.hold():
            self.submit.disabled = True
            self.test.disabled = False
            self.notice.object = ''

    async def _estimate(self, event):
        if self.test.disabled or not self.dialog.open:
            return
        values = {key: w.value if isinstance(w, pn.ui.Select) else w.value_input
                  for key, w in self._fields.items() if not w.disabled}
        scan = self._scan
        self._draft = draft = RemoteSetup(self.view.session, self.provider.value, values,
                                          scan.collection if scan else None, scan.remote if scan else None)
        with pn.io.hold():
            self.submit.disabled = self.test.disabled = True
            self.notice.param.update(object='Checking access and size…', color='primary')
        try:
            count, size = await draft.estimate()
        except ConnectionDenied:
            message = 'Connection blocked. Check the approved origin, public address, credentials and server key.'
        except TransientError:
            message = 'Server busy or unreachable. Try again later.'
        except DocumentError as exc:
            if self.provider.value == 'azure':
                message = {
                    'limit': 'Object too large. Check the size limit.',
                    'missing': 'Container or directory not found. Check the account, container and directory.',
                    'missing_extra': 'Install lumen[docs-cloud] to connect S3 and cloud object stores.',
                }.get(exc.code, 'Check the account, container, directory, filters and credentials.')
            elif self.provider.value in ('s3', 'gcs'):
                message = {
                    'limit': 'Object too large. Check the size limit.',
                    'missing': 'Bucket or prefix not found. Check the bucket and prefix.',
                    'missing_extra': 'Install lumen[docs-cloud] to connect S3 and cloud object stores.',
                }.get(exc.code, 'Check the bucket, prefix, filters and credentials.')
            else:
                message = {
                    'limit': 'File too large. Check the size limit.',
                    'missing': 'Document not found. Check the URL.',
                }.get(exc.code, 'Check the URL and that the server returns an uncompressed application/pdf.')
        else:
            if self._draft is draft:
                amount = 'size unknown' if size is None else f'{size:,} bytes'
                if self.provider.value == 'http':
                    files = '1 PDF' if count == 1 else f'{count:,} PDFs'
                else:
                    files = '1 file' if count == 1 else f'{count:,} files'
                suffix = ' or more. Sync will pause for confirmation.' if draft.over else '.'
                with pn.io.hold():
                    self.notice.param.update(
                        object=escape_markdown(f'Estimated transfer: {files} · {amount}{suffix} No model calls.'),
                        color='success',
                    )
                    self.submit.disabled = self.test.disabled = False
            return
        if self._draft is draft:
            self.notice.param.update(object=escape_markdown(message), color='error')
            self.test.disabled = False

    async def _save(self, event):
        draft = self._draft
        if self.submit.disabled or not draft or not self.dialog.open:
            return
        with pn.io.hold():
            self.submit.disabled = self.test.disabled = True
            self.dialog.loading = True
        try:
            key = await asyncio.to_thread(draft.save, self.schedule.value, self.assistant.value)
        except (ConnectionDenied, TransientError):
            if self._draft is draft:
                with pn.io.hold():
                    self.notice.param.update(object='Cannot save. Recheck access and test again.', color='error')
                    self.test.disabled = False
        else:
            if self._draft is draft:
                self.dialog.open = False
            await self.view._control(key, 'sync', event)
        finally:
            self.dialog.loading = False


class DocumentDrop(JSComponent):
    """One bounded binary message. Never sync the files as model properties."""

    accept = param.String(default=','.join(FORMATS), doc="""
        File extensions offered by the browser.""")

    batch = param.Integer(default=MAX_BATCH, doc="""
        Maximum bytes to read across a drop.""")

    count = param.Integer(default=MAX_FILES, doc="""
        Maximum number of files per drop.""")

    label = param.String(default='Drop documents here or choose files', doc="""
        Text shown in the drop zone.""")

    limit = param.Integer(doc="""
        Maximum bytes to read from each file.""")

    _esm = """
    export function render({model, el}) {
      const picker = document.createElement('input')
      picker.type = 'file'
      picker.accept = model.accept
      picker.multiple = model.count > 1
      picker.hidden = true
      const zone = document.createElement('button')
      zone.type = 'button'
      zone.textContent = model.label
      zone.style.cssText = `width:100%;height:88px;border-radius:8px;border:2px dashed currentColor;
        background:transparent;color:inherit;font:inherit;cursor:pointer`
      zone.onclick = () => picker.click()
      async function send(files) {
        if (zone.disabled || !files.length) return
        if (files.length > model.count) {
          zone.textContent = `Choose at most ${model.count} file(s). Try again.`
          picker.value = ''
          return
        }
        zone.disabled = true
        zone.textContent = 'Uploading…'
        let remaining = model.batch
        const items = []
        for (const file of Array.from(files)) {
          let data = null
          if (file.size <= Math.min(model.limit, remaining)) {
            remaining -= file.size
            try { data = await file.arrayBuffer() } catch { data = false }
          }
          items.push([file.name.length <= 1024 ? file.name : '', data])
        }
        picker.value = ''
        model.send_msg(items)
      }
      picker.onchange = () => send(picker.files)
      zone.ondragover = event => { event.preventDefault(); zone.style.borderStyle = 'solid' }
      zone.ondragleave = () => zone.style.borderStyle = 'dashed'
      zone.ondrop = event => { event.preventDefault(); send(event.dataTransfer.files) }
      el.append(zone, picker)
    }
    """

    def __init__(self, submit, **params):
        super().__init__(**params)
        self._submit = submit
        self.request = uuid4().hex

    async def _handle_msg(self, data):
        if not isinstance(data, list) or not 1 <= len(data) <= min(self.count, MAX_FILES):
            return
        files = []
        total = 0
        for item in data:
            if not isinstance(item, list) or len(item) != 2 or not isinstance(item[0], str):
                return
            name, content = item
            if isinstance(content, (bytes, memoryview)) and len(content) <= min(MAX_FILE, self.limit, MAX_BATCH - total):
                total += len(content)
                content = bytes(content)
            elif content is not False:  # false means a browser read failed; null means too large.
                content = None
            files.append((name, content))
        await self._submit(self, files)


class AddDocuments:
    def __init__(self, view):
        self.view = view
        self._destinations = {}
        self._limit = 0
        self._receipts = []
        self._replace = self._chosen = self._input = None
        self.button = pn.ui.Button(label='Upload documents', icon='upload_file', size='small', margin=0, visible=False)
        self.button.on_click(lambda _: self.open())
        self.destination = pn.ui.Select(label='Destination', sizing_mode='stretch_width', margin=0)
        self.notice = pn.ui.Typography('', variant='body2', margin=0)
        self.hint = pn.ui.Typography('', variant='body2', margin=0)
        self.target = plain_text()
        self.body = pn.ui.Column(sizing_mode='stretch_width', margin=0, sx={'gap': 1})
        # Dropping files uploads them, so the footer only closes the dialog.
        close = cancel_button('Done')
        close.on_click(lambda _: setattr(self.dialog, 'open', False))
        self.dialog = make_dialog(
            self.destination, self.notice, self.target, self.hint, self.body,
            title='Upload documents', size='medium', cancel=close, gap=16,
        )
        self.destination.param.watch(self._choose, 'value')
        self.dialog.param.watch(self._toggle, 'open')

    @property
    def jobs(self):
        return tuple(r.job for r in self._receipts if r.job)

    def _toggle(self, event):
        if not event.new:
            self._input = None
            self._receipts = []
            self.body.objects = []

    def open(self, item=None):
        with pn.io.hold():
            self._replace = item
            self.dialog.title = 'Replace document' if item else 'Upload documents'
            self.hint.visible = True
            self.target.visible = bool(item)
            self.target.object = f'Replace {item.title}' if item else ''
            options = {'New private collection': ''}
            keys = sorted(self._destinations)
            # Keep both destinations selectable if two IDs share a prefix.
            width = 8 if len({key[:8] for key in keys}) == len(keys) else 32
            options.update({f'Collection {key[:width]}': key for key in keys})
            self.destination.param.update(options=options, value=item.collection if item else '', disabled=bool(item))
            self.dialog.open = True
            self._choose()

    def _choose(self, event=None):
        if not self.dialog.open or (event and self.destination.disabled):
            return
        destination = self._destinations.get(self.destination.value)
        access = 'Shared with collection readers.' if destination and destination.shared else 'Private to you.'
        assistant = ('Assistant access is on for this collection.' if destination and destination.assistant
                     else 'Assistant access is off.')
        size = f'{self._limit / 1024**2:g} MiB'
        if self._replace:
            hint = f'One file up to {size}. The current version stays available until the new one is ready.'
        else:
            hint = (f'Up to {MAX_FILES} files, {size} each, {MAX_BATCH // 1024**2} MiB total. '
                    'Files with the same name stay separate.')
        self._chosen = destination
        self._input = DocumentDrop(self._submit, count=1 if self._replace else MAX_FILES, limit=self._limit,
                                   height=92, sizing_mode='stretch_width')
        with pn.io.hold():
            self.notice.object = escape_markdown(f'{access} {assistant} Sending text to a model requires separate consent.')
            self.hint.object = escape_markdown('PDF, Markdown, HTML, plain text or Office (.docx, .pptx, .xlsx). ' + hint)
            self.body.objects = [self._input]

    async def _submit(self, source, files):
        if not self.dialog.open or source is not self._input:
            return
        item = self._replace
        replace = (item.key, item.version) if item else None
        with pn.io.hold():
            self.destination.disabled = True
            self.body.objects = [pn.ui.Typography('Saving files…')]
        try:
            receipts = await self.view.session.upload(source.request, files, self._chosen, replace=replace)
        except (DocumentError, OSError, sqlite3.Error):
            if self.dialog.open and source is self._input:
                self.body.objects = [pn.ui.Typography('Upload unavailable. Reopen Documents and try again.')]
        else:
            if self.dialog.open and source is self._input:
                self._receipts = receipts
                with pn.io.hold():
                    self.hint.visible = False
                    self.body.objects = [
                        pn.ui.Column(
                            pn.ui.Row(plain_text(r.title), pn.ui.Typography('', variant='body2', margin=0),
                                      sizing_mode='stretch_width', sx={'alignItems': 'center', 'gap': 1}),
                            pn.ui.Typography('', variant='body2', color='error', margin=0, visible=False),
                            sizing_mode='stretch_width', sx={'py': 1, 'borderTop': 1, 'borderColor': 'divider'},
                        ) for r in receipts
                    ]
                    self._progress(dict.fromkeys(self.jobs, 'queued'))
        finally:
            if source is self._input:
                self._input = None
            self.view._refresh()

    def _progress(self, progress):
        for row, receipt in zip(self.body, self._receipts, strict=True):
            code = receipt.error or progress.get(receipt.job, 'unavailable')
            status = _STATES.get(code, 'Failed')
            row[0][1].param.update(object=status, color={'Ready': 'success', 'Failed': 'error'}.get(status, 'primary'))
            row[1].param.update(visible=status == 'Failed', object=_ERRORS.get(code, 'Try uploading the file again.'))

    def update(self, snapshot):
        self._limit = snapshot.upload_limit
        self.button.visible = bool(self._limit)
        self._destinations = snapshot.destinations
        if self.dialog.open:
            if not self._limit or (self._chosen and self._destinations.get(self._chosen.collection) != self._chosen):
                self.dialog.open = False
            elif self._receipts:
                self._progress(snapshot.upload_progress)


class ChatAttachments(AddDocuments):
    """One composer per session. A pending drop belongs to one open chat only."""

    def __init__(self, chat):
        super().__init__(chat)
        self.chat = chat
        self.feed = chat.app.editor.explore_feed
        self._asset = self._composer = None
        self._upload_hooks = ExitStack()
        self._pending = self._progress_chip = None
        self.updating = False
        self.mention = None
        self.attach = pn.ui.Button(label='Attach PDF', icon='attach_file', size='small', variant='text',
                                   visible=chat.session.uploads_enabled, margin=0)
        self.attach.on_click(self._open)
        self.items = pn.ui.FlexBox(margin=0, sx={'alignItems': 'center', 'gap': 0.5})
        self.layout = pn.ui.Column(self.items, self.dialog, margin=0)
        self._render()

    def _current_chat(self):
        app = self.chat.app
        session = self.chat.session
        return (session is not None and session.chat is self.chat and not app._access_ended and
                self._asset is not None and self._asset is app.editor.dashboard and
                not app.editor.read_only and app.identity == self.chat.turns.identity)

    def _active(self):
        return self.feed.shown and self._current_chat()

    def clear(self, *_):
        self._upload_hooks.close()
        # The answer can already be gone after an attachment changed scope.
        composer, self._composer = self._composer, None
        if composer is not None and self.chat.session is not None:
            with edit_readonly(composer):
                composer.value_input = ''
        self._asset = self.chat.app.editor.dashboard
        self._pending = self._progress_chip = self.mention = None
        self.attach.label = 'Attach PDF'
        self.dialog.open = False
        self._render()

    def _open(self, event):
        self._asset = self.chat.app.editor.dashboard
        if not self._active() or self._pending:
            return
        self._composer = self.feed.chat.feed.active_widget
        try:
            snapshot = self.chat.session.library()
        except (DocumentError, sqlite3.Error):  # cleanup: ignore[silent-except] Notify without exposing file names.
            self.chat.notice('explore', 'Upload unavailable', 'Upload unavailable. Check your access.')
            return
        if not snapshot.upload_limit:
            return
        self.update(snapshot)
        self.open()
        self.dialog.title = 'Attach a PDF to this chat'

    @pn.io.hold()
    def _choose(self, event=None):
        super()._choose(event)
        if not self.dialog.open or self.destination.disabled:
            return
        new = not self.destination.value
        if (new and not self.chat.session._rights.admin) or (not new and not (self._chosen and self._chosen.assistant)):
            self.hint.object = 'Choose a collection with assistant access. Only an admin can enable it.'
            self._input = None
            self.body.clear()
            return
        self.hint.object = f'One PDF up to {self._limit / 1024**2:g} MiB. Removing it from chat keeps the library copy.'
        if new:
            self.notice.object = 'Private to you. Sending text to a model requires separate consent.'
        grant = pn.ui.Checkbox(label=('Enable assistant access for this new private collection' if new else
                                     'Add the uploaded PDF to this chat'), margin=0)
        self._pdf_drop(grant)

    def _pdf_drop(self, grant):
        # A refused drop leaves the previous zone disabled, so it is replaced.
        self._input = DocumentDrop(self._submit, count=1, accept='.pdf', limit=self._limit, height=92,
                                   label='Drop a PDF here or choose a file', sizing_mode='stretch_width',
                                   visible=grant.param.value)
        self.body[:] = [grant, self._input]

    async def _submit(self, source, files):
        if (not self._active() or not self.dialog.open or source is not self._input or
                len(files) != 1 or not self.body[0].value):
            return
        if mime_type(files[0][0]) != 'application/pdf':
            self._pdf_drop(self.body[0])
            self.notice.object = 'Choose a PDF file.'
            return
        session, destination = self.chat.session, self._chosen
        self._input = None
        self.destination.disabled = True
        self.body[:] = [pn.ui.Typography('Saving file…')]
        self._pending = source.request
        try:
            if destination:
                self._pin_collection(destination.collection)
            receipts = await session.upload(source.request, files, destination, new_assistant=destination is None)
        except (DocumentError, OSError, sqlite3.Error):  # cleanup: ignore[silent-except] Only the original dialog may report a failure.
            if self._pending == source.request:
                self._pending = None
                self.body[:] = [plain_text('Upload unavailable. Close and try again.')]
            return
        if self._pending != source.request or not self._current_chat() or not self.dialog.open:
            return
        self.dialog.open = False
        receipt, = receipts
        self._pending = receipt.job or None
        if self._pending:
            # ChatPolicy reports even a refused run as an error and clears the last answer.
            interface = self.feed.chat.feed
            if hasattr(interface, 'on_submit'):
                self._upload_hooks.enter_context(interface.param.update(on_submit=self._refuse_submission))
        self._status(receipt.title, receipt.error or 'queued')

    def _toggle(self, event):
        if not event.new:
            self._pending = None
        super()._toggle(event)

    def _status(self, title, code):
        status = _STATES.get(code, 'Failed')
        self._progress_chip = pn.ui.Chip(
            label=f'{_chip_text(title, 24)} · {status}', icon='close', size='small', margin=0,
            description=_ERRORS.get(code, 'Remove from chat'), color='primary' if self._pending else 'error',
        )
        self._progress_chip.on_click(self._remove_pending)
        self.attach.label = 'Attach PDF' if self._pending else 'Try again'
        self._render()

    def _refuse_submission(self, event, instance):
        if not event.new or not self._active() or not self.wait_for_upload():
            return
        # The browser clears the submitted text after the server acknowledges it.
        composer = event.obj

        def restore(change):
            composer.param.unwatch(watcher)
            if not change.new and composer is self._composer and self._current_chat():
                with edit_readonly(composer):
                    composer.value_input = event.new

        watcher = composer.param.watch(restore, 'value_input')

    def wait_for_upload(self, run=None):
        if not self._pending:
            return False
        self.feed.notices.show(UPLOAD_WAIT_ID, ChatNotice('info', 'Wait for the upload', 'Wait for the upload or remove it from this chat.'),
                               dismissible=False)
        if (run is not None and self._active() and self._asset.asset_id == run.chat_id and
                self._composer is not None and not self._composer.value_input):
            with edit_readonly(self._composer):
                self._composer.value_input = run.question
        return True

    def _remove_pending(self, event):
        if event.obj is not self._progress_chip:
            return
        self._upload_hooks.close()
        self._pending = self._progress_chip = None
        self.attach.label = 'Attach PDF'
        self._render()

    def refresh(self):
        if self.dialog.open:
            try:
                self.update(self.chat.session.library())
            except (DocumentError, sqlite3.Error):
                self.dialog.open = False
            return
        if not self._pending:
            return
        if not self._current_chat():
            self.clear()
            return
        if not self.feed.shown:
            return
        try:
            snapshot = self.chat.session.library(upload_ids=[self._pending])
            code = snapshot.upload_progress.get(self._pending, 'unavailable')
            if code in ('running', 'queued', 'paused'):
                return
            item = snapshot.uploaded.get(self._pending)
        except (DocumentError, sqlite3.Error):
            item, code = None, 'unavailable'
        self._upload_hooks.close()
        self._pending = None
        if not item or not self._add(item):
            self._status('Upload', code if code in _ERRORS else 'unavailable')

    def _pin_collection(self, collection):
        # Don't let an upload silently grow a collection already in scope, even
        # if the user dismisses the pending chip before publication.
        scope = self.chat.turns.scope(self._asset)
        key = COLLECTION_PREFIX + collection
        if not any(c.id == key for c in scope):
            return
        keep = {c.id: c for c in scope if c.id != key}
        files = [d for d in self.chat._catalog or () if d.collection == collection]
        expected = {(d.document_id, d.version, d.revision) for d in files}
        if not files or expected != {(d.document_id, d.version, d.revision) for d in self.chat.select({key})}:
            raise unavailable()
        for chip in self.chat._chips(files):
            if chip['kind'] == 'document':
                keep.setdefault(chip['id'], DataChip.coerce(chip))
        self._set_scope(list(keep.values()), extending=True)

    def _add(self, item):
        files = self.chat.files()
        offered = {c['id']: DataChip.coerce(c) for c in self.chat._chips(files)}
        key = DOCUMENT_PREFIX + item.key
        if key not in offered or not any(d.document_id == item.key and d.version == item.version and
                                         d.revision == item.revision for d in files):
            return False
        scope = {c.id: c for c in self.chat.turns.scope(self._asset)}
        if not scope.keys() <= offered.keys():
            return False
        self._progress_chip = None
        # Keep the removal control with the session's scope, not the visible feed.
        scope[key] = replace(offered[key], kind='attachment')
        self._set_scope(list(scope.values()), extending=True)
        return True

    def _set_scope(self, chips, *, extending=False):
        self.updating = True
        try:
            self.chat.set_scope(chips, extending=extending)
        finally:
            self.updating = False
        self._render()

    def _remove(self, item):
        if not self._active():
            return
        scope = self.chat.turns.scope(self._asset)
        if not any(c is item for c in scope):
            return
        if self.mention and DOCUMENT_PREFIX + self.mention.citation.document_id == item.id:
            self.mention = None
        self._set_scope([c for c in scope if c is not item])

    def confirm(self, selection, mention):
        self._asset = self.chat.app.editor.dashboard
        if (not self._active() or self._asset.asset_id != selection.run.chat_id or not selection.current() or
                self.chat._views.get('explore') is not selection):
            return False
        self._composer = self.feed.chat.feed.active_widget
        self.mention = mention
        mention.chip.on_click(lambda _: self._discard(mention))
        self._render()
        return True

    def _discard(self, mention):
        if self.mention is mention:
            self.mention = None
            self._render()

    def take(self, run, files):
        if mention := self.mention:
            self._discard(mention)
            citation = mention.citation
            if (not self._active() or mention.chat_id != run.chat_id or mention.model_id != run.model_id or
                    not any(d.document_id == citation.document_id and d.version == citation.version and
                            d.revision == mention.revision for d in files or ())):
                self.chat.notice(run.surface, 'Select the passage again', 'Select the passage again in the current documents.')
                raise unavailable()
            return mention

    def _render(self):
        if not self._pending:
            self.feed.notices.clear(UPLOAD_WAIT_ID)
        chips = []
        current = self._current_chat()
        scope = self.chat.turns.scopes.get(self._asset.asset_id, ()) if current else ()
        for item in scope:
            if item.kind != 'attachment':
                continue
            chip = pn.ui.Chip(label=f'{_chip_text(item.label, 24)} · Ready', icon='close', color='success', size='small',
                              description='Remove from chat', margin=0)
            chip.on_click(lambda _, item=item: self._remove(item))
            chips.append(chip)
        if current and self._progress_chip:
            chips.append(self._progress_chip)
        if current and self.mention:
            chips.append(self.mention.chip)
        self.attach.disabled = bool(self._pending)
        self.items[:] = [self.attach, *chips]
