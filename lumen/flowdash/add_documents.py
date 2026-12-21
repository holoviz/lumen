"""Drop bounded batches straight into the signed-in user's document queue."""

import asyncio
import sqlite3

from uuid import uuid4

import panel as pn
import param

# FileDropper keys by filename and FileInput rejects entire mixed-size batches.
from panel.custom import JSComponent
from panel_flowdash.ui.text import escape_markdown, text_typography

from ..documents import DocumentError
from ..documents.connectors.base import ConnectionDenied
from ..documents.connectors.upload import (
    FORMATS, MAX_BATCH, MAX_FILE, MAX_FILES,
)
from ..documents.jobs import TransientError
from .add_data import AddDataDialog, _keep_out_of_log
from .doc_viewer_pane import plain_text
from .document_connections import PROVIDERS, SCHEDULE, RemoteSetup

_ERRORS = {
    'format': 'Choose a PDF with a .pdf extension.',
    'limit': 'File or batch too large. Try a smaller upload.',
    'quota': 'Storage quota exceeded.',
    'read': 'Could not read the file. Choose it again.',
    'busy': 'Another replacement is in progress.',
    'encrypted': 'Remove password protection and try again.',
    'corrupt': 'Repair the PDF and try again.',
    'unavailable': 'Check your access and try again.',
}
_STATES = {'queued': 'Queued', 'running': 'Indexing', 'cancelled': 'Cancelled',
           'Ready': 'Ready', 'Needs OCR': 'Needs OCR', 'Direct': 'Direct'}


class AddRemote:
    """Keep the submitted destination and credentials out of saved form models."""

    def __init__(self, view):
        self.view = view
        self.providers = {}
        self.button = pn.ui.Button(label='Connect remote', icon='cloud_download', size='small', margin=0, visible=False)
        self.button.on_click(lambda _: self.open())
        self.dialog = pn.ui.Dialog(title='Connect remote documents', width_option='sm', show_close_button=True)
        self.dialog.param.watch(self._toggle, 'open')
        self._scan = self._draft = None

    @staticmethod
    def editable(scan):
        # A held job ignores the sync request that saving an edit sends, so resume it first.
        return not scan.running and not scan.state.startswith('held_')

    def update(self, snapshot):
        self.providers = {key: PROVIDERS[key] for key in snapshot.providers}
        self.button.visible = bool(self.providers)
        if self.dialog.open and (not self.providers or (self._scan and not any(
            s.collection == self._scan.collection and s.remote == self._scan.remote and self.editable(s)
            for s in snapshot.scans
        ))):
            self.dialog.open = False

    def _toggle(self, event):
        if not event.new and self.dialog.objects:
            with pn.io.hold():
                for widget in self._fields.values():
                    if isinstance(widget, pn.ui.PasswordInput):
                        AddDataDialog._set(widget, '')
                self.fields.objects = self.dialog.objects = []
            self._draft = self._scan = None
            self._fields = {}

    def open(self, scan=None):
        if not self.providers or (scan and (scan.remote.kind not in self.providers or not self.editable(scan))):
            return
        self._scan = scan
        self.provider = pn.ui.Select(
            label='Provider', options={spec.label: key for key, spec in self.providers.items()},
            value=scan.remote.kind if scan else next(iter(self.providers)), disabled=bool(scan) or len(self.providers) == 1,
            sizing_mode='stretch_width', margin=0,
        )
        self.fields = pn.ui.Column(sizing_mode='stretch_width', sx={'gap': 2})
        self.schedule = pn.ui.Select(label='Sync schedule', options=SCHEDULE, value=scan.remote.seconds if scan else 0,
                                     sizing_mode='stretch_width', margin=0)
        self.assistant = pn.ui.Switch(label='Allow assistant access', visible=not scan, margin=0)
        policy = ('Leave credentials blank to keep them. To change the URL or size limit, create a new connection. '
                  'Manage access on the collection.' if scan else
                  'Private to you. You can invite readers in collection access after sync.')
        self.notice = pn.ui.Typography('', variant='body2', margin=0)
        self.test = pn.ui.Button(label='Test connection', variant='outlined', margin=0)
        self.submit = pn.ui.Button(label='Save and sync', variant='contained', color='primary', margin=0, disabled=True)
        self.test.on_click(self._estimate)
        self.submit.on_click(self._save)
        self.provider.param.watch(self._build, 'value')
        self._build()
        with pn.io.hold():
            self.dialog.title = f'Edit connection · {scan.collection[:8]}' if scan else 'Connect remote documents'
            self.dialog.objects = [pn.ui.Column(
                self.provider, self.fields, self.schedule, text_typography(policy, variant='body2', margin=0),
                self.assistant, self.notice,
                pn.ui.FlexBox(self.test, self.submit, sx={'gap': 1}, sizing_mode='stretch_width'),
                sizing_mode='stretch_width', sx={'gap': 2, 'pt': 1, 'px': 1},
            )]
            self.dialog.open = True

    def _build(self, event=None):
        self._fields = {}
        for field in self.providers[self.provider.value].fields:
            options = dict(label=field.label, sizing_mode='stretch_width', margin=0)
            if field.options:
                if self._scan:
                    continue
                widget = pn.ui.Select(options=dict(field.options), value=field.default, **options)
                widget.param.watch(self._reset, 'value')
            else:
                fixed = bool(self._scan and not field.secret)
                widget = _keep_out_of_log(pn.ui.PasswordInput(
                    **options, disabled=fixed, placeholder='Saved destination' if fixed else field.placeholder,
                    max_length=8192,
                ))
                widget.param.watch(self._reset, 'value_input')
            self._fields[field.name] = widget
        self.fields.objects = list(self._fields.values())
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
            message = {
                'limit': 'File too large. Check the size limit.',
                'missing': 'Document not found. Check the URL.',
            }.get(exc.code, 'Check the URL and that the server returns an uncompressed application/pdf.')
        else:
            if self._draft is draft:
                amount = 'size unknown' if size is None else f'{size:,} bytes'
                files = '1 PDF' if count == 1 else f'{count:,} PDFs'
                with pn.io.hold():
                    self.notice.param.update(
                        object=escape_markdown(f'Estimated transfer: {files} · {amount}. No model calls.'),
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
      zone.textContent = 'Drop PDFs here or choose files'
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
        if not isinstance(data, list) or not 1 <= len(data) <= MAX_FILES:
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
        self.button = pn.ui.Button(label='Upload PDFs', icon='upload_file', size='small', margin=0, visible=False)
        self.button.on_click(lambda _: self.open())
        self.destination = pn.ui.Select(label='Destination', sizing_mode='stretch_width', margin=0)
        self.notice = pn.ui.Typography('', variant='body2', margin=0)
        self.hint = pn.ui.Typography('', variant='body2', margin=0)
        self.target = plain_text()
        self.body = pn.ui.Column(sizing_mode='stretch_width', margin=0, sx={'gap': 1})
        self.dialog = pn.ui.Dialog(
            pn.ui.Column(self.destination, self.notice, self.target, self.hint, self.body,
                         sizing_mode='stretch_width', sx={'gap': 2, 'pt': 1, 'px': 1}),
            width_option='sm', title='Upload PDFs', show_close_button=True,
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
            self.dialog.title = 'Replace PDF' if item else 'Upload PDFs'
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
            hint = f'One PDF up to {size}. The current version stays available until the new one is ready.'
        else:
            hint = (f'Up to {MAX_FILES} PDFs, {size} each, {MAX_BATCH // 1024**2} MiB total. '
                    'Files with the same name stay separate.')
        self._chosen = destination
        self._input = DocumentDrop(self._submit, count=1 if self._replace else MAX_FILES, limit=self._limit,
                                   height=92, sizing_mode='stretch_width')
        with pn.io.hold():
            self.notice.object = escape_markdown(f'{access} {assistant} Sending text to a model requires separate consent.')
            self.hint.object = escape_markdown(hint)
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
