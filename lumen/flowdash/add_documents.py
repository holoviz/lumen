"""Drop bounded batches straight into the signed-in user's document queue."""

import sqlite3

from uuid import uuid4

import panel as pn
import param

# FileDropper keys by filename and FileInput rejects entire mixed-size batches.
from panel.custom import JSComponent
from panel_flowdash.ui.text import escape_markdown

from ..documents import DocumentError
from ..documents.connectors.upload import MAX_BATCH, MAX_FILE, MAX_FILES
from ..documents.extractors.base import FORMATS
from .doc_viewer_pane import plain_text

_ERRORS = {
    'format': 'Choose a PDF, Markdown, HTML or text file.',
    'encoding': 'Save the file as UTF-8 and retry.',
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
_STATES = {'queued': 'Queued', 'running': 'Indexing', 'cancelled': 'Cancelled',
           'Ready': 'Ready', 'Needs OCR': 'Needs OCR', 'Direct': 'Direct'}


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
      zone.textContent = 'Drop documents here or choose files'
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
        self.button = pn.ui.Button(label='Upload documents', icon='upload_file', size='small', margin=0, visible=False)
        self.button.on_click(lambda _: self.open())
        self.destination = pn.ui.Select(label='Destination', sizing_mode='stretch_width', margin=0)
        self.notice = pn.ui.Typography('', variant='body2', margin=0)
        self.hint = pn.ui.Typography('', variant='body2', margin=0)
        self.target = plain_text()
        self.body = pn.ui.Column(sizing_mode='stretch_width', margin=0, sx={'gap': 1})
        self.dialog = pn.ui.Dialog(
            pn.ui.Column(self.destination, self.notice, self.target, self.hint, self.body,
                         sizing_mode='stretch_width', sx={'gap': 2, 'pt': 1, 'px': 1}),
            width_option='sm', title='Upload documents', show_close_button=True,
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
            self.hint.object = escape_markdown('PDF, Markdown, HTML or plain text. ' + hint)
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
