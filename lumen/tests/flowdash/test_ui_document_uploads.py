"""Drop real PDFs in the Data route, with the hosted parser replaced locally."""

import asyncio
import base64
import os

import pytest
import yaml

pytest.importorskip('pypdfium2')
pytest.importorskip('pypdf')
pytest.importorskip('pytest_playwright')

from playwright.sync_api import expect

from lumen.documents import DocumentError
from lumen.documents.isolation import PodmanLauncher
from lumen.documents.policy import Policy
from lumen.tests.documents.pdfs import line, make_pdf
from lumen.tests.flowdash._documents import app
from lumen.tests.flowdash._ui import serve_component

pytestmark = [
    pytest.mark.skipif(os.name != 'posix', reason='Document storage requires POSIX'),
    pytest.mark.filterwarnings('ignore:reference already known'),
]


@pytest.fixture
def uploads(reports, tmp_path):
    path = tmp_path / 'flowdash.yaml'
    spec = yaml.safe_load(path.read_text())
    spec['documents']['uploads'] = True
    path.write_text(yaml.safe_dump(spec))
    return reports


def test_drop_pdfs_and_replace(page, uploads, tmp_path, monkeypatch):
    routes, gate, _ = uploads
    good = make_pdf(line('Report'))
    locked = make_pdf(line('Private'), password='private')

    async def validate(self, data):
        await asyncio.to_thread(gate.wait, 30)
        if data == locked:
            raise DocumentError('encrypted', 'Must never reach the browser')
        return 1

    monkeypatch.setattr(PodmanLauncher, 'validate', validate)
    page.set_viewport_size({'width': 1440, 'height': 900})
    errors = []
    page.on('pageerror', errors.append)
    serve_component(page, routes, suffix='/data/documents', subpaths=True)
    page.get_by_role('button', name='Upload documents').click(timeout=15000)
    dialog = page.get_by_role('dialog')
    expect(dialog.get_by_text('New private collection', exact=True)).to_be_visible()
    expect(dialog.get_by_text('Private to you.', exact=False)).to_contain_text('Assistant access is off')
    drop = dialog.get_by_role('button', name='Drop documents here or choose files')
    expect(drop).to_be_visible()
    page.screenshot(path=tmp_path / 'DX13-drop.png', animations='disabled')
    drop.evaluate('''(zone, data) => {
      const files = new DataTransfer()
      for (const [name, content] of data) {
        const bytes = Uint8Array.from(atob(content), c => c.charCodeAt(0))
        files.items.add(new File([bytes], name, {type: 'application/pdf'}))
      }
      zone.dispatchEvent(new DragEvent('drop', {dataTransfer: files, bubbles: true}))
    }''', [[name, base64.b64encode(data).decode()] for name, data in [
        ('Quarterly report.pdf', good), ('Locked.pdf', locked), ('Quarterly report.pdf', good),
    ]])
    expect(dialog.get_by_text('Queued', exact=True).first).to_be_visible(timeout=10000)
    expect(dialog.get_by_text('Indexing', exact=True)).to_be_visible()
    expect(dialog.get_by_text('Ready', exact=True)).to_have_count(0)
    expect(dialog.locator('input[type=file]')).to_have_count(0)
    gate.set()
    expect(dialog.get_by_text('Ready', exact=True)).to_have_count(2, timeout=15000)
    expect(dialog.get_by_text('Failed', exact=True)).to_be_visible()
    expect(page.locator('body')).not_to_contain_text('Must never reach')
    page.screenshot(path=tmp_path / 'DX13-progress.png', animations='disabled')
    page.keyboard.press('Escape')
    expect(page.get_by_role('button', name='Quarterly report.pdf')).to_have_count(2)
    expect(page.get_by_role('button', name='Locked.pdf')).to_have_count(0)
    page.get_by_role('button', name='Replace', exact=True).first.click()
    expect(dialog.get_by_text('Replace Quarterly report.pdf')).to_be_visible()
    dialog.locator('input[type=file]').set_input_files({'name': 'Update.pdf', 'mimeType': 'application/pdf', 'buffer': locked})
    expect(dialog.get_by_text('Failed', exact=True)).to_be_visible(timeout=10000)
    page.keyboard.press('Escape')
    expect(page.get_by_text('Last good version', exact=False)).to_be_visible()
    assert not errors
    expect(page.get_by_role('button', name='Quarterly report.pdf')).to_have_count(2)


def test_choose_shared_destination_and_skip_oversized_input(page, uploads, caplog):
    routes, _, service = uploads
    owner = service.session(app())
    key = owner.create_collection()
    owner.set_policy(key, Policy(readers=frozenset({'bob'}), assistant=True))
    serve_component(page, routes, suffix='/data/documents', subpaths=True)
    page.get_by_role('button', name='Upload documents').click(timeout=15000)
    dialog = page.get_by_role('dialog')
    dialog.get_by_role('combobox', name='Destination').click()
    page.get_by_role('option', name=f'Collection {key[:8]}', exact=True).click()
    expect(dialog.get_by_text('Shared with collection readers.', exact=False)).to_contain_text('Assistant access is on')
    page.evaluate('''() => {
      const read = File.prototype.arrayBuffer
      File.prototype.arrayBuffer = function () {
        return this.name === 'Unreadable.pdf' ? Promise.reject(new Error('Read failed')) : read.call(this)
      }
    }''')
    dialog.locator('input[type=file]').set_input_files([
        {'name': 'Unreadable.pdf', 'mimeType': 'application/pdf', 'buffer': b'cannot read'},
        {'name': 'large.pdf', 'mimeType': 'application/pdf', 'buffer': b'X' * (4 * 1024**2 + 1)},
        {'name': 'Fake.pdf', 'mimeType': 'application/pdf', 'buffer': b'not actually a PDF'},
        {'name': 'Valid.pdf', 'mimeType': 'application/octet-stream', 'buffer': make_pdf(line('Private revenue'))},
    ])
    expect(dialog.get_by_text('Could not read the file.', exact=False)).to_be_visible()
    expect(dialog.get_by_text('File or batch too large.', exact=False)).to_be_visible()
    expect(dialog.get_by_text('Choose a PDF', exact=False)).to_be_visible()
    expect(dialog.get_by_text('Ready', exact=True)).to_be_visible(timeout=10000)
    assert [doc.title for doc in service.session(app('bob', admin=False)).list()] == ['Valid.pdf']
    assert all(value not in caplog.text for value in ('large.pdf', 'Fake.pdf', 'Valid.pdf', 'Private revenue'))


def test_group_uploader_can_remove_and_purge_but_not_share(page, reports, tmp_path, monkeypatch):
    routes, _, _ = reports
    path = tmp_path / 'flowdash.yaml'
    spec = yaml.safe_load(path.read_text())
    spec['documents']['uploads'] = {'groups': ['finance']}
    path.write_text(yaml.safe_dump(spec))
    bob = app('bob', admin=False, groups=['finance'])
    monkeypatch.setattr('panel_flowdash.app.resolve_identity', lambda *a, **kw: bob.identity)
    serve_component(page, routes, suffix='/data/documents', subpaths=True)
    page.get_by_role('button', name='Upload documents').click(timeout=15000)
    dialog = page.get_by_role('dialog')
    dialog.locator('input[type=file]').set_input_files({
        'name': 'Invoice #12.pdf', 'mimeType': 'application/pdf', 'buffer': make_pdf(line('Report')),
    })
    expect(dialog.get_by_text('Ready', exact=True)).to_be_visible(timeout=10000)
    page.keyboard.press('Escape')
    page.get_by_role('button', name='Invoice 12.pdf').click()
    page.get_by_role('button', name='Remove', exact=True).click()
    expect(page.get_by_role('button', name='Document access')).to_be_hidden()
    expect(page.get_by_role('button', name='Collection access')).to_be_hidden()
    page.get_by_role('button', name='Confirm removal').click()
    expect(page.get_by_text('Document unavailable', exact=True)).to_be_visible()
    page.get_by_role('button', name='Back to documents').click()
    page.get_by_role('button', name='Trash', exact=True).click()
    expect(page.get_by_text('Purge a file to free space', exact=False)).to_be_visible()
    expect(page.get_by_role('button', name='Restore privately')).to_be_hidden()
    page.get_by_role('button', name='Purge').click()
    page.get_by_role('button', name='Delete permanently').click()
    expect(page.get_by_text('No deleted documents.')).to_be_visible()
