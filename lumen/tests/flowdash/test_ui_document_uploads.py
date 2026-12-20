"""Drop real PDFs in the Data route, with the hosted parser replaced locally."""

import asyncio
import base64
import os

import pytest
import yaml

pytest.importorskip('pytest_playwright')

from panel.tests.util import serve_component
from playwright.sync_api import expect

from lumen.documents import DocumentError
from lumen.documents.isolation import PodmanLauncher
from lumen.documents.policy import Policy
from lumen.tests.documents.test_pdf import line, make_pdf
from lumen.tests.flowdash.test_documents import app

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
    page.get_by_role('button', name='Upload PDFs').click(timeout=15000)
    dialog = page.get_by_role('dialog')
    expect(dialog.get_by_text('New private collection', exact=True)).to_be_visible()
    expect(dialog.get_by_text('Private to you.', exact=False)).to_contain_text('Assistant access is off')
    drop = dialog.get_by_role('button', name='Drop PDFs here or choose files')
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
    page.get_by_role('button', name='Upload PDFs').click(timeout=15000)
    dialog = page.get_by_role('dialog')
    dialog.get_by_role('combobox', name='Destination').click()
    page.get_by_role('option', name=f'Collection {key}').click()
    expect(dialog.get_by_text('Shared with collection readers.', exact=False)).to_contain_text('Assistant access is on')
    dialog.locator('input[type=file]').set_input_files([
        {'name': 'large.pdf', 'mimeType': 'application/pdf', 'buffer': b'X' * (4 * 1024**2 + 1)},
        {'name': 'Fake.pdf', 'mimeType': 'application/pdf', 'buffer': b'not actually a PDF'},
        {'name': 'Valid.pdf', 'mimeType': 'application/octet-stream', 'buffer': make_pdf(line('Private revenue'))},
    ])
    expect(dialog.get_by_text('File or batch too large.', exact=False)).to_be_visible()
    expect(dialog.get_by_text('Choose a PDF', exact=False)).to_be_visible()
    expect(dialog.get_by_text('Ready', exact=True)).to_be_visible(timeout=10000)
    assert [doc.title for doc in service.session(app('bob', admin=False)).list()] == ['Valid.pdf']
    assert all(value not in caplog.text for value in ('large.pdf', 'Fake.pdf', 'Valid.pdf', 'Private revenue'))
