"""A hosted document session gets its own palette of approved tables."""

import os

import pytest

pytest.importorskip('pytest_playwright')

from panel_flowdash import AssetStore
from playwright.sync_api import expect

from lumen.tests.flowdash._ui import serve_component
from lumen.tests.flowdash.test_document_sources import COLUMNS, _index
from lumen.tests.flowdash.test_documents import app


@pytest.mark.skipif(os.name != 'posix', reason='Document storage requires POSIX')
def test_withdrawn_table_leaves_the_open_editor(page, reports, tmp_path):
    routes, _, service = reports
    manager = service.session(app())
    version = _index(manager, manager.create_collection())
    review, = manager.tables.candidates(version.document_id)
    publication = manager.tables.publish(review, 'Sales 2026', COLUMNS)
    store = AssetStore(str(tmp_path / 'dashboards.db'))
    try:
        asset = store.create_asset('alice', 'Sales')
    finally:
        store.close()
    page.set_viewport_size({'width': 1400, 'height': 900})
    serve_component(page, routes, suffix=f'/asset/{asset.asset_id}?edit=true', subpaths=True)
    page.get_by_role('button', name='Dataflow', exact=True).click(timeout=20000)
    preset = page.get_by_text(f'sales_2026 ({publication.ref})', exact=True)
    expect(preset).to_be_visible(timeout=20000)
    manager.tables.unpublish(publication.ref)
    expect(preset).to_have_count(0, timeout=10000)
    expect(page.get_by_text(f'{publication.ref} (source)', exact=True)).to_have_count(0)
