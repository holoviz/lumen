from io import BytesIO

import pytest

from lumen.documents.jobs import JobQueue
from lumen.documents.policy import Access
from lumen.documents.store import SQLiteStore


@pytest.fixture
def queue(tmp_path):
    store = SQLiteStore(tmp_path / 'state', 'project', lambda *_: Access('Ada', write=True))
    with store.transaction() as db:
        if not db.execute("SELECT 1 FROM pragma_module_list WHERE name='fts5'").fetchone():
            pytest.skip('SQLite lacks FTS5')
    return JobQueue(store)


@pytest.fixture
def english_scan():
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new('RGB', (1100, 360), 'white')
    ImageDraw.Draw(image).text((100, 120), 'Glacier report', fill='black', font=ImageFont.load_default(size=86))
    pdf = BytesIO()
    image.save(pdf, 'PDF', resolution=144)
    return pdf.getvalue()
