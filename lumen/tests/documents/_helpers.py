import asyncio

from io import BytesIO

from lumen.documents.connectors.base import Listing, RemoteItem
from lumen.documents.coords import PageGeometry, quad
from lumen.documents.models import Page


def page(version, text, number=1, count=1):
    geometry = PageGeometry((-5, 0, 800, 900), (0, 0, 790, 820), 90, 2.5)
    glyphs = tuple(None if c.isspace() else quad((i, 1, i + 1, 2)) for i, c in enumerate(text))
    return Page(version.document_id, version.version, version.extraction_id, number, count, geometry,
                'ok' if text else 'empty', text, glyphs)


def pages(stream, version):
    texts = stream.read().decode().split('|')
    for number, text in enumerate(texts, 1):
        yield page(version, text, number, len(texts))


def publish(passages, collection, text, key='file', *, extract=pages, **kwargs):
    return passages.publish(
        passages.store.prepare(collection, key), BytesIO(text.encode()), title='Report',
        parser_profile='pdf-1', extract=extract, **kwargs,
    )


def at(x, y, value, size=12):
    return f'BT /F {size} Tf {x} {y} Td ({value}) Tj ET\n'.encode('cp1252')


def bounds(anchor):
    xs, ys = zip(*(point for quad in anchor.quads for point in quad), strict=True)
    return min(xs), min(ys), max(xs), max(ys)


def iou(actual, reference):
    x, y, x1, y1 = actual
    l, b, r, t = reference
    intersection = max(0, min(x1, r) - max(x, l)) * max(0, min(y1, t) - max(y, b))
    return intersection / ((x1 - x) * (y1 - y) + (r - l) * (t - b) - intersection)


class Folder:
    source_id = 'mount'

    def __init__(self):
        self.files = {}
        self.items = {}
        self.downloads = []
        self.cursors = []
        self.denied = set()
        self.failures = {}
        self.block = None
        self.started = asyncio.Event()
        self.resume = asyncio.Event()

    def put(self, key, data, validator='v1'):
        self.files[key] = data
        self.items[key] = RemoteItem(key, f'{key}.pdf', len(data), 'application/pdf', validator)

    async def list_page(self, cursor, limit):
        self.cursors.append(cursor)
        start = int(cursor or 0)
        batch = tuple(self.items.values())[start:start + limit]
        if start + limit < len(self.items):
            return Listing(batch, str(start + limit))
        return Listing(batch, complete=True)

    async def stat(self, item):
        if item.external_id in self.denied:
            raise PermissionError('provider detail')
        return self.items[item.external_id]

    async def stream(self, item, max_bytes):
        key = item.external_id
        self.downloads.append(key)
        if key == self.block:
            self.started.set()
            await self.resume.wait()
        if key in self.failures:
            raise self.failures.pop(key)
        data = self.files[key]
        yield data[:1]
        yield data[1:]
