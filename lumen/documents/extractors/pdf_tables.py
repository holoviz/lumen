"""Standalone PDF table detector. Return geometry only, never a second text layer."""

import json
import runpy
import sys

from collections import defaultdict
from io import BytesIO
from itertools import pairwise, product
from pathlib import Path


def _horizontal(page):
    """Require matching rules, aligned text lines and persistent wide gutters."""
    rules = defaultdict(set)
    for line in page.horizontal_edges:
        if line['width'] >= page.width / 4:
            rules[round(line['x0']), round(line['x1'])].add(round(line['top']))
    words = page.extract_words()
    for (left, right), edges in rules.items():
        if len(edges) < 3:
            continue
        top, bottom = min(edges), max(edges)
        lines = defaultdict(list)
        for word in words:
            if left <= word['x0'] < word['x1'] <= right and top <= word['top'] < word['bottom'] <= bottom:
                lines[round(word['top'])].append(word)
        if len(lines) < 3:
            continue
        rows = [sorted(line, key=lambda w: w['x0']) for _, line in sorted(lines.items())]
        # Only split where every line leaves room between populated columns.
        gaps = [(left, right)]
        for row in rows:
            gaps = [(max(a, x['x1']), min(b, y['x0'])) for a, b in gaps for x, y in pairwise(row)
                    if min(b, y['x0']) - max(a, x['x1']) >= 12]
            if not gaps:
                break
        if not gaps:
            continue
        xs = [left, *((a + b) / 2 for a, b in gaps), right]
        ys = [top, *((max(w['bottom'] for w in a) + min(w['top'] for w in b)) / 2 for a, b in pairwise(rows)), bottom]
        if all(a < b for a, b in pairwise(ys)):
            yield [(a, y, b, z) for (a, b), (y, z) in product(pairwise(xs), pairwise(ys))]


def _grids(page):
    ruled = [t.cells for t in page.find_tables() if len(t.rows) >= 2 and len(t.columns) >= 2]
    if ruled:
        return 'ruled', ruled
    return 'horizontal', list(_horizontal(page))


def _detect(page):
    if len(page.edges) > 2048 or len(page.chars) > 50_000:
        return {'error': 'limit'}
    method, grids = _grids(page)
    # pdfminer applies rotation and translates the media origin to (0, 0).
    # pdfplumber adds the media offset back, but keeps y down from the top.
    x, y = page.mediabox[:2]
    return {'method': method, 'grids': [
        [(l - x, t - y, r - x, b - y) for l, t, r, b in cells] for cells in grids
    ]}


def detect(data, numbers):
    import pdfplumber

    with pdfplumber.open(BytesIO(data), pages=numbers) as pdf:
        pages = {page.page_number: page for page in pdf.pages}
        for number in numbers:
            if number not in pages:
                yield {'error': 'invalid_page'}
                continue
            page = pages[number]
            try:
                yield _detect(page)
            except (ValueError, OverflowError, IndexError, KeyError, TypeError, RecursionError):
                yield {'error': 'corrupt'}
            finally:
                page.close()


if __name__ == '__main__':
    import resource

    _, _, value, memory, seconds = sys.argv
    limits = runpy.run_path(str(Path(__file__).with_name('pdf.py')))
    try:
        limits['limit_resources'](resource, int(memory), int(seconds))
        numbers = json.loads(value)
        if isinstance(numbers, int):
            numbers = [numbers]
        if not 1 <= len(numbers) <= limits['TABLE_BATCH']:
            results = [{'error': 'limit'}]
        else:
            results = list(detect(sys.stdin.buffer.read(), numbers))
        if limits['peak_memory'](resource) > int(memory):
            results = [{'error': 'memory_limit'}]
        for result in results:
            sys.stdout.write(json.dumps(result, allow_nan=False, separators=(',', ':')) + '\n')
    except ImportError:
        sys.stdout.write('{"error":"missing_extra"}\n')
    except MemoryError:
        sys.stdout.write('{"error":"memory_limit"}\n')
