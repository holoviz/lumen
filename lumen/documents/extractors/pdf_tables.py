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
    if len(page.edges) > 2048 or len(page.chars) > 50_000:
        raise ValueError('Too many page elements.')
    ruled = [t.cells for t in page.find_tables() if len(t.rows) >= 2 and len(t.columns) >= 2]
    if ruled:
        return 'ruled', ruled
    return 'horizontal', list(_horizontal(page))


def detect(data, number):
    import pdfplumber

    with pdfplumber.open(BytesIO(data), pages=[number]) as pdf:
        page, = pdf.pages
        method, grids = _grids(page)
        # pdfminer applies rotation and translates the media origin to (0, 0).
        # pdfplumber adds the media offset back, but keeps y down from the top.
        x, y = page.mediabox[:2]
        return {'method': method, 'grids': [
            [(l - x, t - y, r - x, b - y) for l, t, r, b in cells] for cells in grids
        ]}


if __name__ == '__main__':
    import resource

    _, _, number, memory, seconds = sys.argv
    limits = runpy.run_path(str(Path(__file__).with_name('pdf.py')))
    limits['limit_resources'](resource, int(memory), int(seconds))
    result = detect(sys.stdin.buffer.read(), int(number))
    sys.stdout.write(json.dumps(result, allow_nan=False))
