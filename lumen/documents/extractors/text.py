"""Standalone text reader for the local subprocess and the hosted parser image."""

import json
import re
import runpy
import sys

from array import array
from pathlib import Path

from lxml import etree
from markdown_it import MarkdownIt

MAX_BYTES = 4 * 1024**2
MAX_SECTIONS = 10_000
MAX_CELLS = 4096
_BLOCKS = frozenset((
    'address article aside blockquote div dl dt dd figure figcaption footer form header hr li main nav ol p section ul'
).split())
_SKIP = frozenset('head script style template noscript object iframe embed svg math audio video canvas'.split())


def _paragraphs(text):
    lines = re.split(r'(?<=\n)|(?<=\r)(?!\n)', text)
    start = 0
    for end, line in enumerate([*lines, '']):
        if line.strip():
            continue
        if end > start:
            yield 'paragraph', 0, start + 1, end, '', ''.join(lines[start:end]).rstrip('\r\n'), []
        start = end + 1


def _inline(token):
    # Keep link labels, never destinations, raw HTML attributes or image URLs.
    parts = []
    skip = None
    for child in token.children:
        if child.type == 'html_inline':
            tag = re.match(r'<(/?)([a-zA-Z0-9-]+)', child.content)
            if tag and tag[1] and tag[2].lower() == skip:
                skip = None
            elif tag and not skip and not tag[1] and tag[2].lower() in _SKIP:
                skip = tag[2].lower()
        elif not skip and child.type in ('text', 'code_inline'):
            parts.append(child.content)
        elif not skip and child.type in ('softbreak', 'hardbreak'):
            parts.append('\n')
    return ''.join(parts)


def _markdown(text):
    tokens = iter(MarkdownIt('commonmark').enable('table').parse(text))
    for token in tokens:
        if not token.map:
            continue
        first, last = token.map
        lines = first + 1, last, ''
        if token.type == 'heading_open':
            yield 'heading', int(token.tag[1]), *lines, _inline(next(tokens)), []
        elif token.type in ('code_block', 'fence'):
            yield 'code', 0, *lines, token.content, []
        elif token.type == 'inline':
            yield 'paragraph', 0, *lines, _inline(token), []
        elif token.type == 'table_open':
            rows = []
            for part in tokens:
                if part.type == 'table_close':
                    break
                if part.type == 'tr_open':
                    rows.append([])
                elif part.type == 'inline':
                    rows[-1].append((_inline(part), 1, 1))
            yield 'table', 1, *lines, '', rows


def _span(value, limit):
    digits = value.strip().lstrip('0')
    if not digits.isascii() or not digits.isdecimal():
        return 1
    return limit if len(digits) > len(str(limit)) else min(int(digits), limit)


def _html_table(table):
    rows = []
    headers = 0
    elements = table.xpath('(./tr|./thead/tr|./tbody/tr|./tfoot/tr)[th or td]')
    for i, tr in enumerate(elements):
        cells = tr.xpath('./th|./td')
        if headers == i and (tr.getparent().tag == 'thead' or all(c.tag == 'th' for c in cells)):
            headers += 1
        row = []
        extra_columns = max(0, 256 - len(cells))
        for cell in cells:
            height = _span(cell.get('rowspan', '1'), len(elements) - i)
            width = _span(cell.get('colspan', '1'), 1 + extra_columns)
            row.append((''.join(cell.itertext()).strip(), height, width))
            extra_columns -= width - 1
        rows.append(row)
    return headers, rows


def _html(text):
    if re.search(r'<!\s*ENTITY', text, re.I):
        raise ValueError('Entity declarations are unsupported.')
    parser = etree.HTMLParser(encoding='utf-8', no_network=True, recover=True, huge_tree=False,
                              remove_comments=True, remove_pis=True)
    root = etree.fromstring(text.encode(), parser)
    if parser.error_log.filter_from_level(etree.ErrorLevels.FATAL):
        raise ValueError('Incomplete HTML tree.')
    if root is None:
        return
    tree = root.getroottree()
    for node in list(root.iter()):
        if node.tag in _SKIP or 'hidden' in node.attrib:
            # Keep the node's place so sibling indices still address the original DOM.
            node.clear(keep_tail=True)

    def walk(node):
        line = node.sourceline or 1
        path = tree.getpath(node)
        if node.tag == 'table':
            if node.find('.//table') is not None:
                raise ValueError('Nested tables are unsupported.')
            caption = node.find('caption')
            if caption is not None:
                yield from walk(caption)
            headers, rows = _html_table(node)
            if rows:
                last = max(n.sourceline or line for n in node.iter())
                yield 'table', headers, line, last, path, '', rows
            return
        if node.tag in ('pre', 'caption', 'figcaption') or re.fullmatch('h[1-6]', node.tag):
            body = ''.join(node.itertext())
            level = int(node.tag[1]) if node.tag.startswith('h') else 0
            kind = 'heading' if level else 'code' if node.tag == 'pre' else 'caption'
            yield kind, level, line, line + body.count('\n'), path, body, []
            return
        parts = [node.text or '']
        for child in node:
            if child.tag in _BLOCKS or child.tag in ('pre', 'table') or re.fullmatch('h[1-6]', child.tag):
                body = ''.join(parts)
                yield 'paragraph', 0, line, line + body.count('\n'), path, body, []
                yield from walk(child)
                line = child.sourceline or line
                parts = []
            elif child.tag == 'br':
                parts.append(' ')
            else:
                parts.extend(child.itertext())
            parts.append(child.tail or '')
        body = ''.join(parts)
        yield 'paragraph', 0, line, line + body.count('\n'), path, body, []

    body = root.find('body')
    if body is not None:
        yield from walk(body)


def extract(data, kind):
    if len(data) > MAX_BYTES:
        return {'error': 'limit'}
    try:
        text = data.decode('utf-8-sig')
    except UnicodeDecodeError:
        return {'error': 'encoding'}
    if '\x00' in text or data.startswith(b'%PDF-'):
        return {'error': 'corrupt'}
    if not text.strip():
        return {'error': 'empty'}
    reader = {'markdown': _markdown, 'html': _html, 'text': _paragraphs}[kind]
    sections = []
    starts = array('I', [0])
    if kind != 'html':
        starts.extend(m.end() for m in re.finditer(r'\r\n?|\n', text))
        starts.append(len(text))
    try:
        for block in reader(text):
            if not block[5].strip() and not block[6]:
                continue
            if len(sections) >= MAX_SECTIONS or sum(map(len, block[6])) > MAX_CELLS:
                return {'error': 'output_limit'}
            span = ()
            if kind != 'html':
                start, end = starts[block[2] - 1], starts[block[3]]
                span = start, start + len(text[start:end].rstrip('\r\n'))
            sections.append((*block, span))
    except (ValueError, etree.LxmlError, RecursionError):
        return {'error': 'corrupt'}
    return {'sections': sections} if sections else {'error': 'empty'}


if __name__ == '__main__':
    import resource

    # pdf.py only imports the standard library until a PDF is opened.
    pdf = runpy.run_path(str(Path(__file__).with_name('pdf.py')))
    pdf['limit_resources'](resource, int(sys.argv[3]), int(sys.argv[4]))
    result = extract(sys.stdin.buffer.read(MAX_BYTES + 1), sys.argv[2])
    sys.stdout.buffer.write(json.dumps(result, ensure_ascii=False).encode())
