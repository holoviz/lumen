"""Standalone text reader for the local subprocess and the hosted parser image."""

import json
import re
import runpy
import sys

from array import array
from html.parser import HTMLParser
from pathlib import Path

from markdown_it import MarkdownIt

MAX_BYTES = 4 * 1024**2
MAX_SECTIONS = 10_000
MAX_CELLS = 4096
MAX_HTML_DEPTH = 256
_BLOCKS = frozenset((
    'address article aside blockquote div dl dt dd figure figcaption footer form header hr li main nav ol p section ul'
).split())
_SKIP = frozenset('head script style template noscript object iframe embed svg math audio video canvas'.split())
_VOID = frozenset('area base br col embed hr img input link meta param source track wbr'.split())
_HEAD_ONLY = frozenset('title base link meta'.split())
_P_CLOSERS = frozenset((
    'address article aside blockquote details dialog dd div dl dt fieldset figcaption figure footer form '
    'h1 h2 h3 h4 h5 h6 header hgroup hr li main nav ol p pre section table ul'
).split())
_TABLE_SECTIONS = frozenset(('thead', 'tbody', 'tfoot'))
_TABLE_CELLS = frozenset(('td', 'th'))
_TABLE_ROW_CLOSERS = frozenset(('tr', 'td', 'th', 'caption', 'colgroup'))
_HEADINGS = frozenset(('h1', 'h2', 'h3', 'h4', 'h5', 'h6'))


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


_EMPTY: dict[str, str] = {}


class _HTMLNode:
    __slots__ = ('attrib', 'children', 'parent', 'sourceline', 'tag', 'tail', 'text')

    def __init__(self, tag, attrib=None, parent=None, sourceline=1):
        self.tag = tag
        self.attrib = attrib if attrib is not None else _EMPTY
        self.parent = parent
        self.children = []
        self.text = ''
        self.tail = ''
        self.sourceline = sourceline

    def get(self, key, default=None):
        return self.attrib.get(key, default)

    def clear(self, *, keep_tail=True):
        self.attrib = _EMPTY
        self.children.clear()
        self.text = ''
        if not keep_tail:
            self.tail = ''

    def iter(self):
        stack = [self]
        while stack:
            node = stack.pop()
            yield node
            if node.children:
                stack.extend(reversed(node.children))

    def itertext(self):
        stack = [self]
        while stack:
            item = stack.pop()
            if isinstance(item, str):
                if item:
                    yield item
                continue
            if item.children:
                for child in reversed(item.children):
                    if child.tail:
                        stack.append(child.tail)
                    stack.append(child)
            if item.text:
                yield item.text


_P_STOPS = frozenset((
    'body html table td th caption li blockquote div section article main aside header footer nav figure figcaption'
).split())


class _HTMLTreeBuilder(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = _HTMLNode('html', sourceline=1)
        self._head = None
        self._body = None
        self._seen_html = False
        self._stack = [self.root]

    def _ensure_body(self, line):
        if self._stack[-1] is self._head:
            self._stack.pop()
        if self._body is None:
            self._body = _HTMLNode('body', parent=self.root, sourceline=line)
            self.root.children.append(self._body)
        if self._stack[-1] is self.root:
            self._stack.append(self._body)

    def _close_until(self, tags, stop):
        target = None
        for i in range(len(self._stack) - 1, 0, -1):
            current = self._stack[i].tag
            if current in tags:
                target = i
            elif current in stop:
                break
        if target is not None:
            del self._stack[target:]

    def _implicit_close(self, tag):
        if tag in _P_CLOSERS:
            self._close_until(('p',), _P_STOPS)
        if tag == 'li':
            self._close_until(('li',), ('ul', 'ol', 'menu', 'body', 'html'))
        elif tag in ('dt', 'dd'):
            self._close_until(('dt', 'dd'), ('dl', 'body', 'html'))
        elif tag == 'tr':
            self._close_until(_TABLE_ROW_CLOSERS, ('table', 'thead', 'tbody', 'tfoot', 'body', 'html'))
        elif tag in _TABLE_CELLS:
            self._close_until(_TABLE_CELLS, ('tr', 'table', 'body', 'html'))
        elif tag in _TABLE_SECTIONS:
            self._close_until(_TABLE_SECTIONS | _TABLE_ROW_CLOSERS, ('table', 'body', 'html'))
        elif tag in ('caption', 'colgroup'):
            self._close_until(('caption', 'colgroup'), ('table', 'body', 'html'))
        elif tag == 'option':
            self._close_until(('option',), ('select', 'optgroup', 'body', 'html'))
        elif tag == 'optgroup':
            self._close_until(('option', 'optgroup'), ('select', 'body', 'html'))

    def handle_starttag(self, tag, attrs):
        line = self.getpos()[0]
        if attrs:
            attrib = {}
            for k, v in attrs:
                attrib.setdefault(k, '' if v is None else v)
        else:
            attrib = None
        if tag == 'html':
            if not self._seen_html:
                self._seen_html = True
                self.root.sourceline = line
                if attrib:
                    self.root.attrib = attrib
            return
        if tag == 'head':
            if self._head is None and self._body is None:
                self._head = _HTMLNode('head', attrib, parent=self.root, sourceline=line)
                self.root.children.append(self._head)
                self._stack.append(self._head)
            return
        if tag == 'body':
            if self._stack[-1] is self._head:
                self._stack.pop()
            if self._body is None:
                self._body = _HTMLNode('body', attrib, parent=self.root, sourceline=line)
                self.root.children.append(self._body)
            elif attrib:
                if self._body.attrib is _EMPTY:
                    self._body.attrib = attrib
                else:
                    for k, v in attrib.items():
                        self._body.attrib.setdefault(k, v)
            if self._stack[-1] is self.root:
                self._stack.append(self._body)
            return
        if self._stack[-1] is self.root:
            if tag in _HEAD_ONLY:
                if self._head is None:
                    self._head = _HTMLNode('head', parent=self.root, sourceline=line)
                    self.root.children.append(self._head)
                self._stack.append(self._head)
            else:
                self._ensure_body(line)
        elif self._stack[-1] is self._head and tag not in _HEAD_ONLY and tag not in ('script', 'style', 'noscript', 'template'):
            self._ensure_body(line)
        self._implicit_close(tag)
        if len(self._stack) >= MAX_HTML_DEPTH:
            raise ValueError('Incomplete HTML tree.')
        node = _HTMLNode(tag, attrib, parent=self._stack[-1], sourceline=line)
        self._stack[-1].children.append(node)
        if tag not in _VOID:
            self._stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in _VOID and len(self._stack) > 1 and self._stack[-1].tag == tag and tag not in ('html', 'head', 'body'):
            self._stack.pop()

    def handle_endtag(self, tag):
        if tag in ('html', 'body'):
            return
        if tag == 'head':
            if self._stack[-1] is self._head:
                self._stack.pop()
            return
        for i in range(len(self._stack) - 1, 0, -1):
            current = self._stack[i].tag
            if current == 'body' or (current == 'table' and tag != 'table'):
                break
            if current == tag:
                del self._stack[i:]
                break

    def handle_data(self, data):
        if not data:
            return
        if self._stack[-1] is self.root:
            if not data.strip():
                return
            self._ensure_body(self.getpos()[0])
        parent = self._stack[-1]
        if parent.children:
            parent.children[-1].tail += data
        else:
            parent.text += data


def _html_table(table):
    rows = []
    headers = 0
    elements = []
    for child in table.children:
        if child.tag == 'tr':
            if any(c.tag in _TABLE_CELLS for c in child.children):
                elements.append(child)
        elif child.tag in _TABLE_SECTIONS:
            for tr in child.children:
                if tr.tag == 'tr' and any(c.tag in _TABLE_CELLS for c in tr.children):
                    elements.append(tr)
    for i, tr in enumerate(elements):
        cells = [c for c in tr.children if c.tag in _TABLE_CELLS]
        if headers == i and (tr.parent.tag == 'thead' or all(c.tag == 'th' for c in cells)):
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


def _child_paths(node, path):
    totals = {}
    for child in node.children:
        totals[child.tag] = totals.get(child.tag, 0) + 1
    seen = {}
    for child in node.children:
        seen[child.tag] = seen.get(child.tag, 0) + 1
        yield child, (f'{path}/{child.tag}' if totals[child.tag] == 1 else f'{path}/{child.tag}[{seen[child.tag]}]')


def _html(text):
    if re.search(r'<!\s*ENTITY', text, re.I):
        raise ValueError('Entity declarations are unsupported.')
    builder = _HTMLTreeBuilder()
    builder.feed(text)
    builder.close()
    body = builder._body
    if body is None:
        return
    for node in list(builder.root.iter()):
        if node.tag in _SKIP or 'hidden' in node.attrib:
            # Keep the node's place so sibling indices still address the original DOM.
            node.clear(keep_tail=True)

    def walk(node, path):
        line = node.sourceline or 1
        if node.tag == 'table':
            if any(n is not node and n.tag == 'table' for n in node.iter()):
                raise ValueError('Nested tables are unsupported.')
            for child, child_path in _child_paths(node, path):
                if child.tag == 'caption':
                    yield from walk(child, child_path)
                    break
            headers, rows = _html_table(node)
            if rows:
                last = max(n.sourceline or line for n in node.iter())
                yield 'table', headers, line, last, path, '', rows
            return
        if node.tag in ('pre', 'caption', 'figcaption') or node.tag in _HEADINGS:
            body_text = ''.join(node.itertext())
            level = int(node.tag[1]) if node.tag in _HEADINGS else 0
            kind = 'heading' if level else 'code' if node.tag == 'pre' else 'caption'
            yield kind, level, line, line + body_text.count('\n'), path, body_text, []
            return
        parts = [node.text]
        for child, child_path in _child_paths(node, path):
            if child.tag in _BLOCKS or child.tag in ('pre', 'table') or child.tag in _HEADINGS:
                body_text = ''.join(parts)
                yield 'paragraph', 0, line, line + body_text.count('\n'), path, body_text, []
                yield from walk(child, child_path)
                line = child.sourceline or line
                parts = []
            elif child.tag == 'br':
                parts.append(' ')
            else:
                parts.extend(child.itertext())
            if child.tail:
                parts.append(child.tail)
        body_text = ''.join(parts)
        yield 'paragraph', 0, line, line + body_text.count('\n'), path, body_text, []

    yield from walk(body, '/html/body')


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
    except (ValueError, RecursionError):
        return {'error': 'corrupt'}
    return {'sections': sections} if sections else {'error': 'empty'}


if __name__ == '__main__':
    import resource

    # pdf.py only imports the standard library until a PDF is opened.
    pdf = runpy.run_path(str(Path(__file__).with_name('pdf.py')))
    pdf['limit_resources'](resource, int(sys.argv[3]), int(sys.argv[4]))
    result = extract(sys.stdin.buffer.read(MAX_BYTES + 1), sys.argv[2])
    sys.stdout.buffer.write(json.dumps(result, ensure_ascii=False).encode())
