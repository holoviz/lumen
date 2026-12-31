"""Supported document formats, structural parser validation, and approved extractor registry."""

import json
import re
import sys

from collections.abc import (
    Callable, Iterable, Mapping, Sequence,
)
from dataclasses import dataclass
from importlib.metadata import (
    PackageNotFoundError, metadata as package_metadata,
)
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from ..chunking import Section
from ..models import (
    DocumentError, TableCandidate, TableCell, strip_hidden,
)
from ..tables import _suggest

FORMATS = {
    '.pdf': 'application/pdf', '.txt': 'text/plain', '.md': 'text/markdown', '.markdown': 'text/markdown',
    '.html': 'text/html', '.htm': 'text/html',
    '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
    '.pptx': 'application/vnd.openxmlformats-officedocument.presentationml.presentation',
    '.xlsx': 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
}
READERS = {
    'application/pdf': 'pdf', 'text/markdown': 'markdown', 'text/html': 'html', 'text/plain': 'text',
    'application/vnd.openxmlformats-officedocument.wordprocessingml.document': 'docx',
    'application/vnd.openxmlformats-officedocument.presentationml.presentation': 'pptx',
    'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet': 'xlsx',
}
TEXT_READERS = frozenset(('markdown', 'html', 'text'))
OFFICE_PACKAGES = {'docx': 'python-docx', 'pptx': 'python-pptx', 'xlsx': 'openpyxl'}
OFFICE_READERS = frozenset(OFFICE_PACKAGES)
OFFICE_MIMES = frozenset(mime for mime, reader in READERS.items() if reader in OFFICE_READERS)
OFFICE_HINT = 'Install lumen[docs-office] to read Office documents.'
HOSTED_PROFILE = 'podman-v1:'
_TEXT_PROFILE = ':sections-v1:'
_OFFICE_PROFILE = ':office-v1:'
_ALLOWED_CELL_FLAGS = frozenset(('uncached_formula', 'merged_cells'))
_OFFICE_LOCATORS = {
    'docx': re.compile(r'^docx:s[1-9]\d*/[pt][1-9]\d*$'),
    'pptx': re.compile(r'^pptx:slide-[1-9]\d*/(?:shape-[1-9]\d*|table-[1-9]\d*|notes(?:-[1-9]\d*)?)$'),
    'xlsx': re.compile(
        r"^xlsx:(?:'(?:[^'\x00-\x1f]|''){1,64}'|[A-Za-z0-9_.\-]{1,64})![A-Z]{1,3}[1-9]\d*(?::[A-Z]{1,3}[1-9]\d*)?$"
    ),
}
PERMISSIVE_LICENSES = frozenset((
    '0bsd', 'apache-2.0', 'bsd-2-clause', 'bsd-3-clause', 'bsd-3-clause-clear',
    'cc0-1.0', 'cdla-permissive-1.0', 'cdla-permissive-2.0', 'ftl', 'isc',
    'mit', 'mit-0', 'mit-cmu', 'psf-2.0', 'unlicense', 'zlib',
))
PERMISSIVE_EXCEPTIONS = frozenset(('fmt-exception', 'llvm-exception', 'swift-exception'))
COPYLEFT_MODULES = frozenset(('camelot', 'fitz', 'marker', 'nougat', 'pymupdf', 'pymupdf4llm', 'surya'))
_PLUGIN_NAME = re.compile(r'^[a-z0-9][a-z0-9_-]{0,31}$')
_TAG_SUFFIX = re.compile(r'^[a-z0-9_.-]{1,64}$')
ML_PROFILE_TAG_RE = re.compile(r'^[a-z0-9][a-z0-9_-]{0,31}-[a-z0-9_.-]{1,64}$')
_SPDX_TOKEN = re.compile(r'\(|\)|\bAND\b|\bOR\b|\bWITH\b|[A-Za-z0-9.+_-]+', re.I)
_LICENSE_ALIASES = {
    'apache': 'apache-2.0', 'apache 2.0': 'apache-2.0', 'apache 2.0 license': 'apache-2.0',
    'apache license 2.0': 'apache-2.0', 'apache software license': 'apache-2.0',
    'bsd': 'bsd-3-clause', 'bsd license': 'bsd-3-clause', 'isc license (iscl)': 'isc',
    'mit license': 'mit', 'mit no attribution license (mit-0)': 'mit-0',
    'psfl': 'psf-2.0', 'python software foundation license': 'psf-2.0',
    'the unlicense (unlicense)': 'unlicense', 'zero-clause bsd (0bsd)': '0bsd',
    'zlib/libpng license': 'zlib',
}


def mime_type(name, mime=''):
    suffix = '.' + name.rpartition('.')[2].lower() if '.' in name else ''
    mime = mime.partition(';')[0].strip().lower()
    return FORMATS.get(suffix) or (mime if mime in READERS else None)


def profile_for(base, mime):
    if mime not in READERS:
        raise DocumentError('format', 'Unsupported document format.')
    reader = READERS[mime]
    if reader == 'pdf':
        return base
    if reader in OFFICE_READERS:
        return base + _OFFICE_PROFILE + reader
    return base + _TEXT_PROFILE + reader


def text_reader(profile):
    return profile.partition(_TEXT_PROFILE)[2]


def office_reader(profile):
    return profile.partition(_OFFICE_PROFILE)[2]


def office_matches(current: str, base: str) -> bool:
    """Match hosted Office profiles exactly and local per-package Office profiles to a local base."""
    if not base:
        return False
    prefix, sep, reader = current.partition(_OFFICE_PROFILE)
    if not sep or reader not in OFFICE_READERS:
        return False
    if base.startswith(HOSTED_PROFILE):
        return current == f'{base}{_OFFICE_PROFILE}{reader}'
    if prefix == base:
        return True
    local_prefix = f'local:{OFFICE_PACKAGES[reader]}-'
    ver = prefix.removeprefix(local_prefix)
    return prefix.startswith(local_prefix) and bool(ver) and ':' not in ver


def structural_reader(profile):
    return text_reader(profile) or office_reader(profile)


def parser_result(payload):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError('Duplicate field.')
        return obj

    result = json.loads(payload, object_pairs_hook=unique)
    if not isinstance(result, dict):
        raise ValueError('Expected an object.')
    return result


def _normalize(raw):
    if '\r' in raw:
        raw = raw.replace('\r\n', '\n').replace('\r', '\n')
    return raw if raw.isascii() else strip_hidden(raw)


def _table(version, method, locator, rows, header_count, caption):
    if not 0 <= header_count <= len(rows) or not all(isinstance(row, list) and row for row in rows):
        raise ValueError('Invalid table rows.')
    if sum(map(len, rows)) > 4096:
        raise ValueError('Invalid table size.')
    parts, cells, warnings = [], [], set()
    occupied_rows: dict[int, set[int]] = {}
    filled = 0
    offset = width = 0
    n_rows = len(rows)
    for i, row in enumerate(rows):
        column = 0
        physical = []
        row_occ = occupied_rows.pop(i, None)
        for entry in row:
            if type(entry) is not list or len(entry) not in (3, 4):
                raise ValueError('Invalid table cell.')
            raw, height, span = entry[0], entry[1], entry[2]
            extra_flags = ()
            if len(entry) == 4:
                flags = entry[3]
                if (not isinstance(flags, list) or
                        any(not isinstance(flag, str) or flag not in _ALLOWED_CELL_FLAGS for flag in flags)):
                    raise ValueError('Invalid cell flags.')
                extra_flags = tuple(dict.fromkeys(flags))
            if row_occ is not None:
                while column in row_occ:
                    column += 1
            if (type(height) is not int or type(span) is not int or not 1 <= height <= n_rows - i or
                    not 1 <= span <= 256 - column or filled + height * span > 4096):
                raise ValueError('Invalid cell span.')
            if row_occ is not None:
                for c in range(column, column + span):
                    if c in row_occ:
                        raise ValueError('Overlapping cells.')
            if height > 1:
                for r in range(i + 1, i + height):
                    occ = occupied_rows.setdefault(r, set())
                    for c in range(column, column + span):
                        if c in occ:
                            raise ValueError('Overlapping cells.')
                        occ.add(c)
            filled += height * span
            if height > 1 or span > 1:
                warnings.add('merged_cells')
            # A trailing CR would combine with the cell separator and shift later offsets.
            if type(raw) is not str or raw.endswith('\r'):
                raise ValueError('Invalid cell text.')
            value = _normalize(raw)
            end = offset + len(value)
            if end > 50_000 or (i < header_count and len(value) * span > 4096):
                raise DocumentError('output_limit', 'Split large tables or shorten their headings.')
            ranges = ((offset, end),) if value.strip() else ()
            kind, suggestion, issues = _suggest(value) if i >= header_count else ('text', None, ())
            if extra_flags:
                issues = tuple(dict.fromkeys((*issues, *extra_flags)))
            if issues:
                warnings.update(issues)
            physical.append(TableCell(i, column, value, ranges, locator=locator, rowspan=height, colspan=span,
                                      suggested_type=kind, suggested_value=suggestion, warnings=issues))
            parts.append(raw)
            offset = end + 1
            column += span
        cells.append(tuple(physical))
        width = max(width, column)
    headers = tuple(' / '.join(c.raw for row in cells[:header_count] for c in row
                               if c.column <= j < c.column + c.colspan) for j in range(width))
    if not header_count or not all(headers) or len(set(headers)) != width:
        warnings.add('uncertain_header')
    if filled != width * n_rows:
        warnings.add('incomplete_grid')
    key = uuid5(NAMESPACE_URL, f'{version.extraction_id}:{locator}').hex
    candidate = TableCandidate(
        key, version.document_id, version.version, version.extraction_id, method,
        caption.text if caption else '', headers, tuple(cells), .7 if warnings else 1., tuple(sorted(warnings)),
        header_count, caption_locator=caption.locator if caption else None,
    )
    return '\n'.join(parts), (candidate,)


def _sections(blocks, version, reader):
    if not isinstance(blocks, list) or not 1 <= len(blocks) <= 10_000:
        raise ValueError('Invalid section count.')
    headings = []
    previous = None
    for position, block in enumerate(blocks, 1):
        kind, level, first, last, path, raw, rows, span = block
        if span:
            start, end = span
            if type(start) is not int or type(end) is not int or not 0 <= start <= end <= 4 * 1024**2:
                raise ValueError('Invalid section source range.')
        if (kind not in ('heading', 'paragraph', 'caption', 'table', 'code') or
                not all(type(n) is int for n in (level, first, last)) or not 1 <= first <= last <= 10_000_000 or
                not isinstance(path, str) or len(path) > 4096 or not isinstance(raw, str) or
                not isinstance(span, list) or not isinstance(rows, list) or bool(rows) != (kind == 'table')):
            raise ValueError('Invalid structural block.')
        locator = f'{reader}:{position}'
        tables = ()
        if rows:
            caption = previous if previous and previous.path == path + '/caption' else None
            raw, tables = _table(version, reader, locator, rows, level, caption)
        text = _normalize(raw)
        if not text.strip():
            raise ValueError('No visible text in section.')
        if len(text) > 50_000:
            raise DocumentError('output_limit', 'Split long sections into smaller paragraphs.')
        if kind == 'heading':
            if not 1 <= level <= 6 or len(text) > 512:
                raise ValueError('Invalid heading.')
            while headings and headings[-1][0] >= level:
                headings.pop()
            headings.append((level, text))
        previous = Section(
            locator, text, tuple(h for _, h in headings), kind=kind, lines=(first, last), path=strip_hidden(path),
            source_range=tuple(span), raw_text=raw if text != raw else None, tables=tables, position=position,
            count=len(blocks),
        )
        yield previous


def _office_sections(blocks, version, reader):
    if not isinstance(blocks, list) or not 1 <= len(blocks) <= 10_000:
        raise ValueError('Invalid section count.')
    pattern = _OFFICE_LOCATORS[reader]
    seen_locators = set()
    previous = None
    for position, block in enumerate(blocks, 1):
        locator, kind, level, raw_headings, path, raw, rows = block
        if (not isinstance(locator, str) or len(locator) > 256 or not pattern.fullmatch(locator) or
                locator in seen_locators or
                kind not in ('heading', 'paragraph', 'caption', 'table', 'notes') or
                type(level) is not int or not isinstance(raw_headings, list) or len(raw_headings) > 8 or
                any(not isinstance(h, str) or len(h) > 512 for h in raw_headings) or
                not isinstance(path, str) or len(path) > 4096 or not isinstance(raw, str) or
                not isinstance(rows, list) or bool(rows) != (kind == 'table')):
            raise ValueError('Invalid Office structural block.')
        seen_locators.add(locator)
        headings = tuple(_normalize(h) for h in raw_headings if h.strip())
        tables = ()
        if rows:
            caption = previous if previous and previous.kind == 'caption' and previous.headings == headings else None
            raw, tables = _table(version, reader, locator, rows, level, caption)
        text = _normalize(raw)
        if not text.strip():
            raise ValueError('No visible text in section.')
        if len(text) > 50_000:
            raise DocumentError('output_limit', 'Split long sections into smaller paragraphs.')
        if kind == 'heading' and (not 1 <= level <= 6 or len(text) > 512):
            raise ValueError('Invalid heading.')
        previous = Section(
            locator, text, headings, kind=kind, path=strip_hidden(path),
            raw_text=raw if text != raw else None, tables=tables, position=position, count=len(blocks),
        )
        yield previous


def sections(payload, version):
    """Keep parser-supplied values out of IDs and derive every cell offset on the host."""
    try:
        result = parser_result(payload)
        office = office_reader(version.parser_profile)
        if result.keys() == {'error'}:
            code = result['error']
            if code == 'missing_extra' and office:
                raise DocumentError('missing_extra', OFFICE_HINT)
            if code in ('encoding', 'empty', 'limit', 'output_limit', 'corrupt', 'encrypted', 'format', 'timeout'):
                kind = 'Office' if office else 'text'
                raise DocumentError(code, f'Cannot read this {kind} document.')
        if office:
            if result.keys() != {'sections'} or office not in OFFICE_READERS:
                raise ValueError('Invalid Office section result or parser profile.')
            yield from _office_sections(result['sections'], version, office)
            return
        reader = text_reader(version.parser_profile)
        if result.keys() != {'sections'} or reader not in TEXT_READERS:
            raise ValueError('Invalid section result or parser profile.')
        yield from _sections(result['sections'], version, reader)
    except (ValueError, TypeError, RecursionError) as exc:
        raise DocumentError('corrupt', 'Invalid document structure.') from exc


def _normalize_package(name: str) -> str:
    return re.sub(r'[-_.]+', '_', name.strip().lower())


def is_permissive_license(expression: str) -> bool:
    """Allowlist SPDX expressions composed only of audited permissive licenses."""
    if not isinstance(expression, str) or not (text := expression.strip()):
        return False
    if (alias := _LICENSE_ALIASES.get(text.lower())) is not None:
        return alias in PERMISSIVE_LICENSES
    tokens = _SPDX_TOKEN.findall(text)
    if not tokens or ''.join(tokens) != re.sub(r'\s+', '', text):
        return False
    pos = 0

    def parse_or() -> bool:
        nonlocal pos
        res = parse_and()
        while pos < len(tokens) and tokens[pos].upper() == 'OR':
            pos += 1
            right = parse_and()
            res = res or right
        return res

    def parse_and() -> bool:
        nonlocal pos
        res = parse_atom()
        while pos < len(tokens) and tokens[pos].upper() == 'AND':
            pos += 1
            right = parse_atom()
            res = res and right
        return res

    def parse_atom() -> bool:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError('Unexpected end of expression.')
        tok = tokens[pos]
        if tok == '(':
            pos += 1
            val = parse_or()
            if pos >= len(tokens) or tokens[pos] != ')':
                raise ValueError('Unclosed parenthesis.')
            pos += 1
            return val
        if tok == ')' or tok.upper() in ('AND', 'OR', 'WITH'):
            raise ValueError('Unexpected operator.')
        pos += 1
        base = tok.lower()
        if pos < len(tokens) and tokens[pos].upper() == 'WITH':
            pos += 1
            if pos >= len(tokens) or tokens[pos] in ('(', ')') or tokens[pos].upper() in ('AND', 'OR', 'WITH'):
                raise ValueError('Missing exception.')
            exc = tokens[pos].lower()
            pos += 1
            return base in PERMISSIVE_LICENSES and exc in PERMISSIVE_EXCEPTIONS
        return base in PERMISSIVE_LICENSES

    try:
        return parse_or() and pos == len(tokens)
    except ValueError:
        return False


def _metadata_license(meta: Mapping[str, Any]) -> str:
    if isinstance(expr := meta.get('License-Expression'), str) and expr.strip():
        return expr.strip()
    raw = meta.get('License')
    if isinstance(raw, str) and (trimmed := raw.strip()) and trimmed.upper() != 'UNKNOWN':
        return trimmed
    classifiers = meta.get_all('Classifier') if hasattr(meta, 'get_all') else meta.get('Classifiers') or ()
    mapped = []
    for entry in classifiers or ():
        if not isinstance(entry, str) or not entry.startswith('License :: '):
            continue
        if entry == 'License :: OSI Approved':
            continue
        if not entry.startswith('License :: OSI Approved :: '):
            return entry
        label = entry.rsplit(' :: ', 1)[1].strip()
        canonical = _LICENSE_ALIASES.get(label.lower())
        if canonical is None:
            if label.lower() in PERMISSIVE_LICENSES:
                canonical = label.lower()
            else:
                return label
        mapped.append(canonical)
    return ' AND '.join(mapped)


def audit_packages(
    packages: Sequence[str], *, metadata_lookup: Callable[[str], Mapping[str, Any]] | None = None, require_installed: bool = False,
) -> tuple[str, ...]:
    """Audit declared packages against forbidden copyleft modules and non-permissive licenses."""
    issues, lookup = [], metadata_lookup or package_metadata
    for pkg in packages:
        if not isinstance(pkg, str) or not pkg.strip():
            issues.append('Empty package name.')
        elif _normalize_package(pkg) in COPYLEFT_MODULES:
            issues.append(f'{pkg}: copyleft package is forbidden.')
        else:
            try:
                lic = _metadata_license(lookup(pkg))
            except PackageNotFoundError:
                if require_installed:
                    issues.append(f'{pkg}: package not installed.')
                continue
            if not is_permissive_license(lic):
                issues.append(f'{pkg}: license {lic!r} is not in the permissive allowlist.')
    return tuple(issues)


def assert_no_copyleft_imports(modules: Iterable[str] | None = None) -> None:
    """Refuse execution if a forbidden copyleft PDF/layout module is loaded."""
    for name in (sys.modules if modules is None else modules):
        root = _normalize_package(str(name).partition('.')[0])
        if root in COPYLEFT_MODULES:
            raise DocumentError('ml_copyleft_blocked', f'Forbidden copyleft module {root!r} is loaded.')


@dataclass(frozen=True, slots=True, kw_only=True)
class TableExtractorPlugin:
    """Administrator-approved optional table extractor plugin descriptor."""

    name: str
    extractor: Any
    code_license: str
    weights_license: str
    packages: tuple[str, ...] = ()
    local_only: bool = True
    no_downloads: bool = True
    profile_tag: Callable[[], str] | str = ''

    def __post_init__(self):
        if not isinstance(self.name, str) or not _PLUGIN_NAME.fullmatch(self.name):
            raise ValueError('Plugin name must match [a-z0-9][a-z0-9_-]{0,31}.')
        if isinstance(self.extractor, (str, bytes)) or not (callable(self.extractor) or callable(getattr(self.extractor, 'detect_page', None))):
            raise ValueError('Provide a Python extractor object or callable, never a string module path.')
        if self.local_only is not True or self.no_downloads is not True:
            raise ValueError('Optional table extractors must run locally without runtime downloads or external vision.')
        if not is_permissive_license(self.code_license) or not is_permissive_license(self.weights_license):
            raise ValueError('Plugin code and weights must carry audited permissive licenses.')
        if not isinstance(self.packages, tuple) or any(not isinstance(p, str) or not p.strip() for p in self.packages):
            raise ValueError('Plugin packages must be a tuple of non-empty package names.')
        if any(_normalize_package(p) in COPYLEFT_MODULES for p in self.packages):
            raise ValueError('Copyleft packages are not permitted.')
        if not (isinstance(self.profile_tag, str) or callable(self.profile_tag)):
            raise ValueError('profile_tag must be a string or zero-argument callable.')

    def resolved_tag(self) -> str:
        raw = self.profile_tag() if callable(self.profile_tag) else self.profile_tag
        prefix = f'{self.name}-'
        if (
            not isinstance(raw, str)
            or not raw.startswith(prefix)
            or not _TAG_SUFFIX.fullmatch(raw.removeprefix(prefix))
            or not ML_PROFILE_TAG_RE.fullmatch(raw)
        ):
            raise ValueError(f'Invalid extractor profile tag {raw!r}; expected {prefix}<fingerprint>.')
        return raw


class ExtractorRegistry:
    """Explicitly populated, administrator-approved registry for optional table extractors."""

    def __init__(self, *, metadata_lookup: Callable[[str], Mapping[str, Any]] | None = None):
        self._approved: dict[str, TableExtractorPlugin] = {}
        self._enabled: set[str] = set()
        self._metadata_lookup = metadata_lookup

    def register(self, plugin: TableExtractorPlugin, *, enabled: bool = False) -> None:
        if not isinstance(plugin, TableExtractorPlugin):
            raise TypeError('Register a TableExtractorPlugin instance.')
        if type(enabled) is not bool:
            raise ValueError('Specify enabled as a boolean.')
        if plugin.name in self._approved:
            raise ValueError(f'Extractor {plugin.name!r} is already registered.')
        if issues := audit_packages(plugin.packages, metadata_lookup=self._metadata_lookup):
            raise DocumentError('ml_copyleft_blocked', '; '.join(issues))
        self._approved[plugin.name] = plugin
        if enabled:
            self._enabled.add(plugin.name)

    def enable(self, name: str) -> None:
        if name not in self._approved:
            raise DocumentError('extractor_unapproved', f'Extractor {name!r} is not approved.')
        if issues := audit_packages(self._approved[name].packages, metadata_lookup=self._metadata_lookup):
            raise DocumentError('ml_copyleft_blocked', '; '.join(issues))
        self._enabled.add(name)

    def disable(self, name: str) -> None:
        if name not in self._approved:
            raise DocumentError('extractor_unapproved', f'Extractor {name!r} is not approved.')
        self._enabled.discard(name)

    def is_approved(self, name: str) -> bool:
        return name in self._approved

    def is_enabled(self, name: str) -> bool:
        return name in self._approved and name in self._enabled

    def approved_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._approved))

    def enabled_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._enabled))

    def resolve(self, name: str) -> TableExtractorPlugin:
        if not isinstance(name, str) or not _PLUGIN_NAME.fullmatch(name) or name not in self._approved:
            raise DocumentError('extractor_unapproved', f'Extractor {name!r} is not approved by an administrator.')
        if name not in self._enabled:
            raise DocumentError('extractor_disabled', f'Extractor {name!r} is approved but not enabled.')
        return self._approved[name]
