"""Bounded OOXML archive and XML safety validation before parsing."""

from __future__ import annotations

import io
import posixpath
import re
import stat
import time
import zipfile
import zlib

from dataclasses import dataclass
from urllib.parse import unquote
from xml.parsers import expat

_CHUNK = 65_536
_RATIO_FLOOR = 65_536
_TOTAL_RATIO_FLOOR = 262_144
_UTF16LE_WS = (b' \x00', b'\t\x00', b'\r\x00', b'\n\x00')
_UTF16BE_WS = (b'\x00 ', b'\x00\t', b'\x00\r', b'\x00\n')

_MAIN_CONTENT_TYPES = {
    'docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml',
    'pptx': 'application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml',
    'xlsx': 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml',
}
_FORBIDDEN_PATH = re.compile(
    r'(?:^|/)(?:vbaproject[^/]*|vbadata[^/]*|macrosheets|dialogsheets|activex|externallinks|oleobject[^/]*)(?:/|$)',
    re.IGNORECASE,
)
_FORBIDDEN_CTYPES = (
    'macroenabled', 'vbaproject', 'vbadata', 'macrosheet', 'activex',
    'externallink', 'oleobject', 'ms-excel.addin',
)
_FORBIDDEN_REL_TYPES = frozenset((
    'vbaproject', 'vbadata', 'xlmacrosheet', 'xlintlmacrosheet', 'macrosheet',
    'dialogsheet', 'activex', 'control', 'attachedtemplate', 'externallink',
    'externallinkpath', 'oleobject', 'package', 'subdocument', 'frame',
))
_FORBIDDEN_XML_LOCAL = frozenset((
    'externalreferences', 'externalreference', 'ddelink', 'oleobjects', 'oleobject',
))


def _check_deadline(deadline: float) -> None:
    if time.monotonic() > deadline:
        raise ArchiveError('timeout', 'Office archive validation timed out.')


def _check_member_path(info: zipfile.ZipInfo) -> str:
    name = info.filename
    if (not name or len(name) > 512 or '\\' in name or name.startswith('/') or ':' in name or
            any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in name)):
        raise ArchiveError('corrupt', 'Unsafe archive member path.')
    if info.create_system == 3:
        mode = info.external_attr >> 16
        if stat.S_IFMT(mode) and (stat.S_ISLNK(mode) or not (stat.S_ISREG(mode) or stat.S_ISDIR(mode))):
            raise ArchiveError('corrupt', 'Unsupported archive entry type.')
    if info.is_dir():
        if info.file_size or info.compress_size or not name.rstrip('/'):
            raise ArchiveError('corrupt', 'Unsafe directory entry.')
        parts = name.rstrip('/').split('/')
    else:
        parts = name.split('/')
    if any(part in ('', '.', '..') for part in parts):
        raise ArchiveError('corrupt', 'Unsafe path traversal in archive.')
    low = name.lower()
    if _FORBIDDEN_PATH.search(low) or (low.endswith('.bin') and any(k in low for k in ('embeddings/', 'activex', 'vba'))):
        raise ArchiveError('corrupt', 'Macros, ActiveX and external links are not allowed.')
    return name


def _resolve_rel_target(rels_member: str, target: str) -> str:
    if (not target or len(target) > 512 or '\\' in target or ':' in target or target.startswith('//') or
            any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in target)):
        raise ArchiveError('corrupt', 'External or unsafe relationship target.')
    if target.startswith('/'):
        normalized = posixpath.normpath(target.lstrip('/'))
    else:
        rels_dir = posixpath.dirname(rels_member)
        base_dir = posixpath.dirname(rels_dir) if posixpath.basename(rels_dir) == '_rels' else rels_dir
        normalized = posixpath.normpath(posixpath.join(base_dir, target)) if base_dir else posixpath.normpath(target)
    if normalized in ('', '.', '..') or normalized.startswith(('../', '/')):
        raise ArchiveError('corrupt', 'Relationship target escapes the archive.')
    return normalized


def _looks_like_xml(chunk: bytes) -> bool | None:
    """Return True if chunk begins with XML, False if not XML, or None if only BOM/whitespace."""
    if chunk.startswith((b'\xff\xfe', b'\xfe\xff')):
        ws, lt = (_UTF16LE_WS, b'<\x00') if chunk[:2] == b'\xff\xfe' else (_UTF16BE_WS, b'\x00<')
        body = chunk[2:]
        i = 0
        while i + 1 < len(body) and body[i:i + 2] in ws:
            i += 2
        return None if i >= len(body) else body[i:i + 2] == lt
    if chunk.startswith(b'\xef\xbb\xbf'):
        chunk = chunk[3:]
    stripped = chunk.lstrip(b' \t\r\n')
    if not stripped:
        return None
    if stripped.startswith(b'<'):
        return True
    for ws, lt in ((_UTF16LE_WS, b'<\x00'), (_UTF16BE_WS, b'\x00<')):
        i = 0
        while i + 1 < len(chunk) and chunk[i:i + 2] in ws:
            i += 2
        if i < len(chunk) and chunk[i:i + 2] == lt:
            return True
    return False


def _xml_validator(member: str, limits: ArchiveLimits, deadline: float, state: dict):
    parser = expat.ParserCreate(namespace_separator=' ')
    depth = 0
    is_ctypes = member == '[Content_Types].xml'
    is_rels = member.lower().endswith('.rels')
    is_root_rels = member == '_rels/.rels'

    def reject(*_args):
        raise ArchiveError('corrupt', 'XML declarations and external entities are not allowed.')

    def start(name: str, attrs: dict[str, str]):
        nonlocal depth
        depth += 1
        state['elements'] += 1
        if depth > limits.max_xml_depth or state['elements'] > limits.max_xml_elements:
            raise ArchiveError('limit', 'Office XML exceeds nesting or element limits.')
        if state['elements'] & 1023 == 0:
            _check_deadline(deadline)
        local = name.rsplit(' ', 1)[-1]
        if local.lower() in _FORBIDDEN_XML_LOCAL:
            raise ArchiveError('corrupt', 'External links and embedded objects are not allowed.')
        if is_ctypes and local in ('Override', 'Default'):
            ctype = (attrs.get('ContentType') or '').strip().lower()
            if any(bad in ctype for bad in _FORBIDDEN_CTYPES):
                raise ArchiveError('corrupt', 'Macro-enabled or active content is not allowed.')
            if ctype:
                state['content_types'].add(ctype)
                if ctype.endswith(('+xml', '/xml')):
                    if local == 'Override' and (part := (attrs.get('PartName') or '').strip().lstrip('/')):
                        norm = posixpath.normpath(part)
                        state['xml_parts'].add(norm.casefold())
                        if '%' in norm:
                            state['xml_parts'].add(unquote(norm).casefold())
                    elif local == 'Default' and (ext := (attrs.get('Extension') or '').strip().lstrip('.')):
                        state['xml_exts'].add(ext.casefold())
        elif is_rels and local == 'Relationship':
            if (attrs.get('TargetMode') or 'Internal').strip().lower() != 'internal':
                raise ArchiveError('corrupt', 'External relationships are not allowed.')
            rel_suffix = (attrs.get('Type') or '').strip().rsplit('/', 1)[-1].lower()
            if rel_suffix in _FORBIDDEN_REL_TYPES:
                raise ArchiveError('corrupt', 'Macros, ActiveX and external relationships are not allowed.')
            resolved = _resolve_rel_target(member, (attrs.get('Target') or '').strip())
            if is_root_rels and rel_suffix == 'officedocument':
                state['office_docs'].append(resolved)

    def end(_name: str):
        nonlocal depth
        depth -= 1

    for attr in ('StartDoctypeDeclHandler', 'EntityDeclHandler', 'UnparsedEntityDeclHandler',
                 'NotationDeclHandler', 'ExternalEntityRefHandler'):
        setattr(parser, attr, reject)
    parser.StartElementHandler = start
    parser.EndElementHandler = end
    return parser


def validate_ooxml(data: bytes, kind: str, limits: ArchiveLimits | None = None) -> tuple[str, ...]:
    """Validate an OOXML archive's bounds, paths, XML safety, macros and relationships."""
    limits = limits or ArchiveLimits()
    if kind not in _MAIN_CONTENT_TYPES or not data.startswith(b'PK\x03\x04'):
        raise ArchiveError('format', 'Unsupported or non-OOXML Office file.')
    if len(data) > limits.max_compressed_bytes:
        raise ArchiveError('limit', 'Office file exceeds compressed byte limit.')
    deadline = time.monotonic() + limits.max_seconds
    try:
        zf = zipfile.ZipFile(io.BytesIO(data), 'r')
    except (zipfile.BadZipFile, OSError, ValueError) as exc:
        raise ArchiveError('corrupt', 'Invalid Office archive.') from exc

    with zf:
        infos = zf.infolist()
        if not infos:
            raise ArchiveError('corrupt', 'Empty Office archive.')
        if len(infos) > limits.max_members:
            raise ArchiveError('limit', 'Archive exceeds member count limit.')
        seen, members, file_infos, declared_total = set(), [], [], 0
        for info in infos:
            if info.flag_bits & 0x1:
                raise ArchiveError('encrypted', 'Encrypted Office files are not supported.')
            name = _check_member_path(info)
            if name.casefold() in seen:
                raise ArchiveError('corrupt', 'Duplicate archive member path.')
            seen.add(name.casefold())
            if info.is_dir():
                continue
            members.append(name)
            file_infos.append(info)
            declared_total += info.file_size
            if (info.file_size > limits.max_member_bytes or declared_total > limits.max_total_bytes or
                    (info.file_size > _RATIO_FLOOR and info.file_size > limits.max_ratio * max(info.compress_size, 1))):
                raise ArchiveError('limit', 'Archive exceeds size or compression ratio limit.')

        member_set = set(members)
        if '[Content_Types].xml' not in member_set or '_rels/.rels' not in member_set:
            raise ArchiveError('corrupt', 'Missing required OOXML package metadata.')

        state = {
            'elements': 0, 'content_types': set(), 'office_docs': [],
            'xml_parts': set(), 'xml_exts': set(),
        }
        total_bytes = 0
        # Validate [Content_Types].xml first so XML part overrides and extensions apply to all remaining members.
        ordered = sorted(file_infos, key=lambda info: info.filename != '[Content_Types].xml')
        for info in ordered:
            _check_deadline(deadline)
            name = info.filename
            low = name.lower()
            ext = low.rsplit('.', 1)[1] if '.' in low else ''
            is_xml = (low.endswith(('.xml', '.rels')) or name.casefold() in state['xml_parts'] or
                      (bool(ext) and ext in state['xml_exts']))
            parser = _xml_validator(name, limits, deadline, state) if is_xml else None
            sniff_pending, sniff_bom = not is_xml, b''
            member_bytes = 0
            try:
                with zf.open(info, 'r') as stream:
                    while chunk := stream.read(_CHUNK):
                        _check_deadline(deadline)
                        if sniff_pending:
                            if not member_bytes:
                                if chunk.startswith((b'\xff\xfe', b'\xfe\xff')):
                                    sniff_bom = chunk[:2]
                                elif chunk.startswith(b'\xef\xbb\xbf'):
                                    sniff_bom = chunk[:3]
                            probe = sniff_bom + chunk if member_bytes and sniff_bom else chunk
                            verdict = _looks_like_xml(probe)
                            if verdict is True:
                                parser = _xml_validator(name, limits, deadline, state)
                                if member_bytes and sniff_bom:
                                    parser.Parse(sniff_bom, False)
                                sniff_pending = False
                            elif verdict is False:
                                sniff_pending = False
                        member_bytes += len(chunk)
                        total_bytes += len(chunk)
                        if (member_bytes > limits.max_member_bytes or total_bytes > limits.max_total_bytes or
                                (member_bytes > _RATIO_FLOOR and member_bytes > limits.max_ratio * max(info.compress_size, 1)) or
                                (total_bytes > _TOTAL_RATIO_FLOOR and total_bytes > limits.max_ratio * max(len(data), 1))):
                            raise ArchiveError('limit', 'Decompressed Office archive exceeds byte or ratio limit.')
                        if parser is not None:
                            parser.Parse(chunk, False)
                if parser is not None:
                    parser.Parse(b'', True)
            except ArchiveError:
                raise
            except (expat.ExpatError, zipfile.BadZipFile, zlib.error, RuntimeError, OSError, ValueError) as exc:
                raise ArchiveError('corrupt', 'Malformed Office archive or XML.') from exc

        if _MAIN_CONTENT_TYPES[kind] not in state['content_types']:
            raise ArchiveError('format', f'Archive is not a valid {kind.upper()} document.')
        if not state['office_docs'] or not all(doc in member_set for doc in state['office_docs']):
            raise ArchiveError('corrupt', 'Missing main Office document part.')
        return tuple(members)


class ArchiveError(Exception):
    """Typed refusal for malformed, oversized or unsafe OOXML archives."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class ArchiveLimits:
    max_compressed_bytes: int = 10 * 1024**2
    max_members: int = 512
    max_member_bytes: int = 16 * 1024**2
    max_total_bytes: int = 32 * 1024**2
    max_ratio: float = 100.0
    max_xml_depth: int = 64
    max_xml_elements: int = 250_000
    max_seconds: float = 30.0
