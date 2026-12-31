"""Bounded OOXML validation, native Office locators, citations and reviewed tables."""

from __future__ import annotations

import io
import json
import os
import socket
import subprocess
import sys
import zipfile

from dataclasses import replace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from lumen.documents import DocumentError
from lumen.documents.connectors.local import LocalConnector
from lumen.documents.connectors.upload import UploadPolicy, UploadQueue, sniff
from lumen.documents.extractors import office as office_extractor
from lumen.documents.extractors.archives import (
    ArchiveError, ArchiveLimits, validate_ooxml,
)
from lumen.documents.extractors.base import (
    OFFICE_HINT, mime_type, office_matches, office_reader, profile_for,
    sections,
)
from lumen.documents.extractors.office import extract
from lumen.documents.isolation import PodmanLauncher
from lumen.documents.jobs import HOSTED_PROFILE
from lumen.documents.models import Version
from lumen.documents.policy import Policy
from lumen.documents.retrieval import IndexedLibrary, Search
from lumen.documents.sync import SyncJob
from lumen.documents.tables import reviewed_table
from lumen.documents.text import TextEvidence

posix = pytest.mark.skipif(os.name != 'posix', reason='Local storage requires POSIX')


def _zip_bytes(entries: dict[str, bytes], *, attrs: dict[str, int] | None = None, encrypted: bool = False) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in entries.items():
            info = zipfile.ZipInfo(name)
            info.compress_type = zipfile.ZIP_DEFLATED
            if attrs and name in attrs:
                info.create_system = 3
                info.external_attr = attrs[name]
            zf.writestr(info, content)
    raw = bytearray(buf.getvalue())
    if encrypted:
        raw[6] |= 0x01
        if (cd := raw.rfind(b'PK\x01\x02')) >= 0:
            raw[cd + 8] |= 0x01
    return bytes(raw)


def _minimal_ooxml(kind: str = 'docx', extra: dict[str, bytes] | None = None,
                   rels_override: bytes | None = None, ctypes_override: bytes | None = None) -> bytes:
    mains = {
        'docx': ('word/document.xml', 'application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml',
                 b'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body/></w:document>'),
        'pptx': ('ppt/presentation.xml', 'application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml',
                 b'<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"/>'),
        'xlsx': ('xl/workbook.xml', 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml',
                 b'<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheets/></workbook>'),
    }
    part, ctype, body = mains[kind]
    ctypes = ctypes_override or (
        f'<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        f'<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        f'<Default Extension="xml" ContentType="application/xml"/><Override PartName="/{part}" ContentType="{ctype}"/></Types>'
    ).encode()
    rels = rels_override or (
        f'<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f'<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="{part}"/>'
        f'</Relationships>'
    ).encode()
    return _zip_bytes({'[Content_Types].xml': ctypes, '_rels/.rels': rels, part: body, **(extra or {})})


def make_docx() -> bytes:
    docx = pytest.importorskip('docx')
    from docx.oxml import OxmlElement

    doc = docx.Document()
    doc.add_heading('Quarterly Report', level=1)
    doc.add_heading('Operations', level=2)
    p = doc.add_paragraph()
    p.add_run('Visible margin is 14.2%.')
    p.add_run(' SECRET_HIDDEN_RUN').font.hidden = True
    p.add_run(' SECRET_WEB_HIDDEN')._r.get_or_add_rPr().append(OxmlElement('w:webHidden'))
    doc.add_paragraph('Table 1: Regional performance').style = doc.styles['Caption']
    tbl = doc.add_table(rows=4, cols=3)
    tbl.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
    tbl.cell(0, 0).text = 'Region'
    tbl.cell(0, 1).merge(tbl.cell(0, 2)).text = 'Metrics'
    for r, vals in enumerate([('North', '120', '18.5'), ('South', '95', '12.0'), ('', '105', '14.5')], 1):
        for c, v in enumerate(vals):
            if v:
                tbl.cell(r, c).text = v
    tbl.cell(2, 0).merge(tbl.cell(3, 0))
    doc.add_section()
    p2 = doc.add_paragraph('Second section conclusion: backlog cleared.')
    del_elem, del_r, del_t = OxmlElement('w:del'), OxmlElement('w:r'), OxmlElement('w:delText')
    del_t.text = ' DELETED_TEXT'
    del_r.append(del_t)
    del_elem.append(del_r)
    p2._p.append(del_elem)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def make_pptx() -> bytes:
    pptx = pytest.importorskip('pptx')
    from pptx.util import Inches

    prs = pptx.Presentation()
    s1 = prs.slides.add_slide(prs.slide_layouts[1])
    s1.shapes.title.text, s1.placeholders[1].text = 'Annual Review', 'Preliminary guidance: 4%.'
    hidden = s1.shapes.add_textbox(Inches(1), Inches(4), Inches(3), Inches(1))
    hidden.text_frame.text = 'HIDDEN_SHAPE_SECRET'
    hidden._element.find('{http://schemas.openxmlformats.org/presentationml/2006/main}nvSpPr/'
                         '{http://schemas.openxmlformats.org/presentationml/2006/main}cNvPr').set('hidden', '1')
    s1.notes_slide.notes_text_frame.text = 'Speaker note on slide 1: confirm audit signoff.'

    s2 = prs.slides.add_slide(prs.slide_layouts[1])
    s2.shapes.title.text, s2.placeholders[1].text = 'Annual Review', 'Final revenue rose 19.4% to 84.2 million.'
    tbl = s2.shapes.add_table(3, 2, Inches(1), Inches(3), Inches(5), Inches(2)).table
    for r, row in enumerate([('Segment', 'Revenue'), ('Cloud', '52.1'), ('Core', '32.1')]):
        for c, val in enumerate(row):
            tbl.cell(r, c).text = val
    s2.notes_slide.notes_text_frame.text = 'Speaker note on slide 2: highlight cloud mix.'

    s3 = prs.slides.add_slide(prs.slide_layouts[1])
    s3.shapes.title.text, s3.placeholders[1].text = 'Internal Draft', 'HIDDEN_SLIDE_SECRET'
    s3._element.set('show', '0')
    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


def make_xlsx(*, include_merged: bool = True, include_uncached_formula: bool = True) -> bytes:
    openpyxl = pytest.importorskip('openpyxl')

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = 'Summary'
    for row in [('Region', 'Units', 'Revenue', 'HiddenColHeader'),
                ('North', 120, 48.5, 'HIDDEN_COL_VALUE'),
                ('South', 85, '=SUM(C2,10)' if include_uncached_formula else 58.5, None),
                ('HIDDEN_ROW_LABEL', 999, 999, None)]:
        ws.append(list(row))
    ws.column_dimensions['D'].hidden = True
    ws.row_dimensions[4].hidden = True

    ws2 = wb.create_sheet('Q1 Sales')
    ws2['A1'] = 'Q1 Summary'
    for r, vals in [(3, ('Category', 'Amount')), (4, ('Hardware', 310)), (5, ('Services', 420))]:
        ws2.cell(r, 1, vals[0])
        ws2.cell(r, 2, vals[1])
    if include_merged:
        ws2.merge_cells('A6:B6')
        ws2['A6'] = 'Merged footnote row'
    for name, state, val in [('Confidential', 'hidden', 'HIDDEN_SHEET_SECRET'), ('Internal', 'veryHidden', 'VERY_HIDDEN_SECRET')]:
        s = wb.create_sheet(name)
        s.sheet_state, s['A1'] = state, val
    buf = io.BytesIO()
    wb.save(buf)
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(buf.getvalue()), 'r') as zin, zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            content = zin.read(item.filename)
            if item.filename == 'xl/worksheets/sheet1.xml':
                content = content.replace(b'<c r="C2"><v>48.5</v></c>', b'<c r="C2"><f>20+28.5</f><v>48.5</v></c>')
            zout.writestr(item, content)
    return out.getvalue()


def _read_office(name: str, data: bytes):
    profile = profile_for('local', mime_type(name))
    return list(sections(json.dumps(extract(data, office_reader(profile))), Version('doc', 'ver', 'ext', profile)))


def test_format_registry_and_sniff():
    for ext, reader in [('.docx', 'docx'), ('.pptx', 'pptx'), ('.xlsx', 'xlsx')]:
        mime = mime_type(f'report{ext}')
        assert mime and office_reader(profile_for('local', mime)) == reader
        assert sniff(f'report{ext}', b'PK\x03\x04rest') == mime and sniff(f'report{ext}', b'not-a-zip') is None


def _dup_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as zf:
        zf.writestr('word/Document.xml', b'<a/>')
        zf.writestr('word/document.xml', b'<a/>')
    return buf.getvalue()


@pytest.mark.parametrize(('data', 'kind', 'limits', 'code'), [
    (_zip_bytes({'../escape.xml': b'<a/>'}), 'docx', None, 'corrupt'),
    (_zip_bytes({'word\\document.xml': b'<a/>'}), 'docx', None, 'corrupt'),
    (_dup_zip(), 'docx', None, 'corrupt'),
    (_zip_bytes({'word/link.xml': b'/etc/passwd'}, attrs={'word/link.xml': 0o120777 << 16}), 'docx', None, 'corrupt'),
    (_minimal_ooxml('docx', extra={'word/vbaProject.bin': b'macro'}), 'docx', None, 'corrupt'),
    (_minimal_ooxml('xlsx', ctypes_override=(
        b'<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        b'<Override PartName="/xl/workbook.xml" ContentType="application/vnd.ms-excel.sheet.macroEnabled.main+xml"/></Types>'
    )), 'xlsx', None, 'corrupt'),
    (_minimal_ooxml('docx', rels_override=(
        b'<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        b'<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        b'<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/attachedTemplate" '
        b'Target="https://evil.example/a.dotm" TargetMode="External"/></Relationships>'
    )), 'docx', None, 'corrupt'),
    (_minimal_ooxml('docx', rels_override=(
        b'<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        b'<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        b'<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="http://evil.example/p.png"/></Relationships>'
    )), 'docx', None, 'corrupt'),
    (_minimal_ooxml('docx', extra={'word/document.xml': (
        b'<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
        b'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">&xxe;</w:document>'
    )}), 'docx', None, 'corrupt'),
    (_minimal_ooxml('docx', extra={'word/document.xml': b'<a>' * 80 + b'x' + b'</a>' * 80}), 'docx', None, 'limit'),
    (_zip_bytes({f'part_{i}.txt': b'x' for i in range(12)}), 'docx', ArchiveLimits(max_members=10), 'limit'),
    (_minimal_ooxml('docx', extra={'word/payload.txt': b'0' * 200_000}), 'docx', ArchiveLimits(max_ratio=50.0), 'limit'),
    (_minimal_ooxml('docx', extra={'word/payload.txt': b'0' * 200_000}), 'docx', ArchiveLimits(max_member_bytes=100_000, max_ratio=10_000.0), 'limit'),
    (_zip_bytes({'word/document.xml': b'<a/>'}, encrypted=True), 'docx', None, 'encrypted'),
    (_minimal_ooxml('docx'), 'xlsx', None, 'format'),
    (_minimal_ooxml('docx'), 'docx', ArchiveLimits(max_seconds=-1.0), 'timeout'),
])
def test_archive_validation_refuses_unsafe_or_oversized_inputs(data, kind, limits, code):
    with pytest.raises(ArchiveError) as exc:
        validate_ooxml(data, kind, limits)
    assert exc.value.code == code


def _non_xml_part_docx(part_name: str, payload: bytes, *, declared_xml: bool = True) -> bytes:
    main = 'application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml'
    if declared_xml:
        ctypes = (
            f'<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            f'<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            f'<Override PartName="/{part_name}" ContentType="{main}"/></Types>'
        ).encode()
        rels = (
            f'<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="{part_name}"/>'
            f'</Relationships>'
        ).encode()
        return _zip_bytes({'[Content_Types].xml': ctypes, '_rels/.rels': rels, part_name: payload})
    return _minimal_ooxml('docx', extra={part_name: payload})


@pytest.mark.parametrize(('data', 'code'), [
    (_non_xml_part_docx('word/docpart', b'<a>' * 80 + b'x' + b'</a>' * 80), 'limit'),
    (_non_xml_part_docx('word/docpart', b'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:oleObject/></w:document>'), 'corrupt'),
    (_non_xml_part_docx('word/docpart', b'\xef\xbb\xbf<!DOCTYPE foo [<!ENTITY xxe "x">]><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"/>'), 'corrupt'),
    (_non_xml_part_docx('word/docpart', '<!DOCTYPE foo><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"/>'.encode('utf-16-le'), declared_xml=False), 'corrupt'),
    (_non_xml_part_docx('word/extra.vml', b'\xff\xfe' + '<!DOCTYPE foo><a/>'.encode('utf-16-le'), declared_xml=False), 'corrupt'),
    (_non_xml_part_docx('word/extra.vml', b'\xfe\xff' + '<!DOCTYPE foo><a/>'.encode('utf-16-be'), declared_xml=False), 'corrupt'),
    (_non_xml_part_docx('word/extra.vml', b'\xef\xbb\xbf  <!DOCTYPE foo><a/>', declared_xml=False), 'corrupt'),
])
def test_archive_validation_checks_non_xml_parts_and_boms(data, code):
    with pytest.raises(ArchiveError) as exc:
        validate_ooxml(data, 'docx')
    assert exc.value.code == code


def test_office_matches_hosted_and_local_profiles():
    hosted = f'{HOSTED_PROFILE}{"a" * 64}'
    other = f'{HOSTED_PROFILE}{"b" * 64}'
    assert office_matches(f'{hosted}:office-v1:xlsx', hosted)
    assert not office_matches(f'{other}:office-v1:xlsx', hosted)
    assert not office_matches('local:openpyxl-3.1.5:office-v1:xlsx', hosted)
    assert not office_matches(f'{hosted}:office-v1:pdf', hosted)
    for local_base in ('local', 'layout-v1:pypdfium2-4.30:pypdf-5.0:scan-v1', 'local:no-pdf'):
        assert office_matches('local:openpyxl-3.1.5:office-v1:xlsx', local_base)
        assert office_matches('local:python-pptx-1.0.2:office-v1:pptx', local_base)
        assert office_matches('local:python-docx-1.1.2:office-v1:docx', local_base)
        assert office_matches(f'{local_base}:office-v1:xlsx', local_base)
        assert not office_matches('local:openpyxl-3.1.5:office-v1:pptx', local_base)
        assert not office_matches('local:openpyxl-3.1.5:extra:office-v1:xlsx', local_base)
        assert not office_matches(f'{hosted}:office-v1:xlsx', local_base)
        assert not office_matches('local:openpyxl-3.1.5:office-v1:bad', local_base)


@pytest.mark.parametrize(('kind', 'module'), [('docx', 'docx'), ('pptx', 'pptx'), ('xlsx', 'openpyxl')])
def test_missing_extra_gives_install_hint(kind, module, monkeypatch):
    monkeypatch.setitem(sys.modules, module, None)
    payload = extract(_minimal_ooxml(kind), kind)
    assert payload == {'error': 'missing_extra'}
    version = Version('doc', 'ver', 'ext', profile_for('local', mime_type(f'file.{kind}')))
    with pytest.raises(DocumentError, match=r'lumen\[docs-office\]') as exc:
        list(sections(json.dumps(payload), version))
    assert exc.value.code == 'missing_extra' and OFFICE_HINT in str(exc.value)


@pytest.mark.parametrize('payload', [
    b'{"sections":[["bad:locator","paragraph",0,[],"p","text",[]]]}',
    b'{"sections":[["docx:s1/p1","paragraph",0,[],"p","A",[]],["docx:s1/p1","paragraph",0,[],"p","B",[]]]}',
    b'{"sections":[["xlsx:Summary!A1:B2","table",1,["Summary"],"Summary!A1:B2","",[[["A",1,1,["bad_flag"]]]]]]}',
])
def test_host_rejects_untrusted_office_locators_and_flags(payload):
    for ext in ('docx', 'xlsx'):
        with pytest.raises(DocumentError) as exc:
            list(sections(payload, Version('doc', 'ver', 'ext', profile_for('local', mime_type(f'a.{ext}')))))
        assert exc.value.code == 'corrupt'


def test_docx_sections_tables_merged_cells_and_hidden_excluded(monkeypatch):
    connect = Mock(side_effect=AssertionError('unexpected network request'))
    monkeypatch.setattr(socket.socket, 'connect', connect)
    blocks = _read_office('report.docx', make_docx())
    connect.assert_not_called()
    text = '\n'.join(b.text for b in blocks)
    assert 'Visible margin is 14.2%.' in text and 'Second section conclusion: backlog cleared.' in text
    assert all(secret not in text for secret in ('SECRET_HIDDEN_RUN', 'SECRET_WEB_HIDDEN', 'DELETED_TEXT'))
    para = next(b for b in blocks if 'Visible margin' in b.text)
    assert para.locator.startswith('docx:s1/p') and para.headings == ('Quarterly Report', 'Operations')
    assert next(b for b in blocks if 'Second section' in b.text).locator.startswith('docx:s2/p')
    table_sec = next(b for b in blocks if b.tables)
    table, = table_sec.tables
    assert table_sec.locator == 'docx:s1/t1' and table.caption == 'Table 1: Regional performance'
    assert 'merged_cells' in table.warnings and table.rows[0][1].colspan == 2 and table.rows[2][0].rowspan == 2
    assert table.rows[3][0].column == 1 and table.rows[3][0].raw == '105'


def test_pptx_duplicate_slide_labels_notes_tables_and_hidden_excluded(monkeypatch):
    connect = Mock(side_effect=AssertionError('unexpected network request'))
    monkeypatch.setattr(socket.socket, 'connect', connect)
    blocks = _read_office('deck.pptx', make_pptx())
    connect.assert_not_called()
    text = '\n'.join(b.text for b in blocks)
    assert 'HIDDEN_SHAPE_SECRET' not in text and 'HIDDEN_SLIDE_SECRET' not in text
    titles = [b for b in blocks if b.kind == 'heading' and b.text == 'Annual Review']
    assert {b.locator for b in titles} == {'pptx:slide-1/shape-1', 'pptx:slide-2/shape-1'}
    assert [b.headings for b in titles] == [('Slide 1: Annual Review',), ('Slide 2: Annual Review',)]
    notes = [b for b in blocks if b.kind == 'notes']
    assert [n.locator for n in notes] == ['pptx:slide-1/notes', 'pptx:slide-2/notes']
    assert all('Speaker notes' in n.headings for n in notes)
    table_sec = next(b for b in blocks if b.tables)
    assert table_sec.locator == 'pptx:slide-2/table-1' and table_sec.tables[0].data_rows[0][1].raw == '52.1'


def test_xlsx_sheet_ranges_formulas_merges_and_hidden(monkeypatch):
    connect = Mock(side_effect=AssertionError('unexpected network request'))
    monkeypatch.setattr(socket.socket, 'connect', connect)
    blocks = _read_office('workbook.xlsx', make_xlsx())
    connect.assert_not_called()
    text = '\n'.join(b.text for b in blocks)
    assert all(secret not in text for secret in ('HIDDEN_COL_VALUE', 'HIDDEN_ROW_LABEL', 'HIDDEN_SHEET_SECRET', 'VERY_HIDDEN_SECRET'))
    summary = next(b for b in blocks if b.locator == 'xlsx:Summary!A1:C3').tables[0]
    assert summary.headers == ('Region', 'Units', 'Revenue') and summary.data_rows[0][2].raw == '48.5'
    assert summary.data_rows[1][2].raw == '' and 'uncached_formula' in summary.data_rows[1][2].warnings
    assert 'uncached_formula' in summary.warnings
    q1 = next(b for b in blocks if b.locator == "xlsx:'Q1 Sales'!A3:B6").tables[0]
    assert 'merged_cells' in q1.warnings and q1.rows[-1][0].colspan == 2
    with pytest.raises(ValueError, match='unmerged'):
        reviewed_table(q1, (('category', 'text'), ('amount', 'integer')))


def test_docx_multicolumn_vmerge_continue_does_not_double_count_rowspan():
    docx = pytest.importorskip('docx')
    from docx.oxml import OxmlElement

    doc = docx.Document()
    tbl = doc.add_table(rows=2, cols=3)
    tbl.cell(0, 0).merge(tbl.cell(0, 1)).text = 'Group'
    tbl.cell(0, 2).text = 'Val'
    restart = OxmlElement('w:vMerge')
    restart.set('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}val', 'restart')
    tbl.cell(0, 0)._tc.get_or_add_tcPr().append(restart)
    for c in (0, 1):
        tbl.cell(1, c)._tc.get_or_add_tcPr().append(OxmlElement('w:vMerge'))
    tbl.cell(1, 2).text = '42'
    buf = io.BytesIO()
    doc.save(buf)
    table, = next(b for b in _read_office('vmerge.docx', buf.getvalue()) if b.tables).tables
    assert table.rows[0][0].rowspan == 2 and table.rows[0][0].colspan == 2
    assert table.rows[1][0].column == 2 and table.rows[1][0].raw == '42'


def test_pptx_full_row_vmerge_and_trailing_cr():
    pptx = pytest.importorskip('pptx')
    from pptx.util import Inches

    prs = pptx.Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    tbl = slide.shapes.add_table(3, 2, Inches(1), Inches(1), Inches(4), Inches(2)).table
    tbl.cell(0, 0).merge(tbl.cell(1, 1))
    tbl.cell(0, 0).text = 'Banner'
    tbl.cell(2, 0).text, tbl.cell(2, 1).text = 'Key', '10'
    buf, out = io.BytesIO(), io.BytesIO()
    prs.save(buf)
    with zipfile.ZipFile(io.BytesIO(buf.getvalue()), 'r') as zin, zipfile.ZipFile(out, 'w') as zout:
        for item in zin.infolist():
            content = zin.read(item.filename)
            if item.filename == 'ppt/slides/slide1.xml':
                content = content.replace(b'>Banner<', b'>Banner&#13;<')
            zout.writestr(item, content)
    table, = next(b for b in _read_office('banner.pptx', out.getvalue()) if b.tables).tables
    assert 'merged_cells' in table.warnings and len(table.rows) == 2
    assert table.rows[0][0].raw == 'Banner' and table.rows[0][0].rowspan == 1 and table.rows[0][0].colspan == 2
    assert [c.raw for c in table.rows[1]] == ['Key', '10']


def test_xlsx_merged_banner_and_vertical_collapse_preserve_warning():
    openpyxl = pytest.importorskip('openpyxl')

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = 'Banner'
    ws.merge_cells('A1:C2')
    ws['A1'] = 'Q1 Summary'
    ws.append([])
    ws.append(['Region', 'Units', 'Revenue'])
    ws.append(['North', 10, 20])
    ws2 = wb.create_sheet('Vert')
    ws2.merge_cells('A1:A2')
    ws2.merge_cells('B1:B2')
    ws2['A1'], ws2['B1'] = 'Item', 'Val'
    ws2.append([])
    ws2.append(['X', 5])
    buf = io.BytesIO()
    wb.save(buf)
    blocks = {b.locator: b.tables[0] for b in _read_office('banner.xlsx', buf.getvalue()) if b.tables}
    banner = blocks['xlsx:Banner!A1:C4']
    assert 'merged_cells' in banner.warnings and len(banner.rows) == 3 and banner.rows[0][0].raw == 'Q1 Summary'
    vert = blocks['xlsx:Vert!A1:B3']
    assert 'merged_cells' in vert.warnings and len(vert.rows) == 2 and [c.raw for c in vert.rows[1]] == ['X', '5']


def test_xlsx_omitted_row_and_cell_r_attributes():
    openpyxl = pytest.importorskip('openpyxl')

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = 'NoR'
    ws['A1'] = 'placeholder'
    buf, out = io.BytesIO(), io.BytesIO()
    wb.save(buf)
    sheet_xml = (
        b'<?xml version="1.0" encoding="UTF-8"?>'
        b'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
        b'<row><c t="inlineStr"><is><t>Name</t></is></c><c t="inlineStr"><is><t>Total</t></is></c></row>'
        b'<row hidden="1"><c t="inlineStr"><is><t>SECRET_ROW</t></is></c><c><v>999</v></c></row>'
        b'<row><c t="inlineStr"><is><t>Visible</t></is></c><c><f>=1+1</f></c></row>'
        b'</sheetData></worksheet>'
    )
    with zipfile.ZipFile(io.BytesIO(buf.getvalue()), 'r') as zin, zipfile.ZipFile(out, 'w') as zout:
        for item in zin.infolist():
            zout.writestr(item, sheet_xml if item.filename == 'xl/worksheets/sheet1.xml' else zin.read(item.filename))
    blocks = _read_office('nor.xlsx', out.getvalue())
    text = '\n'.join(b.text for b in blocks)
    assert 'SECRET_ROW' not in text and '999' not in text
    table, = blocks[0].tables
    assert 'uncached_formula' in table.warnings and 'uncached_formula' in table.data_rows[0][1].warnings


@pytest.mark.parametrize(('old', 'new'), [
    (b'ref="A1:A1"', b'ref="A1:A100000"'),
    (b'<dimension ref="A1:A1"/>', b''),
    (b'</sheetData>', b'</sheetData><mergeCells count="1"><mergeCell ref="A1:A50000000"/></mergeCells>'),
    (b'<c r="A1"', b'<c r="A50000000"'),
])
def test_xlsx_dimension_bounds_rejected_before_and_during_reading(old, new):
    openpyxl = pytest.importorskip('openpyxl')
    wb = openpyxl.Workbook()
    wb.active['A1'] = 'ok'
    buf, out = io.BytesIO(), io.BytesIO()
    wb.save(buf)
    with zipfile.ZipFile(io.BytesIO(buf.getvalue()), 'r') as zin, zipfile.ZipFile(out, 'w') as zout:
        for item in zin.infolist():
            content = zin.read(item.filename)
            if item.filename == 'xl/worksheets/sheet1.xml':
                content = content.replace(old, new)
                if not new:
                    content = content.replace(b'<row r="1">', b'<row r="100001">')
            zout.writestr(item, content)
    assert extract(out.getvalue(), 'xlsx') == {'error': 'limit'}


@posix
async def test_sync_citations_verify_and_publish_office_tables(tmp_path, queue):
    root = tmp_path / 'office'
    root.mkdir()
    (root / 'deck.pptx').write_bytes(make_pptx())
    (root / 'clean.xlsx').write_bytes(make_xlsx(include_merged=False, include_uncached_formula=False))
    (root / 'bad.docx').write_bytes(_minimal_ooxml('docx', extra={'word/vbaProject.bin': b'macro'}))
    collection = queue.store.create_collection(Policy(assistant=True))
    with LocalConnector(root) as folder:
        job = SyncJob(queue, collection, folder, trusted=True)
        progress = await job.run()
        assert (progress.ready, progress.failed) == (2, 1)
        docs = {doc.title: doc for doc in queue.store.list()}
        assert set(docs) == {'deck.pptx', 'clean.xlsx'} and (await job.run()).unchanged == 2
        with IndexedLibrary(job.index) as library:
            hit = (await library.search('84.2 million', (docs['deck.pptx'].document_id,))).hits[0]
            assert hit.locator == 'pptx:slide-2/shape-2' and hit.headings == ('Slide 2: Annual Review',)
            citation = TextEvidence.from_anchor(hit, 'deck.pptx')
            assert await citation.verify(library)
            assert not await replace(citation, locator='pptx:slide-1/shape-2').verify(library)
            note_hit = (await library.search('highlight cloud mix', (docs['deck.pptx'].document_id,))).hits[0]
            assert note_hit.locator == 'pptx:slide-2/notes' and 'Speaker notes' in note_hit.headings
            cell_hit = (await Search('48.5', (docs['clean.xlsx'].document_id,)).scan(library))[0]
            assert cell_hit.locator == 'xlsx:Summary!A1:C3' and cell_hit.cell.row == 1 and cell_hit.cell.column == 2
        pytest.importorskip('duckdb')
        from lumen.documents.publications import Publications

        with queue.store.transaction(write=True) as db:
            Publications.initialize(db)
        pubs = Publications(queue.store, job.profile)
        pptx_reviews = pubs.candidates(docs['deck.pptx'].document_id)
        assert any(r.candidate.headers == ('Segment', 'Revenue') for r in pptx_reviews)
        summary_review = next(r for r in pubs.candidates(docs['clean.xlsx'].document_id)
                              if r.candidate.headers == ('Region', 'Units', 'Revenue'))
        pub = pubs.publish(summary_review, 'Clean Summary', [('Region', 'text'), ('Units', 'integer'), ('Revenue', 'decimal')])
        assert pubs.read(pub).to_pydict()['units'] == [120, 85]
        assert pubs.lineage(pub.ref).rows[1][2].locator == 'xlsx:Summary!A1:C3'


@posix
async def test_upload_uses_contained_office_reader_and_rejects_cleanly(queue, monkeypatch):
    launcher = PodmanLauncher('a' * 64)
    parser = AsyncMock(side_effect=lambda data, operation, kind, *_: json.dumps(extract(data, kind)).encode())
    monkeypatch.setattr(PodmanLauncher, '_run', parser)
    uploads = UploadQueue(queue.store, launcher, UploadPolicy(), ())
    with queue.store.transaction(write=True) as db:
        uploads.initialize(db)
    bad_ext = _minimal_ooxml('docx', rels_override=(
        b'<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        b'<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        b'<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/externalLink" Target="https://evil.example/x" TargetMode="External"/>'
        b'</Relationships>'
    ))
    r_good, r_bad = uploads.submit(uuid4().hex, [('deck.pptx', make_pptx()), ('bad.docx', bad_ext)])
    assert r_good.job and r_bad.job
    while await uploads.process():
        pass
    assert any(call.args[1] == 'office' for call in parser.await_args_list)
    docs = queue.store.list()
    assert [d.title for d in docs] == ['deck.pptx']
    assert queue.store.resolve(docs[0].document_id).parser_profile == launcher.profile + ':office-v1:pptx'
    assert queue.progress(r_bad.job).state == 'failed'


@posix
def test_office_helper_skips_optional_numpy_and_pandas_imports():
    data = make_xlsx(include_merged=False, include_uncached_formula=False)
    driver = (
        'import runpy, sys\n'
        'class _Forbid:\n'
        '    def find_spec(self, name, path=None, target=None):\n'
        '        if name in ("numpy", "pandas") or name.startswith(("numpy.", "pandas.")):\n'
        '            raise SystemExit(99)\n'
        'sys.meta_path.insert(0, _Forbid())\n'
        'sys.argv = [sys.argv[1], "office", "xlsx", str(512 * 1024**2), "60"]\n'
        'runpy.run_path(sys.argv[0], run_name="__main__")\n'
    )
    proc = subprocess.run(
        [sys.executable, '-I', '-c', driver, office_extractor.__file__],
        input=data, capture_output=True, check=False, timeout=30,
    )
    assert proc.returncode == 0, proc.stderr.decode('utf-8', 'replace')
    payload = json.loads(proc.stdout.decode('utf-8'))
    assert 'sections' in payload, payload
    assert any(section[0] == 'xlsx:Summary!A1:C3' for section in payload['sections'])


def _rich_workbook(epoch=None) -> bytes:
    import datetime as dt

    from openpyxl import Workbook
    from openpyxl.cell.rich_text import CellRichText, TextBlock
    from openpyxl.cell.text import InlineFont

    wb = Workbook()
    if epoch:
        wb.epoch = epoch
    ws = wb.active
    ws.append(['name', 'date', 'elapsed', 'stamp', 'flag', 'ratio', 'big', 'custom', 'formula', 'escaped'])
    for i in range(1, 4):
        ws.append([f'r{i}', dt.date(2024, 1, i), dt.time(i, 30, 15), dt.datetime(2024, 2, i, 13, 45, 59, 600000),
                   i % 2 == 0, i / 7, 10**15 + i, i * 1.5, '=1/0', f'a_x005F_x000D_{i}'])
    for row in range(2, 5):
        ws.cell(row, 3).number_format = '[h]:mm:ss'
        ws.cell(row, 6).number_format = '0.00%'
        ws.cell(row, 8).number_format = 'yyyy-mm-dd hh:mm'
    for column, serial in zip('ABCDE', (0, 0.25, 59, 60, 61), strict=True):
        ws[f'{column}6'] = serial
        ws[f'{column}6'].number_format = 'd-mmm-yy' if serial >= 1 else 'h:mm'
    ws['A7'] = CellRichText([TextBlock(InlineFont(b=True), 'bold'), ' plain'])
    ws['B7'], ws['C7'] = 3, 1.75
    ws['B7'].number_format, ws['C7'].number_format = '"days"0', '[h]:mm'
    ws['D7'], ws['E7'] = 1e-7, 3e20
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


@pytest.mark.parametrize('epoch', [None, 'mac'])
def test_office_xlsx_values_match_openpyxl(epoch):
    import datetime as dt

    openpyxl = pytest.importorskip('openpyxl')
    from openpyxl.styles.numbers import (
        BUILTIN_FORMATS, is_date_format, is_timedelta_format,
    )

    assert office_extractor._BUILTIN_DATE_FORMATS == {i for i, f in BUILTIN_FORMATS.items() if is_date_format(f)}
    assert office_extractor._BUILTIN_TIMEDELTA_FORMATS == {i for i, f in BUILTIN_FORMATS.items() if is_timedelta_format(f)}
    data = _rich_workbook(dt.datetime(1904, 1, 1) if epoch else None)
    wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    expected = {
        (r, c): office_extractor._format_cell(value)
        for r, row in enumerate(wb.active.iter_rows(values_only=True), 1)
        for c, value in enumerate(row, 1) if office_extractor._format_cell(value).strip()
    }
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        sheets, date1904, shared, styles, _ = office_extractor._xlsx_workbook_info(zf)
        assert date1904 == bool(epoch)
        parsed = office_extractor._xlsx_parse_sheet(
            zf, sheets[0][2], office_extractor._xlsx_shared_strings(zf, shared, float('inf')),
            office_extractor._xlsx_date_styles(zf, styles),
            office_extractor._EPOCH_1904 if date1904 else office_extractor._EPOCH_1900, 0, float('inf'),
        )
    actual = {(r, c): text for r, cells in parsed[4] for c, text in cells.items() if text.strip()}
    assert actual == expected


def test_office_docx_styles_resolve_like_python_docx():
    docx = pytest.importorskip('docx')
    from docx.enum.style import WD_STYLE_TYPE

    document = docx.Document()
    document.add_heading('Title text', 0)
    document.add_heading('Heading one', 1)
    document.add_paragraph('Body')
    document.add_paragraph('Quoted', style='Quote')
    document.styles.add_style('Caption custom', WD_STYLE_TYPE.PARAGRAPH)
    document.add_paragraph('Custom', style='Caption custom')
    document.styles.add_style('Table look', WD_STYLE_TYPE.TABLE)
    document.add_paragraph('Unknown style')._p.get_or_add_pPr().get_or_add_pStyle().val = 'Missing'
    document.add_paragraph('Table style id')._p.get_or_add_pPr().get_or_add_pStyle().val = 'Tablelook'
    out = io.BytesIO()
    document.save(out)
    reread = docx.Document(io.BytesIO(out.getvalue()))
    with zipfile.ZipFile(io.BytesIO(out.getvalue())) as zf:
        styles, default = office_extractor._docx_paragraph_styles(zf, office_extractor._docx_paths(zf)[1])
    resolved = []
    for paragraph in reread.paragraphs:
        style_id = paragraph._p.style
        name = styles.get(style_id) if style_id else None
        resolved.append(default if name is None else name)
    assert resolved == [p.style.name for p in reread.paragraphs]


_DATE_KINDS = [
    (None, None), ('General', None), ('0.00', None), ('"[h]:mm"0', None), ('"[h]:mm"d', 'timedelta'),
    ('[h]:mm', 'timedelta'), ('[mm]:ss', 'timedelta'), ('h:mm', 'date'), ('yyyy-mm-dd', 'date'),
    ('[Red][h]:mm', 'timedelta'), ('"days"0', None), ('[$-409]mmm d', 'date'), ('0;[h]:mm', None), ('\\d0', None),
]


@pytest.mark.parametrize('code,expected', _DATE_KINDS)
def test_date_format_kinds(code, expected):
    assert office_extractor._date_kind(code) == expected


@pytest.mark.parametrize('code,expected', _DATE_KINDS)
def test_date_format_kinds_match_openpyxl(code, expected):
    pytest.importorskip('openpyxl')
    from openpyxl.styles.numbers import is_date_format, is_timedelta_format

    assert expected == (('timedelta' if is_timedelta_format(code) else 'date') if is_date_format(code) else None)
