"""Validate the model's references against exact spans the current run showed it."""

import re

from collections.abc import Mapping
from dataclasses import dataclass, field

from markdown_it import MarkdownIt
from pydantic import (
    BaseModel, ConfigDict, Field, TypeAdapter, ValidationError,
)

from ..documents import Anchor, DocumentError, DocumentLibrary
from ..documents.models import Page, TableCell
from ..documents.retrieval import NUMBER, cuts_number, exact_extract
from ..documents.text import TextEvidence

_CLAIM = re.compile(r'([^\[\]]+?)\s*(\[\[[a-f0-9]{24}\]\])[.!?]?')
_ANY_MARKER = re.compile(r'\[\[[^\]]*\]\]')
_FORBIDDEN_MD_TOKENS = frozenset({'fence', 'code_block', 'link_open', 'image', 'html_inline', 'html_block'})
QUOTED = re.compile(r'''"([^"]+)"|“([^”]+)”|(?<!\w)'(.+?)'(?!\w)|\u2018(.+?)\u2019|`([^`]+)`''')
_NEWLINE_WS = re.compile(r'[ \t]*\r?\n[ \t]*')
_UNQUOTED_QUOTE = re.compile(r'''["“”\u2018`]|(?<!\w)'|'(?!\w)''')
_FIRST_REF = re.compile(r'\[1\](?=[.!?]?$)')
_MARKDOWN = MarkdownIt()


def _has_forbidden_markdown(tokens) -> bool:
    for token in tokens or ():
        if token.type in _FORBIDDEN_MD_TOKENS or _has_forbidden_markdown(token.children):
            return True
    return False


def cell_id(candidate_id: str | None, cell: TableCell) -> str:
    """Stable identifier for one extracted physical table cell."""
    return f"{candidate_id or 'table'}:r{cell.row + 1}:c{cell.column + 1}"


def evidence_cell_id(evidence: 'Evidence') -> str | None:
    """The stable cell ID of a table-cell citation or structural text evidence, or None."""
    cell = getattr(evidence, 'cell', None)
    if cell is None:
        return None
    return cell_id(getattr(evidence, 'candidate_id', None), cell)


@dataclass(frozen=True, slots=True)
class SqlSourceRef:
    """One contributing table/version behind a placed SQL node (never a made-up cell)."""

    ref: str
    table: str
    document_id: str | None = None
    title: str | None = None
    version: str | None = None
    candidate_id: str | None = None


@dataclass(frozen=True, slots=True)
class SqlProvenance:
    """Provenance for a computed SQL result placed by the agent."""

    node: str
    sql: str
    sources: tuple[SqlSourceRef, ...] = ()
    row_count: int = 0
    columns: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ReviewTarget:
    """An unapproved document table that requires human review in Data before SQL computation."""

    document_id: str
    title: str
    version: str
    candidate_id: str | None = None
    caption: str = ''
    can_review: bool = False


@dataclass(frozen=True, slots=True)
class Citation(Anchor):
    """The verified filename and versioned PDF range of a numbered source."""

    title: str

    @classmethod
    def from_anchor(cls, anchor: Anchor, title: str):
        return cls(anchor.document_id, anchor.version, anchor.extraction_id, anchor.page,
                   anchor.start, anchor.end, anchor.quote, anchor.quads, title, figure=anchor.figure,
                   cell=anchor.cell, candidate_id=anchor.candidate_id,
                   ocr_confidence=anchor.ocr_confidence)

    @property
    def cell_id(self) -> str | None:
        return cell_id(self.candidate_id, self.cell) if self.cell else None

    @property
    def source_method(self) -> str:
        """Human-readable provenance and uncertainty label for inspection UI."""
        if self.ocr_confidence is not None:
            return f'OCR · lowest word confidence {self.ocr_confidence:.0f}/100. Check the original.'
        if self.cell:
            return f'Table cell ({self.cell_id})'
        if self.figure:
            return 'Figure'
        return 'PDF text'

    def resolve_on(self, page: Page) -> 'Citation | None':
        """Re-resolve this citation against a live server page, refusing cut numbers or mismatches."""
        if not isinstance(page, Page):
            return None
        try:
            anchor = page.resolve(self.quote, start=self.start)
        except ValueError:
            return None
        if cuts_number(page, anchor):
            return None
        resolved = type(self).from_anchor(anchor, self.title)
        return resolved if resolved == self else None

    async def verify(self, library: DocumentLibrary) -> bool:
        try:
            page = await library.read(self.document_id, self.page)
        except DocumentError:
            return False
        return self.resolve_on(page) is not None


type Evidence = Citation | TextEvidence


class _Extract(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')
    cell: int
    marker: str
    value: str = Field(min_length=1, max_length=512)


_EXTRACTS = TypeAdapter(list[_Extract])
_STATUS = {
    'absent': 'Not found', 'not_indexed': 'Not indexed yet', 'failed': 'Read failed',
    'budget': 'Context limit', 'incomplete': 'Incomplete search', 'unverified': 'No verified value',
}


@dataclass(frozen=True, slots=True)
class ComparisonCell:
    text: str
    number: int | None = None


@dataclass
class Comparison:
    """The server owns the grid and the mapping from each cell to its issued markers."""

    documents: dict[str, str]
    topics: list[str]
    statuses: dict[int, str] = field(default_factory=dict)
    issued: dict[str, int] = field(default_factory=dict)
    rows: list[list[ComparisonCell]] = field(default_factory=list)

    def validate(self, output, evidence):
        try:
            extracts = _EXTRACTS.validate_json(output) if output.strip() != 'NO_ANSWER' else []
        except ValidationError:
            return None
        values = {}
        for item in extracts:
            if item.cell in values or self.issued.get(item.marker) != item.cell:
                return None
            source = evidence[item.marker]
            if not exact_extract(source.quote, item.value):
                return None
            values[item.cell] = item.value, source
        return values

    def render(self, values):
        lines, citations = [], []
        self.rows.clear()
        index = 0
        for title in self.documents.values():
            row = []
            self.rows.append(row)
            for topic in self.topics:
                index += 1
                if index in values:
                    value, source = values[index]
                    citations.append(source)
                    cell = ComparisonCell(value, len(citations))
                else:
                    cell = ComparisonCell(_STATUS[self.statuses[index]])
                row.append(cell)
                marker = f' [{cell.number}]' if cell.number else ''
                lines.append(f'{title} · {topic}: {cell.text}{marker}')
        return '\n'.join(lines), citations


def quoted_literals(prompt: str) -> set[str]:
    return {next(filter(None, match.groups())) for match in QUOTED.finditer(prompt)}


def cited_answer(output: str, evidence: dict[str, Evidence]) -> tuple[str, list[Evidence]] | None:
    """One marked statement per line keeps each number and quotation tied to its source."""
    # Stripping indentation first would turn a code sample into a claim. Links
    # and images cannot be claims either: _CLAIM permits only the marker brackets.
    if any(token.type in ('fence', 'code_block') for token in _MARKDOWN.parse(output)):
        return None
    lines, citations = [], []
    for line in output.splitlines():
        if not line.strip():
            continue
        match = _CLAIM.fullmatch(line.strip())
        if not match or (source := evidence.get(match[2])) is None:
            return None
        claim = match[1].strip()
        numbers = set(NUMBER.findall(source.quote))
        image = claim.endswith('!') and match.end(1) == match.start(2)
        if not claim or image or claim.endswith('\\') or not numbers.issuperset(NUMBER.findall(claim)):
            return None
        normalized = _NEWLINE_WS.sub(' ', source.quote)
        for quote in QUOTED.finditer(claim):
            phrase = next(filter(None, quote.groups()))
            haystack = source.quote if '\n' in phrase or '\r' in phrase else normalized
            start = haystack.find(phrase)
            if start < 0 or haystack.find(phrase, start + 1) >= 0:
                return None
        if _UNQUOTED_QUOTE.search(QUOTED.sub('', claim)):
            return None
        if source not in citations:
            citations.append(source)
        lines.append(line.strip().replace(match[2], f'[{citations.index(source) + 1}]'))
    return ('\n'.join(lines), citations) if lines else None


def cited_mixed_answer(
    output: str, evidence: Mapping[str, Evidence], sql_results: Mapping[str, SqlProvenance],
) -> tuple[str, list[Evidence], list[SqlProvenance]] | None:
    """Validate an answer combining quoted cell/passage lines and placed SQL results.

    Lines carrying an opaque ``[[24-hex]]`` marker are checked identically to
    ``cited_answer``. Lines without a marker are accepted only when at least
    one SQL result was placed in this run, and never contain raw markers,
    links, images or code blocks.
    """
    if not sql_results:
        result = cited_answer(output, dict(evidence))
        return None if result is None else (*result, [])
    if _has_forbidden_markdown(_MARKDOWN.parse(output)):
        return None
    lines, citations = [], []
    for raw in output.splitlines():
        line = raw.strip()
        if not line:
            continue
        if _ANY_MARKER.search(line):
            checked = cited_answer(line, dict(evidence))
            if checked is None:
                return None
            text, found = checked
            for source in found:
                if source not in citations:
                    citations.append(source)
            # Re-number the line's single citation index against the accumulated list.
            source = found[0]
            lines.append(_FIRST_REF.sub(f'[{citations.index(source) + 1}]', text))
        else:
            lines.append(line)
    if not lines:
        return None
    return '\n'.join(lines), citations, list(sql_results.values())
