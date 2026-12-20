"""Validate the model's references against exact spans the current run showed it."""

import re

from dataclasses import dataclass

from markdown_it import MarkdownIt

from ..documents import Anchor, DocumentError, DocumentLibrary
from ..documents.retrieval import NUMBER, cuts_number
from ..documents.text import TextEvidence

_CLAIM = re.compile(r'([^\[\]]+?)\s*(\[\[[a-f0-9]{24}\]\])[.!?]?')
_QUOTE = re.compile(r'''"([^"]+)"|“([^”]+)”|(?<!\w)'(.+?)'(?!\w)|\u2018(.+?)\u2019|`([^`]+)`''')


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

    async def verify(self, library: DocumentLibrary) -> bool:
        try:
            page = await library.read(self.document_id, self.page)
            anchor = page.resolve(self.quote, start=self.start)
        except (DocumentError, ValueError):
            return False
        return not cuts_number(page, anchor) and self == Citation.from_anchor(anchor, self.title)


type Evidence = Citation | TextEvidence


def cited_answer(output: str, evidence: dict[str, Evidence]) -> tuple[str, list[Evidence]] | None:
    """One marked statement per line keeps each number and quotation tied to its source."""
    # Stripping indentation first would turn a code sample into a claim. Links
    # and images cannot be claims either: _CLAIM permits only the marker brackets.
    if any(token.type in ('fence', 'code_block') for token in MarkdownIt().parse(output)):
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
        for quote in _QUOTE.finditer(claim):
            phrase = next(filter(None, quote.groups()))
            start = source.quote.find(phrase)
            if start < 0 or source.quote.find(phrase, start + 1) >= 0:
                return None
        if re.search(r'''["“”\u2018`]|(?<!\w)'|'(?!\w)''', _QUOTE.sub('', claim)):
            return None
        if source not in citations:
            citations.append(source)
        lines.append(line.strip().replace(match[2], f'[{citations.index(source) + 1}]'))
    return ('\n'.join(lines), citations) if lines else None
