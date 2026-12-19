"""Validate the model's references against exact spans the current run showed it."""

import re

from dataclasses import dataclass

from ..documents import Anchor, DocumentError, DocumentLibrary

_CLAIM = re.compile(r'([^\[\]]+?)\s*(\[\[[a-f0-9]{24}\]\])[.!?]?')
_NUMBER = re.compile(r'[+\u2212-]?(?:\d+(?:[.,]\d+)*|[.,]\d+)(?:[eE][+-]?\d+)?%?')
_QUOTE = re.compile(r'''"([^"]+)"|“([^”]+)”|(?<!\w)'(.+?)'(?!\w)|\u2018(.+?)\u2019|`([^`]+)`''')


@dataclass(frozen=True, slots=True)
class Citation(Anchor):
    """The verified filename and versioned PDF range of a numbered source."""

    title: str

    @classmethod
    def from_anchor(cls, anchor: Anchor, title: str):
        return cls(anchor.document_id, anchor.version, anchor.extraction_id, anchor.page,
                   anchor.start, anchor.end, anchor.quote, anchor.quads, title)

    async def verify(self, library: DocumentLibrary) -> bool:
        try:
            page = await library.read(self.document_id, self.page)
            anchor = page.resolve(self.quote, start=self.start)
        except (DocumentError, ValueError):
            return False
        # A narrower span must not turn a suffix of 128.4 into evidence for 28.4.
        for number in _NUMBER.finditer(page.text):
            if number.start() >= self.end:
                break
            if number.start() < self.start < number.end() or number.start() < self.end < number.end():
                return False
        return self == Citation.from_anchor(anchor, self.title)


def cited_answer(output: str, evidence: dict[str, Citation]) -> tuple[str, list[Citation]] | None:
    """One marked statement per line keeps each number and quotation tied to its source."""
    lines, citations = [], []
    for line in output.strip().splitlines():
        if not line.strip():
            continue
        match = _CLAIM.fullmatch(line.strip())
        if not match or (source := evidence.get(match[2])) is None:
            return None
        claim = match[1].strip()
        numbers = set(_NUMBER.findall(source.quote))
        if not claim or not numbers.issuperset(_NUMBER.findall(claim)):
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
