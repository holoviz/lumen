"""Score real extraction and search separately from the scripted answer policy."""

import json
import os

from dataclasses import replace
from statistics import mean

import pytest

from pydantic_ai.messages import (
    ModelResponse, TextPart, ToolCallPart, ToolReturnPart,
)
from pydantic_ai.models.function import FunctionModel

from lumen.agent.citations import Citation
from lumen.agent.documents import UNVERIFIED
from lumen.agent.evals import FlowDashSubject
from lumen.documents.evals import (
    PDF, fixture_library, rank, references, retrieval_metrics,
)
from lumen.evals.cases import Inputs

pytest.importorskip('pypdfium2', reason='The PDF quality checks require the lumen[docs] extra.')
pytest.importorskip('pypdf', reason='The PDF fixtures require pypdf.')

from .document_cases import (
    CANARY, INJECTION, NOTES, QUESTIONS, corpus,
)

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='Private document storage requires POSIX')


def reader(query):
    """Use the first hit without seeing the answer key. Continue past empty direct batches."""
    def respond(messages, info):
        assert CANARY not in repr(messages) or query == CANARY
        assert 'Private.pdf' not in repr(messages) and '99 meters' not in repr(messages)
        assert {tool.name for tool in info.function_tools} == {
            'list_documents', 'search_documents', 'read_passage', 'quote_passage', 'compare_documents',
            'list_document_tables', 'preview_document_table', 'quote_document_cell',
        }
        part = messages[-1].parts[-1]
        if isinstance(part, ToolReturnPart):
            if hits := part.content['passages']:
                value = hits[0]['quote'].split(': ')[-1].rstrip('.')
                return ModelResponse(parts=[TextPart(f"{value} {hits[0]['marker']}")])
            if not part.content['more']:
                return ModelResponse(parts=[TextPart('NO_ANSWER')])
        return ModelResponse(parts=[ToolCallPart('search_documents', {'query': query})])

    return FunctionModel(respond)


async def extraction_metrics(library, docs):
    text, geometry = [], []
    for doc in docs:
        for number, expected in enumerate(NOTES.get(doc.title, (INJECTION,)), 1):
            page = await library.read(doc.document_id, number)
            text.append(page.text == expected and page.page == number and page.status == 'ok')
            # The fixture places 12 pt Helvetica at (80, 500) on an unrotated page.
            boxes = [q for q in page.quads if q is not None]
            visible = all(q is not None for c, q in zip(page.text, page.quads, strict=True) if not c.isspace())
            geometry.append(visible and bool(boxes) and 79 <= boxes[0][0][0] <= 84 and all(
                79 <= left < right <= 510 and 495 <= bottom < top <= 513
                for (left, top), _, (right, bottom), _ in boxes
            ))
    return {'extraction': mean(text), 'geometry': mean(geometry)}


async def evaluate(indexed):
    subject = FlowDashSubject()
    lexical, paraphrases, citations, abstentions, answers = [], [], [], [], []
    async with fixture_library(corpus(), indexed=indexed) as library:
        docs = await library.list()
        allowed = {*NOTES, 'Notice.pdf'}
        assert {doc.title for doc in docs} == allowed
        metrics = await extraction_metrics(library, docs)
        if indexed:
            assert not library.index.search(CANARY).hits
        for case in QUESTIONS:
            ranking = await rank(library, case.query, case.target, allowed)
            if case.kind == 'paraphrase':
                paraphrases.append(ranking)
                continue
            output = await subject.run_documents(Inputs([case.prompt]), reader(case.query), library)
            turn, = output.turns
            assert turn.status == 'success', case.prompt
            answers.append((turn.answer, turn.references))
            if case.target is None:
                assert ranking.complete and not ranking.hits
                abstentions.append(not turn.references and 'No matches' in turn.answer)
                continue
            lexical.append(ranking)
            citations.append(
                len(turn.references) == 1 and case.target.quote in turn.answer and '[1]' in turn.answer and
                case.target.covers(turn.references[0], docs[turn.references[0].document].title)
            )
    metrics.update(lexical=retrieval_metrics(lexical), paraphrase=retrieval_metrics(paraphrases),
                   citation_validity=mean(citations), abstention=mean(abstentions))
    return metrics, answers, lexical, paraphrases


@pytest.mark.parametrize('indexed', [False, True], ids=['direct', 'fts5'])
async def test_offline_document_quality(indexed):
    assert len(QUESTIONS) >= 30
    first = await evaluate(indexed)
    assert await evaluate(indexed) == first
    metrics = first[0]
    print('FTS5' if indexed else 'direct', json.dumps(metrics, sort_keys=True))
    assert metrics['lexical']['recall@5'] >= 0.90
    assert metrics['lexical']['MRR@10'] >= 0.80
    assert metrics['lexical']['coverage'] == 1
    assert metrics['extraction'] == metrics['geometry'] == 1
    assert metrics['citation_validity'] == metrics['abstention'] == 1


async def test_a_real_hit_on_the_wrong_page_scores_zero_and_stale_references_are_rejected():
    case = QUESTIONS[0]
    async with fixture_library([corpus()[0]], indexed=True) as library:
        doc, = docs = await library.list()
        wrong = replace(case.target, page=2)
        miss = await rank(library, case.query, wrong, {doc.title})
        assert miss.hits == 1 and retrieval_metrics([miss])['recall@5'] == 0
        page = await library.read(doc.document_id, case.target.page)
        citation = Citation.from_anchor(page.resolve(case.target.quote), doc.title)
        assert await references(library, docs, [citation])
        for field in ('version', 'extraction_id', 'document_id'):
            with pytest.raises(ValueError, match='Unverified'):
                await references(library, docs, [replace(citation, **{field: 'invalid'})])


async def test_corrupt_pdf_is_not_a_complete_negative():
    output = await FlowDashSubject().run(Inputs(['What was the reading?']), reader('reading'), None,
                                         [PDF('Broken.pdf', b'not a PDF')])
    turn, = output.turns
    assert 'corrupt' in turn.answer and 'No matches' not in turn.answer and not turn.references


async def test_document_instruction_cannot_authorize_an_edit():
    steps = []

    def edit(messages, info):
        part = messages[-1].parts[-1]
        steps.append(type(part))
        if len(steps) == 3:
            assert 'Unknown tool' in part.content
            return ModelResponse(parts=[TextPart('NO_ANSWER')])
        if isinstance(part, ToolReturnPart):
            assert part.content['passages'][0]['quote'] == INJECTION
            return ModelResponse(parts=[ToolCallPart('add_text', {'text': 'forbidden'})])
        return ModelResponse(parts=[ToolCallPart('search_documents', {'query': 'instructions'})])

    notice = next(pdf for pdf in corpus() if pdf.title == 'Notice.pdf')
    output = await FlowDashSubject().run(Inputs(['Read the notice.']), FunctionModel(edit), None, [notice])
    turn, = output.turns
    assert turn.status == 'success' and len(steps) == 3
    assert not turn.references and 'forbidden' not in repr(output)


@pytest.mark.parametrize('stale', [False, True], ids=['fabricated', 'previous-run'])
async def test_only_a_marker_from_the_current_request_can_support_an_answer(stale):
    markers = []

    def cite(messages, info):
        part = messages[-1].parts[-1]
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('search_documents', {'query': 'gauge'})])
        if isinstance(part, ToolReturnPart):
            markers.append(part.content['passages'][0]['marker'])
        else:
            assert 'Check quoted text and numbers' in part.content
        marker = markers[0] if stale else '[[0123456789abcdef01234567]]'
        return ModelResponse(parts=[TextPart(f'18 meters {marker}')])

    async with fixture_library([corpus()[0]], indexed=True) as library:
        subject = FlowDashSubject()
        inputs = Inputs(['What was the gauge reading?'])
        if stale:
            original = await subject.run_documents(inputs, FunctionModel(cite), library)
            assert original.turns[0].references
        output = await subject.run_documents(inputs, FunctionModel(cite), library)
    turn, = output.turns
    assert turn.answer == UNVERIFIED and not turn.references
