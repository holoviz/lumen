"""Private comparisons through the same FlowDash tools used by chat."""

import asyncio
import json
import os

from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace

import pytest

from pydantic_ai.messages import ToolCallPart

from lumen.agent import AgentSession
from lumen.agent.documents import (
    UNVERIFIED, DocumentAccess, DocumentTurn, compare_documents,
)
from lumen.agent.history import referenced_documents
from lumen.documents import DocumentError
from lumen.documents.evals import PDF, fixture_library
from lumen.documents.policy import Policy
from lumen.documents.retrieval import comparison_hits
from lumen.documents.text import TextLibrary
from lumen.flowdash.home import COLLECTION_PREFIX
from lumen.tests.agent import test_documents
from lumen.tests.agent.test_documents import (
    _ask, _scope, scripted, text_page,
)
from lumen.tests.documents.test_index import publish
from lumen.tests.documents.test_pdf import line, make_pdf
from lumen.tests.flowdash.test_documents import publish as unindexed

hosted = test_documents.hosted
hosted_project = test_documents.hosted_project

posix = pytest.mark.skipif(os.name != 'posix', reason='Local document storage requires POSIX')


def _compare(ids, topics):
    return ToolCallPart('compare_documents', {'document_ids': ids, 'topics': topics})


def _value(cell, text):
    return {'cell': cell['cell'], 'value': text, 'marker': cell['passages'][0]['marker']}


@posix
@pytest.mark.parametrize('indexed', [True, False])
async def test_reports_keep_separate_rankings_and_exact_evidence(indexed):
    reports = [
        PDF('Q1.pdf', make_pdf(*[line('Guidance 8%') for _ in range(10)], line('Capex 12'))),
        PDF('Q2.pdf', make_pdf(line('Guidance 10%'), line('Capex 14'))),
        PDF('Q3.pdf', make_pdf(line('Guidance 11%'))),
        PDF('Private.pdf', make_pdf(line('Denied 99%')), allowed=False),
    ]

    def compare(listing):
        titles = {doc['title']: doc['document_id'] for doc in listing['documents']}
        return _compare([titles[f'Q{i}.pdf'] for i in range(1, 4)], ['Guidance', 'Capex'])

    def answer(data):
        first, second, third = [row['cells'] for row in data['rows']]
        return json.dumps([
            _value(first[0], '8%'), _value(first[1], '12'), _value(second[0], '10%'),
            _value(second[1], '14'), _value(third[0], '11%'),
        ])

    model, calls = scripted(ToolCallPart('list_documents', {}), compare, answer)
    async with fixture_library(reports, indexed=indexed) as library:
        with closing(AgentSession(None, model, documents=library, allow_document_text=True)) as session:
            turn = await session.ask('Compare Guidance and Capex across the three reports.')
        assert not turn.error
        assert [c.title for c in turn.citations] == ['Q1.pdf', 'Q1.pdf', 'Q2.pdf', 'Q2.pdf', 'Q3.pdf']
        assert turn.citations[1].page == 11
        assert all([await c.verify(library) for c in turn.citations])
    assert turn.output.splitlines() == [
        'Q1.pdf · Guidance: 8% [1]', 'Q1.pdf · Capex: 12 [2]',
        'Q2.pdf · Guidance: 10% [3]', 'Q2.pdf · Capex: 14 [4]',
        'Q3.pdf · Guidance: 11% [5]', 'Q3.pdf · Capex: Not found',
    ]
    assert 'Private.pdf' not in repr(calls) and 'Denied' not in repr(calls)
    assert 'Guidance' not in repr((turn.messages, turn.responses, turn.tool_results))


@pytest.mark.parametrize('bad', ['other_report', 'other_topic', 'invented', 'split_number', 'duplicate', 'prose'])
async def test_only_the_cells_own_marker_and_exact_value_are_accepted(bad):
    library = TextLibrary([('A', 'Guidance -28.4%, sales flat'), ('B', 'Guidance -28.4%, sales up')])
    ids = [doc.document_id for doc in await library.list()]
    invalid = []

    def forge(data):
        first, second = [row['cells'] for row in data['rows']]
        extract = _value(first[0], '-28.4%')
        if bad == 'other_report':
            extract['marker'] = second[0]['passages'][0]['marker']
        elif bad == 'other_topic':
            extract['marker'] = first[1]['passages'][0]['marker']
        elif bad == 'invented':
            extract['value'] = 'Increased'
        elif bad == 'split_number':
            extract['value'] = '28.4'
        invalid.append('Up ' + extract['marker'] if bad == 'prose' else json.dumps([extract] * (2 if bad == 'duplicate' else 1)))
        return invalid[0]

    model, calls = scripted(_compare(ids, ['Guidance', 'sales']), forge, lambda _: invalid[0])
    with closing(AgentSession(None, model, documents=library, allow_document_text=True)) as session:
        result = await session.ask('Compare both reports.')
    assert result.output == UNVERIFIED and not result.citations
    assert len(calls) == 3


async def test_follow_up_reuses_only_authorized_scope_including_empty_rows():
    library = TextLibrary([('A', 'Guidance 4%'), ('B', 'ITS-09/b 10'), ('C', 'Hidden 50%')])
    a, b, c = [doc.document_id for doc in await library.list()]
    question = 'For them, compare "ITS-09/b".'
    model, calls = scripted(
        _compare([a, b], ['Guidance']),
        lambda data: json.dumps([_value(data['rows'][0]['cells'][0], '4%')]),
        _compare([a, b, c], ['ITS-09/b']), _compare([b], ['ITS-09/b']),
        lambda data: json.dumps([_value(data['rows'][0]['cells'][0], '10')]),
    )
    with closing(AgentSession(None, model, documents=library, allow_document_text=True)) as session:
        first = await session.ask('Compare A and B on Guidance.')
        second = await session.ask(question)
    assert 'Not found' in first.output
    assert len(calls) == 5
    prompt = calls[2][0][0].parts[-1].content
    assert prompt.endswith(question) and a in prompt and b in prompt and c not in prompt
    assert 'Hidden' not in repr(calls)
    assert calls[3][0][-1].parts[-1].content == {'status': 'error', 'reason': 'unavailable'}
    assert second.output == 'B · ITS-09/b: 10 [1]'


@pytest.mark.parametrize(('question', 'ids'), [
    ('Compare their guidance', ('a', 'b')), ('Only the latter', ('b',)), ('Now the former', ('a',)),
    ('Look up "their" and `it` and “them”', ()), ('Find “the latter” in both', ('a', 'b')),
])
def test_quoted_words_are_not_references(question, ids):
    assert referenced_documents(question, {'a': 'A', 'b': 'B'}) == ids


async def _context(library):
    model, _ = scripted()
    turn = DocumentTurn(DocumentAccess(library, model, True), model, 'Compare')
    await turn.listing()
    return SimpleNamespace(deps=SimpleNamespace(document_turn=turn), run_id=turn.run_id, model=model), turn


@pytest.mark.parametrize(('n_docs', 'topics'), [(9, ['a']), (0, ['a']), (1, []), (1, [' ']), (1, list('abcdefghi'))])
async def test_bound_the_batch_before_reading(n_docs, topics):
    library = TextLibrary([(str(i), 'a') for i in range(n_docs)])
    ctx, turn = await _context(library)
    assert (await compare_documents(ctx, list(turn.titles), topics))['status'] == 'error'
    assert not turn.evidence and not turn.comparison


async def test_quoted_identifier_does_not_match_case_variants():
    library = TextLibrary([('A', 'its-09/b 12'), ('B', 'ITS-09/b 30')])
    ctx, turn = await _context(library)
    turn.prompt = 'Compare "ITS-09/b"'
    assert (await compare_documents(ctx, list(turn.titles), ['its-09/b']))['status'] == 'error'
    result = await compare_documents(ctx, list(turn.titles), ['ITS-09/b'])
    assert 'its-09/b 12' not in repr(result)
    assert 'ITS-09/b 30' in repr(result)


async def test_charge_one_budget_and_do_not_issue_truncated_markers():
    library = TextLibrary([('Long', 'amount ' + 'x' * 240), ('Short', 'guidance 3')])
    ctx, turn = await _context(library)
    turn.limit, turn.spent = 1200, 500
    result = await compare_documents(ctx, list(turn.titles), ['amount', 'guidance'])
    assert turn.spent == 500 + len(json.dumps(result).encode()) <= turn.limit
    first, second = [row['cells'][i] for i, row in enumerate(result['rows'])]
    assert first['status'] == 'budget' and 'passages' not in first
    assert set(turn.evidence) == {second['passages'][0]['marker']}
    assert 'Context limit' in await turn.answer('[]')


@pytest.mark.parametrize('cancel', [True, False])
async def test_one_deadline_and_four_readers_with_no_orphan_tasks(cancel):
    active = set()
    full = asyncio.Event()

    async def read(key, number):
        active.add(key)
        if len(active) == 4:
            full.set()
        assert len(active) <= 4
        try:
            await asyncio.Future()
        finally:
            active.remove(key)

    task = asyncio.create_task(comparison_hits(
        SimpleNamespace(read=read), list('abcdefgh'), ['guidance'], timeout=30 if cancel else 0.1,
    ))
    await full.wait()
    if cancel:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        results, _ = await task
        assert all(cell.status == 'incomplete' for cells in results.values() for cell in cells)
    assert not active


async def test_read_failure_is_not_absence():
    async def read(key, number):
        if key == 'a':
            raise DocumentError('corrupt', 'Unreadable PDF')
        return replace(text_page('Other topic'), document_id=key)

    results, _ = await comparison_hits(SimpleNamespace(read=read), ['a', 'b'], ['guidance'])
    assert results['a'][0].status == 'failed' and results['b'][0].status == 'absent'


@posix
async def test_unindexed_report_and_denied_report(hosted):
    waiting = unindexed(hosted.service, hosted.key, 'Waiting.pdf')
    host = hosted.open('bob')
    _scope(host, COLLECTION_PREFIX + hosted.key)
    hosted.steps.extend([
        ('compare_documents', {'document_ids': [hosted.first, hosted.second], 'topics': ['revenue']}),
        ('compare_documents', {'document_ids': [hosted.first, waiting], 'topics': ['revenue']}),
        lambda data: json.dumps([_value(data['rows'][0]['cells'][0], '45')]),
    ])
    slot = await _ask(host)
    assert hosted.calls[1][0][-1].parts[-1].content == {'status': 'error', 'reason': 'unavailable'}
    assert 'OTHER' not in repr(hosted.calls)
    assert 'Not indexed yet' in slot[2].object and '45' in slot[2].object


@posix
@pytest.mark.parametrize('before_display', [True, False])
async def test_revocation_removes_comparison_before_display_or_reuse(hosted, before_display):
    other = publish(hosted.index, hosted.key, 'Revenue 30', 'new').document_id
    host = hosted.open('bob')
    _scope(host, COLLECTION_PREFIX + hosted.key)

    def revoke():
        hosted.owner.set_policy(hosted.key, Policy(assistant=True), document_id=hosted.first)

    def answer(data):
        if before_display:
            revoke()
        return json.dumps([_value(data['rows'][0]['cells'][0], '45')])

    hosted.steps.extend([
        ('compare_documents', {'document_ids': [hosted.first, other], 'topics': ['revenue']}), answer,
    ])
    slot = await _ask(host)
    if before_display:
        assert not slot.visible and not host.document_chat.previous
    else:
        assert slot.visible and host.document_chat.previous
        revoke()
    hosted.steps.append('NO_ANSWER')
    await _ask(host, 'And their guidance?')
    assert len(hosted.calls) == 3
    assert 'CANARY' not in repr(hosted.calls[-1])
    assert hosted.first not in repr(hosted.calls[-1])
