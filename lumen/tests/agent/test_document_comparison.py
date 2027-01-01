"""Private comparisons through the same FlowDash tools used by chat."""

import asyncio
import json
import os

from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace

import pytest

from pydantic_ai.messages import ToolCallPart

# lumen.flowdash.access imports duckdb, which the minimal test-core environment omits.
pytest.importorskip("duckdb")

from lumen.agent import DocumentAgentSession
from lumen.agent.documents import (
    STALE, UNVERIFIED, DocumentAccess, DocumentTurn, compare_documents,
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
    _answer, _ask, _scope, scripted, text_page,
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
        with closing(DocumentAgentSession(model, library, allow_document_text=True)) as session:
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
    with closing(DocumentAgentSession(model, library, allow_document_text=True)) as session:
        result = await session.ask('Compare both reports.')
    assert result.output == UNVERIFIED and not result.citations
    assert len(calls) == 3


@pytest.mark.parametrize('question', ['Does B say the same?', 'Does B mention it?'])
async def test_cited_follow_up_can_still_list_and_search_other_reports(question):
    library = TextLibrary([('A', 'Guidance 4%'), ('B', 'Outlook 5%')])
    model, calls = scripted(
        ToolCallPart('search_documents', {'query': 'Guidance'}),
        lambda data: f'Guidance 4% {data["passages"][0]["marker"]}',
        ToolCallPart('list_documents', {}), ToolCallPart('search_documents', {'query': 'Outlook'}),
        lambda data: f'Outlook 5% {data["passages"][0]["marker"]}',
    )
    with closing(DocumentAgentSession(model, library, allow_document_text=True)) as session:
        first = await session.ask('What guidance does A give?')
        second = await session.ask(question)
    assert first.citations[0].title == 'A'
    assert {doc['title'] for doc in calls[3][0][-1].parts[-1].content['documents']} == {'A', 'B'}
    assert second.citations[0].title == 'B'


async def test_comparison_hint_includes_empty_rows_without_hiding_other_selected_reports():
    library = TextLibrary([('A', 'Guidance 4%'), ('B', 'ITS-09/b 10'), ('C', 'ITS-09/b 50')])
    a, b, c = [doc.document_id for doc in await library.list()]
    question = 'Add C to their comparison and show only "ITS-09/b".'
    model, calls = scripted(
        _compare([a, b], ['Guidance']),
        lambda data: json.dumps([_value(data['rows'][0]['cells'][0], '4%')]),
        _compare([a, b, c], ['ITS-09/b']),
        lambda data: json.dumps([_value(data['rows'][1]['cells'][0], '10'), _value(data['rows'][2]['cells'][0], '50')]),
    )
    with closing(DocumentAgentSession(model, library, allow_document_text=True)) as session:
        first = await session.ask('Compare A and B on Guidance.')
        second = await session.ask(question)
    assert 'Not found' in first.output
    assert len(calls) == 4
    prompt = calls[2][0][0].parts[-1].content
    assert prompt.endswith(question) and a in prompt and b in prompt and c not in prompt
    assert second.output.splitlines() == ['A · ITS-09/b: Not found', 'B · ITS-09/b: 10 [1]', 'C · ITS-09/b: 50 [2]']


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


@pytest.mark.parametrize(('question', 'exact', 'variant', 'row', 'value'), [
    ('Now only their ITS-09/b values.', 'ITS-09/b', 'its-09/b', 1, '30'),
    ('Now compare "its-09/b" instead.', 'its-09/b', 'ITS-09/b', 0, '12'),
])
async def test_follow_up_keeps_exact_topics_unless_explicitly_requoted(question, exact, variant, row, value):
    library = TextLibrary([('A', 'its-09/b 12'), ('B', 'ITS-09/b 30')])
    ids = [doc.document_id for doc in await library.list()]
    model, calls = scripted(
        _compare(ids, ['ITS-09/b']), '[]',
        _compare(ids, [variant]), _compare(ids, [exact]),
        lambda data: json.dumps([_value(data['rows'][row]['cells'][0], value)]),
    )
    with closing(DocumentAgentSession(model, library, allow_document_text=True)) as session:
        first = await session.ask('Compare "ITS-09/b".')
        second = await session.ask(question)
    assert 'B · ITS-09/b: No verified value' in first.output
    assert calls[3][0][-1].parts[-1].content['status'] == 'error'
    rows = calls[-1][0][-1].parts[-1].content['rows']
    assert 'passages' not in rows[1 - row]['cells'][0]
    assert second.output.splitlines()[row].endswith(f'{exact}: {value} [1]')


@pytest.mark.parametrize('tool', ['search_documents', 'read_passage'])
async def test_unreadable_report_allows_citations_from_other_reports(tool):
    async def listing():
        return [SimpleNamespace(document_id='a', title='A.pdf'), SimpleNamespace(document_id='b', title='B.pdf')]

    async def read(key, number):
        if key == 'b':
            raise DocumentError('changed', 'Reprocess this document with the installed parser before reading it.')
        return replace(text_page('Guidance 4%'), document_id=key)

    library = SimpleNamespace(list=listing, read=read)
    if tool == 'search_documents':
        steps = [ToolCallPart(tool, {'query': 'Guidance'})]
    else:
        steps = [ToolCallPart(tool, {'document_id': key, 'page': 1}) for key in ('b', 'a')]
    model, _ = scripted(*steps, lambda data: f'Guidance 4% {data["passages"][0]["marker"]}')
    with closing(DocumentAgentSession(model, library, allow_document_text=True)) as session:
        result = await session.ask('What guidance do they give?')
    assert not result.error
    assert result.output.startswith('Guidance 4% [1]')
    assert 'I could not finish reading the PDFs' in result.output
    assert [citation.document_id for citation in result.citations] == ['a']


async def test_pdf_version_change_mid_comparison_invalidates_the_turn():
    async def listing():
        return [SimpleNamespace(document_id='doc', title='Report.pdf')]

    async def read(key, number):
        return replace(text_page('Guidance 4%', number, 2), version=f'v{number}')

    library = SimpleNamespace(list=listing, read=read)
    model, _ = scripted(_compare(['doc'], ['Guidance']), 'NO_ANSWER')
    with closing(DocumentAgentSession(model, library, allow_document_text=True)) as session:
        result = await session.ask('Compare guidance.')
    assert result.error == STALE
    assert not result.output and not result.citations


async def test_charge_one_budget_and_do_not_issue_truncated_markers():
    library = TextLibrary([('Long', 'amount ' + 'x' * 240), ('Short', 'guidance 3')])
    ctx, turn = await _context(library)
    turn.requests, turn.spent = [(0, turn.window - 4 * 1200)], 500
    assert turn.limit == 1200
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
    assert 'Not indexed yet' in _answer(slot) and '45' in _answer(slot)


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
