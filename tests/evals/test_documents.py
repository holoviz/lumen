"""Offline document turns. The model sees only the tools and evidence of the current run."""

import asyncio

from dataclasses import asdict

import pytest

from pydantic_ai.messages import (
    ModelResponse, TextPart, ToolCallPart, ToolReturnPart,
)
from pydantic_ai.models.function import FunctionModel
from pydantic_evals import Dataset

from lumen.agent import evals
from lumen.agent.evals import FlowDashSubject
from lumen.agent.headless import response_tokens
from lumen.data.catalog import DocumentChunk
from lumen.evals.cases import Expected, Inputs
from lumen.evals.pricing import Pricing
from lumen.evals.results import Output
from lumen.evals.runner import artifacts_path, evaluate
from lumen.evals.scoring import CheckResult

from .cases import DATASET, documents, source

cost = Pricing.cost


async def test_documents_change_the_answer_without_creating_pdf_evidence(tmp_path):
    inputs = Inputs(['When can I return it?'], fixture='documents')
    subject = FlowDashSubject(traces=tmp_path)
    results = []

    def reply(messages, info):
        part = messages[-1].parts[-1]
        if not isinstance(part, ToolReturnPart):
            return ModelResponse(parts=[ToolCallPart('search_documents', {'query': 'return'})])
        hit, = part.content['passages']
        assert hit['evidence'] == 'text_only' and 'page' not in hit
        return ModelResponse(parts=[TextPart(f"{hit['quote']} {hit['marker']}")])

    for chunks in (documents(inputs), [DocumentChunk('returns.md', 'Return within 7 days.', 1)]):
        output = await subject.run(inputs, FunctionModel(reply), source(inputs), chunks)
        assert output.artifacts is None
        turn, = output.turns
        assert turn.status == 'success' and turn.references[0].page is None
        assert turn.tool_calls[0].arguments == {} and 'marker' not in str(asdict(turn))
        results.append(turn.document_summary)
    assert '30 days' in results[0] and '7 days' in results[1]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('query, expected', [
    ('return', 'Return within 30 days. [1]'),
    ('refund', 'No matches found for the search terms in the text sections.'),
])
async def test_text_page_request_does_not_make_search_incomplete(query, expected):
    chunks = [DocumentChunk('returns.md', 'Return within 30 days.', 1)]
    document_id = None
    passages = []

    def reply(messages, info):
        nonlocal document_id
        part = messages[-1].parts[-1]
        if not isinstance(part, ToolReturnPart):
            return ModelResponse(parts=[ToolCallPart('list_documents', {})])
        if part.tool_name == 'list_documents':
            document_id = part.content['documents'][0]['document_id']
            return ModelResponse(parts=[ToolCallPart('search_documents', {'query': query})])
        if part.tool_name == 'search_documents':
            passages.extend(part.content['passages'])
            args = {'document_id': document_id, 'page': 1}
            return ModelResponse(parts=[ToolCallPart('read_passage', args)])
        assert part.tool_name == 'read_passage' and part.content['status'] == 'error'
        answer = f"{passages[0]['quote']} {passages[0]['marker']}" if passages else 'NO_ANSWER'
        return ModelResponse(parts=[TextPart(answer)])

    output = await FlowDashSubject().run(Inputs(['Returns?']), FunctionModel(reply), None, chunks)
    turn, = output.turns
    assert turn.answer == expected
    assert bool(turn.references) == bool(passages)


async def test_text_timeout_includes_completed_requests_from_both_turns(monkeypatch):
    subject = FlowDashSubject()
    answering = asyncio.Event()
    normalized, priced = [], []
    monkeypatch.setattr(evals, 'response_tokens', lambda r: normalized.append(r) or response_tokens(r))
    monkeypatch.setattr(Pricing, 'cost', lambda self, r: priced.append(r) or cost(self, r))

    async def reply(messages, info):
        part = messages[-1].parts[-1]
        if isinstance(part, ToolReturnPart):
            answering.set()
            await asyncio.Event().wait()
        if part.content == 'First':
            return ModelResponse(parts=[TextPart('NO_ANSWER')])
        return ModelResponse(parts=[ToolCallPart('list_documents', {})])

    inputs = Inputs(['First', 'Second'], fixture='documents')
    task = asyncio.create_task(subject.run(inputs, FunctionModel(reply), None, documents(inputs)))
    try:
        await asyncio.wait_for(answering.wait(), timeout=10)
        partial = subject.partial_usage()
        assert subject.partial_usage() == partial
        session = subject._session
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert partial.requests == 2
    assert subject.partial_usage() == partial
    assert subject._session is None
    assert not any(response.parts for response in session.model.responses)
    assert len(normalized) == len(priced) == 2


@pytest.mark.parametrize('abstain', [False, True])
async def test_local_document_cases_score_without_legacy_actors_or_raw_sidecars(tmp_path, monkeypatch, abstain):
    monkeypatch.setenv('LUMEN_AGENT_TRACES', str(tmp_path / 'traces'))
    cases = [case for case in DATASET.cases if case.inputs.fixture == 'documents']
    dataset = Dataset[Inputs, Output, Expected](name='documents', cases=cases, evaluators=[CheckResult()])

    def reply(messages, info):
        part = messages[-1].parts[-1]
        if isinstance(part, ToolReturnPart):
            if part.tool_name == 'list_documents':
                assert {d['title'] for d in part.content['documents']} == {'returns.md', 'shipping.md'}
                if abstain:
                    return ModelResponse(parts=[TextPart('NO_ANSWER')])
                return ModelResponse(parts=[ToolCallPart('search_documents', {'query': 'days'})])
            if len(part.content['passages']) == 2:
                topics = [f"{hit['title'].removesuffix('.md')} {hit['marker']}" for hit in part.content['passages']]
                return ModelResponse(parts=[TextPart('\n'.join(topics))])
            marker = part.content['passages'][0]['marker']
            return ModelResponse(parts=[TextPart(f'30 days {marker}')])
        if 'List' in part.content:
            return ModelResponse(parts=[ToolCallPart('list_documents', {})])
        return ModelResponse(parts=[ToolCallPart('search_documents', {'query': 'unused'})])

    model = FunctionModel(reply)
    path = tmp_path / 'report.json'
    report = await evaluate(model, dataset, source, path, subject=FlowDashSubject(model=model), documents_factory=documents)
    assert not report.failures and len(report.cases) == 2
    failed = [case.name for case in report.cases if not all(check.value for check in case.assertions.values())]
    assert failed == (['document_list'] if abstain else [])
    assert not artifacts_path(path).exists() and not (tmp_path / 'traces').exists()
    saved = path.read_text(encoding='utf-8')
    assert 'unused items' not in saved and 'shipping.md' not in saved and 'marker' not in saved


async def test_absent_documents_keep_the_same_dashboard_request():
    requests = []

    def reply(messages, info):
        requests.append((messages[0].instructions, messages[0].parts[-1].content, [t.name for t in info.function_tools]))
        return ModelResponse(parts=[TextPart('Ready.')])

    inputs = Inputs(['What can I do?'])
    subject = FlowDashSubject()
    for fixtures in ({}, {'documents': None}, {'documents': []}):
        output = await subject.run(inputs, FunctionModel(reply), source(inputs), **fixtures)
        assert output.artifacts[0].messages and output.turns[0].answer == 'Ready.'
    assert requests[0] == requests[1] == requests[2]
    assert 'list_tables' in requests[0][2] and 'search_documents' not in requests[0][2]


async def test_document_fixtures_never_use_the_live_model_or_seed_sql():
    inputs = Inputs(['Question'], fixture='documents')
    with pytest.raises(ValueError, match='offline'):
        await FlowDashSubject().run(inputs, 'openai:live', None, documents(inputs))
    inputs.query = 'SELECT 1'
    with pytest.raises(ValueError, match='SQL'):
        await FlowDashSubject().run(inputs, FunctionModel(lambda *_: None), None, documents(inputs))


async def test_document_requests_are_normalized_once(monkeypatch):
    from lumen.agent import evals as agent_evals, headless

    calls = []
    original = agent_evals.response_tokens
    monkeypatch.setattr(agent_evals, 'response_tokens', lambda response, cost=None: calls.append(response) or original(response, cost))
    monkeypatch.setattr(headless, '_response_usage', lambda *args: pytest.fail('Evals price requests by their own policy'))

    def reply(messages, info):
        if isinstance(messages[-1].parts[-1], ToolReturnPart):
            return ModelResponse(parts=[TextPart('NO_ANSWER')])
        return ModelResponse(parts=[ToolCallPart('list_documents', {})])

    subject = FlowDashSubject()
    inputs = Inputs(['First', 'Second'], fixture='documents')
    output = await subject.run(inputs, FunctionModel(reply), None, documents(inputs))
    assert [turn.usage.requests for turn in output.turns] == [2, 2]
    assert output.usage.requests == len(calls) == 4
    assert subject.partial_usage() == output.usage and len(calls) == 4
