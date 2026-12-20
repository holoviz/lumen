"""Offline document turns. The model sees only the tools and evidence of the current run."""

from dataclasses import asdict

import pytest

from pydantic_ai.messages import (
    ModelResponse, TextPart, ToolCallPart, ToolReturnPart,
)
from pydantic_ai.models.function import FunctionModel
from pydantic_evals import Dataset

from lumen.agent.evals import FlowDashSubject
from lumen.ai.evals.harness import (
    CheckResult, Expected, Inputs, Output, artifacts_path, evaluate,
)
from lumen.data.catalog import DocumentChunk

from .cases import DATASET, documents, source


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


async def test_local_document_cases_score_without_legacy_actors_or_raw_sidecars(tmp_path, monkeypatch):
    monkeypatch.setenv('LUMEN_AGENT_TRACES', str(tmp_path / 'traces'))
    cases = [case for case in DATASET.cases if case.inputs.fixture == 'documents']
    dataset = Dataset[Inputs, Output, Expected](name='documents', cases=cases, evaluators=[CheckResult()])

    def reply(messages, info):
        part = messages[-1].parts[-1]
        if isinstance(part, ToolReturnPart):
            if part.tool_name == 'list_documents':
                assert {d['title'] for d in part.content['documents']} == {'returns.md', 'shipping.md'}
                return ModelResponse(parts=[TextPart('NO_ANSWER')])
            marker = part.content['passages'][0]['marker']
            return ModelResponse(parts=[TextPart(f'30 days {marker}')])
        if 'List' in part.content:
            return ModelResponse(parts=[ToolCallPart('list_documents', {})])
        return ModelResponse(parts=[ToolCallPart('search_documents', {'query': 'unused'})])

    model = FunctionModel(reply)
    path = tmp_path / 'report.json'
    report = await evaluate(model, dataset, source, path, subject=FlowDashSubject(model=model), documents_factory=documents)
    assert not report.failures and len(report.cases) == 2
    assert all(check.value for case in report.cases for check in case.assertions.values())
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
