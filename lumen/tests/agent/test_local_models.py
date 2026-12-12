import pytest

pytest.importorskip("duckdb")

from lumen.agent.evals import build_model, split_model
from lumen.agent.local import (
    OLLAMA_ENDPOINT, loaded_context, ollama_endpoint, resolve_model,
)

try:
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.ollama import OllamaProvider
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False

needs_ollama = pytest.mark.skipif(not OLLAMA_AVAILABLE, reason="pydantic-ai's openai support is not installed")


@pytest.fixture(autouse=True)
def ollama_context(monkeypatch):
    """Sets the context the mock Ollama server says its model was loaded with."""
    from lumen.agent import local

    monkeypatch.setattr(local, "CONTEXTS", {})
    loaded = {"context": None, "asked": 0}

    async def loaded_context(base_url, name):
        loaded["asked"] += 1
        return loaded["context"]

    monkeypatch.setattr(local, "loaded_context", loaded_context)
    return loaded


@pytest.mark.parametrize("model, expected", [
    ("ollama:gpt-oss:20b", ("ollama", "gpt-oss:20b")),
    ("ollama:qwen3.6:35b-a3b", ("ollama", "qwen3.6:35b-a3b")),
    ("openrouter:openai/gpt-6-luna", ("openrouter", "openai/gpt-6-luna")),
    ("openai:gpt-6-luna", ("openai", "gpt-6-luna")),
    ("openai/gpt-6-luna", ("openrouter", "openai/gpt-6-luna")),
    ("~typesafe/jev:latest", ("openrouter", "~typesafe/jev:latest")),
])
def test_a_model_id_names_its_provider_or_defaults_to_openrouter(model, expected):
    assert split_model(model) == expected


def test_a_model_without_a_provider_prefix_keeps_the_given_provider():
    assert split_model("gpt-6-luna", "openai") == ("openai", "gpt-6-luna")


@pytest.mark.parametrize("base, expected", [
    (None, OLLAMA_ENDPOINT),
    ("http://gpu-box:11434", "http://gpu-box:11434/v1"),
    ("http://gpu-box:11434/", "http://gpu-box:11434/v1"),
    ("http://gpu-box:11434/v1", "http://gpu-box:11434/v1"),
])
def test_the_ollama_endpoint_is_its_openai_compatible_url(base, expected, monkeypatch):
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    assert ollama_endpoint(base) == expected


def test_the_ollama_endpoint_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://other:11434")
    assert ollama_endpoint() == "http://other:11434/v1"


@needs_ollama
def test_an_ollama_model_is_a_chat_model_on_the_local_server(monkeypatch):
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    model = build_model("gpt-oss:20b", provider="ollama")

    assert isinstance(model, OpenAIChatModel)
    assert model.system == "ollama"
    assert model.model_name == "gpt-oss:20b"
    assert model.base_url.rstrip("/") == OLLAMA_ENDPOINT


def test_the_scenario_runner_needs_no_openrouter_key_for_an_ollama_model(monkeypatch, tmp_path):
    from lumen.agent.scenarios import __main__ as runner

    built = []
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr("lumen.agent.evals.build_model", lambda model, **kw: built.append((model, kw)) or object())

    async def run_scenario(scenario, model, trace=None):
        raise RuntimeError("stop")

    monkeypatch.setattr(runner, "run_scenario", run_scenario)
    args = runner.argparse.Namespace(scenario=["kpi_quakes_row"], cassettes=str(tmp_path), live=True,
                                     env_file=None, model="ollama:gpt-oss:20b", record=False)
    with pytest.raises(RuntimeError, match="stop"):
        runner.asyncio.run(runner.run(args))
    assert built == [("gpt-oss:20b", {"provider": "ollama", "api_key": None})]


@needs_ollama
def test_an_ollama_id_resolves_to_the_local_server_without_its_environment_variable(monkeypatch):
    from lumen.agent import create_agent

    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    agent = create_agent("ollama:gpt-oss:20b", dashboard_tools="layout")

    assert agent.model.system == "ollama"
    assert agent.model.model_name == "gpt-oss:20b"
    assert agent.model.base_url.rstrip("/") == OLLAMA_ENDPOINT


def test_other_model_ids_and_objects_are_left_to_pydantic_ai():
    model = object()
    assert resolve_model(model) is model
    assert resolve_model("openai:gpt-6-luna") == "openai:gpt-6-luna"
    assert resolve_model(None) is None


def ollama(name):
    """A model answering "ok" through a mock transport to an Ollama chat endpoint, and the bodies it was sent."""
    import json

    import httpx

    from openai import AsyncOpenAI

    bodies = []

    def respond(request):
        body = json.loads(request.content)
        bodies.append(body)
        chunk = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": name,
                 "choices": [{"index": 0, "finish_reason": "stop", "delta": {"role": "assistant", "content": "ok"}}],
                 "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}}
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")

    client = AsyncOpenAI(api_key="x", base_url="http://ollama.test/v1", max_retries=0,
                         http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)))
    return OpenAIChatModel(name, provider=OllamaProvider(openai_client=client)), bodies


@needs_ollama
@pytest.mark.parametrize("name", ["qwen3.6:35b-a3b", "gpt-oss:20b", "devstral-small-2:24b"])
async def test_requests_to_an_ollama_model_turn_reasoning_off(name):
    from lumen.agent.headless import AgentSession
    from lumen.sources.duckdb import DuckDBSource

    model, bodies = ollama(name)
    session = AgentSession(DuckDBSource(uri=":memory:", tables={"t": "SELECT 1 AS a"}), model)
    try:
        await session.ask("Hi")
    finally:
        session.close()

    assert bodies[0]["reasoning_effort"] == "none"
    assert bodies[0]["max_tokens"] == 1000


PARSE_ERROR = {"error": {"message": "error parsing tool call: raw='{\"table\":\"t\"', err=unexpected end of JSON input",
                         "type": "api_error", "param": None, "code": None}}


def refusing_ollama(refusals, status=200):
    """
    A model on a mock Ollama endpoint that refuses its first ``refusals``
    requests with Ollama's tool call parse error, in the stream or as an
    HTTP ``status``, then answers "ok".
    """
    import json

    import httpx

    from openai import AsyncOpenAI

    bodies = []

    def respond(request):
        bodies.append(json.loads(request.content))
        if len(bodies) <= refusals:
            if status != 200:
                return httpx.Response(status, json=PARSE_ERROR)
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  content=f"data: {json.dumps(PARSE_ERROR)}\n\n")
        chunk = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "gpt-oss:20b",
                 "choices": [{"index": 0, "finish_reason": "stop", "delta": {"role": "assistant", "content": "ok"}}],
                 "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")

    client = AsyncOpenAI(api_key="x", base_url="http://ollama.test/v1", max_retries=0,
                         http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)))
    return OpenAIChatModel("gpt-oss:20b", provider=OllamaProvider(openai_client=client)), bodies


async def ask_once(model):
    from lumen.agent.headless import AgentSession
    from lumen.sources.duckdb import DuckDBSource

    session = AgentSession(DuckDBSource(uri=":memory:", tables={"t": "SELECT 1 AS a"}), model)
    try:
        return await session.ask("Hi")
    finally:
        session.close()


@needs_ollama
@pytest.mark.parametrize("status", [200, 500])
async def test_a_tool_call_ollama_cannot_parse_is_sent_back_to_the_model(status):
    model, bodies = refusing_ollama(1, status)
    result = await ask_once(model)

    assert result.error is None and result.output == "ok"
    feedback = bodies[1]["messages"][-1]["content"]
    assert "not valid JSON (unexpected end of JSON input)" in feedback
    assert '{"table":"t"' in feedback


@needs_ollama
async def test_a_model_that_keeps_sending_malformed_tool_calls_still_ends_its_run():
    model, bodies = refusing_ollama(100)
    result = await ask_once(model)

    assert result.error is not None
    assert len(bodies) < 10


def test_other_model_errors_are_not_retried():
    import asyncio

    from pydantic_ai.exceptions import ModelAPIError

    from lumen.agent.local import MalformedToolCall

    error = ModelAPIError("gpt-oss:20b", "model requires more system memory")
    with pytest.raises(ModelAPIError):
        asyncio.run(MalformedToolCall().on_model_request_error(None, request_context=None, error=error))


@needs_ollama
async def test_a_run_on_an_ollama_model_with_too_small_a_context_ends_with_how_to_raise_it(ollama_context):
    ollama_context["context"] = 4096
    model, _ = ollama("qwen3.6:35b-a3b")
    result = await ask_once(model)

    assert "context of 4,096 tokens" in result.error
    assert "OLLAMA_CONTEXT_LENGTH=16384" in result.error


@needs_ollama
async def test_a_large_enough_context_is_read_from_the_server_once(ollama_context):
    ollama_context["context"] = 32768
    model, _ = ollama("qwen3.6:35b-a3b")

    assert (await ask_once(model)).output == "ok"
    assert (await ask_once(model)).output == "ok"
    assert ollama_context["asked"] == 1


@needs_ollama
async def test_a_server_that_does_not_report_its_context_is_not_refused(ollama_context):
    model, _ = ollama("qwen3.6:35b-a3b")

    assert (await ask_once(model)).output == "ok"


@pytest.mark.parametrize("name, loaded, expected", [
    ("gpt-oss:20b", [{"name": "gpt-oss:20b", "context_length": 32768}], 32768),
    ("gpt-oss", [{"name": "gpt-oss:latest", "context_length": 8192}], 8192),
    ("gpt-oss:20b", [{"name": "qwen3.6:35b-a3b", "context_length": 32768}], None),
    ("gpt-oss:20b", [], None),
])
async def test_the_loaded_context_is_that_of_the_named_model(name, loaded, expected, monkeypatch):
    import httpx

    urls = []

    def respond(request):
        urls.append(str(request.url))
        return httpx.Response(200, json={"models": loaded})

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(respond), **kw))

    assert await loaded_context("http://gpu-box:11434/v1/", name) == expected
    assert urls == ["http://gpu-box:11434/api/ps"]
