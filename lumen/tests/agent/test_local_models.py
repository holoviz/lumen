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
    ("ollama:", ("openrouter", "ollama:")),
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
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    assert ollama_endpoint(base) == expected


@pytest.mark.parametrize("host, expected", [
    ("gpu-box", "http://gpu-box:11434/v1"),
    ("gpu-box:8080", "http://gpu-box:8080/v1"),
    ("https://gpu-box", "https://gpu-box:11434/v1"),
])
def test_the_ollama_endpoint_falls_back_to_ollama_host(host, expected, monkeypatch):
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.setenv("OLLAMA_HOST", host)
    assert ollama_endpoint() == expected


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


def parse_error(raw):
    return {"error": {"message": f"error parsing tool call: raw='{raw}', err=unexpected end of JSON input",
                      "type": "api_error", "param": None, "code": None}}


def malformed_ollama(raws, status=200):
    """
    A model on a mock Ollama endpoint, behind ``OllamaTransport``, that
    answers its first requests with Ollama's error for a tool call it could
    not parse, one for each of ``raws``: after some reasoning in the stream,
    or as an HTTP ``status``. Then it answers "ok".
    """
    import json

    from openai import AsyncOpenAI

    from lumen.agent.local import OllamaTransport, httpx

    bodies = []

    def event(data):
        return f"data: {json.dumps(data)}\n\n"

    def chunk(delta, finish=None):
        return {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "gpt-oss:20b",
                "choices": [{"index": 0, "finish_reason": finish, "delta": {"role": "assistant", **delta}}]}

    def respond(request):
        bodies.append(json.loads(request.content))
        if len(bodies) <= len(raws):
            error = parse_error(raws[len(bodies) - 1])
            if status != 200:
                return httpx.Response(status, json=error)
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  content=event(chunk({"content": "", "reasoning": "Call it."})) + event(error))
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              content=event(chunk({"content": "ok"}, "stop")) + "data: [DONE]\n\n")

    client = AsyncOpenAI(api_key="x", base_url="http://ollama.test/v1", max_retries=0,
                         http_client=httpx.AsyncClient(transport=OllamaTransport(httpx.MockTransport(respond))))
    return OpenAIChatModel("gpt-oss:20b", provider=OllamaProvider(openai_client=client)), bodies


async def ask_once(model):
    from lumen.agent.headless import AgentSession
    from lumen.sources.duckdb import DuckDBSource

    session = AgentSession(DuckDBSource(uri=":memory:", tables={"t": "SELECT 1 AS a"}), model)
    try:
        return await session.ask("Hi")
    finally:
        session.close()


def retried_call(body):
    """The tool call the model is shown it made, and what it is told, in request ``body``."""
    call, result = body["messages"][-2:]
    return call["tool_calls"][0]["function"], result["content"]


@needs_ollama
@pytest.mark.parametrize("status", [200, 500])
async def test_a_tool_call_ollama_cannot_parse_goes_back_to_the_model(status):
    model, bodies = malformed_ollama(['{"table":"t","columns":null'], status)
    result = await ask_once(model)

    assert result.error is None and result.output == "ok"
    function, told = retried_call(bodies[1])
    assert function["name"] == "describe_table"
    assert "Invalid JSON" in told


# Malformed gpt-oss:20b scenario calls with the current tool parameter names.
SEEN = [
    ('{"data":"earthquakes_summary","aggregate":null,"column":"total_quakes","decimals":0,"distinct_by":null,'
     '"format":"","label":"Total quakes","node_id":"total_quakes_kpi","unit":"","}', "add_kpi"),
    ('{"name":"bill_scatter","changes":{"encoding":{"x":{"field":"bill_depth_mm"},"y":{"field":"bill_length_mm"}}}',
     "update_chart"),
    ('{"add_layers":[{"mark":"line","encoding":{"y":{"field":"rolling_avg","title":"3-month rolling avg",'
     '"type":"quantitative"}},"transform":[{"window":[{"op":"mean","field":"quakes"}],"frame":[-2,0],'
     '"as":"rolling_avg"}]},"name":"quakes_monthly_chart"}', "update_chart"),
]


@needs_ollama
@pytest.mark.parametrize("raw, tool", SEEN)
async def test_the_tool_of_a_call_ollama_cannot_parse_is_found_from_its_arguments(raw, tool):
    from lumen.agent import create_agent
    from lumen.agent.headless import AgentSession
    from lumen.sources.duckdb import DuckDBSource

    model, bodies = malformed_ollama([raw])
    # Every tool from the first request, as once the model has loaded the bundle of add_kpi
    agent = create_agent(model, dashboard_tools="layout", tool_bundles={})
    session = AgentSession(DuckDBSource(uri=":memory:", tables={"t": "SELECT 1 AS a"}), model, agent=agent)
    try:
        result = await session.ask("Hi")
    finally:
        session.close()

    assert result.error is None
    assert retried_call(bodies[1])[0]["name"] == tool


@needs_ollama
async def test_a_model_that_keeps_sending_malformed_tool_calls_still_ends_its_run():
    model, bodies = malformed_ollama(['{"table":"t","columns":null'] * 100)
    result = await ask_once(model)

    assert result.error is not None
    assert len(bodies) < 10


@needs_ollama
@pytest.mark.parametrize("status", [200, 500])
async def test_a_malformed_call_that_fits_no_tool_ends_the_run_as_before(status):
    model, bodies = malformed_ollama(['{"no_such_parameter":1'], status)
    result = await ask_once(model)

    assert "error parsing tool call" in result.error
    assert len(bodies) == 1


@needs_ollama
@pytest.mark.parametrize("raw", [
    '{"name":"bill_scatter"',
    '{"column":"species"',
    '{"sql":"SELECT 1","source":"local"',
])
async def test_a_malformed_call_that_several_tools_fit_is_not_handed_to_one_of_them(raw):
    from lumen.agent import create_agent
    from lumen.agent.headless import AgentSession
    from lumen.sources.duckdb import DuckDBSource

    model, bodies = malformed_ollama([raw])
    # Every tool from the first request, as once the model has loaded the bundle of add_kpi
    agent = create_agent(model, dashboard_tools="layout", tool_bundles={})
    session = AgentSession(DuckDBSource(uri=":memory:", tables={"t": "SELECT 1 AS a"}), model, agent=agent)
    try:
        result = await session.ask("Hi")
    finally:
        session.close()

    assert "error parsing tool call" in result.error
    assert len(bodies) == 1


@pytest.mark.parametrize("raw, expected", [
    ('{"name":"x"', None),
    ('{"name":"x","changes":{', ("update_chart", '{"name":"x","changes":{')),
    ('{"other":1', None),
    ("", None),
])
def test_a_malformed_call_names_the_one_tool_its_keys_fit(raw, expected):
    from lumen.agent.local import malformed_call

    tools = {"remove_node": {"name"}, "update_chart": {"name", "changes"}, "add_chart": {"name", "spec"}}
    assert malformed_call(f"error parsing tool call: raw='{raw}', err=bad", tools) == expected


def tool_call_error(raw):
    import json

    return f"data: {json.dumps(parse_error(raw))}".encode()


def test_a_repaired_call_comes_after_the_calls_already_streamed():
    import json

    from lumen.agent.local import _RepairedStream

    stream = _RepairedStream(None, {"describe_table": {"table", "columns"}}, "gpt-oss:20b")
    for index in (0, None, 1):
        delta = {"tool_calls": [{"index": index, "function": {"name": "x", "arguments": "{}"}}]}
        event = f"data: {json.dumps({'choices': [{'index': 0, 'delta': delta}]})}".encode()
        assert stream._event(event) == event

    repaired = stream._event(tool_call_error('{"table":"t","columns":null'))
    chunk = json.loads(repaired.split(b"\n\n")[0][6:])
    call = chunk["choices"][0]["delta"]["tool_calls"][0]
    assert (call["index"], call["function"]["name"]) == (2, "describe_table")


@needs_ollama
@pytest.mark.parametrize("raw, status, name", [
    ('{"table":"t","columns":null', 200, "describe_table"),
    ('{"other":1', 400, None),
])
async def test_a_request_without_streaming_gets_the_malformed_call_back_as_a_completion(raw, status, name):
    import json

    from lumen.agent.local import OllamaTransport, httpx

    transport = OllamaTransport(httpx.MockTransport(lambda request: httpx.Response(400, json=parse_error(raw))))
    tools = [{"type": "function", "function": {"name": "describe_table", "parameters": {
        "type": "object", "properties": {"table": {}, "columns": {}}}}}]
    async with httpx.AsyncClient(transport=transport) as client:
        response = await client.post("http://ollama.test/v1/chat/completions",
                                     json={"model": "gpt-oss:20b", "stream": False, "tools": tools})

    assert response.status_code == status
    if name is None:
        assert "error parsing tool call" in response.text
    else:
        message = json.loads(response.content)["choices"][0]["message"]
        assert message["tool_calls"][0]["function"] == {"name": name, "arguments": raw}


@pytest.mark.parametrize("raw, keys", [
    ('{"a":{"b":1},"c":"x:y","d":[1,{"e":2}],"f":', {"a", "c", "d", "f"}),
    ('{"say \\"hi\\"":1,"g":"}"', {'say \\"hi\\"', "g"}),
    ('{"a":1', {"a"}),
    ("", set()),
])
def test_the_keys_of_cut_off_json_are_found(raw, keys):
    from lumen.agent.local import _top_level_keys

    assert _top_level_keys(raw) == keys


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
async def test_a_context_raised_after_a_refusal_is_used_without_restarting_the_app(ollama_context):
    ollama_context["context"] = 4096
    model, _ = ollama("qwen3.6:35b-a3b")
    assert "context of 4,096 tokens" in (await ask_once(model)).error

    ollama_context["context"] = 32768
    assert (await ask_once(model)).output == "ok"
    assert (await ask_once(model)).output == "ok"
    assert ollama_context["asked"] == 2


async def test_a_model_without_a_server_url_is_not_checked(ollama_context):
    from types import SimpleNamespace

    from lumen.agent.local import OllamaContext

    ollama_context["context"] = 4096
    context = SimpleNamespace(model=SimpleNamespace(system="ollama", base_url=None, model_name="m"))
    assert await OllamaContext().after_model_request(None, request_context=context, response="r") == "r"
    assert ollama_context["asked"] == 0


@needs_ollama
async def test_a_server_that_does_not_report_its_context_is_not_refused(ollama_context):
    model, _ = ollama("qwen3.6:35b-a3b")

    assert (await ask_once(model)).output == "ok"


@pytest.mark.parametrize("name, loaded, expected", [
    ("gpt-oss:20b", [{"name": "gpt-oss:20b", "context_length": 32768}], 32768),
    ("gpt-oss", [{"name": "gpt-oss:latest", "context_length": 8192}], 8192),
    ("gpt-oss:20b", [{"name": "qwen3.6:35b-a3b", "context_length": 32768}], None),
    ("gpt-oss:20b", [], None),
    ("gpt-oss:20b", ["gpt-oss:20b", {"name": "gpt-oss:20b", "context_length": "many"}], None),
    ("gpt-oss:20b", [{"name": "gpt-oss:20b", "context_length": None}], None),
])
async def test_the_loaded_context_is_that_of_the_named_model(name, loaded, expected, monkeypatch):
    from lumen.agent.local import httpx

    urls = []

    def respond(request):
        urls.append(str(request.url))
        return httpx.Response(200, json={"models": loaded})

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(respond), **kw))

    assert await loaded_context("http://gpu-box:11434/v1/", name) == expected
    assert urls == ["http://gpu-box:11434/api/ps"]


@pytest.mark.parametrize("status, payload", [
    (500, {"models": [{"name": "gpt-oss:20b", "context_length": 4096}]}),
    (200, []),
    (200, None),
    (200, "busy"),
    (200, {"models": "gpt-oss:20b"}),
])
async def test_an_unexpected_answer_about_the_loaded_context_is_no_context(status, payload, monkeypatch):
    from lumen.agent.local import httpx

    real = httpx.AsyncClient
    respond = lambda request: httpx.Response(status, json=payload)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(respond), **kw))

    assert await loaded_context("http://gpu-box:11434/v1", "gpt-oss:20b") is None
