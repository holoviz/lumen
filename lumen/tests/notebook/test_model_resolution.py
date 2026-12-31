import pandas as pd
import pytest

from pydantic_ai.models.test import TestModel as OfflineModel

pytest.importorskip("duckdb")

import lumen.notebook.answer as answer_module

from lumen.ai import llm as L
from lumen.notebook.answer import aask, configure
from lumen.notebook.models import (
    model_fingerprint, model_label, resolve_model, to_pydantic_ai,
)


def _require(provider):
    """Skip unless pydantic-ai can build the provider's models: its SDK is installed and recent enough."""
    pytest.importorskip("pydantic_ai")
    pytest.importorskip(f"pydantic_ai.models.{provider}", exc_type=ImportError)


@pytest.fixture(autouse=True)
def fresh_settings(monkeypatch):
    monkeypatch.setattr(answer_module, "_settings", {"max_rows": 1_000_000, "llm": None, "cache": False})
    for var in ("LUMEN_AI_BACKEND", "LUMEN_AI_PROVIDER", "LUMEN_AI_MODEL"):
        monkeypatch.delenv(var, raising=False)


OPENAI_FAMILY = [
    (lambda: L.OpenAI(api_key="k"), "OpenAIChatModel", "openai", "gpt-6-luna", "https://api.openai.com/v1/"),
    (lambda: L.OpenAI(api_key="k", endpoint="https://proxy/v1", model_kwargs={"default": {"model": "gpt-x"}}),
     "OpenAIChatModel", "openai", "gpt-x", "https://proxy/v1/"),
    (lambda: L.OpenAI(api_key="k", api="responses"), "OpenAIResponsesModel", "openai", "gpt-6-luna", None),
    (lambda: L.AzureOpenAI(api_key="k", endpoint="https://x.openai.azure.com"),
     "OpenAIChatModel", "azure", "gpt-5.4-mini", "https://x.openai.azure.com/openai/"),
    (lambda: L.OpenRouter(api_key="k"), "OpenAIChatModel", "openrouter", "openai/gpt-6-luna", "https://openrouter.ai/api/v1/"),
    (L.Kilo, "OpenAIChatModel", "openai", "kilo-auto/free", "https://api.kilo.ai/api/gateway/"),
    (lambda: L.Groq(api_key="k"), "OpenAIChatModel", "openai", "openai/gpt-oss-120b", "https://api.groq.com/openai/v1/"),
    (L.Ollama, "OpenAIChatModel", "ollama", "qwen3.5:9b", "http://localhost:11434/v1/"),
    (lambda: L.AINavigator(endpoint="http://localhost:8080/v1"), "OpenAIChatModel", "openai", "server-model",
     "http://localhost:8080/v1/"),
    (lambda: L.AICatalyst(api_key="k", endpoint="https://catalyst/v1"), "OpenAIChatModel", "openai", "ai_catalyst",
     "https://catalyst/v1/"),
]


@pytest.mark.parametrize("make, cls, system, model_name, url", OPENAI_FAMILY)
def test_to_pydantic_ai_converts_the_openai_family(make, cls, system, model_name, url, monkeypatch):
    _require("openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    model = to_pydantic_ai(make())
    assert type(model).__name__ == cls
    assert model.system == system
    assert model.model_name == model_name
    if url is not None:
        assert model.base_url == url


@pytest.fixture
def openai_env_only(monkeypatch):
    """An environment whose only credentials are OpenAI's own."""
    for var in ("GROQ_API_KEY", "AINAVIGATOR_BASE_URL", "AI_CATALYST_API_KEY", "AI_CATALYST_BASE_URL",
                "OPENAI_BASE_URL", "OPENAI_PROJECT_ID"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret")
    monkeypatch.setenv("OPENAI_ORG_ID", "org-openai")


def test_other_providers_never_take_openais_credentials(openai_env_only):
    _require("openai")
    navigator = to_pydantic_ai(L.AINavigator()).client
    assert navigator.api_key == "not-needed" and navigator.organization is None
    assert str(navigator.base_url) == "http://localhost:8080/v1/"
    groq = to_pydantic_ai(L.Groq(api_key="groq-key")).client
    assert groq.api_key == "groq-key" and groq.organization is None
    assert str(groq.base_url) == "https://api.groq.com/openai/v1/"
    assert to_pydantic_ai(L.Ollama()).client.api_key == "ollama"
    openai = to_pydantic_ai(L.OpenAI()).client
    assert openai.api_key == "openai-secret" and openai.organization == "org-openai"


@pytest.mark.parametrize("make, key", [(L.AINavigator, "not-needed"), (L.Ollama, "ollama")])
def test_a_local_provider_never_takes_openais_key_rotated_or_removed(make, key, openai_env_only, monkeypatch):
    _require("openai")
    llm = make()
    monkeypatch.setenv("OPENAI_API_KEY", "openai-rotated")
    assert to_pydantic_ai(llm).client.api_key == key
    monkeypatch.delenv("OPENAI_API_KEY")
    assert to_pydantic_ai(llm).client.api_key == key


def test_every_openai_compatible_provider_reads_its_own_key():
    compatible = [
        cls for cls in vars(L).values()
        if isinstance(cls, type) and issubclass(cls, L.OpenAI) and cls is not L.OpenAI
    ]
    assert L.Ollama in compatible and L.AINavigator in compatible
    assert not [cls for cls in compatible if cls.api_key_env_var == L.OpenAI.api_key_env_var]


def test_an_organization_given_to_another_provider_keeps_openais_project_out(openai_env_only, monkeypatch):
    _require("openai")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "proj-openai")
    client = to_pydantic_ai(L.Groq(api_key="groq-key", organization="org-groq")).client
    assert client.organization == "org-groq" and client.project is None


@pytest.mark.parametrize("make, key", [
    (lambda: None, "dummy-b"), (lambda: "openai:gpt-x", "dummy-b"), (lambda: L.OpenAI(api_key="explicit"), "explicit"),
])
def test_a_client_follows_the_environment_it_was_made_from(make, key, monkeypatch):
    _require("openai")
    for var in ("OPENAI_ORG_ID", "OPENAI_PROJECT_ID"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("LUMEN_AI_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-a")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://a.invalid/v1")
    llm = make()
    first = answer_module._answer_model(llm)
    assert first.base_url == "https://a.invalid/v1/" and answer_module._answer_model(llm) is first
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-b")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://b.invalid/v1")
    moved = answer_module._answer_model(llm)
    assert moved.base_url == "https://b.invalid/v1/" and moved.client.api_key == key
    assert "dummy" not in model_fingerprint(moved)
    monkeypatch.delenv("OPENAI_BASE_URL")
    assert answer_module._answer_model(llm).base_url == "https://api.openai.com/v1/"


ROTATING = [
    (L.OpenAI, "OPENAI_API_KEY", "OPENAI_BASE_URL"),
    (L.AICatalyst, "AI_CATALYST_API_KEY", "AI_CATALYST_BASE_URL"),
    (L.AzureOpenAI, "AZUREAI_ENDPOINT_KEY", "AZUREAI_ENDPOINT_URL"),
]


@pytest.mark.parametrize("cls, key_var, url_var", ROTATING)
def test_a_client_keyed_from_the_environment_reads_its_key_and_endpoint_together(cls, key_var, url_var, monkeypatch):
    _require("openai")
    for var in ("OPENAI_ORG_ID", "OPENAI_PROJECT_ID", "OPENAI_API_KEY", "OPENAI_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv(key_var, "dummy-a")
    monkeypatch.setenv(url_var, "https://a.invalid/v1")
    llm = cls()
    first = answer_module._answer_model(llm)
    assert first.client.api_key == "dummy-a" and "a.invalid" in str(first.client.base_url)
    monkeypatch.setenv(key_var, "dummy-b")
    monkeypatch.setenv(url_var, "https://b.invalid/v1")
    moved = answer_module._answer_model(llm)
    assert moved.client.api_key == "dummy-b" and "b.invalid" in str(moved.client.base_url)
    monkeypatch.delenv(key_var)
    with pytest.raises(ValueError, match=key_var):
        answer_module._answer_model(llm)
    # A key set by hand is explicit from then on
    llm.api_key = "explicit"
    monkeypatch.setenv(key_var, "dummy-c")
    assert answer_module._answer_model(llm).client.api_key == "explicit"


@pytest.mark.parametrize("make, message", [
    (L.Groq, "GROQ_API_KEY"),
    (lambda: L.AICatalyst(endpoint="https://catalyst/v1"), "AI_CATALYST_API_KEY"),
    (lambda: L.AICatalyst(api_key="k"), "endpoint"),
])
def test_a_provider_missing_its_own_key_or_endpoint_is_refused(make, message, openai_env_only):
    _require("openai")
    with pytest.raises(ValueError, match=message):
        to_pydantic_ai(make())


def test_to_pydantic_ai_keeps_the_client_settings():
    _require("openai")
    assert to_pydantic_ai(L.OpenAI(api_key="k", organization="org-1")).client.organization == "org-1"
    azure = to_pydantic_ai(L.AzureOpenAI(api_key="k", endpoint="https://x.openai.azure.com", api_version="2025-01-01"))
    assert azure.client._api_version == "2025-01-01"


OTHER_PROVIDERS = [
    ("anthropic", lambda: L.Anthropic(api_key="k"), "AnthropicModel", "anthropic", "claude-haiku-5-5"),
    ("bedrock", lambda: L.Bedrock(api_key="s", aws_access_key_id="a", region_name="eu-west-1"),
     "BedrockConverseModel", "bedrock", "us.anthropic.claude-haiku-4-5-20251001-v1:0"),
    ("bedrock", lambda: L.AnthropicBedrock(api_key="s", aws_access_key_id="a"),
     "BedrockConverseModel", "bedrock", "us.anthropic.claude-haiku-5-5"),
    ("google", lambda: L.Google(api_key="k"), "GoogleModel", "google", "gemini-3.8-flash"),
    ("mistral", lambda: L.MistralAI(api_key="k"), "MistralModel", "mistral", "mistral-small-latest"),
]


@pytest.mark.parametrize("sdk, make, cls, system, model_name", OTHER_PROVIDERS)
def test_to_pydantic_ai_converts_other_providers(sdk, make, cls, system, model_name):
    _require(sdk)
    model = to_pydantic_ai(make())
    assert type(model).__name__ == cls
    assert model.system == system
    assert model.model_name == model_name


def test_to_pydantic_ai_keeps_the_bedrock_region():
    _require("bedrock")
    model = to_pydantic_ai(L.Bedrock(api_key="s", aws_access_key_id="a", region_name="eu-west-1"))
    assert "eu-west-1" in model.base_url


def test_to_pydantic_ai_takes_the_model_of_another_model_type():
    _require("openai")
    llm = L.OpenAI(api_key="k", model_kwargs={"default": {"model": "gpt-a"}, "sql": {"model": "gpt-b"}})
    assert to_pydantic_ai(llm, "sql").model_name == "gpt-b"
    assert to_pydantic_ai(llm, "missing").model_name == "gpt-a"


@pytest.mark.parametrize("make", [
    L.LlamaCpp, L.MLX, L.LiteLLM, L.ClaudeCode, L.CodexCli,
    lambda: L.AzureMistralAI(api_key="k", endpoint="https://x"),
], ids=["LlamaCpp", "MLX", "LiteLLM", "ClaudeCode", "CodexCli", "AzureMistralAI"])
def test_to_pydantic_ai_refuses_llms_without_a_pydantic_ai_model(make):
    with pytest.raises(TypeError, match="no pydantic-ai equivalent"):
        to_pydantic_ai(make())


def test_a_pydantic_ai_model_is_used_as_given():
    model = OfflineModel()
    resolved = resolve_model(model)
    assert resolved.model is model
    assert resolved.label == f"test:{model.model_name}"


def test_a_provider_string_uses_the_native_model(monkeypatch):
    _require("openai")
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    resolved = resolve_model("openai:gpt-5.4-mini")
    assert resolved.model.system == "openai"
    assert resolved.label == "openai:gpt-5.4-mini"


@pytest.mark.parametrize("spec", ["kilo", "kilo:anthropic/claude-x", L.Kilo()])
def test_kilo_uses_its_openai_compatible_endpoint_without_a_key(spec, monkeypatch):
    _require("openai")
    monkeypatch.delenv("KILO_API_KEY", raising=False)
    resolved = resolve_model(spec)
    model = resolved.model
    assert resolved.label == model_label(model) == f"kilo:{model.model_name}"
    assert model.model_name == ("anthropic/claude-x" if spec == "kilo:anthropic/claude-x" else L.Kilo().model_kwargs["default"]["model"])
    assert model.base_url == "https://api.kilo.ai/api/gateway/"


@pytest.mark.parametrize("spec", ["claude-code", "mlx", "litellm", "llama-cpp", "webllm", "azure-mistral", L.CodexCli()])
def test_unconvertible_provider_names_an_alternative(spec):
    with pytest.raises(TypeError, match="OpenAI-compatible server"):
        resolve_model(spec)


def test_resolve_model_refuses_other_objects():
    with pytest.raises(TypeError, match="Expected a Lumen Llm"):
        resolve_model(42)


def test_fingerprint_follows_the_model_but_not_the_key():
    a, b = L.OpenAI(api_key="one"), L.OpenAI(api_key="two")
    assert model_fingerprint(a) == model_fingerprint(b)
    assert "one" not in model_fingerprint(a)
    other = L.OpenAI(api_key="one", model_kwargs={"default": {"model": "gpt-other"}})
    assert model_fingerprint(other) != model_fingerprint(a)


def test_pydantic_ai_fingerprint_follows_the_endpoint_but_not_the_key():
    _require("openai")
    a = to_pydantic_ai(L.OpenAI(api_key="one"))
    b = to_pydantic_ai(L.OpenAI(api_key="two"))
    c = to_pydantic_ai(L.OpenAI(api_key="one", endpoint="https://proxy/v1"))
    assert model_fingerprint(a) == model_fingerprint(b)
    assert "one" not in model_fingerprint(a)
    assert model_fingerprint(a) != model_fingerprint(c)


def test_pydantic_ai_fingerprint_leaves_out_headers_and_secrets():
    pytest.importorskip("pydantic_ai")
    from pydantic_ai.models.test import TestModel

    model = TestModel(settings={"temperature": 0.1, "extra_headers": {"Authorization": "Bearer s3cret"}})
    fingerprint = model_fingerprint(model)
    assert "s3cret" not in fingerprint and "temperature" in fingerprint


def test_model_label_without_a_model_name():
    assert model_label(L.ClaudeCode()) == "claude-code"


@pytest.mark.parametrize("llm", [L.Kilo(), "kilo:kilo-auto/free", OfflineModel()])
def test_configured_model_is_shared(llm):
    configure(llm=llm)
    first = answer_module._answer_model()
    assert first is answer_module._answer_model()
    override = OfflineModel()
    assert answer_module._answer_model(override) is override


def test_environment_provider_and_model(monkeypatch):
    monkeypatch.setenv("LUMEN_AI_PROVIDER", "kilo")
    monkeypatch.setenv("LUMEN_AI_MODEL", "custom")
    model = answer_module._answer_model()
    assert model.model_name == "custom" and "kilo.ai" in model.base_url
    configure(llm=OfflineModel())
    assert isinstance(answer_module._answer_model(), OfflineModel)


def test_unsupported_environment_provider_names_an_alternative(monkeypatch):
    monkeypatch.setenv("LUMEN_AI_PROVIDER", "webllm")
    with pytest.raises(TypeError, match="OpenAI-compatible server"):
        answer_module._answer_model()


def test_provider_key_order(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("GROQ_API_KEY", "k")
    answer_module._env_model.cache_clear()
    try:
        assert answer_module._answer_model().system == "openai"
    finally:
        answer_module._env_model.cache_clear()


async def test_backend_settings_warn_and_do_not_route_to_legacy(monkeypatch):
    model = OfflineModel(call_tools=[], custom_output_text="OK")
    with pytest.warns(FutureWarning, match="agent backend is the only"):
        assert "backend" not in configure(llm=model, backend="legacy")
    source = answer_module.read(pd.DataFrame({"a": [1]}))
    with pytest.warns(FutureWarning, match="agent backend is the only"):
        assert source.ask("Q?", backend="auto").value == "OK"
    monkeypatch.setenv("LUMEN_AI_BACKEND", "legacy")
    with pytest.warns(FutureWarning, match="LUMEN_AI_BACKEND") as caught:
        assert (await aask(source, "Q?")).value == "OK"
    assert len(caught) == 1


def test_a_converted_llm_gets_a_new_client_when_its_settings_change():
    _require("openai")
    llm = L.OpenAI(api_key="k", endpoint="https://a/v1")
    first = answer_module._answer_model(llm)
    assert answer_module._answer_model(llm) is first
    llm.endpoint = "https://b/v1"
    moved = answer_module._answer_model(llm)
    assert moved is not first and moved.base_url == "https://b/v1/"
    llm.model_kwargs = {"default": {"model": "gpt-y"}}
    assert answer_module._answer_model(llm).model_name == "gpt-y"
    llm.api_key = "rotated"
    rotated = answer_module._answer_model(llm)
    assert rotated.client.api_key == "rotated"
    assert "rotated" not in model_fingerprint(rotated)


async def test_keyless_kilo_asks_for_structured_results_as_plain_json(monkeypatch):
    _require("openai")
    import json

    from types import SimpleNamespace

    import httpx

    from lumen.notebook._agent import AgentBackend
    from lumen.notebook.checks import acheck
    from lumen.notebook.overview import aoverview
    from lumen.sources.data import read

    monkeypatch.delenv("KILO_API_KEY", raising=False)
    requests = []

    def reply(request):
        body = json.loads(request.content)
        requests.append(body)
        text = json.dumps(body["messages"])
        if "Suggest five" in text:
            content = {"questions": ["Which region sells most?"]}
        elif "Write the SQL" in text:
            content = {"query": "SELECT * FROM sales WHERE amount < 0"}
        else:
            content = {"result": {"region": "north", "total": 15}}
        return httpx.Response(200, json={
            "id": "r", "object": "chat.completion", "created": 0, "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": json.dumps(content)}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })

    model = to_pydantic_ai(L.Kilo())
    model.client._client = httpx.AsyncClient(transport=httpx.MockTransport(reply))
    source = read({"sales": pd.DataFrame({"region": ["north", "south"], "amount": [15, 20]})})

    overview = await aoverview(source, llm=model)
    result = await acheck(source, "no sale is negative", llm=model)
    answer = SimpleNamespace(status="success", pipeline=None, question="Top region?", value="North, 15.", usage=None)
    await AgentBackend(model, source).typed(answer, dict[str, str | int])

    assert overview.questions == ["Which region sells most?"]
    assert result.passed and result.sql == "SELECT * FROM sales WHERE amount < 0"
    assert answer.result == {"region": "north", "total": 15}
    assert len(requests) == 3
    for body in requests:
        assert not {"tools", "tool_choice", "response_format"} & body.keys()
