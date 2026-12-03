import pandas as pd
import pytest

import lumen.ai.answer as answer_module

from lumen.ai import llm as L
from lumen.ai.answer import aask, configure
from lumen.ai.models import (
    model_fingerprint, model_label, resolve_model, to_pydantic_ai,
)
from lumen.tests.ai.conftest import MockLLM


def _require(provider):
    """Skip unless pydantic-ai can build the provider's models: its SDK is installed and recent enough."""
    pytest.importorskip("pydantic_ai")
    pytest.importorskip(f"pydantic_ai.models.{provider}", exc_type=ImportError)


@pytest.fixture(autouse=True)
def fresh_settings(monkeypatch):
    monkeypatch.setattr(answer_module, "_settings", {"agents": None, "llm": None, "backend": None, "cache": False})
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
    # A local server like AI Navigator takes no key, so the OpenAI client falls back to the environment.
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    model = to_pydantic_ai(make())
    assert type(model).__name__ == cls
    assert model.system == system
    assert model.model_name == model_name
    if url is not None:
        assert model.base_url == url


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


def test_an_llm_resolves_to_itself_on_the_legacy_backend():
    llm = L.OpenAI(api_key="k")
    resolved = resolve_model(llm)
    assert resolved.model is llm
    assert resolved.kind == "legacy"
    assert resolved.label == "openai:gpt-6-luna"
    assert resolved.fingerprint == model_fingerprint(llm)


def test_a_pydantic_ai_model_resolves_to_the_agent_backend():
    pytest.importorskip("pydantic_ai")
    from pydantic_ai.models.test import TestModel

    model = TestModel()
    resolved = resolve_model(model)
    assert resolved.model is model
    assert resolved.kind == "agent"
    assert resolved.label == f"test:{model.model_name}"


def test_a_pydantic_ai_provider_string_resolves_to_a_pydantic_ai_model(monkeypatch):
    _require("openai")
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    resolved = resolve_model("openai:gpt-5.4-mini")
    assert resolved.kind == "agent"
    assert resolved.model.system == "openai"
    assert resolved.model.model_name == "gpt-5.4-mini"
    assert resolved.label == "openai:gpt-5.4-mini"


def test_a_lumen_only_provider_string_builds_a_lumen_llm():
    resolved = resolve_model("kilo:anthropic/claude-x")
    assert isinstance(resolved.model, L.Kilo)
    assert resolved.kind == "legacy"
    assert resolved.model.model_kwargs["default"]["model"] == "anthropic/claude-x"
    assert resolved.label == "kilo:anthropic/claude-x"


def test_a_provider_string_without_a_model_uses_the_class_default():
    resolved = resolve_model("kilo")
    assert isinstance(resolved.model, L.Kilo)
    assert resolved.model.model_kwargs == L.Kilo.param.model_kwargs.default


def test_the_legacy_backend_builds_a_lumen_llm_from_any_lumen_provider():
    resolved = resolve_model("openai:gpt-x", backend="legacy")
    assert isinstance(resolved.model, L.OpenAI)
    assert resolved.model.model_kwargs["default"]["model"] == "gpt-x"


def test_the_agent_backend_converts_an_llm():
    _require("openai")
    resolved = resolve_model(L.OpenAI(api_key="k"), backend="agent")
    assert resolved.kind == "agent"
    assert resolved.model.model_name == "gpt-6-luna"


def test_the_agent_backend_converts_a_lumen_only_provider_string():
    _require("openai")
    resolved = resolve_model("kilo:anthropic/claude-x", backend="agent")
    assert resolved.kind == "agent"
    assert resolved.model.model_name == "anthropic/claude-x"
    assert resolved.model.base_url == "https://api.kilo.ai/api/gateway/"


def test_the_backend_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("LUMEN_AI_BACKEND", "legacy")
    assert resolve_model("openai:gpt-x").kind == "legacy"
    monkeypatch.setenv("LUMEN_AI_BACKEND", "nonsense")
    with pytest.raises(ValueError, match="backend must be one of"):
        resolve_model("openai:gpt-x")


def test_the_legacy_backend_refuses_a_pydantic_ai_model():
    pytest.importorskip("pydantic_ai")
    from pydantic_ai.models.test import TestModel

    with pytest.raises(TypeError, match="legacy backend runs Lumen Llm"):
        resolve_model(TestModel(), backend="legacy")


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


def test_configure_keeps_an_llm_as_it_is():
    llm = MockLLM()
    settings = configure(llm=llm)
    assert settings["llm"] is llm
    assert settings["backend"] is None


def test_configure_keeps_a_string_and_builds_one_lumen_llm_from_it():
    assert configure(llm="kilo:kilo-auto/free")["llm"] == "kilo:kilo-auto/free"
    llm = answer_module._default_llm()
    assert isinstance(llm, L.Kilo)
    assert answer_module._default_llm() is llm


def test_configure_lowercases_the_backend():
    assert configure(backend="AGENT")["backend"] == "agent"


def test_configure_refuses_an_unknown_backend():
    with pytest.raises(ValueError, match="backend must be one of"):
        configure(backend="other")


def test_configure_applies_the_backend_to_the_llm_given_with_it():
    configure(llm="openai:gpt-x", backend="legacy")
    assert isinstance(answer_module._default_llm(), L.OpenAI)


def test_a_backend_set_after_the_llm_still_applies_to_it(monkeypatch):
    # Nothing is built at configure time, so no key or pydantic-ai is needed
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    configure(llm="openai:gpt-x")
    configure(backend="legacy")
    llm = answer_module._default_llm()
    assert isinstance(llm, L.OpenAI)
    assert llm.model_kwargs["default"]["model"] == "gpt-x"


def test_lumen_ai_backend_is_read_when_asking(monkeypatch):
    configure(llm="openai:gpt-x")
    monkeypatch.setenv("LUMEN_AI_BACKEND", "legacy")
    assert isinstance(answer_module._default_llm(), L.OpenAI)


async def test_a_pydantic_ai_string_runs_on_the_agent_backend(monkeypatch):
    _require("openai")
    from lumen.ai._agent_backend import AgentBackend

    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    configure(llm="openai:gpt-x")
    backend = await answer_module._backend(answer_module.read(pd.DataFrame({"a": [1]})), None, None, None)
    assert isinstance(backend, AgentBackend)
    assert backend.model.model_name == "gpt-x"


async def test_a_pydantic_ai_model_runs_on_the_agent_backend():
    pytest.importorskip("pydantic_ai")
    from pydantic_ai.models.test import TestModel

    from lumen.ai._agent_backend import AgentBackend

    model = TestModel()
    configure(llm=model)
    backend = await answer_module._backend(answer_module.read(pd.DataFrame({"a": [1]})), None, None, None)
    assert isinstance(backend, AgentBackend) and backend.model is model


async def test_an_llm_stays_on_the_legacy_backend_under_auto():
    llm = MockLLM()
    configure(llm=llm)
    backend = await answer_module._backend(answer_module.read(pd.DataFrame({"a": [1]})), None, None, None)
    assert isinstance(backend, answer_module.LegacyBackend) and backend.planner.llm is llm


def test_to_pydantic_ai_refuses_an_llm_it_does_not_know():
    with pytest.raises(TypeError, match="no pydantic-ai equivalent"):
        to_pydantic_ai(MockLLM())


async def test_asking_an_llm_on_the_agent_backend_converts_it_or_says_why_not():
    configure(llm=MockLLM())
    configure(backend="agent")
    with pytest.raises(TypeError, match="no pydantic-ai equivalent"):
        await aask(pd.DataFrame({"a": [2]}), "How many rows?")


async def test_lumen_ai_backend_agent_converts_an_llm(monkeypatch):
    _require("openai")
    from lumen.ai._agent_backend import AgentBackend

    monkeypatch.setenv("LUMEN_AI_BACKEND", "agent")
    llm = L.OpenAI(api_key="k", model_kwargs={"default": {"model": "gpt-x"}})
    backend = await answer_module._backend(answer_module.read(pd.DataFrame({"a": [1]})), llm, None, None)
    assert isinstance(backend, AgentBackend) and backend.model.model_name == "gpt-x"
    again = await answer_module._backend(answer_module.read(pd.DataFrame({"a": [1]})), llm, None, None)
    assert again.model is backend.model


def test_legacy_only_helpers_still_refuse_a_pydantic_ai_model():
    pytest.importorskip("pydantic_ai")
    from pydantic_ai.models.test import TestModel

    configure(llm=TestModel())
    with pytest.raises(NotImplementedError, match="needs a Lumen LLM"):
        answer_module._default_llm()
