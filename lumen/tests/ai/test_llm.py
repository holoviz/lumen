"""Test suite for LLM implementations."""

import asyncio
import base64
import json
import sys

from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from unittest.mock import MagicMock, patch

import httpx
import openai
import pytest
import requests

try:
    import lumen.ai as lmai

    from lumen.ai.agents.vega_lite import VegaLiteAgent
    from lumen.ai.llm import (
        MLX, Anthropic, AnthropicBedrock, AntigravityCli, AzureOpenAI, Bedrock,
        ClaudeCode, CodexCli, CopilotCli, Google, Groq, Kilo, LiteLLM,
        LlamaCpp, Llm, LlmCli, Message, MistralAI, Ollama, OpenAI, OpenRouter,
        OrcaRouter, WebLLM, is_image_rejection,
    )
    from lumen.ai.llm_dialog import DEFAULT_TEMPERATURE, LLMConfigDialog
    from lumen.ai.tools import FunctionTool

except ModuleNotFoundError:
    pytest.skip("lumen.ai could not be imported, skipping tests.", allow_module_level=True)

from instructor import Mode
from instructor.processing.multimodal import Image
from pydantic import BaseModel, ValidationError, create_model

FAKE_ACP_SERVER = r"""
import json, os, sys

def send(message):
    print(json.dumps({"jsonrpc": "2.0", **message}), flush=True)

def chunk(session, text):
    update = {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": text}}
    send({"method": "session/update", "params": {"sessionId": session, "update": update}})

cwds = {}
for line in sys.stdin:
    request = json.loads(line)
    method, params = request["method"], request.get("params", {})
    if method == "initialize":
        send({"id": request["id"], "result": {"protocolVersion": 1}})
    elif method == "session/new":
        session = f"s{len(cwds)}"
        cwds[session] = params["cwd"]
        send({"id": request["id"], "result": {"sessionId": session}})
    elif method == "session/prompt":
        session = params["sessionId"]
        prompt = params["prompt"][0]["text"]
        chunk(session, "Info: Disabled tools: bash")
        chunk(session, "Warning: something")
        chunk(session, f"pid={os.getpid()} ")
        chunk(session, f"cwd_exists={os.path.isdir(cwds[session])} ")
        chunk(session, prompt.splitlines()[-1])
        stop = "refusal" if "REFUSE" in prompt else "end_turn"
        send({"id": request["id"], "result": {"stopReason": stop}})
"""

FAKE_AGY = r"""
import json, os, sys

prompt = json.loads(sys.stdin.readline())["message"]["content"].splitlines()[-1]
response = f"{os.getpid()} {os.getcwd()} {prompt}"
print(json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": response}}), flush=True)
"""

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# (provider, required_init_kwargs, non-temperature keys retained in _client_kwargs, default temperature)
PROVIDER_SPECS = [
    pytest.param(OpenAI, {}, set(), 0.25, id="openai"),
    pytest.param(AzureOpenAI, {"api_version": "av", "endpoint": "ep"}, set(), 1, id="azure"),
    pytest.param(MistralAI, {}, set(), 0.7, id="mistral"),
    pytest.param(Anthropic, {}, {"max_tokens"}, 0.7, id="anthropic"),
    pytest.param(Bedrock, {}, {"maxTokens"}, 0.7, id="bedrock"),
    pytest.param(LlamaCpp, {}, set(), 0.4, id="llamacpp"),
    pytest.param(MLX, {}, {"max_tokens"}, 0.4, id="mlx"),
    pytest.param(LiteLLM, {}, set(), 0.7, id="litellm"),
    pytest.param(Ollama, {"api_key": "ollama"}, set(), 0.25, id="ollama"),
]

ROUTED_MODEL_KWARGS = {
    "default": {"model": "base-model"},
    "edit": {"model": "edit-model", "routing": {"model": "router-model"}, "description": "Best for editing tables and visualizations"},
    "sql": {"model": "sql-model"},
}

def _make_test_image() -> Image:
    """Create a tiny 1x1 PNG encoded as an instructor Image."""
    pixel = base64.b64encode(
        b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01'
        b'\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00'
        b'\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00'
        b'\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82'
    ).decode('utf-8')
    return Image.from_raw_base64(pixel)


def _make(provider, required, temperature="__default__"):
    # temperature is constant=True; the sentinel lets us build with the default too.
    kw = dict(required)
    kw["model_kwargs"] = {"default": {"model": "m"}}
    if temperature != "__default__":
        kw["temperature"] = temperature
    return provider(**kw)

# ---------------------------------------------------------------------------
# AzureOpenAI model kwargs tests
# ---------------------------------------------------------------------------

def test_api_key_env_var_defaults():
    """Each provider has the correct api_key_env_var class variable by default."""
    assert OpenAI.api_key_env_var == "OPENAI_API_KEY"
    assert Anthropic.api_key_env_var == "ANTHROPIC_API_KEY"
    assert Google.api_key_env_var == "GEMINI_API_KEY"
    assert MistralAI.api_key_env_var == "MISTRAL_API_KEY"


def test_api_key_populated_from_env_var(monkeypatch):
    """api_key is populated from api_key_env_var env var when not explicitly passed."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    llm = OpenAI(model_kwargs={"default": {"model": "gpt-4.1-mini"}})
    assert llm.api_key == "test-openai-key"


def test_explicit_api_key_takes_priority(monkeypatch):
    """Explicitly passed api_key takes priority over the env var."""
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    llm = OpenAI(api_key="explicit-key", model_kwargs={"default": {"model": "gpt-4.1-mini"}})
    assert llm.api_key == "explicit-key"


def test_api_key_env_var_override_on_class(monkeypatch):
    """Overriding api_key_env_var on the class causes api_key to be read from the new env var."""
    monkeypatch.setenv("MY_CUSTOM_KEY", "custom-key-value")
    original = OpenAI.api_key_env_var
    try:
        OpenAI.api_key_env_var = "MY_CUSTOM_KEY"
        llm = OpenAI(model_kwargs={"default": {"model": "gpt-4.1-mini"}})
        assert llm.api_key == "custom-key-value"
    finally:
        OpenAI.api_key_env_var = original


def test_api_key_env_var_override_on_subclass(monkeypatch):
    """Overriding api_key_env_var on a subclass doesn't affect the parent class."""
    monkeypatch.setenv("MY_SUBCLASS_KEY", "subclass-key-value")

    class MyOpenAI(OpenAI):
        api_key_env_var = "MY_SUBCLASS_KEY"

    llm = MyOpenAI(model_kwargs={"default": {"model": "gpt-4.1-mini"}})
    assert llm.api_key == "subclass-key-value"
    assert OpenAI.api_key_env_var == "OPENAI_API_KEY"


def test_api_key_none_when_env_var_unset(monkeypatch):
    """api_key is None when api_key_env_var is set but the env var is not."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    llm = OpenAI(model_kwargs={"default": {"model": "gpt-4.1-mini"}})
    assert llm.api_key is None


def test_api_key_from_modified_provider_env_vars(monkeypatch):
    """Modifying PROVIDER_ENV_VARS and api_key_env_var is reflected at instantiation."""
    monkeypatch.setitem(lmai.llm.PROVIDER_ENV_VARS, "openai", "MY_PATCHED_KEY")
    monkeypatch.setenv("MY_PATCHED_KEY", "patched-key-value")
    original = OpenAI.api_key_env_var
    try:
        OpenAI.api_key_env_var = lmai.llm.PROVIDER_ENV_VARS["openai"]
        llm = OpenAI(model_kwargs={"default": {"model": "gpt-4.1-mini"}})
        assert llm.api_key == "patched-key-value"
    finally:
        OpenAI.api_key_env_var = original


def _ollama_tags(models):
    response = MagicMock(ok=True)
    response.json.return_value = {"models": models}
    return MagicMock(return_value=response)


def test_get_available_llm_returns_none_without_keys(monkeypatch):
    """Without an API key nothing is detected, even a ready local Ollama server,
    which is only suggested alongside the other keyless options."""
    for env_var in lmai.llm.PROVIDER_ENV_VARS.values():
        monkeypatch.delenv(env_var, raising=False)
    get = _ollama_tags([{"name": Ollama.param.model_kwargs.default["default"]["model"]}])
    monkeypatch.setattr(lmai.llm.requests, "get", get)
    assert lmai.llm.get_available_llm() is None
    get.assert_not_called()


def test_get_available_llm_returns_correct_provider(monkeypatch):
    """get_available_llm returns the provider whose env var is set."""
    for env_var in lmai.llm.PROVIDER_ENV_VARS.values():
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    assert lmai.llm.get_available_llm() is Anthropic


def test_get_available_llm_respects_modified_provider_env_vars(monkeypatch):
    """get_available_llm picks up a modified PROVIDER_ENV_VARS entry."""
    for env_var in list(lmai.llm.PROVIDER_ENV_VARS.values()):
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setitem(lmai.llm.PROVIDER_ENV_VARS, "openai", "MY_CUSTOM_OPENAI_KEY")
    monkeypatch.setenv("MY_CUSTOM_OPENAI_KEY", "custom-value")
    assert lmai.llm.get_available_llm() is OpenAI


def test_cli_providers_are_registered():
    """CLI-backed subscription providers can be selected explicitly by the command line."""
    assert lmai.llm.LLM_PROVIDERS["codex-cli"] == "CodexCli"
    assert lmai.llm.LLM_PROVIDERS["claude-code"] == "ClaudeCode"
    assert lmai.llm.LLM_PROVIDERS["copilot-cli"] == "CopilotCli"
    assert lmai.llm.LLM_PROVIDERS["antigravity-cli"] == "AntigravityCli"
    assert issubclass(CodexCli, LlmCli)
    assert issubclass(ClaudeCode, LlmCli)
    assert issubclass(CopilotCli, LlmCli)
    assert issubclass(AntigravityCli, LlmCli)
    # Last, so CLI providers are never auto-selected ahead of a configured one.
    assert list(lmai.llm.LLM_PROVIDERS)[-2:] == ["copilot-cli", "antigravity-cli"]


def test_codex_cli_command_defaults_to_read_only():
    llm = CodexCli()

    command = llm._build_command("gpt-test")

    assert command == [
        "codex", "exec", "--json", "--sandbox", "read-only",
        "--skip-git-repo-check", "--ephemeral", "--model", "gpt-test", "-",
    ]


def test_claude_code_command_does_not_use_plan_mode():
    llm = ClaudeCode()

    command = llm._build_command("sonnet")

    assert command == [
        "claude", "--print", "--output-format", "json", "--no-session-persistence",
        "--max-turns", "3", "--permission-mode", "dontAsk",
        "--tools", "", "--strict-mcp-config", "--setting-sources=", "--model", "sonnet",
    ]


def test_copilot_cli_command_disables_all_tools():
    llm = CopilotCli()

    lockdown = [
        "copilot", "--no-ask-user", "--no-custom-instructions", "--disable-builtin-mcps",
        "--no-remote-export", "--no-auto-update", "--available-tools=none", "--deny-tool=shell",
        "--deny-tool=write", "--deny-tool=read", "--deny-tool=url", "--deny-tool=memory",
    ]

    assert llm._build_command(None) == [*lockdown, "--acp", "--stdio"]
    assert llm._build_command("auto") == [*lockdown, "--acp", "--stdio"]
    assert llm._build_command("gpt-5.4") == [
        *lockdown, "--output-format", "json", "--stream", "off", "--model", "gpt-5.4",
    ]


def test_antigravity_cli_command_reads_prompt_from_stdin():
    llm = AntigravityCli()

    stream = ["agy", "--input-format", "stream-json", "--output-format", "stream-json"]

    assert llm._build_command(None) == stream
    assert llm._build_command("gemini-3.8-flash-low") == [*stream, "--model", "gemini-3.8-flash-low"]
    assert llm._get_model_kwargs("default")["model"] == "gemini-3.8-flash-low"


def test_cli_output_decoders():
    codex = CodexCli()
    codex_output = (
        '{"type":"thread.started","thread_id":"abc"}\n'
        '{"type":"item.completed","item":{"type":"agent_message","text":"First"}}\n'
        '{"type":"item.completed","item":{"type":"agent_message","text":"Ready"}}'
    )
    assert codex._decode_output(codex_output) == "Ready"

    claude = ClaudeCode()
    assert claude._decode_output('{"result":"Ready", "is_error":false}') == "Ready"


def test_claude_code_records_the_usage_it_reports():
    claude = ClaudeCode()
    output = json.dumps({
        "result": "Ready", "is_error": False, "total_cost_usd": 0.0125,
        "usage": {"input_tokens": 10, "cache_read_input_tokens": 90, "cache_creation_input_tokens": 5, "output_tokens": 20},
        "modelUsage": {"claude-opus-5-5": {}},
    })
    with claude.capture_usage() as scope:
        claude._decode_output(output)
    (usage,) = scope.records
    assert usage.model == "claude-opus-5-5"
    # Cache reads and writes count as input, as for the Anthropic API
    assert (usage.input_tokens, usage.cached_tokens, usage.output_tokens) == (105, 90, 20)
    assert usage.cost_usd == 0.0125 and claude.usage.records == [usage]


def test_claude_code_names_the_model_that_cost_the_most():
    claude = ClaudeCode()
    output = json.dumps({
        "result": "Ready", "is_error": False,
        "usage": {"input_tokens": 1, "output_tokens": 1},
        "modelUsage": {"claude-haiku-5-5": {"costUSD": 0.001}, "claude-opus-5-5": {"costUSD": 0.02}},
    })
    with claude.capture_usage() as scope:
        claude._decode_output(output)
    assert scope.records[0].model == "claude-opus-5-5"


async def test_copilot_cli_reuses_one_acp_process(monkeypatch):
    spawned = []
    create_subprocess = asyncio.create_subprocess_exec

    async def fake_copilot(*command, **kwargs):
        spawned.append(command)
        return await create_subprocess(sys.executable, "-c", FAKE_ACP_SERVER, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_copilot)
    llm = CopilotCli()

    first = await llm.run_client("default", [{"role": "user", "content": "first"}])
    second = await llm.run_client("default", [{"role": "user", "content": "second"}])

    assert len(spawned) == 1
    assert spawned[0][-2:] == ("--acp", "--stdio")
    pid = first.split()[0]
    assert first == f"{pid} cwd_exists=True first"
    assert second == f"{pid} cwd_exists=True second"

    with pytest.raises(RuntimeError, match="stopped early"):
        await llm.run_client("default", [{"role": "user", "content": "REFUSE"}])


async def test_antigravity_cli_uses_a_prestarted_process(monkeypatch):
    spawned = []
    create_subprocess = asyncio.create_subprocess_exec

    async def fake_agy(*command, **kwargs):
        process = await create_subprocess(sys.executable, "-c", FAKE_AGY, **kwargs)
        spawned.append(process)
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_agy)
    llm = AntigravityCli()

    first = (await llm.run_client("default", [{"role": "user", "content": "first"}])).split()
    second = (await llm.run_client("default", [{"role": "user", "content": "second"}])).split()

    # The first request starts its own process plus a spare; the second uses that spare.
    assert len(spawned) == 3
    assert first[0] == str(spawned[0].pid) and first[2] == "first"
    assert second[0] == str(spawned[1].pid) and second[2] == "second"
    assert first[1] != second[1]
    assert not Path(first[1]).exists() and not Path(second[1]).exists()
    spawned[2].kill()
    await spawned[2].wait()


def test_antigravity_cli_decodes_result():
    antigravity = AntigravityCli()
    init = '{"event":"init","init":{"cwd":"/tmp"}}\n'
    delta = '{"event":"step_update","step_update":{"text_delta":"READY"}}\n'

    assert antigravity._decode_output(
        init + delta + '{"event":"result","result":{"status":"SUCCESS","response":"READY\\n"}}'
    ) == "READY"

    with pytest.raises(RuntimeError, match="WriteToFile"):
        antigravity._decode_output(
            '{"event":"result","result":{"status":"SUCCESS","response":"",'
            '"denied_actions":[{"action":"write_file","display_name":"WriteToFile"}]}}'
        )
    with pytest.raises(RuntimeError, match="invalid model"):
        antigravity._decode_output('{"event":"result","result":{"status":"ERROR","error":"invalid model"}}')
    with pytest.raises(ValueError, match="did not return a result"):
        antigravity._decode_output(init + delta)


def test_copilot_cli_decodes_last_assistant_message():
    copilot = CopilotCli()
    output = (
        '{"type":"session.tools_updated","data":{"model":"claude-haiku-4.5"}}\n'
        '{"type":"user.message","data":{"content":"Private prompt"}}\n'
        '{"type":"assistant.message","data":{"content":"","toolRequests":[{"name":"bash"}]}}\n'
        'not json\n'
        '{"type":"assistant.message","data":{"content":"READY\\n","toolRequests":[]}}\n'
        '{"type":"result","exitCode":0}'
    )
    assert copilot._decode_output(output) == "READY"

    with pytest.raises(ValueError, match="final assistant message"):
        copilot._decode_output('{"type":"user.message","data":{"content":"Private prompt"}}')


async def test_cli_provider_validates_structured_output(monkeypatch):
    class Reply(BaseModel):
        ready: bool

    async def fake_run_command(command, prompt):
        return '{"result": "{\\"ready\\": true}", "is_error": false}'

    llm = ClaudeCode()
    monkeypatch.setattr(llm, "_run_command", fake_run_command)

    result = await llm.run_client(
        "default", [{"role": "user", "content": "Ready?"}], response_model=Reply
    )

    assert result == Reply(ready=True)


async def test_cli_provider_sends_prompt_over_stdin(monkeypatch, tmp_path):
    captured = {}

    class Process:
        returncode = 0

        async def communicate(self, data):
            captured["stdin"] = data
            return b'{"result":"Ready","is_error":false}', b""

    async def create_subprocess(*command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        return Process()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_subprocess)
    llm = ClaudeCode(working_dir=str(tmp_path))

    output = await llm._run_command(["claude", "--print"], "Private prompt")

    assert output == '{"result":"Ready","is_error":false}'
    assert captured["stdin"] == b"Private prompt"
    assert captured["command"] == ("claude", "--print")
    assert captured["kwargs"]["stdin"] is asyncio.subprocess.PIPE
    assert captured["kwargs"]["cwd"] == str(tmp_path)


async def test_cli_provider_isolates_cwd(monkeypatch, tmp_path):
    seen = []

    class Process:
        returncode = 0

        async def communicate(self, data):
            return b"", b""

    async def create_subprocess(*command, **kwargs):
        cwd = kwargs["cwd"]
        seen.append((cwd, cwd is not None and Path(cwd).is_dir()))
        return Process()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", create_subprocess)
    await ClaudeCode()._run_command(["claude"], "Hi")
    await CopilotCli()._run_command(["copilot"], "Hi")
    await CopilotCli(working_dir=str(tmp_path))._run_command(["copilot"], "Hi")

    (claude_cwd, claude_existed), (isolated_cwd, existed), (override_cwd, _) = seen
    for cwd, was_dir in ((claude_cwd, claude_existed), (isolated_cwd, existed)):
        assert was_dir
        assert Path(cwd).name.startswith("lumen-cli-")
        assert not Path(cwd).exists()
    assert override_cwd == str(tmp_path)


async def test_cli_provider_skips_unsupported_tool_loop(monkeypatch):
    class Reply(BaseModel):
        ready: bool

    calls = []

    async def run_client(model_spec, messages, **kwargs):
        calls.append(kwargs)
        return Reply(ready=True)

    llm = ClaudeCode()
    monkeypatch.setattr(llm, "run_client", run_client)

    result = await llm._run_tool_loop(
        [{"role": "user", "content": "Ready?"}],
        Reply,
        {"unsupported": object()},
        {},
    )

    assert result == Reply(ready=True)
    assert len(calls) == 1


async def test_azure_open_ai_get_model_kwargs():
    """Test that AzureOpenAI._get_model_kwargs merges instance config with model-specific kwargs."""
    model_kwargs = {
        "default": {"model": "d_m", "azure_ad_token_provider": "d_aatp"},
        "other": {"model": "r_m", "azure_ad_token_provider": "r_aatp"},
    }

    llm = AzureOpenAI(api_version="av", endpoint="ep", model_kwargs=model_kwargs)

    expected_default = {
        "model": "d_m",
        "azure_ad_token_provider": "d_aatp",
        "api_version": "av",
        "azure_endpoint": "ep",
    }
    assert llm._get_model_kwargs("default") == expected_default

    expected_other = {
        "model": "r_m",
        "azure_ad_token_provider": "r_aatp",
        "api_version": "av",
        "azure_endpoint": "ep",
    }
    assert llm._get_model_kwargs("other") == expected_other


async def test_azure_open_ai_get_model_kwargs_individual_models():
    """Test model-specific config overrides instance defaults.

    To support use case where models do not share api_version and endpoint.
    """
    model_kwargs = {
        "default": {
            "model": "d_m",
            "azure_ad_token_provider": "d_aatp",
            "api_version": "d_av",
            "azure_endpoint": "d_ep",
        },
        "other": {
            "model": "r_m",
            "azure_ad_token_provider": "r_aatp",
            "api_version": "r_av",
            "azure_endpoint": "r_ep",
        },
    }

    llm = AzureOpenAI(api_version="av", endpoint="ep", model_kwargs=model_kwargs)

    assert llm._get_model_kwargs("default") == model_kwargs["default"]
    assert llm._get_model_kwargs("other") == model_kwargs["other"]


def test_orcarouter_registered_in_llm_providers():
    """The OrcaRouter provider can be selected with --provider orcarouter."""
    assert lmai.llm.LLM_PROVIDERS["orcarouter"] == "OrcaRouter"


def test_orcarouter_registered_in_provider_env_vars():
    """OrcaRouter is auto-detected from its API key environment variable."""
    assert lmai.llm.PROVIDER_ENV_VARS["orcarouter"] == "ORCAROUTER_API_KEY"


def test_orcarouter_api_key_env_var():
    assert OrcaRouter.api_key_env_var == "ORCAROUTER_API_KEY"


def test_orcarouter_endpoint():
    orcarouter = OrcaRouter(api_key="test-key")
    assert orcarouter.endpoint == "https://api.orcarouter.ai/v1"


def test_get_available_llm_selects_orcarouter(monkeypatch):
    """OrcaRouter is selected when only ORCAROUTER_API_KEY is set."""
    for env_var in lmai.llm.PROVIDER_ENV_VARS.values():
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setenv("ORCAROUTER_API_KEY", "test-key")
    assert lmai.llm.get_available_llm() is OrcaRouter


def test_orcarouter_models_lists_models(monkeypatch):
    response = MagicMock(status_code=200)
    response.json.return_value = {
        "data": [
            {"id": "orcarouter/auto"},
            {"id": "openai/gpt-6.1-sol"},
            {"id": ""},
            {},
        ],
    }
    get = MagicMock(return_value=response)
    monkeypatch.setattr(lmai.llm.requests, "get", get)

    assert OrcaRouter(api_key="test-key").models() == {
        "orcarouter/auto", "openai/gpt-6.1-sol",
    }
    assert get.call_args.args[0] == "https://api.orcarouter.ai/v1/models"
    assert get.call_args.kwargs["headers"] == {"Authorization": "Bearer test-key"}
    assert get.call_args.kwargs["timeout"] == 5


def test_orcarouter_models_reads_api_key_from_env(monkeypatch):
    monkeypatch.setenv("ORCAROUTER_API_KEY", "env-key")
    response = MagicMock(status_code=200)
    response.json.return_value = {"data": []}
    get = MagicMock(return_value=response)
    monkeypatch.setattr(lmai.llm.requests, "get", get)

    assert OrcaRouter().models() == set()
    assert get.call_args.kwargs["headers"] == {"Authorization": "Bearer env-key"}


def test_orcarouter_models_returns_empty_on_error(monkeypatch):
    response = MagicMock(status_code=500)
    monkeypatch.setattr(lmai.llm.requests, "get", MagicMock(return_value=response))
    assert OrcaRouter(api_key="test-key").models() == set()


def test_groq_registered_in_llm_providers():
    """Test that the Groq provider is registered in LLM_PROVIDERS."""
    assert "groq" in lmai.llm.LLM_PROVIDERS
    assert lmai.llm.LLM_PROVIDERS["groq"] == "Groq"


def test_groq_registered_in_provider_env_vars():
    """Test that the Groq provider env var is registered."""
    assert "groq" in lmai.llm.PROVIDER_ENV_VARS
    assert lmai.llm.PROVIDER_ENV_VARS["groq"] == "GROQ_API_KEY"


def test_groq_api_key_env_var():
    """Test that Groq has the correct api_key_env_var."""
    assert Groq.api_key_env_var == "GROQ_API_KEY"


def test_groq_endpoint():
    groq = Groq(api_key="test-key")
    assert groq.endpoint == "https://api.groq.com/openai/v1"


def test_groq_uses_json_schema_mode():
    groq = Groq(api_key="test-key")
    assert groq.mode == Mode.JSON_SCHEMA


def test_ollama_models_lists_pulled_models(monkeypatch):
    monkeypatch.setattr(lmai.llm.requests, "get", _ollama_tags([{"name": "qwen3.5:9b"}]))
    assert Ollama().models() == {"qwen3.5:9b"}


@pytest.mark.parametrize("returncode, stdout, expected", [
    (0, '{"loggedIn": true, "authMethod": "claude.ai"}', True),
    (0, '{"loggedIn": false}', False),
    (1, "", False),
])
def test_claude_code_signed_in_reads_auth_status(monkeypatch, returncode, stdout, expected):
    run = MagicMock(return_value=SimpleNamespace(returncode=returncode, stdout=stdout))
    monkeypatch.setattr(lmai.llm.subprocess, "run", run)
    assert ClaudeCode.signed_in() is expected
    assert run.call_args.args[0] == ["claude", "auth", "status"]


@pytest.mark.parametrize("returncode, expected", [(0, True), (1, False)])
def test_codex_signed_in_reads_login_status(monkeypatch, returncode, expected):
    run = MagicMock(return_value=SimpleNamespace(returncode=returncode, stdout=""))
    monkeypatch.setattr(lmai.llm.subprocess, "run", run)
    assert CodexCli.signed_in() is expected
    assert run.call_args.args[0] == ["codex", "login", "status"]


def test_cli_without_status_command_cannot_say(monkeypatch):
    run = MagicMock()
    monkeypatch.setattr(lmai.llm.subprocess, "run", run)
    assert CopilotCli.signed_in() is None
    run.assert_not_called()


def test_local_cli_providers_only_lists_installed(monkeypatch):
    monkeypatch.setattr(lmai.llm.shutil, "which", lambda exe: "/usr/bin/claude" if exe == "claude" else None)
    monkeypatch.setattr(ClaudeCode, "signed_in", classmethod(lambda cls: True))
    assert lmai.llm.local_cli_providers() == {ClaudeCode: True}


def test_kilo_uses_free_tier_without_api_key(monkeypatch):
    """Kilo sends a placeholder key so its free tier works without signing up."""
    monkeypatch.delenv("KILO_API_KEY", raising=False)
    assert Kilo().api_key == "anonymous"


def test_kilo_api_key_env_var_overrides_placeholder(monkeypatch):
    monkeypatch.setenv("KILO_API_KEY", "test-key")
    assert Kilo().api_key == "test-key"


def test_get_available_llm_selects_groq(monkeypatch):
    """Test that get_available_llm() selects Groq when only GROQ_API_KEY is set."""
    for env_var in lmai.llm.PROVIDER_ENV_VARS.values():
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    assert lmai.llm.get_available_llm() is Groq


def test_openai_get_delta_ignores_non_text_responses_events():
    """OpenAI._get_delta safely ignores non-text Responses stream events."""
    created_event = SimpleNamespace(type="response.created")
    assert OpenAI._get_delta(created_event) == ""


async def test_openai_responses_stream_tool_loop_uses_function_call_output(monkeypatch):
    """Responses stream recursion should pass function_call_output items, not tool_calls."""
    llm = OpenAI(api="responses", model_kwargs={"default": {"model": "gpt-4.1-mini"}})
    captured_calls: list[tuple[list[dict], dict]] = []
    call_count = 0

    async def fake_invoke(messages, **kwargs):
        nonlocal call_count
        call_count += 1
        captured_calls.append((messages, kwargs))
        if kwargs.get("stream"):
            if call_count == 1:
                return [
                    SimpleNamespace(type="response.created", response=SimpleNamespace(id="resp_1")),
                    SimpleNamespace(
                        type="response.function_call_arguments.done",
                        output_index=0,
                        item_id="item_1",
                        name="lookup",
                        arguments='{"query":"x"}',
                    ),
                ]
            return [SimpleNamespace(type="response.output_text.delta", delta="done")]
        return "done"

    async def fake_run_tool_calls(*args, **kwargs):
        return [{"role": "tool", "content": "{}", "name": "lookup", "tool_call_id": "call_1"}]

    def fake_normalize_tools(_tools):
        return (
            [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
            {"lookup": object()},
            {},
        )

    monkeypatch.setattr(llm, "invoke", fake_invoke)
    monkeypatch.setattr(llm, "_run_tool_calls", fake_run_tool_calls)
    monkeypatch.setattr(llm, "_normalize_tools", fake_normalize_tools)

    outputs = []
    async for chunk in llm.stream(
        [{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
    ):
        outputs.append(chunk)

    assert outputs[-1] == "done"
    second_messages, second_kwargs = captured_calls[1]
    assert second_messages[0]["type"] == "function_call_output"
    assert second_messages[0]["call_id"] == "call_1"
    assert "tool_calls" not in second_messages[0]
    assert second_kwargs["previous_response_id"] == "resp_1"


async def test_stream_keeps_streaming_when_tools_registered_but_unused(monkeypatch):
    """stream() should still yield deltas when tools are present but not called."""
    llm = OpenAI(model_kwargs={"default": {"model": "gpt-4.1-mini"}})

    def fake_normalize_tools(_tools):
        return (
            [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
            {"lookup": object()},
            {},
        )

    async def fake_run_client(_model_spec, _messages, **kwargs):
        assert kwargs.get("stream") is True
        return [
            SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="he", tool_calls=None))]
            ),
            SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="llo", tool_calls=None))]
            ),
        ]

    monkeypatch.setattr(llm, "_normalize_tools", fake_normalize_tools)
    monkeypatch.setattr(llm, "run_client", fake_run_client)

    outputs = []
    async for chunk in llm.stream(
        [{"role": "user", "content": "say hello"}],
        tools=[{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
    ):
        outputs.append(chunk)

    assert outputs == ["he", "hello"]


def test_openai_responses_stream_tool_call_id_preserved_from_added_event():
    """Tool output call_id should come from function_call item (call_id), not item_id."""
    added_event = SimpleNamespace(
        type="response.output_item.added",
        output_index=0,
        item=SimpleNamespace(type="function_call", call_id="call_abc", name="lookup"),
    )
    done_event = SimpleNamespace(
        type="response.function_call_arguments.done",
        output_index=0,
        item_id="item_xyz",
        name="lookup",
        arguments='{"query":"x"}',
    )
    accum: dict[int, dict] = {}
    order: list[int] = []
    OpenAI._accumulate_tool_calls(accum, order, OpenAI._extract_stream_tool_calls(added_event))
    OpenAI._accumulate_tool_calls(accum, order, OpenAI._extract_stream_tool_calls(done_event))
    tool_calls = OpenAI._tool_calls_from_accum(accum, order)
    assert tool_calls[0]["id"] == "call_abc"


async def test_run_tool_loop_drops_max_retries_on_bare_client(monkeypatch):
    """Regression: ``max_retries`` is an instructor-only kwarg.

    When both ``response_model`` and ``tools`` are supplied (the planner's
    path), ``_run_tool_loop`` drops ``response_model`` and routes to the bare
    SDK client.  Before the fix, ``max_retries`` was left in ``kwargs`` and
    leaked through to ``AsyncMessages.create`` / ``AsyncCompletions.create``,
    raising ``TypeError: got an unexpected keyword argument 'max_retries'``.
    """

    class _Plan(BaseModel):
        next_step: str

    llm = OpenAI(model_kwargs={"default": {"model": "gpt-4.1-mini"}})
    calls: list[dict] = []

    async def fake_run_client(_model_spec, _messages, **kwargs):
        calls.append(dict(kwargs))
        return SimpleNamespace(content="done", tool_calls=None)

    monkeypatch.setattr(llm, "run_client", fake_run_client)
    monkeypatch.setattr(llm, "_extract_tool_calls", lambda _output: [])

    await llm._run_tool_loop(
        messages=[{"role": "user", "content": "hi"}],
        structured_model=_Plan,
        tool_instances={"lookup": object()},
        tool_contexts={},
        max_retries=3,
    )
    # The first call uses the bare client (no response_model). It must not
    # carry max_retries through, since the bare SDK rejects it.
    bare_call = calls[0]
    assert "response_model" not in bare_call
    assert "max_retries" not in bare_call, (
        "max_retries must be popped from kwargs on the bare-client path; "
        "it is consumed by the instructor wrapper, not the underlying SDK."
    )
    # Final structured-output call (instructor) should still carry the
    # user-passed max_retries so retry semantics are preserved end to end.
    final_call = calls[-1]
    assert final_call.get("response_model") is _Plan
    assert final_call.get("max_retries") == 3


# ---------------------------------------------------------------------------
# Adaptive request kwargs
# ---------------------------------------------------------------------------

def _bad_request(param: str | dict | None, message: str = "rejected") -> openai.BadRequestError:
    """The 400 OpenAI returns when a model rejects a request parameter."""
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    return openai.BadRequestError(
        message,
        response=httpx.Response(400, request=request),
        body={"message": message, "type": "invalid_request_error", "param": param},
    )


def _capture_sends(monkeypatch, reject: list[str]) -> list[dict]:
    """Record every attempt, rejecting one parameter per entry in ``reject``."""
    calls: list[dict] = []
    rejections = list(reject)

    async def fake_send(self, _model_spec, _messages, **kwargs):
        calls.append(dict(kwargs))
        if rejections:
            raise _bad_request(rejections.pop(0))

    monkeypatch.setattr(OpenAI, "_send", fake_send)
    return calls


@pytest.mark.parametrize("provider", [
    OpenAI, OpenRouter, OrcaRouter, AzureOpenAI, MistralAI, Anthropic,
    AnthropicBedrock, Bedrock, Google, Groq, Ollama, MLX, LiteLLM,
], ids=lambda cls: cls.__name__)
def test_default_model_is_selectable(provider):
    """Opening the settings dialog rewrites model_kwargs to select_models[0]
    when the current model is missing from the list, silently swapping the
    default."""
    default_model = provider.param.model_kwargs.default["default"]["model"]
    assert default_model in provider.param.select_models.default


@pytest.mark.parametrize("model", LlamaCpp.param.select_models.default)
def test_llamacpp_select_models_resolve_to_gguf_file(model):
    resolved = LlamaCpp().resolve_model_spec(model, {})
    assert resolved["repo_id"].count("/") == 1
    assert resolved["filename"].endswith(".gguf")
    assert resolved["chat_format"]


async def test_rejected_temperature_is_dropped_and_retried(monkeypatch):
    """gpt-5.6-luna only accepts the default temperature, which Lumen would
    otherwise send on every request."""
    llm = OpenAI(model_kwargs={"default": {"model": "gpt-5.6-luna"}})
    calls = _capture_sends(monkeypatch, reject=["temperature"])

    # Start from _client_kwargs so this proves the shipped default is safe,
    # rather than a temperature invented by the test.
    await llm.run_client("default", [{"role": "user", "content": "hi"}], **llm._client_kwargs)

    assert calls[0]["temperature"] == 0.25
    assert "temperature" not in calls[1]


async def test_rejected_reasoning_effort_is_disabled_and_retried(monkeypatch):
    """Chat completions rejects function tools while reasoning is active; the
    API's own error names reasoning_effort as the parameter to set."""
    llm = OpenAI(model_kwargs={"default": {"model": "gpt-5.6-luna"}})
    calls = _capture_sends(monkeypatch, reject=["temperature", "reasoning_effort"])

    await llm.run_client("default", [{"role": "user", "content": "hi"}], **llm._client_kwargs)

    assert "reasoning_effort" not in calls[1]
    assert calls[2]["reasoning_effort"] == "none"


async def test_rejection_with_non_string_param_is_reraised(monkeypatch):
    """Gateways such as Kilo put a dict in ``param``; the original error must
    surface instead of a TypeError from the adaptive-kwargs lookup."""
    llm = OpenAI(model_kwargs={"default": {"model": "m"}})
    error = _bad_request({"error": "unsupported"})

    async def fake_send(self, _model_spec, _messages, **kwargs):
        raise error

    monkeypatch.setattr(OpenAI, "_send", fake_send)
    with pytest.raises(openai.BadRequestError):
        await llm.run_client("default", [{"role": "user", "content": "hi"}])


KILO_UPSTREAM_ERROR = {
    "error": "The upstream provider was unable to process the request",
    "error_type": "upstream_error",
}


def _kilo_rejection(body: dict) -> openai.BadRequestError:
    """The 400 the OpenAI client builds for a Kilo payload: the message holds
    the whole payload, while ``body`` is only its ``error`` string."""
    request = httpx.Request("POST", "https://api.kilo.ai/api/gateway/chat/completions")
    return openai.BadRequestError(
        f"Error code: 400 - {body}", response=httpx.Response(400, request=request), body=body["error"],
    )


KILO_TOOL_CHOICE_ERROR = {
    "error": "This model does not support a required or named tool choice. Remove it and retry.",
    "type": "invalid_request_error",
}


def test_kilo_free_tier_asks_for_json_in_plain_text(monkeypatch):
    monkeypatch.delenv("KILO_API_KEY", raising=False)
    assert Kilo().mode is Mode.MD_JSON


def test_kilo_with_a_key_keeps_tool_calls():
    assert Kilo(api_key="sk-test").mode is Mode.TOOLS


@pytest.mark.parametrize("rejection", [KILO_UPSTREAM_ERROR, KILO_TOOL_CHOICE_ERROR], ids=["upstream", "tool-choice"])
async def test_kilo_falls_back_to_json_mode_when_upstream_rejects(monkeypatch, rejection):
    """The free tier's upstream rejects a forced tool call, so Kilo asks for
    JSON in plain text instead and keeps doing so."""
    llm = Kilo(mode=Mode.TOOLS)
    modes = []

    async def fake_send(self, _model_spec, _messages, **kwargs):
        modes.append(self.mode)
        if self.mode is not Mode.MD_JSON:
            raise _kilo_rejection(rejection)
        return "ok"

    monkeypatch.setattr(OpenAI, "_send", fake_send)
    assert await llm.run_client("default", [{"role": "user", "content": "hi"}]) == "ok"
    assert await llm.run_client("default", [{"role": "user", "content": "hi"}]) == "ok"
    assert modes == [Mode.TOOLS, Mode.MD_JSON, Mode.MD_JSON]


async def test_kilo_other_rejections_are_reraised(monkeypatch):
    llm = Kilo(mode=Mode.TOOLS)

    async def fake_send(self, _model_spec, _messages, **kwargs):
        raise _kilo_rejection({"error": "bad schema", "error_type": "invalid_request"})

    monkeypatch.setattr(OpenAI, "_send", fake_send)
    with pytest.raises(openai.BadRequestError):
        await llm.run_client("default", [{"role": "user", "content": "hi"}])
    assert llm.mode is Mode.TOOLS


async def test_kilo_upstream_rejection_in_json_mode_is_reraised(monkeypatch):
    llm = Kilo(mode=Mode.TOOLS)
    calls = []

    async def fake_send(self, _model_spec, _messages, **kwargs):
        calls.append(self.mode)
        raise _kilo_rejection(KILO_UPSTREAM_ERROR)

    monkeypatch.setattr(OpenAI, "_send", fake_send)
    with pytest.raises(openai.BadRequestError):
        await llm.run_client("default", [{"role": "user", "content": "hi"}])
    assert calls == [Mode.TOOLS, Mode.MD_JSON]


KILO_TEXT_ONLY = (
    "Beam supports text input only. This conversation contains an image. "
    "Remove the image from the conversation and try again."
)


@pytest.mark.parametrize("error", [
    _bad_request({"error": KILO_TEXT_ONLY}, KILO_TEXT_ONLY),
    openai.NotFoundError(
        "No endpoints found that support image input",
        response=httpx.Response(404, request=httpx.Request("POST", "https://api.kilo.ai/api/gateway")),
        body=None,
    ),
], ids=["kilo-400", "openrouter-404"])
async def test_rejected_image_is_dropped_and_vision_disabled(monkeypatch, error):
    """A text-only model rejects image content; the text is still answerable,
    so retry without the image and stop sending images to this LLM."""
    llm = OpenAI(model_kwargs={"default": {"model": "text-only"}})
    sent: list[list] = []

    async def fake_send(self, _model_spec, messages, **kwargs):
        sent.append([m["content"] for m in messages])
        if any(isinstance(c, list) and any(isinstance(p, Image) for p in c) for c in sent[-1]):
            raise RuntimeError("instructor gave up") from error

    monkeypatch.setattr(OpenAI, "_send", fake_send)
    await llm.run_client("default", [{"role": "user", "content": ["describe", _make_test_image()]}])

    assert sent[1] == [["describe"]]
    assert llm._supports_vision is False
    assert OpenAI._supports_vision is True


async def test_images_resent_after_vision_is_disabled_are_dropped(monkeypatch):
    """A tool loop keeps its own messages, so the next round resends the image
    the model already rejected; it must go out as text only."""
    llm = OpenAI(model_kwargs={"default": {"model": "text-only"}})
    sent: list[list] = []

    async def fake_send(self, _model_spec, messages, **kwargs):
        sent.append([m["content"] for m in messages])
        if any(isinstance(c, list) and any(isinstance(p, Image) for p in c) for c in sent[-1]):
            raise RuntimeError("instructor gave up") from _bad_request({"error": KILO_TEXT_ONLY}, KILO_TEXT_ONLY)

    monkeypatch.setattr(OpenAI, "_send", fake_send)
    round_messages = [{"role": "user", "content": ["describe", _make_test_image()]}]
    await llm.run_client("default", round_messages)
    await llm.run_client("default", round_messages)

    assert sent[-1] == [["describe"]]


@pytest.mark.parametrize("message", [
    "Invalid image: exceeds the 20MB limit",
    "unsupported image format: image/tiff",
    "Could not process image",
])
async def test_bad_image_on_vision_model_is_raised(monkeypatch, message):
    """A vision model complaining about one image keeps vision on; only a
    model that cannot read images at all loses it."""
    llm = OpenAI(model_kwargs={"default": {"model": "gpt-5.6-luna"}})

    async def fake_send(self, _model_spec, _messages, **kwargs):
        raise _bad_request(None, message)

    monkeypatch.setattr(OpenAI, "_send", fake_send)
    with pytest.raises(openai.BadRequestError):
        await llm.run_client("default", [{"role": "user", "content": ["describe", _make_test_image()]}])
    assert llm._supports_vision is True


@pytest.mark.parametrize("message", [
    KILO_TEXT_ONLY,
    "No endpoints found that support image input",
    "Invalid content type. image_url is only supported by certain models.",
    "This model does not support image input",
    "messages[2].content must be a string",
])
def test_image_capability_errors_are_recognised(message):
    assert is_image_rejection(_bad_request(None, message))


@pytest.mark.parametrize("message", [
    "tools[0].function.description must be a string",
    "response_format.type must be a string",
])
def test_unrelated_string_errors_are_not_image_rejections(message):
    assert not is_image_rejection(_bad_request(None, message))


async def test_rejection_wrapped_by_instructor_is_still_adapted(monkeypatch):
    """instructor re-raises provider errors inside its own retry exception, so
    the 400 has to be found on the cause chain rather than caught directly."""
    llm = OpenAI(model_kwargs={"default": {"model": "gpt-5.6-luna"}})
    calls: list[dict] = []
    rejected = False

    async def fake_send(self, _model_spec, _messages, **kwargs):
        nonlocal rejected
        calls.append(dict(kwargs))
        if not rejected:
            rejected = True
            raise RuntimeError("instructor gave up") from _bad_request("temperature")

    monkeypatch.setattr(OpenAI, "_send", fake_send)

    await llm.run_client("default", [{"role": "user", "content": "hi"}], **llm._client_kwargs)

    assert "temperature" not in calls[1]


async def test_learned_fixes_are_reused_without_another_rejection(monkeypatch):
    """The adaptation is paid once per model, not on every request."""
    llm = OpenAI(model_kwargs={"default": {"model": "gpt-5.6-luna"}})
    calls = _capture_sends(monkeypatch, reject=["temperature"])

    await llm.run_client("default", [{"role": "user", "content": "hi"}], **llm._client_kwargs)
    await llm.run_client("default", [{"role": "user", "content": "hi"}], **llm._client_kwargs)

    assert len(calls) == 3
    assert "temperature" not in calls[2]


@pytest.mark.parametrize(
    ("llm_factory", "model"),
    [
        (lambda model: OpenAI(model_kwargs={"default": {"model": model}}), "gpt-5.4-mini"),
        (lambda model: OpenAI(model_kwargs={"default": {"model": model}}), "gpt-5.4-nano"),
        (lambda model: Groq(api_key="k", model_kwargs={"default": {"model": model}}), "llama-3.3-70b-versatile"),
    ],
)
async def test_accepted_kwargs_are_left_alone(monkeypatch, llm_factory, model):
    """Models that accept sampling params must be left exactly as they were."""
    llm = llm_factory(model)
    calls = _capture_sends(monkeypatch, reject=[])

    await llm.run_client("default", [{"role": "user", "content": "hi"}], **llm._client_kwargs)

    assert len(calls) == 1
    assert calls[0]["temperature"] == 0.25
    assert "reasoning_effort" not in calls[0]


async def test_unknown_rejection_is_raised(monkeypatch):
    """Only parameters Lumen knows how to satisfy are retried; anything else
    is the caller's problem and must not be swallowed."""
    llm = OpenAI(model_kwargs={"default": {"model": "gpt-5.6-luna"}})
    calls = _capture_sends(monkeypatch, reject=["messages"])

    with pytest.raises(openai.BadRequestError):
        await llm.run_client("default", [{"role": "user", "content": "hi"}], **llm._client_kwargs)

    assert len(calls) == 1


async def test_explicit_create_kwargs_are_not_overridden(monkeypatch):
    """A deliberate create_kwargs choice surfaces its error rather than being
    silently rewritten."""
    llm = OpenAI(
        model_kwargs={"default": {"model": "gpt-5.6-luna"}},
        create_kwargs={"max_retries": 1, "reasoning_effort": "medium"},
    )
    calls = _capture_sends(monkeypatch, reject=["reasoning_effort"])

    with pytest.raises(openai.BadRequestError):
        await llm.run_client("default", [{"role": "user", "content": "hi"}], **llm._client_kwargs)

    assert len(calls) == 1


# ---------------------------------------------------------------------------
# _normalize_multimodal_messages tests
# ---------------------------------------------------------------------------

class TestNormalizeMultimodalMessages:
    """Tests for Llm._normalize_multimodal_messages.

    When response_model is absent (e.g. during the tool-loop phase),
    the raw OpenAI client is used and cannot handle instructor Image
    objects.  _normalize_multimodal_messages converts them to
    OpenAI-native content-part dicts.
    """

    def test_standalone_image_converted(self):
        """A bare Image as content is wrapped in an image_url dict list."""
        img = _make_test_image()
        messages: list[Message] = [{"role": "user", "content": img}]
        result = Llm._normalize_multimodal_messages(messages)
        content = result[0]["content"]
        assert isinstance(content, list)
        assert len(content) == 1
        assert content[0]["type"] == "image_url"
        assert "base64," in content[0]["image_url"]["url"]

    def test_list_image_and_string_converted(self):
        """A [str, Image] list is converted to [{type: text}, {type: image_url}]."""
        img = _make_test_image()
        messages: list[Message] = [
            {"role": "user", "content": ["Describe this:", img]},
        ]
        result = Llm._normalize_multimodal_messages(messages)
        content = result[0]["content"]
        assert isinstance(content, list)
        assert len(content) == 2
        assert content[0] == {"type": "text", "text": "Describe this:"}
        assert content[1]["type"] == "image_url"
        assert "base64," in content[1]["image_url"]["url"]

    def test_plain_text_unchanged(self):
        """Plain string content passes through untouched."""
        messages: list[Message] = [{"role": "user", "content": "Hello"}]
        result = Llm._normalize_multimodal_messages(messages)
        assert result[0]["content"] == "Hello"

    def test_already_normalized_dicts_unchanged(self):
        """Content that is already OpenAI-native dicts passes through."""
        messages: list[Message] = [{"role": "user", "content": [
            {"type": "text", "text": "Hi"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
        ]}]
        result = Llm._normalize_multimodal_messages(messages)
        content = result[0]["content"]
        assert content[0] == {"type": "text", "text": "Hi"}
        assert content[1] == {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}}

    def test_multiple_images_in_list(self):
        """Multiple Image objects in a list are all converted."""
        img1 = _make_test_image()
        img2 = _make_test_image()
        messages: list[Message] = [
            {"role": "user", "content": ["Compare:", img1, img2]},
        ]
        result = Llm._normalize_multimodal_messages(messages)
        content = result[0]["content"]
        assert len(content) == 3
        assert content[0] == {"type": "text", "text": "Compare:"}
        assert content[1]["type"] == "image_url"
        assert content[2]["type"] == "image_url"

    def test_mixed_messages_only_image_ones_affected(self):
        """Non-image messages in the list are left alone."""
        img = _make_test_image()
        messages: list[Message] = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
            {"role": "user", "content": ["Chart:", img]},
        ]
        result = Llm._normalize_multimodal_messages(messages)
        assert result[0]["content"] == "You are helpful."
        assert result[1]["content"] == "Hello"
        assert result[2]["content"][0] == {"type": "text", "text": "Chart:"}
        assert result[2]["content"][1]["type"] == "image_url"


# ---------------------------------------------------------------------------
# _check_for_image tests
# ---------------------------------------------------------------------------

class TestCheckForImage:
    """Tests for Llm._check_for_image (detection + serialization)."""

    def test_plain_text_no_image(self, llm):
        """Plain text messages return False."""
        messages: list[Message] = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
        ]
        _, contains = llm._check_for_image(messages)
        assert not contains

    def test_single_image_detected(self, llm):
        """A bare Image in content is detected and serialized."""
        img = _make_test_image()
        messages: list[Message] = [{"role": "user", "content": img}]
        result, contains = llm._check_for_image(messages)
        assert contains
        assert isinstance(result[0]["content"], Image)

    def test_image_in_list_detected(self, llm):
        """An Image inside a list content is detected."""
        img = _make_test_image()
        messages: list[Message] = [
            {"role": "user", "content": ["Describe this chart:", img]},
        ]
        _, contains = llm._check_for_image(messages)
        assert contains

    def test_list_preserves_text_and_image(self, llm):
        """Mixed [str, Image] content keeps both parts after serialization."""
        img = _make_test_image()
        messages: list[Message] = [
            {"role": "user", "content": ["Describe this chart:", img]},
        ]
        result, contains = llm._check_for_image(messages)
        assert contains
        content = result[0]["content"]
        assert isinstance(content, list)
        assert len(content) == 2
        assert content[0] == "Describe this chart:"
        assert isinstance(content[1], Image)

    def test_list_without_images(self, llm):
        """A list of plain strings returns False."""
        messages: list[Message] = [
            {"role": "user", "content": ["part one", "part two"]},
        ]
        _, contains = llm._check_for_image(messages)
        assert not contains

    def test_multiple_images_in_list(self, llm):
        """Multiple images in one message are all serialized."""
        img1 = _make_test_image()
        img2 = _make_test_image()
        messages: list[Message] = [
            {"role": "user", "content": ["Compare:", img1, img2]},
        ]
        result, contains = llm._check_for_image(messages)
        assert contains
        content = result[0]["content"]
        assert isinstance(content, list)
        assert len(content) == 3
        assert content[0] == "Compare:"
        assert isinstance(content[1], Image)
        assert isinstance(content[2], Image)


# ---------------------------------------------------------------------------
# _prepare_vision_messages tests
# ---------------------------------------------------------------------------

class TestPrepareVisionMessages:
    """Tests for VegaLiteAgent._prepare_vision_messages fallback behavior."""

    @pytest.fixture
    def agent(self, llm):
        import warnings
        agent = VegaLiteAgent.__new__(VegaLiteAgent)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            warnings.simplefilter("ignore", PendingDeprecationWarning)
            agent.llm = llm
        return agent

    def test_no_vision_with_fallback(self, agent):
        """With text_fallback, appends text-only message when vision unsupported."""
        agent.llm._supports_vision = False
        msgs = [{"role": "user", "content": "hello"}]
        result = agent._prepare_vision_messages(msgs, None, "Annotate this")
        assert len(result) == 2
        assert result[1] == {"role": "user", "content": "Annotate this"}

    def test_no_editor_with_fallback(self, agent):
        """With text_fallback, appends text-only message when editor is None."""
        agent.llm._supports_vision = True
        msgs = [{"role": "user", "content": "hello"}]
        result = agent._prepare_vision_messages(msgs, None, "Annotate this")
        assert len(result) == 2
        assert result[1] == {"role": "user", "content": "Annotate this"}

    def test_image_export_fails_with_fallback(self, agent):
        """With text_fallback, appends text-only message when image export fails."""
        agent.llm._supports_vision = True
        mock_editor = MagicMock()
        mock_editor.__class__ = type("VegaLiteEditor", (), {})
        msgs = [{"role": "user", "content": "hello"}]
        with patch.object(agent, '_export_plot_image', return_value=None):
            with patch('lumen.ai.agents.vega_lite.VegaLiteEditor', mock_editor.__class__):
                result = agent._prepare_vision_messages(msgs, mock_editor, "Annotate this")
        assert len(result) == 2
        assert result[1] == {"role": "user", "content": "Annotate this"}

    def test_vision_success_returns_image_message(self, agent):
        """When vision succeeds, appends message with [content, Image]."""
        agent.llm._supports_vision = True
        mock_editor = MagicMock()
        mock_editor.__class__ = type("VegaLiteEditor", (), {})
        fake_png = (
            b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01'
            b'\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00'
            b'\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00'
            b'\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82'
        )
        msgs = [{"role": "user", "content": "hello"}]
        with patch.object(agent, '_export_plot_image', return_value=fake_png):
            with patch('lumen.ai.agents.vega_lite.VegaLiteEditor', mock_editor.__class__):
                result = agent._prepare_vision_messages(msgs, mock_editor, "Annotate this")
        assert len(result) == 2
        content = result[1]["content"]
        assert isinstance(content, list)
        assert len(content) == 2
        assert content[0] == "Annotate this"
        assert isinstance(content[1], Image)


@pytest.mark.parametrize(
    "cls, cache, expected",
    [
        (Anthropic, "5m", {"type": "ephemeral"}),
        (Anthropic, "1h", {"type": "ephemeral", "ttl": "1h"}),
        (Anthropic, None, None),
        (AnthropicBedrock, "1h", None),
    ],
    ids=["5m", "1h", "off", "bedrock"],
)
def test_anthropic_cache_control(cls, cache, expected):
    llm = cls(model_kwargs={"default": {"model": "m"}}, cache=cache)
    assert llm._cache_control() == expected


def _all_llm_classes():
    """Recursively collect ``Llm`` and every subclass so new providers are
    covered automatically (``__subclasses__`` is not transitive)."""
    seen = {Llm}
    stack = [Llm]
    while stack:
        for sub in stack.pop().__subclasses__():
            if sub not in seen:
                seen.add(sub)
                stack.append(sub)
    return sorted(seen, key=lambda c: c.__name__)


@pytest.mark.parametrize("provider", _all_llm_classes(), ids=lambda c: c.__name__)
def test_temperature_param_allows_none(provider):
    assert provider.param["temperature"].allow_None is True


@pytest.mark.parametrize(
    ("provider", "required", "extra_keys", "default_temp"),
    PROVIDER_SPECS + [pytest.param(Google, {}, set(), 1, id="google")],
)
def test_construct_with_temperature_none(provider, required, extra_keys, default_temp):
    llm = _make(provider, required, temperature=None)
    assert llm.temperature is None


@pytest.mark.parametrize(("provider", "required", "extra_keys", "default_temp"), PROVIDER_SPECS)
def test_client_kwargs_omits_temperature_when_none(provider, required, extra_keys, default_temp):
    kwargs = _make(provider, required, temperature=None)._client_kwargs
    assert "temperature" not in kwargs
    assert set(kwargs) == extra_keys


@pytest.mark.parametrize("temperature", [0.5, 0.0], ids=["positive", "zero_boundary"])
@pytest.mark.parametrize(("provider", "required", "extra_keys", "default_temp"), PROVIDER_SPECS)
def test_client_kwargs_includes_temperature_when_set(provider, required, extra_keys, default_temp, temperature):
    kwargs = _make(provider, required, temperature=temperature)._client_kwargs
    assert kwargs["temperature"] == temperature
    assert extra_keys <= set(kwargs)


@pytest.mark.parametrize(("provider", "required", "extra_keys", "default_temp"), PROVIDER_SPECS)
def test_default_temperature_preserved(provider, required, extra_keys, default_temp):
    llm = _make(provider, required)
    assert llm.temperature == default_temp
    assert llm._client_kwargs["temperature"] == default_temp


def test_google_client_kwargs_unaffected_by_temperature():
    assert Google(model_kwargs={"default": {"model": "m"}}, temperature=None)._client_kwargs == {}
    assert Google(model_kwargs={"default": {"model": "m"}}, temperature=0.5)._client_kwargs == {}


@pytest.mark.parametrize("tables", [("penguins",), ("penguins", "islands")], ids=["one_table", "two_tables"])
def test_google_tool_specs_accept_single_value_literal(tables):
    # With one value pydantic writes the Literal as "const", which Google's
    # FunctionDeclaration refused, so the SQL agent failed whenever a single
    # table was loaded.
    pytest.importorskip("google.genai")

    Args = create_model("Args", tables=(list[Literal[tables]], ...))  # type: ignore[valid-type]
    spec = {"type": "function", "function": {
        "name": "run_sql", "description": "Run SQL", "parameters": Args.model_json_schema(),
    }}
    [tool] = Google._translate_tool_specs([spec])
    items = tool.function_declarations[0].parameters.properties["tables"].items
    assert items.enum == list(tables)


def test_google_const_to_enum_keeps_a_field_named_const():
    schema = {
        "type": "object",
        "properties": {"const": {"const": "x", "type": "string"}},
        "$defs": {"Mode": {"const": "fast", "type": "string"}},
    }
    assert Google._const_to_enum(schema) == {
        "type": "object",
        "properties": {"const": {"enum": ["x"], "type": "string"}},
        "$defs": {"Mode": {"enum": ["fast"], "type": "string"}},
    }


def test_webllm_client_kwargs_never_includes_temperature():
    # WebLLM configures sampling on the panel_web_llm component, not via _client_kwargs.
    pytest.importorskip("panel_web_llm")
    assert WebLLM(model_kwargs={"default": {"model": "m"}}, temperature=None)._client_kwargs == {}
    assert WebLLM(model_kwargs={"default": {"model": "m"}}, temperature=0.5)._client_kwargs == {}


def test_mlx_make_sampler_handles_none():
    pytest.importorskip("mlx_lm.sample_utils")
    none_llm = MLX(model_kwargs={"default": {"model": "m"}}, temperature=None)
    set_llm = MLX(model_kwargs={"default": {"model": "m"}}, temperature=0.5)
    assert callable(none_llm._make_sampler())
    assert callable(set_llm._make_sampler())


def test_api_key_env_var_does_not_clobber_provider_default(monkeypatch):
    """An unset env var must leave the provider's own default alone.

    ``APIKeyServiceMixin`` assigned ``os.environ.get(api_key_env_var)``
    unconditionally, so a missing variable wrote None over the default. Ollama
    declares ``api_key="ollama"`` and does not accept None, which made
    ``lumen-ai serve --provider ollama`` fail at startup unless OPENAI_API_KEY
    happened to be set, despite Ollama needing no key of its own.
    """
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    assert Ollama().api_key == "ollama"
    assert Ollama(api_key="explicit").api_key == "explicit"

    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env")
    assert OpenAI().api_key == "sk-from-env"


@pytest.mark.parametrize("host, endpoint", [
    ("remote:11500", "http://remote:11500/v1"),
    ("0.0.0.0", "http://0.0.0.0:11434/v1"),
    ("https://ollama.example.com:443/", "https://ollama.example.com:443/v1"),
])
def test_ollama_endpoint_reads_ollama_host(monkeypatch, host, endpoint):
    monkeypatch.setenv("OLLAMA_HOST", host)
    assert Ollama().endpoint == endpoint
    assert Ollama(endpoint="http://explicit:1/v1").endpoint == "http://explicit:1/v1"


def test_ollama_endpoint_default_without_ollama_host(monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    assert Ollama().endpoint == "http://localhost:11434/v1"


# ---------------------------------------------------------------------------
# Model routing
# ---------------------------------------------------------------------------

@pytest.fixture
def routing_llm():
    llm = _make(OpenAI, {})
    llm.model_kwargs = {k: dict(v) for k, v in ROUTED_MODEL_KWARGS.items()}
    return llm


def test_route_spec_model_constrains_to_current_model_kwargs_keys(routing_llm):
    """The Literal is rebuilt from model_kwargs at call time and rejects unknown keys."""
    llm = routing_llm
    route_spec_model = llm._route_spec_model()
    schema = route_spec_model.model_json_schema()["properties"]["model_spec"]
    assert set(schema["enum"]) == set(ROUTED_MODEL_KWARGS)
    assert route_spec_model(model_spec="sql").model_spec == "sql"
    with pytest.raises(ValidationError):
        route_spec_model(model_spec="bogus")


async def test_no_routing_key_passes_through(monkeypatch, routing_llm):
    """Without a 'routing' key the model_spec passes through unchanged and the
    routing model is never invoked."""
    llm = routing_llm

    async def fail_invoke(*args, **kwargs):
        raise AssertionError("routing model must not be invoked")  # pragma: no cover

    monkeypatch.setattr(llm, "invoke", fail_invoke)
    messages = [{"role": "user", "content": "hi"}]
    assert await llm._resolve_routing("sql", messages) == "sql"


async def test_routing_invoked_with_dict_spec_and_decision_used(monkeypatch, routing_llm):
    """When a 'routing' key is present, the routing model is invoked with a dict
    spec, a dedicated system prompt and no tools, and its decision resolves to
    the chosen entry's config dict."""
    llm = routing_llm
    calls = []

    async def fake_invoke(messages, **kwargs):
        calls.append((messages, kwargs))
        return SimpleNamespace(model_spec="sql")

    monkeypatch.setattr(llm, "invoke", fake_invoke)
    messages = [{"role": "user", "content": "hi"}]
    resolved = await llm._resolve_routing("edit", messages)
    assert resolved["model"] == "sql-model"
    assert "routing" not in resolved

    routed_messages, routed_kwargs = calls[0]
    assert routed_messages == [{"role": "user", "content": "hi"}]
    assert routed_kwargs["model_spec"] == {"model": "router-model"}
    assert routed_kwargs["tools"] == []
    assert routed_kwargs["system"] == llm._routing_system_prompt("edit")
    assert issubclass(routed_kwargs["response_model"], BaseModel)


async def test_routing_prompt_lists_options_with_descriptions(monkeypatch, routing_llm):
    """The routing call gets a dedicated system prompt listing every configured
    option with its optional description, and does not inherit the caller's
    system prompt."""
    llm = routing_llm
    llm.model_kwargs["edit"]["description"] = "Best for editing tasks"
    llm.model_kwargs["sql"]["description"] = "Best for SQL tasks"
    calls = []

    async def fake_invoke(messages, **kwargs):
        calls.append((messages, kwargs))
        return SimpleNamespace(model_spec="sql")

    monkeypatch.setattr(llm, "invoke", fake_invoke)
    messages = [
        {"role": "system", "content": "You are a data analyst."},
        {"role": "user", "content": "hi"},
    ]
    await llm._resolve_routing("edit", messages)

    routed_messages, routed_kwargs = calls[0]
    assert routed_kwargs["system"] == llm._routing_system_prompt("edit")
    assert "Best for editing tasks" in routed_kwargs["system"]
    assert "Best for SQL tasks" in routed_kwargs["system"]
    assert routed_messages == [{"role": "user", "content": "hi"}]


async def test_routing_exception_falls_back(monkeypatch, routing_llm):
    """If the routing call raises, the fallback returns the original entry's
    config dict (not the bare string) so the dict-bypass prevents
    re-routing downstream."""
    llm = routing_llm

    async def fail_invoke(*args, **kwargs):
        raise RuntimeError("router down")

    monkeypatch.setattr(llm, "invoke", fail_invoke)
    messages = [{"role": "user", "content": "hi"}]
    result = await llm._resolve_routing("edit", messages)
    assert isinstance(result, dict)
    assert result["model"] == "edit-model"
    assert "routing" not in result
    assert "description" not in result


async def test_dict_model_spec_never_routed(monkeypatch, routing_llm):
    """A dict model_spec is never routed, even when its contents match keys used
    elsewhere in the config."""
    llm = routing_llm

    async def fail_invoke(*args, **kwargs):
        raise AssertionError("dict model_spec must not be routed")  # pragma: no cover

    monkeypatch.setattr(llm, "invoke", fail_invoke)
    messages = [{"role": "user", "content": "hi"}]
    spec = {"model": "router-model", "routing": {"model": "other"}}
    assert await llm._resolve_routing(spec, messages) == spec


def test_combine_tools_empty_list_opts_out_of_instance_tools():
    """tools=[] opts out of instance tools, while None uses them and a non-empty
    list merges them."""
    llm = _make(OpenAI, {})
    llm.tools = ["instance-tool"]
    assert llm._combine_tools(None) == ["instance-tool"]
    assert llm._combine_tools([]) == []
    assert llm._combine_tools(["per-call"]) == ["instance-tool", "per-call"]


def test_invalid_routing_config_rejected_at_construction():
    """A non-dict 'routing' entry fails loudly at construction time, not silently
    at call time."""
    with pytest.raises(ValueError, match="routing"):
        OpenAI(api_key="sk-test", model_kwargs={
            "default": {"model": "base"},
            "edit": {"model": "edit-model", "routing": "router-model"},
        })


async def test_get_client_strips_routing_key(monkeypatch):
    """The 'routing' key must never reach the SDK constructor (reviewer repro:
    AsyncOpenAI.__init__ must not receive an unexpected 'routing' kwarg)."""
    fake = MagicMock()
    monkeypatch.setattr(openai, "AsyncOpenAI", fake)
    llm = OpenAI(
        api_key="sk-test",
        model_kwargs={k: dict(v) for k, v in ROUTED_MODEL_KWARGS.items()},
    )
    client = await llm.get_client("edit")
    assert client is not None
    assert "routing" not in fake.call_args.kwargs


async def test_get_client_strips_description_key(monkeypatch):
    """The 'description' key must never reach the SDK constructor — it is
    routing metadata only."""
    fake = MagicMock()
    monkeypatch.setattr(openai, "AsyncOpenAI", fake)
    llm = OpenAI(
        api_key="sk-test",
        model_kwargs={k: dict(v) for k, v in ROUTED_MODEL_KWARGS.items()},
    )
    client = await llm.get_client("edit")
    assert client is not None
    assert "description" not in fake.call_args.kwargs


async def test_invoke_uses_routed_model_spec(monkeypatch, routing_llm):
    """invoke() resolves routing through the real path: the routing model runs
    first (with a dedicated prompt and no tools), then the resolved config
    reaches run_client with no 'routing' key."""
    llm = routing_llm
    run_client_specs = []

    async def fake_run_client(model_spec, messages, **kwargs):
        run_client_specs.append(dict(model_spec))
        if kwargs.get("response_model") is not None:
            return kwargs["response_model"](model_spec="sql")
        return "done"

    monkeypatch.setattr(llm, "run_client", fake_run_client)

    output = await llm.invoke([{"role": "user", "content": "hi"}], model_spec="edit")
    assert output == "done"
    assert [spec["model"] for spec in run_client_specs] == ["router-model", "sql-model"]
    assert all("routing" not in spec for spec in run_client_specs)


def _stream_chunks(text: str = "", tool_calls: list[dict] | None = None):
    async def gen():
        if tool_calls:
            for call in tool_calls:
                yield SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content="", tool_calls=[call]))]
                )
        else:
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content=text, tool_calls=None))]
            )

    return gen()


async def test_stream_resolves_routing_per_invoke_not_per_stream(monkeypatch, routing_llm):
    """Routing is resolved inside invoke(), not stream(). Both success and
    fallback paths return a dict, so the dict-bypass mechanism prevents
    re-routing across tool-loop rounds."""
    llm = routing_llm
    router_invocations = []
    stream_specs = []

    def add(a: int, b: int) -> int:
        """Adds two integers."""
        return a + b

    tool = FunctionTool(add)

    async def fake_run_client(model_spec, messages, **kwargs):
        spec = dict(model_spec) if isinstance(model_spec, dict) else model_spec
        if kwargs.get("response_model") is not None:
            router_invocations.append(spec)
            return kwargs["response_model"](model_spec="sql")
        stream_specs.append(spec)
        if kwargs.get("stream"):
            if len(stream_specs) == 1:
                return _stream_chunks(tool_calls=[
                    {"index": 0, "id": "call_1", "type": "function",
                     "function": {"name": "add", "arguments": ""}},
                    {"index": 0, "id": "call_1", "type": "function",
                     "function": {"name": None, "arguments": '{"a": 1, "b": 2}'}},
                ])
            return _stream_chunks(text="final answer")
        return "done"

    monkeypatch.setattr(llm, "run_client", fake_run_client)
    messages = [{"role": "user", "content": "hi"}]
    outputs = [out async for out in llm.stream(messages, model_spec="edit", tools=[tool])]

    assert len(router_invocations) == 1
    assert [spec["model"] for spec in router_invocations] == ["router-model"]
    assert [spec["model"] for spec in stream_specs] == ["sql-model", "sql-model"]
    assert "final answer" in outputs


async def test_stream_router_down_single_timeout(monkeypatch, routing_llm):
    """When the router is unreachable, _resolve_routing returns a dict
    (the fallback config) so the dict-bypass prevents re-routing on
    every subsequent call — router-down pays exactly one routing attempt
    per turn, not one per stream+invoke pair nor one per tool round."""
    llm = routing_llm
    routing_calls = []

    async def fake_run_client(model_spec, messages, **kwargs):
        if kwargs.get("response_model") is not None:
            routing_calls.append(model_spec)
            raise RuntimeError("router down")
        return "done"

    monkeypatch.setattr(llm, "run_client", fake_run_client)
    messages = [{"role": "user", "content": "hi"}]
    output = await llm.invoke(messages, model_spec="edit")
    assert output == "done"
    # Exactly one routing attempt — the fallback dict is returned and
    # used directly, so invoke() never tries routing a second time.
    assert len(routing_calls) == 1
    assert routing_calls[0] == {"model": "router-model"}


async def test_stream_router_down_no_reroute_across_rounds(monkeypatch, routing_llm):
    """When routing fails during stream(), the fallback dict prevents
    re-routing on tool-loop recursion — stream rounds use the resolved
    model directly without paying another routing timeout."""
    llm = routing_llm
    routing_attempts = []
    stream_specs = []

    def add(a: int, b: int) -> int:
        """Adds two integers."""
        return a + b

    tool = FunctionTool(add)

    async def fake_run_client(model_spec, messages, **kwargs):
        spec = dict(model_spec) if isinstance(model_spec, dict) else model_spec
        if kwargs.get("response_model") is not None:
            routing_attempts.append(spec)
            raise RuntimeError("router down")
        stream_specs.append(spec)
        if kwargs.get("stream"):
            if len(stream_specs) == 1:
                return _stream_chunks(tool_calls=[
                    {"index": 0, "id": "call_1", "type": "function",
                     "function": {"name": "add", "arguments": ""}},
                    {"index": 0, "id": "call_1", "type": "function",
                     "function": {"name": None, "arguments": '{"a": 1, "b": 2}'}},
                ])
            return _stream_chunks(text="fallback answer")
        return "done"

    monkeypatch.setattr(llm, "run_client", fake_run_client)
    messages = [{"role": "user", "content": "hi"}]
    outputs = [out async for out in llm.stream(messages, model_spec="edit", tools=[tool])]

    assert len(routing_attempts) == 1
    assert routing_attempts[0] == {"model": "router-model"}
    assert all(spec["model"] == "edit-model" for spec in stream_specs)
    assert all("routing" not in spec for spec in stream_specs)
    assert "fallback answer" in outputs


async def test_routing_receives_only_last_user_message(monkeypatch, routing_llm):
    """The routing call receives only the last user message, not the full
    conversation history (which could be thousands of chars)."""
    llm = routing_llm
    calls = []

    async def fake_invoke(messages, **kwargs):
        calls.append(messages)
        return SimpleNamespace(model_spec="sql")

    monkeypatch.setattr(llm, "invoke", fake_invoke)
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "first answer"},
        {"role": "user", "content": "second question"},
    ]
    await llm._resolve_routing("edit", messages)
    assert calls[0] == [{"role": "user", "content": "second question"}]


async def test_routing_strips_images_from_messages(monkeypatch, routing_llm):
    """The routing call never receives raw image data — image content parts
    are stripped so a small text-only router model is not sent base64 blobs."""
    llm = routing_llm
    calls = []

    async def fake_invoke(messages, **kwargs):
        calls.append(messages)
        return SimpleNamespace(model_spec="sql")

    monkeypatch.setattr(llm, "invoke", fake_invoke)
    messages = [
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            {"type": "text", "text": "describe this chart"},
        ]},
    ]
    await llm._resolve_routing("edit", messages)
    assert calls[0] == [{"role": "user", "content": [{"type": "text", "text": "describe this chart"}]}]


async def test_routing_strips_binary_image_content(monkeypatch, routing_llm):
    """Binary image content in the last user message is replaced with empty
    string so the router does not receive raw bytes."""
    llm = routing_llm
    calls = []

    async def fake_invoke(messages, **kwargs):
        calls.append(messages)
        return SimpleNamespace(model_spec="sql")

    monkeypatch.setattr(llm, "invoke", fake_invoke)
    image_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 100
    messages = [
        {"role": "user", "content": image_bytes},
    ]
    await llm._resolve_routing("edit", messages)
    assert calls[0] == [{"role": "user", "content": ""}]


def test_spec_descriptions_used_as_fallback_in_routing_prompt(routing_llm):
    """When model_kwargs entries lack a 'description' key, spec_descriptions
    is consulted as fallback so the routing prompt is not full of
    'No description provided.' lines."""
    llm = routing_llm
    llm.spec_descriptions = {
        "default": "General purpose model",
        "sql": "For SQL queries",
    }
    prompt = llm._routing_system_prompt("edit")
    assert "General purpose model" in prompt
    # edit already has an explicit description in ROUTED_MODEL_KWARGS
    assert "Best for editing tables and visualizations" in prompt
    assert "For SQL queries" in prompt
    assert "No description provided" not in prompt


def test_explicit_description_overrides_spec_descriptions(routing_llm):
    """An explicit 'description' key in model_kwargs takes priority over
    spec_descriptions."""
    llm = routing_llm
    llm.model_kwargs["sql"]["description"] = "Custom SQL description"
    llm.spec_descriptions = {"sql": "Fallback SQL description"}
    prompt = llm._routing_system_prompt("edit")
    assert "Custom SQL description" in prompt
    assert "Fallback SQL description" not in prompt


# ---------------------------------------------------------------------------
# Routing resolution through the model_kwargs fallback
# ---------------------------------------------------------------------------

async def _route_and_record(llm, model_spec, decision="sql"):
    """Invoke through the real routing path, returning the models actually called."""
    models = []

    async def fake_run_client(spec, messages, **kwargs):
        model = llm._get_model_kwargs(spec).get("model")
        models.append(model)
        if kwargs.get("response_model") is not None:
            return SimpleNamespace(model_spec=decision)
        return "done"

    llm.run_client = fake_run_client
    await llm.invoke([{"role": "user", "content": "hi"}], model_spec=model_spec)
    return models


@pytest.mark.parametrize("model_spec", ["sql", "chat", "vega_lite", "default"])
async def test_routing_applies_to_specs_resolved_from_default(model_spec):
    """Actors derive model_spec from their class name (sql, chat, vega_lite, ...),
    which providers do not enumerate in model_kwargs. Those specs resolve to the
    'default' entry, so 'default' declaring routing must route them too."""
    llm = _make(OpenAI, {})
    llm.model_kwargs = {
        "default": {"model": "base-model", "routing": {"model": "router-model"}},
        "ui": {"model": "ui-model"},
    }
    models = await _route_and_record(llm, model_spec, decision="ui")
    assert models == ["router-model", "ui-model"]


async def test_routing_skipped_when_resolved_entry_declares_none():
    """An explicitly configured entry without routing is used as-is, even when
    the 'default' entry declares routing."""
    llm = _make(OpenAI, {})
    llm.model_kwargs = {
        "default": {"model": "base-model", "routing": {"model": "router-model"}},
        "ui": {"model": "ui-model"},
    }
    assert await _route_and_record(llm, "ui") == ["ui-model"]


async def test_llamacpp_repo_id_spec_never_routed():
    """LlamaCpp resolves a '/' repo id to that model directly, so routing must
    not override a model the caller named explicitly."""
    llm = LlamaCpp(model_kwargs={
        "default": {"repo_id": "unsloth/Qwen3-32B-GGUF", "routing": {"model": "router-model"}},
    })
    assert await llm._resolve_routing("unsloth/Qwen3-Coder-32B-A3B-Instruct-GGUF", []) == (
        "unsloth/Qwen3-Coder-32B-A3B-Instruct-GGUF"
    )


# ---------------------------------------------------------------------------
# Routing context stripping
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("content", [
    pytest.param(_make_test_image(), id="bare-image"),
    pytest.param(["describe this", _make_test_image()], id="list-image"),
    pytest.param([{"type": "text", "text": "hi"},
                  {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}}],
                 id="list-image-url-dict"),
])
def test_strip_for_routing_removes_every_image_shape(content):
    """The routing model is small and usually text-only, so no image payload may
    reach it in any of the content shapes _check_for_image produces."""
    llm = _make(OpenAI, {})
    stripped = llm._strip_for_routing([{"role": "user", "content": content}])
    remaining = stripped[0]["content"]
    items = remaining if isinstance(remaining, list) else [remaining]
    assert not any(isinstance(item, Image) for item in items)
    assert not any(isinstance(item, dict) and item.get("type") == "image_url" for item in items)


# ---------------------------------------------------------------------------
# Routing prompt content
# ---------------------------------------------------------------------------

def test_spec_descriptions_documented_by_default():
    """The universal spec keys describe themselves without the UI layer having
    been constructed, so headless routing is not left with bare key names."""
    llm = _make(OpenAI, {})
    llm.model_kwargs = {
        "default": {"model": "base-model", "routing": {"model": "router-model"}},
        "ui": {"model": "ui-model"},
    }
    prompt = llm._routing_system_prompt("default")
    assert "No description provided." not in prompt


def test_routing_prompt_names_the_requested_spec(routing_llm):
    """The router picks a model for a task, so it is told which task was asked
    for rather than inferring it from the user message alone."""
    llm = routing_llm
    assert "sql" in llm._routing_system_prompt("sql")


def test_model_card_offers_user_supplied_select_models():
    """select_models is user-settable at construction, so the dialog dropdown has
    to read the instance rather than the provider class default."""
    from lumen.ai.llm_dialog import LLMModelCard

    llm = OpenAI(model_kwargs={"default": {"model": "m"}}, select_models=["my-model", "other"])
    card = LLMModelCard(llm=llm, model_type="default", llm_choices=[], description="")
    assert card._get_default_models() == ["m", "my-model", "other"]


@pytest.mark.parametrize("action", ["_apply_changes", "_cancel_changes", "_reset_to_defaults"])
def test_llm_dialog_keeps_omitted_temperature(action):
    """An LLM with temperature=None omits it from requests (some models reject
    any), so the placeholder the slider shows must not be written back."""
    dialog = LLMConfigDialog(llm=OpenAI(temperature=None), provider_choices={"OpenAI": OpenAI})
    assert dialog._temperature_slider.value == DEFAULT_TEMPERATURE

    getattr(dialog, action)(None)

    assert dialog.llm.temperature is None


def test_llm_dialog_provider_change_keeps_omitted_temperature():
    dialog = LLMConfigDialog(
        llm=OpenAI(temperature=None), provider_choices={"OpenAI": OpenAI, "Mistral": MistralAI}
    )

    dialog._provider_select.value = MistralAI

    assert isinstance(dialog.llm, MistralAI)
    assert dialog.llm.temperature is None
    assert dialog._temperature_slider.value == DEFAULT_TEMPERATURE


@pytest.mark.parametrize("initial", [None, 0.2])
def test_llm_dialog_applies_and_cancels_moved_temperature(initial):
    dialog = LLMConfigDialog(llm=OpenAI(temperature=initial), provider_choices={"OpenAI": OpenAI})

    dialog._temperature_slider.value = 0.5
    dialog._apply_changes(None)
    assert dialog.llm.temperature == 0.5

    dialog._temperature_slider.value = 0.9
    dialog._cancel_changes(None)
    assert dialog.llm.temperature == 0.5
    assert dialog._temperature_slider.value == 0.5


# ---------------------------------------------------------------------------
# Resolved model name (issue #2043)
# ---------------------------------------------------------------------------

async def test_invoke_sets_resolved_model_from_string_spec(monkeypatch):
    """invoke() stores the model name from the resolved model_kwargs dict."""
    llm = _make(OpenAI, {})
    llm.model_kwargs = {"default": {"model": "gpt-test"}, "sql": {"model": "sql-test"}}

    async def fake_run_client(model_spec, messages, **kwargs):
        return "ok"

    monkeypatch.setattr(llm, "run_client", fake_run_client)
    await llm.invoke([{"role": "user", "content": "hi"}], model_spec="sql")
    assert llm._resolved_model == "sql-test"


async def test_invoke_sets_resolved_model_from_dict_spec(monkeypatch):
    """invoke() stores the model name when a dict spec is passed directly."""
    llm = _make(OpenAI, {})

    async def fake_run_client(model_spec, messages, **kwargs):
        return "ok"

    monkeypatch.setattr(llm, "run_client", fake_run_client)
    await llm.invoke(
        [{"role": "user", "content": "hi"}],
        model_spec={"model": "inline-model"},
    )
    assert llm._resolved_model == "inline-model"


async def test_invoke_sets_resolved_model_after_routing(monkeypatch, routing_llm):
    """invoke() stores the routed model name, not the routing model's name."""
    llm = routing_llm

    async def fake_run_client(model_spec, messages, **kwargs):
        if kwargs.get("response_model") is not None:
            return kwargs["response_model"](model_spec="sql")
        return "done"

    monkeypatch.setattr(llm, "run_client", fake_run_client)
    await llm.invoke([{"role": "user", "content": "hi"}], model_spec="edit")
    assert llm._resolved_model == "sql-model"


async def test_stream_sets_resolved_model(monkeypatch):
    """stream() calls invoke() internally, which sets _resolved_model."""
    llm = _make(OpenAI, {})
    llm.model_kwargs = {"default": {"model": "gpt-stream"}}

    async def fake_run_client(model_spec, messages, **kwargs):
        if kwargs.get("stream"):
            async def gen():
                yield SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content="ok", tool_calls=None))]
                )
            return gen()
        return "done"

    monkeypatch.setattr(llm, "run_client", fake_run_client)
    chunks = [c async for c in llm.stream([{"role": "user", "content": "hi"}])]
    assert chunks[-1] == "ok"
    assert llm._resolved_model == "gpt-stream"


@pytest.mark.parametrize("cache, cached", [("5m", True), (None, False)])
async def test_anthropic_system_prompt_sets_cache_control(monkeypatch, cache, cached):
    llm = Anthropic(model_kwargs={"default": {"model": "m"}}, cache=cache)
    captured = {}

    async def client(messages, **kwargs):
        captured.update(kwargs)
        return "ok"

    async def get_client(model_spec, **kwargs):
        return client

    monkeypatch.setattr(llm, "get_client", get_client)
    await llm.run_client("default", [{"role": "system", "content": "Static"}, {"role": "user", "content": "hi"}])

    if cached:
        assert captured["system"] == [{"type": "text", "text": "Static", "cache_control": {"type": "ephemeral"}}]
    else:
        assert captured["system"] == "Static"


async def test_anthropic_uses_native_structured_output_for_modern_models(monkeypatch):
    class Answer(BaseModel):
        value: str

    captured = {}

    class Messages:
        async def parse(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(parsed_output=Answer(value="ok"))

    monkeypatch.setattr(
        Anthropic,
        "_create_base_client",
        lambda self, **kwargs: SimpleNamespace(messages=Messages()),
    )
    llm = Anthropic(
        model_kwargs={"default": {"model": "claude-sonnet-5-5"}},
        cache=None,
    )

    result = await llm.run_client(
        "default",
        [{"role": "user", "content": "hi"}],
        response_model=Answer,
        temperature=0.7,
        max_retries=2,
    )

    assert result == Answer(value="ok")
    assert captured["model"] == "claude-sonnet-5-5"
    assert captured["output_format"] is Answer
    assert "temperature" not in captured
    assert "max_retries" not in captured


async def test_anthropic_keeps_instructor_for_native_tool_calls(monkeypatch):
    class Answer(BaseModel):
        value: str

    captured = {}

    async def client(messages, **kwargs):
        captured.update(kwargs)
        return Answer(value="ok")

    async def get_client(model_spec, **kwargs):
        return client

    llm = Anthropic(
        model_kwargs={"default": {"model": "claude-sonnet-5-5"}},
        cache=None,
    )
    monkeypatch.setattr(llm, "get_client", get_client)

    await llm.run_client(
        "default",
        [{"role": "user", "content": "hi"}],
        response_model=Answer,
        tools=[{
            "type": "function",
            "function": {"name": "lookup", "parameters": {"type": "object"}},
        }],
        temperature=0.7,
    )

    assert captured["response_model"] is Answer
    assert "temperature" not in captured
    assert captured["tools"][0]["name"] == "lookup"


async def test_anthropic_keeps_instructor_when_streaming(monkeypatch):
    class Answer(BaseModel):
        value: str

    captured = {}

    async def client(messages, **kwargs):
        captured.update(kwargs)
        return Answer(value="ok")

    async def get_client(model_spec, **kwargs):
        return client

    llm = Anthropic(
        model_kwargs={"default": {"model": "claude-sonnet-5-5"}},
        cache=None,
    )
    monkeypatch.setattr(llm, "get_client", get_client)

    await llm.run_client(
        "default",
        [{"role": "user", "content": "hi"}],
        response_model=Answer,
        stream=True,
    )

    assert captured["response_model"] is Answer


@pytest.mark.parametrize("model, native, omit", [
    ("claude-sonnet-5-5", True, True),
    ("us.anthropic.claude-sonnet-5-5", True, True),
    ("claude-sonnet-4-6", False, False),
    ("us.anthropic.claude-haiku-4-5-20251001-v1:0", False, False),
])
def test_anthropic_model_capabilities_ignore_bedrock_prefix(model, native, omit):
    assert Anthropic._uses_native_structured_output(model) is native
    assert Anthropic._omit_temperature(model) is omit


async def test_invoke_keeps_single_blank_lines_in_system(monkeypatch):
    llm = Llm(model_kwargs={"default": {"model": "m"}})
    captured = {}

    async def run_tool_loop(messages, *args, **kwargs):
        captured["messages"] = messages
        return "ok"

    monkeypatch.setattr(llm, "_run_tool_loop", run_tool_loop)
    monkeypatch.setattr(llm, "_create_base_client", lambda **kwargs: None, raising=False)
    await llm.invoke([{"role": "user", "content": "hi"}], system="## A\n\nText\n\n\n\n## B")
    system = next(m["content"] for m in captured["messages"] if m["role"] == "system")
    assert system == "## A\n\nText\n\n## B"
