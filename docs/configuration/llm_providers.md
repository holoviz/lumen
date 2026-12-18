# :material-cloud-circle: LLM Providers

Configure which AI model powers Lumen.

!!! tip "First time setup?"
    See the [Installation guide](../installation.md) for step-by-step instructions on setting up API keys and environment variables for each provider.

## Quick start

Set your API key and launch:

``` bash
export OPENAI_API_KEY="sk-..."
lumen-ai serve penguins.csv
```

Lumen auto-detects the provider from environment variables. Without a key it lists the options that need none, such as Kilo's free tier or a local Ollama server.

### Specify provider explicitly

To use a specific provider, pass the `--provider` flag:

``` bash
lumen-ai serve penguins.csv --provider anthropic
lumen-ai serve penguins.csv --provider google --model 'gemini-3.8-flash'
lumen-ai serve penguins.csv --provider kilo --model 'openai/gpt-5.4-mini'
lumen-ai serve penguins.csv --provider orcarouter --model 'orcarouter/auto'
lumen-ai serve penguins.csv --provider ollama --model 'qwen3.6:35b-a3b'
lumen-ai serve penguins.csv --provider mlx
```

For more CLI options, see the [CLI guide](../configuration/cli.md#configure-llm).

## Different models per agent

Give any agent its own model by adding its model type to `model_kwargs`:

``` py title="Different models per agent" hl_lines="4-5"
import lumen.ai as lmai

model_config = {
    "default": {"model": "gpt-6-luna"},   # Lumen's default and its cheapest OpenAI model
    "sql": {"model": "gpt-5.6-luna"},     # A different model just for SQLAgent
}

llm = lmai.llm.OpenAI(model_kwargs=model_config)
ui = lmai.ExplorerUI(data='penguins.csv', llm=llm)
ui.servable()
```

Agent names map to model types: `SQLAgent` → `"sql"`, `VegaLiteAgent` → `"vega_lite"`, etc.

## Track token usage and cost

LLM instances collect provider-reported token usage in `llm.usage`. Configure `usage_pricing` with USD rates per million tokens to estimate cost for each model; prices are not bundled with Lumen and must be kept current for your provider and account.

``` py title="Track usage for one request"
import asyncio

from lumen.ai.llm import OpenAI


async def main():
    llm = OpenAI(
        model_kwargs={"default": {"model": "gpt-6-luna"}},
        usage_pricing={
            "gpt-6-luna": {"input": 0.10, "cached": 0.01, "output": 0.50},
        },
    )
    with llm.capture_usage() as request_usage:
        await llm.invoke([{"role": "user", "content": "Say hello."}])

    print(request_usage.input_tokens, request_usage.output_tokens)
    print(request_usage.cached_tokens, request_usage.cost_usd)
    print(llm.usage.cost_usd)  # Total across calls made with this LLM instance


asyncio.run(main())
```

Set `OPENAI_API_KEY` before running this example. The `usage_pricing` keys must match the model names returned by the provider, including any provider prefix. Each model needs `input` and `output` rates; `cached` defaults to the input rate when omitted. For Anthropic, `cache_write` can price cache creation separately and also defaults to the input rate. Cached reads and writes are included in `input_tokens`; `cached_tokens` counts reads only. Inspect `request_usage.records` or `llm.usage.records` for individual responses and their model, token counts, and cost.

`llm.usage` aggregates the lifetime of that LLM instance. `llm.capture_usage()` creates a scoped collector for calls within the context, including calls from child async tasks; use separate contexts to attribute concurrent requests. A scope includes all provider calls made within it, such as tool rounds and structured-output retries. Consume a streaming response fully to receive its final usage report. If a provider does not return usage, no record is added. If a model has no pricing entry, its tokens are recorded but `cost_usd` is `None` for that record and for any collector containing it.

## Configure temperature

Lower temperature = more deterministic. Higher = more creative.

``` py title="Temperature by task" hl_lines="4 8"
model_config = {
    "sql": {
        "model": "gpt-4.1",
        "temperature": 0.1,  # Deterministic SQL
    },
    "chat": {
        "model": "gpt-5.4-mini",
        "temperature": 0.4,  # Natural conversation
    },
}
```

Recommended ranges: 0.1 (SQL) to 0.4 (chat).

### Disabling temperature

Some newer models (e.g. reasoning models) reject a `temperature` argument. Set `temperature=None` to omit it from requests entirely, falling back to the provider's own default:

``` py title="Omit temperature"
llm = lmai.llm.Anthropic(temperature=None)
```

This works on every provider. Local backends (MLX, Llama.cpp) fall back to their built-in sampler default when `None`.

## Supported providers

For installation and API key setup instructions, see the [Installation guide](../installation.md).

### Cloud providers

| Provider | Default Model | Popular Models |
|----------|---------------|----------------|
| **OpenAI** | `gpt-6-luna` | `gpt-5.6-luna`, `gpt-6-sol`, `gpt-5.4-nano` |
| **Anthropic** | `claude-haiku-4-5` | `claude-sonnet-4-6`, `claude-opus-4-6` |
| **Google** | `gemini-3.8-flash` | `gemini-3.6-flash`, `gemini-3.1-flash-lite` |
| **Mistral** | `mistral-small-latest` | `mistral-medium-latest`, `mistral-large-latest`, `ministral-14b-latest` |
| **Azure OpenAI** | `gpt-5.4-mini` | `gpt-5.4`, `gpt-5.4-nano` |
| **Azure Mistral** | `azureai` | `mistral-large`, `mistral-small` |
| **Groq** | `openai/gpt-oss-120b` | `openai/gpt-oss-20b`, `qwen/qwen3.8-27b` |

!!! warning "Reasoning Models Not Suitable for Dialog"
    Reasoning models that cannot turn reasoning off, such as `gpt-6.1-sol` and `gemini-3.1-pro-preview`, are **significantly slower** than standard models. They are designed for single, complex queries that require deep thinking, not interactive chat interfaces. For dialog-based applications like Lumen, use standard models for better user experience.

    The OpenAI default, `gpt-6-luna`, is a reasoning model. Chat completions rejects function tools while reasoning is active, so Lumen disables reasoning for it and keeps it as fast as a standard model. To use reasoning with function tools, switch to the responses API: `lmai.llm.OpenAI(api="responses")`. Some models, such as `gpt-6.1-sol`, cannot disable reasoning and only work with the responses API.

### Local providers

| Provider | Default Model | Description |
|----------|---------------|-------------|
| **Ollama** | `qwen3.5:9b` | External service; requires `ollama pull` to manage and run models. |
| **Llama.cpp** | `unsloth/Qwen3.5-9B-GGUF` | Embedded runner; automatically downloads GGUF models from HuggingFace. |
| **MLX** | `mlx-community/Qwen3.5-9B-MLX-4bit` | Apple Silicon native; runs models in-process via Metal GPU or connects to `mlx_lm.server`. |
| **AI Navigator** | `server-model` | Desktop GUI; provides a local OpenAI-compatible API once the API server is started. |

**Recommended local models:**

- **Default, runs on most machines:** `qwen3.5:9b`
- **Larger machines:** `qwen3.6:35b-a3b`, `qwen3.8:27b`, `gemma4:26b`, `gpt-oss:20b`
- **Coding:** `qwen3-coder:30b`
- **Reasoning:** `nemotron-3.5-lightning:30b`

### Codex CLI and Claude Code

Use a locally authenticated Codex CLI or Claude Code CLI as Lumen's LLM
provider. This lets an individual user run Lumen with an existing CLI
subscription, without supplying an API key to Lumen.

Before starting Lumen, install the relevant CLI, make sure its executable is
on your `PATH`, and sign in to it once:

``` bash title="Codex CLI"
codex login
```

``` bash title="Claude Code"
claude auth login
```

Start Lumen without loading any data:

``` bash title="Codex CLI"
lumen-ai serve --provider codex-cli
```

``` bash title="Claude Code CLI"
lumen-ai serve --provider claude-code
```

The CLI's configured default model is used unless you select one explicitly.
For example, Claude Code provides a stable `sonnet` alias:

``` bash
lumen-ai serve --provider claude-code --model sonnet
```

The same `--model` option accepts model identifiers available to the
authenticated Codex CLI account.

To start with a dataset, add its path before the provider arguments:

``` bash
lumen-ai serve penguins.csv --provider codex-cli
lumen-ai serve penguins.csv --provider claude-code
```

Or configure them in Python with `lmai.llm.CodexCli` and `lmai.llm.ClaudeCode`:

``` py title="CodexCli and ClaudeCode in Python"
llm = lmai.llm.CodexCli()
# or
llm = lmai.llm.ClaudeCode(model_kwargs={"default": {"model": "sonnet"}})
```

!!! warning "Local development only"
    The server process launches a command-line agent for every LLM request. Do
    not expose this configuration as a public or multi-user Lumen deployment.
    Codex runs with its `read-only` sandbox and Claude Code uses `dontAsk`
    permission mode by default with built-in tools disabled (`--tools ""`).
    Claude Code can use up to three turns per Lumen request (`max_turns=3`).
    The providers collect a completed response rather than streaming tokens, and
    do not yet expose Lumen function tools to the coding CLIs.

### GitHub Copilot CLI

Use a locally authenticated GitHub Copilot CLI as Lumen's LLM provider. It
works with any Copilot plan, including Copilot Free.

Install the CLI, make sure `copilot` is on your `PATH`, and sign in once:

``` bash
copilot login
```

Start Lumen with it, with or without a dataset:

``` bash
lumen-ai serve --provider copilot-cli
lumen-ai serve penguins.csv --provider copilot-cli
```

Or instantiate `lmai.llm.CopilotCli` in Python:

``` py title="CopilotCli in Python"
llm = lmai.llm.CopilotCli()
```

Copilot picks the model by default. Lumen then keeps one Copilot process
running and sends every request to it, which avoids several seconds of CLI
startup per request. If your plan lets you choose a model, pass a name listed
by `copilot help config` with `--model`; Lumen then starts the CLI once per
request, which is slower. Plans limited to automatic model selection, such as
Copilot Free, only accept `--model auto`; any other name fails with
`Model ... from --model flag is not available`.

!!! warning "Local development only"
    Lumen runs each request in a fresh temporary directory and starts Copilot
    with every tool disabled, so it can only answer in text: it cannot run shell
    commands, read or write files, fetch URLs, or call MCP servers, and it skips
    instruction files such as `AGENTS.md`. Each Lumen question makes several
    Copilot requests (seven to ten for a query and a chart), and each one counts
    against your plan's Copilot usage allowance, which is small on Copilot
    Free. Copilot keeps a copy of every prompt under `~/.copilot/session-state`,
    and Lumen does not disable any hooks or plugins you have configured for
    Copilot.

### Antigravity CLI

Use a locally authenticated Google Antigravity CLI (`agy`) as Lumen's LLM
provider. Requests count against your Antigravity account's usage limits.

Install the CLI, then run `agy` once and sign in with your Google account:

``` bash
curl -fsSL https://antigravity.google/cli/install.sh | bash
agy
```

Start Lumen with it, with or without a dataset:

``` bash
lumen-ai serve --provider antigravity-cli
lumen-ai serve penguins.csv --provider antigravity-cli
```

Or instantiate `lmai.llm.AntigravityCli` in Python:

``` py title="AntigravityCli in Python"
llm = lmai.llm.AntigravityCli()
```

Lumen uses `gemini-3.8-flash-low` by default, a low-cost Flash model and the
fastest one in testing: a penguins query and chart took about 40 seconds,
compared with about 90 seconds using Antigravity's own default. Run
`agy models` to list the other models you can pass with `--model`.

!!! warning "Local development only"
    Each request runs in a fresh temporary directory, and Lumen keeps one `agy`
    process started ahead of time so the next request does not wait for the CLI
    to start. In this mode Antigravity blocks shell commands, reading and
    writing files, fetching URLs and the browser, but it can still run web
    searches, so text from your prompt or data may be sent to Google Search. If
    the model reaches for a blocked tool, the request fails with an error that
    names the tool. Any `permissions.allow` rules in
    `~/.gemini/antigravity-cli/settings.json` also apply to Lumen's requests.

!!! tip "Small models (<= 8B)"
    Models with 8B parameters or fewer likely need [`--code-execution prompt`](cli.md#common-flags) to successfully create reliable Vega-Lite specifications.

    !!! warning "Security"
        Setting `--code-execution` uses Python's `exec` function to run LLM-generated code locally. **This is insecure** as the model could generate and execute malicious code. Only use this with trusted models and in secure environments.

### Router / Gateway providers

| Provider | Default Model | Description |
|----------|---------------|-------------|
| **Kilo** | `kilo-auto/free` | OpenAI-compatible gateway providing access to models from OpenAI, Anthropic, Google, Meta, Mistral, and more through a single API key. |
| **OpenRouter** | `openai/gpt-6-luna` | OpenAI-compatible gateway providing access to models from OpenAI, Anthropic, Google, Meta, Mistral, and more through a single API key. |
| **OrcaRouter** | `orcarouter/auto` | OpenAI-compatible gateway providing access to models from OpenAI, Anthropic, Google, DeepSeek, and more through a single API key, with automatic routing and failover. |
| **AWS Bedrock** | `us.anthropic.claude-haiku-4-5-20251001-v1:0` | Enterprise gateway providing access to models from Anthropic, Amazon, Qwen, DeepSeek, and more. |
| **LiteLLM** | `gpt-5.4-mini` | Unified router to access 100+ models across all supported LLM providers. |
| **AI Catalyst** | `ai_catalyst` | Enterprise model server; provides access to validated, governed open-source models. |

**AWS Bedrock options:**

- **AnthropicBedrock** - Optimized for Claude models using Anthropic's SDK
- **Bedrock** - Universal access to all Bedrock models (Claude, Llama, Mistral, Titan, etc.)

### Kilo

Kilo provides an OpenAI-compatible API for routing requests to models from multiple providers.

``` py title="Kilo configuration"
import lumen.ai as lmai

llm = lmai.llm.Kilo(
    model_kwargs={
        "default": {"model": "kilo-auto/free"},
        "sql": {"model": "anthropic/claude-sonnet-4.6"},
        "vega_lite": {"model": "openai/gpt-5.4-mini"},
    }
)

ui = lmai.ExplorerUI(data='penguins.csv', llm=llm)
ui.servable()
```

### OpenRouter

OpenRouter provides an OpenAI-compatible API for routing requests to models from multiple providers.

``` py title="OpenRouter configuration"
import lumen.ai as lmai

llm = lmai.llm.OpenRouter(
    model_kwargs={
        "default": {"model": "openai/gpt-6-luna"},
        "sql": {"model": "deepseek/deepseek-v4-pro-0813"},
        "vega_lite": {"model": "qwen/qwen3.8-flash"},
    }
)

ui = lmai.ExplorerUI(data='penguins.csv', llm=llm)
ui.servable()
```

### OrcaRouter

OrcaRouter provides an OpenAI-compatible API for routing requests to models from multiple providers. Use `orcarouter/auto` to let OrcaRouter pick the cheapest live model, or name a specific model.

``` py title="OrcaRouter configuration"
import lumen.ai as lmai

llm = lmai.llm.OrcaRouter(
    model_kwargs={
        "default": {"model": "orcarouter/auto"},
        "sql": {"model": "anthropic/claude-sonnet-5.5"},
        "vega_lite": {"model": "google/gemini-3.1-pro-preview"},
    }
)

ui = lmai.ExplorerUI(data='penguins.csv', llm=llm)
ui.servable()
```

## Advanced configuration

### API keys

Each provider has three ways to supply an API key, resolved in this order:

1. **`api_key` param** — pass it directly at instantiation
2. **`api_key_env_var`** — a class variable naming the environment variable to read from; defaults to the value from `PROVIDER_ENV_VARS` for that provider
3. **`PROVIDER_ENV_VARS`** — the module-level dict that is the source of truth for env var names; changing it updates both `api_key_env_var` defaults and `get_available_llm()` auto-detection

``` py title="Pass api_key directly (highest priority)"
llm = lmai.llm.OpenAI(api_key="sk-...")
```

``` py title="Set via environment variable (default behaviour)"
import os
os.environ["OPENAI_API_KEY"] = "sk-..."
llm = lmai.llm.OpenAI()  # api_key is auto-populated from OPENAI_API_KEY
```

If your key is stored under a different environment variable name, there are
three ways to override it:

``` py title="1. Override on the class"
lmai.llm.OpenAI.api_key_env_var = "MY_OPENAI_KEY"
llm = lmai.llm.OpenAI()  # now reads from MY_OPENAI_KEY
```

``` py title="2. Override on a subclass"
class MyOpenAI(lmai.llm.OpenAI):
    api_key_env_var = "MY_OPENAI_KEY"

llm = MyOpenAI(model_kwargs={"default": {"model": "gpt-5.4-mini"}})
```

``` py title="3. Override the module-level PROVIDER_ENV_VARS dict"
import lumen.ai.llm as llm_module

llm_module.PROVIDER_ENV_VARS["openai"] = "MY_OPENAI_KEY"
```

Option 3 also affects `get_available_llm()`, which uses `PROVIDER_ENV_VARS` to
auto-detect which provider to use at startup.

!!! note
    `api_key_env_var` is a plain class variable, not a param. It must be set at
    the **class** level — changing it on an instance has no effect, because
    `models()` is a classmethod and resolves it from the class.

The default values for each provider are:

| Provider | Default `api_key_env_var` |
|----------|---------------------------|
| `OpenAI` | `OPENAI_API_KEY` |
| `OpenRouter` | `OPENROUTER_API_KEY` |
| `OrcaRouter` | `ORCAROUTER_API_KEY` |
| `Anthropic` | `ANTHROPIC_API_KEY` |
| `Google` | `GEMINI_API_KEY` |
| `MistralAI` | `MISTRAL_API_KEY` |
| `AzureOpenAI` / `AzureMistralAI` | `AZUREAI_ENDPOINT_KEY` |
| `Bedrock` / `AnthropicBedrock` | `AWS_ACCESS_KEY_ID` |
| `AICatalyst` | `AI_CATALYST_API_KEY` |
| `Groq` | `GROQ_API_KEY` |
| `Kilo` | `KILO_API_KEY` |
| `Ollama`, `LlamaCpp`, `MLX`, `AINavigator` | *(none required)* |
| `CodexCli`, `ClaudeCode`, `CopilotCli`, `AntigravityCli` | *(none required; uses local CLI login)* |

### Checking available models

`models()` is a classmethod you can call directly to inspect what models are
available from a provider without instantiating the LLM:

``` py title="Check available models"
print(lmai.llm.OpenAI.models())
# {'gpt-5.4-mini', 'gpt-4.1', 'gpt-4.1-nano', ...}

print(lmai.llm.Anthropic.models())
# {'claude-haiku-4-5', 'claude-sonnet-4-6', 'claude-opus-4-6', ...}

print(lmai.llm.OpenRouter.models())
# {'openai/gpt-6-luna', 'qwen/qwen3.8-flash', 'z-ai/glm-5.3-flash', ...}
```

Providers that don't support listing models (e.g. `AzureOpenAI`, `LiteLLM`) return
an empty set.

If you implement a custom provider subclass, override `models()` to support it:

``` py title="Custom provider with models()"
class MyProvider(lmai.llm.Llm):
    api_key_env_var = "MY_PROVIDER_API_KEY"

    @classmethod
    def models(cls) -> set[str]:
        import requests
        api_key = os.environ.get(cls.api_key_env_var)
        if not api_key:
            return set()
        resp = requests.get("https://my-provider.com/models",
                            headers={"Authorization": f"Bearer {api_key}"})
        return {m["id"] for m in resp.json()["data"]}
```

### Custom endpoints

Override default API endpoints:

``` py title="Custom endpoint"
llm = lmai.llm.OpenAI(
    api_key='...',
    endpoint='https://your-custom-endpoint.com/v1'
)
```

### Managed Identity (Azure)

Use Azure Active Directory authentication:

``` py title="Azure Managed Identity"
from azure.identity import DefaultAzureCredential, get_bearer_token_provider

token_provider = get_bearer_token_provider(
    DefaultAzureCredential(),
    "https://cognitiveservices.azure.com/.default"
)

llm = lmai.llm.AzureOpenAI(
    api_version="2024-02-15-preview",
    endpoint="https://your-resource.openai.azure.com/",
    model_kwargs={
        "default": {
            "model": "gpt-5.4-mini",  # your Azure deployment name
            "azure_ad_token_provider": token_provider
        }
    }
)
```

### Choosing models for Azure OpenAI

Unlike `OpenAI`, `AzureOpenAI` cannot list available models dynamically (`AzureOpenAI.models()` returns an empty set), and the `"model"` field in `model_kwargs` must match your **Azure deployment name**.

**Recommended deployments:**

- **`gpt-5.4-mini`** (default for `default`) — Best balance of speed and cost for general routing, chat, and orchestration.
- **`gpt-5.4`** (default for `edit`, also recommended for `sql`, `vega_lite`, and `analysis`) — Stronger reasoning for complex SQL queries, visualization specs, and error recovery.
- **`gpt-5.4-nano`** — Lightweight option for simple, low-latency tasks.

``` py title="Configure Azure deployments by task"
llm = lmai.llm.AzureOpenAI(
    endpoint="https://your-resource.openai.azure.com/",
    api_version="2024-02-15-preview",
    model_kwargs={
        "default": {"model": "my-gpt-5-4-mini-deployment"},
        "sql": {"model": "my-gpt-5-4-deployment"},
        "edit": {"model": "my-gpt-5-4-deployment"},
    },
)
```

**Model requirements and limitations:**

- **Tool/function calling support:** `AzureOpenAI` defaults to `Mode.TOOLS`, so your deployed model must support function calling and structured outputs.
- **Avoid `gpt-5.6` and `gpt-6` deployments:** Those models reject function tools on Chat Completions unless `reasoning_effort="none"` is set, which Lumen only applies automatically for the direct `OpenAI` provider.
- **Fixed temperature (`1`):** `AzureOpenAI` locks `temperature=1` so reasoning deployments that reject custom temperature values do not raise HTTP 400 errors.

### Prompt caching (Anthropic)

`Anthropic` caches the static prefix of each request (`tools` → `system` → `messages`) so repeated context isn't reprocessed, lowering latency and input-token cost. It is controlled by the `cache` parameter:

``` py title="Prompt caching"
llm = lmai.llm.Anthropic(cache="5m")  # default; also "1h" or None to disable
```

- `"5m"` (default) — 5-minute cache; refreshes for free on each hit.
- `"1h"` — 1-hour cache; costs more on write, useful for slower-cadence sessions.
- `None` — disabled.

!!! note
    Caching only applies above a model-specific minimum prefix length (4,096 tokens for the default `claude-haiku-4-5`); shorter prefixes are silently not cached. `AnthropicBedrock` ignores this setting, since AWS Bedrock does not support automatic caching.

### Fallback models (LiteLLM)

Automatically retry with backup models if primary fails:

``` py title="Fallback configuration"
llm = lmai.llm.LiteLLM(
    model_kwargs={
        "default": {"model": "gpt-5.4-mini"}
    },
    fallback_models=[
        "gpt-5.4-nano",
        "anthropic/claude-haiku-4-5",
        "gemini/gemini-3.8-flash"
    ]
)
```

### Remote Ollama server

Connect to Ollama running on another machine, either by setting `OLLAMA_HOST=your-server:11434` or by passing the endpoint:

``` py title="Remote Ollama"
llm = lmai.llm.Ollama(
    endpoint='http://your-server:11434/v1',
    model_kwargs={"default": {"model": "qwen3.6:35b-a3b"}}
)
```

### AI Navigator (Local)

Connect to [Anaconda AI Navigator](https://www.anaconda.com/products/ai-navigator) running on your machine:

``` py title="AI Navigator"
llm = lmai.llm.AINavigator()
```

By default, it uses `http://localhost:8080/v1`.

### MLX (Apple Silicon)

Run models natively on Apple Silicon Macs using the [MLX](https://github.com/ml-explore/mlx-lm) framework. Requires `pip install mlx-lm`.

**Two modes of operation:**

=== "Server mode (default)"

    Connect to a running `mlx_lm.server`:

    ``` bash title="Start the server"
    mlx_lm.server \
      --model mlx-community/Qwen3.5-9B-MLX-4bit \
      --port 8080 \
      --max-tokens 8192 \
      --chat-template-args '{"enable_thinking":false}'
    ```

    ``` py title="Connect from Lumen"
    llm = lmai.llm.MLX(
        endpoint="http://localhost:8080/v1",
        model_kwargs={"default": {"model": "mlx-community/Qwen3.5-9B-MLX-4bit"}},
    )
    ```

=== "In-process mode"

    Load the model directly — no server needed:

    ``` py title="In-process inference"
    llm = lmai.llm.MLX(
        endpoint=None,  # disables server mode
        model_kwargs={"default": {"model": "mlx-community/Qwen3.5-9B-MLX-4bit"}},
    )
    ```

    The model is downloaded from HuggingFace on first use and cached.

**Key parameters:**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `endpoint` | `http://localhost:8080/v1` | Set to `None` for in-process mode |
| `enable_thinking` | `False` | Enable model reasoning/thinking mode |
| `max_tokens` | `8192` | Max tokens per response (per-request, does not change server defaults) |
| `temperature` | `0.4` | Sampling temperature (per-request, does not change server defaults) |
| `chat_template_kwargs` | `{}` | Extra args for `apply_chat_template` (in-process mode only) |

**Recommended models for Apple Silicon:**

| Memory | Model | Size |
|--------|-------|------|
| 16 GB | `mlx-community/Qwen3.5-9B-MLX-4bit` | ~5 GB |
| 32 GB | `mlx-community/Qwen3.8-27B-4bit` | ~16 GB |
| 64 GB+ | `mlx-community/Qwen3.6-35B-A3B-4bit` | ~20 GB |

!!! tip "Server mode vs in-process"
    Server mode keeps the model loaded between requests and supports multiple clients. In-process mode is simpler (no separate terminal) but loads the model into your Python process.

### AI Catalyst (Enterprise)

Connect to [Anaconda AI Catalyst](https://www.anaconda.com/platform/ai-catalyst) running on your company's infrastructure:

``` py title="AI Catalyst"
# Requires AI_CATALYST_BASE_URL and AI_CATALYST_API_KEY env vars
llm = lmai.llm.AICatalyst()
```

Or configure explicitly:

``` py title="Explicit AI Catalyst"
llm = lmai.llm.AICatalyst(
    endpoint='https://your-company.anacondaconnect.com/api/v1/model-servers/your-server/v1',
    api_key='...'
)
```

## Model types

Agent class names convert to model types automatically:

| Agent | Model type |
|-------|------------|
| SQLAgent | `sql` |
| VegaLiteAgent | `vega_lite` |
| DeckGLAgent | `deckgl` |
| hvPlotAgent | `hv_plot` |
| ChatAgent | `chat` |
| AnalysisAgent | `analysis` |
| (others) | `default` |

Conversion rule: remove "Agent" suffix, convert to snake_case.

Additional model types:

- `edit` - Used when fixing errors
- `ui` - Used for UI initialization

## Model string formats

Different providers use different model string formats:

- **OpenAI**: `"gpt-6-luna"`, `"gpt-5.6-luna"`, `"gpt-6-sol"`, `"gpt-5.4-nano"`
- **Anthropic**: `"claude-haiku-4-5"`, `"claude-sonnet-4-6"`, `"claude-opus-4-6"`
- **OpenRouter**: `"openai/gpt-6-luna"`, `"qwen/qwen3.8-flash"`, `"z-ai/glm-5.3-flash"`, `"deepseek/deepseek-v4.1-flash"`
- **OrcaRouter**: `"orcarouter/auto"`, `"openai/gpt-6.1-sol"`, `"anthropic/claude-sonnet-5.5"`, `"deepseek/deepseek-v4.1-flash"`
- **Google**: `"gemini-3.8-flash"`, `"gemini-3.1-flash-lite"`
- **Mistral**: `"mistral-large-latest"`, `"mistral-small-latest"`
- **Azure**: `"your-deployment-name"` (use your Azure deployment name)
- **Bedrock**: `"us.anthropic.claude-haiku-4-5-20251001-v1:0"`, `"us.anthropic.claude-sonnet-4-6"`, `"us.amazon.nova-2-lite-v1:0"`
- **LiteLLM**: `"gpt-5.4-mini"` (OpenAI), `"anthropic/claude-sonnet-4-6"` (Anthropic), `"gemini/gemini-3.8-flash"` (Google)

For OpenRouter, OrcaRouter and LiteLLM, use the `provider/model` format for routed models.

## Troubleshooting

**"API key not found"** - Set environment variable or pass `api_key=` in Python.

**Wrong model used** - Model type names must be snake_case: `"sql"` not `"SQLAgent"`.

**High costs** - Use `gpt-5.4-mini` or `claude-haiku-4-5` for `default`, reserve `gpt-5.4` or `claude-sonnet-4-6` for critical tasks (`sql`, `vega_lite`, `analysis`).

**Slow responses** - Local models are slower than cloud APIs. Use cloud providers when speed matters.

**AWS credentials not found** - For Bedrock, ensure AWS credentials are configured. See [Installation guide](../installation.md#router-multi-provider).

## Best practices

**Use efficient models elsewhere:**

- `default` - Simple tasks work well with `gpt-5.4-mini` or `claude-haiku-4-5`
- `chat` - Conversation works with smaller models

**Avoid reasoning models in dialog interfaces:**

- Reasoning models (`o1`, `o1-mini`, `gemini-3.0-pro`) are **significantly slower**
- They're designed for single, complex queries, not interactive chat
- For Lumen's dialog interface, use standard models (`mistral-small-latest`, `gpt-5.4-mini`, `claude-sonnet-4-6`)
- Reserve reasoning models for batch processing or one-off complex analyses

**Set temperature by task:**

- 0.1 for SQL (deterministic)
- 0.3-0.4 for analysis and chat
- 0.5-0.7 for creative tasks

**Test before deploying:**

- Different models behave differently. Test with real queries.
