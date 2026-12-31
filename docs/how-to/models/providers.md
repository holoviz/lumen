# Choose models and providers

<div class="lumen-meta" markdown>
<span class="lumen-chip">:material-account-outline: Admin</span>
<span class="lumen-chip">:material-file-document-outline: flowdash.yaml</span>
</div>

<p class="lead">Configure one or more pydantic-ai models for Lumen's assistant on the command line, in <code>flowdash.yaml</code> or from Python, and let people switch models from the chat picker.</p>

!!! note "Before you start"
    You have Lumen installed and an API key for a hosted provider, or a local [Ollama](local-models.md) server running. Without a model configured, `lumen serve` serves dashboards and Data views with no assistant.

## Pick a provider

Lumen's assistant runs through [pydantic-ai](https://ai.pydantic.dev) and names every model as `<provider>:<model>`. The base install includes the OpenAI client, which covers OpenAI, Azure OpenAI, OpenRouter and Ollama's OpenAI-compatible server. Other cloud providers need their optional extra and API key.

=== "OpenAI"

    ```bash
    export OPENAI_API_KEY="sk-..."
    lumen serve https://datasets.holoviz.org/penguins/v1/penguins.csv \
      --agent-model openai:gpt-6-luna --show
    ```

=== "OpenRouter"

    ```bash
    export OPENROUTER_API_KEY="sk-or-..."
    lumen serve https://datasets.holoviz.org/penguins/v1/penguins.csv \
      --agent-model openrouter:openai/gpt-6-luna --show
    ```

=== "Anthropic"

    ```bash
    pip install 'lumen[ai-anthropic]'
    export ANTHROPIC_API_KEY="sk-ant-..."
    lumen serve https://datasets.holoviz.org/penguins/v1/penguins.csv \
      --agent-model anthropic:claude-sonnet-5-5 --show
    ```

=== "Google Gemini"

    ```bash
    pip install 'lumen[ai-google]'
    export GOOGLE_API_KEY="..."
    lumen serve https://datasets.holoviz.org/penguins/v1/penguins.csv \
      --agent-model google:gemini-3.8-flash --show
    ```

=== "Mistral"

    ```bash
    pip install 'lumen[ai-mistralai]'
    export MISTRAL_API_KEY="..."
    lumen serve https://datasets.holoviz.org/penguins/v1/penguins.csv \
      --agent-model mistral:mistral-large-latest --show
    ```

=== "Local (Ollama)"

    ```bash
    ollama pull gpt-oss:20b
    lumen serve https://datasets.holoviz.org/penguins/v1/penguins.csv \
      --agent-model ollama:gpt-oss:20b --show
    ```

OpenRouter lets you reach models from several vendors through one `OPENROUTER_API_KEY` using `openrouter:<vendor>/<model>`, such as `openrouter:openai/gpt-6-luna` or `openrouter:anthropic/claude-sonnet-5.5`.

| Provider | Model prefix | Install extra | Environment variable |
| --- | --- | --- | --- |
| OpenAI | `openai:<model>` | *(included)* | `OPENAI_API_KEY` |
| Azure OpenAI | `azure:<deployment>` | *(included)* | `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `OPENAI_API_VERSION` |
| OpenRouter | `openrouter:<vendor>/<model>` | *(included)* | `OPENROUTER_API_KEY` |
| Ollama (local) | `ollama:<model>` | *(included)* | *(none; optional `OLLAMA_BASE_URL` or `OLLAMA_HOST`)* |
| Anthropic | `anthropic:<model>` | `lumen[ai-anthropic]` | `ANTHROPIC_API_KEY` |
| Google Gemini | `google:<model>` | `lumen[ai-google]` | `GOOGLE_API_KEY` |
| Mistral | `mistral:<model>` | `lumen[ai-mistralai]` | `MISTRAL_API_KEY` |
| Groq | `groq:<model>` | `pydantic-ai-slim[groq]` | `GROQ_API_KEY` |
| AWS Bedrock | `bedrock:<model-id>` | `lumen[ai-bedrock]` | AWS credentials (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`) |

Any other model string accepted by pydantic-ai works with `--agent-model` once its provider package and credentials are installed.

## Offer several models in a picker

Repeat `--agent-model` (or separate entries with commas) to show a model picker below the chat input. Add `=Label` to give each model a short display name. The first model listed is the default, and each person's pick is remembered by their browser for later visits.

```bash
lumen serve https://datasets.holoviz.org/penguins/v1/penguins.csv \
  --agent-model openrouter:openai/gpt-6-luna=Luna \
  --agent-model ollama:gpt-oss:20b=Local \
  --agent-model anthropic:claude-sonnet-5-5=Sonnet
```

A model whose provider package or API key is missing still appears in the picker, disabled, with the reason under its name; keys are never shown. With a single model configured, Ask displays that model's name without a dropdown picker.

<figure class="lumen-figure" markdown>
![The Ask home page with the model picker open showing Luna marked as project default, Local for Ollama, and Sonnet listed disabled when its provider package or key is missing](../../assets/images/models/model-picker-light.webp#only-light){ .lumen-shot }
![The Ask home page with the model picker open showing Luna marked as project default, Local for Ollama, and Sonnet listed disabled when its provider package or key is missing](../../assets/images/models/model-picker-dark.webp#only-dark){ .lumen-shot }
<figcaption>Repeating <code>--agent-model id=Label</code> adds a model picker below the chat input and marks unavailable models with the reason.</figcaption>
</figure>

## Configure models in `flowdash.yaml`

For a shared project, list providers, models, group restrictions and monthly spend limits in the `ai:` section of `flowdash.yaml`. Reference API keys with `${VARIABLE}` rather than writing secrets into the file.

```yaml title="flowdash.yaml"
ai:
  default: openrouter:openai/gpt-6-luna
  providers:
    openrouter:
      api_key: ${OPENROUTER_API_KEY}
    ollama:
      base_url: http://127.0.0.1:11434
  models:
    - id: openrouter:openai/gpt-6-luna
      label: Luna
      offered_to: [assistant, explore]
      settings: {max_tokens: 1000}
      monthly_limit: 50
      person_limit: 5
    - id: ollama:gpt-oss:20b
      label: Local
      groups: [analysts]
```

If you pass both `--agent-model` (or `agent_model=` in Python) and an `ai:` section, the command-line or code models come first and set the default, while matching entries in `ai:` still apply their `offered_to`, `groups`, `settings` and spend limits. Admins can also add providers, store encrypted keys and edit models in the browser under **Admin > AI**, which writes to the same `ai:` section.

!!! note "Hosted document projects"
    In a project with a `documents:` section, every `--agent-model` must also be listed under `documents.assistant_models` in `flowdash.yaml`.

## Configure models from Python and notebooks

In an embedded FlowDash app, pass a model string or list of `id=Label` entries to `build_project_routes`:

```python
from lumen.flowdash.app import build_project_routes

routes, project = build_project_routes(
    ["penguins.csv"],
    agent_model=[
        "openrouter:openai/gpt-6-luna=Luna",
        "ollama:gpt-oss:20b=Local",
    ],
)
```

In a notebook or script, pass the same `provider:model` string to `.ask(...)` or set a session default with `lumen.notebook.configure`:

```python
import lumen
import lumen.notebook

lumen.notebook.configure(llm="openrouter:openai/gpt-6-luna")
answer = lumen.read("penguins.csv").ask("What is the mean body mass by species?")
```

## Default request settings

Lumen's assistant applies provider-appropriate defaults so interactive tool turns stay fast and bounded:

- **Reasoning off by default**: requests to OpenAI, Azure and Ollama send `openai_reasoning_effort: "none"`; other providers (including OpenRouter) send `thinking: False`. If a model requires reasoning, Lumen retries at low effort and raises its default output cap from `1000` to `8000` tokens automatically.
- **Prompt caching**: non-OpenAI providers such as Anthropic (directly or through OpenRouter) receive `cache: True` so pydantic-ai places cache breakpoints on tool definitions and conversation history.
- **Overrides**: set `settings: {temperature: ..., max_tokens: ..., timeout: ...}` on a model entry in `flowdash.yaml`, or pass `model_settings={...}` to `lumen.agent.create_agent(...)`.

## See also

- [Run on local models](local-models.md): set up Ollama, context length and local model benchmarks.
- [Evaluate the assistant](evaluate.md): replay scenarios and score models before rolling them out.
- [Install and run Lumen](../../get-started/install.md): install extras and run your first dataset.

!!! flowdash "In FlowDash's docs"
    Model menus, **Admin > AI**, encrypted keys (`FLOWDASH_SECRET_KEY`) and spend limits are managed by FlowDash. See [Enable the AI Agent](https://panel-extensions.github.io/panel-flowdash/how-to/enable-the-agent/) and [Project File Reference](https://panel-extensions.github.io/panel-flowdash/reference/project-file/#built-in-sections).
