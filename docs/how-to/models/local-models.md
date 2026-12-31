# Run on local models

<div class="lumen-meta" markdown>
<span class="lumen-chip">:material-account-outline: Admin</span>
<span class="lumen-chip">:material-server-outline: Ollama</span>
</div>

<p class="lead">Run Lumen's assistant on open-weight models served by Ollama on your own machine, so no data leaves it and no API key is needed.</p>

!!! note "Before you start"
    You have [Ollama](https://ollama.com) installed on a machine with enough GPU memory for a tool-calling model (12 GB or more for `gpt-oss:20b`, 24 GB for `qwen3.6:35b-a3b`). Local models are slower than hosted ones and get more requests wrong; check [How well they work](#how-well-they-work) before picking one.

## Set up Ollama and context length

Install Ollama, pull a model that can call tools and start the server with at least a 16,384-token context:

```bash
ollama pull gpt-oss:20b
OLLAMA_CONTEXT_LENGTH=32768 ollama serve
```

The assistant's requests take 8,000 to 11,000 tokens, and a model that reasons may answer with several thousand more, so it needs a context of at least 16,384 tokens. Ollama picks the context from your GPU's memory: 32,768 tokens with 24 GB or more, but only 4,096 below that, and it cuts a longer prompt without saying so.

Set `OLLAMA_CONTEXT_LENGTH` (or `num_ctx` in a Modelfile) to 16,384 or more. Lumen reads the loaded context length from Ollama's `/api/ps` endpoint and stops with an error explaining how to raise it when it is too small, rather than working from a prompt missing its instructions.

## Serve Lumen on a local model

Name the model with the `ollama:` prefix:

```bash
lumen serve penguins.csv --agent-model ollama:gpt-oss:20b
```

The assistant talks to the server at `$OLLAMA_BASE_URL`, else `$OLLAMA_HOST` as Ollama's own client reads it, else `http://127.0.0.1:11434`. A server on another machine is named the same way, for example `OLLAMA_BASE_URL=http://gpu-box:11434`.

Local and hosted models can be offered side by side in the model picker:

```bash
lumen serve penguins.csv \
  --agent-model ollama:gpt-oss:20b=Local \
  --agent-model openrouter:openai/gpt-6-luna=Luna
```

In a project file, the `ai:` section lists the models and its `providers` block sets the server URL:

```yaml title="flowdash.yaml"
ai:
  default: ollama:gpt-oss:20b
  providers:
    ollama:
      base_url: http://gpu-box:11434
  models:
    - id: ollama:gpt-oss:20b
      label: Local
```

From Python, `lumen.agent.create_agent("ollama:gpt-oss:20b")` builds the assistant on the same local model.

## What the assistant does differently

- **Reasoning budget**: Lumen asks the model to keep reasoning off (`openai_reasoning_effort: "none"`), as it does for OpenAI models. Models that always reason, such as `gpt-oss`, run at their lowest effort, and Lumen raises the output cap to 8,000 tokens to leave room for it.
- **Malformed tool-call recovery**: When a model writes tool-call arguments that are not valid JSON, Ollama normally refuses the whole response. For an `ollama:` model configured on the command line or through `create_agent`, Lumen intercepts that error and hands the malformed call back to the model so pydantic-ai can ask it to fix its arguments, instead of ending the turn. A model configured only through the project file's `ai:` section does not get this recovery yet.

## Evaluate a local model

The assistant's scenarios run on a local model with the same runner as a hosted one. Write recordings to a separate directory so they do not overwrite the repository's cassettes:

```bash
pixi run -e evals python -m lumen.agent.scenarios --live \
  --model ollama:gpt-oss:20b \
  --cassettes runs/gpt-oss \
  --themes \
  --output runs/gpt-oss.json \
  --diff tests/evals/scenarios/baseline.json
```

The local eval suite takes `--provider ollama` with the default FlowDash subject:

```bash
pixi run -e evals python -m tests.evals \
  --subject flowdash \
  --provider ollama \
  --model gpt-oss:20b
```

See [Evaluate the assistant](evaluate.md) for how to read the scenario tables and compare runs.

## How well they work

On the assistant's 44 scenarios (45 turns of dashboard building and editing), on one 24 GB GPU (Titan RTX) with Ollama 0.40.22 and a 32,768-token context:

| Model | Did what was asked | Partly | Not | Output speed | Whole suite |
| --- | ---: | ---: | ---: | --- | --- |
| `openai/gpt-6-luna` (hosted, for comparison) | 40 | 4 | 1 | | |
| `qwen3.6:35b-a3b` | 29 | 11 | 5 | about 100 tokens/s | about 8 minutes |
| `gpt-oss:20b` | 27 | 11 | 7 | about 95 tokens/s | about 7 minutes |
| `devstral-small-2:24b` | 7 | 1 | 37 | about 35 tokens/s | about 17 minutes |

Both `qwen3.6` and `gpt-oss` filter, retitle and lay out dashboards well, and miss more often on numbers that take judgement about the data (such as units or which table holds a value) and on using the project's metrics instead of writing their own SQL. `gpt-oss` occasionally writes nested tool arguments with a missing closing brace; Lumen asks it to fix them, though edits to a chart's encoding still sometimes run out of retries. `devstral-small-2` is not usable through Ollama 0.40.22: the model emits valid tool calls, but Ollama's parser for its chat template drops them and returns an empty answer. At 4-bit quantization, `qwen3.6` needs about 22 GB and spills a few layers to CPU on a 24 GB card, while `gpt-oss` fits in 12 GB.

## See also

- [Choose models and providers](providers.md): combine local models with hosted providers in the model picker or `flowdash.yaml`.
- [Evaluate the assistant](evaluate.md): replay scenarios, run document evals and compare runs.

!!! flowdash "In FlowDash's docs"
    Ollama server settings in **Admin > AI** and model selection rules are documented in FlowDash. See [Enable the AI Agent](https://panel-extensions.github.io/panel-flowdash/how-to/enable-the-agent/) and [Project File Reference](https://panel-extensions.github.io/panel-flowdash/reference/project-file/#built-in-sections).
