# :material-desktop-tower: Running with local models

The FlowDash assistant runs on open-weight models served by [Ollama](https://ollama.com) on your own machine, so no data leaves it and no API key is needed. Local models are slower than hosted ones and get more requests wrong; see [How well they work](#how-well-they-work) before picking one.

## Set up Ollama

Install Ollama, pull a model that can call tools and start the server:

``` bash
ollama pull gpt-oss:20b
OLLAMA_CONTEXT_LENGTH=32768 ollama serve
```

The assistant's requests take 8,000 to 11,000 tokens, and a model that reasons may answer with several thousand more, so it needs a context of at least 16,384 tokens. Ollama picks the context from your GPU's memory: 32,768 tokens with 24 GB or more, but only 4,096 below that, and it cuts a longer prompt without saying so. Set `OLLAMA_CONTEXT_LENGTH` (or `num_ctx` in a Modelfile) to 16,384 or more. The assistant reads the context the server loaded the model with and stops with an error that says so when it is too small, rather than working from a prompt missing its instructions.

## Serve FlowDash on a local model

Name the model with the `ollama:` prefix:

``` bash
lumen serve penguins.csv --flowdash --agent-model ollama:gpt-oss:20b
```

The assistant talks to the server at `$OLLAMA_BASE_URL`, else `$OLLAMA_HOST` as Ollama's own client reads it, else `http://127.0.0.1:11434`. A server on another machine is named the same way, e.g. `OLLAMA_BASE_URL=http://gpu-box:11434`. Local and hosted models can be offered side by side in the model picker:

``` bash
lumen serve penguins.csv --flowdash \
  --agent-model ollama:gpt-oss:20b=Local \
  --agent-model openrouter:openai/gpt-6-luna=Luna
```

In a project file, the `ai:` section lists the models and its `providers` take the server's URL:

``` yaml
ai:
  default: ollama:gpt-oss:20b
  providers:
    ollama:
      base_url: http://gpu-box:11434
  models:
    - id: ollama:gpt-oss:20b
```

From Python, `lumen.agent.create_agent("ollama:gpt-oss:20b")` builds the assistant on the same model.

## What the assistant does differently

- It asks the model to keep reasoning off (`reasoning_effort: none`), as it does for hosted models. Models that always reason, such as gpt-oss, reason at their lowest effort, and the assistant gives their answers room for it.
- When the model writes a tool call whose arguments are not valid JSON, Ollama refuses the whole response. For a model named with `ollama:`, on the command line or in `create_agent`, the assistant hands the call back to the model with the parse error, as it does any malformed call, instead of ending the turn. A model the project file's `ai:` section configures does not get this yet.

## Evaluating a local model

The assistant's scenarios run on a local model with the same runner as on a hosted one. Write the recordings to a directory of their own so they do not replace the recorded cassettes:

``` bash
python -m lumen.agent.scenarios --live --model ollama:gpt-oss:20b \
  --cassettes runs/gpt-oss --themes --output runs/gpt-oss.json \
  --diff tests/evals/scenarios/baseline.json
```

The eval suites take `--provider ollama` with the FlowDash subject:

``` bash
python -m tests.evals --subject flowdash --provider ollama --model gpt-oss:20b
```

## How well they work

On the assistant's 44 scenarios (45 turns of dashboard building and editing), on one 24 GB GPU (Titan RTX) with Ollama 0.40.22 and a 32,768-token context:

| Model | Did what was asked | Partly | Not | Output speed | Whole suite |
| --- | --- | --- | --- | --- | --- |
| `openai/gpt-6-luna` (hosted, for comparison) | 40 | 4 | 1 | | |
| `qwen3.6:35b-a3b` | 29 | 11 | 5 | about 100 tokens/s | about 8 minutes |
| `gpt-oss:20b` | 27 | 11 | 7 | about 95 tokens/s | about 7 minutes |
| `devstral-small-2:24b` | 7 | 1 | 37 | about 35 tokens/s | about 17 minutes |

Both qwen3.6 and gpt-oss filter, retitle and lay out dashboards well, and miss more often on numbers that take judgement about the data, such as units or which table holds a value, and on using the project's metrics instead of writing their own SQL. gpt-oss now and then writes nested tool arguments with a closing brace missing; the assistant asks it to fix them, but edits to a chart's encoding still sometimes run out of attempts. devstral-small-2 is not usable through Ollama 0.40.22: the model writes correct tool calls, but Ollama's parser for its chat template drops them and returns an empty answer. qwen3.6 at 4 bits needs about 22 GB and runs a few layers on the CPU on a 24 GB card; gpt-oss fits in 12 GB.
