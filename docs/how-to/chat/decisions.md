# Decide over the rows of a table

<div class="lumen-meta" markdown>
<span class="lumen-chip">:material-account-outline: Builder · Developer</span>
<span class="lumen-chip">:material-scale-balance: flowdash.yaml · lumen.decision_models</span>
</div>

<p class="lead">Answer closed yes/no, multiple-choice and scored questions about each row of a table with calibrated probabilities, from Python or inside a FlowDash Decide node.</p>

!!! note "Before you start"
    Set `OPENROUTER_API_KEY` to use `OpenRouterDecisionModel` (no extra package required), or install `pip install 'lumen[ai-typesafe]'` and set `TYPESAFE_API_KEY` to use TypeSafe's `Jev` SDK directly. This API is experimental.

## Ask closed questions with a decision model

A decision model answers structured questions about a state (such as a support ticket or a row of a DataFrame) with calibrated probabilities instead of free text. Lumen provides three question types:

| Question | Answer fields |
| --- | --- |
| `Noul(instructions=..., criteria=None)` | `noul`: probability that the statement is true (`0` to `1`). |
| `Choice(instructions=..., criteria={option: description})` | `choice`: likeliest option, plus `probabilities` per option and `confidence`. |
| `Score(instructions=..., criteria=[level, ...])` | `score`: expected level starting at `0`, plus `probabilities` per level, `legend` and `confidence`. |

`instructions` is optional whenever `criteria` already states what is being asked. Pass all questions about the same state in one `invoke` call so they share a single request, and call `await model.aclose()` when finished to release the HTTP client:

```python
import asyncio

from lumen.decision_models import Choice, Noul, OpenRouterDecisionModel


async def classify():
    model = OpenRouterDecisionModel()
    try:
        result = await model.invoke(
            {"ticket": "Checkout shows a blank screen after I click Pay."},
            {
                "team": Choice(
                    instructions="Which team?",
                    criteria={"payments": "Checkout", "account": "Login"},
                ),
                "is_bug": Noul(
                    criteria={"true": "Broken behavior", "false": "A question"},
                ),
            },
        )
        print(result.answers["team"].choice, result.answers["is_bug"].noul, result.usage.get("cost"))
    finally:
        await model.aclose()


asyncio.run(classify())
```

`result.usage` holds the token counts and billed cost. To define named variants, pass `model_kwargs` with a required `"default"` spec and pick another with `invoke(..., model_spec="fast")`. On `OpenRouterDecisionModel`, extra keys in a spec beside `"model"` (such as `"provider"` routing preferences) are forwarded with the request.

## Resolve a model from `flowdash.yaml`

`lumen.agent.decisions.decision_model` builds a `DecisionModel` from a FlowDash-style model ID (`openrouter:`, `typesafe:` or `jev:`) and the project file's `ai:` section:

```python
from lumen.agent.decisions import decision_model

model = decision_model("openrouter:~typesafe/jev-latest", project_ai_section)
```

The provider's `api_key` (a `${VARIABLE}` reference or stored secret) and `base_url` come from `ai.providers`; when omitted, the provider reads its standard environment variable (`OPENROUTER_API_KEY` or `TYPESAFE_API_KEY`). OpenRouter's `base_url` may be the chat API root ending in `/v1`; Lumen strips `/v1` automatically for the decisions endpoint. Among model entry `settings`, only `timeout` applies (`temperature` and `max_tokens` are chat-only and ignored). Pass routing preferences such as `provider` via `model_kwargs` on a `DecisionModel` built in code.

Because a decision model ID is not a chat model, keep it out of `ai.models` so the assistant does not offer it in the chat model picker; configure it under `decisions:` instead. Note that `typesafe` is not a built-in FlowDash chat provider, so placing it under `ai.providers` logs an unknown-provider warning and **Admin > AI** cannot manage its key.

## Score every row of a DataFrame with `decide_rows`

`decide_rows` asks your questions about each distinct row of a pandas DataFrame and appends the answers as columns. Call `pending_rows` first to check how many provider calls an uncached run will make:

```python
import asyncio
import pandas as pd

from lumen.agent.decisions import Choice, decide_rows, decision_model, pending_rows


async def run():
    genes = pd.DataFrame(
        [
            {"gene": "EGFR", "tractability_notes": "Kinase domain with approved oral inhibitors."},
            {"gene": "HER2", "tractability_notes": "Cell-surface receptor targeted by monoclonal antibodies."},
        ]
    )
    questions = {
        "tractable": Choice(
            instructions="The most likely modality for a drug against this gene?",
            criteria={"small_molecule": None, "antibody": None},
        ),
    }
    model = decision_model("openrouter:~typesafe/jev-latest")
    cache = {}
    try:
        print("Pending calls:", pending_rows(model, genes, questions, cache=cache, columns=["gene", "tractability_notes"]))
        result = await decide_rows(model, genes, questions, cache=cache, columns=["gene", "tractability_notes"])
        print(result.frame)
        print("Usage:", result.usage, "Calls:", result.calls, "Cached:", result.cached)
    finally:
        await model.aclose()


asyncio.run(run())
```

Each row is sent as a JSON record containing `columns` (all columns by default), with personal data masked when PII masking is enabled; `decide_rows` raises `PermissionError` if `sharing.share != "sample"`.

`result.frame` adds columns without overwriting existing ones (a name collision raises `ValueError`):

- A `Noul` adds `<name>` with its probability.
- A `Choice` or `Score` adds `<name>` (the winning choice or expected score), `<name>_p_<option>` for each option or level, and `<name>_confidence`.

`cache` maps `row_key` (a SHA-256 hash of the row, questions and model configuration) to JSON-serializable answer dicts, so you can persist and reuse it across filter changes so only new or modified rows trigger calls. Identical rows are sent once, at most `concurrency` calls (`8` by default) run simultaneously, and on any failure no new calls start: in-flight calls finish and populate `cache` before the error is raised.

## Configure Decide nodes in `flowdash.yaml`

FlowDash's **Model** node has a **Decide** mode that asks a yes/no, choice or score question over its inputs or every row of a table, producing probabilities that downstream gates can branch on. Configure a Lumen decision model in `flowdash.yaml`:

```yaml title="flowdash.yaml"
decisions:
  model: openrouter:~typesafe/jev-latest   # or typesafe:jev-latest
  timeout: 60                              # optional, in seconds
ai:
  providers:
    openrouter:
      api_key: ${OPENROUTER_API_KEY}
```

You can also pass `decision_model=` (a model ID string or `DecisionModel` instance) to `build_routes` or `build_project_routes` in Python, which overrides `flowdash.yaml`.

When configured, Decide nodes run through `decide_rows`:

- FlowDash marks the output **calibrated** and captions it with the decision model ID.
- Answers are cached per person, row, question and model configuration; provider keys and URLs are read from `ai.providers` on each run.
- Each call is recorded in FlowDash's usage ledger and audit log as it completes. If a run exceeds the node's cost cap or the model's spend limits, no further rows are sent and earlier answers stay cached.
- Without `decisions:` or `decision_model=`, FlowDash falls back to the node's chat model and marks its probabilities **uncalibrated**.

## See also

- [Choose models and providers](../../configuration/llm_providers.md) for configuring `ai.providers` and API keys.
- [Ask and check an answer](check-an-answer.md) for interactive Q&A over tables.

!!! flowdash "In FlowDash's docs"
    Decide mode, gates, cost caps and spend tracking live in FlowDash. See [Model Nodes](https://panel-extensions.github.io/panel-flowdash/how-to/model-nodes/), [Spend and Audit](https://panel-extensions.github.io/panel-flowdash/concepts/spend-and-audit/) and [Audit Log](https://panel-extensions.github.io/panel-flowdash/trust/audit-log/).
