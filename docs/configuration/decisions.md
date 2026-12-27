# :material-scale-balance: Decisions (experimental)

A decision model answers closed questions about some state, such as a support ticket or a row of a table, with calibrated probabilities instead of free text. Lumen asks three kinds of question:

| Question | Answer |
| --- | --- |
| `Noul(instructions=..., criteria=None)` | `noul`, the probability that the statement is true. |
| `Choice(instructions=..., criteria={option: description})` | `choice`, the likeliest option, with `probabilities` per option and a `confidence`. |
| `Score(instructions=..., criteria=[level, ...])` | `score`, the expected level from 0, with `probabilities` per level, a `legend` and a `confidence`. |

`instructions` is optional when the criteria say what is asked. Two providers answer them: `Jev` through TypeSafe's SDK (`pip install lumen[ai-typesafe]`, key in `TYPESAFE_API_KEY`) and `OpenRouterDecisionModel` through OpenRouter's Decisions router (key in `OPENROUTER_API_KEY`, no extra package).

``` python
from lumen.decision_models import Choice, Noul, OpenRouterDecisionModel

model = OpenRouterDecisionModel()
result = await model.invoke(
    {"ticket": "Checkout shows a blank screen after I click Pay."},
    {
        "team": Choice(instructions="Which team?", criteria={"payments": "Checkout", "account": "Login"}),
        "is_bug": Noul(criteria={"true": "Broken behavior", "false": "A question"}),
    },
)
result.answers["team"].choice, result.answers["is_bug"].noul, result.usage["cost"]
```

All questions in one call are answered about the same state, and `result.usage` holds the tokens and the billed cost. `model_kwargs` names models by spec, with `"default"` required, and `invoke(..., model_spec="fast")` picks another. For OpenRouter, keys of a spec besides `model`, such as `provider` routing preferences, go with the request. Call `await model.aclose()` to release the HTTP client.

## Configured models

`lumen.agent.decisions.decision_model` builds a decision model from a model id, as FlowDash's project file writes them, and from that file's `ai:` providers:

``` python
from lumen.agent.decisions import decision_model

model = decision_model("openrouter:~typesafe/jev-latest", project_ai_section)
```

The provider prefix is `openrouter:` or `typesafe:` (also `jev:`). The provider's `api_key` (a `${VARIABLE}` reference or a stored secret) and `base_url` come from `ai.providers`; without them the usual environment variable is read. OpenRouter's `base_url` may be the chat API root FlowDash's chat models use (ending in `/v1`). Of a model entry's `settings` only `timeout` applies; `temperature` and `max_tokens` configure chat models and are not sent. Routing preferences such as `provider` go in `model_kwargs` on a `DecisionModel` built in code.

A decision model id is not a chat model, so it doesn't belong in the project's `ai.models`, where the assistant would offer it in its model picker. A Lumen FlowDash app reads it from the project's `decisions:` section instead (see below). The `typesafe` provider isn't one FlowDash knows yet: under `ai.providers` it draws an "Unknown provider" warning, and Admin > AI can't manage its key.

## Deciding over the rows of a table

`decide_rows` asks the questions about each row of a DataFrame, one call per distinct row, and adds the answers as columns:

``` python
from lumen.agent.decisions import Choice, decide_rows, pending_rows

questions = {"tractable": Choice(
    instructions="The most likely modality for a drug against this gene?",
    criteria={"small_molecule": None, "antibody": None},
)}
cache = {}
pending_rows(model, genes, questions, cache=cache, columns=["gene", "tractability_notes"])  # calls a run would make
result = await decide_rows(model, genes, questions, cache=cache, columns=["gene", "tractability_notes"])
result.frame      # genes with tractable, tractable_p_small_molecule, tractable_p_antibody, tractable_confidence
result.usage      # summed tokens and cost of the calls made
result.calls, result.cached
```

Each row is sent as a JSON record of `columns` (all columns by default). A Noul adds a `<name>` column with its probability; a Choice or Score adds `<name>` with the choice or score, `<name>_p_<option>` per option or level and `<name>_confidence`.

`cache` maps a hash of the row, the questions and the model's configuration to the answers, and its values are JSON, so it can be stored with the result. Pass the same cache again and only new or changed rows are asked about, e.g. after a filter change. Identical rows are asked about once, at most `concurrency` calls (8 by default) run at once, and when a call fails no new call starts: the calls in flight finish and are cached, then the error is raised. The answer columns never replace a column of the data; a clash raises a `ValueError`, so rename the question or the column.

## Decide nodes in a Lumen FlowDash app

FlowDash's Model node has a Decide mode: a yes-or-no, choice or score question about its inputs, or about every row of a table, whose probabilities gates read to decide what runs. A Lumen app answers these questions with the decision model the project file names:

``` yaml
decisions:
  model: openrouter:~typesafe/jev-latest   # or typesafe:jev-latest
  timeout: 60                              # optional, in seconds
ai:
  providers:
    openrouter:
      api_key: ${OPENROUTER_API_KEY}
```

`build_routes(..., decision_model=...)` takes the same id, or a `DecisionModel`, in code and wins over the file. Each row is asked about with `decide_rows`, so identical rows are asked once, answers are cached by row, question and model, and a failing call stops the run before the remaining rows are sent. The node shows the answers as calibrated, captioned with the model's id. The provider's key and URL are read from `ai.providers` at each run.

Each call is recorded with FlowDash as it is made, under the decision model's id: it is counted in the usage ledger and written to the audit log, and once the run's cost passes the node's cost cap, or a decision model the app's AI settings configure reaches its limits, no further rows are sent and the run fails. The answers the calls before it got stay cached. Without a `decisions:` section or `decision_model` the node's chat model answers instead, and FlowDash marks its probabilities uncalibrated.
