# Lumen for LLMs

One page for coding agents and LLMs writing Python with Lumen: the smallest working example, the API at a glance, and the errors people hit with their fixes. The full tutorial is [Ask questions in a notebook](../get-started/notebook.md).

## Smallest working example

``` bash
pip install "panel-flowdash[agent] @ git+https://github.com/panel-extensions/panel-flowdash@977a961de02ea3db9c0b8cd5e38f38061610cb48" "lumen[ai-openai] @ git+https://github.com/holoviz/lumen.git@branch_2.0"
```

``` py
import lumen
from lumen.ai.llm import Kilo  # free models, no account; or set OPENAI_API_KEY and leave out llm=

source = lumen.read("sales.csv")  # also URLs, DataFrames, xarray Datasets, DuckDB connections
answer = source.ask("Which region grew fastest last quarter?", llm=Kilo())

answer.status   # "success" or "error"
answer.value    # the written answer
answer.sql      # the query that produced the data
answer.data     # the data, in the type it was read as (pandas, polars, GeoDataFrame, xarray)
answer.chart    # an Altair or HoloViews object to keep working with
```

## API at a glance

**Load data**

- `lumen.read(data)` returns a Source. `data` is a path, URL, DataFrame, pyarrow Table, xarray Dataset, GeoDataFrame or DuckDB connection, or a list of them, or a dict that names the tables and puts them in one source so a question can join them.
- `source.describe(table, description, columns={...})` tells the LLM what a table and its columns mean.
- `source.overview()` shows each table's columns, data problems and five questions to ask.
- `source.check(rule)` returns the rows that break a rule, given as a SELECT or in plain language; `assert source.check(...)` works in pytest.

**Ask**

- `source.ask(question, *, llm=None, returns=None)` returns an Answer. `await source.aask(...)` is the async form, and `pipeline.ask(...)` limits the question to one table and its filters.
- `llm=` accepts a pydantic-ai `Model`, a `"provider:model"` string or a Lumen `Llm` that converts to a pydantic-ai model, such as `Kilo()`.
- `source.ask_many([q1, q2, ...], concurrency=4)` asks independent questions at once.
- `chat = source.chat()`, then `chat.ask(...)`, asks follow-ups that build on earlier answers; `chat.answers` lists them and `chat.to_html(path)` or `chat.to_notebook(path)` saves the conversation.
- `returns=` takes a type or a Pydantic model and fills `answer.result` with a typed value.

**Use the answer**

- Text and query: `value`, `sql`, `status`, `error`, `why`, `question`.
- Steps: `answer.trace` lists the agent's tool calls with arguments, results, timing and SQL. `answer.plan.graph()` returns `(provider tool, consumer tool, table or node name)` edges and `answer.plan.to_mermaid()` formats the graph as Mermaid text.
- Data: `data`, `gdf` (GeoDataFrame or None), `ds` (xarray Dataset or None), `truncated_at` (the row cap, when the data was cut).
- Chart: `chart`, `spec` (Vega-Lite), `view`, `map()`, `tweak()`, `to_vega()`, `with_spec(spec)`.
- Follow up: `refine(instruction)` changes the chart, `retry(hint=None)` asks again, and `ask_about(question, rows=None)` asks about selected rows.
- Keep it: `code` (Lumen code that rebuilds it with no LLM), `to_cell()`, `to_file(path)`, `export(directory)`, `explore()` (opens FlowDash's Explore view).
- Cost: `usage`, e.g. `answer.usage.input_tokens`.

**Settings**

- `lumen.notebook.configure(llm=..., max_rows=..., share=..., mask_pii=..., cache=...)` changes only what you pass and returns the settings in effect. They start at `max_rows=1_000_000`, `share="sample"`, `mask_pii=False` and `cache=False`, or at `LUMEN_AI_SHARE`, `LUMEN_AI_MASK_PII` and `LUMEN_AI_CACHE` when set.
- `share` sets what prompts may contain: `"sample"` (row values), `"schema"` (structure only) or `"none"` (names and row counts).
- `mask_pii=True` withholds columns that look like personal data.

**Apps**

- `lumen serve data.csv --agent-model openai:gpt-6-luna` serves the data in the FlowDash app, whose assistant is the same agent as the notebook API's. Without a model the app has no assistant.
- `lumen serve flowdash.yaml data.csv` serves the data in a FlowDash app configured by the project file.
- `lumen run dashboard.yaml --source ref=data.csv` runs a saved dashboard without a server or a model; see [Command line](cli.md).

## Errors and fixes

| Error or symptom | Fix |
|---|---|
| `RuntimeError: No LLM provider found` | Pass `llm=lumen.ai.llm.Kilo()`, set a provider key such as `OPENAI_API_KEY` and restart the kernel, or call `lumen.notebook.configure(llm=...)` |
| An `ImportError` for a provider's client, e.g. `anthropic` | Install its extra: `pip install 'lumen[ai-anthropic]'`, `lumen[ai-google]`, `lumen[ai-mistralai]`. OpenAI-compatible providers (Ollama, OpenRouter, Kilo) need none; Groq needs `pip install 'pydantic-ai-slim[groq]'` |
| Reading NetCDF, Zarr or an xarray Dataset asks for `lumen[xarray]` | `pip install 'lumen[xarray]'`; maps and geometry also want `lumen[geo]` |
| `answer.pipeline is None` | Read `answer.value` before accessing the data. The agent may have explained what was missing instead of running a query |
| `answer.status == "error"` | `answer.error` says why; `answer.retry(hint="...")` asks again with a hint |
| `answer.truncated_at` is set | The result passed the row cap; aggregate in the question, or `lumen.notebook.configure(max_rows=None)` |
| `Asking about rows sends them to the LLM, which share='schema' does not allow` | `lumen.notebook.configure(share="sample")`, if those values may go to the provider |
| A question about two tables cannot join them | Read them together, `lumen.read({"orders": a, "customers": b})`, so they share one source |
