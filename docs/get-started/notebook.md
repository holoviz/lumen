# Ask questions in a notebook

<div class="lumen-meta" markdown>
<span class="lumen-chip lumen-chip--primary">:material-clock-outline: 10 minutes</span>
<span class="lumen-chip">:material-key-outline: Needs a model API key</span>
<span class="lumen-chip">:material-account-outline: Developer · Analyst</span>
</div>

<p class="lead">Load data with <code>lumen.read</code>, ask questions with <code>.ask</code>, inspect the generated SQL, DataFrame and chart in Python, and follow up in a multi-turn chat from Jupyter, VS Code, Colab or a script.</p>

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/holoviz/lumen/blob/branch_2.0/examples/notebooks/ask_in_a_notebook.ipynb)

## Load data with `lumen.read` { .step }

`lumen.read` accepts file paths, URLs, pandas, polars and GeoPandas DataFrames, pyarrow Tables, xarray Datasets, DuckDB connections, Sources and Pipelines. Passing a dict names the tables and puts them in one DuckDB source so questions can reference clean table names and join across them.

```python
import lumen

source = lumen.read({
    "penguins": "https://datasets.holoviz.org/penguins/v1/penguins.csv",
})
```

Set an API key in your environment (for example `OPENROUTER_API_KEY` or `OPENAI_API_KEY`), or pass a `"provider:model"` string to `llm=`. In VS Code notebooks, install `jupyter_bokeh` in the kernel environment so interactive answer cards render inline.

## Ask a question and render the answer { .step }

Call `source.ask(...)` and display the returned `Answer` as the cell's last expression. Inside an async loop (or top-level `await`), use `await source.aask(...)`.

```python
answer = source.ask(
    "Plot the average body mass per species as a bar chart",
    llm="openrouter:openai/gpt-6-luna",
)
answer
```

In a notebook, `answer` renders as a card with the written answer, the chart, collapsible **SQL**, **Spec** and **Steps** sections, and a token usage line at the bottom.

<figure class="lumen-figure" markdown>
![Rendered notebook Answer card showing a bar chart of average body mass by penguin species, with collapsible SQL, Spec and Steps sections below](../assets/images/get-started/notebook-answer-light.webp#only-light){ .lumen-shot }
![Rendered notebook Answer card showing a bar chart of average body mass by penguin species, with collapsible SQL, Spec and Steps sections below](../assets/images/get-started/notebook-answer-dark.webp#only-dark){ .lumen-shot }
<figcaption>An Answer card, with collapsible SQL, Spec and Steps sections and a token usage summary.</figcaption>
</figure>

## Read the SQL, data and chart in Python { .step }

Every part of the answer is a plain Python attribute you can inspect, test or pass into downstream code:

```python
print(answer.status)
print(answer.value)
print(answer.sql)
answer.data
```

Running those lines against the penguins dataset produces:

```text
success
Created a bar chart of average body mass (g) by species. The averages exclude rows with missing or invalid body-mass values.
SELECT
  "species",
  AVG(TRY_CAST("body_mass_g" AS DOUBLE)) AS avg_body_mass_g
FROM "penguins"
WHERE
  NOT "species" IS NULL
  AND TRIM("species") <> ''
  AND NOT TRY_CAST("body_mass_g" AS DOUBLE) IS NULL
  AND TRY_CAST("body_mass_g" AS DOUBLE) <> -9999
GROUP BY
  "species"
```

| | `species` | `avg_body_mass_g` |
| --- | --- | --- |
| 0 | Adelie | 3700.662252 |
| 1 | Chinstrap | 3733.088235 |
| 2 | Gentoo | 5076.016260 |

Check the other attributes on `answer` when you want to keep working with the chart or audit how it was built:

- `answer.chart`: returns an Altair chart for Vega-Lite outputs (requires `pip install altair`) or a HoloViews object for hvPlot charts. Without `altair`, call `answer.to_vega()` for the self-contained Vega-Lite spec dict, or use `answer.view` for the Lumen `View`.
- `answer.pipeline`: a `Pipeline` over the result (`answer.pipeline.data` reads the rows).
- `answer.trace` and `answer.plan`: the ordered tool calls, elapsed seconds and SQL for each step.
- `answer.usage`: token counts (`answer.usage.input_tokens`, `answer.usage.output_tokens`) and cost when reported by the provider.
- `answer.export("my_answer")`: writes a standalone script and Parquet data that rebuild the result with no LLM.

!!! tip "Refining or retrying an answer"
    Call `answer.refine("Sort the bars from heaviest to lightest")` to adjust the chart in the same conversation while keeping the original `answer`. If `answer.status == "error"`, inspect `answer.error` and retry with `answer.retry(hint="...")`.

## Follow up in a chat { .step }

Use `source.chat(...)` when later questions build on earlier ones:

```python
chat = source.chat(llm="openrouter:openai/gpt-6-luna")
first = chat.ask("What is the average body mass per species?")
follow_up = chat.ask("Only keep the species above 4000 g.")
print(follow_up.value)
follow_up.data
```

```text
Kept only species with an average body mass above 4,000 g: **Gentoo (5,076.02 g)**.
```

| | `species` | `average_body_mass_g` |
| --- | --- | --- |
| 0 | Gentoo | 5076.01626 |

Display `chat` in a notebook cell to interact with the same conversation through a chat widget, or save it with `chat.to_html("chat.html")` or `chat.to_notebook("chat.ipynb")`.

## Control what reaches the model { .step }

Queries always run locally in DuckDB or your database. By default (`share="sample"`), prompts include table schemas, summary statistics and sample values. Call `configure(...)` at the top of a notebook to tighten what is sent to the model provider:

```python
from lumen.notebook import configure

configure(
    llm="openrouter:openai/gpt-6-luna",
    share="schema",   # "sample" (default), "schema" (no values), or "none" (names and row counts only)
    mask_pii=True,    # best-effort: withhold columns that look like personal data
    max_rows=100_000, # cap rows kept in answer.data (default 1,000,000)
    cache=True,       # reuse identical answers in memory
)
```

`mask_pii=True` is a best-effort heuristic: columns are judged by name, and a renamed column (such as `first_name AS who`) is caught only when its values look like emails, phone numbers, SSNs or IP addresses. For data that must not leave your machine, use `share="schema"` or `"none"`, and note that database error messages can still quote a value. The SQL runs in DuckDB, which can read local files on your machine (for example `read_text('/...')`), and what a query returns reaches the model as far as `share` allows.

See the [Notebook API reference](../reference/notebook.md) for `source.overview`, `ask_many`, `source.check`, `%%lumen` cell magics, typed answers (`returns=`), spatial and gridded queries, front-end rendering and offline replay cassettes, or [Lumen for LLMs](../reference/lumen_for_llms.md) for a compact one-page cheat sheet.

!!! flowdash "In FlowDash's docs"
    The notebook API runs on the same FlowDash agent as the web app. See [The Agent and Its Limits](https://panel-extensions.github.io/panel-flowdash/concepts/agent/) and [Data Handling](https://panel-extensions.github.io/panel-flowdash/trust/data-handling/).
