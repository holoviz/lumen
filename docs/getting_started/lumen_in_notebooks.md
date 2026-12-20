# :material-notebook: Lumen in notebooks

Ask a question from a notebook cell. Lumen uses the same FlowDash agent as the app to inspect your tables, write SQL and draw charts.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/holoviz/lumen/blob/branch_2.0/examples/notebooks/ask_in_a_notebook.ipynb)

## Load data and ask

``` bash
pip install "lumen[ai-openai] @ git+https://github.com/holoviz/lumen.git@branch_2.0" "hvsampledata>=0.1.5"
```

``` py title="Ask a question"
import hvsampledata
import lumen

from lumen.ai.llm import Kilo

source = lumen.read({"penguins": hvsampledata.penguins("pandas")})
answer = source.ask("Which species is heaviest on average?", llm=Kilo())  # (1)!
answer
```

1. `Kilo()` serves free models without an account. With an API key such as `OPENAI_API_KEY` set, leave out `llm=` and Lumen uses that provider.

`lumen.read` takes file paths and URLs, pandas, polars and GeoPandas DataFrames, pyarrow Tables, xarray Datasets, DuckDB connections, Sources and Pipelines. A dict names the tables and puts them in one source, so a question can join them. A ready-made Source can't be mixed into the dict; pass it on its own. See [Data Sources](../configuration/sources.md#in-memory-data).

`pipeline.ask(...)` limits the question to one table and its filters, and `await source.aask(...)` is the async form.

## Look at the data first

``` py
source.overview(llm=Kilo())
```

The overview lists each table's columns with their types, nulls, distinct counts and ranges, flags what looks wrong in the first 5,000 rows (missing values, duplicate rows, padded text, numbers stored as text, constant columns, outliers) and suggests five questions. In a notebook each question is a button that asks it and shows the answer below. The model gets only what `share` allows when suggesting questions; `source.overview(questions=False)` skips it. For a large table the distinct counts and ranges come from a sample, and the overview says so.

## The answer

An `Answer` renders as a card with the text, the chart, and collapsed SQL, Spec and Steps sections: the query, the Vega-Lite or hvPlot spec the chart was drawn from, and each step with how long it took. It also holds:

| Field | What it is |
|-------|------------|
| `value` | The written answer |
| `sql` | The query that produced the data |
| `data` | The result in the type you asked with: polars for polars input, pyarrow for pyarrow, a GeoDataFrame or xarray Dataset for GeoPandas or xarray, pandas otherwise |
| `pipeline` | A Pipeline over the result, e.g. `answer.pipeline.data` |
| `chart` | The chart to keep working with: an Altair chart for Vega-Lite (needs `altair`), the HoloViews object for hvPlot, so `answer.chart + other` and `.opts(...)` work |
| `to_vega()` | The chart as a self-contained Vega-Lite spec with its data |
| `view` / `spec` | The chart as a Lumen View and its Vega-Lite spec |
| `plan` / `status` | The tools the agent called, in order, and whether the turn ended in `"success"` or `"error"` |
| `error` | Why the question failed or cannot be answered |
| `usage` | Tokens and, when the provider prices them, the cost of the answer's LLM calls, e.g. `answer.usage.input_tokens`; the card ends with a one-line summary |
| `result` | The answer in the type asked for with `returns=`, see below |
| `why` / `trace` | A summary and a list of steps. Each step records the tool, arguments, result, what it provided, seconds and SQL, if any |

While a question runs, one line under the cell shows the step it is on. Interrupt the kernel to stop a `source.ask(...)` or `chat.ask(...)`; Lumen cancels the question and its LLM calls. An awaited `aask` is cancelled like any other task.

## Follow up

``` py
chat = source.chat(llm=Kilo())
chat.ask("What is the average body mass per species?")
chat.ask("Only keep the species above 4000 g")  # (1)!
```

1. The agent sees the earlier questions and can reuse the previous result or query the original data.

Each question uses the model, row limit and sharing settings in effect when it is asked, and a pipeline's table and filters as they are then. When the model, the data or the sharing level changes, only the earlier questions carry over: the earlier replies, SQL and rows were shared with another model, about other data or under other sharing rules.

Displaying `chat` in a notebook shows it as a chat widget, starting with the answers so far. A question typed into it is asked with `chat.ask`, so the widget and your code share one conversation.

To keep a conversation:

| Method | What you get |
|--------|--------------|
| `chat.to_html("chat.html")` | One page: each question over its answer, the chart as an image, the SQL and the spec |
| `chat.to_notebook("chat.ipynb")` | Each question and answer, then Lumen code that rebuilds its chart or data with no LLM |
| `chat.to_report("Penguins")` | A Lumen Report of the answers and their charts, with its own `to_html`, `to_notebook` and `to_docx` |

## Ask several questions

Independent questions run at the same time with `ask_many`, which returns their answers in order:

``` py
answers = source.ask_many([
    "How many penguins are there per island?",
    "Which species has the longest flippers?",
    "What is the average body mass by sex?",
], llm=Kilo())
answers            # each question over its answer's card
answers.to_frame() # one row per question: status, answer, SQL, seconds, tokens and cost
```

At most four questions are in flight at a time; `concurrency=` changes that, e.g. `concurrency=1` to stay under a provider's rate limit. A question asked twice is asked once. A question that fails comes back with `status="error"` without stopping the others, and interrupting the kernel cancels them all. `await source.aask_many(...)` is the async form. Each question is asked on its own, so use a [chat](#follow-up) when one builds on another.

## Check the data

`source.check` takes a rule the data should keep and returns the rows that break it:

``` py
source.check("SELECT * FROM penguins WHERE body_mass_g <= 0")  # (1)!
source.check("no penguin weighs under 2 kg")  # (2)!
```

1. A SELECT returning the offending rows runs as written, with no LLM.
2. A rule in plain language costs one LLM call, which writes that SELECT; `result.sql` holds it.

The result is falsy when rows break the rule, so `assert source.check(...)` works in pytest and its failure message shows the rule, the query, the count and the first rows. `result.rows` holds up to 1,000 of them in the type the data was read in, and `result.raise_()` raises the same message outside pytest. Only read-only queries run. To keep a test free of LLM calls, paste the `result.sql` of a plain-language rule into the test.

## Test code that asks

`lumen.ai.testing` records a real LLM's answers once and replays them, so tests of code built on `ask` run offline, fast and the same every time:

``` py
from lumen.ai.testing import cassette

def test_penguins_in_2008():
    with cassette("tests/cassettes/penguins_2008.json") as llm:
        answer = source.ask("How many penguins were measured in 2008?", llm=llm, returns=int)
    assert answer.result == 114
```

`cassette` replays by default. Run once with `LUMEN_AI_RECORD=1` to record with the configured model or one you pass to `cassette(path, llm)`. Replay returns the recorded pydantic-ai responses in order. The tools still run locally, so the test needs its input data. A changed prompt or a missing response raises `MissingRecording`. Record older Lumen cassettes again. For separate recording and replay, use `with record(llm, path) as model:` and `ReplayModel(path)`.

Recording again replaces the file, so calls a changed prompt no longer makes do not linger; `record(llm, path, append=True)` keeps them. A cassette holds every response and the start of each prompt, and at the default `share="sample"` both can carry values from your data, such as sample rows. Check the file before committing it, or record with `cassette(path, preview=False)` to leave the prompts out (a replay miss then cannot name the closest call).

## Ask about a point

Click a point, bar or shape on an answer's chart, or drag a box over several on an hvPlot chart or map, and a box under the chart asks about it: "what is this?", "why is it so high?", "show its history". On a grid or a density image, a click picks the nearest cell or point. The clicked rows are in `answer.selection`, and the same works from code:

``` py
answer.ask_about("Why is this one so high?")             # (1)!
answer.ask_about("Show its history", rows={"island": "Dream"})
```

1. Asks about `answer.selection`; `rows=` takes a DataFrame, a dict, a list of dicts or row positions instead.

The LLM gets the question, the rows (up to 20, with personal-looking columns withheld under `mask_pii`) and the answer before, and answers from the rows when they hold what is asked, querying the data filtered on them otherwise. In a chat, or in the chat UI's explorations, the follow-up joins the conversation. It sends row values, so it needs `share="sample"`. Static outputs (PNG, a saved notebook) have no box.

## Large results

A scatter or line chart of more than 5,000 points is drawn with hvPlot and datashader as a density image, which stays fast however many rows there are, instead of a Vega-Lite chart with one mark per row; a chart coloured by a category blends the categories. The card says so. Without datashader installed the chart stays Vega-Lite and the card suggests installing it.

## Change the chart

``` py
answer = source.ask("Plot the average body mass per species as a bar chart", llm=Kilo())
answer.refine("Color the bars by species and sort them by mass")  # (1)!
```

1. `refine` asks for a chart change in the same conversation. The agent can reuse the data or run another query. You get a new answer and keep the original.

To change the chart by hand, open the card's Spec section, press Edit, change the spec and press Redraw. `answer.with_spec(...)` does the same from code, taking the spec as a dict or as JSON or YAML text, and needs no LLM.

``` py
explorer = answer.tweak()  # (1)!
explorer.settings()        # the hvPlot keywords you ended up with
```

1. Opens the chart in hvPlot's explorer (`hvplot.explorer`), with its kind, axes, colours and map settings already filled in. A Vega-Lite chart opens as the matching hvPlot kind. No LLM call.

## When a question fails

A failure during a turn returns an `Answer` with `status` set to `"error"`. Inspect the error and open Steps to see which tools ran. For a temporary model provider outage, use `answer.retry()` once the provider is available again. You can also retry with a hint:

``` py
answer = source.ask("Average flipper length by island in cm?", llm=Kilo())
if answer.status == "error":
    answer = answer.retry(hint="Flipper length is in mm, divide by 10")
```

`retry()` without a hint asks the same question again. In a script, check `answer.status` before using the result.

If the data cannot answer your question, the agent can explain why in `answer.value` without running SQL. Check that `answer.pipeline` is not `None` before reading the result. For a Source built by hand, `answer.data` returns a pandas DataFrame.

## Typed answers

Ask with `returns=` to get the answer as a value rather than prose:

``` py
from pydantic import BaseModel

count = source.ask("How many penguins were measured in 2008?", returns=int)
count.result  # 114

class Heaviest(BaseModel):
    species: str
    body_mass_g: float

source.ask("Which species is heaviest on average?", returns=Heaviest).result
```

A result already in the shape of the type is used as it is, with no extra LLM call: one cell for a number or a string, one column for a list, one row for a model. Otherwise one more LLM call reads the type from the written answer, and from the rows when `share="sample"`. It can round: asking for `int` when the data says 38.5 gives 38 or 39. An answer that cannot be read as the type has status `"error"`.

## Rerun, export, explore

- `answer.compile(params=["year"])` turns the query into a function with no LLM: `count = answer.compile(["year"])`, then `count(year=2009)` runs the same query for 2009. Each parameter is a column the query compares with values: one value, a `(low, high)` pair for `BETWEEN`, or a list for `IN`. Values are bound as query parameters, never written into the SQL. It works on DuckDB sources, which `lumen.read` gives.
- `answer.code` is Lumen code that rebuilds the result without an LLM. In-memory data is embedded, so keep it for small results. Source settings go in as they are, so check it for credentials (a database URI with a password, say) before sharing it.
- `answer.to_cell()` puts that code into a new cell below, in Jupyter.
- `answer.export("my_answer")` writes `my_answer/answer.py` and the data as Parquet files under `my_answer/data/`, so large answers stay small and portable.
- `answer.explore()` opens the FlowDash editor on the conversation's Explore view. A cached answer starts a new session with its query.

## Spatial and gridded questions

GeoDataFrames and GeoParquet files load with their geometry and CRS, and xarray Datasets load as grids:

``` py
import geopandas as gpd
import xarray as xr

source = lumen.read({"places": gpd.read_file("places.geojson"), "regions": gpd.read_file("regions.geojson")})
source.ask("How many places are within 750 km of Berlin?")

grid = lumen.read(xr.open_dataset("era5_t2m.nc"))
grid.ask("Which month had the highest area-weighted global mean temperature?")
```

- **SQL review before execution.** Lumen asks the agent to check distances or areas measured in degrees, spatial joins without a spatial predicate and comparisons between Kelvin and Celsius. It flags each query once. If the agent submits the same SQL again, Lumen runs it.
- **Units in the schema.** For xarray data, Lumen includes each variable's CF `units` and `standard_name` in the column description when available, along with any nonstandard calendar. For example, the agent can see that `air` is in Kelvin before it writes a query for degrees Celsius.

Public remote data reads in one line, without credentials. A box keeps (Geo)Parquet to the area you ask about, read once into memory; `variables` and `sel` cut a Zarr store before any SQL runs:

``` py
places = lumen.read(
    "s3://overturemaps-us-west-2/release/2026-10-21.0/theme=places/type=place/*.parquet",
    bbox=(13.38, 52.51, 13.42, 52.53),  # west, south, east, north
)
era5 = lumen.read(
    "gs://gcp-public-data-arco-era5/ar/1959-2022-full_37-1h-0p25deg-chunk-1.zarr-v2",
    variables=["2m_temperature"],
    sel={"time": "2020-07-01T12:00", "latitude": slice(60, 40), "longitude": slice(0, 20)},
)
```

`https://` URLs (Source Cooperative's `https://data.source.coop/...` among them) and public `s3://` and `gs://` buckets work; private buckets are not supported yet. Overture's `bbox` column lets the read skip the files outside the box, but a box still scans the release's file metadata, so expect about a minute.

## Workflow

**Describe your data.** The LLM writes better SQL when it knows what tables and columns mean:

``` py
source.describe(
    "penguins", "One row per penguin measured on the Palmer Archipelago, 2007 to 2009",
    columns={"body_mass_g": "Body mass in grams", "sex": "male or female, missing for some birds"},
)
```

Your text replaces any description the database has, and the next question sees it.

**Inspect the steps.** The agent chooses each tool after seeing earlier results, so there is no plan to approve up front. Remove `confirm=True` and `--confirm`. Open Steps or inspect the calls afterwards:

``` py
for step in answer.trace:
    print(step.tool, step.seconds, step.provides)
print(answer.plan.graph())       # dependencies between calls
print(answer.plan.to_mermaid())  # the same graph as Mermaid text
```

**Cache answers.** With `configure(cache=True)`, asking the same question of the same Source or Pipeline and model again returns the earlier answer straight away, marked "From the answer cache". The key covers the question, the data's columns, types, row counts and descriptions as Lumen last read them, the model settings, the row cap, the sharing settings and the requested result type. Lumen caches a source's metadata, so a file or database whose values change, or whose row count changes after the first question, is not noticed: call `lumen.ai.clear_cache()` after such a change. Data you pass as a DataFrame or dict is read afresh for each question, so those answers are never cached. A cache hit gets its own pipeline and chart, so a filter added to one does not show in another. Retries are never cached. Up to 128 answers and 2,000,000 rows of their data are kept, oldest dropped first.

**Ask from a cell.** The `%%lumen` magic takes the source and the question; `{name}` fills in a variable:

``` py
%load_ext lumen.ai.notebook
```

``` py
%%lumen source --as heaviest
Which species was heaviest in {year}?
```

`%lumen source How many rows?` asks in one line.

## Maps and grids

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/holoviz/lumen/blob/branch_2.0/examples/notebooks/maps_and_grids.ipynb)

``` bash
pip install "lumen[ai-openai,xarray,geo] @ git+https://github.com/holoviz/lumen.git@branch_2.0" "hvsampledata>=0.1.5" lonboard
```

``` py title="Shapes, points and a grid"
import hvsampledata
import lumen

from lumen.ai.llm import Kilo

states = lumen.read({"states": hvsampledata.us_states("geopandas")})
quakes = lumen.read({"quakes": hvsampledata.earthquakes("pandas")})
air = lumen.read({"air": hvsampledata.air_temperature("xarray")})

income = states.ask("Return each state, median_income and geometry in a table", llm=Kilo())  # (1)!
quake_map = quakes.ask("Map the earthquakes, coloured by magnitude", llm=Kilo())  # (2)!
mean_air = air.ask("What is the unweighted average of air over all cells and times in degrees Celsius? Use SQL.", llm=Kilo())  # (3)!
```

1. Keep the state polygons in the result to draw them with `income.map()`.
2. The model can use `lat` and `lon` to plot points.
3. The agent can query a grid as a table. It cannot draw native grid charts yet.

An answer over a table with a geometry column, or over an xarray Dataset, has a few more fields:

| Field | What it is |
|-------|------------|
| `gdf` | The result as a GeoDataFrame with its CRS, or `None` without geometry. Warns once when the geometry looks like longitude and latitude but has no CRS |
| `ds` | The result as an xarray Dataset, for answers over gridded data, or `None` |
| `to_file(path)` | Writes the result by extension (it will not replace an existing file unless you pass `overwrite=True`, and warns when the data was cut at `max_rows`): `.parquet` (GeoParquet when there is geometry), `.geojson`, `.gpkg`, `.csv`, or `.zarr` and `.nc` for gridded answers |
| `map()` | The geometry on an interactive map: lonboard when installed, otherwise hvPlot on a basemap |

``` py
income.gdf.head()               # a GeoDataFrame in EPSG:4326
income.to_file("income.parquet", overwrite=True)  # GeoParquet, CRS kept
income.map()                    # lonboard, or hvPlot on a basemap
mean_air.pipeline.data          # one row with the mean
```

## Settings

The notebook API uses pydantic-ai models. Pass a model object, a `"provider:model"` string such as `"openai:gpt-6-luna"`, or a supported Lumen `Llm` such as `Kilo()`. Lumen converts the latter to a pydantic-ai model. A question's `llm=` overrides `configure(llm=...)`, which overrides the environment.

`backend=` and `LUMEN_AI_BACKEND` now warn and always use the FlowDash agent. Remove `agents=` before asking a question. Coding CLIs, LiteLLM, Azure Mistral and in-process local models are not supported here. For a local model, use an OpenAI-compatible server such as Ollama, LM Studio, llama.cpp or MLX.

``` py
from lumen.ai import configure
from lumen.ai.llm import Kilo

configure(llm=Kilo(), max_rows=100_000, share="schema", mask_pii=True)
```

| Setting | Environment variable | What it does |
|---------|----------------------|--------------|
| `llm` | `LUMEN_AI_PROVIDER`, `LUMEN_AI_MODEL` | The LLM, e.g. `LUMEN_AI_PROVIDER=kilo`. Without either, the first provider with an API key |
| `max_rows` | | Rows an answer's data holds, as a LIMIT on its query (1,000,000 by default, `None` for all). The card notes when a result hits it |
| `share` | `LUMEN_AI_SHARE` | What of the data prompts contain, see below |
| `mask_pii` | `LUMEN_AI_MASK_PII` | Withhold the values of columns that look like personal data |
| `cache` | `LUMEN_AI_CACHE` | Keep answers in memory, so the same question of the same data and model returns without LLM calls; `lumen.ai.clear_cache()` empties it |

Files, globs and URLs stay on disk and are queried in place, so `lumen.read({"sales": "data/*.parquet"})` does not load the data into memory. Name tables with a dict, as there; a bare path names the table after the whole path.

## Where answers render

| Front end | What you get |
|-----------|--------------|
| JupyterLab, Notebook 7 | The interactive card: answer, chart and an expandable SQL section |
| Google Colab | The interactive card. Panel warns that `jupyter_bokeh` is missing; the card still works without it. With panel-material-ui 0.16.7 or earlier the card stays light in Colab's dark theme |
| VS Code | The interactive card once `jupyter_bokeh` is installed in the kernel's environment. Without it, Panel prints an install hint and you get the answer, the Vega-Lite chart and the SQL as plain outputs |
| marimo | A static card with the answer, a PNG and the SQL. Pick the Vega-Lite output in the cell's output menu for the interactive chart |
| Python REPL or script | Echoing `answer` shows its status and first line; `answer.value` and `answer.sql` hold the full text |

The PNG and plain-output fallbacks cover Vega-Lite charts only. An hvPlot chart shows in the interactive card and nowhere else.

For VS Code, install the widget bridge into the same environment as the kernel:

``` bash
pip install jupyter_bokeh
```

## What Lumen runs

Lumen only writes SQL and declarative chart specs, and shows both to you. It never runs Python written by the LLM unless you turn code execution on. The SQL runs in DuckDB, which can read files on your machine (`read_text('/...')`, say), and what a query returns reaches the LLM as far as `share` allows.

## What goes to the LLM provider

`ask` uses the first provider whose API key is set in the environment, unless you pass `llm=`. What that provider sees of your data is up to `share`:

| `share` | The LLM sees |
|---------|--------------|
| `"sample"` (default) | Values: summaries of results, value counts, ranges, examples and chart images |
| `"schema"` | Table and column names, types, row counts and null fractions, but no values |
| `"none"` | Table and column names, and row counts |

The default, `"sample"` with `mask_pii=False`, sends values from your data to the provider. `mask_pii=True` withholds columns that look like personal data, and with it Lumen also skips the exploration queries and chart images that could show them. It is a best-effort heuristic: columns are judged by name, and a renamed column (`first_name AS who`) is only caught when its values look like emails, phone numbers, SSNs or IP addresses. For data that must not leave your machine, use `share="schema"` or `"none"`.

The query always runs on the full data on your machine, so tables and charts are the same at every level; with less to go on, the written answers and the SQL the model writes can be plainer. Error messages from the database may still quote a value.
