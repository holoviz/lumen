# NYC flight operations

A Lumen FlowDash app for the operations team of New York's three airports (EWR, JFK and LGA), over every departure of 2013. It shows what Lumen adds to FlowDash: SQL across several sources and tables, a metrics layer the dashboards and the assistant share, per-resource access rules for two personas, a `Lumen/analysis` node, an MCP integration, and an assistant that answers business questions with numbers that trace back to a query.

## The data

[nycflights13](https://github.com/tidyverse/nycflights13) by Hadley Wickham, released under [CC0](https://creativecommons.org/publicdomain/zero/1.0/): on-time data for all flights that departed NYC in 2013 (from the US Bureau of Transportation Statistics), with weather, airlines, airports and planes. The package's tables come from the Bureau of Transportation Statistics (flights), the Iowa Environmental Mesonet's ASOS network (weather), the FAA aircraft registry (planes) and [OpenFlights](https://openflights.org/data.php) (airports, which OpenFlights itself releases under the [ODbL](https://opendatacommons.org/licenses/odbl/1-0/)). `prepare_data.py` rebuilt the committed files from the package's data:

| Source (ref) | Engine | Tables |
| --- | --- | --- |
| `flights` (`data/flights/`) | DuckDB over Parquet | `flights` (336,776 departures), `airlines` (16), `airports` (1,458), `planes` (3,322) |
| `weather` (`data/weather.db`) | SQLite through SQLAlchemy | `weather` (26,115 hourly observations at the three airports) |

`upload_sample/us_federal_holidays_2013.csv` (US federal holidays, public facts) is there to try the Data section's uploads.

## The personas

`demo_users.json` holds two demo sign-ins (`ana` / `ana-demo`, `victor` / `victor-demo`). The passwords are throwaway ones for trying the demo on your own machine; never reuse the file for a real deployment. The `permissions:` section of `flowdash.yaml` puts them in groups:

- **Ana, analyst** (`analysts`, `ops-admins`): sees everything, edits every dashboard, and is the app's admin (Data section editing, LLM descriptions, uploads, the MCP integration).
- **Victor, viewer** (`viewers`): sees the flights source without its `planes` registry, no `weather` source, no `fleet_age` metric and no delay-profile analysis. The *Weather and fleet* dashboard is shared with analysts only, and on *Carrier scorecard* the fleet tile is refused for him.

The rules are the `access:` entries under `catalog:` and `metrics:` in `flowdash.yaml`, and the analysis rule, `ANALYSIS_ACCESS` in `analyses.py`, which `serve.py` and `check.py` both use.

## Run it

From this folder, in an environment with Lumen and panel-flowdash. In a plain environment, install Lumen from the repository root with the extras the demo uses, `pip install -e ".[sql,ai-openrouter,mcp]"` (SQLAlchemy for the weather source, `openai` for the assistant, `fastmcp` for the MCP integration), or install the same packages into a conda environment. Lumen's pixi `test-314` env has all of these, so `pixi run -e test-314 python ...` runs the dashboards, the assistant and the MCP integration. The MCP server starts with the first `python` on your `PATH`, so run the app from an environment where that `python` has DuckDB.

The assistant needs a model provider's key in the environment: `OPENROUTER_API_KEY` for the `openrouter:` model below, or another provider's key with its model.

```bash
python seed.py                         # imports dashboards/*.yaml into dashboards.db (once)
export FLOWDASH_MCP_STDIO_COMMANDS="python mcp_server.py"
export OPENROUTER_API_KEY=...
lumen serve data/flights data/weather.db --project flowdash.yaml \
  --basic-auth demo_users.json --cookie-secret "$(python -c 'import secrets; print(secrets.token_urlsafe(32))')" \
  --agent-model openrouter:openai/gpt-6-luna
```

If `PANEL_COOKIE_SECRET` is set in your shell, leave out `--cookie-secret`: Panel refuses to start when it is given both ways. On Windows, `lumen serve` names the weather source after its whole path, so the *Weather and fleet* dashboard cannot find it; use `serve.py` there, which names it `weather`.

`lumen serve --analysis` can register the *Weather and fleet* dashboard's delay-profile analysis, but the demo's rule that only analysts may run it is set in `analyses.py`, so serve that tile with `serve.py`, which registers the analysis with that rule. It prints the URL to open (`http://localhost:5077/` by default; `127.0.0.1` works too):

```bash
python serve.py --port 5077 --basic-auth demo_users.json --agent-model openrouter:openai/gpt-6-luna
```

Leave out `--agent-model` to run without the assistant; the dashboards, Data section and metrics do not need it. Leave out `--basic-auth` to open the app as your own account, which then gets the viewer's view, since only `ana` is an admin and an analyst.

`python check.py [--as victor]` loads every dashboard headlessly with the app's sources, metrics and access rules and reports any node that fails. It exits 1 if a dashboard has a problem; under `--as victor` the nodes his access rules refuse are listed but expected, so it exits 0.

The MCP integration needs the `fastmcp` client (the `mcp` extra above, or `pip install "pydantic-ai-slim[mcp]"`) for its Test button and for the assistant to call its tools.

## The dashboards

- **Airport operations** (`airport-operations`): headline KPIs from the `departures` metric, the on-time rate by month (a metric with a `month` time grain), departures by airport, where clicking an airport filters the delay-by-hour chart beside it, and a deck.gl map of the busiest routes from the `busiest_routes` SQL metric. A slider sets the metric's `min_distance` parameter and a multi-choice its `origins`; the filter bar filters by airport. Its **Report** is prose filled from the tables and metrics (`{{ totals.data.on_time_rate:.1% }}`, `{{#each by_origin.data}}`), around the live charts, and exports to HTML and Word.
- **Carrier scorecard** (`carrier-scorecard`): the `carrier_ranking` SQL metric (flights joined to airlines) with a "minimum departures" parameter, which is also a dashboard parameter; a heatmap of on-time rate by airline and month from a SQL node joining flights and airlines; and the restricted `fleet_age` metric (flights joined to planes).
- **Weather and fleet** (`weather-and-fleet`, analysts only): daily precipitation from the SQLite weather source beside daily delays from DuckDB, mean delay by the decade the aircraft was built, and the `delay_profile` analysis (`analyses.py`) splitting every departure into delay bands.

Nodes are grouped on the canvas (headline numbers, airports and hours, network), and each dashboard keeps the controls in the top bar.

## The metrics layer

`flowdash.yaml` defines four metrics, checked against the data when the app starts:

- `departures`: a structured metric on `flights` with measures (flights, cancellations, mean delay, on-time rate), dimensions (origin, carrier, destination, month, hour, and `date` with month, week and day grains) and a `min_distance` parameter.
- `carrier_ranking`, `busiest_routes`: SQL metrics joining flights to airlines and to airports, with `:min_flights`, `:origins` (a list) and `:n` parameters.
- `fleet_age`: a SQL metric joining flights to planes, restricted to analysts.

The assistant lists them with `list_tables` and prefers them to writing SQL.

## Things to try with the assistant

- In **Ask** on *Airport operations*: "Which airline had the worst on-time departure rate at LaGuardia in July 2013, and how does that compare with its rate across the whole year?" Then **Add to dashboard** on the answer's table.
- In **Ask**: "For each of the five busiest destinations from JFK, show the departures and mean arrival delay, and use the airports integration to give the great-circle distance from JFK." The assistant calls `mcp_server.py`'s `route_distance`.
- On a **New dashboard**, in the assistant's drawer: "In summer (June to August), at which airport and departure hours do delays pile up, and which airlines are worst then? Build a dashboard that answers this, using the departures metric, with headline KPIs."
- In **Data**, open the `flights` table and use **Enrich with LLM** to draft descriptions; this folder's `uploads/descriptions.json` holds the reviewed ones.

## Files

| File | What it is |
| --- | --- |
| `flowdash.yaml` | The project: theme, permissions, catalog access, metrics and the MCP server |
| `dashboards/*.yaml` | The dashboards, in FlowDash's YAML format; `seed.py` imports them |
| `analyses.py` | The `DelayProfile` Lumen analysis |
| `mcp_server.py` | A stdio MCP server with no MCP SDK (it reads `airports.parquet` with DuckDB), offering `airport_info` and `route_distance` |
| `serve.py` | Serves the app with the analysis registered |
| `seed.py` | Imports the dashboards into `dashboards.db` |
| `demo_users.json` | Throwaway sign-ins for the two personas |
| `check.py` | Validates and runs every dashboard headlessly, as either persona |
| `prepare_data.py` | Rebuilds `data/` from nycflights13 |
| `upload_sample/` | A holidays CSV to try the Data section's uploads |
| `uploads/descriptions.json` | Reviewed table and column descriptions for `flights` |
