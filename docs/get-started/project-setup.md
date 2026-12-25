# Set up a project for your team

<div class="lumen-meta" markdown>
<span class="lumen-chip lumen-chip--primary">:material-clock-outline: 15 minutes</span>
<span class="lumen-chip">:material-key-outline: No API key needed</span>
<span class="lumen-chip">:material-account-outline: Admin</span>
</div>

<p class="lead">Configure a shared Lumen project in <code>flowdash.yaml</code> with catalog access rules, validated metrics and team personas, seed starter dashboards and check every dashboard headlessly before anyone signs in.</p>

This tutorial walks through [`examples/flowdash/nyc_flights`](https://github.com/holoviz/lumen/tree/branch_2.0/examples/flowdash/nyc_flights). You do not need an LLM API key to run the project, its Data views or `check.py`.

## Configure personas and catalog rules { .step }

`flowdash.yaml` sits beside your data and combines FlowDash's project settings (`general`, `theme`, `permissions`) with Lumen's own `catalog:` and `metrics:` sections.

Start by declaring who administers the project, which groups each person belongs to and which sources or tables are restricted:

```yaml title="examples/flowdash/nyc_flights/flowdash.yaml (excerpt)"
general:
  admins: [auth:ana]
  tile_cards: true
  controls_position: top

theme:
  title: NYC Flight Operations
  primary_color: "#1d5b8f"

permissions:
  default_allow: true
  admin_groups: [ops-admins]
  people:
    ana: {groups: [analysts, ops-admins]}
    victor: {groups: [viewers]}
  assistant_groups: [analysts, viewers]

catalog:
  flights:
    tables:
      planes:
        access: {allow_groups: [analysts]}
  weather:
    access: {allow_groups: [analysts]}
```

With these rules, `ana` (an analyst and admin) sees every source and table, while `victor` (a viewer) sees `flights`, `airlines` and `airports`, but cannot read `planes` or the `weather` database.

## Define shared metrics { .step }

Add a `metrics:` section so dashboards and the assistant share the same definitions. A structured metric names its `source`, `table`, `measures`, `dimensions` and `parameters`; a SQL metric wraps a parameterized read-only query and can carry its own `access:` rule.

```yaml title="examples/flowdash/nyc_flights/flowdash.yaml (metrics excerpt)"
metrics:
  departures:
    description: Departures from New York's three airports (EWR, JFK, LGA) in 2013, and how late they left.
    source: flights
    table: flights
    measures:
      flights: {expr: "COUNT(*)", format: ",d", description: "Scheduled departures, cancelled ones included"}
      cancelled: {expr: "SUM(CASE WHEN cancelled THEN 1 ELSE 0 END)", format: ",d", description: Departures that never left}
      cancel_rate: {expr: "AVG(CASE WHEN cancelled THEN 1.0 ELSE 0.0 END)", format: ".1%", description: Share of scheduled departures that were cancelled}
      avg_dep_delay: {expr: "AVG(dep_delay)", format: ".1f", description: "Mean departure delay in minutes, over flights that left"}
      on_time_rate:
        expr: "AVG(CASE WHEN dep_delay IS NULL THEN NULL WHEN dep_delay <= 15 THEN 1.0 ELSE 0.0 END)"
        format: ".1%"
        description: Share of flights that left within 15 minutes of schedule (the US DOT definition)
    dimensions:
      origin: {column: origin, description: The New York airport the flight left from}
      carrier: {column: carrier, description: "Two-letter airline code; the airlines table has the names"}
      dest: {column: dest, description: FAA code of the destination airport}
      month: {column: month, description: "Month of the year, 1 to 12; filter it with a list, e.g. [6, 7, 8] for summer"}
      hour: {column: hour, description: "Scheduled departure hour, local time"}
      date: {column: flight_date, type: time, grains: [month, week, day], description: Scheduled departure date}
    parameters:
      min_distance: {type: integer, default: 0, bounds: [0, 5000], column: distance, op: ">=", description: Only flights at least this many miles long}
      limit: {type: integer, default: 500, bounds: [1, 5000], description: "Rows the metric returns at most; raise it for fine groupings"}

  fleet_age:
    description: Departures and delays by the decade the aircraft was built. Uses the restricted planes registry.
    source: flights
    sql: |
      SELECT CAST(FLOOR(p.year / 10) * 10 AS INTEGER) AS decade_built,
             COUNT(*) AS flights,
             AVG(f.dep_delay) AS avg_dep_delay
      FROM flights AS f
      JOIN planes AS p ON f.tailnum = p.tailnum
      WHERE p.year IS NOT NULL
      GROUP BY decade_built
      ORDER BY decade_built
    access: {allow_groups: [analysts]}
```

## Seed starter dashboards { .step }

Keep your project's starter dashboards as YAML files under `dashboards/` and import them into `dashboards.db` with `seed.py`. `seed.py` also sets each dashboard's sharing permission (`weather-and-fleet` is restricted to `analysts`; the other dashboards are editable by `analysts` and viewable by everyone):

```bash
cd examples/flowdash/nyc_flights
python seed.py
```

```text
Imported airport-operations
Imported carrier-scorecard
Imported weather-and-fleet
```

Running `seed.py` again leaves dashboards that are already in `dashboards.db` untouched; pass `--reset` to overwrite them from the YAML files.

## Start the app and inspect Data and Metrics { .step }

Serve the project with the throwaway sign-ins in `demo_users.json` (`ana` / `ana-demo` and `victor` / `victor-demo`):

```bash
lumen serve data/flights data/weather.db --project flowdash.yaml \
  --basic-auth demo_users.json \
  --cookie-secret "$(python -c 'import secrets; print(secrets.token_urlsafe(32))')" \
  --show
```

On Windows, `lumen serve` names the weather source after its full path, so *Weather and fleet* cannot find it; run `python serve.py` instead.

When Lumen starts, it validates every metric in `flowdash.yaml` against the served sources: column names, default parameter values and every declared time grain. If a column is misspelled (for example, `column: originn` instead of `column: origin` in `departures`), Lumen logs the exact file, line, column and suggestion and leaves the broken metric out:

```text
flowdash.yaml:41:7: Metric 'departures' is left out: Unknown column 'originn' in dimension 'origin'. Did you mean 'origin'?
```

Sign in as `ana` and open **Data > Tables** to see each source, its access badges (`Access: Allow group analysts` on `weather` and `planes`) and the per-table switches that control what the assistant may read.

<figure class="lumen-figure" markdown>
![Data Tables view showing the flights and weather sources, access badges on weather and planes, row counts and per-table assistant toggles](../assets/images/get-started/nyc-data-tables-light.webp#only-light){ .lumen-shot }
![Data Tables view showing the flights and weather sources, access badges on weather and planes, row counts and per-table assistant toggles](../assets/images/get-started/nyc-data-tables-dark.webp#only-dark){ .lumen-shot }
<figcaption>Data &gt; Tables shows every served source, its access rules and which tables the assistant may read.</figcaption>
</figure>

Switch to **Data > Metrics** to inspect each metric's measures, dimensions, parameters, `Valid` check and dashboard usage count.

<figure class="lumen-figure" markdown>
![Data Metrics view listing departures, carrier_ranking, busiest_routes and fleet_age with their measures, dimensions, parameters and Valid badges](../assets/images/get-started/nyc-data-metrics-light.webp#only-light){ .lumen-shot }
![Data Metrics view listing departures, carrier_ranking, busiest_routes and fleet_age with their measures, dimensions, parameters and Valid badges](../assets/images/get-started/nyc-data-metrics-dark.webp#only-dark){ .lumen-shot }
<figcaption>Data &gt; Metrics confirms that every metric in flowdash.yaml passed startup validation.</figcaption>
</figure>

!!! note "Serving custom analyses with access rules"
    The *Weather and fleet* dashboard also includes a Python `DelayProfile` analysis (`analyses.py`) whose access rule restricts it to `analysts`. Run `python serve.py --port 5077 --basic-auth demo_users.json` to serve that tile with its access rule applied.

## Verify every dashboard headlessly with `check.py` { .step }

Before deploying or committing changes to `flowdash.yaml` or `dashboards/*.yaml`, run `check.py` to validate and preview every dashboard headlessly as each persona:

```bash
python check.py
```

```text
== airport-operations.yaml: ok
== carrier-scorecard.yaml: ok
== weather-and-fleet.yaml: ok
```

Now check what `victor` sees under `victor`'s viewer permissions:

```bash
python check.py --as victor
```

```text
== airport-operations.yaml: ok
== carrier-scorecard.yaml: ok, 1 node(s) refused by access rules as expected
  issue: nodes.fleet.config: The app defines no metric `fleet_age`; its metrics are: `departures`, `carrier_ranking`, `busiest_routes`.
  ...
== weather-and-fleet.yaml: ok, 4 node(s) refused by access rules as expected
  issue: nodes.weather_source.config: The app provides no source `weather`; its sources are: `flights`.
  issue: nodes.fleet.config: The app defines no metric `fleet_age`; its metrics are: `departures`, `carrier_ranking`, `busiest_routes`.
  issue: nodes.profile.config: The app defines no analysis `delay_profile` available to this session.
  ...
```

Both commands exit `0`: every dashboard runs cleanly for `ana`, and for `victor` only the nodes covered by `victor`'s access rules (`fleet_age`, `weather` and `delay_profile`) are refused. Any unexpected node error makes `check.py` exit `1`, so you can run it in CI.

!!! flowdash "In FlowDash's docs"
    Sign-in providers, group mapping, dashboard permissions and project-file sections are covered in FlowDash's docs. See [Serve a Project](https://panel-extensions.github.io/panel-flowdash/how-to/serve-project/), [Sign In with Google and Invite People](https://panel-extensions.github.io/panel-flowdash/how-to/sign-in-and-invite/), [Manage Permissions](https://panel-extensions.github.io/panel-flowdash/how-to/manage-permissions/) and [Project File Reference](https://panel-extensions.github.io/panel-flowdash/reference/project-file/).
