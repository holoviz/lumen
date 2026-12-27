# Control who sees which data

<div class="lumen-meta" markdown>
<span class="lumen-chip">:material-account-outline: Admin</span>
<span class="lumen-chip">:material-file-document-outline: flowdash.yaml</span>
</div>

<p class="lead">Restrict who can read a source, table, metric or analysis with <code>access:</code> rules in <code>flowdash.yaml</code>, and verify every dashboard headlessly as each persona.</p>

!!! note "Before you start"
    You serve data with `lumen serve` and have a `flowdash.yaml` project file. Configure sign-in before relying on access rules in a shared app (see [Sign in and share](sign-in.md)).

## Add `access:` rules in `flowdash.yaml`

Every `access:` block accepts the four fields of FlowDash's `Permission`: `allow_users`, `allow_groups`, `deny_users` and `deny_groups`. You can attach an `access:` rule to a source or table under `catalog:`, to any metric under `metrics:`, and to any host-registered analysis under `analyses:`.

```yaml title="flowdash.yaml"
general:
  admins: [auth:ana]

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

metrics:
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

analyses:
  delay_profile:
    access: {allow_groups: [analysts]}
```

This configuration is based on `examples/flowdash/nyc_flights`: the example puts the `catalog:` and `metrics:` rules above in `flowdash.yaml` and passes `analysis_access={"delay_profile": {"allow_groups": ["analysts"]}}` from `examples/flowdash/nyc_flights/analyses.py` to `build_routes`. Adding the `analyses:` section in `flowdash.yaml` applies the same rule declaratively when `analysis_access` is not passed in code.

## How rules are evaluated

Lumen evaluates every `access:` rule against the session's FlowDash `Identity` using one precedence order across nodes, the Data views and the assistant:

1. Explicit `deny_users` and `deny_groups` always deny access, even for admins.
2. An empty rule allows everyone (open by default, including headless `lumen run`).
3. A non-empty rule fails closed when a session has no identity.
4. Admins pass allowlists unless explicitly denied in step 1.
5. Non-empty `allow_users` or `allow_groups` admits only matching sessions.
6. A deny-only rule that did not match allows access.

Rules inherit down the data hierarchy so a derived resource cannot bypass a restriction on its underlying data:

- **Tables** inherit their source's `access:` rule. A reader must pass both the source rule and the table rule.
- **Metrics** inherit the rules of their source and every table their definition or SQL reads.
- **SQL nodes and the assistant** check every table referenced by a query. Once a source has any `access:` rule, SQL queries on that source may only read its tables by name: file-reading table functions (such as `read_parquet` or `glob`), direct file paths (`FROM 'data.csv'`) and engine metadata views (`information_schema`, `pg_catalog`, `sys`) are refused.

## Compare what an analyst and a viewer see

In `examples/flowdash/nyc_flights`, `ana` is both an analyst and the project admin (`general.admins: [auth:ana]`, groups `analysts` and `ops-admins`), while `victor` belongs to `viewers`.

When `ana` opens **Data > Tables**, she sees both served sources (`flights` and `weather`), all five tables including `planes`, the access badges (`Allow group analysts`) and the admin controls to edit access rules or toggle assistant visibility.

<figure class="lumen-figure" markdown>
![Data Tables view signed in as analyst and admin ana showing both flights and weather sources, the planes table, and Allow group analysts access badges](../../assets/images/share/access-analyst-light.webp#only-light){ .lumen-shot }
![Data Tables view signed in as analyst and admin ana showing both flights and weather sources, the planes table, and Allow group analysts access badges](../../assets/images/share/access-analyst-dark.webp#only-dark){ .lumen-shot }
<figcaption>Signed in as <code>ana</code> (analyst and admin: <code>analysts</code>, <code>ops-admins</code>): both sources and all five tables are visible, with access badges and admin controls.</figcaption>
</figure>

When `victor` opens **Data > Tables**, Lumen hides the `weather` source and the `planes` table completely. On **Data > Metrics**, `fleet_age` is hidden too, and the assistant cannot list or query any restricted table or metric on his behalf.

<figure class="lumen-figure" markdown>
![Data Tables view signed in as viewer victor showing only the flights source with airlines, airports and flights, while weather and planes are hidden](../../assets/images/share/access-viewer-light.webp#only-light){ .lumen-shot }
![Data Tables view signed in as viewer victor showing only the flights source with airlines, airports and flights, while weather and planes are hidden](../../assets/images/share/access-viewer-dark.webp#only-dark){ .lumen-shot }
<figcaption>Signed in as <code>victor</code> (viewers): only <code>flights</code> (<code>airlines</code>, <code>airports</code>, <code>flights</code>) is visible; <code>planes</code> and <code>weather</code> are hidden.</figcaption>
</figure>

## Edit access rules in the app

Admins can inspect effective rules (a resource's own rule plus every rule it inherits) and edit them live from **Data > Tables** and **Data > Metrics**. Saving updates `flowdash.yaml` and takes effect across active sessions without restarting.

Lumen checks every draft against the saving admin's session identity and refuses to save a deny rule that would lock the admin out.

## Verify dashboards headlessly per persona

Before deploying changes to `flowdash.yaml` or starter dashboards, run `check.py` in `examples/flowdash/nyc_flights` to validate and preview every dashboard under each persona:

```bash
cd examples/flowdash/nyc_flights
python check.py
python check.py --as victor
```

```text title="Output (abridged)"
== airport-operations.yaml: ok
== carrier-scorecard.yaml: ok, 1 node(s) refused by access rules as expected
  issue: nodes.fleet.config: The app defines no metric `fleet_age`; its metrics are: `departures`, `carrier_ranking`, `busiest_routes`.
== weather-and-fleet.yaml: ok, 4 node(s) refused by access rules as expected
  issue: nodes.weather_source.config: The app provides no source `weather`; its sources are: `flights`.
  issue: nodes.fleet.config: The app defines no metric `fleet_age`; its metrics are: `departures`, `carrier_ranking`, `busiest_routes`.
  issue: nodes.profile.config: The app defines no analysis `delay_profile` available to this session.
```

Each refused node also prints a JSON details line (omitted above). Both commands exit `0` when only the expected restricted nodes are refused, and exit `1` on any unexpected validation or runtime failure.

!!! tip "Restrict dashboards alongside data"
    Data rules prevent unauthorized queries even if someone opens a dashboard that uses restricted sources. To hide the dashboard itself from viewers, also set dashboard-level permissions in FlowDash's Share dialog or when seeding dashboards.

!!! flowdash "In FlowDash's docs"
    Identity resolution, dashboard sharing roles and identity-provider group mapping are covered in FlowDash's docs. See [Manage Permissions](https://panel-extensions.github.io/panel-flowdash/how-to/manage-permissions/) and [Use Your Identity Provider's Groups](https://panel-extensions.github.io/panel-flowdash/how-to/identity-provider-groups/).
