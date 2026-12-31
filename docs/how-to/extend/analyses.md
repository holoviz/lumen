# Write an analysis

<div class="lumen-meta" markdown>
<span class="lumen-chip">:material-account-outline: Developer</span>
<span class="lumen-chip">:material-file-code-outline: Python · flowdash.yaml</span>
</div>

<p class="lead">Subclass <code>lumen.analysis.Analysis</code> to run deterministic Python calculations as a <code>Lumen/analysis</code> dashboard node and expose them to the assistant, with optional access rules.</p>

!!! note "Before you start"
    You have Lumen 2.0 installed and serve data with `lumen serve` or `build_routes`. Analyses run host-registered Python code; dashboard YAML never imports Python modules by path.

## Subclass `Analysis`

An analysis is a `param.ParameterizedFunction` subclass from `lumen.analysis`. Declare required input columns in `columns`, add any configurable parameters with `param`, and implement `__call__(self, pipeline, context)`.

```python title="analyses.py"
import pandas as pd
import param

from lumen.analysis import Analysis


class DelayProfile(Analysis):
    """Split departures into delay bands with the share of flights in each."""

    columns = ["dep_delay"]

    on_time_minutes = param.Integer(
        default=15,
        bounds=(0, 44),
        doc="Maximum delay in minutes that still counts as on time.",
    )

    def __call__(self, pipeline, context):
        data = pipeline.data
        delay = data["dep_delay"]
        weights = data["flights"] if "flights" in data else pd.Series(1, index=data.index)
        late = self.on_time_minutes
        labels = [
            f"On time ({late} min or less)",
            f"{late} to 45 min late",
            "45 min to 2 h late",
            "More than 2 h late",
        ]
        bands = pd.cut(delay, bins=[-float("inf"), late, 45, 120, float("inf")], labels=labels)
        counts = weights.groupby(bands, observed=False).sum().reindex(labels, fill_value=0)
        counts = counts.rename_axis("band").reset_index(name="flights")
        counts["band"] = counts["band"].astype(str)
        cancelled = pd.DataFrame({"band": ["Cancelled"], "flights": [int(weights[delay.isna()].sum())]})
        frame = pd.concat([counts, cancelled], ignore_index=True)
        frame["share"] = frame["flights"] / max(int(frame["flights"].sum()), 1)
        frame.insert(0, "order", range(len(frame)))
        return frame
```

Key hooks on `Analysis`:

- `columns`: required column names checked before the input rows are fetched. Put a tuple such as `("lat", "latitude")` inside `columns` when any one of those names satisfies the requirement.
- Subclass `param` attributes: exposed in the node's `params` config and to the assistant with their docstrings, defaults, bounds and choices. List column-picking parameter names in `_field_params` so the node validates them against the upstream columns and populates `param.Selector` choices automatically.
- `applies(cls, pipeline)`: optional classmethod (sync or `async`) for checks beyond column names, such as minimum row counts or value ranges.
- `context`: a mapping containing `"pipeline"`, `"source"`, `"table"` and `"data"` when fed by a Lumen pipeline.

## Declare input and return types

By default, `__call__` receives a bounded `Pipeline` (up to the dashboard's row ceiling, 100,000 rows by default). Annotate the first parameter of `__call__` (or declare a matching `param.DataFrame` / `param.ClassSelector`) to receive another input type instead:

| First argument annotation | Input passed to `__call__` |
| --- | --- |
| `Pipeline` or omitted | Bounded `lumen.pipeline.Pipeline` with `.data` populated |
| `pd.DataFrame`, `pl.DataFrame`, `pl.LazyFrame`, `nw.DataFrame`, `nw.LazyFrame`, `pa.Table` | The pipeline's rows converted to that frame type |
| `xr.Dataset` | Gridded `xarray.Dataset` from `pipeline.to_dataset()` (uncapped) |
| Any other class (for example `AnnData`) | Domain object passed directly from an upstream node |

What `__call__` returns determines which outputs of the `Lumen/analysis` node are populated:

| Return value | Node output and tile behavior |
| --- | --- |
| `Pipeline` or any Narwhals-compatible frame (`pd.DataFrame`, `pl.DataFrame`, `pa.Table`) | `result` (a `Pipeline` that feeds charts, tables, KPIs or downstream Lumen nodes); tile previews rows |
| Panel `Viewable` (for example `pn.ui.Column`, `pn.ui.Tabulator`, `pn.ui.Alert`) or object Panel renders | `view` output and tile body |
| Domain object (`xr.Dataset` or object Panel prints as `Str`) | `object` output for another analysis node, plus Panel representation on `view` |

!!! note "Analyses on published document tables"
    An analysis running on a published document table must return a DataFrame or a `Pipeline` derived from that same document table, never a Panel view or arbitrary object, so Lumen can enforce document access checks on every read.

## Register and serve the analysis

Register analyses on the host either from the command line or in Python. Pass classes (or configured `.instance(...)` objects); do not call `MyAnalysis()`, because `ParameterizedFunction` executes `__call__` when called.

=== "CLI (`--analysis`)"

    Define a named instance in `analyses.py` so the CLI registers it under `delay_profile` (matching the dashboard YAML and access rules below):

    ```python title="analyses.py"
    delay_profile = DelayProfile.instance(name="delay_profile")
    ```

    ```bash
    lumen serve data/flights data/weather.db --project flowdash.yaml \
      --analysis analyses.py:delay_profile
    ```

    `--analysis` keys each entry by its `name` attribute (the class name for a class, or the `name=` passed to `.instance(...)`). Pass `module:attr`, `path/to/file.py:attr`, or a module/file path without `:attr` to load every `Analysis` subclass defined in it. Repeat `--analysis` to load several.

=== "Python (`build_routes`)"

    ```python
    import panel as pn

    from analyses import DelayProfile
    from lumen.flowdash.app import build_routes

    routes = build_routes(
        ["data/flights", "data/weather.db"],
        project="flowdash.yaml",
        analyses={"delay_profile": DelayProfile},
    )
    pn.serve(routes, port=5077, show=False)
    ```

    Passing a list (`analyses=[DelayProfile]`) registers each entry under its `name` attribute (the class name by default). Passing a dict lets you choose stable names such as `"delay_profile"` for dashboards and access rules.

=== "Live editor (`bind_analysis`)"

    ```python
    from lumen.flowdash import bind_analysis, unbind_analysis

    bind_analysis(editor, DelayProfile, name="delay_profile")
    # Later, to remove it and refresh nodes:
    unbind_analysis(editor, "delay_profile")
    ```

## Use the `Lumen/analysis` node

Every registered analysis the signed-in user may access appears in the component palette as `<name> (analysis)` and in the assistant's `list_tables` output so the assistant can place it with `add_analysis`.

In dashboard YAML, wire a Lumen SQL, Table, Metric or Filter node into `pipeline`, pick the registered `analysis` name, pass `params`, and wire `result`, `view` or `object` downstream:

```yaml title="dashboards/weather-and-fleet.yaml (excerpt)"
nodes:
  delays:
    component: Lumen/sql
    config:
      table: delays
      sql: SELECT dep_delay, COUNT(*) AS flights FROM flights GROUP BY dep_delay
  profile:
    component: Lumen/analysis
    config:
      analysis: delay_profile
      params: {on_time_minutes: 15}
  profile_chart:
    component: Views/VegaLite
    config:
      spec:
        title: Departures by delay band
        mark: {type: bar, tooltip: true}
        encoding:
          x: {field: band, type: nominal, sort: {field: order}, title: null}
          y: {field: share, type: quantitative, title: Share of departures, axis: {format: "%"}}
edges:
  - {from: flights_source.source, to: delays.source}
  - {from: delays.result, to: profile.pipeline}
  - {from: profile.result, to: profile_chart.data}
```

Global dashboard filters apply to the input pipeline before the analysis runs, so filtering by airport re-runs `DelayProfile` on just that airport's departures. If the input or output reaches the row ceiling, Lumen attaches a `First N rows` provenance warning to downstream views.

<figure class="lumen-figure" markdown>
![Weather and fleet dashboard showing the Departures by delay band chart produced by the DelayProfile analysis node](../../assets/images/extend/analysis-tile-light.webp#only-light){ .lumen-shot }
![Weather and fleet dashboard showing the Departures by delay band chart produced by the DelayProfile analysis node](../../assets/images/extend/analysis-tile-dark.webp#only-dark){ .lumen-shot }
<figcaption>The <em>Weather and fleet</em> dashboard in <code>examples/flowdash/nyc_flights</code>: the <em>Departures by delay band</em> tile renders the output of the <code>delay_profile</code> analysis node.</figcaption>
</figure>

## Restrict who can run an analysis

Add an `analyses:` section to `flowdash.yaml` to restrict registered analyses by user or group. The project file only sets access rules; it never imports code.

```yaml title="flowdash.yaml"
analyses:
  delay_profile:
    access:
      allow_groups: [analysts]
```

You can also pass `analysis_access={"delay_profile": {"allow_groups": ["analysts"]}}` to `build_routes`, or `access={"allow_groups": ["analysts"]}` to `bind_analysis`. Users who do not match the rule do not see the analysis in the palette or in `list_tables`, and any node naming it reports that no such analysis is available to their session.

!!! warning "Match the registered analysis name"
    A rule naming an unregistered analysis (for example `delay_profile` when the host registered `DelayProfile`) is ignored with a log warning and does not deny access to anything. Check that the key under `analyses:` matches the registered name exactly.

To require interactive approval before the assistant places an analysis node, add `"Lumen/analysis"` to `agent_sensitive_components` in `build_routes` (see [Give the assistant tools](tools.md#control-approvals)).

## See also

- [Customize the assistant](assistant.md) for adding domain guidance alongside your analyses.
- [Embed Lumen in your app](embed.md) for serving `build_routes` with custom analyses and access rules in code.

!!! flowdash "In FlowDash's docs"
    Node configuration, global filters and project permissions are FlowDash's. See [Configure Nodes](https://panel-extensions.github.io/panel-flowdash/how-to/configure-nodes/), [Filter Dashboards](https://panel-extensions.github.io/panel-flowdash/how-to/filter-dashboards/) and [Manage Permissions](https://panel-extensions.github.io/panel-flowdash/how-to/manage-permissions/).
