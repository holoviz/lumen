# Plot hundreds of millions of points

<div class="lumen-meta" markdown>
<span class="lumen-chip">:material-account-outline: Builder · Developer</span>
<span class="lumen-chip">:material-file-code-outline: Python · dashboard YAML</span>
</div>

<p class="lead">Draw every row of a large table on a map with FlowDash's <code>DatashaderLayer</code>, then brush a region or a chart and let the counts and charts beside it follow.</p>

!!! info "Before you start"
    Install the points extra, `pip install "panel-flowdash[points]"`, and set `FLOWDASH_DATASHADER_BUNDLE` to the datashader-js bundle the browser runs. Use only a trusted build, since the browser runs it. FlowDash's [Brush a large point map](https://panel-extensions.github.io/panel-flowdash/how-to/link-selections/#brush-a-large-point-map) says how to build it. The basemap needs an internet connection and the browser needs WebGL.

## Make a sample table

This script writes 10 million ship positions around six North Sea and Baltic ports to `ships.parquet` (about 140 MB). Change `n` for more or fewer rows.

```python title="make_ships.py"
import numpy as np
import pandas as pd

n = 10_000_000
rng = np.random.default_rng(0)
# Rotterdam, Hamburg, Antwerp, Le Havre, Felixstowe and Gdansk
ports = np.array(
    [[4.1, 51.95], [9.95, 53.55], [4.4, 51.25], [0.1, 49.5], [1.35, 51.95], [18.65, 54.4]],
    dtype="float32",
)
port = ports[rng.integers(0, len(ports), n)]
distance = rng.gamma(1.5, 0.35, n).astype("float32")
angle = rng.uniform(0, 2 * np.pi, n).astype("float32")
kinds = ["Cargo", "Tanker", "Passenger", "Fishing"]
pd.DataFrame({
    "lon": port[:, 0] + 1.6 * distance * np.cos(angle),
    "lat": port[:, 1] + distance * np.sin(angle),
    "kind": pd.Categorical.from_codes(rng.choice(4, n, p=[0.5, 0.25, 0.15, 0.1]), kinds),
    "speed": np.clip(rng.normal(11, 4, n), 0, 30).astype("float32"),
}).to_parquet("ships.parquet", index=False)
```

```bash
python make_ships.py
```

## Give the map every row

A map fed by a **Lumen Table** or **Lumen SQL** node draws at most the first 100,000 rows, the row ceiling every Lumen query has (see [Lumen nodes](../../reference/nodes.md#what-an-output-carries)). The map does not say it cut the rows, so a larger table looks complete when it is not. To draw every row, give the map a DuckDB relation over the file instead. A small component outputs one, declared with `share_data` so every open map shares one copy of its columns:

```python title="ship_points.py"
from pathlib import Path

import duckdb
import panel as pn

from panel_flowdash import register, share_data

DATA = Path(__file__).parent / "ships.parquet"


@register(
    component=True,
    page=False,
    title="Ship positions",
    icon="directions_boat",
    provides=[{"key": "positions", "type": "DataFrame", "label": "Ship positions"}],
)
def ship_positions(config):
    positions = duckdb.connect().read_parquet(str(DATA))
    stat = DATA.stat()
    config.positions = share_data(positions, ("ships.positions", stat.st_mtime_ns, stat.st_size))
    return pn.ui.Markdown(f"**Ship positions** from `{DATA.name}`")


__flowdash_components__ = {"Sources/ship_positions": ship_positions}
```

The key holds the file's modification time and size, so a new file loads afresh. `lumen serve` takes no component libraries, so serve the app from a short script with `build_routes` (see [Embed Lumen in your app](../extend/embed.md)). The map reads `ships.parquet` through the component; passing the file to `build_routes` as well puts it in **Data** and **Ask**:

```python title="serve.py"
import panel as pn

from bokeh.embed.bundle import extension_dirs
from bokeh.server.views.multi_root_static_handler import MultiRootStaticHandler

from lumen.flowdash.app import build_routes

routes = build_routes(["ships.parquet"], component_libraries=["ship_points"], db_path="dashboards.db")
extensions = (r"/.+/static/extensions/(.*)", MultiRootStaticHandler, {"root": extension_dirs})

pn.serve(
    routes,
    port=5077,
    address="127.0.0.1",
    show=False,
    location=True,
    subpaths=True,
    extra_patterns=[extensions],
    websocket_origin=["localhost:5077", "127.0.0.1:5077"],
)
```

```bash
python serve.py
```

!!! warning "The component reads the file directly"
    Lumen's [access rules](../share/access-rules.md) and row ceiling apply to Lumen's nodes, not to your component. Everyone who can open a dashboard using it sees every row, so only serve data this way that everyone with access to the dashboard may see.

## Build the dashboard

Save this dashboard, open `http://127.0.0.1:5077/dashboards`, and choose **Import a file** under the arrow beside **New dashboard**:

```yaml title="ship-map.yaml"
flowdash: 1
title: Ship positions
nodes:
  ships:
    component: Sources/ship_positions
    position: [0, 0]
  count:
    component: Widgets/KPI
    config: {label: Positions, column: speed, aggregation: count, format: ",.0f", delta: none}
    position: [400, -200]
  map:
    component: Views/DeckGL
    config:
      spec:
        initialViewState: {longitude: 7, latitude: 52, zoom: 4.5}
        layers:
          - "@@type": DatashaderLayer
            getPosition: "@@=[lon, lat]"
            category: kind
            selectionFields: [speed]
    position: [400, 0]
  speeds:
    component: Views/VegaLite
    config:
      spec:
        title: Speed (knots)
        params:
          - name: brush
            select: {type: interval, encodings: [x]}
        mark: bar
        encoding:
          x: {field: speed, type: quantitative, bin: {step: 1}, title: Speed (knots)}
          y: {aggregate: count, type: quantitative, title: Positions}
    position: [400, 300]
edges:
  - {from: ships.positions, to: count.data}
  - {from: ships.positions, to: map.data}
  - {from: ships.positions, to: speeds.data}
layout:
  tiles:
    - {node: ships, visible: false}
    - {node: count, width: 33.33, height: 130}
    - {node: speeds, width: 66.67, height: 130}
    - {node: map, width: 100, height: 560}
```

The KPI counts all 10,000,000 positions and the histogram bins every speed. Both push their aggregates into DuckDB, so neither loads the rows into pandas. The map reads the positions, the category and the `selectionFields` once, aggregates them on the server and colours each pixel by the most common `kind`.

## Brush the map and the chart

Choose **Box** or **Lasso** above the map and drag over a region. The KPI and the histogram switch to the positions inside it, and the map dims the rest. Brush the histogram to highlight those speeds on the map, or click a legend entry to pick one kind. **Clear** removes the map's selection and leaves a brush on the histogram in place.

<figure class="lumen-figure" markdown>
![Ship positions dashboard with a box drawn over northern Germany and Poland on a datashaded map of 10 million positions, a KPI counting 524,587 positions inside the box and a speed histogram highlighting them](../../assets/images/dashboards/ship-map-light.webp#only-light){ .lumen-shot }
![Ship positions dashboard with a box drawn over northern Germany and Poland on a datashaded map of 10 million positions, a KPI counting 524,587 positions inside the box and a speed histogram highlighting them](../../assets/images/dashboards/ship-map-dark.webp#only-dark){ .lumen-shot }
<figcaption>A box over northern Germany and Poland selects 524,587 of the 10,000,000 positions. The KPI counts them and the histogram highlights their speeds.</figcaption>
</figure>

Links need no edges between the views: FlowDash links every view fed from the same data. Which selections reach a view, and how to switch a chart to **Filter instead of highlight**, are in FlowDash's [Link Selections](https://panel-extensions.github.io/panel-flowdash/how-to/link-selections/).

## Set the memory cap

The server keeps the map's columns in memory: 4 bytes a row for float32 coordinates, 32-bit numbers and categories, and 8 for other numbers and dates. The sample's `lon`, `lat`, `kind` and `speed` take 16 bytes a row once loaded, 160 MB for 10 million rows. The check before loading counts more: DuckDB reads the Parquet file's `kind` as text, not as a category, so the sample needs a cap of about 230 MB. A map may hold 4 GiB by default. Above that cap, or above a cap you set, the map refuses to load and says *Point columns exceed the memory cap. Filter the source or project fewer columns.* Raise the cap with `FLOWDASH_DATASHADER_MAX_BYTES` before starting the server:

```bash
export FLOWDASH_DATASHADER_MAX_BYTES=10e9
python serve.py
```

Maps over data declared with the same `share_data` key, columns and filters share one copy, and the cap covers all of them together. A map with other columns or global filters holds a copy of its own, and is refused while the others fill the cap. List in `selectionFields` only the columns other charts brush, since each one adds to every row.

!!! tip "232 million positions"
    FlowDash's [ship traffic example](https://panel-extensions.github.io/panel-flowdash/examples/ship-traffic/) maps every AIS position in US waters for 30 days, 232 million of them, with the same layer and a shared DuckDB relation. It raises the cap to 10 GB for the roughly 8.4 GB its national map holds.

## See also

- [Embed Lumen in your app](../extend/embed.md): the `build_routes` options `serve.py` uses.
- [Add your own components](../extend/components.md): more on component libraries next to Lumen's nodes.
- [Write a report with live numbers](reports.md): put the counts from a dashboard like this one in prose.

!!! flowdash "In FlowDash's docs"
    The layer, its bundle, selections and `share_data` are covered in FlowDash's docs. See [Link Selections](https://panel-extensions.github.io/panel-flowdash/how-to/link-selections/), the [ship traffic example](https://panel-extensions.github.io/panel-flowdash/examples/ship-traffic/) and [Register Components](https://panel-extensions.github.io/panel-flowdash/how-to/register-components/).
