---
hide:
  - navigation
  - toc
---

<div class="lumen-landing" markdown>

<section class="lumen-hero" markdown>

![231,990,842 AIS ship positions in US waters in March 2024, each pixel coloured by the most common vessel type](assets/images/landing/ship-traffic-national.webp){ .lumen-hero__map }

<div class="lumen-hero__copy" markdown>

<p class="lumen-eyebrow">Lumen 2.0 · the data and AI layer for FlowDash</p>

# Ask your data, **check the answer**, build the dashboard

Lumen connects to your sources, runs SQL where the data lives and works with the model you choose. Dashboards draw hundreds of millions of points with datashader, and every chart, card and map answers the same brush.

[:material-play: Get started](get-started/install.md){ .md-button .md-button--primary }
[Explore 232M ship positions](https://panel-extensions.github.io/panel-flowdash/examples/ship-traffic/){ .md-button }

```bash
pip install lumen
```

</div>

<div class="lumen-hero__stats"><div><b>231,990,842</b>AIS positions</div><div><b>39,183</b>vessels</div><div><b>20 to 50 ms</b>per pan or zoom</div></div>

<div class="lumen-hero__caption">
<b>232 million ship positions, rendered and brushed live</b>
<span>Every AIS report NOAA published for US waters around the Key Bridge collapse, March 2024. Each pixel shows the most common vessel type.</span>
<span class="lumen-legend"><span><i style="background:#4FC3F7"></i>Cargo</span><span><i style="background:#FF9F43"></i>Tanker</span><span><i style="background:#5BE584"></i>Passenger</span><span><i style="background:#E86BF0"></i>Tug and tow</span><span><i style="background:#FFD84D"></i>Fishing</span><span><i style="background:#FF5C6C"></i>Pleasure</span></span>
</div>

</section>

<section class="lumen-band" markdown>

## What you can do

<p class="lumen-sub">One app for asking, checking and sharing, on the data you already have, at the size it already is.</p>

<div class="lumen-features" markdown>

<div class="lumen-card lumen-card--wide" markdown>

![The Every ship in US waters dashboard with a box brushed over the Gulf coast: 111,553,784 positions, 14,992 vessels, a bar chart by vessel type and a speed histogram](assets/images/landing/ship-traffic-brush-light.webp#only-light)
![The Every ship in US waters dashboard with a box brushed over the Gulf coast: 111,553,784 positions, 14,992 vessels, a bar chart by vessel type and a speed histogram](assets/images/landing/ship-traffic-brush-dark.webp#only-dark)

<div markdown>

<p class="lumen-card__title" markdown><span class="lumen-card__icon">:material-blur:</span>[Scale](how-to/dashboards/large-point-maps.md)</p>

Maps aggregate every row on the server with datashader, so a month of ship positions draws at full resolution. Drag a box over the Gulf and the cards, bars, histogram and daily counts switch to the 111 million positions inside.

<div class="lumen-stats"><div><b>232M</b>points on one map</div><div><b>~2 s</b>to update every linked chart</div><div><b>20 to 50 ms</b>per pan or zoom</div><div><b>10 GB</b>held on the server, capped by you</div></div>

</div>

</div>

<div class="lumen-card" markdown>

![The Ask home page with a question box, suggested questions and recent chats](assets/images/lumen-home-light.webp#only-light)
![The Ask home page with a question box, suggested questions and recent chats](assets/images/lumen-home-dark.webp#only-dark)

<p class="lumen-card__title" markdown>[Ask in plain words](how-to/chat/check-an-answer.md)</p>

Questions are suggested from your tables. Each answer is kept as a chat, with its chart, rows and SQL.

</div>

<div class="lumen-card" markdown>

![A chat answer quoting a PDF with a numbered source and its citation popover](assets/images/landing/document-citation.webp){ .lumen-shot--dim }

<p class="lumen-card__title" markdown>[Chat with your documents](how-to/share/signed-in-documents.md)</p>

Ask about PDFs and get numbered sources. Every quote is checked against the page it cites.

</div>

<div class="lumen-card" markdown>

![The NYC flight operations dashboard with KPI cards, a line chart of flights by month and delay charts by airport](assets/images/landing/nyc-dashboard-light.webp#only-light)
![The NYC flight operations dashboard with KPI cards, a line chart of flights by month and delay charts by airport](assets/images/landing/nyc-dashboard-dark.webp#only-dark)

<p class="lumen-card__title" markdown>[Turn answers into dashboards](how-to/dashboards/reports.md)</p>

Add an answer to a dashboard or a report, or ask the assistant to build one from a chat.

</div>

<div class="lumen-card" markdown>

![The Data section listing metrics from flowdash.yaml with their measures, dimensions, parameters and a Valid check](assets/images/lumen-data-light.webp#only-light)
![The Data section listing metrics from flowdash.yaml with their measures, dimensions, parameters and a Valid check](assets/images/lumen-data-dark.webp#only-dark)

<p class="lumen-card__title" markdown>[Share one set of definitions](configuration/flowdash.md#metrics)</p>

Metrics live in `flowdash.yaml`, are checked when the app starts and are used by every dashboard and the assistant.

</div>

</div>

</section>

<section class="lumen-band" markdown>

## Hundreds of millions of points, live

<p class="lumen-sub">Real captures from running apps. Each one links to the page that builds it.</p>

<div class="lumen-gallery" markdown>

<div class="lumen-tile" markdown>

![Ship traffic along the Gulf coast, zoomed from the national map](assets/images/landing/ship-traffic-gulf.webp)

<div class="lumen-tile__body" markdown>
<p class="lumen-tile__kicker">Ship traffic</p>
<p class="lumen-tile__title">The Gulf coast, lane by lane</p>
<p class="lumen-tile__text">Zoomed from the national map: Houston, the Mississippi and every offshore route, re-aggregated as you zoom.</p>
<p class="lumen-tile__link" markdown>[Ship traffic example](https://panel-extensions.github.io/panel-flowdash/examples/ship-traffic/)</p>
</div>

</div>

<div class="lumen-tile" markdown>

![Baltimore harbour coloured by period, before the Key Bridge collapse in blue and after in orange](assets/images/landing/ship-traffic-baltimore-light.webp#only-light)
![Baltimore harbour coloured by period, before the Key Bridge collapse in blue and after in orange](assets/images/landing/ship-traffic-baltimore-dark.webp#only-dark)

<div class="lumen-tile__body" markdown>
<p class="lumen-tile__kicker">Linked selections</p>
<p class="lumen-tile__title">Baltimore after the Key Bridge</p>
<p class="lumen-tile__text">Before in blue, after in orange. Brush the harbour and the charts beside it follow.</p>
<p class="lumen-tile__link" markdown>[Brush a large point map](how-to/dashboards/large-point-maps.md)</p>
</div>

</div>

<div class="lumen-tile" markdown>

![The 2010 US census, one point per person, each pixel shaded by the predominant group](assets/images/landing/census-2010.webp)

<span class="lumen-tile__badge">Proposed example</span>

<div class="lumen-tile__body" markdown>
<p class="lumen-tile__kicker">US census 2010</p>
<p class="lumen-tile__title">306.7 million people</p>
<p class="lumen-tile__text">One point per person, each pixel shaded by the predominant group in OKLCH.</p>
<p class="lumen-tile__link" markdown>[Census example](examples/index.md#us-census-2010)</p>
</div>

</div>

<div class="lumen-tile" markdown>

![Five million synthetic points around New York aggregated in the browser with WebGPU](assets/images/landing/webgpu-points.webp)

<span class="lumen-tile__badge">Synthetic points</span>

<div class="lumen-tile__body" markdown>
<p class="lumen-tile__kicker">In the browser</p>
<p class="lumen-tile__title">5 million points on the GPU</p>
<p class="lumen-tile__text">datashader-js aggregates a 2880 × 1800 grid with WebGPU in 311 ms.</p>
<p class="lumen-tile__link" markdown>[How the map aggregates](concepts/queries.md)</p>
</div>

</div>

</div>

</section>

<section class="lumen-band" markdown>

## Find your way

<p class="lumen-sub">The docs are organised by what you want to do.</p>

<div class="lumen-tasks" markdown>

<div class="lumen-card" markdown>
<p class="lumen-card__title" markdown><span class="lumen-card__icon">:material-rocket-launch-outline:</span>Install and run</p>
<p markdown>Serve a CSV with a model in one command, then your own data.</p>
<p class="lumen-card__links" markdown>[Install and run](get-started/install.md) [First dashboard](get-started/first-dashboard.md)</p>
</div>

<div class="lumen-card" markdown>
<p class="lumen-card__title" markdown><span class="lumen-card__icon">:material-database-outline:</span>Connect data</p>
<p markdown>Files, DuckDB, PostgreSQL, Snowflake, BigQuery, metrics and the catalog.</p>
<p class="lumen-card__links" markdown>[SQL databases](configuration/sources.md#database-connections) [Metrics](configuration/flowdash.md#metrics) [Catalog](how-to/data/catalog.md)</p>
</div>

<div class="lumen-card" markdown>
<p class="lumen-card__title" markdown><span class="lumen-card__icon">:material-forum-outline:</span>Chat with data and documents</p>
<p markdown>Ask, check the steps and SQL, and cite PDFs page by page.</p>
<p class="lumen-card__links" markdown>[Check an answer](how-to/chat/check-an-answer.md) [Add PDFs](configuration/flowdash.md#upload-private-documents)</p>
</div>

<div class="lumen-card" markdown>
<p class="lumen-card__title" markdown><span class="lumen-card__icon">:material-view-dashboard-outline:</span>Dashboards and reports</p>
<p markdown>Lumen's nodes, datashaded maps, brushing, global filters and reports.</p>
<p class="lumen-card__links" markdown>[Lumen nodes](configuration/flowdash.md#nodes) [Large point maps](how-to/dashboards/large-point-maps.md) [Reports](how-to/dashboards/reports.md)</p>
</div>

<div class="lumen-card" markdown>
<p class="lumen-card__title" markdown><span class="lumen-card__icon">:material-shield-account-outline:</span>Share, permissions and deploy</p>
<p markdown>Access rules per source, table and metric; sign-in; a cloud deploy.</p>
<p class="lumen-card__links" markdown>[Access rules](how-to/share/access-rules.md) [Sign in](how-to/share/sign-in.md) [Deploy](how-to/share/deploy.md)</p>
</div>

<div class="lumen-card" markdown>
<p class="lumen-card__title" markdown><span class="lumen-card__icon">:material-brain:</span>Models and providers</p>
<p markdown>OpenAI, Anthropic, OpenRouter or a local model through Ollama.</p>
<p class="lumen-card__links" markdown>[Choose models](how-to/models/providers.md) [Local models](how-to/models/local-models.md) [Evaluate](how-to/models/evaluate.md)</p>
</div>

<div class="lumen-card" markdown>
<p class="lumen-card__title" markdown><span class="lumen-card__icon">:material-puzzle-outline:</span>Extend</p>
<p markdown>Analyses in Python, new sources, tools through MCP, your own components.</p>
<p class="lumen-card__links" markdown>[Write an analysis](configuration/analyses.md) [Embed](configuration/flowdash.md#in-your-own-app)</p>
</div>

<div class="lumen-card" markdown>
<p class="lumen-card__title" markdown><span class="lumen-card__icon">:material-code-braces:</span>Reference</p>
<p markdown>Command line, project file sections, nodes and the Python API.</p>
<p class="lumen-card__links" markdown>[CLI](configuration/cli.md) [API](reference/api.md)</p>
</div>

</div>

</section>

<section class="lumen-band lumen-quickstart" markdown>

<div markdown>

## Quickstart

<p class="lumen-sub">Pick your model, point Lumen at a file, folder, URL or connection string, and open Ask.</p>

!!! info "Lumen 1.x"
    The `lumen-ai serve` explorer and YAML dashboards are documented in the [1.x docs](https://lumen.holoviz.org/en/docs/1.4.0/). [Moving from 1.x](configuration/flowdash.md#whats-removed-in-20) lists what changed.

Until Lumen 2.0 is released, `pip install lumen` gets 1.x. Lumen 2.0 also needs an unreleased panel-flowdash, which builds its components with esbuild, so install both from git with Node.js and `esbuild` on your `PATH`:

```bash
pip install "panel-flowdash[agent] @ git+https://github.com/panel-extensions/panel-flowdash@977a961de02ea3db9c0b8cd5e38f38061610cb48" "lumen @ git+https://github.com/holoviz/lumen@branch_2.0"
```

</div>

<div markdown>

=== "OpenAI"

    ```bash
    export OPENAI_API_KEY=sk-...
    lumen serve https://datasets.holoviz.org/penguins/v1/penguins.csv \
      --agent-model openai:gpt-6-luna --show
    ```

=== "Anthropic"

    ```bash
    pip install anthropic
    export ANTHROPIC_API_KEY=sk-ant-...
    lumen serve https://datasets.holoviz.org/penguins/v1/penguins.csv --agent-model anthropic:claude-sonnet-5-5
    ```

=== "OpenRouter"

    ```bash
    export OPENROUTER_API_KEY=sk-or-...
    lumen serve https://datasets.holoviz.org/penguins/v1/penguins.csv --agent-model openrouter:openai/gpt-6-luna
    ```

=== "Local (Ollama)"

    ```bash
    pip install ollama
    ollama pull gpt-oss:20b
    lumen serve https://datasets.holoviz.org/penguins/v1/penguins.csv --agent-model ollama:gpt-oss:20b
    ```

</div>

</section>

<section class="lumen-flowdash" markdown>

<div class="lumen-layers"><div><b>FlowDash</b><span>app, editor, sharing</span></div><div class="lumen-layers__lumen"><b>Lumen</b><span>data, SQL, agent, documents</span></div><div><b>Your data</b><span>files, warehouses</span></div></div>

<div markdown>
<p class="lumen-card__title">Built on FlowDash</p>
<p>The app, the dashboard editor, sign-in, comments and scheduling are FlowDash's, and its docs cover them. These docs cover what Lumen adds: sources, SQL, metrics, the assistant and documents.</p>
</div>

[FlowDash docs :material-arrow-top-right:](https://panel-extensions.github.io/panel-flowdash/){ .md-button }

</section>

</div>
