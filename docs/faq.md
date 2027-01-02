# FAQ

<p class="lead">Short answers to the questions people ask when they start with Lumen 2.0, with links to the pages that cover each one.</p>

## What is Lumen?

Lumen is an open-source Python library for asking questions of your data in plain words and building dashboards and reports on the answers. It writes SQL and chart specs, runs the queries in your own data's engine (DuckDB, a SQL database or a warehouse) and shows every step, so you can check what an answer is based on.

You use it in two ways: `lumen serve` opens a web app for a team, and `lumen.read(...).ask(...)` answers questions from a notebook or script. [Install and run Lumen](get-started/install.md) gets you started with both.

## How do Lumen and FlowDash relate?

[FlowDash](https://github.com/panel-extensions/panel-flowdash) is the app: Home, Ask, Explore, the dashboard editor, reports, sign-in and sharing. Lumen adds the data side: sources, SQL and metric nodes, the catalog, access rules for data, and the assistant's knowledge of your tables and documents. [Lumen and FlowDash](concepts/lumen-and-flowdash.md) explains who owns what.

## Is Lumen free?

Yes. Lumen is open source under the BSD 3-Clause license. What you pay for is the model provider's API, if you use a hosted model, and any hosting.

## Can I run it without sending data to a cloud model?

Yes. Serve a model locally with Ollama and point Lumen at it:

```bash
ollama pull gpt-oss:20b
lumen serve penguins.csv --agent-model ollama:gpt-oss:20b
```

[Run on local models](how-to/models/local-models.md) covers context length and which local models work well. With a hosted model, queries still run on your machine or database; the `share` setting decides whether prompts may contain values from your data, see [What goes to the LLM provider](reference/notebook.md#what-goes-to-the-llm-provider).

## Which model providers can I use?

Any model pydantic-ai supports: OpenAI, Azure OpenAI, OpenRouter, Anthropic, Google Gemini, Mistral, Groq, AWS Bedrock and OpenAI-compatible local servers such as Ollama. [Choose models and providers](how-to/models/providers.md) lists the model prefix, install extra and API key variable for each, and shows how to offer several models in a picker.

## The app opens, but there is no assistant. Why?

The app has no assistant until it has a model. Pass one with `--agent-model`, or list models in the project file's `ai:` section:

```bash
lumen serve penguins.csv --agent-model openai:gpt-6-luna
```

Set the provider's API key, here `OPENAI_API_KEY`, in the environment you start the server from.

## How do I ask about a DataFrame I already have?

Pass it to `lumen.read`. A dict names the tables and puts them in one source, so a question can join them:

```python
import lumen
import pandas as pd

orders = pd.DataFrame({"region": ["east", "west", "west"], "amount": [30, 20, 5]})
source = lumen.read({"orders": orders})
answer = source.ask("Total amount by region?", llm="openai:gpt-6-luna")
answer.data
```

To serve DataFrames in the app, pass the source `lumen.read` returns to `build_routes` in your own Panel server, see [Embed Lumen in your app](how-to/extend/embed.md).

## Where are dashboards saved?

In a SQLite database, `dashboards.db` in the directory you ran `lumen serve` from, together with reports and chats. `--db-path` puts it elsewhere. [Deploy to a cloud host](how-to/share/deploy.md) shows how to keep it on a server whose disk does not last.

## How do I check a dashboard in CI?

Download the dashboard as YAML and run it with `lumen run`, which needs no server and no model and exits non-zero when a node fails or the data no longer matches the dashboard, see [Command line](reference/cli.md#lumen-run).

## How do I add sign-in?

`lumen serve` takes Panel's basic auth and OAuth options. [Sign in and share](how-to/share/sign-in.md) sets them up and names the first admin, and [Control who sees which data](how-to/share/access-rules.md) limits sources, tables and metrics per group.

## What happened to `lumen-ai serve` and YAML dashboards?

Lumen 2.0 removed the Lumen AI explorer, its `lumen-ai serve` command and the 1.x YAML dashboards. Ask in the app served by `lumen serve`, or use the notebook API. [What's removed in 2.0](concepts/lumen-and-flowdash.md#whats-removed-in-20) lists each removed piece and what replaces it, and the [1.x docs](https://lumen.holoviz.org/en/docs/1.4.0/) still describe the old ones.

## Where do I ask for help?

On [Discourse](https://discourse.holoviz.org/c/lumen/14) or [Discord](https://discord.com/invite/rb6gPXbdAr). Report bugs as [GitHub issues](https://github.com/holoviz/lumen/issues).
