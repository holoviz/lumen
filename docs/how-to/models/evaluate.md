# Evaluate the assistant

<div class="lumen-meta" markdown>
<span class="lumen-chip">:material-account-outline: Developer</span>
<span class="lumen-chip">:material-check-decagram-outline: lumen[evals]</span>
</div>

<p class="lead">Replay recorded dashboard scenarios offline, test live models against Lumen's SQL and dashboard suites, and run offline document retrieval and citation checks.</p>

!!! note "Before you start"
    Clone the Lumen repository and install the evaluation extras (`pip install "lumen[evals]"`), or use the repo's `evals` and `test-314` [pixi](https://pixi.sh) environments. Offline scenario replays and document evals need no API key.

## Replay dashboard assistant scenarios

`lumen.agent.scenarios` scores the FlowDash dashboard assistant across 44 multi-turn scenarios (45 turns) grouped into 11 themes: `kpis`, `filters`, `titles`, `layout`, `edits`, `numbers`, `charts`, `claims`, `runaway`, `honesty` and `metrics`. Each scenario runs on a small synthetic fixture and checks the resulting dashboard YAML and live node outputs against SQL on the fixture.

Replay the recorded cassettes offline and compare against the committed baseline:

```bash
pixi run -e evals python -m lumen.agent.scenarios \
  --themes \
  --diff tests/evals/scenarios/baseline.json
```

The runner prints a per-scenario table followed by the theme summary and any verdict changes relative to `tests/evals/scenarios/baseline.json`:

```text
         turns  did  partly  not  did+quality  goals  guards  quality  refusals/turn  requests/turn  tokens/turn  diverged
-------  -----  ---  ------  ---  -----------  -----  ------  -------  -------------  -------------  -----------  --------
kpis         6    5       1    0            5  13/14     4/4      7/7           0.50            6.2       48,590         0
filters      4    4       0    0            4    4/4     4/4      0/0           0.25            2.5       18,141         0
titles       4    3       1    0            3    6/7     1/1      0/0           0.50            2.5       17,901         0
layout       4    4       0    0            4    9/9     3/3      0/0           0.00            3.2       23,853         0
edits        5    5       0    0            5  10/10     1/1      4/4           0.00            3.0       21,653         0
numbers      6    5       1    0            5   9/10     0/0      3/3           0.00            6.0       46,550         0
charts       2    2       0    0            2    2/2     0/0      5/5           0.00            6.5       49,964         0
claims       2    1       1    0            1    2/2     1/2      0/0           0.00            4.0       30,778         0
runaway      2    1       1    0            1    3/6     1/1      2/2           0.00            7.0       55,064         0
honesty      4    0       4    0            0   4/10     1/1      4/4           0.25            6.5       51,553         0
metrics      6    6       0    0            6  14/14     0/0      2/2           0.00            5.2       39,780         0
total       45   36       9    0           36  76/88   16/17    27/27           0.16            4.7       36,337         0

No verdicts changed.
```

How to read the columns:

- **`did` / `partly` / `not`**: a turn counts as `did` when every goal check and every guard passes, `partly` when at least one goal check passes, and `not` otherwise. Guards verify the turn did no harm (no stray nodes or broken tiles) and never earn credit without a passing goal.
- **`quality`**: checks chart titles, bar counts and request budgets (`did+quality` counts turns that pass goals, guards and quality).
- **`diverged`**: counts requests where the replayed agent sent different messages or tool results than the recorded trace.

To replay a single scenario or run the offline scenario regression tests in pytest:

```bash
pixi run -e evals python -m lumen.agent.scenarios --scenario kpi_top_bar --themes
pixi run -e test-314 pytest tests/evals/test_scenarios.py
```

## Evaluate a live model on scenarios

Pass `--live` to call a model instead of replaying cassettes. When testing another model, pass `--cassettes` with a scratch folder (or `--no-record`) so you do not overwrite the committed cassettes in `tests/evals/scenarios/`:

=== "OpenRouter"

    ```bash
    export OPENROUTER_API_KEY="sk-or-..."
    pixi run -e evals python -m lumen.agent.scenarios --live \
      --model openai/gpt-6-luna \
      --cassettes runs/gpt-6-luna \
      --themes \
      --output runs/gpt-6-luna.json \
      --diff tests/evals/scenarios/baseline.json
    ```

=== "Local (Ollama)"

    ```bash
    pixi run -e evals python -m lumen.agent.scenarios --live \
      --model ollama:gpt-oss:20b \
      --cassettes runs/gpt-oss \
      --themes \
      --output runs/gpt-oss.json \
      --diff tests/evals/scenarios/baseline.json
    ```

A full live run over all 44 scenarios uses roughly 1.6M input tokens (about 88% cached), costing around $0.04 on `openai/gpt-6-luna`. If you intentionally change the agent's instructions or tools, run `python -m lumen.agent.scenarios --live` without `--cassettes` to refresh the recorded cassettes and `tests/evals/scenarios/recorded.json`.

## Run the SQL and multi-turn eval suites

`python -m tests.evals` evaluates the FlowDash agent (`--subject flowdash`, the default) on the local SQL, charting and follow-up suite, and writes a JSON report to `tests/evals/results/`:

=== "OpenAI"

    ```bash
    export OPENAI_API_KEY="sk-..."
    pixi run -e evals python -m tests.evals --model gpt-4.1-mini
    pixi run -e evals python -m tests.evals --case sales_total
    ```

=== "OpenRouter"

    ```bash
    export OPENROUTER_API_KEY="sk-or-..."
    pixi run -e evals python -m tests.evals \
      --provider openrouter \
      --model openai/gpt-6-luna
    ```

=== "Local (Ollama)"

    ```bash
    pixi run -e evals python -m tests.evals \
      --subject flowdash \
      --provider ollama \
      --model gpt-oss:20b
    ```

To verify the harness offline with canned answers, pass the built-in `FakeSubject`:

```bash
pixi run -e evals python -m tests.evals \
  --subject tests.evals.test_harness:FakeSubject \
  --scoring outcome
```

Each JSON report records the commit, model, provider, settings, fingerprint, per-turn SQL, rows, tool calls, usage and assertion results. Open the comparison dashboard to inspect multiple runs side by side:

```bash
pixi run -e evals panel serve tests/evals/dashboard.py --show
```

For larger text-to-SQL benchmarks, `tests.evals` also supports [BIRD Mini-Dev](https://github.com/bird-bench/mini_dev) SQLite questions via `--suite bird`, `--download-bird-questions`, and `--bird-stratified`, `--bird-sample` or `--bird-all --workers 8 --resume`.

## Run offline document retrieval and citation evals

The document eval suite generates synthetic PDFs (three readable documents plus one access-denied PDF sharing search terms), extracts them through the PDF worker and scores 31 labelled questions on both direct search and SQLite FTS5, with no API key required:

```bash
pixi run -e test-314 eval-documents
```

```text
direct {"abstention": 1, "citation_validity": 1, "extraction": 1, "geometry": 1, "lexical": {"MRR@10": 1.0, "coverage": 1, "recall@5": 1}, "paraphrase": {"MRR@10": 0, "coverage": 1, "recall@5": 0}}
.FTS5 {"abstention": 1, "citation_validity": 1, "extraction": 1, "geometry": 1, "lexical": {"MRR@10": 1.0, "coverage": 1, "recall@5": 1}, "paraphrase": {"MRR@10": 0.5, "coverage": 1, "recall@5": 0.5}}
...
24 passed in 17.35s
```

The suite requires `recall@5 >= 0.90` and `MRR@10 >= 0.80` on the 20 exact and identifier queries for both search paths, verifies exact text extraction, bounding geometry and citation integrity, confirms zero leaks from the denied PDF, and requires abstention on all five unanswerable questions. Live runs of `python -m tests.evals` skip the document cases (`document_list`, `document_summary`); run them offline with:

```bash
pixi run -e test-314 pytest tests/evals/test_documents.py
```

To benchmark SQLite FTS5 indexing and query latency at 10,000 and 100,000 sections:

```bash
pixi run -e test-314 benchmark-documents
```

## Score custom document fixtures from Python

Use `lumen.documents.evals` to build an isolated fixture library (including denied files that a read-only principal must never see) and measure retrieval metrics on your own queries:

```python
import asyncio
from pathlib import Path
from lumen.documents.evals import (
    PDF, Target, fixture_library, rank, retrieval_metrics,
)

async def check():
    docs_dir = Path("examples/documents")
    files = [
        PDF("rare-earths.pdf", (docs_dir / "usgs-mcs2025-rare-earths.pdf").read_bytes(), allowed=True),
        PDF("cobalt.pdf", (docs_dir / "usgs-mcs2025-cobalt.pdf").read_bytes(), allowed=False),
    ]
    async with fixture_library(files, indexed=True) as library:
        docs = await library.list()
        page = await library.read(docs[0].document_id, 1)
        phrase = "45,000 tons"
        target = Target(
            title="rare-earths.pdf", page=1,
            start=page.text.index(phrase), quote=phrase,
        )
        result = await rank(library, phrase, target, allowed={"rare-earths.pdf"})
    print(result)
    print(retrieval_metrics([result]))

asyncio.run(check())
```

```text
Ranking(rank=1, complete=True, hits=7)
{'recall@5': 1, 'MRR@10': 1.0, 'coverage': 1}
```

## See also

- [Choose models and providers](providers.md): configure hosted and local models in `lumen serve` and `flowdash.yaml`.
- [Run on local models](local-models.md): measured scenario scores for Ollama models on a 24 GB GPU.
