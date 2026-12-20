# Lumen AI evaluations

The evaluation suites run Lumen's agents against live models and score the answers. They are
for development: the unit tests in this directory run offline as part of `pixi run test-unit`,
while the suites themselves call a model and need an API key.

The harness lives in `lumen.ai.evals` and needs the `evals` extra (`pip install "lumen[evals]"`);
the `evals` and `test-*` pixi environments include it.

## Offline FlowDash document checks

```bash
pixi run -e test-314 eval-documents
pixi run -e test-314 benchmark-documents  # optional, outside CI
```

On Linux and macOS the first command generates small PDFs, extracts them with the PDF worker
and runs 31 labelled questions against direct search and SQLite FTS5. Each run has a new
private store. A reader can see the field notes, lab notes and notice, but not a fourth PDF
that shares search terms with them. No papers, model weights or API key are needed.

The 20 exact and identifier queries must reach recall@5 of 0.90 and MRR@10 of 0.80 on each
path. A hit must cover the labelled span on the right page of the right file. Missing ranks
score zero, including ranks beyond the eight spans FTS5 returns. Coverage is the fraction of
searches completed without errors. The six paraphrases have their own scores and no lexical
threshold. The suite also reports exact page text and glyph placement, checks the cited
answers and requires abstention on five negatives. A `FunctionModel` asks for the labelled
search terms and cites the first hit. This tests retrieval and citation handling, not a
model's ability to choose a query or interpret prose.

`FlowDashSubject.run` accepts a nonempty list of `lumen.documents.evals.PDF` fixtures or
`DocumentChunk` objects. Chunks are searchable text sections with no page or highlight.
Document cases require an offline `FunctionModel` or replay cassette instead of a live model.
They ignore the SQL source and disable trace and artifact recording. The report still includes
questions and final answers, so use synthetic data. Omitting documents or passing an empty
list keeps the dashboard session.

The benchmark builds 10,000 and 100,000 single-window sections in separate processes.
It times 100 searches for station IDs, then repeats the queries while another thread appends
5,000 sections in five publications. The output includes build and append times, median and
p95 search latency, and peak process RSS including imports. It measures the index, not PDF
parsing or a hosted deployment.

### Optional local semantic search

FlowDash uses FTS5 alone unless you set `LUMEN_DOCUMENT_MODEL` to an absolute directory
before starting the server. This affects indexed project documents on that server, not direct
PDF reads. The embedding worker reads local files only. It does not change which chat model
receives selected evidence.

Provision one of these MIT-licensed models in a trusted, read-only directory outside the
project inputs and static roots. Install the matching extra in the server's environment.

| `LUMEN_DOCUMENT_ENCODER` | Extra | Model and revision tested | Files in the directory |
| --- | --- | --- | --- |
| `static` (default when enabled) | `lumen[docs-embed]` | `minishlab/potion-base-8M` at `bf8b056651a2c21b8d2565580b8569da283cab23` | `tokenizer.json`, `model.safetensors` |
| `bge` | `lumen[docs-onnx]` | `BAAI/bge-small-en-v1.5` at `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` | `tokenizer.json`, `onnx/model.onnx` copied as `model.onnx` |

Restart after changing the files. Every 30 seconds the project scheduler checks for new
chunks or a changed encoder. It builds batches of 32 from stored text and publishes the
complete vector index in the private SQLite database. A search scores only the selected,
authorized builds and combines their cosine and lexical ranks. The tool reports `hybrid`
or a `lexical:` fallback reason while indexing, if the model fails, if the arrays and chunk
IDs exceed 256 MiB per project, or if semantic search exceeds two seconds. Unset
`LUMEN_DOCUMENT_MODEL` and restart to return to FTS5 only.

To compare both encoders offline, pass the two provisioned directories in this order:

```bash
pixi run -e docs-embed python -m tests.evals.benchmark_embeddings /models/potion /models/bge
```

One run on an Apple M5 Pro with Python 3.14 gave the following results. Each size includes
the 12 PDF chunks (one denied), padded with single-window station logs. FTS5 throughput
counts log publication. The other rates measure additional vector backfill including model
startup and commit. Latency is p95 across the 31 labelled searches, excluding backfill.

| Search | 10k chunks/s | 100k chunks/s | 10k p95 (ms) | 100k p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| FTS5 | 17,483 | 14,806 | 3.1 | 2.3 |
| FTS5 + Potion | 29,011 | 43,666 | 5.4 | 29.9 |
| FTS5 + BGE | 785 | 780 | 8.0 | 38.5 |

On the PDFs alone and at both larger sizes, paraphrase recall@5 and MRR@10 rose from
0.50 to 1.00 with either encoder. All 20 exact and identifier questions stayed at 1.00 on
both metrics. But both encoders returned candidates for all five unanswerable questions,
compared with none for FTS5. This measures retrieval, not whether an assistant would abstain.
Check negatives on your own corpus before enabling semantic search.

## Running the local suite

The local suite asks questions about small fixtures (in-memory tables, `fixtures/orders.csv` and
`fixtures/refunds.json`) and checks actors, SQL results, charts, tool calls and answers.

```bash
export OPENAI_API_KEY=...
pixi run -e evals python -m tests.evals                   # all local cases, gpt-4.1-mini
pixi run -e evals python -m tests.evals --case sales_total
pixi run -e evals python -m tests.evals --api chat_completions
```

To go through OpenRouter, set `OPENROUTER_API_KEY` and pass `--provider openrouter` with an
OpenRouter model id, e.g. `--model openai/gpt-4.1-mini`. OpenRouter defaults to the Chat
Completions API; pass `--api responses` to use its Responses API instead.

The command exits with status 1 when any case fails or errors. `python -m tests.evals --help`
lists every option.

## Other subjects and outcome scoring

By default the suites evaluate Lumen's `ExplorerUI`. `--subject` selects another registered
subject, or any class implementing the subject protocol given as `package.module:Class`.
`--scoring outcome` scores only the result (status, answer, SQL, rows, charts, errors) and keeps
Lumen-specific architecture checks such as actors and tool calls as diagnostics, which is how to
compare a subject that does not share Lumen's agents. The unit tests ship an offline subject with
canned answers:

```bash
pixi run -e evals python -m tests.evals --subject tests.evals.test_harness:FakeSubject --scoring outcome
```

## Running BIRD Mini-Dev

The BIRD suite scores text-to-SQL execution accuracy on
[BIRD Mini-Dev](https://github.com/bird-bench/mini_dev) SQLite questions. It needs the
question file and the SQLite databases, which are not checked in:

```bash
# Revision-pinned question JSON from Hugging Face
pixi run -e evals python -m tests.evals --download-bird-questions tests/evals/results/bird-mini-dev-sqlite.json

# Databases: download minidev.zip from the Mini-Dev README and extract it
unzip minidev.zip -d tests/evals/results
```

Any directory that contains `<db_id>/<db_id>.sqlite`, `dev_databases/<db_id>/<db_id>.sqlite` or
`minidev/MINIDEV/dev_databases/<db_id>/<db_id>.sqlite` works for `--bird-databases`.

```bash
BIRD="--suite bird --bird-questions tests/evals/results/bird-mini-dev-sqlite.json --bird-databases tests/evals/results"
pixi run -e evals python -m tests.evals $BIRD                    # six default questions
pixi run -e evals python -m tests.evals $BIRD --bird-stratified  # 33 questions across all databases
pixi run -e evals python -m tests.evals $BIRD --bird-sample      # 100 questions, stratified the same way
pixi run -e evals python -m tests.evals $BIRD --bird-all --workers 8 --output tests/evals/results/full.json
pixi run -e evals python -m tests.evals $BIRD --bird-all --resume --output tests/evals/results/full.json
```

`--bird-all`, `--bird-stratified`, `--bird-sample` and `--bird-ids` run each case in its own process with a
240 second limit and checkpoint after every case, so an interrupted run can continue with
`--resume`. A case whose gold SQL cannot run is reported as unscorable rather than as a miss.

## Results and the dashboard

Each run writes a JSON file to `tests/evals/results/` (ignored by git) unless `--output` names
another path. The file records the commit, whether the working tree was dirty, the model, API,
provider and a fingerprint of the cases and instructions, followed by every turn's answer, SQL,
rows, tool calls, usage and assertion results.

To compare runs, serve the dashboard:

```bash
pixi run -e evals panel serve tests/evals/dashboard.py --show
```

It groups runs by suite and case set, plots pass rate against estimated cost and runtime as well
as token usage per run and per case, and shows each case's turns, SQL and errors for every run
that attempted it.

## Dashboard assistant scenarios

`lumen.agent.scenarios` measures the FlowDash dashboard assistant (the drawer agent of
`lumen serve`) on multi-turn scenarios drawn from its playtests: KPIs, filters, titles,
layout edits, edits in place, wrong-number traps, chart design, claims against the dashboard and
runaway turns. Each scenario runs on a small synthetic fixture generated in code, optionally from a
seeded dashboard, and checks the dashboard every turn leaves (its YAML and the live node outputs,
with numbers compared against SQL on the fixture). Only the two claims scenarios, where the reply is
the answer, also check the assistant's text. Goal checks test what was asked (nodes, tiles, numbers,
wiring, layout); guards test that the turn did no harm (no hidden leftovers, notes, duplicates or
other changes) and pass for an agent that does nothing, so they never earn credit alone. A turn did
what was asked when every goal check and guard passes, partly when at least one goal check does, and
not otherwise; an agent that does nothing scores 0 did and 0 partly. Chart titles, bar counts and the
request budget are quality checks. Goals, guards and quality each get a column of their own, and a
`diverged` column counts the places a replay sent the model something other than the recording.

```bash
pixi run -e evals python -m lumen.agent.scenarios --themes                        # replay the cassettes
pixi run -e evals python -m lumen.agent.scenarios --live --output run.json        # call gpt-6-luna, re-record
pixi run -e evals python -m lumen.agent.scenarios --diff tests/evals/scenarios/baseline.json
```

Replaying needs no key and takes about 30 seconds. A live run of all scenarios costs about 1.6M
input tokens (about 88% of them cached), about $0.04 on gpt-6-luna; it reads `OPENROUTER_API_KEY` (or
`--env-file`) and writes a gzipped model trace per scenario to `tests/evals/scenarios/`. A live run also writes `recorded.json` there with the commit of the agent code the cassettes were
recorded against and the panel-flowdash release they ran on, whose tools are part of the agent, and a replay reports that commit as the run's `commit` (and the checkout it ran on
as `replayed_on`). `baseline.json` is the recorded baseline, and
`EXPECTED_FAILURES` in `lumen/agent/scenarios/catalog.py` lists the checks that fail in it with
the workstream of the improvement plan meant to fix each. `test_scenarios.py` replays the
cassettes offline: those checks report xfail, and XPASS once they flip. When the agent's
instructions or tools change, the per-check replays skip as stale, `test_recorded_cassettes_are_current`
fails naming the `--live` command that records them again, and so does the replay command. On another
panel-flowdash release than the recorded one that test skips instead, as its tools differ. A replay
that diverges from its recording fails the tests unless `ALLOWED_DIVERGENCES` in `test_scenarios.py`
lists it.
