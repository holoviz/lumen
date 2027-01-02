# Contributing

<p class="lead">How to report a problem, set up a development environment for Lumen, run its tests and checks, and open a pull request.</p>

## Report a bug or ask for a feature

[Open a GitHub issue](https://github.com/holoviz/lumen/issues). For a bug, say what you ran, what you expected and what happened instead, with the traceback, a small example that reproduces it, and your Lumen, Python and OS versions (`lumen --version` prints Lumen's). For a feature, describe what you are trying to do; larger changes are best discussed in an issue before you write code.

Questions about using Lumen are welcome on [Discourse](https://discourse.holoviz.org/c/lumen/14) and [Discord](https://discord.com/invite/rb6gPXbdAr).

## Set up a development environment

Lumen's development environments are managed with [pixi](https://pixi.sh). Fork the repository on GitHub, clone your fork and install an environment, then install Lumen into it in editable mode:

```bash
git clone https://github.com/YOUR_USERNAME/lumen.git
cd lumen
pixi install -e test-314
pixi run -e test-314 install
```

Lumen 2.0 is developed on the `branch_2.0` branch; base your work on it.

| Environment | What it is for |
| --- | --- |
| `test-312`, `test-313`, `test-314` | The unit tests on Python 3.12, 3.13 and 3.14, with the AI, SQL, xarray, geo, documents and evaluation dependencies |
| `test-core` | The unit tests with Lumen's core dependencies only |
| `test-314t` | The unit tests on free-threaded Python 3.14 |
| `test-ui` | The Playwright tests of the FlowDash app |
| `docs` | Building the documentation |
| `lint` | pre-commit and pyright |

Run `pixi run -e <environment> install` once in each environment you use.

## Run the tests

```bash
pixi run -e test-314 test-unit
```

`test-unit` runs `lumen/tests` and `tests/evals` in parallel. To run a few tests, call pytest in the environment:

```bash
pixi run -e test-314 pytest --timeout=90 lumen/tests/test_pipeline.py
```

The Playwright tests start the app in a browser. `test-ui` installs Playwright's Chromium before it runs them:

```bash
pixi run -e test-ui install
pixi run -e test-ui test-ui
```

Add a test with every fix and feature: a fix needs a test that fails without it, and a change to the app's UI needs a Playwright test.

## Lint

```bash
pixi run -e lint lint-install  # run the checks on every commit
pixi run -e lint lint          # run them on every file
```

## Build the docs

```bash
pixi run -e docs install
pixi run -e docs docs-serve   # a local preview that reloads as you edit
pixi run -e docs docs-build   # the site, the markdown mirror and llms.txt, in builtdocs/
```

The pages are Markdown under `docs/`, and `zensical.toml` holds the navigation. A new page goes into the navigation and into `scripts/llms_config.py`, which lists the pages of `llms.txt`. Every command and code block on a page should run as written.

## Open a pull request

Push a branch to your fork and open a pull request against `branch_2.0`. Describe what was broken or missing, what you changed and how you tested it, and link the issue it fixes. Keep one change per pull request, and write commit messages in the present tense, e.g. `fix: quote filter columns in the source's SQL dialect`.

JavaScript bundles (`*.bundle.js`) are built when Lumen is installed; don't commit them.

## Code of conduct

By taking part you agree to the [HoloViz Code of Conduct](https://holoviz.org/about/governance/org-docs/CODE-OF-CONDUCT.html).
