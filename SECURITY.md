# Security Policy

## Supported Versions

Security fixes are made in the latest minor release of Lumen.

## Reporting a Vulnerability

Please report suspected vulnerabilities privately using [GitHub's private vulnerability reporting](https://github.com/holoviz/lumen/security/advisories/new) ("Report a vulnerability" on the repository's Security tab). Do not open a public issue or pull request for a suspected vulnerability.

A useful report includes:

- The affected Lumen version and how Lumen is run (`lumen serve` / `lumen-ai serve`, `lumen-spec serve`, `panel serve` with a Lumen app, or embedded in another application), including whether authentication is configured.
- A minimal, runnable reproduction. If it needs a specification, data source or application code, show the smallest one that triggers the behavior.
- Which code path is reachable by an untrusted client without the application author writing code that passes untrusted input into a sensitive API.
- The realistic impact.

We aim to acknowledge reports within 7 days and to give a first assessment within 14 days. Lumen is maintained by a small team, so these are targets and not guarantees. We will keep you updated on the status of the report until it is resolved.

If a report is accepted, we will develop a fix privately, release it, and publish an advisory crediting the reporter unless they prefer to stay anonymous. If it is declined, we will explain why. Reports that are not accepted may still lead to a regular public hardening change.

## Scope

Lumen builds data applications from specifications and, in Lumen AI, from the output of a language model. We treat a report as a vulnerability in Lumen when an untrusted client can reach the behavior in a default Lumen deployment, or when documented behavior is violated and the resulting data flow is one an application author would reasonably rely on.

The following are generally not considered vulnerabilities in Lumen:

- Code or queries executed because the application author made it available, for example Lumen AI's `code_execution` modes `disabled`, `prompt`, `llm` and `allow`, which let users turn on or run LLM-generated code, or sources and transforms that are documented to run arbitrary SQL or Python.
- Prompt injection whose only effect is to change what the language model writes, without crossing a boundary Lumen claims to enforce.
- Specifications, data sources and plugins written by application authors, which Lumen treats as trusted.
- Findings from automated scanners without a demonstrated path from an untrusted client to the affected code.
- Vulnerabilities in dependencies such as Panel, Bokeh, DuckDB or LLM provider SDKs. Please report those to the respective project.

Lumen's authentication and authorization features are in scope, as is access by one user to another user's data, sessions or uploads.

## Deploying Lumen Securely

A Lumen server runs queries and, depending on its configuration, code on behalf of whoever can reach it, using the server's data credentials and LLM API keys. For deployments exposed to untrusted users, we recommend enabling [Panel's authentication](https://panel.holoviz.org/how_to/authentication/index.html), restricting `--allow-websocket-origin`, running behind a reverse proxy with TLS, leaving `code_execution` (`--code-execution`) at its default `hidden` (the `disabled` mode still shows users a switch that turns code execution on), and keeping Lumen and its dependencies up to date.
