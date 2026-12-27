# Deploy to a cloud host

<div class="lumen-meta" markdown>
<span class="lumen-chip">:material-account-outline: Admin</span>
<span class="lumen-chip">:material-cloud-outline: Container · Cloud Run</span>
</div>

<p class="lead">Package your Lumen project in a container with Litestream backing its SQLite databases to object storage, secrets injected from Secret Manager and OAuth sign-in on a single instance with session affinity.</p>

!!! note "Before you start"
    You have a working project directory (`flowdash.yaml`, any local datasets and starter dashboards) and an OAuth client ID and secret (see [Sign in and share](sign-in.md)). This guide uses Google Cloud Run as the worked example; the same container runs on Fly.io, AWS App Runner, Azure Container Apps or a VM behind nginx or Traefik.

## Architecture overview

A Bokeh session lives in memory on the container that opened it, and the browser keeps a WebSocket open to that process. Keeping the project directory under `/data/project` while Litestream continuously replicates its SQLite databases (`dashboards.db` and `.flowdash/users.db`) to a cloud bucket preserves dashboards, reports, chats and user invitations across container restarts without running a separate database server for small and medium teams.

<figure class="lumen-figure" markdown>
![Cloud deployment architecture showing browser users connecting over HTTPS and WebSockets to a single Cloud Run Lumen container with OAuth sign-in, Secret Manager environment variables, external data sources and Litestream replicating dashboards.db and .flowdash/users.db SQLite WAL state to object storage](../../assets/images/share/deploy-architecture-light.svg#only-light){ .lumen-shot }
![Cloud deployment architecture showing browser users connecting over HTTPS and WebSockets to a single Cloud Run Lumen container with OAuth sign-in, Secret Manager environment variables, external data sources and Litestream replicating dashboards.db and .flowdash/users.db SQLite WAL state to object storage](../../assets/images/share/deploy-architecture-dark.svg#only-dark){ .lumen-shot }
<figcaption>Single-instance deployment: Lumen serves HTTPS and WebSockets from one container while Litestream backs <code>/data/project/dashboards.db</code> and <code>/data/project/.flowdash/users.db</code> to GCS or S3.</figcaption>
</figure>

## What stays durable

Lumen and FlowDash keep project state under the project directory (`/data/project`). Litestream only replicates SQLite databases, not plain files, so know what survives a Cloud Run redeploy before you go live:

| Path under `/data/project` | Holds | Durable on Cloud Run |
| --- | --- | --- |
| `dashboards.db` | Dashboards, reports, chats and edit history | Yes, via Litestream |
| `.flowdash/users.db` | User directory, invitations and roles | Yes, via Litestream (or set `FLOWDASH_USERS_DATABASE_URL` / `FLOWDASH_DATABASE_URL`) |
| `flowdash.yaml` | `access:` edits made in Data, admins recorded by the admin link, theme, MCP servers and encrypted Admin data-source secrets | No (ephemeral container disk). Keep `flowdash.yaml` in source control and redeploy changes, or mount a persistent volume at `/data` |
| `.flowdash/usage.json`, `.flowdash/audit.jsonl` | Spend limits and audit log | No. Set `FLOWDASH_DATABASE_URL` (PostgreSQL or MySQL) to persist them outside the container |
| `uploads/` | User-uploaded tables (`--upload-dir`) | No. Leave table uploads disabled on Cloud Run unless `/data` is a persistent disk volume |

!!! warning "Do not rely on live `flowdash.yaml` edits on ephemeral disks"
    On Cloud Run, `/data` resets on every deploy or container restart. Name admins with `FLOWDASH_ADMINS` (or in committed `flowdash.yaml`), promote config and `access:` changes through source control (see FlowDash's [Promote a Project from Dev to Prod](https://panel-extensions.github.io/panel-flowdash/how-to/promote-a-project/)), and point `FLOWDASH_DATABASE_URL` at a managed SQL database if you need durable spend tracking and audit logs. On a VM or Fly.io with a persistent volume mounted at `/data`, all five paths stay on the volume across restarts.

## Package the container with Litestream

Add a `litestream.yml` config, a startup script and a `Dockerfile` alongside your project files.

```yaml title="litestream.yml"
dbs:
  - path: /data/project/dashboards.db
    replicas:
      - url: ${LITESTREAM_REPLICA_BASE}/dashboards.db
  - path: /data/project/.flowdash/users.db
    replicas:
      - url: ${LITESTREAM_REPLICA_BASE}/users.db
```

```bash title="entrypoint.sh"
#!/usr/bin/env bash
set -euo pipefail

mkdir -p /data/project/.flowdash

# Seed flowdash.yaml from the image copy when missing (first start or ephemeral /data).
if [ ! -f /data/project/flowdash.yaml ]; then
  cp /app/flowdash.yaml /data/project/flowdash.yaml
fi

# Restore SQLite databases from the bucket if replicas exist; ignore when starting fresh.
litestream restore -if-db-not-exists -if-replica-exists -config /app/litestream.yml /data/project/dashboards.db
litestream restore -if-db-not-exists -if-replica-exists -config /app/litestream.yml /data/project/.flowdash/users.db

# Run Lumen as Litestream's supervised child so WAL frames flush on shutdown.
exec litestream replicate -config /app/litestream.yml -exec \
  "lumen serve ${LUMEN_DATA:-} \
    --project /data/project/flowdash.yaml \
    --db-path /data/project/dashboards.db \
    --address 0.0.0.0 \
    --port ${PORT:-8080} \
    --oauth-provider ${PANEL_OAUTH_PROVIDER:-google} \
    --oauth-redirect-uri ${PANEL_OAUTH_REDIRECT_URI} \
    --allow-websocket-origin ${PUBLIC_HOST} \
    --use-xheaders \
    --liveness"
```

On Cloud Run, `/data` starts empty on each new container so `entrypoint.sh` seeds the newly deployed `/app/flowdash.yaml` and restores both SQLite databases from the bucket. On a host with a persistent volume mounted at `/data`, seeding only when missing preserves your volume's `flowdash.yaml` across restarts.

```dockerfile title="Dockerfile"
FROM python:3.14-slim AS builder

RUN apt-get update \
    && apt-get install -y --no-install-recommends git nodejs npm \
    && npm install -g esbuild@0.28.1 \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

# Pre-release Lumen 2.0 install (esbuild builds panel-flowdash frontend bundles).
# Once Lumen 2.0 is released on PyPI, drop the builder stage and run:
#   pip install --no-cache-dir 'lumen>=2'
# Add only the connector or database extras your project needs (for example
# 'lumen[sql]', or 'panel-flowdash[sql]' and 'psycopg[binary]' for FLOWDASH_DATABASE_URL).
RUN pip install --no-cache-dir \
    "panel-flowdash[agent] @ git+https://github.com/panel-extensions/panel-flowdash@b64ec738b07e88d8e6e92a2b714bb6f8412f15c5" \
    "lumen @ git+https://github.com/holoviz/lumen@branch_2.0"

FROM python:3.14-slim

ARG LITESTREAM_VERSION=0.3.13
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && curl -fsSL "https://github.com/benbjohnson/litestream/releases/download/v${LITESTREAM_VERSION}/litestream-v${LITESTREAM_VERSION}-linux-amd64.tar.gz" \
       | tar -xz -C /usr/local/bin \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

WORKDIR /app

COPY flowdash.yaml litestream.yml entrypoint.sh /app/
# Copy any bundled local datasets if your project serves files rather than only remote databases
# (reference them under /app/data/... in flowdash.yaml or LUMEN_DATA).
# COPY data/ /app/data/

RUN chmod +x /app/entrypoint.sh \
    && useradd --create-home --uid 10001 lumen \
    && mkdir -p /data/project/.flowdash \
    && chown -R lumen:lumen /app /data

USER lumen
EXPOSE 8080
ENTRYPOINT ["/app/entrypoint.sh"]
```

Build and push the image to Artifact Registry (or your container registry):

```bash
export PROJECT_ID="my-gcp-project"
export REGION="us-central1"
export IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/lumen/analytics:v1"

gcloud builds submit --tag "${IMAGE}"
```

## Create the state bucket and store secrets

Create a private bucket for Litestream's SQLite replicas and store every credential in Secret Manager so no secret enters the image or `flowdash.yaml`:

```bash
gcloud storage buckets create "gs://${PROJECT_ID}-lumen-state" --location="${REGION}"

printf '%s' "$(python -c 'import secrets; print(secrets.token_urlsafe(32))')" \
  | gcloud secrets create panel-cookie-secret --data-file=-

printf '%s' "$(python -c 'from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())')" \
  | gcloud secrets create panel-oauth-encryption --data-file=-

printf '%s' "$(python -c 'from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())')" \
  | gcloud secrets create flowdash-secret-key --data-file=-

# Also create secrets for panel-oauth-key, panel-oauth-secret and your LLM key (e.g. openrouter-api-key).
```

Grant the Cloud Run service account `roles/storage.objectAdmin` on `gs://${PROJECT_ID}-lumen-state` and `roles/secretmanager.secretAccessor` on those secrets.

## Deploy to Cloud Run

Deploy with `--max-instances 1` (required for SQLite + Litestream so only one writer replicates to the bucket), `--session-affinity` (so WebSocket reconnects return to the same instance), `--timeout 3600` (so long-lived Bokeh WebSockets stay open) and `--no-cpu-throttling` (so background queries and Litestream WAL flushes keep running between HTTP requests):

```bash
export PUBLIC_HOST="analytics.example.com"

gcloud run deploy lumen-analytics \
  --image "${IMAGE}" \
  --region "${REGION}" \
  --platform managed \
  --allow-unauthenticated \
  --port 8080 \
  --cpu 2 \
  --memory 4Gi \
  --min-instances 1 \
  --max-instances 1 \
  --session-affinity \
  --no-cpu-throttling \
  --timeout 3600 \
  --set-env-vars "PUBLIC_HOST=${PUBLIC_HOST},PANEL_OAUTH_PROVIDER=google,PANEL_OAUTH_REDIRECT_URI=https://${PUBLIC_HOST}/login,FLOWDASH_ADMINS=you@example.com,LITESTREAM_REPLICA_BASE=gcs://${PROJECT_ID}-lumen-state" \
  --set-secrets "PANEL_COOKIE_SECRET=panel-cookie-secret:latest,PANEL_OAUTH_KEY=panel-oauth-key:latest,PANEL_OAUTH_SECRET=panel-oauth-secret:latest,PANEL_OAUTH_ENCRYPTION=panel-oauth-encryption:latest,FLOWDASH_SECRET_KEY=flowdash-secret-key:latest,OPENROUTER_API_KEY=openrouter-api-key:latest"
```

`--allow-unauthenticated` lets Cloud Run forward browser traffic to Panel's own OAuth sign-in screen (otherwise Google IAM blocks browsers before they reach `/login`).

Register `https://analytics.example.com/login` as an **Authorized redirect URI** on your OAuth client, map your custom domain (or substitute the generated `*.run.app` hostname for `PUBLIC_HOST`), and verify `/liveness` returns `200 OK`.

## Scaling on one host

Plan on one `lumen serve` process per 5 to 8 active users:

- **More users on one container or VM**: `lumen serve` keeps dashboards, reports and chats in its `--db-path` SQLite file (`FLOWDASH_DATABASE_URL` moves FlowDash's spend ledger, audit log and user directory to PostgreSQL, not Lumen's dashboards), so keep `--max-instances 1` and scale vertically by raising CPU and memory with `--num-procs 2` (or `4`). All forked workers share `/data/project` on local disk while Litestream replicates from that single container. Keep `FLOWDASH_ADMINS` (or `general.admins`) set before raising `--num-procs`: without named admins, each worker prints its own one-time admin link that only works on the worker that printed it.
- **Hosted document projects**: projects with a `documents:` section require a dedicated Linux VM with rootless Podman and `--num-procs 1` rather than a standard serverless container (see [Run a hosted PDF queue](hosted-pdf-queue.md)).

!!! flowdash "In FlowDash's docs"
    Multi-process sizing, sticky-session nginx/Traefik proxies and dev-to-prod promotion archives are covered in FlowDash's docs. See [Deploy for Many Users](https://panel-extensions.github.io/panel-flowdash/how-to/deploy-for-many-users/), [Promote a Project from Dev to Prod](https://panel-extensions.github.io/panel-flowdash/how-to/promote-a-project/) and [Deployment Sizing](https://panel-extensions.github.io/panel-flowdash/trust/deployment-sizing/).
