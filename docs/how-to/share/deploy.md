# Deploy to a cloud host

<div class="lumen-meta" markdown>
<span class="lumen-chip">:material-account-outline: Admin</span>
<span class="lumen-chip">:material-cloud-outline: Container · Cloud Run</span>
</div>

<p class="lead">Package your Lumen project in a container with Litestream backing SQLite state to object storage, secrets injected from Secret Manager and OAuth sign-in on a single instance with session affinity.</p>

!!! note "Before you start"
    You have a working project directory (`flowdash.yaml`, any local datasets and starter dashboards) and an OAuth client ID and secret (see [Sign in and share](sign-in.md)). This guide uses Google Cloud Run as the worked example; the same container runs on Fly.io, AWS App Runner, Azure Container Apps or a VM behind nginx or Traefik.

## Architecture overview

A Bokeh session lives in memory on the container that opened it, and the browser keeps a WebSocket open to that process. Keeping SQLite (`dashboards.db`) on fast local disk while Litestream continuously replicates its write-ahead log (WAL) to a cloud bucket gives you durable state without operating a separate database server for small and medium teams.

<figure class="lumen-figure" markdown>
![Cloud deployment architecture showing browser users connecting over HTTPS and WebSockets to a Cloud Run Lumen container with OAuth sign-in, Secret Manager environment variables, external data sources and Litestream replicating SQLite WAL state to object storage](../../assets/images/share/deploy-architecture-light.svg#only-light){ .lumen-shot }
![Cloud deployment architecture showing browser users connecting over HTTPS and WebSockets to a Cloud Run Lumen container with OAuth sign-in, Secret Manager environment variables, external data sources and Litestream replicating SQLite WAL state to object storage](../../assets/images/share/deploy-architecture-dark.svg#only-dark){ .lumen-shot }
<figcaption>Single-instance deployment: Lumen serves HTTPS and WebSockets from one container while Litestream backs <code>/data/dashboards.db</code> to GCS or S3.</figcaption>
</figure>

## Package the container with Litestream

Add a `litestream.yml` config, a small startup script and a `Dockerfile` alongside your project files.

```yaml title="litestream.yml"
dbs:
  - path: /data/dashboards.db
    replicas:
      - url: ${LITESTREAM_REPLICA_URL}
```

```bash title="entrypoint.sh"
#!/usr/bin/env bash
set -euo pipefail

mkdir -p /data

# Restore dashboards.db from the bucket if a replica exists; ignore when starting fresh.
litestream restore -if-db-not-exists -if-replica-exists -config /app/litestream.yml /data/dashboards.db

# Run Lumen as Litestream's supervised child so WAL frames flush on shutdown.
exec litestream replicate -config /app/litestream.yml -exec \
  "lumen serve ${LUMEN_DATA:-} \
    --project /app/flowdash.yaml \
    --db-path /data/dashboards.db \
    --address 0.0.0.0 \
    --port ${PORT:-8080} \
    --oauth-provider ${PANEL_OAUTH_PROVIDER:-google} \
    --oauth-redirect-uri ${PANEL_OAUTH_REDIRECT_URI} \
    --allow-websocket-origin ${PUBLIC_HOST} \
    --use-xheaders \
    --liveness"
```

```dockerfile title="Dockerfile"
FROM python:3.14-slim

ARG LITESTREAM_VERSION=0.3.13
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && curl -fsSL "https://github.com/benbjohnson/litestream/releases/download/v${LITESTREAM_VERSION}/litestream-v${LITESTREAM_VERSION}-linux-amd64.tar.gz" \
       | tar -xz -C /usr/local/bin \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Lumen plus only the connectors and model extras your project needs.
RUN pip install --no-cache-dir 'lumen[sql]'

COPY flowdash.yaml litestream.yml entrypoint.sh /app/
# Copy any bundled local datasets if your project serves files rather than only remote databases.
# COPY data/ /app/data/

RUN chmod +x /app/entrypoint.sh \
    && useradd --create-home --uid 10001 lumen \
    && mkdir -p /data \
    && chown -R lumen:lumen /app /data

USER lumen
EXPOSE 8080
ENTRYPOINT ["/app/entrypoint.sh"]
```

!!! info "Installing Lumen 2.0 before release"
    Until Lumen 2.0 is published to PyPI, install `panel-flowdash` and `lumen` from `branch_2.0` as shown in [Install and run Lumen](../../get-started/install.md) (include Node.js and `esbuild` in a build stage if building `panel-flowdash` from git).

Build and push the image to Artifact Registry (or your container registry):

```bash
export PROJECT_ID="my-gcp-project"
export REGION="us-central1"
export IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/lumen/analytics:v1"

gcloud builds submit --tag "${IMAGE}"
```

## Create the state bucket and store secrets

Create a private bucket for Litestream's SQLite replica and store every credential in Secret Manager so no secret enters the image or `flowdash.yaml`:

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
  --set-env-vars "PUBLIC_HOST=${PUBLIC_HOST},PANEL_OAUTH_PROVIDER=google,PANEL_OAUTH_REDIRECT_URI=https://${PUBLIC_HOST}/login,FLOWDASH_ADMINS=you@example.com,LITESTREAM_REPLICA_URL=gcs://${PROJECT_ID}-lumen-state/dashboards.db" \
  --set-secrets "PANEL_COOKIE_SECRET=panel-cookie-secret:latest,PANEL_OAUTH_KEY=panel-oauth-key:latest,PANEL_OAUTH_SECRET=panel-oauth-secret:latest,PANEL_OAUTH_ENCRYPTION=panel-oauth-encryption:latest,FLOWDASH_SECRET_KEY=flowdash-secret-key:latest,OPENROUTER_API_KEY=openrouter-api-key:latest"
```

`--allow-unauthenticated` lets Cloud Run forward browser traffic to Panel's own OAuth sign-in screen (otherwise Google IAM blocks browsers before they reach `/login`).

Register `https://analytics.example.com/login` as an **Authorized redirect URI** on your OAuth client, map your custom domain (or substitute the generated `*.run.app` hostname for `PUBLIC_HOST`), and verify `/liveness` returns `200 OK`.

## When to scale beyond one instance

Plan on one `lumen serve` process per 5 to 8 active users:

- **More users on one container**: increase CPU and memory and add `--num-procs 2` (or `4`) to `lumen serve` while keeping `--max-instances 1`. All forked workers share `/data/dashboards.db` on local disk and Litestream still has a single container writing to the bucket.
- **Multiple containers**: SQLite + Litestream is single-writer only. Before raising `--max-instances` above `1`, move FlowDash's asset store to a shared database (`FLOWDASH_DATABASE_URL` pointing at PostgreSQL) and keep `--session-affinity` enabled so each browser's HTTP requests and WebSocket stay on one instance.
- **Hosted document projects**: projects with a `documents:` section require a dedicated Linux VM with rootless Podman and `--num-procs 1` rather than a standard serverless container (see [Run a hosted PDF queue](hosted-pdf-queue.md)).

!!! flowdash "In FlowDash's docs"
    Multi-process sizing, sticky-session nginx/Traefik proxies and dev-to-prod promotion archives are covered in FlowDash's docs. See [Deploy for Many Users](https://panel-extensions.github.io/panel-flowdash/how-to/deploy-for-many-users/), [Promote a Project from Dev to Prod](https://panel-extensions.github.io/panel-flowdash/how-to/promote-a-project/) and [Deployment Sizing](https://panel-extensions.github.io/panel-flowdash/trust/deployment-sizing/).
