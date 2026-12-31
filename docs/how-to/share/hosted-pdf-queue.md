# Run a hosted PDF queue

<div class="lumen-meta" markdown>
<span class="lumen-chip">:material-account-outline: Admin</span>
<span class="lumen-chip">:material-account-outline: Developer</span>
<span class="lumen-chip">:material-linux: Linux · Rootless Podman</span>
</div>

<p class="lead">Contain untrusted document uploads and remote downloads in rootless Podman containers, serve authorized PDF byte ranges to the viewer and enforce outbound network policies for remote workers.</p>

!!! note "Before you start"
    Keep user uploads and remote downloads out of trusted local folders. Run a separate queue with `PodmanLauncher` and the default `trusted=False` on a Linux host. Only the operator may configure the trust setting, launcher path and pinned image ID. `SQLiteStore.publish()` is for operator-trusted inputs only.

## Prepare the Linux host and build the parser image

Install rootless Podman 5.6 or later on the Linux host under a dedicated unprivileged service account with:

- subordinate UID and GID ranges (`subuid` / `subgid`),
- a systemd user session with `/run/user/<uid>`,
- cgroup v2 with CPU, memory, swap and PID controllers delegated.

Keep Podman local with its default seccomp profile and no automatic host mounts, secrets, hooks or remote connections. The service account does not need a privileged container socket.

Build the parser image as that service account from the matching Lumen checkout. In production, pin both the base image digest and parser wheel versions, and keep credentials and application state out of the build context:

```bash
podman build -t localhost/lumen-pdf -f - lumen/documents <<'EOF'
FROM docker.io/library/python:3.14-slim
RUN python -m pip install --no-cache-dir 'pypdf>=6.8' 'pypdfium2>=5' markdown-it-py lxml
# Optional for Office (.docx, .pptx, .xlsx) extraction:
RUN python -m pip install --no-cache-dir 'python-docx>=1.1' 'python-pptx>=1.0' 'openpyxl>=3.1'
# Optional for English OCR. Install other language packs here as needed.
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng && rm -rf /var/lib/apt/lists/*
COPY --chmod=0555 isolation.py extractors/limits.py extractors/pdf.py extractors/ocr.py extractors/text.py extractors/archives.py extractors/office.py /opt/parser/
EOF

export LUMEN_TEST_PARSER_IMAGE=$(podman image inspect --format '{{.Id}}' localhost/lumen-pdf)
# Omit LUMEN_TEST_TESSERACT if the image lacks English OCR.
LUMEN_TEST_TESSERACT=1 pytest --timeout=90 lumen/tests/documents/test_isolation.py -k linux
```

Run the Linux isolation tests under the service account before accepting uploads. Include `extractors/text.py` in the parser image even for PDF-only folders because the startup check requires it. Configure the full 64-character lowercase hex image ID (not a tag) in `flowdash.yaml` or `PodmanLauncher`: Lumen never pulls images (`--pull=never`). When you rebuild the parser image, reprocess stored documents because each published version records the exact image ID needed to read its pages.

## Run a worker with `PodmanLauncher`

Pass `PodmanLauncher(image_id)` to both `DocumentWorker` and every session's `DocumentLibrary`. Call `await launcher.check()` at service startup before accepting uploads:

```python
import asyncio

from lumen.documents.isolation import PodmanLauncher
from lumen.documents.worker import DocumentWorker


async def ingest(queue, target, source, image_id):
    launcher = PodmanLauncher(image_id)
    worker = DocumentWorker(queue, launcher=launcher)
    await launcher.check()  # Probe Podman and the pinned image before accepting uploads.
    job = await worker.enqueue(target, source, title="Report", profile=launcher.profile)
    await worker.drain()
    return await asyncio.to_thread(queue.progress, job)
```

For a long-running service, reuse one `PodmanLauncher` instance and pass it to `DocumentLibrary(session_store, launcher=launcher)` for each authorized session. `worker.start()` and `worker.drain()` verify the container profile before claiming jobs. If the check fails, keep ingestion disabled and inspect Podman, the image ID, mount configuration and cgroup delegation. A missing launcher never falls back to a local parser for a hosted version.

## Container limits and cleanup

Each parser invocation runs inside a fresh container with:

| Control | Default |
| --- | --- |
| User and capabilities | Non-root `65534:65534`, `--cap-drop=ALL`, `no-new-privileges`, seccomp enabled |
| Filesystem | Read-only root and `/input`, private 64 MiB `noexec,nosuid,nodev` `/tmp` |
| Network | `--network=none`, `--dns=none`, `--http-proxy=false`, no host credentials |
| CPU, tasks and files | 1 CPU, 16 tasks (`--pids-limit=16`), 64 open file descriptors |
| Memory and time | 512 MiB memory with no swap (`Limits.rss`), 60 seconds (`Limits.seconds`) |
| Output caps | 1 KiB validation JSON, 8 MiB per page JSON (`Limits.output`) |

Customize file, page, time, memory and output ceilings with `PodmanLauncher(image_id, limits=Limits(...))` from `lumen.documents.worker` (or under `documents.limits` in `flowdash.yaml`). The page reader also caps its data segment (`RLIMIT_DATA`) at 512 MiB even if you raise `Limits.rss`.

Cancelling a job removes the container (including descendants) and deletes the staged input file. The container runtime enforces its own deadline even if the worker exits. After an unclean host crash, inspect and remove any leftover `lumen-parser-*` containers and staging directories under `/tmp` as the service account while workers are stopped.

## Serve PDF ranges to a viewer

`lumen serve` registers a same-origin PDF byte-range endpoint automatically for hosted document projects. It requires a `panel-flowdash` release with `RequestIdentityResolver`, Panel OAuth with a deployment-specific `PANEL_COOKIE_SECRET`, signed Bokeh sessions and a live session for the signed-in browser. Basic auth, admin links and custom authorization callbacks cannot grant access to this endpoint.

When embedding the app in Python, register `document_patterns(service)` separately from the page routes before opening any sessions:

```python
from lumen.flowdash.app import build_project_routes
from lumen.flowdash.documents_routes import document_patterns

prefix = "/team"
routes, project = build_project_routes(project="flowdash.yaml", url_prefix=prefix)
service = project.context["lumen.document_service"]
patterns = document_patterns(service)
```

Pass `routes`, `subpaths=True`, `prefix=prefix` and `extra_patterns=patterns` to `pn.serve(...)`, keeping the `await service.start()` and `await service.close()` lifecycle hooks on the server event loop. Bokeh prepends `prefix` once. To mount the app below `prefix` next to other FlowDash apps in the same server, pass `mount="/a"` to `build_project_routes`; each project's PDF route is then guarded by its own mount's sign-in gate at `/team/a/lumen/documents/...`. A loaded documents project can be served on one mount only.

Configure any reverse proxy in front of the server to:

- forward the prefix, original host, scheme, cookies and `Range` header,
- disable proxy caching and response buffering for `/lumen/documents/...`.

Inside a session, call `session.content_url(document_id, version)` (omitting `version` selects the current publication) and pass the returned URL to `panel-pdf`, keeping the plain-text excerpt fallback when it returns `None` or the viewer cannot load the PDF. Never mount the private blob directory as static files.

Endpoint behavior:

- `HEAD` returns the full content length; `GET` accepts a single byte range (`206`), including suffix and open-ended ranges, and returns `416` for invalid, multiple or unsatisfiable ranges.
- Missing, replaced, deleted and unauthorized versions all return `404`.
- The handler rechecks access between every 256 KiB chunk and closes the connection if access is revoked mid-stream. Revocation cannot recall bytes already delivered.

## Outbound policy for remote workers

Remote document providers are a server-side extension point; neither `flowdash.yaml` nor the Data UI registers arbitrary providers. Give each remote provider a dedicated collection and the owner's scoped `SQLiteStore` so a connection ID alone never grants access.

Share one `OutboundPolicy` across a worker's jobs to allowlist exact HTTPS origins (including any redirect target):

```python
from lumen.documents.connectors.transport import OutboundPolicy

policy = OutboundPolicy(https=["https://files.example.org", "https://cdn.example.org"])
```

The default policy allows no destinations. Origins match scheme, host and port exactly, and every hop checks DNS answers against public IP addresses, connects directly to a verified address and validates TLS against the hostname. Proxy environment variables are ignored, caller headers are dropped on origin changes, and HTTPS never redirects to HTTP. Only add an origin to `public_http` for public files without credentials, query strings or custom headers.

Default transport budgets: 120 requests per minute per policy (counting redirects), 3 redirects, 30 seconds end-to-end and 64 MiB per uncompressed `GET`/`HEAD` response. For an SDK that opens its own sockets, pass explicit non-blank credentials to `transport.sdk(credentials)` and install an operator `sdk_egress` factory for that exact HTTPS origin behind enforced network egress (with redirects, proxies and ambient credential discovery disabled, honoring `timeout`, `max_bytes` and `before_request()`).

### Connect a custom remote provider in Python

Construct `DocumentConnections(store, project, connector, policy)` from `lumen.flowdash.document_connections` using a `lumen.flowdash.connectors.Connector` whose fields include `endpoint` and whose `build` accepts a `RemoteConnection`:

- Set `FLOWDASH_SECRET_KEY` on the signed-in server.
- Call `save(collection, values)` on a worker thread and store only the returned reference. `describe(collection, ref)` returns the public card; pass `bind(collection, ref)` to `SyncJob`. Locations and checkpoints are encrypted in private project storage.
- Resolve credentials at request time with `connection.credentials()` and stream response bodies with `async for chunk in response.chunks()` inside `async with connection.transport().open("GET", url) as response`. Keep provider metadata and responses out of logs.
- `${VARIABLE}` references honor `FLOWDASH_CONNECTOR_SECRET_ENV_VARS` and are rechecked on use (there is no ambient cloud login). For operator-managed identity, pass a location-specific `identity` callback, leave credential fields blank and pass `use_identity=True` on save.
- Set `RemoteItem.content_hash` to a stable content checksum (such as S3 `ChecksumSHA256`, Azure `Content-MD5` or Drive `md5Checksum`; use an ETag only when it identifies the bytes), or set `changed_at` (Unix seconds) when no checksum exists so sync can detect changes after a file is removed. Without either value, a removed file stays excluded.
- Raise `PermissionError` from `stat` or `stream` to hide one item; `ConnectionDenied` (including HTTP `401` or `403`) hides the whole collection until a successful resync. Timeouts and rate limits keep previous authorized versions readable for retry.

When editing a saved connection with `replaces=ref`, blank secrets keep their saved values only if every location field is unchanged. To point at a different destination after binding a sync job, create a new collection.

!!! flowdash "In FlowDash's docs"
    `RequestIdentityResolver` and authenticated Tornado handlers are documented in FlowDash's docs. See [Manage Permissions](https://panel-extensions.github.io/panel-flowdash/how-to/manage-permissions/#identify-a-user-in-a-tornado-handler) and [Security Model](https://panel-extensions.github.io/panel-flowdash/trust/security-model/).
