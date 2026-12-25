# Embed Lumen in your app

<div class="lumen-meta" markdown>
<span class="lumen-chip">:material-account-outline: Developer</span>
<span class="lumen-chip">:material-file-code-outline: Python</span>
</div>

<p class="lead">Serve Lumen's FlowDash routes from your own Panel server using <code>build_routes</code> or <code>build_project_routes</code>, mount multiple projects under a URL prefix and wire startup hooks for hosted documents.</p>

!!! note "Before you start"
    You have a Python server calling `panel.serve` (or `panel.io.application.build_applications`). For standard CLI deployments, `lumen serve` handles routing, extension static files and lifecycle hooks for you.

## Serve Lumen routes with `build_routes`

`build_routes` returns the route mapping for a full Lumen app (Ask home, Dashboards, Chats, Reports, Data and Admin) over files, folders, URLs, connection strings or `Source` instances. Pass `location=True` (or `subpaths=True` with Bokeh/Panel routing) and the Bokeh extension static handler so nested pages such as `/asset/<id>` load frontend bundles cleanly:

```python title="serve_app.py"
import panel as pn

from bokeh.embed.bundle import extension_dirs
from bokeh.server.views.multi_root_static_handler import MultiRootStaticHandler

from lumen.flowdash.app import build_routes

routes = build_routes(
    ["penguins.csv"],
    project="flowdash.yaml",
    db_path="dashboards.db",
    agent_model="openrouter:openai/gpt-6-luna",
)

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

Common keyword options accepted by `build_routes` and `build_project_routes`:

- `project` and `project_dir`: path to `flowdash.yaml` (validated at startup so broken metrics fail with line and column numbers) and root directory anchoring relative paths, uploads and caches.
- `analyses` and `analysis_access`: host-registered `Analysis` subclasses and their per-analysis access rules (see [Write an analysis](analyses.md)).
- `upload_handlers` and `upload_dir`: custom upload readers by file extension and where uploaded files are stored.
- `decision_model`: calibrated decision model for FlowDash Model nodes in Decide mode.
- `agent_model`, `agent_factory`, `explore_agent_factory`, `agent_instructions`, `agent_toolsets`, `agent_sensitive_components`: agent and approval configuration.
- `strict_project`: `True` by default so a corrupt `flowdash.yaml` in the app directory raises rather than serving without access rules.
- Any further `FlowDashApp` parameters (for example `component_libraries`, `title`, `page_options`).

## Serve under a prefix or mount several apps

Use `build_project_routes` when you need both the route mapping and the loaded `Project` object, or when serving under a URL prefix or mounting multiple projects in one Panel server:

```python
import panel as pn

from lumen.flowdash.app import build_project_routes

prefix = "/analytics"
routes_ops, project_ops = build_project_routes(
    ["ops/data"],
    project="ops/flowdash.yaml",
    db_path="ops/dashboards.db",
    url_prefix=prefix,
    mount="/ops",
)
routes_fin, project_fin = build_project_routes(
    ["finance/data"],
    project="finance/flowdash.yaml",
    db_path="finance/dashboards.db",
    url_prefix=prefix,
    mount="/finance",
)

pn.serve(
    {**routes_ops, **routes_fin},
    port=5077,
    prefix=prefix,
    subpaths=True,
    show=False,
)
```

Pass the same `url_prefix` to `build_project_routes` and `prefix=` to `pn.serve`; Bokeh prepends the prefix once. Each mounted app enforces sign-in on its own mount path.

## Run session hooks

Lumen 2.0 does not execute Python hooks declared in YAML. Register session callbacks with Panel's standard hooks before calling `pn.serve`:

```python
import panel as pn


def on_created(session_context):
    # Initialize per-session state or telemetry here.
    pass


def on_destroyed(session_context):
    # Clean up per-session resources here.
    pass


pn.state.on_session_created(on_created)
pn.state.on_session_destroyed(on_destroyed)
```

## Serve PDF ranges to a viewer

When embedding a signed-in hosted documents project (`documents:` in `flowdash.yaml`), pass every static directory your server exposes as `static_roots`, register the PDF byte-range handler with `document_patterns(service)` before opening any sessions, and start and close the document service on the server event loop after forking:

```python
from lumen.flowdash.app import build_project_routes
from lumen.flowdash.documents_routes import document_patterns

prefix = "/team"
routes, project = build_project_routes(
    project="flowdash.yaml",
    url_prefix=prefix,
    static_roots=["/var/www/static"],
)
service = project.context["lumen.document_service"]
patterns = document_patterns(service)
```

Pass `routes`, `subpaths=True`, `prefix=prefix` and `extra_patterns=patterns` to your Panel server, and call `await service.start()` on the server loop at startup and `await service.close()` on shutdown.

Requirements and behavior for hosted PDF ranges:

- **Auth and sessions:** requires `panel-flowdash` with `RequestIdentityResolver`, Panel OAuth with a deployment-unique cookie secret, signed Bokeh sessions and a live app session for that browser login. Basic auth, admin links and custom authorization callbacks cannot grant access to the PDF endpoint.
- **Mounts:** pass `mount="/a"` to `build_project_routes` to serve a documents project below `url_prefix` (the content URL becomes `/team/a/lumen/documents/...`). A loaded documents project can only be served on one mount. Do not share sessions or mount an unrestricted query engine alongside a documents project.
- **Reverse proxy:** forward the prefix, original host and scheme, cookies and the `Range` header, and disable proxy caching and buffering for this endpoint.
- **Viewer URL:** call `session.content_url(document_id, version)` on `app.editor.context["lumen.document_session"]` to get `/team/lumen/documents/<id>/versions/<version>/content` (omitting `version` selects the current publication). Fall back to the text preview when `content_url` returns `None` or the viewer cannot load the PDF. Never mount the private blob storage directory as static files.
- **HTTP semantics:** `HEAD` returns the full length; `GET` serves one byte range (`206`), including suffix and open-ended ranges, and returns `416` on invalid, multiple or unsatisfiable ranges. Missing, replaced, deleted and unauthorized versions all return `404`. Access is rechecked between 256 KiB chunks and interrupted streams are closed immediately (revocation cannot recall bytes already delivered).

## See also

- [Add your own components](components.md) to register custom FlowDash components next to Lumen nodes.
- [Write an analysis](analyses.md) to register Python analyses and access rules with `build_routes`.

!!! flowdash "In FlowDash's docs"
    Embedding only the wiring canvas and layout editor without the full app shell, or scaling behind a reverse proxy, is covered in FlowDash's docs. See [Embed the Editor](https://panel-extensions.github.io/panel-flowdash/how-to/embed-the-editor/), [Serve a Project](https://panel-extensions.github.io/panel-flowdash/how-to/serve-project/) and [Deploy for Many Users](https://panel-extensions.github.io/panel-flowdash/how-to/deploy-for-many-users/).
