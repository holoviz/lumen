"""
Serve the demo with its delay-profile analysis registered under the access rule
``analyses.py`` sets, which only analysts pass. Everything else matches ``lumen serve``:

    python serve.py --port 5077 [--agent-model openrouter:openai/gpt-6-luna] [--basic-auth demo_users.json]

then open the URL it prints. ``demo_users.json`` holds throwaway demo passwords.
"""
import argparse
import os
import secrets

from pathlib import Path

import panel as pn

from analyses import ANALYSES, ANALYSIS_ACCESS, sources
# Internal: Bokeh has no public API for its extension static handler, which the pattern below needs.
from bokeh.embed.bundle import extension_dirs
from bokeh.server.views.multi_root_static_handler import MultiRootStaticHandler

# Internal: Lumen has no public way yet to serve its FlowDash app with analysis access rules set in code.
from lumen.flowdash.app import build_routes

HERE = Path(__file__).parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=5077)
    parser.add_argument("--agent-model", action="append")
    parser.add_argument("--basic-auth", help="A JSON file of user names and passwords to sign in with.")
    args = parser.parse_args()
    os.chdir(HERE)
    os.environ.setdefault("FLOWDASH_MCP_STDIO_COMMANDS", "python mcp_server.py")
    routes = build_routes(
        sources(), project="flowdash.yaml", agent_model=args.agent_model,
        analyses=ANALYSES, analysis_access=ANALYSIS_ACCESS,
    )
    auth = {}
    if args.basic_auth:
        # Without PANEL_COOKIE_SECRET each run signs cookies with its own secret, which only signs users out on restart.
        auth = {"basic_auth": args.basic_auth, "cookie_secret": os.environ.get("PANEL_COOKIE_SECRET") or secrets.token_urlsafe(32)}
    # Dashboard pages live below the root, e.g. /dash/<id>, and load extension resources relative to it.
    extensions = (r"/.+/static/extensions/(.*)", MultiRootStaticHandler, {"root": extension_dirs})
    print(f"Serving the NYC flights demo at http://localhost:{args.port}/", flush=True)  # noqa: T201
    pn.serve(
        routes, port=args.port, address="127.0.0.1", show=False, title="NYC Flight Operations",
        location=True, extra_patterns=[extensions],
        websocket_origin=[f"localhost:{args.port}", f"127.0.0.1:{args.port}"], **auth,
    )


if __name__ == "__main__":
    main()
