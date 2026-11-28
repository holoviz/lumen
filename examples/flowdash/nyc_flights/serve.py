"""
Serve the demo with its delay-profile analysis registered, which ``lumen serve``
has no option for. Everything else matches ``lumen serve --flowdash``:

    python serve.py --port 5077 [--agent-model openrouter:openai/gpt-6-luna] [--basic-auth credentials.json]
"""
import argparse
import os

from pathlib import Path

import panel as pn

from analyses import ANALYSES
from bokeh.embed.bundle import extension_dirs
from bokeh.server.views.multi_root_static_handler import MultiRootStaticHandler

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
        ["data/flights", "data/weather.db"], project="flowdash.yaml", agent_model=args.agent_model,
        analyses=ANALYSES, analysis_access={"delay_profile": {"allow_groups": ["analysts"]}},
    )
    auth = {}
    if args.basic_auth:
        auth = {"basic_auth": args.basic_auth, "cookie_secret": os.environ.get("PANEL_COOKIE_SECRET", "nyc-flights-demo")}
    # Dashboard pages live below the root, e.g. /dash/<id>, and load extension resources relative to it.
    extensions = (r"/.+/static/extensions/(.*)", MultiRootStaticHandler, {"root": extension_dirs})
    pn.serve(
        routes, port=args.port, address="127.0.0.1", show=False, title="NYC Flight Operations",
        location=True, extra_patterns=[extensions], **auth,
    )


if __name__ == "__main__":
    main()
