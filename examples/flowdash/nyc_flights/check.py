"""
Load each demo dashboard into an editor with the app's sources, metrics and
analyses, and report what validating and running it finds:

    python check.py [--as victor] [dashboards/airport-operations.yaml ...]

It runs as the analyst ana by default; ``--as victor`` shows what the viewer
persona's access rules leave out.
"""
import json
import sys

from pathlib import Path

from analyses import ANALYSES
from panel_flowdash import FlowDash
from panel_flowdash.agent import DashboardOps
from panel_flowdash.agent.yaml_format import parse_yaml
from panel_flowdash.auth import Identity

from lumen.flowdash import (
    ANALYSES_KEY, CATALOG_KEY, COMPONENTS, METRICS_KEY,
)
from lumen.flowdash.access import IDENTITY_KEY, parse_analysis_access
from lumen.flowdash.analysis import ANALYSES_ACCESS_KEY
from lumen.flowdash.app import name_sources, resolve_sources, source_refs
from lumen.flowdash.catalog import ProjectCatalog
from lumen.flowdash.metrics import ProjectMetrics
from lumen.flowdash.nodes import SOURCES_KEY
from lumen.flowdash.project import load_project

HERE = Path(__file__).parent

PERSONAS = {
    "ana": Identity("ana", groups=frozenset({"analysts", "ops-admins"})),
    "victor": Identity("victor", groups=frozenset({"viewers"})),
}


def context(user: str = "ana") -> dict:
    sources = source_refs(resolve_sources([str(HERE / "data/flights"), str(HERE / "data/weather.db")]))
    name_sources(sources)
    base = {
        SOURCES_KEY: sources, ANALYSES_KEY: ANALYSES, IDENTITY_KEY: PERSONAS[user],
        ANALYSES_ACCESS_KEY: parse_analysis_access({"delay_profile": {"allow_groups": ["analysts"]}}, known=ANALYSES),
    }
    project = load_project(str(HERE / "flowdash.yaml"), {**base, "project_dir": HERE})
    return {**base, METRICS_KEY: ProjectMetrics(project), CATALOG_KEY: ProjectCatalog(project)}


def check(path: Path, ctx: dict) -> bool:
    doc = parse_yaml(path.read_text(encoding="utf-8"))
    editor = FlowDash(components=COMPONENTS, notifications=False, inspect_outputs=True, context=dict(ctx), history=False)
    try:
        editor.import_dashboard(doc)
        ops = DashboardOps(editor)
        issues = ops.validate(standalone=True)
        report = ops.preview(rows=3)
    finally:
        editor.dispose()
    print(f"== {path.name}: {report['status']}")  # noqa: T201
    for issue in issues:
        print("  issue:", issue)  # noqa: T201
    for name, node in report["nodes"].items():
        if node.get("status") != "ok":
            print(f"  {name}: {json.dumps(node, default=str)[:600]}")  # noqa: T201
    return report["status"] == "ok" and not [i for i in issues if getattr(i, "severity", "error") == "error"]


def main() -> int:
    args = sys.argv[1:]
    user = "ana"
    if args[:1] == ["--as"]:
        user, args = args[1], args[2:]
    ctx = context(user)
    paths = [Path(p) for p in args] or sorted((HERE / "dashboards").glob("*.yaml"))
    return 0 if all([check(path, ctx) for path in paths]) else 1


if __name__ == "__main__":
    sys.exit(main())
