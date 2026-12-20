"""
Load each demo dashboard into an editor with the app's sources, metrics and
analyses, and report what validating and running it finds:

    python check.py [--as victor] [dashboards/airport-operations.yaml ...]

It runs as the analyst ana, who may see everything, by default; ``--as victor``
shows what the viewer persona's access rules leave out. It exits 1 when a
dashboard has a problem. Under ``--as``, a node the access rules refuse is
listed but expected, so it does not count as one.
"""
import argparse
import json
import sys

from pathlib import Path

import yaml

from analyses import ANALYSES, ANALYSIS_ACCESS, sources
from panel_flowdash import FlowDash, Identity
from panel_flowdash.agent import DashboardOps

from lumen.flowdash import (
    ANALYSES_ACCESS_KEY, ANALYSES_KEY, CATALOG_KEY, COMPONENTS, METRICS_KEY,
    SOURCES_KEY, ProjectCatalog,
)
from lumen.flowdash.access import IDENTITY_KEY, parse_analysis_access
# Internal: Lumen has no public way yet to name the sources `lumen serve` puts in an app's context.
from lumen.flowdash.app import name_sources, source_refs
from lumen.flowdash.metrics import ProjectMetrics
from lumen.flowdash.project import load_project

HERE = Path(__file__).parent
ANALYST = "ana"
# The messages a refused node gives; keep them in step with lumen/flowdash. A source, table,
# metric or analysis the person may not use is reported like a missing one, so those count too:
# the analyst's run, which expects no refusals, still catches a name that really is missing.
REFUSED = (
    "You do not have permission to access", "The app provides no source", "The app defines no metric",
    "The app defines no analysis", "The source has no table",
)


def is_refusal(text: str) -> bool:
    return any(message in text for message in REFUSED)


def personas() -> dict[str, Identity]:
    """The people of ``flowdash.yaml``'s ``permissions:`` section, with their groups."""
    project = yaml.safe_load((HERE / "flowdash.yaml").read_text(encoding="utf-8"))
    people = project["permissions"]["people"]
    return {name: Identity(name, groups=frozenset(spec.get("groups", []))) for name, spec in people.items()}


def context(user: str = ANALYST) -> dict:
    refs = source_refs(sources())
    name_sources(refs)
    base = {
        SOURCES_KEY: refs, ANALYSES_KEY: ANALYSES, IDENTITY_KEY: personas()[user],
        ANALYSES_ACCESS_KEY: parse_analysis_access(ANALYSIS_ACCESS, known=ANALYSES),
    }
    project = load_project(str(HERE / "flowdash.yaml"), {**base, "project_dir": HERE})
    return {**base, METRICS_KEY: ProjectMetrics(project), CATALOG_KEY: ProjectCatalog(project)}


def refused(node: dict) -> bool:
    """Whether every failed output of a node was refused by an access rule, its own or upstream."""
    errors = [o.get("error", "") for o in node.get("outputs", {}).values() if o.get("type") == "failure"]
    return all(is_refusal(error) for error in errors or [node.get("message", "")])


def run(path: Path, ctx: dict) -> tuple[list, dict]:
    """The validation issues and the preview report of one dashboard file."""
    editor = FlowDash(components=COMPONENTS, notifications=False, inspect_outputs=True, context=dict(ctx), history=False)
    try:
        editor.import_dashboard(path.read_text(encoding="utf-8"))
        ops = DashboardOps(editor)
        issues = ops.validate(standalone=True)
        report = ops.preview(rows=3)
    finally:
        editor.dispose()
    return issues, report


def refused_nodes(path: Path, ctx: dict) -> set[str]:
    """The nodes of a dashboard that fail, raising when one was not refused by an access rule."""
    report = run(path, ctx)[1]
    failed = {name: node for name, node in report["nodes"].items() if node.get("status") != "ok"}
    unrefused = [name for name, node in failed.items() if not refused(node)]
    if unrefused:
        raise AssertionError(f"{path.name}: nodes failed for another reason than access: {unrefused}")
    return set(failed)


def check(path: Path, ctx: dict, expect_refusals: bool = False) -> bool:
    issues, report = run(path, ctx)
    failed = {name: node for name, node in report["nodes"].items() if node.get("status") != "ok"}
    errors = [str(i) for i in issues if getattr(i, "severity", "error") == "error"]
    if expect_refusals:
        problems = [e for e in errors if not is_refusal(e)] + [n for n, node in failed.items() if not refused(node)]
    else:
        problems = errors + list(failed)
    status = report["status"]
    if failed and not problems:
        status = f"ok, {len(failed)} node(s) refused by access rules as expected"
    print(f"== {path.name}: {status}")  # noqa: T201
    for issue in issues:
        print("  issue:", issue)  # noqa: T201
    for name, node in failed.items():
        print(f"  {name}: {json.dumps(node, default=str)[:600]}")  # noqa: T201
    return not problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--as", dest="user", choices=list(personas()), default=ANALYST, help="The person to run as.")
    parser.add_argument("dashboards", nargs="*", type=Path)
    args = parser.parse_args(argv)
    user = args.user
    ctx = context(user)
    paths = args.dashboards or sorted((HERE / "dashboards").glob("*.yaml"))
    return 0 if all([check(path, ctx, expect_refusals=user != ANALYST) for path in paths]) else 1


if __name__ == "__main__":
    sys.exit(main())
