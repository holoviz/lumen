"""The command line and node reference pages name what the code has, and nothing else."""
import argparse
import re

from pathlib import Path

import pytest

from lumen.command import RETIRED_OPTIONS, LumenServe, Run

DOCS = Path(__file__).parents[2] / "docs"
CLI_PAGE = DOCS / "reference" / "cli.md"
NODES_PAGE = DOCS / "reference" / "nodes.md"

pytestmark = pytest.mark.skipif(not CLI_PAGE.exists(), reason="needs the docs of a source checkout")

OPTION = re.compile(r"(?<![\w-])--[a-z][a-z0-9-]*")


@pytest.fixture(scope="module")
def parsers():
    parser = argparse.ArgumentParser(prog="lumen")
    subs = parser.add_subparsers(dest="command")
    serve = subs.add_parser(LumenServe.name)
    LumenServe(parser=serve)
    run = subs.add_parser(Run.name)
    Run(parser=run)
    return {LumenServe.name: serve, Run.name: run}


def options(parser, *, group=None):
    actions = parser._actions if group is None else next(
        g for g in parser._action_groups if g.title == group
    )._group_actions
    return {
        opt for action in actions if action.help != argparse.SUPPRESS
        for opt in action.option_strings if opt.startswith("--") and opt != "--help"
    }


def all_options(parser):
    return {opt for action in parser._actions for opt in action.option_strings}


def sections(text):
    """The page's text under each `## lumen <command>` heading."""
    parts = re.split(r"^## lumen (\w+)\s*$", text, flags=re.MULTILINE)
    return dict(zip(parts[1::2], parts[2::2], strict=True))


def test_cli_page_documents_every_command(parsers):
    assert set(sections(CLI_PAGE.read_text(encoding="utf-8"))) == set(parsers)


@pytest.mark.parametrize("command, group", [("serve", "Lumen"), ("run", None)])
def test_cli_page_documents_every_lumen_option(parsers, command, group):
    section = sections(CLI_PAGE.read_text(encoding="utf-8"))[command]
    missing = options(parsers[command], group=group) - set(OPTION.findall(section))
    assert not missing, f"lumen {command} options missing from {CLI_PAGE.name}: {sorted(missing)}"


@pytest.mark.parametrize("command", ["serve", "run"])
def test_cli_page_names_only_existing_options(parsers, command):
    section = sections(CLI_PAGE.read_text(encoding="utf-8"))[command]
    known = all_options(parsers[command]) | (set(RETIRED_OPTIONS) if command == "serve" else set())
    unknown = set(OPTION.findall(section)) - known
    assert not unknown, f"{CLI_PAGE.name} names lumen {command} options that don't exist: {sorted(unknown)}"


def command_lines(text):
    """Each `lumen serve` or `lumen run` command in the page's code blocks, joined across continuations."""
    for block in re.findall(r"^\s*```[^\n]*\n(.*?)^\s*```", text, flags=re.MULTILINE | re.DOTALL):
        for command in re.sub(r"\\\n\s*", " ", block).splitlines():
            if match := re.search(r"(?:^|[\s\"'])lumen (serve|run)\b(.*)", command):
                yield match[1], match[2].split("#")[0]


def test_docs_commands_use_existing_options(parsers):
    wrong = [
        f"{page.relative_to(DOCS)}: lumen {command} {opt}"
        for page in sorted(DOCS.rglob("*.md"))
        for command, rest in command_lines(page.read_text(encoding="utf-8"))
        for opt in OPTION.findall(rest) if opt not in all_options(parsers[command])
    ]
    assert not wrong


def test_nodes_page_matches_the_components():
    pytest.importorskip("panel_flowdash")
    from panel_flowdash import FlowDash

    from lumen.flowdash import COMPONENTS

    def names(ports):
        return [getattr(port, "name", port) for port in (ports.values() if isinstance(ports, dict) else ports)]

    editor = FlowDash(components=COMPONENTS, notifications=False)
    try:
        specs = {
            cid: (spec.title, names(spec.inputs), names(spec.config), names(spec.outputs))
            for cid, spec in editor.component_specs.items() if cid in COMPONENTS
        }
    finally:
        editor.dispose()

    rows = {}
    for line in NODES_PAGE.read_text(encoding="utf-8").splitlines():
        if match := re.match(r"\| (.+?) \(`(Lumen/\w+)`\) \|(.*)\|(.*)\|(.*)\|$", line):
            title, cid, *cells = match.groups()
            ports = [re.findall(r"`(\w+)`", cell) for cell in cells]
            rows[cid] = (title, *ports)
    assert rows == specs
