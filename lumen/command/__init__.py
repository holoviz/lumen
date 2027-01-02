from __future__ import annotations

import argparse
import logging
import sys
import traceback

from bokeh.command.util import die
from panel.command import transform_cmds

from .. import __version__
from .run import Run
from .serve import YAML_SUFFIXES, LumenServe

__all__ = ["YAML_SUFFIXES", "LumenServe", "Run", "build_parser", "main"]

# Options of the Lumen AI explorer, which lumen serve no longer serves. Launch
# scripts may still pass them with API keys or endpoints, so only their names
# are ever reported.
RETIRED_OPTIONS = (
    "--provider", "--api-key", "--provider-endpoint", "--validation-mode", "--temperature",
    "--agents", "--model", "--model-kwargs", "--llm-model-url", "--logfire-tags",
    "--code-execution",
)


def _option_names(argv: list[str]) -> list[str]:
    """The option names among ``argv``, without the values given with ``=``."""
    return [arg.split("=", 1)[0] for arg in argv if arg.startswith("-")]


def build_parser() -> argparse.ArgumentParser:
    """The ``lumen`` argument parser with a subparser for each command."""
    parser = argparse.ArgumentParser(
        prog="lumen",
        description=(
            "Serve data in a FlowDash app built from Lumen's nodes, e.g. 'lumen serve data.csv' "
            "or 'lumen serve flowdash.yaml', or run a dashboard headlessly with 'lumen run'."
        ),
        epilog="See '<command> --help' to read about a specific subcommand.",
    )
    parser.add_argument('-v', '--version', action='version', version=__version__)
    subs = parser.add_subparsers(help="Sub-commands", dest="command")

    serve_parser = subs.add_parser(LumenServe.name, help="Serve data or a project file in a FlowDash app")
    serve_command = LumenServe(parser=serve_parser)
    serve_parser.set_defaults(invoke=serve_command.invoke)

    run_parser = subs.add_parser(Run.name, help=Run.help)
    run_command = Run(parser=run_parser)
    run_parser.set_defaults(invoke=run_command.invoke)
    return parser


def main(args=None):
    parser = build_parser()
    argv = list(sys.argv if args is None else args)
    if len(argv) == 1:
        argv.append(LumenServe.name)
    argv = transform_cmds(argv)
    if retired := [name for name in _option_names(argv[1:]) if name in RETIRED_OPTIONS]:
        parser.error(
            f"{', '.join(dict.fromkeys(retired))} configured the retired Lumen AI explorer. Give the "
            "FlowDash app's agent its models with --agent-model or the project file's ai: section."
        )
    # Argparse would print unrecognized arguments with their values, which may be secrets.
    args, unknown = parser.parse_known_args(argv[1:])
    if unknown:
        names = _option_names(unknown)
        values = len(unknown) - len(names)
        parser.error(
            "unrecognized arguments"
            + (f": {' '.join(names)}" if names else "")
            + (f" ({values} value{'s' if values > 1 else ''} not shown)" if values else "")
        )

    if not hasattr(args, "invoke"):
        parser.print_help()
        sys.exit(1)

    try:
        ret = args.invoke(args)
    except Exception as e:
        levels = logging.getLevelNamesMapping()
        if levels.get((getattr(args, 'log_level', None) or 'warn').upper(), 30) < 20:
            traceback.print_exc()
        die(str(e))

    if ret is False:
        sys.exit(1)
    elif ret is not True and isinstance(ret, int) and ret != 0:
        sys.exit(ret)


if __name__ == "__main__":
    main()
