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

__all__ = ["YAML_SUFFIXES", "LumenServe", "Run", "main"]


def main(args=None):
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

    argv = list(sys.argv if args is None else args)
    if len(argv) == 1:
        argv.append(LumenServe.name)
    argv = transform_cmds(argv)
    args = parser.parse_args(argv[1:])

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
