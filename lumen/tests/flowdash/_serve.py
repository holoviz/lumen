import argparse

from lumen.command.serve import LumenServe


def parse(*argv):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers()
    LumenServe(sub.add_parser("serve"))
    return parser.parse_args(["serve", *argv])
