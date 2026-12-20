"""
The %%lumen and %lumen magics: ask a source a question from a cell.

    %load_ext lumen.ai.notebook

    %%lumen penguins --as heaviest
    Which species was heaviest in {year}?

The cell is the question, with `{name}` filled in from the notebook's
variables (`{{` and `}}` for literal braces). Only plain variable names
are filled in: no attributes, items or format specs. The answer is shown and kept
as `heaviest`, or `_lumen` without --as. `%lumen penguins How many rows?`
asks in one line, where IPython fills in `{name}` itself.
"""
from __future__ import annotations

import re

from IPython.core.error import UsageError
from IPython.core.magic import Magics, line_cell_magic, magics_class

from .answer import ask

_USAGE = "%lumen source [--as name] question"
_FLAG = re.compile(r"\s*--(?:(confirm)|as[ =]\s*(\S+))(?=\s|$)")
_FIELD = re.compile(r"\{\{|\}\}|\{([^{}]*)\}|[{}]")


def _parse(line: str) -> tuple[str, str, str]:
    """
    The source, the name to keep the answer as and the
    rest of the line verbatim. Only the source and the flags before the
    question are parsed, so quotes and braces in the question are left alone.
    """
    source, _, rest = line.strip().partition(" ")
    if not source or source.startswith("--"):
        raise UsageError(f"Start with the variable to ask: {_USAGE}")
    name = "_lumen"
    while match := _FLAG.match(rest):
        if match.group(1):
            raise UsageError("--confirm is no longer supported: the agent chooses and runs tools in one turn.")
        elif match.group(2).isidentifier():
            name = match.group(2)
        else:
            raise UsageError(f"--as needs a variable name, not {match.group(2)!r}: {_USAGE}")
        rest = rest[match.end():]
    return source, name, rest.strip()


def _fill(text: str, namespace: dict) -> str:
    """``text`` with each ``{name}`` replaced by that variable, and ``{{``/``}}`` by a brace."""
    def field(match: re.Match) -> str:
        token = match.group(0)
        if token in ("{{", "}}"):
            return token[0]
        name = match.group(1)
        if name is None or not name.isidentifier():
            raise UsageError(
                f"The question has a brace that is not a variable ({token!r}); "
                "write {{ and }} for a literal brace, and {name} for a variable."
            )
        if name not in namespace:
            raise UsageError(f"The question names {{{name}}}, which is not a variable here.")
        return str(namespace[name])
    return _FIELD.sub(field, text)


@magics_class
class LumenMagics(Magics):

    @line_cell_magic
    def lumen(self, line: str, cell: str | None = None):
        source, name, words = _parse(line)
        namespace = self.shell.user_ns
        if source not in namespace:
            raise UsageError(f"No variable named {source!r} to ask; read your data with lumen.read first.")
        if cell is None:
            # IPython has already filled in {name} on a magic's line
            question = words
        elif words:
            raise UsageError(
                f"%%lumen takes only the source and flags on its line, but got {words!r}; "
                f"put the question in the cell. {_USAGE}"
            )
        else:
            question = _fill(cell.strip(), namespace)
        if not question:
            raise UsageError("Write the question after the source, or in the cell below %%lumen.")
        answer = ask(namespace[source], question)
        namespace[name] = answer
        return answer


def load_ipython_extension(ipython) -> None:
    ipython.register_magics(LumenMagics)
