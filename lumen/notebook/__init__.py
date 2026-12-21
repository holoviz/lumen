"""
Ask questions of data from a notebook or script and get Answers back:
``source.ask``, ``ask``, ``chat`` and the ``%lumen`` magic
(``%load_ext lumen.notebook``). Questions run on the FlowDash agent.
"""
from ..sources.data import read
from .answer import (
    Answer, Answers, Chat, aask, aask_many, ask, ask_many, chat, clear_cache,
    configure,
)
from .checks import CheckResult
from .overview import Overview

__all__ = [
    "Answer", "Answers", "Chat", "CheckResult", "Overview", "aask", "aask_many",
    "ask", "ask_many", "chat", "clear_cache", "configure", "read",
]


def load_ipython_extension(ipython) -> None:
    """Register %lumen and %%lumen; IPython is only imported here."""
    from .magic import LumenMagics

    ipython.register_magics(LumenMagics)
