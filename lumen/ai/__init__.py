from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import llm


# Load the provider wrappers only when they are used.
def __getattr__(name):
    if name == "llm":
        return import_module(".llm", __name__)
    raise AttributeError(name)


__all__ = ["llm"]
