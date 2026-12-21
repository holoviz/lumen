from importlib import import_module
from typing import TYPE_CHECKING

from ..analysis import Analysis
from ..sources.data import read

if TYPE_CHECKING:
    from . import llm
    from .decisions import (
        Choice, DecisionModel, DecisionResult, Jev, Noul,
        OpenRouterDecisionModel, Score,
    )

_DECISIONS = ("Choice", "DecisionModel", "DecisionResult", "Jev", "Noul", "OpenRouterDecisionModel", "Score")


# Load the provider wrappers and decision models only when they are used.
def __getattr__(name):
    if name == "llm":
        return import_module(".llm", __name__)
    if name in _DECISIONS:
        return getattr(import_module(".decisions", __name__), name)
    raise AttributeError(name)


# Declared so type checkers treat these as public now that lumen ships py.typed
__all__ = [
    "Analysis", "Choice", "DecisionModel", "DecisionResult", "Jev", "Noul",
    "OpenRouterDecisionModel", "Score", "llm", "read",
]
