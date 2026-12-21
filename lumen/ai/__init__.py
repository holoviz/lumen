from importlib import import_module
from typing import TYPE_CHECKING

import panel as pn

from ..analysis import Analysis
from ..sources.data import read

if TYPE_CHECKING:
    from . import embeddings, llm
    from .decisions import (
        Choice, DecisionModel, DecisionResult, Jev, Noul,
        OpenRouterDecisionModel, Score,
    )
    from .ui import ChatUI, ExplorerUI
    from .vector_store import DuckDBVectorStore, NumpyVectorStore


# Keep the classic UI importable without loading it on import.
def __getattr__(name):
    if name in ("embeddings", "llm"):
        return import_module(f".{name}", __name__)
    for module, exports in {
        "decisions": ("Choice", "DecisionModel", "DecisionResult", "Jev", "Noul", "OpenRouterDecisionModel", "Score"),
        "ui": ("ChatUI", "ExplorerUI"),
        "vector_store": ("DuckDBVectorStore", "NumpyVectorStore"),
    }.items():
        if name in exports:
            return getattr(import_module(f".{module}", __name__), name)
    raise AttributeError(name)


# Declared so type checkers treat these as public now that lumen ships py.typed
__all__ = [
    "Analysis", "ChatUI", "Choice", "DecisionModel", "DecisionResult",
    "DuckDBVectorStore", "ExplorerUI", "Jev", "Noul", "NumpyVectorStore",
    "OpenRouterDecisionModel", "Score", "embeddings", "llm", "read",
]

pn.chat.message.DEFAULT_AVATARS.update({
    "lumen": "https://holoviz.org/assets/lumen.png",
    "dataset": "🗂️",
    "sql": "🗄️",
    "router": "🚦",
})
