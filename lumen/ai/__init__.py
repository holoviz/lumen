from importlib import import_module
from typing import TYPE_CHECKING

import panel as pn

from ..analysis import Analysis
from ..sources.data import read
from .answer import (
    Answer, Answers, Chat, aask, aask_many, ask, ask_many, chat, clear_cache,
    configure,
)

if TYPE_CHECKING:
    from . import (
        actor, agents, embeddings, llm,
    )
    from .coordinator import Coordinator, DependencyResolver, Planner
    from .decisions import (
        Choice, DecisionModel, DecisionResult, Jev, Noul,
        OpenRouterDecisionModel, Score,
    )
    from .ui import ChatUI, ExplorerUI
    from .vector_store import DuckDBVectorStore, NumpyVectorStore


# Keep the classic UI importable without loading its agents for notebook calls.
def __getattr__(name):
    if name in ("actor", "agents", "embeddings", "llm"):
        return import_module(f".{name}", __name__)
    for module, exports in {
        "decisions": ("Choice", "DecisionModel", "DecisionResult", "Jev", "Noul", "OpenRouterDecisionModel", "Score"),
        "coordinator": ("Coordinator", "DependencyResolver", "Planner"),
        "ui": ("ChatUI", "ExplorerUI"),
        "vector_store": ("DuckDBVectorStore", "NumpyVectorStore"),
    }.items():
        if name in exports:
            return getattr(import_module(f".{module}", __name__), name)
    raise AttributeError(name)


# Declared so type checkers treat these as public now that lumen ships py.typed
__all__ = [
    "Analysis", "Answer", "Answers", "Chat", "ChatUI", "Choice", "Coordinator",
    "DecisionModel", "DecisionResult", "DependencyResolver", "DuckDBVectorStore",
    "ExplorerUI", "Jev", "Noul", "NumpyVectorStore", "OpenRouterDecisionModel",
    "Planner", "Score", "aask", "aask_many", "actor", "agents", "ask", "ask_many", "chat", "clear_cache", "configure",
    "embeddings", "llm", "read",
]

pn.chat.message.DEFAULT_AVATARS.update({
    "lumen": "https://holoviz.org/assets/lumen.png",
    "dataset": "🗂️",
    "sql": "🗄️",
    "router": "🚦",
})
