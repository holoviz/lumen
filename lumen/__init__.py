from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

from .__version import __version__
from .config import config
from .filters.base import Filter
from .pipeline import Pipeline
from .sources.base import Source
from .state import state
from .transforms.base import Transform

if TYPE_CHECKING:
    from .dashboard import Dashboard
    from .layout import Layout
    from .sources.data import DataT
    from .views.base import View

_LAZY_ATTRS = {
    "Dashboard": (".dashboard", "Dashboard"),
    "Layout": (".layout", "Layout"),
    "View": (".views.base", "View"),
}

# Declared so type checkers treat these as public now that lumen ships py.typed
__all__ = [
    "Dashboard", "Filter", "Layout", "Pipeline", "Source", "Transform", "View",
    "__version__", "config", "read", "state",
]


def __getattr__(name: str):
    if name in _LAZY_ATTRS:
        module_name, attr = _LAZY_ATTRS[name]
        value = getattr(import_module(module_name, __package__), attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


def read(
    data: DataT | list[DataT] | dict[str, DataT], *, variables: list[str] | None = None,
    sel: dict | None = None, bbox: tuple[float, float, float, float] | None = None,
) -> Source:
    """
    Load data into a single Lumen Source.

    See :func:`lumen.sources.data.read` for the data it accepts and the
    ``variables``, ``sel`` and ``bbox`` options for remote data.
    """
    # Deferred: reading loads DuckDB, which import lumen avoids
    from .sources.data import read
    return read(data, variables=variables, sel=sel, bbox=bbox)
