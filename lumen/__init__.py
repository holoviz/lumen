from __future__ import annotations

import sys

from importlib import import_module
from types import ModuleType
from typing import TYPE_CHECKING

from .__version import __version__

if TYPE_CHECKING:
    from .config import config
    from .filters.base import Filter
    from .pipeline import Pipeline
    from .sources.base import Source
    from .sources.data import DataT
    from .state import state
    from .transforms.base import Transform
    from .views.base import View

_LAZY_ATTRS = {
    "Filter": ".filters.base",
    "Pipeline": ".pipeline",
    "Source": ".sources.base",
    "Transform": ".transforms.base",
    "View": ".views.base",
    "config": ".config",
    "state": ".state",
}

# Declared so type checkers treat these as public now that lumen ships py.typed
__all__ = [
    "Filter", "Pipeline", "Source", "Transform", "View",
    "__version__", "config", "read", "state",
]


class _Lumen(ModuleType):
    # Python binds submodules on their parent. Preserve the former eager
    # ``from .config import config`` and its state equivalent in either import order.
    def __setattr__(self, name, value):
        if name in ("config", "state") and isinstance(value, ModuleType) and value.__name__ == f"lumen.{name}":
            value = getattr(value, name)
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _Lumen


def __getattr__(name: str):
    if name in _LAZY_ATTRS:
        value = getattr(import_module(_LAZY_ATTRS[name], __package__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


def read(
    data: DataT | list[DataT] | dict[str, DataT], *, variables: list[str] | None = None,
    sel: dict | None = None, bbox: tuple[float, float, float, float] | None = None,
    extensions: list[str] | None = None,
) -> Source:
    """
    Load data into a single Lumen Source.

    See :func:`lumen.sources.data.read` for the data it accepts and the
    ``variables``, ``sel`` and ``bbox`` options for remote data, and the
    ``extensions`` option for DuckDB extensions to load into the source.
    """
    # Deferred: reading loads DuckDB, which import lumen avoids
    from .sources.data import read
    return read(data, variables=variables, sel=sel, bbox=bbox, extensions=extensions)
