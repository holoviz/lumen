from __future__ import annotations

import ast

from pathlib import Path

import lumen

ROOT = Path(lumen.__file__).parent

FORBIDDEN = (
    "lumen.views", "lumen.filters", "lumen.transforms", "lumen.variables",
    "lumen.state", "lumen.dashboard", "lumen.target",
)
# The SQL transforms compile queries and stay.
ALLOWED = ("lumen.transforms.sql",)


def _module(path: Path) -> str:
    parts = path.relative_to(ROOT.parent).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _imported(path: Path) -> set[str]:
    """The absolute names of the modules ``path`` imports from, relative imports resolved."""
    module = _module(path)
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                base = base[:len(base) - node.level + 1]
                prefix = ".".join(base)
                name = f"{prefix}.{node.module}" if node.module else prefix
                if not node.module:
                    names.update(f"{prefix}.{alias.name}" for alias in node.names)
            else:
                name = node.module
            names.add(name)
    return names


def _forbidden(name: str) -> bool:
    if any(name == allowed or name.startswith(f"{allowed}.") for allowed in ALLOWED):
        return False
    return any(name == banned or name.startswith(f"{banned}.") for banned in FORBIDDEN)
