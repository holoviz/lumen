"""
``lumen.flowdash`` and ``lumen.agent`` stand on FlowDash's views and Lumen's
SQL layer only: neither directly imports the classic dashboard stack (views, widget
filters, pandas transforms, variables, global state, dashboard and target),
which Lumen 2.0 removes. The modules are read, not imported, so a lazy
import inside a function counts too. Importing ``lumen`` itself still loads
those modules, so this checks the two packages' own imports, not what they load.
"""
from __future__ import annotations

import ast

from pathlib import Path

import lumen

ROOT = Path(lumen.__file__).parent
PACKAGES = ("flowdash", "agent")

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


def _legacy_imports() -> set[tuple[str, str]]:
    found = set()
    for package in PACKAGES:
        for path in sorted((ROOT / package).rglob("*.py")):
            found.update((_module(path), name) for name in _imported(path) if _forbidden(name))
    return found


def test_imports_resolve_relative_to_their_package():
    assert "lumen.transforms.sql" in _imported(ROOT / "flowdash" / "nodes.py")
    assert "lumen.flowdash.views" in _imported(ROOT / "flowdash" / "__init__.py")
    assert _forbidden("lumen.views.base") and _forbidden("lumen.transforms")
    assert not _forbidden("lumen.transforms.sql") and not _forbidden("lumen.viewsx")


def test_flowdash_and_agent_import_nothing_of_the_classic_stack():
    found = _legacy_imports()
    assert not found, "\n".join(f"{module} imports {name}" for module, name in sorted(found))
