"""
lumen.agent must not depend on the legacy lumen.ai agent stack: its LLM
wrappers, actors, agents, coordinator, tools, UI, editors, controls, reports,
stories, vector stores or embeddings, nor on the lumen.ai helpers that moved
to lumen.data.

The check reads the source rather than importing it, because lumen/ai/__init__
still loads that whole stack whenever any lumen.ai submodule is imported.
"""
import ast

from pathlib import Path

import pytest

LEGACY = (
    "llm", "actor", "agents", "coordinator", "tools", "ui", "editors",
    "controls", "report", "story", "vector_store", "embeddings",
    "data_quality", "schemas", "utils",
)
# Legacy classes lumen/ai/__init__ re-exports at the package root.
LEGACY_EXPORTS = (
    "Coordinator", "DependencyResolver", "Planner", "ChatUI", "ExplorerUI",
    "DuckDBVectorStore", "NumpyVectorStore",
)
BLOCKED = tuple(f"lumen.ai.{name}" for name in (*LEGACY, *LEGACY_EXPORTS, "*"))

ROOT = Path(__file__).parents[2] / "agent"


def _blocked(name):
    return name == "lumen.ai" or any(name == b or name.startswith(b + ".") for b in BLOCKED)


def _module_name(path, root):
    parts = ("lumen", "agent", *path.relative_to(root).with_suffix("").parts)
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _imported_names(path, root):
    module = _module_name(path, root)
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                base = base[:max(0, len(base) - node.level + 1)]
                target = ".".join([*base, node.module] if node.module else base)
            else:
                target = node.module
            if target != "lumen.ai" and _blocked(target):
                yield node.lineno, target
                continue
            for alias in node.names:
                yield node.lineno, f"{target}.{alias.name}"


def legacy_imports(root=ROOT):
    paths = sorted(root.rglob("*.py"))
    assert paths, f"No Python files found under {root}"
    return sorted(
        f"{path.relative_to(root.parent.parent)}:{lineno} imports {name}"
        for path in paths
        for lineno, name in _imported_names(path, root)
        if _blocked(name)
    )


def test_lumen_agent_does_not_import_the_legacy_lumen_ai_stack():
    assert legacy_imports() == []


def test_legacy_imports_resolves_relative_and_nested_imports(tmp_path):
    root = tmp_path / "lumen" / "agent"
    (root / "sub").mkdir(parents=True)
    (root / "__init__.py").write_text("from ..ai import agents\nfrom ..ai.decisions import Choice\n")
    (root / "mod.py").write_text(
        "import lumen.ai\nfrom .. import ai\nfrom ..ai import ExplorerUI, decisions\n"
        "from ..ai import *\nfrom ..ai.agents.sql import format_exploration_result\n"
        "from ..ai.utils import clean_sql\n"
    )
    (root / "sub" / "mod.py").write_text(
        "def f():\n    from ...ai.llm import Llm\n    import lumen.ai.ui\n    from ...data.sql import clean_sql\n"
    )
    found = legacy_imports(root)
    assert [line.split(" imports ")[1] for line in found] == [
        "lumen.ai.agents",
        "lumen.ai", "lumen.ai", "lumen.ai.ExplorerUI", "lumen.ai.*",
        "lumen.ai.agents.sql", "lumen.ai.utils",
        "lumen.ai.llm", "lumen.ai.ui",
    ]


def test_legacy_imports_fails_closed_on_an_empty_root(tmp_path):
    with pytest.raises(AssertionError, match="No Python files"):
        legacy_imports(tmp_path)
