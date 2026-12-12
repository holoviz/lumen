"""
lumen.agent must not depend on the legacy lumen.ai agent stack: its LLM
wrappers, actors, agents, coordinator, tools, UI, editors, controls, reports,
stories, vector stores or embeddings.

The check reads the source rather than importing it, because lumen/ai/__init__
still loads that whole stack whenever any lumen.ai submodule is imported.
"""
import ast

from pathlib import Path

import lumen.agent

LEGACY = (
    "llm", "actor", "agents", "coordinator", "tools", "ui", "editors",
    "controls", "report", "story", "vector_store", "embeddings",
)
BLOCKED = tuple(f"lumen.ai.{name}" for name in LEGACY)

ROOT = Path(lumen.agent.__file__).parent


def _blocked(name):
    return any(name == b or name.startswith(b + ".") for b in BLOCKED)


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
                base = base[:len(base) - node.level + 1]
                target = ".".join([*base, node.module] if node.module else base)
            else:
                target = node.module
            if _blocked(target):
                yield node.lineno, target
                continue
            for alias in node.names:
                yield node.lineno, f"{target}.{alias.name}"


def legacy_imports(root=ROOT):
    return sorted(
        f"{path.relative_to(root.parent.parent)}:{lineno} imports {name}"
        for path in root.rglob("*.py")
        for lineno, name in _imported_names(path, root)
        if _blocked(name)
    )


def test_lumen_agent_does_not_import_the_legacy_lumen_ai_stack():
    assert legacy_imports() == []


def test_legacy_imports_resolves_relative_and_nested_imports(tmp_path):
    root = tmp_path / "lumen" / "agent"
    (root / "sub").mkdir(parents=True)
    (root / "__init__.py").write_text("from ..ai import agents\nfrom ..ai.decisions import Choice\n")
    (root / "sub" / "mod.py").write_text(
        "def f():\n    from ...ai.llm import Llm\n    import lumen.ai.ui\n    from ...data.sql import clean_sql\n"
    )
    found = legacy_imports(root)
    assert [line.split(" imports ")[1] for line in found] == [
        "lumen.ai.agents", "lumen.ai.llm", "lumen.ai.ui",
    ]
