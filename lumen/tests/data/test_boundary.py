"""
lumen.data must stay importable and usable without any LLM library and
without lumen.ai, whose package __init__ loads the agents, LLM wrappers and UI.
"""
import ast
import importlib.util
import subprocess
import sys
import textwrap

from pathlib import Path

BLOCKED = ("openai", "instructor", "anthropic", "pydantic_ai", "mistralai", "lumen.ai")

SCRIPT = textwrap.dedent("""
    import importlib.abc
    import pkgutil
    import sys

    BLOCKED = {blocked!r}

    def blocked(name):
        return any(name == b or name.startswith(b + ".") for b in BLOCKED)

    class Blocker(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if blocked(name):
                raise ImportError(f"{{name}} is blocked")
            return None

    sys.meta_path.insert(0, Blocker())

    import lumen.data

    for info in pkgutil.iter_modules(lumen.data.__path__, "lumen.data."):
        importlib.import_module(info.name)

    from lumen.config import SOURCE_TABLE_SEPARATOR as SEP
    from lumen.data import (
        Column, Metaset, TableCatalogEntry, build_distinct_values_sql,
        clean_sql, validate_read_only_sql,
    )

    validate_read_only_sql(clean_sql("SELECT a FROM t"), "duckdb")
    build_distinct_values_sql("SELECT * FROM t", "a", "duckdb", like="x")
    slug = f"s{{SEP}}t"
    Metaset(query=None, catalog={{slug: TableCatalogEntry(slug, 1.0, [Column("a")])}}).compact_context()

    loaded = sorted(name for name in sys.modules if blocked(name))
    assert not loaded, loaded
    print("ok")
""").format(blocked=BLOCKED)


def test_lumen_data_imports_no_llm_library_or_lumen_ai():
    result = subprocess.run(
        [sys.executable, "-c", SCRIPT], capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("ok")


def _is_type_checking(test: ast.expr) -> bool:
    return (
        (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING")
        or (isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING")
    )


def _runtime_nodes(node: ast.AST):
    """Walk ``node`` like ``ast.walk``, skipping ``if TYPE_CHECKING:`` bodies."""
    yield node
    if isinstance(node, ast.If) and _is_type_checking(node.test):
        children = node.orelse
    else:
        children = ast.iter_child_nodes(node)
    for child in children:
        yield from _runtime_nodes(child)


def _imported_modules(path: Path, package: str) -> set[str]:
    """The absolute names of the modules ``path`` imports at runtime, lazily or not."""
    names: set[str] = set()
    for node in _runtime_nodes(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.rsplit(".", node.level - 1)[0] if node.level > 1 else package
                module = f"{base}.{node.module}" if node.module else base
            else:
                module = node.module or ""
            names.add(module)
            names.update(f"{module}.{alias.name}" for alias in node.names)
    return names


def _within(name: str, packages: tuple[str, ...]) -> bool:
    return any(name == p or name.startswith(p + ".") for p in packages)


def legacy_ai_imports(package: str, allowed: dict[str, tuple[str, ...]] | None = None) -> dict[str, list[str]]:
    allowed = allowed or {}
    root = Path(importlib.util.find_spec(package).origin).parent
    found = {}
    for path in sorted(root.rglob("*.py")):
        module = ".".join((package, *path.relative_to(root).with_suffix("").parts))
        parent = module.rsplit(".", 1)[0] if path.name != "__init__.py" else module.removesuffix(".__init__")
        legacy = sorted(
            name for name in _imported_modules(path, parent)
            if _within(name, ("lumen.ai",)) and not _within(name, allowed.get(module, ()))
        )
        if legacy:
            found[module] = legacy
    return found


# Source.ask, .chat, .overview and .check are the notebook API, which lives in
# lumen.ai until it moves out; nothing else in lumen.sources may use lumen.ai.
NOTEBOOK_API = {"lumen.sources.base": ("lumen.ai.answer", "lumen.ai.checks", "lumen.ai.overview")}


def test_lumen_sources_imports_nothing_from_lumen_ai_but_the_notebook_api():
    assert legacy_ai_imports("lumen.sources", NOTEBOOK_API) == {}


SOURCES_SCRIPT = textwrap.dedent("""
    import importlib
    import importlib.abc
    import io
    import pkgutil
    import sys

    class Blocker(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name == "lumen.ai" or name.startswith("lumen.ai."):
                raise AssertionError(f"{name} was imported")
            return None

    sys.meta_path.insert(0, Blocker())

    import lumen.sources

    for info in pkgutil.walk_packages(lumen.sources.__path__, "lumen.sources.", onerror=lambda name: None):
        try:
            importlib.import_module(info.name)
        except ImportError:
            pass  # an optional connector whose library is not installed

    from lumen.sources.ingest import read_file_to_dataframes

    result = read_file_to_dataframes(io.BytesIO(b"a,b\\n1,2\\n"), "csv", alias="t")
    assert list(result.tables["t"].columns) == ["a", "b"]
    print("ok")
""")


def test_lumen_sources_loads_no_lumen_ai_module():
    result = subprocess.run(
        [sys.executable, "-c", SOURCES_SCRIPT], capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("ok")


def test_imported_modules_skips_type_checking_imports_only(tmp_path):
    path = tmp_path / "mod.py"
    path.write_text(textwrap.dedent("""
        from typing import TYPE_CHECKING

        if TYPE_CHECKING:
            from ..ai.llm import Llm
        else:
            from ..ai.answer import Answer

        def ask():
            from ..ai.overview import overview
    """), encoding="utf-8")

    names = _imported_modules(path, "lumen.sources")

    assert "lumen.ai.llm" not in names
    assert {"lumen.ai.answer", "lumen.ai.overview"} <= names
