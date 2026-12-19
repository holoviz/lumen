"""Check deferred and relative imports without importing the legacy stack."""

import ast

from importlib.util import resolve_name
from pathlib import Path

ROOT = Path(__file__).parents[2] / 'documents'
BLOCKED = ('panel', 'panel_flowdash', 'lumen.flowdash', 'lumen.ai')


def _imports(path):
    package = '.'.join(path.parent.relative_to(ROOT.parents[1]).parts)
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name('.' * node.level + (node.module or ''), package)
            yield from (f'{base}.{alias.name}' for alias in node.names)


def test_documents_has_no_ui_or_legacy_imports():
    paths = sorted(ROOT.rglob('*.py'))
    assert paths
    assert [
        (path, name) for path in paths for name in _imports(path)
        if any(name == prefix or name.startswith(prefix + '.') for prefix in BLOCKED)
    ] == []
