"""Check deferred and relative imports without importing the legacy stack."""

import ast

from importlib.util import resolve_name
from pathlib import Path

ROOT = Path(__file__).parents[2] / 'documents'
BLOCKED = ('panel', 'panel_flowdash', 'lumen.flowdash', 'lumen.ai', 'lumen.agent', 'lumen.*')


def _imports(source, package):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name('.' * node.level + (node.module or ''), package)
            yield from (f'{base}.{alias.name}' for alias in node.names)


def _blocked(source, package):
    return {
        name for name in _imports(source, package)
        if any(name == prefix or name.startswith(prefix + '.') for prefix in BLOCKED)
    }


def test_documents_has_no_ui_or_agent_imports():
    paths = sorted(ROOT.rglob('*.py'))
    assert paths
    for path in paths:
        package = '.'.join(path.parent.relative_to(ROOT.parents[1]).parts)
        assert not _blocked(path.read_text(encoding='utf-8'), package), path


def test_boundary_catches_relative_deferred_and_wildcard_imports():
    source = (
        'from .. import ai\nfrom lumen.agent import *\nfrom .. import *\n'
        'def load():\n    import panel as pn\n    from ..flowdash.app import App\n    from . import worker\n'
    )
    assert _blocked(source, 'lumen.documents') == {
        'lumen.ai', 'lumen.agent.*', 'lumen.*', 'panel', 'lumen.flowdash.app.App',
    }
    assert _blocked('from ... import agent', 'lumen.documents.connectors') == {'lumen.agent'}
