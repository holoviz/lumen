"""Keep the 2.0 UI on Panel's public component namespace."""
import ast

from pathlib import Path

import panel as pn

ROOT = Path(__file__).parents[2]
# Only the notebook API in lumen.ai is part of the 2.0 UI.
NOTEBOOK = ('_agent_backend', 'answer', 'backends', 'checks', 'notebook', 'overview', 'selection')
CLASSIC = {'pane', 'widgets', 'layout'} | {name for name in dir(pn.ui) if name[0].isupper()}
ALLOWED = {
    ('lumen/ai/answer.py', 'panel.pane.vega.ds_to_records'),
}


def _ui_files():
    for package in ('agent', 'command', 'data', 'documents', 'flowdash'):
        yield from (ROOT / 'lumen' / package).rglob('*.py')
        yield from (ROOT / 'lumen/tests' / package).rglob('*.py')
    for name in NOTEBOOK:
        yield ROOT / f'lumen/ai/{name}.py'
        yield from (ROOT / 'lumen/tests/ai').glob(f'test_{name.lstrip("_")}*.py')
    for name in ('pipeline.py', 'pipeline_viewer.py', 'transforms/base.py', 'tests/test_pipeline_viewer.py'):
        yield ROOT / 'lumen' / name
    yield from (ROOT / 'tests/evals').rglob('*.py')
    yield from (ROOT / 'examples').rglob('*.py')


def test_components_use_panel_ui():
    """Flag classic component imports and qualified names, including inside functions."""
    violations = []
    for path in _ui_files():
        relative = path.relative_to(ROOT).as_posix()
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if isinstance(node, ast.ImportFrom) and not node.level:
                names = [f'{node.module}.{alias.name}' for alias in node.names]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in ('pn', 'panel'):
                names = [f'panel.{node.attr}']
            else:
                continue
            for name in names:
                if (relative, name) in ALLOWED:
                    continue
                if name.startswith('panel.') and name.split('.')[1] in CLASSIC:
                    violations.append(f'{relative}:{node.lineno}: {name}')
    assert not violations, 'Use panel.ui instead:\n' + '\n'.join(violations)
