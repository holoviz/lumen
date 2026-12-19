"""Keep the 2.0 UI on Panel's public component namespace."""
import ast

from pathlib import Path

import panel as pn

ROOT = Path(__file__).parents[2]
# Only the notebook API in lumen.ai is part of the 2.0 UI.
NOTEBOOK = ('_agent_backend', 'answer', 'backends', 'checks', 'notebook', 'overview', 'selection')
CLASSIC = {'chat', 'indicators', 'layout', 'pane', 'param', 'widgets'} | {
    name for name in dir(pn.ui) if name[0].isupper()
}
ALLOWED = {
    ('lumen/ai/answer.py', 'panel.pane.vega.ds_to_records'),
    ('lumen/ai/selection.py', 'panel.pane.HoloViews'),
    ('lumen/analysis.py', 'panel.chat.ChatFeed'),
}


def _ui_files():
    for package in ('agent', 'command', 'data', 'documents', 'flowdash'):
        yield from (ROOT / 'lumen' / package).rglob('*.py')
        yield from (ROOT / 'lumen/tests' / package).rglob('*.py')
    for name in NOTEBOOK:
        yield ROOT / f'lumen/ai/{name}.py'
        yield from (ROOT / 'lumen/tests/ai').glob(f'test_{name.lstrip("_")}*.py')
    for name in ('analysis.py', 'pipeline.py', 'pipeline_viewer.py', 'transforms/base.py', 'tests/test_pipeline_viewer.py'):
        yield ROOT / 'lumen' / name
    yield from (ROOT / 'tests/evals').rglob('*.py')
    yield from (ROOT / 'examples').rglob('*.py')


def test_components_use_panel_ui():
    """Flag classic component imports and qualified names, including inside functions."""
    violations = []
    for path in _ui_files():
        relative = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding='utf-8'))
        panel_names = {'pn', 'panel'} | {
            alias.asname for node in ast.walk(tree) if isinstance(node, ast.Import)
            for alias in node.names if alias.name == 'panel' and alias.asname
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and not node.level:
                names = [f'{node.module}.{alias.name}' for alias in node.names]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in panel_names:
                names = [f'panel.{node.attr}']
            else:
                continue
            for name in names:
                if (relative, name) in ALLOWED:
                    continue
                package, _, component = name.partition('.')
                if package == 'panel_material_ui' or (package == 'panel' and component.split('.')[0] in CLASSIC):
                    violations.append(f'{relative}:{node.lineno}: {name}')
    assert not violations, 'Use panel.ui instead:\n' + '\n'.join(violations)
