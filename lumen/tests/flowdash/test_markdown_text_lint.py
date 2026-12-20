"""
Text that reaches a Markdown pane in lumen/flowdash is either written in the code
or escaped first.

``pn.ui.Typography``, ``pn.ui.Alert``, ``pn.ui.Markdown`` and FlowDash's
``caption`` render their object as Markdown with raw HTML and MathJax, so a table
name, a file name, a URL segment or an error message passed to them as it is can
inject markup. This lint allows only string literals, module constants, the
escaping helpers and f-strings built from those, in the call and in later
``.object`` updates of a pane the call made.
"""

from __future__ import annotations

import ast

from pathlib import Path

import lumen.flowdash

ROOT = Path(lumen.flowdash.__file__).parent

# Calls whose text argument is rendered as Markdown with HTML and math.
MARKDOWN_SINKS = {
    "pn.ui.Typography", "pn.ui.Alert", "pn.ui.Markdown", "pn.pane.Markdown", "pn.pane.Alert",
    "caption", "markdown_pane", "alert_pane",
}
# Calls that escape their own argument but make a pane whose later updates are not.
ESCAPING_SINKS = {"text_typography", "text_alert"}
# Calls that return text safe to render as Markdown.
ESCAPES = {"escape_markdown", "_literal", "code_span", "code_block", "len"}


def _name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_name(node.value)}.{node.attr}"
    return ""


def _safe(node: ast.AST | None) -> bool:
    if node is None:
        return True
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (str, int, float)) or node.value is None
    if isinstance(node, ast.Name):
        return node.id.isupper()
    if isinstance(node, ast.Call):
        if _is_join(node):
            return _safe_items(node.args[0])
        return _name(node.func).rsplit(".", 1)[-1] in ESCAPES
    if isinstance(node, ast.JoinedStr):
        return all(_safe(v) for v in node.values)
    if isinstance(node, ast.FormattedValue):
        # A format spec such as ``:.1f`` only formats numbers.
        return node.format_spec is not None or _safe(node.value)
    if isinstance(node, ast.IfExp):
        return _safe(node.body) and _safe(node.orelse)
    if isinstance(node, ast.BoolOp):
        return all(_safe(v) for v in node.values)
    if isinstance(node, ast.BinOp):
        return _safe(node.left) and _safe(node.right)
    return False


def _is_join(call: ast.Call) -> bool:
    """``"sep".join(items)`` with a literal separator."""
    func = call.func
    return (
        isinstance(func, ast.Attribute) and func.attr == "join" and isinstance(func.value, ast.Constant)
        and isinstance(func.value.value, str) and len(call.args) == 1
    )


def _safe_items(node: ast.AST) -> bool:
    if isinstance(node, (ast.GeneratorExp, ast.ListComp)):
        return _safe(node.elt)
    if isinstance(node, ast.Call) and _name(node.func) == "map" and node.args:
        return _name(node.args[0]).rsplit(".", 1)[-1] in ESCAPES
    if isinstance(node, (ast.List, ast.Tuple)):
        return all(_safe(e) for e in node.elts)
    return False


def _text_arg(call: ast.Call) -> ast.AST | None:
    for keyword in call.keywords:
        if keyword.arg == "object":
            return keyword.value
    return call.args[0] if call.args else None


def _self_attr(node: ast.AST) -> str | None:
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
        return node.attr
    return None


def _findings(source: str, label: str) -> list[str]:
    tree = ast.parse(source, label)
    found = []

    def report(node, what):
        found.append(f"{label}:{node.lineno}: {what}: {ast.unparse(node)[:100]}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _name(node.func) in MARKDOWN_SINKS and not _safe(_text_arg(node)):
            report(node, "unescaped text in a Markdown pane")

    for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
        panes = {
            attr
            for node in ast.walk(cls) if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
            and _name(node.value.func) in MARKDOWN_SINKS | ESCAPING_SINKS
            for target in node.targets if (attr := _self_attr(target))
        }
        for node in ast.walk(cls):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if (isinstance(target, ast.Attribute) and target.attr == "object"
                            and _self_attr(target.value) in panes and not _safe(node.value)):
                        report(node, "unescaped text assigned to a Markdown pane")
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "update" and isinstance(node.func.value, ast.Attribute)
                    and node.func.value.attr == "param" and _self_attr(node.func.value.value) in panes):
                for keyword in node.keywords:
                    if keyword.arg == "object" and not _safe(keyword.value):
                        report(node, "unescaped text assigned to a Markdown pane")
    return found


def test_lumen_flowdash_escapes_text_it_renders_as_markdown():
    findings = [
        f for path in sorted(ROOT.rglob("*.py"))
        for f in _findings(path.read_text(), str(path.relative_to(ROOT.parent.parent)))
    ]
    assert not findings, (
        "Pass dynamic text through panel_flowdash.ui.text.text_typography, text_alert or "
        "escape_markdown before a Markdown pane renders it:\n" + "\n".join(findings)
    )


def test_the_lint_flags_dynamic_text_and_allows_escaped_text():
    source = '''
class Probe:
    def __init__(self, name):
        self._title = pn.ui.Typography("", variant="h6")
        self._alert = text_alert("")
        pn.ui.Markdown(f"{name}: no output")
        pn.ui.Typography(name)
        caption(f"{len(name)} rows in {SECONDS} seconds, {1.5:.1f} s")
        pn.ui.Markdown(escape_markdown(name))
        self._title.object = name
        self._title.object = f"Table {escape_markdown(name)}" if name else HELP
        self._alert.param.update(object="\\n\\n".join(name), visible=True)
        self._alert.param.update(object="\\n\\n".join(escape_markdown(p) for p in name))
        pn.ui.Markdown(", ".join(f"{code_span(k)} = {v}" for k, v in name))
'''
    findings = _findings(source, "probe.py")
    assert sorted(int(f.split(":")[1]) for f in findings) == [6, 7, 10, 12, 14]
