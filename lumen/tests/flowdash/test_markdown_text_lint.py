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
import re

from pathlib import Path

import lumen.flowdash

ROOT = Path(lumen.flowdash.__file__).parent

# Classes whose text argument is rendered as Markdown with HTML and math, however
# they are imported (``pn.ui.Markdown``, ``from panel.ui import Markdown``).
MARKDOWN_CLASSES = {"Typography", "Alert", "Markdown"}
# Functions whose text argument is rendered the same way.
MARKDOWN_SINKS = {"caption", "markdown_pane", "alert_pane"}
# Calls that escape their own argument but make a pane whose later updates are not.
ESCAPING_SINKS = {"text_typography", "text_alert"}
# A format spec that only a number accepts, so the value cannot be a string.
NUMERIC_SPEC = re.compile(r"(.?[<>=^])?[-+ ]?z?#?0?\d*[,_]?(\.\d+)?[bcdeEfFgGnoxX%]")
# Calls that return text safe to render as Markdown.
ESCAPES = {"escape_markdown", "_literal", "code_span", "code_block", "len"}


def _name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_name(node.value)}.{node.attr}"
    return ""


def _is_sink(call: ast.Call, functions=MARKDOWN_SINKS) -> bool:
    name = _name(call.func)
    return name in functions or name.rsplit(".", 1)[-1] in MARKDOWN_CLASSES


def _numeric_spec(spec: ast.JoinedStr) -> bool:
    return (
        all(isinstance(v, ast.Constant) for v in spec.values)
        and NUMERIC_SPEC.fullmatch("".join(v.value for v in spec.values)) is not None
    )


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
        return (node.format_spec is not None and _numeric_spec(node.format_spec)) or _safe(node.value)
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


def _local(node: ast.AST) -> str | None:
    return node.id if isinstance(node, ast.Name) else None


def _assignments(scope: ast.AST):
    for node in ast.walk(scope):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                yield node, target, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            yield node, node.target, node.value


def _updates(scope: ast.AST, key):
    """Each later ``.object`` update, as (node, text), of a pane ``scope`` makes and names by ``key``."""
    panes = {
        name for _, target, value in _assignments(scope)
        if isinstance(value, ast.Call) and _is_sink(value, MARKDOWN_SINKS | ESCAPING_SINKS)
        and (name := key(target))
    }
    for node, target, value in _assignments(scope):
        if isinstance(target, ast.Attribute) and target.attr == "object" and key(target.value) in panes:
            yield node, value
    for node in ast.walk(scope):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "update" and isinstance(node.func.value, ast.Attribute)
                and node.func.value.attr == "param" and key(node.func.value.value) in panes):
            for keyword in node.keywords:
                if keyword.arg == "object":
                    yield node, keyword.value


def _findings(source: str, label: str) -> list[str]:
    tree = ast.parse(source, label)
    found = {}

    def report(node, what):
        found.setdefault(f"{label}:{node.lineno}: {what}: {ast.unparse(node)[:100]}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _is_sink(node) and not _safe(_text_arg(node)):
            report(node, "unescaped text in a Markdown pane")

    # Panes kept on ``self`` in a class, and in local variables of a function and the
    # functions nested in it.
    scopes = [(n, _self_attr) for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
    scopes += [(n, _local) for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    for scope, key in scopes:
        for node, text in _updates(scope, key):
            if not _safe(text):
                report(node, "unescaped text assigned to a Markdown pane")
    return list(found)


def test_lumen_flowdash_escapes_text_it_renders_as_markdown():
    findings = [
        f for path in sorted(ROOT.rglob("*.py"))
        for f in _findings(path.read_text(encoding="utf-8"), str(path.relative_to(ROOT.parent.parent)))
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
        caption(f"{len(name)} rows in {SECONDS} seconds, {1.5:.1f} s, {name:,d} rows, {name:>8.2%}")
        pn.ui.Markdown(escape_markdown(name))
        self._title.object = name
        self._title.object = f"Table {escape_markdown(name)}" if name else HELP
        self._alert.param.update(object="\\n\\n".join(name), visible=True)
        self._alert.param.update(object="\\n\\n".join(escape_markdown(p) for p in name))
        pn.ui.Markdown(", ".join(f"{code_span(k)} = {v}" for k, v in name))
        self._note: pn.ui.Alert = pn.ui.Alert("")
        self._note.object = name

def view(name):
    Typography(name)
    Markdown(f"{name:>10}")
    caption(f"{name:20} {name:.40} {name:s} {name:{SPEC}}")
    error = pn.ui.Alert(severity="error")
    other = Other()
    other.object = name

    def show(message):
        error.object = message
        error.param.update(object=message, visible=True)
        error.object = escape_markdown(message)

    return show
'''
    findings = _findings(source, "probe.py")
    assert sorted(int(f.split(":")[1]) for f in findings) == [6, 7, 10, 12, 14, 16, 19, 20, 21, 27, 28]
