"""Scan lumen/flowdash for styling values outside FlowDash's design token scales.

A copy of panel-flowdash's ``tests/_design_lint.py``, which is test code and
not part of its package; keep the two in step. The scales come from
``panel_flowdash.ui``, so the lint follows FlowDash when they change. Used by
``test_design_tokens_lint.py``. A finding is one declaration in one file: a
px font size, a radius, a spacing value, a viewport breakpoint or a page width
that is not a step of FlowDash's token scales.

``python -m lumen.tests.flowdash._design_lint`` lists every finding with its
file and line, allowed ones marked; ``--allowlist`` prints the counts in the
allowlist's format, to copy entries from when the allowlist shrinks.
"""

from __future__ import annotations

import ast
import io
import re
import sys
import tokenize

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from panel_flowdash.ui import BREAKPOINTS, WIDTH

try:
    from panel_flowdash.ui import (
        MUI_SPACING_UNIT, RADIUS, SPACE, TYPE,
    )
except ImportError:
    # panel-flowdash 0.1.0rc35 and older keep the scales private; these are
    # rc35's values. Drop the fallback once Lumen requires a release that
    # exports them (panel-extensions/panel-flowdash#469).
    SPACE = (0, 2, 4, 8, 12, 16, 24, 32, 48)
    MUI_SPACING_UNIT = 8
    RADIUS = {"sm": 4, "md": 8, "lg": 12, "full": 999}
    TYPE_REM = (0.6875, 0.75, 0.8125, 0.875, 1, 1.25, 1.75)
else:
    TYPE_REM = tuple(float(step.size.removesuffix("rem")) for step in TYPE.values())

SRC = Path(__file__).parents[2] / "flowdash"

_SKIP_FILES: set[str] = set()

SPACE_PX = set(SPACE)
# Bare numbers in MUI ``sx`` are theme spacing units; in a React ``style`` they
# are px. Outside a JSX ``style={{...}}`` line a bare number passes if it fits either.
SPACE_NUMBERS = SPACE_PX | {px / MUI_SPACING_UNIT for px in SPACE}
RADIUS_PX = set(RADIUS.values()) | {0}
# Numeric ``sx`` radii multiply the theme's shape: sm, md and lg.
RADIUS_NUMBERS = RADIUS_PX | {1, 2, 3}
FONT_REM = set(TYPE_REM)
BREAKPOINT_PX = set(BREAKPOINTS.values()) | {round(v - 0.05, 2) for v in BREAKPOINTS.values()}
PAGE_WIDTH_PX = set(WIDTH.values())
# A max-width wider than this sizes a page or a page column, not a component:
# dialogs, cards and popovers stay within MUI's sm dialog and a little over.
PAGE_WIDTH_FROM = 700

_SIDES = r"(?:-(?:top|bottom|left|right|inline|block)(?:-start|-end)?)?"
_CAMEL_SIDES = r"(?:Top|Bottom|Left|Right|Inline|Block)?(?:Start|End)?"
# Each category: the property names a declaration may use, as one alternation.
PROPERTIES = {
    "font-size": r"font-size|fontSize",
    "radius": (
        r"border(?:-(?:top|bottom)-(?:left|right))?-radius"
        r"|border(?:Top|Bottom)?(?:Left|Right)?Radius"
    ),
    "spacing": (
        rf"padding{_SIDES}|margin{_SIDES}|gap|row-gap|column-gap"
        rf"|padding{_CAMEL_SIDES}|margin{_CAMEL_SIDES}|rowGap|columnGap"
        r"|p|px|py|pt|pb|pl|pr|m|mx|my|mt|mb|ml|mr"
    ),
    "page-width": r"max-width|maxWidth",
}
# A declaration: a property, optionally quoted (a dict key), a colon and its
# value, quoted or running to the end of the CSS declaration.
_DECLARATION = re.compile(
    r"(?<![\w$.-])(?P<q>[\"']?)(?P<prop>{props})(?P=q)\s*:\s*"
    r"(?:(?P<vq>[\"'`])(?P<quoted>[^\"'`\n]*?)(?P=vq)|(?P<bare>[^;\"'`\n{{}},)]+))"
)
_DECLARATIONS = {
    category: re.compile(_DECLARATION.pattern.format(props=props))
    for category, props in PROPERTIES.items()
}
_MEDIA = re.compile(r"\(\s*(?:max|min)-width\s*:\s*(?P<value>[\d.]+)px\s*\)")
# Panel's margin and max_width keywords, in px.
_PANEL_MARGIN = re.compile(
    r"(?<![\w.])margin\s*=\s*(?P<value>\([^()]*\)|-?\d+(?:\.\d+)?)(?![\w.(])"
)
# A breakpoint constant given as a number: ``PHONE_BREAKPOINT = 600``.
_BREAKPOINT_CONSTANT = re.compile(
    r"^\s*(?P<name>\w*BREAKPOINT\w*)\s*(?::[^=]+)?=\s*(?P<value>\d+(?:\.\d+)?)\s*$"
)
_PANEL_MAX_WIDTH = re.compile(r"(?<![\w.])max_width\s*=\s*(?P<value>\d+)(?![\w.(])")
_LENGTH = re.compile(r"(?<![\w#.-])(-?\d*\.?\d+)(px|rem|em|%)?(?![\w.%-])")
# A data URI runs to the end of its url() or string; inline SVG has spaces and quotes.
_DATA_URI = re.compile(r"data:[\w/+.-]+[;,][^)\"`\n]*")
_VAR_NAME = re.compile(r"--[\w-]+")
_VAR_FALLBACK = re.compile(r"var\(\s*--[\w-]+\s*,\s*(?P<fallback>[^()]+?)\s*\)")
# A CSS value from where it starts to the end of its declaration.
_CSS_VALUE = re.compile(r"[^;\"'`\n{}]*")
_JS_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.S)
_JS_LINE_COMMENT = re.compile(r"(?:^|(?<=\s))//.*$", re.M)


@dataclass(frozen=True)
class Finding:
    """A styling value outside the token scales."""

    path: str
    line: int
    category: str
    declaration: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: [{self.category}] {self.declaration}"


def _blank(text: str, start: int, end: int) -> str:
    """Return *text* with characters *start* to *end* replaced by spaces, newlines kept."""
    return text[:start] + re.sub(r"[^\n]", " ", text[start:end]) + text[end:]


def _python_code(text: str) -> str:
    """Return Python *text* with comments and docstrings blanked out."""
    lines = text.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))

    def offset(row, col):
        return offsets[row - 1] + col

    spans = []
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type == tokenize.COMMENT:
            spans.append((offset(*tok.start), offset(*tok.end)))
    for node in ast.walk(ast.parse(text)):
        body = getattr(node, "body", None)
        if not isinstance(body, list) or not body:
            continue
        first = body[0]
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
            if isinstance(first.value.value, str):
                spans.append(
                    (
                        offset(first.lineno, first.col_offset),
                        offset(first.end_lineno, first.end_col_offset),
                    )
                )
    for start, end in spans:
        text = _blank(text, start, end)
    return text


def _js_code(text: str) -> str:
    """Return JavaScript *text* with comments blanked out."""
    for pattern in (_JS_BLOCK_COMMENT, _JS_LINE_COMMENT):
        for match in reversed(list(pattern.finditer(text))):
            text = _blank(text, match.start(), match.end())
    return text


def _lengths(value: str):
    """Yield ``(number, unit)`` for each length in a CSS *value*, var() names left out."""
    for number, unit in _LENGTH.findall(_VAR_NAME.sub("", value)):
        yield float(number), unit


def _on_scale(category: str, value: str, bare: bool, px_only: bool = False) -> bool:
    """Whether every length in *value* is on *category*'s scale.

    *bare* says *value* is a single unquoted number, which MUI reads as theme
    units; with *px_only* such a number is px, as in a React ``style``.
    """
    value = value.strip()
    if category == "font-size":
        for number, unit in _lengths(value):
            # Zero hides a label while its box stays, e.g. a chip that keeps only its dot.
            if number == 0:
                continue
            if unit == "rem" and number in FONT_REM:
                continue
            if unit in ("em", "%") and number in (1, 100):
                continue
            return False
        return True
    if category == "radius":
        for number, unit in _lengths(value):
            number = abs(number)
            if unit == "%" and number == 50:
                continue
            if unit == "px" and number in RADIUS_PX:
                continue
            if not unit and number in (
                (RADIUS_PX if px_only else RADIUS_NUMBERS) if bare else {0}
            ):
                continue
            return False
        return True
    if category == "spacing":
        for number, unit in _lengths(value):
            number = abs(number)
            # Prose spaces its blocks relative to its own text.
            if unit in ("%", "em"):
                continue
            if unit == "px" and number in SPACE_PX:
                continue
            if unit == "rem" and number * 16 in SPACE_PX:
                continue
            if not unit and number in ((SPACE_PX if px_only else SPACE_NUMBERS) if bare else {0}):
                continue
            return False
        return True
    if category == "page-width":
        for number, unit in _lengths(value):
            px = number if unit in ("px", "") else number * 16 if unit == "rem" else None
            if px is not None and px >= PAGE_WIDTH_FROM and px not in PAGE_WIDTH_PX:
                return False
        return True
    raise ValueError(category)


def _bare_number(value: str) -> bool:
    return re.fullmatch(r"\s*-?\d*\.?\d+\s*", value) is not None


def scan_text(text: str, path: str) -> list[Finding]:
    """Return the findings in one source file's *text*, *path* relative to the package."""
    python = path.endswith(".py")
    code = _python_code(text) if python else _js_code(text)
    code = _DATA_URI.sub(lambda m: " " * len(m.group()), code)
    findings = []
    for lineno, line in enumerate(code.splitlines(), 1):
        px_only = not python and "style={{" in line and "sx=" not in line
        for category, pattern in _DECLARATIONS.items():
            for match in pattern.finditer(line):
                value = match.group("quoted") if match.group("vq") else match.group("bare")
                prop = match.group("prop")
                # The width condition of a media or container query.
                if category == "page-width" and line[: match.start()].rstrip().endswith("("):
                    continue
                bare = not match.group("vq") and _bare_number(value)
                if len(prop) <= 2:
                    # A shorthand key (p, mx, ...) is an sx key when its value is a
                    # string or a number of theme units; ``{"m": 60}`` is something else.
                    if not match.group("vq") and not (bare and abs(float(value)) <= 8):
                        continue
                if not match.group("vq") and value.lstrip().startswith("var("):
                    # The bare value stops at the comma; check the var() fallbacks.
                    rest = _CSS_VALUE.match(line, match.start("bare")).group().strip()
                    if any(
                        not _on_scale(category, fallback, False)
                        for fallback in _VAR_FALLBACK.findall(rest)
                    ):
                        findings.append(Finding(path, lineno, category, f"{prop}: {rest}"))
                    continue
                # A bare value with a call in it is code, e.g. ``px(3)``.
                if not value or "{" in value or (not match.group("vq") and "(" in value):
                    continue
                if not _on_scale(category, value, bare, px_only):
                    findings.append(Finding(path, lineno, category, f"{prop}: {value.strip()}"))
        if "@container" not in line:
            for match in _MEDIA.finditer(line):
                if float(match.group("value")) not in BREAKPOINT_PX:
                    findings.append(
                        Finding(path, lineno, "breakpoint", match.group().strip("() "))
                    )
        if python:
            match = _BREAKPOINT_CONSTANT.match(line)
            if match and float(match.group("value")) not in BREAKPOINT_PX:
                findings.append(
                    Finding(
                        path,
                        lineno,
                        "breakpoint",
                        f"{match.group('name')} = {match.group('value')}",
                    )
                )
            for match in _PANEL_MARGIN.finditer(line):
                numbers = re.findall(r"-?\d+(?:\.\d+)?", match.group("value"))
                if any(abs(float(n)) not in SPACE_PX for n in numbers):
                    findings.append(
                        Finding(path, lineno, "spacing", f"margin={match.group('value')}")
                    )
            for match in _PANEL_MAX_WIDTH.finditer(line):
                px = int(match.group("value"))
                if px >= PAGE_WIDTH_FROM and px not in PAGE_WIDTH_PX:
                    findings.append(Finding(path, lineno, "page-width", f"max_width={px}"))
    return findings


def source_files(root: Path = SRC) -> list[Path]:
    """The Python and JavaScript sources under *root*, compiled bundles left out."""
    files = [
        p
        for p in root.rglob("*")
        if p.suffix in (".py", ".js", ".jsx", ".css")
        and not p.name.endswith(".bundle.js")
        and p.relative_to(root).as_posix() not in _SKIP_FILES
    ]
    return sorted(files)


def scan(root: Path = SRC) -> list[Finding]:
    """Return every finding under *root*."""
    findings = []
    for file in source_files(root):
        rel = file.relative_to(root).as_posix()
        findings.extend(scan_text(file.read_text(encoding="utf-8"), rel))
    return findings


def counts(findings: list[Finding]) -> Counter:
    """Count *findings* by ``(category, path, declaration)``, the allowlist's key."""
    return Counter((f.category, f.path, f.declaration) for f in findings)


def _allowlist_text(findings: list[Finding]) -> str:
    by_category: dict[str, dict[str, Counter]] = {}
    for (category, path, declaration), n in sorted(counts(findings).items()):
        by_category.setdefault(category, {}).setdefault(path, Counter())[declaration] = n
    lines = []
    for category, files in by_category.items():
        lines.append(f"{category.upper().replace('-', '_')} = {{")
        for path, declarations in files.items():
            lines.append(f"    {path!r}: {{")
            lines.extend(
                f"        {declaration!r}: {n}," for declaration, n in declarations.items()
            )
            lines.append("    },")
        lines.append("}\n")
    return "\n".join(lines)


if __name__ == "__main__":
    from lumen.tests.flowdash.design_lint_allowlist import ALLOWED

    found = scan()
    if "--allowlist" in sys.argv:
        sys.stdout.write(_allowlist_text(found) + "\n")
    else:
        for finding in found:
            allowed = (
                ALLOWED.get(finding.category, {}).get(finding.path, {}).get(finding.declaration)
            )
            sys.stdout.write(f"{finding}{'  (allowed)' if allowed else ''}\n")
