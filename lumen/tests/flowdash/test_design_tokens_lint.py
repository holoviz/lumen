"""
Every font size, radius, spacing value, breakpoint and page width in
lumen/flowdash is on FlowDash's design token scales, apart from the
exceptions in ``design_lint_allowlist.py``.
"""
from collections import Counter

import pytest

from ._design_lint import counts, scan, scan_text
from .design_lint_allowlist import ALLOWED


def _allowed() -> Counter:
    return Counter({
        (category, path, declaration): n
        for category, files in ALLOWED.items()
        for path, declarations in files.items()
        for declaration, n in declarations.items()
    })


@pytest.fixture(scope="module")
def findings():
    return scan()


def test_no_new_values_off_the_token_scales(findings):
    found, allowed = counts(findings), _allowed()
    new = {key for key, n in found.items() if n > allowed[key]}
    lines = [
        f"  {finding}" + ("" if allowed[key] == 0 else f" (allowed {allowed[key]}, found {found[key]})")
        for finding in findings
        if (key := (finding.category, finding.path, finding.declaration)) in new
    ]
    assert not lines, (
        "Styling values off FlowDash's design token scales; use spacing of 0, 2, 4, 8, 12, 16, 24, "
        "32 or 48 px, var(--fd-radius-sm|md|lg), the type scale's rem sizes, and panel_flowdash.ui's "
        "BREAKPOINTS, WIDTH and page_column:\n" + "\n".join(lines)
    )


def test_the_allowlist_has_no_stale_entries(findings):
    found, allowed = counts(findings), _allowed()
    stale = [
        f"  {category}: {path}: {declaration!r}: allowed {n}, found {found[key]}"
        for key, n in sorted(allowed.items())
        for category, path, declaration in [key]
        if found[key] < n
    ]
    assert not stale, (
        "Lower or remove these entries in design_lint_allowlist.py, the values are gone:\n" + "\n".join(stale)
    )


def test_the_scan_covers_lumens_flowdash_package(findings):
    from ._design_lint import SRC, source_files

    names = {path.relative_to(SRC).as_posix() for path in source_files()}
    assert {"catalog_admin.py", "data_section.py", "metric_page.py", "metrics_admin.py", "add_data.py"} <= names


def _found(text, path="example.py"):
    return [(f.category, f.declaration) for f in scan_text(text, path)]


@pytest.mark.parametrize("text", [
    'CSS = ".k { font-size: 0.8125rem; padding: 8px 12px; gap: 4px; border-radius: 8px; }"',
    'CSS = ".k { border-radius: var(--fd-radius-sm, 4px); padding: var(--fd-space-3, 8px); }"',
    'CSS = ".k { border-radius: 50%; margin: 0 auto; }"',
    'sx = {"p": 2, "mt": 0.5, "borderRadius": 2, "fontSize": "0.75rem"}',
    'styles = {"padding": "16px 24px 12px 24px", "gap": "12px"}',
    "pn.ui.Row(margin=(4, 0, 0, 24))",
    "pn.ui.Row(margin=0)",
    'CSS = "@media (max-width: 899.95px) { .k { display: none; } }"',
    'styles = {"max-width": "1280px"}',
    "x = 3  # padding: 7px",
    '"""Padding of 7px; margin=(6, 0) is off the scale."""',
])
def test_values_on_the_scales_and_outside_code_pass(text):
    assert _found(text) == []


@pytest.mark.parametrize("text, finding", [
    ('CSS = ".k { font-size: 13px; }"', ("font-size", "font-size: 13px")),
    ('CSS = ".k { font-size: 0.9375rem; }"', ("font-size", "font-size: 0.9375rem")),
    ('CSS = ".k { padding: 6px 10px; }"', ("spacing", "padding: 6px 10px")),
    ('sx = {"pl": "21px"}', ("spacing", "pl: 21px")),
    ('sx = {"py": 0.75}', ("spacing", "py: 0.75")),
    ("pn.ui.Row(margin=(5, 2))", ("spacing", "margin=(5, 2)")),
    ('CSS = ".k { border-radius: 6px; }"', ("radius", "border-radius: 6px")),
    ('CSS = "@media (max-width: 1180px) { }"', ("breakpoint", "max-width: 1180px")),
    ('styles = {"max-width": "760px"}', ("page-width", "max-width: 760px")),
])
def test_values_off_the_scales_are_found(text, finding):
    assert _found(text) == [finding]


def test_the_lint_checks_against_flowdashs_own_scales():
    import panel_flowdash.ui

    from . import _design_lint
    if "SPACE" not in getattr(panel_flowdash.ui, "__all__", ()):
        pytest.skip("this panel-flowdash keeps its scales private")
    for name in ("SPACE", "MUI_SPACING_UNIT", "RADIUS"):
        assert getattr(_design_lint, name) is getattr(panel_flowdash.ui, name)
    assert _design_lint.FONT_REM == {
        float(step.size.removesuffix("rem")) for step in panel_flowdash.ui.TYPE.values()
    }
