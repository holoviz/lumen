"""Values in lumen/flowdash outside FlowDash's design token scales that stay on purpose.

``test_design_tokens_lint.py`` allows these and nothing else. Entries are
keyed by category, file (relative to ``lumen/flowdash``) and declaration,
with how many times that declaration appears in the file; the test fails when
a file has more than its count (a new value off the scale) or fewer (the entry
is stale: lower or remove it). ``python -m lumen.tests.flowdash._design_lint``
lists each finding with its line.

Each entry needs its reason in a comment: a value mirrored from another
package, or an offset tied to another component's size. Never add one for new
code: use the scales (spacing 0, 2, 4, 8, 12, 16, 24, 32 and 48 px, the
``--fd-radius-*`` radii, the type scale's rem sizes, ``panel_flowdash.ui``'s
``BREAKPOINTS``, ``WIDTH`` and ``page_column``).
"""

# Font sizes in px, or in rem off the type scale.
FONT_SIZE: dict[str, dict[str, int]] = {}

# Page and column widths other than WIDTH's reading (960) and wide (1280).
PAGE_WIDTH: dict[str, dict[str, int]] = {}

# Radii other than 4, 8 and 12 px (--fd-radius-sm, md and lg), full, or 50 %.
RADIUS: dict[str, dict[str, int]] = {}

# Spacing off the scale, in CSS, sx and Panel margins.
SPACING: dict[str, dict[str, int]] = {}

# Viewport breakpoints off BREAKPOINTS.
BREAKPOINT: dict[str, dict[str, int]] = {}

ALLOWED = {
    "breakpoint": BREAKPOINT,
    "font-size": FONT_SIZE,
    "page-width": PAGE_WIDTH,
    "radius": RADIUS,
    "spacing": SPACING,
}
