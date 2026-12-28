"""Checks that a dialog in the browser follows FlowDash's dialog conventions, shared by the UI tests."""
import re

from playwright.sync_api import expect

# Material UI's default error.main.
ERROR_COLOR = "rgb(211, 47, 47)"


# The primary action sits this close to the dialog's bottom and right edges: Material UI's
# action padding plus the button margin make_dialog gives the footer's buttons.
_FOOTER_INSET = 32


def _box(locator):
    box = locator.bounding_box()
    assert box is not None
    return box


def assert_close_at_top_right(shown):
    """Check the dialog ``shown`` has its close button at the top right, and return the button's box."""
    paper = _box(shown)
    close = _box(shown.get_by_role("button", name="close"))
    assert close["x"] + close["width"] >= paper["x"] + paper["width"] - _FOOTER_INSET
    assert close["y"] - paper["y"] <= _FOOTER_INSET
    return close


def assert_footer(shown, primary, cancel="Cancel", destructive=False, extra=None):
    """
    Check the footer of the dialog ``shown``: ``extra`` on the left, ``cancel`` as text, then
    ``primary`` contained (red if ``destructive``) at the bottom right, under the close button.
    """
    paper = _box(shown)
    close = assert_close_at_top_right(shown)
    cancel_button = shown.get_by_role("button", name=cancel, exact=True)
    expect(cancel_button).to_have_class(re.compile(r"\bMuiButton-text\b"))
    right = cancel_box = _box(cancel_button)
    if primary is not None:
        primary_button = shown.get_by_role("button", name=primary, exact=True)
        expect(primary_button).to_have_class(re.compile(r"\bMuiButton-contained\b"))
        if destructive:
            assert primary_button.evaluate("(el) => getComputedStyle(el).backgroundColor") == ERROR_COLOR
        right = _box(primary_button)
        assert cancel_box["x"] + cancel_box["width"] <= right["x"] + 1
        assert abs((cancel_box["y"] + cancel_box["height"] / 2) - (right["y"] + right["height"] / 2)) <= 1
    assert 0 <= paper["x"] + paper["width"] - (right["x"] + right["width"]) <= _FOOTER_INSET
    assert 0 <= paper["y"] + paper["height"] - (right["y"] + right["height"]) <= _FOOTER_INSET
    assert right["y"] > close["y"] + close["height"]
    if extra is not None:
        left = _box(shown.get_by_role("button", name=extra, exact=True))
        assert left["x"] + left["width"] < cancel_box["x"]
        assert 0 <= left["x"] - paper["x"] <= _FOOTER_INSET
        assert abs((left["y"] + left["height"] / 2) - (right["y"] + right["height"] / 2)) <= 1
