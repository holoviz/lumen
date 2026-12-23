"""Helpers shared by the FlowDash node tests."""

import asyncio
import inspect
import re
import time

from lumen.sources.base import BaseSQLSource

# A source's schema reads each column's distinct values up to one past its enum cap.
_SCHEMA_DISTINCT = re.compile(
    rf'SELECT DISTINCT "[^"]+" FROM \(.*\) AS subquery LIMIT {BaseSQLSource.max_enum_values + 1}'
)

# Raw HTML, a MathJax block with a styling command, and a code span.
MARKUP = "<img src=x onerror=alert(1)> $$\\style{color:red}{x}$$ `tick`"
# The same for a file name, which cannot hold a backslash: one is a path separator.
FILENAME_MARKUP = "<img src=x onerror=alert(1)> $$x^2$$ `tick`"


async def settle(seconds=0.5):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        await asyncio.sleep(0.01)


async def wait_for(predicate, timeout=15, message=None):
    """Run the event loop until ``predicate()`` returns something truthy, and return it."""
    deadline = time.monotonic() + timeout
    while not (result := predicate()):
        if time.monotonic() >= deadline:
            if message is None:
                try:
                    message = inspect.getsource(predicate).strip()
                except (OSError, TypeError):
                    message = repr(predicate)
            raise AssertionError(f"Still falsy after {timeout} seconds: {message}")
        await asyncio.sleep(0.01)
    return result


def read_output(ops, name, port):
    """
    The output ``port`` of the node ``name``, in the form ``port`` names: a
    SQL node's ``data`` is its result as a DataFrame, ``value`` as a number.
    """
    editor = ops.editor
    instance_id = ops.instance_id(name)
    item = next(i for i in editor._tile_items if i["instance_id"] == instance_id)
    spec = editor.component_specs[item["component_id"]]
    value = getattr(editor.graph.get_state(instance_id), spec.resolve_name(port))
    return spec.read_output(port, value, editor.node_component(instance_id))


def markdown_html(viewable) -> str:
    """
    The HTML the Markdown panes in ``viewable`` (Markdown, Typography and Alert)
    make of their text, rendered with Panel's own Markdown parser, raw HTML on.
    """
    import panel as pn

    md = pn.ui.Markdown._get_parser("markdown-it", ())
    panes = (pn.ui.Markdown, pn.ui.Typography, pn.ui.Alert)
    return "\n".join(
        md.render(o.object) for o in viewable.select() if isinstance(o, panes) and isinstance(o.object, str)
    )


def assert_shown_as_text(html: str):
    """``MARKUP`` in ``html`` is shown as typed: no tag, no math and no code span of its own."""
    assert "&lt;img src=x onerror=alert(1)&gt;" in html
    assert "<img" not in html and "<code>tick</code>" not in html
    outside_code = re.sub(r"<code>.*?</code>", "", html, flags=re.S)
    assert "$$" not in outside_code and "\\style" not in outside_code


def assert_math_off(pane):
    """``pane`` keeps MathJax off in the browser, not only in Panel's own parser."""
    assert pane.disable_math is True
    assert pane._rename.get("disable_math") == "disable_math"


def data_queries(executed):
    """The statements that fetched rows, leaving out the schema and stats queries a pipeline makes once."""
    return [
        q for q in executed
        if "__count" not in q and not (q.endswith(" LIMIT 1") and "subquery" not in q)
        and not _SCHEMA_DISTINCT.fullmatch(q)
    ]
