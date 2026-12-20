"""Helpers shared by the FlowDash node tests."""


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


# Raw HTML, a MathJax block with a styling command, and a code span.
MARKUP = "<img src=x onerror=alert(1)> $$\\style{color:red}{x}$$ `tick`"


def markdown_html(viewable) -> str:
    """
    The HTML the Markdown panes in ``viewable`` (Markdown, Typography and Alert)
    make of their text, rendered as Panel renders it, with raw HTML on.
    """
    import panel as pn

    from markdown_it import MarkdownIt

    md = MarkdownIt("commonmark", {"html": True})
    panes = (pn.pane.Markdown, pn.ui.Typography, pn.ui.Alert)
    return "\n".join(
        md.render(o.object) for o in viewable.select() if isinstance(o, panes) and isinstance(o.object, str)
    )


def assert_shown_as_text(html: str):
    """``MARKUP`` in ``html`` is shown as typed: no tag, no math and no code span of its own."""
    import re

    assert "&lt;img src=x onerror=alert(1)&gt;" in html
    assert "<img" not in html and "<code>tick</code>" not in html
    outside_code = re.sub(r"<code>.*?</code>", "", html, flags=re.S)
    assert "$$" not in outside_code and "\\style" not in outside_code
