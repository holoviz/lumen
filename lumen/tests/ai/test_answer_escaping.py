"""LLM and data text in notebook answer cards shows as typed: no raw HTML, no math, no fence breakout."""
import html
import re

from unittest.mock import patch

import pandas as pd
import pytest

from panel.config import panel_extension

from lumen.ai._text import code_block
from lumen.ai.answer import (
    Answer, Answers, _image_width, chat,
)
from lumen.ai.selection import Selected, ask_box
from lumen.sources.data import read

IMG = '<img src=x onerror="alert(1)">'
MATH = r"$$\href{javascript:alert(1)}{x}$$"


def rendered(pane) -> str:
    """The HTML a Markdown pane sends to the browser."""
    return html.unescape(pane._transform_object(pane.object)["object"])


def no_math(pane) -> bool:
    return pane.disable_math and pane._rename.get("disable_math") == "disable_math"


def test_answer_text_shows_raw_html_and_math_as_typed():
    answer = Answer(question="q", value=f"**Bold** {IMG} {MATH}", status="success")
    (text,) = answer.__panel__()
    out = rendered(text)
    assert "<strong>Bold</strong>" in out
    assert "<img" not in out
    assert no_math(text)


def test_an_error_answer_escapes_the_error_and_its_sql():
    sql = f"SELECT 1\n```\n{IMG}\n```"
    answer = Answer(question="q", value="Failed", error=f"{IMG} {MATH}", sql=sql, status="error")
    alert, card = answer.__panel__()
    assert "<img" not in alert.object and "$$" not in alert.object
    code = card[0]
    assert code.object.startswith("````sql\n")
    assert "<img" not in rendered(code)
    assert no_math(code)


def test_sql_and_spec_blocks_take_a_fence_longer_than_any_backtick_run():
    assert code_block("SELECT 1", "sql") == "```sql\nSELECT 1\n```"
    assert code_block("a ```` b", "sql").startswith("`````sql\n")
    answer = Answer(question="q", value="v", sql=f"SELECT 1\n```\n{IMG}", status="success")
    markdown = answer._static_bundle(None)["text/markdown"]
    assert "\n````sql\nSELECT 1\n```\n" in markdown and markdown.endswith("\n````")
    sql_card = answer.__panel__()[1]
    assert "<img" not in rendered(sql_card[0])


def test_steps_and_selection_text_are_escaped():
    answer = Answer(question="q", value="v", status="success")
    with patch.object(Answer, "_steps_text", f"1. **{IMG}** {MATH}"):
        steps = answer.__panel__()[-1][0]
    assert "<img" not in rendered(steps) and no_math(steps)

    owner = Selected()
    box = ask_box(owner, ask=None)
    owner.selection = pd.DataFrame({"name": [f"{IMG} {MATH}"]})
    selected = box[0]
    assert box.visible and no_math(selected)
    assert "<img" not in rendered(selected) and "$$" not in selected.object


@pytest.mark.parametrize("width, attribute", [
    (600, ' width="600"'), (412.5, ' width="412.5"'),
    ('1" onload="alert(1)', ""), ("600", ""), (True, ""), (float("nan"), ""), (-1, ""), (None, ""),
])
def test_static_chart_image_takes_only_a_numeric_width(width, attribute):
    assert _image_width(width) == attribute
    chart = {"application/vnd.vegalite.v5+json": {"width": width}, "image/png": "AAAA"}
    card = Answer(question="q", status="success")._static_bundle(chart)["text/html"]
    assert re.search(r"<img [^>]*>", card).group(0) == f'<img src="data:image/png;base64,AAAA"{attribute} style="max-width: 100%">'


def test_static_html_is_kept_from_jupyter_mathjax():
    answer = Answer(question=MATH, value=f"{IMG} {MATH}", status="success")
    card = answer._static_bundle(None)["text/html"]
    assert card.startswith('<div class="tex2jax_ignore mathjax_ignore">')
    assert "<img" not in card
    assert Answers([answer])._html().startswith('<div class="tex2jax_ignore mathjax_ignore">')


def test_kernel_fallback_sends_the_text_as_inert_html():
    pytest.importorskip("IPython")
    answer = Answer(question="q", value=f"**B** {IMG}", status="success")
    with (
        patch("lumen.ai.answer._in_kernel", return_value=True),
        patch.object(panel_extension, "_loaded_extensions", ["vega", "codeeditor"]),
        patch.object(type(answer.__panel__()), "_repr_mimebundle_", side_effect=ImportError("jupyter_bokeh")),
        patch("IPython.display.display") as display,
    ):
        answer._repr_mimebundle_()
    (text,), = (c.args for c in display.call_args_list)
    assert text["text/html"].startswith('<div class="tex2jax_ignore mathjax_ignore">')
    assert "<strong>B</strong>" in text["text/html"] and "<img" not in text["text/html"]


MARKUP = "**Bold** <b>example</b> $$x$$ \\(y\\)"


def inert(markup: str) -> bool:
    """Whether notebook HTML or Markdown shows ``MARKUP``'s raw HTML and math as typed."""
    return (
        markup.startswith('<div class="tex2jax_ignore mathjax_ignore">')
        and "<strong>Bold</strong>" in markup
        and "&lt;b&gt;example&lt;/b&gt;" in markup and "<b>" not in markup
        and "$" not in markup and "\\" not in markup
        and "\n\n" not in markup
    )


def shown(pane) -> str:
    """The text a Markdown pane shows in the browser."""
    markup = re.sub(r'<a class="header-anchor".*?</a>', "", rendered(pane))
    return html.unescape(re.sub(r"<[^>]+>", "", markup)).strip()


def test_every_notebook_mime_alternative_of_the_text_is_inert():
    pytest.importorskip("IPython")
    answer = Answer(question="q", value=MARKUP, error=f"{IMG} {MATH}", sql="SELECT '$$'", status="error")
    bundle = answer._static_bundle(None)
    prose, sql = bundle["text/markdown"].split("\n\n", 1)
    assert inert(prose) and "<img" not in prose
    # The SQL keeps its own fence and is shown as code
    assert sql == "```sql\nSELECT '$$'\n```"
    assert inert(bundle["text/html"]) and "<img" not in bundle["text/html"]

    answer = Answer(question="q", value=MARKUP, status="success")
    with (
        patch("lumen.ai.answer._in_kernel", return_value=True),
        patch.object(panel_extension, "_loaded_extensions", ["vega", "codeeditor"]),
        patch.object(type(answer.__panel__()), "_repr_mimebundle_", side_effect=ImportError("jupyter_bokeh")),
        patch("IPython.display.display") as display,
    ):
        answer._repr_mimebundle_()
    (text,), = (c.args for c in display.call_args_list)
    assert inert(text["text/html"]) and inert(text["text/markdown"])
    assert text["text/plain"] == MARKUP


def test_exported_notebook_cells_are_inert():
    import nbformat
    conversation = chat(read({"t": pd.DataFrame({"a": [1]})}))
    conversation.answers = [
        Answer(question=f"{IMG} $5", value=MARKUP, status="success"),
        Answer(question="Why?", value=MARKUP, error=MATH, status="error"),
    ]
    notebook = nbformat.reads(conversation.to_notebook(), as_version=4)
    cells = [cell.source for cell in notebook.cells if cell.cell_type == "markdown"]
    for cell in cells:
        heading, prose = cell.split("\n\n", 1)
        assert inert(prose) and "<img" not in cell and "$" not in heading

    report = nbformat.reads(conversation.to_report("Chat").to_notebook(), as_version=4)
    sources = "\n".join(cell.source for cell in report.cells if cell.cell_type == "markdown")
    assert sources.count("<strong>Bold</strong>") == 2
    assert "<b>" not in sources and "<img" not in sources and "$" not in sources


@pytest.mark.parametrize("question", ["Price $5 or $$6$$?", r"Files in C:\data\new?", "Why <b>this</b>?", "Total value?"])
def test_report_headings_show_the_question_as_typed(question):
    conversation = chat(read({"t": pd.DataFrame({"a": [1]})}))
    conversation.answers = [Answer(question=question, value="Costs $5 at C:\\data", status="success")]
    heading, prose = conversation.to_report("Chat").views[:2]
    assert shown(heading) == question
    assert shown(prose) == "Costs $5 at C:\\data"
    assert no_math(heading) and no_math(prose)


@pytest.mark.parametrize("question", ["Price $5 or $$6$$?", r"Files in C:\data\new?", "Why <b>this</b>?", "Total value?"])
def test_word_report_headings_are_the_question_as_typed(question):
    docx = pytest.importorskip("docx")
    import io
    conversation = chat(read({"t": pd.DataFrame({"a": [1]})}))
    conversation.answers = [Answer(question=question, value="Costs $5 at C:\\data", status="success")]
    document = docx.Document(io.BytesIO(conversation.to_report("Chat").to_docx()))
    headings = [p.text for p in document.paragraphs if p.style.name == "Heading 2"]
    assert headings == [question]


def test_word_report_keeps_the_last_question_when_the_answer_is_a_table():
    docx = pytest.importorskip("docx")
    import io

    from lumen.pipeline import Pipeline
    from lumen.views import Table
    source = read({"t": pd.DataFrame({"a": [1]})})
    questions = ["Price $5?", "List rows under $5?"]
    conversation = chat(source)
    conversation.answers = [
        Answer(question=questions[0], value="Costs $5", status="success"),
        Answer(
            question=questions[1], value="", status="success",
            view=Table(pipeline=Pipeline(source=source, table="t")),
        ),
    ]
    document = docx.Document(io.BytesIO(conversation.to_report("Chat").to_docx()))
    headings = [p.text for p in document.paragraphs if p.style.name == "Heading 2"]
    assert headings == questions
