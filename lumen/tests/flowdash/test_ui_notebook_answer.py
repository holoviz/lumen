import re

import panel as pn
import pytest

pytest.importorskip("pytest_playwright")

from playwright.sync_api import expect
from pydantic_ai.messages import TextPart

from lumen.sources.duckdb import DuckDBSource
from lumen.tests.ai._scripted import DESCRIBE, TABLES, Scripted
from lumen.tests.flowdash._ui import serve_component


@pytest.fixture(autouse=True)
def server_cleanup():
    yield
    pn.state.reset()


def test_open_steps_shows_the_tools_that_ran(page):
    source = DuckDBSource(uri=":memory:", tables=TABLES)
    model = Scripted(DESCRIBE, [TextPart("Three orders.")])
    answer = source.ask("How many orders?", llm=model.model)
    messages, _ = serve_component(page, answer.__panel__())
    expect(page.get_by_text("Three orders.")).to_be_visible()
    expect(page.get_by_text("describe_table")).not_to_be_visible()
    expect(page.get_by_role("heading", name="Steps")).to_be_visible()
    page.get_by_role("button", name="show more").click()
    step = page.get_by_role("listitem").filter(has_text="describe_table")
    expect(step).to_be_visible()
    expect(step).to_have_text(re.compile(r"describe_table · success · \d+\.\d{2} s"))
    assert not [m.text for m in messages if m.type == "error" and "favicon" not in m.text]


def test_answer_card_and_selection_show_markup_and_math_as_typed(page):
    import pandas as pd

    from lumen.notebook.answer import Answer
    from lumen.notebook.selection import ask_box

    answer = Answer(question="q", value="**Bold** <b>example</b> $$x^2$$", status="success")
    owner = Answer(question="r", status="success")
    box = ask_box(owner, ask=None)
    owner.selection = pd.DataFrame({"name": ["<i>row</i> $$y^2$$"]})
    # Typesets its math, so MathJax is loaded on the page
    control = pn.ui.Markdown("$$z^2$$")
    serve_component(page, pn.ui.Column(answer.__panel__(), box, control))

    expect(page.locator("mjx-container")).to_have_count(1)
    expect(page.get_by_text("<b>example</b> $$x^2$$")).to_be_visible()
    expect(page.locator("strong", has_text="Bold")).to_be_visible()
    expect(page.get_by_text("name: <i>row</i> $$y^2$$")).to_be_visible()
    expect(page.locator("b", has_text="example")).to_have_count(0)
    expect(page.locator("i", has_text="row")).to_have_count(0)
