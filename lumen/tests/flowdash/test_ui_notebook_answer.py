import re

import panel as pn
import pytest

pytest.importorskip("pytest_playwright")

from panel.tests.util import serve_component
from playwright.sync_api import expect
from pydantic_ai.messages import TextPart

from lumen.sources.duckdb import DuckDBSource
from lumen.tests.ai.test_agent_backend import DESCRIBE, TABLES, Scripted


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
