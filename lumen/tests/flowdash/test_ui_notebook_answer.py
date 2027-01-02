import re

import panel as pn
import pytest

pytest.importorskip("pytest_playwright")

from panel.tests.util import serve_component, wait_until
from playwright.sync_api import expect
from pydantic_ai.messages import TextPart, ToolCallPart

from lumen import read
from lumen.sources.duckdb import DuckDBSource
from lumen.tests.notebook._scripted import DESCRIBE, TABLES, Scripted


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


def test_grid_answer_steps_through_time(page):
    import numpy as np
    import pandas as pd
    import xarray as xr

    lon, lat = np.arange(200, 301, 5), np.arange(60, 9, -5)
    time = pd.date_range("2014-01-01", periods=3)
    air = 300 - lat[:, None] + 8 * np.cos(lon / 10) + np.arange(3)[:, None, None] * 5
    grid = xr.Dataset({"air": (("time", "lat", "lon"), air)}, coords={"time": time, "lat": lat, "lon": lon})
    model = Scripted(
        [ToolCallPart("describe_table", {"table": "air"})],
        [ToolCallPart("add_sql", {"source": "data", "name": "temperatures", "sql": "SELECT * FROM air"})],
        [TextPart("Air temperature (K) for January 1 to 3, 2014.")],
    )
    answer = read(grid).ask("Map the air temperature over time", llm=model.model)
    messages, _ = serve_component(page, answer.__panel__())
    expect(page.get_by_text("Air temperature (K)", exact=False).first).to_be_visible()
    slider = page.get_by_role("slider")
    expect(slider).to_be_visible()
    canvas = page.locator("canvas").first
    expect(canvas).to_be_visible()
    first = canvas.screenshot()
    slider.press("End")
    expect(page.get_by_text("2014-01-03", exact=False).first).to_be_visible()
    wait_until(lambda: canvas.screenshot() != first, page=page)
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
