"""
A chat's answers in Lumen's FlowDash app: "What I did" in plain words,
column labels from the catalog's descriptions, and a notice when the
agent needs a table outside the chat's data, whose action adds it. The
agent is scripted; no model is called.
"""
import json

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pytest_playwright")
pytest.importorskip("panel_flowdash.agent.step_text")

from panel.tests.util import serve_component
from playwright.sync_api import expect
from pydantic_ai.messages import (
    ModelRequest, ModelResponse, TextPart, ToolCallPart, UserPromptPart,
)
from pydantic_ai.models.function import DeltaToolCall, FunctionModel

import lumen.agent as lumen_agent

from lumen.flowdash.answers import attach_answers
from lumen.flowdash.app import build_routes
from lumen.flowdash.metadata import DESCRIPTIONS_FILE, DESCRIPTIONS_VERSION
from lumen.flowdash.project import PROJECT_FILE

pytestmark = pytest.mark.filterwarnings("ignore:reference already known")

SQL = "SELECT t_state, SUM(p_cap) AS p_cap FROM turbines GROUP BY t_state ORDER BY t_state"

QUESTIONS = {"count": "How many turbines? Show a KPI.", "capacity": "What is the capacity by state?", "readings": "Plot the readings by plant."}

SCRIPTS = {
    "count": [
        ToolCallPart("add_sql", {"source": "local", "name": "total", "sql": "SELECT COUNT(*) AS n FROM turbines"}),
        ToolCallPart("add_kpi", {"data": "total", "name": "kpi", "label": "Turbine count"}),
        TextPart("There are three turbines."),
    ],
    "capacity": [
        ToolCallPart("list_tables", {}),
        ToolCallPart("describe_table", {"table": "turbines", "columns": ["t_state", "p_cap"]}),
        ToolCallPart("add_sql", {"source": "local", "name": "capacity_by_state", "sql": SQL}),
        ToolCallPart("add_chart", {"data": "capacity_by_state", "name": "capacity_by_state_chart", "spec": {
            "mark": "bar", "encoding": {"x": {"field": "t_state", "type": "nominal"}, "y": {"field": "p_cap", "type": "quantitative"}},
        }}),
        TextPart("Texas has the most capacity."),
    ],
    "readings": [
        ToolCallPart("describe_table", {"table": "readings"}),
        TextPart("The readings are outside this chat's data."),
    ],
}


def _respond(messages, info):
    # A follow-up's prompt also names the chat's first question, so the later question wins.
    start, _, key = max(
        (i, order, key) for i, message in enumerate(messages) if isinstance(message, ModelRequest)
        for part in message.parts if isinstance(part, UserPromptPart)
        for order, (key, question) in enumerate(QUESTIONS.items()) if question in str(part.content)
    )
    script = SCRIPTS[key]
    step = sum(isinstance(message, ModelResponse) for message in messages[start:])
    return ModelResponse(parts=[script[min(step, len(script) - 1)]])


async def _stream(messages, info):
    for i, part in enumerate(_respond(messages, info).parts):
        if isinstance(part, TextPart):
            yield part.content
        else:
            yield {i: DeltaToolCall(name=part.tool_name, json_args=json.dumps(part.args))}


@pytest.fixture(autouse=True)
def stop_servers():
    yield
    from panel.io.state import state

    state.kill_all_servers()


@pytest.fixture
def scripted(monkeypatch):
    model = FunctionModel(_respond, stream_function=_stream, model_name="scripted")
    create, explore = lumen_agent.create_agent, lumen_agent.create_explore_agent
    monkeypatch.setattr(lumen_agent, "create_agent", lambda _model=None, **kw: create(model, **kw))
    monkeypatch.setattr(lumen_agent, "create_explore_agent", lambda _model=None, **kw: explore(model, **kw))


@pytest.fixture
def apps(monkeypatch):
    import lumen.flowdash.app as lumen_app

    served = []

    def attach(app):
        served.append(app)
        attach_answers(app)

    monkeypatch.setattr(lumen_app, "attach_answers", attach)
    return served


def _serve(page, tmp_path):
    (tmp_path / "turbines.csv").write_text(
        "p_name,t_state,p_year,p_cap\nAlta,CA,2010,6.0\nRoscoe,TX,2012,4.5\nBison,TX,2014,3.0\n"
    )
    (tmp_path / "readings.csv").write_text("p_name,power_kw\nAlta,120.5\nRoscoe,80.25\n")
    (tmp_path / PROJECT_FILE).write_text("uploads:\n  enabled: true\n")
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    (uploads / DESCRIPTIONS_FILE).write_text(json.dumps({
        "version": DESCRIPTIONS_VERSION,
        "sources": {"local": {"turbines": {"columns": {
            "p_cap": "Capacity (MW)",
            "t_state": "State",
        }}}},
    }))
    routes = build_routes(
        ["turbines.csv", "readings.csv"], db_path=tmp_path / "dash.db", project=tmp_path / PROJECT_FILE,
        agent_model="test",
    )
    page.set_viewport_size({"width": 1400, "height": 900})
    serve_component(page, routes, subpaths=True)


def test_a_project_chat_shows_a_kpi(page, tmp_path, monkeypatch, scripted):
    monkeypatch.chdir(tmp_path)
    _serve(page, tmp_path)
    composer = page.locator(".flowdash-home-ask textarea").first
    composer.fill(QUESTIONS["count"])
    composer.press("Enter")
    card = page.locator(".pa-answer-card").first
    expect(card.get_by_text("Turbine count", exact=True).first).to_be_visible(timeout=30000)
    expect(card.get_by_text("3", exact=True).first).to_be_visible()


def test_an_answer_says_what_it_did_and_notices_data_outside_the_chat(
    page, tmp_path, monkeypatch, scripted, apps
):
    monkeypatch.chdir(tmp_path)
    _serve(page, tmp_path)

    expect(page.locator(".flowdash-home-ask")).to_be_visible(timeout=20000)
    # Keep the chat to turbines: the source's chip lists its tables, both picked at first.
    local = page.locator(".flowdash-home-chips .flowdash-home-source").filter(has_text="local")
    local.click()
    page.locator(".flowdash-home-source-tables").get_by_text("readings", exact=True).click()
    page.keyboard.press("Escape")
    expect(local).to_contain_text("1 of 2 tables")
    composer = page.locator(".flowdash-home-ask textarea").first
    composer.fill(QUESTIONS["capacity"])
    composer.press("Enter")

    summary = page.locator(".pa-step-list-summary button").first
    expect(summary).to_contain_text("Looked at the tables", timeout=30000)
    expect(summary).to_contain_text("ran 1 query")
    summary.click()
    steps = page.locator(".pa-step-list [role='list']").first
    for text in ("Looked at the tables", "Read 2 columns of turbines", "Ran a query", "Drew a bar chart"):
        expect(steps.get_by_text(text, exact=True)).to_be_visible()
    expect(steps.get_by_text("capacity_by_state: 2 rows × 2 columns")).to_be_visible()
    expect(page.get_by_role("button", name="SQL on the card").first).to_be_visible()

    card = page.locator(".pa-answer-card").first
    expect(card.locator(".pa-answer-card-tabs").get_by_role("button", name="SQL")).to_be_visible()
    (app,) = apps
    labels = app.editor.column_labels
    assert (labels("p_cap"), labels("t_state"), labels("p_year")) == ("Capacity (MW)", "State", None)

    follow_up = page.locator(".flowdash-explore textarea").first
    follow_up.fill(QUESTIONS["readings"])
    follow_up.press("Enter")
    notice = page.locator(".pa-notice.info")
    expect(notice.get_by_text("Needs local › readings, outside this chat")).to_be_visible(timeout=30000)
    expect(notice.get_by_role("button", name="Add readings to this chat")).to_be_visible()
    expect(notice.get_by_role("button", name="Ask in a new chat")).to_be_visible()

    notice.get_by_role("button", name="Add readings to this chat").click()
    expect(page.locator(".fd-chat-scope").first).to_contain_text("readings")
    follow_up.fill(QUESTIONS["readings"])
    follow_up.press("Enter")
    expect(page.get_by_text("The readings are outside this chat's data.")).to_have_count(2, timeout=30000)
    expect(page.locator(".pa-notice")).to_have_count(1)
