"""Lumen's Ask runs count against the spend limits of the project file's ``ai:`` models."""

import getpass

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pydantic_ai")

from panel_flowdash.ai import ledger_for
from panel_flowdash.auth import Identity
from panel_flowdash.project import PROJECT_FILE
from pydantic_ai.models.function import FunctionModel

import lumen.agent as lumen_agent

from lumen.flowdash.app import build_routes

ME = getpass.getuser()
COST = 0.25
MODEL = "openai:gpt-6-luna"


class Scripted:
    """A model that answers every request with the same text and counts the calls."""

    def __init__(self):
        self.calls = 0
        self.model = FunctionModel(stream_function=self._stream, model_name="scripted")

    async def _stream(self, messages, info):
        self.calls += 1
        yield "There are 3 rows."


@pytest.fixture
def scripted(monkeypatch):
    for name in ("FLOWDASH_AGENT_MODEL", "FLOWDASH_AGENT_MODELS", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("FLOWDASH_AI_TEST_OPENAI_KEY", "sk-from-the-project")
    monkeypatch.setattr("panel_flowdash.app.resolve_identity", lambda _config: Identity(user=ME))
    # FunctionModel reports no price, so every request costs COST.
    monkeypatch.setattr("panel_flowdash.model_node.response_cost", lambda _response: COST)
    model = Scripted()
    create, explore = lumen_agent.create_agent, lumen_agent.create_explore_agent
    monkeypatch.setattr(lumen_agent, "create_agent", lambda _model=None, **kw: create(model.model, **kw))
    monkeypatch.setattr(
        lumen_agent, "create_explore_agent", lambda _model=None, **kw: explore(model.model, **kw)
    )
    return model


def _app(tmp_path, monkeypatch, limit):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sales.csv").write_text("category,amount\nA,10\nB,20\nA,5\n")
    project = tmp_path / PROJECT_FILE
    project.write_text(
        f"general:\n  admins: [{ME}]\n"
        "ai:\n  providers:\n    openai:\n      api_key: ${FLOWDASH_AI_TEST_OPENAI_KEY}\n"
        f"  models:\n    - id: {MODEL}\n      {limit}\n"
    )
    app = build_routes(["sales.csv"], db_path=tmp_path / "dash.db", project=project)["/"]()
    return app


def _notice(app):
    """The text of the one notice above the Explore composer."""
    (item,) = app.agent_session.surface_notices("explore").stack.items
    return f"{item['title']} {item.get('text', '')}"


async def test_an_ask_is_recorded_against_its_model_and_the_person(tmp_path, monkeypatch, scripted):
    app = _app(tmp_path, monkeypatch, "monthly_limit: 1")

    await app.editor.explore_feed.chat.submit("How many rows?")

    assert scripted.calls == 1
    ledger = ledger_for(tmp_path)
    assert ledger.month(MODEL) == (COST, 1)
    assert ledger.person_spent(MODEL, ME) == COST


async def test_an_ask_is_refused_at_the_models_monthly_limit(tmp_path, monkeypatch, scripted):
    app = _app(tmp_path, monkeypatch, "monthly_limit: 1")
    ledger_for(tmp_path).add(MODEL, 1.0, user="someone-else")

    assert await app.agent_session.explore_runner.run("How many rows?") is None

    assert scripted.calls == 0
    assert "reached its monthly limit of $1.00" in _notice(app)
    assert ledger_for(tmp_path).month(MODEL) == (1.0, 1)


async def test_an_ask_is_refused_at_the_persons_monthly_limit(tmp_path, monkeypatch, scripted):
    app = _app(tmp_path, monkeypatch, "person_limit: 1")
    ledger_for(tmp_path).add(MODEL, 1.0, user=ME)

    assert await app.agent_session.explore_runner.run("How many rows?") is None

    assert scripted.calls == 0
    assert "reached your monthly limit of $1.00" in _notice(app)
