import pytest
import yaml

pytest.importorskip("pydantic_evals")
pytest.importorskip("lumen.ai")

from lumen.agent.headless import TurnResult
from lumen.agent.sessions import (
    Session, SessionTurn, dump_session, load_session, save_session,
    session_case,
)

TABLES = {"sales": "SELECT * FROM (VALUES (3), (5)) AS t(amount)"}


def test_saved_turns_include_edits_but_not_model_messages(tmp_path):
    path = tmp_path / "sales.yaml"
    graph = "title: Café\nitems: []\n"
    turns = [
        TurnResult("Total?", "Eight", graph, ["total"]),
        TurnResult("Café: chart it", None, graph, ["chart"], changed=["total"]),
    ]
    save_session(path, turns, "orders")

    saved = load_session(path)
    assert saved == Session("orders", [
        SessionTurn("Total?", ["total"], graph),
        SessionTurn("Café: chart it", ["chart", "total"], graph),
    ])
    assert yaml.safe_load(dump_session(saved)) == {
        "lumen_session": 1,
        "fixture": "orders",
        "turns": [
            {"question": turn.question, "nodes": turn.nodes, "dashboard": graph} for turn in saved.turns
        ],
    }


@pytest.mark.parametrize("data", [None, [], {}, {"lumen_session": 2, "turns": []}])
def test_load_rejects_non_session_and_unknown_version(tmp_path, data):
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match=r"bad\.yaml is not a version 1 Lumen session"):
        load_session(path)


def test_case_replays_the_changed_query_not_the_recorded_answer(tmp_path, session, source):
    path = tmp_path / "revised.yaml"
    session.add_sql("total", "SELECT SUM(amount) AS n FROM sales")
    first = TurnResult("Total?", "999", session.graph(), ["total"])
    session.ops.set_config("total", {"sql": "SELECT MAX(amount) AS n FROM sales"})
    second = TurnResult("Largest?", "999", session.graph(), [], changed=["total"])
    save_session(path, [first, second], "orders")

    case = session_case(path, lambda inputs: source, columns=True)
    assert case.name == "session_revised"
    assert case.inputs.fixture == "orders"
    assert case.inputs.prompts == ["Total?", "Largest?"]
    assert case.metadata.turn_tables == ["sales", "sales"]
    assert case.metadata.turn_rows == [[[8]], [[5]]]
    assert case.metadata.columns == ["n"]
    assert case.metadata.rows == [[5]]
