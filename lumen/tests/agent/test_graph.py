import pytest

pytest.importorskip("duckdb")

import yaml

from panel_flowdash.agent import DashboardOps
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from lumen.agent import AgentSession, _graph, data
from lumen.flowdash import SQL_ID, VIEW_ID
from lumen.sources.duckdb import DuckDBSource

from ._helpers import BAR, BY_REGION, TABLES


@pytest.fixture
def session():
    session = AgentSession(
        DuckDBSource(uri=":memory:", tables=TABLES), FunctionModel(lambda m, i: ModelResponse([TextPart("")]))
    )
    ops = session.ops
    for i in range(3):
        ops.add_node(SQL_ID, {"sql": BY_REGION}, name=f"totals_{i}")
        ops.connect(f"{session.source_node}.source", f"totals_{i}.source")
        ops.add_node(VIEW_ID, {"spec": BAR}, name=f"chart_{i}")
        ops.connect(f"totals_{i}.result", f"chart_{i}.data")
    ops.add_node(VIEW_ID, {"spec": BAR}, name="unwired")
    yield session
    session.close()


def _wiring(ops, source):
    names = _graph.nodes(ops)
    return {
        "nodes": names,
        "sql": _graph.nodes(ops, SQL_ID),
        "components": {name: _graph.component_of(ops, name) for name in names},
        "inputs": {name: _graph.inputs_of(ops, name) for name in names},
        "upstream": {name: _graph.upstream(ops, name) for name in names},
        "status": {name: _graph.input_status(ops, name) for name in names},
        "feeding": {name: _graph.feeding_all(ops, f"{name}.data") for name in names},
        "reading": {name: _graph.reading(ops, f"{name}.result") for name in names},
        "source": _graph.reading(ops, f"{source}.source"),
    }


def test_the_wiring_read_once_matches_the_dashboard_yaml(session):
    ops = session.ops
    doc = yaml.safe_load(ops.get_dashboard())
    separate = _wiring(ops, session.source_node)
    with _graph.one_read(ops):
        once = _wiring(ops, session.source_node)
    assert once == separate
    assert once["nodes"] == list(doc["nodes"])
    assert once["components"] == {name: node["component"] for name, node in doc["nodes"].items()}
    assert once["upstream"]["chart_1"] == "totals_1" and once["upstream"]["unwired"] is None
    assert once["status"]["unwired"] == "input data is not connected, so it shows nothing"
    assert once["feeding"]["chart_2"] == ["totals_2.result"]
    assert once["reading"]["totals_0"] == ["chart_0"]
    assert once["source"] == ["totals_0", "totals_1", "totals_2"]


def test_a_listing_reads_the_dashboard_once(session, monkeypatch):
    ops = session.ops
    calls = {"snapshot": 0, "get_dashboard": 0, "nodes": 0}
    for name in calls:
        original = getattr(DashboardOps, name)

        def counted(self, *args, _name=name, _original=original, **kwargs):
            calls[_name] += 1
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(DashboardOps, name, counted)
    listing = data.placed_nodes(ops)
    assert "chart_2 (chart of totals_2" in listing and "unwired (chart of nothing" in listing
    assert calls == {"snapshot": 1, "get_dashboard": 0, "nodes": 0}


def test_a_read_is_not_kept_after_its_block(session):
    ops = session.ops
    with _graph.one_read(ops):
        assert "late" not in _graph.nodes(ops)
    ops.add_node(VIEW_ID, {"spec": BAR}, name="late")
    ops.connect("totals_0.result", "late.data")
    assert "late" in _graph.nodes(ops)
    with _graph.one_read(ops):
        assert _graph.reading(ops, "totals_0.result") == ["chart_0", "late"]


def test_a_read_of_one_dashboard_is_not_used_for_another(session):
    other = AgentSession(
        DuckDBSource(uri=":memory:", tables=TABLES), FunctionModel(lambda m, i: ModelResponse([TextPart("")]))
    )
    try:
        with _graph.one_read(session.ops):
            assert "chart_0" in _graph.nodes(session.ops)
            assert "chart_0" not in _graph.nodes(other.ops)
            assert _graph.upstream(other.ops, other.source_node) is None
    finally:
        other.close()
