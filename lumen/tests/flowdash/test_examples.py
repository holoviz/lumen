"""The FlowDash examples under examples/flowdash still load and answer with the data they ship."""
import importlib.util
import json
import sys

from pathlib import Path

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("sqlalchemy")

from lumen.flowdash import METRICS_KEY, SOURCES_KEY, metric_pipeline
from lumen.flowdash.metrics import Query, check_metrics

NYC_FLIGHTS = Path(__file__).parents[3] / "examples" / "flowdash" / "nyc_flights"

pytestmark = pytest.mark.skipif(
    not (NYC_FLIGHTS / "data").is_dir(), reason="the examples and their data are not in this checkout"
)


def _load(name):
    sys.path.insert(0, str(NYC_FLIGHTS))
    try:
        spec = importlib.util.spec_from_file_location(f"nyc_flights_{name}", NYC_FLIGHTS / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(NYC_FLIGHTS))
        # The scripts import ``analyses`` by its bare name, which must not outlive the fixture.
        sys.modules.pop("analyses", None)
    return module


@pytest.fixture(scope="module")
def nyc_check():
    """The example's check.py, which builds the app's context the way its scripts do."""
    return _load("check")


@pytest.fixture(scope="module")
def nyc_analyses():
    return _load("analyses")


@pytest.fixture(scope="module")
def nyc_mcp():
    return _load("mcp_server")


@pytest.fixture(scope="module")
def nyc_context(nyc_check):
    return nyc_check.context("ana")


def test_nyc_flights_metrics_check_clean(nyc_context):
    metrics = nyc_context[METRICS_KEY]
    assert metrics.problems == []
    snapshot = metrics.snapshot()
    kept, problems = check_metrics(snapshot, nyc_context)
    assert problems == []
    assert set(kept) == {"departures", "carrier_ranking", "busiest_routes", "fleet_age"}


def test_nyc_flights_departures_by_origin(nyc_context):
    departures = nyc_context[METRICS_KEY].snapshot()["departures"]
    source = nyc_context[SOURCES_KEY]["flights"]
    data = metric_pipeline(departures, source, Query(["flights"], ["origin"], order_by=["origin"])).data
    assert list(data["origin"]) == ["EWR", "JFK", "LGA"]
    assert int(data["flights"].sum()) == 336_776


def test_nyc_flights_personas_come_from_the_project(nyc_check):
    personas = nyc_check.personas()
    assert personas["ana"].groups == {"analysts", "ops-admins"}
    assert personas["victor"].groups == {"viewers"}


def test_nyc_flights_dashboards_run_as_the_analyst(nyc_check):
    assert nyc_check.main([]) == 0


def test_nyc_flights_viewer_is_refused_exactly_the_restricted_nodes(nyc_check):
    ctx = nyc_check.context("victor")
    expected = {
        "carrier-scorecard": {"fleet"},
        "weather-and-fleet": {"weather_source", "daily_weather", "fleet", "profile"},
    }
    for path in sorted((NYC_FLIGHTS / "dashboards").glob("*.yaml")):
        refused = nyc_check.refused_nodes(path, ctx)
        assert refused == expected.get(path.stem, set()), path.name


def test_nyc_flights_sources_are_named_for_their_files_whatever_the_platform(nyc_analyses):
    from lumen.flowdash.app import source_refs

    assert list(source_refs(nyc_analyses.sources())) == ["flights", "weather"]


def test_nyc_flights_distance_slider_feeds_every_departures_node():
    import yaml

    dashboard = yaml.safe_load((NYC_FLIGHTS / "dashboards" / "airport-operations.yaml").read_text(encoding="utf-8"))
    fed = {e["to"] for e in dashboard["edges"] if e["from"] == "min_distance_param.parameters"}
    assert fed == {"totals.parameters", "monthly.parameters", "by_origin.parameters"}


@pytest.mark.parametrize("late", [0, 15, 30, 44])
def test_nyc_flights_delay_profile_accepts_every_allowed_on_time_minutes(nyc_analyses, late):
    import pandas as pd

    class Pipeline:
        data = pd.DataFrame({"dep_delay": [-5.0, 10.0, 20.0, 50.0, 130.0, None], "flights": [1, 2, 3, 4, 5, 6]})

    profile = nyc_analyses.DelayProfile.instance(on_time_minutes=late)
    frame = profile(Pipeline(), {})
    assert list(frame["band"])[:2] == [f"On time ({late} min or less)", f"{late} to 45 min late"]
    assert int(frame["flights"].sum()) == 21
    assert frame["flights"].iloc[-1] == 6
    with pytest.raises(ValueError):
        profile.on_time_minutes = 45


def test_nyc_flights_mcp_server_replies_to_every_kind_of_line(nyc_mcp):
    def reply(message):
        return nyc_mcp.reply_to(message if isinstance(message, str) else json.dumps(message))

    assert reply({"jsonrpc": "2.0", "id": 1, "method": "bogus"})["error"]["code"] == -32601
    assert reply({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert reply("{not json")["error"]["code"] == -32700
    call = {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "route_distance", "arguments": {"origin": "JFK", "dest": "LAX"}}}
    result = reply(call)["result"]
    assert result["isError"] is False
    assert json.loads(result["content"][0]["text"])["miles"] == 2469
