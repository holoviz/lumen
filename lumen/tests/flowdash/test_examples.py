"""The FlowDash examples under examples/flowdash still load and answer with the data they ship."""
import importlib.util
import sys

from pathlib import Path

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("sqlalchemy")

from lumen.flowdash import METRICS_KEY, SOURCES_KEY, metric_pipeline
from lumen.flowdash.metrics import Query, check_metrics

NYC_FLIGHTS = Path(__file__).parents[3] / "examples" / "flowdash" / "nyc_flights"

pytestmark = pytest.mark.skipif(not NYC_FLIGHTS.is_dir(), reason="the examples are not in this checkout")


@pytest.fixture(scope="module")
def nyc_check():
    """The example's check.py, which builds the app's context the way its scripts do."""
    sys.path.insert(0, str(NYC_FLIGHTS))
    try:
        spec = importlib.util.spec_from_file_location("nyc_flights_check", NYC_FLIGHTS / "check.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(NYC_FLIGHTS))
    return module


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
