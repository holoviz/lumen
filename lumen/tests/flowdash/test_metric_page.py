import pytest

pytest.importorskip("duckdb")

from lumen.flowdash.data import MetricStatus
from lumen.flowdash.metric_page import MetricPage, formatted, what_it_does
from lumen.flowdash.metrics import (
    Dimension, Measure, Metric, Parameter, Query, metric_spec,
)
from lumen.flowdash.metrics_edit import PreviewResult
from lumen.flowdash.project import parse_project
from lumen.tests.flowdash._helpers import FakeSession


def page_for(metric):
    project = parse_project("general: {}", "flowdash.yaml")
    status = MetricStatus(metric.name, metric_spec(metric), metric)
    return MetricPage(FakeSession(project), project, status)


def test_changing_group_drops_the_old_filter_and_sort_key():
    page = page_for(Metric(
        "revenue", "shop", table="sales", measures={"total": Measure("total", "SUM(amount)")},
        dimensions={
            "state": Dimension("state", "region", column="region"),
            "date": Dimension("date", "day", column="day", time=True, grains=("month", "year")),
        },
    ))
    page._filter.value = " CA, TX, "
    page._order.value = "state, -total"
    assert page.query() == Query(
        ["total"], ["state"], order_by=["state", "-total"], limit=5, parameters={"state": ["CA", "TX"]},
    )
    page._group.value = "date"
    assert page.query() == Query(["total"], ["date"], grain="month", order_by=["-total"], limit=5)
    page._group.value = ""
    assert page.query() == Query(["total"], order_by=["-total"], limit=5)


def test_sql_query_omits_blank_inputs_and_keeps_a_single_item_list():
    page = page_for(Metric(
        "sales", "shop", sql="SELECT * FROM sales WHERE state IN (:states) LIMIT :n",
        parameters={"states": Parameter("states", "list", item="string"), "n": Parameter("n", "integer", default=10)},
    ))
    page._inputs["states"][0].value = " CA "
    assert page.query() == Query(parameters={"states": ["CA"]})


def test_failed_preview_clears_the_previous_rows_sql_and_timing():
    page = page_for(Metric("sales", "shop", sql="SELECT region FROM sales"))
    page._show(PreviewResult("Try it", sql=page.metric.sql, columns=["region"], rows=[["East"]], seconds=0.1))
    assert "East" in page._result.object
    assert page._sql_card.visible and page._took.visible

    page._show(PreviewResult("Try it", error="Unknown column <name>"))
    assert "Unknown column &lt;name&gt;" in page._result.object and "East" not in page._result.object
    assert not page._sql.object and not page._sql_card.visible and not page._took.visible


@pytest.mark.parametrize("parameter, text", [
    (Parameter("since", "integer", column="year", op=">=", default=0), "Keeps rows with year >= since. Default 0."),
    (Parameter("n", "integer", description="Rows to keep.", required=True), "Rows to keep. Required."),
])
def test_parameter_help(parameter, text):
    assert what_it_does(parameter) == text


@pytest.mark.parametrize("value, spec, expected", [(1234, ",.1~f", "1,234.0"), (None, ".1f", ""), (1, "bad", "")])
def test_measure_preview_omits_unsupported_formats(value, spec, expected):
    assert formatted(value, spec) == expected
