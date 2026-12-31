"""An Analysis gets its input as the type it declares, with the filters applied first."""


import narwhals as nw
import numpy as np
import pandas as pd
import param
import pytest

pytest.importorskip("duckdb")

from panel_flowdash.selection import Predicate

from lumen.analysis import Analysis
from lumen.flowdash.analysis import classify_result, input_kind, run_analysis
from lumen.flowdash.nodes import globally_filtered, table_pipeline
from lumen.pipeline import Pipeline
from lumen.sources.duckdb import DuckDBSource

pl = pytest.importorskip("polars")
pa = pytest.importorskip("pyarrow")


@pytest.fixture
def duck():
    source = DuckDBSource(uri=":memory:", tables={
        "sales": "SELECT * FROM (VALUES ('A', 10), ('A', 5), ('B', 20)) AS t(category, amount)",
    })
    yield source
    source.close()


GOT: dict[str, object] = {}


def taking(annotation):
    """An Analysis whose input is annotated ``annotation``, which records what it gets."""
    def __call__(self, data: annotation, context):
        GOT.update(data=data, context=context)
    return type("Taking", (Analysis,), {"__call__": __call__})


class Received(Analysis):
    """An Analysis declaring nothing, which records what it gets."""

    def __call__(self, pipeline, context):
        GOT.update(data=pipeline, context=context)


def received(entry, value, **kwargs):
    GOT.clear()
    run_analysis(entry, value, **kwargs)
    return GOT["data"], GOT["context"]


@pytest.mark.parametrize("annotation, kind, check", [
    (pd.DataFrame, "pandas", lambda d: isinstance(d, pd.DataFrame)),
    (nw.DataFrame, "narwhals", lambda d: isinstance(d, nw.DataFrame)),
    (nw.LazyFrame, "narwhals_lazy", lambda d: isinstance(d, nw.LazyFrame)),
    (pl.DataFrame, "polars", lambda d: isinstance(d, pl.DataFrame)),
    (pl.LazyFrame, "polars_lazy", lambda d: isinstance(d, pl.LazyFrame)),
    (pa.Table, "arrow", lambda d: isinstance(d, pa.Table)),
    (pd.DataFrame | None, "pandas", lambda d: isinstance(d, pd.DataFrame)),
])
def test_a_frame_analysis_gets_the_rows_in_the_type_it_declares(duck, annotation, kind, check):
    entry = taking(annotation)
    assert input_kind(entry)[0] == kind
    data, context = received(entry, table_pipeline(duck, "sales"))
    assert check(data)
    frame = nw.from_native(data)
    frame = frame.collect() if isinstance(frame, nw.LazyFrame) else frame
    assert sorted(frame["amount"].to_list()) == [5, 10, 20]
    assert context["data"] is data and isinstance(context["pipeline"], Pipeline)


def test_an_analysis_without_a_declaration_or_on_a_pipeline_gets_the_pipeline(duck):
    for entry in (Received, taking(Pipeline)):
        assert input_kind(entry) == ("pipeline", None)
        data, _ = received(entry, table_pipeline(duck, "sales"))
        assert isinstance(data, Pipeline) and len(data.data) == 3


def test_an_unresolved_string_annotation_names_its_library():
    class Lazy(Analysis):
        def __call__(self, data: "pl.LazyFrame", context):  # noqa: F821
            return data

    class Unknown(Analysis):
        def __call__(self, data: "SomethingElse", context):  # noqa: F821
            return data

    assert input_kind(Lazy)[0] == "polars_lazy"
    assert input_kind(Unknown)[0] == "pipeline"


def test_a_param_parameter_declares_the_input():
    class FromParam(Analysis):
        data = param.DataFrame(doc="The rows to analyse.")

        def __call__(self, data, context):
            return data

    assert input_kind(FromParam) == ("pandas", pd.DataFrame)
    assert isinstance(run_analysis(FromParam, pl.DataFrame({"x": [1]})).data, pd.DataFrame)


def test_global_filters_are_pushed_into_the_query_before_the_rows_are_handed_over(duck, executed):
    pipeline = globally_filtered(table_pipeline(duck, "sales"), {"category": Predicate("category", "in", ("A",))})
    data, _ = received(taking(pl.DataFrame), pipeline)
    assert sorted(data["amount"].to_list()) == [5, 10]
    assert any("WHERE \"category\" IN ('A')" in q for q in executed)


def test_a_domain_object_passes_straight_through():
    class Cells:
        n_obs = 3

    class CountCells(Analysis):
        def __call__(self, cells: Cells, context):
            GOT.update(data=cells, context=context)
            return pd.DataFrame({"cells": [cells.n_obs]})

    cells = Cells()
    GOT.clear()
    result = run_analysis(CountCells, cells)
    assert GOT["data"] is cells and GOT["context"] == {"data": cells}
    assert result.kind == "data" and result.data["cells"].tolist() == [3]
    assert result.capped_at is None


def test_a_domain_analysis_refuses_a_pipeline(duck):
    class Cells:
        pass

    class NeedsCells(Analysis):
        def __call__(self, cells: Cells, context):
            return cells

    with pytest.raises(ValueError, match="takes a Cells, not a Lumen pipeline"):
        run_analysis(NeedsCells, table_pipeline(duck, "sales"))


def test_a_frame_from_another_node_is_converted():
    data, context = received(taking(pd.DataFrame), pl.DataFrame({"amount": [1, 2]}))
    assert isinstance(data, pd.DataFrame) and data["amount"].tolist() == [1, 2]
    data, _ = received(Received, pa.table({"amount": [1, 2]}))
    assert isinstance(data, Pipeline) and data.data["amount"].tolist() == [1, 2]


def test_an_xarray_analysis_gets_the_gridded_data_with_the_filters():
    xr = pytest.importorskip("xarray")
    pytest.importorskip("xarray_sql")
    from lumen.sources.xarray_sql import XArraySQLSource

    ds = xr.Dataset(
        {"air": (("lat", "lon"), np.arange(6, dtype=float).reshape(2, 3))},
        coords={"lat": [10.0, 20.0], "lon": [-100.0, -90.0, -80.0]},
    )
    pipeline = Pipeline(source=XArraySQLSource(_dataset=ds, sql_engine="duckdb"), table="air")
    pipeline, unapplied = pipeline.apply_filters([Predicate("lat", "eq", 20.0)])
    assert unapplied == []
    data, _ = received(taking(xr.Dataset), pipeline)
    assert isinstance(data, xr.Dataset)
    assert data["lat"].values.tolist() == [20.0]


def test_an_xarray_analysis_refuses_a_pipeline_without_gridded_data(duck):
    xr = pytest.importorskip("xarray")
    with pytest.raises(ValueError, match="takes an xarray Dataset"):
        run_analysis(taking(xr.Dataset), table_pipeline(duck, "sales"))


def test_any_narwhals_compatible_result_becomes_a_pipeline_and_a_domain_object_passes_on():
    for raw in (pl.DataFrame({"x": [1]}), pa.table({"x": [1]}), nw.from_native(pd.DataFrame({"x": [1]}))):
        result = classify_result(raw, "frame")
        assert result.kind == "data" and isinstance(result.pipeline, Pipeline)
        assert result.data["x"].tolist() == [1]

    class Model:
        pass

    model = Model()
    result = classify_result(model, "model")
    assert result.kind == "object" and result.value is model and result.view is not None
    assert classify_result("text", "note").kind == "view"


def test_a_union_with_a_pipeline_arm_gets_the_pipeline_whatever_the_order():
    assert input_kind(taking(pd.DataFrame | Pipeline))[0] == "pipeline"
    assert input_kind(taking(Pipeline | pd.DataFrame))[0] == "pipeline"


def test_an_analysis_missing_a_column_is_refused_before_its_input_is_fetched(duck, executed):
    class NeedsWeight(Analysis):
        columns = ["weight"]

        def __call__(self, pipeline, context):
            return None

    pipeline = table_pipeline(duck, "sales")
    executed.clear()
    with pytest.raises(ValueError, match="requires column"):
        run_analysis(NeedsWeight, pipeline)
    assert executed == []


def test_a_pipeline_an_analysis_returns_is_counted_not_fetched(duck, executed):
    class Passes(Analysis):
        def __call__(self, pipeline, context):
            return table_pipeline(duck, "sales")

    result = run_analysis(Passes, table_pipeline(duck, "sales"), limit=2)
    assert result.output_capped_at == 2 and result.capped_at == 2
    assert any("COUNT(*)" in sql and "LIMIT 3" in sql for sql in executed)
    assert run_analysis(Passes, table_pipeline(duck, "sales"), limit=3).output_capped_at is None


def test_an_xarray_analysis_fetches_no_table_rows(monkeypatch):
    xr = pytest.importorskip("xarray")
    pytest.importorskip("xarray_sql")
    from lumen.flowdash import analysis as flowdash_analysis
    from lumen.sources.xarray_sql import XArraySQLSource

    ds = xr.Dataset({"air": (("lat",), np.arange(3, dtype=float))}, coords={"lat": [10.0, 20.0, 30.0]})
    pipeline = Pipeline(source=XArraySQLSource(_dataset=ds, sql_engine="duckdb"), table="air")
    fetched = []
    monkeypatch.setattr(flowdash_analysis, "bounded_count", lambda *args: fetched.append(args) or 0)
    monkeypatch.setattr(flowdash_analysis, "fetch", lambda *args: fetched.append(args))
    result = run_analysis(taking(xr.Dataset), pipeline, limit=1)
    assert fetched == [] and result.capped_at is None and not result.input_has_more
