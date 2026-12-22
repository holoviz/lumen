import pandas as pd
import panel as pn
import param
import pytest

pytest.importorskip("duckdb")
pytest.importorskip("instructor")

from panel_flowdash import FlowDash
from panel_flowdash.agent import (
    DashboardOps, OperationError, dashboard_from_yaml, dashboard_to_yaml,
)
from panel_flowdash.ui.text import escape_markdown

from lumen.analysis import Analysis
from lumen.flowdash import (
    AGGREGATE_ID, ANALYSES_KEY, ANALYSIS_ID, COMPONENTS, TABLE_ID, VIEW_ID,
    AnalysisNode, bind_analysis, bind_source, bound_analyses,
    check_analysis_config, unbind_analysis,
)
from lumen.flowdash.analysis import (
    analysis_choices, analysis_presets, build_analysis, run_analysis,
)
from lumen.flowdash.app import build_routes
from lumen.flowdash.nodes import set_row_ceiling
from lumen.pipeline import Pipeline
from lumen.sources.base import InMemorySource
from lumen.sources.duckdb import DuckDBSource
from lumen.tests.flowdash._analyses import Cells, LoadCells, RankByName
from lumen.tests.flowdash.util import read_output
from lumen.transforms.base import Filter as FilterTransform
from lumen.views import Panel as LumenPanelView


class ScaleAmount(Analysis):
    """Multiply the amount column by a factor and return a Pipeline."""

    columns = ["amount"]

    factor = param.Number(default=2.0, bounds=(0.1, 100.0), doc="Scale multiplier.")

    _hidden = param.String(default="secret", precedence=-1)

    def __call__(self, pipeline, context):
        df = pipeline.data.copy()
        df["scaled"] = df["amount"] * self.factor
        src = InMemorySource(tables={"scaled": df})
        return Pipeline(source=src, table="scaled")


class TopByColumn(Analysis):
    """Return top-N rows sorted by a chosen column as a DataFrame."""

    columns = [("amount", "score")]

    column = param.Selector(default=None, objects=[], doc="Column to rank by.")

    top_n = param.Integer(default=2, bounds=(1, 50), doc="Number of rows to keep.")

    _field_params = ["column"]

    def __call__(self, pipeline, context):
        df = pipeline.data
        col = self.column or "amount"
        return df.nlargest(self.top_n, col).reset_index(drop=True)


class SummaryView(Analysis):
    """Render a Panel Markdown summary of total amount."""

    columns = ["amount"]

    heading = param.String(default="Summary", doc="Heading text.")

    def __call__(self, pipeline, context):
        total = pipeline.data["amount"].sum()
        return pn.ui.Markdown(f"## {self.heading}\nTotal: {total}")


class LumenViewAnalysis(Analysis):
    """Return a Lumen Panel View wrapping a Markdown pane."""

    def __call__(self, pipeline, context):
        return LumenPanelView(object=pn.ui.Markdown(f"Rows: {len(pipeline.data)}"), pipeline=pipeline)


class AsyncAnalysis(Analysis):
    """Async applies and async __call__ returning a filtered Pipeline."""

    min_rows = param.Integer(default=1, bounds=(1, 100))

    @classmethod
    async def applies(cls, pipeline) -> bool:
        return len(pipeline.data) >= 2

    async def __call__(self, pipeline, context):
        return pipeline.chain(transforms=[FilterTransform(conditions=[("category", "A")])])


def _output(ops, name, port):
    return read_output(ops, name, port)


def _component(ops, name):
    return ops.editor.node_component(ops.instance_id(name))


@pytest.fixture
def duck():
    source = DuckDBSource(
        uri=":memory:",
        tables={
            "sales": ("SELECT * FROM (VALUES ('A', 10), ('A', 5), ('B', 20)) AS t(category, amount)"),
            "names": "SELECT * FROM (VALUES ('alice'), ('bob')) AS t(label)",
        },
    )
    yield source
    source.close()


def _setup(duck, analyses=None):
    context = {ANALYSES_KEY: analyses} if analyses is not None else {}
    editor = FlowDash(components=COMPONENTS, notifications=False, context=context)
    bind_source(editor, duck, "data")
    ops = DashboardOps(editor)
    ops.add_node(TABLE_ID, {"ref": "data", "table": "sales"}, name="sales")
    return editor, ops


def test_analysis_controls_use_panel_ui():
    controls = ScaleAmount.instance().controls({})
    assert isinstance(controls, pn.ui.Param)
    assert controls.parameters == ["factor"]


def test_analysis_node_registered_and_wraps_pipeline_output(duck):
    assert COMPONENTS[ANALYSIS_ID] is AnalysisNode
    editor, ops = _setup(duck, [ScaleAmount])
    try:
        ops.add_node(ANALYSIS_ID, {"analysis": "ScaleAmount", "params": {"factor": 3.0}}, name="scaled")
        ops.connect("sales.pipeline", "scaled.pipeline")

        result_pipe = _output(ops, "scaled", "result")
        data = _output(ops, "scaled", "data")
        view = _output(ops, "scaled", "view")

        assert isinstance(result_pipe, Pipeline)
        assert view is None
        assert sorted(data["scaled"].tolist()) == [15.0, 30.0, 60.0]

        # Downstream chart reads the analysis's result pipeline.
        spec = {
            "mark": "bar",
            "encoding": {
                "x": {"field": "category", "type": "nominal"},
                "y": {"field": "scaled", "type": "quantitative"},
            },
        }
        ops.add_node(VIEW_ID, {"spec": spec}, name="chart")
        ops.connect("scaled.result", "chart.pipeline")
        assert not _component(ops, "chart")._error
    finally:
        editor.dispose()


def test_analysis_returning_dataframe_populates_data_and_pipeline(duck):
    editor, ops = _setup(duck, {"top": TopByColumn})
    try:
        ops.add_node(
            ANALYSIS_ID,
            {"analysis": "top", "params": {"column": "amount", "top_n": 2}},
            name="top_sales",
        )
        ops.connect("sales.pipeline", "top_sales.pipeline")

        data = _output(ops, "top_sales", "data")
        pipe = _output(ops, "top_sales", "result")
        assert isinstance(data, pd.DataFrame)
        assert data["amount"].tolist() == [20, 10]
        assert isinstance(pipe, Pipeline)
        assert _output(ops, "top_sales", "view") is None
    finally:
        editor.dispose()


def test_analysis_returning_viewable_and_lumen_view(duck):
    editor, ops = _setup(duck, [SummaryView, LumenViewAnalysis])
    try:
        ops.add_node(ANALYSIS_ID, {"analysis": "SummaryView", "params": {"heading": "Sales"}}, name="summary")
        ops.connect("sales.pipeline", "summary.pipeline")

        view = _output(ops, "summary", "view")
        assert isinstance(view, pn.ui.Markdown)
        assert "Sales" in view.object and "35" in view.object
        assert _output(ops, "summary", "result") is None
        assert _output(ops, "summary", "data") is None
        assert _component(ops, "summary")._body() is view
        assert "SummaryView view" in _component(ops, "summary").__flowdash_preview__()

        ops.add_node(ANALYSIS_ID, {"analysis": "LumenViewAnalysis"}, name="lumen_view")
        ops.connect("sales.pipeline", "lumen_view.pipeline")
        lv = _output(ops, "lumen_view", "view")
        assert isinstance(lv, pn.viewable.Viewable)
    finally:
        editor.dispose()


def test_async_analysis_applies_and_call(duck):
    editor, ops = _setup(duck, [AsyncAnalysis])
    try:
        ops.add_node(ANALYSIS_ID, {"analysis": "AsyncAnalysis"}, name="only_a")
        ops.connect("sales.pipeline", "only_a.pipeline")

        data = _output(ops, "only_a", "data")
        assert sorted(data["amount"].tolist()) == [5, 10]
    finally:
        editor.dispose()


def test_preconfigured_analysis_instance_preserves_defaults(duck):
    configured = ScaleAmount.instance(name="triple", factor=3.0)
    editor, ops = _setup(duck, [configured])
    try:
        ops.add_node(ANALYSIS_ID, {"analysis": "triple"}, name="tripled")
        ops.connect("sales.pipeline", "tripled.pipeline")
        assert sorted(_output(ops, "tripled", "data")["scaled"].tolist()) == [15.0, 30.0, 60.0]

        # Overriding in node params does not mutate the registered instance.
        ops.set_config("tripled", {"params": {"factor": 5.0}})
        assert sorted(_output(ops, "tripled", "data")["scaled"].tolist()) == [25.0, 50.0, 100.0]
        assert configured.factor == 3.0
    finally:
        editor.dispose()


def test_bind_and_unbind_analysis_refreshes_waiting_node(duck):
    editor, ops = _setup(duck)
    try:
        ops.add_node(ANALYSIS_ID, {}, name="late")
        ops.editor._apply_config_patch(ops.instance_id("late"), {"analysis": "ScaleAmount"})
        ops.connect("sales.pipeline", "late.pipeline")
        assert _component(ops, "late")._error is not None

        bind_analysis(editor, ScaleAmount)
        assert "ScaleAmount" in bound_analyses(editor)
        assert _component(ops, "late")._error is None
        assert sorted(_output(ops, "late", "data")["scaled"].tolist()) == [10.0, 20.0, 40.0]

        unbind_analysis(editor, "ScaleAmount")
        assert "ScaleAmount" not in bound_analyses(editor)
    finally:
        editor.dispose()


def test_check_analysis_config_and_validation(duck, monkeypatch):
    editor, ops = _setup(duck, [ScaleAmount, TopByColumn])
    try:
        ops.add_node(TABLE_ID, {"ref": "data", "table": "names"}, name="names")

        # Unknown analysis rejected.
        with pytest.raises(OperationError, match="no analysis `Missing`"):
            ops.add_node(ANALYSIS_ID, {"analysis": "Missing"}, name="bad")

        # Internal Analysis params and negative-precedence params rejected.
        for forbidden in ("agents", "interface", "_run_button", "_dynamic_provides", "_hidden"):
            with pytest.raises(OperationError, match=f"no parameter '{forbidden}'"):
                ops.add_node(
                    ANALYSIS_ID,
                    {"analysis": "ScaleAmount", "params": {forbidden: "x"}},
                    name="bad_param",
                )

        # Out-of-bounds param rejected.
        with pytest.raises(OperationError, match="Invalid value for parameter 'factor'"):
            ops.add_node(
                ANALYSIS_ID,
                {"analysis": "ScaleAmount", "params": {"factor": -5.0}},
                name="oob",
            )

        # Missing required column fails on check_analysis_config and on resolve.
        names_pipe = _output(ops, "names", "pipeline")
        monkeypatch.setattr("lumen.flowdash.analysis.dashboard_context", lambda: editor.context)
        diag = check_analysis_config({"analysis": "ScaleAmount", "params": {}}, {"pipeline": names_pipe})
        assert diag is not None and "'amount'" in str(diag)
        assert analysis_choices({}, {}) == {"analysis": ["ScaleAmount", "TopByColumn"]}

        presets = analysis_presets(editor.context)
        assert [p["config"] for p in presets] == [{"analysis": "ScaleAmount"}, {"analysis": "TopByColumn"}]
    finally:
        editor.dispose()


def test_global_filters_affect_body_not_outputs(duck):
    from panel_flowdash.selection import Predicate

    editor, ops = _setup(duck, [SummaryView])
    try:
        ops.add_node(ANALYSIS_ID, {"analysis": "SummaryView"}, name="summary")
        ops.connect("sales.pipeline", "summary.pipeline")
        node = _component(ops, "summary")
        assert "35" in node._body().object

        node.__flowdash_apply_filters__({"category": Predicate(field="category", op="in", values=["A"])})
        assert "15" in node._body().object
        # Unfiltered output stays unchanged per GlobalFilterTarget contract.
        assert "35" in _output(ops, "summary", "view").object
    finally:
        editor.dispose()


def test_yaml_round_trip(duck):
    editor, ops = _setup(duck, [ScaleAmount])
    try:
        ops.add_node(ANALYSIS_ID, {"analysis": "ScaleAmount", "params": {"factor": 4.0}}, name="quad")
        ops.connect("sales.pipeline", "quad.pipeline")
        text = dashboard_to_yaml(editor)
        assert "Lumen/analysis" in text and "ScaleAmount" in text
    finally:
        editor.dispose()

    reloaded = FlowDash(components=COMPONENTS, notifications=False, context={ANALYSES_KEY: [ScaleAmount]})
    bind_source(reloaded, duck, "data")
    try:
        reloaded.import_dashboard(dashboard_from_yaml(text))
        reloaded_ops = DashboardOps(reloaded)
        assert sorted(_output(reloaded_ops, "quad", "data")["scaled"].tolist()) == [20.0, 40.0, 80.0]
    finally:
        reloaded.dispose()


def test_build_routes_accepts_analyses_without_marking_sensitive(tmp_path):
    csv = tmp_path / "sales.csv"
    csv.write_text("category,amount\nA,10\nB,20\n")
    routes = build_routes([str(csv)], db_path=tmp_path / "dash.db", analyses=[ScaleAmount])
    app = routes["/"]()
    try:
        assert ANALYSIS_ID not in app.agent_sensitive_components
        assert "ScaleAmount" in bound_analyses(app.editor)
    finally:
        app.editor.dispose()


class Broken(Analysis):
    """Fails with an error that is not a ValueError."""

    def __call__(self, pipeline, context):
        raise RuntimeError("analysis exploded on <b>amount</b>")


def test_a_field_param_that_is_not_a_selector_is_checked_against_the_columns():
    columns = ["category", "amount"]
    assert build_analysis(RankByName, {"column": "category"}, columns=columns).column == "category"
    with pytest.raises(ValueError, match="names column\\(s\\) 'nope', not in pipeline columns"):
        build_analysis(RankByName, {"column": "nope"}, columns=columns)
    # Without the columns there is nothing to check against.
    assert build_analysis(RankByName, {"column": "nope"}).column == "nope"
    # A Selector field still gets the columns as its objects.
    assert build_analysis(TopByColumn, {"column": "amount"}, columns=columns).param["column"].objects == columns


class Lookup(Analysis):
    """Takes a frame and an array as settings."""

    table = param.DataFrame(default=None)

    weights = param.Array(default=None)

    def __call__(self, pipeline, context):
        return self.table


def test_a_configured_frame_or_array_setting_is_kept():
    import numpy as np

    table, weights = pd.DataFrame({"a": [1, 2]}), np.array([0.5, 0.5])
    built = build_analysis(Lookup.instance(name="lookup", table=table, weights=weights))
    assert built.table is table and built.weights is weights
    assert build_analysis(Lookup.instance(name="empty")).table is None


def test_a_bad_string_field_param_is_refused_in_the_config(duck):
    editor, ops = _setup(duck, [RankByName])
    try:
        ops.add_node(ANALYSIS_ID, {"analysis": "RankByName"}, name="ranked")
        ops.connect("sales.pipeline", "ranked.pipeline")
        with pytest.raises(OperationError, match="names column\\(s\\) 'nope'"):
            ops.set_config("ranked", {"params": {"column": "nope"}})
        ops.set_config("ranked", {"params": {"column": "category"}})
        assert _output(ops, "ranked", "data")["category"].tolist() == ["A", "A", "B"]
    finally:
        editor.dispose()


def test_a_host_instance_keeps_its_columns():
    configured = RankByName.instance(name="by_label")
    with param.edit_constant(configured):
        configured.columns = ["label"]
    assert build_analysis(configured).columns == ["label"]


def test_an_analysis_on_a_capped_input_says_so(duck):
    editor, ops = _setup(duck, [SummaryView])
    try:
        sales = _output(ops, "sales", "pipeline")
        assert run_analysis(SummaryView, sales).capped_at is None
        assert run_analysis(SummaryView, sales, limit=2).capped_at == 2

        set_row_ceiling(editor, 2)
        ops.add_node(ANALYSIS_ID, {"analysis": "SummaryView"}, name="summary")
        ops.connect("sales.pipeline", "summary.pipeline")
        node = _component(ops, "summary")
        assert not isinstance(node._body(), pn.ui.Column)
        provenance, by = editor.node_provenance(ops.instance_id("summary"))
        assert by == ops.instance_id("summary")
        assert (provenance.label, provenance.kind) == ("First 2 rows", "capped") and _warns(provenance)
        assert "ran on the first 2 rows" in node.__flowdash_preview__()
    finally:
        editor.dispose()


def _warns(provenance) -> bool:
    """Whether FlowDash takes a provenance for a warning; before it had levels, by its icon."""
    return getattr(provenance, "level", provenance.icon) == "warning"


def test_a_chart_fed_from_a_capped_analysis_is_labelled_with_the_cap(duck):
    editor, ops = _setup(duck, [ScaleAmount])
    try:
        ops.add_node(ANALYSIS_ID, {"analysis": "ScaleAmount"}, name="scaled")
        ops.connect("sales.pipeline", "scaled.pipeline")
        spec = {"mark": "bar", "encoding": {"x": {"field": "category", "type": "nominal"},
                                            "y": {"field": "scaled", "type": "quantitative"}}}
        ops.add_node(VIEW_ID, {"spec": spec}, name="chart")
        ops.connect("scaled.result", "chart.pipeline")
        assert _component(ops, "scaled").__flowdash_provenance__() is None
        assert editor.node_provenance(ops.instance_id("chart")) is None

        set_row_ceiling(editor, 2)
        ops.set_config("scaled", {"params": {"factor": 3.0}})
        provenance, by = editor.node_provenance(ops.instance_id("chart"))
        assert by == ops.instance_id("scaled")
        assert (provenance.label, provenance.kind, provenance.icon) == ("First 2 rows", "capped", "warning")
        assert _warns(provenance)
        assert "ScaleAmount analysis ran on only the first 2 rows" in provenance.detail
        assert _component(ops, "scaled").__flowdash_provenance__()["level"] == "warning"
    finally:
        editor.dispose()


def test_an_input_of_exactly_the_ceiling_may_have_more_rows(duck):
    editor, ops = _setup(duck, [ScaleAmount])
    try:
        sales = _output(ops, "sales", "pipeline")
        assert run_analysis(ScaleAmount, sales, limit=4).capped_at is None
        exact = run_analysis(ScaleAmount, sales, limit=3)
        assert (exact.capped_at, exact.input_has_more, len(exact.pipeline.data)) == (3, False, 3)
        cut = run_analysis(ScaleAmount, sales, limit=2)
        assert (cut.capped_at, cut.input_has_more, len(cut.pipeline.data)) == (2, True, 2)

        ops.add_node(ANALYSIS_ID, {"analysis": "ScaleAmount"}, name="scaled")
        ops.connect("sales.pipeline", "scaled.pipeline")
        set_row_ceiling(editor, 3)
        ops.set_config("scaled", {"params": {"factor": 3.0}})
        detail = _component(ops, "scaled").__flowdash_provenance__()["detail"]
        assert "first 3 rows of its input, which may have more," in detail
    finally:
        editor.dispose()


def test_a_capped_analysis_keeps_the_label_of_its_input(duck):
    editor, ops = _setup(duck, [ScaleAmount])
    try:
        ops.add_node(AGGREGATE_ID, {"by": ["category"], "columns": ["amount"], "method": "sum"}, name="totals")
        ops.connect("sales.pipeline", "totals.pipeline")
        ops.add_node(ANALYSIS_ID, {"analysis": "ScaleAmount"}, name="scaled")
        ops.connect("totals.result", "scaled.pipeline")
        spec = {"mark": "bar", "encoding": {"x": {"field": "category", "type": "nominal"},
                                            "y": {"field": "scaled", "type": "quantitative"}}}
        ops.add_node(VIEW_ID, {"spec": spec}, name="chart")
        ops.connect("scaled.result", "chart.pipeline")
        upstream, _ = editor.node_provenance(ops.instance_id("totals"))
        assert upstream.label == "Custom query"

        set_row_ceiling(editor, 1)
        ops.set_config("scaled", {"params": {"factor": 3.0}})
        provenance, by = editor.node_provenance(ops.instance_id("chart"))
        assert by == ops.instance_id("scaled")
        assert (provenance.label, provenance.kind, provenance.icon) == ("Custom query, first 1 rows", "capped", "warning")
        assert _warns(provenance)
        assert provenance.detail.startswith(upstream.detail.rstrip())
        assert provenance.detail.endswith("The ScaleAmount analysis ran on only the first 1 rows of its input, "
                                          "which has more, so its results may leave rows out.")
    finally:
        editor.dispose()


class Repeat(Analysis):
    """Return a pipeline with each input row three times."""

    columns = ["amount"]

    def __call__(self, pipeline, context):
        df = pd.concat([pipeline.data] * 3, ignore_index=True)
        return Pipeline(source=InMemorySource(tables={"repeated": df}), table="repeated")


def test_an_analysis_returning_more_rows_than_the_ceiling_says_its_output_is_cut(duck):
    editor, ops = _setup(duck, [Repeat])
    try:
        sales = _output(ops, "sales", "pipeline")
        result = run_analysis(Repeat, sales, limit=5)
        assert (result.capped_at, result.output_capped_at) == (None, 5)
        assert run_analysis(Repeat, sales, limit=9).output_capped_at is None

        set_row_ceiling(editor, 5)
        ops.add_node(ANALYSIS_ID, {"analysis": "Repeat"}, name="repeated")
        ops.connect("sales.pipeline", "repeated.pipeline")
        spec = {"mark": "bar", "encoding": {"x": {"field": "category", "type": "nominal"},
                                            "y": {"field": "amount", "type": "quantitative"}}}
        ops.add_node(VIEW_ID, {"spec": spec}, name="chart")
        ops.connect("repeated.result", "chart.pipeline")
        assert len(_output(ops, "repeated", "data")) == 5
        provenance, by = editor.node_provenance(ops.instance_id("chart"))
        assert by == ops.instance_id("repeated")
        assert (provenance.label, provenance.kind, provenance.icon) == ("First 5 rows", "capped", "warning")
        assert _warns(provenance)
        assert provenance.detail == ("The Repeat analysis returned more than 5 rows, of which only the first 5 "
                                     "are passed on, so its results may leave rows out.")
        assert isinstance(_component(ops, "repeated")._body(), pn.ui.Tabulator)
    finally:
        editor.dispose()


def test_an_analysis_raising_another_error_shows_it_on_the_node(duck):
    editor, ops = _setup(duck, [Broken])
    try:
        ops.add_node(ANALYSIS_ID, {"analysis": "Broken"}, name="broken")
        ops.connect("sales.pipeline", "broken.pipeline")
        node = _component(ops, "broken")
        assert node._object is None and "analysis exploded" in node._error
        alert = node._render()
        assert isinstance(alert, pn.ui.Alert)
        assert alert.severity == "error" and alert.object == escape_markdown(node._error)
    finally:
        editor.dispose()


def test_global_filters_run_the_analysis_once_per_change(duck, monkeypatch):
    from panel_flowdash.selection import Predicate

    from lumen.flowdash import analysis as module

    editor, ops = _setup(duck, [SummaryView])
    try:
        ops.add_node(ANALYSIS_ID, {"analysis": "SummaryView"}, name="summary")
        ops.connect("sales.pipeline", "summary.pipeline")
        node = _component(ops, "summary")
        runs = []
        real = module.run_analysis
        monkeypatch.setattr(module, "run_analysis", lambda *a, **k: runs.append(1) or real(*a, **k))

        node.__flowdash_apply_filters__({"category": Predicate(field="category", op="in", values=["A"])})
        assert "15" in node._body().object
        assert "15" in node._body().object
        assert len(runs) == 1

        node.__flowdash_apply_filters__({"category": Predicate(field="category", op="in", values=["B"])})
        assert "20" in node._body().object
        assert len(runs) == 2
    finally:
        editor.dispose()


def test_unbinding_an_analysis_refreshes_the_nodes_naming_it(duck):
    editor, ops = _setup(duck, [])
    try:
        bind_analysis(editor, ScaleAmount)
        ops.add_node(ANALYSIS_ID, {"analysis": "ScaleAmount"}, name="scaled")
        ops.connect("sales.pipeline", "scaled.pipeline")
        node = _component(ops, "scaled")
        assert node._error is None

        unbind_analysis(editor, "ScaleAmount")
        assert node._object is None and "no Lumen analyses" in node._error
    finally:
        editor.dispose()


def test_analysis_access_choices_presets_and_config_check(duck):
    import weakref

    from panel_flowdash.auth import Identity
    from panel_flowdash.editor import _current

    from lumen.flowdash import (
        ANALYSES_ACCESS_KEY, authorized_analyses, can_access_analysis,
    )
    from lumen.flowdash.access import bind_identity

    sales_user = Identity("sam", groups=frozenset({"sales"}))
    rules = {"ScaleAmount": {"allow_groups": ["hr"], "deny_users": ["blocked"]}}
    editor = FlowDash(
        components=COMPONENTS,
        notifications=False,
        context={ANALYSES_KEY: [ScaleAmount, SummaryView], ANALYSES_ACCESS_KEY: rules},
    )
    bind_source(editor, duck, "data")
    bind_identity(editor, sales_user)
    try:
        ops = DashboardOps(editor)
        assert not can_access_analysis("ScaleAmount", editor.context)
        assert can_access_analysis("SummaryView", editor.context)
        assert set(authorized_analyses(editor.context)) == {"SummaryView"}

        with _current(weakref.ref(editor)):
            assert analysis_choices({}, {}) == {"analysis": ["SummaryView"]}
            assert [p["config"]["analysis"] for p in analysis_presets(editor.context)] == ["SummaryView"]
            diag = check_analysis_config({"analysis": "ScaleAmount"}, {})
            missing = check_analysis_config({"analysis": "DoesNotExist"}, {})
            assert missing is not None and "ScaleAmount" not in str(missing) and "SummaryView" in str(missing)
            # An analysis the user may not run is reported like one that does not exist
            assert str(diag) == str(missing).replace("DoesNotExist", "ScaleAmount")

        with pytest.raises(OperationError, match="no analysis `ScaleAmount`"):
            ops.add_node(ANALYSIS_ID, {"analysis": "ScaleAmount"}, name="nope")

        # When every registered analysis is restricted, missing_analysis avoids host-setup advice.
        editor.context[ANALYSES_ACCESS_KEY] = {
            "ScaleAmount": {"allow_groups": ["hr"]},
            "SummaryView": {"allow_groups": ["hr"]},
        }
        with _current(weakref.ref(editor)):
            all_hidden = check_analysis_config({"analysis": "DoesNotExist"}, {})
            assert all_hidden is not None
            assert "available to this session" in str(all_hidden)
            assert "build_routes" not in str(all_hidden)
    finally:
        editor.dispose()


def test_analysis_access_saved_dashboard_fails_closed(duck):
    from panel_flowdash.auth import Identity

    from lumen.flowdash import ANALYSES_ACCESS_KEY
    from lumen.flowdash.access import bind_identity

    sales_user = Identity("sam", groups=frozenset({"sales"}))
    admin = Identity("root", groups=frozenset({"admins"}))
    rules = {"ScaleAmount": {"allow_groups": ["hr"]}}

    author = FlowDash(
        components=COMPONENTS,
        notifications=False,
        context={ANALYSES_KEY: [ScaleAmount, SummaryView], ANALYSES_ACCESS_KEY: rules},
    )
    bind_source(author, duck, "data")
    bind_identity(author, admin, admin=True)
    try:
        a_ops = DashboardOps(author)
        a_ops.add_node(TABLE_ID, {"ref": "data", "table": "sales"}, name="sales")
        a_ops.add_node(ANALYSIS_ID, {"analysis": "ScaleAmount"}, name="restricted")
        a_ops.connect("sales.pipeline", "restricted.pipeline")
        a_ops.add_node(ANALYSIS_ID, {"analysis": "SummaryView"}, name="public")
        a_ops.connect("sales.pipeline", "public.pipeline")
        saved = author.export_dashboard()
    finally:
        author.dispose()

    viewer = FlowDash(
        components=COMPONENTS,
        notifications=False,
        context={ANALYSES_KEY: [ScaleAmount, SummaryView], ANALYSES_ACCESS_KEY: rules},
    )
    bind_source(viewer, duck, "data")
    bind_identity(viewer, sales_user)
    try:
        ops = DashboardOps(viewer)
        viewer.import_dashboard(saved)
        nodes = ops.preview()["nodes"]
        assert nodes["public"]["status"] == "ok"
        assert nodes["restricted"]["status"] in ("invalid", "failed")
        assert "no analysis `ScaleAmount`" in nodes["restricted"]["message"]
    finally:
        viewer.dispose()


def test_analysis_access_precedence_malformed_and_exact_keys():
    from panel_flowdash.auth import Identity

    from lumen.flowdash import ANALYSES_ACCESS_KEY, can_access_analysis
    from lumen.flowdash.access import parse_analysis_access

    hr_user = Identity("alice", groups=frozenset({"hr"}))
    denied_admin = Identity("blocked", groups=frozenset({"admins", "hr"}))
    admin = Identity("root", groups=frozenset({"admins"}))

    ctx = {
        ANALYSES_KEY: [ScaleAmount, SummaryView],
        ANALYSES_ACCESS_KEY: {"ScaleAmount": {"allow_groups": ["hr"], "deny_users": ["blocked"]}},
    }
    assert can_access_analysis("ScaleAmount", ctx, identity=hr_user)
    assert can_access_analysis("ScaleAmount", ctx, identity=admin, admin=True)
    assert not can_access_analysis("ScaleAmount", ctx, identity=denied_admin, admin=True)
    assert not can_access_analysis("ScaleAmount", ctx, identity=None, admin=True)
    assert can_access_analysis("SummaryView", ctx, identity=None)

    # Malformed raw context rules fail closed to admins-only.
    bad_ctx = {ANALYSES_KEY: [ScaleAmount], ANALYSES_ACCESS_KEY: {"ScaleAmount": {"allow_roles": ["hr"]}}}
    assert not can_access_analysis("ScaleAmount", bad_ctx, identity=hr_user)
    assert can_access_analysis("ScaleAmount", bad_ctx, identity=admin, admin=True)

    # Keys are matched verbatim without stripping, avoiding lookup mismatches.
    padded_rules = parse_analysis_access({" ScaleAmount": {"allow_groups": ["hr"]}})
    assert " ScaleAmount" in padded_rules and "ScaleAmount" not in padded_rules
    padded_ctx = {ANALYSES_KEY: {" ScaleAmount": ScaleAmount}, ANALYSES_ACCESS_KEY: padded_rules}
    assert not can_access_analysis(" ScaleAmount", padded_ctx, identity=Identity("sam"))
    assert can_access_analysis(" ScaleAmount", padded_ctx, identity=hr_user)


def test_bind_and_unbind_analysis_access(duck):
    from panel_flowdash.auth import Identity, Permission

    from lumen.flowdash import ANALYSES_ACCESS_KEY, can_access_analysis
    from lumen.flowdash.access import bind_identity

    sales_user = Identity("sam", groups=frozenset({"sales"}))
    editor, ops = _setup(duck, [])
    bind_identity(editor, sales_user)
    try:
        with pytest.raises(ValueError, match="Unknown key 'bad_key'"):
            bind_analysis(editor, ScaleAmount, access={"bad_key": ["hr"]})
        bind_analysis(editor, ScaleAmount, access=Permission.from_spec(allow_groups=["hr"]))
        assert not can_access_analysis("ScaleAmount", editor.context)
        bind_analysis(editor, ScaleAmount, access={"allow_groups": ["sales"]})
        assert can_access_analysis("ScaleAmount", editor.context)
        ops.add_node(ANALYSIS_ID, {"analysis": "ScaleAmount"}, name="bound")
        ops.connect("sales.pipeline", "bound.pipeline")
        assert _component(ops, "bound")._error is None
        bind_analysis(editor, ScaleAmount, access={"allow_groups": ["hr"]})
        assert "no analysis `ScaleAmount`" in (_component(ops, "bound")._error or "")
        unbind_analysis(editor, "ScaleAmount")
        assert "ScaleAmount" not in editor.context[ANALYSES_ACCESS_KEY]
    finally:
        editor.dispose()


def test_build_routes_analysis_access_and_unknown_key_warning(tmp_path, caplog):
    import logging

    from panel_flowdash.auth import Identity, Permission

    from lumen.flowdash import ANALYSES_ACCESS_KEY, can_access_analysis

    hr_user = Identity("alice", groups=frozenset({"hr"}))
    sales_user = Identity("sam", groups=frozenset({"sales"}))

    csv = tmp_path / "sales.csv"
    csv.write_text("category,amount\nA,10\nB,20\n")
    with pytest.raises(ValueError, match="Invalid access rule for analysis 'ScaleAmount'"):
        build_routes(
            [str(csv)],
            db_path=tmp_path / "bad.db",
            analyses=[ScaleAmount],
            analysis_access={"ScaleAmount": {"unknown": ["hr"]}},
        )

    with caplog.at_level(logging.WARNING, logger="lumen.flowdash.access"):
        routes = build_routes(
            [str(csv)],
            db_path=tmp_path / "ok.db",
            analyses=[ScaleAmount, SummaryView],
            analysis_access={
                "ScaleAmount": {"allow_groups": ["hr"]},
                "ScaleAmont": {"allow_groups": ["hr"]},
            },
        )
    assert any("ScaleAmont" in rec.getMessage() for rec in caplog.records)
    app = routes["/"]()
    try:
        stored = app.editor.context[ANALYSES_ACCESS_KEY]
        assert stored == {"ScaleAmount": Permission.from_spec(allow_groups=["hr"])}
        assert not can_access_analysis("ScaleAmount", app.editor.context, identity=sales_user)
        assert can_access_analysis("ScaleAmount", app.editor.context, identity=hr_user)
        assert can_access_analysis("SummaryView", app.editor.context, identity=sales_user)
    finally:
        app.editor.dispose()


class CountCells(Analysis):
    """Count the cells of a domain object."""

    def __call__(self, cells: Cells, context):
        return pd.DataFrame({"cells": [cells.n_obs]})


class TotalFrame(Analysis):
    """Total the amounts of a DataFrame."""

    columns = ["amount"]

    def __call__(self, data: pd.DataFrame, context):
        return pd.DataFrame({"total": [data["amount"].sum()]})


def test_a_domain_object_leaves_the_analysis_on_its_own_untyped_output():
    spec = FlowDash(components=COMPONENTS, notifications=False).component_specs[ANALYSIS_ID]
    outputs = {p.name: p.type for p in spec.outputs}
    assert outputs["object"] is None and outputs["result"] is not None


def test_a_domain_object_output_is_wired_into_an_analysis_that_takes_it(duck):
    editor, ops = _setup(duck, [LoadCells, CountCells])
    try:
        ops.add_node(ANALYSIS_ID, {"analysis": "LoadCells"}, name="load")
        ops.connect("sales.pipeline", "load.pipeline")
        ops.add_node(ANALYSIS_ID, {"analysis": "CountCells"}, name="count")
        ops.connect("load.object", "count.pipeline")

        cells = _output(ops, "load", "object")
        assert isinstance(cells, Cells) and cells.n_obs == 3
        assert _output(ops, "load", "result") is None
        load = _component(ops, "load")
        assert load.__flowdash_preview__(output="object") == "LoadCells result (Cells)"
        assert load.__flowdash_preview__(output="result") is None

        count = _component(ops, "count")
        assert count._error is None
        assert _output(ops, "count", "data")["cells"].tolist() == [3]
        assert _output(ops, "count", "object") is None
        assert count.__flowdash_preview__(output="object") is None
    finally:
        editor.dispose()


def test_a_frame_output_is_wired_into_an_analysis_that_takes_a_frame(duck):
    editor, ops = _setup(duck, [TopByColumn, TotalFrame])
    try:
        ops.add_node(ANALYSIS_ID, {"analysis": "TopByColumn", "params": {"column": "amount", "top_n": 2}}, name="top")
        ops.connect("sales.pipeline", "top.pipeline")
        ops.add_node(ANALYSIS_ID, {"analysis": "TotalFrame"}, name="total")
        ops.connect("top.data", "total.pipeline")

        total = _component(ops, "total")
        assert total._error is None and isinstance(total.pipeline, Pipeline)
        assert _output(ops, "total", "data")["total"].tolist() == [30]
    finally:
        editor.dispose()


def test_an_unconnected_analysis_is_waiting_for_its_pipeline(duck):
    from lumen.agent._graph import input_status

    editor, ops = _setup(duck, [CountCells])
    try:
        ops.add_node(ANALYSIS_ID, {"analysis": "CountCells"}, name="count")
        assert input_status(ops, "count") == "input pipeline is not connected, so it shows nothing"
    finally:
        editor.dispose()


def test_a_data_edge_into_the_pipeline_input_still_delivers_a_pipeline_with_its_filter_columns(duck):
    editor, ops = _setup(duck, [TopByColumn])
    try:
        ops.add_node(ANALYSIS_ID, {"analysis": "TopByColumn", "params": {"column": "amount", "top_n": 2}}, name="top")
        ops.connect("sales.pipeline", "top.pipeline")
        ops.add_node(ANALYSIS_ID, {"analysis": "TopByColumn", "params": {"column": "amount", "top_n": 1}}, name="again")
        ops.connect("top.data", "again.pipeline")

        again = _component(ops, "again")
        assert isinstance(again.pipeline, Pipeline)
        assert list(again.__flowdash_columns__()) == ["category", "amount"]
    finally:
        editor.dispose()


def test_the_config_check_refuses_an_input_the_analysis_does_not_take(duck, monkeypatch):
    editor, ops = _setup(duck, [CountCells, TotalFrame])
    try:
        monkeypatch.setattr("lumen.flowdash.analysis.dashboard_context", lambda: editor.context)
        sales = _output(ops, "sales", "pipeline")
        diag = check_analysis_config({"analysis": "CountCells"}, {"pipeline": sales})
        assert diag is not None and "takes a Cells, not a Lumen pipeline" in str(diag)
        assert check_analysis_config({"analysis": "CountCells"}, {"pipeline": Cells(2)}) is None

        diag = check_analysis_config({"analysis": "TotalFrame"}, {"pipeline": Cells(2)})
        assert diag is not None and "takes DataFrame, got Cells" in str(diag)
        diag = check_analysis_config({"analysis": "TotalFrame"}, {"pipeline": pd.DataFrame({"x": [1]})})
        assert diag is not None and "'amount'" in str(diag)
        assert check_analysis_config({"analysis": "TotalFrame"}, {"pipeline": pd.DataFrame({"amount": [1]})}) is None
    finally:
        editor.dispose()


def test_blocking_analysis_coroutine_leaves_other_coroutines_running():
    import threading
    import time

    from lumen.flowdash.analysis import _run_coroutine_sync
    from lumen.util import run_sync

    release = threading.Event()

    async def blocking():
        # User code blocking the loop it runs on rather than awaiting
        release.wait(5)

    async def quick():
        return 1

    try:
        with pytest.raises(TimeoutError):
            _run_coroutine_sync(blocking(), 0.2)
        begin = time.monotonic()
        assert _run_coroutine_sync(quick(), 1) == 1
        assert run_sync(quick(), 1) == 1
        assert time.monotonic() - begin < 0.5
    finally:
        release.set()


async def test_a_served_analysis_runs_off_the_event_loop_and_the_assistant_waits_for_it(duck, monkeypatch):
    import threading

    from lumen.agent import _graph
    from lumen.flowdash import (
        analysis as flowdash_analysis, nodes as flowdash_nodes,
    )

    threads = []
    run_analysis_ = flowdash_analysis.run_analysis

    def recording(*args, **kwargs):
        threads.append(threading.get_ident())
        return run_analysis_(*args, **kwargs)

    monkeypatch.setattr(flowdash_analysis, "run_analysis", recording)
    monkeypatch.setattr(flowdash_nodes, "_in_served_session", lambda: True)
    editor, ops = _setup(duck, [ScaleAmount])
    try:
        ops.add_node(ANALYSIS_ID, {"analysis": "ScaleAmount", "params": {"factor": 3.0}}, name="scaled")
        ops.connect("sales.pipeline", "scaled.pipeline")
        node = _component(ops, "scaled")
        assert node._resolving is not None
        await _graph.settled(ops, "scaled")
        assert sorted(_output(ops, "scaled", "data")["scaled"].tolist()) == [15.0, 30.0, 60.0]
        assert threads and threading.get_ident() not in threads

        ops.set_config("scaled", {"params": {"factor": 1.0}})
        ops.set_config("scaled", {"params": {"factor": 2.0}})
        await _graph.settled(ops, "scaled")
        assert sorted(_output(ops, "scaled", "data")["scaled"].tolist()) == [10.0, 20.0, 40.0]
    finally:
        editor.dispose()
