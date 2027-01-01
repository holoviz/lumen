import asyncio
import base64
import json
import re
import subprocess
import sys
import threading
import time
import warnings

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pandas as pd
import panel as pn
import pytest

try:
    import lumen.notebook  # noqa
except ModuleNotFoundError:
    pytest.skip("lumen.notebook could not be imported, skipping tests.", allow_module_level=True)

from panel.config import panel_extension
from panel.tests.util import async_wait_until
from panel.ui import Card
from panel.util import edit_readonly
from pydantic_ai.messages import (
    ModelResponse, TextPart, ToolCallPart, UserPromptPart,
)
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.test import TestModel as OfflineModel

import lumen.notebook._charts as charts_module
import lumen.notebook.answer as answer_module

from lumen.config import SOURCE_TABLE_SEPARATOR
from lumen.data.sharing import sharing
from lumen.filters.base import ConstantFilter
from lumen.notebook._bridge import (
    _LOOP_LOCK, _after_fork, _loop, _run, _StatusLine,
)
from lumen.notebook.answer import (
    Answer, _env_model, _resolve, _row_cap_hit, _type_identity, aask, ask,
    chat, clear_cache, configure,
)
from lumen.notebook.export import _records, _table_files, _write_table_files
from lumen.notebook.testing import MissingRecording, ReplayModel, record
from lumen.pipeline import Pipeline
from lumen.sources.data import read
from lumen.tests.notebook._scripted import Scripted
from lumen.tests.utils import Polygon, gpd
from lumen.transforms.sql import SQLLimit
from lumen.views.base import VegaLiteView, hvPlotView


def _sql(query, name="totals", table="tiny"):
    return [
        [ToolCallPart("describe_table", {"table": table})],
        [ToolCallPart("add_sql", {"source": "data", "name": name, "sql": query})],
    ]


@pytest.fixture
def model():
    return OfflineModel(call_tools=[], custom_output_text="Three rows.")


@pytest.fixture
def frame_source():
    return read({"tiny": pd.DataFrame({"category": ["A", "B", "A"], "value": [10.5, 20.0, 7.5]})})


async def test_aask_answers_with_sql_and_text(frame_source):
    model = Scripted(*_sql("SELECT SUM(value) AS total FROM tiny"), [TextPart("38.")])
    answer = await aask(frame_source, "Total value?", llm=model.model)
    assert answer.value == "38." and answer.pipeline.data.iloc[0, 0] == 38
    assert answer.source is frame_source and answer.status == "success"
    assert answer.view is None and answer.spec is None


@pytest.mark.parametrize("notifications", [False, True])
def test_a_chart_that_fails_to_draw_shows_its_error_in_the_card(chart_answer, notifications):
    with (
        patch.object(VegaLiteView, "get_panel", side_effect=ValueError("bad encoding")),
        pn.config.set(notifications=notifications),
    ):
        chart = chart_answer.__panel__()[1]
    assert chart.title == "The chart could not be drawn" and "bad encoding" in chart.object


async def test_provider_failure_is_retryable(frame_source):
    model = Scripted(RuntimeError("provider down"), [TextPart("Three rows.")])
    answer = await frame_source.aask("Rows?", llm=model.model)
    assert answer.status == "error" and "provider down" in answer.error
    assert "Traceback" not in answer._text
    assert (await answer.aretry("Try again")).value == "Three rows."
    assert "provider down" in model.prompts[-1]


@pytest.fixture(autouse=True)
def fresh_settings(monkeypatch):
    """No test sees another's configure() call, environment or cached LLM."""
    monkeypatch.setattr(answer_module, "_settings", {"max_rows": 1_000_000, "llm": None, "cache": False})
    monkeypatch.delenv("LUMEN_AI_PROVIDER", raising=False)
    monkeypatch.delenv("LUMEN_AI_MODEL", raising=False)
    _env_model.cache_clear()
    clear_cache()
    yield
    _env_model.cache_clear()
    clear_cache()
    sharing.param.update(share="sample", mask_pii=False)


async def test_aask_without_a_provider_explains_the_options(frame_source):
    with patch("lumen.ai.llm.get_available_llm", return_value=None):
        with pytest.raises(RuntimeError, match=r"No LLM provider found\. Pass llm=lumen\.ai\.llm\.Kilo"):
            await aask(frame_source, "Total value?")


async def _ask_every_row(source):
    model = Scripted(*_sql("SELECT * FROM rows", "all_rows", "rows"), [TextPart("All rows.")])
    return await aask(source, "Show every row", llm=model.model)



@pytest.fixture
def ten_rows():
    return read({"rows": pd.DataFrame({"a": range(10)})})


def test_max_rows_does_not_treat_true_as_a_one_row_limit():
    with pytest.raises(ValueError, match="positive integer"):
        configure(max_rows=True)


async def test_max_rows_caps_the_answer_data_and_says_so(ten_rows):
    configure(max_rows=4)
    answer = await _ask_every_row(ten_rows)
    assert len(answer.pipeline.data) == 4
    assert answer.truncated_at == 4
    assert "stops at the first 4 rows" in answer._static_bundle(None)["text/html"]
    assert any("stops at the first 4 rows" in getattr(part, "object", "") for part in answer.__panel__())


async def test_no_note_below_the_cap(ten_rows):
    answer = await _ask_every_row(ten_rows)
    assert len(answer.pipeline.data) == 10
    assert answer.truncated_at is None and "stops at" not in answer._text


async def test_a_result_of_exactly_max_rows_is_not_reported_as_cut(ten_rows):
    configure(max_rows=10)
    answer = await _ask_every_row(ten_rows)
    assert len(answer.pipeline.data) == 10 and answer.truncated_at is None


def test_a_failing_cap_check_does_not_break_the_answer(ten_rows):
    pipeline = Pipeline(source=ten_rows, table="rows", sql_transforms=[SQLLimit(limit=10)])
    assert len(pipeline.data) == 10
    with patch.object(type(ten_rows), "get", side_effect=RuntimeError("warehouse down")):
        assert _row_cap_hit(pipeline) is None


def test_chart_spec_leaves_out_inline_data_at_any_depth():
    from lumen.notebook._card import _without_values

    spec = {"data": {"values": [1]}, "layer": [{"data": {"values": [2], "name": "x"}, "mark": "bar"}], "datasets": {"d": [3]}}
    assert _without_values(spec) == {"data": {}, "layer": [{"data": {"name": "x"}, "mark": "bar"}]}


async def test_max_rows_none_returns_every_row(ten_rows):
    configure(max_rows=4)
    configure(max_rows=None)
    answer = await _ask_every_row(ten_rows)
    assert len(answer.pipeline.data) == 10


def test_resolve_plain_pipeline_limits_to_its_table(frame_source):
    pipeline = Pipeline(source=frame_source, table="tiny")
    source, visible = _resolve(pipeline)
    assert source is frame_source
    assert visible == {f"{frame_source.name}{SOURCE_TABLE_SEPARATOR}tiny"}


def test_resolve_filtered_pipeline_queries_only_its_rows(frame_source):
    pipeline = Pipeline(source=frame_source, table="tiny", filters=[ConstantFilter(field="category", value="A")])
    source, visible = _resolve(pipeline)
    assert visible is None
    assert source.get_tables() == ["tiny"]
    assert sorted(source.get("tiny")["value"]) == [7.5, 10.5]
    assert _resolve(pipeline)[0] is source


async def test_a_question_after_a_filter_change_reads_the_new_rows(frame_source):
    pipeline = Pipeline(source=frame_source, table="tiny", filters=[ConstantFilter(field="category", value="A")])
    model = Scripted(*([*_sql("SELECT * FROM tiny"), [TextPart("Rows.")]] * 2))
    first = await pipeline.aask("Rows?", llm=model.model)
    pipeline.filters[0].value = "B"
    second = await pipeline.aask("Rows?", llm=model.model)
    assert second.data["category"].tolist() == ["B"]
    assert len(first.data) == 2


def test_table_change_rebuilds_the_filtered_source():
    source = read({
        "tiny": pd.DataFrame({"category": ["A", "B"], "value": [1, 2]}),
        "other": pd.DataFrame({"category": ["A", "A"], "value": [3, 4]}),
    })
    pipeline = Pipeline(source=source, table="tiny", filters=[ConstantFilter(field="category", value="A")])
    first, _ = _resolve(pipeline)
    pipeline.table = "other"
    second, _ = _resolve(pipeline)
    assert second is not first and first._mirrors == []
    assert second.get_tables() == ["other"]
    assert sorted(second.get("other")["value"]) == [3, 4]


def test_ask_without_a_running_loop(model, frame_source):
    answer = ask(frame_source, "How many rows?", llm=model)
    assert answer.value == "Three rows."


def test_ask_errors_do_not_chain_the_loop_check(frame_source):
    with patch("lumen.notebook.answer._aask_messages", side_effect=ValueError("boom")):
        with pytest.raises(ValueError) as info:
            ask(frame_source, "q")
    assert info.value.__context__ is None


async def test_sync_and_async_ask_share_one_loop(frame_source):
    loops = []

    async def reply(messages, info):
        loops.append(asyncio.get_running_loop())
        return ModelResponse(parts=[TextPart("Three rows.")])

    model = FunctionModel(reply)
    ask(frame_source, "Rows?", llm=model)
    await aask(frame_source, "Rows?", llm=model)
    assert loops == [_loop(), _loop()]


def test_ask_from_lumens_loop_raises_instead_of_deadlocking(frame_source):
    async def nested():
        ask(frame_source, "q")

    with pytest.raises(RuntimeError, match="await aask"):
        asyncio.run_coroutine_threadsafe(nested(), _loop()).result(timeout=5)


def test_fork_resets_the_loop_and_caches(frame_source):
    loop = _loop()
    answer_module._answer_cache["q"] = Answer(source=frame_source)
    _LOOP_LOCK.acquire()  # as the before-fork hook does
    _after_fork()
    assert not answer_module._answer_cache
    assert _loop() is not loop
    loop.call_soon_threadsafe(loop.stop)


def test_interrupting_sync_ask_cancels_the_question(frame_source):
    future = MagicMock()
    with patch("lumen.notebook.answer._aask_messages", new=MagicMock()), \
            patch("lumen.notebook._bridge.asyncio.run_coroutine_threadsafe", return_value=future), \
            patch("lumen.notebook._bridge.wait_for_futures", side_effect=KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            ask(frame_source, "q")
    future.cancel.assert_called_once()


def test_answer_html_escapes_html_in_the_answer():
    html = Answer(value="Hi <script>alert(1)</script>")._static_bundle(None)["text/html"]
    assert "<script>" not in html


async def test_ask_inside_a_running_loop(model, frame_source):
    answer = ask(frame_source, "How many rows?", llm=model)
    assert answer.value == "Three rows."


async def test_source_and_pipeline_methods_delegate(frame_source):
    pipeline = Pipeline(source=frame_source, table="tiny")
    with patch("lumen.notebook.answer.ask") as sync_ask, patch("lumen.notebook.answer.aask", new_callable=AsyncMock) as async_ask:
        frame_source.ask("q", llm="x", returns=int)
        pipeline.ask("q")
        await frame_source.aask("q")
        await pipeline.aask("q", llm="x")
    assert [c.args[0] for c in sync_ask.call_args_list] == [frame_source, pipeline]
    assert sync_ask.call_args_list[0].kwargs == {"llm": "x", "returns": int}
    assert [c.args[0] for c in async_ask.call_args_list] == [frame_source, pipeline]


def test_core_imports_do_not_load_lumen_ai():
    code = (
        "import sys, lumen, lumen.sources, lumen.pipeline; "
        "assert not {'lumen.ai', 'lumen.notebook'} & set(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.fixture
def chart_answer(frame_source):
    view = VegaLiteView(
        pipeline=Pipeline(source=frame_source, table="tiny"),
        spec={"mark": "bar", "encoding": {
            "x": {"field": "category", "type": "nominal"},
            "y": {"field": "value", "type": "quantitative"},
        }},
    )
    return Answer(
        question="Value by category?", value="**B** is largest.\nA is second.",
        sql="SELECT * FROM tiny", spec=view.spec, view=view, status="success",
    )


def test_answer_code_rebuilds_the_chart_without_an_llm(chart_answer):
    namespace = {}
    exec(chart_answer.code, namespace)
    view = namespace["view"]
    assert view.spec["mark"] == "bar"
    pd.testing.assert_frame_equal(view.pipeline.data, chart_answer.view.pipeline.data)


async def test_answer_code_rebuilds_the_queried_data(frame_source):
    model = Scripted(*_sql("SELECT SUM(value) AS total FROM tiny"), [TextPart("38.")])
    answer = await aask(frame_source, "Total value?", llm=model.model)
    namespace = {}
    exec(answer.code, namespace)
    assert namespace["pipeline"].data.iloc[0, 0] == 38.0


async def test_answer_export_keeps_large_data_out_of_the_script(tmp_path):
    big = read({"big": pd.DataFrame({"category": ["A", "B"] * 1000, "value": range(2000)})})
    model = Scripted(*_sql("SELECT category, SUM(value) AS total FROM big GROUP BY category", table="big"), [TextPart("Done.")])
    answer = await aask(big, "Total per category?", llm=model.model)
    script = answer.export(tmp_path / "out")

    assert script.stat().st_size < 5_000
    assert sorted(p.name for p in (tmp_path / "out" / "data").iterdir()) == ["big.parquet", "totals.parquet"]
    code = (
        "import runpy, sys; g = runpy.run_path(sys.argv[1]); "
        "print(sorted(map(tuple, g['pipeline'].data.values.tolist())))"
    )
    run = subprocess.run([sys.executable, "-c", code, str(script)], cwd=tmp_path, capture_output=True, text=True, check=True)
    expected = sorted(map(tuple, answer.pipeline.data.values.tolist()))
    assert run.stdout.strip() == str(expected)


def test_answer_export_rebuilds_a_chart(chart_answer, tmp_path):
    script = chart_answer.export(tmp_path)
    code = "import runpy, sys; g = runpy.run_path(sys.argv[1]); print(g['view'].spec['mark'], len(g['view'].pipeline.data))"
    run = subprocess.run([sys.executable, "-c", code, str(script)], cwd=tmp_path.parent, capture_output=True, text=True, check=True)
    assert run.stdout.strip() == "bar 3"


def test_answer_export_needs_data():
    with pytest.raises(ValueError, match="no chart or data"):
        Answer(question="q", value="Hi", status="success").export("unused")


def test_answer_export_refuses_a_spec_it_cannot_write(tmp_path):
    from lumen.pipeline import Pipeline
    from lumen.views.base import hvPlotView

    pipeline = Pipeline(source=read({"tiny": pd.DataFrame({"x": [1, 2], "y": [3, 4]})}), table="tiny")
    view = hvPlotView(pipeline=pipeline, kind="line", x="x", y="y", xlim=(pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-05")))
    answer = Answer(question="q", status="success", pipeline=pipeline, view=view)
    with pytest.raises(ValueError, match="cannot be exported"):
        answer.export(tmp_path)


def test_answer_export_refused_leaves_a_previous_export_intact(tmp_path):
    from lumen.pipeline import Pipeline
    from lumen.views.base import hvPlotView

    def answer(values, **limits):
        pipeline = Pipeline(source=read({"tiny": pd.DataFrame({"x": [1, 2], "y": values})}), table="tiny")
        view = hvPlotView(pipeline=pipeline, kind="line", x="x", y="y", **limits)
        return Answer(question="q", status="success", pipeline=pipeline, view=view)

    script = answer([1, 2]).export(tmp_path)
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    with pytest.raises(ValueError, match="cannot be exported"):
        answer([300, 400], xlim=(pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-05"))).export(tmp_path)

    assert {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == before
    code = "import runpy, sys; g = runpy.run_path(sys.argv[1]); print(g['view'].pipeline.data['y'].tolist())"
    run = subprocess.run([sys.executable, "-c", code, str(script)], cwd=tmp_path, capture_output=True, text=True, check=True)
    assert run.stdout.strip() == "[1, 2]"


def test_answer_code_is_empty_without_data():
    assert Answer(question="q", value="Hi", status="success").code == ""


def test_answer_repr_is_one_line(chart_answer):
    assert repr(chart_answer) == "Answer(status='success', value='**B** is largest.')"


def test_answer_static_bundle_outside_a_kernel(chart_answer):
    bundle = chart_answer._repr_mimebundle_()
    assert bundle["text/markdown"].startswith(
        '<div class="tex2jax_ignore mathjax_ignore"><p><strong>B</strong> is largest.&#10;A is second.</p>&#10;</div>'
        "\n\n```sql\nSELECT * FROM tiny\n```\n\n```json\n"
    )
    spec = bundle["application/vnd.vegalite.v5+json"]
    assert spec["data"]["values"][0] == {"category": "A", "value": 10.5}
    assert base64.b64decode(bundle["image/png"]).startswith(b"\x89PNG")
    html = bundle["text/html"]
    assert "<strong>B</strong> is largest." in html
    assert f'src="data:image/png;base64,{bundle["image/png"]}" width="600"' in html
    assert "<details><summary>SQL</summary><pre><code>SELECT * FROM tiny</code></pre></details>" in html
    assert "<details><summary>Spec</summary><pre><code>{" in html


def test_answer_static_spec_sends_missing_values_as_null():
    source = read({"fuels": pd.DataFrame({"year": [1900, 1950], "coal": [1.0, 2.0], "gas": [float("nan"), 3.0]})})
    view = VegaLiteView(pipeline=Pipeline(source=source, table="fuels"), spec={"mark": "area", "encoding": {
        "x": {"field": "year", "type": "quantitative"}, "y": {"field": "gas", "type": "quantitative"},
    }})
    answer = Answer(question="?", spec=view.spec, view=view, status="success")
    spec = answer._chart_bundle()["application/vnd.vegalite.v5+json"]
    # Strict JSON, which a kernel message and the Vega stack both need
    json.dumps(spec, allow_nan=False)
    assert [row["gas"] for row in spec["data"]["values"]] == [None, 3.0]


def test_answer_static_spec_keeps_data_given_by_url(frame_source):
    url = {"url": "https://cdn.jsdelivr.net/npm/vega-datasets@2/data/cars.json"}
    view = VegaLiteView(
        pipeline=Pipeline(source=frame_source, table="tiny"),
        spec={"data": url, "mark": "point", "encoding": {"x": {"field": "Horsepower", "type": "quantitative"}}},
    )
    answer = Answer(question="q", value="v", spec=view.spec, view=view, status="success")
    assert answer._vega_lite_spec()["data"] == url


def test_answer_chart_label_reads_a_title_object(chart_answer):
    chart_answer.view.spec = dict(chart_answer.view.spec, title={"text": "Value by category"})
    chart_answer.spec = chart_answer.view.spec
    assert chart_answer._chart_bundle()["text/plain"] == "<Vega-Lite chart: Value by category>"


def test_answer_static_bundle_without_a_chart():
    answer = Answer(question="q", value="Three rows.", status="success")
    bundle = answer._repr_mimebundle_()
    assert set(bundle) == {"text/plain", "text/markdown", "text/html"}
    assert bundle["text/html"] == '<div class="tex2jax_ignore mathjax_ignore"><p>Three rows.</p>&#10;</div>'


def test_answer_in_a_kernel_loads_the_extension_once(chart_answer):
    def load(*args):
        panel_extension._loaded_extensions.extend(args)

    with (
        patch("lumen.notebook._card._in_kernel", return_value=True),
        patch.object(panel_extension, "_loaded", True),
        patch.object(panel_extension, "_loaded_extensions", []),
        patch("lumen.notebook._card.pn.extension", side_effect=load) as extension,
        patch.object(type(chart_answer.__panel__()), "_repr_mimebundle_", return_value=({"text/html": "card"}, {})),
    ):
        assert chart_answer._repr_mimebundle_() == ({"text/html": "card"}, {})
        chart_answer._repr_mimebundle_()
    extension.assert_called_once_with("vega", "codeeditor")


def test_answer_falls_back_to_separate_outputs_when_panel_cannot_render(chart_answer):
    pytest.importorskip("IPython")
    with (
        patch("lumen.notebook._card._in_kernel", return_value=True),
        patch.object(panel_extension, "_loaded_extensions", ["vega", "codeeditor"]),
        patch.object(type(chart_answer.__panel__()), "_repr_mimebundle_", side_effect=ImportError("jupyter_bokeh")),
        patch("IPython.display.display") as display,
    ):
        last = chart_answer._repr_mimebundle_()
    (text,), (chart,) = (c.args for c in display.call_args_list)
    assert "<strong>B</strong> is largest." in text["text/markdown"]
    assert text["text/markdown"] == text["text/html"]
    # Its own output, so front-ends draw it as interactive Vega-Lite
    assert chart["application/vnd.vegalite.v5+json"]["mark"] == "bar"
    assert "image/png" in chart
    assert "SELECT * FROM tiny" in last["text/html"]


def test_answer_card_has_answer_chart_and_collapsed_sql(chart_answer):
    card = chart_answer.__panel__()
    assert card is chart_answer.__panel__()
    text, _chart, ask_box, sql, spec = card
    assert text.object.startswith("**B** is largest.")
    assert not ask_box.visible
    assert sql.collapsed and "SELECT * FROM tiny" in sql[0].object
    assert spec.title == "Spec" and spec.collapsed
    code = spec[0].object
    assert code.startswith("```json\n")
    assert json.loads(code.removeprefix("```json\n").removesuffix("\n```"))["mark"] == "bar"


def test_with_spec_redraws_a_vega_lite_chart(chart_answer):
    edited = json.loads(chart_answer._chart_spec()[1])
    edited["mark"] = "line"
    redrawn = chart_answer.with_spec(json.dumps(edited))
    assert redrawn.spec["mark"] == "line" and redrawn.view is not chart_answer.view
    assert chart_answer.spec["mark"] == "bar"
    assert redrawn.sql == chart_answer.sql and redrawn.value == chart_answer.value


def test_with_spec_redraws_an_hvplot_chart(frame_source):
    pipeline = Pipeline(source=frame_source, table="tiny")
    view = hvPlotView(pipeline=pipeline, kind="bar", x="category", y="value")
    answer = Answer(question="?", status="success", pipeline=pipeline, view=view)
    redrawn = answer.with_spec(answer._chart_spec()[1].replace("kind: bar", "kind: scatter"))
    assert redrawn.view.kind == "scatter" and redrawn.view.pipeline is pipeline


def test_with_spec_rejects_what_is_not_a_spec(chart_answer):
    with pytest.raises(ValueError, match="mapping"):
        chart_answer.with_spec("- just\n- a list")
    with pytest.raises(ValueError, match="no chart"):
        Answer(question="?", status="success").with_spec({})


def test_edit_then_redraw_puts_the_edited_chart_in_the_card(chart_answer):
    card = chart_answer.__panel__()
    code, edit, editor, error, actions = card[-1]
    redraw, cancel = actions
    assert code.visible and edit.visible and not editor.visible and not actions.visible

    edit.clicks += 1
    assert editor.visible and actions.visible and not code.visible
    old_chart = card[1]
    editor.value = editor.value.replace('"bar"', '"point"')
    redraw.clicks += 1
    assert chart_answer.spec["mark"] == "point" and card[1] is not old_chart
    # Back to the code block, which now shows the redrawn spec
    assert code.visible and not editor.visible and '"point"' in code.object

    edit.clicks += 1
    editor.value = "{not: [valid"
    redraw.clicks += 1
    assert error.visible and editor.visible and chart_answer.spec["mark"] == "point"
    cancel.clicks += 1
    assert code.visible and not editor.visible and not error.visible


def test_answer_spec_leaves_out_the_data(chart_answer):
    chart_answer.spec = dict(chart_answer.spec, data={"values": [{"category": "A"}] * 1000})
    language, text = chart_answer._chart_spec()
    assert language == "json" and "values" not in text


def test_answer_spec_of_an_hvplot_chart_is_its_yaml(frame_source):
    pipeline = Pipeline(source=frame_source, table="tiny")
    view = hvPlotView(pipeline=pipeline, kind="bar", x="category", y="value")
    language, text = Answer(question="?", status="success", pipeline=pipeline, view=view)._chart_spec()
    assert language == "yaml" and "kind: bar" in text and "pipeline" not in text


def test_answer_spec_of_an_hvplot_chart_with_a_range_redraws(frame_source):
    pipeline = Pipeline(source=frame_source, table="tiny")
    view = hvPlotView(pipeline=pipeline, kind="bar", x="category", y="value", ylim=(0, 25))
    answer = Answer(question="?", status="success", pipeline=pipeline, view=view)
    redrawn = answer.with_spec(answer._chart_spec()[1])
    assert redrawn.view.kwargs["ylim"] == [0, 25]


def test_answer_chart_of_an_hvplot_answer_is_its_holoviews_object(frame_source):
    import holoviews as hv
    pipeline = Pipeline(source=frame_source, table="tiny")
    view = hvPlotView(pipeline=pipeline, kind="bar", x="category", y="value")
    chart = Answer(question="?", status="success", pipeline=pipeline, view=view).chart
    assert isinstance(chart, hv.Bars)
    assert list(chart.data["value"]) == [10.5, 20.0, 7.5]
    assert isinstance(chart + chart, hv.Layout)


@pytest.mark.parametrize("key, kind", [
    (None, "Chart"), ("layer", "LayerChart"), ("facet", "FacetChart"), ("hconcat", "HConcatChart"),
])
def test_answer_chart_of_a_vega_lite_answer_is_an_altair_chart(chart_answer, monkeypatch, key, kind):
    built = []

    class TopLevel:
        @classmethod
        def from_dict(cls, spec):
            built.append(spec)
            return cls()

    altair = type(sys)("altair")
    for name in ("Chart", "LayerChart", "FacetChart", "RepeatChart", "HConcatChart", "VConcatChart", "ConcatChart"):
        setattr(altair, name, type(name, (TopLevel,), {}))
    # Panel's Vega pane checks for altair charts through altair.api
    altair.api = type(sys)("altair.api")
    altair.api.TopLevelMixin = TopLevel
    monkeypatch.setitem(sys.modules, "altair", altair)
    layer = {"mark": "bar", "encoding": chart_answer.spec["encoding"]}
    spec = {None: chart_answer.spec, "layer": {"layer": [layer]}, "facet": {"facet": {"field": "category"}, "spec": layer},
            "hconcat": {"hconcat": [layer, layer]}}[key]
    chart_answer.view.spec = chart_answer.spec = spec
    assert type(chart_answer.chart).__name__ == kind
    assert built == [chart_answer.to_vega()]


def test_the_static_card_of_a_concatenated_chart_has_its_image(chart_answer):
    layer = {"mark": "bar", "encoding": chart_answer.spec["encoding"]}
    chart_answer.view.spec = chart_answer.spec = {"hconcat": [layer, layer]}
    html_card = chart_answer._static_bundle(chart_answer._chart_bundle())["text/html"]
    assert '<img src="data:image/png;base64,' in html_card and "width=" not in html_card


def test_answer_to_vega_sizes_only_the_views_that_take_a_size(chart_answer):
    assert (chart_answer.to_vega()["width"], chart_answer.to_vega()["height"]) == (600, 400)
    layer = {"mark": "bar", "encoding": chart_answer.spec["encoding"]}
    chart_answer.view.spec = chart_answer.spec = {"hconcat": [layer, layer]}
    assert "width" not in chart_answer.to_vega() and "height" not in chart_answer.to_vega()


def test_answer_chart_without_altair_says_how_to_get_it(chart_answer, monkeypatch):
    monkeypatch.setitem(sys.modules, "altair", None)
    with pytest.raises(ImportError, match="pip install altair"):
        _ = chart_answer.chart


def test_tweak_opens_an_hvplot_answer_with_its_settings(frame_source):
    view = hvPlotView(
        pipeline=Pipeline(source=frame_source, table="tiny"), kind="scatter",
        x="category", y="value", height=300, grid=True,
    )
    explorer = Answer(question="?", view=view, status="success").tweak()
    assert explorer.settings() == {"kind": "scatter", "x": "category", "y": ["value"], "height": 300}


def test_tweak_colours_points_by_the_answers_z(frame_source):
    view = hvPlotView(pipeline=Pipeline(source=frame_source, table="tiny"), kind="points", x="category", y="value", z="value")
    assert Answer(question="?", view=view, status="success").tweak().settings()["color"] == "value"


@pytest.mark.parametrize("mark, x, y, kind", [
    ("bar", "category", "value", "bar"),
    ({"type": "bar"}, "value", "category", "barh"),
    ("line", "category", "value", "line"),
])
def test_tweak_opens_a_vega_lite_answer_as_the_matching_kind(chart_answer, mark, x, y, kind):
    types = {"category": "nominal", "value": "quantitative"}
    chart_answer.view.spec = {"mark": mark, "encoding": {
        "x": {"field": x, "type": types[x]}, "y": {"field": y, "type": types[y]},
        "color": {"field": "category", "type": "nominal"},
    }}
    settings = chart_answer.tweak().settings()
    assert settings["kind"] == kind
    assert (settings["x"], settings["y"]) == ("category", ["value"])
    assert settings["by"] == ["category"]


def test_tweak_refuses_a_mark_hvplot_cannot_draw(chart_answer):
    chart_answer.view.spec = {"mark": "arc", "encoding": {"theta": {"field": "value", "type": "quantitative"}}}
    with pytest.raises(ValueError, match="cannot be tweaked"):
        chart_answer.tweak()


@pytest.mark.parametrize("encoding, extra", [
    ({"y": {"field": "value", "type": "quantitative", "aggregate": "mean"}}, {}),
    ({"x": {"field": "value", "type": "quantitative", "bin": True}}, {}),
    ({}, {"transform": [{"filter": "datum.value > 8"}]}),
])
def test_tweak_refuses_a_chart_that_reshapes_its_rows(chart_answer, encoding, extra):
    chart_answer.view.spec = {**chart_answer.view.spec, **extra,
                              "encoding": {**chart_answer.view.spec["encoding"], **encoding}}
    with pytest.raises(ValueError, match="aggregation in the query"):
        chart_answer.tweak()


def test_tweak_on_an_empty_result_says_so(frame_source):
    pipeline = Pipeline(source=frame_source.create_sql_expr_source({"none": "SELECT * FROM tiny WHERE value > 100"}), table="none")
    view = hvPlotView(pipeline=pipeline, kind="bar", x="category", y="value")
    with pytest.raises(ValueError, match="no rows"):
        Answer(question="?", view=view, status="success").tweak()


def test_tweak_without_a_chart_says_so(frame_source):
    with pytest.raises(ValueError, match="no chart to tweak"):
        Answer(question="?", value="Ten rows.", status="success").tweak()


def test_answer_to_vega_inlines_the_data(chart_answer):
    spec = chart_answer.to_vega()
    assert spec["mark"] == "bar"
    assert [row["value"] for row in spec["data"]["values"]] == [10.5, 20.0, 7.5]
    assert chart_answer.spec.get("data") is None


def test_answer_without_a_chart_has_no_chart_or_vega(frame_source):
    answer = Answer(question="?", value="Ten rows.", sql="SELECT 1", status="success")
    assert answer.chart is None
    with pytest.raises(ValueError, match="no Vega-Lite chart"):
        answer.to_vega()


def test_pn_panel_of_an_answer_is_its_card(chart_answer):
    assert pn.panel(chart_answer) is chart_answer.__panel__()


def test_answer_without_a_chart_has_no_spec(frame_source):
    answer = Answer(question="?", value="Ten rows.", sql="SELECT 1", status="success")
    assert answer._chart_spec() is None
    assert [part.title for part in answer.__panel__() if isinstance(part, Card)] == ["SQL"]
    assert "Spec" not in answer._static_bundle(None)["text/html"]


def test_answer_card_skips_empty_text(chart_answer):
    chart_answer.value = ""
    assert len(chart_answer.__panel__()) == 4


def test_importing_answer_does_not_load_the_panel_extension():
    code = (
        "import lumen.notebook.answer; from panel.config import panel_extension; "
        "assert not panel_extension._loaded"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_chat_ask_works_from_sync_code(frame_source, model):
    assert frame_source.chat(llm=model).ask("Rows?").value == "Three rows."


def test_answer_code_explains_joined_grids_cannot_be_rebuilt():
    xr = pytest.importorskip("xarray")
    pytest.importorskip("xarray_sql")
    grid = xr.Dataset({"temp": ("x", [1.0, 2.0])}, coords={"x": [0, 1]})
    source = read({"climate": grid, "tiny": pd.DataFrame({"x": [0]})})
    answer = Answer(source=source, pipeline=Pipeline(source=source, table="climate"))
    with pytest.raises(ValueError, match="joins xarray data"):
        _ = answer.code


async def test_answer_code_explains_joined_grids_after_a_chat_follow_up():
    xr = pytest.importorskip("xarray")
    pytest.importorskip("xarray_sql")
    grid = xr.Dataset({"temp": ("x", [1.0, 2.0])}, coords={"x": [0, 1]})
    source = read({"climate": grid, "tiny": pd.DataFrame({"x": [0]})})
    model = Scripted(
        *_sql("SELECT x, temp FROM climate", "temps", "climate"), [TextPart("Temperatures.")],
        *_sql("SELECT * FROM climate WHERE temp > 1", "warm", "climate"), [TextPart("Warm.")],
    )
    conversation = source.chat(llm=model.model)
    await conversation.aask("Temperatures?")
    follow_up = await conversation.aask("Only the warm ones")
    with pytest.raises(ValueError, match="joins xarray data"):
        _ = follow_up.code
    cells = json.loads(conversation.to_notebook())["cells"]
    assert [cell["cell_type"] for cell in cells] == ["code", "markdown", "markdown"]
    assert "Warm." in "".join(cells[-1]["source"])


class FakeShell:
    def __init__(self):
        self.next_inputs = []

    def set_next_input(self, text, replace=False):
        self.next_inputs.append((text, replace))


def test_to_cell_puts_the_code_in_the_next_cell(chart_answer):
    shell = FakeShell()
    with patch("lumen.notebook._data._in_kernel", return_value=True), patch("IPython.get_ipython", return_value=shell):
        chart_answer.to_cell()
    assert shell.next_inputs == [(chart_answer.code, False)]


def test_to_cell_needs_a_kernel(chart_answer):
    with pytest.raises(RuntimeError, match=r"answer\.code holds the code"):
        chart_answer.to_cell()


def test_to_cell_needs_code():
    with pytest.raises(ValueError, match="no chart or data"):
        Answer(question="?", status="success").to_cell()


class FakeHandle:
    def __init__(self):
        self.updates = []

    def update(self, obj, raw=False):
        self.updates.append(obj["text/plain"])


async def test_run_shows_the_current_step_in_place():
    handle = FakeHandle()

    async def question():
        answer_module.step_title_callback.get()("Generating SQL...")
        await asyncio.sleep(0.6)
        return "done"

    with patch("lumen.notebook._bridge._in_kernel", return_value=True), \
            patch("IPython.display.display", return_value=handle) as display:
        assert _run(question()) == "done"

    display.assert_called_once()
    assert any(text.startswith("Generating SQL (") for text in handle.updates)
    assert handle.updates[-1] == ""


async def test_run_cancels_the_question_on_interrupt():
    ended = []

    async def question():
        try:
            await asyncio.sleep(30)
        finally:
            ended.append(asyncio.current_task().cancelling())

    _loop()  # started once, on the first sync ask
    threads = threading.active_count()
    start = time.monotonic()
    with patch.object(_StatusLine, "show", side_effect=KeyboardInterrupt), pytest.raises(KeyboardInterrupt):
        _run(question())

    # The interrupt returns at once, and the task is cancelled on the loop
    assert time.monotonic() - start < 5
    await async_wait_until(lambda: ended == [1])
    # No thread was left behind; others from earlier tests may have ended meanwhile
    assert threading.active_count() <= threads


async def test_run_names_the_first_step_until_one_reports():
    handle = FakeHandle()

    async def revise():
        await asyncio.sleep(0.4)

    with patch("lumen.notebook._bridge._in_kernel", return_value=True), \
            patch("IPython.display.display", return_value=handle) as display:
        _run(revise(), "Revising the chart")

    assert display.call_args.args[0] == {"text/plain": "Revising the chart"}
    assert any(text.startswith("Revising the chart (") for text in handle.updates)


def _geo_answer(crs="EPSG:4326"):
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Point
    source = read({"places": gpd.GeoDataFrame({"n": ["a", "b"]}, geometry=[Point(13.4, 52.5), Point(2.3, 48.9)], crs=crs)})
    return Answer(question="?", status="success", pipeline=Pipeline(source=source, table="places"))


def test_answer_gdf_keeps_the_crs():
    gdf = _geo_answer().gdf
    assert gdf.crs.to_epsg() == 4326 and len(gdf) == 2


def test_answer_gdf_is_none_without_geometry(frame_source):
    assert Answer(question="?", status="success", pipeline=Pipeline(source=frame_source, table="tiny")).gdf is None


def test_answer_gdf_warns_once_when_lon_lat_has_no_crs():
    answer = _geo_answer(crs=None)
    with pytest.warns(UserWarning, match="looks like longitude and latitude"):
        assert answer.gdf.crs is None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert answer.gdf.crs is None


def _grid_answer(sql):
    xr = pytest.importorskip("xarray")
    pytest.importorskip("xarray_sql")
    import numpy as np
    grid = xr.Dataset(
        {"t": (("time", "lat", "lon"), np.arange(24.0).reshape(2, 3, 4))},
        coords={"time": [0, 1], "lat": [10.0, 20.0, 30.0], "lon": [0.0, 1.0, 2.0, 3.0]},
    )
    source = read({"t": grid})
    derived = source.create_sql_expr_source({"result": sql})
    return grid, Answer(question="?", status="success", pipeline=Pipeline(source=derived, table="result"))


def test_answer_ds_is_the_gridded_result():
    grid, answer = _grid_answer("SELECT lat, lon, AVG(t) AS t FROM t GROUP BY lat, lon")
    ds = answer.ds
    assert dict(ds.sizes) == {"lat": 3, "lon": 4}
    assert (ds.t.transpose("lat", "lon").sortby(["lat", "lon"]).values == grid.t.mean("time").values).all()


def test_answer_ds_is_none_for_tables(frame_source):
    assert Answer(question="?", status="success", pipeline=Pipeline(source=frame_source, table="tiny")).ds is None


@pytest.mark.parametrize("suffix", [".parquet", ".geojson", ".gpkg"])
def test_to_file_writes_geometry_with_its_crs(tmp_path, suffix):
    gpd = pytest.importorskip("geopandas")
    path = _geo_answer().to_file(tmp_path / f"places{suffix}")
    back = gpd.read_parquet(path) if suffix == ".parquet" else gpd.read_file(path)
    assert back.crs.to_epsg() == 4326 and list(back["n"]) == ["a", "b"]


def test_to_file_refuses_to_overwrite_unless_asked(tmp_path, frame_source):
    answer = Answer(question="?", status="success", pipeline=Pipeline(source=frame_source, table="tiny"))
    path = answer.to_file(tmp_path / "t.csv")
    with pytest.raises(FileExistsError, match="overwrite=True"):
        answer.to_file(path)
    assert answer.to_file(path, overwrite=True) == path


def test_to_file_warns_when_the_data_was_cut_at_max_rows(tmp_path, frame_source):
    answer = Answer(question="?", status="success", pipeline=Pipeline(source=frame_source, table="tiny"), truncated_at=2)
    with pytest.warns(UserWarning, match="first 2 rows"):
        answer.to_file(tmp_path / "t.csv")


def test_to_file_writes_a_table(tmp_path, frame_source):
    answer = Answer(question="?", status="success", pipeline=Pipeline(source=frame_source, table="tiny"))
    assert len(pd.read_csv(answer.to_file(tmp_path / "t.csv"))) == 3
    assert len(pd.read_parquet(answer.to_file(tmp_path / "t.parquet"))) == 3
    with pytest.raises(ValueError, match="hold geometry"):
        answer.to_file(tmp_path / "t.geojson")
    with pytest.raises(ValueError, match="hold grids"):
        answer.to_file(tmp_path / "t.zarr")
    with pytest.raises(ValueError, match=r"Cannot write '\.xlsx'"):
        answer.to_file(tmp_path / "t.xlsx")


@pytest.mark.parametrize("suffix", [".zarr", ".nc"])
def test_to_file_writes_a_grid(tmp_path, suffix):
    xr = pytest.importorskip("xarray")
    pytest.importorskip("zarr" if suffix == ".zarr" else "netCDF4")
    _, answer = _grid_answer("SELECT lat, lon, AVG(t) AS t FROM t GROUP BY lat, lon")
    path = answer.to_file(tmp_path / f"g{suffix}")
    back = xr.open_zarr(path, consolidated=False) if suffix == ".zarr" else xr.open_dataset(path)
    assert dict(back.sizes) == {"lat": 3, "lon": 4}


@pytest.mark.parametrize("crs", ["EPSG:4326", "EPSG:3857"])
def test_a_map_answer_gets_a_static_geoshape(crs):
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Point
    points = gpd.GeoDataFrame({"v": [1.0, 2.0]}, geometry=[Point(13.4, 52.5), Point(2.3, 48.9)], crs="EPSG:4326").to_crs(crs)
    answer = Answer(question="Where?", status="success", pipeline=Pipeline(source=read({"pts": points}), table="pts"))
    bundle = answer._chart_bundle()
    spec = bundle["application/vnd.vegalite.v5+json"]
    assert spec["mark"]["type"] == "geoshape" and spec["encoding"]["color"]["field"] == "properties.v"
    assert spec["encoding"]["color"]["title"] == "v"
    lon, lat = spec["data"]["values"][0]["geometry"]["coordinates"]
    # Back in longitude and latitude, whatever CRS the answer came in
    assert abs(lon - 13.4) < 1e-6 and abs(lat - 52.5) < 1e-6
    assert base64.b64decode(bundle["image/png"])[:4] == b"\x89PNG"


def test_map_uses_lonboard_when_installed():
    pytest.importorskip("lonboard")
    assert type(_geo_answer().map()).__name__ == "Map"


def test_map_falls_back_to_hvplot_on_a_basemap(monkeypatch):
    pytest.importorskip("geoviews")
    import importlib.util
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "lonboard" else real(name, *a))
    plot = _geo_answer().map()
    assert any("Tiles" in type(el).__name__ or "WMTS" in type(el).__name__ for el in plot)


def test_map_needs_geometry(frame_source):
    with pytest.raises(ValueError, match="no geometry to map"):
        Answer(question="?", status="success", pipeline=Pipeline(source=frame_source, table="tiny")).map()


def test_answer_ds_has_sorted_coordinates():
    _, answer = _grid_answer("SELECT lat, lon, AVG(t) AS t FROM t GROUP BY lat, lon ORDER BY lat DESC, lon DESC")
    ds = answer.ds
    assert list(ds.lat.values) == [10.0, 20.0, 30.0] and list(ds.lon.values) == [0.0, 1.0, 2.0, 3.0]


@pytest.mark.parametrize("responsive", [True, False])
def test_card_gives_a_responsive_plot_a_height(frame_source, responsive):
    pipeline = Pipeline(source=frame_source, table="tiny")
    view = hvPlotView(pipeline=pipeline, kind="bar", x="category", y="value", responsive=responsive)
    card = Answer(question="?", status="success", pipeline=pipeline, view=view).__panel__()
    assert (card[0].min_height == 400) is responsive


def _answer_over(data, sql):
    source = read(data)
    pipeline = Pipeline(source=source.create_sql_expr_source({"result": sql}), table="result")
    return Answer(question="?", status="success", source=source, sql=sql, pipeline=pipeline)


def test_answer_data_is_pandas_for_pandas_input(frame_source):
    answer = _answer_over({"t": pd.DataFrame({"a": [1, 2]})}, "SELECT a FROM t")
    assert isinstance(answer.data, pd.DataFrame) and answer.data.a.tolist() == [1, 2]


def test_answer_data_is_polars_for_polars_input():
    pl = pytest.importorskip("polars")
    answer = _answer_over(pl.DataFrame({"a": [1, 2]}), "SELECT a * 2 AS b FROM data")
    assert isinstance(answer.data, pl.DataFrame) and answer.data["b"].to_list() == [2, 4]


def test_answer_data_in_polars_does_not_rerun_the_answers_pipeline():
    pl = pytest.importorskip("polars")
    answer = _answer_over(pl.DataFrame({"a": [1, 2]}), "SELECT a FROM data")
    assert len(answer.pipeline.data) == 2
    events = []
    answer.pipeline.param.watch(events.append, "data")
    answer.pipeline.source.param.watch(events.append, ["dataframe_backend", "cache_data"])
    assert isinstance(answer.data, pl.DataFrame)
    assert events == []
    assert answer.pipeline.source.dataframe_backend != "polars"


def test_reading_answer_data_leaves_no_watchers_on_the_source():
    pl = pytest.importorskip("polars")
    answer = _answer_over(pl.DataFrame({"a": [1, 2]}), "SELECT a FROM data")
    source = answer.pipeline.source
    def watchers():
        return sum(len(ws) for kinds in source.param.watchers.values() for ws in kinds.values())

    before = watchers()
    for _ in range(5):
        assert answer.data["a"].to_list() == [1, 2]
    assert watchers() == before


def test_answer_data_is_pyarrow_for_pyarrow_input():
    pa = pytest.importorskip("pyarrow")
    answer = _answer_over({"t": pa.table({"a": [1, 2]})}, "SELECT a FROM t")
    assert isinstance(answer.data, pa.Table) and answer.data.column_names == ["a"]


def test_answer_data_is_a_geodataframe_for_geopandas_input():
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Point
    places = gpd.GeoDataFrame({"n": ["a"]}, geometry=[Point(13.4, 52.5)], crs="EPSG:4326")
    answer = _answer_over({"places": places}, "SELECT n, geometry FROM places")
    assert isinstance(answer.data, gpd.GeoDataFrame) and answer.data.crs.to_epsg() == 4326


def test_answer_data_is_a_dataset_for_xarray_input():
    xr = pytest.importorskip("xarray")
    pytest.importorskip("xarray_sql")
    import numpy as np
    grid = xr.Dataset({"t": (("lat", "lon"), np.arange(6.0).reshape(2, 3))}, coords={"lat": [0.0, 1.0], "lon": [0.0, 1.0, 2.0]})
    answer = _answer_over({"t": grid}, "SELECT lat, lon, t FROM t")
    assert isinstance(answer.data, xr.Dataset) and dict(answer.data.sizes) == {"lat": 2, "lon": 3}


def test_answer_data_follows_the_tables_the_query_read():
    pl = pytest.importorskip("polars")
    data = {"fast": pl.DataFrame({"a": [1]}), "plain": pd.DataFrame({"b": [2]})}
    assert isinstance(_answer_over(data, "SELECT a FROM fast").data, pl.DataFrame)
    # Tables of two types read together come back as pandas
    mixed = _answer_over(data, "SELECT a, b FROM fast CROSS JOIN plain")
    assert type(mixed.data) is pd.DataFrame


def test_answer_data_imports_no_library_the_input_did_not_use():
    code = (
        "import sys, pandas as pd, lumen; from lumen.notebook.answer import Answer; from lumen.pipeline import Pipeline\n"
        "src = lumen.read({'t': pd.DataFrame({'a': [1]})})\n"
        "p = Pipeline(source=src.create_sql_expr_source({'r': 'SELECT a FROM t'}), table='r')\n"
        "Answer(question='?', status='success', source=src, sql='SELECT a FROM t', pipeline=p).data\n"
        "assert not {'polars', 'geopandas', 'xarray'} & set(sys.modules), {'polars', 'geopandas', 'xarray'} & set(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


async def test_column_descriptions_reach_the_agent(frame_source):
    frame_source.describe("tiny", columns={"category": "The sales department"})
    model = Scripted([ToolCallPart("describe_table", {"table": "tiny"})], [TextPart("Done.")])
    answer = await frame_source.aask("Which category?", llm=model.model)
    assert "The sales department" in answer.trace[0].result


def _cached_ask(model, source, question="How many rows?"):
    return aask(source, question, llm=model)


async def test_editing_the_first_answer_does_not_change_a_later_hit(model, frame_source):
    configure(cache=True)
    first = await _cached_ask(model, frame_source)
    first.value = "edited"
    assert (await _cached_ask(model, frame_source)).value == "Three rows."


async def test_a_cached_question_makes_no_llm_calls(frame_source):
    configure(cache=True)
    model = Scripted([TextPart("Three rows.")])
    first = await _cached_ask(model.model, frame_source)
    again = await aask(frame_source, "How many rows?", llm=model.model)
    assert model.prompts == ["How many rows?"] and again is not first
    assert again.cached and again.value == first.value == "Three rows."
    assert again._usage_note == "From the answer cache, no LLM calls"
    assert again.__panel__() is not first.__panel__()


async def test_the_cache_is_off_unless_configured(model, frame_source):
    await _cached_ask(model, frame_source)
    assert not (await _cached_ask(model, frame_source)).cached


@pytest.mark.parametrize("change", ["describe", "model", "sharing", "source", "max_rows"])
async def test_a_change_that_could_alter_the_answer_misses_the_cache(model, frame_source, change):
    configure(cache=True)
    await _cached_ask(model, frame_source)
    if change == "describe":
        frame_source.describe("tiny", "Sales by category")
    elif change == "model":
        model = Scripted([TextPart("Different model.")]).model
    elif change == "source":
        frame_source = read({"tiny": frame_source.get("tiny")})
    elif change == "sharing":
        configure(share="schema")
    else:
        configure(max_rows=7)
    assert not (await _cached_ask(model, frame_source)).cached


async def test_failed_answers_are_not_cached(frame_source):
    configure(cache=True)
    model = Scripted(RuntimeError("down"), [TextPart("Three rows.")])
    assert (await _cached_ask(model.model, frame_source)).status == "error"
    assert (await _cached_ask(model.model, frame_source)).value == "Three rows."


async def test_the_cache_keeps_only_the_latest_answers(model, frame_source, monkeypatch):
    monkeypatch.setattr(answer_module, "_ANSWER_CACHE_SIZE", 2)
    configure(cache=True)
    for question in ("One?", "Two?", "Three?"):
        await _cached_ask(model, frame_source, question)
    assert len(answer_module._answer_cache) == 2
    assert not (await _cached_ask(model, frame_source, "One?")).cached
    clear_cache()
    assert not answer_module._answer_cache


async def test_editing_a_frame_after_reading_it_cannot_make_a_cached_answer_stale():
    """lumen.read copies frames into DuckDB, so a later edit changes no answer."""
    frame = pd.DataFrame({"category": ["A", "B"], "value": [1.0, 2.0]})
    source = read({"tiny": frame})
    frame.loc[0, "value"] = 99.0
    assert source.execute("SELECT SUM(value) AS total FROM tiny").iloc[0, 0] == 3.0


async def test_the_cache_bounds_the_rows_it_holds(frame_source, monkeypatch):
    monkeypatch.setattr(answer_module, "_ANSWER_CACHE_ROWS", 4)
    configure(cache=True)
    questions = ("One?", "Two?", "Three?")
    model = Scripted(*(turn for q in questions for turn in [*_sql("SELECT * FROM tiny", name=q[:-1]), [TextPart(q)]]))
    for question in questions:
        answer = await aask(frame_source, question, llm=model.model)
        assert len(answer.pipeline.data) == 3
    # Three rows each: a second answer would take the cache past four rows
    (kept,) = answer_module._answer_cache.values()
    assert kept.question == "Three?"


class _TypedModel(FunctionModel):
    result = None
    typed_prompt = None

    def __init__(self):
        super().__init__(self.respond)

    def respond(self, messages, info):
        if info.output_tools:
            self.typed_prompt = messages[-1].parts[0].content
            if self.result is None:
                raise ValueError("no number in the answer")
            parts = [ToolCallPart(info.output_tools[0].name, {"result": self.result})]
        else:
            parts = self.responses.pop(0)
        return ModelResponse(parts=parts)


def _sql_answer(llm, query):
    llm.responses = [*_sql(query), [TextPart("Done.")]]


@pytest.mark.parametrize("query, returns, expected", [
    ("SELECT SUM(value) AS total FROM tiny", int, 38),
    ("SELECT SUM(value) AS total FROM tiny", float, 38.0),
    ("SELECT DISTINCT category FROM tiny ORDER BY category", list[str], ["A", "B"]),
    ("SELECT category, SUM(value) AS total FROM tiny GROUP BY category ORDER BY category",
     dict[str, float] | list[dict[str, Any]], [{"category": "A", "total": 18.0}, {"category": "B", "total": 20.0}]),
])
async def test_returns_takes_a_result_already_in_the_shape_without_an_llm_call(frame_source, query, returns, expected):
    llm = _TypedModel()
    _sql_answer(llm, query)
    answer = await aask(frame_source, "?", llm=llm, returns=returns)
    assert answer.status == "success" and answer.result == expected
    assert type(answer.result) is type(expected)
    assert len(answer.usage.records) == 3 and llm.typed_prompt is None


async def test_returns_a_model_from_a_matching_row(frame_source):
    from pydantic import BaseModel

    class Total(BaseModel):
        category: str
        total: float

    llm = _TypedModel()
    _sql_answer(llm, "SELECT 'B' AS category, MAX(value) AS total FROM tiny")
    answer = await aask(frame_source, "?", llm=llm, returns=Total)
    assert answer.result == Total(category="B", total=20.0)


async def test_returns_reads_the_type_from_the_answer_when_the_data_has_another_shape(frame_source):
    llm = _TypedModel()
    llm.result = "B"
    _sql_answer(llm, "SELECT category, SUM(value) AS total FROM tiny GROUP BY category")
    answer = await aask(frame_source, "Which category is largest?", llm=llm, returns=str)
    assert answer.status == "success" and answer.result == "B"
    assert "Which category is largest?" in llm.typed_prompt and "category,total" in llm.typed_prompt


async def test_returns_never_takes_one_cell_of_a_larger_result(frame_source):
    """Two rows are not one int; the typed call decides, not the first cell."""
    llm = _TypedModel()
    llm.result = 2
    _sql_answer(llm, "SELECT COUNT(*) AS n FROM tiny GROUP BY category")
    answer = await aask(frame_source, "How many categories?", llm=llm, returns=int)
    assert answer.result == 2 and llm.typed_prompt is not None


async def test_returns_keeps_data_out_of_the_typed_prompt_unless_samples_are_shared(frame_source):
    llm = _TypedModel()
    llm.result = "B"
    _sql_answer(llm, "SELECT category, SUM(value) AS total FROM tiny GROUP BY category")
    configure(share="schema")
    try:
        await aask(frame_source, "?", llm=llm, returns=str)
    finally:
        configure(share="sample")
    assert "category,total" not in llm.typed_prompt


async def test_returns_masks_personal_data_in_the_typed_prompt():
    source = read({"tiny": pd.DataFrame({"email": ["ann@example.com", "bo@example.org"], "value": [1.0, 2.0]})})
    llm = _TypedModel()
    llm.result = "ann"
    _sql_answer(llm, "SELECT email, value FROM tiny")
    configure(mask_pii=True)
    await aask(source, "Whose is largest?", llm=llm, returns=str)
    assert "@example." not in llm.typed_prompt and "value" in llm.typed_prompt


async def test_an_answer_that_is_not_the_type_becomes_an_error(frame_source):
    llm = _TypedModel()
    _sql_answer(llm, "SELECT category FROM tiny LIMIT 1")
    answer = await aask(frame_source, "?", llm=llm, returns=int)
    assert answer.status == "error" and "could not be read as int" in answer.error
    assert answer.result is None and answer.sql


async def test_returns_is_part_of_the_cache_key(frame_source):
    configure(cache=True)
    try:
        llm = _TypedModel()
        # The cache tells pydantic-ai's own model classes apart, not a subclass keeping state
        model = FunctionModel(llm.function)
        _sql_answer(llm, "SELECT SUM(value) AS total FROM tiny")
        await aask(frame_source, "Total?", llm=model, returns=int)
        _sql_answer(llm, "SELECT SUM(value) AS total FROM tiny")
        other = await aask(frame_source, "Total?", llm=model, returns=float)
        again = await aask(frame_source, "Total?", llm=model, returns=int)
    finally:
        configure(cache=False)
        clear_cache()
    assert not other.cached and other.result == 38.0
    assert again.cached and again.result == 38 and again._returns is int


def test_a_redefined_class_is_another_cache_key():
    from pydantic import BaseModel

    class Total(BaseModel):
        total: float

    first = Total

    class Total(BaseModel):
        total: float
        note: str = ""

    assert repr(first) == repr(Total)
    assert _type_identity(first) != _type_identity(Total) and _type_identity(first) == _type_identity(first)
    assert _type_identity(list[first]) != _type_identity(list[Total])
    # The same type written twice is the same key, though each is a new object
    assert _type_identity(list[first]) == _type_identity(list[first])


async def test_retry_asks_for_the_same_type(frame_source):
    llm = _TypedModel()
    _sql_answer(llm, "SELECT SUM(value) AS total FROM tiny")
    answer = await aask(frame_source, "?", llm=llm, returns=int)
    _sql_answer(llm, "SELECT SUM(value) AS total FROM tiny")
    assert (await answer.aretry()).result == 38


async def test_chat_ask_takes_returns(frame_source):
    llm = _TypedModel()
    _sql_answer(llm, "SELECT SUM(value) AS total FROM tiny")
    answer = await chat(frame_source, llm=llm).aask("?", returns=int)
    assert answer.result == 38


@pytest.fixture
def penguins_answer():
    frame = pd.DataFrame({
        "year": [2007, 2008, 2008, 2009], "island": ["A", "B", "A", "B"], "body mass": [1.0, 2.0, 3.0, 4.0],
    })
    sql = (
        "SELECT COUNT(*) AS n FROM penguins WHERE year = 2008 AND island IN ('A', 'B') "
        'AND "body mass" BETWEEN 0 AND 10'
    )
    return Answer(question="How many in 2008?", status="success", source=read({"penguins": frame}), sql=sql)


def test_compile_reruns_the_query_with_new_values_and_no_llm(penguins_answer):
    count = penguins_answer.compile(["year", "island", "body mass"])
    assert count().iloc[0, 0] == 2
    assert count(year=2009).iloc[0, 0] == 1
    assert count(island=["A"]).iloc[0, 0] == 1
    assert count(**{"body mass": (2.5, 10)}).iloc[0, 0] == 1


def test_compile_defaults_are_the_answers_values(penguins_answer):
    import inspect
    count = penguins_answer.compile(["year", "island"])
    params = inspect.signature(count).parameters
    assert {name: p.default for name, p in params.items()} == {"year": 2008, "island": ["A", "B"]}
    assert "$p0" in count.sql and "2008" not in count.sql
    assert count.__doc__.startswith("How many in 2008?")


def test_compile_binds_values_instead_of_writing_them_into_the_sql(penguins_answer):
    count = penguins_answer.compile(["island"])
    assert count(island=["x'; DROP TABLE penguins; --"]).iloc[0, 0] == 0
    assert penguins_answer.source.execute("SELECT COUNT(*) FROM penguins").iloc[0, 0] == 4


def test_compile_names_the_columns_it_can_take(penguins_answer):
    with pytest.raises(ValueError, match=r"no column 'sex'.*island, year"):
        penguins_answer.compile(["sex"])
    with pytest.raises(TypeError, match="Unknown arguments"):
        penguins_answer.compile(["year"])(island=["A"])


def test_compile_refuses_a_column_compared_with_several_values():
    source = read({"t": pd.DataFrame({"year": [2007, 2008]})})
    answer = Answer(question="?", status="success", source=source, sql="SELECT * FROM t WHERE year >= 2007 AND year < 2009")
    with pytest.raises(ValueError, match="different values"):
        answer.compile(["year"])


def test_compile_returns_the_input_type():
    pl = pytest.importorskip("polars")
    source = read({"t": pl.DataFrame({"year": [2007, 2008]})})
    answer = Answer(question="?", status="success", source=source, sql="SELECT * FROM t WHERE year = 2007")
    assert isinstance(answer.compile(["year"])(year=2008), pl.DataFrame)


def test_compile_keeps_the_row_cap(penguins_answer):
    configure(max_rows=2)
    rows = penguins_answer.compile()
    answer = Answer(question="?", status="success", source=penguins_answer.source, sql="SELECT * FROM penguins")
    assert len(answer.compile()()) == 2 and rows().iloc[0, 0] == 2


def test_compile_reads_tables_only_the_pipeline_source_has(penguins_answer):
    derived = penguins_answer.source.create_sql_expr_source({"only_2008": "SELECT * FROM penguins WHERE year = 2008"})
    answer = Answer(
        question="?", status="success", source=penguins_answer.source, sql="SELECT COUNT(*) AS n FROM only_2008",
        pipeline=Pipeline(source=derived, table="only_2008"),
    )
    assert answer.compile()().iloc[0, 0] == 2


def test_compile_needs_a_query_that_worked(frame_source):
    with pytest.raises(ValueError, match="no query that worked"):
        Answer(question="?", status="success").compile()
    with pytest.raises(ValueError, match="no query that worked"):
        Answer(question="?", status="error", sql="SELECT 1", sql_failed=True, source=frame_source).compile()


def test_an_answer_without_a_plan_has_no_trace():
    answer = Answer(question="?", status="success")
    assert answer.trace == [] and answer.why == "" and answer._steps_text == ""


async def test_a_question_typed_into_the_chat_widget_joins_the_chat(frame_source):
    conversation = chat(frame_source, llm=OfflineModel(call_tools=[], custom_output_text="The total value is 38."))
    widget = conversation.__panel__()
    assert widget is conversation.__panel__()

    widget.send("Total value?")
    await async_wait_until(lambda: len(conversation.answers) == 1, timeout=10000)
    (answer,) = conversation.answers
    await async_wait_until(lambda: widget.objects[-1].object is answer.__panel__(), timeout=10000)

    assert answer.value == "The total value is 38."
    assert widget.objects[0].object == "Total value?"
    assert conversation._messages[-1] == {"role": "assistant", "content": "The total value is 38."}


async def test_a_question_asked_from_code_shows_in_the_open_widget(frame_source):
    conversation = chat(frame_source, llm=OfflineModel(call_tools=[], custom_output_text="The total value is 38."))
    widget = conversation.__panel__()
    answer = await conversation.aask("Total value?")
    question, card = widget.objects
    assert question.object == "Total value?" and card.object is answer.__panel__()


def test_the_chat_widget_starts_with_the_answers_so_far(chart_answer, frame_source):
    conversation = chat(frame_source)
    conversation.answers = [chart_answer]
    widget = conversation.__panel__()
    question, card = widget.objects
    assert question.object == "Value by category?" and card.object is chart_answer.__panel__()


async def test_a_failed_call_in_the_chat_widget_shows_an_error(frame_source):
    model = Scripted([TextPart("Three rows.")], RuntimeError("rate limited"))
    conversation = chat(frame_source, llm=model.model)
    first = await conversation.aask("How many rows?")
    assert first.status == "success"
    history, context = conversation._messages.copy(), conversation._context

    reply = await conversation._reply("Total value?", "User", conversation.__panel__())

    first_answer, failed = conversation.answers
    assert first_answer is first and failed.status == "error"
    assert reply[0].severity == "error" and "rate limited" in reply[0].object
    assert conversation._messages == history and conversation._context is context


def test_a_chat_outside_a_kernel_is_its_answers_as_html(chart_answer, frame_source):
    conversation = chat(frame_source)
    conversation.answers = [chart_answer]
    bundle = conversation._repr_mimebundle_()
    assert bundle["text/plain"] == "Chat(answers=1)"
    assert "<h3>Value by category?</h3>" in bundle["text/html"] and "<img" in bundle["text/html"]


@pytest.fixture
def two_answer_chat(chart_answer, frame_source):
    table = Answer(
        question="Total value?", value="The total is 38.", status="success", source=frame_source,
        sql="SELECT SUM(value) AS total FROM tiny",
        pipeline=Pipeline(source=frame_source, table="tiny"),
    )
    failed = Answer(question="Wingspan?", value="Lumen could not answer 'Wingspan?'.", error="No such column", status="error")
    conversation = chat(frame_source)
    conversation.answers = [chart_answer, table, failed]
    return conversation


def test_chat_to_html_is_one_page_of_every_answer(two_answer_chat, tmp_path):
    page = two_answer_chat.to_html(tmp_path / "chat.html")
    assert page.startswith("<!doctype html>") and (tmp_path / "chat.html").read_text(encoding="utf-8") == page
    for heading in ("Value by category?", "Total value?", "Wingspan?"):
        assert f"<h3>{heading}</h3>" in page
    assert "SUM(value)" in page and "No such column" in page


def test_chat_to_notebook_runs_without_an_llm(two_answer_chat, tmp_path):
    import nbformat
    text = two_answer_chat.to_notebook(tmp_path / "chat.ipynb")
    notebook = nbformat.reads(text, as_version=4)
    nbformat.validate(notebook)
    markdown = [cell.source for cell in notebook.cells if cell.cell_type == "markdown"]
    assert markdown[0].startswith("## Value by category?") and "No such column" in markdown[2]
    code = "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "code")
    # Bare expressions such as `view` are fine in a script; their objects are what count
    script = code + "\nassert isinstance(view, lm.views.View) and len(pipeline.data) == 3\n"
    (tmp_path / "chat.py").write_text(script)
    subprocess.run([sys.executable, str(tmp_path / "chat.py")], check=True, cwd=tmp_path, timeout=300)


def test_a_vega_lite_chart_reports_clicks_on_its_dimension_fields():
    from lumen.notebook.selection import CLICK, with_click as _with_click
    spec = {"mark": "bar", "encoding": {
        "x": {"field": "category", "type": "nominal"},
        "y": {"field": "value", "aggregate": "mean", "type": "quantitative"},
        "color": {"field": "island", "type": "nominal"},
    }}
    assert _with_click(spec)["params"] == [{"name": CLICK, "select": {"type": "point", "fields": ["category", "island"]}}]
    assert _with_click(spec)["encoding"]["opacity"] == {"condition": {"param": CLICK, "value": 1}, "value": 0.35}
    faded = {**spec, "encoding": {**spec["encoding"], "opacity": {"value": 0.5}}}
    assert _with_click(faded)["encoding"]["opacity"] == {"value": 0.5}
    layered = _with_click({"encoding": spec["encoding"], "layer": [{"mark": "bar"}, {"mark": "text"}]})
    assert layered["layer"][0]["params"][0]["select"]["fields"] == ["category", "island"]
    assert "params" not in layered["layer"][1]
    facet = {"facet": {"field": "island"}, "spec": spec}
    assert _with_click(facet) is facet
    assert _with_click(_with_click(spec)) == _with_click(spec)


def test_a_click_on_a_vega_lite_chart_selects_its_rows_and_shows_the_ask_box(chart_answer):
    from lumen.notebook.selection import CLICK
    chart_answer.pipeline = chart_answer.view.pipeline
    card = chart_answer.__panel__()
    box = card[2]
    pane = chart_answer.view._panel
    assert not box.visible and CLICK in pane._selections

    pane.selection.param.update(**{CLICK: [{"category": "A"}]})
    assert list(chart_answer.selection["value"]) == [10.5, 7.5]
    assert box.visible and box[0].object == "**Selected:** 2 rows"

    pane.selection.param.update(**{CLICK: [{"category": "B"}]})
    assert box[0].object == "**Selected:** category: B, value: 20"
    pane.selection.param.update(**{CLICK: []})
    assert chart_answer.selection is None and not box.visible


def test_a_choropleth_with_a_multipolygon_selects_whole_shapes():
    from shapely.geometry import MultiPolygon
    if gpd is None:
        pytest.skip("geopandas is not installed")
    square = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    islands = MultiPolygon([Polygon([(2, 0), (3, 0), (3, 1)]), Polygon([(4, 0), (5, 0), (5, 1), (4, 1)])])
    source = read({"regions": gpd.GeoDataFrame({"name": ["mainland", "islands"], "v": [1.0, 2.0]}, geometry=[square, islands], crs="EPSG:4326")})
    pipeline = Pipeline(source=source, table="regions")
    view = hvPlotView(pipeline=pipeline, kind="polygons", z="v")
    answer = Answer(question="?", status="success", pipeline=pipeline, view=view)
    answer.__panel__()
    answer._streams[-1].event(index=[1])
    assert list(answer.selection["name"]) == ["islands"]


def test_a_choropleth_split_by_category_with_a_multipolygon_selects_whole_shapes():
    from holoviews.streams import Selection1D
    from shapely.geometry import MultiPolygon
    if gpd is None:
        pytest.skip("geopandas is not installed")
    square = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    islands = MultiPolygon([Polygon([(2, 0), (3, 0), (3, 1)]), Polygon([(4, 0), (5, 0), (5, 1), (4, 1)])])
    regions = gpd.GeoDataFrame(
        {"name": ["mainland", "islands"], "kind": ["land", "sea"], "v": [1.0, 2.0]}, geometry=[square, islands], crs="EPSG:4326",
    )
    pipeline = Pipeline(source=read({"regions": regions}), table="regions")
    view = hvPlotView(pipeline=pipeline, kind="polygons", by="kind")
    answer = Answer(question="?", status="success", pipeline=pipeline, view=view)
    answer.__panel__()
    streams = [s for s in answer._streams if isinstance(s, Selection1D)]
    assert len(streams) == 2
    streams[1].event(index=[0])
    assert list(answer.selection["name"]) == ["islands"] and list(answer.selection["kind"]) == ["sea"]


def test_a_tap_on_an_hvplot_chart_selects_the_tapped_rows(frame_source):
    pipeline = Pipeline(source=frame_source, table="tiny")
    view = hvPlotView(pipeline=pipeline, kind="scatter", x="category", y="value")
    answer = Answer(question="?", status="success", pipeline=pipeline, view=view)
    answer.__panel__()
    stream = answer._streams[-1]
    stream.event(index=[1, 2])
    assert list(answer.selection["value"]) == [20.0, 7.5]
    stream.event(index=[])
    assert answer.selection is None


def test_clicks_work_when_the_plot_arrives_after_the_pane():
    import holoviews as hv

    from lumen.notebook.selection import watch_clicks

    pane = pn.ui.HoloViews()
    selected = []
    streams = watch_clicks(MagicMock(_panel=pane), selected.append)
    pane.object = hv.Scatter([(1, 2), (3, 4)])
    stream, = streams
    stream.event(index=[1])
    assert selected[0].values.tolist() == [[3, 4]]


def test_a_plot_inside_an_unrelated_object_is_not_a_holoviews_pane():
    import holoviews as hv

    from lumen.notebook.selection import watch_clicks

    pane = MagicMock(object=hv.Scatter([(1, 2)]))
    assert watch_clicks(MagicMock(_panel=pane), lambda rows: None) == []


def test_a_density_image_with_a_legend_reads_taps_not_the_legends_points():
    import holoviews as hv

    from lumen.notebook.selection import _hv_streams
    image = hv.QuadMesh(([0, 1], [0, 1], [[1, 2], [3, 4]]))
    legend = hv.NdOverlay({"a": hv.Points([(0, 0)]), "b": hv.Points([(1, 1)])}, kdims="kind")
    view = MagicMock(x="x", y="y")
    streams = _hv_streams(image * legend, view, lambda rows: None)
    assert [type(s).__name__ for s in streams] == ["Tap"] and streams[0].source is image


def test_a_box_over_a_by_chart_selects_across_its_categories():
    source = read({"t": pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [1.0, 2.0, 3.0, 4.0], "kind": ["a", "b", "a", "b"]})})
    pipeline = Pipeline(source=source, table="t")
    view = hvPlotView(pipeline=pipeline, kind="scatter", x="x", y="y", by="kind")
    answer = Answer(question="?", status="success", pipeline=pipeline, view=view)
    answer.__panel__()
    first, second = answer._streams[-2:]
    first.event(index=[0])
    second.event(index=[1])
    assert sorted(answer.selection["x"]) == [1.0, 4.0] and set(answer.selection["kind"]) == {"a", "b"}
    first.event(index=[])
    assert list(answer.selection["kind"]) == ["b"]


def test_the_nearest_point_works_on_dates_and_scales_each_axis():
    from lumen.notebook.selection import _nearest
    df = pd.DataFrame({
        "when": pd.to_datetime(["2024-01-01", "2024-06-01", "2024-12-01"]), "value": [0.0, 1000.0, 2000.0],
    })
    # In data units the value axis would swamp the date; scaled, the date decides
    tapped = pd.Timestamp("2024-11-20").value / 1e6
    assert _nearest(df, "when", "value", tapped, 1100.0) == 2


def test_a_tap_on_a_grid_selects_the_nearest_cell():
    _grid, answer = _grid_answer("SELECT lat, lon, AVG(t) AS t FROM t GROUP BY lat, lon")
    answer.view = hvPlotView(pipeline=answer.pipeline, kind="quadmesh", x="lon", y="lat", z="t")
    answer.__panel__()
    stream = answer._streams[-1]
    stream.event(x=2.2, y=19.0)
    (row,) = answer.selection.to_dict("records")
    assert (row["lon"], row["lat"]) == (2.0, 20.0)


def test_a_tap_on_a_map_with_a_time_slider_picks_the_step_on_screen():
    times = pd.date_range("2020-01-01", periods=3, freq="D")
    frame = pd.DataFrame(
        [(t, x, y, float(i)) for i, t in enumerate(times) for x in (0.0, 1.0) for y in (0.0, 1.0)],
        columns=["time", "lon", "lat", "v"],
    )
    pipeline = Pipeline(source=read({"grid": frame}), table="grid")
    view = hvPlotView(pipeline=pipeline, kind="quadmesh", x="lon", y="lat", z="v", groupby=["time"])
    answer = Answer(question="?", status="success", pipeline=pipeline, view=view)
    answer.__panel__()
    dmap = view._panel.object
    dmap[times[1]]  # what the slider does when moved to the second day
    answer._streams[-1].event(x=0.9, y=0.1)
    (row,) = answer.selection.to_dict("records")
    assert (row["lon"], row["lat"], row["v"]) == (1.0, 0.0, 1.0)


async def test_ask_about_sends_the_rows_and_the_answer_before(frame_source):
    model = Scripted([TextPart("That is category A, at 10.5.")])
    original = Answer(
        question="Values by category?", value="A and B.", sql="SELECT * FROM tiny", status="success",
        source=frame_source, pipeline=Pipeline(source=frame_source, table="tiny"), llm=model.model,
    )
    answer = await original.aask_about("What is this?", rows=[0])
    assert answer.value == "That is category A, at 10.5." and answer.sql is None
    assert answer.question == "What is this?"
    prompt, = model.prompts
    assert "Values by category?" in prompt and "SELECT * FROM tiny" in prompt
    assert "What is this?\n\nThis is about 1 row" in prompt and "category,value\nA,10.5" in prompt


async def test_ask_about_in_a_chat_joins_the_chat(frame_source):
    model = Scripted(
        *_sql("SELECT category, SUM(value) AS total FROM tiny GROUP BY category"), [TextPart("Totals.")],
        *_sql("SELECT * FROM tiny WHERE category = 'A'", "only_a"), [TextPart("Rows.")],
    )
    conversation = chat(frame_source, llm=model.model)
    first = await conversation.aask("Total value per category?")
    follow_up = await first.aask_about("Show its rows", rows={"category": "A", "total": 18.0})
    assert conversation.answers == [first, follow_up] and follow_up.question == "Show its rows"
    assert model.prompts[-1].startswith("Show its rows\n\nThis is about 1 row") and "A,18.0" in model.prompts[-1]
    assert follow_up._context.conversation is first._context.conversation
    assert "category = 'A'" in follow_up.sql


def test_ask_about_needs_rows_and_shared_values(chart_answer):
    with pytest.raises(ValueError, match="Nothing is selected"):
        chart_answer.ask_about("What is this?")
    configure(share="schema")
    try:
        with pytest.raises(ValueError, match="share='schema' does not allow"):
            chart_answer.ask_about("What is this?", rows={"category": "A"})
    finally:
        configure(share="sample")


def test_ask_about_withholds_personal_columns():
    from lumen.notebook.selection import about as _about
    configure(mask_pii=True)
    try:
        text = _about("Who?", pd.DataFrame({"email": ["a@b.com"], "value": [1]}))
    finally:
        configure(mask_pii=False)
    assert "a@b.com" not in text and "value\n1" in text


def test_ask_about_leaves_out_geometry_and_cuts_long_cells():
    from lumen.notebook.selection import about as _about
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Point
    rows = gpd.GeoDataFrame({"name": ["x" * 500], "geometry": [Point(1, 2)]})
    text = _about("What?", rows)
    assert "POINT" not in text and "geometry" not in text and "x" * 201 not in text and "x" * 200 + "..." in text


def test_the_static_card_has_no_ask_box(chart_answer):
    html_card = chart_answer._static_bundle(chart_answer._chart_bundle())["text/html"]
    assert "Ask about this" not in html_card


@pytest.mark.parametrize("committed", [True, False])
async def test_the_ask_box_asks_about_the_selection(chart_answer, monkeypatch, committed):
    chart_answer.pipeline = chart_answer.view.pipeline
    asked = []

    async def aask_about(question, rows=None):
        asked.append((question, list(chart_answer.selection["category"])))
        return Answer(question=question, value="Category B.", status="success")

    monkeypatch.setattr(chart_answer, "aask_about", aask_about)
    box = chart_answer.__panel__()[2]
    chart_answer.selection = chart_answer.pipeline.data.iloc[[1]]
    _selected, (question, ask), answers = box
    if committed:
        question.value = "What is this?"
    else:
        with edit_readonly(question):
            question.value_input = "What is this?"
        assert question.value == ""
    ask.clicks += 1
    await async_wait_until(lambda: len(answers) == 1)
    assert asked == [("What is this?", ["B"])] and answers[0][0].object == "Category B."
    assert question.value == question.value_input == ""


def test_a_pick_on_a_lonboard_map_selects_the_row():
    pytest.importorskip("lonboard")
    answer = _geo_answer()
    m = answer.map()
    m.layers[0].selected_index = 1
    assert len(answer.selection) == 1 and answer.selection.index[0] == answer.gdf.index[1]


def test_the_click_selection_stays_out_of_the_spec_and_survives_a_redraw(chart_answer):
    from lumen.notebook.selection import CLICK
    chart_answer.pipeline = chart_answer.view.pipeline
    chart_answer.__panel__()
    pane = chart_answer.view._panel
    assert "params" not in chart_answer.view.spec and "params" not in chart_answer._chart_spec()[1]
    # A redraw, e.g. on a filter, draws the spec without the selection again
    pane.object = {key: value for key, value in pane.object.items() if key != "params"}
    assert CLICK in pane._selections
    pane.selection.param.update(**{CLICK: [{"category": "B"}]})
    assert list(chart_answer.selection["category"]) == ["B"]


@pytest.fixture
def many_points():
    import numpy as np
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"x": rng.random(6_000), "y": rng.random(6_000), "kind": rng.choice(["a", "b"], 6_000)})
    return Pipeline(source=read({"points": frame}), table="points")


def _point_spec(mark="point", color=True, **x):
    encoding = {"x": {"field": "x", "type": "quantitative", **x}, "y": {"field": "y", "type": "quantitative"}}
    if color:
        encoding["color"] = {"field": "kind", "type": "nominal"}
    return {"mark": mark, "encoding": encoding}


@pytest.mark.parametrize("mark, color, kind", [("point", True, "scatter"), ({"type": "circle"}, False, "scatter"), ("line", True, "line")])
def test_a_large_scatter_or_line_chart_is_drawn_as_a_density_image(many_points, mark, color, kind):
    pytest.importorskip("datashader")
    from lumen.notebook._charts import _density_view
    view = _density_view(VegaLiteView(pipeline=many_points, spec=_point_spec(mark, color)), many_points)
    assert isinstance(view, hvPlotView) and view.kind == kind and (view.x, view.y) == ("x", "y")
    if color:
        assert view.datashade and view.by == ["kind"]
    else:
        assert view.kwargs["rasterize"] and not view.datashade
    import holoviews as hv
    assert isinstance(view.get_plot(view.get_data()), hv.DynamicMap)


@pytest.mark.parametrize("spec", [
    {"mark": "bar", "encoding": {"x": {"field": "kind"}, "y": {"field": "y", "aggregate": "mean"}}},
    _point_spec(aggregate="mean"),
    {"layer": [_point_spec()]},
    {**_point_spec(), "transform": [{"filter": "datum.y > 0.5"}]},
])
def test_other_large_charts_stay_vega_lite(many_points, spec):
    from lumen.notebook._charts import _density_view
    view = VegaLiteView(pipeline=many_points, spec=spec)
    assert _density_view(view, many_points) is view


def test_a_small_scatter_chart_stays_vega_lite(frame_source):
    from lumen.notebook._charts import _density_view
    pipeline = Pipeline(source=frame_source, table="tiny")
    view = VegaLiteView(pipeline=pipeline, spec={"mark": "point", "encoding": {
        "x": {"field": "category", "type": "nominal"}, "y": {"field": "value", "type": "quantitative"}}})
    assert _density_view(view, pipeline) is view


def test_without_datashader_a_large_chart_stays_and_says_how_to_draw_it(many_points, monkeypatch):
    from lumen.notebook._charts import _density_view
    real = charts_module.importlib.util.find_spec
    monkeypatch.setattr(charts_module.importlib.util, "find_spec", lambda name: None if name == "datashader" else real(name))
    view = VegaLiteView(pipeline=many_points, spec=_point_spec())
    assert _density_view(view, many_points) is view
    answer = Answer(question="?", status="success", pipeline=many_points, view=view, spec=view.spec)
    assert "draws all 6,000 points" in answer._cap_note and "Install datashader" in answer._cap_note


def test_an_answer_with_a_large_scatter_chart_gets_the_density_chart_and_a_note(many_points):
    pytest.importorskip("datashader")
    model = Scripted(
        *_sql("SELECT * FROM points", table="points"),
        [ToolCallPart("add_chart", {"data": "totals", "name": "scatter", "spec": _point_spec()})],
        [TextPart("Points.")],
    )
    answer = many_points.source.ask("Where are the points?", llm=model.model)
    assert isinstance(answer.view, hvPlotView) and answer.spec is None
    assert answer._cap_note == "The chart draws 6,000 points as a density image, blending the categories where they overlap."
    assert answer._cap_note in answer._static_bundle(None)["text/html"]


def test_a_tap_on_a_density_image_selects_the_nearest_point(many_points):
    pytest.importorskip("datashader")
    from lumen.notebook._charts import _density_view
    view = _density_view(VegaLiteView(pipeline=many_points, spec=_point_spec(color=False)), many_points)
    answer = Answer(question="?", status="success", pipeline=many_points, view=view)
    answer.__panel__()
    stream = answer._streams[-1]
    data = many_points.data
    stream.event(x=data["x"].iloc[7], y=data["y"].iloc[7])
    assert answer.selection.index.tolist() == [7]


def test_an_edit_to_a_large_scatter_chart_is_drawn_as_a_density_image(many_points):
    pytest.importorskip("datashader")
    bars = VegaLiteView(pipeline=many_points, spec={"mark": "bar", "encoding": {
        "x": {"field": "kind"}, "y": {"field": "y", "aggregate": "mean"}}})
    answer = Answer(question="?", status="success", pipeline=many_points, view=bars, spec=bars.spec)
    redrawn = answer.with_spec(_point_spec())
    assert isinstance(redrawn.view, hvPlotView) and redrawn.view.datashade and redrawn.spec is None


def test_a_click_on_a_point_matches_its_numbers_as_numbers():
    from lumen.notebook.selection import _matching
    df = pd.DataFrame({"bill": [58.0, 46.5], "species": ["Chinstrap", "Gentoo"], "year": [2007, 2008]})
    # Vega-Lite sends JSON numbers: a whole float arrives as 58, not 58.0
    assert _matching(df, {"bill": 58, "species": "Chinstrap"}).index.tolist() == [0]
    assert _matching(df, {"year": 2008}).index.tolist() == [1]
    dates = pd.DataFrame({"time": pd.to_datetime(["2024-06-01", "2024-07-01"])})
    assert _matching(dates, {"time": 1717200000000}).index.tolist() == [0]



@pytest.mark.parametrize("kind, callback", [("scatter", "Selection1DCallback"), ("density", "TapCallback")])
def test_the_drawn_hvplot_chart_reports_clicks(frame_source, many_points, kind, callback):
    """The view draws its plot again on render; the stream has to follow the plot that is shown."""
    if kind == "density":
        pytest.importorskip("datashader")
        from lumen.notebook._charts import _density_view
        pipeline = many_points
        view = _density_view(VegaLiteView(pipeline=pipeline, spec=_point_spec()), pipeline)
    else:
        pipeline = Pipeline(source=frame_source, table="tiny")
        view = hvPlotView(pipeline=pipeline, kind="scatter", x="category", y="value")
    answer = Answer(question="?", status="success", pipeline=pipeline, view=view)
    answer.__panel__().get_root()
    plots = [plot for plot, _ in view._panel._plots.values()]
    seen = [[type(c).__name__ for c in plot.callbacks] for plot in plots]
    # With geoviews installed the callbacks are its own, e.g. GeoTapCallback
    assert any(name.endswith(callback) for names in seen for name in names), (
        f"{callback} not found: pane object {type(view._panel.object).__name__}, "
        f"{len(plots)} plots with callbacks {seen}, streams {[type(s).__name__ for s in answer._streams]}"
    )


def test_a_map_with_a_time_slider_says_so_and_a_rasterized_grid_is_not_called_points():
    times = pd.date_range("2020-01-01", periods=3, freq="D")
    frame = pd.DataFrame([(t, x, y, 1.0) for t in times for x in (0.0, 1.0) for y in (0.0, 1.0)], columns=["time", "lon", "lat", "v"])
    pipeline = Pipeline(source=read({"grid": frame}), table="grid")
    view = hvPlotView(pipeline=pipeline, kind="quadmesh", x="lon", y="lat", z="v", groupby=["time"], rasterize=True)
    answer = Answer(question="?", status="success", pipeline=pipeline, view=view)
    assert "12 grid cells at screen resolution" in answer._cap_note
    assert "slider over 3 time steps" in answer._cap_note
    assert "points" not in answer._cap_note


def test_records_turn_every_missing_value_into_null():
    frame = pd.DataFrame({
        "f32": pd.Series([1.0, float("nan")], dtype="float32"),
        "ints": pd.Series([1, None], dtype="Int64"),
    })
    assert _records(frame) == [{"f32": 1.0, "ints": 1}, {"f32": None, "ints": None}]


def test_answer_data_keeps_polars_dtypes_that_pandas_would_lose():
    pl = pytest.importorskip("polars")
    frame = pl.DataFrame({"a": pl.Series([1, None], dtype=pl.Int64), "c": pl.Series(["x", "y"], dtype=pl.Categorical)})
    data = _answer_over({"t": frame}, "SELECT a FROM t").data
    # Through pandas the nullable ints would have become floats
    assert data.schema["a"] == pl.Int64 and data["a"].to_list() == [1, None]


def test_answer_data_follows_a_list_of_polars_frames():
    pl = pytest.importorskip("polars")
    source = read([pl.DataFrame({"a": [1, 2]})])
    pipeline = Pipeline(source=source.create_sql_expr_source({"r": "SELECT a FROM data"}), table="r")
    answer = Answer(question="?", status="success", source=source, sql="SELECT a FROM data", pipeline=pipeline)
    assert isinstance(answer.data, pl.DataFrame)


async def test_a_frame_asked_twice_stores_nothing_in_the_cache(model):
    configure(cache=True)
    frame = pd.DataFrame({"category": ["A", "B"], "value": [1.0, 2.0]})
    for _ in range(2):
        assert not (await aask(frame, "How many rows?", llm=model)).cached
    assert not answer_module._answer_cache


async def test_retry_without_a_hint_is_not_served_from_the_cache(frame_source):
    configure(cache=True)
    model = Scripted([TextPart("Three rows.")], [TextPart("Three again.")])
    first = await _cached_ask(model.model, frame_source)
    retried = await first.aretry()
    assert not retried.cached and retried.value == "Three again."


async def test_a_cache_hit_has_its_own_pipeline_and_chart(model):
    from lumen.notebook._agent import AgentBackend

    configure(cache=True)
    source = read({"tiny": pd.DataFrame({"category": ["A", "B", "A"], "value": [10.5, 20.0, 7.5]})})
    pipeline = Pipeline(source=source, table="tiny")
    backend = AgentBackend(model, source)
    answer = Answer(question="Q?", status="success", source=source, pipeline=pipeline, _backend=backend,
                    view=hvPlotView(pipeline=pipeline, kind="bar", x="category", y="value", responsive=True, grid=True))
    entry = answer._cache_entry()
    assert entry.pipeline is None and entry.view is None and entry.source is None
    copy = entry._cached_copy(backend, source)
    assert copy.pipeline is not answer.pipeline and copy.view is not answer.view
    assert copy.view.pipeline is copy.pipeline and copy.pipeline.source is source
    assert copy.view.kwargs == {"responsive": True, "grid": True}
    copy.pipeline.filters.append(ConstantFilter(field="category", value="A"))
    assert answer.pipeline.filters == []


class KeyedModel(FunctionModel):
    """Answer by question text, counting simultaneous calls regardless of order."""

    def __init__(self, questions, fail=(), meet=0):
        super().__init__(self.respond)
        self.questions = questions
        self.fail = set(fail)
        self.in_flight = self.most_in_flight = 0
        self.calls = []
        self.meet = meet
        self._met = asyncio.Event()

    def _question(self, messages):
        return next(q for q in self.questions for p in messages[-1].parts if isinstance(p, UserPromptPart) and q in p.content)

    async def respond(self, messages, info):
        question = self._question(messages)
        if info.output_tools:
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"result": len(question)})])
        self.calls.append(question)
        self.in_flight += 1
        self.most_in_flight = max(self.most_in_flight, self.in_flight)
        if self.in_flight == self.meet:
            self._met.set()
        if self.meet:
            await asyncio.wait_for(self._met.wait(), timeout=10)
        self.in_flight -= 1
        if question in self.fail:
            raise RuntimeError(f"cannot answer {question}")
        return ModelResponse(parts=[TextPart(f"Answer to {question}")])


QUESTIONS = ["How many rows?", "Which category is largest?", "What is the total value?"]


async def test_ask_many_answers_in_order(frame_source):
    llm = KeyedModel(QUESTIONS)
    answers = await answer_module.aask_many(frame_source, QUESTIONS, llm=llm)
    assert [a.value for a in answers] == [f"Answer to {q}" for q in QUESTIONS]
    assert all(a.status == "success" for a in answers)


def test_ask_many_keeps_going_when_the_model_fails_on_one_question(frame_source):
    model = KeyedModel(QUESTIONS, fail=[QUESTIONS[1]])
    answers = frame_source.ask_many(QUESTIONS, llm=model)

    assert [answer.status for answer in answers] == ["success", "error", "success"]
    assert f"cannot answer {QUESTIONS[1]}" in answers[1].error
    assert [answers[0].value, answers[2].value] == [f"Answer to {QUESTIONS[0]}", f"Answer to {QUESTIONS[2]}"]


def test_ask_many_raises_when_a_question_is_missing_from_the_recording(frame_source, tmp_path):
    path = tmp_path / "questions.json"
    with record(KeyedModel(QUESTIONS), path) as model:
        frame_source.ask(QUESTIONS[0], llm=model)

    with pytest.raises(MissingRecording) as exc:
        frame_source.ask_many(QUESTIONS[:2], llm=ReplayModel(path), concurrency=1)
    assert QUESTIONS[1] in str(exc.value)


async def test_ask_many_runs_questions_at_the_same_time(frame_source):
    # Asked one by one, the first call would wait for the others and time out
    llm = KeyedModel(QUESTIONS, meet=3)
    answers = await answer_module.aask_many(frame_source, QUESTIONS, llm=llm)
    assert llm.most_in_flight == 3 and all(a.status == "success" for a in answers)


async def test_ask_many_keeps_to_its_concurrency(frame_source):
    llm = KeyedModel(QUESTIONS)
    await answer_module.aask_many(frame_source, QUESTIONS, llm=llm, concurrency=1)
    assert llm.most_in_flight == 1


def test_ask_many_refuses_a_concurrency_below_one(frame_source):
    with pytest.raises(ValueError, match="at least 1"):
        answer_module.ask_many(frame_source, QUESTIONS, llm=KeyedModel(QUESTIONS), concurrency=0)


def test_ask_many_refuses_a_single_string(frame_source):
    with pytest.raises(TypeError, match="list of questions"):
        answer_module.ask_many(frame_source, "How many rows?", llm=KeyedModel(QUESTIONS))


async def test_ask_many_with_no_questions_needs_no_llm(frame_source):
    with patch("lumen.notebook.answer._answer_model", side_effect=AssertionError("no LLM needed")):
        answers = await answer_module.aask_many(frame_source, [])
    assert answers == [] and repr(answers) == "Answers()" and answers.to_frame().empty


async def test_ask_many_asks_a_repeated_question_once(frame_source):
    llm = KeyedModel(QUESTIONS)
    asked = [QUESTIONS[0], QUESTIONS[1], QUESTIONS[0]]
    answers = await answer_module.aask_many(frame_source, asked, llm=llm)
    assert sorted(llm.calls) == sorted(QUESTIONS[:2])
    assert [a.question for a in answers] == asked and answers[0] is answers[2]


async def test_one_failing_question_leaves_the_others(frame_source):
    llm = KeyedModel(QUESTIONS, fail=[QUESTIONS[1]])
    answers = await answer_module.aask_many(frame_source, QUESTIONS, llm=llm)
    assert [a.status for a in answers] == ["success", "error", "success"]


async def test_ask_many_reads_a_frame_once(monkeypatch):
    reads = []
    real = answer_module.read
    monkeypatch.setattr(answer_module, "read", lambda data: reads.append(data) or real(data))
    frame = pd.DataFrame({"category": ["A", "B"], "value": [1.0, 2.0]})
    answers = await answer_module.aask_many({"tiny": frame}, QUESTIONS, llm=KeyedModel(QUESTIONS))
    assert len(reads) == 1 and len({id(a.source) for a in answers}) == 1


async def test_ask_many_counts_answers_in_the_status_line(frame_source):
    titles = []

    async def asked():
        answer_module.step_title_callback.set(titles.append)
        return await answer_module._ask_many(frame_source, QUESTIONS, KeyedModel(QUESTIONS), None, 4)

    await asyncio.create_task(asked())
    assert titles and all(" of 3 answered" in title for title in titles)
    assert titles[-1] == "3 of 3 answered"


async def test_interrupting_ask_many_cancels_every_question(frame_source):
    started, ended = [], []

    class SlowLLM(KeyedModel):
        async def respond(self, messages, info):
            started.append(self._question(messages))
            try:
                await asyncio.sleep(30)
            finally:
                ended.append(asyncio.current_task().cancelling())

    def interrupt_once_all_are_asking(self, title):
        if len(started) == 3:
            raise KeyboardInterrupt

    _loop()
    with patch.object(_StatusLine, "show", interrupt_once_all_are_asking), pytest.raises(KeyboardInterrupt):
        answer_module.ask_many(frame_source, QUESTIONS, llm=SlowLLM(QUESTIONS))
    await async_wait_until(lambda: len(ended) == 3)
    assert all(ended)


async def test_answers_table_has_a_row_per_question(frame_source):
    answers = await answer_module.aask_many(frame_source, QUESTIONS[:2], llm=KeyedModel(QUESTIONS))
    table = answers.to_frame()
    assert list(table.columns) == [
        "question", "status", "value", "sql", "seconds", "input_tokens", "output_tokens", "cost_usd",
    ]
    assert table["question"].tolist() == QUESTIONS[:2] and (table["seconds"] > 0).all()
    assert repr(answers) == "Answers(success=2)"


async def test_answers_table_holds_typed_results(frame_source):
    answers = await answer_module.aask_many(frame_source, QUESTIONS[:2], llm=KeyedModel(QUESTIONS), returns=int)
    table = answers.to_frame()
    assert table["result"].tolist() == [len(q) for q in QUESTIONS[:2]]
    assert [a.result for a in answers] == table["result"].tolist()


async def test_answers_show_each_question_over_its_card(frame_source):
    answers = await answer_module.aask_many(frame_source, QUESTIONS[:2], llm=KeyedModel(QUESTIONS))
    html_out = answers._repr_mimebundle_()["text/html"]
    assert html_out.index(QUESTIONS[0]) < html_out.index(QUESTIONS[1])
    assert "Answer to Which category is largest?" in html_out


async def test_source_and_pipeline_ask_many_delegate(frame_source):
    pipeline = Pipeline(source=frame_source, table="tiny")
    with patch("lumen.notebook.answer.ask_many") as sync_many, patch("lumen.notebook.answer.aask_many", new_callable=AsyncMock) as async_many:
        frame_source.ask_many(["q"], llm="x", concurrency=2)
        await pipeline.aask_many(["q"])
    assert sync_many.call_args.args == (frame_source, ["q"])
    assert sync_many.call_args.kwargs == {"llm": "x", "returns": None, "concurrency": 2}
    assert async_many.call_args.args == (pipeline, ["q"])


def test_answer_export_keeps_table_files_in_the_data_folder(tmp_path):
    from lumen.serializers import CSVSerializer

    frame = pd.DataFrame({"x": [1, 2]})
    names = ["../../outside", "it's", "sales", "Sales!"]
    spec = [
        {"type": "duckdb", "tables": {name: CSVSerializer().serialize(frame) for name in names}},
        {"type": "duckdb", "tables": {"sales": CSVSerializer().serialize(frame)}},
    ]
    data_dir = tmp_path / "out" / "data"
    _write_table_files(_table_files(spec), data_dir)

    assert {p.parent for p in tmp_path.rglob("*.parquet")} == {data_dir}
    expressions = [sql for source in spec for sql in source["tables"].values()]
    assert len(set(expressions)) == len(expressions) == 5
    for source in spec:
        for sql in source["tables"].values():
            (file,) = re.findall(r"read_parquet\('\$LUMEN_DATA/([A-Za-z0-9_-]+\.parquet)'\)", sql)
            assert pd.read_parquet(data_dir / file)["x"].tolist() == [1, 2]


async def test_run_raises_a_timeout_the_question_raised_at_once():
    async def question():
        raise TimeoutError("The metadata query timed out.")

    polls = []

    def show(self, title):
        polls.append(title)
        if len(polls) > 20:
            raise AssertionError("_run kept polling a question that had already failed")

    start = time.monotonic()
    with patch.object(_StatusLine, "show", show), pytest.raises(TimeoutError, match="metadata query timed out"):
        _run(question())
    assert time.monotonic() - start < 5 and len(polls) <= 1


async def test_answers_table_keeps_failed_questions_with_unknown_usage(frame_source, monkeypatch):
    real = answer_module._aask_messages

    async def fail_one(data, question, *args, **kwargs):
        if question == QUESTIONS[1]:
            raise TimeoutError("The metadata query timed out.")
        return await real(data, question, *args, **kwargs)

    monkeypatch.setattr(answer_module, "_aask_messages", fail_one)
    answers = await answer_module.aask_many(frame_source, QUESTIONS, llm=KeyedModel(QUESTIONS))
    table = answers.to_frame()
    assert table["status"].tolist() == ["success", "error", "success"]
    assert answers[1].usage is None and "timed out" in answers[1].error
    assert table["input_tokens"].isna().tolist() == [False, True, False]
    assert table["output_tokens"].isna().tolist() == [False, True, False]
    assert (table["input_tokens"].dropna() > 0).all()


async def test_answers_table_tells_a_cache_hit_from_an_unpriced_call_and_a_failure(frame_source, monkeypatch):
    real = answer_module._aask_messages

    async def fail_one(data, question, *args, **kwargs):
        if question == QUESTIONS[1]:
            raise TimeoutError("The metadata query timed out.")
        return await real(data, question, *args, **kwargs)

    monkeypatch.setattr(answer_module, "_aask_messages", fail_one)
    answer_module._settings["cache"] = True
    answer_module._answer_cache.clear()
    try:
        # The cache tells pydantic-ai's own model classes apart, not a subclass keeping state
        llm = FunctionModel(KeyedModel(QUESTIONS).function)
        await aask(frame_source, QUESTIONS[0], llm=llm)
        answers = await answer_module.aask_many(frame_source, QUESTIONS, llm=llm)
    finally:
        answer_module._answer_cache.clear()
    table = answers.to_frame()
    assert [answer.cached for answer in answers] == [True, False, False]
    assert table["status"].tolist() == ["success", "error", "success"]
    # The hit cost nothing; the failure and the call without a price have no cost to report
    assert table["cost_usd"][0] == 0.0 and table["input_tokens"][0] == 0
    assert table["cost_usd"].isna().tolist() == [False, True, True]
