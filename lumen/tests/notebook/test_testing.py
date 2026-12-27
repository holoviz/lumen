import json

import pandas as pd
import pytest

from pydantic_ai import Agent
from pydantic_ai.messages import TextPart
from pydantic_ai.models.test import TestModel as OfflineModel

pytest.importorskip("duckdb")

from lumen.notebook.testing import (
    MissingRecording, ReplayModel, _normalize, cassette, record,
)
from lumen.sources.data import read
from lumen.sources.duckdb import DuckDBSource
from lumen.tests.notebook._scripted import CHART_TURN, TABLES, Scripted


@pytest.fixture
def source():
    source = DuckDBSource(uri=":memory:", tables=TABLES.copy())
    yield source
    source.close()


def test_a_recorded_question_replays_the_tools_and_chart_without_the_model(tmp_path, source, monkeypatch):
    path = tmp_path / "chart.json"
    live = Scripted(*CHART_TURN)
    monkeypatch.setenv("LUMEN_AI_RECORD", "1")
    with cassette(path, live.model) as model:
        first = source.ask("Totals by region?", llm=model)
    assert first.status == "success" and not live.responses
    monkeypatch.delenv("LUMEN_AI_RECORD")
    with cassette(path) as model:
        again = source.ask("Totals by region?", llm=model)
    assert again.value == first.value and again.sql == first.sql
    assert again.spec == first.spec and again.plan.graph() == first.plan.graph()
    pd.testing.assert_frame_equal(first.data, again.data)
    assert again.usage.input_tokens == first.usage.input_tokens


def test_a_call_that_was_not_recorded_names_the_closest_one(tmp_path, source):
    path = tmp_path / "calls.json"
    with record(Scripted([TextPart("Three.")]).model, path) as model:
        source.ask("How many orders?", llm=model)
    with pytest.raises(MissingRecording, match="How many orders"):
        source.ask("How many regions?", llm=ReplayModel(path))


def test_the_same_call_twice_replays_both_responses_in_order(tmp_path, source):
    path = tmp_path / "calls.json"
    live = Scripted([TextPart("Three.")], [TextPart("Three again.")])
    with record(live.model, path) as model:
        for _ in range(2):
            source.ask("How many?", llm=model)
    with cassette(path) as model:
        assert source.ask("How many?", llm=model).value == "Three."
        assert source.ask("How many?", llm=model).value == "Three again."
        with pytest.raises(MissingRecording):
            source.ask("How many?", llm=model)


@pytest.mark.parametrize("append", [True, False])
async def test_recording_again_replaces_the_old_calls_unless_appending(tmp_path, append):
    path = tmp_path / "calls.json"
    live = OfflineModel(custom_output_text="Done.")
    with record(live, path) as model:
        await Agent(model).run("First")
    with record(live, path, append=append) as model:
        await Agent(model).run("Second")
    agent = Agent(ReplayModel(path))
    assert (await agent.run("Second")).output == "Done."
    if append:
        assert (await agent.run("First")).output == "Done."
    else:
        with pytest.raises(MissingRecording):
            await agent.run("First")


async def test_a_recording_can_leave_the_prompts_out(tmp_path):
    path = tmp_path / "calls.json"
    with record(OfflineModel(custom_output_text="OK"), path, preview=False) as model:
        await Agent(model).run("sensitive prompt")
    assert "sensitive prompt" not in path.read_text()
    assert (await Agent(ReplayModel(path)).run("sensitive prompt")).output == "OK"


async def test_a_changed_response_model_misses_instead_of_failing_to_validate(tmp_path):
    path = tmp_path / "calls.json"
    with record(OfflineModel(), path) as model:
        await Agent(model, output_type=int).run("Value?")
    with pytest.raises(MissingRecording):
        await Agent(ReplayModel(path), output_type=list[str]).run("Value?")


def test_a_block_that_raises_writes_no_cassette(tmp_path):
    path = tmp_path / "calls.json"
    with pytest.raises(RuntimeError, match="interrupted"), record(OfflineModel(), path):
        raise RuntimeError("interrupted")
    assert not path.exists()


@pytest.mark.parametrize("text, kept", [
    ("MetadataLookup00348", False), ("MetadataLookup100348", False), ("CA94110", True), ("id_10234", True),
])
def test_only_generated_names_lose_their_counter(text, kept):
    assert (_normalize(text) == text) is kept


def test_a_cassette_from_another_version_is_refused(tmp_path):
    path = tmp_path / "old.json"
    path.write_text(json.dumps({"version": 0, "calls": {}}))
    with pytest.raises(ValueError, match="record it again"):
        ReplayModel(path)


def test_overview_and_plain_language_checks_replay_structured_output(tmp_path):
    source = read({"orders": pd.DataFrame({"amount": [1, -2]})})
    path = tmp_path / "helpers.json"
    with record(OfflineModel(custom_output_args={"questions": ["Total?"]}), path) as model:
        source.overview(llm=model)
    sql = "SELECT * FROM orders WHERE amount < 0"
    with record(OfflineModel(custom_output_args={"query": sql}), path, append=True) as model:
        source.check("Amounts are positive", llm=model)
    with cassette(path) as model:
        assert source.overview(llm=model).questions == ["Total?"]
        result = source.check("Amounts are positive", llm=model)
    assert result.sql == sql and result.count == 1


def test_a_cassette_is_found_through_any_wrapper_or_fallback(tmp_path):
    from pydantic_ai.models.fallback import FallbackModel
    from pydantic_ai.models.wrapper import WrapperModel

    from lumen.notebook.testing import record, uses_cassette

    model = OfflineModel()
    assert not uses_cassette(WrapperModel(model)) and not uses_cassette(FallbackModel(model, OfflineModel()))
    with record(model, tmp_path / "calls.json") as recorder:
        assert uses_cassette(WrapperModel(WrapperModel(recorder)))
        assert uses_cassette(FallbackModel(OfflineModel(), WrapperModel(recorder)))


async def test_a_wrapped_cassette_still_bypasses_the_answer_cache(tmp_path, monkeypatch):
    from pydantic_ai.models.wrapper import WrapperModel

    import lumen.notebook.answer as answer_module

    from lumen.notebook.answer import aask

    monkeypatch.setattr(answer_module, "_settings", {"max_rows": 1_000_000, "llm": None, "cache": True})
    answer_module._answer_cache.clear()
    model = Scripted([TextPart("One.")], [TextPart("Two.")])
    source = DuckDBSource(uri=":memory:", tables=TABLES)
    with record(model.model, tmp_path / "calls.json") as recorder:
        wrapped = WrapperModel(recorder)
        await aask(source, "How many?", llm=wrapped)
        await aask(source, "How many?", llm=wrapped)
    assert len(model.requests) == 2 and not answer_module._answer_cache
