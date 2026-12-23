import pandas as pd
import pytest

try:
    import lumen.notebook  # noqa
except ModuleNotFoundError:
    pytest.skip("lumen.notebook could not be imported, skipping tests.", allow_module_level=True)

from panel.tests.util import async_wait_until
from panel.ui import Button, FlexBox
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from lumen.notebook.answer import Answer, configure
from lumen.notebook.overview import aoverview
from lumen.sources.data import read


class QuestionsLLM(FunctionModel):
    def __init__(self):
        super().__init__(self.respond)

    def respond(self, messages, info):
        self.prompt = messages[-1].parts[0].content
        questions = [f"Question {i}?" for i in range(1, 6)]
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"questions": questions})])


@pytest.fixture
def messy_source():
    return read({"birds": pd.DataFrame({
        "weight": [1.0, 2.0, None, 4.0] * 10, "colony": ["north"] * 40, "wing": [10.5, 11.0, 12.5, 9.0] * 10,
    })})


async def test_overview_has_each_tables_columns_and_rows(messy_source):
    overview = await aoverview(messy_source, questions=False)
    assert overview.rows == {"birds": 40} and overview.sampled == {}
    columns = overview.columns["birds"].set_index("column")
    assert columns.loc["weight", "nulls (%)"] == 25.0 and columns.loc["colony", "distinct"] == 1
    assert columns.loc["wing", "max"] == 12.5


async def test_overview_flags_what_looks_wrong(messy_source):
    flags = " ".join((await aoverview(messy_source, questions=False)).flags["birds"])
    assert '"weight" (25.0% null)' in flags and 'Constant column(s) carrying no information: "colony"' in flags


async def test_overview_without_questions_makes_no_llm_call(messy_source):
    overview = await aoverview(messy_source, questions=False, llm=FunctionModel(lambda *_: pytest.fail("model called")))
    assert overview.questions == [] and overview.usage is None


async def test_overview_asks_the_llm_for_five_questions(messy_source):
    llm = QuestionsLLM()
    overview = await aoverview(messy_source, llm=llm)
    assert overview.questions == [f"Question {i}?" for i in range(1, 6)]
    assert len(overview.usage.records) == 1
    assert "Table birds (40 rows)" in llm.prompt and "weight,DOUBLE,1.0,4.0" in llm.prompt


async def test_overview_prompt_has_no_values_unless_samples_are_shared(messy_source):
    llm = QuestionsLLM()
    configure(share="schema")
    try:
        await aoverview(messy_source, llm=llm)
    finally:
        configure(share="sample")
    assert "weight,DOUBLE\n" in llm.prompt and "12.5" not in llm.prompt


async def test_clicking_a_question_asks_it_and_shows_the_answer(messy_source, monkeypatch):
    overview = await aoverview(messy_source, llm=QuestionsLLM())
    asked = []

    async def aask(question, **kwargs):
        assert kwargs["llm"] is overview._llm
        asked.append(question)
        return Answer(question=question, value="Forty birds.", status="success")

    monkeypatch.setattr(messy_source, "aask", aask)
    panel = overview.__panel__()
    buttons = next(part for part in panel if isinstance(part, FlexBox))
    assert [b.label for b in buttons if isinstance(b, Button)] == overview.questions
    buttons[1].clicks += 1
    answers = panel[-1]
    await async_wait_until(lambda: len(answers) == 1)
    assert asked == ["Question 2?"] and answers[0][0].object == "Forty birds."


async def test_overview_prompt_hides_the_ranges_of_personal_data():
    source = read({"people": pd.DataFrame({
        "date_of_birth": pd.to_datetime(["1961-03-04", "1999-12-31"]), "score": [1.5, 9.5],
    })})
    llm = QuestionsLLM()
    configure(mask_pii=True)
    try:
        await aoverview(source, llm=llm)
    finally:
        configure(mask_pii=False)
    assert "1961" not in llm.prompt and "1999" not in llm.prompt and "9.5" in llm.prompt


async def test_a_failed_question_button_shows_an_error(messy_source, monkeypatch):
    overview = await aoverview(messy_source, llm=QuestionsLLM())

    async def aask(question, **kwargs):
        raise RuntimeError("rate limited")

    monkeypatch.setattr(messy_source, "aask", aask)
    panel = overview.__panel__()
    buttons = next(part for part in panel if isinstance(part, FlexBox))
    buttons[0].clicks += 1
    answers = panel[-1]
    await async_wait_until(lambda: len(answers) == 1)
    assert answers[0].severity == "error" and "rate limited" in answers[0].object
    assert not buttons[0].loading


async def test_overview_outside_a_kernel_is_html(messy_source):
    overview = await aoverview(messy_source, llm=QuestionsLLM())
    bundle = overview._repr_mimebundle_()
    assert bundle["text/plain"] == "Overview(birds (40 rows); 3 flags, 5 questions)"
    assert "<h3>birds</h3>" in bundle["text/html"] and "<li>Question 5?</li>" in bundle["text/html"]


def test_source_overview_calls_the_llm_once(messy_source):
    llm = QuestionsLLM()
    overview = messy_source.overview(llm=llm)
    assert len(overview.questions) == 5 and str(overview).startswith("Overview(birds")


async def test_overview_says_when_its_statistics_are_from_a_sample(messy_source, monkeypatch):
    from lumen.ai.table_stats import ColumnStats, TableStats
    from lumen.notebook import overview as overview_module

    class SampledStore:
        async def ensure(self, source, tables, timeout=None):
            stats = TableStats(table="birds", rows=10_000_000, sample_size=10_000, ranges_exact=False,
                               columns=[ColumnStats(name="weight", type="DOUBLE", nulls=0.0, distinct=50, min=1.0, max=4.0)])
            return {"birds": stats}

    monkeypatch.setattr(overview_module, "get_stats_store", SampledStore)
    overview = await aoverview(messy_source, questions=False)
    assert overview.sampled == {"birds": 10_000}
    assert "from a sample of 10,000 rows" in overview.__panel__()[0].object
    assert "from a sample of 10,000 rows" in overview._repr_mimebundle_()["text/html"]


async def test_overview_prompt_has_names_only_when_nothing_is_shared(messy_source):
    llm = QuestionsLLM()
    configure(share="none")
    try:
        await aoverview(messy_source, llm=llm)
    finally:
        configure(share="sample")
    assert llm.prompt == "Table birds:\nweight\ncolony\nwing"
