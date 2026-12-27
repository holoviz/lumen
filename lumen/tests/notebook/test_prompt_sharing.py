import pandas as pd
import pytest

pytest.importorskip("duckdb")
pytest.importorskip("lumen.notebook")

from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from lumen.data.sharing import MASK, sharing
from lumen.notebook.answer import aask, configure
from lumen.sources.data import read

# Values no prompt may contain unless sharing allows it
SECRET_CITY, SECRET_AMOUNT = "Zanzibar", 98765.4321


@pytest.fixture(autouse=True)
def default_sharing():
    yield
    sharing.param.update(share="sample", mask_pii=False)


@pytest.fixture
def frame():
    return pd.DataFrame({
        "city": [SECRET_CITY, "Oslo", "Lima"] * 4,
        "amount": [SECRET_AMOUNT, 1.0, 2.0] * 4,
        "email": ["ann@example.com", "bo@example.org", "cy@example.net"] * 4,
    })


async def _prompts_for_a_question(
    frame, query="SELECT city, SUM(amount) AS total FROM sales GROUP BY city"
) -> str:
    source = read({"sales": frame})
    prompts = []
    responses = iter([
        ToolCallPart("describe_table", {"table": "sales"}),
        ToolCallPart("add_sql", {"source": "data", "name": "totals", "sql": query}),
        TextPart("Done."),
    ])

    def reply(messages, info):
        prompts.extend(str(p.content) for p in messages[-1].parts if hasattr(p, "content"))
        return ModelResponse(parts=[next(responses)])

    answer = await aask(source, "Total per city?", llm=FunctionModel(reply))
    assert answer.status == "success"
    assert SECRET_CITY in answer.pipeline.data["city"].tolist()
    return "\n".join(prompts)


async def test_prompts_carry_values_at_sample(frame):
    # Shows the check below can see the values when they are sent
    assert SECRET_CITY in await _prompts_for_a_question(frame)


@pytest.mark.parametrize("share", ["schema", "none"])
async def test_prompts_carry_no_values_otherwise(frame, share):
    configure(share=share)
    prompts = await _prompts_for_a_question(frame)
    assert SECRET_CITY not in prompts and "98765" not in prompts and "example.com" not in prompts
    assert "city" in prompts


async def test_prompts_mask_personal_data(frame):
    configure(mask_pii=True)
    prompts = await _prompts_for_a_question(frame)
    assert "ann@example.com" not in prompts
    assert SECRET_CITY in prompts


async def test_prompts_mask_a_renamed_personal_column_by_its_values(frame):
    # The result summary only sees "c", so its values have to give it away
    configure(mask_pii=True)
    prompts = await _prompts_for_a_question(frame, "SELECT email AS c, city FROM sales")
    assert "@example." not in prompts
    # A row of the result summary, which only the summary path writes
    assert f"| {MASK} | {SECRET_CITY} |" in prompts
