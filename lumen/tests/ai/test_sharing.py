
import pandas as pd
import pytest

try:
    import lumen.ai  # noqa
except ModuleNotFoundError:
    pytest.skip("lumen.ai could not be imported, skipping tests.", allow_module_level=True)

from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from lumen.ai.sharing import MASK, looks_like_pii, sharing
from lumen.ai.table_stats import (
    EXACT, ColumnStats, TableStats, render_column,
)
from lumen.ai.utils import describe_data_sync, get_schema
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


@pytest.mark.parametrize("column, values, expected", [
    ("customer_email", (), True),
    ("BillingAddress", (), True),
    ("date_of_birth", (), True),
    ("contact", ["a@b.com", "c@d.org", "x"], True),
    ("species", (), False),
    ("product_name", (), False),
    ("birth_rate", (), False),
    ("note", ["hello", "world"], False),
])
def test_looks_like_pii(column, values, expected):
    assert looks_like_pii(column, values) is expected


@pytest.mark.parametrize("share", ["schema", "none"])
def test_describe_data_keeps_values_out(frame, share):
    configure(share=share)
    summary = describe_data_sync(frame)
    assert SECRET_CITY not in summary and "98765" not in summary
    assert "city" in summary
    assert ("float64" in summary) is (share == "schema")


def test_describe_data_masks_personal_data(frame):
    configure(mask_pii=True)
    summary = describe_data_sync(frame)
    assert "ann@example.com" not in summary and MASK in summary
    assert SECRET_CITY in summary


async def test_get_schema_drops_values_and_then_types(frame):
    source = read({"t": frame})
    full = await get_schema(source, "t")
    assert "enum" in full["city"]
    configure(share="schema")
    schema = await get_schema(source, "t")
    assert schema["city"] == {"type": "str"} and "min" not in schema["amount"]
    configure(share="none")
    assert "type" not in (await get_schema(source, "t"))["amount"]


def test_table_stats_lines_follow_the_sharing_level():
    stats = TableStats(table="t", method=EXACT, rows=12, rows_exact=True)
    city = ColumnStats(name="city", type="VARCHAR", kind="string", nulls=0.0, distinct=3,
                       values=[[SECRET_CITY, 4], ["Oslo", 4], ["Lima", 4]], values_complete=True)
    email = ColumnStats(name="email", type="VARCHAR", kind="string", nulls=0.0, distinct=3,
                        examples=["ann@example.com"])
    assert SECRET_CITY in render_column(city, stats)
    configure(mask_pii=True)
    assert "ann@example.com" not in render_column(email, stats)
    assert SECRET_CITY in render_column(city, stats)
    configure(share="schema")
    assert render_column(city, stats) == "city VARCHAR 3 distinct"
    configure(share="none")
    assert render_column(city, stats) == "city"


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


def test_mask_frame_masks_string_dtype_columns():
    from lumen.ai.sharing import mask_frame

    configure(mask_pii=True)
    df = pd.DataFrame({"contact": pd.Series(["a@b.com", "c@d.org"], dtype="string"), "n": [1, 2]})
    masked = mask_frame(df)
    assert masked["contact"].tolist() == [MASK, MASK] and masked["n"].tolist() == [1, 2]


@pytest.mark.parametrize("env, expected", [("Schema", "schema"), (" NONE ", "none"), ("", "sample")])
def test_share_env_is_normalised(monkeypatch, env, expected):
    from lumen.ai.sharing import _env_share

    monkeypatch.setenv("LUMEN_AI_SHARE", env)
    assert _env_share() == expected


def test_bad_share_env_warns_and_shares_nothing(monkeypatch):
    from lumen.ai.sharing import _env_share

    monkeypatch.setenv("LUMEN_AI_SHARE", "names")
    with pytest.warns(UserWarning, match="LUMEN_AI_SHARE"):
        assert _env_share() == "none"


@pytest.mark.parametrize("env, expected", [("yes", True), ("ON", True), ("1", True), ("no", False), ("", False)])
def test_mask_pii_env_accepts_usual_spellings(monkeypatch, env, expected):
    from lumen.ai.sharing import _env_mask_pii

    monkeypatch.setenv("LUMEN_AI_MASK_PII", env)
    assert _env_mask_pii() is expected
