import pandas as pd
import pytest

try:
    import lumen.notebook  # noqa
except ModuleNotFoundError:
    pytest.skip("lumen.notebook could not be imported, skipping tests.", allow_module_level=True)

from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from lumen.notebook.checks import acheck
from lumen.sources.data import read


@pytest.fixture
def penguins():
    return read({"penguins": pd.DataFrame({
        "species": ["Adelie", "Gentoo", "Adelie", "Chinstrap"], "body_mass_g": [3700, 5000, 1500, -1],
    })})


class RuleLLM(FunctionModel):
    query = "SELECT * FROM penguins WHERE body_mass_g < 2000"

    def __init__(self):
        super().__init__(self.respond)

    def respond(self, messages, info):
        self.prompt = messages[-1].parts[0].content
        tool, = info.output_tools
        self.asked_for = tool.parameters_json_schema["properties"]["query"]["description"]
        return ModelResponse(parts=[ToolCallPart(tool.name, {"query": self.query})])


async def test_a_sql_rule_that_holds_passes(penguins):
    result = await acheck(penguins, "SELECT * FROM penguins WHERE body_mass_g > 100000")
    assert result and result.passed and result.count == 0
    assert repr(result) == "CheckResult(passed: SELECT * FROM penguins WHERE body_mass_g > 100000)"


async def test_a_sql_rule_that_breaks_returns_the_offending_rows(penguins):
    result = await acheck(penguins, "SELECT * FROM penguins WHERE body_mass_g <= 0")
    assert not result and result.count == 1
    assert result.rows.to_dict("records") == [{"species": "Chinstrap", "body_mass_g": -1}]


async def test_a_rule_ending_in_a_semicolon_still_runs(penguins):
    result = await acheck(penguins, "SELECT * FROM penguins WHERE body_mass_g <= 0;")
    assert result.count == 1


async def test_the_llm_writes_the_sources_own_dialect(penguins, monkeypatch):
    llm = RuleLLM()
    monkeypatch.setattr(type(penguins), "dialect", "postgres")
    result = await acheck(penguins, "no penguin weighs under 2 kg", llm=llm)
    assert result.count == 2
    assert llm.asked_for.startswith("One postgres SELECT")


async def test_a_failed_check_fails_an_assert_with_its_rows(penguins):
    result = await acheck(penguins, "SELECT * FROM penguins WHERE body_mass_g < 2000")
    with pytest.raises(AssertionError, match=r"(?s)failed, 2 rows break.*Chinstrap"):
        result.raise_()
    with pytest.raises(AssertionError):
        assert result


@pytest.mark.parametrize("rule", ["DELETE FROM penguins", "DROP TABLE penguins", "SELECT 1; DELETE FROM penguins"])
async def test_a_check_cannot_change_the_data(penguins, rule):
    with pytest.raises(ValueError, match="read-only"):
        await acheck(penguins, rule)
    assert len(penguins.execute("SELECT * FROM penguins")) == 4


async def test_a_plain_language_rule_is_turned_into_sql_by_the_llm(penguins):
    llm = RuleLLM()
    result = await acheck(penguins, "no penguin weighs under 2 kg", llm=llm)
    assert result.sql == RuleLLM.query and result.count == 2
    assert "Rule: no penguin weighs under 2 kg" in llm.prompt and "body_mass_g (" in llm.prompt


async def test_a_comparison_is_a_plain_language_rule(penguins):
    llm = RuleLLM()
    await acheck(penguins, "body_mass_g > 0", llm=llm)
    assert llm.prompt is not None


async def test_an_llm_query_that_writes_is_refused(penguins):
    llm = RuleLLM()
    llm.query = "DELETE FROM penguins"
    with pytest.raises(ValueError, match="read-only"):
        await acheck(penguins, "drop the bad rows", llm=llm)


async def test_a_check_keeps_the_input_type():
    pl = pytest.importorskip("polars")
    source = read({"t": pl.DataFrame({"x": [1, -1]})})
    result = await acheck(source, "SELECT * FROM t WHERE x < 0")
    assert isinstance(result.rows, pl.DataFrame)


def test_source_check_works_in_a_plain_test(penguins):
    assert penguins.check("SELECT * FROM penguins WHERE species IS NULL")


async def test_a_plain_language_rule_sends_names_only_when_nothing_is_shared(penguins):
    from lumen.notebook.answer import configure
    llm = RuleLLM()
    configure(share="none")
    try:
        await acheck(penguins, "no penguin weighs under 2 kg", llm=llm)
    finally:
        configure(share="sample")
    assert "penguins: species, body_mass_g" in llm.prompt and "(" not in llm.prompt.split("Tables and columns:")[1]


@pytest.mark.parametrize("query", [
    "SELECT * FROM secrets",
    "SELECT p.* FROM penguins p JOIN secrets s ON TRUE",
    "SELECT * FROM read_csv('elsewhere.csv')",
    # A CTE named after another table that reads that table
    "WITH secrets AS (SELECT * FROM secrets) SELECT * FROM penguins JOIN secrets ON TRUE",
    # A CTE is only visible inside the query that defines it
    "SELECT * FROM (WITH secrets AS (SELECT * FROM penguins) SELECT * FROM secrets) AS q, secrets",
    "SELECT * FROM penguins WHERE body_mass_g < (SELECT COUNT(*) FROM secrets)",
    "SELECT * FROM main.penguins",
    "SELECT * FROM memory.main.penguins",
])
async def test_a_check_limited_to_a_table_refuses_a_query_reading_another(query, monkeypatch):
    source = read({
        "penguins": pd.DataFrame({"body_mass_g": [1500, 3700]}), "secrets": pd.DataFrame({"token": ["hunter2"]}),
    })
    executed, execute = [], source.execute
    monkeypatch.setattr(source, "execute", lambda sql, *a, **k: (executed.append(sql), execute(sql, *a, **k))[1])
    llm = RuleLLM()
    llm.query = query
    with pytest.raises(ValueError, match="limited to 'penguins'"):
        await acheck(source, "no penguin weighs under 2 kg", table="penguins", llm=llm)
    assert not [sql for sql in executed if "broken" in sql]


@pytest.mark.parametrize("query", [
    "WITH light AS (SELECT * FROM Penguins WHERE body_mass_g < 2000) SELECT * FROM light",
    "WITH penguins AS (SELECT * FROM penguins) SELECT * FROM penguins WHERE body_mass_g < 2000",
    "SELECT * FROM (WITH p AS (SELECT * FROM penguins) SELECT * FROM p) AS q WHERE body_mass_g < 2000",
    "SELECT * FROM penguins p WHERE body_mass_g < (SELECT MIN(body_mass_g) + 1 FROM penguins)",
])
async def test_a_check_limited_to_a_table_runs_a_query_on_it_alone(query):
    source = read({
        "penguins": pd.DataFrame({"body_mass_g": [1500, 3700]}), "secrets": pd.DataFrame({"token": ["hunter2"]}),
    })
    llm = RuleLLM()
    llm.query = query
    result = await acheck(source, "no penguin weighs under 2 kg", table="penguins", llm=llm)
    assert result.count == 1
