import json

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pydantic_ai")

import lumen.notebook.answer as answer_module

from lumen.notebook.answer import aask, configure
from lumen.sources.duckdb import DuckDBSource
from lumen.tests.notebook._scripted import CHART_TURN, TABLES, Scripted

NOTEBOOK_TOOLS = {
    "list_tables", "describe_table", "distinct_values", "match_values", "run_sql",
    "add_sql", "add_chart", "update_chart", "set_config",
}

# The instructions and tool definitions every request of a notebook question sends, in characters
# (about four to a token): 12,973 now, and 25,998 with the dashboard agent's tools and instructions.
PREFIX_BUDGET = 14_500


@pytest.fixture(autouse=True)
def fresh_settings(monkeypatch):
    monkeypatch.setattr(answer_module, "_settings", {"max_rows": 1_000_000, "llm": None, "cache": False})
    monkeypatch.delenv("LUMEN_AI_BACKEND", raising=False)


class Sizing(Scripted):
    """Scripted, also keeping each request's instructions and tool definitions."""

    def __init__(self, *responses):
        super().__init__(*responses)
        self.infos = []

    def respond(self, messages, info):
        self.infos.append(info)
        return super().respond(messages, info)


def prefix(info) -> int:
    tools = [{"name": t.name, "description": t.description, "parameters": t.parameters_json_schema}
             for t in info.function_tools]
    return len(info.instructions or "") + len(json.dumps(tools))


async def ask_with(tables):
    source = DuckDBSource(uri=":memory:", tables=tables)
    model = Sizing(*CHART_TURN)
    configure(llm=model.model)
    try:
        answer = await aask(source, "Totals by region?")
    finally:
        source.close()
    assert answer.status == "success"
    return model.infos


async def test_a_simple_question_sends_only_the_tools_and_instructions_a_notebook_uses():
    infos = await ask_with(TABLES)

    assert len(infos) == len(CHART_TURN)
    for info in infos:
        assert {tool.name for tool in info.function_tools} == NOTEBOOK_TOOLS
        assert prefix(info) < PREFIX_BUDGET, prefix(info)
    # The same prefix on every request of the turn, so providers keep it cached
    assert len({(info.instructions, json.dumps([t.parameters_json_schema for t in info.function_tools])) for info in infos}) == 1
    for dashboard_only in ("add_metric", "add_map", "add_row_map", "add_text", "@name"):
        assert dashboard_only not in infos[0].instructions


async def test_a_source_of_several_tables_also_gets_suggest_joins():
    infos = await ask_with({**TABLES, "regions": "SELECT * FROM (VALUES ('north', 'N')) AS t(region, code)"})

    assert {tool.name for tool in infos[0].function_tools} == NOTEBOOK_TOOLS | {"suggest_joins"}
    assert "suggest_joins" in infos[0].instructions
