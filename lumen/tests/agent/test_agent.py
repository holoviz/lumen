import json

from types import SimpleNamespace

import pytest

pytest.importorskip("duckdb")

from panel_flowdash import AssetModel
from panel_flowdash.agent import NotApplied, OutputUnavailable
from panel_flowdash.agent.ops import NothingChanged
from panel_flowdash.home import DataChip, set_chat_scope
from pydantic_ai import ModelRetry
from pydantic_ai.messages import (
    ModelRequest, ModelResponse, RetryPromptPart, TextPart, ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import FunctionModel

from lumen.agent import (
    AgentSession, _graph, assistant, data as data_module,
)
from lumen.agent.assistant import (
    INSTRUCTIONS, MAX_TOKENS, MODEL_SETTINGS, OTHER_MODEL_SETTINGS,
    REASONING_MAX_TOKENS, TOOL_BUNDLES, create_agent, model_settings_for,
    without_deferred,
)
from lumen.agent.authoring import (
    add_chart, add_map, add_sql, add_table, add_text, check_text, update_chart,
)
from lumen.agent.data import (
    check_data, data_toolset, describe_table, distinct_values, list_tables,
    run_sql,
)
from lumen.agent.headless import source_node_name
from lumen.flowdash import (
    DECKGL_ID, FILTER_ID, SOURCE_ALIASES_KEY, SOURCE_ID, SQL_ID, TABLE_ID,
    TABLE_VIEW_ID, bind_source, check_chart,
)
from lumen.flowdash.catalog import CATALOG_KEY, Catalog
from lumen.flowdash.home import chip_id
from lumen.sources.duckdb import DuckDBSource
from lumen.tests.agent._helpers import (
    BAR, BY_REGION, TABLES, script,
)

LOAD_TEXT = ToolCallPart("load_tools", {"bundle": "text"}, tool_call_id="load_text")
# Lumen's instructions without the guidance of the tools offered on demand
ON_DEMAND_INSTRUCTIONS = without_deferred(INSTRUCTIONS, TOOL_BUNDLES, TOOL_BUNDLES).strip()

try:
    from pydantic_ai.models.openai import OpenAIChatModel  # noqa: F401
    PYDANTIC_AI_OPENAI_AVAILABLE = True
except ImportError:
    # conda-forge's instructor pins openai<3.0 (pixi.toml's `ai` feature), but
    # pydantic-ai's openai/openrouter models need openai>=3.26.
    PYDANTIC_AI_OPENAI_AVAILABLE = False

def test_source_node_name():
    assert source_node_name(DuckDBSource(uri=":memory:", tables=TABLES)) == "data"
    assert source_node_name(DuckDBSource(uri=":memory:", tables=TABLES, name="california_schools")) == "california_schools"


async def test_list_tables(ctx):
    text = await list_tables(ctx)
    assert text.startswith("2 table(s) in source 'data' (duckdb SQL):")
    assert "status VARCHAR {paid:2, cancelled:1}" in text
    assert "customers" in text and "orders" in text


async def test_describe_table_renders_column_stats(ctx):
    text = await describe_table(ctx, "orders", "data")
    assert "status" in text and "paid" in text and "amount" in text
    with pytest.raises(ModelRetry, match="No table 'order'"):
        await describe_table(ctx, "order")


async def test_distinct_values(ctx):
    text = await distinct_values(ctx, "orders", "status", like="PAI")
    assert "'paid': 2" in text and "cancelled" not in text


async def test_run_sql_previews_and_refuses_writes(ctx, session):
    text = await run_sql(ctx, "SELECT status, COUNT(*) AS n FROM orders GROUP BY status")
    assert "2 rows x 2 columns" in text
    assert "read-only" in await run_sql(ctx, "DELETE FROM orders")
    assert "READ_TEXT" in await run_sql(ctx, "SELECT * FROM read_text('/etc/hosts')")
    assert "not a table of this source" in await run_sql(ctx, "SELECT * FROM duckdb_tables")
    assert "not a table of this source" in await run_sql(ctx, "SELECT * FROM missing")
    assert len(session.ops.nodes()) == 1


async def test_unknown_source_with_several_source_nodes(ctx, session):
    session.ops.add_node("Lumen/source", {"ref": "data"}, name="other")
    with pytest.raises(ModelRetry, match="The sources are: data, other"):
        await list_tables(ctx, "orders")


async def test_a_table_read_without_a_source_is_found_on_source_nodes_of_one_source(ctx, session):
    session.ops.add_node("Lumen/source", {"ref": "data"}, name="other")
    assert "order_id" in await describe_table(ctx, "orders")


def _energy_sources(session):
    """Two sources the app provides that both have the tables ``plants`` and ``sites``."""
    tables = {"plants": "SELECT 1 AS mw", "sites": "SELECT 'a' AS site"}
    for ref in ("energy", "energy_2"):
        bind_source(session.editor, DuckDBSource(uri=":memory:", tables=tables), ref)


async def test_a_table_of_several_sources_asks_for_the_source(ctx, session):
    _energy_sources(session)
    with pytest.raises(ModelRetry) as info:
        await describe_table(ctx, "plants")
    assert str(info.value) == (
        "'plants' is a table of several sources: energy, energy_2. Pass the one to read as source."
    )
    with pytest.raises(ModelRetry, match=r"^There are several sources, so pass one as source: data, energy, energy_2"):
        await run_sql(ctx, "SELECT 1")


async def test_a_table_turned_off_on_one_source_is_found_on_the_other(ctx, session):
    _energy_sources(session)
    session.editor.context[CATALOG_KEY] = Catalog({"energy": frozenset({"plants"})})
    assert "mw" in await describe_table(ctx, "plants")
    session.editor.context[CATALOG_KEY] = Catalog({"energy": frozenset({"plants"}), "energy_2": frozenset({"plants"})})
    with pytest.raises(ModelRetry) as info:
        await describe_table(ctx, "plants")
    assert str(info.value).startswith("There are several sources, so pass one as source"), info.value
    assert "table of several sources" not in str(info.value)


async def test_a_table_outside_the_chat_s_data_on_one_source_is_found_on_the_other(ctx, session):
    _energy_sources(session)
    session.editor.dashboard = AssetModel(asset_id="chat", user_id="me", title="Plants", kind="chat")
    chips = [chip_id("energy", "sites"), chip_id("energy_2", "plants")]
    set_chat_scope(session.editor.dashboard, [DataChip(id=chip, label=chip) for chip in chips])
    assert "mw" in await describe_table(ctx, "plants")


async def test_add_sql_waits_for_the_edited_node_to_settle_before_reading_it(ctx, session, monkeypatch):
    waited = []

    async def settled(names=None, downstream=False, timeout=None):
        waited.append((list(names), downstream, names[0] in _graph.nodes(session.ops)))
        return True

    name = "paid_by_region"
    monkeypatch.setattr(session.ops, "settled", settled)
    await add_sql(ctx, "data", name, BY_REGION)
    await add_sql(ctx, "data", name, BY_REGION.replace("paid", "cancelled"))
    await add_sql(ctx, name, "regions", f"SELECT region FROM {name}")
    assert waited == [([name], False, True), ([name], False, True), (["regions"], False, True)]


async def test_add_sql_places_node_and_previews(ctx, session):
    text = await add_sql(ctx, "data", "paid_by_region", BY_REGION)

    assert text.startswith("Placed SQL node 'paid_by_region': 1 rows x 2 columns")
    assert "east" in text and "No data-quality problems found." in text
    yaml = session.graph()
    assert "paid_by_region:\n    component: Lumen/sql" in yaml
    assert "from: data.source\n    to: paid_by_region.source" in yaml


@pytest.mark.parametrize("sql, error", [
    ("DROP TABLE orders", "read-only"),
    ("SELECT 1 AS one", "reads no table"),
    ("SELECT amont FROM orders", "Binder Error"),
])
async def test_add_sql_retries_with_engine_error(ctx, session, sql, error):
    with pytest.raises(ModelRetry, match=error):
        await add_sql(ctx, "data", "result", sql)
    assert [node["name"] for node in session.ops.nodes()] == ["data"]


async def test_add_sql_refuses_a_name_taken_by_another_kind(ctx, session):
    add_text(ctx, "heading", "result", "Results")
    with pytest.raises(ModelRetry, match="'result' is already a heading node, so no SQL can take its name"):
        await add_sql(ctx, "data", "result", BY_REGION)
    assert [node["name"] for node in session.ops.nodes()] == ["data", "result"]


async def test_check_data_lints_result(ctx):
    assert "check_data" in data_toolset(check=True).tools and "check_data" not in data_toolset().tools
    await add_sql(ctx, "data", "statuses", "SELECT status FROM orders")
    assert "Duplicate" in check_data(ctx, "statuses") or "duplicate" in check_data(ctx, "statuses")
    with pytest.raises(ModelRetry, match="No node 'nothing'"):
        check_data(ctx, "nothing")


async def test_add_chart_places_view(ctx, session):
    await add_sql(ctx, "data", "paid_by_region", BY_REGION)
    assert add_chart(ctx, "paid_by_region", "paid_chart", BAR) == "Placed chart 'paid_chart' (bar) of 'paid_by_region'."
    assert "from: paid_by_region.result\n    to: paid_chart.data" in session.graph()


def test_check_chart():
    columns = ["region", "total"]
    assert check_chart({**BAR, "data": {"name": "x"}}, columns) == BAR
    with pytest.raises(ValueError, match="URLs"):
        check_chart({**BAR, "encoding": {**BAR["encoding"], "href": {"field": "region"}}}, columns)
    with pytest.raises(ValueError, match="fields the data does not have: revenue"):
        check_chart({"mark": "bar", "encoding": {"x": {"field": "revenue", "type": "quantitative"}}}, columns)
    with pytest.raises(ValueError, match="remove `data`"):
        check_chart({**BAR, "data": {"url": "https://example.com/data.csv"}}, columns)
    with pytest.raises(ValueError, match="Invalid Vega-Lite spec"):
        check_chart({"mark": "nonsense", "encoding": {}}, columns)
    derived = {"mark": "bar", "transform": [{"calculate": "datum.total * 2", "as": "double"}],
               "encoding": {"x": {"field": "region", "type": "nominal"}, "y": {"field": "double", "type": "quantitative"}}}
    assert check_chart(derived, columns) == derived


async def test_add_chart_retries_unknown_node_and_fields(ctx):
    with pytest.raises(ModelRetry, match="No node 'nothing'"):
        add_chart(ctx, "nothing", "chart", BAR)
    await add_sql(ctx, "data", "statuses", "SELECT status FROM orders")
    with pytest.raises(ModelRetry, match="Its columns are: status"):
        add_chart(ctx, "statuses", "chart", BAR)


async def test_list_tables_names_dialect_notes_and_placed_nodes(ctx, session):
    await add_sql(ctx, "data", "paid_by_region", BY_REGION)
    text = await list_tables(ctx)
    assert "(duckdb SQL)" in text
    assert "BY c.region" in text or "GROUP BY c.region" in text
    assert "- paid_by_region (SQL; columns: region, total)" in text


async def test_instructions_and_tools_stay_the_same_across_a_conversation():
    seen = []

    def respond(messages, info):
        seen.append((info.instructions, sorted(tool.name for tool in info.function_tools)))
        responses = sum(isinstance(m, ModelResponse) for m in messages)
        if responses == 0:
            return ModelResponse(parts=[ToolCallPart("list_tables", {})])
        if responses == 1:
            return ModelResponse(parts=[ToolCallPart("add_sql", {"source": "data", "name": "paid_by_region", "sql": BY_REGION})])
        return ModelResponse(parts=[TextPart("Done.")])

    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), FunctionModel(respond))
    try:
        await session.ask("Paid totals by region")
        await session.ask("And again")
    finally:
        session.close()

    assert len(seen) == 4 and len({instructions for instructions, _ in seen}) == 1
    assert len({tuple(tools) for _, tools in seen}) == 1
    assert ON_DEMAND_INSTRUCTIONS in seen[0][0]
    tools = seen[0][1]
    expected = [
        "add_chart", "add_sql", "add_table", "describe_table", "distinct_values",
        "list_tables", "load_tools", "match_values", "remove_node", "run_sql", "set_config",
        "suggest_joins", "update_chart",
    ]
    assert tools == expected


async def test_a_headless_session_has_a_dashboard_open_to_title():
    model, _ = script([ToolCallPart("set_title", {"title": "Paid orders"})], [TextPart("Done.")])
    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), model,
                           agent=create_agent(model, dashboard_tools="layout"))
    try:
        turn = await session.ask("Call the dashboard Paid orders")
    finally:
        session.close()
    assert turn.error is None
    assert "title: Paid orders" in turn.graph
    assert "No dashboard is open" not in " ".join(turn.tool_results.values())


async def test_agent_cannot_point_a_source_node_at_a_source_the_app_does_not_provide():
    model, _ = script(
        [ToolCallPart("set_config", {"name": "data", "config": {"ref": "other"}})],
        [TextPart("Done.")],
    )
    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), model, agent=create_agent(model, dashboard_tools=None))
    before = session.graph()
    try:
        turn = await session.ask("Point the dashboard at another database")
    finally:
        session.close()

    assert turn.error is None
    assert "The app provides no source `other`" in " ".join(turn.tool_results.values())
    assert turn.graph == before and turn.changed == []


async def test_agent_places_and_configures_a_source_node_without_approval():
    decisions = []
    model, _ = script(
        [ToolCallPart("add_node", {"component": "Lumen/source", "config": {"ref": "data"}, "name": "second"})],
        [ToolCallPart("set_config", {"name": "second", "config": {"ref": "data"}})],
        [TextPart("Done.")],
    )
    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), model,
                           approve=lambda tool, args: decisions.append(tool) or False,
                           agent=create_agent(model, dashboard_tools=None))
    try:
        turn = await session.ask("Add a second source node")
    finally:
        session.close()

    assert decisions == []
    assert turn.error is None and turn.nodes == ["second"]


async def test_concurrent_sessions_keep_their_own_sources():
    quiet = FunctionModel(lambda m, i: ModelResponse([TextPart("ok")]))
    first = AgentSession(DuckDBSource(uri=":memory:", tables={"a_table": "SELECT 1 AS x"}), quiet)
    second = AgentSession(DuckDBSource(uri=":memory:", tables={"b_table": "SELECT 2 AS y"}), quiet)
    try:
        first.ops.replace_yaml(first.ops.get_dashboard())
        assert _graph.output(first.ops, "data", "source") is first.source
        assert _graph.output(second.ops, "data", "source") is second.source
        second.close()
        first.ops.replace_yaml(first.ops.get_dashboard())
        assert _graph.output(first.ops, "data", "source") is first.source
    finally:
        first.close()


async def test_agent_retries_bad_query_and_answers_from_node():
    model, requests = script(
        [ToolCallPart("list_tables", {}, tool_call_id="c0")],
        [ToolCallPart("add_sql", {"source": "data", "name": "paid_by_region", "sql": BY_REGION.replace("amount", "amont")}, tool_call_id="c1")],
        [ToolCallPart("add_sql", {"source": "data", "name": "paid_by_region", "sql": BY_REGION}, tool_call_id="c2")],
        [ToolCallPart("add_chart", {"data": "paid_by_region", "name": "paid_chart", "spec": BAR}, tool_call_id="c3")],
        [TextPart("East has 50 in paid orders.")],
    )
    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), model)
    try:
        turn = await session.ask("Paid totals by region as a bar chart")
    finally:
        session.close()

    retry, placed = requests[2].parts[0], requests[3].parts[0]
    assert isinstance(retry, RetryPromptPart) or retry.outcome == "retried"
    assert "amont" in str(retry.content)
    assert isinstance(placed, ToolReturnPart) and getattr(placed, "outcome", "success") == "success"
    assert turn.error is None
    assert turn.output == "East has 50 in paid orders."
    assert turn.nodes == ["paid_by_region", "paid_chart"]
    assert turn.changed == []
    assert len(turn.responses) == 5
    assert sum(isinstance(m, ModelRequest) for m in turn.messages) == 5
    assert "WHERE\n          o.status = 'paid'" in turn.graph


async def test_follow_up_changes_node_in_same_graph():
    model, _ = script(
        [ToolCallPart("list_tables", {})],
        [ToolCallPart("add_sql", {"source": "data", "name": "paid_by_region", "sql": BY_REGION})],
        [TextPart("Done.")],
        [ToolCallPart("set_config", {"name": "paid_by_region", "config": {"sql": BY_REGION.replace("GROUP", "AND c.region = 'west' GROUP")}})],
        [TextPart("Only west.")],
    )
    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), model)
    try:
        first = await session.ask("Paid totals by region")
        second = await session.ask("Only west")
    finally:
        session.close()

    assert first.nodes == ["paid_by_region"]
    assert second.nodes == [] and second.changed == ["paid_by_region"]
    assert "c.region = 'west'" in second.graph


async def test_a_failed_turn_never_reports_the_credentials_its_error_quotes():
    def fail(messages, info):
        raise RuntimeError(
            "POST https://bot:pa55-in-url@api.example.com/v1/chat?api_key=sk-query-secret failed, "
            "Authorization: Bearer sk-bearer-secret"
        )

    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), FunctionModel(fail))
    try:
        turn = await session.ask("Anything")
    finally:
        session.close()

    assert turn.error is not None and turn.error.startswith("RuntimeError: POST https://")
    for secret in ("pa55-in-url", "sk-query-secret", "sk-bearer-secret"):
        assert secret not in turn.error


async def test_failed_run_keeps_usage_of_its_responses():
    calls = []

    def fail(messages, info):
        calls.append(1)
        if len(calls) == 1:
            return ModelResponse(parts=[ToolCallPart("list_tables", {})])
        return ModelResponse(parts=[ToolCallPart("add_sql", {"source": "data", "name": "x", "sql": "SELECT nope FROM orders"})])

    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), FunctionModel(fail))
    try:
        turn = await session.ask("Anything")
    finally:
        session.close()

    assert turn.error is not None and "retries" in turn.error
    assert len(turn.responses) == len(calls) == 15
    assert turn.messages == []


class OpenAIFunctionModel(FunctionModel):
    @property
    def system(self) -> str:
        return "openai"


@pytest.mark.skipif(not PYDANTIC_AI_OPENAI_AVAILABLE, reason="conda-forge's instructor caps openai<3.0, below what pydantic-ai's openai support needs")
def test_openai_models_keep_openai_settings_and_others_get_neutral_ones():
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
    from pydantic_ai.models.openrouter import OpenRouterModel
    from pydantic_ai.providers.azure import AzureProvider
    from pydantic_ai.providers.openai import OpenAIProvider
    from pydantic_ai.providers.openrouter import OpenRouterProvider

    openai = OpenAIProvider(api_key="x")
    assert model_settings_for(OpenAIResponsesModel("gpt-6-luna", provider=openai)) == MODEL_SETTINGS
    assert model_settings_for(OpenAIChatModel("gpt-6-luna", provider=openai)) == MODEL_SETTINGS
    azure = OpenAIChatModel("gpt-6-luna", provider=AzureProvider(
        azure_endpoint="https://x.openai.azure.com", api_version="2024-12-01-preview", api_key="x"))
    assert azure.system == "azure" and model_settings_for(azure) == MODEL_SETTINGS
    haiku = OpenRouterModel("anthropic/claude-haiku-5.5", provider=OpenRouterProvider(api_key="x"))
    assert model_settings_for(haiku) == OTHER_MODEL_SETTINGS == {"thinking": False, "max_tokens": 1000, "cache": True}


@pytest.fixture(autouse=True)
def forget_reasoners(monkeypatch):
    monkeypatch.setattr(assistant, "REASONERS", set())
    monkeypatch.setattr(assistant, "REASONING_LEVELS", assistant.REASONING_LEVELS.copy())


def openrouter(name, refuse=None, reasoning_tokens=0, cut_off=None, provider="openrouter"):
    """
    A model answering "ok" through a mock transport to an OpenRouter (or
    ``provider="openai"``) chat endpoint, refusing requests ``refuse``
    returns an error for, and reporting ``reasoning_tokens`` of reasoning in
    each answer. A request ``cut_off`` returns true for gets reasoning only,
    cut off at its ``max_tokens``.
    """
    import httpx

    from openai import AsyncOpenAI

    bodies = []

    def respond(request):
        body = json.loads(request.content)
        bodies.append(body)
        if refuse is not None and (message := refuse(body)):
            return httpx.Response(400, json={"error": {"message": message, "code": 400}})
        message, finish, reasoning = {"role": "assistant", "content": "ok"}, "stop", reasoning_tokens
        if cut_off is not None and cut_off(body):
            detail = {"type": "reasoning.text", "text": "Thinking", "index": 0, "format": "google-gemini-v1"}
            message, finish, reasoning = {"role": "assistant", "content": None, "reasoning_details": [detail]}, "length", body["max_tokens"]
        usage = {"prompt_tokens": 1, "completion_tokens": 1 + reasoning, "total_tokens": 2 + reasoning,
                 "completion_tokens_details": {"reasoning_tokens": reasoning}}
        if body.get("stream"):
            chunk = {"id": "x", "object": "chat.completion.chunk", "created": 0, "provider": "Test", "model": name,
                     "choices": [{"index": 0, "finish_reason": finish, "delta": message}], "usage": usage}
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 0, "provider": "Test", "model": name, "usage": usage,
            "choices": [{"index": 0, "finish_reason": finish, "message": message}],
        })

    client = AsyncOpenAI(api_key="x", base_url="https://openrouter.test/api/v1", max_retries=0,
                         http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)))
    if provider == "openai":
        from pydantic_ai.models.openai import OpenAIChatModel
        from pydantic_ai.providers.openai import OpenAIProvider
        return OpenAIChatModel(name, provider=OpenAIProvider(openai_client=client)), bodies

    from pydantic_ai.models.openrouter import OpenRouterModel
    from pydantic_ai.providers.openrouter import OpenRouterProvider
    return OpenRouterModel(name, provider=OpenRouterProvider(openai_client=client)), bodies


async def ask(model, *prompts):
    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), model)
    try:
        return [await session.ask(prompt) for prompt in prompts]
    finally:
        session.close()


@pytest.mark.skipif(not PYDANTIC_AI_OPENAI_AVAILABLE, reason="conda-forge's instructor caps openai<3.0, below what pydantic-ai's openai support needs")
async def test_requests_to_an_anthropic_model_on_openrouter_turn_reasoning_off_and_cache_the_prompt():
    model, bodies = openrouter("anthropic/claude-haiku-5.5")
    await ask(model, "Hi")

    body = bodies[0]
    assert body["reasoning"] == {"effort": "none"} and "reasoning_effort" not in body
    assert body["max_tokens"] == 1000
    breakpoints = {"type": "ephemeral", "ttl": "5m"}
    # FlowDash writes the instructions at each run, so pydantic-ai leaves the breakpoint off them.
    # The one after the last message covers them within a turn, but not across turns, since
    # stubbing rewrites an earlier turn, nor across conversations, until panel-flowdash gives them
    # a stable form again.
    assert body["messages"][-1]["content"][-1]["cache_control"] == breakpoints
    assert body["tools"][-1]["cache_control"] == breakpoints


@pytest.mark.skipif(not PYDANTIC_AI_OPENAI_AVAILABLE, reason="conda-forge's instructor caps openai<3.0, below what pydantic-ai's openai support needs")
async def test_a_model_known_to_always_reason_gets_its_lowest_effort_and_room_to_reason():
    model, bodies = openrouter("google/gemini-3.8-flash")
    await ask(model, "Hi")

    # pydantic-ai-slim before 2.67 sends "low", the lowest effort it knew of for these routes.
    assert bodies[0]["reasoning"] in ({"effort": "minimal"}, {"effort": "low"})
    assert bodies[0]["max_tokens"] == REASONING_MAX_TOKENS


@pytest.mark.skipif(not PYDANTIC_AI_OPENAI_AVAILABLE, reason="conda-forge's instructor caps openai<3.0, below what pydantic-ai's openai support needs")
async def test_a_model_that_reasons_with_reasoning_off_gets_room_to_reason_from_its_next_request():
    model, bodies = openrouter("google/gemini-4-hydrogen", reasoning_tokens=300)
    await ask(model, "Hi", "Again")

    assert [effort(body) for body in bodies] == ["none", "none"]
    assert [body["max_tokens"] for body in bodies] == [MAX_TOKENS, REASONING_MAX_TOKENS]


@pytest.mark.skipif(not PYDANTIC_AI_OPENAI_AVAILABLE, reason="conda-forge's instructor caps openai<3.0, below what pydantic-ai's openai support needs")
async def test_a_model_that_does_not_reason_keeps_the_output_cap():
    model, bodies = openrouter("google/gemini-4-hydrogen")
    await ask(model, "Hi", "Again")

    assert [body["max_tokens"] for body in bodies] == [MAX_TOKENS, MAX_TOKENS]


@pytest.mark.skipif(not PYDANTIC_AI_OPENAI_AVAILABLE, reason="conda-forge's instructor caps openai<3.0, below what pydantic-ai's openai support needs")
async def test_a_first_response_that_spends_the_cap_on_reasoning_is_asked_again_with_room_to_reason():
    model, bodies = openrouter("google/gemini-4-hydrogen", cut_off=lambda body: body["max_tokens"] == MAX_TOKENS)
    turn, = await ask(model, "Hi")

    assert turn.error is None and turn.output == "ok"
    assert [body["max_tokens"] for body in bodies] == [MAX_TOKENS, REASONING_MAX_TOKENS]


@pytest.mark.skipif(not PYDANTIC_AI_OPENAI_AVAILABLE, reason="conda-forge's instructor caps openai<3.0, below what pydantic-ai's openai support needs")
async def test_a_new_session_gives_a_model_known_to_reason_room_from_its_first_request():
    model, bodies = openrouter("google/gemini-4-hydrogen", reasoning_tokens=300)
    await ask(model, "Hi")
    await ask(model, "Again")

    assert [body["max_tokens"] for body in bodies] == [MAX_TOKENS, REASONING_MAX_TOKENS]


@pytest.mark.skipif(not PYDANTIC_AI_OPENAI_AVAILABLE, reason="conda-forge's instructor caps openai<3.0, below what pydantic-ai's openai support needs")
async def test_reasoning_text_without_a_reasoning_token_count_counts_as_reasoning():
    model, bodies = openrouter("google/gemini-4-hydrogen", cut_off=lambda body: len(bodies) == 1)
    await ask(model, "Hi", "Again")

    assert [body["max_tokens"] for body in bodies] == [MAX_TOKENS, REASONING_MAX_TOKENS, REASONING_MAX_TOKENS]


@pytest.mark.skipif(not PYDANTIC_AI_OPENAI_AVAILABLE, reason="conda-forge's instructor caps openai<3.0, below what pydantic-ai's openai support needs")
async def test_an_openai_model_that_reasons_with_reasoning_off_gets_room_to_reason_from_its_next_request():
    model, bodies = openrouter("gpt-6-luna", reasoning_tokens=300, provider="openai")
    await ask(model, "Hi", "Again")

    assert [body["reasoning_effort"] for body in bodies] == ["none", "none"]
    assert [body.get("max_completion_tokens", body.get("max_tokens")) for body in bodies] == [MAX_TOKENS, REASONING_MAX_TOKENS]


@pytest.mark.parametrize("profile, settings, may_reason", [
    ({}, {"thinking": False}, False),
    ({"thinking_always_enabled": True}, {"thinking": False}, True),
    ({}, {"thinking": "low"}, True),
    ({}, {"openai_reasoning_effort": "low"}, True),
    ({"supports_thinking": True, "thinking_enabled_by_default": True}, {}, True),
    ({"supports_thinking": True}, {}, False),
])
def test_a_request_may_reason_by_its_settings_or_the_models_profile(profile, settings, may_reason):
    assert assistant._may_reason(SimpleNamespace(profile=profile), settings) is may_reason


MANDATORY = "Reasoning is mandatory for this endpoint and cannot be disabled."


def effort(body):
    return body.get("reasoning", {}).get("effort")


@pytest.mark.skipif(not PYDANTIC_AI_OPENAI_AVAILABLE, reason="conda-forge's instructor caps openai<3.0, below what pydantic-ai's openai support needs")
@pytest.mark.parametrize("route", ["", ":nitro"])
async def test_sonnet_56_starts_at_low_effort_without_a_rejected_request(route):
    model, bodies = openrouter(f"anthropic/claude-sonnet-5.6{route}", refuse=lambda body: MANDATORY if effort(body) == "none" else None)
    turn, = await ask(model, "Hi")

    assert turn.error is None and turn.output == "ok"
    assert [effort(body) for body in bodies] == ["low"]
    assert bodies[0]["max_tokens"] == REASONING_MAX_TOKENS


@pytest.mark.skipif(not PYDANTIC_AI_OPENAI_AVAILABLE, reason="conda-forge's instructor caps openai<3.0, below what pydantic-ai's openai support needs")
async def test_a_model_refusing_reasoning_off_is_asked_again_at_low_effort():
    model, bodies = openrouter("z-ai/glm-9-unknown", refuse=lambda body: MANDATORY if effort(body) == "none" else None)
    first, second = await ask(model, "Hi", "Again")
    fresh, = await ask(model, "New session")

    assert first.error is None and first.output == "ok" and second.error is None and fresh.error is None
    assert [effort(body) for body in bodies] == ["none", "low", "low", "low"]
    assert [body["max_tokens"] for body in bodies] == [MAX_TOKENS, *[REASONING_MAX_TOKENS] * 3]
    assert model_settings_for(model)["thinking"] == "low"


@pytest.mark.skipif(not PYDANTIC_AI_OPENAI_AVAILABLE, reason="conda-forge's instructor caps openai<3.0, below what pydantic-ai's openai support needs")
async def test_a_model_refusing_low_effort_too_is_asked_again_with_its_default_reasoning():
    model, bodies = openrouter("z-ai/glm-9-unknown", refuse=lambda body: MANDATORY if "reasoning" in body else None)
    first, second = await ask(model, "Hi", "Again")
    fresh, = await ask(model, "New session")

    assert first.error is None and second.error is None and fresh.error is None
    assert [effort(body) for body in bodies] == ["none", "low", None, None, None]
    assert [body["max_tokens"] for body in bodies] == [MAX_TOKENS, *[REASONING_MAX_TOKENS] * 4]


async def test_a_rejected_request_without_an_http_status_is_asked_again_too():
    from pydantic_ai.exceptions import (
        ModelRequestRejectedError, RetryModelRequest,
    )

    from lumen.agent.assistant import ReasoningRequired

    capability = ReasoningRequired()
    request = SimpleNamespace(model=SimpleNamespace(system="grpc", model_name="m"), model_settings={"thinking": False})
    with pytest.raises(RetryModelRequest):
        await capability.on_model_request_error(None, request_context=request,
                                                error=ModelRequestRejectedError(model_name="m", message=MANDATORY))
    assert model_settings_for(request.model)["thinking"] == "low"


@pytest.mark.skipif(not PYDANTIC_AI_OPENAI_AVAILABLE, reason="conda-forge's instructor caps openai<3.0, below what pydantic-ai's openai support needs")
async def test_other_bad_requests_are_not_asked_again():
    model, bodies = openrouter("z-ai/glm-9-unknown", refuse=lambda body: "Invalid tool schema")
    turn, = await ask(model, "Hi")

    assert turn.error is not None and len(bodies) == 1


async def test_a_model_picked_for_a_run_gets_its_own_settings_under_the_hosts():
    seen = []

    def respond(messages, info):
        seen.append(info.model_settings)
        return ModelResponse(parts=[TextPart("ok")])

    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), FunctionModel(respond))
    try:
        await session.agent.run("Hi", deps=session.deps)
        await session.agent.run("Hi", deps=session.deps, model=OpenAIFunctionModel(respond), model_settings={"temperature": 0})
    finally:
        session.close()

    assert seen[0] == {"max_tokens": 1000}
    assert seen[1] == {**MODEL_SETTINGS, "temperature": 0}


async def test_host_model_settings_replace_the_defaults():
    seen = []

    def respond(messages, info):
        seen.append(info.model_settings)
        return ModelResponse(parts=[TextPart("ok")])

    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), OpenAIFunctionModel(respond),
                           model_settings={"openai_reasoning_effort": "low"})
    try:
        await session.ask("Hi")
    finally:
        session.close()
    assert seen == [{"openai_reasoning_effort": "low"}]


async def test_data_agent_leaves_out_flowdash_instructions_and_catalogue():
    seen = []

    def respond(messages, info):
        seen.append(info.instructions)
        return ModelResponse(parts=[TextPart("ok")])

    model = FunctionModel(respond)
    for agent in (None, create_agent(model, dashboard_tools=None)):
        session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), model, agent=agent)
        try:
            await session.ask("Hi")
        finally:
            session.close()
    data, dashboard = seen
    # FlowDash's own text, whatever it says, precedes Lumen's in the dashboard agent's instructions.
    flowdash, lumen, _ = dashboard.partition(ON_DEMAND_INSTRUCTIONS)
    flowdash = flowdash.strip()
    assert lumen and flowdash and flowdash not in data
    assert data.startswith(ON_DEMAND_INSTRUCTIONS) and "Components you may place" not in data
    assert "Components you may place" in dashboard


async def test_lookups_are_stubbed_when_the_next_turn_starts():
    from lumen.agent.history import SUPERSEDED

    model, requests = script(
        [ToolCallPart("list_tables", {}, tool_call_id="l1")],
        [ToolCallPart("add_sql", {"source": "data", "name": "paid_by_region", "sql": BY_REGION}, tool_call_id="a1")],
        [TextPart("Done.")],
        [TextPart("Still done.")],
    )
    seen = []
    inner = model.function

    def respond(messages, info):
        seen.append([part.content for m in messages if isinstance(m, ModelRequest) for part in m.parts
                     if isinstance(part, ToolReturnPart) and part.tool_name == "list_tables"])
        return inner(messages, info)

    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), FunctionModel(respond))
    try:
        turn = await session.ask("Paid totals by region")
        await session.ask("And now?")
    finally:
        session.close()

    # Within the run the history only grows, so its prefix stays cacheable.
    assert seen[1][0].startswith("2 table(s)") and seen[2][0].startswith("2 table(s)")
    assert seen[3] == [SUPERSEDED]
    assert turn.error is None and turn.nodes == ["paid_by_region"]


async def test_model_trace_records_the_stubbed_history(tmp_path):
    from panel_agents.adapters.model_trace import load_messages
    from pydantic_ai.messages import ModelMessagesTypeAdapter

    model, _ = script(
        [ToolCallPart("list_tables", {}, tool_call_id="l1")],
        [ToolCallPart("add_sql", {"source": "data", "name": "paid_by_region", "sql": BY_REGION}, tool_call_id="a1")],
        [TextPart("Done.")],
        [TextPart("Still done.")],
    )
    trace = tmp_path / "trace.jsonl"
    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), model, trace=trace)
    try:
        await session.ask("Paid totals by region")
        await session.ask("And now?")
        held = ModelMessagesTypeAdapter.dump_python(session.runner.messages, mode="json")
    finally:
        session.close()
    recorded = ModelMessagesTypeAdapter.dump_python(load_messages(trace), mode="json")
    strip = lambda ms: [{k: v for k, v in m.items() if k not in ("metadata", "timestamp")} for m in ms]
    assert strip(recorded) == strip(held)
    assert any("rewind" in line for line in trace.read_text().splitlines())


async def test_instructions_and_tools_are_the_same_for_every_source():
    import json

    seen = []

    def respond(messages, info):
        seen.append((info.instructions, json.dumps([(t.name, t.description, t.parameters_json_schema) for t in info.function_tools])))
        return ModelResponse(parts=[TextPart("ok")])

    for tables in (TABLES, {"other": "SELECT 1 AS x"}):
        session = AgentSession(DuckDBSource(uri=":memory:", tables=tables, name="warehouse"), FunctionModel(respond))
        try:
            await session.ask("Hi")
        finally:
            session.close()
    assert seen[0] == seen[1]


async def test_dashboard_tool_presets():
    seen = []

    def respond(messages, info):
        seen.append(sorted(tool.name for tool in info.function_tools))
        return ModelResponse(parts=[TextPart("ok")])

    model = FunctionModel(respond)
    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), model, agent=create_agent(model, dashboard_tools="layout"))
    try:
        await session.ask("Hi")
    finally:
        session.close()
    assert {"connect", "disconnect", "place_tile", "set_config", "remove_node"} <= set(seen[0])
    assert "replace_dashboard" not in seen[0]
    assert "arrange_tiles" in seen[0]


@pytest.mark.parametrize("tools", ["data", "layout", ["set_config", "place_tile"]], ids=["data", "layout", "placing"])
async def test_layout_agent_is_told_how_to_lay_out_tiles(session, tools):
    seen = []

    def capture(messages, info):
        seen.append(info)
        return ModelResponse(parts=[TextPart("ok")])

    agent = create_agent(FunctionModel(capture), dashboard_tools=tools)
    for profile in ("report_edit", "dashboard_edit"):
        session.deps.surface = profile
        await agent.run("Hi", deps=session.deps)

    report, dashboard = seen
    assert "## Laying out the dashboard" not in report.instructions
    assert "arrange_tiles" not in report.instructions
    if tools != "data":
        assert "Show a headline number with add_kpi" in report.instructions
    offered = {tool.name for tool in dashboard.function_tools}
    assert ("## Laying out the dashboard" in dashboard.instructions) == ("place_tile" in offered) == (tools != "data")
    assert ("arrange_tiles" in dashboard.instructions) == ("arrange_tiles" in offered) == (tools == "layout")


async def test_list_tables_summarizes_placed_charts(ctx, session):
    await add_sql(ctx, "data", "paid_by_region", BY_REGION)
    add_chart(ctx, "paid_by_region", "paid_chart", BAR)
    text = await list_tables(ctx)
    assert "- paid_chart (chart of paid_by_region; bar; x=region, y=total)" in text


async def test_list_tables_shortens_long_node_sql(ctx, monkeypatch):
    from lumen.agent import data

    monkeypatch.setattr(data, "NODE_SQL_CHARS", 20)
    await add_sql(ctx, "data", "paid_by_region", BY_REGION)
    text = await list_tables(ctx)
    line = next(line for line in text.splitlines() if line.startswith("- paid_by_region"))
    shown = " ".join(_graph.config_of(ctx.deps.ops, "paid_by_region")["sql"].split())
    assert line.endswith(f"{shown[:20]} [... {len(shown) - 20} more characters]")


async def test_node_listing_is_bounded(ctx, session):
    from lumen.agent.data import NODE_SQL_CHARS, NODES_SHOWN

    long_sql = "SELECT status, " + ", ".join(f"amount AS a{i}" for i in range(80)) + " FROM orders"
    for i in range(NODES_SHOWN + 3):
        session.add_sql(f"node_{i:02d}", long_sql if i == NODES_SHOWN + 2 else "SELECT status FROM orders")
    text = await list_tables(ctx)
    listed = [line for line in text.split("\n\n")[0].splitlines()[1:]]
    assert listed[0].startswith(f"- node_{NODES_SHOWN + 2:02d} (SQL;") and listed[0].endswith("more characters]")
    assert len(listed[0]) < NODE_SQL_CHARS + 200
    assert listed[-1] == "- and 3 more; list_tables(node=...) shows one in full."
    detail = await list_tables(ctx, node=f"node_{NODES_SHOWN + 2:02d}")
    assert detail.endswith("FROM orders")
    with pytest.raises(ModelRetry, match="No node 'missing'"):
        await list_tables(ctx, node="missing")


async def test_answer_cut_off_at_the_output_limit_is_retried():
    from lumen.agent.assistant import CUT_OFF

    requests = []

    def respond(messages, info):
        requests.append(messages[-1])
        if len(requests) == 1:
            return ModelResponse(parts=[TextPart("The total is   ")], finish_reason="length")
        return ModelResponse(parts=[TextPart("The total is 35.")])

    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), FunctionModel(respond))
    try:
        result = await create_agent(FunctionModel(respond)).run("Total?", deps=session.deps)
    finally:
        session.close()
    assert result.output == "The total is 35."
    assert CUT_OFF in str(requests[1].parts[0].content)


async def test_set_config_checks_and_runs_sql_and_chart_specs():
    model, requests = script(
        [ToolCallPart("list_tables", {}, tool_call_id="a0")],
        [ToolCallPart("add_sql", {"source": "data", "name": "paid_by_region", "sql": BY_REGION}, tool_call_id="a1")],
        [ToolCallPart("add_chart", {"data": "paid_by_region", "name": "paid_chart", "spec": BAR}, tool_call_id="a2")],
        [ToolCallPart("set_config", {"name": "paid_by_region", "config": {"sql": "SELECT region, SUM(missing) FROM customers GROUP BY region"}}, tool_call_id="s1")],
        [ToolCallPart("set_config", {"name": "paid_by_region", "config": {"sql": "SELECT * FROM read_text('/etc/hosts')"}}, tool_call_id="s2")],
        [ToolCallPart("set_config", {"name": "paid_chart", "config": {"spec": {**BAR, "mark": {"type": "bar", "href": "https://example.com"}}}}, tool_call_id="s3")],
        [ToolCallPart("set_config", {"name": "paid_by_region", "config": {"sql": "SELECT region, COUNT(*) AS total FROM customers GROUP BY region"}}, tool_call_id="s4")],
        [TextPart("Done.")],
    )
    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), model)
    try:
        turn = await session.ask("Count customers per region instead")
        config = _graph.config_of(session.ops, "paid_by_region")
    finally:
        session.close()

    def returned(index):
        (part,) = requests[index].parts
        return part

    retried = [str(returned(index).content) for index in (4, 5, 6)]
    assert "missing" in retried[0] and "READ_TEXT" in retried[1] and "URL" in retried[2]
    result = returned(7)
    assert isinstance(result, ToolReturnPart) and "Result: 2 rows" in result.model_response_str()
    assert all(not isinstance(returned(index), ToolReturnPart) or returned(index).outcome == "retried" for index in (4, 5, 6))
    assert "COUNT(*)" in config["sql"] and turn.error is None


@pytest.mark.parametrize("question", [
    "Why is the total 90?", "Is the total really 90?", "@orders why is the total 90?",
    '@"Order totals" explain the total.', "The chart says 90. Why?", "Can you explain the total?",
    "Does the total really include cancelled orders?", "Check whether the total is really 90.",
    ["@orders", "Can you explain why the total is 90?"],
])
async def test_explanation_can_check_sql_without_placing_a_node(question):
    answer = "Yes, the total includes cancelled orders."
    model, requests = script(
        [ToolCallPart("list_tables", {})],
        [ToolCallPart("run_sql", {"sql": "SELECT SUM(amount) AS total FROM orders"})],
        [TextPart(answer)],
    )
    turn, = await ask(model, question)
    assert turn.error is None and turn.output == answer
    assert not turn.nodes and len(requests) == 3


@pytest.mark.parametrize("question", ["What is the total amount?", '@"Why orders fell" What is the total amount?'])
async def test_an_answer_from_run_sql_alone_is_sent_back_to_be_placed(question):
    model, requests = script(
        [ToolCallPart("list_tables", {})],
        [ToolCallPart("run_sql", {"sql": "SELECT SUM(amount) AS total FROM orders"})],
        [TextPart("The total is 90.")],
        [ToolCallPart("add_sql", {"source": "data", "name": "total", "sql": "SELECT SUM(amount) AS total FROM orders"})],
        [TextPart("The total is 90.")],
    )
    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), model)
    try:
        turn = await session.ask(question)
    finally:
        session.close()
    assert "Place the query your answer is based on" in str(requests[3])
    assert turn.nodes == ["total"] and turn.error is None


async def test_list_tables_points_at_describe_table_for_unprofiled_tables(ctx, monkeypatch):
    monkeypatch.setattr("lumen.agent.data.SCHEMA_MAX_TOKENS", 40)
    text = await list_tables(ctx)
    assert "describe_table gives their statistics" in text and "load_table_schemas" not in text


@pytest.mark.parametrize(("shape_check", "sql", "requests_made"), [
    (True, BY_REGION, 4),
    (True, "SELECT SUM(amount) AS total FROM orders", 3),
    (False, BY_REGION, 3),
])
async def test_shape_check_sends_the_answer_back_once_only_when_enabled(shape_check, sql, requests_made):
    model, requests = script(
        [ToolCallPart("list_tables", {})],
        [ToolCallPart("add_sql", {"source": "data", "name": "result", "sql": sql})],
        [TextPart("Done.")],
        [TextPart("Done.")],
    )
    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), model,
                           agent=create_agent(model, shape_check=shape_check))
    try:
        turn = await session.ask("Totals")
    finally:
        session.close()
    assert turn.error is None and len(requests) == requests_made
    assert ("check the result you placed" in str(requests[-1])) == (requests_made == 4)


def _filtered_customers(session):
    ops = session.ops
    ops.add_node(TABLE_ID, {"table": "customers"}, name="customers")
    ops.connect("data.source", "customers.source")
    ops.add_node(FILTER_ID, {"field": "region"}, name="by_region")
    ops.connect("customers.pipeline", "by_region.pipeline")


REGION_COUNT = {"mark": "bar", "title": "Rows by region", "encoding": {"x": {"field": "region", "type": "nominal"}, "y": {"aggregate": "count", "type": "quantitative"}}}


async def test_add_chart_charts_a_filter_node_and_checks_its_columns(ctx, session):
    _filtered_customers(session)

    assert add_chart(ctx, "by_region", "regions", REGION_COUNT) == "Placed chart 'regions' (bar) of 'by_region'."
    assert "from: by_region.filtered\n    to: regions.data" in session.graph()
    with pytest.raises(ModelRetry, match="revenue"):
        add_chart(ctx, "by_region", "other", {"mark": "bar", "encoding": {"x": {"field": "revenue", "type": "nominal"}}})
    text = await list_tables(ctx)
    assert "- by_region (filter on 'region' of customers)" in text
    assert "- customers (table 'customers' of data)" in text


async def test_set_config_checks_a_chart_fed_by_a_filter_node():
    model, requests = script(
        [ToolCallPart("set_config", {"name": "regions", "config": {"spec": {"mark": "bar", "encoding": {"x": {"field": "revenue", "type": "nominal"}}}}}, tool_call_id="s1")],
        [TextPart("Done.")],
    )
    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), model)
    try:
        _filtered_customers(session)
        add_chart(SimpleNamespace(deps=session.deps), "by_region", "regions", REGION_COUNT)
        await session.ask("Chart revenue")
        spec = _graph.config_of(session.ops, "regions")["spec"]
    finally:
        session.close()

    (part,) = requests[1].parts
    assert "revenue" in str(part.content) and part.outcome == "retried"
    assert spec == REGION_COUNT


PLANTS = {"plants": "SELECT * FROM (VALUES ('x', 1), ('y', 2)) AS t(plant, mw)"}
ROW_COUNTS = "SELECT 'customers' AS \"table\", COUNT(*) AS n FROM customers UNION ALL SELECT 'orders', COUNT(*) FROM orders"


@pytest.fixture
def empty(session):
    """A dashboard without source nodes whose app provides ``data`` and ``energy``, as ``lumen serve`` does."""
    session.ops.remove_node("data")
    energy = DuckDBSource(uri=":memory:", tables=PLANTS)
    bind_source(session.editor, energy, "energy")
    yield session
    energy.close()


async def test_tools_read_the_apps_sources_without_source_nodes(ctx, empty):
    overview = await list_tables(ctx)
    assert "2 sources; pass one as source for its column stats:" in overview
    assert "- data (duckdb SQL): customers, orders" in overview
    assert "- energy (duckdb SQL): plants" in overview

    listed = await list_tables(ctx, "energy")
    assert listed.startswith("1 table(s) in source 'energy' (duckdb SQL; other sources: data):")
    assert "plant" in await describe_table(ctx, "plants")
    assert "'paid': 2" in await distinct_values(ctx, "orders", "status")
    assert "1 rows x 1 columns" in await run_sql(ctx, "SELECT COUNT(*) AS n FROM plants", "energy")
    assert empty.ops.nodes() == []


async def test_add_sql_places_a_source_node_for_an_apps_source(ctx, empty):
    await add_sql(ctx, "energy", "plant_count", "SELECT COUNT(*) AS n FROM plants")
    await add_sql(ctx, "energy", "plant_total", "SELECT SUM(mw) AS mw FROM plants")

    nodes = {node["name"]: node["component"] for node in empty.ops.nodes()}
    assert nodes == {"energy": SOURCE_ID, "plant_count": SQL_ID, "plant_total": SQL_ID}
    assert _graph.config_of(empty.ops, "energy") == {"ref": "energy"}
    assert _graph.upstream(empty.ops, "plant_count") == _graph.upstream(empty.ops, "plant_total") == "energy"
    assert _graph.output(empty.ops, "plant_total", "data")["mw"].tolist() == [3]
    listed = await list_tables(ctx, "energy")
    assert "other sources: data" in listed and "plant_count (SQL" in listed


async def test_add_sql_reuses_the_source_node_of_an_apps_source(ctx, empty):
    empty.ops.add_node(SOURCE_ID, {"ref": "energy"}, name="power")
    await add_sql(ctx, "energy", "plant_count", "SELECT COUNT(*) AS n FROM plants")
    assert _graph.upstream(empty.ops, "plant_count") == "power"
    assert "- power (duckdb SQL): plants" in await list_tables(ctx)


async def test_add_sql_places_no_source_node_when_placing_fails(ctx, empty):
    with pytest.raises(ModelRetry, match="Binder Error"):
        await add_sql(ctx, "energy", "broken", "SELECT watts FROM plants")
    empty.ops.add_node(_graph.MARKDOWN_ID, {"text": "Notes"}, name="taken")
    with pytest.raises(ModelRetry):
        await add_sql(ctx, "energy", "taken", "SELECT COUNT(*) AS n FROM plants")
    assert [node["name"] for node in empty.ops.nodes()] == ["taken"]


async def test_source_node_placed_for_an_apps_source_avoids_taken_names(ctx, empty):
    empty.ops.add_node(SQL_ID, {}, name="energy")
    await add_sql(ctx, "energy", "plant_count", "SELECT COUNT(*) AS n FROM plants")
    assert _graph.upstream(empty.ops, "plant_count") == "energy_source"
    assert _graph.config_of(empty.ops, "energy_source") == {"ref": "energy"}


async def test_add_sql_names_an_apps_source_by_an_alias(ctx, empty):
    empty.editor.context[SOURCE_ALIASES_KEY] = {"data_2": "energy"}
    await add_sql(ctx, "data_2", "plant_count", "SELECT COUNT(*) AS n FROM plants")
    assert _graph.config_of(empty.ops, "energy") == {"ref": "energy"}
    assert _graph.upstream(empty.ops, "plant_count") == "energy"


async def test_agent_answers_on_an_empty_dashboard():
    model, requests = script(
        [ToolCallPart("list_tables", {}, tool_call_id="c1")],
        [ToolCallPart("add_sql", {"source": "data", "name": "row_counts", "sql": ROW_COUNTS}, tool_call_id="c2")],
        [TextPart("customers has 3 rows and orders 3.")],
    )
    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), model)
    session.ops.remove_node("data")
    try:
        turn = await session.ask("How many rows in each table?")
    finally:
        session.close()

    listing = requests[1].parts[0]
    assert isinstance(listing, ToolReturnPart) and "2 table(s) in source 'data'" in listing.content
    assert turn.error is None
    assert turn.nodes == ["data", "row_counts"]
    assert "from: data.source\n    to: row_counts.source" in turn.graph


async def test_a_source_node_named_like_another_apps_source_does_not_hide_it(ctx, empty):
    empty.ops.add_node(SOURCE_ID, {"ref": "data"}, name="energy")
    overview = await list_tables(ctx)
    assert "- energy (duckdb SQL): customers, orders" in overview
    assert "- app:energy (duckdb SQL): plants" in overview
    await add_sql(ctx, "app:energy", "plant_count", "SELECT COUNT(*) AS n FROM plants")
    assert _graph.upstream(empty.ops, "plant_count") == "energy_source"
    assert _graph.config_of(empty.ops, "energy_source") == {"ref": "energy"}



def test_the_component_catalogue_fits_flowdash_budget_with_room_to_spare():
    from panel_flowdash.agent.assistant import CATALOGUE_LIMIT, catalogue

    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), FunctionModel(lambda m, i: ModelResponse([TextPart("")])))
    try:
        text = catalogue(session.ops)
    finally:
        session.close()
    # Past the limit FlowDash lists only ids and titles, so leave room for a few more components.
    assert "picked by the source's ref" in text
    assert len(text) <= CATALOGUE_LIMIT - 500, len(text)


async def test_the_dashboard_assistant_reads_a_table_with_one_node():
    seen = {}
    responses = [
        [ToolCallPart("add_node", {"component": TABLE_ID, "config": {"ref": "data", "table": "customers"}, "name": "customers"})],
        [ToolCallPart("add_chart", {"data": "customers", "name": "regions", "spec": REGION_COUNT})],
        [TextPart("Done.")],
    ]

    def respond(messages, info):
        seen.setdefault("instructions", messages[0].instructions)
        return ModelResponse(parts=responses[sum(isinstance(m, ModelResponse) for m in messages)])

    decisions = []
    model = FunctionModel(respond)
    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), model,
                           approve=lambda tool, args: decisions.append(tool) or False,
                           agent=create_agent(model, dashboard_tools=None))
    try:
        turn = await session.ask("Chart customers per region")
        text = await list_tables(SimpleNamespace(deps=session.deps))
    finally:
        session.close()

    assert turn.error is None and decisions == []
    assert turn.nodes == ["customers", "regions"]
    assert "to: customers.source" not in turn.graph
    assert "- customers (table 'customers' of data)" in text
    assert "picked by the source's ref" in seen["instructions"]
    assert "## Reading a table" in seen["instructions"]


def test_only_an_agent_that_places_components_is_told_to_read_a_table_with_one_node():
    from lumen.agent.assistant import TABLE_INSTRUCTIONS

    assert 'add_node("Lumen/table", {"ref"' in TABLE_INSTRUCTIONS
    assert TABLE_INSTRUCTIONS not in INSTRUCTIONS


async def test_add_text_places_a_heading_and_a_markdown_intro_with_their_text(ctx, session):
    assert add_text(ctx, "heading", "title", "Paid orders", subtitle="By region", size="Title").startswith(
        "Placed heading 'title'."
    )
    add_text(ctx, "markdown", "intro", "This dashboard shows **paid** orders per region.")
    add_text(ctx, "divider", "rule")

    assert _graph.config_of(session.ops, "title") == {
        "text": "Paid orders", "subtitle": "By region", "size": "Title",
    }
    assert _graph.config_of(session.ops, "intro")["text"] == "This dashboard shows **paid** orders per region."
    assert _graph.component_of(session.ops, "rule") == "Text/Divider"
    text = await list_tables(ctx)
    assert "- intro (markdown; text): 'This dashboard shows **paid** orders per region.'" in text
    assert "- title (heading; text): 'Paid orders'" in text


async def test_add_text_places_a_title_at_the_top_and_text_where_asked(ctx, session):
    await add_sql(ctx, "data", "paid_by_region", BY_REGION)
    add_chart(ctx, "paid_by_region", "paid_chart", BAR)
    add_chart(ctx, "paid_by_region", "other_chart", BAR)
    result = add_text(ctx, "heading", "title", "Paid orders", size="Title")
    assert result.splitlines()[:3] == ["Placed heading 'title'.", "Layout now:", "Row 1: title 100% 96px"]
    add_text(ctx, "heading", "section", "Regions", size="Section", before="other_chart")
    add_text(ctx, "markdown", "notes", "Paid orders only.", position="bottom")
    shown = [line.split(": ", 1)[1].split()[0] for line in session.ops.describe_layout().splitlines() if line.startswith("Row")]
    assert shown == ["title", "paid_chart", "section", "other_chart", "notes"]


def _saved_rows(session, widths=False):
    """The grid's tile names, with their widths if asked, row by row, after a save/load round trip."""
    from panel_flowdash import FlowDash
    from panel_flowdash.agent import DashboardOps

    from lumen.flowdash import COMPONENTS, bind_source

    editor = FlowDash(components=COMPONENTS)
    bind_source(editor, session.source, session.source_node)
    editor.load_model(session.editor.to_model())
    try:
        rows = DashboardOps(editor).describe_layout().splitlines()
    finally:
        editor.dispose()
    keep = 2 if widths else 1
    return [
        [" ".join(t.split()[:keep]) for t in line.split(": ", 1)[1].split(" | ")]
        for line in rows if line.startswith("Row")
    ]


@pytest.mark.parametrize("arrange", [False, True])
@pytest.mark.parametrize("when", ["before", "between", "after"])
async def test_a_title_stays_at_the_top_through_the_request(ctx, session, arrange, when):
    session.deps.start_request("Build it")
    await add_sql(ctx, "data", "paid_by_region", BY_REGION)
    charts = ["one", "two", "three", "four"]
    at = {"before": 0, "between": 2, "after": 4}[when]
    for name in [*charts[:at], None, *charts[at:]]:
        if name is None:
            assert add_text(ctx, "heading", "title", "Paid orders", size="Title").startswith("Placed heading 'title'.\n")
        else:
            add_chart(ctx, "paid_by_region", name, BAR)
    if arrange:
        session.deps.ops.arrange_tiles()
    session.deps.end_request()
    assert _saved_rows(session, widths=True) == [["title 100%"], ["one 50%", "two 50%"], ["three 50%", "four 50%"]]


@pytest.mark.parametrize("arrange", [False, True])
async def test_a_title_added_in_parallel_with_its_charts_stays_at_the_top(arrange):
    calls = [ToolCallPart("add_sql", {"source": "data", "name": "paid_by_region", "sql": BY_REGION}, tool_call_id="s")]
    parallel = [ToolCallPart("add_text", {"kind": "heading", "name": "title", "text": "Paid", "size": "Title"}, tool_call_id="t")]
    parallel += [ToolCallPart("add_chart", {"data": "paid_by_region", "name": n, "spec": BAR}, tool_call_id=n) for n in ("one", "two")]
    steps = [[ToolCallPart("list_tables", {}, tool_call_id="l")], [LOAD_TEXT], calls, parallel] + ([[ToolCallPart("arrange_tiles", {}, tool_call_id="a")]] if arrange else []) + [[TextPart("Done.")]]
    model, _ = script(*steps)
    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), model, agent=create_agent(model, dashboard_tools="layout"))
    try:
        await session.ask("Build it")
        # Parallel calls may place the charts in either order.
        rows = [sorted(row) for row in _saved_rows(session, widths=True)]
        assert rows == [["title 100%"], ["one 50%", "two 50%"]]
    finally:
        session.close()


@pytest.mark.parametrize("arrange", [False, True])
async def test_text_beside_a_shown_tile_stays_there_and_beside_a_hidden_one_is_refused(ctx, session, arrange):
    session.deps.start_request("Build it")
    await add_sql(ctx, "data", "paid_by_region", BY_REGION)
    for name in ("one", "two"):
        add_chart(ctx, "paid_by_region", name, BAR)
    add_text(ctx, "heading", "section", "Second", size="Section", before="two")
    add_text(ctx, "markdown", "note", "After the first.", after="one")
    with pytest.raises(ModelRetry, match="'paid_by_region' has no tile on the dashboard"):
        add_text(ctx, "heading", "orphan", "Data", before="paid_by_region")
    if arrange:
        session.deps.ops.arrange_tiles()
    session.deps.end_request()
    order = [n for row in _saved_rows(session) for n in row]
    assert order == ["one", "note", "section", "two"]


@pytest.mark.parametrize("title_first", [True, False])
async def test_a_title_leads_charts_placed_in_the_same_turn(title_first):
    title = [ToolCallPart("add_text", {"kind": "heading", "name": "title", "text": "Paid orders", "size": "Title"},
                          tool_call_id="t1")]
    charts = [
        [ToolCallPart("add_chart", {"data": "paid_by_region", "name": name, "spec": BAR}, tool_call_id=name)]
        for name in ("one", "two")
    ]
    steps = [title, *charts] if title_first else [*charts, title]
    model, _ = script(
        [ToolCallPart("list_tables", {}, tool_call_id="l1")], [LOAD_TEXT],
        [ToolCallPart("add_sql", {"source": "data", "name": "paid_by_region", "sql": BY_REGION}, tool_call_id="s1")],
        *steps, [TextPart("Done.")],
    )
    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), model,
                           agent=create_agent(model, dashboard_tools="layout"))
    try:
        turn = await session.ask("A dashboard of paid orders with a title")
        rows = _saved_rows(session)
    finally:
        session.close()
    assert turn.error is None
    assert rows == [["title"], ["one", "two"]]


def test_add_text_retries_a_position_beside_a_missing_node(ctx, session):
    with pytest.raises(ModelRetry, match="No node 'nope'"):
        add_text(ctx, "heading", "title", "Paid orders", after="nope")


@pytest.mark.parametrize("args, error", [
    (("heading", "title", " "), "Write the heading's text"),
    (("markdown", "intro", "x" * 4001), "4001 characters; keep it to 4000"),
    (("markdown", "intro", "Total: {{ value }}"), "nothing is connected"),
    (("heading", "title", "Sales", "s" * 401), "401 characters; keep it to 400"),
    (("divider", "rule", "Sales", "sub"), "Only a heading"),
])
def test_add_text_retries_text_it_cannot_place(ctx, session, args, error):
    with pytest.raises(ModelRetry, match=error):
        add_text(ctx, *args)
    assert [node["name"] for node in session.ops.nodes()] == ["data"]


async def test_set_config_changes_the_text_of_a_text_node_the_agent_placed():
    model, requests = script(
        [LOAD_TEXT],
        [ToolCallPart("add_text", {"kind": "markdown", "name": "intro", "text": "Draft."}, tool_call_id="a1")],
        [ToolCallPart("set_config", {"name": "intro", "config": {"text": "y" * 5000}}, tool_call_id="s1")],
        [ToolCallPart("set_config", {"name": "intro", "config": {"text": "Paid orders per region."}}, tool_call_id="s2")],
        [TextPart("Done.")],
    )
    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), model)
    try:
        turn = await session.ask("Add an intro")
        config = _graph.config_of(session.ops, "intro")
    finally:
        session.close()

    (retried,) = requests[3].parts
    assert "keep it to 4000" in str(retried.content)
    assert config["text"] == "Paid orders per region." and turn.error is None


async def test_a_placeholder_is_allowed_once_the_value_input_is_connected(ctx, session):
    await add_sql(ctx, "data", "paid_by_region", BY_REGION)
    add_text(ctx, "markdown", "intro", "Paid orders per region.")
    text = {"text": "Totals: {{ value }}"}
    with pytest.raises(ModelRetry, match="nothing is connected"):
        check_text(session.ops, "Text/Markdown", text, "intro")
    session.ops.connect("paid_by_region.result", "intro.value")
    check_text(session.ops, "Text/Markdown", text, "intro")
    session.ops.set_config("intro", text)
    assert _graph.config_of(session.ops, "intro")["text"] == "Totals: {{ value }}"


async def test_list_tables_shortens_long_text(ctx):
    from lumen.agent.data import NODE_TEXT_CHARS

    add_text(ctx, "markdown", "intro", "word " * 100)
    line = next(line for line in (await list_tables(ctx)).splitlines() if line.startswith("- intro"))
    shown = ("word " * 100).strip()
    assert line == f"- intro (markdown; text): '{shown[:NODE_TEXT_CHARS]} [... {len(shown) - NODE_TEXT_CHARS} more characters]'"
    detail = await list_tables(ctx, node="intro")
    assert detail == f"- intro (markdown; text): {shown!r}"


async def test_add_table_shows_a_nodes_rows_and_checks_its_spec(ctx, session):
    await add_sql(ctx, "data", "paid_by_region", BY_REGION)

    assert add_table(ctx, "paid_by_region", "paid_rows") == "Placed table 'paid_rows' of 'paid_by_region' (default options)."
    assert "from: paid_by_region.result\n    to: paid_rows.data" in session.graph()
    spec = {"sorters": [{"field": "total", "dir": "desc"}], "formatters": {"total": "money"}}
    placed = add_table(ctx, "paid_by_region", "sorted_rows", spec)
    assert placed == "Placed table 'sorted_rows' of 'paid_by_region' (formatters, sorters)."
    assert _graph.config_of(session.ops, "sorted_rows")["spec"] == spec
    with pytest.raises(ModelRetry, match="No column\\(s\\) 'revenue'"):
        add_table(ctx, "paid_by_region", "other", {"hidden_columns": ["revenue"]})
    with pytest.raises(ModelRetry, match="No node 'nothing'"):
        add_table(ctx, "nothing", "other")
    assert "other" not in _graph.nodes(session.ops)


@pytest.mark.parametrize(("frozen", "expected"), [
    (0, []), (1, ["region"]), (3, ["region", "total"]), (["total"], ["total"]),
])
async def test_add_table_freezes_columns_by_count_or_name(ctx, session, frozen, expected):
    await add_sql(ctx, "data", "paid_by_region", BY_REGION)
    add_table(ctx, "paid_by_region", "rows", {"frozen_columns": frozen})
    assert _graph.config_of(session.ops, "rows")["spec"]["frozen_columns"] == expected


def test_frozen_column_count_does_not_copy_withheld_pivot_headings_into_the_spec(ctx, session, monkeypatch):
    monkeypatch.setattr(data_module.sharing, "share", "schema")
    session.add_sql("pivoted", "PIVOT customers ON customer USING count(*)")
    with pytest.raises(ModelRetry, match="visible column names"):
        add_table(ctx, "pivoted", "rows", {"frozen_columns": 2})
    assert "rows" not in _graph.nodes(session.ops)


@pytest.mark.parametrize("frozen", [-1, True, 1.5])
async def test_add_table_refuses_invalid_frozen_column_counts(ctx, session, frozen):
    await add_sql(ctx, "data", "paid_by_region", BY_REGION)
    with pytest.raises(ModelRetry, match="frozen_columns"):
        add_table(ctx, "paid_by_region", "rows", {"frozen_columns": frozen})


async def test_list_tables_lists_any_lumen_view_node(ctx, session):
    await add_sql(ctx, "data", "paid_by_region", BY_REGION)
    add_chart(ctx, "paid_by_region", "paid_chart", BAR)
    add_table(ctx, "paid_by_region", "paid_rows", {"page_size": 20})
    text = await list_tables(ctx)
    assert '- paid_rows (table view of paid_by_region; spec {"page_size":20})' in text
    assert "- paid_chart (chart of paid_by_region; bar; x=region, y=total)" in text
    assert await list_tables(ctx, node="paid_rows") == '- paid_rows (table view of paid_by_region; spec {"page_size":20})'


@pytest.mark.parametrize(("frozen", "expected"), [(["region"], ["region"]), (1, ["customer_id"])])
async def test_set_config_checks_a_table_spec_against_its_columns(frozen, expected):
    model, requests = script(
        [ToolCallPart("set_config", {"name": "rows", "config": {"spec": {"frozen_columns": ["revenue"]}}}, tool_call_id="s1")],
        [ToolCallPart("set_config", {"name": "rows", "config": {"spec": {"frozen_columns": frozen}}}, tool_call_id="s2")],
        [TextPart("Done.")],
    )
    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), model)
    try:
        _filtered_customers(session)
        add_table(SimpleNamespace(deps=session.deps), "by_region", "rows")
        await session.ask("Freeze the region column")
        config = _graph.config_of(session.ops, "rows")
        component = _graph.component_of(session.ops, "rows")
    finally:
        session.close()

    (part,) = requests[1].parts
    assert "revenue" in str(part.content) and part.outcome == "retried"
    assert component == TABLE_VIEW_ID and config["spec"] == {"frozen_columns": expected}


@pytest.mark.parametrize(("count", "message"), [(2, "visible column names"), (-1, "frozen_columns")])
async def test_set_config_only_allows_a_zero_count_without_table_data(count, message):
    model, requests = script(
        [ToolCallPart("set_config", {"name": "rows", "config": {"spec": {"frozen_columns": count}}})],
        [ToolCallPart("set_config", {"name": "rows", "config": {"spec": {"frozen_columns": 0}}})],
        [TextPart("Done.")],
    )
    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), model)
    try:
        session.ops.add_node(TABLE_VIEW_ID, {}, name="rows")
        turn = await session.ask("Freeze columns")
        assert turn.error is None
        (part,) = requests[1].parts
        assert part.outcome == "retried" and message in str(part.content)
        assert _graph.config_of(session.ops, "rows")["spec"] == {"frozen_columns": []}
    finally:
        session.close()


def test_update_chart_does_not_infer_frozen_column_order_from_the_spec(ctx, session, monkeypatch):
    session.add_sql("by_region", BY_REGION)
    add_table(ctx, "by_region", "rows", {"widths": {"total": 120}})
    monkeypatch.setattr(_graph, "pipeline_port", lambda ops, name: None)
    with pytest.raises(ModelRetry, match="visible column names"):
        update_chart(ctx, "rows", {"frozen_columns": 1})
    assert _graph.config_of(session.ops, "rows")["spec"] == {"widths": {"total": 120}}


async def test_a_table_turn_answers_from_the_node_it_shows(ctx, session):
    from lumen.agent.headless import answer_nodes

    await add_sql(ctx, "data", "paid_by_region", BY_REGION)
    add_table(ctx, "paid_by_region", "paid_rows")
    assert answer_nodes(session.ops, ["paid_rows"]) == ("paid_by_region", [])


TURBINES = {
    "turbines": (
        "SELECT * FROM (VALUES ('IA', -93.5, 42.0, 2.0), ('TX', -100.0, 32.0, 3.0), "
        "('CA', -118.0, 35.0, 1.5)) AS t(state, xlong, ylat, capacity)"
    ),
}
POINTS = {
    "layers": [{"@@type": "ScatterplotLayer", "getPosition": "@@=[xlong, ylat]", "getRadius": "@@=capacity * 1000"}],
    "tooltip": {"text": "{state}: {capacity}"},
}


@pytest.fixture
def turbines():
    source = DuckDBSource(uri=":memory:", tables=TURBINES)
    session = AgentSession(source, FunctionModel(lambda m, i: ModelResponse([TextPart("")])))
    yield session
    session.close()
    source.close()


async def test_add_map_places_a_checked_map_and_previews_it(turbines):
    ctx = SimpleNamespace(deps=turbines.deps)
    await add_sql(ctx, "data", "all_turbines", "SELECT * FROM turbines")

    placed = add_map(ctx, "all_turbines", "turbine_map", POINTS)
    assert placed == (
        "Placed map 'turbine_map' of 'all_turbines': Scatterplot map of xlong and ylat, 3 rows. "
        "Fitted to the rows at longitude -105.635, latitude 36.96, zoom 4.1.\n"
        "Note: getRadius is in metres; at zoom 4.1 a pixel is about 3,647 m, so radii under 3,647 m "
        'all draw at the minimum size. To size points by a value, set "radiusUnits": "pixels" and '
        "scale getRadius to about 2 to 20."
    )
    pixels = {"layers": [{**POINTS["layers"][0], "radiusUnits": "pixels", "getRadius": "@@=2 + capacity * 4"}]}
    assert add_map(ctx, "all_turbines", "pixel_map", pixels).endswith("zoom 4.1.")
    assert _graph.component_of(turbines.ops, "turbine_map") == DECKGL_ID
    assert _graph.config_of(turbines.ops, "turbine_map")["spec"] == POINTS
    assert "from: all_turbines.result\n    to: turbine_map.data" in turbines.graph()
    hexagons = {"layers": [{"@@type": "HexagonLayer", "getPosition": "@@=[xlong, ylat]", "radius": 20000, "extruded": True}],
                "initialViewState": {"longitude": -100, "latitude": 38, "zoom": 3}}
    assert add_map(ctx, "all_turbines", "hexagons", hexagons) == (
        "Placed map 'hexagons' of 'all_turbines': Hexagon map of xlong and ylat, 3 rows.")
    assert await list_tables(ctx, node="hexagons") == (
        "- hexagons (deckgl view of all_turbines; spec "
        '{"layers":[{"@@type":"HexagonLayer","getPosition":"@@=[xlong, ylat]","radius":20000,"extruded":true}],'
        '"initialViewState":{"longitude":-100,"latitude":38,"zoom":3}})'
    )


def _layer(**props):
    return {"layers": [{"@@type": "ScatterplotLayer", "getPosition": "@@=[xlong, ylat]", **props}]}


@pytest.mark.parametrize("spec, error", [
    ({**POINTS, "mapStyle": "https://example.com/style.json"}, "`mapStyle` must be one of CARTO's basemaps"),
    (_layer(iconAtlas="https://example.com/atlas.png"), "never loads URLs or files"),
    (_layer(getRadius="@@='https://example.com'"), "may not name URLs or paths"),
    (_layer(getRadius={"@@function": "fetch"}), "calls a function with `@@function`"),
    (_layer(extensions=[{"@@type": "FillStyleExtension", "fillPatternAtlas": "@@=x"}]), "builds a 'FillStyleExtension'"),
    (_layer(getRadius="@@=Math.max(capacity, 1)"), "take no function calls"),
    (_layer(data="https://example.com/rows.json"), "remove its `data`"),
    (_layer(getRadius="@@=power"), "reads power, which the data does not have"),
], ids=["map-style-url", "prop-url", "expression-url", "function", "nested-type", "call", "data", "column"])
async def test_add_map_refuses_what_a_map_spec_may_not_load_or_read(turbines, spec, error):
    ctx = SimpleNamespace(deps=turbines.deps)
    await add_sql(ctx, "data", "all_turbines", "SELECT * FROM turbines")

    with pytest.raises(ModelRetry, match=error.replace("(", "\\(").replace(".", "\\.")):
        add_map(ctx, "all_turbines", "turbine_map", spec)
    assert "turbine_map" not in _graph.nodes(turbines.ops)


async def test_add_map_notes_positions_off_the_globe(turbines):
    ctx = SimpleNamespace(deps=turbines.deps)
    await add_sql(ctx, "data", "all_turbines", "SELECT * FROM turbines")

    placed = add_map(ctx, "all_turbines", "swapped", {"layers": [{"@@type": "ScatterplotLayer", "getPosition": "@@=[ylat, xlong]"}]})
    assert placed == (
        "Placed map 'swapped' of 'all_turbines': Scatterplot map of ylat and xlong, 3 rows.\n"
        "Note: no row has a longitude in -180..180 and a latitude in -90..90 in [ylat, xlong], "
        "so the map shows the whole world; getPosition takes [longitude, latitude]."
    )
    with pytest.raises(ModelRetry, match="No node 'nothing'. The SQL, table and filter nodes are: all_turbines.$"):
        add_map(ctx, "nothing", "other", POINTS)
    with pytest.raises(ModelRetry, match="'turbines' is a source table. Place a SQL node on it with add_sql first"):
        add_map(ctx, "turbines", "other", POINTS)
    with pytest.raises(ModelRetry, match="no Lumen pipeline output to show"):
        add_map(ctx, "data", "other", POINTS)


async def test_set_config_checks_a_map_spec_against_the_allowlist():
    url = {"layers": [{**POINTS["layers"][0], "getRadius": {"@@function": "fetch"}}], "mapStyle": "https://example.com/s.json"}
    function = {"layers": [{**POINTS["layers"][0], "getRadius": {"@@function": "fetch"}}]}
    bigger = {"layers": [{**POINTS["layers"][0], "getRadius": "@@=capacity * 5000"}]}
    model, requests = script(
        [ToolCallPart("set_config", {"name": "turbine_map", "config": {"spec": url}}, tool_call_id="s1")],
        [ToolCallPart("set_config", {"name": "turbine_map", "config": {"spec": function}}, tool_call_id="s2")],
        [ToolCallPart("set_config", {"name": "turbine_map", "config": {"spec": bigger}}, tool_call_id="s3")],
        [TextPart("Done.")],
    )
    session = AgentSession(DuckDBSource(uri=":memory:", tables=TURBINES), model)
    try:
        ctx = SimpleNamespace(deps=session.deps)
        await add_sql(ctx, "data", "all_turbines", "SELECT * FROM turbines")
        add_map(ctx, "all_turbines", "turbine_map", POINTS)
        await session.ask("Make the points bigger")
        spec = _graph.config_of(session.ops, "turbine_map")["spec"]
    finally:
        session.close()

    retried = [requests[index].parts[0] for index in (1, 2)]
    assert "mapStyle" in str(retried[0].content) and "@@function" in str(retried[1].content)
    assert all(part.outcome == "retried" for part in retried)
    assert isinstance(requests[3].parts[0], ToolReturnPart)
    assert spec == bigger


async def test_add_map_before_any_query_says_to_place_one(turbines):
    with pytest.raises(ModelRetry) as info:
        add_map(SimpleNamespace(deps=turbines.deps), "turbines", "turbine_map", POINTS)
    assert str(info.value) == (
        "No node 'turbines': 'turbines' is a source table. Place a SQL node on it with add_sql first "
        "and pass that node's name."
    )


async def test_add_map_on_a_table_of_an_apps_source_says_to_place_a_sql_node(turbines):
    turbines.ops.remove_node("data")
    with pytest.raises(ModelRetry, match="'turbines' is a source table. Place a SQL node on it with add_sql first"):
        add_map(SimpleNamespace(deps=turbines.deps), "turbines", "turbine_map", POINTS)


@pytest.fixture
def explored(empty):
    """Operations on the exploration of ``empty``, as FlowDash's Explore view answers on it."""
    from panel_flowdash.agent import ExplorationOps

    empty.editor.new_dashboard("Plants")
    ops = ExplorationOps(empty.ops)
    yield ops
    ops.dispose()


async def test_add_sql_in_explore_places_the_apps_source_beside_the_dashboard(empty, explored):
    from panel_flowdash.agent import FlowDashDeps

    ctx = SimpleNamespace(deps=FlowDashDeps(explored))
    result = await add_sql(ctx, "energy", "plant_total", "SELECT SUM(mw) AS mw FROM plants")

    assert result.startswith("Placed SQL node 'plant_total'")
    assert _graph.config_of(explored, "energy") == {"ref": "energy"}
    assert _graph.output(explored, "plant_total", "data")["mw"].tolist() == [3]
    assert empty.ops.nodes() == []


async def test_add_sql_in_explore_passes_on_a_refused_source_node_with_a_hint(empty, explored):
    from panel_flowdash.agent import FlowDashDeps

    def refuse(component, config):
        return False

    refuse.host_sources = True
    explored.allow_source = refuse
    with pytest.raises(PermissionError, match="Query a source node already on the dashboard"):
        await add_sql(SimpleNamespace(deps=FlowDashDeps(explored)), "energy", "plant_total", "SELECT SUM(mw) AS mw FROM plants")
    assert explored.nodes() == [] and empty.ops.nodes() == []


@pytest.mark.parametrize("error, prefix", [
    (NotApplied("the chart is in the top bar"), "Not applied: the chart is in the top bar"),
    (OutputUnavailable("totals", "pending", "it is running"), "Not available: 'totals' is still updating"),
    (NothingChanged("the chart already shows that"), "the chart already shows that"),
    (PermissionError("the dashboard is read-only"), "Refused: the dashboard is read-only"),
], ids=["not-applied", "unavailable", "nothing-changed", "refused"])
async def test_lumen_tools_report_what_asking_again_cannot_fix_without_a_retry(monkeypatch, error, prefix):
    def fail(ops):
        raise error

    monkeypatch.setattr(data_module, "placed_nodes", fail)
    model, requests = script([ToolCallPart("list_tables", {})], [TextPart("Done.")])
    session = AgentSession(DuckDBSource(uri=":memory:", tables=TABLES), model)
    try:
        turn = await session.ask("What is on the dashboard?")
    finally:
        session.close()
    assert turn.error is None and len(requests) == 2
    [returned] = [part for part in requests[1].parts if isinstance(part, (ToolReturnPart, RetryPromptPart))]
    assert isinstance(returned, ToolReturnPart) and returned.content.startswith(prefix), returned
